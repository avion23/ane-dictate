#include "asr/cohere/cohere_internal.hpp"

#include "core/json.hpp"
#include "core/utf8.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace dictate::cohere_detail {

constexpr int parse_hex_byte(std::string_view piece) noexcept {
    if (piece.size() != 6 || piece.substr(0, 3) != "<0x" || piece[5] != '>')
        return -1;
    const int hi = json_hex_nibble(piece[3]), lo = json_hex_nibble(piece[4]);
    return (hi >= 0 && lo >= 0) ? ((hi << 4) | lo) : -1;
}

static_assert(parse_hex_byte("<0x0A>") == 0x0A && parse_hex_byte("<0xGG>") == -1);

void decode_vocab_piece_into(std::string_view piece, std::string &out) {
    out.clear();
    if (const int hex_b = parse_hex_byte(piece); hex_b >= 0) {
        out.push_back(char(uint8_t(hex_b)));
        return;
    }
    out.reserve(piece.size());
    size_t i = 0;
    while (i < piece.size()) {
        const size_t hit = piece.find(kSentencePieceSpace, i);
        if (hit == std::string_view::npos) {
            out.append(piece.data() + i, piece.size() - i);
            break;
        }
        if (hit > i)
            out.append(piece.data() + i, hit - i);
        out.push_back(' ');
        i = hit + kSentencePieceSpace.size();
    }
}

void validate_cohere_vocab(const CohereVocab &v) {
    if (!(v.rms_norm_eps > 0.f) || !std::isfinite(v.rms_norm_eps))
        throw std::runtime_error("cohere: rms_norm_eps must be finite and positive");
    if (!(v.rope_theta > 0.f) || !std::isfinite(v.rope_theta))
        throw std::runtime_error("cohere: rope_theta must be finite and positive");
    if (v.max_length <= 6)
        throw std::runtime_error("cohere: max_length must be > 6");
    if (v.dec_vocab <= 0 || v.dec_vocab > 65536)
        throw std::runtime_error("cohere: dec_vocab must be in [1, 65536]");
    if (v.eos_id < 0 || v.eos_id >= v.dec_vocab || v.nospeech_id < 0 || v.nospeech_id >= v.dec_vocab ||
        v.eos_id == v.nospeech_id) {
        throw std::runtime_error("cohere: invalid eos_id / nospeech_id");
    }
    const bool has_pieces = !v.raw_pieces.empty();
    if (has_pieces && int(v.raw_pieces.size()) != v.dec_vocab)
        throw std::runtime_error("cohere: raw_pieces size mismatch");
    for (const auto &[tok, tid] : v.control_ids) {
        if (tid < 0 || tid >= v.dec_vocab)
            throw std::runtime_error("cohere: control token id out of range for " + tok);
        if (has_pieces && v.raw_pieces[size_t(tid)] != tok)
            throw std::runtime_error("cohere: control_ids mismatch against vocabulary piece for " + tok);
    }
    if (const auto it = v.control_ids.find("<|endoftext|>"); it != v.control_ids.end() && it->second != v.eos_id)
        throw std::runtime_error("cohere: eos_id mismatches <|endoftext|> control token");
    if (const auto it = v.control_ids.find("<|nospeech|>"); it != v.control_ids.end() && it->second != v.nospeech_id)
        throw std::runtime_error("cohere: nospeech_id mismatches <|nospeech|> control token");
    if (has_pieces) {
        if (v.raw_pieces[size_t(v.eos_id)] != "<|endoftext|>")
            throw std::runtime_error("cohere: vocabulary piece at eos_id is not <|endoftext|>");
        if (v.raw_pieces[size_t(v.nospeech_id)] != "<|nospeech|>")
            throw std::runtime_error("cohere: vocabulary piece at nospeech_id is not <|nospeech|>");
    }
}

template <typename Vec> inline size_t vec_capacity_bytes(const Vec &v) noexcept {
    return v.capacity() * sizeof(typename Vec::value_type);
}

template <typename T> inline size_t vec_capacity_bytes(const SharedScratchVec<T> &v) noexcept {
    return v.capacity_bytes();
}

template <typename Vec> inline void release_vector(Vec &v) noexcept { Vec().swap(v); }

template <typename T> inline void release_vector(SharedScratchVec<T> &v) noexcept {
    ScratchVec<uint8_t>().swap(v.raw);
}

template <typename ScratchT, typename Fn> inline void visit_decoder_scratch(ScratchT &sc, Fn &&fn) noexcept {
    fn(sc.cross_k);
    fn(sc.cross_v);
    fn(sc.self_k);
    fn(sc.self_v);
    fn(sc.logits);
    fn(sc.scores);
    fn(sc.cross_scores);
    fn(sc.cos_tab);
    fn(sc.q_buf);
    fn(sc.xp_buf);
    fn(sc.pf_s);
    fn(sc.pf_b8);
    fn(sc.pf_x);
    fn(sc.attn_cat);
    fn(sc.pf_gu);
    fn(sc.token_attn);
    fn(sc.history);
    fn(sc.gen_ids);
    fn(sc.gen_probs);
    fn(sc.gen_margins);
    fn(sc.dp);
    fn(sc.back);
    fn(sc.onset_f);
    fn(sc.frame_attn);
    fn(sc.l0_prompt_x);
    fn(sc.l0_prompt_k);
    fn(sc.l0_prompt_v);
    fn(sc.logit_tiles);
}




} // namespace dictate::cohere_detail

namespace dictate::cohere {
using namespace dictate::cohere_detail;

std::array<int, 6> CohereVocab::build_prompt(Language language, bool clean, bool punctuate) const {
    if (!punctuate)
        throw std::invalid_argument("cohere: <|nopnc|> is untrained in Cohere Transcribe 2.0; punctuate=false is unsupported");
    const auto req = [&](const std::string &tok) -> int {
        const auto it = control_ids.find(tok);
        if (it == control_ids.end())
            throw std::runtime_error("cohere: missing control token " + tok);
        return it->second;
    };
    int lang_id = req("<|unklang|>");
    if (language != Language::detect && size_t(language) < language_codes.size()) {
        const std::string key = "<|" + std::string(language_codes[size_t(language)]) + "|>";
        if (const auto it = control_ids.find(key); it != control_ids.end())
            lang_id = it->second;
    }
    return {
        req(std::string(kSentencePieceSpace)),
        req("<|startofcontext|>"),
        req("<|startoftranscript|>"),
        req("<|pnc|>"),
        req(clean ? "<|clean|>" : "<|verbatim|>"),
        lang_id,
    };
}

CohereVocab load_cohere_vocab(const std::string &json_path) {
    std::ifstream in(json_path, std::ios::binary | std::ios::ate);
    if (!in)
        throw std::runtime_error("cohere: cannot open " + json_path);
    const std::streampos end_pos = in.tellg();
    if (end_pos < 0)
        throw std::runtime_error("cohere: failed to stat " + json_path);
    std::string raw(static_cast<size_t>(end_pos), char(0));
    in.seekg(0, std::ios::beg);
    if (!raw.empty() && !in.read(raw.data(), static_cast<std::streamsize>(raw.size())))
        throw std::runtime_error("cohere: failed to read " + json_path);
    JsonReader r(raw, json_path);
    CohereVocab voc{};
    std::vector<int> special_list;
    std::unordered_map<int, std::string> tracked_raw;
    std::string piece_buf;
    std::string decoded_buf;
    bool saw_eos = false;
    bool saw_nospeech = false;
    bool saw_controls = false;
    bool used_direct_decode = false;

    r.for_each_member([&](std::string_view key) {
        if (key == "enc_hidden")
            voc.enc_hidden = r.read_int();
        else if (key == "enc_layers")
            voc.enc_layers = r.read_int();
        else if (key == "enc_heads")
            voc.enc_heads = r.read_int();
        else if (key == "dec_hidden")
            voc.dec_hidden = r.read_int();
        else if (key == "dec_layers")
            voc.dec_layers = r.read_int();
        else if (key == "dec_q_heads")
            voc.dec_q_heads = r.read_int();
        else if (key == "dec_kv_heads")
            voc.dec_kv_heads = r.read_int();
        else if (key == "dec_head_dim")
            voc.dec_head_dim = r.read_int();
        else if (key == "dec_ffn")
            voc.dec_ffn = r.read_int();
        else if (key == "dec_vocab")
            voc.dec_vocab = r.read_int();
        else if (key == "rms_norm_eps")
            voc.rms_norm_eps = float(r.read_double());
        else if (key == "rope_theta")
            voc.rope_theta = float(r.read_double());
        else if (key == "eos_id") {
            voc.eos_id = r.read_int();
            saw_eos = true;
        } else if (key == "nospeech_id") {
            voc.nospeech_id = r.read_int();
            saw_nospeech = true;
        } else if (key == "max_length")
            voc.max_length = r.read_int();
        else if (key == "control_ids") {
            r.for_each_member([&](std::string ckey) { voc.control_ids[std::move(ckey)] = r.read_int(); });
            saw_controls = true;
        } else if (key == "special_ids") {
            r.for_each_element([&] { special_list.push_back(r.read_int()); });
        } else if (key == "pieces") {
            const size_t est = (voc.dec_vocab > 0 && voc.dec_vocab <= 65536) ? size_t(voc.dec_vocab) : 16384u;
            if (saw_eos && saw_nospeech && saw_controls && voc.dec_vocab > 0 && voc.dec_vocab <= 65536) {
                used_direct_decode = true;
                std::vector<uint8_t> track(size_t(voc.dec_vocab), 0);
                if (voc.eos_id >= 0 && voc.eos_id < voc.dec_vocab)
                    track[size_t(voc.eos_id)] = 1;
                if (voc.nospeech_id >= 0 && voc.nospeech_id < voc.dec_vocab)
                    track[size_t(voc.nospeech_id)] = 1;
                for (const auto &[tok, tid] : voc.control_ids) {
                    (void)tok;
                    if (tid >= 0 && tid < voc.dec_vocab)
                        track[size_t(tid)] = 1;
                }
                voc.byte_fallback_ids.fill(-1);
                voc.decoded_bytes.reserve(est, est * 8u);
                size_t pidx = 0;
                r.for_each_element([&] {
                    r.read_string_into(piece_buf);
                    if (pidx < track.size() && track[pidx])
                        tracked_raw.emplace(static_cast<int>(pidx), piece_buf);
                    if (const int hb = parse_hex_byte(piece_buf); hb >= 0) {
                        voc.byte_fallback_ids[size_t(hb)] = static_cast<int>(pidx);
                        const char ch = char(uint8_t(hb));
                        voc.decoded_bytes.push_back(std::string_view(&ch, 1));
                    } else {
                        decode_vocab_piece_into(piece_buf, decoded_buf);
                        voc.decoded_bytes.push_back(decoded_buf);
                    }
                    ++pidx;
                });
            } else {
                voc.raw_pieces.reserve(est, est * 8u);
                r.for_each_element([&] {
                    r.read_string_into(piece_buf);
                    voc.raw_pieces.push_back(piece_buf);
                });
            }
        } else {
            r.skip_value();
        }
    });
    r.expect_eof();

    const size_t piece_count = used_direct_decode ? voc.decoded_bytes.size() : voc.raw_pieces.size();
    if (voc.dec_vocab <= 0 || voc.dec_vocab > 65536 || int(piece_count) != voc.dec_vocab)
        throw std::runtime_error("cohere: invalid pieces count in " + json_path);
    validate_cohere_vocab(voc);
    if (used_direct_decode) {
        for (const auto &[tok, tid] : voc.control_ids) {
            const auto it = tracked_raw.find(tid);
            if (it == tracked_raw.end() || it->second != tok)
                throw std::runtime_error("cohere: control_ids mismatch against vocabulary piece for " + tok);
        }
        if (const auto it = tracked_raw.find(voc.eos_id); it == tracked_raw.end() || it->second != "<|endoftext|>")
            throw std::runtime_error("cohere: vocabulary piece at eos_id is not <|endoftext|>");
        if (const auto it = tracked_raw.find(voc.nospeech_id); it == tracked_raw.end() || it->second != "<|nospeech|>")
            throw std::runtime_error("cohere: vocabulary piece at nospeech_id is not <|nospeech|>");
    } else {
        voc.byte_fallback_ids.fill(-1);
        voc.decoded_bytes.reserve(voc.raw_pieces.size(), voc.raw_pieces.arena_bytes());
        for (size_t i = 0; i < voc.raw_pieces.size(); ++i) {
            const std::string_view raw_p = voc.raw_pieces.view(i);
            if (const int hb = parse_hex_byte(raw_p); hb >= 0)
                voc.byte_fallback_ids[size_t(hb)] = static_cast<int>(i);
            decode_vocab_piece_into(raw_p, decoded_buf);
            voc.decoded_bytes.push_back(decoded_buf);
        }
        voc.raw_pieces.clear();
    }
    voc.is_special.assign(size_t(voc.dec_vocab), 0);
    for (int sid : special_list) {
        if (sid >= 0 && sid < voc.dec_vocab)
            voc.is_special[size_t(sid)] = 1;
    }
    (void)voc.build_prompt(Language::detect, true, true);
    return voc;
}

namespace {

constexpr std::string_view trim_ascii_ws(std::string_view s) noexcept {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' || s.front() == '\n'))
        s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n'))
        s.remove_suffix(1);
    return s;
}

void add_replacement_entry(VocabConfig &cfg, std::string_view spoken, std::string_view canonical) {
    const std::string_view rhs = trim_ascii_ws(canonical);
    auto pat = split_words(spoken);
    for (auto &tok : pat) {
        const std::string_view st = detail::stem(tok);
        if (!st.empty())
            tok.assign(st);
    }
    pat.erase(std::remove_if(pat.begin(), pat.end(), [](const std::string &w) { return w.empty(); }), pat.end());
    if (!pat.empty() && !rhs.empty())
        cfg.replacements.push_back(ReplacementRule{std::move(pat), std::string(rhs)});
}

void add_hotword_entry(VocabConfig &cfg, std::string_view phrase, float boost) {
    const std::string_view clean = trim_ascii_ws(phrase);
    if (clean.empty())
        return;
    if (!std::isfinite(boost) || boost < 0.f || boost > 20.f)
        throw std::runtime_error("cohere: hotword boost must be finite in [0, 20]");
    cfg.hotwords.push_back(HotwordEntry{std::string(clean), boost});
}

} // namespace

VocabConfig parse_vocab_config(std::string_view content, std::string_view origin) {
    VocabConfig cfg{};
    const std::string_view trimmed = trim_ascii_ws(content);
    if (trimmed.empty())
        return cfg;

    if (trimmed.front() == '{') {
        JsonReader r(trimmed, origin);
        r.for_each_member([&](std::string_view key) {
            if (key == "boost") {
                const float b = float(r.read_double());
                if (!std::isfinite(b) || b <= 0.f || b > 20.f)
                    throw std::runtime_error(std::string(origin) + ": root boost must be finite in (0, 20]");
                cfg.default_boost = b;
            } else if (key == "hotwords") {
                r.for_each_element([&] {
                    if (r.peek() == '{') {
                        std::string phrase;
                        float boost = 0.f;
                        r.for_each_member([&](std::string_view hkey) {
                            if (hkey == "phrase" || hkey == "word" || hkey == "term")
                                phrase = r.read_string();
                            else if (hkey == "boost")
                                boost = float(r.read_double());
                            else
                                r.skip_value();
                        });
                        add_hotword_entry(cfg, phrase, boost);
                    } else {
                        add_hotword_entry(cfg, r.read_string(), 0.f);
                    }
                });
            } else if (key == "replacements") {
                r.for_each_member([&](std::string spoken) {
                    const std::string canonical = r.read_string();
                    add_replacement_entry(cfg, spoken, canonical);
                });
            } else {
                r.skip_value();
            }
        });
        r.expect_eof();
        return cfg;
    }

    size_t pos = 0;
    while (pos < content.size()) {
        const size_t eol = std::min(content.find('\n', pos), content.size());
        std::string_view line = trim_ascii_ws(content.substr(pos, eol - pos));
        pos = eol < content.size() ? (eol + 1) : content.size();
        if (line.empty() || line.front() == '#')
            continue;
        if (const size_t arrow = line.find("=>"); arrow != std::string_view::npos) {
            add_replacement_entry(cfg, line.substr(0, arrow), line.substr(arrow + 2));
            continue;
        }
        if (const size_t tab = line.rfind('\t'); tab != std::string_view::npos) {
            const std::string_view rhs = trim_ascii_ws(line.substr(tab + 1));
            if (!rhs.empty() && ((rhs.front() >= '0' && rhs.front() <= '9') || rhs.front() == '.')) {
                JsonReader num_reader(rhs, origin);
                const float b = float(num_reader.read_double());
                if (num_reader.at_end()) {
                    add_hotword_entry(cfg, line.substr(0, tab), b);
                    continue;
                }
            }
        }
        add_hotword_entry(cfg, line, 0.f);
    }
    return cfg;
}

VocabConfig load_vocab_config(const std::string &path) {
    if (path.empty())
        return {};
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in)
        throw std::runtime_error("cohere: cannot open vocabulary file " + path);
    const std::streampos end_pos = in.tellg();
    if (end_pos < 0)
        throw std::runtime_error("cohere: failed to stat vocabulary file " + path);
    if (end_pos > std::streampos(4 * 1024 * 1024))
        throw std::runtime_error("cohere: vocabulary file exceeds 4 MiB limit: " + path);
    std::string raw(static_cast<size_t>(end_pos), char(0));
    in.seekg(0, std::ios::beg);
    if (!raw.empty() && !in.read(raw.data(), static_cast<std::streamsize>(raw.size())))
        throw std::runtime_error("cohere: failed to read vocabulary file " + path);
    return parse_vocab_config(raw, path);
}

std::vector<int> CohereHotwordTrie::encode_phrase(std::string_view phrase, const CohereVocab &vocab) {
    const auto words = split_words(phrase);
    if (words.empty() || vocab.dec_vocab <= 0 || int(vocab.decoded_bytes.size()) < vocab.dec_vocab)
        return {};
    std::string normalized;
    for (const auto &w : words) {
        const std::string_view clean = trim_ascii_ws(w);
        if (!clean.empty()) {
            normalized.push_back(' ');
            normalized.append(clean);
        }
    }
    if (normalized.empty())
        return {};

    std::unordered_map<std::string_view, int> piece_to_id;
    piece_to_id.reserve(size_t(vocab.dec_vocab));
    size_t max_piece_bytes = 1;
    for (int id = 0; id < vocab.dec_vocab; ++id) {
        if (id < int(vocab.is_special.size()) && vocab.is_special[size_t(id)])
            continue;
        const std::string_view db = vocab.decoded_bytes[size_t(id)];
        if (db.empty())
            continue;
        const bool is_hex_fb = (db.size() == 1 && vocab.byte_fallback_ids[static_cast<uint8_t>(db[0])] == id);
        if (is_hex_fb)
            continue;
        max_piece_bytes = std::max(max_piece_bytes, db.size());
        if (auto it = piece_to_id.find(db); it == piece_to_id.end())
            piece_to_id.emplace(db, id);
    }

    const auto single_byte_id = [&](uint8_t b) noexcept -> int {
        const char ch = static_cast<char>(b);
        if (auto it = piece_to_id.find(std::string_view(&ch, 1)); it != piece_to_id.end())
            return it->second;
        return vocab.byte_fallback_ids[b];
    };

    if (auto it = piece_to_id.find(normalized); it != piece_to_id.end())
        return {it->second};

    std::vector<std::pair<size_t, size_t>> spans;
    spans.reserve(normalized.size());
    for (size_t at = 0; at < normalized.size();) {
        const size_t n = std::max<size_t>(1u, utf8_seq_len(normalized, at));
        const std::string_view cp_sv(normalized.data() + at, n);
        if (n == 1u || piece_to_id.find(cp_sv) != piece_to_id.end()) {
            spans.emplace_back(at, n);
        } else {
            for (size_t k = 0; k < n; ++k)
                spans.emplace_back(at + k, 1u);
        }
        at += n;
    }

    while (spans.size() >= 2) {
        int best_id = std::numeric_limits<int>::max();
        size_t best_idx = spans.size();
        for (size_t i = 0; i + 1 < spans.size(); ++i) {
            const std::string_view merged(normalized.data() + spans[i].first, spans[i].second + spans[i + 1].second);
            if (auto it = piece_to_id.find(merged); it != piece_to_id.end() && it->second < best_id) {
                best_id = it->second;
                best_idx = i;
            }
        }
        if (best_idx >= spans.size())
            break;
        spans[best_idx].second += spans[best_idx + 1].second;
        spans.erase(spans.begin() + static_cast<std::ptrdiff_t>(best_idx + 1));
    }

    std::vector<int> ids;
    ids.reserve(spans.size());
    bool all_ok = true;
    for (const auto &[off, len] : spans) {
        const std::string_view sv(normalized.data() + off, len);
        if (auto it = piece_to_id.find(sv); it != piece_to_id.end()) {
            ids.push_back(it->second);
        } else if (len == 1u) {
            const int bid = single_byte_id(static_cast<uint8_t>(sv[0]));
            if (bid >= 0)
                ids.push_back(bid);
            else
                all_ok = false;
        } else {
            all_ok = false;
        }
    }
    if (all_ok && !ids.empty() && ids.size() < normalized.size())
        return ids;

    std::vector<int> greedy;
    greedy.reserve(spans.size());
    for (size_t at = 0; at < normalized.size();) {
        int matched_id = -1;
        size_t matched_len = 0;
        const size_t cap = std::min(max_piece_bytes, normalized.size() - at);
        for (size_t len = cap; len >= 1; --len) {
            const std::string_view cand(normalized.data() + at, len);
            if (auto it = piece_to_id.find(cand); it != piece_to_id.end()) {
                matched_id = it->second;
                matched_len = len;
                break;
            }
        }
        if (matched_id < 0) {
            matched_id = single_byte_id(static_cast<uint8_t>(normalized[at]));
            matched_len = 1;
        }
        if (matched_id < 0)
            return all_ok ? ids : std::vector<int>{};
        greedy.push_back(matched_id);
        at += matched_len;
    }
    if (!all_ok || (!greedy.empty() && greedy.size() < ids.size()))
        return greedy;
    return ids;
}

CohereHotwordTrie::CohereHotwordTrie(const VocabConfig &cfg, const CohereVocab &vocab) {
    nodes_.emplace_back();
    replacements_ = cfg.replacements;
    std::stable_sort(replacements_.begin(), replacements_.end(),
                     [](const ReplacementRule &a, const ReplacementRule &b) {
                         return a.pattern.size() > b.pattern.size();
                     });

    for (const auto &entry : cfg.hotwords) {
        const float raw_boost = entry.boost > 0.f ? entry.boost : cfg.default_boost;
        if (!(raw_boost > 0.f))
            continue;
        const auto seq = encode_phrase(entry.phrase, vocab);
        if (seq.empty() || seq.size() > 24)
            continue;
        int cur = 0;
        for (size_t d = 0; d < seq.size(); ++d) {
            const int tid = seq[d];
            int nxt = -1;
            for (const auto &e : nodes_[size_t(cur)].edges) {
                if (e.token_id == tid) {
                    nxt = e.next_state;
                    break;
                }
            }
            if (nxt < 0) {
                nxt = static_cast<int>(nodes_.size());
                nodes_[size_t(cur)].edges.push_back(Edge{tid, nxt});
                Node child{};
                child.depth = static_cast<uint16_t>(d + 1);
                nodes_.push_back(std::move(child));
            }
            const bool is_last = (d + 1 == seq.size());
            const float step_b = (d == 0 && !is_last) ? (0.70f * raw_boost) : raw_boost;
            nodes_[size_t(nxt)].step_boost = std::max(nodes_[size_t(nxt)].step_boost, step_b);
            if (is_last)
                nodes_[size_t(nxt)].terminal = true;
            cur = nxt;
        }
        ++pattern_count_;
    }

    if (nodes_.size() > 1) {
        std::vector<int> q;
        q.reserve(nodes_.size());
        for (const auto &e : nodes_[0].edges) {
            nodes_[size_t(e.next_state)].fail = 0;
            q.push_back(e.next_state);
        }
        for (size_t qi = 0; qi < q.size(); ++qi) {
            const int u = q[qi];
            const size_t deg = nodes_[size_t(u)].edges.size();
            for (size_t ei = 0; ei < deg; ++ei) {
                const Edge edge = nodes_[size_t(u)].edges[ei];
                int f = nodes_[size_t(u)].fail;
                int target = 0;
                for (;;) {
                    for (const auto &fe : nodes_[size_t(f)].edges) {
                        if (fe.token_id == edge.token_id) {
                            target = fe.next_state;
                            break;
                        }
                    }
                    if (target != 0 || f == 0)
                        break;
                    f = nodes_[size_t(f)].fail;
                }
                nodes_[size_t(edge.next_state)].fail = target;
                nodes_[size_t(edge.next_state)].step_boost =
                    std::max(nodes_[size_t(edge.next_state)].step_boost, nodes_[size_t(target)].step_boost);
                nodes_[size_t(edge.next_state)].terminal =
                    nodes_[size_t(edge.next_state)].terminal || nodes_[size_t(target)].terminal;
                q.push_back(edge.next_state);
            }
        }
    }
}

size_t CohereHotwordTrie::collect_boosts(int state, Boost *out, size_t cap) const noexcept {
    if (!out || cap == 0 || nodes_.size() <= 1)
        return 0;
    int cur = (state >= 0 && size_t(state) < nodes_.size()) ? state : 0;
    size_t count = 0;
    for (;;) {
        for (const auto &e : nodes_[size_t(cur)].edges) {
            const float delta = nodes_[size_t(e.next_state)].step_boost;
            if (!(delta > 0.f))
                continue;
            bool found = false;
            for (size_t k = 0; k < count; ++k) {
                if (out[k].token_id == e.token_id) {
                    out[k].delta = std::max(out[k].delta, delta);
                    found = true;
                    break;
                }
            }
            if (!found && count < cap)
                out[count++] = Boost{e.token_id, delta};
        }
        if (cur == 0)
            break;
        cur = nodes_[size_t(cur)].fail;
    }
    return count;
}

int CohereHotwordTrie::advance(int state, int token_id) const noexcept {
    if (nodes_.size() <= 1)
        return 0;
    int cur = (state >= 0 && size_t(state) < nodes_.size()) ? state : 0;
    for (;;) {
        for (const auto &e : nodes_[size_t(cur)].edges) {
            if (e.token_id == token_id) {
                const int nxt = e.next_state;
                return nodes_[size_t(nxt)].edges.empty() ? nodes_[size_t(nxt)].fail : nxt;
            }
        }
        if (cur == 0)
            return 0;
        cur = nodes_[size_t(cur)].fail;
    }
}

size_t CohereHotwordTrie::count_matches(const int *token_ids, size_t count) const noexcept {
    if (!token_ids || count == 0 || nodes_.size() <= 1)
        return 0;
    size_t hits = 0;
    int cur = 0;
    for (size_t i = 0; i < count; ++i) {
        const int tid = token_ids[i];
        for (;;) {
            int matched_next = -1;
            for (const auto &e : nodes_[size_t(cur)].edges) {
                if (e.token_id == tid) {
                    matched_next = e.next_state;
                    break;
                }
            }
            if (matched_next >= 0) {
                if (nodes_[size_t(matched_next)].terminal)
                    ++hits;
                cur = nodes_[size_t(matched_next)].edges.empty() ? nodes_[size_t(matched_next)].fail : matched_next;
                break;
            }
            if (cur == 0)
                break;
            cur = nodes_[size_t(cur)].fail;
        }
    }
    return hits;
}

size_t CohereHotwordTrie::apply_replacements(std::vector<Word> &words) const {
    if (replacements_.empty() || words.empty())
        return 0;
    size_t applied = 0;
    const auto has_sentence_stop = [](std::string_view w) noexcept {
        while (!w.empty() && (w.back() == '"' || w.back() == '\'' || w.back() == ')' || w.back() == ']'))
            w.remove_suffix(1);
        return !w.empty() && (w.back() == '.' || w.back() == '!' || w.back() == '?');
    };
    std::vector<Word> out;
    out.reserve(words.size());
    for (size_t i = 0; i < words.size();) {
        const ReplacementRule *matched = nullptr;
        for (const auto &rule : replacements_) {
            const size_t plen = rule.pattern.size();
            if (plen == 0 || i + plen > words.size())
                continue;
            bool ok = true;
            for (size_t k = 0; k < plen; ++k) {
                if (k + 1 < plen && has_sentence_stop(words[i + k].text)) {
                    ok = false;
                    break;
                }
                if (!detail::eq_utf8_ci(detail::stem(words[i + k].text), rule.pattern[k])) {
                    ok = false;
                    break;
                }
            }
            if (ok) {
                matched = &rule;
                break;
            }
        }
        if (!matched) {
            out.push_back(std::move(words[i]));
            ++i;
            continue;
        }
        const size_t plen = matched->pattern.size();
        const std::string_view first_raw = words[i].text;
        const std::string_view first_st = detail::stem(first_raw);
        const size_t lead_len = first_st.empty() ? 0 : size_t(first_st.data() - first_raw.data());
        const std::string_view lead_punct = first_raw.substr(0, lead_len);

        const std::string_view last_raw = words[i + plen - 1].text;
        const std::string_view last_st = detail::stem(last_raw);
        const size_t tail_off =
            last_st.empty() ? last_raw.size() : size_t((last_st.data() - last_raw.data()) + last_st.size());
        const std::string_view tail_punct = last_raw.substr(tail_off);

        const size_t s0 = words[i].start_sample;
        const size_t e1 = words[i + plen - 1].end_sample;
        float conf = words[i].confidence;
        float marg = words[i].margin;
        for (size_t k = 1; k < plen; ++k) {
            conf = std::min(conf, words[i + k].confidence);
            marg = std::min(marg, words[i + k].margin);
        }
        auto rep_parts = split_words(matched->replacement);
        if (rep_parts.empty()) {
            out.push_back(std::move(words[i]));
            ++i;
            continue;
        }
        rep_parts.front().insert(0, lead_punct);
        rep_parts.back().append(tail_punct);
        const size_t span = e1 > s0 ? (e1 - s0) : 0;
        for (size_t r = 0; r < rep_parts.size(); ++r) {
            const size_t ws = s0 + (span * r) / rep_parts.size();
            const size_t we = (r + 1 == rep_parts.size()) ? e1 : (s0 + (span * (r + 1)) / rep_parts.size());
            out.push_back(Word{std::move(rep_parts[r]), ws, we, conf, marg});
        }
        ++applied;
        i += plen;
    }
    words = std::move(out);
    return applied;
}


} // namespace dictate::cohere
