#include "asr/parakeet/hotwords.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <queue>
#include <unordered_map>
#include <utility>

namespace dictate::parakeet {
namespace {

constexpr std::string_view sp_space = "\xE2\x96\x81"; // U+2581

bool is_ascii_space(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
}

char ascii_lower_char(char c) {
    return (c >= 'A' && c <= 'Z') ? char(c - 'A' + 'a') : c;
}

char ascii_upper_char(char c) {
    return (c >= 'a' && c <= 'z') ? char(c - 'a' + 'A') : c;
}

std::string ascii_lower(std::string_view s) {
    std::string out(s);
    for (char &c : out)
        c = ascii_lower_char(c);
    return out;
}

bool is_ascii_letter(char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); }

bool is_ascii_punct(char c) {
    return (c >= '!' && c <= '/') || (c >= ':' && c <= '@') || (c >= '[' && c <= '`') || (c >= '{' && c <= '~');
}

// The Levenshtein distance of two lower-case words of at most HotwordTrie::snap_max_letters letters, or `limit` + 1
// when it exceeds `limit`.
size_t edit_distance(std::string_view a, std::string_view b, size_t limit) {
    if ((a.size() > b.size() ? a.size() - b.size() : b.size() - a.size()) > limit)
        return limit + 1;
    std::array<uint8_t, HotwordTrie::snap_max_letters + 1> row;
    for (size_t j = 0; j <= b.size(); ++j)
        row[j] = uint8_t(j);
    for (size_t i = 1; i <= a.size(); ++i) {
        uint8_t diagonal = row[0], least = row[0] = uint8_t(i);
        for (size_t j = 1; j <= b.size(); ++j) {
            const uint8_t above = row[j];
            row[j] = std::min<uint8_t>({uint8_t(above + 1), uint8_t(row[j - 1] + 1),
                                        uint8_t(diagonal + (a[i - 1] != b[j - 1]))});
            diagonal = above;
            least = std::min(least, row[j]);
        }
        if (least > limit)
            return limit + 1;
    }
    return std::min<size_t>(row[b.size()], limit + 1);
}

bool is_trailing_punct(char c) {
    return c == '.' || c == ',' || c == ';' || c == ':' || c == '!' || c == '?';
}

std::vector<std::string> split_ws(std::string_view s) {
    std::vector<std::string> out;
    size_t i = 0;
    while (i < s.size()) {
        while (i < s.size() && is_ascii_space(s[i]))
            ++i;
        if (i >= s.size())
            break;
        const size_t start = i;
        while (i < s.size() && !is_ascii_space(s[i]))
            ++i;
        out.emplace_back(s.substr(start, i - start));
    }
    return out;
}

int hex_val(char c) {
    if (c >= '0' && c <= '9')
        return c - '0';
    if (c >= 'A' && c <= 'F')
        return 10 + (c - 'A');
    if (c >= 'a' && c <= 'f')
        return 10 + (c - 'a');
    return -1;
}

bool is_control_piece(std::string_view raw) {
    return raw.empty() || raw == "<unk>" || raw == "<pad>" ||
           (raw.size() >= 4 && raw.rfind("<|", 0) == 0 && raw.compare(raw.size() - 2, 2, "|>") == 0);
}

// Decodes UTF-8 codepoint byte length starting at s[at]; returns 0 on ill-formed UTF-8.
size_t utf8_char_len(std::string_view s, size_t at) {
    const uint8_t lead = uint8_t(s[at]);
    if (lead < 0x80)
        return 1;
    size_t need = 0;
    uint8_t lo = 0x80, hi = 0xBF;
    if (lead >= 0xC2 && lead <= 0xDF) {
        need = 1;
    } else if (lead >= 0xE0 && lead <= 0xEF) {
        need = 2;
        if (lead == 0xE0)
            lo = 0xA0;
        else if (lead == 0xED)
            hi = 0x9F;
    } else if (lead >= 0xF0 && lead <= 0xF4) {
        need = 3;
        if (lead == 0xF0)
            lo = 0x90;
        else if (lead == 0xF4)
            hi = 0x8F;
    } else {
        return 0;
    }
    if (at + 1 + need > s.size())
        return 0;
    for (size_t k = 0; k < need; ++k) {
        const uint8_t b = uint8_t(s[at + 1 + k]);
        if (b < lo || b > hi)
            return 0;
        lo = 0x80;
        hi = 0xBF;
    }
    return 1 + need;
}

class PieceEncoder {
  public:
    explicit PieceEncoder(const std::vector<std::string> &pieces) {
        byte_tokens_.fill(-1);
        piece_to_id_.reserve(pieces.size());
        for (size_t i = 0; i < pieces.size(); ++i) {
            const std::string &raw = pieces[i];
            if (is_control_piece(raw))
                continue;
            if (raw.size() == 6 && raw.rfind("<0x", 0) == 0 && raw[5] == '>') {
                const int hi = hex_val(raw[3]), lo = hex_val(raw[4]);
                if (hi >= 0 && lo >= 0) {
                    const uint8_t b = static_cast<uint8_t>((hi << 4) | lo);
                    if (byte_tokens_[b] < 0)
                        byte_tokens_[b] = int(i);
                    continue;
                }
            }
            if (piece_to_id_.emplace(raw, int(i)).second)
                max_piece_len_ = std::max(max_piece_len_, raw.size());
        }
    }

    std::vector<int> encode(std::string_view phrase) const {
        if (piece_to_id_.empty())
            return {};
        std::vector<int> out;
        size_t i = 0;
        bool any_word = false;
        while (i < phrase.size()) {
            while (i < phrase.size() && is_ascii_space(phrase[i]))
                ++i;
            if (i >= phrase.size())
                break;
            const size_t start = i;
            while (i < phrase.size() && !is_ascii_space(phrase[i]))
                ++i;
            any_word = true;
            if (!encode_word(phrase.substr(start, i - start), out))
                return {};
        }
        return any_word ? out : std::vector<int>{};
    }

  private:
    bool encode_word(std::string_view word, std::vector<int> &out) const {
        std::string full;
        full.reserve(sp_space.size() + word.size());
        full.append(sp_space);
        full.append(word);

        struct Sym {
            std::string text;
            int id;
        };
        std::vector<Sym> syms;
        bool bpe_ready = true;
        for (size_t at = 0; at < full.size();) {
            const size_t len = utf8_char_len(full, at);
            if (len == 0) {
                if (byte_tokens_[uint8_t(full[at])] >= 0) {
                    syms.push_back({{}, byte_tokens_[uint8_t(full[at])]});
                    ++at;
                    continue;
                }
                bpe_ready = false;
                break;
            }
            const std::string_view cp(full.data() + at, len);
            const auto it = piece_to_id_.find(std::string(cp));
            if (it != piece_to_id_.end()) {
                syms.push_back({std::string(cp), it->second});
            } else {
                bool bytes_ok = true;
                for (size_t k = 0; k < len; ++k) {
                    const int bid = byte_tokens_[uint8_t(cp[k])];
                    if (bid < 0) {
                        bytes_ok = false;
                        break;
                    }
                    syms.push_back({{}, bid});
                }
                if (!bytes_ok) {
                    bpe_ready = false;
                    break;
                }
            }
            at += len;
        }

        if (bpe_ready && !syms.empty()) {
            std::string merged;
            while (syms.size() >= 2) {
                int best_id = -1;
                size_t best_pos = 0;
                for (size_t i = 0; i + 1 < syms.size(); ++i) {
                    if (syms[i].text.empty() || syms[i + 1].text.empty())
                        continue;
                    merged.assign(syms[i].text);
                    merged.append(syms[i + 1].text);
                    const auto it = piece_to_id_.find(merged);
                    if (it != piece_to_id_.end() && (best_id < 0 || it->second < best_id)) {
                        best_id = it->second;
                        best_pos = i;
                    }
                }
                if (best_id < 0)
                    break;
                syms[best_pos].text.append(syms[best_pos + 1].text);
                syms[best_pos].id = best_id;
                syms.erase(syms.begin() + std::ptrdiff_t(best_pos + 1));
            }
            for (const auto &sym : syms)
                out.push_back(sym.id);
            return true;
        }

        size_t at = 0;
        while (at < full.size()) {
            const size_t max_len = std::min(max_piece_len_, full.size() - at);
            bool matched = false;
            for (size_t len = max_len; len >= 1; --len) {
                const auto it = piece_to_id_.find(full.substr(at, len));
                if (it != piece_to_id_.end()) {
                    out.push_back(it->second);
                    at += len;
                    matched = true;
                    break;
                }
            }
            if (!matched) {
                const int bid = byte_tokens_[uint8_t(full[at])];
                if (bid < 0)
                    return false;
                out.push_back(bid);
                ++at;
            }
        }
        return true;
    }

    std::unordered_map<std::string, int> piece_to_id_;
    std::array<int, 256> byte_tokens_{};
    size_t max_piece_len_ = 0;
};

constexpr float max_boost = 6.f;
constexpr float entry_scale = 0.25f;
constexpr float depth_gain = 0.75f;

float edge_boost(float boost, size_t depth, bool completes_hotword, bool as_written) {
    if (depth > 0)
        return std::min(boost * (1.f + depth_gain * float(depth)), max_boost);
    if (completes_hotword)
        return boost;
    return as_written ? boost * entry_scale : 0.f;
}

std::vector<std::string> phrase_variants(std::string_view phrase) {
    const auto words = split_ws(phrase);
    if (words.empty())
        return {};
    std::string exact, lower, cap_first, cap_words;
    for (size_t wi = 0; wi < words.size(); ++wi) {
        if (wi > 0) {
            exact += ' ';
            lower += ' ';
            cap_first += ' ';
            cap_words += ' ';
        }
        const std::string &w = words[wi];
        const std::string lw = ascii_lower(w);
        exact += w;
        lower += lw;
        std::string cf = w;
        if (wi == 0 && !cf.empty())
            cf[0] = ascii_upper_char(cf[0]);
        cap_first += cf;
        std::string cw = lw;
        if (!cw.empty())
            cw[0] = ascii_upper_char(cw[0]);
        cap_words += cw;
    }
    std::vector<std::string> variants;
    for (std::string *cand : {&exact, &lower, &cap_first, &cap_words}) {
        if (std::find(variants.begin(), variants.end(), *cand) == variants.end())
            variants.push_back(std::move(*cand));
    }
    return variants;
}

} // namespace

std::vector<int> encode_bpe_phrase(const std::vector<std::string> &pieces, std::string_view phrase) {
    const PieceEncoder encoder(pieces);
    return encoder.encode(phrase);
}

void HotwordTrie::compile(const std::vector<std::string> &pieces, const VocabConfig &vocab) {
    nodes_.clear();
    edges_.clear();
    replacements_.clear();
    snap_words_.clear();

    for (const auto &entry : vocab.hotwords) {
        const std::string_view phrase = entry.phrase;
        if (!std::isfinite(entry.boost) || entry.boost <= 0.f || phrase.size() < snap_min_letters ||
            phrase.size() > snap_max_letters || !std::all_of(phrase.begin(), phrase.end(), is_ascii_letter))
            continue;
        std::string lower = ascii_lower(phrase);
        if (std::none_of(snap_words_.begin(), snap_words_.end(), [&](const SnapWord &w) { return w.lower == lower; }))
            snap_words_.push_back({std::move(lower), std::string(phrase)});
    }

    for (const auto &[wrong, right] : vocab.replacements) {
        auto pat_words = split_ws(wrong);
        auto rep_words = split_ws(right);
        if (pat_words.empty() || rep_words.empty())
            continue;
        for (auto &w : pat_words)
            w = ascii_lower(w);
        replacements_.push_back({std::move(pat_words), std::move(rep_words)});
    }

    if (pieces.empty() || vocab.hotwords.empty())
        return;

    struct BuildEdge {
        int32_t token_id;
        int32_t next_node;
        float boost;
    };
    std::vector<std::vector<BuildEdge>> adj(1);

    const PieceEncoder encoder(pieces);
    for (const auto &entry : vocab.hotwords) {
        if (!std::isfinite(entry.boost) || entry.boost <= 0.f)
            continue;
        const float boost = std::min(entry.boost, max_boost);
        const auto variants = phrase_variants(entry.phrase);
        for (size_t v = 0; v < variants.size(); ++v) {
            const auto ids = encoder.encode(variants[v]);
            if (std::any_of(ids.begin(), ids.end(), [&](int tok) { return tok < 0 || size_t(tok) >= pieces.size(); }))
                continue;
            int32_t cur = 0;
            for (size_t depth = 0; depth < ids.size(); ++depth) {
                const int32_t tok = ids[depth];
                const float edge = edge_boost(boost, depth, depth + 1 == ids.size(), v == 0);
                auto &children = adj[size_t(cur)];
                auto it = std::find_if(children.begin(), children.end(),
                                       [tok](const BuildEdge &e) { return e.token_id == tok; });
                if (it == children.end()) {
                    const int32_t next = int32_t(adj.size());
                    children.push_back({tok, next, edge});
                    adj.emplace_back();
                    cur = next;
                } else {
                    it->boost = std::max(it->boost, edge);
                    cur = it->next_node;
                }
            }
        }
    }

    if (adj[0].empty())
        return;

    const auto find_child = [&adj](int32_t node, int32_t tok) -> int32_t {
        for (const auto &e : adj[size_t(node)])
            if (e.token_id == tok)
                return e.next_node;
        return -1;
    };

    std::vector<int32_t> fail(adj.size(), -1);
    std::queue<int32_t> q;
    for (const auto &e : adj[0]) {
        fail[size_t(e.next_node)] = 0;
        q.push(e.next_node);
    }
    while (!q.empty()) {
        const int32_t u = q.front();
        q.pop();
        for (const auto &e : adj[size_t(u)]) {
            int32_t f = fail[size_t(u)];
            while (f >= 0 && find_child(f, e.token_id) < 0)
                f = fail[size_t(f)];
            fail[size_t(e.next_node)] = f >= 0 ? find_child(f, e.token_id) : 0;
            q.push(e.next_node);
        }
    }

    nodes_.resize(adj.size());
    size_t total_edges = 0;
    for (const auto &children : adj)
        total_edges += children.size();
    edges_.reserve(total_edges);

    for (size_t u = 0; u < adj.size(); ++u) {
        auto &children = adj[u];
        std::sort(children.begin(), children.end(),
                  [](const BuildEdge &a, const BuildEdge &b) { return a.token_id < b.token_id; });
        nodes_[u].edge_begin = uint32_t(edges_.size());
        for (const auto &e : children)
            edges_.push_back({e.token_id, e.next_node, e.boost});
        nodes_[u].edge_end = uint32_t(edges_.size());
        nodes_[u].fail = fail[u];
    }
}

int HotwordTrie::find_edge(int node, int token_id) const noexcept {
    if (node < 0 || size_t(node) >= nodes_.size())
        return -1;
    const auto &n = nodes_[size_t(node)];
    const uint32_t count = n.edge_end - n.edge_begin;
    if (count == 0)
        return -1;
    const Edge *begin = edges_.data() + n.edge_begin;
    const Edge *end = edges_.data() + n.edge_end;
    if (count <= 16) {
        for (const Edge *it = begin; it != end; ++it)
            if (it->token_id == token_id)
                return it->next_node;
        return -1;
    }
    const Edge *it = std::lower_bound(begin, end, token_id,
                                      [](const Edge &e, int tid) { return e.token_id < tid; });
    return (it != end && it->token_id == token_id) ? it->next_node : -1;
}

bool HotwordTrie::continues_longer_match(int from, int until, int token_id) const noexcept {
    for (int s = from; s != until; s = nodes_[size_t(s)].fail)
        if (find_edge(s, token_id) >= 0)
            return true;
    return false;
}

bool HotwordTrie::apply_logits(int state, float *logits, int vocab_plus_blank) const noexcept {
    if (empty() || !logits || vocab_plus_blank <= 1 || state < 0 || size_t(state) >= nodes_.size())
        return false;
    const int blank_id = vocab_plus_blank - 1;
    const float blank_logit = logits[blank_id];
    if (!std::isfinite(blank_logit))
        return false;
    bool modified = false;
    for (int s = state; s >= 0; s = nodes_[size_t(s)].fail) {
        const Node &n = nodes_[size_t(s)];
        const float gate = blank_logit - (s == 0 ? 6.0f : 8.0f);
        for (uint32_t i = n.edge_begin; i < n.edge_end; ++i) {
            const Edge &e = edges_[i];
            if (e.token_id < 0 || e.token_id >= blank_id || e.boost <= 0.f || logits[e.token_id] < gate ||
                continues_longer_match(state, s, e.token_id))
                continue;
            logits[e.token_id] += e.boost;
            modified = true;
        }
    }
    return modified;
}

int HotwordTrie::advance(int state, int token_id) const noexcept {
    if (empty())
        return 0;
    int s = (state >= 0 && size_t(state) < nodes_.size()) ? state : 0;
    while (s >= 0) {
        int next = find_edge(s, token_id);
        if (next >= 0) {
            while (next > 0 && nodes_[size_t(next)].edge_begin == nodes_[size_t(next)].edge_end)
                next = nodes_[size_t(next)].fail;
            return next < 0 ? 0 : next;
        }
        s = nodes_[size_t(s)].fail;
    }
    return 0;
}

void HotwordTrie::apply_replacements(std::vector<Word> &words) const {
    if (replacements_.empty() || words.empty())
        return;

    struct StemInfo {
        std::string lower_stem;
        std::string punct;
    };
    std::vector<StemInfo> stems(words.size());
    for (size_t i = 0; i < words.size(); ++i) {
        const std::string &text = words[i].text;
        size_t end = text.size();
        while (end > 0 && is_trailing_punct(text[end - 1]))
            --end;
        stems[i].lower_stem = ascii_lower(std::string_view(text.data(), end));
        stems[i].punct = text.substr(end);
    }

    std::vector<Word> out;
    out.reserve(words.size());
    for (size_t i = 0; i < words.size();) {
        const CompiledReplacement *best = nullptr;
        for (const auto &rep : replacements_) {
            const size_t k = rep.pattern_lower.size();
            if (i + k > words.size())
                continue;
            if (best && k <= best->pattern_lower.size())
                continue;
            bool match = true;
            for (size_t j = 0; j < k; ++j) {
                if (stems[i + j].lower_stem != rep.pattern_lower[j] ||
                    (j + 1 < k && !stems[i + j].punct.empty())) {
                    match = false;
                    break;
                }
            }
            if (match)
                best = &rep;
        }
        if (!best) {
            out.push_back(std::move(words[i]));
            ++i;
            continue;
        }
        const size_t k = best->pattern_lower.size();
        const size_t span_start = words[i].start_sample;
        const size_t span_end = words[i + k - 1].end_sample;
        double logp = 0.0;
        float min_margin = 1.f;
        for (size_t j = 0; j < k; ++j) {
            const float c = words[i + j].confidence >= 1e-6f ? std::min(words[i + j].confidence, 1.f) : 1e-6f;
            logp += std::log(double(c));
            min_margin = std::min(min_margin, words[i + j].margin);
        }
        const float conf = k == 1 ? words[i].confidence : std::clamp(float(std::exp(logp / double(k))), 0.f, 1.f);
        const std::string &trailing = stems[i + k - 1].punct;
        const size_t m = best->replacement_words.size();
        for (size_t r = 0; r < m; ++r) {
            std::string txt = best->replacement_words[r];
            if (r + 1 == m)
                txt += trailing;
            const size_t ws = (m == k) ? words[i + r].start_sample : span_start;
            const size_t we = (m == k) ? words[i + r].end_sample : span_end;
            out.push_back({std::move(txt), ws, we, conf, min_margin});
        }
        i += k;
    }
    words = std::move(out);
}

void HotwordTrie::snap_uncertain_words(std::vector<Word> &words) const {
    if (snap_words_.empty())
        return;
    for (Word &w : words) {
        // Written so that a NaN margin or confidence is unsure.
        if (w.margin >= snap_min_margin && w.confidence >= snap_min_confidence)
            continue;
        const std::string_view text = w.text;
        size_t first = 0, last = text.size();
        while (first < last && is_ascii_punct(text[first]))
            ++first;
        while (last > first && is_ascii_punct(text[last - 1]))
            --last;
        const std::string_view stem = text.substr(first, last - first);
        if (stem.size() < snap_min_letters || stem.size() > snap_max_letters ||
            !std::all_of(stem.begin(), stem.end(), is_ascii_letter))
            continue;
        std::array<char, snap_max_letters> lowered;
        std::transform(stem.begin(), stem.end(), lowered.begin(), ascii_lower_char);
        const std::string_view lower(lowered.data(), stem.size());
        const size_t limit = stem.size() >= snap_long_letters ? 2 : 1;
        // The one hotword nearest the stem; none when two are equally near.
        const SnapWord *best = nullptr;
        size_t best_distance = limit + 1;
        for (const SnapWord &cand : snap_words_) {
            if (cand.lower.front() != lower.front())
                continue;
            const size_t distance = edit_distance(lower, cand.lower, limit);
            if (distance < best_distance) {
                best = &cand;
                best_distance = distance;
            } else if (distance == best_distance) {
                best = nullptr;
            }
        }
        if (!best || stem == best->canonical)
            continue;
        std::string snapped;
        snapped.reserve(first + best->canonical.size() + (text.size() - last));
        snapped.append(text, 0, first).append(best->canonical).append(text, last);
        w.text = std::move(snapped);
    }
}

} // namespace dictate::parakeet
