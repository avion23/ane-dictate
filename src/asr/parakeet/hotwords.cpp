#include "asr/parakeet/hotwords.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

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

std::runtime_error vocab_error(const std::string &origin, size_t line, const std::string &msg) {
    return std::runtime_error(origin + ":" + std::to_string(line) + ": " + msg);
}

// Strict non-negative finite float parser for plain-text `+3.5` boosts (no leading/trailing junk, hex, or NaN/Inf).
float parse_strict_boost(std::string_view s, const std::string &origin, size_t line) {
    if (s.empty())
        throw vocab_error(origin, line, "missing boost value after '+'");
    if (s.front() == '+' || s.front() == '-')
        throw vocab_error(origin, line, "invalid boost value '+" + std::string(s) + "'");
    bool has_digit = false;
    for (char c : s) {
        if (c >= '0' && c <= '9')
            has_digit = true;
        else if (c != '.' && c != 'e' && c != 'E' && c != '+' && c != '-')
            throw vocab_error(origin, line, "invalid boost value '+" + std::string(s) + "'");
    }
    if (!has_digit)
        throw vocab_error(origin, line, "invalid boost value '+" + std::string(s) + "'");
    const std::string buf(s);
    char *end = nullptr;
    errno = 0;
    const float val = std::strtof(buf.c_str(), &end);
    if (errno == ERANGE || end != buf.c_str() + buf.size() || !std::isfinite(val) || val < 0.f)
        throw vocab_error(origin, line, "invalid boost value '+" + std::string(s) + "'");
    return val;
}

std::pair<std::string, std::optional<float>> split_trailing_boost(std::string_view text, const std::string &origin,
                                                                  size_t line) {
    const size_t sp = text.find_last_of(" \t");
    if (sp == std::string_view::npos)
        return {std::string(text), std::nullopt};
    const std::string_view tail = trim(text.substr(sp + 1));
    if (tail.empty() || tail.front() != '+')
        return {std::string(text), std::nullopt};
    const std::string_view head = trim(text.substr(0, sp));
    if (head.empty())
        throw vocab_error(origin, line, "empty phrase before boost");
    return {std::string(head), parse_strict_boost(tail.substr(1), origin, line)};
}

VocabConfig parse_plain_vocab(std::string_view content, const std::string &origin) {
    VocabConfig cfg{};
    size_t pos = 0;
    size_t line_no = 0;
    while (pos <= content.size()) {
        const size_t nl = content.find('\n', pos);
        const std::string_view raw = nl == std::string_view::npos ? content.substr(pos) : content.substr(pos, nl - pos);
        pos = nl == std::string_view::npos ? content.size() + 1 : nl + 1;
        ++line_no;
        const std::string_view stripped = trim(raw);
        if (stripped.empty() || stripped.front() == '#')
            continue;
        const size_t arrow = stripped.find("=>");
        if (arrow != std::string_view::npos) {
            if (stripped.find("=>", arrow + 2) != std::string_view::npos)
                throw vocab_error(origin, line_no, "multiple '=>' in replacement rule");
            const std::string_view wrong = trim(stripped.substr(0, arrow));
            const std::string_view right_raw = trim(stripped.substr(arrow + 2));
            if (wrong.empty() || right_raw.empty())
                throw vocab_error(origin, line_no, "invalid replacement rule; expected 'wrong => Right'");
            auto [right, boost] = split_trailing_boost(right_raw, origin, line_no);
            cfg.replacements.emplace_back(std::string(wrong), right);
            cfg.hotwords.push_back({std::move(right), boost.value_or(cfg.default_boost)});
        } else {
            auto [phrase, boost] = split_trailing_boost(stripped, origin, line_no);
            cfg.hotwords.push_back({std::move(phrase), boost.value_or(cfg.default_boost)});
        }
    }
    return cfg;
}

// Minimal strict RFC 8259 recursive-descent JSON parser for VocabConfig.
class JsonVocabParser {
  public:
    JsonVocabParser(std::string_view input, const std::string &origin) : s_(input), origin_(origin) {}

    VocabConfig parse() {
        skip_ws();
        expect('{');

        std::optional<float> root_boost;
        struct PendingHotword {
            std::string phrase;
            std::optional<float> boost;
        };
        std::vector<PendingHotword> pending_hotwords;
        std::vector<std::pair<std::string, std::string>> pending_replacements;
        bool seen_boost = false, seen_hotwords = false, seen_replacements = false;

        skip_ws();
        if (!consume('}')) {
            for (;;) {
                skip_ws();
                const size_t key_line = line_;
                const std::string key = parse_string();
                skip_ws();
                expect(':');
                skip_ws();
                if (key == "boost") {
                    if (seen_boost)
                        fail(key_line, "duplicate key 'boost'");
                    seen_boost = true;
                    root_boost = parse_nonneg_float();
                } else if (key == "hotwords") {
                    if (seen_hotwords)
                        fail(key_line, "duplicate key 'hotwords'");
                    seen_hotwords = true;
                    expect('[');
                    skip_ws();
                    if (!consume(']')) {
                        for (;;) {
                            skip_ws();
                            const size_t elem_line = line_;
                            if (peek() == '"') {
                                std::string phrase = std::string(trim(parse_string()));
                                if (phrase.empty())
                                    fail(elem_line, "hotword phrase cannot be empty");
                                pending_hotwords.push_back({std::move(phrase), std::nullopt});
                            } else if (peek() == '{') {
                                expect('{');
                                skip_ws();
                                if (peek() == '}')
                                    fail(elem_line, "hotword object missing 'phrase'");
                                std::optional<std::string> phrase;
                                std::optional<float> boost;
                                bool saw_phrase = false, saw_hboost = false;
                                for (;;) {
                                    skip_ws();
                                    const size_t hk_line = line_;
                                    const std::string hk = parse_string();
                                    skip_ws();
                                    expect(':');
                                    skip_ws();
                                    if (hk == "phrase") {
                                        if (saw_phrase)
                                            fail(hk_line, "duplicate key 'phrase'");
                                        saw_phrase = true;
                                        std::string p = std::string(trim(parse_string()));
                                        if (p.empty())
                                            fail(hk_line, "hotword 'phrase' cannot be empty");
                                        phrase = std::move(p);
                                    } else if (hk == "boost") {
                                        if (saw_hboost)
                                            fail(hk_line, "duplicate key 'boost'");
                                        saw_hboost = true;
                                        boost = parse_nonneg_float();
                                    } else {
                                        fail(hk_line, "unknown hotword key '" + hk + "'");
                                    }
                                    skip_ws();
                                    if (consume('}'))
                                        break;
                                    expect(',');
                                }
                                if (!phrase)
                                    fail(elem_line, "hotword object missing 'phrase'");
                                pending_hotwords.push_back({std::move(*phrase), boost});
                            } else {
                                fail(elem_line, "hotwords elements must be strings or objects");
                            }
                            skip_ws();
                            if (consume(']'))
                                break;
                            expect(',');
                        }
                    }
                } else if (key == "replacements") {
                    if (seen_replacements)
                        fail(key_line, "duplicate key 'replacements'");
                    seen_replacements = true;
                    expect('{');
                    skip_ws();
                    std::unordered_set<std::string> seen_rep_keys;
                    if (!consume('}')) {
                        for (;;) {
                            skip_ws();
                            const size_t rk_line = line_;
                            std::string wrong = std::string(trim(parse_string()));
                            if (wrong.empty())
                                fail(rk_line, "replacement key cannot be empty");
                            if (!seen_rep_keys.insert(wrong).second)
                                fail(rk_line, "duplicate replacement key '" + wrong + "'");
                            skip_ws();
                            expect(':');
                            skip_ws();
                            const size_t rv_line = line_;
                            std::string right = std::string(trim(parse_string()));
                            if (right.empty())
                                fail(rv_line, "replacement value cannot be empty");
                            pending_replacements.emplace_back(std::move(wrong), std::move(right));
                            skip_ws();
                            if (consume('}'))
                                break;
                            expect(',');
                        }
                    }
                } else {
                    fail(key_line, "unknown key '" + key + "'");
                }
                skip_ws();
                if (consume('}'))
                    break;
                expect(',');
            }
        }
        skip_ws();
        if (i_ != s_.size())
            fail(line_, "unexpected trailing content after JSON object");

        VocabConfig cfg{};
        if (root_boost)
            cfg.default_boost = *root_boost;
        for (auto &hw : pending_hotwords)
            cfg.hotwords.push_back({std::move(hw.phrase), hw.boost.value_or(cfg.default_boost)});
        for (auto &[wrong, right] : pending_replacements) {
            cfg.hotwords.push_back({right, cfg.default_boost});
            cfg.replacements.emplace_back(std::move(wrong), std::move(right));
        }
        return cfg;
    }

  private:
    [[noreturn]] void fail(size_t line, const std::string &msg) const { throw vocab_error(origin_, line, msg); }

    char peek() const noexcept { return i_ < s_.size() ? s_[i_] : '\0'; }

    char advance_char() {
        if (i_ >= s_.size())
            fail(line_, "unexpected end of JSON input");
        const char c = s_[i_++];
        if (c == '\n')
            ++line_;
        return c;
    }

    void skip_ws() noexcept {
        while (i_ < s_.size()) {
            const char c = s_[i_];
            if (c == ' ' || c == '\t' || c == '\r')
                ++i_;
            else if (c == '\n') {
                ++i_;
                ++line_;
            } else
                break;
        }
    }

    bool consume(char expected) noexcept {
        if (i_ < s_.size() && s_[i_] == expected) {
            advance_char();
            return true;
        }
        return false;
    }

    void expect(char expected) {
        if (i_ >= s_.size() || s_[i_] != expected)
            fail(line_, std::string("expected '") + expected + "'");
        advance_char();
    }

    static void append_utf8(std::string &out, uint32_t cp) {
        if (cp <= 0x7Fu) {
            out += char(cp);
        } else if (cp <= 0x7FFu) {
            out += char(0xC0u | (cp >> 6));
            out += char(0x80u | (cp & 0x3Fu));
        } else if (cp <= 0xFFFFu) {
            out += char(0xE0u | (cp >> 12));
            out += char(0x80u | ((cp >> 6) & 0x3Fu));
            out += char(0x80u | (cp & 0x3Fu));
        } else {
            out += char(0xF0u | (cp >> 18));
            out += char(0x80u | ((cp >> 12) & 0x3Fu));
            out += char(0x80u | ((cp >> 6) & 0x3Fu));
            out += char(0x80u | (cp & 0x3Fu));
        }
    }

    uint32_t parse_hex4(size_t str_line) {
        if (i_ + 4 > s_.size())
            fail(str_line, "incomplete \\uXXXX escape");
        uint32_t val = 0;
        for (int k = 0; k < 4; ++k) {
            const char c = s_[i_++];
            val <<= 4;
            if (c >= '0' && c <= '9')
                val |= uint32_t(c - '0');
            else if (c >= 'A' && c <= 'F')
                val |= uint32_t(10 + c - 'A');
            else if (c >= 'a' && c <= 'f')
                val |= uint32_t(10 + c - 'a');
            else
                fail(str_line, "invalid hex digit in \\uXXXX escape");
        }
        return val;
    }

    std::string parse_string() {
        const size_t str_line = line_;
        expect('"');
        std::string out;
        while (i_ < s_.size()) {
            const unsigned char uc = static_cast<unsigned char>(s_[i_]);
            if (uc == '"') {
                ++i_;
                return out;
            }
            if (uc < 0x20)
                fail(str_line, "unescaped control character in string");
            if (uc == '\\') {
                ++i_;
                if (i_ >= s_.size())
                    fail(str_line, "unterminated escape in string");
                const char esc = s_[i_++];
                switch (esc) {
                case '"':
                case '\\':
                case '/':
                    out += esc;
                    break;
                case 'b':
                    out += '\b';
                    break;
                case 'f':
                    out += '\f';
                    break;
                case 'n':
                    out += '\n';
                    break;
                case 'r':
                    out += '\r';
                    break;
                case 't':
                    out += '\t';
                    break;
                case 'u': {
                    uint32_t cp = parse_hex4(str_line);
                    if (cp >= 0xD800u && cp <= 0xDBFFu) {
                        if (i_ + 2 > s_.size() || s_[i_] != '\\' || s_[i_ + 1] != 'u')
                            fail(str_line, "unpaired high surrogate in \\uXXXX escape");
                        i_ += 2;
                        const uint32_t lo = parse_hex4(str_line);
                        if (lo < 0xDC00u || lo > 0xDFFFu)
                            fail(str_line, "invalid low surrogate in \\uXXXX escape");
                        cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                    } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                        fail(str_line, "unexpected low surrogate in \\uXXXX escape");
                    }
                    append_utf8(out, cp);
                    break;
                }
                default:
                    fail(str_line, std::string("invalid escape '\\") + esc + "'");
                }
            } else {
                out += char(uc);
                ++i_;
            }
        }
        fail(str_line, "unterminated string");
    }

    float parse_nonneg_float() {
        const size_t num_line = line_;
        const size_t start = i_;
        if (i_ < s_.size() && s_[i_] == '-')
            fail(num_line, "boost must be a non-negative number");
        if (i_ >= s_.size())
            fail(num_line, "expected number");
        if (s_[i_] == '0') {
            ++i_;
            if (i_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[i_])))
                fail(num_line, "leading zero in JSON number");
        } else if (s_[i_] >= '1' && s_[i_] <= '9') {
            while (i_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[i_])))
                ++i_;
        } else {
            fail(num_line, "expected number");
        }
        if (i_ < s_.size() && s_[i_] == '.') {
            ++i_;
            if (i_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[i_])))
                fail(num_line, "expected digit after '.' in number");
            while (i_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[i_])))
                ++i_;
        }
        if (i_ < s_.size() && (s_[i_] == 'e' || s_[i_] == 'E')) {
            ++i_;
            if (i_ < s_.size() && (s_[i_] == '+' || s_[i_] == '-'))
                ++i_;
            if (i_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[i_])))
                fail(num_line, "expected digit in exponent");
            while (i_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[i_])))
                ++i_;
        }
        const std::string buf(s_.substr(start, i_ - start));
        char *end = nullptr;
        errno = 0;
        const float val = std::strtof(buf.c_str(), &end);
        if (errno == ERANGE || end != buf.c_str() + buf.size() || !std::isfinite(val) || val < 0.f)
            fail(num_line, "boost number out of range");
        return val;
    }

    std::string_view s_;
    const std::string &origin_;
    size_t i_ = 0;
    size_t line_ = 1;
};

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

        // 1. Standard SentencePiece BPE over UTF-8 codepoints (and <0xNN> byte fallback where present).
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

        // 2. Fallback for minimal/synthetic vocabs lacking single-character pieces: greedy longest-match.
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

// Bounds and shape of a hotword's logit boost; HotwordTrie::apply_logits documents the rule.
constexpr float max_boost = 6.f;
constexpr float entry_scale = 0.25f;
constexpr float depth_gain = 0.75f;

// The boost of the edge that follows `depth` matched tokens of a hotword with boost `boost`. `as_written` tells
// the user's spelling from the case variants derived from it.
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

VocabConfig parse_vocab_config(std::istream &in, const std::string &origin, bool force_json) {
    std::string content((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    std::string_view sv(content);
    if (sv.size() >= 3 && sv.compare(0, 3, "\xEF\xBB\xBF") == 0)
        sv.remove_prefix(3);
    size_t first = 0;
    while (first < sv.size() && is_ascii_space(sv[first]))
        ++first;
    if (force_json || (first < sv.size() && sv[first] == '{')) {
        JsonVocabParser parser(sv, origin);
        return parser.parse();
    }
    return parse_plain_vocab(sv, origin);
}

VocabConfig load_vocab_config(const std::string &path) {
    std::error_code ec;
    std::ifstream file(path);
    if (!file || !std::filesystem::is_regular_file(path, ec))
        throw std::runtime_error(path + ": cannot open vocab file");
    const bool is_json = path.size() >= 5 && path.compare(path.size() - 5, 5, ".json") == 0;
    return parse_vocab_config(file, path, is_json);
}

std::vector<int> encode_bpe_phrase(const std::vector<std::string> &pieces, std::string_view phrase) {
    const PieceEncoder encoder(pieces);
    return encoder.encode(phrase);
}

void HotwordTrie::compile(const std::vector<std::string> &pieces, const VocabConfig &vocab) {
    nodes_.clear();
    edges_.clear();
    replacements_.clear();

    // Compile replacements first so they work even when a replacement target isn't BPE-encodable (e.g. "C++").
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
    std::vector<std::vector<BuildEdge>> adj(1); // node 0 = root

    const PieceEncoder encoder(pieces);
    for (const auto &entry : vocab.hotwords) {
        if (!std::isfinite(entry.boost) || entry.boost <= 0.f)
            continue;
        const float boost = std::min(entry.boost, max_boost);
        const auto variants = phrase_variants(entry.phrase); // the phrase as written first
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
            // Collapse leaf states with no outgoing edges to their failure link so consecutive hotwords boost at root
            // (or longest matching suffix) immediately.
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

} // namespace dictate::parakeet
