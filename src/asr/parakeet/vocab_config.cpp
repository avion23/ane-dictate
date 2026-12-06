#include "asr/parakeet/vocab_config.hpp"
#include "core/types.hpp"

#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <unordered_set>

namespace dictate::parakeet {
namespace {

bool is_ascii_space(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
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

} // namespace dictate::parakeet
