#pragma once
#include "core/utf8.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

// Strict zero-dependency RFC 8259 JSON cursor shared by safetensors headers, bundle_manifest.json, and cohere_vocab.json.
// Pure C++17: zero OS/Apple headers, zero catch-all switch defaults, bounded recursion depth, and fail-closed UTF-16
// surrogate / control-byte / integer-overflow validation.
namespace dictate {

constexpr int json_hex_nibble(char ch) noexcept {
    if (ch >= '0' && ch <= '9')
        return ch - '0';
    if (ch >= 'a' && ch <= 'f')
        return 10 + (ch - 'a');
    if (ch >= 'A' && ch <= 'F')
        return 10 + (ch - 'A');
    return -1;
}

class JsonReader {
    std::string_view src_;
    std::string_view origin_;
    size_t pos_ = 0;

    static constexpr bool is_ws(char ch) noexcept {
        return ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n';
    }

    static constexpr bool is_digit(char ch) noexcept { return ch >= '0' && ch <= '9'; }

    static constexpr char unescape_simple(char esc) noexcept {
        switch (esc) {
        case '"':
        case '\\':
        case '/':
            return esc;
        case 'b':
            return '\b';
        case 'f':
            return '\f';
        case 'n':
            return '\n';
        case 'r':
            return '\r';
        case 't':
            return '\t';
        }
        return '\0';
    }

    constexpr bool try_consume_literal(std::string_view lit) noexcept {
        if (src_.size() - pos_ < lit.size() || src_.substr(pos_, lit.size()) != lit)
            return false;
        pos_ += lit.size();
        return true;
    }

    [[noreturn]] void fail(std::string_view msg) const {
        std::string err;
        err.reserve(origin_.size() + 2u + msg.size());
        err.append(origin_);
        err.append(": ");
        err.append(msg);
        throw std::runtime_error(err);
    }

    uint32_t read_hex4() {
        if (pos_ + 4u > src_.size())
            fail("truncated \\uXXXX escape");
        uint32_t cp = 0;
        for (size_t k = 0; k < 4u; ++k) {
            const int nib = json_hex_nibble(src_[pos_++]);
            if (nib < 0)
                fail("invalid hex digit in \\uXXXX escape");
            cp = (cp << 4u) | static_cast<uint32_t>(nib);
        }
        return cp;
    }

    // Validates and advances past one RFC 8259 number token: -?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?
    std::string_view scan_number_token() {
        skip_ws();
        const size_t start = pos_;
        if (pos_ < src_.size() && src_[pos_] == '-')
            ++pos_;
        if (pos_ >= src_.size() || !is_digit(src_[pos_]))
            fail("expected JSON number");
        if (src_[pos_] == '0') {
            ++pos_;
            if (pos_ < src_.size() && is_digit(src_[pos_]))
                fail("leading zero in JSON number");
        } else {
            while (pos_ < src_.size() && is_digit(src_[pos_]))
                ++pos_;
        }
        if (pos_ < src_.size() && src_[pos_] == '.') {
            ++pos_;
            if (pos_ >= src_.size() || !is_digit(src_[pos_]))
                fail("malformed fractional JSON number");
            while (pos_ < src_.size() && is_digit(src_[pos_]))
                ++pos_;
        }
        if (pos_ < src_.size() && (src_[pos_] == 'e' || src_[pos_] == 'E')) {
            ++pos_;
            if (pos_ < src_.size() && (src_[pos_] == '+' || src_[pos_] == '-'))
                ++pos_;
            if (pos_ >= src_.size() || !is_digit(src_[pos_]))
                fail("malformed exponent in JSON number");
            while (pos_ < src_.size() && is_digit(src_[pos_]))
                ++pos_;
        }
        return src_.substr(start, pos_ - start);
    }

    uint64_t read_unsigned_digits(uint64_t max_val) {
        if (pos_ >= src_.size() || !is_digit(src_[pos_]))
            fail("expected integer");
        if (src_[pos_] == '0' && pos_ + 1u < src_.size() && is_digit(src_[pos_ + 1u]))
            fail("leading zero in integer");
        uint64_t v = 0;
        while (pos_ < src_.size() && is_digit(src_[pos_])) {
            const uint64_t d = static_cast<uint64_t>(src_[pos_++] - '0');
            if (v > (max_val - d) / 10ULL)
                fail("integer overflow");
            v = v * 10ULL + d;
        }
        if (pos_ < src_.size() && (src_[pos_] == '.' || src_[pos_] == 'e' || src_[pos_] == 'E'))
            fail("expected integer, got floating-point number");
        return v;
    }

  public:
    static constexpr int max_depth = 32;

    constexpr JsonReader(std::string_view src, std::string_view origin) noexcept : src_(src), origin_(origin) {}

    constexpr void skip_ws() noexcept {
        while (pos_ < src_.size() && is_ws(src_[pos_]))
            ++pos_;
    }

    constexpr bool at_end() noexcept {
        skip_ws();
        return pos_ == src_.size();
    }

    char peek() {
        skip_ws();
        if (pos_ >= src_.size())
            fail("unexpected end of JSON");
        return src_[pos_];
    }

    constexpr bool try_consume(char ch) noexcept {
        skip_ws();
        if (pos_ < src_.size() && src_[pos_] == ch) {
            ++pos_;
            return true;
        }
        return false;
    }

    void expect(char expected, std::string_view ctx = {}) {
        skip_ws();
        if (pos_ >= src_.size() || src_[pos_] != expected) {
            std::string msg = "expected '";
            msg.push_back(expected);
            msg.push_back('\'');
            if (!ctx.empty()) {
                msg.push_back(' ');
                msg.append(ctx);
            }
            fail(msg);
        }
        ++pos_;
    }

    void expect_eof() {
        if (!at_end())
            fail("trailing bytes after JSON root");
    }

    void read_string_into(std::string &out) {
        expect('"');
        out.clear();
        size_t chunk_start = pos_;
        while (pos_ < src_.size()) {
            const char ch = src_[pos_++];
            if (ch == '"') {
                out.append(src_.data() + chunk_start, (pos_ - 1u) - chunk_start);
                return;
            }
            if (static_cast<unsigned char>(ch) < 0x20u)
                fail("unescaped control character in string");
            if (ch != '\\')
                continue;
            out.append(src_.data() + chunk_start, (pos_ - 1u) - chunk_start);
            if (pos_ >= src_.size())
                fail("truncated string escape");
            const char esc = src_[pos_++];
            if (const char simple = unescape_simple(esc); simple != '\0') {
                out.push_back(simple);
            } else if (esc == 'u') {
                uint32_t cp = read_hex4();
                if (cp >= 0xD800u && cp <= 0xDBFFu) {
                    if (pos_ + 6u > src_.size() || src_[pos_] != '\\' || src_[pos_ + 1u] != 'u')
                        fail("unpaired high UTF-16 surrogate in \\uXXXX escape");
                    pos_ += 2u;
                    const uint32_t lo = read_hex4();
                    if (lo < 0xDC00u || lo > 0xDFFFu)
                        fail("invalid low UTF-16 surrogate in \\uXXXX escape");
                    cp = 0x10000u + ((cp - 0xD800u) << 10u) + (lo - 0xDC00u);
                } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                    fail("unexpected low UTF-16 surrogate in \\uXXXX escape");
                }
                append_utf8(out, cp);
            } else {
                fail("invalid string escape");
            }
            chunk_start = pos_;
        }
        fail("unterminated string");
    }

    std::string read_string() {
        std::string out;
        read_string_into(out);
        return out;
    }

    uint64_t read_u64() {
        skip_ws();
        return read_unsigned_digits(std::numeric_limits<uint64_t>::max());
    }

    int64_t read_i64() {
        skip_ws();
        bool neg = false;
        if (pos_ < src_.size() && src_[pos_] == '-') {
            neg = true;
            ++pos_;
        }
        constexpr uint64_t pos_max = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
        constexpr uint64_t neg_max = pos_max + 1ULL;
        const uint64_t mag = read_unsigned_digits(neg ? neg_max : pos_max);
        if (!neg)
            return static_cast<int64_t>(mag);
        if (mag == neg_max)
            return std::numeric_limits<int64_t>::min();
        return -static_cast<int64_t>(mag);
    }

    int read_int() {
        const int64_t v = read_i64();
        if (v < std::numeric_limits<int>::min() || v > std::numeric_limits<int>::max())
            fail("32-bit integer overflow");
        return static_cast<int>(v);
    }

    double read_double() {
        const std::string token(scan_number_token());
        char *end_ptr = nullptr;
        const double val = std::strtod(token.c_str(), &end_ptr);
        if (!end_ptr || *end_ptr != '\0' || !std::isfinite(val))
            fail("non-finite or invalid floating-point number");
        return val;
    }

    template <typename MemberFn>
    void for_each_member(MemberFn &&on_member, std::string_view open_ctx = {}, std::string_view colon_ctx = {},
                         std::string_view comma_ctx = {}) {
        expect('{', open_ctx);
        if (try_consume('}'))
            return;
        for (;;) {
            std::string key = read_string();
            expect(':', colon_ctx);
            on_member(std::move(key));
            if (try_consume('}'))
                return;
            expect(',', comma_ctx);
        }
    }

    template <typename ElemFn>
    void for_each_element(ElemFn &&on_elem, std::string_view open_ctx = {}, std::string_view comma_ctx = {}) {
        expect('[', open_ctx);
        if (try_consume(']'))
            return;
        for (;;) {
            on_elem();
            if (try_consume(']'))
                return;
            expect(',', comma_ctx);
        }
    }

    void skip_value(int depth = 0) {
        if (depth > max_depth)
            fail("JSON nesting exceeds limit");
        const char ch = peek();
        if (ch == '"') {
            (void)read_string();
        } else if (ch == '{') {
            for_each_member([&](const std::string &) { skip_value(depth + 1); });
        } else if (ch == '[') {
            for_each_element([&] { skip_value(depth + 1); });
        } else if (ch == '-' || is_digit(ch)) {
            (void)scan_number_token();
        } else if (!try_consume_literal("true") && !try_consume_literal("false") && !try_consume_literal("null")) {
            fail("invalid JSON value");
        }
    }
};

static_assert(json_hex_nibble('0') == 0 && json_hex_nibble('f') == 15 && json_hex_nibble('A') == 10 &&
              json_hex_nibble('g') == -1);
static_assert([]() constexpr {
    JsonReader r(" { } ", "test");
    return r.try_consume('{') && r.try_consume('}') && r.at_end();
}());

} // namespace dictate
