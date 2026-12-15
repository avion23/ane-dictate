#pragma once
#include "core/realtime.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

// Pure C++17 RFC 3629 UTF-8 validation/decoding and RFC 8259 JSON string escaping.
// Zero OS/Apple headers, zero catch-all switch defaults, and statically verified nonblocking decoders.
namespace dictate {

// Returns the byte length (1..4) of a well-formed RFC 3629 UTF-8 sequence starting at text[at],
// or 0 if malformed, truncated, overlong, a UTF-16 surrogate half (U+D800..U+DFFF), or > U+10FFFF.
constexpr size_t utf8_seq_len(std::string_view text, size_t at) noexcept DICTATE_NONBLOCKING {
    if (at >= text.size())
        return 0;
    const auto byte = [&](size_t idx) noexcept DICTATE_NONBLOCKING {
        return static_cast<uint8_t>(text[idx]);
    };
    const uint8_t lead = byte(at);
    const size_t n = lead < 0x80u                       ? 1u
                     : (lead >= 0xC2u && lead <= 0xDFu) ? 2u
                     : (lead >= 0xE0u && lead <= 0xEFu) ? 3u
                     : (lead >= 0xF0u && lead <= 0xF4u) ? 4u
                                                        : 0u;
    if (n == 0u || at + n > text.size())
        return 0u;
    for (size_t i = 1u; i < n; ++i) {
        if ((byte(at + i) & 0xC0u) != 0x80u)
            return 0u;
    }
    if (n == 3u) {
        const uint8_t b1 = byte(at + 1u);
        if ((lead == 0xE0u && b1 < 0xA0u) || (lead == 0xEDu && b1 >= 0xA0u))
            return 0u;
    } else if (n == 4u) {
        const uint8_t b1 = byte(at + 1u);
        if ((lead == 0xF0u && b1 < 0x90u) || (lead == 0xF4u && b1 > 0x8Fu))
            return 0u;
    }
    return n;
}

// Decodes one Unicode scalar value at text[at] and sets seq_len to the byte step (1..4).
// Malformed bytes set seq_len = 1 and return invalid_cp (default U+FFFD).
constexpr uint32_t decode_utf8(std::string_view text, size_t at, size_t &seq_len,
                               uint32_t invalid_cp = 0xFFFDu) noexcept DICTATE_NONBLOCKING {
    const size_t n = utf8_seq_len(text, at);
    if (n == 0u) {
        seq_len = 1u;
        return invalid_cp;
    }
    seq_len = n;
    const auto b = [&](size_t off) noexcept DICTATE_NONBLOCKING {
        return static_cast<uint32_t>(static_cast<uint8_t>(text[at + off]));
    };
    if (n == 1u)
        return b(0u);
    if (n == 2u)
        return ((b(0u) & 0x1Fu) << 6u) | (b(1u) & 0x3Fu);
    if (n == 3u)
        return ((b(0u) & 0x0Fu) << 12u) | ((b(1u) & 0x3Fu) << 6u) | (b(2u) & 0x3Fu);
    return ((b(0u) & 0x07u) << 18u) | ((b(1u) & 0x3Fu) << 12u) | ((b(2u) & 0x3Fu) << 6u) | (b(3u) & 0x3Fu);
}

// Decodes one Unicode scalar value at text[pos] and advances pos by 1..4 bytes.
constexpr uint32_t decode_utf8_advance(std::string_view text, size_t &pos,
                                       uint32_t invalid_cp = 0xFFFDu) noexcept DICTATE_NONBLOCKING {
    size_t step = 0u;
    const uint32_t cp = decode_utf8(text, pos, step, invalid_cp);
    pos += step;
    return cp;
}

// Decodes the trailing Unicode scalar value ending at text.size() in O(1) (stepping back <= 3 continuation bytes)
// and sets seq_len to the byte width (1..4) of that trailing sequence (0 if text is empty).
// Malformed trailing bytes set seq_len = 1 and return invalid_cp (default U+FFFD).
constexpr uint32_t decode_utf8_last(std::string_view text, size_t &seq_len,
                                    uint32_t invalid_cp = 0xFFFDu) noexcept DICTATE_NONBLOCKING {
    if (text.empty()) {
        seq_len = 0u;
        return invalid_cp;
    }
    size_t back = text.size() - 1u;
    size_t cont = 0u;
    while (back > 0u && cont < 3u && (static_cast<uint8_t>(text[back]) & 0xC0u) == 0x80u) {
        --back;
        ++cont;
    }
    size_t step = 0u;
    const uint32_t cp = decode_utf8(text, back, step, invalid_cp);
    if (back + step != text.size()) {
        seq_len = 1u;
        return invalid_cp;
    }
    seq_len = step;
    return cp;
}

// Encodes a Unicode scalar value to UTF-8 (out-of-range or surrogate codepoints emit U+FFFD).
inline void append_utf8(std::string &out, uint32_t cp) {
    if (cp > 0x10FFFFu || (cp >= 0xD800u && cp <= 0xDFFFu))
        cp = 0xFFFDu;
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6u)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12u)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18u)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12u) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

// Returns a copy of text retaining only well-formed RFC 3629 UTF-8 byte sequences.
inline std::string strip_ill_formed_utf8(std::string_view text) {
    std::string out;
    out.reserve(text.size());
    for (size_t at = 0; at < text.size();) {
        const size_t n = utf8_seq_len(text, at);
        if (n > 0u) {
            out.append(text.data() + at, n);
            at += n;
        } else {
            ++at;
        }
    }
    return out;
}

enum class JsonEscapeStyle : uint8_t {
    unicode_ctrl, // \u00XX for all control bytes < 0x20 and 0x7F (including \b\f\n\r\t)
    named_ctrl,   // \b, \f, \n, \r, \t for standard C0 controls; \u00XX for remaining < 0x20 and 0x7F
};

constexpr char json_named_ctrl_escape(uint8_t b) noexcept {
    switch (b) {
    case '\b':
        return 'b';
    case '\f':
        return 'f';
    case '\n':
        return 'n';
    case '\r':
        return 'r';
    case '\t':
        return 't';
    }
    return '\0';
}

// Appends s as a quoted RFC 8259 JSON string literal, replacing malformed UTF-8 bytes with \ufffd.
inline void append_json_string(std::string &out, std::string_view s,
                               JsonEscapeStyle style = JsonEscapeStyle::named_ctrl) {
    constexpr char kHex[] = "0123456789abcdef";
    out.push_back('"');
    for (size_t i = 0; i < s.size();) {
        const size_t n = utf8_seq_len(s, i);
        if (n == 0u) {
            out.append("\\ufffd", 6u);
            ++i;
            continue;
        }
        if (n > 1u) {
            out.append(s.data() + i, n);
            i += n;
            continue;
        }
        const uint8_t b = static_cast<uint8_t>(s[i++]);
        if (b == '"' || b == '\\') {
            out.push_back('\\');
            out.push_back(static_cast<char>(b));
            continue;
        }
        if (style == JsonEscapeStyle::named_ctrl) {
            if (const char named = json_named_ctrl_escape(b); named != '\0') {
                const char esc[2] = {'\\', named};
                out.append(esc, 2u);
                continue;
            }
        }
        if (b < 0x20u || b == 0x7Fu) {
            const char esc[6] = {'\\', 'u', '0', '0', kHex[(b >> 4u) & 0x0Fu], kHex[b & 0x0Fu]};
            out.append(esc, 6u);
        } else {
            out.push_back(static_cast<char>(b));
        }
    }
    out.push_back('"');
}

static_assert(utf8_seq_len("A", 0) == 1 && utf8_seq_len("\xC3\xA9", 0) == 2 &&
              utf8_seq_len("\xE2\x96\x81", 0) == 3 && utf8_seq_len("\xF0\x9F\x9A\x80", 0) == 4 &&
              utf8_seq_len("\xC0\xAF", 0) == 0 && utf8_seq_len("\xED\xA0\x80", 0) == 0 &&
              utf8_seq_len("\xF4\x90\x80\x80", 0) == 0);
static_assert([]() constexpr {
    size_t step = 0;
    const uint32_t first = decode_utf8("\xE2\x96\x81Z", 0, step);
    size_t tail_len = 0;
    const uint32_t last = decode_utf8_last("Hi\xF0\x9F\x9A\x80", tail_len);
    return first == 0x2581u && step == 3u && last == 0x1F680u && tail_len == 4u;
}());

inline std::string format_json_string(std::string_view s, JsonEscapeStyle style = JsonEscapeStyle::named_ctrl) {
    std::string out;
    out.reserve(s.size() + 2u);
    append_json_string(out, s, style);
    return out;
}

} // namespace dictate
