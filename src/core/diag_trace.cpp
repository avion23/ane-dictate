#include "core/diag_trace.hpp"

#include <charconv>
#include <chrono>

namespace dictate {
namespace {

template <typename Int>
void append_int(std::string &out, Int value) {
    char buf[32];
    const auto res = std::to_chars(buf, buf + sizeof(buf), value);
    if (res.ec == std::errc{}) {
        out.append(buf, static_cast<size_t>(res.ptr - buf));
    }
}

void append_hex_u4(std::string &out, uint8_t nibble) {
    static constexpr char kHex[] = "0123456789abcdef";
    out.push_back(kHex[nibble & 0x0Fu]);
}

void append_unicode_escape_byte(std::string &out, uint8_t b) {
    out.append("\\u00");
    append_hex_u4(out, static_cast<uint8_t>(b >> 4u));
    append_hex_u4(out, static_cast<uint8_t>(b & 0x0Fu));
}

// Returns the byte length of a valid UTF-8 sequence starting at s[pos], or 0 if invalid/truncated.
size_t valid_utf8_seq_len(std::string_view s, size_t pos) noexcept {
    const uint8_t b0 = static_cast<uint8_t>(s[pos]);
    const size_t rem = s.size() - pos;
    if (b0 >= 0xC2u && b0 <= 0xDFu) {
        if (rem < 2u)
            return 0;
        const uint8_t b1 = static_cast<uint8_t>(s[pos + 1u]);
        return (b1 & 0xC0u) == 0x80u ? 2u : 0u;
    }
    if (b0 >= 0xE0u && b0 <= 0xEFu) {
        if (rem < 3u)
            return 0;
        const uint8_t b1 = static_cast<uint8_t>(s[pos + 1u]);
        const uint8_t b2 = static_cast<uint8_t>(s[pos + 2u]);
        if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u)
            return 0;
        if (b0 == 0xE0u && b1 < 0xA0u)
            return 0; // overlong
        if (b0 == 0xEDu && b1 >= 0xA0u)
            return 0; // UTF-16 surrogate half U+D800..U+DFFF
        return 3u;
    }
    if (b0 >= 0xF0u && b0 <= 0xF4u) {
        if (rem < 4u)
            return 0;
        const uint8_t b1 = static_cast<uint8_t>(s[pos + 1u]);
        const uint8_t b2 = static_cast<uint8_t>(s[pos + 2u]);
        const uint8_t b3 = static_cast<uint8_t>(s[pos + 3u]);
        if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u)
            return 0;
        if (b0 == 0xF0u && b1 < 0x90u)
            return 0; // overlong
        if (b0 == 0xF4u && b1 > 0x8Fu)
            return 0; // > U+10FFFF
        return 4u;
    }
    return 0;
}

void append_json_string(std::string &out, std::string_view s) {
    out.push_back('"');
    for (size_t i = 0; i < s.size();) {
        const uint8_t b = static_cast<uint8_t>(s[i]);
        switch (b) {
        case '"':
            out.append("\\\"");
            ++i;
            break;
        case '\\':
            out.append("\\\\");
            ++i;
            break;
        case '\b':
            out.append("\\b");
            ++i;
            break;
        case '\f':
            out.append("\\f");
            ++i;
            break;
        case '\n':
            out.append("\\n");
            ++i;
            break;
        case '\r':
            out.append("\\r");
            ++i;
            break;
        case '\t':
            out.append("\\t");
            ++i;
            break;
        default:
            if (b < 0x20u || b == 0x7Fu) {
                append_unicode_escape_byte(out, b);
                ++i;
            } else if (b < 0x80u) {
                out.push_back(static_cast<char>(b));
                ++i;
            } else {
                const size_t seq_len = valid_utf8_seq_len(s, i);
                if (seq_len > 0) {
                    out.append(s.data() + i, seq_len);
                    i += seq_len;
                } else {
                    out.append("\\ufffd");
                    ++i;
                }
            }
            break;
        }
    }
    out.push_back('"');
}

std::string_view bounded_tag_view(const char (&tag)[32]) noexcept {
    size_t len = 0;
    while (len < sizeof(tag) && tag[len] != '\0') {
        ++len;
    }
    return std::string_view(tag, len);
}

} // namespace

uint64_t diag_monotonic_us() noexcept {
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    const auto us = std::chrono::duration_cast<std::chrono::microseconds>(now).count();
    return us > 0 ? static_cast<uint64_t>(us) : 0u;
}

void append_diag_event_array(std::string &out, const DiagEvent *events, size_t count) {
    out.push_back('[');
    for (size_t i = 0; i < count; ++i) {
        const DiagEvent &ev = events[i];
        out.append(i == 0 ? "\n    " : ",\n    ");
        out.append("{\"seq\": ");
        append_int(out, ev.seq);
        out.append(", \"ts_us\": ");
        append_int(out, ev.timestamp_us);
        out.append(", \"kind\": ");
        append_json_string(out, diag_kind_name(ev.kind));
        out.append(", \"flags\": ");
        append_int(out, static_cast<unsigned>(ev.flags));
        out.append(", \"arg0\": ");
        append_int(out, ev.arg0);
        out.append(", \"arg1\": ");
        append_int(out, ev.arg1);
        out.append(", \"tag\": ");
        append_json_string(out, bounded_tag_view(ev.tag));
        out.push_back('}');
    }
    if (count > 0) {
        out.append("\n  ");
    }
    out.push_back(']');
}

std::string format_diag_trace_json(const DiagEvent *events, size_t count, uint64_t total_recorded,
                                   size_t ring_capacity, const DiagEvent *milestones, size_t milestone_count) {
    const size_t safe_count = events ? count : 0u;
    const size_t safe_milestones = milestones ? milestone_count : 0u;
    const uint64_t reported_total = total_recorded > 0 ? total_recorded : static_cast<uint64_t>(safe_count);

    std::string out;
    out.reserve(192u + (safe_count + safe_milestones) * 120u);
    out.append("{\n  \"schema_version\": 1,\n  \"capacity\": ");
    append_int(out, ring_capacity);
    out.append(",\n  \"total_recorded\": ");
    append_int(out, reported_total);
    out.append(",\n  \"count\": ");
    append_int(out, safe_count);
    out.append(",\n  \"events\": ");
    append_diag_event_array(out, events, safe_count);
    out.append(",\n  \"milestone_count\": ");
    append_int(out, safe_milestones);
    out.append(",\n  \"milestones\": ");
    append_diag_event_array(out, milestones, safe_milestones);
    out.append("\n}\n");
    return out;
}

std::string format_diag_trace_json(const std::vector<DiagEvent> &events, uint64_t total_recorded,
                                   size_t ring_capacity) {
    return format_diag_trace_json(events.data(), events.size(), total_recorded, ring_capacity);
}

} // namespace dictate
