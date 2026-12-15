#include "core/diag_trace.hpp"
#include "core/utf8.hpp"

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

constexpr std::string_view bounded_tag_view(const char (&tag)[32]) noexcept {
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
