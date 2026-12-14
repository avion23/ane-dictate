#include "core/diag_trace.hpp"

#include <atomic>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <vector>

using namespace dictate;

namespace {

int g_failures = 0;

void check(bool cond, const char *what) {
    if (cond)
        return;
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++g_failures;
}

// Compile-time check under -Wfunction-effects -Werror that hot-path calls are strictly nonblocking.
void rt_callback_probe(DiagTraceRing<256> &ring, uint64_t ts_us, int32_t samples, int32_t drops) noexcept
    DICTATE_NONBLOCKING {
    ring.record(ts_us, DiagKind::mic_drop, samples, drops, "rt_probe", 0x01u);
    (void)ring.total_recorded();
    (void)ring.overwritten_count();
    (void)diag_kind_name(DiagKind::mic_drop);
}

std::string_view format_evt_tag(uint32_t seq, char (&buf)[32]) noexcept {
    buf[0] = 'e';
    buf[1] = 'v';
    buf[2] = 't';
    buf[3] = '_';
    const auto res = std::to_chars(buf + 4, buf + 31, seq);
    const size_t len = (res.ec == std::errc{}) ? static_cast<size_t>(res.ptr - buf) : 4u;
    buf[len] = '\0';
    return std::string_view(buf, len);
}

std::string build_adversarial_json_fixture() {
    DiagTraceRing<256> ring;
    ring.record(1000u, DiagKind::mic_start, 16000, 0, "voice_iso_on", 0u);
    ring.record(2000u, DiagKind::route_change, 48000, 1, "hfp_route\"\\test", 0x02u);
    // Embedded control characters: \b, \f, \n, \r, \t, 0x01, 0x1f, DEL (0x7f).
    const char ctrl_raw[] = {'a', '\b', '\f', '\n', '\r', '\t', '\x01', '\x1f', '\x7f', 'z'};
    ring.record(3000u, DiagKind::warning, -42, 999, std::string_view(ctrl_raw, sizeof(ctrl_raw)), 0xFFu);
    // Valid UTF-8 plus truncated 3-byte UTF-8 sequence (0xE2 0x82) and invalid byte 0xFF.
    const char utf8_raw[] = {'o', 'k', '_', '\xC3', '\xA9', '_', '\xE2', '\x82', '\xFF'};
    ring.record(4000u, DiagKind::error, std::numeric_limits<int32_t>::min(), std::numeric_limits<int32_t>::max(),
                std::string_view(utf8_raw, sizeof(utf8_raw)), 0x80u);
    // Overlong 48-byte tag truncated safely to 31 bytes.
    ring.record(5000u, DiagKind::final_flush, 120, 5, "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKL", 0x04u);
    return ring.format_json();
}

} // namespace

int main(int argc, char **argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--dump-json") {
        const std::string json = build_adversarial_json_fixture();
        std::fwrite(json.data(), 1, json.size(), stdout);
        return EXIT_SUCCESS;
    }

    // 0. Compile-time layout, POD, and cache-line isolation assertions.
    static_assert(sizeof(DiagEvent) <= 64, "DiagEvent must be <= 64 bytes");
    static_assert(sizeof(DiagEvent) == 64, "DiagEvent must be exact 64 bytes");
    static_assert(alignof(DiagEvent) == 64, "DiagEvent must be 64-byte aligned");
    static_assert(std::is_trivially_copyable_v<DiagEvent>, "DiagEvent must be trivially copyable");
    static_assert(std::is_standard_layout_v<DiagEvent>, "DiagEvent must have standard layout");
    static_assert(alignof(DiagTraceRing<256>) >= 128, "DiagTraceRing cursors must be 128 B cache-line aligned");
    static_assert(DiagTraceRing<256>::capacity == 256, "Default capacity must be 256");

    // 1. Exhaustive DiagKind name checks and monotonic clock sanity.
    {
        check(diag_kind_name(DiagKind::none) == "none", "kind none");
        check(diag_kind_name(DiagKind::mic_start) == "mic_start", "kind mic_start");
        check(diag_kind_name(DiagKind::mic_stop) == "mic_stop", "kind mic_stop");
        check(diag_kind_name(DiagKind::mic_drop) == "mic_drop", "kind mic_drop");
        check(diag_kind_name(DiagKind::route_change) == "route_change", "kind route_change");
        check(diag_kind_name(DiagKind::asr_eval) == "asr_eval", "kind asr_eval");
        check(diag_kind_name(DiagKind::word_commit) == "word_commit", "kind word_commit");
        check(diag_kind_name(DiagKind::final_flush) == "final_flush", "kind final_flush");
        check(diag_kind_name(DiagKind::engine_load) == "engine_load", "kind engine_load");
        check(diag_kind_name(DiagKind::warning) == "warning", "kind warning");
        check(diag_kind_name(DiagKind::error) == "error", "kind error");
        check(diag_kind_name(static_cast<DiagKind>(255)) == "unknown", "out-of-range kind returns unknown");

        const uint64_t t0 = diag_monotonic_us();
        const uint64_t t1 = diag_monotonic_us();
        check(t1 >= t0, "diag_monotonic_us is monotonic");
    }

    // 2. Basic recording, RT probe, tag truncation, and signed/unsigned edge values.
    {
        DiagTraceRing<256> ring;
        std::vector<DiagEvent> snap;
        check(ring.snapshot(snap) == 0 && snap.empty(), "empty ring snapshot is empty");
        check(ring.total_recorded() == 0 && ring.overwritten_count() == 0, "empty counters are 0");

        rt_callback_probe(ring, 100u, 512, 3);
        ring.record(std::numeric_limits<uint64_t>::max(), DiagKind::asr_eval, std::numeric_limits<int32_t>::min(),
                    std::numeric_limits<int32_t>::max(), "0123456789abcdef0123456789abcdef_EXTRA", 0xABu);

        uint64_t total = 0;
        check(ring.snapshot(snap, &total) == 2 && total == 2, "snapshot returns 2 events");
        check(snap[0].seq == 1 && snap[0].timestamp_us == 100u && snap[0].kind == DiagKind::mic_drop &&
                  snap[0].arg0 == 512 && snap[0].arg1 == 3 && snap[0].flags == 0x01u &&
                  std::string_view(snap[0].tag) == "rt_probe",
              "event 1 fields match");
        check(snap[1].seq == 2 && snap[1].timestamp_us == std::numeric_limits<uint64_t>::max() &&
                  snap[1].kind == DiagKind::asr_eval && snap[1].arg0 == std::numeric_limits<int32_t>::min() &&
                  snap[1].arg1 == std::numeric_limits<int32_t>::max() && snap[1].flags == 0xABu,
              "event 2 extreme numeric fields match");
        check(snap[1].tag[31] == '\0' && std::strlen(snap[1].tag) == 31 &&
                  std::string_view(snap[1].tag) == "0123456789abcdef0123456789abcde",
              "overlong tag safely truncated to 31 bytes + NUL");
    }

    // 3. Wrap-around test (>500 events into 256-slot ring) + logical clear().
    {
        DiagTraceRing<256> ring;
        constexpr uint32_t kTotal = 600;
        for (uint32_t i = 0; i < kTotal; ++i) {
            char tag_buf[32];
            const auto tag = format_evt_tag(i + 1u, tag_buf);
            const auto kind = static_cast<DiagKind>(1u + (i % 10u));
            ring.record(static_cast<uint64_t>(i + 1u) * 250u, kind, static_cast<int32_t>(i),
                        -static_cast<int32_t>(i * 2u), tag, static_cast<uint8_t>(i & 0xFFu));
        }
        check(ring.total_recorded() == kTotal, "total_recorded == 600");
        check(ring.overwritten_count() == kTotal - 256u, "overwritten_count == 344");

        std::vector<DiagEvent> snap;
        check(ring.snapshot(snap) == 256u, "wrap-around snapshot returns exact 256 events");
        bool all_ok = true;
        for (size_t idx = 0; idx < snap.size(); ++idx) {
            const uint32_t expected_i = (kTotal - 256u) + static_cast<uint32_t>(idx);
            const uint32_t expected_seq = expected_i + 1u;
            char tag_buf[32];
            const auto expected_tag = format_evt_tag(expected_seq, tag_buf);
            const DiagEvent &ev = snap[idx];
            if (ev.seq != expected_seq || ev.timestamp_us != static_cast<uint64_t>(expected_seq) * 250u ||
                ev.kind != static_cast<DiagKind>(1u + (expected_i % 10u)) ||
                ev.arg0 != static_cast<int32_t>(expected_i) ||
                ev.arg1 != -static_cast<int32_t>(expected_i * 2u) ||
                ev.flags != static_cast<uint8_t>(expected_i & 0xFFu) || std::string_view(ev.tag) != expected_tag) {
                all_ok = false;
                break;
            }
        }
        check(all_ok, "all 256 post-wrap events match expected seq/fields/tags in order");

        // Logical clear hides previous events and milestones without breaking monotonic sequence or version numbers.
        std::vector<DiagEvent> msnap;
        check(ring.snapshot_milestones(msnap) == DiagTraceRing<256>::milestone_capacity,
              "milestone sub-ring full before clear()");
        ring.clear();
        check(ring.snapshot(snap) == 0 && snap.empty(), "snapshot empty immediately after clear()");
        check(ring.snapshot_milestones(msnap) == 0 && msnap.empty(),
              "milestone snapshot empty immediately after clear()");
        check(ring.total_recorded() == kTotal, "total_recorded preserved across clear()");

        for (uint32_t j = 0; j < 5u; ++j) {
            ring.record(999000u + j, DiagKind::word_commit, static_cast<int32_t>(j), 1, "post_clear", 0u);
        }
        check(ring.snapshot(snap) == 5u, "snapshot returns only 5 post-clear events");
        check(snap.front().seq == kTotal + 1u && snap.back().seq == kTotal + 5u,
              "post-clear events continue monotonic seq numbering");
    }

    // 4. JSON formatting & strict RFC 8259 escaping checks.
    {
        DiagTraceRing<256> empty_ring;
        const std::string empty_json = empty_ring.format_json();
        check(empty_json.find("\"schema_version\": 1") != std::string::npos, "empty JSON has schema_version");
        check(empty_json.find("\"capacity\": 256") != std::string::npos, "empty JSON has capacity");
        check(empty_json.find("\"count\": 0") != std::string::npos, "empty JSON has count 0");
        check(empty_json.find("\"events\": []") != std::string::npos, "empty JSON has empty events array");
        check(empty_json.find("\"milestone_count\": 0") != std::string::npos, "empty JSON has milestone_count 0");
        check(empty_json.find("\"milestones\": []") != std::string::npos, "empty JSON has empty milestones array");

        // 4b. High-rate asr_eval / word_commit tick flood (simulating >2.5 min live speech at 12.5 Hz) must NEVER
        //     evict low-rate lifecycle, route-change, audio-drop, or error milestones from milestones[].
        DiagTraceRing<256> live_ring;
        live_ring.record(100u, DiagKind::engine_load, 586, 8, "cohere_coreml", 0u);
        live_ring.record(200u, DiagKind::mic_start, 16000, 1, "live", 0u);
        live_ring.record(300u, DiagKind::route_change, 1, 1, "coreaudio", 0u);
        live_ring.record(400u, DiagKind::error, 1280, 0, "ax_untrusted", 0u);
        for (uint32_t tick = 0; tick < 2000u; ++tick) {
            const DiagKind tick_kind = (tick % 8u == 7u) ? DiagKind::word_commit : DiagKind::asr_eval;
            live_ring.record(1000u + uint64_t(tick) * 80000u, tick_kind, 54, 4200, "tick", 0u);
        }
        std::vector<DiagEvent> primary_after_flood;
        std::vector<DiagEvent> milestones_after_flood;
        uint64_t total_milestones = 0;
        check(live_ring.snapshot(primary_after_flood) == 256u && primary_after_flood.front().seq == 1749u,
              "primary ring holds newest 256 ticks");
        check(live_ring.snapshot_milestones(milestones_after_flood, &total_milestones) == 4u && total_milestones == 4u,
              "all 4 lifecycle/fault milestones survive 2000-tick asr_eval wraparound");
        check(milestones_after_flood[0].seq == 1u && milestones_after_flood[0].kind == DiagKind::engine_load &&
                  milestones_after_flood[1].seq == 2u && milestones_after_flood[1].kind == DiagKind::mic_start &&
                  milestones_after_flood[2].seq == 3u && milestones_after_flood[2].kind == DiagKind::route_change &&
                  milestones_after_flood[3].seq == 4u && milestones_after_flood[3].kind == DiagKind::error,
              "surviving milestones preserve exact original monotonic seq and kinds");
        const std::string flood_json = live_ring.format_json();
        check(flood_json.find("\"milestone_count\": 4") != std::string::npos &&
                  flood_json.find("\"cohere_coreml\"") != std::string::npos &&
                  flood_json.find("\"ax_untrusted\"") != std::string::npos,
              "format_json surfaces surviving milestones after primary ring wraparound");

        const std::string json = build_adversarial_json_fixture();
        check(json.find("\"tag\": \"hfp_route\\\"\\\\test\"") != std::string::npos,
              "JSON escapes quotes and backslashes");
        check(json.find("\"tag\": \"a\\b\\f\\n\\r\\t\\u0001\\u001f\\u007fz\"") != std::string::npos,
              "JSON escapes all control characters and DEL");
        check(json.find("\"tag\": \"ok_\xC3\xA9_\\ufffd\\ufffd\\ufffd\"") != std::string::npos,
              "JSON preserves valid UTF-8 and replaces truncated/invalid bytes with \\ufffd");
        check(json.find("\"tag\": \"0123456789abcdefghijklmnopqrstu\"") != std::string::npos,
              "JSON emits safely truncated 31-byte tag");
        // Ensure zero raw unescaped control chars (< 0x20 other than \n used for pretty-printing).
        bool no_raw_ctrl = true;
        for (unsigned char c : json) {
            if (c < 0x20u && c != '\n') {
                no_raw_ctrl = false;
                break;
            }
            if (c == 0x7Fu) {
                no_raw_ctrl = false;
                break;
            }
        }
        check(no_raw_ctrl, "JSON output contains zero raw control or DEL bytes");
    }

    // 5. Concurrent single-writer + multi-reader wait-free stress test (zero tearing, strict ordering).
    {
        DiagTraceRing<256> ring;
        constexpr uint32_t kStressEvents = 200000;
        std::atomic<bool> writer_done{false};
        std::atomic<uint64_t> total_snapshots{0};
        std::atomic<uint64_t> total_events_verified{0};
        std::atomic<uint64_t> tearing_errors{0};
        std::atomic<uint64_t> ordering_errors{0};

        auto reader_fn = [&] {
            std::vector<DiagEvent> snap;
            std::vector<DiagEvent> msnap;
            uint64_t local_snaps = 0;
            uint64_t local_verified = 0;
            while (!writer_done.load(std::memory_order_acquire) || local_snaps < 16u) {
                ring.snapshot(snap);
                ring.snapshot_milestones(msnap);
                if (msnap.size() > DiagTraceRing<256>::milestone_capacity) {
                    ordering_errors.fetch_add(1u, std::memory_order_relaxed);
                }
                uint32_t prev_mseq = 0;
                for (const DiagEvent &mev : msnap) {
                    if (mev.seq == 0 || mev.seq > kStressEvents || mev.seq <= prev_mseq ||
                        !is_diag_milestone(mev.kind)) {
                        ordering_errors.fetch_add(1u, std::memory_order_relaxed);
                        break;
                    }
                    prev_mseq = mev.seq;
                }
                ++local_snaps;
                if (snap.size() > DiagTraceRing<256>::capacity) {
                    ordering_errors.fetch_add(1u, std::memory_order_relaxed);
                    continue;
                }
                uint32_t prev_seq = 0;
                for (const DiagEvent &ev : snap) {
                    if (ev.seq == 0 || ev.seq > kStressEvents || ev.seq <= prev_seq) {
                        ordering_errors.fetch_add(1u, std::memory_order_relaxed);
                        break;
                    }
                    prev_seq = ev.seq;
                    const uint32_t i = ev.seq - 1u;
                    char tag_buf[32];
                    const auto expected_tag = format_evt_tag(ev.seq, tag_buf);
                    const uint64_t expected_ts = static_cast<uint64_t>(ev.seq) * 1000u;
                    const auto expected_kind = static_cast<DiagKind>(1u + (i % 10u));
                    const uint8_t expected_flags = static_cast<uint8_t>((i * 37u) & 0xFFu);
                    const int32_t expected_arg0 = static_cast<int32_t>(i) - 100000;
                    const int32_t expected_arg1 = static_cast<int32_t>(~(i * 13u));
                    if (ev.timestamp_us != expected_ts || ev.kind != expected_kind || ev.flags != expected_flags ||
                        ev.reserved != 0 || ev.arg0 != expected_arg0 || ev.arg1 != expected_arg1 ||
                        ev.tag[31] != '\0' || std::string_view(ev.tag) != expected_tag) {
                        tearing_errors.fetch_add(1u, std::memory_order_relaxed);
                    }
                    ++local_verified;
                }
                if ((local_snaps & 0x3FFu) == 0u) {
                    const std::string j = DiagTraceRing<256>::format_json(snap, ring.total_recorded());
                    if (j.empty() || j.front() != '{') {
                        tearing_errors.fetch_add(1u, std::memory_order_relaxed);
                    }
                }
            }
            total_snapshots.fetch_add(local_snaps, std::memory_order_relaxed);
            total_events_verified.fetch_add(local_verified, std::memory_order_relaxed);
        };

        std::thread r1(reader_fn);
        std::thread r2(reader_fn);

        for (uint32_t i = 0; i < kStressEvents; ++i) {
            const uint32_t seq = i + 1u;
            char tag_buf[32];
            const auto tag = format_evt_tag(seq, tag_buf);
            ring.record(static_cast<uint64_t>(seq) * 1000u, static_cast<DiagKind>(1u + (i % 10u)),
                        static_cast<int32_t>(i) - 100000, static_cast<int32_t>(~(i * 13u)), tag,
                        static_cast<uint8_t>((i * 37u) & 0xFFu));
        }
        writer_done.store(true, std::memory_order_release);
        r1.join();
        r2.join();

        check(tearing_errors.load() == 0, "concurrent stress: zero torn events");
        check(ordering_errors.load() == 0, "concurrent stress: strict ascending seq order");
        check(total_snapshots.load() >= 32u, "concurrent stress: readers completed snapshots");
        check(total_events_verified.load() > 0u, "concurrent stress: verified live events");

        // Final quiescent snapshot must contain exact newest 256 events with zero gaps.
        std::vector<DiagEvent> final_snap;
        check(ring.snapshot(final_snap) == 256u, "final quiescent snapshot has all 256 newest events");
        check(final_snap.front().seq == kStressEvents - 255u && final_snap.back().seq == kStressEvents,
              "final quiescent snapshot seq range exact");
    }

    if (g_failures != 0) {
        std::fprintf(stderr, "diag-trace-test: %d failure(s)\n", g_failures);
        return EXIT_FAILURE;
    }
    std::puts("diag-trace-test: all passed");
    return EXIT_SUCCESS;
}
