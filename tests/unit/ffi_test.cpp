#include "asr/bundle_manifest.hpp"
#include "asr/transcriber.hpp"
#include "core/audio_io.hpp"
#include "core/sample_window.hpp"
#include "core/spsc_queue.hpp"
#include "ffi/dictate_ffi.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

extern "C" int dictate_c11_abi_smoke_check(void) DICTATE_NONBLOCKING;
extern "C" int dictate_c11_abi_cold_check(void);

namespace dictate::detail {
dictate_load_info_c make_load_info(const BundleInfo &inspected, Precision prec, const Transcriber &tr, double load_ms,
                                   double prep_ms) noexcept;
::dictate_loaded_model_c *create_test_loaded_model(std::unique_ptr<Transcriber> tr);
::dictate_engine_c *create_test_engine_at_cursor(size_t initial_cursor);
void test_set_engine_stream_gen(::dictate_engine_c *e, uint64_t gen);
uint64_t test_max_stream_gen();
bool test_try_acquire_producer(::dictate_engine_c *e, uint64_t stream_id);
void test_release_producer(::dictate_engine_c *e);
void test_emit_load_progress(::dictate_engine_c *e, uint32_t completed, uint32_t total, uint32_t warm,
                             dictate_load_phase_c phase);
void reset_segment_at_for_test(::dictate_engine_c *e, size_t target_write_cursor);
} // namespace dictate::detail

namespace {
namespace fs = std::filesystem;
dictate_loaded_model_c *exchange_raw(dictate_engine_c *eng, dictate_loaded_model_c *m, char *err, size_t err_cap) {
    dictate_loaded_model_c *in = m;
    dictate_loaded_model_c *ret = nullptr;
    const dictate_status_c st = dictate_engine_exchange_model(eng, &in, &ret, err, err_cap);
    return (st == DICTATE_OK) ? ret : in;
}

int failures = 0;

void check(bool ok, const char *what) {
    if (ok)
        return;
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++failures;
}

void touch_file(const fs::path &p, const char *content = "{}") {
    fs::create_directories(p.parent_path());
    std::ofstream f(p);
    f << content;
}

void make_mock_mlmodelc(const fs::path &dir) {
    touch_file(dir / "model.mil", "program(1.0) {}");
    touch_file(dir / "weights" / "weight.bin", "w");
}

void test_c11_and_realtime_primitives() {
    check(dictate_c11_abi_smoke_check() == 0, "C11 translation unit compiles & executes nonblocking FFI");
    check(dictate_c11_abi_cold_check() == 0, "C11 translation unit compiles & executes cold-path FFI");

    dictate::HighPassFilter cpp_hpf;
    dictate_hpf_c c_hpf{};
    dictate_hpf_reset(&c_hpf);
    std::vector<float> block(400, 0.f);
    for (size_t i = 0; i < block.size(); ++i) {
        block[i] = (i == 7) ? std::numeric_limits<float>::quiet_NaN() : float(std::sin(double(i) * 0.2) * 0.6);
    }
    std::vector<float> expected = block;
    double sq = 0.0;
    for (float &s : expected) {
        const double x = std::isfinite(s) ? double(s) : 0.0;
        s = cpp_hpf.process(x);
        sq += double(s) * double(s);
    }
    const float expected_rms = float(std::sqrt(sq / double(expected.size())));
    const float got_rms = dictate_hpf_process_block(&c_hpf, block.data(), block.size());
    check(std::fabs(expected_rms - got_rms) < 1e-6f, "FFI HPF RMS matches C++ HighPassFilter");
    bool samples_match = true;
    for (size_t i = 0; i < block.size(); ++i) {
        if (std::fabs(block[i] - expected[i]) > 1e-6f)
            samples_match = false;
    }
    check(samples_match, "FFI HPF sample outputs match C++ HighPassFilter bit-for-bit");

    // Verify unaligned fused PCM16LE -> Float32 + HPF matches separate PCM16LE decode + dictate_hpf_process_block.
    std::vector<uint8_t> unaligned_pcm(1 + 400 * 2, 0u);
    std::vector<float> ref_pcm_f32(400, 0.f);
    for (size_t i = 0; i < 400; ++i) {
        const auto s = static_cast<int16_t>((int(i * 173) % 65536) - 32768);
        const auto u = static_cast<uint16_t>(s);
        unaligned_pcm[1 + 2 * i] = uint8_t(u & 0xFFu);
        unaligned_pcm[1 + 2 * i + 1] = uint8_t((u >> 8u) & 0xFFu);
        ref_pcm_f32[i] = float(double(s) / 32768.0);
    }
    dictate_hpf_c hpf_ref{}, hpf_fused{};
    dictate_hpf_reset(&hpf_ref);
    dictate_hpf_reset(&hpf_fused);
    const float ref_pcm_rms = dictate_hpf_process_block(&hpf_ref, ref_pcm_f32.data(), ref_pcm_f32.size());
    std::vector<float> fused_pcm_f32(400, 0.f);
    const float fused_pcm_rms = dictate_hpf_process_pcm16le_block(&hpf_fused, unaligned_pcm.data() + 1,
                                                                  fused_pcm_f32.data(), fused_pcm_f32.size());
    check(std::fabs(ref_pcm_rms - fused_pcm_rms) < 1e-6f, "Fused unaligned PCM16LE HPF RMS matches reference");
    bool pcm_samples_match = true;
    for (size_t i = 0; i < ref_pcm_f32.size(); ++i) {
        if (std::fabs(ref_pcm_f32[i] - fused_pcm_f32[i]) > 1e-6f)
            pcm_samples_match = false;
    }
    check(pcm_samples_match, "Fused unaligned PCM16LE HPF samples match reference");

    dictate_poll_gate_c *gate = dictate_poll_gate_create(1280);
    check(gate != nullptr && (reinterpret_cast<uintptr_t>(gate) % 128u) == 0u,
          "poll gate heap allocation is 128 B Apple Silicon cache-line aligned");
    check(gate != nullptr && dictate_poll_gate_is_open(gate), "poll gate opens on create");

    auto check_conservation = [&](const char *label) {
        dictate_poll_gate_telemetry_c t{};
        dictate_poll_gate_telemetry(gate, &t);
        check(t.is_open && t.pushed == t.consumed + t.pending_samples, label);
    };

    // Exact 341-sample 48->16 kHz tap sequence matching AneAtomicPollGate / CoalescingPollGate eternal laws.
    check(!dictate_poll_gate_audio_arrived(gate, 341), "tap 1 (341 < 1280)");
    check_conservation("conservation after tap 1");
    check(!dictate_poll_gate_audio_arrived(gate, 341), "tap 2 (682 < 1280)");
    check(!dictate_poll_gate_audio_arrived(gate, 341), "tap 3 (1023 < 1280)");
    check(dictate_poll_gate_audio_arrived(gate, 341), "tap 4 (1364 >= 1280) wakes consumer");
    check(!dictate_poll_gate_audio_arrived(gate, 341), "pre-drain tap 5 merges into pending while in-flight");
    dictate_poll_gate_telemetry_c tel{};
    check(dictate_consume_pending_samples(gate, &tel) == 1705u,
          "dictate_consume_pending_samples drains exact 1705 pre-drain samples at causal cut");
    check(tel.pushed == 1705u && tel.consumed == 1705u && tel.dropped == 0u && tel.pending_samples == 0u &&
              tel.scheduled_polls == 1u && tel.coalesced_hops == 0u && tel.is_open && tel.is_in_flight,
          "causal drain telemetry reports exact pushed/dropped/consumed & 0 coalesced hops");
    check(!dictate_poll_gate_poll_finished(gate),
          "poll_finished sees 0 post-drain samples (zero phantom post-inference wakeup)");
    check_conservation("conservation after pass 1 finish");

    // Multi-hop in-flight coalescing + 341-sample sub-hop remainder preservation across poll_finished.
    check(dictate_poll_gate_audio_arrived(gate, 1280), "hop 0 wakes pass 2");
    check(dictate_consume_pending_samples(gate, nullptr) == 1280u, "pass 2 drains 1280 samples");
    for (int i = 0; i < 8; ++i) {
        check(!dictate_poll_gate_audio_arrived(gate, 341), "in-flight taps coalesce without duplicate polls");
    }
    dictate_poll_gate_telemetry(gate, &tel);
    check(tel.coalesced_hops == 2u && tel.pending_samples == 2728u && tel.pushed == tel.consumed + tel.pending_samples,
          "8x341=2728 in-flight samples record exactly 2 coalesced hops");
    check(dictate_poll_gate_poll_finished(gate),
          "poll_finished reschedules single coalesced pass covering 2728 pending samples");
    check(dictate_consume_pending_samples(gate, &tel) == 2728u && tel.scheduled_polls == 3u,
          "pass 3 drains all 2728 coalesced samples");
    check(!dictate_poll_gate_audio_arrived(gate, 341), "sub-hop 341 remainder arrives during pass 3");
    check(!dictate_poll_gate_poll_finished(gate), "pass 3 finishes into idle without wiping sub-hop remainder");
    dictate_poll_gate_telemetry(gate, &tel);
    check(!tel.is_in_flight && tel.pending_samples == 341u && tel.pushed == tel.consumed + tel.pending_samples,
          "341-sample sub-hop remainder preserved across poll_finished");
    check(dictate_poll_gate_audio_arrived(gate, 939), "341 preserved + 939 new = 1280 triggers exact next hop");

    // Closing gate records unconsumed pending samples on the consumer line (closed_discarded) without mutating
    // producer.dropped_samples or double-counting already-pushed samples (idempotent double-close).
    const uint64_t arrived_before_close = tel.pushed + 939u; // 341 + 939 = 1280 pending at close
    dictate_poll_gate_close(gate);
    dictate_poll_gate_close(gate);
    dictate_poll_gate_telemetry(gate, &tel);
    const uint64_t closed_disc = dictate_poll_gate_closed_discarded(gate);
    check(!tel.is_open && tel.pending_samples == 0u && tel.dropped == 0u && closed_disc == 1280u &&
              tel.pushed == tel.consumed + closed_disc && tel.pushed + tel.dropped == arrived_before_close,
          "close tracks 1280 unconsumed samples in closed_discarded without double-counting in dropped");
    check(!dictate_poll_gate_audio_arrived(gate, 512), "closed gate rejects audio");
    check(dictate_consume_pending_samples(gate, &tel) == 0u && tel.dropped == 512u &&
              dictate_poll_gate_closed_discarded(gate) == 1280u &&
              tel.pushed + tel.dropped == arrived_before_close + 512u &&
              tel.consumed + tel.pending_samples + dictate_poll_gate_closed_discarded(gate) + tel.dropped ==
                  arrived_before_close + 512u,
          "post-close arrivals increment dropped without double-counting close-discarded samples");
    dictate_poll_gate_destroy(gate);

    // P2.1: Oversized sample counts (kSamplesMask+1, 1ULL<<63, SIZE_MAX) saturate safely without setting closed bit.
    {
        check(dictate_poll_gate_create(size_t(1) << 62) == nullptr,
              "poll gate rejects unsupported hop_samples > kSamplesMask");
        dictate_poll_gate_c *sat_gate = dictate_poll_gate_create(1280);
        check(sat_gate != nullptr && dictate_poll_gate_is_open(sat_gate), "saturation gate opens");
        constexpr uint64_t kMask = (uint64_t(1) << 62) - 1u;
        const uint64_t adversarial_counts[] = {0u, 1u, kMask - 1u, kMask, kMask + 1u, uint64_t(1) << 63, SIZE_MAX};
        for (const uint64_t cnt : adversarial_counts) {
            (void)dictate_poll_gate_audio_arrived(sat_gate, size_t(cnt));
            dictate_poll_gate_telemetry_c st{};
            dictate_poll_gate_telemetry(sat_gate, &st);
            check(dictate_poll_gate_is_open(sat_gate) && st.is_open && st.pending_samples <= kMask,
                  "poll_gate_audio_arrived never corrupts kClosed bit on oversized counts");
            if (st.pending_samples > 0) {
                (void)dictate_consume_pending_samples(sat_gate, nullptr);
                (void)dictate_poll_gate_poll_finished(sat_gate);
            }
        }
        // Specific 1ULL << 63 from clean state must saturate pending_samples to kMask, remain open, and count overflow.
        dictate_poll_gate_c *g63 = dictate_poll_gate_create(1280);
        check(dictate_poll_gate_audio_arrived(g63, size_t(uint64_t(1) << 63)),
              "1ULL<<63 arrival on fresh gate schedules poll");
        dictate_poll_gate_telemetry_c t63{};
        dictate_poll_gate_telemetry(g63, &t63);
        check(t63.is_open && t63.is_in_flight && t63.pending_samples == kMask && t63.pushed == kMask &&
                  t63.dropped == (uint64_t(1) << 63) - kMask,
              "1ULL<<63 arrival saturates at kMask without wrapping or closing gate");
        dictate_poll_gate_destroy(g63);
        dictate_poll_gate_destroy(sat_gate);
    }

    dictate_speech_ring_c *ring = dictate_speech_ring_create();
    check(ring != nullptr && (reinterpret_cast<uintptr_t>(ring) % 128u) == 0u,
          "speech ring heap allocation is 128 B Apple Silicon cache-line aligned");
    check(dictate_speech_ring_dropped(nullptr) == 0u && dictate_speech_ring_dropped(ring) == 0u,
          "fresh speech ring has 0 dropped samples");
    const float dirty[5] = {0.5f, -2.5f, 3.0f, std::numeric_limits<float>::quiet_NaN(),
                            std::numeric_limits<float>::infinity()};
    check(dictate_speech_ring_push(ring, dirty, 5, 0.42f) == 5, "speech ring accepts 5 samples");
    float out[5]{};
    float out_rms = 0.f;
    check(dictate_speech_ring_drain(ring, out, 5, &out_rms) == 5, "speech ring drains 5 samples");
    check(out[0] == 0.5f && out[1] == -1.f && out[2] == 1.f && out[3] == 0.f && out[4] == 0.f &&
              std::fabs(out_rms - 0.42f) < 1e-6f,
          "speech ring sanitizes NaN/Inf/out-of-range values");
    std::vector<float> big(65536 + 123, 0.25f);
    check(dictate_speech_ring_push(ring, big.data(), big.size(), 0.25f) == 65536,
          "speech ring caps push at 65536 capacity without blocking");
    check(dictate_speech_ring_dropped(ring) == 123,
          "speech ring counts all 123 overflowed samples");
    dictate_speech_ring_reset(ring);
    check(dictate_speech_ring_push(ring, dirty, 2, 0.1f) == 2 && dictate_speech_ring_dropped(ring) == 123,
          "speech ring reusable after reset while preserving monotonic dropped count");
    dictate_speech_ring_destroy(ring);

    dictate::SpscSampleRing spsc;
    const float seg_samples[6] = {0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f};
    check(spsc.push_sanitized(seg_samples, 4) == 4, "push 4 pre-reset samples");
    const size_t cut_cursor = spsc.write_cursor();
    check(spsc.push_sanitized(seg_samples + 4, 2) == 2 && spsc.available() == 6, "push 2 post-reset samples");
    check(spsc.discard_up_to(cut_cursor) == 4 && spsc.available() == 2,
          "discard_up_to drops pre-reset samples up to cursor while preserving post-reset tail");
    check(spsc.discard_up_to(cut_cursor) == 0 && spsc.available() == 2,
          "discard_up_to is idempotent after consumer already drained past cursor");
    dictate::SampleWindow tail_win;
    tail_win.reset(dictate::SampleWindow::Mode::unbounded, 0);
    check(spsc.drain(tail_win) == 2 && tail_win.snapshot(0).size() == 2 &&
              std::fabs(tail_win.snapshot(0)[0] - 0.5f) < 1e-6f,
          "preserved post-reset samples drain intact");

    dictate_engine_c *eng = dictate_engine_create();
    check(eng != nullptr && !dictate_engine_is_model_loaded(eng) && !dictate_engine_is_streaming(eng) &&
              dictate_engine_available_samples(eng) == 0 && dictate_engine_write_cursor(eng) == 0 &&
              dictate_engine_current_segment_epoch(eng) == 0u,
          "fresh engine is unloaded, idle, and at segment_epoch 0");
    dictate::detail::reset_segment_at_for_test(eng, 128);
    check(dictate_engine_current_segment_epoch(eng) == 0u,
          "legacy dictate_engine_reset_segment is a no-op when not streaming");
    const uint64_t ep1 = dictate_engine_reset_segment(eng);
    check(ep1 == 1u && dictate_engine_current_segment_epoch(eng) == 1u, "dictate_reset_segment returns monotonic epoch 1");
    char err[256]{};
    check(dictate_engine_start_stream(eng, "en", true, err, sizeof(err)) == 10 && std::strlen(err) > 0,
          "starting stream without model returns error 10");
    dictate_poll_snapshot_c snap{};
    dictate_engine_poll_stream(eng, 0u, nullptr, &snap);
    check(snap.is_finished && std::strcmp(snap.phase_name, "idle") == 0 && snap.segment_epoch == 1u,
          "poll_stream applies pending segment_epoch 1 and reports finished/idle");
    dictate_poll_snapshot_free(&snap);

    const uint64_t ep2 = dictate_engine_reset_segment(eng);
    const uint64_t ep3 = dictate_engine_reset_segment(eng);
    check(ep2 == 2u && ep3 == 3u && dictate_engine_current_segment_epoch(eng) == 3u, "rapid dictate_reset_segment calls advance epoch strictly monotonically");
    dictate_engine_apply_pending_segment_reset(eng);
    dictate_engine_poll_stream(eng, 0u, nullptr, &snap);
    check(snap.segment_epoch == 3u, "apply_pending_segment_reset advances active snapshot epoch to 3");
    dictate_poll_snapshot_free(&snap);

    const uint64_t ep4 = dictate_engine_reset_segment(eng);
    check(ep4 == 4u, "fourth dictate_reset_segment returns epoch 4");
    dictate_engine_stop_stream(eng, &snap);
    check(snap.is_finished && snap.segment_epoch == 4u, "stop_stream applies pending segment_epoch 4");
    dictate_poll_snapshot_free(&snap);

    // Concurrent wait-free dictate_reset_segment from multiple caller threads must be strictly race-free.
    constexpr uint64_t resets_per_thread = 50u;
    bool mono_a = true;
    bool mono_b = true;
    std::thread resetter_a([&] {
        uint64_t prev = 0;
        for (uint64_t i = 0; i < resets_per_thread; ++i) {
            const uint64_t next = dictate_engine_reset_segment(eng);
            if (next <= prev)
                mono_a = false;
            prev = next;
        }
    });
    std::thread resetter_b([&] {
        uint64_t prev = 0;
        for (uint64_t i = 0; i < resets_per_thread; ++i) {
            const uint64_t next = dictate_engine_reset_segment(eng);
            if (next <= prev)
                mono_b = false;
            prev = next;
        }
    });
    resetter_a.join();
    resetter_b.join();
    check(mono_a && mono_b, "concurrent dictate_reset_segment calls are strictly monotonic per thread");
    check(dictate_engine_current_segment_epoch(eng) == 4u + 2u * resets_per_thread,
          "concurrent dictate_reset_segment preserves exact monotonic epoch count");
    dictate_engine_poll_stream(eng, 0u, nullptr, &snap);
    check(snap.segment_epoch == 4u + 2u * resets_per_thread,
          "poll_stream catches up to final concurrent segment_epoch");
    dictate_poll_snapshot_free(&snap);
    dictate_engine_destroy(eng);

    dictate_diag_trace_c *trace = dictate_diag_trace_create();
    check(trace != nullptr && (reinterpret_cast<uintptr_t>(trace) % 128u) == 0u,
          "diag trace FFI handle is 128 B cache-line aligned");
    dictate_diag_trace_record(trace, 1234u, DICTATE_DIAG_MIC_START, 16000, 1, "live", 0u);
    dictate_diag_trace_record(trace, 2345u, DICTATE_DIAG_ASR_EVAL, 42, 1000, "tick", 0u);
    check(dictate_diag_trace_total_recorded(trace) == 2u, "diag trace FFI records 2 events");
    char *trace_json = dictate_diag_trace_format_json(trace);
    check(trace_json != nullptr && std::strstr(trace_json, "\"kind\": \"mic_start\"") != nullptr &&
              std::strstr(trace_json, "\"tag\": \"tick\"") != nullptr,
          "diag trace FFI formats RFC 8259 JSON");
    dictate_free_string(trace_json);
    dictate_diag_trace_clear(trace);
    dictate_diag_trace_destroy(trace);

    dictate_voice_cmd_c *vcmd = dictate_voice_cmd_create();
    check(vcmd != nullptr, "voice cmd FFI creates processor");
    dictate_voice_edit_c edit{};
    dictate_voice_cmd_process(vcmd, "Hi \xf0\x9f\x9a\x80", true, &edit);
    check(edit.command == DICTATE_VOICE_CMD_NONE && edit.erase_utf8_chars == 0 && edit.erase_utf16_units == 0 &&
              edit.insert_text && std::strcmp(edit.insert_text, "Hi \xf0\x9f\x9a\x80") == 0,
          "voice cmd FFI passes through normal span");
    dictate_voice_edit_free(&edit);
    dictate_voice_cmd_process(vcmd, "Scratch that.", true, &edit);
    check(edit.command == DICTATE_VOICE_CMD_SCRATCH_THAT && edit.erase_utf8_chars == 4 && edit.erase_utf16_units == 5 &&
              edit.insert_text && edit.insert_text[0] == '\0',
          "voice cmd FFI computes exact UTF-8/UTF-16 erase counts for emoji");
    dictate_voice_edit_free(&edit);
    dictate_voice_cmd_reset(vcmd);
    dictate_voice_cmd_destroy(vcmd);
}

void test_concurrent_spsc_and_poll_gate_under_tsan() {
    dictate_speech_ring_c *ring = dictate_speech_ring_create();
    dictate_poll_gate_c *gate = dictate_poll_gate_create(256);
    constexpr size_t total_chunks = 800;
    constexpr size_t chunk_len = 128;
    std::atomic<bool> producer_done{false};
    std::atomic<size_t> pushed_total{0};
    std::atomic<size_t> drained_total{0};
    std::atomic<size_t> polls_triggered{0};
    std::atomic<size_t> polls_handled{0};

    std::thread producer([&] {
        float chunk[chunk_len];
        for (size_t c = 0; c < total_chunks; ++c) {
            for (size_t i = 0; i < chunk_len; ++i)
                chunk[i] = float((c + i) % 31) / 32.f;
            size_t off = 0;
            while (off < chunk_len) {
                const size_t k = dictate_speech_ring_push(ring, chunk + off, chunk_len - off, 0.25f);
                off += k;
                if (k == 0)
                    std::this_thread::yield();
            }
            pushed_total.fetch_add(chunk_len, std::memory_order_relaxed);
            if (dictate_poll_gate_audio_arrived(gate, chunk_len))
                polls_triggered.fetch_add(1, std::memory_order_release);
        }
        producer_done.store(true, std::memory_order_release);
    });

    std::thread consumer([&] {
        float dst[256];
        float rms = 0.f;
        for (;;) {
            const bool done = producer_done.load(std::memory_order_acquire);
            const size_t scheduled = polls_triggered.load(std::memory_order_acquire);
            const size_t handled = polls_handled.load(std::memory_order_relaxed);
            if (scheduled > handled) {
                (void)dictate_consume_pending_samples(gate, nullptr);
                polls_handled.store(handled + 1, std::memory_order_relaxed);
                if (dictate_poll_gate_poll_finished(gate))
                    polls_triggered.fetch_add(1, std::memory_order_release);
            }
            const size_t got = dictate_speech_ring_drain(ring, dst, 256, &rms);
            drained_total.fetch_add(got, std::memory_order_relaxed);
            if (done && got == 0 && polls_triggered.load(std::memory_order_acquire) == polls_handled.load(std::memory_order_relaxed))
                break;
            if (got == 0 && scheduled == handled)
                std::this_thread::yield();
        }
    });

    producer.join();
    consumer.join();
    (void)dictate_consume_pending_samples(gate, nullptr);
    dictate_poll_gate_telemetry_c tel{};
    dictate_poll_gate_telemetry(gate, &tel);
    check(pushed_total.load() == total_chunks * chunk_len && drained_total.load() == pushed_total.load(),
          "concurrent SPSC speech ring transfers 100% of samples lossless without races");
    check(polls_triggered.load() >= 1 && tel.pushed == total_chunks * chunk_len && tel.consumed == tel.pushed &&
              tel.dropped == 0u && tel.pending_samples == 0u,
          "concurrent poll gate conserves 100% of samples across causal consume_pending_samples drains");
    dictate_poll_gate_destroy(gate);
    dictate_speech_ring_destroy(ring);
}

void test_bundle_manifest_and_staged_cohere_resolution() {
    const fs::path base = fs::temp_directory_path() / "ane_dictate_bundle_manifest_test";
    std::error_code ec;
    fs::remove_all(base, ec);

    const fs::path c2b = base / "cohere2b" / "coreml_q4";
    make_mock_mlmodelc(c2b / "encoder_s0_t112.mlmodelc");
    make_mock_mlmodelc(c2b / "encoder_s1_t112.mlmodelc");
    make_mock_mlmodelc(c2b / "encoder_s2_t112.mlmodelc");
    make_mock_mlmodelc(c2b / "encoder_s0_t32.mlmodelc");
    make_mock_mlmodelc(c2b / "encoder.mlmodelc");
    touch_file(c2b / "cpu_head.safetensors", "head");
    touch_file(c2b / "cohere_vocab.json", "{}");
    touch_file(c2b / "tokenizer.vocab", "stale");
    touch_file(c2b / "bundle_manifest.json",
               "{\"schema_version\": 1, \"model_family\": \"cohere\", \"stages\": 3, \"encoder_layout\": \"staged_chain\"}");

    check(dictate::has_valid_coreml_bundle((base / "cohere2b").string(), dictate::Precision::q4),
          "has_valid_coreml_bundle detects K-stage Cohere 2.0B bundle without encoder_t112.mlmodelc");
    const auto info = dictate::inspect_coreml_bundle((base / "cohere2b").string(), dictate::Precision::q4, true);
    check(info.has_value() && info->family == dictate::ModelFamily::cohere &&
              info->layout == dictate::EncoderLayout::staged_chain && info->stage_count == 3 && info->from_manifest,
          "inspect_coreml_bundle resolves 3-stage Cohere manifest accurately");

    std::set<std::string> stale;
    dictate_visit_stale_ios_entries(
        c2b.string().c_str(),
        +[](const char *name, void *ctx) { static_cast<std::set<std::string> *>(ctx)->insert(name); }, &stale);
    check(stale.count("encoder.mlmodelc") == 1 && stale.count("tokenizer.vocab") == 1 &&
              stale.count("encoder_s0_t32.mlmodelc") == 1 && stale.count("encoder_s0_t112.mlmodelc") == 0 &&
              stale.count("encoder_s2_t112.mlmodelc") == 0,
          "stale_ios_bundle_entries purges stale Parakeet + t32 stages while protecting s0..s2_t112");

    // Adversarial: truncated 3-stage bundle (manifest says stages: 3, only s0..s1 present) MUST fail closed!
    fs::remove_all(c2b / "encoder_s2_t112.mlmodelc", ec);
    check(!dictate::has_valid_coreml_bundle((base / "cohere2b").string(), dictate::Precision::q4),
          "truncated 3-stage bundle missing encoder_s2_t112 fails closed against manifest stages=3");

    // Shared-weight MultiFunction 3-stage bundle (encoder_s0..s2.mlmodelc) resolves with both t32 and t112 buckets.
    const fs::path cmf = base / "cohere2b_mf" / "coreml_q4";
    make_mock_mlmodelc(cmf / "encoder_s0.mlmodelc");
    make_mock_mlmodelc(cmf / "encoder_s1.mlmodelc");
    make_mock_mlmodelc(cmf / "encoder_s2.mlmodelc");
    touch_file(cmf / "cpu_head.safetensors", "head");
    touch_file(cmf / "cohere_vocab.json", "{}");
    const auto mf_info = dictate::inspect_coreml_bundle((base / "cohere2b_mf").string(), dictate::Precision::q4, true);
    check(mf_info.has_value() && mf_info->family == dictate::ModelFamily::cohere &&
              mf_info->layout == dictate::EncoderLayout::staged_chain && mf_info->stage_count == 3 &&
              mf_info->has_t112_bucket && mf_info->has_t32_bucket,
          "inspect_coreml_bundle resolves shared-weight MultiFunction 3-stage Cohere bundle with both buckets");
    if (mf_info.has_value()) {
        class BucketMockTranscriber final : public dictate::Transcriber {
            bool has_t32_ = false;
          public:
            explicit BucketMockTranscriber(bool has_t32) : has_t32_(has_t32) {
                std::memcpy(load_timing_.mode, "parallel_warm", 14);
                load_timing_.e5_warm = true;
                load_timing_.head_overlapped = true;
                load_timing_.t32_skipped_cold = !has_t32;
                load_timing_.e5_hk_ms = 12.5;
                load_timing_.rdadvise_ms = 4.0;
                load_timing_.t112_ms = 1600.0;
                load_timing_.stage_ms[0] = 350.0;
                load_timing_.stage_ms[1] = 600.0;
                load_timing_.stage_ms[2] = 650.0;
                load_timing_.stage_ms_count = 3;
                load_timing_.head_ms = 180.0;
                load_timing_.overlap_ms = 1620.0;
                load_timing_.avail_mb = 4096.0;
                load_timing_.footprint_mb = 55.5;
            }
            const char *encoder_device() const override { return "test"; }
            bool has_t32_bucket() const noexcept override { return has_t32_; }
          protected:
            std::string transcribe(const float *, size_t, dictate::Language) override { return ""; }
        };
        const BucketMockTranscriber gated_tr(false);
        const BucketMockTranscriber dual_tr(true);
        const dictate_load_info_c gated_info =
            dictate::detail::make_load_info(*mf_info, dictate::Precision::q4, gated_tr, 10.0, 2.0);
        const dictate_load_info_c dual_info =
            dictate::detail::make_load_info(*mf_info, dictate::Precision::q4, dual_tr, 12.0, 2.0);
        check(!gated_info.has_t32_bucket && gated_info.has_t112_bucket && dual_info.has_t32_bucket &&
                  dual_info.has_t112_bucket,
              "dictate_load_info_c::has_t32_bucket reflects actual loaded small_ bucket rather than disk presence");
        check(std::strcmp(gated_info.load_mode, "parallel_warm") == 0 && gated_info.e5_warm &&
                  gated_info.head_overlapped && gated_info.t32_skipped_cold && gated_info.stage_ms_count == 3u &&
                  std::fabs(gated_info.stage_ms[2] - 650.0) < 1e-6 &&
                  std::fabs(gated_info.cpu_head_ms - 180.0) < 1e-6 &&
                  std::fabs(gated_info.footprint_mb - 55.5) < 1e-6,
              "dictate_load_info_c propagates structured per-stage LoadTiming fields losslessly");
    }

    // Single-stage MultiFunction bundle (encoder.mlmodelc) resolves as dual_bucket with stage_count == 1
    // and is NOT marked stale by stale_ios_bundle_entries(); stale encoder_t32/tokenizer.vocab still are.
    const fs::path cmf1 = base / "cohere_mf_1stage" / "coreml_q4";
    make_mock_mlmodelc(cmf1 / "encoder.mlmodelc");
    make_mock_mlmodelc(cmf1 / "encoder_t32.mlmodelc");
    touch_file(cmf1 / "cpu_head.safetensors", "head");
    touch_file(cmf1 / "cohere_vocab.json", "{}");
    touch_file(cmf1 / "tokenizer.vocab", "stale");
    const auto mf1_info =
        dictate::inspect_coreml_bundle((base / "cohere_mf_1stage").string(), dictate::Precision::q4, true);
    check(mf1_info.has_value() && mf1_info->layout == dictate::EncoderLayout::dual_bucket &&
              mf1_info->stage_count == 1 && mf1_info->has_t112_bucket && mf1_info->has_t32_bucket &&
              !mf1_info->has_shared_encoder,
          "inspect_coreml_bundle resolves single-stage MultiFunction encoder.mlmodelc as dual_bucket");
    std::set<std::string> mf1_stale;
    dictate_visit_stale_ios_entries(
        cmf1.string().c_str(),
        +[](const char *name, void *ctx) { static_cast<std::set<std::string> *>(ctx)->insert(name); }, &mf1_stale);
    check(mf1_stale.count("encoder.mlmodelc") == 0 && mf1_stale.count("encoder_t32.mlmodelc") == 1 &&
              mf1_stale.count("tokenizer.vocab") == 1,
          "stale_ios_bundle_entries protects active single-stage encoder.mlmodelc while purging stale leftovers");

    // When encoder_t112.mlmodelc IS present alongside encoder.mlmodelc, encoder_t112 is active and encoder.mlmodelc is stale.
    make_mock_mlmodelc(cmf1 / "encoder_t112.mlmodelc");
    std::set<std::string> legacy_stale;
    dictate_visit_stale_ios_entries(
        cmf1.string().c_str(),
        +[](const char *name, void *ctx) { static_cast<std::set<std::string> *>(ctx)->insert(name); }, &legacy_stale);
    check(legacy_stale.count("encoder.mlmodelc") == 1 && legacy_stale.count("encoder_t112.mlmodelc") == 0,
          "stale_ios_bundle_entries flags encoder.mlmodelc when encoder_t112.mlmodelc is active");

    // Adversarial: gapped stage chain (s0 + s2 without s1, no manifest) MUST fail closed!
    const fs::path gapped = base / "gapped" / "coreml_q4";
    make_mock_mlmodelc(gapped / "encoder_s0_t112.mlmodelc");
    make_mock_mlmodelc(gapped / "encoder_s2_t112.mlmodelc");
    touch_file(gapped / "cpu_head.safetensors", "head");
    touch_file(gapped / "cohere_vocab.json", "{}");
    check(!dictate::has_valid_coreml_bundle((base / "gapped").string(), dictate::Precision::q4),
          "gapped stage chain (s0 + s2 without s1) fails closed");

    // Adversarial: Cohere bundle missing cohere_vocab.json MUST fail closed!
    const fs::path no_vocab = base / "cohere_novocab" / "coreml_q4";
    make_mock_mlmodelc(no_vocab / "encoder_t112.mlmodelc");
    touch_file(no_vocab / "cpu_head.safetensors", "head");
    check(!dictate::has_valid_coreml_bundle((base / "cohere_novocab").string(), dictate::Precision::q4),
          "Cohere bundle without cohere_vocab.json fails closed");
    touch_file(no_vocab / "cohere_vocab.json", "{}");
    check(dictate::has_valid_coreml_bundle((base / "cohere_novocab").string(), dictate::Precision::q4),
          "Cohere bundle with cohere_vocab.json + encoder_t112 + cpu_head validates cleanly");

    const fs::path uncomp = base / "uncompiled" / "coreml_q4";
    fs::create_directories(uncomp / "encoder_t112.mlpackage");
    dictate_engine_c *eng = dictate_engine_create();
    char err[512]{};
    int err_code = 0;
    dictate_loaded_model_c *m =
        dictate_model_load((base / "uncompiled").string().c_str(), DICTATE_PRECISION_Q4, false, nullptr, err,
                           sizeof(err), &err_code);
    check(m == nullptr && err_code == 2 && std::strstr(err, "uncompiled .mlpackage") != nullptr,
          "dictate_model_load rejects uncompiled .mlpackage with code 2");

    const fs::path uncomp_mf = base / "uncompiled_mf" / "coreml_q4";
    fs::create_directories(uncomp_mf / "encoder_s0.mlpackage");
    std::memset(err, 0, sizeof(err));
    err_code = 0;
    dictate_loaded_model_c *m_mf =
        dictate_model_load((base / "uncompiled_mf").string().c_str(), DICTATE_PRECISION_Q4, false, nullptr, err,
                           sizeof(err), &err_code);
    check(m_mf == nullptr && err_code == 2 && std::strstr(err, "uncompiled .mlpackage") != nullptr,
          "dictate_model_load rejects uncompiled MultiFunction encoder_s0.mlpackage with code 2");
    dictate_engine_destroy(eng);

    // Full C99 FFI manifest parser & directory inspector parity checks (replaces duplicated Swift JSON parser).
    const std::string valid_sha = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    const std::string strict_3stage_json = std::string(
        "{"
        "\"schema_version\": 1,"
        "\"model_family\": \"cohere\","
        "\"model_type\": \"cohere_asr_v2\","
        "\"precision\": \"q4\","
        "\"encoder_layout\": \"staged_chain\","
        "\"stages\": 3,"
        "\"buckets\": [112],"
        "\"head_file\": \"cpu_head.safetensors\","
        "\"vocab_file\": \"cohere_vocab.json\","
        "\"files\": {"
        "  \"encoder_s2_t112.mlmodelc/model.mil\": {\"bytes\": 300, \"sha256\": \"" + valid_sha + "\"},"
        "  \"cohere_vocab.json\": {\"bytes\": 100, \"sha256\": \"" + valid_sha + "\"},"
        "  \"cpu_head.safetensors\": {\"bytes\": 200, \"sha256\": \"" + valid_sha + "\"},"
        "  \"encoder_s0_t112.mlmodelc/model.mil\": {\"bytes\": 400, \"sha256\": \"" + valid_sha + "\"},"
        "  \"encoder_s1_t112.mlmodelc/coremldata.bin\": {\"bytes\": 500, \"sha256\": \"" + valid_sha + "\"}"
        "}"
        "}");

    dictate_bundle_manifest_c parsed{};
    char mf_err[512]{};
    const dictate_manifest_err_c parse_rc = dictate_parse_bundle_manifest(
        strict_3stage_json.data(), strict_3stage_json.size(), &parsed, mf_err, sizeof(mf_err));
    check(parse_rc == DICTATE_MANIFEST_OK && !parsed.has_bundle_info && parsed.has_parsed_manifest &&
              parsed.schema_version == 1u && std::strcmp(parsed.model_family, "cohere") == 0 &&
              std::strcmp(parsed.model_type, "cohere_asr_v2") == 0 && parsed.precision == DICTATE_PRECISION_Q4 &&
              std::strcmp(parsed.precision_name, "q4") == 0 &&
              std::strcmp(parsed.encoder_layout, "staged_chain") == 0 && parsed.stages == 3u &&
              parsed.bucket_count == 1u && parsed.buckets != nullptr && parsed.buckets[0] == 112 &&
              std::strcmp(parsed.head_file, "cpu_head.safetensors") == 0 &&
              std::strcmp(parsed.vocab_file, "cohere_vocab.json") == 0 && parsed.file_count == 5u &&
              parsed.files != nullptr && parsed.total_bytes == 1500u,
          "dictate_parse_bundle_manifest parses strict 3-stage Cohere v1 manifest accurately");
    if (parsed.file_count == 5u && parsed.files != nullptr) {
        check(std::strcmp(parsed.files[0].rel_path, "cohere_vocab.json") == 0 && parsed.files[0].bytes == 100u &&
                  std::strcmp(parsed.files[0].sha256, valid_sha.c_str()) == 0 &&
                  std::strcmp(parsed.files[4].rel_path, "encoder_s2_t112.mlmodelc/model.mil") == 0 &&
                  parsed.files[4].bytes == 300u,
              "dictate_parse_bundle_manifest returns lexicographically sorted files with exact bytes & sha256");
    }
    dictate_bundle_manifest_free(&parsed);
    dictate_bundle_manifest_free(&parsed); // idempotent double-free

    // Shared-weight 3-stage MultiFunction manifest (encoder_s{0,1,2}.mlmodelc, buckets [32, 112]).
    const std::string strict_3stage_mf_json = std::string(
        "{"
        "\"schema_version\": 1,"
        "\"model_family\": \"cohere\","
        "\"model_type\": \"cohere_asr_v2\","
        "\"precision\": \"q4\","
        "\"encoder_layout\": \"staged_chain\","
        "\"stages\": 3,"
        "\"buckets\": [32, 112],"
        "\"head_file\": \"cpu_head.safetensors\","
        "\"vocab_file\": \"cohere_vocab.json\","
        "\"files\": {"
        "  \"cohere_vocab.json\": {\"bytes\": 100, \"sha256\": \"" + valid_sha + "\"},"
        "  \"cpu_head.safetensors\": {\"bytes\": 200, \"sha256\": \"" + valid_sha + "\"},"
        "  \"encoder_s0.mlmodelc/model.mil\": {\"bytes\": 400, \"sha256\": \"" + valid_sha + "\"},"
        "  \"encoder_s1.mlmodelc/model.mil\": {\"bytes\": 500, \"sha256\": \"" + valid_sha + "\"},"
        "  \"encoder_s2.mlmodelc/model.mil\": {\"bytes\": 300, \"sha256\": \"" + valid_sha + "\"}"
        "}"
        "}");
    const dictate_manifest_err_c mf_parse_rc = dictate_parse_bundle_manifest(
        strict_3stage_mf_json.data(), strict_3stage_mf_json.size(), &parsed, mf_err, sizeof(mf_err));
    check(mf_parse_rc == DICTATE_MANIFEST_OK && parsed.has_parsed_manifest && parsed.stages == 3u &&
              parsed.bucket_count == 2u && parsed.buckets != nullptr && parsed.buckets[0] == 32 &&
              parsed.buckets[1] == 112 && parsed.file_count == 5u,
          "dictate_parse_bundle_manifest accepts shared-weight 3-stage MultiFunction manifest");
    dictate_bundle_manifest_free(&parsed);

    // Path safety & SHA-256 hex helpers.
    const char *bad_paths[] = {"", "bundle_manifest.json", "/etc/passwd", "../escape", "a/../../b",
                               "./cpu_head.safetensors", "a//b", "a\\b", "dir/", "bad\afile"};
    for (const char *bp : bad_paths) {
        check(!dictate_is_safe_manifest_rel_path(bp), "dictate_is_safe_manifest_rel_path rejects unsafe path");
    }
    check(dictate_is_safe_manifest_rel_path("encoder_s0_t112.mlmodelc/weights/weight.bin"),
          "dictate_is_safe_manifest_rel_path accepts safe nested bundle path");
    check(dictate_is_valid_sha256_hex(valid_sha.c_str()) && !dictate_is_valid_sha256_hex("abc") &&
              !dictate_is_valid_sha256_hex("0123456789ABCDEF0123456789abcdef0123456789abcdef0123456789abcdef"),
          "dictate_is_valid_sha256_hex enforces 64 lowercase hex digits");

    // Adversarial JSON-escaped \u002e\u002e path traversal must return DICTATE_MANIFEST_ERR_UNSAFE_PATH.
    const std::string escaped_traversal_json = std::string(
        "{\"schema_version\": 1, \"model_family\": \"cohere\", \"precision\": \"q4\", \"stages\": 1, "
        "\"head_file\": \"cpu_head.safetensors\", \"vocab_file\": \"cohere_vocab.json\", \"files\": {"
        "\"\\u002e\\u002e/pwn.bin\": {\"bytes\": 4, \"sha256\": \"" + valid_sha + "\"}, "
        "\"cohere_vocab.json\": {\"bytes\": 4, \"sha256\": \"" + valid_sha + "\"}, "
        "\"cpu_head.safetensors\": {\"bytes\": 4, \"sha256\": \"" + valid_sha + "\"}, "
        "\"encoder_t112.mlmodelc/model.mil\": {\"bytes\": 4, \"sha256\": \"" + valid_sha + "\"}}}");
    const dictate_manifest_err_c trav_rc = dictate_parse_bundle_manifest(
        escaped_traversal_json.data(), escaped_traversal_json.size(), &parsed, mf_err, sizeof(mf_err));
    check(trav_rc == DICTATE_MANIFEST_ERR_UNSAFE_PATH && !parsed.has_parsed_manifest && std::strlen(mf_err) > 0,
          "dictate_parse_bundle_manifest rejects JSON-escaped traversal with DICTATE_MANIFEST_ERR_UNSAFE_PATH");

    // Adversarial invalid schema / digest / family / duplicate / trailing garbage rejections.
    const std::string bad_manifests[] = {
        // schema_version 2
        "{\"schema_version\": 2, \"model_family\": \"cohere\", \"precision\": \"q4\", \"stages\": 1, "
        "\"head_file\": \"cpu_head.safetensors\", \"vocab_file\": \"cohere_vocab.json\", \"files\": {"
        "\"cohere_vocab.json\": {\"bytes\": 4, \"sha256\": \"" + valid_sha + "\"}, "
        "\"cpu_head.safetensors\": {\"bytes\": 4, \"sha256\": \"" + valid_sha + "\"}, "
        "\"encoder_t112.mlmodelc/model.mil\": {\"bytes\": 4, \"sha256\": \"" + valid_sha + "\"}}}",
        // legacy parakeet family rejected
        "{\"schema_version\": 1, \"model_family\": \"parakeet\", \"precision\": \"q4\", \"stages\": 1, "
        "\"head_file\": \"cpu_head.safetensors\", \"vocab_file\": \"cohere_vocab.json\", \"files\": {"
        "\"cohere_vocab.json\": {\"bytes\": 4, \"sha256\": \"" + valid_sha + "\"}, "
        "\"cpu_head.safetensors\": {\"bytes\": 4, \"sha256\": \"" + valid_sha + "\"}, "
        "\"encoder_t112.mlmodelc/model.mil\": {\"bytes\": 4, \"sha256\": \"" + valid_sha + "\"}}}",
        // uppercase sha256 rejected
        "{\"schema_version\": 1, \"model_family\": \"cohere\", \"precision\": \"q4\", \"stages\": 1, "
        "\"head_file\": \"cpu_head.safetensors\", \"vocab_file\": \"cohere_vocab.json\", \"files\": {"
        "\"cohere_vocab.json\": {\"bytes\": 4, \"sha256\": "
        "\"0123456789ABCDEF0123456789abcdef0123456789abcdef0123456789abcdef\"}, "
        "\"cpu_head.safetensors\": {\"bytes\": 4, \"sha256\": \"" + valid_sha + "\"}, "
        "\"encoder_t112.mlmodelc/model.mil\": {\"bytes\": 4, \"sha256\": \"" + valid_sha + "\"}}}",
        // float bytes rejected
        "{\"schema_version\": 1, \"model_family\": \"cohere\", \"precision\": \"q4\", \"stages\": 1, "
        "\"head_file\": \"cpu_head.safetensors\", \"vocab_file\": \"cohere_vocab.json\", \"files\": {"
        "\"cohere_vocab.json\": {\"bytes\": 4.5, \"sha256\": \"" + valid_sha + "\"}, "
        "\"cpu_head.safetensors\": {\"bytes\": 4, \"sha256\": \"" + valid_sha + "\"}, "
        "\"encoder_t112.mlmodelc/model.mil\": {\"bytes\": 4, \"sha256\": \"" + valid_sha + "\"}}}",
        // retired q8 precision rejected
        "{\"schema_version\": 1, \"model_family\": \"cohere\", \"precision\": \"q8\", \"stages\": 1, "
        "\"head_file\": \"cpu_head.safetensors\", \"vocab_file\": \"cohere_vocab.json\", \"files\": {"
        "\"cohere_vocab.json\": {\"bytes\": 4, \"sha256\": \"" + valid_sha + "\"}, "
        "\"cpu_head.safetensors\": {\"bytes\": 4, \"sha256\": \"" + valid_sha + "\"}, "
        "\"encoder_t112.mlmodelc/model.mil\": {\"bytes\": 4, \"sha256\": \"" + valid_sha + "\"}}}",
        // trailing garbage rejected
        strict_3stage_json + " trailing",
    };
    for (const auto &bad : bad_manifests) {
        mf_err[0] = '\0';
        const dictate_manifest_err_c rc = dictate_parse_bundle_manifest(bad.data(), bad.size(), &parsed, mf_err, sizeof(mf_err));
        check(rc == DICTATE_MANIFEST_ERR_INVALID && !parsed.has_parsed_manifest && std::strlen(mf_err) > 0,
              "dictate_parse_bundle_manifest rejects malformed/invalid manifest with DICTATE_MANIFEST_ERR_INVALID");
    }

    // On-disk dictate_inspect_bundle_manifest: full strict v1 manifest + nested child resolution.
    const fs::path strict_root = base / "strict_nested";
    const fs::path strict_bundle = strict_root / "cohere" / "coreml_q4";
    make_mock_mlmodelc(strict_bundle / "encoder_s0_t112.mlmodelc");
    make_mock_mlmodelc(strict_bundle / "encoder_s1_t112.mlmodelc");
    make_mock_mlmodelc(strict_bundle / "encoder_s2_t112.mlmodelc");
    touch_file(strict_bundle / "cpu_head.safetensors", "head");
    touch_file(strict_bundle / "cohere_vocab.json", "{}");
    touch_file(strict_bundle / "bundle_manifest.json", strict_3stage_json.c_str());

    dictate_bundle_manifest_c insp{};
    check(dictate_inspect_bundle_manifest(strict_root.string().c_str(), int(DICTATE_PRECISION_Q4), false, &insp, mf_err,
                                          sizeof(mf_err)) == DICTATE_MANIFEST_ERR_NOT_FOUND,
          "dictate_inspect_bundle_manifest without allow_nested_children does not descend into child folder");
    const dictate_manifest_err_c insp_rc = dictate_inspect_bundle_manifest(
        strict_root.string().c_str(), int(DICTATE_PRECISION_Q4), true, &insp, mf_err, sizeof(mf_err));
    check(insp_rc == DICTATE_MANIFEST_OK && insp.has_bundle_info && insp.has_parsed_manifest &&
              insp.stage_count == 3u && insp.stages == 3u && std::strcmp(insp.layout_name, "staged_chain") == 0 &&
              insp.from_manifest && insp.has_t112_bucket && !insp.has_t32_bucket && insp.file_count == 5u &&
              insp.total_bytes == 1500u && std::strcmp(insp.resolved_directory, strict_bundle.string().c_str()) == 0,
          "dictate_inspect_bundle_manifest resolves nested 3-stage bundle AND parses strict schema-v1 manifest");
    dictate_bundle_manifest_free(&insp);

    // On-disk lightweight manifest (no 'files' table) populates has_bundle_info with has_parsed_manifest=false.
    const fs::path lite_bundle = base / "lite_q4" / "coreml_q4";
    make_mock_mlmodelc(lite_bundle / "encoder_t112.mlmodelc");
    make_mock_mlmodelc(lite_bundle / "encoder_t32.mlmodelc");
    touch_file(lite_bundle / "cpu_head.safetensors", "head");
    touch_file(lite_bundle / "cohere_vocab.json", "{}");
    touch_file(lite_bundle / "bundle_manifest.json",
               "{\"schema_version\": 1, \"model_family\": \"cohere\", \"stages\": 1}");
    check(dictate_inspect_bundle_manifest((base / "lite_q4").string().c_str(), int(DICTATE_PRECISION_Q4), false, &insp,
                                          mf_err, sizeof(mf_err)) == DICTATE_MANIFEST_OK &&
              insp.has_bundle_info && !insp.has_parsed_manifest && insp.has_t112_bucket && insp.has_t32_bucket &&
              std::strcmp(insp.layout_name, "dual_bucket") == 0 && insp.stage_count == 1u && insp.from_manifest,
          "dictate_inspect_bundle_manifest handles lightweight pre-v1 manifest cleanly");
    dictate_bundle_manifest_free(&insp);

    // On-disk retired q8 manifest is rejected cleanly by dictate_inspect_bundle_manifest.
    const fs::path retired_q8_bundle = base / "retired_q8" / "coreml_q4";
    make_mock_mlmodelc(retired_q8_bundle / "encoder_t112.mlmodelc");
    touch_file(retired_q8_bundle / "cpu_head.safetensors", "head");
    touch_file(retired_q8_bundle / "cohere_vocab.json", "{}");
    touch_file(retired_q8_bundle / "bundle_manifest.json",
               "{\"schema_version\": 1, \"model_family\": \"cohere\", \"precision\": \"q8\", \"stages\": 1}");
    check(dictate_inspect_bundle_manifest((base / "retired_q8").string().c_str(), -1, false, &insp, mf_err,
                                          sizeof(mf_err)) == DICTATE_MANIFEST_ERR_NOT_FOUND,
          "dictate_inspect_bundle_manifest rejects on-disk retired q8 manifest");
    check(dictate_inspect_bundle_manifest((base / "retired_q8").string().c_str(), int(DICTATE_PRECISION_Q4), false,
                                          &insp, mf_err, sizeof(mf_err)) == DICTATE_MANIFEST_ERR_NOT_FOUND,
          "dictate_inspect_bundle_manifest rejects on-disk retired q8 manifest under Q4 filter");

    // On-disk uncompiled .mlpackage fails closed with descriptive error.
    mf_err[0] = '\0';
    check(dictate_inspect_bundle_manifest((base / "uncompiled").string().c_str(), int(DICTATE_PRECISION_Q4), false,
                                          &insp, mf_err, sizeof(mf_err)) == DICTATE_MANIFEST_ERR_NOT_FOUND &&
              std::strstr(mf_err, "uncompiled .mlpackage") != nullptr,
          "dictate_inspect_bundle_manifest rejects uncompiled .mlpackage with clear diagnostic");
    mf_err[0] = '\0';
    check(dictate_inspect_bundle_manifest(strict_root.string().c_str(), 1, true, &insp, mf_err, sizeof(mf_err)) ==
                  DICTATE_MANIFEST_ERR_INVALID_ARG &&
              std::strcmp(mf_err, "Invalid precision_filter; expected -1 or Q4 (0).") == 0,
          "dictate_inspect_bundle_manifest rejects retired Q8 precision_filter=1 with clear error");
    check(dictate_inspect_bundle_manifest(strict_root.string().c_str(), 99, true, &insp, mf_err, sizeof(mf_err)) ==
              DICTATE_MANIFEST_ERR_INVALID_ARG,
          "dictate_inspect_bundle_manifest rejects invalid precision_filter");

    // dictate_model_load rejects retired Q8 enum value (1).
    {
        int load_rc = 0;
        mf_err[0] = '\0';
        auto *bad_loaded = dictate_model_load(strict_root.string().c_str(), static_cast<dictate_precision_c>(1), false,
                                              nullptr, mf_err, sizeof(mf_err), &load_rc);
        check(bad_loaded == nullptr && load_rc == 1 && std::strstr(mf_err, "Q4 (0)") != nullptr,
              "dictate_model_load rejects retired Q8 precision value (1)");
    }

    // On-disk manifest with unsafe traversal fails closed even if directory files exist.
    touch_file(lite_bundle / "bundle_manifest.json", escaped_traversal_json.c_str());
    check(dictate_inspect_bundle_manifest((base / "lite_q4").string().c_str(), int(DICTATE_PRECISION_Q4), false, &insp,
                                          mf_err, sizeof(mf_err)) == DICTATE_MANIFEST_ERR_UNSAFE_PATH,
          "dictate_inspect_bundle_manifest fails closed on on-disk manifest with unsafe traversal path");

    // On-disk corrupt JSON manifest fails loud with DICTATE_MANIFEST_ERR_INVALID.
    mf_err[0] = '\0';
    touch_file(lite_bundle / "bundle_manifest.json", "{not valid json");
    check(dictate_inspect_bundle_manifest((base / "lite_q4").string().c_str(), int(DICTATE_PRECISION_Q4), false, &insp,
                                          mf_err, sizeof(mf_err)) == DICTATE_MANIFEST_ERR_INVALID &&
              std::strlen(mf_err) > 0,
          "dictate_inspect_bundle_manifest rejects corrupt JSON manifest with DICTATE_MANIFEST_ERR_INVALID");

    fs::remove_all(base, ec);
}

class RecordingSegmentTranscriber final : public dictate::Transcriber {
  public:
    struct RecordedPass {
        std::vector<float> raw_unpadded;
    };
    std::vector<RecordedPass> passes;
    std::atomic<bool> hold_first_pass{false};
    std::atomic<bool> entered_first_pass{false};
    std::atomic<bool> release_first_pass{false};

    const char *encoder_device() const override { return "test"; }

  protected:
    std::string transcribe(const float *, size_t, dictate::Language) override { return "ok"; }

    std::vector<dictate::Word> transcribe_words(const float *samples, size_t n, dictate::Language) override {
        if (hold_first_pass.exchange(false, std::memory_order_acq_rel)) {
            entered_first_pass.store(true, std::memory_order_release);
            while (!release_first_pass.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
        }
        constexpr size_t kPad = dictate::sample_rate * 240 / 1000;
        const size_t unpadded = n > kPad ? (n - kPad) : n;
        RecordedPass p;
        p.raw_unpadded.assign(samples, samples + unpadded);
        passes.push_back(std::move(p));
        return {{"word", 0, unpadded, 0.99f, 0.99f}};
    }
};

class ThrowingTranscriber final : public dictate::Transcriber {
  public:
    enum class Mode { throw_bad_alloc, throw_runtime, throw_foreign, throw_on_vocab };
    Mode mode = Mode::throw_bad_alloc;
    struct ForeignException {};

    const char *encoder_device() const override { return "test"; }

    void set_vocab(const std::string &) override {
        if (mode == Mode::throw_on_vocab)
            throw std::runtime_error("vocab load rejected");
    }

  protected:
    std::string transcribe(const float *, size_t, dictate::Language) override {
        if (mode == Mode::throw_bad_alloc)
            throw std::bad_alloc();
        if (mode == Mode::throw_foreign)
            throw ForeignException{};
        throw std::runtime_error("batch transcribe boom");
    }

    std::vector<dictate::Word> transcribe_words(const float *, size_t, dictate::Language) override {
        if (mode == Mode::throw_bad_alloc)
            throw std::bad_alloc();
        if (mode == Mode::throw_foreign)
            throw ForeignException{};
        throw std::runtime_error("stream transcribe boom");
    }
};

void test_atomic_segment_reset_audio_conservation_and_exception_safety() {
    // 1. P1.3: Exact cut conservation across all interleavings (1-sample post-Send tail and multi-chunk speech tail).
    auto encode_sample = [](size_t idx) -> float {
        // High-AC-RMS alternating sign + strictly monotonic magnitude so LiveStream speech gate opens immediately
        // while every sample index in [0, 100000) keeps a unique float value.
        const float sign = (idx & 1u) ? -1.f : 1.f;
        return sign * (0.05f + float(idx) * 1e-6f);
    };

    // 1a. Exact audit-report 1280 + 1 post-Send interleaving:
    //     Push 1280 pre-Send samples, call dictate::detail::reset_segment_at_for_test(), push 1 post-Send sample, then poll_stream()
    //     and stop_stream(): the 1 post-Send sample MUST NOT be wiped by audio.reset().
    {
        auto rec = std::make_unique<RecordingSegmentTranscriber>();
        dictate_engine_c *eng = dictate_engine_create();
        dictate_loaded_model_c *model = dictate::detail::create_test_loaded_model(std::move(rec));
        char err[256]{};
        dictate_model_destroy(exchange_raw(eng, model, err, sizeof(err)));
        check(dictate_engine_start_stream(eng, "en", true, err, sizeof(err)) == 0, "start stream for 1280+1");

        std::vector<float> pre(1280);
        for (size_t i = 0; i < pre.size(); ++i)
            pre[i] = encode_sample(i);
        dictate_engine_push_audio(eng, pre.data(), pre.size(), 0.25f);

        const uint64_t new_ep = dictate_engine_reset_segment(eng);
        const float post1 = encode_sample(1280);
        dictate_engine_push_audio(eng, &post1, 1, 0.25f);

        dictate_poll_snapshot_c snap{};
        dictate_engine_poll_stream(eng, 0u, nullptr, &snap);
        check(snap.segment_epoch == new_ep && std::fabs(snap.recorded_audio_sec - 1.0 / 16000.0) < 1e-9,
              "poll_stream preserves exact 1 post-Send sample after reset_segment");
        dictate_poll_snapshot_free(&snap);

        dictate_engine_stop_stream(eng, &snap);
        check(snap.is_finished && snap.segment_epoch == new_ep &&
                  std::fabs(snap.recorded_audio_sec - 1.0 / 16000.0) < 1e-9,
              "stop_stream retains exact 1 post-Send sample without wipe");
        dictate_poll_snapshot_free(&snap);
        dictate_engine_destroy(eng);
    }

    // 1b. Concurrent reset during active poll_stream inference + multi-cut sample conservation:
    //     Pre-Send samples [0..5600) are drained in poll 1; while poll 1 is inside Transcriber::words(),
    //     another thread calls dictate::detail::reset_segment_at_for_test() and pushes post-Send samples [5600..11200).
    //     Post-Send segment must see ALL [5600..11200) (minus right-edge 400-sample cosine taper) and ZERO pre-Send.
    for (const size_t cut : {size_t(5600), size_t(5601), size_t(6400)}) {
        auto rec_ptr = std::make_unique<RecordingSegmentTranscriber>();
        auto *rec = rec_ptr.get();
        dictate_engine_c *eng = dictate_engine_create();
        dictate_loaded_model_c *model = dictate::detail::create_test_loaded_model(std::move(rec_ptr));
        char err[256]{};
        dictate_model_destroy(exchange_raw(eng, model, err, sizeof(err)));
        check(dictate_engine_start_stream(eng, "en", true, err, sizeof(err)) == 0, "start stream for concurrent cut");

        std::vector<float> pre(cut);
        for (size_t i = 0; i < pre.size(); ++i)
            pre[i] = encode_sample(i);
        dictate_engine_push_audio(eng, pre.data(), pre.size(), 0.25f);

        rec->hold_first_pass.store(true, std::memory_order_release);
        dictate_poll_snapshot_c snap1{};
        std::atomic<bool> poller_done{false};
        std::thread poller([&] {
            dictate_engine_poll_stream(eng, 0u, nullptr, &snap1);
            poller_done.store(true, std::memory_order_release);
        });
        const auto wait_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (!rec->entered_first_pass.load(std::memory_order_acquire) &&
               !poller_done.load(std::memory_order_acquire) &&
               std::chrono::steady_clock::now() < wait_deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        check(rec->entered_first_pass.load(std::memory_order_acquire),
              "poll_stream entered RecordingSegmentTranscriber::transcribe_words");

        const uint64_t ep_after_cut = dictate_engine_reset_segment(eng);
        constexpr size_t post_len = 5600;
        std::vector<float> post(post_len);
        for (size_t i = 0; i < post_len; ++i)
            post[i] = encode_sample(cut + i);
        dictate_engine_push_audio(eng, post.data(), post.size(), 0.25f);
        rec->release_first_pass.store(true, std::memory_order_release);
        poller.join();

        check(snap1.segment_epoch < ep_after_cut, "poll 1 reports pre-reset segment epoch");
        dictate_poll_snapshot_free(&snap1);

        const size_t pre_passes = rec->passes.size();
        for (size_t p = 0; p < pre_passes; ++p) {
            const auto &w = rec->passes[p].raw_unpadded;
            const size_t check_end = w.size() > 400 ? (w.size() - 400) : 0;
            bool no_post = true;
            for (size_t i = 0; i < check_end; ++i) {
                if (std::fabs(w[i]) >= std::fabs(encode_sample(cut)) - 1e-8f)
                    no_post = false;
            }
            check(no_post, "pre-reset segment contains zero samples at or after cut");
        }

        dictate_poll_snapshot_c snap2{};
        dictate_engine_poll_stream(eng, 0u, nullptr, &snap2);
        check(snap2.segment_epoch == ep_after_cut &&
                  std::fabs(snap2.recorded_audio_sec - double(post_len) / 16000.0) < 1e-9,
              "post-reset poll_stream covers exact post-Send sample count");
        dictate_poll_snapshot_free(&snap2);

        if (rec->passes.size() > pre_passes) {
            const auto &new_w = rec->passes.back().raw_unpadded;
            bool exact_post = (new_w.size() == post_len);
            const size_t untapered = new_w.size() > 400 ? (new_w.size() - 400) : 0;
            for (size_t i = 0; i < untapered && exact_post; ++i) {
                if (std::fabs(new_w[i] - post[i]) > 1e-7f)
                    exact_post = false;
            }
            check(exact_post, "new segment receives bit-exact post-Send audio [cut, end) with zero loss");
        } else {
            check(false, "expected inference pass for post-Send segment");
        }

        dictate_engine_stop_stream(eng, &snap2);
        dictate_poll_snapshot_free(&snap2);
        dictate_engine_destroy(eng);
    }

    // 2. P0.2: push_audio when not streaming is a strict no-op (zero cursor advance, zero ring write).
    {
        dictate_engine_c *eng = dictate_engine_create();
        const float dummy[16] = {0.5f};
        dictate_engine_push_audio(eng, dummy, 16, 0.5f);
        check(dictate_engine_write_cursor(eng) == 0 && dictate_engine_available_samples(eng) == 0,
              "push_audio while not streaming leaves write_cursor and ring untouched");
        dictate_engine_destroy(eng);
    }

    // 3. P2.4: C ABI exception safety under std::bad_alloc, std::runtime_error, and foreign C++ exceptions.
    {
        for (const auto mode : {ThrowingTranscriber::Mode::throw_bad_alloc,
                                ThrowingTranscriber::Mode::throw_runtime,
                                ThrowingTranscriber::Mode::throw_foreign}) {
            auto tr = std::make_unique<ThrowingTranscriber>();
            tr->mode = mode;
            dictate_engine_c *eng = dictate_engine_create();
            dictate_loaded_model_c *model = dictate::detail::create_test_loaded_model(std::move(tr));
            char err[256]{};
            dictate_model_destroy(exchange_raw(eng, model, err, sizeof(err)));
            check(dictate_engine_start_stream(eng, "en", true, err, sizeof(err)) == 0, "start stream throwing test");

            std::vector<float> speech(6400);
            for (size_t i = 0; i < speech.size(); ++i)
                speech[i] = (i & 1u) ? 0.2f : -0.2f;
            dictate_engine_push_audio(eng, speech.data(), speech.size(), 0.2f);

            dictate_poll_snapshot_c snap{};
            dictate_engine_poll_stream(eng, 0u, nullptr, &snap);
            check(!snap.is_finished && std::strlen(snap.error_message) > 0 && snap.committed_text != nullptr,
                  "poll_stream catches all C++ exceptions across C ABI without leaking");
            dictate_poll_snapshot_free(&snap);

            dictate_engine_stop_stream(eng, &snap);
            check(snap.is_finished && std::strlen(snap.error_message) > 0 && snap.committed_text != nullptr,
                  "stop_stream catches all C++ exceptions across C ABI cleanly");
            dictate_poll_snapshot_free(&snap);
            dictate_engine_destroy(eng);
        }

        // Throwing on set_vocab during exchange_model & dictate_engine_set_vocab:
        // 1) On unloaded engine, failing set_vocab must reject the swap, return new_model to caller, leave engine unloaded.
        auto tr = std::make_unique<ThrowingTranscriber>();
        tr->mode = ThrowingTranscriber::Mode::throw_on_vocab;
        dictate_engine_c *eng = dictate_engine_create();
        char err[256]{};
        check(dictate_engine_set_vocab(eng, "/tmp/dummy_vocab.txt", err, sizeof(err)) == 0,
              "set_vocab caches path while unloaded");
        dictate_loaded_model_c *model = dictate::detail::create_test_loaded_model(std::move(tr));
        dictate_loaded_model_c *ret = exchange_raw(eng, model, err, sizeof(err));
        check(ret == model && !dictate_engine_is_model_loaded(eng) && std::strlen(err) > 0,
              "exchange_model rejects vocab-failing model without swapping it in and returns new_model for cleanup");
        dictate_model_destroy(ret);

        // 2) On loaded engine, successful exchange clears stale err_buf, and failing swap preserves prior active model.
        check(dictate_engine_set_vocab(eng, "", err, sizeof(err)) == 0, "clear cached vocab path");
        auto good_tr = std::make_unique<RecordingSegmentTranscriber>();
        dictate_loaded_model_c *good_model = dictate::detail::create_test_loaded_model(std::move(good_tr));
        std::snprintf(err, sizeof(err), "stale error text");
        check(exchange_raw(eng, good_model, err, sizeof(err)) == nullptr &&
                  dictate_engine_is_model_loaded(eng) && err[0] == '\0',
              "successful exchange_model clears stale err_buf to empty string");

        check(dictate_engine_set_vocab(eng, "/tmp/active_vocab.txt", err, sizeof(err)) == 0,
              "set_vocab succeeds on RecordingSegmentTranscriber");
        auto bad_tr2 = std::make_unique<ThrowingTranscriber>();
        bad_tr2->mode = ThrowingTranscriber::Mode::throw_on_vocab;
        dictate_loaded_model_c *bad_model2 = dictate::detail::create_test_loaded_model(std::move(bad_tr2));
        dictate_loaded_model_c *ret2 = exchange_raw(eng, bad_model2, err, sizeof(err));
        check(ret2 == bad_model2 && dictate_engine_is_model_loaded(eng) && std::strlen(err) > 0,
              "exchange_model vocab failure preserves previously loaded working model");
        dictate_model_destroy(ret2);

        // 3) dictate_engine_set_vocab on an already-loaded model catches set_vocab exception and returns 6.
        check(dictate_engine_set_vocab(eng, "", err, sizeof(err)) == 0, "clear vocab before installing throwing model");
        auto bad_tr3 = std::make_unique<ThrowingTranscriber>();
        bad_tr3->mode = ThrowingTranscriber::Mode::throw_on_vocab;
        dictate_loaded_model_c *bad_model3 = dictate::detail::create_test_loaded_model(std::move(bad_tr3));
        dictate_model_destroy(exchange_raw(eng, bad_model3, err, sizeof(err)));
        err[0] = '\0';
        check(dictate_engine_set_vocab(eng, "/tmp/other_vocab.txt", err, sizeof(err)) == 6 && std::strlen(err) > 0,
              "dictate_engine_set_vocab catches exception and returns 6");
        dictate_engine_destroy(eng);
    }
}

class TrimTrackingTranscriber final : public dictate::Transcriber {
  public:
    std::atomic<int> trim_calls{0};
    std::atomic<bool> hold_in_flight{false};
    std::atomic<bool> entered_in_flight{false};
    std::atomic<bool> release_in_flight{false};
    std::vector<float> fake_scratch;

    const char *encoder_device() const override { return "TrimMock"; }

    void trim_idle_scratch() override {
        std::vector<float>().swap(fake_scratch);
        trim_calls.fetch_add(1, std::memory_order_acq_rel);
    }

  protected:
    std::string transcribe(const float *samples, size_t n, dictate::Language) override {
        (void)samples;
        (void)n;
        return "trimmed ok";
    }

    std::vector<dictate::Word> transcribe_words(const float *samples, size_t n, dictate::Language) override {
        (void)samples;
        fake_scratch.assign(65536, 1.0f);
        if (hold_in_flight.load(std::memory_order_acquire)) {
            entered_in_flight.store(true, std::memory_order_release);
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
            while (!release_in_flight.load(std::memory_order_acquire) &&
                   std::chrono::steady_clock::now() < deadline) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }
        return {{"trimmed", 0, n / 2, 0.99f, 0.9f}, {"ok", n / 2, n, 0.99f, 0.9f}};
    }
};

void write_test_wav_pcm16(const fs::path &path, const std::vector<float> &samples) {
    const uint32_t data_bytes = uint32_t(samples.size() * sizeof(int16_t));
    const uint32_t riff_size = 36u + data_bytes;
    const uint16_t fmt_pcm = 1u, channels = 1u, bits = 16u, block_align = 2u;
    const uint32_t fmt_size = 16u, sr = 16000u, byte_rate = sr * block_align;
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write("RIFF", 4);
    out.write(reinterpret_cast<const char *>(&riff_size), 4);
    out.write("WAVE", 4);
    out.write("fmt ", 4);
    out.write(reinterpret_cast<const char *>(&fmt_size), 4);
    out.write(reinterpret_cast<const char *>(&fmt_pcm), 2);
    out.write(reinterpret_cast<const char *>(&channels), 2);
    out.write(reinterpret_cast<const char *>(&sr), 4);
    out.write(reinterpret_cast<const char *>(&byte_rate), 4);
    out.write(reinterpret_cast<const char *>(&block_align), 2);
    out.write(reinterpret_cast<const char *>(&bits), 2);
    out.write("data", 4);
    out.write(reinterpret_cast<const char *>(&data_bytes), 4);
    for (const float s : samples) {
        const int16_t q = static_cast<int16_t>(std::clamp(s, -1.f, 1.f) * 32767.f);
        out.write(reinterpret_cast<const char *>(&q), 2);
    }
}

void test_idle_scratch_reclaim_ffi() {
    check(!dictate_engine_trim_scratch(nullptr), "dictate_engine_trim_scratch(nullptr) returns false");

    dictate_engine_c *eng = dictate_engine_create();
    check(eng != nullptr, "create engine for trim_scratch test");
    check(dictate_engine_trim_scratch(eng), "trim_scratch succeeds on idle unloaded engine (trims SampleWindow)");

    auto tr_ptr = std::make_unique<TrimTrackingTranscriber>();
    TrimTrackingTranscriber *tr = tr_ptr.get();
    dictate_loaded_model_c *model = dictate::detail::create_test_loaded_model(std::move(tr_ptr));
    char err[256]{};
    dictate_model_destroy(exchange_raw(eng, model, err, sizeof(err)));

    // 1. Batch WAV transcription grows scratch; concurrent trim_scratch while in flight MUST return false.
    const fs::path wav_path = fs::temp_directory_path() / "dictate_ffi_trim_test.wav";
    std::vector<float> speech(6400);
    for (size_t i = 0; i < speech.size(); ++i)
        speech[i] = (i & 1u) ? 0.25f : -0.25f;
    write_test_wav_pcm16(wav_path, speech);

    tr->hold_in_flight.store(true, std::memory_order_release);
    dictate_batch_result_c batch1{};
    int batch_rc = -1;
    std::thread batch_worker([&] {
        batch_rc = dictate_engine_transcribe_wav(eng, wav_path.c_str(), nullptr, true, &batch1, err, sizeof(err));
    });
    const auto deadline1 = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (!tr->entered_in_flight.load(std::memory_order_acquire) && std::chrono::steady_clock::now() < deadline1)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    check(tr->entered_in_flight.load(std::memory_order_acquire), "batch worker entered transcribe_words");
    check(!dictate_engine_trim_scratch(eng),
          "dictate_engine_trim_scratch returns false while transcribe_wav is in flight (zero race)");
    check(tr->trim_calls.load(std::memory_order_acquire) == 0, "in-flight rejection never calls trim_idle_scratch");
    tr->release_in_flight.store(true, std::memory_order_release);
    batch_worker.join();
    check(batch_rc == 0 && batch1.text && std::strcmp(batch1.text, "trimmed ok") == 0,
          "batch transcribe_wav succeeds before trim");
    check(tr->fake_scratch.capacity() >= 65536u, "batch transcribe_wav populated mock scratch");

    // 2. Idle after batch -> trim_scratch succeeds, calls trim_idle_scratch(), and drops capacity to 0.
    check(dictate_engine_trim_scratch(eng), "dictate_engine_trim_scratch returns true when idle");
    check(tr->trim_calls.load(std::memory_order_acquire) == 1 && tr->fake_scratch.capacity() == 0u,
          "idle trim_scratch propagates to Transcriber::trim_idle_scratch and drops capacity to 0");

    // 3. Subsequent batch transcription after trim succeeds and produces identical output.
    tr->hold_in_flight.store(false, std::memory_order_release);
    dictate_batch_result_c batch2{};
    check(dictate_engine_transcribe_wav(eng, wav_path.c_str(), nullptr, true, &batch2, err, sizeof(err)) == 0 && batch2.text &&
              std::strcmp(batch2.text, batch1.text) == 0,
          "subsequent transcribe_wav after trim_scratch produces identical text");
    dictate_batch_result_free(&batch1);
    dictate_batch_result_free(&batch2);
    std::error_code ec;
    fs::remove(wav_path, ec);

    // 4. While streaming is active (both between polls and during an active poll), trim_scratch MUST return false.
    check(dictate_engine_start_stream(eng, "en", true, err, sizeof(err)) == 0, "start stream for trim guard test");
    check(!dictate_engine_trim_scratch(eng), "trim_scratch returns false while streaming is active");
    check(tr->trim_calls.load(std::memory_order_acquire) == 1, "active streaming does not invoke trim_idle_scratch");

    dictate_engine_push_audio(eng, speech.data(), speech.size(), 0.25f);
    tr->entered_in_flight.store(false, std::memory_order_release);
    tr->release_in_flight.store(false, std::memory_order_release);
    tr->hold_in_flight.store(true, std::memory_order_release);
    dictate_poll_snapshot_c snap{};
    std::thread poller([&] { dictate_engine_poll_stream(eng, 0u, nullptr, &snap); });
    const auto deadline2 = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (!tr->entered_in_flight.load(std::memory_order_acquire) && std::chrono::steady_clock::now() < deadline2)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    check(tr->entered_in_flight.load(std::memory_order_acquire), "poll_stream entered transcribe_words");
    check(!dictate_engine_trim_scratch(eng), "trim_scratch returns false while poll_stream is in flight");
    tr->release_in_flight.store(true, std::memory_order_release);
    poller.join();
    dictate_poll_snapshot_free(&snap);

    tr->hold_in_flight.store(false, std::memory_order_release);
    dictate_engine_stop_stream(eng, &snap);
    check(snap.is_finished && snap.committed_text && std::strcmp(snap.committed_text, "trimmed ok") == 0,
          "stop_stream completes cleanly");
    dictate_poll_snapshot_free(&snap);

    // 5. Idle after stop_stream -> trim_scratch succeeds again, clears committed buffers, and a new stream works.
    check(dictate_engine_trim_scratch(eng), "trim_scratch succeeds after stop_stream returns to idle");
    check(tr->trim_calls.load(std::memory_order_acquire) == 2 && tr->fake_scratch.capacity() == 0u,
          "post-stop trim_scratch reclaims scratch cleanly");
    dictate_engine_poll_stream(eng, 0u, nullptr, &snap);
    check(snap.committed_text && snap.committed_text[0] == '\0' && snap.committed_confidence_count == 0u,
          "trim_scratch clears and releases session_committed and session_committed_confs");
    dictate_poll_snapshot_free(&snap);

    check(dictate_engine_start_stream(eng, "en", true, err, sizeof(err)) == 0, "restart stream after trim_scratch");
    dictate_engine_push_audio(eng, speech.data(), speech.size(), 0.25f);
    dictate_engine_stop_stream(eng, &snap);
    check(snap.is_finished && snap.committed_text && std::strcmp(snap.committed_text, "trimmed ok") == 0,
          "stream after trim_scratch produces identical transcript");
    dictate_poll_snapshot_free(&snap);
    dictate_engine_destroy(eng);
}

class RepeatedWordConfTranscriber final : public dictate::Transcriber {
  public:
    const char *encoder_device() const override { return "ConfMock"; }

  protected:
    std::string transcribe(const float *, size_t, dictate::Language) override { return ""; }

    std::vector<dictate::Word> transcribe_words(const float *, size_t n, dictate::Language) override {
        constexpr size_t kPad = dictate::sample_rate * 240 / 1000;
        const size_t len = n > kPad ? (n - kPad) : n;
        // Progressive utterances containing repeated "the" and "and" with distinct confidences.
        const std::vector<dictate::Word> all{
            {"the", 1600, 4800, 0.40f, 0.10f},
            {"cat", 4800, 8000, 0.80f, 0.40f},
            {"and", 8000, 11200, 0.50f, 0.20f},
            {"the", 11200, 14400, 0.95f, 0.70f},
            {"dog", 14400, 17600, 0.98f, 0.80f},
        };
        std::vector<dictate::Word> out;
        for (const auto &w : all) {
            if (len >= w.end_sample)
                out.push_back(w);
        }
        return out;
    }
};

void test_ffi_confidence_attribution_and_future_cursor_reset_guard() {
    // 1. Flow 3: Repeated words ("the") in the 8 s window receive their own exact confidence, never index-0's 0.40.
    {
        auto tr = std::make_unique<RepeatedWordConfTranscriber>();
        dictate_engine_c *eng = dictate_engine_create();
        dictate_loaded_model_c *model = dictate::detail::create_test_loaded_model(std::move(tr));
        char err[256]{};
        dictate_model_destroy(exchange_raw(eng, model, err, sizeof(err)));
        check(dictate_engine_start_stream(eng, "en", true, err, sizeof(err)) == 0, "start stream for conf test");

        // Feed audio incrementally across 40 ticks (80 ms each = 3.2 s) so "the cat" commits before "and the dog".
        std::vector<float> chunk(1280);
        for (size_t t = 0; t < 40; ++t) {
            const bool voiced = (t * 1280 < 20000);
            for (size_t i = 0; i < chunk.size(); ++i)
                chunk[i] = voiced ? ((i & 1u) ? 0.2f : -0.2f) : 0.f;
            dictate_engine_push_audio(eng, chunk.data(), chunk.size(), voiced ? 0.2f : 0.f);
            dictate_poll_snapshot_c snap{};
            dictate_engine_poll_stream(eng, 0u, nullptr, &snap);
            dictate_poll_snapshot_free(&snap);
        }
        dictate_poll_snapshot_c fin{};
        dictate_engine_stop_stream(eng, &fin);
        check(fin.committed_text && std::strcmp(fin.committed_text, "the cat and the dog") == 0,
              "repeated-word stream commits full 'the cat and the dog'");
        check(fin.committed_confidence_count == 5u && fin.committed_confidences != nullptr,
              "repeated-word stream records 5 confidences");
        if (fin.committed_confidence_count == 5u && fin.committed_confidences != nullptr) {
            check(std::fabs(fin.committed_confidences[0] - 0.40f) < 1e-5f &&
                      std::fabs(fin.committed_confidences[1] - 0.80f) < 1e-5f &&
                      std::fabs(fin.committed_confidences[2] - 0.50f) < 1e-5f &&
                      std::fabs(fin.committed_confidences[3] - 0.95f) < 1e-5f &&
                      std::fabs(fin.committed_confidences[4] - 0.98f) < 1e-5f,
                  "repeated 'the' gets its own 0.95 confidence instead of earlier index-0 'the' (0.40)");
        }
        dictate_poll_snapshot_free(&fin);
        dictate_engine_destroy(eng);
    }

    // 2. Flow 3: Legacy dictate::detail::reset_segment_at_for_test() clamps future cursors against write_cursor() so post-reset
    //    audio is never discarded permanently.
    {
        auto tr = std::make_unique<RecordingSegmentTranscriber>();
        dictate_engine_c *eng = dictate_engine_create();
        dictate_loaded_model_c *model = dictate::detail::create_test_loaded_model(std::move(tr));
        char err[256]{};
        dictate_model_destroy(exchange_raw(eng, model, err, sizeof(err)));
        check(dictate_engine_start_stream(eng, "en", true, err, sizeof(err)) == 0, "start stream for future cursor");

        std::vector<float> pre(1280, 0.2f);
        dictate_engine_push_audio(eng, pre.data(), pre.size(), 0.2f);
        const size_t cur_w = dictate_engine_write_cursor(eng);
        // Pass a wildly future cursor (cur_w + 1000000) and SIZE_MAX.
        dictate::detail::reset_segment_at_for_test(eng, cur_w + 1000000u);
        dictate::detail::reset_segment_at_for_test(eng, SIZE_MAX);

        // Push post-reset audio: MUST survive cleanly (not discarded by a pinned future cursor).
        std::vector<float> post(3200);
        for (size_t i = 0; i < post.size(); ++i)
            post[i] = (i & 1u) ? 0.25f : -0.25f;
        dictate_engine_push_audio(eng, post.data(), post.size(), 0.25f);
        dictate_poll_snapshot_c snap{};
        dictate_engine_poll_stream(eng, 0u, nullptr, &snap);
        check(std::fabs(snap.recorded_audio_sec - double(post.size()) / 16000.0) < 1e-9,
              "future cursor clamped in dictate_engine_reset_segment so subsequent audio survives intact");
        dictate_poll_snapshot_free(&snap);
        dictate_engine_stop_stream(eng, &snap);
        dictate_poll_snapshot_free(&snap);
        dictate_engine_destroy(eng);
    }

    // 3. Wrap-safe 2^64 modular cursor clamping in dictate::detail::reset_segment_at_for_test():
    //    When write_cursor wraps past 2^64 while target_write_cursor is pre-wrap (~size_t(0) - 20u), //    std::min(req_cursor, now_cursor) falsely picked the wrapped now_cursor and wiped post-cut audio.
    {
        constexpr size_t kInitCursor = ~size_t(0) - 100u;
        auto tr = std::make_unique<RecordingSegmentTranscriber>();
        dictate_engine_c *eng = dictate::detail::create_test_engine_at_cursor(kInitCursor);
        dictate_loaded_model_c *model = dictate::detail::create_test_loaded_model(std::move(tr));
        char err[256]{};
        dictate_model_destroy(exchange_raw(eng, model, err, sizeof(err)));
        check(dictate_engine_start_stream(eng, "en", true, err, sizeof(err)) == 0, "start stream near 2^64 wrap");

        std::vector<float> pre(80, 0.2f);
        dictate_engine_push_audio(eng, pre.data(), pre.size(), 0.2f);
        const size_t cut_pre_wrap = dictate_engine_write_cursor(eng); // ~size_t(0) - 20u (pre-wrap)
        check(cut_pre_wrap == kInitCursor + 80u, "pre-wrap cut cursor sits 21 samples below 2^64");

        std::vector<float> post(3200);
        for (size_t i = 0; i < post.size(); ++i)
            post[i] = (i & 1u) ? 0.25f : -0.25f;
        dictate_engine_push_audio(eng, post.data(), post.size(), 0.25f);
        const size_t wrapped_w = dictate_engine_write_cursor(eng);
        check(wrapped_w < cut_pre_wrap, "write_cursor wrapped across 2^64");

        dictate::detail::reset_segment_at_for_test(eng, cut_pre_wrap);
        dictate_poll_snapshot_c snap{};
        dictate_engine_poll_stream(eng, 0u, nullptr, &snap);
        check(std::fabs(snap.recorded_audio_sec - double(post.size()) / 16000.0) < 1e-9,
              "dictate_engine_reset_segment preserves all 3200 post-cut samples across 2^64 cursor wrap");
        dictate_poll_snapshot_free(&snap);

        // Also clamp a future cursor across the wrapped boundary without discarding subsequent audio.
        dictate::detail::reset_segment_at_for_test(eng, wrapped_w + 500000u);
        dictate_engine_push_audio(eng, post.data(), 1600u, 0.25f);
        dictate_engine_poll_stream(eng, 0u, nullptr, &snap);
        check(std::fabs(snap.recorded_audio_sec - 1600.0 / 16000.0) < 1e-9,
              "dictate_engine_reset_segment clamps future cursor cleanly after 2^64 wrap");
        dictate_poll_snapshot_free(&snap);
        dictate_engine_stop_stream(eng, &snap);
        dictate_poll_snapshot_free(&snap);
        dictate_engine_destroy(eng);
    }
}

void test_ffi_stream_dropped_samples_propagation() {
    check(dictate_engine_dropped_samples(nullptr) == 0u && dictate_engine_stream_dropped_samples(nullptr) == 0u,
          "null engine reports 0 lifetime and stream dropped samples");
    const float sample4[4] = {0.1f, -0.1f, 0.2f, -0.2f};
    check(dictate_engine_push_audio(nullptr, sample4, 4u, 0.15f) == 0u,
          "dictate_engine_push_audio(nullptr) returns 0");

    auto tr = std::make_unique<RecordingSegmentTranscriber>();
    dictate_engine_c *eng = dictate_engine_create();
    dictate_loaded_model_c *model = dictate::detail::create_test_loaded_model(std::move(tr));
    char err[256]{};
    dictate_model_destroy(exchange_raw(eng, model, err, sizeof(err)));

    // 1. Pushing while not streaming rejects cleanly with 0 accepted and 0 dropped.
    check(dictate_engine_push_audio(eng, sample4, 4u, 0.15f) == 0u &&
              dictate_engine_stream_dropped_samples(eng) == 0u && dictate_engine_dropped_samples(eng) == 0u,
          "push_audio_checked while idle returns 0 without incrementing drop counters");

    // 2. Properly drained stream exceeding ring capacity (> 65536 total samples) reports 0 dropped samples.
    check(dictate_engine_start_stream(eng, "en", true, err, sizeof(err)) == 0, "start drained stream");
    std::vector<float> chunk(1280);
    for (size_t i = 0; i < chunk.size(); ++i)
        chunk[i] = (i & 1u) ? 0.2f : -0.2f;
    bool all_accepted = true;
    bool all_zero_snap_drops = true;
    for (size_t step = 0; step < 80u; ++step) {
        const size_t kept = dictate_engine_push_audio(eng, chunk.data(), chunk.size(), 0.2f);
        if (kept != chunk.size())
            all_accepted = false;
        if ((step % 4u) == 3u) {
            dictate_poll_snapshot_c snap{};
            dictate_engine_poll_stream(eng, 0u, nullptr, &snap);
            if (snap.dropped_samples != 0u)
                all_zero_snap_drops = false;
            dictate_poll_snapshot_free(&snap);
        }
    }
    check(all_accepted && all_zero_snap_drops && dictate_engine_stream_dropped_samples(eng) == 0u &&
              dictate_engine_dropped_samples(eng) == 0u,
          "drained stream > ring capacity accepts 100% of samples with 0 dropped");
    dictate_poll_snapshot_c fin1{};
    dictate_engine_stop_stream(eng, &fin1);
    check(fin1.is_finished && fin1.dropped_samples == 0u && dictate_engine_stream_dropped_samples(eng) == 0u,
          "drained stream stop snapshot reports 0 dropped samples");
    dictate_poll_snapshot_free(&fin1);

    // 3. Undrained ring overflow: partial accept + full rejection via both checked and void push APIs.
    constexpr size_t kCap = dictate::SpscSampleRing::capacity;
    check(dictate_engine_start_stream(eng, "en", true, err, sizeof(err)) == 0, "start overflow stream");
    std::vector<float> first_fill(kCap - 5536u, 0.2f);
    std::vector<float> partial_overflow(10000u, -0.2f);
    std::vector<float> full_void_overflow(2000u, 0.1f);
    std::vector<float> full_checked_overflow(500u, -0.1f);

    check(dictate_engine_push_audio(eng, first_fill.data(), first_fill.size(), 0.2f) == first_fill.size() &&
              dictate_engine_stream_dropped_samples(eng) == 0u && dictate_engine_dropped_samples(eng) == 0u,
          "fill below ring capacity accepts all samples with 0 drops");

    const size_t partial_kept =
        dictate_engine_push_audio(eng, partial_overflow.data(), partial_overflow.size(), 0.2f);
    const uint64_t expected_after_partial = uint64_t(partial_overflow.size() - 5536u); // 4464
    check(partial_kept == 5536u && dictate_engine_stream_dropped_samples(eng) == expected_after_partial &&
              dictate_engine_dropped_samples(eng) == expected_after_partial,
          "partial ring overflow returns exact accepted count (5536) and counts exact dropped tail (4464)");

    // Legacy void dictate_engine_push_audio while full must also propagate exact drops.
    dictate_engine_push_audio(eng, full_void_overflow.data(), full_void_overflow.size(), 0.1f);
    const uint64_t expected_after_void = expected_after_partial + uint64_t(full_void_overflow.size()); // 6464
    check(dictate_engine_stream_dropped_samples(eng) == expected_after_void &&
              dictate_engine_dropped_samples(eng) == expected_after_void,
          "legacy void push_audio on full ring propagates exact dropped sample count (6464)");

    // Checked push while completely full returns 0 and increments both counters.
    const size_t full_kept =
        dictate_engine_push_audio(eng, full_checked_overflow.data(), full_checked_overflow.size(), 0.1f);
    const uint64_t expected_total = expected_after_void + uint64_t(full_checked_overflow.size()); // 6964
    check(full_kept == 0u && dictate_engine_stream_dropped_samples(eng) == expected_total &&
              dictate_engine_dropped_samples(eng) == expected_total,
          "checked push_audio on full ring returns 0 and counts all 6964 dropped samples");

    dictate_poll_snapshot_c poll_ov{};
    dictate_engine_poll_stream(eng, 0u, nullptr, &poll_ov);
    check(!poll_ov.is_finished && poll_ov.dropped_samples == expected_total,
          "poll_stream snapshot propagates exact per-stream dropped_samples (6964)");
    dictate_poll_snapshot_free(&poll_ov);

    dictate_poll_snapshot_c stop_ov{};
    dictate_engine_stop_stream(eng, &stop_ov);
    check(stop_ov.is_finished && stop_ov.dropped_samples == expected_total &&
              dictate_engine_stream_dropped_samples(eng) == expected_total,
          "stop_stream snapshot and post-stop query preserve exact per-stream dropped_samples (6964)");
    dictate_poll_snapshot_free(&stop_ov);

    // 4. Starting a new stream resets per-stream drop count to 0 while lifetime counter remains monotonic.
    check(dictate_engine_start_stream(eng, "en", true, err, sizeof(err)) == 0, "start fresh stream after overflow");
    check(dictate_engine_stream_dropped_samples(eng) == 0u && dictate_engine_dropped_samples(eng) == expected_total,
          "start_stream resets stream_dropped_samples to 0 while preserving monotonic lifetime dropped_samples");
    check(dictate_engine_push_audio(eng, chunk.data(), chunk.size(), 0.2f) == chunk.size(),
          "fresh stream accepts audio cleanly");
    dictate_poll_snapshot_c fresh_poll{};
    dictate_engine_poll_stream(eng, 0u, nullptr, &fresh_poll);
    check(!fresh_poll.is_finished && fresh_poll.dropped_samples == 0u,
          "fresh stream poll snapshot reports 0 dropped_samples");
    dictate_poll_snapshot_free(&fresh_poll);
    dictate_poll_snapshot_c fresh_stop{};
    dictate_engine_stop_stream(eng, &fresh_stop);
    check(fresh_stop.is_finished && fresh_stop.dropped_samples == 0u &&
              dictate_engine_stream_dropped_samples(eng) == 0u &&
              dictate_engine_dropped_samples(eng) == expected_total,
          "fresh stream completes with 0 stream drops and unchanged lifetime drops");
    dictate_poll_snapshot_free(&fresh_stop);

    // 5. abort_stream resets per-stream drop count to 0 while preserving lifetime counter.
    check(dictate_engine_start_stream(eng, "en", true, err, sizeof(err)) == 0, "start stream for abort test");
    std::vector<float> over_by_100(kCap + 100u, 0.25f);
    check(dictate_engine_push_audio(eng, over_by_100.data(), over_by_100.size(), 0.25f) == kCap &&
              dictate_engine_stream_dropped_samples(eng) == 100u &&
              dictate_engine_dropped_samples(eng) == expected_total + 100u,
          "single oversized push over kCap+100 accepts kCap and records exactly 100 dropped");
    dictate_engine_abort_stream(eng);
    check(dictate_engine_stream_dropped_samples(eng) == 0u &&
              dictate_engine_dropped_samples(eng) == expected_total + 100u,
          "abort_stream resets stream_dropped_samples to 0 while preserving lifetime dropped_samples");

    dictate_engine_destroy(eng);
}

class StressNoopTranscriber final : public dictate::Transcriber {
  public:
    const char *encoder_device() const override { return "StressNoop"; }

  protected:
    std::string transcribe(const float *, size_t, dictate::Language) override { return ""; }
    std::vector<dictate::Word> transcribe_words(const float *, size_t, dictate::Language) override { return {}; }
};

void test_ffi_concurrent_push_boundary_fence_stress() {
    auto tr = std::make_unique<StressNoopTranscriber>();
    dictate_engine_c *eng = dictate_engine_create();
    dictate_loaded_model_c *model = dictate::detail::create_test_loaded_model(std::move(tr));
    char err[256]{};
    dictate_model_destroy(exchange_raw(eng, model, err, sizeof(err)));

    constexpr size_t kCap = dictate::SpscSampleRing::capacity;
    std::vector<float> big_chunk(kCap + 2048u);
    for (size_t i = 0; i < big_chunk.size(); ++i)
        big_chunk[i] = (i & 1u) ? 0.25f : -0.25f;
    std::vector<float> med_chunk(kCap / 4u + 1024u);
    for (size_t i = 0; i < med_chunk.size(); ++i)
        med_chunk[i] = (i & 1u) ? 0.2f : -0.2f;
    std::vector<float> tiny_chunk(128u, 0.1f);

    std::atomic<bool> stop_producer{false};
    std::atomic<bool> use_tiny_mode{false};
    std::atomic<uint32_t> tiny_push_budget{0};
    std::atomic<uint64_t> producer_iters{0};
    std::atomic<uint64_t> producer_tiny_iters{0};
    std::atomic<uint64_t> total_accepted{0};

    // Single RT-style producer hammering push_audio_checked concurrently with stream lifecycle transitions.
    // In tiny (non-overflowing) mode, cap accepted chunks per test stream to 128 x 128 = 16384 samples (< kCap = 65536)
    // so an OS scheduler preemption > 20 us between start_stream and stop_stream cannot genuinely overflow the ring.
    std::thread producer([&] {
        uint64_t iter = 0;
        while (!stop_producer.load(std::memory_order_acquire)) {
            const bool tiny = use_tiny_mode.load(std::memory_order_acquire);
            if (tiny && tiny_push_budget.load(std::memory_order_acquire) == 0u) {
                producer_tiny_iters.fetch_add(1u, std::memory_order_release);
                std::this_thread::yield();
                continue;
            }
            const float *src = tiny ? tiny_chunk.data() : ((iter & 1u) ? big_chunk.data() : med_chunk.data());
            const size_t len = tiny ? tiny_chunk.size() : ((iter & 1u) ? big_chunk.size() : med_chunk.size());
            const size_t kept = dictate_engine_push_audio(eng, src, len, 0.2f);
            if (tiny && kept > 0u) {
                uint32_t rem = tiny_push_budget.load(std::memory_order_relaxed);
                while (rem > 0u &&
                       !tiny_push_budget.compare_exchange_weak(rem, rem - 1u, std::memory_order_acq_rel)) {
                }
            }
            total_accepted.fetch_add(uint64_t(kept), std::memory_order_relaxed);
            ++iter;
            producer_iters.store(iter, std::memory_order_release);
            if (tiny) {
                producer_tiny_iters.fetch_add(1u, std::memory_order_release);
            }
        }
    });

    bool all_starts_ok = true;
    bool all_stop_snapshots_consistent = true;
    bool all_stop_exact_conservation = true;
    bool all_post_stop_quiescent = true;
    bool all_post_abort_quiescent = true;
    bool all_clean_stream_zero_drops = true;
    uint64_t total_stop_stream_drops = 0;

    constexpr int kCycles = 200;
    for (int cycle = 0; cycle < kCycles; ++cycle) {
        use_tiny_mode.store(false, std::memory_order_release);

        // Engine is idle & quiescent before start_stream.
        const uint64_t lifetime_before = uint64_t(dictate_engine_dropped_samples(eng));
        if (dictate_engine_available_samples(eng) != 0u)
            all_post_stop_quiescent = false;

        if (dictate_engine_start_stream(eng, "en", true, err, sizeof(err)) != 0) {
            all_starts_ok = false;
            break;
        }

        // Let the producer execute several concurrent overflowing pushes during this stream.
        const uint64_t start_iter = producer_iters.load(std::memory_order_acquire);
        const auto wait_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(50);
        while (producer_iters.load(std::memory_order_acquire) < start_iter + 6u &&
               std::chrono::steady_clock::now() < wait_deadline) {
            std::this_thread::yield();
        }

        if ((cycle % 3) == 0) {
            dictate_poll_snapshot_c poll_snap{};
            dictate_engine_poll_stream(eng, 0u, nullptr, &poll_snap);
            dictate_poll_snapshot_free(&poll_snap);
        }

        auto wait_close_input = [&]() -> bool {
            const uint64_t sid = dictate_engine_stream_id(eng);
            dictate_status_c close_rc = DICTATE_BUSY;
            const auto close_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(50);
            while ((close_rc = dictate_engine_close_input(eng, sid)) == DICTATE_BUSY &&
                   std::chrono::steady_clock::now() < close_deadline) {
                std::this_thread::yield();
            }
            return close_rc == DICTATE_OK;
        };

        if ((cycle & 1) == 0) {
            // Stop cycle: seal input non-blockingly until quiescent, then snapshot dropped_samples.
            if (!wait_close_input()) {
                all_post_stop_quiescent = false;
                break;
            }
            dictate_poll_snapshot_c snap{};
            dictate_engine_stop_stream(eng, &snap);
            const uint64_t stream_drops_imm = dictate_engine_stream_dropped_samples(eng);
            const uint64_t lifetime_after = uint64_t(dictate_engine_dropped_samples(eng));
            const size_t avail_after = dictate_engine_available_samples(eng);

            if (!snap.is_finished || snap.dropped_samples != stream_drops_imm)
                all_stop_snapshots_consistent = false;
            if (lifetime_after - lifetime_before != snap.dropped_samples)
                all_stop_exact_conservation = false;
            if (avail_after != 0u)
                all_post_stop_quiescent = false;
            total_stop_stream_drops += snap.dropped_samples;

            // Keep producer hammering while stopped: zero post-stop ring writes or drop-counter drift permitted.
            const uint64_t post_stop_iter = producer_iters.load(std::memory_order_acquire);
            for (int w = 0; w < 64; ++w) {
                std::this_thread::yield();
                if (producer_iters.load(std::memory_order_acquire) >= post_stop_iter + 8u)
                    break;
            }
            if (dictate_engine_stream_dropped_samples(eng) != snap.dropped_samples ||
                uint64_t(dictate_engine_dropped_samples(eng)) != lifetime_after ||
                dictate_engine_available_samples(eng) != 0u) {
                all_post_stop_quiescent = false;
            }
            dictate_poll_snapshot_free(&snap);
        } else {
            // Abort cycle: seal input non-blockingly until quiescent, then stream_dropped_samples and ring must stay 0.
            if (!wait_close_input()) {
                all_post_abort_quiescent = false;
                break;
            }
            dictate_engine_abort_stream(eng);
            const uint64_t stream_drops_imm = dictate_engine_stream_dropped_samples(eng);
            const uint64_t lifetime_after = uint64_t(dictate_engine_dropped_samples(eng));
            const size_t avail_after = dictate_engine_available_samples(eng);
            if (stream_drops_imm != 0u || avail_after != 0u)
                all_post_abort_quiescent = false;

            const uint64_t post_abort_iter = producer_iters.load(std::memory_order_acquire);
            for (int w = 0; w < 64; ++w) {
                std::this_thread::yield();
                if (producer_iters.load(std::memory_order_acquire) >= post_abort_iter + 8u)
                    break;
            }
            if (dictate_engine_stream_dropped_samples(eng) != 0u ||
                uint64_t(dictate_engine_dropped_samples(eng)) != lifetime_after ||
                dictate_engine_available_samples(eng) != 0u) {
                all_post_abort_quiescent = false;
            }

            // Follow overflowing abort immediately with a tiny non-overflowing stream: zero cross-stream drops.
            if ((cycle % 5) == 1) {
                tiny_push_budget.store(128u, std::memory_order_release); // max 16384 accepted samples << 65536 ring cap
                use_tiny_mode.store(true, std::memory_order_release);
                const uint64_t tiny_before = producer_tiny_iters.load(std::memory_order_acquire);
                const auto tiny_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(50);
                while (producer_tiny_iters.load(std::memory_order_acquire) == tiny_before &&
                       std::chrono::steady_clock::now() < tiny_deadline) {
                    std::this_thread::yield();
                }
                if (dictate_engine_start_stream(eng, "en", true, err, sizeof(err)) != 0) {
                    all_starts_ok = false;
                    break;
                }
                const uint64_t tiny_in_stream = producer_tiny_iters.load(std::memory_order_acquire);
                for (int w = 0; w < 16; ++w) {
                    std::this_thread::yield();
                    if (producer_tiny_iters.load(std::memory_order_acquire) >= tiny_in_stream + 2u)
                        break;
                }
                if (!wait_close_input()) {
                    all_clean_stream_zero_drops = false;
                    break;
                }
                dictate_poll_snapshot_c clean_snap{};
                dictate_engine_stop_stream(eng, &clean_snap);
                if (!clean_snap.is_finished || clean_snap.dropped_samples != 0u ||
                    dictate_engine_stream_dropped_samples(eng) != 0u) {
                    all_clean_stream_zero_drops = false;
                }
                dictate_poll_snapshot_free(&clean_snap);
            }
        }
    }

    stop_producer.store(true, std::memory_order_release);
    producer.join();

    check(all_starts_ok, "concurrent fence stress: all start_stream cycles succeeded");
    check(all_stop_snapshots_consistent,
          "concurrent fence stress: stop_stream snapshot dropped_samples always matches stream_dropped_samples");
    check(all_stop_exact_conservation,
          "concurrent fence stress: lifetime dropped delta equals exact stop_stream dropped_samples");
    check(all_post_stop_quiescent,
          "concurrent fence stress: zero post-stop ring writes or drop-counter drift under producer hammering");
    check(all_post_abort_quiescent,
          "concurrent fence stress: zero post-abort ring writes or drop-counter contamination under producer hammering");
    check(all_clean_stream_zero_drops,
          "concurrent fence stress: non-overflowing stream after overflowing abort sees zero cross-stream drops");
    check(producer_iters.load(std::memory_order_acquire) > uint64_t(kCycles) &&
              total_accepted.load(std::memory_order_relaxed) > 0u && total_stop_stream_drops > 0u,
          "concurrent fence stress: exercised real concurrent pushes, accepts, and ring overflows");

    dictate_engine_destroy(eng);
}

void test_p02_stream_binding_close_credited_poll_try_reset_and_exchange_v2() {
    class P02ProbeTranscriber final : public dictate::Transcriber {
      public:
        dictate_engine_c *engine = nullptr;
        int reset_calls = 0;
        bool throw_on_vocab = false;
        dictate_status_c reset_status_during_trim = DICTATE_OK;
        dictate_status_c exchange_status_during_trim = DICTATE_OK;
        dictate_loaded_model_c *probe_incoming = nullptr;
        size_t last_seen_samples = 0;
        std::vector<float> seen_audio;

        const char *encoder_device() const override { return "P02Mock"; }
        void reset_inference_cache() override { ++reset_calls; }
        void set_vocab(const std::string &) override {
            if (throw_on_vocab)
                throw std::runtime_error("vocab rejected");
        }
        void trim_idle_scratch() override {
            if (!engine)
                return;
            reset_status_during_trim = dictate_engine_reset_inference_cache(engine);
            dictate_loaded_model_c *retired = reinterpret_cast<dictate_loaded_model_c *>(0x1);
            char ebuf[128]{};
            exchange_status_during_trim =
                dictate_engine_exchange_model(engine, &probe_incoming, &retired, ebuf, sizeof(ebuf));
            if (retired != nullptr)
                exchange_status_during_trim = DICTATE_FAILED;
        }

      protected:
        std::string transcribe(const float *, size_t, dictate::Language) override { return ""; }
        std::vector<dictate::Word> transcribe_words(const float *samples, size_t n, dictate::Language) override {
            constexpr size_t kPad = dictate::sample_rate * 240 / 1000;
            const size_t len = n > kPad ? (n - kPad) : n;
            last_seen_samples = len;
            seen_audio.assign(samples, samples + len);
            return {{"ok", 0, len, 0.99f, 0.9f}};
        }
    };

    // 1. try_reset_inference_cache: invalid, unloaded, ok, busy (streaming/closing/trimming), ok after stop.
    {
        dictate_engine_c *eng = dictate_engine_create();
        check(dictate_engine_reset_inference_cache(nullptr) == DICTATE_INVALID,
              "P0.2 try_reset returns DICTATE_INVALID on null engine");
        check(dictate_engine_reset_inference_cache(eng) == DICTATE_NOT_LOADED,
              "P0.2 try_reset returns DICTATE_NOT_LOADED when unloaded");

        auto p_up = std::make_unique<P02ProbeTranscriber>();
        P02ProbeTranscriber *p = p_up.get();
        p->engine = eng;
        dictate_loaded_model_c *m = dictate::detail::create_test_loaded_model(std::move(p_up));
        dictate_loaded_model_c *retired = nullptr;
        char err[256]{};
        check(dictate_engine_exchange_model(eng, &m, &retired, err, sizeof(err)) == DICTATE_OK &&
                  m == nullptr && retired == nullptr && dictate_engine_is_model_loaded(eng),
              "P0.2 exchange_model_v2 installs model, nulls incoming, returns null retired");

        check(dictate_engine_reset_inference_cache(eng) == DICTATE_OK && p->reset_calls == 1,
              "P0.2 try_reset returns DICTATE_OK when loaded and idle");

        auto inc_tr = std::make_unique<P02ProbeTranscriber>();
        dictate_loaded_model_c *inc_m = dictate::detail::create_test_loaded_model(std::move(inc_tr));
        p->probe_incoming = inc_m;
        check(dictate_engine_trim_scratch(eng) && p->reset_status_during_trim == DICTATE_BUSY &&
                  p->exchange_status_during_trim == DICTATE_BUSY && p->probe_incoming == inc_m,
              "P0.2 try_reset and exchange_model_v2 return DICTATE_BUSY inside TrimGuard without consuming incoming");
        dictate_model_destroy(inc_m);
        p->probe_incoming = nullptr;

        // Alias rejection and null pointer slots.
        dictate_loaded_model_c *alias_slot = nullptr;
        check(dictate_engine_exchange_model(eng, &alias_slot, &alias_slot, err, sizeof(err)) == DICTATE_INVALID,
              "P0.2 exchange_model_v2 rejects incoming == retired alias");
        check(dictate_engine_exchange_model(eng, nullptr, &retired, err, sizeof(err)) == DICTATE_INVALID &&
                  dictate_engine_exchange_model(eng, &alias_slot, nullptr, err, sizeof(err)) == DICTATE_INVALID,
              "P0.2 exchange_model_v2 rejects null incoming/retired slots");

        // Monotonic nonzero stream_id, paused producer -> close_input DICTATE_BUSY, release -> DICTATE_OK.
        check(dictate_engine_stream_id(eng) == 0u, "P0.2 idle stream_id is 0");
        check(dictate_engine_start_stream(eng, "en", true, err, sizeof(err)) == 0, "P0.2 start stream 1");
        const uint64_t sid1 = dictate_engine_stream_id(eng);
        check(sid1 == 1u, "P0.2 first stream_id is 1");
        check(dictate_engine_reset_inference_cache(eng) == DICTATE_BUSY && p->reset_calls == 1,
              "P0.2 try_reset returns DICTATE_BUSY while streaming");

        // Stale stream_id rejected on push and close_input.
        std::vector<float> chunk(1280, 0.25f);
        check(dictate_engine_push_for_stream(eng, sid1 + 1u, chunk.data(), chunk.size(), 0.25f) == 0u,
              "P0.2 push_for_stream rejects mismatched stream_id");
        check(dictate_engine_close_input(eng, 0u) == DICTATE_STALE &&
                  dictate_engine_close_input(eng, sid1 + 1u) == DICTATE_STALE,
              "P0.2 close_input rejects zero and mismatched stream_id with DICTATE_STALE");

        // Deterministically pause producer inside push critical section.
        check(dictate::detail::test_try_acquire_producer(eng, sid1),
              "P0.2 simulated producer acquires active_producer bit via strong CAS");
        check(!dictate::detail::test_try_acquire_producer(eng, sid1),
              "P0.2 second concurrent producer refused while active_producer is set");
        check(dictate_engine_push_for_stream(eng, sid1, chunk.data(), chunk.size(), 0.25f) == 0u,
              "P0.2 push_for_stream refuses concurrent producer");

        // exchange_model_v2 refuses while producer paused (leaves stream & incoming intact).
        auto bus_tr = std::make_unique<P02ProbeTranscriber>();
        dictate_loaded_model_c *bus_m = dictate::detail::create_test_loaded_model(std::move(bus_tr));
        dictate_loaded_model_c *bus_ret = reinterpret_cast<dictate_loaded_model_c *>(0x1);
        check(dictate_engine_exchange_model(eng, &bus_m, &bus_ret, err, sizeof(err)) == DICTATE_BUSY &&
                  bus_m != nullptr && bus_ret == nullptr && dictate_engine_is_streaming(eng),
              "P0.2 exchange_model_v2 returns DICTATE_BUSY when producer is active without sealing stream");
        dictate_model_destroy(bus_m);

        // close_input seals binding immediately and returns DICTATE_BUSY while producer is paused.
        check(dictate_engine_close_input(eng, sid1) == DICTATE_BUSY,
              "P0.2 close_input returns DICTATE_BUSY while producer is paused");
        check(!dictate_engine_is_streaming(eng) && dictate_engine_stream_id(eng) == sid1,
              "P0.2 close_input clears accepting while preserving closing binding ID");
        check(dictate_engine_push_for_stream(eng, sid1, chunk.data(), chunk.size(), 0.25f) == 0u,
              "P0.2 push_for_stream rejected after close_input");
        check(dictate_engine_reset_inference_cache(eng) == DICTATE_BUSY,
              "P0.2 try_reset stays DICTATE_BUSY while close_requested/active_producer set");

        // stop_stream while producer still paused MUST NOT finalize or drop state.
        dictate_poll_snapshot_c busy_stop{};
        dictate_engine_stop_stream(eng, &busy_stop);
        check(!busy_stop.is_finished && std::strlen(busy_stop.error_message) > 0,
              "P0.2 stop_stream refuses to finalize while producer is still active");
        dictate_poll_snapshot_free(&busy_stop);

        // Release paused producer -> close_input now returns DICTATE_OK and stop_stream succeeds.
        dictate::detail::test_release_producer(eng);
        check(dictate_engine_close_input(eng, sid1) == DICTATE_OK,
              "P0.2 close_input returns DICTATE_OK once producer exits");
        check(dictate_engine_close_input(eng, sid1) == DICTATE_OK,
              "P0.2 close_input is idempotent before stop_stream");

        dictate_poll_snapshot_c fin{};
        dictate_engine_stop_stream(eng, &fin);
        check(fin.is_finished && dictate_engine_stream_id(eng) == 0u,
              "P0.2 stop_stream finalizes sealed binding and clears stream_id to 0");
        dictate_poll_snapshot_free(&fin);
        check(dictate_engine_close_input(eng, sid1) == DICTATE_STALE,
              "P0.2 close_input returns DICTATE_STALE after stop_stream completes");
        check(dictate_engine_reset_inference_cache(eng) == DICTATE_OK && p->reset_calls == 2,
              "P0.2 try_reset succeeds after stream finishes (gen preserved in upper bits)");
        check(dictate_engine_trim_scratch(eng),
              "P0.2 trim_scratch succeeds after stream finishes (gen preserved in upper bits)");

        // Stream 2 gets monotonically higher ID (2).
        check(dictate_engine_start_stream(eng, "en", true, err, sizeof(err)) == 0 &&
                  dictate_engine_stream_id(eng) == 2u,
              "P0.2 second stream gets monotonic stream_id == 2");
        check(dictate_engine_push_for_stream(eng, sid1, chunk.data(), chunk.size(), 0.25f) == 0u,
              "P0.2 stale stream_id 1 rejected on stream 2");
        dictate_engine_abort_stream(eng);
        check(dictate_engine_stream_id(eng) == 0u, "P0.2 abort_stream clears stream_id to 0");

        // Stream ID overflow refusal.
        dictate::detail::test_set_engine_stream_gen(eng, dictate::detail::test_max_stream_gen());
        check(dictate_engine_start_stream(eng, "en", true, err, sizeof(err)) != 0 &&
                  dictate_engine_stream_id(eng) == 0u && !dictate_engine_is_streaming(eng),
              "P0.2 start_stream refuses stream_id overflow/wraparound");
        dictate::detail::test_set_engine_stream_gen(eng, 2u);

        // exchange_model_v2 vocab failure preserves existing model and incoming ownership.
        auto bad_tr = std::make_unique<P02ProbeTranscriber>();
        bad_tr->throw_on_vocab = true;
        dictate_loaded_model_c *bad_m = dictate::detail::create_test_loaded_model(std::move(bad_tr));
        check(dictate_engine_set_vocab(eng, "/tmp/p02_vocab.txt", err, sizeof(err)) == 0,
              "P0.2 set_vocab sets active vocab path");
        dictate_loaded_model_c *bad_ret = reinterpret_cast<dictate_loaded_model_c *>(0x1);
        check(dictate_engine_exchange_model(eng, &bad_m, &bad_ret, err, sizeof(err)) == DICTATE_FAILED &&
                  bad_m != nullptr && bad_ret == nullptr && dictate_engine_is_model_loaded(eng),
              "P0.2 exchange_model_v2 failure preserves incoming and active model, nulls retired");
        dictate_model_destroy(bad_m);
        check(dictate_engine_set_vocab(eng, "", err, sizeof(err)) == 0, "P0.2 clear vocab");

        // exchange_model_v2 swap succeeds and returns prior model in *retired.
        auto next_tr = std::make_unique<P02ProbeTranscriber>();
        dictate_loaded_model_c *next_m = dictate::detail::create_test_loaded_model(std::move(next_tr));
        dictate_loaded_model_c *old_ret = nullptr;
        check(dictate_engine_exchange_model(eng, &next_m, &old_ret, err, sizeof(err)) == DICTATE_OK &&
                  next_m == nullptr && old_ret != nullptr && dictate_engine_is_model_loaded(eng),
              "P0.2 exchange_model_v2 swap returns prior model via *retired and nulls *incoming");
        dictate_model_destroy(old_ret);

        // exchange_model_v2 null unload.
        dictate_loaded_model_c *null_in = nullptr;
        dictate_loaded_model_c *unloaded_ret = nullptr;
        check(dictate_engine_exchange_model(eng, &null_in, &unloaded_ret, err, sizeof(err)) == DICTATE_OK &&
                  null_in == nullptr && unloaded_ret != nullptr && !dictate_engine_is_model_loaded(eng),
              "P0.2 exchange_model_v2 null unload returns previous model and clears loaded flag");
        dictate_model_destroy(unloaded_ret);
        dictate_engine_destroy(eng);
    }

    // 2. poll_credited: uncredited push between consume and drain never drains early; reset during publish discards
    //    pre-reset audio even when late credits arrive after post-reset samples (zero double read).
    {
        auto p_up = std::make_unique<P02ProbeTranscriber>();
        P02ProbeTranscriber *p = p_up.get();
        dictate_engine_c *eng = dictate_engine_create();
        dictate_loaded_model_c *m = dictate::detail::create_test_loaded_model(std::move(p_up));
        dictate_loaded_model_c *retired = nullptr;
        char err[256]{};
        check(dictate_engine_exchange_model(eng, &m, &retired, err, sizeof(err)) == DICTATE_OK,
              "P0.2 credited poll model install");
        check(dictate_engine_start_stream(eng, "en", true, err, sizeof(err)) == 0,
              "P0.2 credited poll start stream");
        const uint64_t sid = dictate_engine_stream_id(eng);
        dictate_poll_gate_c *gate = dictate_poll_gate_create(1280);
        check(gate != nullptr, "P0.2 poll gate created");

        std::vector<float> c1(6400);
        std::vector<float> c2(1600);
        for (size_t i = 0; i < c1.size(); ++i)
            c1[i] = (i & 1u) ? 0.25f : -0.25f;
        for (size_t i = 0; i < c2.size(); ++i)
            c2[i] = (i & 1u) ? 0.75f : -0.75f;
        // Push c1 (credited) and c2 (NOT yet credited — simulates push between credit consume and drain).
        check(dictate_engine_push_for_stream(eng, sid, c1.data(), c1.size(), 0.25f) == c1.size(),
              "P0.2 push c1");
        (void)dictate_poll_gate_audio_arrived(gate, c1.size());
        check(dictate_engine_push_for_stream(eng, sid, c2.data(), c2.size(), 0.75f) == c2.size(),
              "P0.2 push uncredited c2");

        dictate_poll_snapshot_c snap{};
        check(dictate_engine_poll_stream(eng, sid + 99u, gate, &snap) == DICTATE_STALE,
              "P0.2 poll_credited rejects stale stream_id without consuming gate credits");
        dictate_poll_snapshot_free(&snap);

        auto max_abs = [](const std::vector<float> &v) {
            float m = 0.f;
            for (float x : v)
                m = std::max(m, std::fabs(x));
            return m;
        };

        check(dictate_engine_poll_stream(eng, sid, gate, &snap) == DICTATE_OK &&
                  dictate_engine_available_samples(eng) == c2.size() && p->last_seen_samples == c1.size() &&
                  std::fabs(max_abs(p->seen_audio) - 0.25f) < 1e-6f,
              "P0.2 poll_credited drains only credited c1, leaving uncredited c2 in ring");
        dictate_poll_snapshot_free(&snap);

        // Now reset while c2 is still uncredited (reset during publish).
        (void)dictate_engine_reset_segment(eng);
        dictate_engine_apply_pending_segment_reset(eng);
        check(dictate_engine_available_samples(eng) == 0u, "P0.2 reset discards uncredited c2");

        // Post-reset chunk c3 pushed and credited BEFORE late c2 credit arrives.
        std::vector<float> c3(8000);
        for (size_t i = 0; i < c3.size(); ++i)
            c3[i] = (i & 1u) ? 0.50f : -0.50f;
        check(dictate_engine_push_for_stream(eng, sid, c3.data(), c3.size(), 0.50f) == c3.size(),
              "P0.2 push post-reset c3");
        (void)dictate_poll_gate_audio_arrived(gate, c3.size());

        p->last_seen_samples = 0;
        p->seen_audio.clear();
        check(dictate_engine_poll_stream(eng, sid, gate, &snap) == DICTATE_OK &&
                  p->last_seen_samples == (c3.size() - c2.size()) &&
                  dictate_engine_available_samples(eng) == c2.size() &&
                  std::fabs(max_abs(p->seen_audio) - 0.50f) < 1e-6f,
              "P0.2 post-reset poll_credited drains only post-reset audio up to credited ledger (no pre-reset leak)");
        dictate_poll_snapshot_free(&snap);

        // Late credit for discarded c2 finally arrives -> releases remaining 1600 of c3 exactly once.
        (void)dictate_poll_gate_audio_arrived(gate, c2.size());
        check(dictate_engine_poll_stream(eng, sid, gate, &snap) == DICTATE_OK &&
                  p->last_seen_samples == c3.size() && dictate_engine_available_samples(eng) == 0u &&
                  std::fabs(max_abs(p->seen_audio) - 0.50f) < 1e-6f,
              "P0.2 late credit for discarded c2 reconciles ledger cleanly with zero double-read or pre-reset audio");
        dictate_poll_snapshot_free(&snap);

        dictate_poll_gate_close(gate);
        dictate_poll_gate_destroy(gate);
        dictate_engine_abort_stream(eng);
        dictate_engine_destroy(eng);
    }
}

} // namespace

int main() {
    test_c11_and_realtime_primitives();
    test_concurrent_spsc_and_poll_gate_under_tsan();
    test_bundle_manifest_and_staged_cohere_resolution();
    test_atomic_segment_reset_audio_conservation_and_exception_safety();
    test_idle_scratch_reclaim_ffi();
    test_ffi_confidence_attribution_and_future_cursor_reset_guard();
    {
        class ReconcilingMockTranscriber final : public dictate::Transcriber {
          public:
            const char *encoder_device() const override { return "RecMock"; }
          protected:
            std::string transcribe(const float *, size_t, dictate::Language) override { return ""; }
            std::vector<dictate::Word> transcribe_words(const float *, size_t n, dictate::Language) override {
                constexpr size_t kPad = dictate::sample_rate * 240 / 1000;
                const size_t len = n > kPad ? (n - kPad) : n;
                if (len < 20000) {
                    timing_.hotword_hits = 1u;
                    return {
                        {"first", 1600, 6400, 0.92f, 0.8f},
                        {"principle", 6400, 12800, 0.61f, 0.2f},
                        {"every", 12800, 16000, 0.90f, 0.7f},
                    };
                }
                timing_.hotword_hits = 2u;
                return {
                    {"first", 1600, 6400, 0.97f, 0.9f},
                    {"principles,", 6400, 12800, 0.96f, 0.9f},
                    {"every", 12800, 16000, 0.95f, 0.9f},
                    {"boundary.", 16000, 22400, 0.98f, 0.9f},
                };
            }
        };
        auto tr = std::make_unique<ReconcilingMockTranscriber>();
        dictate_engine_c *eng = dictate_engine_create();
        dictate_loaded_model_c *model = dictate::detail::create_test_loaded_model(std::move(tr));
        char err[256]{};
        dictate_model_destroy(exchange_raw(eng, model, err, sizeof(err)));
        check(dictate_engine_start_stream(eng, "en", true, err, sizeof(err)) == 0, "start stream for stop reconcile");
        std::vector<float> chunk(1280);
        for (size_t i = 0; i < chunk.size(); ++i)
            chunk[i] = (i & 1u) ? 0.2f : -0.2f;
        for (size_t t = 0; t < 15; ++t) {
            dictate_engine_push_audio(eng, chunk.data(), chunk.size(), 0.2f);
            dictate_poll_snapshot_c snap{};
            dictate_engine_poll_stream(eng, 0u, nullptr, &snap);
            dictate_poll_snapshot_free(&snap);
        }
        for (size_t t = 0; t < 5; ++t)
            dictate_engine_push_audio(eng, chunk.data(), chunk.size(), 0.2f);
        dictate_poll_snapshot_c fin{};
        dictate_engine_stop_stream(eng, &fin);
        check(fin.committed_text &&
                  std::strcmp(fin.committed_text, "first principles, every boundary.") == 0 &&
                  fin.committed_confidence_count == 4u &&
                  std::fabs(fin.committed_confidences[1] - 0.96f) < 1e-5f &&
                  fin.stop_reconciled_words == 1u &&
                  fin.last_hotword_hits == 2u &&
                  fin.stream_hotword_hits == 2u,
              "stop_stream reconciles single-window partial commit, counts 1 rewritten word, and conserves hotword hits");
        dictate_poll_snapshot_free(&fin);
        dictate_engine_destroy(eng);
    }
    // Stop-time reconciliation after (a) leading silence advancing offset > 0, (b) compact_pause separating two
    // utterances (reconciles sentence 2 while preserving sentence 1 verbatim), and (c) mid-utterance sliding trim
    // (> 8.4 s) disabling reconciliation so earlier committed words are never overwritten.
    {
        class OffsetReconcilingMockTranscriber final : public dictate::Transcriber {
          public:
            const char *encoder_device() const override { return "OffsetReconcileMock"; }
          protected:
            std::string transcribe(const float *, size_t, dictate::Language) override { return ""; }
            std::vector<dictate::Word> transcribe_words(const float *samples, size_t n, dictate::Language) override {
                size_t first_voiced = n;
                size_t voiced_count = 0;
                for (size_t i = 0; i < n; ++i) {
                    if (std::fabs(samples[i]) > 0.01f) {
                        if (first_voiced == n)
                            first_voiced = i;
                        ++voiced_count;
                    }
                }
                const size_t base = (first_voiced < n) ? first_voiced : 0u;
                if (voiced_count < 20000) {
                    return {
                        {"first", base, base + 4800, 0.92f, 0.8f},
                        {"principle", base + 4800, base + 9600, 0.61f, 0.2f},
                        {"every", base + 9600, base + 14400, 0.90f, 0.7f},
                    };
                }
                return {
                    {"first", base, base + 4800, 0.97f, 0.9f},
                    {"principles,", base + 4800, base + 9600, 0.96f, 0.9f},
                    {"every", base + 9600, base + 14400, 0.95f, 0.9f},
                    {"boundary.", base + 14400, base + 19200, 0.98f, 0.9f},
                };
            }
        };
        auto tr = std::make_unique<OffsetReconcilingMockTranscriber>();
        dictate_engine_c *eng = dictate_engine_create();
        dictate_loaded_model_c *model = dictate::detail::create_test_loaded_model(std::move(tr));
        char err[256]{};
        dictate_model_destroy(exchange_raw(eng, model, err, sizeof(err)));
        check(dictate_engine_start_stream(eng, "en", true, err, sizeof(err)) == 0,
              "start stream for leading-silence stop reconcile");
        std::vector<float> silence(1280, 0.0f);
        std::vector<float> voiced(1280);
        for (size_t i = 0; i < voiced.size(); ++i)
            voiced[i] = (i & 1u) ? 0.2f : -0.2f;
        // > 4.0 s of leading silence advances LiveStream::offset() > 0 while agreement().committed is empty.
        for (size_t t = 0; t < 60; ++t) {
            dictate_engine_push_audio(eng, silence.data(), silence.size(), 0.0f);
            dictate_poll_snapshot_c snap{};
            dictate_engine_poll_stream(eng, 0u, nullptr, &snap);
            dictate_poll_snapshot_free(&snap);
        }
        for (size_t t = 0; t < 15; ++t) {
            dictate_engine_push_audio(eng, voiced.data(), voiced.size(), 0.2f);
            dictate_poll_snapshot_c snap{};
            dictate_engine_poll_stream(eng, 0u, nullptr, &snap);
            dictate_poll_snapshot_free(&snap);
        }
        for (size_t t = 0; t < 5; ++t)
            dictate_engine_push_audio(eng, voiced.data(), voiced.size(), 0.2f);
        dictate_poll_snapshot_c fin{};
        dictate_engine_stop_stream(eng, &fin);
        check(fin.committed_text &&
                  std::strcmp(fin.committed_text, "first principles, every boundary.") == 0 &&
                  fin.committed_confidence_count == 4u &&
                  std::fabs(fin.committed_confidences[1] - 0.96f) < 1e-5f &&
                  fin.stop_reconciled_words == 1u,
              "stop_stream still reconciles utterance after leading silence advances stream offset > 0");
        dictate_poll_snapshot_free(&fin);
        dictate_engine_destroy(eng);
    }
    {
        class TwoUtteranceReconcileMock final : public dictate::Transcriber {
            int phase_ = 0;
          public:
            const char *encoder_device() const override { return "TwoUttReconcileMock"; }
          protected:
            std::string transcribe(const float *, size_t, dictate::Language) override { return ""; }
            std::vector<dictate::Word> transcribe_words(const float *samples, size_t n, dictate::Language) override {
                size_t first_voiced = n;
                size_t last_voiced = 0;
                size_t voiced_count = 0;
                for (size_t i = 0; i < n; ++i) {
                    if (std::fabs(samples[i]) > 0.01f) {
                        if (first_voiced == n)
                            first_voiced = i;
                        last_voiced = i;
                        ++voiced_count;
                    }
                }
                const size_t base = (first_voiced < n) ? first_voiced : 0u;
                // Detect transition to utterance 2 after compact_pause drops utterance 1's audio.
                if (phase_ == 0 && voiced_count > 0 && (n - last_voiced) > 20000) {
                    return {
                        {"Hello", base, base + 4800, 0.96f, 0.9f},
                        {"world.", base + 4800, base + 9600, 0.97f, 0.9f},
                    };
                }
                if (phase_ == 0 && voiced_count > 0 && first_voiced < n && last_voiced < 20000) {
                    return {
                        {"Hello", base, base + 4800, 0.96f, 0.9f},
                        {"world.", base + 4800, base + 9600, 0.97f, 0.9f},
                    };
                }
                phase_ = 1;
                if (voiced_count < 16000) {
                    return {
                        {"Next", base, base + 4800, 0.93f, 0.8f},
                        {"principle", base + 4800, base + 9600, 0.62f, 0.2f},
                        {"works", base + 9600, base + 14400, 0.91f, 0.8f},
                    };
                }
                return {
                    {"Next", base, base + 4800, 0.96f, 0.9f},
                    {"principles,", base + 4800, base + 9600, 0.95f, 0.9f},
                    {"works", base + 9600, base + 14400, 0.95f, 0.9f},
                    {"better.", base + 14400, base + 19200, 0.98f, 0.9f},
                };
            }
        };
        auto tr = std::make_unique<TwoUtteranceReconcileMock>();
        dictate_engine_c *eng = dictate_engine_create();
        dictate_loaded_model_c *model = dictate::detail::create_test_loaded_model(std::move(tr));
        char err[256]{};
        dictate_model_destroy(exchange_raw(eng, model, err, sizeof(err)));
        check(dictate_engine_start_stream(eng, "en", true, err, sizeof(err)) == 0,
              "start stream for two-utterance compact_pause reconcile");
        std::vector<float> silence(1280, 0.0f);
        std::vector<float> voiced(1280);
        for (size_t i = 0; i < voiced.size(); ++i)
            voiced[i] = (i & 1u) ? 0.2f : -0.2f;
        // Utterance 1 (~0.96 s voiced + ~2.7 s silence > compact_pause).
        for (size_t t = 0; t < 12; ++t) {
            dictate_engine_push_audio(eng, voiced.data(), voiced.size(), 0.2f);
            dictate_poll_snapshot_c snap{};
            dictate_engine_poll_stream(eng, 0u, nullptr, &snap);
            dictate_poll_snapshot_free(&snap);
        }
        for (size_t t = 0; t < 34; ++t) {
            dictate_engine_push_audio(eng, silence.data(), silence.size(), 0.0f);
            dictate_poll_snapshot_c snap{};
            dictate_engine_poll_stream(eng, 0u, nullptr, &snap);
            dictate_poll_snapshot_free(&snap);
        }
        // Utterance 2.
        for (size_t t = 0; t < 12; ++t) {
            dictate_engine_push_audio(eng, voiced.data(), voiced.size(), 0.2f);
            dictate_poll_snapshot_c snap{};
            dictate_engine_poll_stream(eng, 0u, nullptr, &snap);
            dictate_poll_snapshot_free(&snap);
        }
        for (size_t t = 0; t < 4; ++t)
            dictate_engine_push_audio(eng, voiced.data(), voiced.size(), 0.2f);
        dictate_poll_snapshot_c fin{};
        dictate_engine_stop_stream(eng, &fin);
        check(fin.committed_text &&
                  std::strcmp(fin.committed_text, "Hello world. Next principles, works better.") == 0 &&
                  fin.committed_confidence_count == 6u &&
                  std::fabs(fin.committed_confidences[0] - 0.96f) < 1e-5f &&
                  std::fabs(fin.committed_confidences[3] - 0.95f) < 1e-5f &&
                  fin.stop_reconciled_words == 1u,
              "stop_stream reconciles utterance 2 after compact_pause while preserving utterance 1 verbatim");
        dictate_poll_snapshot_free(&fin);
        dictate_engine_destroy(eng);
    }
    {
        class SlidingTrimNoReconcileMock final : public dictate::Transcriber {
            bool saw_long_ = false;
          public:
            const char *encoder_device() const override { return "SlidingTrimMock"; }
          protected:
            std::string transcribe(const float *, size_t, dictate::Language) override { return ""; }
            std::vector<dictate::Word> transcribe_words(const float *, size_t n, dictate::Language) override {
                if (n > 120000)
                    saw_long_ = true;
                if (!saw_long_) {
                    return {
                        {"alpha", 1600, 16000, 0.95f, 0.9f},
                        {"beta", 16000, 32000, 0.95f, 0.9f},
                        {"gamma", 32000, 48000, 0.95f, 0.9f},
                        {"delta", 48000, 64000, 0.95f, 0.9f},
                        {"epsilon", 64000, 80000, 0.95f, 0.9f},
                        {"zeta", 80000, 96000, 0.95f, 0.9f},
                    };
                }
                return {
                    {"CORRUPTED", 1600, 16000, 0.99f, 0.9f},
                    {"TAIL", 16000, 32000, 0.99f, 0.9f},
                };
            }
        };
        auto tr = std::make_unique<SlidingTrimNoReconcileMock>();
        dictate_engine_c *eng = dictate_engine_create();
        dictate_loaded_model_c *model = dictate::detail::create_test_loaded_model(std::move(tr));
        char err[256]{};
        dictate_model_destroy(exchange_raw(eng, model, err, sizeof(err)));
        check(dictate_engine_start_stream(eng, "en", true, err, sizeof(err)) == 0,
              "start stream for sliding-trim non-reconcile guard");
        std::vector<float> voiced(1600);
        for (size_t i = 0; i < voiced.size(); ++i)
            voiced[i] = (i & 1u) ? 0.2f : -0.2f;
        // > 8.4 s continuous voiced speech triggers a mid-utterance sliding trim with non-empty committed words.
        for (size_t t = 0; t < 96; ++t) {
            dictate_engine_push_audio(eng, voiced.data(), voiced.size(), 0.2f);
            dictate_poll_snapshot_c snap{};
            dictate_engine_poll_stream(eng, 0u, nullptr, &snap);
            dictate_poll_snapshot_free(&snap);
        }
        dictate_poll_snapshot_c fin{};
        dictate_engine_stop_stream(eng, &fin);
        check(fin.committed_text &&
                  std::string(fin.committed_text).find("alpha beta gamma delta epsilon zeta") == 0 &&
                  fin.stop_reconciled_words == 0u,
              "stop_stream disables reconciliation after mid-utterance sliding trim so earlier words are preserved");
        dictate_poll_snapshot_free(&fin);
        dictate_engine_destroy(eng);
    }
    // P1-6a: Stop-time reconciliation with multi-word Word.text (e.g. hotword replacement "New York")
    // MUST keep committed_confidence_count equal to whitespace-split token count of committed_text.
    {
        class MultiWordReconcileMock final : public dictate::Transcriber {
            int calls_ = 0;
          public:
            const char *encoder_device() const override { return "MultiWordReconcileMock"; }
          protected:
            std::string transcribe(const float *, size_t, dictate::Language) override { return ""; }
            std::vector<dictate::Word> transcribe_words(const float *, size_t n, dictate::Language) override {
                ++calls_;
                if (n < 16000 && calls_ < 4) {
                    return {
                        {"visit", 0, 3200, 0.96f, 0.9f},
                        {"new", 3200, 6400, 0.92f, 0.8f},
                        {"york", 6400, 9600, 0.91f, 0.8f},
                    };
                }
                return {
                    {"visit", 0, 3200, 0.98f, 0.95f},
                    {"New York", 3200, 9600, 0.88f, 0.85f},
                    {"today.", 9600, 12800, 0.97f, 0.92f},
                };
            }
        };
        auto tr = std::make_unique<MultiWordReconcileMock>();
        dictate_engine_c *eng = dictate_engine_create();
        dictate_loaded_model_c *model = dictate::detail::create_test_loaded_model(std::move(tr));
        char err[256]{};
        dictate_model_destroy(exchange_raw(eng, model, err, sizeof(err)));
        check(dictate_engine_start_stream(eng, "en", true, err, sizeof(err)) == 0,
              "start stream for multi-word reconcile confidence parity");
        std::vector<float> voiced(1600);
        for (size_t i = 0; i < voiced.size(); ++i)
            voiced[i] = (i & 1u) ? 0.2f : -0.2f;
        for (size_t t = 0; t < 12; ++t) {
            dictate_engine_push_audio(eng, voiced.data(), voiced.size(), 0.2f);
            dictate_poll_snapshot_c snap{};
            dictate_engine_poll_stream(eng, 0u, nullptr, &snap);
            dictate_poll_snapshot_free(&snap);
        }
        dictate_poll_snapshot_c fin{};
        dictate_engine_stop_stream(eng, &fin);
        const std::string text = fin.committed_text ? fin.committed_text : "";
        size_t ws_tokens = 0;
        bool in_tok = false;
        for (char c : text) {
            const bool ws = (c == ' ' || c == '\t' || c == '\n' || c == '\r');
            if (!ws && !in_tok) {
                ++ws_tokens;
                in_tok = true;
            } else if (ws) {
                in_tok = false;
            }
        }
        check(text == "visit New York today." && fin.committed_confidence_count == ws_tokens &&
                  fin.committed_confidence_count == 4u &&
                  fin.committed_confidences &&
                  std::fabs(fin.committed_confidences[1] - 0.88f) < 1e-5f &&
                  std::fabs(fin.committed_confidences[2] - 0.88f) < 1e-5f,
              "stop_stream reconciliation expands multi-word Word.text confidences per whitespace token");
        dictate_poll_snapshot_free(&fin);
        dictate_engine_destroy(eng);
    }
    // P1-6b: Mid-speech code-switch prefix-drop cut activates cut_echo_guard and clears agreement().committed;
    // stop_stream MUST disable reconciliation across that cut so seam echo words are not duplicated.
    {
        class CutEchoNoReconcileMock final : public dictate::Transcriber {
            bool saw_after_cut_ = false;
          public:
            const char *encoder_device() const override { return "CutEchoMock"; }
          protected:
            std::string transcribe(const float *, size_t, dictate::Language) override { return ""; }
            std::vector<dictate::Word> transcribe_words(const float *, size_t n, dictate::Language) override {
                if (!saw_after_cut_ && n <= 48000) {
                    return {
                        {"hello", 1600, 12000, 0.96f, 0.9f},
                        {"world", 12000, 22400, 0.96f, 0.9f},
                    };
                }
                if (!saw_after_cut_ && n > 48000) {
                    // Two consecutive ticks starting well after frontier=22400 trigger code-switch prefix-drop cut
                    // (clearing agreement_.committed and arming cut_echo_count_ > 0).
                    return {
                        {"next", 30000, 38000, 0.96f, 0.9f},
                        {"phrase", 38000, 46000, 0.96f, 0.9f},
                    };
                }
                saw_after_cut_ = true;
                return {
                    {"world", 1000, 6000, 0.98f, 0.9f},
                    {"next", 6000, 12000, 0.98f, 0.9f},
                    {"phrase", 12000, 18000, 0.98f, 0.9f},
                };
            }
        };
        auto tr = std::make_unique<CutEchoNoReconcileMock>();
        dictate_engine_c *eng = dictate_engine_create();
        dictate_loaded_model_c *model = dictate::detail::create_test_loaded_model(std::move(tr));
        char err[256]{};
        dictate_model_destroy(exchange_raw(eng, model, err, sizeof(err)));
        check(dictate_engine_start_stream(eng, "en", true, err, sizeof(err)) == 0,
              "start stream for cut-echo non-reconcile guard");
        std::vector<float> voiced(1600);
        for (size_t i = 0; i < voiced.size(); ++i)
            voiced[i] = (i & 1u) ? 0.2f : -0.2f;
        for (size_t t = 0; t < 38; ++t) {
            dictate_engine_push_audio(eng, voiced.data(), voiced.size(), 0.2f);
            dictate_poll_snapshot_c snap{};
            dictate_engine_poll_stream(eng, 0u, nullptr, &snap);
            dictate_poll_snapshot_free(&snap);
        }
        dictate_poll_snapshot_c fin{};
        dictate_engine_stop_stream(eng, &fin);
        const std::string text = fin.committed_text ? fin.committed_text : "";
        check(fin.stop_reconciled_words == 0u && text.find("world world") == std::string::npos,
              "stop_stream disables reconciliation when cut_echo_guard is active (zero seam echo duplication)");
        dictate_poll_snapshot_free(&fin);
        dictate_engine_destroy(eng);
    }
    {
        class DraftTelemetryMockTranscriber final : public dictate::Transcriber {
            uint64_t call_idx_ = 0;
          public:
            const char *encoder_device() const override { return "DraftMock"; }
          protected:
            std::string transcribe(const float *, size_t, dictate::Language) override { return ""; }
            std::vector<dictate::Word> transcribe_words(const float *, size_t n, dictate::Language) override {
                ++call_idx_;
                timing_.draft_offered = call_idx_ * 4u;
                timing_.draft_accepted = call_idx_ * 3u;
                timing_.valid_frames = 40u;
                timing_.bucket_frames = 112u;
                timing_.generated_tokens = call_idx_ * 5u;
                timing_.decoder_steps = call_idx_ * 2u;
                timing_.exact_window_hits = (call_idx_ > 1u) ? 1u : 0u;
                timing_.cross_kv_reuses = (call_idx_ > 1u) ? 1u : 0u;
                timing_.encoder_ms = 12.5;
                timing_.decoder_ms = 7.25;
                timing_.l0_prompt_reuses = 1u;
                return {{"ok", 0, n, 0.99f, 0.9f}};
            }
        };
        auto tr = std::make_unique<DraftTelemetryMockTranscriber>();
        dictate_engine_c *eng = dictate_engine_create();
        dictate_loaded_model_c *model = dictate::detail::create_test_loaded_model(std::move(tr));
        char err[256]{};
        dictate_model_destroy(exchange_raw(eng, model, err, sizeof(err)));
        check(dictate_engine_start_stream(eng, "en", true, err, sizeof(err)) == 0, "start stream for draft telemetry");
        std::vector<float> speech(6400);
        for (size_t i = 0; i < speech.size(); ++i)
            speech[i] = (i & 1u) ? 0.25f : -0.25f;
        dictate_engine_push_audio(eng, speech.data(), speech.size(), 0.25f);
        dictate_poll_snapshot_c s1{};
        dictate_engine_poll_stream(eng, 0u, nullptr, &s1);
        check(s1.last_draft_offered == 4u && s1.last_draft_accepted == 3u && s1.stream_draft_offered == 4u &&
                  s1.stream_draft_accepted == 3u && s1.last_valid_frames == 40u && s1.last_bucket_frames == 112u &&
                  s1.last_generated_tokens == 5u && s1.last_decoder_steps == 2u &&
                  s1.stream_l0_prompt_reuses == 1u,
              "poll_stream propagates per-pass and cumulative draft, frame, token, step, and cache telemetry");
        dictate_poll_snapshot_free(&s1);

        (void)dictate_engine_reset_segment(eng);
        dictate_engine_apply_pending_segment_reset(eng);
        dictate_poll_snapshot_c s_rst{};
        dictate_engine_poll_stream(eng, 0u, nullptr, &s_rst);
        check(s_rst.last_draft_offered == 0u && s_rst.last_draft_accepted == 0u &&
                  s_rst.stream_draft_offered == 0u && s_rst.stream_draft_accepted == 0u &&
                  s_rst.stream_generated_tokens == 0u && s_rst.stream_decoder_steps == 0u &&
                  s_rst.stream_valid_frames == 0u && s_rst.stream_l0_prompt_reuses == 0u &&
                  s_rst.last_encoder_ms == 0.0 && s_rst.last_decoder_ms == 0.0,
              "segment reset zeroes last and stream draft/token/cache/timing telemetry counters");
        dictate_poll_snapshot_free(&s_rst);

        dictate_engine_push_audio(eng, speech.data(), speech.size(), 0.25f);
        dictate_poll_snapshot_c s_fin{};
        dictate_engine_stop_stream(eng, &s_fin);
        check(s_fin.last_draft_offered == 8u && s_fin.last_draft_accepted == 6u &&
                  s_fin.stream_draft_offered == 8u && s_fin.stream_draft_accepted == 6u &&
                  s_fin.stream_generated_tokens == 10u && s_fin.stream_decoder_steps == 4u &&
                  s_fin.last_exact_window_hits == 1u && s_fin.stream_exact_window_hits == 1u &&
                  s_fin.stream_cross_kv_reuses == 1u && s_fin.stream_l0_prompt_reuses == 1u,
              "post-reset stop_stream accumulates fresh segment draft, token, exact-window, and KV reuse telemetry");
        dictate_poll_snapshot_free(&s_fin);
        dictate_engine_destroy(eng);
    }
    {
        char pre_err[256]{};
        double pre_ms = -1.0;
        check(dictate_prewarm_e5(nullptr, DICTATE_PRECISION_Q4, &pre_ms, pre_err, sizeof(pre_err)) ==
                  DICTATE_PREWARM_ERR_INVALID &&
                  pre_ms == 0.0 && std::strlen(pre_err) > 0,
              "dictate_prewarm_e5 rejects null/empty directory with DICTATE_PREWARM_ERR_INVALID");
        const fs::path bad_dir = fs::temp_directory_path() / "dictate_ffi_prewarm_missing_test";
        std::error_code pre_ec;
        fs::remove_all(bad_dir, pre_ec);
        fs::create_directories(bad_dir / "encoder_s0_t112.mlpackage", pre_ec);
        pre_err[0] = '\0';
        check(dictate_prewarm_e5(bad_dir.c_str(), DICTATE_PRECISION_Q4, &pre_ms, pre_err, sizeof(pre_err)) ==
                  DICTATE_PREWARM_ERR_MISSING &&
                  std::strstr(pre_err, "uncompiled .mlpackage") != nullptr,
              "dictate_prewarm_e5 reports uncompiled .mlpackage cleanly with DICTATE_PREWARM_ERR_MISSING");
        pre_ms = -1.0;
        pre_err[0] = '\0';
        check(dictate_prewarm_stage_e5(nullptr, 3u, &pre_ms, pre_err, sizeof(pre_err)) ==
                  DICTATE_PREWARM_ERR_INVALID &&
                  pre_ms == 0.0 && std::strlen(pre_err) > 0,
              "dictate_prewarm_stage_e5 rejects null/empty stage path with DICTATE_PREWARM_ERR_INVALID");
        pre_err[0] = '\0';
        check(dictate_prewarm_stage_e5((bad_dir / "encoder_s0_t112.mlpackage").c_str(), 3u, &pre_ms, pre_err,
                                       sizeof(pre_err)) == DICTATE_PREWARM_ERR_MISSING &&
                  std::strstr(pre_err, "uncompiled .mlpackage") != nullptr,
              "dictate_prewarm_stage_e5 rejects uncompiled .mlpackage with DICTATE_PREWARM_ERR_MISSING");
        pre_err[0] = '\0';
        check(dictate_prewarm_stage_e5((bad_dir / "encoder_s0_t112.mlmodelc").c_str(), 3u, &pre_ms, pre_err,
                                       sizeof(pre_err)) == DICTATE_PREWARM_ERR_MISSING,
              "dictate_prewarm_stage_e5 reports missing stage directory with DICTATE_PREWARM_ERR_MISSING");
        fs::remove_all(bad_dir, pre_ec);
    }
    // 0-ULP bit-for-bit parity proof for dictate_hpf_process_block & dictate_hpf_process_pcm16le_block
    // across 20 ms fade-in (0..319), steady-state (320..2047), multi-block continuation, NaN/+-Inf/-0.0f, and int16 extremes.
    {
        constexpr size_t kN = 2048;
        std::vector<float> f_in(kN);
        std::vector<uint8_t> pcm_in(2 * kN);
        for (size_t i = 0; i < kN; ++i) {
            float v = 0.65f * std::sin(0.173f * float(i)) + 0.45f * std::cos(0.011f * float(i)) + 0.22f;
            if (i == 17 || i == 611)
                v = std::numeric_limits<float>::quiet_NaN();
            else if (i == 83 || i == 905)
                v = std::numeric_limits<float>::infinity();
            else if (i == 149 || i == 1337)
                v = -std::numeric_limits<float>::infinity();
            else if (i == 320 || i == 1024)
                v = -0.0f;
            else if (i == 500)
                v = 4.5f;
            else if (i == 501)
                v = -4.5f;
            f_in[i] = v;

            int16_t s = static_cast<int16_t>(std::clamp(
                std::lround(30000.0 * std::sin(0.137 * double(i)) + 8000.0 * std::cos(0.009 * double(i))),
                -32768L, 32767L));
            if (i == 0 || i == 400)
                s = -32768;
            else if (i == 1 || i == 401)
                s = 32767;
            const auto u = static_cast<uint16_t>(s);
            pcm_in[2 * i] = static_cast<uint8_t>(u & 0xFFu);
            pcm_in[2 * i + 1] = static_cast<uint8_t>((u >> 8u) & 0xFFu);
        }

        const std::array<size_t, 5> cuts = {{0, 127, 320, 833, kN}};
        std::vector<float> got_f = f_in;
        std::vector<float> ref_f = f_in;
        dictate_hpf_c ffi_hpf_f{};
        dictate_hpf_reset(&ffi_hpf_f);
        dictate::HighPassFilter cpp_hpf_f;
        bool float_exact = true;
        for (size_t b = 0; b + 1 < cuts.size(); ++b) {
            const size_t off = cuts[b];
            const size_t len = cuts[b + 1] - off;
            const float got_rms = dictate_hpf_process_block(&ffi_hpf_f, got_f.data() + off, len);
            double sum_sq = 0.0;
            for (size_t i = 0; i < len; ++i) {
                const float raw = ref_f[off + i];
                const double x = dictate::detail::is_finite_f32(raw) ? double(raw) : 0.0;
                const float y = cpp_hpf_f.process(x);
                ref_f[off + i] = y;
                sum_sq += double(y) * double(y);
            }
            const float ref_rms = float(std::sqrt(sum_sq / double(len)));
            const double rz1 = cpp_hpf_f.z1(), rz2 = cpp_hpf_f.z2();
            if (std::memcmp(&got_rms, &ref_rms, sizeof(float)) != 0 ||
                std::memcmp(got_f.data() + off, ref_f.data() + off, len * sizeof(float)) != 0 ||
                std::memcmp(&ffi_hpf_f.z1, &rz1, sizeof(double)) != 0 ||
                std::memcmp(&ffi_hpf_f.z2, &rz2, sizeof(double)) != 0 ||
                ffi_hpf_f.seen != cpp_hpf_f.seen()) {
                float_exact = false;
            }
        }
        check(float_exact, "dictate_hpf_process_block matches HighPassFilter::process 0-ULP bit-for-bit across fade & steady state");

        std::vector<float> got_p(kN, -9.f);
        std::vector<float> ref_p(kN, -7.f);
        dictate_hpf_c ffi_hpf_p{};
        dictate_hpf_reset(&ffi_hpf_p);
        dictate::HighPassFilter cpp_hpf_p;
        bool pcm_exact = true;
        for (size_t b = 0; b + 1 < cuts.size(); ++b) {
            const size_t off = cuts[b];
            const size_t len = cuts[b + 1] - off;
            const float got_rms =
                dictate_hpf_process_pcm16le_block(&ffi_hpf_p, pcm_in.data() + 2 * off, got_p.data() + off, len);
            double sum_sq = 0.0;
            for (size_t i = 0; i < len; ++i) {
                const uint16_t u =
                    uint16_t(pcm_in[2 * (off + i)]) | uint16_t(uint16_t(pcm_in[2 * (off + i) + 1]) << 8u);
                const auto s = static_cast<int16_t>(u);
                const float y = cpp_hpf_p.process(double(s) * (1.0 / 32768.0));
                ref_p[off + i] = y;
                sum_sq += double(y) * double(y);
            }
            const float ref_rms = float(std::sqrt(sum_sq / double(len)));
            const double rz1 = cpp_hpf_p.z1(), rz2 = cpp_hpf_p.z2();
            if (std::memcmp(&got_rms, &ref_rms, sizeof(float)) != 0 ||
                std::memcmp(got_p.data() + off, ref_p.data() + off, len * sizeof(float)) != 0 ||
                std::memcmp(&ffi_hpf_p.z1, &rz1, sizeof(double)) != 0 ||
                std::memcmp(&ffi_hpf_p.z2, &rz2, sizeof(double)) != 0 ||
                ffi_hpf_p.seen != cpp_hpf_p.seen()) {
                pcm_exact = false;
            }
        }
        check(pcm_exact, "dictate_hpf_process_pcm16le_block matches HighPassFilter::process 0-ULP bit-for-bit across fade & steady state");
    }

    // dictate_engine_inspect_plan BusyOpGuard interlock against dictate_engine_trim_scratch (TrimGuard):
    // 1. While trim_scratch holds TrimGuard (kBusyTrimming), inspect_plan MUST reject with error 32 cleanly.
    // 2. While another reader holds BusyOpGuard (transcribe_wav), inspect_plan acquires shared BusyOpGuard (rc == 31 on bad bucket).
    {
        class InspectBusyProbeTranscriber final : public dictate::Transcriber {
          public:
            dictate_engine_c *engine = nullptr;
            int inspect_rc_during_trim = -1;
            std::string inspect_err_during_trim;
            int inspect_rc_during_op = -1;
            bool trim_during_inspect_op = true;

            const char *encoder_device() const override { return "mock"; }
            void trim_idle_scratch() override {
                if (!engine)
                    return;
                dictate_plan_stats_c st{};
                char ebuf[256]{};
                inspect_rc_during_trim = dictate_engine_inspect_plan(engine, nullptr, &st, ebuf, sizeof(ebuf));
                inspect_err_during_trim = ebuf;
            }

          protected:
            std::string transcribe(const float *, size_t, dictate::Language) override { return "ok"; }
            std::vector<dictate::Word> transcribe_words(const float *, size_t n, dictate::Language) override {
                if (engine) {
                    dictate_plan_stats_c st{};
                    char ebuf[256]{};
                    inspect_rc_during_op = dictate_engine_inspect_plan(engine, "bad_bucket", &st, ebuf, sizeof(ebuf));
                    trim_during_inspect_op = dictate_engine_trim_scratch(engine);
                }
                return {{"ok", 0, n, 0.99f, 0.9f}};
            }
        public:
        int reset_calls = 0;
        void reset_inference_cache() override { ++reset_calls; }
        };

        auto probe_up = std::make_unique<InspectBusyProbeTranscriber>();
        InspectBusyProbeTranscriber *probe = probe_up.get();
        dictate_engine_c *eng = dictate_engine_create();
        probe->engine = eng;
        char err[256]{};
        dictate_loaded_model_c *m = dictate::detail::create_test_loaded_model(std::move(probe_up));
        dictate_model_destroy(exchange_raw(eng, m, err, sizeof(err)));

        check(dictate_engine_reset_inference_cache(nullptr) == DICTATE_INVALID, "null reset returns INVALID");
        check(dictate_engine_reset_inference_cache(eng) == DICTATE_OK, "reset returns OK");
        check(probe->reset_calls == 1,
              "dictate_engine_reset_inference_cache forwards to transcriber and ignores null handle");

        check(dictate_engine_trim_scratch(eng), "trim_scratch runs InspectBusyProbeTranscriber::trim_idle_scratch");
        check(probe->inspect_rc_during_trim == 32 &&
                  probe->inspect_err_during_trim.find("busy trimming") != std::string::npos,
              "dictate_engine_inspect_plan rejects concurrent TrimGuard with rc == 32 instead of racing engine->model");

        const fs::path wav_path = fs::temp_directory_path() / "dictate_ffi_inspect_busy_test.wav";
        std::vector<float> speech(6400);
        for (size_t i = 0; i < speech.size(); ++i)
            speech[i] = (i & 1u) ? 0.25f : -0.25f;
        write_test_wav_pcm16(wav_path, speech);
        dictate_batch_result_c bres{};
        check(dictate_engine_transcribe_wav(eng, wav_path.c_str(), nullptr, true, &bres, err, sizeof(err)) == 0,
              "transcribe_wav runs shared BusyOpGuard inspect_plan probe");
        dictate_batch_result_free(&bres);
        std::error_code rm_ec;
        fs::remove(wav_path, rm_ec);
        check(probe->inspect_rc_during_op == 31 && !probe->trim_during_inspect_op,
              "dictate_engine_inspect_plan acquires shared BusyOpGuard alongside active op while blocking trim_scratch");
        dictate_engine_destroy(eng);
    }

    test_ffi_stream_dropped_samples_propagation();
    test_ffi_concurrent_push_boundary_fence_stress();
    test_p02_stream_binding_close_credited_poll_try_reset_and_exchange_v2();
    {
        dictate_hpf_c hpf{};
        dictate_hpf_reset(&hpf);
        std::vector<float> dc(1600, 0.5f);
        const float rms = dictate_hpf_process_block(&hpf, dc.data(), dc.size());
        check(std::isfinite(rms) && std::fabs(dc.back()) < 0.05f,
              "ffi_primitives dictate_hpf_process_block attenuates steady DC below 0.05");
    }

    {
        dictate_load_progress_c prog{};
        check(dictate_engine_load_progress(nullptr, &prog) == DICTATE_INVALID,
              "load_progress rejects null engine");
        dictate_engine_c *eng = dictate_engine_create();
        check(dictate_engine_load_progress(eng, nullptr) == DICTATE_INVALID,
              "load_progress rejects null output");
        check(dictate_engine_load_progress(eng, &prog) == DICTATE_OK &&
                  prog.phase == DICTATE_LOAD_IDLE && prog.completed_stages == 0u && prog.total_stages == 0u,
              "fresh engine reports IDLE zero-stage load_progress");
        // Verify packed atomic monotonicity: stale parallel stage callbacks never regress phase or completed count,
        // and reads never observe torn tuples.
        dictate::detail::test_emit_load_progress(eng, 1u, 3u, 1u, DICTATE_LOAD_COMPILING_STAGE);
        dictate::detail::test_emit_load_progress(eng, 2u, 3u, 2u, DICTATE_LOAD_COMPILING_STAGE);
        dictate::detail::test_emit_load_progress(eng, 1u, 3u, 1u, DICTATE_LOAD_COMPILING_STAGE); // stale
        dictate::detail::test_emit_load_progress(eng, 0u, 3u, 0u, DICTATE_LOAD_CHECKING_CACHE);  // stale phase
        check(dictate_engine_load_progress(eng, &prog) == DICTATE_OK &&
                  prog.phase == DICTATE_LOAD_COMPILING_STAGE && prog.completed_stages == 2u &&
                  prog.warm_stages == 2u && prog.total_stages == 3u,
              "load_progress packed CAS rejects stale out-of-order phase/stage regressions");
        // Concurrent readers never see torn (completed > total or warm > total) snapshots.
        std::atomic<bool> stop_readers{false};
        std::atomic<bool> saw_torn{false};
        std::thread reader([&] {
            dictate_load_progress_c snap{};
            while (!stop_readers.load(std::memory_order_acquire)) {
                if (dictate_engine_load_progress(eng, &snap) == DICTATE_OK) {
                    if (snap.total_stages > 0u &&
                        (snap.completed_stages > snap.total_stages || snap.warm_stages > snap.total_stages)) {
                        saw_torn.store(true, std::memory_order_release);
                    }
                }
            }
        });
        for (uint32_t i = 0; i < 200u; ++i) {
            const uint32_t stage = (i % 4u);
            dictate::detail::test_emit_load_progress(eng, stage, 3u, stage, DICTATE_LOAD_COMPILING_STAGE);
        }
        stop_readers.store(true, std::memory_order_release);
        reader.join();
        check(!saw_torn.load(std::memory_order_acquire), "load_progress readers never observe torn snapshots");
        // dictate_inspect_plan rejects empty dir / bad precision / bad bucket loudly without an engine handle.
        dictate_plan_stats_c pstats{};
        char perr[256]{};
        check(dictate_inspect_plan("", DICTATE_PRECISION_Q4, "encoder_t112", &pstats, perr, sizeof(perr)) == 30,
              "dictate_inspect_plan rejects empty model_dir with rc == 30");
        check(dictate_inspect_plan("/tmp/dummy", static_cast<dictate_precision_c>(1), "encoder_t112", &pstats, perr,
                                   sizeof(perr)) == 31,
              "dictate_inspect_plan rejects invalid precision with rc == 31");
        check(dictate_inspect_plan("/tmp/dummy", DICTATE_PRECISION_Q4, "bad_bucket", &pstats, perr,
                                   sizeof(perr)) == 31,
              "dictate_inspect_plan rejects unknown bucket with rc == 31");
        dictate_engine_destroy(eng);
    }
    if (failures == 0)
        std::puts("ffi_test: all checks passed");
    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
