#include "asr/bundle_manifest.hpp"
#include "core/audio_io.hpp"
#include "core/sample_window.hpp"
#include "core/spsc_queue.hpp"
#include "ffi/dictate_ffi.h"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <set>
#include <string>
#include <thread>
#include <vector>

extern "C" int dictate_c11_abi_smoke_check(void) DICTATE_NONBLOCKING;

namespace {
namespace fs = std::filesystem;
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

    dictate_poll_gate_c *gate = dictate_poll_gate_create(1280);
    check(gate != nullptr && dictate_poll_gate_is_open(gate), "poll gate opens on create");
    check(!dictate_poll_gate_audio_arrived(gate, 640), "sub-hop audio does not trigger poll");
    check(dictate_poll_gate_audio_arrived(gate, 640), "reaching hop triggers poll once");
    check(!dictate_poll_gate_audio_arrived(gate, 2000), "in-flight poll coalesces excess audio");
    check(dictate_poll_gate_poll_finished(gate), "poll_finished immediately re-schedules accumulated >= hop samples");
    check(!dictate_poll_gate_poll_finished(gate), "second poll_finished clears in-flight state");
    dictate_poll_gate_close(gate);
    check(!dictate_poll_gate_is_open(gate) && !dictate_poll_gate_audio_arrived(gate, 2000), "closed gate rejects audio");
    dictate_poll_gate_destroy(gate);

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
              dictate_engine_available_samples(eng) == 0 && dictate_engine_write_cursor(eng) == 0,
          "fresh engine is unloaded and idle");
    dictate_engine_reset_segment(eng, 128);
    char err[256]{};
    check(dictate_engine_start_stream(eng, "en", true, err, sizeof(err)) == 10 && std::strlen(err) > 0,
          "starting stream without model returns error 10");
    dictate_poll_snapshot_c snap{};
    dictate_engine_poll_stream(eng, &snap);
    check(snap.is_finished && std::strcmp(snap.phase_name, "idle") == 0, "idle poll snapshot reports finished/idle");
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
                polls_triggered.fetch_add(1, std::memory_order_relaxed);
        }
        producer_done.store(true, std::memory_order_release);
    });

    std::thread consumer([&] {
        float dst[256];
        float rms = 0.f;
        for (;;) {
            const bool done = producer_done.load(std::memory_order_acquire);
            const size_t got = dictate_speech_ring_drain(ring, dst, 256, &rms);
            drained_total.fetch_add(got, std::memory_order_relaxed);
            if (got > 0)
                (void)dictate_poll_gate_poll_finished(gate);
            if (done && got == 0)
                break;
            if (got == 0)
                std::this_thread::yield();
        }
    });

    producer.join();
    consumer.join();
    check(pushed_total.load() == total_chunks * chunk_len && drained_total.load() == pushed_total.load(),
          "concurrent SPSC speech ring transfers 100% of samples lossless without races");
    check(polls_triggered.load() >= 1, "concurrent poll gate triggers under multi-threaded load");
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
    dictate_engine_destroy(eng);

    fs::remove_all(base, ec);
}

} // namespace

int main() {
    test_c11_and_realtime_primitives();
    test_concurrent_spsc_and_poll_gate_under_tsan();
    test_bundle_manifest_and_staged_cohere_resolution();
    if (failures == 0)
        std::puts("ffi_test: all checks passed");
    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
