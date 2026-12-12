#include "ffi/dictate_ffi.h"

#include "asr/bundle_manifest.hpp"
#include "asr/cohere/cohere_coreml.hpp"
#include "asr/transcriber.hpp"
#include "core/audio_io.hpp"
#include "core/diag_trace.hpp"
#include "core/sample_window.hpp"
#include "core/spsc_queue.hpp"
#include "core/stream.hpp"
#include "core/types.hpp"
#include "core/voice_commands.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <limits>
#include <malloc/malloc.h>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace dictate;
namespace fs = std::filesystem;

void write_str(char *dst, size_t cap, std::string_view src) noexcept {
    if (!dst || cap == 0)
        return;
    const size_t n = std::min(cap - 1, src.size());
    if (n > 0)
        std::memcpy(dst, src.data(), n);
    dst[n] = '\0';
}

char *dup_cstr(std::string_view s) {
    char *p = static_cast<char *>(std::malloc(s.size() + 1));
    if (!p)
        throw std::bad_alloc();
    if (!s.empty())
        std::memcpy(p, s.data(), s.size());
    p[s.size()] = '\0';
    return p;
}

float *dup_floats(const std::vector<float> &v) {
    if (v.empty())
        return nullptr;
    float *p = static_cast<float *>(std::malloc(v.size() * sizeof(float)));
    if (!p)
        throw std::bad_alloc();
    std::memcpy(p, v.data(), v.size() * sizeof(float));
    return p;
}

Precision to_precision(dictate_precision_c p) noexcept {
    return p == DICTATE_PRECISION_Q4 ? Precision::q4 : Precision::q8;
}

const char *precision_str(Precision p) noexcept {
    return p == Precision::q4 ? "q4" : "q8";
}

void populate_parsed_manifest(dictate_bundle_manifest_c &out, const BundleManifest &parsed) {
    uint64_t total = 0;
    for (const auto &entry : parsed.files) {
        if (entry.bytes > std::numeric_limits<uint64_t>::max() - total)
            throw std::runtime_error("bundle_manifest.json: total bundle byte size overflows uint64");
        total += entry.bytes;
    }

    int *buckets = nullptr;
    if (!parsed.buckets.empty()) {
        buckets = static_cast<int *>(std::malloc(parsed.buckets.size() * sizeof(int)));
        if (!buckets)
            throw std::bad_alloc();
        std::memcpy(buckets, parsed.buckets.data(), parsed.buckets.size() * sizeof(int));
    }

    dictate_manifest_file_c *files = nullptr;
    size_t built_files = 0;
    try {
        if (!parsed.files.empty()) {
            files = static_cast<dictate_manifest_file_c *>(
                std::calloc(parsed.files.size(), sizeof(dictate_manifest_file_c)));
            if (!files)
                throw std::bad_alloc();
            for (; built_files < parsed.files.size(); ++built_files) {
                const auto &src = parsed.files[built_files];
                files[built_files].rel_path = dup_cstr(src.rel_path);
                files[built_files].bytes = src.bytes;
                write_str(files[built_files].sha256, sizeof(files[built_files].sha256), src.sha256);
            }
        }
    } catch (...) {
        std::free(buckets);
        if (files) {
            for (size_t i = 0; i < built_files; ++i)
                std::free(files[i].rel_path);
            std::free(files);
        }
        throw;
    }

    out.has_parsed_manifest = true;
    out.schema_version = parsed.schema_version;
    write_str(out.model_family, sizeof(out.model_family), model_family_name(parsed.family));
    write_str(out.model_type, sizeof(out.model_type), parsed.model_type);
    out.precision = (parsed.precision == Precision::q4) ? DICTATE_PRECISION_Q4 : DICTATE_PRECISION_Q8;
    write_str(out.precision_name, sizeof(out.precision_name), precision_str(parsed.precision));
    write_str(out.encoder_layout, sizeof(out.encoder_layout), parsed.encoder_layout);
    out.stages = parsed.stages;
    out.buckets = buckets;
    out.bucket_count = parsed.buckets.size();
    write_str(out.head_file, sizeof(out.head_file), parsed.head_file);
    write_str(out.vocab_file, sizeof(out.vocab_file), parsed.vocab_file);
    out.files = files;
    out.file_count = parsed.files.size();
    out.total_bytes = total;
}

const char *phase_cstr(LiveStream::Phase phase) noexcept {
    switch (phase) {
    case LiveStream::Phase::listening:
        return "listening";
    case LiveStream::Phase::speech:
        return "speech";
    case LiveStream::Phase::paused:
        return "paused";
    case LiveStream::Phase::settled:
        return "settled";
    case LiveStream::Phase::idle:
        return "idle";
    }
    return "idle";
}

bool dir_contains_uncompiled_mlpackage(const std::string &directory, Precision precision) {
    std::error_code ec;
    const fs::path root(directory);
    const fs::path sub = root / (std::string("coreml_") + precision_str(precision));
    for (const fs::path &cand : {sub, root}) {
        if (!fs::is_directory(cand, ec))
            continue;
        if (fs::is_directory(cand / "encoder.mlpackage", ec) ||
            fs::is_directory(cand / "encoder_t112.mlpackage", ec) ||
            fs::is_directory(cand / "encoder_s0_t112.mlpackage", ec))
            return true;
    }
    return false;
}

void release_malloc_pages() noexcept { malloc_zone_pressure_relief(nullptr, 0); }

constexpr DiagKind to_diag_kind(dictate_diag_kind_c kind) noexcept DICTATE_NONBLOCKING {
    switch (kind) {
    case DICTATE_DIAG_NONE:
        return DiagKind::none;
    case DICTATE_DIAG_MIC_START:
        return DiagKind::mic_start;
    case DICTATE_DIAG_MIC_STOP:
        return DiagKind::mic_stop;
    case DICTATE_DIAG_MIC_DROP:
        return DiagKind::mic_drop;
    case DICTATE_DIAG_ROUTE_CHANGE:
        return DiagKind::route_change;
    case DICTATE_DIAG_ASR_EVAL:
        return DiagKind::asr_eval;
    case DICTATE_DIAG_WORD_COMMIT:
        return DiagKind::word_commit;
    case DICTATE_DIAG_FINAL_FLUSH:
        return DiagKind::final_flush;
    case DICTATE_DIAG_ENGINE_LOAD:
        return DiagKind::engine_load;
    case DICTATE_DIAG_WARNING:
        return DiagKind::warning;
    case DICTATE_DIAG_ERROR:
        return DiagKind::error;
    }
    return DiagKind::none;
}

constexpr dictate_voice_cmd_kind_c to_c_voice_cmd_kind(VoiceCommandKind kind) noexcept {
    switch (kind) {
    case VoiceCommandKind::none:
        return DICTATE_VOICE_CMD_NONE;
    case VoiceCommandKind::new_line:
        return DICTATE_VOICE_CMD_NEW_LINE;
    case VoiceCommandKind::new_paragraph:
        return DICTATE_VOICE_CMD_NEW_PARAGRAPH;
    case VoiceCommandKind::scratch_that:
        return DICTATE_VOICE_CMD_SCRATCH_THAT;
    case VoiceCommandKind::undo_sentence:
        return DICTATE_VOICE_CMD_UNDO_SENTENCE;
    }
    return DICTATE_VOICE_CMD_NONE;
}

} // namespace

struct dictate_diag_trace_c {
    DiagTraceRing<256> ring;
};
static_assert(alignof(dictate_diag_trace_c) >= 128,
              "dictate_diag_trace_c must preserve 128 B cache-line alignment");

struct dictate_voice_cmd_c {
    VoiceCommandProcessor processor;
};

struct alignas(128) PollGateCoreLine {
    std::atomic<uint64_t> state{0};
    uint64_t hop_samples{1};
    std::atomic<uint64_t> scheduled_polls{0};
};

struct alignas(128) PollGateProducerLine {
    std::atomic<uint64_t> pushed_samples{0};
    std::atomic<uint64_t> dropped_samples{0};
    std::atomic<uint64_t> coalesced_hops{0};
};

struct alignas(128) PollGateConsumerLine {
    std::atomic<uint64_t> consumed_samples{0};
};

struct alignas(128) dictate_poll_gate_c {
    PollGateCoreLine core;
    PollGateProducerLine producer;
    PollGateConsumerLine consumer;

    static constexpr uint64_t kClosed = uint64_t(1) << 63;
    static constexpr uint64_t kInFlight = uint64_t(1) << 62;
    static constexpr uint64_t kSamplesMask = kInFlight - 1;
};
static_assert(alignof(dictate_poll_gate_c) >= 128,
              "dictate_poll_gate_c must align to 128 B Apple Silicon cache lines");
static_assert(sizeof(PollGateCoreLine) == 128, "PollGateCoreLine must occupy one 128 B cache line");
static_assert(sizeof(PollGateProducerLine) == 128, "PollGateProducerLine must occupy one 128 B cache line");
static_assert(sizeof(PollGateConsumerLine) == 128, "PollGateConsumerLine must occupy one 128 B cache line");
static_assert(sizeof(dictate_poll_gate_c) == 384,
              "dictate_poll_gate_c core, producer, and consumer lines must occupy three distinct 128 B cache lines");

struct dictate_speech_ring_c {
    static constexpr size_t kCap = 65536;
    static constexpr size_t kMask = kCap - 1;

    std::unique_ptr<float[]> buf;
    float *raw = nullptr;
    // Producer-written state on its own 128 B Apple Silicon cache line.
    alignas(128) std::atomic<size_t> write{0};
    std::atomic<float> latest_rms{0.f};
    std::atomic<size_t> dropped{0};
    // Consumer-written cursor isolated on a distinct 128 B cache line (zero false sharing).
    alignas(128) std::atomic<size_t> read{0};

    dictate_speech_ring_c() : buf(std::make_unique<float[]>(kCap)), raw(buf.get()) {}
};
static_assert(alignof(dictate_speech_ring_c) >= 128,
              "dictate_speech_ring_c must align to 128 B Apple Silicon cache lines");
static_assert(offsetof(dictate_speech_ring_c, write) >= 128,
              "dictate_speech_ring_c::write must not share a 128 B cache line with buf/raw");
static_assert(offsetof(dictate_speech_ring_c, read) - offsetof(dictate_speech_ring_c, write) >= 128,
              "dictate_speech_ring_c producer and consumer indices must occupy distinct 128 B cache lines");

struct dictate_loaded_model_c {
    std::unique_ptr<Transcriber> transcriber;
    std::string loaded_dir;
    Precision loaded_precision{Precision::q8};
    ModelFamily loaded_family{ModelFamily::cohere};
    bool loaded_has_shared{false};
};

struct dictate_engine_c {
    std::atomic<bool> model_loaded{false};
    std::atomic<bool> has_native_clean_punct{false};
    std::atomic<bool> streaming{false};
    std::atomic<float> latest_rms{0.f};
    std::atomic<uint64_t> requested_segment_epoch{0};
    std::atomic<size_t> pending_reset_cursor{0};
    uint64_t active_segment_epoch{0};

    SpscSampleRing audio_ring;

    std::unique_ptr<dictate_loaded_model_c> model;
    LiveStream stream;
    SampleWindow audio;
    Language session_language{Language::detect};
    std::string session_committed;
    std::vector<float> session_committed_confs;
    double last_encoder_ms{0.0};
    double last_decoder_ms{0.0};
    std::string vocab_path;

    void reset_session() {
        streaming.store(false, std::memory_order_release);
        audio_ring.discard_all();
        audio.reset(SampleWindow::Mode::sliding_window, audio::window_cap_samples);
        stream = LiveStream{};
        session_language = Language::detect;
        session_committed.clear();
        session_committed_confs.clear();
        latest_rms.store(0.f, std::memory_order_relaxed);
        last_encoder_ms = 0.0;
        last_decoder_ms = 0.0;
        active_segment_epoch = requested_segment_epoch.load(std::memory_order_acquire);
    }

    void apply_pending_segment_reset() {
        const uint64_t req_epoch = requested_segment_epoch.load(std::memory_order_acquire);
        if (req_epoch <= active_segment_epoch)
            return;
        const size_t reset_cursor = pending_reset_cursor.load(std::memory_order_acquire);
        if (streaming.load(std::memory_order_acquire)) {
            (void)audio_ring.discard_up_to(reset_cursor);
            audio.reset(SampleWindow::Mode::sliding_window, audio::window_cap_samples);
            stream = LiveStream{};
            session_committed.clear();
            session_committed_confs.clear();
            latest_rms.store(0.f, std::memory_order_relaxed);
        }
        active_segment_epoch = req_epoch;
    }

    void append_committed(const std::string &newly_typed, const std::vector<Word> &words) {
        if (newly_typed.empty())
            return;
        const bool glue = newly_typed.front() != ' ' && !session_committed_confs.empty();
        const auto parts = split_words(newly_typed);
        size_t search_from = 0;
        for (size_t idx = 0; idx < parts.size(); ++idx) {
            if (idx == 0 && glue)
                continue;
            float conf = 1.f;
            for (size_t k = search_from; k < words.size(); ++k) {
                if (same_word(parts[idx], words[k].text)) {
                    conf = std::clamp(words[k].confidence, 0.f, 1.f);
                    search_from = k + 1;
                    break;
                }
            }
            session_committed_confs.push_back(conf);
        }
        session_committed += newly_typed;
    }

    void fill_snapshot(dictate_poll_snapshot_c &out, bool finished, bool ran_inference, float rms, double audio_sec,
                       std::string_view err) const {
        out = {};
        out.committed_text = dup_cstr(session_committed);
        out.tentative_text = dup_cstr(finished ? std::string_view{} : std::string_view(stream.hud_pending()));
        out.committed_confidences = dup_floats(session_committed_confs);
        out.committed_confidence_count = session_committed_confs.size();

        if (!finished) {
            const auto hud = stream.hud_snapshot(0);
            std::vector<float> tent;
            tent.reserve(hud.words.size());
            for (const auto &hw : hud.words) {
                if (hw.pending)
                    tent.push_back(std::clamp(hw.confidence, 0.f, 1.f));
            }
            out.tentative_confidences = dup_floats(tent);
            out.tentative_confidence_count = tent.size();
        }
        out.rms_level = rms;
        out.last_encoder_ms = ran_inference ? last_encoder_ms : 0.0;
        out.last_decoder_ms = ran_inference ? last_decoder_ms : 0.0;
        out.recorded_audio_sec = audio_sec;
        out.is_finished = finished;
        out.did_run_inference = ran_inference;
        out.segment_epoch = active_segment_epoch;
        const auto ph = stream.phase();
        out.is_active_speech = (!finished && ph == LiveStream::Phase::speech);
        write_str(out.phase_name, sizeof(out.phase_name), finished ? "idle" : phase_cstr(ph));
        write_str(out.error_message, sizeof(out.error_message), err);
    }
};

extern "C" {

size_t dictate_sample_rate(void) DICTATE_NONBLOCKING { return dictate::audio::sample_rate; }
float dictate_speech_gate_rms(void) DICTATE_NONBLOCKING { return float(dictate::audio::speech_gate_rms); }
size_t dictate_level_emit_interval_ms(void) DICTATE_NONBLOCKING { return dictate::audio::level_emit_interval_ms; }
size_t dictate_live_tick_samples(void) DICTATE_NONBLOCKING { return dictate::audio::live_tick_samples; }
size_t dictate_window_cap_samples(void) DICTATE_NONBLOCKING { return dictate::audio::window_cap_samples; }
size_t dictate_next_tick_sample(size_t scheduled, size_t total_samples) DICTATE_NONBLOCKING {
    return dictate::LiveStream::next_tick_sample(scheduled, total_samples);
}

void dictate_hpf_reset(dictate_hpf_c *hpf) DICTATE_NONBLOCKING {
    if (!hpf)
        return;
    hpf->z1 = 0.0;
    hpf->z2 = 0.0;
    hpf->seen = 0;
}

float dictate_hpf_process_block(dictate_hpf_c *hpf, float *samples, size_t count) DICTATE_NONBLOCKING {
    if (!hpf || !samples || count == 0)
        return 0.f;
    dictate::HighPassFilter cpp_hpf(hpf->z1, hpf->z2, hpf->seen);
    double sum_sq = 0.0;
    for (size_t i = 0; i < count; ++i) {
        const float raw = samples[i];
        const double x = dictate::detail::is_finite_f32(raw) ? double(raw) : 0.0;
        const float filtered = cpp_hpf.process(x);
        samples[i] = filtered;
        sum_sq += double(filtered) * double(filtered);
    }
    hpf->z1 = cpp_hpf.z1();
    hpf->z2 = cpp_hpf.z2();
    hpf->seen = cpp_hpf.seen();
    return float(__builtin_sqrt(sum_sq / double(count)));
}

dictate_poll_gate_c *dictate_poll_gate_create(size_t hop_samples) {
    auto *g = new (std::nothrow) dictate_poll_gate_c();
    if (!g)
        return nullptr;
    g->core.hop_samples = hop_samples > 1 ? uint64_t(hop_samples) : 1;
    return g;
}

void dictate_poll_gate_destroy(dictate_poll_gate_c *gate) { delete gate; }

bool dictate_poll_gate_is_open(const dictate_poll_gate_c *gate) DICTATE_NONBLOCKING {
    if (!gate)
        return false;
    return (gate->core.state.load(std::memory_order_acquire) & dictate_poll_gate_c::kClosed) == 0;
}

bool dictate_poll_gate_audio_arrived(dictate_poll_gate_c *gate, size_t sample_count) DICTATE_NONBLOCKING {
    if (!gate || sample_count == 0)
        return false;
    const uint64_t add = uint64_t(sample_count);
    const uint64_t hop = gate->core.hop_samples;
    uint64_t cur = gate->core.state.load(std::memory_order_acquire);
    for (;;) {
        if (cur & dictate_poll_gate_c::kClosed) {
            gate->producer.dropped_samples.fetch_add(add, std::memory_order_relaxed);
            return false;
        }
        const uint64_t samples = cur & dictate_poll_gate_c::kSamplesMask;
        const uint64_t next_samples =
            samples > (dictate_poll_gate_c::kSamplesMask - add) ? dictate_poll_gate_c::kSamplesMask : (samples + add);
        const uint64_t accepted = next_samples - samples;
        const uint64_t overflow = add - accepted;
        if (!(cur & dictate_poll_gate_c::kInFlight) && next_samples >= hop) {
            const uint64_t next = dictate_poll_gate_c::kInFlight | next_samples;
            if (gate->core.state.compare_exchange_weak(cur, next, std::memory_order_acq_rel,
                                                       std::memory_order_acquire)) {
                if (accepted > 0)
                    gate->producer.pushed_samples.fetch_add(accepted, std::memory_order_relaxed);
                if (overflow > 0)
                    gate->producer.dropped_samples.fetch_add(overflow, std::memory_order_relaxed);
                gate->core.scheduled_polls.fetch_add(1, std::memory_order_relaxed);
                const uint64_t hops = next_samples / hop;
                if (hops > 1)
                    gate->producer.coalesced_hops.fetch_add(hops - 1, std::memory_order_relaxed);
                return true;
            }
        } else {
            const uint64_t next = (cur & ~dictate_poll_gate_c::kSamplesMask) | next_samples;
            if (gate->core.state.compare_exchange_weak(cur, next, std::memory_order_acq_rel,
                                                       std::memory_order_acquire)) {
                if (accepted > 0)
                    gate->producer.pushed_samples.fetch_add(accepted, std::memory_order_relaxed);
                if (overflow > 0)
                    gate->producer.dropped_samples.fetch_add(overflow, std::memory_order_relaxed);
                if (cur & dictate_poll_gate_c::kInFlight) {
                    const uint64_t prev_hops = samples / hop;
                    const uint64_t next_hops = next_samples / hop;
                    if (next_hops > prev_hops)
                        gate->producer.coalesced_hops.fetch_add(next_hops - prev_hops, std::memory_order_relaxed);
                }
                return false;
            }
        }
    }
}

void dictate_poll_gate_telemetry(const dictate_poll_gate_c *gate,
                                 dictate_poll_gate_telemetry_c *out_telemetry) DICTATE_NONBLOCKING {
    if (!out_telemetry)
        return;
    *out_telemetry = dictate_poll_gate_telemetry_c{};
    if (!gate)
        return;
    const uint64_t state = gate->core.state.load(std::memory_order_acquire);
    out_telemetry->pushed = gate->producer.pushed_samples.load(std::memory_order_relaxed);
    out_telemetry->dropped = gate->producer.dropped_samples.load(std::memory_order_relaxed);
    out_telemetry->consumed = gate->consumer.consumed_samples.load(std::memory_order_relaxed);
    out_telemetry->pending_samples = state & dictate_poll_gate_c::kSamplesMask;
    out_telemetry->scheduled_polls = gate->core.scheduled_polls.load(std::memory_order_relaxed);
    out_telemetry->coalesced_hops = gate->producer.coalesced_hops.load(std::memory_order_relaxed);
    out_telemetry->is_open = (state & dictate_poll_gate_c::kClosed) == 0;
    out_telemetry->is_in_flight = (state & dictate_poll_gate_c::kInFlight) != 0;
}

size_t dictate_consume_pending_samples(dictate_poll_gate_c *gate,
                                       dictate_poll_gate_telemetry_c *out_telemetry) DICTATE_NONBLOCKING {
    if (!gate) {
        if (out_telemetry)
            *out_telemetry = dictate_poll_gate_telemetry_c{};
        return 0;
    }
    uint64_t cur = gate->core.state.load(std::memory_order_acquire);
    for (;;) {
        if (cur & dictate_poll_gate_c::kClosed) {
            if (out_telemetry)
                dictate_poll_gate_telemetry(gate, out_telemetry);
            return 0;
        }
        const uint64_t pending = cur & dictate_poll_gate_c::kSamplesMask;
        const uint64_t next = cur & ~dictate_poll_gate_c::kSamplesMask;
        if (gate->core.state.compare_exchange_weak(cur, next, std::memory_order_acq_rel, std::memory_order_acquire)) {
            if (pending > 0)
                gate->consumer.consumed_samples.fetch_add(pending, std::memory_order_relaxed);
            if (out_telemetry)
                dictate_poll_gate_telemetry(gate, out_telemetry);
            return size_t(pending);
        }
    }
}

bool dictate_poll_gate_poll_finished(dictate_poll_gate_c *gate) DICTATE_NONBLOCKING {
    if (!gate)
        return false;
    const uint64_t hop = gate->core.hop_samples;
    uint64_t cur = gate->core.state.load(std::memory_order_acquire);
    for (;;) {
        if (cur & dictate_poll_gate_c::kClosed) {
            if (gate->core.state.compare_exchange_weak(cur, dictate_poll_gate_c::kClosed, std::memory_order_acq_rel,
                                                       std::memory_order_acquire))
                return false;
            continue;
        }
        const uint64_t samples = cur & dictate_poll_gate_c::kSamplesMask;
        if (samples >= hop) {
            const uint64_t next = dictate_poll_gate_c::kInFlight | samples;
            if (gate->core.state.compare_exchange_weak(cur, next, std::memory_order_acq_rel,
                                                       std::memory_order_acquire)) {
                gate->core.scheduled_polls.fetch_add(1, std::memory_order_relaxed);
                return true;
            }
        } else {
            if (gate->core.state.compare_exchange_weak(cur, samples, std::memory_order_acq_rel,
                                                       std::memory_order_acquire))
                return false;
        }
    }
}

void dictate_poll_gate_close(dictate_poll_gate_c *gate) DICTATE_NONBLOCKING {
    if (!gate)
        return;
    const uint64_t prev = gate->core.state.exchange(dictate_poll_gate_c::kClosed, std::memory_order_acq_rel);
    if (!(prev & dictate_poll_gate_c::kClosed)) {
        const uint64_t unconsumed = prev & dictate_poll_gate_c::kSamplesMask;
        if (unconsumed > 0)
            gate->producer.dropped_samples.fetch_add(unconsumed, std::memory_order_relaxed);
    }
}

dictate_speech_ring_c *dictate_speech_ring_create(void) { return new (std::nothrow) dictate_speech_ring_c(); }
void dictate_speech_ring_destroy(dictate_speech_ring_c *ring) { delete ring; }

size_t dictate_speech_ring_push(dictate_speech_ring_c *ring, const float *samples, size_t count,
                                float rms) DICTATE_NONBLOCKING {
    if (!ring || !ring->raw || !samples || count == 0)
        return 0;
    const size_t w = ring->write.load(std::memory_order_relaxed);
    const size_t r = ring->read.load(std::memory_order_acquire);
    const size_t avail = dictate_speech_ring_c::kCap - (w - r);
    const size_t keep = count < avail ? count : avail;
    if (keep < count) {
        ring->dropped.fetch_add(count - keep, std::memory_order_relaxed);
    }
    for (size_t i = 0; i < keep; ++i) {
        ring->raw[(w + i) & dictate_speech_ring_c::kMask] = dictate::detail::sanitize_unit_f32(samples[i]);
    }
    ring->write.store(w + keep, std::memory_order_release);
    if (dictate::detail::is_finite_f32(rms) && rms >= 0.f) {
        ring->latest_rms.store(rms, std::memory_order_relaxed);
    }
    return keep;
}

size_t dictate_speech_ring_drain(dictate_speech_ring_c *ring, float *dst, size_t max_samples,
                                 float *out_rms) DICTATE_NONBLOCKING {
    if (out_rms)
        *out_rms = ring ? ring->latest_rms.load(std::memory_order_relaxed) : 0.f;
    if (!ring || !ring->raw || !dst || max_samples == 0)
        return 0;
    const size_t r = ring->read.load(std::memory_order_relaxed);
    const size_t w = ring->write.load(std::memory_order_acquire);
    const size_t avail = w - r;
    const size_t take = avail < max_samples ? avail : max_samples;
    for (size_t i = 0; i < take; ++i) {
        dst[i] = ring->raw[(r + i) & dictate_speech_ring_c::kMask];
    }
    ring->read.store(r + take, std::memory_order_release);
    return take;
}

size_t dictate_speech_ring_dropped(const dictate_speech_ring_c *ring) DICTATE_NONBLOCKING {
    return ring ? ring->dropped.load(std::memory_order_relaxed) : 0;
}

void dictate_speech_ring_reset(dictate_speech_ring_c *ring) DICTATE_NONBLOCKING {
    if (!ring)
        return;
    const size_t w = ring->write.load(std::memory_order_acquire);
    ring->read.store(w, std::memory_order_release);
    ring->latest_rms.store(0.f, std::memory_order_relaxed);
}

void dictate_release_freed_memory(void) { release_malloc_pages(); }

dictate_engine_c *dictate_engine_create(void) {
    auto *e = new (std::nothrow) dictate_engine_c();
    if (e)
        e->reset_session();
    return e;
}

void dictate_engine_destroy(dictate_engine_c *engine) {
    if (!engine)
        return;
    dictate_engine_unload(engine);
    delete engine;
}

bool dictate_engine_is_model_loaded(const dictate_engine_c *engine) DICTATE_NONBLOCKING {
    return engine && engine->model_loaded.load(std::memory_order_acquire);
}

bool dictate_engine_has_native_clean_punctuation(const dictate_engine_c *engine) DICTATE_NONBLOCKING {
    return engine && engine->has_native_clean_punct.load(std::memory_order_acquire);
}

bool dictate_engine_is_streaming(const dictate_engine_c *engine) DICTATE_NONBLOCKING {
    return engine && engine->streaming.load(std::memory_order_acquire);
}

size_t dictate_engine_available_samples(const dictate_engine_c *engine) DICTATE_NONBLOCKING {
    return engine ? engine->audio_ring.available() : 0;
}

size_t dictate_engine_write_cursor(const dictate_engine_c *engine) DICTATE_NONBLOCKING {
    return engine ? engine->audio_ring.write_cursor() : 0;
}

size_t dictate_engine_dropped_samples(const dictate_engine_c *engine) DICTATE_NONBLOCKING {
    return engine ? engine->audio_ring.dropped() : 0;
}

uint64_t dictate_engine_current_segment_epoch(const dictate_engine_c *engine) DICTATE_NONBLOCKING {
    return engine ? engine->requested_segment_epoch.load(std::memory_order_acquire) : 0u;
}

dictate_loaded_model_c *dictate_model_load(const char *directory, dictate_precision_c precision,
                                           bool allow_dual_buckets, dictate_load_info_c *out_info, char *err_buf,
                                           size_t err_cap, int *out_err_code) {
    const auto fail = [&](int code, std::string_view msg) -> dictate_loaded_model_c * {
        if (out_err_code)
            *out_err_code = code;
        write_str(err_buf, err_cap, msg);
        return nullptr;
    };
    if (out_err_code)
        *out_err_code = 0;
    if (!directory || !*directory)
        return fail(1, "Model directory path is empty.");

    try {
        const Precision prec = to_precision(precision);
        const auto prep_start = Clock::now();
        const auto inspected = inspect_coreml_bundle(directory, prec, /*allow_nested_children=*/true);
        const double prep_ms = ms_since(prep_start);
        if (!inspected.has_value()) {
            if (dir_contains_uncompiled_mlpackage(directory, prec)) {
                return fail(2, "Found uncompiled .mlpackage; compile .mlmodelc on macOS before deploying to iOS.");
            }
            const std::string msg = std::string("Missing CoreML encoder_t112.mlmodelc (or encoder.mlmodelc / "
                                                "encoder_s0_t112.mlmodelc) in ") +
                                    directory + " or " + directory + "/coreml_" + precision_str(prec);
            return fail(2, msg);
        }

        const CoreMLBuckets buckets = allow_dual_buckets ? CoreMLBuckets::both : CoreMLBuckets::large_only;
        const auto load_start = Clock::now();
        std::unique_ptr<Transcriber> tr = make_cohere_coreml_transcriber(inspected->bundle_dir, prec, buckets);
        const double load_ms = ms_since(load_start);
        if (!tr)
            return fail(5, "Backend factory returned null Transcriber.");

        auto *loaded = new (std::nothrow) dictate_loaded_model_c();
        if (!loaded)
            return fail(5, "Out of memory allocating model handle.");
        loaded->transcriber = std::move(tr);
        loaded->loaded_dir = inspected->bundle_dir;
        loaded->loaded_precision = prec;
        loaded->loaded_family = inspected->family;
        loaded->loaded_has_shared = inspected->has_shared_encoder;

        if (out_info) {
            *out_info = {};
            write_str(out_info->resolved_directory, sizeof(out_info->resolved_directory), inspected->bundle_dir);
            write_str(out_info->precision_name, sizeof(out_info->precision_name), precision_str(prec));
            write_str(out_info->model_family, sizeof(out_info->model_family), model_family_name(inspected->family));
            out_info->load_ms = load_ms;
            out_info->prepare_ms = prep_ms;
            out_info->has_shared_encoder = inspected->has_shared_encoder;
            out_info->has_t32_bucket = allow_dual_buckets && inspected->has_t32_bucket && !inspected->has_shared_encoder;
            out_info->has_t112_bucket = !inspected->has_shared_encoder && inspected->has_t112_bucket;
            out_info->stage_count = inspected->stage_count;
        }
        release_malloc_pages();
        return loaded;
    } catch (const std::exception &e) {
        release_malloc_pages();
        return fail(5, e.what());
    }
}

void dictate_model_destroy(dictate_loaded_model_c *model) {
    if (!model)
        return;
    delete model;
    release_malloc_pages();
}

dictate_loaded_model_c *dictate_engine_exchange_model(dictate_engine_c *engine, dictate_loaded_model_c *new_model,
                                                      char *err_buf, size_t err_cap) {
    if (!engine) {
        write_str(err_buf, err_cap, "Engine handle is null.");
        return new_model;
    }
    engine->reset_session();
    if (new_model && new_model->transcriber && !engine->vocab_path.empty()) {
        try {
            new_model->transcriber->set_vocab(engine->vocab_path);
        } catch (const std::exception &e) {
            write_str(err_buf, err_cap, e.what());
        }
    }
    dictate_loaded_model_c *retired = engine->model.release();
    engine->model.reset(new_model);
    const bool loaded = engine->model && engine->model->transcriber != nullptr;
    engine->has_native_clean_punct.store(loaded && engine->model->transcriber->has_native_clean_punctuation(),
                                         std::memory_order_release);
    engine->model_loaded.store(loaded, std::memory_order_release);
    return retired;
}

int dictate_engine_load(dictate_engine_c *engine, const char *directory, dictate_precision_c precision,
                        bool allow_dual_buckets, dictate_load_info_c *out_info, char *err_buf, size_t err_cap) {
    if (!engine) {
        write_str(err_buf, err_cap, "Engine handle is null.");
        return 1;
    }
    if (!directory || !*directory) {
        write_str(err_buf, err_cap, "Model directory path is empty.");
        return 1;
    }
    dictate_engine_unload(engine);
    int err_code = 0;
    dictate_loaded_model_c *loaded =
        dictate_model_load(directory, precision, allow_dual_buckets, out_info, err_buf, err_cap, &err_code);
    if (!loaded)
        return err_code != 0 ? err_code : 5;
    dictate_loaded_model_c *retired = dictate_engine_exchange_model(engine, loaded, err_buf, err_cap);
    dictate_model_destroy(retired);
    return 0;
}

void dictate_engine_unload(dictate_engine_c *engine) {
    if (!engine)
        return;
    dictate_loaded_model_c *retired = dictate_engine_exchange_model(engine, nullptr, nullptr, 0);
    dictate_model_destroy(retired);
}

int dictate_engine_set_vocab(dictate_engine_c *engine, const char *vocab_path, char *err_buf, size_t err_cap) {
    if (!engine) {
        write_str(err_buf, err_cap, "Engine handle is null.");
        return 6;
    }
    try {
        const std::string target = (vocab_path && *vocab_path) ? std::string(vocab_path) : std::string{};
        if (engine->model && engine->model->transcriber)
            engine->model->transcriber->set_vocab(target);
        engine->vocab_path = target;
        return 0;
    } catch (const std::exception &e) {
        write_str(err_buf, err_cap, e.what());
        return 6;
    }
}

int dictate_engine_start_stream(dictate_engine_c *engine, const char *language_code, bool clean_mode, char *err_buf,
                                size_t err_cap) {
    if (!engine || !engine->model || !engine->model->transcriber) {
        write_str(err_buf, err_cap, "No model loaded. Import or sync a CoreML model folder first.");
        return 10;
    }
    LanguageMask active_mask = LanguageMask::all_supported();
    if (language_code && *language_code) {
        if (const auto parsed_mask = LanguageMask::parse(std::string_view(language_code))) {
            active_mask = *parsed_mask;
        } else {
            uint32_t bits = 0;
            std::string_view sv(language_code);
            for (size_t at = 0; at <= sv.size();) {
                const size_t comma = sv.find(',', at);
                const std::string_view part =
                    sv.substr(at, comma == std::string_view::npos ? sv.size() - at : comma - at);
                if (const auto lg = parse_language(part); lg && *lg != Language::detect) {
                    bits |= LanguageMask::from_language(*lg).bits;
                }
                if (comma == std::string_view::npos)
                    break;
                at = comma + 1;
            }
            if (bits != 0)
                active_mask = LanguageMask{bits};
        }
    }
    engine->reset_session();
    const uint64_t next_epoch = engine->requested_segment_epoch.fetch_add(1, std::memory_order_acq_rel) + 1;
    engine->active_segment_epoch = next_epoch;
    engine->model->transcriber->set_active_languages(active_mask);
    engine->model->transcriber->set_clean_mode(clean_mode);
    engine->session_language = active_mask.primary_or_detect();
    engine->streaming.store(true, std::memory_order_release);
    return 0;
}

void dictate_engine_push_audio(dictate_engine_c *engine, const float *samples, size_t count,
                               float precomputed_rms) DICTATE_NONBLOCKING {
    if (!engine || !samples || count == 0)
        return;
    if (!engine->streaming.load(std::memory_order_acquire))
        return;
    const size_t kept = engine->audio_ring.push_sanitized(samples, count);
    if (kept == 0)
        return;
    if (precomputed_rms >= 0.f && detail::is_finite_f32(precomputed_rms) && kept == count) {
        engine->latest_rms.store(precomputed_rms, std::memory_order_relaxed);
        return;
    }
    double sum_sq = 0.0;
    for (size_t i = 0; i < kept; ++i) {
        const float s = detail::sanitize_unit_f32(samples[i]);
        sum_sq += double(s) * double(s);
    }
    engine->latest_rms.store(float(__builtin_sqrt(sum_sq / double(kept))), std::memory_order_relaxed);
}

void dictate_engine_poll_stream(dictate_engine_c *engine, dictate_poll_snapshot_c *out_snapshot) {
    if (!out_snapshot)
        return;
    *out_snapshot = {};
    if (!engine)
        return;
    engine->apply_pending_segment_reset();
    const bool active = engine->streaming.load(std::memory_order_acquire);
    if (active)
        (void)engine->audio_ring.drain(engine->audio);
    const size_t total_samples = engine->audio.end();
    const double audio_sec = double(total_samples) / double(audio::sample_rate);
    if (!active || !engine->model || !engine->model->transcriber) {
        engine->fill_snapshot(*out_snapshot, /*finished=*/true, /*ran_inference=*/false, 0.f, audio_sec, {});
        return;
    }
    Transcriber *tr = engine->model->transcriber.get();
    engine->audio.discard_before(engine->stream.offset());
    const std::vector<float> window = engine->audio.snapshot(engine->stream.offset());
    const float rms = engine->latest_rms.load(std::memory_order_relaxed);
    const std::vector<Word> cached_words = engine->stream.last_hypothesis();
    try {
        bool ran = false;
        const auto step = engine->stream.step(
            window.data(), window.size(),
            [engine, tr, &ran](const std::vector<float> &samples, LiveStream::Pass) -> std::vector<Word> {
                ran = true;
                auto words = tr->words(samples, engine->session_language);
                const auto &tm = tr->timing();
                engine->last_encoder_ms = tm.encoder_ms;
                engine->last_decoder_ms = tm.decoder_ms;
                return words;
            });
        if (!step.settled.empty())
            engine->append_committed(step.settled, cached_words);
        if (!step.typed.empty()) {
            const auto &src = step.words.empty() ? engine->stream.last_hypothesis() : step.words;
            engine->append_committed(step.typed, src);
        }
        engine->fill_snapshot(*out_snapshot, /*finished=*/false, ran, rms, audio_sec, {});
    } catch (const std::exception &e) {
        engine->fill_snapshot(*out_snapshot, /*finished=*/false, false, rms, audio_sec, e.what());
    }
}

void dictate_engine_stop_stream(dictate_engine_c *engine, dictate_poll_snapshot_c *out_snapshot) {
    if (!out_snapshot)
        return;
    *out_snapshot = {};
    if (!engine)
        return;
    engine->apply_pending_segment_reset();
    engine->streaming.store(false, std::memory_order_release);
    engine->latest_rms.store(0.f, std::memory_order_relaxed);
    (void)engine->audio_ring.drain(engine->audio);
    const size_t total_samples = engine->audio.end();
    const double audio_sec = double(total_samples) / double(audio::sample_rate);
    const std::vector<float> tail = engine->audio.snapshot(engine->stream.offset());
    engine->audio.reset(SampleWindow::Mode::sliding_window, audio::window_cap_samples);
    engine->audio_ring.discard_all();

    const std::vector<Word> cached_words = engine->stream.last_hypothesis();
    bool ran_final = false;
    std::string err_msg;
    try {
        const auto step = engine->stream.finish_with(
            tail.data(), tail.size(),
            [engine, &ran_final](const std::vector<float> &samples, LiveStream::Pass) -> std::vector<Word> {
                if (!engine->model || !engine->model->transcriber)
                    return {};
                Transcriber *tr = engine->model->transcriber.get();
                ran_final = true;
                auto words = tr->words(samples, engine->session_language);
                const auto &tm = tr->timing();
                engine->last_encoder_ms = tm.encoder_ms;
                engine->last_decoder_ms = tm.decoder_ms;
                return words;
            });
        const auto &src = step.words.empty() ? cached_words : step.words;
        engine->append_committed(step.text(), src);
    } catch (const std::exception &e) {
        err_msg = e.what();
        engine->append_committed(engine->stream.finish(), cached_words);
    }
    engine->fill_snapshot(*out_snapshot, /*finished=*/true, ran_final, 0.f, audio_sec, err_msg);
}

void dictate_engine_abort_stream(dictate_engine_c *engine) {
    if (engine)
        engine->reset_session();
}

uint64_t dictate_reset_segment(dictate_engine_c *engine) DICTATE_NONBLOCKING {
    if (!engine)
        return 0u;
    const size_t reset_cursor = engine->audio_ring.write_cursor();
    size_t expected_cursor = engine->pending_reset_cursor.load(std::memory_order_relaxed);
    while (reset_cursor > expected_cursor &&
           !engine->pending_reset_cursor.compare_exchange_weak(expected_cursor, reset_cursor, std::memory_order_acq_rel,
                                                               std::memory_order_relaxed)) {
    }
    return engine->requested_segment_epoch.fetch_add(1, std::memory_order_acq_rel) + 1;
}

void dictate_engine_apply_pending_segment_reset(dictate_engine_c *engine) {
    if (engine)
        engine->apply_pending_segment_reset();
}

void dictate_engine_reset_segment(dictate_engine_c *engine, size_t target_write_cursor) {
    if (!engine || !engine->streaming.load(std::memory_order_acquire))
        return;
    size_t expected_cursor = engine->pending_reset_cursor.load(std::memory_order_relaxed);
    while (target_write_cursor > expected_cursor &&
           !engine->pending_reset_cursor.compare_exchange_weak(expected_cursor, target_write_cursor,
                                                               std::memory_order_acq_rel, std::memory_order_relaxed)) {
    }
    (void)engine->audio_ring.discard_up_to(target_write_cursor);
    engine->audio.reset(SampleWindow::Mode::sliding_window, audio::window_cap_samples);
    engine->stream = LiveStream{};
    engine->session_committed.clear();
    engine->session_committed_confs.clear();
    engine->latest_rms.store(0.f, std::memory_order_relaxed);
    const uint64_t next_epoch = engine->requested_segment_epoch.fetch_add(1, std::memory_order_acq_rel) + 1;
    engine->active_segment_epoch = next_epoch;
}

void dictate_poll_snapshot_free(dictate_poll_snapshot_c *snapshot) {
    if (!snapshot)
        return;
    std::free(snapshot->committed_text);
    std::free(snapshot->tentative_text);
    std::free(snapshot->committed_confidences);
    std::free(snapshot->tentative_confidences);
    *snapshot = {};
}

int dictate_engine_transcribe_wav(dictate_engine_c *engine, const char *wav_path, dictate_batch_result_c *out_result,
                                  char *err_buf, size_t err_cap) {
    if (out_result)
        *out_result = {};
    if (!wav_path || !*wav_path) {
        write_str(err_buf, err_cap, "WAV path is empty.");
        return 20;
    }
    if (!engine || !engine->model || !engine->model->transcriber) {
        write_str(err_buf, err_cap, "No model loaded. Import or sync a CoreML model folder first.");
        return 21;
    }
    try {
        Transcriber *tr = engine->model->transcriber.get();
        const auto samples = read_wav(wav_path);
        const double dur_sec = double(samples.size()) / double(audio::sample_rate);
        const std::string text = (*tr)(samples, Language::detect);
        const auto &tm = tr->timing();
        const double total_ms = tm.frontend_ms + tm.encoder_ms + tm.decoder_ms;
        const double rtf = dur_sec > 0.0 ? (total_ms / 1000.0) / dur_sec : 0.0;
        engine->last_encoder_ms = tm.encoder_ms;
        engine->last_decoder_ms = tm.decoder_ms;

        if (out_result) {
            out_result->text = dup_cstr(text);
            out_result->frontend_ms = tm.frontend_ms;
            out_result->encoder_ms = tm.encoder_ms;
            out_result->decoder_ms = tm.decoder_ms;
            out_result->total_ms = total_ms;
            out_result->audio_duration_sec = dur_sec;
            out_result->rtf = rtf;
            out_result->chunks = tm.chunks;
        }
        return 0;
    } catch (const std::exception &e) {
        write_str(err_buf, err_cap, e.what());
        return 22;
    }
}

void dictate_batch_result_free(dictate_batch_result_c *result) {
    if (!result)
        return;
    std::free(result->text);
    *result = {};
}

int dictate_engine_inspect_plan(const dictate_engine_c *engine, const char *bucket_name,
                                dictate_plan_stats_c *out_stats, char *err_buf, size_t err_cap) {
    if (out_stats)
        *out_stats = {};
    if (!engine || !engine->model || !engine->model->transcriber || engine->model->loaded_dir.empty()) {
        write_str(err_buf, err_cap, "No CoreML model loaded to inspect.");
        return 30;
    }
    const dictate_loaded_model_c *m = engine->model.get();
    std::string bucket;
    if (bucket_name && *bucket_name) {
        bucket = bucket_name;
    } else {
        bucket = m->loaded_has_shared ? "encoder" : "encoder_t112";
    }
    if (bucket != "encoder" && bucket != "encoder_t32" && bucket != "encoder_t112") {
        const std::string msg =
            "Unknown bucket '" + bucket + "'; expected encoder, encoder_t32, or encoder_t112.";
        write_str(err_buf, err_cap, msg);
        return 31;
    }
    try {
        const CoreMLPlanStats stats = inspect_cohere_coreml_plan(m->loaded_dir, m->loaded_precision, bucket);
        if (out_stats) {
            out_stats->available = true;
            out_stats->total_ops = stats.total_ops;
            out_stats->ane_ops = stats.ane_ops;
            out_stats->cpu_ops = stats.cpu_ops;
            out_stats->gpu_ops = stats.gpu_ops;
            out_stats->ane_cores = stats.ane_cores;
            out_stats->ane_percent =
                stats.total_ops > 0 ? (100.0 * double(stats.ane_ops) / double(stats.total_ops)) : 0.0;
        }
        release_malloc_pages();
        return 0;
    } catch (const std::exception &e) {
        release_malloc_pages();
        if (out_stats) {
            out_stats->available = false;
            write_str(out_stats->error_message, sizeof(out_stats->error_message), e.what());
        }
        return 0;
    }
}

bool dictate_is_safe_manifest_rel_path(const char *rel_path) {
    return rel_path && is_safe_manifest_rel_path(std::string_view(rel_path));
}

bool dictate_is_valid_sha256_hex(const char *hex) { return hex && is_valid_sha256_hex(std::string_view(hex)); }

void dictate_bundle_manifest_free(dictate_bundle_manifest_c *manifest) {
    if (!manifest)
        return;
    std::free(manifest->buckets);
    if (manifest->files) {
        for (size_t i = 0; i < manifest->file_count; ++i)
            std::free(manifest->files[i].rel_path);
        std::free(manifest->files);
    }
    *manifest = {};
}

int dictate_parse_bundle_manifest(const char *json_utf8, size_t json_len, dictate_bundle_manifest_c *out_manifest,
                                  char *err_buf, size_t err_cap) {
    constexpr size_t kMaxManifestBytes = 4u * 1024u * 1024u;
    if (out_manifest)
        *out_manifest = {};
    if (!out_manifest || !json_utf8) {
        write_str(err_buf, err_cap, "Manifest JSON pointer and output struct must be non-null.");
        return DICTATE_MANIFEST_ERR_INVALID_ARG;
    }
    if (json_len > kMaxManifestBytes) {
        write_str(err_buf, err_cap, "bundle_manifest.json exceeds 4 MiB safety limit.");
        return DICTATE_MANIFEST_ERR_INVALID;
    }
    try {
        const BundleManifest parsed = parse_bundle_manifest(std::string_view(json_utf8, json_len));
        populate_parsed_manifest(*out_manifest, parsed);
        return DICTATE_MANIFEST_OK;
    } catch (const std::exception &e) {
        dictate_bundle_manifest_free(out_manifest);
        const std::string_view msg(e.what());
        write_str(err_buf, err_cap, msg);
        if (msg.find("unsafe file path") != std::string_view::npos)
            return DICTATE_MANIFEST_ERR_UNSAFE_PATH;
        return DICTATE_MANIFEST_ERR_INVALID;
    }
}

int dictate_inspect_bundle_manifest(const char *dir_path, int precision_filter, bool allow_nested_children,
                                    dictate_bundle_manifest_c *out_manifest, char *err_buf, size_t err_cap) {
    constexpr uintmax_t kMaxManifestBytes = 4u * 1024u * 1024u;
    if (out_manifest)
        *out_manifest = {};
    if (!out_manifest || !dir_path || !*dir_path) {
        write_str(err_buf, err_cap, "Bundle directory path and output struct must be non-null.");
        return DICTATE_MANIFEST_ERR_INVALID_ARG;
    }
    std::optional<Precision> prec_opt;
    if (precision_filter == int(DICTATE_PRECISION_Q4)) {
        prec_opt = Precision::q4;
    } else if (precision_filter == int(DICTATE_PRECISION_Q8)) {
        prec_opt = Precision::q8;
    } else if (precision_filter != -1) {
        write_str(err_buf, err_cap, "Invalid precision_filter; expected -1, Q4 (0), or Q8 (1).");
        return DICTATE_MANIFEST_ERR_INVALID_ARG;
    }

    try {
        const auto inspected = inspect_coreml_bundle(dir_path, prec_opt, allow_nested_children);
        if (!inspected.has_value()) {
            if (prec_opt.has_value() && dir_contains_uncompiled_mlpackage(dir_path, *prec_opt)) {
                write_str(err_buf, err_cap,
                          "Found uncompiled .mlpackage; compile .mlmodelc on macOS before deploying to iOS.");
            } else {
                write_str(err_buf, err_cap,
                          std::string("No valid CoreML bundle found in ") + dir_path);
            }
            return DICTATE_MANIFEST_ERR_NOT_FOUND;
        }

        out_manifest->has_bundle_info = true;
        write_str(out_manifest->resolved_directory, sizeof(out_manifest->resolved_directory), inspected->bundle_dir);
        write_str(out_manifest->head_path, sizeof(out_manifest->head_path), inspected->head_path);
        write_str(out_manifest->vocab_path, sizeof(out_manifest->vocab_path), inspected->vocab_path);
        write_str(out_manifest->model_family, sizeof(out_manifest->model_family), model_family_name(inspected->family));
        write_str(out_manifest->layout_name, sizeof(out_manifest->layout_name), encoder_layout_name(inspected->layout));
        out_manifest->has_shared_encoder = inspected->has_shared_encoder;
        out_manifest->has_t32_bucket = inspected->has_t32_bucket;
        out_manifest->has_t112_bucket = inspected->has_t112_bucket;
        out_manifest->stage_count = inspected->stage_count;
        out_manifest->from_manifest = inspected->from_manifest;

        std::error_code ec;
        const fs::path manifest_path = fs::path(inspected->bundle_dir) / "bundle_manifest.json";
        if (fs::is_regular_file(manifest_path, ec)) {
            const uintmax_t file_size = fs::file_size(manifest_path, ec);
            if (!ec && file_size <= kMaxManifestBytes) {
                std::ifstream f(manifest_path, std::ios::binary);
                if (f) {
                    std::string json_text(static_cast<size_t>(file_size), '\0');
                    if (file_size == 0 || f.read(json_text.data(), static_cast<std::streamsize>(file_size))) {
                        try {
                            const BundleManifest parsed = parse_bundle_manifest(json_text);
                            populate_parsed_manifest(*out_manifest, parsed);
                        } catch (const std::exception &e) {
                            const std::string_view msg(e.what());
                            if (msg.find("unsafe file path") != std::string_view::npos) {
                                dictate_bundle_manifest_free(out_manifest);
                                write_str(err_buf, err_cap, msg);
                                return DICTATE_MANIFEST_ERR_UNSAFE_PATH;
                            }
                            /* Lightweight pre-v1 manifests (without full 'files' table) still expose has_bundle_info. */
                        }
                    }
                }
            }
        }
        return DICTATE_MANIFEST_OK;
    } catch (const std::exception &e) {
        dictate_bundle_manifest_free(out_manifest);
        write_str(err_buf, err_cap, e.what());
        return DICTATE_MANIFEST_ERR_INVALID;
    }
}

void dictate_visit_stale_ios_entries(const char *bundle_dir, dictate_entry_visitor_fn visitor, void *ctx) {
    if (!bundle_dir || !*bundle_dir || !visitor)
        return;
    for (const auto &entry : stale_ios_bundle_entries(bundle_dir)) {
        visitor(entry.c_str(), ctx);
    }
}

dictate_diag_trace_c *dictate_diag_trace_create(void) { return new (std::nothrow) dictate_diag_trace_c(); }
void dictate_diag_trace_destroy(dictate_diag_trace_c *trace) { delete trace; }

void dictate_diag_trace_record(dictate_diag_trace_c *trace, uint64_t timestamp_us, dictate_diag_kind_c kind,
                               int32_t arg0, int32_t arg1, const char *tag, uint8_t flags) DICTATE_NONBLOCKING {
    if (!trace)
        return;
    size_t tag_len = 0;
    if (tag) {
        while (tag_len < 31u && tag[tag_len] != '\0')
            ++tag_len;
    }
    trace->ring.record(timestamp_us, to_diag_kind(kind), arg0, arg1,
                       tag ? std::string_view(tag, tag_len) : std::string_view{}, flags);
}

void dictate_diag_trace_clear(dictate_diag_trace_c *trace) DICTATE_NONBLOCKING {
    if (trace)
        trace->ring.clear();
}

uint64_t dictate_diag_trace_total_recorded(const dictate_diag_trace_c *trace) DICTATE_NONBLOCKING {
    return trace ? trace->ring.total_recorded() : 0u;
}

char *dictate_diag_trace_format_json(const dictate_diag_trace_c *trace) {
    if (!trace)
        return nullptr;
    try {
        return dup_cstr(trace->ring.format_json());
    } catch (...) {
        return nullptr;
    }
}

void dictate_free_string(char *s) { std::free(s); }

dictate_voice_cmd_c *dictate_voice_cmd_create(void) { return new (std::nothrow) dictate_voice_cmd_c(); }
void dictate_voice_cmd_destroy(dictate_voice_cmd_c *proc) { delete proc; }

void dictate_voice_cmd_reset(dictate_voice_cmd_c *proc) {
    if (proc)
        proc->processor.reset();
}

void dictate_voice_cmd_process(dictate_voice_cmd_c *proc, const char *utf8_text, bool enabled,
                               dictate_voice_edit_c *out_edit) {
    if (!out_edit)
        return;
    *out_edit = {};
    if (!proc || !utf8_text)
        return;
    try {
        const VoiceEditAction act = proc->processor.process(utf8_text, enabled);
        out_edit->erase_utf8_chars = act.erase_utf8_chars;
        out_edit->erase_utf16_units = act.erase_utf16_units;
        out_edit->insert_text = dup_cstr(act.insert_text);
        out_edit->command = to_c_voice_cmd_kind(act.command);
    } catch (...) {
        *out_edit = {};
    }
}

void dictate_voice_edit_free(dictate_voice_edit_c *edit) {
    if (!edit)
        return;
    std::free(edit->insert_text);
    *edit = {};
}

} // extern "C"
