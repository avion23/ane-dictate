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
#include <thread>
#include <time.h>
#include <utility>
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

struct SnapshotGuard {
    dictate_poll_snapshot_c snap{};
    ~SnapshotGuard() { dictate_poll_snapshot_free(&snap); }
    dictate_poll_snapshot_c release() noexcept { return std::exchange(snap, dictate_poll_snapshot_c{}); }
};

struct ManifestGuard {
    dictate_bundle_manifest_c manifest{};
    ~ManifestGuard() { dictate_bundle_manifest_free(&manifest); }
    dictate_bundle_manifest_c release() noexcept { return std::exchange(manifest, dictate_bundle_manifest_c{}); }
};

struct VoiceEditGuard {
    dictate_voice_edit_c edit{};
    ~VoiceEditGuard() { dictate_voice_edit_free(&edit); }
    dictate_voice_edit_c release() noexcept { return std::exchange(edit, dictate_voice_edit_c{}); }
};

struct alignas(16) SegmentResetState {
    uint64_t epoch{0};
    uint64_t cursor{0};
};
static_assert(sizeof(SegmentResetState) == 16, "SegmentResetState must be 16 bytes");
static_assert(alignof(SegmentResetState) == 16, "SegmentResetState must be 16-byte aligned");
static_assert(std::atomic<SegmentResetState>::is_always_lock_free,
              "SegmentResetState atomic must be lock-free on arm64");

constexpr uint32_t kBusyTrimming = uint32_t(1) << 31;
constexpr uint32_t kBusyOpCountMask = kBusyTrimming - 1u;

// Lock-free RAII guard preventing dictate_engine_trim_scratch() from racing with active engine operations.
struct BusyOpGuard {
    std::atomic<uint32_t> *state = nullptr;
    bool ok = false;

    explicit BusyOpGuard(std::atomic<uint32_t> &s) noexcept : state(&s) {
        uint32_t cur = state->load(std::memory_order_acquire);
        for (;;) {
            if ((cur & kBusyTrimming) != 0u || (cur & kBusyOpCountMask) == kBusyOpCountMask) {
                ok = false;
                return;
            }
            if (state->compare_exchange_weak(cur, cur + 1u, std::memory_order_acq_rel, std::memory_order_acquire)) {
                ok = true;
                return;
            }
        }
    }
    ~BusyOpGuard() noexcept {
        if (ok)
            state->fetch_sub(1u, std::memory_order_release);
    }
    bool acquired() const noexcept { return ok; }
    BusyOpGuard(const BusyOpGuard &) = delete;
    BusyOpGuard &operator=(const BusyOpGuard &) = delete;
};

// Wait-free exclusive idle guard for dictate_engine_trim_scratch(): succeeds iff busy_state == 0.
struct TrimGuard {
    std::atomic<uint32_t> *state = nullptr;
    bool ok = false;

    explicit TrimGuard(std::atomic<uint32_t> &s) noexcept : state(&s) {
        uint32_t expected = 0u;
        ok = state->compare_exchange_strong(expected, kBusyTrimming, std::memory_order_acq_rel,
                                            std::memory_order_acquire);
    }
    ~TrimGuard() noexcept {
        if (ok)
            state->store(0u, std::memory_order_release);
    }
    bool acquired() const noexcept { return ok; }
    TrimGuard(const TrimGuard &) = delete;
    TrimGuard &operator=(const TrimGuard &) = delete;
};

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
    std::atomic<uint64_t> closed_discarded_samples{0};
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

struct alignas(128) EngineControlLine {
    std::atomic<bool> model_loaded{false};
    std::atomic<bool> has_native_clean_punct{false};
    std::atomic<uint32_t> busy_state{0};
    // Packed wait-free stream fence: bit 63 = streaming active, bits [62:0] = active push_audio_checked producers.
    std::atomic<uint64_t> stream_state{0};
    alignas(16) std::atomic<SegmentResetState> reset_state{SegmentResetState{}};
};
static_assert(sizeof(EngineControlLine) == 128, "EngineControlLine must occupy one 128 B cache line");
static_assert(std::atomic<uint64_t>::is_always_lock_free,
              "EngineControlLine::stream_state atomic must be lock-free on arm64");

struct alignas(128) EngineTelemetryLine {
    std::atomic<float> latest_rms{0.f};
    std::atomic<uint64_t> stream_dropped_samples{0};
};
static_assert(sizeof(EngineTelemetryLine) == 128, "EngineTelemetryLine must occupy one 128 B cache line");
static_assert(std::atomic<uint64_t>::is_always_lock_free,
              "stream_dropped_samples atomic must be lock-free on arm64");

struct alignas(128) dictate_engine_c {
    static constexpr uint64_t kStreamingBit = uint64_t(1) << 63;
    static constexpr uint64_t kActiveProducersMask = kStreamingBit - 1u;

    EngineControlLine ctrl;
    EngineTelemetryLine telemetry;
    alignas(128) uint64_t active_segment_epoch{0};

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

    bool is_streaming() const noexcept DICTATE_NONBLOCKING {
        return (ctrl.stream_state.load(std::memory_order_acquire) & kStreamingBit) != 0u;
    }

    // Clears kStreamingBit and waits (lock-free, bounded) for any in-flight DICTATE_NONBLOCKING
    // push_audio_checked() producer to finish mutating audio_ring / telemetry before draining,
    // snapshotting final stream_dropped_samples, or resetting stream state.
    bool stop_and_quiesce_producers() noexcept {
        const uint64_t prev = ctrl.stream_state.fetch_and(~kStreamingBit, std::memory_order_acq_rel);
        const bool was_streaming = (prev & kStreamingBit) != 0u;
        if ((prev & kActiveProducersMask) == 0u)
            return was_streaming;
        constexpr uint32_t kSpinYields = 64u;
        constexpr uint32_t kMaxSleepSteps = 20000u; // ~1 s worst-case bound under scheduler preemption
        for (uint32_t i = 0; i < kSpinYields; ++i) {
            if ((ctrl.stream_state.load(std::memory_order_acquire) & kActiveProducersMask) == 0u)
                return was_streaming;
            std::this_thread::yield();
        }
        const struct timespec pause_ns{0, 50000};
        for (uint32_t i = 0; i < kMaxSleepSteps; ++i) {
            if ((ctrl.stream_state.load(std::memory_order_acquire) & kActiveProducersMask) == 0u)
                return was_streaming;
            (void)::nanosleep(&pause_ns, nullptr);
        }
        return was_streaming;
    }

    uint64_t advance_reset_state(uint64_t cursor) noexcept DICTATE_NONBLOCKING {
        SegmentResetState cur = ctrl.reset_state.load(std::memory_order_acquire);
        for (;;) {
            const uint64_t next_cursor =
                (static_cast<uint64_t>(cursor - cur.cursor) < (uint64_t(1) << 63)) ? cursor : cur.cursor;
            const uint64_t next_epoch =
                cur.epoch < std::numeric_limits<uint64_t>::max() ? (cur.epoch + 1u) : cur.epoch;
            const SegmentResetState next{next_epoch, next_cursor};
            if (ctrl.reset_state.compare_exchange_weak(cur, next, std::memory_order_acq_rel,
                                                       std::memory_order_acquire)) {
                return next.epoch;
            }
        }
    }

    void reset_session(bool reserve_audio = false) {
        (void)stop_and_quiesce_producers();
        audio_ring.discard_all();
        audio.reset(SampleWindow::Mode::sliding_window, audio::window_cap_samples);
        if (!reserve_audio)
            audio.shrink_to_fit();
        stream = LiveStream{};
        session_language = Language::detect;
        session_committed.clear();
        session_committed_confs.clear();
        telemetry.latest_rms.store(0.f, std::memory_order_relaxed);
        telemetry.stream_dropped_samples.store(0u, std::memory_order_release);
        last_encoder_ms = 0.0;
        last_decoder_ms = 0.0;
        const SegmentResetState st = ctrl.reset_state.load(std::memory_order_acquire);
        active_segment_epoch = st.epoch;
    }

    void apply_pending_segment_reset(bool allow_while_stopping = false) {
        for (;;) {
            const SegmentResetState rs = ctrl.reset_state.load(std::memory_order_acquire);
            if (rs.epoch <= active_segment_epoch)
                return;
            const bool is_active = allow_while_stopping || is_streaming();
            if (is_active) {
                const uint64_t ring_r = static_cast<uint64_t>(audio_ring.read_cursor());
                const uint64_t cut = rs.cursor;
                std::vector<float> preserved;
                if (static_cast<uint64_t>(ring_r - cut) < (uint64_t(1) << 63) && cut != ring_r) {
                    // Preserve samples [cut, ring_r) already drained into `audio` before the reset became visible.
                    const uint64_t tail_len = static_cast<uint64_t>(ring_r - cut);
                    const size_t cut_abs =
                        tail_len <= audio.end() ? (audio.end() - static_cast<size_t>(tail_len)) : 0u;
                    preserved = audio.take_from(cut_abs);
                } else {
                    (void)audio_ring.discard_up_to(static_cast<size_t>(cut));
                }
                audio.reset(SampleWindow::Mode::sliding_window, audio::window_cap_samples);
                if (!preserved.empty()) {
                    size_t kept = 0;
                    audio.append_sanitized(preserved.data(), preserved.size(), kept);
                    double sum_sq = 0.0;
                    for (size_t i = 0; i < kept; ++i)
                        sum_sq += double(preserved[i]) * double(preserved[i]);
                    telemetry.latest_rms.store(kept ? float(std::sqrt(sum_sq / double(kept))) : 0.f,
                                               std::memory_order_relaxed);
                } else {
                    telemetry.latest_rms.store(0.f, std::memory_order_relaxed);
                }
                stream = LiveStream{};
                session_committed.clear();
                session_committed_confs.clear();
            }
            active_segment_epoch = rs.epoch;
        }
    }

    void drain_coherent() {
        for (;;) {
            apply_pending_segment_reset();
            if (!is_streaming())
                return;
            const size_t high_water = audio_ring.write_cursor();
            const SegmentResetState rs = ctrl.reset_state.load(std::memory_order_acquire);
            if (rs.epoch > active_segment_epoch)
                continue;
            (void)audio_ring.drain_up_to(audio, high_water);
            if (ctrl.reset_state.load(std::memory_order_acquire).epoch > active_segment_epoch) {
                apply_pending_segment_reset();
                continue;
            }
            return;
        }
    }

    void append_committed(const std::string &newly_typed, const std::vector<Word> &words,
                          size_t range_begin = 0, size_t range_end = 0) {
        if (newly_typed.empty())
            return;
        const bool glue = newly_typed.front() != ' ' && !session_committed_confs.empty();
        const auto parts = split_words(newly_typed);
        const size_t first_part = (glue && !parts.empty()) ? 1u : 0u;
        const size_t n_new = parts.size() - first_part;
        size_t search_from = 0;
        size_t search_end = words.size();
        if (range_begin < range_end && range_end <= words.size()) {
            search_from = range_begin;
            search_end = range_end;
        } else if (n_new > 0 && n_new <= words.size()) {
            // Settled/cached tail commit: match from the tail (rightmost contiguous sequence) so earlier
            // repeated words ("the", "and") never steal confidence from the newly committed tail.
            auto matches_at = [&](size_t off) {
                for (size_t i = 0; i < n_new; ++i) {
                    if (!same_word(parts[first_part + i], words[off + i].text))
                        return false;
                }
                return true;
            };
            bool found = false;
            for (size_t off = words.size() - n_new + 1; off-- > 0;) {
                if (matches_at(off)) {
                    search_from = off;
                    search_end = off + n_new;
                    found = true;
                    break;
                }
            }
            if (!found)
                search_from = words.size() - n_new;
        }
        for (size_t idx = first_part; idx < parts.size(); ++idx) {
            float conf = 1.f;
            for (size_t k = search_from; k < search_end; ++k) {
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
        SnapshotGuard guard;
        guard.snap.committed_text = dup_cstr(session_committed);
        guard.snap.tentative_text = dup_cstr(finished ? std::string_view{} : std::string_view(stream.hud_pending()));
        guard.snap.committed_confidences = dup_floats(session_committed_confs);
        guard.snap.committed_confidence_count = session_committed_confs.size();

        if (!finished) {
            const auto hud = stream.hud_snapshot(0);
            std::vector<float> tent;
            tent.reserve(hud.words.size());
            for (const auto &hw : hud.words) {
                if (hw.pending)
                    tent.push_back(std::clamp(hw.confidence, 0.f, 1.f));
            }
            guard.snap.tentative_confidences = dup_floats(tent);
            guard.snap.tentative_confidence_count = tent.size();
        }
        guard.snap.rms_level = rms;
        guard.snap.last_encoder_ms = ran_inference ? last_encoder_ms : 0.0;
        guard.snap.last_decoder_ms = ran_inference ? last_decoder_ms : 0.0;
        guard.snap.recorded_audio_sec = audio_sec;
        guard.snap.is_finished = finished;
        guard.snap.did_run_inference = ran_inference;
        guard.snap.segment_epoch = active_segment_epoch;
        const auto ph = stream.phase();
        guard.snap.is_active_speech = (!finished && ph == LiveStream::Phase::speech);
        write_str(guard.snap.phase_name, sizeof(guard.snap.phase_name), finished ? "idle" : phase_cstr(ph));
        write_str(guard.snap.error_message, sizeof(guard.snap.error_message), err);
        guard.snap.dropped_samples = telemetry.stream_dropped_samples.load(std::memory_order_acquire);

        dictate_poll_snapshot_free(&out);
        out = guard.release();
    }
};
static_assert(alignof(dictate_engine_c) >= 128,
              "dictate_engine_c must align to 128 B Apple Silicon cache lines");
static_assert(offsetof(dictate_engine_c, telemetry) - offsetof(dictate_engine_c, ctrl) >= 128,
              "dictate_engine_c::telemetry must not share a 128 B cache line with ctrl");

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
    if (uint64_t(hop_samples) > dictate_poll_gate_c::kSamplesMask)
        return nullptr;
    try {
        auto g = std::make_unique<dictate_poll_gate_c>();
        g->core.hop_samples = hop_samples > 1 ? uint64_t(hop_samples) : 1;
        return g.release();
    } catch (...) {
        return nullptr;
    }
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
        const uint64_t accepted = std::min(add, dictate_poll_gate_c::kSamplesMask - samples);
        const uint64_t next_samples = samples + accepted;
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

uint64_t dictate_poll_gate_closed_discarded(const dictate_poll_gate_c *gate) DICTATE_NONBLOCKING {
    if (!gate)
        return 0u;
    return gate->consumer.closed_discarded_samples.load(std::memory_order_relaxed);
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
            gate->consumer.closed_discarded_samples.fetch_add(unconsumed, std::memory_order_relaxed);
    }
}

dictate_speech_ring_c *dictate_speech_ring_create(void) {
    try {
        return std::make_unique<dictate_speech_ring_c>().release();
    } catch (...) {
        return nullptr;
    }
}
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
    try {
        auto e = std::make_unique<dictate_engine_c>();
        e->reset_session();
        return e.release();
    } catch (...) {
        return nullptr;
    }
}

void dictate_engine_destroy(dictate_engine_c *engine) {
    if (!engine)
        return;
    try {
        dictate_engine_unload(engine);
        delete engine;
    } catch (...) {
    }
}

bool dictate_engine_trim_scratch(dictate_engine_c *engine) {
    if (!engine)
        return false;
    if (engine->ctrl.stream_state.load(std::memory_order_acquire) != 0u)
        return false;
    TrimGuard trim_guard(engine->ctrl.busy_state);
    if (!trim_guard.acquired())
        return false;
    if (engine->ctrl.stream_state.load(std::memory_order_acquire) != 0u)
        return false;
    try {
        if (engine->model && engine->model->transcriber)
            engine->model->transcriber->trim_idle_scratch();
        engine->audio.shrink_to_fit();
        engine->stream = LiveStream{};
        std::string().swap(engine->session_committed);
        std::vector<float>().swap(engine->session_committed_confs);
        release_malloc_pages();
        return true;
    } catch (...) {
        return false;
    }
}

bool dictate_engine_is_model_loaded(const dictate_engine_c *engine) DICTATE_NONBLOCKING {
    return engine && engine->ctrl.model_loaded.load(std::memory_order_acquire);
}

bool dictate_engine_has_native_clean_punctuation(const dictate_engine_c *engine) DICTATE_NONBLOCKING {
    return engine && engine->ctrl.has_native_clean_punct.load(std::memory_order_acquire);
}

bool dictate_engine_is_streaming(const dictate_engine_c *engine) DICTATE_NONBLOCKING {
    return engine && engine->is_streaming();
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

uint64_t dictate_engine_stream_dropped_samples(const dictate_engine_c *engine) DICTATE_NONBLOCKING {
    return engine ? engine->telemetry.stream_dropped_samples.load(std::memory_order_acquire) : 0u;
}

uint64_t dictate_engine_current_segment_epoch(const dictate_engine_c *engine) DICTATE_NONBLOCKING {
    return engine ? engine->ctrl.reset_state.load(std::memory_order_acquire).epoch : 0u;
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

        auto loaded = std::make_unique<dictate_loaded_model_c>();
        loaded->transcriber = std::move(tr);
        loaded->loaded_dir = inspected->bundle_dir;
        loaded->loaded_precision = prec;
        loaded->loaded_family = inspected->family;
        loaded->loaded_has_shared = inspected->has_shared_encoder;

        if (out_info) {
            dictate_load_info_c info_tmp{};
            write_str(info_tmp.resolved_directory, sizeof(info_tmp.resolved_directory), inspected->bundle_dir);
            write_str(info_tmp.precision_name, sizeof(info_tmp.precision_name), precision_str(prec));
            write_str(info_tmp.model_family, sizeof(info_tmp.model_family), model_family_name(inspected->family));
            info_tmp.load_ms = load_ms;
            info_tmp.prepare_ms = prep_ms;
            info_tmp.has_shared_encoder = inspected->has_shared_encoder;
            info_tmp.has_t32_bucket = allow_dual_buckets && inspected->has_t32_bucket && !inspected->has_shared_encoder;
            info_tmp.has_t112_bucket = !inspected->has_shared_encoder && inspected->has_t112_bucket;
            info_tmp.stage_count = inspected->stage_count;
            *out_info = info_tmp;
        }
        release_malloc_pages();
        return loaded.release();
    } catch (const std::exception &e) {
        release_malloc_pages();
        return fail(5, e.what());
    } catch (...) {
        release_malloc_pages();
        return fail(5, "Unknown C++ exception loading CoreML model.");
    }
}

void dictate_model_destroy(dictate_loaded_model_c *model) {
    if (!model)
        return;
    try {
        delete model;
        release_malloc_pages();
    } catch (...) {
    }
}

dictate_loaded_model_c *dictate_engine_exchange_model(dictate_engine_c *engine, dictate_loaded_model_c *new_model,
                                                      char *err_buf, size_t err_cap) {
    if (!engine) {
        write_str(err_buf, err_cap, "Engine handle is null.");
        return new_model;
    }
    BusyOpGuard op_guard(engine->ctrl.busy_state);
    if (!op_guard.acquired()) {
        write_str(err_buf, err_cap, "Engine is busy trimming scratch memory.");
        return new_model;
    }
    try {
        engine->reset_session();
        if (new_model && new_model->transcriber && !engine->vocab_path.empty()) {
            try {
                new_model->transcriber->set_vocab(engine->vocab_path);
            } catch (const std::exception &e) {
                write_str(err_buf, err_cap, e.what());
            } catch (...) {
                write_str(err_buf, err_cap, "Unknown error applying vocabulary.");
            }
        }
        dictate_loaded_model_c *retired = engine->model.release();
        engine->model.reset(new_model);
        const bool loaded = engine->model && engine->model->transcriber != nullptr;
        engine->ctrl.has_native_clean_punct.store(
            loaded && engine->model->transcriber->has_native_clean_punctuation(), std::memory_order_release);
        engine->ctrl.model_loaded.store(loaded, std::memory_order_release);
        return retired;
    } catch (const std::exception &e) {
        write_str(err_buf, err_cap, e.what());
        return new_model;
    } catch (...) {
        write_str(err_buf, err_cap, "Unknown error exchanging model.");
        return new_model;
    }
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
    BusyOpGuard op_guard(engine->ctrl.busy_state);
    if (!op_guard.acquired()) {
        write_str(err_buf, err_cap, "Engine is busy trimming scratch memory.");
        return 5;
    }
    try {
        dictate_engine_unload(engine);
        int err_code = 0;
        dictate_loaded_model_c *loaded =
            dictate_model_load(directory, precision, allow_dual_buckets, out_info, err_buf, err_cap, &err_code);
        if (!loaded)
            return err_code != 0 ? err_code : 5;
        dictate_loaded_model_c *retired = dictate_engine_exchange_model(engine, loaded, err_buf, err_cap);
        dictate_model_destroy(retired);
        return 0;
    } catch (const std::exception &e) {
        write_str(err_buf, err_cap, e.what());
        return 5;
    } catch (...) {
        write_str(err_buf, err_cap, "Unknown error loading model.");
        return 5;
    }
}

void dictate_engine_unload(dictate_engine_c *engine) {
    if (!engine)
        return;
    try {
        dictate_loaded_model_c *retired = dictate_engine_exchange_model(engine, nullptr, nullptr, 0);
        dictate_model_destroy(retired);
    } catch (...) {
    }
}

int dictate_engine_set_vocab(dictate_engine_c *engine, const char *vocab_path, char *err_buf, size_t err_cap) {
    if (!engine) {
        write_str(err_buf, err_cap, "Engine handle is null.");
        return 6;
    }
    BusyOpGuard op_guard(engine->ctrl.busy_state);
    if (!op_guard.acquired()) {
        write_str(err_buf, err_cap, "Engine is busy trimming scratch memory.");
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
    } catch (...) {
        write_str(err_buf, err_cap, "Unknown error setting vocabulary.");
        return 6;
    }
}

int dictate_engine_start_stream(dictate_engine_c *engine, const char *language_code, bool clean_mode, char *err_buf,
                                size_t err_cap) {
    if (!engine) {
        write_str(err_buf, err_cap, "No model loaded. Import or sync a CoreML model folder first.");
        return 10;
    }
    BusyOpGuard op_guard(engine->ctrl.busy_state);
    if (!op_guard.acquired()) {
        write_str(err_buf, err_cap, "Engine is busy trimming scratch memory.");
        return 10;
    }
    if (!engine->model || !engine->model->transcriber) {
        write_str(err_buf, err_cap, "No model loaded. Import or sync a CoreML model folder first.");
        return 10;
    }
    try {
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
        engine->reset_session(/*reserve_audio=*/true);
        const uint64_t next_epoch =
            engine->advance_reset_state(static_cast<uint64_t>(engine->audio_ring.write_cursor()));
        engine->active_segment_epoch = next_epoch;
        engine->model->transcriber->set_active_languages(active_mask);
        engine->model->transcriber->set_clean_mode(clean_mode);
        engine->session_language = active_mask.primary_or_detect();
        engine->ctrl.stream_state.fetch_or(dictate_engine_c::kStreamingBit, std::memory_order_release);
        return 0;
    } catch (const std::exception &e) {
        (void)engine->stop_and_quiesce_producers();
        write_str(err_buf, err_cap, e.what());
        return 10;
    } catch (...) {
        (void)engine->stop_and_quiesce_producers();
        write_str(err_buf, err_cap, "Unknown error starting stream.");
        return 10;
    }
}

size_t dictate_engine_push_audio_checked(dictate_engine_c *engine, const float *samples, size_t count,
                                         float precomputed_rms) DICTATE_NONBLOCKING {
    if (!engine || !samples || count == 0)
        return 0;
    if ((engine->ctrl.stream_state.load(std::memory_order_acquire) & dictate_engine_c::kStreamingBit) == 0u)
        return 0;
    const uint64_t prev = engine->ctrl.stream_state.fetch_add(1u, std::memory_order_acq_rel);
    if ((prev & dictate_engine_c::kStreamingBit) == 0u) {
        engine->ctrl.stream_state.fetch_sub(1u, std::memory_order_release);
        return 0;
    }
    const size_t kept = engine->audio_ring.push_sanitized(samples, count);
    if (kept < count) {
        engine->telemetry.stream_dropped_samples.fetch_add(uint64_t(count - kept), std::memory_order_relaxed);
    }
    if (kept > 0) {
        if (precomputed_rms >= 0.f && detail::is_finite_f32(precomputed_rms) && kept == count) {
            engine->telemetry.latest_rms.store(precomputed_rms, std::memory_order_relaxed);
        } else {
            double sum_sq = 0.0;
            for (size_t i = 0; i < kept; ++i) {
                const float s = detail::sanitize_unit_f32(samples[i]);
                sum_sq += double(s) * double(s);
            }
            engine->telemetry.latest_rms.store(float(__builtin_sqrt(sum_sq / double(kept))),
                                               std::memory_order_relaxed);
        }
    }
    engine->ctrl.stream_state.fetch_sub(1u, std::memory_order_release);
    return kept;
}

void dictate_engine_push_audio(dictate_engine_c *engine, const float *samples, size_t count,
                               float precomputed_rms) DICTATE_NONBLOCKING {
    (void)dictate_engine_push_audio_checked(engine, samples, count, precomputed_rms);
}

void dictate_engine_poll_stream(dictate_engine_c *engine, dictate_poll_snapshot_c *out_snapshot) {
    if (!out_snapshot)
        return;
    *out_snapshot = {};
    if (!engine)
        return;
    BusyOpGuard op_guard(engine->ctrl.busy_state);
    if (!op_guard.acquired()) {
        out_snapshot->segment_epoch = engine->ctrl.reset_state.load(std::memory_order_acquire).epoch;
        out_snapshot->dropped_samples = engine->telemetry.stream_dropped_samples.load(std::memory_order_acquire);
        write_str(out_snapshot->phase_name, sizeof(out_snapshot->phase_name), "idle");
        write_str(out_snapshot->error_message, sizeof(out_snapshot->error_message),
                  "Engine is busy trimming scratch memory.");
        return;
    }
    try {
        engine->drain_coherent();
        const bool active = engine->is_streaming();
        const size_t total_samples = engine->audio.end();
        const double audio_sec = double(total_samples) / double(audio::sample_rate);
        if (!active || !engine->model || !engine->model->transcriber) {
            engine->fill_snapshot(*out_snapshot, /*finished=*/true, /*ran_inference=*/false, 0.f, audio_sec, {});
            return;
        }
        Transcriber *tr = engine->model->transcriber.get();
        engine->audio.discard_before(engine->stream.offset());
        const SampleWindow::AudioView view = engine->audio.view_from(engine->stream.offset());
        const float rms = engine->telemetry.latest_rms.load(std::memory_order_relaxed);
        const std::vector<Word> cached_words = engine->stream.last_hypothesis();
        try {
            bool ran = false;
            const auto step = engine->stream.step(
                view.data, view.size,
                [engine, tr, &ran](const float *samples, size_t n, LiveStream::Pass) -> std::vector<Word> {
                    ran = true;
                    auto words = tr->words(samples, n, engine->session_language);
                    const auto &tm = tr->timing();
                    engine->last_encoder_ms = tm.encoder_ms;
                    engine->last_decoder_ms = tm.decoder_ms;
                    return words;
                });
            engine->audio.discard_before(engine->stream.offset());
            if (!step.settled.empty())
                engine->append_committed(step.settled, cached_words);
            if (!step.typed.empty()) {
                const auto &src = step.words.empty() ? engine->stream.last_hypothesis() : step.words;
                engine->append_committed(step.typed, src, step.typed_word_begin, step.typed_word_end);
            }
            engine->fill_snapshot(*out_snapshot, /*finished=*/false, ran, rms, audio_sec, {});
        } catch (const std::exception &e) {
            engine->fill_snapshot(*out_snapshot, /*finished=*/false, false, rms, audio_sec, e.what());
        } catch (...) {
            engine->fill_snapshot(*out_snapshot, /*finished=*/false, false, rms, audio_sec,
                                  "Unknown error polling stream.");
        }
    } catch (const std::exception &e) {
        dictate_poll_snapshot_free(out_snapshot);
        out_snapshot->segment_epoch = engine->active_segment_epoch;
        out_snapshot->dropped_samples = engine->telemetry.stream_dropped_samples.load(std::memory_order_acquire);
        write_str(out_snapshot->phase_name, sizeof(out_snapshot->phase_name), "idle");
        write_str(out_snapshot->error_message, sizeof(out_snapshot->error_message), e.what());
    } catch (...) {
        dictate_poll_snapshot_free(out_snapshot);
        out_snapshot->segment_epoch = engine->active_segment_epoch;
        out_snapshot->dropped_samples = engine->telemetry.stream_dropped_samples.load(std::memory_order_acquire);
        write_str(out_snapshot->phase_name, sizeof(out_snapshot->phase_name), "idle");
        write_str(out_snapshot->error_message, sizeof(out_snapshot->error_message),
                  "Internal error polling stream.");
    }
}

void dictate_engine_stop_stream(dictate_engine_c *engine, dictate_poll_snapshot_c *out_snapshot) {
    if (!out_snapshot)
        return;
    *out_snapshot = {};
    if (!engine)
        return;
    BusyOpGuard op_guard(engine->ctrl.busy_state);
    if (!op_guard.acquired()) {
        out_snapshot->is_finished = true;
        out_snapshot->segment_epoch = engine->ctrl.reset_state.load(std::memory_order_acquire).epoch;
        out_snapshot->dropped_samples = engine->telemetry.stream_dropped_samples.load(std::memory_order_acquire);
        write_str(out_snapshot->phase_name, sizeof(out_snapshot->phase_name), "idle");
        write_str(out_snapshot->error_message, sizeof(out_snapshot->error_message),
                  "Engine is busy trimming scratch memory.");
        return;
    }
    try {
        const bool was_streaming = engine->stop_and_quiesce_producers();
        engine->telemetry.latest_rms.store(0.f, std::memory_order_relaxed);
        if (was_streaming)
            (void)engine->audio_ring.drain(engine->audio);
        engine->apply_pending_segment_reset(/*allow_while_stopping=*/was_streaming);
        const size_t total_samples = engine->audio.end();
        const double audio_sec = double(total_samples) / double(audio::sample_rate);
        // take_from() transfers the window without re-reserving while idle (start_stream() reserves again).
        const std::vector<float> tail = engine->audio.take_from(engine->stream.offset());
        engine->audio_ring.discard_all();

        const std::vector<Word> cached_words = engine->stream.last_hypothesis();
        bool ran_final = false;
        std::string err_msg;
        try {
            const auto step = engine->stream.finish_with(
                tail.data(), tail.size(),
                [engine, &ran_final](const float *samples, size_t n, LiveStream::Pass) -> std::vector<Word> {
                    if (!engine->model || !engine->model->transcriber)
                        return {};
                    Transcriber *tr = engine->model->transcriber.get();
                    ran_final = true;
                    auto words = tr->words(samples, n, engine->session_language);
                    const auto &tm = tr->timing();
                    engine->last_encoder_ms = tm.encoder_ms;
                    engine->last_decoder_ms = tm.decoder_ms;
                    return words;
                });
            if (!step.words.empty() && step.typed_word_end > step.typed_word_begin) {
                engine->append_committed(step.text(), step.words, step.typed_word_begin, step.typed_word_end);
            } else {
                const auto &src = step.words.empty() ? cached_words : step.words;
                engine->append_committed(step.text(), src);
            }
        } catch (const std::exception &e) {
            err_msg = e.what();
            engine->append_committed(engine->stream.finish(), cached_words);
        } catch (...) {
            err_msg = "Unknown error finalizing stream.";
            engine->append_committed(engine->stream.finish(), cached_words);
        }
        engine->fill_snapshot(*out_snapshot, /*finished=*/true, ran_final, 0.f, audio_sec, err_msg);
    } catch (const std::exception &e) {
        dictate_poll_snapshot_free(out_snapshot);
        out_snapshot->is_finished = true;
        out_snapshot->segment_epoch = engine->active_segment_epoch;
        out_snapshot->dropped_samples = engine->telemetry.stream_dropped_samples.load(std::memory_order_acquire);
        write_str(out_snapshot->phase_name, sizeof(out_snapshot->phase_name), "idle");
        write_str(out_snapshot->error_message, sizeof(out_snapshot->error_message), e.what());
    } catch (...) {
        dictate_poll_snapshot_free(out_snapshot);
        out_snapshot->is_finished = true;
        out_snapshot->segment_epoch = engine->active_segment_epoch;
        out_snapshot->dropped_samples = engine->telemetry.stream_dropped_samples.load(std::memory_order_acquire);
        write_str(out_snapshot->phase_name, sizeof(out_snapshot->phase_name), "idle");
        write_str(out_snapshot->error_message, sizeof(out_snapshot->error_message),
                  "Internal error stopping stream.");
    }
}

void dictate_engine_abort_stream(dictate_engine_c *engine) {
    if (!engine)
        return;
    BusyOpGuard op_guard(engine->ctrl.busy_state);
    if (!op_guard.acquired())
        return;
    try {
        engine->reset_session();
    } catch (...) {
        (void)engine->stop_and_quiesce_producers();
    }
}

uint64_t dictate_reset_segment(dictate_engine_c *engine) DICTATE_NONBLOCKING {
    if (!engine)
        return 0u;
    SegmentResetState cur = engine->ctrl.reset_state.load(std::memory_order_acquire);
    for (;;) {
        const uint64_t now_cursor = static_cast<uint64_t>(engine->audio_ring.write_cursor());
        const uint64_t next_cursor =
            (static_cast<uint64_t>(now_cursor - cur.cursor) < (uint64_t(1) << 63)) ? now_cursor : cur.cursor;
        const uint64_t next_epoch =
            cur.epoch < std::numeric_limits<uint64_t>::max() ? (cur.epoch + 1u) : cur.epoch;
        const SegmentResetState next{next_epoch, next_cursor};
        if (engine->ctrl.reset_state.compare_exchange_weak(cur, next, std::memory_order_acq_rel,
                                                           std::memory_order_acquire)) {
            return next.epoch;
        }
    }
}

void dictate_engine_apply_pending_segment_reset(dictate_engine_c *engine) {
    if (!engine)
        return;
    BusyOpGuard op_guard(engine->ctrl.busy_state);
    if (!op_guard.acquired())
        return;
    try {
        engine->apply_pending_segment_reset();
    } catch (...) {
    }
}

void dictate_engine_reset_segment(dictate_engine_c *engine, size_t target_write_cursor) {
    if (!engine)
        return;
    BusyOpGuard op_guard(engine->ctrl.busy_state);
    if (!op_guard.acquired())
        return;
    try {
        if (!engine->is_streaming())
            return;
        const uint64_t now_cursor = static_cast<uint64_t>(engine->audio_ring.write_cursor());
        const uint64_t req_cursor = static_cast<uint64_t>(target_write_cursor);
        // Never allow a future cursor to pin reset_state.cursor ahead of written audio.
        const uint64_t clamped_cursor = std::min(req_cursor, now_cursor);
        (void)engine->advance_reset_state(clamped_cursor);
        engine->apply_pending_segment_reset();
    } catch (...) {
    }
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
    if (!engine) {
        write_str(err_buf, err_cap, "No model loaded. Import or sync a CoreML model folder first.");
        return 21;
    }
    BusyOpGuard op_guard(engine->ctrl.busy_state);
    if (!op_guard.acquired()) {
        write_str(err_buf, err_cap, "Engine is busy trimming scratch memory.");
        return 22;
    }
    if (!engine->model || !engine->model->transcriber) {
        write_str(err_buf, err_cap, "No model loaded. Import or sync a CoreML model folder first.");
        return 21;
    }
    try {
        Transcriber *tr = engine->model->transcriber.get();
        const auto samples = read_wav(wav_path);
        const double dur_sec = double(samples.size()) / double(audio::sample_rate);
        const std::string text = (*tr)(samples, Language::detect);
        const auto &tm = tr->timing();
        const double total_ms =
            tm.elapsed_ms > 0.0 ? tm.elapsed_ms : (tm.frontend_ms + tm.encoder_ms + tm.decoder_ms);
        const double rtf = dur_sec > 0.0 ? (total_ms / 1000.0) / dur_sec : 0.0;
        engine->last_encoder_ms = tm.encoder_ms;
        engine->last_decoder_ms = tm.decoder_ms;

        if (out_result) {
            std::unique_ptr<char, decltype(&std::free)> owned_text(dup_cstr(text), &std::free);
            out_result->text = owned_text.release();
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
        if (out_result)
            dictate_batch_result_free(out_result);
        write_str(err_buf, err_cap, e.what());
        return 22;
    } catch (...) {
        if (out_result)
            dictate_batch_result_free(out_result);
        write_str(err_buf, err_cap, "Unknown error transcribing WAV.");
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
    try {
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
    } catch (...) {
        release_malloc_pages();
        if (out_stats) {
            out_stats->available = false;
            write_str(out_stats->error_message, sizeof(out_stats->error_message),
                      "Unknown error inspecting CoreML plan.");
        }
        return 0;
    }
}

bool dictate_is_safe_manifest_rel_path(const char *rel_path) {
    try {
        return rel_path && is_safe_manifest_rel_path(std::string_view(rel_path));
    } catch (...) {
        return false;
    }
}

bool dictate_is_valid_sha256_hex(const char *hex) {
    try {
        return hex && is_valid_sha256_hex(std::string_view(hex));
    } catch (...) {
        return false;
    }
}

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
        ManifestGuard guard;
        const BundleManifest parsed = parse_bundle_manifest(std::string_view(json_utf8, json_len));
        populate_parsed_manifest(guard.manifest, parsed);
        *out_manifest = guard.release();
        return DICTATE_MANIFEST_OK;
    } catch (const std::exception &e) {
        dictate_bundle_manifest_free(out_manifest);
        const std::string_view msg(e.what());
        write_str(err_buf, err_cap, msg);
        if (msg.find("unsafe file path") != std::string_view::npos)
            return DICTATE_MANIFEST_ERR_UNSAFE_PATH;
        return DICTATE_MANIFEST_ERR_INVALID;
    } catch (...) {
        dictate_bundle_manifest_free(out_manifest);
        write_str(err_buf, err_cap, "Unknown manifest parse error.");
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
        ManifestGuard guard;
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

        guard.manifest.has_bundle_info = true;
        write_str(guard.manifest.resolved_directory, sizeof(guard.manifest.resolved_directory),
                  inspected->bundle_dir);
        write_str(guard.manifest.head_path, sizeof(guard.manifest.head_path), inspected->head_path);
        write_str(guard.manifest.vocab_path, sizeof(guard.manifest.vocab_path), inspected->vocab_path);
        write_str(guard.manifest.model_family, sizeof(guard.manifest.model_family),
                  model_family_name(inspected->family));
        write_str(guard.manifest.layout_name, sizeof(guard.manifest.layout_name),
                  encoder_layout_name(inspected->layout));
        guard.manifest.has_shared_encoder = inspected->has_shared_encoder;
        guard.manifest.has_t32_bucket = inspected->has_t32_bucket;
        guard.manifest.has_t112_bucket = inspected->has_t112_bucket;
        guard.manifest.stage_count = inspected->stage_count;
        guard.manifest.from_manifest = inspected->from_manifest;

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
                            populate_parsed_manifest(guard.manifest, parsed);
                        } catch (const std::exception &e) {
                            const std::string_view msg(e.what());
                            if (msg.find("unsafe file path") != std::string_view::npos) {
                                write_str(err_buf, err_cap, msg);
                                return DICTATE_MANIFEST_ERR_UNSAFE_PATH;
                            }
                            /* Lightweight pre-v1 manifests (without full 'files' table) still expose has_bundle_info. */
                        } catch (...) {
                            /* Keep lightweight bundle metadata even if optional manifest parse fails unexpectedly. */
                        }
                    }
                }
            }
        }
        *out_manifest = guard.release();
        return DICTATE_MANIFEST_OK;
    } catch (const std::exception &e) {
        dictate_bundle_manifest_free(out_manifest);
        write_str(err_buf, err_cap, e.what());
        return DICTATE_MANIFEST_ERR_INVALID;
    } catch (...) {
        dictate_bundle_manifest_free(out_manifest);
        write_str(err_buf, err_cap, "Unknown error inspecting bundle manifest.");
        return DICTATE_MANIFEST_ERR_INVALID;
    }
}

void dictate_visit_stale_ios_entries(const char *bundle_dir, dictate_entry_visitor_fn visitor, void *ctx) {
    if (!bundle_dir || !*bundle_dir || !visitor)
        return;
    try {
        for (const auto &entry : stale_ios_bundle_entries(bundle_dir)) {
            visitor(entry.c_str(), ctx);
        }
    } catch (...) {
    }
}

dictate_diag_trace_c *dictate_diag_trace_create(void) {
    try {
        return std::make_unique<dictate_diag_trace_c>().release();
    } catch (...) {
        return nullptr;
    }
}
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

dictate_voice_cmd_c *dictate_voice_cmd_create(void) {
    try {
        return std::make_unique<dictate_voice_cmd_c>().release();
    } catch (...) {
        return nullptr;
    }
}
void dictate_voice_cmd_destroy(dictate_voice_cmd_c *proc) { delete proc; }

void dictate_voice_cmd_reset(dictate_voice_cmd_c *proc) {
    if (!proc)
        return;
    try {
        proc->processor.reset();
    } catch (...) {
    }
}

void dictate_voice_cmd_process(dictate_voice_cmd_c *proc, const char *utf8_text, bool enabled,
                               dictate_voice_edit_c *out_edit) {
    if (!out_edit)
        return;
    *out_edit = {};
    if (!proc || !utf8_text)
        return;
    try {
        VoiceEditGuard guard;
        const VoiceEditAction act = proc->processor.process(utf8_text, enabled);
        guard.edit.erase_utf8_chars = act.erase_utf8_chars;
        guard.edit.erase_utf16_units = act.erase_utf16_units;
        guard.edit.insert_text = dup_cstr(act.insert_text);
        guard.edit.command = to_c_voice_cmd_kind(act.command);
        *out_edit = guard.release();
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

namespace dictate::detail {
::dictate_loaded_model_c *create_test_loaded_model(std::unique_ptr<Transcriber> tr) {
    auto loaded = std::make_unique<::dictate_loaded_model_c>();
    loaded->transcriber = std::move(tr);
    loaded->loaded_dir = "test_model";
    loaded->loaded_precision = Precision::q8;
    loaded->loaded_family = ModelFamily::cohere;
    loaded->loaded_has_shared = false;
    return loaded.release();
}
} // namespace dictate::detail
