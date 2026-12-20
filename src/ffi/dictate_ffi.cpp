#include "ffi/dictate_ffi.h"

#include "asr/bundle_manifest.hpp"
#include "asr/cohere/cohere_coreml.hpp"
#include "asr/transcriber.hpp"
#include "core/audio_io.hpp"
#include "core/diag_trace.hpp"
#include "core/sample_window.hpp"
#include "core/spsc_queue.hpp"
#include "core/stream.hpp"
#include "core/transcript.hpp"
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

// Hourglass C++ -> C99 exception barriers: translate C++ exceptions into C status codes, null pointers, or no-ops.
template <typename Fn>
int ffi_try_code(char *err_buf, size_t err_cap, int err_code, std::string_view unknown_msg, Fn &&fn) noexcept {
    try {
        return fn();
    } catch (const std::exception &e) {
        write_str(err_buf, err_cap, e.what());
        return err_code;
    } catch (...) {
        write_str(err_buf, err_cap, unknown_msg);
        return err_code;
    }
}

template <typename T, typename Fn>
T *ffi_try_alloc(Fn &&fn) noexcept {
    try {
        return fn();
    } catch (...) {
        return nullptr;
    }
}

template <typename Fn>
void ffi_try_ignore(Fn &&fn) noexcept {
    try {
        fn();
    } catch (...) {
    }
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

char *dup_joined_words(const std::vector<std::string> &words) {
    size_t total = 0;
    bool has_bytes = false;
    for (const auto &w : words) {
        const size_t sep = has_bytes ? 1u : 0u;
        if (w.size() > std::numeric_limits<size_t>::max() - 1u - sep - total)
            throw std::bad_alloc();
        total += sep + w.size();
        has_bytes = has_bytes || !w.empty();
    }
    char *p = static_cast<char *>(std::malloc(total + 1u));
    if (!p)
        throw std::bad_alloc();
    char *dst = p;
    bool wrote_bytes = false;
    for (const auto &w : words) {
        if (wrote_bytes)
            *dst++ = ' ';
        if (!w.empty()) {
            std::memcpy(dst, w.data(), w.size());
            dst += w.size();
            wrote_bytes = true;
        }
    }
    *dst = '\0';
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

// Steady-state 2nd-order 80 Hz Butterworth high-pass coefficients (Q = 1/sqrt(2), fs = 16 kHz, transposed DF-II),
// bit-identical to dictate::HighPassFilter::process() once the initial 20 ms (320-sample) fade-in completes.
struct FfiHpfBiquad {
    double b0, b1, b2, a1, a2;
};
constexpr double ffi_ct_cos(double x) noexcept {
    const double x2 = x * x;
    return 1.0 - x2 * (1.0 / 2.0 - x2 * (1.0 / 24.0 - x2 * (1.0 / 720.0 - x2 * (1.0 / 40320.0 - x2 / 3628800.0))));
}
constexpr double ffi_ct_sin(double x) noexcept {
    const double x2 = x * x;
    return x * (1.0 - x2 * (1.0 / 6.0 - x2 * (1.0 / 120.0 - x2 * (1.0 / 5040.0 - x2 * (1.0 / 362880.0 - x2 / 39916800.0)))));
}
constexpr double ffi_ct_sqrt(double v) noexcept {
    double x = v;
    for (int i = 0; i < 16; ++i)
        x = 0.5 * (x + v / x);
    return x;
}
constexpr FfiHpfBiquad make_ffi_hpf_80hz() noexcept {
    constexpr double pi = 3.14159265358979323846;
    constexpr double w0 = 2.0 * pi * 80.0 / double(audio::sample_rate);
    constexpr double cos_w0 = ffi_ct_cos(w0);
    constexpr double alpha = ffi_ct_sin(w0) / ffi_ct_sqrt(2.0);
    constexpr double inv_a0 = 1.0 / (1.0 + alpha);
    constexpr double b0 = 0.5 * (1.0 + cos_w0) * inv_a0;
    return FfiHpfBiquad{b0, -(1.0 + cos_w0) * inv_a0, b0, -2.0 * cos_w0 * inv_a0, (1.0 - alpha) * inv_a0};
}
constexpr FfiHpfBiquad kFfiHpf80Hz = make_ffi_hpf_80hz();
constexpr double ffi_ct_abs(double x) noexcept { return x < 0.0 ? -x : x; }
static_assert(ffi_ct_abs(kFfiHpf80Hz.b0 + kFfiHpf80Hz.b1 + kFfiHpf80Hz.b2) < 1e-15 &&
              ffi_ct_abs((kFfiHpf80Hz.b0 - kFfiHpf80Hz.b1 + kFfiHpf80Hz.b2) /
                             (1.0 - kFfiHpf80Hz.a1 + kFfiHpf80Hz.a2) -
                         1.0) < 1e-14 &&
              ffi_ct_abs(kFfiHpf80Hz.a2) < 1.0 && (1.0 + kFfiHpf80Hz.a1 + kFfiHpf80Hz.a2) > 0.0 &&
              (1.0 - kFfiHpf80Hz.a1 + kFfiHpf80Hz.a2) > 0.0);

constexpr Precision to_precision(dictate_precision_c p) noexcept {
    switch (p) {
    case DICTATE_PRECISION_Q4:
        return Precision::q4;
    }
    return Precision::q4;
}

constexpr dictate_precision_c to_c_precision(Precision p) noexcept {
    switch (p) {
    case Precision::q4:
        return DICTATE_PRECISION_Q4;
    }
    return DICTATE_PRECISION_Q4;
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
    out.precision = to_c_precision(parsed.precision);
    write_str(out.precision_name, sizeof(out.precision_name), precision_name(parsed.precision));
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

constexpr const char *phase_cstr(LiveStream::Phase phase) noexcept {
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
    const fs::path sub = root / coreml_subdir_name(precision);
    for (const fs::path &cand : {sub, root}) {
        if (!fs::is_directory(cand, ec))
            continue;
        if (fs::is_directory(cand / "encoder.mlpackage", ec) ||
            fs::is_directory(cand / "encoder_s0.mlpackage", ec) ||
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

template <typename T, void (*FreeFn)(T *)>
struct CStructGuard {
    T value{};
    ~CStructGuard() { FreeFn(&value); }
    T *operator->() noexcept { return &value; }
    T &operator*() noexcept { return value; }
    T release() noexcept { return std::exchange(value, T{}); }
};

using SnapshotGuard = CStructGuard<dictate_poll_snapshot_c, dictate_poll_snapshot_free>;
using ManifestGuard = CStructGuard<dictate_bundle_manifest_c, dictate_bundle_manifest_free>;
using VoiceEditGuard = CStructGuard<dictate_voice_edit_c, dictate_voice_edit_free>;

static_assert(to_precision(DICTATE_PRECISION_Q4) == Precision::q4 &&
              to_c_precision(Precision::q4) == DICTATE_PRECISION_Q4);
static_assert(std::string_view(phase_cstr(LiveStream::Phase::speech)) == "speech" &&
              to_diag_kind(DICTATE_DIAG_ASR_EVAL) == DiagKind::asr_eval &&
              to_c_voice_cmd_kind(VoiceCommandKind::scratch_that) == DICTATE_VOICE_CMD_SCRATCH_THAT);

// Populates full file/SHA-256 metadata when bundle_manifest.json exists; returns DICTATE_MANIFEST_OK or
// DICTATE_MANIFEST_ERR_UNSAFE_PATH (lightweight pre-v1 manifests without a files table still expose has_bundle_info).
int try_populate_manifest_json(const fs::path &bundle_dir, dictate_bundle_manifest_c &out, char *err_buf,
                               size_t err_cap) {
    constexpr uintmax_t kMaxManifestBytes = 4u * 1024u * 1024u;
    std::error_code ec;
    const fs::path manifest_path = bundle_dir / "bundle_manifest.json";
    if (!fs::is_regular_file(manifest_path, ec))
        return DICTATE_MANIFEST_OK;
    const uintmax_t file_size = fs::file_size(manifest_path, ec);
    if (ec || file_size > kMaxManifestBytes)
        return DICTATE_MANIFEST_OK;
    std::ifstream f(manifest_path, std::ios::binary);
    if (!f)
        return DICTATE_MANIFEST_OK;
    std::string json_text(static_cast<size_t>(file_size), '\0');
    if (file_size > 0 && !f.read(json_text.data(), static_cast<std::streamsize>(file_size)))
        return DICTATE_MANIFEST_OK;
    try {
        populate_parsed_manifest(out, parse_bundle_manifest(json_text));
    } catch (const std::exception &e) {
        const std::string_view msg(e.what());
        if (msg.find("unsafe file path") != std::string_view::npos) {
            write_str(err_buf, err_cap, msg);
            return DICTATE_MANIFEST_ERR_UNSAFE_PATH;
        }
    } catch (...) {
    }
    return DICTATE_MANIFEST_OK;
}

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
    SpscSampleRing ring{};
    alignas(128) std::atomic<float> latest_rms{0.f};
};
static_assert(alignof(dictate_speech_ring_c) >= 128,
              "dictate_speech_ring_c must align to 128 B Apple Silicon cache lines");
static_assert(offsetof(dictate_speech_ring_c, latest_rms) >= sizeof(SpscSampleRing),
              "dictate_speech_ring_c::latest_rms must sit on an isolated 128 B cache line");

struct dictate_loaded_model_c {
    std::unique_ptr<Transcriber> transcriber;
    std::string loaded_dir;
    Precision loaded_precision{Precision::q4};
    ModelFamily loaded_family{ModelFamily::cohere};
    bool loaded_has_shared{false};
};

struct alignas(128) EngineControlLine {
    std::atomic<bool> model_loaded{false};
    std::atomic<bool> has_native_clean_punct{false};
    mutable std::atomic<uint32_t> busy_state{0};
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

    dictate_engine_c() = default;
    explicit dictate_engine_c(size_t initial_cursor) : audio_ring(initial_cursor) {
        ctrl.reset_state.store(SegmentResetState{0u, static_cast<uint64_t>(initial_cursor)},
                               std::memory_order_relaxed);
    }

    struct SessionMetrics {
        double last_encoder_ms{0.0};
        double last_decoder_ms{0.0};
        size_t last_hotword_offset{0};
        uint64_t last_hotword_hits{0};
        uint64_t window_hotword_hits{0};
        uint64_t banked_hotword_hits{0};
        uint64_t stop_reconciled_words{0};
        uint64_t last_draft_offered{0};
        uint64_t last_draft_accepted{0};
        uint64_t stream_draft_offered{0};
        uint64_t stream_draft_accepted{0};
        uint64_t last_valid_frames{0};
        uint64_t last_bucket_frames{0};
        uint64_t stream_valid_frames{0};
        uint64_t stream_bucket_frames{0};
        uint64_t last_generated_tokens{0};
        uint64_t last_decoder_steps{0};
        uint64_t stream_generated_tokens{0};
        uint64_t stream_decoder_steps{0};
        uint64_t last_exact_window_hits{0};
        uint64_t stream_exact_window_hits{0};
        uint64_t stream_cross_kv_reuses{0};
        uint64_t stream_l0_prompt_reuses{0};
    };

    std::unique_ptr<dictate_loaded_model_c> model;
    LiveStream stream;
    SampleWindow audio;
    Language session_language{Language::detect};
    std::string session_committed;
    std::vector<float> session_committed_confs;
    std::vector<float> tent_confs_scratch;
    SessionMetrics metrics{};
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
        if (reserve_audio)
            tent_confs_scratch.clear();
        else
            std::vector<float>().swap(tent_confs_scratch);
        telemetry.latest_rms.store(0.f, std::memory_order_relaxed);
        telemetry.stream_dropped_samples.store(0u, std::memory_order_release);
        metrics = {};
        const SegmentResetState st = ctrl.reset_state.load(std::memory_order_acquire);
        active_segment_epoch = st.epoch;
    }

    void apply_pending_segment_reset(bool allow_while_stopping = false) {
        constexpr int kMaxResetRetries = 4;
        for (int attempt = 0; attempt < kMaxResetRetries; ++attempt) {
            const SegmentResetState rs = ctrl.reset_state.load(std::memory_order_acquire);
            if (rs.epoch <= active_segment_epoch)
                return;
            const bool is_active = allow_while_stopping || is_streaming();
            if (is_active) {
                const uint64_t ring_r = static_cast<uint64_t>(audio_ring.read_cursor());
                const uint64_t cut = rs.cursor;
                std::vector<float> preserved;
                if (static_cast<uint64_t>(ring_r - cut) < (uint64_t(1) << 63) && cut != ring_r) {
                    // Copy only the right-sized [cut_abs, end) tail before audio.reset() reuses audio.samples_ in
                    // place, avoiding take_from()'s full-window memmove and 2x SampleWindow peak allocation spike.
                    const uint64_t tail_len = static_cast<uint64_t>(ring_r - cut);
                    const size_t cut_abs =
                        tail_len <= audio.end() ? (audio.end() - static_cast<size_t>(tail_len)) : 0u;
                    const SampleWindow::AudioView view = audio.view_from(cut_abs);
                    if (view.size > 0)
                        preserved.assign(view.data, view.data + view.size);
                } else {
                    (void)audio_ring.discard_up_to(static_cast<size_t>(cut));
                }
                audio.reset(SampleWindow::Mode::sliding_window, audio::window_cap_samples);
                if (!preserved.empty()) {
                    size_t kept = 0;
                    audio.append_sanitized(preserved.data(), preserved.size(), kept);
                    telemetry.latest_rms.store(detail::rms_unit_f32(preserved.data(), kept),
                                               std::memory_order_relaxed);
                } else {
                    telemetry.latest_rms.store(0.f, std::memory_order_relaxed);
                }
                stream = LiveStream{};
                session_committed.clear();
                session_committed_confs.clear();
                tent_confs_scratch.clear();
                metrics = {};
            }
            active_segment_epoch = rs.epoch;
        }
    }

    void drain_coherent() {
        constexpr int kMaxDrainRetries = 4;
        for (int attempt = 0; attempt < kMaxDrainRetries; ++attempt) {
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
                       std::string_view err) {
        SnapshotGuard guard;
        const auto &pending_words = stream.agreement().pending;
        const bool has_pending = !finished && !pending_words.empty();
        guard->committed_text = dup_cstr(session_committed);
        guard->tentative_text = has_pending ? dup_joined_words(pending_words) : dup_cstr(std::string_view{});
        guard->committed_confidences = dup_floats(session_committed_confs);
        guard->committed_confidence_count = session_committed_confs.size();

        if (has_pending) {
            stream.pending_confidences_into(tent_confs_scratch);
            guard->tentative_confidences = dup_floats(tent_confs_scratch);
            guard->tentative_confidence_count = tent_confs_scratch.size();
        }
        guard->rms_level = rms;
        guard->last_encoder_ms = ran_inference ? metrics.last_encoder_ms : 0.0;
        guard->last_decoder_ms = ran_inference ? metrics.last_decoder_ms : 0.0;
        guard->recorded_audio_sec = audio_sec;
        guard->is_finished = finished;
        guard->did_run_inference = ran_inference;
        guard->segment_epoch = active_segment_epoch;
        const auto ph = stream.phase();
        guard->is_active_speech = (!finished && ph == LiveStream::Phase::speech);
        write_str(guard->phase_name, sizeof(guard->phase_name), finished ? "idle" : phase_cstr(ph));
        write_str(guard->error_message, sizeof(guard->error_message), err);
        guard->dropped_samples = telemetry.stream_dropped_samples.load(std::memory_order_acquire);
        guard->last_hotword_hits = ran_inference ? metrics.last_hotword_hits : 0u;
        guard->stream_hotword_hits = metrics.banked_hotword_hits + metrics.window_hotword_hits;
        guard->stop_reconciled_words = finished ? metrics.stop_reconciled_words : 0u;
        guard->last_draft_offered = ran_inference ? metrics.last_draft_offered : 0u;
        guard->last_draft_accepted = ran_inference ? metrics.last_draft_accepted : 0u;
        guard->stream_draft_offered = metrics.stream_draft_offered;
        guard->stream_draft_accepted = metrics.stream_draft_accepted;
        guard->last_valid_frames = ran_inference ? metrics.last_valid_frames : 0u;
        guard->last_bucket_frames = ran_inference ? metrics.last_bucket_frames : 0u;
        guard->stream_valid_frames = metrics.stream_valid_frames;
        guard->stream_bucket_frames = metrics.stream_bucket_frames;
        guard->last_generated_tokens = ran_inference ? metrics.last_generated_tokens : 0u;
        guard->last_decoder_steps = ran_inference ? metrics.last_decoder_steps : 0u;
        guard->stream_generated_tokens = metrics.stream_generated_tokens;
        guard->stream_decoder_steps = metrics.stream_decoder_steps;
        guard->last_exact_window_hits = ran_inference ? metrics.last_exact_window_hits : 0u;
        guard->stream_exact_window_hits = metrics.stream_exact_window_hits;
        guard->stream_cross_kv_reuses = metrics.stream_cross_kv_reuses;
        guard->stream_l0_prompt_reuses = metrics.stream_l0_prompt_reuses;

        dictate_poll_snapshot_free(&out);
        out = guard.release();
    }

    std::vector<Word> transcribe_pass(const float *samples, size_t n, bool &ran) {
        if (!model || !model->transcriber)
            return {};
        Transcriber *tr = model->transcriber.get();
        ran = true;
        const size_t cur_offset = stream.offset();
        auto words = tr->words(samples, n, session_language);
        const auto &tm = tr->timing();
        metrics.last_encoder_ms = tm.encoder_ms;
        metrics.last_decoder_ms = tm.decoder_ms;
        const uint64_t pass_hits = uint64_t(tm.hotword_hits);
        if (cur_offset > metrics.last_hotword_offset && metrics.window_hotword_hits > pass_hits)
            metrics.banked_hotword_hits += (metrics.window_hotword_hits - pass_hits);
        metrics.last_hotword_offset = cur_offset;
        metrics.window_hotword_hits = pass_hits;
        metrics.last_hotword_hits = pass_hits;
        metrics.last_draft_offered = uint64_t(tm.draft_offered);
        metrics.last_draft_accepted = uint64_t(tm.draft_accepted);
        metrics.stream_draft_offered += metrics.last_draft_offered;
        metrics.stream_draft_accepted += metrics.last_draft_accepted;
        metrics.last_valid_frames = uint64_t(tm.valid_frames);
        metrics.last_bucket_frames = uint64_t(tm.bucket_frames);
        metrics.stream_valid_frames += metrics.last_valid_frames;
        metrics.stream_bucket_frames += metrics.last_bucket_frames;
        metrics.last_generated_tokens = uint64_t(tm.generated_tokens);
        metrics.last_decoder_steps = uint64_t(tm.decoder_steps);
        metrics.stream_generated_tokens += metrics.last_generated_tokens;
        metrics.stream_decoder_steps += metrics.last_decoder_steps;
        metrics.last_exact_window_hits = uint64_t(tm.exact_window_hits);
        metrics.stream_exact_window_hits += metrics.last_exact_window_hits;
        metrics.stream_cross_kv_reuses += uint64_t(tm.cross_kv_reuses);
        metrics.stream_l0_prompt_reuses += uint64_t(tm.l0_prompt_reuses);
        return words;
    }

    void write_error_snapshot(dictate_poll_snapshot_c &out, bool finished, bool use_reset_epoch,
                              std::string_view err) const noexcept {
        dictate_poll_snapshot_free(&out);
        out.is_finished = finished;
        out.segment_epoch =
            use_reset_epoch ? ctrl.reset_state.load(std::memory_order_acquire).epoch : active_segment_epoch;
        out.dropped_samples = telemetry.stream_dropped_samples.load(std::memory_order_acquire);
        write_str(out.phase_name, sizeof(out.phase_name), "idle");
        write_str(out.error_message, sizeof(out.error_message), err);
    }
};

namespace {
template <typename Fn>
void run_snapshot_op(dictate_engine_c *engine, dictate_poll_snapshot_c *out_snapshot, bool finished_on_error,
                     std::string_view internal_err, Fn &&fn) noexcept {
    if (!out_snapshot)
        return;
    *out_snapshot = {};
    if (!engine)
        return;
    BusyOpGuard op_guard(engine->ctrl.busy_state);
    if (!op_guard.acquired()) {
        engine->write_error_snapshot(*out_snapshot, finished_on_error, /*use_reset_epoch=*/true,
                                     "Engine is busy trimming scratch memory.");
        return;
    }
    try {
        fn();
    } catch (const std::exception &e) {
        engine->write_error_snapshot(*out_snapshot, finished_on_error, /*use_reset_epoch=*/false, e.what());
    } catch (...) {
        engine->write_error_snapshot(*out_snapshot, finished_on_error, /*use_reset_epoch=*/false, internal_err);
    }
}
} // namespace
static_assert(alignof(dictate_engine_c) >= 128,
              "dictate_engine_c must align to 128 B Apple Silicon cache lines");
static_assert(offsetof(dictate_engine_c, telemetry) - offsetof(dictate_engine_c, ctrl) >= 128,
              "dictate_engine_c::telemetry must not share a 128 B cache line with ctrl");

namespace dictate::detail {
dictate_load_info_c make_load_info(const BundleInfo &inspected, Precision prec, const Transcriber &tr, double load_ms,
                                   double prep_ms) noexcept {
    dictate_load_info_c info_tmp{};
    write_str(info_tmp.resolved_directory, sizeof(info_tmp.resolved_directory), inspected.bundle_dir);
    write_str(info_tmp.precision_name, sizeof(info_tmp.precision_name), precision_name(prec));
    write_str(info_tmp.model_family, sizeof(info_tmp.model_family), model_family_name(inspected.family));
    info_tmp.load_ms = load_ms;
    info_tmp.prepare_ms = prep_ms;
    info_tmp.has_shared_encoder = inspected.has_shared_encoder;
    info_tmp.has_t32_bucket = tr.has_t32_bucket();
    info_tmp.has_t112_bucket = !inspected.has_shared_encoder && inspected.has_t112_bucket;
    info_tmp.stage_count = inspected.stage_count;
    const Transcriber::LoadTiming &lt = tr.load_timing();
    write_str(info_tmp.load_mode, sizeof(info_tmp.load_mode), lt.mode);
    info_tmp.e5_warm = lt.e5_warm;
    info_tmp.head_overlapped = lt.head_overlapped;
    info_tmp.t32_skipped_cold = lt.t32_skipped_cold;
    info_tmp.e5_hk_ms = lt.e5_hk_ms;
    info_tmp.rdadvise_ms = lt.rdadvise_ms;
    info_tmp.t112_ms = lt.t112_ms;
    const size_t n_stages = std::min<size_t>(4u, lt.stage_ms_count);
    info_tmp.stage_ms_count = n_stages;
    for (size_t i = 0; i < n_stages; ++i)
        info_tmp.stage_ms[i] = lt.stage_ms[i];
    info_tmp.t32_ms = lt.t32_ms;
    info_tmp.cpu_head_ms = lt.head_ms;
    info_tmp.overlap_ms = lt.overlap_ms;
    info_tmp.avail_mb = lt.avail_mb;
    info_tmp.footprint_mb = lt.footprint_mb;
    return info_tmp;
}
} // namespace dictate::detail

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
    double z1 = hpf->z1;
    double z2 = hpf->z2;
    size_t seen = hpf->seen;
    double sum_sq = 0.0;
    size_t i = 0;
    if (seen < dictate::HighPassFilter::fade_in_samples) {
        const size_t fade_end = std::min(count, dictate::HighPassFilter::fade_in_samples - seen);
        dictate::HighPassFilter cpp_hpf(z1, z2, seen);
        for (; i < fade_end; ++i) {
            const float raw = samples[i];
            const double x = dictate::detail::is_finite_f32(raw) ? double(raw) : 0.0;
            const float filtered = cpp_hpf.process(x);
            samples[i] = filtered;
            sum_sq += double(filtered) * double(filtered);
        }
        z1 = cpp_hpf.z1();
        z2 = cpp_hpf.z2();
        seen = cpp_hpf.seen();
    }
    const FfiHpfBiquad c = kFfiHpf80Hz;
    for (; i < count; ++i) {
        const float raw = samples[i];
        const double x = dictate::detail::is_finite_f32(raw) ? double(raw) : 0.0;
        const double y = c.b0 * x + z1;
        z1 = c.b1 * x - c.a1 * y + z2;
        z2 = c.b2 * x - c.a2 * y;
        const double clamped = y < -1.0 ? -1.0 : (y > 1.0 ? 1.0 : y);
        const float filtered = float(clamped);
        samples[i] = filtered;
        sum_sq += double(filtered) * double(filtered);
    }
    hpf->z1 = z1;
    hpf->z2 = z2;
    hpf->seen = seen;
    return float(__builtin_sqrt(sum_sq / double(count)));
}

float dictate_hpf_process_pcm16le_block(dictate_hpf_c *hpf, const void *pcm16le, float *dst_samples,
                                        size_t sample_count) DICTATE_NONBLOCKING {
    if (!hpf || !pcm16le || !dst_samples || sample_count == 0)
        return 0.f;
    const auto *bytes = static_cast<const uint8_t *>(pcm16le);
    constexpr double kInv32768 = 1.0 / 32768.0;
    double z1 = hpf->z1;
    double z2 = hpf->z2;
    size_t seen = hpf->seen;
    double sum_sq = 0.0;
    size_t i = 0;
    if (seen < dictate::HighPassFilter::fade_in_samples) {
        const size_t fade_end = std::min(sample_count, dictate::HighPassFilter::fade_in_samples - seen);
        dictate::HighPassFilter cpp_hpf(z1, z2, seen);
        for (; i < fade_end; ++i) {
            const uint16_t u = uint16_t(bytes[2u * i]) | uint16_t(uint16_t(bytes[2u * i + 1u]) << 8u);
            const auto s = static_cast<int16_t>(u);
            const float filtered = cpp_hpf.process(double(s) * kInv32768);
            dst_samples[i] = filtered;
            sum_sq += double(filtered) * double(filtered);
        }
        z1 = cpp_hpf.z1();
        z2 = cpp_hpf.z2();
        seen = cpp_hpf.seen();
    }
    const FfiHpfBiquad c = kFfiHpf80Hz;
    for (; i < sample_count; ++i) {
        const uint16_t u = uint16_t(bytes[2u * i]) | uint16_t(uint16_t(bytes[2u * i + 1u]) << 8u);
        const auto s = static_cast<int16_t>(u);
        const double x = double(s) * kInv32768;
        const double y = c.b0 * x + z1;
        z1 = c.b1 * x - c.a1 * y + z2;
        z2 = c.b2 * x - c.a2 * y;
        const double clamped = y < -1.0 ? -1.0 : (y > 1.0 ? 1.0 : y);
        const float filtered = float(clamped);
        dst_samples[i] = filtered;
        sum_sq += double(filtered) * double(filtered);
    }
    hpf->z1 = z1;
    hpf->z2 = z2;
    hpf->seen = seen;
    return float(__builtin_sqrt(sum_sq / double(sample_count)));
}

dictate_poll_gate_c *dictate_poll_gate_create(size_t hop_samples) {
    if (uint64_t(hop_samples) > dictate_poll_gate_c::kSamplesMask)
        return nullptr;
    return ffi_try_alloc<dictate_poll_gate_c>([&] {
        auto g = std::make_unique<dictate_poll_gate_c>();
        g->core.hop_samples = hop_samples > 1 ? uint64_t(hop_samples) : 1;
        return g.release();
    });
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
    return ffi_try_alloc<dictate_speech_ring_c>([] { return std::make_unique<dictate_speech_ring_c>().release(); });
}
void dictate_speech_ring_destroy(dictate_speech_ring_c *ring) { delete ring; }

size_t dictate_speech_ring_push(dictate_speech_ring_c *ring, const float *samples, size_t count,
                                float rms) DICTATE_NONBLOCKING {
    if (!ring || !samples || count == 0)
        return 0;
    const size_t keep = ring->ring.push_sanitized(samples, count);
    if (dictate::detail::is_finite_f32(rms) && rms >= 0.f)
        ring->latest_rms.store(rms, std::memory_order_relaxed);
    return keep;
}

size_t dictate_speech_ring_drain(dictate_speech_ring_c *ring, float *dst, size_t max_samples,
                                 float *out_rms) DICTATE_NONBLOCKING {
    if (out_rms)
        *out_rms = ring ? ring->latest_rms.load(std::memory_order_relaxed) : 0.f;
    return ring ? ring->ring.drain_raw(dst, max_samples) : 0;
}

size_t dictate_speech_ring_dropped(const dictate_speech_ring_c *ring) DICTATE_NONBLOCKING {
    return ring ? ring->ring.dropped() : 0;
}

void dictate_speech_ring_reset(dictate_speech_ring_c *ring) DICTATE_NONBLOCKING {
    if (!ring)
        return;
    ring->ring.discard_all();
    ring->latest_rms.store(0.f, std::memory_order_relaxed);
}

void dictate_release_freed_memory(void) { release_malloc_pages(); }

int dictate_prewarm_e5(const char *directory, dictate_precision_c precision, double *out_prewarm_ms, char *err_buf,
                       size_t err_cap) {
    if (out_prewarm_ms)
        *out_prewarm_ms = 0.0;
    if (!directory || !*directory) {
        write_str(err_buf, err_cap, "Model directory path is empty.");
        return 1;
    }
    if (int(precision) != int(DICTATE_PRECISION_Q4)) {
        write_str(err_buf, err_cap, "Invalid precision; expected Q4 (0).");
        return 1;
    }
    return ffi_try_code(err_buf, err_cap, 5, "Unknown C++ exception prewarming CoreML E5 cache.", [&] {
        const Precision prec = to_precision(precision);
        const auto inspected = inspect_coreml_bundle(directory, prec, /*allow_nested_children=*/true);
        if (!inspected.has_value()) {
            if (dir_contains_uncompiled_mlpackage(directory, prec)) {
                write_str(err_buf, err_cap,
                          "Found uncompiled .mlpackage; compile .mlmodelc on macOS before deploying to iOS.");
                return 2;
            }
            const std::string msg = std::string("Missing CoreML encoder_t112.mlmodelc (or encoder.mlmodelc / "
                                                "encoder_s0.mlmodelc / encoder_s0_t112.mlmodelc) in ") +
                                    directory + " or " + directory + "/" + coreml_subdir_name(prec);
            write_str(err_buf, err_cap, msg);
            return 2;
        }
        const double elapsed_ms = dictate::prewarm_cohere_e5_cache(inspected->bundle_dir, prec);
        if (out_prewarm_ms)
            *out_prewarm_ms = elapsed_ms;
        release_malloc_pages();
        return 0;
    });
}

void dictate_sync_e5_cache_vault(void) {
    ffi_try_ignore([] { dictate::sync_cohere_e5_cache_vault(); });
}

dictate_engine_c *dictate_engine_create(void) {
    return ffi_try_alloc<dictate_engine_c>([] {
        auto e = std::make_unique<dictate_engine_c>();
        e->reset_session();
        return e.release();
    });
}

void dictate_engine_destroy(dictate_engine_c *engine) {
    if (!engine)
        return;
    ffi_try_ignore([&] {
        dictate_engine_unload(engine);
        delete engine;
    });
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
        std::vector<float>().swap(engine->tent_confs_scratch);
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

    if (int(precision) != int(DICTATE_PRECISION_Q4))
        return fail(1, "Invalid precision; expected Q4 (0).");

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
                                                "encoder_s0.mlmodelc / encoder_s0_t112.mlmodelc) in ") +
                                    directory + " or " + directory + "/" + coreml_subdir_name(prec);
            return fail(2, msg);
        }

        const CoreMLBuckets buckets = allow_dual_buckets ? CoreMLBuckets::both : CoreMLBuckets::large_only;
        const auto load_start = Clock::now();
        std::unique_ptr<Transcriber> tr =
            make_cohere_coreml_transcriber(inspected->bundle_dir, prec, buckets, &*inspected);
        const double load_ms = ms_since(load_start);
        if (!tr)
            return fail(5, "Backend factory returned null Transcriber.");

        auto loaded = std::make_unique<dictate_loaded_model_c>();
        loaded->transcriber = std::move(tr);
        loaded->loaded_dir = inspected->bundle_dir;
        loaded->loaded_precision = prec;
        loaded->loaded_family = inspected->family;
        loaded->loaded_has_shared = inspected->has_shared_encoder;

        if (out_info)
            *out_info = detail::make_load_info(*inspected, prec, *loaded->transcriber, load_ms, prep_ms);
        if (load_ms >= 1500.0)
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
    ffi_try_ignore([&] {
        delete model;
        release_malloc_pages();
    });
}

dictate_loaded_model_c *dictate_engine_exchange_model(dictate_engine_c *engine, dictate_loaded_model_c *new_model,
                                                      char *err_buf, size_t err_cap) {
    write_str(err_buf, err_cap, {});
    if (!engine) {
        write_str(err_buf, err_cap, "Engine handle is null.");
        return new_model;
    }
    BusyOpGuard op_guard(engine->ctrl.busy_state);
    if (!op_guard.acquired()) {
        write_str(err_buf, err_cap, "Engine is busy trimming scratch memory.");
        return new_model;
    }
    dictate_loaded_model_c *result = new_model;
    (void)ffi_try_code(err_buf, err_cap, 1, "Unknown error exchanging model.", [&] {
        if (new_model && new_model->transcriber && !engine->vocab_path.empty()) {
            const int vocab_rc = ffi_try_code(err_buf, err_cap, 6, "Unknown error applying vocabulary.", [&] {
                new_model->transcriber->set_vocab(engine->vocab_path);
                return 0;
            });
            if (vocab_rc != 0)
                return vocab_rc;
        }
        engine->reset_session();
        result = engine->model.release();
        engine->model.reset(new_model);
        const bool loaded = engine->model && engine->model->transcriber != nullptr;
        engine->ctrl.has_native_clean_punct.store(
            loaded && engine->model->transcriber->has_native_clean_punctuation(), std::memory_order_release);
        engine->ctrl.model_loaded.store(loaded, std::memory_order_release);
        return 0;
    });
    return result;
}

int dictate_engine_load(dictate_engine_c *engine, const char *directory, dictate_precision_c precision,
                        bool allow_dual_buckets, dictate_load_info_c *out_info, char *err_buf, size_t err_cap) {
    write_str(err_buf, err_cap, {});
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
    return ffi_try_code(err_buf, err_cap, 5, "Unknown error loading model.", [&] {
        dictate_engine_unload(engine);
        int err_code = 0;
        dictate_loaded_model_c *loaded =
            dictate_model_load(directory, precision, allow_dual_buckets, out_info, err_buf, err_cap, &err_code);
        if (!loaded)
            return err_code != 0 ? err_code : 5;
        char exch_err[512]{};
        dictate_loaded_model_c *retired =
            dictate_engine_exchange_model(engine, loaded, exch_err, sizeof(exch_err));
        const bool rejected = (retired == loaded);
        dictate_model_destroy(retired);
        if (rejected) {
            if (out_info)
                *out_info = {};
            write_str(err_buf, err_cap,
                      exch_err[0] != char(0) ? std::string_view(exch_err)
                                          : std::string_view("Failed to apply vocabulary to loaded model."));
            return 6;
        }
        write_str(err_buf, err_cap, {});
        return 0;
    });
}

void dictate_engine_unload(dictate_engine_c *engine) {
    if (!engine)
        return;
    ffi_try_ignore([&] {
        dictate_loaded_model_c *retired = dictate_engine_exchange_model(engine, nullptr, nullptr, 0);
        dictate_model_destroy(retired);
    });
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
    return ffi_try_code(err_buf, err_cap, 6, "Unknown error setting vocabulary.", [&] {
        const std::string target = (vocab_path && *vocab_path) ? std::string(vocab_path) : std::string{};
        if (engine->model && engine->model->transcriber)
            engine->model->transcriber->set_vocab(target);
        engine->vocab_path = target;
        return 0;
    });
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
    bool started = false;
    const int rc = ffi_try_code(err_buf, err_cap, 10, "Unknown error starting stream.", [&] {
        LanguageMask active_mask = LanguageMask::all_supported();
        if (language_code && *language_code) {
            if (const auto parsed_mask = LanguageMask::parse_lenient(std::string_view(language_code)))
                active_mask = *parsed_mask;
        }
        engine->reset_session(/*reserve_audio=*/true);
        const uint64_t next_epoch =
            engine->advance_reset_state(static_cast<uint64_t>(engine->audio_ring.write_cursor()));
        engine->active_segment_epoch = next_epoch;
        engine->model->transcriber->set_active_languages(active_mask);
        engine->model->transcriber->set_clean_mode(clean_mode);
        engine->session_language = active_mask.primary_or_detect();
        engine->ctrl.stream_state.fetch_or(dictate_engine_c::kStreamingBit, std::memory_order_release);
        started = true;
        return 0;
    });
    if (!started)
        (void)engine->stop_and_quiesce_producers();
    return rc;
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
            engine->telemetry.latest_rms.store(detail::rms_unit_f32(samples, kept),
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
    run_snapshot_op(engine, out_snapshot, /*finished_on_error=*/false, "Internal error polling stream.", [&] {
        engine->drain_coherent();
        const bool active = engine->is_streaming();
        const double audio_sec = double(engine->audio.end()) / double(audio::sample_rate);
        if (!active || !engine->model || !engine->model->transcriber) {
            engine->fill_snapshot(*out_snapshot, /*finished=*/true, /*ran_inference=*/false, 0.f, audio_sec, {});
            return;
        }
        engine->audio.discard_before(engine->stream.offset());
        const SampleWindow::AudioView view = engine->audio.view_from(engine->stream.offset());
        const float rms = engine->telemetry.latest_rms.load(std::memory_order_relaxed);
        try {
            bool ran = false;
            // plan_tick() only populates step.settled on utterance-pause settle(), which returns Action::skip
            // immediately without mutating stream.last_hypothesis(), so zero per-tick vector<Word> copy is needed.
            const auto step =
                engine->stream.step(view.data, view.size, [engine, &ran](const float *samples, size_t n, LiveStream::Pass) {
                    return engine->transcribe_pass(samples, n, ran);
                });
            engine->audio.discard_before(engine->stream.offset());
            if (!step.settled.empty())
                engine->append_committed(step.settled, engine->stream.last_hypothesis());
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
    });
}

void dictate_engine_stop_stream(dictate_engine_c *engine, dictate_poll_snapshot_c *out_snapshot) {
    run_snapshot_op(engine, out_snapshot, /*finished_on_error=*/true, "Internal error stopping stream.", [&] {
        const bool was_streaming = engine->stop_and_quiesce_producers();
        engine->telemetry.latest_rms.store(0.f, std::memory_order_relaxed);
        if (was_streaming)
            (void)engine->audio_ring.drain(engine->audio);
        engine->apply_pending_segment_reset(/*allow_while_stopping=*/was_streaming);
        const double audio_sec = double(engine->audio.end()) / double(audio::sample_rate);
        const size_t offset_before = engine->stream.offset();
        // Read directly from view_from(offset_before) during finish_with() to avoid take_from()'s up-to-512 KiB
        // front-erase memmove on the Mic-stop critical path, then drop SampleWindow backing memory on scope exit.
        const SampleWindow::AudioView tail_view = engine->audio.view_from(offset_before);
        engine->audio_ring.discard_all();
        struct ReleaseAudioOnExit {
            SampleWindow &win;
            ~ReleaseAudioOnExit() noexcept { win = SampleWindow{}; }
        } release_audio{engine->audio};

        const std::vector<Word> cached_words = engine->stream.last_hypothesis();
        bool ran_final = false;
        std::string err_msg;
        try {
            const auto step = engine->stream.finish_with(
                tail_view.data, tail_view.size, [engine, &ran_final](const float *samples, size_t n, LiveStream::Pass) {
                    return engine->transcribe_pass(samples, n, ran_final);
                });
            if (!step.words.empty() && step.typed_word_end > step.typed_word_begin) {
                engine->append_committed(step.text(), step.words, step.typed_word_begin, step.typed_word_end);
            } else {
                const auto &src = step.words.empty() ? cached_words : step.words;
                engine->append_committed(step.text(), src);
            }
            // Zero-cost single-window full-context reconciliation: when the entire session stayed within one untrimmed
            // window (offset_before == 0, <= ~8.4 s), the whole-window hypothesis (step.words, or cached_words when no
            // unheard audio arrived after the last live evaluation) saw 100% bidirectional context, upgrading any early
            // partial-context live commit ('principle' -> 'principles,') to full batch accuracy.
            engine->metrics.stop_reconciled_words = 0;
            const auto &full_words = !step.words.empty() ? step.words : cached_words;
            if (offset_before == 0 && !full_words.empty() && full_words.front().end_sample > 0 &&
                full_words.size() + 1 >= engine->session_committed_confs.size()) {
                const std::string full_joined = join_words(full_words);
                const auto prev_words = split_words(engine->session_committed);
                // Conservation guard: never replace a non-empty committed transcript with one dropping > 25% of the
                // committed word count (e.g. a mid-sentence code-switch pass that dropped L1 or L2).
                const bool shrinks_severely = !prev_words.empty() && full_words.size() * 4 < prev_words.size() * 3;
                if (!shrinks_severely) {
                    if (full_joined != engine->session_committed) {
                        const size_t min_n = std::min(prev_words.size(), full_words.size());
                        size_t pref = 0;
                        while (pref < min_n && prev_words[pref] == full_words[pref].text)
                            ++pref;
                        size_t suff = 0;
                        while (suff < (min_n - pref) &&
                               prev_words[prev_words.size() - 1 - suff] == full_words[full_words.size() - 1 - suff].text)
                            ++suff;
                        engine->metrics.stop_reconciled_words =
                            uint64_t(std::max(prev_words.size() - pref - suff, full_words.size() - pref - suff));
                        engine->session_committed = full_joined;
                    }
                    engine->session_committed_confs.resize(full_words.size());
                    for (size_t i = 0; i < full_words.size(); ++i)
                        engine->session_committed_confs[i] = std::clamp(full_words[i].confidence, 0.f, 1.f);
                }
            }
        } catch (const std::exception &e) {
            err_msg = e.what();
            engine->append_committed(engine->stream.finish(), cached_words);
        } catch (...) {
            err_msg = "Unknown error finalizing stream.";
            engine->append_committed(engine->stream.finish(), cached_words);
        }
        engine->fill_snapshot(*out_snapshot, /*finished=*/true, ran_final, 0.f, audio_sec, err_msg);
    });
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
    ffi_try_ignore([&] { engine->apply_pending_segment_reset(); });
}

void dictate_engine_reset_segment(dictate_engine_c *engine, size_t target_write_cursor) {
    if (!engine)
        return;
    BusyOpGuard op_guard(engine->ctrl.busy_state);
    if (!op_guard.acquired())
        return;
    ffi_try_ignore([&] {
        if (!engine->is_streaming())
            return;
        const size_t ring_r = engine->audio_ring.read_cursor();
        const size_t now_cursor = engine->audio_ring.write_cursor();
        const size_t earliest_cursor = ring_r - engine->audio.held();
        // Never allow a future cursor to pin reset_state.cursor ahead of written audio (wrap-safe mod 2^64).
        const uint64_t clamped_cursor = static_cast<uint64_t>(
            earliest_cursor + detail::bounded_cursor_distance(earliest_cursor, now_cursor, target_write_cursor));
        (void)engine->advance_reset_state(clamped_cursor);
        engine->apply_pending_segment_reset();
    });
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

int dictate_engine_transcribe_wav_ex(dictate_engine_c *engine, const char *wav_path, const char *language_code,
                                     bool clean_mode, dictate_batch_result_c *out_result, char *err_buf,
                                     size_t err_cap) {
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
    const int rc = ffi_try_code(err_buf, err_cap, 22, "Unknown error transcribing WAV.", [&] {
        Transcriber *tr = engine->model->transcriber.get();
        LanguageMask active_mask = LanguageMask::all_supported();
        if (language_code && *language_code) {
            if (const auto parsed_mask = LanguageMask::parse_lenient(std::string_view(language_code)))
                active_mask = *parsed_mask;
        }
        tr->set_active_languages(active_mask);
        tr->set_clean_mode(clean_mode);
        const Language eff_lang = active_mask.primary_or_detect();
        const auto samples = read_wav(wav_path);
        const double dur_sec = double(samples.size()) / double(audio::sample_rate);
        const std::string text = (*tr)(samples, eff_lang);
        const auto &tm = tr->timing();
        const double total_ms =
            tm.elapsed_ms > 0.0 ? tm.elapsed_ms : (tm.frontend_ms + tm.encoder_ms + tm.decoder_ms);
        const double rtf = dur_sec > 0.0 ? (total_ms / 1000.0) / dur_sec : 0.0;
        engine->metrics.last_encoder_ms = tm.encoder_ms;
        engine->metrics.last_decoder_ms = tm.decoder_ms;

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
            out_result->hotword_hits = tm.hotword_hits;
            out_result->valid_frames = tm.valid_frames;
            out_result->bucket_frames = tm.bucket_frames;
            out_result->generated_tokens = tm.generated_tokens;
            out_result->decoder_steps = tm.decoder_steps;
            out_result->exact_window_hits = tm.exact_window_hits;
            out_result->cross_kv_reuses = tm.cross_kv_reuses;
            out_result->l0_prompt_reuses = tm.l0_prompt_reuses;
            out_result->draft_offered = tm.draft_offered;
            out_result->draft_accepted = tm.draft_accepted;
        }
        return 0;
    });
    if (rc != 0 && out_result)
        dictate_batch_result_free(out_result);
    return rc;
}

int dictate_engine_transcribe_wav(dictate_engine_c *engine, const char *wav_path, dictate_batch_result_c *out_result,
                                  char *err_buf, size_t err_cap) {
    return dictate_engine_transcribe_wav_ex(engine, wav_path, nullptr, true, out_result, err_buf, err_cap);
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
    if (!engine) {
        write_str(err_buf, err_cap, "No CoreML model loaded to inspect.");
        return 30;
    }
    BusyOpGuard op_guard(engine->ctrl.busy_state);
    if (!op_guard.acquired()) {
        write_str(err_buf, err_cap, "Engine is busy trimming scratch memory.");
        return 32;
    }
    if (!engine->model || !engine->model->transcriber || engine->model->loaded_dir.empty()) {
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
        populate_parsed_manifest(*guard, parsed);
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
    if (out_manifest)
        *out_manifest = {};
    if (!out_manifest || !dir_path || !*dir_path) {
        write_str(err_buf, err_cap, "Bundle directory path and output struct must be non-null.");
        return DICTATE_MANIFEST_ERR_INVALID_ARG;
    }
    std::optional<Precision> prec_opt;
    if (precision_filter == int(DICTATE_PRECISION_Q4)) {
        prec_opt = Precision::q4;
    } else if (precision_filter != -1) {
        write_str(err_buf, err_cap, "Invalid precision_filter; expected -1 or Q4 (0).");
        return DICTATE_MANIFEST_ERR_INVALID_ARG;
    }

    const int rc = ffi_try_code(err_buf, err_cap, DICTATE_MANIFEST_ERR_INVALID,
                                "Unknown error inspecting bundle manifest.", [&] {
        ManifestGuard guard;
        const auto inspected = inspect_coreml_bundle(dir_path, prec_opt, allow_nested_children);
        if (!inspected.has_value()) {
            if (prec_opt.has_value() && dir_contains_uncompiled_mlpackage(dir_path, *prec_opt)) {
                write_str(err_buf, err_cap,
                          "Found uncompiled .mlpackage; compile .mlmodelc on macOS before deploying to iOS.");
            } else {
                write_str(err_buf, err_cap, std::string("No valid CoreML bundle found in ") + dir_path);
            }
            return int(DICTATE_MANIFEST_ERR_NOT_FOUND);
        }

        guard->has_bundle_info = true;
        write_str(guard->resolved_directory, sizeof(guard->resolved_directory), inspected->bundle_dir);
        write_str(guard->head_path, sizeof(guard->head_path), inspected->head_path);
        write_str(guard->vocab_path, sizeof(guard->vocab_path), inspected->vocab_path);
        write_str(guard->model_family, sizeof(guard->model_family), model_family_name(inspected->family));
        write_str(guard->layout_name, sizeof(guard->layout_name), encoder_layout_name(inspected->layout));
        guard->has_shared_encoder = inspected->has_shared_encoder;
        guard->has_t32_bucket = inspected->has_t32_bucket;
        guard->has_t112_bucket = inspected->has_t112_bucket;
        guard->stage_count = inspected->stage_count;
        guard->from_manifest = inspected->from_manifest;

        const int manifest_rc =
            try_populate_manifest_json(fs::path(inspected->bundle_dir), *guard, err_buf, err_cap);
        if (manifest_rc != DICTATE_MANIFEST_OK)
            return manifest_rc;

        *out_manifest = guard.release();
        return int(DICTATE_MANIFEST_OK);
    });
    if (rc != DICTATE_MANIFEST_OK)
        dictate_bundle_manifest_free(out_manifest);
    return rc;
}

void dictate_visit_stale_ios_entries(const char *bundle_dir, dictate_entry_visitor_fn visitor, void *ctx) {
    if (!bundle_dir || !*bundle_dir || !visitor)
        return;
    ffi_try_ignore([&] {
        for (const auto &entry : stale_ios_bundle_entries(bundle_dir))
            visitor(entry.c_str(), ctx);
    });
}

dictate_diag_trace_c *dictate_diag_trace_create(void) {
    return ffi_try_alloc<dictate_diag_trace_c>([] { return std::make_unique<dictate_diag_trace_c>().release(); });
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
    return ffi_try_alloc<char>([&] { return dup_cstr(trace->ring.format_json()); });
}

void dictate_free_string(char *s) { std::free(s); }

dictate_voice_cmd_c *dictate_voice_cmd_create(void) {
    return ffi_try_alloc<dictate_voice_cmd_c>([] { return std::make_unique<dictate_voice_cmd_c>().release(); });
}
void dictate_voice_cmd_destroy(dictate_voice_cmd_c *proc) { delete proc; }

void dictate_voice_cmd_reset(dictate_voice_cmd_c *proc) {
    if (!proc)
        return;
    ffi_try_ignore([&] { proc->processor.reset(); });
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
        guard->erase_utf8_chars = act.erase_utf8_chars;
        guard->erase_utf16_units = act.erase_utf16_units;
        guard->insert_text = dup_cstr(act.insert_text);
        guard->command = to_c_voice_cmd_kind(act.command);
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
    loaded->loaded_precision = Precision::q4;
    loaded->loaded_family = ModelFamily::cohere;
    loaded->loaded_has_shared = false;
    return loaded.release();
}

::dictate_engine_c *create_test_engine_at_cursor(size_t initial_cursor) {
    auto e = std::make_unique<::dictate_engine_c>(initial_cursor);
    e->reset_session();
    return e.release();
}
} // namespace dictate::detail
