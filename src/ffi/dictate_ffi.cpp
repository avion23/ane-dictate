#include "ffi/ffi_internal.hpp"

#include "asr/bundle_manifest.hpp"
#include "asr/coreml_backend.hpp"
#include "asr/transcriber.hpp"
#include "core/audio_io.hpp"
#include "core/sample_window.hpp"
#include "core/spsc_queue.hpp"
#include "core/stream.hpp"
#include "core/transcript.hpp"
#include "core/types.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <limits>
#include <malloc/malloc.h>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {
using namespace dictate;
using namespace dictate::ffi_detail;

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


static_assert(std::string_view(phase_cstr(LiveStream::Phase::speech)) == "speech");

void release_malloc_pages() noexcept { malloc_zone_pressure_relief(nullptr, 0); }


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


struct dictate_loaded_model_c {
    std::unique_ptr<Transcriber> transcriber;
    std::string loaded_dir;
    Precision loaded_precision{Precision::q4};
    ModelFamily loaded_family{ModelFamily::cohere};
    bool loaded_has_shared{false};
};

struct alignas(128) EngineControlLine {
    std::atomic<bool> model_loaded{false};
    mutable std::atomic<uint32_t> busy_state{0};
    // Packed wait-free stream fence:
    //   bits [63:16] = monotonic nonzero stream binding ID (48 bits)
    //   bit  2       = close_requested (input sealed; awaiting active_producer == 0 and finalization)
    //   bit  1       = active_producer (single SPSC producer currently inside push_*)
    //   bit  0       = accepting (admitting new producer pushes)
    std::atomic<uint64_t> stream_state{0};
    alignas(16) std::atomic<SegmentResetState> reset_state{SegmentResetState{}};
};
static_assert(sizeof(EngineControlLine) == 128, "EngineControlLine must occupy one 128 B cache line");
static_assert(std::atomic<uint64_t>::is_always_lock_free,
              "EngineControlLine::stream_state atomic must be lock-free on arm64");

constexpr uint64_t pack_load_progress(uint32_t completed, uint32_t total, uint32_t warm,
                                      uint32_t phase) noexcept {
    const uint64_t p = std::min<uint32_t>(phase, uint32_t(DICTATE_LOAD_READY)) & 0xFFu;
    const uint64_t t = std::min<uint32_t>(total, 0xFFFFu);
    const uint64_t w = std::min<uint32_t>(warm, 0xFFFFu);
    const uint64_t c = std::min<uint32_t>(completed, 0xFFFFu);
    return (p << 48) | (t << 32) | (w << 16) | c;
}

struct UnpackedLoadProgress {
    uint32_t completed;
    uint32_t total;
    uint32_t warm;
    uint32_t phase;
};

constexpr UnpackedLoadProgress unpack_load_progress(uint64_t packed) noexcept {
    return UnpackedLoadProgress{
        static_cast<uint32_t>(packed & 0xFFFFu),
        static_cast<uint32_t>((packed >> 32) & 0xFFFFu),
        static_cast<uint32_t>((packed >> 16) & 0xFFFFu),
        static_cast<uint32_t>((packed >> 48) & 0xFFu),
    };
}

struct alignas(128) EngineTelemetryLine {
    std::atomic<float> latest_rms{0.f};
    std::atomic<uint64_t> stream_dropped_samples{0};
    std::atomic<uint64_t> load_progress_packed{
        pack_load_progress(0u, 0u, 0u, static_cast<uint32_t>(DICTATE_LOAD_IDLE))};
    std::atomic<uint64_t> load_stage_started_ns{0};
};
static_assert(sizeof(EngineTelemetryLine) == 128, "EngineTelemetryLine must occupy one 128 B cache line");
static_assert(std::atomic<uint64_t>::is_always_lock_free,
              "stream_dropped_samples and load_progress_packed atomics must be lock-free on arm64");

namespace {
uint64_t monotonic_ns_now() noexcept {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count());
}
} // namespace

struct alignas(128) dictate_engine_c {
    static constexpr unsigned kGenShift = 16u;
    static constexpr uint64_t kMaxStreamGen = (uint64_t(1) << 48) - 1u;
    static constexpr uint64_t kAcceptingBit = uint64_t(1) << 0;
    static constexpr uint64_t kActiveProducerBit = uint64_t(1) << 1;
    static constexpr uint64_t kCloseRequestedBit = uint64_t(1) << 2;
    static constexpr uint64_t kActiveStateMask = kAcceptingBit | kActiveProducerBit | kCloseRequestedBit;

    static constexpr uint64_t extract_gen(uint64_t state) noexcept DICTATE_NONBLOCKING {
        return (state >> kGenShift) & kMaxStreamGen;
    }

    struct QuiesceResult {
        bool was_open{false};
        bool quiescent{false};
    };

    EngineControlLine ctrl;
    EngineTelemetryLine telemetry;
    alignas(128) uint64_t active_segment_epoch{0};
    uint64_t credited_cursor{0};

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
    size_t reconcile_byte_offset = 0;
    size_t reconcile_conf_offset = 0;
    bool can_reconcile_current_window = true;
    std::vector<float> tent_confs_scratch;
    SessionMetrics metrics{};
    std::string vocab_path;

    bool is_streaming() const noexcept DICTATE_NONBLOCKING {
        return (ctrl.stream_state.load(std::memory_order_acquire) & kAcceptingBit) != 0u;
    }

    uint64_t stream_id() const noexcept DICTATE_NONBLOCKING {
        const uint64_t st = ctrl.stream_state.load(std::memory_order_acquire);
        return (st & (kAcceptingBit | kCloseRequestedBit)) != 0u ? extract_gen(st) : 0u;
    }

    bool stream_gen_exhausted() const noexcept DICTATE_NONBLOCKING {
        return extract_gen(ctrl.stream_state.load(std::memory_order_acquire)) >= kMaxStreamGen;
    }

    uint64_t begin_stream_binding() noexcept DICTATE_NONBLOCKING {
        uint64_t cur = ctrl.stream_state.load(std::memory_order_acquire);
        for (;;) {
            if ((cur & kActiveStateMask) != 0u)
                return 0u;
            const uint64_t gen = extract_gen(cur);
            if (gen >= kMaxStreamGen)
                return 0u;
            const uint64_t next_gen = gen + 1u;
            const uint64_t next = (next_gen << kGenShift) | kAcceptingBit;
            if (ctrl.stream_state.compare_exchange_weak(cur, next, std::memory_order_acq_rel,
                                                        std::memory_order_acquire)) {
                return next_gen;
            }
        }
    }

    void clear_closed_binding() noexcept DICTATE_NONBLOCKING {
        ctrl.stream_state.fetch_and(~(kAcceptingBit | kCloseRequestedBit), std::memory_order_release);
    }

    void advance_credited_cursor(uint64_t consumed, uint64_t write_cursor) noexcept DICTATE_NONBLOCKING {
        const uint64_t dist = static_cast<uint64_t>(write_cursor - credited_cursor);
        if (dist < (uint64_t(1) << 63)) {
            credited_cursor += std::min<uint64_t>(consumed, dist);
        }
    }

    // Atomically seals kAcceptingBit (setting kCloseRequestedBit if open/closing) and checks once
    // whether any in-flight DICTATE_NONBLOCKING push_* producer is still active.
    // Zero spinning, zero yielding, zero sleeping.
    QuiesceResult stop_and_quiesce_producers() noexcept DICTATE_NONBLOCKING {
        uint64_t cur = ctrl.stream_state.load(std::memory_order_acquire);
        uint64_t prev = cur;
        for (;;) {
            if ((cur & (kAcceptingBit | kCloseRequestedBit)) == 0u) {
                prev = cur;
                break;
            }
            const uint64_t next = (cur & ~kAcceptingBit) | kCloseRequestedBit;
            if (cur == next || ctrl.stream_state.compare_exchange_weak(cur, next, std::memory_order_acq_rel,
                                                                       std::memory_order_acquire)) {
                prev = cur;
                break;
            }
        }
        const bool was_open = (prev & (kAcceptingBit | kCloseRequestedBit)) != 0u;
        const bool quiescent = (ctrl.stream_state.load(std::memory_order_acquire) & kActiveProducerBit) == 0u;
        return QuiesceResult{was_open, quiescent};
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

    bool reset_session(bool reserve_audio = false) {
        if (!stop_and_quiesce_producers().quiescent)
            return false;
        audio_ring.discard_all();
        audio.reset(SampleWindow::Mode::sliding_window, audio::window_cap_samples);
        if (!reserve_audio)
            audio.shrink_to_fit();
        stream = LiveStream{};
        session_language = Language::detect;
        session_committed.clear();
        session_committed_confs.clear();
        reconcile_byte_offset = 0;
        reconcile_conf_offset = 0;
        can_reconcile_current_window = true;
        if (reserve_audio)
            tent_confs_scratch.clear();
        else
            std::vector<float>().swap(tent_confs_scratch);
        telemetry.latest_rms.store(0.f, std::memory_order_relaxed);
        telemetry.stream_dropped_samples.store(0u, std::memory_order_release);
        metrics = {};
        const SegmentResetState st = ctrl.reset_state.load(std::memory_order_acquire);
        active_segment_epoch = st.epoch;
        credited_cursor = static_cast<uint64_t>(audio_ring.write_cursor());
        clear_closed_binding();
        return true;
    }

    void reset_load_progress(dictate_load_phase_c phase, uint64_t started_ns) noexcept {
        telemetry.load_stage_started_ns.store(started_ns, std::memory_order_release);
        telemetry.load_progress_packed.store(pack_load_progress(0u, 0u, 0u, static_cast<uint32_t>(phase)),
                                             std::memory_order_release);
    }

    void complete_load_progress(dictate_load_phase_c phase) noexcept {
        telemetry.load_stage_started_ns.store(0u, std::memory_order_release);
        if (phase == DICTATE_LOAD_IDLE) {
            telemetry.load_progress_packed.store(
                pack_load_progress(0u, 0u, 0u, static_cast<uint32_t>(DICTATE_LOAD_IDLE)), std::memory_order_release);
            return;
        }
        uint64_t cur = telemetry.load_progress_packed.load(std::memory_order_acquire);
        for (;;) {
            const auto prev = unpack_load_progress(cur);
            const uint64_t next = pack_load_progress(prev.completed, prev.total, prev.warm, static_cast<uint32_t>(phase));
            if (telemetry.load_progress_packed.compare_exchange_weak(cur, next, std::memory_order_acq_rel,
                                                                     std::memory_order_acquire)) {
                return;
            }
        }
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
                reconcile_byte_offset = 0;
                reconcile_conf_offset = 0;
                can_reconcile_current_window = true;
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

    void run_poll_step(dictate_poll_snapshot_c &out_snapshot) {
        audio.discard_before(stream.offset());
        const SampleWindow::AudioView view = audio.view_from(stream.offset());
        const double audio_sec = double(audio.end()) / double(audio::sample_rate);
        const float rms = telemetry.latest_rms.load(std::memory_order_relaxed);
        try {
            bool ran = false;
            const size_t offset_before_step = stream.offset();
            // plan_tick() only populates step.settled on utterance-pause settle(), which returns Action::skip
            // immediately without mutating stream.last_hypothesis(), so zero per-tick vector<Word> copy is needed.
            const auto step =
                stream.step(view.data, view.size, [this, &ran](const float *samples, size_t n, LiveStream::Pass) {
                    return transcribe_pass(samples, n, ran);
                });
            audio.discard_before(stream.offset());
            if (!step.settled.empty())
                append_committed(step.settled, stream.last_hypothesis());
            if (!step.typed.empty()) {
                const auto &src = step.words.empty() ? stream.last_hypothesis() : step.words;
                append_committed(step.typed, src, step.typed_word_begin, step.typed_word_end);
            }
            if (stream.offset() > offset_before_step) {
                if (stream.agreement().committed.empty() && !stream.has_cut_echo_guard()) {
                    reconcile_byte_offset = session_committed.size();
                    reconcile_conf_offset = session_committed_confs.size();
                    can_reconcile_current_window = true;
                } else {
                    can_reconcile_current_window = false;
                }
            }
            fill_snapshot(out_snapshot, /*finished=*/false, ran, rms, audio_sec, {});
        } catch (const std::exception &e) {
            fill_snapshot(out_snapshot, /*finished=*/false, false, rms, audio_sec, e.what());
        } catch (...) {
            fill_snapshot(out_snapshot, /*finished=*/false, false, rms, audio_sec, "Unknown error polling stream.");
        }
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
    const size_t n_stages = std::min<size_t>(DICTATE_MAX_LOAD_STAGES, lt.stage_ms_count);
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

void dictate_release_freed_memory(void) { release_malloc_pages(); }

dictate_prewarm_status_c dictate_prewarm_e5(const char *directory, dictate_precision_c precision,
                                            double *out_prewarm_ms, char *err_buf, size_t err_cap) {
    if (out_prewarm_ms)
        *out_prewarm_ms = 0.0;
    if (!directory || !*directory) {
        write_str(err_buf, err_cap, "Model directory path is empty.");
        return DICTATE_PREWARM_ERR_INVALID;
    }
    if (int(precision) != int(DICTATE_PRECISION_Q4)) {
        write_str(err_buf, err_cap, "Invalid precision; expected Q4 (0).");
        return DICTATE_PREWARM_ERR_INVALID;
    }
    return static_cast<dictate_prewarm_status_c>(
        ffi_try_code(err_buf, err_cap, DICTATE_PREWARM_ERR_FAILED,
                     "Unknown C++ exception prewarming CoreML E5 cache.", [&] {
                         const Precision prec = to_precision(precision);
                         const auto inspected =
                             inspect_coreml_bundle(directory, prec, /*allow_nested_children=*/true);
                         if (!inspected.has_value()) {
                             if (dir_contains_uncompiled_mlpackage(directory, prec)) {
                                 write_str(err_buf, err_cap,
                                           "Found uncompiled .mlpackage; compile .mlmodelc on macOS before deploying "
                                           "to iOS.");
                                 return int(DICTATE_PREWARM_ERR_MISSING);
                             }
                             const std::string msg =
                                 std::string("Missing CoreML encoder_t112.mlmodelc (or encoder.mlmodelc / "
                                             "encoder_s0.mlmodelc / encoder_s0_t112.mlmodelc) in ") +
                                 directory + " or " + directory + "/" + coreml_subdir_name(prec);
                             write_str(err_buf, err_cap, msg);
                             return int(DICTATE_PREWARM_ERR_MISSING);
                         }
                         const PrewarmResult result =
                             dictate::prewarm_coreml_e5_cache(inspected->bundle_dir, prec);
                         if (out_prewarm_ms)
                             *out_prewarm_ms = result.elapsed_ms >= 0.0 ? result.elapsed_ms : 0.0;
                         release_malloc_pages();
                         return int(result.yielded_after_stage ? DICTATE_PREWARM_STAGE_YIELDED
                                                               : DICTATE_PREWARM_WARM);
                     }));
}

dictate_prewarm_status_c dictate_prewarm_stage_e5(const char *stage_mlmodelc_path, size_t expected_total_stages,
                                                  double *out_prewarm_ms, char *err_buf, size_t err_cap) {
    if (out_prewarm_ms)
        *out_prewarm_ms = 0.0;
    if (!stage_mlmodelc_path || !*stage_mlmodelc_path) {
        write_str(err_buf, err_cap, "Stage .mlmodelc path is empty.");
        return DICTATE_PREWARM_ERR_INVALID;
    }
    return static_cast<dictate_prewarm_status_c>(
        ffi_try_code(err_buf, err_cap, DICTATE_PREWARM_ERR_FAILED,
                     "Unknown C++ exception prewarming CoreML stage E5 cache.", [&] {
                         namespace fs = std::filesystem;
                         const fs::path sp(stage_mlmodelc_path);
                         std::error_code ec;
                         if (sp.extension() == ".mlpackage") {
                             write_str(err_buf, err_cap,
                                       "Found uncompiled .mlpackage; compile .mlmodelc on macOS before deploying "
                                       "to iOS.");
                             return int(DICTATE_PREWARM_ERR_MISSING);
                         }
                         if (!fs::is_directory(sp, ec) ||
                             (!fs::is_regular_file(sp / "coremldata.bin", ec) &&
                              !fs::is_regular_file(sp / "model.mil", ec))) {
                             const std::string msg =
                                 std::string("Missing compiled CoreML stage artifacts in ") + stage_mlmodelc_path;
                             write_str(err_buf, err_cap, msg);
                             return int(DICTATE_PREWARM_ERR_MISSING);
                         }
                         const PrewarmResult result =
                             dictate::prewarm_single_coreml_stage(stage_mlmodelc_path, expected_total_stages);
                         if (out_prewarm_ms)
                             *out_prewarm_ms = result.elapsed_ms >= 0.0 ? result.elapsed_ms : 0.0;
                         release_malloc_pages();
                         return int(result.yielded_after_stage ? DICTATE_PREWARM_STAGE_YIELDED
                                                               : DICTATE_PREWARM_WARM);
                     }));
}

void dictate_sync_e5_cache_vault(void) {
    ffi_try_ignore([] { dictate::sync_coreml_e5_cache_vault(); });
}

dictate_engine_c *dictate_engine_create(void) {
    return ffi_try_alloc<dictate_engine_c>([] {
        auto e = std::make_unique<dictate_engine_c>();
        (void)e->reset_session();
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
    if ((engine->ctrl.stream_state.load(std::memory_order_acquire) & dictate_engine_c::kActiveStateMask) != 0u)
        return false;
    TrimGuard trim_guard(engine->ctrl.busy_state);
    if (!trim_guard.acquired())
        return false;
    if ((engine->ctrl.stream_state.load(std::memory_order_acquire) & dictate_engine_c::kActiveStateMask) != 0u)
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

dictate_status_c dictate_engine_reset_inference_cache(dictate_engine_c *engine) {
    if (!engine)
        return DICTATE_INVALID;
    if ((engine->ctrl.stream_state.load(std::memory_order_acquire) & dictate_engine_c::kActiveStateMask) != 0u)
        return DICTATE_BUSY;
    TrimGuard trim_guard(engine->ctrl.busy_state);
    if (!trim_guard.acquired())
        return DICTATE_BUSY;
    if ((engine->ctrl.stream_state.load(std::memory_order_acquire) & dictate_engine_c::kActiveStateMask) != 0u)
        return DICTATE_BUSY;
    if (!engine->model || !engine->model->transcriber)
        return DICTATE_NOT_LOADED;
    try {
        engine->model->transcriber->reset_inference_cache();
        return DICTATE_OK;
    } catch (...) {
        return DICTATE_FAILED;
    }
}

dictate_status_c dictate_engine_load_progress(const dictate_engine_c *engine,
                                              dictate_load_progress_c *out_progress) {
    if (!engine || !out_progress)
        return DICTATE_INVALID;
    const uint64_t packed = engine->telemetry.load_progress_packed.load(std::memory_order_acquire);
    const uint64_t started_ns = engine->telemetry.load_stage_started_ns.load(std::memory_order_acquire);
    const auto p = unpack_load_progress(packed);
    uint32_t elapsed_ms = 0u;
    if (started_ns > 0u && p.phase != uint32_t(DICTATE_LOAD_IDLE) && p.phase != uint32_t(DICTATE_LOAD_READY)) {
        const uint64_t now_ns = monotonic_ns_now();
        if (now_ns > started_ns) {
            const uint64_t delta_ms = (now_ns - started_ns) / 1000000ULL;
            elapsed_ms = static_cast<uint32_t>(std::min<uint64_t>(delta_ms, UINT32_MAX));
        }
    }
    *out_progress = dictate_load_progress_c{
        p.completed,
        p.total,
        p.warm,
        static_cast<dictate_load_phase_c>(std::min<uint32_t>(p.phase, uint32_t(DICTATE_LOAD_READY))),
        elapsed_ms,
    };
    return DICTATE_OK;
}

bool dictate_engine_is_model_loaded(const dictate_engine_c *engine) DICTATE_NONBLOCKING {
    return engine && engine->ctrl.model_loaded.load(std::memory_order_acquire);
}

bool dictate_engine_is_streaming(const dictate_engine_c *engine) DICTATE_NONBLOCKING {
    return engine && engine->is_streaming();
}

uint64_t dictate_engine_stream_id(const dictate_engine_c *engine) DICTATE_NONBLOCKING {
    return engine ? engine->stream_id() : 0u;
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

namespace {
dictate_loaded_model_c *model_load_impl(const char *directory, dictate_precision_c precision, bool allow_dual_buckets,
                                        dictate_load_info_c *out_info, char *err_buf, size_t err_cap,
                                        int *out_err_code, CoreMLLoadProgressFn on_progress, void *progress_ctx) {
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
            make_coreml_transcriber(inspected->bundle_dir, prec, buckets, &*inspected, on_progress, progress_ctx);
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

void engine_load_progress_cb(uint32_t completed, uint32_t total, uint32_t warm, LoadPhase phase, void *ctx) noexcept {
    auto *engine = static_cast<dictate_engine_c *>(ctx);
    if (!engine)
        return;
    const uint32_t next_phase = std::min<uint32_t>(static_cast<uint32_t>(phase), uint32_t(DICTATE_LOAD_READY));
    const uint32_t next_total = std::min<uint32_t>(total, 0xFFFFu);
    const uint32_t next_warm = std::min<uint32_t>(warm, 0xFFFFu);
    const uint32_t next_completed = std::min<uint32_t>(completed, 0xFFFFu);
    uint64_t cur = engine->telemetry.load_progress_packed.load(std::memory_order_acquire);
    for (;;) {
        const auto prev = unpack_load_progress(cur);
        // Reject stale out-of-order updates from slower parallel stage workers.
        if (next_phase < prev.phase && prev.phase != uint32_t(DICTATE_LOAD_IDLE))
            return;
        if (next_phase == prev.phase && next_completed < prev.completed)
            return;
        const uint32_t merged_total = std::max(prev.total, next_total);
        const uint32_t merged_warm = std::max(prev.warm, next_warm);
        const uint32_t merged_completed = std::max(prev.completed, next_completed);
        const uint64_t next = pack_load_progress(merged_completed, merged_total, merged_warm, next_phase);
        if (next == cur)
            return;
        if (engine->telemetry.load_progress_packed.compare_exchange_weak(cur, next, std::memory_order_acq_rel,
                                                                         std::memory_order_acquire)) {
            if (merged_completed != prev.completed || next_phase != prev.phase)
                engine->telemetry.load_stage_started_ns.store(monotonic_ns_now(), std::memory_order_release);
            return;
        }
    }
}
} // namespace

dictate_loaded_model_c *dictate_model_load(const char *directory, dictate_precision_c precision,
                                           bool allow_dual_buckets, dictate_load_info_c *out_info, char *err_buf,
                                           size_t err_cap, int *out_err_code) {
    return model_load_impl(directory, precision, allow_dual_buckets, out_info, err_buf, err_cap, out_err_code, nullptr,
                           nullptr);
}

void dictate_model_destroy(dictate_loaded_model_c *model) {
    if (!model)
        return;
    ffi_try_ignore([&] {
        delete model;
        release_malloc_pages();
    });
}

dictate_status_c dictate_engine_exchange_model(dictate_engine_c *engine, dictate_loaded_model_c **incoming,
                                               dictate_loaded_model_c **retired, char *error,
                                               size_t error_capacity) {
    write_str(error, error_capacity, {});
    if (incoming && retired && incoming == retired) {
        write_str(error, error_capacity, "Incoming and retired model pointers must not alias.");
        return DICTATE_INVALID;
    }
    if (retired)
        *retired = nullptr;
    if (!engine || !incoming || !retired) {
        write_str(error, error_capacity,
                  !engine ? "Engine handle is null."
                          : (!incoming ? "Incoming model pointer slot is null." : "Retired model pointer slot is null."));
        return DICTATE_INVALID;
    }
    BusyOpGuard op_guard(engine->ctrl.busy_state);
    if (!op_guard.acquired()) {
        write_str(error, error_capacity, "Engine is busy trimming scratch memory.");
        return DICTATE_BUSY;
    }
    if ((engine->ctrl.stream_state.load(std::memory_order_acquire) & dictate_engine_c::kActiveProducerBit) != 0u) {
        write_str(error, error_capacity, "Stream producer is still active.");
        return DICTATE_BUSY;
    }
    dictate_loaded_model_c *new_model = *incoming;
    try {
        if (new_model && new_model->transcriber && !engine->vocab_path.empty()) {
            new_model->transcriber->set_vocab(engine->vocab_path);
        }
        if (!engine->reset_session()) {
            write_str(error, error_capacity, "Stream producer is still active.");
            return DICTATE_BUSY;
        }
        *retired = engine->model.release();
        engine->model.reset(new_model);
        *incoming = nullptr;
        const bool loaded = engine->model && engine->model->transcriber != nullptr;
        engine->ctrl.model_loaded.store(loaded, std::memory_order_release);
        return DICTATE_OK;
    } catch (const std::exception &e) {
        write_str(error, error_capacity, e.what());
        return DICTATE_FAILED;
    } catch (...) {
        write_str(error, error_capacity, "Unknown error exchanging model.");
        return DICTATE_FAILED;
    }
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
        engine->reset_load_progress(DICTATE_LOAD_CHECKING_CACHE, monotonic_ns_now());
        int err_code = 0;
        dictate_loaded_model_c *loaded =
            model_load_impl(directory, precision, allow_dual_buckets, out_info, err_buf, err_cap, &err_code,
                            &engine_load_progress_cb, engine);
        if (!loaded) {
            engine->complete_load_progress(DICTATE_LOAD_IDLE);
            return err_code != 0 ? err_code : 5;
        }
        char exch_err[512]{};
        dictate_loaded_model_c *retired = nullptr;
        const dictate_status_c st =
            dictate_engine_exchange_model(engine, &loaded, &retired, exch_err, sizeof(exch_err));
        dictate_model_destroy(retired);
        if (st != DICTATE_OK) {
            dictate_model_destroy(loaded);
            if (out_info)
                *out_info = {};
            engine->complete_load_progress(DICTATE_LOAD_IDLE);
            write_str(err_buf, err_cap,
                      exch_err[0] != char(0) ? std::string_view(exch_err)
                                             : std::string_view("Failed to apply vocabulary to loaded model."));
            return 6;
        }
        engine->complete_load_progress(DICTATE_LOAD_READY);
        write_str(err_buf, err_cap, {});
        return 0;
    });
}

void dictate_engine_unload(dictate_engine_c *engine) {
    if (!engine)
        return;
    ffi_try_ignore([&] {
        dictate_loaded_model_c *incoming = nullptr;
        dictate_loaded_model_c *retired = nullptr;
        if (dictate_engine_exchange_model(engine, &incoming, &retired, nullptr, 0) == DICTATE_OK)
            dictate_model_destroy(retired);
    });
    engine->complete_load_progress(DICTATE_LOAD_IDLE);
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
        if (!engine->reset_session(/*reserve_audio=*/true)) {
            write_str(err_buf, err_cap, "Previous stream producer is still active.");
            return 10;
        }
        if (engine->stream_gen_exhausted()) {
            write_str(err_buf, err_cap, "Stream generation exhausted.");
            return 10;
        }
        const uint64_t next_epoch =
            engine->advance_reset_state(static_cast<uint64_t>(engine->audio_ring.write_cursor()));
        engine->active_segment_epoch = next_epoch;
        engine->credited_cursor = static_cast<uint64_t>(engine->audio_ring.write_cursor());
        engine->model->transcriber->set_active_languages(active_mask);
        engine->model->transcriber->set_clean_mode(clean_mode);
        engine->session_language = Language::detect;
        if (engine->begin_stream_binding() == 0u) {
            write_str(err_buf, err_cap, "Stream generation exhausted or producer active.");
            return 10;
        }
        started = true;
        return 0;
    });
    if (!started) {
        if (engine->stop_and_quiesce_producers().quiescent)
            engine->clear_closed_binding();
    }
    return rc;
}

size_t dictate_engine_push_for_stream(dictate_engine_c *engine, uint64_t stream_id, const float *pcm, size_t count,
                                      float rms) DICTATE_NONBLOCKING {
    if (!engine || !pcm || count == 0 || stream_id == 0u || stream_id > dictate_engine_c::kMaxStreamGen)
        return 0;
    const uint64_t expected = (stream_id << dictate_engine_c::kGenShift) | dictate_engine_c::kAcceptingBit;
    uint64_t cur = expected;
    if (!engine->ctrl.stream_state.compare_exchange_strong(cur, expected | dictate_engine_c::kActiveProducerBit,
                                                            std::memory_order_acq_rel, std::memory_order_acquire)) {
        return 0;
    }
    const size_t kept = engine->audio_ring.push_sanitized(pcm, count);
    if (kept < count) {
        engine->telemetry.stream_dropped_samples.fetch_add(uint64_t(count - kept), std::memory_order_relaxed);
    }
    if (kept > 0) {
        if (rms >= 0.f && detail::is_finite_f32(rms) && kept == count) {
            engine->telemetry.latest_rms.store(rms, std::memory_order_relaxed);
        } else {
            engine->telemetry.latest_rms.store(detail::rms_unit_f32(pcm, kept), std::memory_order_relaxed);
        }
    }
    engine->ctrl.stream_state.fetch_and(~dictate_engine_c::kActiveProducerBit, std::memory_order_release);
    return kept;
}

size_t dictate_engine_push_audio(dictate_engine_c *engine, const float *samples, size_t count,
                                 float precomputed_rms) DICTATE_NONBLOCKING {
    if (!engine || !samples || count == 0)
        return 0;
    const uint64_t st = engine->ctrl.stream_state.load(std::memory_order_acquire);
    if ((st & dictate_engine_c::kAcceptingBit) == 0u ||
        (st & (dictate_engine_c::kActiveProducerBit | dictate_engine_c::kCloseRequestedBit)) != 0u) {
        return 0;
    }
    return dictate_engine_push_for_stream(engine, dictate_engine_c::extract_gen(st), samples, count, precomputed_rms);
}

dictate_status_c dictate_engine_close_input(dictate_engine_c *engine, uint64_t stream_id) {
    if (!engine)
        return DICTATE_INVALID;
    if (stream_id == 0u || stream_id > dictate_engine_c::kMaxStreamGen)
        return DICTATE_STALE;
    uint64_t cur = engine->ctrl.stream_state.load(std::memory_order_acquire);
    for (;;) {
        if (dictate_engine_c::extract_gen(cur) != stream_id ||
            (cur & (dictate_engine_c::kAcceptingBit | dictate_engine_c::kCloseRequestedBit)) == 0u) {
            return DICTATE_STALE;
        }
        const uint64_t next = (cur & ~dictate_engine_c::kAcceptingBit) | dictate_engine_c::kCloseRequestedBit;
        if (cur == next) {
            return (cur & dictate_engine_c::kActiveProducerBit) != 0u ? DICTATE_BUSY : DICTATE_OK;
        }
        if (engine->ctrl.stream_state.compare_exchange_strong(cur, next, std::memory_order_acq_rel,
                                                              std::memory_order_acquire)) {
            return (next & dictate_engine_c::kActiveProducerBit) != 0u ? DICTATE_BUSY : DICTATE_OK;
        }
    }
}

dictate_status_c dictate_engine_poll_stream(dictate_engine_c *engine, uint64_t stream_id, dictate_poll_gate_c *gate,
                                            dictate_poll_snapshot_c *out) {
    if (out)
        *out = {};
    if (!engine || !out)
        return DICTATE_INVALID;
    if (!gate && stream_id == 0u) {
        run_snapshot_op(engine, out, /*finished_on_error=*/false, "Internal error polling stream.", [&] {
            engine->drain_coherent();
            const bool active = engine->is_streaming();
            const double audio_sec = double(engine->audio.end()) / double(audio::sample_rate);
            if (!active || !engine->model || !engine->model->transcriber) {
                engine->fill_snapshot(*out, /*finished=*/true, /*ran_inference=*/false, 0.f, audio_sec, {});
                return;
            }
            engine->run_poll_step(*out);
        });
        return DICTATE_OK;
    }
    if (!gate)
        return DICTATE_INVALID;
    BusyOpGuard op_guard(engine->ctrl.busy_state);
    if (!op_guard.acquired()) {
        engine->write_error_snapshot(*out, /*finished=*/false, /*use_reset_epoch=*/true,
                                     "Engine is busy trimming scratch memory.");
        return DICTATE_BUSY;
    }
    const uint64_t initial_st = engine->ctrl.stream_state.load(std::memory_order_acquire);
    if (stream_id == 0u || stream_id > dictate_engine_c::kMaxStreamGen ||
        dictate_engine_c::extract_gen(initial_st) != stream_id ||
        (initial_st & (dictate_engine_c::kAcceptingBit | dictate_engine_c::kCloseRequestedBit)) == 0u) {
        engine->write_error_snapshot(*out, /*finished=*/false, /*use_reset_epoch=*/true,
                                     "Stream binding is stale.");
        return DICTATE_STALE;
    }
    try {
        // Consume credits once before reading write_cursor (acquire synchronizes with producer push -> gate arrive).
        const size_t consumed = dictate_consume_pending_samples(gate, nullptr);
        const uint64_t write_cur = static_cast<uint64_t>(engine->audio_ring.write_cursor());
        engine->advance_credited_cursor(uint64_t(consumed), write_cur);

        constexpr int kMaxDrainRetries = 4;
        for (int attempt = 0; attempt < kMaxDrainRetries; ++attempt) {
            engine->apply_pending_segment_reset(/*allow_while_stopping=*/true);
            const uint64_t cur_st = engine->ctrl.stream_state.load(std::memory_order_acquire);
            if (dictate_engine_c::extract_gen(cur_st) != stream_id ||
                (cur_st & (dictate_engine_c::kAcceptingBit | dictate_engine_c::kCloseRequestedBit)) == 0u) {
                engine->write_error_snapshot(*out, /*finished=*/false, /*use_reset_epoch=*/true,
                                             "Stream binding is stale.");
                return DICTATE_STALE;
            }
            const SegmentResetState rs = engine->ctrl.reset_state.load(std::memory_order_acquire);
            if (rs.epoch > engine->active_segment_epoch)
                continue;
            (void)engine->audio_ring.drain_up_to(engine->audio, static_cast<size_t>(engine->credited_cursor));
            if (engine->ctrl.reset_state.load(std::memory_order_acquire).epoch > engine->active_segment_epoch) {
                engine->apply_pending_segment_reset(/*allow_while_stopping=*/true);
                continue;
            }
            break;
        }
        if (!engine->model || !engine->model->transcriber) {
            const double audio_sec = double(engine->audio.end()) / double(audio::sample_rate);
            engine->fill_snapshot(*out, /*finished=*/true, /*ran_inference=*/false, 0.f, audio_sec,
                                  "No model loaded.");
            return DICTATE_NOT_LOADED;
        }
        engine->run_poll_step(*out);
        return DICTATE_OK;
    } catch (const std::exception &e) {
        engine->write_error_snapshot(*out, /*finished=*/false, /*use_reset_epoch=*/false, e.what());
        return DICTATE_FAILED;
    } catch (...) {
        engine->write_error_snapshot(*out, /*finished=*/false, /*use_reset_epoch=*/false,
                                     "Internal error polling credited stream.");
        return DICTATE_FAILED;
    }
}

void dictate_engine_stop_stream(dictate_engine_c *engine, dictate_poll_snapshot_c *out_snapshot) {
    run_snapshot_op(engine, out_snapshot, /*finished_on_error=*/true, "Internal error stopping stream.", [&] {
        const auto q = engine->stop_and_quiesce_producers();
        if (!q.quiescent) {
            engine->write_error_snapshot(*out_snapshot, /*finished=*/false, /*use_reset_epoch=*/true,
                                         "Stream producer is still active.");
            return;
        }
        engine->telemetry.latest_rms.store(0.f, std::memory_order_relaxed);
        if (q.was_open)
            (void)engine->audio_ring.drain(engine->audio);
        engine->apply_pending_segment_reset(/*allow_while_stopping=*/q.was_open);
        engine->clear_closed_binding();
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
            // Zero-cost current-window full-context reconciliation: whenever the active utterance window has not
            // undergone a mid-utterance sliding trim (`can_reconcile_current_window`), the whole-window hypothesis
            // (step.words, or cached_words when no unheard audio arrived after the last live evaluation) saw 100%
            // bidirectional context, upgrading any early partial-context live commit ('principle' -> 'principles,')
            // even after leading silence or a prior compact_pause utterance advanced stream.offset() > 0.
            engine->metrics.stop_reconciled_words = 0;
            const auto &full_words = !step.words.empty() ? step.words : cached_words;
            if (engine->can_reconcile_current_window && !full_words.empty() && full_words.front().end_sample > 0 &&
                engine->reconcile_byte_offset <= engine->session_committed.size() &&
                engine->reconcile_conf_offset <= engine->session_committed_confs.size()) {
                const size_t tail_conf_count = engine->session_committed_confs.size() - engine->reconcile_conf_offset;
                const std::string full_joined = join_words(full_words);
                const auto full_tokens = split_words(full_joined);
                if (full_tokens.size() + 1 >= tail_conf_count) {
                    std::string_view tail_view_str =
                        std::string_view(engine->session_committed).substr(engine->reconcile_byte_offset);
                    while (!tail_view_str.empty() && tail_view_str.front() == ' ')
                        tail_view_str.remove_prefix(1);
                    const auto prev_words = split_words(tail_view_str);
                    // Conservation guard: never replace a non-empty committed transcript with one dropping > 25% of
                    // the committed word count (e.g. a mid-sentence code-switch pass that dropped L1 or L2).
                    const bool shrinks_severely = !prev_words.empty() && full_tokens.size() * 4 < prev_words.size() * 3;
                    if (!shrinks_severely) {
                        if (full_joined != tail_view_str) {
                            const size_t min_n = std::min(prev_words.size(), full_tokens.size());
                            size_t pref = 0;
                            while (pref < min_n && prev_words[pref] == full_tokens[pref])
                                ++pref;
                            size_t suff = 0;
                            while (suff < (min_n - pref) &&
                                   prev_words[prev_words.size() - 1 - suff] ==
                                       full_tokens[full_tokens.size() - 1 - suff])
                                ++suff;
                            engine->metrics.stop_reconciled_words =
                                uint64_t(std::max(prev_words.size() - pref - suff, full_tokens.size() - pref - suff));
                            std::string rebuilt = engine->session_committed.substr(0, engine->reconcile_byte_offset);
                            if (!rebuilt.empty() && rebuilt.back() != ' ' && !full_joined.empty())
                                rebuilt.push_back(' ');
                            rebuilt.append(full_joined);
                            engine->session_committed = std::move(rebuilt);
                        }
                        engine->session_committed_confs.resize(engine->reconcile_conf_offset);
                        engine->session_committed_confs.reserve(engine->reconcile_conf_offset + full_tokens.size());
                        for (const auto &w : full_words) {
                            const float conf = std::clamp(w.confidence, 0.f, 1.f);
                            const size_t n_tok = split_words(w.text).size();
                            for (size_t k = 0; k < n_tok; ++k)
                                engine->session_committed_confs.push_back(conf);
                        }
                    }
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
        (void)engine->reset_session();
    } catch (...) {
        if (engine->stop_and_quiesce_producers().quiescent)
            engine->clear_closed_binding();
    }
}

uint64_t dictate_engine_reset_segment(dictate_engine_c *engine) DICTATE_NONBLOCKING {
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

void dictate_poll_snapshot_free(dictate_poll_snapshot_c *snapshot) {
    if (!snapshot)
        return;
    std::free(snapshot->committed_text);
    std::free(snapshot->tentative_text);
    std::free(snapshot->committed_confidences);
    std::free(snapshot->tentative_confidences);
    *snapshot = {};
}

int dictate_engine_transcribe_wav(dictate_engine_c *engine, const char *wav_path, const char *language_code,
                                  bool clean_mode, dictate_batch_result_c *out_result, char *err_buf, size_t err_cap) {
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
        const Language eff_lang = Language::detect;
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

void dictate_batch_result_free(dictate_batch_result_c *result) {
    if (!result)
        return;
    std::free(result->text);
    *result = {};
}

int dictate_inspect_plan(const char *model_dir, dictate_precision_c precision, const char *bucket_name,
                         dictate_plan_stats_c *out_stats, char *err_buf, size_t err_cap) {
    if (out_stats)
        *out_stats = {};
    if (!model_dir || !*model_dir) {
        write_str(err_buf, err_cap, "Model directory path is empty.");
        return 30;
    }
    if (precision != DICTATE_PRECISION_Q4) {
        write_str(err_buf, err_cap, "Invalid precision; expected Q4 (0).");
        return 31;
    }
    try {
        const std::string bucket = (bucket_name && *bucket_name) ? std::string(bucket_name) : std::string("encoder_t112");
        if (bucket != "encoder" && bucket != "encoder_t32" && bucket != "encoder_t112") {
            const std::string msg =
                "Unknown bucket '" + bucket + "'; expected encoder, encoder_t32, or encoder_t112.";
            write_str(err_buf, err_cap, msg);
            return 31;
        }
        const CoreMLPlanStats stats = inspect_coreml_plan(model_dir, Precision::q4, bucket);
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
        write_str(err_buf, err_cap, e.what());
        return 33;
    } catch (...) {
        release_malloc_pages();
        constexpr const char *kMsg = "Unknown error inspecting CoreML plan.";
        if (out_stats) {
            out_stats->available = false;
            write_str(out_stats->error_message, sizeof(out_stats->error_message), kMsg);
        }
        write_str(err_buf, err_cap, kMsg);
        return 33;
    }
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
    const dictate_loaded_model_c *m = engine->model.get();
    const char *const resolved_bucket =
        (bucket_name && *bucket_name) ? bucket_name : (m->loaded_has_shared ? "encoder" : "encoder_t112");
    return dictate_inspect_plan(m->loaded_dir.c_str(), static_cast<dictate_precision_c>(m->loaded_precision),
                                resolved_bucket, out_stats, err_buf, err_cap);
}


} // extern "C"

namespace dictate::detail {
void reset_segment_at_for_test(::dictate_engine_c *engine, size_t target_write_cursor) {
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
    (void)e->reset_session();
    return e.release();
}

void test_set_engine_stream_gen(::dictate_engine_c *e, uint64_t gen) {
    if (!e)
        return;
    e->ctrl.stream_state.store((gen & ::dictate_engine_c::kMaxStreamGen) << ::dictate_engine_c::kGenShift,
                               std::memory_order_release);
}

uint64_t test_max_stream_gen() { return ::dictate_engine_c::kMaxStreamGen; }

bool test_try_acquire_producer(::dictate_engine_c *e, uint64_t stream_id) {
    if (!e || stream_id == 0u || stream_id > ::dictate_engine_c::kMaxStreamGen)
        return false;
    const uint64_t expected = (stream_id << ::dictate_engine_c::kGenShift) | ::dictate_engine_c::kAcceptingBit;
    uint64_t cur = expected;
    return e->ctrl.stream_state.compare_exchange_strong(cur, expected | ::dictate_engine_c::kActiveProducerBit,
                                                        std::memory_order_acq_rel, std::memory_order_acquire);
}

void test_release_producer(::dictate_engine_c *e) {
    if (!e)
        return;
    e->ctrl.stream_state.fetch_and(~::dictate_engine_c::kActiveProducerBit, std::memory_order_release);
}

void test_emit_load_progress(::dictate_engine_c *e, uint32_t completed, uint32_t total, uint32_t warm,
                             dictate_load_phase_c phase) {
    if (!e)
        return;
    engine_load_progress_cb(completed, total, warm, static_cast<LoadPhase>(phase), e);
}
} // namespace dictate::detail
