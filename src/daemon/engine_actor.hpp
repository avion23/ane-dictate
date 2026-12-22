#pragma once

#include "asr/transcriber.hpp"
#include "core/diag_trace.hpp"
#include "core/spsc_queue.hpp"
#include "core/stream.hpp"
#include "core/types.hpp"
#include "core/voice_commands.hpp"
#include "daemon/hotkey_mailbox.hpp"
#include "daemon/ports.hpp"
#include "daemon/session_fsm.hpp"
#include "platform/hud.hpp"
#include "platform/recorder.hpp"
#include "platform/wake_signal.hpp"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace dictate {

inline constexpr int32_t clamp_i32(size_t v) noexcept {
    constexpr size_t kMax = static_cast<size_t>(std::numeric_limits<int32_t>::max());
    return v > kMax ? std::numeric_limits<int32_t>::max() : static_cast<int32_t>(v);
}

inline constexpr int32_t clamp_ms_i32(double ms) noexcept {
    if (!(ms > 0.0))
        return 0;
    if (ms >= double(std::numeric_limits<int32_t>::max()))
        return std::numeric_limits<int32_t>::max();
    return static_cast<int32_t>(ms + 0.5);
}

inline constexpr std::string_view pass_diag_tag(LiveStream::Pass pass) noexcept {
    switch (pass) {
    case LiveStream::Pass::tick:
        return "tick";
    case LiveStream::Pass::long_cut:
        return "long_cut";
    case LiveStream::Pass::finish:
        return "finish";
    }
    return "unknown";
}

static_assert(clamp_i32(42) == 42 && clamp_ms_i32(-1.0) == 0 && clamp_ms_i32(12.6) == 13 &&
              pass_diag_tag(LiveStream::Pass::finish) == "finish");

// Single-owner model + recorder + FSM state; mutated exclusively on EngineActor's thread.
// `state_mirror_` publishes atomic state transitions and `diag_trace_` records wait-free operational
// telemetry so STATUS, TRACE, and hotkey cancel checks remain strictly lock-free.
struct Engine {
    Transcriber &transcriber;
    RecorderPort recorder;
    const Language language;
    const LanguageMask active_languages;
    std::string vocab_path;

  private:
    DaemonSessionFSM fsm_;
    bool scratch_dirty_ = false; // EngineActor thread only
    alignas(128) std::atomic<SessionState> state_mirror_{SessionState::idle};
    std::atomic<bool> ax_trusted_{false};
    DiagTraceRing<256> diag_trace_;

  public:
    Engine(Transcriber &t, RecorderPort r, Language lang, std::string vocab = {},
           LanguageMask active_langs = LanguageMask::all_supported())
        : transcriber(t), recorder(std::move(r)), language(lang), active_languages(active_langs),
          vocab_path(std::move(vocab)) {}

    void record_diag(DiagKind kind, int32_t arg0 = 0, int32_t arg1 = 0, std::string_view tag = {},
                     uint8_t flags = 0) noexcept {
        diag_trace_.record(diag_monotonic_us(), kind, arg0, arg1, tag, flags);
    }

    std::string diag_trace_json() const;

    SessionEffects transition(SessionEvent event) {
        const auto fx = fsm_.transition(event);
        state_mirror_.store(fsm_.state(), std::memory_order_release);
        return fx;
    }

    SessionState session_state() const { return fsm_.state(); }
    bool is_recording() const { return state_mirror_.load(std::memory_order_acquire) != SessionState::idle; }
    Recorder::CaptureState capture_state() const noexcept { return recorder.capture_state(); }
    void set_accessibility_trusted(bool trusted) noexcept { ax_trusted_.store(trusted, std::memory_order_release); }
    bool accessibility_trusted_snapshot() const noexcept { return ax_trusted_.load(std::memory_order_acquire); }

    bool is_live() const {
        const SessionState s = state_mirror_.load(std::memory_order_acquire);
        return s == SessionState::live_active || s == SessionState::live_finalizing;
    }

    void log_pass(const char *source, size_t samples, Clock::time_point start) const;
    bool scratch_dirty() const noexcept { return scratch_dirty_; }
    void trim_idle_scratch() noexcept;
    std::string transcribe(const std::vector<float> &samples, Language lang, const char *source);
    // One model pass of live dictation; a tick, one of ten a second, is not logged.
    std::vector<Word> live_words(const float *samples, size_t n, LiveStream::Pass pass);
};

struct SocketCall {
    enum class Kind : uint8_t { start, stop, transcribe, reload_vocab };
    uint64_t request_id = 0;
    uint64_t seq = 0;
    uint64_t abort_watermark = 0;
    Kind kind = Kind::start;
    Language lang = Language::detect;
    LanguageMask active_languages = LanguageMask::all_supported();
    std::string arg;
    std::string reply;
};

// Single-owner actor thread driving live dictation sessions and handling serialized async socket RPCs without locks.
// Fixed-size owned SocketCall pool (`max_pending_calls = 4`) transfers exclusive slot ownership via two wait-free
// SPSC index rings and wakes the reactor via one persistent EVFILT_USER (zero per-call WakeSignal/kqueue fds).
class EngineActor {
  public:
    static constexpr size_t max_pending_calls = 4;

  private:
    struct SpanEmit {
        size_t delta_words = 0;
        size_t erased_clusters = 0;
        TextInjectionMode mode = TextInjectionMode::none;
        VoiceEditAction action{};
    };

    struct EmitResult {
        bool ok = true;
        size_t delta_words = 0;
        size_t erased_clusters = 0;
        TextInjectionMode mode = TextInjectionMode::none;
        VoiceEditAction action{};
    };

    Engine &engine_;
    Hud *hud_ = nullptr;
    const size_t max_samples_;
    const bool voice_commands_;
    const Clock::duration idle_trim_delay_;
    LiveOutputPort output_{};
    bool untrusted_logged_ = false;              // actor thread only
    size_t untyped_bytes_ = 0;                   // actor thread only
    std::vector<std::string> untyped_commits_{}; // actor thread only
    size_t socket_start_dropped_ = 0;            // actor thread only
    size_t socket_last_recoveries_ = 0;          // actor thread only
    bool socket_route_grace_ = true;             // actor thread only
    VoiceCommandProcessor voice_cmd_;            // actor thread only
    std::shared_ptr<WakeSignal> wake_;
    std::shared_ptr<WakeSignal> modifier_release_wake_;
    std::shared_ptr<HotkeyMailbox> mailbox_;
    ReactorWake completion_wake_;
    std::array<SocketCall, max_pending_calls> call_pool_{};
    std::array<bool, max_pending_calls> slot_in_use_{}; // reactor thread only
    uint64_t next_dispatch_seq_ = 0;                    // reactor thread only
    uint64_t reactor_abort_seq_ = 0;                    // reactor thread only
    SpscRing<uint8_t, max_pending_calls> submit_queue_;
    SpscRing<uint8_t, max_pending_calls> complete_queue_;
    alignas(128) std::atomic<uint64_t> abort_seq_{0};
    alignas(128) std::atomic<uint64_t> handled_abort_seq_{0};
    std::function<void()> on_empty_pop_;
    std::thread thread_;

    bool abort_pending() const noexcept {
        return abort_seq_.load(std::memory_order_acquire) > handled_abort_seq_.load(std::memory_order_relaxed);
    }

    bool has_pending_work() const noexcept {
        return !submit_queue_.empty() || mailbox_->requested() || abort_pending();
    }

    bool is_cancelled() const noexcept { return mailbox_->cancelled() || abort_pending(); }

    void apply_hud_effects(const SessionEffects &fx, bool allow_hud_set = true);
    void clear_untyped_commits() noexcept;
    void notify_accessibility_untrusted();
    SpanEmit apply_and_type_span(const std::string &span, size_t &typed_words);
    EmitResult emit_live_text(const std::string &text, size_t &typed_words, bool record_commits);
    bool record_audio_health(size_t &last_dropped, size_t &last_recoveries) noexcept;
    std::string handle_socket_call(const SocketCall &call);
    void abort_socket_recording(size_t drained, std::string_view tag);
    void execute_abort(uint64_t target);
    bool handle_pending_abort();
    void drain_socket_calls();
    void cancel(std::string_view error_msg = {});
    void cancel_on_mailbox_request(HotkeyRequest req);
    bool poll_finalize_preempted();
    void finish(LiveStream &stream, size_t typed_words, size_t &last_dropped, size_t &last_recoveries);
    void session();
    void wait_while_socket_recording();
    void wait_while_idle();
    void run();

  public:
    struct Config {
        size_t max_samples = 0;
        bool voice_commands = false;
        Clock::duration idle_trim_delay{};
    };

    EngineActor(Engine &engine, Hud *hud, Config config, std::shared_ptr<WakeSignal> wake, ReactorWake completion_wake,
                std::function<void()> on_empty_pop = {}, std::shared_ptr<WakeSignal> modifier_release_wake = nullptr,
                LiveOutputPort output = {});

    EngineActor(const EngineActor &) = delete;
    EngineActor &operator=(const EngineActor &) = delete;

    ~EngineActor();

    const std::shared_ptr<HotkeyMailbox> &mailbox() const { return mailbox_; }

    // Reactor-thread-only: submits an async command into the fixed-size pool without blocking.
    // Returns false immediately when all `max_pending_calls` slots are in flight.
    bool submit(uint64_t request_id, SocketCall::Kind kind, Language lang = Language::detect, std::string arg = {},
                LanguageMask active_languages = LanguageMask::all_supported());

    // Reactor-thread-only: acknowledges ABORT immediately without waiting on inference or consuming a pool slot.
    void request_abort() noexcept {
        reactor_abort_seq_ = ++next_dispatch_seq_;
        abort_seq_.store(reactor_abort_seq_, std::memory_order_release);
        wake_->signal();
    }

    bool abort_pending_for_status() const noexcept {
        const uint64_t req = abort_seq_.load(std::memory_order_acquire);
        const uint64_t done = handled_abort_seq_.load(std::memory_order_acquire);
        return req > done;
    }

    // Reactor-thread-only: drains completed pool slots and invokes `on_complete(request_id, reply)`.
    template <typename OnComplete> void drain_completions(OnComplete &&on_complete) {
        uint8_t slot_idx = 0;
        while (complete_queue_.try_pop(slot_idx)) {
            if (slot_idx >= max_pending_calls)
                continue;
            SocketCall &slot = call_pool_[slot_idx];
            const uint64_t req_id = slot.request_id;
            std::string reply = std::move(slot.reply);
            slot.request_id = 0;
            slot.reply.clear();
            slot_in_use_[slot_idx] = false;
            on_complete(req_id, std::move(reply));
        }
    }
};

} // namespace dictate
