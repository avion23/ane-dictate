#include "daemon/server.hpp"

#include "asr/transcriber.hpp"
#include "core/audio_io.hpp"
#include "core/diag_trace.hpp"
#include "core/spsc_queue.hpp"
#include "core/stream.hpp"
#include "core/voice_commands.hpp"
#include "daemon/ipc.hpp"
#include "daemon/session_fsm.hpp"
#include "platform/hud.hpp"
#include "platform/macos.hpp"
#include "platform/recorder.hpp"
#include "platform/wake_signal.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <limits>
#include <malloc/malloc.h>
#include <memory>
#include <optional>
#include <pthread/qos.h>
#include <stdexcept>
#include <sys/event.h>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <utility>

namespace dictate {
namespace {
using ipc::ClientReactor;
using ipc::Clock;
using ipc::Fd;
using ipc::Listener;
using ipc::system_error;

constexpr int signals[] = {SIGINT, SIGTERM};
constexpr uintptr_t shutdown_event_ident = 1;
constexpr uintptr_t completion_event_ident = 2;
constexpr auto audio_stall = std::chrono::milliseconds(3000);
constexpr auto audio_startup_stall = std::chrono::milliseconds(5000);
constexpr size_t max_untyped_live_bytes = 16384;
static_assert(stream_rate == audio::sample_rate && window_limit < max_piece_samples);

// Splits "WORD rest" at the first space.
std::pair<std::string_view, std::string_view> head(std::string_view s) {
    const auto space = s.find(' ');
    if (space == std::string_view::npos)
        return {s, {}};
    return {s.substr(0, space), trim(s.substr(space + 1))};
}

Language language_or(std::string_view code, Language fallback) {
    if (code.empty())
        return fallback;
    const auto language = parse_language(code);
    if (!language)
        throw std::runtime_error("unknown language '" + std::string(code) + "'");
    return *language;
}

constexpr int32_t clamp_i32(size_t v) noexcept {
    constexpr size_t kMax = static_cast<size_t>(std::numeric_limits<int32_t>::max());
    return v > kMax ? std::numeric_limits<int32_t>::max() : static_cast<int32_t>(v);
}

int32_t clamp_ms_i32(double ms) noexcept {
    if (!(ms > 0.0))
        return 0;
    if (ms >= double(std::numeric_limits<int32_t>::max()))
        return std::numeric_limits<int32_t>::max();
    return static_cast<int32_t>(ms + 0.5);
}

std::string_view pass_diag_tag(LiveStream::Pass pass) noexcept {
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

// Collapses pretty-printed JSON whitespace to a single wire line while preserving RFC 8259 validity
// (all newlines inside JSON strings are already escaped as "\\n" by format_diag_trace_json).
std::string compact_single_line_json(std::string json) {
    for (char &c : json) {
        if (c == '\n' || c == '\r')
            c = ' ';
    }
    while (!json.empty() && json.back() == ' ')
        json.pop_back();
    return json;
}

// Lightweight non-owning adapter over Recorder so production runs zero-indirection calls and unit tests can
// drive the real EngineActor/Daemon/ClientReactor without CoreAudio hardware.
struct RecorderPort {
    using OpFn = std::function<bool(std::string_view cmd, SampleWindow::Mode mode, size_t arg,
                                    Recorder::AudioSlice *out_slice, std::vector<float> *out_samples,
                                    size_t *out_count, Recorder::CaptureState *out_state)>;
    using WaitFn = std::function<Recorder::Wake(size_t until_sample, Clock::time_point deadline,
                                              const std::function<bool()> &interrupted)>;

    Recorder *real = nullptr;
    OpFn op;
    WaitFn wait_fn;

    static RecorderPort from_recorder(Recorder &r) noexcept {
        RecorderPort port;
        port.real = &r;
        return port;
    }

    void start(SampleWindow::Mode mode) const {
        if (real) {
            real->start(mode);
            return;
        }
        if (op && !op("start", mode, 0, nullptr, nullptr, nullptr, nullptr))
            throw std::runtime_error("test recorder start failed");
    }

    std::vector<float> stop() const {
        if (real)
            return real->stop();
        std::vector<float> out;
        if (op)
            (void)op("stop", SampleWindow::Mode::unbounded, 0, nullptr, &out, nullptr, nullptr);
        return out;
    }

    void abort() const {
        if (real) {
            real->abort();
            return;
        }
        if (op)
            (void)op("abort", SampleWindow::Mode::unbounded, 0, nullptr, nullptr, nullptr, nullptr);
    }

    Recorder::AudioSlice freeze_slice_from(size_t from) const {
        if (real)
            return real->freeze_slice_from(from);
        Recorder::AudioSlice slice;
        if (op)
            (void)op("freeze_slice_from", SampleWindow::Mode::unbounded, from, &slice, nullptr, nullptr, nullptr);
        return slice;
    }

    void finish_stop() const {
        if (real) {
            real->finish_stop();
            return;
        }
        if (op)
            (void)op("finish_stop", SampleWindow::Mode::unbounded, 0, nullptr, nullptr, nullptr, nullptr);
    }

    Recorder::AudioSlice slice_from(size_t from) const {
        if (real)
            return real->slice_from(from);
        Recorder::AudioSlice slice;
        if (op)
            (void)op("slice_from", SampleWindow::Mode::unbounded, from, &slice, nullptr, nullptr, nullptr);
        return slice;
    }

    struct AudioWindow {
        std::vector<float> owned;
        SampleWindow::AudioView view{};
    };

    AudioWindow view_from(size_t from) const {
        if (real)
            return {{}, real->view_from(from)};
        AudioWindow out;
        auto slice = slice_from(from);
        out.owned = std::move(slice.samples);
        out.view = {out.owned.empty() ? nullptr : out.owned.data(), out.owned.size(), slice.start, slice.end};
        return out;
    }

    size_t drain() const {
        if (real)
            return real->drain();
        return slice_from(std::numeric_limits<size_t>::max()).end;
    }

    void discard_before(size_t abs_sample) const {
        if (real) {
            real->discard_before(abs_sample);
            return;
        }
        if (op)
            (void)op("discard_before", SampleWindow::Mode::unbounded, abs_sample, nullptr, nullptr, nullptr, nullptr);
    }

    Recorder::Wake wait_for(size_t until_sample, Clock::time_point deadline,
                            const std::function<bool()> &interrupted) const {
        if (real)
            return real->wait_for(until_sample, deadline, interrupted);
        if (wait_fn)
            return wait_fn(until_sample, deadline, interrupted);
        return Recorder::Wake::stopped;
    }

    float peak() const noexcept {
        if (real)
            return real->peak();
        size_t milli = 0;
        if (op && op("peak_milli", SampleWindow::Mode::unbounded, 0, nullptr, nullptr, &milli, nullptr))
            return static_cast<float>(milli) / 1000.f;
        return 0.f;
    }

    size_t dropped_samples() const noexcept {
        if (real)
            return real->dropped_samples();
        size_t cnt = 0;
        if (op)
            (void)op("dropped_samples", SampleWindow::Mode::unbounded, 0, nullptr, nullptr, &cnt, nullptr);
        return cnt;
    }

    size_t recovery_count() const noexcept {
        if (real)
            return real->recovery_count();
        size_t cnt = 0;
        if (op)
            (void)op("recovery_count", SampleWindow::Mode::unbounded, 0, nullptr, nullptr, &cnt, nullptr);
        return cnt;
    }

    Recorder::CaptureState capture_state() const noexcept {
        if (real)
            return real->capture_state();
        Recorder::CaptureState st = Recorder::CaptureState::stopped;
        if (op)
            (void)op("capture_state", SampleWindow::Mode::unbounded, 0, nullptr, nullptr, nullptr, &st);
        return st;
    }
};

// Lightweight non-owning adapter over macOS Accessibility trust + synthetic keyboard output so production calls run
// directly while unit tests can verify live-session trust transitions and mid-grant buffering without GUI dialogs.
struct LiveOutputPort {
    std::function<bool()> trusted_fn;
    std::function<void()> prompt_fn;
    std::function<void(std::string_view)> type_fn;
    std::function<void(size_t)> erase_fn;
    std::function<TextInjectionMode(size_t, std::string_view)> edit_fn;

    bool is_trusted() const { return trusted_fn ? trusted_fn() : accessibility_trusted(); }

    void prompt_trust() const {
        if (prompt_fn) {
            prompt_fn();
            return;
        }
        (void)prompt_accessibility();
    }

    TextInjectionMode edit(size_t erase_clusters, std::string_view utf8, WakeSignal *modifier_release_wake) const {
        if (edit_fn)
            return edit_fn(erase_clusters, utf8);
        if (erase_fn || type_fn) {
            if (erase_clusters > 0 && erase_fn)
                erase_fn(erase_clusters);
            if (!utf8.empty() && type_fn)
                type_fn(utf8);
            return (erase_clusters > 0 || !utf8.empty()) ? TextInjectionMode::cgevent : TextInjectionMode::none;
        }
        return edit_text(erase_clusters, utf8, modifier_release_wake);
    }
};

// Single-owner model + recorder + FSM state; mutated exclusively on EngineActor's thread.
// `state_mirror_` publishes atomic state transitions and `diag_trace_` records wait-free operational
// telemetry so STATUS, TRACE, and hotkey cancel checks remain strictly lock-free.
struct Engine {
    Transcriber &transcriber;
    RecorderPort recorder;
    const Language language;
    std::string vocab_path;

  private:
    DaemonSessionFSM fsm_;
    bool scratch_dirty_ = false; // EngineActor thread only
    std::atomic<SessionState> state_mirror_{SessionState::idle};
    std::atomic<bool> ax_trusted_{false};
    DiagTraceRing<256> diag_trace_;

  public:
    Engine(Transcriber &t, RecorderPort r, Language lang, std::string vocab = {})
        : transcriber(t), recorder(std::move(r)), language(lang), vocab_path(std::move(vocab)) {}

    void record_diag(DiagKind kind, int32_t arg0 = 0, int32_t arg1 = 0, std::string_view tag = {},
                     uint8_t flags = 0) noexcept {
        diag_trace_.record(diag_monotonic_us(), kind, arg0, arg1, tag, flags);
    }

    std::string diag_trace_json() const { return compact_single_line_json(diag_trace_.format_json()); }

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

    void log_pass(const char *source, size_t samples, Clock::time_point start) const {
        const auto &timing = transcriber.timing();
        std::fprintf(stderr, "ane-dictate: %s %.2f s in %zu chunk(s): %.1f ms (frontend %.1f, %s %.1f, decoder %.1f)\n",
                     source, double(samples) / sample_rate, timing.chunks, ms_since(start), timing.frontend_ms,
                     transcriber.encoder_device(), timing.encoder_ms, timing.decoder_ms);
    }

    bool scratch_dirty() const noexcept { return scratch_dirty_; }

    void trim_idle_scratch() noexcept {
        if (!scratch_dirty_)
            return;
        scratch_dirty_ = false;
        try {
            transcriber.trim_idle_scratch();
        } catch (...) {
        }
        malloc_zone_pressure_relief(nullptr, 0);
    }

    std::string transcribe(const std::vector<float> &samples, Language lang, const char *source) {
        scratch_dirty_ = true;
        const auto t = Clock::now();
        auto text = transcriber(samples, lang);
        const double elapsed_ms = ms_since(t);
        record_diag(DiagKind::asr_eval, clamp_ms_i32(elapsed_ms), clamp_i32((samples.size() * 1000u) / sample_rate),
                    source ? std::string_view(source) : std::string_view("batch"));
        log_pass(source, samples.size(), t);
        return text;
    }

    // One model pass of live dictation; a tick, one of ten a second, is not logged.
    std::vector<Word> live_words(const float *samples, size_t n, LiveStream::Pass pass) {
        scratch_dirty_ = true;
        const auto t = Clock::now();
        auto words = transcriber.words(samples, n, language);
        const double elapsed_ms = ms_since(t);
        record_diag(DiagKind::asr_eval, clamp_ms_i32(elapsed_ms), clamp_i32((n * 1000u) / sample_rate),
                    pass_diag_tag(pass), static_cast<uint8_t>(pass));
        switch (pass) {
        case LiveStream::Pass::tick:
            break;
        case LiveStream::Pass::long_cut:
            log_pass("live window", n, t);
            break;
        case LiveStream::Pass::finish:
            log_pass("live dictation", n, t);
            break;
        }
        return words;
    }
};

enum class HotkeyRequest : uint8_t { none, toggle, cancel, system_sleep, quit };

// Lock-free priority mailbox shared via shared_ptr between hotkey callbacks and EngineActor.
// Overflow coalesces by priority (`none < toggle < cancel < quit`) rather than blocking.
struct HotkeyMailbox {
    std::atomic<uint8_t> pending{0};
    std::shared_ptr<WakeSignal> wake;

    explicit HotkeyMailbox(std::shared_ptr<WakeSignal> w) : wake(std::move(w)) {}

    void post(HotkeyRequest request) {
        const uint8_t desired = static_cast<uint8_t>(request);
        uint8_t cur = pending.load(std::memory_order_relaxed);
        while (desired > cur && !pending.compare_exchange_weak(cur, desired, std::memory_order_seq_cst)) {
        }
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (wake)
            wake->signal();
    }

    bool requested() const {
        return pending.load(std::memory_order_seq_cst) != static_cast<uint8_t>(HotkeyRequest::none);
    }

    bool cancelled() const {
        return pending.load(std::memory_order_seq_cst) >= static_cast<uint8_t>(HotkeyRequest::cancel);
    }

    bool quitting() const noexcept {
        return pending.load(std::memory_order_acquire) == static_cast<uint8_t>(HotkeyRequest::quit);
    }

    HotkeyRequest take_pending() {
        uint8_t cur = pending.load(std::memory_order_seq_cst);
        while (cur != static_cast<uint8_t>(HotkeyRequest::none)) {
            if (cur == static_cast<uint8_t>(HotkeyRequest::quit))
                return HotkeyRequest::quit;
            if (pending.compare_exchange_weak(cur, static_cast<uint8_t>(HotkeyRequest::none), std::memory_order_seq_cst))
                return static_cast<HotkeyRequest>(cur);
        }
        return HotkeyRequest::none;
    }
};

// Non-owning trigger for a persistent EVFILT_USER registered on the reactor kqueue (zero extra fds).
struct ReactorWake {
    int kq = -1;
    uintptr_t ident = 0;

    void signal() const noexcept {
        if (kq < 0)
            return;
        struct kevent ev {};
        EV_SET(&ev, ident, EVFILT_USER, 0, NOTE_TRIGGER, 0, nullptr);
        while (kevent(kq, &ev, 1, nullptr, 0, nullptr) < 0 && errno == EINTR) {
        }
    }
};

struct SocketCall {
    enum class Kind : uint8_t { start, stop, transcribe, reload_vocab };
    uint64_t request_id = 0;
    uint64_t seq = 0;
    uint64_t abort_watermark = 0;
    Kind kind = Kind::start;
    Language lang = Language::detect;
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
    std::atomic<uint64_t> abort_seq_{0};
    std::atomic<uint64_t> handled_abort_seq_{0};
    std::function<void()> on_empty_pop_;
    std::thread thread_;

    bool abort_pending() const noexcept {
        return abort_seq_.load(std::memory_order_acquire) > handled_abort_seq_.load(std::memory_order_relaxed);
    }

    bool is_cancelled() const noexcept { return mailbox_->cancelled() || abort_pending(); }

    void clear_untyped_commits() noexcept {
        untyped_commits_.clear();
        untyped_bytes_ = 0;
    }

    void notify_accessibility_untrusted() {
        if (hud_ && engine_.is_live())
            hud_->set(HudState::error, {{}, "Allow Accessibility in Settings"});
        if (!std::exchange(untrusted_logged_, true)) {
            engine_.record_diag(DiagKind::warning, 0, 0, "ax_untrusted");
            output_.prompt_trust();
            std::fprintf(stderr,
                         "ane-dictate: cannot type: allow %s in System Settings -> Privacy & Security -> "
                         "Accessibility (buffering dictated text until allowed in this session)\n",
                         executable_path().c_str());
        }
    }

    static constexpr uint8_t diag_emit_flags(bool ok, TextInjectionMode mode) noexcept {
        if (!ok)
            return 0u;
        return static_cast<uint8_t>(1u | (mode == TextInjectionMode::ax_selected_text ? 2u : 0u));
    }

    struct SpanEmit {
        size_t delta_words = 0;
        size_t erased_clusters = 0;
        TextInjectionMode mode = TextInjectionMode::none;
        VoiceEditAction action{};
    };

    SpanEmit apply_and_type_span(const std::string &span, size_t &typed_words) {
        VoiceEditAction action = voice_cmd_.process(span, voice_commands_);
        const size_t erase_count =
            !action.erased_text.empty() ? count_composed_characters(action.erased_text) : action.erase_utf8_chars;
        const TextInjectionMode mode = output_.edit(erase_count, action.insert_text, modifier_release_wake_.get());
        const size_t delta = count_words(action.insert_text, typed_words);
        typed_words += delta;
        return {delta, erase_count, mode, std::move(action)};
    }

    struct EmitResult {
        bool ok = true;
        size_t delta_words = 0;
        size_t erased_clusters = 0;
        TextInjectionMode mode = TextInjectionMode::none;
        VoiceEditAction action{};
    };

    EmitResult emit_live_text(const std::string &text, size_t &typed_words, bool record_commits) {
        if (is_cancelled() || !engine_.is_live())
            return {};
        if (text.empty() && untyped_commits_.empty()) {
            // While untrusted, keep returning ok=false so the Accessibility error stays pinned on the HUD until
            // trust is granted, then recover immediately on the next 100 ms tick even during silence.
            if (untrusted_logged_) {
                if (!output_.is_trusted())
                    return {false, 0, 0, TextInjectionMode::none, {}};
                engine_.set_accessibility_trusted(true);
                untrusted_logged_ = false;
            }
            return {};
        }
        const bool ax_ok = output_.is_trusted();
        engine_.set_accessibility_trusted(ax_ok);
        if (!ax_ok) {
            if (!text.empty() && untyped_bytes_ + text.size() <= max_untyped_live_bytes) {
                untyped_bytes_ += text.size();
                untyped_commits_.push_back(text);
            }
            notify_accessibility_untrusted();
            return {false, 0, 0, TextInjectionMode::none, {}};
        }
        untrusted_logged_ = false;
        EmitResult out{};
        if (!untyped_commits_.empty()) {
            std::vector<std::string> pending = std::move(untyped_commits_);
            clear_untyped_commits();
            for (const std::string &buffered : pending) {
                SpanEmit se = apply_and_type_span(buffered, typed_words);
                out.delta_words += se.delta_words;
                out.erased_clusters += se.erased_clusters;
                if (se.mode != TextInjectionMode::none)
                    out.mode = se.mode;
                out.action = std::move(se.action);
                if (record_commits) {
                    engine_.record_diag(DiagKind::word_commit, clamp_i32(se.delta_words),
                                        clamp_i32(se.erased_clusters), voice_command_name(out.action.command),
                                        diag_emit_flags(true, se.mode));
                }
            }
        }
        if (!text.empty()) {
            SpanEmit se = apply_and_type_span(text, typed_words);
            out.delta_words += se.delta_words;
            out.erased_clusters += se.erased_clusters;
            if (se.mode != TextInjectionMode::none)
                out.mode = se.mode;
            out.action = std::move(se.action);
            if (record_commits) {
                engine_.record_diag(DiagKind::word_commit, clamp_i32(se.delta_words), clamp_i32(se.erased_clusters),
                                    voice_command_name(out.action.command), diag_emit_flags(true, se.mode));
            }
        }
        return out;
    }

    bool record_audio_health(size_t &last_dropped, size_t &last_recoveries) noexcept {
        const size_t cur_dropped = engine_.recorder.dropped_samples();
        if (cur_dropped > last_dropped) {
            engine_.record_diag(DiagKind::mic_drop, clamp_i32(cur_dropped - last_dropped), clamp_i32(cur_dropped),
                                "spsc_ring");
            last_dropped = cur_dropped;
        }
        const size_t cur_rec = engine_.recorder.recovery_count();
        if (cur_rec > last_recoveries) {
            engine_.record_diag(DiagKind::route_change, clamp_i32(cur_rec - last_recoveries), clamp_i32(cur_rec),
                                "coreaudio");
            last_recoveries = cur_rec;
            return true;
        }
        return false;
    }

    static size_t count_words(const std::string &text, size_t before) {
        const size_t words = split_words(text).size();
        return words - (words > 0 && before > 0 && text.front() != ' ' ? 1 : 0);
    }

    std::string handle_socket_call(const SocketCall &call) {
        switch (call.kind) {
        case SocketCall::Kind::transcribe: {
            if (engine_.session_state() != SessionState::idle)
                return "ERR busy: recording in progress";
            // Read the WAV on the actor thread so disk I/O never blocks the kqueue reactor.
            const auto samples = read_wav(call.arg);
            return "OK " + engine_.transcribe(samples, call.lang, "file");
        }
        case SocketCall::Kind::start: {
            const auto fx = engine_.transition(SessionEvent::socket_start);
            if (!fx.accepted)
                throw std::runtime_error(std::string(fx.error));
            try {
                if (fx.start_socket) {
                    socket_start_dropped_ = engine_.recorder.dropped_samples();
                    engine_.recorder.start(SampleWindow::Mode::unbounded);
                    socket_last_recoveries_ = engine_.recorder.recovery_count();
                    socket_route_grace_ = true;
                    engine_.record_diag(DiagKind::mic_start, clamp_i32(sample_rate), 0, "socket");
                }
            } catch (...) {
                engine_.record_diag(DiagKind::error, 0, 0, "mic_start_failed");
                (void)engine_.transition(SessionEvent::abort);
                throw;
            }
            return "OK";
        }
        case SocketCall::Kind::stop: {
            const auto fx = engine_.transition(SessionEvent::socket_stop);
            if (!fx.accepted)
                throw std::runtime_error(std::string(fx.error));
            const auto samples = fx.stop_socket ? engine_.recorder.stop() : std::vector<float>{};
            (void)record_audio_health(socket_start_dropped_, socket_last_recoveries_);
            const bool silent = is_silent(samples);
            engine_.record_diag(DiagKind::mic_stop, clamp_i32(samples.size()), silent ? 1 : 0, "socket");
            if (silent) {
                std::fprintf(stderr, "ane-dictate: dictation %.2f s: no speech\n",
                             double(samples.size()) / sample_rate);
                return "OK";
            }
            return "OK " + engine_.transcribe(samples, call.lang, "dictation");
        }
        case SocketCall::Kind::reload_vocab: {
            if (engine_.session_state() != SessionState::idle)
                return "ERR busy: recording in progress";
            const std::string target = call.arg.empty() ? engine_.vocab_path : call.arg;
            engine_.transcriber.set_vocab(target);
            engine_.vocab_path = target;
            return target.empty() ? "OK cleared" : "OK " + target;
        }
        }
        throw std::runtime_error("unknown socket command");
    }

    void execute_abort(uint64_t target) {
        clear_untyped_commits();
        const auto fx = engine_.transition(SessionEvent::abort);
        if (fx.abort_all) {
            engine_.recorder.abort();
            engine_.record_diag(DiagKind::mic_stop, 0, 0, "abort");
        }
        if (hud_) {
            if (fx.hud_set)
                hud_->set(*fx.hud_set);
            if (fx.hud_session_active)
                hud_->set_session_active(*fx.hud_session_active);
        }
        handled_abort_seq_.store(target, std::memory_order_release);
    }

    bool handle_pending_abort() {
        const uint64_t target = abort_seq_.load(std::memory_order_acquire);
        if (target <= handled_abort_seq_.load(std::memory_order_relaxed))
            return false;
        execute_abort(target);
        return true;
    }

    void drain_socket_calls() {
        uint8_t slot_idx = 0;
        size_t processed = 0;
        while (!mailbox_->quitting() && processed < max_pending_calls) {
            if (!submit_queue_.try_pop(slot_idx)) {
                if (on_empty_pop_)
                    on_empty_pop_();
                break;
            }
            ++processed;
            if (slot_idx >= max_pending_calls)
                continue;
            SocketCall &call = call_pool_[slot_idx];
            // Apply any abort submitted before this call so abort boundaries around intervening STOPs stay intact.
            const uint64_t handled = handled_abort_seq_.load(std::memory_order_relaxed);
            if (call.abort_watermark > handled)
                execute_abort(call.abort_watermark);
            // Reject any START, STOP, or TRANSCRIBE superseded by a newer ABORT (already applied or pending).
            // Execute the superseding abort BEFORE publishing "ERR aborted" so callers never observe an active
            // microphone or non-idle SessionState after receiving their abort rejection.
            const uint64_t applied = handled_abort_seq_.load(std::memory_order_relaxed);
            const uint64_t latest_abort = std::max(applied, abort_seq_.load(std::memory_order_acquire));
            const bool abort_supersedes =
                call.kind == SocketCall::Kind::start || call.kind == SocketCall::Kind::stop ||
                call.kind == SocketCall::Kind::transcribe;
            if (abort_supersedes && (call.abort_watermark < applied || latest_abort > call.seq)) {
                if (latest_abort > applied)
                    execute_abort(latest_abort);
                call.reply = "ERR aborted";
            } else {
                try {
                    call.reply = handle_socket_call(call);
                } catch (const std::exception &e) {
                    engine_.record_diag(DiagKind::error, static_cast<int32_t>(call.kind), 0, "socket_call_error");
                    call.reply = std::string("ERR ") + e.what();
                } catch (...) {
                    engine_.record_diag(DiagKind::error, static_cast<int32_t>(call.kind), 0, "socket_call_error");
                    call.reply = "ERR internal daemon error";
                }
            }
            call.arg.clear();
            if (!complete_queue_.try_push(slot_idx)) {
                engine_.record_diag(DiagKind::error, static_cast<int32_t>(slot_idx), 0, "complete_queue_full");
                std::fprintf(stderr, "ane-dictate: internal error: complete_queue full for slot %u\n",
                             unsigned(slot_idx));
                assert(false && "complete_queue_ capacity must match max_pending_calls");
            }
            completion_wake_.signal();
        }
        if (!mailbox_->quitting())
            (void)handle_pending_abort();
    }

    void cancel(std::string_view error_msg = {}) {
        clear_untyped_commits();
        const SessionEffects fx = engine_.transition(SessionEvent::live_cancel);
        if (!fx.accepted)
            return;
        if (fx.abort_all)
            engine_.recorder.abort();
        engine_.record_diag(DiagKind::mic_stop, 0, 0, error_msg.empty() ? "live_cancel" : "live_error");
        if (hud_) {
            if (!error_msg.empty())
                hud_->set(HudState::error, {{}, error_msg});
            else if (fx.hud_set)
                hud_->set(*fx.hud_set);
            if (fx.hud_session_active)
                hud_->set_session_active(*fx.hud_session_active);
        }
        std::fputs("ane-dictate: live dictation cancelled\n", stderr);
    }

    void cancel_on_mailbox_request(HotkeyRequest req) {
        if (req == HotkeyRequest::system_sleep) {
            engine_.record_diag(DiagKind::warning, clamp_i32(engine_.recorder.drain()), 0, "system_sleep");
            std::fputs("ane-dictate: system going to sleep; cancelling live dictation\n", stderr);
        }
        cancel();
    }

    void finish(LiveStream &stream, size_t typed_words, size_t &last_dropped, size_t &last_recoveries) {
        if (handle_pending_abort())
            return;
        if (mailbox_->cancelled())
            return cancel_on_mailbox_request(mailbox_->take_pending());
        std::vector<float> tail;
        size_t total_samples = 0;
        float peak = 0.f;
        const SessionEffects begin_fx = engine_.transition(SessionEvent::live_begin_finalize);
        if (!begin_fx.accepted)
            return;
        struct DeferredAudioClose {
            const RecorderPort &r;
            bool active = false;
            ~DeferredAudioClose() {
                if (active)
                    r.finish_stop();
            }
        } deferred_close{engine_.recorder, begin_fx.stop_live};
        if (begin_fx.stop_live) {
            auto slice = engine_.recorder.freeze_slice_from(stream.offset());
            if (slice.start > stream.offset() && stream.phase() == LiveStream::Phase::listening)
                stream.rebase(slice.start);
            tail = std::move(slice.samples);
            total_samples = slice.end;
            peak = engine_.recorder.peak();
            (void)record_audio_health(last_dropped, last_recoveries);
        }
        if (handle_pending_abort())
            return;
        if (mailbox_->cancelled())
            return cancel_on_mailbox_request(mailbox_->take_pending());
        const std::string emitted =
            stream.finish_with(tail.data(), tail.size(),
                               [this, &begin_fx](const float *samples, size_t n, LiveStream::Pass pass) {
                                   if (engine_.session_state() != SessionState::live_finalizing)
                                       return std::vector<Word>{};
                                   if (hud_ && begin_fx.hud_set)
                                       hud_->set(*begin_fx.hud_set);
                                   return engine_.live_words(samples, n, pass);
                               })
                .text();
        if (handle_pending_abort())
            return;
        if (mailbox_->cancelled())
            return cancel_on_mailbox_request(mailbox_->take_pending());
        if (!engine_.is_live())
            return;
        const EmitResult typed = emit_live_text(emitted, typed_words, /*record_commits=*/false);
        if (!typed.ok && untyped_bytes_ > 0) {
            std::fprintf(stderr,
                         "ane-dictate: live dictation stopped without Accessibility (%zu buffered byte(s) dropped)\n",
                         untyped_bytes_);
        }
        clear_untyped_commits();
        if (handle_pending_abort())
            return;
        if (mailbox_->cancelled())
            return cancel_on_mailbox_request(mailbox_->take_pending());
        engine_.record_diag(DiagKind::final_flush, clamp_i32(typed.delta_words),
                            clamp_i32((total_samples * 1000u) / sample_rate),
                            voice_command_name(typed.action.command), diag_emit_flags(typed.ok, typed.mode));
        engine_.record_diag(DiagKind::mic_stop, clamp_i32(total_samples), clamp_i32(typed_words), "live");
        // Finish physical capture teardown before publishing SessionState::idle so SessionState and CaptureState
        // never diverge; DeferredAudioClose remains active for early-return / cancel / exception unwinds.
        if (deferred_close.active) {
            deferred_close.active = false;
            engine_.recorder.finish_stop();
        }
        const SessionEffects end_fx = engine_.transition(SessionEvent::live_finish_complete);
        if (!end_fx.accepted)
            return;
        if (hud_) {
            if (typed.ok && end_fx.hud_set) // otherwise the Accessibility error stays on show
                hud_->set(*end_fx.hud_set);
            if (end_fx.hud_session_active)
                hud_->set_session_active(*end_fx.hud_session_active);
        }
        std::fprintf(stderr, "ane-dictate: live dictation stopped (%.2f s, peak %.4f, %zu word(s))\n",
                     double(total_samples) / sample_rate, double(peak), typed_words);
    }

    void session() {
        const auto fx = engine_.transition(SessionEvent::live_start);
        if (!fx.accepted) {
            if (fx.hud_set && hud_)
                hud_->set(*fx.hud_set, {{}, fx.error});
            std::fputs("ane-dictate: live dictation not started: recording for a socket client\n", stderr);
            return;
        }
        if (hud_) {
            if (fx.hud_session_active)
                hud_->set_session_active(*fx.hud_session_active);
            if (fx.hud_set)
                hud_->set(*fx.hud_set);
        }
        size_t last_dropped = engine_.recorder.dropped_samples();
        size_t last_recoveries = 0;
        try {
            if (fx.start_live) {
                engine_.recorder.start(SampleWindow::Mode::sliding_window);
                last_recoveries = engine_.recorder.recovery_count();
                engine_.record_diag(DiagKind::mic_start, clamp_i32(sample_rate), 1, "live");
            }
        } catch (const std::exception &e) {
            engine_.record_diag(DiagKind::error, 0, 0, "mic_start_failed");
            (void)engine_.transition(SessionEvent::abort);
            if (hud_) {
                hud_->set_session_active(false);
                hud_->set(HudState::error, {{}, "Microphone unavailable"});
            }
            std::fprintf(stderr, "ane-dictate: live dictation not started: %s\n", e.what());
            return;
        }
        std::fputs("ane-dictate: live dictation started\n", stderr);
        LiveStream stream;
        voice_cmd_.reset();
        size_t typed_words = 0;
        untrusted_logged_ = false;
        clear_untyped_commits();
        const bool initial_ax_ok = output_.is_trusted();
        engine_.set_accessibility_trusted(initial_ax_ok);
        if (!initial_ax_ok)
            notify_accessibility_untrusted();
        bool zero_mic_logged = false;
        bool route_grace = true;
        std::optional<HudSnapshot> shown;
        const LiveStream::TranscribeSpan transcribe = [this](const float *samples, size_t n, LiveStream::Pass pass) {
            return engine_.live_words(samples, n, pass);
        };
        for (size_t wake_at = LiveStream::min_window;;) {
            const auto stall_budget = route_grace ? audio_startup_stall : audio_stall;
            const auto wake = engine_.recorder.wait_for(
                wake_at, Clock::now() + stall_budget,
                [this] { return mailbox_->requested() || !submit_queue_.empty() || abort_pending(); });
            drain_socket_calls();
            switch (mailbox_->take_pending()) {
            case HotkeyRequest::quit:
            case HotkeyRequest::cancel:
                return cancel();
            case HotkeyRequest::system_sleep:
                return cancel_on_mailbox_request(HotkeyRequest::system_sleep);
            case HotkeyRequest::toggle:
                return finish(stream, typed_words, last_dropped, last_recoveries);
            case HotkeyRequest::none:
                break;
            }
            if (engine_.session_state() != SessionState::live_active) {
                clear_untyped_commits();
                std::fputs("ane-dictate: live dictation aborted by a socket client\n", stderr);
                return;
            }
            if (is_cancelled())
                continue;
            const auto window = engine_.recorder.view_from(stream.offset());
            const bool recovered = record_audio_health(last_dropped, last_recoveries);
            const size_t total_samples = window.view.end;
            route_grace = (total_samples == 0) || recovered;
            if (window.view.start > stream.offset() && stream.phase() == LiveStream::Phase::listening)
                stream.rebase(window.view.start);
            if (max_samples_ && total_samples >= max_samples_) {
                std::fprintf(stderr, "ane-dictate: live dictation reached the max_minutes limit (%zu min)\n",
                             max_samples_ / (60 * sample_rate));
                return finish(stream, typed_words, last_dropped, last_recoveries);
            }
            wake_at = LiveStream::next_tick_sample(wake_at, total_samples);
            const bool stalled = wake == Recorder::Wake::timeout || wake == Recorder::Wake::stopped;
            const bool zero_mic = !stalled && total_samples >= sample_rate * 3 / 2 && engine_.recorder.peak() == 0.f;
            if (stalled) {
                engine_.record_diag(DiagKind::error, clamp_i32(total_samples), 0, "mic_stalled");
                std::fputs("ane-dictate: live dictation cancelled: microphone stopped producing audio\n", stderr);
                return cancel("Microphone stopped");
            }
            if (zero_mic) {
                engine_.recorder.discard_before(total_samples > sample_rate ? total_samples - sample_rate : 0);
                if (!zero_mic_logged) {
                    zero_mic_logged = true;
                    engine_.record_diag(DiagKind::warning, clamp_i32(total_samples), 0, "zero_mic");
                    std::fprintf(stderr,
                                 "ane-dictate: microphone produced all-zero audio; allow %s in System Settings -> "
                                 "Privacy & Security -> Microphone\n",
                                 executable_path().c_str());
                }
                if (hud_ && engine_.session_state() == SessionState::live_active) {
                    hud_->set(HudState::error, {{}, "Allow Microphone in Settings"});
                    shown.reset();
                }
                continue;
            }
            const std::string text = stream.step(window.view.data, window.view.size, transcribe).text();
            // Everything before the window is transcribed and typed; this is what keeps an unlimited
            // session's memory at the size of its window.
            engine_.recorder.discard_before(stream.offset());
            const EmitResult typed = emit_live_text(text, typed_words, /*record_commits=*/true);
            if (!typed.ok) {
                shown.reset(); // the error is on show; draw the words again once there is something new
                continue;
            }
            if (hud_ && !is_cancelled() && engine_.session_state() == SessionState::live_active) {
                auto snapshot = stream.hud_snapshot();
                if (!shown || !(*shown == snapshot)) {
                    HudUpdate update;
                    update.live = &snapshot;
                    hud_->set_decidedness(snapshot.decidedness);
                    hud_->set(HudState::listening, update);
                    shown = std::move(snapshot);
                }
            }
        }
    }

    void run() {
        (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
        for (;;) {
            drain_socket_calls();
            switch (mailbox_->take_pending()) {
            case HotkeyRequest::quit:
                return;
            case HotkeyRequest::toggle:
                try {
                    session();
                } catch (const std::exception &e) {
                    engine_.record_diag(DiagKind::error, 0, 0, "live_exception");
                    std::fprintf(stderr, "ane-dictate: live dictation failed: %s\n", e.what());
                    cancel();
                }
                break;
            case HotkeyRequest::system_sleep:
                if (engine_.session_state() == SessionState::socket_recording) {
                    const size_t drained = engine_.recorder.drain();
                    engine_.record_diag(DiagKind::warning, clamp_i32(drained), 0, "system_sleep");
                    std::fputs("ane-dictate: system going to sleep; aborting socket recording\n", stderr);
                    const SessionEffects fx = engine_.transition(SessionEvent::abort);
                    if (fx.abort_all) {
                        engine_.recorder.abort();
                        engine_.record_diag(DiagKind::mic_stop, clamp_i32(drained), 0, "system_sleep");
                    }
                }
                break;
            case HotkeyRequest::none:
            case HotkeyRequest::cancel:
                if (engine_.session_state() == SessionState::socket_recording) {
                    const size_t drained = engine_.recorder.drain();
                    const bool recovered = record_audio_health(socket_start_dropped_, socket_last_recoveries_);
                    socket_route_grace_ = (drained == 0) || recovered;
                    if (submit_queue_.empty() && !mailbox_->requested() && !abort_pending()) {
                        const auto stall_budget = socket_route_grace_ ? audio_startup_stall : audio_stall;
                        const Recorder::Wake wake = engine_.recorder.wait_for(
                            drained + sample_rate, Clock::now() + stall_budget,
                            [this] {
                                return !submit_queue_.empty() || mailbox_->requested() || abort_pending();
                            });
                        switch (wake) {
                        case Recorder::Wake::audio:
                        case Recorder::Wake::interrupted:
                            break;
                        case Recorder::Wake::timeout: {
                            engine_.record_diag(DiagKind::error, clamp_i32(drained), 0, "mic_stalled");
                            std::fputs("ane-dictate: socket recording aborted: microphone stopped producing audio\n",
                                       stderr);
                            const SessionEffects fx = engine_.transition(SessionEvent::abort);
                            if (fx.abort_all) {
                                engine_.recorder.abort();
                                engine_.record_diag(DiagKind::mic_stop, clamp_i32(drained), 0, "mic_stalled");
                            }
                            break;
                        }
                        case Recorder::Wake::stopped:
                            if (submit_queue_.empty() && !mailbox_->requested() && !abort_pending())
                                wake_->wait();
                            break;
                        }
                    }
                } else if (submit_queue_.empty() && !mailbox_->requested() && !abort_pending()) {
                    if (idle_trim_delay_.count() > 0 && engine_.scratch_dirty()) {
                        const bool woke = wake_->wait_until(Clock::now() + idle_trim_delay_);
                        if (!woke && engine_.session_state() == SessionState::idle && submit_queue_.empty() &&
                            !mailbox_->requested() && !abort_pending()) {
                            engine_.trim_idle_scratch();
                        }
                    } else {
                        wake_->wait();
                    }
                }
                break;
            }
        }
    }

  public:
    EngineActor(Engine &engine, Hud *hud, size_t max_samples, bool voice_commands, Clock::duration idle_trim_delay,
                std::shared_ptr<WakeSignal> wake, ReactorWake completion_wake,
                std::function<void()> on_empty_pop = {}, std::shared_ptr<WakeSignal> modifier_release_wake = nullptr,
                LiveOutputPort output = {})
        : engine_(engine), hud_(hud), max_samples_(max_samples), voice_commands_(voice_commands),
          idle_trim_delay_(idle_trim_delay), output_(std::move(output)), wake_(std::move(wake)),
          modifier_release_wake_(std::move(modifier_release_wake)),
          mailbox_(std::make_shared<HotkeyMailbox>(wake_)), completion_wake_(completion_wake),
          on_empty_pop_(std::move(on_empty_pop)), thread_([this] { run(); }) {}

    EngineActor(const EngineActor &) = delete;
    EngineActor &operator=(const EngineActor &) = delete;

    ~EngineActor() {
        mailbox_->post(HotkeyRequest::quit);
        if (thread_.joinable())
            thread_.join();
    }

    const std::shared_ptr<HotkeyMailbox> &mailbox() const { return mailbox_; }

    // Reactor-thread-only: submits an async command into the fixed-size pool without blocking.
    // Returns false immediately when all `max_pending_calls` slots are in flight.
    bool submit(uint64_t request_id, SocketCall::Kind kind, Language lang = Language::detect, std::string arg = {}) {
        uint8_t slot_idx = max_pending_calls;
        for (uint8_t i = 0; i < max_pending_calls; ++i) {
            if (!slot_in_use_[i]) {
                slot_idx = i;
                break;
            }
        }
        if (slot_idx == max_pending_calls)
            return false;
        SocketCall &slot = call_pool_[slot_idx];
        slot.request_id = request_id;
        slot.seq = ++next_dispatch_seq_;
        slot.abort_watermark = reactor_abort_seq_;
        slot.kind = kind;
        slot.lang = lang;
        slot.arg = std::move(arg);
        slot.reply.clear();
        slot_in_use_[slot_idx] = true;
        if (!submit_queue_.try_push(slot_idx)) {
            slot_in_use_[slot_idx] = false;
            return false;
        }
        wake_->signal();
        return true;
    }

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

struct Daemon {
    const Engine &engine;
    EngineActor &actor;
    const Hotkeys *hotkeys = nullptr;
    bool report_ax_status = false;

    // Non-blocking reactor handler: returns an immediate reply for STATUS, TRACE, ABORT, errors, and overload
    // ("ERR busy"), or std::nullopt when an owned SocketCall slot was submitted to EngineActor.
    std::optional<std::string> handle(uint64_t request_id, std::string_view line) {
        const auto [command, rest] = head(trim(line));
        if (command == "STATUS") {
            const bool physically_recording =
                engine.is_recording() || engine.capture_state() != Recorder::CaptureState::stopped;
            const bool abort_requested = actor.abort_pending_for_status();
            std::string status = physically_recording
                                     ? (abort_requested ? "OK recording (abort_requested)" : "OK recording")
                                     : (abort_requested ? "OK idle (abort_requested)" : "OK idle");
            // Read atomic snapshots only so STATUS never blocks the kqueue reactor on synchronous tccd XPC.
            const bool tap_unattached = hotkeys != nullptr && !hotkeys->attached();
            const bool check_ax = hotkeys != nullptr || report_ax_status;
            const bool waiting_for_ax = tap_unattached || (check_ax && !engine.accessibility_trusted_snapshot());
            if (waiting_for_ax)
                status += " (waiting for Accessibility)";
            return status;
        }
        if (command == "TRACE" || command == "trace")
            return "OK " + engine.diag_trace_json();
        if (command == "ABORT") {
            actor.request_abort();
            return std::string("OK");
        }
        if (command == "TRANSCRIBE") {
            // The path may contain spaces; a trailing word is a language only if it names one.
            auto path = rest;
            auto lang = engine.language;
            if (const auto space = rest.rfind(' '); space != std::string_view::npos) {
                if (const auto code = parse_language(rest.substr(space + 1))) {
                    lang = *code;
                    path = trim(rest.substr(0, space));
                }
            }
            if (path.empty() || path[0] != '/')
                throw std::runtime_error("TRANSCRIBE needs an absolute WAV path");
            if (!actor.submit(request_id, SocketCall::Kind::transcribe, lang, std::string(path)))
                return std::string("ERR busy");
            return std::nullopt;
        }
        if (command == "START") {
            if (!actor.submit(request_id, SocketCall::Kind::start))
                return std::string("ERR busy");
            return std::nullopt;
        }
        if (command == "STOP") {
            const Language lang = language_or(rest, engine.language);
            if (!actor.submit(request_id, SocketCall::Kind::stop, lang))
                return std::string("ERR busy");
            return std::nullopt;
        }
        if (command == "RELOAD_VOCAB") {
            if (!actor.submit(request_id, SocketCall::Kind::reload_vocab, engine.language, std::string(rest)))
                return std::string("ERR busy");
            return std::nullopt;
        }
        throw std::runtime_error("unknown command '" + std::string(command) + "'");
    }
};
void register_user_events(int kq_fd) {
    for (const uintptr_t ident : {shutdown_event_ident, completion_event_ident}) {
        struct kevent change {};
        EV_SET(&change, ident, EVFILT_USER, EV_ADD | EV_CLEAR, 0, 0, nullptr);
        if (kevent(kq_fd, &change, 1, nullptr, 0, nullptr) != 0)
            throw system_error("kevent");
    }
}

void serve_with_port(int events_fd, Transcriber &transcriber, const ServeOptions &options, double load_ms,
                     std::shared_ptr<WakeSignal> wake, RecorderPort recorder_port,
                     const std::function<void(int kq_fd, uintptr_t shutdown_ident)> &on_ready,
                     std::function<void()> on_empty_pop = {}, Recorder *raw_recorder = nullptr,
                     LiveOutputPort live_output = {},
                     const std::function<void(std::function<void(bool cancel)>)> &on_live_control = {},
                     const std::function<void(std::function<void()>)> &on_sleep_control = {}) {
    const ReactorWake completion_wake{events_fd, completion_event_ident};
    Listener listener(options.socket);
    {
        const int lflags = fcntl(listener.fd(), F_GETFL, 0);
        if (lflags < 0 || fcntl(listener.fd(), F_SETFL, lflags | O_NONBLOCK) != 0)
            throw system_error("fcntl(O_NONBLOCK)");
    }
    {
        struct kevent change {};
        EV_SET(&change, listener.fd(), EVFILT_READ, EV_ADD, 0, 0, nullptr);
        if (kevent(events_fd, &change, 1, nullptr, 0, nullptr) != 0)
            throw system_error("kevent");
    }
    std::fprintf(stderr, "ane-dictate: serving on %s\n", options.socket.c_str());
    Engine engine{transcriber, std::move(recorder_port), options.language, options.vocab};
    engine.set_accessibility_trusted(live_output.is_trusted());
    engine.record_diag(DiagKind::engine_load, clamp_ms_i32(load_ms), options.precision == Precision::q8 ? 8 : 4,
                       "cohere_coreml");
    const auto run_server = [&](Daemon &daemon) {
        ClientReactor reactor(events_fd, listener.fd(),
                              ClientReactor::AsyncHandler([&](uint64_t request_id, std::string_view line) {
                                  return daemon.handle(request_id, line);
                              }));
        const auto flush_completions = [&] {
            daemon.actor.drain_completions([&](uint64_t req_id, std::string reply) {
                (void)reactor.complete(req_id, std::move(reply));
            });
        };
        if (on_ready)
            on_ready(events_fd, shutdown_event_ident);
        struct kevent batch[16];
        for (;;) {
            flush_completions();
            struct timespec ts {};
            const struct timespec *timeout = reactor.next_timeout(ts);
            const int n = kevent(events_fd, nullptr, 0, batch, 16, timeout);
            if (n < 0 && errno == EINTR) {
                flush_completions();
                reactor.expire_timed_out();
                continue;
            }
            if (n < 0)
                throw system_error("kevent");
            for (int i = 0; i < n; ++i) {
                if (batch[i].filter == EVFILT_SIGNAL) {
                    std::fprintf(stderr, "ane-dictate: %s, shutting down\n", strsignal(int(batch[i].ident)));
                    return;
                }
                if (batch[i].filter == EVFILT_USER && batch[i].ident == shutdown_event_ident) {
                    std::fputs("ane-dictate: main loop exited, shutting down\n", stderr);
                    return;
                }
            }
            // Reclaim finished SocketCall slots before processing new client requests.
            flush_completions();
            bool listener_ready = false;
            for (int i = 0; i < n; ++i) {
                if (batch[i].filter == EVFILT_READ && int(batch[i].ident) == listener.fd()) {
                    listener_ready = true;
                } else if (batch[i].filter == EVFILT_READ || batch[i].filter == EVFILT_WRITE) {
                    reactor.handle_event(int(batch[i].ident), batch[i].filter);
                }
            }
            if (listener_ready)
                reactor.accept_available();
            flush_completions();
            reactor.expire_timed_out();
        }
    };
    const auto idle_trim_delay = std::chrono::milliseconds(options.idle_trim_ms);
    if (!options.hotkeys || !raw_recorder) {
        const bool report_ax = static_cast<bool>(on_live_control);
        EngineActor actor(engine, nullptr, size_t(options.max_minutes) * 60 * sample_rate, options.voice_commands,
                          idle_trim_delay, std::move(wake), completion_wake, std::move(on_empty_pop), nullptr,
                          std::move(live_output));
        if (on_live_control) {
            auto mb = actor.mailbox();
            on_live_control([mb](bool cancel_req) {
                mb->post(cancel_req ? HotkeyRequest::cancel : HotkeyRequest::toggle);
            });
        }
        if (on_sleep_control) {
            auto mb = actor.mailbox();
            on_sleep_control([mb] { mb->post(HotkeyRequest::system_sleep); });
        }
        Daemon daemon{engine, actor, nullptr, report_ax};
        run_server(daemon);
        return;
    }
    // Destroyed in reverse: tap stops calling mailbox, actor stops and joins, level callback clears before Hud closes.
    Hud hud;
    struct ClearLevel {
        Recorder &r;
        ~ClearLevel() {
            r.abort();
            r.clear_level_callback();
        }
    } clear_level{*raw_recorder};
    raw_recorder->set_level_callback(
        +[](void *ctx, float rms) noexcept DICTATE_NONBLOCKING {
            if (ctx)
                static_cast<Hud *>(ctx)->set_level(rms);
        },
        &hud);
    auto modifier_release_wake = std::make_shared<WakeSignal>();
    EngineActor actor(engine, &hud, size_t(options.max_minutes) * 60 * sample_rate, options.voice_commands,
                      idle_trim_delay, std::move(wake), completion_wake, std::move(on_empty_pop),
                      modifier_release_wake);
    hud.set_sleep_callback([mailbox = actor.mailbox()] { mailbox->post(HotkeyRequest::system_sleep); });
    Hotkeys hotkeys(
        [mailbox = actor.mailbox(), &engine](Hotkey key) {
            switch (key) {
            case Hotkey::toggle:
                mailbox->post(HotkeyRequest::toggle);
                return true;
            case Hotkey::cancel:
                if (!engine.is_live())
                    return false;
                mailbox->post(HotkeyRequest::cancel);
                return true;
            }
            return false;
        },
        std::move(modifier_release_wake));
    Daemon daemon{engine, actor, &hotkeys};
    std::exception_ptr loop_error;
    {
        std::thread server_thread([&] {
            try {
                run_server(daemon);
            } catch (...) {
                loop_error = std::current_exception();
            }
            hud.stop();
        });
        // Wake kqueue via EVFILT_USER if NSApp exits directly (e.g. macOS logout/restart) without SIGTERM/SIGINT.
        struct JoinServer {
            int kq;
            std::thread &thread;
            ~JoinServer() {
                struct kevent wake_ev {};
                EV_SET(&wake_ev, shutdown_event_ident, EVFILT_USER, 0, NOTE_TRIGGER, 0, nullptr);
                while (kevent(kq, &wake_ev, 1, nullptr, 0, nullptr) < 0 && errno == EINTR) {
                }
                if (thread.joinable())
                    thread.join();
            }
        } join_server{events_fd, server_thread};
        hud.run();
    }
    if (loop_error)
        std::rethrow_exception(loop_error);
}

void serve_loaded(int events_fd, Transcriber &transcriber, const ServeOptions &options, double load_ms,
                  const std::function<void(int kq_fd, uintptr_t shutdown_ident)> &on_ready) {
    auto wake = std::make_shared<WakeSignal>();
    Recorder recorder(wake);
    serve_with_port(events_fd, transcriber, options, load_ms, wake, RecorderPort::from_recorder(recorder), on_ready,
                    {}, &recorder);
}
} // namespace

namespace detail {
void serve_for_test(Transcriber &transcriber, const ServeOptions &options, std::shared_ptr<WakeSignal> wake,
                    const std::function<void(int kq_fd, uintptr_t shutdown_ident)> &on_ready,
                    std::function<void()> on_empty_pop, RecorderPort::OpFn on_recorder_op,
                    RecorderPort::WaitFn on_wait_for) {
    Fd events(kqueue());
    if (events.get() < 0)
        throw system_error("kqueue");
    register_user_events(events.get());
    const Fd lock = ipc::claim(options.socket);
    ServeOptions opts = options;
    opts.hotkeys = false;
    RecorderPort port;
    port.op = std::move(on_recorder_op);
    port.wait_fn = std::move(on_wait_for);
    serve_with_port(events.get(), transcriber, opts, 0.0, std::move(wake), std::move(port), on_ready,
                    std::move(on_empty_pop), nullptr);
}

void serve_for_test_live(Transcriber &transcriber, const ServeOptions &options, std::shared_ptr<WakeSignal> wake,
                         const std::function<void(int kq_fd, uintptr_t shutdown_ident)> &on_ready,
                         const std::function<void(std::function<void(bool cancel)>)> &on_live_control,
                         RecorderPort::OpFn on_recorder_op, RecorderPort::WaitFn on_wait_for,
                         std::function<bool()> is_trusted, std::function<void()> on_prompt,
                         std::function<void(std::string_view)> on_type, std::function<void(size_t)> on_erase,
                         const std::function<void(std::function<void()>)> &on_sleep_control = {}) {
    Fd events(kqueue());
    if (events.get() < 0)
        throw system_error("kqueue");
    register_user_events(events.get());
    const Fd lock = ipc::claim(options.socket);
    ServeOptions opts = options;
    opts.hotkeys = false;
    RecorderPort port;
    port.op = std::move(on_recorder_op);
    port.wait_fn = std::move(on_wait_for);
    LiveOutputPort out{std::move(is_trusted), std::move(on_prompt), std::move(on_type), std::move(on_erase), {}};
    serve_with_port(events.get(), transcriber, opts, 0.0, std::move(wake), std::move(port), on_ready, {}, nullptr,
                    std::move(out), on_live_control, on_sleep_control);
}
} // namespace detail

void serve(const ServeOptions &options) {
    // Signals are taken from the kqueue, so a SIGTERM during model compilation still ends in a clean shutdown.
    Fd events(kqueue());
    if (events.get() < 0)
        throw system_error("kqueue");
    for (const int s : signals) {
        std::signal(s, SIG_IGN);
        struct kevent change {};
        EV_SET(&change, s, EVFILT_SIGNAL, EV_ADD, 0, 0, nullptr);
        if (kevent(events.get(), &change, 1, nullptr, 0, nullptr) != 0)
            throw system_error("kevent");
    }
    register_user_events(events.get());
    const Fd lock = ipc::claim(options.socket);
    const auto t = Clock::now();
    const auto transcriber = make_transcriber(options.backend, options.model, options.precision);
    transcriber->set_active_languages(options.active_languages);
    if (!options.vocab.empty())
        transcriber->set_vocab(options.vocab);
    const double load_ms = ms_since(t);
    std::fprintf(stderr, "ane-dictate: model %s loaded in %.0f ms\n", options.model.c_str(), load_ms);
    serve_loaded(events.get(), *transcriber, options, load_ms, {});
}

void serve_with_transcriber(Transcriber &transcriber, const ServeOptions &options,
                            std::function<void(int kq_fd, uintptr_t shutdown_ident)> on_ready) {
    Fd events(kqueue());
    if (events.get() < 0)
        throw system_error("kqueue");
    register_user_events(events.get());
    const Fd lock = ipc::claim(options.socket);
    ServeOptions opts = options;
    opts.hotkeys = false;
    serve_loaded(events.get(), transcriber, opts, 0.0, on_ready);
}
} // namespace dictate
