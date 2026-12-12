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
#include <atomic>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <limits>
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
constexpr auto audio_stall = std::chrono::milliseconds(3000);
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

// Single-owner model + recorder + FSM state; mutated exclusively on EngineActor's thread.
// `state_mirror_` publishes atomic state transitions and `diag_trace_` records wait-free operational
// telemetry so STATUS, TRACE, and hotkey cancel checks remain strictly lock-free.
struct Engine {
    Transcriber &transcriber;
    Recorder &recorder;
    const Language language;
    std::string vocab_path;

  private:
    DaemonSessionFSM fsm_;
    std::atomic<SessionState> state_mirror_{SessionState::idle};
    DiagTraceRing<256> diag_trace_;

  public:
    Engine(Transcriber &t, Recorder &r, Language lang, std::string vocab = {})
        : transcriber(t), recorder(r), language(lang), vocab_path(std::move(vocab)) {}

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

    std::string transcribe(const std::vector<float> &samples, Language lang, const char *source) {
        const auto t = Clock::now();
        auto text = transcriber(samples, lang);
        const double elapsed_ms = ms_since(t);
        record_diag(DiagKind::asr_eval, clamp_ms_i32(elapsed_ms), clamp_i32((samples.size() * 1000u) / sample_rate),
                    source ? std::string_view(source) : std::string_view("batch"));
        log_pass(source, samples.size(), t);
        return text;
    }

    // One model pass of live dictation; a tick, one of ten a second, is not logged.
    std::vector<Word> live_words(const std::vector<float> &samples, LiveStream::Pass pass) {
        const auto t = Clock::now();
        auto words = transcriber.words(samples, language);
        const double elapsed_ms = ms_since(t);
        record_diag(DiagKind::asr_eval, clamp_ms_i32(elapsed_ms), clamp_i32((samples.size() * 1000u) / sample_rate),
                    pass_diag_tag(pass), static_cast<uint8_t>(pass));
        switch (pass) {
        case LiveStream::Pass::tick:
            break;
        case LiveStream::Pass::long_cut:
            log_pass("live window", samples.size(), t);
            break;
        case LiveStream::Pass::finish:
            log_pass("live dictation", samples.size(), t);
            break;
        }
        return words;
    }
};

enum class HotkeyRequest : uint8_t { none, toggle, cancel, quit };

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

struct SocketCall {
    enum class Kind : uint8_t { start, stop, abort, transcribe, reload_vocab };
    Kind kind = Kind::abort;
    Language lang = Language::detect;
    std::string arg;
    std::vector<float> samples;
    std::string reply;
    std::exception_ptr error;
    WakeSignal done;
};

// Single-owner actor thread driving live dictation sessions and handling serialized socket RPCs without any mutexes.
class EngineActor {
    Engine &engine_;
    Hud *hud_ = nullptr;
    const size_t max_samples_;
    const bool voice_commands_;
    bool untrusted_logged_ = false;  // actor thread only
    size_t socket_start_dropped_ = 0; // actor thread only
    VoiceCommandProcessor voice_cmd_; // actor thread only
    std::shared_ptr<WakeSignal> wake_;
    std::shared_ptr<HotkeyMailbox> mailbox_;
    SpscRing<SocketCall *, 3> socket_queue_;
    std::thread thread_;

    struct EmitResult {
        bool ok = true;
        VoiceEditAction action{};
    };

    EmitResult emit_live_text(const std::string &text) {
        if (text.empty() || mailbox_->cancelled() || !engine_.is_live())
            return {};
        if (!accessibility_trusted()) {
            if (hud_ && engine_.is_live())
                hud_->set(HudState::error, {{}, "Allow Accessibility in Settings"});
            if (!std::exchange(untrusted_logged_, true)) {
                engine_.record_diag(DiagKind::warning, 0, 0, "ax_untrusted");
                prompt_accessibility();
                std::fprintf(stderr,
                             "ane-dictate: cannot type: allow %s in System Settings -> Privacy & Security -> "
                             "Accessibility (dictated text is dropped until then)\n",
                             executable_path().c_str());
            }
            return {false, {}};
        }
        VoiceEditAction action = voice_cmd_.process(text, voice_commands_);
        if (action.erase_utf8_chars > 0)
            erase_chars(action.erase_utf8_chars);
        if (!action.insert_text.empty())
            type_text(action.insert_text);
        return {true, std::move(action)};
    }

    void record_audio_health(size_t &last_dropped, size_t &last_recoveries) noexcept {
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
        }
    }

    static size_t count_words(const std::string &text, size_t before) {
        const size_t words = split_words(text).size();
        return words - (words > 0 && before > 0 && text.front() != ' ' ? 1 : 0);
    }

    std::string handle_socket_call(const SocketCall &call) {
        switch (call.kind) {
        case SocketCall::Kind::transcribe:
            return "OK " + engine_.transcribe(call.samples, call.lang, "file");
        case SocketCall::Kind::start: {
            const auto fx = engine_.transition(SessionEvent::socket_start);
            if (!fx.accepted)
                throw std::runtime_error(std::string(fx.error));
            try {
                if (fx.start_socket) {
                    socket_start_dropped_ = engine_.recorder.dropped_samples();
                    engine_.recorder.start(SampleWindow::Mode::unbounded);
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
            const size_t cur_dropped = engine_.recorder.dropped_samples();
            if (cur_dropped > socket_start_dropped_) {
                engine_.record_diag(DiagKind::mic_drop, clamp_i32(cur_dropped - socket_start_dropped_),
                                    clamp_i32(cur_dropped), "spsc_ring");
                socket_start_dropped_ = cur_dropped;
            }
            const bool silent = is_silent(samples);
            engine_.record_diag(DiagKind::mic_stop, clamp_i32(samples.size()), silent ? 1 : 0, "socket");
            if (silent) {
                std::fprintf(stderr, "ane-dictate: dictation %.2f s: no speech\n",
                             double(samples.size()) / sample_rate);
                return "OK";
            }
            return "OK " + engine_.transcribe(samples, call.lang, "dictation");
        }
        case SocketCall::Kind::abort: {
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
            return "OK";
        }
        case SocketCall::Kind::reload_vocab: {
            const std::string target = call.arg.empty() ? engine_.vocab_path : call.arg;
            engine_.transcriber.set_vocab(target);
            engine_.vocab_path = target;
            return target.empty() ? "OK cleared" : "OK " + target;
        }
        }
        throw std::runtime_error("unknown socket command");
    }

    void drain_socket_calls() {
        SocketCall *call = nullptr;
        while (socket_queue_.try_pop(call)) {
            if (!call)
                continue;
            try {
                call->reply = handle_socket_call(*call);
            } catch (...) {
                engine_.record_diag(DiagKind::error, static_cast<int32_t>(call->kind), 0, "socket_call_error");
                call->error = std::current_exception();
            }
            call->done.signal();
        }
    }

    void cancel(std::string_view error_msg = {}) {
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

    void finish(LiveStream &stream, size_t typed_words, size_t &last_dropped, size_t &last_recoveries) {
        if (mailbox_->cancelled()) {
            (void)mailbox_->take_pending();
            return cancel();
        }
        std::vector<float> tail;
        size_t total_samples = 0;
        float peak = 0.f;
        const SessionEffects begin_fx = engine_.transition(SessionEvent::live_begin_finalize);
        if (!begin_fx.accepted)
            return;
        struct DeferredAudioClose {
            Recorder &r;
            bool active = false;
            ~DeferredAudioClose() {
                if (active)
                    r.finish_stop();
            }
        } deferred_close{engine_.recorder, begin_fx.stop_live};
        if (begin_fx.stop_live) {
            auto slice = engine_.recorder.freeze_slice_from(stream.offset());
            if (slice.start > stream.offset())
                stream.rebase(slice.start);
            tail = std::move(slice.samples);
            total_samples = slice.end;
            peak = engine_.recorder.peak();
            record_audio_health(last_dropped, last_recoveries);
        }
        if (mailbox_->cancelled()) {
            (void)mailbox_->take_pending();
            return cancel();
        }
        const std::string emitted =
            stream.finish_with(tail.data(), tail.size(),
                               [this, &begin_fx](const std::vector<float> &samples, LiveStream::Pass pass) {
                                   if (engine_.session_state() != SessionState::live_finalizing)
                                       return std::vector<Word>{};
                                   if (hud_ && begin_fx.hud_set)
                                       hud_->set(*begin_fx.hud_set);
                                   return engine_.live_words(samples, pass);
                               })
                .text();
        if (mailbox_->cancelled()) {
            (void)mailbox_->take_pending();
            return cancel();
        }
        if (!engine_.is_live())
            return;
        const EmitResult typed = emit_live_text(emitted);
        if (mailbox_->cancelled()) {
            (void)mailbox_->take_pending();
            return cancel();
        }
        size_t delta_words = 0;
        if (typed.ok) {
            delta_words = count_words(typed.action.insert_text, typed_words);
            typed_words += delta_words;
        }
        engine_.record_diag(DiagKind::final_flush, clamp_i32(delta_words),
                            clamp_i32((total_samples * 1000u) / sample_rate),
                            voice_command_name(typed.action.command), typed.ok ? 1u : 0u);
        engine_.record_diag(DiagKind::mic_stop, clamp_i32(total_samples), clamp_i32(typed_words), "live");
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
        bool zero_mic_logged = false;
        std::optional<HudSnapshot> shown;
        const LiveStream::Transcribe transcribe = [this](const std::vector<float> &samples, LiveStream::Pass pass) {
            return engine_.live_words(samples, pass);
        };
        for (size_t wake_at = LiveStream::min_window;;) {
            const auto wake = engine_.recorder.wait_for(
                wake_at, Clock::now() + audio_stall,
                [this] { return mailbox_->requested() || !socket_queue_.empty(); });
            drain_socket_calls();
            switch (mailbox_->take_pending()) {
            case HotkeyRequest::quit:
            case HotkeyRequest::cancel:
                return cancel();
            case HotkeyRequest::toggle:
                return finish(stream, typed_words, last_dropped, last_recoveries);
            case HotkeyRequest::none:
                break;
            }
            if (engine_.session_state() != SessionState::live_active) {
                std::fputs("ane-dictate: live dictation aborted by a socket client\n", stderr);
                return;
            }
            const auto slice = engine_.recorder.slice_from(stream.offset());
            record_audio_health(last_dropped, last_recoveries);
            const size_t total_samples = slice.end;
            if (slice.start > stream.offset())
                stream.rebase(slice.start);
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
            const std::string text = stream.step(slice.samples.data(), slice.samples.size(), transcribe).text();
            // Everything before the window is transcribed and typed; this is what keeps an unlimited
            // session's memory at the size of its window.
            engine_.recorder.discard_before(stream.offset());
            const EmitResult typed = emit_live_text(text);
            if (!typed.ok) {
                shown.reset(); // the error is on show; draw the words again once there is something new
                continue;
            }
            if (!text.empty()) {
                const size_t delta_words = count_words(typed.action.insert_text, typed_words);
                typed_words += delta_words;
                engine_.record_diag(DiagKind::word_commit, clamp_i32(delta_words),
                                    clamp_i32(typed.action.erase_utf8_chars),
                                    voice_command_name(typed.action.command), 1u);
            }
            if (hud_ && !mailbox_->cancelled() && engine_.session_state() == SessionState::live_active) {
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
                drain_socket_calls();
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
            case HotkeyRequest::none:
            case HotkeyRequest::cancel:
                if (socket_queue_.empty() && !mailbox_->requested()) {
                    if (engine_.session_state() == SessionState::socket_recording) {
                        const size_t drained = engine_.recorder.slice_from(std::numeric_limits<size_t>::max()).end;
                        if (engine_.recorder.wait_for(
                                drained + sample_rate, Clock::now() + audio_stall,
                                [this] { return !socket_queue_.empty() || mailbox_->requested(); }) ==
                            Recorder::Wake::stopped) {
                            if (socket_queue_.empty() && !mailbox_->requested())
                                wake_->wait();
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
    EngineActor(Engine &engine, Hud *hud, size_t max_samples, bool voice_commands, std::shared_ptr<WakeSignal> wake)
        : engine_(engine), hud_(hud), max_samples_(max_samples), voice_commands_(voice_commands),
          wake_(std::move(wake)), mailbox_(std::make_shared<HotkeyMailbox>(wake_)), thread_([this] { run(); }) {}

    EngineActor(const EngineActor &) = delete;
    EngineActor &operator=(const EngineActor &) = delete;

    ~EngineActor() {
        mailbox_->post(HotkeyRequest::quit);
        if (thread_.joinable())
            thread_.join();
        drain_socket_calls();
    }

    const std::shared_ptr<HotkeyMailbox> &mailbox() const { return mailbox_; }

    std::string call(SocketCall::Kind kind, Language lang = Language::detect, std::string arg = {},
                     std::vector<float> samples = {}) {
        SocketCall sc;
        sc.kind = kind;
        sc.lang = lang;
        sc.arg = std::move(arg);
        sc.samples = std::move(samples);
        if (!socket_queue_.try_push(&sc))
            throw std::runtime_error("daemon command queue full");
        wake_->signal();
        sc.done.wait();
        if (sc.error)
            std::rethrow_exception(sc.error);
        return std::move(sc.reply);
    }
};

struct Daemon {
    const Engine &engine;
    EngineActor &actor;
    const Hotkeys *hotkeys = nullptr;

    std::string handle(std::string_view line) {
        const auto [command, rest] = head(trim(line));
        if (command == "STATUS") {
            std::string status = engine.is_recording() ? "OK recording" : "OK idle";
            // Without the permission the hotkeys do not attach and typed text is dropped.
            if ((hotkeys && !hotkeys->attached()) || !accessibility_trusted())
                status += " (waiting for Accessibility)";
            return status;
        }
        if (command == "TRACE" || command == "trace")
            return "OK " + engine.diag_trace_json();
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
            // Read the file on the socket thread so disk I/O never stalls live dictation.
            auto samples = read_wav(std::string(path));
            return actor.call(SocketCall::Kind::transcribe, lang, {}, std::move(samples));
        }
        if (command == "START")
            return actor.call(SocketCall::Kind::start);
        if (command == "STOP")
            return actor.call(SocketCall::Kind::stop, language_or(rest, engine.language));
        if (command == "ABORT")
            return actor.call(SocketCall::Kind::abort);
        if (command == "RELOAD_VOCAB")
            return actor.call(SocketCall::Kind::reload_vocab, engine.language, std::string(rest));
        throw std::runtime_error("unknown command '" + std::string(command) + "'");
    }
};
} // namespace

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
    {
        struct kevent change {};
        EV_SET(&change, shutdown_event_ident, EVFILT_USER, EV_ADD | EV_CLEAR, 0, 0, nullptr);
        if (kevent(events.get(), &change, 1, nullptr, 0, nullptr) != 0)
            throw system_error("kevent");
    }
    const Fd lock = ipc::claim(options.socket);
    const auto t = Clock::now();
    const auto transcriber = make_transcriber(options.backend, options.model, options.precision);
    transcriber->set_active_languages(options.active_languages);
    if (!options.vocab.empty())
        transcriber->set_vocab(options.vocab);
    const double load_ms = ms_since(t);
    std::fprintf(stderr, "ane-dictate: model %s loaded in %.0f ms\n", options.model.c_str(), load_ms);
    auto wake = std::make_shared<WakeSignal>();
    Recorder recorder(wake);
    Listener listener(options.socket);
    {
        const int lflags = fcntl(listener.fd(), F_GETFL, 0);
        if (lflags < 0 || fcntl(listener.fd(), F_SETFL, lflags | O_NONBLOCK) != 0)
            throw system_error("fcntl(O_NONBLOCK)");
    }
    {
        struct kevent change {};
        EV_SET(&change, listener.fd(), EVFILT_READ, EV_ADD, 0, 0, nullptr);
        if (kevent(events.get(), &change, 1, nullptr, 0, nullptr) != 0)
            throw system_error("kevent");
    }
    std::fprintf(stderr, "ane-dictate: serving on %s\n", options.socket.c_str());
    Engine engine{*transcriber, recorder, options.language, options.vocab};
    engine.record_diag(DiagKind::engine_load, clamp_ms_i32(load_ms), options.precision == Precision::q8 ? 8 : 4,
                       "cohere_coreml");
    const auto run_server = [&](Daemon &daemon) {
        ClientReactor reactor(events.get(), listener.fd(),
                              [&](std::string_view line) { return daemon.handle(line); });
        struct kevent batch[16];
        for (;;) {
            struct timespec ts {};
            const struct timespec *timeout = reactor.next_timeout(ts);
            const int n = kevent(events.get(), nullptr, 0, batch, 16, timeout);
            if (n < 0 && errno == EINTR) {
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
            reactor.expire_timed_out();
        }
    };
    if (!options.hotkeys) {
        EngineActor actor(engine, nullptr, size_t(options.max_minutes) * 60 * sample_rate, options.voice_commands,
                          wake);
        Daemon daemon{engine, actor};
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
    } clear_level{recorder};
    recorder.set_level_callback(
        +[](void *ctx, float rms) noexcept DICTATE_NONBLOCKING {
            if (ctx)
                static_cast<Hud *>(ctx)->set_level(rms);
        },
        &hud);
    EngineActor actor(engine, &hud, size_t(options.max_minutes) * 60 * sample_rate, options.voice_commands, wake);
    Hotkeys hotkeys([mailbox = actor.mailbox(), &engine](Hotkey key) {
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
    });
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
        } join_server{events.get(), server_thread};
        hud.run();
    }
    if (loop_error)
        std::rethrow_exception(loop_error);
}
} // namespace dictate
