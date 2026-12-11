#include "daemon/server.hpp"

#include "asr/transcriber.hpp"
#include "core/audio_io.hpp"
#include "core/spsc_queue.hpp"
#include "core/stream.hpp"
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
using ipc::Clock;
using ipc::Fd;
using ipc::Listener;
using ipc::io_timeout;
using ipc::max_request;
using ipc::read_line;
using ipc::set_timeouts;
using ipc::system_error;
using ipc::write_all;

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

// Single-owner model + recorder + FSM state; mutated exclusively on EngineActor's thread.
// `state_mirror_` publishes atomic state transitions so STATUS and hotkey cancel checks remain wait-free.
struct Engine {
    Transcriber &transcriber;
    Recorder &recorder;
    const Language language;
    std::string vocab_path;

  private:
    DaemonSessionFSM fsm_;
    std::atomic<SessionState> state_mirror_{SessionState::idle};

  public:
    Engine(Transcriber &t, Recorder &r, Language lang, std::string vocab = {})
        : transcriber(t), recorder(r), language(lang), vocab_path(std::move(vocab)) {}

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
        log_pass(source, samples.size(), t);
        return text;
    }

    // One model pass of live dictation; a tick, one of ten a second, is not logged.
    std::vector<Word> live_words(const std::vector<float> &samples, LiveStream::Pass pass) {
        const auto t = Clock::now();
        auto words = transcriber.words(samples, language);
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
    bool untrusted_logged_ = false; // actor thread only
    std::shared_ptr<WakeSignal> wake_;
    std::shared_ptr<HotkeyMailbox> mailbox_;
    SpscRing<SocketCall *, 3> socket_queue_;
    std::thread thread_;

    bool type(const std::string &text) {
        if (text.empty() || mailbox_->cancelled() || !engine_.is_live())
            return true;
        if (accessibility_trusted()) {
            type_text(text);
            return true;
        }
        if (hud_ && engine_.is_live())
            hud_->set(HudState::error, {{}, "Allow Accessibility in Settings"});
        if (!std::exchange(untrusted_logged_, true)) {
            prompt_accessibility();
            std::fprintf(stderr,
                         "ane-dictate: cannot type: allow %s in System Settings -> Privacy & Security -> "
                         "Accessibility (dictated text is dropped until then)\n",
                         executable_path().c_str());
        }
        return false;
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
                if (fx.start_socket)
                    engine_.recorder.start(SampleWindow::Mode::unbounded);
            } catch (...) {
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
            if (is_silent(samples)) {
                std::fprintf(stderr, "ane-dictate: dictation %.2f s: no speech\n",
                             double(samples.size()) / sample_rate);
                return "OK";
            }
            return "OK " + engine_.transcribe(samples, call.lang, "dictation");
        }
        case SocketCall::Kind::abort: {
            const auto fx = engine_.transition(SessionEvent::abort);
            if (fx.abort_all)
                engine_.recorder.abort();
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

    void finish(LiveStream &stream, size_t typed_words) {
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
                .typed;
        if (mailbox_->cancelled()) {
            (void)mailbox_->take_pending();
            return cancel();
        }
        if (!engine_.is_live())
            return;
        const bool typed = type(emitted);
        if (mailbox_->cancelled()) {
            (void)mailbox_->take_pending();
            return cancel();
        }
        if (typed)
            typed_words += count_words(emitted, typed_words);
        const SessionEffects end_fx = engine_.transition(SessionEvent::live_finish_complete);
        if (!end_fx.accepted)
            return;
        if (hud_) {
            if (typed && end_fx.hud_set) // otherwise the Accessibility error stays on show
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
        try {
            if (fx.start_live)
                engine_.recorder.start(SampleWindow::Mode::sliding_window);
        } catch (const std::exception &e) {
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
                return finish(stream, typed_words);
            case HotkeyRequest::none:
                break;
            }
            if (engine_.session_state() != SessionState::live_active) {
                std::fputs("ane-dictate: live dictation aborted by a socket client\n", stderr);
                return;
            }
            const auto slice = engine_.recorder.slice_from(stream.offset());
            const size_t total_samples = slice.end;
            if (slice.start > stream.offset())
                stream.rebase(slice.start);
            if (max_samples_ && total_samples >= max_samples_) {
                std::fprintf(stderr, "ane-dictate: live dictation reached the max_minutes limit (%zu min)\n",
                             max_samples_ / (60 * sample_rate));
                return finish(stream, typed_words);
            }
            wake_at = LiveStream::next_tick_sample(wake_at, total_samples);
            const bool stalled = wake == Recorder::Wake::timeout || wake == Recorder::Wake::stopped;
            const bool zero_mic = !stalled && total_samples >= sample_rate * 3 / 2 && engine_.recorder.peak() == 0.f;
            if (stalled) {
                std::fputs("ane-dictate: live dictation cancelled: microphone stopped producing audio\n", stderr);
                return cancel("Microphone stopped");
            }
            if (zero_mic) {
                engine_.recorder.discard_before(total_samples > sample_rate ? total_samples - sample_rate : 0);
                if (!zero_mic_logged) {
                    zero_mic_logged = true;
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
            if (!type(text)) {
                shown.reset(); // the error is on show; draw the words again once there is something new
                continue;
            }
            typed_words += count_words(text, typed_words);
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
    EngineActor(Engine &engine, Hud *hud, size_t max_samples, std::shared_ptr<WakeSignal> wake)
        : engine_(engine), hud_(hud), max_samples_(max_samples), wake_(std::move(wake)),
          mailbox_(std::make_shared<HotkeyMailbox>(wake_)), thread_([this] { run(); }) {}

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
            const auto samples = read_wav(std::string(path));
            return actor.call(SocketCall::Kind::transcribe, lang, {}, samples);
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

    void serve_client(int listener) {
        Fd client(accept(listener, nullptr, nullptr));
        if (client.get() < 0) {
            if (errno == EAGAIN || errno == EWOULDBLOCK || errno == ECONNABORTED || errno == EINTR)
                return;
            std::fprintf(stderr, "ane-dictate: accept: %s\n", std::strerror(errno));
            return;
        }
        // macOS inherits O_NONBLOCK from the listening socket; restore blocking mode so SO_RCVTIMEO/SO_SNDTIMEO
        // govern client I/O instead of causing immediate EAGAIN failures in read_line()/write_all().
        const int cflags = fcntl(client.get(), F_GETFL, 0);
        if (cflags < 0 || ((cflags & O_NONBLOCK) != 0 && fcntl(client.get(), F_SETFL, cflags & ~O_NONBLOCK) != 0))
            return;
        uid_t uid = 0;
        gid_t gid = 0;
        // getpeereid fails only for a peer that already hung up.
        if (getpeereid(client.get(), &uid, &gid) != 0 || !set_timeouts(client.get(), io_timeout, io_timeout))
            return;
        std::string reply;
        try {
            if (uid != getuid())
                throw std::runtime_error("peer is not the daemon's user");
            const auto line = read_line(client.get(), max_request, Clock::now() + std::chrono::seconds(io_timeout.tv_sec));
            if (!line)
                return;
            reply = handle(*line);
        } catch (const std::exception &e) {
            reply = std::string("ERR ") + e.what();
        }
        std::replace(reply.begin(), reply.end(), '\n', ' ');
        try {
            write_all(client.get(), reply + "\n");
        } catch (const std::exception &e) {
            std::fprintf(stderr, "ane-dictate: reply: %s\n", e.what());
        }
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
    std::fprintf(stderr, "ane-dictate: model %s loaded in %.0f ms\n", options.model.c_str(), ms_since(t));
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
    const auto run_server = [&](Daemon &daemon) {
        for (;;) {
            struct kevent event {};
            const int n = kevent(events.get(), nullptr, 0, &event, 1, nullptr);
            if (n < 0 && errno == EINTR)
                continue;
            if (n < 0)
                throw system_error("kevent");
            if (event.filter == EVFILT_SIGNAL) {
                std::fprintf(stderr, "ane-dictate: %s, shutting down\n", strsignal(int(event.ident)));
                return;
            }
            if (event.filter == EVFILT_USER && event.ident == shutdown_event_ident) {
                std::fputs("ane-dictate: main loop exited, shutting down\n", stderr);
                return;
            }
            if (event.filter == EVFILT_READ && int(event.ident) == listener.fd())
                daemon.serve_client(listener.fd());
        }
    };
    if (!options.hotkeys) {
        EngineActor actor(engine, nullptr, size_t(options.max_minutes) * 60 * sample_rate, wake);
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
        +[](void *ctx, float rms) noexcept DICTATE_NONBLOCKING { static_cast<Hud *>(ctx)->set_level(rms); }, &hud);
    EngineActor actor(engine, &hud, size_t(options.max_minutes) * 60 * sample_rate, wake);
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
