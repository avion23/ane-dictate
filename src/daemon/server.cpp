#include "daemon/server.hpp"

#include "asr/coreml_backend.hpp"
#include "asr/transcriber.hpp"
#include "daemon/engine_actor.hpp"
#include "daemon/ipc.hpp"
#include "daemon/ports.hpp"
#include "platform/hud.hpp"
#include "platform/macos.hpp"
#include "platform/recorder.hpp"
#include "platform/wake_signal.hpp"

#include <array>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <memory>
#include <optional>
#include <pthread/qos.h>
#include <stdexcept>
#include <sys/event.h>
#include <thread>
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

// Splits "WORD rest" at the first space.
constexpr std::pair<std::string_view, std::string_view> head(std::string_view s) noexcept {
    const auto space = s.find(' ');
    if (space == std::string_view::npos)
        return {s, {}};
    return {s.substr(0, space), trim(s.substr(space + 1))};
}

LanguageMask language_mask_or(std::string_view code, LanguageMask fallback) {
    if (code.empty())
        return fallback;
    const auto mask = LanguageMask::parse(code);
    if (!mask)
        throw std::runtime_error("unknown language '" + std::string(code) + "'");
    return *mask;
}

static_assert(head("STOP   de ").first == "STOP" && head("STOP   de ").second == "de" &&
              head("STATUS").first == "STATUS" && head("STATUS").second.empty());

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
            // The path may contain spaces; a trailing word is a language spec only if it parses as one.
            auto path = rest;
            auto mask = engine.active_languages;
            if (const auto space = rest.rfind(' '); space != std::string_view::npos) {
                if (const auto parsed = LanguageMask::parse(rest.substr(space + 1))) {
                    mask = *parsed;
                    path = trim(rest.substr(0, space));
                }
            }
            if (path.empty() || path[0] != '/')
                throw std::runtime_error("TRANSCRIBE needs an absolute WAV path");
            if (!actor.submit(request_id, SocketCall::Kind::transcribe, Language::detect, std::string(path), mask))
                return std::string("ERR busy");
            return std::nullopt;
        }
        if (command == "START") {
            if (!actor.submit(request_id, SocketCall::Kind::start))
                return std::string("ERR busy");
            return std::nullopt;
        }
        if (command == "STOP") {
            const LanguageMask mask = language_mask_or(rest, engine.active_languages);
            if (!actor.submit(request_id, SocketCall::Kind::stop, Language::detect, {}, mask))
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

Fd make_server_kqueue(bool install_signal_filters = false) {
    Fd events(kqueue());
    if (events.get() < 0)
        throw system_error("kqueue");
    (void)fcntl(events.get(), F_SETFD, FD_CLOEXEC);
    if (install_signal_filters) {
        for (const int s : signals) {
            std::signal(s, SIG_IGN);
            struct kevent change {};
            EV_SET(&change, s, EVFILT_SIGNAL, EV_ADD, 0, 0, nullptr);
            if (kevent(events.get(), &change, 1, nullptr, 0, nullptr) != 0)
                throw system_error("kevent");
        }
    }
    for (const uintptr_t ident : {shutdown_event_ident, completion_event_ident})
        add_kqueue_user_event(events.get(), ident, "kevent");
    return events;
}

void arm_nonblocking_listener(int events_fd, int listener_fd) {
    const int lflags = fcntl(listener_fd, F_GETFL, 0);
    if (lflags < 0 || fcntl(listener_fd, F_SETFL, lflags | O_NONBLOCK) != 0)
        throw system_error("fcntl(O_NONBLOCK)");
    struct kevent change {};
    EV_SET(&change, listener_fd, EVFILT_READ, EV_ADD, 0, 0, nullptr);
    if (kevent(events_fd, &change, 1, nullptr, 0, nullptr) != 0)
        throw system_error("kevent");
}

void run_reactor_loop(int events_fd, int listener_fd, Daemon &daemon,
                      const std::function<void(int kq_fd, uintptr_t shutdown_ident)> &on_ready) {
    ClientReactor reactor(events_fd, listener_fd,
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
    std::array<struct kevent, 16> batch{};
    for (;;) {
        flush_completions();
        struct timespec ts {};
        const struct timespec *timeout = reactor.next_timeout(ts);
        const int n = kevent(events_fd, nullptr, 0, batch.data(), int(batch.size()), timeout);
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
            if (batch[i].filter == EVFILT_READ && int(batch[i].ident) == listener_fd) {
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
    arm_nonblocking_listener(events_fd, listener.fd());
    std::fprintf(stderr, "ane-dictate: serving on %s\n", options.socket.c_str());
    Engine engine{transcriber, std::move(recorder_port), options.language, options.vocab, options.active_languages};
    engine.set_accessibility_trusted(live_output.is_trusted());
    engine.record_diag(DiagKind::engine_load, clamp_ms_i32(load_ms), options.precision == Precision::q4 ? 4 : 0,
                       "cohere_coreml");

    const auto idle_trim_delay = std::chrono::milliseconds(options.idle_trim_ms);
    const size_t max_samples = size_t(options.max_minutes) * 60 * sample_rate;
    if (!options.hotkeys || !raw_recorder || options.no_hud) {
        const bool report_ax = static_cast<bool>(on_live_control);
        EngineActor actor(engine, nullptr, {max_samples, options.voice_commands, idle_trim_delay}, std::move(wake),
                          completion_wake, std::move(on_empty_pop), nullptr, std::move(live_output));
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
        run_reactor_loop(events_fd, listener.fd(), daemon, on_ready);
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
    EngineActor actor(engine, &hud, {max_samples, options.voice_commands, idle_trim_delay}, std::move(wake),
                      completion_wake, std::move(on_empty_pop), modifier_release_wake);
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
            (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
            try {
                run_reactor_loop(events_fd, listener.fd(), daemon, on_ready);
            } catch (...) {
                loop_error = std::current_exception();
            }
            hud.stop();
        });
        // Wake kqueue via EVFILT_USER if NSApp exits directly (e.g. macOS logout/restart) without SIGTERM/SIGINT.
        struct JoinServer {
            ReactorWake shutdown_wake;
            std::thread &thread;
            ~JoinServer() {
                shutdown_wake.signal();
                if (thread.joinable())
                    thread.join();
            }
        } join_server{ReactorWake{events_fd, shutdown_event_ident}, server_thread};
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
    const Fd events = make_server_kqueue();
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
    const Fd events = make_server_kqueue();
    const Fd lock = ipc::claim(options.socket);
    ServeOptions opts = options;
    opts.hotkeys = false;
    RecorderPort port;
    port.op = std::move(on_recorder_op);
    port.wait_fn = std::move(on_wait_for);
    LiveOutputPort out{std::move(is_trusted), std::move(on_prompt),
                       [type_fn = std::move(on_type), erase_fn = std::move(on_erase)](size_t erase_clusters,
                                                                                      std::string_view utf8) {
                           if (erase_clusters > 0 && erase_fn)
                               erase_fn(erase_clusters);
                           if (!utf8.empty() && type_fn)
                               type_fn(utf8);
                           return (erase_clusters > 0 || !utf8.empty()) ? TextInjectionMode::cgevent
                                                                        : TextInjectionMode::none;
                       }};
    serve_with_port(events.get(), transcriber, opts, 0.0, std::move(wake), std::move(port), on_ready, {}, nullptr,
                    std::move(out), on_live_control, on_sleep_control);
}
} // namespace detail

void serve(const ServeOptions &options) {
    // Signals are taken from the kqueue, so a SIGTERM during model compilation still ends in a clean shutdown.
    const Fd events = make_server_kqueue(/*install_signal_filters=*/true);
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
    const Fd events = make_server_kqueue();
    const Fd lock = ipc::claim(options.socket);
    ServeOptions opts = options;
    opts.hotkeys = false;
    serve_loaded(events.get(), transcriber, opts, 0.0, on_ready);
}
} // namespace dictate
