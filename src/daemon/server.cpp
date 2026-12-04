#include "daemon/server.hpp"

#include "asr/transcriber.hpp"
#include "core/audio_io.hpp"
#include "core/stream.hpp"
#include "daemon/ipc.hpp"
#include "platform/hud.hpp"
#include "platform/macos.hpp"
#include "platform/recorder.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <exception>
#include <mutex>
#include <optional>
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
constexpr auto live_tick = std::chrono::milliseconds(200), audio_stall = std::chrono::milliseconds(3000);
static_assert(stream_rate == sample_rate && window_limit < max_piece_samples);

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

enum class Owner : uint8_t { none, socket, live };

// The model and the microphone, shared by the socket loop and the live dictation worker.
struct Engine {
    Transcriber &transcriber;
    Recorder &recorder;
    const Language language;
    std::mutex mutex; // guards all of the above and `owner`
    Owner owner = Owner::none;

    std::string transcribe(const std::vector<float> &samples, Language lang, const char *source) {
        const auto t = Clock::now();
        auto text = transcriber(samples, lang);
        const auto &timing = transcriber.timing();
        std::fprintf(stderr, "ane-dictate: %s %.2f s in %zu chunk(s): %.1f ms (frontend %.1f, %s %.1f, decoder %.1f)\n",
                     source, double(samples.size()) / sample_rate, timing.chunks, ms_since(t), timing.frontend_ms,
                     transcriber.encoder_device(), timing.encoder_ms, timing.decoder_ms);
        return text;
    }
};

// Live dictation on its own thread: a toggle starts recording, every tick types the words two consecutive transcripts
// of the window agree on, the next toggle types the rest; cancel discards the rest.
class Live {
    enum class Request : uint8_t { none, toggle, cancel, quit }; // by priority

    Engine &engine_;
    Hud *hud_ = nullptr;
    const size_t max_samples_; // live dictation stops itself there; 0: never
    bool untrusted_logged_ = false; // live thread only
    std::mutex mutex_;
    std::condition_variable wake_;
    Request request_ = Request::none; // guarded by mutex_
    std::atomic<bool> active_{false};
    std::thread thread_;

    void post(Request request) {
        {
            const std::lock_guard lock(mutex_);
            request_ = std::max(request_, request);
        }
        wake_.notify_one();
    }

    // The pending request, waiting for one until `deadline` or, without one, indefinitely; quit stays pending.
    Request take(std::optional<Clock::time_point> deadline) {
        std::unique_lock lock(mutex_);
        const auto pending = [this] { return request_ != Request::none; };
        if (deadline)
            wake_.wait_until(lock, *deadline, pending);
        else
            wake_.wait(lock, pending);
        return request_ == Request::quit ? request_ : std::exchange(request_, Request::none);
    }

    bool cancelled() {
        const std::lock_guard lock(mutex_);
        return request_ >= Request::cancel;
    }

    // Types `text` at the cursor. False if macOS would have dropped it for want of Accessibility permission: the HUD
    // says so instead, and the log once per session.
    bool type(const std::string &text) {
        if (text.empty() || cancelled())
            return true;
        if (accessibility_trusted()) {
            type_text(text);
            return true;
        }
        if (hud_)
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

    void run() {
        for (;;) {
            switch (take(std::nullopt)) {
            case Request::quit:
                return;
            case Request::toggle:
                try {
                    session();
                } catch (const std::exception &e) {
                    std::fprintf(stderr, "ane-dictate: live dictation failed: %s\n", e.what());
                    cancel();
                }
                break;
            case Request::none:
            case Request::cancel:
                break;
            }
        }
    }

    void session() {
        {
            const std::lock_guard lock(engine_.mutex);
            if (engine_.owner != Owner::none) {
                if (hud_)
                    hud_->set(HudState::error, {{}, "Recorder busy"});
                std::fputs("ane-dictate: live dictation not started: recording for a socket client\n", stderr);
                return;
            }
            try {
                engine_.recorder.start(true);
            } catch (const std::exception &e) {
                if (hud_)
                    hud_->set(HudState::error, {{}, "Microphone unavailable"});
                std::fprintf(stderr, "ane-dictate: live dictation not started: %s\n", e.what());
                return;
            }
            engine_.owner = Owner::live;
        }
        active_ = true;
        if (hud_) {
            hud_->set_session_active(true);
            hud_->set(HudState::listening);
        }
        std::fputs("ane-dictate: live dictation started\n", stderr);
        LiveStream stream;
        size_t recorded = 0, typed_words = 0;
        untrusted_logged_ = false;
        bool zero_mic_logged = false;
        std::optional<HudSnapshot> shown;
        auto last_audio = Clock::now();
        for (auto next = Clock::now() + live_tick;; next = std::max(next + live_tick, Clock::now())) {
            switch (take(next)) {
            case Request::quit:
            case Request::cancel:
                return cancel();
            case Request::toggle:
                return finish(stream, typed_words);
            case Request::none:
                break;
            }
            std::string text;
            bool stalled = false;
            bool zero_mic = false;
            {
                const std::lock_guard lock(engine_.mutex);
                if (engine_.owner != Owner::live) {
                    active_ = false;
                    if (hud_) {
                        hud_->set(HudState::hidden);
                        hud_->set_session_active(false);
                    }
                    std::fputs("ane-dictate: live dictation aborted by a socket client\n", stderr);
                    return;
                }
                const auto window = engine_.recorder.snapshot(stream.offset());
                const size_t total_samples = stream.offset() + window.size();
                if (max_samples_ && total_samples >= max_samples_) {
                    std::fprintf(stderr, "ane-dictate: live dictation reached the max_minutes limit (%zu min)\n",
                                 max_samples_ / (60 * sample_rate));
                    post(Request::toggle);
                    continue;
                }
                if (total_samples == recorded) {
                    stalled = Clock::now() - last_audio >= audio_stall;
                } else {
                    recorded = total_samples;
                    last_audio = Clock::now();
                }
                zero_mic = !stalled && total_samples >= sample_rate * 3 / 2 && engine_.recorder.peak() == 0.f;
                if (stalled) {
                    std::fputs("ane-dictate: live dictation cancelled: microphone stopped producing audio\n", stderr);
                } else if (!zero_mic) {
                    std::string settled;
                    const auto plan = stream.plan_tick(window.data(), window.size(), settled);
                    text = std::move(settled);
                    if (plan.action == LiveStream::Action::run_words) {
                        const auto cond = stream.conditioned_window(window.data(), window.size());
                        auto timed = engine_.transcriber.words_with_alternatives(cond, engine_.language);
                        text += stream.apply_words_with_alts(window.data(), window.size(), std::move(timed),
                                                             plan.hold_words);
                    } else if (plan.action == LiveStream::Action::run_long_cut) {
                        const std::vector<float> first(window.begin(), window.begin() + std::ptrdiff_t(plan.cut_at));
                        // The model turns a silent head into a hallucinated phrase.
                        const std::string head_text =
                            is_silent(first) ? std::string()
                                             : engine_.transcribe(first, engine_.language, "live window");
                        text += stream.apply_long_cut(head_text, plan.cut_at);
                    }
                    // Everything before the window is transcribed and typed; this is what keeps an unlimited
                    // session's memory at the size of its window.
                    engine_.recorder.discard_before(stream.offset());
                }
            }
            if (stalled)
                return cancel("Microphone stopped");
            if (zero_mic) {
                if (!zero_mic_logged) {
                    zero_mic_logged = true;
                    std::fprintf(stderr,
                                 "ane-dictate: microphone produced all-zero audio; allow %s in System Settings -> "
                                 "Privacy & Security -> Microphone\n",
                                 executable_path().c_str());
                }
                if (hud_) {
                    hud_->set(HudState::error, {{}, "Allow Microphone in Settings"});
                    shown.reset();
                }
                continue;
            }
            if (!type(text)) {
                shown.reset(); // the error is on show; draw the words again once there is something new
                continue;
            }
            typed_words += split_words(text).size();
            if (hud_ && !cancelled()) {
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

    void cancel(std::string_view error_msg = {}) {
        {
            const std::lock_guard lock(engine_.mutex);
            if (engine_.owner == Owner::live) {
                engine_.recorder.abort();
                engine_.owner = Owner::none;
            }
        }
        if (active_.exchange(false)) {
            if (hud_) {
                if (error_msg.empty())
                    hud_->set(HudState::cancelled);
                else
                    hud_->set(HudState::error, {{}, error_msg});
                hud_->set_session_active(false);
            }
            std::fputs("ane-dictate: live dictation cancelled\n", stderr);
        }
    }

    void finish(LiveStream &stream, size_t typed_words) {
        std::vector<float> tail;
        size_t total_samples = 0;
        float peak = 0.f;
        {
            const std::lock_guard lock(engine_.mutex);
            if (engine_.owner != Owner::live) {
                active_ = false;
                if (hud_) {
                    hud_->set(HudState::hidden);
                    hud_->set_session_active(false);
                }
                return;
            }
            tail = engine_.recorder.stop_from(stream.offset());
            total_samples = stream.offset() + tail.size();
            peak = engine_.recorder.peak();
            engine_.owner = Owner::none;
        }
        const bool need_asr = stream.needs_finish_asr(tail.data(), tail.size());
        if (hud_ && need_asr)
            hud_->set(HudState::finalizing);
        std::string emitted;
        if (need_asr) {
            std::string rest;
            {
                const std::lock_guard lock(engine_.mutex);
                rest = engine_.transcribe(tail, engine_.language, "live dictation");
            }
            emitted = stream.finish(rest);
        } else {
            emitted = stream.finish();
        }
        const bool typed = type(emitted);
        if (typed)
            typed_words += split_words(emitted).size();
        if (hud_) {
            if (typed) // otherwise the Accessibility error stays on show
                hud_->set(HudState::committing);
            hud_->set_session_active(false);
        }
        active_ = false;
        std::fprintf(stderr, "ane-dictate: live dictation stopped (%.2f s, peak %.4f, %zu word(s))\n",
                     double(total_samples) / sample_rate, double(peak), typed_words);
    }

  public:
    Live(Engine &engine, Hud *hud, size_t max_samples)
        : engine_(engine), hud_(hud), max_samples_(max_samples), thread_([this] { run(); }) {}
    Live(const Live &) = delete;
    Live &operator=(const Live &) = delete;
    ~Live() {
        post(Request::quit);
        thread_.join();
    }

    // Called on the hotkey thread; true if the key was used.
    bool on_key(Hotkey key) {
        switch (key) {
        case Hotkey::toggle:
            post(Request::toggle);
            return true;
        case Hotkey::cancel:
            if (!active_)
                return false;
            post(Request::cancel);
            return true;
        }
        return false;
    }
};

struct Daemon {
    Engine &engine;
    Hud *hud = nullptr;
    const Hotkeys *hotkeys = nullptr;

    std::string handle(std::string_view line) {
        const auto [command, rest] = head(trim(line));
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
            // Read the file before locking engine.mutex so disk I/O never stalls live dictation.
            const auto samples = read_wav(std::string(path));
            const std::lock_guard lock(engine.mutex);
            return "OK " + engine.transcribe(samples, lang, "file");
        }
        const std::lock_guard lock(engine.mutex);
        if (command == "START") {
            if (engine.owner != Owner::none)
                throw std::runtime_error("already recording");
            engine.recorder.start();
            engine.owner = Owner::socket;
            return "OK";
        }
        if (command == "STOP") {
            const auto lang = language_or(rest, engine.language);
            if (engine.owner == Owner::live)
                throw std::runtime_error("live dictation is running; stop it with the hotkey");
            if (engine.owner != Owner::socket)
                throw std::runtime_error("not recording");
            const auto samples = engine.recorder.stop();
            engine.owner = Owner::none;
            if (is_silent(samples)) {
                std::fprintf(stderr, "ane-dictate: dictation %.2f s: no speech\n",
                             double(samples.size()) / sample_rate);
                return "OK";
            }
            return "OK " + engine.transcribe(samples, lang, "dictation");
        }
        if (command == "ABORT") {
            const bool was_live = engine.owner == Owner::live;
            engine.recorder.abort();
            engine.owner = Owner::none;
            if (was_live && hud)
                hud->set(HudState::hidden);
            return "OK";
        }
        if (command == "STATUS") {
            std::string status = engine.owner != Owner::none ? "OK recording" : "OK idle";
            // Without the permission the hotkeys do not attach and typed text is dropped.
            if ((hotkeys && !hotkeys->attached()) || !accessibility_trusted())
                status += " (waiting for Accessibility)";
            return status;
        }
        throw std::runtime_error("unknown command '" + std::string(command) + "'");
    }

    void serve_client(int listener) {
        Fd client(accept(listener, nullptr, nullptr));
        if (client.get() < 0) {
            std::fprintf(stderr, "ane-dictate: accept: %s\n", std::strerror(errno));
            return;
        }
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
    const Fd lock = ipc::claim(options.socket);
    const auto t = Clock::now();
    const auto transcriber = make_transcriber(options.backend, options.model, options.precision);
    std::fprintf(stderr, "ane-dictate: model %s loaded in %.0f ms\n", options.model.c_str(), ms_since(t));
    Recorder recorder;
    Listener listener(options.socket);
    {
        struct kevent change {};
        EV_SET(&change, listener.fd(), EVFILT_READ, EV_ADD, 0, 0, nullptr);
        if (kevent(events.get(), &change, 1, nullptr, 0, nullptr) != 0)
            throw system_error("kevent");
    }
    std::fprintf(stderr, "ane-dictate: serving on %s\n", options.socket.c_str());
    Engine engine{*transcriber, recorder, options.language, {}, Owner::none};
    Daemon daemon{engine};
    const auto serve_loop = [&] {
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
            daemon.serve_client(listener.fd());
        }
    };
    if (!options.hotkeys) {
        serve_loop();
        return;
    }
    // Destroyed in reverse: tap stops calling Live, Live & callback clear finish before Hud closes on the main thread.
    Hud hud;
    struct ClearLevel {
        Recorder &r;
        // A socket client's recording may still run; the callback is only replaced while the queue is stopped.
        ~ClearLevel() {
            r.abort();
            r.set_level_callback({});
        }
    } clear_level{recorder};
    recorder.set_level_callback([&hud](float rms) { hud.set_level(rms); });
    daemon.hud = &hud;
    Live live(engine, &hud, size_t(options.max_minutes) * 60 * sample_rate);
    Hotkeys hotkeys([&live](Hotkey key) { return live.on_key(key); });
    daemon.hotkeys = &hotkeys;
    std::exception_ptr loop_error;
    std::thread server_thread([&] {
        try {
            serve_loop();
        } catch (...) {
            loop_error = std::current_exception();
        }
        hud.stop();
    });
    hud.run();
    server_thread.join();
    if (loop_error)
        std::rethrow_exception(loop_error);
}
} // namespace dictate
