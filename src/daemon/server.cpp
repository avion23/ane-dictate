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
constexpr size_t tick_samples = audio::live_tick_samples;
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

enum class Owner : uint8_t { none, socket, live };

// The model and the microphone, shared by the socket loop and the live dictation worker.
struct Engine {
    Transcriber &transcriber;
    Recorder &recorder;
    const Language language;
    std::string vocab_path;
    std::mutex mutex; // guards all of the above and writes to `owner`
    std::atomic<Owner> owner{Owner::none};

    Engine(Transcriber &t, Recorder &r, Language lang, std::string vocab = {})
        : transcriber(t), recorder(r), language(lang), vocab_path(std::move(vocab)) {}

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

// Live dictation on its own thread: a toggle starts recording, every tick types the words consecutive transcripts of
// the window agree on, the next toggle types the rest; cancel discards the rest. The thread sleeps in the recorder
// until the microphone has delivered the next tick of audio or a hotkey posts a request: nothing polls.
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
        engine_.recorder.interrupt(); // a session sleeps in the recorder, not on wake_
    }

    // The pending request, waiting for one; quit stays pending.
    Request take() {
        std::unique_lock lock(mutex_);
        wake_.wait(lock, [this] { return request_ != Request::none; });
        return request_ == Request::quit ? request_ : std::exchange(request_, Request::none);
    }

    // The pending request, without waiting; quit stays pending.
    Request take_pending() {
        const std::lock_guard lock(mutex_);
        return request_ == Request::quit ? request_ : std::exchange(request_, Request::none);
    }

    bool requested() {
        const std::lock_guard lock(mutex_);
        return request_ != Request::none;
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

    // The words in `text`, typed after `before` words: but for the first text of a session, text that does not start
    // with a space only completes the word typed before it (the punctuation held back at a word pause).
    static size_t count_words(const std::string &text, size_t before) {
        const size_t words = split_words(text).size();
        return words - (words > 0 && before > 0 && text.front() != ' ' ? 1 : 0);
    }

    void run() {
        for (;;) {
            switch (take()) {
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
            if (engine_.owner.load(std::memory_order_acquire) != Owner::none) {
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
            engine_.owner.store(Owner::live, std::memory_order_release);
        }
        active_ = true;
        if (hud_) {
            hud_->set_session_active(true);
            hud_->set(HudState::listening);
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
        // The sample count the next tick waits for: one tick past the last, so ticks come live_tick_ms apart on
        // average whatever the size of the bursts the device delivers in, and half a tick past the audio already
        // transcribed when the model fell behind.
        for (size_t wake_at = tick_samples;;) {
            // The timeout is the watchdog of a microphone that stopped delivering, nothing else.
            const auto wake = engine_.recorder.wait_for(wake_at, Clock::now() + audio_stall, [this] { return requested(); });
            switch (take_pending()) {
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
                if (engine_.owner.load(std::memory_order_acquire) != Owner::live) {
                    active_ = false;
                    if (hud_) {
                        hud_->set(HudState::hidden);
                        hud_->set_session_active(false);
                    }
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
                    post(Request::toggle);
                    continue;
                }
                wake_at = LiveStream::next_tick_sample(wake_at, total_samples);
                // Stopped while this session owns the recorder cannot happen; it must not spin if it does.
                stalled = wake == Recorder::Wake::timeout || wake == Recorder::Wake::stopped;
                zero_mic = !stalled && total_samples >= sample_rate * 3 / 2 && engine_.recorder.peak() == 0.f;
                if (stalled) {
                    std::fputs("ane-dictate: live dictation cancelled: microphone stopped producing audio\n", stderr);
                } else if (!zero_mic) {
                    text = stream.step(slice.samples.data(), slice.samples.size(), transcribe).text();
                    // Everything before the window is transcribed and typed; this is what keeps an unlimited
                    // session's memory at the size of its window.
                    engine_.recorder.discard_before(stream.offset());
                } else {
                    engine_.recorder.discard_before(total_samples > sample_rate ? total_samples - sample_rate : 0);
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
            typed_words += count_words(text, typed_words);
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
            if (engine_.owner.load(std::memory_order_acquire) == Owner::live) {
                engine_.recorder.abort();
                engine_.owner.store(Owner::none, std::memory_order_release);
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
            if (engine_.owner.load(std::memory_order_acquire) != Owner::live) {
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
            engine_.owner.store(Owner::none, std::memory_order_release);
        }
        const std::string emitted =
            stream.finish_with(tail.data(), tail.size(), [this](const std::vector<float> &samples, LiveStream::Pass pass) {
                      if (hud_)
                          hud_->set(HudState::finalizing);
                      const std::lock_guard lock(engine_.mutex);
                      return engine_.live_words(samples, pass);
                  }).typed;
        const bool typed = type(emitted);
        if (typed)
            typed_words += count_words(emitted, typed_words);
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
        if (command == "STATUS") {
            std::string status =
                engine.owner.load(std::memory_order_acquire) != Owner::none ? "OK recording" : "OK idle";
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
            // Read the file before locking engine.mutex so disk I/O never stalls live dictation.
            const auto samples = read_wav(std::string(path));
            const std::lock_guard lock(engine.mutex);
            return "OK " + engine.transcribe(samples, lang, "file");
        }
        const std::lock_guard lock(engine.mutex);
        if (command == "START") {
            if (engine.owner.load(std::memory_order_acquire) != Owner::none)
                throw std::runtime_error("already recording");
            engine.recorder.start();
            engine.owner.store(Owner::socket, std::memory_order_release);
            return "OK";
        }
        if (command == "STOP") {
            const auto lang = language_or(rest, engine.language);
            if (engine.owner.load(std::memory_order_acquire) == Owner::live)
                throw std::runtime_error("live dictation is running; stop it with the hotkey");
            if (engine.owner.load(std::memory_order_acquire) != Owner::socket)
                throw std::runtime_error("not recording");
            const auto samples = engine.recorder.stop();
            engine.owner.store(Owner::none, std::memory_order_release);
            if (is_silent(samples)) {
                std::fprintf(stderr, "ane-dictate: dictation %.2f s: no speech\n",
                             double(samples.size()) / sample_rate);
                return "OK";
            }
            return "OK " + engine.transcribe(samples, lang, "dictation");
        }
        if (command == "ABORT") {
            const bool was_live = engine.owner.load(std::memory_order_acquire) == Owner::live;
            engine.recorder.abort();
            engine.owner.store(Owner::none, std::memory_order_release);
            if (was_live && hud)
                hud->set(HudState::hidden);
            return "OK";
        }
        if (command == "RELOAD_VOCAB") {
            const std::string target = rest.empty() ? engine.vocab_path : std::string(rest);
            engine.transcriber.set_vocab(target);
            engine.vocab_path = target;
            return target.empty() ? "OK cleared" : "OK " + target;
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
    if (!options.vocab.empty())
        transcriber->set_vocab(options.vocab);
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
    Engine engine{*transcriber, recorder, options.language, options.vocab};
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
