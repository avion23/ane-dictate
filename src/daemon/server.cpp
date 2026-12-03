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
// Live dictation re-transcribes its window this often once it holds at least `live_min` of audio.
// After `live_pause` of trailing quiet, the held-back last word is committed once two ticks agree;
// when TDT timestamps are available, windows longer than `timed_window_limit` trim to `timed_context` of committed
// audio so per-tick latency stays flat (~12-20 ms) even during multi-minute speech.
constexpr auto live_tick = std::chrono::milliseconds(200), audio_stall = std::chrono::milliseconds(3000);
constexpr size_t live_min = sample_rate / 2, live_pause = sample_rate * 45 / 100;
constexpr size_t timed_window_limit = 6 * sample_rate, timed_context = 2 * sample_rate;
static_assert(stream_rate == sample_rate && window_limit < max_piece_samples);

double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

std::string_view trim(std::string_view s) {
    const auto first = s.find_first_not_of(" \t\r\n");
    if (first == std::string_view::npos)
        return {};
    return s.substr(first, s.find_last_not_of(" \t\r\n") - first + 1);
}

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

    void type(const std::string &text) {
        if (!text.empty() && !cancelled())
            type_text(text);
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
                    hud_->set(HudState::cancelled);
                std::fputs("ane-dictate: live dictation not started: recording for a socket client\n", stderr);
                return;
            }
            try {
                engine_.recorder.start();
            } catch (const std::exception &e) {
                if (hud_)
                    hud_->set(HudState::cancelled);
                std::fprintf(stderr, "ane-dictate: live dictation not started: %s\n", e.what());
                return;
            }
            engine_.owner = Owner::live;
        }
        active_ = true;
        const std::string_view tag =
            std::strcmp(engine_.transcriber.encoder_device(), "ANE") == 0 ? "ANE" : "MLX";
        if (hud_) {
            HudTelemetry t{};
            t.backend = tag;
            t.rms = 0.f;
            hud_->set(HudState::listening, t);
        }
        std::fputs("ane-dictate: live dictation started\n", stderr);
        Agreement agreement;
        size_t offset = 0, seen = 0, recorded = 0; // window start; window samples at last transcript; total seen samples
        float last_latency_ms = -1.f;
        auto last_audio = Clock::now();
        for (auto next = Clock::now() + live_tick;; next = std::max(next + live_tick, Clock::now())) {
            switch (take(next)) {
            case Request::quit:
            case Request::cancel:
                return cancel();
            case Request::toggle:
                return finish(agreement, offset, tag, last_latency_ms);
            case Request::none:
                break;
            }
            std::string text;
            float pending_conf = -1.f;
            bool stalled = false;
            bool active_speech = false;
            {
                const std::lock_guard lock(engine_.mutex);
                if (engine_.owner != Owner::live) {
                    active_ = false;
                    if (hud_)
                        hud_->set(HudState::hidden);
                    std::fputs("ane-dictate: live dictation aborted by a socket client\n", stderr);
                    return;
                }
                const auto window = engine_.recorder.snapshot(offset);
                const size_t total_samples = offset + window.size();
                if (total_samples >= max_record_samples) {
                    std::fputs("ane-dictate: live dictation reached the 5 minute limit\n", stderr);
                    post(Request::toggle);
                    continue;
                }
                if (total_samples == recorded) {
                    stalled = Clock::now() - last_audio >= audio_stall;
                } else {
                    recorded = total_samples;
                    last_audio = Clock::now();
                }
                if (stalled) {
                    std::fputs("ane-dictate: live dictation cancelled: microphone stopped producing audio\n", stderr);
                } else if (window.size() == seen || window.size() < live_min) {
                    continue;
                } else if (is_silent(window)) {
                    // A muted stretch holds no words; without this the window would grow past the cut for good.
                    if (window.size() > window_limit) {
                        agreement.committed.clear();
                        agreement.committed_ends.clear();
                        agreement.pending.clear();
                        offset += window.size();
                        seen = 0;
                    }
                    if (hud_) {
                        HudTelemetry t{};
                        t.latency_ms = last_latency_ms;
                        t.backend = tag;
                        hud_->set(HudState::listening, t);
                    }
                    continue;
                } else {
                    active_speech = true;
                    seen = window.size();
                    if (window.size() <= window_limit) {
                        const bool settled = trailing_silence(window, live_pause);
                        const auto timed = engine_.transcriber.words(window, engine_.language);
                        const auto &tm = engine_.transcriber.timing();
                        last_latency_ms = float(tm.frontend_ms + tm.encoder_ms + tm.decoder_ms);
                        std::vector<std::string> words;
                        std::vector<size_t> ends;
                        words.reserve(timed.size());
                        ends.reserve(timed.size());
                        for (const auto &w : timed) {
                            words.push_back(w.text);
                            ends.push_back(w.end_sample);
                        }
                        text = commit(agreement, words, ends, settled);
                        if (!agreement.pending.empty() && agreement.pending.size() <= timed.size()) {
                            float sum = 0.f;
                            const size_t start = timed.size() - agreement.pending.size();
                            for (size_t i = start; i < timed.size(); ++i)
                                sum += timed[i].confidence;
                            pending_conf = sum / float(agreement.pending.size());
                        }
                        // Once a pause settles every word in the window, drop the finished prefix so silence does not
                        // trigger repeated full-window encoder passes.
                        if (settled && agreement.pending.empty()) {
                            const size_t keep = std::min(window.size(), sample_rate / 2);
                            offset += window.size() - keep;
                            agreement.committed.clear();
                            agreement.committed_ends.clear();
                            seen = keep;
                        } else if (window.size() > timed_window_limit && !agreement.committed_ends.empty() &&
                                   agreement.committed_ends.back() > timed_context) {
                            // Bound continuous-speech windows using TDT token timestamps, keeping 2 s of committed
                            // audio context so per-tick latency stays flat without a second re-transcription pass.
                            const size_t cut =
                                std::min(agreement.committed_ends.back() - timed_context, window.size() - sample_rate);
                            if (cut >= sample_rate) {
                                trim_committed(agreement, cut);
                                offset += cut;
                                seen = window.size() - cut;
                            }
                        }
                    } else {
                        const size_t cut = window_cut(window.data(), window.size(), agreement.committed.size(),
                                                      agreement.committed.size() + agreement.pending.size());
                        const std::vector<float> first(window.begin(), window.begin() + std::ptrdiff_t(cut));
                        // The model turns a silent head into a hallucinated phrase.
                        text = advance(agreement, is_silent(first)
                                                      ? std::string()
                                                      : engine_.transcribe(first, engine_.language, "live window"));
                        const auto &tm = engine_.transcriber.timing();
                        if (tm.chunks > 0)
                            last_latency_ms = float(tm.frontend_ms + tm.encoder_ms + tm.decoder_ms);
                        offset += cut;
                        seen = 0;
                    }
                }
            }
            if (stalled)
                return cancel();
            type(text);
            if (hud_ && !cancelled()) {
                std::string preview;
                for (const auto &word : agreement.pending) {
                    if (!preview.empty())
                        preview += ' ';
                    preview += word;
                }
                HudTelemetry t{};
                t.preview = preview;
                t.confidence = pending_conf;
                t.latency_ms = last_latency_ms;
                t.backend = tag;
                const HudState next_state =
                    (!preview.empty() || active_speech) ? HudState::speaking : HudState::listening;
                hud_->set(next_state, t);
            }
        }
    }

    void cancel() {
        {
            const std::lock_guard lock(engine_.mutex);
            if (engine_.owner == Owner::live) {
                engine_.recorder.abort();
                engine_.owner = Owner::none;
            }
        }
        if (active_.exchange(false)) {
            if (hud_)
                hud_->set(HudState::cancelled);
            std::fputs("ane-dictate: live dictation cancelled\n", stderr);
        }
    }

    void finish(Agreement &agreement, size_t offset, std::string_view tag, float last_latency_ms) {
        std::string rest;
        {
            const std::lock_guard lock(engine_.mutex);
            if (engine_.owner != Owner::live) {
                active_ = false;
                if (hud_)
                    hud_->set(HudState::hidden);
                return;
            }
            auto samples = engine_.recorder.stop();
            engine_.owner = Owner::none;
            samples.erase(samples.begin(), samples.begin() + std::ptrdiff_t(std::min(offset, samples.size())));
            if (!is_silent(samples)) {
                rest = engine_.transcribe(samples, engine_.language, "live dictation");
                const auto &tm = engine_.transcriber.timing();
                if (tm.chunks > 0)
                    last_latency_ms = float(tm.frontend_ms + tm.encoder_ms + tm.decoder_ms);
            }
        }
        const std::string emitted = flush(agreement, rest);
        type(emitted);
        if (hud_) {
            HudTelemetry t{};
            t.preview = trim(emitted);
            t.latency_ms = last_latency_ms;
            t.backend = tag;
            t.rms = 0.f;
            t.auto_hide_ms = 450;
            hud_->set(HudState::committing, t);
        }
        active_ = false;
        std::fputs("ane-dictate: live dictation stopped\n", stderr);
    }

  public:
    explicit Live(Engine &engine, Hud *hud = nullptr) : engine_(engine), hud_(hud), thread_([this] { run(); }) {}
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
            if (hotkeys && !hotkeys->attached())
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
    Live live(engine, &hud);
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
