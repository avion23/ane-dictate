#include "server.hpp"

#include "audio.hpp"
#include "macos.hpp"
#include "stream.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <sys/event.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <thread>
#include <unistd.h>
#include <utility>

namespace dictate {
namespace {
constexpr size_t max_request = 4096, max_reply = 1 << 20;
// A clip over 30 s is cut at the quietest `quiet` samples within the last `search` samples of each 30 s window,
// leaving at least `min_tail` for the next piece.
constexpr size_t search = 8 * whistle::rate, quiet = whistle::rate / 10, min_tail = 2 * whistle::rate;
constexpr timeval io_timeout{2, 0}, reply_timeout{300, 0};
constexpr int signals[] = {SIGINT, SIGTERM};
// Live dictation re-transcribes its window this often once it holds at least `live_min` of audio.
constexpr auto live_tick = std::chrono::milliseconds(375);
constexpr size_t live_min = whistle::rate;
static_assert(stream_rate == whistle::rate && window_limit < whistle::max_samples);

using Clock = std::chrono::steady_clock;

std::runtime_error system_error(const std::string &what) { return std::runtime_error(what + ": " + std::strerror(errno)); }

class Fd {
    int fd_;

  public:
    explicit Fd(int fd) : fd_(fd) {}
    Fd(Fd &&other) noexcept : fd_(std::exchange(other.fd_, -1)) {}
    Fd &operator=(Fd &&) = delete;
    ~Fd() {
        if (fd_ >= 0)
            ::close(fd_);
    }
    int get() const { return fd_; }
};

double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

sockaddr_un address(const std::string &path) {
    sockaddr_un a{};
    a.sun_family = AF_UNIX;
    if (path.empty() || path.size() >= sizeof a.sun_path)
        throw std::runtime_error("socket path must be 1 to " + std::to_string(sizeof a.sun_path - 1) + " bytes");
    std::memcpy(a.sun_path, path.c_str(), path.size() + 1);
    return a;
}

// A connected stream socket, or an invalid one with connect()'s errno in `error`.
Fd connect_to(const std::string &path, int &error) {
    const auto a = address(path);
    Fd fd(socket(AF_UNIX, SOCK_STREAM, 0));
    if (fd.get() < 0)
        throw system_error("socket");
    error = connect(fd.get(), reinterpret_cast<const sockaddr *>(&a), sizeof a) == 0 ? 0 : errno;
    return error ? Fd(-1) : std::move(fd);
}

void write_all(int fd, std::string_view s) {
    while (!s.empty()) {
        const auto n = write(fd, s.data(), s.size());
        if (n < 0 && errno == EINTR)
            continue;
        if (n <= 0)
            throw system_error("write");
        s.remove_prefix(size_t(n));
    }
}

// Reads up to the first newline, or nothing if the peer closes without sending a byte; throws on overflow, a peer that closes mid-line, or a line not complete by `deadline` (SO_RCVTIMEO bounds each read).
std::optional<std::string> read_line(int fd, size_t max_line, Clock::time_point deadline) {
    std::string line;
    char c = 0;
    while (line.size() < max_line) {
        if (Clock::now() > deadline)
            throw std::runtime_error("timed out waiting for a complete line");
        const auto n = read(fd, &c, 1);
        if (n < 0 && errno == EINTR)
            continue;
        if (n < 0 && errno == EAGAIN)
            throw std::runtime_error("timed out waiting for a complete line");
        if (n < 0)
            throw system_error("read");
        if (n == 0 && line.empty())
            return std::nullopt;
        if (n == 0)
            throw std::runtime_error("connection closed before a complete line");
        if (c == '\n')
            return line;
        line += c;
    }
    throw std::runtime_error("line longer than " + std::to_string(max_line) + " bytes");
}

bool set_timeouts(int fd, const timeval &receive, const timeval &send) {
    return !setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &receive, sizeof receive) &&
           !setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &send, sizeof send);
}

// Takes the daemon's exclusive lock on PATH.lock and removes a socket file left behind by a dead daemon. The kernel
// drops the lock with the process, so a crash never blocks the next start and a live daemon is never replaced.
Fd claim(const std::string &path) {
    address(path);
    const std::string lock_path = path + ".lock";
    Fd lock(open(lock_path.c_str(), O_RDWR | O_CREAT | O_NOFOLLOW | O_CLOEXEC | O_EXLOCK | O_NONBLOCK, 0600));
    if (lock.get() < 0 && errno == EWOULDBLOCK)
        throw std::runtime_error(path + ": another ane-dictate daemon is serving");
    if (lock.get() < 0)
        throw system_error(lock_path);
    struct stat st {};
    if (lstat(path.c_str(), &st) != 0) {
        if (errno == ENOENT)
            return lock;
        throw system_error(path);
    }
    if (!S_ISSOCK(st.st_mode))
        throw std::runtime_error(path + ": exists and is not a socket");
    if (unlink(path.c_str()) != 0)
        throw system_error(path);
    std::fprintf(stderr, "ane-dictate: removed stale socket %s\n", path.c_str());
    return lock;
}

// Owns the bound, listening socket file (mode 0600); the caller holds claim()'s lock for longer than this lives.
class Listener {
    Fd fd_;
    std::string path_;

  public:
    explicit Listener(std::string path) : fd_(socket(AF_UNIX, SOCK_STREAM, 0)), path_(std::move(path)) {
        if (fd_.get() < 0)
            throw system_error("socket");
        const auto a = address(path_);
        const mode_t mask = umask(0177);
        const int bound = bind(fd_.get(), reinterpret_cast<const sockaddr *>(&a), sizeof a);
        const int bind_errno = errno;
        umask(mask);
        if (bound != 0) {
            errno = bind_errno;
            throw system_error(path_);
        }
        if (listen(fd_.get(), 8) != 0) {
            const auto error = system_error("listen");
            unlink(path_.c_str());
            throw error;
        }
    }
    Listener(const Listener &) = delete;
    Listener &operator=(const Listener &) = delete;
    ~Listener() { unlink(path_.c_str()); }
    int fd() const { return fd_.get(); }
};

// The length of the first piece of a clip of n > whistle::max_samples samples.
size_t split_point(const float *samples, size_t n) {
    const size_t hi = std::min(whistle::max_samples, n - min_tail);
    size_t best = hi;
    float least = std::numeric_limits<float>::infinity();
    for (size_t at = hi - search; at + quiet <= hi; at += quiet / 2) {
        float energy = 0;
        vDSP_svesq(samples + at, 1, &energy, quiet);
        if (energy < least) {
            least = energy;
            best = at + quiet / 2;
        }
    }
    return best;
}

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

whistle::Language language_or(std::string_view code, whistle::Language fallback) {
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
    const whistle::Language language;
    std::mutex mutex; // guards all of the above and `owner`
    Owner owner = Owner::none;

    std::string transcribe(const std::vector<float> &samples, whistle::Language lang, const char *source) {
        const auto t = Clock::now();
        auto text = transcriber(samples, lang);
        const auto &timing = transcriber.timing();
        std::fprintf(stderr,
                     "ane-dictate: %s %.2f s in %zu chunk(s): %.1f ms (frontend %.1f, ANE %.1f, decoder %.1f)\n",
                     source, double(samples.size()) / whistle::rate, timing.chunks, ms_since(t), timing.frontend_ms,
                     timing.encoder_ms, timing.decoder_ms);
        return text;
    }
};

// Live dictation on its own thread: a toggle starts recording, every tick types the words two consecutive transcripts
// of the window agree on, the next toggle types the rest; cancel discards the rest.
class Live {
    enum class Request : uint8_t { none, toggle, cancel, quit }; // by priority

    Engine &engine_;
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
                std::fputs("ane-dictate: live dictation not started: recording for a socket client\n", stderr);
                return;
            }
            try {
                engine_.recorder.start();
            } catch (const std::exception &e) {
                std::fprintf(stderr, "ane-dictate: live dictation not started: %s\n", e.what());
                return;
            }
            engine_.owner = Owner::live;
        }
        active_ = true;
        std::fputs("ane-dictate: live dictation started\n", stderr);
        Agreement agreement;
        size_t offset = 0, seen = 0; // window start in the recording; window samples at the last transcript
        for (auto next = Clock::now() + live_tick;; next = std::max(next + live_tick, Clock::now())) {
            switch (take(next)) {
            case Request::quit:
            case Request::cancel:
                return cancel();
            case Request::toggle:
                return finish(agreement, offset);
            case Request::none:
                break;
            }
            std::string text;
            {
                const std::lock_guard lock(engine_.mutex);
                if (engine_.owner != Owner::live) {
                    active_ = false;
                    std::fputs("ane-dictate: live dictation aborted by a socket client\n", stderr);
                    return;
                }
                const auto window = engine_.recorder.snapshot(offset);
                if (offset + window.size() >= max_record_samples) {
                    std::fputs("ane-dictate: live dictation reached the 5 minute limit\n", stderr);
                    post(Request::toggle);
                    continue;
                }
                if (window.size() == seen || window.size() < live_min)
                    continue;
                if (is_silent(window)) {
                    // A muted stretch holds no words; without this the window would grow past the cut for good.
                    if (window.size() > window_limit) {
                        agreement.committed.clear();
                        agreement.pending.clear();
                        offset += window.size();
                        seen = 0;
                    }
                    continue;
                }
                seen = window.size();
                if (window.size() <= window_limit) {
                    text = commit(agreement, engine_.transcriber(window, engine_.language));
                } else {
                    const size_t cut = window_cut(window.data(), window.size(), agreement.committed.size(),
                                                  agreement.committed.size() + agreement.pending.size());
                    const std::vector<float> first(window.begin(), window.begin() + std::ptrdiff_t(cut));
                    // The model turns a silent head into a hallucinated phrase.
                    text = advance(agreement, is_silent(first) ? std::string()
                                                               : engine_.transcribe(first, engine_.language, "live window"));
                    offset += cut;
                    seen = 0;
                }
            }
            type(text);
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
        if (active_.exchange(false))
            std::fputs("ane-dictate: live dictation cancelled\n", stderr);
    }

    void finish(Agreement &agreement, size_t offset) {
        std::string rest;
        {
            const std::lock_guard lock(engine_.mutex);
            if (engine_.owner != Owner::live) {
                active_ = false;
                return;
            }
            auto samples = engine_.recorder.stop();
            engine_.owner = Owner::none;
            samples.erase(samples.begin(), samples.begin() + std::ptrdiff_t(std::min(offset, samples.size())));
            if (!is_silent(samples))
                rest = engine_.transcribe(samples, engine_.language, "live dictation");
        }
        type(flush(agreement, rest));
        active_ = false;
        std::fputs("ane-dictate: live dictation stopped\n", stderr);
    }

  public:
    explicit Live(Engine &engine) : engine_(engine), thread_([this] { run(); }) {}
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

    std::string handle(std::string_view line) {
        const auto [command, rest] = head(trim(line));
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
                std::fprintf(stderr, "ane-dictate: dictation %.2f s: no speech\n", double(samples.size()) / whistle::rate);
                return "OK";
            }
            return "OK " + engine.transcribe(samples, lang, "dictation");
        }
        if (command == "ABORT") {
            engine.recorder.abort();
            engine.owner = Owner::none;
            return "OK";
        }
        if (command == "STATUS")
            return engine.owner != Owner::none ? "OK recording" : "OK idle";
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
            return "OK " + engine.transcribe(whistle::read_wav(std::string(path)), lang, "file");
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

std::optional<whistle::Language> parse_language(std::string_view code) {
    if (code == "auto")
        return whistle::Language::detect;
    const auto &codes = whistle::language_codes;
    const auto at = std::find(codes.begin(), codes.end(), code);
    if (at == codes.end())
        return std::nullopt;
    return whistle::Language(at - codes.begin());
}

std::string default_socket() {
    char dir[PATH_MAX];
    const size_t n = confstr(_CS_DARWIN_USER_TEMP_DIR, dir, sizeof dir);
    if (n == 0 || n > sizeof dir)
        throw std::runtime_error("cannot determine the per-user temporary directory");
    std::string path(dir);
    if (path.back() != '/')
        path += '/';
    return path + "ane-dictate.sock";
}

Transcriber::Transcriber(const std::string &model_dir)
    : encoder_(model_dir), decoder_(model_dir), mel_(whistle::mels * whistle::frames),
      embeddings_(encoder_.capacity() * whistle::dim) {
    if (decoder_.dim() != whistle::dim || decoder_.frames() < encoder_.capacity())
        throw std::runtime_error(model_dir + ": decoder.bin does not match the encoder's width or frame count");
}

std::string Transcriber::operator()(const std::vector<float> &samples, whistle::Language language) {
    timing_ = {};
    const size_t n = samples.size();
    if (n < whistle::hop)
        return {};
    std::string text;
    for (size_t at = 0, size = 0; at < n; at += size) {
        size = n - at <= whistle::max_samples ? n - at : split_point(samples.data() + at, n - at);
        const auto t0 = Clock::now();
        const size_t valid = frontend_(samples.data() + at, size, mel_.data());
        const auto t1 = Clock::now();
        const size_t frames = encoder_(mel_.data(), valid, embeddings_.data());
        const auto t2 = Clock::now();
        const auto piece = decoder_.decode(embeddings_.data(), frames, language).text;
        timing_.frontend_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
        timing_.encoder_ms += std::chrono::duration<double, std::milli>(t2 - t1).count();
        timing_.decoder_ms += ms_since(t2);
        ++timing_.chunks;
        const auto trimmed = trim(piece);
        if (trimmed.empty())
            continue;
        if (!text.empty())
            text += ' ';
        text += trimmed;
    }
    std::replace_if(text.begin(), text.end(), [](char c) { return c == '\n' || c == '\r'; }, ' ');
    return text;
}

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
    const Fd lock = claim(options.socket);
    const auto t = Clock::now();
    Transcriber transcriber(options.model);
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
    Engine engine{transcriber, recorder, options.language, {}, Owner::none};
    Daemon daemon{engine};
    // Destroyed in reverse: the tap stops calling into Live before Live ends a running session.
    std::optional<Live> live;
    std::optional<Hotkeys> hotkeys;
    if (options.hotkeys) {
        live.emplace(engine);
        hotkeys.emplace([&live](Hotkey key) { return live->on_key(key); });
    }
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
}

std::optional<std::string> request(const std::string &socket, const std::string &line) {
    int error = 0;
    const auto fd = connect_to(socket, error);
    if (error == ENOENT || error == ECONNREFUSED)
        return std::nullopt;
    if (error)
        throw std::runtime_error(socket + ": " + std::strerror(error));
    if (!set_timeouts(fd.get(), reply_timeout, io_timeout))
        throw system_error("setsockopt");
    write_all(fd.get(), line + "\n");
    auto reply = read_line(fd.get(), max_reply, Clock::now() + std::chrono::seconds(reply_timeout.tv_sec));
    if (!reply)
        throw std::runtime_error(socket + ": daemon closed the connection without a reply");
    return reply;
}
} // namespace dictate
