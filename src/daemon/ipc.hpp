#pragma once
#include "core/types.hpp"

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/time.h>
#include <sys/types.h>
#include <unistd.h>
#include <utility>

namespace dictate::ipc {
using dictate::Clock;

inline constexpr size_t max_request = 4096, max_reply = 1 << 20;
inline constexpr timeval io_timeout{2, 0}, reply_timeout{300, 0};

constexpr Clock::duration to_duration(timeval tv) noexcept {
    return std::chrono::seconds(tv.tv_sec) + std::chrono::microseconds(tv.tv_usec);
}
static_assert(to_duration(io_timeout) == std::chrono::seconds(2) &&
              to_duration(reply_timeout) == std::chrono::seconds(300));

// RAII wrapper for a POSIX file descriptor.
class Fd {
    int fd_;

  public:
    constexpr explicit Fd(int fd = -1) noexcept : fd_(fd) {}
    Fd(Fd &&other) noexcept : fd_(std::exchange(other.fd_, -1)) {}
    Fd &operator=(Fd &&) = delete;
    ~Fd() {
        if (fd_ >= 0)
            ::close(fd_);
    }
    int get() const noexcept { return fd_; }
    int release() noexcept { return std::exchange(fd_, -1); }
    void reset(int fd = -1) noexcept {
        if (fd_ == fd)
            return;
        if (fd_ >= 0)
            ::close(fd_);
        fd_ = fd;
    }
};

std::runtime_error system_error(const std::string &what);

// $DARWIN_USER_TEMP_DIR/ane-dictate.sock
std::string default_socket();

void write_all(int fd, std::string_view s, Clock::time_point deadline = Clock::time_point::max());
std::optional<std::string> read_line(int fd, size_t max_line, Clock::time_point deadline);
bool set_timeouts(int fd, const timeval &receive, const timeval &send);

// Takes the daemon's exclusive O_EXLOCK on PATH.lock and removes a stale socket left by a dead daemon.
Fd claim(const std::string &path);

// Owns a bound, listening AF_UNIX socket file (mode 0600) that, like the sockets accepted from it, never raises
// SIGPIPE; caller holds claim()'s lock longer than this lives.
class Listener {
    Fd fd_;
    std::string path_;

  public:
    explicit Listener(std::string path);
    Listener(const Listener &) = delete;
    Listener &operator=(const Listener &) = delete;
    ~Listener();
    int fd() const noexcept { return fd_.get(); }
};

struct PeerReply {
    std::string reply;
    pid_t peer_pid = 0; // Kernel-verified PID of the listening AF_UNIX daemon via SOL_LOCAL/LOCAL_PEERPID (0 if unknown)
};

// Sends one request line and returns the reply line plus the listening daemon's kernel-authenticated PID, or nothing
// if no daemon listens. Throws before connecting if line contains a line break or exceeds max_request - 1 bytes.
std::optional<PeerReply> request_with_peer(const std::string &socket, const std::string &line);

// Sends one request line and returns the reply line without its newline, or nothing if no daemon listens. Throws
// before connecting if `line` contains a line break or is too long for the daemon to read.
std::optional<std::string> request(const std::string &socket, const std::string &line);

// Bounded non-blocking kqueue reactor for accepted AF_UNIX clients: multiplexes partial reads, oversized-line
// rejection, deferred async completions, and non-blocking reply writes across up to `max_clients` concurrent peers
// with strict per-phase deadlines and zero idle polling. Single-owner on the reactor thread; zero locks.
class ClientReactor {
  public:
    static constexpr size_t max_clients = 8;
    using Handler = std::function<std::string(std::string_view)>;
    // Returns an immediate reply string, or std::nullopt to defer completion until complete(request_id, reply).
    using AsyncHandler = std::function<std::optional<std::string>(uint64_t request_id, std::string_view)>;

    ClientReactor(int kq_fd, int listener_fd, Handler handler, Clock::duration timeout = to_duration(io_timeout),
                  size_t max_line = max_request, size_t max_out = max_reply);
    ClientReactor(int kq_fd, int listener_fd, AsyncHandler handler, Clock::duration timeout = to_duration(io_timeout),
                  Clock::duration pending_timeout = to_duration(reply_timeout), size_t max_line = max_request,
                  size_t max_out = max_reply);
    ClientReactor(const ClientReactor &) = delete;
    ClientReactor &operator=(const ClientReactor &) = delete;
    ~ClientReactor();

    // Populates `ts` with the earliest pending client deadline and returns `&ts`, or returns `nullptr` when idle.
    const struct timespec *next_timeout(struct timespec &ts) const noexcept;
    // Accepts queued non-blocking clients while capacity remains (pauses listener EVFILT_READ when full).
    void accept_available();
    // Handles one client EVFILT_READ or EVFILT_WRITE event from kevent().
    void handle_event(int fd, int16_t filter);
    // Completes a deferred request previously returned as std::nullopt by AsyncHandler. Returns false if the
    // request's client already timed out or disconnected (stale reply is safely dropped).
    bool complete(uint64_t request_id, std::string reply);
    // Closes any active client whose read, pending, or write phase exceeded its deadline.
    void expire_timed_out(Clock::time_point now = Clock::now());
    size_t active_clients() const noexcept { return active_count_; }

  private:
    enum class Phase : uint8_t { empty, reading, pending, writing };
    struct Slot {
        Fd fd{-1};
        Phase phase = Phase::empty;
        uint64_t request_id = 0;
        std::string rx;
        std::string tx;
        size_t tx_off = 0;
        Clock::time_point deadline{};
    };

    int kq_fd_ = -1;
    int listener_fd_ = -1;
    AsyncHandler handler_;
    Clock::duration timeout_;
    Clock::duration pending_timeout_;
    size_t max_line_ = max_request;
    size_t max_out_ = max_reply;
    std::array<Slot, max_clients> slots_{};
    size_t active_count_ = 0;
    uint64_t next_request_id_ = 0;
    bool listener_paused_ = false;

    Slot *find_slot(int fd) noexcept;
    Slot *allocate_slot() noexcept;
    void set_listener_enabled(bool enable) noexcept;
    bool try_arm_filter(int fd, int16_t filter, uint16_t flags) const noexcept;
    void arm_filter(int fd, int16_t filter, uint16_t flags) const noexcept;
    void close_slot(Slot &slot) noexcept;
    void begin_write(Slot &slot, std::string reply);
    void on_readable(Slot &slot);
    void on_pending_readable(Slot &slot);
    void on_writable(Slot &slot);
};
} // namespace dictate::ipc
