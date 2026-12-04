#pragma once
#include <chrono>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/time.h>
#include <unistd.h>
#include <utility>

namespace dictate::ipc {
using Clock = std::chrono::steady_clock;

inline constexpr size_t max_request = 4096, max_reply = 1 << 20;
inline constexpr timeval io_timeout{2, 0}, reply_timeout{300, 0};

// RAII wrapper for a POSIX file descriptor.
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

std::runtime_error system_error(const std::string &what);

// $DARWIN_USER_TEMP_DIR/ane-dictate.sock
std::string default_socket();

void write_all(int fd, std::string_view s);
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
    int fd() const { return fd_.get(); }
};

// Sends one request line and returns the reply line without its newline, or nothing if no daemon listens. Throws
// before connecting if `line` contains a line break or is too long for the daemon to read.
std::optional<std::string> request(const std::string &socket, const std::string &line);
} // namespace dictate::ipc
