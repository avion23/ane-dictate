#include "daemon/ipc.hpp"

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>

namespace dictate::ipc {
namespace {
sockaddr_un address(const std::string &path) {
    sockaddr_un a{};
    a.sun_family = AF_UNIX;
    // A NUL would silently name the shorter path before it.
    if (path.empty() || path.size() >= sizeof a.sun_path || path.find('\0') != std::string::npos)
        throw std::runtime_error("socket path must be 1 to " + std::to_string(sizeof a.sun_path - 1) +
                                 " bytes without NUL");
    std::memcpy(a.sun_path, path.c_str(), path.size() + 1);
    return a;
}

// A stream socket whose writes to a vanished peer fail with EPIPE instead of raising SIGPIPE, whatever the process
// does about that signal. Sockets accepted from a listening one inherit the option.
Fd stream_socket() {
    Fd fd(socket(AF_UNIX, SOCK_STREAM, 0));
    if (fd.get() < 0)
        throw system_error("socket");
    const int on = 1;
    if (setsockopt(fd.get(), SOL_SOCKET, SO_NOSIGPIPE, &on, sizeof on) != 0)
        throw system_error("setsockopt(SO_NOSIGPIPE)");
    return fd;
}

Fd connect_to(const std::string &path, int &error) {
    const auto a = address(path);
    Fd fd = stream_socket();
    error = connect(fd.get(), reinterpret_cast<const sockaddr *>(&a), sizeof a) == 0 ? 0 : errno;
    return error ? Fd(-1) : std::move(fd);
}
} // namespace

std::runtime_error system_error(const std::string &what) {
    return std::runtime_error(what + ": " + std::strerror(errno));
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

std::optional<std::string> read_line(int fd, size_t max_line, Clock::time_point deadline) {
    // A connection carries one line each way, so bytes read past the newline are dropped.
    std::string line;
    char buffer[4096];
    while (line.size() < max_line) {
        if (Clock::now() > deadline)
            throw std::runtime_error("timed out waiting for a complete line");
        const auto n = read(fd, buffer, std::min(sizeof buffer, max_line - line.size()));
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
        const char *const end = std::find(buffer, buffer + n, '\n');
        line.append(buffer, size_t(end - buffer));
        if (end != buffer + n)
            return line;
    }
    throw std::runtime_error("line longer than " + std::to_string(max_line) + " bytes");
}

bool set_timeouts(int fd, const timeval &receive, const timeval &send) {
    return !setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &receive, sizeof receive) &&
           !setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &send, sizeof send);
}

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

Listener::Listener(std::string path) : fd_(stream_socket()), path_(std::move(path)) {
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

Listener::~Listener() { unlink(path_.c_str()); }

std::optional<std::string> request(const std::string &socket, const std::string &line) {
    // One line each way: a line break would cut the request short, and the daemon reads at most max_request bytes.
    if (line.find_first_of("\r\n") != std::string::npos)
        throw std::runtime_error("request contains a line break");
    if (line.size() >= max_request)
        throw std::runtime_error("request longer than " + std::to_string(max_request - 1) + " bytes");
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
} // namespace dictate::ipc
