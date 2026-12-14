#include "daemon/ipc.hpp"

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <poll.h>
#include <sys/event.h>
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

// Waits until `fd` is ready for `events`, enforcing both the overall `deadline` and any smaller socket
// SO_RCVTIMEO/SO_SNDTIMEO so a trickle peer cannot stretch a deadline by resetting per-syscall timeouts.
bool poll_wait(int fd, short events, Clock::time_point deadline, int sockopt_name) {
    int64_t sock_ms = 0;
    timeval tv{0, 0};
    socklen_t len = sizeof tv;
    if (getsockopt(fd, SOL_SOCKET, sockopt_name, &tv, &len) == 0 && (tv.tv_sec > 0 || tv.tv_usec > 0))
        sock_ms = int64_t(tv.tv_sec) * 1000 + (int64_t(tv.tv_usec) + 999) / 1000;
    for (;;) {
        int wait_ms = sock_ms > 0 ? int(std::min<int64_t>(sock_ms, INT_MAX)) : -1;
        if (deadline != Clock::time_point::max()) {
            const auto now = Clock::now();
            if (now >= deadline)
                return false;
            constexpr auto max_slice = std::chrono::hours(24);
            const auto rem = (deadline - now > max_slice) ? max_slice : (deadline - now);
            const auto rem_us = std::chrono::duration_cast<std::chrono::microseconds>(rem).count();
            const int64_t rem_ms = std::max<int64_t>(1, (rem_us + 999) / 1000);
            const int clamped = int(std::min<int64_t>(rem_ms, INT_MAX));
            wait_ms = (wait_ms < 0) ? clamped : std::min(wait_ms, clamped);
        }
        struct pollfd pfd {
            fd, events, 0
        };
        const int rc = ::poll(&pfd, 1, wait_ms);
        if (rc < 0 && errno == EINTR)
            continue;
        if (rc < 0)
            throw system_error("poll");
        return rc > 0;
    }
}

struct ScopedNonBlock {
    int fd = -1;
    int saved_flags = -1;
    bool active = false;

    ScopedNonBlock(int f, bool enable) noexcept : fd(f) {
        if (!enable || fd < 0)
            return;
        const int fl = fcntl(fd, F_GETFL, 0);
        if (fl >= 0 && (fl & O_NONBLOCK) == 0 && fcntl(fd, F_SETFL, fl | O_NONBLOCK) == 0) {
            saved_flags = fl;
            active = true;
        }
    }
    ScopedNonBlock(const ScopedNonBlock &) = delete;
    ScopedNonBlock &operator=(const ScopedNonBlock &) = delete;
    ~ScopedNonBlock() {
        if (active)
            (void)fcntl(fd, F_SETFL, saved_flags);
    }
};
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

void write_all(int fd, std::string_view s, Clock::time_point deadline) {
    // Always run write() non-blocking and attempt write() before poll(POLLOUT): on macOS XNU AF_UNIX SOCK_STREAM,
    // send(..., MSG_DONTWAIT) can still block on large writes, and polling POLLOUT first deadlocks indefinitely if
    // the peer called shutdown(SHUT_RDWR) without close() (sorflush zeroes peer so_rcv.sb_hiwat without setting
    // SS_CANTSENDMORE, whereas uipc_send checks peer SS_CANTRCVMORE and fails immediately with EPIPE).
    const ScopedNonBlock nonblock(fd, true);
    while (!s.empty()) {
        if (deadline != Clock::time_point::max() && Clock::now() >= deadline)
            throw std::runtime_error("timed out writing to socket");
        const ssize_t n = ::write(fd, s.data(), s.size());
        if (n < 0 && errno == EINTR)
            continue;
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            if (!poll_wait(fd, POLLOUT, deadline, SO_SNDTIMEO))
                throw std::runtime_error("timed out writing to socket");
            continue;
        }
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
        if (!poll_wait(fd, POLLIN, deadline, SO_RCVTIMEO))
            throw std::runtime_error("timed out waiting for a complete line");
        const auto n = read(fd, buffer, std::min(sizeof buffer, max_line - line.size()));
        if (n < 0 && errno == EINTR)
            continue;
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK))
            continue;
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
    if (listen(fd_.get(), 16) != 0) {
        const auto error = system_error("listen");
        unlink(path_.c_str());
        throw error;
    }
}

Listener::~Listener() { unlink(path_.c_str()); }

namespace {
std::optional<std::string> request_impl(const std::string &socket, const std::string &line, pid_t *out_peer_pid) {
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
    if (out_peer_pid) {
        pid_t peer_pid = 0;
        socklen_t pid_len = sizeof(peer_pid);
        if (getsockopt(fd.get(), SOL_LOCAL, LOCAL_PEERPID, &peer_pid, &pid_len) != 0 || peer_pid < 0)
            peer_pid = 0;
        *out_peer_pid = peer_pid;
    }
    if (!set_timeouts(fd.get(), reply_timeout, io_timeout))
        throw system_error("setsockopt");
    const auto send_deadline =
        Clock::now() + std::chrono::seconds(io_timeout.tv_sec) + std::chrono::microseconds(io_timeout.tv_usec);
    write_all(fd.get(), line + "\n", send_deadline);
    auto reply = read_line(fd.get(), max_reply, Clock::now() + std::chrono::seconds(reply_timeout.tv_sec));
    if (!reply)
        throw std::runtime_error(socket + ": daemon closed the connection without a reply");
    return reply;
}
} // namespace

std::optional<PeerReply> request_with_peer(const std::string &socket, const std::string &line) {
    pid_t peer_pid = 0;
    auto reply = request_impl(socket, line, &peer_pid);
    if (!reply)
        return std::nullopt;
    return PeerReply{std::move(*reply), peer_pid};
}

std::optional<std::string> request(const std::string &socket, const std::string &line) {
    return request_impl(socket, line, nullptr);
}

ClientReactor::ClientReactor(int kq_fd, int listener_fd, Handler handler, Clock::duration timeout, size_t max_line,
                             size_t max_out)
    : ClientReactor(
          kq_fd, listener_fd,
          AsyncHandler([h = std::move(handler)](uint64_t, std::string_view line) -> std::optional<std::string> {
              return h(line);
          }),
          timeout, std::chrono::seconds(reply_timeout.tv_sec) + std::chrono::microseconds(reply_timeout.tv_usec),
          max_line, max_out) {}

ClientReactor::ClientReactor(int kq_fd, int listener_fd, AsyncHandler handler, Clock::duration timeout,
                             Clock::duration pending_timeout, size_t max_line, size_t max_out)
    : kq_fd_(kq_fd), listener_fd_(listener_fd), handler_(std::move(handler)), timeout_(timeout),
      pending_timeout_(pending_timeout), max_line_(max_line), max_out_(max_out) {}

ClientReactor::~ClientReactor() {
    for (Slot &slot : slots_) {
        if (slot.phase != Phase::empty)
            close_slot(slot);
    }
}

ClientReactor::Slot *ClientReactor::find_slot(int fd) noexcept {
    if (fd < 0)
        return nullptr;
    for (Slot &slot : slots_) {
        if (slot.phase != Phase::empty && slot.fd.get() == fd)
            return &slot;
    }
    return nullptr;
}

ClientReactor::Slot *ClientReactor::allocate_slot() noexcept {
    for (Slot &slot : slots_) {
        if (slot.phase == Phase::empty)
            return &slot;
    }
    return nullptr;
}

void ClientReactor::set_listener_enabled(bool enable) noexcept {
    if (kq_fd_ < 0 || listener_fd_ < 0)
        return;
    struct kevent ev {};
    EV_SET(&ev, listener_fd_, EVFILT_READ, enable ? EV_ENABLE : EV_DISABLE, 0, 0, nullptr);
    (void)kevent(kq_fd_, &ev, 1, nullptr, 0, nullptr);
    listener_paused_ = !enable;
}

void ClientReactor::arm_filter(int fd, int16_t filter, uint16_t flags) const noexcept {
    if (kq_fd_ < 0 || fd < 0)
        return;
    struct kevent ev {};
    EV_SET(&ev, fd, filter, flags, 0, 0, nullptr);
    (void)kevent(kq_fd_, &ev, 1, nullptr, 0, nullptr);
}

void ClientReactor::close_slot(Slot &slot) noexcept {
    if (slot.phase == Phase::empty)
        return;
    slot.fd.reset();
    slot.phase = Phase::empty;
    slot.request_id = 0;
    slot.rx.clear();
    std::string{}.swap(slot.tx);
    slot.tx_off = 0;
    slot.deadline = {};
    if (active_count_ > 0)
        --active_count_;
    if (listener_paused_ && active_count_ < max_clients)
        set_listener_enabled(true);
}

const struct timespec *ClientReactor::next_timeout(struct timespec &ts) const noexcept {
    if (active_count_ == 0)
        return nullptr;
    Clock::time_point earliest = Clock::time_point::max();
    for (const Slot &slot : slots_) {
        if (slot.phase != Phase::empty && slot.deadline < earliest)
            earliest = slot.deadline;
    }
    if (earliest == Clock::time_point::max())
        return nullptr;
    const auto now = Clock::now();
    if (earliest <= now) {
        ts.tv_sec = 0;
        ts.tv_nsec = 0;
        return &ts;
    }
    constexpr auto max_slice = std::chrono::hours(24);
    const auto rem = (earliest - now > max_slice) ? max_slice : (earliest - now);
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(rem).count();
    ts.tv_sec = static_cast<decltype(ts.tv_sec)>(ns / 1000000000LL);
    ts.tv_nsec = static_cast<decltype(ts.tv_nsec)>(ns % 1000000000LL);
    return &ts;
}

void ClientReactor::accept_available() {
    while (active_count_ < max_clients) {
        Fd client(accept(listener_fd_, nullptr, nullptr));
        if (client.get() < 0) {
            if (errno == EINTR || errno == ECONNABORTED)
                continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK)
                break;
            std::fprintf(stderr, "ane-dictate: accept: %s\n", std::strerror(errno));
            break;
        }
        const int cflags = fcntl(client.get(), F_GETFL, 0);
        if (cflags < 0 || ((cflags & O_NONBLOCK) == 0 && fcntl(client.get(), F_SETFL, cflags | O_NONBLOCK) != 0))
            continue;
        (void)fcntl(client.get(), F_SETFD, FD_CLOEXEC);
        const int nosigpipe = 1;
        (void)setsockopt(client.get(), SOL_SOCKET, SO_NOSIGPIPE, &nosigpipe, sizeof nosigpipe);

        uid_t uid = 0;
        gid_t gid = 0;
        if (getpeereid(client.get(), &uid, &gid) != 0)
            continue;

        Slot *slot = allocate_slot();
        if (!slot)
            break;
        slot->fd.reset(client.release());
        ++active_count_;
        if (uid != getuid()) {
            begin_write(*slot, "ERR peer is not the daemon's user");
            continue;
        }
        slot->phase = Phase::reading;
        slot->rx.clear();
        slot->tx.clear();
        slot->tx_off = 0;
        slot->deadline = Clock::now() + timeout_;
        struct kevent ev {};
        EV_SET(&ev, slot->fd.get(), EVFILT_READ, EV_ADD | EV_ENABLE, 0, 0, nullptr);
        if (kevent(kq_fd_, &ev, 1, nullptr, 0, nullptr) != 0) {
            close_slot(*slot);
            continue;
        }
    }
    if (active_count_ >= max_clients && !listener_paused_)
        set_listener_enabled(false);
}

void ClientReactor::begin_write(Slot &slot, std::string reply) {
    std::replace(reply.begin(), reply.end(), '\n', ' ');
    if (max_out_ > 0 && reply.size() >= max_out_)
        reply = "ERR reply longer than " + std::to_string(max_out_) + " bytes";
    reply.push_back('\n');
    slot.phase = Phase::writing;
    slot.tx = std::move(reply);
    slot.tx_off = 0;
    slot.deadline = Clock::now() + timeout_;
    on_writable(slot);
    if (slot.phase == Phase::writing) {
        struct kevent ev {};
        EV_SET(&ev, slot.fd.get(), EVFILT_WRITE, EV_ADD | EV_ENABLE, 0, 0, nullptr);
        if (kevent(kq_fd_, &ev, 1, nullptr, 0, nullptr) != 0)
            close_slot(slot);
    }
}

void ClientReactor::on_readable(Slot &slot) {
    if (slot.phase != Phase::reading)
        return;
    char buf[4096];
    for (;;) {
        const size_t space = max_line_ > slot.rx.size() ? max_line_ - slot.rx.size() : 0;
        if (space == 0) {
            arm_filter(slot.fd.get(), EVFILT_READ, EV_DELETE);
            slot.rx.clear();
            begin_write(slot, "ERR line longer than " + std::to_string(max_line_) + " bytes");
            return;
        }
        const ssize_t n = ::read(slot.fd.get(), buf, std::min(sizeof buf, space));
        if (n < 0 && errno == EINTR)
            continue;
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK))
            return;
        if (n <= 0) {
            close_slot(slot);
            return;
        }
        const char *const end = std::find(buf, buf + n, '\n');
        slot.rx.append(buf, size_t(end - buf));
        if (end != buf + n) {
            const uint64_t req_id = ++next_request_id_;
            std::optional<std::string> immediate;
            try {
                immediate = handler_(req_id, slot.rx);
            } catch (const std::exception &e) {
                immediate = std::string("ERR ") + e.what();
            }
            slot.rx.clear();
            if (immediate.has_value()) {
                arm_filter(slot.fd.get(), EVFILT_READ, EV_DELETE);
                begin_write(slot, std::move(*immediate));
            } else {
                // Keep EVFILT_READ armed in Phase::pending so peer disconnects (EV_EOF) reclaim slots immediately.
                slot.phase = Phase::pending;
                slot.request_id = req_id;
                slot.deadline = Clock::now() + pending_timeout_;
            }
            return;
        }
        if (slot.rx.size() >= max_line_) {
            arm_filter(slot.fd.get(), EVFILT_READ, EV_DELETE);
            slot.rx.clear();
            begin_write(slot, "ERR line longer than " + std::to_string(max_line_) + " bytes");
            return;
        }
    }
}

void ClientReactor::on_pending_readable(Slot &slot) {
    if (slot.phase != Phase::pending)
        return;
    char discard[512];
    size_t drained = 0;
    for (;;) {
        const ssize_t n = ::read(slot.fd.get(), discard, sizeof discard);
        if (n < 0 && errno == EINTR)
            continue;
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK))
            return;
        if (n <= 0) {
            close_slot(slot);
            return;
        }
        drained += size_t(n);
        if (drained >= max_line_) {
            close_slot(slot);
            return;
        }
    }
}

void ClientReactor::on_writable(Slot &slot) {
    if (slot.phase != Phase::writing)
        return;
    while (slot.tx_off < slot.tx.size()) {
        const ssize_t n = ::write(slot.fd.get(), slot.tx.data() + slot.tx_off, slot.tx.size() - slot.tx_off);
        if (n < 0 && errno == EINTR)
            continue;
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK))
            return;
        if (n <= 0) {
            std::fprintf(stderr, "ane-dictate: reply: write: %s\n", std::strerror(n < 0 ? errno : EPIPE));
            close_slot(slot);
            return;
        }
        slot.tx_off += size_t(n);
    }
    close_slot(slot);
}

bool ClientReactor::complete(uint64_t request_id, std::string reply) {
    if (request_id == 0)
        return false;
    for (Slot &slot : slots_) {
        if (slot.phase == Phase::pending && slot.request_id == request_id) {
            slot.request_id = 0;
            arm_filter(slot.fd.get(), EVFILT_READ, EV_DELETE);
            begin_write(slot, std::move(reply));
            return true;
        }
    }
    return false;
}

void ClientReactor::handle_event(int fd, int16_t filter) {
    Slot *slot = find_slot(fd);
    if (!slot)
        return;
    switch (slot->phase) {
    case Phase::empty:
        return;
    case Phase::pending:
        if (filter == EVFILT_READ)
            on_pending_readable(*slot);
        return;
    case Phase::reading:
        if (filter == EVFILT_READ)
            on_readable(*slot);
        return;
    case Phase::writing:
        if (filter == EVFILT_WRITE)
            on_writable(*slot);
        return;
    }
}

void ClientReactor::expire_timed_out(Clock::time_point now) {
    if (active_count_ == 0)
        return;
    for (Slot &slot : slots_) {
        if (slot.phase != Phase::empty && now >= slot.deadline)
            close_slot(slot);
    }
}
} // namespace dictate::ipc
