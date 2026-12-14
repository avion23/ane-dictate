// Checks read_line framing over a socket pair (split writes, bytes after the newline, EOF, length limit, timeout) and
// the request/Listener/claim path over a socket in a private temporary directory. SIGPIPE keeps its default action
// throughout: a peer that hangs up must surface as an error, not kill the process.
#include "daemon/ipc.hpp"

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <initializer_list>
#include <string>
#include <sys/event.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <thread>

using namespace dictate::ipc;

namespace {
int failures = 0;

void check(bool ok, const char *what) {
    if (ok)
        return;
    std::fprintf(stderr, "FAIL %s\n", what);
    ++failures;
}

void make_socketpair(Fd &reader, Fd &writer) {
    int fds[2]{-1, -1};
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, fds) != 0)
        std::abort();
    const int on = 1;
    if (setsockopt(fds[0], SOL_SOCKET, SO_NOSIGPIPE, &on, sizeof on) != 0 ||
        setsockopt(fds[1], SOL_SOCKET, SO_NOSIGPIPE, &on, sizeof on) != 0)
        std::abort();
    reader.reset(fds[0]);
    writer.reset(fds[1]);
}

// The line read_line returns for `chunks` written one by one and then EOF; "<eof>" for nothing, "<error>" on a throw.
std::string read_back(std::initializer_list<std::string> chunks, size_t max_line) {
    Fd reader(-1), writer_fd(-1);
    make_socketpair(reader, writer_fd);
    // On its own thread: a line larger than the socket buffer blocks the writer until the reader drains it.
    std::thread writer([fd = writer_fd.release(), chunks] {
        const Fd end(fd);
        try {
            for (const auto &chunk : chunks)
                write_all(end.get(), chunk);
        } catch (const std::runtime_error &) {
            // The reader refused the line and closed its end.
        }
    });
    std::string result;
    try {
        const auto line = read_line(reader.get(), max_line, Clock::now() + std::chrono::seconds(5));
        result = line ? *line : "<eof>";
    } catch (const std::runtime_error &) {
        result = "<error>";
    }
    reader.reset();
    writer.join();
    return result;
}

template <typename F> bool throws(F &&f) {
    try {
        f();
    } catch (const std::runtime_error &) {
        return true;
    }
    return false;
}

// A connected client socket made with plain socket calls, so the peer under test owns every option on its own end.
int raw_connect(const std::string &path) {
    sockaddr_un a{};
    a.sun_family = AF_UNIX;
    path.copy(a.sun_path, sizeof a.sun_path - 1);
    const int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0 || connect(fd, reinterpret_cast<const sockaddr *>(&a), sizeof a) != 0)
        std::abort();
    return fd;
}

void socket_file_checks() {
    char dir_template[] = "/tmp/ane-dictate-ipc-test.XXXXXX";
    const char *const made = mkdtemp(dir_template);
    if (!made)
        std::abort();
    const std::string dir = made, path = dir + "/s.sock";

    // Malformed requests are refused before anything is sent: nothing listens here, so reaching connect() would
    // report "no daemon" instead.
    check(throws([&] { request(path, "STATUS\nABORT"); }), "request refuses a line break inside the line");
    check(throws([&] { request(path, std::string(max_request, 'x')); }), "request refuses a line the daemon cannot read");
    check(throws([&] { request(path + std::string(1, '\0') + "x", "STATUS"); }), "socket path with a NUL is refused");
    check(throws([&] { request(std::string(sizeof(sockaddr_un::sun_path), 'p'), "STATUS"); }), "overlong socket path");
    check(!request(path, "STATUS").has_value(), "no socket file means no daemon");

    {
        const Fd lock = claim(path);
        check(throws([&] { claim(path); }), "second claim is refused while the first holds the lock");
        {
            const Listener listener(path);
            struct stat st {};
            check(lstat(path.c_str(), &st) == 0 && S_ISSOCK(st.st_mode) && (st.st_mode & 0777) == 0600,
                  "listener socket is mode 0600");

            // Round trip: the longest request the daemon accepts, and a reply longer than one read.
            const std::string sent(max_request - 1, 'q'), reply = "OK " + std::string(10000, 'r');
            std::string got;
            std::thread server([&] {
                const Fd client(accept(listener.fd(), nullptr, nullptr));
                if (const auto line = read_line(client.get(), max_request, Clock::now() + std::chrono::seconds(5)))
                    got = *line;
                write_all(client.get(), reply + "\n");
            });
            const auto answer = request(path, sent);
            server.join();
            check(got == sent, "request line arrives whole");
            check(answer && *answer == reply, "reply line arrives whole");

            // A client that hangs up before the reply: the accepted socket inherits SO_NOSIGPIPE from Listener
            // so even raw ::write() reports EPIPE without raising SIGPIPE, as does write_all().
            const int gone = raw_connect(path);
            const Fd client(accept(listener.fd(), nullptr, nullptr));
            int inherited_nosigpipe = 0;
            socklen_t opt_len = sizeof inherited_nosigpipe;
            check(getsockopt(client.get(), SOL_SOCKET, SO_NOSIGPIPE, &inherited_nosigpipe, &opt_len) == 0 &&
                      inherited_nosigpipe != 0,
                  "accepted socket inherits SO_NOSIGPIPE from Listener");
            close(gone);
            bool saw_raw_epipe = false;
            for (int i = 0; i < 4; ++i) {
                if (::write(client.get(), "OK\n", 3) < 0 && (errno == EPIPE || errno == ECONNRESET)) {
                    saw_raw_epipe = true;
                    break;
                }
            }
            check(saw_raw_epipe, "raw ::write on accepted socket fails with EPIPE without SIGPIPE");
            check(throws([&] {
                      for (int i = 0; i < 2; ++i)
                          write_all(client.get(), "OK\n");
                  }),
                  "reply to a vanished client fails without SIGPIPE");

            // A daemon that hangs up without replying.
            std::thread hangup([&] { const Fd dropped(accept(listener.fd(), nullptr, nullptr)); });
            check(throws([&] { request(path, "STATUS"); }), "request fails when the daemon closes without a reply");
            hangup.join();

            // Non-blocking listener accept() never blocks on an empty queue, and clearing inherited O_NONBLOCK on the
            // accepted socket keeps SO_RCVTIMEO blocking read_line() working when the client writes after a short pause.
            const int lflags = fcntl(listener.fd(), F_GETFL, 0);
            check(lflags >= 0 && fcntl(listener.fd(), F_SETFL, lflags | O_NONBLOCK) == 0,
                  "set O_NONBLOCK on listener");
            const int empty_accept = accept(listener.fd(), nullptr, nullptr);
            check(empty_accept < 0 && (errno == EAGAIN || errno == EWOULDBLOCK),
                  "non-blocking accept returns EAGAIN without blocking when no peer is queued");

            std::thread delayed_client([&] {
                const Fd c(raw_connect(path));
                std::this_thread::sleep_for(std::chrono::milliseconds(30));
                write_all(c.get(), "STATUS\n");
            });
            // Wait via kqueue for the connection, accept non-blocking, clear inherited O_NONBLOCK, then read_line().
            const Fd kq(kqueue());
            check(kq.get() >= 0, "kqueue created for listener + EVFILT_USER check");
            constexpr uintptr_t kShutdownId = 1;
            struct kevent reg[2]{};
            EV_SET(&reg[0], listener.fd(), EVFILT_READ, EV_ADD, 0, 0, nullptr);
            EV_SET(&reg[1], kShutdownId, EVFILT_USER, EV_ADD | EV_CLEAR, 0, 0, nullptr);
            check(kevent(kq.get(), reg, 2, nullptr, 0, nullptr) == 0, "register EVFILT_READ + EVFILT_USER");
            struct kevent ev {};
            check(kevent(kq.get(), nullptr, 0, &ev, 1, nullptr) == 1 && ev.filter == EVFILT_READ,
                  "kqueue reports incoming client on non-blocking listener");
            const Fd accepted(accept(listener.fd(), nullptr, nullptr));
            check(accepted.get() >= 0, "non-blocking accept succeeds for pending peer");
            const int cflags = fcntl(accepted.get(), F_GETFL, 0);
            check(cflags >= 0 && fcntl(accepted.get(), F_SETFL, cflags & ~O_NONBLOCK) == 0,
                  "clear inherited O_NONBLOCK on accepted client");
            check(set_timeouts(accepted.get(), timeval{1, 0}, timeval{1, 0}), "set client timeouts");
            const auto delayed_line = read_line(accepted.get(), max_request, Clock::now() + std::chrono::seconds(2));
            check(delayed_line && *delayed_line == "STATUS",
                  "read_line succeeds on delayed client after clearing inherited O_NONBLOCK");
            delayed_client.join();

            // EVFILT_USER wakes a blocked kqueue reactor thread immediately (e.g. macOS logout / NSApp exit).
            bool woke_by_user = false;
            std::thread reactor([&] {
                struct kevent out {};
                const int n = kevent(kq.get(), nullptr, 0, &out, 1, nullptr);
                woke_by_user = (n == 1 && out.filter == EVFILT_USER && out.ident == kShutdownId);
            });
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
            struct kevent trig {};
            EV_SET(&trig, kShutdownId, EVFILT_USER, 0, NOTE_TRIGGER, 0, nullptr);
            check(kevent(kq.get(), &trig, 1, nullptr, 0, nullptr) == 0, "trigger EVFILT_USER shutdown wake");
            reactor.join();
            check(woke_by_user, "EVFILT_USER woke blocked kqueue reactor cleanly");
        }
        struct stat st {};
        check(lstat(path.c_str(), &st) != 0, "listener removes its socket file");
    }
    {
        // A dead daemon's socket file is stale: connecting is refused and the next claim removes it.
        {
            const Fd lock = claim(path);
            const int fd = socket(AF_UNIX, SOCK_STREAM, 0);
            sockaddr_un a{};
            a.sun_family = AF_UNIX;
            path.copy(a.sun_path, sizeof a.sun_path - 1);
            if (fd < 0 || bind(fd, reinterpret_cast<const sockaddr *>(&a), sizeof a) != 0)
                std::abort();
            close(fd);
        }
        check(!request(path, "STATUS").has_value(), "stale socket file means no daemon");
        const Fd lock = claim(path);
        struct stat st {};
        check(lstat(path.c_str(), &st) != 0, "claim removes a stale socket file");
    }
    unlink((path + ".lock").c_str());
    rmdir(dir.c_str());
}

void reactor_checks() {
    char dir_template[] = "/tmp/ane-dictate-reactor-test.XXXXXX";
    const char *const made = mkdtemp(dir_template);
    if (!made)
        std::abort();
    const std::string dir = made, path = dir + "/r.sock";
    const Fd lock = claim(path);
    const Listener listener(path);
    const int lflags = fcntl(listener.fd(), F_GETFL, 0);
    check(lflags >= 0 && fcntl(listener.fd(), F_SETFL, lflags | O_NONBLOCK) == 0, "reactor listener O_NONBLOCK");

    const Fd kq(kqueue());
    check(kq.get() >= 0, "reactor kqueue");
    constexpr uintptr_t kShutdownId = 1;
    struct kevent reg[2]{};
    EV_SET(&reg[0], listener.fd(), EVFILT_READ, EV_ADD, 0, 0, nullptr);
    EV_SET(&reg[1], kShutdownId, EVFILT_USER, EV_ADD | EV_CLEAR, 0, 0, nullptr);
    check(kevent(kq.get(), reg, 2, nullptr, 0, nullptr) == 0, "reactor kevent register");

    const std::string big_payload = "OK " + std::string(131072, 'B');
    constexpr size_t kTestMaxLine = 64;
    constexpr size_t kTestMaxReply = 200000;
    constexpr auto kTestTimeout = std::chrono::milliseconds(250);

    std::thread server([&] {
        ClientReactor reactor(
            kq.get(), listener.fd(),
            [&](std::string_view line) -> std::string {
                if (line == "STATUS")
                    return "OK idle";
                if (line == "TRACE" || line == "trace")
                    return "OK {\"schema_version\": 1, \"capacity\": 256, \"total_recorded\": 0, \"count\": 0, \"events\": []}";
                if (line == "BIG")
                    return big_payload;
                if (line == "TOO_BIG")
                    return std::string(kTestMaxReply + 10, 'Z');
                return "ERR unknown";
            },
            kTestTimeout, kTestMaxLine, kTestMaxReply);
        struct kevent batch[16];
        for (;;) {
            struct timespec ts {};
            const struct timespec *to = reactor.next_timeout(ts);
            const int n = kevent(kq.get(), nullptr, 0, batch, 16, to);
            if (n < 0 && errno == EINTR) {
                reactor.expire_timed_out();
                continue;
            }
            if (n < 0)
                break;
            bool stop = false;
            for (int i = 0; i < n; ++i) {
                if (batch[i].filter == EVFILT_USER && batch[i].ident == kShutdownId) {
                    stop = true;
                    break;
                }
            }
            if (stop)
                break;
            bool listener_ready = false;
            for (int i = 0; i < n; ++i) {
                if (batch[i].filter == EVFILT_READ && int(batch[i].ident) == listener.fd())
                    listener_ready = true;
                else if (batch[i].filter == EVFILT_READ || batch[i].filter == EVFILT_WRITE)
                    reactor.handle_event(int(batch[i].ident), batch[i].filter);
            }
            if (listener_ready)
                reactor.accept_available();
            reactor.expire_timed_out();
        }
    });

    // 1. Stalled client does NOT block a healthy STATUS client.
    {
        const Fd stalled(raw_connect(path));
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
        const auto t0 = Clock::now();
        const auto reply = request(path, "STATUS");
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count();
        check(reply && *reply == "OK idle", "healthy client succeeds while stalled client is open");
        check(ms < 100, "healthy client is not blocked by stalled client");
        const auto trace_reply = request(path, "TRACE");
        check(trace_reply && trace_reply->rfind("OK {\"schema_version\": 1", 0) == 0,
              "TRACE returns single-line JSON over reactor");
        // Stalled client is eventually closed by reactor deadline expiry.
        const auto eof = read_line(stalled.get(), 64, Clock::now() + std::chrono::milliseconds(800));
        check(!eof.has_value(), "stalled client is closed cleanly on read timeout");
    }

    // 2. Partial multi-chunk read + oversized line rejection.
    {
        const Fd partial(raw_connect(path));
        write_all(partial.get(), "STA");
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        // Concurrent request succeeds while partial client is mid-line.
        const auto fast = request(path, "STATUS");
        check(fast && *fast == "OK idle", "concurrent client succeeds during partial read");
        write_all(partial.get(), "TUS\n");
        const auto got = read_line(partial.get(), 64, Clock::now() + std::chrono::milliseconds(500));
        check(got && *got == "OK idle", "partial split-chunk line completes cleanly");

        // Oversized line split across two chunks (> kTestMaxLine bytes without newline) returns ERR.
        const Fd over(raw_connect(path));
        write_all(over.get(), std::string(kTestMaxLine / 2, 'x'));
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
        write_all(over.get(), std::string(kTestMaxLine / 2 + 10, 'y'));
        const auto err = read_line(over.get(), 256, Clock::now() + std::chrono::milliseconds(500));
        check(err && err->rfind("ERR line longer than", 0) == 0, "oversized split line is rejected cleanly");
    }

    // 3. Large reply (> Unix socket send buffer) succeeds for a normal reader, and a stalled reader on a large reply
    //    neither blocks another client nor hangs past the write deadline.
    {
        const auto big = request(path, "BIG");
        check(big && *big == big_payload, "large multi-write reply arrives whole via EVFILT_WRITE");

        const auto too_big = request(path, "TOO_BIG");
        check(too_big && too_big->rfind("ERR reply longer than", 0) == 0,
              "oversized handler reply is bounded by max_out");

        const Fd slow_reader(raw_connect(path));
        write_all(slow_reader.get(), "BIG\n");
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        const auto t0 = Clock::now();
        const auto fast = request(path, "STATUS");
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count();
        check(fast && *fast == "OK idle" && ms < 100,
              "slow reader on large reply does not block healthy client");
    }

    // 4. Saturation at max_clients: 8 stalled clients pause listener without spinning; 9th client completes once
    //    slots expire.
    {
        std::array<Fd, ClientReactor::max_clients> fillers{
            Fd(raw_connect(path)), Fd(raw_connect(path)), Fd(raw_connect(path)), Fd(raw_connect(path)),
            Fd(raw_connect(path)), Fd(raw_connect(path)), Fd(raw_connect(path)), Fd(raw_connect(path)),
        };
        (void)fillers;
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
        const auto ninth = request(path, "STATUS");
        check(ninth && *ninth == "OK idle", "9th client is served cleanly after max_clients stalled slots expire");
    }

    // 5. EVFILT_USER shutdown wakes reactor immediately even while a stalled client is connected.
    {
        const Fd stalled_at_exit(raw_connect(path));
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
        const auto t0 = Clock::now();
        struct kevent trig {};
        EV_SET(&trig, kShutdownId, EVFILT_USER, 0, NOTE_TRIGGER, 0, nullptr);
        check(kevent(kq.get(), &trig, 1, nullptr, 0, nullptr) == 0, "trigger reactor shutdown");
        server.join();
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count();
        check(ms < 100, "reactor exits promptly on EVFILT_USER despite stalled client");
        (void)stalled_at_exit;
    }

    unlink((path + ".lock").c_str());
    rmdir(dir.c_str());
}

void async_reactor_checks() {
    char dir_template[] = "/tmp/ane-dictate-async-reactor.XXXXXX";
    const char *const made = mkdtemp(dir_template);
    if (!made)
        std::abort();
    const std::string dir = made, path = dir + "/a.sock";
    const Fd lock = claim(path);
    const Listener listener(path);
    const int lflags = fcntl(listener.fd(), F_GETFL, 0);
    check(lflags >= 0 && fcntl(listener.fd(), F_SETFL, lflags | O_NONBLOCK) == 0, "async reactor O_NONBLOCK");

    const Fd kq(kqueue());
    check(kq.get() >= 0, "async reactor kqueue");
    constexpr uintptr_t kShutdownId = 1;
    constexpr uintptr_t kCompleteId = 2;
    struct kevent reg[3]{};
    EV_SET(&reg[0], listener.fd(), EVFILT_READ, EV_ADD, 0, 0, nullptr);
    EV_SET(&reg[1], kShutdownId, EVFILT_USER, EV_ADD | EV_CLEAR, 0, 0, nullptr);
    EV_SET(&reg[2], kCompleteId, EVFILT_USER, EV_ADD | EV_CLEAR, 0, 0, nullptr);
    check(kevent(kq.get(), reg, 3, nullptr, 0, nullptr) == 0, "async reactor kevent register");

    std::atomic<uint64_t> pending_id{0};
    std::atomic<uint64_t> expired_id{0};
    std::atomic<bool> complete_expired_returned{true};

    std::thread server([&] {
        ClientReactor reactor(
            kq.get(), listener.fd(),
            ClientReactor::AsyncHandler([&](uint64_t req_id, std::string_view line) -> std::optional<std::string> {
                if (line == "FAST")
                    return std::string("OK fast");
                if (line == "DEFER") {
                    pending_id.store(req_id, std::memory_order_release);
                    return std::nullopt;
                }
                if (line == "EXPIRE") {
                    expired_id.store(req_id, std::memory_order_release);
                    return std::nullopt;
                }
                return std::string("ERR unknown");
            }),
            std::chrono::milliseconds(150), std::chrono::milliseconds(80));
        struct kevent batch[16];
        for (;;) {
            struct timespec ts {};
            const struct timespec *to = reactor.next_timeout(ts);
            const int n = kevent(kq.get(), nullptr, 0, batch, 16, to);
            if (n < 0 && errno == EINTR) {
                reactor.expire_timed_out();
                continue;
            }
            if (n < 0)
                break;
            bool stop = false;
            bool do_complete = false;
            for (int i = 0; i < n; ++i) {
                if (batch[i].filter == EVFILT_USER && batch[i].ident == kShutdownId)
                    stop = true;
                else if (batch[i].filter == EVFILT_USER && batch[i].ident == kCompleteId)
                    do_complete = true;
            }
            if (stop)
                break;
            if (do_complete) {
                if (const uint64_t id = pending_id.exchange(0, std::memory_order_acq_rel))
                    (void)reactor.complete(id, "OK deferred");
                if (const uint64_t stale = expired_id.exchange(0, std::memory_order_acq_rel))
                    complete_expired_returned.store(reactor.complete(stale, "OK late"), std::memory_order_release);
            }
            bool listener_ready = false;
            for (int i = 0; i < n; ++i) {
                if (batch[i].filter == EVFILT_READ && int(batch[i].ident) == listener.fd())
                    listener_ready = true;
                else if (batch[i].filter == EVFILT_READ || batch[i].filter == EVFILT_WRITE)
                    reactor.handle_event(int(batch[i].ident), batch[i].filter);
            }
            if (listener_ready)
                reactor.accept_available();
            reactor.expire_timed_out();
        }
    });

    // Deferred request does not block FAST immediate request, and completes via EVFILT_USER.
    {
        const Fd deferred(raw_connect(path));
        write_all(deferred.get(), "DEFER\n");
        const auto wait_end = Clock::now() + std::chrono::seconds(1);
        while (pending_id.load(std::memory_order_acquire) == 0 && Clock::now() < wait_end)
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        check(pending_id.load(std::memory_order_acquire) != 0, "async reactor captured deferred request_id");

        const auto t0 = Clock::now();
        const auto fast = request(path, "FAST");
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count();
        check(fast && *fast == "OK fast" && ms < 20, "FAST request answered immediately while DEFER is pending");

        struct kevent trig {};
        EV_SET(&trig, kCompleteId, EVFILT_USER, 0, NOTE_TRIGGER, 0, nullptr);
        check(kevent(kq.get(), &trig, 1, nullptr, 0, nullptr) == 0, "trigger async completion");
        const auto got = read_line(deferred.get(), 64, Clock::now() + std::chrono::seconds(1));
        check(got && *got == "OK deferred", "deferred request received completion reply");
    }

    // Pending deadline expiry closes client; late complete() returns false safely.
    {
        const Fd exp_client(raw_connect(path));
        write_all(exp_client.get(), "EXPIRE\n");
        const auto eof = read_line(exp_client.get(), 64, Clock::now() + std::chrono::milliseconds(500));
        check(!eof.has_value(), "pending request closed cleanly after pending_timeout");
        struct kevent trig {};
        EV_SET(&trig, kCompleteId, EVFILT_USER, 0, NOTE_TRIGGER, 0, nullptr);
        check(kevent(kq.get(), &trig, 1, nullptr, 0, nullptr) == 0, "trigger stale completion");
        (void)request(path, "FAST");
        check(!complete_expired_returned.load(std::memory_order_acquire),
              "complete() returns false for expired pending request");
    }

    // Flow 2: Disconnecting max_clients pending clients triggers EVFILT_READ EV_EOF and reclaims slots promptly
    // (well before pending_timeout).
    {
        const std::string eof_path = dir + "/eof.sock";
        const Fd eof_lock = claim(eof_path);
        const Listener eof_listener(eof_path);
        const int efl = fcntl(eof_listener.fd(), F_GETFL, 0);
        check(efl >= 0 && fcntl(eof_listener.fd(), F_SETFL, efl | O_NONBLOCK) == 0, "eof reactor O_NONBLOCK");
        const Fd eof_kq(kqueue());
        struct kevent ereg[2]{};
        EV_SET(&ereg[0], eof_listener.fd(), EVFILT_READ, EV_ADD, 0, 0, nullptr);
        EV_SET(&ereg[1], kShutdownId, EVFILT_USER, EV_ADD | EV_CLEAR, 0, 0, nullptr);
        check(kevent(eof_kq.get(), ereg, 2, nullptr, 0, nullptr) == 0, "eof reactor kevent register");
        std::atomic<size_t> deferred_count{0};
        std::thread eof_server([&] {
            ClientReactor reactor(
                eof_kq.get(), eof_listener.fd(),
                ClientReactor::AsyncHandler([&](uint64_t, std::string_view line) -> std::optional<std::string> {
                    if (line == "FAST")
                        return std::string("OK fast");
                    if (line == "DEFER") {
                        deferred_count.fetch_add(1, std::memory_order_release);
                        return std::nullopt;
                    }
                    return std::string("ERR unknown");
                }),
                std::chrono::seconds(5), std::chrono::seconds(5));
            struct kevent batch[16];
            for (;;) {
                struct timespec ts {};
                const struct timespec *to = reactor.next_timeout(ts);
                const int n = kevent(eof_kq.get(), nullptr, 0, batch, 16, to);
                if (n < 0 && errno == EINTR)
                    continue;
                if (n < 0)
                    break;
                bool stop = false;
                for (int i = 0; i < n; ++i)
                    if (batch[i].filter == EVFILT_USER && batch[i].ident == kShutdownId)
                        stop = true;
                if (stop)
                    break;
                bool listener_ready = false;
                for (int i = 0; i < n; ++i) {
                    if (batch[i].filter == EVFILT_READ && int(batch[i].ident) == eof_listener.fd())
                        listener_ready = true;
                    else if (batch[i].filter == EVFILT_READ || batch[i].filter == EVFILT_WRITE)
                        reactor.handle_event(int(batch[i].ident), batch[i].filter);
                }
                if (listener_ready)
                    reactor.accept_available();
                reactor.expire_timed_out();
            }
        });
        {
            std::vector<Fd> pending_clients;
            for (size_t i = 0; i < ClientReactor::max_clients; ++i) {
                Fd c(raw_connect(eof_path));
                write_all(c.get(), "DEFER\n");
                pending_clients.push_back(std::move(c));
            }
            const auto dl = Clock::now() + std::chrono::seconds(1);
            while (deferred_count.load(std::memory_order_acquire) < ClientReactor::max_clients && Clock::now() < dl)
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            check(deferred_count.load(std::memory_order_acquire) == ClientReactor::max_clients,
                  "all max_clients entered Phase::pending");
        } // All 8 pending clients disconnect simultaneously while pending_timeout is 5 s.
        const auto t0 = Clock::now();
        const auto fast = request(eof_path, "FAST");
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count();
        check(fast && *fast == "OK fast" && ms < 250,
              "disconnected pending clients reclaim slots immediately via EV_EOF (not 5 s pending_timeout)");
        struct kevent eshut {};
        EV_SET(&eshut, kShutdownId, EVFILT_USER, 0, NOTE_TRIGGER, 0, nullptr);
        (void)kevent(eof_kq.get(), &eshut, 1, nullptr, 0, nullptr);
        eof_server.join();
        unlink((eof_path + ".lock").c_str());
    }

    struct kevent shut {};
    EV_SET(&shut, kShutdownId, EVFILT_USER, 0, NOTE_TRIGGER, 0, nullptr);
    check(kevent(kq.get(), &shut, 1, nullptr, 0, nullptr) == 0, "trigger async reactor shutdown");
    server.join();
    unlink((path + ".lock").c_str());
    rmdir(dir.c_str());
}
} // namespace

int main() {
    check(read_back({"STATUS\n"}, 4096) == "STATUS", "one line");
    check(read_back({"TRANS", "CRIBE /a b", ".wav auto\n"}, 4096) == "TRANSCRIBE /a b.wav auto", "split writes");
    check(read_back({"\n"}, 4096).empty(), "empty line");
    check(read_back({"OK first\nsecond\n"}, 4096) == "OK first", "bytes after the newline are dropped");
    check(read_back({}, 4096) == "<eof>", "EOF before any byte");
    check(read_back({"partial"}, 4096) == "<error>", "EOF inside a line");
    check(read_back({std::string(7, 'x') + "\n"}, 8) == std::string(7, 'x'), "longest line that fits");
    check(read_back({std::string(8, 'x') + "\n"}, 8) == "<error>", "line at the limit is refused");
    check(read_back({std::string(10000, 'x') + "\n"}, 1 << 20) == std::string(10000, 'x'), "line longer than one read");
    {
        int fds[2];
        if (socketpair(AF_UNIX, SOCK_STREAM, 0, fds) != 0)
            std::abort();
        const Fd reader(fds[0]), writer(fds[1]);
        check(set_timeouts(reader.get(), timeval{0, 50000}, timeval{0, 50000}), "set_timeouts");
        write_all(writer.get(), "no newline");
        bool timed_out = false;
        try {
            read_line(reader.get(), 4096, Clock::now() + std::chrono::seconds(5));
        } catch (const std::runtime_error &) {
            timed_out = true;
        }
        check(timed_out, "receive timeout ends a stalled line");
    }
    {
        // Regression for macOS XNU AF_UNIX shutdown(SHUT_RDWR) before write_all():
        // sorflush zeroes peer so_rcv.sb_hiwat without setting SS_CANTSENDMORE (deadlocking poll(POLLOUT) if
        // polled before write(), whereas uipc_send discards into SS_CANTRCVMORE immediately without blocking),
        // and closing reader fails fast with EPIPE without SIGPIPE.
        Fd reader(-1), writer(-1);
        make_socketpair(reader, writer);
        check(shutdown(reader.get(), SHUT_RDWR) == 0, "shutdown(SHUT_RDWR) on AF_UNIX reader");
        const auto t0 = Clock::now();
        write_all(writer.get(), "S");
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count();
        check(ms < 100, "write_all after peer shutdown(SHUT_RDWR) returns promptly without poll(POLLOUT) deadlock");
        reader.reset();
        check(throws([&] { write_all(writer.get(), "S"); }),
              "write_all fails fast with EPIPE after peer close() without SIGPIPE");
    }
    {
        // Trickle peer: SO_RCVTIMEO (600 ms) is much larger than the overall deadline (120 ms); sending 1 byte
        // before the deadline must NOT extend the deadline by another full SO_RCVTIMEO.
        Fd reader(-1), writer_fd(-1);
        make_socketpair(reader, writer_fd);
        std::thread trickle([fd = writer_fd.release()] {
            const Fd writer(fd);
            std::this_thread::sleep_for(std::chrono::milliseconds(60));
            try {
                write_all(writer.get(), "S");
            } catch (const std::runtime_error &) {
            }
        });
        check(set_timeouts(reader.get(), timeval{0, 600000}, timeval{0, 600000}), "set_timeouts for trickle");
        const auto start = Clock::now();
        bool timed_out = false;
        try {
            (void)read_line(reader.get(), 4096, start + std::chrono::milliseconds(120));
        } catch (const std::runtime_error &) {
            timed_out = true;
        }
        const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - start).count();
        reader.reset();
        trickle.join();
        check(timed_out && elapsed_ms < 450,
              "read_line enforces overall deadline against trickle peer despite larger SO_RCVTIMEO");
    }
    {
        // read_line enforces deadline even when SO_RCVTIMEO is unset.
        int fds[2];
        if (socketpair(AF_UNIX, SOCK_STREAM, 0, fds) != 0)
            std::abort();
        const Fd reader(fds[0]), writer(fds[1]);
        write_all(writer.get(), "partial");
        const auto start = Clock::now();
        bool timed_out = false;
        try {
            (void)read_line(reader.get(), 4096, start + std::chrono::milliseconds(80));
        } catch (const std::runtime_error &) {
            timed_out = true;
        }
        const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - start).count();
        check(timed_out && elapsed_ms >= 60 && elapsed_ms < 300,
              "read_line enforces overall deadline without SO_RCVTIMEO");
    }
    {
        // write_all enforces overall deadline against a slow trickle reader even with larger SO_SNDTIMEO.
        int fds[2];
        if (socketpair(AF_UNIX, SOCK_STREAM, 0, fds) != 0)
            std::abort();
        const Fd reader(fds[0]), writer(fds[1]);
        check(set_timeouts(writer.get(), timeval{0, 600000}, timeval{0, 600000}), "set_timeouts for write_all trickle");
        const std::string payload(262144, 'w');
        std::thread slow_reader([&] {
            char b = 0;
            for (int i = 0; i < 6; ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(40));
                if (read(reader.get(), &b, 1) <= 0)
                    break;
            }
        });
        const auto start = Clock::now();
        bool timed_out = false;
        try {
            write_all(writer.get(), payload, start + std::chrono::milliseconds(120));
        } catch (const std::runtime_error &) {
            timed_out = true;
        }
        const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - start).count();
        shutdown(writer.get(), SHUT_RDWR);
        slow_reader.join();
        check(timed_out && elapsed_ms < 300,
              "write_all enforces overall deadline against slow trickle reader");
    }
    socket_file_checks();
    reactor_checks();
    async_reactor_checks();
    if (failures)
        return EXIT_FAILURE;
    std::puts("ipc-test: all passed");
    return EXIT_SUCCESS;
}
