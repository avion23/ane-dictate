// Checks read_line framing over a socket pair (split writes, bytes after the newline, EOF, length limit, timeout) and
// the request/Listener/claim path over a socket in a private temporary directory. SIGPIPE keeps its default action
// throughout: a peer that hangs up must surface as an error, not kill the process.
#include "daemon/ipc.hpp"

#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <string>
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

// The line read_line returns for `chunks` written one by one and then EOF; "<eof>" for nothing, "<error>" on a throw.
std::string read_back(std::initializer_list<std::string> chunks, size_t max_line) {
    int fds[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, fds) != 0)
        std::abort();
    const Fd reader(fds[0]);
    // On its own thread: a line larger than the socket buffer blocks the writer until the reader drains it.
    std::thread writer([fd = fds[1], chunks] {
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
    shutdown(reader.get(), SHUT_RDWR);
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

            // A client that hangs up before the reply: the accepted socket reports EPIPE without raising SIGPIPE.
            const int gone = raw_connect(path);
            const Fd client(accept(listener.fd(), nullptr, nullptr));
            close(gone);
            check(throws([&] {
                      for (int i = 0; i < 2; ++i)
                          write_all(client.get(), "OK\n");
                  }),
                  "reply to a vanished client fails without SIGPIPE");

            // A daemon that hangs up without replying.
            std::thread hangup([&] { const Fd dropped(accept(listener.fd(), nullptr, nullptr)); });
            check(throws([&] { request(path, "STATUS"); }), "request fails when the daemon closes without a reply");
            hangup.join();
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
    socket_file_checks();
    if (failures)
        return EXIT_FAILURE;
    std::puts("ipc-test: all passed");
    return EXIT_SUCCESS;
}
