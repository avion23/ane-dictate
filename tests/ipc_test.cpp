// Checks read_line framing over a socket pair: split writes, bytes after the newline, EOF, length limit, timeout.
#include "daemon/ipc.hpp"

#include <cstdio>
#include <csignal>
#include <cstdlib>
#include <initializer_list>
#include <string>
#include <sys/socket.h>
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
} // namespace

int main() {
    std::signal(SIGPIPE, SIG_IGN);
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
    if (failures)
        return EXIT_FAILURE;
    std::puts("ipc-test: all passed");
    return EXIT_SUCCESS;
}
