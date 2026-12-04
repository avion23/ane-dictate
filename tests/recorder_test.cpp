// Checks Recorder::wait_for(), the event that drives a live session: what wakes it and that nothing is lost. Without
// arguments it needs no audio device; "recorder-test --device" also records 300 ms from the default input.
#include "platform/recorder.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <thread>

using namespace dictate;
using Clock = std::chrono::steady_clock;
using std::chrono::milliseconds;

namespace {
int failures = 0;

void check(bool cond, const char *what) {
    if (cond)
        return;
    std::fprintf(stderr, "FAIL %s\n", what);
    ++failures;
}

double ms_from(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }
} // namespace

int main(int argc, char **argv) {
    const bool device = argc == 2 && !std::strcmp(argv[1], "--device");
    {
        // Not recording: there is nothing to wait for, whatever the deadline.
        Recorder r;
        const auto t = Clock::now();
        check(r.wait_for(1600, t + milliseconds(2000), [] { return false; }) == Recorder::Wake::stopped,
              "wait_for without a recording returns stopped");
        check(r.wait_for(1600, t + milliseconds(2000), [] { return true; }) == Recorder::Wake::interrupted,
              "an interruption is reported first");
        check(ms_from(t) < 500.0, "and neither waits");
    }
    if (!device) {
        if (failures)
            return EXIT_FAILURE;
        std::puts("recorder-test: all passed (no device; run with --device to record)");
        return EXIT_SUCCESS;
    }

    Recorder r;
    try {
        r.start(true);
    } catch (const std::exception &e) {
        std::printf("recorder-test: skipped, no input device: %s\n", e.what());
        return 77;
    }
    {
        // Audio wakes the waiter as soon as the sample asked for is there: ticks of 100 ms, not a poll interval.
        const auto t = Clock::now();
        size_t at = 0;
        double worst_ms = 0.0;
        for (int tick = 0; tick < 3; ++tick) {
            at += 1600;
            const auto before = Clock::now();
            const auto wake = r.wait_for(at, before + milliseconds(3000), [] { return false; });
            check(wake == Recorder::Wake::audio, "audio wakes wait_for");
            check(r.snapshot(0).size() >= at, "the samples waited for are recorded");
            worst_ms = std::max(worst_ms, ms_from(before));
        }
        std::printf("recorder-test: 3 ticks of 100 ms in %.0f ms, longest wait %.0f ms\n", ms_from(t), worst_ms);
        check(ms_from(t) < 1500.0, "300 ms of audio arrive in well under the watchdog time");
    }
    {
        // A sample that does not come within the deadline is a timeout: the watchdog of a stalled microphone.
        const auto t = Clock::now();
        check(r.wait_for(size_t(1) << 40, t + milliseconds(150), [] { return false; }) == Recorder::Wake::timeout,
              "a sample that never comes times out");
        check(ms_from(t) >= 140.0 && ms_from(t) < 1000.0, "at the deadline");
    }
    {
        // interrupt() from another thread (a hotkey) ends the wait at once, and the request is not lost when it
        // comes before the wait.
        std::atomic<bool> request{false};
        std::thread hotkey([&] {
            std::this_thread::sleep_for(milliseconds(100));
            request = true;
            r.interrupt();
        });
        const auto t = Clock::now();
        const auto wake = r.wait_for(size_t(1) << 40, t + milliseconds(3000), [&] { return request.load(); });
        hotkey.join();
        check(wake == Recorder::Wake::interrupted, "interrupt() wakes wait_for");
        check(ms_from(t) < 1000.0, "long before the deadline");
        check(r.wait_for(size_t(1) << 40, Clock::now() + milliseconds(3000), [&] { return request.load(); }) ==
                  Recorder::Wake::interrupted,
              "a request posted before the wait is seen on entry");
    }
    {
        // abort() from another thread (a socket client) ends the wait as stopped.
        std::thread client([&] {
            std::this_thread::sleep_for(milliseconds(100));
            r.abort();
        });
        const auto t = Clock::now();
        const auto wake = r.wait_for(size_t(1) << 40, t + milliseconds(3000), [] { return false; });
        client.join();
        check(wake == Recorder::Wake::stopped, "abort() wakes wait_for as stopped");
        check(ms_from(t) < 1000.0, "long before the deadline");
    }
    if (failures)
        return EXIT_FAILURE;
    std::puts("recorder-test: all passed");
    return EXIT_SUCCESS;
}
