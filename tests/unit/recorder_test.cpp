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
        const auto empty_slice = r.slice_from(0);
        check(empty_slice.samples.empty() && empty_slice.start == 0 && empty_slice.end == 0,
              "slice_from on idle recorder is empty");
    }
    {
        // Sliding window cap (used by Recorder::start(Mode::sliding_window)) and zero-mic bounded sliding discard.
        static_assert(audio::capture_buffer_count == 10);
        static_assert(audio::capture_buffer_samples == 256);
        static_assert(1024 % audio::capture_buffer_samples == 0, "16 ms buffers divide 64 ms MacBook bursts evenly");
        static_assert(audio::window_cap_samples == 60 * audio::sample_rate);

        SampleWindow win;
        win.reset(SampleWindow::Mode::sliding_window, audio::window_cap_samples);
        check(win.capacity() >= audio::window_cap_samples, "sliding recorder reserves window_cap_samples");

        // Saturates at window_cap_samples if reader stalls.
        const size_t first_accept = win.accept(audio::window_cap_samples + 1000);
        check(first_accept == audio::window_cap_samples, "capped sliding window stops at window_cap_samples");
        for (size_t i = 0; i < first_accept; ++i)
            win.push(0.f);
        check(win.accept(100) == 0 && win.held() == audio::window_cap_samples, "stalled reader cannot grow past cap");

        // Sliding discard_before (as in zero-mic Live::session) keeps held samples bounded <= discard_step + 1 s
        // while preserving monotonic absolute end().
        win.reset(SampleWindow::Mode::sliding_window, audio::window_cap_samples);
        constexpr size_t total = 20 * audio::sample_rate;
        size_t max_held = 0;
        for (size_t fed = 0; fed < total; fed += audio::live_tick_samples) {
            const size_t keep = win.accept(audio::live_tick_samples);
            check(keep == audio::live_tick_samples, "sliding discard keeps room for incoming ticks");
            for (size_t i = 0; i < keep; ++i)
                win.push(0.f);
            const size_t abs_end = win.end();
            win.discard_before(abs_end > audio::sample_rate ? abs_end - audio::sample_rate : 0);
            max_held = std::max(max_held, win.held());
        }
        check(win.end() == total, "sliding discard preserves monotonic total sample count");
        check(max_held <= SampleWindow::discard_step + audio::sample_rate,
              "sliding discard bounds held samples to <= discard_step + 1 s");
        check(win.base() >= SampleWindow::discard_step, "sliding discard compacted base_");
    }
    if (!device) {
        if (failures)
            return EXIT_FAILURE;
        std::puts("recorder-test: all passed (no device; run with --device to record)");
        return EXIT_SUCCESS;
    }

    Recorder r;
    try {
        r.start(SampleWindow::Mode::sliding_window);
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
