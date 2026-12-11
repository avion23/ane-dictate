#include "core/sample_window.hpp"
#include "core/spsc_queue.hpp"
#include "platform/wake_signal.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <thread>
#include <vector>

using namespace dictate;

namespace {
int failures = 0;

void check(bool cond, const char *what) {
    if (cond)
        return;
    std::fprintf(stderr, "FAIL %s\n", what);
    ++failures;
}
} // namespace

int main() {
    // 0. Apple Silicon 128 B cache-line isolation between producer and consumer indices.
    static_assert(alignof(SpscRing<int, 3>) >= 128, "SpscRing must align indices to 128 B cache lines");
    static_assert(sizeof(SpscRing<int, 3>) >= 256, "SpscRing write_ and read_ must not share a 128 B cache line");
    static_assert(alignof(SpscSampleRing) >= 128, "SpscSampleRing must align indices to 128 B cache lines");
    static_assert(sizeof(SpscSampleRing) >= 384, "SpscSampleRing write_/read_/dropped_ must occupy separate 128 B lines");

    {
        // 1. SpscRing<int, 3>: capacity 3, non-blocking 4th push fails, FIFO wraparound across 10k items.
        SpscRing<int, 3> q;
        check(q.empty(), "ring starts empty");
        check(q.try_push(10), "push 1");
        check(q.try_push(20), "push 2");
        check(q.try_push(30), "push 3");
        check(!q.try_push(40), "4th push fails immediately without blocking");
        check(q.size() == 3, "size is 3");

        int v = 0;
        check(q.try_pop(v) && v == 10, "pop 1 == 10");
        check(q.try_push(40), "push after pop succeeds");
        check(q.try_pop(v) && v == 20, "pop 2 == 20");
        check(q.try_pop(v) && v == 30, "pop 3 == 30");
        check(q.try_pop(v) && v == 40, "pop 4 == 40");
        check(!q.try_pop(v), "pop on empty fails");

        for (int round = 0; round < 10000; ++round) {
            check(q.try_push(round), "wraparound push");
            check(q.try_pop(v) && v == round, "wraparound pop");
        }
        check(q.empty(), "ring empty after wraparound test");
    }

    {
        // 2. Two-thread concurrent SPSC transfer (100k items through size-3 ring, non-blocking poll).
        SpscRing<int, 3> q;
        constexpr int count = 100000;
        std::thread producer([&] {
            for (int i = 0; i < count;) {
                if (q.try_push(i))
                    ++i;
            }
        });
        int expected = 0;
        while (expected < count) {
            int out = -1;
            if (q.try_pop(out)) {
                check(out == expected, "concurrent SPSC FIFO order");
                ++expected;
            }
        }
        producer.join();
        check(q.empty(), "concurrent SPSC ends empty");
    }

    {
        // 3. SpscSampleRing bulk push, sanitization, overflow accounting, and consumer discard_all.
        SpscSampleRing ring;
        SampleWindow win;
        win.reset(SampleWindow::Mode::unbounded, 0);
        const float dirty[] = {std::numeric_limits<float>::quiet_NaN(), -2.5f, 0.25f,
                               std::numeric_limits<float>::infinity(), 3.0f};
        check(ring.push_sanitized(dirty, 5) == 5, "push_sanitized accepts 5 samples");
        check(ring.drain(win) == 5, "drain moves 5 samples");
        const auto got = win.snapshot(0);
        check(got.size() == 5 && got[0] == 0.f && got[1] == -1.f && got[2] == 0.25f && got[3] == 0.f && got[4] == 1.f,
              "sanitized NaN/Inf/clamp values match");

        std::vector<float> big(SpscSampleRing::capacity + 50, 0.5f);
        const size_t accepted = ring.push(big.data(), big.size());
        check(accepted == SpscSampleRing::capacity, "full ring caps push at capacity without blocking");
        check(ring.dropped() == 50, "dropped counter records overflowed samples");
        ring.discard_all();
        check(ring.available() == 0, "consumer discard_all empties ring");
        check(ring.push(dirty, 2) == 2, "ring reusable after discard_all");
        ring.discard_all();
    }

    {
        // 4. WakeSignal pre-triggered signal is not lost, and wait_until times out accurately.
        WakeSignal sig;
        sig.signal();
        sig.signal();
        check(sig.wait_until(Clock::now() + std::chrono::milliseconds(500)), "pre-wait signal wakes immediately");
        const auto t0 = Clock::now();
        check(!sig.wait_until(t0 + std::chrono::milliseconds(60)), "untriggered wait_until times out");
        const double elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        check(elapsed_ms >= 45.0 && elapsed_ms < 500.0, "wait_until timeout duration reasonable");
    }

    if (failures)
        return EXIT_FAILURE;
    std::puts("spsc-queue-test: all passed");
    return EXIT_SUCCESS;
}
