#include "core/sample_window.hpp"
#include "core/spsc_queue.hpp"
#include "platform/wake_signal.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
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

    {
        // 5. P2.2 wraparound safety across SIZE_MAX -> 0 for SpscRing and SpscSampleRing.
        constexpr size_t kNearMax = std::numeric_limits<size_t>::max() - 1;
        SpscRing<int, 3> q(kNearMax);
        check(q.empty() && q.size() == 0, "wrapped-init SpscRing starts empty");
        check(q.try_push(101) && q.size() == 1, "push at SIZE_MAX - 1 yields size 1");
        check(q.try_push(102) && q.size() == 2, "push across wrap to 0 yields size 2");
        check(q.try_push(103) && q.size() == 3, "push at 0 yields size 3");
        check(!q.try_push(104), "full wrapped SpscRing rejects 4th item");
        int out = 0;
        check(q.try_pop(out) && out == 101 && q.size() == 2, "pop across wrap 1");
        check(q.try_pop(out) && out == 102 && q.size() == 1, "pop across wrap 2");
        check(q.try_pop(out) && out == 103 && q.size() == 0 && q.empty(), "pop across wrap 3");

        constexpr size_t kSampleNearMax = std::numeric_limits<size_t>::max() - 2;
        SpscSampleRing sr(kSampleNearMax);
        const float seq[5] = {0.1f, 0.2f, 0.3f, 0.4f, 0.5f};
        check(sr.push(seq, 5) == 5, "push 5 samples across SIZE_MAX -> 0 wrap");
        check(sr.available() == 5, "available() returns modular distance 5 across wrap");
        check(sr.write_cursor() == 2, "write_cursor() wrapped to 2");

        // Target behind read_ (stale across wrap) must discard 0.
        check(sr.discard_up_to(std::numeric_limits<size_t>::max() - 10) == 0 && sr.available() == 5,
              "discard_up_to ignores stale cursor before wrapped read_");
        // Target 0 discards samples at SIZE_MAX-2, SIZE_MAX-1, SIZE_MAX -> 3 samples.
        check(sr.discard_up_to(0) == 3 && sr.available() == 2 && sr.read_cursor() == 0,
              "discard_up_to across wrap discards exact modular prefix to 0");
        // Idempotent re-discard of pre-wrap cursor drops 0.
        check(sr.discard_up_to(std::numeric_limits<size_t>::max()) == 0 && sr.available() == 2,
              "discard_up_to is idempotent for wrapped cursor behind read_");
        // drain_up_to(1) drains only sample at index 0 (0.4f), leaving index 1 (0.5f).
        SampleWindow win;
        win.reset(SampleWindow::Mode::unbounded, 0);
        check(sr.drain_up_to(win, 1) == 1 && win.held() == 1 && std::fabs(win.snapshot(0)[0] - 0.4f) < 1e-6f &&
                  sr.available() == 1,
              "drain_up_to stops cleanly at wrapped high-water cursor");
        // Target ahead of write_ clamps cleanly to write_ without underflow.
        check(sr.discard_up_to(10) == 1 && sr.available() == 0,
              "discard_up_to ahead of wrapped write_ clamps to available");
    }

    {
        // 6. P2.2 exhaustive 8-bit reduced-width modular arithmetic model across all 256 origins & occupancies 0..4.
        constexpr uint8_t kCap = 4;
        constexpr uint8_t kModMask = 7; // 8-slot backing array
        auto mod_dist = [](uint8_t r, uint8_t w) -> uint8_t { return static_cast<uint8_t>(w - r); };
        auto bounded_cut = [&](uint8_t r, uint8_t w, uint8_t target) -> uint8_t {
            const uint8_t avail = mod_dist(r, w);
            const uint8_t dist_r = static_cast<uint8_t>(target - r);
            if (dist_r <= avail)
                return dist_r;
            if (static_cast<uint8_t>(target - w) < 128u)
                return avail;
            return 0;
        };

        bool model_ok = true;
        for (int origin = 0; origin < 256 && model_ok; ++origin) {
            uint8_t r = static_cast<uint8_t>(origin);
            uint8_t w = static_cast<uint8_t>(origin);
            std::array<uint16_t, 8> ring{};
            std::deque<uint16_t> ref;
            uint16_t seq_val = 1;
            // Push to cap 4, pop partially, refill across wrap, test cuts at every offset [-3..+6].
            for (int step = 0; step < 16 && model_ok; ++step) {
                while (mod_dist(r, w) < kCap) {
                    ring[w & kModMask] = seq_val;
                    ref.push_back(seq_val);
                    ++seq_val;
                    ++w;
                    if (mod_dist(r, w) != ref.size())
                        model_ok = false;
                }
                for (int offset = -3; offset <= 6 && model_ok; ++offset) {
                    uint8_t tr = r, tw = w;
                    std::deque<uint16_t> tref = ref;
                    const uint8_t target = static_cast<uint8_t>(tr + offset);
                    const uint8_t drop = bounded_cut(tr, tw, target);
                    const uint8_t expected_drop = offset <= 0 ? 0 : (offset >= int(tref.size()) ? uint8_t(tref.size()) : uint8_t(offset));
                    if (drop != expected_drop)
                        model_ok = false;
                    tr = static_cast<uint8_t>(tr + drop);
                    for (uint8_t k = 0; k < drop; ++k)
                        tref.pop_front();
                    if (mod_dist(tr, tw) != tref.size())
                        model_ok = false;
                    for (size_t i = 0; i < tref.size(); ++i) {
                        if (ring[static_cast<uint8_t>(tr + i) & kModMask] != tref[i])
                            model_ok = false;
                    }
                }
                for (int p = 0; p < 2; ++p) {
                    if (ring[r & kModMask] != ref.front())
                        model_ok = false;
                    ref.pop_front();
                    ++r;
                }
            }
        }
        check(model_ok, "8-bit reduced-width SPSC wraparound model matches reference deque for all 256 origins");
    }

    {
        // 7. SpscSampleRing::drain_raw across wraparound with partial reads.
        constexpr size_t kNearWrap = std::numeric_limits<size_t>::max() - 1;
        SpscSampleRing sr(kNearWrap);
        const float in[4] = {-0.75f, -0.25f, 0.25f, 0.75f};
        check(sr.push_sanitized(in, 4) == 4, "drain_raw setup push across wrap");
        float out[3]{};
        check(sr.drain_raw(out, 2) == 2 && out[0] == -0.75f && out[1] == -0.25f && sr.available() == 2,
              "drain_raw reads first 2 samples across SIZE_MAX boundary");
        check(sr.drain_raw(out, 3) == 2 && out[0] == 0.25f && out[1] == 0.75f && sr.available() == 0,
              "drain_raw clamps to remaining available samples");
        check(sr.drain_raw(out, 3) == 0, "drain_raw on empty ring returns 0");
    }

    if (failures)
        return EXIT_FAILURE;
    std::puts("spsc-queue-test: all passed");
    return EXIT_SUCCESS;
}
