// dictate::SampleWindow in sliding_window (under a reader-stall cap audio::window_cap_samples) and unbounded modes:
// compaction behind the stream offset, saturation at the cap, sanitized ingress, and >5 minute unbounded capture.
#include "core/sample_window.hpp"
#include "core/spsc_queue.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace {
int failures = 0;

void check(bool ok, const char *what) {
    if (ok)
        return;
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++failures;
}

// The sample at absolute index i of the simulated recording, exactly representable and inside [-1, 1].
float sample_at(size_t i) { return float(i % 2001) / 1000.f - 1.f; }

std::vector<float> chunk_at(size_t start, size_t n) {
    std::vector<float> chunk(n);
    for (size_t i = 0; i < n; ++i)
        chunk[i] = sample_at(start + i);
    return chunk;
}
} // namespace

int main() {
    using dictate::SampleWindow;
    using dictate::sample_rate;
    constexpr size_t kCapacity = dictate::audio::window_cap_samples;
    constexpr size_t kCapacitySeconds = kCapacity / sample_rate;

    {
        SampleWindow w;
        w.reset(SampleWindow::Mode::sliding_window, kCapacity);
        check(w.base() == 0 && w.end() == 0 && w.snapshot(0).empty() && w.snapshot(123).empty(), "empty window");
        size_t kept = 7;
        w.append_sanitized(nullptr, 0, kept);
        check(kept == 0 && w.end() == 0, "appending nothing keeps nothing");
        w.discard_before(0);
        w.discard_before(1000);
        check(w.base() == 0, "compacting an empty window leaves the base alone");
    }

    // 20 minutes in 100 ms callbacks with the stream committing 3 s behind the live edge: four times the old 5 minute
    // cap, every window bit-identical to the recording, the buffer never past its bound.
    {
        SampleWindow w;
        w.reset(SampleWindow::Mode::sliding_window, kCapacity);
        const size_t chunk = sample_rate / 10, total = 20 * 60 * sample_rate, lag = 3 * sample_rate;
        size_t recorded = 0, max_held = 0, compactions = 0;
        bool all_kept = true, windows_match = true, base_monotone = true;
        while (recorded < total) {
            const auto in = chunk_at(recorded, chunk);
            size_t kept = 0;
            const float *stored = w.append_sanitized(in.data(), in.size(), kept);
            all_kept = all_kept && kept == chunk && stored[0] == in[0] && stored[kept - 1] == in[kept - 1];
            recorded += kept;

            const size_t offset = recorded > lag ? recorded - lag : 0;
            const size_t base_before = w.base();
            w.discard_before(offset);
            compactions += w.base() != base_before;
            base_monotone = base_monotone && w.base() >= base_before && w.base() <= offset;
            max_held = std::max(max_held, w.end() - w.base());

            const auto window = w.snapshot(offset);
            windows_match = windows_match && window.size() == recorded - offset && w.end() == recorded;
            for (size_t i = 0; i < window.size() && windows_match; i += 997)
                windows_match = window[i] == sample_at(offset + i);
            windows_match = windows_match && (window.empty() || window.back() == sample_at(recorded - 1));
        }
        check(all_kept, "no sample is dropped while the stream keeps up");
        check(recorded == total, "20 minutes are recorded");
        check(windows_match, "every window equals the recording from the stream offset");
        check(base_monotone, "the base only advances and never passes the stream offset");
        check(compactions > 100, "the committed prefix is compacted repeatedly");
        check(max_held <= SampleWindow::discard_step + lag + chunk, "held audio stays within prefix + live window");
        check(max_held < kCapacity, "held audio stays below capacity");
    }

    // A committed prefix strictly below discard_step stays; reaching discard_step releases it.
    {
        SampleWindow w;
        w.reset(SampleWindow::Mode::sliding_window, kCapacity);
        const auto in = chunk_at(0, 10 * sample_rate);
        size_t kept = 0;
        w.append_sanitized(in.data(), in.size(), kept);
        w.discard_before(SampleWindow::discard_step - 1);
        check(w.base() == 0, "prefix below discard_step is kept");
        w.discard_before(SampleWindow::discard_step);
        check(w.base() == SampleWindow::discard_step, "prefix reaching discard_step is dropped");
        check(w.snapshot(0).size() == w.end() - w.base(), "an offset before the base clamps to the base");
        check(w.snapshot(w.end() + 5).empty(), "an offset past the end yields an empty window");
        w.discard_before(w.end() + 10 * sample_rate);
        check(w.base() == w.end() && w.snapshot(w.end()).empty(), "an offset past the end drops no more than is held");
    }

    // Unbounded (socket START/STOP): records > 5 minutes (> 4,800,000 samples) without truncation, ignores
    // discard_before(), and returns every sample intact from take_from(0).
    {
        SampleWindow w;
        w.reset(SampleWindow::Mode::unbounded);
        constexpr size_t over_five_min = 5 * 60 * sample_rate + sample_rate; // 4,816,000 samples
        constexpr size_t step = sample_rate;
        size_t kept_total = 0;
        for (size_t offset = 0; offset < over_five_min; offset += step) {
            const auto in = chunk_at(offset, step);
            size_t kept = 0;
            w.append_sanitized(in.data(), in.size(), kept);
            kept_total += kept;
        }
        w.discard_before(over_five_min);
        check(kept_total == over_five_min && w.held() == over_five_min && w.base() == 0,
              "unbounded window keeps >5 minutes without truncation and ignores discard_before");
        const auto all = w.take_from(0);
        check(all.size() == over_five_min && all.front() == sample_at(0) && all.back() == sample_at(over_five_min - 1) &&
                  w.held() == 0,
              "unbounded take_from(0) returns all >5 minutes of audio intact");
    }

    // Saturation: with no commits the buffer fills to capacity, drops the newest samples, and recovers after a commit.
    {
        SampleWindow w;
        w.reset(SampleWindow::Mode::sliding_window, kCapacity);
        const auto in = chunk_at(0, sample_rate);
        size_t kept = 0, recorded = 0;
        for (size_t s = 0; s < kCapacitySeconds + 30; ++s) { // one second at a time, 30 s past the cap
            w.append_sanitized(in.data(), in.size(), kept);
            recorded += kept;
        }
        check(recorded == kCapacity && w.end() == kCapacity, "saturates at capacity");
        w.append_sanitized(in.data(), in.size(), kept);
        check(kept == 0, "a full window keeps nothing");
        w.discard_before(w.end() - sample_rate);
        w.append_sanitized(in.data(), in.size(), kept);
        check(kept == in.size() && w.end() == kCapacity + sample_rate, "recording resumes after a commit");
    }

    // Non-finite capture samples are sanitized on the way in.
    {
        SampleWindow w;
        w.reset(SampleWindow::Mode::sliding_window, kCapacity);
        const float bad[4] = {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(),
                              -std::numeric_limits<float>::infinity(), 0.25f};
        size_t kept = 0;
        const float *stored = w.append_sanitized(bad, 4, kept);
        check(kept == 4 && stored[0] == 0.f && stored[1] == 1.f && stored[2] == -1.f && stored[3] == 0.25f,
              "NaN becomes 0 and Inf clamps to +-1");
    }

    // P2.3: Sliding windows with max_unread smaller than, equal to, and slightly above discard_step make progress.
    {
        // Cap = 2: push 3 samples, drain 2, discard_before(2), drain remaining 1.
        SampleWindow win;
        win.reset(SampleWindow::Mode::sliding_window, 2);
        dictate::SpscSampleRing ring;
        const float three[3] = {0.1f, 0.2f, 0.3f};
        check(ring.push(three, 3) == 3, "cap=2 ring accepts 3 samples");
        check(ring.drain(win) == 2 && win.held() == 2, "cap=2 drains first 2 samples");
        win.discard_before(2);
        check(win.base() == 2 && win.held() == 0, "cap=2 discard_before(2) compacts immediately");
        check(ring.drain(win) == 1 && win.end() == 3 && win.snapshot(2).size() == 1 &&
                  win.snapshot(2)[0] == 0.3f,
              "cap=2 drains 3rd sample after discard_before");

        // Cap = 2 with partial release (discard_before(1)) triggers compaction on accept().
        win.reset(SampleWindow::Mode::sliding_window, 2);
        check(ring.push(three, 2) == 2 && ring.drain(win) == 2, "cap=2 fills to 2");
        win.discard_before(1);
        check(ring.push(three + 2, 1) == 1 && ring.drain(win) == 1 && win.end() == 3 &&
                  win.snapshot(1).size() == 2 && win.snapshot(1)[0] == 0.2f && win.snapshot(1)[1] == 0.3f,
              "cap=2 partial discard compacts when accept() needs room");

        // Capacities immediately below, equal to, and immediately above discard_step.
        for (const size_t cap : {SampleWindow::discard_step - 1, SampleWindow::discard_step,
                                 SampleWindow::discard_step + 1}) {
            SampleWindow bw;
            bw.reset(SampleWindow::Mode::sliding_window, cap);
            size_t kept_first = 0;
            const auto fill = chunk_at(0, cap);
            bw.append_sanitized(fill.data(), fill.size(), kept_first);
            check(kept_first == cap && bw.held() == cap, "bounded window fills to exact cap");
            // Release a small prefix (< discard_step), then push 16 more samples -> must make room via compaction.
            bw.discard_before(16);
            size_t kept_more = 0;
            const auto more = chunk_at(cap, 16);
            bw.append_sanitized(more.data(), more.size(), kept_more);
            check(kept_more == 16 && bw.end() == cap + 16 && bw.base() >= 16 &&
                      bw.snapshot(cap).size() == 16 && bw.snapshot(cap).back() == sample_at(cap + 15),
                  "bounded window around discard_step compacts released prefix on demand without stalling");
        }
    }

    // Idle scratch reclaim: shrink_to_fit() releases reserved buffer completely when empty and preserves held audio.
    {
        SampleWindow w;
        w.reset(SampleWindow::Mode::sliding_window, kCapacity);
        check(w.held() == 0 && w.capacity() >= kCapacity, "sliding_window reset pre-reserves window_cap_samples");
        w.shrink_to_fit();
        check(w.held() == 0 && w.capacity() == 0, "empty SampleWindow::shrink_to_fit drops capacity to 0");

        // Subsequent ingress after shrink_to_fit() grows cleanly and preserves every sample.
        const auto speech = chunk_at(0, 2 * sample_rate);
        size_t kept = 0;
        w.append_sanitized(speech.data(), speech.size(), kept);
        check(kept == speech.size() && w.held() == speech.size() && w.end() == speech.size(),
              "SampleWindow accepts samples cleanly after shrink_to_fit");
        // Discard a small prefix (< discard_step), then shrink_to_fit() compacts it and keeps remaining samples intact.
        w.discard_before(sample_rate);
        w.shrink_to_fit();
        check(w.base() == sample_rate && w.held() == sample_rate && w.end() == 2 * sample_rate,
              "non-empty shrink_to_fit compacts pending released prefix");
        const auto tail = w.snapshot(sample_rate);
        check(tail.size() == sample_rate && tail.front() == sample_at(sample_rate) &&
                  tail.back() == sample_at(2 * sample_rate - 1),
              "non-empty shrink_to_fit preserves held samples and absolute indices");

        // Discarding everything then shrinking drops capacity back to 0.
        w.discard_before(2 * sample_rate);
        w.shrink_to_fit();
        check(w.held() == 0 && w.capacity() == 0 && w.base() == 2 * sample_rate && w.end() == 2 * sample_rate,
              "fully discarded shrink_to_fit drops capacity to 0 while preserving cursors");
    }

    // Flow 1: Non-owning AudioView (view_from) and capped released_to_ discard check.
    {
        SampleWindow w;
        w.reset(SampleWindow::Mode::sliding_window, kCapacity);
        const auto v_empty = w.view_from(0);
        check(v_empty.data == nullptr && v_empty.size == 0 && v_empty.start == 0 && v_empty.end == 0,
              "view_from on empty window yields null data and zero size");

        const auto speech = chunk_at(0, 10 * sample_rate);
        size_t kept = 0;
        w.append_sanitized(speech.data(), speech.size(), kept);
        const auto v_mid = w.view_from(3 * sample_rate);
        check(v_mid.data != nullptr && v_mid.size == 7 * sample_rate && v_mid.start == 3 * sample_rate &&
                  v_mid.end == 10 * sample_rate && v_mid.data[0] == sample_at(3 * sample_rate) &&
                  v_mid.data[v_mid.size - 1] == sample_at(10 * sample_rate - 1),
              "view_from returns exact non-owning contiguous slice matching recording");

        const auto v_past = w.view_from(w.end() + 100);
        check(v_past.data == nullptr && v_past.size == 0 && v_past.start == w.end() + 100 && v_past.end == w.end(),
              "view_from past end returns empty view with clamped metadata");

        // Partial discard below discard_step keeps base unchanged; past-end discard clears cleanly in O(1).
        w.discard_before(sample_rate);
        check(w.base() == 0 && w.held() == 10 * sample_rate, "partial discard below step keeps base at 0");
        w.discard_before(SampleWindow::discard_step);
        check(w.base() == SampleWindow::discard_step && w.held() == 2 * sample_rate,
              "discard at step advances base to discard_step");
        const auto v_clamped = w.view_from(0);
        check(v_clamped.start == SampleWindow::discard_step && v_clamped.size == 2 * sample_rate &&
                  v_clamped.data[0] == sample_at(SampleWindow::discard_step),
              "view_from before base clamps start to base");
    }

    if (failures == 0)
        std::puts("sample_window_test: all checks passed");
    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
