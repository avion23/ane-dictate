#pragma once
#include "core/sample_window.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <type_traits>
#include <utility>
#include <vector>

namespace dictate {
namespace detail {
constexpr size_t next_pow2_at_least_2(size_t v) {
    size_t p = 2;
    while (p < v) {
        p <<= 1;
    }
    return p;
}
} // namespace detail

// Bounded wait-free single-producer single-consumer ring buffer.
// Capacity is the exact maximum number of queued items; backing storage is rounded up to a power of two so
// index wraparound uses bitwise masking without branches or modulo. Overflow never blocks (try_push returns false).
template <typename T, size_t Capacity>
class SpscRing {
    static_assert(Capacity >= 1, "SpscRing capacity must be >= 1");
    static constexpr size_t kSlots = detail::next_pow2_at_least_2(Capacity + 1);
    static constexpr size_t kMask = kSlots - 1;

    std::array<T, kSlots> buf_{};
    alignas(64) std::atomic<size_t> write_{0};
    alignas(64) std::atomic<size_t> read_{0};

  public:
    static constexpr size_t capacity = Capacity;

    bool try_push(T value) {
        const size_t w = write_.load(std::memory_order_relaxed);
        const size_t r = read_.load(std::memory_order_acquire);
        if (w - r >= Capacity)
            return false;
        buf_[w & kMask] = std::move(value);
        write_.store(w + 1, std::memory_order_release);
        return true;
    }

    bool try_pop(T &out) {
        const size_t r = read_.load(std::memory_order_relaxed);
        const size_t w = write_.load(std::memory_order_acquire);
        if (r == w)
            return false;
        out = std::move(buf_[r & kMask]);
        if constexpr (!std::is_trivially_destructible_v<T> || std::is_pointer_v<T>) {
            buf_[r & kMask] = T{};
        }
        read_.store(r + 1, std::memory_order_release);
        return true;
    }

    bool empty() const { return read_.load(std::memory_order_acquire) == write_.load(std::memory_order_acquire); }

    size_t size() const {
        const size_t w = write_.load(std::memory_order_acquire);
        const size_t r = read_.load(std::memory_order_acquire);
        return w >= r ? w - r : 0;
    }
};

// Fixed-capacity wait-free SPSC sample ring for real-time audio callbacks (65536 floats = 256 KB, ~4.1 s at 16 kHz).
// Producer pushes without locking or allocating; excess samples on overflow are dropped and counted rather than blocking.
// Consumer owns SampleWindow and drains the ring into it.
class SpscSampleRing {
    static constexpr size_t kCap = 65536; // power of two
    static constexpr size_t kMask = kCap - 1;

    std::vector<float> buf_;
    alignas(64) std::atomic<size_t> write_{0};
    alignas(64) std::atomic<size_t> read_{0};
    alignas(64) std::atomic<size_t> dropped_{0};

    template <bool Sanitize>
    size_t push_impl(const float *src, size_t n) {
        if (!src || n == 0)
            return 0;
        const size_t w = write_.load(std::memory_order_relaxed);
        const size_t r = read_.load(std::memory_order_acquire);
        const size_t avail = kCap - (w - r);
        const size_t keep = std::min(n, avail);
        if (keep < n) {
            dropped_.fetch_add(n - keep, std::memory_order_relaxed);
        }
        for (size_t i = 0; i < keep; ++i) {
            float s = src[i];
            if constexpr (Sanitize) {
                s = std::isfinite(s) ? std::clamp(s, -1.f, 1.f) : 0.f;
            }
            buf_[(w + i) & kMask] = s;
        }
        write_.store(w + keep, std::memory_order_release);
        return keep;
    }

  public:
    static constexpr size_t capacity = kCap;

    SpscSampleRing() : buf_(kCap, 0.f) {}

    size_t push(const float *src, size_t n) { return push_impl<false>(src, n); }

    size_t push_sanitized(const float *src, size_t n) { return push_impl<true>(src, n); }

    // Consumer-only: drains queued samples into `dst`, respecting `dst.accept(...)`.
    size_t drain(SampleWindow &dst) {
        const size_t r = read_.load(std::memory_order_relaxed);
        const size_t w = write_.load(std::memory_order_acquire);
        const size_t avail = w - r;
        if (avail == 0)
            return 0;
        const size_t keep = dst.accept(avail);
        for (size_t i = 0; i < keep; ++i) {
            dst.push(buf_[(r + i) & kMask]);
        }
        read_.store(r + keep, std::memory_order_release);
        return keep;
    }

    // Consumer-only: discards all buffered samples without mutating the producer's `write_` index.
    void discard_all() { read_.store(write_.load(std::memory_order_acquire), std::memory_order_release); }

    size_t available() const {
        const size_t w = write_.load(std::memory_order_acquire);
        const size_t r = read_.load(std::memory_order_acquire);
        return w >= r ? w - r : 0;
    }

    size_t dropped() const { return dropped_.load(std::memory_order_relaxed); }
};
} // namespace dictate
