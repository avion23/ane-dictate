#pragma once
#include "core/realtime.hpp"
#include "core/sample_window.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <type_traits>
#include <utility>

namespace dictate {
namespace detail {
constexpr size_t next_pow2_at_least_2(size_t v) noexcept {
    size_t p = 2;
    while (p < v) {
        p <<= 1;
    }
    return p;
}

inline bool is_finite_f32(float x) noexcept DICTATE_NONBLOCKING {
    // IEEE-754 finite check without calling external libm symbols unannotated for function-effects:
    // NaN fails (x - x == 0.f) and +-Inf produces NaN on (x - x).
    return (x == x) && ((x - x) == 0.f);
}

inline float sanitize_unit_f32(float s) noexcept DICTATE_NONBLOCKING {
    if (!is_finite_f32(s))
        return 0.f;
    return s < -1.f ? -1.f : (s > 1.f ? 1.f : s);
}

// Wrap-safe distance from `r` to `target` within the valid queued interval `[r, w]` (modulo 2^64).
// A target strictly ahead of `w` in modular half-space clamps to `avail = uint64_t(w - r)`; a target behind `r` yields 0.
constexpr size_t bounded_cursor_distance(size_t r, size_t w, size_t target) noexcept DICTATE_NONBLOCKING {
    const uint64_t avail = static_cast<uint64_t>(w - r);
    const uint64_t dist_r = static_cast<uint64_t>(target - r);
    if (dist_r <= avail)
        return static_cast<size_t>(dist_r);
    if (static_cast<uint64_t>(target - w) < (uint64_t(1) << 63))
        return static_cast<size_t>(avail);
    return 0;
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
    alignas(128) std::atomic<size_t> write_{0};
    alignas(128) std::atomic<size_t> read_{0};

  public:
    static constexpr size_t capacity = Capacity;

    SpscRing() = default;
    explicit SpscRing(size_t initial_cursor) noexcept : write_(initial_cursor), read_(initial_cursor) {}

    bool try_push(T value) noexcept(std::is_nothrow_move_assignable_v<T>) {
        const size_t w = write_.load(std::memory_order_relaxed);
        const size_t r = read_.load(std::memory_order_acquire);
        if (static_cast<uint64_t>(w - r) >= Capacity)
            return false;
        buf_[w & kMask] = std::move(value);
        write_.store(w + 1, std::memory_order_release);
        return true;
    }

    bool try_pop(T &out) noexcept(std::is_nothrow_move_assignable_v<T> && std::is_nothrow_default_constructible_v<T>) {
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

    bool empty() const noexcept DICTATE_NONBLOCKING {
        return read_.load(std::memory_order_acquire) == write_.load(std::memory_order_acquire);
    }

    size_t size() const noexcept DICTATE_NONBLOCKING {
        const size_t r = read_.load(std::memory_order_acquire);
        const size_t w = write_.load(std::memory_order_acquire);
        const uint64_t n = static_cast<uint64_t>(w - r);
        return n <= Capacity ? static_cast<size_t>(n) : Capacity;
    }
};

// Fixed-capacity wait-free SPSC sample ring for real-time audio callbacks (65536 floats = 256 KB, ~4.1 s at 16 kHz).
// Producer pushes without locking or allocating (statically verified via DICTATE_NONBLOCKING); excess samples on
// overflow are dropped and counted rather than blocking. Consumer owns SampleWindow and drains the ring into it.
class SpscSampleRing {
    static constexpr size_t kCap = 65536; // power of two
    static constexpr size_t kMask = kCap - 1;

    std::unique_ptr<float[]> buf_;
    float *raw_ = nullptr;
    alignas(128) std::atomic<size_t> write_{0};
    alignas(128) std::atomic<size_t> read_{0};
    alignas(128) std::atomic<size_t> dropped_{0};

    template <bool Sanitize>
    size_t push_impl(const float *src, size_t n) noexcept DICTATE_NONBLOCKING {
        if (!src || !raw_ || n == 0)
            return 0;
        const size_t w = write_.load(std::memory_order_relaxed);
        const size_t r = read_.load(std::memory_order_acquire);
        const size_t avail = kCap - static_cast<size_t>(static_cast<uint64_t>(w - r));
        const size_t keep = n < avail ? n : avail;
        if (keep < n) {
            dropped_.fetch_add(n - keep, std::memory_order_relaxed);
        }
        for (size_t i = 0; i < keep; ++i) {
            float s = src[i];
            if constexpr (Sanitize) {
                s = detail::sanitize_unit_f32(s);
            }
            raw_[(w + i) & kMask] = s;
        }
        write_.store(w + keep, std::memory_order_release);
        return keep;
    }

    size_t drain_prefix(SampleWindow &dst, size_t r, size_t limit) {
        if (limit == 0 || !raw_)
            return 0;
        const size_t keep = dst.accept(limit);
        for (size_t i = 0; i < keep; ++i) {
            dst.push(raw_[(r + i) & kMask]);
        }
        read_.store(r + keep, std::memory_order_release);
        return keep;
    }

  public:
    static constexpr size_t capacity = kCap;

    SpscSampleRing() : buf_(std::make_unique<float[]>(kCap)), raw_(buf_.get()) {}
    explicit SpscSampleRing(size_t initial_cursor)
        : buf_(std::make_unique<float[]>(kCap)), raw_(buf_.get()), write_(initial_cursor), read_(initial_cursor) {}

    size_t push(const float *src, size_t n) noexcept DICTATE_NONBLOCKING { return push_impl<false>(src, n); }

    size_t push_sanitized(const float *src, size_t n) noexcept DICTATE_NONBLOCKING { return push_impl<true>(src, n); }

    // Consumer-only: drains up to max_samples queued samples directly into dst[0..take) with zero heap allocations.
    size_t drain_raw(float *dst, size_t max_samples) noexcept DICTATE_NONBLOCKING {
        if (!dst || !raw_ || max_samples == 0)
            return 0;
        const size_t r = read_.load(std::memory_order_relaxed);
        const size_t w = write_.load(std::memory_order_acquire);
        const size_t avail = static_cast<size_t>(static_cast<uint64_t>(w - r));
        const size_t take = avail < max_samples ? avail : max_samples;
        for (size_t i = 0; i < take; ++i)
            dst[i] = raw_[(r + i) & kMask];
        read_.store(r + take, std::memory_order_release);
        return take;
    }

    // Consumer-only: drains queued samples into dst, respecting dst.accept(...).
    size_t drain(SampleWindow &dst) {
        const size_t r = read_.load(std::memory_order_relaxed);
        const size_t w = write_.load(std::memory_order_acquire);
        return drain_prefix(dst, r, static_cast<size_t>(static_cast<uint64_t>(w - r)));
    }

    // Consumer-only: drains queued samples up to `max_write_cursor`, leaving any newer samples in the ring.
    size_t drain_up_to(SampleWindow &dst, size_t max_write_cursor) {
        const size_t r = read_.load(std::memory_order_relaxed);
        const size_t w = write_.load(std::memory_order_acquire);
        return drain_prefix(dst, r, detail::bounded_cursor_distance(r, w, max_write_cursor));
    }

    // Consumer-only: discards all buffered samples without mutating the producer's write_ index.
    void discard_all() noexcept DICTATE_NONBLOCKING {
        read_.store(write_.load(std::memory_order_acquire), std::memory_order_release);
    }

    // Consumer-only: discards up to `max_samples` queued samples in O(1) with zero heap allocations.
    size_t discard_at_most(size_t max_samples) noexcept DICTATE_NONBLOCKING {
        const size_t r = read_.load(std::memory_order_relaxed);
        const size_t w = write_.load(std::memory_order_acquire);
        const size_t avail = static_cast<size_t>(static_cast<uint64_t>(w - r));
        const size_t drop = max_samples < avail ? max_samples : avail;
        read_.store(r + drop, std::memory_order_release);
        return drop;
    }

    // Monotonic producer write cursor (never resets; modular 64-bit).
    size_t write_cursor() const noexcept DICTATE_NONBLOCKING {
        return write_.load(std::memory_order_acquire);
    }

    // Consumer read cursor (modular 64-bit).
    size_t read_cursor() const noexcept DICTATE_NONBLOCKING {
        return read_.load(std::memory_order_acquire);
    }

    // Consumer-only: idempotently discards queued samples written before `target_write_cursor` in O(1) with 0 allocs.
    size_t discard_up_to(size_t target_write_cursor) noexcept DICTATE_NONBLOCKING {
        const size_t r = read_.load(std::memory_order_relaxed);
        const size_t w = write_.load(std::memory_order_acquire);
        const size_t drop = detail::bounded_cursor_distance(r, w, target_write_cursor);
        if (drop > 0)
            read_.store(r + drop, std::memory_order_release);
        return drop;
    }

    size_t available() const noexcept DICTATE_NONBLOCKING {
        const size_t r = read_.load(std::memory_order_acquire);
        const size_t w = write_.load(std::memory_order_acquire);
        const uint64_t n = static_cast<uint64_t>(w - r);
        return n <= kCap ? static_cast<size_t>(n) : kCap;
    }

    size_t dropped() const noexcept DICTATE_NONBLOCKING { return dropped_.load(std::memory_order_relaxed); }
};
} // namespace dictate
