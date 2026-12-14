#pragma once

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <fcntl.h>
#include <sys/event.h>
#include <system_error>
#include <unistd.h>
#include <utility>

namespace dictate {
// RAII wake primitive backed by a macOS kqueue EVFILT_USER (EV_ADD | EV_CLEAR).
// Multiple signal() calls coalesce in-kernel cleanly, pre-wait signals are never lost, and wait_until() handles
// EINTR without requiring any userspace mutex or condition_variable.
class WakeSignal {
    static constexpr uintptr_t kIdent = 1;
    int kq_ = -1;
    // Explicit C++17 release-sequence -> acquire edge across EVFILT_USER wakeups so callers publishing non-atomic
    // state before signal() formally synchronize-with waiters returning from wait()/wait_until() (and under TSan).
    std::atomic<uint64_t> epoch_{0};

  public:
    WakeSignal() : kq_(kqueue()) {
        if (kq_ < 0)
            throw std::system_error(errno, std::generic_category(), "kqueue");
        (void)fcntl(kq_, F_SETFD, FD_CLOEXEC);
        struct kevent ev {};
        EV_SET(&ev, kIdent, EVFILT_USER, EV_ADD | EV_CLEAR, 0, 0, nullptr);
        if (kevent(kq_, &ev, 1, nullptr, 0, nullptr) != 0) {
            const int err = errno;
            ::close(kq_);
            kq_ = -1;
            throw std::system_error(err, std::generic_category(), "kevent(EV_ADD EVFILT_USER)");
        }
    }

    WakeSignal(const WakeSignal &) = delete;
    WakeSignal &operator=(const WakeSignal &) = delete;

    WakeSignal(WakeSignal &&other) noexcept
        : kq_(std::exchange(other.kq_, -1)), epoch_(other.epoch_.load(std::memory_order_relaxed)) {}

    WakeSignal &operator=(WakeSignal &&other) noexcept {
        if (this != &other) {
            if (kq_ >= 0)
                ::close(kq_);
            kq_ = std::exchange(other.kq_, -1);
            epoch_.store(other.epoch_.load(std::memory_order_relaxed), std::memory_order_relaxed);
        }
        return *this;
    }

    ~WakeSignal() {
        if (kq_ >= 0)
            ::close(kq_);
    }

    void signal() noexcept {
        if (kq_ < 0)
            return;
        epoch_.fetch_add(1, std::memory_order_release);
        struct kevent ev {};
        EV_SET(&ev, kIdent, EVFILT_USER, 0, NOTE_TRIGGER, 0, nullptr);
        while (kevent(kq_, &ev, 1, nullptr, 0, nullptr) < 0 && errno == EINTR) {
        }
    }

    bool wait_until(std::chrono::steady_clock::time_point deadline) noexcept {
        if (kq_ < 0)
            return false;
        for (;;) {
            const auto now = std::chrono::steady_clock::now();
            struct timespec ts {};
            if (deadline > now) {
                // Clamp before nanosecond conversion so steady_clock::time_point::max() never overflows int64_t.
                constexpr auto max_slice = std::chrono::hours(24);
                const auto rem = (deadline - now > max_slice) ? max_slice : (deadline - now);
                const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(rem).count();
                ts.tv_sec = static_cast<decltype(ts.tv_sec)>(ns / 1000000000LL);
                ts.tv_nsec = static_cast<decltype(ts.tv_nsec)>(ns % 1000000000LL);
            }
            struct kevent out {};
            const int n = kevent(kq_, nullptr, 0, &out, 1, &ts);
            if (n > 0) {
                (void)epoch_.load(std::memory_order_acquire);
                return true;
            }
            if (n == 0) {
                if (std::chrono::steady_clock::now() < deadline)
                    continue;
                return false;
            }
            if (errno != EINTR)
                return false;
        }
    }

    void wait() noexcept {
        if (kq_ < 0)
            return;
        for (;;) {
            struct kevent out {};
            const int n = kevent(kq_, nullptr, 0, &out, 1, nullptr);
            if (n > 0) {
                (void)epoch_.load(std::memory_order_acquire);
                return;
            }
            if (n < 0 && errno == EINTR)
                continue;
            return;
        }
    }
};
} // namespace dictate
