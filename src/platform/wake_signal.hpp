#pragma once

#include <atomic>
#include "core/types.hpp"

#include <cerrno>
#include <chrono>
#include <cstdint>
#include <fcntl.h>
#include <sys/event.h>
#include <system_error>
#include <unistd.h>
#include <utility>

namespace dictate {
inline void add_kqueue_user_event(int kq, uintptr_t ident, const char *err_ctx = "kevent(EV_ADD EVFILT_USER)") {
    struct kevent ev {};
    EV_SET(&ev, ident, EVFILT_USER, EV_ADD | EV_CLEAR, 0, 0, nullptr);
    if (kevent(kq, &ev, 1, nullptr, 0, nullptr) != 0)
        throw std::system_error(errno, std::generic_category(), err_ctx);
}

inline void trigger_kqueue_user_event(int kq, uintptr_t ident) noexcept {
    if (kq < 0)
        return;
    struct kevent ev {};
    EV_SET(&ev, ident, EVFILT_USER, 0, NOTE_TRIGGER, 0, nullptr);
    while (kevent(kq, &ev, 1, nullptr, 0, nullptr) < 0 && errno == EINTR) {
    }
}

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
        try {
            add_kqueue_user_event(kq_, kIdent);
        } catch (...) {
            ::close(kq_);
            kq_ = -1;
            throw;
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
        trigger_kqueue_user_event(kq_, kIdent);
    }

    bool wait_until(std::chrono::steady_clock::time_point deadline) noexcept {
        if (kq_ < 0)
            return false;
        for (;;) {
            struct timespec ts = clamp_deadline_to_timespec(Clock::now(), deadline);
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
