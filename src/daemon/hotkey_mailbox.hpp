#pragma once
#include "platform/wake_signal.hpp"

#include <atomic>
#include <cstdint>
#include <memory>
#include <utility>

namespace dictate {

// Ordered strictly by preemption priority: none < toggle < cancel < system_sleep < quit.
enum class HotkeyRequest : uint8_t { none, toggle, cancel, system_sleep, quit };

// Lock-free priority mailbox shared via shared_ptr between hotkey/sleep callbacks and EngineActor.
// Concurrent requests coalesce monotonically toward the highest-priority pending request without blocking.
struct HotkeyMailbox {
    alignas(128) std::atomic<uint8_t> pending{0};
    alignas(128) std::shared_ptr<WakeSignal> wake;

    explicit HotkeyMailbox(std::shared_ptr<WakeSignal> w = nullptr) : wake(std::move(w)) {}

    void post(HotkeyRequest request) noexcept {
        const uint8_t desired = static_cast<uint8_t>(request);
        uint8_t cur = pending.load(std::memory_order_relaxed);
        while (desired > cur && !pending.compare_exchange_weak(cur, desired, std::memory_order_seq_cst)) {
        }
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (wake)
            wake->signal();
    }

    bool requested() const noexcept {
        return pending.load(std::memory_order_seq_cst) != static_cast<uint8_t>(HotkeyRequest::none);
    }

    bool cancelled() const noexcept {
        return pending.load(std::memory_order_seq_cst) >= static_cast<uint8_t>(HotkeyRequest::cancel);
    }

    bool quitting() const noexcept {
        return pending.load(std::memory_order_acquire) == static_cast<uint8_t>(HotkeyRequest::quit);
    }

    HotkeyRequest take_pending() noexcept {
        uint8_t cur = pending.load(std::memory_order_seq_cst);
        while (cur != static_cast<uint8_t>(HotkeyRequest::none)) {
            if (cur == static_cast<uint8_t>(HotkeyRequest::quit))
                return HotkeyRequest::quit;
            if (pending.compare_exchange_weak(cur, static_cast<uint8_t>(HotkeyRequest::none),
                                              std::memory_order_seq_cst)) {
                return static_cast<HotkeyRequest>(cur);
            }
        }
        return HotkeyRequest::none;
    }
};

} // namespace dictate
