#pragma once
#include "platform/wake_signal.hpp"

#include <ApplicationServices/ApplicationServices.h>
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <thread>

namespace dictate {
// Types UTF-8 text at the keyboard focus as synthetic key events carrying Unicode strings; never uses the pasteboard.
// Needs Accessibility permission, without which macOS drops the events.
void type_text(std::string_view utf8);
bool accessibility_trusted();
// As accessibility_trusted(), and when untrusted asks macOS to show its "allow in System Settings" dialog.
bool prompt_accessibility();
std::string executable_path();

enum class Hotkey : uint8_t { toggle, cancel };

// Global hotkey listener on its own CFRunLoop thread plus a zero-permission Carbon RegisterEventHotKey fallback
// on the Cocoa main loop while Accessibility is not yet granted, so F18 / Ctrl+Cmd+D still start and stop
// recording immediately. Once Accessibility is granted, the Carbon fallback unregisters and CGEventTap takes over
// (adding Escape-to-cancel without hijacking Escape globally). The fallback needs the main thread to run the
// NSApplication event loop. on_key runs on the tap thread or, for the fallback, on the main thread; it must return
// quickly and must not destroy this object.
class Hotkeys {
    struct FallbackState;
    struct AccessObserver;
    std::shared_ptr<std::function<bool(Hotkey)>> on_key_;
    CFMachPortRef tap_ = nullptr; // owned exclusively by the tap thread
    std::shared_ptr<FallbackState> fallback_;
    std::shared_ptr<WakeSignal> wake_ = std::make_shared<WakeSignal>();
    std::shared_ptr<std::atomic<bool>> ax_notified_ = std::make_shared<std::atomic<bool>>(false);
    std::atomic<bool> stop_{false};
    std::atomic<bool> attached_{false};
    std::atomic<CFRunLoopRef> loop_{nullptr};
    int64_t swallow_up_ = -1; // keycode whose next keyUp belongs to a swallowed keyDown (tap thread only)
    std::thread thread_;      // last: run() uses every member above

    static CGEventRef on_event(CGEventTapProxy, CGEventType type, CGEventRef event, void *self);
    CGEventRef handle(CGEventType type, CGEventRef event);
    void arm_fallback();
    void disarm_fallback();
    void run();

  public:
    explicit Hotkeys(std::function<bool(Hotkey)> on_key);
    Hotkeys(const Hotkeys &) = delete;
    Hotkeys &operator=(const Hotkeys &) = delete;
    ~Hotkeys();
    bool attached() const { return attached_.load(std::memory_order_relaxed); }
};
} // namespace dictate
