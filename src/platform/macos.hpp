#pragma once
#include <ApplicationServices/ApplicationServices.h>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>

namespace dictate {
// Types UTF-8 text at the keyboard focus as synthetic key events carrying Unicode strings; never uses the pasteboard.
// Needs Accessibility permission, without which macOS drops the events.
void type_text(std::string_view utf8);
bool accessibility_trusted();
std::string executable_path();

enum class Hotkey : uint8_t { toggle, cancel };

// A global key tap on its own CFRunLoop thread: F18 or Ctrl+Cmd+D call on_key(toggle) and are swallowed; Escape calls
// on_key(cancel) and is swallowed if that returns true. Without Accessibility permission it logs how to grant it,
// polls quietly until granted, and attaches automatically with no daemon restart. on_key runs on the tap thread and
// must return quickly.
class Hotkeys {
    std::function<bool(Hotkey)> on_key_;
    CFMachPortRef tap_ = nullptr; // owned exclusively by the tap thread
    std::mutex stop_mutex_;
    std::condition_variable stop_cv_;
    std::atomic<bool> stop_{false};
    std::atomic<bool> attached_{false};
    std::atomic<CFRunLoopRef> loop_{nullptr};
    int64_t swallow_up_ = -1; // keycode whose next keyUp belongs to a swallowed keyDown (tap thread only)
    std::thread thread_;      // last: run() uses every member above

    static CGEventRef on_event(CGEventTapProxy, CGEventType type, CGEventRef event, void *self);
    CGEventRef handle(CGEventType type, CGEventRef event);
    void run();

  public:
    explicit Hotkeys(std::function<bool(Hotkey)> on_key);
    Hotkeys(const Hotkeys &) = delete;
    Hotkeys &operator=(const Hotkeys &) = delete;
    ~Hotkeys();
    bool attached() const { return attached_.load(std::memory_order_relaxed); }
};
} // namespace dictate
