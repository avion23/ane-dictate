#pragma once
#include "platform/wake_signal.hpp"

#include <ApplicationServices/ApplicationServices.h>
#include <atomic>
#include <sys/types.h>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <thread>

namespace dictate {
enum class TextInjectionMode : uint8_t { none, ax_selected_text, cgevent };

// Abstracted Accessibility text-control surface used by try_ax_edit_surface() so both live AXUIElement IPC and
// deterministic unit tests exercise the exact same guard, rollback, and silent-no-op verification logic.
struct AxTextSurface {
    bool secure_input = false;
    std::string executable_name; // lowercase basename of target process (e.g. "terminal", "textedit")
    std::string role;            // e.g. "AXTextArea", "AXTextField", "AXComboBox"
    std::string subrole;         // e.g. "AXSecureTextField", "AXSearchField"
    bool selected_text_settable = false;
    bool selected_range_settable = false;
    std::function<std::optional<CFRange>()> get_selected_range;
    std::function<bool(CFRange)> set_selected_range;
    // Reads UTF-16 text for range (preferring kAXStringForRangeParameterizedAttribute, falling back to kAXValue).
    std::function<std::optional<std::u16string>(CFRange)> read_utf16_range;
    std::function<bool(std::u16string_view)> set_selected_text;
};

// Attempts an atomic erase (erase_clusters composed characters before a collapsed caret) + utf8 insertion against
// surface, verifying post-write caret movement and rolling back selection on partial failure. Returns true iff the
// edit was verifiably applied via AX without needing CGEvent fallback.
bool try_ax_edit_surface(const AxTextSurface &surface, size_t erase_clusters, std::string_view utf8);

// Applies an atomic edit (erasing erase_clusters composed characters before the caret and inserting utf8) at the
// focused UI element via macOS Accessibility (AXUIElement with 50 ms IPC timeout and post-write caret verification),
// falling back automatically to erase_chars() + type_text() synthetic CGEvent keystrokes for terminal PTYs,
// Secure Event Input, single-line newline actions, or controls that reject or silently ignore AX writes.
TextInjectionMode edit_text(size_t erase_clusters, std::string_view utf8,
                            WakeSignal *modifier_release_wake = nullptr);

// Types UTF-8 text at the keyboard focus as synthetic key events carrying Unicode strings; never uses the pasteboard.
// Needs Accessibility permission, without which macOS drops the events.
void type_text(std::string_view utf8, WakeSignal *modifier_release_wake = nullptr);
// Posts `count` synthetic Backspace (kVK_Delete) keystrokes at the keyboard focus with zero modifiers.
void erase_chars(size_t count, WakeSignal *modifier_release_wake = nullptr);
// Counts extended grapheme clusters (composed character sequences) matching what type_text() types and a single macOS
// Backspace (kVK_Delete) deletes (ZWJ emoji, Regional Indicator flags, skin-tone modifiers, NFD combining marks, CRLF).
size_t count_composed_characters(std::string_view utf8);
bool accessibility_trusted();
// As accessibility_trusted(), and when untrusted asks macOS to show its "allow in System Settings" dialog.
bool prompt_accessibility();
std::string executable_path();
// Resolves the executable path of a running local process via XNU proc_pidpath (empty if unavailable).
std::string process_executable_path(pid_t pid);

struct BinaryCodeSignInfo {
    bool valid = false;
    bool adhoc = false;
    std::string identifier; // e.g. "io.github.avion23.ane-dictate" or "ane-dictate"
    std::string authority;  // e.g. "Apple Development: ..." or "ane-dictate Local Signer" (empty if ad-hoc)
    std::string cdhash;     // 16-hex-char lowercase prefix of kSecCodeInfoUnique (8 bytes)
};

// Inspects the Mach-O static code signature at binary_path in-process via Security.framework (zero subprocesses).
BinaryCodeSignInfo inspect_code_signature(std::string_view binary_path);

// Formats the codesign diagnostic line for ane-dictate doctor, noting CLI-vs-daemon signature divergence when present.
std::string format_codesign_status(const BinaryCodeSignInfo &target_cs,
                                   const std::optional<BinaryCodeSignInfo> &cli_mismatch_cs = std::nullopt);

struct DoctorAccessibilityContext {
    bool process_trusted = false;
    std::optional<std::string> daemon_status;
    std::string cli_binary_path;
    std::string daemon_binary_path; // empty when daemon is offline or peer PID path is unavailable
    bool daemon_binary_on_disk = true;
    BinaryCodeSignInfo target_codesign{};
};

std::string format_doctor_accessibility_status(const DoctorAccessibilityContext &ctx);

// Formats the Accessibility status line for `ane-dictate doctor`, reconciling the running daemon's STATUS reply
// (when available) with the calling CLI process's trust state so terminal TCC never masks daemon trust state.
std::string format_accessibility_status(bool process_trusted, const std::optional<std::string> &daemon_status,
                                        std::string_view binary_path);

enum class Hotkey : uint8_t { toggle, cancel };

// Pure, lock-free hotkey state filter: decides whether a keyboard event is passed through, swallowed, triggers a
// hotkey, or requires tap re-enable, tracking swallowed keyDowns per managed keycode so overlapping presses or tap
// timeouts never leak or stick keys.
class HotkeyFilter {
  public:
    static constexpr int64_t kKeyD = 0x02;
    static constexpr int64_t kKeyEscape = 0x35;
    static constexpr int64_t kKeyF18 = 0x4F;
    static constexpr uint32_t kCarbonSig = 0x414E4544u; // 'ANED'
    static constexpr CGEventFlags kRelevantModifiers =
        kCGEventFlagMaskShift | kCGEventFlagMaskControl | kCGEventFlagMaskAlternate | kCGEventFlagMaskCommand;

    enum class EventKind : uint8_t { key_down, key_up, tap_disabled, other };
    enum class Action : uint8_t { pass_through, swallow, swallow_toggle, maybe_cancel, reenable_tap };

  private:
    uint8_t swallowed_mask_ = 0;

    static constexpr uint8_t key_bit(int64_t keycode) noexcept {
        return keycode == kKeyF18 ? 1u : keycode == kKeyD ? 2u : keycode == kKeyEscape ? 4u : 0u;
    }

  public:
    constexpr void reset_swallowed() noexcept { swallowed_mask_ = 0; }
    constexpr uint8_t swallowed_mask() const noexcept { return swallowed_mask_; }

    constexpr Action evaluate(EventKind kind, int64_t keycode, uint64_t flags, bool autorepeat,
                              int64_t user_data) noexcept {
        switch (kind) {
        case EventKind::tap_disabled:
            swallowed_mask_ = 0;
            return Action::reenable_tap;
        case EventKind::key_up: {
            if (user_data == int64_t(kCarbonSig))
                return Action::pass_through;
            const uint8_t bit = key_bit(keycode);
            if (bit == 0 || (swallowed_mask_ & bit) == 0)
                return Action::pass_through;
            swallowed_mask_ &= static_cast<uint8_t>(~bit);
            return Action::swallow;
        }
        case EventKind::key_down: {
            if (user_data == int64_t(kCarbonSig))
                return Action::pass_through;
            const uint8_t bit = key_bit(keycode);
            if (autorepeat)
                return (bit != 0 && (swallowed_mask_ & bit) != 0) ? Action::swallow : Action::pass_through;
            if (bit != 0)
                swallowed_mask_ &= static_cast<uint8_t>(~bit);
            const CGEventFlags masked = CGEventFlags(flags) & kRelevantModifiers;
            const bool toggle = (keycode == kKeyF18 && masked == 0) ||
                                (keycode == kKeyD && masked == (kCGEventFlagMaskControl | kCGEventFlagMaskCommand));
            if (toggle) {
                swallowed_mask_ |= bit;
                return Action::swallow_toggle;
            }
            if (keycode == kKeyEscape && masked == 0)
                return Action::maybe_cancel;
            return Action::pass_through;
        }
        case EventKind::other:
            return Action::pass_through;
        }
        return Action::pass_through;
    }

    constexpr void mark_swallowed(int64_t keycode) noexcept { swallowed_mask_ |= key_bit(keycode); }
};

static_assert([]() constexpr {
    HotkeyFilter f;
    const auto a1 = f.evaluate(HotkeyFilter::EventKind::key_down, HotkeyFilter::kKeyF18, 0, false, 0);
    const auto a2 = f.evaluate(HotkeyFilter::EventKind::key_up, HotkeyFilter::kKeyF18, 0, false, 0);
    return a1 == HotkeyFilter::Action::swallow_toggle && a2 == HotkeyFilter::Action::swallow && f.swallowed_mask() == 0;
}());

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
    std::shared_ptr<WakeSignal> modifier_release_wake_;
    std::shared_ptr<std::atomic<bool>> ax_notified_ = std::make_shared<std::atomic<bool>>(false);
    std::atomic<bool> stop_{false};
    std::atomic<bool> attached_{false};
    std::atomic<CFRunLoopRef> loop_{nullptr};
    HotkeyFilter filter_; // tap thread only
    std::thread thread_;  // last: run() uses every member above

    static CGEventRef on_event(CGEventTapProxy, CGEventType type, CGEventRef event, void *self);
    CGEventRef handle(CGEventType type, CGEventRef event);
    CFMachPortRef try_create_tap() noexcept;
    void release_tap() noexcept;
    void arm_access_observer();
    void wait_until_trusted_or_tapped();
    void acquire_tap_with_retry();
    void run_attached_tap(CFRunLoopRef rl);
    void arm_fallback();
    void disarm_fallback(bool permanent);
    void run();

  public:
    explicit Hotkeys(std::function<bool(Hotkey)> on_key,
                     std::shared_ptr<WakeSignal> modifier_release_wake = nullptr);
    Hotkeys(const Hotkeys &) = delete;
    Hotkeys &operator=(const Hotkeys &) = delete;
    ~Hotkeys();
    bool attached() const { return attached_.load(std::memory_order_relaxed); }
};
} // namespace dictate
