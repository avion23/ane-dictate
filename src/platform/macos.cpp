#include "platform/macos.hpp"

#include <Carbon/Carbon.h>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <dispatch/dispatch.h>
#include <mach-o/dyld.h>
#include <memory>
#include <pthread.h>
#include <string>
#include <type_traits>
#include <vector>

namespace dictate {
namespace {
constexpr CGKeyCode key_return = 36;
constexpr CGKeyCode key_delete = 51; // kVK_Delete (Backspace)
static_assert(key_delete == kVK_Delete, "key_delete must match Carbon kVK_Delete");
constexpr CGKeyCode key_d = CGKeyCode(HotkeyFilter::kKeyD);
constexpr CGKeyCode key_f18 = CGKeyCode(HotkeyFilter::kKeyF18);
constexpr UInt32 carbon_sig = HotkeyFilter::kCarbonSig;
constexpr size_t max_units = 20; // UTF-16 code units per synthetic key event
constexpr CGEventFlags modifiers =
    kCGEventFlagMaskShift | kCGEventFlagMaskControl | kCGEventFlagMaskAlternate | kCGEventFlagMaskCommand;
constexpr CGEventFlags shortcut_modifiers =
    kCGEventFlagMaskControl | kCGEventFlagMaskAlternate | kCGEventFlagMaskCommand;

struct Release {
    void operator()(CFTypeRef ref) const { CFRelease(ref); }
};
template <typename T> using Owned = std::unique_ptr<std::remove_pointer_t<T>, Release>;

// Wait briefly if Ctrl/Cmd/Option is physically held (e.g., user lifting fingers right after Ctrl+Cmd+D stops
// dictation) so synthetic key events never collide with apps polling live modifier flags. Strictly bounded; zero
// polling via WakeSignal triggered by Hotkeys's CGEventTap on kCGEventFlagsChanged.
void wait_for_shortcut_modifiers_released(WakeSignal *modifier_release_wake) {
    constexpr auto max_wait = std::chrono::milliseconds(200);
    const auto shortcut_held = [] {
        return (CGEventSourceFlagsState(kCGEventSourceStateCombinedSessionState) & shortcut_modifiers) != 0;
    };
    if (!shortcut_held())
        return;
    const auto deadline = std::chrono::steady_clock::now() + max_wait;
    if (!modifier_release_wake) {
        WakeSignal bounded_wait;
        (void)bounded_wait.wait_until(deadline);
        return;
    }
    while (shortcut_held()) {
        if (!modifier_release_wake->wait_until(deadline))
            return;
    }
}

// keyDown and keyUp from an isolated private event source, with no modifiers so a held Ctrl or Cmd does not turn text
// into shortcuts, tagged with carbon_sig so our own Hotkeys CGEventTap passes synthetic events through in O(1).
// Allocates both keyDown and keyUp before posting keyDown so an OOM failure can never leave a synthetic key stuck down.
void post_key(CGEventSourceRef source, CGKeyCode key, const UniChar *units, size_t count) {
    const Owned<CGEventRef> key_down(CGEventCreateKeyboardEvent(source, key, true));
    const Owned<CGEventRef> key_up(CGEventCreateKeyboardEvent(source, key, false));
    if (!key_down || !key_up) {
        std::fputs("ane-dictate: cannot create keyboard events\n", stderr);
        return;
    }
    for (CGEventRef event : {key_down.get(), key_up.get()}) {
        CGEventSetFlags(event, 0);
        CGEventSetIntegerValueField(event, kCGEventSourceUserData, int64_t(carbon_sig));
        if (count)
            CGEventKeyboardSetUnicodeString(event, UniCharCount(count), units);
    }
    CGEventPost(kCGHIDEventTap, key_down.get());
    CGEventPost(kCGHIDEventTap, key_up.get());
}

std::string executable() {
    char path[PATH_MAX], resolved[PATH_MAX];
    uint32_t size = sizeof path;
    if (_NSGetExecutablePath(path, &size) != 0)
        return "ane-dictate";
    return realpath(path, resolved) ? resolved : path;
}

// `text` without the bytes that are not part of a well-formed UTF-8 sequence (RFC 3629: no overlong forms, no
// surrogates, nothing above U+10FFFF).
std::string well_formed(std::string_view text) {
    std::string out;
    const auto byte = [&](size_t i) { return i < text.size() ? static_cast<unsigned char>(text[i]) : 0u; };
    for (size_t at = 0; at < text.size();) {
        const unsigned lead = byte(at);
        const size_t length = lead < 0x80                    ? 1
                              : lead >= 0xC2 && lead <= 0xDF ? 2
                              : (lead & 0xF0) == 0xE0        ? 3
                              : lead >= 0xF0 && lead <= 0xF4 ? 4
                                                             : 0;
        // The second byte's range excludes overlong forms, surrogates and code points above U+10FFFF.
        const unsigned lo = lead == 0xE0 ? 0xA0 : lead == 0xF0 ? 0x90 : 0x80;
        const unsigned hi = lead == 0xED ? 0x9F : lead == 0xF4 ? 0x8F : 0xBF;
        bool valid = length > 0 && (length == 1 || (byte(at + 1) >= lo && byte(at + 1) <= hi));
        for (size_t i = 2; valid && i < length; ++i)
            valid = (byte(at + i) & 0xC0) == 0x80;
        if (valid)
            out.append(text, at, length);
        at += valid ? length : 1;
    }
    return out;
}

Owned<CFStringRef> decode(std::string_view utf8) {
    return Owned<CFStringRef>(CFStringCreateWithBytes(nullptr, reinterpret_cast<const UInt8 *>(utf8.data()),
                                                      CFIndex(utf8.size()), kCFStringEncodingUTF8, false));
}
} // namespace

bool accessibility_trusted() { return AXIsProcessTrusted(); }

bool prompt_accessibility() {
    const void *keys[] = {kAXTrustedCheckOptionPrompt}, *values[] = {kCFBooleanTrue};
    const Owned<CFDictionaryRef> prompt(CFDictionaryCreate(nullptr, keys, values, 1, &kCFTypeDictionaryKeyCallBacks,
                                                           &kCFTypeDictionaryValueCallBacks));
    return AXIsProcessTrustedWithOptions(prompt.get());
}

std::string executable_path() { return executable(); }

std::string format_accessibility_status(bool process_trusted, const std::optional<std::string> &daemon_status,
                                        std::string_view binary_path) {
    if (daemon_status && daemon_status->rfind("OK", 0) == 0) {
        const bool daemon_waiting = daemon_status->find("waiting for Accessibility") != std::string::npos;
        if (!daemon_waiting) {
            if (process_trusted)
                return "trusted (daemon event tap attached)";
            return "trusted for running daemon (event tap attached; current shell process is not trusted)";
        }
        std::string msg = "daemon not trusted — allow ";
        msg += binary_path.empty() ? "ane-dictate" : std::string(binary_path);
        msg += " in System Settings -> Privacy & Security -> Accessibility (or sign persistently with sign_local.sh)";
        if (process_trusted)
            msg += " [current shell is trusted, but the running daemon is not]";
        return msg;
    }
    if (process_trusted)
        return "trusted for current process (daemon not running; ensure the daemon binary path is trusted too)";
    return "not trusted — allow " + (binary_path.empty() ? std::string("ane-dictate") : std::string(binary_path)) +
           " in System Settings -> Privacy & Security -> Accessibility";
}

HotkeyFilter::Action HotkeyFilter::evaluate(EventKind kind, int64_t keycode, uint64_t flags, bool autorepeat,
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
        const CGEventFlags masked = CGEventFlags(flags) & modifiers;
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

void type_text(std::string_view utf8, WakeSignal *modifier_release_wake) {
    if (utf8.empty())
        return; // nothing to post, and an empty view may carry no byte pointer to decode from
    auto string = decode(utf8);
    if (!string) {
        // A transcript can end inside a multi-byte character; one bad byte must not cost the words around it.
        const auto kept = well_formed(utf8);
        std::fprintf(stderr, "ane-dictate: typing without %zu byte(s) that are not valid UTF-8\n",
                     utf8.size() - kept.size());
        string = decode(kept);
    }
    if (!string) {
        std::fputs("ane-dictate: cannot decode the text to type\n", stderr);
        return;
    }
    const Owned<CGEventSourceRef> source(CGEventSourceCreate(kCGEventSourceStatePrivate));
    if (!source) {
        std::fputs("ane-dictate: cannot create a private keyboard event source\n", stderr);
        return;
    }
    wait_for_shortcut_modifiers_released(modifier_release_wake);
    std::vector<UniChar> units(size_t(CFStringGetLength(string.get())));
    CFStringGetCharacters(string.get(), CFRangeMake(0, CFIndex(units.size())), units.data());
    for (size_t at = 0; at < units.size();) {
        if (units[at] == u'\r') {
            if (at + 1 < units.size() && units[at + 1] == u'\n')
                ++at;
            post_key(source.get(), key_return, nullptr, 0);
            ++at;
            continue;
        }
        if (units[at] == u'\n') {
            post_key(source.get(), key_return, nullptr, 0);
            ++at;
            continue;
        }
        size_t end = at;
        while (end < units.size() && end - at < max_units && units[end] != u'\n' && units[end] != u'\r')
            ++end;
        // Keep a surrogate pair or a base character and its combining marks in one event, unless it alone is longer.
        if (end < units.size()) {
            const auto start = size_t(CFStringGetRangeOfComposedCharactersAtIndex(string.get(), CFIndex(end)).location);
            if (start > at && start < end)
                end = start;
            else if (start <= at && CFStringIsSurrogateHighCharacter(units[end - 1]) && end - at > 1)
                --end;
        }
        post_key(source.get(), 0, units.data() + at, end - at);
        at = end;
    }
}

void erase_chars(size_t count, WakeSignal *modifier_release_wake) {
    if (count == 0)
        return;
    const Owned<CGEventSourceRef> source(CGEventSourceCreate(kCGEventSourceStatePrivate));
    if (!source) {
        std::fputs("ane-dictate: cannot create a private keyboard event source\n", stderr);
        return;
    }
    wait_for_shortcut_modifiers_released(modifier_release_wake);
    for (size_t i = 0; i < count; ++i)
        post_key(source.get(), key_delete, nullptr, 0);
}

size_t count_composed_characters(std::string_view utf8) {
    if (utf8.empty())
        return 0;
    auto string = decode(utf8);
    if (!string)
        string = decode(well_formed(utf8));
    if (!string)
        return 0;
    const CFIndex len = CFStringGetLength(string.get());
    size_t clusters = 0;
    for (CFIndex at = 0; at < len;) {
        // Match type_text(), which collapses CRLF into a single Return keystroke.
        if (CFStringGetCharacterAtIndex(string.get(), at) == u'\r') {
            at += (at + 1 < len && CFStringGetCharacterAtIndex(string.get(), at + 1) == u'\n') ? 2 : 1;
            ++clusters;
            continue;
        }
        const CFRange range = CFStringGetRangeOfComposedCharactersAtIndex(string.get(), at);
        const CFIndex next =
            (range.length > 0 && range.location + range.length > at) ? (range.location + range.length) : (at + 1);
        at = next;
        ++clusters;
    }
    return clusters;
}

struct Hotkeys::AccessObserver {
    std::atomic<bool> alive{true};
    const std::shared_ptr<WakeSignal> wake;
    const std::shared_ptr<std::atomic<bool>> ax_notified;
    // Registered state and self_holder are touched strictly on the main queue (or main thread during teardown).
    bool registered = false;
    std::shared_ptr<AccessObserver> *self_holder = nullptr;

    AccessObserver(std::shared_ptr<WakeSignal> w, std::shared_ptr<std::atomic<bool>> ax)
        : wake(std::move(w)), ax_notified(std::move(ax)) {}

    static void on_accessibility(CFNotificationCenterRef, void *observer, CFNotificationName, const void *,
                                 CFDictionaryRef) {
        auto *holder = static_cast<std::shared_ptr<AccessObserver> *>(observer);
        if (!holder || !*holder)
            return;
        auto obs = *holder;
        if (!obs->alive.load(std::memory_order_acquire))
            return;
        obs->ax_notified->store(true, std::memory_order_seq_cst);
        obs->wake->signal();
    }

    void register_on_main(const std::shared_ptr<AccessObserver> &self) {
        if (!alive.load(std::memory_order_acquire) || registered)
            return;
        auto *holder = new std::shared_ptr<AccessObserver>(self);
        CFNotificationCenterAddObserver(CFNotificationCenterGetDistributedCenter(), holder,
                                        &AccessObserver::on_accessibility, CFSTR("com.apple.accessibility.api"),
                                        nullptr, CFNotificationSuspensionBehaviorDeliverImmediately);
        self_holder = holder;
        registered = true;
    }

    void unregister_on_main() {
        alive.store(false, std::memory_order_release);
        if (registered) {
            CFNotificationCenterRemoveObserver(CFNotificationCenterGetDistributedCenter(), self_holder,
                                               CFSTR("com.apple.accessibility.api"), nullptr);
            registered = false;
        }
        delete self_holder;
        self_holder = nullptr;
    }
};

struct Hotkeys::FallbackState {
    std::atomic<bool> armed{false};
    std::atomic<bool> destroyed{false};
    const std::shared_ptr<std::function<bool(Hotkey)>> on_key; // immutable after construction
    // Created once on the tap thread before dispatching arm_access_on_main; torn down after thread_.join().
    std::shared_ptr<AccessObserver> access_obs;
    // Carbon refs and self_holder are touched strictly on the main queue (or main thread during teardown).
    EventHandlerRef handler = nullptr;
    EventHotKeyRef hk_f18 = nullptr;
    EventHotKeyRef hk_ctrl_cmd_d = nullptr;
    std::shared_ptr<FallbackState> *self_holder = nullptr;

    explicit FallbackState(std::shared_ptr<std::function<bool(Hotkey)>> cb) : on_key(std::move(cb)) {}

    static OSStatus on_carbon_hotkey(EventHandlerCallRef, EventRef event, void *refcon) {
        auto *holder = static_cast<std::shared_ptr<FallbackState> *>(refcon);
        if (!holder || !*holder)
            return eventNotHandledErr;
        EventHotKeyID hk_id{};
        if (GetEventParameter(event, kEventParamDirectObject, typeEventHotKeyID, nullptr, sizeof(hk_id), nullptr,
                              &hk_id) != noErr ||
            hk_id.signature != carbon_sig) {
            return eventNotHandledErr;
        }
        auto state = *holder;
        if (!state->armed.load(std::memory_order_acquire) || state->destroyed.load(std::memory_order_acquire) ||
            !state->on_key || !(*state->on_key))
            return eventNotHandledErr;
        (*state->on_key)(Hotkey::toggle);
        return noErr;
    }

    void teardown_on_main() {
        if (hk_f18) {
            UnregisterEventHotKey(hk_f18);
            hk_f18 = nullptr;
        }
        if (hk_ctrl_cmd_d) {
            UnregisterEventHotKey(hk_ctrl_cmd_d);
            hk_ctrl_cmd_d = nullptr;
        }
        if (handler) {
            RemoveEventHandler(handler);
            handler = nullptr;
        }
        delete self_holder;
        self_holder = nullptr;
    }

    void teardown_all_on_main() {
        teardown_on_main();
        if (access_obs)
            access_obs->unregister_on_main();
    }
};

Hotkeys::Hotkeys(std::function<bool(Hotkey)> on_key, std::shared_ptr<WakeSignal> modifier_release_wake)
    : on_key_(std::make_shared<std::function<bool(Hotkey)>>(std::move(on_key))),
      fallback_(std::make_shared<FallbackState>(on_key_)),
      modifier_release_wake_(std::move(modifier_release_wake)),
      thread_([this] { run(); }) {}

Hotkeys::~Hotkeys() {
    fallback_->armed.store(false, std::memory_order_release);
    fallback_->destroyed.store(true, std::memory_order_release);
    stop_.store(true, std::memory_order_seq_cst);
    wake_->signal();
    if (const auto loop = loop_.load(std::memory_order_acquire))
        CFRunLoopStop(loop);
    if (thread_.joinable())
        thread_.join();
    // Tear down Carbon hotkeys and persistent AccessObserver after thread_.join() so run() cannot re-arm either,
    // and run synchronously on the main thread if NSApp has already stopped draining dispatch_get_main_queue().
    disarm_fallback(true);
    if (const auto retained = loop_.exchange(nullptr, std::memory_order_relaxed))
        CFRelease(retained); // set and retained once by run(), which has returned
}

void Hotkeys::arm_fallback() {
    auto state = fallback_;
    if (state->destroyed.load(std::memory_order_acquire))
        return;
    state->armed.store(true, std::memory_order_release);
    auto *ctx = new std::shared_ptr<FallbackState>(std::move(state));
    dispatch_async_f(dispatch_get_main_queue(), ctx, [](void *raw) {
        std::unique_ptr<std::shared_ptr<FallbackState>> owned(static_cast<std::shared_ptr<FallbackState> *>(raw));
        auto st = *owned;
        if (!st->armed.load(std::memory_order_acquire) || st->destroyed.load(std::memory_order_acquire) || st->handler)
            return;
        auto *holder = new std::shared_ptr<FallbackState>(st);
        EventTypeSpec spec{kEventClassKeyboard, kEventHotKeyPressed};
        if (InstallEventHandler(
                GetEventDispatcherTarget(), &FallbackState::on_carbon_hotkey, 1, &spec, holder, &st->handler) !=
            noErr) {
            delete holder;
            st->handler = nullptr;
            return;
        }
        st->self_holder = holder;
        const EventHotKeyID id_f18{carbon_sig, 1};
        const EventHotKeyID id_d{carbon_sig, 2};
        const OSStatus rc1 =
            RegisterEventHotKey(UInt32(key_f18), 0, id_f18, GetEventDispatcherTarget(), 0, &st->hk_f18);
        const OSStatus rc2 = RegisterEventHotKey(
            UInt32(key_d), controlKey | cmdKey, id_d, GetEventDispatcherTarget(), 0, &st->hk_ctrl_cmd_d);
        if (rc1 != noErr && rc2 != noErr) {
            st->teardown_on_main();
            return;
        }
        std::fputs("ane-dictate: Carbon hotkeys F18 / Ctrl+Cmd+D active for recording while Accessibility is pending\n",
                   stderr);
    });
}

void Hotkeys::disarm_fallback(bool permanent) {
    auto state = fallback_;
    const bool was_armed = state->armed.exchange(false, std::memory_order_acq_rel);
    if (permanent) {
        state->destroyed.store(true, std::memory_order_release);
        if (state->access_obs)
            state->access_obs->alive.store(false, std::memory_order_release);
    }
    if (!was_armed && !permanent)
        return;
    if (pthread_main_np() != 0) {
        if (permanent)
            state->teardown_all_on_main();
        else
            state->teardown_on_main();
        return;
    }
    auto *ctx = new std::shared_ptr<FallbackState>(std::move(state));
    dispatch_async_f(dispatch_get_main_queue(), ctx, [](void *raw) {
        std::unique_ptr<std::shared_ptr<FallbackState>> owned(static_cast<std::shared_ptr<FallbackState> *>(raw));
        auto st = *owned;
        if (st->destroyed.load(std::memory_order_acquire))
            st->teardown_all_on_main();
        else if (!st->armed.load(std::memory_order_acquire))
            st->teardown_on_main();
    });
}

void Hotkeys::run() {
    CFRunLoopRef rl = CFRunLoopGetCurrent();
    // Retained once so ~Hotkeys() can stop this thread's runloop cleanly on SIGTERM/SIGINT across any reconnect cycle.
    CFRetain(rl);
    loop_.store(rl, std::memory_order_release);

    const auto try_tap = [&] {
        return CGEventTapCreate(kCGSessionEventTap, kCGHeadInsertEventTap, kCGEventTapOptionDefault,
                                CGEventMaskBit(kCGEventKeyDown) | CGEventMaskBit(kCGEventKeyUp) |
                                    CGEventMaskBit(kCGEventFlagsChanged),
                                on_event, this);
    };
    const auto release_tap = [&] {
        if (!tap_)
            return;
        if (CFMachPortIsValid(tap_)) {
            CGEventTapEnable(tap_, false);
            CFMachPortInvalidate(tap_);
        }
        CFRelease(tap_);
        tap_ = nullptr;
    };
    struct TapScopeGuard {
        const decltype(release_tap) &release;
        ~TapScopeGuard() { release(); }
    } tap_guard{release_tap};

    const auto arm_access_observer = [&] {
        if (fallback_->access_obs || fallback_->destroyed.load(std::memory_order_acquire))
            return;
        fallback_->access_obs = std::make_shared<AccessObserver>(wake_, ax_notified_);
        auto *ctx = new std::shared_ptr<FallbackState>(fallback_);
        dispatch_async_f(dispatch_get_main_queue(), ctx, [](void *raw) {
            std::unique_ptr<std::shared_ptr<FallbackState>> owned(
                static_cast<std::shared_ptr<FallbackState> *>(raw));
            auto st = *owned;
            if (st->destroyed.load(std::memory_order_acquire) || !st->access_obs)
                return;
            st->access_obs->register_on_main(st->access_obs);
        });
    };

    bool prompted = false;
    while (!stop_.load(std::memory_order_seq_cst)) {
        const bool trusted = prompted ? AXIsProcessTrusted() : prompt_accessibility();
        prompted = true;
        if (!trusted) {
            arm_fallback();
            arm_access_observer();
            std::fprintf(stderr,
                         "ane-dictate: waiting for Accessibility permission for %s in System Settings -> "
                         "Privacy & Security -> Accessibility (dictation keys still record via Carbon; grant "
                         "Accessibility to enable typing at the cursor, or sign persistently with sign_local.sh)\n",
                         executable().c_str());
            while (!stop_.load(std::memory_order_seq_cst)) {
                if (AXIsProcessTrusted() || (tap_ = try_tap()))
                    break;
                if (!ax_notified_->exchange(false, std::memory_order_seq_cst))
                    (void)wake_->wait_until(std::chrono::steady_clock::now() + std::chrono::seconds(10));
            }
            if (stop_.load(std::memory_order_seq_cst))
                return;
            disarm_fallback(false);
        }

        // After a live grant, WindowServer can take a fraction of a second before accepting an event tap.
        bool fallback_rearmed = false;
        for (int attempt = 0; !stop_.load(std::memory_order_seq_cst) && !tap_; ++attempt) {
            tap_ = try_tap();
            if (tap_)
                break;
            if (attempt >= 5) {
                if (!AXIsProcessTrusted())
                    break; // Accessibility was revoked again; re-arm Carbon fallback in the outer loop
                if (!fallback_rearmed) {
                    std::fputs("ane-dictate: keyboard event tap still unavailable; enabling Carbon hotkey fallback\n",
                               stderr);
                    arm_fallback();
                    arm_access_observer();
                    fallback_rearmed = true;
                }
            } else if (attempt == 0) {
                std::fputs("ane-dictate: waiting for keyboard event tap...\n", stderr);
            }
            (void)wake_->wait_until(std::chrono::steady_clock::now() + std::chrono::seconds(2));
        }
        if (stop_.load(std::memory_order_seq_cst))
            return;
        if (!tap_)
            continue;

        const Owned<CFRunLoopSourceRef> source(CFMachPortCreateRunLoopSource(nullptr, tap_, 0));
        if (!source) {
            std::fputs("ane-dictate: cannot create run loop source for keyboard event tap\n", stderr);
            release_tap();
            if (!stop_.load(std::memory_order_seq_cst))
                (void)wake_->wait_until(std::chrono::steady_clock::now() + std::chrono::milliseconds(500));
            continue;
        }
        CFRunLoopObserverContext observer_ctx{0, this, nullptr, nullptr, nullptr};
        const Owned<CFRunLoopObserverRef> entry_observer(CFRunLoopObserverCreate(
            nullptr, kCFRunLoopEntry, true, 0,
            [](CFRunLoopObserverRef, CFRunLoopActivity, void *info) {
                auto *self = static_cast<Hotkeys *>(info);
                if (self->stop_.load(std::memory_order_acquire))
                    CFRunLoopStop(CFRunLoopGetCurrent());
            },
            &observer_ctx));
        if (!entry_observer) {
            std::fputs("ane-dictate: cannot create run loop observer for keyboard event tap\n", stderr);
            CFRunLoopSourceInvalidate(source.get());
            release_tap();
            if (!stop_.load(std::memory_order_seq_cst))
                (void)wake_->wait_until(std::chrono::steady_clock::now() + std::chrono::milliseconds(500));
            continue;
        }
        const auto detach_runloop = [&] {
            CFRunLoopRemoveObserver(rl, entry_observer.get(), kCFRunLoopCommonModes);
            CFRunLoopObserverInvalidate(entry_observer.get());
            CFRunLoopRemoveSource(rl, source.get(), kCFRunLoopCommonModes);
            CFRunLoopSourceInvalidate(source.get());
        };
        CFRunLoopAddSource(rl, source.get(), kCFRunLoopCommonModes);
        CFRunLoopAddObserver(rl, entry_observer.get(), kCFRunLoopCommonModes);
        if (CFMachPortIsValid(tap_))
            CGEventTapEnable(tap_, true);
        if (!CFMachPortIsValid(tap_) || !CGEventTapIsEnabled(tap_)) {
            std::fputs("ane-dictate: keyboard event tap could not be enabled; enabling Carbon hotkey fallback\n",
                       stderr);
            detach_runloop();
            release_tap();
            arm_fallback();
            arm_access_observer();
            if (!stop_.load(std::memory_order_seq_cst))
                (void)wake_->wait_until(std::chrono::steady_clock::now() + std::chrono::milliseconds(500));
            continue;
        }
        disarm_fallback(false);
        attached_.store(true, std::memory_order_relaxed);
        std::fputs("ane-dictate: hotkeys F18 / Ctrl+Cmd+D toggle live dictation, Escape cancels\n", stderr);
        if (!stop_.load(std::memory_order_seq_cst))
            CFRunLoopRun();

        // An enabled tap that nobody services stalls every key press until macOS times it out.
        attached_.store(false, std::memory_order_relaxed);
        if (tap_ && CFMachPortIsValid(tap_))
            CGEventTapEnable(tap_, false);
        detach_runloop();
        release_tap();
        filter_.reset_swallowed();

        if (!stop_.load(std::memory_order_seq_cst))
            (void)wake_->wait_until(std::chrono::steady_clock::now() + std::chrono::milliseconds(500));
    }
}

CGEventRef Hotkeys::on_event(CGEventTapProxy, CGEventType type, CGEventRef event, void *self) {
    return static_cast<Hotkeys *>(self)->handle(type, event);
}

CGEventRef Hotkeys::handle(CGEventType type, CGEventRef event) {
    HotkeyFilter::EventKind kind = HotkeyFilter::EventKind::other;
    switch (type) {
    case kCGEventTapDisabledByTimeout:
    case kCGEventTapDisabledByUserInput:
        kind = HotkeyFilter::EventKind::tap_disabled;
        break;
    case kCGEventKeyDown:
        kind = HotkeyFilter::EventKind::key_down;
        break;
    case kCGEventKeyUp:
        kind = HotkeyFilter::EventKind::key_up;
        break;
    case kCGEventFlagsChanged:
        if (modifier_release_wake_ && (CGEventGetFlags(event) & shortcut_modifiers) == 0)
            modifier_release_wake_->signal();
        return event;
    default:
        return event;
    }

    const int64_t keycode =
        (kind == HotkeyFilter::EventKind::tap_disabled) ? 0 : CGEventGetIntegerValueField(event, kCGKeyboardEventKeycode);
    const uint64_t flags = (kind == HotkeyFilter::EventKind::tap_disabled) ? 0 : uint64_t(CGEventGetFlags(event));
    const bool repeat = (kind == HotkeyFilter::EventKind::key_down) &&
                        CGEventGetIntegerValueField(event, kCGKeyboardEventAutorepeat) != 0;
    const int64_t user_data =
        (kind == HotkeyFilter::EventKind::tap_disabled) ? 0 : CGEventGetIntegerValueField(event, kCGEventSourceUserData);

    switch (filter_.evaluate(kind, keycode, flags, repeat, user_data)) {
    case HotkeyFilter::Action::reenable_tap:
        if (tap_ && !stop_.load(std::memory_order_acquire)) {
            if (!CFMachPortIsValid(tap_)) {
                attached_.store(false, std::memory_order_relaxed);
                std::fputs("ane-dictate: keyboard event tap port invalidated; reconnecting\n", stderr);
                CFRunLoopStop(CFRunLoopGetCurrent());
                return event;
            }
            CGEventTapEnable(tap_, true);
            if (!CGEventTapIsEnabled(tap_)) {
                attached_.store(false, std::memory_order_relaxed);
                std::fputs("ane-dictate: keyboard event tap could not be re-enabled; waiting for Accessibility\n",
                           stderr);
                CFRunLoopStop(CFRunLoopGetCurrent());
            } else {
                std::fprintf(stderr, "ane-dictate: keyboard event tap re-enabled after %s\n",
                             type == kCGEventTapDisabledByTimeout ? "timeout" : "user input");
            }
        }
        return event;
    case HotkeyFilter::Action::pass_through:
        return event;
    case HotkeyFilter::Action::swallow:
        return nullptr;
    case HotkeyFilter::Action::swallow_toggle:
        (*on_key_)(Hotkey::toggle);
        return nullptr;
    case HotkeyFilter::Action::maybe_cancel:
        if (!(*on_key_)(Hotkey::cancel))
            return event;
        filter_.mark_swallowed(keycode);
        return nullptr;
    }
    return event;
}
} // namespace dictate
