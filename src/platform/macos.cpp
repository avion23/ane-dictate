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
constexpr CGKeyCode key_return = 36, key_d = 0x02, key_escape = 0x35, key_f18 = 0x4F;
constexpr UInt32 carbon_sig = 0x414E4544u; // 'ANED'
constexpr size_t max_units = 20;           // UTF-16 code units per synthetic key event
constexpr CGEventFlags modifiers =
    kCGEventFlagMaskShift | kCGEventFlagMaskControl | kCGEventFlagMaskAlternate | kCGEventFlagMaskCommand;

struct Release {
    void operator()(CFTypeRef ref) const { CFRelease(ref); }
};
template <typename T> using Owned = std::unique_ptr<std::remove_pointer_t<T>, Release>;

// keyDown and keyUp from an isolated private event source, with no modifiers so a held Ctrl or Cmd does not turn text
// into shortcuts, tagged with carbon_sig so our own Hotkeys CGEventTap passes synthetic events through in O(1).
void post_key(CGEventSourceRef source, CGKeyCode key, const UniChar *units, size_t count) {
    for (const bool down : {true, false}) {
        const Owned<CGEventRef> event(CGEventCreateKeyboardEvent(source, key, down));
        if (!event) {
            std::fputs("ane-dictate: cannot create a keyboard event\n", stderr);
            return;
        }
        CGEventSetFlags(event.get(), 0);
        CGEventSetIntegerValueField(event.get(), kCGEventSourceUserData, int64_t(carbon_sig));
        if (count)
            CGEventKeyboardSetUnicodeString(event.get(), UniCharCount(count), units);
        CGEventPost(kCGHIDEventTap, event.get());
    }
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

void type_text(std::string_view utf8) {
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
    std::vector<UniChar> units(size_t(CFStringGetLength(string.get())));
    CFStringGetCharacters(string.get(), CFRangeMake(0, CFIndex(units.size())), units.data());
    for (size_t at = 0; at < units.size();) {
        if (units[at] == u'\n') {
            post_key(source.get(), key_return, nullptr, 0);
            ++at;
            continue;
        }
        size_t end = at;
        while (end < units.size() && end - at < max_units && units[end] != u'\n')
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

struct Hotkeys::FallbackState {
    std::atomic<bool> alive{true};
    const std::shared_ptr<std::function<bool(Hotkey)>> on_key; // immutable after construction
    // Carbon refs and self_holder are touched strictly on the main queue.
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
        if (!state->alive.load(std::memory_order_acquire) || !state->on_key || !(*state->on_key))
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
};

struct Hotkeys::AccessObserver {
    std::atomic<bool> alive{true};
    const std::shared_ptr<WakeSignal> wake;
    const std::shared_ptr<std::atomic<bool>> ax_notified;
    // Registered state is touched strictly on the main queue.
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

    void arm_on_main(const std::shared_ptr<AccessObserver> &self) {
        auto *ctx = new std::shared_ptr<AccessObserver>(self);
        dispatch_async_f(dispatch_get_main_queue(), ctx, [](void *raw) {
            std::unique_ptr<std::shared_ptr<AccessObserver>> owned(
                static_cast<std::shared_ptr<AccessObserver> *>(raw));
            auto obs = *owned;
            if (!obs->alive.load(std::memory_order_acquire) || obs->registered)
                return;
            auto *holder = new std::shared_ptr<AccessObserver>(obs);
            CFNotificationCenterAddObserver(CFNotificationCenterGetDistributedCenter(), holder,
                                            &AccessObserver::on_accessibility, CFSTR("com.apple.accessibility.api"),
                                            nullptr, CFNotificationSuspensionBehaviorDeliverImmediately);
            obs->self_holder = holder;
            obs->registered = true;
        });
    }

    void disarm(const std::shared_ptr<AccessObserver> &self) {
        alive.store(false, std::memory_order_release);
        auto *ctx = new std::shared_ptr<AccessObserver>(self);
        dispatch_async_f(dispatch_get_main_queue(), ctx, [](void *raw) {
            std::unique_ptr<std::shared_ptr<AccessObserver>> owned(
                static_cast<std::shared_ptr<AccessObserver> *>(raw));
            auto obs = *owned;
            if (obs->registered) {
                CFNotificationCenterRemoveObserver(CFNotificationCenterGetDistributedCenter(), obs->self_holder,
                                                   CFSTR("com.apple.accessibility.api"), nullptr);
                obs->registered = false;
            }
            delete obs->self_holder;
            obs->self_holder = nullptr;
        });
    }
};

Hotkeys::Hotkeys(std::function<bool(Hotkey)> on_key)
    : on_key_(std::make_shared<std::function<bool(Hotkey)>>(std::move(on_key))),
      fallback_(std::make_shared<FallbackState>(on_key_)),
      thread_([this] { run(); }) {}

Hotkeys::~Hotkeys() {
    disarm_fallback();
    stop_.store(true, std::memory_order_seq_cst);
    wake_->signal();
    if (const auto loop = loop_.load(std::memory_order_acquire))
        CFRunLoopStop(loop);
    if (thread_.joinable())
        thread_.join();
    if (const auto retained = loop_.load(std::memory_order_relaxed))
        CFRelease(retained); // set and retained by run(), which has returned
}

void Hotkeys::arm_fallback() {
    auto *ctx = new std::shared_ptr<FallbackState>(fallback_);
    dispatch_async_f(dispatch_get_main_queue(), ctx, [](void *raw) {
        std::unique_ptr<std::shared_ptr<FallbackState>> owned(static_cast<std::shared_ptr<FallbackState> *>(raw));
        auto state = *owned;
        if (!state->alive.load(std::memory_order_acquire) || state->handler)
            return;
        auto *holder = new std::shared_ptr<FallbackState>(state);
        EventTypeSpec spec{kEventClassKeyboard, kEventHotKeyPressed};
        if (InstallEventHandler(
                GetEventDispatcherTarget(), &FallbackState::on_carbon_hotkey, 1, &spec, holder, &state->handler) !=
            noErr) {
            delete holder;
            state->handler = nullptr;
            return;
        }
        state->self_holder = holder;
        const EventHotKeyID id_f18{carbon_sig, 1};
        const EventHotKeyID id_d{carbon_sig, 2};
        const OSStatus rc1 =
            RegisterEventHotKey(UInt32(key_f18), 0, id_f18, GetEventDispatcherTarget(), 0, &state->hk_f18);
        const OSStatus rc2 = RegisterEventHotKey(
            UInt32(key_d), controlKey | cmdKey, id_d, GetEventDispatcherTarget(), 0, &state->hk_ctrl_cmd_d);
        if (rc1 != noErr && rc2 != noErr) {
            state->teardown_on_main();
            return;
        }
        std::fputs("ane-dictate: Carbon hotkeys F18 / Ctrl+Cmd+D active for recording while Accessibility is pending\n",
                   stderr);
    });
}

void Hotkeys::disarm_fallback() {
    auto state = fallback_;
    state->alive.store(false, std::memory_order_release);
    if (pthread_main_np() != 0) {
        state->teardown_on_main();
        return;
    }
    auto *ctx = new std::shared_ptr<FallbackState>(state);
    dispatch_async_f(dispatch_get_main_queue(), ctx, [](void *raw) {
        std::unique_ptr<std::shared_ptr<FallbackState>> owned(static_cast<std::shared_ptr<FallbackState> *>(raw));
        (*owned)->teardown_on_main();
    });
}

void Hotkeys::run() {
    const auto try_tap = [&] {
        return CGEventTapCreate(kCGSessionEventTap, kCGHeadInsertEventTap, kCGEventTapOptionDefault,
                                CGEventMaskBit(kCGEventKeyDown) | CGEventMaskBit(kCGEventKeyUp), on_event, this);
    };
    if (!prompt_accessibility()) {
        arm_fallback();
        auto access_obs = std::make_shared<AccessObserver>(wake_, ax_notified_);
        access_obs->arm_on_main(access_obs);
        struct DisarmAccess {
            std::shared_ptr<AccessObserver> obs;
            ~DisarmAccess() { obs->disarm(obs); }
        } disarm_access{access_obs};
        std::fprintf(stderr,
                     "ane-dictate: waiting for Accessibility permission for %s in System Settings -> "
                     "Privacy & Security -> Accessibility (dictation keys still record via Carbon; grant Accessibility "
                     "to enable typing at the cursor, or sign persistently with sign_local.sh)\n",
                     executable().c_str());
        while (!stop_.load(std::memory_order_seq_cst)) {
            if (AXIsProcessTrusted() || (tap_ = try_tap()))
                break;
            if (!ax_notified_->exchange(false, std::memory_order_seq_cst))
                (void)wake_->wait_until(std::chrono::steady_clock::now() + std::chrono::seconds(10));
        }
        if (stop_.load(std::memory_order_seq_cst))
            return;
        disarm_fallback();
    }
    // After a live grant, WindowServer can take a fraction of a second before accepting an event tap.
    for (int attempt = 0; !stop_.load(std::memory_order_seq_cst) && !tap_; ++attempt) {
        tap_ = try_tap();
        if (tap_)
            break;
        if (attempt == 0)
            std::fputs("ane-dictate: waiting for keyboard event tap...\n", stderr);
        (void)wake_->wait_until(std::chrono::steady_clock::now() + std::chrono::seconds(2));
    }
    if (!tap_)
        return;
    CFRunLoopRef rl = CFRunLoopGetCurrent();
    const Owned<CFRunLoopSourceRef> source(CFMachPortCreateRunLoopSource(nullptr, tap_, 0));
    CFRunLoopAddSource(rl, source.get(), kCFRunLoopCommonModes);
    CFRunLoopObserverContext observer_ctx{0, this, nullptr, nullptr, nullptr};
    const Owned<CFRunLoopObserverRef> entry_observer(CFRunLoopObserverCreate(
        nullptr, kCFRunLoopEntry, true, 0,
        [](CFRunLoopObserverRef, CFRunLoopActivity, void *info) {
            auto *self = static_cast<Hotkeys *>(info);
            if (self->stop_.load(std::memory_order_acquire))
                CFRunLoopStop(CFRunLoopGetCurrent());
        },
        &observer_ctx));
    CFRunLoopAddObserver(rl, entry_observer.get(), kCFRunLoopCommonModes);
    CGEventTapEnable(tap_, true);
    attached_.store(true, std::memory_order_relaxed);
    std::fputs("ane-dictate: hotkeys F18 / Ctrl+Cmd+D toggle live dictation, Escape cancels\n", stderr);
    if (!stop_.load(std::memory_order_seq_cst)) {
        // Retained so the destructor may stop it even while this thread exits.
        CFRetain(rl);
        loop_.store(rl, std::memory_order_release);
        if (!stop_.load(std::memory_order_seq_cst))
            CFRunLoopRun();
    }
    // An enabled tap that nobody services stalls every key press until macOS times it out.
    CGEventTapEnable(tap_, false);
    CFRunLoopRemoveObserver(rl, entry_observer.get(), kCFRunLoopCommonModes);
    CFRunLoopRemoveSource(rl, source.get(), kCFRunLoopCommonModes);
    CFMachPortInvalidate(tap_);
    CFRelease(tap_);
    tap_ = nullptr;
}

CGEventRef Hotkeys::on_event(CGEventTapProxy, CGEventType type, CGEventRef event, void *self) {
    return static_cast<Hotkeys *>(self)->handle(type, event);
}

CGEventRef Hotkeys::handle(CGEventType type, CGEventRef event) {
    switch (type) {
    case kCGEventTapDisabledByTimeout:
    case kCGEventTapDisabledByUserInput:
        // The keyUp of a swallowed keyDown may have passed while the tap was off.
        swallow_up_ = -1;
        CGEventTapEnable(tap_, true);
        return event;
    case kCGEventKeyUp: {
        if (CGEventGetIntegerValueField(event, kCGEventSourceUserData) == int64_t(carbon_sig))
            return event;
        if (CGEventGetIntegerValueField(event, kCGKeyboardEventKeycode) != swallow_up_)
            return event;
        swallow_up_ = -1;
        return nullptr;
    }
    case kCGEventKeyDown:
        if (CGEventGetIntegerValueField(event, kCGEventSourceUserData) == int64_t(carbon_sig))
            return event;
        break;
    default:
        return event;
    }
    const auto key = CGEventGetIntegerValueField(event, kCGKeyboardEventKeycode);
    const auto flags = CGEventGetFlags(event) & modifiers;
    const bool repeat = CGEventGetIntegerValueField(event, kCGKeyboardEventAutorepeat) != 0;
    if (repeat)
        return key == swallow_up_ ? nullptr : event;
    if (key == swallow_up_)
        swallow_up_ = -1; // a new press: its keyUp is swallowed only if this keyDown is
    const bool toggle = (key == key_f18 && flags == 0) ||
                        (key == key_d && flags == (kCGEventFlagMaskControl | kCGEventFlagMaskCommand));
    const bool cancel = key == key_escape && flags == 0;
    if (toggle)
        (*on_key_)(Hotkey::toggle);
    else if (!cancel || !(*on_key_)(Hotkey::cancel))
        return event;
    swallow_up_ = key;
    return nullptr;
}
} // namespace dictate
