#include "platform/macos.hpp"

#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <mach-o/dyld.h>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

namespace dictate {
namespace {
constexpr CGKeyCode key_return = 36, key_d = 0x02, key_escape = 0x35, key_f18 = 0x4F;
constexpr size_t max_units = 20; // UTF-16 code units per synthetic key event
constexpr CGEventFlags modifiers =
    kCGEventFlagMaskShift | kCGEventFlagMaskControl | kCGEventFlagMaskAlternate | kCGEventFlagMaskCommand;

struct Release {
    void operator()(CFTypeRef ref) const { CFRelease(ref); }
};
template <typename T> using Owned = std::unique_ptr<std::remove_pointer_t<T>, Release>;

// keyDown and keyUp, with no modifiers so a held Ctrl or Cmd does not turn text into shortcuts.
void post_key(CGKeyCode key, const UniChar *units, size_t count) {
    for (const bool down : {true, false}) {
        const Owned<CGEventRef> event(CGEventCreateKeyboardEvent(nullptr, key, down));
        if (!event) {
            std::fputs("ane-dictate: cannot create a keyboard event\n", stderr);
            return;
        }
        CGEventSetFlags(event.get(), 0);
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
std::string executable_path() { return executable(); }

void type_text(std::string_view utf8) {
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
    std::vector<UniChar> units(size_t(CFStringGetLength(string.get())));
    CFStringGetCharacters(string.get(), CFRangeMake(0, CFIndex(units.size())), units.data());
    for (size_t at = 0; at < units.size();) {
        if (units[at] == u'\n') {
            post_key(key_return, nullptr, 0);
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
        post_key(0, units.data() + at, end - at);
        at = end;
    }
}

Hotkeys::Hotkeys(std::function<bool(Hotkey)> on_key)
    : on_key_(std::move(on_key)), thread_([this] { run(); }) {}

Hotkeys::~Hotkeys() {
    {
        const std::lock_guard lock(stop_mutex_);
        stop_ = true;
    }
    stop_cv_.notify_one();
    if (const auto loop = loop_.load())
        CFRunLoopStop(loop);
    if (thread_.joinable())
        thread_.join();
    if (const auto loop = loop_.load())
        CFRelease(loop); // set and retained by run(), which has returned
}

void Hotkeys::run() {
    const void *keys[] = {kAXTrustedCheckOptionPrompt}, *values[] = {kCFBooleanTrue};
    const Owned<CFDictionaryRef> prompt(CFDictionaryCreate(nullptr, keys, values, 1, &kCFTypeDictionaryKeyCallBacks,
                                                           &kCFTypeDictionaryValueCallBacks));
    const auto try_tap = [&] {
        return CGEventTapCreate(kCGSessionEventTap, kCGHeadInsertEventTap, kCGEventTapOptionDefault,
                                CGEventMaskBit(kCGEventKeyDown) | CGEventMaskBit(kCGEventKeyUp), on_event, this);
    };
    if (!AXIsProcessTrustedWithOptions(prompt.get())) {
        std::fprintf(stderr,
                     "ane-dictate: waiting for Accessibility permission for %s in System Settings -> "
                     "Privacy & Security -> Accessibility (hotkeys activate automatically once granted; "
                     "run 'brew services restart ane-dictate' if macOS caches the prior state)\n",
                     executable().c_str());
        std::unique_lock lock(stop_mutex_);
        while (!stop_) {
            stop_cv_.wait_for(lock, std::chrono::seconds(2), [this] { return stop_.load(); });
            if (stop_)
                return;
            if (AXIsProcessTrusted())
                break;
            if ((tap_ = try_tap()))
                break;
        }
    }
    if (stop_)
        return;
    // After a live grant, WindowServer can take a fraction of a second before accepting an event tap.
    for (int attempt = 0; !stop_ && !tap_; ++attempt) {
        tap_ = try_tap();
        if (tap_)
            break;
        if (attempt == 0)
            std::fputs("ane-dictate: waiting for keyboard event tap...\n", stderr);
        std::unique_lock lock(stop_mutex_);
        stop_cv_.wait_for(lock, std::chrono::seconds(2), [this] { return stop_.load(); });
    }
    if (!tap_)
        return;
    const Owned<CFRunLoopSourceRef> source(CFMachPortCreateRunLoopSource(nullptr, tap_, 0));
    CFRunLoopAddSource(CFRunLoopGetCurrent(), source.get(), kCFRunLoopCommonModes);
    CGEventTapEnable(tap_, true);
    attached_.store(true, std::memory_order_relaxed);
    std::fputs("ane-dictate: hotkeys F18 / Ctrl+Cmd+D toggle live dictation, Escape cancels\n", stderr);
    // Retained so the destructor may stop it even while this thread exits.
    CFRetain(CFRunLoopGetCurrent());
    loop_ = CFRunLoopGetCurrent();
    // The timeout bounds the wait for a stop request that arrives before the loop runs.
    while (!stop_)
        CFRunLoopRunInMode(kCFRunLoopDefaultMode, 0.25, false);
    // An enabled tap that nobody services stalls every key press until macOS times it out.
    CGEventTapEnable(tap_, false);
    CFRunLoopRemoveSource(CFRunLoopGetCurrent(), source.get(), kCFRunLoopCommonModes);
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
        if (CGEventGetIntegerValueField(event, kCGKeyboardEventKeycode) != swallow_up_)
            return event;
        swallow_up_ = -1;
        return nullptr;
    }
    case kCGEventKeyDown:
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
        on_key_(Hotkey::toggle);
    else if (!cancel || !on_key_(Hotkey::cancel))
        return event;
    swallow_up_ = key;
    return nullptr;
}
} // namespace dictate
