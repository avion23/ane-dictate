#include "platform/macos.hpp"

#include <Carbon/Carbon.h>
#include <Security/Security.h>
#include <algorithm>
#include <cctype>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <dispatch/dispatch.h>
#include <libproc.h>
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

std::string cfstring_to_utf8(CFStringRef str) {
    if (!str)
        return {};
    const CFIndex len = CFStringGetLength(str);
    if (len <= 0)
        return {};
    const CFIndex max_bytes = CFStringGetMaximumSizeForEncoding(len, kCFStringEncodingUTF8) + 1;
    std::string out(static_cast<size_t>(max_bytes), '\0');
    CFIndex used = 0;
    if (CFStringGetBytes(str, CFRangeMake(0, len), kCFStringEncodingUTF8, 0, false,
                         reinterpret_cast<UInt8 *>(out.data()), max_bytes, &used) <= 0) {
        return {};
    }
    out.resize(static_cast<size_t>(used));
    return out;
}

std::u16string cfstring_to_u16(CFStringRef str) {
    if (!str)
        return {};
    const CFIndex len = CFStringGetLength(str);
    if (len <= 0)
        return {};
    std::u16string out(static_cast<size_t>(len), u'\0');
    CFStringGetCharacters(str, CFRangeMake(0, len), reinterpret_cast<UniChar *>(out.data()));
    return out;
}

Owned<CFStringRef> u16_to_cfstring(std::u16string_view u16) {
    return Owned<CFStringRef>(
        CFStringCreateWithCharacters(nullptr, reinterpret_cast<const UniChar *>(u16.data()), CFIndex(u16.size())));
}

std::string lowercase_basename_for_pid(pid_t pid) {
    if (pid <= 0)
        return {};
    char path_buf[PROC_PIDPATHINFO_MAXSIZE]{};
    if (proc_pidpath(pid, path_buf, sizeof(path_buf)) <= 0)
        return {};
    std::string_view sv(path_buf);
    const size_t slash = sv.rfind('/');
    if (slash != std::string_view::npos)
        sv.remove_prefix(slash + 1);
    std::string lower(sv);
    for (char &c : lower)
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return lower;
}

bool is_terminal_pty_executable(std::string_view lower_name) noexcept {
    // Terminal emulators drive a PTY via key events; mutating AXSelectedText either fails or bypasses PTY stdin.
    constexpr std::string_view kTerminals[] = {
        "terminal", "iterm2", "iterm", "ghostty", "alacritty", "kitty",
        "wezterm-gui", "wezterm", "warp", "hyper", "rio", "tabby", "contour",
    };
    for (const std::string_view t : kTerminals) {
        if (lower_name == t)
            return true;
    }
    return false;
}

// Normalizes CRLF and CR into Cocoa LF ('\n') so AXSelectedText inserts identical line breaks to type_text()'s Return.
std::u16string decode_normalized_u16(std::string_view utf8) {
    if (utf8.empty())
        return {};
    auto string = decode(utf8);
    if (!string)
        string = decode(well_formed(utf8));
    if (!string)
        return {};
    const std::u16string raw = cfstring_to_u16(string.get());
    std::u16string out;
    out.reserve(raw.size());
    for (size_t i = 0; i < raw.size(); ++i) {
        if (raw[i] == u'\r') {
            if (i + 1 < raw.size() && raw[i + 1] == u'\n')
                ++i;
            out.push_back(u'\n');
        } else {
            out.push_back(raw[i]);
        }
    }
    return out;
}

// Forward-segments u16 into extended grapheme clusters (matching count_composed_characters(), including CRLF and
// runs of Regional Indicator flags) and returns the UTF-16 start offset of each cluster.
std::vector<size_t> composed_cluster_u16_starts(std::u16string_view u16, bool skip_leading_low_surrogate) {
    std::vector<size_t> starts;
    if (u16.empty())
        return starts;
    const auto cf = u16_to_cfstring(u16);
    if (!cf)
        return starts;
    const CFIndex len = CFStringGetLength(cf.get());
    CFIndex at = 0;
    if (skip_leading_low_surrogate && len > 0 && CFStringIsSurrogateLowCharacter(u16[0]))
        at = 1;
    while (at < len) {
        starts.push_back(static_cast<size_t>(at));
        if (u16[static_cast<size_t>(at)] == u'\r') {
            at += (at + 1 < len && u16[static_cast<size_t>(at + 1)] == u'\n') ? 2 : 1;
            continue;
        }
        const CFRange range = CFStringGetRangeOfComposedCharactersAtIndex(cf.get(), at);
        const CFIndex next =
            (range.length > 0 && range.location + range.length > at) ? (range.location + range.length) : (at + 1);
        at = next;
    }
    return starts;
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

std::string process_executable_path(pid_t pid) {
    if (pid <= 0)
        return {};
    char buf[PROC_PIDPATHINFO_MAXSIZE]{};
    if (proc_pidpath(pid, buf, sizeof(buf)) <= 0)
        return {};
    char resolved[PATH_MAX]{};
    return realpath(buf, resolved) ? std::string(resolved) : std::string(buf);
}

BinaryCodeSignInfo inspect_code_signature(std::string_view binary_path) {
    BinaryCodeSignInfo out{};
    if (binary_path.empty())
        return out;
    const Owned<CFURLRef> url{CFURLCreateFromFileSystemRepresentation(
        nullptr, reinterpret_cast<const UInt8 *>(binary_path.data()), CFIndex(binary_path.size()), false)};
    if (!url)
        return out;
    SecStaticCodeRef raw_code = nullptr;
    if (SecStaticCodeCreateWithPath(url.get(), kSecCSDefaultFlags, &raw_code) != errSecSuccess || !raw_code)
        return out;
    const Owned<SecStaticCodeRef> code{raw_code};
    CFDictionaryRef raw_info = nullptr;
    if (SecCodeCopySigningInformation(code.get(), kSecCSSigningInformation, &raw_info) != errSecSuccess || !raw_info)
        return out;
    const Owned<CFDictionaryRef> info{raw_info};

    out.valid = true;
    if (const auto flags_num =
            static_cast<CFNumberRef>(CFDictionaryGetValue(info.get(), kSecCodeInfoFlags))) {
        if (CFGetTypeID(flags_num) == CFNumberGetTypeID()) {
            int64_t flags = 0;
            if (CFNumberGetValue(flags_num, kCFNumberSInt64Type, &flags))
                out.adhoc = (static_cast<uint64_t>(flags) & uint64_t(kSecCodeSignatureAdhoc)) != 0u;
        }
    }
    if (const auto id_str =
            static_cast<CFStringRef>(CFDictionaryGetValue(info.get(), kSecCodeInfoIdentifier))) {
        if (CFGetTypeID(id_str) == CFStringGetTypeID())
            out.identifier = cfstring_to_utf8(id_str);
    }
    if (const auto unique_data =
            static_cast<CFDataRef>(CFDictionaryGetValue(info.get(), kSecCodeInfoUnique))) {
        if (CFGetTypeID(unique_data) == CFDataGetTypeID()) {
            static constexpr char kHex[] = "0123456789abcdef";
            const UInt8 *bytes = CFDataGetBytePtr(unique_data);
            const CFIndex len = std::min<CFIndex>(CFDataGetLength(unique_data), 8);
            if (bytes && len > 0) {
                out.cdhash.reserve(static_cast<size_t>(len) * 2u);
                for (CFIndex i = 0; i < len; ++i) {
                    out.cdhash.push_back(kHex[(bytes[i] >> 4u) & 0x0Fu]);
                    out.cdhash.push_back(kHex[bytes[i] & 0x0Fu]);
                }
            }
        }
    }
    if (const auto certs =
            static_cast<CFArrayRef>(CFDictionaryGetValue(info.get(), kSecCodeInfoCertificates))) {
        if (CFGetTypeID(certs) == CFArrayGetTypeID() && CFArrayGetCount(certs) > 0) {
            const CFTypeRef raw_leaf = CFArrayGetValueAtIndex(certs, 0);
            if (raw_leaf && CFGetTypeID(raw_leaf) == SecCertificateGetTypeID()) {
                const auto leaf = reinterpret_cast<SecCertificateRef>(const_cast<void *>(raw_leaf));
                CFStringRef raw_cn = nullptr;
                if (SecCertificateCopyCommonName(leaf, &raw_cn) == errSecSuccess && raw_cn) {
                    const Owned<CFStringRef> cn{raw_cn};
                    out.authority = cfstring_to_utf8(cn.get());
                }
            }
        }
    }
    return out;
}

std::string format_codesign_status(const BinaryCodeSignInfo &target_cs,
                                   const std::optional<BinaryCodeSignInfo> &cli_mismatch_cs) {
    if (!target_cs.valid)
        return "unsigned or unreadable on disk";
    std::string msg;
    if (target_cs.adhoc) {
        msg = "ad-hoc";
    } else if (!target_cs.authority.empty()) {
        msg = target_cs.authority;
    } else {
        msg = "certificate-signed";
    }
    msg += " (id=";
    msg += target_cs.identifier.empty() ? "none" : target_cs.identifier;
    if (!target_cs.cdhash.empty()) {
        msg += ", cdhash=";
        msg += target_cs.cdhash;
    }
    msg += ")";
    if (target_cs.adhoc)
        msg += " — ad-hoc CDHash resets macOS TCC on rebuild/upgrade; run sign_local.sh --init";
    if (cli_mismatch_cs && cli_mismatch_cs->valid) {
        if (cli_mismatch_cs->adhoc != target_cs.adhoc || cli_mismatch_cs->cdhash != target_cs.cdhash) {
            msg += " [CLI binary is ";
            msg += cli_mismatch_cs->adhoc
                       ? "ad-hoc"
                       : (cli_mismatch_cs->authority.empty() ? "signed" : cli_mismatch_cs->authority);
            if (!cli_mismatch_cs->cdhash.empty()) {
                msg += ", cdhash=";
                msg += cli_mismatch_cs->cdhash;
            }
            msg += "]";
        }
    }
    return msg;
}

std::string format_doctor_accessibility_status(const DoctorAccessibilityContext &ctx) {
    const std::string cli_bin = ctx.cli_binary_path.empty() ? "ane-dictate" : ctx.cli_binary_path;
    const bool has_daemon_bin = !ctx.daemon_binary_path.empty();
    const bool path_mismatch = has_daemon_bin && !ctx.cli_binary_path.empty() && ctx.daemon_binary_path != cli_bin;
    const std::string target_bin = has_daemon_bin ? ctx.daemon_binary_path : cli_bin;

    if (ctx.daemon_status && ctx.daemon_status->rfind("OK", 0) == 0) {
        const bool daemon_waiting = ctx.daemon_status->find("waiting for Accessibility") != std::string::npos;
        if (!daemon_waiting) {
            std::string msg = ctx.process_trusted
                                  ? "trusted (daemon event tap attached)"
                                  : "trusted for running daemon (event tap attached; current shell process is not trusted)";
            if (!ctx.daemon_binary_on_disk) {
                msg += " [warning: running daemon binary was replaced on disk — restart daemon]";
            } else if (path_mismatch) {
                msg += " [daemon runs " + ctx.daemon_binary_path + ", CLI is " + cli_bin + "]";
            }
            return msg;
        }
        std::string msg = "daemon not trusted — allow " + target_bin +
                          " in System Settings -> Privacy & Security -> Accessibility (or sign persistently with sign_local.sh)";
        if (!ctx.daemon_binary_on_disk) {
            msg += " [running daemon binary no longer exists on disk after upgrade — restart daemon]";
        } else if (path_mismatch) {
            msg += " [note: running daemon binary differs from CLI " + cli_bin + "]";
        }
        if (ctx.target_codesign.valid && ctx.target_codesign.adhoc) {
            msg += " [ad-hoc signature resets TCC on every rebuild/upgrade even if already toggled on]";
        }
        if (ctx.process_trusted)
            msg += " [current shell is trusted, but the running daemon is not]";
        return msg;
    }
    if (ctx.process_trusted)
        return "trusted for current process (daemon not running; ensure the daemon binary path is trusted too)";
    std::string msg =
        "not trusted — allow " + target_bin + " in System Settings -> Privacy & Security -> Accessibility";
    if (ctx.target_codesign.valid && ctx.target_codesign.adhoc)
        msg += " (ad-hoc signature resets TCC on rebuild/upgrade; run sign_local.sh --init)";
    return msg;
}

std::string format_accessibility_status(bool process_trusted, const std::optional<std::string> &daemon_status,
                                        std::string_view binary_path) {
    DoctorAccessibilityContext ctx{};
    ctx.process_trusted = process_trusted;
    ctx.daemon_status = daemon_status;
    ctx.cli_binary_path = std::string(binary_path);
    return format_doctor_accessibility_status(ctx);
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

bool try_ax_edit_surface(const AxTextSurface &surface, size_t erase_clusters, std::string_view utf8) {
    if (erase_clusters == 0 && utf8.empty())
        return true;
    if (surface.secure_input || is_terminal_pty_executable(surface.executable_name))
        return false;
    const bool editable_role =
        surface.role == "AXTextArea" || surface.role == "AXTextField" || surface.role == "AXComboBox";
    if (!editable_role || surface.subrole == "AXSecureTextField")
        return false;
    if (!surface.selected_text_settable || !surface.get_selected_range || !surface.set_selected_text)
        return false;

    const std::u16string insert_u16 = decode_normalized_u16(utf8);
    if (!utf8.empty() && insert_u16.empty())
        return false; // solely invalid UTF-8 bytes: let type_text() log and handle cleanly
    // Single-line AXTextField / AXComboBox controls use Return for form actions; keep newline handling on CGEvent.
    if (surface.role != "AXTextArea" && insert_u16.find(u'\n') != std::u16string::npos)
        return false;

    const auto before_opt = surface.get_selected_range();
    if (!before_opt || before_opt->location < 0 || before_opt->length < 0)
        return false;
    const CFRange before_sel = *before_opt;

    CFRange target_sel = before_sel;
    bool expanded_selection = false;
    if (erase_clusters > 0) {
        // Never expand backwards from a non-collapsed user selection, and fall back to CGEvent Backspace when the
        // focused AX node holds fewer than erase_clusters characters before the caret (e.g. block-based editors
        // creating a child paragraph AX node at location == 0 after a newline, where kVK_Delete merges blocks).
        if (before_sel.length != 0 || before_sel.location <= 0 || !surface.selected_range_settable ||
            !surface.set_selected_range || !surface.read_utf16_range) {
            return false;
        }
        const size_t caret = static_cast<size_t>(before_sel.location);
        size_t win_len = std::min<size_t>(caret, std::max<size_t>(erase_clusters * 16u, 256u));
        std::vector<size_t> starts;
        size_t win_start = caret - win_len;
        for (int pass = 0; pass < 2; ++pass) {
            win_start = caret - win_len;
            const auto prefix_opt =
                surface.read_utf16_range(CFRangeMake(static_cast<CFIndex>(win_start), static_cast<CFIndex>(win_len)));
            if (!prefix_opt || prefix_opt->size() != win_len)
                return false;
            starts = composed_cluster_u16_starts(*prefix_opt, /*skip_leading_low_surrogate=*/win_start > 0);
            if (starts.size() >= erase_clusters || win_start == 0)
                break;
            win_len = std::min<size_t>(caret, std::max<size_t>(erase_clusters * 32u + 256u, win_len * 4u));
        }
        if (starts.size() < erase_clusters)
            return false;
        const size_t local_off = starts[starts.size() - erase_clusters];
        const CFIndex del_loc = static_cast<CFIndex>(win_start + local_off);
        target_sel = CFRangeMake(del_loc, before_sel.location - del_loc);
        if (target_sel.length <= 0 || !surface.set_selected_range(target_sel))
            return false;
        const auto mid_opt = surface.get_selected_range();
        if (!mid_opt || mid_opt->location != target_sel.location || mid_opt->length != target_sel.length) {
            (void)surface.set_selected_range(before_sel);
            return false;
        }
        expanded_selection = true;
    }

    if (target_sel.length == 0 && insert_u16.empty())
        return true;

    if (!surface.set_selected_text(insert_u16)) {
        if (expanded_selection)
            (void)surface.set_selected_range(before_sel);
        return false;
    }

    // Verify the target app actually applied the edit (catches Chromium/Electron stubs returning kAXErrorSuccess
    // without mutating DOM/editor state).
    const auto after_opt = surface.get_selected_range();
    if (!after_opt || after_opt->location < 0 || after_opt->length < 0) {
        return true; // write succeeded; control tore down or committed focus after edit
    }
    const CFRange after_sel = *after_opt;
    if (insert_u16.empty()) {
        // Pure erase of target_sel (length > 0): selection must collapse rather than staying selected unchanged.
        if (after_sel.location == target_sel.location && after_sel.length == target_sel.length) {
            if (expanded_selection)
                (void)surface.set_selected_range(before_sel);
            return false;
        }
        return true;
    }
    if (target_sel.length == 0 && after_sel.location == target_sel.location && after_sel.length == 0) {
        // Non-empty insertion at collapsed caret failed to advance the caret by even 1 UTF-16 unit -> silent no-op.
        return false;
    }
    if (target_sel.length > 0 && after_sel.location == target_sel.location && after_sel.length == target_sel.length) {
        if (expanded_selection)
            (void)surface.set_selected_range(before_sel);
        return false;
    }
    return true;
}

namespace {
bool try_ax_edit_focused(size_t erase_clusters, std::string_view utf8) {
    if (IsSecureEventInputEnabled())
        return false;
    const Owned<AXUIElementRef> sys(AXUIElementCreateSystemWide());
    if (!sys)
        return false;
    (void)AXUIElementSetMessagingTimeout(sys.get(), 0.05f);

    CFTypeRef focused_raw = nullptr;
    if (AXUIElementCopyAttributeValue(sys.get(), kAXFocusedUIElementAttribute, &focused_raw) != kAXErrorSuccess ||
        !focused_raw) {
        return false;
    }
    const Owned<CFTypeRef> focused_owner(focused_raw);
    if (CFGetTypeID(focused_raw) != AXUIElementGetTypeID())
        return false;
    const auto focused = reinterpret_cast<AXUIElementRef>(const_cast<void *>(focused_raw));
    (void)AXUIElementSetMessagingTimeout(focused, 0.05f);

    pid_t target_pid = 0;
    (void)AXUIElementGetPid(focused, &target_pid);

    auto copy_string_attr = [&](CFStringRef attr) -> std::string {
        CFTypeRef val = nullptr;
        if (AXUIElementCopyAttributeValue(focused, attr, &val) != kAXErrorSuccess || !val)
            return {};
        const Owned<CFTypeRef> guard(val);
        return CFGetTypeID(val) == CFStringGetTypeID() ? cfstring_to_utf8(static_cast<CFStringRef>(val))
                                                       : std::string{};
    };

    Boolean text_settable = false;
    (void)AXUIElementIsAttributeSettable(focused, kAXSelectedTextAttribute, &text_settable);
    Boolean range_settable = false;
    (void)AXUIElementIsAttributeSettable(focused, kAXSelectedTextRangeAttribute, &range_settable);

    AxTextSurface surface;
    surface.secure_input = false;
    surface.executable_name = lowercase_basename_for_pid(target_pid);
    surface.role = copy_string_attr(kAXRoleAttribute);
    surface.subrole = copy_string_attr(kAXSubroleAttribute);
    surface.selected_text_settable = text_settable != 0;
    surface.selected_range_settable = range_settable != 0;

    surface.get_selected_range = [focused]() -> std::optional<CFRange> {
        CFTypeRef val = nullptr;
        if (AXUIElementCopyAttributeValue(focused, kAXSelectedTextRangeAttribute, &val) != kAXErrorSuccess || !val)
            return std::nullopt;
        const Owned<CFTypeRef> guard(val);
        if (CFGetTypeID(val) != AXValueGetTypeID())
            return std::nullopt;
        CFRange range{};
        if (!AXValueGetValue(static_cast<AXValueRef>(val), kAXValueTypeCFRange, &range))
            return std::nullopt;
        return range;
    };

    surface.set_selected_range = [focused](CFRange range) -> bool {
        const Owned<AXValueRef> val(AXValueCreate(kAXValueTypeCFRange, &range));
        if (!val)
            return false;
        return AXUIElementSetAttributeValue(focused, kAXSelectedTextRangeAttribute, val.get()) == kAXErrorSuccess;
    };

    surface.read_utf16_range = [focused](CFRange range) -> std::optional<std::u16string> {
        if (range.location < 0 || range.length < 0)
            return std::nullopt;
        if (const Owned<AXValueRef> param{AXValueCreate(kAXValueTypeCFRange, &range)}) {
            CFTypeRef sub = nullptr;
            if (AXUIElementCopyParameterizedAttributeValue(focused, kAXStringForRangeParameterizedAttribute,
                                                           param.get(), &sub) == kAXErrorSuccess &&
                sub) {
                const Owned<CFTypeRef> guard(sub);
                if (CFGetTypeID(sub) == CFStringGetTypeID())
                    return cfstring_to_u16(static_cast<CFStringRef>(sub));
            }
        }
        // Fallback for controls implementing kAXValueAttribute without parameterized range queries.
        constexpr CFIndex kMaxFullValueRead = 65536;
        if (range.location + range.length > kMaxFullValueRead)
            return std::nullopt;
        CFTypeRef full = nullptr;
        if (AXUIElementCopyAttributeValue(focused, kAXValueAttribute, &full) != kAXErrorSuccess || !full)
            return std::nullopt;
        const Owned<CFTypeRef> guard(full);
        if (CFGetTypeID(full) != CFStringGetTypeID())
            return std::nullopt;
        const auto str = static_cast<CFStringRef>(full);
        if (CFStringGetLength(str) < range.location + range.length)
            return std::nullopt;
        std::u16string out(static_cast<size_t>(range.length), u'\0');
        if (range.length > 0)
            CFStringGetCharacters(str, range, reinterpret_cast<UniChar *>(out.data()));
        return out;
    };

    surface.set_selected_text = [focused](std::u16string_view u16) -> bool {
        const auto cf = u16_to_cfstring(u16);
        if (!cf)
            return false;
        return AXUIElementSetAttributeValue(focused, kAXSelectedTextAttribute, cf.get()) == kAXErrorSuccess;
    };

    return try_ax_edit_surface(surface, erase_clusters, utf8);
}
} // namespace

TextInjectionMode edit_text(size_t erase_clusters, std::string_view utf8, WakeSignal *modifier_release_wake) {
    if (erase_clusters == 0 && utf8.empty())
        return TextInjectionMode::none;
    if (try_ax_edit_focused(erase_clusters, utf8))
        return TextInjectionMode::ax_selected_text;
    if (erase_clusters > 0)
        erase_chars(erase_clusters, modifier_release_wake);
    if (!utf8.empty())
        type_text(utf8, modifier_release_wake);
    return TextInjectionMode::cgevent;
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
