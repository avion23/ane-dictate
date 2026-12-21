#include "asr/bundle_manifest.hpp"
#include "asr/coreml_backend.hpp"
#include "asr/transcriber.hpp"
#include "core/audio_constants.hpp"
#include "core/audio_io.hpp"
#include "core/stream.hpp"
#include "core/types.hpp"
#include "core/utf8.hpp"
#include "platform/hud.hpp"
#include "platform/macos.hpp"
#include "platform/recorder.hpp"

#import <AppKit/AppKit.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {
using namespace dictate;
constexpr int kSkippedReturnCode = 77;
constexpr double kExpectedHudWidth = 300.0;
constexpr double kExpectedHudHeight = 38.0;

std::string json_escape(std::string_view s) {
    return format_json_string(s, JsonEscapeStyle::named_ctrl);
}

bool contains_label_text(NSView *view, NSString *target) {
    if ([view isKindOfClass:[NSTextField class]]) {
        NSTextField *field = (NSTextField *)view;
        if ([field.stringValue isEqualToString:target])
            return true;
    }
    for (NSView *sub in view.subviews) {
        if (contains_label_text(sub, target))
            return true;
    }
    return false;
}

struct HudInspection {
    bool found_panel = false;
    bool visible = false;
    bool app_active = false;
    double alpha = 1.0;
    double width = 0.0;
    double height = 0.0;
    bool has_cancelled_label = false;
};

HudInspection inspect_hud_on_main() {
    HudInspection out;
    HudInspection *out_ptr = &out;
    dispatch_sync(dispatch_get_main_queue(), ^{
        @autoreleasepool {
            out_ptr->app_active = [NSApp isActive] == YES;
            for (NSWindow *win in [NSApp windows]) {
                if ([NSStringFromClass([win class]) isEqualToString:@"AneHudPanel"]) {
                    out_ptr->found_panel = true;
                    out_ptr->visible = win.isVisible == YES;
                    out_ptr->alpha = double(win.alphaValue);
                    const NSRect frame = win.frame;
                    out_ptr->width = double(frame.size.width);
                    out_ptr->height = double(frame.size.height);
                    if (win.contentView)
                        out_ptr->has_cancelled_label = contains_label_text(win.contentView, @"Cancelled");
                    break;
                }
            }
        }
    });
    return out;
}

void assert_hud_geometry(const HudInspection &insp, const char *phase) {
    if (!insp.found_panel)
        throw std::runtime_error(std::string(phase) + ": AneHudPanel not found in [NSApp windows]");
    if (!insp.visible)
        throw std::runtime_error(std::string(phase) + ": AneHudPanel is not visible");
    if (insp.app_active)
        throw std::runtime_error(std::string(phase) + ": background HUD unexpectedly activated NSApplication");
    if (insp.alpha != 0.0)
        throw std::runtime_error(std::string(phase) + ": background HUD panel alphaValue is non-zero");
    if (insp.width != kExpectedHudWidth || insp.height != kExpectedHudHeight) {
        char buf[160];
        std::snprintf(buf, sizeof(buf), "%s: unexpected HUD frame %.1f x %.1f (expected %.1f x %.1f)", phase, insp.width,
                      insp.height, kExpectedHudWidth, kExpectedHudHeight);
        throw std::runtime_error(buf);
    }
}

void verify_recorder_wait_for() {
    Recorder rec;
    const auto t0 = Clock::now();
    if (rec.wait_for(audio::live_tick_samples, t0 + std::chrono::milliseconds(1500), [] { return false; }) !=
        Recorder::Wake::stopped) {
        throw std::runtime_error("Recorder::wait_for on idle recorder did not return Wake::stopped");
    }
    if (ms_since(t0) >= 500.0)
        throw std::runtime_error("Recorder::wait_for on idle recorder blocked unexpectedly");

    std::atomic<bool> interrupted{false};
    std::thread interrupter([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
        interrupted.store(true, std::memory_order_release);
        rec.interrupt();
    });
    const auto wake = rec.wait_for(audio::live_tick_samples, Clock::now() + std::chrono::milliseconds(1500),
                                   [&] { return interrupted.load(std::memory_order_acquire); });
    interrupter.join();
    if (wake != Recorder::Wake::interrupted && wake != Recorder::Wake::stopped)
        throw std::runtime_error("Recorder::wait_for with interrupt() returned unexpected Wake");

    interrupted.store(true, std::memory_order_release);
    rec.interrupt();
    if (rec.wait_for(audio::live_tick_samples, Clock::now() + std::chrono::milliseconds(1500),
                     [&] { return interrupted.load(std::memory_order_acquire); }) != Recorder::Wake::interrupted) {
        throw std::runtime_error("Recorder::wait_for with interrupted()==true did not return Wake::interrupted");
    }
}

int run_e2e_hud(const std::string &model_dir, const std::string &wav_path, const std::string &vocab_path) {
    const std::vector<float> samples = read_wav(wav_path);
    if (samples.empty())
        throw std::runtime_error("WAV file has zero samples: " + wav_path);

    const auto transcriber = make_transcriber(Backend::cohere_coreml, model_dir, Precision::q4);
    if (!vocab_path.empty())
        transcriber->set_vocab(vocab_path);

    verify_recorder_wait_for();

    Hud hud(HudPresentation::background);
    std::string full_text;
    size_t ticks = 0;
    size_t word_commits = 0;
    HudInspection final_insp;
    std::exception_ptr worker_error;

    std::thread worker([&] {
        try {
            const LiveStream::TranscribeSpan transcribe = [&](const float *audio, size_t n, LiveStream::Pass) {
                return transcriber->words(audio, n, Language::detect);
            };

            // Pass 1: full live dictation session through LiveStream + real AppKit HUD updates.
            hud.set_session_active(true);
            hud.set(HudState::listening);
            assert_hud_geometry(inspect_hud_on_main(), "pass1_start");

            LiveStream stream;
            std::optional<HudSnapshot> shown;
            size_t prev_pos = 0;
            for (size_t pos = audio::live_tick_samples; pos <= samples.size();
                 pos = LiveStream::next_tick_sample(pos, pos)) {
                ++ticks;
                hud.set_level(detail::rms_unit_f32(samples.data() + prev_pos, pos - prev_pos));
                prev_pos = pos;

                const size_t off = std::min(stream.offset(), pos);
                const auto step = stream.step(samples.data() + off, pos - off, transcribe);
                const std::string emitted = step.text();
                if (!emitted.empty()) {
                    full_text += emitted;
                    word_commits += count_typed_words(emitted, word_commits);
                }

                auto snap = stream.hud_snapshot();
                if (!shown || !(*shown == snap)) {
                    HudUpdate upd;
                    upd.live = &snap;
                    hud.set_decidedness(snap.decidedness);
                    hud.set(HudState::listening, upd);
                    shown = std::move(snap);
                }
            }

            assert_hud_geometry(inspect_hud_on_main(), "pass1_live");

            const size_t off = std::min(stream.offset(), samples.size());
            const auto last = stream.finish_with(
                samples.data() + off, samples.size() - off,
                [&](const float *audio, size_t n, LiveStream::Pass) {
                    hud.set(HudState::finalizing);
                    return transcriber->words(audio, n, Language::detect);
                });
            if (!last.typed.empty()) {
                full_text += last.typed;
                word_commits += count_typed_words(last.typed, word_commits);
            }
            hud.set(HudState::committing);
            hud.set_session_active(false);
            final_insp = inspect_hud_on_main();
            assert_hud_geometry(final_insp, "pass1_committing");

            // Pass 2: mid-utterance cancel -> HudState::cancelled.
            LiveStream cancel_stream;
            hud.set_session_active(true);
            hud.set(HudState::listening);
            const size_t cancel_at = std::min(samples.size(), size_t(25) * audio::live_tick_samples);
            size_t cancel_prev = 0;
            std::optional<HudSnapshot> cancel_shown;
            for (size_t pos = audio::live_tick_samples; pos <= cancel_at;
                 pos = LiveStream::next_tick_sample(pos, pos)) {
                hud.set_level(detail::rms_unit_f32(samples.data() + cancel_prev, pos - cancel_prev));
                cancel_prev = pos;
                const size_t c_off = std::min(cancel_stream.offset(), pos);
                (void)cancel_stream.step(samples.data() + c_off, pos - c_off, transcribe);
                auto snap = cancel_stream.hud_snapshot();
                if (!cancel_shown || !(*cancel_shown == snap)) {
                    HudUpdate upd;
                    upd.live = &snap;
                    hud.set_decidedness(snap.decidedness);
                    hud.set(HudState::listening, upd);
                    cancel_shown = std::move(snap);
                }
            }
            hud.set(HudState::cancelled);
            hud.set_session_active(false);
            const HudInspection cancel_insp = inspect_hud_on_main();
            assert_hud_geometry(cancel_insp, "pass2_cancelled");
            if (!cancel_insp.has_cancelled_label)
                throw std::runtime_error("pass2_cancelled: HUD did not display 'Cancelled'");
        } catch (...) {
            worker_error = std::current_exception();
        }
        hud.stop();
    });

    hud.run();
    worker.join();
    if (worker_error)
        std::rethrow_exception(worker_error);

    const std::string trimmed_text(trim(full_text));
    std::printf("{\"ok\": true, \"hud_width\": %.1f, \"hud_height\": %.1f, \"text\": %s, \"ticks\": %zu, "
                "\"word_commits\": %zu}\n",
                final_insp.width, final_insp.height, json_escape(trimmed_text).c_str(), ticks, word_commits);
    return 0;
}

struct SyntheticTapCapture {
    // Owned exclusively by the tap CFRunLoop thread until the thread joins.
    CFMachPortRef tap = nullptr;
    CFRunLoopRef loop = nullptr;
    std::u16string expected_u16;
    std::u16string captured_u16;
    size_t key_down_count = 0;
    size_t key_up_count = 0;
    bool saw_nonzero_flags = false;
    bool saw_split_surrogate = false;
    std::atomic<bool> ready{false};
    std::atomic<bool> tap_created{false};
    WakeSignal ready_wake;
    WakeSignal done_wake;

    static CGEventRef on_event(CGEventTapProxy, CGEventType type, CGEventRef event, void *refcon) {
        auto *self = static_cast<SyntheticTapCapture *>(refcon);
        if (type == kCGEventTapDisabledByTimeout || type == kCGEventTapDisabledByUserInput) {
            if (self->tap)
                CGEventTapEnable(self->tap, true);
            return event;
        }
        if (type != kCGEventKeyDown && type != kCGEventKeyUp)
            return event;
        if (CGEventGetIntegerValueField(event, kCGEventSourceUserData) != int64_t(HotkeyFilter::kCarbonSig))
            return event; // Pass user keystrokes straight through untouched.

        if ((CGEventGetFlags(event) & HotkeyFilter::kRelevantModifiers) != 0)
            self->saw_nonzero_flags = true;

        if (type == kCGEventKeyDown) {
            ++self->key_down_count;
            const int64_t keycode = CGEventGetIntegerValueField(event, kCGKeyboardEventKeycode);
            UniChar buf[64]{};
            UniCharCount actual = 0;
            CGEventKeyboardGetUnicodeString(event, 64, &actual, buf);
            if (keycode == 36 && (actual == 0 || (actual == 1 && buf[0] == u'\r'))) {
                self->captured_u16.push_back(u'\n');
            } else if (actual > 0) {
                const bool starts_low = CFStringIsSurrogateLowCharacter(buf[0]);
                const bool ends_high = CFStringIsSurrogateHighCharacter(buf[actual - 1]);
                if (starts_low || ends_high)
                    self->saw_split_surrogate = true;
                self->captured_u16.append(reinterpret_cast<const char16_t *>(buf), static_cast<size_t>(actual));
            }
        } else {
            ++self->key_up_count;
            if (self->captured_u16 == self->expected_u16 && self->key_up_count >= self->key_down_count) {
                self->done_wake.signal();
                if (self->loop)
                    CFRunLoopStop(self->loop);
            }
        }
        return nullptr; // Swallow synthetic test keystrokes so nothing reaches the focused app.
    }
};

std::u16string utf8_to_u16(std::string_view utf8) {
    CFStringRef cf = CFStringCreateWithBytes(nullptr, reinterpret_cast<const UInt8 *>(utf8.data()),
                                             CFIndex(utf8.size()), kCFStringEncodingUTF8, false);
    if (!cf)
        return {};
    const CFIndex len = CFStringGetLength(cf);
    std::u16string out(static_cast<size_t>(len), u'\0');
    if (len > 0)
        CFStringGetCharacters(cf, CFRangeMake(0, len), reinterpret_cast<UniChar *>(out.data()));
    CFRelease(cf);
    return out;
}

std::string u16_to_utf8(std::u16string_view u16) {
    CFStringRef cf = CFStringCreateWithCharacters(nullptr, reinterpret_cast<const UniChar *>(u16.data()),
                                                  CFIndex(u16.size()));
    if (!cf)
        return {};
    const CFIndex max_bytes = CFStringGetMaximumSizeForEncoding(CFStringGetLength(cf), kCFStringEncodingUTF8) + 1;
    std::string out(static_cast<size_t>(max_bytes), '\0');
    CFIndex used = 0;
    const CFIndex ok = CFStringGetBytes(cf, CFRangeMake(0, CFStringGetLength(cf)), kCFStringEncodingUTF8, 0, false,
                                        reinterpret_cast<UInt8 *>(out.data()), max_bytes, &used);
    CFRelease(cf);
    if (ok <= 0)
        return {};
    out.resize(static_cast<size_t>(used));
    return out;
}

int run_accessibility_test() {
    if (!accessibility_trusted()) {
        std::puts("e2e-ui-harness: skipped (--accessibility): Accessibility permission not granted");
        return kSkippedReturnCode;
    }
    CFDictionaryRef session = CGSessionCopyCurrentDictionary();
    if (!session) {
        std::puts("e2e-ui-harness: skipped (--accessibility): no interactive WindowServer session");
        return kSkippedReturnCode;
    }
    const void *on_console = CFDictionaryGetValue(session, kCGSessionOnConsoleKey);
    const void *locked = CFDictionaryGetValue(session, CFSTR("CGSSessionScreenIsLocked"));
    const bool console_ok = (on_console == kCFBooleanTrue);
    const bool is_locked = (locked == kCFBooleanTrue);
    CFRelease(session);
    if (!console_ok || is_locked) {
        std::puts("e2e-ui-harness: skipped (--accessibility): desktop session is locked or headless");
        return kSkippedReturnCode;
    }

    // Intercept and swallow type_text()'s synthetic CGEvent keystrokes on a session-level CGEventTap so we verify
    // real Accessibility CGEventPost + UTF-16 chunking completely in the background: zero windows, zero Dock icon,
    // zero focus switch, and zero keystrokes leaked to the user's active application.
    const std::string payload = "Hello, Cohere — Café 🚀 line1\nline2";
    SyntheticTapCapture capture;
    capture.expected_u16 = utf8_to_u16(payload);

    std::atomic<CFRunLoopRef> tap_loop{nullptr};
    std::thread tap_thread([&] {
        const CGEventMask mask = CGEventMaskBit(kCGEventKeyDown) | CGEventMaskBit(kCGEventKeyUp);
        CFMachPortRef tap = CGEventTapCreate(kCGSessionEventTap, kCGHeadInsertEventTap, kCGEventTapOptionDefault, mask,
                                             &SyntheticTapCapture::on_event, &capture);
        if (!tap) {
            capture.ready_wake.signal();
            return;
        }
        CFRunLoopSourceRef source = CFMachPortCreateRunLoopSource(kCFAllocatorDefault, tap, 0);
        CFRunLoopRef loop = CFRunLoopGetCurrent();
        capture.tap = tap;
        capture.loop = loop;
        tap_loop.store(loop, std::memory_order_release);
        CFRunLoopAddSource(loop, source, kCFRunLoopCommonModes);
        CGEventTapEnable(tap, true);
        capture.tap_created.store(true, std::memory_order_release);

        CFRunLoopPerformBlock(loop, kCFRunLoopCommonModes, ^{
            capture.ready.store(true, std::memory_order_release);
            capture.ready_wake.signal();
        });
        CFRunLoopWakeUp(loop);
        CFRunLoopRun();

        CGEventTapEnable(tap, false);
        CFRunLoopRemoveSource(loop, source, kCFRunLoopCommonModes);
        CFMachPortInvalidate(tap);
        CFRelease(source);
        CFRelease(tap);
        capture.tap = nullptr;
        capture.loop = nullptr;
    });

    (void)capture.ready_wake.wait_until(Clock::now() + std::chrono::seconds(2));
    if (!capture.tap_created.load(std::memory_order_acquire) || !capture.ready.load(std::memory_order_acquire)) {
        if (CFRunLoopRef rl = tap_loop.load(std::memory_order_acquire))
            CFRunLoopStop(rl);
        tap_thread.join();
        std::puts("e2e-ui-harness: skipped (--accessibility): CGEventTapCreate unavailable in current session");
        return kSkippedReturnCode;
    }

    type_text(payload);
    (void)capture.done_wake.wait_until(Clock::now() + std::chrono::milliseconds(1500));
    if (CFRunLoopRef rl = tap_loop.load(std::memory_order_acquire))
        CFRunLoopStop(rl);
    tap_thread.join();

    if (capture.captured_u16 != capture.expected_u16 || capture.key_down_count == 0 ||
        capture.key_down_count != capture.key_up_count || capture.saw_nonzero_flags || capture.saw_split_surrogate) {
        std::fprintf(stderr,
                     "e2e-ui-harness: accessibility type_text mismatch (down=%zu up=%zu flags_bad=%d split_surr=%d):\n"
                     "  expected: %s\n  actual:   %s\n",
                     capture.key_down_count, capture.key_up_count, int(capture.saw_nonzero_flags),
                     int(capture.saw_split_surrogate), payload.c_str(), u16_to_utf8(capture.captured_u16).c_str());
        return 1;
    }
    std::puts("e2e-ui-harness: accessibility type_text passed (background tap, zero focus switch)");
    return 0;
}

void print_usage() {
    std::fputs("usage: e2e-ui-harness --model DIR --wav CLIP.wav [--vocab PATH]\n"
               "       e2e-ui-harness --accessibility\n",
               stderr);
}
} // namespace

int main(int argc, char **argv) {
    try {
        bool accessibility_mode = false;
        std::string model_dir;
        std::string wav_path;
        std::string vocab_path;

        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--accessibility") {
                accessibility_mode = true;
            } else if (arg == "--model" && i + 1 < argc) {
                model_dir = argv[++i];
            } else if (arg == "--wav" && i + 1 < argc) {
                wav_path = argv[++i];
            } else if (arg == "--vocab" && i + 1 < argc) {
                vocab_path = argv[++i];
            } else {
                print_usage();
                return 2;
            }
        }

        if (accessibility_mode) {
            if (!model_dir.empty() || !wav_path.empty() || !vocab_path.empty()) {
                print_usage();
                return 2;
            }
            return run_accessibility_test();
        }

        if (model_dir.empty() || wav_path.empty()) {
            print_usage();
            return 2;
        }
        return run_e2e_hud(model_dir, wav_path, vocab_path);
    } catch (const std::exception &e) {
        std::fprintf(stderr, "e2e-ui-harness error: %s\n", e.what());
        return 1;
    }
}
