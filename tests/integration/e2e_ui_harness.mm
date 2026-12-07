#include "asr/transcriber.hpp"
#include "core/audio_constants.hpp"
#include "core/audio_io.hpp"
#include "core/stream.hpp"
#include "core/types.hpp"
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
    std::string out = "\"";
    for (const char c : s) {
        switch (c) {
        case '"':
            out += "\\\"";
            break;
        case '\\':
            out += "\\\\";
            break;
        case '\n':
            out += "\\n";
            break;
        case '\r':
            out += "\\r";
            break;
        case '\t':
            out += "\\t";
            break;
        default:
            if (static_cast<unsigned char>(c) < 0x20) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned char>(c));
                out += buf;
            } else {
                out += c;
            }
            break;
        }
    }
    out += '"';
    return out;
}

float rms_of(const float *samples, size_t count) {
    if (!samples || count == 0)
        return 0.f;
    double sum_sq = 0.0;
    for (size_t i = 0; i < count; ++i) {
        const double s = samples[i];
        sum_sq += s * s;
    }
    return float(std::sqrt(sum_sq / double(count)));
}

size_t count_words(const std::string &text, size_t before) {
    const size_t words = split_words(text).size();
    return words - (words > 0 && before > 0 && text.front() != ' ' ? 1 : 0);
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
    double width = 0.0;
    double height = 0.0;
    bool has_cancelled_label = false;
};

HudInspection inspect_hud_on_main() {
    HudInspection out;
    HudInspection *out_ptr = &out;
    dispatch_sync(dispatch_get_main_queue(), ^{
        @autoreleasepool {
            for (NSWindow *win in [NSApp windows]) {
                if ([NSStringFromClass([win class]) isEqualToString:@"AneHudPanel"]) {
                    out_ptr->found_panel = true;
                    out_ptr->visible = win.isVisible == YES;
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

    namespace fs = std::filesystem;
    const fs::path root(model_dir);
    std::error_code ec;
    const bool has_q4 = fs::is_directory(root / "coreml_q4" / "encoder.mlmodelc", ec) ||
                        fs::is_directory(root / "coreml_q4" / "encoder_t112.mlmodelc", ec);
    const bool has_q8 = fs::is_directory(root / "coreml_q8" / "encoder.mlmodelc", ec) ||
                        fs::is_directory(root / "coreml_q8" / "encoder_t112.mlmodelc", ec);
    const auto transcriber = has_q4   ? make_transcriber(Backend::parakeet_coreml, model_dir, Precision::q4)
                             : has_q8 ? make_transcriber(Backend::parakeet_coreml, model_dir, Precision::q8)
                                      : make_transcriber(Backend::parakeet_ane, model_dir, Precision::q8);
    if (!vocab_path.empty())
        transcriber->set_vocab(vocab_path);

    verify_recorder_wait_for();

    Hud hud;
    std::string full_text;
    size_t ticks = 0;
    size_t word_commits = 0;
    HudInspection final_insp;
    std::exception_ptr worker_error;

    std::thread worker([&] {
        try {
            const LiveStream::Transcribe transcribe = [&](const std::vector<float> &audio, LiveStream::Pass) {
                return transcriber->words(audio, Language::detect);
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
                hud.set_level(rms_of(samples.data() + prev_pos, pos - prev_pos));
                prev_pos = pos;

                const size_t off = std::min(stream.offset(), pos);
                const auto step = stream.step(samples.data() + off, pos - off, transcribe);
                const std::string emitted = step.text();
                if (!emitted.empty()) {
                    full_text += emitted;
                    word_commits += count_words(emitted, word_commits);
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
                [&](const std::vector<float> &audio, LiveStream::Pass) {
                    hud.set(HudState::finalizing);
                    return transcriber->words(audio, Language::detect);
                });
            if (!last.typed.empty()) {
                full_text += last.typed;
                word_commits += count_words(last.typed, word_commits);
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
                hud.set_level(rms_of(samples.data() + cancel_prev, pos - cancel_prev));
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

void pump_appkit(double max_seconds, BOOL (^stop_when)(void)) {
    NSDate *deadline = [NSDate dateWithTimeIntervalSinceNow:max_seconds];
    for (;;) {
        if (stop_when && stop_when())
            return;
        NSDate *now = [NSDate date];
        if ([now compare:deadline] != NSOrderedAscending)
            return;
        NSDate *slice_end = [now dateByAddingTimeInterval:0.02];
        if ([slice_end compare:deadline] == NSOrderedDescending)
            slice_end = deadline;
        while (NSEvent *event = [NSApp nextEventMatchingMask:NSEventMaskAny
                                                  untilDate:slice_end
                                                     inMode:NSDefaultRunLoopMode
                                                    dequeue:YES]) {
            [NSApp sendEvent:event];
            slice_end = [NSDate date];
        }
        [NSApp updateWindows];
    }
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

    @autoreleasepool {
        NSApplication *app = [NSApplication sharedApplication];
        [app setActivationPolicy:NSApplicationActivationPolicyRegular];
        [app finishLaunching];

        NSRunningApplication *prev_app = [[NSWorkspace sharedWorkspace] frontmostApplication];

        const NSRect frame = NSMakeRect(-10000.0, -10000.0, 400.0, 120.0);
        NSWindow *window = [[NSWindow alloc] initWithContentRect:frame
                                                       styleMask:NSWindowStyleMaskTitled
                                                         backing:NSBackingStoreBuffered
                                                           defer:NO];
        window.releasedWhenClosed = NO;

        NSTextView *text_view = [[NSTextView alloc] initWithFrame:NSMakeRect(0.0, 0.0, 400.0, 120.0)];
        text_view.editable = YES;
        text_view.selectable = YES;
        text_view.automaticQuoteSubstitutionEnabled = NO;
        text_view.automaticDashSubstitutionEnabled = NO;
        text_view.automaticTextReplacementEnabled = NO;
        text_view.automaticSpellingCorrectionEnabled = NO;
        window.contentView = text_view;

        [window makeKeyAndOrderFront:nil];
        [window makeFirstResponder:text_view];
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        [app activateIgnoringOtherApps:YES];
#pragma clang diagnostic pop

        pump_appkit(0.5, ^BOOL {
            return app.isActive && window.isKeyWindow;
        });

        if (!(app.isActive && window.isKeyWindow)) {
            [window orderOut:nil];
            [window close];
            if (prev_app && ![prev_app isEqual:[NSRunningApplication currentApplication]])
                [prev_app activateWithOptions:0];
            std::printf("e2e-ui-harness: skipped (--accessibility): background process denied key focus "
                        "(active=%d key=%d)\n",
                        int(app.isActive), int(window.isKeyWindow));
            std::fflush(stdout);
            return kSkippedReturnCode;
        }

        const std::string payload = "Hello, Parakeet — Café 🚀 line1\nline2";
        type_text(payload);

        NSString *expected = @"Hello, Parakeet — Café 🚀 line1\nline2";
        pump_appkit(1.5, ^BOOL {
            return [text_view.string isEqualToString:expected];
        });

        NSString *actual = [text_view.string copy];
        const BOOL was_active = app.isActive;
        const BOOL was_key = window.isKeyWindow;
        [window orderOut:nil];
        [window close];
        if (prev_app && ![prev_app isEqual:[NSRunningApplication currentApplication]])
            [prev_app activateWithOptions:0];

        if (![actual isEqualToString:expected]) {
            std::fprintf(stderr,
                         "e2e-ui-harness: accessibility type_text mismatch (active=%d key=%d):\n"
                         "  expected: %s\n  actual:   %s\n",
                         int(was_active), int(was_key), expected.UTF8String, actual ? actual.UTF8String : "(null)");
            return 1;
        }
        std::puts("e2e-ui-harness: accessibility type_text passed");
        return 0;
    }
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
