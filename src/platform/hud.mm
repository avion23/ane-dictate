#include "platform/hud.hpp"
#include "core/audio_constants.hpp"
#include "core/utf8.hpp"

#import <AppKit/AppKit.h>
#import <QuartzCore/QuartzCore.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

@interface AneHudPanel : NSPanel
@end

@implementation AneHudPanel
- (BOOL)canBecomeKeyWindow {
    return NO;
}
- (BOOL)canBecomeMainWindow {
    return NO;
}
@end

@interface AneHudContentView : NSView
@property(nonatomic, copy) void (^onAppearanceChange)(void);
@end

@implementation AneHudContentView
- (void)viewDidChangeEffectiveAppearance {
    [super viewDidChangeEffectiveAppearance];
    if (self.onAppearanceChange)
        self.onAppearanceChange();
}
@end

namespace dictate {
namespace {
// Invariant zero-layout-shift geometry: the capsule, its status zone, and its one text row never move or resize.
constexpr CGFloat pill_width = 300.0;
constexpr CGFloat pill_height = 38.0;
constexpr CGFloat pill_radius = 19.0;
constexpr CGFloat status_x = 30.5;    // center of the status zone (bars span x = 17 .. 44)
constexpr CGFloat text_x = 56.0;
constexpr CGFloat text_width = 228.0; // 56 .. 284 -> 16 pt right pad
constexpr CGFloat fade_width = 18.0;
// The one 13 pt line, 10 pt above and below.
constexpr CGFloat primary_y = 10.0;
constexpr CGFloat primary_height = 18.0;
constexpr size_t bar_count = 5;
constexpr CGFloat bar_min = 4.0, bar_span = 18.0;                 // bar heights 4 .. 22 pt -> 8 pt above and below
constexpr float speech_gate_rms = float(audio::speech_gate_rms); // the gate of is_silent() (-60.0 dBFS)
constexpr float clip_rms = 0.70f;
constexpr float decided_high = 0.85f, decided_low = 0.55f; // shared by the bars and the pending words
constexpr uint64_t meter_frame_ns = 16ULL * 1000ULL * 1000ULL; // 60 Hz main-queue waveform refresh while listening

BOOL is_dark_appearance(NSAppearance *appearance) {
    if (!appearance)
        return YES;
    NSAppearanceName best =
        [appearance bestMatchFromAppearancesWithNames:@[NSAppearanceNameDarkAqua, NSAppearanceNameAqua]];
    return [best isEqualToString:NSAppearanceNameDarkAqua];
}

NSString *utf8_string(const std::string &s) {
    if (s.empty())
        return nil;
    NSString *ns = [[NSString alloc] initWithBytes:s.data() length:s.size() encoding:NSUTF8StringEncoding];
    if (ns)
        return ns;
    const std::string clean = strip_ill_formed_utf8(s);
    if (clean.empty())
        return nil;
    return [[NSString alloc] initWithBytes:clean.data() length:clean.size() encoding:NSUTF8StringEncoding];
}

NSColor *adaptive_color(CGFloat dr, CGFloat dg, CGFloat db, CGFloat lr, CGFloat lg, CGFloat lb) {
    return [NSColor colorWithName:nil
                  dynamicProvider:^NSColor *(NSAppearance *appearance) {
                      return is_dark_appearance(appearance) ? [NSColor colorWithSRGBRed:dr green:dg blue:db alpha:1.0]
                                                            : [NSColor colorWithSRGBRed:lr green:lg blue:lb alpha:1.0];
                  }];
}
NSColor *make_amber_color() { return adaptive_color(1.00, 0.78, 0.28, 0.54, 0.35, 0.00); }
NSColor *make_coral_color() { return adaptive_color(1.00, 0.56, 0.38, 0.72, 0.25, 0.05); }

enum class Certainty : uint8_t { high, medium, low };
constexpr Certainty certainty(float value) noexcept {
    // Written so that NaN counts as low.
    return value >= decided_high ? Certainty::high : value >= decided_low ? Certainty::medium : Certainty::low;
}

NSAttributedString *styled(NSString *text, NSFont *font, NSColor *color) {
    return [[NSAttributedString alloc] initWithString:text
                                           attributes:@{NSFontAttributeName : font, NSForegroundColorAttributeName : color}];
}

// An attributed string carries its own line breaking: without this a label wraps by word and drops what does not fit.
NSAttributedString *truncating_tail(NSAttributedString *text) {
    NSMutableParagraphStyle *style = [[NSMutableParagraphStyle alloc] init];
    style.lineBreakMode = NSLineBreakByTruncatingTail;
    NSMutableAttributedString *line = [text mutableCopy];
    [line addAttribute:NSParagraphStyleAttributeName value:style range:NSMakeRange(0, line.length)];
    return line;
}

// What the text row shows. Copied into the main-thread block of every update.
struct Content {
    std::vector<HudWord> words;
    std::string message; // error text
    bool settling_tail = false;
};
} // namespace

struct Hud::State : std::enable_shared_from_this<Hud::State> {
    AneHudPanel *panel = nil;
    AneHudContentView *content = nil;
    CAGradientLayer *rim_gradient = nil; // macOS < 26 specular border (or high-contrast ring)
    CAShapeLayer *rim_mask = nil;
    std::array<CALayer *, bar_count> bars{};
    NSImageView *icon = nil;
    NSProgressIndicator *spinner = nil;
    NSView *live_group = nil; // the row shown while listening and finalizing
    NSView *clip_container = nil;
    CAGradientLayer *fade_mask = nil;
    NSTextField *label = nil; // the live words
    NSTextField *status_label = nil; // the one centered line of the closing states
    NSScreen *locked_screen = nil;
    NSColor *amber = nil;
    NSColor *coral = nil;
    NSFont *live_font = nil;
    id<NSObject> activity = nil;
    id<NSObject> display_observer = nil;
    id<NSObject> screen_observer = nil;
    id<NSObject> sleep_observer = nil;
    std::function<void()> on_sleep;
    dispatch_source_t meter_timer = nil;
    bool meter_running = false; // main thread only
    bool reduce_motion = false; // main thread only, refreshed via NSWorkspace observer
    bool high_contrast = false; // main thread only, refreshed via NSWorkspace observer

    HudState current_state = HudState::hidden;
    HudPresentation presentation = HudPresentation::onscreen;
    float env = 0.f;
    float idle_phase = 0.f;
    std::array<float, 3> hist{0.f, 0.f, 0.f};
    bool using_glass = false;

    alignas(128) std::atomic<bool> closed{false};
    std::atomic<bool> stopped{false};
    std::atomic<HudState> state_mirror_{HudState::hidden};
    std::atomic<uint64_t> generation{0};
    std::atomic<float> decidedness{1.f};
    // RT AudioQueue set_level() hot atomics isolated on a distinct 128 B Apple Silicon cache line.
    alignas(128) std::atomic<float> latest_rms{0.f};
    std::atomic<float> peak_rms_since_draw{0.f};

    void refresh_accessibility_options() {
        NSWorkspace *ws = [NSWorkspace sharedWorkspace];
        reduce_motion = ws.accessibilityDisplayShouldReduceMotion == YES;
        high_contrast = (ws.accessibilityDisplayShouldIncreaseContrast == YES) ||
                        (ws.accessibilityDisplayShouldReduceTransparency == YES);
    }

    void set_meter_running(bool want) {
        if (!meter_timer || meter_running == want)
            return;
        if (want)
            dispatch_resume(meter_timer);
        else
            dispatch_suspend(meter_timer);
        meter_running = want;
    }

    void update_rim(BOOL dark) {
        if (using_glass || !rim_gradient || !rim_mask)
            return;
        const CGRect bounds = CGRectMake(0, 0, pill_width, pill_height);
        rim_gradient.frame = bounds;
        rim_mask.frame = bounds;
        const CGPathRef path = CGPathCreateWithRoundedRect(CGRectInset(bounds, 0.5, 0.5), pill_radius - 0.5,
                                                           pill_radius - 0.5, nullptr);
        rim_mask.path = path;
        CGPathRelease(path);
        rim_mask.lineWidth = high_contrast ? 1.0 : 0.75;
        if (high_contrast) {
            CGColorRef sep = [[NSColor separatorColor] colorWithAlphaComponent:0.85].CGColor;
            rim_gradient.colors = @[ (__bridge id)sep, (__bridge id)sep, (__bridge id)sep ];
        } else if (dark) {
            rim_gradient.colors = @[
                (__bridge id)[NSColor colorWithWhite:1.0 alpha:0.28].CGColor,
                (__bridge id)[NSColor colorWithWhite:1.0 alpha:0.09].CGColor,
                (__bridge id)[NSColor colorWithWhite:1.0 alpha:0.03].CGColor,
            ];
        } else {
            rim_gradient.colors = @[
                (__bridge id)[NSColor colorWithWhite:1.0 alpha:0.78].CGColor,
                (__bridge id)[NSColor colorWithWhite:0.0 alpha:0.07].CGColor,
                (__bridge id)[NSColor colorWithWhite:0.0 alpha:0.14].CGColor,
            ];
        }
    }

    void refresh_appearance() {
        if (closed.load() || !panel)
            return;
        refresh_accessibility_options();
        [panel.effectiveAppearance performAsCurrentDrawingAppearance:^{
            update_rim(is_dark_appearance(panel.effectiveAppearance));
            if (current_state == HudState::listening)
                apply_level(latest_rms.load(std::memory_order_relaxed));
        }];
    }

    void set_bars_opacity(float opacity) {
        for (CALayer *bar : bars)
            bar.opacity = opacity;
    }

    void reset_bars() {
        env = 0.f;
        idle_phase = 0.f;
        hist = {0.f, 0.f, 0.f};
        [CATransaction begin];
        [CATransaction setDisableActions:YES];
        for (CALayer *bar : bars)
            bar.bounds = CGRectMake(0, 0, 3.0, bar_min);
        [CATransaction commit];
    }

    void apply_level(float rms) {
        if (closed.load() || !panel || current_state != HudState::listening)
            return;
        if (!std::isfinite(rms) || rms < 0.f)
            rms = 0.f;

        const float db = 20.f * std::log10(std::max(rms, 1e-5f));
        const bool active = rms >= speech_gate_rms;

        std::array<CGFloat, bar_count> heights{};
        if (active) {
            const float u = std::pow(std::clamp((db + 60.0f) / 48.0f, 0.f, 1.f), 0.78f); // -60 .. -12 dBFS
            env = (u > env) ? (0.52f * u + 0.48f * env) : (0.18f * u + 0.82f * env);
            hist = {env, hist[0], hist[1]};
            heights = {
                bar_min + bar_span * (0.46 * (0.45 * hist[1] + 0.55 * hist[2])),
                bar_min + bar_span * (0.76 * (0.65 * hist[0] + 0.35 * hist[1])),
                bar_min + bar_span * (1.00 * hist[0]),
                bar_min + bar_span * (0.76 * (0.65 * hist[0] + 0.35 * hist[1])),
                bar_min + bar_span * (0.46 * (0.45 * hist[1] + 0.55 * hist[2])),
            };
        } else {
            env *= 0.84f;
            hist = {env, hist[0], hist[1]};
            idle_phase += 0.06f;
            if (idle_phase > float(2.0 * M_PI))
                idle_phase -= float(2.0 * M_PI);
            if (reduce_motion) {
                heights = {4.5, 7.0, 10.0, 7.0, 4.5};
            } else {
                for (size_t i = 0; i < bar_count; ++i) {
                    const float wave = 0.5f + 0.5f * std::sin(idle_phase - float(i) * 0.55f);
                    const float base = (i == 2) ? 7.0f : ((i == 1 || i == 3) ? 5.5f : 4.2f);
                    heights[i] = std::max<CGFloat>(base + 3.4f * wave, bar_min + bar_span * env * 0.5);
                }
            }
        }

        [panel.effectiveAppearance performAsCurrentDrawingAppearance:^{
            [CATransaction begin];
            [CATransaction setDisableActions:YES];
            // Height is the microphone level; the tint of speech is how decided the model is about what it hears.
            NSColor *decided = nil;
            switch (certainty(decidedness.load(std::memory_order_relaxed))) {
            case Certainty::high:
                decided = [NSColor systemGreenColor];
                break;
            case Certainty::medium:
                decided = amber;
                break;
            case Certainty::low:
                decided = coral;
                break;
            }
            CGColorRef idle_color = [[NSColor secondaryLabelColor] colorWithAlphaComponent:0.68].CGColor;
            CGColorRef live_color = [decided colorWithAlphaComponent:0.95].CGColor;
            CGColorRef clip_color = [NSColor systemRedColor].CGColor;
            for (size_t i = 0; i < bar_count; ++i) {
                bars[i].bounds = CGRectMake(0, 0, 3.0, heights[i]);
                if (!active)
                    bars[i].backgroundColor = idle_color;
                else if (i == 2 && rms > clip_rms)
                    bars[i].backgroundColor = clip_color;
                else
                    bars[i].backgroundColor = live_color;
            }
            [CATransaction commit];
        }];
    }

    NSPoint origin_for_pill() {
        if (presentation == HudPresentation::background)
            return NSMakePoint(-10000.0, -10000.0);
        NSArray<NSScreen *> *screens = [NSScreen screens];
        // Re-validate cached screen in case an external display disconnected or slept.
        if (locked_screen && ![screens containsObject:locked_screen])
            locked_screen = nil;
        if (!locked_screen) {
            const NSPoint mouse = [NSEvent mouseLocation];
            for (NSScreen *s in screens) {
                if (NSPointInRect(mouse, s.frame)) {
                    locked_screen = s;
                    break;
                }
            }
            if (!locked_screen)
                locked_screen = [NSScreen mainScreen];
        }
        if (!locked_screen)
            return NSZeroPoint;
        const NSRect vis = locked_screen.visibleFrame;
        CGFloat safe_top = vis.origin.y + vis.size.height;
        if (@available(macOS 12.0, *)) {
            const CGFloat notch_bottom =
                locked_screen.frame.origin.y + locked_screen.frame.size.height - locked_screen.safeAreaInsets.top;
            safe_top = std::min(safe_top, notch_bottom);
        }
        const CGFloat x = std::floor(vis.origin.x + (vis.size.width - pill_width) * 0.5);
        const CGFloat y = std::floor(safe_top - pill_height - 14.0);
        return NSMakePoint(x, y);
    }

    void reanchor_screen() {
        if (closed.load() || !panel)
            return;
        NSArray<NSScreen *> *screens = [NSScreen screens];
        if (locked_screen && ![screens containsObject:locked_screen])
            locked_screen = nil;
        if (current_state != HudState::hidden)
            [panel setFrameOrigin:origin_for_pill()];
    }

    // The live words: the line fits, or is pinned to its right edge with the older words dissolving on the left (no "..." snapping).
    void update_primary(NSAttributedString *attr_text) {
        label.attributedStringValue = attr_text;
        const CGFloat measured = std::ceil([label sizeThatFits:NSMakeSize(10000.0, primary_height)].width);
        if (measured <= text_width) {
            clip_container.layer.mask = nil;
            label.frame = NSMakeRect(0.0, 0.0, text_width, primary_height);
        } else {
            label.frame = NSMakeRect(text_width - measured, 0.0, measured, primary_height);
            fade_mask.frame = CGRectMake(0.0, 0.0, text_width, primary_height);
            clip_container.layer.mask = fade_mask;
        }
    }

    NSAttributedString *primary_line(HudState state, const Content &payload) {
        NSFont *font = live_font;
        if (state == HudState::finalizing)
            return styled(@"Finishing…", font, [NSColor secondaryLabelColor]);
        NSMutableAttributedString *line = [[NSMutableAttributedString alloc] init];
        size_t last_pending = payload.words.size();
        if (payload.settling_tail)
            for (size_t i = 0; i < payload.words.size(); ++i)
                if (payload.words[i].pending && !payload.words[i].text.empty())
                    last_pending = i;
        for (size_t i = 0; i < payload.words.size(); ++i) {
            const HudWord &word = payload.words[i];
            NSString *text = utf8_string(word.text);
            if (!text)
                continue;
            if (line.length)
                [line appendAttributedString:styled(@" ", font, [NSColor secondaryLabelColor])];
            NSColor *color = [NSColor secondaryLabelColor]; // typed: muted
            if (word.pending) {
                switch (certainty(word.confidence)) {
                case Certainty::high:
                    color = [NSColor labelColor];
                    break;
                case Certainty::medium:
                    color = amber;
                    break;
                case Certainty::low:
                    color = coral;
                    break;
                }
            }
            NSMutableDictionary *attributes =
                [@{NSFontAttributeName : font, NSForegroundColorAttributeName : color} mutableCopy];
            if (i == last_pending) {
                // The word still being settled: it may yet change.
                attributes[NSUnderlineStyleAttributeName] = @(NSUnderlineStyleSingle);
                attributes[NSUnderlineColorAttributeName] = [NSColor controlAccentColor];
            }
            [line appendAttributedString:[[NSAttributedString alloc] initWithString:text attributes:attributes]];
        }
        if (!line.length)
            return styled(@"Listening", font, [NSColor secondaryLabelColor]);
        if (last_pending < payload.words.size())
            [line appendAttributedString:styled(@" ·", font, [NSColor controlAccentColor])];
        return line;
    }

    void reveal_spinner(uint64_t gen) {
        if (closed.load() || !panel || generation.load() != gen || current_state != HudState::finalizing)
            return;
        icon.hidden = YES;
        set_bars_opacity(0.0f); // the spinner takes their place
        spinner.hidden = NO;
        [spinner startAnimation:nil];
    }

    void apply_hide(uint64_t gen) {
        if (gen != generation.load(std::memory_order_acquire))
            return;
        const bool was_visible = current_state != HudState::hidden;
        current_state = HudState::hidden;
        state_mirror_.store(HudState::hidden, std::memory_order_release);
        set_meter_running(false);
        [spinner stopAnimation:nil];
        spinner.hidden = YES;
        locked_screen = nil;
        if (!was_visible)
            return; // already hidden: never shift panel.frame upward on redundant ABORT while idle
        const NSRect cur_frame = panel.frame;
        const NSRect exit_frame = reduce_motion ? cur_frame : NSOffsetRect(cur_frame, 0.0, 2.0);
        auto self = shared_from_this();
        [NSAnimationContext runAnimationGroup:^(NSAnimationContext *ctx) {
            ctx.duration = reduce_motion ? 0.0 : 0.09;
            ctx.timingFunction = [CAMediaTimingFunction functionWithControlPoints:0.4f :0.0f :1.0f :1.0f];
            self->panel.animator.alphaValue = 0.0;
            if (!reduce_motion)
                [self->panel.animator setFrame:exit_frame display:NO];
        }
            completionHandler:^{
                if (!self->closed.load() && self->generation.load() == gen) {
                    [self->panel orderOut:nil];
                    self->reset_bars();
                }
            }];
    }

    void update_status_zone(HudState next, uint64_t gen, bool state_changed, NSString *status) {
        [CATransaction begin];
        [CATransaction setAnimationDuration:(reduce_motion ? 0.0 : 0.10)];
        switch (next) {
        case HudState::hidden:
            break;
        case HudState::listening:
            set_bars_opacity(1.0f);
            icon.hidden = YES;
            [spinner stopAnimation:nil];
            spinner.hidden = YES;
            break;
        case HudState::finalizing: {
            // Keep bars softly visible for 100 ms before revealing spinner so fast finishes don't flicker.
            set_bars_opacity(0.55f);
            icon.hidden = YES;
            auto self = shared_from_this();
            dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 100LL * NSEC_PER_MSEC), dispatch_get_main_queue(), ^{
                @autoreleasepool {
                    self->reveal_spinner(gen);
                }
            });
            break;
        }
        case HudState::committing:
        case HudState::cancelled:
        case HudState::error: {
            set_bars_opacity(0.0f);
            [spinner stopAnimation:nil];
            spinner.hidden = YES;
            NSString *sym = next == HudState::committing ? @"checkmark.circle.fill"
                            : next == HudState::error    ? @"exclamationmark.triangle.fill"
                                                         : @"xmark.circle.fill";
            NSImage *img = [NSImage imageWithSystemSymbolName:sym accessibilityDescription:status];
            if (img) {
                NSImageSymbolConfiguration *cfg =
                    [NSImageSymbolConfiguration configurationWithPointSize:15.5 weight:NSFontWeightSemibold];
                icon.image = [img imageWithSymbolConfiguration:cfg];
                icon.contentTintColor = next == HudState::committing ? [NSColor systemGreenColor]
                                        : next == HudState::error    ? [NSColor systemOrangeColor]
                                                                     : [NSColor secondaryLabelColor];
                icon.hidden = NO;
                if (next == HudState::committing && state_changed && !reduce_motion && icon.layer) {
                    CABasicAnimation *pop = [CABasicAnimation animationWithKeyPath:@"transform.scale"];
                    pop.fromValue = @0.80;
                    pop.toValue = @1.0;
                    pop.duration = 0.14;
                    pop.timingFunction =
                        [CAMediaTimingFunction functionWithControlPoints:0.22f :1.18f :0.36f :1.0f];
                    [icon.layer addAnimation:pop forKey:@"pop"];
                }
            } else {
                icon.hidden = YES;
            }
            break;
        }
        }
        [CATransaction commit];
    }

    void present_panel(bool was_visible) {
        if (presentation == HudPresentation::background) {
            const NSPoint origin = origin_for_pill();
            [panel setFrame:NSMakeRect(origin.x, origin.y, pill_width, pill_height) display:NO];
            panel.alphaValue = 0.0;
            if (!was_visible)
                [panel orderBack:nil];
            return;
        }
        if (was_visible) {
            [panel orderFrontRegardless];
            return;
        }
        const NSPoint origin = origin_for_pill();
        const NSRect target_frame = NSMakeRect(origin.x, origin.y, pill_width, pill_height);
        const NSRect start_frame = reduce_motion ? target_frame : NSOffsetRect(target_frame, 0.0, 2.0);
        const BOOL interrupting_hide = panel.isVisible && panel.alphaValue > 0.02;
        if (!interrupting_hide) {
            [panel setFrame:start_frame display:YES];
            panel.alphaValue = reduce_motion ? 1.0 : 0.55;
        }
        [panel orderFrontRegardless];
        [panel invalidateShadow];
        [NSAnimationContext runAnimationGroup:^(NSAnimationContext *ctx) {
            ctx.duration = reduce_motion ? 0.0 : 0.07;
            ctx.timingFunction = [CAMediaTimingFunction functionWithControlPoints:0.22f :1.0f :0.36f :1.0f];
            panel.animator.alphaValue = 1.0;
            if (!reduce_motion)
                [panel.animator setFrame:target_frame display:YES];
        }];
    }

    void post_accessibility_update(HudState next, bool live, NSString *status) {
        NSString *ax_val = live ? label.stringValue : status;
        [panel setAccessibilityValue:(ax_val ? ax_val : @"")];
        if (presentation == HudPresentation::background)
            return;
        if (next == HudState::error && status.length > 0) {
            NSDictionary *info = @{
                NSAccessibilityAnnouncementKey : status,
                NSAccessibilityPriorityKey : @(NSAccessibilityPriorityHigh),
            };
            NSAccessibilityPostNotificationWithUserInfo(NSApp, NSAccessibilityAnnouncementRequestedNotification, info);
        }
    }

    void apply(HudState next, uint64_t gen, const Content &payload) {
        if (closed.load() || !panel)
            return;
        if (next == HudState::listening && gen != generation.load(std::memory_order_acquire))
            return;
        if (next == HudState::hidden) {
            apply_hide(gen);
            return;
        }

        const bool was_visible = current_state != HudState::hidden;
        const bool state_changed = next != current_state;
        if (!was_visible && next == HudState::listening) {
            // Fresh session entrance: clear residual screen/bar state while preserving early RT RMS samples.
            refresh_accessibility_options();
            locked_screen = nil;
            reset_bars();
        }
        current_state = next;
        if (gen == generation.load(std::memory_order_acquire))
            state_mirror_.store(next, std::memory_order_release);
        set_meter_running(next == HudState::listening);

        // Exhaustive dispatch over HudState (zero catch-alls).
        bool live = false;
        NSString *status = nil;
        NSColor *status_color = [NSColor labelColor];
        switch (next) {
        case HudState::hidden:
            return;
        case HudState::listening:
        case HudState::finalizing:
            live = true;
            break;
        case HudState::committing:
            status = @"Done";
            break;
        case HudState::cancelled:
            status = @"Cancelled";
            status_color = [NSColor secondaryLabelColor];
            break;
        case HudState::error: {
            NSString *message = utf8_string(payload.message);
            status = message ? message : @"Error";
            break;
        }
        }

        [panel.effectiveAppearance performAsCurrentDrawingAppearance:^{
            if (!was_visible)
                update_rim(is_dark_appearance(panel.effectiveAppearance));
            if (live) {
                update_primary(primary_line(next, payload));
            } else {
                status_label.attributedStringValue = truncating_tail(styled(status, live_font, status_color));
            }
            if (state_changed) {
                [NSAnimationContext runAnimationGroup:^(NSAnimationContext *ctx) {
                    ctx.duration = (reduce_motion || !was_visible) ? 0.0 : 0.12;
                    ctx.timingFunction = [CAMediaTimingFunction functionWithControlPoints:0.22f :1.0f :0.36f :1.0f];
                    live_group.animator.alphaValue = live ? 1.0 : 0.0;
                    status_label.animator.alphaValue = live ? 0.0 : 1.0;
                }];
            }
            update_status_zone(next, gen, state_changed, status);
        }];

        present_panel(was_visible);
        if (state_changed)
            post_accessibility_update(next, live, status);
        if (next == HudState::listening)
            apply_level(latest_rms.load(std::memory_order_relaxed));
    }

    void install_backdrop(AneHudPanel *target_panel, AneHudContentView *target_content, NSRect frame) {
#if defined(__MAC_26_0) && __MAC_OS_X_VERSION_MAX_ALLOWED >= __MAC_26_0
        if (@available(macOS 26.0, *)) {
            NSGlassEffectView *glass = [[NSGlassEffectView alloc] initWithFrame:frame];
            glass.style = NSGlassEffectViewStyleRegular;
            glass.cornerRadius = pill_radius;
            glass.wantsLayer = YES;
            glass.contentView = target_content;
            target_panel.contentView = glass;
            using_glass = true;
            return;
        }
#endif
        NSVisualEffectView *bg = [[NSVisualEffectView alloc] initWithFrame:frame];
        bg.material = NSVisualEffectMaterialHUDWindow;
        bg.blendingMode = NSVisualEffectBlendingModeBehindWindow;
        bg.state = NSVisualEffectStateActive;
        bg.wantsLayer = YES;
        bg.layer.cornerRadius = pill_radius;
        bg.layer.cornerCurve = kCACornerCurveContinuous;
        bg.layer.masksToBounds = YES;
        [bg addSubview:target_content];

        CAGradientLayer *rim = [CAGradientLayer layer];
        rim.startPoint = CGPointMake(0.5, 1.0);
        rim.endPoint = CGPointMake(0.5, 0.0);
        rim.locations = @[@0.0, @0.45, @1.0];
        CAShapeLayer *mask = [CAShapeLayer layer];
        mask.lineWidth = 0.75;
        mask.fillColor = [NSColor clearColor].CGColor;
        mask.strokeColor = [NSColor whiteColor].CGColor;
        rim.mask = mask;
        [bg.layer addSublayer:rim];

        target_panel.contentView = bg;
        rim_gradient = rim;
        rim_mask = mask;
        using_glass = false;
    }

    void init_panel_and_views() {
        const std::weak_ptr<State> weak_state = weak_from_this();
        const NSRect frame = NSMakeRect(0, 0, pill_width, pill_height);
        panel =
            [[AneHudPanel alloc] initWithContentRect:frame
                                           styleMask:(NSWindowStyleMaskBorderless | NSWindowStyleMaskNonactivatingPanel)
                                             backing:NSBackingStoreBuffered
                                               defer:NO];
        panel.level = presentation == HudPresentation::background ? kCGMinimumWindowLevel : NSStatusWindowLevel;
        panel.collectionBehavior = NSWindowCollectionBehaviorCanJoinAllSpaces |
                                   NSWindowCollectionBehaviorFullScreenAuxiliary |
                                   NSWindowCollectionBehaviorStationary | NSWindowCollectionBehaviorIgnoresCycle;
        panel.opaque = NO;
        panel.backgroundColor = [NSColor clearColor];
        panel.hasShadow = presentation == HudPresentation::background ? NO : YES;
        if (presentation == HudPresentation::background)
            panel.alphaValue = 0.0;
        panel.ignoresMouseEvents = YES;
        panel.hidesOnDeactivate = NO;
        panel.releasedWhenClosed = NO;
        [panel setAccessibilityRole:NSAccessibilityGroupRole];
        [panel setAccessibilitySubrole:NSAccessibilityFloatingWindowSubrole];
        [panel setAccessibilityLabel:@"ane-dictate Live Dictation"];

        content = [[AneHudContentView alloc] initWithFrame:frame];
        content.wantsLayer = YES;
        content.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;
        content.onAppearanceChange = ^{
            if (auto s = weak_state.lock())
                s->refresh_appearance();
        };
        install_backdrop(panel, content, frame);

        // Zone 1 (x = 17 .. 44, centered at 30.5 x 19): 5 pixel-aligned 3 pt bars, spinner, and state SF Symbol.
        for (size_t i = 0; i < bar_count; ++i) {
            CALayer *bar = [CALayer layer];
            bar.anchorPoint = CGPointMake(0.5, 0.5);
            bar.position = CGPointMake(status_x + 6.0 * (CGFloat(i) - 2.0), pill_height * 0.5);
            bar.bounds = CGRectMake(0, 0, 3.0, bar_min);
            bar.cornerRadius = 1.5;
            [content.layer addSublayer:bar];
            bars[i] = bar;
        }

        icon = [[NSImageView alloc] initWithFrame:NSMakeRect(status_x - 9.0, pill_height * 0.5 - 9.0, 18.0, 18.0)];
        icon.wantsLayer = YES;
        icon.imageScaling = NSImageScaleProportionallyDown;
        icon.hidden = YES;
        [content addSubview:icon];

        spinner =
            [[NSProgressIndicator alloc] initWithFrame:NSMakeRect(status_x - 7.0, pill_height * 0.5 - 7.0, 14.0, 14.0)];
        spinner.style = NSProgressIndicatorStyleSpinning;
        spinner.controlSize = NSControlSizeSmall;
        spinner.indeterminate = YES;
        spinner.hidden = YES;
        [content addSubview:spinner];

        // Zone 2 (fixed 228 pt viewport at x = 56 .. 284): one row of fixed height, so nothing shifts as text comes
        // and goes.
        live_group = [[NSView alloc] initWithFrame:NSMakeRect(text_x, 0.0, text_width, pill_height)];
        live_group.wantsLayer = YES;
        [content addSubview:live_group];

        live_font = [NSFont systemFontOfSize:13.0 weight:NSFontWeightMedium];
        const auto make_label = [font = live_font](NSRect rect, NSLineBreakMode mode) {
            NSTextField *field = [NSTextField labelWithString:@""];
            field.frame = rect;
            field.font = font;
            field.textColor = [NSColor secondaryLabelColor];
            field.alignment = NSTextAlignmentLeft;
            field.lineBreakMode = mode;
            field.maximumNumberOfLines = 1;
            return field;
        };

        // The live words, with an 18 pt left alpha fade mask on overflow.
        clip_container = [[NSView alloc] initWithFrame:NSMakeRect(0.0, primary_y, text_width, primary_height)];
        clip_container.wantsLayer = YES;
        clip_container.layer.masksToBounds = YES;
        [live_group addSubview:clip_container];

        fade_mask = [CAGradientLayer layer];
        fade_mask.startPoint = CGPointMake(0.0, 0.5);
        fade_mask.endPoint = CGPointMake(1.0, 0.5);
        fade_mask.locations = @[@0.0, @(fade_width / text_width), @1.0];
        fade_mask.colors = @[
            (__bridge id)[NSColor colorWithWhite:1.0 alpha:0.0].CGColor,
            (__bridge id)[NSColor colorWithWhite:1.0 alpha:1.0].CGColor,
            (__bridge id)[NSColor colorWithWhite:1.0 alpha:1.0].CGColor,
        ];

        label = make_label(NSMakeRect(0.0, 0.0, text_width, primary_height), NSLineBreakByClipping);
        label.stringValue = @"Listening";
        [clip_container addSubview:label];

        status_label =
            make_label(NSMakeRect(text_x, (pill_height - primary_height) * 0.5, text_width, primary_height),
                       NSLineBreakByTruncatingTail);
        status_label.alphaValue = 0.0;
        [content addSubview:status_label];

        amber = make_amber_color();
        coral = make_coral_color();
        refresh_accessibility_options();
    }

    void install_observers_and_meter() {
        const std::weak_ptr<State> weak_state = weak_from_this();
        display_observer = [[[NSWorkspace sharedWorkspace] notificationCenter]
            addObserverForName:NSWorkspaceAccessibilityDisplayOptionsDidChangeNotification
                        object:nil
                         queue:[NSOperationQueue mainQueue]
                    usingBlock:^(NSNotification *) {
                        @autoreleasepool {
                            if (auto s = weak_state.lock())
                                s->refresh_appearance();
                        }
                    }];

        screen_observer = [[NSNotificationCenter defaultCenter]
            addObserverForName:NSApplicationDidChangeScreenParametersNotification
                        object:nil
                         queue:[NSOperationQueue mainQueue]
                    usingBlock:^(NSNotification *) {
                        @autoreleasepool {
                            if (auto s = weak_state.lock())
                                s->reanchor_screen();
                        }
                    }];

        sleep_observer = [[[NSWorkspace sharedWorkspace] notificationCenter]
            addObserverForName:NSWorkspaceWillSleepNotification
                        object:nil
                         queue:[NSOperationQueue mainQueue]
                    usingBlock:^(NSNotification *) {
                        @autoreleasepool {
                            if (auto s = weak_state.lock()) {
                                if (!s->closed.load() && s->on_sleep)
                                    s->on_sleep();
                            }
                        }
                    }];

        dispatch_source_t timer = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, dispatch_get_main_queue());
        if (timer) {
            dispatch_source_set_timer(timer, DISPATCH_TIME_NOW, meter_frame_ns, 2ULL * 1000ULL * 1000ULL);
            dispatch_source_set_event_handler(timer, ^{
                @autoreleasepool {
                    if (auto s = weak_state.lock()) {
                        const float cur = s->latest_rms.load(std::memory_order_relaxed);
                        const float burst_peak = s->peak_rms_since_draw.exchange(cur, std::memory_order_relaxed);
                        s->apply_level(std::max(cur, burst_peak));
                    }
                }
            });
            meter_timer = timer;
        }
    }
};

Hud::Hud(HudPresentation presentation) : state_(std::make_shared<State>()), raw_state_(state_.get()) {
    state_->presentation = presentation;
    @autoreleasepool {
        NSApplication *app = [NSApplication sharedApplication];
        [app setActivationPolicy:(presentation == HudPresentation::background
                                      ? NSApplicationActivationPolicyProhibited
                                      : NSApplicationActivationPolicyAccessory)];
        [app finishLaunching];

        state_->init_panel_and_views();
        state_->install_observers_and_meter();
    }
}

Hud::~Hud() {
    raw_state_.store(nullptr, std::memory_order_release);
    state_->closed.store(true, std::memory_order_release);
    state_->state_mirror_.store(HudState::hidden, std::memory_order_release);
    @autoreleasepool {
        if (state_->display_observer) {
            [[[NSWorkspace sharedWorkspace] notificationCenter] removeObserver:state_->display_observer];
            state_->display_observer = nil;
        }
        if (state_->screen_observer) {
            [[NSNotificationCenter defaultCenter] removeObserver:state_->screen_observer];
            state_->screen_observer = nil;
        }
        if (state_->sleep_observer) {
            [[[NSWorkspace sharedWorkspace] notificationCenter] removeObserver:state_->sleep_observer];
            state_->sleep_observer = nil;
        }
        state_->on_sleep = nullptr;
        if (state_->content)
            state_->content.onAppearanceChange = nil;
        if (state_->meter_timer) {
            dispatch_source_cancel(state_->meter_timer);
            if (!state_->meter_running) {
                dispatch_resume(state_->meter_timer);
                state_->meter_running = true;
            }
            state_->meter_timer = nil;
        }
        if (state_->panel) {
            [state_->spinner stopAnimation:nil];
            [state_->panel orderOut:nil];
            [state_->panel close];
            state_->panel = nil;
        }
        state_->content = nil;
        state_->rim_gradient = nil;
        state_->rim_mask = nil;
        state_->bars = {};
        state_->icon = nil;
        state_->spinner = nil;
        state_->live_group = nil;
        state_->clip_container = nil;
        state_->fade_mask = nil;
        state_->label = nil;
        state_->status_label = nil;
        state_->locked_screen = nil;
        state_->amber = nil;
        state_->coral = nil;
        state_->live_font = nil;
        if (state_->activity) {
            [[NSProcessInfo processInfo] endActivity:state_->activity];
            state_->activity = nil;
        }
    }
}

void Hud::set(HudState next, const HudUpdate &update) {
    const uint64_t gen = ++state_->generation;
    const HudState prev_mirror = state_->state_mirror_.load(std::memory_order_relaxed);
    if (next == HudState::listening && prev_mirror == HudState::hidden) {
        state_->latest_rms.store(0.f, std::memory_order_relaxed);
        state_->peak_rms_since_draw.store(0.f, std::memory_order_relaxed);
        state_->decidedness.store(1.f, std::memory_order_relaxed);
    }
    state_->state_mirror_.store(next, std::memory_order_release);
    auto s = state_;
    Content content;
    if (next == HudState::error) {
        content.message = std::string(update.pending_text);
    } else if (update.live) {
        content.words = update.live->words;
        content.settling_tail = update.live->settling_tail;
    } else {
        // The two plain texts: typed words, then pending ones at full confidence and without the settling mark.
        if (!update.committed_text.empty())
            content.words.push_back({std::string(update.committed_text), 1.f, false});
        if (!update.pending_text.empty())
            content.words.push_back({std::string(update.pending_text), 1.f, true});
    }
    dispatch_async(dispatch_get_main_queue(), ^{
        @autoreleasepool {
            s->apply(next, gen, content);
        }
    });
    uint16_t hide_ms = update.auto_hide_ms;
    if (!hide_ms) {
        switch (next) {
        case HudState::hidden:
        case HudState::listening:
        case HudState::finalizing:
            break;
        case HudState::committing:
            hide_ms = 320;
            break;
        case HudState::cancelled:
            hide_ms = 600;
            break;
        case HudState::error:
            hide_ms = 1500;
            break;
        }
    }
    if (hide_ms > 0) {
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, static_cast<int64_t>(hide_ms) * NSEC_PER_MSEC),
                       dispatch_get_main_queue(), ^{
                           @autoreleasepool {
                               s->apply(HudState::hidden, gen, {});
                           }
                       });
    }
}

void Hud::set_level(float rms) noexcept DICTATE_NONBLOCKING {
    State *s = raw_state_.load(std::memory_order_acquire);
    if (!s || s->closed.load(std::memory_order_acquire) ||
        s->state_mirror_.load(std::memory_order_acquire) != HudState::listening)
        return;
    const float safe_rms = (detail::is_finite_f32(rms) && rms > 0.f) ? rms : 0.f;
    s->latest_rms.store(safe_rms, std::memory_order_relaxed);
    float cur = s->peak_rms_since_draw.load(std::memory_order_relaxed);
    while (safe_rms > cur &&
           !s->peak_rms_since_draw.compare_exchange_weak(cur, safe_rms, std::memory_order_relaxed)) {
    }
}

void Hud::set_decidedness(float decidedness) noexcept DICTATE_NONBLOCKING {
    State *s = raw_state_.load(std::memory_order_acquire);
    if (s && !s->closed.load(std::memory_order_acquire))
        s->decidedness.store(decidedness, std::memory_order_relaxed);
}

void Hud::set_sleep_callback(std::function<void()> on_sleep) {
    auto s = state_;
    if (pthread_main_np() != 0) {
        if (!s->closed.load())
            s->on_sleep = std::move(on_sleep);
        return;
    }
    auto fn = std::make_shared<std::function<void()>>(std::move(on_sleep));
    dispatch_async(dispatch_get_main_queue(), ^{
        if (!s->closed.load())
            s->on_sleep = std::move(*fn);
    });
}

void Hud::set_session_active(bool active) {
    auto s = state_;
    dispatch_async(dispatch_get_main_queue(), ^{
        @autoreleasepool {
            if (s->closed.load())
                return;
            if (active && !s->activity) {
                s->activity = [[NSProcessInfo processInfo]
                    beginActivityWithOptions:NSActivityUserInitiatedAllowingIdleSystemSleep | NSActivityLatencyCritical
                                      reason:@"ane-dictate active dictation"];
            } else if (!active && s->activity) {
                [[NSProcessInfo processInfo] endActivity:s->activity];
                s->activity = nil;
            }
        }
    });
}

void Hud::run() {
    if (state_->stopped.load())
        return;
    @autoreleasepool {
        [NSApp run];
    }
}

void Hud::stop() {
    if (state_->stopped.exchange(true))
        return;
    dispatch_async(dispatch_get_main_queue(), ^{
        @autoreleasepool {
            [NSApp stop:nil];
            NSEvent *wake = [NSEvent otherEventWithType:NSEventTypeApplicationDefined
                                               location:NSZeroPoint
                                          modifierFlags:0
                                              timestamp:0
                                           windowNumber:0
                                                context:nil
                                                subtype:0
                                                  data1:0
                                                  data2:0];
            if (wake)
                [NSApp postEvent:wake atStart:YES];
        }
    });
}
} // namespace dictate
