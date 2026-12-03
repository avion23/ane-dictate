#include "platform/hud.hpp"

#import <AppKit/AppKit.h>
#import <QuartzCore/QuartzCore.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <string>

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

namespace dictate {
namespace {
constexpr CGFloat pill_height = 40.0;
constexpr CGFloat pill_radius = 20.0;
constexpr CGFloat min_width = 168.0;
constexpr CGFloat max_width = 460.0;
constexpr size_t bar_count = 5;
constexpr float speech_gate_rms = 1e-2f; // -40 dBFS (matches core/audio_io.cpp is_silent)
constexpr uint64_t level_interval_ns = 50ULL * 1000ULL * 1000ULL; // 20 Hz

uint64_t steady_ns() {
    return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now().time_since_epoch())
                        .count());
}

CATransform3D centered_scale(CGSize s, CGFloat k) {
    CATransform3D t = CATransform3DMakeTranslation(s.width * 0.5, s.height * 0.5, 0.0);
    t = CATransform3DScale(t, k, k, 1.0);
    return CATransform3DTranslate(t, -s.width * 0.5, -s.height * 0.5, 0.0);
}

BOOL is_dark_appearance(NSAppearance *appearance) {
    if (!appearance)
        return YES;
    NSAppearanceName best =
        [appearance bestMatchFromAppearancesWithNames:@[NSAppearanceNameDarkAqua, NSAppearanceNameAqua]];
    return [best isEqualToString:NSAppearanceNameDarkAqua];
}

NSString *format_latency(float ms) {
    if (ms >= 1000.f)
        return [NSString stringWithFormat:@"%.1f s", ms / 1000.f];
    return [NSString stringWithFormat:@"%ld ms", std::lround(ms)];
}

NSString *utf8_string(const std::string &s) {
    if (s.empty())
        return nil;
    return [[NSString alloc] initWithBytes:s.data() length:s.size() encoding:NSUTF8StringEncoding];
}
} // namespace

struct Hud::State : std::enable_shared_from_this<Hud::State> {
    AneHudPanel *panel = nil;
    NSView *content = nil;
    CAGradientLayer *rim_gradient = nil; // macOS < 26 specular border only
    CAShapeLayer *rim_mask = nil;
    CALayer *rec_dot = nil;
    std::array<CALayer *, bar_count> bars{};
    NSImageView *icon = nil;
    NSTextField *label = nil;
    CALayer *divider = nil;
    CALayer *conf_dot = nil;
    NSTextField *latency_label = nil;
    CALayer *badge_bg = nil;
    NSTextField *badge_label = nil;
    NSScreen *locked_screen = nil;
    id<NSObject> activity = nil;

    HudState current_state = HudState::hidden;
    CGFloat current_width = min_width;
    float env = 0.f;
    std::array<float, 3> hist{0.f, 0.f, 0.f};
    bool has_preview = false;
    bool using_glass = false;

    std::atomic<bool> closed{false};
    std::atomic<bool> stopped{false};
    std::atomic<bool> visible{false};
    std::atomic<uint64_t> generation{0};
    std::atomic<float> latest_rms{0.f};
    std::atomic<uint64_t> next_level_ns{0};
    std::atomic<bool> level_pending{false};

    void update_rim(CGSize size, BOOL dark) {
        if (using_glass || !rim_gradient || !rim_mask)
            return;
        const CGRect bounds = CGRectMake(0, 0, size.width, size.height);
        rim_gradient.frame = bounds;
        rim_mask.frame = bounds;
        const CGPathRef path = CGPathCreateWithRoundedRect(CGRectInset(bounds, 0.5, 0.5), pill_radius - 0.5,
                                                           pill_radius - 0.5, nullptr);
        rim_mask.path = path;
        CGPathRelease(path);
        if (dark) {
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

    void set_dot_breathing(bool breathing) {
        if (!rec_dot)
            return;
        if (breathing) {
            if (![rec_dot animationForKey:@"breath"]) {
                CABasicAnimation *anim = [CABasicAnimation animationWithKeyPath:@"opacity"];
                anim.fromValue = @0.42;
                anim.toValue = @0.95;
                anim.duration = 1.6;
                anim.autoreverses = YES;
                anim.repeatCount = HUGE_VALF;
                anim.timingFunction = [CAMediaTimingFunction functionWithName:kCAMediaTimingFunctionEaseInEaseOut];
                [rec_dot addAnimation:anim forKey:@"breath"];
            }
        } else {
            [rec_dot removeAnimationForKey:@"breath"];
        }
    }

    void reset_bars() {
        env = 0.f;
        hist = {0.f, 0.f, 0.f};
        [CATransaction begin];
        [CATransaction setDisableActions:YES];
        for (size_t i = 0; i < bar_count; ++i)
            bars[i].bounds = CGRectMake(0, 0, 2.5, 3.0);
        [CATransaction commit];
    }

    void apply_level(float rms) {
        if (closed.load() || !panel || !visible.load())
            return;
        if (current_state != HudState::listening && current_state != HudState::speaking)
            return;

        const float db = 20.f * std::log10(std::max(rms, 1e-5f));
        const bool active = rms >= speech_gate_rms;
        float u = 0.f;
        if (active)
            u = std::pow(std::clamp((db + 40.f) / 32.f, 0.f, 1.f), 0.78f);
        else
            u = 0.08f * std::clamp((db + 48.f) / 8.f, 0.f, 1.f);

        env = (u > env) ? (0.65f * u + 0.35f * env) : (0.28f * u + 0.72f * env);
        hist = {env, hist[0], hist[1]};

        const std::array<CGFloat, bar_count> heights = {
            3.0 + 15.0 * (0.46 * (0.45 * hist[1] + 0.55 * hist[2])),
            3.0 + 15.0 * (0.76 * (0.65 * hist[0] + 0.35 * hist[1])),
            3.0 + 15.0 * (1.00 * hist[0]),
            3.0 + 15.0 * (0.76 * (0.65 * hist[0] + 0.35 * hist[1])),
            3.0 + 15.0 * (0.46 * (0.45 * hist[1] + 0.55 * hist[2])),
        };

        const bool speaking_visual = active || has_preview || current_state == HudState::speaking;
        set_dot_breathing(!speaking_visual);
        [panel.effectiveAppearance performAsCurrentDrawingAppearance:^{
            [CATransaction begin];
            [CATransaction setAnimationDuration:0.085];
            [CATransaction setAnimationTimingFunction:
                               [CAMediaTimingFunction functionWithName:kCAMediaTimingFunctionEaseOut]];
            CGColorRef idle_color = [NSColor tertiaryLabelColor].CGColor;
            CGColorRef live_color = [[NSColor labelColor] colorWithAlphaComponent:0.90].CGColor;
            CGColorRef clip_color = [[NSColor systemOrangeColor] colorWithAlphaComponent:0.90].CGColor;
            rec_dot.opacity = 1.0f;
            for (size_t i = 0; i < bar_count; ++i) {
                bars[i].bounds = CGRectMake(0, 0, 2.5, heights[i]);
                if (!active)
                    bars[i].backgroundColor = idle_color;
                else if (i == 2 && rms > 0.65f)
                    bars[i].backgroundColor = clip_color;
                else
                    bars[i].backgroundColor = live_color;
            }
            [CATransaction commit];
        }];
    }

    NSPoint origin_for_width(CGFloat width) {
        if (!locked_screen) {
            const NSPoint mouse = [NSEvent mouseLocation];
            for (NSScreen *s in [NSScreen screens]) {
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
        const CGFloat x = std::floor(vis.origin.x + (vis.size.width - width) * 0.5);
        const CGFloat y = std::floor(safe_top - pill_height - 14.0);
        return NSMakePoint(x, y);
    }

    void apply(HudState next, uint64_t gen, const std::string &preview, float confidence, float latency_ms,
               const std::string &backend, float rms) {
        if (closed.load() || !panel)
            return;
        const BOOL reduce_motion = [[NSWorkspace sharedWorkspace] accessibilityDisplayShouldReduceMotion];

        if (next == HudState::hidden) {
            if (gen != generation.load())
                return;
            visible.store(false, std::memory_order_relaxed);
            current_state = HudState::hidden;
            set_dot_breathing(false);
            auto self = shared_from_this();
            [NSAnimationContext runAnimationGroup:^(NSAnimationContext *ctx) {
                ctx.duration = 0.14;
                ctx.timingFunction = [CAMediaTimingFunction functionWithControlPoints:0.4f :0.0f :1.0f :1.0f];
                self->panel.animator.alphaValue = 0.0;
                if (!reduce_motion && self->panel.contentView.layer)
                    self->panel.contentView.layer.transform = centered_scale(self->panel.frame.size, 0.96);
            }
                completionHandler:^{
                    if (!self->closed.load() && self->generation.load() == gen) {
                        [self->panel orderOut:nil];
                        if (self->panel.contentView.layer)
                            self->panel.contentView.layer.transform = CATransform3DIdentity;
                        self->reset_bars();
                        self->locked_screen = nil;
                        self->current_width = min_width;
                    }
                }];
            return;
        }

        const bool was_visible = visible.load(std::memory_order_relaxed);
        const bool state_changed = next != current_state;
        current_state = next;
        visible.store(true, std::memory_order_relaxed);
        if (rms >= 0.f)
            latest_rms.store(rms, std::memory_order_relaxed);

        const bool wave_mode = next == HudState::listening || next == HudState::speaking;
        const bool show_telemetry = next != HudState::cancelled;
        const bool preview_present = !preview.empty();
        has_preview = wave_mode && preview_present;

        // Zone 2 text + tone.
        NSString *text = @"Listening";
        if (next == HudState::cancelled)
            text = @"Cancelled";
        else if (next == HudState::committing)
            text = preview_present ? utf8_string(preview) : @"Done";
        else if (preview_present)
            text = utf8_string(preview);
        if (!text)
            text = @"Listening";
        label.stringValue = text;

        const float clamped_conf = std::clamp(confidence, 0.f, 1.f);
        if (next == HudState::cancelled) {
            label.textColor = [NSColor secondaryLabelColor];
            label.alphaValue = 1.0;
        } else if (next == HudState::committing) {
            label.textColor = [NSColor labelColor];
            label.alphaValue = 0.92;
        } else if (preview_present) {
            label.textColor = [NSColor labelColor];
            label.alphaValue = (confidence >= 0.f && clamped_conf < 0.55f) ? 0.72 : 1.0;
        } else {
            label.textColor = next == HudState::speaking ? [NSColor labelColor] : [NSColor secondaryLabelColor];
            label.alphaValue = next == HudState::speaking ? 0.85 : 1.0;
        }

        // Zone 1 leading indicator (5-bar waveform + dot vs SF Symbol).
        [panel.effectiveAppearance performAsCurrentDrawingAppearance:^{
            const BOOL dark = is_dark_appearance(panel.effectiveAppearance);
            [CATransaction begin];
            [CATransaction setAnimationDuration:0.12];
            rec_dot.backgroundColor = [NSColor systemRedColor].CGColor;
            if (wave_mode) {
                rec_dot.opacity = 1.0f;
                for (size_t i = 0; i < bar_count; ++i)
                    bars[i].opacity = 1.0f;
                icon.hidden = YES;
                set_dot_breathing(next == HudState::listening && !preview_present);
            } else {
                set_dot_breathing(false);
                rec_dot.opacity = 0.0f;
                for (size_t i = 0; i < bar_count; ++i)
                    bars[i].opacity = 0.0f;
                NSString *sym = next == HudState::committing ? @"checkmark.circle.fill" : @"xmark.circle.fill";
                NSImage *img = [NSImage imageWithSystemSymbolName:sym accessibilityDescription:text];
                if (img) {
                    NSImageSymbolConfiguration *cfg =
                        [NSImageSymbolConfiguration configurationWithPointSize:15.5 weight:NSFontWeightSemibold];
                    icon.image = [img imageWithSymbolConfiguration:cfg];
                    icon.contentTintColor = next == HudState::committing ? [NSColor systemGreenColor]
                                                                         : [NSColor secondaryLabelColor];
                    icon.hidden = NO;
                    if (next == HudState::committing && state_changed && !reduce_motion && icon.layer) {
                        CABasicAnimation *pop = [CABasicAnimation animationWithKeyPath:@"transform.scale"];
                        pop.fromValue = @0.78;
                        pop.toValue = @1.0;
                        pop.duration = 0.14;
                        pop.timingFunction =
                            [CAMediaTimingFunction functionWithControlPoints:0.22f :1.18f :0.36f :1.0f];
                        [icon.layer addAnimation:pop forKey:@"pop"];
                    }
                } else {
                    icon.hidden = YES;
                }
            }

            // Zone 3 trailing telemetry metrics.
            const bool show_badge = show_telemetry && !backend.empty();
            const bool show_latency = show_telemetry && latency_ms >= 0.f;
            const bool show_conf = show_telemetry && confidence >= 0.f;
            const bool any_telemetry = show_badge || show_latency || show_conf;

            CGFloat badge_w = 0.0;
            if (show_badge) {
                NSString *tag = utf8_string(backend);
                NSDictionary *attrs = @{
                    NSFontAttributeName : [NSFont monospacedSystemFontOfSize:9.5 weight:NSFontWeightSemibold],
                    NSForegroundColorAttributeName : [NSColor secondaryLabelColor],
                    NSKernAttributeName : @0.4,
                };
                badge_label.attributedStringValue = [[NSAttributedString alloc] initWithString:(tag ? tag : @"")
                                                                                    attributes:attrs];
                const CGFloat tw = std::ceil([badge_label sizeThatFits:NSMakeSize(80, 17)].width);
                badge_w = std::max<CGFloat>(28.0, tw + 11.0);
                badge_bg.backgroundColor = [NSColor colorWithWhite:(dark ? 1.0 : 0.0) alpha:(dark ? 0.09 : 0.06)].CGColor;
                badge_bg.borderColor = [NSColor colorWithWhite:(dark ? 1.0 : 0.0) alpha:(dark ? 0.12 : 0.09)].CGColor;
                badge_bg.opacity = 1.0f;
                badge_label.hidden = NO;
            } else {
                badge_bg.opacity = 0.0f;
                badge_label.hidden = YES;
            }

            CGFloat lat_w = 0.0;
            if (show_latency) {
                latency_label.stringValue = format_latency(latency_ms);
                lat_w = std::max<CGFloat>(36.0, std::ceil([latency_label sizeThatFits:NSMakeSize(72, 14)].width));
                latency_label.hidden = NO;
            } else {
                latency_label.hidden = YES;
            }

            if (show_conf) {
                NSColor *tint = nil;
                if (clamped_conf >= 0.80f)
                    tint = [NSColor systemGreenColor];
                else if (clamped_conf >= 0.55f)
                    tint = dark ? [NSColor systemYellowColor]
                                : [NSColor colorWithSRGBRed:0.698 green:0.314 blue:0.0 alpha:1.0];
                else
                    tint = dark ? [NSColor systemOrangeColor]
                                : [NSColor colorWithSRGBRed:0.788 green:0.204 blue:0.0 alpha:1.0];
                conf_dot.backgroundColor = tint.CGColor;
                conf_dot.opacity = 1.0f;
            } else {
                conf_dot.opacity = 0.0f;
            }

            divider.backgroundColor = [[NSColor separatorColor] colorWithAlphaComponent:0.28].CGColor;
            divider.opacity = any_telemetry ? 1.0f : 0.0f;

            // Compute total telemetry width from right edge.
            CGFloat tele_w = 0.0;
            if (any_telemetry) {
                if (show_badge)
                    tele_w += badge_w;
                if (show_latency)
                    tele_w += (show_badge ? 6.0 : 0.0) + lat_w;
                if (show_conf)
                    tele_w += (show_latency ? 5.0 : (show_badge ? 6.0 : 0.0)) + 5.5;
                tele_w += 8.0 + 0.5; // gap + hairline divider
            }

            const CGFloat label_x = wave_mode ? 58.0 : 40.0;
            const CGFloat right_pad = any_telemetry ? (tele_w + 10.0 + 12.0) : 16.0;
            const CGFloat text_w = std::ceil([label sizeThatFits:NSMakeSize(max_width - label_x - right_pad, 18.0)].width);
            const CGFloat raw_w = std::clamp(label_x + text_w + right_pad, min_width, max_width);
            const CGFloat quant_w = std::min(max_width, std::ceil(raw_w / 8.0) * 8.0);

            CGFloat width = current_width;
            if (!was_visible || state_changed || quant_w >= current_width + 8.0 || quant_w <= current_width - 32.0)
                width = std::clamp(quant_w, min_width, max_width);
            current_width = width;

            // Position right-to-left telemetry sublayers/views.
            CGFloat cursor = width - 12.0;
            if (show_badge) {
                cursor -= badge_w;
                badge_bg.frame = CGRectMake(cursor, 11.5, badge_w, 17.0);
                badge_label.frame = NSMakeRect(cursor, 13.0, badge_w, 14.0);
            }
            if (show_latency) {
                if (show_badge)
                    cursor -= 6.0;
                cursor -= lat_w;
                latency_label.frame = NSMakeRect(cursor, 13.0, lat_w, 14.0);
            }
            if (show_conf) {
                cursor -= (show_latency ? 5.0 : (show_badge ? 6.0 : 0.0)) + 5.5;
                conf_dot.frame = CGRectMake(cursor, 17.25, 5.5, 5.5);
            }
            if (any_telemetry) {
                cursor -= 8.5;
                divider.frame = CGRectMake(cursor, 13.0, 0.5, 14.0);
            }

            const CGFloat label_w = std::max<CGFloat>(24.0, (any_telemetry ? (cursor - 10.0) : (width - 16.0)) - label_x);
            label.frame = NSMakeRect(label_x, 11.0, label_w, 18.0);

            const NSPoint origin = origin_for_width(width);
            const NSRect target_frame = NSMakeRect(origin.x, origin.y, width, pill_height);
            update_rim(target_frame.size, dark);
            [CATransaction commit];

            if (!was_visible) {
                [panel setFrame:target_frame display:YES];
                panel.contentView.frame = NSMakeRect(0, 0, width, pill_height);
                content.frame = NSMakeRect(0, 0, width, pill_height);
                panel.alphaValue = 0.0;
                if (!reduce_motion && panel.contentView.layer)
                    panel.contentView.layer.transform = centered_scale(target_frame.size, 0.95);
                [panel orderFrontRegardless];
                [panel invalidateShadow];
                [NSAnimationContext runAnimationGroup:^(NSAnimationContext *ctx) {
                    ctx.duration = 0.16;
                    ctx.timingFunction = [CAMediaTimingFunction functionWithControlPoints:0.22f :1.0f :0.36f :1.0f];
                    panel.animator.alphaValue = 1.0;
                    if (!reduce_motion && panel.contentView.layer)
                        panel.contentView.layer.transform = CATransform3DIdentity;
                }];
            } else {
                const bool size_changed = std::fabs(panel.frame.size.width - width) > 0.5;
                if (size_changed) {
                    auto self = shared_from_this();
                    [NSAnimationContext runAnimationGroup:^(NSAnimationContext *ctx) {
                        ctx.duration = 0.15;
                        ctx.timingFunction = [CAMediaTimingFunction functionWithName:kCAMediaTimingFunctionEaseOut];
                        [self->panel.animator setFrame:target_frame display:YES];
                        self->panel.contentView.frame = NSMakeRect(0, 0, width, pill_height);
                        self->content.frame = NSMakeRect(0, 0, width, pill_height);
                    }
                        completionHandler:^{
                            if (!self->closed.load())
                                [self->panel invalidateShadow];
                        }];
                } else {
                    panel.contentView.frame = NSMakeRect(0, 0, width, pill_height);
                    content.frame = NSMakeRect(0, 0, width, pill_height);
                }
                [panel orderFrontRegardless];
            }
        }];

        if (wave_mode)
            apply_level(latest_rms.load(std::memory_order_relaxed));
    }
};

Hud::Hud() : state_(std::make_shared<State>()) {
    @autoreleasepool {
        NSApplication *app = [NSApplication sharedApplication];
        [app setActivationPolicy:NSApplicationActivationPolicyAccessory];
        [app finishLaunching];
        // Accessory NSApplications with no visible window enter App Nap (E-core/ANE throttling, 2x latency);
        // hold a latency-critical activity that still permits normal idle system sleep.
        state_->activity = [[NSProcessInfo processInfo]
            beginActivityWithOptions:NSActivityUserInitiatedAllowingIdleSystemSleep | NSActivityLatencyCritical
                              reason:@"ane-dictate low-latency speech daemon"];

        const NSRect frame = NSMakeRect(0, 0, min_width, pill_height);
        AneHudPanel *panel =
            [[AneHudPanel alloc] initWithContentRect:frame
                                           styleMask:(NSWindowStyleMaskBorderless | NSWindowStyleMaskNonactivatingPanel)
                                             backing:NSBackingStoreBuffered
                                               defer:NO];
        panel.level = NSStatusWindowLevel;
        panel.collectionBehavior = NSWindowCollectionBehaviorCanJoinAllSpaces |
                                   NSWindowCollectionBehaviorFullScreenAuxiliary |
                                   NSWindowCollectionBehaviorStationary | NSWindowCollectionBehaviorIgnoresCycle;
        panel.opaque = NO;
        panel.backgroundColor = [NSColor clearColor];
        panel.hasShadow = YES;
        panel.ignoresMouseEvents = YES;
        panel.hidesOnDeactivate = NO;
        panel.releasedWhenClosed = NO;

        NSView *content = [[NSView alloc] initWithFrame:frame];
        content.wantsLayer = YES;
        content.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;

        if (@available(macOS 26.0, *)) {
            NSGlassEffectView *glass = [[NSGlassEffectView alloc] initWithFrame:frame];
            glass.style = NSGlassEffectViewStyleRegular;
            glass.cornerRadius = pill_radius;
            glass.wantsLayer = YES;
            glass.contentView = content;
            panel.contentView = glass;
            state_->using_glass = true;
        } else {
            NSVisualEffectView *bg = [[NSVisualEffectView alloc] initWithFrame:frame];
            bg.material = NSVisualEffectMaterialHUDWindow;
            bg.blendingMode = NSVisualEffectBlendingModeBehindWindow;
            bg.state = NSVisualEffectStateActive;
            bg.wantsLayer = YES;
            bg.layer.cornerRadius = pill_radius;
            bg.layer.cornerCurve = kCACornerCurveContinuous;
            bg.layer.masksToBounds = YES;
            [bg addSubview:content];

            CAGradientLayer *rim = [CAGradientLayer layer];
            rim.startPoint = CGPointMake(0.5, 1.0); // top (AppKit non-flipped Y-up)
            rim.endPoint = CGPointMake(0.5, 0.0);   // bottom
            rim.locations = @[@0.0, @0.45, @1.0];
            CAShapeLayer *mask = [CAShapeLayer layer];
            mask.lineWidth = 1.0;
            mask.fillColor = [NSColor clearColor].CGColor;
            mask.strokeColor = [NSColor whiteColor].CGColor;
            rim.mask = mask;
            [bg.layer addSublayer:rim];

            panel.contentView = bg;
            state_->rim_gradient = rim;
            state_->rim_mask = mask;
            state_->using_glass = false;
        }

        // Zone 1: recording dot + 5-bar symmetric equalizer + state SF Symbol icon.
        CALayer *dot = [CALayer layer];
        dot.frame = CGRectMake(14.0, 17.5, 5.0, 5.0);
        dot.cornerRadius = 2.5;
        [content.layer addSublayer:dot];

        constexpr std::array<CGFloat, bar_count> bar_x = {26.75, 31.75, 36.75, 41.75, 46.75};
        for (size_t i = 0; i < bar_count; ++i) {
            CALayer *bar = [CALayer layer];
            bar.anchorPoint = CGPointMake(0.5, 0.5);
            bar.position = CGPointMake(bar_x[i], 20.0);
            bar.bounds = CGRectMake(0, 0, 2.5, 3.0);
            bar.cornerRadius = 1.25;
            [content.layer addSublayer:bar];
            state_->bars[i] = bar;
        }

        NSImageView *icon = [[NSImageView alloc] initWithFrame:NSMakeRect(14.0, 11.0, 18.0, 18.0)];
        icon.wantsLayer = YES;
        icon.imageScaling = NSImageScaleProportionallyDown;
        icon.hidden = YES;
        [content addSubview:icon];

        // Zone 2: live preview / state text.
        NSTextField *label = [NSTextField labelWithString:@"Listening"];
        label.frame = NSMakeRect(58.0, 11.0, min_width - 74.0, 18.0);
        label.font = [NSFont systemFontOfSize:13.0 weight:NSFontWeightMedium];
        label.textColor = [NSColor secondaryLabelColor];
        label.alignment = NSTextAlignmentLeft;
        label.lineBreakMode = NSLineBreakByTruncatingHead;
        label.maximumNumberOfLines = 1;
        [content addSubview:label];

        // Zone 3: divider + confidence dot + tabular latency + backend micro-badge.
        CALayer *divider = [CALayer layer];
        divider.opacity = 0.0f;
        [content.layer addSublayer:divider];

        CALayer *conf_dot = [CALayer layer];
        conf_dot.cornerRadius = 2.75;
        conf_dot.opacity = 0.0f;
        [content.layer addSublayer:conf_dot];

        NSTextField *latency = [NSTextField labelWithString:@""];
        latency.font = [NSFont monospacedDigitSystemFontOfSize:10.5 weight:NSFontWeightMedium];
        latency.textColor = [NSColor secondaryLabelColor];
        latency.alignment = NSTextAlignmentRight;
        latency.hidden = YES;
        [content addSubview:latency];

        CALayer *badge_bg = [CALayer layer];
        badge_bg.cornerRadius = 5.5;
        badge_bg.cornerCurve = kCACornerCurveContinuous;
        badge_bg.borderWidth = 0.5;
        badge_bg.opacity = 0.0f;
        [content.layer addSublayer:badge_bg];

        NSTextField *badge_label = [NSTextField labelWithString:@""];
        badge_label.alignment = NSTextAlignmentCenter;
        badge_label.hidden = YES;
        [content addSubview:badge_label];

        state_->panel = panel;
        state_->content = content;
        state_->rec_dot = dot;
        state_->icon = icon;
        state_->label = label;
        state_->divider = divider;
        state_->conf_dot = conf_dot;
        state_->latency_label = latency;
        state_->badge_bg = badge_bg;
        state_->badge_label = badge_label;
    }
}

Hud::~Hud() {
    state_->closed = true;
    state_->visible = false;
    @autoreleasepool {
        if (state_->panel) {
            state_->set_dot_breathing(false);
            [state_->panel orderOut:nil];
            [state_->panel close];
            state_->panel = nil;
        }
        state_->content = nil;
        state_->rim_gradient = nil;
        state_->rim_mask = nil;
        state_->rec_dot = nil;
        state_->bars = {};
        state_->icon = nil;
        state_->label = nil;
        state_->divider = nil;
        state_->conf_dot = nil;
        state_->latency_label = nil;
        state_->badge_bg = nil;
        state_->badge_label = nil;
        state_->locked_screen = nil;
        if (state_->activity) {
            [[NSProcessInfo processInfo] endActivity:state_->activity];
            state_->activity = nil;
        }
    }
}

void Hud::set(HudState next, const HudTelemetry &telemetry) {
    const uint64_t gen = ++state_->generation;
    auto s = state_;
    std::string preview(telemetry.preview);
    std::string backend(telemetry.backend);
    const float conf = telemetry.confidence;
    const float lat = telemetry.latency_ms;
    const float rms = telemetry.rms;
    dispatch_async(dispatch_get_main_queue(), ^{
        @autoreleasepool {
            s->apply(next, gen, preview, conf, lat, backend, rms);
        }
    });
    const uint16_t hide_ms =
        telemetry.auto_hide_ms ? telemetry.auto_hide_ms : (next == HudState::cancelled ? uint16_t(850) : uint16_t(0));
    if (hide_ms > 0) {
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, static_cast<int64_t>(hide_ms) * NSEC_PER_MSEC),
                       dispatch_get_main_queue(), ^{
                           @autoreleasepool {
                               s->apply(HudState::hidden, gen, {}, -1.f, -1.f, {}, -1.f);
                           }
                       });
    }
}

void Hud::set_level(float rms) {
    if (!state_->visible.load(std::memory_order_relaxed))
        return;
    state_->latest_rms.store(rms, std::memory_order_relaxed);
    const uint64_t now = steady_ns();
    uint64_t next_allowed = state_->next_level_ns.load(std::memory_order_relaxed);
    if (now < next_allowed)
        return;
    if (!state_->next_level_ns.compare_exchange_strong(next_allowed, now + level_interval_ns,
                                                       std::memory_order_relaxed))
        return;
    if (state_->level_pending.exchange(true, std::memory_order_acq_rel))
        return;
    auto s = state_;
    dispatch_async(dispatch_get_main_queue(), ^{
        s->level_pending.store(false, std::memory_order_release);
        @autoreleasepool {
            s->apply_level(s->latest_rms.load(std::memory_order_relaxed));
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
