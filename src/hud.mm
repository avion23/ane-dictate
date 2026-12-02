#include "hud.hpp"

#import <AppKit/AppKit.h>

#include <algorithm>
#include <atomic>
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
struct Hud::State {
    AneHudPanel *panel = nil;
    NSImageView *icon = nil;
    NSTextField *label = nil;
    std::atomic<bool> closed{false};
    std::atomic<bool> stopped{false};
    std::atomic<uint64_t> generation{0};

    void apply(HudState next, uint64_t gen, const std::string &preview) {
        if (closed.load() || !panel)
            return;
        if (next == HudState::hidden) {
            if (gen != generation.load())
                return;
            [NSAnimationContext runAnimationGroup:^(NSAnimationContext *ctx) {
                ctx.duration = 0.14;
                panel.animator.alphaValue = 0.0;
            }
                completionHandler:^{
                    if (!closed.load() && generation.load() == gen)
                        [panel orderOut:nil];
                }];
            return;
        }

        const BOOL listening = next == HudState::listening;
        NSString *text = listening ? @"Listening\u2026" : @"Cancelled";
        if (listening && !preview.empty()) {
            NSString *live = [[NSString alloc] initWithBytes:preview.data()
                                                      length:preview.size()
                                                    encoding:NSUTF8StringEncoding];
            if (live && live.length > 0)
                text = live;
        }
        label.stringValue = text;
        NSString *symbol = listening ? @"mic.fill" : @"xmark.circle.fill";
        NSImage *img = [NSImage imageWithSystemSymbolName:symbol accessibilityDescription:text];
        if (img) {
            NSImageSymbolConfiguration *cfg = [NSImageSymbolConfiguration configurationWithPointSize:15.0
                                                                                              weight:NSFontWeightSemibold];
            icon.image = [img imageWithSymbolConfiguration:cfg];
            icon.contentTintColor = listening ? [NSColor systemRedColor] : [NSColor secondaryLabelColor];
            icon.hidden = NO;
        } else {
            icon.hidden = YES;
        }

        constexpr CGFloat min_width = 164.0, max_width = 440.0, height = 38.0;
        const CGFloat text_w = std::ceil([label sizeThatFits:NSMakeSize(max_width - 58.0, 20.0)].width);
        const CGFloat width = std::clamp(text_w + 60.0, min_width, max_width);
        const NSRect bounds = NSMakeRect(0, 0, width, height);
        [panel setContentSize:bounds.size];
        panel.contentView.frame = bounds;
        label.frame = NSMakeRect(42, 9, width - 56, 20);

        // Place centered near the top of the screen currently holding the pointer, clearing any notch.
        NSScreen *screen = nil;
        const NSPoint mouse = [NSEvent mouseLocation];
        for (NSScreen *s in [NSScreen screens]) {
            if (NSPointInRect(mouse, s.frame)) {
                screen = s;
                break;
            }
        }
        if (!screen)
            screen = [NSScreen mainScreen];
        if (screen) {
            const NSRect vis = screen.visibleFrame;
            const NSSize size = panel.frame.size;
            CGFloat safe_top = vis.origin.y + vis.size.height;
            if (@available(macOS 12.0, *)) {
                const CGFloat notch_bottom = screen.frame.origin.y + screen.frame.size.height - screen.safeAreaInsets.top;
                safe_top = std::min(safe_top, notch_bottom);
            }
            const CGFloat x = std::floor(vis.origin.x + (vis.size.width - size.width) * 0.5);
            const CGFloat y = std::floor(safe_top - size.height - 20.0);
            [panel setFrameOrigin:NSMakePoint(x, y)];
        }

        if (!panel.isVisible)
            panel.alphaValue = 0.0;
        [panel orderFrontRegardless];
        [NSAnimationContext runAnimationGroup:^(NSAnimationContext *ctx) {
            ctx.duration = 0.12;
            panel.animator.alphaValue = 1.0;
        }];
    }
};

Hud::Hud() : state_(std::make_shared<State>()) {
    @autoreleasepool {
        NSApplication *app = [NSApplication sharedApplication];
        [app setActivationPolicy:NSApplicationActivationPolicyAccessory];
        [app finishLaunching];

        constexpr CGFloat width = 164.0, height = 38.0;
        const NSRect frame = NSMakeRect(0, 0, width, height);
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

        NSVisualEffectView *bg = [[NSVisualEffectView alloc] initWithFrame:frame];
        bg.material = NSVisualEffectMaterialHUDWindow;
        bg.blendingMode = NSVisualEffectBlendingModeBehindWindow;
        bg.state = NSVisualEffectStateActive;
        bg.wantsLayer = YES;
        bg.layer.cornerRadius = height * 0.5;
        bg.layer.masksToBounds = YES;
        bg.layer.borderWidth = 0.5;
        bg.layer.borderColor = [[NSColor separatorColor] colorWithAlphaComponent:0.35].CGColor;

        NSImageView *icon = [[NSImageView alloc] initWithFrame:NSMakeRect(16, 9, 20, 20)];
        icon.imageScaling = NSImageScaleProportionallyDown;

        NSTextField *label = [NSTextField labelWithString:@"Listening\u2026"];
        label.frame = NSMakeRect(42, 9, width - 56, 20);
        label.font = [NSFont systemFontOfSize:13.5 weight:NSFontWeightMedium];
        label.textColor = [NSColor labelColor];
        label.alignment = NSTextAlignmentLeft;
        label.lineBreakMode = NSLineBreakByTruncatingHead;

        [bg addSubview:icon];
        [bg addSubview:label];
        panel.contentView = bg;

        state_->panel = panel;
        state_->icon = icon;
        state_->label = label;
    }
}

Hud::~Hud() {
    state_->closed = true;
    @autoreleasepool {
        if (state_->panel) {
            [state_->panel orderOut:nil];
            [state_->panel close];
            state_->panel = nil;
        }
        state_->icon = nil;
        state_->label = nil;
    }
}

void Hud::set(HudState next, std::string_view preview) {
    const uint64_t gen = ++state_->generation;
    auto s = state_;
    std::string text(preview);
    dispatch_async(dispatch_get_main_queue(), ^{
        @autoreleasepool {
            s->apply(next, gen, text);
        }
    });
    if (next == HudState::cancelled) {
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, static_cast<int64_t>(0.9 * NSEC_PER_SEC)),
                       dispatch_get_main_queue(), ^{
                           @autoreleasepool {
                               s->apply(HudState::hidden, gen, {});
                           }
                       });
    }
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
