#pragma once
#include "core/stream.hpp"

#include <cstdint>
#include <memory>
#include <string_view>

namespace dictate {
enum class HudState : uint8_t {
    hidden,
    listening,  // Mic open; 5-bar waveform breathes quietly below gate or tracks speech RMS, tinted by decidedness
    finalizing, // Stop pressed ("Finishing…"); subtle spinner revealed only if finalizing takes > 100 ms
    committing, // Session finalized cleanly (green check + "Done")
    cancelled,  // Aborted via Esc (muted xmark + "Cancelled")
    error,      // Actionable microphone/recorder error (orange alert + message)
};

struct HudUpdate {
    std::string_view committed_text{}; // Recent committed tail (muted tone)
    std::string_view pending_text{};   // Uncommitted live words (crisp label tone), or error message
    uint16_t auto_hide_ms = 0;         // > 0 auto-hides (generation-guarded)
    // Listening only; replaces the two texts. Typed words are muted, pending ones take the tone of their confidence,
    // the last pending one is underlined, and rows 2 and 3 list the tail alternatives. Copied by set().
    const HudSnapshot *live = nullptr;
};

// Native macOS non-activating floating HUD backed by an accessory NSApplication on the main thread: a fixed
// 340 x 68 pt pill with a level/status zone on the left and three text rows that never move (row 1: typed and pending
// words; rows 2 and 3: the model's runner-up endings with their share, or a dash).
// Must be constructed, run(), and destroyed on the main thread; all setters and stop() are thread-safe.
class Hud {
    struct State;
    std::shared_ptr<State> state_;

  public:
    Hud();
    Hud(const Hud &) = delete;
    Hud &operator=(const Hud &) = delete;
    ~Hud();

    void set(HudState state, const HudUpdate &update = {});
    // Real-time audio-thread safe (~33 Hz throttled); immediate no-op when hidden.
    void set_level(float rms);
    // How decided the model is about the pending words, in [0, 1]: tints the bars of the next level updates green
    // (>= 0.85), amber, or coral (< 0.55). Safe from any thread; costs one atomic store.
    void set_decidedness(float decidedness);
    // Scopes macOS NSActivityLatencyCritical strictly to active dictation sessions (App Nap resumes when idle).
    void set_session_active(bool active);
    void run();
    void stop();
};
} // namespace dictate
