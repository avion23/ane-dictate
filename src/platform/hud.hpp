#pragma once
#include "core/hud_state.hpp"
#include "core/realtime.hpp"
#include "core/stream.hpp"

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string_view>

namespace dictate {
struct HudUpdate {
    std::string_view committed_text{}; // Recent committed tail (muted tone)
    std::string_view pending_text{};   // Uncommitted live words (crisp label tone), or error message
    uint16_t auto_hide_ms = 0;         // > 0 auto-hides (generation-guarded)
    // Listening only; replaces the two texts. Typed words are muted, pending ones take the tone of their confidence,
    // and the last pending one is underlined. Copied by set().
    const HudSnapshot *live = nullptr;
};

enum class HudPresentation : uint8_t {
    onscreen,   // Normal floating non-activating capsule at top-center of active display
    background, // Offscreen, 0-alpha, non-activating panel for background tests (zero visual/focus disruption)
};

// Native macOS non-activating floating HUD backed by an accessory NSApplication on the main thread: a fixed
// 300 x 38 pt capsule with a level/status zone on the left and one text row that never moves (typed and pending words).
// Must be constructed, run(), and destroyed on the main thread.
// Thread-safety contract: set() is single-producer; set_level()/set_decidedness() are wait-free and MUST NOT run
// concurrently with ~Hud() (callers must stop/quiesce audio callbacks before destroying Hud). stop() is thread-safe.
class Hud {
    struct State;
    std::shared_ptr<State> state_;
    std::atomic<State *> raw_state_{nullptr};

  public:
    explicit Hud(HudPresentation presentation = HudPresentation::onscreen);
    Hud(const Hud &) = delete;
    Hud &operator=(const Hud &) = delete;
    ~Hud();

    void set(HudState state, const HudUpdate &update = {});
    // Real-time audio-thread safe (~33 Hz throttled); immediate no-op when hidden.
    void set_level(float rms) noexcept DICTATE_NONBLOCKING;
    // How decided the model is about the pending words, in [0, 1]: tints the bars of the next level updates green
    // (>= 0.85), amber, or coral (< 0.55). Safe from any thread; costs one atomic store.
    void set_decidedness(float decidedness) noexcept DICTATE_NONBLOCKING;
    // Scopes macOS NSActivityLatencyCritical strictly to active dictation sessions (App Nap resumes when idle).
    void set_session_active(bool active);
    // Invoked on the main thread when macOS enters system sleep (e.g. MacBook lid close) so active capture stops.
    void set_sleep_callback(std::function<void()> on_sleep);
    void run();
    void stop();
};
} // namespace dictate
