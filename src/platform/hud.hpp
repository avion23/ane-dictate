#pragma once
#include <cstdint>
#include <memory>
#include <string_view>

namespace dictate {
enum class HudState : uint8_t { hidden, listening, cancelled };

// Native macOS non-activating floating HUD backed by an accessory NSApplication on the main thread.
// Must be constructed, run(), and destroyed on the main thread; set() and stop() are safe from any thread.
class Hud {
    struct State;
    std::shared_ptr<State> state_;

  public:
    Hud();
    Hud(const Hud &) = delete;
    Hud &operator=(const Hud &) = delete;
    ~Hud();

    // `confidence` in [0, 1] tints and sizes the subtle confidence hairline while showing live pending words;
    // pass < 0 to hide the hairline (e.g. idle "Listening..." or "Cancelled").
    void set(HudState state, std::string_view preview = {}, float confidence = -1.f);
    void run();
    void stop();
};
} // namespace dictate
