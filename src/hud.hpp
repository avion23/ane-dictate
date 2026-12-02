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

    void set(HudState state, std::string_view preview = {});
    void run();
    void stop();
};
} // namespace dictate
