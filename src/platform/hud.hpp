#pragma once
#include <cstdint>
#include <memory>
#include <string_view>

namespace dictate {
enum class HudState : uint8_t {
    hidden,
    listening,  // Mic open, quiet / below -40 dBFS gate, awaiting speech
    speaking,   // Active speech (>= -40 dBFS) and/or live uncommitted pending words
    committing, // Words settled / session finalized (brief green confirmation)
    cancelled,  // Aborted via Esc, stall, or busy error (auto-hides after 850 ms)
};

struct HudTelemetry {
    std::string_view preview{}; // Live uncommitted pending words (or final committed tail)
    float confidence = -1.f;    // Mean token softmax probability in [0, 1]; < 0 hides dot
    float latency_ms = -1.f;    // Last inference pass total ms; < 0 hides latency readout
    std::string_view backend{}; // Hardware tag ("ANE", "MLX"); empty hides micro-badge
    float rms = -1.f;           // Optional linear RMS [0, 1]; < 0 keeps last set_level() value
    uint16_t auto_hide_ms = 0;  // > 0 auto-hides (generation-guarded); cancelled defaults to 850 ms
};

// Native macOS non-activating floating HUD backed by an accessory NSApplication on the main thread.
// Must be constructed, run(), and destroyed on the main thread; set(), set_level(), and stop() are safe from any thread.
class Hud {
    struct State;
    std::shared_ptr<State> state_;

  public:
    Hud();
    Hud(const Hud &) = delete;
    Hud &operator=(const Hud &) = delete;
    ~Hud();

    void set(HudState state, const HudTelemetry &telemetry = {});
    // Real-time audio-thread safe (~20 Hz throttled); immediate no-op when hidden.
    void set_level(float rms);
    void run();
    void stop();
};
} // namespace dictate
