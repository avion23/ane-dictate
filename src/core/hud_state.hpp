#pragma once

#include <cstdint>

namespace dictate {

enum class HudState : uint8_t {
    hidden,
    listening,  // Mic open; 5-bar waveform breathes quietly below gate or tracks speech RMS, tinted by decidedness
    finalizing, // Stop pressed ("Finishing…"); subtle spinner revealed only if finalizing takes > 100 ms
    committing, // Session finalized cleanly (green check + "Done")
    cancelled,  // Aborted via Esc (muted xmark + "Cancelled")
    error,      // Actionable microphone/recorder error (orange alert + message)
};

} // namespace dictate
