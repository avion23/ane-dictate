#pragma once
#include "core/types.hpp"

#include <cstddef>
#include <string>
#include <vector>

namespace dictate {
// Mono 16 kHz PCM16 or float32 samples of a RIFF/WAVE file, in [-1, 1) for PCM16.
std::vector<float> read_wav(const std::string &path);

// True for a recording that cannot hold speech: shorter than 0.15 s (an accidental key tap) or with every 100 ms
// frame below -40 dBFS (quiet room tone or soft breathing that per-utterance mel norm would amplify into filler words).
bool is_silent(const std::vector<float> &samples);

// True when `samples` ends with at least `tail_samples` of quiet relative to the window's active speech level,
// signalling a pause where the held-back last word of live dictation is safe to commit.
bool trailing_silence(const std::vector<float> &samples, size_t tail_samples);
} // namespace dictate
