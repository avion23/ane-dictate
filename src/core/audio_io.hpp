#pragma once
#include "core/types.hpp"

#include <cstddef>
#include <string>
#include <vector>

namespace dictate {
// Mono 16 kHz PCM16 or float32 samples of a RIFF/WAVE file, in [-1, 1) for PCM16.
std::vector<float> read_wav(const std::string &path);

// Appends src[0..n) to `dst` as valid samples: NaN becomes 0 and everything else is clamped to [-1, 1], so audio from
// a float capture path cannot carry a non-finite value into the detectors or the model.
void append_sanitized(std::vector<float> &dst, const float *src, size_t n);

// True for a recording that cannot hold speech: shorter than 0.15 s or without 3 active 20 ms frames within 70 ms
// (>= -60 dBFS AC RMS above ~90 Hz). Clicks of up to 20 ms, 50/60 Hz hum and a DC offset of any level are silent.
bool is_silent(const float *samples, size_t n);
bool is_silent(const std::vector<float> &samples);

// True when `samples` ends with `tail_samples` of pause: below -43 dBFS and either silent or steady ambient noise
// more than 5.5x quieter than the audio before it. Quiet speech (>= -60 dBFS, syllable-modulated) is not a pause.
bool trailing_silence(const float *samples, size_t n, size_t tail_samples);
bool trailing_silence(const std::vector<float> &samples, size_t tail_samples);
} // namespace dictate
