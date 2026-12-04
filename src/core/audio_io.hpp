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

// True for a recording that cannot hold speech: shorter than 0.15 s or lacking sustained speech-band energy.
bool is_silent(const float *samples, size_t n);
bool is_silent(const std::vector<float> &samples);

// True when `samples` ends with at least `tail_samples` of quiet (< ~-43 dBFS and silent).
bool trailing_silence(const float *samples, size_t n, size_t tail_samples);
bool trailing_silence(const std::vector<float> &samples, size_t tail_samples);
} // namespace dictate
