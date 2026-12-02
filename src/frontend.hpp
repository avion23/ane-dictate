#pragma once
#include <Accelerate/Accelerate.h>
#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace whistle {
inline constexpr size_t rate = 16000, mels = 80, window = 400, hop = 160, fft = 512, bins = fft / 2 + 1;
inline constexpr size_t max_samples = 30 * rate, frames = max_samples / hop + 1;

std::vector<float> read_wav(const std::string &path);

class Frontend {
    std::unique_ptr<OpaqueFFTSetup, decltype(&vDSP_destroy_fftsetup)> setup_;
    std::vector<float> window_, bank_, frame_, split_, power_;

  public:
    Frontend();
    // Normalized log-mel [mels][frames], zero beyond the valid frames; returns n / hop.
    size_t operator()(const float *samples, size_t n, float *mel);
};
} // namespace whistle
