#pragma once
#include <Accelerate/Accelerate.h>
#include <cstddef>
#include <memory>
#include <vector>

namespace whistle {
inline constexpr size_t rate = 16000, mels = 80, window = 400, hop = 160, fft = 512, bins = fft / 2 + 1;
inline constexpr size_t max_samples = 30 * rate, frames = max_samples / hop + 1;

class Frontend {
    std::unique_ptr<OpaqueFFTSetup, decltype(&vDSP_destroy_fftsetup)> setup_;
    std::vector<float> window_, bank_, frame_, split_, power_;

  public:
    Frontend();
    // Normalized log-mel [mels][frames], finite and zero beyond the valid frames; returns n / hop. Throws
    // std::invalid_argument for a length outside 160 .. 480000 or samples that are non-finite or overflow float32 power.
    size_t operator()(const float *samples, size_t n, float *mel);
};
} // namespace whistle
