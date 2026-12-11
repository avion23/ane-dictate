#include "asr/whistle/frontend.hpp"

#include "ane/fp16.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace whistle {
namespace {
constexpr double pi = 3.14159265358979323846;
double to_mel(double f) {
    return f < 1000 ? f * 3 / 200 : 15 + std::log(std::max(f, 1e-9) / 1000) * 27 / std::log(6.4);
}
double to_hz(double m) { return m < 15 ? m * 200 / 3 : 1000 * std::exp((m - 15) * std::log(6.4) / 27); }
double linspace(double a, double b, size_t n, size_t i) { return i + 1 == n ? b : a + double(i) * ((b - a) / double(n - 1)); }
} // namespace

Frontend::Frontend()
    : setup_(vDSP_create_fftsetup(9, kFFTRadix2), vDSP_destroy_fftsetup), window_(window),
      bank_(bins * mels), frame_(fft), split_(fft + 32), power_(frames * bins) {
    static_assert(fft == 1 << 9);
    if (!setup_)
        throw std::runtime_error("vDSP FFT setup failed");
    for (size_t i = 0; i < window; ++i)
        window_[i] = float(0.5 - 0.5 * std::cos(2 * pi * double(i) / double(window - 1)));
    double points[mels + 2];
    for (size_t i = 0; i < mels + 2; ++i)
        points[i] = to_hz(linspace(0, to_mel(rate / 2.0), mels + 2, i));
    for (size_t k = 0; k < bins; ++k) {
        const double f = linspace(0, rate / 2.0, bins, k);
        for (size_t m = 0; m < mels; ++m) {
            const double lo = points[m], mid = points[m + 1], hi = points[m + 2];
            const double w = std::max(0.0, std::min((f - lo) / (mid - lo), (hi - f) / (hi - mid)));
            bank_[k * mels + m] = float(w * 2 / (hi - lo));
        }
    }
}

size_t Frontend::operator()(const float *samples, size_t n, float *mel) {
    if (!samples || !mel || n < hop || n > max_samples)
        throw std::invalid_argument("expected 160 to 480000 samples (10 ms to 30 s)");
    if (!dictate::ane_io::all_finite(samples, n))
        throw std::invalid_argument("audio samples must be finite and within float32 power range");
    const size_t count = n / hop + 1, valid = n / hop;
    // vDSP_fft_zrip (macOS 27, M4) takes a path twice as slow and rounded differently when both halves are 64-byte
    // aligned, which malloc decides per launch; a fixed layout with im 16 bytes off keeps the features reproducible.
    float *const re = split_.data() + (64 - reinterpret_cast<uintptr_t>(split_.data()) % 64) % 64 / sizeof(float),
                 *const im = re + fft / 2 + 4;
    DSPSplitComplex split{re, im};
    for (size_t f = 0; f < count; ++f) {
        const ptrdiff_t start = ptrdiff_t(f * hop) - ptrdiff_t(window / 2);
        const size_t lo = size_t(std::max<ptrdiff_t>(0, -start));
        const size_t hi = size_t(std::clamp<ptrdiff_t>(ptrdiff_t(n) - start, 0, ptrdiff_t(window)));
        std::fill(frame_.begin(), frame_.end(), 0.f);
        if (hi > lo)
            vDSP_vmul(samples + (start + ptrdiff_t(lo)), 1, window_.data() + lo, 1, frame_.data() + lo, 1, hi - lo);
        vDSP_ctoz(reinterpret_cast<const DSPComplex *>(frame_.data()), 2, &split, 1, fft / 2);
        vDSP_fft_zrip(setup_.get(), &split, 1, 9, kFFTDirection_Forward);
        float *p = power_.data() + f * bins;
        p[0] = 0.25f * re[0] * re[0];
        p[fft / 2] = 0.25f * im[0] * im[0];
        for (size_t k = 1; k < fft / 2; ++k)
            p[k] = 0.25f * (re[k] * re[k] + im[k] * im[k]);
    }
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasTrans, int(mels), int(count), int(bins), 1.f, bank_.data(),
                int(mels), power_.data(), int(bins), 0.f, mel, int(frames));
    const int len = int(count);
    const double scale = 1.0 / double(std::max<size_t>(valid, 1)), dof = 1.0 / double(std::max<size_t>(valid, 2) - 1);
    for (size_t m = 0; m < mels; ++m) {
        float *row = mel + m * frames;
        const float floor = 0x1p-24f;
        vDSP_vsadd(row, 1, &floor, row, 1, count);
        vvlogf(row, row, &len);
        double mean = 0, var = 0;
        for (size_t t = 0; t < valid; ++t)
            mean += row[t];
        mean *= scale;
        for (size_t t = 0; t < valid; ++t)
            var += (row[t] - mean) * (row[t] - mean);
        // A NaN/Inf sample, or one whose power overflows float32 (including in the trailing partial hop covered by
        // frame `valid`), leaves a non-finite log-mel and must fail loudly.
        if (!std::isfinite(var) || !std::isfinite(row[valid]))
            throw std::invalid_argument("audio samples must be finite and within float32 power range");
        const double inv = 1 / (std::sqrt(var * dof) + 1e-5);
        for (size_t t = 0; t < valid; ++t)
            row[t] = float((row[t] - mean) * inv);
        std::fill(row + valid, row + frames, 0.f);
    }
    return valid;
}
} // namespace whistle
