#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace dictate::simd {
// Per-row symmetric INT8 matrix [rows][cols] with row dequantization scales and optional per-row bias (cols % 16 == 0).
struct Matrix8 {
    std::vector<int8_t> w;
    std::vector<float> scale, bias; // bias may be empty for bias-free projections
    size_t rows = 0, cols = 0;
};

// Quantizes float32 x[n] into symmetric int8 q[n] and returns its scale (n % 16 == 0); returns 0 and
// all-zero q for a peak magnitude below 2^-100 (in particular all-zero input).
float quantize_vec(const float *x, int8_t *q, size_t n);

// Quantizes row-major float32 w[rows][cols] into per-row symmetric INT8 (cols % 16 == 0); bias may be nullptr.
Matrix8 quantize_matrix(const float *w, const float *bias, size_t rows, size_t cols);

// Dequantizes row `row` of `m` into float32 out[m.cols] via NEON (cols % 16 == 0).
void dequantize_row(const Matrix8 &m, size_t row, float *out);

// y[rows] = (bias[r] +) (scale[r] * x_scale) * (w[r] . x) via NEON SDOT (vdotq_s32). A matrix of at least 2^21
// weights is split across min(lanes, 4) P-cores; a smaller one runs on the calling thread whatever `lanes` is.
void gemv8(const Matrix8 &m, const int8_t *x, float x_scale, float *y, size_t lanes = 1);

// P-core lane count clamped to [1, 6] for interactive GCD dispatch.
size_t perf_lanes();
} // namespace dictate::simd
