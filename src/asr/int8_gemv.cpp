#include "asr/gemv_internal.hpp"

#include <algorithm>
#include <arm_neon.h>
#include <cmath>
#include <cstring>
#include <dispatch/dispatch.h>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <sys/sysctl.h>

namespace dictate::simd {
using detail::all_zero_scales;
using detail::gemm_batch_blk;
using detail::gemm_chunk_rows;
using detail::i8mm_pair_hi;
using detail::i8mm_pair_lo;
using detail::kMaxLanes;
using detail::kParallelMinWeights;
using detail::static_chunk_rows;
using detail::stream_chunk_rows;
using detail::validate_k_q4;

namespace {

void validate_k(size_t k, const char *ctx) {
    if (k == 0 || (k % 16u) != 0 || k > max_k) {
        throw std::invalid_argument(std::string(ctx) + ": K must be a positive multiple of 16 <= " +
                                    std::to_string(max_k));
    }
}

void validate_matrix_shape(const Matrix8View &m, const char *ctx) {
    validate_k(m.cols, ctx);
    if (m.rows > 0 && m.cols > std::numeric_limits<size_t>::max() / m.rows)
        throw std::invalid_argument(std::string(ctx) + ": rows * cols overflow");
}

void validate_gemm_shape(const Matrix8View &m, size_t batch, const char *ctx) {
    validate_matrix_shape(m, ctx);
    if (batch > 0 && m.rows > 0 &&
        (batch > std::numeric_limits<size_t>::max() / m.rows ||
         m.cols > std::numeric_limits<size_t>::max() / (batch * m.rows))) {
        throw std::invalid_argument(std::string(ctx) + ": batch * rows * cols overflow");
    }
}

// Single-row sequential-stream NEON SDOT kernel (128 B = 1 Apple Silicon cache line per iteration).
// Keeps the L2 hardware prefetcher locked onto a single contiguous stream across DRAM-cold matrices (e.g., 128 MiB/tok
// Cohere 2.0B weights) with 0 register spills and full 4-pipe SDOT saturation.
template <bool HasBias>
void dot_row_r1(const int8_t *__restrict__ w, const float *__restrict__ scale, const float *__restrict__ bias,
                const int8_t *__restrict__ x, float x_scale, size_t cols, float *__restrict__ y) {
    int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0), a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
    size_t c = 0;
    for (; c + 128 <= cols; c += 128) {
        a0 = vdotq_s32(a0, vld1q_s8(w + c), vld1q_s8(x + c));
        a1 = vdotq_s32(a1, vld1q_s8(w + c + 16), vld1q_s8(x + c + 16));
        a2 = vdotq_s32(a2, vld1q_s8(w + c + 32), vld1q_s8(x + c + 32));
        a3 = vdotq_s32(a3, vld1q_s8(w + c + 48), vld1q_s8(x + c + 48));
        a0 = vdotq_s32(a0, vld1q_s8(w + c + 64), vld1q_s8(x + c + 64));
        a1 = vdotq_s32(a1, vld1q_s8(w + c + 80), vld1q_s8(x + c + 80));
        a2 = vdotq_s32(a2, vld1q_s8(w + c + 96), vld1q_s8(x + c + 96));
        a3 = vdotq_s32(a3, vld1q_s8(w + c + 112), vld1q_s8(x + c + 112));
    }
    for (; c + 64 <= cols; c += 64) {
        a0 = vdotq_s32(a0, vld1q_s8(w + c), vld1q_s8(x + c));
        a1 = vdotq_s32(a1, vld1q_s8(w + c + 16), vld1q_s8(x + c + 16));
        a2 = vdotq_s32(a2, vld1q_s8(w + c + 32), vld1q_s8(x + c + 32));
        a3 = vdotq_s32(a3, vld1q_s8(w + c + 48), vld1q_s8(x + c + 48));
    }
    for (; c < cols; c += 16)
        a0 = vdotq_s32(a0, vld1q_s8(w + c), vld1q_s8(x + c));
    const int32_t sum = vaddvq_s32(vaddq_s32(vaddq_s32(a0, a1), vaddq_s32(a2, a3)));
    const double prod = double(sum) * (double(scale[0]) * double(x_scale));
    if constexpr (HasBias)
        y[0] = float(double(bias[0]) + prod);
    else
        y[0] = float(prod);
}

// 2-row x 128 B cache-line NEON SDOT kernel for wide matrices (cols >= 1024).
// Halves L1D x-vector loads vs 1-row while keeping only 2 contiguous streams per core (12 across 6 P-cores)
// so Apple Silicon's L2/DRAM stream prefetcher stays saturated across DRAM-cold decoder weights.
template <bool HasBias>
void dot_rows2_r2(const int8_t *__restrict__ w, const float *__restrict__ scale, const float *__restrict__ bias,
                  const int8_t *__restrict__ x, float x_scale, size_t cols, float *__restrict__ y) {
    int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0), a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
    int32x4_t b0 = vdupq_n_s32(0), b1 = vdupq_n_s32(0), b2 = vdupq_n_s32(0), b3 = vdupq_n_s32(0);
    const int8_t *w0 = w;
    const int8_t *w1 = w0 + cols;
    size_t c = 0;
    for (; c + 128 <= cols; c += 128) {
        const int8x16_t x0 = vld1q_s8(x + c), x1 = vld1q_s8(x + c + 16);
        const int8x16_t x2 = vld1q_s8(x + c + 32), x3 = vld1q_s8(x + c + 48);
        a0 = vdotq_s32(a0, vld1q_s8(w0 + c), x0);
        a1 = vdotq_s32(a1, vld1q_s8(w0 + c + 16), x1);
        a2 = vdotq_s32(a2, vld1q_s8(w0 + c + 32), x2);
        a3 = vdotq_s32(a3, vld1q_s8(w0 + c + 48), x3);
        b0 = vdotq_s32(b0, vld1q_s8(w1 + c), x0);
        b1 = vdotq_s32(b1, vld1q_s8(w1 + c + 16), x1);
        b2 = vdotq_s32(b2, vld1q_s8(w1 + c + 32), x2);
        b3 = vdotq_s32(b3, vld1q_s8(w1 + c + 48), x3);

        const int8x16_t x4 = vld1q_s8(x + c + 64), x5 = vld1q_s8(x + c + 80);
        const int8x16_t x6 = vld1q_s8(x + c + 96), x7 = vld1q_s8(x + c + 112);
        a0 = vdotq_s32(a0, vld1q_s8(w0 + c + 64), x4);
        a1 = vdotq_s32(a1, vld1q_s8(w0 + c + 80), x5);
        a2 = vdotq_s32(a2, vld1q_s8(w0 + c + 96), x6);
        a3 = vdotq_s32(a3, vld1q_s8(w0 + c + 112), x7);
        b0 = vdotq_s32(b0, vld1q_s8(w1 + c + 64), x4);
        b1 = vdotq_s32(b1, vld1q_s8(w1 + c + 80), x5);
        b2 = vdotq_s32(b2, vld1q_s8(w1 + c + 96), x6);
        b3 = vdotq_s32(b3, vld1q_s8(w1 + c + 112), x7);
    }
    for (; c + 64 <= cols; c += 64) {
        const int8x16_t x0 = vld1q_s8(x + c), x1 = vld1q_s8(x + c + 16);
        const int8x16_t x2 = vld1q_s8(x + c + 32), x3 = vld1q_s8(x + c + 48);
        a0 = vdotq_s32(a0, vld1q_s8(w0 + c), x0);
        a1 = vdotq_s32(a1, vld1q_s8(w0 + c + 16), x1);
        a2 = vdotq_s32(a2, vld1q_s8(w0 + c + 32), x2);
        a3 = vdotq_s32(a3, vld1q_s8(w0 + c + 48), x3);
        b0 = vdotq_s32(b0, vld1q_s8(w1 + c), x0);
        b1 = vdotq_s32(b1, vld1q_s8(w1 + c + 16), x1);
        b2 = vdotq_s32(b2, vld1q_s8(w1 + c + 32), x2);
        b3 = vdotq_s32(b3, vld1q_s8(w1 + c + 48), x3);
    }
    for (; c < cols; c += 16) {
        const int8x16_t xv = vld1q_s8(x + c);
        a0 = vdotq_s32(a0, vld1q_s8(w0 + c), xv);
        b0 = vdotq_s32(b0, vld1q_s8(w1 + c), xv);
    }
    const int32x4_t s0 = vaddq_s32(vaddq_s32(a0, a1), vaddq_s32(a2, a3));
    const int32x4_t s1 = vaddq_s32(vaddq_s32(b0, b1), vaddq_s32(b2, b3));
    const int32x4_t p = vpaddq_s32(s0, s1);
    const int32x2_t sum2 = vget_low_s32(vpaddq_s32(p, p));
    const float64x2_t sum_d = vcvtq_f64_s64(vmovl_s32(sum2));
    const float64x2_t sw_d = vcvt_f64_f32(vld1_f32(scale));
    const float64x2_t sx_d = vdupq_n_f64(double(x_scale));
    float64x2_t out_d = vmulq_f64(sum_d, vmulq_f64(sw_d, sx_d));
    if constexpr (HasBias)
        out_d = vaddq_f64(vcvt_f64_f32(vld1_f32(bias)), out_d);
    vst1_f32(y, vcvt_f32_f64(out_d));
}

// 4-row x 4-accumulator NEON SDOT kernel (used by gemm8 single-batch tail and compact L2-hot matrices).
template <bool HasBias>
void dot_rows8_r4(const int8_t *__restrict__ w, const float *__restrict__ scale, const float *__restrict__ bias,
                  const int8_t *__restrict__ x, float x_scale, size_t cols, float *__restrict__ y) {
    int32x4_t a0 = vdupq_n_s32(0), b0 = vdupq_n_s32(0), c0 = vdupq_n_s32(0), d0 = vdupq_n_s32(0);
    int32x4_t a1 = vdupq_n_s32(0), b1 = vdupq_n_s32(0), c1 = vdupq_n_s32(0), d1 = vdupq_n_s32(0);
    int32x4_t a2 = vdupq_n_s32(0), b2 = vdupq_n_s32(0), c2 = vdupq_n_s32(0), d2 = vdupq_n_s32(0);
    int32x4_t a3 = vdupq_n_s32(0), b3 = vdupq_n_s32(0), c3 = vdupq_n_s32(0), d3 = vdupq_n_s32(0);

    const int8_t *w0 = w;
    const int8_t *w1 = w0 + cols;
    const int8_t *w2 = w1 + cols;
    const int8_t *w3 = w2 + cols;

    size_t c = 0;
    for (; c + 64 <= cols; c += 64) {
        const int8x16_t x0 = vld1q_s8(x + c), x1 = vld1q_s8(x + c + 16);
        const int8x16_t x2 = vld1q_s8(x + c + 32), x3 = vld1q_s8(x + c + 48);
        a0 = vdotq_s32(a0, vld1q_s8(w0 + c), x0);
        b0 = vdotq_s32(b0, vld1q_s8(w0 + c + 16), x1);
        c0 = vdotq_s32(c0, vld1q_s8(w0 + c + 32), x2);
        d0 = vdotq_s32(d0, vld1q_s8(w0 + c + 48), x3);

        a1 = vdotq_s32(a1, vld1q_s8(w1 + c), x0);
        b1 = vdotq_s32(b1, vld1q_s8(w1 + c + 16), x1);
        c1 = vdotq_s32(c1, vld1q_s8(w1 + c + 32), x2);
        d1 = vdotq_s32(d1, vld1q_s8(w1 + c + 48), x3);

        a2 = vdotq_s32(a2, vld1q_s8(w2 + c), x0);
        b2 = vdotq_s32(b2, vld1q_s8(w2 + c + 16), x1);
        c2 = vdotq_s32(c2, vld1q_s8(w2 + c + 32), x2);
        d2 = vdotq_s32(d2, vld1q_s8(w2 + c + 48), x3);

        a3 = vdotq_s32(a3, vld1q_s8(w3 + c), x0);
        b3 = vdotq_s32(b3, vld1q_s8(w3 + c + 16), x1);
        c3 = vdotq_s32(c3, vld1q_s8(w3 + c + 32), x2);
        d3 = vdotq_s32(d3, vld1q_s8(w3 + c + 48), x3);
    }
    for (; c < cols; c += 16) {
        const int8x16_t x0 = vld1q_s8(x + c);
        a0 = vdotq_s32(a0, vld1q_s8(w0 + c), x0);
        a1 = vdotq_s32(a1, vld1q_s8(w1 + c), x0);
        a2 = vdotq_s32(a2, vld1q_s8(w2 + c), x0);
        a3 = vdotq_s32(a3, vld1q_s8(w3 + c), x0);
    }

    const int32x4_t s0 = vaddq_s32(vaddq_s32(a0, b0), vaddq_s32(c0, d0));
    const int32x4_t s1 = vaddq_s32(vaddq_s32(a1, b1), vaddq_s32(c1, d1));
    const int32x4_t s2 = vaddq_s32(vaddq_s32(a2, b2), vaddq_s32(c2, d2));
    const int32x4_t s3 = vaddq_s32(vaddq_s32(a3, b3), vaddq_s32(c3, d3));
    const int32x4_t sum4 = vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));
    const float32x4_t vscale = vld1q_f32(scale);
    const float64x2_t sw_lo = vcvt_f64_f32(vget_low_f32(vscale));
    const float64x2_t sw_hi = vcvt_high_f64_f32(vscale);
    const float64x2_t sx_d = vdupq_n_f64(double(x_scale));
    float64x2_t out_lo = vmulq_f64(vcvtq_f64_s64(vmovl_s32(vget_low_s32(sum4))), vmulq_f64(sw_lo, sx_d));
    float64x2_t out_hi = vmulq_f64(vcvtq_f64_s64(vmovl_high_s32(sum4)), vmulq_f64(sw_hi, sx_d));
    if constexpr (HasBias) {
        const float32x4_t vbias = vld1q_f32(bias);
        out_lo = vaddq_f64(vcvt_f64_f32(vget_low_f32(vbias)), out_lo);
        out_hi = vaddq_f64(vcvt_high_f64_f32(vbias), out_hi);
    }
    vst1q_f32(y, vcvt_high_f32_f64(vcvt_f32_f64(out_lo), out_hi));
}

// 4-row x T-batch NEON SDOT microkernel for cache-blocked gemm8 (T in {2, 4, 6}).
// Kept out-of-line with pre-hoisted batch pointers so clang keeps all 24 accumulators + 4 weights + 1 input
// in registers (29/32 regs, 0 stack spills) without serial pointer-chasing adds inside the K loop.
template <size_t T, bool HasBias>
__attribute__((noinline)) void dot_tile_4xT(const int8_t *__restrict__ w, const float *__restrict__ scale,
                                            const float *__restrict__ bias, const int8_t *__restrict__ x,
                                            const float *__restrict__ x_scale, size_t cols, size_t y_stride,
                                            float *__restrict__ y) {
    int32x4_t acc0[T], acc1[T], acc2[T], acc3[T];
    const int8_t *xp[T];
    for (size_t t = 0; t < T; ++t) {
        acc0[t] = vdupq_n_s32(0);
        acc1[t] = vdupq_n_s32(0);
        acc2[t] = vdupq_n_s32(0);
        acc3[t] = vdupq_n_s32(0);
        xp[t] = x + t * cols;
    }

    const int8_t *w0 = w;
    const int8_t *w1 = w0 + cols;
    const int8_t *w2 = w1 + cols;
    const int8_t *w3 = w2 + cols;

    for (size_t c = 0; c < cols; c += 16) {
        const int8x16_t vw0 = vld1q_s8(w0 + c);
        const int8x16_t vw1 = vld1q_s8(w1 + c);
        const int8x16_t vw2 = vld1q_s8(w2 + c);
        const int8x16_t vw3 = vld1q_s8(w3 + c);
        for (size_t t = 0; t < T; ++t) {
            const int8x16_t vx = vld1q_s8(xp[t] + c);
            acc0[t] = vdotq_s32(acc0[t], vw0, vx);
            acc1[t] = vdotq_s32(acc1[t], vw1, vx);
            acc2[t] = vdotq_s32(acc2[t], vw2, vx);
            acc3[t] = vdotq_s32(acc3[t], vw3, vx);
        }
    }

    const float32x4_t vscale = vld1q_f32(scale);
    const float64x2_t sw_lo = vcvt_f64_f32(vget_low_f32(vscale));
    const float64x2_t sw_hi = vcvt_high_f64_f32(vscale);
    float32x4_t vbias = vdupq_n_f32(0.f);
    float64x2_t vbias_lo = vdupq_n_f64(0.0), vbias_hi = vdupq_n_f64(0.0);
    if constexpr (HasBias) {
        vbias = vld1q_f32(bias);
        vbias_lo = vcvt_f64_f32(vget_low_f32(vbias));
        vbias_hi = vcvt_high_f64_f32(vbias);
    }

    for (size_t t = 0; t < T; ++t) {
        const float xs = x_scale[t];
        if (xs == 0.f) {
            vst1q_f32(y + t * y_stride, vbias);
            continue;
        }
        const int32x4_t sum4 = vpaddq_s32(vpaddq_s32(acc0[t], acc1[t]), vpaddq_s32(acc2[t], acc3[t]));
        const float64x2_t sx_d = vdupq_n_f64(double(xs));
        float64x2_t out_lo = vmulq_f64(vcvtq_f64_s64(vmovl_s32(vget_low_s32(sum4))), vmulq_f64(sw_lo, sx_d));
        float64x2_t out_hi = vmulq_f64(vcvtq_f64_s64(vmovl_high_s32(sum4)), vmulq_f64(sw_hi, sx_d));
        if constexpr (HasBias) {
            out_lo = vaddq_f64(vbias_lo, out_lo);
            out_hi = vaddq_f64(vbias_hi, out_hi);
        }
        vst1q_f32(y + t * y_stride, vcvt_high_f32_f64(vcvt_f32_f64(out_lo), out_hi));
    }
}

template <size_t T, bool HasBias>
__attribute__((noinline)) void dot_tile_1xT(const int8_t *__restrict__ w, const float *__restrict__ scale,
                                            const float *__restrict__ bias, const int8_t *__restrict__ x,
                                            const float *__restrict__ x_scale, size_t cols, size_t y_stride,
                                            float *__restrict__ y) {
    int32x4_t acc[T];
    const int8_t *xp[T];
    for (size_t t = 0; t < T; ++t) {
        acc[t] = vdupq_n_s32(0);
        xp[t] = x + t * cols;
    }
    for (size_t c = 0; c < cols; c += 16) {
        const int8x16_t vw = vld1q_s8(w + c);
        for (size_t t = 0; t < T; ++t)
            acc[t] = vdotq_s32(acc[t], vw, vld1q_s8(xp[t] + c));
    }
    const double sc = double(scale[0]);
    const double b0 = HasBias ? double(bias[0]) : 0.0;
    for (size_t t = 0; t < T; ++t) {
        const float xs = x_scale[t];
        if (xs == 0.f) {
            y[t * y_stride] = HasBias ? bias[0] : 0.f;
            continue;
        }
        const double prod = double(vaddvq_s32(acc[t])) * (sc * double(xs));
        y[t * y_stride] = HasBias ? float(b0 + prod) : float(prod);
    }
}

template <bool HasBias>
void run_rows(Matrix8View m, const int8_t *x, float x_scale, float *y, size_t r_start, size_t r_end) {
    const float *bias = HasBias ? m.bias : nullptr;
    size_t r = r_start;
    if (m.cols >= 1024) {
        for (; r + 2 <= r_end; r += 2)
            dot_rows2_r2<HasBias>(m.w + r * m.cols, m.scale + r, HasBias ? bias + r : nullptr, x, x_scale, m.cols,
                                  y + r);
        for (; r < r_end; ++r)
            dot_row_r1<HasBias>(m.w + r * m.cols, m.scale + r, HasBias ? bias + r : nullptr, x, x_scale, m.cols, y + r);
        return;
    }
    for (; r + 4 <= r_end; r += 4)
        dot_rows8_r4<HasBias>(m.w + r * m.cols, m.scale + r, HasBias ? bias + r : nullptr, x, x_scale, m.cols, y + r);
    for (; r < r_end; ++r)
        dot_row_r1<HasBias>(m.w + r * m.cols, m.scale + r, HasBias ? bias + r : nullptr, x, x_scale, m.cols, y + r);
}

struct Job {
    Matrix8View m;
    const int8_t *x;
    float x_scale;
    float *y;
    size_t chunk_rows;
    bool static_split;
    alignas(128) std::atomic<size_t> next_row;

    Job(Matrix8View m_, const int8_t *x_, float xs_, float *y_, size_t chunk_, bool static_split_ = false)
        : m(m_), x(x_), x_scale(xs_), y(y_), chunk_rows(chunk_), static_split(static_split_), next_row(0) {}
};

template <bool HasBias> void run_lane(void *ctx, size_t lane) {
    auto &p = *static_cast<Job *>(ctx);
    const Matrix8View m = p.m;
    if (p.static_split) {
        const size_t r0 = lane * p.chunk_rows;
        if (r0 < m.rows)
            run_rows<HasBias>(m, p.x, p.x_scale, p.y, r0, std::min(m.rows, r0 + p.chunk_rows));
        return;
    }
    for (;;) {
        const size_t r0 = p.next_row.fetch_add(p.chunk_rows, std::memory_order_relaxed);
        if (r0 >= m.rows)
            break;
        run_rows<HasBias>(m, p.x, p.x_scale, p.y, r0, std::min(m.rows, r0 + p.chunk_rows));
    }
}

// Choose a multiple-of-12 batch block (divisible by both 4x6 gemm8 and 4x4 gemm8_b64 tiles) so X_blk + 32 weight

template <bool HasBias>
void run_gemm_rows(Matrix8View m, const int8_t *x, const float *x_scale, size_t batch, float *y, size_t r_start,
                   size_t r_end) {
    const float *bias = HasBias ? m.bias : nullptr;
    const size_t batch_blk = gemm_batch_blk(m.cols);
    // Tile rows in 32-row L1D strips when batch spans multiple blocks (keeps single-threaded gemm8 L1D-hot too).
    const size_t row_blk = batch > batch_blk ? size_t(32) : (r_end - r_start);
    for (size_t rb0 = r_start; rb0 < r_end; rb0 += row_blk) {
        const size_t rb1 = std::min(r_end, rb0 + row_blk);
        for (size_t b0 = 0; b0 < batch; b0 += batch_blk) {
            const size_t b1 = std::min(batch, b0 + batch_blk);
            size_t r = rb0;
            for (; r + 4 <= rb1; r += 4) {
                const int8_t *wr = m.w + r * m.cols;
                const float *sr = m.scale + r;
                const float *br = HasBias ? bias + r : nullptr;
                size_t b = b0;
                for (; b + 6 <= b1; b += 6)
                    dot_tile_4xT<6, HasBias>(wr, sr, br, x + b * m.cols, x_scale + b, m.cols, m.rows,
                                             y + b * m.rows + r);
                for (; b + 4 <= b1; b += 4)
                    dot_tile_4xT<4, HasBias>(wr, sr, br, x + b * m.cols, x_scale + b, m.cols, m.rows,
                                             y + b * m.rows + r);
                for (; b + 2 <= b1; b += 2)
                    dot_tile_4xT<2, HasBias>(wr, sr, br, x + b * m.cols, x_scale + b, m.cols, m.rows,
                                             y + b * m.rows + r);
                for (; b < b1; ++b) {
                    const float xs = x_scale[b];
                    if (xs == 0.f) {
                        if constexpr (HasBias)
                            std::copy_n(br, 4, y + b * m.rows + r);
                        else
                            std::fill_n(y + b * m.rows + r, 4, 0.f);
                    } else {
                        dot_rows8_r4<HasBias>(wr, sr, br, x + b * m.cols, xs, m.cols, y + b * m.rows + r);
                    }
                }
            }
            for (; r < rb1; ++r) {
                const int8_t *wr = m.w + r * m.cols;
                const float *sr = m.scale + r;
                const float *br = HasBias ? bias + r : nullptr;
                size_t b = b0;
                for (; b + 4 <= b1; b += 4)
                    dot_tile_1xT<4, HasBias>(wr, sr, br, x + b * m.cols, x_scale + b, m.cols, m.rows,
                                             y + b * m.rows + r);
                for (; b < b1; ++b) {
                    const float xs = x_scale[b];
                    if (xs == 0.f) {
                        y[b * m.rows + r] = HasBias ? br[0] : 0.f;
                    } else {
                        dot_row_r1<HasBias>(wr, sr, br, x + b * m.cols, xs, m.cols, y + b * m.rows + r);
                    }
                }
            }
        }
    }
}

struct GemmJob {
    Matrix8View m;
    const int8_t *x;
    const float *x_scale;
    size_t batch;
    float *y;
    size_t chunk_rows;
    alignas(128) std::atomic<size_t> next_row;

    GemmJob(Matrix8View m_, const int8_t *x_, const float *xs_, size_t batch_, float *y_, size_t chunk_)
        : m(m_), x(x_), x_scale(xs_), batch(batch_), y(y_), chunk_rows(chunk_), next_row(0) {}
};

template <bool HasBias> void run_gemm_lane(void *ctx, size_t /*lane*/) {
    auto &p = *static_cast<GemmJob *>(ctx);
    const Matrix8View m = p.m;
    for (;;) {
        const size_t r0 = p.next_row.fetch_add(p.chunk_rows, std::memory_order_relaxed);
        if (r0 >= m.rows)
            break;
        run_gemm_rows<HasBias>(m, p.x, p.x_scale, p.batch, p.y, r0, std::min(m.rows, r0 + p.chunk_rows));
    }
}


template <bool HasBias>
void dot_row_r1_b64(const int8_t *__restrict__ w, const float *__restrict__ scale, const float *__restrict__ bias,
                    const int8_t *__restrict__ x, const float *__restrict__ x_scales, size_t cols,
                    float *__restrict__ y) {
    double acc = 0.0;
    size_t c = 0, b = 0;
    for (; c + 64 <= cols; c += 64, ++b) {
        const int32x4_t a1 =
            vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(w + c), vld1q_s8(x + c)), vld1q_s8(w + c + 16),
                      vld1q_s8(x + c + 16));
        const int32x4_t a3 =
            vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(w + c + 32), vld1q_s8(x + c + 32)),
                      vld1q_s8(w + c + 48), vld1q_s8(x + c + 48));
        acc += double(vaddvq_s32(vaddq_s32(a1, a3))) * double(x_scales[b]);
    }
    if (c < cols) {
        int32x4_t a0 = vdupq_n_s32(0);
        for (; c < cols; c += 16)
            a0 = vdotq_s32(a0, vld1q_s8(w + c), vld1q_s8(x + c));
        acc += double(vaddvq_s32(a0)) * double(x_scales[b]);
    }
    const double prod = acc * double(scale[0]);
    if constexpr (HasBias)
        y[0] = float(double(bias[0]) + prod);
    else
        y[0] = float(prod);
}

template <bool HasBias>
void dot_rows2_r2_b64(const int8_t *__restrict__ w, const float *__restrict__ scale, const float *__restrict__ bias,
                      const int8_t *__restrict__ x, const float *__restrict__ x_scales, size_t cols,
                      float *__restrict__ y) {
    float64x2_t acc = vdupq_n_f64(0.0);
    const int8_t *w0 = w;
    const int8_t *w1 = w0 + cols;
    size_t c = 0, b = 0;
    for (; c + 128 <= cols; c += 128, b += 2) {
        const int8x16_t x0 = vld1q_s8(x + c), x1 = vld1q_s8(x + c + 16);
        const int8x16_t x2 = vld1q_s8(x + c + 32), x3 = vld1q_s8(x + c + 48);
        const int32x4_t a1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(w0 + c), x0), vld1q_s8(w0 + c + 16), x1);
        const int32x4_t a3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(w0 + c + 32), x2), vld1q_s8(w0 + c + 48), x3);
        const int32x4_t d1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(w1 + c), x0), vld1q_s8(w1 + c + 16), x1);
        const int32x4_t d3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(w1 + c + 32), x2), vld1q_s8(w1 + c + 48), x3);
        const int32x4_t pa = vpaddq_s32(vaddq_s32(a1, a3), vaddq_s32(d1, d3));
        const int32x2_t s2a = vget_low_s32(vpaddq_s32(pa, pa));
        acc = vfmaq_n_f64(acc, vcvtq_f64_s64(vmovl_s32(s2a)), double(x_scales[b]));

        const int8x16_t x4 = vld1q_s8(x + c + 64), x5 = vld1q_s8(x + c + 80);
        const int8x16_t x6 = vld1q_s8(x + c + 96), x7 = vld1q_s8(x + c + 112);
        const int32x4_t a5 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(w0 + c + 64), x4), vld1q_s8(w0 + c + 80), x5);
        const int32x4_t a7 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(w0 + c + 96), x6), vld1q_s8(w0 + c + 112), x7);
        const int32x4_t d5 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(w1 + c + 64), x4), vld1q_s8(w1 + c + 80), x5);
        const int32x4_t d7 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(w1 + c + 96), x6), vld1q_s8(w1 + c + 112), x7);
        const int32x4_t pb = vpaddq_s32(vaddq_s32(a5, a7), vaddq_s32(d5, d7));
        const int32x2_t s2b = vget_low_s32(vpaddq_s32(pb, pb));
        acc = vfmaq_n_f64(acc, vcvtq_f64_s64(vmovl_s32(s2b)), double(x_scales[b + 1]));
    }
    for (; c + 64 <= cols; c += 64, ++b) {
        const int8x16_t x0 = vld1q_s8(x + c), x1 = vld1q_s8(x + c + 16);
        const int8x16_t x2 = vld1q_s8(x + c + 32), x3 = vld1q_s8(x + c + 48);
        const int32x4_t a1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(w0 + c), x0), vld1q_s8(w0 + c + 16), x1);
        const int32x4_t a3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(w0 + c + 32), x2), vld1q_s8(w0 + c + 48), x3);
        const int32x4_t d1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(w1 + c), x0), vld1q_s8(w1 + c + 16), x1);
        const int32x4_t d3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(w1 + c + 32), x2), vld1q_s8(w1 + c + 48), x3);
        const int32x4_t p = vpaddq_s32(vaddq_s32(a1, a3), vaddq_s32(d1, d3));
        const int32x2_t s2 = vget_low_s32(vpaddq_s32(p, p));
        acc = vfmaq_n_f64(acc, vcvtq_f64_s64(vmovl_s32(s2)), double(x_scales[b]));
    }
    if (c < cols) {
        int32x4_t a0 = vdupq_n_s32(0), d0 = vdupq_n_s32(0);
        for (; c < cols; c += 16) {
            const int8x16_t xv = vld1q_s8(x + c);
            a0 = vdotq_s32(a0, vld1q_s8(w0 + c), xv);
            d0 = vdotq_s32(d0, vld1q_s8(w1 + c), xv);
        }
        const int32x4_t p = vpaddq_s32(a0, d0);
        const int32x2_t s2 = vget_low_s32(vpaddq_s32(p, p));
        acc = vfmaq_n_f64(acc, vcvtq_f64_s64(vmovl_s32(s2)), double(x_scales[b]));
    }
    float64x2_t out_d = vmulq_f64(acc, vcvt_f64_f32(vld1_f32(scale)));
    if constexpr (HasBias)
        out_d = vaddq_f64(vcvt_f64_f32(vld1_f32(bias)), out_d);
    vst1_f32(y, vcvt_f32_f64(out_d));
}

template <bool HasBias>
void dot_rows8_r4_b64(const int8_t *__restrict__ w, const float *__restrict__ scale, const float *__restrict__ bias,
                      const int8_t *__restrict__ x, const float *__restrict__ x_scales, size_t cols,
                      float *__restrict__ y) {
    float64x2_t acc_lo = vdupq_n_f64(0.0), acc_hi = vdupq_n_f64(0.0);
    const int8_t *w0 = w;
    const int8_t *w1 = w0 + cols;
    const int8_t *w2 = w1 + cols;
    const int8_t *w3 = w2 + cols;

    size_t c = 0, b = 0;
    for (; c + 64 <= cols; c += 64, ++b) {
        const int8x16_t x0 = vld1q_s8(x + c), x1 = vld1q_s8(x + c + 16);
        const int8x16_t x2 = vld1q_s8(x + c + 32), x3 = vld1q_s8(x + c + 48);
        const int32x4_t s0 = vaddq_s32(
            vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(w0 + c), x0), vld1q_s8(w0 + c + 16), x1),
            vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(w0 + c + 32), x2), vld1q_s8(w0 + c + 48), x3));
        const int32x4_t s1 = vaddq_s32(
            vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(w1 + c), x0), vld1q_s8(w1 + c + 16), x1),
            vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(w1 + c + 32), x2), vld1q_s8(w1 + c + 48), x3));
        const int32x4_t s2 = vaddq_s32(
            vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(w2 + c), x0), vld1q_s8(w2 + c + 16), x1),
            vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(w2 + c + 32), x2), vld1q_s8(w2 + c + 48), x3));
        const int32x4_t s3 = vaddq_s32(
            vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(w3 + c), x0), vld1q_s8(w3 + c + 16), x1),
            vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(w3 + c + 32), x2), vld1q_s8(w3 + c + 48), x3));
        const int32x4_t sum4 = vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));
        const double xs_d = double(x_scales[b]);
        acc_lo = vfmaq_n_f64(acc_lo, vcvtq_f64_s64(vmovl_s32(vget_low_s32(sum4))), xs_d);
        acc_hi = vfmaq_n_f64(acc_hi, vcvtq_f64_s64(vmovl_high_s32(sum4)), xs_d);
    }
    if (c < cols) {
        int32x4_t s0 = vdupq_n_s32(0), s1 = vdupq_n_s32(0), s2 = vdupq_n_s32(0), s3 = vdupq_n_s32(0);
        for (; c < cols; c += 16) {
            const int8x16_t x0 = vld1q_s8(x + c);
            s0 = vdotq_s32(s0, vld1q_s8(w0 + c), x0);
            s1 = vdotq_s32(s1, vld1q_s8(w1 + c), x0);
            s2 = vdotq_s32(s2, vld1q_s8(w2 + c), x0);
            s3 = vdotq_s32(s3, vld1q_s8(w3 + c), x0);
        }
        const int32x4_t sum4 = vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));
        const double xs_d = double(x_scales[b]);
        acc_lo = vfmaq_n_f64(acc_lo, vcvtq_f64_s64(vmovl_s32(vget_low_s32(sum4))), xs_d);
        acc_hi = vfmaq_n_f64(acc_hi, vcvtq_f64_s64(vmovl_high_s32(sum4)), xs_d);
    }

    const float32x4_t vscale = vld1q_f32(scale);
    float64x2_t out_lo = vmulq_f64(acc_lo, vcvt_f64_f32(vget_low_f32(vscale)));
    float64x2_t out_hi = vmulq_f64(acc_hi, vcvt_high_f64_f32(vscale));
    if constexpr (HasBias) {
        const float32x4_t vbias = vld1q_f32(bias);
        out_lo = vaddq_f64(vcvt_f64_f32(vget_low_f32(vbias)), out_lo);
        out_hi = vaddq_f64(vcvt_high_f64_f32(vbias), out_hi);
    }
    vst1q_f32(y, vcvt_high_f32_f64(vcvt_f32_f64(out_lo), out_hi));
}

template <size_t T, bool HasBias>
__attribute__((noinline)) void dot_tile_4xT_b64(const int8_t *__restrict__ w, const float *__restrict__ scale,
                                                const float *__restrict__ bias, const int8_t *__restrict__ x,
                                                const float *__restrict__ x_scales, size_t cols, size_t n_blocks,
                                                size_t y_stride, float *__restrict__ y) {
    // Register-clean 4xT block-64 FP64 tile (T <= 4 keeps 2*T acc + 4*T s + 4 w + 1 x <= 29/32 NEON regs, 0 spills).
    float64x2_t acc_lo[T], acc_hi[T];
    const int8_t *xp[T];
    for (size_t t = 0; t < T; ++t) {
        acc_lo[t] = vdupq_n_f64(0.0);
        acc_hi[t] = vdupq_n_f64(0.0);
        xp[t] = x + t * cols;
    }

    const int8_t *w0 = w;
    const int8_t *w1 = w0 + cols;
    const int8_t *w2 = w1 + cols;
    const int8_t *w3 = w2 + cols;

    size_t c = 0, b = 0;
    for (; c + act_block_size <= cols; c += act_block_size, ++b) {
        int32x4_t s0[T], s1[T], s2[T], s3[T];
        for (size_t t = 0; t < T; ++t) {
            s0[t] = vdupq_n_s32(0);
            s1[t] = vdupq_n_s32(0);
            s2[t] = vdupq_n_s32(0);
            s3[t] = vdupq_n_s32(0);
        }
        for (size_t cc = 0; cc < act_block_size; cc += 16) {
            const int8x16_t vw0 = vld1q_s8(w0 + c + cc);
            const int8x16_t vw1 = vld1q_s8(w1 + c + cc);
            const int8x16_t vw2 = vld1q_s8(w2 + c + cc);
            const int8x16_t vw3 = vld1q_s8(w3 + c + cc);
            for (size_t t = 0; t < T; ++t) {
                const int8x16_t vx = vld1q_s8(xp[t] + c + cc);
                s0[t] = vdotq_s32(s0[t], vw0, vx);
                s1[t] = vdotq_s32(s1[t], vw1, vx);
                s2[t] = vdotq_s32(s2[t], vw2, vx);
                s3[t] = vdotq_s32(s3[t], vw3, vx);
            }
        }
        for (size_t t = 0; t < T; ++t) {
            const int32x4_t sum4 = vpaddq_s32(vpaddq_s32(s0[t], s1[t]), vpaddq_s32(s2[t], s3[t]));
            const double xs_d = double(x_scales[t * n_blocks + b]);
            acc_lo[t] = vfmaq_n_f64(acc_lo[t], vcvtq_f64_s64(vmovl_s32(vget_low_s32(sum4))), xs_d);
            acc_hi[t] = vfmaq_n_f64(acc_hi[t], vcvtq_f64_s64(vmovl_high_s32(sum4)), xs_d);
        }
    }
    if (c < cols) {
        int32x4_t s0[T], s1[T], s2[T], s3[T];
        for (size_t t = 0; t < T; ++t) {
            s0[t] = vdupq_n_s32(0);
            s1[t] = vdupq_n_s32(0);
            s2[t] = vdupq_n_s32(0);
            s3[t] = vdupq_n_s32(0);
        }
        for (size_t cc = c; cc < cols; cc += 16) {
            const int8x16_t vw0 = vld1q_s8(w0 + cc);
            const int8x16_t vw1 = vld1q_s8(w1 + cc);
            const int8x16_t vw2 = vld1q_s8(w2 + cc);
            const int8x16_t vw3 = vld1q_s8(w3 + cc);
            for (size_t t = 0; t < T; ++t) {
                const int8x16_t vx = vld1q_s8(xp[t] + cc);
                s0[t] = vdotq_s32(s0[t], vw0, vx);
                s1[t] = vdotq_s32(s1[t], vw1, vx);
                s2[t] = vdotq_s32(s2[t], vw2, vx);
                s3[t] = vdotq_s32(s3[t], vw3, vx);
            }
        }
        for (size_t t = 0; t < T; ++t) {
            const int32x4_t sum4 = vpaddq_s32(vpaddq_s32(s0[t], s1[t]), vpaddq_s32(s2[t], s3[t]));
            const double xs_d = double(x_scales[t * n_blocks + b]);
            acc_lo[t] = vfmaq_n_f64(acc_lo[t], vcvtq_f64_s64(vmovl_s32(vget_low_s32(sum4))), xs_d);
            acc_hi[t] = vfmaq_n_f64(acc_hi[t], vcvtq_f64_s64(vmovl_high_s32(sum4)), xs_d);
        }
    }

    const float32x4_t vscale = vld1q_f32(scale);
    const float64x2_t sw_lo = vcvt_f64_f32(vget_low_f32(vscale));
    const float64x2_t sw_hi = vcvt_high_f64_f32(vscale);
    float64x2_t vbias_lo = vdupq_n_f64(0.0), vbias_hi = vdupq_n_f64(0.0);
    if constexpr (HasBias) {
        const float32x4_t vbias = vld1q_f32(bias);
        vbias_lo = vcvt_f64_f32(vget_low_f32(vbias));
        vbias_hi = vcvt_high_f64_f32(vbias);
    }

    for (size_t t = 0; t < T; ++t) {
        float64x2_t out_lo = vmulq_f64(acc_lo[t], sw_lo);
        float64x2_t out_hi = vmulq_f64(acc_hi[t], sw_hi);
        if constexpr (HasBias) {
            out_lo = vaddq_f64(vbias_lo, out_lo);
            out_hi = vaddq_f64(vbias_hi, out_hi);
        }
        vst1q_f32(y + t * y_stride, vcvt_high_f32_f64(vcvt_f32_f64(out_lo), out_hi));
    }
}

template <size_t T, bool HasBias>
__attribute__((noinline)) void dot_tile_1xT_b64(const int8_t *__restrict__ w, const float *__restrict__ scale,
                                                const float *__restrict__ bias, const int8_t *__restrict__ x,
                                                const float *__restrict__ x_scales, size_t cols, size_t n_blocks,
                                                size_t y_stride, float *__restrict__ y) {
    double acc[T];
    const int8_t *xp[T];
    for (size_t t = 0; t < T; ++t) {
        acc[t] = 0.0;
        xp[t] = x + t * cols;
    }
    for (size_t c = 0, b = 0; c < cols; c += act_block_size, ++b) {
        const size_t blk_end = std::min(cols, c + act_block_size);
        int32x4_t s[T];
        for (size_t t = 0; t < T; ++t)
            s[t] = vdupq_n_s32(0);
        for (size_t cc = c; cc < blk_end; cc += 16) {
            const int8x16_t vw = vld1q_s8(w + cc);
            for (size_t t = 0; t < T; ++t)
                s[t] = vdotq_s32(s[t], vw, vld1q_s8(xp[t] + cc));
        }
        for (size_t t = 0; t < T; ++t)
            acc[t] += double(vaddvq_s32(s[t])) * double(x_scales[t * n_blocks + b]);
    }
    const double sc = double(scale[0]);
    const double b0 = HasBias ? double(bias[0]) : 0.0;
    for (size_t t = 0; t < T; ++t) {
        if (all_zero_scales(x_scales + t * n_blocks, n_blocks)) {
            y[t * y_stride] = HasBias ? bias[0] : 0.f;
            continue;
        }
        const double prod = acc[t] * sc;
        y[t * y_stride] = HasBias ? float(b0 + prod) : float(prod);
    }
}

template <bool HasBias>
void run_rows_b64(Matrix8View m, const int8_t *x, const float *x_scales, float *y, size_t r_start, size_t r_end) {
    const float *bias = HasBias ? m.bias : nullptr;
    size_t r = r_start;
    if (m.cols >= 1024) {
        for (; r + 2 <= r_end; r += 2)
            dot_rows2_r2_b64<HasBias>(m.w + r * m.cols, m.scale + r, HasBias ? bias + r : nullptr, x, x_scales, m.cols,
                                      y + r);
        for (; r < r_end; ++r)
            dot_row_r1_b64<HasBias>(m.w + r * m.cols, m.scale + r, HasBias ? bias + r : nullptr, x, x_scales, m.cols,
                                    y + r);
        return;
    }
    for (; r + 4 <= r_end; r += 4)
        dot_rows8_r4_b64<HasBias>(m.w + r * m.cols, m.scale + r, HasBias ? bias + r : nullptr, x, x_scales, m.cols,
                                  y + r);
    for (; r < r_end; ++r)
        dot_row_r1_b64<HasBias>(m.w + r * m.cols, m.scale + r, HasBias ? bias + r : nullptr, x, x_scales, m.cols,
                                y + r);
}


__attribute__((target("i8mm"))) inline void pack_x8_panel(const int8_t *__restrict__ x, size_t cols,
                                                         int8_t *__restrict__ out) noexcept {
    const int8_t *x0 = x + 0u * cols, *x1 = x + 1u * cols;
    const int8_t *x2 = x + 2u * cols, *x3 = x + 3u * cols;
    const int8_t *x4 = x + 4u * cols, *x5 = x + 5u * cols;
    const int8_t *x6 = x + 6u * cols, *x7 = x + 7u * cols;
    int8_t *dst = out;
    for (size_t c = 0; c < cols; c += 16u, dst += 128u) {
        const int8x16_t a0 = vld1q_s8(x0 + c), b0 = vld1q_s8(x1 + c);
        const int8x16_t a1 = vld1q_s8(x2 + c), b1 = vld1q_s8(x3 + c);
        const int8x16_t a2 = vld1q_s8(x4 + c), b2 = vld1q_s8(x5 + c);
        const int8x16_t a3 = vld1q_s8(x6 + c), b3 = vld1q_s8(x7 + c);
        vst1q_s8(dst + 0u, i8mm_pair_lo(a0, b0));
        vst1q_s8(dst + 16u, i8mm_pair_hi(a0, b0));
        vst1q_s8(dst + 32u, i8mm_pair_lo(a1, b1));
        vst1q_s8(dst + 48u, i8mm_pair_hi(a1, b1));
        vst1q_s8(dst + 64u, i8mm_pair_lo(a2, b2));
        vst1q_s8(dst + 80u, i8mm_pair_hi(a2, b2));
        vst1q_s8(dst + 96u, i8mm_pair_lo(a3, b3));
        vst1q_s8(dst + 112u, i8mm_pair_hi(a3, b3));
    }
}


struct JobB64 {
    Matrix8View m;
    const int8_t *x;
    const float *x_scales;
    float *y;
    size_t chunk_rows;
    bool static_split;
    RowChunkHook hook;
    void *hook_ctx;
    alignas(128) std::atomic<size_t> next_row;

    JobB64(Matrix8View m_, const int8_t *x_, const float *xs_, float *y_, size_t chunk_, bool static_split_ = false,
           RowChunkHook hook_ = nullptr, void *hook_ctx_ = nullptr)
        : m(m_), x(x_), x_scales(xs_), y(y_), chunk_rows(chunk_), static_split(static_split_), hook(hook_),
          hook_ctx(hook_ctx_), next_row(0) {}
};

template <bool HasBias> void run_lane_b64(void *ctx, size_t lane) {
    auto &p = *static_cast<JobB64 *>(ctx);
    const Matrix8View m = p.m;
    if (p.static_split) {
        const size_t r0 = lane * p.chunk_rows;
        if (r0 < m.rows) {
            const size_t r1 = std::min(m.rows, r0 + p.chunk_rows);
            run_rows_b64<HasBias>(m, p.x, p.x_scales, p.y, r0, r1);
            if (p.hook)
                p.hook(p.hook_ctx, lane, r0, r1);
        }
        return;
    }
    for (;;) {
        const size_t r0 = p.next_row.fetch_add(p.chunk_rows, std::memory_order_relaxed);
        if (r0 >= m.rows)
            break;
        const size_t r1 = std::min(m.rows, r0 + p.chunk_rows);
        run_rows_b64<HasBias>(m, p.x, p.x_scales, p.y, r0, r1);
        if (p.hook)
            p.hook(p.hook_ctx, lane, r0, r1);
    }
}

struct GemmJobB64 {
    Matrix8View m;
    const int8_t *x;
    const float *x_scale;
    size_t batch;
    float *y;
    size_t chunk_rows;
    RowChunkHook hook;
    void *hook_ctx;
    alignas(128) std::atomic<size_t> next_row;

    GemmJobB64(Matrix8View m_, const int8_t *x_, const float *xs_, size_t batch_, float *y_, size_t chunk_,
               RowChunkHook hook_ = nullptr, void *hook_ctx_ = nullptr)
        : m(m_), x(x_), x_scale(xs_), batch(batch_), y(y_), chunk_rows(chunk_), hook(hook_), hook_ctx(hook_ctx_),
          next_row(0) {}
};

template <bool HasBias>
void run_gemm_rows_b64(Matrix8View m, const int8_t *x, const float *x_scales, size_t batch, float *y, size_t r_start,
                       size_t r_end) {
    const float *bias = HasBias ? m.bias : nullptr;
    const size_t n_blocks = act_blocks(m.cols);
    const size_t batch_blk = gemm_batch_blk(m.cols);
    const size_t row_blk = batch > batch_blk ? size_t(32) : (r_end - r_start);
    for (size_t rb0 = r_start; rb0 < r_end; rb0 += row_blk) {
        const size_t rb1 = std::min(r_end, rb0 + row_blk);
        for (size_t b0 = 0; b0 < batch; b0 += batch_blk) {
            const size_t b1 = std::min(batch, b0 + batch_blk);
            size_t r = rb0;
            for (; r + 4 <= rb1; r += 4) {
                const int8_t *wr = m.w + r * m.cols;
                const float *sr = m.scale + r;
                const float *br = HasBias ? bias + r : nullptr;
                size_t b = b0;
                for (; b + 4 <= b1; b += 4)
                    dot_tile_4xT_b64<4, HasBias>(wr, sr, br, x + b * m.cols, x_scales + b * n_blocks, m.cols, n_blocks,
                                                 m.rows, y + b * m.rows + r);
                for (; b + 2 <= b1; b += 2)
                    dot_tile_4xT_b64<2, HasBias>(wr, sr, br, x + b * m.cols, x_scales + b * n_blocks, m.cols, n_blocks,
                                                 m.rows, y + b * m.rows + r);
                for (; b < b1; ++b) {
                    const float *xs = x_scales + b * n_blocks;
                    if (all_zero_scales(xs, n_blocks)) {
                        if constexpr (HasBias)
                            std::copy_n(br, 4, y + b * m.rows + r);
                        else
                            std::fill_n(y + b * m.rows + r, 4, 0.f);
                    } else {
                        dot_rows8_r4_b64<HasBias>(wr, sr, br, x + b * m.cols, xs, m.cols, y + b * m.rows + r);
                    }
                }
            }
            for (; r < rb1; ++r) {
                const int8_t *wr = m.w + r * m.cols;
                const float *sr = m.scale + r;
                const float *br = HasBias ? bias + r : nullptr;
                size_t b = b0;
                for (; b + 4 <= b1; b += 4)
                    dot_tile_1xT_b64<4, HasBias>(wr, sr, br, x + b * m.cols, x_scales + b * n_blocks, m.cols, n_blocks,
                                                 m.rows, y + b * m.rows + r);
                for (; b < b1; ++b) {
                    const float *xs = x_scales + b * n_blocks;
                    if (all_zero_scales(xs, n_blocks))
                        y[b * m.rows + r] = HasBias ? br[0] : 0.f;
                    else
                        dot_row_r1_b64<HasBias>(wr, sr, br, x + b * m.cols, xs, m.cols, y + b * m.rows + r);
                }
            }
        }
    }
}

template <bool HasBias> void run_gemm_lane_b64(void *ctx, size_t lane) {
    auto &p = *static_cast<GemmJobB64 *>(ctx);
    const Matrix8View m = p.m;
    for (;;) {
        const size_t r0 = p.next_row.fetch_add(p.chunk_rows, std::memory_order_relaxed);
        if (r0 >= m.rows)
            break;
        const size_t r1 = std::min(m.rows, r0 + p.chunk_rows);
        run_gemm_rows_b64<HasBias>(m, p.x, p.x_scale, p.batch, p.y, r0, r1);
        if (p.hook)
            p.hook(p.hook_ctx, lane, r0, r1);
    }
}

// Balanced 2-row-aligned chunk size for lock-free dynamic stealing: targets >= 3 contiguous chunks per lane
// (or more when needed to keep chunk <= 512 rows on large vocabularies like 16,384-row lm_head) so chunk counts
// align cleanly across `lanes` without 6-lane straggler imbalance while matching dot_rows2_r2's 2-row pairing.


template <typename ParallelFn>
void gemv8_impl(Matrix8View m, const int8_t *x, float x_scale, float *y, size_t max_lanes_cap,
                size_t min_parallel_weights, bool static_split, const char *ctx, ParallelFn &&run_parallel) {
    validate_matrix_shape(m, ctx);
    if (m.rows == 0)
        return;
    if (!y)
        throw std::invalid_argument(std::string(ctx) + ": null output pointer");
    if (x_scale == 0.f) {
        if (m.bias)
            std::copy_n(m.bias, m.rows, y);
        else
            std::fill_n(y, m.rows, 0.f);
        return;
    }
    if (!m.w || !m.scale || !x)
        throw std::invalid_argument(std::string(ctx) + ": null input pointer");
    const size_t allowed = (max_lanes_cap > 1 && m.rows >= 32 && m.rows * m.cols >= min_parallel_weights)
                               ? std::min(max_lanes_cap, (m.rows + 31u) / 32u)
                               : 1;
    const size_t chunk =
        static_split ? static_chunk_rows(m.rows, allowed, m.cols >= 1024 ? 2u : 4u) : stream_chunk_rows(m.rows, allowed);
    const size_t eff = std::min(allowed, (m.rows + chunk - 1) / chunk);
    if (eff <= 1) {
        if (!m.bias)
            run_rows<false>(m, x, x_scale, y, 0, m.rows);
        else
            run_rows<true>(m, x, x_scale, y, 0, m.rows);
        return;
    }
    Job job(m, x, x_scale, y, chunk, static_split);
    run_parallel(eff, !m.bias ? &run_lane<false> : &run_lane<true>, &job);
}

template <typename ParallelFn>
void gemm8_impl(Matrix8View m, const int8_t *x, const float *x_scale, size_t batch, float *y, size_t max_lanes_cap,
                size_t min_parallel_work, const char *ctx, ParallelFn &&run_parallel) {
    validate_gemm_shape(m, batch, ctx);
    if (batch == 0 || m.rows == 0)
        return;
    if (!x_scale)
        throw std::invalid_argument(std::string(ctx) + ": null x_scale pointer");
    if (batch == 1) {
        gemv8_impl(m, x, x_scale[0], y, max_lanes_cap, min_parallel_work, /*static_split=*/false, ctx,
                   std::forward<ParallelFn>(run_parallel));
        return;
    }
    if (!m.w || !m.scale || !x || !y)
        throw std::invalid_argument(std::string(ctx) + ": null input or output pointer");
    const size_t allowed = (max_lanes_cap > 1 && m.rows >= 32 && batch * m.rows * m.cols >= min_parallel_work)
                               ? std::min(max_lanes_cap, (m.rows + 31u) / 32u)
                               : 1;
    const size_t chunk = gemm_chunk_rows(m.rows, batch, allowed);
    const size_t eff = std::min(allowed, (m.rows + chunk - 1) / chunk);
    if (eff <= 1) {
        if (!m.bias)
            run_gemm_rows<false>(m, x, x_scale, batch, y, 0, m.rows);
        else
            run_gemm_rows<true>(m, x, x_scale, batch, y, 0, m.rows);
        return;
    }
    GemmJob job(m, x, x_scale, batch, y, chunk);
    run_parallel(eff, !m.bias ? &run_gemm_lane<false> : &run_gemm_lane<true>, &job);
}

// On Apple Silicon (M4 Max measured: SDOT 4/cyc 3-cyc lat vs SMMLA 2/cyc 6-cyc lat, equal 64 MAC/cyc peak),


template <typename ParallelFn>
void gemv8_b64_impl(Matrix8View m, const int8_t *x, const float *x_scales, float *y, size_t max_lanes_cap,
                    size_t min_parallel_weights, bool static_split, RowChunkHook hook, void *hook_ctx,
                    const char *ctx, ParallelFn &&run_parallel) {
    validate_matrix_shape(m, ctx);
    if (m.rows == 0)
        return;
    if (!y)
        throw std::invalid_argument(std::string(ctx) + ": null output pointer");
    if (!x_scales)
        throw std::invalid_argument(std::string(ctx) + ": null x_scales pointer");
    if (all_zero_scales(x_scales, act_blocks(m.cols))) {
        if (m.bias)
            std::copy_n(m.bias, m.rows, y);
        else
            std::fill_n(y, m.rows, 0.f);
        if (hook)
            hook(hook_ctx, 0, 0, m.rows);
        return;
    }
    if (!m.w || !m.scale || !x)
        throw std::invalid_argument(std::string(ctx) + ": null input pointer");
    const size_t allowed = (max_lanes_cap > 1 && m.rows >= 32 && m.rows * m.cols >= min_parallel_weights)
                               ? std::min(max_lanes_cap, (m.rows + 31u) / 32u)
                               : 1;
    const size_t chunk = [&]() noexcept -> size_t {
        if (!hook)
            return static_split ? static_chunk_rows(m.rows, allowed, m.cols >= 1024 ? 2u : 4u)
                                : stream_chunk_rows(m.rows, allowed);
        if (m.rows <= hook_row_tile)
            return m.rows;
        if (static_split)
            return static_chunk_rows(m.rows, allowed, hook_row_tile);
        const size_t raw = stream_chunk_rows(m.rows, allowed);
        return std::clamp<size_t>((raw + (hook_row_tile - 1u)) & ~(hook_row_tile - 1u), hook_row_tile, size_t(512u));
    }();
    const size_t eff = std::min(allowed, (m.rows + chunk - 1) / chunk);
    if (eff <= 1) {
        if (!m.bias)
            run_rows_b64<false>(m, x, x_scales, y, 0, m.rows);
        else
            run_rows_b64<true>(m, x, x_scales, y, 0, m.rows);
        if (hook)
            hook(hook_ctx, 0, 0, m.rows);
        return;
    }
    JobB64 job(m, x, x_scales, y, chunk, static_split, hook, hook_ctx);
    run_parallel(eff, !m.bias ? &run_lane_b64<false> : &run_lane_b64<true>, &job);
}

template <typename ParallelFn>
void gemm8_b64_impl(Matrix8View m, const int8_t *x, const float *x_scales, size_t batch, float *y, size_t max_lanes_cap,
                    size_t min_parallel_work, RowChunkHook hook, void *hook_ctx, const char *ctx,
                    ParallelFn &&run_parallel) {
    validate_gemm_shape(m, batch, ctx);
    if (batch == 0 || m.rows == 0)
        return;
    if (!x_scales)
        throw std::invalid_argument(std::string(ctx) + ": null x_scales pointer");
    if (batch == 1) {
        gemv8_b64_impl(m, x, x_scales, y, max_lanes_cap, min_parallel_work, /*static_split=*/false, hook, hook_ctx,
                       ctx, std::forward<ParallelFn>(run_parallel));
        return;
    }
    if (!m.w || !m.scale || !x || !y)
        throw std::invalid_argument(std::string(ctx) + ": null input or output pointer");
    const size_t allowed = (max_lanes_cap > 1 && m.rows >= 32 && batch * m.rows * m.cols >= min_parallel_work)
                               ? std::min(max_lanes_cap, (m.rows + 31u) / 32u)
                               : 1;
    const size_t chunk = [&]() noexcept -> size_t {
        if (!hook)
            return gemm_chunk_rows(m.rows, batch, allowed);
        if (m.rows <= hook_row_tile)
            return m.rows;
        const size_t raw = gemm_chunk_rows(m.rows, batch, allowed);
        return std::clamp<size_t>((raw + (hook_row_tile - 1u)) & ~(hook_row_tile - 1u), hook_row_tile, size_t(512u));
    }();
    const size_t eff = std::min(allowed, (m.rows + chunk - 1) / chunk);
    if (eff <= 1) {
        if (!m.bias)
            run_gemm_rows_b64<false>(m, x, x_scales, batch, y, 0, m.rows);
        else
            run_gemm_rows_b64<true>(m, x, x_scales, batch, y, 0, m.rows);
        if (hook)
            hook(hook_ctx, 0, 0, m.rows);
        return;
    }
    GemmJobB64 job(m, x, x_scales, batch, y, chunk, hook, hook_ctx);
    run_parallel(eff, !m.bias ? &run_gemm_lane_b64<false> : &run_gemm_lane_b64<true>, &job);
}


} // namespace

namespace detail {

bool probe_i8mm() noexcept {
#if defined(__APPLE__)
    int val = 0;
    size_t sz = sizeof(val);
    return sysctlbyname("hw.optional.arm.FEAT_I8MM", &val, &sz, nullptr, 0) == 0 && val == 1;
#else
    return false;
#endif
}


__attribute__((target("i8mm"))) inline void pack_x_tail_panel(const int8_t *__restrict__ x, size_t cols,
                                                              size_t rem, int8_t *__restrict__ out) noexcept {
    const size_t n_pairs = (rem + 1u) >> 1u;
    const size_t dst_step = n_pairs * 32u;
    const int8x16_t vzero = vdupq_n_s8(0);
    int8_t *dst = out;
    for (size_t c = 0; c < cols; c += 16u, dst += dst_step) {
        for (size_t p = 0; p < n_pairs; ++p) {
            const size_t t0 = 2u * p, t1 = t0 + 1u;
            const int8x16_t a = vld1q_s8(x + t0 * cols + c);
            const int8x16_t b = (t1 < rem) ? vld1q_s8(x + t1 * cols + c) : vzero;
            vst1q_s8(dst + p * 32u + 0u, i8mm_pair_lo(a, b));
            vst1q_s8(dst + p * 32u + 16u, i8mm_pair_hi(a, b));
        }
    }
}

__attribute__((noinline, target("i8mm"))) void pack_x8_panels(const int8_t *__restrict__ x, size_t cols,
                                                              size_t n_panels, int8_t *__restrict__ out) noexcept {
    const size_t panel_bytes = 8u * cols;
    for (size_t panel = 0; panel < n_panels; ++panel)
        pack_x8_panel(x + panel * panel_bytes, cols, out + panel * panel_bytes);
}

__attribute__((noinline, target("i8mm"))) void pack_x_panels_i8mm(const int8_t *__restrict__ x, size_t cols,
                                                                  size_t batch, int8_t *__restrict__ out) noexcept {
    const size_t n_full = batch >> 3u;
    const size_t panel_bytes = 8u * cols;
    for (size_t panel = 0; panel < n_full; ++panel)
        pack_x8_panel(x + panel * panel_bytes, cols, out + panel * panel_bytes);
    const size_t rem = batch & size_t(7u);
    if (rem >= 6u)
        pack_x_tail_panel(x + n_full * panel_bytes, cols, rem, out + n_full * panel_bytes);
}


Aligned128Buf alloc_aligned128(size_t bytes) {
    if (bytes == 0)
        return {};
    const size_t padded = (bytes + 127u) & ~size_t(127u);
    return Aligned128Buf(static_cast<int8_t *>(::operator new[](padded, std::align_val_t{128})));
}


void gemv8_dispatch(Matrix8View m, const int8_t *x, float x_scale, float *y, size_t max_lanes_cap,
                    size_t min_parallel_weights, bool static_split, const char *ctx, DispatchFn dispatch,
                    void *dispatch_ctx) {
    gemv8_impl(m, x, x_scale, y, max_lanes_cap, min_parallel_weights, static_split, ctx,
               [dispatch, dispatch_ctx](size_t eff, void (*fn)(void *, size_t), void *job) {
                   dispatch(dispatch_ctx, eff, fn, job);
               });
}

void gemm8_dispatch(Matrix8View m, const int8_t *x, const float *x_scale, size_t batch, float *y,
                    size_t max_lanes_cap, size_t min_parallel_weights, const char *ctx, DispatchFn dispatch,
                    void *dispatch_ctx) {
    gemm8_impl(m, x, x_scale, batch, y, max_lanes_cap, min_parallel_weights, ctx,
               [dispatch, dispatch_ctx](size_t eff, void (*fn)(void *, size_t), void *job) {
                   dispatch(dispatch_ctx, eff, fn, job);
               });
}

void gemv8_b64_dispatch(Matrix8View m, const int8_t *x, const float *x_scales, float *y, size_t max_lanes_cap,
                        size_t min_parallel_weights, bool static_split, RowChunkHook hook, void *hook_ctx,
                        const char *ctx, DispatchFn dispatch, void *dispatch_ctx) {
    gemv8_b64_impl(m, x, x_scales, y, max_lanes_cap, min_parallel_weights, static_split, hook, hook_ctx, ctx,
                   [dispatch, dispatch_ctx](size_t eff, void (*fn)(void *, size_t), void *job) {
                       dispatch(dispatch_ctx, eff, fn, job);
                   });
}

void gemm8_b64_dispatch(Matrix8View m, const int8_t *x, const float *x_scales, size_t batch, float *y,
                        size_t max_lanes_cap, size_t min_parallel_weights, RowChunkHook hook, void *hook_ctx,
                        const char *ctx, DispatchFn dispatch, void *dispatch_ctx) {
    gemm8_b64_impl(m, x, x_scales, batch, y, max_lanes_cap, min_parallel_weights, hook, hook_ctx, ctx,
                   [dispatch, dispatch_ctx](size_t eff, void (*fn)(void *, size_t), void *job) {
                       dispatch(dispatch_ctx, eff, fn, job);
                   });
}

} // namespace detail

float quantize_finite_with_peak(const float *x, int8_t *q, size_t n, float peak) noexcept {
    // Below this 127 / peak nears overflow: the codes would saturate (the negative peak to -128) and lose their
    // ratios. Such a vector contributes nothing at float32 resolution, so it quantizes as zero.
    constexpr float min_peak = 0x1p-100f;
    if (peak < min_peak) {
        std::memset(q, 0, n);
        return 0.f;
    }
    const float32x4_t vinv = vdupq_n_f32(127.f / peak);
    for (size_t i = 0; i < n; i += 16) {
        const int32x4_t a0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i), vinv));
        const int32x4_t a1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i + 4), vinv));
        const int32x4_t a2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i + 8), vinv));
        const int32x4_t a3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i + 12), vinv));
        const int16x8_t b0 = vcombine_s16(vqmovn_s32(a0), vqmovn_s32(a1));
        const int16x8_t b1 = vcombine_s16(vqmovn_s32(a2), vqmovn_s32(a3));
        vst1q_s8(q + i, vcombine_s8(vqmovn_s16(b0), vqmovn_s16(b1)));
    }
    return peak / 127.f;
}

float quantize_vec(const float *x, int8_t *q, size_t n) {
    validate_k(n, "quantize_vec");
    if (!x || !q)
        throw std::invalid_argument("quantize_vec: null pointer");
    float32x4_t m0 = vdupq_n_f32(0.f), m1 = vdupq_n_f32(0.f);
    float32x4_t m2 = vdupq_n_f32(0.f), m3 = vdupq_n_f32(0.f);
    for (size_t i = 0; i < n; i += 16) {
        m0 = vmaxq_f32(m0, vabsq_f32(vld1q_f32(x + i)));
        m1 = vmaxq_f32(m1, vabsq_f32(vld1q_f32(x + i + 4)));
        m2 = vmaxq_f32(m2, vabsq_f32(vld1q_f32(x + i + 8)));
        m3 = vmaxq_f32(m3, vabsq_f32(vld1q_f32(x + i + 12)));
    }
    const float peak = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
    if (!std::isfinite(peak))
        throw std::invalid_argument("non-finite INT8 input");
    return quantize_finite_with_peak(x, q, n, peak);
}

bool quantize_vec_b64(const float *x, int8_t *q, float *scales, int32_t *x_bias8, size_t n) {
    validate_k(n, "quantize_vec_b64");
    if (!x || !q || !scales)
        throw std::invalid_argument("quantize_vec_b64: null pointer");
    constexpr float min_peak = 0x1p-100f;
    bool any_nonzero = false;
    size_t off = 0, b = 0;
    for (; off + act_block_size <= n; off += act_block_size, ++b) {
        const float *xb = x + off;
        const float32x4_t x0 = vld1q_f32(xb), x1 = vld1q_f32(xb + 4);
        const float32x4_t x2 = vld1q_f32(xb + 8), x3 = vld1q_f32(xb + 12);
        const float32x4_t x4 = vld1q_f32(xb + 16), x5 = vld1q_f32(xb + 20);
        const float32x4_t x6 = vld1q_f32(xb + 24), x7 = vld1q_f32(xb + 28);
        const float32x4_t x8 = vld1q_f32(xb + 32), x9 = vld1q_f32(xb + 36);
        const float32x4_t x10 = vld1q_f32(xb + 40), x11 = vld1q_f32(xb + 44);
        const float32x4_t x12 = vld1q_f32(xb + 48), x13 = vld1q_f32(xb + 52);
        const float32x4_t x14 = vld1q_f32(xb + 56), x15 = vld1q_f32(xb + 60);
        const float32x4_t m0 = vmaxq_f32(vmaxq_f32(vabsq_f32(x0), vabsq_f32(x1)),
                                         vmaxq_f32(vabsq_f32(x2), vabsq_f32(x3)));
        const float32x4_t m1 = vmaxq_f32(vmaxq_f32(vabsq_f32(x4), vabsq_f32(x5)),
                                         vmaxq_f32(vabsq_f32(x6), vabsq_f32(x7)));
        const float32x4_t m2 = vmaxq_f32(vmaxq_f32(vabsq_f32(x8), vabsq_f32(x9)),
                                         vmaxq_f32(vabsq_f32(x10), vabsq_f32(x11)));
        const float32x4_t m3 = vmaxq_f32(vmaxq_f32(vabsq_f32(x12), vabsq_f32(x13)),
                                         vmaxq_f32(vabsq_f32(x14), vabsq_f32(x15)));
        const float peak = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
        if (!std::isfinite(peak))
            throw std::invalid_argument("non-finite INT8 input");
        if (peak < min_peak) {
            std::memset(q + off, 0, act_block_size);
            scales[b] = 0.f;
            if (x_bias8)
                x_bias8[b] = 0;
            continue;
        }
        any_nonzero = true;
        const float32x4_t vinv = vdupq_n_f32(127.f / peak);
        const auto pack16 = [&](float32x4_t v0, float32x4_t v1, float32x4_t v2, float32x4_t v3) noexcept {
            const int16x8_t p0 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v0, vinv))),
                                              vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v1, vinv))));
            const int16x8_t p1 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v2, vinv))),
                                              vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v3, vinv))));
            return vcombine_s8(vqmovn_s16(p0), vqmovn_s16(p1));
        };
        const int8x16_t q0 = pack16(x0, x1, x2, x3);
        const int8x16_t q1 = pack16(x4, x5, x6, x7);
        const int8x16_t q2 = pack16(x8, x9, x10, x11);
        const int8x16_t q3 = pack16(x12, x13, x14, x15);
        vst1q_s8(q + off + 0, q0);
        vst1q_s8(q + off + 16, q1);
        vst1q_s8(q + off + 32, q2);
        vst1q_s8(q + off + 48, q3);
        if (x_bias8) {
            const int16x8_t s01 = vaddq_s16(vpaddlq_s8(q0), vpaddlq_s8(q1));
            const int16x8_t s23 = vaddq_s16(vpaddlq_s8(q2), vpaddlq_s8(q3));
            x_bias8[b] = int32_t(vaddlvq_s16(vaddq_s16(s01, s23))) * 8;
        }
        scales[b] = peak / 127.f;
    }
    if (off < n) {
        const float s = quantize_vec(x + off, q + off, n - off);
        scales[b] = s;
        if (x_bias8) {
            int32_t sum = 0;
            for (size_t k = off; k < n; k += 16u)
                sum += int32_t(vaddlvq_s8(vld1q_s8(q + k)));
            x_bias8[b] = sum * 8;
        }
        any_nonzero = any_nonzero || (s != 0.f);
    }
    return any_nonzero;
}

bool quantize_vec_b64(const float *x, int8_t *q, float *scales, size_t n) {
    return quantize_vec_b64(x, q, scales, nullptr, n);
}

Matrix8 quantize_matrix(const float *w, const float *bias, size_t rows, size_t cols) {
    validate_k(cols, "quantize_matrix");
    if (rows > 0 && cols > std::numeric_limits<size_t>::max() / rows)
        throw std::invalid_argument("quantize_matrix: rows * cols overflow");
    if (rows > 0 && !w)
        throw std::invalid_argument("quantize_matrix: null weights");
    Matrix8 m{};
    m.rows = rows;
    m.cols = cols;
    m.w.resize(rows * cols);
    m.scale.resize(rows);
    if (bias && rows > 0)
        m.bias.assign(bias, bias + rows);
    for (size_t r = 0; r < rows; ++r)
        m.scale[r] = quantize_vec(w + r * cols, m.w.data() + r * cols, cols);
    return m;
}

Matrix4 quantize_matrix4_b64(const float *w, const float *bias, size_t rows, size_t cols) {
    validate_k_q4(cols, "quantize_matrix4_b64");
    if (rows > 0 && cols > std::numeric_limits<size_t>::max() / rows)
        throw std::invalid_argument("quantize_matrix4_b64: rows * cols overflow");
    if (rows > 0 && !w)
        throw std::invalid_argument("quantize_matrix4_b64: null weights");
    const size_t n_blocks = cols / q4_block_size;
    const size_t stride = cols >> 1;
    Matrix4 m{};
    m.rows = rows;
    m.cols = cols;
    m.w.assign(rows * stride, uint8_t(0x88u));
    m.scale.assign(rows * n_blocks, float16_t(0.f));
    if (bias && rows > 0)
        m.bias.assign(bias, bias + rows);

    constexpr float min_peak = 0x1p-100f;
    for (size_t r = 0; r < rows; ++r) {
        const float *w_row = w + r * cols;
        uint8_t *q_row = m.w.data() + r * stride;
        float16_t *s_row = m.scale.data() + r * n_blocks;
        for (size_t b = 0; b < n_blocks; ++b) {
            const float *blk = w_row + b * q4_block_size;
            float peak = 0.f;
            for (size_t k = 0; k < q4_block_size; ++k) {
                const float v = blk[k];
                if (!std::isfinite(v))
                    throw std::invalid_argument("quantize_matrix4_b64: non-finite weight");
                peak = std::max(peak, std::fabs(v));
            }
            if (peak < min_peak) {
                s_row[b] = float16_t(0.f);
                std::memset(q_row + b * 32u, 0x88, 32u);
                continue;
            }
            const float raw_s = peak / 7.f;
            if (raw_s >= 65520.f)
                throw std::invalid_argument("quantize_matrix4_b64: block scale overflows FP16");
            const float16_t s16 = static_cast<float16_t>(raw_s);
            const float s_eff = float(s16);
            if (!(s_eff > 0.f) || !std::isfinite(s_eff)) {
                s_row[b] = float16_t(0.f);
                std::memset(q_row + b * 32u, 0x88, 32u);
                continue;
            }
            s_row[b] = s16;
            const float inv = 1.f / s_eff;
            uint8_t *dst = q_row + b * 32u;
            for (size_t j = 0; j < 32u; ++j) {
                const int lo = std::clamp(int(std::rint(blk[j] * inv)), -7, 7) + 8;
                const int hi = std::clamp(int(std::rint(blk[j + 32u] * inv)), -7, 7) + 8;
                dst[j] = static_cast<uint8_t>(lo | (hi << 4));
            }
        }
    }
    return m;
}

void dequantize_row(Matrix8View m, size_t row, float *out) {
    validate_matrix_shape(m, "dequantize_row");
    if (row >= m.rows)
        throw std::out_of_range("dequantize_row: row out of range");
    if (!m.w || !m.scale || !out)
        throw std::invalid_argument("dequantize_row: null pointer");
    const int8_t *src = m.w + row * m.cols;
    const float s = m.scale[row];
    if (s == 0.f) {
        std::fill_n(out, m.cols, 0.f);
        return;
    }
    const float32x4_t vs = vdupq_n_f32(s);
    for (size_t c = 0; c < m.cols; c += 16) {
        const int8x16_t v8 = vld1q_s8(src + c);
        const int16x8_t lo16 = vmovl_s8(vget_low_s8(v8));
        const int16x8_t hi16 = vmovl_s8(vget_high_s8(v8));
        vst1q_f32(out + c, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))), vs));
        vst1q_f32(out + c + 4, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16))), vs));
        vst1q_f32(out + c + 8, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))), vs));
        vst1q_f32(out + c + 12, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16))), vs));
    }
}

// Standalone GCD dispatch threshold: waking GCD workers costs ~12-14 us, so matrices below 2 MiB stay inline.
// Autoregressive decoders amortize barriers via LaneTeam (~0.2 us/barrier), which parallelizes down to 16 KiB.

bool cpu_has_i8mm() noexcept { return detail::probe_i8mm(); }

void gemv8(Matrix8View m, const int8_t *x, float x_scale, float *y, size_t lanes) {
    gemv8_impl(m, x, x_scale, y, std::clamp<size_t>(lanes, 1, kMaxLanes), kParallelMinWeights,
               /*static_split=*/false, "gemv8", [](size_t eff, void (*fn)(void *, size_t), void *job) {
                   dispatch_apply_f(eff, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), job, fn);
               });
}

void gemm8(Matrix8View m, const int8_t *x, const float *x_scale, size_t batch, float *y, size_t lanes) {
    gemm8_impl(m, x, x_scale, batch, y, std::clamp<size_t>(lanes, 1, kMaxLanes), kParallelMinWeights, "gemm8",
               [](size_t eff, void (*fn)(void *, size_t), void *job) {
                   dispatch_apply_f(eff, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), job, fn);
               });
}

void gemv8_b64(Matrix8View m, const int8_t *x, const float *x_scales, float *y, size_t lanes) {
    gemv8_b64_impl(m, x, x_scales, y, std::clamp<size_t>(lanes, 1, kMaxLanes), kParallelMinWeights,
                   /*static_split=*/false, nullptr, nullptr, "gemv8_b64",
                   [](size_t eff, void (*fn)(void *, size_t), void *job) {
                       dispatch_apply_f(eff, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), job, fn);
                   });
}

void gemm8_b64(Matrix8View m, const int8_t *x, const float *x_scales, size_t batch, float *y, size_t lanes) {
    gemm8_b64_impl(m, x, x_scales, batch, y, std::clamp<size_t>(lanes, 1, kMaxLanes), kParallelMinWeights, nullptr,
                   nullptr, "gemm8_b64", [](size_t eff, void (*fn)(void *, size_t), void *job) {
                       dispatch_apply_f(eff, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), job, fn);
                   });
}

} // namespace dictate::simd
