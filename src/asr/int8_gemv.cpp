#include "asr/int8_gemv.hpp"

#include <algorithm>
#include <arm_neon.h>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <limits>
#include <memory>
#include <new>
#include <os/os_sync_wait_on_address.h>
#include <pthread/qos.h>
#include <stdexcept>
#include <string>
#include <sys/event.h>
#include <sys/sysctl.h>
#include <system_error>
#include <unistd.h>

namespace dictate::simd {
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
// rows stay inside the 128 KiB P-core L1D: e.g. cols=1280 -> 48 (60 for 4-bit Matrix4), cols=1024 -> 60 (84 for Q4).
constexpr size_t gemm_batch_blk_for(size_t cols, size_t w_32_bytes) noexcept {
    constexpr size_t l1d_budget = 100u << 10;
    const size_t x_budget = l1d_budget > w_32_bytes ? (l1d_budget - w_32_bytes) : size_t(60u << 10);
    const size_t raw = cols > 0 ? (x_budget / cols) : size_t(48);
    const size_t aligned = (raw / 12u) * 12u;
    return std::clamp<size_t>(aligned, 48u, 120u);
}

constexpr size_t gemm_batch_blk(size_t cols) noexcept { return gemm_batch_blk_for(cols, 32u * cols); }
constexpr size_t gemm4_batch_blk(size_t cols) noexcept { return gemm_batch_blk_for(cols, 16u * cols); }

static_assert(gemm_batch_blk(3072) == 48 && gemm_batch_blk(1024) >= 48 && gemm4_batch_blk(1280) == 60);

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

constexpr bool all_zero_scales(const float *scales, size_t n_blocks) noexcept {
    for (size_t b = 0; b < n_blocks; ++b) {
        if (!(scales[b] == 0.f))
            return false;
    }
    return true;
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

bool probe_i8mm() noexcept {
#if defined(__APPLE__)
    int val = 0;
    size_t sz = sizeof(val);
    return sysctlbyname("hw.optional.arm.FEAT_I8MM", &val, &sz, nullptr, 0) == 0 && val == 1;
#else
    return false;
#endif
}

__attribute__((target("i8mm"))) inline int8x16_t i8mm_pair_lo(int8x16_t a, int8x16_t b) noexcept {
    return vcombine_s8(vget_low_s8(a), vget_low_s8(b));
}

__attribute__((target("i8mm"))) inline int8x16_t i8mm_pair_hi(int8x16_t a, int8x16_t b) noexcept {
    return vcombine_s8(vget_high_s8(a), vget_high_s8(b));
}

// Packs 8 batch vectors in 128 B cacheline-contiguous 16-column slices (4 paired 2x8 SMMLA sub-panels per 16 cols),
// turning inner-loop activation loads into a single linear stream of 4 contiguous 32 B LDP pairs for any cols <= max_k.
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

__attribute__((noinline, target("i8mm"))) void pack_x8_panels(const int8_t *__restrict__ x, size_t cols,
                                                              size_t n_panels, int8_t *__restrict__ out) noexcept {
    const size_t panel_bytes = 8u * cols;
    for (size_t panel = 0; panel < n_panels; ++panel)
        pack_x8_panel(x + panel * panel_bytes, cols, out + panel * panel_bytes);
}

struct Aligned128Deleter {
    void operator()(int8_t *p) const noexcept {
        if (p)
            ::operator delete[](p, std::align_val_t{128});
    }
};
using Aligned128Buf = std::unique_ptr<int8_t[], Aligned128Deleter>;

Aligned128Buf alloc_aligned128(size_t bytes) {
    if (bytes == 0)
        return {};
    const size_t padded = (bytes + 127u) & ~size_t(127u);
    return Aligned128Buf(static_cast<int8_t *>(::operator new[](padded, std::align_val_t{128})));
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
constexpr size_t stream_chunk_rows(size_t rows, size_t lanes) noexcept {
    const size_t eff = std::max<size_t>(lanes, 1u);
    if (eff == 1u || rows <= 32u)
        return std::max<size_t>(rows, 2u);
    const size_t min_k = (rows + eff * 512u - 1u) / (eff * 512u);
    const size_t k = std::max<size_t>(3u, min_k);
    const size_t target = (rows + eff * k - 1u) / (eff * k);
    const size_t min_chunk = rows >= eff * 96u ? size_t(32u) : size_t(16u);
    const size_t aligned = (target + 1u) & ~size_t(1u);
    return std::clamp<size_t>(aligned, min_chunk, size_t(512u));
}

constexpr size_t gemm_chunk_rows(size_t rows, size_t batch, size_t lanes) noexcept {
    if (batch <= 12u)
        return stream_chunk_rows(rows, lanes);
    if (rows >= 8192u) {
        const size_t eff = std::max<size_t>(lanes, 1u);
        if (eff == 1u)
            return rows;
        const size_t target = (rows / (eff * 16u)) & ~size_t(31u);
        return std::clamp<size_t>(target, size_t(64u), size_t(128u));
    }
    return size_t(32u);
}

inline uint64_t read_cntvct() {
    uint64_t v = 0;
    asm volatile("mrs %0, cntvct_el0" : "=r"(v));
    return v;
}

inline uint64_t read_cntfrq() {
    uint64_t f = 0;
    asm volatile("mrs %0, cntfrq_el0" : "=r"(f));
    return f;
}

constexpr uint64_t us_to_ticks(uint64_t freq_hz, uint64_t us) noexcept {
    const uint64_t eff_freq = freq_hz > 0 ? freq_hz : 24000000ull;
    return (eff_freq * us + 999999ull) / 1000000ull;
}

static_assert(stream_chunk_rows(16384, 6) == 456 && gemm_chunk_rows(16384, 48, 6) == 128 &&
              gemm_chunk_rows(16384, 48, 8) == 128 && gemm_chunk_rows(6144, 48, 8) == 32 &&
              us_to_ticks(24000000, 100) == 2400);

constexpr uintptr_t kLaneWakeIdent = 1;

int open_user_kq() {
    const int kq = kqueue();
    if (kq < 0)
        throw std::system_error(errno, std::generic_category(), "LaneTeam kqueue");
    (void)fcntl(kq, F_SETFD, FD_CLOEXEC);
    struct kevent ev {};
    EV_SET(&ev, kLaneWakeIdent, EVFILT_USER, EV_ADD | EV_CLEAR, 0, 0, nullptr);
    if (kevent(kq, &ev, 1, nullptr, 0, nullptr) != 0) {
        const int err = errno;
        ::close(kq);
        throw std::system_error(err, std::generic_category(), "LaneTeam kevent(EV_ADD EVFILT_USER)");
    }
    return kq;
}

void trigger_user_kq(int kq) noexcept {
    if (kq < 0)
        return;
    struct kevent ev {};
    EV_SET(&ev, kLaneWakeIdent, EVFILT_USER, 0, NOTE_TRIGGER, 0, nullptr);
    while (kevent(kq, &ev, 1, nullptr, 0, nullptr) < 0 && errno == EINTR) {
    }
}

void wait_user_kq(int kq) noexcept {
    if (kq < 0)
        return;
    for (;;) {
        struct kevent out {};
        const int n = kevent(kq, nullptr, 0, &out, 1, nullptr);
        if (n > 0)
            return;
        if (n < 0 && errno == EINTR)
            continue;
        return;
    }
}

// Three-stage lock-free adaptive wait: cntvct_el0 isb spin -> 32 thread yields -> seq_cst Dekker park.
template <typename ReadyFn, typename AbortFn, typename ParkFn>
uint64_t spin_yield_park(const std::atomic<uint64_t> &word, std::atomic<bool> &wait_flag, uint64_t cur,
                         uint64_t spin_ticks, ReadyFn &&is_ready, AbortFn &&should_abort, ParkFn &&park_fn) noexcept {
    if (is_ready(cur))
        return cur;
    const uint64_t start = read_cntvct();
    unsigned yields = 0;
    while (!is_ready(cur)) {
        if (should_abort(false))
            return cur;
        if (read_cntvct() - start < spin_ticks) {
            asm volatile("isb");
        } else if (yields < 32u) {
            ++yields;
            std::this_thread::yield();
        } else {
            wait_flag.store(true, std::memory_order_seq_cst);
            cur = word.load(std::memory_order_seq_cst);
            if (!is_ready(cur) && !should_abort(true))
                park_fn(cur);
            wait_flag.store(false, std::memory_order_release);
        }
        cur = word.load(std::memory_order_acquire);
    }
    return cur;
}

constexpr size_t static_chunk_rows(size_t rows, size_t lanes, size_t align) noexcept {
    const size_t eff = std::max<size_t>(lanes, 1u);
    const size_t per = (rows + eff - 1u) / eff;
    return ((per + align - 1u) / align) * align;
}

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
// SMMLA beats SDOT strictly on 128 B-linear x-packed 4x8 Q4_b64 where it halves nibble unpacks and weight loads.
constexpr bool resolve_use_i8mm_q4(GemmIsa isa, bool hw_has_i8mm, size_t rows, size_t cols, size_t batch) noexcept {
    if (!hw_has_i8mm || batch < 8u || rows < 4u || cols == 0 || cols > max_k)
        return false;
    switch (isa) {
    case GemmIsa::sdot:
        return false;
    case GemmIsa::i8mm:
    case GemmIsa::auto_dispatch:
        return true;
    }
}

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

void validate_k_q4(size_t k, const char *ctx) {
    if (k == 0 || (k % q4_block_size) != 0 || k > max_k) {
        throw std::invalid_argument(std::string(ctx) + ": K must be a positive multiple of 64 <= " +
                                    std::to_string(max_k));
    }
}

void validate_matrix4_shape(const Matrix4View &m, const char *ctx) {
    validate_k_q4(m.cols, ctx);
    if (m.rows > 0 && m.cols > std::numeric_limits<size_t>::max() / m.rows)
        throw std::invalid_argument(std::string(ctx) + ": rows * cols overflow");
}

void validate_gemm4_shape(const Matrix4View &m, size_t batch, const char *ctx) {
    validate_matrix4_shape(m, ctx);
    if (batch > 0 && m.rows > 0 &&
        (batch > std::numeric_limits<size_t>::max() / m.rows ||
         m.cols > std::numeric_limits<size_t>::max() / (batch * m.rows))) {
        throw std::invalid_argument(std::string(ctx) + ": batch * rows * cols overflow");
    }
}

void compute_x_bias8_b64_rows(const int8_t *x, size_t batch, size_t cols, int32_t *out) noexcept {
    const size_t n_blocks = cols / q4_block_size;
    for (size_t t = 0; t < batch; ++t) {
        const int8_t *xt = x + t * cols;
        int32_t *bt = out + t * n_blocks;
        for (size_t b = 0; b < n_blocks; ++b) {
            const int8_t *p = xt + b * q4_block_size;
            const int32_t s = int32_t(vaddlvq_s8(vld1q_s8(p))) + int32_t(vaddlvq_s8(vld1q_s8(p + 16))) +
                              int32_t(vaddlvq_s8(vld1q_s8(p + 32))) + int32_t(vaddlvq_s8(vld1q_s8(p + 48)));
            bt[b] = s * 8;
        }
    }
}

// Single-row zero-vsub Q4_b64 NEON SDOT kernel (exact tail for non-multiple-of-4 rows).
template <bool HasBias>
void dot_row_r1_q4_b64(const uint8_t *__restrict__ w, const float16_t *__restrict__ sw,
                       const float *__restrict__ bias, const int8_t *__restrict__ x, const float *__restrict__ x_scales,
                       const int32_t *__restrict__ x_bias8, size_t cols, float *__restrict__ y) {
    const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
    float acc = 0.f;
    for (size_t c = 0, b = 0; c < cols; c += q4_block_size, ++b) {
        const uint8_t *p = w + (c >> 1);
        const uint8x16_t ba = vld1q_u8(p), bb = vld1q_u8(p + 16);
        const int32x4_t a0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(ba, mask_lo)),
                                                 vld1q_s8(x + c)),
                                       vreinterpretq_s8_u8(vandq_u8(bb, mask_lo)), vld1q_s8(x + c + 16));
        const int32x4_t b0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vshrq_n_u8(ba, 4)),
                                                 vld1q_s8(x + c + 32)),
                                       vreinterpretq_s8_u8(vshrq_n_u8(bb, 4)), vld1q_s8(x + c + 48));
        const int32_t adj = vaddvq_s32(vaddq_s32(a0, b0)) - x_bias8[b];
        const float eff_s = float(sw[b]) * x_scales[b];
        acc = std::fma(float(adj), eff_s, acc);
    }
    y[0] = HasBias ? (bias[0] + acc) : acc;
}

// Batch-loads 8 FP16 block scales per row via vld1q_f16 and transposes into block-major float16x8_t.
inline void load_sw4x8_f16(const float16_t *sw0, const float16_t *sw1, const float16_t *sw2, const float16_t *sw3,
                           size_t b, float16x8_t (&out)[4]) noexcept {
    const float16x8_t h0 = vld1q_f16(sw0 + b);
    const float16x8_t h1 = vld1q_f16(sw1 + b);
    const float16x8_t h2 = vld1q_f16(sw2 + b);
    const float16x8_t h3 = vld1q_f16(sw3 + b);
    const float16x8_t t01_lo = vzip1q_f16(h0, h1);
    const float16x8_t t01_hi = vzip2q_f16(h0, h1);
    const float16x8_t t23_lo = vzip1q_f16(h2, h3);
    const float16x8_t t23_hi = vzip2q_f16(h2, h3);
    out[0] = vreinterpretq_f16_u32(vzip1q_u32(vreinterpretq_u32_f16(t01_lo), vreinterpretq_u32_f16(t23_lo)));
    out[1] = vreinterpretq_f16_u32(vzip2q_u32(vreinterpretq_u32_f16(t01_lo), vreinterpretq_u32_f16(t23_lo)));
    out[2] = vreinterpretq_f16_u32(vzip1q_u32(vreinterpretq_u32_f16(t01_hi), vreinterpretq_u32_f16(t23_hi)));
    out[3] = vreinterpretq_f16_u32(vzip2q_u32(vreinterpretq_u32_f16(t01_hi), vreinterpretq_u32_f16(t23_hi)));
}

// 2-row x 128-col unrolled zero-vsub Q4_b64 NEON SDOT kernel for wide matrices (cols >= 1024):
// caps active memory streams per core at 4 (2 weights + 2 scales) so M-series L2/DRAM stream prefetchers stay locked
// across cold 2.0B decoder weights while keeping exact sequential block-64 FMA order.
template <bool HasBias>
void dot_rows2_q4_b64(const uint8_t *__restrict__ w, const float16_t *__restrict__ sw,
                      const float *__restrict__ bias, const int8_t *__restrict__ x, const float *__restrict__ x_scales,
                      const int32_t *__restrict__ x_bias8, size_t cols, float *__restrict__ y) {
    const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
    const size_t stride = cols >> 1;
    const size_t nb = cols / q4_block_size;
    const uint8_t *p0 = w, *p1 = p0 + stride;
    const float16_t *sw0 = sw, *sw1 = sw0 + nb;
    float32x2_t acc = vdup_n_f32(0.f);
    const auto step64 = [&](size_t c, size_t b, float32x2_t sw_f) noexcept {
        const size_t o = c >> 1;
        const int8x16_t x0 = vld1q_s8(x + c), x1 = vld1q_s8(x + c + 16);
        const int8x16_t x2 = vld1q_s8(x + c + 32), x3 = vld1q_s8(x + c + 48);
        const uint8x16_t r0a = vld1q_u8(p0 + o), r0b = vld1q_u8(p0 + o + 16);
        const uint8x16_t r1a = vld1q_u8(p1 + o), r1b = vld1q_u8(p1 + o + 16);
        const int32x4_t a0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(r0a, mask_lo)), x0),
                                       vreinterpretq_s8_u8(vandq_u8(r0b, mask_lo)), x1);
        const int32x4_t b0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vshrq_n_u8(r0a, 4)), x2),
                                       vreinterpretq_s8_u8(vshrq_n_u8(r0b, 4)), x3);
        const int32x4_t a1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(r1a, mask_lo)), x0),
                                       vreinterpretq_s8_u8(vandq_u8(r1b, mask_lo)), x1);
        const int32x4_t b1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vshrq_n_u8(r1a, 4)), x2),
                                       vreinterpretq_s8_u8(vshrq_n_u8(r1b, 4)), x3);
        const int32x4_t p = vpaddq_s32(vaddq_s32(a0, b0), vaddq_s32(a1, b1));
        const int32x2_t sum2 = vget_low_s32(vpaddq_s32(p, p));
        const int32x2_t adj = vsub_s32(sum2, vdup_n_s32(x_bias8[b]));
        acc = vfma_f32(acc, vcvt_f32_s32(adj), vmul_n_f32(sw_f, x_scales[b]));
    };
    alignas(16) float16x4_t sw_pairs[4];
    const size_t nb8 = nb & ~size_t(7u);
    size_t c = 0, b = 0;
    for (; b < nb8; c += 128, b += 2) {
        const size_t k2 = (b & 7u) >> 1;
        if (k2 == 0u) {
            const float16x8_t h0 = vld1q_f16(sw0 + b);
            const float16x8_t h1 = vld1q_f16(sw1 + b);
            const float16x8_t z0 = vzip1q_f16(h0, h1);
            const float16x8_t z1 = vzip2q_f16(h0, h1);
            sw_pairs[0] = vget_low_f16(z0);
            sw_pairs[1] = vget_high_f16(z0);
            sw_pairs[2] = vget_low_f16(z1);
            sw_pairs[3] = vget_high_f16(z1);
        }
        const float32x4_t sw4 = vcvt_f32_f16(sw_pairs[k2]);
        step64(c, b, vget_low_f32(sw4));
        step64(c + 64, b + 1, vget_high_f32(sw4));
    }
    for (; c < cols; c += q4_block_size, ++b)
        step64(c, b, float32x2_t{float(sw0[b]), float(sw1[b])});
    if constexpr (HasBias)
        acc = vadd_f32(vld1_f32(bias), acc);
    vst1_f32(y, acc);
}

// 4-row zero-vsub Q4_b64 NEON SDOT kernel: unpacks 4-bit nibbles directly in registers into SDOT (0 DRAM expansion).
template <bool HasBias>
void dot_rows4_q4_b64(const uint8_t *__restrict__ w, const float16_t *__restrict__ sw,
                      const float *__restrict__ bias, const int8_t *__restrict__ x, const float *__restrict__ x_scales,
                      const int32_t *__restrict__ x_bias8, size_t cols, float *__restrict__ y) {
    const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
    const size_t stride = cols >> 1;
    const size_t nb = cols / q4_block_size;
    const uint8_t *p0 = w, *p1 = p0 + stride, *p2 = p1 + stride, *p3 = p2 + stride;
    const float16_t *sw0 = sw, *sw1 = sw0 + nb, *sw2 = sw1 + nb, *sw3 = sw2 + nb;
    float32x4_t acc = vdupq_n_f32(0.f);
    const auto step64 = [&](size_t c, size_t b, float32x4_t sw_f) noexcept {
        const size_t o = c >> 1;
        const int8x16_t x0 = vld1q_s8(x + c), x1 = vld1q_s8(x + c + 16);
        const int8x16_t x2 = vld1q_s8(x + c + 32), x3 = vld1q_s8(x + c + 48);

        const uint8x16_t r0a = vld1q_u8(p0 + o), r0b = vld1q_u8(p0 + o + 16);
        const uint8x16_t r1a = vld1q_u8(p1 + o), r1b = vld1q_u8(p1 + o + 16);
        const uint8x16_t r2a = vld1q_u8(p2 + o), r2b = vld1q_u8(p2 + o + 16);
        const uint8x16_t r3a = vld1q_u8(p3 + o), r3b = vld1q_u8(p3 + o + 16);

        const int32x4_t a0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(r0a, mask_lo)), x0),
                                       vreinterpretq_s8_u8(vandq_u8(r0b, mask_lo)), x1);
        const int32x4_t b0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vshrq_n_u8(r0a, 4)), x2),
                                       vreinterpretq_s8_u8(vshrq_n_u8(r0b, 4)), x3);

        const int32x4_t a1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(r1a, mask_lo)), x0),
                                       vreinterpretq_s8_u8(vandq_u8(r1b, mask_lo)), x1);
        const int32x4_t b1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vshrq_n_u8(r1a, 4)), x2),
                                       vreinterpretq_s8_u8(vshrq_n_u8(r1b, 4)), x3);

        const int32x4_t a2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(r2a, mask_lo)), x0),
                                       vreinterpretq_s8_u8(vandq_u8(r2b, mask_lo)), x1);
        const int32x4_t b2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vshrq_n_u8(r2a, 4)), x2),
                                       vreinterpretq_s8_u8(vshrq_n_u8(r2b, 4)), x3);

        const int32x4_t a3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(r3a, mask_lo)), x0),
                                       vreinterpretq_s8_u8(vandq_u8(r3b, mask_lo)), x1);
        const int32x4_t b3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vshrq_n_u8(r3a, 4)), x2),
                                       vreinterpretq_s8_u8(vshrq_n_u8(r3b, 4)), x3);

        const int32x4_t sum4 = vpaddq_s32(vpaddq_s32(vaddq_s32(a0, b0), vaddq_s32(a1, b1)),
                                          vpaddq_s32(vaddq_s32(a2, b2), vaddq_s32(a3, b3)));
        const int32x4_t adj = vsubq_s32(sum4, vdupq_n_s32(x_bias8[b]));
        const float32x4_t eff_s = vmulq_n_f32(sw_f, x_scales[b]);
        acc = vfmaq_f32(acc, vcvtq_f32_s32(adj), eff_s);
    };
    alignas(16) float16x4_t sw_buf[8];
    const size_t nb8 = nb & ~size_t(7u);
    for (size_t c = 0, b = 0; c < cols; c += q4_block_size, ++b) {
        float32x4_t sw_f;
        if (b < nb8) {
            const size_t k = b & 7u;
            if (k == 0u) {
                float16x8_t sw_h[4];
                load_sw4x8_f16(sw0, sw1, sw2, sw3, b, sw_h);
                for (int i = 0; i < 4; ++i) {
                    sw_buf[2 * i] = vget_low_f16(sw_h[i]);
                    sw_buf[2 * i + 1] = vget_high_f16(sw_h[i]);
                }
            }
            sw_f = vcvt_f32_f16(sw_buf[k]);
        } else {
            sw_f = float32x4_t{float(sw0[b]), float(sw1[b]), float(sw2[b]), float(sw3[b])};
        }
        step64(c, b, sw_f);
    }
    if constexpr (HasBias)
        acc = vaddq_f32(vld1q_f32(bias), acc);
    vst1q_f32(y, acc);
}

// Register-clean 4xT zero-vsub Q4_b64 batched microkernel (T in {2, 4}, <= 26/32 NEON regs, 0 spills).
template <size_t T, bool HasBias>
__attribute__((noinline)) void dot_tile_4xT_q4_b64(const uint8_t *__restrict__ w, const float16_t *__restrict__ sw,
                                                   const float *__restrict__ bias, const int8_t *__restrict__ x,
                                                   const float *__restrict__ x_scales,
                                                   const int32_t *__restrict__ x_bias8, size_t cols, size_t n_blocks,
                                                   size_t y_stride, float *__restrict__ y) {
    const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
    float32x4_t acc[T];
    const int8_t *xp[T];
    for (size_t t = 0; t < T; ++t) {
        acc[t] = vdupq_n_f32(0.f);
        xp[t] = x + t * cols;
    }
    const size_t stride = cols >> 1;
    const uint8_t *p0 = w, *p1 = p0 + stride, *p2 = p1 + stride, *p3 = p2 + stride;
    const float16_t *sw0 = sw, *sw1 = sw0 + n_blocks, *sw2 = sw1 + n_blocks, *sw3 = sw2 + n_blocks;

    const auto step64 = [&](size_t c, size_t b, float32x4_t sw_f) noexcept {
        int32x4_t s0[T], s1[T], s2[T], s3[T];
        for (size_t t = 0; t < T; ++t) {
            s0[t] = vdupq_n_s32(0);
            s1[t] = vdupq_n_s32(0);
            s2[t] = vdupq_n_s32(0);
            s3[t] = vdupq_n_s32(0);
        }
        const size_t o = c >> 1;
        // Process low nibbles [0..15], [16..31] and high nibbles [32..47], [48..63] without spilling.
        for (size_t half = 0; half < 2; ++half) {
            const uint8x16_t r0 = vld1q_u8(p0 + o + half * 16);
            const uint8x16_t r1 = vld1q_u8(p1 + o + half * 16);
            const uint8x16_t r2 = vld1q_u8(p2 + o + half * 16);
            const uint8x16_t r3 = vld1q_u8(p3 + o + half * 16);

            const int8x16_t lo0 = vreinterpretq_s8_u8(vandq_u8(r0, mask_lo));
            const int8x16_t lo1 = vreinterpretq_s8_u8(vandq_u8(r1, mask_lo));
            const int8x16_t lo2 = vreinterpretq_s8_u8(vandq_u8(r2, mask_lo));
            const int8x16_t lo3 = vreinterpretq_s8_u8(vandq_u8(r3, mask_lo));
            for (size_t t = 0; t < T; ++t) {
                const int8x16_t vx = vld1q_s8(xp[t] + c + half * 16);
                s0[t] = vdotq_s32(s0[t], lo0, vx);
                s1[t] = vdotq_s32(s1[t], lo1, vx);
                s2[t] = vdotq_s32(s2[t], lo2, vx);
                s3[t] = vdotq_s32(s3[t], lo3, vx);
            }

            const int8x16_t hi0 = vreinterpretq_s8_u8(vshrq_n_u8(r0, 4));
            const int8x16_t hi1 = vreinterpretq_s8_u8(vshrq_n_u8(r1, 4));
            const int8x16_t hi2 = vreinterpretq_s8_u8(vshrq_n_u8(r2, 4));
            const int8x16_t hi3 = vreinterpretq_s8_u8(vshrq_n_u8(r3, 4));
            for (size_t t = 0; t < T; ++t) {
                const int8x16_t vx = vld1q_s8(xp[t] + c + 32 + half * 16);
                s0[t] = vdotq_s32(s0[t], hi0, vx);
                s1[t] = vdotq_s32(s1[t], hi1, vx);
                s2[t] = vdotq_s32(s2[t], hi2, vx);
                s3[t] = vdotq_s32(s3[t], hi3, vx);
            }
        }
        for (size_t t = 0; t < T; ++t) {
            const int32x4_t sum4 = vpaddq_s32(vpaddq_s32(s0[t], s1[t]), vpaddq_s32(s2[t], s3[t]));
            const int32x4_t adj = vsubq_s32(sum4, vdupq_n_s32(x_bias8[t * n_blocks + b]));
            const float32x4_t eff_s = vmulq_n_f32(sw_f, x_scales[t * n_blocks + b]);
            acc[t] = vfmaq_f32(acc[t], vcvtq_f32_s32(adj), eff_s);
        }
    };
    alignas(16) float16x4_t sw_buf[8];
    const size_t nb8 = n_blocks & ~size_t(7u);
    for (size_t c = 0, b = 0; c < cols; c += q4_block_size, ++b) {
        float32x4_t sw_f;
        if (b < nb8) {
            const size_t k = b & 7u;
            if (k == 0u) {
                float16x8_t sw_h[4];
                load_sw4x8_f16(sw0, sw1, sw2, sw3, b, sw_h);
                for (int i = 0; i < 4; ++i) {
                    sw_buf[2 * i] = vget_low_f16(sw_h[i]);
                    sw_buf[2 * i + 1] = vget_high_f16(sw_h[i]);
                }
            }
            sw_f = vcvt_f32_f16(sw_buf[k]);
        } else {
            sw_f = float32x4_t{float(sw0[b]), float(sw1[b]), float(sw2[b]), float(sw3[b])};
        }
        step64(c, b, sw_f);
    }
    float32x4_t vbias = vdupq_n_f32(0.f);
    if constexpr (HasBias)
        vbias = vld1q_f32(bias);
    for (size_t t = 0; t < T; ++t) {
        const float32x4_t out = HasBias ? vaddq_f32(vbias, acc[t]) : acc[t];
        vst1q_f32(y + t * y_stride, out);
    }
}

template <size_t T, bool HasBias>
__attribute__((noinline)) void dot_tile_1xT_q4_b64(const uint8_t *__restrict__ w, const float16_t *__restrict__ sw,
                                                   const float *__restrict__ bias, const int8_t *__restrict__ x,
                                                   const float *__restrict__ x_scales,
                                                   const int32_t *__restrict__ x_bias8, size_t cols, size_t n_blocks,
                                                   size_t y_stride, float *__restrict__ y) {
    const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
    float acc[T];
    const int8_t *xp[T];
    for (size_t t = 0; t < T; ++t) {
        acc[t] = 0.f;
        xp[t] = x + t * cols;
    }
    for (size_t c = 0, b = 0; c < cols; c += q4_block_size, ++b) {
        int32x4_t s[T];
        for (size_t t = 0; t < T; ++t)
            s[t] = vdupq_n_s32(0);
        const size_t o = c >> 1;
        for (size_t half = 0; half < 2; ++half) {
            const uint8x16_t r0 = vld1q_u8(w + o + half * 16);
            const int8x16_t lo = vreinterpretq_s8_u8(vandq_u8(r0, mask_lo));
            const int8x16_t hi = vreinterpretq_s8_u8(vshrq_n_u8(r0, 4));
            for (size_t t = 0; t < T; ++t) {
                s[t] = vdotq_s32(s[t], lo, vld1q_s8(xp[t] + c + half * 16));
                s[t] = vdotq_s32(s[t], hi, vld1q_s8(xp[t] + c + 32 + half * 16));
            }
        }
        const float sw_f = float(sw[b]);
        for (size_t t = 0; t < T; ++t) {
            const int32_t adj = vaddvq_s32(s[t]) - x_bias8[t * n_blocks + b];
            acc[t] = std::fma(float(adj), sw_f * x_scales[t * n_blocks + b], acc[t]);
        }
    }
    for (size_t t = 0; t < T; ++t)
        y[t * y_stride] = HasBias ? (bias[0] + acc[t]) : acc[t];
}

template <bool HasBias>
void run_rows_q4_b64(Matrix4View m, const int8_t *x, const float *x_scales, const int32_t *x_bias8, float *y,
                     size_t r_start, size_t r_end, bool single_lane = false) {
    const float *bias = HasBias ? m.bias : nullptr;
    const size_t stride = m.cols >> 1;
    const size_t nb = m.cols / q4_block_size;
    size_t r = r_start;
    if (!single_lane && m.cols >= 1024) {
        for (; r + 2 <= r_end; r += 2)
            dot_rows2_q4_b64<HasBias>(m.w + r * stride, m.scale + r * nb, HasBias ? bias + r : nullptr, x, x_scales,
                                      x_bias8, m.cols, y + r);
        for (; r < r_end; ++r)
            dot_row_r1_q4_b64<HasBias>(m.w + r * stride, m.scale + r * nb, HasBias ? bias + r : nullptr, x, x_scales,
                                       x_bias8, m.cols, y + r);
        return;
    }
    for (; r + 4 <= r_end; r += 4)
        dot_rows4_q4_b64<HasBias>(m.w + r * stride, m.scale + r * nb, HasBias ? bias + r : nullptr, x, x_scales,
                                  x_bias8, m.cols, y + r);
    for (; r < r_end; ++r)
        dot_row_r1_q4_b64<HasBias>(m.w + r * stride, m.scale + r * nb, HasBias ? bias + r : nullptr, x, x_scales,
                                   x_bias8, m.cols, y + r);
}

struct JobQ4B64 {
    Matrix4View m;
    const int8_t *x;
    const float *x_scales;
    const int32_t *x_bias8;
    float *y;
    size_t chunk_rows;
    bool static_split;
    RowChunkHook hook;
    void *hook_ctx;
    alignas(128) std::atomic<size_t> next_row;

    JobQ4B64(Matrix4View m_, const int8_t *x_, const float *xs_, const int32_t *xb_, float *y_, size_t chunk_,
             bool static_split_ = false, RowChunkHook hook_ = nullptr, void *hook_ctx_ = nullptr)
        : m(m_), x(x_), x_scales(xs_), x_bias8(xb_), y(y_), chunk_rows(chunk_), static_split(static_split_),
          hook(hook_), hook_ctx(hook_ctx_), next_row(0) {}
};

template <bool HasBias> void run_lane_q4_b64(void *ctx, size_t lane) {
    auto &p = *static_cast<JobQ4B64 *>(ctx);
    const Matrix4View m = p.m;
    if (p.static_split) {
        const size_t r0 = lane * p.chunk_rows;
        if (r0 < m.rows) {
            const size_t r1 = std::min(m.rows, r0 + p.chunk_rows);
            run_rows_q4_b64<HasBias>(m, p.x, p.x_scales, p.x_bias8, p.y, r0, r1);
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
        run_rows_q4_b64<HasBias>(m, p.x, p.x_scales, p.x_bias8, p.y, r0, r1);
        if (p.hook)
            p.hook(p.hook_ctx, lane, r0, r1);
    }
}

// FEAT_I8MM 4x8 zero-vsub Q4_b64 microkernel consuming pre-packed 2x8 activation panels (pack_x8_panel):
// halves nibble unpacks and weight loads vs 4x4 SDOT while keeping all accumulators and operands spill-free.
template <bool HasBias>
__attribute__((noinline, target("i8mm"))) void dot_tile_4x8_q4_b64_i8mm_xp(
    const uint8_t *__restrict__ w, const float16_t *__restrict__ sw, const float *__restrict__ bias,
    const int8_t *__restrict__ xp_pack, const float *__restrict__ x_scales, const int32_t *__restrict__ x_bias8,
    size_t cols, size_t n_blocks, size_t y_stride, float *__restrict__ y) {
    const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
    float32x4_t acc[8];
    for (size_t t = 0; t < 8u; ++t)
        acc[t] = vdupq_n_f32(0.f);
    const size_t stride = cols >> 1;
    const uint8_t *p0 = w, *p1 = p0 + stride, *p2 = p1 + stride, *p3 = p2 + stride;
    const float16_t *sw0 = sw, *sw1 = sw0 + n_blocks, *sw2 = sw1 + n_blocks, *sw3 = sw2 + n_blocks;

    alignas(16) float16x4_t sw_buf[8];
    const size_t nb8 = n_blocks & ~size_t(7u);
    for (size_t c = 0, b = 0; c < cols; c += q4_block_size, ++b) {
        float32x4_t sw_f;
        if (b < nb8) {
            const size_t k = b & 7u;
            if (k == 0u) {
                float16x8_t sw_h[4];
                load_sw4x8_f16(sw0, sw1, sw2, sw3, b, sw_h);
                for (int i = 0; i < 4; ++i) {
                    sw_buf[2 * i] = vget_low_f16(sw_h[i]);
                    sw_buf[2 * i + 1] = vget_high_f16(sw_h[i]);
                }
            }
            sw_f = vcvt_f32_f16(sw_buf[k]);
        } else {
            sw_f = float32x4_t{float(sw0[b]), float(sw1[b]), float(sw2[b]), float(sw3[b])};
        }
        int32x4_t c0[4], c1[4];
        for (size_t p = 0; p < 4u; ++p) {
            c0[p] = vdupq_n_s32(0);
            c1[p] = vdupq_n_s32(0);
        }
        const size_t o = c >> 1;
        for (size_t half = 0; half < 2u; ++half) {
            const uint8x16_t r0 = vld1q_u8(p0 + o + half * 16u);
            const uint8x16_t r1 = vld1q_u8(p1 + o + half * 16u);
            const uint8x16_t r2 = vld1q_u8(p2 + o + half * 16u);
            const uint8x16_t r3 = vld1q_u8(p3 + o + half * 16u);
            const int8_t *xp_lo = xp_pack + (c + half * 16u) * 8u;
            {
                const int8x16_t lo0 = vreinterpretq_s8_u8(vandq_u8(r0, mask_lo));
                const int8x16_t lo1 = vreinterpretq_s8_u8(vandq_u8(r1, mask_lo));
                const int8x16_t lo2 = vreinterpretq_s8_u8(vandq_u8(r2, mask_lo));
                const int8x16_t lo3 = vreinterpretq_s8_u8(vandq_u8(r3, mask_lo));
                const int8x16_t w01_a = i8mm_pair_lo(lo0, lo1);
                const int8x16_t w01_b = i8mm_pair_hi(lo0, lo1);
                const int8x16_t w23_a = i8mm_pair_lo(lo2, lo3);
                const int8x16_t w23_b = i8mm_pair_hi(lo2, lo3);
                for (size_t p = 0; p < 4u; ++p) {
                    const int8x16_t xa = vld1q_s8(xp_lo + p * 32u);
                    const int8x16_t xb_v = vld1q_s8(xp_lo + p * 32u + 16u);
                    c0[p] = vmmlaq_s32(vmmlaq_s32(c0[p], w01_a, xa), w01_b, xb_v);
                    c1[p] = vmmlaq_s32(vmmlaq_s32(c1[p], w23_a, xa), w23_b, xb_v);
                }
            }
            const int8_t *xp_hi = xp_lo + 256u;
            {
                const int8x16_t hi0 = vreinterpretq_s8_u8(vshrq_n_u8(r0, 4));
                const int8x16_t hi1 = vreinterpretq_s8_u8(vshrq_n_u8(r1, 4));
                const int8x16_t hi2 = vreinterpretq_s8_u8(vshrq_n_u8(r2, 4));
                const int8x16_t hi3 = vreinterpretq_s8_u8(vshrq_n_u8(r3, 4));
                const int8x16_t w01_a = i8mm_pair_lo(hi0, hi1);
                const int8x16_t w01_b = i8mm_pair_hi(hi0, hi1);
                const int8x16_t w23_a = i8mm_pair_lo(hi2, hi3);
                const int8x16_t w23_b = i8mm_pair_hi(hi2, hi3);
                for (size_t p = 0; p < 4u; ++p) {
                    const int8x16_t xa = vld1q_s8(xp_hi + p * 32u);
                    const int8x16_t xb_v = vld1q_s8(xp_hi + p * 32u + 16u);
                    c0[p] = vmmlaq_s32(vmmlaq_s32(c0[p], w01_a, xa), w01_b, xb_v);
                    c1[p] = vmmlaq_s32(vmmlaq_s32(c1[p], w23_a, xa), w23_b, xb_v);
                }
            }
        }
        for (size_t p = 0; p < 4u; ++p) {
            const int32x4_t s_even = vuzp1q_s32(c0[p], c1[p]);
            const int32x4_t s_odd = vuzp2q_s32(c0[p], c1[p]);
            const size_t t0 = 2u * p, t1 = 2u * p + 1u;
            const int32x4_t adj0 = vsubq_s32(s_even, vdupq_n_s32(x_bias8[t0 * n_blocks + b]));
            const int32x4_t adj1 = vsubq_s32(s_odd, vdupq_n_s32(x_bias8[t1 * n_blocks + b]));
            acc[t0] = vfmaq_f32(acc[t0], vcvtq_f32_s32(adj0), vmulq_n_f32(sw_f, x_scales[t0 * n_blocks + b]));
            acc[t1] = vfmaq_f32(acc[t1], vcvtq_f32_s32(adj1), vmulq_n_f32(sw_f, x_scales[t1 * n_blocks + b]));
        }
    }
    float32x4_t vbias = vdupq_n_f32(0.f);
    if constexpr (HasBias)
        vbias = vld1q_f32(bias);
    for (size_t t = 0; t < 8u; ++t)
        vst1q_f32(y + t * y_stride, HasBias ? vaddq_f32(vbias, acc[t]) : acc[t]);
}

template <bool HasBias>
void run_gemm_rows_q4_b64(Matrix4View m, const int8_t *x, const int8_t *xp_packed, const float *x_scales,
                          const int32_t *x_bias8, size_t batch, float *y, size_t r_start, size_t r_end) {
    const float *bias = HasBias ? m.bias : nullptr;
    const size_t stride = m.cols >> 1;
    const size_t n_blocks = m.cols / q4_block_size;
    const size_t raw_batch_blk = gemm4_batch_blk(m.cols);
    const size_t batch_blk = xp_packed ? (raw_batch_blk & ~size_t(7u)) : raw_batch_blk;
    const size_t row_blk = batch > batch_blk ? size_t(32) : (r_end - r_start);
    for (size_t rb0 = r_start; rb0 < r_end; rb0 += row_blk) {
        const size_t rb1 = std::min(r_end, rb0 + row_blk);
        const size_t rb4_end = rb0 + ((rb1 - rb0) & ~size_t(3u));
        for (size_t b0 = 0; b0 < batch; b0 += batch_blk) {
            const size_t b1 = std::min(batch, b0 + batch_blk);
            size_t b_tail = b0;
            if (xp_packed && rb4_end > rb0) {
                for (; b_tail + 8u <= b1; b_tail += 8u) {
                    const int8_t *xp_panel = xp_packed + b_tail * m.cols;
                    for (size_t r = rb0; r < rb4_end; r += 4u) {
                        dot_tile_4x8_q4_b64_i8mm_xp<HasBias>(m.w + r * stride, m.scale + r * n_blocks,
                                                             HasBias ? bias + r : nullptr, xp_panel,
                                                             x_scales + b_tail * n_blocks, x_bias8 + b_tail * n_blocks,
                                                             m.cols, n_blocks, m.rows, y + b_tail * m.rows + r);
                    }
                }
            }
            if (b_tail < b1) {
                for (size_t r = rb0; r < rb4_end; r += 4u) {
                    const uint8_t *wr = m.w + r * stride;
                    const float16_t *sr = m.scale + r * n_blocks;
                    const float *br = HasBias ? bias + r : nullptr;
                    size_t b = b_tail;
                    for (; b + 4 <= b1; b += 4)
                        dot_tile_4xT_q4_b64<4, HasBias>(wr, sr, br, x + b * m.cols, x_scales + b * n_blocks,
                                                        x_bias8 + b * n_blocks, m.cols, n_blocks, m.rows,
                                                        y + b * m.rows + r);
                    for (; b + 2 <= b1; b += 2)
                        dot_tile_4xT_q4_b64<2, HasBias>(wr, sr, br, x + b * m.cols, x_scales + b * n_blocks,
                                                        x_bias8 + b * n_blocks, m.cols, n_blocks, m.rows,
                                                        y + b * m.rows + r);
                    for (; b < b1; ++b)
                        dot_rows4_q4_b64<HasBias>(wr, sr, br, x + b * m.cols, x_scales + b * n_blocks,
                                                  x_bias8 + b * n_blocks, m.cols, y + b * m.rows + r);
                }
            }
            for (size_t r = rb4_end; r < rb1; ++r) {
                const uint8_t *wr = m.w + r * stride;
                const float16_t *sr = m.scale + r * n_blocks;
                const float *br = HasBias ? bias + r : nullptr;
                size_t b = b0;
                for (; b + 4 <= b1; b += 4)
                    dot_tile_1xT_q4_b64<4, HasBias>(wr, sr, br, x + b * m.cols, x_scales + b * n_blocks,
                                                    x_bias8 + b * n_blocks, m.cols, n_blocks, m.rows,
                                                    y + b * m.rows + r);
                for (; b < b1; ++b)
                    dot_row_r1_q4_b64<HasBias>(wr, sr, br, x + b * m.cols, x_scales + b * n_blocks,
                                               x_bias8 + b * n_blocks, m.cols, y + b * m.rows + r);
            }
        }
    }
}

struct GemmJobQ4 {
    Matrix4View m;
    const int8_t *x;
    const int8_t *xp_packed;
    const float *x_scales;
    const int32_t *x_bias8;
    size_t batch;
    float *y;
    size_t chunk_rows;
    RowChunkHook hook;
    void *hook_ctx;
    alignas(128) std::atomic<size_t> next_row;

    GemmJobQ4(Matrix4View m_, const int8_t *x_, const int8_t *xp_, const float *xs_, const int32_t *xb_, size_t batch_,
              float *y_, size_t chunk_, RowChunkHook hook_ = nullptr, void *hook_ctx_ = nullptr)
        : m(m_), x(x_), xp_packed(xp_), x_scales(xs_), x_bias8(xb_), batch(batch_), y(y_), chunk_rows(chunk_),
          hook(hook_), hook_ctx(hook_ctx_), next_row(0) {}
};

template <bool HasBias> void run_gemm_lane_q4_b64(void *ctx, size_t lane) {
    auto &p = *static_cast<GemmJobQ4 *>(ctx);
    const Matrix4View m = p.m;
    for (;;) {
        const size_t r0 = p.next_row.fetch_add(p.chunk_rows, std::memory_order_relaxed);
        if (r0 >= m.rows)
            break;
        const size_t r1 = std::min(m.rows, r0 + p.chunk_rows);
        run_gemm_rows_q4_b64<HasBias>(m, p.x, p.xp_packed, p.x_scales, p.x_bias8, p.batch, p.y, r0, r1);
        if (p.hook)
            p.hook(p.hook_ctx, lane, r0, r1);
    }
}

template <typename ParallelFn>
void gemv4_b64_impl(Matrix4View m, const int8_t *x, const float *x_scales, const int32_t *x_bias8, float *y,
                    size_t max_lanes_cap, size_t min_parallel_weights, bool static_split, RowChunkHook hook,
                    void *hook_ctx, size_t hook_tile, const char *ctx, ParallelFn &&run_parallel) {
    validate_matrix4_shape(m, ctx);
    if (m.rows == 0)
        return;
    if (!y)
        throw std::invalid_argument(std::string(ctx) + ": null output pointer");
    if (!x_scales)
        throw std::invalid_argument(std::string(ctx) + ": null x_scales pointer");
    const size_t n_blocks = m.cols / q4_block_size;
    if (all_zero_scales(x_scales, n_blocks)) {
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
    std::array<int32_t, 64> stack_bias;
    std::vector<int32_t> heap_bias;
    const int32_t *xb_ptr = x_bias8;
    if (!xb_ptr) {
        int32_t *dst = stack_bias.data();
        if (n_blocks > stack_bias.size()) {
            heap_bias.resize(n_blocks);
            dst = heap_bias.data();
        }
        compute_x_bias8_b64_rows(x, 1, m.cols, dst);
        xb_ptr = dst;
    }

    const size_t allowed = (max_lanes_cap > 1 && m.rows >= 32 && m.rows * m.cols >= min_parallel_weights)
                               ? std::min(max_lanes_cap, (m.rows + 31u) / 32u)
                               : 1;
    const size_t row_align = m.cols >= 1024 ? size_t(2u) : size_t(4u);
    const size_t chunk = [&]() noexcept -> size_t {
        if (!hook) {
            return static_split ? static_chunk_rows(m.rows, allowed, row_align)
                                : ((stream_chunk_rows(m.rows, allowed) + row_align - 1u) & ~(row_align - 1u));
        }
        const size_t eff_tile = std::max<size_t>(row_align, ((hook_tile + row_align - 1u) / row_align) * row_align);
        if (m.rows <= eff_tile)
            return m.rows;
        if (static_split)
            return static_chunk_rows(m.rows, allowed, eff_tile);
        const size_t raw = stream_chunk_rows(m.rows, allowed);
        return std::clamp<size_t>(((raw + eff_tile - 1u) / eff_tile) * eff_tile, eff_tile, size_t(512u));
    }();
    const size_t eff = std::min(allowed, (m.rows + chunk - 1) / chunk);
    if (eff <= 1) {
        if (!m.bias)
            run_rows_q4_b64<false>(m, x, x_scales, xb_ptr, y, 0, m.rows, /*single_lane=*/true);
        else
            run_rows_q4_b64<true>(m, x, x_scales, xb_ptr, y, 0, m.rows, /*single_lane=*/true);
        if (hook)
            hook(hook_ctx, 0, 0, m.rows);
        return;
    }
    JobQ4B64 job(m, x, x_scales, xb_ptr, y, chunk, static_split, hook, hook_ctx);
    run_parallel(eff, !m.bias ? &run_lane_q4_b64<false> : &run_lane_q4_b64<true>, &job);
}

inline int8_t *align128_xp_scratch(int8_t *xp_scratch, size_t xp_scratch_bytes, size_t xp_bytes) noexcept {
    if (!xp_scratch || xp_scratch_bytes < xp_bytes)
        return nullptr;
    const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(xp_scratch);
    const uintptr_t aligned_addr = (raw_addr + 127u) & ~uintptr_t(127u);
    const size_t pad_bytes = size_t(aligned_addr - raw_addr);
    return (xp_scratch_bytes - pad_bytes >= xp_bytes) ? reinterpret_cast<int8_t *>(aligned_addr) : nullptr;
}

template <typename ParallelFn>
void gemm4_b64_impl(Matrix4View m, const int8_t *x, const float *x_scales, const int32_t *x_bias8, size_t batch,
                    float *y, size_t max_lanes_cap, size_t min_parallel_work, bool hw_has_i8mm, GemmIsa isa,
                    int8_t *xp_scratch, size_t xp_scratch_bytes, RowChunkHook hook, void *hook_ctx, size_t hook_tile,
                    const char *ctx, ParallelFn &&run_parallel, const int8_t *prepacked_xp = nullptr) {
    validate_gemm4_shape(m, batch, ctx);
    if (batch == 0 || m.rows == 0)
        return;
    if (!x_scales)
        throw std::invalid_argument(std::string(ctx) + ": null x_scales pointer");
    if (batch == 1) {
        gemv4_b64_impl(m, x, x_scales, x_bias8, y, max_lanes_cap, min_parallel_work, /*static_split=*/false, hook,
                       hook_ctx, hook_tile, ctx, std::forward<ParallelFn>(run_parallel));
        return;
    }
    if (!m.w || !m.scale || !x || !y)
        throw std::invalid_argument(std::string(ctx) + ": null input or output pointer");
    const bool use_i8mm = resolve_use_i8mm_q4(isa, hw_has_i8mm, m.rows, m.cols, batch);
    const size_t n_blocks = m.cols / q4_block_size;
    const size_t total_blocks = batch * n_blocks;
    std::array<int32_t, 4096> stack_bias;
    std::vector<int32_t> heap_bias;
    const int32_t *xb_ptr = x_bias8;
    if (!xb_ptr) {
        int32_t *dst = stack_bias.data();
        if (total_blocks > stack_bias.size()) {
            heap_bias.resize(total_blocks);
            dst = heap_bias.data();
        }
        compute_x_bias8_b64_rows(x, batch, m.cols, dst);
        xb_ptr = dst;
    }

    // Pre-pack all 2x8 FEAT_I8MM activation panels once per gemm4_b64 call on 128 B cacheline-isolated caller scratch
    // (shared strictly read-only across all worker lanes, eliminating worker-stack xp_buf and per-chunk repacking).
    const size_t n_panels = batch / 8u;
    const size_t xp_bytes = n_panels * 8u * m.cols;
    Aligned128Buf owned_xp;
    const int8_t *xp_packed = nullptr;
    if (use_i8mm && n_panels > 0) {
        if (prepacked_xp) {
            xp_packed = prepacked_xp;
        } else {
            int8_t *xp_dst = align128_xp_scratch(xp_scratch, xp_scratch_bytes, xp_bytes);
            if (!xp_dst) {
                owned_xp = alloc_aligned128(xp_bytes);
                xp_dst = owned_xp.get();
            }
            pack_x8_panels(x, m.cols, n_panels, xp_dst);
            xp_packed = xp_dst;
        }
    }

    const size_t allowed = (max_lanes_cap > 1 && m.rows >= 32 && batch * m.rows * m.cols >= min_parallel_work)
                               ? std::min(max_lanes_cap, (m.rows + 31u) / 32u)
                               : 1;
    const size_t chunk = [&]() noexcept -> size_t {
        if (!hook)
            return (gemm_chunk_rows(m.rows, batch, allowed) + 3u) & ~size_t(3u);
        const size_t eff_tile = std::max<size_t>(size_t(4u), (hook_tile + 3u) & ~size_t(3u));
        if (m.rows <= eff_tile)
            return m.rows;
        const size_t raw = gemm_chunk_rows(m.rows, batch, allowed);
        return std::clamp<size_t>(((raw + eff_tile - 1u) / eff_tile) * eff_tile, eff_tile, size_t(512u));
    }();
    const size_t eff = std::min(allowed, (m.rows + chunk - 1) / chunk);
    if (eff <= 1) {
        if (!m.bias)
            run_gemm_rows_q4_b64<false>(m, x, xp_packed, x_scales, xb_ptr, batch, y, 0, m.rows);
        else
            run_gemm_rows_q4_b64<true>(m, x, xp_packed, x_scales, xb_ptr, batch, y, 0, m.rows);
        if (hook)
            hook(hook_ctx, 0, 0, m.rows);
        return;
    }
    GemmJobQ4 job(m, x, xp_packed, x_scales, xb_ptr, batch, y, chunk, hook, hook_ctx);
    run_parallel(eff, !m.bias ? &run_gemm_lane_q4_b64<false> : &run_gemm_lane_q4_b64<true>, &job);
}

} // namespace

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
constexpr size_t parallel_min_weights = size_t(2) << 20;
constexpr size_t team_min_weights = 16384;
constexpr size_t max_lanes = LaneTeam::max_team_lanes;

void gemv8(Matrix8View m, const int8_t *x, float x_scale, float *y, size_t lanes) {
    gemv8_impl(m, x, x_scale, y, std::clamp<size_t>(lanes, 1, max_lanes), parallel_min_weights,
               /*static_split=*/false, "gemv8", [](size_t eff, void (*fn)(void *, size_t), void *job) {
                   dispatch_apply_f(eff, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), job, fn);
               });
}

void gemm8(Matrix8View m, const int8_t *x, const float *x_scale, size_t batch, float *y, size_t lanes) {
    gemm8_impl(m, x, x_scale, batch, y, std::clamp<size_t>(lanes, 1, max_lanes), parallel_min_weights, "gemm8",
               [](size_t eff, void (*fn)(void *, size_t), void *job) {
                   dispatch_apply_f(eff, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), job, fn);
               });
}

bool cpu_has_i8mm() noexcept { return probe_i8mm(); }

void gemv8_b64(Matrix8View m, const int8_t *x, const float *x_scales, float *y, size_t lanes) {
    gemv8_b64_impl(m, x, x_scales, y, std::clamp<size_t>(lanes, 1, max_lanes), parallel_min_weights,
                   /*static_split=*/false, nullptr, nullptr, "gemv8_b64",
                   [](size_t eff, void (*fn)(void *, size_t), void *job) {
                       dispatch_apply_f(eff, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), job, fn);
                   });
}

void gemm8_b64(Matrix8View m, const int8_t *x, const float *x_scales, size_t batch, float *y, size_t lanes) {
    gemm8_b64_impl(m, x, x_scales, batch, y, std::clamp<size_t>(lanes, 1, max_lanes), parallel_min_weights, nullptr,
                   nullptr, "gemm8_b64", [](size_t eff, void (*fn)(void *, size_t), void *job) {
                       dispatch_apply_f(eff, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), job, fn);
                   });
}

void gemv4_b64(Matrix4View m, const int8_t *x, const float *x_scales, const int32_t *x_bias8, float *y,
               size_t lanes) {
    gemv4_b64_impl(m, x, x_scales, x_bias8, y, std::clamp<size_t>(lanes, 1, max_lanes), parallel_min_weights,
                   /*static_split=*/false, nullptr, nullptr, hook_row_tile, "gemv4_b64",
                   [](size_t eff, void (*fn)(void *, size_t), void *job) {
                       dispatch_apply_f(eff, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), job, fn);
                   });
}

void gemm4_b64_isa(Matrix4View m, const int8_t *x, const float *x_scales, const int32_t *x_bias8, size_t batch,
                   float *y, size_t lanes, GemmIsa isa) {
    const bool hw_i8mm = (isa == GemmIsa::sdot) ? false : ((batch >= 4u && m.rows >= 4u) && probe_i8mm());
    gemm4_b64_impl(m, x, x_scales, x_bias8, batch, y, std::clamp<size_t>(lanes, 1, max_lanes), parallel_min_weights,
                   hw_i8mm, isa, nullptr, 0, nullptr, nullptr, hook_row_tile, "gemm4_b64",
                   [](size_t eff, void (*fn)(void *, size_t), void *job) {
                       dispatch_apply_f(eff, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), job, fn);
                   });
}

void gemm4_b64(Matrix4View m, const int8_t *x, const float *x_scales, const int32_t *x_bias8, size_t batch, float *y,
               size_t lanes) {
    gemm4_b64_isa(m, x, x_scales, x_bias8, batch, y, lanes, GemmIsa::auto_dispatch);
}

void gemv4_b64(Matrix4View m, const int8_t *x, const float *x_scales, float *y, size_t lanes) {
    gemv4_b64(m, x, x_scales, nullptr, y, lanes);
}

void gemm4_b64(Matrix4View m, const int8_t *x, const float *x_scales, size_t batch, float *y, size_t lanes) {
    gemm4_b64(m, x, x_scales, nullptr, batch, y, lanes);
}

namespace {
uint32_t read_p_cores() noexcept {
    uint32_t p_cores = 0;
    size_t sz = sizeof p_cores;
    if (sysctlbyname("hw.perflevel0.physicalcpu", &p_cores, &sz, nullptr, 0) != 0 || p_cores == 0)
        p_cores = 1;
    return p_cores;
}

bool is_homogeneous_pcore_team(size_t n_lanes) noexcept {
    const uint32_t p_cores = read_p_cores();
    return p_cores >= 4u && n_lanes <= size_t(p_cores);
}
} // namespace

// Interactive worker lane count clamped to [1, 8]: uses all P-cores on multi-cluster M-series for full DRAM bandwidth,
// while P+E cores share dynamic stealing on 2P+4E iPhones.
size_t perf_lanes() {
    const uint32_t p_cores = read_p_cores();
    uint32_t total = p_cores;
    // On 2P+4E Apple Silicon (iPhone A15-A18), P-cores alone under-utilize memory bandwidth; dynamic row stealing
    // lets P+E cores cooperate cleanly without straggler stalls while keeping M-series (4P+) strictly on P-cores.
    if (p_cores < 4) {
        uint32_t e_cores = 0;
        size_t sz = sizeof e_cores;
        if (sysctlbyname("hw.perflevel1.physicalcpu", &e_cores, &sz, nullptr, 0) == 0)
            total += e_cores;
    }
    return std::clamp<size_t>(total, 1, max_lanes);
}

static_assert(std::atomic<uint64_t>::is_always_lock_free, "LaneTeam requires lock-free atomic uint64_t");
static_assert(std::atomic<uint32_t>::is_always_lock_free, "LaneTeam requires lock-free atomic uint32_t");
static_assert(std::atomic<size_t>::is_always_lock_free, "LaneTeam requires lock-free atomic size_t");
static_assert(std::atomic<bool>::is_always_lock_free, "LaneTeam requires lock-free atomic bool");
static_assert(sizeof(std::atomic<uint64_t>) == sizeof(uint64_t) && alignof(std::atomic<uint64_t>) >= sizeof(uint64_t),
              "LaneTeam requires 8-byte layout-compatible atomic<uint64_t> for os_sync_wait_on_address");

// On homogeneous P-core M-series (p_cores >= 4 and lanes <= p_cores), single contiguous static row slices avoid
// cross-cluster atomic fetch_add bouncing and L2 stream-prefetcher breaks across all active P-cores.
LaneTeam::LaneTeam(size_t lanes)
    : n_lanes_(std::clamp<size_t>(lanes, 1, max_team_lanes)),
      static_gemv_(is_homogeneous_pcore_team(n_lanes_)),
      has_i8mm_(probe_i8mm()),
      spin_ticks_(us_to_ticks(read_cntfrq(), 100)) {
    worker_kq_.fill(-1);
    done_kq_.fill(-1);
    if (__builtin_available(macOS 14.4, iOS 17.4, *))
        use_wait_on_addr_ = true;
    size_t started = 0;
    try {
        if (n_lanes_ > 1 && !use_wait_on_addr_) {
            for (size_t id = 1; id < n_lanes_; ++id) {
                worker_kq_[id - 1] = open_user_kq();
                done_kq_[id] = open_user_kq();
            }
        }
        for (size_t id = 1; id < n_lanes_; ++id) {
            workers_[id - 1] = std::thread(&LaneTeam::worker_loop, this, id);
            ++started;
        }
    } catch (...) {
        shutdown_workers(started);
        throw;
    }
}

LaneTeam::~LaneTeam() {
    static_assert(unpack_worker_gen(pack_worker_state(0x123456789ULL, kPhaseSkipped)) == 0x123456789ULL &&
                  unpack_worker_phase(pack_worker_state(7u, kPhaseRunning)) == kPhaseRunning);
    shutdown_workers(n_lanes_ > 1 ? n_lanes_ - 1 : 0);
}

void LaneTeam::shutdown_workers(size_t started_workers) noexcept {
    if (started_workers > 0) {
        stop_.store(true, std::memory_order_release);
        const uint64_t g = ++next_gen_;
        for (size_t i = 0; i < started_workers; ++i) {
            const size_t id = i + 1;
            worker_[id].state.store(pack_worker_state(g, kPhaseSkipped), std::memory_order_seq_cst);
            if (worker_[id].parked.load(std::memory_order_seq_cst))
                wake_worker(id);
        }
        for (size_t i = 0; i < started_workers; ++i) {
            if (workers_[i].joinable())
                workers_[i].join();
        }
    }
    close_fallback_kqs();
}

void LaneTeam::close_fallback_kqs() noexcept {
    for (int &fd : worker_kq_) {
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
    }
    for (int &fd : done_kq_) {
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
    }
}

void LaneTeam::wake_worker(size_t lane_id) noexcept {
    if (use_wait_on_addr_) {
        if (__builtin_available(macOS 14.4, iOS 17.4, *)) {
            (void)os_sync_wake_by_address_any(static_cast<void *>(&worker_[lane_id].state), sizeof(uint64_t),
                                              OS_SYNC_WAKE_BY_ADDRESS_NONE);
            return;
        }
    }
    trigger_user_kq(worker_kq_[lane_id - 1]);
}

void LaneTeam::park_worker(size_t lane_id, uint64_t expected) noexcept {
    if (use_wait_on_addr_) {
        if (__builtin_available(macOS 14.4, iOS 17.4, *)) {
            const int rc = os_sync_wait_on_address(static_cast<void *>(&worker_[lane_id].state), expected,
                                                   sizeof(uint64_t), OS_SYNC_WAIT_ON_ADDRESS_NONE);
            if (rc < 0 && errno == ENOMEM)
                std::this_thread::yield();
            return;
        }
    }
    wait_user_kq(worker_kq_[lane_id - 1]);
}

void LaneTeam::wake_done(size_t lane_id) noexcept {
    if (use_wait_on_addr_) {
        if (__builtin_available(macOS 14.4, iOS 17.4, *)) {
            (void)os_sync_wake_by_address_any(static_cast<void *>(&done_[lane_id].gen), sizeof(uint64_t),
                                              OS_SYNC_WAKE_BY_ADDRESS_NONE);
            return;
        }
    }
    trigger_user_kq(done_kq_[lane_id]);
}

void LaneTeam::park_done(size_t lane_id, uint64_t expected) noexcept {
    if (use_wait_on_addr_) {
        if (__builtin_available(macOS 14.4, iOS 17.4, *)) {
            const int rc = os_sync_wait_on_address(static_cast<void *>(&done_[lane_id].gen), expected,
                                                   sizeof(uint64_t), OS_SYNC_WAIT_ON_ADDRESS_NONE);
            if (rc < 0 && errno == ENOMEM)
                std::this_thread::yield();
            return;
        }
    }
    wait_user_kq(done_kq_[lane_id]);
}

void LaneTeam::worker_loop(size_t lane_id) {
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    uint64_t seen_gen = 0;
    for (;;) {
        uint64_t cur = spin_yield_park(
            worker_[lane_id].state, worker_[lane_id].parked, worker_[lane_id].state.load(std::memory_order_acquire),
            spin_ticks_, [seen_gen](uint64_t v) noexcept { return unpack_worker_gen(v) > seen_gen; },
            [this](bool seq_cst) noexcept {
                return stop_.load(seq_cst ? std::memory_order_seq_cst : std::memory_order_acquire);
            },
            [this, lane_id](uint64_t expected) noexcept { park_worker(lane_id, expected); });
        if (stop_.load(std::memory_order_acquire))
            return;
        const uint64_t g = unpack_worker_gen(cur);
        if (unpack_worker_phase(cur) != kPhaseReady) {
            // Lane 0 already reclaimed generation g as kPhaseSkipped after active lanes stole all chunks.
            seen_gen = g;
            continue;
        }
        uint64_t expected = pack_worker_state(g, kPhaseReady);
        if (!worker_[lane_id].state.compare_exchange_strong(expected, pack_worker_state(g, kPhaseRunning),
                                                            std::memory_order_acq_rel, std::memory_order_acquire)) {
            // Either lane 0 reclaimed generation g as kPhaseSkipped, or already dispatched generation g' > g.
            // Advance seen_gen only to g so any newer generation g' > g runs immediately on the next loop iteration.
            seen_gen = g;
            continue;
        }
        seen_gen = g;
        if (stop_.load(std::memory_order_acquire))
            return;
        if (lane_id < task_.active_lanes)
            task_.fn(task_.ctx, lane_id);
        done_[lane_id].gen.store(g, std::memory_order_seq_cst);
        if (done_[lane_id].waiting.load(std::memory_order_seq_cst))
            wake_done(lane_id);
    }
}

void LaneTeam::dispatch_lanes(size_t active_lanes, void (*fn)(void *, size_t), void *ctx, bool reclaim_unclaimed) {
    if (active_lanes == 0)
        return;
    if (n_lanes_ <= 1 || active_lanes == 1) {
        for (size_t i = 0; i < active_lanes; ++i)
            fn(ctx, i);
        return;
    }
    const size_t clamped = std::min(active_lanes, n_lanes_);
    task_ = Task{fn, ctx, clamped};
    const uint64_t g = ++next_gen_;
    // Wake ONLY the active_lanes - 1 workers needed for this projection; idle lanes stay parked.
    for (size_t id = 1; id < clamped; ++id) {
        worker_[id].state.store(pack_worker_state(g, kPhaseReady), std::memory_order_seq_cst);
        if (worker_[id].parked.load(std::memory_order_seq_cst))
            wake_worker(id);
    }
    fn(ctx, 0);
    for (size_t id = 1; id < clamped; ++id) {
        uint64_t cur = done_[id].gen.load(std::memory_order_acquire);
        if (cur >= g)
            continue;
        if (reclaim_unclaimed) {
            // fn(ctx, 0) returned after dynamic chunk stealing exhausted all rows; if worker id is still preempted
            // on a busy P-core in kPhaseReady, atomically mark it kPhaseSkipped so it never touches task_ (ctx)
            // and never stalls lane 0 across a scheduler quantum.
            uint64_t expected = pack_worker_state(g, kPhaseReady);
            if (worker_[id].state.compare_exchange_strong(expected, pack_worker_state(g, kPhaseSkipped),
                                                          std::memory_order_seq_cst, std::memory_order_seq_cst)) {
                continue;
            }
            cur = done_[id].gen.load(std::memory_order_acquire);
            if (cur >= g)
                continue;
        }
        (void)spin_yield_park(
            done_[id].gen, done_[id].waiting, cur, spin_ticks_, [g](uint64_t v) noexcept { return v >= g; },
            [](bool) noexcept { return false; },
            [this, id](uint64_t expected) noexcept { park_done(id, expected); });
    }
}

void LaneTeam::parallel_for(size_t active_lanes, void (*fn)(void *, size_t), void *ctx) {
    dispatch_lanes(active_lanes, fn, ctx, /*reclaim_unclaimed=*/false);
}

void LaneTeam::parallel_for_steal(size_t active_lanes, void (*fn)(void *, size_t), void *ctx) {
    dispatch_lanes(active_lanes, fn, ctx, /*reclaim_unclaimed=*/true);
}

void LaneTeam::gemv8(Matrix8View m, const int8_t *x, float x_scale, float *y) {
    auto dispatch_fn = [this](size_t eff, void (*fn)(void *, size_t), void *job) {
        if (static_gemv_)
            parallel_for(eff, fn, job);
        else
            parallel_for_steal(eff, fn, job);
    };
    gemv8_impl(m, x, x_scale, y, n_lanes_, team_min_weights, static_gemv_, "LaneTeam::gemv8", dispatch_fn);
}

void LaneTeam::gemm8(Matrix8View m, const int8_t *x, const float *x_scale, size_t batch, float *y) {
    gemm8_impl(m, x, x_scale, batch, y, n_lanes_, team_min_weights, "LaneTeam::gemm8",
               [this](size_t eff, void (*fn)(void *, size_t), void *job) { parallel_for_steal(eff, fn, job); });
}

void LaneTeam::gemv8_b64(Matrix8View m, const int8_t *x, const float *x_scales, float *y, RowChunkHook hook,
                         void *hook_ctx) {
    auto dispatch_fn = [this](size_t eff, void (*fn)(void *, size_t), void *job) {
        if (static_gemv_)
            parallel_for(eff, fn, job);
        else
            parallel_for_steal(eff, fn, job);
    };
    gemv8_b64_impl(m, x, x_scales, y, n_lanes_, team_min_weights, static_gemv_, hook, hook_ctx, "LaneTeam::gemv8_b64",
                   dispatch_fn);
}

void LaneTeam::gemv8_b64(Matrix8View m, const int8_t *x, const float *x_scales, float *y) {
    gemv8_b64(m, x, x_scales, y, nullptr, nullptr);
}

void LaneTeam::gemm8_b64(Matrix8View m, const int8_t *x, const float *x_scales, size_t batch, float *y,
                         RowChunkHook hook, void *hook_ctx) {
    gemm8_b64_impl(m, x, x_scales, batch, y, n_lanes_, team_min_weights, hook, hook_ctx, "LaneTeam::gemm8_b64",
                   [this](size_t eff, void (*fn)(void *, size_t), void *job) { parallel_for_steal(eff, fn, job); });
}

void LaneTeam::gemm8_b64(Matrix8View m, const int8_t *x, const float *x_scales, size_t batch, float *y) {
    gemm8_b64(m, x, x_scales, batch, y, nullptr, nullptr);
}

void LaneTeam::gemv4_b64(Matrix4View m, const int8_t *x, const float *x_scales, const int32_t *x_bias8, float *y) {
    auto dispatch_fn = [this](size_t eff, void (*fn)(void *, size_t), void *job) {
        if (static_gemv_)
            parallel_for(eff, fn, job);
        else
            parallel_for_steal(eff, fn, job);
    };
    gemv4_b64_impl(m, x, x_scales, x_bias8, y, n_lanes_, team_min_weights, static_gemv_, nullptr, nullptr,
                   hook_row_tile, "LaneTeam::gemv4_b64", dispatch_fn);
}

void LaneTeam::gemm4_b64_isa(Matrix4View m, const int8_t *x, const float *x_scales, const int32_t *x_bias8,
                             size_t batch, float *y, GemmIsa isa) {
    gemm4_b64_impl(m, x, x_scales, x_bias8, batch, y, n_lanes_, team_min_weights, has_i8mm_, isa, nullptr, 0, nullptr,
                   nullptr, hook_row_tile, "LaneTeam::gemm4_b64",
                   [this](size_t eff, void (*fn)(void *, size_t), void *job) { parallel_for_steal(eff, fn, job); });
}

void LaneTeam::gemm4_b64(Matrix4View m, const int8_t *x, const float *x_scales, const int32_t *x_bias8, size_t batch,
                         float *y) {
    gemm4_b64_isa(m, x, x_scales, x_bias8, batch, y, GemmIsa::auto_dispatch);
}

void LaneTeam::gemv4_b64(Matrix4View m, const int8_t *x, const float *x_scales, float *y) {
    gemv4_b64(m, x, x_scales, nullptr, y);
}

void LaneTeam::gemm4_b64(Matrix4View m, const int8_t *x, const float *x_scales, size_t batch, float *y) {
    gemm4_b64(m, x, x_scales, nullptr, batch, y);
}

void team_gemv4_b64_hook(LaneTeam &team, Matrix4View m, const int8_t *x, const float *x_scales,
                         const int32_t *x_bias8, float *y, RowChunkHook hook, void *hook_ctx) {
    const bool static_gemv = is_homogeneous_pcore_team(team.lanes());
    auto dispatch_fn = [&team, static_gemv](size_t eff, void (*fn)(void *, size_t), void *job) {
        if (static_gemv)
            team.parallel_for(eff, fn, job);
        else
            team.parallel_for_steal(eff, fn, job);
    };
    gemv4_b64_impl(m, x, x_scales, x_bias8, y, team.lanes(), team_min_weights, static_gemv, hook, hook_ctx,
                   hook_row_tile, "LaneTeam::gemv4_b64", dispatch_fn);
}

const int8_t *prepack_gemm4_x_panels(const LaneTeam &team, size_t cols, const int8_t *x, size_t batch,
                                     int8_t *xp_scratch, size_t xp_scratch_bytes, GemmIsa isa) noexcept {
    if (!x || cols == 0 || (cols % q4_block_size) != 0 || cols > max_k || batch < 8u)
        return nullptr;
    if (isa == GemmIsa::sdot)
        return nullptr;
    const bool can_i8mm = (isa == GemmIsa::i8mm) ? probe_i8mm() : team.has_i8mm();
    if (!can_i8mm)
        return nullptr;
    const size_t n_panels = batch / 8u;
    int8_t *xp_dst = align128_xp_scratch(xp_scratch, xp_scratch_bytes, n_panels * 8u * cols);
    if (!xp_dst)
        return nullptr;
    pack_x8_panels(x, cols, n_panels, xp_dst);
    return xp_dst;
}

void team_gemm4_b64_scratch(LaneTeam &team, Matrix4View m, const int8_t *x, const float *x_scales,
                            const int32_t *x_bias8, size_t batch, float *y, int8_t *xp_scratch,
                            size_t xp_scratch_bytes, RowChunkHook hook, void *hook_ctx, GemmIsa isa,
                            size_t hook_tile, const int8_t *prepacked_xp) {
    gemm4_b64_impl(
        m, x, x_scales, x_bias8, batch, y, team.lanes(), team_min_weights, team.has_i8mm(), isa, xp_scratch,
        xp_scratch_bytes, hook, hook_ctx, hook_tile, "LaneTeam::gemm4_b64",
        [&team](size_t eff, void (*fn)(void *, size_t), void *job) { team.parallel_for_steal(eff, fn, job); },
        prepacked_xp);
}
} // namespace dictate::simd
