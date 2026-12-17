#include "asr/int8_gemv.hpp"

#include <algorithm>
#include <arm_neon.h>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <limits>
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
    alignas(128) std::atomic<size_t> next_row;

    Job(Matrix8View m_, const int8_t *x_, float xs_, float *y_, size_t chunk_)
        : m(m_), x(x_), x_scale(xs_), y(y_), chunk_rows(chunk_), next_row(0) {}
};

template <bool HasBias> void run_lane(void *ctx, size_t /*lane*/) {
    auto &p = *static_cast<Job *>(ctx);
    const Matrix8View m = p.m;
    for (;;) {
        const size_t r0 = p.next_row.fetch_add(p.chunk_rows, std::memory_order_relaxed);
        if (r0 >= m.rows)
            break;
        run_rows<HasBias>(m, p.x, p.x_scale, p.y, r0, std::min(m.rows, r0 + p.chunk_rows));
    }
}

// Choose a multiple-of-12 batch block (divisible by both 4x6 gemm8 and 4x4 gemm8_b64 tiles) so X_blk + 32 weight
// rows stay inside the 128 KiB P-core L1D: e.g. cols=1280 -> 48, cols=768 -> 96, cols=512 -> 120.
constexpr size_t gemm_batch_blk(size_t cols) noexcept {
    constexpr size_t l1d_budget = 100u << 10;
    const size_t w_32 = 32u * cols;
    const size_t x_budget = l1d_budget > w_32 ? (l1d_budget - w_32) : size_t(60u << 10);
    const size_t raw = cols > 0 ? (x_budget / cols) : size_t(48);
    const size_t aligned = (raw / 12u) * 12u;
    return std::clamp<size_t>(aligned, 48u, 120u);
}

static_assert(gemm_batch_blk(3072) == 48 && gemm_batch_blk(1024) >= 48);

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

struct JobB64 {
    Matrix8View m;
    const int8_t *x;
    const float *x_scales;
    float *y;
    size_t chunk_rows;
    alignas(128) std::atomic<size_t> next_row;

    JobB64(Matrix8View m_, const int8_t *x_, const float *xs_, float *y_, size_t chunk_)
        : m(m_), x(x_), x_scales(xs_), y(y_), chunk_rows(chunk_), next_row(0) {}
};

template <bool HasBias> void run_lane_b64(void *ctx, size_t /*lane*/) {
    auto &p = *static_cast<JobB64 *>(ctx);
    const Matrix8View m = p.m;
    for (;;) {
        const size_t r0 = p.next_row.fetch_add(p.chunk_rows, std::memory_order_relaxed);
        if (r0 >= m.rows)
            break;
        run_rows_b64<HasBias>(m, p.x, p.x_scales, p.y, r0, std::min(m.rows, r0 + p.chunk_rows));
    }
}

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

template <bool HasBias> void run_gemm_lane_b64(void *ctx, size_t /*lane*/) {
    auto &p = *static_cast<GemmJob *>(ctx);
    const Matrix8View m = p.m;
    for (;;) {
        const size_t r0 = p.next_row.fetch_add(p.chunk_rows, std::memory_order_relaxed);
        if (r0 >= m.rows)
            break;
        run_gemm_rows_b64<HasBias>(m, p.x, p.x_scale, p.batch, p.y, r0, std::min(m.rows, r0 + p.chunk_rows));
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
    return batch <= 12u ? stream_chunk_rows(rows, lanes) : size_t(32);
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

static_assert(stream_chunk_rows(16384, 6) == 456 && gemm_chunk_rows(16384, 48, 6) == 32 &&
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

template <typename ParallelFn>
void gemv8_impl(Matrix8View m, const int8_t *x, float x_scale, float *y, size_t max_lanes_cap,
                size_t min_parallel_weights, const char *ctx, ParallelFn &&run_parallel) {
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
    const size_t chunk = stream_chunk_rows(m.rows, allowed);
    const size_t eff = std::min(allowed, (m.rows + chunk - 1) / chunk);
    if (eff <= 1) {
        if (!m.bias)
            run_rows<false>(m, x, x_scale, y, 0, m.rows);
        else
            run_rows<true>(m, x, x_scale, y, 0, m.rows);
        return;
    }
    Job job(m, x, x_scale, y, chunk);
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
        gemv8_impl(m, x, x_scale[0], y, max_lanes_cap, min_parallel_work, ctx, std::forward<ParallelFn>(run_parallel));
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

template <typename ParallelFn>
void gemv8_b64_impl(Matrix8View m, const int8_t *x, const float *x_scales, float *y, size_t max_lanes_cap,
                    size_t min_parallel_weights, const char *ctx, ParallelFn &&run_parallel) {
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
        return;
    }
    if (!m.w || !m.scale || !x)
        throw std::invalid_argument(std::string(ctx) + ": null input pointer");
    const size_t allowed = (max_lanes_cap > 1 && m.rows >= 32 && m.rows * m.cols >= min_parallel_weights)
                               ? std::min(max_lanes_cap, (m.rows + 31u) / 32u)
                               : 1;
    const size_t chunk = stream_chunk_rows(m.rows, allowed);
    const size_t eff = std::min(allowed, (m.rows + chunk - 1) / chunk);
    if (eff <= 1) {
        if (!m.bias)
            run_rows_b64<false>(m, x, x_scales, y, 0, m.rows);
        else
            run_rows_b64<true>(m, x, x_scales, y, 0, m.rows);
        return;
    }
    JobB64 job(m, x, x_scales, y, chunk);
    run_parallel(eff, !m.bias ? &run_lane_b64<false> : &run_lane_b64<true>, &job);
}

template <typename ParallelFn>
void gemm8_b64_impl(Matrix8View m, const int8_t *x, const float *x_scales, size_t batch, float *y, size_t max_lanes_cap,
                    size_t min_parallel_work, const char *ctx, ParallelFn &&run_parallel) {
    validate_gemm_shape(m, batch, ctx);
    if (batch == 0 || m.rows == 0)
        return;
    if (!x_scales)
        throw std::invalid_argument(std::string(ctx) + ": null x_scales pointer");
    if (batch == 1) {
        gemv8_b64_impl(m, x, x_scales, y, max_lanes_cap, min_parallel_work, ctx, std::forward<ParallelFn>(run_parallel));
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
            run_gemm_rows_b64<false>(m, x, x_scales, batch, y, 0, m.rows);
        else
            run_gemm_rows_b64<true>(m, x, x_scales, batch, y, 0, m.rows);
        return;
    }
    GemmJob job(m, x, x_scales, batch, y, chunk);
    run_parallel(eff, !m.bias ? &run_gemm_lane_b64<false> : &run_gemm_lane_b64<true>, &job);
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

bool quantize_vec_b64(const float *x, int8_t *q, float *scales, size_t n) {
    validate_k(n, "quantize_vec_b64");
    if (!x || !q || !scales)
        throw std::invalid_argument("quantize_vec_b64: null pointer");
    bool any_nonzero = false;
    size_t off = 0, b = 0;
    for (; off + act_block_size <= n; off += act_block_size, ++b) {
        const float s = quantize_vec(x + off, q + off, act_block_size);
        scales[b] = s;
        any_nonzero = any_nonzero || (s != 0.f);
    }
    if (off < n) {
        const float s = quantize_vec(x + off, q + off, n - off);
        scales[b] = s;
        any_nonzero = any_nonzero || (s != 0.f);
    }
    return any_nonzero;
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
    gemv8_impl(m, x, x_scale, y, std::clamp<size_t>(lanes, 1, max_lanes), parallel_min_weights, "gemv8",
               [](size_t eff, void (*fn)(void *, size_t), void *job) {
                   dispatch_apply_f(eff, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), job, fn);
               });
}

void gemm8(Matrix8View m, const int8_t *x, const float *x_scale, size_t batch, float *y, size_t lanes) {
    gemm8_impl(m, x, x_scale, batch, y, std::clamp<size_t>(lanes, 1, max_lanes), parallel_min_weights, "gemm8",
               [](size_t eff, void (*fn)(void *, size_t), void *job) {
                   dispatch_apply_f(eff, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), job, fn);
               });
}

void gemv8_b64(Matrix8View m, const int8_t *x, const float *x_scales, float *y, size_t lanes) {
    gemv8_b64_impl(m, x, x_scales, y, std::clamp<size_t>(lanes, 1, max_lanes), parallel_min_weights, "gemv8_b64",
                   [](size_t eff, void (*fn)(void *, size_t), void *job) {
                       dispatch_apply_f(eff, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), job, fn);
                   });
}

void gemm8_b64(Matrix8View m, const int8_t *x, const float *x_scales, size_t batch, float *y, size_t lanes) {
    gemm8_b64_impl(m, x, x_scales, batch, y, std::clamp<size_t>(lanes, 1, max_lanes), parallel_min_weights, "gemm8_b64",
                   [](size_t eff, void (*fn)(void *, size_t), void *job) {
                       dispatch_apply_f(eff, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), job, fn);
                   });
}

size_t perf_lanes() {
    uint32_t p_cores = 0;
    size_t sz = sizeof p_cores;
    if (sysctlbyname("hw.perflevel0.physicalcpu", &p_cores, &sz, nullptr, 0) != 0 || p_cores == 0)
        p_cores = 1;
    uint32_t total = p_cores;
    // On 2P+4E Apple Silicon (iPhone A15-A18), P-cores alone under-utilize memory bandwidth; dynamic row stealing
    // lets P+E cores cooperate cleanly without straggler stalls while keeping M-series (4P+) strictly on P-cores.
    if (p_cores < 4) {
        uint32_t e_cores = 0;
        sz = sizeof e_cores;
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

LaneTeam::LaneTeam(size_t lanes)
    : n_lanes_(std::clamp<size_t>(lanes, 1, max_team_lanes)),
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
    gemv8_impl(m, x, x_scale, y, n_lanes_, team_min_weights, "LaneTeam::gemv8",
               [this](size_t eff, void (*fn)(void *, size_t), void *job) { parallel_for_steal(eff, fn, job); });
}

void LaneTeam::gemm8(Matrix8View m, const int8_t *x, const float *x_scale, size_t batch, float *y) {
    gemm8_impl(m, x, x_scale, batch, y, n_lanes_, team_min_weights, "LaneTeam::gemm8",
               [this](size_t eff, void (*fn)(void *, size_t), void *job) { parallel_for_steal(eff, fn, job); });
}

void LaneTeam::gemv8_b64(Matrix8View m, const int8_t *x, const float *x_scales, float *y) {
    gemv8_b64_impl(m, x, x_scales, y, n_lanes_, team_min_weights, "LaneTeam::gemv8_b64",
                   [this](size_t eff, void (*fn)(void *, size_t), void *job) { parallel_for_steal(eff, fn, job); });
}

void LaneTeam::gemm8_b64(Matrix8View m, const int8_t *x, const float *x_scales, size_t batch, float *y) {
    gemm8_b64_impl(m, x, x_scales, batch, y, n_lanes_, team_min_weights, "LaneTeam::gemm8_b64",
                   [this](size_t eff, void (*fn)(void *, size_t), void *job) { parallel_for_steal(eff, fn, job); });
}
} // namespace dictate::simd
