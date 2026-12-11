#include "asr/int8_gemv.hpp"

#include <algorithm>
#include <arm_neon.h>
#include <chrono>
#include <cstring>
#include <dispatch/dispatch.h>
#include <pthread/qos.h>
#include <sys/sysctl.h>

namespace dictate::simd {
namespace {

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
    const float prod = float(sum) * (scale[0] * x_scale);
    if constexpr (HasBias)
        y[0] = bias[0] + prod;
    else
        y[0] = prod;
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
    float32x4_t out = vmulq_f32(vcvtq_f32_s32(sum4), vmulq_f32(vld1q_f32(scale), vdupq_n_f32(x_scale)));
    if constexpr (HasBias)
        out = vaddq_f32(vld1q_f32(bias), out);
    vst1q_f32(y, out);
}

// 4-row x T-batch NEON SDOT microkernel for cache-blocked gemm8 (T in {2, 4, 6}).
// T = 4: 16 accs + 4 w + 4 x = 24/32 regs; T = 6: 24 accs + 4 w + 1 x = 29/32 regs (0 spills).
template <size_t T, bool HasBias>
void dot_tile_4xT(const int8_t *__restrict__ w, const float *__restrict__ scale, const float *__restrict__ bias,
                  const int8_t *__restrict__ x, const float *__restrict__ x_scale, size_t cols, size_t y_stride,
                  float *__restrict__ y) {
    int32x4_t acc0[T], acc1[T], acc2[T], acc3[T];
    for (size_t t = 0; t < T; ++t) {
        acc0[t] = vdupq_n_s32(0);
        acc1[t] = vdupq_n_s32(0);
        acc2[t] = vdupq_n_s32(0);
        acc3[t] = vdupq_n_s32(0);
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
            const int8x16_t vx = vld1q_s8(x + t * cols + c);
            acc0[t] = vdotq_s32(acc0[t], vw0, vx);
            acc1[t] = vdotq_s32(acc1[t], vw1, vx);
            acc2[t] = vdotq_s32(acc2[t], vw2, vx);
            acc3[t] = vdotq_s32(acc3[t], vw3, vx);
        }
    }

    const float32x4_t vscale = vld1q_f32(scale);
    float32x4_t vbias = vdupq_n_f32(0.f);
    if constexpr (HasBias)
        vbias = vld1q_f32(bias);

    for (size_t t = 0; t < T; ++t) {
        const float xs = x_scale[t];
        if (xs == 0.f) {
            vst1q_f32(y + t * y_stride, vbias);
            continue;
        }
        const int32x4_t sum4 = vpaddq_s32(vpaddq_s32(acc0[t], acc1[t]), vpaddq_s32(acc2[t], acc3[t]));
        float32x4_t out = vmulq_f32(vcvtq_f32_s32(sum4), vmulq_f32(vscale, vdupq_n_f32(xs)));
        if constexpr (HasBias)
            out = vaddq_f32(vbias, out);
        vst1q_f32(y + t * y_stride, out);
    }
}

template <size_t T, bool HasBias>
void dot_tile_1xT(const int8_t *__restrict__ w, const float *__restrict__ scale, const float *__restrict__ bias,
                  const int8_t *__restrict__ x, const float *__restrict__ x_scale, size_t cols, size_t y_stride,
                  float *__restrict__ y) {
    int32x4_t acc[T];
    for (size_t t = 0; t < T; ++t)
        acc[t] = vdupq_n_s32(0);
    for (size_t c = 0; c < cols; c += 16) {
        const int8x16_t vw = vld1q_s8(w + c);
        for (size_t t = 0; t < T; ++t)
            acc[t] = vdotq_s32(acc[t], vw, vld1q_s8(x + t * cols + c));
    }
    const float sc = scale[0];
    const float b0 = HasBias ? bias[0] : 0.f;
    for (size_t t = 0; t < T; ++t) {
        const float xs = x_scale[t];
        if (xs == 0.f) {
            y[t * y_stride] = b0;
            continue;
        }
        const float prod = float(vaddvq_s32(acc[t])) * (sc * xs);
        y[t * y_stride] = HasBias ? (b0 + prod) : prod;
    }
}

struct Job {
    const Matrix8 *m;
    const int8_t *x;
    float x_scale;
    float *y;
    size_t share;
};

template <bool HasBias> void run_lane(void *ctx, size_t lane) {
    const auto &p = *static_cast<const Job *>(ctx);
    const auto &m = *p.m;
    size_t r = lane * p.share;
    if (r >= m.rows)
        return;
    const size_t end = std::min(m.rows, r + p.share);
    const float *bias = HasBias ? m.bias.data() : nullptr;
    if (m.cols >= 1024) {
        for (; r < end; ++r)
            dot_row_r1<HasBias>(m.w.data() + r * m.cols, m.scale.data() + r, HasBias ? bias + r : nullptr, p.x,
                                p.x_scale, m.cols, p.y + r);
        return;
    }
    for (; r + 4 <= end; r += 4)
        dot_rows8_r4<HasBias>(m.w.data() + r * m.cols, m.scale.data() + r, HasBias ? bias + r : nullptr, p.x, p.x_scale,
                              m.cols, p.y + r);
    for (; r < end; ++r)
        dot_row_r1<HasBias>(m.w.data() + r * m.cols, m.scale.data() + r, HasBias ? bias + r : nullptr, p.x, p.x_scale,
                            m.cols, p.y + r);
}

struct GemmJob {
    const Matrix8 *m;
    const int8_t *x;
    const float *x_scale;
    size_t batch;
    float *y;
    size_t share;
};

template <bool HasBias> void run_gemm_lane(void *ctx, size_t lane) {
    const auto &p = *static_cast<const GemmJob *>(ctx);
    const auto &m = *p.m;
    const size_t r_start = lane * p.share;
    if (r_start >= m.rows)
        return;
    const size_t r_end = std::min(m.rows, r_start + p.share);
    const float *bias = HasBias ? m.bias.data() : nullptr;

    // Block batch in chunks of 48 vectors so x_blk (~60 KB for cols=1280) + 4 weight rows (~5 KB) stay 100% L1D-hot.
    constexpr size_t batch_blk = 48;
    for (size_t b0 = 0; b0 < p.batch; b0 += batch_blk) {
        const size_t b1 = std::min(p.batch, b0 + batch_blk);
        size_t r = r_start;
        for (; r + 4 <= r_end; r += 4) {
            const int8_t *wr = m.w.data() + r * m.cols;
            const float *sr = m.scale.data() + r;
            const float *br = HasBias ? bias + r : nullptr;
            size_t b = b0;
            for (; b + 6 <= b1; b += 6)
                dot_tile_4xT<6, HasBias>(wr, sr, br, p.x + b * m.cols, p.x_scale + b, m.cols, m.rows,
                                         p.y + b * m.rows + r);
            for (; b + 4 <= b1; b += 4)
                dot_tile_4xT<4, HasBias>(wr, sr, br, p.x + b * m.cols, p.x_scale + b, m.cols, m.rows,
                                         p.y + b * m.rows + r);
            for (; b + 2 <= b1; b += 2)
                dot_tile_4xT<2, HasBias>(wr, sr, br, p.x + b * m.cols, p.x_scale + b, m.cols, m.rows,
                                         p.y + b * m.rows + r);
            for (; b < b1; ++b) {
                const float xs = p.x_scale[b];
                if (xs == 0.f) {
                    if constexpr (HasBias)
                        std::copy_n(br, 4, p.y + b * m.rows + r);
                    else
                        std::fill_n(p.y + b * m.rows + r, 4, 0.f);
                } else {
                    dot_rows8_r4<HasBias>(wr, sr, br, p.x + b * m.cols, xs, m.cols, p.y + b * m.rows + r);
                }
            }
        }
        for (; r < r_end; ++r) {
            const int8_t *wr = m.w.data() + r * m.cols;
            const float *sr = m.scale.data() + r;
            const float *br = HasBias ? bias + r : nullptr;
            size_t b = b0;
            for (; b + 4 <= b1; b += 4)
                dot_tile_1xT<4, HasBias>(wr, sr, br, p.x + b * m.cols, p.x_scale + b, m.cols, m.rows,
                                         p.y + b * m.rows + r);
            for (; b < b1; ++b) {
                const float xs = p.x_scale[b];
                if (xs == 0.f) {
                    p.y[b * m.rows + r] = HasBias ? br[0] : 0.f;
                } else {
                    dot_row_r1<HasBias>(wr, sr, br, p.x + b * m.cols, xs, m.cols, p.y + b * m.rows + r);
                }
            }
        }
    }
}

inline size_t align_up_32(size_t n) { return (n + 31) & ~size_t(31); }

// 3-stage lock-free barrier backoff: hardware yield (~10-15 us quiet fast path) -> 64 scheduler yields -> 50 us sleep
// so USER_INTERACTIVE waiters never spin-convoy and starve preempted peers under heavy host/iOS oversubscription.
inline void backoff_wait(unsigned &spins) {
    if (spins < 2048u) {
        ++spins;
        asm volatile("yield");
    } else if (spins < 2112u) {
        ++spins;
        std::this_thread::yield();
    } else {
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
}

} // namespace

float quantize_vec(const float *x, int8_t *q, size_t n) {
    float32x4_t m0 = vdupq_n_f32(0.f), m1 = vdupq_n_f32(0.f);
    float32x4_t m2 = vdupq_n_f32(0.f), m3 = vdupq_n_f32(0.f);
    for (size_t i = 0; i < n; i += 16) {
        m0 = vmaxq_f32(m0, vabsq_f32(vld1q_f32(x + i)));
        m1 = vmaxq_f32(m1, vabsq_f32(vld1q_f32(x + i + 4)));
        m2 = vmaxq_f32(m2, vabsq_f32(vld1q_f32(x + i + 8)));
        m3 = vmaxq_f32(m3, vabsq_f32(vld1q_f32(x + i + 12)));
    }
    const float peak = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
    // Below this 127 / peak nears overflow: the codes would saturate (the negative peak to -128) and lose their
    // ratios. Such a vector contributes nothing at float32 resolution, so it quantizes as zero. NaN is not below.
    constexpr float min_peak = 0x1p-100f;
    if (peak < min_peak) {
        std::memset(q, 0, n);
        return 0.f;
    }
    const float inv = 127.f / peak;
    const float32x4_t vinv = vdupq_n_f32(inv);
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

Matrix8 quantize_matrix(const float *w, const float *bias, size_t rows, size_t cols) {
    Matrix8 m{};
    m.rows = rows;
    m.cols = cols;
    m.w.resize(rows * cols);
    m.scale.resize(rows);
    if (bias)
        m.bias.assign(bias, bias + rows);
    for (size_t r = 0; r < rows; ++r)
        m.scale[r] = quantize_vec(w + r * cols, m.w.data() + r * cols, cols);
    return m;
}

void dequantize_row(const Matrix8 &m, size_t row, float *out) {
    const int8_t *src = m.w.data() + row * m.cols;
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
constexpr size_t max_lanes = LaneTeam::max_team_lanes;

void gemv8(const Matrix8 &m, const int8_t *x, float x_scale, float *y, size_t lanes) {
    if (m.rows == 0)
        return;
    if (x_scale == 0.f) {
        if (!m.bias.empty())
            std::copy_n(m.bias.data(), m.rows, y);
        else
            std::fill_n(y, m.rows, 0.f);
        return;
    }
    const size_t weights = m.rows * m.cols;
    lanes = (weights >= parallel_min_weights && m.rows >= 32) ? std::clamp<size_t>(lanes, 1, max_lanes) : 1;
    // Round share up to 32 rows (128 B = Apple Silicon cache line) so lanes never false-share `y`.
    const size_t share = lanes == 1 ? m.rows : align_up_32((m.rows + lanes - 1) / lanes);
    const size_t eff_lanes = (m.rows + share - 1) / share;
    Job job{&m, x, x_scale, y, share};
    const auto fn = m.bias.empty() ? &run_lane<false> : &run_lane<true>;
    if (eff_lanes <= 1)
        return fn(&job, 0);
    dispatch_apply_f(eff_lanes, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), &job, fn);
}

void gemm8(const Matrix8 &m, const int8_t *x, const float *x_scale, size_t batch, float *y, size_t lanes) {
    if (batch == 0 || m.rows == 0)
        return;
    if (batch == 1) {
        gemv8(m, x, x_scale[0], y, lanes);
        return;
    }
    const size_t work = batch * m.rows * m.cols;
    lanes = (work >= parallel_min_weights && m.rows >= 32) ? std::clamp<size_t>(lanes, 1, max_lanes) : 1;
    const size_t share = lanes == 1 ? m.rows : align_up_32((m.rows + lanes - 1) / lanes);
    const size_t eff_lanes = (m.rows + share - 1) / share;
    GemmJob job{&m, x, x_scale, batch, y, share};
    const auto fn = m.bias.empty() ? &run_gemm_lane<false> : &run_gemm_lane<true>;
    if (eff_lanes <= 1)
        return fn(&job, 0);
    dispatch_apply_f(eff_lanes, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), &job, fn);
}

size_t perf_lanes() {
    uint32_t cores = 1;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.physicalcpu", &cores, &sz, nullptr, 0) != 0)
        cores = 1;
    return std::clamp<size_t>(cores, 1, max_lanes);
}

static_assert(std::atomic<uint64_t>::is_always_lock_free, "LaneTeam requires lock-free atomic uint64_t");
static_assert(std::atomic<size_t>::is_always_lock_free, "LaneTeam requires lock-free atomic size_t");
static_assert(std::atomic<bool>::is_always_lock_free, "LaneTeam requires lock-free atomic bool");

LaneTeam::LaneTeam(size_t lanes) : n_lanes_(std::clamp<size_t>(lanes, 1, max_team_lanes)) {
    size_t started = 0;
    try {
        for (size_t id = 1; id < n_lanes_; ++id) {
            workers_[id - 1] = std::thread(&LaneTeam::worker_loop, this, id);
            ++started;
        }
    } catch (...) {
        stop_.store(true, std::memory_order_release);
        gen_.fetch_add(1, std::memory_order_release);
        for (size_t i = 0; i < started; ++i) {
            if (workers_[i].joinable())
                workers_[i].join();
        }
        throw;
    }
}

LaneTeam::~LaneTeam() {
    if (n_lanes_ <= 1)
        return;
    stop_.store(true, std::memory_order_release);
    gen_.fetch_add(1, std::memory_order_release);
    for (size_t i = 0; i + 1 < n_lanes_; ++i) {
        if (workers_[i].joinable())
            workers_[i].join();
    }
}

void LaneTeam::worker_loop(size_t lane_id) {
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    uint64_t seen = 0;
    for (;;) {
        uint64_t cur = gen_.load(std::memory_order_acquire);
        unsigned spins = 0;
        while (cur == seen) {
            if (stop_.load(std::memory_order_acquire))
                return;
            backoff_wait(spins);
            cur = gen_.load(std::memory_order_acquire);
        }
        seen = cur;
        if (stop_.load(std::memory_order_acquire))
            return;
        if (lane_id < task_.active_lanes)
            task_.fn(task_.ctx, lane_id);
        done_.fetch_add(1, std::memory_order_release);
    }
}

void LaneTeam::parallel_for(size_t active_lanes, void (*fn)(void *, size_t), void *ctx) {
    if (active_lanes == 0)
        return;
    if (n_lanes_ <= 1 || active_lanes == 1) {
        for (size_t i = 0; i < active_lanes; ++i)
            fn(ctx, i);
        return;
    }
    const size_t clamped = std::min(active_lanes, n_lanes_);
    task_ = Task{fn, ctx, clamped};
    done_.store(0, std::memory_order_relaxed);
    gen_.fetch_add(1, std::memory_order_release);
    fn(ctx, 0);
    const size_t wait_for = n_lanes_ - 1;
    unsigned spins = 0;
    while (done_.load(std::memory_order_acquire) < wait_for)
        backoff_wait(spins);
}

void LaneTeam::gemv8(const Matrix8 &m, const int8_t *x, float x_scale, float *y) {
    if (m.rows == 0)
        return;
    if (x_scale == 0.f) {
        if (!m.bias.empty())
            std::copy_n(m.bias.data(), m.rows, y);
        else
            std::fill_n(y, m.rows, 0.f);
        return;
    }
    const auto fn = m.bias.empty() ? &run_lane<false> : &run_lane<true>;
    if (n_lanes_ <= 1 || m.rows < 32 || m.rows * m.cols < 16384) {
        Job job{&m, x, x_scale, y, m.rows};
        fn(&job, 0);
        return;
    }
    const size_t share = align_up_32((m.rows + n_lanes_ - 1) / n_lanes_);
    const size_t eff = (m.rows + share - 1) / share;
    Job job{&m, x, x_scale, y, share};
    parallel_for(eff, fn, &job);
}

void LaneTeam::gemm8(const Matrix8 &m, const int8_t *x, const float *x_scale, size_t batch, float *y) {
    if (batch == 0 || m.rows == 0)
        return;
    if (batch == 1) {
        gemv8(m, x, x_scale[0], y);
        return;
    }
    const auto fn = m.bias.empty() ? &run_gemm_lane<false> : &run_gemm_lane<true>;
    if (n_lanes_ <= 1 || m.rows < 32 || batch * m.rows * m.cols < 16384) {
        GemmJob job{&m, x, x_scale, batch, y, m.rows};
        fn(&job, 0);
        return;
    }
    const size_t share = align_up_32((m.rows + n_lanes_ - 1) / n_lanes_);
    const size_t eff = (m.rows + share - 1) / share;
    GemmJob job{&m, x, x_scale, batch, y, share};
    parallel_for(eff, fn, &job);
}
} // namespace dictate::simd
