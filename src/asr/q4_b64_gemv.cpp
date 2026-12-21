#include "asr/gemv_internal.hpp"

#include <algorithm>
#include <arm_neon.h>
#include <cmath>
#include <cstring>
#include <dispatch/dispatch.h>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace dictate::simd {
using detail::Aligned128Buf;
using detail::align128_xp_scratch;
using detail::all_zero_scales;
using detail::alloc_aligned128;
using detail::gemm4_batch_blk;
using detail::gemm_chunk_rows;
using detail::i8mm_pair_hi;
using detail::i8mm_pair_lo;
using detail::kMaxLanes;
using detail::kParallelMinWeights;
using detail::kTeamMinWeights;
using detail::pack_x_panels_i8mm;
using detail::packed_i8mm_x_bytes;
using detail::probe_i8mm;
using detail::resolve_use_i8mm_q4;
using detail::static_chunk_rows;
using detail::stream_chunk_rows;
using detail::validate_k_q4;

namespace {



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

// FEAT_I8MM 4x(2*P - OddTail) zero-vsub Q4_b64 microkernel consuming pre-packed 2x8 activation panels:
// covers full 4x8 panels (P=4, OddTail=false) and 6..7 batch tails (P=3/4) in a single weight sweep (0-ULP).
template <size_t P, bool OddTail, bool HasBias>
__attribute__((noinline, target("i8mm"))) void dot_tile_4xP_q4_b64_i8mm_xp(
    const uint8_t *__restrict__ w, const float16_t *__restrict__ sw, const float *__restrict__ bias,
    const int8_t *__restrict__ xp_pack, const float *__restrict__ x_scales, const int32_t *__restrict__ x_bias8,
    size_t cols, size_t n_blocks, size_t y_stride, float *__restrict__ y) {
    static_assert(P >= 3u && P <= 4u);
    constexpr size_t kRem = 2u * P - (OddTail ? 1u : 0u);
    constexpr size_t kPanelCols = 2u * P;
    constexpr size_t kHalfStepBytes = 32u * kPanelCols;
    const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
    float32x4_t acc[kRem];
    for (size_t t = 0; t < kRem; ++t)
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
        int32x4_t c0[P], c1[P];
        for (size_t p = 0; p < P; ++p) {
            c0[p] = vdupq_n_s32(0);
            c1[p] = vdupq_n_s32(0);
        }
        const size_t o = c >> 1;
        for (size_t half = 0; half < 2u; ++half) {
            const uint8x16_t r0 = vld1q_u8(p0 + o + half * 16u);
            const uint8x16_t r1 = vld1q_u8(p1 + o + half * 16u);
            const uint8x16_t r2 = vld1q_u8(p2 + o + half * 16u);
            const uint8x16_t r3 = vld1q_u8(p3 + o + half * 16u);
            const int8_t *xp_lo = xp_pack + (c + half * 16u) * kPanelCols;
            {
                const int8x16_t lo0 = vreinterpretq_s8_u8(vandq_u8(r0, mask_lo));
                const int8x16_t lo1 = vreinterpretq_s8_u8(vandq_u8(r1, mask_lo));
                const int8x16_t lo2 = vreinterpretq_s8_u8(vandq_u8(r2, mask_lo));
                const int8x16_t lo3 = vreinterpretq_s8_u8(vandq_u8(r3, mask_lo));
                const int8x16_t w01_a = i8mm_pair_lo(lo0, lo1);
                const int8x16_t w01_b = i8mm_pair_hi(lo0, lo1);
                const int8x16_t w23_a = i8mm_pair_lo(lo2, lo3);
                const int8x16_t w23_b = i8mm_pair_hi(lo2, lo3);
                for (size_t p = 0; p < P; ++p) {
                    const int8x16_t xa = vld1q_s8(xp_lo + p * 32u);
                    const int8x16_t xb_v = vld1q_s8(xp_lo + p * 32u + 16u);
                    c0[p] = vmmlaq_s32(vmmlaq_s32(c0[p], w01_a, xa), w01_b, xb_v);
                    c1[p] = vmmlaq_s32(vmmlaq_s32(c1[p], w23_a, xa), w23_b, xb_v);
                }
            }
            const int8_t *xp_hi = xp_lo + kHalfStepBytes;
            {
                const int8x16_t hi0 = vreinterpretq_s8_u8(vshrq_n_u8(r0, 4));
                const int8x16_t hi1 = vreinterpretq_s8_u8(vshrq_n_u8(r1, 4));
                const int8x16_t hi2 = vreinterpretq_s8_u8(vshrq_n_u8(r2, 4));
                const int8x16_t hi3 = vreinterpretq_s8_u8(vshrq_n_u8(r3, 4));
                const int8x16_t w01_a = i8mm_pair_lo(hi0, hi1);
                const int8x16_t w01_b = i8mm_pair_hi(hi0, hi1);
                const int8x16_t w23_a = i8mm_pair_lo(hi2, hi3);
                const int8x16_t w23_b = i8mm_pair_hi(hi2, hi3);
                for (size_t p = 0; p < P; ++p) {
                    const int8x16_t xa = vld1q_s8(xp_hi + p * 32u);
                    const int8x16_t xb_v = vld1q_s8(xp_hi + p * 32u + 16u);
                    c0[p] = vmmlaq_s32(vmmlaq_s32(c0[p], w01_a, xa), w01_b, xb_v);
                    c1[p] = vmmlaq_s32(vmmlaq_s32(c1[p], w23_a, xa), w23_b, xb_v);
                }
            }
        }
        for (size_t p = 0; p < P; ++p) {
            const int32x4_t s_even = vuzp1q_s32(c0[p], c1[p]);
            const size_t t0 = 2u * p;
            const int32x4_t adj0 = vsubq_s32(s_even, vdupq_n_s32(x_bias8[t0 * n_blocks + b]));
            acc[t0] = vfmaq_f32(acc[t0], vcvtq_f32_s32(adj0), vmulq_n_f32(sw_f, x_scales[t0 * n_blocks + b]));
            const size_t t1 = t0 + 1u;
            if constexpr (!OddTail) {
                const int32x4_t s_odd = vuzp2q_s32(c0[p], c1[p]);
                const int32x4_t adj1 = vsubq_s32(s_odd, vdupq_n_s32(x_bias8[t1 * n_blocks + b]));
                acc[t1] = vfmaq_f32(acc[t1], vcvtq_f32_s32(adj1), vmulq_n_f32(sw_f, x_scales[t1 * n_blocks + b]));
            } else if (t1 < kRem) {
                const int32x4_t s_odd = vuzp2q_s32(c0[p], c1[p]);
                const int32x4_t adj1 = vsubq_s32(s_odd, vdupq_n_s32(x_bias8[t1 * n_blocks + b]));
                acc[t1] = vfmaq_f32(acc[t1], vcvtq_f32_s32(adj1), vmulq_n_f32(sw_f, x_scales[t1 * n_blocks + b]));
            }
        }
    }
    float32x4_t vbias = vdupq_n_f32(0.f);
    if constexpr (HasBias)
        vbias = vld1q_f32(bias);
    for (size_t t = 0; t < kRem; ++t)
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
                        dot_tile_4xP_q4_b64_i8mm_xp<4u, false, HasBias>(
                            m.w + r * stride, m.scale + r * n_blocks, HasBias ? bias + r : nullptr, xp_panel,
                            x_scales + b_tail * n_blocks, x_bias8 + b_tail * n_blocks, m.cols, n_blocks, m.rows,
                            y + b_tail * m.rows + r);
                    }
                }
                const size_t rem_blk = b1 - b_tail;
                if (rem_blk >= 6u) {
                    const int8_t *xp_panel = xp_packed + b_tail * m.cols;
                    if (rem_blk == 6u) {
                        for (size_t r = rb0; r < rb4_end; r += 4u) {
                            dot_tile_4xP_q4_b64_i8mm_xp<3u, false, HasBias>(
                                m.w + r * stride, m.scale + r * n_blocks, HasBias ? bias + r : nullptr, xp_panel,
                                x_scales + b_tail * n_blocks, x_bias8 + b_tail * n_blocks, m.cols, n_blocks, m.rows,
                                y + b_tail * m.rows + r);
                        }
                    } else {
                        for (size_t r = rb0; r < rb4_end; r += 4u) {
                            dot_tile_4xP_q4_b64_i8mm_xp<4u, true, HasBias>(
                                m.w + r * stride, m.scale + r * n_blocks, HasBias ? bias + r : nullptr, xp_panel,
                                x_scales + b_tail * n_blocks, x_bias8 + b_tail * n_blocks, m.cols, n_blocks, m.rows,
                                y + b_tail * m.rows + r);
                        }
                    }
                    b_tail = b1;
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

    // Pre-pack all 2x8 FEAT_I8MM activation panels (including any 2..7 tail panel) once per gemm4_b64 call on 128 B
    // cacheline-isolated caller scratch (shared strictly read-only across all worker lanes).
    const size_t xp_bytes = packed_i8mm_x_bytes(m.cols, batch);
    Aligned128Buf owned_xp;
    const int8_t *xp_packed = nullptr;
    if (use_i8mm && xp_bytes > 0) {
        if (prepacked_xp) {
            xp_packed = prepacked_xp;
        } else {
            int8_t *xp_dst = align128_xp_scratch(xp_scratch, xp_scratch_bytes, xp_bytes);
            if (!xp_dst) {
                owned_xp = alloc_aligned128(xp_bytes);
                xp_dst = owned_xp.get();
            }
            pack_x_panels_i8mm(x, m.cols, batch, xp_dst);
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

namespace detail {

void gemv4_b64_dispatch(Matrix4View m, const int8_t *x, const float *x_scales, const int32_t *x_bias8, float *y,
                        size_t max_lanes_cap, size_t min_parallel_weights, bool static_split, RowChunkHook hook,
                        void *hook_ctx, size_t hook_tile, const char *ctx, DispatchFn dispatch, void *dispatch_ctx) {
    gemv4_b64_impl(m, x, x_scales, x_bias8, y, max_lanes_cap, min_parallel_weights, static_split, hook, hook_ctx,
                   hook_tile, ctx, [dispatch, dispatch_ctx](size_t eff, void (*fn)(void *, size_t), void *job) {
                       dispatch(dispatch_ctx, eff, fn, job);
                   });
}

void gemm4_b64_dispatch(Matrix4View m, const int8_t *x, const float *x_scales, const int32_t *x_bias8, size_t batch,
                        float *y, size_t max_lanes_cap, size_t min_parallel_weights, bool hw_has_i8mm, GemmIsa isa,
                        int8_t *xp_scratch, size_t xp_scratch_bytes, RowChunkHook hook, void *hook_ctx,
                        size_t hook_tile, const char *ctx, DispatchFn dispatch, void *dispatch_ctx,
                        const int8_t *prepacked_xp) {
    gemm4_b64_impl(m, x, x_scales, x_bias8, batch, y, max_lanes_cap, min_parallel_weights, hw_has_i8mm, isa,
                   xp_scratch, xp_scratch_bytes, hook, hook_ctx, hook_tile, ctx,
                   [dispatch, dispatch_ctx](size_t eff, void (*fn)(void *, size_t), void *job) {
                       dispatch(dispatch_ctx, eff, fn, job);
                   }, prepacked_xp);
}

} // namespace detail

void gemv4_b64(Matrix4View m, const int8_t *x, const float *x_scales, const int32_t *x_bias8, float *y,
               size_t lanes) {
    gemv4_b64_impl(m, x, x_scales, x_bias8, y, std::clamp<size_t>(lanes, 1, kMaxLanes), kParallelMinWeights,
                   /*static_split=*/false, nullptr, nullptr, hook_row_tile, "gemv4_b64",
                   [](size_t eff, void (*fn)(void *, size_t), void *job) {
                       dispatch_apply_f(eff, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), job, fn);
                   });
}

void gemm4_b64_isa(Matrix4View m, const int8_t *x, const float *x_scales, const int32_t *x_bias8, size_t batch,
                   float *y, size_t lanes, GemmIsa isa) {
    const bool hw_i8mm = (isa == GemmIsa::sdot) ? false : ((batch >= 6u && m.rows >= 4u) && probe_i8mm());
    gemm4_b64_impl(m, x, x_scales, x_bias8, batch, y, std::clamp<size_t>(lanes, 1, kMaxLanes), kParallelMinWeights,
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

void team_gemv4_b64_hook(LaneTeam &team, Matrix4View m, const int8_t *x, const float *x_scales,
                         const int32_t *x_bias8, float *y, RowChunkHook hook, void *hook_ctx) {
    const bool static_gemv = team.static_gemv();
    auto dispatch_fn = [&team, static_gemv](size_t eff, void (*fn)(void *, size_t), void *job) {
        if (static_gemv)
            team.parallel_for(eff, fn, job);
        else
            team.parallel_for_steal(eff, fn, job);
    };
    gemv4_b64_impl(m, x, x_scales, x_bias8, y, team.lanes(), kTeamMinWeights, static_gemv, hook, hook_ctx,
                   hook_row_tile, "LaneTeam::gemv4_b64", dispatch_fn);
}

const int8_t *prepack_gemm4_x_panels(const LaneTeam &team, size_t cols, const int8_t *x, size_t batch,
                                     int8_t *xp_scratch, size_t xp_scratch_bytes, GemmIsa isa) noexcept {
    if (!x || cols == 0 || (cols % q4_block_size) != 0 || cols > max_k || batch < 6u)
        return nullptr;
    if (isa == GemmIsa::sdot)
        return nullptr;
    const bool can_i8mm = (isa == GemmIsa::i8mm) ? probe_i8mm() : team.has_i8mm();
    if (!can_i8mm)
        return nullptr;
    const size_t xp_bytes = packed_i8mm_x_bytes(cols, batch);
    int8_t *xp_dst = align128_xp_scratch(xp_scratch, xp_scratch_bytes, xp_bytes);
    if (!xp_dst)
        return nullptr;
    pack_x_panels_i8mm(x, cols, batch, xp_dst);
    return xp_dst;
}

void team_gemm4_b64_scratch(LaneTeam &team, Matrix4View m, const int8_t *x, const float *x_scales,
                            const int32_t *x_bias8, size_t batch, float *y, int8_t *xp_scratch,
                            size_t xp_scratch_bytes, RowChunkHook hook, void *hook_ctx, GemmIsa isa,
                            size_t hook_tile, const int8_t *prepacked_xp) {
    gemm4_b64_impl(
        m, x, x_scales, x_bias8, batch, y, team.lanes(), kTeamMinWeights, team.has_i8mm(), isa, xp_scratch,
        xp_scratch_bytes, hook, hook_ctx, hook_tile, "LaneTeam::gemm4_b64",
        [&team](size_t eff, void (*fn)(void *, size_t), void *job) { team.parallel_for_steal(eff, fn, job); },
        prepacked_xp);
}

} // namespace dictate::simd
