#include "asr/gemv_internal.hpp"

#include <algorithm>
#include <arm_neon.h>
#include <array>
#include <cmath>
#include <cstring>
#include <dispatch/dispatch.h>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace dictate::simd {
using detail::Aligned128Buf;
using detail::align128_xp_scratch;
using detail::all_zero_scales;
using detail::alloc_aligned128;
using detail::gemm_chunk_rows;
using detail::kMaxLanes;
using detail::kParallelMinWeights;
using detail::kTeamMinWeights;
using detail::static_chunk_rows;
using detail::stream_chunk_rows;
using detail::validate_k_q4;

namespace {

alignas(16) constexpr std::array<int8_t, 16> kLutS0 = {
    1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1,
};
alignas(16) constexpr std::array<int8_t, 16> kLutS1 = {
    1, 1, -1, -1, 1, 1, -1, -1, 1, 1, -1, -1, 1, 1, -1, -1,
};
alignas(16) constexpr std::array<int8_t, 16> kLutS2 = {
    1, 1, 1, 1, -1, -1, -1, -1, 1, 1, 1, 1, -1, -1, -1, -1,
};
alignas(16) constexpr std::array<int8_t, 16> kLutS3 = {
    1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1, -1,
};

inline constexpr size_t kW1BatchBlk = 16u;

float16_t checked_f16_scalar(float v, const char *ctx) {
    const float16_t h = static_cast<float16_t>(v);
    if (!std::isfinite(static_cast<float>(h)))
        throw std::invalid_argument(std::string(ctx) + ": non-finite FP16 scale/offset");
    return h;
}

void validate_matrix1_shape(const Matrix1View &m, const char *ctx) {
    validate_k_q4(m.cols, ctx);
    if (m.rows > 0 && m.cols > std::numeric_limits<size_t>::max() / m.rows)
        throw std::invalid_argument(std::string(ctx) + ": rows * cols overflow");
}

void validate_gemm1_shape(const Matrix1View &m, size_t batch, const char *ctx) {
    validate_matrix1_shape(m, ctx);
    if (batch > 0 && m.rows > 0 &&
        (batch > std::numeric_limits<size_t>::max() / m.rows ||
         m.cols > std::numeric_limits<size_t>::max() / (batch * m.rows))) {
        throw std::invalid_argument(std::string(ctx) + ": batch * rows * cols overflow");
    }
}

inline int32_t sum_block64_i8(const int8_t *p) noexcept {
    return int32_t(vaddlvq_s8(vld1q_s8(p))) + int32_t(vaddlvq_s8(vld1q_s8(p + 16))) +
           int32_t(vaddlvq_s8(vld1q_s8(p + 32))) + int32_t(vaddlvq_s8(vld1q_s8(p + 48)));
}

void build_w1_token_luts(const int8_t *__restrict__ x, const float *__restrict__ x_scales,
                         const int32_t *__restrict__ x_bias8, const float16_t *__restrict__ col_gain, size_t batch,
                         size_t cols, int8_t *__restrict__ lut_out, float *__restrict__ lut_scale_out,
                         float *__restrict__ x_sum_out) noexcept {
    const size_t n_blocks = cols / w1_block_size;
    const int8x16_t vs0 = vld1q_s8(kLutS0.data());
    const int8x16_t vs1 = vld1q_s8(kLutS1.data());
    const int8x16_t vs2 = vld1q_s8(kLutS2.data());
    const int8x16_t vs3 = vld1q_s8(kLutS3.data());
    const int32x4_t vlo = vdupq_n_s32(-31);
    const int32x4_t vhi = vdupq_n_s32(31);

    for (size_t t = 0; t < batch; ++t) {
        const int8_t *xt = x + t * cols;
        const float *xst = x_scales + t * n_blocks;
        const int32_t *xbt = x_bias8 ? (x_bias8 + t * n_blocks) : nullptr;
        for (size_t b = 0; b < n_blocks; ++b) {
            const size_t tb = t * n_blocks + b;
            int8_t *lut_b = lut_out + tb * w1_tile_bytes;
            const float xs = xst[b];
            if (xs == 0.f) {
                lut_scale_out[tb] = 0.f;
                x_sum_out[tb] = 0.f;
                std::memset(lut_b, 0, w1_tile_bytes);
                continue;
            }
            const int8_t *xp = xt + b * w1_block_size;
            const int32_t sum_q = xbt ? (xbt[b] / 8) : sum_block64_i8(xp);
            x_sum_out[tb] = float(sum_q) * xs;

            const float16_t *gp = col_gain + b * w1_block_size;
            alignas(16) std::array<float, 64> xg{};
            float32x4_t vmax0 = vdupq_n_f32(0.f), vmax1 = vdupq_n_f32(0.f);
            for (size_t j = 0; j < 64u; j += 8u) {
                const int16x8_t x16 = vmovl_s8(vld1_s8(xp + j));
                const float16x8_t g16 = vld1q_f16(gp + j);
                const float32x4_t p_lo =
                    vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(x16))), vcvt_f32_f16(vget_low_f16(g16)));
                const float32x4_t p_hi =
                    vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(x16)), vcvt_f32_f16(vget_high_f16(g16)));
                vst1q_f32(xg.data() + j, p_lo);
                vst1q_f32(xg.data() + j + 4u, p_hi);
                vmax0 = vmaxq_f32(vmax0, vabsq_f32(p_lo));
                vmax1 = vmaxq_f32(vmax1, vabsq_f32(p_hi));
            }
            const float peak = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
            if (peak < 0x1p-100f) {
                lut_scale_out[tb] = 0.f;
                std::memset(lut_b, 0, w1_tile_bytes);
                continue;
            }
            lut_scale_out[tb] = xs * (peak * (1.0f / 31.0f));
            const float32x4_t vinv = vdupq_n_f32(31.0f / peak);
            alignas(16) std::array<int8_t, 64> q5{};
            for (size_t j = 0; j < 64u; j += 16u) {
                const int32x4_t i0 =
                    vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xg.data() + j), vinv)), vlo), vhi);
                const int32x4_t i1 =
                    vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xg.data() + j + 4u), vinv)), vlo), vhi);
                const int32x4_t i2 =
                    vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xg.data() + j + 8u), vinv)), vlo), vhi);
                const int32x4_t i3 =
                    vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xg.data() + j + 12u), vinv)), vlo), vhi);
                const int16x8_t s01 = vcombine_s16(vmovn_s32(i0), vmovn_s32(i1));
                const int16x8_t s23 = vcombine_s16(vmovn_s32(i2), vmovn_s32(i3));
                vst1q_s8(q5.data() + j, vcombine_s8(vmovn_s16(s01), vmovn_s16(s23)));
            }
            for (size_t k4 = 0; k4 < 16u; ++k4) {
                const int8_t c0 = q5[4u * k4], c1 = q5[4u * k4 + 1u], c2 = q5[4u * k4 + 2u], c3 = q5[4u * k4 + 3u];
                const int8x16_t t01 = vaddq_s8(vmulq_s8(vdupq_n_s8(c0), vs0), vmulq_s8(vdupq_n_s8(c1), vs1));
                const int8x16_t t23 = vaddq_s8(vmulq_s8(vdupq_n_s8(c2), vs2), vmulq_s8(vdupq_n_s8(c3), vs3));
                vst1q_s8(lut_b + k4 * 16u, vaddq_s8(t01, t23));
            }
        }
    }
}

inline void transpose_4x8_f16(const float16_t *r0, const float16_t *r1, const float16_t *r2, const float16_t *r3,
                              size_t b, float16_t *dst_blk_major, size_t row_off) noexcept {
    const float16x8_t h0 = vld1q_f16(r0 + b);
    const float16x8_t h1 = vld1q_f16(r1 + b);
    const float16x8_t h2 = vld1q_f16(r2 + b);
    const float16x8_t h3 = vld1q_f16(r3 + b);
    const float16x8_t t01_lo = vzip1q_f16(h0, h1);
    const float16x8_t t01_hi = vzip2q_f16(h0, h1);
    const float16x8_t t23_lo = vzip1q_f16(h2, h3);
    const float16x8_t t23_hi = vzip2q_f16(h2, h3);
    const float16x8_t q0 =
        vreinterpretq_f16_u32(vzip1q_u32(vreinterpretq_u32_f16(t01_lo), vreinterpretq_u32_f16(t23_lo)));
    const float16x8_t q1 =
        vreinterpretq_f16_u32(vzip2q_u32(vreinterpretq_u32_f16(t01_lo), vreinterpretq_u32_f16(t23_lo)));
    const float16x8_t q2 =
        vreinterpretq_f16_u32(vzip1q_u32(vreinterpretq_u32_f16(t01_hi), vreinterpretq_u32_f16(t23_hi)));
    const float16x8_t q3 =
        vreinterpretq_f16_u32(vzip2q_u32(vreinterpretq_u32_f16(t01_hi), vreinterpretq_u32_f16(t23_hi)));
    vst1_f16(dst_blk_major + 0u * 32u + row_off, vget_low_f16(q0));
    vst1_f16(dst_blk_major + 1u * 32u + row_off, vget_high_f16(q0));
    vst1_f16(dst_blk_major + 2u * 32u + row_off, vget_low_f16(q1));
    vst1_f16(dst_blk_major + 3u * 32u + row_off, vget_high_f16(q1));
    vst1_f16(dst_blk_major + 4u * 32u + row_off, vget_low_f16(q2));
    vst1_f16(dst_blk_major + 5u * 32u + row_off, vget_high_f16(q2));
    vst1_f16(dst_blk_major + 6u * 32u + row_off, vget_low_f16(q3));
    vst1_f16(dst_blk_major + 7u * 32u + row_off, vget_high_f16(q3));
}

inline void transpose_tile_32_f16(const float16_t *__restrict__ src_row_major, size_t n_blocks, size_t valid_rows,
                                   float16_t *__restrict__ dst_blk_major) noexcept {
    const size_t nb8 = (valid_rows == w1_row_tile) ? (n_blocks & ~size_t(7u)) : 0u;
    for (size_t b = 0; b < nb8; b += 8u) {
        float16_t *dst = dst_blk_major + b * w1_row_tile;
        for (size_t g = 0; g < 8u; ++g) {
            const size_t dr = g * 4u;
            const float16_t *sr = src_row_major + dr * n_blocks;
            transpose_4x8_f16(sr, sr + n_blocks, sr + 2u * n_blocks, sr + 3u * n_blocks, b, dst, dr);
        }
    }
    for (size_t b = nb8; b < n_blocks; ++b) {
        float16_t *dst = dst_blk_major + b * w1_row_tile;
        for (size_t dr = 0; dr < valid_rows; ++dr)
            dst[dr] = src_row_major[dr * n_blocks + b];
        for (size_t dr = valid_rows; dr < w1_row_tile; ++dr)
            dst[dr] = static_cast<float16_t>(0.f);
    }
}

// Register-clean 32xT (T in {1, 2}) W1A5_b64 vqtbl1q_s8 microkernel.
// Accumulates each block b in sequential IEEE-754 single-rounding FMA order so gemv1_b64 (T=1) and gemm1_b64 (T=1,2)
// agree bit-for-bit (0-ULP) across all batch sizes, partial row tails, and worker lane counts.
template <size_t T, bool HasBias>
__attribute__((noinline)) void dot_tile_32xT_w1_b64(const uint8_t *__restrict__ w_tile,
                                                    const float16_t *__restrict__ s1_tile,
                                                    const float16_t *__restrict__ b1_tile,
                                                    const float *__restrict__ bias_tile,
                                                    const int8_t *__restrict__ tok_luts,
                                                    const float *__restrict__ tok_lut_scale,
                                                    const float *__restrict__ tok_x_sum, size_t n_blocks,
                                                    size_t valid_rows, size_t y_stride, float *__restrict__ y_tile,
                                                    const float16_t *__restrict__ s_pre = nullptr,
                                                    const float16_t *__restrict__ b_pre = nullptr) {
    static_assert(T == 1u || T == 2u);
    const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
    float32x4_t acc[T][8];
    for (size_t t = 0; t < T; ++t) {
        for (size_t g = 0; g < 8u; ++g)
            acc[t][g] = vdupq_n_f32(0.f);
    }

    const size_t nb8 = (!s_pre && valid_rows == w1_row_tile) ? (n_blocks & ~size_t(7u)) : 0u;
    alignas(16) std::array<float16_t, 8u * 32u> s_blk;
    alignas(16) std::array<float16_t, 8u * 32u> b_blk;
    alignas(16) std::array<float16_t, 32u> s_tail;
    alignas(16) std::array<float16_t, 32u> b_tail;

    for (size_t b = 0; b < n_blocks; ++b) {
        const float16_t *s_cur = nullptr;
        const float16_t *b_cur = nullptr;
        if (s_pre != nullptr) {
            s_cur = s_pre + b * w1_row_tile;
            b_cur = b_pre + b * w1_row_tile;
        } else if (b < nb8) {
            const size_t k8 = b & 7u;
            if (k8 == 0u) {
                for (size_t g = 0; g < 8u; ++g) {
                    const size_t dr = g * 4u;
                    const float16_t *sr = s1_tile + dr * n_blocks;
                    const float16_t *br = b1_tile + dr * n_blocks;
                    transpose_4x8_f16(sr, sr + n_blocks, sr + 2u * n_blocks, sr + 3u * n_blocks, b, s_blk.data(), dr);
                    transpose_4x8_f16(br, br + n_blocks, br + 2u * n_blocks, br + 3u * n_blocks, b, b_blk.data(), dr);
                }
            }
            s_cur = s_blk.data() + k8 * 32u;
            b_cur = b_blk.data() + k8 * 32u;
        } else {
            for (size_t dr = 0; dr < valid_rows; ++dr) {
                s_tail[dr] = s1_tile[dr * n_blocks + b];
                b_tail[dr] = b1_tile[dr * n_blocks + b];
            }
            for (size_t dr = valid_rows; dr < w1_row_tile; ++dr) {
                s_tail[dr] = static_cast<float16_t>(0.f);
                b_tail[dr] = static_cast<float16_t>(0.f);
            }
            s_cur = s_tail.data();
            b_cur = b_tail.data();
        }

        const uint8_t *wp = w_tile + b * w1_tile_bytes;
        int16x8_t d0[T], d1[T], d2[T], d3[T];
        for (size_t t = 0; t < T; ++t) {
            d0[t] = vdupq_n_s16(0);
            d1[t] = vdupq_n_s16(0);
            d2[t] = vdupq_n_s16(0);
            d3[t] = vdupq_n_s16(0);
        }
        for (size_t k4 = 0; k4 < 16u; k4 += 2u) {
            const uint8x16_t idx0 = vld1q_u8(wp + k4 * 16u);
            const uint8x16_t idx1 = vld1q_u8(wp + (k4 + 1u) * 16u);
            const uint8x16_t lo0 = vandq_u8(idx0, mask_lo);
            const uint8x16_t hi0 = vshrq_n_u8(idx0, 4);
            const uint8x16_t lo1 = vandq_u8(idx1, mask_lo);
            const uint8x16_t hi1 = vshrq_n_u8(idx1, 4);
            for (size_t t = 0; t < T; ++t) {
                const int8_t *lp = tok_luts + (t * n_blocks + b) * w1_tile_bytes;
                const int8x16_t tbl0 = vld1q_s8(lp + k4 * 16u);
                const int8x16_t tbl1 = vld1q_s8(lp + (k4 + 1u) * 16u);
                const int8x16_t v_lo0 = vqtbl1q_s8(tbl0, lo0);
                const int8x16_t v_hi0 = vqtbl1q_s8(tbl0, hi0);
                const int8x16_t v_lo1 = vqtbl1q_s8(tbl1, lo1);
                const int8x16_t v_hi1 = vqtbl1q_s8(tbl1, hi1);
                d0[t] = vaddq_s16(d0[t], vaddl_s8(vget_low_s8(v_lo0), vget_low_s8(v_lo1)));
                d1[t] = vaddq_s16(d1[t], vaddl_high_s8(v_lo0, v_lo1));
                d2[t] = vaddq_s16(d2[t], vaddl_s8(vget_low_s8(v_hi0), vget_low_s8(v_hi1)));
                d3[t] = vaddq_s16(d3[t], vaddl_high_s8(v_hi0, v_hi1));
            }
        }

        float x_sum_t[T];
        float l_sc_t[T];
        for (size_t t = 0; t < T; ++t) {
            x_sum_t[t] = tok_x_sum[t * n_blocks + b];
            l_sc_t[t] = tok_lut_scale[t * n_blocks + b];
        }
        for (size_t g = 0; g < 8u; ++g) {
            const float32x4_t sv = vcvt_f32_f16(vld1_f16(s_cur + g * 4u));
            const float32x4_t bv = vcvt_f32_f16(vld1_f16(b_cur + g * 4u));
            for (size_t t = 0; t < T; ++t) {
                const int16x8_t dq = (g < 2u) ? d0[t] : ((g < 4u) ? d1[t] : ((g < 6u) ? d2[t] : d3[t]));
                const int32x4_t di = ((g & 1u) == 0u) ? vmovl_s16(vget_low_s16(dq)) : vmovl_high_s16(dq);
                acc[t][g] = vfmaq_n_f32(acc[t][g], bv, x_sum_t[t]);
                acc[t][g] = vfmaq_f32(acc[t][g], vcvtq_f32_s32(di), vmulq_n_f32(sv, l_sc_t[t]));
            }
        }
    }

    if (valid_rows == w1_row_tile) {
        for (size_t g = 0; g < 8u; ++g) {
            float32x4_t vbias = vdupq_n_f32(0.f);
            if constexpr (HasBias)
                vbias = vld1q_f32(bias_tile + g * 4u);
            for (size_t t = 0; t < T; ++t) {
                const float32x4_t out = HasBias ? vaddq_f32(vbias, acc[t][g]) : acc[t][g];
                vst1q_f32(y_tile + t * y_stride + g * 4u, out);
            }
        }
        return;
    }

    for (size_t t = 0; t < T; ++t) {
        alignas(16) std::array<float, 32> tmp{};
        for (size_t g = 0; g < 8u; ++g)
            vst1q_f32(tmp.data() + g * 4u, acc[t][g]);
        float *yd = y_tile + t * y_stride;
        for (size_t dr = 0; dr < valid_rows; ++dr)
            yd[dr] = HasBias ? (bias_tile[dr] + tmp[dr]) : tmp[dr];
    }
}

template <bool HasBias>
void run_rows_w1_b64(Matrix1View m, const int8_t *tok_luts, const float *tok_lut_scale, const float *tok_x_sum,
                     size_t batch, float *y, size_t r_start, size_t r_end) {
    const size_t n_blocks = m.cols / w1_block_size;
    const size_t tile_row_bytes = n_blocks * w1_tile_bytes;
    constexpr size_t kPreBlocks = 64u; // covers cols <= 4096 with 8 KiB stack transpose buffers
    alignas(16) std::array<float16_t, kPreBlocks * w1_row_tile> s_pre_buf;
    alignas(16) std::array<float16_t, kPreBlocks * w1_row_tile> b_pre_buf;
    for (size_t b0 = 0; b0 < batch; b0 += kW1BatchBlk) {
        const size_t b1 = std::min(batch, b0 + kW1BatchBlk);
        const bool use_pre = (b1 - b0) > 2u && n_blocks <= kPreBlocks;
        for (size_t r0 = r_start; r0 < r_end; r0 += w1_row_tile) {
            const size_t rt = r0 / w1_row_tile;
            const size_t valid = std::min<size_t>(w1_row_tile, r_end - r0);
            const uint8_t *wt = m.w + rt * tile_row_bytes;
            const float16_t *st = m.scale + r0 * n_blocks;
            const float16_t *bt = m.mean + r0 * n_blocks;
            const float *biast = HasBias ? (m.bias + r0) : nullptr;
            const float16_t *s_pre = nullptr;
            const float16_t *b_pre = nullptr;
            if (use_pre) {
                transpose_tile_32_f16(st, n_blocks, valid, s_pre_buf.data());
                transpose_tile_32_f16(bt, n_blocks, valid, b_pre_buf.data());
                s_pre = s_pre_buf.data();
                b_pre = b_pre_buf.data();
            }
            size_t b = b0;
            for (; b + 2u <= b1; b += 2u) {
                dot_tile_32xT_w1_b64<2u, HasBias>(wt, st, bt, biast, tok_luts + b * tile_row_bytes,
                                                  tok_lut_scale + b * n_blocks, tok_x_sum + b * n_blocks, n_blocks,
                                                  valid, m.rows, y + b * m.rows + r0, s_pre, b_pre);
            }
            if (b < b1) {
                dot_tile_32xT_w1_b64<1u, HasBias>(wt, st, bt, biast, tok_luts + b * tile_row_bytes,
                                                  tok_lut_scale + b * n_blocks, tok_x_sum + b * n_blocks, n_blocks,
                                                  valid, m.rows, y + b * m.rows + r0, s_pre, b_pre);
            }
        }
    }
}

struct JobW1B64 {
    Matrix1View m;
    const int8_t *tok_luts;
    const float *tok_lut_scale;
    const float *tok_x_sum;
    size_t batch;
    float *y;
    size_t chunk_rows;
    bool static_split;
    RowChunkHook hook;
    void *hook_ctx;
    alignas(128) std::atomic<size_t> next_row;

    JobW1B64(Matrix1View m_, const int8_t *luts_, const float *lsc_, const float *xsum_, size_t batch_, float *y_,
             size_t chunk_, bool static_split_, RowChunkHook hook_, void *hook_ctx_)
        : m(m_), tok_luts(luts_), tok_lut_scale(lsc_), tok_x_sum(xsum_), batch(batch_), y(y_), chunk_rows(chunk_),
          static_split(static_split_), hook(hook_), hook_ctx(hook_ctx_), next_row(0) {}
};

template <bool HasBias> void run_lane_w1_b64(void *ctx, size_t lane) {
    auto &p = *static_cast<JobW1B64 *>(ctx);
    const Matrix1View m = p.m;
    if (p.static_split) {
        const size_t r0 = lane * p.chunk_rows;
        if (r0 < m.rows) {
            const size_t r1 = std::min(m.rows, r0 + p.chunk_rows);
            run_rows_w1_b64<HasBias>(m, p.tok_luts, p.tok_lut_scale, p.tok_x_sum, p.batch, p.y, r0, r1);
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
        run_rows_w1_b64<HasBias>(m, p.tok_luts, p.tok_lut_scale, p.tok_x_sum, p.batch, p.y, r0, r1);
        if (p.hook)
            p.hook(p.hook_ctx, lane, r0, r1);
    }
}

template <typename ParallelFn>
void gemv1_b64_impl(Matrix1View m, const int8_t *x, const float *x_scales, const int32_t *x_bias8, float *y,
                    size_t max_lanes_cap, size_t min_parallel_weights, bool static_split, RowChunkHook hook,
                    void *hook_ctx, size_t hook_tile, const char *ctx, ParallelFn &&run_parallel) {
    validate_matrix1_shape(m, ctx);
    if (m.rows == 0)
        return;
    if (!y)
        throw std::invalid_argument(std::string(ctx) + ": null output pointer");
    if (!x_scales)
        throw std::invalid_argument(std::string(ctx) + ": null x_scales pointer");
    const size_t n_blocks = m.cols / w1_block_size;
    if (all_zero_scales(x_scales, n_blocks)) {
        if (m.bias)
            std::copy_n(m.bias, m.rows, y);
        else
            std::fill_n(y, m.rows, 0.f);
        if (hook)
            hook(hook_ctx, 0, 0, m.rows);
        return;
    }
    if (!m.w || !m.scale || !m.mean || !m.col_gain || !x)
        throw std::invalid_argument(std::string(ctx) + ": null input pointer");

    constexpr size_t kStackBlocks = 64u; // covers cols <= 4096 with 0 heap allocations
    alignas(16) std::array<int8_t, kStackBlocks * w1_tile_bytes> stack_luts;
    std::array<float, kStackBlocks> stack_lsc;
    std::array<float, kStackBlocks> stack_xsum;
    Aligned128Buf heap_buf;
    int8_t *luts_ptr = stack_luts.data();
    float *lsc_ptr = stack_lsc.data();
    float *xsum_ptr = stack_xsum.data();
    if (n_blocks > kStackBlocks) {
        const size_t lut_bytes = n_blocks * w1_tile_bytes;
        heap_buf = alloc_aligned128(w1_packed_x_bytes(m.cols, 1u));
        luts_ptr = heap_buf.get();
        lsc_ptr = reinterpret_cast<float *>(luts_ptr + lut_bytes);
        xsum_ptr = lsc_ptr + n_blocks;
    }
    build_w1_token_luts(x, x_scales, x_bias8, m.col_gain, 1u, m.cols, luts_ptr, lsc_ptr, xsum_ptr);

    const size_t allowed = (max_lanes_cap > 1 && m.rows >= w1_row_tile && m.rows * m.cols >= min_parallel_weights)
                               ? std::min(max_lanes_cap, w1_row_tiles(m.rows))
                               : 1u;
    const size_t chunk = [&]() noexcept -> size_t {
        if (!hook) {
            return static_split ? static_chunk_rows(m.rows, allowed, w1_row_tile)
                                : ((stream_chunk_rows(m.rows, allowed) + (w1_row_tile - 1u)) & ~(w1_row_tile - 1u));
        }
        const size_t eff_tile =
            std::max<size_t>(w1_row_tile, ((hook_tile + w1_row_tile - 1u) / w1_row_tile) * w1_row_tile);
        if (m.rows <= eff_tile)
            return m.rows;
        if (static_split)
            return static_chunk_rows(m.rows, allowed, eff_tile);
        const size_t raw = stream_chunk_rows(m.rows, allowed);
        return std::clamp<size_t>(((raw + eff_tile - 1u) / eff_tile) * eff_tile, eff_tile, size_t(512u));
    }();
    const size_t eff = std::min(allowed, (m.rows + chunk - 1u) / chunk);
    if (eff <= 1u) {
        if (!m.bias)
            run_rows_w1_b64<false>(m, luts_ptr, lsc_ptr, xsum_ptr, 1u, y, 0, m.rows);
        else
            run_rows_w1_b64<true>(m, luts_ptr, lsc_ptr, xsum_ptr, 1u, y, 0, m.rows);
        if (hook)
            hook(hook_ctx, 0, 0, m.rows);
        return;
    }
    JobW1B64 job(m, luts_ptr, lsc_ptr, xsum_ptr, 1u, y, chunk, static_split, hook, hook_ctx);
    run_parallel(eff, !m.bias ? &run_lane_w1_b64<false> : &run_lane_w1_b64<true>, &job);
}

template <typename ParallelFn>
void gemm1_b64_impl(Matrix1View m, const int8_t *x, const float *x_scales, const int32_t *x_bias8, size_t batch,
                    float *y, size_t max_lanes_cap, size_t min_parallel_work, int8_t *xp_scratch,
                    size_t xp_scratch_bytes, RowChunkHook hook, void *hook_ctx, size_t hook_tile, const char *ctx,
                    ParallelFn &&run_parallel) {
    validate_gemm1_shape(m, batch, ctx);
    if (batch == 0 || m.rows == 0)
        return;
    if (!x_scales)
        throw std::invalid_argument(std::string(ctx) + ": null x_scales pointer");
    if (batch == 1u) {
        gemv1_b64_impl(m, x, x_scales, x_bias8, y, max_lanes_cap, min_parallel_work, /*static_split=*/false, hook,
                       hook_ctx, hook_tile, ctx, std::forward<ParallelFn>(run_parallel));
        return;
    }
    if (!m.w || !m.scale || !m.mean || !m.col_gain || !x || !y)
        throw std::invalid_argument(std::string(ctx) + ": null input or output pointer");

    const size_t n_blocks = m.cols / w1_block_size;
    const size_t need_bytes = w1_packed_x_bytes(m.cols, batch);
    const size_t lut_bytes = batch * n_blocks * w1_tile_bytes;
    Aligned128Buf owned_xp;
    int8_t *base_ptr = align128_xp_scratch(xp_scratch, xp_scratch_bytes, need_bytes);
    if (!base_ptr) {
        owned_xp = alloc_aligned128(need_bytes);
        base_ptr = owned_xp.get();
    }
    int8_t *luts_ptr = base_ptr;
    float *lsc_ptr = reinterpret_cast<float *>(base_ptr + lut_bytes);
    float *xsum_ptr = lsc_ptr + batch * n_blocks;
    build_w1_token_luts(x, x_scales, x_bias8, m.col_gain, batch, m.cols, luts_ptr, lsc_ptr, xsum_ptr);

    const size_t allowed = (max_lanes_cap > 1 && m.rows >= w1_row_tile && batch * m.rows * m.cols >= min_parallel_work)
                               ? std::min(max_lanes_cap, w1_row_tiles(m.rows))
                               : 1u;
    const size_t chunk = [&]() noexcept -> size_t {
        if (!hook)
            return (gemm_chunk_rows(m.rows, batch, allowed) + (w1_row_tile - 1u)) & ~(w1_row_tile - 1u);
        const size_t eff_tile =
            std::max<size_t>(w1_row_tile, ((hook_tile + w1_row_tile - 1u) / w1_row_tile) * w1_row_tile);
        if (m.rows <= eff_tile)
            return m.rows;
        const size_t raw = gemm_chunk_rows(m.rows, batch, allowed);
        return std::clamp<size_t>(((raw + eff_tile - 1u) / eff_tile) * eff_tile, eff_tile, size_t(512u));
    }();
    const size_t eff = std::min(allowed, (m.rows + chunk - 1u) / chunk);
    if (eff <= 1u) {
        if (!m.bias)
            run_rows_w1_b64<false>(m, luts_ptr, lsc_ptr, xsum_ptr, batch, y, 0, m.rows);
        else
            run_rows_w1_b64<true>(m, luts_ptr, lsc_ptr, xsum_ptr, batch, y, 0, m.rows);
        if (hook)
            hook(hook_ctx, 0, 0, m.rows);
        return;
    }
    JobW1B64 job(m, luts_ptr, lsc_ptr, xsum_ptr, batch, y, chunk, /*static_split=*/false, hook, hook_ctx);
    run_parallel(eff, !m.bias ? &run_lane_w1_b64<false> : &run_lane_w1_b64<true>, &job);
}

} // namespace

Matrix1 quantize_matrix1_b64(const float *w, const float *bias, size_t rows, size_t cols) {
    validate_k_q4(cols, "quantize_matrix1_b64");
    Matrix1 out{};
    out.rows = rows;
    out.cols = cols;
    if (rows == 0)
        return out;
    if (!w)
        throw std::invalid_argument("quantize_matrix1_b64: null weight pointer");
    if (cols > std::numeric_limits<size_t>::max() / rows)
        throw std::invalid_argument("quantize_matrix1_b64: rows * cols overflow");

    const size_t total = rows * cols;
    bool any_nz = false;
    for (size_t i = 0; i < total; ++i) {
        if (!std::isfinite(w[i]))
            throw std::invalid_argument("quantize_matrix1_b64: non-finite weight");
        if (w[i] != 0.f)
            any_nz = true;
    }
    if (bias) {
        out.bias.assign(bias, bias + rows);
        for (size_t r = 0; r < rows; ++r) {
            if (!std::isfinite(out.bias[r]))
                throw std::invalid_argument("quantize_matrix1_b64: non-finite bias");
        }
    }

    const size_t n_blocks = cols / w1_block_size;
    const size_t n_tiles = w1_row_tiles(rows);
    out.w.assign(n_tiles * n_blocks * w1_tile_bytes, uint8_t(0));
    out.scale.assign(rows * n_blocks, static_cast<float16_t>(0.f));
    out.mean.assign(rows * n_blocks, static_cast<float16_t>(0.f));
    out.col_gain.assign(cols, static_cast<float16_t>(1.f));
    if (!any_nz)
        return out;

    for (size_t r = 0; r < rows; ++r) {
        for (size_t b = 0; b < n_blocks; ++b) {
            const float *wb = w + r * cols + b * w1_block_size;
            float sum = 0.f;
            for (size_t j = 0; j < w1_block_size; ++j)
                sum += wb[j];
            out.mean[r * n_blocks + b] = checked_f16_scalar(sum * (1.f / 64.f), "quantize_matrix1_b64(b1)");
        }
    }

    std::vector<float> absw_pos(total);
    for (size_t r = 0; r < rows; ++r) {
        for (size_t b = 0; b < n_blocks; ++b) {
            const float b1 = static_cast<float>(out.mean[r * n_blocks + b]);
            for (size_t j = 0; j < w1_block_size; ++j) {
                const size_t idx = r * cols + b * w1_block_size + j;
                absw_pos[idx] = std::fabs(w[idx] - b1) + 1e-8f;
            }
        }
    }

    std::vector<float> g1(cols, 1.f);
    std::vector<float> u(rows, 0.f);
    for (int iter = 0; iter < 12; ++iter) {
        double g_dot = 0.0;
        for (size_t c = 0; c < cols; ++c)
            g_dot += double(g1[c]) * double(g1[c]);
        const float inv_g = 1.f / float(std::max(g_dot, 1e-12));
        double u_dot = 0.0;
        for (size_t r = 0; r < rows; ++r) {
            const float *ar = absw_pos.data() + r * cols;
            float s = 0.f;
            for (size_t c = 0; c < cols; ++c)
                s += ar[c] * g1[c];
            const float ur = std::max(s * inv_g, 1e-8f);
            u[r] = ur;
            u_dot += double(ur) * double(ur);
        }
        const float inv_u = 1.f / float(std::max(u_dot, 1e-12));
        std::fill(g1.begin(), g1.end(), 0.f);
        for (size_t r = 0; r < rows; ++r) {
            const float ur = u[r];
            const float *ar = absw_pos.data() + r * cols;
            for (size_t c = 0; c < cols; ++c)
                g1[c] += ar[c] * ur;
        }
        for (size_t c = 0; c < cols; ++c)
            g1[c] = std::max(g1[c] * inv_u, 1e-6f);
    }

    double g_sq_sum = 0.0;
    for (size_t c = 0; c < cols; ++c)
        g_sq_sum += double(g1[c]) * double(g1[c]);
    const float g_rms = float(std::sqrt(g_sq_sum / double(cols) + 1e-24));
    const float inv_rms = 1.f / std::max(g_rms, 1e-6f);
    for (size_t c = 0; c < cols; ++c) {
        const float clamped = std::clamp(g1[c] * inv_rms, 1e-4f, 65504.f);
        out.col_gain[c] = checked_f16_scalar(clamped, "quantize_matrix1_b64(g1)");
    }

    std::vector<float> gg(cols);
    for (size_t c = 0; c < cols; ++c)
        gg[c] = static_cast<float>(out.col_gain[c]);

    std::vector<uint8_t> neg_bits(total, uint8_t(0));
    for (size_t r = 0; r < rows; ++r) {
        for (size_t b = 0; b < n_blocks; ++b) {
            const float *wb = w + r * cols + b * w1_block_size;
            const float *gb = gg.data() + b * w1_block_size;
            float den = 1e-12f;
            for (size_t j = 0; j < w1_block_size; ++j)
                den += gb[j] * gb[j];
            float16_t b1_h = out.mean[r * n_blocks + b];
            float b1 = static_cast<float>(b1_h);
            std::array<float, 64> sgn{};
            for (size_t j = 0; j < w1_block_size; ++j)
                sgn[j] = (wb[j] - b1 >= 0.f) ? 1.f : -1.f;
            float16_t s1_h = static_cast<float16_t>(0.f);
            for (int step = 0; step < 3; ++step) {
                float num_s = 0.f;
                for (size_t j = 0; j < w1_block_size; ++j)
                    num_s += (wb[j] - b1) * sgn[j] * gb[j];
                s1_h = checked_f16_scalar(std::max(num_s / den, 0.f), "quantize_matrix1_b64(s1)");
                const float s1 = static_cast<float>(s1_h);
                float sum_b = 0.f;
                for (size_t j = 0; j < w1_block_size; ++j)
                    sum_b += wb[j] - s1 * sgn[j] * gb[j];
                b1_h = checked_f16_scalar(sum_b * (1.f / 64.f), "quantize_matrix1_b64(b1)");
                b1 = static_cast<float>(b1_h);
                for (size_t j = 0; j < w1_block_size; ++j)
                    sgn[j] = (wb[j] - b1 >= 0.f) ? 1.f : -1.f;
            }
            float num_s = 0.f;
            for (size_t j = 0; j < w1_block_size; ++j) {
                num_s += (wb[j] - b1) * sgn[j] * gb[j];
                neg_bits[r * cols + b * w1_block_size + j] = (sgn[j] < 0.f) ? uint8_t(1u) : uint8_t(0u);
            }
            out.scale[r * n_blocks + b] = checked_f16_scalar(std::max(num_s / den, 0.f), "quantize_matrix1_b64(s1)");
            out.mean[r * n_blocks + b] = b1_h;
        }
    }

    for (size_t rt = 0; rt < n_tiles; ++rt) {
        for (size_t b = 0; b < n_blocks; ++b) {
            uint8_t *tile_dst = out.w.data() + (rt * n_blocks + b) * w1_tile_bytes;
            for (size_t k4 = 0; k4 < 16u; ++k4) {
                const size_t c0 = b * w1_block_size + k4 * 4u;
                for (size_t lane = 0; lane < 16u; ++lane) {
                    const size_t r_lo = rt * w1_row_tile + lane;
                    const size_t r_hi = r_lo + 16u;
                    uint8_t lo = 0u, hi = 0u;
                    if (r_lo < rows) {
                        for (size_t i = 0; i < 4u; ++i)
                            lo = static_cast<uint8_t>(lo | (neg_bits[r_lo * cols + c0 + i] << i));
                    }
                    if (r_hi < rows) {
                        for (size_t i = 0; i < 4u; ++i)
                            hi = static_cast<uint8_t>(hi | (neg_bits[r_hi * cols + c0 + i] << i));
                    }
                    tile_dst[k4 * 16u + lane] = static_cast<uint8_t>(lo | (hi << 4u));
                }
            }
        }
    }
    return out;
}

namespace detail {

void gemv1_b64_dispatch(Matrix1View m, const int8_t *x, const float *x_scales, const int32_t *x_bias8, float *y,
                        size_t max_lanes_cap, size_t min_parallel_weights, bool static_split, RowChunkHook hook,
                        void *hook_ctx, size_t hook_tile, const char *ctx, DispatchFn dispatch, void *dispatch_ctx) {
    gemv1_b64_impl(m, x, x_scales, x_bias8, y, max_lanes_cap, min_parallel_weights, static_split, hook, hook_ctx,
                   hook_tile, ctx, [dispatch, dispatch_ctx](size_t eff, void (*fn)(void *, size_t), void *job) {
                       dispatch(dispatch_ctx, eff, fn, job);
                   });
}

void gemm1_b64_dispatch(Matrix1View m, const int8_t *x, const float *x_scales, const int32_t *x_bias8, size_t batch,
                        float *y, size_t max_lanes_cap, size_t min_parallel_weights, int8_t *xp_scratch,
                        size_t xp_scratch_bytes, RowChunkHook hook, void *hook_ctx, size_t hook_tile, const char *ctx,
                        DispatchFn dispatch, void *dispatch_ctx) {
    gemm1_b64_impl(m, x, x_scales, x_bias8, batch, y, max_lanes_cap, min_parallel_weights, xp_scratch, xp_scratch_bytes,
                   hook, hook_ctx, hook_tile, ctx,
                   [dispatch, dispatch_ctx](size_t eff, void (*fn)(void *, size_t), void *job) {
                       dispatch(dispatch_ctx, eff, fn, job);
                   });
}

} // namespace detail

void gemv1_b64(Matrix1View m, const int8_t *x, const float *x_scales, const int32_t *x_bias8, float *y,
               size_t lanes) {
    gemv1_b64_impl(m, x, x_scales, x_bias8, y, std::clamp<size_t>(lanes, 1, kMaxLanes), kParallelMinWeights,
                   /*static_split=*/false, nullptr, nullptr, hook_row_tile, "gemv1_b64",
                   [](size_t eff, void (*fn)(void *, size_t), void *job) {
                       dispatch_apply_f(eff, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), job, fn);
                   });
}

void gemm1_b64(Matrix1View m, const int8_t *x, const float *x_scales, const int32_t *x_bias8, size_t batch, float *y,
               size_t lanes) {
    gemm1_b64_impl(m, x, x_scales, x_bias8, batch, y, std::clamp<size_t>(lanes, 1, kMaxLanes), kParallelMinWeights,
                   nullptr, 0, nullptr, nullptr, hook_row_tile, "gemm1_b64",
                   [](size_t eff, void (*fn)(void *, size_t), void *job) {
                       dispatch_apply_f(eff, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), job, fn);
                   });
}

void gemv1_b64(Matrix1View m, const int8_t *x, const float *x_scales, float *y, size_t lanes) {
    gemv1_b64(m, x, x_scales, nullptr, y, lanes);
}

void gemm1_b64(Matrix1View m, const int8_t *x, const float *x_scales, size_t batch, float *y, size_t lanes) {
    gemm1_b64(m, x, x_scales, nullptr, batch, y, lanes);
}

void team_gemv1_b64_hook(LaneTeam &team, Matrix1View m, const int8_t *x, const float *x_scales,
                         const int32_t *x_bias8, float *y, RowChunkHook hook, void *hook_ctx) {
    const bool static_gemv = team.static_gemv();
    auto dispatch_fn = [&team, static_gemv](size_t eff, void (*fn)(void *, size_t), void *job) {
        if (static_gemv)
            team.parallel_for(eff, fn, job);
        else
            team.parallel_for_steal(eff, fn, job);
    };
    gemv1_b64_impl(m, x, x_scales, x_bias8, y, team.lanes(), kTeamMinWeights, static_gemv, hook, hook_ctx,
                   hook_row_tile, "LaneTeam::gemv1_b64", dispatch_fn);
}

void team_gemm1_b64_scratch(LaneTeam &team, Matrix1View m, const int8_t *x, const float *x_scales,
                            const int32_t *x_bias8, size_t batch, float *y, int8_t *xp_scratch,
                            size_t xp_scratch_bytes, RowChunkHook hook, void *hook_ctx, size_t hook_tile) {
    gemm1_b64_impl(
        m, x, x_scales, x_bias8, batch, y, team.lanes(), kTeamMinWeights, xp_scratch, xp_scratch_bytes, hook, hook_ctx,
        hook_tile, "LaneTeam::gemm1_b64",
        [&team](size_t eff, void (*fn)(void *, size_t), void *job) { team.parallel_for_steal(eff, fn, job); });
}

} // namespace dictate::simd
