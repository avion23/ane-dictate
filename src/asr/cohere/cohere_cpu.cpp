#include "asr/cohere/cohere_cpu.hpp"

#include "core/stream.hpp"

#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <arm_neon.h>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <fstream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>

namespace dictate::cohere {
namespace {

struct FftSetup512 {
    FFTSetup setup = nullptr;
    FftSetup512() : setup(vDSP_create_fftsetup(9, kFFTRadix2)) {
        if (!setup)
            throw std::runtime_error("cohere: vDSP_create_fftsetup failed");
    }
    ~FftSetup512() {
        if (setup)
            vDSP_destroy_fftsetup(setup);
    }
    FftSetup512(const FftSetup512 &) = delete;
    FftSetup512 &operator=(const FftSetup512 &) = delete;
};

FFTSetup fft512_setup() {
    static const FftSetup512 instance;
    return instance.setup;
}

constexpr int feat_dim = sub_channels * sub_freq; // 4096
constexpr int conv0_block = 16;
constexpr int conv0_taps = 10; // 3x3 + bias
constexpr int conv0_tile_h2 = 56;
constexpr size_t max_stem_lanes = 6;
constexpr size_t max_safetensors_header_bytes = 16ULL << 20;

inline size_t align_up_32(size_t n) noexcept { return (n + 31u) & ~size_t(31u); }

template <typename T> T *reserve_buf(std::vector<T> &v, size_t count) {
    if (v.size() < count)
        v.resize(count);
    return v.data();
}

// Vectorized NEON SiLU: x / (1 + exp(-x)) using range-reduced degree-5 Horner polynomial for exp(-x).
// Max absolute error < 2e-6 across [-100, +100], exact 0 for x < -87, exact x for x > 20, preserves NaN.
inline float32x4_t fast_silu_f32x4(float32x4_t x) {
    const float32x4_t vmin = vdupq_n_f32(-87.f);
    const float32x4_t vmax = vdupq_n_f32(87.f);
    const float32x4_t inv_ln2 = vdupq_n_f32(1.4426950408889634f);
    const float32x4_t ln2_hi = vdupq_n_f32(0.693145751953125f);
    const float32x4_t ln2_lo = vdupq_n_f32(1.428606765330187e-6f);
    const float32x4_t vone = vdupq_n_f32(1.f);
    const float32x4_t vz = vdupq_n_f32(0.f);

    const float32x4_t t = vminq_f32(vmaxq_f32(vnegq_f32(x), vmin), vmax);
    const float32x4_t k = vrndnq_f32(vmulq_f32(t, inv_ln2));
    const int32x4_t n = vcvtq_s32_f32(k);
    const float32x4_t r = vfmsq_f32(vfmsq_f32(t, k, ln2_hi), k, ln2_lo);

    float32x4_t p = vdupq_n_f32(1.f / 120.f);
    p = vfmaq_f32(vdupq_n_f32(1.f / 24.f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.f / 6.f), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.5f), p, r);
    p = vfmaq_f32(vone, p, r);
    p = vfmaq_f32(vone, p, r);

    const uint32x4_t pow2_u = vshlq_n_u32(vreinterpretq_u32_s32(vaddq_s32(n, vdupq_n_s32(127))), 23);
    const float32x4_t e = vmulq_f32(p, vreinterpretq_f32_u32(pow2_u));
    const float32x4_t res = vdivq_f32(x, vaddq_f32(vone, e));
    // vcltq_f32 returns false for NaN, so NaN propagates cleanly through `res`.
    return vbslq_f32(vcltq_f32(x, vmin), vz, res);
}

inline float fast_silu_scalar(float x) {
    if (x < -87.f)
        return 0.f;
    return x / (1.f + std::exp(std::clamp(-x, -87.f, 87.f)));
}

void bias_silu_fast_inplace(float *buf, size_t len, float bias) {
    const float32x4_t vb = vdupq_n_f32(bias);
    size_t i = 0;
    for (; i + 16 <= len; i += 16) {
        vst1q_f32(buf + i, fast_silu_f32x4(vaddq_f32(vld1q_f32(buf + i), vb)));
        vst1q_f32(buf + i + 4, fast_silu_f32x4(vaddq_f32(vld1q_f32(buf + i + 4), vb)));
        vst1q_f32(buf + i + 8, fast_silu_f32x4(vaddq_f32(vld1q_f32(buf + i + 8), vb)));
        vst1q_f32(buf + i + 12, fast_silu_f32x4(vaddq_f32(vld1q_f32(buf + i + 12), vb)));
    }
    for (; i + 4 <= len; i += 4)
        vst1q_f32(buf + i, fast_silu_f32x4(vaddq_f32(vld1q_f32(buf + i), vb)));
    for (; i < len; ++i)
        buf[i] = fast_silu_scalar(buf[i] + bias);
}

float dw_pixel_tile(const float *src, int h_in_total, int ih_lo, int w_in, const float *k, float b_val, int oh,
                    int ow) {
    const int ih_base = oh * 2 - 1;
    const int iw_base = ow * 2 - 1;
    float acc = b_val;
    for (int kh = 0; kh < 3; ++kh) {
        const int ih = ih_base + kh;
        if (ih < 0 || ih >= h_in_total)
            continue;
        const float *srow = src + size_t(ih - ih_lo) * size_t(w_in);
        const float *krow = k + size_t(kh) * 3;
        for (int kw = 0; kw < 3; ++kw) {
            const int iw = iw_base + kw;
            if (iw >= 0 && iw < w_in)
                acc += srow[iw] * krow[kw];
        }
    }
    return acc;
}

// Vectorized depthwise 3x3 stride 2 pad 1 over a height tile [oh_begin, oh_begin + tile_h_out).
// Input `in` holds [channels][tile_h_in][w_in] covering global rows [ih_lo, ih_lo + tile_h_in);
// Output `out` holds [channels][h_out_total][w_out], updating rows [oh_begin, oh_begin + tile_h_out).
void depthwise_3x3_s2_tile(const float *in, int channels, int tile_h_in, int w_in, int h_in_total, int ih_lo,
                           int oh_begin, int tile_h_out, int h_out_total, const float *weight, const float *bias,
                           float *out) {
    const int w_out = (w_in + 1) / 2;
    const bool fast_w = (w_in >= 8 && (w_in % 8) == 0);
    const float32x4_t vz = vdupq_n_f32(0.f);
    for (int c = 0; c < channels; ++c) {
        const float *src = in + size_t(c) * size_t(tile_h_in) * size_t(w_in);
        const float *k = weight + size_t(c) * 9;
        float *dst = out + size_t(c) * size_t(h_out_total) * size_t(w_out);
        const float b_val = bias[c];
        if (!fast_w) {
            for (int l = 0; l < tile_h_out; ++l) {
                const int oh = oh_begin + l;
                for (int ow = 0; ow < w_out; ++ow)
                    dst[size_t(oh) * size_t(w_out) + size_t(ow)] =
                        dw_pixel_tile(src, h_in_total, ih_lo, w_in, k, b_val, oh, ow);
            }
            continue;
        }
        const float32x4_t vb = vdupq_n_f32(b_val);
        const float k0 = k[0], k1 = k[1], k2 = k[2];
        const float k3 = k[3], k4 = k[4], k5 = k[5];
        const float k6 = k[6], k7 = k[7], k8 = k[8];
        for (int l = 0; l < tile_h_out; ++l) {
            const int oh = oh_begin + l;
            float *drow = dst + size_t(oh) * size_t(w_out);
            const int ih0 = oh * 2 - 1, ih1 = oh * 2, ih2 = oh * 2 + 1;
            const bool has0 = (ih0 >= 0), has2 = (ih2 < h_in_total);
            const float *r0 = has0 ? src + size_t(ih0 - ih_lo) * size_t(w_in) : nullptr;
            const float *r1 = src + size_t(ih1 - ih_lo) * size_t(w_in);
            const float *r2 = has2 ? src + size_t(ih2 - ih_lo) * size_t(w_in) : nullptr;
            float32x4_t prev0 = vz, prev1 = vz, prev2 = vz;
            if (has0 && has2) {
                for (int ow = 0; ow < w_out; ow += 4) {
                    const size_t off = size_t(ow) * 2;
                    const auto v0 = vld2q_f32(r0 + off);
                    float32x4_t acc = vb;
                    acc = vfmaq_n_f32(acc, vextq_f32(prev0, v0.val[1], 3), k0);
                    acc = vfmaq_n_f32(acc, v0.val[0], k1);
                    acc = vfmaq_n_f32(acc, v0.val[1], k2);
                    prev0 = v0.val[1];

                    const auto v1 = vld2q_f32(r1 + off);
                    acc = vfmaq_n_f32(acc, vextq_f32(prev1, v1.val[1], 3), k3);
                    acc = vfmaq_n_f32(acc, v1.val[0], k4);
                    acc = vfmaq_n_f32(acc, v1.val[1], k5);
                    prev1 = v1.val[1];

                    const auto v2 = vld2q_f32(r2 + off);
                    acc = vfmaq_n_f32(acc, vextq_f32(prev2, v2.val[1], 3), k6);
                    acc = vfmaq_n_f32(acc, v2.val[0], k7);
                    acc = vfmaq_n_f32(acc, v2.val[1], k8);
                    prev2 = v2.val[1];

                    vst1q_f32(drow + ow, acc);
                }
            } else {
                for (int ow = 0; ow < w_out; ow += 4) {
                    const size_t off = size_t(ow) * 2;
                    float32x4_t acc = vb;
                    if (has0) {
                        const auto v0 = vld2q_f32(r0 + off);
                        acc = vfmaq_n_f32(acc, vextq_f32(prev0, v0.val[1], 3), k0);
                        acc = vfmaq_n_f32(acc, v0.val[0], k1);
                        acc = vfmaq_n_f32(acc, v0.val[1], k2);
                        prev0 = v0.val[1];
                    }
                    const auto v1 = vld2q_f32(r1 + off);
                    acc = vfmaq_n_f32(acc, vextq_f32(prev1, v1.val[1], 3), k3);
                    acc = vfmaq_n_f32(acc, v1.val[0], k4);
                    acc = vfmaq_n_f32(acc, v1.val[1], k5);
                    prev1 = v1.val[1];
                    if (has2) {
                        const auto v2 = vld2q_f32(r2 + off);
                        acc = vfmaq_n_f32(acc, vextq_f32(prev2, v2.val[1], 3), k6);
                        acc = vfmaq_n_f32(acc, v2.val[0], k7);
                        acc = vfmaq_n_f32(acc, v2.val[1], k8);
                        prev2 = v2.val[1];
                    }
                    vst1q_f32(drow + ow, acc);
                }
            }
        }
    }
}

struct StemTileJobCohere {
    const float *w0, *col, *dw1_w, *dw1_b;
    float *x1_lanes, *x2;
    size_t lane_stride;
    int tile_h1, w1, tile_hw1, h1_total, ih1_lo, h2_0, tile_h2, h2_total, hw2;
    size_t lanes;
};

void stem_tile_lane_cohere(void *ctx, size_t lane) {
    const auto &j = *static_cast<const StemTileJobCohere *>(ctx);
    float *x1 = j.x1_lanes + lane * j.lane_stride;
    for (int c = int(lane) * conv0_block; c < sub_channels; c += int(j.lanes) * conv0_block) {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, conv0_block, j.tile_hw1, conv0_taps, 1.f,
                    j.w0 + size_t(c) * conv0_taps, conv0_taps, j.col, j.tile_hw1, 0.f, x1, j.tile_hw1);
        silu_fast_inplace(x1, size_t(conv0_block) * size_t(j.tile_hw1));
        depthwise_3x3_s2_tile(x1, conv0_block, j.tile_h1, j.w1, j.h1_total, j.ih1_lo, j.h2_0, j.tile_h2, j.h2_total,
                              j.dw1_w + size_t(c) * 9, j.dw1_b + c, j.x2 + size_t(c) * size_t(j.hw2));
    }
}

struct Pw1Dw2JobCohere {
    const float *pw1_w, *pw1_b, *dw2_w, *dw2_b, *x2;
    float *tmp_lanes, *x5;
    size_t lane_stride;
    int h2, w2, hw2, h3, hw3;
    size_t lanes;
};

void pw1_dw2_lane_cohere(void *ctx, size_t lane) {
    const auto &j = *static_cast<const Pw1Dw2JobCohere *>(ctx);
    float *x3 = j.tmp_lanes + lane * j.lane_stride;
    for (int c = int(lane) * conv0_block; c < sub_channels; c += int(j.lanes) * conv0_block) {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, conv0_block, j.hw2, sub_channels, 1.f,
                    j.pw1_w + size_t(c) * size_t(sub_channels), sub_channels, j.x2, j.hw2, 0.f, x3, j.hw2);
        for (int k = 0; k < conv0_block; ++k)
            bias_silu_fast_inplace(x3 + size_t(k) * size_t(j.hw2), size_t(j.hw2), j.pw1_b[c + k]);
        depthwise_3x3_s2_tile(x3, conv0_block, j.h2, j.w2, j.h2, 0, 0, j.h3, j.h3, j.dw2_w + size_t(c) * 9,
                              j.dw2_b + c, j.x5 + size_t(c) * size_t(j.hw3));
    }
}

struct Pw2RepackJobCohere {
    const float *pw2_w, *pw2_b, *x5;
    float *tmp_lanes, *feat;
    size_t lane_stride;
    int h3, hw3;
    size_t lanes;
};

void pw2_repack_lane_cohere(void *ctx, size_t lane) {
    const auto &j = *static_cast<const Pw2RepackJobCohere *>(ctx);
    float *x6 = j.tmp_lanes + lane * j.lane_stride;
    for (int c = int(lane) * conv0_block; c < sub_channels; c += int(j.lanes) * conv0_block) {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, conv0_block, j.hw3, sub_channels, 1.f,
                    j.pw2_w + size_t(c) * size_t(sub_channels), sub_channels, j.x5, j.hw3, 0.f, x6, j.hw3);
        for (int k = 0; k < conv0_block; ++k) {
            float *src = x6 + size_t(k) * size_t(j.hw3);
            bias_silu_fast_inplace(src, size_t(j.hw3), j.pw2_b[c + k]);
            vDSP_mtrans(src, 1, j.feat + size_t((c + k) * sub_freq) * size_t(j.h3), 1, size_t(sub_freq), size_t(j.h3));
        }
    }
}

struct OutProjF16JobCohere {
    const float16_t *w_f16;
    const float *feat, *out_b;
    float *w_lanes, *planar;
    size_t lane_stride;
    int enc_hidden, out_t, row_tile;
    size_t lanes;
};

void out_proj_f16_lane_cohere(void *ctx, size_t lane) {
    const auto &j = *static_cast<const OutProjF16JobCohere *>(ctx);
    float *w_tile = j.w_lanes + lane * j.lane_stride;
    const size_t t_len = size_t(j.out_t);
    for (int r0 = int(lane) * j.row_tile; r0 < j.enc_hidden; r0 += int(j.lanes) * j.row_tile) {
        const int r_cnt = std::min(j.row_tile, j.enc_hidden - r0);
        ane_io::f16_to_f32(j.w_f16 + size_t(r0) * size_t(feat_dim), w_tile, size_t(r_cnt) * size_t(feat_dim));
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, r_cnt, j.out_t, feat_dim, 1.f, w_tile, feat_dim, j.feat,
                    j.out_t, 0.f, j.planar + size_t(r0) * t_len, j.out_t);
        for (int k = 0; k < r_cnt; ++k) {
            float *row = j.planar + size_t(r0 + k) * t_len;
            vDSP_vsadd(row, 1, j.out_b + r0 + k, row, 1, t_len);
        }
    }
}

// NEON SDOT INT8 kernels operating directly on zero-copy CohereMatrix8 views (mmap or owned).
template <bool HasBias>
void dot_row_r1_m8(const int8_t *__restrict__ w, const float *__restrict__ scale, const float *__restrict__ bias,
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

template <bool HasBias>
void dot_rows_r4_m8(const int8_t *__restrict__ w, const float *__restrict__ scale, const float *__restrict__ bias,
                    const int8_t *__restrict__ x, float x_scale, size_t cols, float *__restrict__ y) {
    int32x4_t a0 = vdupq_n_s32(0), b0 = vdupq_n_s32(0), c0 = vdupq_n_s32(0), d0 = vdupq_n_s32(0);
    int32x4_t a1 = vdupq_n_s32(0), b1 = vdupq_n_s32(0), c1 = vdupq_n_s32(0), d1 = vdupq_n_s32(0);
    int32x4_t a2 = vdupq_n_s32(0), b2 = vdupq_n_s32(0), c2 = vdupq_n_s32(0), d2 = vdupq_n_s32(0);
    int32x4_t a3 = vdupq_n_s32(0), b3 = vdupq_n_s32(0), c3 = vdupq_n_s32(0), d3 = vdupq_n_s32(0);
    const int8_t *w0 = w, *w1 = w0 + cols, *w2 = w1 + cols, *w3 = w2 + cols;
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

template <size_t T, bool HasBias>
void dot_tile_4xT_m8(const int8_t *__restrict__ w, const float *__restrict__ scale, const float *__restrict__ bias,
                     const int8_t *__restrict__ x, const float *__restrict__ x_scale, size_t cols, size_t y_stride,
                     float *__restrict__ y) {
    int32x4_t acc0[T], acc1[T], acc2[T], acc3[T];
    for (size_t t = 0; t < T; ++t) {
        acc0[t] = vdupq_n_s32(0);
        acc1[t] = vdupq_n_s32(0);
        acc2[t] = vdupq_n_s32(0);
        acc3[t] = vdupq_n_s32(0);
    }
    const int8_t *w0 = w, *w1 = w0 + cols, *w2 = w1 + cols, *w3 = w2 + cols;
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
void dot_tile_1xT_m8(const int8_t *__restrict__ w, const float *__restrict__ scale, const float *__restrict__ bias,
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

template <bool HasBias>
void run_rows_m8(const CohereMatrix8 &m, const int8_t *x, float x_scale, float *y, size_t r_start, size_t r_end) {
    const int8_t *w = m.weights();
    const float *sc = m.scales();
    const float *bias = HasBias ? m.bias.data() : nullptr;
    size_t r = r_start;
    if (m.cols >= 1024) {
        for (; r < r_end; ++r)
            dot_row_r1_m8<HasBias>(w + r * m.cols, sc + r, HasBias ? bias + r : nullptr, x, x_scale, m.cols, y + r);
        return;
    }
    for (; r + 4 <= r_end; r += 4)
        dot_rows_r4_m8<HasBias>(w + r * m.cols, sc + r, HasBias ? bias + r : nullptr, x, x_scale, m.cols, y + r);
    for (; r < r_end; ++r)
        dot_row_r1_m8<HasBias>(w + r * m.cols, sc + r, HasBias ? bias + r : nullptr, x, x_scale, m.cols, y + r);
}

template <bool HasBias>
void run_gemm_rows_m8(const CohereMatrix8 &m, const int8_t *x, const float *x_scale, size_t batch, float *y,
                      size_t r_start, size_t r_end) {
    const int8_t *w = m.weights();
    const float *sc = m.scales();
    const float *bias = HasBias ? m.bias.data() : nullptr;
    constexpr size_t batch_blk = 48;
    for (size_t b0 = 0; b0 < batch; b0 += batch_blk) {
        const size_t b1 = std::min(batch, b0 + batch_blk);
        size_t r = r_start;
        for (; r + 4 <= r_end; r += 4) {
            const int8_t *wr = w + r * m.cols;
            const float *sr = sc + r;
            const float *br = HasBias ? bias + r : nullptr;
            size_t b = b0;
            for (; b + 6 <= b1; b += 6)
                dot_tile_4xT_m8<6, HasBias>(wr, sr, br, x + b * m.cols, x_scale + b, m.cols, m.rows,
                                            y + b * m.rows + r);
            for (; b + 4 <= b1; b += 4)
                dot_tile_4xT_m8<4, HasBias>(wr, sr, br, x + b * m.cols, x_scale + b, m.cols, m.rows,
                                            y + b * m.rows + r);
            for (; b + 2 <= b1; b += 2)
                dot_tile_4xT_m8<2, HasBias>(wr, sr, br, x + b * m.cols, x_scale + b, m.cols, m.rows,
                                            y + b * m.rows + r);
            for (; b < b1; ++b) {
                const float xs = x_scale[b];
                if (xs == 0.f) {
                    if constexpr (HasBias)
                        std::copy_n(br, 4, y + b * m.rows + r);
                    else
                        std::fill_n(y + b * m.rows + r, 4, 0.f);
                } else {
                    dot_rows_r4_m8<HasBias>(wr, sr, br, x + b * m.cols, xs, m.cols, y + b * m.rows + r);
                }
            }
        }
        for (; r < r_end; ++r) {
            const int8_t *wr = w + r * m.cols;
            const float *sr = sc + r;
            const float *br = HasBias ? bias + r : nullptr;
            size_t b = b0;
            for (; b + 4 <= b1; b += 4)
                dot_tile_1xT_m8<4, HasBias>(wr, sr, br, x + b * m.cols, x_scale + b, m.cols, m.rows,
                                            y + b * m.rows + r);
            for (; b < b1; ++b) {
                const float xs = x_scale[b];
                if (xs == 0.f) {
                    y[b * m.rows + r] = HasBias ? br[0] : 0.f;
                } else {
                    dot_row_r1_m8<HasBias>(wr, sr, br, x + b * m.cols, xs, m.cols, y + b * m.rows + r);
                }
            }
        }
    }
}

inline size_t m8_chunk_rows_for(size_t rows) { return rows > 2048 ? size_t(64) : size_t(32); }

void dequantize_row_cohere(const CohereMatrix8 &m, size_t row, float *out) {
    const int8_t *src = m.weights() + row * m.cols;
    const float s = m.scales()[row];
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

void gemv8_cohere(simd::LaneTeam &team, const CohereMatrix8 &m, const int8_t *x, float x_scale, float *y) {
    if (m.rows == 0)
        return;
    if (x_scale == 0.f) {
        if (!m.bias.empty())
            std::copy_n(m.bias.data(), m.rows, y);
        else
            std::fill_n(y, m.rows, 0.f);
        return;
    }
    const size_t chunk = m8_chunk_rows_for(m.rows);
    const size_t eff = (team.lanes() > 1 && m.rows >= 32 && m.rows * m.cols >= 16384)
                           ? std::min(team.lanes(), (m.rows + chunk - 1) / chunk)
                           : 1;
    if (eff <= 1) {
        if (m.bias.empty())
            run_rows_m8<false>(m, x, x_scale, y, 0, m.rows);
        else
            run_rows_m8<true>(m, x, x_scale, y, 0, m.rows);
        return;
    }
    struct Job {
        const CohereMatrix8 *m;
        const int8_t *x;
        float x_scale;
        float *y;
        size_t chunk_rows;
        alignas(128) std::atomic<size_t> next_row;
        Job(const CohereMatrix8 *m_, const int8_t *x_, float xs_, float *y_, size_t chunk_)
            : m(m_), x(x_), x_scale(xs_), y(y_), chunk_rows(chunk_), next_row(0) {}
    };
    Job job(&m, x, x_scale, y, chunk);
    const auto worker_nb = [](void *ctx, size_t) {
        auto &p = *static_cast<Job *>(ctx);
        for (;;) {
            const size_t r0 = p.next_row.fetch_add(p.chunk_rows, std::memory_order_relaxed);
            if (r0 >= p.m->rows)
                break;
            run_rows_m8<false>(*p.m, p.x, p.x_scale, p.y, r0, std::min(p.m->rows, r0 + p.chunk_rows));
        }
    };
    const auto worker_wb = [](void *ctx, size_t) {
        auto &p = *static_cast<Job *>(ctx);
        for (;;) {
            const size_t r0 = p.next_row.fetch_add(p.chunk_rows, std::memory_order_relaxed);
            if (r0 >= p.m->rows)
                break;
            run_rows_m8<true>(*p.m, p.x, p.x_scale, p.y, r0, std::min(p.m->rows, r0 + p.chunk_rows));
        }
    };
    team.parallel_for(eff, m.bias.empty() ? +worker_nb : +worker_wb, &job);
}

void gemm8_cohere(simd::LaneTeam &team, const CohereMatrix8 &m, const int8_t *x, const float *x_scale, size_t batch,
                  float *y) {
    if (batch == 0 || m.rows == 0)
        return;
    if (batch == 1) {
        gemv8_cohere(team, m, x, x_scale[0], y);
        return;
    }
    const size_t chunk = m8_chunk_rows_for(m.rows);
    const size_t eff = (team.lanes() > 1 && m.rows >= 32 && batch * m.rows * m.cols >= 16384)
                           ? std::min(team.lanes(), (m.rows + chunk - 1) / chunk)
                           : 1;
    if (eff <= 1) {
        if (m.bias.empty())
            run_gemm_rows_m8<false>(m, x, x_scale, batch, y, 0, m.rows);
        else
            run_gemm_rows_m8<true>(m, x, x_scale, batch, y, 0, m.rows);
        return;
    }
    struct GemmJob {
        const CohereMatrix8 *m;
        const int8_t *x;
        const float *x_scale;
        size_t batch;
        float *y;
        size_t chunk_rows;
        alignas(128) std::atomic<size_t> next_row;
        GemmJob(const CohereMatrix8 *m_, const int8_t *x_, const float *xs_, size_t batch_, float *y_, size_t chunk_)
            : m(m_), x(x_), x_scale(xs_), batch(batch_), y(y_), chunk_rows(chunk_), next_row(0) {}
    };
    GemmJob job(&m, x, x_scale, batch, y, chunk);
    const auto worker_nb = [](void *ctx, size_t) {
        auto &p = *static_cast<GemmJob *>(ctx);
        for (;;) {
            const size_t r0 = p.next_row.fetch_add(p.chunk_rows, std::memory_order_relaxed);
            if (r0 >= p.m->rows)
                break;
            run_gemm_rows_m8<false>(*p.m, p.x, p.x_scale, p.batch, p.y, r0, std::min(p.m->rows, r0 + p.chunk_rows));
        }
    };
    const auto worker_wb = [](void *ctx, size_t) {
        auto &p = *static_cast<GemmJob *>(ctx);
        for (;;) {
            const size_t r0 = p.next_row.fetch_add(p.chunk_rows, std::memory_order_relaxed);
            if (r0 >= p.m->rows)
                break;
            run_gemm_rows_m8<true>(*p.m, p.x, p.x_scale, p.batch, p.y, r0, std::min(p.m->rows, r0 + p.chunk_rows));
        }
    };
    team.parallel_for(eff, m.bias.empty() ? +worker_nb : +worker_wb, &job);
}

// Strict zero-copy safetensors reader over a read-only MappedFile.
class MappedSafetensors {
    struct Entry {
        std::string dtype;
        std::vector<int64_t> shape;
        size_t begin = 0, end = 0;
    };

    class HeaderParser {
        std::string_view s_;
        size_t pos_ = 0;

        void skip_ws() {
            while (pos_ < s_.size() && (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\n' || s_[pos_] == '\r'))
                ++pos_;
        }

        char peek() {
            skip_ws();
            if (pos_ >= s_.size())
                throw std::runtime_error("safetensors: unexpected end of JSON header");
            return s_[pos_];
        }

      public:
        explicit HeaderParser(std::string_view s) : s_(s) {}

        bool try_consume(char c) {
            skip_ws();
            if (pos_ < s_.size() && s_[pos_] == c) {
                ++pos_;
                return true;
            }
            return false;
        }

        void expect_char(char c) {
            if (peek() != c)
                throw std::runtime_error(std::string("safetensors: expected '") + c + "' in header");
            ++pos_;
        }

        std::string read_string() {
            expect_char('"');
            std::string out;
            while (pos_ < s_.size()) {
                const char c = s_[pos_++];
                if (c == '"')
                    return out;
                if (c == '\\') {
                    if (pos_ >= s_.size())
                        throw std::runtime_error("safetensors: truncated string escape");
                    const char e = s_[pos_++];
                    switch (e) {
                    case '"':
                    case '\\':
                    case '/':
                        out += e;
                        break;
                    case 'b':
                        out += '\b';
                        break;
                    case 'f':
                        out += '\f';
                        break;
                    case 'n':
                        out += '\n';
                        break;
                    case 'r':
                        out += '\r';
                        break;
                    case 't':
                        out += '\t';
                        break;
                    case 'u': {
                        if (pos_ + 4 > s_.size())
                            throw std::runtime_error("safetensors: truncated \\u escape");
                        uint32_t cp = 0;
                        for (int i = 0; i < 4; ++i) {
                            const char h = s_[pos_++];
                            cp <<= 4;
                            if (h >= '0' && h <= '9')
                                cp |= uint32_t(h - '0');
                            else if (h >= 'a' && h <= 'f')
                                cp |= uint32_t(10 + h - 'a');
                            else if (h >= 'A' && h <= 'F')
                                cp |= uint32_t(10 + h - 'A');
                            else
                                throw std::runtime_error("safetensors: invalid \\u hex escape");
                        }
                        if (cp < 0x80) {
                            out += char(cp);
                        } else if (cp < 0x800) {
                            out += char(0xC0 | (cp >> 6));
                            out += char(0x80 | (cp & 0x3F));
                        } else {
                            out += char(0xE0 | (cp >> 12));
                            out += char(0x80 | ((cp >> 6) & 0x3F));
                            out += char(0x80 | (cp & 0x3F));
                        }
                        break;
                    }
                    default:
                        throw std::runtime_error("safetensors: invalid string escape");
                    }
                } else {
                    out += c;
                }
            }
            throw std::runtime_error("safetensors: unterminated string");
        }

        uint64_t read_u64() {
            skip_ws();
            if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9')
                throw std::runtime_error("safetensors: expected unsigned integer");
            uint64_t v = 0;
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') {
                const uint64_t d = uint64_t(s_[pos_++] - '0');
                if (v > (std::numeric_limits<uint64_t>::max() - d) / 10)
                    throw std::runtime_error("safetensors: integer overflow in header");
                v = v * 10 + d;
            }
            return v;
        }

        void skip_value(int depth = 0) {
            if (depth > 32)
                throw std::runtime_error("safetensors: JSON nesting too deep");
            const char c = peek();
            if (c == '"') {
                (void)read_string();
            } else if (c == '{') {
                ++pos_;
                if (try_consume('}'))
                    return;
                for (;;) {
                    (void)read_string();
                    expect_char(':');
                    skip_value(depth + 1);
                    if (try_consume('}'))
                        return;
                    expect_char(',');
                }
            } else if (c == '[') {
                ++pos_;
                if (try_consume(']'))
                    return;
                for (;;) {
                    skip_value(depth + 1);
                    if (try_consume(']'))
                        return;
                    expect_char(',');
                }
            } else if (c == '-' || (c >= '0' && c <= '9')) {
                if (c == '-') {
                    ++pos_;
                    if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9')
                        throw std::runtime_error("safetensors: invalid JSON number");
                }
                while (pos_ < s_.size() &&
                       ((s_[pos_] >= '0' && s_[pos_] <= '9') || s_[pos_] == '.' || s_[pos_] == 'e' || s_[pos_] == 'E' ||
                        s_[pos_] == '+' || s_[pos_] == '-'))
                    ++pos_;
            } else if (s_.compare(pos_, 4, "true") == 0) {
                pos_ += 4;
            } else if (s_.compare(pos_, 5, "false") == 0) {
                pos_ += 5;
            } else if (s_.compare(pos_, 4, "null") == 0) {
                pos_ += 4;
            } else {
                throw std::runtime_error("safetensors: invalid JSON value");
            }
        }

        void expect_eof() {
            skip_ws();
            if (pos_ != s_.size())
                throw std::runtime_error("safetensors: trailing bytes in JSON header");
        }
    };

    static size_t checked_elems(const std::vector<int64_t> &shape, const std::string &path, const std::string &name) {
        size_t elems = 1;
        for (const int64_t d : shape) {
            if (d < 0 || (d > 0 && elems > std::numeric_limits<size_t>::max() / size_t(d)))
                throw std::runtime_error(path + ": invalid shape for " + name);
            elems *= size_t(d);
        }
        return elems;
    }

    std::string path_;
    std::shared_ptr<const MappedFile> file_;
    size_t data_offset_ = 0;
    std::unordered_map<std::string, Entry> entries_;

  public:
    MappedSafetensors(const std::string &path, std::shared_ptr<const MappedFile> file)
        : path_(path), file_(std::move(file)) {
        if (!file_ || file_->size() < 8)
            throw std::runtime_error(path_ + ": not a valid safetensors file");
        const uint8_t *base = file_->data();
        const size_t fsize = file_->size();
        uint64_t header_len = 0;
        std::memcpy(&header_len, base, sizeof(header_len));
        if (header_len == 0 || header_len > max_safetensors_header_bytes || header_len > fsize - 8)
            throw std::runtime_error(path_ + ": invalid safetensors header length");
        data_offset_ = 8 + size_t(header_len);
        const size_t data_bytes = fsize - data_offset_;

        const std::string_view hdr(reinterpret_cast<const char *>(base + 8), size_t(header_len));
        HeaderParser jp(hdr);
        jp.expect_char('{');
        if (!jp.try_consume('}')) {
            for (;;) {
                const std::string key = jp.read_string();
                jp.expect_char(':');
                if (key == "__metadata__") {
                    jp.skip_value();
                } else {
                    Entry e{};
                    bool has_dtype = false, has_shape = false, has_offsets = false;
                    jp.expect_char('{');
                    if (!jp.try_consume('}')) {
                        for (;;) {
                            const std::string field = jp.read_string();
                            jp.expect_char(':');
                            if (field == "dtype") {
                                e.dtype = jp.read_string();
                                has_dtype = true;
                            } else if (field == "shape") {
                                jp.expect_char('[');
                                if (!jp.try_consume(']')) {
                                    for (;;) {
                                        const uint64_t dim = jp.read_u64();
                                        if (dim > uint64_t(std::numeric_limits<int64_t>::max()))
                                            throw std::runtime_error(path_ + ": shape dimension overflow");
                                        e.shape.push_back(int64_t(dim));
                                        if (jp.try_consume(']'))
                                            break;
                                        jp.expect_char(',');
                                    }
                                }
                                has_shape = true;
                            } else if (field == "data_offsets") {
                                jp.expect_char('[');
                                const uint64_t b = jp.read_u64();
                                jp.expect_char(',');
                                const uint64_t end = jp.read_u64();
                                jp.expect_char(']');
                                if (b > end || end > data_bytes)
                                    throw std::runtime_error(path_ + ": tensor " + key + " offsets out of range");
                                e.begin = size_t(b);
                                e.end = size_t(end);
                                has_offsets = true;
                            } else {
                                jp.skip_value();
                            }
                            if (jp.try_consume('}'))
                                break;
                            jp.expect_char(',');
                        }
                    }
                    if (!has_dtype || !has_shape || !has_offsets)
                        throw std::runtime_error(path_ + ": incomplete metadata for " + key);
                    if (!entries_.emplace(key, std::move(e)).second)
                        throw std::runtime_error(path_ + ": duplicate tensor " + key);
                }
                if (jp.try_consume('}'))
                    break;
                jp.expect_char(',');
            }
        }
        jp.expect_eof();
    }

    bool contains(const std::string &name) const { return entries_.find(name) != entries_.end(); }

    const std::string &dtype_of(const std::string &name) const {
        const auto it = entries_.find(name);
        if (it == entries_.end())
            throw std::runtime_error(path_ + ": missing " + name);
        return it->second.dtype;
    }

    const std::vector<int64_t> &shape_of(const std::string &name) const {
        const auto it = entries_.find(name);
        if (it == entries_.end())
            throw std::runtime_error(path_ + ": missing " + name);
        return it->second.shape;
    }

    // Zero-copy INT8 view into mmap (int8_t has alignment 1 -> always alignment-safe).
    const int8_t *take_i8_view(const std::string &name, const std::vector<int64_t> &shape) {
        const auto it = entries_.find(name);
        if (it == entries_.end())
            throw std::runtime_error(path_ + ": missing " + name);
        const Entry &e = it->second;
        if (e.shape != shape)
            throw std::runtime_error(path_ + ": " + name + " has unexpected shape");
        if (e.dtype != "I8")
            throw std::runtime_error(path_ + ": " + name + " is not I8 (got " + e.dtype + ")");
        const size_t elems = checked_elems(shape, path_, name);
        if ((e.end - e.begin) != elems)
            throw std::runtime_error(path_ + ": byte size mismatch for " + name);
        const int8_t *ptr = reinterpret_cast<const int8_t *>(file_->data() + data_offset_ + e.begin);
        entries_.erase(it);
        return ptr;
    }

    // Zero-copy 4B-aligned F32 view when `abs_off % 4 == 0`, else alignment-safe copy into `owned_fallback`.
    // Validates every scale is finite and non-negative.
    const float *take_f32_scale_view(const std::string &name, const std::vector<int64_t> &shape,
                                     std::vector<float> &owned_fallback) {
        const auto it = entries_.find(name);
        if (it == entries_.end())
            throw std::runtime_error(path_ + ": missing " + name);
        const Entry &e = it->second;
        if (e.shape != shape)
            throw std::runtime_error(path_ + ": " + name + " has unexpected shape");
        if (e.dtype != "F32")
            throw std::runtime_error(path_ + ": " + name + " is not F32 (got " + e.dtype + ")");
        const size_t elems = checked_elems(shape, path_, name);
        if (elems > std::numeric_limits<size_t>::max() / sizeof(float) || (e.end - e.begin) != elems * sizeof(float))
            throw std::runtime_error(path_ + ": byte size mismatch for " + name);
        const size_t abs_off = data_offset_ + e.begin;
        const uint8_t *raw = file_->data() + abs_off;
        const float *check_ptr = nullptr;
        const float *view_ptr = nullptr;
        if ((reinterpret_cast<uintptr_t>(raw) % alignof(float)) == 0) {
            owned_fallback.clear();
            view_ptr = reinterpret_cast<const float *>(raw);
            check_ptr = view_ptr;
        } else {
            owned_fallback.resize(elems);
            if (elems)
                std::memcpy(owned_fallback.data(), raw, elems * sizeof(float));
            check_ptr = owned_fallback.data();
        }
        for (size_t i = 0; i < elems; ++i) {
            if (!std::isfinite(check_ptr[i]) || check_ptr[i] < 0.f)
                throw std::runtime_error(path_ + ": invalid Matrix8 scale in " + name);
        }
        entries_.erase(it);
        return view_ptr;
    }

    // Zero-copy 2B-aligned F16 view when `abs_off % 2 == 0`, else alignment-safe copy into `owned_fallback`.
    // Validates all values are finite IEEE binary16.
    const float16_t *take_f16_view(const std::string &name, const std::vector<int64_t> &shape,
                                   std::vector<float16_t> &owned_fallback) {
        const auto it = entries_.find(name);
        if (it == entries_.end())
            throw std::runtime_error(path_ + ": missing " + name);
        const Entry &e = it->second;
        if (e.shape != shape)
            throw std::runtime_error(path_ + ": " + name + " has unexpected shape");
        if (e.dtype != "F16")
            throw std::runtime_error(path_ + ": " + name + " is not F16 (got " + e.dtype + ")");
        const size_t elems = checked_elems(shape, path_, name);
        if (elems > std::numeric_limits<size_t>::max() / sizeof(float16_t) ||
            (e.end - e.begin) != elems * sizeof(float16_t))
            throw std::runtime_error(path_ + ": byte size mismatch for " + name);
        const size_t abs_off = data_offset_ + e.begin;
        const uint8_t *raw = file_->data() + abs_off;
        const float16_t *check_ptr = nullptr;
        const float16_t *view_ptr = nullptr;
        if ((reinterpret_cast<uintptr_t>(raw) % alignof(float16_t)) == 0) {
            owned_fallback.clear();
            view_ptr = reinterpret_cast<const float16_t *>(raw);
            check_ptr = view_ptr;
        } else {
            owned_fallback.resize(elems);
            if (elems)
                std::memcpy(owned_fallback.data(), raw, elems * sizeof(float16_t));
            check_ptr = owned_fallback.data();
        }
        if (!ane_io::all_finite_f16(check_ptr, elems))
            throw std::runtime_error(path_ + ": non-finite values in " + name);
        entries_.erase(it);
        return view_ptr;
    }

    std::vector<float> take_f32(const std::string &name, const std::vector<int64_t> &shape) {
        const auto it = entries_.find(name);
        if (it == entries_.end())
            throw std::runtime_error(path_ + ": missing " + name);
        const Entry &e = it->second;
        if (e.shape != shape)
            throw std::runtime_error(path_ + ": " + name + " has unexpected shape");
        const size_t elems = checked_elems(shape, path_, name);
        const uint8_t *raw = file_->data() + data_offset_ + e.begin;
        std::vector<float> out(elems);
        if (e.dtype == "F16") {
            if (elems > std::numeric_limits<size_t>::max() / sizeof(float16_t) ||
                (e.end - e.begin) != elems * sizeof(float16_t))
                throw std::runtime_error(path_ + ": byte size mismatch for " + name);
            if ((reinterpret_cast<uintptr_t>(raw) % alignof(float16_t)) == 0) {
                const auto *h = reinterpret_cast<const float16_t *>(raw);
                if (!ane_io::all_finite_f16(h, elems))
                    throw std::runtime_error(path_ + ": non-finite values in " + name);
                ane_io::f16_to_f32(h, out.data(), elems);
            } else {
                std::array<float16_t, 4096> chunk{};
                for (size_t off = 0; off < elems; off += chunk.size()) {
                    const size_t n = std::min(chunk.size(), elems - off);
                    std::memcpy(chunk.data(), raw + off * sizeof(float16_t), n * sizeof(float16_t));
                    if (!ane_io::all_finite_f16(chunk.data(), n))
                        throw std::runtime_error(path_ + ": non-finite values in " + name);
                    ane_io::f16_to_f32(chunk.data(), out.data() + off, n);
                }
            }
        } else if (e.dtype == "F32") {
            if (elems > std::numeric_limits<size_t>::max() / sizeof(float) ||
                (e.end - e.begin) != elems * sizeof(float))
                throw std::runtime_error(path_ + ": byte size mismatch for " + name);
            if (elems)
                std::memcpy(out.data(), raw, elems * sizeof(float));
            if (!ane_io::all_finite(out.data(), out.size()))
                throw std::runtime_error(path_ + ": non-finite values in " + name);
        } else {
            throw std::runtime_error(path_ + ": " + name + " is not F16 or F32 (got " + e.dtype + ")");
        }
        entries_.erase(it);
        return out;
    }

    std::vector<uint16_t> take_u16(const std::string &name, const std::vector<int64_t> &shape) {
        const auto it = entries_.find(name);
        if (it == entries_.end())
            throw std::runtime_error(path_ + ": missing " + name);
        const Entry &e = it->second;
        if (e.shape != shape)
            throw std::runtime_error(path_ + ": " + name + " has unexpected shape");
        if (e.dtype != "U16")
            throw std::runtime_error(path_ + ": " + name + " is not U16 (got " + e.dtype + ")");
        const size_t elems = checked_elems(shape, path_, name);
        if (elems > std::numeric_limits<size_t>::max() / sizeof(uint16_t) ||
            (e.end - e.begin) != elems * sizeof(uint16_t))
            throw std::runtime_error(path_ + ": byte size mismatch for " + name);
        std::vector<uint16_t> out(elems);
        if (elems)
            std::memcpy(out.data(), file_->data() + data_offset_ + e.begin, elems * sizeof(uint16_t));
        entries_.erase(it);
        return out;
    }

    void check_consumed() const {
        if (!entries_.empty())
            throw std::runtime_error(path_ + ": unexpected tensor " + entries_.begin()->first);
    }
};

// Strict zero-dependency JSON reader for cohere_vocab.json.
class VocabJsonReader {
    std::string_view src_;
    size_t pos_ = 0;

    void skip_ws() {
        while (pos_ < src_.size() &&
               (src_[pos_] == ' ' || src_[pos_] == char(9) || src_[pos_] == char(10) || src_[pos_] == char(13)))
            ++pos_;
    }

    char peek() {
        skip_ws();
        if (pos_ >= src_.size())
            throw std::runtime_error("cohere_vocab.json: unexpected end of JSON");
        return src_[pos_];
    }

    uint32_t read_hex4() {
        if (pos_ + 4 > src_.size())
            throw std::runtime_error("cohere_vocab.json: truncated unicode escape");
        uint32_t cp = 0;
        for (int k = 0; k < 4; ++k) {
            const char h = src_[pos_++];
            cp <<= 4;
            if (h >= '0' && h <= '9')
                cp |= uint32_t(h - '0');
            else if (h >= 'a' && h <= 'f')
                cp |= uint32_t(10 + h - 'a');
            else if (h >= 'A' && h <= 'F')
                cp |= uint32_t(10 + h - 'A');
            else
                throw std::runtime_error("cohere_vocab.json: invalid hex digit");
        }
        return cp;
    }

    static void append_utf8(std::string &out, uint32_t cp) {
        if (cp < 0x80) {
            out += char(cp);
        } else if (cp < 0x800) {
            out += char(0xC0 | (cp >> 6));
            out += char(0x80 | (cp & 0x3F));
        } else if (cp < 0x10000) {
            out += char(0xE0 | (cp >> 12));
            out += char(0x80 | ((cp >> 6) & 0x3F));
            out += char(0x80 | (cp & 0x3F));
        } else {
            out += char(0xF0 | (cp >> 18));
            out += char(0x80 | ((cp >> 12) & 0x3F));
            out += char(0x80 | ((cp >> 6) & 0x3F));
            out += char(0x80 | (cp & 0x3F));
        }
    }

  public:
    explicit VocabJsonReader(std::string_view src) : src_(src) {}

    bool try_consume(char ch) {
        skip_ws();
        if (pos_ < src_.size() && src_[pos_] == ch) {
            ++pos_;
            return true;
        }
        return false;
    }

    void expect(char ch) {
        if (peek() != ch)
            throw std::runtime_error(std::string("cohere_vocab.json: expected '") + ch + "'");
        ++pos_;
    }

    std::string read_string() {
        expect('"');
        std::string out;
        while (pos_ < src_.size()) {
            const char ch = src_[pos_++];
            if (ch == '"')
                return out;
            if (ch == char(92)) {
                if (pos_ >= src_.size())
                    throw std::runtime_error("cohere_vocab.json: truncated escape");
                const char esc = src_[pos_++];
                if (esc == '"' || esc == char(92) || esc == '/') {
                    out += esc;
                } else if (esc == 'b') {
                    out += char(8);
                } else if (esc == 'f') {
                    out += char(12);
                } else if (esc == 'n') {
                    out += char(10);
                } else if (esc == 'r') {
                    out += char(13);
                } else if (esc == 't') {
                    out += char(9);
                } else if (esc == 'u') {
                    uint32_t cp = read_hex4();
                    if (cp >= 0xD800 && cp <= 0xDBFF && pos_ + 6 <= src_.size() && src_[pos_] == char(92) &&
                        src_[pos_ + 1] == 'u') {
                        pos_ += 2;
                        const uint32_t lo = read_hex4();
                        if (lo >= 0xDC00 && lo <= 0xDFFF)
                            cp = 0x10000u + ((cp - 0xD800u) << 10) + (lo - 0xDC00u);
                    }
                    append_utf8(out, cp);
                } else {
                    throw std::runtime_error("cohere_vocab.json: unknown escape");
                }
            } else {
                out += ch;
            }
        }
        throw std::runtime_error("cohere_vocab.json: unterminated string");
    }

    double read_number() {
        skip_ws();
        const size_t start = pos_;
        if (pos_ < src_.size() && (src_[pos_] == '-' || src_[pos_] == '+'))
            ++pos_;
        while (pos_ < src_.size() &&
               (std::isdigit(static_cast<unsigned char>(src_[pos_])) || src_[pos_] == '.' || src_[pos_] == 'e' ||
                src_[pos_] == 'E' || src_[pos_] == '+' || src_[pos_] == '-')) {
            ++pos_;
        }
        if (pos_ == start)
            throw std::runtime_error("cohere_vocab.json: expected number");
        const std::string token(src_.substr(start, pos_ - start));
        char *end_ptr = nullptr;
        const double val = std::strtod(token.c_str(), &end_ptr);
        if (!end_ptr || *end_ptr != char(0) || !std::isfinite(val))
            throw std::runtime_error("cohere_vocab.json: invalid number");
        return val;
    }

    int read_int() { return int(std::llround(read_number())); }

    void skip_value(int depth = 0) {
        if (depth > 32)
            throw std::runtime_error("cohere_vocab.json: nesting too deep");
        const char ch = peek();
        if (ch == '"') {
            (void)read_string();
        } else if (ch == '{') {
            ++pos_;
            if (try_consume('}'))
                return;
            for (;;) {
                (void)read_string();
                expect(':');
                skip_value(depth + 1);
                if (try_consume('}'))
                    return;
                expect(',');
            }
        } else if (ch == '[') {
            ++pos_;
            if (try_consume(']'))
                return;
            for (;;) {
                skip_value(depth + 1);
                if (try_consume(']'))
                    return;
                expect(',');
            }
        } else if (ch == 't') {
            if (src_.substr(pos_, 4) != "true")
                throw std::runtime_error("cohere_vocab.json: invalid literal");
            pos_ += 4;
        } else if (ch == 'f') {
            if (src_.substr(pos_, 5) != "false")
                throw std::runtime_error("cohere_vocab.json: invalid literal");
            pos_ += 5;
        } else if (ch == 'n') {
            if (src_.substr(pos_, 4) != "null")
                throw std::runtime_error("cohere_vocab.json: invalid literal");
            pos_ += 4;
        } else {
            (void)read_number();
        }
    }
};

int parse_hex_byte(std::string_view piece) {
    if (piece.size() != 6 || piece.substr(0, 3) != "<0x" || piece[5] != '>')
        return -1;
    int val = 0;
    for (int k = 3; k < 5; ++k) {
        const char ch = piece[size_t(k)];
        val <<= 4;
        if (ch >= '0' && ch <= '9')
            val |= (ch - '0');
        else if (ch >= 'a' && ch <= 'f')
            val |= 10 + (ch - 'a');
        else if (ch >= 'A' && ch <= 'F')
            val |= 10 + (ch - 'A');
        else
            return -1;
    }
    return val;
}

std::string decode_vocab_piece(const std::string &piece) {
    const int hex_b = parse_hex_byte(piece);
    if (hex_b >= 0)
        return std::string(1, char(uint8_t(hex_b)));
    std::string out;
    out.reserve(piece.size());
    for (size_t i = 0; i < piece.size();) {
        if (i + 3 <= piece.size() && static_cast<unsigned char>(piece[i]) == 0xE2 &&
            static_cast<unsigned char>(piece[i + 1]) == 0x96 && static_cast<unsigned char>(piece[i + 2]) == 0x81) {
            out += ' ';
            i += 3;
        } else {
            out += piece[i++];
        }
    }
    return out;
}

double sum_sq_f64_neon(const float *x, size_t dim) {
    float64x2_t s0 = vdupq_n_f64(0.0), s1 = vdupq_n_f64(0.0);
    float64x2_t s2 = vdupq_n_f64(0.0), s3 = vdupq_n_f64(0.0);
    size_t i = 0;
    for (; i + 8 <= dim; i += 8) {
        const float32x4_t v0 = vld1q_f32(x + i);
        const float32x4_t v1 = vld1q_f32(x + i + 4);
        const float64x2_t d0 = vcvt_f64_f32(vget_low_f32(v0));
        const float64x2_t d1 = vcvt_high_f64_f32(v0);
        const float64x2_t d2 = vcvt_f64_f32(vget_low_f32(v1));
        const float64x2_t d3 = vcvt_high_f64_f32(v1);
        s0 = vfmaq_f64(s0, d0, d0);
        s1 = vfmaq_f64(s1, d1, d1);
        s2 = vfmaq_f64(s2, d2, d2);
        s3 = vfmaq_f64(s3, d3, d3);
    }
    double sum = vaddvq_f64(vaddq_f64(vaddq_f64(s0, s1), vaddq_f64(s2, s3)));
    for (; i < dim; ++i) {
        const double v = double(x[i]);
        sum += v * v;
    }
    return sum;
}

void rmsnorm_vec(const float *x, const float *w, size_t dim, float eps, float *out) {
    const double sum_sq = sum_sq_f64_neon(x, dim);
    const float inv_rms = float(1.0 / std::sqrt(sum_sq / double(dim) + double(eps)));
    const float32x4_t vinv = vdupq_n_f32(inv_rms);
    size_t i = 0;
    for (; i + 16 <= dim; i += 16) {
        vst1q_f32(out + i, vmulq_f32(vmulq_f32(vld1q_f32(x + i), vinv), vld1q_f32(w + i)));
        vst1q_f32(out + i + 4, vmulq_f32(vmulq_f32(vld1q_f32(x + i + 4), vinv), vld1q_f32(w + i + 4)));
        vst1q_f32(out + i + 8, vmulq_f32(vmulq_f32(vld1q_f32(x + i + 8), vinv), vld1q_f32(w + i + 8)));
        vst1q_f32(out + i + 12, vmulq_f32(vmulq_f32(vld1q_f32(x + i + 12), vinv), vld1q_f32(w + i + 12)));
    }
    for (; i + 4 <= dim; i += 4)
        vst1q_f32(out + i, vmulq_f32(vmulq_f32(vld1q_f32(x + i), vinv), vld1q_f32(w + i)));
    for (; i < dim; ++i)
        out[i] = x[i] * inv_rms * w[i];
}

void rmsnorm_inplace(float *x, const float *w, size_t dim, float eps) {
    rmsnorm_vec(x, w, dim, eps, x);
}

// Fuses FP64-variance RMSNorm and NEON binary16 conversion with strict Inf/NaN detection.
bool rmsnorm_to_f16(const float *x, const float *w, size_t dim, float eps, float16_t *out) {
    const double sum_sq = sum_sq_f64_neon(x, dim);
    const float inv_rms = float(1.0 / std::sqrt(sum_sq / double(dim) + double(eps)));
    const float32x4_t vinv = vdupq_n_f32(inv_rms);
    const uint16x8_t exp_mask = vdupq_n_u16(0x7c00u);
    uint16x8_t any_nonfinite = vdupq_n_u16(0);
    size_t i = 0;
    for (; i + 8 <= dim; i += 8) {
        const float32x4_t y0 = vmulq_f32(vmulq_f32(vld1q_f32(x + i), vinv), vld1q_f32(w + i));
        const float32x4_t y1 = vmulq_f32(vmulq_f32(vld1q_f32(x + i + 4), vinv), vld1q_f32(w + i + 4));
        const float16x8_t h = vcombine_f16(vcvt_f16_f32(y0), vcvt_f16_f32(y1));
        const uint16x8_t bits = vreinterpretq_u16_f16(h);
        any_nonfinite = vorrq_u16(any_nonfinite, vceqq_u16(vandq_u16(bits, exp_mask), exp_mask));
        vst1q_f16(out + i, h);
    }
    bool ok = vmaxvq_u16(any_nonfinite) == 0u;
    for (; i < dim; ++i) {
        const float y = x[i] * inv_rms * w[i];
        const float16_t h = static_cast<float16_t>(y);
        uint16_t bits = 0;
        std::memcpy(&bits, &h, sizeof(bits));
        if ((bits & 0x7c00u) == 0x7c00u)
            ok = false;
        out[i] = h;
    }
    return ok;
}

float quantize_with_peak_neon(const float *x, int8_t *q, size_t n, float peak) {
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

float rmsnorm_and_quantize(const float *x, const float *w, size_t dim, float eps, float *tmp, int8_t *q_out) {
    const double sum_sq = sum_sq_f64_neon(x, dim);
    const float inv_rms = float(1.0 / std::sqrt(sum_sq / double(dim) + double(eps)));
    const float32x4_t vinv = vdupq_n_f32(inv_rms);
    float32x4_t m0 = vdupq_n_f32(0.f), m1 = vdupq_n_f32(0.f);
    float32x4_t m2 = vdupq_n_f32(0.f), m3 = vdupq_n_f32(0.f);
    for (size_t i = 0; i < dim; i += 16) {
        const float32x4_t y0 = vmulq_f32(vmulq_f32(vld1q_f32(x + i), vinv), vld1q_f32(w + i));
        const float32x4_t y1 = vmulq_f32(vmulq_f32(vld1q_f32(x + i + 4), vinv), vld1q_f32(w + i + 4));
        const float32x4_t y2 = vmulq_f32(vmulq_f32(vld1q_f32(x + i + 8), vinv), vld1q_f32(w + i + 8));
        const float32x4_t y3 = vmulq_f32(vmulq_f32(vld1q_f32(x + i + 12), vinv), vld1q_f32(w + i + 12));
        vst1q_f32(tmp + i, y0);
        vst1q_f32(tmp + i + 4, y1);
        vst1q_f32(tmp + i + 8, y2);
        vst1q_f32(tmp + i + 12, y3);
        m0 = vmaxq_f32(m0, vabsq_f32(y0));
        m1 = vmaxq_f32(m1, vabsq_f32(y1));
        m2 = vmaxq_f32(m2, vabsq_f32(y2));
        m3 = vmaxq_f32(m3, vabsq_f32(y3));
    }
    const float peak = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
    return quantize_with_peak_neon(tmp, q_out, dim, peak);
}

// Single-pass NEON SwiGLU (silu(gate) * up) + peak scan + symmetric INT8 quantization (zero vvexpf/stack overhead).
float swiglu_and_quantize(const float *gu, size_t d_ffn, float *tmp, int8_t *q_out) {
    const float *gate = gu;
    const float *up = gu + d_ffn;
    float32x4_t m0 = vdupq_n_f32(0.f), m1 = vdupq_n_f32(0.f);
    float32x4_t m2 = vdupq_n_f32(0.f), m3 = vdupq_n_f32(0.f);
    for (size_t i = 0; i < d_ffn; i += 16) {
        const float32x4_t y0 = vmulq_f32(fast_silu_f32x4(vld1q_f32(gate + i)), vld1q_f32(up + i));
        const float32x4_t y1 = vmulq_f32(fast_silu_f32x4(vld1q_f32(gate + i + 4)), vld1q_f32(up + i + 4));
        const float32x4_t y2 = vmulq_f32(fast_silu_f32x4(vld1q_f32(gate + i + 8)), vld1q_f32(up + i + 8));
        const float32x4_t y3 = vmulq_f32(fast_silu_f32x4(vld1q_f32(gate + i + 12)), vld1q_f32(up + i + 12));
        vst1q_f32(tmp + i, y0);
        vst1q_f32(tmp + i + 4, y1);
        vst1q_f32(tmp + i + 8, y2);
        vst1q_f32(tmp + i + 12, y3);
        m0 = vmaxq_f32(m0, vabsq_f32(y0));
        m1 = vmaxq_f32(m1, vabsq_f32(y1));
        m2 = vmaxq_f32(m2, vabsq_f32(y2));
        m3 = vmaxq_f32(m3, vabsq_f32(y3));
    }
    const float peak = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
    return quantize_with_peak_neon(tmp, q_out, d_ffn, peak);
}

void add_inplace_neon(float *dst, const float *src, size_t n) {
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        vst1q_f32(dst + i, vaddq_f32(vld1q_f32(dst + i), vld1q_f32(src + i)));
        vst1q_f32(dst + i + 4, vaddq_f32(vld1q_f32(dst + i + 4), vld1q_f32(src + i + 4)));
        vst1q_f32(dst + i + 8, vaddq_f32(vld1q_f32(dst + i + 8), vld1q_f32(src + i + 8)));
        vst1q_f32(dst + i + 12, vaddq_f32(vld1q_f32(dst + i + 12), vld1q_f32(src + i + 12)));
    }
    for (; i + 4 <= n; i += 4)
        vst1q_f32(dst + i, vaddq_f32(vld1q_f32(dst + i), vld1q_f32(src + i)));
    for (; i < n; ++i)
        dst[i] += src[i];
}

void apply_rope_1d_vec(float *vec, const float *cos_tab, const float *sin_tab, int head_dim) {
    const int half = head_dim / 2;
    float *hi = vec + half;
    int j = 0;
    for (; j + 4 <= half; j += 4) {
        const float32x4_t x1 = vld1q_f32(vec + j);
        const float32x4_t x2 = vld1q_f32(hi + j);
        const float32x4_t c = vld1q_f32(cos_tab + j);
        const float32x4_t s = vld1q_f32(sin_tab + j);
        vst1q_f32(vec + j, vfmsq_f32(vmulq_f32(x1, c), x2, s));
        vst1q_f32(hi + j, vfmaq_f32(vmulq_f32(x2, c), x1, s));
    }
    for (; j < half; ++j) {
        const float x1 = vec[j];
        const float x2 = hi[j];
        const float c = cos_tab[j];
        const float s = sin_tab[j];
        vec[j] = x1 * c - x2 * s;
        hi[j] = x2 * c + x1 * s;
    }
}

float dot_f32_neon(const float *a, const float *b, int dim) {
    float32x4_t acc0 = vdupq_n_f32(0.f);
    float32x4_t acc1 = vdupq_n_f32(0.f);
    int i = 0;
    for (; i + 8 <= dim; i += 8) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    }
    float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; i < dim; ++i)
        sum += a[i] * b[i];
    return sum;
}

// 4-row tiled attention scores: loads q once per 4 K rows and stores 4 scaled scores via vpaddq_f32.
void attn_scores_f32_neon(const float *q, const float *k_rows, int n_rows, int hd, float scale, float *scores) {
    const float32x4_t vscale = vdupq_n_f32(scale);
    int t = 0;
    for (; t + 4 <= n_rows; t += 4) {
        const float *k0 = k_rows + size_t(t) * size_t(hd);
        const float *k1 = k0 + hd;
        const float *k2 = k1 + hd;
        const float *k3 = k2 + hd;
        float32x4_t a0 = vdupq_n_f32(0.f), b0 = vdupq_n_f32(0.f);
        float32x4_t a1 = vdupq_n_f32(0.f), b1 = vdupq_n_f32(0.f);
        float32x4_t a2 = vdupq_n_f32(0.f), b2 = vdupq_n_f32(0.f);
        float32x4_t a3 = vdupq_n_f32(0.f), b3 = vdupq_n_f32(0.f);
        int j = 0;
        for (; j + 8 <= hd; j += 8) {
            const float32x4_t q0 = vld1q_f32(q + j);
            const float32x4_t q1 = vld1q_f32(q + j + 4);
            a0 = vfmaq_f32(a0, q0, vld1q_f32(k0 + j));
            b0 = vfmaq_f32(b0, q1, vld1q_f32(k0 + j + 4));
            a1 = vfmaq_f32(a1, q0, vld1q_f32(k1 + j));
            b1 = vfmaq_f32(b1, q1, vld1q_f32(k1 + j + 4));
            a2 = vfmaq_f32(a2, q0, vld1q_f32(k2 + j));
            b2 = vfmaq_f32(b2, q1, vld1q_f32(k2 + j + 4));
            a3 = vfmaq_f32(a3, q0, vld1q_f32(k3 + j));
            b3 = vfmaq_f32(b3, q1, vld1q_f32(k3 + j + 4));
        }
        const float32x4_t s0 = vaddq_f32(a0, b0), s1 = vaddq_f32(a1, b1);
        const float32x4_t s2 = vaddq_f32(a2, b2), s3 = vaddq_f32(a3, b3);
        const float32x4_t sum4 = vpaddq_f32(vpaddq_f32(s0, s1), vpaddq_f32(s2, s3));
        vst1q_f32(scores + t, vmulq_f32(sum4, vscale));
        if (j < hd) {
            for (int r = 0; r < 4; ++r) {
                float tail = 0.f;
                const float *kr = k_rows + size_t(t + r) * size_t(hd);
                for (int jj = j; jj < hd; ++jj)
                    tail += q[jj] * kr[jj];
                scores[t + r] += tail * scale;
            }
        }
    }
    for (; t < n_rows; ++t)
        scores[t] = dot_f32_neon(q, k_rows + size_t(t) * size_t(hd), hd) * scale;
}

// Paired GQA-2 attention scores: computes both Q heads sharing a KV head in one pass over k_rows.
void attn_scores_gqa2_f32_neon(const float *q0, const float *q1, const float *k_rows, int n_rows, int hd, float scale,
                               float *scores0, float *scores1) {
    const float32x4_t vscale = vdupq_n_f32(scale);
    int t = 0;
    for (; t + 4 <= n_rows; t += 4) {
        const float *k0 = k_rows + size_t(t) * size_t(hd);
        const float *k1 = k0 + hd;
        const float *k2 = k1 + hd;
        const float *k3 = k2 + hd;
        float32x4_t p0 = vdupq_n_f32(0.f), p1 = vdupq_n_f32(0.f), p2 = vdupq_n_f32(0.f), p3 = vdupq_n_f32(0.f);
        float32x4_t r0 = vdupq_n_f32(0.f), r1 = vdupq_n_f32(0.f), r2 = vdupq_n_f32(0.f), r3 = vdupq_n_f32(0.f);
        int j = 0;
        for (; j + 4 <= hd; j += 4) {
            const float32x4_t vq0 = vld1q_f32(q0 + j);
            const float32x4_t vq1 = vld1q_f32(q1 + j);
            const float32x4_t vk0 = vld1q_f32(k0 + j);
            const float32x4_t vk1 = vld1q_f32(k1 + j);
            const float32x4_t vk2 = vld1q_f32(k2 + j);
            const float32x4_t vk3 = vld1q_f32(k3 + j);
            p0 = vfmaq_f32(p0, vq0, vk0);
            r0 = vfmaq_f32(r0, vq1, vk0);
            p1 = vfmaq_f32(p1, vq0, vk1);
            r1 = vfmaq_f32(r1, vq1, vk1);
            p2 = vfmaq_f32(p2, vq0, vk2);
            r2 = vfmaq_f32(r2, vq1, vk2);
            p3 = vfmaq_f32(p3, vq0, vk3);
            r3 = vfmaq_f32(r3, vq1, vk3);
        }
        vst1q_f32(scores0 + t, vmulq_f32(vpaddq_f32(vpaddq_f32(p0, p1), vpaddq_f32(p2, p3)), vscale));
        vst1q_f32(scores1 + t, vmulq_f32(vpaddq_f32(vpaddq_f32(r0, r1), vpaddq_f32(r2, r3)), vscale));
        if (j < hd) {
            for (int r = 0; r < 4; ++r) {
                float t0 = 0.f, t1 = 0.f;
                const float *kr = k_rows + size_t(t + r) * size_t(hd);
                for (int jj = j; jj < hd; ++jj) {
                    t0 += q0[jj] * kr[jj];
                    t1 += q1[jj] * kr[jj];
                }
                scores0[t + r] += t0 * scale;
                scores1[t + r] += t1 * scale;
            }
        }
    }
    for (; t < n_rows; ++t) {
        const float *kr = k_rows + size_t(t) * size_t(hd);
        scores0[t] = dot_f32_neon(q0, kr, hd) * scale;
        scores1[t] = dot_f32_neon(q1, kr, hd) * scale;
    }
}

void softmax_inplace(float *scores, int len) {
    if (len <= 0)
        return;
    if (len == 1) {
        scores[0] = 1.f;
        return;
    }
    float max_v = scores[0];
    int i = 0;
    if (len >= 4) {
        float32x4_t vmax = vld1q_f32(scores);
        for (i = 4; i + 4 <= len; i += 4)
            vmax = vmaxq_f32(vmax, vld1q_f32(scores + i));
        max_v = vmaxvq_f32(vmax);
    }
    for (; i < len; ++i)
        max_v = std::max(max_v, scores[i]);

    const float32x4_t vmax_v = vdupq_n_f32(max_v);
    i = 0;
    for (; i + 4 <= len; i += 4)
        vst1q_f32(scores + i, vsubq_f32(vld1q_f32(scores + i), vmax_v));
    for (; i < len; ++i)
        scores[i] -= max_v;

    vvexpf(scores, scores, &len);

    float64x2_t d0 = vdupq_n_f64(0.0), d1 = vdupq_n_f64(0.0);
    i = 0;
    for (; i + 4 <= len; i += 4) {
        const float32x4_t v = vld1q_f32(scores + i);
        d0 = vaddq_f64(d0, vcvt_f64_f32(vget_low_f32(v)));
        d1 = vaddq_f64(d1, vcvt_high_f64_f32(v));
    }
    double sum = vaddvq_f64(vaddq_f64(d0, d1));
    for (; i < len; ++i)
        sum += double(scores[i]);

    const float inv = sum > 0.0 ? float(1.0 / sum) : (1.f / float(len));
    const float32x4_t vinv = vdupq_n_f32(inv);
    i = 0;
    for (; i + 4 <= len; i += 4)
        vst1q_f32(scores + i, vmulq_f32(vld1q_f32(scores + i), vinv));
    for (; i < len; ++i)
        scores[i] *= inv;
}

// Register-tiled weighted sum over V rows: holds 64 floats (16 NEON regs) in registers across all t rows.
void weighted_sum_rows(const float *probs, const float *rows, int n_rows, int head_dim, float *out) {
    int j = 0;
    for (; j + 64 <= head_dim; j += 64) {
        float32x4_t a0 = vdupq_n_f32(0.f), a1 = vdupq_n_f32(0.f), a2 = vdupq_n_f32(0.f), a3 = vdupq_n_f32(0.f);
        float32x4_t a4 = vdupq_n_f32(0.f), a5 = vdupq_n_f32(0.f), a6 = vdupq_n_f32(0.f), a7 = vdupq_n_f32(0.f);
        float32x4_t a8 = vdupq_n_f32(0.f), a9 = vdupq_n_f32(0.f), a10 = vdupq_n_f32(0.f), a11 = vdupq_n_f32(0.f);
        float32x4_t a12 = vdupq_n_f32(0.f), a13 = vdupq_n_f32(0.f), a14 = vdupq_n_f32(0.f), a15 = vdupq_n_f32(0.f);
        for (int t = 0; t < n_rows; ++t) {
            const float p = probs[t];
            if (p == 0.f)
                continue;
            const float *v = rows + size_t(t) * size_t(head_dim) + j;
            const float32x4_t vp = vdupq_n_f32(p);
            a0 = vfmaq_f32(a0, vld1q_f32(v), vp);
            a1 = vfmaq_f32(a1, vld1q_f32(v + 4), vp);
            a2 = vfmaq_f32(a2, vld1q_f32(v + 8), vp);
            a3 = vfmaq_f32(a3, vld1q_f32(v + 12), vp);
            a4 = vfmaq_f32(a4, vld1q_f32(v + 16), vp);
            a5 = vfmaq_f32(a5, vld1q_f32(v + 20), vp);
            a6 = vfmaq_f32(a6, vld1q_f32(v + 24), vp);
            a7 = vfmaq_f32(a7, vld1q_f32(v + 28), vp);
            a8 = vfmaq_f32(a8, vld1q_f32(v + 32), vp);
            a9 = vfmaq_f32(a9, vld1q_f32(v + 36), vp);
            a10 = vfmaq_f32(a10, vld1q_f32(v + 40), vp);
            a11 = vfmaq_f32(a11, vld1q_f32(v + 44), vp);
            a12 = vfmaq_f32(a12, vld1q_f32(v + 48), vp);
            a13 = vfmaq_f32(a13, vld1q_f32(v + 52), vp);
            a14 = vfmaq_f32(a14, vld1q_f32(v + 56), vp);
            a15 = vfmaq_f32(a15, vld1q_f32(v + 60), vp);
        }
        vst1q_f32(out + j, a0);
        vst1q_f32(out + j + 4, a1);
        vst1q_f32(out + j + 8, a2);
        vst1q_f32(out + j + 12, a3);
        vst1q_f32(out + j + 16, a4);
        vst1q_f32(out + j + 20, a5);
        vst1q_f32(out + j + 24, a6);
        vst1q_f32(out + j + 28, a7);
        vst1q_f32(out + j + 32, a8);
        vst1q_f32(out + j + 36, a9);
        vst1q_f32(out + j + 40, a10);
        vst1q_f32(out + j + 44, a11);
        vst1q_f32(out + j + 48, a12);
        vst1q_f32(out + j + 52, a13);
        vst1q_f32(out + j + 56, a14);
        vst1q_f32(out + j + 60, a15);
    }
    if (j < head_dim) {
        std::fill_n(out + j, size_t(head_dim - j), 0.f);
        for (int t = 0; t < n_rows; ++t) {
            const float p = probs[t];
            if (p == 0.f)
                continue;
            const float *v_row = rows + size_t(t) * size_t(head_dim);
            const float32x4_t vp = vdupq_n_f32(p);
            int jj = j;
            for (; jj + 4 <= head_dim; jj += 4)
                vst1q_f32(out + jj, vfmaq_f32(vld1q_f32(out + jj), vld1q_f32(v_row + jj), vp));
            for (; jj < head_dim; ++jj)
                out[jj] += p * v_row[jj];
        }
    }
}

// Paired GQA-2 weighted sum: reads each V row once for both Q heads sharing a KV head.
void weighted_sum_rows_gqa2(const float *probs0, const float *probs1, const float *rows, int n_rows, int head_dim,
                            float *out0, float *out1) {
    int j = 0;
    for (; j + 32 <= head_dim; j += 32) {
        float32x4_t a0 = vdupq_n_f32(0.f), a1 = vdupq_n_f32(0.f), a2 = vdupq_n_f32(0.f), a3 = vdupq_n_f32(0.f);
        float32x4_t a4 = vdupq_n_f32(0.f), a5 = vdupq_n_f32(0.f), a6 = vdupq_n_f32(0.f), a7 = vdupq_n_f32(0.f);
        float32x4_t b0 = vdupq_n_f32(0.f), b1 = vdupq_n_f32(0.f), b2 = vdupq_n_f32(0.f), b3 = vdupq_n_f32(0.f);
        float32x4_t b4 = vdupq_n_f32(0.f), b5 = vdupq_n_f32(0.f), b6 = vdupq_n_f32(0.f), b7 = vdupq_n_f32(0.f);
        for (int t = 0; t < n_rows; ++t) {
            const float p0 = probs0[t], p1 = probs1[t];
            if (p0 == 0.f && p1 == 0.f)
                continue;
            const float *v = rows + size_t(t) * size_t(head_dim) + j;
            const float32x4_t vp0 = vdupq_n_f32(p0), vp1 = vdupq_n_f32(p1);
            const float32x4_t v0 = vld1q_f32(v), v1 = vld1q_f32(v + 4);
            const float32x4_t v2 = vld1q_f32(v + 8), v3 = vld1q_f32(v + 12);
            const float32x4_t v4 = vld1q_f32(v + 16), v5 = vld1q_f32(v + 20);
            const float32x4_t v6 = vld1q_f32(v + 24), v7 = vld1q_f32(v + 28);
            a0 = vfmaq_f32(a0, v0, vp0);
            b0 = vfmaq_f32(b0, v0, vp1);
            a1 = vfmaq_f32(a1, v1, vp0);
            b1 = vfmaq_f32(b1, v1, vp1);
            a2 = vfmaq_f32(a2, v2, vp0);
            b2 = vfmaq_f32(b2, v2, vp1);
            a3 = vfmaq_f32(a3, v3, vp0);
            b3 = vfmaq_f32(b3, v3, vp1);
            a4 = vfmaq_f32(a4, v4, vp0);
            b4 = vfmaq_f32(b4, v4, vp1);
            a5 = vfmaq_f32(a5, v5, vp0);
            b5 = vfmaq_f32(b5, v5, vp1);
            a6 = vfmaq_f32(a6, v6, vp0);
            b6 = vfmaq_f32(b6, v6, vp1);
            a7 = vfmaq_f32(a7, v7, vp0);
            b7 = vfmaq_f32(b7, v7, vp1);
        }
        vst1q_f32(out0 + j, a0);
        vst1q_f32(out0 + j + 4, a1);
        vst1q_f32(out0 + j + 8, a2);
        vst1q_f32(out0 + j + 12, a3);
        vst1q_f32(out0 + j + 16, a4);
        vst1q_f32(out0 + j + 20, a5);
        vst1q_f32(out0 + j + 24, a6);
        vst1q_f32(out0 + j + 28, a7);
        vst1q_f32(out1 + j, b0);
        vst1q_f32(out1 + j + 4, b1);
        vst1q_f32(out1 + j + 8, b2);
        vst1q_f32(out1 + j + 12, b3);
        vst1q_f32(out1 + j + 16, b4);
        vst1q_f32(out1 + j + 20, b5);
        vst1q_f32(out1 + j + 24, b6);
        vst1q_f32(out1 + j + 28, b7);
    }
    if (j < head_dim) {
        weighted_sum_rows(probs0, rows, n_rows, head_dim, out0);
        weighted_sum_rows(probs1, rows, n_rows, head_dim, out1);
    }
}

float dot_f32_f16_neon(const float *a, const float16_t *b, int dim) {
    float32x4_t acc0 = vdupq_n_f32(0.f);
    float32x4_t acc1 = vdupq_n_f32(0.f);
    int i = 0;
    for (; i + 8 <= dim; i += 8) {
        const float16x8_t hb = vld1q_f16(b + i);
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vcvt_f32_f16(vget_low_f16(hb)));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4), vcvt_high_f32_f16(hb));
    }
    float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; i < dim; ++i)
        sum += a[i] * float(b[i]);
    return sum;
}

// 4-row tiled attention scores over FP16 K rows widened into FP32 FMA accumulators (2x lower KV memory bandwidth).
void attn_scores_f16_neon(const float *q, const float16_t *k_rows, int n_rows, int hd, float scale, float *scores) {
    const float32x4_t vscale = vdupq_n_f32(scale);
    int t = 0;
    for (; t + 4 <= n_rows; t += 4) {
        const float16_t *k0 = k_rows + size_t(t) * size_t(hd);
        const float16_t *k1 = k0 + hd;
        const float16_t *k2 = k1 + hd;
        const float16_t *k3 = k2 + hd;
        float32x4_t a0 = vdupq_n_f32(0.f), b0 = vdupq_n_f32(0.f);
        float32x4_t a1 = vdupq_n_f32(0.f), b1 = vdupq_n_f32(0.f);
        float32x4_t a2 = vdupq_n_f32(0.f), b2 = vdupq_n_f32(0.f);
        float32x4_t a3 = vdupq_n_f32(0.f), b3 = vdupq_n_f32(0.f);
        int j = 0;
        for (; j + 8 <= hd; j += 8) {
            const float32x4_t q0 = vld1q_f32(q + j);
            const float32x4_t q1 = vld1q_f32(q + j + 4);
            const float16x8_t hk0 = vld1q_f16(k0 + j);
            const float16x8_t hk1 = vld1q_f16(k1 + j);
            const float16x8_t hk2 = vld1q_f16(k2 + j);
            const float16x8_t hk3 = vld1q_f16(k3 + j);
            a0 = vfmaq_f32(a0, q0, vcvt_f32_f16(vget_low_f16(hk0)));
            b0 = vfmaq_f32(b0, q1, vcvt_high_f32_f16(hk0));
            a1 = vfmaq_f32(a1, q0, vcvt_f32_f16(vget_low_f16(hk1)));
            b1 = vfmaq_f32(b1, q1, vcvt_high_f32_f16(hk1));
            a2 = vfmaq_f32(a2, q0, vcvt_f32_f16(vget_low_f16(hk2)));
            b2 = vfmaq_f32(b2, q1, vcvt_high_f32_f16(hk2));
            a3 = vfmaq_f32(a3, q0, vcvt_f32_f16(vget_low_f16(hk3)));
            b3 = vfmaq_f32(b3, q1, vcvt_high_f32_f16(hk3));
        }
        const float32x4_t s0 = vaddq_f32(a0, b0), s1 = vaddq_f32(a1, b1);
        const float32x4_t s2 = vaddq_f32(a2, b2), s3 = vaddq_f32(a3, b3);
        const float32x4_t sum4 = vpaddq_f32(vpaddq_f32(s0, s1), vpaddq_f32(s2, s3));
        vst1q_f32(scores + t, vmulq_f32(sum4, vscale));
        if (j < hd) {
            for (int r = 0; r < 4; ++r) {
                float tail = 0.f;
                const float16_t *kr = k_rows + size_t(t + r) * size_t(hd);
                for (int jj = j; jj < hd; ++jj)
                    tail += q[jj] * float(kr[jj]);
                scores[t + r] += tail * scale;
            }
        }
    }
    for (; t < n_rows; ++t)
        scores[t] = dot_f32_f16_neon(q, k_rows + size_t(t) * size_t(hd), hd) * scale;
}

// Register-tiled weighted sum over FP16 V rows widened into FP32 FMA accumulators (64 elements = 1 cache line / load).
void weighted_sum_rows_f16(const float *probs, const float16_t *rows, int n_rows, int head_dim, float *out) {
    int j = 0;
    for (; j + 64 <= head_dim; j += 64) {
        float32x4_t a0 = vdupq_n_f32(0.f), a1 = vdupq_n_f32(0.f), a2 = vdupq_n_f32(0.f), a3 = vdupq_n_f32(0.f);
        float32x4_t a4 = vdupq_n_f32(0.f), a5 = vdupq_n_f32(0.f), a6 = vdupq_n_f32(0.f), a7 = vdupq_n_f32(0.f);
        float32x4_t a8 = vdupq_n_f32(0.f), a9 = vdupq_n_f32(0.f), a10 = vdupq_n_f32(0.f), a11 = vdupq_n_f32(0.f);
        float32x4_t a12 = vdupq_n_f32(0.f), a13 = vdupq_n_f32(0.f), a14 = vdupq_n_f32(0.f), a15 = vdupq_n_f32(0.f);
        for (int t = 0; t < n_rows; ++t) {
            const float p = probs[t];
            if (p == 0.f)
                continue;
            const float16_t *v = rows + size_t(t) * size_t(head_dim) + j;
            const float32x4_t vp = vdupq_n_f32(p);
            const float16x8_t h0 = vld1q_f16(v);
            const float16x8_t h1 = vld1q_f16(v + 8);
            const float16x8_t h2 = vld1q_f16(v + 16);
            const float16x8_t h3 = vld1q_f16(v + 24);
            const float16x8_t h4 = vld1q_f16(v + 32);
            const float16x8_t h5 = vld1q_f16(v + 40);
            const float16x8_t h6 = vld1q_f16(v + 48);
            const float16x8_t h7 = vld1q_f16(v + 56);
            a0 = vfmaq_f32(a0, vcvt_f32_f16(vget_low_f16(h0)), vp);
            a1 = vfmaq_f32(a1, vcvt_high_f32_f16(h0), vp);
            a2 = vfmaq_f32(a2, vcvt_f32_f16(vget_low_f16(h1)), vp);
            a3 = vfmaq_f32(a3, vcvt_high_f32_f16(h1), vp);
            a4 = vfmaq_f32(a4, vcvt_f32_f16(vget_low_f16(h2)), vp);
            a5 = vfmaq_f32(a5, vcvt_high_f32_f16(h2), vp);
            a6 = vfmaq_f32(a6, vcvt_f32_f16(vget_low_f16(h3)), vp);
            a7 = vfmaq_f32(a7, vcvt_high_f32_f16(h3), vp);
            a8 = vfmaq_f32(a8, vcvt_f32_f16(vget_low_f16(h4)), vp);
            a9 = vfmaq_f32(a9, vcvt_high_f32_f16(h4), vp);
            a10 = vfmaq_f32(a10, vcvt_f32_f16(vget_low_f16(h5)), vp);
            a11 = vfmaq_f32(a11, vcvt_high_f32_f16(h5), vp);
            a12 = vfmaq_f32(a12, vcvt_f32_f16(vget_low_f16(h6)), vp);
            a13 = vfmaq_f32(a13, vcvt_high_f32_f16(h6), vp);
            a14 = vfmaq_f32(a14, vcvt_f32_f16(vget_low_f16(h7)), vp);
            a15 = vfmaq_f32(a15, vcvt_high_f32_f16(h7), vp);
        }
        vst1q_f32(out + j, a0);
        vst1q_f32(out + j + 4, a1);
        vst1q_f32(out + j + 8, a2);
        vst1q_f32(out + j + 12, a3);
        vst1q_f32(out + j + 16, a4);
        vst1q_f32(out + j + 20, a5);
        vst1q_f32(out + j + 24, a6);
        vst1q_f32(out + j + 28, a7);
        vst1q_f32(out + j + 32, a8);
        vst1q_f32(out + j + 36, a9);
        vst1q_f32(out + j + 40, a10);
        vst1q_f32(out + j + 44, a11);
        vst1q_f32(out + j + 48, a12);
        vst1q_f32(out + j + 52, a13);
        vst1q_f32(out + j + 56, a14);
        vst1q_f32(out + j + 60, a15);
    }
    if (j < head_dim) {
        std::fill_n(out + j, size_t(head_dim - j), 0.f);
        for (int t = 0; t < n_rows; ++t) {
            const float p = probs[t];
            if (p == 0.f)
                continue;
            const float16_t *v_row = rows + size_t(t) * size_t(head_dim);
            const float32x4_t vp = vdupq_n_f32(p);
            int jj = j;
            for (; jj + 4 <= head_dim; jj += 4)
                vst1q_f32(out + jj, vfmaq_f32(vld1q_f32(out + jj), vcvt_f32_f16(vld1_f16(v_row + jj)), vp));
            for (; jj < head_dim; ++jj)
                out[jj] += p * float(v_row[jj]);
        }
    }
}

struct LogitSummary {
    int best_id = 0;
    float best_logit = -std::numeric_limits<float>::infinity();
    float second_logit = -std::numeric_limits<float>::infinity();
    double z_sum = 0.0;
};

// NEON 16-wide top-1/top-2 + tail-pruned partition sum (diff > -22.f), exact on ties and non-finite edge cases.
LogitSummary summarize_logits_neon(const float *logits, int n_vocab) {
    LogitSummary out{};
    if (n_vocab <= 0)
        return out;

    float best_logit = logits[0];
    int v = 0;
    if (n_vocab >= 16) {
        float32x4_t m0 = vld1q_f32(logits);
        float32x4_t m1 = vld1q_f32(logits + 4);
        float32x4_t m2 = vld1q_f32(logits + 8);
        float32x4_t m3 = vld1q_f32(logits + 12);
        for (v = 16; v + 16 <= n_vocab; v += 16) {
            m0 = vmaxq_f32(m0, vld1q_f32(logits + v));
            m1 = vmaxq_f32(m1, vld1q_f32(logits + v + 4));
            m2 = vmaxq_f32(m2, vld1q_f32(logits + v + 8));
            m3 = vmaxq_f32(m3, vld1q_f32(logits + v + 12));
        }
        best_logit = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
    }
    for (; v < n_vocab; ++v) {
        if (std::isnan(logits[v]) || logits[v] > best_logit)
            best_logit = logits[v];
    }

    if (!std::isfinite(best_logit)) {
        out.best_logit = best_logit;
        return out;
    }

    int best_id = -1;
    float second_logit = -std::numeric_limits<float>::infinity();
    double z_sum = 0.0;
    const float thresh = best_logit - 22.f;
    const float32x4_t vthresh = vdupq_n_f32(thresh);
    float32x4_t s0 = vdupq_n_f32(-std::numeric_limits<float>::infinity());
    float32x4_t s1 = s0, s2 = s0, s3 = s0;

    v = 0;
    for (; v + 16 <= n_vocab; v += 16) {
        const float32x4_t a0 = vld1q_f32(logits + v);
        const float32x4_t a1 = vld1q_f32(logits + v + 4);
        const float32x4_t a2 = vld1q_f32(logits + v + 8);
        const float32x4_t a3 = vld1q_f32(logits + v + 12);
        const uint32x4_t mask = vorrq_u32(vorrq_u32(vcgtq_f32(a0, vthresh), vcgtq_f32(a1, vthresh)),
                                          vorrq_u32(vcgtq_f32(a2, vthresh), vcgtq_f32(a3, vthresh)));
        if (vmaxvq_u32(mask) == 0u) {
            s0 = vmaxq_f32(s0, a0);
            s1 = vmaxq_f32(s1, a1);
            s2 = vmaxq_f32(s2, a2);
            s3 = vmaxq_f32(s3, a3);
            continue;
        }
        for (int k = 0; k < 16; ++k) {
            const float lg = logits[v + k];
            if (best_id < 0 && lg == best_logit) {
                best_id = v + k;
            } else if (lg > second_logit) {
                second_logit = lg;
            }
            const float diff = lg - best_logit;
            if (diff > -22.f)
                z_sum += double(std::exp(diff));
        }
    }
    for (; v < n_vocab; ++v) {
        const float lg = logits[v];
        if (best_id < 0 && lg == best_logit) {
            best_id = v;
        } else if (lg > second_logit) {
            second_logit = lg;
        }
        const float diff = lg - best_logit;
        if (diff > -22.f)
            z_sum += double(std::exp(diff));
    }
    const float sec_vec = vmaxvq_f32(vmaxq_f32(vmaxq_f32(s0, s1), vmaxq_f32(s2, s3)));
    out.best_id = best_id >= 0 ? best_id : 0;
    out.best_logit = best_logit;
    out.second_logit = std::max(second_logit, sec_vec);
    out.z_sum = z_sum;
    return out;
}

} // namespace

MappedFile::MappedFile(const std::string &path) {
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0)
        throw std::runtime_error(path + ": " + std::strerror(errno));
    struct stat st {};
    if (::fstat(fd, &st) != 0) {
        const int err = errno;
        ::close(fd);
        throw std::runtime_error(path + ": " + std::strerror(err));
    }
    if (!S_ISREG(st.st_mode) || st.st_size <= 0) {
        ::close(fd);
        throw std::runtime_error(path + ": not a non-empty regular file");
    }
    const size_t len = size_t(st.st_size);
    void *ptr = ::mmap(nullptr, len, PROT_READ, MAP_PRIVATE, fd, 0);
    const int mmap_err = errno;
    ::close(fd);
    if (ptr == MAP_FAILED)
        throw std::runtime_error(path + ": mmap failed: " + std::strerror(mmap_err));
    data_ = static_cast<const uint8_t *>(ptr);
    size_ = len;
}

MappedFile::~MappedFile() {
    if (data_)
        ::munmap(const_cast<uint8_t *>(data_), size_);
}

MappedFile::MappedFile(MappedFile &&o) noexcept
    : data_(std::exchange(o.data_, nullptr)), size_(std::exchange(o.size_, 0)) {}

MappedFile &MappedFile::operator=(MappedFile &&o) noexcept {
    if (this != &o) {
        if (data_)
            ::munmap(const_cast<uint8_t *>(data_), size_);
        data_ = std::exchange(o.data_, nullptr);
        size_ = std::exchange(o.size_, 0);
    }
    return *this;
}

void silu_fast_inplace(float *buf, size_t len) {
    size_t i = 0;
    for (; i + 16 <= len; i += 16) {
        vst1q_f32(buf + i, fast_silu_f32x4(vld1q_f32(buf + i)));
        vst1q_f32(buf + i + 4, fast_silu_f32x4(vld1q_f32(buf + i + 4)));
        vst1q_f32(buf + i + 8, fast_silu_f32x4(vld1q_f32(buf + i + 8)));
        vst1q_f32(buf + i + 12, fast_silu_f32x4(vld1q_f32(buf + i + 12)));
    }
    for (; i + 4 <= len; i += 4)
        vst1q_f32(buf + i, fast_silu_f32x4(vld1q_f32(buf + i)));
    for (; i < len; ++i)
        buf[i] = fast_silu_scalar(buf[i]);
}

std::array<int, 6> CohereVocab::build_prompt(Language language, bool clean, bool punctuate) const {
    if (!punctuate)
        throw std::invalid_argument("cohere: <|nopnc|> is untrained in Cohere Transcribe 2.0; punctuate=false is unsupported");
    const auto req = [&](const std::string &tok) -> int {
        const auto it = control_ids.find(tok);
        if (it == control_ids.end())
            throw std::runtime_error("cohere: missing control token " + tok);
        return it->second;
    };
    int lang_id = req("<|unklang|>");
    if (language != Language::detect && size_t(language) < language_codes.size()) {
        const std::string key = "<|" + std::string(language_codes[size_t(language)]) + "|>";
        const auto it = control_ids.find(key);
        if (it != control_ids.end())
            lang_id = it->second;
    }
    const char sp_bytes[4] = {char(0xE2), char(0x96), char(0x81), char(0)};
    const std::string sp_space(sp_bytes);
    return {
        req(sp_space),
        req("<|startofcontext|>"),
        req("<|startoftranscript|>"),
        req("<|pnc|>"),
        req(clean ? "<|clean|>" : "<|verbatim|>"),
        lang_id,
    };
}

CohereVocab load_cohere_vocab(const std::string &json_path) {
    std::ifstream in(json_path, std::ios::binary);
    if (!in)
        throw std::runtime_error("cohere: cannot open " + json_path);
    const std::string raw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    VocabJsonReader r(raw);
    CohereVocab voc{};
    std::vector<int> special_list;

    r.expect('{');
    if (!r.try_consume('}')) {
        for (;;) {
            const std::string key = r.read_string();
            r.expect(':');
            if (key == "enc_hidden")
                voc.enc_hidden = r.read_int();
            else if (key == "enc_layers")
                voc.enc_layers = r.read_int();
            else if (key == "enc_heads")
                voc.enc_heads = r.read_int();
            else if (key == "dec_hidden")
                voc.dec_hidden = r.read_int();
            else if (key == "dec_layers")
                voc.dec_layers = r.read_int();
            else if (key == "dec_q_heads")
                voc.dec_q_heads = r.read_int();
            else if (key == "dec_kv_heads")
                voc.dec_kv_heads = r.read_int();
            else if (key == "dec_head_dim")
                voc.dec_head_dim = r.read_int();
            else if (key == "dec_ffn")
                voc.dec_ffn = r.read_int();
            else if (key == "dec_vocab")
                voc.dec_vocab = r.read_int();
            else if (key == "rms_norm_eps")
                voc.rms_norm_eps = float(r.read_number());
            else if (key == "rope_theta")
                voc.rope_theta = float(r.read_number());
            else if (key == "eos_id")
                voc.eos_id = r.read_int();
            else if (key == "nospeech_id")
                voc.nospeech_id = r.read_int();
            else if (key == "max_length")
                voc.max_length = r.read_int();
            else if (key == "control_ids") {
                r.expect('{');
                if (!r.try_consume('}')) {
                    for (;;) {
                        const std::string ckey = r.read_string();
                        r.expect(':');
                        voc.control_ids[ckey] = r.read_int();
                        if (r.try_consume('}'))
                            break;
                        r.expect(',');
                    }
                }
            } else if (key == "special_ids") {
                r.expect('[');
                if (!r.try_consume(']')) {
                    for (;;) {
                        special_list.push_back(r.read_int());
                        if (r.try_consume(']'))
                            break;
                        r.expect(',');
                    }
                }
            } else if (key == "pieces") {
                r.expect('[');
                if (!r.try_consume(']')) {
                    for (;;) {
                        voc.raw_pieces.push_back(r.read_string());
                        if (r.try_consume(']'))
                            break;
                        r.expect(',');
                    }
                }
            } else {
                r.skip_value();
            }
            if (r.try_consume('}'))
                break;
            r.expect(',');
        }
    }

    if (voc.dec_vocab <= 0 || int(voc.raw_pieces.size()) != voc.dec_vocab)
        throw std::runtime_error("cohere: invalid pieces count in " + json_path);
    voc.is_special.assign(size_t(voc.dec_vocab), 0);
    for (int sid : special_list) {
        if (sid >= 0 && sid < voc.dec_vocab)
            voc.is_special[size_t(sid)] = 1;
    }
    voc.decoded_bytes.resize(size_t(voc.dec_vocab));
    for (int idx = 0; idx < voc.dec_vocab; ++idx)
        voc.decoded_bytes[size_t(idx)] = decode_vocab_piece(voc.raw_pieces[size_t(idx)]);
    (void)voc.build_prompt(Language::detect, true, true);
    return voc;
}

CohereMelFrontend::CohereMelFrontend(std::vector<float> fb, const std::vector<float> &win400)
    : filterbank(std::move(fb)), hann512(size_t(n_fft), 0.f) {
    if (filterbank.size() != size_t(mels) * size_t(bins) || win400.size() != size_t(win_length))
        throw std::invalid_argument("cohere: invalid mel filterbank or 400-sample Hann window");
    const size_t pad_left = size_t(n_fft - win_length) / 2; // 56
    std::copy(win400.begin(), win400.end(), hann512.begin() + std::ptrdiff_t(pad_left));
}

const std::vector<float> &CohereMelFrontend::compute(const float *samples, int n, int &out_frames,
                                                     CohereMelScratch &sc) const {
    if (filterbank.size() != size_t(mels) * size_t(bins) || hann512.size() != size_t(n_fft))
        throw std::invalid_argument("cohere: mel frontend uninitialized");
    if (!samples || n < 2 * hop) {
        out_frames = 0;
        sc.mel.clear();
        return sc.mel;
    }

    constexpr int pad = n_fft / 2; // 256 zero-padding on both sides (torch.stft center=True, pad_mode='constant')
    const int frames = n / hop;
    out_frames = frames;
    const size_t count = size_t(frames);

    size_t same = 0;
    if (sc.prev_len >= 2 * hop && sc.cached_frames > 0 && sc.prev_samples.size() >= size_t(sc.prev_len) &&
        sc.prev_fb == filterbank.data() && sc.prev_hann == hann512.data()) {
        const size_t lim = std::min(size_t(n), size_t(sc.prev_len));
        const auto *cur_bits = reinterpret_cast<const uint32_t *>(samples);
        const auto *prev_bits = reinterpret_cast<const uint32_t *>(sc.prev_samples.data());
        while (same + 4 <= lim) {
            const uint32x4_t eq = vceqq_u32(vld1q_u32(cur_bits + same), vld1q_u32(prev_bits + same));
            if (vminvq_u32(eq) == 0u)
                break;
            same += 4;
        }
        while (same < lim && cur_bits[same] == prev_bits[same])
            ++same;
    }

    const size_t reusable =
        (same == size_t(n) && n == sc.prev_len)
            ? std::min(count, size_t(sc.cached_frames))
            : (same > size_t(pad) ? std::min({count, size_t(sc.cached_frames), (same - size_t(pad)) / size_t(hop) + 1})
                                  : 0);
    // Invalidate cache metadata before mutating scratch buffers so a throwing call never leaves stale state.
    sc.cached_frames = 0;
    sc.prev_len = 0;
    sc.prev_fb = nullptr;
    sc.prev_hann = nullptr;

    const size_t signal_end = size_t(pad + n);
    const size_t total_padded = std::max(size_t(n + 2 * pad), size_t((frames - 1) * hop + n_fft));
    float *padded_base = reserve_buf(sc.padded, total_padded);
    float *x = padded_base + pad;
    constexpr float minus_preemph = -preemphasis;
    if (reusable == 0) {
        std::fill_n(padded_base, size_t(pad), 0.f);
        x[0] = samples[0];
        vDSP_vsma(samples, 1, &minus_preemph, samples + 1, 1, x + 1, 1, size_t(n - 1));
    } else if (same < size_t(n)) {
        vDSP_vsma(samples + same - 1, 1, &minus_preemph, samples + same, 1, x + same, 1, size_t(n) - same);
    }
    if (reusable < count)
        std::fill(padded_base + signal_end, padded_base + total_padded, 0.f);

    constexpr int half = n_fft / 2;
    float *power = reserve_buf(sc.power, count * size_t(bins));
    const size_t total = count * size_t(mels);
    float *logmel = reserve_buf(sc.mel_mf, total);
    const size_t dirty = count - reusable;

    if (dirty > 0) {
        const FFTSetup setup = fft512_setup();
        static const size_t stft_lanes = std::min<size_t>(simd::perf_lanes(), max_stem_lanes);

        struct StftJob {
            const float *padded;
            const float *hann;
            float *power;
            FFTSetup setup;
            size_t base;
            size_t count;
            size_t share;
        };
        const auto run_stft = [](void *ctx, size_t lane) {
            const auto &j = *static_cast<const StftJob *>(ctx);
            const size_t begin = j.base + lane * j.share;
            const size_t end = std::min(j.count, begin + j.share);
            if (begin >= end)
                return;
            alignas(64) std::array<float, n_fft + 4> split_buf{};
            DSPSplitComplex split{split_buf.data(), split_buf.data() + half + 4};
            constexpr float quarter = 0.25f;
            for (size_t f = begin; f < end; ++f) {
                const float *frame_x = j.padded + f * size_t(hop);
                vDSP_vmul(frame_x, 2, j.hann, 2, split.realp, 1, half);
                vDSP_vmul(frame_x + 1, 2, j.hann + 1, 2, split.imagp, 1, half);
                vDSP_fft_zrip(j.setup, &split, 1, 9, kFFTDirection_Forward);
                const float dc = 0.5f * split.realp[0], nyquist = 0.5f * split.imagp[0];
                float *row = j.power + f * size_t(bins);
                vDSP_zvmags(&split, 1, row, 1, half);
                vDSP_vsmul(row, 1, &quarter, row, 1, half);
                row[0] = dc * dc;
                row[half] = nyquist * nyquist;
            }
        };
        if (stft_lanes > 1 && dirty >= 160) {
            StftJob job{sc.padded.data(), hann512.data(), power, setup, reusable, count,
                        (dirty + stft_lanes - 1) / stft_lanes};
            dispatch_apply_f(stft_lanes, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), &job, run_stft);
        } else {
            StftJob job{sc.padded.data(), hann512.data(), power, setup, reusable, count, dirty};
            run_stft(&job, 0);
        }

        // Incremental log-mel projection [gemm_begin..count)[mels] = power * filterbank^T (keep M >= 2 for AMX parity).
        const size_t gemm_begin = (dirty == 1 && reusable > 0) ? reusable - 1 : reusable;
        const size_t gemm_dirty = count - gemm_begin;
        float *lm_dirty = logmel + gemm_begin * size_t(mels);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, int(gemm_dirty), mels, bins, 1.f,
                    power + gemm_begin * size_t(bins), bins, filterbank.data(), bins, 0.f, lm_dirty, mels);
        const size_t dirty_elems = gemm_dirty * size_t(mels);
        const float guard = log_guard;
        vDSP_vsadd(lm_dirty, 1, &guard, lm_dirty, 1, dirty_elems);
        for (size_t off = 0; off < dirty_elems;) {
            const int chunk = int(std::min<size_t>(dirty_elems - off, size_t(std::numeric_limits<int>::max())));
            vvlogf(lm_dirty + off, lm_dirty + off, &chunk);
            off += size_t(chunk);
        }
    }

    // Per-bin Bessel sample mean/std directly on [frames][mels] -> sc.mel [frames][mels] with FP64 NEON
    // accumulation (zero transpose, fused non-finite check).
    alignas(64) double sum_d[mels]{};
    alignas(64) double sq_d[mels]{};
    for (size_t f = 0; f < count; ++f) {
        const float *row = logmel + f * size_t(mels);
        for (int m = 0; m < mels; m += 8) {
            const float32x4_t v0 = vld1q_f32(row + m);
            const float32x4_t v1 = vld1q_f32(row + m + 4);
            vst1q_f64(sum_d + m, vaddq_f64(vld1q_f64(sum_d + m), vcvt_f64_f32(vget_low_f32(v0))));
            vst1q_f64(sum_d + m + 2, vaddq_f64(vld1q_f64(sum_d + m + 2), vcvt_high_f64_f32(v0)));
            vst1q_f64(sum_d + m + 4, vaddq_f64(vld1q_f64(sum_d + m + 4), vcvt_f64_f32(vget_low_f32(v1))));
            vst1q_f64(sum_d + m + 6, vaddq_f64(vld1q_f64(sum_d + m + 6), vcvt_high_f64_f32(v1)));
        }
    }
    alignas(64) float mean_f[mels];
    const double inv_n = 1.0 / double(frames);
    for (int m = 0; m < mels; ++m)
        mean_f[m] = float(sum_d[m] * inv_n);

    for (size_t f = 0; f < count; ++f) {
        const float *row = logmel + f * size_t(mels);
        for (int m = 0; m < mels; m += 8) {
            const float32x4_t d0 = vsubq_f32(vld1q_f32(row + m), vld1q_f32(mean_f + m));
            const float32x4_t d1 = vsubq_f32(vld1q_f32(row + m + 4), vld1q_f32(mean_f + m + 4));
            const float64x2_t d0l = vcvt_f64_f32(vget_low_f32(d0)), d0h = vcvt_high_f64_f32(d0);
            const float64x2_t d1l = vcvt_f64_f32(vget_low_f32(d1)), d1h = vcvt_high_f64_f32(d1);
            vst1q_f64(sq_d + m, vfmaq_f64(vld1q_f64(sq_d + m), d0l, d0l));
            vst1q_f64(sq_d + m + 2, vfmaq_f64(vld1q_f64(sq_d + m + 2), d0h, d0h));
            vst1q_f64(sq_d + m + 4, vfmaq_f64(vld1q_f64(sq_d + m + 4), d1l, d1l));
            vst1q_f64(sq_d + m + 6, vfmaq_f64(vld1q_f64(sq_d + m + 6), d1h, d1h));
        }
    }
    alignas(64) float inv_std[mels];
    const double inv_dof = 1.0 / double(std::max(1, frames - 1));
    for (int m = 0; m < mels; ++m)
        inv_std[m] = float(1.0 / (std::sqrt(sq_d[m] * inv_dof) + double(norm_eps)));

    sc.mel.resize(total);
    float *out = sc.mel.data();
    const uint32x4_t exp_mask = vdupq_n_u32(0x7F800000u);
    uint32x4_t bad = vdupq_n_u32(0u);
    for (size_t f = 0; f < count; ++f) {
        const float *row = logmel + f * size_t(mels);
        float *dst = out + f * size_t(mels);
        for (int m = 0; m < mels; m += 16) {
            const float32x4_t y0 =
                vmulq_f32(vsubq_f32(vld1q_f32(row + m), vld1q_f32(mean_f + m)), vld1q_f32(inv_std + m));
            const float32x4_t y1 =
                vmulq_f32(vsubq_f32(vld1q_f32(row + m + 4), vld1q_f32(mean_f + m + 4)), vld1q_f32(inv_std + m + 4));
            const float32x4_t y2 =
                vmulq_f32(vsubq_f32(vld1q_f32(row + m + 8), vld1q_f32(mean_f + m + 8)), vld1q_f32(inv_std + m + 8));
            const float32x4_t y3 =
                vmulq_f32(vsubq_f32(vld1q_f32(row + m + 12), vld1q_f32(mean_f + m + 12)), vld1q_f32(inv_std + m + 12));
            vst1q_f32(dst + m, y0);
            vst1q_f32(dst + m + 4, y1);
            vst1q_f32(dst + m + 8, y2);
            vst1q_f32(dst + m + 12, y3);
            bad = vorrq_u32(bad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(y0), exp_mask), exp_mask));
            bad = vorrq_u32(bad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(y1), exp_mask), exp_mask));
            bad = vorrq_u32(bad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(y2), exp_mask), exp_mask));
            bad = vorrq_u32(bad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(y3), exp_mask), exp_mask));
        }
    }
    if (vmaxvq_u32(bad) != 0u)
        throw std::invalid_argument("cohere: non-finite mel spectrogram");

    float *prev_dst = reserve_buf(sc.prev_samples, size_t(n));
    if (same < size_t(n))
        std::copy_n(samples + same, size_t(n) - same, prev_dst + same);
    sc.prev_len = n;
    sc.cached_frames = frames;
    sc.prev_fb = filterbank.data();
    sc.prev_hann = hann512.data();
    return sc.mel;
}

size_t CohereSubsampling::heap_weight_bytes() const noexcept {
    size_t total = (c0_wb.size() + dw1_w.size() + dw1_b.size() + pw1_w.size() + pw1_b.size() + dw2_w.size() +
                    dw2_b.size() + pw2_w.size() + pw2_b.size() + out_w.size() + out_b.size()) *
                   sizeof(float);
    total += out_w_f16.size() * sizeof(float16_t);
    return total;
}

const std::vector<float> &CohereSubsampling::run(const float *mel, int frames, Scratch &sc, int &out_t) const {
    if (frames <= 0 || !mel) {
        out_t = 0;
        sc.planar.clear();
        return sc.planar;
    }
    const int h1 = (frames + 1) / 2, w1 = mels / 2; // 64
    const int h2 = (h1 + 1) / 2, w2 = w1 / 2;       // 32
    const int h3 = (h2 + 1) / 2, w3 = w2 / 2;       // 16
    const int hw2 = h2 * w2, hw3 = h3 * w3;

    static const size_t stem_lanes = std::min<size_t>(simd::perf_lanes(), max_stem_lanes);
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

    // Pre-size sc.a [max(256*hw2, 4096*h3)] and sc.block once for all fused stages (zero mid-run reallocs).
    float *x2 = reserve_buf(sc.a, std::max(size_t(sub_channels) * size_t(hw2), size_t(feat_dim) * size_t(h3)));

    const int max_tile_h1 = std::min(h1, 2 * conv0_tile_h2 + 1);
    const size_t max_tile_hw1 = size_t(max_tile_h1) * size_t(w1);
    const size_t conv0_col_floats = align_up_32(size_t(conv0_taps) * max_tile_hw1);
    const size_t conv0_lane_stride = align_up_32(size_t(conv0_block) * max_tile_hw1);
    const size_t conv0_need = conv0_col_floats + stem_lanes * conv0_lane_stride;

    const size_t x5_floats = align_up_32(size_t(sub_channels) * size_t(hw3));
    const size_t pw1_lane_stride = align_up_32(size_t(conv0_block) * size_t(hw2));
    const size_t pw1_need = x5_floats + stem_lanes * pw1_lane_stride;

    const size_t pw2_lane_stride = align_up_32(size_t(conv0_block) * size_t(hw3));
    const size_t pw2_need = x5_floats + stem_lanes * pw2_lane_stride;

    constexpr int out_row_tile = 32;
    const size_t out_lane_stride = align_up_32(size_t(out_row_tile) * size_t(feat_dim));
    const size_t out_tile_need = stem_lanes * out_lane_stride;

    float *blk = reserve_buf(sc.block, std::max({conv0_need, pw1_need, pw2_need, out_tile_need}));

    // 1. Height-tiled Conv0 (NEON im2col + sgemm + fast NEON SiLU) fused with DW1 into x2 [256][hw2].
    const float32x4_t vz = vdupq_n_f32(0.f);
    for (int h2_0 = 0; h2_0 < h2; h2_0 += conv0_tile_h2) {
        const int h2_1 = std::min(h2, h2_0 + conv0_tile_h2);
        const int ih1_lo = std::max(0, 2 * h2_0 - 1);
        const int ih1_hi = std::min(h1, 2 * h2_1);
        const int tile_h1 = ih1_hi - ih1_lo;
        const int tile_hw1 = tile_h1 * w1;
        const size_t col_floats = align_up_32(size_t(conv0_taps) * size_t(tile_hw1));
        const size_t lane_stride = align_up_32(size_t(conv0_block) * size_t(tile_hw1));
        float *col = blk;
        float *x1_lanes = blk + col_floats;

        std::fill_n(col + 9 * size_t(tile_hw1), size_t(tile_hw1), 1.f);
        for (int l1 = 0; l1 < tile_h1; ++l1) {
            const int oh1 = ih1_lo + l1;
            const int ih_base = oh1 * 2 - 1;
            const int row_base = l1 * w1;
            for (int kh = 0; kh < 3; ++kh) {
                const int ih = ih_base + kh;
                float *c0 = col + size_t(kh * 3 + 0) * size_t(tile_hw1) + size_t(row_base);
                float *c1 = col + size_t(kh * 3 + 1) * size_t(tile_hw1) + size_t(row_base);
                float *c2 = col + size_t(kh * 3 + 2) * size_t(tile_hw1) + size_t(row_base);
                if (ih < 0 || ih >= frames) {
                    std::fill_n(c0, w1, 0.f);
                    std::fill_n(c1, w1, 0.f);
                    std::fill_n(c2, w1, 0.f);
                    continue;
                }
                const float *mrow = mel + size_t(ih) * size_t(mels);
                float32x4_t prev = vz;
                for (int ow = 0; ow < w1; ow += 4) {
                    const auto v = vld2q_f32(mrow + size_t(ow) * 2);
                    vst1q_f32(c0 + ow, vextq_f32(prev, v.val[1], 3));
                    vst1q_f32(c1 + ow, v.val[0]);
                    vst1q_f32(c2 + ow, v.val[1]);
                    prev = v.val[1];
                }
            }
        }

        StemTileJobCohere job{c0_wb.data(), col, dw1_w.data(), dw1_b.data(), x1_lanes, x2, lane_stride,
                              tile_h1, w1, tile_hw1, h1, ih1_lo, h2_0, h2_1 - h2_0, h2, hw2, stem_lanes};
        if (stem_lanes == 1)
            stem_tile_lane_cohere(&job, 0);
        else
            dispatch_apply_f(stem_lanes, q, &job, stem_tile_lane_cohere);
    }

    // 2. Fused PW1 (1x1 + bias + fast NEON SiLU) + DW2 (3x3 stride 2) in L2-resident 16-ch blocks -> x5 [256][hw3].
    float *x5 = blk;
    float *pw1_tmp = blk + x5_floats;
    Pw1Dw2JobCohere pw1_job{pw1_w.data(), pw1_b.data(), dw2_w.data(), dw2_b.data(), x2, pw1_tmp, x5,
                            pw1_lane_stride, h2, w2, hw2, h3, hw3, stem_lanes};
    if (stem_lanes == 1)
        pw1_dw2_lane_cohere(&pw1_job, 0);
    else
        dispatch_apply_f(stem_lanes, q, &pw1_job, pw1_dw2_lane_cohere);

    // 3. Fused PW2 (1x1 + bias + fast NEON SiLU) + repack [256][h3][16] -> feat [4096][h3] in sc.a.
    out_t = h3;
    const size_t t_len = size_t(out_t);
    float *feat = sc.a.data();
    float *pw2_tmp = blk + x5_floats;
    Pw2RepackJobCohere pw2_job{pw2_w.data(), pw2_b.data(), x5, pw2_tmp, feat, pw2_lane_stride, h3, hw3, stem_lanes};
    if (stem_lanes == 1)
        pw2_repack_lane_cohere(&pw2_job, 0);
    else
        dispatch_apply_f(stem_lanes, q, &pw2_job, pw2_repack_lane_cohere);

    // 4. Final linear projection planar = out_w * feat + out_b.
    // Keep sub.out.w in native FP16 (zero-copy mmap view) and widen 32-row L2-hot tiles per lane via NEON
    // vcvt_f32_f16 in parallel before cblas_sgemm + bias add.
    sc.planar.resize(size_t(enc_hidden) * t_len);
    const float16_t *w_f16 = out_weights_f16();
    if (w_f16) {
        OutProjF16JobCohere out_job{w_f16, feat, out_b.data(), blk, sc.planar.data(), out_lane_stride, enc_hidden,
                                    out_t, out_row_tile, stem_lanes};
        if (stem_lanes == 1)
            out_proj_f16_lane_cohere(&out_job, 0);
        else
            dispatch_apply_f(stem_lanes, q, &out_job, out_proj_f16_lane_cohere);
    } else {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, enc_hidden, out_t, feat_dim, 1.f, out_w.data(), feat_dim,
                    feat, out_t, 0.f, sc.planar.data(), out_t);
        for (int c = 0; c < enc_hidden; ++c) {
            float *row = sc.planar.data() + size_t(c) * t_len;
            vDSP_vsadd(row, 1, out_b.data() + c, row, 1, t_len);
        }
    }
    return sc.planar;
}

void CohereDecoder::lookup_embedding(int tok_id, float *dst) const {
    const size_t d_dec = size_t(vocab.dec_hidden);
    if (tok_id < 0 || size_t(tok_id) >= lm_head.rows)
        throw std::out_of_range("cohere: token id out of embedding range");
    const uint16_t key = static_cast<uint16_t>(tok_id);
    const auto it = std::lower_bound(special_embeds.ids.begin(), special_embeds.ids.end(), key);
    if (it != special_embeds.ids.end() && *it == key) {
        const size_t idx = size_t(it - special_embeds.ids.begin());
        std::copy_n(special_embeds.vecs.data() + idx * d_dec, d_dec, dst);
        return;
    }
    dequantize_row_cohere(lm_head, size_t(tok_id), dst);
}

std::vector<Word> CohereDecoder::decode(const float *enc_row, int valid_t, size_t n_samples, Language language,
                                        bool clean_mode, size_t lanes, Scratch &sc) const {
    if (!enc_row || valid_t <= 0)
        return {};

    const int n_layers = vocab.dec_layers;
    const int d_dec = vocab.dec_hidden;
    const int d_enc = vocab.enc_hidden;
    const int q_heads = vocab.dec_q_heads;
    const int kv_heads = vocab.dec_kv_heads;
    const int hd = vocab.dec_head_dim;
    const int gqa_group = q_heads / kv_heads;
    const int d_ffn = vocab.dec_ffn;
    const int n_vocab = vocab.dec_vocab;
    const float eps = vocab.rms_norm_eps;
    const float inv_sqrt_hd = 1.f / std::sqrt(float(hd));

    const auto prompt = vocab.build_prompt(language, clean_mode, true);
    const int prompt_len = int(prompt.size());
    const int max_gen = std::min(vocab.max_length - prompt_len, std::max(32, valid_t * 4));
    if (max_gen <= 0)
        return {};
    const int max_pos = prompt_len + max_gen;
    const int half_hd = hd / 2;
    const int qkv_dim = (q_heads + 2 * kv_heads) * hd;
    const int cq_dim = q_heads * hd;

    const size_t cross_score_stride = (size_t(valid_t) + 31u) & ~size_t(31u);
    reserve_buf(sc.cross_k, size_t(n_layers) * size_t(q_heads) * size_t(valid_t) * size_t(hd));
    reserve_buf(sc.cross_v, size_t(n_layers) * size_t(q_heads) * size_t(valid_t) * size_t(hd));
    reserve_buf(sc.self_k, size_t(n_layers) * size_t(kv_heads) * size_t(max_pos) * size_t(hd));
    reserve_buf(sc.self_v, size_t(n_layers) * size_t(kv_heads) * size_t(max_pos) * size_t(hd));
    reserve_buf(sc.logits, size_t(n_vocab));
    reserve_buf(sc.scores, size_t(std::max(max_pos, valid_t)));
    reserve_buf(sc.scores2, size_t(std::max(max_pos, valid_t)));
    reserve_buf(sc.cross_scores, size_t(q_heads) * cross_score_stride);
    reserve_buf(sc.gu_buf, size_t(2 * d_ffn));
    reserve_buf(sc.ffn_mid, size_t(d_ffn));
    reserve_buf(sc.q_buf, size_t(std::max({d_dec, d_enc, d_ffn})));
    reserve_buf(sc.enc_q, size_t(valid_t) * size_t(d_enc));
    reserve_buf(sc.enc_s, size_t(valid_t));
    reserve_buf(sc.kv_tmp, size_t(valid_t) * size_t(2 * q_heads * hd));
    reserve_buf(sc.cos_tab, size_t(half_hd));
    reserve_buf(sc.sin_tab, size_t(half_hd));
    reserve_buf(sc.cur_x, size_t(d_dec));
    reserve_buf(sc.norm_x, size_t(d_dec));
    reserve_buf(sc.proj_out, size_t(d_dec));
    reserve_buf(sc.attn_cat, size_t(d_dec));
    reserve_buf(sc.qkv_buf, size_t(qkv_dim));
    reserve_buf(sc.cq_buf, size_t(cq_dim));
    reserve_buf(sc.pf_x, size_t(prompt_len) * size_t(d_dec));
    reserve_buf(sc.pf_norm, size_t(prompt_len) * size_t(d_dec));
    reserve_buf(sc.pf_q, size_t(prompt_len) * size_t(std::max(d_dec, d_ffn)));
    reserve_buf(sc.pf_s, size_t(prompt_len));
    reserve_buf(sc.pf_qkv, size_t(prompt_len) * size_t(qkv_dim));
    reserve_buf(sc.pf_cq, size_t(prompt_len) * size_t(cq_dim));
    reserve_buf(sc.pf_attn, size_t(prompt_len) * size_t(d_dec));
    reserve_buf(sc.pf_proj, size_t(prompt_len) * size_t(d_dec));
    reserve_buf(sc.pf_gu, size_t(prompt_len) * size_t(2 * d_ffn));
    reserve_buf(sc.pf_ffn, size_t(prompt_len) * size_t(d_ffn));
    reserve_buf(sc.align_attn, size_t(valid_t));
    reserve_buf(sc.token_attn, size_t(max_gen) * size_t(valid_t));
    sc.history.clear();
    sc.history.reserve(size_t(max_pos));
    sc.gen_ids.clear();
    sc.gen_ids.reserve(size_t(max_gen));
    sc.gen_probs.clear();
    sc.gen_probs.reserve(size_t(max_gen));
    sc.gen_margins.clear();
    sc.gen_margins.reserve(size_t(max_gen));

    const bool has_rope_table =
        rope_cos.size() >= size_t(max_pos) * size_t(half_hd) && rope_sin.size() >= size_t(max_pos) * size_t(half_hd);
    const auto rope_for = [&](int pos, const float *&c_ptr, const float *&s_ptr) {
        if (has_rope_table) {
            c_ptr = rope_cos.data() + size_t(pos) * size_t(half_hd);
            s_ptr = rope_sin.data() + size_t(pos) * size_t(half_hd);
        } else {
            for (int j = 0; j < half_hd; ++j) {
                const float angle = float(pos) * rope_inv_freq[size_t(j)];
                sc.cos_tab[size_t(j)] = std::cos(angle);
                sc.sin_tab[size_t(j)] = std::sin(angle);
            }
            c_ptr = sc.cos_tab.data();
            s_ptr = sc.sin_tab.data();
        }
    };

    const auto run_self_attn = [&](int l, int seq_len, const float *q_ptr, float *attn_out) {
        if (gqa_group == 2) {
            for (int kh = 0; kh < kv_heads; ++kh) {
                const int qh0 = 2 * kh;
                const float *k_base =
                    sc.self_k.data() + (size_t(l) * size_t(kv_heads) + size_t(kh)) * size_t(max_pos) * size_t(hd);
                const float *v_base =
                    sc.self_v.data() + (size_t(l) * size_t(kv_heads) + size_t(kh)) * size_t(max_pos) * size_t(hd);
                attn_scores_gqa2_f32_neon(q_ptr + size_t(qh0 * hd), q_ptr + size_t((qh0 + 1) * hd), k_base, seq_len, hd,
                                          inv_sqrt_hd, sc.scores.data(), sc.scores2.data());
                softmax_inplace(sc.scores.data(), seq_len);
                softmax_inplace(sc.scores2.data(), seq_len);
                weighted_sum_rows_gqa2(sc.scores.data(), sc.scores2.data(), v_base, seq_len, hd,
                                       attn_out + size_t(qh0 * hd), attn_out + size_t((qh0 + 1) * hd));
            }
            return;
        }
        for (int qh = 0; qh < q_heads; ++qh) {
            const int kh = qh / gqa_group;
            const float *k_base =
                sc.self_k.data() + (size_t(l) * size_t(kv_heads) + size_t(kh)) * size_t(max_pos) * size_t(hd);
            const float *v_base =
                sc.self_v.data() + (size_t(l) * size_t(kv_heads) + size_t(kh)) * size_t(max_pos) * size_t(hd);
            attn_scores_f32_neon(q_ptr + size_t(qh * hd), k_base, seq_len, hd, inv_sqrt_hd, sc.scores.data());
            softmax_inplace(sc.scores.data(), seq_len);
            weighted_sum_rows(sc.scores.data(), v_base, seq_len, hd, attn_out + size_t(qh * hd));
        }
    };

    // Persistent RAII-scoped lock-free LaneTeam owned by CohereDecoder across chunks/utterances (zero globals).
    const size_t eff_lanes = std::clamp<size_t>(lanes, 1, simd::LaneTeam::max_team_lanes);
    if (!team_ || team_->lanes() != eff_lanes)
        team_ = std::make_unique<simd::LaneTeam>(eff_lanes);
    simd::LaneTeam &team = *team_;

    const auto run_cross_attn = [&](int l, bool record_align, float *cq_ptr, const float *cross_qn, float *attn_out) {
        const size_t head_stride = size_t(valid_t) * size_t(hd);
        const float16_t *ck_layer = sc.cross_k.data() + size_t(l) * size_t(q_heads) * head_stride;
        const float16_t *cv_layer = sc.cross_v.data() + size_t(l) * size_t(q_heads) * head_stride;

        const auto run_head = [&](int qh) {
            float *cq_vec = cq_ptr + size_t(qh * hd);
            rmsnorm_inplace(cq_vec, cross_qn, size_t(hd), eps);
            float *h_scores = sc.cross_scores.data() + size_t(qh) * cross_score_stride;
            attn_scores_f16_neon(cq_vec, ck_layer + size_t(qh) * head_stride, valid_t, hd, inv_sqrt_hd, h_scores);
            softmax_inplace(h_scores, valid_t);
            weighted_sum_rows_f16(h_scores, cv_layer + size_t(qh) * head_stride, valid_t, hd,
                                  attn_out + size_t(qh * hd));
        };

        if (team.lanes() > 1 && q_heads > 1 && valid_t >= 8) {
            struct CrossHeadJob {
                decltype(run_head) *fn;
                size_t n_heads;
                alignas(128) std::atomic<size_t> next_head;
                CrossHeadJob(decltype(run_head) *f, size_t n) : fn(f), n_heads(n), next_head(0) {}
            };
            CrossHeadJob job(&run_head, size_t(q_heads));
            const auto worker = [](void *ctx, size_t /*lane*/) {
                auto &j = *static_cast<CrossHeadJob *>(ctx);
                for (;;) {
                    const size_t qh = j.next_head.fetch_add(1, std::memory_order_relaxed);
                    if (qh >= j.n_heads)
                        break;
                    (*j.fn)(int(qh));
                }
            };
            team.parallel_for(std::min(size_t(q_heads), team.lanes()), worker, &job);
        } else {
            for (int qh = 0; qh < q_heads; ++qh)
                run_head(qh);
        }

        if (record_align) {
            const float inv_qh = 1.f / float(q_heads);
            for (int qh = 0; qh < q_heads; ++qh) {
                const float *h_scores = sc.cross_scores.data() + size_t(qh) * cross_score_stride;
                for (int t = 0; t < valid_t; ++t)
                    sc.align_attn[size_t(t)] += h_scores[t] * inv_qh;
            }
        }
    };

    // 1. Precompute fused cross-attention K (with cross.kn RMSNorm) & V in IEEE binary16 across [0..<valid_t] via
    // cache-blocked gemm8 and parallel per-head transpose/quantization.
    for (int t = 0; t < valid_t; ++t) {
        sc.enc_s[size_t(t)] = simd::quantize_vec(enc_row + size_t(t) * size_t(d_enc),
                                                 sc.enc_q.data() + size_t(t) * size_t(d_enc), size_t(d_enc));
    }
    const size_t kv_stride = size_t(2 * q_heads * hd);
    for (int l = 0; l < n_layers; ++l) {
        const auto &ly = layers[size_t(l)];
        gemm8_cohere(team, ly.cross_kv, sc.enc_q.data(), sc.enc_s.data(), size_t(valid_t), sc.kv_tmp.data());
        const size_t head_stride = size_t(valid_t) * size_t(hd);
        float16_t *k_layer = sc.cross_k.data() + size_t(l) * size_t(q_heads) * head_stride;
        float16_t *v_layer = sc.cross_v.data() + size_t(l) * size_t(q_heads) * head_stride;
        std::atomic<bool> kv_ok{true};
        const auto pack_head = [&](int qh) {
            float16_t *k_head = k_layer + size_t(qh) * head_stride;
            float16_t *v_head = v_layer + size_t(qh) * head_stride;
            bool ok = true;
            for (int t = 0; t < valid_t; ++t) {
                const float *row = sc.kv_tmp.data() + size_t(t) * kv_stride;
                const float *v_src = row + size_t(q_heads * hd);
                const size_t t_off = size_t(t) * size_t(hd);
                if (!rmsnorm_to_f16(row + size_t(qh * hd), ly.cross_kn.data(), size_t(hd), eps, k_head + t_off))
                    ok = false;
                if (!ane_io::to_f16(v_src + size_t(qh * hd), v_head + t_off, size_t(hd)))
                    ok = false;
            }
            if (!ok)
                kv_ok.store(false, std::memory_order_relaxed);
        };
        if (team.lanes() > 1 && q_heads > 1 && valid_t >= 8) {
            struct PackHeadJob {
                decltype(pack_head) *fn;
                size_t n_heads;
                alignas(128) std::atomic<size_t> next_head;
                PackHeadJob(decltype(pack_head) *f, size_t n) : fn(f), n_heads(n), next_head(0) {}
            };
            PackHeadJob job(&pack_head, size_t(q_heads));
            const auto worker = [](void *ctx, size_t /*lane*/) {
                auto &j = *static_cast<PackHeadJob *>(ctx);
                for (;;) {
                    const size_t qh = j.next_head.fetch_add(1, std::memory_order_relaxed);
                    if (qh >= j.n_heads)
                        break;
                    (*j.fn)(int(qh));
                }
            };
            team.parallel_for(std::min(size_t(q_heads), team.lanes()), worker, &job);
        } else {
            for (int qh = 0; qh < q_heads; ++qh)
                pack_head(qh);
        }
        if (!kv_ok.load(std::memory_order_relaxed))
            throw std::runtime_error("cohere: non-finite or out-of-range cross-attention KV");
    }

    // 2a. Batched 6-token prompt prefill: streams all decoder weights 1x instead of 6x (exact integer-identical dots).
    // On the final decoder layer (l == n_layers - 1), self-KV is still populated for all prompt positions, while
    // post-KV projections (self_attn/self_o/cross_attn/FFN) run only on the final prompt token (p == prompt_len - 1),
    // because prefix hidden states p < prompt_len - 1 have no downstream consumers (0-ULP identical).
    const int align_layer = n_layers >= 2 ? (n_layers / 2) : 0;
    for (int p = 0; p < prompt_len; ++p) {
        sc.history.push_back(prompt[size_t(p)]);
        lookup_embedding(prompt[size_t(p)], sc.pf_x.data() + size_t(p) * size_t(d_dec));
    }
    std::fill_n(sc.align_attn.data(), size_t(valid_t), 0.f);

    for (int l = 0; l < n_layers; ++l) {
        const auto &ly = layers[size_t(l)];
        const bool last_layer = (l == n_layers - 1);

        // a) Batched self-attention QKV + causal self-attention + O
        for (int p = 0; p < prompt_len; ++p) {
            sc.pf_s[size_t(p)] = rmsnorm_and_quantize(sc.pf_x.data() + size_t(p) * size_t(d_dec), ly.self_norm.data(),
                                                      size_t(d_dec), eps, sc.pf_norm.data() + size_t(p) * size_t(d_dec),
                                                      sc.pf_q.data() + size_t(p) * size_t(d_dec));
        }
        gemm8_cohere(team, ly.self_qkv, sc.pf_q.data(), sc.pf_s.data(), size_t(prompt_len), sc.pf_qkv.data());
        for (int p = 0; p < prompt_len; ++p) {
            const float *c_tab = nullptr, *s_tab = nullptr;
            rope_for(p, c_tab, s_tab);
            float *q_ptr = sc.pf_qkv.data() + size_t(p) * size_t(qkv_dim);
            float *k_ptr = q_ptr + size_t(q_heads * hd);
            const float *v_ptr = k_ptr + size_t(kv_heads * hd);
            if (!last_layer || p == prompt_len - 1) {
                for (int qh = 0; qh < q_heads; ++qh) {
                    float *qh_vec = q_ptr + size_t(qh * hd);
                    rmsnorm_inplace(qh_vec, ly.self_qn.data(), size_t(hd), eps);
                    apply_rope_1d_vec(qh_vec, c_tab, s_tab, hd);
                }
            }
            for (int kh = 0; kh < kv_heads; ++kh) {
                float *kh_vec = k_ptr + size_t(kh * hd);
                rmsnorm_inplace(kh_vec, ly.self_kn.data(), size_t(hd), eps);
                apply_rope_1d_vec(kh_vec, c_tab, s_tab, hd);
                const size_t cache_off =
                    ((size_t(l) * size_t(kv_heads) + size_t(kh)) * size_t(max_pos) + size_t(p)) * size_t(hd);
                std::copy_n(kh_vec, hd, sc.self_k.data() + cache_off);
                std::copy_n(v_ptr + size_t(kh * hd), hd, sc.self_v.data() + cache_off);
            }
        }
        if (last_layer) {
            std::copy_n(sc.pf_x.data() + size_t(prompt_len - 1) * size_t(d_dec), d_dec, sc.cur_x.data());
            const float *last_q = sc.pf_qkv.data() + size_t(prompt_len - 1) * size_t(qkv_dim);
            run_self_attn(l, prompt_len, last_q, sc.attn_cat.data());
            const float s_ao = simd::quantize_vec(sc.attn_cat.data(), sc.q_buf.data(), size_t(d_dec));
            gemv8_cohere(team, ly.self_o, sc.q_buf.data(), s_ao, sc.proj_out.data());
            add_inplace_neon(sc.cur_x.data(), sc.proj_out.data(), size_t(d_dec));

            const float s_cq =
                rmsnorm_and_quantize(sc.cur_x.data(), ly.cross_norm.data(), size_t(d_dec), eps, sc.norm_x.data(),
                                     sc.q_buf.data());
            gemv8_cohere(team, ly.cross_q, sc.q_buf.data(), s_cq, sc.cq_buf.data());
            run_cross_attn(l, l == align_layer, sc.cq_buf.data(), ly.cross_qn.data(), sc.attn_cat.data());
            const float s_co = simd::quantize_vec(sc.attn_cat.data(), sc.q_buf.data(), size_t(d_dec));
            gemv8_cohere(team, ly.cross_o, sc.q_buf.data(), s_co, sc.proj_out.data());
            add_inplace_neon(sc.cur_x.data(), sc.proj_out.data(), size_t(d_dec));

            const float s_ffn =
                rmsnorm_and_quantize(sc.cur_x.data(), ly.ffn_norm.data(), size_t(d_dec), eps, sc.norm_x.data(),
                                     sc.q_buf.data());
            gemv8_cohere(team, ly.ffn_gu, sc.q_buf.data(), s_ffn, sc.gu_buf.data());
            const float s_mid =
                swiglu_and_quantize(sc.gu_buf.data(), size_t(d_ffn), sc.ffn_mid.data(), sc.q_buf.data());
            gemv8_cohere(team, ly.ffn_down, sc.q_buf.data(), s_mid, sc.proj_out.data());
            add_inplace_neon(sc.cur_x.data(), sc.proj_out.data(), size_t(d_dec));
            break;
        }
        for (int p = 0; p < prompt_len; ++p) {
            const float *q_ptr = sc.pf_qkv.data() + size_t(p) * size_t(qkv_dim);
            float *attn_out = sc.pf_attn.data() + size_t(p) * size_t(d_dec);
            run_self_attn(l, p + 1, q_ptr, attn_out);
            sc.pf_s[size_t(p)] = simd::quantize_vec(attn_out, sc.pf_q.data() + size_t(p) * size_t(d_dec), size_t(d_dec));
        }
        gemm8_cohere(team, ly.self_o, sc.pf_q.data(), sc.pf_s.data(), size_t(prompt_len), sc.pf_proj.data());
        add_inplace_neon(sc.pf_x.data(), sc.pf_proj.data(), size_t(prompt_len) * size_t(d_dec));

        // b) Batched cross-attention Q + cross-attention + O
        for (int p = 0; p < prompt_len; ++p) {
            sc.pf_s[size_t(p)] = rmsnorm_and_quantize(sc.pf_x.data() + size_t(p) * size_t(d_dec), ly.cross_norm.data(),
                                                      size_t(d_dec), eps, sc.pf_norm.data() + size_t(p) * size_t(d_dec),
                                                      sc.pf_q.data() + size_t(p) * size_t(d_dec));
        }
        gemm8_cohere(team, ly.cross_q, sc.pf_q.data(), sc.pf_s.data(), size_t(prompt_len), sc.pf_cq.data());
        for (int p = 0; p < prompt_len; ++p) {
            float *cq_ptr = sc.pf_cq.data() + size_t(p) * size_t(cq_dim);
            float *attn_out = sc.pf_attn.data() + size_t(p) * size_t(d_dec);
            run_cross_attn(l, (p == prompt_len - 1 && l == align_layer), cq_ptr, ly.cross_qn.data(), attn_out);
            sc.pf_s[size_t(p)] = simd::quantize_vec(attn_out, sc.pf_q.data() + size_t(p) * size_t(d_dec), size_t(d_dec));
        }
        gemm8_cohere(team, ly.cross_o, sc.pf_q.data(), sc.pf_s.data(), size_t(prompt_len), sc.pf_proj.data());
        add_inplace_neon(sc.pf_x.data(), sc.pf_proj.data(), size_t(prompt_len) * size_t(d_dec));

        // c) Batched SwiGLU FFN
        for (int p = 0; p < prompt_len; ++p) {
            sc.pf_s[size_t(p)] = rmsnorm_and_quantize(sc.pf_x.data() + size_t(p) * size_t(d_dec), ly.ffn_norm.data(),
                                                      size_t(d_dec), eps, sc.pf_norm.data() + size_t(p) * size_t(d_dec),
                                                      sc.pf_q.data() + size_t(p) * size_t(d_dec));
        }
        gemm8_cohere(team, ly.ffn_gu, sc.pf_q.data(), sc.pf_s.data(), size_t(prompt_len), sc.pf_gu.data());
        for (int p = 0; p < prompt_len; ++p) {
            sc.pf_s[size_t(p)] =
                swiglu_and_quantize(sc.pf_gu.data() + size_t(p) * size_t(2 * d_ffn), size_t(d_ffn),
                                    sc.pf_ffn.data() + size_t(p) * size_t(d_ffn),
                                    sc.pf_q.data() + size_t(p) * size_t(d_ffn));
        }
        gemm8_cohere(team, ly.ffn_down, sc.pf_q.data(), sc.pf_s.data(), size_t(prompt_len), sc.pf_proj.data());
        add_inplace_neon(sc.pf_x.data(), sc.pf_proj.data(), size_t(prompt_len) * size_t(d_dec));
    }

    // 2b. Autoregressive greedy decode (pos = prompt_len - 1 emits the first generated token from prefill state;
    // running up to max_pos - 2 yields at most max_gen steps so step < max_gen always holds for sc.token_attn).
    for (int pos = prompt_len - 1; pos < max_pos - 1; ++pos) {
        if (pos >= prompt_len) {
            const int tok_id = sc.history[size_t(pos)];
            lookup_embedding(tok_id, sc.cur_x.data());

            const float *c_tab = nullptr, *s_tab = nullptr;
            rope_for(pos, c_tab, s_tab);
            std::fill_n(sc.align_attn.data(), size_t(valid_t), 0.f);

            for (int l = 0; l < n_layers; ++l) {
                const auto &ly = layers[size_t(l)];

                // a) Self-attention (GQA 8Q / 4KV + QK RMSNorm + 1D RoPE)
                const float s_self =
                    rmsnorm_and_quantize(sc.cur_x.data(), ly.self_norm.data(), size_t(d_dec), eps, sc.norm_x.data(),
                                         sc.q_buf.data());
                gemv8_cohere(team, ly.self_qkv, sc.q_buf.data(), s_self, sc.qkv_buf.data());

                float *q_ptr = sc.qkv_buf.data();
                float *k_ptr = sc.qkv_buf.data() + size_t(q_heads * hd);
                const float *v_ptr = k_ptr + size_t(kv_heads * hd);

                for (int qh = 0; qh < q_heads; ++qh) {
                    float *qh_vec = q_ptr + size_t(qh * hd);
                    rmsnorm_inplace(qh_vec, ly.self_qn.data(), size_t(hd), eps);
                    apply_rope_1d_vec(qh_vec, c_tab, s_tab, hd);
                }
                for (int kh = 0; kh < kv_heads; ++kh) {
                    float *kh_vec = k_ptr + size_t(kh * hd);
                    rmsnorm_inplace(kh_vec, ly.self_kn.data(), size_t(hd), eps);
                    apply_rope_1d_vec(kh_vec, c_tab, s_tab, hd);
                    const size_t cache_off =
                        ((size_t(l) * size_t(kv_heads) + size_t(kh)) * size_t(max_pos) + size_t(pos)) * size_t(hd);
                    std::copy_n(kh_vec, hd, sc.self_k.data() + cache_off);
                    std::copy_n(v_ptr + size_t(kh * hd), hd, sc.self_v.data() + cache_off);
                }

                run_self_attn(l, pos + 1, q_ptr, sc.attn_cat.data());

                const float s_ao = simd::quantize_vec(sc.attn_cat.data(), sc.q_buf.data(), size_t(d_dec));
                gemv8_cohere(team, ly.self_o, sc.q_buf.data(), s_ao, sc.proj_out.data());
                add_inplace_neon(sc.cur_x.data(), sc.proj_out.data(), size_t(d_dec));

                // b) Cross-attention (8Q / 8KV + QK RMSNorm, no RoPE)
                const float s_cq =
                    rmsnorm_and_quantize(sc.cur_x.data(), ly.cross_norm.data(), size_t(d_dec), eps, sc.norm_x.data(),
                                         sc.q_buf.data());
                gemv8_cohere(team, ly.cross_q, sc.q_buf.data(), s_cq, sc.cq_buf.data());

                run_cross_attn(l, l == align_layer, sc.cq_buf.data(), ly.cross_qn.data(), sc.attn_cat.data());

                const float s_co = simd::quantize_vec(sc.attn_cat.data(), sc.q_buf.data(), size_t(d_dec));
                gemv8_cohere(team, ly.cross_o, sc.q_buf.data(), s_co, sc.proj_out.data());
                add_inplace_neon(sc.cur_x.data(), sc.proj_out.data(), size_t(d_dec));

                // c) SwiGLU FFN
                const float s_ffn =
                    rmsnorm_and_quantize(sc.cur_x.data(), ly.ffn_norm.data(), size_t(d_dec), eps, sc.norm_x.data(),
                                         sc.q_buf.data());
                gemv8_cohere(team, ly.ffn_gu, sc.q_buf.data(), s_ffn, sc.gu_buf.data());
                const float s_mid =
                    swiglu_and_quantize(sc.gu_buf.data(), size_t(d_ffn), sc.ffn_mid.data(), sc.q_buf.data());
                gemv8_cohere(team, ly.ffn_down, sc.q_buf.data(), s_mid, sc.proj_out.data());
                add_inplace_neon(sc.cur_x.data(), sc.proj_out.data(), size_t(d_dec));
            }
        }

        const float s_out =
            rmsnorm_and_quantize(sc.cur_x.data(), final_norm.data(), size_t(d_dec), eps, sc.norm_x.data(),
                                 sc.q_buf.data());
        gemv8_cohere(team, lm_head, sc.q_buf.data(), s_out, sc.logits.data());

        const LogitSummary ls = summarize_logits_neon(sc.logits.data(), n_vocab);
        if (!std::isfinite(ls.best_logit))
            throw std::runtime_error("cohere: non-finite decoder logits");
        if (ls.best_id == vocab.eos_id || ls.best_id == vocab.nospeech_id)
            break;

        const float p1 = ls.z_sum > 0.0 ? float(1.0 / ls.z_sum) : 1.f;
        const float p2 = ls.z_sum > 0.0 ? float(double(std::exp(ls.second_logit - ls.best_logit)) / ls.z_sum) : 0.f;

        const size_t step = sc.gen_ids.size();
        std::copy_n(sc.align_attn.data(), size_t(valid_t), sc.token_attn.data() + step * size_t(valid_t));
        sc.gen_ids.push_back(ls.best_id);
        sc.gen_probs.push_back(std::clamp(p1, 0.f, 1.f));
        sc.gen_margins.push_back(std::clamp(p1 - p2, 0.f, 1.f));
        sc.history.push_back(ls.best_id);

        // Guard against degenerate periodic repetition loops (periods 1..8) within generated tokens.
        const size_t g_sz = sc.gen_ids.size();
        bool rep_loop = false;
        for (size_t p = 1; p <= 8; ++p) {
            const size_t reps = p <= 4 ? 4 : 3;
            const size_t span = reps * p;
            if (g_sz < span)
                continue;
            const size_t cmp = (reps - 1) * p;
            bool match = true;
            for (size_t off = 0; off < cmp; ++off) {
                if (sc.gen_ids[g_sz - 1 - off] != sc.gen_ids[g_sz - 1 - p - off]) {
                    match = false;
                    break;
                }
            }
            if (match) {
                const size_t trimmed = g_sz - cmp;
                sc.gen_ids.resize(trimmed);
                sc.gen_probs.resize(trimmed);
                sc.gen_margins.resize(trimmed);
                rep_loop = true;
                break;
            }
        }
        if (rep_loop)
            break;
    }

    // 3. Group decoded bytes into whitespace-delimited words, referencing onset/last cross-attention by step index.
    struct RawWord {
        std::string text;
        double log_prob_sum = 0.0;
        size_t n_toks = 0;
        float min_margin = 1.f;
        int onset_step = -1;
        int last_step = -1;
    };
    std::vector<RawWord> raw_words;
    RawWord cur_word{};
    bool in_word = false;

    const auto flush_cur = [&]() {
        if (in_word && !cur_word.text.empty()) {
            raw_words.push_back(std::move(cur_word));
        }
        cur_word = RawWord{};
        in_word = false;
    };

    for (size_t step = 0; step < sc.gen_ids.size(); ++step) {
        const int gid = sc.gen_ids[step];
        if (gid < 0 || gid >= n_vocab || vocab.is_special[size_t(gid)])
            continue;
        const float gprob = sc.gen_probs[step];
        const float gmargin = sc.gen_margins[step];
        const std::string &bytes = vocab.decoded_bytes[size_t(gid)];
        bool tok_recorded = false;
        for (char ch : bytes) {
            if (ch == ' ' || ch == char(9) || ch == char(10) || ch == char(13)) {
                flush_cur();
            } else {
                if (!in_word) {
                    in_word = true;
                    cur_word.onset_step = int(step);
                }
                cur_word.last_step = int(step);
                cur_word.text += ch;
                if (!tok_recorded) {
                    cur_word.log_prob_sum += std::log(double(std::max(gprob, 1e-6f)));
                    cur_word.n_toks += 1;
                    cur_word.min_margin = std::min(cur_word.min_margin, gmargin);
                    tok_recorded = true;
                }
            }
        }
    }
    flush_cur();

    if (raw_words.empty())
        return {};

    // 4. Monotonic Viterbi DP over L2 word-onset cross-attention (excluding trailing silent sink frame valid_t - 1).
    const size_t w_cnt = raw_words.size();
    const int f_cap = valid_t > 2 ? (valid_t - 1) : valid_t;
    sc.dp.assign(w_cnt * size_t(f_cap), -1e30);
    sc.back.assign(w_cnt * size_t(f_cap), 0);

    const auto onset_at = [&](size_t wi, int f) -> float {
        const int st_idx = raw_words[wi].onset_step;
        if (st_idx < 0 || size_t(st_idx) >= sc.gen_ids.size() || f < 0 || f >= valid_t)
            return 0.f;
        return sc.token_attn[size_t(st_idx) * size_t(valid_t) + size_t(f)];
    };

    for (int f = 0; f < f_cap; ++f) {
        sc.dp[size_t(f)] = std::log(double(std::max(onset_at(0, f), 1e-9f)));
    }
    for (size_t wi = 1; wi < w_cnt; ++wi) {
        double best_prev = -1e30;
        int best_prev_f = 0;
        for (int f = 0; f < f_cap; ++f) {
            const double prev_v = sc.dp[(wi - 1) * size_t(f_cap) + size_t(f)];
            if (prev_v > best_prev) {
                best_prev = prev_v;
                best_prev_f = f;
            }
            sc.dp[wi * size_t(f_cap) + size_t(f)] = best_prev + std::log(double(std::max(onset_at(wi, f), 1e-9f)));
            sc.back[wi * size_t(f_cap) + size_t(f)] = best_prev_f;
        }
    }

    sc.onset_f.assign(w_cnt, 0);
    int best_last_f = 0;
    double best_last_v = sc.dp[(w_cnt - 1) * size_t(f_cap)];
    for (int f = 1; f < f_cap; ++f) {
        const double v = sc.dp[(w_cnt - 1) * size_t(f_cap) + size_t(f)];
        if (v > best_last_v) {
            best_last_v = v;
            best_last_f = f;
        }
    }
    sc.onset_f[w_cnt - 1] = best_last_f;
    for (size_t wi = w_cnt - 1; wi > 0; --wi) {
        sc.onset_f[wi - 1] = sc.back[wi * size_t(f_cap) + size_t(sc.onset_f[wi])];
    }

    std::vector<Word> words;
    words.reserve(w_cnt);
    for (size_t wi = 0; wi < w_cnt; ++wi) {
        const auto &rw = raw_words[wi];
        const float conf =
            rw.n_toks > 0 ? float(std::exp(rw.log_prob_sum / double(rw.n_toks))) : 1.f;
        const size_t start_s = std::min(n_samples, size_t(std::max(0, sc.onset_f[wi])) * frame_samples);
        size_t end_s = n_samples;
        if (wi + 1 < w_cnt) {
            const size_t next_s = std::min(n_samples, size_t(std::max(sc.onset_f[wi], sc.onset_f[wi + 1])) * frame_samples);
            end_s = std::max(std::min(n_samples, start_s + frame_samples / 2), next_s);
        } else {
            int peak_f = std::max(0, sc.onset_f[wi]);
            if (rw.last_step >= 0 && size_t(rw.last_step) < sc.gen_ids.size() && peak_f < f_cap) {
                const float *attn = sc.token_attn.data() + size_t(rw.last_step) * size_t(valid_t);
                float best_a = attn[size_t(peak_f)];
                for (int f = peak_f + 1; f < f_cap; ++f) {
                    if (attn[size_t(f)] > best_a) {
                        best_a = attn[size_t(f)];
                        peak_f = f;
                    }
                }
            }
            const size_t peak_end = std::min(n_samples, size_t(peak_f + 2) * frame_samples);
            const size_t span_frames = std::max<size_t>(2, std::min<size_t>(6, rw.n_toks + 1));
            const size_t fallback_end = std::min(n_samples, start_s + span_frames * frame_samples);
            end_s = std::max({peak_end, fallback_end, std::min(n_samples, start_s + frame_samples / 2)});
        }
        words.push_back(Word{rw.text, start_s, end_s, std::clamp(conf, 0.f, 1.f), std::clamp(rw.min_margin, 0.f, 1.f)});
    }
    return words;
}

size_t CohereDecoder::quantized_weight_bytes() const {
    const auto m8_bytes = [](const CohereMatrix8 &m) -> size_t {
        size_t bytes = 0;
        if (m.weights())
            bytes += m.rows * m.cols * sizeof(int8_t);
        if (m.scales())
            bytes += m.rows * sizeof(float);
        return bytes;
    };
    size_t total = m8_bytes(lm_head);
    for (const auto &ly : layers) {
        total += m8_bytes(ly.self_qkv) + m8_bytes(ly.self_o);
        total += m8_bytes(ly.cross_q) + m8_bytes(ly.cross_kv) + m8_bytes(ly.cross_o);
        total += m8_bytes(ly.ffn_gu) + m8_bytes(ly.ffn_down);
    }
    return total;
}

size_t CohereDecoder::total_weight_bytes() const {
    size_t total = quantized_weight_bytes();
    total += special_embeds.ids.size() * sizeof(uint16_t) + special_embeds.vecs.size() * sizeof(float);
    total += final_norm.size() * sizeof(float) + rope_inv_freq.size() * sizeof(float);
    total += (rope_cos.size() + rope_sin.size()) * sizeof(float);
    for (const auto &ly : layers) {
        total += (ly.self_norm.size() + ly.self_qn.size() + ly.self_kn.size() + ly.cross_norm.size() +
                  ly.cross_qn.size() + ly.cross_kn.size() + ly.ffn_norm.size()) *
                 sizeof(float);
    }
    return total;
}

size_t CohereDecoder::heap_weight_bytes() const {
    const auto m8_heap = [](const CohereMatrix8 &m) -> size_t {
        return m.owned_w.size() * sizeof(int8_t) + m.scale.size() * sizeof(float) + m.bias.size() * sizeof(float);
    };
    size_t total = m8_heap(lm_head);
    for (const auto &ly : layers) {
        total += m8_heap(ly.self_qkv) + m8_heap(ly.self_o);
        total += m8_heap(ly.cross_q) + m8_heap(ly.cross_kv) + m8_heap(ly.cross_o);
        total += m8_heap(ly.ffn_gu) + m8_heap(ly.ffn_down);
        total += (ly.self_norm.size() + ly.self_qn.size() + ly.self_kn.size() + ly.cross_norm.size() +
                  ly.cross_qn.size() + ly.cross_kn.size() + ly.ffn_norm.size()) *
                 sizeof(float);
    }
    total += special_embeds.ids.size() * sizeof(uint16_t) + special_embeds.vecs.size() * sizeof(float);
    total += final_norm.size() * sizeof(float) + rope_inv_freq.size() * sizeof(float);
    total += (rope_cos.size() + rope_sin.size()) * sizeof(float);
    return total;
}

CohereCpuHead load_cohere_cpu_head(const std::string &safetensors_path, CohereVocab vocab) {
    const int d_dec = vocab.dec_hidden;
    const int d_enc = vocab.enc_hidden;
    const int qh = vocab.dec_q_heads;
    const int kvh = vocab.dec_kv_heads;
    const int hd = vocab.dec_head_dim;
    const int ffn = vocab.dec_ffn;
    const int n_voc = vocab.dec_vocab;

    if (d_dec <= 0 || d_dec % 16 != 0 || d_enc <= 0 || d_enc % 16 != 0 || ffn <= 0 || ffn % 16 != 0)
        throw std::runtime_error("cohere: dec_hidden, enc_hidden, and dec_ffn must be positive multiples of 16");
    if (qh <= 0 || kvh <= 0 || hd <= 0 || hd % 2 != 0 || qh % kvh != 0 || int64_t(qh) * int64_t(hd) != int64_t(d_dec))
        throw std::runtime_error("cohere: invalid decoder head geometry (require qh % kvh == 0, qh * hd == d_dec)");
    if (vocab.dec_layers <= 0 || n_voc <= 0)
        throw std::runtime_error("cohere: dec_layers and dec_vocab must be positive");

    auto mapped = std::make_shared<MappedFile>(safetensors_path);
    MappedSafetensors st(safetensors_path, mapped);

    auto fb = st.take_f32("mel.filters", {mels, bins});
    const auto win400 = st.take_f32("mel.window", {win_length});
    CohereMelFrontend mel(std::move(fb), win400);

    CohereSubsampling sub{};
    sub.enc_hidden = vocab.enc_hidden;
    {
        const auto w0 = st.take_f32("sub.conv0.w", {sub_channels, 1, 3, 3});
        const auto b0 = st.take_f32("sub.conv0.b", {sub_channels});
        sub.c0_wb.resize(size_t(sub_channels) * size_t(conv0_taps));
        for (int c = 0; c < sub_channels; ++c) {
            std::copy_n(w0.data() + size_t(c) * 9, 9, sub.c0_wb.data() + size_t(c) * size_t(conv0_taps));
            sub.c0_wb[size_t(c) * size_t(conv0_taps) + 9] = b0[size_t(c)];
        }
    }
    sub.dw1_w = st.take_f32("sub.dw1.w", {sub_channels, 1, 3, 3});
    sub.dw1_b = st.take_f32("sub.dw1.b", {sub_channels});
    sub.pw1_w = st.take_f32("sub.pw1.w", {sub_channels, sub_channels});
    sub.pw1_b = st.take_f32("sub.pw1.b", {sub_channels});
    sub.dw2_w = st.take_f32("sub.dw2.w", {sub_channels, 1, 3, 3});
    sub.dw2_b = st.take_f32("sub.dw2.b", {sub_channels});
    sub.pw2_w = st.take_f32("sub.pw2.w", {sub_channels, sub_channels});
    sub.pw2_b = st.take_f32("sub.pw2.b", {sub_channels});
    if (st.dtype_of("sub.out.w") == "F16") {
        sub.out_w_f16_ptr = st.take_f16_view("sub.out.w", {vocab.enc_hidden, feat_dim}, sub.out_w_f16);
        if (sub.out_w_f16_ptr != nullptr)
            sub.mapped_file = mapped;
    } else {
        sub.out_w = st.take_f32("sub.out.w", {vocab.enc_hidden, feat_dim});
    }
    sub.out_b = st.take_f32("sub.out.b", {vocab.enc_hidden});

    CohereDecoder dec{};

    // Supports both v2 zero-copy mmap Matrix8 (I8 + F32 scales + FP32 special override table, 0 dirty heap copy)
    // and legacy v1 F16 bundles; both schemas enforce strict st.check_consumed().
    const bool is_v2 = st.contains("dec.lm_head.q");
    if (is_v2)
        dec.mapped_file = mapped;
    const auto take_matrix8 = [&](const std::string &base, int rows, int cols) -> CohereMatrix8 {
        if (rows <= 0 || cols <= 0 || cols % 16 != 0)
            throw std::runtime_error("cohere: invalid Matrix8 shape for " + base);
        if (is_v2) {
            CohereMatrix8 m{};
            m.rows = size_t(rows);
            m.cols = size_t(cols);
            m.w_ptr = st.take_i8_view(base + ".q", {rows, cols});
            m.scale_ptr = st.take_f32_scale_view(base + ".scale", {rows}, m.scale);
            return m;
        }
        const auto w = st.take_f32(base + ".w", {rows, cols});
        return CohereMatrix8(simd::quantize_matrix(w.data(), nullptr, size_t(rows), size_t(cols)));
    };

    if (is_v2) {
        dec.lm_head = take_matrix8("dec.lm_head", n_voc, d_dec);
        const auto &id_shape = st.shape_of("dec.embed_special.ids");
        if (id_shape.size() != 1 || id_shape[0] <= 0 || id_shape[0] > 256)
            throw std::runtime_error("cohere: invalid dec.embed_special.ids shape");
        const int64_t n_spec = id_shape[0];
        dec.special_embeds.ids = st.take_u16("dec.embed_special.ids", {n_spec});
        dec.special_embeds.vecs = st.take_f32("dec.embed_special.vecs", {n_spec, d_dec});
        for (size_t i = 0; i < dec.special_embeds.ids.size(); ++i) {
            if (int(dec.special_embeds.ids[i]) >= n_voc)
                throw std::runtime_error("cohere: special embed token id out of range");
            if (i > 0 && dec.special_embeds.ids[i] <= dec.special_embeds.ids[i - 1])
                throw std::runtime_error("cohere: dec.embed_special.ids must be strictly sorted");
        }
    } else {
        const auto emb_f32 = st.take_f32("dec.embed", {n_voc, d_dec});
        dec.lm_head = CohereMatrix8(simd::quantize_matrix(emb_f32.data(), nullptr, size_t(n_voc), size_t(d_dec)));
        std::vector<uint16_t> sp_ids;
        sp_ids.reserve(vocab.control_ids.size());
        for (const auto &[tok, tid] : vocab.control_ids) {
            (void)tok;
            if (tid >= 0 && tid < n_voc)
                sp_ids.push_back(static_cast<uint16_t>(tid));
        }
        std::sort(sp_ids.begin(), sp_ids.end());
        sp_ids.erase(std::unique(sp_ids.begin(), sp_ids.end()), sp_ids.end());
        dec.special_embeds.ids = std::move(sp_ids);
        dec.special_embeds.vecs.resize(dec.special_embeds.ids.size() * size_t(d_dec));
        for (size_t i = 0; i < dec.special_embeds.ids.size(); ++i) {
            const size_t tid = dec.special_embeds.ids[i];
            std::copy_n(emb_f32.data() + tid * size_t(d_dec), size_t(d_dec),
                        dec.special_embeds.vecs.data() + i * size_t(d_dec));
        }
    }
    dec.final_norm = st.take_f32("dec.final_norm", {d_dec});

    dec.layers.resize(size_t(vocab.dec_layers));
    for (int l = 0; l < vocab.dec_layers; ++l) {
        const std::string p = "dec." + std::to_string(l) + ".";
        auto &ly = dec.layers[size_t(l)];

        ly.self_norm = st.take_f32(p + "self_norm", {d_dec});
        ly.self_qkv = take_matrix8(p + "self.qkv", (qh + 2 * kvh) * hd, d_dec);
        ly.self_o = take_matrix8(p + "self.o", d_dec, qh * hd);
        ly.self_qn = st.take_f32(p + "self.qn", {hd});
        ly.self_kn = st.take_f32(p + "self.kn", {hd});

        ly.cross_norm = st.take_f32(p + "cross_norm", {d_dec});
        ly.cross_q = take_matrix8(p + "cross.q", qh * hd, d_dec);
        ly.cross_kv = take_matrix8(p + "cross.kv", 2 * qh * hd, d_enc);
        ly.cross_o = take_matrix8(p + "cross.o", d_dec, qh * hd);
        ly.cross_qn = st.take_f32(p + "cross.qn", {hd});
        ly.cross_kn = st.take_f32(p + "cross.kn", {hd});

        ly.ffn_norm = st.take_f32(p + "ffn_norm", {d_dec});
        ly.ffn_gu = take_matrix8(p + "ffn.gu", 2 * ffn, d_dec);
        ly.ffn_down = take_matrix8(p + "ffn.down", d_dec, ffn);
    }
    st.check_consumed();

    const int half_hd = hd / 2;
    dec.rope_inv_freq.resize(size_t(half_hd));
    for (int j = 0; j < half_hd; ++j) {
        dec.rope_inv_freq[size_t(j)] = float(1.0 / std::pow(double(vocab.rope_theta), double(2 * j) / double(hd)));
    }
    const int max_len = std::max(1, vocab.max_length);
    dec.rope_cos.resize(size_t(max_len) * size_t(half_hd));
    dec.rope_sin.resize(size_t(max_len) * size_t(half_hd));
    for (int p = 0; p < max_len; ++p) {
        float *c_row = dec.rope_cos.data() + size_t(p) * size_t(half_hd);
        float *s_row = dec.rope_sin.data() + size_t(p) * size_t(half_hd);
        for (int j = 0; j < half_hd; ++j) {
            const float angle = float(p) * dec.rope_inv_freq[size_t(j)];
            c_row[j] = std::cos(angle);
            s_row[j] = std::sin(angle);
        }
    }
    dec.vocab = std::move(vocab);
    std::shared_ptr<const MappedFile> head_map = (sub.mapped_file || dec.mapped_file) ? std::move(mapped) : nullptr;
    return CohereCpuHead{std::move(head_map), std::move(mel), std::move(sub), std::move(dec)};
}

CohereBackend::CohereBackend(CohereCpuHead &&head)
    : mel_(std::move(head.mel)), sub_(std::move(head.sub)), decoder_(std::move(head.decoder)),
      lanes_(simd::perf_lanes()) {}

void CohereBackend::set_active_languages(LanguageMask mask) {
    active_languages_ = mask.empty() ? LanguageMask::all_supported() : mask;
}

PieceWords CohereBackend::transcribe_words(const float *samples, size_t n, Language language,
                                           std::optional<size_t> /*resume_at*/) {
    PieceWords out;
    if (!samples || n < size_t(2 * hop))
        return out;
    const float *enc_out = nullptr;
    int valid_t = 0;
    {
        // sub_scratch_ and dec_scratch_ have strictly disjoint lifetimes; share the two largest float arenas
        // (sub.a <-> dec.self_k and sub.block <-> dec.self_v) via O(1) std::swap with zero UB and zero extra RAM.
        struct ScratchShareGuard {
            std::vector<float> &a, &blk, &sk, &sv;
            ScratchShareGuard(std::vector<float> &a_, std::vector<float> &blk_, std::vector<float> &sk_,
                              std::vector<float> &sv_) noexcept
                : a(a_), blk(blk_), sk(sk_), sv(sv_) {
                std::swap(a, sk);
                std::swap(blk, sv);
            }
            ~ScratchShareGuard() noexcept {
                std::swap(a, sk);
                std::swap(blk, sv);
            }
            ScratchShareGuard(const ScratchShareGuard &) = delete;
            ScratchShareGuard &operator=(const ScratchShareGuard &) = delete;
        } share(sub_scratch_.a, sub_scratch_.block, dec_scratch_.self_k, dec_scratch_.self_v);
        valid_t = encode_piece(samples, n, enc_out);
    }
    if (valid_t <= 0 || !enc_out)
        return out;

    Language eff_lang = language;
    if (eff_lang == Language::detect) {
        if (const auto single = active_languages_.single_language())
            eff_lang = *single;
    }

    const auto t_dec0 = Clock::now();
    out.words = decoder_.decode(enc_out, valid_t, n, eff_lang, clean_mode_, lanes_, dec_scratch_);
    timing_.decoder_ms += ms_since(t_dec0);
    return out;
}

std::string CohereBackend::transcribe(const float *samples, size_t n, Language language) {
    const auto pw = transcribe_words(samples, n, language, std::nullopt);
    std::string text;
    for (const auto &w : pw.words) {
        if (!text.empty())
            text += ' ';
        text += w.text;
    }
    return text;
}

} // namespace dictate::cohere
