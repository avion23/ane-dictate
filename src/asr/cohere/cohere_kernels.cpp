#include "asr/cohere/cohere_kernels.hpp"
#include "ane/fp16.hpp"
#include "asr/int8_gemv.hpp"

#include <algorithm>
#include <arm_neon.h>
#include <array>
#include <cassert>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace dictate::cohere_detail {

// --- NEON Activations, RMSNorm, RoPE & Attention Microkernels ---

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
    return vbslq_f32(vcltq_f32(x, vmin), vz, res);
}

inline float fast_silu_scalar(float x) {
    if (x < -87.f)
        return 0.f;
    return x / (1.f + std::exp(std::clamp(-x, -87.f, 87.f)));
}

template <bool AddBias> void silu_apply_inplace(float *buf, size_t len, float bias = 0.f) {
    const float32x4_t vb = vdupq_n_f32(bias);
    const auto load_x = [&](const float *p) noexcept {
        const float32x4_t v = vld1q_f32(p);
        if constexpr (AddBias)
            return vaddq_f32(v, vb);
        else
            return v;
    };
    size_t i = 0;
    for (; i + 16 <= len; i += 16) {
        vst1q_f32(buf + i, fast_silu_f32x4(load_x(buf + i)));
        vst1q_f32(buf + i + 4, fast_silu_f32x4(load_x(buf + i + 4)));
        vst1q_f32(buf + i + 8, fast_silu_f32x4(load_x(buf + i + 8)));
        vst1q_f32(buf + i + 12, fast_silu_f32x4(load_x(buf + i + 12)));
    }
    for (; i + 4 <= len; i += 4)
        vst1q_f32(buf + i, fast_silu_f32x4(load_x(buf + i)));
    for (; i < len; ++i)
        buf[i] = fast_silu_scalar(AddBias ? (buf[i] + bias) : buf[i]);
}

double sum_sq_f64_neon(const float *x, size_t dim) noexcept {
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

inline float inv_rms_f64_neon(const float *x, size_t dim, float eps) noexcept {
    return float(1.0 / std::sqrt(sum_sq_f64_neon(x, dim) / double(dim) + double(eps)));
}

// Single-pass fused residual add (x[i] += delta[i]) + exact FP64 sum-of-squares (0-ULP identical to add_inplace_neon +
// sum_sq_f64_neon, eliminating an entire read/write pass over x before RMSNorm).
double add_and_sum_sq_f64_neon(float *x, const float *delta, size_t dim) noexcept {
    float64x2_t s0 = vdupq_n_f64(0.0), s1 = vdupq_n_f64(0.0);
    float64x2_t s2 = vdupq_n_f64(0.0), s3 = vdupq_n_f64(0.0);
    size_t i = 0;
    for (; i + 8 <= dim; i += 8) {
        const float32x4_t v0 = vaddq_f32(vld1q_f32(x + i), vld1q_f32(delta + i));
        const float32x4_t v1 = vaddq_f32(vld1q_f32(x + i + 4), vld1q_f32(delta + i + 4));
        vst1q_f32(x + i, v0);
        vst1q_f32(x + i + 4, v1);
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
        const float s = x[i] + delta[i];
        x[i] = s;
        const double v = double(s);
        sum += v * v;
    }
    return sum;
}

void rmsnorm_inplace(float *x, const float *w, size_t dim, float eps) noexcept {
    const float inv_rms = inv_rms_f64_neon(x, dim, eps);
    const float32x4_t vinv = vdupq_n_f32(inv_rms);
    size_t i = 0;
    for (; i + 16 <= dim; i += 16) {
        vst1q_f32(x + i, vmulq_f32(vmulq_f32(vld1q_f32(x + i), vinv), vld1q_f32(w + i)));
        vst1q_f32(x + i + 4, vmulq_f32(vmulq_f32(vld1q_f32(x + i + 4), vinv), vld1q_f32(w + i + 4)));
        vst1q_f32(x + i + 8, vmulq_f32(vmulq_f32(vld1q_f32(x + i + 8), vinv), vld1q_f32(w + i + 8)));
        vst1q_f32(x + i + 12, vmulq_f32(vmulq_f32(vld1q_f32(x + i + 12), vinv), vld1q_f32(w + i + 12)));
    }
    for (; i + 4 <= dim; i += 4)
        vst1q_f32(x + i, vmulq_f32(vmulq_f32(vld1q_f32(x + i), vinv), vld1q_f32(w + i)));
    for (; i < dim; ++i)
        x[i] = x[i] * inv_rms * w[i];
}

// Fuses FP64-variance RMSNorm and NEON binary16 conversion with strict Inf/NaN/FP16-overflow detection.
bool rmsnorm_to_f16(const float *x, const float *w, size_t dim, float eps, float16_t *out) noexcept {
    const float inv_rms = inv_rms_f64_neon(x, dim, eps);
    const float32x4_t vinv = vdupq_n_f32(inv_rms);
    const uint32x4_t abs_mask = vdupq_n_u32(ane_io::f32_abs_mask);
    const uint32x4_t limit = vdupq_n_u32(ane_io::f32_f16_overflow_bits);
    uint32x4_t any_bad0 = vdupq_n_u32(0), any_bad1 = vdupq_n_u32(0);
    size_t i = 0;
    for (; i + 16 <= dim; i += 16) {
        const float32x4_t y0 = vmulq_f32(vmulq_f32(vld1q_f32(x + i), vinv), vld1q_f32(w + i));
        const float32x4_t y1 = vmulq_f32(vmulq_f32(vld1q_f32(x + i + 4), vinv), vld1q_f32(w + i + 4));
        const float32x4_t y2 = vmulq_f32(vmulq_f32(vld1q_f32(x + i + 8), vinv), vld1q_f32(w + i + 8));
        const float32x4_t y3 = vmulq_f32(vmulq_f32(vld1q_f32(x + i + 12), vinv), vld1q_f32(w + i + 12));
        any_bad0 = vorrq_u32(any_bad0, vcgeq_u32(vandq_u32(vreinterpretq_u32_f32(y0), abs_mask), limit));
        any_bad1 = vorrq_u32(any_bad1, vcgeq_u32(vandq_u32(vreinterpretq_u32_f32(y1), abs_mask), limit));
        any_bad0 = vorrq_u32(any_bad0, vcgeq_u32(vandq_u32(vreinterpretq_u32_f32(y2), abs_mask), limit));
        any_bad1 = vorrq_u32(any_bad1, vcgeq_u32(vandq_u32(vreinterpretq_u32_f32(y3), abs_mask), limit));
        vst1q_f16(out + i, vcombine_f16(vcvt_f16_f32(y0), vcvt_f16_f32(y1)));
        vst1q_f16(out + i + 8, vcombine_f16(vcvt_f16_f32(y2), vcvt_f16_f32(y3)));
    }
    uint32x4_t any_bad = vorrq_u32(any_bad0, any_bad1);
    for (; i + 8 <= dim; i += 8) {
        const float32x4_t y0 = vmulq_f32(vmulq_f32(vld1q_f32(x + i), vinv), vld1q_f32(w + i));
        const float32x4_t y1 = vmulq_f32(vmulq_f32(vld1q_f32(x + i + 4), vinv), vld1q_f32(w + i + 4));
        any_bad = vorrq_u32(any_bad, vcgeq_u32(vandq_u32(vreinterpretq_u32_f32(y0), abs_mask), limit));
        any_bad = vorrq_u32(any_bad, vcgeq_u32(vandq_u32(vreinterpretq_u32_f32(y1), abs_mask), limit));
        vst1q_f16(out + i, vcombine_f16(vcvt_f16_f32(y0), vcvt_f16_f32(y1)));
    }
    bool ok = vmaxvq_u32(any_bad) == 0u;
    for (; i < dim; ++i) {
        const float y = x[i] * inv_rms * w[i];
        uint32_t ybits = 0;
        std::memcpy(&ybits, &y, sizeof ybits);
        if (!ane_io::f32_bits_fit_f16(ybits))
            ok = false;
        out[i] = static_cast<float16_t>(y);
    }
    return ok;
}

float quantize_with_peak_neon(const float *x, int8_t *q, size_t n, float peak) {
    if (!std::isfinite(peak))
        throw std::runtime_error("cohere: non-finite activation during quantization");
    return simd::quantize_finite_with_peak(x, q, n, peak);
}

// Single-pass register-resident peak + INT8 quantization (and optional Q4_b64 x_bias8 sum) for a full 64-element block.
inline float quantize_block64_regs(const float32x4_t (&y)[16], int8_t *q_out, int32_t *bias8_out = nullptr) {
    const float32x4_t m0 = vmaxq_f32(vmaxq_f32(vabsq_f32(y[0]), vabsq_f32(y[1])),
                                     vmaxq_f32(vabsq_f32(y[2]), vabsq_f32(y[3])));
    const float32x4_t m1 = vmaxq_f32(vmaxq_f32(vabsq_f32(y[4]), vabsq_f32(y[5])),
                                     vmaxq_f32(vabsq_f32(y[6]), vabsq_f32(y[7])));
    const float32x4_t m2 = vmaxq_f32(vmaxq_f32(vabsq_f32(y[8]), vabsq_f32(y[9])),
                                     vmaxq_f32(vabsq_f32(y[10]), vabsq_f32(y[11])));
    const float32x4_t m3 = vmaxq_f32(vmaxq_f32(vabsq_f32(y[12]), vabsq_f32(y[13])),
                                     vmaxq_f32(vabsq_f32(y[14]), vabsq_f32(y[15])));
    const float peak = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
    if (!std::isfinite(peak))
        throw std::runtime_error("cohere: non-finite activation during quantization");
    if (peak < 0x1p-100f) {
        std::memset(q_out, 0, simd::act_block_size);
        if (bias8_out)
            *bias8_out = 0;
        return 0.f;
    }
    const float32x4_t vinv = vdupq_n_f32(127.f / peak);
    const auto pack16 = [&](int idx) noexcept {
        const int16x8_t p0 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(y[idx + 0], vinv))),
                                          vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(y[idx + 1], vinv))));
        const int16x8_t p1 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(y[idx + 2], vinv))),
                                          vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(y[idx + 3], vinv))));
        return vcombine_s8(vqmovn_s16(p0), vqmovn_s16(p1));
    };
    const int8x16_t q0 = pack16(0);
    const int8x16_t q1 = pack16(4);
    const int8x16_t q2 = pack16(8);
    const int8x16_t q3 = pack16(12);
    vst1q_s8(q_out + 0, q0);
    vst1q_s8(q_out + 16, q1);
    vst1q_s8(q_out + 32, q2);
    vst1q_s8(q_out + 48, q3);
    if (bias8_out) {
        const int16x8_t s01 = vaddq_s16(vpaddlq_s8(q0), vpaddlq_s8(q1));
        const int16x8_t s23 = vaddq_s16(vpaddlq_s8(q2), vpaddlq_s8(q3));
        *bias8_out = int32_t(vaddlvq_s16(vaddq_s16(s01, s23))) * 8;
    }
    return peak / 127.f;
}

inline int32_t sum_i8_bias8(const int8_t *q, size_t n) noexcept {
    int32_t sum = 0;
    for (size_t k = 0; k < n; k += 16u)
        sum += int32_t(vaddlvq_s8(vld1q_s8(q + k)));
    return sum * 8;
}

// Single-pass fused FP64-variance RMSNorm + block-64 symmetric INT8 activation quantization (+ optional x_bias8).
// Full 64-element blocks stay strictly in NEON registers when norm_out == nullptr (zero stack/heap roundtrip).
void rmsnorm_quantize_with_inv_rms_b64(const float *x, const float *w, size_t dim, float inv_rms, float *norm_out,
                                       int8_t *q_out, float *scales_out, int32_t *bias8_out) {
    const float32x4_t vinv = vdupq_n_f32(inv_rms);
    alignas(64) std::array<float, simd::act_block_size> blk_buf{};
    size_t i = 0, b = 0;
    for (; i < dim; i += simd::act_block_size, ++b) {
        const size_t blk = std::min<size_t>(simd::act_block_size, dim - i);
        if (!norm_out && blk == simd::act_block_size) {
            float32x4_t y[16];
            for (int g = 0; g < 16; ++g) {
                const size_t off = i + size_t(g) * 4u;
                y[g] = vmulq_f32(vmulq_f32(vld1q_f32(x + off), vinv), vld1q_f32(w + off));
            }
            scales_out[b] = quantize_block64_regs(y, q_out + i, bias8_out ? (bias8_out + b) : nullptr);
            continue;
        }
        float *dst = norm_out ? (norm_out + i) : blk_buf.data();
        float32x4_t m0 = vdupq_n_f32(0.f), m1 = vdupq_n_f32(0.f);
        float32x4_t m2 = vdupq_n_f32(0.f), m3 = vdupq_n_f32(0.f);
        for (size_t k = 0; k < blk; k += 16) {
            const float32x4_t y0 = vmulq_f32(vmulq_f32(vld1q_f32(x + i + k), vinv), vld1q_f32(w + i + k));
            const float32x4_t y1 = vmulq_f32(vmulq_f32(vld1q_f32(x + i + k + 4), vinv), vld1q_f32(w + i + k + 4));
            const float32x4_t y2 = vmulq_f32(vmulq_f32(vld1q_f32(x + i + k + 8), vinv), vld1q_f32(w + i + k + 8));
            const float32x4_t y3 = vmulq_f32(vmulq_f32(vld1q_f32(x + i + k + 12), vinv), vld1q_f32(w + i + k + 12));
            vst1q_f32(dst + k, y0);
            vst1q_f32(dst + k + 4, y1);
            vst1q_f32(dst + k + 8, y2);
            vst1q_f32(dst + k + 12, y3);
            m0 = vmaxq_f32(m0, vabsq_f32(y0));
            m1 = vmaxq_f32(m1, vabsq_f32(y1));
            m2 = vmaxq_f32(m2, vabsq_f32(y2));
            m3 = vmaxq_f32(m3, vabsq_f32(y3));
        }
        const float peak = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
        scales_out[b] = quantize_with_peak_neon(dst, q_out + i, blk, peak);
        if (bias8_out)
            bias8_out[b] = sum_i8_bias8(q_out + i, blk);
    }
}

void rmsnorm_and_quantize_b64(const float *x, const float *w, size_t dim, float eps, float *norm_out, int8_t *q_out,
                              float *scales_out, int32_t *bias8_out) {
    rmsnorm_quantize_with_inv_rms_b64(x, w, dim, inv_rms_f64_neon(x, dim, eps), norm_out, q_out, scales_out, bias8_out);
}

void add_rmsnorm_and_quantize_b64(float *x, const float *delta, const float *w, size_t dim, float eps, float *norm_out,
                                  int8_t *q_out, float *scales_out, int32_t *bias8_out) {
    const float inv_rms = float(1.0 / std::sqrt(add_and_sum_sq_f64_neon(x, delta, dim) / double(dim) + double(eps)));
    rmsnorm_quantize_with_inv_rms_b64(x, w, dim, inv_rms, norm_out, q_out, scales_out, bias8_out);
}

// Single-pass register-resident NEON SwiGLU (silu(gate) * up) + block-64 INT8 quantization (+ optional x_bias8).
void swiglu_and_quantize_b64(const float *gu, size_t d_ffn, int8_t *q_out, float *scales_out, int32_t *bias8_out) {
    const float *up = gu + d_ffn;
    alignas(64) std::array<float, simd::act_block_size> blk_buf{};
    size_t i = 0, b = 0;
    for (; i < d_ffn; i += simd::act_block_size, ++b) {
        const size_t blk = std::min<size_t>(simd::act_block_size, d_ffn - i);
        if (blk == simd::act_block_size) {
            float32x4_t y[16];
            for (int g = 0; g < 16; ++g) {
                const size_t off = i + size_t(g) * 4u;
                y[g] = vmulq_f32(fast_silu_f32x4(vld1q_f32(gu + off)), vld1q_f32(up + off));
            }
            scales_out[b] = quantize_block64_regs(y, q_out + i, bias8_out ? (bias8_out + b) : nullptr);
            continue;
        }
        float32x4_t m0 = vdupq_n_f32(0.f), m1 = vdupq_n_f32(0.f);
        float32x4_t m2 = vdupq_n_f32(0.f), m3 = vdupq_n_f32(0.f);
        for (size_t k = 0; k < blk; k += 16) {
            const float32x4_t y0 = vmulq_f32(fast_silu_f32x4(vld1q_f32(gu + i + k)), vld1q_f32(up + i + k));
            const float32x4_t y1 = vmulq_f32(fast_silu_f32x4(vld1q_f32(gu + i + k + 4)), vld1q_f32(up + i + k + 4));
            const float32x4_t y2 = vmulq_f32(fast_silu_f32x4(vld1q_f32(gu + i + k + 8)), vld1q_f32(up + i + k + 8));
            const float32x4_t y3 = vmulq_f32(fast_silu_f32x4(vld1q_f32(gu + i + k + 12)), vld1q_f32(up + i + k + 12));
            vst1q_f32(blk_buf.data() + k, y0);
            vst1q_f32(blk_buf.data() + k + 4, y1);
            vst1q_f32(blk_buf.data() + k + 8, y2);
            vst1q_f32(blk_buf.data() + k + 12, y3);
            m0 = vmaxq_f32(m0, vabsq_f32(y0));
            m1 = vmaxq_f32(m1, vabsq_f32(y1));
            m2 = vmaxq_f32(m2, vabsq_f32(y2));
            m3 = vmaxq_f32(m3, vabsq_f32(y3));
        }
        const float peak = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
        scales_out[b] = quantize_with_peak_neon(blk_buf.data(), q_out + i, blk, peak);
        if (bias8_out)
            bias8_out[b] = sum_i8_bias8(q_out + i, blk);
    }
}

void add_inplace_neon(float *dst, const float *src, size_t n) noexcept {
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

// Fused single-pass RMSNorm + 1D half-split RoPE (reads vec once after inv_rms, writes dst once).
void rmsnorm_and_rope_vec(const float *src, float *dst, const float *w, const float *cos_tab, const float *sin_tab,
                          int head_dim, float eps) noexcept {
    const float inv_rms = inv_rms_f64_neon(src, size_t(head_dim), eps);
    const float32x4_t vinv = vdupq_n_f32(inv_rms);
    const int half = head_dim / 2;
    const float *src_hi = src + half, *w_hi = w + half;
    float *dst_hi = dst + half;
    int j = 0;
    for (; j + 8 <= half; j += 8) {
        const float32x4_t x1a = vmulq_f32(vmulq_f32(vld1q_f32(src + j), vinv), vld1q_f32(w + j));
        const float32x4_t x2a = vmulq_f32(vmulq_f32(vld1q_f32(src_hi + j), vinv), vld1q_f32(w_hi + j));
        const float32x4_t ca = vld1q_f32(cos_tab + j);
        const float32x4_t sa = vld1q_f32(sin_tab + j);
        const float32x4_t x1b = vmulq_f32(vmulq_f32(vld1q_f32(src + j + 4), vinv), vld1q_f32(w + j + 4));
        const float32x4_t x2b = vmulq_f32(vmulq_f32(vld1q_f32(src_hi + j + 4), vinv), vld1q_f32(w_hi + j + 4));
        const float32x4_t cb = vld1q_f32(cos_tab + j + 4);
        const float32x4_t sb = vld1q_f32(sin_tab + j + 4);
        vst1q_f32(dst + j, vfmsq_f32(vmulq_f32(x1a, ca), x2a, sa));
        vst1q_f32(dst_hi + j, vfmaq_f32(vmulq_f32(x2a, ca), x1a, sa));
        vst1q_f32(dst + j + 4, vfmsq_f32(vmulq_f32(x1b, cb), x2b, sb));
        vst1q_f32(dst_hi + j + 4, vfmaq_f32(vmulq_f32(x2b, cb), x1b, sb));
    }
    for (; j + 4 <= half; j += 4) {
        const float32x4_t x1 = vmulq_f32(vmulq_f32(vld1q_f32(src + j), vinv), vld1q_f32(w + j));
        const float32x4_t x2 = vmulq_f32(vmulq_f32(vld1q_f32(src_hi + j), vinv), vld1q_f32(w_hi + j));
        const float32x4_t c = vld1q_f32(cos_tab + j);
        const float32x4_t s = vld1q_f32(sin_tab + j);
        vst1q_f32(dst + j, vfmsq_f32(vmulq_f32(x1, c), x2, s));
        vst1q_f32(dst_hi + j, vfmaq_f32(vmulq_f32(x2, c), x1, s));
    }
    for (; j < half; ++j) {
        const float x1 = (src[j] * inv_rms) * w[j];
        const float x2 = (src_hi[j] * inv_rms) * w_hi[j];
        dst[j] = x1 * cos_tab[j] - x2 * sin_tab[j];
        dst_hi[j] = x2 * cos_tab[j] + x1 * sin_tab[j];
    }
}

// Fused single-pass RMSNorm + 1D half-split RoPE storing IEEE binary16 with Inf/NaN/overflow detection.
[[nodiscard]] bool rmsnorm_and_rope_to_f16(const float *src, float16_t *dst, const float *w, const float *cos_tab,
                                           const float *sin_tab, int head_dim, float eps) noexcept {
    const float inv_rms = inv_rms_f64_neon(src, size_t(head_dim), eps);
    const float32x4_t vinv = vdupq_n_f32(inv_rms);
    const uint32x4_t abs_mask = vdupq_n_u32(ane_io::f32_abs_mask);
    const uint32x4_t limit = vdupq_n_u32(ane_io::f32_f16_overflow_bits);
    uint32x4_t any_bad = vdupq_n_u32(0);
    const int half = head_dim / 2;
    const float *src_hi = src + half, *w_hi = w + half;
    float16_t *dst_hi = dst + half;
    int j = 0;
    for (; j + 8 <= half; j += 8) {
        const float32x4_t x1a = vmulq_f32(vmulq_f32(vld1q_f32(src + j), vinv), vld1q_f32(w + j));
        const float32x4_t x2a = vmulq_f32(vmulq_f32(vld1q_f32(src_hi + j), vinv), vld1q_f32(w_hi + j));
        const float32x4_t ca = vld1q_f32(cos_tab + j);
        const float32x4_t sa = vld1q_f32(sin_tab + j);
        const float32x4_t y1a = vfmsq_f32(vmulq_f32(x1a, ca), x2a, sa);
        const float32x4_t y2a = vfmaq_f32(vmulq_f32(x2a, ca), x1a, sa);

        const float32x4_t x1b = vmulq_f32(vmulq_f32(vld1q_f32(src + j + 4), vinv), vld1q_f32(w + j + 4));
        const float32x4_t x2b = vmulq_f32(vmulq_f32(vld1q_f32(src_hi + j + 4), vinv), vld1q_f32(w_hi + j + 4));
        const float32x4_t cb = vld1q_f32(cos_tab + j + 4);
        const float32x4_t sb = vld1q_f32(sin_tab + j + 4);
        const float32x4_t y1b = vfmsq_f32(vmulq_f32(x1b, cb), x2b, sb);
        const float32x4_t y2b = vfmaq_f32(vmulq_f32(x2b, cb), x1b, sb);

        any_bad = vorrq_u32(any_bad, vcgeq_u32(vandq_u32(vreinterpretq_u32_f32(y1a), abs_mask), limit));
        any_bad = vorrq_u32(any_bad, vcgeq_u32(vandq_u32(vreinterpretq_u32_f32(y2a), abs_mask), limit));
        any_bad = vorrq_u32(any_bad, vcgeq_u32(vandq_u32(vreinterpretq_u32_f32(y1b), abs_mask), limit));
        any_bad = vorrq_u32(any_bad, vcgeq_u32(vandq_u32(vreinterpretq_u32_f32(y2b), abs_mask), limit));
        vst1q_f16(dst + j, vcombine_f16(vcvt_f16_f32(y1a), vcvt_f16_f32(y1b)));
        vst1q_f16(dst_hi + j, vcombine_f16(vcvt_f16_f32(y2a), vcvt_f16_f32(y2b)));
    }
    for (; j + 4 <= half; j += 4) {
        const float32x4_t x1 = vmulq_f32(vmulq_f32(vld1q_f32(src + j), vinv), vld1q_f32(w + j));
        const float32x4_t x2 = vmulq_f32(vmulq_f32(vld1q_f32(src_hi + j), vinv), vld1q_f32(w_hi + j));
        const float32x4_t c = vld1q_f32(cos_tab + j);
        const float32x4_t s = vld1q_f32(sin_tab + j);
        const float32x4_t y1 = vfmsq_f32(vmulq_f32(x1, c), x2, s);
        const float32x4_t y2 = vfmaq_f32(vmulq_f32(x2, c), x1, s);
        any_bad = vorrq_u32(any_bad, vcgeq_u32(vandq_u32(vreinterpretq_u32_f32(y1), abs_mask), limit));
        any_bad = vorrq_u32(any_bad, vcgeq_u32(vandq_u32(vreinterpretq_u32_f32(y2), abs_mask), limit));
        vst1_f16(dst + j, vcvt_f16_f32(y1));
        vst1_f16(dst_hi + j, vcvt_f16_f32(y2));
    }
    bool ok = vmaxvq_u32(any_bad) == 0u;
    for (; j < half; ++j) {
        const float x1 = (src[j] * inv_rms) * w[j];
        const float x2 = (src_hi[j] * inv_rms) * w_hi[j];
        const float y1 = x1 * cos_tab[j] - x2 * sin_tab[j];
        const float y2 = x2 * cos_tab[j] + x1 * sin_tab[j];
        uint32_t b1 = 0, b2 = 0;
        std::memcpy(&b1, &y1, sizeof b1);
        std::memcpy(&b2, &y2, sizeof b2);
        if (!ane_io::f32_bits_fit_f16(b1) || !ane_io::f32_bits_fit_f16(b2))
            ok = false;
        dst[j] = static_cast<float16_t>(y1);
        dst_hi[j] = static_cast<float16_t>(y2);
    }
    return ok;
}

template <typename T> inline void load_f32x8(const T *p, float32x4_t &lo, float32x4_t &hi) noexcept {
    if constexpr (std::is_same_v<T, float16_t>) {
        const float16x8_t h = vld1q_f16(p);
        lo = vcvt_f32_f16(vget_low_f16(h));
        hi = vcvt_high_f32_f16(h);
    } else {
        lo = vld1q_f32(p);
        hi = vld1q_f32(p + 4);
    }
}

template <typename T> float dot_neon(const float *a, const T *b, int dim) noexcept {
    float32x4_t acc0 = vdupq_n_f32(0.f), acc1 = vdupq_n_f32(0.f);
    int i = 0;
    for (; i + 8 <= dim; i += 8) {
        float32x4_t b0, b1;
        load_f32x8(b + i, b0, b1);
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), b0);
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4), b1);
    }
    float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; i < dim; ++i)
        sum += a[i] * float(b[i]);
    return sum;
}

// 4-row tiled attention scores over FP32 or FP16 K rows widened into FP32 FMA accumulators.
template <typename T>
void attn_scores_neon(const float *q, const T *k_rows, int n_rows, int hd, float scale, float *scores) noexcept {
    const float32x4_t vscale = vdupq_n_f32(scale);
    int t = 0;
    for (; t + 4 <= n_rows; t += 4) {
        const T *k0 = k_rows + size_t(t) * size_t(hd);
        const T *k1 = k0 + hd, *k2 = k1 + hd, *k3 = k2 + hd;
        float32x4_t a0 = vdupq_n_f32(0.f), b0 = vdupq_n_f32(0.f);
        float32x4_t a1 = vdupq_n_f32(0.f), b1 = vdupq_n_f32(0.f);
        float32x4_t a2 = vdupq_n_f32(0.f), b2 = vdupq_n_f32(0.f);
        float32x4_t a3 = vdupq_n_f32(0.f), b3 = vdupq_n_f32(0.f);
        int j = 0;
        for (; j + 8 <= hd; j += 8) {
            const float32x4_t q0 = vld1q_f32(q + j);
            const float32x4_t q1 = vld1q_f32(q + j + 4);
            float32x4_t l0, h0, l1, h1, l2, h2, l3, h3;
            load_f32x8(k0 + j, l0, h0);
            load_f32x8(k1 + j, l1, h1);
            load_f32x8(k2 + j, l2, h2);
            load_f32x8(k3 + j, l3, h3);
            a0 = vfmaq_f32(a0, q0, l0); b0 = vfmaq_f32(b0, q1, h0);
            a1 = vfmaq_f32(a1, q0, l1); b1 = vfmaq_f32(b1, q1, h1);
            a2 = vfmaq_f32(a2, q0, l2); b2 = vfmaq_f32(b2, q1, h2);
            a3 = vfmaq_f32(a3, q0, l3); b3 = vfmaq_f32(b3, q1, h3);
        }
        const float32x4_t s0 = vaddq_f32(a0, b0), s1 = vaddq_f32(a1, b1);
        const float32x4_t s2 = vaddq_f32(a2, b2), s3 = vaddq_f32(a3, b3);
        vst1q_f32(scores + t, vmulq_f32(vpaddq_f32(vpaddq_f32(s0, s1), vpaddq_f32(s2, s3)), vscale));
        if (j < hd) {
            for (int r = 0; r < 4; ++r) {
                float tail = 0.f;
                const T *kr = k_rows + size_t(t + r) * size_t(hd);
                for (int jj = j; jj < hd; ++jj)
                    tail += q[jj] * float(kr[jj]);
                scores[t + r] += tail * scale;
            }
        }
    }
    for (; t < n_rows; ++t)
        scores[t] = dot_neon(q, k_rows + size_t(t) * size_t(hd), hd) * scale;
}

// GQA-2 paired attention scores over FP32 or FP16 K rows: reads each K row once into registers while widening to FP32.
template <typename T>
void attn_scores_gqa2_neon(const float *q0, const float *q1, const T *k_rows, int n_rows, int hd, float scale,
                           float *scores0, float *scores1) noexcept {
    const float32x4_t vscale = vdupq_n_f32(scale);
    int t = 0;
    for (; t + 4 <= n_rows; t += 4) {
        const T *k0 = k_rows + size_t(t) * size_t(hd);
        const T *k1 = k0 + hd, *k2 = k1 + hd, *k3 = k2 + hd;
        float32x4_t ae0 = vdupq_n_f32(0.f), ao0 = ae0, ae1 = ae0, ao1 = ae0;
        float32x4_t ae2 = ae0, ao2 = ae0, ae3 = ae0, ao3 = ae0;
        float32x4_t be0 = ae0, bo0 = ae0, be1 = ae0, bo1 = ae0;
        float32x4_t be2 = ae0, bo2 = ae0, be3 = ae0, bo3 = ae0;
        int j = 0;
        for (; j + 8 <= hd; j += 8) {
            const float32x4_t qa0 = vld1q_f32(q0 + j), qa1 = vld1q_f32(q0 + j + 4);
            const float32x4_t qb0 = vld1q_f32(q1 + j), qb1 = vld1q_f32(q1 + j + 4);
            float32x4_t k00, k01, k10, k11;
            load_f32x8(k0 + j, k00, k01);
            load_f32x8(k1 + j, k10, k11);
            ae0 = vfmaq_f32(ae0, qa0, k00); ao0 = vfmaq_f32(ao0, qa1, k01);
            ae1 = vfmaq_f32(ae1, qa0, k10); ao1 = vfmaq_f32(ao1, qa1, k11);
            be0 = vfmaq_f32(be0, qb0, k00); bo0 = vfmaq_f32(bo0, qb1, k01);
            be1 = vfmaq_f32(be1, qb0, k10); bo1 = vfmaq_f32(bo1, qb1, k11);
            float32x4_t k20, k21, k30, k31;
            load_f32x8(k2 + j, k20, k21);
            load_f32x8(k3 + j, k30, k31);
            ae2 = vfmaq_f32(ae2, qa0, k20); ao2 = vfmaq_f32(ao2, qa1, k21);
            ae3 = vfmaq_f32(ae3, qa0, k30); ao3 = vfmaq_f32(ao3, qa1, k31);
            be2 = vfmaq_f32(be2, qb0, k20); bo2 = vfmaq_f32(bo2, qb1, k21);
            be3 = vfmaq_f32(be3, qb0, k30); bo3 = vfmaq_f32(bo3, qb1, k31);
        }
        const float32x4_t sa0 = vaddq_f32(ae0, ao0), sa1 = vaddq_f32(ae1, ao1);
        const float32x4_t sa2 = vaddq_f32(ae2, ao2), sa3 = vaddq_f32(ae3, ao3);
        const float32x4_t sb0 = vaddq_f32(be0, bo0), sb1 = vaddq_f32(be1, bo1);
        const float32x4_t sb2 = vaddq_f32(be2, bo2), sb3 = vaddq_f32(be3, bo3);
        vst1q_f32(scores0 + t, vmulq_f32(vpaddq_f32(vpaddq_f32(sa0, sa1), vpaddq_f32(sa2, sa3)), vscale));
        vst1q_f32(scores1 + t, vmulq_f32(vpaddq_f32(vpaddq_f32(sb0, sb1), vpaddq_f32(sb2, sb3)), vscale));
        if (j < hd) {
            for (int r = 0; r < 4; ++r) {
                float t0 = 0.f, t1 = 0.f;
                const T *kr = k_rows + size_t(t + r) * size_t(hd);
                for (int jj = j; jj < hd; ++jj) {
                    const float kv = float(kr[jj]);
                    t0 += q0[jj] * kv;
                    t1 += q1[jj] * kv;
                }
                scores0[t + r] += t0 * scale;
                scores1[t + r] += t1 * scale;
            }
        }
    }
    for (; t < n_rows; ++t) {
        const T *k = k_rows + size_t(t) * size_t(hd);
        float32x4_t ae = vdupq_n_f32(0.f), ao = ae, be = ae, bo = ae;
        int j = 0;
        for (; j + 8 <= hd; j += 8) {
            float32x4_t k0, k1;
            load_f32x8(k + j, k0, k1);
            ae = vfmaq_f32(ae, vld1q_f32(q0 + j), k0);
            ao = vfmaq_f32(ao, vld1q_f32(q0 + j + 4), k1);
            be = vfmaq_f32(be, vld1q_f32(q1 + j), k0);
            bo = vfmaq_f32(bo, vld1q_f32(q1 + j + 4), k1);
        }
        float s0 = vaddvq_f32(vaddq_f32(ae, ao)), s1 = vaddvq_f32(vaddq_f32(be, bo));
        for (; j < hd; ++j) {
            const float kv = float(k[j]);
            s0 += q0[j] * kv;
            s1 += q1[j] * kv;
        }
        scores0[t] = s0 * scale;
        scores1[t] = s1 * scale;
    }
}

// Fast vectorized NEON exp(x) for non-positive x <= 0 (softmax shifted logits) using degree-6 Horner polynomial.
// Relative error < 1.2e-7 across [-87, 0] (FP32 machine epsilon), exact 0 for x < -87.
inline float32x4_t fast_exp_nonpos_f32x4(float32x4_t x) noexcept {
    const float32x4_t vmin = vdupq_n_f32(-87.f);
    const float32x4_t inv_ln2 = vdupq_n_f32(1.4426950408889634f);
    const float32x4_t ln2_hi = vdupq_n_f32(0.693145751953125f);
    const float32x4_t ln2_lo = vdupq_n_f32(1.428606765330187e-6f);
    const float32x4_t vone = vdupq_n_f32(1.f);
    const float32x4_t vz = vdupq_n_f32(0.f);

    const float32x4_t xc = vmaxq_f32(x, vmin);
    const float32x4_t k = vrndnq_f32(vmulq_f32(xc, inv_ln2));
    const int32x4_t n = vcvtq_s32_f32(k);
    const float32x4_t r = vfmsq_f32(vfmsq_f32(xc, k, ln2_hi), k, ln2_lo);

    float32x4_t p = vdupq_n_f32(1.f / 720.f);
    p = vfmaq_f32(vdupq_n_f32(1.f / 120.f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.f / 24.f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.f / 6.f), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.5f), p, r);
    p = vfmaq_f32(vone, p, r);
    p = vfmaq_f32(vone, p, r);

    const uint32x4_t pow2_u = vshlq_n_u32(vreinterpretq_u32_s32(vaddq_s32(n, vdupq_n_s32(127))), 23);
    const float32x4_t e = vmulq_f32(p, vreinterpretq_f32_u32(pow2_u));
    return vbslq_f32(vcltq_f32(x, vmin), vz, e);
}

[[nodiscard]] bool softmax_inplace(float *scores, int len) noexcept {
    if (len <= 0)
        return true;
    if (len == 1) {
        if (!std::isfinite(scores[0]))
            return false;
        scores[0] = 1.f;
        return true;
    }
    float max_v = scores[0];
    int i = 0;
    if (len >= 8) {
        float32x4_t vmax0 = vld1q_f32(scores);
        float32x4_t vmax1 = vld1q_f32(scores + 4);
        for (i = 8; i + 8 <= len; i += 8) {
            vmax0 = vmaxq_f32(vmax0, vld1q_f32(scores + i));
            vmax1 = vmaxq_f32(vmax1, vld1q_f32(scores + i + 4));
        }
        if (i + 4 <= len) {
            vmax0 = vmaxq_f32(vmax0, vld1q_f32(scores + i));
            i += 4;
        }
        max_v = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
    } else if (len >= 4) {
        max_v = vmaxvq_f32(vld1q_f32(scores));
        i = 4;
    }
    for (; i < len; ++i) {
        if (std::isnan(scores[i]) || scores[i] > max_v)
            max_v = scores[i];
    }
    if (!std::isfinite(max_v))
        return false;

    // Dual-pipeline fused shift + inline NEON exp + exact sequential FP64 partition sum: overlaps two independent
    // 7-step Horner FMA chains across NEON SIMD pipes while preserving 0-ULP FP64 accumulation order.
    const float32x4_t vmax_v = vdupq_n_f32(max_v);
    float64x2_t d0 = vdupq_n_f64(0.0), d1 = vdupq_n_f64(0.0);
    for (i = 0; i + 8 <= len; i += 8) {
        const float32x4_t ev0 = fast_exp_nonpos_f32x4(vsubq_f32(vld1q_f32(scores + i), vmax_v));
        const float32x4_t ev1 = fast_exp_nonpos_f32x4(vsubq_f32(vld1q_f32(scores + i + 4), vmax_v));
        vst1q_f32(scores + i, ev0);
        vst1q_f32(scores + i + 4, ev1);
        d0 = vaddq_f64(d0, vcvt_f64_f32(vget_low_f32(ev0)));
        d1 = vaddq_f64(d1, vcvt_high_f64_f32(ev0));
        d0 = vaddq_f64(d0, vcvt_f64_f32(vget_low_f32(ev1)));
        d1 = vaddq_f64(d1, vcvt_high_f64_f32(ev1));
    }
    for (; i + 4 <= len; i += 4) {
        const float32x4_t ev = fast_exp_nonpos_f32x4(vsubq_f32(vld1q_f32(scores + i), vmax_v));
        vst1q_f32(scores + i, ev);
        d0 = vaddq_f64(d0, vcvt_f64_f32(vget_low_f32(ev)));
        d1 = vaddq_f64(d1, vcvt_high_f64_f32(ev));
    }
    double sum = vaddvq_f64(vaddq_f64(d0, d1));
    for (; i < len; ++i) {
        const float d = scores[i] - max_v;
        const float ev = d < -87.f ? 0.f : std::exp(d);
        scores[i] = ev;
        sum += double(ev);
    }
    if (!std::isfinite(sum) || !(sum > 0.0))
        return false;

    const float inv = float(1.0 / sum);
    const float32x4_t vinv = vdupq_n_f32(inv);
    for (i = 0; i + 8 <= len; i += 8) {
        vst1q_f32(scores + i, vmulq_f32(vld1q_f32(scores + i), vinv));
        vst1q_f32(scores + i + 4, vmulq_f32(vld1q_f32(scores + i + 4), vinv));
    }
    for (; i + 4 <= len; i += 4)
        vst1q_f32(scores + i, vmulq_f32(vld1q_f32(scores + i), vinv));
    for (; i < len; ++i)
        scores[i] *= inv;
    return true;
}

// Register-tiled weighted sum over FP32 or FP16 V rows: holds 64 floats (16 NEON regs) across all t rows.
template <typename T>
void weighted_sum_rows_neon(const float *probs, const T *rows, int n_rows, int head_dim, float *out) noexcept {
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
            const T *v = rows + size_t(t) * size_t(head_dim) + j;
            const float32x4_t vp = vdupq_n_f32(p);
            float32x4_t lo, hi;
            load_f32x8(v, lo, hi);      a0 = vfmaq_f32(a0, lo, vp);   a1 = vfmaq_f32(a1, hi, vp);
            load_f32x8(v + 8, lo, hi);  a2 = vfmaq_f32(a2, lo, vp);   a3 = vfmaq_f32(a3, hi, vp);
            load_f32x8(v + 16, lo, hi); a4 = vfmaq_f32(a4, lo, vp);   a5 = vfmaq_f32(a5, hi, vp);
            load_f32x8(v + 24, lo, hi); a6 = vfmaq_f32(a6, lo, vp);   a7 = vfmaq_f32(a7, hi, vp);
            load_f32x8(v + 32, lo, hi); a8 = vfmaq_f32(a8, lo, vp);   a9 = vfmaq_f32(a9, hi, vp);
            load_f32x8(v + 40, lo, hi); a10 = vfmaq_f32(a10, lo, vp); a11 = vfmaq_f32(a11, hi, vp);
            load_f32x8(v + 48, lo, hi); a12 = vfmaq_f32(a12, lo, vp); a13 = vfmaq_f32(a13, hi, vp);
            load_f32x8(v + 56, lo, hi); a14 = vfmaq_f32(a14, lo, vp); a15 = vfmaq_f32(a15, hi, vp);
        }
        vst1q_f32(out + j, a0);      vst1q_f32(out + j + 4, a1);
        vst1q_f32(out + j + 8, a2);  vst1q_f32(out + j + 12, a3);
        vst1q_f32(out + j + 16, a4); vst1q_f32(out + j + 20, a5);
        vst1q_f32(out + j + 24, a6); vst1q_f32(out + j + 28, a7);
        vst1q_f32(out + j + 32, a8); vst1q_f32(out + j + 36, a9);
        vst1q_f32(out + j + 40, a10); vst1q_f32(out + j + 44, a11);
        vst1q_f32(out + j + 48, a12); vst1q_f32(out + j + 52, a13);
        vst1q_f32(out + j + 56, a14); vst1q_f32(out + j + 60, a15);
    }
    if (j < head_dim) {
        std::fill_n(out + j, size_t(head_dim - j), 0.f);
        for (int t = 0; t < n_rows; ++t) {
            const float p = probs[t];
            if (p == 0.f)
                continue;
            const T *v_row = rows + size_t(t) * size_t(head_dim);
            const float32x4_t vp = vdupq_n_f32(p);
            int jj = j;
            for (; jj + 4 <= head_dim; jj += 4) {
                float32x4_t vv;
                if constexpr (std::is_same_v<T, float16_t>)
                    vv = vcvt_f32_f16(vld1_f16(v_row + jj));
                else
                    vv = vld1q_f32(v_row + jj);
                vst1q_f32(out + jj, vfmaq_f32(vld1q_f32(out + jj), vv, vp));
            }
            for (; jj < head_dim; ++jj)
                out[jj] += p * float(v_row[jj]);
        }
    }
}

// GQA-2 paired weighted sum over FP32 or FP16 V rows: reads each V row once into registers across 32-float tiles.
template <typename T>
void weighted_sum_gqa2_neon(const float *probs0, const float *probs1, const T *rows, int n_rows, int head_dim,
                            float *out0, float *out1) noexcept {
    int j = 0;
    for (; j + 32 <= head_dim; j += 32) {
        float32x4_t aa0 = vdupq_n_f32(0.f), aa1 = aa0, aa2 = aa0, aa3 = aa0;
        float32x4_t aa4 = aa0, aa5 = aa0, aa6 = aa0, aa7 = aa0;
        float32x4_t bb0 = aa0, bb1 = aa0, bb2 = aa0, bb3 = aa0;
        float32x4_t bb4 = aa0, bb5 = aa0, bb6 = aa0, bb7 = aa0;
        for (int t = 0; t < n_rows; ++t) {
            const float p0 = probs0[t], p1 = probs1[t];
            if (p0 == 0.f && p1 == 0.f)
                continue;
            const T *v = rows + size_t(t) * size_t(head_dim) + j;
            const float32x4_t vp0 = vdupq_n_f32(p0), vp1 = vdupq_n_f32(p1);
            float32x4_t lo, hi;
            load_f32x8(v + 0, lo, hi);
            aa0 = vfmaq_f32(aa0, lo, vp0); bb0 = vfmaq_f32(bb0, lo, vp1);
            aa1 = vfmaq_f32(aa1, hi, vp0); bb1 = vfmaq_f32(bb1, hi, vp1);
            load_f32x8(v + 8, lo, hi);
            aa2 = vfmaq_f32(aa2, lo, vp0); bb2 = vfmaq_f32(bb2, lo, vp1);
            aa3 = vfmaq_f32(aa3, hi, vp0); bb3 = vfmaq_f32(bb3, hi, vp1);
            load_f32x8(v + 16, lo, hi);
            aa4 = vfmaq_f32(aa4, lo, vp0); bb4 = vfmaq_f32(bb4, lo, vp1);
            aa5 = vfmaq_f32(aa5, hi, vp0); bb5 = vfmaq_f32(bb5, hi, vp1);
            load_f32x8(v + 24, lo, hi);
            aa6 = vfmaq_f32(aa6, lo, vp0); bb6 = vfmaq_f32(bb6, lo, vp1);
            aa7 = vfmaq_f32(aa7, hi, vp0); bb7 = vfmaq_f32(bb7, hi, vp1);
        }
        vst1q_f32(out0 + j + 0, aa0);  vst1q_f32(out1 + j + 0, bb0);
        vst1q_f32(out0 + j + 4, aa1);  vst1q_f32(out1 + j + 4, bb1);
        vst1q_f32(out0 + j + 8, aa2);  vst1q_f32(out1 + j + 8, bb2);
        vst1q_f32(out0 + j + 12, aa3); vst1q_f32(out1 + j + 12, bb3);
        vst1q_f32(out0 + j + 16, aa4); vst1q_f32(out1 + j + 16, bb4);
        vst1q_f32(out0 + j + 20, aa5); vst1q_f32(out1 + j + 20, bb5);
        vst1q_f32(out0 + j + 24, aa6); vst1q_f32(out1 + j + 24, bb6);
        vst1q_f32(out0 + j + 28, aa7); vst1q_f32(out1 + j + 28, bb7);
    }
    if (j < head_dim) {
        std::fill_n(out0 + j, size_t(head_dim - j), 0.f);
        std::fill_n(out1 + j, size_t(head_dim - j), 0.f);
        for (int t = 0; t < n_rows; ++t) {
            const float p0 = probs0[t], p1 = probs1[t];
            if (p0 == 0.f && p1 == 0.f)
                continue;
            const T *v_row = rows + size_t(t) * size_t(head_dim);
            const float32x4_t vp0 = vdupq_n_f32(p0), vp1 = vdupq_n_f32(p1);
            int jj = j;
            for (; jj + 4 <= head_dim; jj += 4) {
                float32x4_t vv;
                if constexpr (std::is_same_v<T, float16_t>)
                    vv = vcvt_f32_f16(vld1_f16(v_row + jj));
                else
                    vv = vld1q_f32(v_row + jj);
                vst1q_f32(out0 + jj, vfmaq_f32(vld1q_f32(out0 + jj), vv, vp0));
                vst1q_f32(out1 + jj, vfmaq_f32(vld1q_f32(out1 + jj), vv, vp1));
            }
            for (; jj < head_dim; ++jj) {
                const float vv = float(v_row[jj]);
                out0[jj] += p0 * vv;
                out1[jj] += p1 * vv;
            }
        }
    }
}

LogitSummary summarize_logits_chunk_neon(const float *logits, int len, int base_offset) noexcept {
    LogitSummary out{};
    if (len <= 0)
        return out;
    out.valid = true;

    float best_logit = logits[0];
    int v = 0;
    if (len >= 16) {
        float32x4_t m0 = vld1q_f32(logits), m1 = vld1q_f32(logits + 4);
        float32x4_t m2 = vld1q_f32(logits + 8), m3 = vld1q_f32(logits + 12);
        for (v = 16; v + 16 <= len; v += 16) {
            m0 = vmaxq_f32(m0, vld1q_f32(logits + v));
            m1 = vmaxq_f32(m1, vld1q_f32(logits + v + 4));
            m2 = vmaxq_f32(m2, vld1q_f32(logits + v + 8));
            m3 = vmaxq_f32(m3, vld1q_f32(logits + v + 12));
        }
        best_logit = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
    }
    for (; v < len; ++v) {
        if (std::isnan(logits[v]) || logits[v] > best_logit)
            best_logit = logits[v];
    }
    if (!std::isfinite(best_logit)) {
        out.best_id = base_offset;
        out.best_logit = best_logit;
        return out;
    }

    int best_id = -1;
    const float32x4_t vbest = vdupq_n_f32(best_logit);
    const float32x4_t vcut = vdupq_n_f32(-22.f);
    const float32x4_t vneg_inf = vdupq_n_f32(-std::numeric_limits<float>::infinity());
    float32x4_t s0 = vneg_inf, s1 = vneg_inf, s2 = vneg_inf, s3 = vneg_inf;
    uint32x4_t neg_eq_cnt = vdupq_n_u32(0u);
    float64x2_t z0 = vdupq_n_f64(0.0), z1 = vdupq_n_f64(0.0);

    for (v = 0; v + 16 <= len; v += 16) {
        const float32x4_t a0 = vld1q_f32(logits + v), a1 = vld1q_f32(logits + v + 4);
        const float32x4_t a2 = vld1q_f32(logits + v + 8), a3 = vld1q_f32(logits + v + 12);
        const float32x4_t d0 = vsubq_f32(a0, vbest), d1 = vsubq_f32(a1, vbest);
        const float32x4_t d2 = vsubq_f32(a2, vbest), d3 = vsubq_f32(a3, vbest);
        const uint32x4_t g0 = vcgtq_f32(d0, vcut), g1 = vcgtq_f32(d1, vcut);
        const uint32x4_t g2 = vcgtq_f32(d2, vcut), g3 = vcgtq_f32(d3, vcut);
        if (vmaxvq_u32(vorrq_u32(vorrq_u32(g0, g1), vorrq_u32(g2, g3))) == 0u) {
            s0 = vmaxq_f32(s0, a0);
            s1 = vmaxq_f32(s1, a1);
            s2 = vmaxq_f32(s2, a2);
            s3 = vmaxq_f32(s3, a3);
            continue;
        }
        const uint32x4_t b0 = vceqq_f32(a0, vbest), b1 = vceqq_f32(a1, vbest);
        const uint32x4_t b2 = vceqq_f32(a2, vbest), b3 = vceqq_f32(a3, vbest);
        if (best_id < 0 && vmaxvq_u32(vorrq_u32(vorrq_u32(b0, b1), vorrq_u32(b2, b3))) != 0u) {
            for (int k = 0; k < 16; ++k) {
                if (logits[v + k] == best_logit) {
                    best_id = v + k;
                    break;
                }
            }
        }
        neg_eq_cnt = vaddq_u32(neg_eq_cnt, vaddq_u32(vaddq_u32(b0, b1), vaddq_u32(b2, b3)));
        s0 = vmaxq_f32(s0, vbslq_f32(b0, vneg_inf, a0));
        s1 = vmaxq_f32(s1, vbslq_f32(b1, vneg_inf, a1));
        s2 = vmaxq_f32(s2, vbslq_f32(b2, vneg_inf, a2));
        s3 = vmaxq_f32(s3, vbslq_f32(b3, vneg_inf, a3));

        const float32x4_t e0 = vreinterpretq_f32_u32(vandq_u32(g0, vreinterpretq_u32_f32(fast_exp_nonpos_f32x4(d0))));
        const float32x4_t e1 = vreinterpretq_f32_u32(vandq_u32(g1, vreinterpretq_u32_f32(fast_exp_nonpos_f32x4(d1))));
        const float32x4_t e2 = vreinterpretq_f32_u32(vandq_u32(g2, vreinterpretq_u32_f32(fast_exp_nonpos_f32x4(d2))));
        const float32x4_t e3 = vreinterpretq_f32_u32(vandq_u32(g3, vreinterpretq_u32_f32(fast_exp_nonpos_f32x4(d3))));
        const float32x4_t e = vaddq_f32(vaddq_f32(e0, e1), vaddq_f32(e2, e3));
        z0 = vaddq_f64(z0, vcvt_f64_f32(vget_low_f32(e)));
        z1 = vaddq_f64(z1, vcvt_high_f64_f32(e));
    }
    double z_sum = vaddvq_f64(vaddq_f64(z0, z1));
    float second_logit = vmaxvq_f32(vmaxq_f32(vmaxq_f32(s0, s1), vmaxq_f32(s2, s3)));
    uint32_t eq_total = uint32_t(0) - vaddvq_u32(neg_eq_cnt);
    for (; v < len; ++v) {
        const float lg = logits[v];
        if (lg == best_logit) {
            if (best_id < 0)
                best_id = v;
            ++eq_total;
        } else if (lg > second_logit) {
            second_logit = lg;
        }
        const float diff = lg - best_logit;
        if (diff > -22.f)
            z_sum += double(std::exp(diff));
    }
    if (eq_total >= 2u)
        second_logit = best_logit;
    out.best_id = best_id >= 0 ? (base_offset + best_id) : -1;
    out.best_logit = best_logit;
    out.second_logit = second_logit;
    out.z_sum = z_sum;
    return out;
}

LogitSummary merge_logit_summary(LogitSummary a, LogitSummary b) noexcept {
    if (!a.valid)
        return b;
    if (!b.valid)
        return a;
    if (std::isnan(a.best_logit) || std::isnan(b.best_logit)) {
        LogitSummary r{};
        r.valid = true;
        r.best_logit = std::numeric_limits<float>::quiet_NaN();
        return r;
    }
    const float pos_inf = std::numeric_limits<float>::infinity();
    if (a.best_logit == pos_inf || b.best_logit == pos_inf) {
        LogitSummary r{};
        r.valid = true;
        r.best_logit = pos_inf;
        return r;
    }
    if (a.best_logit == -pos_inf)
        return b;
    if (b.best_logit == -pos_inf)
        return a;
    LogitSummary out{};
    out.valid = true;
    if (a.best_logit == b.best_logit) {
        out.best_id = std::min(a.best_id, b.best_id);
        out.best_logit = a.best_logit;
        out.second_logit = a.best_logit;
        out.z_sum = a.z_sum + b.z_sum;
        return out;
    }
    const LogitSummary &hi = a.best_logit > b.best_logit ? a : b;
    const LogitSummary &lo = a.best_logit > b.best_logit ? b : a;
    out.best_id = hi.best_id;
    out.best_logit = hi.best_logit;
    out.second_logit = std::max(hi.second_logit, lo.best_logit);
    const float delta = lo.best_logit - hi.best_logit;
    out.z_sum = delta > -22.f ? (hi.z_sum + lo.z_sum * std::exp(double(delta))) : hi.z_sum;
    return out;
}

LogitSummary summarize_logits_neon(const float *logits, int n_vocab) {
    LogitSummary out = summarize_logits_chunk_neon(logits, n_vocab, 0);
    if (n_vocab <= 0 || !std::isfinite(out.best_logit))
        return out;
    assert(out.best_id >= 0 && out.z_sum >= 1.0);
    if (out.best_id < 0 || !(out.z_sum >= 1.0))
        throw std::runtime_error("cohere: invalid logit summary");
    return out;
}


void silu_add_bias_inplace(float *buf, size_t len, float bias) { silu_apply_inplace<true>(buf, len, bias); }

void attn_scores_f32(const float *q, const float *k_rows, int n_rows, int hd, float scale, float *scores) noexcept {
    attn_scores_neon(q, k_rows, n_rows, hd, scale, scores);
}
void attn_scores_f16(const float *q, const float16_t *k_rows, int n_rows, int hd, float scale, float *scores) noexcept {
    attn_scores_neon(q, k_rows, n_rows, hd, scale, scores);
}
void attn_scores_gqa2_f32(const float *q0, const float *q1, const float *k_rows, int n_rows, int hd, float scale,
                          float *scores0, float *scores1) noexcept {
    attn_scores_gqa2_neon(q0, q1, k_rows, n_rows, hd, scale, scores0, scores1);
}
void attn_scores_gqa2_f16(const float *q0, const float *q1, const float16_t *k_rows, int n_rows, int hd, float scale,
                          float *scores0, float *scores1) noexcept {
    attn_scores_gqa2_neon(q0, q1, k_rows, n_rows, hd, scale, scores0, scores1);
}
void weighted_sum_rows_f32(const float *probs, const float *rows, int n_rows, int head_dim, float *out) noexcept {
    weighted_sum_rows_neon(probs, rows, n_rows, head_dim, out);
}
void weighted_sum_rows_f16(const float *probs, const float16_t *rows, int n_rows, int head_dim, float *out) noexcept {
    weighted_sum_rows_neon(probs, rows, n_rows, head_dim, out);
}
void weighted_sum_gqa2_f32(const float *probs0, const float *probs1, const float *rows, int n_rows, int head_dim,
                           float *out0, float *out1) noexcept {
    weighted_sum_gqa2_neon(probs0, probs1, rows, n_rows, head_dim, out0, out1);
}
void weighted_sum_gqa2_f16(const float *probs0, const float *probs1, const float16_t *rows, int n_rows, int head_dim,
                           float *out0, float *out1) noexcept {
    weighted_sum_gqa2_neon(probs0, probs1, rows, n_rows, head_dim, out0, out1);
}

float dot_neon_f32(const float *a, const float *b, int dim) noexcept { return dot_neon(a, b, dim); }
float dot_neon_f16(const float *a, const float16_t *b, int dim) noexcept { return dot_neon(a, b, dim); }

} // namespace dictate::cohere_detail

namespace dictate::cohere {
using namespace dictate::cohere_detail;

void silu_fast_inplace(float *buf, size_t len) { silu_apply_inplace<false>(buf, len); }

LogitSummary summarize_logits(const float *logits, int n_vocab) { return summarize_logits_neon(logits, n_vocab); }

LogitSummary summarize_logits_chunked(const float *logits, int n_vocab, int chunk_size) {
    if (n_vocab <= 0 || chunk_size <= 0)
        return summarize_logits_neon(logits, n_vocab);
    LogitSummary merged{};
    for (int off = 0; off < n_vocab; off += chunk_size) {
        const int len = std::min(chunk_size, n_vocab - off);
        merged = merge_logit_summary(merged, summarize_logits_chunk_neon(logits + off, len, off));
    }
    if (!merged.valid || !std::isfinite(merged.best_logit))
        return merged;
    assert(merged.best_id >= 0 && merged.z_sum >= 1.0);
    if (merged.best_id < 0 || !(merged.z_sum >= 1.0))
        throw std::runtime_error("cohere: invalid logit summary");
    return merged;
}


} // namespace dictate::cohere
