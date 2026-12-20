#include "asr/cohere/cohere_cpu.hpp"

#include "ane/safetensors.hpp"
#include "asr/dsp_frontend.hpp"
#include "core/audio_io.hpp"
#include "core/json.hpp"
#include "core/stream.hpp"
#include "core/transcript.hpp"
#include "core/utf8.hpp"

#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <arm_neon.h>
#include <array>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <dispatch/dispatch.h>
#include <fstream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <unistd.h>
#include <utility>
#if defined(__APPLE__)
#include <TargetConditionals.h>
#if TARGET_OS_IPHONE && !TARGET_OS_SIMULATOR
#include <os/proc.h>
#endif
#endif

namespace dictate::cohere {
namespace {

constexpr int feat_dim = sub_channels * sub_freq; // 4096
constexpr int conv0_block = 16;
constexpr int sub_tile_h3 = 16;
static_assert(mels == dsp::mel_bands && n_fft == dsp::mel_n_fft && hop == dsp::mel_hop && bins == dsp::mel_bins);

constexpr size_t align_up_32(size_t n) noexcept { return (n + 31u) & ~size_t(31u); }

template <typename Fn> void parallel_stem_steal(size_t lanes, size_t n_tasks, simd::LaneTeam *team, Fn &&fn) {
    if (lanes <= 1 || !team || team->lanes() <= 1 || n_tasks <= 1) {
        for (size_t task = 0; task < n_tasks; ++task)
            fn(size_t(0), task);
        return;
    }
    struct StemStealCtx {
        std::remove_reference_t<Fn> *func;
        size_t count;
        alignas(128) std::atomic<size_t> next{0};
        StemStealCtx(std::remove_reference_t<Fn> *f, size_t n) : func(f), count(n) {}
    } ctx(&fn, n_tasks);
    team->parallel_for_steal(
        std::min(lanes, team->lanes()),
        [](void *raw, size_t lane_id) {
            auto &c = *static_cast<StemStealCtx *>(raw);
            for (;;) {
                const size_t task = c.next.fetch_add(1, std::memory_order_relaxed);
                if (task >= c.count)
                    break;
                (*c.func)(lane_id, task);
            }
        },
        &ctx);
}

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

template <typename Fn> void parallel_for_heads(simd::LaneTeam &team, int n_heads, bool enable_parallel, Fn &&fn) {
    if (enable_parallel && team.lanes() > 1 && n_heads > 1) {
        struct HeadJob {
            Fn *func;
            size_t count;
            alignas(128) std::atomic<size_t> next{0};
            HeadJob(Fn *f, size_t n) : func(f), count(n) {}
        };
        HeadJob job(&fn, size_t(n_heads));
        const auto worker = [](void *ctx, size_t lane_id) {
            auto &j = *static_cast<HeadJob *>(ctx);
            for (;;) {
                const size_t qh = j.next.fetch_add(1, std::memory_order_relaxed);
                if (qh >= j.count)
                    break;
                if constexpr (std::is_invocable_v<Fn &, int, size_t>)
                    (*j.func)(int(qh), lane_id);
                else
                    (*j.func)(int(qh));
            }
        };
        team.parallel_for_steal(std::min(size_t(n_heads), team.lanes()), worker, &job);
    } else {
        for (int qh = 0; qh < n_heads; ++qh) {
            if constexpr (std::is_invocable_v<Fn &, int, size_t>)
                fn(qh, size_t(0));
            else
                fn(qh);
        }
    }
}

// Runs `fn(idx[, lane_id])` sequentially or across LaneTeam workers, propagating failures uniformly.
template <typename Fn>
void parallel_for_checked(simd::LaneTeam &team, int count, bool enable_parallel, const char *err_msg, Fn &&fn) {
    if (!enable_parallel || team.lanes() <= 1 || count <= 1) {
        for (int i = 0; i < count; ++i) {
            if constexpr (std::is_invocable_v<Fn &, int, size_t>)
                fn(i, size_t(0));
            else
                fn(i);
        }
        return;
    }
    std::atomic<bool> ok{true};
    parallel_for_heads(team, count, true, [&](int idx, size_t lane_id) {
        try {
            if constexpr (std::is_invocable_v<Fn &, int, size_t>)
                fn(idx, lane_id);
            else
                fn(idx);
        } catch (...) {
            ok.store(false, std::memory_order_relaxed);
        }
    });
    if (!ok.load(std::memory_order_relaxed))
        throw std::runtime_error(err_msg);
}

// Hybrid NEON 16-wide top-1/top-2 + tail-pruned partition sum (diff > -22.f) over a contiguous logit chunk.
// Associative/commutative merge enables zero-barrier reduction inside lm_head worker lanes while logits stay L1/L2-hot.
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

// --- Vocabulary, Scratch & Punctuation Helpers ---

constexpr std::string_view kSentencePieceSpace = "\xE2\x96\x81";

constexpr int parse_hex_byte(std::string_view piece) noexcept {
    if (piece.size() != 6 || piece.substr(0, 3) != "<0x" || piece[5] != '>')
        return -1;
    const int hi = json_hex_nibble(piece[3]), lo = json_hex_nibble(piece[4]);
    return (hi >= 0 && lo >= 0) ? ((hi << 4) | lo) : -1;
}

static_assert(parse_hex_byte("<0x0A>") == 0x0A && parse_hex_byte("<0xGG>") == -1);

void decode_vocab_piece_into(std::string_view piece, std::string &out) {
    out.clear();
    if (const int hex_b = parse_hex_byte(piece); hex_b >= 0) {
        out.push_back(char(uint8_t(hex_b)));
        return;
    }
    out.reserve(piece.size());
    size_t i = 0;
    while (i < piece.size()) {
        const size_t hit = piece.find(kSentencePieceSpace, i);
        if (hit == std::string_view::npos) {
            out.append(piece.data() + i, piece.size() - i);
            break;
        }
        if (hit > i)
            out.append(piece.data() + i, hit - i);
        out.push_back(' ');
        i = hit + kSentencePieceSpace.size();
    }
}

void validate_cohere_vocab(const CohereVocab &v) {
    if (!(v.rms_norm_eps > 0.f) || !std::isfinite(v.rms_norm_eps))
        throw std::runtime_error("cohere: rms_norm_eps must be finite and positive");
    if (!(v.rope_theta > 0.f) || !std::isfinite(v.rope_theta))
        throw std::runtime_error("cohere: rope_theta must be finite and positive");
    if (v.max_length <= 6)
        throw std::runtime_error("cohere: max_length must be > 6");
    if (v.dec_vocab <= 0 || v.dec_vocab > 65536)
        throw std::runtime_error("cohere: dec_vocab must be in [1, 65536]");
    if (v.eos_id < 0 || v.eos_id >= v.dec_vocab || v.nospeech_id < 0 || v.nospeech_id >= v.dec_vocab ||
        v.eos_id == v.nospeech_id) {
        throw std::runtime_error("cohere: invalid eos_id / nospeech_id");
    }
    const bool has_pieces = !v.raw_pieces.empty();
    if (has_pieces && int(v.raw_pieces.size()) != v.dec_vocab)
        throw std::runtime_error("cohere: raw_pieces size mismatch");
    for (const auto &[tok, tid] : v.control_ids) {
        if (tid < 0 || tid >= v.dec_vocab)
            throw std::runtime_error("cohere: control token id out of range for " + tok);
        if (has_pieces && v.raw_pieces[size_t(tid)] != tok)
            throw std::runtime_error("cohere: control_ids mismatch against vocabulary piece for " + tok);
    }
    if (const auto it = v.control_ids.find("<|endoftext|>"); it != v.control_ids.end() && it->second != v.eos_id)
        throw std::runtime_error("cohere: eos_id mismatches <|endoftext|> control token");
    if (const auto it = v.control_ids.find("<|nospeech|>"); it != v.control_ids.end() && it->second != v.nospeech_id)
        throw std::runtime_error("cohere: nospeech_id mismatches <|nospeech|> control token");
    if (has_pieces) {
        if (v.raw_pieces[size_t(v.eos_id)] != "<|endoftext|>")
            throw std::runtime_error("cohere: vocabulary piece at eos_id is not <|endoftext|>");
        if (v.raw_pieces[size_t(v.nospeech_id)] != "<|nospeech|>")
            throw std::runtime_error("cohere: vocabulary piece at nospeech_id is not <|nospeech|>");
    }
}

template <typename Vec> inline size_t vec_capacity_bytes(const Vec &v) noexcept {
    return v.capacity() * sizeof(typename Vec::value_type);
}

template <typename T> inline size_t vec_capacity_bytes(const SharedScratchVec<T> &v) noexcept {
    return v.capacity_bytes();
}

template <typename Vec> inline void release_vector(Vec &v) noexcept { Vec().swap(v); }

template <typename T> inline void release_vector(SharedScratchVec<T> &v) noexcept {
    ScratchVec<uint8_t>().swap(v.raw);
}

template <typename ScratchT, typename Fn> inline void visit_decoder_scratch(ScratchT &sc, Fn &&fn) noexcept {
    fn(sc.cross_k);
    fn(sc.cross_v);
    fn(sc.self_k);
    fn(sc.self_v);
    fn(sc.logits);
    fn(sc.scores);
    fn(sc.cross_scores);
    fn(sc.cos_tab);
    fn(sc.q_buf);
    fn(sc.xp_buf);
    fn(sc.pf_s);
    fn(sc.pf_b8);
    fn(sc.pf_x);
    fn(sc.attn_cat);
    fn(sc.pf_gu);
    fn(sc.token_attn);
    fn(sc.history);
    fn(sc.gen_ids);
    fn(sc.gen_probs);
    fn(sc.gen_margins);
    fn(sc.dp);
    fn(sc.back);
    fn(sc.onset_f);
    fn(sc.l0_prompt_x);
    fn(sc.l0_prompt_k);
    fn(sc.l0_prompt_v);
    fn(sc.logit_tiles);
}

constexpr dsp::MelSpec kCohereMelSpec{
    preemphasis,
    log_guard,
    norm_eps,
    dsp::PadMode::zero,
    true,
    2 * hop,
    "cohere: non-finite mel spectrogram",
};

constexpr bool is_cohere_punct_cp(uint32_t cp) noexcept {
    if (cp < 0x80u) {
        return cp == '.' || cp == ',' || cp == '!' || cp == '?' || cp == ';' || cp == ':' || cp == '(' || cp == ')' ||
               cp == '[' || cp == ']' || cp == '"' || cp == '\'';
    }
    return cp == 0x00A1u || cp == 0x00ABu || cp == 0x00BBu || cp == 0x00BFu || cp == 0x060Cu || cp == 0x061Bu ||
           cp == 0x061Fu || (cp >= 0x2018u && cp <= 0x201Fu) || cp == 0x2026u || cp == 0x2039u || cp == 0x203Au ||
           cp == 0x3001u || cp == 0x3002u || (cp >= 0x300Cu && cp <= 0x300Fu) || cp == 0xFF01u || cp == 0xFF08u ||
           cp == 0xFF09u || cp == 0xFF0Cu || cp == 0xFF1Au || cp == 0xFF1Bu || cp == 0xFF1Fu;
}

constexpr bool is_punct_only_slice(std::string_view s) noexcept {
    for (size_t pos = 0; pos < s.size();) {
        if (!is_cohere_punct_cp(decode_utf8_advance(s, pos)))
            return false;
    }
    return true;
}

static_assert(is_punct_only_slice("...\xE2\x80\x9D") && !is_punct_only_slice("a."));

constexpr bool is_word_space_byte(char ch) noexcept {
    return ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r';
}

// --- Unified Span-Based Cohere GQA Decoder Session ---

struct RawWord {
    std::string text;
    double log_prob_sum = 0.0;
    size_t n_toks = 0;
    size_t lexical_toks = 0;
    float min_margin = 1.f;
    double punct_log_prob_sum = 0.0;
    size_t punct_n_toks = 0;
    float punct_min_margin = 1.f;
    int onset_step = -1;
    int last_step = -1;
    int last_lexical_step = -1;
};

struct DecodeSession {
    const CohereDecoder &dec;
    simd::LaneTeam &team;
    CohereDecoder::Scratch &sc;
    int valid_t;
    int active_frames;
    int prompt_len;
    int max_gen;
    bool clean_mode;

    int n_layers = dec.vocab.dec_layers;
    int d_dec = dec.vocab.dec_hidden;
    int d_enc = dec.vocab.enc_hidden;
    int q_heads = dec.vocab.dec_q_heads;
    int kv_heads = dec.vocab.dec_kv_heads;
    int hd = dec.vocab.dec_head_dim;
    int half_hd = hd / 2;
    int gqa_group = q_heads / kv_heads;
    int d_ffn = dec.vocab.dec_ffn;
    int n_vocab = dec.vocab.dec_vocab;
    int qkv_dim = (q_heads + 2 * kv_heads) * hd;
    int cq_dim = q_heads * hd;
    int max_pos = prompt_len + max_gen;
    int align_layer = n_layers >= 2 ? (n_layers / 2) : 0;
    bool has_rope_table = dec.rope_cos.size() >= size_t(max_pos) * size_t(half_hd) &&
                          dec.rope_sin.size() >= size_t(max_pos) * size_t(half_hd);
    float eps = dec.vocab.rms_norm_eps;
    float inv_sqrt_hd = 1.f / std::sqrt(float(hd));
    size_t cross_score_stride = align_up_32(size_t(valid_t));
    size_t dec_blocks = simd::act_blocks(size_t(d_dec));
    size_t cq_blocks = simd::act_blocks(size_t(cq_dim));
    size_t enc_blocks = simd::act_blocks(size_t(d_enc));
    size_t ffn_blocks = simd::act_blocks(size_t(d_ffn));
    size_t max_pf_blocks = std::max({dec_blocks, cq_blocks, ffn_blocks});
    size_t n_logit_tiles = (size_t(n_vocab) + simd::hook_row_tile - 1u) / simd::hook_row_tile;

    const CohereHotwordTrie *hotwords = nullptr;
    const std::array<int, 6> *prompt_ids = nullptr;
    int hw_state = 0;

    DecodeSession(const CohereDecoder &d, simd::LaneTeam &t, CohereDecoder::Scratch &s, int vt, int act_f, int plen,
                  int mgen, bool clean, const CohereHotwordTrie *hw = nullptr,
                  const std::array<int, 6> *pids = nullptr) noexcept
        : dec(d), team(t), sc(s), valid_t(vt), active_frames(act_f), prompt_len(plen), max_gen(mgen),
          clean_mode(clean), hotwords(hw), prompt_ids(pids) {}

    void reserve_scratch(int pf_cap, int verif_cap, bool reuse_cross_kv = false) {
        // Size scratch deterministically from valid_t (never draft_count) so repeated decode() calls with
        // non-increasing valid_t incur zero heap reallocations regardless of speculative draft length.
        // Phase-1 cross_kv temporaries alias sc.logits (float) and sc.q_buf (int8_t), while all intra-sublayer
        // FP32 activations (norm, QKV, cross-Q, O/down projections, SwiGLU gate+up) share sc.pf_gu across disjoint
        // liveness intervals, eliminating 20 redundant scratch vectors and > 2.5 MiB of dirty heap RAM.
        const size_t kv_tmp_floats = size_t(valid_t) * (size_t(2 * q_heads * hd) + enc_blocks);
        const size_t q_buf_bytes =
            std::max(size_t(pf_cap) * size_t(std::max({d_dec, cq_dim, d_ffn})), size_t(valid_t) * size_t(d_enc));
        const size_t work_stride = size_t(std::max({2 * d_ffn, qkv_dim, cq_dim, d_dec}));

        const size_t cross_kv_elems = size_t(n_layers) * size_t(q_heads) * size_t(valid_t) * size_t(hd);
        if (!reuse_cross_kv) {
            sc.cached_cross_kv_owner = nullptr;
            sc.cached_cross_kv_epoch = 0;
            sc.cached_cross_kv_valid_t = 0;
            dsp::reset_buf(sc.cross_k, cross_kv_elems);
            dsp::reset_buf(sc.cross_v, cross_kv_elems);
        }
        dsp::reset_buf(sc.self_k, size_t(n_layers) * size_t(kv_heads) * size_t(max_pos) * size_t(hd));
        dsp::reset_buf(sc.self_v, size_t(n_layers) * size_t(kv_heads) * size_t(max_pos) * size_t(hd));
        dsp::reserve_buf(sc.l0_prompt_x, size_t(prompt_len) * size_t(d_dec));
        dsp::reserve_buf(sc.l0_prompt_k, size_t(kv_heads) * size_t(prompt_len) * size_t(hd));
        dsp::reserve_buf(sc.l0_prompt_v, size_t(kv_heads) * size_t(prompt_len) * size_t(hd));
        dsp::reset_buf(sc.logit_tiles, n_logit_tiles * size_t(verif_cap));
        const size_t cross_score_slots =
            (valid_t > 128 && team.lanes() > 1) ? std::max<size_t>(team.lanes(), size_t(1)) * size_t(q_heads)
                                                : size_t(q_heads);
        const size_t sa_score_slots = (gqa_group == 2 && (q_heads % 2) == 0) ? 2u : 1u;
        dsp::reset_buf(sc.logits, std::max(size_t(verif_cap) * size_t(n_vocab), kv_tmp_floats));
        dsp::reset_buf(sc.scores, sa_score_slots * align_up_32(size_t(max_pos)));
        dsp::reset_buf(sc.cross_scores, cross_score_slots * cross_score_stride);
        dsp::reset_buf(sc.cos_tab, size_t(hd));
        dsp::reset_buf(sc.q_buf, q_buf_bytes);
        dsp::reset_buf(sc.xp_buf, q_buf_bytes + 128u);
        dsp::reset_buf(sc.pf_s, size_t(pf_cap) * max_pf_blocks);
        dsp::reset_buf(sc.pf_b8, std::max(size_t(pf_cap) * max_pf_blocks, size_t(valid_t) * enc_blocks));
        dsp::reset_buf(sc.pf_x, size_t(pf_cap) * size_t(d_dec));
        dsp::reset_buf(sc.attn_cat, size_t(pf_cap) * size_t(std::max(d_dec, cq_dim)));
        dsp::reset_buf(sc.pf_gu, size_t(pf_cap) * work_stride);
        dsp::reset_buf(sc.token_attn, size_t(max_gen) * size_t(valid_t));

        sc.history.clear();
        sc.history.reserve(size_t(max_pos));
        sc.gen_ids.clear();
        sc.gen_ids.reserve(size_t(max_gen));
        sc.gen_probs.clear();
        sc.gen_probs.reserve(size_t(max_gen));
        sc.gen_margins.clear();
        sc.gen_margins.reserve(size_t(max_gen));
        sc.hotword_hits = 0;
        sc.draft_offered = 0;
        sc.draft_accepted = 0;
        sc.decoder_steps = 0;
        sc.cross_kv_reuses = 0;
        sc.l0_prompt_reuses = 0;
    }

    // Selects prefetcher-optimal single-token GEMV or L1D-tiled GEMM for both Matrix8 and Q4_b64 Matrix4 projections.
    void linear8_b64(simd::Matrix8View m, const int8_t *x, const float *x_scales, int batch, float *y,
                     simd::RowChunkHook hook = nullptr, void *hook_ctx = nullptr) {
        if (batch == 1)
            team.gemv8_b64(m, x, x_scales, y, hook, hook_ctx);
        else
            team.gemm8_b64(m, x, x_scales, size_t(batch), y, hook, hook_ctx);
    }

    void linear_b64(const CohereLinear &m, const int8_t *x, const float *x_scales, const int32_t *x_bias8, int batch,
                    float *y, simd::RowChunkHook hook = nullptr, void *hook_ctx = nullptr,
                    size_t q4_hook_tile = simd::hook_row_tile, const int8_t *prepacked_xp = nullptr) {
        switch (m.kind) {
        case CohereLinear::Kind::i8:
            linear8_b64(m.m8.view(), x, x_scales, batch, y, hook, hook_ctx);
            return;
        case CohereLinear::Kind::q4:
            if (batch == 1)
                simd::team_gemv4_b64_hook(team, m.m4.view(), x, x_scales, x_bias8, y, hook, hook_ctx);
            else
                simd::team_gemm4_b64_scratch(team, m.m4.view(), x, x_scales, x_bias8, size_t(batch), y,
                                             sc.xp_buf.data(), sc.xp_buf.size(), hook, hook_ctx,
                                             simd::GemmIsa::auto_dispatch, q4_hook_tile, prepacked_xp);
            return;
        }
    }

    void quantize_norm_rows_b64(const float *x_rows, const float *norm_w, int rows, bool keep_norm = false,
                                bool emit_bias8 = true) {
        parallel_for_checked(
            team, rows, (!keep_norm && rows >= 4) || rows >= 16,
            "cohere: non-finite activation during RMSNorm quantization", [&](int row_i) {
                float *norm_dst = keep_norm ? (sc.pf_gu.data() + size_t(row_i) * size_t(d_dec)) : nullptr;
                int32_t *b8_dst = emit_bias8 ? (sc.pf_b8.data() + size_t(row_i) * dec_blocks) : nullptr;
                rmsnorm_and_quantize_b64(x_rows + size_t(row_i) * size_t(d_dec), norm_w, size_t(d_dec), eps, norm_dst,
                                         sc.q_buf.data() + size_t(row_i) * size_t(d_dec),
                                         sc.pf_s.data() + size_t(row_i) * dec_blocks, b8_dst);
            });
    }

    void add_quantize_norm_rows_b64(float *x_rows, const float *delta_rows, const float *norm_w, int rows,
                                    bool keep_norm = false, bool emit_bias8 = true) {
        parallel_for_checked(
            team, rows, (!keep_norm && rows >= 4) || rows >= 16,
            "cohere: non-finite activation during RMSNorm quantization", [&](int row_i) {
                float *norm_dst = keep_norm ? (sc.pf_gu.data() + size_t(row_i) * size_t(d_dec)) : nullptr;
                int32_t *b8_dst = emit_bias8 ? (sc.pf_b8.data() + size_t(row_i) * dec_blocks) : nullptr;
                add_rmsnorm_and_quantize_b64(x_rows + size_t(row_i) * size_t(d_dec),
                                             delta_rows + size_t(row_i) * size_t(d_dec), norm_w, size_t(d_dec), eps,
                                             norm_dst, sc.q_buf.data() + size_t(row_i) * size_t(d_dec),
                                             sc.pf_s.data() + size_t(row_i) * dec_blocks, b8_dst);
            });
    }

    void rope_for(int pos, const float *&c_ptr, const float *&s_ptr) {
        if (has_rope_table) {
            c_ptr = dec.rope_cos.data() + size_t(pos) * size_t(half_hd);
            s_ptr = dec.rope_sin.data() + size_t(pos) * size_t(half_hd);
            return;
        }
        float *c_dst = sc.cos_tab.data();
        float *s_dst = c_dst + size_t(half_hd);
        for (int j = 0; j < half_hd; ++j) {
            const double angle = double(pos) * double(dec.rope_inv_freq[size_t(j)]);
            c_dst[j] = float(std::cos(angle));
            s_dst[j] = float(std::sin(angle));
        }
        c_ptr = c_dst;
        s_ptr = s_dst;
    }

    void precompute_cross_kv(const float *enc_row) {
        const size_t kv_stride = size_t(2 * q_heads * hd);
        int8_t *enc_q = sc.q_buf.data();
        float *kv_tmp = sc.logits.data();
        float *enc_s = kv_tmp + size_t(valid_t) * kv_stride;
        int32_t *enc_b8 = sc.pf_b8.data();

        parallel_for_checked(
            team, valid_t, valid_t >= 32, "cohere: non-finite encoder activation during cross-KV quantization",
            [&](int t) {
                (void)simd::quantize_vec_b64(enc_row + size_t(t) * size_t(d_enc), enc_q + size_t(t) * size_t(d_enc),
                                             enc_s + size_t(t) * enc_blocks, enc_b8 + size_t(t) * enc_blocks,
                                             size_t(d_enc));
            });
        const size_t head_stride = size_t(valid_t) * size_t(hd);
        constexpr size_t kMaxLatchedHeads = 32u;
        struct alignas(128) HeadLatch {
            std::atomic<uint32_t> ready_rows{0};
        };
        struct CrossKvHookCtx {
            const float *kv_buf;
            const float *kn_w;
            float16_t *k_dst;
            float16_t *v_dst;
            size_t row_stride;
            size_t h_stride;
            int n_frames;
            int n_qh;
            int head_d;
            float norm_eps_v;
            alignas(128) std::atomic<bool> kv_ok{true};
            std::array<HeadLatch, kMaxLatchedHeads> k_latches{};
        };
        const auto cross_kv_hook = [](void *raw, size_t /*lane*/, size_t r0, size_t r1) {
            auto &c = *static_cast<CrossKvHookCtx *>(raw);
            if (r1 <= r0)
                return;
            const size_t hd_sz = size_t(c.head_d);
            const size_t qh_cnt = size_t(c.n_qh);
            bool ok = true;
            for (size_t s0 = r0; s0 < r1;) {
                const size_t h = s0 / hd_sz;
                const size_t h_base = h * hd_sz;
                const size_t s1 = std::min(r1, h_base + hd_sz);
                const size_t seg_len = s1 - s0;
                if (h < qh_cnt) {
                    assert(seg_len == hd_sz || h < kMaxLatchedHeads);
                    const bool head_complete =
                        (seg_len == hd_sz) ||
                        (c.k_latches[h].ready_rows.fetch_add(uint32_t(seg_len), std::memory_order_acq_rel) +
                             uint32_t(seg_len) ==
                         uint32_t(hd_sz));
                    if (head_complete) {
                        float16_t *k_head = c.k_dst + h * c.h_stride;
                        for (int t = 0; t < c.n_frames; ++t) {
                            if (!rmsnorm_to_f16(c.kv_buf + size_t(t) * c.row_stride + h_base, c.kn_w, hd_sz,
                                                c.norm_eps_v, k_head + size_t(t) * hd_sz)) {
                                ok = false;
                            }
                        }
                    }
                } else {
                    const size_t vh = h - qh_cnt;
                    const size_t col_off = s0 - h_base;
                    float16_t *v_head = c.v_dst + vh * c.h_stride + col_off;
                    for (int t = 0; t < c.n_frames; ++t) {
                        if (!ane_io::to_f16(c.kv_buf + size_t(t) * c.row_stride + s0, v_head + size_t(t) * hd_sz,
                                            seg_len)) {
                            ok = false;
                        }
                    }
                }
                s0 = s1;
            }
            if (!ok)
                c.kv_ok.store(false, std::memory_order_relaxed);
        };

        bool any_q4_cross_kv = false;
        for (int l = 0; l < n_layers; ++l) {
            if (dec.layers[size_t(l)].cross_kv.kind == CohereLinear::Kind::q4) {
                any_q4_cross_kv = true;
                break;
            }
        }
        // Pre-pack immutable enc_q [valid_t, d_enc] FEAT_I8MM 2x8 panels once across all 48 decoder layers (-97.9% packs).
        const int8_t *const enc_xp_packed =
            (any_q4_cross_kv && valid_t >= 8)
                ? simd::prepack_gemm4_x_panels(team, size_t(d_enc), enc_q, size_t(valid_t), sc.xp_buf.data(),
                                               sc.xp_buf.size())
                : nullptr;

        for (int l = 0; l < n_layers; ++l) {
            const auto &ly = dec.layers[size_t(l)];
            float16_t *k_layer = sc.cross_k.data() + size_t(l) * size_t(q_heads) * head_stride;
            float16_t *v_layer = sc.cross_v.data() + size_t(l) * size_t(q_heads) * head_stride;
            const bool use_subhead_q4_tile =
                ly.cross_kv.kind == CohereLinear::Kind::q4 && valid_t > 1 && size_t(q_heads) <= kMaxLatchedHeads &&
                hd >= 32 && (size_t(hd) % 32u) == 0u;
            const size_t q4_tile = use_subhead_q4_tile ? size_t(32u) : simd::hook_row_tile;
            const bool can_fuse_kv =
                hd > 0 && (use_subhead_q4_tile || (simd::hook_row_tile % size_t(hd)) == 0u ||
                           kv_stride <= simd::hook_row_tile);
            if (can_fuse_kv) {
                CrossKvHookCtx hook_ctx{kv_tmp,     ly.cross_kn.data(), k_layer, v_layer, kv_stride,
                                        head_stride, valid_t,           q_heads, hd,      eps};
                linear_b64(ly.cross_kv, enc_q, enc_s, enc_b8, valid_t, kv_tmp, cross_kv_hook, &hook_ctx, q4_tile,
                           enc_xp_packed);
                if (!hook_ctx.kv_ok.load(std::memory_order_relaxed))
                    throw std::runtime_error("cohere: non-finite or out-of-range cross-attention KV");
                continue;
            }
            linear_b64(ly.cross_kv, enc_q, enc_s, enc_b8, valid_t, kv_tmp, nullptr, nullptr, simd::hook_row_tile,
                       enc_xp_packed);
            std::atomic<bool> kv_ok{true};
            parallel_for_heads(team, q_heads, valid_t >= 8, [&](int qh) {
                float16_t *k_head = k_layer + size_t(qh) * head_stride;
                float16_t *v_head = v_layer + size_t(qh) * head_stride;
                bool ok = true;
                for (int t = 0; t < valid_t; ++t) {
                    const float *row = kv_tmp + size_t(t) * kv_stride;
                    const float *v_src = row + size_t(q_heads * hd);
                    const size_t t_off = size_t(t) * size_t(hd);
                    if (!rmsnorm_to_f16(row + size_t(qh * hd), ly.cross_kn.data(), size_t(hd), eps, k_head + t_off))
                        ok = false;
                    if (!ane_io::to_f16(v_src + size_t(qh * hd), v_head + t_off, size_t(hd)))
                        ok = false;
                }
                if (!ok)
                    kv_ok.store(false, std::memory_order_relaxed);
            });
            if (!kv_ok.load(std::memory_order_relaxed))
                throw std::runtime_error("cohere: non-finite or out-of-range cross-attention KV");
        }
    }

    void apply_qk_rope_and_cache(int l, int pos, float *q_ptr, bool norm_q, const float *c_tab, const float *s_tab) {
        const auto &ly = dec.layers[size_t(l)];
        float *k_ptr = q_ptr + size_t(q_heads * hd);
        const float *v_ptr = k_ptr + size_t(kv_heads * hd);
        if (norm_q) {
            for (int qh = 0; qh < q_heads; ++qh) {
                float *qh_vec = q_ptr + size_t(qh * hd);
                rmsnorm_and_rope_vec(qh_vec, qh_vec, ly.self_qn.data(), c_tab, s_tab, hd, eps);
            }
        }
        for (int kh = 0; kh < kv_heads; ++kh) {
            const float *kh_vec = k_ptr + size_t(kh * hd);
            const size_t cache_off =
                ((size_t(l) * size_t(kv_heads) + size_t(kh)) * size_t(max_pos) + size_t(pos)) * size_t(hd);
            if (!rmsnorm_and_rope_to_f16(kh_vec, sc.self_k.data() + cache_off, ly.self_kn.data(), c_tab, s_tab, hd,
                                         eps)) {
                throw std::runtime_error("cohere: non-finite or out-of-range self-attention K");
            }
            if (!ane_io::to_f16(v_ptr + size_t(kh * hd), sc.self_v.data() + cache_off, size_t(hd)))
                throw std::runtime_error("cohere: non-finite or out-of-range self-attention V");
        }
    }

    void run_self_attn(int l, int seq_len, const float *q_ptr, float *attn_out, float *scores_buf) {
        if (gqa_group == 2 && (q_heads % 2) == 0) {
            const size_t pair_stride = align_up_32(size_t(seq_len));
            float *s0 = scores_buf;
            float *s1 = scores_buf + pair_stride;
            for (int kh = 0; kh < kv_heads; ++kh) {
                const int qh = 2 * kh;
                const size_t kv_off = (size_t(l) * size_t(kv_heads) + size_t(kh)) * size_t(max_pos) * size_t(hd);
                const float *q0 = q_ptr + size_t(qh * hd);
                const float *q1 = q0 + hd;
                attn_scores_gqa2_neon(q0, q1, sc.self_k.data() + kv_off, seq_len, hd, inv_sqrt_hd, s0, s1);
                if (!softmax_inplace(s0, seq_len) || !softmax_inplace(s1, seq_len))
                    throw std::runtime_error("cohere: non-finite self-attention scores");
                float *o0 = attn_out + size_t(qh * hd);
                float *o1 = o0 + hd;
                weighted_sum_gqa2_neon(s0, s1, sc.self_v.data() + kv_off, seq_len, hd, o0, o1);
            }
            return;
        }
        for (int qh = 0; qh < q_heads; ++qh) {
            const int kh = qh / gqa_group;
            const size_t kv_off = (size_t(l) * size_t(kv_heads) + size_t(kh)) * size_t(max_pos) * size_t(hd);
            attn_scores_neon(q_ptr + size_t(qh * hd), sc.self_k.data() + kv_off, seq_len, hd, inv_sqrt_hd, scores_buf);
            if (!softmax_inplace(scores_buf, seq_len))
                throw std::runtime_error("cohere: non-finite self-attention scores");
            weighted_sum_rows_neon(scores_buf, sc.self_v.data() + kv_off, seq_len, hd, attn_out + size_t(qh * hd));
        }
    }

    void run_cross_attn_with_buf(int l, float *align_dst, float *cq_ptr, const float *cross_qn, float *attn_out,
                                 float *scores_buf, size_t score_stride, bool parallel_heads = false) {
        const size_t head_stride = size_t(valid_t) * size_t(hd);
        const float16_t *ck_layer = sc.cross_k.data() + size_t(l) * size_t(q_heads) * head_stride;
        const float16_t *cv_layer = sc.cross_v.data() + size_t(l) * size_t(q_heads) * head_stride;
        const bool per_head_scores = parallel_heads || (align_dst != nullptr);

        std::atomic<bool> head_ok{true};
        parallel_for_heads(team, q_heads, parallel_heads, [&](int qh) {
            float *cq_vec = cq_ptr + size_t(qh * hd);
            rmsnorm_inplace(cq_vec, cross_qn, size_t(hd), eps);
            float *h_scores = scores_buf + (per_head_scores ? size_t(qh) * score_stride : 0u);
            attn_scores_neon(cq_vec, ck_layer + size_t(qh) * head_stride, valid_t, hd, inv_sqrt_hd, h_scores);
            if (!softmax_inplace(h_scores, valid_t)) {
                head_ok.store(false, std::memory_order_relaxed);
                return;
            }
            weighted_sum_rows_neon(h_scores, cv_layer + size_t(qh) * head_stride, valid_t, hd,
                                   attn_out + size_t(qh * hd));
        });
        if (!head_ok.load(std::memory_order_relaxed))
            throw std::runtime_error("cohere: non-finite cross-attention scores");
        if (align_dst) {
            const float inv_qh = 1.f / float(q_heads);
            if (q_heads == 8) {
                const float *s0 = scores_buf + 0u * score_stride, *s1 = scores_buf + 1u * score_stride;
                const float *s2 = scores_buf + 2u * score_stride, *s3 = scores_buf + 3u * score_stride;
                const float *s4 = scores_buf + 4u * score_stride, *s5 = scores_buf + 5u * score_stride;
                const float *s6 = scores_buf + 6u * score_stride, *s7 = scores_buf + 7u * score_stride;
                const float32x4_t vinv = vdupq_n_f32(inv_qh);
                int t = 0;
                for (; t + 4 <= valid_t; t += 4) {
                    const float32x4_t sum0 = vaddq_f32(vaddq_f32(vld1q_f32(s0 + t), vld1q_f32(s1 + t)),
                                                       vaddq_f32(vld1q_f32(s2 + t), vld1q_f32(s3 + t)));
                    const float32x4_t sum1 = vaddq_f32(vaddq_f32(vld1q_f32(s4 + t), vld1q_f32(s5 + t)),
                                                       vaddq_f32(vld1q_f32(s6 + t), vld1q_f32(s7 + t)));
                    vst1q_f32(align_dst + t, vfmaq_f32(vld1q_f32(align_dst + t), vaddq_f32(sum0, sum1), vinv));
                }
                for (; t < valid_t; ++t) {
                    align_dst[t] += (s0[t] + s1[t] + s2[t] + s3[t] + s4[t] + s5[t] + s6[t] + s7[t]) * inv_qh;
                }
            } else {
                for (int qh = 0; qh < q_heads; ++qh) {
                    const float *h_scores = scores_buf + size_t(qh) * score_stride;
                    for (int t = 0; t < valid_t; ++t)
                        align_dst[size_t(t)] += h_scores[t] * inv_qh;
                }
            }
        }
    }

    void run_cross_attn(int l, float *align_dst, float *cq_ptr, const float *cross_qn, float *attn_out,
                        bool parallel_heads) {
        run_cross_attn_with_buf(l, align_dst, cq_ptr, cross_qn, attn_out, sc.cross_scores.data(), cross_score_stride,
                                parallel_heads);
    }

    // Guard against degenerate periodic repetition loops (periods 1..8) within generated tokens.
    // Clean mode trims at 4x (p<=4) / 3x (p>4), and also trims 2x acoustic stutters (p=1..4) when the second
    // repetition's mean L2 cross-attention centroid fails to advance (> 0.0 encoder frames); verbatim mode
    // preserves intentional repetitions up to an emergency 6x cap.
    bool trim_repetition_loop() {
        const size_t g_sz = sc.gen_ids.size();
        const auto step_centroid = [&](size_t step_idx) noexcept -> double {
            const float *attn = sc.token_attn.data() + step_idx * size_t(valid_t);
            double num = 0.0;
            for (int t = 0; t < valid_t; ++t)
                num += double(t) * double(attn[t]);
            return num;
        };
        const auto period_mean_centroid = [&](size_t end_excl, size_t p) noexcept -> double {
            double sum = 0.0;
            for (size_t k = end_excl - p; k < end_excl; ++k)
                sum += step_centroid(k);
            return sum / double(p);
        };
        for (size_t p = 1; p <= 8; ++p) {
            const size_t reps = clean_mode ? (p <= 4 ? 4u : 3u) : 6u;
            if (g_sz < reps * p)
                continue;
            const size_t cmp = (reps - 1) * p;
            bool match = true;
            for (size_t off = 0; off < cmp; ++off) {
                if (sc.gen_ids[g_sz - 1 - off] != sc.gen_ids[g_sz - 1 - p - off]) {
                    match = false;
                    break;
                }
            }
            if (match && period_mean_centroid(g_sz, p) <= period_mean_centroid(g_sz - p, p)) {
                const size_t trimmed = g_sz - cmp;
                sc.gen_ids.resize(trimmed);
                sc.gen_probs.resize(trimmed);
                sc.gen_margins.resize(trimmed);
                sc.history.resize(size_t(prompt_len) + trimmed);
                return true;
            }
        }
        if (clean_mode) {
            for (size_t p = 1; p <= 4; ++p) {
                if (g_sz < 2u * p)
                    continue;
                bool match = true;
                for (size_t off = 0; off < p; ++off) {
                    if (sc.gen_ids[g_sz - 1 - off] != sc.gen_ids[g_sz - 1 - p - off]) {
                        match = false;
                        break;
                    }
                }
                if (match && period_mean_centroid(g_sz, p) <= period_mean_centroid(g_sz - p, p)) {
                    const size_t trimmed = g_sz - p;
                    sc.gen_ids.resize(trimmed);
                    sc.gen_probs.resize(trimmed);
                    sc.gen_margins.resize(trimmed);
                    sc.history.resize(size_t(prompt_len) + trimmed);
                    return true;
                }
            }
        }
        return false;
    }

    // Step-0 Bayes null-hypothesis dominance check on short cold-onset snippets (<= 480 ms = 6 active frames):
    // if H_0 = {<|endoftext|>, <|nospeech|>} carries >= posterior mass than the top lexical token (or <= 400 ms
    // step-0 lexical mass is < 0.35 while H_0 >= 0.15), abstain rather than rolling BOS LM completion ("Thank you.").
    bool step0_null_dominates(const float *logits_row, const LogitSummary &ls, float p1) const noexcept {
        if (active_frames > 6 || ls.z_sum <= 0.0)
            return false;
        const float eos_d = logits_row[size_t(dec.vocab.eos_id)] - ls.best_logit;
        const float ns_d = logits_row[size_t(dec.vocab.nospeech_id)] - ls.best_logit;
        const double null_mass =
            (eos_d > -22.f ? double(std::exp(eos_d)) : 0.0) + (ns_d > -22.f ? double(std::exp(ns_d)) : 0.0);
        const float p_null = float(null_mass / ls.z_sum);
        return p_null >= p1 || (active_frames <= 5 && p1 < 0.35f && p_null >= 0.15f);
    }

    // Applies exact FP32 special-token logit overrides (or consumes fused worker-lane summaries), optional
    // acoustically gated Aho-Corasick hotword shallow fusion, selects greedy argmax, and returns true on terminal stop.
    bool commit_step(float *logits_row, const float *norm_row, const LogitSummary *precomputed = nullptr) {
        LogitSummary ls{};
        if (precomputed) {
            ls = *precomputed;
            if (!ls.valid || !std::isfinite(ls.best_logit))
                throw std::runtime_error("cohere: non-finite decoder logits");
            assert(ls.best_id >= 0 && ls.z_sum >= 1.0);
            if (ls.best_id < 0 || !(ls.z_sum >= 1.0))
                throw std::runtime_error("cohere: invalid logit summary");
        } else {
            for (size_t i = 0; i < dec.special_embeds.ids.size(); ++i) {
                const int tid = int(dec.special_embeds.ids[i]);
                if (tid < n_vocab && std::isfinite(logits_row[size_t(tid)])) {
                    logits_row[size_t(tid)] =
                        dot_neon(norm_row, dec.special_embeds.vecs.data() + i * size_t(d_dec), d_dec);
                }
            }
            ls = summarize_logits_chunked(logits_row, n_vocab, int(simd::hook_row_tile));
            if (!std::isfinite(ls.best_logit))
                throw std::runtime_error("cohere: non-finite decoder logits");
        }
        if (ls.best_id == dec.vocab.eos_id || ls.best_id == dec.vocab.nospeech_id)
            return true;

        const float raw_p1 = ls.z_sum > 0.0 ? float(1.0 / ls.z_sum) : 1.f;
        const float raw_p2 = ls.z_sum > 0.0 ? float(double(std::exp(ls.second_logit - ls.best_logit)) / ls.z_sum) : 0.f;
        if (sc.gen_ids.empty() && step0_null_dominates(logits_row, ls, raw_p1))
            return true;

        float p1 = raw_p1;
        float p2 = raw_p2;
        if (hotwords && hotwords->has_trie()) {
            std::array<CohereHotwordTrie::Boost, 64> boosts{};
            const size_t nb = hotwords->collect_boosts(hw_state, boosts.data(), boosts.size());
            const float gate_margin = hw_state == 0 ? 5.0f : 8.0f;
            const float floor_logit = ls.best_logit - gate_margin;
            bool modified = false;
            for (size_t b = 0; b < nb; ++b) {
                const int tid = boosts[b].token_id;
                if (tid >= 0 && tid < n_vocab && !dec.vocab.is_special[size_t(tid)] &&
                    logits_row[size_t(tid)] >= floor_logit) {
                    logits_row[size_t(tid)] += boosts[b].delta;
                    modified = true;
                }
            }
            if (modified) {
                ls = summarize_logits_chunked(logits_row, n_vocab, int(simd::hook_row_tile));
                if (!std::isfinite(ls.best_logit))
                    throw std::runtime_error("cohere: non-finite decoder logits");
                if (ls.best_id == dec.vocab.eos_id || ls.best_id == dec.vocab.nospeech_id)
                    return true;
                p1 = ls.z_sum > 0.0 ? float(1.0 / ls.z_sum) : 1.f;
                p2 = ls.z_sum > 0.0 ? float(double(std::exp(ls.second_logit - ls.best_logit)) / ls.z_sum) : 0.f;
            }
            hw_state = hotwords->advance(hw_state, ls.best_id);
        }

        sc.gen_ids.push_back(ls.best_id);
        sc.gen_probs.push_back(std::clamp(p1, 0.f, 1.f));
        sc.gen_margins.push_back(std::clamp(p1 - p2, 0.f, 1.f));
        sc.history.push_back(ls.best_id);
        return trim_repetition_loop();
    }

    // Unified causal transformer forward + greedy verification for both multi-token prefill/draft spans and 1-token steps.
    bool step_span(int base_pos, int span_len, int out_offset, const int *draft_ids, int draft_len) {
        ++sc.decoder_steps;
        float *work = sc.pf_gu.data();
        bool self_norm_ready = false;
        bool final_norm_ready = false;
        for (int l = 0; l < n_layers; ++l) {
            bool cross_norm_ready = false;
            const auto &ly = dec.layers[size_t(l)];
            const int post_off = (l == n_layers - 1) ? out_offset : 0;
            const int post_cnt = span_len - post_off;
            float *x_post = sc.pf_x.data() + size_t(post_off) * size_t(d_dec);

            // a) Self-attention: QKV over full span_len (populating causal KV cache), O over active post_cnt tail.
            // Layer-0 self-attention precedes Layer-0 cross-attention, so positions [0..prompt_len) depend exclusively
            // on the 6-token prompt (independent of enc_row and draft_ids). Because block-64 FP64 GEMV/GEMM kernels
            // (including FEAT_I8MM 4x8 Q4_b64) accumulate each token independently in exact IEEE-754 float64 and store
            // self_k/self_v in IEEE binary16, reusing L0 prompt residual + FP16 K/V (24 KiB at 8 KV heads) across
            // utterances/ticks with identical prompt tokens is 0-ULP bit-exact for both draft_len == 0 and draft_len > 0.
            const size_t sa_score_slots = (gqa_group == 2 && (q_heads % 2) == 0) ? 2u : 1u;
            const size_t prompt_x_elems = size_t(prompt_len) * size_t(d_dec);
            const size_t prompt_kv_head_elems = size_t(prompt_len) * size_t(hd);
            const size_t prompt_kv_elems = size_t(kv_heads) * prompt_kv_head_elems;
            const bool can_cache_l0_prompt =
                (l == 0 && base_pos == 0 && post_off == 0 && prompt_ids != nullptr && prompt_len == 6 &&
                 span_len >= prompt_len);
            const bool hit_l0_prompt =
                can_cache_l0_prompt && sc.has_cached_l0_prompt && sc.cached_l0_prompt_owner == &dec &&
                sc.cached_l0_prompt_ids == *prompt_ids && sc.l0_prompt_x.size() >= prompt_x_elems &&
                sc.l0_prompt_k.size() >= prompt_kv_elems && sc.l0_prompt_v.size() >= prompt_kv_elems;

            if (hit_l0_prompt) {
                ++sc.l0_prompt_reuses;
                std::copy_n(sc.l0_prompt_x.data(), prompt_x_elems, sc.pf_x.data());
                for (int kh = 0; kh < kv_heads; ++kh) {
                    const size_t cache_off = size_t(kh) * size_t(max_pos) * size_t(hd);
                    const size_t src_off = size_t(kh) * prompt_kv_head_elems;
                    std::copy_n(sc.l0_prompt_k.data() + src_off, prompt_kv_head_elems, sc.self_k.data() + cache_off);
                    std::copy_n(sc.l0_prompt_v.data() + src_off, prompt_kv_head_elems, sc.self_v.data() + cache_off);
                }
                const int tail_cnt = span_len - prompt_len;
                if (tail_cnt > 0) {
                    float *x_tail = sc.pf_x.data() + prompt_x_elems;
                    quantize_norm_rows_b64(x_tail, ly.self_norm.data(), tail_cnt);
                    linear_b64(ly.self_qkv, sc.q_buf.data(), sc.pf_s.data(), sc.pf_b8.data(), tail_cnt, work);
                    for (int i = 0; i < tail_cnt; ++i) {
                        const float *c_tab = nullptr, *s_tab = nullptr;
                        rope_for(prompt_len + i, c_tab, s_tab);
                        apply_qk_rope_and_cache(0, prompt_len + i, work + size_t(i) * size_t(qkv_dim),
                                                /*norm_q=*/true, c_tab, s_tab);
                    }
                    const bool par_sa =
                        (tail_cnt >= 4 && team.lanes() > 1 && sa_score_slots * align_up_32(size_t(max_pos)) <= 2048u);
                    parallel_for_checked(team, tail_cnt, par_sa, "cohere: non-finite self-attention scores",
                                         [&](int row_i) {
                                             alignas(128) std::array<float, 2048> local_sa_scores;
                                             const int pos = prompt_len + row_i;
                                             float *attn_out = sc.attn_cat.data() + size_t(row_i) * size_t(d_dec);
                                             run_self_attn(0, pos + 1, work + size_t(row_i) * size_t(qkv_dim), attn_out,
                                                           par_sa ? local_sa_scores.data() : sc.scores.data());
                                             (void)simd::quantize_vec_b64(
                                                 attn_out, sc.q_buf.data() + size_t(row_i) * size_t(d_dec),
                                                 sc.pf_s.data() + size_t(row_i) * dec_blocks,
                                                 sc.pf_b8.data() + size_t(row_i) * dec_blocks, size_t(d_dec));
                                         });
                    linear_b64(ly.self_o, sc.q_buf.data(), sc.pf_s.data(), sc.pf_b8.data(), tail_cnt, work);
                    add_inplace_neon(x_tail, work, size_t(tail_cnt) * size_t(d_dec));
                }
            } else {
                if (!self_norm_ready)
                    quantize_norm_rows_b64(sc.pf_x.data(), ly.self_norm.data(), span_len);
                self_norm_ready = false;
                linear_b64(ly.self_qkv, sc.q_buf.data(), sc.pf_s.data(), sc.pf_b8.data(), span_len, work);
                for (int i = 0; i < span_len; ++i) {
                    const float *c_tab = nullptr, *s_tab = nullptr;
                    rope_for(base_pos + i, c_tab, s_tab);
                    apply_qk_rope_and_cache(l, base_pos + i, work + size_t(i) * size_t(qkv_dim),
                                            /*norm_q=*/i >= post_off, c_tab, s_tab);
                }
                const bool par_sa =
                    (post_cnt >= 4 && team.lanes() > 1 && sa_score_slots * align_up_32(size_t(max_pos)) <= 2048u);
                parallel_for_checked(team, post_cnt, par_sa, "cohere: non-finite self-attention scores", [&](int row_i) {
                    alignas(128) std::array<float, 2048> local_sa_scores;
                    const int pos = base_pos + post_off + row_i;
                    float *attn_out = sc.attn_cat.data() + size_t(row_i) * size_t(d_dec);
                    run_self_attn(l, pos + 1, work + size_t(post_off + row_i) * size_t(qkv_dim), attn_out,
                                  par_sa ? local_sa_scores.data() : sc.scores.data());
                    (void)simd::quantize_vec_b64(attn_out, sc.q_buf.data() + size_t(row_i) * size_t(d_dec),
                                                 sc.pf_s.data() + size_t(row_i) * dec_blocks,
                                                 sc.pf_b8.data() + size_t(row_i) * dec_blocks, size_t(d_dec));
                });
                linear_b64(ly.self_o, sc.q_buf.data(), sc.pf_s.data(), sc.pf_b8.data(), post_cnt, work);
                if (can_cache_l0_prompt) {
                    add_inplace_neon(x_post, work, size_t(post_cnt) * size_t(d_dec));
                    sc.has_cached_l0_prompt = false;
                    std::copy_n(sc.pf_x.data(), prompt_x_elems, sc.l0_prompt_x.data());
                    for (int kh = 0; kh < kv_heads; ++kh) {
                        const size_t cache_off = size_t(kh) * size_t(max_pos) * size_t(hd);
                        const size_t dst_off = size_t(kh) * prompt_kv_head_elems;
                        std::copy_n(sc.self_k.data() + cache_off, prompt_kv_head_elems, sc.l0_prompt_k.data() + dst_off);
                        std::copy_n(sc.self_v.data() + cache_off, prompt_kv_head_elems, sc.l0_prompt_v.data() + dst_off);
                    }
                    sc.cached_l0_prompt_owner = &dec;
                    sc.cached_l0_prompt_ids = *prompt_ids;
                    sc.has_cached_l0_prompt = true;
                } else {
                    add_quantize_norm_rows_b64(x_post, work, ly.cross_norm.data(), post_cnt);
                    cross_norm_ready = true;
                }
            }

            // b) Cross-attention over active post_cnt tail (leaves sc.attn_cat populated with cross-attn output).
            if (!cross_norm_ready)
                quantize_norm_rows_b64(x_post, ly.cross_norm.data(), post_cnt);
            linear_b64(ly.cross_q, sc.q_buf.data(), sc.pf_s.data(), sc.pf_b8.data(), post_cnt, work);
            const bool par_ca_rows = (post_cnt >= 4 && team.lanes() > 1 && q_heads <= 16);
            const bool par_ca_heads = (!par_ca_rows && team.lanes() > 1 && valid_t >= 32 && q_heads > 1);
            parallel_for_checked(
                team, post_cnt, par_ca_rows, "cohere: non-finite cross-attention scores", [&](int row_i, size_t lane_id) {
                    alignas(128) std::array<float, 16 * 128> local_scores;
                    float *s_buf = sc.cross_scores.data();
                    size_t s_stride = cross_score_stride;
                    if (par_ca_rows) {
                        if (valid_t <= 128) {
                            s_buf = local_scores.data();
                            s_stride = 128u;
                        } else {
                            s_buf = sc.cross_scores.data() + lane_id * size_t(q_heads) * s_stride;
                        }
                    }
                    const int pos = base_pos + post_off + row_i;
                    float *attn_out = sc.attn_cat.data() + size_t(row_i) * size_t(d_dec);
                    float *align_dst = nullptr;
                    if (l == align_layer && pos >= prompt_len - 1) {
                        const size_t step_idx = size_t(pos - (prompt_len - 1));
                        assert(step_idx < size_t(max_gen));
                        align_dst = sc.token_attn.data() + step_idx * size_t(valid_t);
                        std::fill_n(align_dst, size_t(valid_t), 0.f);
                    }
                    run_cross_attn_with_buf(l, align_dst, work + size_t(row_i) * size_t(cq_dim), ly.cross_qn.data(),
                                            attn_out, s_buf, s_stride, par_ca_heads);
                    (void)simd::quantize_vec_b64(attn_out, sc.q_buf.data() + size_t(row_i) * size_t(cq_dim),
                                                 sc.pf_s.data() + size_t(row_i) * cq_blocks,
                                                 sc.pf_b8.data() + size_t(row_i) * cq_blocks, size_t(cq_dim));
                });
            linear_b64(ly.cross_o, sc.q_buf.data(), sc.pf_s.data(), sc.pf_b8.data(), post_cnt, work);

            // c) SwiGLU FFN over active post_cnt tail (fusing cross_o residual add + ffn_norm).
            add_quantize_norm_rows_b64(x_post, work, ly.ffn_norm.data(), post_cnt);
            linear_b64(ly.ffn_gu, sc.q_buf.data(), sc.pf_s.data(), sc.pf_b8.data(), post_cnt, work);
            parallel_for_checked(
                team, post_cnt, post_cnt >= 4, "cohere: non-finite activation during SwiGLU quantization", [&](int row_i) {
                    swiglu_and_quantize_b64(work + size_t(row_i) * size_t(2 * d_ffn), size_t(d_ffn),
                                            sc.q_buf.data() + size_t(row_i) * size_t(d_ffn),
                                            sc.pf_s.data() + size_t(row_i) * ffn_blocks,
                                            sc.pf_b8.data() + size_t(row_i) * ffn_blocks);
                });
            linear_b64(ly.ffn_down, sc.q_buf.data(), sc.pf_s.data(), sc.pf_b8.data(), post_cnt, work);
            if (l + 1 < n_layers) {
                add_quantize_norm_rows_b64(x_post, work, dec.layers[size_t(l + 1)].self_norm.data(), post_cnt);
                self_norm_ready = true;
            } else {
                add_quantize_norm_rows_b64(x_post, work, dec.final_norm.data(), post_cnt, /*keep_norm=*/true,
                                           /*emit_bias8=*/false);
                final_norm_ready = true;
            }
        }

        const int verif_len = span_len - out_offset;
        assert(verif_len >= 1 && verif_len <= 1 + max_spec_draft_tokens);
        if (!final_norm_ready) {
            quantize_norm_rows_b64(sc.pf_x.data() + size_t(out_offset) * size_t(d_dec), dec.final_norm.data(),
                                   verif_len, /*keep_norm=*/true, /*emit_bias8=*/false);
        }

        // Fuse special_embeds override + canonical 128-row tile LogitSummary computation directly inside lm_head
        // worker lanes while each chunk's logits remain L1/L2-hot, then reduce tiles 0..n_logit_tiles-1 in ascending
        // order post-barrier so single-token GEMV, batched draft GEMM, and arbitrary worker lane counts/schedules
        // produce 0-ULP bit-for-bit identical LogitSummary (best_id, best_logit, second_logit, z_sum).
        struct LmHeadHookCtx {
            const CohereDecoder *dec;
            const float *norm_rows;
            float *logits;
            LogitSummary *logit_tiles;
            int d_dec;
            int n_vocab;
            int verif_len;
            size_t n_tiles;
        } hook_ctx{&dec, work, sc.logits.data(), sc.logit_tiles.data(), d_dec, n_vocab, verif_len, n_logit_tiles};
        const auto lm_hook = [](void *raw, size_t /*lane*/, size_t r0, size_t r1) {
            auto &c = *static_cast<LmHeadHookCtx *>(raw);
            if (r1 <= r0)
                return;
            assert((r0 % simd::hook_row_tile) == 0u &&
                   (r1 == size_t(c.n_vocab) || (r1 % simd::hook_row_tile) == 0u));
            const auto &sp_ids = c.dec->special_embeds.ids;
            const auto *sp_begin = sp_ids.data();
            const auto *sp_end = sp_begin + sp_ids.size();
            const auto *it_lo =
                r0 <= size_t(0xFFFFu) ? std::lower_bound(sp_begin, sp_end, static_cast<uint16_t>(r0)) : sp_end;
            const auto *it_hi =
                r1 <= size_t(0xFFFFu) ? std::lower_bound(it_lo, sp_end, static_cast<uint16_t>(r1)) : sp_end;
            for (int v = 0; v < c.verif_len; ++v) {
                float *row = c.logits + size_t(v) * size_t(c.n_vocab);
                const float *nrow = c.norm_rows + size_t(v) * size_t(c.d_dec);
                for (const uint16_t *it = it_lo; it < it_hi; ++it) {
                    const size_t sp_idx = size_t(it - sp_begin);
                    const int tid = int(*it);
                    if (tid < c.n_vocab && std::isfinite(row[size_t(tid)])) {
                        row[size_t(tid)] =
                            dot_neon(nrow, c.dec->special_embeds.vecs.data() + sp_idx * size_t(c.d_dec), c.d_dec);
                    }
                }
                for (size_t s0 = r0; s0 < r1; s0 += simd::hook_row_tile) {
                    const size_t s1 = std::min(r1, s0 + simd::hook_row_tile);
                    const size_t tile_idx = s0 / simd::hook_row_tile;
                    assert(tile_idx < c.n_tiles);
                    c.logit_tiles[tile_idx * size_t(c.verif_len) + size_t(v)] =
                        summarize_logits_chunk_neon(row + s0, int(s1 - s0), int(s0));
                }
            }
        };
        if (verif_len == 1)
            team.gemv8_b64(dec.lm_head.view(), sc.q_buf.data(), sc.pf_s.data(), sc.logits.data(), lm_hook, &hook_ctx);
        else
            team.gemm8_b64(dec.lm_head.view(), sc.q_buf.data(), sc.pf_s.data(), size_t(verif_len), sc.logits.data(),
                           lm_hook, &hook_ctx);

        for (int v = 0; v < verif_len; ++v) {
            LogitSummary merged{};
            for (size_t t_i = 0; t_i < n_logit_tiles; ++t_i)
                merged = merge_logit_summary(merged, sc.logit_tiles[t_i * size_t(verif_len) + size_t(v)]);
            if (commit_step(sc.logits.data() + size_t(v) * size_t(n_vocab), work + size_t(v) * size_t(d_dec), &merged))
                return true;
            if (v < draft_len) {
                if (sc.gen_ids.back() != draft_ids[v])
                    return false;
                ++sc.draft_accepted;
            }
        }
        return false;
    }

    // Groups decoded UTF-8 token bytes into whitespace-delimited words, tracking last lexical step separately
    // so trailing sentence punctuation cross-attention never drags final-word end_sample into trailing silence.
    std::vector<RawWord> group_words() const {
        std::vector<RawWord> raw_words;
        RawWord cur{};
        bool in_word = false;
        const auto flush = [&]() {
            if (in_word && !cur.text.empty()) {
                if (cur.n_toks == 0 && cur.punct_n_toks > 0) {
                    cur.log_prob_sum = cur.punct_log_prob_sum;
                    cur.n_toks = cur.punct_n_toks;
                    cur.min_margin = cur.punct_min_margin;
                }
                raw_words.push_back(std::move(cur));
            }
            cur = RawWord{};
            in_word = false;
        };

        for (size_t step = 0; step < sc.gen_ids.size(); ++step) {
            const int gid = sc.gen_ids[step];
            if (gid < 0 || gid >= n_vocab || dec.vocab.is_special[size_t(gid)])
                continue;
            const float gprob = sc.gen_probs[step];
            const float gmargin = sc.gen_margins[step];
            const double glp = std::log(double(std::max(gprob, 1e-6f)));
            const std::string_view bytes = dec.vocab.decoded_bytes[size_t(gid)];
            bool lex_recorded = false;
            bool punct_recorded = false;
            for (size_t bi = 0; bi < bytes.size();) {
                if (is_word_space_byte(bytes[bi])) {
                    flush();
                    ++bi;
                    continue;
                }
                size_t bj = bi + 1;
                while (bj < bytes.size() && !is_word_space_byte(bytes[bj]))
                    ++bj;
                const std::string_view slice(bytes.data() + bi, bj - bi);
                if (!in_word) {
                    in_word = true;
                    cur.onset_step = int(step);
                }
                cur.last_step = int(step);
                const bool is_punct = is_punct_only_slice(slice);
                if (!is_punct) {
                    cur.last_lexical_step = int(step);
                    cur.lexical_toks += 1;
                }
                cur.text.append(slice);
                if (is_punct) {
                    if (!punct_recorded) {
                        cur.punct_log_prob_sum += glp;
                        cur.punct_n_toks += 1;
                        cur.punct_min_margin = std::min(cur.punct_min_margin, gmargin);
                        punct_recorded = true;
                    }
                } else if (!lex_recorded) {
                    cur.log_prob_sum += glp;
                    cur.n_toks += 1;
                    cur.min_margin = std::min(cur.min_margin, gmargin);
                    lex_recorded = true;
                }
                bi = bj;
            }
        }
        flush();
        return raw_words;
    }

    // Monotonic Viterbi DP over L2 word-onset cross-attention (excluding trailing silent sink frame valid_t - 1).
    std::vector<Word> align_words_viterbi(const std::vector<RawWord> &raw_words, size_t n_samples) {
        if (raw_words.empty())
            return {};
        const size_t w_cnt = raw_words.size();
        const int f_cap = valid_t > 2 ? (valid_t - 1) : valid_t;
        sc.dp.assign(w_cnt * size_t(f_cap), -1e30);
        sc.back.assign(w_cnt * size_t(f_cap), 0);

        const auto onset_at = [&](size_t wi, int f) noexcept -> float {
            const int st_idx = raw_words[wi].onset_step;
            if (st_idx < 0 || size_t(st_idx) >= sc.gen_ids.size() || f < 0 || f >= valid_t)
                return 0.f;
            return sc.token_attn[size_t(st_idx) * size_t(valid_t) + size_t(f)];
        };

        for (int f = 0; f < f_cap; ++f)
            sc.dp[size_t(f)] = std::log(double(std::max(onset_at(0, f), 1e-9f)));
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
        for (size_t wi = w_cnt - 1; wi > 0; --wi)
            sc.onset_f[wi - 1] = sc.back[wi * size_t(f_cap) + size_t(sc.onset_f[wi])];

        std::vector<Word> words;
        words.reserve(w_cnt);
        const bool cap_short_bos_conf =
            w_cnt <= 2 && !sc.gen_probs.empty() && sc.gen_probs[0] < 0.65f && raw_words[0].onset_step == 0;
        for (size_t wi = 0; wi < w_cnt; ++wi) {
            const auto &rw = raw_words[wi];
            float conf = rw.n_toks > 0 ? float(std::exp(rw.log_prob_sum / double(rw.n_toks))) : 1.f;
            // By the probability chain rule P(w_0, w_1 | E) = P(w_0 | E) P(w_1 | w_0, E) <= P(w_0 | E):
            // prevent LM-completed continuations ("you." at 0.998 after "Thank" at 0.25) from inflating BOS confidence.
            if (cap_short_bos_conf)
                conf = std::min(conf, sc.gen_probs[0]);
            const size_t start_s = std::min(n_samples, size_t(std::max(0, sc.onset_f[wi])) * frame_samples);
            size_t end_s = n_samples;
            if (wi + 1 < w_cnt) {
                const size_t next_s =
                    std::min(n_samples, size_t(std::max(sc.onset_f[wi], sc.onset_f[wi + 1])) * frame_samples);
                end_s = std::max(std::min(n_samples, start_s + frame_samples / 2), next_s);
            } else {
                int peak_f = std::max(0, sc.onset_f[wi]);
                const int end_step = rw.last_lexical_step >= 0 ? rw.last_lexical_step : rw.last_step;
                if (end_step >= 0 && size_t(end_step) < sc.gen_ids.size() && peak_f < f_cap) {
                    const float *attn = sc.token_attn.data() + size_t(end_step) * size_t(valid_t);
                    float best_a = attn[size_t(peak_f)];
                    for (int f = peak_f + 1; f < f_cap; ++f) {
                        if (attn[size_t(f)] > best_a) {
                            best_a = attn[size_t(f)];
                            peak_f = f;
                        }
                    }
                }
                const size_t peak_end = std::min(n_samples, size_t(peak_f + 2) * frame_samples);
                const size_t n_lex = rw.lexical_toks > 0 ? rw.lexical_toks : rw.n_toks;
                const size_t span_frames = std::max<size_t>(2, std::min<size_t>(6, n_lex + 1));
                const size_t fallback_end = std::min(n_samples, start_s + span_frames * frame_samples);
                end_s = std::max({peak_end, fallback_end, std::min(n_samples, start_s + frame_samples / 2)});
            }
            words.push_back(
                Word{rw.text, start_s, end_s, std::clamp(conf, 0.f, 1.f), std::clamp(rw.min_margin, 0.f, 1.f)});
        }
        return words;
    }
};

// --- Weight Accounting & CPU Head Loader Helpers ---

template <typename Matrix8BytesFn, typename Matrix4BytesFn>
size_t sum_decoder_matrix_bytes(const CohereDecoder &dec, Matrix8BytesFn &&fn8, Matrix4BytesFn &&fn4) {
    const auto add_lin = [&](const CohereLinear &lin) -> size_t {
        switch (lin.kind) {
        case CohereLinear::Kind::i8:
            return fn8(lin.m8);
        case CohereLinear::Kind::q4:
            return fn4(lin.m4);
        }
    };
    size_t total = fn8(dec.lm_head);
    for (const auto &ly : dec.layers) {
        total += add_lin(ly.self_qkv) + add_lin(ly.self_o);
        total += add_lin(ly.cross_q) + add_lin(ly.cross_kv) + add_lin(ly.cross_o);
        total += add_lin(ly.ffn_gu) + add_lin(ly.ffn_down);
    }
    return total;
}

size_t unquantized_weight_bytes(const CohereDecoder &dec) noexcept {
    size_t total = dec.special_embeds.ids.size() * sizeof(uint16_t) + dec.special_embeds.vecs.size() * sizeof(float);
    total += (dec.final_norm.size() + dec.rope_inv_freq.size() + dec.rope_cos.size() + dec.rope_sin.size()) *
             sizeof(float);
    for (const auto &ly : dec.layers) {
        total += (ly.self_norm.size() + ly.self_qn.size() + ly.self_kn.size() + ly.cross_norm.size() +
                  ly.cross_qn.size() + ly.cross_kn.size() + ly.ffn_norm.size()) *
                 sizeof(float);
    }
    return total;
}

CohereSubsampling load_subsampling_weights(ane_io::SafetensorsFile &st, const std::shared_ptr<const MappedFile> &mapped,
                                           int enc_hidden) {
    CohereSubsampling sub{};
    sub.enc_hidden = enc_hidden;
    sub.stem_lanes = std::min<size_t>(simd::perf_lanes(), dsp::max_stem_lanes);
    {
        const auto w0 = st.take_f32("sub.conv0.w", {sub_channels, 1, 3, 3});
        const auto b0 = st.take_f32("sub.conv0.b", {sub_channels});
        sub.c0_wb.resize(size_t(sub_channels) * size_t(dsp::conv0_taps));
        dsp::pack_conv0_weights(w0.data(), b0.data(), sub_channels, sub.c0_wb.data());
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
        sub.out_w_f16_ptr = st.take_f16_view("sub.out.w", {enc_hidden, feat_dim}, sub.out_w_f16);
        if (sub.out_w_f16_ptr != nullptr)
            sub.mapped_file = mapped;
    } else {
        sub.out_w = st.take_f32("sub.out.w", {enc_hidden, feat_dim});
    }
    sub.out_b = st.take_f32("sub.out.b", {enc_hidden});
    return sub;
}

void sincos_d(double angle, double &out_sin, double &out_cos) noexcept {
#if defined(__APPLE__)
    ::__sincos(angle, &out_sin, &out_cos);
#else
    out_sin = std::sin(angle);
    out_cos = std::cos(angle);
#endif
}

// Block-64 re-anchored FP64 complex-rotation recurrence: reduces 32,768 scalar trig calls (512 x 64) to 576 while
// keeping FP64 drift < 7e-15 (bit-identical float32 output in < 40 microseconds).
void precompute_rope_tables(CohereDecoder &dec, int hd, int max_length, float rope_theta) {
    const int half_hd = hd / 2;
    dec.rope_inv_freq.resize(size_t(half_hd));
    std::vector<double> inv_w(static_cast<size_t>(half_hd));
    std::vector<double> step_cos(static_cast<size_t>(half_hd));
    std::vector<double> step_sin(static_cast<size_t>(half_hd));
    std::vector<double> cur_cos(static_cast<size_t>(half_hd));
    std::vector<double> cur_sin(static_cast<size_t>(half_hd));
    for (int j = 0; j < half_hd; ++j) {
        const double w = 1.0 / std::pow(double(rope_theta), double(2 * j) / double(hd));
        inv_w[size_t(j)] = w;
        dec.rope_inv_freq[size_t(j)] = float(w);
        sincos_d(w, step_sin[size_t(j)], step_cos[size_t(j)]);
    }
    const int max_len = std::max(1, max_length);
    dec.rope_cos.resize(size_t(max_len) * size_t(half_hd));
    dec.rope_sin.resize(size_t(max_len) * size_t(half_hd));
    constexpr int kReanchorStride = 64;
    for (int p = 0; p < max_len; ++p) {
        float *c_row = dec.rope_cos.data() + size_t(p) * size_t(half_hd);
        float *s_row = dec.rope_sin.data() + size_t(p) * size_t(half_hd);
        if ((p % kReanchorStride) == 0) {
            for (int j = 0; j < half_hd; ++j) {
                sincos_d(double(p) * inv_w[size_t(j)], cur_sin[size_t(j)], cur_cos[size_t(j)]);
                c_row[j] = float(cur_cos[size_t(j)]);
                s_row[j] = float(cur_sin[size_t(j)]);
            }
        } else {
            for (int j = 0; j < half_hd; ++j) {
                const double c = cur_cos[size_t(j)], s = cur_sin[size_t(j)];
                const double dc = step_cos[size_t(j)], ds = step_sin[size_t(j)];
                const double nc = c * dc - s * ds;
                const double ns = s * dc + c * ds;
                cur_cos[size_t(j)] = nc;
                cur_sin[size_t(j)] = ns;
                c_row[j] = float(nc);
                s_row[j] = float(ns);
            }
        }
    }
}

CohereDecoder load_decoder_weights(ane_io::SafetensorsFile &st, const std::shared_ptr<const MappedFile> &mapped,
                                   CohereVocab &&vocab) {
    const int d_dec = vocab.dec_hidden, d_enc = vocab.enc_hidden;
    const int qh = vocab.dec_q_heads, kvh = vocab.dec_kv_heads, hd = vocab.dec_head_dim;
    const int ffn = vocab.dec_ffn, n_voc = vocab.dec_vocab;

    CohereDecoder dec{};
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

    const auto take_linear = [&](const std::string &base, int rows, int cols) -> CohereLinear {
        if (st.contains(base + ".q4")) {
            if (rows <= 0 || cols <= 0 || cols % int(simd::q4_block_size) != 0)
                throw std::runtime_error("cohere: invalid Matrix4 shape for " + base);
            CohereMatrix4 m{};
            m.rows = size_t(rows);
            m.cols = size_t(cols);
            m.w_ptr = st.take_u8_view(base + ".q4", {rows, cols / 2});
            const int n_blk = cols / int(simd::q4_block_size);
            m.scale_ptr = st.take_f16_view(base + ".s4", {rows, n_blk}, m.scale);
            const float16_t *sc_ptr = m.scales();
            const size_t total_sc = size_t(rows) * size_t(n_blk);
            // Fused IEEE-754 binary16 finite + non-negative check: accepts +0.0..65504 (< 0x7C00) and -0.0 (0x8000).
            const uint16x8_t exp_lim_f16 = vdupq_n_u16(0x7C00u);
            const uint16x8_t neg_zero_f16 = vdupq_n_u16(0x8000u);
            uint16x8_t all_ok = vdupq_n_u16(0xFFFFu);
            size_t i = 0;
            for (; i + 8 <= total_sc; i += 8) {
                const uint16x8_t v = vreinterpretq_u16_f16(vld1q_f16(sc_ptr + i));
                all_ok = vandq_u16(all_ok, vorrq_u16(vcltq_u16(v, exp_lim_f16), vceqq_u16(v, neg_zero_f16)));
            }
            bool ok = (vminvq_u16(all_ok) == 0xFFFFu);
            for (; ok && i < total_sc; ++i) {
                uint16_t bits = 0;
                std::memcpy(&bits, sc_ptr + i, sizeof(bits));
                if (!(bits < 0x7C00u || bits == 0x8000u))
                    ok = false;
            }
            if (!ok)
                throw std::runtime_error("cohere: invalid Matrix4 scale in " + base);
            return CohereLinear(std::move(m));
        }
        return CohereLinear(take_matrix8(base, rows, cols));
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
        ly.self_qkv = take_linear(p + "self.qkv", (qh + 2 * kvh) * hd, d_dec);
        ly.self_o = take_linear(p + "self.o", d_dec, qh * hd);
        ly.self_qn = st.take_f32(p + "self.qn", {hd});
        ly.self_kn = st.take_f32(p + "self.kn", {hd});

        ly.cross_norm = st.take_f32(p + "cross_norm", {d_dec});
        ly.cross_q = take_linear(p + "cross.q", qh * hd, d_dec);
        ly.cross_kv = take_linear(p + "cross.kv", 2 * qh * hd, d_enc);
        ly.cross_o = take_linear(p + "cross.o", d_dec, qh * hd);
        ly.cross_qn = st.take_f32(p + "cross.qn", {hd});
        ly.cross_kn = st.take_f32(p + "cross.kn", {hd});

        ly.ffn_norm = st.take_f32(p + "ffn_norm", {d_dec});
        ly.ffn_gu = take_linear(p + "ffn.gu", 2 * ffn, d_dec);
        ly.ffn_down = take_linear(p + "ffn.down", d_dec, ffn);
    }

    precompute_rope_tables(dec, hd, vocab.max_length, vocab.rope_theta);
    dec.vocab = std::move(vocab);
    return dec;
}

} // namespace

// --- Public Method & Loader Implementations ---

size_t CohereMelScratch::capacity_bytes() const noexcept {
    return vec_capacity_bytes(padded) + vec_capacity_bytes(mel_mf) + vec_capacity_bytes(mel) +
           vec_capacity_bytes(prev_samples);
}

void CohereMelScratch::trim() noexcept {
    release_vector(padded);
    release_vector(mel_mf);
    release_vector(mel);
    release_vector(prev_samples);
    prev_fb = nullptr;
    prev_hann = nullptr;
    prev_len = 0;
    cached_frames = 0;
    last_prefix_same = 0;
}

size_t CohereSubsampling::Scratch::capacity_bytes() const noexcept {
    return vec_capacity_bytes(a) + vec_capacity_bytes(block) + vec_capacity_bytes(planar);
}

void CohereSubsampling::Scratch::trim() noexcept {
    release_vector(a);
    release_vector(block);
    release_vector(planar);
}

size_t CohereDecoder::Scratch::capacity_bytes() const noexcept {
    size_t total = 0;
    visit_decoder_scratch(*this, [&](const auto &v) noexcept { total += vec_capacity_bytes(v); });
    return total;
}

void CohereDecoder::Scratch::trim() noexcept {
    visit_decoder_scratch(*this, [](auto &v) noexcept { release_vector(v); });
    cached_cross_kv_owner = nullptr;
    cached_cross_kv_epoch = 0;
    cached_cross_kv_valid_t = 0;
    cached_l0_prompt_owner = nullptr;
    cached_l0_prompt_ids.fill(-1);
    has_cached_l0_prompt = false;
    hotword_hits = 0;
    draft_offered = 0;
    draft_accepted = 0;
    draft_accept_ema = 1.0f;
    decoder_steps = 0;
    cross_kv_reuses = 0;
    l0_prompt_reuses = 0;
}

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
        if (const auto it = control_ids.find(key); it != control_ids.end())
            lang_id = it->second;
    }
    return {
        req(std::string(kSentencePieceSpace)),
        req("<|startofcontext|>"),
        req("<|startoftranscript|>"),
        req("<|pnc|>"),
        req(clean ? "<|clean|>" : "<|verbatim|>"),
        lang_id,
    };
}

CohereVocab load_cohere_vocab(const std::string &json_path) {
    std::ifstream in(json_path, std::ios::binary | std::ios::ate);
    if (!in)
        throw std::runtime_error("cohere: cannot open " + json_path);
    const std::streampos end_pos = in.tellg();
    if (end_pos < 0)
        throw std::runtime_error("cohere: failed to stat " + json_path);
    std::string raw(static_cast<size_t>(end_pos), char(0));
    in.seekg(0, std::ios::beg);
    if (!raw.empty() && !in.read(raw.data(), static_cast<std::streamsize>(raw.size())))
        throw std::runtime_error("cohere: failed to read " + json_path);
    JsonReader r(raw, json_path);
    CohereVocab voc{};
    std::vector<int> special_list;
    std::unordered_map<int, std::string> tracked_raw;
    std::string piece_buf;
    std::string decoded_buf;
    bool saw_eos = false;
    bool saw_nospeech = false;
    bool saw_controls = false;
    bool used_direct_decode = false;

    r.for_each_member([&](std::string_view key) {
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
            voc.rms_norm_eps = float(r.read_double());
        else if (key == "rope_theta")
            voc.rope_theta = float(r.read_double());
        else if (key == "eos_id") {
            voc.eos_id = r.read_int();
            saw_eos = true;
        } else if (key == "nospeech_id") {
            voc.nospeech_id = r.read_int();
            saw_nospeech = true;
        } else if (key == "max_length")
            voc.max_length = r.read_int();
        else if (key == "control_ids") {
            r.for_each_member([&](std::string ckey) { voc.control_ids[std::move(ckey)] = r.read_int(); });
            saw_controls = true;
        } else if (key == "special_ids") {
            r.for_each_element([&] { special_list.push_back(r.read_int()); });
        } else if (key == "pieces") {
            const size_t est = (voc.dec_vocab > 0 && voc.dec_vocab <= 65536) ? size_t(voc.dec_vocab) : 16384u;
            if (saw_eos && saw_nospeech && saw_controls && voc.dec_vocab > 0 && voc.dec_vocab <= 65536) {
                used_direct_decode = true;
                std::vector<uint8_t> track(size_t(voc.dec_vocab), 0);
                if (voc.eos_id >= 0 && voc.eos_id < voc.dec_vocab)
                    track[size_t(voc.eos_id)] = 1;
                if (voc.nospeech_id >= 0 && voc.nospeech_id < voc.dec_vocab)
                    track[size_t(voc.nospeech_id)] = 1;
                for (const auto &[tok, tid] : voc.control_ids) {
                    (void)tok;
                    if (tid >= 0 && tid < voc.dec_vocab)
                        track[size_t(tid)] = 1;
                }
                voc.byte_fallback_ids.fill(-1);
                voc.decoded_bytes.reserve(est, est * 8u);
                size_t pidx = 0;
                r.for_each_element([&] {
                    r.read_string_into(piece_buf);
                    if (pidx < track.size() && track[pidx])
                        tracked_raw.emplace(static_cast<int>(pidx), piece_buf);
                    if (const int hb = parse_hex_byte(piece_buf); hb >= 0) {
                        voc.byte_fallback_ids[size_t(hb)] = static_cast<int>(pidx);
                        const char ch = char(uint8_t(hb));
                        voc.decoded_bytes.push_back(std::string_view(&ch, 1));
                    } else {
                        decode_vocab_piece_into(piece_buf, decoded_buf);
                        voc.decoded_bytes.push_back(decoded_buf);
                    }
                    ++pidx;
                });
            } else {
                voc.raw_pieces.reserve(est, est * 8u);
                r.for_each_element([&] {
                    r.read_string_into(piece_buf);
                    voc.raw_pieces.push_back(piece_buf);
                });
            }
        } else {
            r.skip_value();
        }
    });
    r.expect_eof();

    const size_t piece_count = used_direct_decode ? voc.decoded_bytes.size() : voc.raw_pieces.size();
    if (voc.dec_vocab <= 0 || voc.dec_vocab > 65536 || int(piece_count) != voc.dec_vocab)
        throw std::runtime_error("cohere: invalid pieces count in " + json_path);
    validate_cohere_vocab(voc);
    if (used_direct_decode) {
        for (const auto &[tok, tid] : voc.control_ids) {
            const auto it = tracked_raw.find(tid);
            if (it == tracked_raw.end() || it->second != tok)
                throw std::runtime_error("cohere: control_ids mismatch against vocabulary piece for " + tok);
        }
        if (const auto it = tracked_raw.find(voc.eos_id); it == tracked_raw.end() || it->second != "<|endoftext|>")
            throw std::runtime_error("cohere: vocabulary piece at eos_id is not <|endoftext|>");
        if (const auto it = tracked_raw.find(voc.nospeech_id); it == tracked_raw.end() || it->second != "<|nospeech|>")
            throw std::runtime_error("cohere: vocabulary piece at nospeech_id is not <|nospeech|>");
    } else {
        voc.byte_fallback_ids.fill(-1);
        voc.decoded_bytes.reserve(voc.raw_pieces.size(), voc.raw_pieces.arena_bytes());
        for (size_t i = 0; i < voc.raw_pieces.size(); ++i) {
            const std::string_view raw_p = voc.raw_pieces.view(i);
            if (const int hb = parse_hex_byte(raw_p); hb >= 0)
                voc.byte_fallback_ids[size_t(hb)] = static_cast<int>(i);
            decode_vocab_piece_into(raw_p, decoded_buf);
            voc.decoded_bytes.push_back(decoded_buf);
        }
        voc.raw_pieces.clear();
    }
    voc.is_special.assign(size_t(voc.dec_vocab), 0);
    for (int sid : special_list) {
        if (sid >= 0 && sid < voc.dec_vocab)
            voc.is_special[size_t(sid)] = 1;
    }
    (void)voc.build_prompt(Language::detect, true, true);
    return voc;
}

namespace {

constexpr std::string_view trim_ascii_ws(std::string_view s) noexcept {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' || s.front() == '\n'))
        s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n'))
        s.remove_suffix(1);
    return s;
}

void add_replacement_entry(VocabConfig &cfg, std::string_view spoken, std::string_view canonical) {
    const std::string_view rhs = trim_ascii_ws(canonical);
    auto pat = split_words(spoken);
    for (auto &tok : pat) {
        const std::string_view st = detail::stem(tok);
        if (!st.empty())
            tok.assign(st);
    }
    pat.erase(std::remove_if(pat.begin(), pat.end(), [](const std::string &w) { return w.empty(); }), pat.end());
    if (!pat.empty() && !rhs.empty())
        cfg.replacements.push_back(ReplacementRule{std::move(pat), std::string(rhs)});
}

void add_hotword_entry(VocabConfig &cfg, std::string_view phrase, float boost) {
    const std::string_view clean = trim_ascii_ws(phrase);
    if (clean.empty())
        return;
    if (!std::isfinite(boost) || boost < 0.f || boost > 20.f)
        throw std::runtime_error("cohere: hotword boost must be finite in [0, 20]");
    cfg.hotwords.push_back(HotwordEntry{std::string(clean), boost});
}

} // namespace

VocabConfig parse_vocab_config(std::string_view content, std::string_view origin) {
    VocabConfig cfg{};
    const std::string_view trimmed = trim_ascii_ws(content);
    if (trimmed.empty())
        return cfg;

    if (trimmed.front() == '{') {
        JsonReader r(trimmed, origin);
        r.for_each_member([&](std::string_view key) {
            if (key == "boost") {
                const float b = float(r.read_double());
                if (!std::isfinite(b) || b <= 0.f || b > 20.f)
                    throw std::runtime_error(std::string(origin) + ": root boost must be finite in (0, 20]");
                cfg.default_boost = b;
            } else if (key == "hotwords") {
                r.for_each_element([&] {
                    if (r.peek() == '{') {
                        std::string phrase;
                        float boost = 0.f;
                        r.for_each_member([&](std::string_view hkey) {
                            if (hkey == "phrase" || hkey == "word" || hkey == "term")
                                phrase = r.read_string();
                            else if (hkey == "boost")
                                boost = float(r.read_double());
                            else
                                r.skip_value();
                        });
                        add_hotword_entry(cfg, phrase, boost);
                    } else {
                        add_hotword_entry(cfg, r.read_string(), 0.f);
                    }
                });
            } else if (key == "replacements") {
                r.for_each_member([&](std::string spoken) {
                    const std::string canonical = r.read_string();
                    add_replacement_entry(cfg, spoken, canonical);
                });
            } else {
                r.skip_value();
            }
        });
        r.expect_eof();
        return cfg;
    }

    size_t pos = 0;
    while (pos < content.size()) {
        const size_t eol = std::min(content.find('\n', pos), content.size());
        std::string_view line = trim_ascii_ws(content.substr(pos, eol - pos));
        pos = eol < content.size() ? (eol + 1) : content.size();
        if (line.empty() || line.front() == '#')
            continue;
        if (const size_t arrow = line.find("=>"); arrow != std::string_view::npos) {
            add_replacement_entry(cfg, line.substr(0, arrow), line.substr(arrow + 2));
            continue;
        }
        if (const size_t tab = line.rfind('\t'); tab != std::string_view::npos) {
            const std::string_view rhs = trim_ascii_ws(line.substr(tab + 1));
            if (!rhs.empty() && ((rhs.front() >= '0' && rhs.front() <= '9') || rhs.front() == '.')) {
                JsonReader num_reader(rhs, origin);
                const float b = float(num_reader.read_double());
                if (num_reader.at_end()) {
                    add_hotword_entry(cfg, line.substr(0, tab), b);
                    continue;
                }
            }
        }
        add_hotword_entry(cfg, line, 0.f);
    }
    return cfg;
}

VocabConfig load_vocab_config(const std::string &path) {
    if (path.empty())
        return {};
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in)
        throw std::runtime_error("cohere: cannot open vocabulary file " + path);
    const std::streampos end_pos = in.tellg();
    if (end_pos < 0)
        throw std::runtime_error("cohere: failed to stat vocabulary file " + path);
    if (end_pos > std::streampos(4 * 1024 * 1024))
        throw std::runtime_error("cohere: vocabulary file exceeds 4 MiB limit: " + path);
    std::string raw(static_cast<size_t>(end_pos), char(0));
    in.seekg(0, std::ios::beg);
    if (!raw.empty() && !in.read(raw.data(), static_cast<std::streamsize>(raw.size())))
        throw std::runtime_error("cohere: failed to read vocabulary file " + path);
    return parse_vocab_config(raw, path);
}

std::vector<int> CohereHotwordTrie::encode_phrase(std::string_view phrase, const CohereVocab &vocab) {
    const auto words = split_words(phrase);
    if (words.empty() || vocab.dec_vocab <= 0 || int(vocab.decoded_bytes.size()) < vocab.dec_vocab)
        return {};
    std::string normalized;
    for (const auto &w : words) {
        const std::string_view clean = trim_ascii_ws(w);
        if (!clean.empty()) {
            normalized.push_back(' ');
            normalized.append(clean);
        }
    }
    if (normalized.empty())
        return {};

    std::unordered_map<std::string_view, int> piece_to_id;
    piece_to_id.reserve(size_t(vocab.dec_vocab));
    size_t max_piece_bytes = 1;
    for (int id = 0; id < vocab.dec_vocab; ++id) {
        if (id < int(vocab.is_special.size()) && vocab.is_special[size_t(id)])
            continue;
        const std::string_view db = vocab.decoded_bytes[size_t(id)];
        if (db.empty())
            continue;
        const bool is_hex_fb = (db.size() == 1 && vocab.byte_fallback_ids[static_cast<uint8_t>(db[0])] == id);
        if (is_hex_fb)
            continue;
        max_piece_bytes = std::max(max_piece_bytes, db.size());
        if (auto it = piece_to_id.find(db); it == piece_to_id.end())
            piece_to_id.emplace(db, id);
    }

    const auto single_byte_id = [&](uint8_t b) noexcept -> int {
        const char ch = static_cast<char>(b);
        if (auto it = piece_to_id.find(std::string_view(&ch, 1)); it != piece_to_id.end())
            return it->second;
        return vocab.byte_fallback_ids[b];
    };

    if (auto it = piece_to_id.find(normalized); it != piece_to_id.end())
        return {it->second};

    std::vector<std::pair<size_t, size_t>> spans;
    spans.reserve(normalized.size());
    for (size_t at = 0; at < normalized.size();) {
        const size_t n = std::max<size_t>(1u, utf8_seq_len(normalized, at));
        const std::string_view cp_sv(normalized.data() + at, n);
        if (n == 1u || piece_to_id.find(cp_sv) != piece_to_id.end()) {
            spans.emplace_back(at, n);
        } else {
            for (size_t k = 0; k < n; ++k)
                spans.emplace_back(at + k, 1u);
        }
        at += n;
    }

    while (spans.size() >= 2) {
        int best_id = std::numeric_limits<int>::max();
        size_t best_idx = spans.size();
        for (size_t i = 0; i + 1 < spans.size(); ++i) {
            const std::string_view merged(normalized.data() + spans[i].first, spans[i].second + spans[i + 1].second);
            if (auto it = piece_to_id.find(merged); it != piece_to_id.end() && it->second < best_id) {
                best_id = it->second;
                best_idx = i;
            }
        }
        if (best_idx >= spans.size())
            break;
        spans[best_idx].second += spans[best_idx + 1].second;
        spans.erase(spans.begin() + static_cast<std::ptrdiff_t>(best_idx + 1));
    }

    std::vector<int> ids;
    ids.reserve(spans.size());
    bool all_ok = true;
    for (const auto &[off, len] : spans) {
        const std::string_view sv(normalized.data() + off, len);
        if (auto it = piece_to_id.find(sv); it != piece_to_id.end()) {
            ids.push_back(it->second);
        } else if (len == 1u) {
            const int bid = single_byte_id(static_cast<uint8_t>(sv[0]));
            if (bid >= 0)
                ids.push_back(bid);
            else
                all_ok = false;
        } else {
            all_ok = false;
        }
    }
    if (all_ok && !ids.empty() && ids.size() < normalized.size())
        return ids;

    std::vector<int> greedy;
    greedy.reserve(spans.size());
    for (size_t at = 0; at < normalized.size();) {
        int matched_id = -1;
        size_t matched_len = 0;
        const size_t cap = std::min(max_piece_bytes, normalized.size() - at);
        for (size_t len = cap; len >= 1; --len) {
            const std::string_view cand(normalized.data() + at, len);
            if (auto it = piece_to_id.find(cand); it != piece_to_id.end()) {
                matched_id = it->second;
                matched_len = len;
                break;
            }
        }
        if (matched_id < 0) {
            matched_id = single_byte_id(static_cast<uint8_t>(normalized[at]));
            matched_len = 1;
        }
        if (matched_id < 0)
            return all_ok ? ids : std::vector<int>{};
        greedy.push_back(matched_id);
        at += matched_len;
    }
    if (!all_ok || (!greedy.empty() && greedy.size() < ids.size()))
        return greedy;
    return ids;
}

CohereHotwordTrie::CohereHotwordTrie(const VocabConfig &cfg, const CohereVocab &vocab) {
    nodes_.emplace_back();
    replacements_ = cfg.replacements;
    std::stable_sort(replacements_.begin(), replacements_.end(),
                     [](const ReplacementRule &a, const ReplacementRule &b) {
                         return a.pattern.size() > b.pattern.size();
                     });

    for (const auto &entry : cfg.hotwords) {
        const float raw_boost = entry.boost > 0.f ? entry.boost : cfg.default_boost;
        if (!(raw_boost > 0.f))
            continue;
        const auto seq = encode_phrase(entry.phrase, vocab);
        if (seq.empty() || seq.size() > 24)
            continue;
        int cur = 0;
        for (size_t d = 0; d < seq.size(); ++d) {
            const int tid = seq[d];
            int nxt = -1;
            for (const auto &e : nodes_[size_t(cur)].edges) {
                if (e.token_id == tid) {
                    nxt = e.next_state;
                    break;
                }
            }
            if (nxt < 0) {
                nxt = static_cast<int>(nodes_.size());
                nodes_[size_t(cur)].edges.push_back(Edge{tid, nxt});
                Node child{};
                child.depth = static_cast<uint16_t>(d + 1);
                nodes_.push_back(std::move(child));
            }
            const bool is_last = (d + 1 == seq.size());
            const float step_b = (d == 0 && !is_last) ? (0.70f * raw_boost) : raw_boost;
            nodes_[size_t(nxt)].step_boost = std::max(nodes_[size_t(nxt)].step_boost, step_b);
            if (is_last)
                nodes_[size_t(nxt)].terminal = true;
            cur = nxt;
        }
        ++pattern_count_;
    }

    if (nodes_.size() > 1) {
        std::vector<int> q;
        q.reserve(nodes_.size());
        for (const auto &e : nodes_[0].edges) {
            nodes_[size_t(e.next_state)].fail = 0;
            q.push_back(e.next_state);
        }
        for (size_t qi = 0; qi < q.size(); ++qi) {
            const int u = q[qi];
            const size_t deg = nodes_[size_t(u)].edges.size();
            for (size_t ei = 0; ei < deg; ++ei) {
                const Edge edge = nodes_[size_t(u)].edges[ei];
                int f = nodes_[size_t(u)].fail;
                int target = 0;
                for (;;) {
                    for (const auto &fe : nodes_[size_t(f)].edges) {
                        if (fe.token_id == edge.token_id) {
                            target = fe.next_state;
                            break;
                        }
                    }
                    if (target != 0 || f == 0)
                        break;
                    f = nodes_[size_t(f)].fail;
                }
                nodes_[size_t(edge.next_state)].fail = target;
                nodes_[size_t(edge.next_state)].step_boost =
                    std::max(nodes_[size_t(edge.next_state)].step_boost, nodes_[size_t(target)].step_boost);
                nodes_[size_t(edge.next_state)].terminal =
                    nodes_[size_t(edge.next_state)].terminal || nodes_[size_t(target)].terminal;
                q.push_back(edge.next_state);
            }
        }
    }
}

size_t CohereHotwordTrie::collect_boosts(int state, Boost *out, size_t cap) const noexcept {
    if (!out || cap == 0 || nodes_.size() <= 1)
        return 0;
    int cur = (state >= 0 && size_t(state) < nodes_.size()) ? state : 0;
    size_t count = 0;
    for (;;) {
        for (const auto &e : nodes_[size_t(cur)].edges) {
            const float delta = nodes_[size_t(e.next_state)].step_boost;
            if (!(delta > 0.f))
                continue;
            bool found = false;
            for (size_t k = 0; k < count; ++k) {
                if (out[k].token_id == e.token_id) {
                    out[k].delta = std::max(out[k].delta, delta);
                    found = true;
                    break;
                }
            }
            if (!found && count < cap)
                out[count++] = Boost{e.token_id, delta};
        }
        if (cur == 0)
            break;
        cur = nodes_[size_t(cur)].fail;
    }
    return count;
}

int CohereHotwordTrie::advance(int state, int token_id) const noexcept {
    if (nodes_.size() <= 1)
        return 0;
    int cur = (state >= 0 && size_t(state) < nodes_.size()) ? state : 0;
    for (;;) {
        for (const auto &e : nodes_[size_t(cur)].edges) {
            if (e.token_id == token_id) {
                const int nxt = e.next_state;
                return nodes_[size_t(nxt)].edges.empty() ? nodes_[size_t(nxt)].fail : nxt;
            }
        }
        if (cur == 0)
            return 0;
        cur = nodes_[size_t(cur)].fail;
    }
}

size_t CohereHotwordTrie::count_matches(const int *token_ids, size_t count) const noexcept {
    if (!token_ids || count == 0 || nodes_.size() <= 1)
        return 0;
    size_t hits = 0;
    int cur = 0;
    for (size_t i = 0; i < count; ++i) {
        const int tid = token_ids[i];
        for (;;) {
            int matched_next = -1;
            for (const auto &e : nodes_[size_t(cur)].edges) {
                if (e.token_id == tid) {
                    matched_next = e.next_state;
                    break;
                }
            }
            if (matched_next >= 0) {
                if (nodes_[size_t(matched_next)].terminal)
                    ++hits;
                cur = nodes_[size_t(matched_next)].edges.empty() ? nodes_[size_t(matched_next)].fail : matched_next;
                break;
            }
            if (cur == 0)
                break;
            cur = nodes_[size_t(cur)].fail;
        }
    }
    return hits;
}

size_t CohereHotwordTrie::apply_replacements(std::vector<Word> &words) const {
    if (replacements_.empty() || words.empty())
        return 0;
    size_t applied = 0;
    const auto has_sentence_stop = [](std::string_view w) noexcept {
        while (!w.empty() && (w.back() == '"' || w.back() == '\'' || w.back() == ')' || w.back() == ']'))
            w.remove_suffix(1);
        return !w.empty() && (w.back() == '.' || w.back() == '!' || w.back() == '?');
    };
    std::vector<Word> out;
    out.reserve(words.size());
    for (size_t i = 0; i < words.size();) {
        const ReplacementRule *matched = nullptr;
        for (const auto &rule : replacements_) {
            const size_t plen = rule.pattern.size();
            if (plen == 0 || i + plen > words.size())
                continue;
            bool ok = true;
            for (size_t k = 0; k < plen; ++k) {
                if (k + 1 < plen && has_sentence_stop(words[i + k].text)) {
                    ok = false;
                    break;
                }
                if (!detail::eq_utf8_ci(detail::stem(words[i + k].text), rule.pattern[k])) {
                    ok = false;
                    break;
                }
            }
            if (ok) {
                matched = &rule;
                break;
            }
        }
        if (!matched) {
            out.push_back(std::move(words[i]));
            ++i;
            continue;
        }
        const size_t plen = matched->pattern.size();
        const std::string_view first_raw = words[i].text;
        const std::string_view first_st = detail::stem(first_raw);
        const size_t lead_len = first_st.empty() ? 0 : size_t(first_st.data() - first_raw.data());
        const std::string_view lead_punct = first_raw.substr(0, lead_len);

        const std::string_view last_raw = words[i + plen - 1].text;
        const std::string_view last_st = detail::stem(last_raw);
        const size_t tail_off =
            last_st.empty() ? last_raw.size() : size_t((last_st.data() - last_raw.data()) + last_st.size());
        const std::string_view tail_punct = last_raw.substr(tail_off);

        const size_t s0 = words[i].start_sample;
        const size_t e1 = words[i + plen - 1].end_sample;
        float conf = words[i].confidence;
        float marg = words[i].margin;
        for (size_t k = 1; k < plen; ++k) {
            conf = std::min(conf, words[i + k].confidence);
            marg = std::min(marg, words[i + k].margin);
        }
        auto rep_parts = split_words(matched->replacement);
        if (rep_parts.empty()) {
            out.push_back(std::move(words[i]));
            ++i;
            continue;
        }
        rep_parts.front().insert(0, lead_punct);
        rep_parts.back().append(tail_punct);
        const size_t span = e1 > s0 ? (e1 - s0) : 0;
        for (size_t r = 0; r < rep_parts.size(); ++r) {
            const size_t ws = s0 + (span * r) / rep_parts.size();
            const size_t we = (r + 1 == rep_parts.size()) ? e1 : (s0 + (span * (r + 1)) / rep_parts.size());
            out.push_back(Word{std::move(rep_parts[r]), ws, we, conf, marg});
        }
        ++applied;
        i += plen;
    }
    words = std::move(out);
    return applied;
}

CohereMelFrontend::CohereMelFrontend(std::vector<float> fb, const std::vector<float> &win400)
    : filterbank_(std::move(fb)),
      hann512_(size_t(n_fft), 0.f),
      fft_setup_(std::make_shared<dsp::FftSetup512>()),
      stft_lanes_(std::min<size_t>(simd::perf_lanes(), dsp::max_stem_lanes)) {
    if (filterbank_.size() != size_t(mels) * size_t(bins) || win400.size() != size_t(win_length))
        throw std::invalid_argument("cohere: invalid mel filterbank or 400-sample Hann window");
    const size_t pad_left = size_t(n_fft - win_length) / 2; // 56
    std::copy(win400.begin(), win400.end(), hann512_.begin() + std::ptrdiff_t(pad_left));
    cache_key_ = dsp::make_mel_cache_key(filterbank_.data(), hann512_.data(), kCohereMelSpec);
    band_spans_ = dsp::compute_mel_band_spans(filterbank_.data(), /*require_nonneg=*/true);
}

const std::vector<float> &CohereMelFrontend::compute(const float *samples, int n, int &out_frames,
                                                     CohereMelScratch &sc) const {
    if (filterbank_.size() != size_t(mels) * size_t(bins) || hann512_.size() != size_t(n_fft) || !fft_setup_)
        throw std::invalid_argument("cohere: mel frontend uninitialized");
    if (!samples || n < 2 * hop) {
        out_frames = 0;
        sc.last_prefix_same = 0;
        sc.mel.clear();
        return sc.mel;
    }
    out_frames = n / hop;
    return dsp::compute_log_mel_512(samples, n, out_frames, filterbank_.data(), hann512_.data(), kCohereMelSpec, sc,
                                    fft_setup_->setup, stft_lanes_, &cache_key_, band_spans_.data());
}

size_t CohereSubsampling::heap_weight_bytes() const noexcept {
    size_t total = (c0_wb.size() + dw1_w.size() + dw1_b.size() + pw1_w.size() + pw1_b.size() + dw2_w.size() +
                    dw2_b.size() + pw2_w.size() + pw2_b.size() + out_w.size() + out_b.size()) *
                   sizeof(float);
    total += out_w_f16.size() * sizeof(float16_t);
    return total;
}

// Receptive-field law across Conv0(3x3,s2,p1) -> DW1(3x3,s2,p1) -> PW1(1x1) -> DW2(3x3,s2,p1) -> PW2(1x1) -> Linear:
// output column t in [0, h3) depends solely on mel frames [max(0, 8*t - 7), min(frames - 1, 8*t + 7)]
// (M_max(t) = 8*t + 7; interior to a prefix of F_prev mel frames iff 8*t + 7 < F_prev). Incremental cross-tick
// subsampler column reuse across growing windows (F_curr > F_prev) is intentionally omitted because
// CohereMelFrontend::compute applies utterance-wide Bessel standardization (L_{f,m} - mu_m(F)) / (sigma_m(F) + eps),
// mutating every prefix mel frame when F changes (and SiLU + conv biases are not affine-equivariant).
const std::vector<float> &CohereSubsampling::run(const float *mel, int frames, Scratch &sc, int &out_t,
                                                 simd::LaneTeam *team) const {
    if (frames <= 0 || !mel) {
        out_t = 0;
        sc.planar.clear();
        return sc.planar;
    }
    const int h1 = (frames + 1) / 2, w1 = mels / 2; // 64
    const int h2 = (h1 + 1) / 2, w2 = w1 / 2;       // 32
    const int h3 = (h2 + 1) / 2, w3 = w2 / 2;       // 16
    const int hw3 = h3 * w3;

    const size_t base_lanes =
        std::min<size_t>(this->stem_lanes > 0 ? this->stem_lanes : simd::perf_lanes(), dsp::max_stem_lanes);
    const size_t eff_lanes = (team && team->lanes() > 1) ? std::min(base_lanes, team->lanes()) : size_t(1);

    // Pre-size sc.a so tiled x2 [256*max_tile_hw2] and final feat [4096*h3] alias (disjoint phases) ahead of x5
    // [256*hw3]: 3.50 MiB at h3=112 (aliased with decoder FP16 self_k 1.77 MiB via SharedScratchVec).
    // sc.block holds only transient single-stage per-lane tiles: 2.26 MiB at h3=112 (aliased with FP16 self_v 1.77 MiB).
    out_t = h3;
    const size_t t_len = size_t(out_t);
    const int max_tile_h2 = std::min(h2, 2 * sub_tile_h3 + 1);
    const int max_tile_h1 = std::min(h1, 2 * max_tile_h2 + 1);
    const size_t max_tile_hw2 = size_t(max_tile_h2) * size_t(w2);
    const size_t max_tile_hw1 = size_t(max_tile_h1) * size_t(w1);
    const size_t x2_or_feat = align_up_32(std::max(size_t(sub_channels) * max_tile_hw2, size_t(feat_dim) * t_len));
    const size_t x5_floats = align_up_32(size_t(sub_channels) * size_t(hw3));
    float *sc_a = dsp::reset_buf(sc.a, x2_or_feat + x5_floats);
    float *x2_tile = sc_a;
    float *x5 = sc_a + x2_or_feat;

    const size_t conv0_need =
        align_up_32(size_t(dsp::conv0_taps) * max_tile_hw1) + eff_lanes * align_up_32(size_t(conv0_block) * max_tile_hw1);
    const size_t pw1_need = eff_lanes * align_up_32(size_t(conv0_block) * max_tile_hw2);
    const size_t pw2_need = eff_lanes * align_up_32(size_t(conv0_block) * size_t(hw3));
    constexpr int out_row_tile = 16;
    const size_t out_lane_stride = align_up_32(size_t(out_row_tile) * size_t(feat_dim));
    float *blk = dsp::reset_buf(sc.block, std::max({conv0_need, pw1_need, pw2_need, eff_lanes * out_lane_stride}));

    const size_t n_cblk = size_t(sub_channels / conv0_block);

    // 1. Fuse Conv0 + DW1 + PW1 + DW2 over h3 height tiles (tile_h3 = 16, conv0_block = 16) via work-stealing
    // LaneTeam (0 GCD wakes, straggler-free across M-series clusters and iOS P+E cores).
    for (int h3_0 = 0; h3_0 < h3; h3_0 += sub_tile_h3) {
        const int h3_1 = std::min(h3, h3_0 + sub_tile_h3);
        const int t_h3 = h3_1 - h3_0;
        const int ih2_lo = std::max(0, 2 * h3_0 - 1);
        const int ih2_hi = std::min(h2, 2 * h3_1);
        const int t_h2 = ih2_hi - ih2_lo;
        const int t_hw2 = t_h2 * w2;
        const int ih1_lo = std::max(0, 2 * ih2_lo - 1);
        const int ih1_hi = std::min(h1, 2 * ih2_hi);
        const int t_h1 = ih1_hi - ih1_lo;
        const int t_hw1 = t_h1 * w1;

        const size_t x1_lane_stride = align_up_32(size_t(conv0_block) * size_t(t_hw1));
        const size_t x3_lane_stride = align_up_32(size_t(conv0_block) * size_t(t_hw2));
        float *col = blk;
        float *x1_lanes = blk + align_up_32(size_t(dsp::conv0_taps) * size_t(t_hw1));

        dsp::im2col_3x3_s2_mel(mel, frames, w1, ih1_lo, t_h1, col);
        parallel_stem_steal(eff_lanes, n_cblk, team, [&](size_t lane, size_t bi) {
            const int c = int(bi) * conv0_block;
            float *x1 = x1_lanes + lane * x1_lane_stride;
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, conv0_block, t_hw1, dsp::conv0_taps, 1.f,
                        c0_wb.data() + size_t(c) * dsp::conv0_taps, dsp::conv0_taps, col, t_hw1, 0.f, x1, t_hw1);
            silu_fast_inplace(x1, size_t(conv0_block) * size_t(t_hw1));
            dsp::depthwise_3x3_s2_tile<dsp::DwInputAct::none>(
                x1, conv0_block, t_h1, w1, h1, ih1_lo, ih2_lo, t_h2, t_h2, dw1_w.data() + size_t(c) * 9,
                dw1_b.data() + c, nullptr, x2_tile + size_t(c) * size_t(t_hw2), ih2_lo);
        });

        parallel_stem_steal(eff_lanes, n_cblk, team, [&](size_t lane, size_t bi) {
            const int c = int(bi) * conv0_block;
            float *x3 = blk + lane * x3_lane_stride;
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, conv0_block, t_hw2, sub_channels, 1.f,
                        pw1_w.data() + size_t(c) * size_t(sub_channels), sub_channels, x2_tile, t_hw2, 0.f, x3,
                        t_hw2);
            for (int k = 0; k < conv0_block; ++k)
                silu_apply_inplace<true>(x3 + size_t(k) * size_t(t_hw2), size_t(t_hw2), pw1_b[size_t(c + k)]);
            dsp::depthwise_3x3_s2_tile<dsp::DwInputAct::none>(
                x3, conv0_block, t_h2, w2, h2, ih2_lo, h3_0, t_h3, h3, dw2_w.data() + size_t(c) * 9,
                dw2_b.data() + c, nullptr, x5 + size_t(c) * size_t(hw3), 0);
        });
    }

    // 2. Fused PW2 (1x1 + bias + fast NEON SiLU) + repack [256][h3][16] -> feat [4096][h3] reusing dead x2_tile region.
    float *feat = sc_a;
    const size_t pw2_lane_stride = align_up_32(size_t(conv0_block) * size_t(hw3));
    parallel_stem_steal(eff_lanes, n_cblk, team, [&](size_t lane, size_t bi) {
        const int c = int(bi) * conv0_block;
        float *x6 = blk + lane * pw2_lane_stride;
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, conv0_block, hw3, sub_channels, 1.f,
                    pw2_w.data() + size_t(c) * size_t(sub_channels), sub_channels, x5, hw3, 0.f, x6, hw3);
        for (int k = 0; k < conv0_block; ++k) {
            float *src = x6 + size_t(k) * size_t(hw3);
            silu_apply_inplace<true>(src, size_t(hw3), pw2_b[size_t(c + k)]);
            vDSP_mtrans(src, 1, feat + size_t((c + k) * sub_freq) * t_len, 1, size_t(sub_freq), t_len);
        }
    });

    // 3. Final linear projection planar = out_w * feat + out_b (widening 16-row L2-hot FP16 tiles on the fly).
    sc.planar.resize(size_t(enc_hidden) * t_len);
    const auto add_out_bias = [&](int r0, int r_cnt) {
        for (int k = 0; k < r_cnt; ++k) {
            float *row = sc.planar.data() + size_t(r0 + k) * t_len;
            vDSP_vsadd(row, 1, out_b.data() + r0 + k, row, 1, t_len);
        }
    };
    if (const float16_t *w_f16 = out_weights_f16()) {
        const size_t n_oblk = size_t((enc_hidden + out_row_tile - 1) / out_row_tile);
        parallel_stem_steal(eff_lanes, n_oblk, team, [&](size_t lane, size_t oi) {
            const int r0 = int(oi) * out_row_tile;
            const int r_cnt = std::min(out_row_tile, enc_hidden - r0);
            float *w_tile = blk + lane * out_lane_stride;
            ane_io::f16_to_f32(w_f16 + size_t(r0) * size_t(feat_dim), w_tile, size_t(r_cnt) * size_t(feat_dim));
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, r_cnt, out_t, feat_dim, 1.f, w_tile, feat_dim,
                        feat, out_t, 0.f, sc.planar.data() + size_t(r0) * t_len, out_t);
            add_out_bias(r0, r_cnt);
        });
    } else {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, enc_hidden, out_t, feat_dim, 1.f, out_w.data(), feat_dim,
                    feat, out_t, 0.f, sc.planar.data(), out_t);
        add_out_bias(0, enc_hidden);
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
    simd::dequantize_row(lm_head.view(), size_t(tok_id), dst);
}

void CohereDecoder::warm_team(size_t lanes) const {
    const size_t eff_lanes = std::clamp<size_t>(lanes, 1, simd::LaneTeam::max_team_lanes);
    if (!team_ || team_->lanes() != eff_lanes)
        team_ = std::make_unique<simd::LaneTeam>(eff_lanes);
}

simd::LaneTeam *CohereDecoder::mutable_team(size_t lanes) const {
    warm_team(lanes);
    return team_.get();
}

std::vector<Word> CohereDecoder::decode(const float *enc_row, int valid_t, size_t n_samples, Language language,
                                        bool clean_mode, size_t lanes, Scratch &sc, const int *draft_ids,
                                        size_t draft_count, size_t active_samples,
                                        const CohereHotwordTrie *hotwords, uint64_t enc_epoch) const {
    if (!enc_row || valid_t <= 0)
        return {};
    if (layers.empty() || int(layers.size()) != vocab.dec_layers)
        throw std::invalid_argument("cohere: decoder layers.size() mismatches vocab.dec_layers");

    const auto prompt = vocab.build_prompt(language, clean_mode, true);
    const int prompt_len = int(prompt.size());
#if defined(__APPLE__) && TARGET_OS_IPHONE && !TARGET_OS_SIMULATOR
    const int tok_per_frame_cap = (os_proc_available_memory() < (128ULL << 20)) ? 2 : 4;
#else
    constexpr int tok_per_frame_cap = 4;
#endif
    const int max_gen = std::min(vocab.max_length - prompt_len, std::max(32, valid_t * tok_per_frame_cap));
    if (max_gen <= 0)
        return {};

    const int max_draft_cap = std::min(std::max(0, max_gen - 1), max_spec_draft_tokens);
    const int pf_cap = prompt_len + max_draft_cap;
    const int verif_cap = 1 + max_draft_cap;

    const size_t cross_kv_elems =
        size_t(vocab.dec_layers) * size_t(vocab.dec_q_heads) * size_t(valid_t) * size_t(vocab.dec_head_dim);
    const bool reuse_cross_kv =
        enc_epoch != 0 && sc.cached_cross_kv_owner == this && sc.cached_cross_kv_epoch == enc_epoch &&
        sc.cached_cross_kv_valid_t == valid_t && sc.cross_k.size() >= cross_kv_elems &&
        sc.cross_v.size() >= cross_kv_elems;

    // Adaptively cap draft_len from recent draft_accepted / draft_offered EMA on non-exact live ticks so noisy/unstable
    // windows snap verif_len = 1 + draft_len down to 4x4 lm_head tiles (floor draft_len = 3 -> verif_len = 4, 512 tile
    // summaries) instead of overshooting to verif_len = 43 (5,504 tile summaries), while keeping >= 0.42 unthrottled so
    // clean sliding-window boundary revisions never lose speculative batching steps.
    const auto adaptive_draft_cap = [](float accept_ema, int max_cap) noexcept -> int {
        if (max_cap <= 3 || !(accept_ema < 0.52f))
            return max_cap;
        const float norm = accept_ema <= 0.18f ? 0.f : ((accept_ema - 0.18f) / 0.34f);
        const int raw_cap = 3 + int(norm * float(max_cap - 3) + 0.5f);
        const int tile4_cap = ((raw_cap + 3) & ~3) - 1;
        return std::clamp(tile4_cap, 3, max_cap);
    };

    int draft_len = 0;
    if (draft_ids && draft_count > 0 && max_draft_cap > 0) {
        const int base_allowed = std::min(max_draft_cap, std::max(12, valid_t));
        const int req_draft = int(std::min<size_t>(draft_count, size_t(base_allowed)));
        draft_len = reuse_cross_kv ? req_draft : adaptive_draft_cap(sc.draft_accept_ema, req_draft);
        for (int i = 0; i < draft_len; ++i) {
            const int tid = draft_ids[i];
            if (tid < 0 || tid >= vocab.dec_vocab || tid == vocab.eos_id || tid == vocab.nospeech_id) {
                draft_len = i;
                break;
            }
        }
    }

    const size_t eff_lanes = std::clamp<size_t>(lanes, 1, simd::LaneTeam::max_team_lanes);
    if (!team_ || team_->lanes() != eff_lanes)
        team_ = std::make_unique<simd::LaneTeam>(eff_lanes);

    const size_t eff_samples = active_samples > 0 ? std::min(active_samples, n_samples) : n_samples;
    const int active_frames =
        eff_samples > 0 ? int(std::min<size_t>(size_t(valid_t), (eff_samples + frame_samples - 1) / frame_samples))
                        : valid_t;
    DecodeSession session(*this, *team_, sc, valid_t, active_frames, prompt_len, max_gen, clean_mode, hotwords,
                          &prompt);
    session.reserve_scratch(pf_cap, verif_cap, reuse_cross_kv);
    sc.draft_offered = size_t(draft_len);
    sc.cross_kv_reuses = reuse_cross_kv ? 1u : 0u;

    // 1. Precompute binary16 cross-attention K/V across [0..valid_t) unless enc_epoch matches cached cross_k/v.
    if (!reuse_cross_kv) {
        session.precompute_cross_kv(enc_row);
        if (enc_epoch != 0) {
            sc.cached_cross_kv_owner = this;
            sc.cached_cross_kv_epoch = enc_epoch;
            sc.cached_cross_kv_valid_t = valid_t;
        }
    }

    // 2. Batched causal prompt (+ optional self-speculative draft) prefill & greedy verification.
    float *pf_dst = sc.pf_x.data();
    for (const int tok : prompt) {
        sc.history.push_back(tok);
        lookup_embedding(tok, pf_dst);
        pf_dst += session.d_dec;
    }
    for (int d = 0; d < draft_len; ++d, pf_dst += session.d_dec)
        lookup_embedding(draft_ids[d], pf_dst);

    bool done = session.step_span(/*base_pos=*/0, /*span_len=*/prompt_len + draft_len, /*out_offset=*/prompt_len - 1,
                                  draft_ids, draft_len);

    // 3. Single-token autoregressive continuation until EOS, nospeech, repetition trim, or max_pos saturation.
    while (!done && int(sc.history.size()) < session.max_pos) {
        const int pos = int(sc.history.size()) - 1;
        lookup_embedding(sc.history.back(), sc.pf_x.data());
        done = session.step_span(/*base_pos=*/pos, /*span_len=*/1, /*out_offset=*/0, nullptr, 0);
    }
    if (!done && int(sc.history.size()) >= session.max_pos) {
        std::fprintf(stderr, "ane-dictate: cohere decoder truncated at max_gen=%d (valid_t=%d, tok_per_frame_cap=%d)\n",
                     max_gen, valid_t, tok_per_frame_cap);
    }

    sc.draft_accepted = std::min({sc.draft_accepted, sc.draft_offered, sc.gen_ids.size()});
    if (sc.draft_offered > 0) {
        // Credit up to 3 right-edge boundary tokens on non-empty prefix matches (normal sliding-window right-fade
        // growth), weight downward decay by offered length, and recover fast (0.65) on 100%-matched censored probes.
        const size_t eff_acc =
            sc.draft_accepted > 0 ? std::min(sc.draft_offered, sc.draft_accepted + 3u) : size_t(0);
        const float obs_rate = std::clamp(float(eff_acc) / float(sc.draft_offered), 0.f, 1.f);
        const float down_alpha =
            sc.draft_accepted == 0
                ? (0.50f * std::clamp(float(sc.draft_offered) / 8.f, 0.20f, 1.0f))
                : (0.32f * std::clamp(float(sc.draft_offered) / 16.f, 0.15f, 1.0f));
        const float up_alpha = (sc.draft_accepted == sc.draft_offered) ? 0.65f : 0.50f;
        const float ema_alpha = obs_rate < sc.draft_accept_ema ? down_alpha : up_alpha;
        sc.draft_accept_ema = std::clamp((1.f - ema_alpha) * sc.draft_accept_ema + ema_alpha * obs_rate, 0.f, 1.f);
    } else {
        sc.draft_accept_ema = 1.0f;
    }
    sc.hotword_hits =
        (hotwords && hotwords->has_trie()) ? hotwords->count_matches(sc.gen_ids.data(), sc.gen_ids.size()) : 0;

    // 4. Subword-to-word grouping & monotonic Viterbi onset alignment.
    return session.align_words_viterbi(session.group_words(), n_samples);
}

size_t CohereDecoder::quantized_weight_bytes() const {
    return sum_decoder_matrix_bytes(
        *this,
        [](const CohereMatrix8 &m) -> size_t {
            return (m.weights() ? m.rows * m.cols * sizeof(int8_t) : 0) + (m.scales() ? m.rows * sizeof(float) : 0);
        },
        [](const CohereMatrix4 &m) -> size_t {
            const size_t n_blk = m.cols / simd::q4_block_size;
            return (m.weights() ? m.rows * (m.cols >> 1) * sizeof(uint8_t) : 0) +
                   (m.scales() ? m.rows * n_blk * sizeof(float16_t) : 0);
        });
}

size_t CohereDecoder::total_weight_bytes() const { return quantized_weight_bytes() + unquantized_weight_bytes(*this); }

size_t CohereDecoder::heap_weight_bytes() const {
    return sum_decoder_matrix_bytes(
               *this,
               [](const CohereMatrix8 &m) -> size_t {
                   return m.owned_w.size() * sizeof(int8_t) + m.scale.size() * sizeof(float) +
                          m.bias.size() * sizeof(float);
               },
               [](const CohereMatrix4 &m) -> size_t {
                   return m.owned_w.size() * sizeof(uint8_t) + m.scale.size() * sizeof(float16_t) +
                          m.bias.size() * sizeof(float);
               }) +
           unquantized_weight_bytes(*this);
}

CohereCpuHead load_cohere_cpu_head(const std::string &safetensors_path, CohereVocab vocab, bool prewarm_team) {
    const int d_dec = vocab.dec_hidden, d_enc = vocab.enc_hidden, ffn = vocab.dec_ffn;
    const int qh = vocab.dec_q_heads, kvh = vocab.dec_kv_heads, hd = vocab.dec_head_dim;

    if (d_dec <= 0 || d_dec % 16 != 0 || d_enc <= 0 || d_enc % 16 != 0 || ffn <= 0 || ffn % 16 != 0)
        throw std::runtime_error("cohere: dec_hidden, enc_hidden, and dec_ffn must be positive multiples of 16");
    if (qh <= 0 || kvh <= 0 || hd <= 0 || hd % 2 != 0 || qh % kvh != 0 || int64_t(qh) * int64_t(hd) != int64_t(d_dec))
        throw std::runtime_error("cohere: invalid decoder head geometry (require qh % kvh == 0, qh * hd == d_dec)");
    if (vocab.dec_layers <= 0)
        throw std::runtime_error("cohere: dec_layers must be positive");
    validate_cohere_vocab(vocab);

    ane_io::SafetensorsFile st(safetensors_path);
    const auto &mapped = st.mapped_file();

    // MappedFile already issued F_RDADVISE across the file on Darwin; avoid duplicate MADV_WILLNEED and skip
    // synchronously faulting untouched .q/.q4 pages (82 MiB). Tensor extraction below faults only metadata,
    // norms, special embeds, sub.out.w, and .s4 scales.
    CohereMelFrontend mel(st.take_f32("mel.filters", {mels, bins}), st.take_f32("mel.window", {win_length}));
    CohereSubsampling sub = load_subsampling_weights(st, mapped, vocab.enc_hidden);
    CohereDecoder dec = load_decoder_weights(st, mapped, std::move(vocab));
    st.check_consumed();

    std::shared_ptr<const MappedFile> head_map = (sub.mapped_file || dec.mapped_file) ? mapped : nullptr;
    if (prewarm_team)
        dec.warm_team(simd::perf_lanes());
    return CohereCpuHead{std::move(head_map), std::move(mel), std::move(sub), std::move(dec)};
}

CohereBackend::CohereBackend(CohereCpuHead &&head)
    : mel_(std::move(head.mel)), sub_(std::move(head.sub)), decoder_(std::move(head.decoder)),
      lanes_(simd::perf_lanes()) {
#if defined(__APPLE__) && TARGET_OS_IPHONE && !TARGET_OS_SIMULATOR
    if (os_proc_available_memory() >= (64ULL << 20))
        decoder_.warm_team(lanes_);
#else
    decoder_.warm_team(lanes_);
#endif
}

void CohereBackend::set_vocab(const std::string &vocab_path) {
    if (vocab_path.empty()) {
        hotwords_ = CohereHotwordTrie{};
        draft_cache_.clear();
        return;
    }
    const VocabConfig cfg = load_vocab_config(vocab_path);
    hotwords_ = CohereHotwordTrie(cfg, decoder_.vocab);
    draft_cache_.clear();
}

void CohereBackend::set_active_languages(LanguageMask mask) {
    active_languages_ = mask.empty() ? LanguageMask::all_supported() : mask;
}

void CohereBackend::trim_idle_scratch() {
    mel_scratch_.trim();
    sub_scratch_.trim();
    dec_scratch_.trim();
    draft_cache_.trim();
    enc_epoch_ = 0;
    decoder_.trim_team();
    if (decoder_.mapped_file)
        decoder_.mapped_file->advise_dontneed();
}

size_t CohereBackend::scratch_capacity_bytes() const noexcept {
    return mel_scratch_.capacity_bytes() + sub_scratch_.capacity_bytes() + dec_scratch_.capacity_bytes() +
           draft_cache_.capacity_bytes();
}

Language CohereBackend::resolve_language(Language language) const noexcept {
    if (language == Language::detect) {
        if (const auto single = active_languages_.single_language())
            return *single;
    }
    return language;
}

std::vector<Word> CohereBackend::decode_encoded_piece(const float *enc_out, int valid_t, size_t n_samples,
                                                      Language language, const int *draft_ids, size_t draft_count,
                                                      size_t active_samples, uint64_t enc_epoch) {
    if (valid_t <= 0 || !enc_out)
        return {};
    const Language eff_lang = resolve_language(language);
    const auto t_dec0 = Clock::now();
    std::vector<Word> words =
        decoder_.decode(enc_out, valid_t, n_samples, eff_lang, clean_mode_, lanes_, dec_scratch_, draft_ids,
                        draft_count, active_samples, hotwords_.empty() ? nullptr : &hotwords_, enc_epoch);
    const size_t rep_hits = hotwords_.apply_replacements(words);
    timing_.hotword_hits += dec_scratch_.hotword_hits + rep_hits;
    timing_.draft_offered += dec_scratch_.draft_offered;
    timing_.draft_accepted += dec_scratch_.draft_accepted;
    timing_.generated_tokens += dec_scratch_.gen_ids.size();
    timing_.decoder_steps += dec_scratch_.decoder_steps;
    timing_.cross_kv_reuses += dec_scratch_.cross_kv_reuses;
    timing_.l0_prompt_reuses += dec_scratch_.l0_prompt_reuses;
    timing_.decoder_ms += ms_since(t_dec0);
    return words;
}

namespace {

struct SpeechSpan {
    bool found = false;
    size_t start = 0;
    size_t end = 0;
};

// Lightweight O(N) zero-alloc active-speech detector on a 10 ms cell grid matching audio_io.cpp is_silent()
// energy/speech-band conventions (-60 dBFS AC RMS + 90 Hz first-difference gate, 3-of-6 active 20 ms frames).
SpeechSpan find_speech_span(const float *samples, size_t n) noexcept {
    constexpr size_t cell = audio::sample_rate / 100; // 10 ms (160 samples)
    constexpr double min_cell_rms = audio::speech_gate_rms;
    constexpr double min_cell_sq = min_cell_rms * min_cell_rms * double(cell);
    constexpr double min_diff_ratio = 0.035 * 0.035;
    if (!samples || n < 2 * cell)
        return {};
    const size_t n_cells = n / cell;
    double prev_sum = 0.0, prev_sq = 0.0, prev_diff = 0.0;
    float prev_last = samples[0];
    bool prev_loud = false;
    uint32_t mask = 0;
    int active_run = 0;
    SpeechSpan span{};
    double active_rms_sum = 0.0;
    double active_rms_sq = 0.0;
    size_t active_rms_cnt = 0;
    for (size_t c = 0; c < n_cells; ++c) {
        const float *p = samples + c * cell;
        double sum = 0.0, sq = 0.0, diff = 0.0;
        float last = (c == 0) ? p[0] : prev_last;
        for (size_t i = 0; i < cell; ++i) {
            const float x = p[i];
            sum += double(x);
            sq += double(x) * double(x);
            const double d = double(x) - double(last);
            diff += d * d;
            last = x;
        }
        const double var = sq - (sum * sum) / double(cell);
        const bool loud = var >= min_cell_sq;
        const double cell_rms = std::sqrt(std::max(0.0, var / double(cell)));
        active_rms_sum += cell_rms;
        active_rms_sq += cell_rms * cell_rms;
        ++active_rms_cnt;
        if (c > 0) {
            const double f_sum = prev_sum + sum;
            const double f_sq = prev_sq + sq;
            const double f_var = f_sq - (f_sum * f_sum) / double(2 * cell);
            const double f_diff = prev_diff + diff;
            const bool active = prev_loud && loud && f_var > 0.0 && f_diff >= min_diff_ratio * f_var;
            active_run -= int((mask >> 5) & 1u);
            mask = ((mask << 1) & 0x3Fu) | (active ? 1u : 0u);
            active_run += active ? 1 : 0;
            if (active_run >= 3) {
                const size_t win_start = (c >= 6 ? c - 6 : 0) * cell;
                const size_t win_end = std::min(n, (c + 1) * cell);
                if (!span.found) {
                    span.found = true;
                    span.start = win_start;
                }
                span.end = win_end;
            }
        }
        prev_sum = sum;
        prev_sq = sq;
        prev_diff = diff;
        prev_loud = loud;
        prev_last = last;
    }
    // Reject stationary pure tones / steady fan hums (envelope CV < 0.12) that carry zero syllable modulation.
    if (span.found && active_rms_cnt >= 10) {
        const double mean = active_rms_sum / double(active_rms_cnt);
        const double rms_var = std::max(0.0, (active_rms_sq / double(active_rms_cnt)) - mean * mean);
        if (mean <= 0.0 || std::sqrt(rms_var) < 0.12 * mean)
            return {};
    }
    return span;
}

} // namespace

bool CohereBackend::might_need_speech_coverage_recovery(const std::vector<Word> &words, size_t eff_n) noexcept {
    if (words.empty() || eff_n < size_t(audio::sample_rate))
        return false;
    constexpr size_t kTailGap = size_t(audio::sample_rate) * 65 / 100;           // 0.65 s
    constexpr size_t kHeadGap = size_t(audio::sample_rate) * 85 / 100;           // 0.85 s
    constexpr size_t kStretchedWordDur = size_t(audio::sample_rate) * 155 / 100; // 1.55 s
    const size_t last_end = words.back().end_sample;
    if (last_end > 0 && last_end < eff_n && eff_n > last_end + kTailGap)
        return true;
    if (words.front().end_sample > 0 && words.front().start_sample > kHeadGap)
        return true;
    if (eff_n >= size_t(audio::sample_rate) * 3) {
        for (size_t wi = 0; wi < words.size() && wi < 3; ++wi) {
            if (words[wi].end_sample > words[wi].start_sample + kStretchedWordDur)
                return true;
        }
    }
    return false;
}

bool CohereBackend::recover_uncovered_speech(const float *samples, size_t n, size_t eff_n, Language language,
                                             std::vector<Word> &words) {
    if (!samples || words.empty() || !might_need_speech_coverage_recovery(words, eff_n))
        return false;

    const SpeechSpan span = find_speech_span(samples, eff_n);
    if (!span.found)
        return false;

    auto run_slice = [&](const float *buf, size_t len, size_t eff_len) -> std::vector<Word> {
        mel_scratch_.last_prefix_same = 0;
        const float *enc_out = nullptr;
        int valid_t = 0;
        {
            ScratchShareGuard share(sub_scratch_, dec_scratch_);
            valid_t = encode_piece(buf, len, enc_out);
        }
        if (valid_t <= 0 || !enc_out)
            return {};
        (void)eff_len;
        return decode_encoded_piece(enc_out, valid_t, len, language, nullptr, 0, eff_len, enc_epoch_);
    };

    constexpr size_t kTailGap = size_t(audio::sample_rate) * 65 / 100;  // 0.65 s
    constexpr size_t kHeadGap = size_t(audio::sample_rate) * 85 / 100;  // 0.85 s
    constexpr size_t kMinAdvance = size_t(audio::sample_rate) / 2;      // 0.50 s
    constexpr size_t kTailSearchBack = size_t(audio::sample_rate) / 10; // 100 ms
    constexpr size_t kTailSearchFwd = size_t(audio::sample_rate) / 5;   // 200 ms
    constexpr size_t kHeadSearchBack = size_t(audio::sample_rate) * 3 / 10;
    constexpr size_t kHeadSearchFwd = size_t(audio::sample_rate) / 10;

    bool modified_coverage = false;

    // Uncovered tail continuation (L1 decoded, L2 truncated at EOS): max depth 2.
    size_t prev_split = 0;
    for (int depth = 0; depth < 2; ++depth) {
        const size_t last_end = words.back().end_sample;
        if (last_end == 0 || last_end >= eff_n || span.end <= last_end + kTailGap)
            break;
        const size_t lo = std::max(last_end > kTailSearchBack ? last_end - kTailSearchBack : 0,
                                   depth == 0 ? size_t(0) : (prev_split + kMinAdvance));
        const size_t hi = std::min(eff_n, std::max(lo, last_end + kTailSearchFwd));
        size_t split = (lo < hi) ? quietest_point(samples, lo, hi) : lo;
        if (depth > 0 && split < prev_split + kMinAdvance)
            split = prev_split + kMinAdvance;
        if (split >= eff_n || eff_n - split < size_t(2 * hop) || is_silent(samples + split, eff_n - split))
            break;
        std::vector<Word> tail_words = run_slice(samples + split, n - split, eff_n - split);
        if (tail_words.empty())
            break;
        modified_coverage = true;
        for (Word &w : tail_words) {
            if (w.end_sample > 0) {
                w.start_sample += split;
                w.end_sample += split;
            }
        }
        size_t start_idx = 0;
        if (same_word(words.back().text, tail_words.front().text))
            start_idx = 1;
        for (size_t i = start_idx; i < tail_words.size(); ++i)
            words.push_back(std::move(tail_words[i]));
        prev_split = split;
    }

    // Uncovered head recovery (L2 decoded, L1 skipped): max depth 1.
    const size_t first_start = words.front().start_sample;
    if (words.front().end_sample > 0 && first_start > span.start + kHeadGap && first_start <= eff_n) {
        const size_t lo = std::max(span.start, first_start > kHeadSearchBack ? first_start - kHeadSearchBack : 0);
        const size_t hi = std::min(eff_n, first_start + kHeadSearchFwd);
        const size_t split = (lo < hi) ? quietest_point(samples, lo, hi) : first_start;
        if (split >= size_t(2 * hop) && split < eff_n && !is_silent(samples, split)) {
            std::vector<Word> head_words = run_slice(samples, split, split);
            if (!head_words.empty()) {
                modified_coverage = true;
                if (same_word(head_words.back().text, words.front().text))
                    head_words.pop_back();
                if (!head_words.empty()) {
                    head_words.reserve(head_words.size() + words.size());
                    for (Word &w : words)
                        head_words.push_back(std::move(w));
                    words = std::move(head_words);
                }
            }
        }
    }

    // Stretched-word recovery (single-window mid-sentence code-switching where the monotonic aligner stretches
    // 1-2 L2 words across >= 1.55 s of skipped L1 speech, leaving start_sample = 0): split the stretched zone at
    // its quietest acoustic seam and re-decode left/right ONLY when it recovers strictly more words (+>= 2 words).
    constexpr size_t kStretchedWordDur = size_t(audio::sample_rate) * 155 / 100; // 1.55 s
    constexpr size_t kStretchedMargin = size_t(audio::sample_rate) / 2;          // 0.50 s
    if (!modified_coverage && eff_n >= size_t(audio::sample_rate) * 3) {
        size_t stretch_lo = 0;
        size_t stretch_hi = 0;
        size_t stretch_w_end = 0;
        for (size_t wi = 0; wi < words.size() && wi < 3; ++wi) {
            const Word &w = words[wi];
            if (w.end_sample > w.start_sample + kStretchedWordDur) {
                const SpeechSpan ws = find_speech_span(samples + w.start_sample, w.end_sample - w.start_sample);
                if (ws.found && (ws.end - ws.start) >= size_t(audio::sample_rate)) {
                    stretch_lo = (wi == 0) ? 0 : words[wi].start_sample;
                    stretch_hi = w.end_sample;
                    stretch_w_end = wi + 1;
                    while (stretch_w_end < words.size() && stretch_w_end < 3 &&
                           words[stretch_w_end].end_sample > words[stretch_w_end].start_sample + kStretchedWordDur) {
                        stretch_hi = words[stretch_w_end].end_sample;
                        ++stretch_w_end;
                    }
                    break;
                }
            }
        }
        if (stretch_hi > stretch_lo + 2 * kStretchedMargin && stretch_hi <= eff_n) {
            const size_t q_lo = stretch_lo + kStretchedMargin;
            const size_t q_hi = stretch_hi - kStretchedMargin;
            const size_t split = (q_lo < q_hi) ? quietest_point(samples, q_lo, q_hi) : (stretch_lo + stretch_hi) / 2;
            if (split >= size_t(2 * hop) && eff_n - split >= size_t(2 * hop) &&
                !is_silent(samples, split) && !is_silent(samples + split, eff_n - split)) {
                std::vector<Word> left_w = run_slice(samples, split, split);
                std::vector<Word> right_w = run_slice(samples + split, n - split, eff_n - split);
                for (Word &w : right_w) {
                    if (w.end_sample > 0) {
                        w.start_sample += split;
                        w.end_sample += split;
                    }
                }
                if (!left_w.empty() && !right_w.empty() && same_word(left_w.back().text, right_w.front().text))
                    right_w.erase(right_w.begin());
                if (left_w.size() + right_w.size() >= words.size() + 2) {
                    modified_coverage = true;
                    left_w.reserve(left_w.size() + right_w.size());
                    for (Word &w : right_w)
                        left_w.push_back(std::move(w));
                    words = std::move(left_w);
                }
            }
        }
    }

    return modified_coverage;
}

std::vector<Word> CohereBackend::transcribe_words(const float *samples, size_t n, Language language) {
    const size_t eff_n = trim_trailing_zero_pad(samples, n);
    if (!samples || eff_n < size_t(2 * hop) || is_silent(samples, eff_n)) {
        draft_cache_.clear();
        return {};
    }
    mel_scratch_.last_prefix_same = 0;
    const float *enc_out = nullptr;
    int valid_t = 0;
    {
        ScratchShareGuard share(sub_scratch_, dec_scratch_);
        valid_t = encode_piece(samples, n, enc_out);
    }
    if (valid_t <= 0 || !enc_out) {
        draft_cache_.clear();
        return {};
    }
    const Language eff_lang = resolve_language(language);
    constexpr size_t kConditionedTailSlack = 960;
    const size_t prefix_same = mel_scratch_.last_prefix_same;
    const bool use_draft = !draft_cache_.token_ids.empty() && draft_cache_.language == eff_lang &&
                           draft_cache_.clean_mode == clean_mode_ && prefix_same >= size_t(2 * hop) &&
                           eff_n + frame_samples >= draft_cache_.prev_samples &&
                           prefix_same + kConditionedTailSlack >= draft_cache_.prev_samples;
    std::vector<Word> words = decode_encoded_piece(enc_out, valid_t, n, language,
                                                   use_draft ? draft_cache_.token_ids.data() : nullptr,
                                                   use_draft ? draft_cache_.token_ids.size() : 0, eff_n,
                                                   enc_epoch_);
    draft_cache_.token_ids.reserve(size_t(max_spec_draft_tokens));
    const size_t keep = std::min(dec_scratch_.gen_ids.size(), size_t(max_spec_draft_tokens));
    draft_cache_.token_ids.assign(dec_scratch_.gen_ids.begin(),
                                  dec_scratch_.gen_ids.begin() + std::ptrdiff_t(keep));
    draft_cache_.prev_samples = eff_n;
    draft_cache_.language = eff_lang;
    draft_cache_.clean_mode = clean_mode_;

    if (recover_uncovered_speech(samples, n, eff_n, language, words))
        draft_cache_.clear();
    return words;
}

std::string CohereBackend::transcribe(const float *samples, size_t n, Language language) {
    return dictate::join_words(transcribe_words(samples, n, language));
}

} // namespace dictate::cohere
