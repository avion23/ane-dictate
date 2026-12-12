#include "ane/fp16.hpp"

#include <algorithm>
#include <cstring>

namespace dictate::ane_io {
namespace {

constexpr uint32_t f32_exponent_mask = 0x7F800000u;
constexpr uint32_t f32_abs_mask = 0x7FFFFFFFu;
constexpr uint32_t f32_f16_overflow_bits = 0x477FF000u; // |x| == 65520.0f in IEEE binary32
constexpr uint16_t f16_exponent_mask = 0x7C00u;

inline bool non_finite_f32(float v) {
    uint32_t bits;
    std::memcpy(&bits, &v, sizeof bits);
    return (bits & f32_exponent_mask) == f32_exponent_mask;
}

} // namespace

bool all_finite(const float *x, size_t n) {
    if (n == 0)
        return true;
    const uint32x4_t mask = vdupq_n_u32(f32_exponent_mask);
    uint32x4_t bad = vdupq_n_u32(0);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const uint32x4_t v = vreinterpretq_u32_f32(vld1q_f32(x + i));
        bad = vorrq_u32(bad, vceqq_u32(vandq_u32(v, mask), mask));
    }
    if (vmaxvq_u32(bad) != 0)
        return false;
    for (; i < n; ++i) {
        if (non_finite_f32(x[i]))
            return false;
    }
    return true;
}

bool all_finite_f16(const float16_t *x, size_t n) {
    if (n == 0)
        return true;
    const uint16x8_t mask = vdupq_n_u16(f16_exponent_mask);
    uint16x8_t bad = vdupq_n_u16(0);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const uint16x8_t v = vreinterpretq_u16_f16(vld1q_f16(x + i));
        bad = vorrq_u16(bad, vceqq_u16(vandq_u16(v, mask), mask));
    }
    if (vmaxvq_u16(bad) != 0)
        return false;
    for (; i < n; ++i) {
        uint16_t bits;
        std::memcpy(&bits, x + i, sizeof bits);
        if ((bits & f16_exponent_mask) == f16_exponent_mask)
            return false;
    }
    return true;
}

bool to_f16(const float *src, float16_t *dst, size_t n) {
    if (n == 0)
        return true;
    const uint32x4_t abs_mask = vdupq_n_u32(f32_abs_mask);
    const uint32x4_t limit = vdupq_n_u32(f32_f16_overflow_bits);
    uint32x4_t bad = vdupq_n_u32(0);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const float32x4_t s0 = vld1q_f32(src + i);
        const float32x4_t s1 = vld1q_f32(src + i + 4);
        bad = vorrq_u32(bad, vcgeq_u32(vandq_u32(vreinterpretq_u32_f32(s0), abs_mask), limit));
        bad = vorrq_u32(bad, vcgeq_u32(vandq_u32(vreinterpretq_u32_f32(s1), abs_mask), limit));
        const float16x4_t lo = vcvt_f16_f32(s0);
        vst1q_f16(dst + i, vcvt_high_f16_f32(lo, s1));
    }
    bool finite = vmaxvq_u32(bad) == 0;
    for (; i < n; ++i) {
        uint32_t bits = 0;
        std::memcpy(&bits, src + i, sizeof bits);
        finite = finite && ((bits & f32_abs_mask) < f32_f16_overflow_bits);
        dst[i] = float16_t(src[i]);
    }
    return finite;
}

void f16_to_f32(const float16_t *src, float *dst, size_t n) {
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const float16x8_t a = vld1q_f16(src + i), b = vld1q_f16(src + i + 8);
        vst1q_f32(dst + i, vcvt_f32_f16(vget_low_f16(a)));
        vst1q_f32(dst + i + 4, vcvt_high_f32_f16(a));
        vst1q_f32(dst + i + 8, vcvt_f32_f16(vget_low_f16(b)));
        vst1q_f32(dst + i + 12, vcvt_high_f32_f16(b));
    }
    for (; i + 4 <= n; i += 4)
        vst1q_f32(dst + i, vcvt_f32_f16(vld1_f16(src + i)));
    for (; i < n; ++i)
        dst[i] = float(src[i]);
}

bool transpose_planar_f16_to_row_checked(const float16_t *src, size_t stride, size_t channels, size_t valid_t,
                                         float *dst) {
    const size_t c4 = channels & ~size_t(3), t4 = valid_t & ~size_t(3);
    const uint32x4_t mask = vdupq_n_u32(f32_exponent_mask);
    uint32x4_t bad = vdupq_n_u32(0);
    bool scalar_bad = false;
    for (size_t t = 0; t < t4; t += 4) {
        float *d0 = dst + t * channels, *d1 = d0 + channels, *d2 = d1 + channels, *d3 = d2 + channels;
        const float16_t *col = src + t;
        size_t c = 0;
        for (; c < c4; c += 4, col += 4 * stride) {
            const float32x4_t r0 = vcvt_f32_f16(vld1_f16(col));
            const float32x4_t r1 = vcvt_f32_f16(vld1_f16(col + stride));
            const float32x4_t r2 = vcvt_f32_f16(vld1_f16(col + 2 * stride));
            const float32x4_t r3 = vcvt_f32_f16(vld1_f16(col + 3 * stride));
            const auto exponent_set = [&](float32x4_t v) {
                return vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v), mask), mask);
            };
            bad = vorrq_u32(vorrq_u32(bad, vorrq_u32(exponent_set(r0), exponent_set(r1))),
                            vorrq_u32(exponent_set(r2), exponent_set(r3)));
            const float32x4x2_t a = vtrnq_f32(r0, r1), b = vtrnq_f32(r2, r3);
            vst1q_f32(d0 + c, vcombine_f32(vget_low_f32(a.val[0]), vget_low_f32(b.val[0])));
            vst1q_f32(d1 + c, vcombine_f32(vget_low_f32(a.val[1]), vget_low_f32(b.val[1])));
            vst1q_f32(d2 + c, vcombine_f32(vget_high_f32(a.val[0]), vget_high_f32(b.val[0])));
            vst1q_f32(d3 + c, vcombine_f32(vget_high_f32(a.val[1]), vget_high_f32(b.val[1])));
        }
        for (; c < channels; ++c, col += stride) {
            for (size_t k = 0; k < 4; ++k) {
                const float v = float(col[k]);
                scalar_bad |= non_finite_f32(v);
                dst[(t + k) * channels + c] = v;
            }
        }
    }
    for (size_t t = t4; t < valid_t; ++t) {
        float *row = dst + t * channels;
        for (size_t c = 0; c < channels; ++c) {
            const float v = float(src[c * stride + t]);
            scalar_bad |= non_finite_f32(v);
            row[c] = v;
        }
    }
    return !scalar_bad && vmaxvq_u32(bad) == 0;
}

} // namespace dictate::ane_io
