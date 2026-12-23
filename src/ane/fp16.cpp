#include "ane/fp16.hpp"

#include <type_traits>
#include <cstring>

namespace dictate::ane_io {
namespace {

inline bool non_finite_f32(float v) noexcept {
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
        finite = finite && f32_bits_fit_f16(bits);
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

namespace {

inline bool non_finite_f16(float16_t v) noexcept {
    uint16_t bits;
    std::memcpy(&bits, &v, sizeof bits);
    return (bits & f16_exponent_mask) == f16_exponent_mask;
}

template <class Dst>
bool transpose_planar_f16_to_row_impl(const float16_t *src, size_t stride, size_t channels, size_t valid_t,
                                      Dst *dst) noexcept {
    const size_t c8 = channels & ~size_t(7), t8 = valid_t & ~size_t(7);
    const uint16x8_t exp_mask = vdupq_n_u16(f16_exponent_mask);
    uint16x8_t bad = vdupq_n_u16(0);
    const auto finish_row = [&](float32x4_t a, float32x4_t b, bool high_half, Dst *out) noexcept {
        const float16x8_t hv = vreinterpretq_f16_f32(
            high_half ? vcombine_f32(vget_high_f32(a), vget_high_f32(b))
                      : vcombine_f32(vget_low_f32(a), vget_low_f32(b)));
        bad = vorrq_u16(bad, vceqq_u16(vandq_u16(vreinterpretq_u16_f16(hv), exp_mask), exp_mask));
        if constexpr (std::is_same_v<Dst, float>) {
            vst1q_f32(out, vcvt_f32_f16(vget_low_f16(hv)));
            vst1q_f32(out + 4, vcvt_high_f32_f16(hv));
        } else {
            vst1q_f16(out, hv);
        }
    };
    bool scalar_bad = false;
    size_t t = 0;
    for (; t < t8; t += 8) {
        Dst *d0 = dst + t * channels, *d1 = d0 + channels, *d2 = d1 + channels, *d3 = d2 + channels;
        Dst *d4 = d3 + channels, *d5 = d4 + channels, *d6 = d5 + channels, *d7 = d6 + channels;
        size_t c = 0;
        for (; c < c8; c += 8) {
            const float16_t *col = src + c * stride + t;
            const float16x8_t h0 = vld1q_f16(col);
            const float16x8_t h1 = vld1q_f16(col + stride);
            const float16x8_t h2 = vld1q_f16(col + 2 * stride);
            const float16x8_t h3 = vld1q_f16(col + 3 * stride);
            const float16x8_t h4 = vld1q_f16(col + 4 * stride);
            const float16x8_t h5 = vld1q_f16(col + 5 * stride);
            const float16x8_t h6 = vld1q_f16(col + 6 * stride);
            const float16x8_t h7 = vld1q_f16(col + 7 * stride);

            const float16x8x2_t p01 = vtrnq_f16(h0, h1);
            const float16x8x2_t p23 = vtrnq_f16(h2, h3);
            const float16x8x2_t p45 = vtrnq_f16(h4, h5);
            const float16x8x2_t p67 = vtrnq_f16(h6, h7);

            const float32x4x2_t q02_a = vtrnq_f32(vreinterpretq_f32_f16(p01.val[0]), vreinterpretq_f32_f16(p23.val[0]));
            const float32x4x2_t q02_b = vtrnq_f32(vreinterpretq_f32_f16(p01.val[1]), vreinterpretq_f32_f16(p23.val[1]));
            const float32x4x2_t q46_a = vtrnq_f32(vreinterpretq_f32_f16(p45.val[0]), vreinterpretq_f32_f16(p67.val[0]));
            const float32x4x2_t q46_b = vtrnq_f32(vreinterpretq_f32_f16(p45.val[1]), vreinterpretq_f32_f16(p67.val[1]));

            finish_row(q02_a.val[0], q46_a.val[0], false, d0 + c);
            finish_row(q02_b.val[0], q46_b.val[0], false, d1 + c);
            finish_row(q02_a.val[1], q46_a.val[1], false, d2 + c);
            finish_row(q02_b.val[1], q46_b.val[1], false, d3 + c);
            finish_row(q02_a.val[0], q46_a.val[0], true, d4 + c);
            finish_row(q02_b.val[0], q46_b.val[0], true, d5 + c);
            finish_row(q02_a.val[1], q46_a.val[1], true, d6 + c);
            finish_row(q02_b.val[1], q46_b.val[1], true, d7 + c);
        }
        for (; c < channels; ++c) {
            const float16_t *col = src + c * stride + t;
            for (size_t k = 0; k < 8; ++k) {
                const float16_t v = col[k];
                scalar_bad |= non_finite_f16(v);
                dst[(t + k) * channels + c] = static_cast<Dst>(v);
            }
        }
    }
    for (; t < valid_t; ++t) {
        Dst *row = dst + t * channels;
        for (size_t c = 0; c < channels; ++c) {
            const float16_t v = src[c * stride + t];
            scalar_bad |= non_finite_f16(v);
            row[c] = static_cast<Dst>(v);
        }
    }
    return !scalar_bad && vmaxvq_u16(bad) == 0;
}

} // namespace

bool transpose_planar_f16_to_row_checked(const float16_t *src, size_t stride, size_t channels, size_t valid_t,
                                         float *dst) {
    return transpose_planar_f16_to_row_impl(src, stride, channels, valid_t, dst);
}

bool transpose_planar_f16_to_row_f16_checked(const float16_t *src, size_t stride, size_t channels, size_t valid_t,
                                             float16_t *dst) noexcept {
    return transpose_planar_f16_to_row_impl(src, stride, channels, valid_t, dst);
}

} // namespace dictate::ane_io
