#pragma once
#include <arm_neon.h>
#include <cstddef>
#include <cstdint>

namespace dictate::ane_io {

inline constexpr float fp16_min_normal = 0x1p-14f;
inline constexpr uint32_t f32_exponent_mask = 0x7F800000u;
inline constexpr uint32_t f32_abs_mask = 0x7FFFFFFFu;
inline constexpr uint32_t f32_f16_overflow_bits = 0x477FF000u; // |x| == 65520.0f (rounds to FP16 Inf)
inline constexpr uint16_t f16_exponent_mask = 0x7C00u;

constexpr bool f32_bits_fit_f16(uint32_t bits) noexcept { return (bits & f32_abs_mask) < f32_f16_overflow_bits; }
static_assert(f32_bits_fit_f16(0x477FE000u) && !f32_bits_fit_f16(f32_f16_overflow_bits) &&
              !f32_bits_fit_f16(f32_exponent_mask));

// True when no value is NaN or +-Inf (IEEE-754 binary32 exponent field all ones).
bool all_finite(const float *x, size_t n);

// True when no IEEE binary16 value is NaN or +-Inf (exponent field 0x7c00).
bool all_finite_f16(const float16_t *x, size_t n);

// Converts float32 values to IEEE FP16 via NEON into caller-provided `dst`. Returns false when a result is Inf or NaN
// (|x| >= 65520 or a non-finite source), which weight loaders and ANE IOSurface writers must refuse.
bool to_f16(const float *src, float16_t *dst, size_t n);

inline bool to_f16_bits(const float *src, uint16_t *dst, size_t n) {
    return to_f16(src, reinterpret_cast<float16_t *>(dst), n);
}

// Widens IEEE FP16 values to float32 via NEON into caller-provided `dst`.
void f16_to_f32(const float16_t *src, float *dst, size_t n);

inline void f16_bits_to_f32(const uint16_t *src, float *dst, size_t n) {
    f16_to_f32(reinterpret_cast<const float16_t *>(src), dst, n);
}

// Planar FP16 `src` [channels][src_stride] (row c starts at src + c * src_stride, src_stride >= valid_t) widened and
// transposed to row-major `dst` [valid_t][channels] in 8x8 NEON register blocks. Returns false when any of the
// channels * valid_t values read is NaN or +-Inf; columns at or past valid_t are neither read nor checked.
bool transpose_planar_f16_to_row_checked(const float16_t *src, size_t src_stride, size_t channels, size_t valid_t,
                                         float *dst);

// Planar FP16 `src` [channels][src_stride] transposed directly into row-major FP16 `dst` [valid_t][channels] in 8x8
// NEON register blocks without intermediate FP32 widening. Returns false iff any read element is NaN or +-Inf.
bool transpose_planar_f16_to_row_f16_checked(const float16_t *src, size_t src_stride, size_t channels, size_t valid_t,
                                             float16_t *dst) noexcept;

inline bool transpose_planar_f16_bits_to_row_checked(const uint16_t *src, size_t src_stride, size_t channels,
                                                     size_t valid_t, float *dst) {
    return transpose_planar_f16_to_row_checked(reinterpret_cast<const float16_t *>(src), src_stride, channels, valid_t,
                                               dst);
}

} // namespace dictate::ane_io
