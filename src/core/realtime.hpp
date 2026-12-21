#pragma once
#include "core/realtime_macros.h"

#include <stddef.h>

#if defined(__cplusplus)
namespace dictate::detail {
// IEEE-754 finite check without calling external libm symbols unannotated for function-effects:
// NaN fails (x - x == 0.f) and +-Inf produces NaN on (x - x).
constexpr bool is_finite_f32(float x) noexcept DICTATE_NONBLOCKING {
    return (x == x) && ((x - x) == 0.f);
}

constexpr float sanitize_unit_f32(float s) noexcept DICTATE_NONBLOCKING {
    if (!is_finite_f32(s))
        return 0.f;
    return s < -1.f ? -1.f : (s > 1.f ? 1.f : s);
}

static_assert(sanitize_unit_f32(-2.5f) == -1.f && sanitize_unit_f32(0.25f) == 0.25f &&
              sanitize_unit_f32(3.0f) == 1.f);

inline float rms_unit_f32(const float *samples, size_t n) noexcept DICTATE_NONBLOCKING {
    if (!samples || n == 0)
        return 0.f;
    double sum_sq = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const float s = sanitize_unit_f32(samples[i]);
        sum_sq += double(s) * double(s);
    }
    return float(__builtin_sqrt(sum_sq / double(n)));
}
} // namespace dictate::detail
#endif
