#pragma once
#include <stddef.h>

// Compile-time Function Effect Analysis attributes (Clang 20+ / Apple Clang 21+).
// Functions marked DICTATE_NONBLOCKING are statically verified under -Werror -Wfunction-effects
// to never allocate heap memory, acquire locks, throw exceptions, or call blocking/unverified routines.
#if defined(__cplusplus)
  #if defined(__has_cpp_attribute)
    #if __has_cpp_attribute(clang::nonblocking)
      #define DICTATE_NONBLOCKING [[clang::nonblocking]]
    #endif
    #if __has_cpp_attribute(clang::nonallocating)
      #define DICTATE_NONALLOCATING [[clang::nonallocating]]
    #endif
  #endif
#else
  #if defined(__has_attribute)
    #if __has_attribute(nonblocking)
      #define DICTATE_NONBLOCKING __attribute__((nonblocking))
    #endif
    #if __has_attribute(nonallocating)
      #define DICTATE_NONALLOCATING __attribute__((nonallocating))
    #endif
  #endif
#endif

#ifndef DICTATE_NONBLOCKING
  #define DICTATE_NONBLOCKING
#endif

#ifndef DICTATE_NONALLOCATING
  #define DICTATE_NONALLOCATING
#endif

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
