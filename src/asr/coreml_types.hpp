#pragma once
#include <TargetConditionals.h>
#include <cstddef>
#include <cstdint>

namespace dictate {

struct CoreMLPlanStats {
    size_t total_ops = 0;
    size_t ane_ops = 0;
    size_t cpu_ops = 0;
    size_t gpu_ops = 0;
    size_t ane_cores = 0;
};

// Which window lengths get an encoder of their own: both buckets (windows up to 2.56 s, and up to 8.96 s), or
// the large one alone, which then takes short windows as well, padded.
enum class CoreMLBuckets : uint8_t { both, large_only };

enum class LoadPhase : uint8_t {
    idle = 0,
    checking_cache = 1,
    compiling_stage = 2,
    loading_cpu_head = 3,
    ready = 4,
};

using CoreMLLoadProgressFn = void (*)(uint32_t completed_stages, uint32_t total_stages, uint32_t warm_stages,
                                      LoadPhase phase, void *ctx) noexcept;

#if TARGET_OS_IPHONE
inline constexpr CoreMLBuckets default_coreml_buckets = CoreMLBuckets::large_only;
#else
inline constexpr CoreMLBuckets default_coreml_buckets = CoreMLBuckets::both;
#endif

} // namespace dictate
