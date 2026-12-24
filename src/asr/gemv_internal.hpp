#pragma once
#include "asr/int8_gemv.hpp"

#include <algorithm>
#include <arm_neon.h>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>

namespace dictate::simd::detail {

inline void validate_k_q4(size_t k, const char *ctx) {
    if (k == 0 || (k % q4_block_size) != 0 || k > max_k) {
        throw std::invalid_argument(std::string(ctx) + ": K must be a positive multiple of 64 <= " +
                                    std::to_string(max_k));
    }
}

using DispatchFn = void (*)(void *dispatch_ctx, size_t eff, void (*fn)(void *, size_t), void *job);

inline constexpr size_t kParallelMinWeights = size_t(2) << 20;
inline constexpr size_t kTeamMinWeights = 16384;
inline constexpr size_t kMaxLanes = LaneTeam::max_team_lanes;

constexpr size_t gemm_batch_blk_for(size_t cols, size_t w_32_bytes) noexcept {
    constexpr size_t l1d_budget = 100u << 10;
    const size_t x_budget = l1d_budget > w_32_bytes ? (l1d_budget - w_32_bytes) : size_t(60u << 10);
    const size_t raw = cols > 0 ? (x_budget / cols) : size_t(48);
    const size_t aligned = (raw / 12u) * 12u;
    return std::clamp<size_t>(aligned, 48u, 120u);
}

constexpr size_t gemm_batch_blk(size_t cols) noexcept { return gemm_batch_blk_for(cols, 32u * cols); }
constexpr size_t gemm4_batch_blk(size_t cols) noexcept { return gemm_batch_blk_for(cols, 16u * cols); }

static_assert(gemm_batch_blk(3072) == 48 && gemm_batch_blk(1024) >= 48 && gemm4_batch_blk(1280) == 60);

constexpr bool all_zero_scales(const float *scales, size_t n_blocks) noexcept {
    for (size_t b = 0; b < n_blocks; ++b) {
        if (!(scales[b] == 0.f))
            return false;
    }
    return true;
}


constexpr size_t stream_chunk_rows(size_t rows, size_t lanes) noexcept {
    const size_t eff = std::max<size_t>(lanes, 1u);
    if (eff == 1u || rows <= 32u)
        return std::max<size_t>(rows, 2u);
    const size_t min_k = (rows + eff * 512u - 1u) / (eff * 512u);
    const size_t k = std::max<size_t>(3u, min_k);
    const size_t target = (rows + eff * k - 1u) / (eff * k);
    const size_t min_chunk = rows >= eff * 96u ? size_t(32u) : size_t(16u);
    const size_t aligned = (target + 1u) & ~size_t(1u);
    return std::clamp<size_t>(aligned, min_chunk, size_t(512u));
}

constexpr size_t gemm_chunk_rows(size_t rows, size_t batch, size_t lanes) noexcept {
    if (batch <= 12u)
        return stream_chunk_rows(rows, lanes);
    if (rows >= 8192u) {
        const size_t eff = std::max<size_t>(lanes, 1u);
        if (eff == 1u)
            return rows;
        const size_t target = (rows / (eff * 16u)) & ~size_t(31u);
        return std::clamp<size_t>(target, size_t(64u), size_t(128u));
    }
    return size_t(32u);
}

constexpr size_t static_chunk_rows(size_t rows, size_t lanes, size_t align) noexcept {
    const size_t eff = std::max<size_t>(lanes, 1u);
    const size_t per = (rows + eff - 1u) / eff;
    return ((per + align - 1u) / align) * align;
}

constexpr size_t packed_i8mm_x_bytes(size_t cols, size_t batch) noexcept {
    const size_t full = batch & ~size_t(7u);
    const size_t rem = batch & size_t(7u);
    const size_t tail_cols = (rem >= 6u) ? ((rem + 1u) & ~size_t(1u)) : 0u;
    return (full + tail_cols) * cols;
}

constexpr bool resolve_use_i8mm_q4(GemmIsa isa, bool hw_has_i8mm, size_t rows, size_t cols, size_t batch) noexcept {
    if (!hw_has_i8mm || batch < 6u || rows < 4u || cols == 0 || cols > max_k)
        return false;
    switch (isa) {
    case GemmIsa::sdot:
        return false;
    case GemmIsa::i8mm:
    case GemmIsa::auto_dispatch:
        return true;
    }
}

__attribute__((target("i8mm"))) inline int8x16_t i8mm_pair_lo(int8x16_t a, int8x16_t b) noexcept {
    return vcombine_s8(vget_low_s8(a), vget_low_s8(b));
}

__attribute__((target("i8mm"))) inline int8x16_t i8mm_pair_hi(int8x16_t a, int8x16_t b) noexcept {
    return vcombine_s8(vget_high_s8(a), vget_high_s8(b));
}

struct Aligned128Deleter {
    void operator()(int8_t *p) const noexcept {
        if (p)
            ::operator delete[](p, std::align_val_t{128});
    }
};
using Aligned128Buf = std::unique_ptr<int8_t[], Aligned128Deleter>;

inline int8_t *align128_xp_scratch(int8_t *xp_scratch, size_t xp_scratch_bytes, size_t xp_bytes) noexcept {
    if (!xp_scratch || xp_scratch_bytes < xp_bytes)
        return nullptr;
    const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(xp_scratch);
    const uintptr_t aligned_addr = (raw_addr + 127u) & ~uintptr_t(127u);
    const size_t pad_bytes = size_t(aligned_addr - raw_addr);
    return (xp_scratch_bytes - pad_bytes >= xp_bytes) ? reinterpret_cast<int8_t *>(aligned_addr) : nullptr;
}

Aligned128Buf alloc_aligned128(size_t bytes);
bool probe_i8mm() noexcept;
void pack_x_panels_i8mm(const int8_t *__restrict__ x, size_t cols, size_t batch, int8_t *__restrict__ out) noexcept;
bool is_homogeneous_pcore_team(size_t n_lanes) noexcept;

void gemv8_dispatch(Matrix8View m, const int8_t *x, float x_scale, float *y, size_t max_lanes_cap,
                    size_t min_parallel_weights, bool static_split, const char *ctx, DispatchFn dispatch,
                    void *dispatch_ctx);
void gemm8_dispatch(Matrix8View m, const int8_t *x, const float *x_scale, size_t batch, float *y,
                    size_t max_lanes_cap, size_t min_parallel_weights, const char *ctx, DispatchFn dispatch,
                    void *dispatch_ctx);
void gemv8_b64_dispatch(Matrix8View m, const int8_t *x, const float *x_scales, float *y, size_t max_lanes_cap,
                        size_t min_parallel_weights, bool static_split, RowChunkHook hook, void *hook_ctx,
                        const char *ctx, DispatchFn dispatch, void *dispatch_ctx);
void gemm8_b64_dispatch(Matrix8View m, const int8_t *x, const float *x_scales, size_t batch, float *y,
                        size_t max_lanes_cap, size_t min_parallel_weights, RowChunkHook hook, void *hook_ctx,
                        const char *ctx, DispatchFn dispatch, void *dispatch_ctx);
void gemv4_b64_dispatch(Matrix4View m, const int8_t *x, const float *x_scales, const int32_t *x_bias8, float *y,
                        size_t max_lanes_cap, size_t min_parallel_weights, bool static_split, RowChunkHook hook,
                        void *hook_ctx, size_t hook_tile, const char *ctx, DispatchFn dispatch, void *dispatch_ctx);
void gemm4_b64_dispatch(Matrix4View m, const int8_t *x, const float *x_scales, const int32_t *x_bias8, size_t batch,
                        float *y, size_t max_lanes_cap, size_t min_parallel_weights, bool hw_has_i8mm, GemmIsa isa,
                        int8_t *xp_scratch, size_t xp_scratch_bytes, RowChunkHook hook, void *hook_ctx,
                        size_t hook_tile, const char *ctx, DispatchFn dispatch, void *dispatch_ctx,
                        const int8_t *prepacked_xp = nullptr);
void gemv1_b64_dispatch(Matrix1View m, const int8_t *x, const float *x_scales, const int32_t *x_bias8, float *y,
                        size_t max_lanes_cap, size_t min_parallel_weights, bool static_split, RowChunkHook hook,
                        void *hook_ctx, size_t hook_tile, const char *ctx, DispatchFn dispatch, void *dispatch_ctx);
void gemm1_b64_dispatch(Matrix1View m, const int8_t *x, const float *x_scales, const int32_t *x_bias8, size_t batch,
                        float *y, size_t max_lanes_cap, size_t min_parallel_weights, int8_t *xp_scratch,
                        size_t xp_scratch_bytes, RowChunkHook hook, void *hook_ctx, size_t hook_tile, const char *ctx,
                        DispatchFn dispatch, void *dispatch_ctx);

} // namespace dictate::simd::detail
