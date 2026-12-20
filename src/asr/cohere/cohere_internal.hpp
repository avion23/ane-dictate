#pragma once
#include "asr/cohere/cohere_cpu.hpp"
#include "ane/safetensors.hpp"
#include "asr/dsp_frontend.hpp"
#include "core/utf8.hpp"

#include <algorithm>
#include <arm_neon.h>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>

namespace dictate::cohere_detail {
using namespace dictate::cohere;

inline constexpr int feat_dim = sub_channels * sub_freq; // 4096
inline constexpr int conv0_block = 16;
inline constexpr int sub_tile_h3 = 16;
constexpr size_t align_up_32(size_t n) noexcept { return (n + 31u) & ~size_t(31u); }

// cohere_kernels.cpp (pure NEON activations, RMSNorm, RoPE, attention, logit summary)
void silu_add_bias_inplace(float *buf, size_t len, float bias);
void rmsnorm_inplace(float *x, const float *w, size_t dim, float eps) noexcept;
bool rmsnorm_to_f16(const float *x, const float *w, size_t dim, float eps, float16_t *out) noexcept;
void rmsnorm_and_quantize_b64(const float *x, const float *w, size_t dim, float eps, float *norm_out, int8_t *q_out,
                              float *scales_out, int32_t *bias8_out);
void add_rmsnorm_and_quantize_b64(float *x, const float *delta, const float *w, size_t dim, float eps, float *norm_out,
                                  int8_t *q_out, float *scales_out, int32_t *bias8_out);
void swiglu_and_quantize_b64(const float *gu, size_t d_ffn, int8_t *q_out, float *scales_out, int32_t *bias8_out);
void add_inplace_neon(float *dst, const float *src, size_t n) noexcept;
void rmsnorm_and_rope_vec(const float *src, float *dst, const float *w, const float *cos_tab, const float *sin_tab,
                          int head_dim, float eps) noexcept;
[[nodiscard]] bool rmsnorm_and_rope_to_f16(const float *src, float16_t *dst, const float *w, const float *cos_tab,
                                           const float *sin_tab, int head_dim, float eps) noexcept;
[[nodiscard]] bool softmax_inplace(float *scores, int len) noexcept;
float dot_neon_f32(const float *a, const float *b, int dim) noexcept;
float dot_neon_f16(const float *a, const float16_t *b, int dim) noexcept;
void attn_scores_f32(const float *q, const float *k_rows, int n_rows, int hd, float scale, float *scores) noexcept;
void attn_scores_f16(const float *q, const float16_t *k_rows, int n_rows, int hd, float scale, float *scores) noexcept;
void attn_scores_gqa2_f32(const float *q0, const float *q1, const float *k_rows, int n_rows, int hd, float scale,
                          float *scores0, float *scores1) noexcept;
void attn_scores_gqa2_f16(const float *q0, const float *q1, const float16_t *k_rows, int n_rows, int hd, float scale,
                          float *scores0, float *scores1) noexcept;
void weighted_sum_rows_f32(const float *probs, const float *rows, int n_rows, int head_dim, float *out) noexcept;
void weighted_sum_rows_f16(const float *probs, const float16_t *rows, int n_rows, int head_dim, float *out) noexcept;
void weighted_sum_gqa2_f32(const float *probs0, const float *probs1, const float *rows, int n_rows, int head_dim,
                           float *out0, float *out1) noexcept;
void weighted_sum_gqa2_f16(const float *probs0, const float *probs1, const float16_t *rows, int n_rows, int head_dim,
                           float *out0, float *out1) noexcept;
LogitSummary summarize_logits_chunk_neon(const float *logits, int len, int base_offset) noexcept;
LogitSummary merge_logit_summary(LogitSummary a, LogitSummary b) noexcept;
LogitSummary summarize_logits_neon(const float *logits, int n_vocab);

// cohere_vocab.cpp (cold vocab decode, validation & punctuation helpers)
inline constexpr std::string_view kSentencePieceSpace = "\xE2\x96\x81";
void decode_vocab_piece_into(std::string_view piece, std::string &out);
void validate_cohere_vocab(const CohereVocab &v);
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

} // namespace dictate::cohere_detail
