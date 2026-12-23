#pragma once

#include <arm_neon.h>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace dictate::cohere {

inline constexpr int mels = 128, n_fft = 512, win_length = 400, hop = 160, bins = n_fft / 2 + 1;
inline constexpr float preemphasis = 0.97f, log_guard = 0x1p-24f, norm_eps = 1e-5f;
inline constexpr int sub_channels = 256, sub_freq = mels / 8;
inline constexpr int bucket_small = 32, bucket_large = 112;
// Prompt (6) + 42 draft tokens = 48 <= gemm_batch_blk(3072) and <= gemm_batch_blk(1024): every decoder Matrix8
// streams in a single contiguous L1D-hot gemm8 pass during self-speculative live prefix verification.
inline constexpr int max_spec_draft_tokens = 42;
inline constexpr size_t max_suffix_draft_pool = 512;
inline constexpr size_t frame_samples = size_t(hop) * 8; // 80 ms = 1,280 samples per 8x subsampled encoder frame
inline constexpr size_t ane_max_chunk_samples = size_t(bucket_large) * frame_samples; // 143,360 samples = 8.96 s

struct LogitSummary {
    double z_sum = 0.0;
    int best_id = 0;
    float best_logit = -std::numeric_limits<float>::infinity();
    float second_logit = -std::numeric_limits<float>::infinity();
    bool valid = false;
};

// Fast vectorized NEON SiLU activation: x / (1 + exp(-x)) with < 2e-6 max error across finite inputs, NaN-preserving.
void silu_fast_inplace(float *buf, size_t len);

// Single-pass NEON logit summary and chunked monoid reduction (exposed for parity tests & microbenchmarks).
LogitSummary summarize_logits(const float *logits, int n_vocab);
LogitSummary summarize_logits_chunked(const float *logits, int n_vocab, int chunk_size);

} // namespace dictate::cohere

namespace dictate::cohere_detail {
using dictate::cohere::LogitSummary;

// Pure NEON activations, RMSNorm, RoPE, attention, and tile logit summary microkernels.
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
// Hybrid NEON 16-wide top-1/top-2 + tail-pruned partition sum (diff > -22.f) over a contiguous logit chunk.
// Associative/commutative merge enables zero-barrier reduction inside lm_head worker lanes while logits stay L1/L2-hot.
LogitSummary summarize_logits_chunk_neon(const float *logits, int len, int base_offset) noexcept;
LogitSummary merge_logit_summary(LogitSummary a, LogitSummary b) noexcept;
LogitSummary summarize_logits_neon(const float *logits, int n_vocab);

} // namespace dictate::cohere_detail
