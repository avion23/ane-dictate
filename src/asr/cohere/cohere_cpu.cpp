#include "asr/cohere/cohere_internal.hpp"
#include "asr/cohere/coverage.hpp"

#include "core/audio_io.hpp"
#include "core/stream.hpp"
#include "core/transcript.hpp"

#include <algorithm>
#include <arm_neon.h>
#include <array>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <utility>
#if defined(__APPLE__)
#include <TargetConditionals.h>
#if TARGET_OS_IPHONE && !TARGET_OS_SIMULATOR
#include <os/proc.h>
#endif
#endif

namespace dictate::cohere {
using namespace dictate::cohere_detail;
namespace {

template <typename T>
inline float dot_neon(const float *a, const T *b, int dim) noexcept {
    if constexpr (std::is_same_v<T, float>)
        return dot_neon_f32(a, b, dim);
    else
        return dot_neon_f16(a, b, dim);
}

template <typename T>
inline void attn_scores_neon(const float *q, const T *k_rows, int n_rows, int hd, float scale, float *scores) noexcept {
    if constexpr (std::is_same_v<T, float>)
        attn_scores_f32(q, k_rows, n_rows, hd, scale, scores);
    else
        attn_scores_f16(q, k_rows, n_rows, hd, scale, scores);
}
template <typename T>
inline void attn_scores_gqa2_neon(const float *q0, const float *q1, const T *k_rows, int n_rows, int hd, float scale,
                                  float *scores0, float *scores1) noexcept {
    if constexpr (std::is_same_v<T, float>)
        attn_scores_gqa2_f32(q0, q1, k_rows, n_rows, hd, scale, scores0, scores1);
    else
        attn_scores_gqa2_f16(q0, q1, k_rows, n_rows, hd, scale, scores0, scores1);
}
template <typename T>
inline void weighted_sum_rows_neon(const float *probs, const T *rows, int n_rows, int head_dim, float *out) noexcept {
    if constexpr (std::is_same_v<T, float>)
        weighted_sum_rows_f32(probs, rows, n_rows, head_dim, out);
    else
        weighted_sum_rows_f16(probs, rows, n_rows, head_dim, out);
}
template <typename T>
inline void weighted_sum_gqa2_neon(const float *probs0, const float *probs1, const T *rows, int n_rows, int head_dim,
                                   float *out0, float *out1) noexcept {
    if constexpr (std::is_same_v<T, float>)
        weighted_sum_gqa2_f32(probs0, probs1, rows, n_rows, head_dim, out0, out1);
    else
        weighted_sum_gqa2_f16(probs0, probs1, rows, n_rows, head_dim, out0, out1);
}

// --- Unified Span-Based Cohere GQA Decoder Session ---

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
    LanguageMask active_languages = LanguageMask::all_supported();
    int hw_state = 0;
    // Direct greedy logit-margin tracking (best_logit - second_logit) over lexical tokens for beam gating.
    float min_word_logit_margin = std::numeric_limits<float>::infinity();
    int first_uncertain_step = -1;
    float beam_margin_tau = 0.f;

    DecodeSession(const CohereDecoder &d, simd::LaneTeam &t, CohereDecoder::Scratch &s, int vt, int act_f, int plen,
                  int mgen, bool clean, const CohereHotwordTrie *hw = nullptr,
                  const std::array<int, 6> *pids = nullptr,
                  LanguageMask active_langs = LanguageMask::all_supported()) noexcept
        : dec(d), team(t), sc(s), valid_t(vt), active_frames(act_f), prompt_len(plen), max_gen(mgen),
          clean_mode(clean), hotwords(hw), prompt_ids(pids), active_languages(active_langs) {}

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
        dsp::reserve_buf(sc.l0_prompt_cq, size_t(prompt_len) * size_t(cq_dim));
        dsp::reserve_buf(sc.l0_prompt_k, size_t(kv_heads) * size_t(prompt_len) * size_t(hd));
        dsp::reserve_buf(sc.l0_prompt_v, size_t(kv_heads) * size_t(prompt_len) * size_t(hd));
        dsp::reset_buf(sc.logit_tiles, n_logit_tiles * size_t(verif_cap));
        const size_t cross_score_slots =
            (valid_t > 128 && team.lanes() > 1) ? std::max<size_t>(team.lanes(), size_t(1)) * size_t(q_heads)
                                                : size_t(q_heads);
        const size_t sa_score_slots = (gqa_group >= 2 && q_heads == kv_heads * gqa_group) ? 2u : 1u;
        dsp::reset_buf(sc.logits, std::max(size_t(verif_cap) * size_t(n_vocab), kv_tmp_floats));
        dsp::reset_buf(sc.scores, sa_score_slots * align_up_32(size_t(max_pos)));
        dsp::reset_buf(sc.cross_scores, cross_score_slots * cross_score_stride);
        dsp::reset_buf(sc.cos_tab, size_t(hd));
        size_t max_w1_xp = 0;
        const auto acc_w1_xp = [&](const CohereLinear &lin, size_t max_b) {
            if (lin.kind == CohereLinear::Kind::w1 && lin.m1.cols >= simd::w1_block_size)
                max_w1_xp = std::max(max_w1_xp, simd::w1_packed_x_bytes(lin.m1.cols, max_b));
        };
        for (const auto &ly : dec.layers) {
            acc_w1_xp(ly.self_qkv, size_t(pf_cap));
            acc_w1_xp(ly.self_o, size_t(pf_cap));
            acc_w1_xp(ly.cross_q, size_t(pf_cap));
            acc_w1_xp(ly.cross_kv, size_t(valid_t));
            acc_w1_xp(ly.cross_o, size_t(pf_cap));
            acc_w1_xp(ly.ffn_gu, size_t(pf_cap));
            acc_w1_xp(ly.ffn_down, size_t(pf_cap));
        }
        dsp::reset_buf(sc.q_buf, q_buf_bytes);
        dsp::reset_buf(sc.xp_buf,
                       std::max(q_buf_bytes + size_t(std::max({d_dec, cq_dim, d_ffn, d_enc})), max_w1_xp) + 128u);
        dsp::reset_buf(sc.pf_s, size_t(pf_cap) * max_pf_blocks);
        dsp::reset_buf(sc.pf_b8, std::max(size_t(pf_cap) * max_pf_blocks, size_t(valid_t) * enc_blocks));
        dsp::reset_buf(sc.pf_x, size_t(pf_cap) * size_t(d_dec));
        dsp::reset_buf(sc.attn_cat, size_t(pf_cap) * size_t(std::max(d_dec, cq_dim)));
        dsp::reset_buf(sc.pf_gu, size_t(pf_cap) * work_stride);
        dsp::reset_buf(sc.token_attn, size_t(max_gen) * size_t(valid_t));
        sc.frame_attn.assign(size_t(valid_t), 0.f);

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
        sc.suffix_draft_offered = 0;
        sc.suffix_draft_accepted = 0;
        sc.decoder_steps = 0;
        sc.cross_kv_reuses = 0;
        sc.l0_prompt_reuses = 0;
        sc.beam_triggered = 0;
        sc.beam_changed = 0;
        min_word_logit_margin = std::numeric_limits<float>::infinity();
        first_uncertain_step = -1;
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
        case CohereLinear::Kind::w1:
            if (batch == 1)
                simd::team_gemv1_b64_hook(team, m.m1.view(), x, x_scales, x_bias8, y, hook, hook_ctx);
            else
                simd::team_gemm1_b64_scratch(team, m.m1.view(), x, x_scales, x_bias8, size_t(batch), y,
                                             sc.xp_buf.data(), sc.xp_buf.size(), hook, hook_ctx, q4_hook_tile);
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
        if (size_t(q_heads) > kMaxLatchedHeads)
            throw std::runtime_error("cohere: q_heads exceeds kMaxLatchedHeads");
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
        // Pre-pack immutable enc_q [valid_t, d_enc] FEAT_I8MM 2x8 panels once across all decoder layers.
        const int8_t *const enc_xp_packed =
            (any_q4_cross_kv && valid_t >= 6)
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

    void apply_q_rope(int l, float *q_ptr, const float *c_tab, const float *s_tab) const noexcept {
        const float *qn_w = dec.layers[size_t(l)].self_qn.data();
        for (int qh = 0; qh < q_heads; ++qh) {
            float *qh_vec = q_ptr + size_t(qh * hd);
            rmsnorm_and_rope_vec(qh_vec, qh_vec, qn_w, c_tab, s_tab, hd, eps);
        }
    }

    void apply_qk_rope_and_cache(int l, int pos, float *q_ptr, bool norm_q, const float *c_tab, const float *s_tab) {
        const auto &ly = dec.layers[size_t(l)];
        float *k_ptr = q_ptr + size_t(q_heads * hd);
        const float *v_ptr = k_ptr + size_t(kv_heads * hd);
        if (norm_q)
            apply_q_rope(l, q_ptr, c_tab, s_tab);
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
        if (gqa_group >= 2 && q_heads == kv_heads * gqa_group) {
            const size_t pair_stride = align_up_32(size_t(seq_len));
            float *s0 = scores_buf;
            float *s1 = scores_buf + pair_stride;
            for (int kh = 0; kh < kv_heads; ++kh) {
                const size_t kv_off = (size_t(l) * size_t(kv_heads) + size_t(kh)) * size_t(max_pos) * size_t(hd);
                const float16_t *k_cache = sc.self_k.data() + kv_off;
                const float16_t *v_cache = sc.self_v.data() + kv_off;
                const int qh_base = kh * gqa_group;
                int g = 0;
                for (; g + 2 <= gqa_group; g += 2) {
                    const int qh = qh_base + g;
                    const float *q0 = q_ptr + size_t(qh * hd);
                    const float *q1 = q0 + hd;
                    attn_scores_gqa2_neon(q0, q1, k_cache, seq_len, hd, inv_sqrt_hd, s0, s1);
                    if (!softmax_inplace(s0, seq_len) || !softmax_inplace(s1, seq_len))
                        throw std::runtime_error("cohere: non-finite self-attention scores");
                    float *o0 = attn_out + size_t(qh * hd);
                    float *o1 = o0 + hd;
                    weighted_sum_gqa2_neon(s0, s1, v_cache, seq_len, hd, o0, o1);
                }
                if (g < gqa_group) {
                    const int qh = qh_base + g;
                    attn_scores_neon(q_ptr + size_t(qh * hd), k_cache, seq_len, hd, inv_sqrt_hd, s0);
                    if (!softmax_inplace(s0, seq_len))
                        throw std::runtime_error("cohere: non-finite self-attention scores");
                    weighted_sum_rows_neon(s0, v_cache, seq_len, hd, attn_out + size_t(qh * hd));
                }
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
            if (cross_qn)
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
            const float32x4_t vinv = vdupq_n_f32(inv_qh);
            int t = 0;
            for (; t + 16 <= valid_t; t += 16) {
                float32x4_t a0 = vld1q_f32(align_dst + t), a1 = vld1q_f32(align_dst + t + 4);
                float32x4_t a2 = vld1q_f32(align_dst + t + 8), a3 = vld1q_f32(align_dst + t + 12);
                for (int qh = 0; qh < q_heads; ++qh) {
                    const float *hs = scores_buf + size_t(qh) * score_stride + t;
                    a0 = vfmaq_f32(a0, vld1q_f32(hs), vinv);
                    a1 = vfmaq_f32(a1, vld1q_f32(hs + 4), vinv);
                    a2 = vfmaq_f32(a2, vld1q_f32(hs + 8), vinv);
                    a3 = vfmaq_f32(a3, vld1q_f32(hs + 12), vinv);
                }
                vst1q_f32(align_dst + t, a0);
                vst1q_f32(align_dst + t + 4, a1);
                vst1q_f32(align_dst + t + 8, a2);
                vst1q_f32(align_dst + t + 12, a3);
            }
            for (; t + 4 <= valid_t; t += 4) {
                float32x4_t a0 = vld1q_f32(align_dst + t);
                for (int qh = 0; qh < q_heads; ++qh)
                    a0 = vfmaq_f32(a0, vld1q_f32(scores_buf + size_t(qh) * score_stride + t), vinv);
                vst1q_f32(align_dst + t, a0);
            }
            for (; t < valid_t; ++t) {
                float acc = align_dst[t];
                for (int qh = 0; qh < q_heads; ++qh)
                    acc = std::fma(scores_buf[size_t(qh) * score_stride + size_t(t)], inv_qh, acc);
                align_dst[t] = acc;
            }
        }
    }

    void run_cross_attn(int l, float *align_dst, float *cq_ptr, const float *cross_qn, float *attn_out,
                        bool parallel_heads) {
        run_cross_attn_with_buf(l, align_dst, cq_ptr, cross_qn, attn_out, sc.cross_scores.data(), cross_score_stride,
                                parallel_heads);
    }

    // Guard against degenerate periodic repetition loops (periods 1..8) within generated tokens.
    // Clean mode trims runaway loops at 4x (p<=4) / 3x (p>4) when mean L2 cross-attention centroid fails to
    // advance; genuine 2x word repeats (e.g. "had had", "that that") are preserved. Verbatim mode caps at 6x.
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
    bool is_lexical_token(int tid) const noexcept {
        if (tid < 0 || tid >= n_vocab || dec.vocab.is_special[size_t(tid)])
            return false;
        const std::string_view bytes = dec.vocab.decoded_bytes[size_t(tid)];
        for (size_t bi = 0; bi < bytes.size();) {
            if (is_word_space_byte(bytes[bi])) {
                ++bi;
                continue;
            }
            size_t bj = bi + 1;
            while (bj < bytes.size() && !is_word_space_byte(bytes[bj]))
                ++bj;
            if (!is_punct_only_slice(std::string_view(bytes.data() + bi, bj - bi)))
                return true;
            bi = bj;
        }
        return false;
    }

    void apply_special_overrides_row(float *logits_row, const float *norm_row) const noexcept {
        for (size_t i = 0; i < dec.special_embeds.ids.size(); ++i) {
            const int tid = int(dec.special_embeds.ids[i]);
            if (tid < n_vocab && std::isfinite(logits_row[size_t(tid)])) {
                logits_row[size_t(tid)] =
                    dot_neon(norm_row, dec.special_embeds.vecs.data() + i * size_t(d_dec), d_dec);
            }
        }
    }

    bool commit_step(float *logits_row, const float *norm_row, const LogitSummary *precomputed = nullptr) {
        LogitSummary ls{};
        if (precomputed) {
            ls = *precomputed;
            if (!ls.valid || !std::isfinite(ls.best_logit))
                throw std::runtime_error("cohere: non-finite decoder logits");
            if (ls.best_id < 0 || !(ls.z_sum >= 1.0))
                throw std::runtime_error("cohere: invalid logit summary");
        } else {
            apply_special_overrides_row(logits_row, norm_row);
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

        if (is_lexical_token(ls.best_id)) {
            const float logit_margin = ls.best_logit - ls.second_logit;
            if (logit_margin < min_word_logit_margin)
                min_word_logit_margin = logit_margin;
            if (first_uncertain_step < 0 && logit_margin < beam_margin_tau)
                first_uncertain_step = int(sc.gen_ids.size());
        }

        sc.gen_ids.push_back(ls.best_id);
        sc.gen_probs.push_back(std::clamp(p1, 0.f, 1.f));
        sc.gen_margins.push_back(std::clamp(p1 - p2, 0.f, 1.f));
        sc.history.push_back(ls.best_id);
        return trim_repetition_loop();
    }

    struct StepResult {
        bool done = false;
        size_t accepted = 0;
    };

    // Unified causal transformer forward + greedy verification for both multi-token prefill/draft spans and 1-token steps.
    StepResult step_span(int base_pos, int span_len, int out_offset, const int *draft_ids, int draft_len) {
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
            const size_t sa_score_slots = (gqa_group >= 2 && q_heads == kv_heads * gqa_group) ? 2u : 1u;
            const size_t prompt_x_elems = size_t(prompt_len) * size_t(d_dec);
            const size_t prompt_cq_elems = size_t(prompt_len) * size_t(cq_dim);
            const size_t prompt_kv_head_elems = size_t(prompt_len) * size_t(hd);
            const size_t prompt_kv_elems = size_t(kv_heads) * prompt_kv_head_elems;
            const bool can_cache_l0_prompt =
                (l == 0 && base_pos == 0 && post_off == 0 && prompt_ids != nullptr && prompt_len == 6 &&
                 span_len >= prompt_len);
            const bool hit_l0_prompt =
                can_cache_l0_prompt && sc.has_cached_l0_prompt && sc.cached_l0_prompt_owner == &dec &&
                sc.cached_l0_prompt_ids == *prompt_ids && sc.cached_l0_active_languages == active_languages &&
                sc.l0_prompt_x.size() >= prompt_x_elems &&
                sc.l0_prompt_cq.size() >= prompt_cq_elems && sc.l0_prompt_k.size() >= prompt_kv_elems &&
                sc.l0_prompt_v.size() >= prompt_kv_elems;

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
                    const bool par_sa =
                        (tail_cnt >= 4 && team.lanes() > 1 && sa_score_slots * align_up_32(size_t(max_pos)) <= 2048u);
                    const bool defer_q_rope = par_sa && has_rope_table;
                    for (int i = 0; i < tail_cnt; ++i) {
                        const float *c_tab = nullptr, *s_tab = nullptr;
                        rope_for(prompt_len + i, c_tab, s_tab);
                        apply_qk_rope_and_cache(0, prompt_len + i, work + size_t(i) * size_t(qkv_dim),
                                                /*norm_q=*/!defer_q_rope, c_tab, s_tab);
                    }
                    parallel_for_checked(team, tail_cnt, par_sa, "cohere: non-finite self-attention scores",
                                         [&](int row_i) {
                                             alignas(128) std::array<float, 2048> local_sa_scores;
                                             const int pos = prompt_len + row_i;
                                             float *q_row = work + size_t(row_i) * size_t(qkv_dim);
                                             if (defer_q_rope) {
                                                 const float *c_tab = dec.rope_cos.data() + size_t(pos) * size_t(half_hd);
                                                 const float *s_tab = dec.rope_sin.data() + size_t(pos) * size_t(half_hd);
                                                 apply_q_rope(0, q_row, c_tab, s_tab);
                                             }
                                             float *attn_out = sc.attn_cat.data() + size_t(row_i) * size_t(d_dec);
                                             run_self_attn(0, pos + 1, q_row, attn_out,
                                                           par_sa ? local_sa_scores.data() : sc.scores.data());
                                             (void)simd::quantize_vec_b64(
                                                 attn_out, sc.q_buf.data() + size_t(row_i) * size_t(d_dec),
                                                 sc.pf_s.data() + size_t(row_i) * dec_blocks,
                                                 sc.pf_b8.data() + size_t(row_i) * dec_blocks, size_t(d_dec));
                                         });
                    linear_b64(ly.self_o, sc.q_buf.data(), sc.pf_s.data(), sc.pf_b8.data(), tail_cnt, work);
                    add_quantize_norm_rows_b64(x_tail, work, ly.cross_norm.data(), tail_cnt);
                }
            } else {
                if (!self_norm_ready)
                    quantize_norm_rows_b64(sc.pf_x.data(), ly.self_norm.data(), span_len);
                self_norm_ready = false;
                linear_b64(ly.self_qkv, sc.q_buf.data(), sc.pf_s.data(), sc.pf_b8.data(), span_len, work);
                const bool par_sa =
                    (post_cnt >= 4 && team.lanes() > 1 && sa_score_slots * align_up_32(size_t(max_pos)) <= 2048u);
                const bool defer_q_rope = par_sa && has_rope_table;
                for (int i = 0; i < span_len; ++i) {
                    const float *c_tab = nullptr, *s_tab = nullptr;
                    rope_for(base_pos + i, c_tab, s_tab);
                    apply_qk_rope_and_cache(l, base_pos + i, work + size_t(i) * size_t(qkv_dim),
                                            /*norm_q=*/!defer_q_rope && (i >= post_off), c_tab, s_tab);
                }
                parallel_for_checked(team, post_cnt, par_sa, "cohere: non-finite self-attention scores", [&](int row_i) {
                    alignas(128) std::array<float, 2048> local_sa_scores;
                    const int pos = base_pos + post_off + row_i;
                    float *q_row = work + size_t(post_off + row_i) * size_t(qkv_dim);
                    if (defer_q_rope) {
                        const float *c_tab = dec.rope_cos.data() + size_t(pos) * size_t(half_hd);
                        const float *s_tab = dec.rope_sin.data() + size_t(pos) * size_t(half_hd);
                        apply_q_rope(l, q_row, c_tab, s_tab);
                    }
                    float *attn_out = sc.attn_cat.data() + size_t(row_i) * size_t(d_dec);
                    run_self_attn(l, pos + 1, q_row, attn_out,
                                  par_sa ? local_sa_scores.data() : sc.scores.data());
                    (void)simd::quantize_vec_b64(attn_out, sc.q_buf.data() + size_t(row_i) * size_t(d_dec),
                                                 sc.pf_s.data() + size_t(row_i) * dec_blocks,
                                                 sc.pf_b8.data() + size_t(row_i) * dec_blocks, size_t(d_dec));
                });
                linear_b64(ly.self_o, sc.q_buf.data(), sc.pf_s.data(), sc.pf_b8.data(), post_cnt, work);
                add_quantize_norm_rows_b64(x_post, work, ly.cross_norm.data(), post_cnt);
                cross_norm_ready = true;
                if (can_cache_l0_prompt) {
                    sc.has_cached_l0_prompt = false;
                    std::copy_n(sc.pf_x.data(), prompt_x_elems, sc.l0_prompt_x.data());
                    for (int kh = 0; kh < kv_heads; ++kh) {
                        const size_t cache_off = size_t(kh) * size_t(max_pos) * size_t(hd);
                        const size_t dst_off = size_t(kh) * prompt_kv_head_elems;
                        std::copy_n(sc.self_k.data() + cache_off, prompt_kv_head_elems, sc.l0_prompt_k.data() + dst_off);
                        std::copy_n(sc.self_v.data() + cache_off, prompt_kv_head_elems, sc.l0_prompt_v.data() + dst_off);
                    }
                }
            }

            // b) Cross-attention over active post_cnt tail (leaves sc.attn_cat populated with cross-attn output).
            if (hit_l0_prompt) {
                std::copy_n(sc.l0_prompt_cq.data(), prompt_cq_elems, work);
                const int tail_cnt = span_len - prompt_len;
                if (tail_cnt > 0) {
                    linear_b64(ly.cross_q, sc.q_buf.data(), sc.pf_s.data(), sc.pf_b8.data(), tail_cnt,
                               work + prompt_cq_elems);
                }
            } else {
                if (!cross_norm_ready)
                    quantize_norm_rows_b64(x_post, ly.cross_norm.data(), post_cnt);
                linear_b64(ly.cross_q, sc.q_buf.data(), sc.pf_s.data(), sc.pf_b8.data(), post_cnt, work);
            }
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
                    const float *cqn_w = (hit_l0_prompt && row_i < prompt_len) ? nullptr : ly.cross_qn.data();
                    run_cross_attn_with_buf(l, align_dst, work + size_t(row_i) * size_t(cq_dim), cqn_w, attn_out, s_buf,
                                            s_stride, par_ca_heads);
                    (void)simd::quantize_vec_b64(attn_out, sc.q_buf.data() + size_t(row_i) * size_t(cq_dim),
                                                 sc.pf_s.data() + size_t(row_i) * cq_blocks,
                                                 sc.pf_b8.data() + size_t(row_i) * cq_blocks, size_t(cq_dim));
                });
            if (can_cache_l0_prompt && !hit_l0_prompt) {
                std::copy_n(work, prompt_cq_elems, sc.l0_prompt_cq.data());
                sc.cached_l0_prompt_owner = &dec;
                sc.cached_l0_prompt_ids = *prompt_ids;
                sc.cached_l0_active_languages = active_languages;
                sc.has_cached_l0_prompt = true;
            }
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

        size_t accepted = 0;
        for (int v = 0; v < verif_len; ++v) {
            LogitSummary merged{};
            for (size_t t_i = 0; t_i < n_logit_tiles; ++t_i)
                merged = merge_logit_summary(merged, sc.logit_tiles[t_i * size_t(verif_len) + size_t(v)]);
            if (commit_step(sc.logits.data() + size_t(v) * size_t(n_vocab), work + size_t(v) * size_t(d_dec), &merged))
                return {true, accepted};
            if (v < draft_len) {
                if (sc.gen_ids.back() != draft_ids[v])
                    return {false, accepted};
                ++accepted;
            }
        }
        return {false, accepted};
    }

    static bool has_beam_repetition_loop(const int *ids, size_t g_sz, bool clean_mode) noexcept {
        for (size_t p = 1; p <= 8; ++p) {
            const size_t reps = clean_mode ? (p <= 4 ? 4u : 3u) : 6u;
            if (g_sz < reps * p)
                continue;
            const size_t cmp = (reps - 1) * p;
            bool match = true;
            for (size_t off = 0; off < cmp; ++off) {
                if (ids[g_sz - 1 - off] != ids[g_sz - 1 - p - off]) {
                    match = false;
                    break;
                }
            }
            if (match)
                return true;
        }
        return false;
    }

    // Batched uncertainty-gated length-normalized micro-beam search over already-computed cross_k/cross_v.
    // Reuses greedy self-KV prefix up to `branch_step`, then batches all active beams (<= 4) through a single
    // forward pass per token so Q4_b64 / lm_head weights are streamed once per step across beams.
    bool run_micro_beam_search(int beam_width, double length_alpha) {
        constexpr int kMaxBeamWidth = 4;
        const int B = std::clamp(beam_width, 2, kMaxBeamWidth);
        const int branch_step = (first_uncertain_step > 0) ? (first_uncertain_step - 1) : 0;
        const int max_beam_steps = std::min(max_gen, std::max(32, int(sc.gen_ids.size()) + 24));
        if (branch_step >= max_beam_steps)
            return false;

        const size_t kv_layer_elems = size_t(kv_heads) * size_t(max_pos) * size_t(hd);
        const size_t kv_beam_elems = size_t(n_layers) * kv_layer_elems;
        const size_t attn_beam_elems = size_t(max_gen) * size_t(valid_t);
        const size_t gen_beam_elems = size_t(max_gen);
        const size_t work_stride = size_t(std::max({2 * d_ffn, qkv_dim, cq_dim, d_dec}));
        const size_t sa_score_slots = (gqa_group >= 2 && q_heads == kv_heads * gqa_group) ? 2u : 1u;

        // Grow-only lazy beam buffers (0 allocations on subsequent triggered calls with non-increasing bounds).
        dsp::reset_buf(sc.beam_self_k, size_t(kMaxBeamWidth) * kv_beam_elems);
        dsp::reset_buf(sc.beam_self_v, size_t(kMaxBeamWidth) * kv_beam_elems);
        dsp::reset_buf(sc.beam_token_attn, size_t(kMaxBeamWidth) * attn_beam_elems);
        dsp::reset_buf(sc.beam_logits, size_t(kMaxBeamWidth) * size_t(n_vocab));
        if (sc.beam_gen_ids.size() < size_t(kMaxBeamWidth) * gen_beam_elems)
            sc.beam_gen_ids.resize(size_t(kMaxBeamWidth) * gen_beam_elems);
        if (sc.beam_gen_probs.size() < size_t(kMaxBeamWidth) * gen_beam_elems)
            sc.beam_gen_probs.resize(size_t(kMaxBeamWidth) * gen_beam_elems);
        if (sc.beam_gen_margins.size() < size_t(kMaxBeamWidth) * gen_beam_elems)
            sc.beam_gen_margins.resize(size_t(kMaxBeamWidth) * gen_beam_elems);
        if (sc.beam_greedy_ids.size() < gen_beam_elems)
            sc.beam_greedy_ids.resize(gen_beam_elems);
        if (sc.beam_fin_ids.size() < size_t(kMaxBeamWidth) * gen_beam_elems)
            sc.beam_fin_ids.resize(size_t(kMaxBeamWidth) * gen_beam_elems);
        if (sc.beam_fin_probs.size() < size_t(kMaxBeamWidth) * gen_beam_elems)
            sc.beam_fin_probs.resize(size_t(kMaxBeamWidth) * gen_beam_elems);
        if (sc.beam_fin_margins.size() < size_t(kMaxBeamWidth) * gen_beam_elems)
            sc.beam_fin_margins.resize(size_t(kMaxBeamWidth) * gen_beam_elems);
        if (sc.beam_fin_attn.size() < size_t(kMaxBeamWidth) * attn_beam_elems)
            sc.beam_fin_attn.resize(size_t(kMaxBeamWidth) * attn_beam_elems);
        dsp::reserve_buf(sc.pos5_embed, size_t(d_dec));
        // Ensure shared forward buffers accommodate batch = B (max 4).
        if (sc.pf_x.size() < size_t(B) * size_t(d_dec))
            dsp::reset_buf(sc.pf_x, size_t(B) * size_t(d_dec));
        if (sc.attn_cat.size() < size_t(B) * size_t(std::max(d_dec, cq_dim)))
            dsp::reset_buf(sc.attn_cat, size_t(B) * size_t(std::max(d_dec, cq_dim)));
        if (sc.pf_gu.size() < size_t(B) * work_stride)
            dsp::reset_buf(sc.pf_gu, size_t(B) * work_stride);
        if (sc.q_buf.size() < size_t(B) * size_t(std::max({d_dec, cq_dim, d_ffn})))
            dsp::reset_buf(sc.q_buf, size_t(B) * size_t(std::max({d_dec, cq_dim, d_ffn})));
        const size_t max_beam_k = size_t(std::max({d_dec, cq_dim, d_ffn, d_enc}));
        const size_t beam_xp_need =
            std::max(size_t(B) * max_beam_k, simd::w1_packed_x_bytes(max_beam_k, size_t(B))) + 128u;
        if (sc.xp_buf.size() < beam_xp_need)
            dsp::reset_buf(sc.xp_buf, beam_xp_need);
        if (sc.pf_s.size() < size_t(B) * max_pf_blocks)
            dsp::reset_buf(sc.pf_s, size_t(B) * max_pf_blocks);
        if (sc.pf_b8.size() < size_t(B) * max_pf_blocks)
            dsp::reset_buf(sc.pf_b8, size_t(B) * max_pf_blocks);

        // Save greedy token IDs for beam_changed detection and seed prefix KV/history into beam slot 0.
        const size_t greedy_len = sc.gen_ids.size();
        if (greedy_len > 0)
            std::copy_n(sc.gen_ids.data(), greedy_len, sc.beam_greedy_ids.data());
        const int prefix_len = prompt_len + branch_step;
        for (int l = 0; l < n_layers; ++l) {
            for (int kh = 0; kh < kv_heads; ++kh) {
                const size_t off = (size_t(l) * size_t(kv_heads) + size_t(kh)) * size_t(max_pos) * size_t(hd);
                std::copy_n(sc.self_k.data() + off, size_t(prefix_len) * size_t(hd),
                            sc.beam_self_k.data() + off);
                std::copy_n(sc.self_v.data() + off, size_t(prefix_len) * size_t(hd),
                            sc.beam_self_v.data() + off);
            }
        }
        if (branch_step > 0) {
            std::copy_n(sc.gen_ids.data(), size_t(branch_step), sc.beam_gen_ids.data());
            std::copy_n(sc.gen_probs.data(), size_t(branch_step), sc.beam_gen_probs.data());
            std::copy_n(sc.gen_margins.data(), size_t(branch_step), sc.beam_gen_margins.data());
            std::copy_n(sc.token_attn.data(), size_t(branch_step) * size_t(valid_t), sc.beam_token_attn.data());
        }

        // Track hotword trie state at branch_step.
        int prefix_hw_state = 0;
        if (hotwords && hotwords->has_trie()) {
            for (int s = 0; s < branch_step; ++s)
                prefix_hw_state = hotwords->advance(prefix_hw_state, sc.gen_ids[size_t(s)]);
        }

        // Alternate beam KV/history pools via indirection (copy only the surviving parent KV slices on fork).
        struct BeamSlot {
            int kv_slot = 0;
            int len = 0; // generated tokens so far
            double raw_logp = 0.0;
            double norm_score = 0.0;
            bool finished = false;
            int hw_state = 0;
            int last_token = 0;
        };
        std::array<BeamSlot, kMaxBeamWidth> active{};
        active[0].kv_slot = 0;
        active[0].len = branch_step;
        active[0].hw_state = prefix_hw_state;
        active[0].last_token = (branch_step > 0) ? sc.gen_ids[size_t(branch_step - 1)] : (*prompt_ids)[size_t(prompt_len - 1)];
        double prefix_logp = 0.0;
        for (int s = 0; s < branch_step; ++s)
            prefix_logp += std::log(double(std::max(sc.gen_probs[size_t(s)], 1e-6f)));
        active[0].raw_logp = prefix_logp;
        int n_active = 1;

        auto wu_norm = [length_alpha](double raw_lp, int tok_len) noexcept -> double {
            const double denom = std::pow((5.0 + double(std::max(tok_len, 1))) / 6.0, length_alpha);
            return raw_lp / denom;
        };

        auto forward_beams = [&](int step_pos, int n_beams, const int *in_tokens, const int *kv_slots,
                                 int out_step_idx) {
            ++sc.decoder_steps;
            float *work = sc.pf_gu.data();
            for (int b = 0; b < n_beams; ++b) {
                float *dst = sc.pf_x.data() + size_t(b) * size_t(d_dec);
                if (step_pos == prompt_len - 1 && sc.pos5_embed.size() >= size_t(d_dec))
                    std::copy_n(sc.pos5_embed.data(), size_t(d_dec), dst);
                else
                    dec.lookup_embedding(in_tokens[b], dst);
            }

            const float *c_tab = nullptr, *s_tab = nullptr;
            rope_for(step_pos, c_tab, s_tab);

            bool self_norm_ready = false;
            bool final_norm_ready = false;
            for (int l = 0; l < n_layers; ++l) {
                const auto &ly = dec.layers[size_t(l)];
                if (!self_norm_ready)
                    quantize_norm_rows_b64(sc.pf_x.data(), ly.self_norm.data(), n_beams);
                self_norm_ready = false;
                linear_b64(ly.self_qkv, sc.q_buf.data(), sc.pf_s.data(), sc.pf_b8.data(), n_beams, work);

                // Per-beam Q/K norm + RoPE + write into each beam's own KV cache slot, then self-attn over 0..step_pos.
                const size_t pair_stride = align_up_32(size_t(step_pos + 1));
                for (int b = 0; b < n_beams; ++b) {
                    const int slot = kv_slots[b];
                    float16_t *bk_base = sc.beam_self_k.data() + size_t(slot) * kv_beam_elems;
                    float16_t *bv_base = sc.beam_self_v.data() + size_t(slot) * kv_beam_elems;
                    float *q_ptr = work + size_t(b) * size_t(qkv_dim);
                    float *k_ptr = q_ptr + size_t(q_heads * hd);
                    const float *v_ptr = k_ptr + size_t(kv_heads * hd);
                    apply_q_rope(l, q_ptr, c_tab, s_tab);
                    for (int kh = 0; kh < kv_heads; ++kh) {
                        const size_t cache_off =
                            ((size_t(l) * size_t(kv_heads) + size_t(kh)) * size_t(max_pos) + size_t(step_pos)) *
                            size_t(hd);
                        if (!rmsnorm_and_rope_to_f16(k_ptr + size_t(kh * hd), bk_base + cache_off,
                                                     ly.self_kn.data(), c_tab, s_tab, hd, eps)) {
                            throw std::runtime_error("cohere: non-finite self-attention K (beam)");
                        }
                        if (!ane_io::to_f16(v_ptr + size_t(kh * hd), bv_base + cache_off, size_t(hd)))
                            throw std::runtime_error("cohere: non-finite self-attention V (beam)");
                    }
                    float *attn_out = sc.attn_cat.data() + size_t(b) * size_t(d_dec);
                    float *s0 = sc.scores.data();
                    if (gqa_group >= 2 && q_heads == kv_heads * gqa_group &&
                        sa_score_slots * pair_stride <= sc.scores.size()) {
                        float *s1 = s0 + pair_stride;
                        for (int kh = 0; kh < kv_heads; ++kh) {
                            const size_t kv_off =
                                (size_t(l) * size_t(kv_heads) + size_t(kh)) * size_t(max_pos) * size_t(hd);
                            const float16_t *k_cache = bk_base + kv_off;
                            const float16_t *v_cache = bv_base + kv_off;
                            const int qh_base = kh * gqa_group;
                            int g = 0;
                            for (; g + 2 <= gqa_group; g += 2) {
                                const int qh = qh_base + g;
                                attn_scores_gqa2_neon(q_ptr + size_t(qh * hd), q_ptr + size_t((qh + 1) * hd), k_cache,
                                                      step_pos + 1, hd, inv_sqrt_hd, s0, s1);
                                if (!softmax_inplace(s0, step_pos + 1) || !softmax_inplace(s1, step_pos + 1))
                                    throw std::runtime_error("cohere: non-finite self-attention scores (beam)");
                                weighted_sum_gqa2_neon(s0, s1, v_cache, step_pos + 1, hd,
                                                       attn_out + size_t(qh * hd), attn_out + size_t((qh + 1) * hd));
                            }
                            if (g < gqa_group) {
                                const int qh = qh_base + g;
                                attn_scores_neon(q_ptr + size_t(qh * hd), k_cache, step_pos + 1, hd, inv_sqrt_hd, s0);
                                if (!softmax_inplace(s0, step_pos + 1))
                                    throw std::runtime_error("cohere: non-finite self-attention scores (beam)");
                                weighted_sum_rows_neon(s0, v_cache, step_pos + 1, hd, attn_out + size_t(qh * hd));
                            }
                        }
                    } else {
                        for (int qh = 0; qh < q_heads; ++qh) {
                            const int kh = qh / gqa_group;
                            const size_t kv_off =
                                (size_t(l) * size_t(kv_heads) + size_t(kh)) * size_t(max_pos) * size_t(hd);
                            attn_scores_neon(q_ptr + size_t(qh * hd), bk_base + kv_off, step_pos + 1, hd, inv_sqrt_hd,
                                             s0);
                            if (!softmax_inplace(s0, step_pos + 1))
                                throw std::runtime_error("cohere: non-finite self-attention scores (beam)");
                            weighted_sum_rows_neon(s0, bv_base + kv_off, step_pos + 1, hd, attn_out + size_t(qh * hd));
                        }
                    }
                    (void)simd::quantize_vec_b64(attn_out, sc.q_buf.data() + size_t(b) * size_t(d_dec),
                                                 sc.pf_s.data() + size_t(b) * dec_blocks,
                                                 sc.pf_b8.data() + size_t(b) * dec_blocks, size_t(d_dec));
                }
                linear_b64(ly.self_o, sc.q_buf.data(), sc.pf_s.data(), sc.pf_b8.data(), n_beams, work);
                add_quantize_norm_rows_b64(sc.pf_x.data(), work, ly.cross_norm.data(), n_beams);

                // Cross-attention reads the already-cached sc.cross_k / sc.cross_v.
                linear_b64(ly.cross_q, sc.q_buf.data(), sc.pf_s.data(), sc.pf_b8.data(), n_beams, work);
                for (int b = 0; b < n_beams; ++b) {
                    float *attn_out = sc.attn_cat.data() + size_t(b) * size_t(d_dec);
                    float *align_dst = nullptr;
                    if (l == align_layer && out_step_idx >= 0 && out_step_idx < max_gen) {
                        align_dst = sc.beam_token_attn.data() + size_t(kv_slots[b]) * attn_beam_elems +
                                    size_t(out_step_idx) * size_t(valid_t);
                        std::fill_n(align_dst, size_t(valid_t), 0.f);
                    }
                    run_cross_attn_with_buf(l, align_dst, work + size_t(b) * size_t(cq_dim), ly.cross_qn.data(),
                                            attn_out, sc.cross_scores.data(), cross_score_stride,
                                            team.lanes() > 1 && valid_t >= 32 && q_heads > 1);
                    (void)simd::quantize_vec_b64(attn_out, sc.q_buf.data() + size_t(b) * size_t(cq_dim),
                                                 sc.pf_s.data() + size_t(b) * cq_blocks,
                                                 sc.pf_b8.data() + size_t(b) * cq_blocks, size_t(cq_dim));
                }
                linear_b64(ly.cross_o, sc.q_buf.data(), sc.pf_s.data(), sc.pf_b8.data(), n_beams, work);
                add_quantize_norm_rows_b64(sc.pf_x.data(), work, ly.ffn_norm.data(), n_beams);
                linear_b64(ly.ffn_gu, sc.q_buf.data(), sc.pf_s.data(), sc.pf_b8.data(), n_beams, work);
                for (int b = 0; b < n_beams; ++b) {
                    swiglu_and_quantize_b64(work + size_t(b) * size_t(2 * d_ffn), size_t(d_ffn),
                                            sc.q_buf.data() + size_t(b) * size_t(d_ffn),
                                            sc.pf_s.data() + size_t(b) * ffn_blocks,
                                            sc.pf_b8.data() + size_t(b) * ffn_blocks);
                }
                linear_b64(ly.ffn_down, sc.q_buf.data(), sc.pf_s.data(), sc.pf_b8.data(), n_beams, work);
                if (l + 1 < n_layers) {
                    add_quantize_norm_rows_b64(sc.pf_x.data(), work, dec.layers[size_t(l + 1)].self_norm.data(),
                                               n_beams);
                    self_norm_ready = true;
                } else {
                    add_quantize_norm_rows_b64(sc.pf_x.data(), work, dec.final_norm.data(), n_beams,
                                               /*keep_norm=*/true, /*emit_bias8=*/false);
                    final_norm_ready = true;
                }
            }
            if (!final_norm_ready) {
                quantize_norm_rows_b64(sc.pf_x.data(), dec.final_norm.data(), n_beams, /*keep_norm=*/true,
                                       /*emit_bias8=*/false);
            }
            if (n_beams == 1)
                team.gemv8_b64(dec.lm_head.view(), sc.q_buf.data(), sc.pf_s.data(), sc.beam_logits.data());
            else
                team.gemm8_b64(dec.lm_head.view(), sc.q_buf.data(), sc.pf_s.data(), size_t(n_beams),
                               sc.beam_logits.data());
            for (int b = 0; b < n_beams; ++b) {
                apply_special_overrides_row(sc.beam_logits.data() + size_t(b) * size_t(n_vocab),
                                            work + size_t(b) * size_t(d_dec));
            }
        };

        struct Cand {
            int parent_idx = 0;
            int token = 0;
            double raw_logp = -1e30;
            double norm_score = -1e30;
            float p1 = 0.f;
            float margin = 0.f;
            bool finished = false;
            int next_hw_state = 0;
        };
        std::array<Cand, kMaxBeamWidth * kMaxBeamWidth + kMaxBeamWidth> cands{};
        std::array<BeamSlot, kMaxBeamWidth> next_active{};
        std::array<int, kMaxBeamWidth> in_tokens{};
        std::array<int, kMaxBeamWidth> kv_slots{};
        std::array<int, kMaxBeamWidth> tmp_ids{};
        std::array<float, kMaxBeamWidth> tmp_probs{};
        std::array<float, kMaxBeamWidth> tmp_margins{};

        // Staging buffers for copying forked beam KV/attn cleanly without clobbering sibling parents.
        auto copy_kv_and_hist = [&](int dst_slot, int src_slot, int step_len, int copy_kv_len) {
            if (dst_slot == src_slot)
                return;
            for (int l = 0; l < n_layers; ++l) {
                for (int kh = 0; kh < kv_heads; ++kh) {
                    const size_t off = (size_t(l) * size_t(kv_heads) + size_t(kh)) * size_t(max_pos) * size_t(hd);
                    std::copy_n(sc.beam_self_k.data() + size_t(src_slot) * kv_beam_elems + off,
                                size_t(copy_kv_len) * size_t(hd),
                                sc.beam_self_k.data() + size_t(dst_slot) * kv_beam_elems + off);
                    std::copy_n(sc.beam_self_v.data() + size_t(src_slot) * kv_beam_elems + off,
                                size_t(copy_kv_len) * size_t(hd),
                                sc.beam_self_v.data() + size_t(dst_slot) * kv_beam_elems + off);
                }
            }
            if (step_len > 0) {
                std::copy_n(sc.beam_token_attn.data() + size_t(src_slot) * attn_beam_elems,
                            size_t(step_len) * size_t(valid_t),
                            sc.beam_token_attn.data() + size_t(dst_slot) * attn_beam_elems);
                std::copy_n(sc.beam_gen_ids.data() + size_t(src_slot) * gen_beam_elems, size_t(step_len),
                            sc.beam_gen_ids.data() + size_t(dst_slot) * gen_beam_elems);
                std::copy_n(sc.beam_gen_probs.data() + size_t(src_slot) * gen_beam_elems, size_t(step_len),
                            sc.beam_gen_probs.data() + size_t(dst_slot) * gen_beam_elems);
                std::copy_n(sc.beam_gen_margins.data() + size_t(src_slot) * gen_beam_elems, size_t(step_len),
                            sc.beam_gen_margins.data() + size_t(dst_slot) * gen_beam_elems);
            }
        };

        // Track finished beam histories in reusable scratch pool so KV slots stay free for active beams.
        struct FinishedMeta {
            int len = 0;
            double norm_score = -1e30;
        };
        std::array<FinishedMeta, kMaxBeamWidth> finished_meta{};
        size_t finished_count = 0;

        for (int step = branch_step; step < max_beam_steps; ++step) {
            const int step_pos = prompt_len + step - 1;
            int n_run = 0;
            for (int i = 0; i < n_active; ++i) {
                if (!active[size_t(i)].finished) {
                    in_tokens[size_t(n_run)] = active[size_t(i)].last_token;
                    kv_slots[size_t(n_run)] = active[size_t(i)].kv_slot;
                    ++n_run;
                }
            }
            if (n_run == 0)
                break;
            forward_beams(step_pos, n_run, in_tokens.data(), kv_slots.data(), step);

            int n_cand = 0;
            int run_idx = 0;
            for (int i = 0; i < n_active; ++i) {
                const auto &bm = active[size_t(i)];
                if (bm.finished)
                    continue;
                float *logits_row = sc.beam_logits.data() + size_t(run_idx) * size_t(n_vocab);
                ++run_idx;
                LogitSummary ls = summarize_logits_chunked(logits_row, n_vocab, int(simd::hook_row_tile));
                if (!std::isfinite(ls.best_logit))
                    throw std::runtime_error("cohere: non-finite decoder logits (beam)");

                if (hotwords && hotwords->has_trie()) {
                    std::array<CohereHotwordTrie::Boost, 64> boosts{};
                    const size_t nb = hotwords->collect_boosts(bm.hw_state, boosts.data(), boosts.size());
                    const float gate_margin = bm.hw_state == 0 ? 5.0f : 8.0f;
                    const float floor_logit = ls.best_logit - gate_margin;
                    bool modified = false;
                    for (size_t bi = 0; bi < nb; ++bi) {
                        const int tid = boosts[bi].token_id;
                        if (tid >= 0 && tid < n_vocab && !dec.vocab.is_special[size_t(tid)] &&
                            logits_row[size_t(tid)] >= floor_logit) {
                            logits_row[size_t(tid)] += boosts[bi].delta;
                            modified = true;
                        }
                    }
                    if (modified) {
                        ls = summarize_logits_chunked(logits_row, n_vocab, int(simd::hook_row_tile));
                        if (!std::isfinite(ls.best_logit))
                            throw std::runtime_error("cohere: non-finite decoder logits (beam)");
                    }
                }

                const double log_z = double(ls.best_logit) + std::log(std::max(ls.z_sum, 1.0));
                const float p1 = float(1.0 / std::max(ls.z_sum, 1.0));
                const float p2 = float(double(std::exp(ls.second_logit - ls.best_logit)) / std::max(ls.z_sum, 1.0));
                const float margin = std::clamp(p1 - p2, 0.f, 1.f);

                // Select top-B token ids from logits_row.
                std::array<int, kMaxBeamWidth> top_ids{};
                std::array<float, kMaxBeamWidth> top_vals{};
                top_vals.fill(-std::numeric_limits<float>::infinity());
                top_ids.fill(-1);
                for (int tid = 0; tid < n_vocab; ++tid) {
                    const float v = logits_row[size_t(tid)];
                    if (!(v > top_vals[size_t(B - 1)]))
                        continue;
                    int pos = B - 1;
                    while (pos > 0 && v > top_vals[size_t(pos - 1)]) {
                        top_vals[size_t(pos)] = top_vals[size_t(pos - 1)];
                        top_ids[size_t(pos)] = top_ids[size_t(pos - 1)];
                        --pos;
                    }
                    top_vals[size_t(pos)] = v;
                    top_ids[size_t(pos)] = tid;
                }
                for (int k = 0; k < B; ++k) {
                    const int tid = top_ids[size_t(k)];
                    if (tid < 0)
                        break;
                    const bool is_end = (tid == dec.vocab.eos_id || tid == dec.vocab.nospeech_id);
                    const double tok_lp = double(top_vals[size_t(k)]) - log_z;
                    const double raw_lp = bm.raw_logp + tok_lp;
                    // Count EOS in length normalization so short premature stops aren't artificially boosted.
                    const int next_len = bm.len + 1;
                    if (!is_end) {
                        const int *prev_ids = sc.beam_gen_ids.data() + size_t(bm.kv_slot) * gen_beam_elems;
                        // Avoid copying full array for quick loop check on last few tokens.
                        if (bm.len >= 3) {
                            std::array<int, 48> tail{};
                            const int take = std::min(bm.len, 47);
                            std::copy_n(prev_ids + size_t(bm.len - take), size_t(take), tail.data());
                            tail[size_t(take)] = tid;
                            if (has_beam_repetition_loop(tail.data(), size_t(take + 1), clean_mode))
                                continue;
                        }
                    }
                    const int nhw = (hotwords && hotwords->has_trie() && !is_end) ? hotwords->advance(bm.hw_state, tid)
                                                                                  : bm.hw_state;
                    const float tp = float(std::clamp(std::exp(tok_lp), 0.0, 1.0));
                    cands[size_t(n_cand++)] =
                        Cand{i, tid, raw_lp, wu_norm(raw_lp, next_len), tp, (k == 0 ? margin : tp), is_end, nhw};
                }
            }
            if (n_cand == 0)
                break;

            std::sort(cands.begin(), cands.begin() + n_cand,
                      [](const Cand &a, const Cand &b) { return a.norm_score > b.norm_score; });

            // Assign surviving active beams; store finished ones into reusable scratch pool.
            // Snapshot parent histories first so overwriting slots in-place never corrupts siblings.
            std::array<int, kMaxBeamWidth> chosen_parent_slot{};
            std::array<bool, kMaxBeamWidth> slot_kept{};
            int n_next = 0;
            for (int c_i = 0; c_i < n_cand && (n_next < B || finished_count < size_t(B)); ++c_i) {
                const auto &cd = cands[size_t(c_i)];
                const auto &par = active[size_t(cd.parent_idx)];
                if (cd.finished) {
                    if (finished_count < size_t(B)) {
                        const size_t fi = finished_count++;
                        finished_meta[fi] = FinishedMeta{par.len, cd.norm_score};
                        if (par.len > 0) {
                            std::copy_n(sc.beam_gen_ids.data() + size_t(par.kv_slot) * gen_beam_elems, size_t(par.len),
                                        sc.beam_fin_ids.data() + fi * gen_beam_elems);
                            std::copy_n(sc.beam_gen_probs.data() + size_t(par.kv_slot) * gen_beam_elems,
                                        size_t(par.len), sc.beam_fin_probs.data() + fi * gen_beam_elems);
                            std::copy_n(sc.beam_gen_margins.data() + size_t(par.kv_slot) * gen_beam_elems,
                                        size_t(par.len), sc.beam_fin_margins.data() + fi * gen_beam_elems);
                            std::copy_n(sc.beam_token_attn.data() + size_t(par.kv_slot) * attn_beam_elems,
                                        size_t(par.len) * size_t(valid_t),
                                        sc.beam_fin_attn.data() + fi * attn_beam_elems);
                        }
                    }
                    continue;
                }
                if (n_next >= B)
                    continue;
                chosen_parent_slot[size_t(n_next)] = par.kv_slot;
                next_active[size_t(n_next)] =
                    BeamSlot{-1, par.len + 1, cd.raw_logp, cd.norm_score, false, cd.next_hw_state, cd.token};
                tmp_ids[size_t(n_next)] = cd.token;
                tmp_probs[size_t(n_next)] = cd.p1;
                tmp_margins[size_t(n_next)] = cd.margin;
                ++n_next;
            }
            if (n_next == 0)
                break;

            // Keep parent slot when unique; copy only duplicates to free slots (0..B-1).
            std::array<bool, kMaxBeamWidth> used_dst{};
            for (int j = 0; j < n_next; ++j) {
                const int ps = chosen_parent_slot[size_t(j)];
                if (!used_dst[size_t(ps)]) {
                    next_active[size_t(j)].kv_slot = ps;
                    used_dst[size_t(ps)] = true;
                    slot_kept[size_t(j)] = true;
                }
            }
            for (int j = 0; j < n_next; ++j) {
                if (slot_kept[size_t(j)])
                    continue;
                int free_slot = 0;
                while (free_slot < B && used_dst[size_t(free_slot)])
                    ++free_slot;
                used_dst[size_t(free_slot)] = true;
                next_active[size_t(j)].kv_slot = free_slot;
                copy_kv_and_hist(free_slot, chosen_parent_slot[size_t(j)], step, step_pos + 1);
            }
            // Append newly emitted token metadata + copy attention for step into slot.
            for (int j = 0; j < n_next; ++j) {
                const int slot = next_active[size_t(j)].kv_slot;
                const int ps = chosen_parent_slot[size_t(j)];
                if (slot != ps && step < max_gen) {
                    std::copy_n(sc.beam_token_attn.data() + size_t(ps) * attn_beam_elems +
                                    size_t(step) * size_t(valid_t),
                                size_t(valid_t),
                                sc.beam_token_attn.data() + size_t(slot) * attn_beam_elems +
                                    size_t(step) * size_t(valid_t));
                }
                sc.beam_gen_ids[size_t(slot) * gen_beam_elems + size_t(step)] = tmp_ids[size_t(j)];
                sc.beam_gen_probs[size_t(slot) * gen_beam_elems + size_t(step)] = tmp_probs[size_t(j)];
                sc.beam_gen_margins[size_t(slot) * gen_beam_elems + size_t(step)] = tmp_margins[size_t(j)];
            }
            active = next_active;
            n_active = n_next;
            // Early stop only when top finished beam beats the true Wu upper bound across active partial beams
            // (raw_logp <= 0 and alpha > 0 means wu_norm strictly increases with length up to max_beam_steps).
            if (finished_count >= size_t(B)) {
                double best_fin = finished_meta[0].norm_score;
                for (size_t i = 1; i < finished_count; ++i)
                    best_fin = std::max(best_fin, finished_meta[i].norm_score);
                double max_raw = active[0].raw_logp;
                for (int j = 1; j < n_active; ++j)
                    max_raw = std::max(max_raw, active[size_t(j)].raw_logp);
                if (best_fin >= wu_norm(max_raw, max_beam_steps))
                    break;
            }
        }

        // Prefer a finished beam that reached EOS/nospeech over an unfinished beam.
        if (finished_count > 0) {
            size_t best_idx = 0;
            for (size_t i = 1; i < finished_count; ++i) {
                if (finished_meta[i].norm_score > finished_meta[best_idx].norm_score)
                    best_idx = i;
            }
            const int win_len = finished_meta[best_idx].len;
            sc.gen_ids.assign(sc.beam_fin_ids.data() + best_idx * gen_beam_elems,
                              sc.beam_fin_ids.data() + best_idx * gen_beam_elems + size_t(win_len));
            sc.gen_probs.assign(sc.beam_fin_probs.data() + best_idx * gen_beam_elems,
                                sc.beam_fin_probs.data() + best_idx * gen_beam_elems + size_t(win_len));
            sc.gen_margins.assign(sc.beam_fin_margins.data() + best_idx * gen_beam_elems,
                                  sc.beam_fin_margins.data() + best_idx * gen_beam_elems + size_t(win_len));
            if (win_len > 0) {
                std::copy_n(sc.beam_fin_attn.data() + best_idx * attn_beam_elems,
                            size_t(win_len) * size_t(valid_t), sc.token_attn.data());
            }
        } else if (n_active > 0) {
            int best_j = 0;
            for (int j = 1; j < n_active; ++j) {
                if (active[size_t(j)].norm_score > active[size_t(best_j)].norm_score)
                    best_j = j;
            }
            const auto &win = active[size_t(best_j)];
            sc.gen_ids.assign(sc.beam_gen_ids.data() + size_t(win.kv_slot) * gen_beam_elems,
                              sc.beam_gen_ids.data() + size_t(win.kv_slot) * gen_beam_elems + size_t(win.len));
            sc.gen_probs.assign(sc.beam_gen_probs.data() + size_t(win.kv_slot) * gen_beam_elems,
                                sc.beam_gen_probs.data() + size_t(win.kv_slot) * gen_beam_elems + size_t(win.len));
            sc.gen_margins.assign(sc.beam_gen_margins.data() + size_t(win.kv_slot) * gen_beam_elems,
                                  sc.beam_gen_margins.data() + size_t(win.kv_slot) * gen_beam_elems +
                                      size_t(win.len));
            if (win.len > 0) {
                std::copy_n(sc.beam_token_attn.data() + size_t(win.kv_slot) * attn_beam_elems,
                            size_t(win.len) * size_t(valid_t), sc.token_attn.data());
            }
        }
        sc.beam_triggered = 1u;
        const bool same_as_greedy =
            sc.gen_ids.size() == greedy_len &&
            (greedy_len == 0 || std::equal(sc.gen_ids.begin(), sc.gen_ids.end(), sc.beam_greedy_ids.data()));
        sc.beam_changed = same_as_greedy ? 0u : 1u;
        return sc.beam_changed != 0u;
    }

    std::vector<Word> group_and_align_words(size_t n_samples) {
        const AlignVocabView vocab_view{dec.vocab.is_special.data(), dec.vocab.decoded_bytes.bytes_data(),
                                        dec.vocab.decoded_bytes.offsets_data(), n_vocab};
        const AlignTokenBuffers tokens{sc.gen_ids.data(), sc.gen_probs.data(), sc.gen_margins.data(),
                                       sc.gen_ids.size(), sc.token_attn.data()};
        const auto raw_words = group_words(vocab_view, tokens);
        return align_words_viterbi(raw_words, n_samples, valid_t, frame_samples, vocab_view, tokens,
                                   AlignWorkBuffers{sc.dp, sc.back, sc.onset_f, sc.frame_attn});
    }
};


} // namespace

// --- Public Method & Loader Implementations ---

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
    cached_l0_active_languages = LanguageMask::all_supported();
    has_cached_l0_prompt = false;
    hotword_hits = 0;
    draft_offered = 0;
    draft_accepted = 0;
    suffix_draft_offered = 0;
    suffix_draft_accepted = 0;
    draft_accept_ema = 1.0f;
    decoder_steps = 0;
    cross_kv_reuses = 0;
    l0_prompt_reuses = 0;
    beam_triggered = 0;
    beam_changed = 0;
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

size_t detect_left_trim_shift(const float *prev, size_t prev_len, const float *cur, size_t cur_len) noexcept {
    constexpr size_t kFade = 320u; // matches LiveStream::left_fade / right_fade
    constexpr size_t kProbe = 64u; // 2,048-bit interior audio fingerprint
    constexpr float kMinPeak = 1e-5f;
    if (!prev || !cur || prev_len <= 2u * kFade + kProbe || cur_len <= 2u * kFade + kProbe)
        return 0u;
    if (std::memcmp(prev + kFade, cur + kFade, kProbe * sizeof(float)) == 0)
        return 0u; // prefix-aligned, not a left-trim

    const size_t max_off = cur_len - kFade - kProbe;
    size_t off = kFade;
    bool found_probe = false;
    for (; off <= max_off; off += 32u) {
        float peak = 0.f;
        bool finite = true;
        for (size_t i = 0; i < kProbe; ++i) {
            const float x = cur[off + i];
            if (!std::isfinite(x)) {
                finite = false;
                break;
            }
            peak = std::max(peak, std::fabs(x));
        }
        if (finite && peak >= kMinPeak) {
            found_probe = true;
            break;
        }
    }
    if (!found_probe || prev_len <= kFade + off + kProbe)
        return 0u;

    const float *needle = cur + off;
    const float n0 = needle[0], n1 = needle[1], n2 = needle[2], n3 = needle[3];
    const size_t max_delta = prev_len - kFade - off - kProbe;
    for (size_t delta = 1u; delta <= max_delta; ++delta) {
        const float *p = prev + delta + off;
        if (p[0] == n0 && p[1] == n1 && p[2] == n2 && p[3] == n3 &&
            std::memcmp(p, needle, kProbe * sizeof(float)) == 0) {
            return delta;
        }
    }
    return 0u;
}

SuffixDraftProposal propose_suffix_draft(const int *gen_ids, size_t gen_len, const int *pool, size_t pool_len,
                                         SuffixDraftConfig cfg, SuffixDraftState state) noexcept {
    if (!gen_ids || gen_len == 0 || !pool || pool_len < 2u || cfg.max_k <= 0)
        return {};
    if (state.has_cursor && state.cursor > pool_len + 2u)
        return {};

    const auto is_valid_tok = [&](int tid) noexcept -> bool {
        return tid >= 0 && tid < cfg.dec_vocab && tid != cfg.eos_id && tid != cfg.nospeech_id;
    };
    const auto cap_for = [&](int match_len) noexcept -> int {
        if (match_len >= 3)
            return state.consec_misses > 0 ? 7 : (state.full_accept_streak >= 1 ? 23 : 15);
        if (match_len == 2)
            return state.consec_misses > 0 ? 3 : 7;
        return 3;
    };
    const auto make_proposal = [&](size_t next_pos, int match_len) noexcept -> SuffixDraftProposal {
        const int cap = std::min({cfg.max_k, cap_for(match_len), int(pool_len - next_pos)});
        int valid_k = 0;
        while (valid_k < cap) {
            if (!is_valid_tok(pool[next_pos + size_t(valid_k)]))
                break;
            ++valid_k;
        }
        if (valid_k <= 0)
            return {};
        return SuffixDraftProposal{pool + next_pos, valid_k, match_len, next_pos};
    };

    for (int L = 3; L >= 2; --L) {
        if (state.has_cursor && state.cursor >= pool_len && L < 3)
            continue;
        const size_t match_sz = size_t(L);
        if (gen_len < match_sz || pool_len <= match_sz)
            continue;
        const int *suf = gen_ids + (gen_len - match_sz);
        if (state.has_cursor) {
            const size_t next_lo = (state.cursor > 6u) ? (state.cursor - 6u) : 0u;
            const size_t next_hi = std::min(pool_len - 1u, state.cursor + 24u);
            if (next_hi >= match_sz) {
                const size_t j_lo = (next_lo > match_sz) ? (next_lo - match_sz) : 0u;
                const size_t j_hi = next_hi - match_sz;
                bool found = false;
                size_t best_j = 0;
                size_t best_dist = 0;
                for (size_t j = j_lo; j <= j_hi; ++j) {
                    const size_t next_pos = j + match_sz;
                    if (next_pos < next_lo || !is_valid_tok(pool[next_pos]))
                        continue;
                    bool eq = true;
                    for (size_t m = 0; m < match_sz; ++m) {
                        if (pool[j + m] != suf[m]) {
                            eq = false;
                            break;
                        }
                    }
                    if (!eq)
                        continue;
                    const size_t dist =
                        (next_pos >= state.cursor) ? (next_pos - state.cursor) : (state.cursor - next_pos);
                    if (!found || dist <= best_dist) {
                        found = true;
                        best_j = j;
                        best_dist = dist;
                    }
                }
                if (found)
                    return make_proposal(best_j + match_sz, L);
            }
        }
        // Global right-to-left scan when unanchored, or as self-healing L=3 fallback on cursor drift.
        if (!state.has_cursor || (L == 3 && state.cursor < pool_len)) {
            const size_t j_hi = pool_len - 1u - match_sz;
            for (size_t r = j_hi + 1u; r-- > 0;) {
                const size_t next_pos = r + match_sz;
                if (!is_valid_tok(pool[next_pos]))
                    continue;
                bool eq = true;
                for (size_t m = 0; m < match_sz; ++m) {
                    if (pool[r + m] != suf[m]) {
                        eq = false;
                        break;
                    }
                }
                if (eq)
                    return make_proposal(next_pos, L);
            }
        }
    }

    if (state.consec_misses < 2u) {
        const int last_tok = gen_ids[gen_len - 1u];
        if (state.has_cursor) {
            if (state.cursor < pool_len && state.cursor >= 1u) {
                // Prefer forward recovery [cursor, cursor + 4] before a -1 insertion slot.
                const size_t next_hi = std::min(pool_len - 1u, state.cursor + 4u);
                for (size_t next_pos = state.cursor; next_pos <= next_hi; ++next_pos) {
                    if (pool[next_pos - 1u] == last_tok && is_valid_tok(pool[next_pos]))
                        return make_proposal(next_pos, 1);
                }
                if (state.cursor >= 2u) {
                    const size_t prev_pos = state.cursor - 1u;
                    if (pool[prev_pos - 1u] == last_tok && is_valid_tok(pool[prev_pos]))
                        return make_proposal(prev_pos, 1);
                }
            }
        } else if (gen_len <= 4u) {
            size_t hits = 0;
            size_t hit_j = 0;
            for (size_t j = 0; j < pool_len; ++j) {
                if (pool[j] == last_tok) {
                    ++hits;
                    hit_j = j;
                    if (hits > 1u)
                        break;
                }
            }
            if (hits == 1u && hit_j + 1u < pool_len && is_valid_tok(pool[hit_j + 1u]))
                return make_proposal(hit_j + 1u, 1);
        }
    }

    return {};
}

void advance_suffix_draft_state(SuffixDraftState &state, const SuffixDraftProposal &prop, size_t accepted,
                                size_t pool_len) noexcept {
    const size_t max_cursor = pool_len + 4u;
    if (prop.count > 0) {
        if (accepted > 0u) {
            const bool full = (accepted == size_t(prop.count));
            state.cursor = std::min(max_cursor, prop.next_pos + accepted + (full ? 1u : 0u));
            state.has_cursor = true;
            state.consec_misses = 0u;
            if (full) {
                if (state.full_accept_streak < 15u)
                    ++state.full_accept_streak;
            } else {
                state.full_accept_streak = 0u;
            }
        } else {
            if (state.consec_misses < 15u)
                ++state.consec_misses;
            state.full_accept_streak = 0u;
            if (state.has_cursor && state.cursor < max_cursor)
                ++state.cursor;
        }
        return;
    }
    if (state.has_cursor && state.cursor < max_cursor)
        ++state.cursor;
}

std::vector<Word> CohereDecoder::decode(const float *enc_row, int valid_t, size_t n_samples, Language language,
                                        bool clean_mode, size_t lanes, Scratch &sc, const int *draft_ids,
                                        size_t draft_count, size_t active_samples,
                                        const CohereHotwordTrie *hotwords, uint64_t enc_epoch,
                                        LanguageMask active_languages, BeamConfig beam_cfg,
                                        DraftMode draft_mode) const {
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

    const int *pool_ids = (draft_ids && draft_count > 0 && draft_mode != DraftMode::none) ? draft_ids : nullptr;
    const size_t pool_len = pool_ids ? draft_count : 0u;
    int draft_len = 0;
    if (pool_ids && draft_mode == DraftMode::prefix_and_suffix && max_draft_cap > 0) {
        const int base_allowed = std::min(max_draft_cap, std::max(12, valid_t));
        const int req_draft = int(std::min<size_t>(pool_len, size_t(base_allowed)));
        draft_len = reuse_cross_kv ? req_draft : adaptive_draft_cap(sc.draft_accept_ema, req_draft);
        for (int i = 0; i < draft_len; ++i) {
            const int tid = pool_ids[i];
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
                          &prompt, active_languages);
    session.beam_margin_tau = beam_cfg.margin_tau;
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
    const bool will_hit_l0_prompt =
        (session.n_layers >= 2 && prompt_len == 6 && sc.has_cached_l0_prompt && sc.cached_l0_prompt_owner == this &&
         sc.cached_l0_prompt_ids == prompt && sc.cached_l0_active_languages == active_languages &&
         sc.l0_prompt_x.size() >= size_t(prompt_len) * size_t(session.d_dec) &&
         sc.l0_prompt_cq.size() >= size_t(prompt_len) * size_t(session.cq_dim) &&
         sc.l0_prompt_k.size() >= size_t(session.kv_heads) * size_t(prompt_len) * size_t(session.hd) &&
         sc.l0_prompt_v.size() >= size_t(session.kv_heads) * size_t(prompt_len) * size_t(session.hd));
    const bool use_soft_lang = (language == Language::detect && !active_languages.is_unconstrained());
    float *pf_dst = sc.pf_x.data();
    if (sc.pos5_embed.size() < size_t(session.d_dec))
        sc.pos5_embed.resize(size_t(session.d_dec));
    for (int pi = 0; pi < prompt_len; ++pi) {
        const int tok = prompt[size_t(pi)];
        sc.history.push_back(tok);
        if (!will_hit_l0_prompt) {
            lookup_embedding(tok, pf_dst);
            if (pi == 5) {
                if (use_soft_lang) {
                    const size_t d_dec = size_t(session.d_dec);
                    const auto l2_norm_d = [](const float *v, size_t len) noexcept -> double {
                        double ss = 0.0;
                        for (size_t j = 0; j < len; ++j)
                            ss += double(v[j]) * double(v[j]);
                        return std::sqrt(ss);
                    };
                    const double r_unk = l2_norm_d(pf_dst, d_dec);
                    if (r_unk > 0.0) {
                        // Reuse unused sc.pf_gu (>= 6 * d_dec floats) for zero-alloc unit-sphere accumulation.
                        float *tmp = sc.pf_gu.data() + 2 * d_dec;
                        if (active_languages.bits == LanguageMask::all_bits &&
                            active_languages.primary != Language::detect &&
                            size_t(active_languages.primary) < language_codes.size()) {
                            // All 14 languages active with a primary hint: gently tilt <|unklang|> toward the primary
                            // token only (zero 14-way centroid distortion, zero inactive repulsion).
                            constexpr float kAlphaAllPrimary = 0.15f;
                            const int primary_tid = vocab.lang_token_ids[size_t(active_languages.primary)];
                            if (primary_tid >= 0) {
                                lookup_embedding(primary_tid, tmp);
                                const double r_p = l2_norm_d(tmp, d_dec);
                                if (r_p > 0.0) {
                                    const float w_unk = static_cast<float>(double(1.f - kAlphaAllPrimary) / r_unk);
                                    const float w_p = static_cast<float>(double(kAlphaAllPrimary) / r_p);
                                    for (size_t j = 0; j < d_dec; ++j)
                                        pf_dst[j] = w_unk * pf_dst[j] + w_p * tmp[j];
                                    const double r_b = l2_norm_d(pf_dst, d_dec);
                                    if (r_b > 0.0) {
                                        const float scale = static_cast<float>(r_unk / r_b);
                                        for (size_t j = 0; j < d_dec; ++j)
                                            pf_dst[j] *= scale;
                                    }
                                }
                            }
                        } else {
                            // Contrastive soft prior: blend toward the active-language centroid (with a mild primary
                            // boost) while gently pushing away from the inactive-language centroid so correlated sibling
                            // languages (e.g. inactive <|it|> alongside active <|es|>) are not dragged up during
                            // cold-onset ticks.
                            float *accum = sc.pf_gu.data();
                            float *inact = sc.pf_gu.data() + d_dec;
                            std::fill_n(accum, d_dec, 0.f);
                            std::fill_n(inact, d_dec, 0.f);
                            constexpr float kPrimaryWeight = 1.3f;
                            constexpr float kAlphaSingle = 0.30f;
                            constexpr float kAlphaMulti = 0.75f;
                            constexpr float kBetaInactive = 0.45f;
                            size_t matched = 0;
                            size_t inact_matched = 0;
                            for (size_t li = 0; li < language_codes.size(); ++li) {
                                const Language lang = Language(li);
                                if (lang == Language::detect)
                                    continue;
                                const int lang_tid = vocab.lang_token_ids[li];
                                if (lang_tid < 0)
                                    continue;
                                lookup_embedding(lang_tid, tmp);
                                const double r_l = l2_norm_d(tmp, d_dec);
                                if (!(r_l > 0.0))
                                    continue;
                                if (active_languages.contains(lang)) {
                                    const float w = (lang == active_languages.primary) ? kPrimaryWeight : 1.0f;
                                    const float inv = static_cast<float>(double(w) / r_l);
                                    for (size_t j = 0; j < d_dec; ++j)
                                        accum[j] += inv * tmp[j];
                                    ++matched;
                                } else {
                                    const float inv = static_cast<float>(1.0 / r_l);
                                    for (size_t j = 0; j < d_dec; ++j)
                                        inact[j] += inv * tmp[j];
                                    ++inact_matched;
                                }
                            }
                            if (matched > 0) {
                                const double r_c = l2_norm_d(accum, d_dec);
                                if (r_c > 0.0) {
                                    const float alpha = (matched == 1) ? kAlphaSingle : kAlphaMulti;
                                    const float beta = (inact_matched > 0 && matched > 1) ? kBetaInactive : 0.0f;
                                    const double r_i = (beta != 0.0f) ? l2_norm_d(inact, d_dec) : 0.0;
                                    const float w_unk = static_cast<float>(double(1.f - alpha) / r_unk);
                                    const float w_c = static_cast<float>(double(alpha) / r_c);
                                    const float w_i = (r_i > 0.0) ? static_cast<float>(double(beta) / r_i) : 0.0f;
                                    for (size_t j = 0; j < d_dec; ++j)
                                        pf_dst[j] = w_unk * pf_dst[j] + w_c * accum[j] - w_i * inact[j];
                                    const double r_b = l2_norm_d(pf_dst, d_dec);
                                    if (r_b > 0.0) {
                                        const float scale = static_cast<float>(r_unk / r_b);
                                        for (size_t j = 0; j < d_dec; ++j)
                                            pf_dst[j] *= scale;
                                    }
                                }
                            }
                        }
                    }
                }
                std::copy_n(pf_dst, size_t(session.d_dec), sc.pos5_embed.data());
            }
        }
        pf_dst += session.d_dec;
    }
    for (int d = 0; d < draft_len; ++d, pf_dst += session.d_dec)
        lookup_embedding(pool_ids[d], pf_dst);

    const auto r0 = session.step_span(/*base_pos=*/0, /*span_len=*/prompt_len + draft_len, /*out_offset=*/prompt_len - 1,
                                      pool_ids, draft_len);
    sc.draft_accepted = r0.accepted;
    bool done = r0.done;

    // 3. Autoregressive continuation with optional lossless 3->2->1 transcript-suffix speculative drafting.
    SuffixDraftState suf_state{};
    suf_state.has_cursor = (draft_mode == DraftMode::prefix_and_suffix && draft_len > 0);
    suf_state.cursor = suf_state.has_cursor ? sc.gen_ids.size() : 0u;
    while (!done && int(sc.history.size()) < session.max_pos) {
        const int pos = int(sc.history.size()) - 1;
        const int max_k = std::min(max_draft_cap, (session.max_gen - 1) - int(sc.gen_ids.size()));
        const SuffixDraftConfig suf_cfg{max_k, vocab.dec_vocab, vocab.eos_id, vocab.nospeech_id};
        const SuffixDraftProposal prop =
            (pool_ids && max_k > 0)
                ? propose_suffix_draft(sc.gen_ids.data(), sc.gen_ids.size(), pool_ids, pool_len, suf_cfg, suf_state)
                : SuffixDraftProposal{};
        if (prop.count > 0) {
            float *dst = sc.pf_x.data();
            lookup_embedding(sc.history.back(), dst);
            dst += session.d_dec;
            for (int d = 0; d < prop.count; ++d, dst += session.d_dec)
                lookup_embedding(prop.tokens[d], dst);
            sc.suffix_draft_offered += size_t(prop.count);
            const auto rs = session.step_span(/*base_pos=*/pos, /*span_len=*/1 + prop.count, /*out_offset=*/0,
                                              prop.tokens, prop.count);
            sc.suffix_draft_accepted += rs.accepted;
            done = rs.done;
            advance_suffix_draft_state(suf_state, prop, rs.accepted, pool_len);
        } else {
            lookup_embedding(sc.history.back(), sc.pf_x.data());
            done = session.step_span(/*base_pos=*/pos, /*span_len=*/1, /*out_offset=*/0, nullptr, 0).done;
            advance_suffix_draft_state(suf_state, prop, 0u, pool_len);
        }
    }
    if (!done && int(sc.history.size()) >= session.max_pos) {
        std::fprintf(stderr, "ane-dictate: cohere decoder truncated at max_gen=%d (valid_t=%d, tok_per_frame_cap=%d)\n",
                     max_gen, valid_t, tok_per_frame_cap);
    }

    sc.draft_accepted = std::min({sc.draft_accepted, sc.draft_offered, sc.gen_ids.size()});
    sc.suffix_draft_accepted = std::min(sc.suffix_draft_accepted, sc.suffix_draft_offered);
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
    // 4. Optional uncertainty-gated length-normalized micro-beam search over cached cross_k/cross_v.
    if (beam_cfg.width > 1 && draft_len == 0 && !sc.gen_ids.empty() &&
        session.min_word_logit_margin < beam_cfg.margin_tau) {
        (void)session.run_micro_beam_search(beam_cfg.width, beam_cfg.length_alpha);
    }

    sc.hotword_hits =
        (hotwords && hotwords->has_trie()) ? hotwords->count_matches(sc.gen_ids.data(), sc.gen_ids.size()) : 0;

    // 5. Subword-to-word grouping & monotonic Viterbi onset alignment.
    return session.group_and_align_words(n_samples);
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
    const LanguageMask resolved = mask.empty() ? LanguageMask::all_supported() : mask;
    if (resolved != active_languages_) {
        active_languages_ = resolved;
        draft_cache_.clear();
    }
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

std::vector<Word> CohereBackend::decode_encoded_piece(const float *enc_out, int valid_t, size_t n_samples,
                                                      Language language, const int *draft_ids, size_t draft_count,
                                                      size_t active_samples, uint64_t enc_epoch,
                                                      DraftMode draft_mode) {
    if (valid_t <= 0 || !enc_out)
        return {};
    const auto t_dec0 = Clock::now();
    std::vector<Word> words =
        decoder_.decode(enc_out, valid_t, n_samples, language, clean_mode_, lanes_, dec_scratch_, draft_ids,
                        draft_count, active_samples, hotwords_.empty() ? nullptr : &hotwords_, enc_epoch,
                        active_languages_, beam_cfg_, draft_mode);
    const size_t rep_hits = hotwords_.apply_replacements(words);
    timing_.hotword_hits += dec_scratch_.hotword_hits + rep_hits;
    timing_.draft_offered += dec_scratch_.draft_offered;
    timing_.draft_accepted += dec_scratch_.draft_accepted;
    timing_.suffix_draft_offered += dec_scratch_.suffix_draft_offered;
    timing_.suffix_draft_accepted += dec_scratch_.suffix_draft_accepted;
    timing_.generated_tokens += dec_scratch_.gen_ids.size();
    timing_.decoder_steps += dec_scratch_.decoder_steps;
    timing_.cross_kv_reuses += dec_scratch_.cross_kv_reuses;
    timing_.l0_prompt_reuses += dec_scratch_.l0_prompt_reuses;
    timing_.beam_triggered += dec_scratch_.beam_triggered;
    timing_.beam_changed += dec_scratch_.beam_changed;
    timing_.decoder_ms += ms_since(t_dec0);
    return words;
}

bool CohereBackend::has_uncovered_voiced_hole(const float *samples, size_t eff_n, int valid_t) const noexcept {
    if (valid_t <= 0 || dec_scratch_.frame_attn.size() != size_t(valid_t))
        return false;
    return detect_holes(samples, eff_n, dec_scratch_.frame_attn.data(), size_t(valid_t)).count > 0;
}

bool CohereBackend::recover_uncovered_speech(const float *samples, size_t n, size_t eff_n, int valid_t,
                                             Language language, std::vector<Word> &words) {
    if (!samples || valid_t <= 0 || dec_scratch_.frame_attn.size() != size_t(valid_t))
        return false;
    const Coverage cov = detect_holes(samples, eff_n, dec_scratch_.frame_attn.data(), size_t(valid_t));
    if (cov.count == 0)
        return false;

    auto run_slice = [&](const float *buf, size_t len, size_t eff_len) -> std::vector<Word> {
        mel_scratch_.last_prefix_same = 0;
        const float *enc_out = nullptr;
        int slice_t = 0;
        {
            ScratchShareGuard share(sub_scratch_, dec_scratch_);
            slice_t = encode_piece(buf, len, enc_out);
        }
        if (slice_t <= 0 || !enc_out)
            return {};
        return decode_encoded_piece(enc_out, slice_t, len, language, nullptr, 0, eff_len, enc_epoch_);
    };

    bool modified_coverage = false;
    for (size_t hi = 0; hi < cov.count; ++hi) {
        const VoicedHole h = cov.holes[hi];
        const SliceWindow win = compute_hole_slice(samples, n, eff_n, h, words);
        if (!win.valid)
            continue;
        std::vector<Word> hole_words = run_slice(samples + win.start, win.end - win.start, win.end - win.start);
        if (!should_accept_hole_words(h, words, hole_words, win.start))
            continue;
        splice_hole_words(words, std::move(hole_words), win.start, win.end, h.is_head, h.is_tail);
        modified_coverage = true;
    }
    return modified_coverage;
}

std::vector<Word> CohereBackend::transcribe_words(const float *samples, size_t n, Language language) {
    return transcribe_words_impl(samples, n, language, /*skip_silence_check=*/false);
}

std::vector<Word> CohereBackend::transcribe_words_non_silent(const float *samples, size_t n, Language language) {
    return transcribe_words_impl(samples, n, language, /*skip_silence_check=*/true);
}

std::vector<Word> CohereBackend::transcribe_words_impl(const float *samples, size_t n, Language language,
                                                       bool skip_silence_check) {
    const size_t eff_n = trim_trailing_zero_pad(samples, n);
    if (!samples || eff_n < size_t(2 * hop) || (!skip_silence_check && is_silent(samples, eff_n))) {
        draft_cache_.clear();
        return {};
    }
    const bool draft_meta_matches = !draft_cache_.token_ids.empty() && draft_cache_.language == language &&
                                    draft_cache_.active_languages == active_languages_ &&
                                    draft_cache_.clean_mode == clean_mode_;
    // Compute left-trim audio overlap BEFORE encode_piece() overwrites mel_scratch_.prev_samples.
    size_t left_trim_shift = 0u;
    if (draft_meta_matches && mel_scratch_.prev_len > 0 &&
        mel_scratch_.prev_samples.size() >= size_t(mel_scratch_.prev_len)) {
        const size_t prev_eff =
            trim_trailing_zero_pad(mel_scratch_.prev_samples.data(), size_t(mel_scratch_.prev_len));
        left_trim_shift = detect_left_trim_shift(mel_scratch_.prev_samples.data(), prev_eff, samples, eff_n);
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
    constexpr size_t kConditionedTailSlack = 960;
    const size_t prefix_same = mel_scratch_.last_prefix_same;
    const bool use_prefix_draft = draft_meta_matches && prefix_same >= size_t(2 * hop) &&
                                  eff_n + frame_samples >= draft_cache_.prev_samples &&
                                  prefix_same + kConditionedTailSlack >= draft_cache_.prev_samples;
    const bool use_suffix_draft = !use_prefix_draft && draft_meta_matches && left_trim_shift > 0u;
    const DraftMode draft_mode = use_prefix_draft
                                     ? DraftMode::prefix_and_suffix
                                     : (use_suffix_draft ? DraftMode::suffix_only : DraftMode::none);
    const bool pass_pool = (draft_mode != DraftMode::none);
    std::vector<Word> words =
        decode_encoded_piece(enc_out, valid_t, n, language, pass_pool ? draft_cache_.token_ids.data() : nullptr,
                             pass_pool ? draft_cache_.token_ids.size() : 0, eff_n, enc_epoch_, draft_mode);
    draft_cache_.token_ids.reserve(max_suffix_draft_pool);
    const size_t keep = std::min(dec_scratch_.gen_ids.size(), max_suffix_draft_pool);
    draft_cache_.token_ids.assign(dec_scratch_.gen_ids.begin(),
                                  dec_scratch_.gen_ids.begin() + std::ptrdiff_t(keep));
    draft_cache_.prev_samples = eff_n;
    draft_cache_.language = language;
    draft_cache_.active_languages = active_languages_;
    draft_cache_.clean_mode = clean_mode_;

    if (recover_uncovered_speech(samples, n, eff_n, valid_t, language, words))
        draft_cache_.clear();
    return words;
}

std::string CohereBackend::transcribe(const float *samples, size_t n, Language language) {
    return dictate::join_words(transcribe_words(samples, n, language));
}

} // namespace dictate::cohere
