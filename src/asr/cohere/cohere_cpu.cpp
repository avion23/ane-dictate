#include "asr/cohere/cohere_internal.hpp"

#include "core/audio_io.hpp"
#include "core/stream.hpp"
#include "core/transcript.hpp"
#include "core/utf8.hpp"

#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <arm_neon.h>
#include <array>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <dispatch/dispatch.h>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <unistd.h>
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
constexpr dsp::MelSpec kCohereMelSpec{
    preemphasis,
    log_guard,
    norm_eps,
    dsp::PadMode::zero,
    true,
    2 * hop,
    "cohere: non-finite mel spectrogram",
};

template <typename T>
inline float dot_neon(const float *a, const T *b, int dim) noexcept {
    if constexpr (std::is_same_v<T, float>)
        return dot_neon_f32(a, b, dim);
    else
        return dot_neon_f16(a, b, dim);
}
template <typename Vec> inline size_t vec_capacity_bytes(const Vec &v) noexcept {
    return v.capacity() * sizeof(typename Vec::value_type);
}

template <typename T> inline size_t vec_capacity_bytes(const SharedScratchVec<T> &v) noexcept {
    return v.capacity_bytes();
}

template <typename Vec> inline void release_vector(Vec &v) noexcept { Vec().swap(v); }

template <typename T> inline void release_vector(SharedScratchVec<T> &v) noexcept {
    ScratchVec<uint8_t>().swap(v.raw);
}

template <typename ScratchT, typename Fn> inline void visit_decoder_scratch(ScratchT &sc, Fn &&fn) noexcept {
    fn(sc.cross_k);
    fn(sc.cross_v);
    fn(sc.self_k);
    fn(sc.self_v);
    fn(sc.logits);
    fn(sc.scores);
    fn(sc.cross_scores);
    fn(sc.cos_tab);
    fn(sc.q_buf);
    fn(sc.xp_buf);
    fn(sc.pf_s);
    fn(sc.pf_b8);
    fn(sc.pf_x);
    fn(sc.attn_cat);
    fn(sc.pf_gu);
    fn(sc.token_attn);
    fn(sc.history);
    fn(sc.gen_ids);
    fn(sc.gen_probs);
    fn(sc.gen_margins);
    fn(sc.dp);
    fn(sc.back);
    fn(sc.onset_f);
    fn(sc.frame_attn);
    fn(sc.l0_prompt_x);
    fn(sc.l0_prompt_k);
    fn(sc.l0_prompt_v);
    fn(sc.logit_tiles);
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

static_assert(mels == dsp::mel_bands && n_fft == dsp::mel_n_fft && hop == dsp::mel_hop && bins == dsp::mel_bins);

constexpr size_t align_up_32(size_t n) noexcept { return (n + 31u) & ~size_t(31u); }

template <typename Fn> void parallel_stem_steal(size_t lanes, size_t n_tasks, simd::LaneTeam *team, Fn &&fn) {
    if (lanes <= 1 || !team || team->lanes() <= 1 || n_tasks <= 1) {
        for (size_t task = 0; task < n_tasks; ++task)
            fn(size_t(0), task);
        return;
    }
    struct StemStealCtx {
        std::remove_reference_t<Fn> *func;
        size_t count;
        alignas(128) std::atomic<size_t> next{0};
        StemStealCtx(std::remove_reference_t<Fn> *f, size_t n) : func(f), count(n) {}
    } ctx(&fn, n_tasks);
    team->parallel_for_steal(
        std::min(lanes, team->lanes()),
        [](void *raw, size_t lane_id) {
            auto &c = *static_cast<StemStealCtx *>(raw);
            for (;;) {
                const size_t task = c.next.fetch_add(1, std::memory_order_relaxed);
                if (task >= c.count)
                    break;
                (*c.func)(lane_id, task);
            }
        },
        &ctx);
}


// --- Unified Span-Based Cohere GQA Decoder Session ---

struct RawWord {
    std::string text;
    double log_prob_sum = 0.0;
    size_t n_toks = 0;
    size_t lexical_toks = 0;
    float min_margin = 1.f;
    double punct_log_prob_sum = 0.0;
    size_t punct_n_toks = 0;
    float punct_min_margin = 1.f;
    int onset_step = -1;
    int last_step = -1;
    int last_lexical_step = -1;
};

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
    int hw_state = 0;

    DecodeSession(const CohereDecoder &d, simd::LaneTeam &t, CohereDecoder::Scratch &s, int vt, int act_f, int plen,
                  int mgen, bool clean, const CohereHotwordTrie *hw = nullptr,
                  const std::array<int, 6> *pids = nullptr) noexcept
        : dec(d), team(t), sc(s), valid_t(vt), active_frames(act_f), prompt_len(plen), max_gen(mgen),
          clean_mode(clean), hotwords(hw), prompt_ids(pids) {}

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
        dsp::reserve_buf(sc.l0_prompt_k, size_t(kv_heads) * size_t(prompt_len) * size_t(hd));
        dsp::reserve_buf(sc.l0_prompt_v, size_t(kv_heads) * size_t(prompt_len) * size_t(hd));
        dsp::reset_buf(sc.logit_tiles, n_logit_tiles * size_t(verif_cap));
        const size_t cross_score_slots =
            (valid_t > 128 && team.lanes() > 1) ? std::max<size_t>(team.lanes(), size_t(1)) * size_t(q_heads)
                                                : size_t(q_heads);
        const size_t sa_score_slots = (gqa_group == 2 && (q_heads % 2) == 0) ? 2u : 1u;
        dsp::reset_buf(sc.logits, std::max(size_t(verif_cap) * size_t(n_vocab), kv_tmp_floats));
        dsp::reset_buf(sc.scores, sa_score_slots * align_up_32(size_t(max_pos)));
        dsp::reset_buf(sc.cross_scores, cross_score_slots * cross_score_stride);
        dsp::reset_buf(sc.cos_tab, size_t(hd));
        dsp::reset_buf(sc.q_buf, q_buf_bytes);
        dsp::reset_buf(sc.xp_buf, q_buf_bytes + 128u);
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
        sc.decoder_steps = 0;
        sc.cross_kv_reuses = 0;
        sc.l0_prompt_reuses = 0;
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
        // Pre-pack immutable enc_q [valid_t, d_enc] FEAT_I8MM 2x8 panels once across all 48 decoder layers (-97.9% packs).
        const int8_t *const enc_xp_packed =
            (any_q4_cross_kv && valid_t >= 8)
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

    void apply_qk_rope_and_cache(int l, int pos, float *q_ptr, bool norm_q, const float *c_tab, const float *s_tab) {
        const auto &ly = dec.layers[size_t(l)];
        float *k_ptr = q_ptr + size_t(q_heads * hd);
        const float *v_ptr = k_ptr + size_t(kv_heads * hd);
        if (norm_q) {
            for (int qh = 0; qh < q_heads; ++qh) {
                float *qh_vec = q_ptr + size_t(qh * hd);
                rmsnorm_and_rope_vec(qh_vec, qh_vec, ly.self_qn.data(), c_tab, s_tab, hd, eps);
            }
        }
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
        if (gqa_group == 2 && (q_heads % 2) == 0) {
            const size_t pair_stride = align_up_32(size_t(seq_len));
            float *s0 = scores_buf;
            float *s1 = scores_buf + pair_stride;
            for (int kh = 0; kh < kv_heads; ++kh) {
                const int qh = 2 * kh;
                const size_t kv_off = (size_t(l) * size_t(kv_heads) + size_t(kh)) * size_t(max_pos) * size_t(hd);
                const float *q0 = q_ptr + size_t(qh * hd);
                const float *q1 = q0 + hd;
                attn_scores_gqa2_neon(q0, q1, sc.self_k.data() + kv_off, seq_len, hd, inv_sqrt_hd, s0, s1);
                if (!softmax_inplace(s0, seq_len) || !softmax_inplace(s1, seq_len))
                    throw std::runtime_error("cohere: non-finite self-attention scores");
                float *o0 = attn_out + size_t(qh * hd);
                float *o1 = o0 + hd;
                weighted_sum_gqa2_neon(s0, s1, sc.self_v.data() + kv_off, seq_len, hd, o0, o1);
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
            if (q_heads == 8) {
                const float *s0 = scores_buf + 0u * score_stride, *s1 = scores_buf + 1u * score_stride;
                const float *s2 = scores_buf + 2u * score_stride, *s3 = scores_buf + 3u * score_stride;
                const float *s4 = scores_buf + 4u * score_stride, *s5 = scores_buf + 5u * score_stride;
                const float *s6 = scores_buf + 6u * score_stride, *s7 = scores_buf + 7u * score_stride;
                const float32x4_t vinv = vdupq_n_f32(inv_qh);
                int t = 0;
                for (; t + 4 <= valid_t; t += 4) {
                    const float32x4_t sum0 = vaddq_f32(vaddq_f32(vld1q_f32(s0 + t), vld1q_f32(s1 + t)),
                                                       vaddq_f32(vld1q_f32(s2 + t), vld1q_f32(s3 + t)));
                    const float32x4_t sum1 = vaddq_f32(vaddq_f32(vld1q_f32(s4 + t), vld1q_f32(s5 + t)),
                                                       vaddq_f32(vld1q_f32(s6 + t), vld1q_f32(s7 + t)));
                    vst1q_f32(align_dst + t, vfmaq_f32(vld1q_f32(align_dst + t), vaddq_f32(sum0, sum1), vinv));
                }
                for (; t < valid_t; ++t) {
                    align_dst[t] += (s0[t] + s1[t] + s2[t] + s3[t] + s4[t] + s5[t] + s6[t] + s7[t]) * inv_qh;
                }
            } else {
                for (int qh = 0; qh < q_heads; ++qh) {
                    const float *h_scores = scores_buf + size_t(qh) * score_stride;
                    for (int t = 0; t < valid_t; ++t)
                        align_dst[size_t(t)] += h_scores[t] * inv_qh;
                }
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
    bool commit_step(float *logits_row, const float *norm_row, const LogitSummary *precomputed = nullptr) {
        LogitSummary ls{};
        if (precomputed) {
            ls = *precomputed;
            if (!ls.valid || !std::isfinite(ls.best_logit))
                throw std::runtime_error("cohere: non-finite decoder logits");
            assert(ls.best_id >= 0 && ls.z_sum >= 1.0);
            if (ls.best_id < 0 || !(ls.z_sum >= 1.0))
                throw std::runtime_error("cohere: invalid logit summary");
        } else {
            for (size_t i = 0; i < dec.special_embeds.ids.size(); ++i) {
                const int tid = int(dec.special_embeds.ids[i]);
                if (tid < n_vocab && std::isfinite(logits_row[size_t(tid)])) {
                    logits_row[size_t(tid)] =
                        dot_neon(norm_row, dec.special_embeds.vecs.data() + i * size_t(d_dec), d_dec);
                }
            }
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

        sc.gen_ids.push_back(ls.best_id);
        sc.gen_probs.push_back(std::clamp(p1, 0.f, 1.f));
        sc.gen_margins.push_back(std::clamp(p1 - p2, 0.f, 1.f));
        sc.history.push_back(ls.best_id);
        return trim_repetition_loop();
    }

    // Unified causal transformer forward + greedy verification for both multi-token prefill/draft spans and 1-token steps.
    bool step_span(int base_pos, int span_len, int out_offset, const int *draft_ids, int draft_len) {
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
            const size_t sa_score_slots = (gqa_group == 2 && (q_heads % 2) == 0) ? 2u : 1u;
            const size_t prompt_x_elems = size_t(prompt_len) * size_t(d_dec);
            const size_t prompt_kv_head_elems = size_t(prompt_len) * size_t(hd);
            const size_t prompt_kv_elems = size_t(kv_heads) * prompt_kv_head_elems;
            const bool can_cache_l0_prompt =
                (l == 0 && base_pos == 0 && post_off == 0 && prompt_ids != nullptr && prompt_len == 6 &&
                 span_len >= prompt_len);
            const bool hit_l0_prompt =
                can_cache_l0_prompt && sc.has_cached_l0_prompt && sc.cached_l0_prompt_owner == &dec &&
                sc.cached_l0_prompt_ids == *prompt_ids && sc.l0_prompt_x.size() >= prompt_x_elems &&
                sc.l0_prompt_k.size() >= prompt_kv_elems && sc.l0_prompt_v.size() >= prompt_kv_elems;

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
                    for (int i = 0; i < tail_cnt; ++i) {
                        const float *c_tab = nullptr, *s_tab = nullptr;
                        rope_for(prompt_len + i, c_tab, s_tab);
                        apply_qk_rope_and_cache(0, prompt_len + i, work + size_t(i) * size_t(qkv_dim),
                                                /*norm_q=*/true, c_tab, s_tab);
                    }
                    const bool par_sa =
                        (tail_cnt >= 4 && team.lanes() > 1 && sa_score_slots * align_up_32(size_t(max_pos)) <= 2048u);
                    parallel_for_checked(team, tail_cnt, par_sa, "cohere: non-finite self-attention scores",
                                         [&](int row_i) {
                                             alignas(128) std::array<float, 2048> local_sa_scores;
                                             const int pos = prompt_len + row_i;
                                             float *attn_out = sc.attn_cat.data() + size_t(row_i) * size_t(d_dec);
                                             run_self_attn(0, pos + 1, work + size_t(row_i) * size_t(qkv_dim), attn_out,
                                                           par_sa ? local_sa_scores.data() : sc.scores.data());
                                             (void)simd::quantize_vec_b64(
                                                 attn_out, sc.q_buf.data() + size_t(row_i) * size_t(d_dec),
                                                 sc.pf_s.data() + size_t(row_i) * dec_blocks,
                                                 sc.pf_b8.data() + size_t(row_i) * dec_blocks, size_t(d_dec));
                                         });
                    linear_b64(ly.self_o, sc.q_buf.data(), sc.pf_s.data(), sc.pf_b8.data(), tail_cnt, work);
                    add_inplace_neon(x_tail, work, size_t(tail_cnt) * size_t(d_dec));
                }
            } else {
                if (!self_norm_ready)
                    quantize_norm_rows_b64(sc.pf_x.data(), ly.self_norm.data(), span_len);
                self_norm_ready = false;
                linear_b64(ly.self_qkv, sc.q_buf.data(), sc.pf_s.data(), sc.pf_b8.data(), span_len, work);
                for (int i = 0; i < span_len; ++i) {
                    const float *c_tab = nullptr, *s_tab = nullptr;
                    rope_for(base_pos + i, c_tab, s_tab);
                    apply_qk_rope_and_cache(l, base_pos + i, work + size_t(i) * size_t(qkv_dim),
                                            /*norm_q=*/i >= post_off, c_tab, s_tab);
                }
                const bool par_sa =
                    (post_cnt >= 4 && team.lanes() > 1 && sa_score_slots * align_up_32(size_t(max_pos)) <= 2048u);
                parallel_for_checked(team, post_cnt, par_sa, "cohere: non-finite self-attention scores", [&](int row_i) {
                    alignas(128) std::array<float, 2048> local_sa_scores;
                    const int pos = base_pos + post_off + row_i;
                    float *attn_out = sc.attn_cat.data() + size_t(row_i) * size_t(d_dec);
                    run_self_attn(l, pos + 1, work + size_t(post_off + row_i) * size_t(qkv_dim), attn_out,
                                  par_sa ? local_sa_scores.data() : sc.scores.data());
                    (void)simd::quantize_vec_b64(attn_out, sc.q_buf.data() + size_t(row_i) * size_t(d_dec),
                                                 sc.pf_s.data() + size_t(row_i) * dec_blocks,
                                                 sc.pf_b8.data() + size_t(row_i) * dec_blocks, size_t(d_dec));
                });
                linear_b64(ly.self_o, sc.q_buf.data(), sc.pf_s.data(), sc.pf_b8.data(), post_cnt, work);
                if (can_cache_l0_prompt) {
                    add_inplace_neon(x_post, work, size_t(post_cnt) * size_t(d_dec));
                    sc.has_cached_l0_prompt = false;
                    std::copy_n(sc.pf_x.data(), prompt_x_elems, sc.l0_prompt_x.data());
                    for (int kh = 0; kh < kv_heads; ++kh) {
                        const size_t cache_off = size_t(kh) * size_t(max_pos) * size_t(hd);
                        const size_t dst_off = size_t(kh) * prompt_kv_head_elems;
                        std::copy_n(sc.self_k.data() + cache_off, prompt_kv_head_elems, sc.l0_prompt_k.data() + dst_off);
                        std::copy_n(sc.self_v.data() + cache_off, prompt_kv_head_elems, sc.l0_prompt_v.data() + dst_off);
                    }
                    sc.cached_l0_prompt_owner = &dec;
                    sc.cached_l0_prompt_ids = *prompt_ids;
                    sc.has_cached_l0_prompt = true;
                } else {
                    add_quantize_norm_rows_b64(x_post, work, ly.cross_norm.data(), post_cnt);
                    cross_norm_ready = true;
                }
            }

            // b) Cross-attention over active post_cnt tail (leaves sc.attn_cat populated with cross-attn output).
            if (!cross_norm_ready)
                quantize_norm_rows_b64(x_post, ly.cross_norm.data(), post_cnt);
            linear_b64(ly.cross_q, sc.q_buf.data(), sc.pf_s.data(), sc.pf_b8.data(), post_cnt, work);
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
                    run_cross_attn_with_buf(l, align_dst, work + size_t(row_i) * size_t(cq_dim), ly.cross_qn.data(),
                                            attn_out, s_buf, s_stride, par_ca_heads);
                    (void)simd::quantize_vec_b64(attn_out, sc.q_buf.data() + size_t(row_i) * size_t(cq_dim),
                                                 sc.pf_s.data() + size_t(row_i) * cq_blocks,
                                                 sc.pf_b8.data() + size_t(row_i) * cq_blocks, size_t(cq_dim));
                });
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

        for (int v = 0; v < verif_len; ++v) {
            LogitSummary merged{};
            for (size_t t_i = 0; t_i < n_logit_tiles; ++t_i)
                merged = merge_logit_summary(merged, sc.logit_tiles[t_i * size_t(verif_len) + size_t(v)]);
            if (commit_step(sc.logits.data() + size_t(v) * size_t(n_vocab), work + size_t(v) * size_t(d_dec), &merged))
                return true;
            if (v < draft_len) {
                if (sc.gen_ids.back() != draft_ids[v])
                    return false;
                ++sc.draft_accepted;
            }
        }
        return false;
    }

    // Groups decoded UTF-8 token bytes into whitespace-delimited words, tracking last lexical step separately
    // so trailing sentence punctuation cross-attention never drags final-word end_sample into trailing silence.
    std::vector<RawWord> group_words() const {
        std::vector<RawWord> raw_words;
        RawWord cur{};
        bool in_word = false;
        const auto flush = [&]() {
            if (in_word && !cur.text.empty()) {
                if (cur.n_toks == 0 && cur.punct_n_toks > 0) {
                    cur.log_prob_sum = cur.punct_log_prob_sum;
                    cur.n_toks = cur.punct_n_toks;
                    cur.min_margin = cur.punct_min_margin;
                }
                raw_words.push_back(std::move(cur));
            }
            cur = RawWord{};
            in_word = false;
        };

        for (size_t step = 0; step < sc.gen_ids.size(); ++step) {
            const int gid = sc.gen_ids[step];
            if (gid < 0 || gid >= n_vocab || dec.vocab.is_special[size_t(gid)])
                continue;
            const float gprob = sc.gen_probs[step];
            const float gmargin = sc.gen_margins[step];
            const double glp = std::log(double(std::max(gprob, 1e-6f)));
            const std::string_view bytes = dec.vocab.decoded_bytes[size_t(gid)];
            bool lex_recorded = false;
            bool punct_recorded = false;
            for (size_t bi = 0; bi < bytes.size();) {
                if (is_word_space_byte(bytes[bi])) {
                    flush();
                    ++bi;
                    continue;
                }
                size_t bj = bi + 1;
                while (bj < bytes.size() && !is_word_space_byte(bytes[bj]))
                    ++bj;
                const std::string_view slice(bytes.data() + bi, bj - bi);
                if (!in_word) {
                    in_word = true;
                    cur.onset_step = int(step);
                }
                cur.last_step = int(step);
                const bool is_punct = is_punct_only_slice(slice);
                if (!is_punct) {
                    cur.last_lexical_step = int(step);
                    cur.lexical_toks += 1;
                }
                cur.text.append(slice);
                if (is_punct) {
                    if (!punct_recorded) {
                        cur.punct_log_prob_sum += glp;
                        cur.punct_n_toks += 1;
                        cur.punct_min_margin = std::min(cur.punct_min_margin, gmargin);
                        punct_recorded = true;
                    }
                } else if (!lex_recorded) {
                    cur.log_prob_sum += glp;
                    cur.n_toks += 1;
                    cur.min_margin = std::min(cur.min_margin, gmargin);
                    lex_recorded = true;
                }
                bi = bj;
            }
        }
        flush();
        return raw_words;
    }

    // Monotonic Viterbi DP over L2 word-onset cross-attention (excluding trailing silent sink frame valid_t - 1).
    std::vector<Word> align_words_viterbi(const std::vector<RawWord> &raw_words, size_t n_samples) {
        if (raw_words.empty())
            return {};
        const size_t w_cnt = raw_words.size();
        const int f_cap = valid_t > 2 ? (valid_t - 1) : valid_t;
        sc.dp.assign(w_cnt * size_t(f_cap), -1e30);
        sc.back.assign(w_cnt * size_t(f_cap), 0);

        const auto onset_at = [&](size_t wi, int f) noexcept -> float {
            const int st_idx = raw_words[wi].onset_step;
            if (st_idx < 0 || size_t(st_idx) >= sc.gen_ids.size() || f < 0 || f >= valid_t)
                return 0.f;
            return sc.token_attn[size_t(st_idx) * size_t(valid_t) + size_t(f)];
        };

        for (int f = 0; f < f_cap; ++f)
            sc.dp[size_t(f)] = std::log(double(std::max(onset_at(0, f), 1e-9f)));
        for (size_t wi = 1; wi < w_cnt; ++wi) {
            double best_prev = -1e30;
            int best_prev_f = 0;
            for (int f = 0; f < f_cap; ++f) {
                const double prev_v = sc.dp[(wi - 1) * size_t(f_cap) + size_t(f)];
                if (prev_v > best_prev) {
                    best_prev = prev_v;
                    best_prev_f = f;
                }
                sc.dp[wi * size_t(f_cap) + size_t(f)] = best_prev + std::log(double(std::max(onset_at(wi, f), 1e-9f)));
                sc.back[wi * size_t(f_cap) + size_t(f)] = best_prev_f;
            }
        }

        sc.onset_f.assign(w_cnt, 0);
        int best_last_f = 0;
        double best_last_v = sc.dp[(w_cnt - 1) * size_t(f_cap)];
        for (int f = 1; f < f_cap; ++f) {
            const double v = sc.dp[(w_cnt - 1) * size_t(f_cap) + size_t(f)];
            if (v > best_last_v) {
                best_last_v = v;
                best_last_f = f;
            }
        }
        sc.onset_f[w_cnt - 1] = best_last_f;
        for (size_t wi = w_cnt - 1; wi > 0; --wi)
            sc.onset_f[wi - 1] = sc.back[wi * size_t(f_cap) + size_t(sc.onset_f[wi])];

        // Re-anchor word 0 off frame-0 softmax sink when attention has a clear isolated peak at f >= 2.
        if (sc.onset_f[0] == 0 && f_cap >= 4) {
            const int hi_f = w_cnt > 1 ? std::max(1, sc.onset_f[1]) : (f_cap - 1);
            int peak_f = 1;
            float peak_a = onset_at(0, 1);
            for (int f = 2; f <= hi_f && f < f_cap; ++f) {
                const float a = onset_at(0, f);
                if (a > peak_a) {
                    peak_a = a;
                    peak_f = f;
                }
            }
            if (peak_f >= 2 && peak_a >= 0.05f) {
                float gap_max = 0.f;
                for (int f = 1; f < peak_f; ++f)
                    gap_max = std::max(gap_max, onset_at(0, f));
                if (gap_max < 0.02f && gap_max < 0.25f * peak_a)
                    sc.onset_f[0] = peak_f;
            }
        }

        // Accumulate per-encoder-frame max L2 cross-attention coverage across all lexical generated steps.
        sc.frame_attn.assign(size_t(valid_t), 0.f);
        for (size_t step = 0; step < sc.gen_ids.size(); ++step) {
            const int gid = sc.gen_ids[step];
            if (gid < 0 || gid >= n_vocab || dec.vocab.is_special[size_t(gid)])
                continue;
            const std::string_view bytes = dec.vocab.decoded_bytes[size_t(gid)];
            if (is_punct_only_slice(bytes))
                continue;
            const float *attn = sc.token_attn.data() + step * size_t(valid_t);
            for (int t = 0; t < valid_t; ++t)
                sc.frame_attn[size_t(t)] = std::max(sc.frame_attn[size_t(t)], attn[t]);
        }

        std::vector<Word> words;
        words.reserve(w_cnt);
        const bool cap_short_bos_conf =
            w_cnt <= 2 && !sc.gen_probs.empty() && sc.gen_probs[0] < 0.65f && raw_words[0].onset_step == 0;
        for (size_t wi = 0; wi < w_cnt; ++wi) {
            const auto &rw = raw_words[wi];
            float conf = rw.n_toks > 0 ? float(std::exp(rw.log_prob_sum / double(rw.n_toks))) : 1.f;
            // By the probability chain rule P(w_0, w_1 | E) = P(w_0 | E) P(w_1 | w_0, E) <= P(w_0 | E):
            // prevent LM-completed continuations ("you." at 0.998 after "Thank" at 0.25) from inflating BOS confidence.
            if (cap_short_bos_conf)
                conf = std::min(conf, sc.gen_probs[0]);
            const size_t start_s = std::min(n_samples, size_t(std::max(0, sc.onset_f[wi])) * frame_samples);
            size_t end_s = n_samples;
            if (wi + 1 < w_cnt) {
                const size_t next_s =
                    std::min(n_samples, size_t(std::max(sc.onset_f[wi], sc.onset_f[wi + 1])) * frame_samples);
                end_s = std::max(std::min(n_samples, start_s + frame_samples / 2), next_s);
            } else {
                int peak_f = std::max(0, sc.onset_f[wi]);
                const int end_step = rw.last_lexical_step >= 0 ? rw.last_lexical_step : rw.last_step;
                if (end_step >= 0 && size_t(end_step) < sc.gen_ids.size() && peak_f < f_cap) {
                    const float *attn = sc.token_attn.data() + size_t(end_step) * size_t(valid_t);
                    float best_a = attn[size_t(peak_f)];
                    for (int f = peak_f + 1; f < f_cap; ++f) {
                        if (attn[size_t(f)] > best_a) {
                            best_a = attn[size_t(f)];
                            peak_f = f;
                        }
                    }
                }
                const size_t peak_end = std::min(n_samples, size_t(peak_f + 2) * frame_samples);
                const size_t n_lex = rw.lexical_toks > 0 ? rw.lexical_toks : rw.n_toks;
                const size_t span_frames = std::max<size_t>(2, std::min<size_t>(6, n_lex + 1));
                const size_t fallback_end = std::min(n_samples, start_s + span_frames * frame_samples);
                end_s = std::max({peak_end, fallback_end, std::min(n_samples, start_s + frame_samples / 2)});
            }
            words.push_back(
                Word{rw.text, start_s, end_s, std::clamp(conf, 0.f, 1.f), std::clamp(rw.min_margin, 0.f, 1.f)});
        }
        return words;
    }
};


} // namespace

// --- Public Method & Loader Implementations ---

size_t CohereMelScratch::capacity_bytes() const noexcept {
    return vec_capacity_bytes(padded) + vec_capacity_bytes(mel_mf) + vec_capacity_bytes(mel) +
           vec_capacity_bytes(prev_samples);
}

void CohereMelScratch::trim() noexcept {
    release_vector(padded);
    release_vector(mel_mf);
    release_vector(mel);
    release_vector(prev_samples);
    prev_fb = nullptr;
    prev_hann = nullptr;
    prev_len = 0;
    cached_frames = 0;
    last_prefix_same = 0;
}

size_t CohereSubsampling::Scratch::capacity_bytes() const noexcept {
    return vec_capacity_bytes(a) + vec_capacity_bytes(block) + vec_capacity_bytes(planar);
}

void CohereSubsampling::Scratch::trim() noexcept {
    release_vector(a);
    release_vector(block);
    release_vector(planar);
}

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
    has_cached_l0_prompt = false;
    hotword_hits = 0;
    draft_offered = 0;
    draft_accepted = 0;
    draft_accept_ema = 1.0f;
    decoder_steps = 0;
    cross_kv_reuses = 0;
    l0_prompt_reuses = 0;
}


CohereMelFrontend::CohereMelFrontend(std::vector<float> fb, const std::vector<float> &win400)
    : filterbank_(std::move(fb)),
      hann512_(size_t(n_fft), 0.f),
      fft_setup_(std::make_shared<dsp::FftSetup512>()),
      stft_lanes_(std::min<size_t>(simd::perf_lanes(), dsp::max_stem_lanes)) {
    if (filterbank_.size() != size_t(mels) * size_t(bins) || win400.size() != size_t(win_length))
        throw std::invalid_argument("cohere: invalid mel filterbank or 400-sample Hann window");
    const size_t pad_left = size_t(n_fft - win_length) / 2; // 56
    std::copy(win400.begin(), win400.end(), hann512_.begin() + std::ptrdiff_t(pad_left));
    cache_key_ = dsp::make_mel_cache_key(filterbank_.data(), hann512_.data(), kCohereMelSpec);
    band_spans_ = dsp::compute_mel_band_spans(filterbank_.data(), /*require_nonneg=*/true);
}

const std::vector<float> &CohereMelFrontend::compute(const float *samples, int n, int &out_frames,
                                                     CohereMelScratch &sc) const {
    if (filterbank_.size() != size_t(mels) * size_t(bins) || hann512_.size() != size_t(n_fft) || !fft_setup_)
        throw std::invalid_argument("cohere: mel frontend uninitialized");
    if (!samples || n < 2 * hop) {
        out_frames = 0;
        sc.last_prefix_same = 0;
        sc.mel.clear();
        return sc.mel;
    }
    out_frames = n / hop;
    return dsp::compute_log_mel_512(samples, n, out_frames, filterbank_.data(), hann512_.data(), kCohereMelSpec, sc,
                                    fft_setup_->setup, stft_lanes_, &cache_key_, band_spans_.data());
}

size_t CohereSubsampling::heap_weight_bytes() const noexcept {
    size_t total = (c0_wb.size() + dw1_w.size() + dw1_b.size() + pw1_w.size() + pw1_b.size() + dw2_w.size() +
                    dw2_b.size() + pw2_w.size() + pw2_b.size() + out_w.size() + out_b.size()) *
                   sizeof(float);
    total += out_w_f16.size() * sizeof(float16_t);
    return total;
}

// Receptive-field law across Conv0(3x3,s2,p1) -> DW1(3x3,s2,p1) -> PW1(1x1) -> DW2(3x3,s2,p1) -> PW2(1x1) -> Linear:
// output column t in [0, h3) depends solely on mel frames [max(0, 8*t - 7), min(frames - 1, 8*t + 7)]
// (M_max(t) = 8*t + 7; interior to a prefix of F_prev mel frames iff 8*t + 7 < F_prev). Incremental cross-tick
// subsampler column reuse across growing windows (F_curr > F_prev) is intentionally omitted because
// CohereMelFrontend::compute applies utterance-wide Bessel standardization (L_{f,m} - mu_m(F)) / (sigma_m(F) + eps),
// mutating every prefix mel frame when F changes (and SiLU + conv biases are not affine-equivariant).
const std::vector<float> &CohereSubsampling::run(const float *mel, int frames, Scratch &sc, int &out_t,
                                                 simd::LaneTeam *team) const {
    if (frames <= 0 || !mel) {
        out_t = 0;
        sc.planar.clear();
        return sc.planar;
    }
    const int h1 = (frames + 1) / 2, w1 = mels / 2; // 64
    const int h2 = (h1 + 1) / 2, w2 = w1 / 2;       // 32
    const int h3 = (h2 + 1) / 2, w3 = w2 / 2;       // 16
    const int hw3 = h3 * w3;

    const size_t base_lanes =
        std::min<size_t>(this->stem_lanes > 0 ? this->stem_lanes : simd::perf_lanes(), dsp::max_stem_lanes);
    const size_t eff_lanes = (team && team->lanes() > 1) ? std::min(base_lanes, team->lanes()) : size_t(1);

    // Pre-size sc.a so tiled x2 [256*max_tile_hw2] and final feat [4096*h3] alias (disjoint phases) ahead of x5
    // [256*hw3]: 3.50 MiB at h3=112 (aliased with decoder FP16 self_k 1.77 MiB via SharedScratchVec).
    // sc.block holds only transient single-stage per-lane tiles: 2.26 MiB at h3=112 (aliased with FP16 self_v 1.77 MiB).
    out_t = h3;
    const size_t t_len = size_t(out_t);
    const int max_tile_h2 = std::min(h2, 2 * sub_tile_h3 + 1);
    const int max_tile_h1 = std::min(h1, 2 * max_tile_h2 + 1);
    const size_t max_tile_hw2 = size_t(max_tile_h2) * size_t(w2);
    const size_t max_tile_hw1 = size_t(max_tile_h1) * size_t(w1);
    const size_t x2_or_feat = align_up_32(std::max(size_t(sub_channels) * max_tile_hw2, size_t(feat_dim) * t_len));
    const size_t x5_floats = align_up_32(size_t(sub_channels) * size_t(hw3));
    float *sc_a = dsp::reset_buf(sc.a, x2_or_feat + x5_floats);
    float *x2_tile = sc_a;
    float *x5 = sc_a + x2_or_feat;

    const size_t conv0_need =
        align_up_32(size_t(dsp::conv0_taps) * max_tile_hw1) + eff_lanes * align_up_32(size_t(conv0_block) * max_tile_hw1);
    const size_t pw1_need = eff_lanes * align_up_32(size_t(conv0_block) * max_tile_hw2);
    const size_t pw2_need = eff_lanes * align_up_32(size_t(conv0_block) * size_t(hw3));
    constexpr int out_row_tile = 16;
    const size_t out_lane_stride = align_up_32(size_t(out_row_tile) * size_t(feat_dim));
    float *blk = dsp::reset_buf(sc.block, std::max({conv0_need, pw1_need, pw2_need, eff_lanes * out_lane_stride}));

    const size_t n_cblk = size_t(sub_channels / conv0_block);

    // 1. Fuse Conv0 + DW1 + PW1 + DW2 over h3 height tiles (tile_h3 = 16, conv0_block = 16) via work-stealing
    // LaneTeam (0 GCD wakes, straggler-free across M-series clusters and iOS P+E cores).
    for (int h3_0 = 0; h3_0 < h3; h3_0 += sub_tile_h3) {
        const int h3_1 = std::min(h3, h3_0 + sub_tile_h3);
        const int t_h3 = h3_1 - h3_0;
        const int ih2_lo = std::max(0, 2 * h3_0 - 1);
        const int ih2_hi = std::min(h2, 2 * h3_1);
        const int t_h2 = ih2_hi - ih2_lo;
        const int t_hw2 = t_h2 * w2;
        const int ih1_lo = std::max(0, 2 * ih2_lo - 1);
        const int ih1_hi = std::min(h1, 2 * ih2_hi);
        const int t_h1 = ih1_hi - ih1_lo;
        const int t_hw1 = t_h1 * w1;

        const size_t x1_lane_stride = align_up_32(size_t(conv0_block) * size_t(t_hw1));
        const size_t x3_lane_stride = align_up_32(size_t(conv0_block) * size_t(t_hw2));
        float *col = blk;
        float *x1_lanes = blk + align_up_32(size_t(dsp::conv0_taps) * size_t(t_hw1));

        dsp::im2col_3x3_s2_mel(mel, frames, w1, ih1_lo, t_h1, col);
        parallel_stem_steal(eff_lanes, n_cblk, team, [&](size_t lane, size_t bi) {
            const int c = int(bi) * conv0_block;
            float *x1 = x1_lanes + lane * x1_lane_stride;
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, conv0_block, t_hw1, dsp::conv0_taps, 1.f,
                        c0_wb.data() + size_t(c) * dsp::conv0_taps, dsp::conv0_taps, col, t_hw1, 0.f, x1, t_hw1);
            silu_fast_inplace(x1, size_t(conv0_block) * size_t(t_hw1));
            dsp::depthwise_3x3_s2_tile<dsp::DwInputAct::none>(
                x1, conv0_block, t_h1, w1, h1, ih1_lo, ih2_lo, t_h2, t_h2, dw1_w.data() + size_t(c) * 9,
                dw1_b.data() + c, nullptr, x2_tile + size_t(c) * size_t(t_hw2), ih2_lo);
        });

        parallel_stem_steal(eff_lanes, n_cblk, team, [&](size_t lane, size_t bi) {
            const int c = int(bi) * conv0_block;
            float *x3 = blk + lane * x3_lane_stride;
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, conv0_block, t_hw2, sub_channels, 1.f,
                        pw1_w.data() + size_t(c) * size_t(sub_channels), sub_channels, x2_tile, t_hw2, 0.f, x3,
                        t_hw2);
            for (int k = 0; k < conv0_block; ++k)
                silu_add_bias_inplace(x3 + size_t(k) * size_t(t_hw2), size_t(t_hw2), pw1_b[size_t(c + k)]);
            dsp::depthwise_3x3_s2_tile<dsp::DwInputAct::none>(
                x3, conv0_block, t_h2, w2, h2, ih2_lo, h3_0, t_h3, h3, dw2_w.data() + size_t(c) * 9,
                dw2_b.data() + c, nullptr, x5 + size_t(c) * size_t(hw3), 0);
        });
    }

    // 2. Fused PW2 (1x1 + bias + fast NEON SiLU) + repack [256][h3][16] -> feat [4096][h3] reusing dead x2_tile region.
    float *feat = sc_a;
    const size_t pw2_lane_stride = align_up_32(size_t(conv0_block) * size_t(hw3));
    parallel_stem_steal(eff_lanes, n_cblk, team, [&](size_t lane, size_t bi) {
        const int c = int(bi) * conv0_block;
        float *x6 = blk + lane * pw2_lane_stride;
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, conv0_block, hw3, sub_channels, 1.f,
                    pw2_w.data() + size_t(c) * size_t(sub_channels), sub_channels, x5, hw3, 0.f, x6, hw3);
        for (int k = 0; k < conv0_block; ++k) {
            float *src = x6 + size_t(k) * size_t(hw3);
            silu_add_bias_inplace(src, size_t(hw3), pw2_b[size_t(c + k)]);
            vDSP_mtrans(src, 1, feat + size_t((c + k) * sub_freq) * t_len, 1, size_t(sub_freq), t_len);
        }
    });

    // 3. Final linear projection planar = out_w * feat + out_b (widening 16-row L2-hot FP16 tiles on the fly).
    sc.planar.resize(size_t(enc_hidden) * t_len);
    const auto add_out_bias = [&](int r0, int r_cnt) {
        for (int k = 0; k < r_cnt; ++k) {
            float *row = sc.planar.data() + size_t(r0 + k) * t_len;
            vDSP_vsadd(row, 1, out_b.data() + r0 + k, row, 1, t_len);
        }
    };
    if (const float16_t *w_f16 = out_weights_f16()) {
        const size_t n_oblk = size_t((enc_hidden + out_row_tile - 1) / out_row_tile);
        parallel_stem_steal(eff_lanes, n_oblk, team, [&](size_t lane, size_t oi) {
            const int r0 = int(oi) * out_row_tile;
            const int r_cnt = std::min(out_row_tile, enc_hidden - r0);
            float *w_tile = blk + lane * out_lane_stride;
            ane_io::f16_to_f32(w_f16 + size_t(r0) * size_t(feat_dim), w_tile, size_t(r_cnt) * size_t(feat_dim));
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, r_cnt, out_t, feat_dim, 1.f, w_tile, feat_dim,
                        feat, out_t, 0.f, sc.planar.data() + size_t(r0) * t_len, out_t);
            add_out_bias(r0, r_cnt);
        });
    } else {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, enc_hidden, out_t, feat_dim, 1.f, out_w.data(), feat_dim,
                    feat, out_t, 0.f, sc.planar.data(), out_t);
        add_out_bias(0, enc_hidden);
    }
    return sc.planar;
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

std::vector<Word> CohereDecoder::decode(const float *enc_row, int valid_t, size_t n_samples, Language language,
                                        bool clean_mode, size_t lanes, Scratch &sc, const int *draft_ids,
                                        size_t draft_count, size_t active_samples,
                                        const CohereHotwordTrie *hotwords, uint64_t enc_epoch) const {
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

    int draft_len = 0;
    if (draft_ids && draft_count > 0 && max_draft_cap > 0) {
        const int base_allowed = std::min(max_draft_cap, std::max(12, valid_t));
        const int req_draft = int(std::min<size_t>(draft_count, size_t(base_allowed)));
        draft_len = reuse_cross_kv ? req_draft : adaptive_draft_cap(sc.draft_accept_ema, req_draft);
        for (int i = 0; i < draft_len; ++i) {
            const int tid = draft_ids[i];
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
                          &prompt);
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
    float *pf_dst = sc.pf_x.data();
    for (const int tok : prompt) {
        sc.history.push_back(tok);
        lookup_embedding(tok, pf_dst);
        pf_dst += session.d_dec;
    }
    for (int d = 0; d < draft_len; ++d, pf_dst += session.d_dec)
        lookup_embedding(draft_ids[d], pf_dst);

    bool done = session.step_span(/*base_pos=*/0, /*span_len=*/prompt_len + draft_len, /*out_offset=*/prompt_len - 1,
                                  draft_ids, draft_len);

    // 3. Single-token autoregressive continuation until EOS, nospeech, repetition trim, or max_pos saturation.
    while (!done && int(sc.history.size()) < session.max_pos) {
        const int pos = int(sc.history.size()) - 1;
        lookup_embedding(sc.history.back(), sc.pf_x.data());
        done = session.step_span(/*base_pos=*/pos, /*span_len=*/1, /*out_offset=*/0, nullptr, 0);
    }
    if (!done && int(sc.history.size()) >= session.max_pos) {
        std::fprintf(stderr, "ane-dictate: cohere decoder truncated at max_gen=%d (valid_t=%d, tok_per_frame_cap=%d)\n",
                     max_gen, valid_t, tok_per_frame_cap);
    }

    sc.draft_accepted = std::min({sc.draft_accepted, sc.draft_offered, sc.gen_ids.size()});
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
    sc.hotword_hits =
        (hotwords && hotwords->has_trie()) ? hotwords->count_matches(sc.gen_ids.data(), sc.gen_ids.size()) : 0;

    // 4. Subword-to-word grouping & monotonic Viterbi onset alignment.
    return session.align_words_viterbi(session.group_words(), n_samples);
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
    active_languages_ = mask.empty() ? LanguageMask::all_supported() : mask;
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

Language CohereBackend::resolve_language(Language language) const noexcept {
    if (language == Language::detect) {
        if (const auto single = active_languages_.single_language())
            return *single;
    }
    return language;
}

std::vector<Word> CohereBackend::decode_encoded_piece(const float *enc_out, int valid_t, size_t n_samples,
                                                      Language language, const int *draft_ids, size_t draft_count,
                                                      size_t active_samples, uint64_t enc_epoch) {
    if (valid_t <= 0 || !enc_out)
        return {};
    const Language eff_lang = resolve_language(language);
    const auto t_dec0 = Clock::now();
    std::vector<Word> words =
        decoder_.decode(enc_out, valid_t, n_samples, eff_lang, clean_mode_, lanes_, dec_scratch_, draft_ids,
                        draft_count, active_samples, hotwords_.empty() ? nullptr : &hotwords_, enc_epoch);
    const size_t rep_hits = hotwords_.apply_replacements(words);
    timing_.hotword_hits += dec_scratch_.hotword_hits + rep_hits;
    timing_.draft_offered += dec_scratch_.draft_offered;
    timing_.draft_accepted += dec_scratch_.draft_accepted;
    timing_.generated_tokens += dec_scratch_.gen_ids.size();
    timing_.decoder_steps += dec_scratch_.decoder_steps;
    timing_.cross_kv_reuses += dec_scratch_.cross_kv_reuses;
    timing_.l0_prompt_reuses += dec_scratch_.l0_prompt_reuses;
    timing_.decoder_ms += ms_since(t_dec0);
    return words;
}

namespace {
struct VoicedHole {
    int t_lo = 0;
    int t_hi = 0;
    bool is_head = false;
    bool is_tail = false;
};

constexpr float kHoleRobustAttnThreshold = 0.035f;
constexpr float kSolidAttnThreshold = 0.05f;
constexpr int kMinHoleFrames = 9;    // >= 0.72 s raw low-attention run
constexpr int kMinVoicedSpan = 7;    // >= 0.56 s trimmed voiced span
constexpr int kMinVoicedFrames = 5;  // >= 0.40 s active voiced frames

size_t collect_uncovered_voiced_holes(const float *samples, size_t eff_n, int valid_t,
                                      const std::vector<float> &frame_attn, std::array<VoicedHole, 4> &out_holes) {
    if (!samples || valid_t < kMinHoleFrames + 2 || eff_n < size_t(audio::sample_rate) ||
        frame_attn.size() != size_t(valid_t)) {
        return 0;
    }
    std::array<uint8_t, bucket_large> stack_voiced{};
    std::vector<uint8_t> heap_voiced;
    uint8_t *voiced = stack_voiced.data();
    std::array<float, bucket_large> stack_robust{};
    std::vector<float> heap_robust;
    float *robust_attn = stack_robust.data();
    if (size_t(valid_t) > stack_voiced.size()) {
        heap_voiced.resize(size_t(valid_t), 0);
        voiced = heap_voiced.data();
        heap_robust.resize(size_t(valid_t), 0.f);
        robust_attn = heap_robust.data();
    }
    fill_voiced_frames(samples, eff_n, frame_samples, voiced, size_t(valid_t));

    // 7-frame trimmed-mean coverage over interior frames [1, valid_t - 1), dropping the single peak element so
    // isolated 1-frame attention spikes (e.g. BOS bleed or stray consonant peak) never shatter a missed clause.
    const int t_start = 1;
    const int t_end = valid_t - 1;
    for (int t = t_start; t < t_end; ++t) {
        const int w_lo = std::max(t_start, t - 3);
        const int w_hi = std::min(t_end - 1, t + 3);
        float sum = 0.f;
        float max_v = 0.f;
        int cnt = 0;
        for (int w = w_lo; w <= w_hi; ++w) {
            const float v = frame_attn[size_t(w)];
            sum += v;
            if (v > max_v)
                max_v = v;
            ++cnt;
        }
        robust_attn[size_t(t)] = cnt > 1 ? ((sum - max_v) / float(cnt - 1)) : sum;
    }

    std::vector<VoicedHole> all;
    int run_lo = -1;
    for (int t = t_start; t <= t_end; ++t) {
        const bool low = (t < t_end) && robust_attn[size_t(t)] < kHoleRobustAttnThreshold;
        if (low) {
            if (run_lo < 0)
                run_lo = t;
        } else if (run_lo >= 0) {
            const int run_hi = t;
            if (run_hi - run_lo >= kMinHoleFrames) {
                int v_lo = -1;
                int v_hi = -1;
                int v_cnt = 0;
                for (int k = run_lo; k < run_hi; ++k) {
                    if (voiced[size_t(k)] != 0) {
                        if (v_lo < 0)
                            v_lo = k;
                        v_hi = k + 1;
                        ++v_cnt;
                    }
                }
                if (v_cnt >= kMinVoicedFrames && v_hi - v_lo >= kMinVoicedSpan) {
                    bool solid_before = false;
                    for (int k = t_start; k < v_lo; ++k) {
                        if (robust_attn[size_t(k)] >= kSolidAttnThreshold) {
                            solid_before = true;
                            break;
                        }
                    }
                    bool solid_after = false;
                    for (int k = v_hi; k < t_end; ++k) {
                        if (robust_attn[size_t(k)] >= kSolidAttnThreshold) {
                            solid_after = true;
                            break;
                        }
                    }
                    const bool is_head = !solid_before;
                    const bool is_tail = !solid_after;
                    all.push_back(VoicedHole{is_head ? 0 : v_lo, is_tail ? valid_t : v_hi, is_head, is_tail});
                }
            }
            run_lo = -1;
        }
    }
    if (all.empty())
        return 0;
    std::sort(all.begin(), all.end(),
              [](VoicedHole a, VoicedHole b) { return (a.t_hi - a.t_lo) > (b.t_hi - b.t_lo); });
    const size_t keep = std::min<size_t>(std::min<size_t>(all.size(), 2u), out_holes.size());
    for (size_t i = 0; i < keep; ++i)
        out_holes[i] = all[i];
    std::sort(out_holes.begin(), out_holes.begin() + std::ptrdiff_t(keep),
              [](VoicedHole a, VoicedHole b) { return a.t_lo < b.t_lo; });
    return keep;
}

void splice_hole_words(std::vector<Word> &words, std::vector<Word> &&hole_words, size_t slice_start,
                       size_t slice_end, bool is_head, bool is_tail) {
    if (hole_words.empty())
        return;
    for (Word &w : hole_words) {
        if (w.end_sample > 0) {
            w.start_sample += slice_start;
            w.end_sample += slice_start;
        }
    }
    if (words.empty()) {
        words = std::move(hole_words);
        return;
    }

    if (is_head && !is_tail) {
        if (same_word(hole_words.back().text, words.front().text))
            hole_words.pop_back();
        if (hole_words.empty())
            return;
        for (Word &w : words) {
            if (w.start_sample < slice_end) {
                w.start_sample = slice_end;
                if (w.end_sample < w.start_sample)
                    w.end_sample = w.start_sample;
            } else {
                break;
            }
        }
        hole_words.reserve(hole_words.size() + words.size());
        for (Word &w : words)
            hole_words.push_back(std::move(w));
        words = std::move(hole_words);
        return;
    }

    if (is_tail && !is_head) {
        size_t start_idx = 0;
        if (same_word(words.back().text, hole_words.front().text))
            start_idx = 1;
        words.reserve(words.size() + (hole_words.size() - start_idx));
        for (size_t i = start_idx; i < hole_words.size(); ++i)
            words.push_back(std::move(hole_words[i]));
        return;
    }

    if (is_head && is_tail) {
        if (hole_words.size() > words.size())
            words = std::move(hole_words);
        return;
    }

    // Interior hole: never discard existing words whose midpoint lies outside [slice_start, slice_end].
    size_t insert_at = 0;
    while (insert_at < words.size() && (words[insert_at].start_sample + words[insert_at].end_sample) / 2 <= slice_start)
        ++insert_at;
    size_t keep_after = insert_at;
    while (keep_after < words.size() && (words[keep_after].start_sample + words[keep_after].end_sample) / 2 < slice_end)
        ++keep_after;
    size_t start_idx = 0;
    if (insert_at > 0 && same_word(words[insert_at - 1].text, hole_words.front().text))
        start_idx = 1;
    size_t end_idx = hole_words.size();
    if (end_idx > start_idx && keep_after < words.size() &&
        same_word(hole_words[end_idx - 1].text, words[keep_after].text)) {
        --end_idx;
    }
    words.insert(words.begin() + std::ptrdiff_t(insert_at),
                 std::make_move_iterator(hole_words.begin() + std::ptrdiff_t(start_idx)),
                 std::make_move_iterator(hole_words.begin() + std::ptrdiff_t(end_idx)));
}
} // namespace

bool CohereBackend::has_uncovered_voiced_hole(const float *samples, size_t eff_n, int valid_t) const noexcept {
    std::array<VoicedHole, 4> holes{};
    return collect_uncovered_voiced_holes(samples, eff_n, valid_t, dec_scratch_.frame_attn, holes) > 0;
}

bool CohereBackend::recover_uncovered_speech(const float *samples, size_t n, size_t eff_n, int valid_t,
                                             Language language, std::vector<Word> &words) {
    if (!samples || valid_t <= 0)
        return false;
    std::array<VoicedHole, 4> holes{};
    const size_t n_holes = collect_uncovered_voiced_holes(samples, eff_n, valid_t, dec_scratch_.frame_attn, holes);
    if (n_holes == 0)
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

    constexpr size_t kSnap = size_t(audio::sample_rate) * 15 / 100; // +-150 ms
    bool modified_coverage = false;
    for (size_t hi = 0; hi < n_holes; ++hi) {
        const VoicedHole h = holes[hi];
        const size_t raw_lo = size_t(h.t_lo) * frame_samples;
        const size_t raw_hi = std::min(eff_n, size_t(h.t_hi) * frame_samples);
        const size_t slice_start =
            h.is_head
                ? 0
                : quietest_point(samples, raw_lo > kSnap ? raw_lo - kSnap : 0, std::min(eff_n, raw_lo + kSnap));
        const size_t slice_end =
            h.is_tail
                ? std::min(n, eff_n)
                : quietest_point(samples, raw_hi > kSnap ? raw_hi - kSnap : 0, std::min(eff_n, raw_hi + kSnap));
        if (slice_end <= slice_start || slice_end - slice_start < size_t(2 * hop) ||
            is_silent(samples + slice_start, slice_end - slice_start)) {
            continue;
        }
        std::vector<Word> hole_words = run_slice(samples + slice_start, slice_end - slice_start, slice_end - slice_start);
        if (hole_words.empty())
            continue;
        splice_hole_words(words, std::move(hole_words), slice_start, slice_end, h.is_head, h.is_tail);
        modified_coverage = true;
    }
    return modified_coverage;
}

std::vector<Word> CohereBackend::transcribe_words(const float *samples, size_t n, Language language) {
    const size_t eff_n = trim_trailing_zero_pad(samples, n);
    if (!samples || eff_n < size_t(2 * hop) || is_silent(samples, eff_n)) {
        draft_cache_.clear();
        return {};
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
    const Language eff_lang = resolve_language(language);
    constexpr size_t kConditionedTailSlack = 960;
    const size_t prefix_same = mel_scratch_.last_prefix_same;
    const bool use_draft = !draft_cache_.token_ids.empty() && draft_cache_.language == eff_lang &&
                           draft_cache_.clean_mode == clean_mode_ && prefix_same >= size_t(2 * hop) &&
                           eff_n + frame_samples >= draft_cache_.prev_samples &&
                           prefix_same + kConditionedTailSlack >= draft_cache_.prev_samples;
    std::vector<Word> words = decode_encoded_piece(enc_out, valid_t, n, language,
                                                   use_draft ? draft_cache_.token_ids.data() : nullptr,
                                                   use_draft ? draft_cache_.token_ids.size() : 0, eff_n,
                                                   enc_epoch_);
    draft_cache_.token_ids.reserve(size_t(max_spec_draft_tokens));
    const size_t keep = std::min(dec_scratch_.gen_ids.size(), size_t(max_spec_draft_tokens));
    draft_cache_.token_ids.assign(dec_scratch_.gen_ids.begin(),
                                  dec_scratch_.gen_ids.begin() + std::ptrdiff_t(keep));
    draft_cache_.prev_samples = eff_n;
    draft_cache_.language = eff_lang;
    draft_cache_.clean_mode = clean_mode_;

    if (recover_uncovered_speech(samples, n, eff_n, valid_t, language, words))
        draft_cache_.clear();
    return words;
}

std::string CohereBackend::transcribe(const float *samples, size_t n, Language language) {
    return dictate::join_words(transcribe_words(samples, n, language));
}

} // namespace dictate::cohere
