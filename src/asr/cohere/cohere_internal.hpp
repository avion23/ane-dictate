#pragma once
#include "asr/cohere/cohere_align.hpp"
#include "asr/cohere/cohere_cpu.hpp"
#include "asr/cohere/cohere_kernels.hpp"
#include "ane/safetensors.hpp"
#include "asr/dsp_frontend.hpp"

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

// cohere_vocab.cpp (cold vocab decode, validation & punctuation helpers)
inline constexpr std::string_view kSentencePieceSpace = "\xE2\x96\x81";
void decode_vocab_piece_into(std::string_view piece, std::string &out);
void validate_cohere_vocab(const CohereVocab &v);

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
    fn(sc.l0_prompt_cq);
    fn(sc.l0_prompt_k);
    fn(sc.l0_prompt_v);
    fn(sc.logit_tiles);
    fn(sc.beam_self_k);
    fn(sc.beam_self_v);
    fn(sc.beam_token_attn);
    fn(sc.beam_logits);
    fn(sc.beam_gen_ids);
    fn(sc.beam_gen_probs);
    fn(sc.beam_gen_margins);
    fn(sc.pos5_embed);
    fn(sc.beam_greedy_ids);
    fn(sc.beam_fin_ids);
    fn(sc.beam_fin_probs);
    fn(sc.beam_fin_margins);
    fn(sc.beam_fin_attn);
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

} // namespace dictate::cohere_detail
