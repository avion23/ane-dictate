#include "asr/cohere/cohere_internal.hpp"

#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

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

static_assert(mels == dsp::mel_bands && n_fft == dsp::mel_n_fft && hop == dsp::mel_hop && bins == dsp::mel_bins);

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

} // namespace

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

} // namespace dictate::cohere
