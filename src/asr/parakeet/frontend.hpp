#pragma once
#include "ane/safetensors.hpp"
#include "core/types.hpp"

#include <arm_neon.h>
#include <cstddef>
#include <vector>

namespace dictate::parakeet {

// Preprocessor and FastConformer encoder geometry of parakeet-tdt-0.6b-v3 (config.json).
inline constexpr int mels = 128, n_fft = 512, window = 400, hop = 160, bins = n_fft / 2 + 1;
inline constexpr float preemphasis = 0.97f, log_guard = 1e-5f, norm_eps = 1e-5f;
inline constexpr int d_model = 1024, heads = 8, head_dim = d_model / heads, layers = 24, ff_dim = 4 * d_model,
                     kernel = 9;
inline constexpr int sub_channels = 256, sub_freq = mels / 8, max_pos_t = 400;
// Digital silence framed around every piece: one 8x-subsampled encoder frame (80 ms) in front so speech at sample 0
// never locks the cold-BOS greedy TDT start state onto blank, and up to three frames (240 ms) behind so a cut right
// before a word still closes the preceding phrase inside the bidirectional FastConformer window.
inline constexpr size_t lead_in_samples = size_t(hop) * 8, tail_out_samples = size_t(hop) * 24;
static_assert(((max_piece_samples + lead_in_samples + tail_out_samples + n_fft - window + hop) / hop + 7) / 8 <=
                  max_pos_t,
              "max_pos_t must cover padded max_piece_samples after 8x subsampling");
// Fixed encoder frame buckets for ANE/CoreML (t32 = 2.56 s, t64 = 5.12 s, t112 = 8.96 s; 8.95 s -> 896 mel -> 112 frames <= 112).
inline constexpr int bucket_small = 32, bucket_medium = 64, bucket_large = 112;
inline constexpr size_t ane_max_chunk_samples = 8800 * sample_rate / 1000;
inline constexpr size_t ane_padded_max_samples = 8950 * sample_rate / 1000;
static_assert(ane_padded_max_samples >= ane_max_chunk_samples + lead_in_samples,
              "ane_padded_max_samples must fit lead_in_samples + ane_max_chunk_samples");
static_assert(((ane_padded_max_samples + n_fft - window + hop) / hop + 7) / 8 <= bucket_large,
              "bucket_large must cover ane_padded_max_samples after 8x subsampling");

// librosa's Slaney mel filter bank [mels][bins] matching parakeet-mlx.
std::vector<float> slaney_filterbank();

// Periodic Hann window of `window` samples, zero-padded to `n_fft`.
std::vector<float> hann_window();

// Pre-emphasized samples, reflect-padded by n_fft / 2 on both sides and zero-extended so each of the `frames` hops
// holds n_fft samples. Reflection needs n > n_fft / 2; throws std::invalid_argument otherwise.
std::vector<float> padded_signal(const float *samples, int n, int &frames);

// Working buffers of compute_mel. They grow to the longest clip seen and are never shrunk, so a call for a clip no
// longer than an earlier one allocates nothing.
struct MelScratch {
    std::vector<float> padded;       // pre-emphasized, reflect-padded signal
    std::vector<float> power;        // [frames][bins], one contiguous row per FFT
    std::vector<float> mel_mf;       // [frames][mels], cached log-mel rows before per-bin normalization
    std::vector<float> mel;          // the result, [frames][mels]
    std::vector<float> prev_samples; // last finite input prefix for incremental STFT/log-mel reuse
    const float *prev_fb = nullptr;
    const float *prev_hann = nullptr;
    int prev_len = 0;
    int cached_frames = 0;
};

// Normalized log-mel [frames][mels] in float32 via Accelerate vDSP/BLAS, matching parakeet-mlx (n > n_fft / 2),
// written to `scratch.mel` and returned. The result is finite; throws std::invalid_argument for samples that are
// non-finite or overflow float32 power.
const std::vector<float> &compute_mel(const float *samples, int n, const std::vector<float> &filterbank,
                                      const std::vector<float> &hann, int &out_frames, MelScratch &scratch);
// The same with buffers of its own, for one-off calls.
std::vector<float> compute_mel(const float *samples, int n, const std::vector<float> &filterbank,
                               const std::vector<float> &hann, int &out_frames);

// Owns precomputed mel filterbank and Hann window for repeated thread-safe log-mel extraction.
struct MelFrontend {
    std::vector<float> filterbank; // [mels][bins]
    std::vector<float> hann;       // [n_fft]

    MelFrontend();
    const std::vector<float> &compute(const float *samples, int n, int &out_frames, MelScratch &scratch) const;
    std::vector<float> compute(const float *samples, int n, int &out_frames) const;
};

// Relative positions T-1 .. -(T-1) as sinusoids [2T-1][d_model] in float32, pre-scaled by 1/sqrt(head_dim).
std::vector<float> relative_positions(int t);

// Transposes relative_positions(t) to planar [d_model][2T-1] for MIL [1, d_model, 1, 2T-1].
std::vector<float> planar_positions(int t);

// CPU Accelerate FP32 8x Conv2d subsampling + pre_encode.out, producing planar [d_model][out_t] for ANE/CoreML.
struct Subsampling {
    // Working buffers of run(); like MelScratch they grow to the longest clip seen. Each layer reads one of `a` / `b`
    // and writes the other.
    struct Scratch {
        std::vector<float> a, b;
        std::vector<float> block;  // per-lane channel-block scratch reused across fused stem stages
        std::vector<float> planar; // the result, [d_model][out_t]
    };

    // Conv 0 in exactly one of two forms (run() rejects both at once). load_subsampling() fills the packed one, which
    // run() multiplies as it is; a Subsampling assembled by hand may give the plain one, which run() packs per call.
    std::vector<float> c0_wb;        // [256][9 taps + bias]
    std::vector<float> c0_w, c0_b;   // [256, 3, 3, 1], [256]
    std::vector<float> c2_w, c2_b;   // [256, 3, 3, 1] depthwise, [256]
    std::vector<float> c3_w, c3_b;   // [256, 256] pointwise, [256]
    std::vector<float> c5_w, c5_b;   // [256, 3, 3, 1] depthwise, [256]
    std::vector<float> c6_w, c6_b;   // [256, 256] pointwise, [256]
    std::vector<float> out_w;        // [1024, 4096] (16.8 MB); load_subsampling() rounds every weight to FP16
    std::vector<float> out_b;        // [1024]

    // mel: [frames][128]. Writes planar [d_model][out_t] into sc.planar with zero per-call reallocations.
    const std::vector<float> &run(const float *mel, int frames, Scratch &sc, int &out_t) const;
};

Subsampling load_subsampling(SafetensorsFile &st);

} // namespace dictate::parakeet
