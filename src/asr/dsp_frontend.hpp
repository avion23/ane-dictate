#pragma once
#include "ane/fp16.hpp"
#include "asr/int8_gemv.hpp"

#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <arm_neon.h>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <dispatch/dispatch.h>
#include <limits>
#include <stdexcept>
#include <vector>

namespace dictate::dsp {

inline constexpr int mel_n_fft = 512;
inline constexpr int mel_half = mel_n_fft / 2;
inline constexpr int mel_bins = mel_half + 1;
inline constexpr int mel_bands = 128;
inline constexpr int mel_hop = 160;
inline constexpr int conv0_taps = 10; // 3x3 taps + bias
inline constexpr size_t max_stem_lanes = 8;

template <typename Vec> inline typename Vec::value_type *reserve_buf(Vec &v, size_t count) {
    if (v.size() < count)
        v.resize(count);
    return v.data();
}

// Reserves capacity for transient scratch arenas without copying stale contents on capacity growth.
template <typename Vec> inline typename Vec::value_type *reset_buf(Vec &v, size_t count) {
    if (v.capacity() < count) {
        v.clear();
        v.reserve(count);
    }
    if (v.size() < count)
        v.resize(count);
    return v.data();
}

struct FftSetup512 {
    FFTSetup setup = nullptr;
    FftSetup512() : setup(vDSP_create_fftsetup(9, kFFTRadix2)) {
        if (!setup)
            throw std::runtime_error("vDSP_create_fftsetup failed");
    }
    ~FftSetup512() {
        if (setup)
            vDSP_destroy_fftsetup(setup);
    }
    FftSetup512(const FftSetup512 &) = delete;
    FftSetup512 &operator=(const FftSetup512 &) = delete;
};

enum class PadMode : uint8_t { reflect, zero };

struct MelSpec {
    float preemphasis;
    float log_guard;
    float norm_eps;
    PadMode pad_mode;
    bool bessel_dof;
    int min_prev_len;
    const char *nonfinite_msg;
};

struct MelCacheKey {
    uint64_t fb_hash;
    uint64_t hann_hash;
    uint32_t preemphasis_bits;
    uint32_t log_guard_bits;
    uint32_t norm_eps_bits;
    int32_t min_prev_len;
    uint8_t pad_mode;
    uint8_t bessel_dof;
    uint16_t magic;
    uint32_t reserved;
};
static_assert(sizeof(MelCacheKey) == 40);
inline constexpr size_t mel_cache_key_floats = sizeof(MelCacheKey) / sizeof(float);
inline constexpr uint16_t mel_cache_magic = 0xA51Du;

inline uint64_t hash_f32_slice(const float *p, size_t n, uint64_t seed) noexcept {
    uint32x4_t acc0 = vdupq_n_u32(uint32_t(seed));
    uint32x4_t acc1 = vdupq_n_u32(uint32_t(seed >> 32));
    const uint32x4_t k0 = {0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du, 0x27D4EB2Fu};
    const uint32x4_t k1 = {0x165667B1u, 0xD3A2646Cu, 0xFD7046C5u, 0xB55A4F09u};
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const uint32x4_t v0 = vreinterpretq_u32_f32(vld1q_f32(p + i));
        const uint32x4_t v1 = vreinterpretq_u32_f32(vld1q_f32(p + i + 4));
        acc0 = vmulq_u32(veorq_u32(acc0, v0), k0);
        acc1 = vmulq_u32(veorq_u32(acc1, v1), k1);
    }
    for (; i + 4 <= n; i += 4) {
        const uint32x4_t v0 = vreinterpretq_u32_f32(vld1q_f32(p + i));
        acc0 = vmulq_u32(veorq_u32(acc0, v0), k0);
    }
    const uint64x2_t x0 = vreinterpretq_u64_u32(acc0);
    const uint64x2_t x1 = vreinterpretq_u64_u32(acc1);
    uint64_t h = vgetq_lane_u64(x0, 0) ^ (vgetq_lane_u64(x0, 1) * 0x9E3779B97F4A7C15ULL);
    h ^= vgetq_lane_u64(x1, 0) * 0xBF58476D1CE4E5B9ULL;
    h ^= vgetq_lane_u64(x1, 1) * 0x94D049BB133111EBULL;
    for (; i < n; ++i) {
        uint32_t bits = 0;
        std::memcpy(&bits, p + i, sizeof bits);
        h = (h ^ uint64_t(bits)) * 0xBF58476D1CE4E5B9ULL;
    }
    h ^= h >> 30;
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 27;
    h *= 0x94D049BB133111EBULL;
    h ^= h >> 31;
    return h;
}

inline MelCacheKey make_mel_cache_key(const float *filterbank, const float *hann, const MelSpec &spec) noexcept {
    MelCacheKey key{};
    key.fb_hash = hash_f32_slice(filterbank, size_t(mel_bands) * size_t(mel_bins), 0x9E3779B97F4A7C15ULL);
    key.hann_hash = hash_f32_slice(hann, size_t(mel_n_fft), 0xBF58476D1CE4E5B9ULL);
    std::memcpy(&key.preemphasis_bits, &spec.preemphasis, sizeof(uint32_t));
    std::memcpy(&key.log_guard_bits, &spec.log_guard, sizeof(uint32_t));
    std::memcpy(&key.norm_eps_bits, &spec.norm_eps, sizeof(uint32_t));
    key.min_prev_len = int32_t(spec.min_prev_len);
    key.pad_mode = uint8_t(spec.pad_mode);
    key.bessel_dof = uint8_t(spec.bessel_dof ? 1 : 0);
    key.magic = mel_cache_magic;
    return key;
}

inline void apply_preemphasis(const float *prev, const float *cur, float *dst, size_t count,
                              float minus_preemphasis) noexcept {
    const float32x4_t k = vdupq_n_f32(minus_preemphasis);
    size_t i = 0;
    for (; i + 4 <= count; i += 4)
        vst1q_f32(dst + i, vfmaq_f32(vld1q_f32(cur + i), vld1q_f32(prev + i), k));
    for (; i < count; ++i)
        dst[i] = std::fma(prev[i], minus_preemphasis, cur[i]);
}

// Nonzero bin span [lo4, hi4) for a single mel band, aligned to 4-float NEON vectors inside [0, mel_half),
// with L1D-resident 16-byte-aligned packed weights when (hi4 - lo4) <= max_packed_bins (eliminating odd-stride
// 257-float unaligned loads across 131.6 KiB on every mel frame while falling back transparently for wide bands).
struct alignas(16) MelBandSpan {
    static constexpr uint16_t max_packed_bins = 48;
    alignas(16) std::array<float, max_packed_bins> packed_w{};
    float nyq_w = 0.f;
    uint16_t lo4 = 0;
    uint16_t hi4 = 0;
    uint8_t packed = 0;
};

inline std::array<MelBandSpan, mel_bands> compute_mel_band_spans(const float *filterbank, bool require_nonneg) {
    std::array<MelBandSpan, mel_bands> spans{};
    for (int m = 0; m < mel_bands; ++m) {
        const float *row = filterbank + size_t(m) * size_t(mel_bins);
        int first_nz = mel_half;
        int last_nz = -1;
        for (int k = 0; k < mel_bins; ++k) {
            const float v = row[k];
            if (require_nonneg && (!std::isfinite(v) || v < 0.f))
                throw std::invalid_argument("mel filterbank weights must be finite and non-negative");
            if (k < mel_half && v != 0.f) {
                if (k < first_nz)
                    first_nz = k;
                last_nz = k;
            }
        }
        MelBandSpan &sp = spans[size_t(m)];
        sp.nyq_w = row[mel_half];
        if (last_nz >= 0) {
            sp.lo4 = static_cast<uint16_t>(first_nz & ~3);
            sp.hi4 = static_cast<uint16_t>(std::min(mel_half, (last_nz + 4) & ~3));
            const uint16_t span_len = static_cast<uint16_t>(sp.hi4 - sp.lo4);
            if (span_len <= MelBandSpan::max_packed_bins) {
                std::copy_n(row + sp.lo4, size_t(span_len), sp.packed_w.data());
                sp.packed = 1;
            }
        } else {
            sp.packed = 1;
        }
    }
    return spans;
}

// Shared 512-point STFT + 128-band log-mel frontend with NEON bit-identical incremental prefix reuse,
// multi-lane fused STFT + deterministic NEON mel projection, and FP64 NEON per-bin standardization.
template <typename ScratchT>
inline const std::vector<float> &compute_log_mel_512(const float *samples, int n, int frames, const float *filterbank,
                                                     const float *hann, const MelSpec &spec, ScratchT &sc,
                                                     FFTSetup fft_setup, size_t stft_lanes,
                                                     const MelCacheKey *precomputed_key = nullptr,
                                                     const MelBandSpan *precomputed_spans = nullptr) {
    if (!samples || !filterbank || !hann || !fft_setup || n <= 0 || frames <= 0)
        throw std::invalid_argument("invalid mel frontend arguments");
    constexpr int pad = mel_half;
    const size_t count = size_t(frames);
    const MelCacheKey cur_key = precomputed_key ? *precomputed_key : make_mel_cache_key(filterbank, hann, spec);

    size_t same = 0;
    if (sc.prev_len >= spec.min_prev_len && sc.cached_frames > 0 &&
        sc.prev_samples.size() >= size_t(sc.prev_len) + mel_cache_key_floats && sc.prev_fb == filterbank &&
        sc.prev_hann == hann) {
        MelCacheKey prev_key{};
        std::memcpy(&prev_key, sc.prev_samples.data() + size_t(sc.prev_len), sizeof(prev_key));
        if (std::memcmp(&prev_key, &cur_key, sizeof(prev_key)) == 0) {
            const size_t lim = std::min(size_t(n), size_t(sc.prev_len));
            const float *prev_ptr = sc.prev_samples.data();
            constexpr size_t kCmpChunk = 64;
            while (same + kCmpChunk <= lim &&
                   std::memcmp(samples + same, prev_ptr + same, kCmpChunk * sizeof(float)) == 0)
                same += kCmpChunk;
            while (same + 4 <= lim && std::memcmp(samples + same, prev_ptr + same, 4 * sizeof(float)) == 0)
                same += 4;
            while (same < lim && std::memcmp(samples + same, prev_ptr + same, sizeof(float)) == 0)
                ++same;
        }
    }

    const size_t reusable =
        (same == size_t(n) && n == sc.prev_len)
            ? std::min(count, size_t(sc.cached_frames))
            : (same > size_t(pad)
                   ? std::min({count, size_t(sc.cached_frames), (same - size_t(pad)) / size_t(mel_hop) + 1})
                   : 0);
    // Invalidate cache metadata before mutating scratch buffers so a throwing call never leaves stale state.
    sc.cached_frames = 0;
    sc.prev_len = 0;
    sc.prev_fb = nullptr;
    sc.prev_hann = nullptr;
    sc.last_prefix_same = 0;

    // Validate every newly supplied sample (reused prefix was already validated under the same invariant).
    if (!ane_io::all_finite(samples + same, size_t(n) - same))
        throw std::invalid_argument(spec.nonfinite_msg);

    const size_t signal = size_t(n + 2 * pad);
    const size_t total_pad = std::max(signal, size_t((frames - 1) * mel_hop + mel_n_fft));
    float *padded_base = reserve_buf(sc.padded, total_pad);
    float *x = padded_base + pad;
    const float minus_preemphasis = -spec.preemphasis;
    if (reusable == 0) {
        x[0] = samples[0];
        apply_preemphasis(samples, samples + 1, x + 1, size_t(n - 1), minus_preemphasis);
        if (spec.pad_mode == PadMode::reflect) {
            for (int i = 1; i <= pad; ++i)
                x[-i] = x[std::min(i, n - 1)];
        } else {
            std::fill_n(padded_base, size_t(pad), 0.f);
        }
    } else if (same < size_t(n)) {
        apply_preemphasis(samples + same - 1, samples + same, x + same, size_t(n) - same, minus_preemphasis);
    }
    if (reusable < count) {
        if (spec.pad_mode == PadMode::reflect) {
            for (int i = 1; i <= pad; ++i)
                x[n - 1 + i] = x[std::max(0, n - 1 - i)];
            std::fill(padded_base + signal, padded_base + total_pad, 0.f);
        } else {
            std::fill(padded_base + size_t(pad + n), padded_base + total_pad, 0.f);
        }
    }

    const size_t total = count * size_t(mel_bands);
    float *logmel = reserve_buf(sc.mel_mf, total);
    const size_t dirty = count - reusable;

    if (dirty > 0) {
        const FFTSetup setup = fft_setup;
        const size_t eff_lanes = std::clamp<size_t>(stft_lanes, 1, max_stem_lanes);

        struct StftJob {
            const float *padded;
            const float *hann;
            const float *filterbank;
            const MelBandSpan *spans;
            float *logmel;
            FFTSetup setup;
            float log_guard;
            size_t base;
            size_t count;
            size_t share;
        };
        const auto run_stft_range = [](void *ctx, size_t lane) {
            const auto &j = *static_cast<const StftJob *>(ctx);
            const size_t begin = j.base + lane * j.share;
            const size_t end = std::min(j.count, begin + j.share);
            if (begin >= end)
                return;
            alignas(64) std::array<float, mel_n_fft + 4> split_buf{};
            alignas(64) std::array<float, mel_bins + 3> power_buf{};
            DSPSplitComplex split{split_buf.data(), split_buf.data() + mel_half + 4};
            constexpr float quarter = 0.25f;
            for (size_t f = begin; f < end; ++f) {
                const float *xp = j.padded + f * size_t(mel_hop);
                for (int k = 0; k < mel_half; k += 4) {
                    const float32x4x2_t x2 = vld2q_f32(xp + size_t(k) * 2);
                    const float32x4x2_t h2 = vld2q_f32(j.hann + size_t(k) * 2);
                    vst1q_f32(split.realp + k, vmulq_f32(x2.val[0], h2.val[0]));
                    vst1q_f32(split.imagp + k, vmulq_f32(x2.val[1], h2.val[1]));
                }
                vDSP_fft_zrip(j.setup, &split, 1, 9, kFFTDirection_Forward);
                const float dc = 0.5f * split.realp[0], nyquist = 0.5f * split.imagp[0];
                float *row = power_buf.data();
                for (int k = 0; k < mel_half; k += 8) {
                    const float32x4_t r0 = vld1q_f32(split.realp + k);
                    const float32x4_t m0 = vld1q_f32(split.imagp + k);
                    const float32x4_t r1 = vld1q_f32(split.realp + k + 4);
                    const float32x4_t m1 = vld1q_f32(split.imagp + k + 4);
                    vst1q_f32(row + k, vmulq_n_f32(vaddq_f32(vmulq_f32(r0, r0), vmulq_f32(m0, m0)), quarter));
                    vst1q_f32(row + k + 4, vmulq_n_f32(vaddq_f32(vmulq_f32(r1, r1), vmulq_f32(m1, m1)), quarter));
                }
                row[0] = dc * dc;
                row[mel_half] = nyquist * nyquist;

                // Row-independent deterministic NEON mel projection + batched log: guarantees bit-exact
                // incremental prefix reuse across all frame counts, Apple Silicon generations, and
                // macOS Accelerate versions (cblas_sgemm changes reduction kernels with M).
                float *lm_row = j.logmel + f * size_t(mel_bands);
                const float p_nyq = row[mel_half];
                if (j.spans) {
                    for (int m = 0; m < mel_bands; ++m) {
                        const MelBandSpan &sp = j.spans[size_t(m)];
                        float32x4_t a = vdupq_n_f32(0.f);
                        if (sp.packed) {
                            const float *rp = row + sp.lo4;
                            const float *wp = sp.packed_w.data();
                            const int span_len = int(sp.hi4 - sp.lo4);
                            for (int k = 0; k < span_len; k += 4)
                                a = vfmaq_f32(a, vld1q_f32(rp + k), vld1q_f32(wp + k));
                            lm_row[m] = (vaddvq_f32(a) + p_nyq * sp.nyq_w) + j.log_guard;
                        } else {
                            const float *fb = j.filterbank + size_t(m) * size_t(mel_bins);
                            for (int k = int(sp.lo4); k < int(sp.hi4); k += 4)
                                a = vfmaq_f32(a, vld1q_f32(row + k), vld1q_f32(fb + k));
                            lm_row[m] = (vaddvq_f32(a) + p_nyq * fb[mel_half]) + j.log_guard;
                        }
                    }
                } else {
                    for (int m = 0; m < mel_bands; m += 4) {
                        const float *fb0 = j.filterbank + size_t(m) * size_t(mel_bins);
                        const float *fb1 = fb0 + size_t(mel_bins);
                        const float *fb2 = fb1 + size_t(mel_bins);
                        const float *fb3 = fb2 + size_t(mel_bins);
                        float32x4_t a0 = vdupq_n_f32(0.f);
                        float32x4_t a1 = vdupq_n_f32(0.f);
                        float32x4_t a2 = vdupq_n_f32(0.f);
                        float32x4_t a3 = vdupq_n_f32(0.f);
                        for (int k = 0; k < mel_half; k += 4) {
                            const float32x4_t p = vld1q_f32(row + k);
                            a0 = vfmaq_f32(a0, p, vld1q_f32(fb0 + k));
                            a1 = vfmaq_f32(a1, p, vld1q_f32(fb1 + k));
                            a2 = vfmaq_f32(a2, p, vld1q_f32(fb2 + k));
                            a3 = vfmaq_f32(a3, p, vld1q_f32(fb3 + k));
                        }
                        lm_row[m + 0] = (vaddvq_f32(a0) + p_nyq * fb0[mel_half]) + j.log_guard;
                        lm_row[m + 1] = (vaddvq_f32(a1) + p_nyq * fb1[mel_half]) + j.log_guard;
                        lm_row[m + 2] = (vaddvq_f32(a2) + p_nyq * fb2[mel_half]) + j.log_guard;
                        lm_row[m + 3] = (vaddvq_f32(a3) + p_nyq * fb3[mel_half]) + j.log_guard;
                    }
                }
            }
            const size_t slice_elems = (end - begin) * size_t(mel_bands);
            float *slice_ptr = j.logmel + begin * size_t(mel_bands);
            for (size_t off = 0; off < slice_elems;) {
                const int chunk = int(std::min<size_t>(slice_elems - off, size_t(std::numeric_limits<int>::max())));
                vvlogf(slice_ptr + off, slice_ptr + off, &chunk);
                off += size_t(chunk);
            }
        };
        // Parallelize TTFW cold-onset and post-cut STFT bursts (dirty >= 48 mel frames = 480 ms, >= 16 frames/lane)
        // while keeping 80 ms incremental streaming ticks (dirty ~ 11-13 frames) single-lane with 0 GCD overhead.
        const size_t active_stft_lanes = (eff_lanes > 1 && dirty >= 48) ? std::min(eff_lanes, dirty / 16u) : 1u;
        if (active_stft_lanes > 1) {
            StftJob job{padded_base,    hann,           filterbank, precomputed_spans, logmel,
                        setup,          spec.log_guard, reusable,   count,
                        (dirty + active_stft_lanes - 1) / active_stft_lanes};
            dispatch_apply_f(active_stft_lanes, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), &job,
                             run_stft_range);
        } else {
            StftJob job{padded_base, hann, filterbank, precomputed_spans, logmel, setup, spec.log_guard, reusable, count,
                        dirty};
            run_stft_range(&job, 0);
        }
    }

    // Per-mel-bin mean/std normalization directly on [frames][128] -> sc.mel with m outer-tiled in 16-band NEON
    // register tiles (zero inner-loop stack reloads/stores, 0-ULP identical FP64 accumulation order).
    const float64x2_t vdenom = vdupq_n_f64(double(frames));
    const float64x2_t vvdenom = vdupq_n_f64(double(spec.bessel_dof ? std::max(1, frames - 1) : frames));
    const float64x2_t veps = vdupq_n_f64(double(spec.norm_eps));
    const float64x2_t vone = vdupq_n_f64(1.0);
    sc.mel.resize(total);
    float *out = sc.mel.data();
    const uint32x4_t exp_mask = vdupq_n_u32(0x7F800000u);
    uint32x4_t bad = vdupq_n_u32(0u);
    const auto inv_std_vec = [&](float64x2_t q) noexcept {
        return vdivq_f64(vone, vaddq_f64(vsqrtq_f64(vdivq_f64(q, vvdenom)), veps));
    };
    for (int m = 0; m < mel_bands; m += 16) {
        float64x2_t s0 = vdupq_n_f64(0.0), s1 = vdupq_n_f64(0.0), s2 = vdupq_n_f64(0.0), s3 = vdupq_n_f64(0.0);
        float64x2_t s4 = vdupq_n_f64(0.0), s5 = vdupq_n_f64(0.0), s6 = vdupq_n_f64(0.0), s7 = vdupq_n_f64(0.0);
        const float *col = logmel + m;
        for (size_t f = 0; f < count; ++f, col += mel_bands) {
            const float32x4_t v0 = vld1q_f32(col), v1 = vld1q_f32(col + 4);
            const float32x4_t v2 = vld1q_f32(col + 8), v3 = vld1q_f32(col + 12);
            s0 = vaddq_f64(s0, vcvt_f64_f32(vget_low_f32(v0)));
            s1 = vaddq_f64(s1, vcvt_high_f64_f32(v0));
            s2 = vaddq_f64(s2, vcvt_f64_f32(vget_low_f32(v1)));
            s3 = vaddq_f64(s3, vcvt_high_f64_f32(v1));
            s4 = vaddq_f64(s4, vcvt_f64_f32(vget_low_f32(v2)));
            s5 = vaddq_f64(s5, vcvt_high_f64_f32(v2));
            s6 = vaddq_f64(s6, vcvt_f64_f32(vget_low_f32(v3)));
            s7 = vaddq_f64(s7, vcvt_high_f64_f32(v3));
        }
        const float64x2_t m0 = vdivq_f64(s0, vdenom), m1 = vdivq_f64(s1, vdenom);
        const float64x2_t m2 = vdivq_f64(s2, vdenom), m3 = vdivq_f64(s3, vdenom);
        const float64x2_t m4 = vdivq_f64(s4, vdenom), m5 = vdivq_f64(s5, vdenom);
        const float64x2_t m6 = vdivq_f64(s6, vdenom), m7 = vdivq_f64(s7, vdenom);

        float64x2_t q0 = vdupq_n_f64(0.0), q1 = vdupq_n_f64(0.0), q2 = vdupq_n_f64(0.0), q3 = vdupq_n_f64(0.0);
        float64x2_t q4 = vdupq_n_f64(0.0), q5 = vdupq_n_f64(0.0), q6 = vdupq_n_f64(0.0), q7 = vdupq_n_f64(0.0);
        col = logmel + m;
        for (size_t f = 0; f < count; ++f, col += mel_bands) {
            const float32x4_t v0 = vld1q_f32(col), v1 = vld1q_f32(col + 4);
            const float32x4_t v2 = vld1q_f32(col + 8), v3 = vld1q_f32(col + 12);
            const float64x2_t d0 = vsubq_f64(vcvt_f64_f32(vget_low_f32(v0)), m0);
            const float64x2_t d1 = vsubq_f64(vcvt_high_f64_f32(v0), m1);
            const float64x2_t d2 = vsubq_f64(vcvt_f64_f32(vget_low_f32(v1)), m2);
            const float64x2_t d3 = vsubq_f64(vcvt_high_f64_f32(v1), m3);
            const float64x2_t d4 = vsubq_f64(vcvt_f64_f32(vget_low_f32(v2)), m4);
            const float64x2_t d5 = vsubq_f64(vcvt_high_f64_f32(v2), m5);
            const float64x2_t d6 = vsubq_f64(vcvt_f64_f32(vget_low_f32(v3)), m6);
            const float64x2_t d7 = vsubq_f64(vcvt_high_f64_f32(v3), m7);
            q0 = vfmaq_f64(q0, d0, d0);
            q1 = vfmaq_f64(q1, d1, d1);
            q2 = vfmaq_f64(q2, d2, d2);
            q3 = vfmaq_f64(q3, d3, d3);
            q4 = vfmaq_f64(q4, d4, d4);
            q5 = vfmaq_f64(q5, d5, d5);
            q6 = vfmaq_f64(q6, d6, d6);
            q7 = vfmaq_f64(q7, d7, d7);
        }
        const float64x2_t i0 = inv_std_vec(q0), i1 = inv_std_vec(q1), i2 = inv_std_vec(q2), i3 = inv_std_vec(q3);
        const float64x2_t i4 = inv_std_vec(q4), i5 = inv_std_vec(q5), i6 = inv_std_vec(q6), i7 = inv_std_vec(q7);

        col = logmel + m;
        float *dst = out + m;
        for (size_t f = 0; f < count; ++f, col += mel_bands, dst += mel_bands) {
            const float32x4_t v0 = vld1q_f32(col), v1 = vld1q_f32(col + 4);
            const float32x4_t v2 = vld1q_f32(col + 8), v3 = vld1q_f32(col + 12);
            const float32x4_t y0 = vcvt_high_f32_f64(
                vcvt_f32_f64(vmulq_f64(vsubq_f64(vcvt_f64_f32(vget_low_f32(v0)), m0), i0)),
                vmulq_f64(vsubq_f64(vcvt_high_f64_f32(v0), m1), i1));
            const float32x4_t y1 = vcvt_high_f32_f64(
                vcvt_f32_f64(vmulq_f64(vsubq_f64(vcvt_f64_f32(vget_low_f32(v1)), m2), i2)),
                vmulq_f64(vsubq_f64(vcvt_high_f64_f32(v1), m3), i3));
            const float32x4_t y2 = vcvt_high_f32_f64(
                vcvt_f32_f64(vmulq_f64(vsubq_f64(vcvt_f64_f32(vget_low_f32(v2)), m4), i4)),
                vmulq_f64(vsubq_f64(vcvt_high_f64_f32(v2), m5), i5));
            const float32x4_t y3 = vcvt_high_f32_f64(
                vcvt_f32_f64(vmulq_f64(vsubq_f64(vcvt_f64_f32(vget_low_f32(v3)), m6), i6)),
                vmulq_f64(vsubq_f64(vcvt_high_f64_f32(v3), m7), i7));
            vst1q_f32(dst, y0);
            vst1q_f32(dst + 4, y1);
            vst1q_f32(dst + 8, y2);
            vst1q_f32(dst + 12, y3);
            bad = vorrq_u32(bad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(y0), exp_mask), exp_mask));
            bad = vorrq_u32(bad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(y1), exp_mask), exp_mask));
            bad = vorrq_u32(bad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(y2), exp_mask), exp_mask));
            bad = vorrq_u32(bad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(y3), exp_mask), exp_mask));
        }
    }
    if (vmaxvq_u32(bad) != 0u)
        throw std::invalid_argument(spec.nonfinite_msg);

    float *prev_dst = reserve_buf(sc.prev_samples, size_t(n) + mel_cache_key_floats);
    if (same < size_t(n))
        std::copy_n(samples + same, size_t(n) - same, prev_dst + same);
    std::memcpy(prev_dst + size_t(n), &cur_key, sizeof(cur_key));
    sc.prev_len = n;
    sc.cached_frames = frames;
    sc.prev_fb = filterbank;
    sc.prev_hann = hann;
    sc.last_prefix_same = same;
    return sc.mel;
}

// Packs conv0 [channels][9] + bias [channels] into [channels][10] for sgemm with an implicit 1.f row.
inline void pack_conv0_weights(const float *w, const float *b, int channels, float *wb) {
    for (int c = 0; c < channels; ++c) {
        std::copy_n(w + size_t(c) * 9, 9, wb + size_t(c) * size_t(conv0_taps));
        wb[size_t(c) * size_t(conv0_taps) + 9] = b[size_t(c)];
    }
}

// NEON 3x3 stride-2 pad-1 im2col over [frames][mel_bands] for output rows [ih1_lo, ih1_lo + tile_h1), plus bias row 1.f.
inline void im2col_3x3_s2_mel(const float *mel, int frames, int w1, int ih1_lo, int tile_h1, float *col) {
    const int tile_hw1 = tile_h1 * w1;
    std::fill_n(col + 9 * size_t(tile_hw1), size_t(tile_hw1), 1.f);
    const float32x4_t vz = vdupq_n_f32(0.f);
    for (int l1 = 0; l1 < tile_h1; ++l1) {
        const int oh1 = ih1_lo + l1;
        const int ih_base = oh1 * 2 - 1;
        const int row_base = l1 * w1;
        for (int kh = 0; kh < 3; ++kh) {
            const int ih = ih_base + kh;
            float *c0 = col + size_t(kh * 3 + 0) * size_t(tile_hw1) + size_t(row_base);
            float *c1 = col + size_t(kh * 3 + 1) * size_t(tile_hw1) + size_t(row_base);
            float *c2 = col + size_t(kh * 3 + 2) * size_t(tile_hw1) + size_t(row_base);
            if (ih < 0 || ih >= frames) {
                std::fill_n(c0, w1, 0.f);
                std::fill_n(c1, w1, 0.f);
                std::fill_n(c2, w1, 0.f);
                continue;
            }
            const float *mrow = mel + size_t(ih) * size_t(mel_bands);
            float32x4_t prev = vz;
            for (int ow = 0; ow < w1; ow += 4) {
                const auto v = vld2q_f32(mrow + size_t(ow) * 2);
                vst1q_f32(c0 + ow, vextq_f32(prev, v.val[1], 3));
                vst1q_f32(c1 + ow, v.val[0]);
                vst1q_f32(c2 + ow, v.val[1]);
                prev = v.val[1];
            }
        }
    }
}

enum class DwInputAct : uint8_t { none, relu, bias_relu };

template <DwInputAct Act> inline float apply_dw_in(float x, float bi) {
    if constexpr (Act == DwInputAct::none)
        return x;
    if constexpr (Act == DwInputAct::relu)
        return x > 0.f ? x : 0.f;
    const float v = x + bi;
    return v > 0.f ? v : 0.f;
}

template <DwInputAct Act> inline float32x4_t apply_dw_in_v(float32x4_t x, float32x4_t vbi, float32x4_t vz) {
    if constexpr (Act == DwInputAct::none)
        return x;
    if constexpr (Act == DwInputAct::relu)
        return vmaxq_f32(x, vz);
    return vmaxq_f32(vaddq_f32(x, vbi), vz);
}

template <DwInputAct Act>
inline float dw_pixel_tile(const float *src, int h_in_total, int ih_lo, int w_in, const float *k, float b_val, float bi,
                           int oh, int ow) {
    const int ih_base = oh * 2 - 1;
    const int iw_base = ow * 2 - 1;
    float acc = b_val;
    for (int kh = 0; kh < 3; ++kh) {
        const int ih = ih_base + kh;
        if (ih < 0 || ih >= h_in_total)
            continue;
        const float *srow = src + size_t(ih - ih_lo) * size_t(w_in);
        const float *krow = k + size_t(kh) * 3;
        for (int kw = 0; kw < 3; ++kw) {
            const int iw = iw_base + kw;
            if (iw >= 0 && iw < w_in)
                acc += apply_dw_in<Act>(srow[iw], bi) * krow[kw];
        }
    }
    return acc;
}

// Vectorized depthwise 3x3 stride-2 pad-1 over a height tile [oh_begin, oh_begin + tile_h_out), with optional
// fused input ReLU / bias+ReLU while reading from L2-resident channel blocks.
template <DwInputAct Act>
inline void depthwise_3x3_s2_tile(const float *in, int channels, int tile_h_in, int w_in, int h_in_total, int ih_lo,
                                  int oh_begin, int tile_h_out, int h_out_total, const float *weight, const float *bias,
                                  const float *bias_in, float *out, int out_row_offset = 0) {
    const int w_out = (w_in + 1) / 2;
    const bool fast_w = (w_in >= 8 && (w_in % 8) == 0);
    const float32x4_t vz = vdupq_n_f32(0.f);
    for (int c = 0; c < channels; ++c) {
        const float *src = in + size_t(c) * size_t(tile_h_in) * size_t(w_in);
        const float *k = weight + size_t(c) * 9;
        float *dst = out + size_t(c) * size_t(h_out_total) * size_t(w_out);
        const float b_val = bias[c];
        const float bi = (Act == DwInputAct::bias_relu) ? bias_in[c] : 0.f;
        if (!fast_w) {
            for (int l = 0; l < tile_h_out; ++l) {
                const int oh = oh_begin + l;
                for (int ow = 0; ow < w_out; ++ow)
                    dst[size_t(oh - out_row_offset) * size_t(w_out) + size_t(ow)] =
                        dw_pixel_tile<Act>(src, h_in_total, ih_lo, w_in, k, b_val, bi, oh, ow);
            }
            continue;
        }
        const float32x4_t vb = vdupq_n_f32(b_val);
        const float32x4_t vbi = vdupq_n_f32(bi);
        const auto accum_row = [&](const float *r, size_t off, float32x4_t &prev, float ka, float kb, float kc,
                                   float32x4_t &acc) {
            auto v = vld2q_f32(r + off);
            if constexpr (Act != DwInputAct::none) {
                v.val[0] = apply_dw_in_v<Act>(v.val[0], vbi, vz);
                v.val[1] = apply_dw_in_v<Act>(v.val[1], vbi, vz);
            }
            acc = vfmaq_n_f32(acc, vextq_f32(prev, v.val[1], 3), ka);
            acc = vfmaq_n_f32(acc, v.val[0], kb);
            acc = vfmaq_n_f32(acc, v.val[1], kc);
            prev = v.val[1];
        };
        const float k0 = k[0], k1 = k[1], k2 = k[2];
        const float k3 = k[3], k4 = k[4], k5 = k[5];
        const float k6 = k[6], k7 = k[7], k8 = k[8];
        for (int l = 0; l < tile_h_out; ++l) {
            const int oh = oh_begin + l;
            float *drow = dst + size_t(oh - out_row_offset) * size_t(w_out);
            const int ih0 = oh * 2 - 1, ih1 = oh * 2, ih2 = oh * 2 + 1;
            const bool has0 = (ih0 >= 0), has2 = (ih2 < h_in_total);
            const float *r0 = has0 ? src + size_t(ih0 - ih_lo) * size_t(w_in) : nullptr;
            const float *r1 = src + size_t(ih1 - ih_lo) * size_t(w_in);
            const float *r2 = has2 ? src + size_t(ih2 - ih_lo) * size_t(w_in) : nullptr;
            float32x4_t prev0 = vz, prev1 = vz, prev2 = vz;
            if (has0 && has2) {
                for (int ow = 0; ow < w_out; ow += 4) {
                    const size_t off = size_t(ow) * 2;
                    float32x4_t acc = vb;
                    accum_row(r0, off, prev0, k0, k1, k2, acc);
                    accum_row(r1, off, prev1, k3, k4, k5, acc);
                    accum_row(r2, off, prev2, k6, k7, k8, acc);
                    vst1q_f32(drow + ow, acc);
                }
            } else {
                for (int ow = 0; ow < w_out; ow += 4) {
                    const size_t off = size_t(ow) * 2;
                    float32x4_t acc = vb;
                    if (has0)
                        accum_row(r0, off, prev0, k0, k1, k2, acc);
                    accum_row(r1, off, prev1, k3, k4, k5, acc);
                    if (has2)
                        accum_row(r2, off, prev2, k6, k7, k8, acc);
                    vst1q_f32(drow + ow, acc);
                }
            }
        }
    }
}

} // namespace dictate::dsp
