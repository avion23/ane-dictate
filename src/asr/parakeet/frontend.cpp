#include "asr/parakeet/frontend.hpp"

#include "asr/int8_gemv.hpp"

#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <arm_neon.h>
#include <array>
#include <cmath>
#include <dispatch/dispatch.h>
#include <limits>
#include <stdexcept>

namespace dictate::parakeet {
namespace {

struct FftSetup {
    FFTSetup setup = nullptr;
    FftSetup() : setup(vDSP_create_fftsetup(9, kFFTRadix2)) {
        if (!setup)
            throw std::runtime_error("vDSP_create_fftsetup failed");
    }
    ~FftSetup() {
        if (setup)
            vDSP_destroy_fftsetup(setup);
    }
    FftSetup(const FftSetup &) = delete;
    FftSetup &operator=(const FftSetup &) = delete;
};

FFTSetup fft512_setup() {
    static const FftSetup instance;
    return instance.setup;
}

constexpr int feat_dim = sub_channels * sub_freq; // 4096 inputs of pre_encode.out
// Channels per block in fused stem stages: 16 x h1 x 64 floats stays L2-resident per lane.
constexpr int conv0_block = 16;
constexpr int conv0_taps = 10; // 3x3 kernel + bias
// Cap stem/STFT workers at 6 (uses up to 6 P-core lanes on Pro/Max/Ultra without oversubscribing smaller chips).
constexpr size_t max_stem_lanes = 6;
static_assert(sub_channels % conv0_block == 0);
static_assert(mels == 128 && sub_freq == 16, "the stem halves 128 mel bins three times");

// Input activation fused into depthwise_3x3_s2 while reading from L2-resident channel blocks.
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

// One output of depthwise_3x3_s2, with the zero padding handled per tap (used only for non-multiple-of-8 widths).
template <DwInputAct Act>
float dw_pixel(const float *src, int h_in, int w_in, const float *k, float b, float bi, int oh, int ow) {
    const int ih_base = oh * 2 - 1;
    const int iw_base = ow * 2 - 1;
    float acc = b;
    for (int kh = 0; kh < 3; ++kh) {
        const int ih = ih_base + kh;
        if (ih < 0 || ih >= h_in)
            continue;
        const float *srow = src + size_t(ih) * size_t(w_in);
        const float *krow = k + size_t(kh) * 3;
        for (int kw = 0; kw < 3; ++kw) {
            const int iw = iw_base + kw;
            if (iw >= 0 && iw < w_in)
                acc += apply_dw_in<Act>(srow[iw], bi) * krow[kw];
        }
    }
    return acc;
}

// Returns v.data() with room for n floats. The buffer only ever grows, so no call zero-fills what a layer is about
// to overwrite anyway.
float *reserve(std::vector<float> &v, size_t n) {
    if (v.size() < n)
        v.resize(n);
    return v.data();
}

// padded_signal() into the first elements of `padded`, which only grows.
void pad_signal(const float *samples, int n, int &frames, std::vector<float> &padded) {
    constexpr int pad = n_fft / 2;
    if (!samples || n <= pad)
        throw std::invalid_argument("parakeet: clip too short for reflect padding");
    frames = (n + 2 * pad - window + hop) / hop;
    const size_t signal = size_t(n + 2 * pad), total = std::max(signal, size_t((frames - 1) * hop + n_fft));
    float *x = reserve(padded, total) + pad;
    x[0] = samples[0];
    // x[i] = samples[i] - preemphasis * samples[i - 1]
    constexpr float minus_preemphasis = -preemphasis;
    vDSP_vsma(samples, 1, &minus_preemphasis, samples + 1, 1, x + 1, 1, size_t(n - 1));
    for (int i = 1; i <= pad; ++i) {
        x[-i] = x[i];
        x[n - 1 + i] = x[n - 1 - i];
    }
    std::fill(padded.data() + signal, padded.data() + total, 0.f);
}

// Depthwise 3x3 stride 2 pad 1 over `channels` planes in [channels][h_in][w_in] into out [channels][h_out][w_out],
// where h_out = (h_in + 1) / 2 and w_out = (w_in + 1) / 2. Optionally fuses ReLU (or bias+ReLU) from the preceding
// layer while reading from L2-resident channel blocks.
// For w_in divisible by 8 (64 in conv 2, 32 in conv 5), each vld2q_f32 at aligned 2*ow loads even (center) and odd
// (right) taps once, and vextq_f32(prev_odd, cur_odd, 3) supplies the left tap with automatic 0-padding at ow == 0.
template <DwInputAct Act>
void depthwise_3x3_s2(const float *in, int channels, int h_in, int w_in, const float *weight, const float *bias,
                      const float *bias_in, float *out) {
    const int h_out = (h_in + 1) / 2, w_out = (w_in + 1) / 2;
    const bool fast_w = (w_in >= 8 && (w_in % 8) == 0);
    const float32x4_t vz = vdupq_n_f32(0.f);
    for (int c = 0; c < channels; ++c) {
        const float *src = in + size_t(c) * size_t(h_in) * size_t(w_in);
        const float *k = weight + size_t(c) * 9;
        float *dst = out + size_t(c) * size_t(h_out) * size_t(w_out);
        const float b = bias[c];
        const float bi = (Act == DwInputAct::bias_relu) ? bias_in[c] : 0.f;
        if (!fast_w) {
            for (int oh = 0; oh < h_out; ++oh)
                for (int ow = 0; ow < w_out; ++ow)
                    dst[size_t(oh) * size_t(w_out) + size_t(ow)] = dw_pixel<Act>(src, h_in, w_in, k, b, bi, oh, ow);
            continue;
        }
        const float32x4_t vb = vdupq_n_f32(b);
        const float32x4_t vbi = vdupq_n_f32(bi);
        const float k0 = k[0], k1 = k[1], k2 = k[2];
        const float k3 = k[3], k4 = k[4], k5 = k[5];
        const float k6 = k[6], k7 = k[7], k8 = k[8];
        for (int oh = 0; oh < h_out; ++oh) {
            float *drow = dst + size_t(oh) * size_t(w_out);
            const int ih0 = oh * 2 - 1, ih1 = oh * 2, ih2 = oh * 2 + 1;
            const bool has0 = (ih0 >= 0), has2 = (ih2 < h_in);
            const float *r0 = has0 ? src + size_t(ih0) * size_t(w_in) : nullptr;
            const float *r1 = src + size_t(ih1) * size_t(w_in);
            const float *r2 = has2 ? src + size_t(ih2) * size_t(w_in) : nullptr;
            float32x4_t prev0 = vz, prev1 = vz, prev2 = vz;
            if (has0 && has2) {
                for (int ow = 0; ow < w_out; ow += 4) {
                    const size_t off = size_t(ow) * 2;
                    auto v0 = vld2q_f32(r0 + off);
                    v0.val[0] = apply_dw_in_v<Act>(v0.val[0], vbi, vz);
                    v0.val[1] = apply_dw_in_v<Act>(v0.val[1], vbi, vz);
                    float32x4_t acc = vb;
                    acc = vfmaq_n_f32(acc, vextq_f32(prev0, v0.val[1], 3), k0);
                    acc = vfmaq_n_f32(acc, v0.val[0], k1);
                    acc = vfmaq_n_f32(acc, v0.val[1], k2);
                    prev0 = v0.val[1];

                    auto v1 = vld2q_f32(r1 + off);
                    v1.val[0] = apply_dw_in_v<Act>(v1.val[0], vbi, vz);
                    v1.val[1] = apply_dw_in_v<Act>(v1.val[1], vbi, vz);
                    acc = vfmaq_n_f32(acc, vextq_f32(prev1, v1.val[1], 3), k3);
                    acc = vfmaq_n_f32(acc, v1.val[0], k4);
                    acc = vfmaq_n_f32(acc, v1.val[1], k5);
                    prev1 = v1.val[1];

                    auto v2 = vld2q_f32(r2 + off);
                    v2.val[0] = apply_dw_in_v<Act>(v2.val[0], vbi, vz);
                    v2.val[1] = apply_dw_in_v<Act>(v2.val[1], vbi, vz);
                    acc = vfmaq_n_f32(acc, vextq_f32(prev2, v2.val[1], 3), k6);
                    acc = vfmaq_n_f32(acc, v2.val[0], k7);
                    acc = vfmaq_n_f32(acc, v2.val[1], k8);
                    prev2 = v2.val[1];

                    vst1q_f32(drow + ow, acc);
                }
            } else {
                for (int ow = 0; ow < w_out; ow += 4) {
                    const size_t off = size_t(ow) * 2;
                    float32x4_t acc = vb;
                    if (has0) {
                        auto v0 = vld2q_f32(r0 + off);
                        v0.val[0] = apply_dw_in_v<Act>(v0.val[0], vbi, vz);
                        v0.val[1] = apply_dw_in_v<Act>(v0.val[1], vbi, vz);
                        acc = vfmaq_n_f32(acc, vextq_f32(prev0, v0.val[1], 3), k0);
                        acc = vfmaq_n_f32(acc, v0.val[0], k1);
                        acc = vfmaq_n_f32(acc, v0.val[1], k2);
                        prev0 = v0.val[1];
                    }
                    auto v1 = vld2q_f32(r1 + off);
                    v1.val[0] = apply_dw_in_v<Act>(v1.val[0], vbi, vz);
                    v1.val[1] = apply_dw_in_v<Act>(v1.val[1], vbi, vz);
                    acc = vfmaq_n_f32(acc, vextq_f32(prev1, v1.val[1], 3), k3);
                    acc = vfmaq_n_f32(acc, v1.val[0], k4);
                    acc = vfmaq_n_f32(acc, v1.val[1], k5);
                    prev1 = v1.val[1];
                    if (has2) {
                        auto v2 = vld2q_f32(r2 + off);
                        v2.val[0] = apply_dw_in_v<Act>(v2.val[0], vbi, vz);
                        v2.val[1] = apply_dw_in_v<Act>(v2.val[1], vbi, vz);
                        acc = vfmaq_n_f32(acc, vextq_f32(prev2, v2.val[1], 3), k6);
                        acc = vfmaq_n_f32(acc, v2.val[0], k7);
                        acc = vfmaq_n_f32(acc, v2.val[1], k8);
                        prev2 = v2.val[1];
                    }
                    vst1q_f32(drow + ow, acc);
                }
            }
        }
    }
}

// Conv 0 as the sgemm of run() reads it: per channel its 9 taps, then its bias.
void pack_conv0(const float *w, const float *b, float *wb) {
    for (int c = 0; c < sub_channels; ++c) {
        std::copy_n(w + size_t(c) * 9, 9, wb + size_t(c) * conv0_taps);
        wb[size_t(c) * conv0_taps + 9] = b[size_t(c)];
    }
}

// Conv 0 + conv 2 of run() for the channel blocks of one lane: block b of the 16 belongs to lane b % lanes, which has
// its own conv 0 buffer x1. The lanes write disjoint channels of x2 and share everything else read-only.
struct StemJob {
    const float *w0, *col, *c2_w, *c2_b;
    float *x1, *x2;
    int h1, w1, hw1, hw2;
    size_t lanes;
};

void stem_lane(void *ctx, size_t lane) {
    const auto &j = *static_cast<const StemJob *>(ctx);
    float *x1 = j.x1 + lane * size_t(conv0_block) * size_t(j.hw1);
    for (int c = int(lane) * conv0_block; c < sub_channels; c += int(j.lanes) * conv0_block) {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, conv0_block, j.hw1, conv0_taps, 1.f,
                    j.w0 + size_t(c) * conv0_taps, conv0_taps, j.col, j.hw1, 0.f, x1, j.hw1);
        depthwise_3x3_s2<DwInputAct::relu>(x1, conv0_block, j.h1, j.w1, j.c2_w + size_t(c) * 9, j.c2_b + c, nullptr,
                                           j.x2 + size_t(c) * size_t(j.hw2));
    }
}

// Conv 3 (pointwise 1x1 + bias + ReLU) fused with conv 5 (depthwise 3x3 stride 2) in L2-resident channel blocks.
struct Conv35Job {
    const float *c3_w, *c3_b, *c5_w, *c5_b, *x2;
    float *tmp, *x5;
    int h2, w2, hw2, hw3;
    size_t lanes;
};

void conv35_lane(void *ctx, size_t lane) {
    const auto &j = *static_cast<const Conv35Job *>(ctx);
    float *x3 = j.tmp + lane * size_t(conv0_block) * size_t(j.hw2);
    for (int c = int(lane) * conv0_block; c < sub_channels; c += int(j.lanes) * conv0_block) {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, conv0_block, j.hw2, sub_channels, 1.f,
                    j.c3_w + size_t(c) * size_t(sub_channels), sub_channels, j.x2, j.hw2, 0.f, x3, j.hw2);
        depthwise_3x3_s2<DwInputAct::bias_relu>(x3, conv0_block, j.h2, j.w2, j.c5_w + size_t(c) * 9, j.c5_b + c,
                                                j.c3_b + c, j.x5 + size_t(c) * size_t(j.hw3));
    }
}

// Conv 6 (pointwise 1x1 + NEON bias/ReLU) fused with repack [C][T][F=16] -> [C*F][T] per channel block.
struct Conv6RepackJob {
    const float *c6_w, *c6_b, *x5;
    float *tmp, *feat;
    int h3, hw3;
    size_t lanes;
};

void conv6_repack_lane(void *ctx, size_t lane) {
    const auto &j = *static_cast<const Conv6RepackJob *>(ctx);
    float *x6 = j.tmp + lane * size_t(conv0_block) * size_t(j.hw3);
    const float32x4_t vz = vdupq_n_f32(0.f);
    for (int c = int(lane) * conv0_block; c < sub_channels; c += int(j.lanes) * conv0_block) {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, conv0_block, j.hw3, sub_channels, 1.f,
                    j.c6_w + size_t(c) * size_t(sub_channels), sub_channels, j.x5, j.hw3, 0.f, x6, j.hw3);
        for (int k = 0; k < conv0_block; ++k) {
            float *src = x6 + size_t(k) * size_t(j.hw3);
            const float b = j.c6_b[c + k];
            const float32x4_t vb = vdupq_n_f32(b);
            int i = 0;
            for (; i + 16 <= j.hw3; i += 16) {
                vst1q_f32(src + i, vmaxq_f32(vaddq_f32(vld1q_f32(src + i), vb), vz));
                vst1q_f32(src + i + 4, vmaxq_f32(vaddq_f32(vld1q_f32(src + i + 4), vb), vz));
                vst1q_f32(src + i + 8, vmaxq_f32(vaddq_f32(vld1q_f32(src + i + 8), vb), vz));
                vst1q_f32(src + i + 12, vmaxq_f32(vaddq_f32(vld1q_f32(src + i + 12), vb), vz));
            }
            for (; i + 4 <= j.hw3; i += 4)
                vst1q_f32(src + i, vmaxq_f32(vaddq_f32(vld1q_f32(src + i), vb), vz));
            for (; i < j.hw3; ++i)
                src[i] = std::max(src[i] + b, 0.f);
            vDSP_mtrans(src, 1, j.feat + size_t((c + k) * sub_freq) * size_t(j.h3), 1, size_t(sub_freq), size_t(j.h3));
        }
    }
}

bool valid_subsampling_weights(const Subsampling &s) {
    // Conv 0 comes in exactly one of its two forms, so the packed one can never disagree with the plain one.
    const bool conv0 = s.c0_wb.empty()
                           ? s.c0_w.size() == size_t(sub_channels) * 9 && s.c0_b.size() == size_t(sub_channels)
                           : s.c0_wb.size() == size_t(sub_channels) * conv0_taps && s.c0_w.empty() && s.c0_b.empty();
    return conv0 &&
           s.c2_w.size() == size_t(sub_channels) * 9 && s.c2_b.size() == size_t(sub_channels) &&
           s.c3_w.size() == size_t(sub_channels) * size_t(sub_channels) && s.c3_b.size() == size_t(sub_channels) &&
           s.c5_w.size() == size_t(sub_channels) * 9 && s.c5_b.size() == size_t(sub_channels) &&
           s.c6_w.size() == size_t(sub_channels) * size_t(sub_channels) && s.c6_b.size() == size_t(sub_channels) &&
           s.out_w.size() == size_t(d_model) * size_t(sub_channels) * size_t(sub_freq) &&
           s.out_b.size() == size_t(d_model);
}

} // namespace

std::vector<float> slaney_filterbank() {
    constexpr double sp = 200.0 / 3, min_log_hz = 1000, min_log_mel = min_log_hz / sp;
    const double log_step = std::log(6.4) / 27;
    const auto to_mel = [&](double hz) {
        return hz >= min_log_hz ? min_log_mel + std::log(hz / min_log_hz) / log_step : hz / sp;
    };
    const auto to_hz = [&](double m) {
        return m >= min_log_mel ? min_log_hz * std::exp(log_step * (m - min_log_mel)) : sp * m;
    };
    std::array<double, mels + 2> edges{};
    const double top = to_mel(8000), step = top / double(mels + 1);
    for (int i = 0; i < mels + 2; ++i)
        edges[size_t(i)] = to_hz(i == mels + 1 ? top : double(i) * step);
    std::vector<float> bank(size_t(mels) * bins);
    for (int m = 0; m < mels; ++m) {
        const double lo = edges[size_t(m)], mid = edges[size_t(m) + 1], hi = edges[size_t(m) + 2];
        for (int k = 0; k < bins; ++k) {
            const double f = double(k) * 16000.0 / n_fft;
            const double rising = (f - lo) / (mid - lo), falling = (hi - f) / (hi - mid);
            const float w = float(std::max(0.0, std::min(rising, falling)));
            bank[size_t(m) * bins + size_t(k)] = float(double(w) * (2.0 / (hi - lo)));
        }
    }
    return bank;
}

std::vector<float> hann_window() {
    std::vector<float> w(n_fft, 0.f);
    for (int i = 0; i < window; ++i)
        w[size_t(i)] = float(0.5 - 0.5 * std::cos(2 * M_PI * i / window));
    return w;
}

std::vector<float> padded_signal(const float *samples, int n, int &frames) {
    std::vector<float> padded;
    pad_signal(samples, n, frames, padded);
    return padded;
}

const std::vector<float> &compute_mel(const float *samples, int n, const std::vector<float> &filterbank,
                                      const std::vector<float> &hann, int &out_frames, MelScratch &sc) {
    if (filterbank.size() != size_t(mels) * size_t(bins) || hann.size() != size_t(n_fft))
        throw std::invalid_argument("parakeet: invalid mel filterbank or Hann window size");
    constexpr int pad = n_fft / 2;
    if (!samples || n <= pad)
        throw std::invalid_argument("parakeet: clip too short for reflect padding");

    // Incremental STFT + log-mel reuse: any frame f whose 512-sample support lies strictly inside the bit-identical
    // input prefix (same > pad and f * hop + 2 * pad <= pad + same) has bit-identical power[f] and pre-norm logmel[f].
    size_t same = 0;
    if (sc.prev_len > pad && sc.cached_frames > 0 && sc.prev_samples.size() >= size_t(sc.prev_len) &&
        sc.prev_fb == filterbank.data() && sc.prev_hann == hann.data()) {
        const size_t lim = std::min(size_t(n), size_t(sc.prev_len));
        const auto *cur_bits = reinterpret_cast<const uint32_t *>(samples);
        const auto *prev_bits = reinterpret_cast<const uint32_t *>(sc.prev_samples.data());
        while (same + 4 <= lim) {
            const uint32x4_t eq = vceqq_u32(vld1q_u32(cur_bits + same), vld1q_u32(prev_bits + same));
            if (vminvq_u32(eq) == 0u)
                break;
            same += 4;
        }
        while (same < lim && cur_bits[same] == prev_bits[same])
            ++same;
    }

    const int frames = (n + 2 * pad - window + hop) / hop;
    out_frames = frames;
    const size_t count = size_t(frames);
    const size_t reusable = (same == size_t(n) && n == sc.prev_len)
                                ? std::min(count, size_t(sc.cached_frames))
                                : (same > size_t(pad) ? std::min({count, size_t(sc.cached_frames),
                                                                  (same - size_t(pad)) / size_t(hop) + 1})
                                                      : 0);
    // Invalidate cache metadata before mutating scratch buffers so a throwing call never leaves stale state.
    sc.cached_frames = 0;
    sc.prev_len = 0;
    sc.prev_fb = nullptr;
    sc.prev_hann = nullptr;

    // Incremental pre-emphasis & reflect padding: when reusable > 0, padded[0 .. pad + same - 1] is already valid.
    const size_t signal = size_t(n + 2 * pad), total_pad = std::max(signal, size_t((frames - 1) * hop + n_fft));
    float *x = reserve(sc.padded, total_pad) + pad;
    constexpr float minus_preemphasis = -preemphasis;
    if (reusable == 0) {
        x[0] = samples[0];
        vDSP_vsma(samples, 1, &minus_preemphasis, samples + 1, 1, x + 1, 1, size_t(n - 1));
        for (int i = 1; i <= pad; ++i)
            x[-i] = x[i];
    } else if (same < size_t(n)) {
        vDSP_vsma(samples + same - 1, 1, &minus_preemphasis, samples + same, 1, x + same, 1, size_t(n) - same);
    }
    if (reusable < count) {
        for (int i = 1; i <= pad; ++i)
            x[n - 1 + i] = x[n - 1 - i];
        std::fill(sc.padded.data() + signal, sc.padded.data() + total_pad, 0.f);
    }

    // One FFT per uncached frame via vDSP_fft_zrip, writing to power [frames][bins], followed by mel filterbank
    // projection + log into cached [frames][mels] rows in sc.mel_mf.
    constexpr int half = n_fft / 2;
    float *power = reserve(sc.power, count * size_t(bins));
    const size_t total = count * size_t(mels);
    float *logmel = reserve(sc.mel_mf, total);
    const size_t dirty = count - reusable;

    if (dirty > 0) {
        const FFTSetup setup = fft512_setup();
        static const size_t stft_lanes = std::min<size_t>(simd::perf_lanes(), max_stem_lanes);

        struct StftJob {
            const float *padded;
            const float *hann;
            float *power;
            FFTSetup setup;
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
            alignas(64) std::array<float, n_fft + 4> split_buf{};
            DSPSplitComplex split{split_buf.data(), split_buf.data() + half + 4};
            constexpr float quarter = 0.25f;
            for (size_t f = begin; f < end; ++f) {
                const float *xp = j.padded + f * size_t(hop);
                vDSP_vmul(xp, 2, j.hann, 2, split.realp, 1, half);
                vDSP_vmul(xp + 1, 2, j.hann + 1, 2, split.imagp, 1, half);
                vDSP_fft_zrip(j.setup, &split, 1, 9, kFFTDirection_Forward);
                const float dc = 0.5f * split.realp[0], nyquist = 0.5f * split.imagp[0];
                float *row = j.power + f * size_t(bins);
                vDSP_zvmags(&split, 1, row, 1, half);
                vDSP_vsmul(row, 1, &quarter, row, 1, half);
                row[0] = dc * dc;
                row[half] = nyquist * nyquist;
            }
        };
        if (stft_lanes > 1 && dirty >= 160) {
            StftJob job{sc.padded.data(), hann.data(), power, setup, reusable, count,
                        (dirty + stft_lanes - 1) / stft_lanes};
            dispatch_apply_f(stft_lanes, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), &job,
                             run_stft_range);
        } else {
            StftJob job{sc.padded.data(), hann.data(), power, setup, reusable, count, dirty};
            run_stft_range(&job, 0);
        }

        // logmel[gemm_begin..count)[mels] = power[gemm_begin..count)[bins] * filterbank^T[bins][mels].
        // Keep M >= 2 so Accelerate stays on the same AMX sgemm reduction kernel as full calls (M=1 dispatches to
        // sgemv), preserving bit-exact incremental prefix reuse.
        const size_t gemm_begin = (dirty == 1 && reusable > 0) ? reusable - 1 : reusable;
        const size_t gemm_dirty = count - gemm_begin;
        float *lm_dirty = logmel + gemm_begin * size_t(mels);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, int(gemm_dirty), mels, bins, 1.f,
                    power + gemm_begin * size_t(bins), bins, filterbank.data(), bins, 0.f, lm_dirty, mels);
        const size_t dirty_elems = gemm_dirty * size_t(mels);
        const float guard = log_guard;
        vDSP_vsadd(lm_dirty, 1, &guard, lm_dirty, 1, dirty_elems);
        for (size_t off = 0; off < dirty_elems;) {
            const int chunk = int(std::min<size_t>(dirty_elems - off, size_t(std::numeric_limits<int>::max())));
            vvlogf(lm_dirty + off, lm_dirty + off, &chunk);
            off += size_t(chunk);
        }
    }

    // Per-mel-bin population mean/std normalization directly on [frames][mels] -> sc.mel [frames][mels] with FP64
    // NEON accumulation (zero transpose, fused non-finite check).
    alignas(64) double sum_d[mels]{};
    alignas(64) double sq_d[mels]{};
    for (size_t f = 0; f < count; ++f) {
        const float *row = logmel + f * size_t(mels);
        for (int m = 0; m < mels; m += 8) {
            const float32x4_t v0 = vld1q_f32(row + m);
            const float32x4_t v1 = vld1q_f32(row + m + 4);
            vst1q_f64(sum_d + m, vaddq_f64(vld1q_f64(sum_d + m), vcvt_f64_f32(vget_low_f32(v0))));
            vst1q_f64(sum_d + m + 2, vaddq_f64(vld1q_f64(sum_d + m + 2), vcvt_high_f64_f32(v0)));
            vst1q_f64(sum_d + m + 4, vaddq_f64(vld1q_f64(sum_d + m + 4), vcvt_f64_f32(vget_low_f32(v1))));
            vst1q_f64(sum_d + m + 6, vaddq_f64(vld1q_f64(sum_d + m + 6), vcvt_high_f64_f32(v1)));
        }
    }
    alignas(64) float mean_f[mels];
    const double inv_n = 1.0 / double(frames);
    for (int m = 0; m < mels; ++m)
        mean_f[m] = float(sum_d[m] * inv_n);

    for (size_t f = 0; f < count; ++f) {
        const float *row = logmel + f * size_t(mels);
        for (int m = 0; m < mels; m += 8) {
            const float32x4_t d0 = vsubq_f32(vld1q_f32(row + m), vld1q_f32(mean_f + m));
            const float32x4_t d1 = vsubq_f32(vld1q_f32(row + m + 4), vld1q_f32(mean_f + m + 4));
            const float64x2_t d0l = vcvt_f64_f32(vget_low_f32(d0)), d0h = vcvt_high_f64_f32(d0);
            const float64x2_t d1l = vcvt_f64_f32(vget_low_f32(d1)), d1h = vcvt_high_f64_f32(d1);
            vst1q_f64(sq_d + m, vfmaq_f64(vld1q_f64(sq_d + m), d0l, d0l));
            vst1q_f64(sq_d + m + 2, vfmaq_f64(vld1q_f64(sq_d + m + 2), d0h, d0h));
            vst1q_f64(sq_d + m + 4, vfmaq_f64(vld1q_f64(sq_d + m + 4), d1l, d1l));
            vst1q_f64(sq_d + m + 6, vfmaq_f64(vld1q_f64(sq_d + m + 6), d1h, d1h));
        }
    }
    alignas(64) float inv_std[mels];
    for (int m = 0; m < mels; ++m)
        inv_std[m] = float(1.0 / (std::sqrt(sq_d[m] * inv_n) + double(norm_eps)));

    sc.mel.resize(total);
    float *out = sc.mel.data();
    const uint32x4_t exp_mask = vdupq_n_u32(0x7F800000u);
    uint32x4_t bad = vdupq_n_u32(0u);
    for (size_t f = 0; f < count; ++f) {
        const float *row = logmel + f * size_t(mels);
        float *dst = out + f * size_t(mels);
        for (int m = 0; m < mels; m += 16) {
            const float32x4_t y0 =
                vmulq_f32(vsubq_f32(vld1q_f32(row + m), vld1q_f32(mean_f + m)), vld1q_f32(inv_std + m));
            const float32x4_t y1 =
                vmulq_f32(vsubq_f32(vld1q_f32(row + m + 4), vld1q_f32(mean_f + m + 4)), vld1q_f32(inv_std + m + 4));
            const float32x4_t y2 =
                vmulq_f32(vsubq_f32(vld1q_f32(row + m + 8), vld1q_f32(mean_f + m + 8)), vld1q_f32(inv_std + m + 8));
            const float32x4_t y3 =
                vmulq_f32(vsubq_f32(vld1q_f32(row + m + 12), vld1q_f32(mean_f + m + 12)), vld1q_f32(inv_std + m + 12));
            vst1q_f32(dst + m, y0);
            vst1q_f32(dst + m + 4, y1);
            vst1q_f32(dst + m + 8, y2);
            vst1q_f32(dst + m + 12, y3);
            bad = vorrq_u32(bad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(y0), exp_mask), exp_mask));
            bad = vorrq_u32(bad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(y1), exp_mask), exp_mask));
            bad = vorrq_u32(bad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(y2), exp_mask), exp_mask));
            bad = vorrq_u32(bad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(y3), exp_mask), exp_mask));
        }
    }
    // A NaN/Inf sample, or one whose power overflows float32, makes whole mel bins non-finite.
    if (vmaxvq_u32(bad) != 0u)
        throw std::invalid_argument("parakeet: audio samples must be finite and within float32 power range");

    float *prev_dst = reserve(sc.prev_samples, size_t(n));
    if (same < size_t(n))
        std::copy_n(samples + same, size_t(n) - same, prev_dst + same);
    sc.prev_len = n;
    sc.cached_frames = frames;
    sc.prev_fb = filterbank.data();
    sc.prev_hann = hann.data();
    return sc.mel;
}

std::vector<float> compute_mel(const float *samples, int n, const std::vector<float> &filterbank,
                               const std::vector<float> &hann, int &out_frames) {
    MelScratch scratch;
    compute_mel(samples, n, filterbank, hann, out_frames, scratch);
    return std::move(scratch.mel);
}

MelFrontend::MelFrontend() : filterbank(slaney_filterbank()), hann(hann_window()) {}

const std::vector<float> &MelFrontend::compute(const float *samples, int n, int &out_frames, MelScratch &scratch) const {
    return compute_mel(samples, n, filterbank, hann, out_frames, scratch);
}

std::vector<float> MelFrontend::compute(const float *samples, int n, int &out_frames) const {
    return compute_mel(samples, n, filterbank, hann, out_frames);
}

std::vector<float> relative_positions(int t) {
    if (t <= 0)
        throw std::invalid_argument("parakeet: position length t must be positive");
    const int len = 2 * t - 1;
    const float inv_sqrt_d = 1.f / std::sqrt(float(head_dim));
    std::array<float, d_model / 2> inv_freq{};
    const double step = -std::log(10000.0) / double(d_model);
    for (int i = 0; i < d_model / 2; ++i)
        inv_freq[size_t(i)] = float(std::exp(double(2 * i) * step));
    std::vector<float> out(size_t(len) * size_t(d_model));
    for (int p = 0; p < len; ++p) {
        const float pos = float(t - 1 - p);
        float *row = out.data() + size_t(p) * size_t(d_model);
        for (int i = 0; i < d_model / 2; ++i) {
            const float angle = pos * inv_freq[size_t(i)];
            row[2 * i] = std::sin(angle) * inv_sqrt_d;
            row[2 * i + 1] = std::cos(angle) * inv_sqrt_d;
        }
    }
    return out;
}

std::vector<float> planar_positions(int t) {
    const int len = 2 * t - 1;
    const auto row_major = relative_positions(t);
    std::vector<float> planar(size_t(d_model) * size_t(len));
    vDSP_mtrans(row_major.data(), 1, planar.data(), 1, size_t(d_model), size_t(len));
    return planar;
}

const std::vector<float> &Subsampling::run(const float *mel, int frames, Scratch &sc, int &out_t) const {
    if (!valid_subsampling_weights(*this))
        throw std::invalid_argument("parakeet: invalid subsampling weights");
    if (frames < 0 || (frames > 0 && !mel))
        throw std::invalid_argument("parakeet: invalid mel input to subsampling");
    if (frames == 0) {
        out_t = 0;
        sc.planar.clear();
        return sc.planar;
    }

    // Conv 0 (1 -> 256, 3x3 stride 2 pad 1 + ReLU) via NEON im2col + sgemm, fused with conv 2 (depthwise 3x3 stride 2),
    // followed by fused conv 3 (1x1 + bias + ReLU) + conv 5 (depthwise 3x3 stride 2), and fused conv 6 + repack:
    // every large intermediate ([256][h1][64], [256][h2][32], [256][h3][16]) is produced a 16-channel block at a time
    // per P-core lane and consumed while still L2-resident instead of being spilled to DRAM.
    const int h1 = (frames + 1) / 2, w1 = mels / 2; // 64
    const int h2 = (h1 + 1) / 2, w2 = w1 / 2;       // 32
    const int h3 = (h2 + 1) / 2, w3 = w2 / 2;       // 16
    const int hw1 = h1 * w1, hw2 = h2 * w2, hw3 = h3 * w3;
    float *col = reserve(sc.b, std::max(size_t(conv0_taps) * size_t(hw1), size_t(sub_channels) * size_t(hw3)));
    std::fill_n(col + 9 * size_t(hw1), size_t(hw1), 1.f);
    std::array<float, size_t(sub_channels) * conv0_taps> packed; // [256][9 taps + bias], used for the plain form only
    const float *w0 = c0_wb.data();
    if (c0_wb.empty()) {
        pack_conv0(c0_w.data(), c0_b.data(), packed.data());
        w0 = packed.data();
    }
    const float32x4_t vz = vdupq_n_f32(0.f);
    for (int oh = 0; oh < h1; ++oh) {
        const int ih_base = oh * 2 - 1;
        const int row_base = oh * w1;
        for (int kh = 0; kh < 3; ++kh) {
            const int ih = ih_base + kh;
            float *c0 = col + size_t(kh * 3 + 0) * size_t(hw1) + size_t(row_base);
            float *c1 = col + size_t(kh * 3 + 1) * size_t(hw1) + size_t(row_base);
            float *c2 = col + size_t(kh * 3 + 2) * size_t(hw1) + size_t(row_base);
            if (ih < 0 || ih >= frames) {
                std::fill_n(c0, w1, 0.f);
                std::fill_n(c1, w1, 0.f);
                std::fill_n(c2, w1, 0.f);
                continue;
            }
            const float *mrow = mel + size_t(ih) * mels;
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
    float *x2 = reserve(sc.a, size_t(sub_channels) * size_t(hw2));
    static const size_t stem_lanes = std::min<size_t>(simd::perf_lanes(), max_stem_lanes);
    float *blk = reserve(sc.block, stem_lanes * size_t(conv0_block) * size_t(hw1));
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

    StemJob stem_job{w0, col, c2_w.data(), c2_b.data(), blk, x2, h1, w1, hw1, hw2, stem_lanes};
    if (stem_lanes == 1)
        stem_lane(&stem_job, 0);
    else
        dispatch_apply_f(stem_lanes, q, &stem_job, stem_lane);

    // Conv 3 (pointwise 1x1 + bias + ReLU) fused with conv 5 (depthwise 3x3 s2) -> x5 in sc.b [256][hw3].
    float *x5 = sc.b.data();
    Conv35Job c35_job{c3_w.data(), c3_b.data(), c5_w.data(), c5_b.data(), x2, blk, x5, h2, w2, hw2, hw3, stem_lanes};
    if (stem_lanes == 1)
        conv35_lane(&c35_job, 0);
    else
        dispatch_apply_f(stem_lanes, q, &c35_job, conv35_lane);

    // Conv 6 (pointwise 1x1 + bias + ReLU) fused with repack [C=256][T=h3][F=16] -> feat [4096][T=h3] in sc.a.
    out_t = h3;
    const size_t t = size_t(out_t);
    float *feat = sc.a.data();
    Conv6RepackJob c6_job{c6_w.data(), c6_b.data(), x5, blk, feat, h3, hw3, stem_lanes};
    if (stem_lanes == 1)
        conv6_repack_lane(&c6_job, 0);
    else
        dispatch_apply_f(stem_lanes, q, &c6_job, conv6_repack_lane);

    // planar = out_w * feat + out_b
    sc.planar.resize(size_t(d_model) * t);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, d_model, out_t, feat_dim, 1.f, out_w.data(), feat_dim, feat,
                out_t, 0.f, sc.planar.data(), out_t);
    for (int c = 0; c < d_model; ++c) {
        float *row = sc.planar.data() + size_t(c) * t;
        vDSP_vsadd(row, 1, out_b.data() + c, row, 1, t);
    }
    return sc.planar;
}

Subsampling load_subsampling(SafetensorsFile &st) {
    Subsampling sub{};
    {
        const auto w = st.take_f32("encoder.pre_encode.conv.0.weight", {sub_channels, 3, 3, 1});
        const auto b = st.take_f32("encoder.pre_encode.conv.0.bias", {sub_channels});
        sub.c0_wb.resize(size_t(sub_channels) * conv0_taps);
        pack_conv0(w.data(), b.data(), sub.c0_wb.data());
    }
    sub.c2_w = st.take_f32("encoder.pre_encode.conv.2.weight", {sub_channels, 3, 3, 1});
    sub.c2_b = st.take_f32("encoder.pre_encode.conv.2.bias", {sub_channels});
    sub.c3_w = st.take_f32("encoder.pre_encode.conv.3.weight", {sub_channels, 1, 1, sub_channels});
    sub.c3_b = st.take_f32("encoder.pre_encode.conv.3.bias", {sub_channels});
    sub.c5_w = st.take_f32("encoder.pre_encode.conv.5.weight", {sub_channels, 3, 3, 1});
    sub.c5_b = st.take_f32("encoder.pre_encode.conv.5.bias", {sub_channels});
    sub.c6_w = st.take_f32("encoder.pre_encode.conv.6.weight", {sub_channels, 1, 1, sub_channels});
    sub.c6_b = st.take_f32("encoder.pre_encode.conv.6.bias", {sub_channels});
    // Rounded to FP16 values, as the stem has always used them, and kept as float32: widening 8 MB of FP16 on every
    // call cost run() half of its output layer.
    sub.out_w = st.take_f32("encoder.pre_encode.out.weight", {d_model, sub_channels * sub_freq});
    std::vector<float16_t> half(size_t{feat_dim});
    for (size_t r = 0; r < size_t(d_model); ++r) {
        float *row = sub.out_w.data() + r * size_t(feat_dim);
        if (!to_f16(row, half.data(), half.size()))
            throw std::runtime_error("parakeet: encoder.pre_encode.out.weight exceeds the FP16 range");
        f16_to_f32(half.data(), row, half.size());
    }
    sub.out_b = st.take_f32("encoder.pre_encode.out.bias", {d_model});
    return sub;
}

} // namespace dictate::parakeet
