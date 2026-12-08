#include "asr/parakeet/frontend.hpp"

#include "asr/int8_gemv.hpp"

#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <arm_neon.h>
#include <array>
#include <cmath>
#include <dispatch/dispatch.h>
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
// Channels of conv 0 computed per sgemm: 16 x h1 x 64 floats are 1.8 MB for the longest ANE chunk.
constexpr int conv0_block = 16;
constexpr int conv0_taps = 10; // 3x3 kernel + bias
// Past 4 lanes waking the workers costs more than the shorter shares save (see int8_gemv.cpp).
constexpr size_t max_stem_lanes = 4;
static_assert(sub_channels % conv0_block == 0);
static_assert(mels == 128 && sub_freq == 16, "the stem halves 128 mel bins three times");

// One output of depthwise_3x3_s2, with the zero padding handled per tap.
template <bool ReluIn>
float dw_pixel(const float *src, int h_in, int w_in, const float *k, float b, int oh, int ow) {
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
                acc += (ReluIn ? std::max(srow[iw], 0.f) : srow[iw]) * krow[kw];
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
// where h_out = (h_in + 1) / 2 and w_out = (w_in + 1) / 2. With ReluIn the input is taken as max(in, 0), which
// applies the ReLU of the layer before while its output is being read instead of in a pass of its own.
template <bool ReluIn>
void depthwise_3x3_s2(const float *in, int channels, int h_in, int w_in, const float *weight, const float *bias,
                      float *out) {
    const int h_out = (h_in + 1) / 2, w_out = (w_in + 1) / 2;
    for (int c = 0; c < channels; ++c) {
        const float *src = in + size_t(c) * size_t(h_in) * size_t(w_in);
        const float *k = weight + size_t(c) * 9;
        float *dst = out + size_t(c) * size_t(h_out) * size_t(w_out);
        const float b = bias[c];
        const float32x4_t vb = vdupq_n_f32(b);
        const auto taps = [](const float *at) {
            auto v = vld2q_f32(at);
            if constexpr (ReluIn) {
                v.val[0] = vmaxq_f32(v.val[0], vdupq_n_f32(0.f));
                v.val[1] = vmaxq_f32(v.val[1], vdupq_n_f32(0.f));
            }
            return v;
        };
        for (int oh = 0; oh < h_out; ++oh) {
            float *drow = dst + size_t(oh) * size_t(w_out);
            const bool interior_h = (oh > 0 && oh * 2 + 1 < h_in);
            if (!interior_h) {
                for (int ow = 0; ow < w_out; ++ow)
                    drow[ow] = dw_pixel<ReluIn>(src, h_in, w_in, k, b, oh, ow);
                continue;
            }
            const float *r0 = src + size_t(oh * 2 - 1) * size_t(w_in);
            const float *r1 = src + size_t(oh * 2) * size_t(w_in);
            const float *r2 = src + size_t(oh * 2 + 1) * size_t(w_in);
            drow[0] = dw_pixel<ReluIn>(src, h_in, w_in, k, b, oh, 0);
            int ow = 1;
            // NEON 4-wide branchless interior: vld2q_f32 reads 8 floats from off2 (ow*2+1..ow*2+8).
            for (; ow + 4 <= w_out && ow * 2 + 8 < w_in; ow += 4) {
                const size_t off0 = size_t(ow * 2 - 1);
                const size_t off2 = size_t(ow * 2 + 1);
                float32x4_t acc = vb;
                const auto a0 = taps(r0 + off0);
                const auto b0 = taps(r0 + off2);
                acc = vfmaq_n_f32(acc, a0.val[0], k[0]);
                acc = vfmaq_n_f32(acc, a0.val[1], k[1]);
                acc = vfmaq_n_f32(acc, b0.val[0], k[2]);
                const auto a1 = taps(r1 + off0);
                const auto b1 = taps(r1 + off2);
                acc = vfmaq_n_f32(acc, a1.val[0], k[3]);
                acc = vfmaq_n_f32(acc, a1.val[1], k[4]);
                acc = vfmaq_n_f32(acc, b1.val[0], k[5]);
                const auto a2 = taps(r2 + off0);
                const auto b2 = taps(r2 + off2);
                acc = vfmaq_n_f32(acc, a2.val[0], k[6]);
                acc = vfmaq_n_f32(acc, a2.val[1], k[7]);
                acc = vfmaq_n_f32(acc, b2.val[0], k[8]);
                vst1q_f32(drow + ow, acc);
            }
            for (; ow < w_out; ++ow)
                drow[ow] = dw_pixel<ReluIn>(src, h_in, w_in, k, b, oh, ow);
        }
    }
}

void pointwise_relu(const float *in, int spatial, const float *weight, const float *bias, float *out) {
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, sub_channels, spatial, sub_channels, 1.f, weight,
                sub_channels, in, spatial, 0.f, out, spatial);
    constexpr float zero = 0.f;
    for (int c = 0; c < sub_channels; ++c) {
        float *row = out + size_t(c) * size_t(spatial);
        vDSP_vsadd(row, 1, bias + c, row, 1, size_t(spatial));
        vDSP_vthres(row, 1, &zero, row, 1, size_t(spatial));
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
        depthwise_3x3_s2<true>(x1, conv0_block, j.h1, j.w1, j.c2_w + size_t(c) * 9, j.c2_b + c,
                               j.x2 + size_t(c) * size_t(j.hw2));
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

    // Incremental STFT reuse: any frame f whose 512-sample support lies strictly inside the bit-identical input
    // prefix (same > pad and f * hop + 2 * pad <= pad + same) has bit-identical power[f].
    size_t same = 0;
    if (sc.prev_len > pad && sc.cached_frames > 0 && sc.prev_samples.size() >= size_t(sc.prev_len)) {
        const size_t lim = std::min(size_t(n), size_t(sc.prev_len));
        const auto *cur_bits = reinterpret_cast<const uint32_t *>(samples);
        const auto *prev_bits = reinterpret_cast<const uint32_t *>(sc.prev_samples.data());
        while (same < lim && cur_bits[same] == prev_bits[same])
            ++same;
    }

    int frames = 0;
    pad_signal(samples, n, frames, sc.padded);
    out_frames = frames;
    const size_t count = size_t(frames);
    const size_t reusable = (same == size_t(n) && n == sc.prev_len)
                                ? std::min(count, size_t(sc.cached_frames))
                                : (same > size_t(pad) ? std::min({count, size_t(sc.cached_frames),
                                                                  (same - size_t(pad)) / size_t(hop) + 1})
                                                      : 0);
    // Invalidate cache metadata before mutating `power` so a throwing call never leaves stale state.
    sc.cached_frames = 0;
    sc.prev_len = 0;

    // One FFT per uncached frame via vDSP_fft_zrip, writing to power [frames][bins].
    // Matches NeMo AudioToMelSpectrogramPreprocessor: power = re^2 + im^2.
    constexpr int half = n_fft / 2;
    float *power = reserve(sc.power, count * size_t(bins));
    const FFTSetup setup = fft512_setup();
    static const size_t stft_lanes = std::min<size_t>(simd::perf_lanes(), max_stem_lanes);
    const size_t dirty = count - reusable;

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
            const float *x = j.padded + f * size_t(hop);
            vDSP_vmul(x, 2, j.hann, 2, split.realp, 1, half);
            vDSP_vmul(x + 1, 2, j.hann + 1, 2, split.imagp, 1, half);
            vDSP_fft_zrip(j.setup, &split, 1, 9, kFFTDirection_Forward);
            const float dc = 0.5f * split.realp[0], nyquist = 0.5f * split.imagp[0];
            float *row = j.power + f * size_t(bins);
            vDSP_zvmags(&split, 1, row, 1, half);
            vDSP_vsmul(row, 1, &quarter, row, 1, half);
            row[0] = dc * dc;
            row[half] = nyquist * nyquist;
        }
    };
    if (dirty > 0) {
        if (stft_lanes > 1 && dirty >= 640) {
            StftJob job{sc.padded.data(), hann.data(), power, setup, reusable, count,
                        (dirty + stft_lanes - 1) / stft_lanes};
            dispatch_apply_f(stft_lanes, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), &job, run_stft_range);
        } else {
            StftJob job{sc.padded.data(), hann.data(), power, setup, reusable, count, dirty};
            run_stft_range(&job, 0);
        }
    }

    // mel_mf [mels][frames] = filterbank [mels][bins] * power^T [bins][frames]
    const size_t total = size_t(mels) * count;
    float *mel_mf = reserve(sc.mel_mf, total);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, mels, frames, bins, 1.f, filterbank.data(), bins, power, bins,
                0.f, mel_mf, frames);
    const float guard = log_guard;
    vDSP_vsadd(mel_mf, 1, &guard, mel_mf, 1, total);
    const int total_mel = int(total);
    vvlogf(mel_mf, mel_mf, &total_mel);

    // Per-mel-bin population mean/std normalization: each row is shifted by its mean, so the variance is the mean
    // square of what is left (no cancellation between a large mean square and a large squared mean).
    for (int m = 0; m < mels; ++m) {
        float *row = mel_mf + size_t(m) * count;
        float mean = 0.f, sum_sq = 0.f;
        vDSP_meanv(row, 1, &mean, count);
        const float shift = -mean;
        vDSP_vsadd(row, 1, &shift, row, 1, count);
        vDSP_svesq(row, 1, &sum_sq, count);
        const float inv_std = 1.f / (std::sqrt(sum_sq / float(frames)) + norm_eps);
        vDSP_vsmul(row, 1, &inv_std, row, 1, count);
    }
    sc.mel.resize(total);
    vDSP_mtrans(mel_mf, 1, sc.mel.data(), 1, count, size_t(mels));
    // A NaN/Inf sample, or one whose power overflows float32, makes whole mel bins non-finite.
    if (!all_finite(sc.mel.data(), sc.mel.size()))
        throw std::invalid_argument("parakeet: audio samples must be finite and within float32 power range");

    float *prev_dst = reserve(sc.prev_samples, size_t(n));
    if (same < size_t(n))
        std::copy_n(samples + same, size_t(n) - same, prev_dst + same);
    sc.prev_len = n;
    sc.cached_frames = frames;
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

    // Conv 0 (1 -> 256, 3x3 stride 2 pad 1 + ReLU) via im2col + sgemm, fused with conv 2 (depthwise 3x3 stride 2):
    // the [256][h1][64] activation between them is the largest of the stem (29 MB for 8.8 s), so it is produced a
    // block of channels at a time and consumed while still in the L2 cache instead of being stored whole. A tenth
    // im2col row of ones carries the bias through the sgemm, and conv 2 applies the ReLU as it reads. The blocks are
    // independent, so they are shared out among the P-cores.
    const int h1 = (frames + 1) / 2, w1 = mels / 2; // 64
    const int h2 = (h1 + 1) / 2, w2 = w1 / 2;
    const int hw1 = h1 * w1, hw2 = h2 * w2;
    float *col = reserve(sc.b, std::max(size_t(conv0_taps) * size_t(hw1), size_t(sub_channels) * size_t(hw2)));
    std::fill_n(col + 9 * size_t(hw1), size_t(hw1), 1.f);
    std::array<float, size_t(sub_channels) * conv0_taps> packed; // [256][9 taps + bias], used for the plain form only
    const float *w0 = c0_wb.data();
    if (c0_wb.empty()) {
        pack_conv0(c0_w.data(), c0_b.data(), packed.data());
        w0 = packed.data();
    }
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
            c0[0] = 0.f;
            c1[0] = mrow[0];
            c2[0] = mrow[1];
            for (int ow = 1; ow < w1 - 1; ++ow) {
                const int iw = ow * 2;
                c0[ow] = mrow[iw - 1];
                c1[ow] = mrow[iw];
                c2[ow] = mrow[iw + 1];
            }
            // ow = w1 - 1 (iw = 126): iw+1 = 127 < 128
            c0[w1 - 1] = mrow[mels - 3];
            c1[w1 - 1] = mrow[mels - 2];
            c2[w1 - 1] = mrow[mels - 1];
        }
    }
    float *x2 = reserve(sc.a, size_t(sub_channels) * size_t(hw2));
    static const size_t stem_lanes = std::min<size_t>(simd::perf_lanes(), max_stem_lanes);
    float *x1 = reserve(sc.block, stem_lanes * size_t(conv0_block) * size_t(hw1));
    StemJob job{w0, col, c2_w.data(), c2_b.data(), x1, x2, h1, w1, hw1, hw2, stem_lanes};
    if (stem_lanes == 1)
        stem_lane(&job, 0);
    else
        dispatch_apply_f(stem_lanes, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), &job, stem_lane);

    // Conv 3 (pointwise 1x1 + ReLU) -> conv 5 (depthwise 3x3 s2, no ReLU) -> conv 6 (pointwise 1x1 + ReLU)
    float *x3 = sc.b.data(); // [256][hw2]: the im2col columns are spent
    pointwise_relu(x2, hw2, c3_w.data(), c3_b.data(), x3);
    const int h3 = (h2 + 1) / 2, w3 = w2 / 2, hw3 = h3 * w3;
    float *x5 = sc.a.data();
    depthwise_3x3_s2<false>(x3, sub_channels, h2, w2, c5_w.data(), c5_b.data(), x5);
    float *x6 = sc.b.data();
    pointwise_relu(x5, hw3, c6_w.data(), c6_b.data(), x6);

    out_t = h3;
    const size_t t = size_t(out_t);
    // x6 is [C=256][T=h3][F=16]. Repack to [C*F=4096][T=h3] so sgemm produces planar [d_model=1024][T=h3] directly.
    float *feat = sc.a.data();
    for (int c = 0; c < sub_channels; ++c)
        vDSP_mtrans(x6 + size_t(c) * t * size_t(w3), 1, feat + size_t(c * w3) * t, 1, size_t(w3), t);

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
