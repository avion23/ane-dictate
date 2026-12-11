#include "asr/parakeet/frontend.hpp"

#include "asr/dsp_frontend.hpp"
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

constexpr int feat_dim = sub_channels * sub_freq; // 4096 inputs of pre_encode.out
// Channels per block in fused stem stages: 16 x h1 x 64 floats stays L2-resident per lane.
constexpr int conv0_block = 16;
static_assert(sub_channels % conv0_block == 0);
static_assert(mels == 128 && sub_freq == 16, "the stem halves 128 mel bins three times");
static_assert(mels == dsp::mel_bands && n_fft == dsp::mel_n_fft && hop == dsp::mel_hop && bins == dsp::mel_bins);

// Conv 0 + conv 2 of run() for the channel blocks of one lane: block b of the 16 belongs to lane b % lanes, which has
// its own conv 0 buffer x1. The lanes write disjoint channels of x2 and share everything else read-only.
struct StemJob {
    const float *w0, *col, *c2_w, *c2_b;
    float *x1, *x2;
    int h1, w1, hw1, h2, hw2;
    size_t lanes;
};

void stem_lane(void *ctx, size_t lane) {
    const auto &j = *static_cast<const StemJob *>(ctx);
    float *x1 = j.x1 + lane * size_t(conv0_block) * size_t(j.hw1);
    for (int c = int(lane) * conv0_block; c < sub_channels; c += int(j.lanes) * conv0_block) {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, conv0_block, j.hw1, dsp::conv0_taps, 1.f,
                    j.w0 + size_t(c) * dsp::conv0_taps, dsp::conv0_taps, j.col, j.hw1, 0.f, x1, j.hw1);
        dsp::depthwise_3x3_s2_tile<dsp::DwInputAct::relu>(x1, conv0_block, j.h1, j.w1, j.h1, 0, 0, j.h2, j.h2,
                                                          j.c2_w + size_t(c) * 9, j.c2_b + c, nullptr,
                                                          j.x2 + size_t(c) * size_t(j.hw2));
    }
}

// Conv 3 (pointwise 1x1 + bias + ReLU) fused with conv 5 (depthwise 3x3 stride 2) in L2-resident channel blocks.
struct Conv35Job {
    const float *c3_w, *c3_b, *c5_w, *c5_b, *x2;
    float *tmp, *x5;
    int h2, w2, hw2, h3, hw3;
    size_t lanes;
};

void conv35_lane(void *ctx, size_t lane) {
    const auto &j = *static_cast<const Conv35Job *>(ctx);
    float *x3 = j.tmp + lane * size_t(conv0_block) * size_t(j.hw2);
    for (int c = int(lane) * conv0_block; c < sub_channels; c += int(j.lanes) * conv0_block) {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, conv0_block, j.hw2, sub_channels, 1.f,
                    j.c3_w + size_t(c) * size_t(sub_channels), sub_channels, j.x2, j.hw2, 0.f, x3, j.hw2);
        dsp::depthwise_3x3_s2_tile<dsp::DwInputAct::bias_relu>(x3, conv0_block, j.h2, j.w2, j.h2, 0, 0, j.h3, j.h3,
                                                               j.c5_w + size_t(c) * 9, j.c5_b + c, j.c3_b + c,
                                                               j.x5 + size_t(c) * size_t(j.hw3));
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
    const bool conv0 =
        s.c0_wb.empty() ? s.c0_w.size() == size_t(sub_channels) * 9 && s.c0_b.size() == size_t(sub_channels)
                        : s.c0_wb.size() == size_t(sub_channels) * dsp::conv0_taps && s.c0_w.empty() && s.c0_b.empty();
    return conv0 && s.c2_w.size() == size_t(sub_channels) * 9 && s.c2_b.size() == size_t(sub_channels) &&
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
    constexpr int pad = n_fft / 2;
    if (!samples || n <= pad)
        throw std::invalid_argument("parakeet: clip too short for reflect padding");
    frames = (n + 2 * pad - window + hop) / hop;
    const size_t signal = size_t(n + 2 * pad), total = std::max(signal, size_t((frames - 1) * hop + n_fft));
    std::vector<float> padded(total, 0.f);
    float *x = padded.data() + pad;
    x[0] = samples[0];
    constexpr float minus_preemphasis = -preemphasis;
    vDSP_vsma(samples, 1, &minus_preemphasis, samples + 1, 1, x + 1, 1, size_t(n - 1));
    for (int i = 1; i <= pad; ++i) {
        x[-i] = x[i];
        x[n - 1 + i] = x[n - 1 - i];
    }
    return padded;
}

const std::vector<float> &compute_mel(const float *samples, int n, const std::vector<float> &filterbank,
                                      const std::vector<float> &hann, int &out_frames, MelScratch &sc) {
    if (filterbank.size() != size_t(mels) * size_t(bins) || hann.size() != size_t(n_fft))
        throw std::invalid_argument("parakeet: invalid mel filterbank or Hann window size");
    constexpr int pad = n_fft / 2;
    if (!samples || n <= pad)
        throw std::invalid_argument("parakeet: clip too short for reflect padding");
    const int frames = (n + 2 * pad - window + hop) / hop;
    out_frames = frames;
    static constexpr dsp::MelSpec spec{
        preemphasis,
        log_guard,
        norm_eps,
        dsp::PadMode::reflect,
        false,
        pad + 1,
        "parakeet: audio samples must be finite and within float32 power range",
    };
    return dsp::compute_log_mel_512(samples, n, frames, filterbank.data(), hann.data(), spec, sc);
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

    const int h1 = (frames + 1) / 2, w1 = mels / 2; // 64
    const int h2 = (h1 + 1) / 2, w2 = w1 / 2;       // 32
    const int h3 = (h2 + 1) / 2, w3 = w2 / 2;       // 16
    const int hw1 = h1 * w1, hw2 = h2 * w2, hw3 = h3 * w3;
    float *col =
        dsp::reserve_buf(sc.b, std::max(size_t(dsp::conv0_taps) * size_t(hw1), size_t(sub_channels) * size_t(hw3)));
    std::array<float, size_t(sub_channels) * dsp::conv0_taps> packed; // [256][9 taps + bias], used for plain form only
    const float *w0 = c0_wb.data();
    if (c0_wb.empty()) {
        dsp::pack_conv0_weights(c0_w.data(), c0_b.data(), sub_channels, packed.data());
        w0 = packed.data();
    }
    dsp::im2col_3x3_s2_mel(mel, frames, w1, 0, h1, col);

    float *x2 = dsp::reserve_buf(sc.a, size_t(sub_channels) * size_t(hw2));
    static const size_t stem_lanes = std::min<size_t>(simd::perf_lanes(), dsp::max_stem_lanes);
    float *blk = dsp::reserve_buf(sc.block, stem_lanes * size_t(conv0_block) * size_t(hw1));
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

    StemJob stem_job{w0, col, c2_w.data(), c2_b.data(), blk, x2, h1, w1, hw1, h2, hw2, stem_lanes};
    if (stem_lanes == 1)
        stem_lane(&stem_job, 0);
    else
        dispatch_apply_f(stem_lanes, q, &stem_job, stem_lane);

    // Conv 3 (pointwise 1x1 + bias + ReLU) fused with conv 5 (depthwise 3x3 s2) -> x5 in sc.b [256][hw3].
    float *x5 = sc.b.data();
    Conv35Job c35_job{c3_w.data(), c3_b.data(), c5_w.data(), c5_b.data(), x2, blk, x5, h2, w2, hw2, h3, hw3, stem_lanes};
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
        sub.c0_wb.resize(size_t(sub_channels) * dsp::conv0_taps);
        dsp::pack_conv0_weights(w.data(), b.data(), sub_channels, sub.c0_wb.data());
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
