// frontend.cpp is compiled into this test (the whistle library needs the ANE runtime); it calls the new CBLAS API.
#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK
#endif
#include "asr/parakeet/common.hpp"
#include "asr/parakeet/mil_blob.hpp"
#include "asr/parakeet/mil_ir.hpp"
#include "asr/whistle/frontend.cpp"

#include <ane/ane.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
namespace pk = dictate::parakeet;

void check(bool ok, const char *what) {
    if (!ok)
        throw std::runtime_error(std::string("failed: ") + what);
}

template <class Error, class Fn> bool throws(Fn &&fn) {
    try {
        fn();
    } catch (const Error &) {
        return true;
    }
    return false;
}

void write_safetensors(const std::filesystem::path &path, const std::string &header, const std::vector<float> &data) {
    std::ofstream out(path, std::ios::binary);
    const uint64_t len = uint64_t(header.size());
    out.write(reinterpret_cast<const char *>(&len), sizeof(len));
    out.write(header.data(), std::streamsize(header.size()));
    out.write(reinterpret_cast<const char *>(data.data()), std::streamsize(data.size() * sizeof(float)));
}

void test_safetensors() {
    const auto tmp = std::filesystem::temp_directory_path() / "ane-dictate-st-test.safetensors";

    // Intentionally odd header length to prove unaligned data_offset is handled safely under UBSan.
    const std::string hdr =
        R"({"__metadata__":{"fmt":"pt","nested":{"a":[1,2,3]}},"a":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]},"b":{"dtype":"F32","shape":[1],"data_offsets":[16,20]}})";
    check((8 + hdr.size()) % 4 != 0, "unaligned data start");
    write_safetensors(tmp, hdr, {1.5f, -2.25f, 3.0f, 4.75f, 9.5f});

    {
        pk::SafetensorsFile st(tmp.string());
        const auto a = st.take_f32("a", {2, 2});
        check(a.size() == 4 && a[0] == 1.5f && a[1] == -2.25f && a[2] == 3.0f && a[3] == 4.75f, "tensor a values");
        bool threw = false;
        try {
            st.check_consumed();
        } catch (const std::runtime_error &) {
            threw = true;
        }
        check(threw, "unconsumed tensor throws");
        const auto b = st.take_f32("b", {1});
        check(b.size() == 1 && b[0] == 9.5f, "tensor b values");
        st.check_consumed();
    }

    // Wrong shape throws.
    {
        pk::SafetensorsFile st(tmp.string());
        bool threw = false;
        try {
            (void)st.take_f32("a", {4});
        } catch (const std::runtime_error &) {
            threw = true;
        }
        check(threw, "shape mismatch throws");
    }

    // Truncated file throws.
    {
        std::ofstream out(tmp, std::ios::binary);
        const uint64_t len = 100;
        out.write(reinterpret_cast<const char *>(&len), sizeof(len));
        out.write("{}", 2);
    }
    {
        bool threw = false;
        try {
            pk::SafetensorsFile st(tmp.string());
        } catch (const std::runtime_error &) {
            threw = true;
        }
        check(threw, "truncated header throws");
    }

    std::filesystem::remove(tmp);
}

void test_mel() {
    const auto bank = pk::slaney_filterbank();
    const auto hann = pk::hann_window();
    check(bank.size() == size_t(pk::mels) * size_t(pk::bins), "filterbank size");
    check(hann.size() == size_t(pk::n_fft), "hann size");

    std::vector<float> audio(16000);
    for (size_t i = 0; i < audio.size(); ++i)
        audio[i] = 0.25f * std::sin(2.f * float(M_PI) * 440.f * float(i) / 16000.f);
    int frames = 0;
    const auto mel = pk::compute_mel(audio.data(), int(audio.size()), bank, hann, frames);
    check(frames == 101, "1s clip mel frame count");
    check(mel.size() == size_t(frames) * size_t(pk::mels), "mel element count");
    for (const float v : mel)
        check(std::isfinite(v), "mel values finite");

    // Reflect padding reads n_fft / 2 samples past each end, so shorter clips are rejected instead of read out of
    // bounds.
    bool threw = false;
    try {
        (void)pk::compute_mel(audio.data(), pk::n_fft / 2, bank, hann, frames);
    } catch (const std::invalid_argument &) {
        threw = true;
    }
    check(threw, "too-short clip throws");
}

// The log-mel features straight from their definition, in double precision: a direct DFT of each Hann-windowed frame
// of the pre-emphasized, reflect-padded signal, the mel filter bank, log, and per-bin mean / population-std
// normalization. [frames][mels].
std::vector<double> reference_mel(const std::vector<float> &audio, const std::vector<float> &bank,
                                  const std::vector<float> &hann) {
    const int n = int(audio.size()), pad = pk::n_fft / 2;
    const int frames = (n + 2 * pad - pk::window + pk::hop) / pk::hop;
    std::vector<double> x(size_t(n), 0.0);
    x[0] = audio[0];
    for (int i = 1; i < n; ++i)
        x[size_t(i)] = double(audio[size_t(i)]) - double(pk::preemphasis) * double(audio[size_t(i - 1)]);
    const auto padded = [&](int i) -> double { // sample i of the padded signal; zero past its end
        const int j = i - pad;
        if (j < 0)
            return x[size_t(-j)];
        if (j < n)
            return x[size_t(j)];
        return j <= n - 1 + pad ? x[size_t(2 * (n - 1) - j)] : 0.0;
    };
    std::vector<double> cos_table(pk::n_fft), sin_table(pk::n_fft);
    for (int i = 0; i < pk::n_fft; ++i) {
        cos_table[size_t(i)] = std::cos(2.0 * M_PI * i / pk::n_fft);
        sin_table[size_t(i)] = std::sin(2.0 * M_PI * i / pk::n_fft);
    }
    std::vector<double> logmel(size_t(frames) * pk::mels), power(pk::bins);
    for (int f = 0; f < frames; ++f) {
        for (int k = 0; k < pk::bins; ++k) {
            double re = 0.0, im = 0.0;
            for (int i = 0; i < pk::n_fft; ++i) {
                const double v = padded(f * pk::hop + i) * double(hann[size_t(i)]);
                re += v * cos_table[size_t((k * i) % pk::n_fft)];
                im -= v * sin_table[size_t((k * i) % pk::n_fft)];
            }
            power[size_t(k)] = re * re + im * im;
        }
        for (int m = 0; m < pk::mels; ++m) {
            double acc = 0.0;
            for (int k = 0; k < pk::bins; ++k)
                acc += double(bank[size_t(m) * pk::bins + size_t(k)]) * power[size_t(k)];
            logmel[size_t(f) * pk::mels + size_t(m)] = std::log(acc + double(pk::log_guard));
        }
    }
    for (int m = 0; m < pk::mels; ++m) {
        double mean = 0.0, var = 0.0;
        for (int f = 0; f < frames; ++f)
            mean += logmel[size_t(f) * pk::mels + size_t(m)];
        mean /= frames;
        for (int f = 0; f < frames; ++f) {
            const double d = logmel[size_t(f) * pk::mels + size_t(m)] - mean;
            var += d * d;
        }
        const double inv_std = 1.0 / (std::sqrt(var / frames) + double(pk::norm_eps));
        for (int f = 0; f < frames; ++f)
            logmel[size_t(f) * pk::mels + size_t(m)] = (logmel[size_t(f) * pk::mels + size_t(m)] - mean) * inv_std;
    }
    return logmel;
}

std::vector<float> chirp(size_t n, float seed) {
    std::vector<float> audio(n);
    for (size_t i = 0; i < n; ++i) {
        const float t = float(i) / 16000.f;
        audio[i] = 0.2f * std::sin(2.f * float(M_PI) * (220.f + 900.f * t) * t + seed) +
                   0.05f * std::sin(float(i) * (1.3f + seed)) + 0.01f * std::cos(float(i * i % 977));
    }
    return audio;
}

// compute_mel with a MelScratch is the same function as without one: it matches the definition, and reusing the
// scratch across clips of other lengths changes no result and, once it has held the longest clip, allocates nothing.
void test_mel_scratch() {
    const pk::MelFrontend frontend;
    const auto long_clip = chirp(8000, 0.3f), short_clip = chirp(2617, 1.1f); // 2617: frames end mid-hop
    for (const auto *clip : {&long_clip, &short_clip}) {
        int frames = 0;
        const auto mel = frontend.compute(clip->data(), int(clip->size()), frames);
        const auto ref = reference_mel(*clip, frontend.filterbank, frontend.hann);
        check(mel.size() == ref.size() && mel.size() == size_t(frames) * pk::mels, "mel matches reference size");
        double worst = 0.0;
        for (size_t i = 0; i < mel.size(); ++i)
            worst = std::max(worst, std::fabs(double(mel[i]) - ref[i]));
        check(worst < 2e-3, "mel matches the double-precision definition");
    }

    pk::MelScratch scratch;
    int frames = 0;
    const auto fresh_long = frontend.compute(long_clip.data(), int(long_clip.size()), frames);
    const auto fresh_short = frontend.compute(short_clip.data(), int(short_clip.size()), frames);
    const auto &first = frontend.compute(long_clip.data(), int(long_clip.size()), frames, scratch);
    check(&first == &scratch.mel && first == fresh_long, "scratch result equals the one-off result");
    const std::vector<float> *buffers[] = {&scratch.padded, &scratch.power, &scratch.mel_mf, &scratch.mel};
    std::vector<std::pair<const float *, size_t>> before;
    for (const auto *b : buffers)
        before.emplace_back(b->data(), b->capacity());
    check(frontend.compute(short_clip.data(), int(short_clip.size()), frames, scratch) == fresh_short,
          "a shorter clip in a used scratch");
    check(scratch.mel.size() == size_t(frames) * pk::mels, "scratch result has the size of its clip");
    check(frontend.compute(long_clip.data(), int(long_clip.size()), frames, scratch) == fresh_long,
          "the long clip again after a shorter one");
    for (size_t i = 0; i < before.size(); ++i)
        check(buffers[i]->data() == before[i].first && buffers[i]->capacity() == before[i].second,
              "a warmed scratch is not reallocated");
    check(throws<std::invalid_argument>([&] { (void)frontend.compute(nullptr, 1024, frames, scratch); }),
          "null samples throw with a scratch");
    check(pk::padded_signal(long_clip.data(), int(long_clip.size()), frames).size() >=
              size_t(frames - 1) * pk::hop + pk::n_fft,
          "padded_signal covers every frame");
}

// The 8x subsampling stem from its definition, in double precision: three stride-2 3x3 convolutions (the last two
// depthwise + pointwise) with ReLUs, then the linear layer over [channel][frequency] features. planar [d_model][T].
std::vector<double> reference_subsampling(const pk::Subsampling &s, const std::vector<float> &out_w,
                                          const std::vector<float> &mel, int frames, int &out_t) {
    const int ch = pk::sub_channels;
    const auto conv3x3 = [](const std::vector<double> &in, int h, int w, const float *k, double bias, bool relu) {
        const int oh_n = (h + 1) / 2, ow_n = (w + 1) / 2;
        std::vector<double> out(size_t(oh_n) * size_t(ow_n));
        for (int oh = 0; oh < oh_n; ++oh)
            for (int ow = 0; ow < ow_n; ++ow) {
                double acc = bias;
                for (int kh = 0; kh < 3; ++kh)
                    for (int kw = 0; kw < 3; ++kw) {
                        const int ih = 2 * oh - 1 + kh, iw = 2 * ow - 1 + kw;
                        if (ih >= 0 && ih < h && iw >= 0 && iw < w)
                            acc += in[size_t(ih) * size_t(w) + size_t(iw)] * double(k[kh * 3 + kw]);
                    }
                out[size_t(oh) * size_t(ow_n) + size_t(ow)] = relu ? std::max(acc, 0.0) : acc;
            }
        return out;
    };
    const auto pointwise = [](const std::vector<std::vector<double>> &in, const std::vector<float> &w,
                                const std::vector<float> &b) {
        std::vector<std::vector<double>> out(size_t(ch), std::vector<double>(in[0].size()));
        for (int o = 0; o < ch; ++o)
            for (size_t i = 0; i < in[0].size(); ++i) {
                double acc = b[size_t(o)];
                for (int c = 0; c < ch; ++c)
                    acc += double(w[size_t(o) * size_t(ch) + size_t(c)]) * in[size_t(c)][i];
                out[size_t(o)][i] = std::max(acc, 0.0);
            }
        return out;
    };
    const std::vector<double> image(mel.begin(), mel.end());
    const int h1 = (frames + 1) / 2, w1 = pk::mels / 2, h2 = (h1 + 1) / 2, w2 = w1 / 2, h3 = (h2 + 1) / 2, w3 = w2 / 2;
    std::vector<std::vector<double>> x2(static_cast<size_t>(ch)), x5(static_cast<size_t>(ch));
    for (int c = 0; c < ch; ++c) {
        const auto x1 = conv3x3(image, frames, pk::mels, s.c0_w.data() + size_t(c) * 9, s.c0_b[size_t(c)], true);
        x2[size_t(c)] = conv3x3(x1, h1, w1, s.c2_w.data() + size_t(c) * 9, s.c2_b[size_t(c)], false);
    }
    const auto x3 = pointwise(x2, s.c3_w, s.c3_b);
    for (int c = 0; c < ch; ++c)
        x5[size_t(c)] = conv3x3(x3[size_t(c)], h2, w2, s.c5_w.data() + size_t(c) * 9, s.c5_b[size_t(c)], false);
    const auto x6 = pointwise(x5, s.c6_w, s.c6_b);
    out_t = h3;
    const size_t feat = size_t(ch) * size_t(w3);
    std::vector<double> planar(size_t(pk::d_model) * size_t(h3));
    for (int o = 0; o < pk::d_model; ++o)
        for (int t = 0; t < h3; ++t) {
            double acc = s.out_b[size_t(o)];
            for (int c = 0; c < ch; ++c)
                for (int f = 0; f < w3; ++f)
                    acc += double(out_w[size_t(o) * feat + size_t(c) * size_t(w3) + size_t(f)]) *
                           x6[size_t(c)][size_t(t) * size_t(w3) + size_t(f)];
            planar[size_t(o) * size_t(h3) + size_t(t)] = acc;
        }
    return planar;
}

// Subsampling::run keeps out_w in FP16 and widens it a tile at a time. Against the definition evaluated with the same
// FP16 weights only float32 rounding remains; against the FP32 weights the FP16 rounding of out_w adds less than 1e-3
// of the largest output. Odd frame counts exercise the padded last row of every stride-2 layer.
void test_subsampling_fp16() {
    uint32_t state = 12345;
    const auto uniform = [&state](float scale) { // xorshift32 in (-scale, scale)
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return scale * (float(state >> 8) / float(1u << 23) - 1.f);
    };
    const auto filled = [&](size_t n, float scale) {
        std::vector<float> v(n);
        for (auto &x : v)
            x = uniform(scale);
        return v;
    };
    const size_t ch = pk::sub_channels, feat = ch * pk::sub_freq;
    pk::Subsampling sub{};
    sub.c0_w = filled(ch * 9, 0.5f);
    sub.c0_b = filled(ch, 0.2f);
    sub.c2_w = filled(ch * 9, 0.5f);
    sub.c2_b = filled(ch, 0.2f);
    sub.c3_w = filled(ch * ch, 0.1f);
    sub.c3_b = filled(ch, 0.2f);
    sub.c5_w = filled(ch * 9, 0.5f);
    sub.c5_b = filled(ch, 0.2f);
    sub.c6_w = filled(ch * ch, 0.1f);
    sub.c6_b = filled(ch, 0.2f);
    sub.out_b = filled(pk::d_model, 0.2f);
    const auto out_w32 = filled(size_t(pk::d_model) * feat, 0.03f);
    sub.out_w.resize(out_w32.size());
    check(pk::to_f16(out_w32.data(), sub.out_w.data(), out_w32.size()), "out_w fits FP16");
    std::vector<float> out_w16(out_w32.size());
    pk::f16_to_f32(sub.out_w.data(), out_w16.data(), out_w16.size());
    check(sub.out_w.size() * sizeof(sub.out_w[0]) == size_t(pk::d_model) * feat * 2, "out_w is stored in 2 bytes");

    pk::Subsampling::Scratch scratch;
    std::vector<std::vector<float>> results;
    const int frame_counts[] = {41, 19, 8, 41};
    for (const int frames : frame_counts) {
        const auto mel = filled(size_t(frames) * pk::mels, 2.f);
        int out_t = 0, ref_t = 0;
        const auto &planar = sub.run(mel.data(), frames, scratch, out_t);
        check(out_t == (frames + 7) / 8 && planar.size() == size_t(pk::d_model) * size_t(out_t), "8x frame count");
        const auto exact = reference_subsampling(sub, out_w16, mel, frames, ref_t);
        const auto fp32 = reference_subsampling(sub, out_w32, mel, frames, ref_t);
        check(ref_t == out_t, "reference frame count");
        double peak = 0.0, rounding = 0.0, fp16_cost = 0.0;
        for (size_t i = 0; i < planar.size(); ++i) {
            peak = std::max(peak, std::fabs(fp32[i]));
            rounding = std::max(rounding, std::fabs(double(planar[i]) - exact[i]));
            fp16_cost = std::max(fp16_cost, std::fabs(double(planar[i]) - fp32[i]));
        }
        check(peak > 0.5, "the stem output is not degenerate");
        check(rounding < 2e-5 * std::max(1.0, peak), "stem matches its definition on the FP16 weights");
        check(fp16_cost < 1e-3 * std::max(1.0, peak), "FP16 out_w stays within 1e-3 of FP32 out_w");
        results.emplace_back(planar.begin(), planar.end());

        // A fresh scratch gives the same bits: nothing of an earlier, longer clip leaks into a later one.
        pk::Subsampling::Scratch fresh;
        check(sub.run(mel.data(), frames, fresh, ref_t) == results.back(), "used scratch equals fresh scratch");
    }
    const std::vector<float> *buffers[] = {&scratch.a, &scratch.b, &scratch.block, &scratch.planar};
    std::vector<std::pair<const float *, size_t>> before;
    for (const auto *b : buffers)
        before.emplace_back(b->data(), b->capacity());
    const auto mel = filled(size_t(33) * pk::mels, 2.f);
    int out_t = 0;
    (void)sub.run(mel.data(), 33, scratch, out_t);
    for (size_t i = 0; i < before.size(); ++i)
        check(buffers[i]->data() == before[i].first && buffers[i]->capacity() == before[i].second,
              "a warmed subsampling scratch is not reallocated");
}

// A decoder with all-zero weights: every frame's logits are the output bias.
pk::TdtDecoder constant_decoder(int token, int duration_index) {
    const auto zeros = [](size_t rows, size_t cols) {
        return dictate::simd::Matrix8{std::vector<int8_t>(rows * cols), std::vector<float>(rows),
                                      std::vector<float>(rows), rows, cols};
    };
    pk::TdtDecoder d;
    d.embed.assign(size_t(pk::vocab + 1) * pk::pred_dim, 0);
    for (auto &m : d.wx)
        m = zeros(4 * pk::pred_dim, pk::pred_dim);
    for (auto &m : d.wh) {
        m = zeros(4 * pk::pred_dim, pk::pred_dim);
        m.bias.clear();
    }
    d.pred_w.assign(size_t(pk::joint_dim) * pk::pred_dim, 0.f);
    d.pred_b.assign(pk::joint_dim, 0.f);
    d.out = zeros(pk::vocab + 1, pk::joint_dim);
    d.dur_w.assign(pk::durations.size() * pk::joint_dim, 0.f);
    d.out.bias[size_t(token)] = 5.f;
    d.dur_b[size_t(duration_index)] = 5.f;
    return d;
}

void test_decode() {
    constexpr int t = 6;
    const std::vector<float> enc(size_t(t) * pk::joint_dim, 0.f);

    // Token 7 with duration 4 at frames 0 and 4: the second would end at frame 8, past the 6 encoder frames.
    const auto tokens = pk::decode_greedy(constant_decoder(7, 4), enc.data(), t, 1);
    check(tokens.size() == 2 && tokens[0].id == 7 && tokens[1].id == 7, "one token per duration step");
    check(tokens[0].start_frame == 0 && tokens[0].end_frame == 4 && tokens[1].start_frame == 4 &&
              tokens[1].end_frame == t,
          "start and end frame clamped to the clip");

    // Blank with duration 0 on every frame advances frame by frame and emits nothing.
    check(pk::decode_greedy(constant_decoder(pk::blank, 0), enc.data(), t, 1).empty(), "blank duration 0 ends");

    // The token probability is the softmax over the logits within 12 of the winner, summed in index order. Logits
    // on both sides of that cutoff sit in the first and last 16-wide block, alone in a block, and in the scalar tail.
    auto d = constant_decoder(7, 4);
    for (size_t i = 0; i < d.out.bias.size(); ++i)
        d.out.bias[i] = -20.f - float(i % 5);
    d.out.bias[7] = 5.f;
    d.out.bias[0] = 4.5f;
    d.out.bias[15] = -6.9999f;
    d.out.bias[16] = -7.0001f; // just past the cutoff, with nothing else near in its block
    d.out.bias[4000] = 1.25f;
    d.out.bias[8191] = -7.f; // exactly at the cutoff: excluded
    d.out.bias[size_t(pk::vocab)] = 3.f; // the blank, in the scalar tail
    const auto reference_prob = [](const std::vector<float> &logits, float best) {
        float sum_exp = 0.f;
        for (const float logit : logits)
            if (logit > best - 12.f)
                sum_exp += std::exp(logit - best);
        return 1.f / sum_exp;
    };
    const auto scored = pk::decode_greedy(d, enc.data(), t, 1);
    check(scored.size() == 2 && scored[0].id == 7, "winner among near logits");
    check(scored[0].prob == reference_prob(d.out.bias, 5.f) && scored[1].prob == scored[0].prob,
          "winner softmax probability");
    check(scored[0].prob > 0.5f && scored[0].prob < 0.6f, "near logits share the probability mass");
    // Every logit of the plain constant decoder is inside the cutoff: all 8193 of them are summed.
    const auto flat = constant_decoder(7, 4);
    const float flat_prob = pk::decode_greedy(flat, enc.data(), t, 1)[0].prob;
    check(flat_prob == reference_prob(flat.out.bias, 5.f), "probability over a flat tail inside the cutoff");
    check(std::fabs(flat_prob - 1.f / (1.f + 8192.f * std::exp(-5.f))) < 1e-5f, "flat tail closed form");
}

// A decoder whose logits are read off the encoder frame: feature k of a frame, in steps of 0.25 below the frame's
// peak of 31.75, is the logit (above a floor of -20 for every output) of the k-th of the outputs 7, 9, blank and 11.
// The prediction network contributes nothing and every step lasts one frame, so each test case is a table of
// per-frame probabilities that can be worked out by hand. (The peak makes the INT8 input scale exactly 0.25.)
constexpr std::array<int, 4> feature_outputs{7, 9, pk::blank, 11};
constexpr float feature_peak = 31.75f;

pk::TdtDecoder feature_decoder() {
    pk::TdtDecoder d = constant_decoder(0, 1);
    std::fill(d.out.bias.begin(), d.out.bias.end(), -20.f);
    for (size_t k = 0; k < feature_outputs.size(); ++k) {
        d.out.w[size_t(feature_outputs[k]) * pk::joint_dim + k] = 127;
        d.out.scale[size_t(feature_outputs[k])] = 1.f / 127.f;
    }
    return d;
}

// Frame `frame` chooses `winner`; each rival {output, gap} trails it by `gap` nats (a multiple of 0.25).
void set_frame(std::vector<float> &enc, int frame, int winner, std::vector<std::pair<int, float>> rivals = {}) {
    rivals.emplace_back(winner, 0.f);
    for (const auto &[output, gap] : rivals)
        for (size_t k = 0; k < feature_outputs.size(); ++k)
            if (feature_outputs[k] == output)
                enc[size_t(frame) * pk::joint_dim + k] = feature_peak - gap;
}

// Token 7 on every even frame and blank on every odd one, all decided.
std::vector<float> steady_clip(int t) {
    std::vector<float> enc(size_t(t) * pk::joint_dim, 0.f);
    for (int f = 0; f < t; ++f)
        set_frame(enc, f, f % 2 ? pk::blank : 7);
    return enc;
}

std::vector<int> ids_of(const std::vector<pk::Token> &tokens) {
    std::vector<int> ids;
    for (const auto &tok : tokens)
        ids.push_back(tok.id);
    return ids;
}

bool near(float got, double want, double tolerance = 2e-3) { return std::fabs(double(got) - want) <= tolerance; }

bool same_tokens(const std::vector<pk::Token> &a, const std::vector<pk::Token> &b) {
    if (a.size() != b.size())
        return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (a[i].id != b[i].id || a[i].start_frame != b[i].start_frame || a[i].end_frame != b[i].end_frame ||
            a[i].prob != b[i].prob || a[i].margin != b[i].margin)
            return false;
    return true;
}

void test_decode_margin() {
    constexpr int t = 40;
    const auto d = feature_decoder();
    auto enc = steady_clip(t);
    // Frame 4: token 7 leads token 9 by one nat, so p = 1 / (1 + e^-1) against e^-1 / (1 + e^-1).
    set_frame(enc, 4, 7, {{9, 1.f}});
    const double p1 = 1.0 / (1.0 + std::exp(-1.0)), p2 = 1.0 - p1;
    const auto tokens = pk::decode_greedy(d, enc.data(), t, 1);
    check(tokens.size() == 20 && tokens[2].start_frame == 4, "one token per even frame");
    check(near(tokens[2].prob, p1) && near(tokens[2].margin, p1 - p2), "contested token: prob and top-1 minus top-2");
    check(near(tokens[0].prob, 1.0, 1e-5) && near(tokens[0].margin, 1.0, 1e-5), "decided token: margin 1");
    // A margin over the blank counts as well: here the runner-up is "no token".
    set_frame(enc, 4, 7, {{pk::blank, 1.f}, {9, 2.f}});
    const double sum = 1.0 + std::exp(-1.0) + std::exp(-2.0);
    const auto blank_rival = pk::decode_greedy(d, enc.data(), t, 1);
    check(near(blank_rival[2].prob, 1.0 / sum) && near(blank_rival[2].margin, (1.0 - std::exp(-1.0)) / sum),
          "the runner-up may be the blank");

    // Words take the weakest margin of their tokens and the geometric mean of their probabilities.
    std::vector<std::string> pieces(size_t(pk::vocab), "x");
    pieces[7] = "\xE2\x96\x81se";
    pieces[9] = "ven";
    const std::vector<pk::Token> word_tokens = {{7, 0, 1, 0.9f, 0.8f}, {9, 1, 2, 0.4f, 0.1f}, {7, 2, 3, 1.f, 1.f}};
    const auto words = pk::detokenize_words(pieces, word_tokens);
    check(words.size() == 2 && words[0].text == "seven" && words[0].margin == 0.1f && words[1].margin == 1.f,
          "word margin is the smallest token margin");
    check(near(words[0].confidence, std::sqrt(0.9 * 0.4), 1e-5), "word confidence unchanged");
    const std::vector<pk::Token> odd = {{7, 0, 1, 0.9f, std::numeric_limits<float>::quiet_NaN()}, {9, 1, 2, 0.4f, 5.f}};
    check(pk::detokenize_words(pieces, odd)[0].margin == -1.f, "NaN margin takes the floor");
}

void test_decode_alternatives() {
    constexpr int t = 40; // the tail is frames 10 .. 39
    const auto d = feature_decoder();
    std::vector<std::string> pieces(size_t(pk::vocab), "x");
    pieces[7] = "\xE2\x96\x81seven";
    pieces[9] = "\xE2\x96\x81nine";
    pieces[11] = "\xE2\x96\x81" "eleven";

    // 1. Decided everywhere: one hypothesis, identical to greedy, nothing else to report.
    {
        const auto enc = steady_clip(t);
        const auto greedy = pk::decode_greedy(d, enc.data(), t, 1);
        const auto got = pk::decode_with_alternatives(d, enc.data(), t, 1);
        check(same_tokens(got.primary, greedy), "decided: primary is the greedy transcript");
        check(got.alternatives.empty() && got.primary_probability == 1.f, "decided: no alternatives");
        check(near(got.decidedness, 1.0, 1e-5), "decided: decidedness 1");
        const auto words = pk::detokenize_with_alternatives(pieces, got);
        check(words.words.size() == 20 && words.tail_alternatives.empty() && near(words.decidedness, 1.0, 1e-5),
              "decided: words without alternatives");
    }

    // 2. One contested frame in the tail: the runner-up becomes the one alternative, with its softmax share.
    {
        auto enc = steady_clip(t);
        set_frame(enc, 36, 7, {{9, 1.f}});
        const double p1 = 1.0 / (1.0 + std::exp(-1.0)), p2 = 1.0 - p1;
        const auto greedy = pk::decode_greedy(d, enc.data(), t, 1);
        const auto got = pk::decode_with_alternatives(d, enc.data(), t, 1);
        check(same_tokens(got.primary, greedy), "contested: primary is still the greedy transcript");
        check(got.alternatives.size() == 1, "contested: one alternative");
        auto want = ids_of(greedy);
        want[18] = 9; // the token of frame 36
        check(ids_of(got.alternatives[0].tokens) == want, "contested: alternative swaps the contested token");
        check(near(got.primary_probability, p1) && near(got.alternatives[0].probability, p2),
              "contested: posteriors are the softmax shares");
        check(near(got.alternatives[0].tokens[18].prob, p2) && near(got.alternatives[0].tokens[18].margin, p2 - p1),
              "contested: the alternative's token knows it was the runner-up");
        // 15 tail tokens (even frames 10 .. 38), one of them at p1.
        check(near(got.decidedness, std::exp(std::log(p1) / 15.0)), "contested: decidedness is the tail's geometric mean");
        const auto words = pk::detokenize_with_alternatives(pieces, got);
        check(pk::join_words(words.words) == pk::join_words(pk::detokenize_words(pieces, greedy)),
              "contested: words equal the greedy words");
        check(words.tail_alternatives.size() == 1 && words.tail_alternatives[0].text == "nine seven" &&
                  near(words.tail_alternatives[0].probability, p2),
              "contested: alternative text starts at the first differing word");

        // The same contest before the tail is not explored: greedy only, at greedy's cost.
        auto head = steady_clip(t);
        set_frame(head, 4, 7, {{9, 1.f}});
        const auto head_got = pk::decode_with_alternatives(d, head.data(), t, 1);
        check(head_got.alternatives.empty() && head_got.primary_probability == 1.f &&
                  near(head_got.decidedness, 1.0, 1e-5) && near(head_got.primary[2].margin, p1 - p2),
              "contested head: no alternatives, margin still recorded");
        // A tail as long as the clip explores it; an empty tail explores nothing.
        check(pk::decode_with_alternatives(d, head.data(), t, 1, t).alternatives.size() == 1 &&
                  pk::decode_with_alternatives(d, head.data(), t, 1, 1000).alternatives.size() == 1,
              "tail covering the clip");
        const auto none = pk::decode_with_alternatives(d, enc.data(), t, 1, 0);
        check(same_tokens(none.primary, greedy) && none.alternatives.empty() && none.decidedness == 1.f, "empty tail");
    }

    // 3. Three-way contest: two alternatives, most probable first.
    {
        auto enc = steady_clip(t);
        set_frame(enc, 36, 7, {{11, 1.f}, {9, 0.5f}});
        const double sum = 1.0 + std::exp(-0.5) + std::exp(-1.0);
        const auto got = pk::decode_with_alternatives(d, enc.data(), t, 1);
        check(got.alternatives.size() == 2 && got.alternatives[0].tokens[18].id == 9 &&
                  got.alternatives[1].tokens[18].id == 11,
              "three-way: runner-ups in order");
        check(near(got.primary_probability, 1.0 / sum) && near(got.alternatives[0].probability, std::exp(-0.5) / sum) &&
                  near(got.alternatives[1].probability, std::exp(-1.0) / sum),
              "three-way: posteriors");
    }

    // 4. Two contested frames make four transcripts; the beam keeps greedy and the two likeliest others, and the
    //    posteriors are normalized over those three.
    {
        auto enc = steady_clip(t);
        set_frame(enc, 30, 7, {{9, 0.5f}});
        set_frame(enc, 36, 7, {{9, 1.f}});
        const double a1 = 1.0 / (1.0 + std::exp(-0.5)), a2 = 1.0 - a1, b1 = 1.0 / (1.0 + std::exp(-1.0)), b2 = 1.0 - b1;
        const double kept = a1 * b1 + a2 * b1 + a1 * b2; // 9 at both frames (a2 * b2) is the one pruned
        const auto got = pk::decode_with_alternatives(d, enc.data(), t, 1);
        check(same_tokens(got.primary, pk::decode_greedy(d, enc.data(), t, 1)), "beam: primary is greedy");
        check(got.alternatives.size() == size_t(pk::beam_width) - 1, "beam: width 3");
        check(got.alternatives[0].tokens[15].id == 9 && got.alternatives[0].tokens[18].id == 7 &&
                  got.alternatives[1].tokens[15].id == 7 && got.alternatives[1].tokens[18].id == 9,
              "beam: the two likeliest alternatives survive");
        check(near(got.primary_probability, a1 * b1 / kept) && near(got.alternatives[0].probability, a2 * b1 / kept) &&
                  near(got.alternatives[1].probability, a1 * b2 / kept),
              "beam: posteriors normalized over the survivors");
        check(near(got.primary_probability + got.alternatives[0].probability + got.alternatives[1].probability, 1.0, 1e-5),
              "beam: posteriors sum to 1");
    }

    // 5. The same token one frame earlier or later is the same transcript: both paths to it are merged.
    //    Frame 30: blank 0.62 / token 0.38. Frame 31: token 0.62 / blank 0.38. Greedy says one token, at frame 31.
    {
        std::vector<float> enc(size_t(t) * pk::joint_dim, 0.f);
        for (int f = 0; f < t; ++f)
            set_frame(enc, f, pk::blank);
        set_frame(enc, 2, 7);
        set_frame(enc, 30, pk::blank, {{7, 0.5f}});
        set_frame(enc, 31, 7, {{pk::blank, 0.5f}});
        const double hi = 1.0 / (1.0 + std::exp(-0.5)), lo = 1.0 - hi;
        const auto got = pk::decode_with_alternatives(d, enc.data(), t, 1);
        check(ids_of(got.primary) == std::vector<int>({7, 7}) && got.primary[1].start_frame == 31, "merge: greedy");
        check(near(got.primary_probability, hi * hi + lo * lo), "merge: both timings of the token count for it");
        check(got.alternatives.size() == 2 && near(got.alternatives[0].probability, hi * lo) &&
                  near(got.alternatives[1].probability, hi * lo),
              "merge: the two other transcripts");
        std::vector<size_t> lengths{got.alternatives[0].tokens.size(), got.alternatives[1].tokens.size()};
        std::sort(lengths.begin(), lengths.end());
        check(lengths == std::vector<size_t>({1, 3}), "merge: one alternative drops the token, one doubles it");
        const auto words = pk::detokenize_with_alternatives(pieces, got);
        // Dropping the last word is shown by the word the alternative ends on, doubling it by the extra word: here
        // both read "seven", so the HUD gets one line carrying both shares.
        check(words.words.size() == 2 && words.tail_alternatives.size() == 1 &&
                  words.tail_alternatives[0].text == "seven" && near(words.tail_alternatives[0].probability, 2 * hi * lo),
              "merge: alternatives that read the same share a line");
    }

    // 6. Boundaries.
    {
        const auto empty = pk::decode_with_alternatives(d, nullptr, 0, 1);
        check(empty.primary.empty() && empty.alternatives.empty() && empty.primary_probability == 1.f &&
                  empty.decidedness == 1.f,
              "zero frames");
        const auto enc = steady_clip(4);
        check(throws<std::invalid_argument>([&] { (void)pk::decode_with_alternatives(d, enc.data(), 4, 1, -1); }),
              "negative tail throws");
        check(throws<std::invalid_argument>([&] { (void)pk::decode_with_alternatives(d, nullptr, 4, 1); }),
              "null frames throw");
        check(throws<std::invalid_argument>([&] { (void)pk::decode_with_alternatives(pk::TdtDecoder{}, enc.data(), 4, 1); }),
              "uninitialized decoder throws");
        auto nan = enc;
        nan[5] = std::numeric_limits<float>::quiet_NaN();
        check(throws<std::invalid_argument>([&] { (void)pk::decode_with_alternatives(d, nan.data(), 4, 1); }),
              "NaN encoder output throws");
        // A token that is never decided (p = 0.018 against 8192 equal others) but has no rival worth a hypothesis:
        // the duration-0 loop still ends at max_symbols, as in greedy.
        const auto loop = constant_decoder(7, 0);
        const std::vector<float> zero_enc(size_t(2) * pk::joint_dim, 0.f);
        const auto capped = pk::decode_with_alternatives(loop, zero_enc.data(), 2, 1);
        check(same_tokens(capped.primary, pk::decode_greedy(loop, zero_enc.data(), 2, 1)) &&
                  capped.primary.size() == size_t(2 * pk::max_symbols) && capped.alternatives.empty(),
              "undecided without rivals: greedy");
        check(capped.decidedness > 0.f && capped.decidedness < 0.05f, "undecided: low decidedness");
    }

    // 7. Alternatives as words: same words are dropped, same text is merged, empty transcripts are skipped.
    {
        pk::TailDecode decode;
        decode.primary = {{7, 0, 1, 0.9f, 0.5f}, {9, 1, 2, 0.9f, 0.5f}};
        decode.decidedness = std::numeric_limits<float>::quiet_NaN();
        decode.alternatives = {
            {{{7, 0, 1, 0.9f, 0.5f}, {11, 1, 2, 0.1f, -0.5f}}, 0.10f}, // "seven eleven" -> "eleven"
            {{{7, 0, 2, 0.9f, 0.5f}, {9, 2, 3, 0.9f, 0.5f}}, 0.05f},   // same words, other timing -> dropped
            {{}, 0.04f},                                                // nothing -> skipped
            {{{7, 0, 1, 0.9f, 0.5f}, {11, 2, 3, 0.2f, -0.1f}}, 0.20f}, // "eleven" again -> merged
            {{{7, 0, 1, 0.9f, 0.5f}}, 0.25f},                          // stops early -> "seven"
            {{{13, 0, 1, 0.9f, 0.5f}}, 0.004f},                        // "x", under 1% -> left out
        };
        const auto words = pk::detokenize_with_alternatives(pieces, decode);
        check(pk::join_words(words.words) == "seven nine" && words.decidedness == 0.f, "words: primary, NaN decidedness");
        check(words.tail_alternatives.size() == 2 && words.tail_alternatives[0].text == "eleven" &&
                  near(words.tail_alternatives[0].probability, 0.30, 1e-6) && words.tail_alternatives[1].text == "seven" &&
                  near(words.tail_alternatives[1].probability, 0.25, 1e-6),
              "words: merged, deduplicated, most probable first");
    }
}

void test_detokenize() {
    std::vector<std::string> pieces = {
        "\xE2\x96\x81Hello",
        "\xE2\x96\x81wor",
        "ld",
        "\xE2\x96\x81!",
        "<0x3F>",
        "<|nospeech|>",
    };
    const std::vector<pk::Token> tokens = {
        {5, 0, 1, 0.99f},
        {0, 1, 2, 0.9f},
        {1, 2, 4, 0.8f},
        {2, 4, 5, 0.5f},
        {3, 5, 6, 0.95f},
        {4, 6, 7, 1.0f},
    };
    const auto words = pk::detokenize_words(pieces, tokens);
    check(words.size() == 2, "two words (control token skipped)");
    check(words[0].text == "Hello" && words[0].start_sample == 1 * 1280 && words[0].end_sample == 2 * 1280,
          "first word + start/end timestamp");
    check(words[1].text == "world!?" && words[1].start_sample == 2 * 1280 && words[1].end_sample == 7 * 1280,
          "second word + punct merge + byte fallback");
    check(pk::join_words(words) == "Hello world!?", "join_words");
}

void write_named_safetensors(const std::filesystem::path &path,
                             const std::vector<std::pair<std::string, std::vector<int64_t>>> &specs,
                             const std::vector<std::vector<float>> &payloads) {
    std::string hdr = "{";
    size_t offset = 0;
    for (size_t i = 0; i < specs.size(); ++i) {
        if (i)
            hdr += ",";
        const size_t bytes = payloads[i].size() * sizeof(float);
        hdr += "\"" + specs[i].first + "\":{\"dtype\":\"F32\",\"shape\":[";
        for (size_t d = 0; d < specs[i].second.size(); ++d) {
            if (d)
                hdr += ",";
            hdr += std::to_string(specs[i].second[d]);
        }
        hdr += "],\"data_offsets\":[" + std::to_string(offset) + "," + std::to_string(offset + bytes) + "]}";
        offset += bytes;
    }
    hdr += "}";
    std::ofstream out(path, std::ios::binary);
    const uint64_t len = uint64_t(hdr.size());
    out.write(reinterpret_cast<const char *>(&len), sizeof(len));
    out.write(hdr.data(), std::streamsize(hdr.size()));
    for (const auto &buf : payloads)
        out.write(reinterpret_cast<const char *>(buf.data()), std::streamsize(buf.size() * sizeof(float)));
}

void test_subsampling_and_cpu_head() {
    check(pk::bucket_small == 32 && pk::bucket_large == 112, "bucket constants");
    check(pk::ane_max_chunk_samples == 8800 * dictate::sample_rate / 1000, "ane_max_chunk_samples");

    const auto pos_row = pk::relative_positions(4);
    const auto pos_planar = pk::planar_positions(4);
    check(pos_planar.size() == size_t(pk::d_model) * 7, "planar_positions size");
    for (int p = 0; p < 7; ++p)
        for (int c = 0; c < pk::d_model; ++c)
            check(std::fabs(pos_planar[size_t(c) * 7 + size_t(p)] - pos_row[size_t(p) * pk::d_model + size_t(c)]) <
                      1e-6f,
                  "planar_positions transpose");

    // Verify Subsampling::run geometry and math with identity/bias-only weights.
    pk::Subsampling sub{};
    sub.c0_w.assign(size_t(pk::sub_channels) * 9, 0.f);
    sub.c0_b.assign(pk::sub_channels, 1.f);
    sub.c2_w.assign(size_t(pk::sub_channels) * 9, 0.f);
    sub.c2_b.assign(pk::sub_channels, 2.f);
    sub.c3_w.assign(size_t(pk::sub_channels) * pk::sub_channels, 0.f);
    sub.c3_b.assign(pk::sub_channels, 0.5f);
    sub.c5_w.assign(size_t(pk::sub_channels) * 9, 0.f);
    sub.c5_b.assign(pk::sub_channels, 3.f);
    sub.c6_w.assign(size_t(pk::sub_channels) * pk::sub_channels, 0.f);
    sub.c6_b.assign(pk::sub_channels, 1.5f);
    sub.out_w.assign(size_t(pk::d_model) * pk::sub_channels * pk::sub_freq, 0.f);
    sub.out_b.assign(pk::d_model, 0.f);
    sub.out_w[0] = 2.f; // channel 0 reads x6[0][t][0] * 2 + out_b[0]
    sub.out_b[0] = 0.25f;

    const int mel_frames = 25;
    std::vector<float> mel(size_t(mel_frames) * pk::mels, 0.f);
    pk::Subsampling::Scratch sc;
    int out_t = 0;
    const auto &planar = sub.run(mel.data(), mel_frames, sc, out_t);
    check(out_t == 4, "8x subsampling frame count for 25 mel frames");
    check(planar.size() == size_t(pk::d_model) * size_t(out_t), "planar output size");
    for (int t = 0; t < out_t; ++t) {
        check(std::fabs(planar[size_t(t)] - (2.f * 1.5f + 0.25f)) < 1e-5f, "subsampling channel 0 value");
        check(std::fabs(planar[size_t(pk::d_model - 1) * size_t(out_t) + size_t(t)]) < 1e-5f,
              "subsampling zero channel value");
    }

    // Verify load_cpu_head passes strictly on cpu_head.safetensors and falls back cleanly on model.safetensors.
    const auto cpu_path = std::filesystem::temp_directory_path() / "ane-dictate-cpu-head-test.safetensors";
    const auto full_path = std::filesystem::temp_directory_path() / "ane-dictate-full-fallback-test.safetensors";
    std::vector<std::pair<std::string, std::vector<int64_t>>> specs = {
        {"encoder.pre_encode.conv.0.weight", {pk::sub_channels, 3, 3, 1}},
        {"encoder.pre_encode.conv.0.bias", {pk::sub_channels}},
        {"encoder.pre_encode.conv.2.weight", {pk::sub_channels, 3, 3, 1}},
        {"encoder.pre_encode.conv.2.bias", {pk::sub_channels}},
        {"encoder.pre_encode.conv.3.weight", {pk::sub_channels, 1, 1, pk::sub_channels}},
        {"encoder.pre_encode.conv.3.bias", {pk::sub_channels}},
        {"encoder.pre_encode.conv.5.weight", {pk::sub_channels, 3, 3, 1}},
        {"encoder.pre_encode.conv.5.bias", {pk::sub_channels}},
        {"encoder.pre_encode.conv.6.weight", {pk::sub_channels, 1, 1, pk::sub_channels}},
        {"encoder.pre_encode.conv.6.bias", {pk::sub_channels}},
        {"encoder.pre_encode.out.weight", {pk::d_model, pk::sub_channels * pk::sub_freq}},
        {"encoder.pre_encode.out.bias", {pk::d_model}},
        {"decoder.prediction.embed.weight", {pk::vocab + 1, pk::pred_dim}},
        {"decoder.prediction.dec_rnn.lstm.0.Wx", {4 * pk::pred_dim, pk::pred_dim}},
        {"decoder.prediction.dec_rnn.lstm.0.Wh", {4 * pk::pred_dim, pk::pred_dim}},
        {"decoder.prediction.dec_rnn.lstm.0.bias", {4 * pk::pred_dim}},
        {"decoder.prediction.dec_rnn.lstm.1.Wx", {4 * pk::pred_dim, pk::pred_dim}},
        {"decoder.prediction.dec_rnn.lstm.1.Wh", {4 * pk::pred_dim, pk::pred_dim}},
        {"decoder.prediction.dec_rnn.lstm.1.bias", {4 * pk::pred_dim}},
        {"joint.pred.weight", {pk::joint_dim, pk::pred_dim}},
        {"joint.pred.bias", {pk::joint_dim}},
        {"joint.joint_net.2.weight", {pk::outputs, pk::joint_dim}},
        {"joint.joint_net.2.bias", {pk::outputs}},
    };
    std::vector<std::vector<float>> payloads;
    payloads.reserve(specs.size() + 1);
    for (const auto &s : specs) {
        size_t n = 1;
        for (int64_t d : s.second)
            n *= size_t(d);
        payloads.emplace_back(n, 0.f);
    }
    payloads[11][0] = 0.75f; // encoder.pre_encode.out.bias[0]
    payloads[10][5] = 0.3f;  // encoder.pre_encode.out.weight[0][5], stored as the nearest FP16
    write_named_safetensors(cpu_path, specs, payloads);
    {
        const auto head = pk::load_cpu_head(cpu_path.string());
        check(std::fabs(head.sub.out_b[0] - 0.75f) < 1e-6f, "load_cpu_head subsampling bias");
        check(head.sub.out_w.size() == size_t(pk::d_model) * pk::sub_channels * pk::sub_freq &&
                  float(head.sub.out_w[5]) == float(float16_t(0.3f)) && float(head.sub.out_w[6]) == 0.f,
              "load_cpu_head stores out_w in FP16");
    }

    // An out weight that FP16 cannot hold would load as Inf and poison every frame: the loader refuses it.
    payloads[10][5] = 70000.f;
    write_named_safetensors(cpu_path, specs, payloads);
    check(throws<std::runtime_error>([&] { (void)pk::load_cpu_head(cpu_path.string()); }),
          "out_w beyond the FP16 range throws");
    payloads[10][5] = 0.3f;

    // Extra non-encoder tensor in cpu_head must fail check_consumed().
    specs.push_back({"unexpected.junk", {1}});
    payloads.push_back({1.f});
    write_named_safetensors(cpu_path, specs, payloads);
    bool threw = false;
    try {
        (void)pk::load_cpu_head(cpu_path.string());
    } catch (const std::runtime_error &) {
        threw = true;
    }
    check(threw, "cpu_head with unexpected tensor throws");

    // Full model.safetensors fallback (has encoder weights) must succeed without failing on unconsumed encoder tensors.
    specs.back() = {"encoder.layers.0.norm_feed_forward1.weight", {pk::d_model}};
    payloads.back().assign(pk::d_model, 1.f);
    write_named_safetensors(full_path, specs, payloads);
    {
        const auto head = pk::load_cpu_head(full_path.string());
        check(std::fabs(head.sub.out_b[0] - 0.75f) < 1e-6f, "load_cpu_head model.safetensors fallback");
    }

    std::filesystem::remove(cpu_path);
    std::filesystem::remove(full_path);
}
// A NaN or Inf weight poisons every INT8 row scale and logit downstream, so the reader rejects it at ingress.
void test_safetensors_nonfinite() {
    const auto tmp = std::filesystem::temp_directory_path() / "ane-dictate-st-nonfinite-test.safetensors";
    const std::string hdr = R"({"a":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}})";
    for (const float bad : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(),
                            -std::numeric_limits<float>::infinity()}) {
        write_safetensors(tmp, hdr, {1.f, bad, 3.f, 4.f});
        pk::SafetensorsFile st(tmp.string());
        check(throws<std::runtime_error>([&] { (void)st.take_f32("a", {4}); }), "non-finite tensor throws");
    }
    write_safetensors(tmp, hdr, {1.f, std::numeric_limits<float>::max(), -0.f, std::numeric_limits<float>::denorm_min()});
    {
        pk::SafetensorsFile st(tmp.string());
        check(st.take_f32("a", {4}).size() == 4, "extreme finite tensor loads");
    }
    std::filesystem::remove(tmp);
}

// compute_mel returns finite features or throws: a NaN/Inf sample, or one whose power overflows float32, would
// otherwise turn whole mel bins into NaN and be sent to the encoder.
void test_mel_nonfinite() {
    const auto bank = pk::slaney_filterbank();
    const auto hann = pk::hann_window();
    std::vector<float> audio(8000);
    for (size_t i = 0; i < audio.size(); ++i)
        audio[i] = 0.1f * std::sin(0.3f * float(i));
    int frames = 0;
    for (const float bad : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(), 1e30f}) {
        auto clip = audio;
        clip[4000] = bad;
        check(throws<std::invalid_argument>(
                  [&] { (void)pk::compute_mel(clip.data(), int(clip.size()), bank, hann, frames); }),
              "non-finite or overflowing sample throws");
    }
    // Digital silence has zero variance in every mel bin and must still normalize to finite values.
    const std::vector<float> silence(8000, 0.f);
    for (const float v : pk::compute_mel(silence.data(), int(silence.size()), bank, hann, frames))
        check(std::isfinite(v), "silence mel finite");
}

// FP16 holds |x| < 65520; to_f16 reports a value that became Inf/NaN so weight loaders can refuse it.
void test_f16_bounds() {
    std::array<float16_t, 6> half{};
    const std::array<float, 6> ok{0.f, -1.5f, 65504.f, -65504.f, 0x1p-14f, 1e-9f};
    check(pk::to_f16(ok.data(), half.data(), ok.size()), "representable values convert");
    check(float(half[2]) == 65504.f && float(half[3]) == -65504.f && float(half[1]) == -1.5f, "FP16 values");
    for (const float bad : {65520.f, -1e6f, std::numeric_limits<float>::infinity(),
                            std::numeric_limits<float>::quiet_NaN()})
        for (size_t at = 0; at < ok.size(); ++at) { // both the 4-wide NEON body and the scalar tail
            auto v = ok;
            v[at] = bad;
            check(!pk::to_f16(v.data(), half.data(), v.size()), "FP16 overflow reported");
        }
}

void test_detokenize_bounds() {
    const std::vector<std::string> pieces = {"\xE2\x96\x81" "a", "b"};
    for (const pk::Token bad : {pk::Token{2, 0, 1, 1.f}, pk::Token{-1, 0, 1, 1.f}, pk::Token{pk::blank, 0, 1, 1.f},
                                pk::Token{0, -1, 1, 1.f}, pk::Token{0, 3, 2, 1.f}})
        check(throws<std::out_of_range>([&] { (void)pk::detokenize_words(pieces, {{0, 0, 1, 1.f}, bad}); }),
              "token outside the vocabulary or clip throws");

    // Confidence stays in [0, 1] for NaN, negative, and > 1 token probabilities.
    const auto words = pk::detokenize_words(pieces, {{0, 0, 1, std::numeric_limits<float>::quiet_NaN()},
                                                     {0, 1, 2, -3.f},
                                                     {0, 2, 3, 7.f},
                                                     {1, 3, 4, std::numeric_limits<float>::infinity()}});
    check(words.size() == 3, "three words");
    for (const auto &w : words)
        check(w.confidence >= 0.f && w.confidence <= 1.f, "confidence in [0, 1]");
    check(words[2].text == "ab" && words[2].confidence == 1.f, "probabilities above 1 clamp to 1");
}

// <0xNN> byte pieces assemble UTF-8 across tokens; an ill-formed sequence becomes U+FFFD (as the Python oracle's
// errors="replace") instead of reaching the IPC line protocol and the keyboard as invalid UTF-8.
void test_detokenize_utf8() {
    const std::vector<std::string> pieces = {"\xE2\x96\x81" "caf", "<0xC3>", "<0xA9>", "\xE2\x96\x81" "ok",
                                             "<0xE2>", "<0x82>", "<0xFF>", "<0xED>", "<0xA0>", "<0x80>"};
    const auto text = [&](std::initializer_list<int> ids) {
        std::vector<pk::Token> tokens;
        for (const int id : ids)
            tokens.push_back({id, int(tokens.size()), int(tokens.size()) + 1, 0.9f});
        return pk::join_words(pk::detokenize_words(pieces, tokens));
    };
    const std::string fffd = "\xEF\xBF\xBD";
    check(text({0, 1, 2, 3}) == "caf\xC3\xA9 ok", "byte pieces assemble a character");
    check(text({0, 1, 3}) == "caf" + fffd + " ok", "truncated 2-byte sequence at a word end");
    check(text({0, 2, 3}) == "caf" + fffd + " ok", "lone continuation byte");
    check(text({0, 6, 3}) == "caf" + fffd + " ok", "byte that is never valid");
    check(text({0, 4, 5, 3}) == "caf" + fffd + " ok", "truncated 3-byte sequence is one replacement");
    check(text({0, 1, 1, 2}) == "caf" + fffd + "\xC3\xA9", "ill-formed lead before a valid character");
    check(text({0, 7, 8, 9}) == "caf" + fffd + fffd + fffd, "UTF-16 surrogate encoding rejected");
}

// The Whistle frontend returns finite features or throws, as compute_mel does.
void test_whistle_frontend_nonfinite() {
    whistle::Frontend frontend;
    std::vector<float> mel(whistle::mels * whistle::frames);
    std::vector<float> audio(8000);
    for (size_t i = 0; i < audio.size(); ++i)
        audio[i] = 0.1f * std::sin(0.3f * float(i));
    check(frontend(audio.data(), audio.size(), mel.data()) == audio.size() / whistle::hop, "whistle valid frames");
    for (const float v : mel)
        check(std::isfinite(v), "whistle mel finite");
    for (const float bad : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(), 1e30f}) {
        auto clip = audio;
        clip[4000] = bad;
        check(throws<std::invalid_argument>([&] { (void)frontend(clip.data(), clip.size(), mel.data()); }),
              "whistle non-finite or overflowing sample throws");
    }
    const std::vector<float> silence(8000, 0.f);
    (void)frontend(silence.data(), silence.size(), mel.data());
    for (const float v : mel)
        check(v == 0.f, "whistle silence normalizes to zero");
}

void write_raw_safetensors(const std::filesystem::path &path, uint64_t header_len, const std::string &header,
                           const std::vector<float> &data) {
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char *>(&header_len), sizeof(header_len));
    out.write(header.data(), std::streamsize(header.size()));
    out.write(reinterpret_cast<const char *>(data.data()), std::streamsize(data.size() * sizeof(float)));
}

void test_safetensors_boundaries() {
    check(pk::all_finite(nullptr, 0), "empty slice is finite");
    const std::array<float, 3> ok{0.f, -0.f, std::numeric_limits<float>::max()};
    check(pk::all_finite(ok.data(), ok.size()), "finite extremes pass");
    for (const float bad : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(),
                            -std::numeric_limits<float>::infinity()}) {
        const std::array<float, 2> arr{1.f, bad};
        check(!pk::all_finite(arr.data(), arr.size()), "non-finite rejected");
    }

    // f16_to_f32 round-trips exact FP16 values across 4-wide NEON and scalar tails.
    for (const size_t n : {size_t(0), size_t(1), size_t(5), size_t(8)}) {
        std::vector<float> src(n), dst(n, 0.f);
        std::vector<float16_t> half(n);
        for (size_t i = 0; i < n; ++i)
            src[i] = float(int(i) - 3) * 0.5f;
        check(pk::to_f16(src.data(), half.data(), n), "to_f16 succeeds");
        pk::f16_to_f32(half.data(), dst.data(), n);
        for (size_t i = 0; i < n; ++i)
            check(dst[i] == src[i], "f16_to_f32 round-trip");
    }

    const auto tmp = std::filesystem::temp_directory_path() / "ane-dictate-st-bounds-test.safetensors";
    write_raw_safetensors(tmp, 0, "{}", {});
    check(throws<std::runtime_error>([&] { pk::SafetensorsFile st(tmp.string()); }), "zero header_len throws");

    const std::string hdr_inv = R"({"a":{"dtype":"F32","shape":[1],"data_offsets":[8,4]}})";
    write_raw_safetensors(tmp, hdr_inv.size(), hdr_inv, {1.f, 2.f});
    check(throws<std::runtime_error>([&] { pk::SafetensorsFile st(tmp.string()); }), "inverted data_offsets throws");

    const std::string hdr_oob = R"({"a":{"dtype":"F32","shape":[1],"data_offsets":[0,12]}})";
    write_raw_safetensors(tmp, hdr_oob.size(), hdr_oob, {1.f});
    check(throws<std::runtime_error>([&] { pk::SafetensorsFile st(tmp.string()); }), "past-EOF data_offsets throws");

    const std::string hdr_dup =
        R"({"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}})";
    write_raw_safetensors(tmp, hdr_dup.size(), hdr_dup, {1.f});
    check(throws<std::runtime_error>([&] { pk::SafetensorsFile st(tmp.string()); }), "duplicate tensor throws");

    const std::string hdr_incomplete = R"({"a":{"dtype":"F32","shape":[1]}})";
    write_raw_safetensors(tmp, hdr_incomplete.size(), hdr_incomplete, {1.f});
    check(throws<std::runtime_error>([&] { pk::SafetensorsFile st(tmp.string()); }), "incomplete metadata throws");

    const std::string hdr_f16 = R"({"a":{"dtype":"F16","shape":[2],"data_offsets":[0,4]}})";
    write_raw_safetensors(tmp, hdr_f16.size(), hdr_f16, {1.f});
    {
        pk::SafetensorsFile st(tmp.string());
        check(st.contains("a"), "contains tensor before failed take");
        check(throws<std::runtime_error>([&] { (void)st.take_f32("a", {2}); }), "wrong dtype throws");
        check(st.contains("a"), "failed take preserves contains() state");
    }

    const std::string hdr_bad_bytes = R"({"a":{"dtype":"F32","shape":[2],"data_offsets":[0,4]}})";
    write_raw_safetensors(tmp, hdr_bad_bytes.size(), hdr_bad_bytes, {1.f});
    {
        pk::SafetensorsFile st(tmp.string());
        check(throws<std::runtime_error>([&] { (void)st.take_f32("a", {2}); }), "byte mismatch throws");
    }
    std::filesystem::remove(tmp);
}

void test_frontend_boundaries() {
    const pk::MelFrontend frontend;
    const auto bank = pk::slaney_filterbank();
    const auto hann = pk::hann_window();
    std::vector<float> audio(3200);
    for (size_t i = 0; i < audio.size(); ++i)
        audio[i] = 0.2f * std::cos(0.15f * float(i));
    int frames_a = 0, frames_b = 0;
    const auto mel_a = frontend.compute(audio.data(), int(audio.size()), frames_a);
    const auto mel_b = pk::compute_mel(audio.data(), int(audio.size()), bank, hann, frames_b);
    check(frames_a == frames_b && mel_a == mel_b, "MelFrontend matches compute_mel");

    check(throws<std::invalid_argument>([&] { (void)pk::compute_mel(audio.data(), int(audio.size()), {}, hann, frames_a); }),
          "empty filterbank throws");
    check(throws<std::invalid_argument>([&] { (void)pk::compute_mel(audio.data(), int(audio.size()), bank, {}, frames_a); }),
          "empty hann window throws");
    check(throws<std::invalid_argument>([&] { (void)frontend.compute(nullptr, 1024, frames_a); }),
          "null samples throw");
    check(throws<std::invalid_argument>([&] { (void)pk::relative_positions(0); }), "zero position length throws");
    check(throws<std::invalid_argument>([&] { (void)pk::relative_positions(-2); }), "negative position length throws");

    pk::Subsampling uninit{};
    pk::Subsampling::Scratch sc;
    int out_t = -1;
    check(throws<std::invalid_argument>([&] { (void)uninit.run(mel_a.data(), frames_a, sc, out_t); }),
          "uninitialized subsampling throws");

    pk::Subsampling zero_sub{};
    zero_sub.c0_w.assign(size_t(pk::sub_channels) * 9, 0.f);
    zero_sub.c0_b.assign(pk::sub_channels, 0.f);
    zero_sub.c2_w.assign(size_t(pk::sub_channels) * 9, 0.f);
    zero_sub.c2_b.assign(pk::sub_channels, 0.f);
    zero_sub.c3_w.assign(size_t(pk::sub_channels) * pk::sub_channels, 0.f);
    zero_sub.c3_b.assign(pk::sub_channels, 0.f);
    zero_sub.c5_w.assign(size_t(pk::sub_channels) * 9, 0.f);
    zero_sub.c5_b.assign(pk::sub_channels, 0.f);
    zero_sub.c6_w.assign(size_t(pk::sub_channels) * pk::sub_channels, 0.f);
    zero_sub.c6_b.assign(pk::sub_channels, 0.f);
    zero_sub.out_w.assign(size_t(pk::d_model) * pk::sub_channels * pk::sub_freq, 0.f);
    zero_sub.out_b.assign(pk::d_model, 0.f);
    check(zero_sub.run(nullptr, 0, sc, out_t).empty() && out_t == 0, "zero mel frames returns empty");
    check(throws<std::invalid_argument>([&] { (void)zero_sub.run(nullptr, -1, sc, out_t); }),
          "negative mel frames throws");
}

void test_decoder_boundaries() {
    const auto d = constant_decoder(7, 0);
    check(pk::decode_greedy(d, nullptr, 0, 1).empty(), "zero encoder frames returns empty");
    check(throws<std::invalid_argument>([&] { (void)pk::decode_greedy(d, nullptr, -1, 1); }),
          "negative frame count throws");
    check(throws<std::invalid_argument>([&] { (void)pk::decode_greedy(pk::TdtDecoder{}, nullptr, 1, 1); }),
          "uninitialized decoder throws");

    std::vector<float> enc(size_t(2) * pk::joint_dim, 0.f);
    enc[5] = std::numeric_limits<float>::quiet_NaN();
    check(throws<std::invalid_argument>([&] { (void)pk::decode_greedy(d, enc.data(), 2, 1); }),
          "NaN encoder output throws");

    // Non-blank with duration 0 hits max_symbols cap per frame and still terminates.
    const std::vector<float> zero_enc(size_t(2) * pk::joint_dim, 0.f);
    const auto capped = pk::decode_greedy(d, zero_enc.data(), 2, 1);
    check(capped.size() == size_t(2 * pk::max_symbols), "max_symbols bounds duration-0 emissions");
    check(capped.front().start_frame == 0 && capped.front().end_frame == 1, "clamped duration-0 end_frame");

    const auto vocab_tmp = std::filesystem::temp_directory_path() / "ane-dictate-vocab-test.vocab";
    {
        std::ofstream out(vocab_tmp);
        out << "<unk>\t0\n";
    }
    check(throws<std::runtime_error>([&] { (void)pk::read_pieces(vocab_tmp.string()); }),
          "short tokenizer.vocab throws");
    {
        std::ofstream out(vocab_tmp);
        for (int i = 0; i < pk::vocab; ++i)
            out << "p" << i << "\t0\n";
    }
    const auto pieces = pk::read_pieces(vocab_tmp.string());
    check(pieces.size() == size_t(pk::vocab) && pieces[42] == "p42", "valid tokenizer.vocab loads");
    std::filesystem::remove(vocab_tmp);
}

uint32_t read_u32_le(const uint8_t *p) {
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

uint64_t read_u64_le(const uint8_t *p) {
    uint64_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

void test_mil_blob() {
    pk::MilBlob blob;
    check(blob.size() == 64 && blob.count() == 0, "empty MilBlob starts with 64-byte header");
    const auto *raw = static_cast<const uint8_t *>(blob.data());
    check(read_u32_le(raw) == 0 && read_u32_le(raw + 4) == 2, "MILBlob v2 header fields");

    // 1. FP16 add_linear with 0.5 Macaron fold + alignment check.
    const std::array<float, 3> fp16_w{2.f, -4.f, 6.f};
    const auto ref_fp16 = blob.add_linear(fp16_w.data(), 1, 3, false, 0.5f);
    check(!ref_fp16.quantized && ref_fp16.data_off == 64 && ref_fp16.scale_off == 0, "FP16 linear record layout");
    raw = static_cast<const uint8_t *>(blob.data());
    check(read_u32_le(raw) == 1 && read_u32_le(raw + 64) == 0xdeadbeefu &&
              read_u32_le(raw + 68) == pk::blob_dtype_fp16 && read_u64_le(raw + 72) == 6 &&
              read_u64_le(raw + 80) == 128,
          "FP16 MILBlob metadata fields");
    std::array<float, 3> unpacked{};
    pk::f16_to_f32(reinterpret_cast<const float16_t *>(raw + 128), unpacked.data(), 3);
    check(unpacked[0] == 1.f && unpacked[1] == -2.f && unpacked[2] == 3.f, "0.5 mul_scale fold applied");

    // 2. Q8 quantization with zero/tiny row floored to 2^-14 and normal row quantized accurately.
    std::vector<float> q8_w(2 * 8, 0.f);
    for (int i = 0; i < 8; ++i)
        q8_w[size_t(i)] = float(i - 3);
    const auto ref_q8 = blob.add_linear(q8_w.data(), 2, 8, true);
    check(ref_q8.quantized && (ref_q8.data_off % 64) == 0 && (ref_q8.scale_off % 64) == 0, "Q8 records 64B-aligned");
    raw = static_cast<const uint8_t *>(blob.data());
    check(read_u32_le(raw + ref_q8.data_off + 4) == pk::blob_dtype_int8, "Q8 data dtype");
    check(read_u32_le(raw + ref_q8.scale_off + 4) == pk::blob_dtype_fp16, "Q8 scale dtype");
    std::array<float, 2> q8_scales{};
    const uint64_t scales_payload = read_u64_le(raw + ref_q8.scale_off + 16);
    pk::f16_to_f32(reinterpret_cast<const float16_t *>(raw + scales_payload), q8_scales.data(), 2);
    check(q8_scales[1] == pk::fp16_min_normal, "zero row scale floored to fp16_min_normal");

    // 3. Outlier-heavy row (rel-L2 > 4%) promotes to FP16 with mul_scale folded.
    std::vector<float> outlier(256);
    outlier[0] = 10.f; // target=5.0, s ~= 5/127 ~= 0.03937
    const float half_step_w = 0.03937f; // target ~= 0.5*s -> rounds to 0, rel-L2 ~= 6.3% > 4%
    std::fill(outlier.begin() + 1, outlier.end(), half_step_w);
    const auto ref_promoted = blob.add_linear(outlier.data(), 1, int(outlier.size()), true, 0.5f);
    check(!ref_promoted.quantized, "outlier-heavy row promotes to FP16");
    raw = static_cast<const uint8_t *>(blob.data());
    const uint64_t prom_payload = read_u64_le(raw + ref_promoted.data_off + 16);
    float prom0 = 0.f;
    pk::f16_to_f32(reinterpret_cast<const float16_t *>(raw + prom_payload), &prom0, 1);
    check(prom0 == 5.f, "promoted FP16 matrix preserves mul_scale fold");

    // A floored sub-threshold row whose quantization error exceeds 4% also promotes cleanly.
    const std::vector<float> tiny_row(32, 3e-5f);
    check(!blob.add_linear(tiny_row.data(), 1, int(tiny_row.size()), true, 1.f).quantized,
          "coarse floored row promotes to FP16");

    // 4. Overflow / NaN roll back cleanly without corrupting count or size.
    const size_t size_before = blob.size();
    const uint32_t count_before = blob.count();
    const std::array<float, 2> overflow{1.f, 70000.f};
    check(throws<std::runtime_error>([&] { (void)blob.add_f16(overflow.data(), overflow.size()); }),
          "add_f16 overflow throws");
    check(blob.size() == size_before && blob.count() == count_before, "failed add_f16 rolls back MilBlob");
    const std::array<float, 2> nan_w{1.f, std::numeric_limits<float>::quiet_NaN()};
    check(throws<std::runtime_error>([&] { (void)blob.add_linear(nan_w.data(), 1, 2, true); }),
          "NaN weight rejected before Q8 quantization");
    check(throws<std::invalid_argument>([&] { (void)blob.add_linear(fp16_w.data(), 0, 3, true); }),
          "zero linear dimension throws");
}

// The blobs MilBlob writes must be ones the ANE runtime accepts, and the runtime linked in must be the patched one:
// ane_preflight is its offline validator (no framework load).
ane_status preflight(const void *data, size_t bytes) {
    const ane_weight weight{"weight.bin", data, bytes};
    const ane_program program{"test", 4, &weight, 1};
    return ane_preflight(&program, nullptr);
}

// One 64-byte header, one 64-byte record descriptor, `payload_bytes` of payload.
std::vector<uint8_t> single_record(uint32_t type, uint64_t payload_bytes, uint64_t padding_bits) {
    std::vector<uint8_t> blob(128 + size_t(payload_bytes), 0);
    const auto put32 = [&](size_t at, uint32_t v) { std::memcpy(blob.data() + at, &v, sizeof v); };
    const auto put64 = [&](size_t at, uint64_t v) { std::memcpy(blob.data() + at, &v, sizeof v); };
    put32(0, 1);
    put32(4, 2);
    put32(64, 0xdeadbeefu);
    put32(68, type);
    put64(72, payload_bytes);
    put64(80, 128);
    put64(88, padding_bits);
    return blob;
}

void test_mil_blob_preflight() {
    // 1. Every record MilBlob writes: FP16, INT8 + FP16 scales, odd payload sizes that need alignment padding.
    pk::MilBlob blob;
    const std::array<float, 3> fp16_w{2.f, -4.f, 6.f};
    (void)blob.add_linear(fp16_w.data(), 1, 3, false);
    std::vector<float> q8_w(2 * 8);
    for (size_t i = 0; i < q8_w.size(); ++i)
        q8_w[i] = float(i) - 7.f;
    check(blob.add_linear(q8_w.data(), 2, 8, true).quantized, "q8 matrix quantizes");
    const std::array<int8_t, 5> raw_i8{1, -2, 3, -4, 5};
    (void)blob.add_i8(raw_i8.data(), raw_i8.size());
    check(blob.count() == 4, "four records");
    check(preflight(blob.data(), blob.size()) == ANE_OK, "MilBlob output passes ane_preflight");

    // 2. The header and descriptor fields the runtime reads, including the one sub-byte types depend on: MilBlob
    //    writes only byte-aligned types and leaves padding_bits (descriptor + 24) and everything after it zero.
    const auto *raw = static_cast<const uint8_t *>(blob.data());
    check(read_u32_le(raw) == blob.count() && read_u32_le(raw + 4) == 2, "header: record count and version 2");
    bool header_reserved_zero = true;
    for (size_t i = 8; i < 64; ++i)
        header_reserved_zero = header_reserved_zero && raw[i] == 0;
    check(header_reserved_zero, "header: reserved bytes are zero");
    size_t end = 64, records = 0;
    for (; records < blob.count(); ++records) {
        const size_t meta = (end + 63) & ~size_t(63);
        check(meta + 64 <= blob.size() && read_u32_le(raw + meta) == 0xdeadbeefu, "descriptor: 64-byte aligned sentinel");
        const uint32_t type = read_u32_le(raw + meta + 4);
        const uint64_t bytes = read_u64_le(raw + meta + 8);
        check(type == pk::blob_dtype_fp16 || type == pk::blob_dtype_int8, "descriptor: FP16 (1) or Int8 (4)");
        check(bytes > 0 && bytes % (type == pk::blob_dtype_fp16 ? 2 : 1) == 0, "descriptor: whole elements");
        check(read_u64_le(raw + meta + 16) == meta + 64, "descriptor: payload follows its descriptor");
        bool rest_zero = true;
        for (size_t i = meta + 24; i < meta + 64; ++i)
            rest_zero = rest_zero && raw[i] == 0;
        check(rest_zero, "descriptor: padding_bits and reserved bytes are zero");
        end = meta + 64 + size_t(bytes);
    }
    check(end == blob.size(), "no bytes after the last payload");

    // 3. The linked runtime carries patches/ane-native-v0.2.0.patch: all BlobDataType ids 1..17, with padding_bits
    //    checked for the packed sub-byte types. (Upstream v0.2.0 accepts only ids 1, 2 and 4.)
    const auto accepts = [](uint32_t type, uint64_t bytes, uint64_t padding_bits) {
        const auto record = single_record(type, bytes, padding_bits);
        return preflight(record.data(), record.size()) == ANE_OK;
    };
    constexpr std::array<int, 18> element_bits{0, 16, 32, 8, 8, 16, 16, 16, 4, 1, 2, 4, 3, 6, 32, 32, 8, 8};
    for (uint32_t type = 1; type <= 17; ++type) {
        const int bits = element_bits[type];
        if (bits >= 8) {
            check(accepts(type, uint64_t(bits) / 8, 0), "byte-aligned type accepts one element");
            check(bits == 8 || !accepts(type, uint64_t(bits) / 8 + 1, 0), "byte-aligned type rejects a partial element");
        } else {
            // 3 bytes hold 24 bits: a whole number of elements for every sub-byte width.
            check(accepts(type, 3, 0), "sub-byte type accepts a full payload");
            check(!accepts(type, 1, 8), "sub-byte type rejects 8 padding bits");
        }
    }
    check(!accepts(0, 4, 0) && !accepts(18, 4, 0), "ids outside 1..17 are rejected");
    check(accepts(8, 1, 4) && accepts(11, 1, 4), "Int4/UInt4: one element and 4 padding bits");
    check(accepts(8, 2, 4) && accepts(11, 2, 0), "Int4/UInt4: three and four elements");
    check(!accepts(8, 1, 1) && !accepts(8, 1, 2) && !accepts(11, 1, 3), "Int4/UInt4: padding must be 0 or 4 bits");
    check(!accepts(8, 1, uint64_t(1) << 32), "Int4: padding_bits is read as 64 bits");
    check(accepts(12, 1, 2) && !accepts(12, 1, 0), "UInt3: payload bits minus padding must divide by 3");
    check(accepts(1, 2, 0xdeadbeef12345678ULL), "byte-aligned types ignore descriptor + 24");
}

void test_mil_ir() {
    pk::MilFunc acc(false);
    const std::string ln = acc.layer_norm("x", 1024, 32, 64, 192);
    const std::string sig = acc.sigmoid_op("[1,1024,1,32]", ln);
    const std::string sil = acc.silu_op("[1,1024,1,32]", sig);
    const std::string dw = acc.dw_conv(sil, 1024, 32, 9, 256, 384, 512);
    const std::string w_fp16 = acc.conv1x1(dw, 1024, 1024, 32, {640, 0, false});
    const std::string w_q8 = acc.conv1x1(w_fp16, 1024, 1024, 32, {768, 896, true});
    const std::string ir_acc = acc.finish("main", "tensor<fp16, [1,1024,1,32]> x", w_q8);

    check(ir_acc.find("func main<ios18>(") != std::string::npos, "MIL function header");
    check(ir_acc.find("fp16(0.25)") != std::string::npos && ir_acc.find("fp16(1.0)") != std::string::npos &&
              ir_acc.find("epsilon=fp16(6.10352e-5)") != std::string::npos,
          "0.25-peak guarded layer_norm emitted");
    check(ir_acc.find("= tanh(") != std::string::npos && ir_acc.find("= sigmoid(") == std::string::npos,
          "accurate_sigmoid/silu uses tanh without native sigmoid");
    check(ir_acc.find("constexpr_blockwise_shift_scale") != std::string::npos, "Q8 weight emits blockwise scale op");
    check(ir_acc.find("dws_") != std::string::npos, "dw_conv scale_off emits trailing multiply");

    pk::MilFunc fast(true);
    const std::string f_sig = fast.sigmoid_op("[1,1024,1,32]", "x");
    const std::string ir_fast = fast.finish("t32", "tensor<fp16, [1,1024,1,32]> x", f_sig);
    check(ir_fast.find("= sigmoid(") != std::string::npos, "fast_ane emits native sigmoid");

    check(throws<std::invalid_argument>([&] { (void)acc.dw_conv("x", 1024, 32, 4, 64, 128); }),
          "even dw_conv kernel throws");
    check(throws<std::invalid_argument>([&] { (void)acc.slice4("x", {0, 4, 0, 0}, {1, 2, 1, 32}); }),
          "inverted slice4 bounds throw");
    check(throws<std::invalid_argument>([&] { (void)acc.reshape4("x", 1, 0, 1, 32); }),
          "non-positive reshape4 throws");

    const char *prev = std::getenv("ANE_DICTATE_FAST_ANE");
    const std::optional<std::string> saved = prev ? std::optional<std::string>(prev) : std::nullopt;
    ::unsetenv("ANE_DICTATE_FAST_ANE");
    check(!pk::fast_ane_enabled(), "fast_ane_enabled defaults to false");
    ::setenv("ANE_DICTATE_FAST_ANE", "1", 1);
    check(pk::fast_ane_enabled(), "fast_ane_enabled reads ANE_DICTATE_FAST_ANE=1");
    ::setenv("ANE_DICTATE_FAST_ANE", "0", 1);
    check(!pk::fast_ane_enabled(), "fast_ane_enabled requires exact 1");
    if (saved)
        ::setenv("ANE_DICTATE_FAST_ANE", saved->c_str(), 1);
    else
        ::unsetenv("ANE_DICTATE_FAST_ANE");

    pk::MilFunc bare(false);
    const std::string bare_ln = bare.layer_norm("x", 1024, 32, 64, 192, false);
    const std::string ir_bare = bare.finish("main", "tensor<fp16, [1,1024,1,32]> x", bare_ln);
    check(ir_bare.find("layer_norm(x=x,") != std::string::npos &&
              ir_bare.find("epsilon=fp16(6.10352e-5)") != std::string::npos,
          "unguarded layer_norm reads x directly with the FP16 epsilon");
    check(ir_bare.find("reduce_max") == std::string::npos && ir_bare.find("real_div") == std::string::npos &&
              ir_bare.find("= abs(") == std::string::npos,
          "unguarded layer_norm emits no peak-guard ops");
    check(throws<std::invalid_argument>([&] { (void)bare.layer_norm("x", 0, 32, 64, 192, false); }),
          "non-positive layer_norm dims throw");

    check(pk::ln_is_guarded(pk::LnGuard::All, 0) && pk::ln_is_guarded(pk::LnGuard::All, 23), "LnGuard::All");
    check(pk::ln_is_guarded(pk::LnGuard::L0Only, 0) && !pk::ln_is_guarded(pk::LnGuard::L0Only, 1),
          "LnGuard::L0Only guards layer 0 only");
    check(!pk::ln_is_guarded(pk::LnGuard::None, 0) && !pk::ln_is_guarded(pk::LnGuard::None, 23), "LnGuard::None");

    const char *prev_ln = std::getenv("ANE_DICTATE_UNGUARDED_LN");
    const std::optional<std::string> saved_ln = prev_ln ? std::optional<std::string>(prev_ln) : std::nullopt;
    ::unsetenv("ANE_DICTATE_UNGUARDED_LN");
    check(!pk::unguarded_ln_enabled() && pk::ln_guard_from_env() == pk::LnGuard::All,
          "LayerNorm guard defaults to all layers");
    ::setenv("ANE_DICTATE_UNGUARDED_LN", "1", 1);
    check(pk::unguarded_ln_enabled() && pk::ln_guard_from_env() == pk::LnGuard::None,
          "ANE_DICTATE_UNGUARDED_LN=1 drops every guard");
    ::setenv("ANE_DICTATE_UNGUARDED_LN", "l0", 1);
    check(!pk::unguarded_ln_enabled() && pk::ln_guard_from_env() == pk::LnGuard::L0Only,
          "ANE_DICTATE_UNGUARDED_LN=l0 keeps the layer-0 guard");
    ::setenv("ANE_DICTATE_UNGUARDED_LN", "0", 1);
    check(pk::ln_guard_from_env() == pk::LnGuard::All, "ANE_DICTATE_UNGUARDED_LN requires exact 1 or l0");
    if (saved_ln)
        ::setenv("ANE_DICTATE_UNGUARDED_LN", saved_ln->c_str(), 1);
    else
        ::unsetenv("ANE_DICTATE_UNGUARDED_LN");
}
// Naive planar [channels][stride] -> row-major [valid_t][channels], the definition the block transposes must match.
template <class T> std::vector<float> reference_transpose(const std::vector<T> &src, size_t stride, size_t channels,
                                                         size_t valid_t) {
    std::vector<float> out(valid_t * channels);
    for (size_t c = 0; c < channels; ++c)
        for (size_t t = 0; t < valid_t; ++t)
            out[t * channels + c] = float(src[c * stride + t]);
    return out;
}

bool transpose_checked(const float16_t *src, size_t stride, size_t channels, size_t valid_t, float *dst) {
    return pk::transpose_planar_f16_to_row_checked(src, stride, channels, valid_t, dst);
}
bool transpose_checked(const float *src, size_t stride, size_t channels, size_t valid_t, float *dst) {
    return pk::transpose_planar_f32_to_row_checked(src, stride, channels, valid_t, dst);
}

// One geometry: `slack` columns past valid_t in every row hold NaN and Inf, which must be neither copied nor reported.
// Without slack the source ends at its last valid value, so ASan sees any read past it.
template <class T> void check_transpose(size_t channels, size_t valid_t, size_t slack) {
    const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
    const size_t stride = valid_t + slack;
    std::vector<T> src(valid_t == 0 ? 0 : (channels - 1) * stride + valid_t + slack);
    for (size_t c = 0; c < channels; ++c) {
        for (size_t t = 0; t < valid_t; ++t) // multiples of 1/8 below 1024: exact in FP16
            src[c * stride + t] = T(float(int((c * 131 + t * 17) % 16001) - 8000) * 0.125f);
        for (size_t t = valid_t; t < stride && valid_t > 0; ++t)
            src[c * stride + t] = T((c + t) % 2 ? nan : (c % 3 ? inf : -inf));
    }
    if (valid_t > 0 && channels > 2) { // values the checker must not mistake for non-finite ones
        src[0] = T(-0.f);
        src[stride] = T(65504.f);                     // the largest FP16
        src[2 * stride] = T(sizeof(T) == 4 ? std::numeric_limits<float>::max() : 0x1p-24f); // a denormal in FP16
    }
    constexpr size_t guard = 8;
    constexpr float sentinel = -12345.5f;
    const size_t n = valid_t * channels;
    const auto want = reference_transpose(src, stride, channels, valid_t);
    std::vector<float> got(n + guard, sentinel);
    check(transpose_checked(src.data(), stride, channels, valid_t, got.data()), "finite planar input is accepted");
    check(n == 0 || std::memcmp(got.data(), want.data(), n * sizeof(float)) == 0, "block transpose is bit-exact");
    check(std::all_of(got.begin() + std::ptrdiff_t(n), got.end(), [&](float v) { return v == sentinel; }),
          "block transpose writes nothing past [valid_t][channels]");
    if (n == 0)
        return;

    // Every value of the last block row/column, the scalar tails and the corners, poisoned one at a time.
    std::vector<std::pair<size_t, size_t>> at{{0, 0}, {channels - 1, 0}, {0, valid_t - 1}, {channels - 1, valid_t - 1},
                                              {channels / 2, valid_t / 2}};
    for (size_t c = channels >= 5 ? channels - 5 : 0; c < channels; ++c)
        for (size_t t = valid_t >= 5 ? valid_t - 5 : 0; t < valid_t; ++t)
            at.emplace_back(c, t);
    for (const auto &[c, t] : at)
        for (const float poison : {nan, inf, -inf}) {
            const T saved = std::exchange(src[c * stride + t], T(poison));
            check(!transpose_checked(src.data(), stride, channels, valid_t, got.data()),
                  "NaN and +-Inf are reported wherever they sit");
            src[c * stride + t] = saved;
        }
    check(transpose_checked(src.data(), stride, channels, valid_t, got.data()), "restored input is finite again");
}

void test_transpose_planar() {
    for (const size_t channels : {size_t(1), size_t(3), size_t(4), size_t(5), size_t(8), size_t(13), size_t(pk::joint_dim)})
        for (const size_t valid_t : {size_t(0), size_t(1), size_t(3), size_t(4), size_t(5), size_t(17), size_t(32)})
            for (const size_t slack : {size_t(0), size_t(3)}) {
                check_transpose<float16_t>(channels, valid_t, slack);
                check_transpose<float>(channels, valid_t, slack);
            }
    // The geometry of the large encoder bucket: [joint_dim][bucket_large] read at an odd valid_t.
    check_transpose<float16_t>(size_t(pk::joint_dim), 111, 1);
    check_transpose<float>(size_t(pk::joint_dim), 111, 1);
}

// A backend whose encoder hands out canned frames, so what ParakeetBackend adds to an encoder shows on its own.
class CannedBackend final : public pk::ParakeetBackend {
  public:
    std::vector<float> enc;
    int valid_t = 0, encoded = 0;

    CannedBackend(pk::TdtDecoder decoder, std::vector<std::string> pieces)
        : ParakeetBackend(std::move(decoder), std::move(pieces)) {}
    const char *encoder_device() const override { return "test"; }

  protected:
    int encode_piece(const float *, size_t, const float *&enc_out) override {
        ++encoded;
        if (valid_t == 0)
            return 0;
        timing_.frontend_ms += 1.0;
        timing_.encoder_ms += 2.0;
        enc_out = enc.data();
        return valid_t;
    }
};

void test_backend() {
    constexpr int t = 6;
    std::vector<std::string> pieces(size_t(pk::vocab), "\xE2\x96\x81x");
    pieces[7] = "\xE2\x96\x81hi";
    const auto decoder = constant_decoder(7, 4);
    CannedBackend backend(decoder, pieces);
    const std::vector<float> clip(dictate::sample_rate, 0.f);

    // A piece the encoder finds too short yields nothing from any entry point and never reaches the decoder.
    check(backend.words(clip, dictate::Language::en).empty() && backend(clip, dictate::Language::en).empty(),
          "no frames, no words");
    const auto none = backend.words_with_alternatives(clip, dictate::Language::en);
    check(none.words.empty() && none.tail_alternatives.empty() && none.decidedness == 1.f, "no frames, no alternatives");
    check(backend.encoded == 3 && backend.timing().decoder_ms == 0.0 && backend.timing().chunks == 1,
          "an empty piece costs no decoder time");

    backend.enc.assign(size_t(t) * pk::joint_dim, 0.f);
    backend.valid_t = t;
    const auto want = pk::detokenize_words(pieces, pk::decode_greedy(decoder, backend.enc.data(), t, 1));
    check(want.size() == 2 && want[0].text == "hi", "reference transcript");
    const auto same = [](const std::vector<dictate::Word> &a, const std::vector<dictate::Word> &b) {
        return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin(), [](const auto &x, const auto &y) {
                   return x.text == y.text && x.start_sample == y.start_sample && x.end_sample == y.end_sample &&
                          x.confidence == y.confidence && x.margin == y.margin;
               });
    };
    check(same(backend.words(clip, dictate::Language::en), want), "words decode the encoder's frames greedily");
    const auto &timing = backend.timing();
    check(timing.frontend_ms == 1.0 && timing.encoder_ms == 2.0 && timing.decoder_ms > 0.0 && timing.chunks == 1,
          "each stage is timed once per piece");
    check(backend(clip, dictate::Language::en) == "hi hi", "text joins the words");

    const auto tail = pk::detokenize_with_alternatives(
        pieces, pk::decode_with_alternatives(decoder, backend.enc.data(), t, 1, pk::ParakeetBackend::tail_frames));
    const auto got = backend.words_with_alternatives(clip, dictate::Language::en);
    check(same(got.words, want) && got.decidedness == tail.decidedness &&
              got.tail_alternatives.size() == tail.tail_alternatives.size(),
          "alternatives come from the 12-frame tail beam");

    // Non-finite frames from an encoder that failed to check them stop at the decoder's ingress.
    backend.enc[5] = std::numeric_limits<float>::quiet_NaN();
    check(throws<std::invalid_argument>([&] { (void)backend.words(clip, dictate::Language::en); }),
          "non-finite frames are refused");
}
} // namespace

// Runs every test, or only the one named by the first argument.
int main(int argc, char **argv) {
    const std::pair<const char *, void (*)()> tests[] = {
        {"safetensors", test_safetensors},
        {"mel", test_mel},
        {"mel_scratch", test_mel_scratch},
        {"subsampling_fp16", test_subsampling_fp16},
        {"decode", test_decode},
        {"decode_margin", test_decode_margin},
        {"decode_alternatives", test_decode_alternatives},
        {"detokenize", test_detokenize},
        {"subsampling_and_cpu_head", test_subsampling_and_cpu_head},
        {"safetensors_nonfinite", test_safetensors_nonfinite},
        {"mel_nonfinite", test_mel_nonfinite},
        {"f16_bounds", test_f16_bounds},
        {"detokenize_bounds", test_detokenize_bounds},
        {"detokenize_utf8", test_detokenize_utf8},
        {"whistle_frontend_nonfinite", test_whistle_frontend_nonfinite},
        {"safetensors_boundaries", test_safetensors_boundaries},
        {"frontend_boundaries", test_frontend_boundaries},
        {"decoder_boundaries", test_decoder_boundaries},
        {"mil_blob", test_mil_blob},
        {"mil_blob_preflight", test_mil_blob_preflight},
        {"mil_ir", test_mil_ir},
        {"transpose_planar", test_transpose_planar},
        {"backend", test_backend},
    };
    int failed = 0;
    for (const auto &[name, test] : tests) {
        if (argc > 1 && std::string(argv[1]) != name)
            continue;
        try {
            test();
        } catch (const std::exception &e) {
            std::cerr << name << ": " << e.what() << '\n';
            ++failed;
        }
    }
    return failed ? 1 : 0;
}
