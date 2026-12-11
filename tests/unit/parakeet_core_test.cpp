// frontend.cpp is compiled into this test (the whistle library needs the ANE runtime); it calls the new CBLAS API.
#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK
#endif
#include "ane/fp16.hpp"
#include "ane/mil_blob.hpp"
#include "ane/mil_ir.hpp"
#include "asr/parakeet/common.hpp"
#include "asr/parakeet/hotwords.hpp"
#include "asr/parakeet/parakeet_coreml.hpp"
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
#include <set>
#include <sstream>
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

    // Incremental growing, single-frame (+160), repeated (dirty=0), shrinking, and regrowing prefixes must all be
    // bit-for-bit identical to fresh one-off compute_mel calls and allocate nothing once warmed.
    pk::MelScratch stream_sc;
    (void)frontend.compute(long_clip.data(), int(long_clip.size()), frames, stream_sc);
    const float *prev_ptr = stream_sc.prev_samples.data();
    const size_t prev_cap = stream_sc.prev_samples.capacity();
    for (int len : {1600, 1760, 1760, 2880, 3040, 1120, 2880, 4160, 5440, 6720, 8000}) {
        int f_inc = 0, f_ref = 0;
        const auto &inc = frontend.compute(long_clip.data(), len, f_inc, stream_sc);
        const auto fresh = frontend.compute(long_clip.data(), len, f_ref);
        check(f_inc == f_ref && inc == fresh, "incremental mel prefix cache is bit-exact with one-off compute_mel");
    }
    check(stream_sc.prev_samples.data() == prev_ptr && stream_sc.prev_samples.capacity() == prev_cap,
          "incremental mel prefix buffer does not reallocate");

    // Switching filterbank on a warmed MelScratch invalidates the cached log-mel rows instead of returning stale output.
    std::vector<float> scaled_fb = frontend.filterbank;
    for (float &w : scaled_fb)
        w *= 2.f;
    int f_sw = 0, f_sw_ref = 0;
    const auto &sw_cached = pk::compute_mel(long_clip.data(), 4000, scaled_fb, frontend.hann, f_sw, stream_sc);
    const auto sw_fresh = pk::compute_mel(long_clip.data(), 4000, scaled_fb, frontend.hann, f_sw_ref);
    check(f_sw == f_sw_ref && sw_cached == sw_fresh, "filterbank switch invalidates incremental mel cache");

    // A failing non-finite call must invalidate cache metadata so a following valid call matches fresh compute_mel.
    auto poisoned = long_clip;
    poisoned[3000] = std::numeric_limits<float>::quiet_NaN();
    check(throws<std::invalid_argument>([&] { (void)frontend.compute(poisoned.data(), 4000, frames, stream_sc); }),
          "non-finite sample throws with warmed scratch");
    int f_rec = 0, f_rec_ref = 0;
    const auto &rec = frontend.compute(long_clip.data(), 4000, f_rec, stream_sc);
    const auto rec_fresh = frontend.compute(long_clip.data(), 4000, f_rec_ref);
    check(f_rec == f_rec_ref && rec == rec_fresh, "mel scratch recovers cleanly after non-finite throw");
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

// Subsampling::run multiplies by out_w rounded to FP16 values (the weights of the FP16 encoder export). Against the
// definition evaluated with the same weights only float32 rounding remains; against the FP32 weights the FP16 rounding
// of out_w adds less than 1e-3 of the largest output. Odd frame counts exercise the padded last row of every stride-2
// layer.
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
    std::vector<float16_t> half(out_w32.size());
    check(pk::to_f16(out_w32.data(), half.data(), out_w32.size()), "out_w fits FP16");
    std::vector<float> out_w16(out_w32.size());
    pk::f16_to_f32(half.data(), out_w16.data(), out_w16.size());
    sub.out_w = out_w16;

    pk::Subsampling::Scratch scratch;
    std::vector<std::vector<float>> results;
    const int frame_counts[] = {41, 19, 8, 1, 41};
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

// A feature decoder whose prediction network is not silent: pseudo-random embeddings, LSTM and joint.pred weights, and
// output rows that read the whole joint activation, so that the tokens chosen depend on the tokens before them.
pk::TdtDecoder history_decoder() {
    pk::TdtDecoder d = feature_decoder();
    uint32_t seed = 12345;
    const auto next = [&seed] { return seed = seed * 1664525u + 1013904223u; };
    const auto unit = [&next] { return float(next() >> 8) * (1.f / 8388608.f) - 1.f; }; // [-1, 1)
    for (auto &v : d.embed)
        v = float16_t(unit());
    for (auto *m : {&d.wx[0], &d.wx[1], &d.wh[0], &d.wh[1]}) {
        for (auto &v : m->w)
            v = int8_t(int(next() >> 24) - 128);
        std::fill(m->scale.begin(), m->scale.end(), 1.f / 2048.f);
    }
    for (auto &v : d.pred_w)
        v = unit() * 0.5f;
    for (const int output : feature_outputs)
        for (size_t c = feature_outputs.size(); c < size_t(pk::joint_dim); ++c)
            d.out.w[size_t(output) * pk::joint_dim + c] = int8_t(int(next() >> 24) - 128);
    return d;
}

bool same_tokens(const std::vector<pk::Token> &a, const std::vector<pk::Token> &b) {
    return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin(), [](const pk::Token &x, const pk::Token &y) {
               return x.id == y.id && x.start_frame == y.start_frame && x.end_frame == y.end_frame &&
                      x.prob == y.prob && x.margin == y.margin;
           });
}

// Decoding with a PredictorCache gives the tokens of decoding without one, bit for bit, whatever was decoded before.
void test_decode_predictor_cache() {
    constexpr int t = 48;
    const auto d = history_decoder();
    // Contested frames: which of 7, 9 and 11 wins them is up to the prediction network, i.e. to the tokens so far.
    const auto clip = [&](int frames, int change_from) {
        std::vector<float> enc(size_t(frames) * pk::joint_dim, 0.f);
        for (int f = 0; f < frames; ++f) {
            if (f % 4 == 3)
                set_frame(enc, f, pk::blank);
            else if (f < change_from)
                set_frame(enc, f, 7, {{9, 0.25f}, {11, 0.5f}});
            else
                set_frame(enc, f, f % 2 ? 9 : 7); // decided: the floor of -20 is out of the prediction network's reach
        }
        return enc;
    };
    const auto a = clip(t, t), longer = clip(t + 16, t + 16), diverging = clip(t, 20), shorter = clip(12, 12);
    const auto plain_a = pk::decode_greedy(d, a.data(), t, 1);
    std::set<int> ids;
    for (const auto &tok : plain_a)
        ids.insert(tok.id);
    check(plain_a.size() >= 30 && ids.size() >= 2, "the token history decides contested frames");

    // The lanes only share out the matrix products: the same tokens, bit for bit, on one core and on several.
    for (const size_t lanes : {2u, 3u, 4u, 6u})
        check(same_tokens(pk::decode_greedy(d, a.data(), t, lanes), plain_a), "lanes do not change the tokens");

    pk::PredictorCache cache;
    check(same_tokens(pk::decode_greedy(d, a.data(), t, 1, nullptr, &cache), plain_a), "cold cache");
    check(cache.ids.size() == plain_a.size() && cache.states.size() >= plain_a.size(), "the decode is remembered");
    check(same_tokens(pk::decode_greedy(d, a.data(), t, 1, nullptr, &cache), plain_a), "the same clip again");
    check(same_tokens(pk::decode_greedy(d, longer.data(), t + 16, 1, nullptr, &cache),
                      pk::decode_greedy(d, longer.data(), t + 16, 1)),
          "a clip that goes on");
    const auto plain_div = pk::decode_greedy(d, diverging.data(), t, 1);
    size_t shared = 0;
    while (shared < plain_div.size() && plain_div[shared].id == plain_a[shared].id)
        ++shared;
    check(shared >= 4 && shared + 4 <= plain_div.size(), "the diverging clip shares some first tokens only");
    check(same_tokens(pk::decode_greedy(d, diverging.data(), t, 1, nullptr, &cache), plain_div), "a shared prefix only");
    {
        // What the cache holds now is what a cold decode of that clip leaves behind.
        pk::PredictorCache fresh;
        (void)pk::decode_greedy(d, diverging.data(), t, 1, nullptr, &fresh);
        check(cache.ids == fresh.ids && cache.states.size() == fresh.states.size(), "the cache follows the new tokens");
        for (size_t k = 0; k < fresh.states.size(); ++k)
            check(std::memcmp(&cache.states[k], &fresh.states[k], sizeof fresh.states[k]) == 0, "cached state");
    }
    check(same_tokens(pk::decode_greedy(d, shorter.data(), 12, 1, nullptr, &cache),
                      pk::decode_greedy(d, shorter.data(), 12, 1)),
          "a shorter clip");
    check(same_tokens(pk::decode_greedy(d, a.data(), t, 1, nullptr, &cache), plain_a), "back to the first clip");
    check(pk::decode_greedy(d, a.data(), 0, 1, nullptr, &cache).empty(), "no frames");

    // Past max_states tokens the cache stops growing and decoding goes on through the LSTM.
    const int long_t = int(pk::PredictorCache::max_states) * 2;
    std::vector<float> long_enc(size_t(long_t) * pk::joint_dim, 0.f);
    for (int f = 0; f < long_t; ++f)
        set_frame(long_enc, f, f % 3 ? 7 : 9, {{11, 0.25f}});
    const auto plain_long = pk::decode_greedy(d, long_enc.data(), long_t, 1);
    check(plain_long.size() > pk::PredictorCache::max_states, "more tokens than the cache holds");
    for (int pass = 0; pass < 2; ++pass)
        check(same_tokens(pk::decode_greedy(d, long_enc.data(), long_t, 1, nullptr, &cache), plain_long),
              "beyond the cache capacity");
    check(cache.ids.size() <= pk::PredictorCache::max_states && cache.states.size() <= pk::PredictorCache::max_states,
          "the cache is bounded");
}

// Token 7 on every even frame and blank on every odd one, all decided.
std::vector<float> steady_clip(int t) {
    std::vector<float> enc(size_t(t) * pk::joint_dim, 0.f);
    for (int f = 0; f < t; ++f)
        set_frame(enc, f, f % 2 ? pk::blank : 7);
    return enc;
}

bool near(float got, double want, double tolerance = 2e-3) { return std::fabs(double(got) - want) <= tolerance; }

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
    const auto words = pk::detokenize_words(pieces, word_tokens, dictate::Language::en);
    check(words.size() == 2 && words[0].text == "seven" && words[0].margin == 0.1f && words[1].margin == 1.f,
          "word margin is the smallest token margin");
    check(near(words[0].confidence, std::sqrt(0.9 * 0.4), 1e-5), "word confidence unchanged");
    const std::vector<pk::Token> odd = {{7, 0, 1, 0.9f, std::numeric_limits<float>::quiet_NaN()}, {9, 1, 2, 0.4f, 5.f}};
    check(pk::detokenize_words(pieces, odd, dictate::Language::en)[0].margin == -1.f, "NaN margin takes the floor");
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
    const auto words = pk::detokenize_words(pieces, tokens, dictate::Language::en);
    check(words.size() == 2, "two words (control token skipped)");
    check(words[0].text == "Hello" && words[0].start_sample == 1 * 1280 && words[0].end_sample == 2 * 1280,
          "first word + start/end timestamp");
    check(words[1].text == "world!?" && words[1].start_sample == 2 * 1280 && words[1].end_sample == 5 * 1280,
          "second word + punct merge + byte fallback keeps spoken letter end_sample");
    check(pk::join_words(words) == "Hello world!?", "join_words");

    // Standalone punctuation still records a non-empty [start_sample, end_sample] span.
    const std::vector<pk::Token> lone_punct = {{3, 4, 6, 0.9f}};
    const auto punct_words = pk::detokenize_words(pieces, lone_punct, dictate::Language::en);
    check(punct_words.size() == 1 && punct_words[0].text == "!" && punct_words[0].start_sample == 4 * 1280 &&
              punct_words[0].end_sample == 6 * 1280,
          "standalone punctuation retains its own timestamp");

    // Delayed sentence period emitted seconds later at the growing window's right edge must not inflate the spoken
    // word's end_sample (which LiveStream uses to detect pauses in cafe babble).
    const std::vector<std::string> cafe_pieces = {"\xE2\x96\x81welcome", "\xE2\x96\x81gospel", "."};
    const std::vector<pk::Token> cafe_tokens = {{0, 3, 7, 0.96f}, {1, 8, 13, 0.96f}, {2, 55, 56, 0.92f}};
    const auto cafe_words = pk::detokenize_words(cafe_pieces, cafe_tokens, dictate::Language::en);
    check(cafe_words.size() == 2 && cafe_words[1].text == "gospel." && cafe_words[1].start_sample == 8 * 1280 &&
              cafe_words[1].end_sample == 13 * 1280,
          "delayed window-edge period keeps word end_sample at spoken letters");

    // A closing quote or bracket attached to a word has no sound either: emitted with the delayed period, it must
    // not move end_sample. An opening one starts its word, and a letter after an apostrophe still ends it.
    const std::vector<std::string> quote_pieces = {"\xE2\x96\x81said", "\xE2\x96\x81\"", "yes", "\"", ".",
                                                   "\xE2\x96\x81(",    "no",          ")",   "]", "'",
                                                   "\xE2\x96\x81" "don", "t"};
    const std::vector<pk::Token> quote_tokens = {{0, 1, 3, 0.9f},   {1, 4, 5, 0.9f},   {2, 5, 8, 0.9f},
                                                 {3, 40, 41, 0.9f}, {4, 41, 42, 0.9f}, {5, 43, 44, 0.9f},
                                                 {6, 44, 46, 0.9f}, {7, 70, 71, 0.9f}, {8, 71, 72, 0.9f},
                                                 {9, 72, 73, 0.9f}, {10, 74, 76, 0.9f}, {9, 76, 77, 0.9f},
                                                 {11, 77, 78, 0.9f}, {9, 90, 91, 0.9f}};
    const auto quoted = pk::detokenize_words(quote_pieces, quote_tokens, dictate::Language::en);
    check(quoted.size() == 4 && quoted[1].text == "\"yes\"." && quoted[1].start_sample == 4 * 1280 &&
              quoted[1].end_sample == 8 * 1280,
          "delayed closing quote + period keep end_sample at the spoken letters");
    check(quoted.size() == 4 && quoted[2].text == "(no)]'" && quoted[2].start_sample == 43 * 1280 &&
              quoted[2].end_sample == 46 * 1280,
          "delayed closing bracket and quote keep end_sample at the spoken letters");
    check(quoted.size() == 4 && quoted[3].text == "don't'" && quoted[3].end_sample == 78 * 1280,
          "a letter after an apostrophe ends the word; a trailing quote does not");
    const auto lone_quote = pk::detokenize_words(quote_pieces, {{1, 4, 6, 0.9f}}, dictate::Language::en);
    check(lone_quote.size() == 1 && lone_quote[0].text == "\"" && lone_quote[0].end_sample == 6 * 1280,
          "a standalone quote keeps its own timestamp");
}

// A decoder that reads the token and the duration of every frame off the encoder frame, and whose prediction network
// remembers one thing: after "." (11) or "?" (13) the same mark cannot win again until another token was emitted.
// Feature k of a frame is the logit of the k-th of span_outputs as in feature_decoder(); feature
// span_outputs.size() + i, where set, makes duration i win. The LSTM forgets everything at each token (forget gate
// closed, input and output gates open) and its cell j of both layers follows embedding column j, which is set for
// the two marks alone; joint.pred turns that cell into a penalty on the mark's own feature.
constexpr std::array<int, 7> span_outputs{7, 9, pk::blank, 11, 13, 15, 17};

pk::TdtDecoder span_decoder() {
    pk::TdtDecoder d = constant_decoder(0, 1);
    std::fill(d.out.bias.begin(), d.out.bias.end(), -20.f);
    d.dur_b.fill(0.f);
    for (size_t k = 0; k < span_outputs.size(); ++k) {
        d.out.w[size_t(span_outputs[k]) * pk::joint_dim + k] = 127;
        d.out.scale[size_t(span_outputs[k])] = 1.f / 127.f;
    }
    for (size_t i = 0; i < pk::durations.size(); ++i)
        d.dur_w[i * pk::joint_dim + span_outputs.size() + i] = 1.f;
    const size_t n = size_t(pk::pred_dim);
    const std::array<int, 2> marks{11, 13};
    for (size_t j = 0; j < marks.size(); ++j) {
        d.embed[size_t(marks[j]) * n + j] = float16_t(8.f);
        const size_t feature = size_t(std::find(span_outputs.begin(), span_outputs.end(), marks[j]) - span_outputs.begin());
        d.pred_w[feature * n + j] = -100.f;
        for (auto &wx : d.wx) {
            wx.w[(2 * n + j) * n + j] = 127; // the cell candidate of unit j reads input j
            wx.scale[2 * n + j] = 10.f / 127.f;
        }
    }
    for (auto &wx : d.wx) {
        std::fill_n(wx.bias.begin(), n, 20.f);                           // input gate open
        std::fill_n(wx.bias.begin() + std::ptrdiff_t(n), n, -20.f);      // forget gate closed
        std::fill_n(wx.bias.begin() + std::ptrdiff_t(3 * n), n, 20.f);   // output gate open
    }
    return d;
}

// TDT (step, skip) to word spans: a token lasts from the frame it is emitted on to the frame its duration skips to,
// a token of duration 0 one frame, and a word from the start of its first piece to the end of its last.
void test_tdt_word_spans() {
    constexpr int t = 16;
    constexpr size_t frame = 1280; // samples: 80 ms
    const auto d = span_decoder();
    std::vector<float> enc(size_t(t) * pk::joint_dim, 0.f);
    // Frame `f` emits `output` with `skip`; a mark of skip 0 leaves the frame to the blank behind it.
    const auto set = [&](int f, int output, int skip) {
        for (size_t k = 0; k < span_outputs.size(); ++k) {
            if (span_outputs[k] == output)
                enc[size_t(f) * pk::joint_dim + k] = feature_peak;
            else if (span_outputs[k] == pk::blank)
                enc[size_t(f) * pk::joint_dim + k] = feature_peak - 2.f;
        }
        enc[size_t(f) * pk::joint_dim + span_outputs.size() + size_t(skip)] = 8.f;
    };
    set(0, 7, 2);          // "▁hel"  frames [0, 2)
    set(2, 9, 1);          // "lo"    [2, 3)
    set(3, 11, 0);         // "."     skip 0: [3, 4), the decoder stays on frame 3
    set(4, pk::blank, 1);  // a pause of one frame
    set(5, 15, 4);         // "▁wor"  [5, 9)
    set(9, 17, 3);         // "ld"    [9, 12)
    set(12, 13, 0);        // "?"     skip 0: [12, 13)
    set(13, 7, 4);         // "▁hel"  [13, 17) clamped to the clip: [13, 16)

    const auto tokens = pk::decode_greedy(d, enc.data(), t, 1);
    const std::array<std::array<int, 3>, 7> want{{{7, 0, 2}, {9, 2, 3}, {11, 3, 4}, {15, 5, 9}, {17, 9, 12}, {13, 12, 13}, {7, 13, 16}}};
    check(tokens.size() == want.size(), "one token per emission: a mark of skip 0 is emitted once");
    for (size_t i = 0; i < want.size(); ++i)
        check(tokens[i].id == want[i][0] && tokens[i].start_frame == want[i][1] && tokens[i].end_frame == want[i][2],
              "token span: from its frame to the frame its duration skips to");
    check(same_tokens(pk::decode_greedy(d, enc.data(), t, 4), tokens), "lanes do not change the spans");

    std::vector<std::string> pieces(size_t(pk::vocab), "x");
    pieces[7] = "\xE2\x96\x81hel";
    pieces[9] = "lo";
    pieces[11] = ".";
    pieces[13] = "?";
    pieces[15] = "\xE2\x96\x81wor";
    pieces[17] = "ld";
    const auto words = pk::detokenize_words(pieces, tokens, dictate::Language::en);
    check(words.size() == 3 && words[0].text == "hello." && words[1].text == "world?" && words[2].text == "hel",
          "pieces and attached marks make words");
    check(words[0].start_sample == 0 && words[0].end_sample == 3 * frame,
          "a word spans its spoken pieces (skips 2 and 1), excluding trailing silent mark");
    check(words[1].start_sample == 5 * frame && words[1].end_sample == 12 * frame,
          "a word after a pause spans its spoken pieces (skips 4 and 3), excluding trailing mark");
    check(words[2].start_sample == 13 * frame && words[2].end_sample == size_t(t) * frame,
          "the last word ends with the clip");
    for (size_t i = 0; i < words.size(); ++i)
        check(words[i].start_sample < words[i].end_sample &&
                  (i == 0 || (words[i - 1].start_sample <= words[i].start_sample &&
                              words[i - 1].end_sample <= words[i].start_sample)),
              "word intervals are not empty and do not go back or overlap");

    // Every duration: a one-piece word of skip s lasts s frames (80 to 320 ms), and the next begins where it ends.
    std::vector<float> steps(size_t(t) * pk::joint_dim, 0.f);
    std::swap(enc, steps);
    int at = 0;
    for (const int skip : {1, 2, 3, 4}) {
        set(at, 15, skip);
        at += skip;
    }
    const auto step_words = pk::detokenize_words(pieces, pk::decode_greedy(d, enc.data(), at, 1), dictate::Language::en);
    check(step_words.size() == 4, "one word per token");
    size_t start = 0;
    for (size_t i = 0; i < step_words.size(); ++i) {
        check(step_words[i].start_sample == start && step_words[i].end_sample == start + (i + 1) * frame,
              "a word of skip s lasts s frames");
        start = step_words[i].end_sample;
    }
}

// Vocalized hesitations are left out of the words; everything that merely looks like one stays.
void test_detokenize_hesitations() {
    // One piece per word; a token's piece is looked up by the word's index in `vocabulary`.
    const std::vector<std::string> vocabulary = {
        "uh",   "Uh,",  "uhh",    "uhm",    "um",     "Um...", "Um",   "umm",      "hm",   "Hmm.",  "hmm?",    "mm",       "Mm-hmm.",
        "er",   "Er",   "Erm,",   "äh",     "Äh,",    "ähm",   "Ähm.", "öhm",      "öh",   "Öh,",   "heu",    "Heu,",
        "euh",  "Euh,",  "ehm",     "yeah",     "Yeah.",
        "year", "years","yes",    "yet",    "umbrella","uh-huh","ER",  "MM",       "5",    "kommt", "I",       "think",    "so",
        "hmmm", "human","her",    "mmm",    "...",    "summer","yeah-yeah",
        "die",  "van",  "check",  "the",
    };
    std::vector<std::string> pieces;
    for (const auto &word : vocabulary)
        pieces.push_back("\xE2\x96\x81" + word);
    using dictate::Language;
    const auto said = [&](std::initializer_list<const char *> spoken, Language language, float prob = 0.99f,
                          float margin = 0.98f) {
        std::vector<pk::Token> tokens;
        for (const char *word : spoken) {
            const auto at = std::find(vocabulary.begin(), vocabulary.end(), word);
            check(at != vocabulary.end(), "test word is in the vocabulary");
            const int frame = int(tokens.size());
            tokens.push_back({int(at - vocabulary.begin()), frame, frame + 1, prob, margin});
        }
        return pk::detokenize_words(pieces, tokens, language);
    };
    const auto text = [&](std::initializer_list<const char *> spoken, Language language = Language::en) {
        return pk::join_words(said(spoken, language));
    };

    check(text({"uh"}).empty() && text({"um"}).empty() && text({"hmm?"}).empty(), "uh, um and hmm alone are dropped");
    check(text({"Uh,", "I", "um", "think", "Hmm.", "so"}) == "I think so", "hesitations inside a sentence are dropped");
    check(text({"uh", "Uh,", "uhh", "um", "Um...", "umm", "hm", "Hmm.", "hmm?", "mm", "Mm-hmm.", "er", "Erm,"}).empty(),
          "every listed hesitation is dropped, whatever its case and outer punctuation");
    const auto kept = said({"I", "um", "think"}, Language::en);
    check(kept.size() == 2 && kept[1].text == "think" && kept[1].start_sample == 2 * 1280 &&
              kept[1].end_sample == 3 * 1280,
          "the words around a hesitation keep their timestamps");

    // "yeah" is what the model writes for a breath or a hum: kept only when it was sure on both counts.
    check(pk::join_words(said({"Yeah."}, Language::en, 0.60f, 0.90f)).empty(), "low-confidence Yeah. is dropped");
    check(pk::join_words(said({"Yeah."}, Language::en, 0.95f, 0.30f)).empty(), "low-margin Yeah. is dropped");
    check(pk::join_words(said({"yeah"}, Language::en, 0.77f, 0.45f)).empty(), "yeah just under 0.78 is dropped");
    check(pk::join_words(said({"yeah"}, Language::en, 0.78f, 0.44f)).empty(), "yeah just under margin 0.45 is dropped");
    check(pk::join_words(said({"yeah"}, Language::en, 0.78f, 0.45f)) == "yeah", "yeah at both thresholds is kept");
    check(pk::join_words(said({"Yeah.", "I", "think", "so"}, Language::en, 0.95f, 0.90f)) == "Yeah. I think so",
          "high-confidence Yeah is kept");
    const float nan = std::numeric_limits<float>::quiet_NaN();
    check(pk::join_words(said({"yeah"}, Language::en, 0.95f, nan)).empty(), "yeah with a NaN margin is dropped");

    // Words that contain or resemble a hesitation, at any confidence.
    for (const float prob : {0.99f, 0.05f}) {
        check(pk::join_words(said({"year", "years", "yes", "yet", "umbrella", "uh-huh"}, Language::en, prob, prob)) ==
                  "year years yes yet umbrella uh-huh",
              "year, years, yes, yet, umbrella and uh-huh are preserved");
        check(pk::join_words(said({"hmmm", "human", "her", "mmm", "...", "summer", "yeah-yeah"}, Language::en, prob,
                                  prob)) == "hmmm human her mmm... summer yeah-yeah",
              "near misses are preserved");
        check(pk::join_words(said({"ER", "MM"}, Language::en, prob, prob)) == "ER MM", "abbreviations are preserved");
        check(pk::join_words(said({"5", "mm"}, Language::en, prob, prob)) == "5 mm", "5 mm unit is preserved");
    }

    // "um" and "er" are words in German, Dutch, Portuguese, Danish, and Swedish; the other hesitations are not.
    for (const Language language : {Language::de, Language::nl, Language::pt, Language::da, Language::sv})
        check(text({"er", "um", "uh", "Hmm.", "Erm,"}, language) == "er um",
              "um and er are kept as words in de, nl, pt, da, and sv");
    for (const Language language : {Language::en, Language::fr, Language::es, Language::it, Language::pl, Language::detect})
        check(text({"er", "um", "I"}, language) == "I", "um and er are hesitations elsewhere and by default");
    check(text({"uhm", "äh", "Äh,", "ähm", "Ähm.", "öhm", "öh", "Öh,", "euh", "Euh,", "ehm"}, Language::de).empty(),
          "multilingual hesitations including German öh/Öh are dropped in de");
    check(text({"öh", "Öh,"}, Language::en) == "öh Öh,", "German-only öh is kept in en");
    check(text({"öh"}, Language::nl) == "öh", "German-only öh is kept in nl");
    check(text({"heu", "Heu,", "euh"}, Language::fr).empty(), "French heu/Heu is dropped in fr");
    check(text({"heu", "Heu,"}, Language::de) == "heu Heu,", "French-only heu is kept in de (German Heu = hay)");
    check(text({"heu"}, Language::en) == "heu", "French-only heu is kept in en");
    check(text({"Um", "5"}, Language::detect) == "Um 5", "bare Um before digit is preserved as German time preposition");
    check(text({"Um...", "5"}, Language::detect) == "5", "punctuated Um... before digit is still dropped as hesitation");
    check(text({"Er", "kommt", "ähm"}, Language::detect) == "Er kommt",
          "German verb marker preserves Er while dropping ähm");
    check(text({"Um", "check", "the", "van"}, Language::detect) == "check the van",
          "English 'van' does not misclassify utterance as Dutch and drop hesitation stripping");
    check(text({"Um", "the", "die"}, Language::detect) == "the die",
          "English 'die' does not misclassify utterance as German and drop hesitation stripping");
}

void write_named_safetensors_f16(const std::filesystem::path &path,
                                 const std::vector<std::pair<std::string, std::vector<int64_t>>> &specs,
                                 const std::vector<std::vector<float>> &payloads) {
    std::string hdr = "{";
    size_t offset = 0;
    for (size_t i = 0; i < specs.size(); ++i) {
        if (i)
            hdr += ",";
        const size_t bytes = payloads[i].size() * sizeof(float16_t);
        hdr += "\"" + specs[i].first + "\":{\"dtype\":\"F16\",\"shape\":[";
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
    for (const auto &buf : payloads) {
        std::vector<float16_t> h(buf.size());
        for (size_t j = 0; j < buf.size(); ++j)
            h[j] = float16_t(buf[j]);
        out.write(reinterpret_cast<const char *>(h.data()), std::streamsize(h.size() * sizeof(float16_t)));
    }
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
                  head.sub.out_w[5] == float(float16_t(0.3f)) && head.sub.out_w[6] == 0.f,
              "load_cpu_head rounds out_w to FP16");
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

    // Verify F16 cpu_head.safetensors loads accurately and rejects non-finite F16 values.
    specs.pop_back();
    payloads.pop_back();
    const auto cpu_f16_path = std::filesystem::temp_directory_path() / "ane-dictate-cpu-head-f16-test.safetensors";
    write_named_safetensors_f16(cpu_f16_path, specs, payloads);
    {
        const auto head = pk::load_cpu_head(cpu_f16_path.string());
        check(std::fabs(head.sub.out_b[0] - 0.75f) < 1e-3f, "load_cpu_head F16 subsampling bias");
        check(head.sub.out_w.size() == size_t(pk::d_model) * pk::sub_channels * pk::sub_freq &&
                  head.sub.out_w[5] == float(float16_t(0.3f)) && head.sub.out_w[6] == 0.f,
              "load_cpu_head F16 out_w parity");
    }
    payloads[11][0] = std::numeric_limits<float>::infinity();
    write_named_safetensors_f16(cpu_f16_path, specs, payloads);
    check(throws<std::runtime_error>([&] { (void)pk::load_cpu_head(cpu_f16_path.string()); }),
          "F16 cpu_head with Inf throws");
    std::filesystem::remove(cpu_f16_path);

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
        check(throws<std::out_of_range>([&] { (void)pk::detokenize_words(pieces, {{0, 0, 1, 1.f}, bad}, dictate::Language::en); }),
              "token outside the vocabulary or clip throws");

    // Confidence stays in [0, 1] for NaN, negative, and > 1 token probabilities.
    const auto words = pk::detokenize_words(pieces, {{0, 0, 1, std::numeric_limits<float>::quiet_NaN()},
                                                     {0, 1, 2, -3.f},
                                                     {0, 2, 3, 7.f},
                                                     {1, 3, 4, std::numeric_limits<float>::infinity()}},
                                          dictate::Language::en);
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
        return pk::join_words(pk::detokenize_words(pieces, tokens, dictate::Language::en));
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
    for (const float bad : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(),
                            -std::numeric_limits<float>::infinity(), 1e30f}) {
        auto clip = audio;
        clip[4000] = bad;
        check(throws<std::invalid_argument>([&] { (void)frontend(clip.data(), clip.size(), mel.data()); }),
              "whistle non-finite or overflowing sample throws");

        // Trailing partial-hop samples past the last valid frame's Hann window (valid*hop + 40 .. n-1) must not be
        // silently swallowed when non-finite or power-overflowing.
        std::vector<float> trailing(8159, 0.05f);
        trailing.back() = bad;
        check(throws<std::invalid_argument>([&] { (void)frontend(trailing.data(), trailing.size(), mel.data()); }),
              "whistle trailing non-finite or overflowing sample throws (n=8159)");

        std::vector<float> short_trailing(250, 0.05f);
        short_trailing.back() = bad;
        check(throws<std::invalid_argument>(
                  [&] { (void)frontend(short_trailing.data(), short_trailing.size(), mel.data()); }),
              "whistle short trailing non-finite or overflowing sample throws (n=250)");
    }
    check(throws<std::invalid_argument>([&] { (void)frontend(nullptr, 160, mel.data()); }),
          "whistle null samples throws");
    check(throws<std::invalid_argument>([&] { (void)frontend(audio.data(), audio.size(), nullptr); }),
          "whistle null mel throws");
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

    const std::string hdr_i32 = R"({"a":{"dtype":"I32","shape":[2],"data_offsets":[0,8]}})";
    write_raw_safetensors(tmp, hdr_i32.size(), hdr_i32, {1.f, 2.f});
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
            }
    // The geometry of the large encoder bucket: [joint_dim][bucket_large] read at an odd valid_t.
    check_transpose<float16_t>(size_t(pk::joint_dim), 111, 1);

    // Verify 8-wide NEON to_f16_bits + all_finite_f16 ingress guard across aligned and tail lengths.
    for (const size_t len : {size_t(0), size_t(1), size_t(7), size_t(8), size_t(15), size_t(19)}) {
        std::vector<float> src(len, 1.5f);
        std::vector<uint16_t> dst(len, 0u);
        check(pk::to_f16_bits(src.data(), dst.data(), len), "finite values convert cleanly to binary16");
        check(pk::all_finite_f16(reinterpret_cast<const float16_t *>(dst.data()), len), "binary16 output is finite");
        if (len > 0) {
            src[len - 1] = 70000.f;
            check(!pk::to_f16_bits(src.data(), dst.data(), len), "FP16 overflow (>= 65520) is rejected at ingress");
            check(!pk::all_finite_f16(reinterpret_cast<const float16_t *>(dst.data()), len),
                  "all_finite_f16 detects overflowed Inf");
        }
    }
}

// A backend whose encoder hands out canned frames, so what ParakeetBackend adds to an encoder shows on its own.
class CannedBackend final : public pk::ParakeetBackend {
  public:
    std::vector<float> enc;
    std::vector<float> last_encoded_samples;
    size_t max_chunk = dictate::max_piece_samples;
    int valid_t = 0, encoded = 0;

    CannedBackend(pk::TdtDecoder decoder, std::vector<std::string> pieces)
        : ParakeetBackend(std::move(decoder), std::move(pieces)) {}
    const char *encoder_device() const override { return "test"; }

  protected:
    size_t max_chunk_samples() const override { return max_chunk; }

    int encode_piece(const float *samples, size_t n, const float *&enc_out) override {
        ++encoded;
        last_encoded_samples.assign(samples, samples + n);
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
    std::vector<float> clip(dictate::sample_rate, 0.25f);

    // A piece the encoder finds too short yields nothing from any entry point and never reaches the decoder.
    check(backend.words(clip, dictate::Language::en).empty() && backend(clip, dictate::Language::en).empty(),
          "no frames, no words");
    check(backend.encoded == 2 && backend.timing().decoder_ms == 0.0 && backend.timing().chunks == 1,
          "an empty piece costs no decoder time");
    check(backend.last_encoded_samples.size() == clip.size() + pk::lead_in_samples + pk::tail_out_samples &&
              std::all_of(backend.last_encoded_samples.begin(),
                          backend.last_encoded_samples.begin() + std::ptrdiff_t(pk::lead_in_samples),
                          [](float v) { return v == 0.f; }) &&
              std::all_of(backend.last_encoded_samples.end() - std::ptrdiff_t(pk::tail_out_samples),
                          backend.last_encoded_samples.end(),
                          [](float v) { return v == 0.f; }),
          "backend frames non-zero piece with 80 ms lead-in and 240 ms tail-out digital silence");

    // Pre-padded input (like LiveStream::conditioned_window ending in 240 ms zeros) is not double-padded at the tail.
    std::vector<float> pre_padded(dictate::sample_rate, 0.25f);
    pre_padded.resize(dictate::sample_rate + pk::tail_out_samples, 0.f);
    (void)backend.words(pre_padded, dictate::Language::en);
    check(backend.last_encoded_samples.size() == pre_padded.size() + pk::lead_in_samples,
          "pre-padded tail zeros are not duplicated");

    // A full 8.80 s ANE chunk caps its padded length at ane_padded_max_samples (8.95 s -> 112 subsampled frames).
    backend.max_chunk = pk::ane_max_chunk_samples;
    std::vector<float> full_chunk(pk::ane_max_chunk_samples, 0.25f);
    (void)backend.words(full_chunk, dictate::Language::en);
    check(backend.last_encoded_samples.size() == pk::ane_padded_max_samples,
          "full 8.80 s ANE chunk caps padded piece at bucket_large capacity");
    backend.max_chunk = dictate::max_piece_samples;

    // Encode t + 1 frames (1 lead-in frame + t body frames) and verify timestamps shift back by 1 frame and clamp <= n.
    backend.enc.assign(size_t(t + 1) * pk::joint_dim, 0.f);
    backend.valid_t = t + 1;
    auto raw_tokens = pk::decode_greedy(decoder, backend.enc.data(), t + 1, 1);
    for (auto &tok : raw_tokens) {
        tok.start_frame = std::max(tok.start_frame - 1, 0);
        tok.end_frame = std::max(tok.end_frame - 1, tok.start_frame + 1);
    }
    auto want = pk::detokenize_words(pieces, raw_tokens, dictate::Language::en);
    for (auto &w : want) {
        w.end_sample = std::min(w.end_sample, clip.size());
        w.start_sample = std::min(w.start_sample, w.end_sample);
    }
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

    // The backend hands the session's language to the detokenizer: "um" is a hesitation in English, a word in German.
    auto um_pieces = pieces;
    um_pieces[7] = "\xE2\x96\x81um";
    CannedBackend um_backend(decoder, um_pieces);
    um_backend.enc = backend.enc;
    um_backend.valid_t = t;
    check(um_backend.words(clip, dictate::Language::en).empty() && um_backend(clip, dictate::Language::en).empty() &&
              um_backend(clip, dictate::Language::detect).empty(),
          "hesitations are left out of words and text");
    check(um_backend(clip, dictate::Language::de) == "um um", "the backend passes the language on");

    // Non-finite frames from an encoder that failed to check them stop at the decoder's ingress.
    backend.enc[5] = std::numeric_limits<float>::quiet_NaN();
    check(throws<std::invalid_argument>([&] { (void)backend.words(clip, dictate::Language::en); }),
          "non-finite frames are refused");
}

void test_vocab_config() {
    // 1. Plain-text parser: comments, blank lines, default/explicit boost, literal '+', replacements.
    {
        std::istringstream in(
            "# User custom vocabulary\n"
            "\n"
            "  Kubernetes  \n"
            "Anthropic +3.5\n"
            "C++\n"
            "kuber netes => Kubernetes\n"
            "see sharp => C# +4.25\n");
        const auto cfg = pk::parse_vocab_config(in, "vocab.txt");
        check(cfg.default_boost == 2.5f, "default boost is 2.5");
        check(cfg.hotwords.size() == 5, "5 hotwords including replacement targets");
        check(cfg.hotwords[0].phrase == "Kubernetes" && cfg.hotwords[0].boost == 2.5f, "default boost applied");
        check(cfg.hotwords[1].phrase == "Anthropic" && cfg.hotwords[1].boost == 3.5f, "explicit boost parsed");
        check(cfg.hotwords[2].phrase == "C++" && cfg.hotwords[2].boost == 2.5f, "C++ without space stays literal");
        check(cfg.hotwords[3].phrase == "Kubernetes" && cfg.hotwords[3].boost == 2.5f, "replacement auto-registers");
        check(cfg.hotwords[4].phrase == "C#" && cfg.hotwords[4].boost == 4.25f, "replacement with boost");
        check(cfg.replacements.size() == 2 && cfg.replacements[0].first == "kuber netes" &&
                  cfg.replacements[0].second == "Kubernetes",
              "replacement pair stored");
    }
    for (const char *bad : {"=> Right\n", "wrong =>\n", "foo +\n", "foo +abc\n", "foo +-1\n", "foo +nan\n",
                            "a => b => c\n"}) {
        std::istringstream in(bad);
        check(throws<std::runtime_error>([&] { (void)pk::parse_vocab_config(in, "bad.txt"); }),
              "malformed plain-text vocab throws");
    }

    // 2. JSON parser: unordered keys, string/object hotwords, escapes, replacements, strict errors.
    {
        std::istringstream in(R"({
            "hotwords": [
                "macOS",
                {"phrase": "Kubernetes", "boost": 5.0},
                {"phrase": "caf\u00e9"}
            ],
            "replacements": {
                "kube ctl": "kubectl",
                "an thropic": "Anthropic"
            },
            "boost": 3.25
        })");
        const auto cfg = pk::parse_vocab_config(in, "vocab.json");
        check(cfg.default_boost == 3.25f, "JSON boost applied regardless of key order");
        check(cfg.hotwords.size() == 5, "3 hotwords + 2 replacement targets");
        check(cfg.hotwords[0].phrase == "macOS" && cfg.hotwords[0].boost == 3.25f, "string hotword uses root boost");
        check(cfg.hotwords[1].phrase == "Kubernetes" && cfg.hotwords[1].boost == 5.0f, "object hotword boost");
        check(cfg.hotwords[2].phrase == "caf\xC3\xA9" && cfg.hotwords[2].boost == 3.25f, "JSON \\uXXXX escape");
        check(cfg.replacements.size() == 2 && cfg.replacements[0].first == "kube ctl" &&
                  cfg.replacements[0].second == "kubectl",
              "JSON replacement");
    }
    for (const char *bad_json : {
             R"([1, 2])",
             R"({"boost": -1})",
             R"({"boost": "2.5"})",
             R"({"boost": 2.5, "boost": 3.0})",
             R"({"unknown": 1})",
             R"({"hotwords": [123]})",
             R"({"hotwords": [""]})",
             R"({"hotwords": [{"boost": 2.0}]})",
             R"({"hotwords": ["ok",]})",
             R"({"replacements": {"a": ""}})",
             R"({"hotwords": ["\uD800"]})",
             R"({"boost": 1.0} trailing)",
         }) {
        std::istringstream in(bad_json);
        check(throws<std::runtime_error>([&] { (void)pk::parse_vocab_config(in, "bad.json", true); }),
              "malformed JSON vocab throws");
    }

    // 3. load_vocab_config file I/O.
    const auto tmp_json = std::filesystem::temp_directory_path() / "ane-dictate-vocab-cfg-test.json";
    {
        std::ofstream out(tmp_json);
        out << R"({"boost": 2.0, "hotwords": ["FastConformer"]})";
    }
    const auto loaded = pk::load_vocab_config(tmp_json.string());
    check(loaded.default_boost == 2.0f && loaded.hotwords.size() == 1 && loaded.hotwords[0].phrase == "FastConformer",
          "load_vocab_config reads JSON file");
    std::filesystem::remove(tmp_json);
    check(throws<std::runtime_error>([&] { (void)pk::load_vocab_config(tmp_json.string()); }),
          "missing vocab file throws");
}

void test_bpe_and_hotword_trie() {
    // 1. BPE merge order: piece index determines merge priority.
    {
        // Pieces: 0..2 control, 3..4 merges (lower index = higher priority), 5..8 single chars + ▁.
        const std::vector<std::string> pieces = {
            "<unk>", "<pad>", "<|nospeech|>",
            "ab",               // 3 (merged first!)
            "\xE2\x96\x81" "a", // 4
            "\xE2\x96\x81",     // 5
            "a",                // 6
            "b",                // 7
            "c",                // 8
        };
        // For "abc": initial [▁, a, b, c]. Pair ("a","b") -> 3 beats ("▁","a") -> 4! Result: [▁, ab, c] = [5, 3, 8].
        const auto ids = pk::encode_bpe_phrase(pieces, "abc");
        check((ids == std::vector<int>{5, 3, 8}), "BPE merge uses lowest piece index priority");
        check(pk::encode_bpe_phrase(pieces, "a+b").empty(), "unencodable character returns empty");
        check(pk::encode_bpe_phrase(pieces, "   ").empty(), "whitespace-only returns empty");
    }

    // 2. Synthetic multi-char vocab fallback (when single characters are absent).
    {
        const std::vector<std::string> pieces = {"\xE2\x96\x81Kube", "rnetes", "\xE2\x96\x81Ist", "io"};
        const auto ids = pk::encode_bpe_phrase(pieces, "Kubernetes Istio");
        check((ids == std::vector<int>{0, 1, 2, 3}), "longest-match fallback encodes multi-word phrase");
    }

    // 3. If the real Parakeet tokenizer.vocab is installed on this host, verify exact SentencePiece BPE parity.
    if (const char *home = std::getenv("HOME")) {
        const auto real_vocab =
            std::filesystem::path(home) / "Library/Application Support/ane-dictate/parakeet/tokenizer.vocab";
        if (std::filesystem::is_regular_file(real_vocab)) {
            const auto real_pieces = pk::read_pieces(real_vocab.string());
            check((pk::encode_bpe_phrase(real_pieces, "Kubernetes") == std::vector<int>{3363, 748, 1999, 283}),
                  "real tokenizer.vocab Kubernetes BPE");
            check((pk::encode_bpe_phrase(real_pieces, "San Francisco") == std::vector<int>{5767, 2914, 2018, 923}),
                  "real tokenizer.vocab San Francisco BPE");
            check(pk::encode_bpe_phrase(real_pieces, "C++").empty(), "real tokenizer.vocab C++ unencodable");
        }
    }

    // 4. Aho-Corasick failure links, evidence-scaled boosts, and acoustic plausibility gate.
    {
        const std::vector<std::string> phrase_pieces = {
            "\xE2\x96\x81" "alpha", // 0
            "\xE2\x96\x81" "beta",  // 1
            "\xE2\x96\x81" "gamma", // 2
            "\xE2\x96\x81" "delta", // 3
        };
        pk::VocabConfig cfg;
        cfg.hotwords = {{"alpha beta delta", 10.0f}, {"beta gamma", 3.0f}};
        pk::HotwordTrie trie(phrase_pieces, cfg);
        check(!trie.empty(), "trie compiled");

        std::array<float, 16> logits{};
        logits.fill(-20.f);
        const int blank_idx = 15;
        logits[blank_idx] = 0.f;

        // At state 0: outgoing edges are 0 ("▁alpha") and 1 ("▁beta").
        // Token 0 is at -6.0 (just plausible at root), token 1 is at -6.1 (just implausible at root).
        logits[0] = -6.0f;
        logits[1] = -6.1f;
        check(trie.apply_logits(0, logits.data(), 16), "plausible root edge boosted");
        check(near(logits[0], -4.5f, 1e-5), "first token of a longer hotword gets 0.25 * min(10, 6) = 1.5");
        check(near(logits[1], -6.1f, 1e-5), "implausible root edge (< blank - 6) untouched");

        // Step 0 -> "▁alpha" -> "▁beta": now at node("▁alpha ▁beta") whose outgoing edge is 3 ("▁delta"), fail is node("▁beta").
        int s = trie.advance(0, 0);
        check(s > 0, "entered alpha prefix");
        s = trie.advance(s, 1);
        check(s > 0, "entered alpha beta prefix");

        // At state > 0: acoustic plausibility gate is blank - 8.0.
        logits.fill(-20.f);
        logits[blank_idx] = 0.f;
        logits[3] = -7.5f;
        check(trie.apply_logits(s, logits.data(), 16), "mid-phrase edge >= blank - 8.0 is boosted");
        check(near(logits[3], -1.5f, 1e-5), "boost after two matched tokens is clamped to 6.0");

        logits[3] = -8.5f;
        check(!trie.apply_logits(s, logits.data(), 16), "edge < blank - 8.0 is NOT boosted");
        check(near(logits[3], -8.5f, 1e-5), "implausible mid-phrase logit untouched");

        // The failure chain of node("▁alpha ▁beta") is node("▁beta") and the root: "▁gamma" continues the suffix
        // "▁beta" (3.0 * (1 + 0.75) = 5.25, gate blank - 8), and "▁alpha" may start a new hotword (gate blank - 6).
        logits.fill(-20.f);
        logits[blank_idx] = 0.f;
        logits[2] = -7.0f;
        logits[0] = -5.0f;
        logits[1] = -6.5f;
        check(trie.apply_logits(s, logits.data(), 16), "suffix and root edges are boosted from inside a hotword");
        check(near(logits[2], -1.75f, 1e-5), "the suffix match continues with its own depth-1 boost");
        check(near(logits[0], -3.5f, 1e-5), "a new hotword can start while another one is open");
        check(near(logits[1], -6.5f, 1e-5), "root edges keep the root gate on the failure chain");

        // Failure link transition: from node("▁alpha ▁beta"), emitting "▁gamma" (2) follows fail->node("▁beta")->edge 2!
        // Since "▁beta ▁gamma" is a leaf, it collapses back to root 0.
        check(trie.advance(s, 2) == 0, "failure link transitions through beta->gamma and resets at leaf");
    }

    // 4b. A token on several nodes of the failure chain is boosted once, by the longest match; a token that is a
    // whole hotword gets its full boost at the root.
    {
        const std::vector<std::string> phrase_pieces = {
            "\xE2\x96\x81" "alpha", // 0
            "\xE2\x96\x81" "beta",  // 1
            "\xE2\x96\x81" "gamma", // 2
            "\xE2\x96\x81" "delta", // 3
        };
        pk::VocabConfig cfg;
        cfg.hotwords = {{"alpha beta gamma", 2.0f}, {"beta gamma", 4.0f}, {"delta", 3.0f}};
        const pk::HotwordTrie trie(phrase_pieces, cfg);
        const int blank_idx = 15;
        const auto fresh = [&] {
            std::array<float, 16> logits{};
            logits.fill(-1.f);
            logits[blank_idx] = 0.f;
            return logits;
        };

        auto logits = fresh();
        check(trie.apply_logits(0, logits.data(), 16), "root edges boosted");
        check(near(logits[0], -0.5f, 1e-5) && near(logits[1], 0.0f, 1e-5), "entry boosts are 0.25 * 2.0 and 0.25 * 4.0");
        check(near(logits[3], 2.0f, 1e-5), "a single-token hotword gets its full boost");
        check(near(logits[2], -1.0f, 1e-5), "a token that starts no hotword is untouched");

        const int alpha = trie.advance(0, 0);
        logits = fresh();
        check(trie.apply_logits(alpha, logits.data(), 16), "edges after alpha boosted");
        check(near(logits[1], 2.5f, 1e-5), "beta continues alpha (2.0 * 1.75), not also the root's beta edge");
        check(near(logits[0], -0.5f, 1e-5) && near(logits[3], 2.0f, 1e-5), "other root edges still apply");

        const int alpha_beta = trie.advance(alpha, 1);
        logits = fresh();
        check(trie.apply_logits(alpha_beta, logits.data(), 16), "edges after alpha beta boosted");
        check(near(logits[2], 4.0f, 1e-5), "gamma gets the longest match's 2.0 * 2.5, not the suffix's 6.0 on top");
        check(near(logits[1], 0.0f, 1e-5), "beta restarts from the root with its entry boost");
    }

    // 4c. Only the spelling the user wrote may start a hotword with a boost; a derived case variant has to be
    // heard first and is boosted from its second token on.
    {
        const std::vector<std::string> phrase_pieces = {
            "\xE2\x96\x81" "kube", // 0
            "\xE2\x96\x81" "Kube", // 1
            "ctl",                 // 2
        };
        pk::VocabConfig cfg;
        cfg.hotwords = {{"kubectl", 4.0f}};
        const pk::HotwordTrie trie(phrase_pieces, cfg);
        check(trie.node_count() == 5 && trie.edge_count() == 4, "kubectl and Kubectl are both in the trie");
        const int blank_idx = 15;
        std::array<float, 16> logits{};
        logits.fill(-1.f);
        logits[blank_idx] = 0.f;
        check(trie.apply_logits(0, logits.data(), 16), "the written spelling's first piece is boosted");
        check(near(logits[0], 0.0f, 1e-5), "written 'kube' gets the entry boost 0.25 * 4.0");
        check(near(logits[1], -1.0f, 1e-5), "derived 'Kube' gets no entry boost");

        const int capitalized = trie.advance(0, 1);
        check(capitalized > 0, "a heard 'Kube' still enters the trie");
        logits.fill(-1.f);
        logits[blank_idx] = 0.f;
        check(trie.apply_logits(capitalized, logits.data(), 16), "the variant's continuation is boosted");
        check(near(logits[2], 5.0f, 1e-5), "'ctl' after 'Kube' gets min(4.0 * 1.75, 6.0)");
        check(near(logits[1], -1.0f, 1e-5), "and 'Kube' itself stays unboosted on the failure chain");
    }

    // 5. Decoder integration: hotword promotion vs zero hallucination under blank dominance.
    {
        const auto d = feature_decoder();
        std::vector<std::string> pieces(size_t(pk::vocab), "x");
        pieces[7] = "\xE2\x96\x81" "ku";
        pieces[9] = "be";
        pieces[11] = "\xE2\x96\x81" "other";

        pk::VocabConfig cfg;
        cfg.hotwords = {{"kube", 4.0f}};
        const pk::HotwordTrie trie(pieces, cfg);
        check(!trie.empty(), "kube trie compiled");

        // Without hotwords: frame 0 has blank winning by 0.5 over token 7; frame 1 has blank winning by 2.0 over token 9.
        std::vector<float> enc(2 * pk::joint_dim, 0.f);
        set_frame(enc, 0, pk::blank, {{7, 0.5f}});
        set_frame(enc, 1, pk::blank, {{9, 2.0f}});
        check(pk::decode_greedy(d, enc.data(), 2, 1).empty(), "without hotword, blank wins both frames");

        // With hotwords: the entry boost 0.25 * 4.0 turns the -0.5 gap into a +0.5 lead, and once "▁ku" is matched
        // the boost min(4.0 * 1.75, 6.0) turns the -2.0 gap into a +4.0 lead -> emits [7, 9] -> "kube".
        const auto promoted = pk::decode_greedy(d, enc.data(), 2, 1, &trie);
        check(promoted.size() == 2 && promoted[0].id == 7 && promoted[1].id == 9,
              "hotword trie promotes plausible subword sequence [7, 9]");

        // The first piece alone is weak evidence: its entry boost does not overturn a 2.0 blank lead.
        std::vector<float> weak_enc(2 * pk::joint_dim, 0.f);
        set_frame(weak_enc, 0, pk::blank, {{7, 2.0f}});
        set_frame(weak_enc, 1, pk::blank, {{9, 2.0f}});
        check(pk::decode_greedy(d, weak_enc.data(), 2, 1, &trie).empty(),
              "an unmatched hotword's first piece is not forced over a 2.0 blank lead");

        // When blank dominates by > 8 logits (gap = 9.0), ZERO hallucination even with boost 4.0 (or max 6.0).
        std::vector<float> silent_enc(2 * pk::joint_dim, 0.f);
        set_frame(silent_enc, 0, pk::blank, {{7, 9.0f}});
        set_frame(silent_enc, 1, pk::blank, {{9, 9.0f}});
        check(pk::decode_greedy(d, silent_enc.data(), 2, 1, &trie).empty(),
              "zero hallucination when blank dominates by > 8 logits");
    }

    // 6. Post-detokenization replacements and CannedBackend::set_vocab integration.
    {
        pk::VocabConfig cfg;
        cfg.replacements = {
            {"kube", "Kube"},
            {"kube ctl", "kubectl"},
            {"kuber netes", "Kubernetes"},
            {"see plus plus", "C++"},
        };
        const pk::HotwordTrie trie({}, cfg); // empty BPE trie, non-empty replacements

        std::vector<dictate::Word> words = {
            {"Kube", 100, 200, 0.9f, 0.5f},
            {"ctl,", 200, 350, 0.8f, 0.2f},
            {"kuber", 400, 500, 0.7f, 0.4f},
            {"netes!?", 500, 650, 0.6f, 0.3f},
            {"kuber,", 700, 800, 0.9f, 0.8f},
            {"netes", 800, 900, 0.9f, 0.8f},
            {"SEE", 1000, 1100, 0.9f, 0.7f},
            {"Plus", 1100, 1200, 0.9f, 0.6f},
            {"plus.", 1200, 1300, 0.9f, 0.5f},
        };
        trie.apply_replacements(words);
        check(words.size() == 5, "multi-word replacements collapsed");
        check(words[0].text == "kubectl," && words[0].start_sample == 100 && words[0].end_sample == 350 &&
                  words[0].margin == 0.2f && near(words[0].confidence, std::sqrt(0.9 * 0.8), 1e-5),
              "longest match 'kube ctl' preserves comma, span, confidence, margin");
        check(words[1].text == "Kubernetes!?" && words[1].start_sample == 400 && words[1].end_sample == 650,
              "multi-word replacement preserves trailing !?");
        check(words[2].text == "kuber," && words[3].text == "netes",
              "comma between words blocks multi-word replacement");
        check(words[4].text == "C++." && words[4].start_sample == 1000 && words[4].end_sample == 1300,
              "case-insensitive 3-word replacement works even for unencodable C++");

        // End-to-end through ParakeetBackend::set_vocab.
        std::vector<std::string> pieces(size_t(pk::vocab), "\xE2\x96\x81x");
        pieces[7] = "\xE2\x96\x81" "ku";
        pieces[9] = "be";
        CannedBackend backend(feature_decoder(), pieces);
        backend.enc.assign(2 * pk::joint_dim, 0.f);
        set_frame(backend.enc, 0, pk::blank, {{7, 0.5f}});
        set_frame(backend.enc, 1, pk::blank, {{9, 2.0f}});
        backend.valid_t = 2;
        const std::vector<float> clip(dictate::sample_rate, 0.f);
        check(backend(clip, dictate::Language::en).empty(), "without vocab, blank wins");

        const auto tmp_vocab = std::filesystem::temp_directory_path() / "ane-dictate-backend-vocab.txt";
        {
            std::ofstream out(tmp_vocab);
            out << "kube +4.0\nkube => KubeEngine\n";
        }
        backend.set_vocab(tmp_vocab.string());
        check(backend(clip, dictate::Language::en) == "KubeEngine", "set_vocab applies trie boost and replacement");
        backend.set_vocab("");
        check(backend(clip, dictate::Language::en).empty(), "empty set_vocab clears hotwords");
        std::filesystem::remove(tmp_vocab);
    }
}

// Which encoder models a CoreML bundle needs depends on the buckets asked for. The models here are empty directories:
// Core ML refuses them, and the error names the one the backend chose to load.
void test_coreml_bundle_resolution() {
    namespace fs = std::filesystem;
    const fs::path root = fs::temp_directory_path() / "ane-dictate-coreml-bundle-test";
    const fs::path bundle = root / "coreml_q8";
    fs::remove_all(root);
    fs::create_directories(bundle);
    std::ofstream(bundle / "cpu_head.safetensors") << "not a safetensors file";
    const auto load_error = [&](dictate::CoreMLBuckets buckets) -> std::string {
        try {
            (void)dictate::make_parakeet_coreml_transcriber(root.string(), dictate::Precision::q8, buckets);
        } catch (const std::runtime_error &e) {
            return e.what();
        }
        return "loaded";
    };
    const auto has = [](const std::string &text, const std::string &part) {
        return text.find(part) != std::string::npos;
    };
    using dictate::CoreMLBuckets;

    // The small bucket's model alone serves neither set.
    fs::create_directories(bundle / "encoder_t32.mlmodelc");
    check(has(load_error(CoreMLBuckets::both), "missing " + (bundle / "encoder_t112.mlmodelc").string()),
          "both buckets: encoder_t112 reported missing");
    check(has(load_error(CoreMLBuckets::large_only), "missing " + (bundle / "encoder_t112.mlmodelc").string()),
          "large bucket: encoder_t112 reported missing");
    fs::remove_all(bundle / "encoder_t32.mlmodelc");

    // The large bucket's model alone is a whole bundle for the large bucket only.
    fs::create_directories(bundle / "encoder_t112.mlmodelc");
    check(has(load_error(CoreMLBuckets::both), "missing " + (bundle / "encoder_t32.mlmodelc").string()),
          "both buckets: encoder_t32 reported missing");
    check(has(load_error(CoreMLBuckets::large_only), "failed to load " + (bundle / "encoder_t112.mlmodelc").string()),
          "large bucket: encoder_t112 loads without encoder_t32");

    // Beside a shared model, both buckets take the shared one and the large bucket alone its fixed-shape model.
    fs::create_directories(bundle / "encoder.mlmodelc");
    check(has(load_error(CoreMLBuckets::both), "failed to load " + (bundle / "encoder.mlmodelc").string()),
          "both buckets: the shared model before the pair");
    check(has(load_error(CoreMLBuckets::large_only), "failed to load " + (bundle / "encoder_t112.mlmodelc").string()),
          "large bucket: the fixed-shape model before the shared one");
    fs::remove_all(bundle / "encoder_t112.mlmodelc");
    check(has(load_error(CoreMLBuckets::large_only), "failed to load " + (bundle / "encoder.mlmodelc").string()),
          "large bucket: the shared model without a fixed-shape one");

    const auto plan_error = [&](const std::string &bucket) -> std::string {
        try {
            (void)dictate::inspect_parakeet_coreml_plan(root.string(), dictate::Precision::q8, bucket);
        } catch (const std::invalid_argument &e) {
            return std::string("invalid_argument: ") + e.what();
        } catch (const std::runtime_error &e) {
            return e.what();
        }
        return "inspected";
    };
    check(has(plan_error("bogus"), "invalid_argument: parakeet-coreml: unknown bucket 'bogus'"),
          "inspect_parakeet_coreml_plan rejects unknown bucket");
    check(has(plan_error("encoder"), (bundle / "encoder.mlmodelc").string()),
          "inspect_parakeet_coreml_plan accepts shared 'encoder' bucket");

    fs::remove_all(bundle / "encoder.mlmodelc");
    fs::create_directories(bundle / "encoder_t32.mlmodelc");
    fs::create_directories(bundle / "encoder_t112.mlmodelc");
    check(has(plan_error("encoder"), "no encoder.mlmodelc"),
          "inspect_parakeet_coreml_plan reports missing encoder.mlmodelc on separate bundle");
    fs::remove_all(bundle / "encoder_t32.mlmodelc");
    check(has(plan_error("encoder_t112"), "failed to load " + (bundle / "encoder_t112.mlmodelc").string()),
          "inspect_parakeet_coreml_plan accepts encoder_t112 on large_only bundle without encoder_t32");
    check(has(plan_error("encoder_t32"), "missing " + (bundle / "encoder_t32.mlmodelc").string()),
          "inspect_parakeet_coreml_plan rejects encoder_t32 on large_only bundle without encoder_t32");
    fs::remove_all(root);
}

void test_warm_seam_resume() {
    const auto d = feature_decoder();
    constexpr int t = 48;
    std::vector<float> enc(size_t(t) * pk::joint_dim, 0.f);
    for (int f = 0; f < t; ++f) {
        if (f % 3 == 2)
            set_frame(enc, f, pk::blank);
        else
            set_frame(enc, f, 7, {{9, 0.25f}, {11, 0.5f}});
    }
    const auto full = pk::decode_greedy(d, enc.data(), t, 1);
    check(full.size() >= 20, "warm_seam: full clip has >= 20 tokens");

    // 1. Markovian predictor_state composition: two-hop state equals single-pass state bit-for-bit.
    std::vector<int> ids;
    ids.reserve(full.size());
    for (const auto &tk : full)
        ids.push_back(tk.id);
    const size_t split_a = 5, split_b = 12;
    const auto s_direct = pk::predictor_state(d, nullptr, ids.data(), split_b, 1);
    const auto s_first = pk::predictor_state(d, nullptr, ids.data(), split_a, 1);
    const auto s_chained = pk::predictor_state(d, &s_first, ids.data() + split_a, split_b - split_a, 1);
    check(std::memcmp(s_direct.h.data(), s_chained.h.data(), sizeof(float) * s_direct.h.size()) == 0 &&
              std::memcmp(s_direct.c.data(), s_chained.c.data(), sizeof(float) * s_direct.c.size()) == 0 &&
              std::memcmp(s_direct.pred.data(), s_chained.pred.data(), sizeof(float) * s_direct.pred.size()) == 0,
          "warm_seam: predictor_state composes Markovianly bit-for-bit");

    // 2. Resuming decode_greedy from token split_b's start_frame with s_direct matches the exact suffix of full.
    const pk::DecodeStart start{s_direct, full[split_b].start_frame};
    pk::PredictorCache cache;
    (void)pk::decode_greedy(d, enc.data(), t, 1, nullptr, &cache);
    check(!cache.continued, "warm_seam: cold decode marks cache !continued");
    const auto suffix = pk::decode_greedy(d, enc.data(), t, 1, nullptr, &cache, &start);
    check(cache.continued, "warm_seam: resumed decode marks cache continued");
    const std::vector<pk::Token> want_suffix(full.begin() + std::ptrdiff_t(split_b), full.end());
    check(same_tokens(suffix, want_suffix), "warm_seam: resumed decode matches exact uninterrupted suffix");
    check(same_tokens(pk::decode_greedy(d, enc.data(), t, 1, nullptr, &cache), full),
          "warm_seam: switching cache back to cold start resets cleanly");

    // 3. Delayed trailing period & CPU blank-lockout fallback in ParakeetBackend::piece_words.
    constexpr size_t frame_samples = 1280; // 80 ms
    std::vector<std::string> pieces(size_t(pk::vocab), "x");
    pieces[7] = "\xE2\x96\x81word";
    pieces[9] = "\xE2\x96\x81next";
    pieces[11] = ".";
    CannedBackend backend(span_decoder(), pieces);
    const size_t piece_samples = 30 * frame_samples; // 2.40 s, overlap = 1.0 s -> resume_at = 17.5 frames (22400)
    const std::vector<float> audio(piece_samples, 0.25f);
    const size_t resume_at = piece_samples - dictate::Transcriber::piece_overlap; // 22400 (frame 17.5)

    // Piece 1 (valid_t = 31 incl. 1 lead-in frame): spoken word at body frame 18 (padded frame 19, skip 1),
    // followed by a delayed '.' emitted late at body frame 28 (padded frame 29).
    const auto set_span = [&](std::vector<float> &buf, int f, int output, int skip) {
        for (size_t k = 0; k < span_outputs.size(); ++k) {
            if (span_outputs[k] == output)
                buf[size_t(f) * pk::joint_dim + k] = feature_peak;
            else if (span_outputs[k] == pk::blank)
                buf[size_t(f) * pk::joint_dim + k] = feature_peak - 2.f;
        }
        buf[size_t(f) * pk::joint_dim + span_outputs.size() + size_t(skip)] = 8.f;
    };
    backend.valid_t = 31;
    backend.enc.assign(size_t(backend.valid_t) * pk::joint_dim, 0.f);
    for (int f = 0; f < backend.valid_t; ++f)
        set_span(backend.enc, f, pk::blank, 1);
    set_span(backend.enc, 19, 7, 1);  // body frame [18, 19) = 23040..24320
    set_span(backend.enc, 29, 11, 1); // delayed '.' at body frame [28, 29)
    const auto p1 = backend.piece_words(audio.data(), audio.size(), dictate::Language::en, std::nullopt);
    check(p1.words.size() == 1 && p1.words[0].text == "word." && !p1.from.has_value(), "warm_seam: piece 1 word.");

    // Piece 2: speech resumes right after spoken_end (body frame 19 of piece 1 -> offset 24320 - 22400 = 1920,
    // piece 2 body frame 1 -> padded frame 2), well BEFORE piece 1's delayed period (frame 28 -> piece 2 frame 10)!
    backend.enc.assign(size_t(backend.valid_t) * pk::joint_dim, 0.f);
    for (int f = 0; f < backend.valid_t; ++f)
        set_span(backend.enc, f, pk::blank, 1);
    set_span(backend.enc, 3, 9, 2); // piece 2 body frame 2 (well before frame 10!)
    const auto p2 = backend.piece_words(audio.data(), audio.size(), dictate::Language::en, resume_at);
    check(p2.from.has_value() && *p2.from <= 2 * frame_samples && p2.words.size() == 1 && p2.words[0].text == "next",
          "warm_seam: delayed period never skips opening words of piece 2");

    // CPU lockout fallback: if warm state (after '.' = token 11, which penalizes token 11 by -100 in span_decoder)
    // blanks out > 12 frames while cold-BOS recovers > 3 tokens on the same enc, piece_words falls back to cold-BOS.
    backend.enc.assign(size_t(backend.valid_t) * pk::joint_dim, 0.f);
    for (int f = 0; f < backend.valid_t; ++f)
        set_span(backend.enc, f, pk::blank, 1);
    set_span(backend.enc, 19, 7, 1);
    set_span(backend.enc, 20, 11, 1); // piece 1 ends in state 'just emitted token 11'
    (void)backend.piece_words(audio.data(), audio.size(), dictate::Language::en, std::nullopt);

    // Now in piece 2, frames 4, 7, 10, 13, 16 carry token 11 with a +5 margin over blank: under warm state (which
    // adds -100 to token 11 until another token emits), warm decode emits 0 tokens (blank lockout across 31 frames),
    // while cold-BOS emits token 11 at frame 4 (and frames 7..16 stay blank, or let's alternate 11 and 13!).
    backend.enc.assign(size_t(backend.valid_t) * pk::joint_dim, 0.f);
    for (int f = 0; f < backend.valid_t; ++f)
        set_span(backend.enc, f, pk::blank, 1);
    // If frame 4 requires token 11 first before frames 6, 8, 10, 12 emit 13, 11, 13, 11:
    // Instead, make warm resume start at frame 20 while frames 2..14 carry 5 cold tokens > start_frame:
    // Wait: count_after counts tokens with end_frame > start_frame! With token 11 at frames 3, 6, 9, 12, 15 and
    // token 13 only winning by +1 if NOT penalized, under warm state after 11, frame 3 (token 11) loses to blank;
    // if frames 3..15 are ALL token 11? No, in cold-BOS after frame 3 emits 11, frame 6 also has -100 on 11!
    // Unless we alternate 11, 13, 11, 13, 11 AND piece 1 ended with BOTH 11 and 13? No, span_decoder forgets previous
    // tokens (`forget gate closed`). So if piece 1 ended with 11, warm state blocks 11 at frame 3; if frames 4..15
    // are blank and only frames 3, 16, 17, 18... wait: let's build a 2-line lockout decoder where token 7 inhibits
    // ALL tokens 9, 15, 17!
    pk::TdtDecoder lock_dec = span_decoder();
    const size_t n = size_t(pk::pred_dim);
    lock_dec.embed[7 * n + 5] = float16_t(8.f);
    for (auto &wx : lock_dec.wx) {
        wx.w[(2 * n + 5) * n + 5] = 127;
        wx.scale[2 * n + 5] = 10.f / 127.f;
    }
    for (size_t feat = 0; feat < span_outputs.size(); ++feat)
        if (span_outputs[feat] != pk::blank)
            lock_dec.pred_w[feat * n + 5] = -100.f; // after token 7, every non-blank token is locked out!
    CannedBackend lock_backend(std::move(lock_dec), pieces);
    lock_backend.valid_t = 31;
    lock_backend.enc.assign(size_t(lock_backend.valid_t) * pk::joint_dim, 0.f);
    for (int f = 0; f < lock_backend.valid_t; ++f)
        set_span(lock_backend.enc, f, pk::blank, 1);
    set_span(lock_backend.enc, 19, 7, 1); // piece 1 emits token 7 at body frame 18 -> warm state is locked!
    (void)lock_backend.piece_words(audio.data(), audio.size(), dictate::Language::en, std::nullopt);

    lock_backend.enc.assign(size_t(lock_backend.valid_t) * pk::joint_dim, 0.f);
    for (int f = 0; f < lock_backend.valid_t; ++f)
        set_span(lock_backend.enc, f, pk::blank, 1);
    for (const int f : {4, 7, 10, 13, 16})
        set_span(lock_backend.enc, f, 9, 1); // 5 tokens of 'next' after start_frame; warm emits 0, cold emits 5!
    const int enc_calls_before = lock_backend.encoded;
    const auto recovered = lock_backend.piece_words(audio.data(), audio.size(), dictate::Language::en, resume_at);
    check(lock_backend.encoded == enc_calls_before + 1, "warm_seam: lockout fallback runs zero extra encoder passes");
    check(!recovered.from.has_value() && recovered.words.size() == 5,
          "warm_seam: blank-lockout guard falls back to cold-BOS and recovers all 5 words");

    // 4. P0 unsigned underflow regression: when resume_at is mid-frame (e.g. 22400 = 17.5 frames -> min_frame = 17)
    //    and all spoken tokens in Piece 1 ended at or before min_frame, size_t(frame) * frame_samples < resume_at
    //    must saturate resumed.from to 0 instead of underflowing to SIZE_MAX and dropping Piece 2.
    backend.enc.assign(size_t(backend.valid_t) * pk::joint_dim, 0.f);
    for (int f = 0; f < backend.valid_t; ++f)
        set_span(backend.enc, f, pk::blank, 1);
    set_span(backend.enc, 11, 7, 1); // body frame [10, 11) <= min_frame (17)
    const auto early_p1 = backend.piece_words(audio.data(), audio.size(), dictate::Language::en, std::nullopt);
    check(early_p1.words.size() == 1 && early_p1.words[0].text == "word", "warm_seam underflow: piece 1 early word");

    backend.enc.assign(size_t(backend.valid_t) * pk::joint_dim, 0.f);
    for (int f = 0; f < backend.valid_t; ++f)
        set_span(backend.enc, f, pk::blank, 1);
    set_span(backend.enc, 3, 9, 1); // piece 2 body frame 2
    const auto underflow_p2 = backend.piece_words(audio.data(), audio.size(), dictate::Language::en, resume_at);
    check(underflow_p2.from.has_value() && *underflow_p2.from == 0 && underflow_p2.words.size() == 1 &&
              underflow_p2.words[0].text == "next",
          "warm_seam underflow: saturates from=0 and never drops piece 2");
}

// The medium bucket gets a model instance only where the loaded shared model enumerates T=64.
// Words the decoder was unsure of are spelled as the single-word hotword they almost are; sure ones never.
void test_hotword_snap() {
    pk::VocabConfig cfg;
    cfg.hotwords = {{"Parakeet", 3.f},  {"Walduk", 3.f},      {"CoreML", 3.f},    {"GPTQ", 3.f},
                    {"ane-dictate", 3.f}, {"Fast Conformer", 3.f}, {"Kubernetes", 3.f}, {"Kubernetic", 3.f},
                    {"Disabled", 0.f},  {"gr\xC3\xBC\xC3\x9F" "en", 3.f}, {"walduk", 3.f}, {"Marten", 3.f},
                    {"Marcen", 3.f}};
    const pk::HotwordTrie trie({}, cfg); // no BPE pieces: snapping needs the hotword texts alone
    const auto snap = [&](std::string text, float confidence, float margin) {
        std::vector<dictate::Word> words = {{std::move(text), 320, 6400, confidence, margin}};
        trie.snap_uncertain_words(words);
        check(words.size() == 1 && words[0].start_sample == 320 && words[0].end_sample == 6400 &&
                  (words[0].confidence == confidence || confidence != confidence) &&
                  (words[0].margin == margin || margin != margin),
              "snap keeps timestamps, confidence and margin");
        return words[0].text;
    };
    // Unsure by margin or by confidence: one edit for a stem of 5 to 7 letters, two from 8 on.
    check(snap("Paraket", 0.9f, 0.2f) == "Parakeet", "low margin: one deletion snaps");
    check(snap("Paraqueet", 0.5f, 0.9f) == "Parakeet", "low confidence: an 9-letter stem within two edits snaps");
    check(snap("parrakeat", 0.5f, 0.1f) == "Parakeet", "two edits, lower case");
    check(snap("Walduck", 0.6f, 0.5f) == "Walduk", "one insertion snaps");
    check(snap("Waldak", 0.6f, 0.5f) == "Walduk", "one substitution snaps");
    check(snap("Corml", 0.6f, 0.5f) == "CoreML", "a 5-letter stem within one edit snaps to the canonical case");
    check(snap("coreml", 0.6f, 0.5f) == "CoreML", "distance 0 takes the canonical spelling");
    check(snap("(\"Paraket!\")", 0.6f, 0.5f) == "(\"Parakeet!\")", "outer punctuation is kept");
    check(snap("Paraket's", 0.6f, 0.5f) == "Paraket's", "a stem with inner punctuation is not letters alone");
    check(snap("Paraket", std::numeric_limits<float>::quiet_NaN(), 0.9f) == "Parakeet", "NaN confidence is unsure");
    check(snap("Paraket", 0.9f, std::numeric_limits<float>::quiet_NaN()) == "Parakeet", "NaN margin is unsure");
    // Sure words are never touched, at the thresholds included.
    check(snap("Paraket", 0.72f, 0.35f) == "Paraket", "margin 0.35 and confidence 0.72 are sure");
    check(snap("Paraket", 0.99f, 0.9f) == "Paraket", "a confident word stays as decoded");
    check(snap("Paraket", 0.72f, 0.3499f) == "Parakeet" && snap("Paraket", 0.7199f, 0.35f) == "Parakeet",
          "just under either threshold is unsure");
    // Too far, too short, another first letter, or not a single word of ASCII letters.
    check(snap("Parrot", 0.5f, 0.1f) == "Parrot", "a 6-letter stem three edits away stays");
    check(snap("Waldaks", 0.5f, 0.1f) == "Waldaks", "a 7-letter stem two edits away stays");
    check(snap("Barakeet", 0.5f, 0.1f) == "Barakeet", "another first letter stays");
    check(snap("Core", 0.5f, 0.1f) == "Core" && snap("GPTO", 0.5f, 0.1f) == "GPTO",
          "stems and hotwords under 5 letters stay");
    check(snap("ane-dictat", 0.5f, 0.1f) == "ane-dictat" && snap("Conformr", 0.5f, 0.1f) == "Conformr",
          "hyphenated and multi-word hotwords do not snap");
    check(snap("Disable", 0.5f, 0.1f) == "Disable", "a hotword without a boost does not snap");
    check(snap("gr\xC3\xBC\xC3\x9F" "em", 0.5f, 0.1f) == "gr\xC3\xBC\xC3\x9F" "em", "non-ASCII words stay");
    check(snap("...", 0.5f, 0.1f) == "..." && snap("", 0.5f, 0.1f).empty(), "punctuation alone stays");
    // Two hotwords equally near: no snap. One strictly nearer: that one.
    check(snap("Kubernetis", 0.5f, 0.1f) == "Kubernetis", "a tie between two hotwords does not snap");
    check(snap("Kubernete", 0.5f, 0.1f) == "Kubernetes", "the strictly nearer hotword wins");
    check(snap("Marken", 0.5f, 0.1f) == "Marken", "a tie at distance 1 does not snap");
    check(snap("Martem", 0.5f, 0.1f) == "Marten", "one nearer than the other snaps");
    check(snap("WALDUK", 0.5f, 0.1f) == "Walduk", "hotwords equal up to case are one: the first spelling");

    // Without single-word hotwords nothing happens, and compile() starts over.
    pk::HotwordTrie other({}, cfg);
    other.compile({}, pk::VocabConfig{});
    std::vector<dictate::Word> words = {{"Paraket", 0, 100, 0.5f, 0.1f}};
    other.snap_uncertain_words(words);
    check(words[0].text == "Paraket", "an empty vocabulary snaps nothing");

    // Through ParakeetBackend::transcribe_words, after the replacements: "ku"+"be" decodes to an unsure "kube".
    std::vector<std::string> pieces(size_t(pk::vocab), "\xE2\x96\x81x");
    pieces[7] = "\xE2\x96\x81" "kuber";
    pieces[9] = "netis";
    CannedBackend backend(feature_decoder(), pieces);
    backend.enc.assign(2 * pk::joint_dim, 0.f);
    set_frame(backend.enc, 0, 7, {{11, 0.2f}});
    set_frame(backend.enc, 1, 9, {{11, 0.2f}});
    backend.valid_t = 2;
    const std::vector<float> clip(dictate::sample_rate, 0.f);
    const auto decoded = backend.words(clip, dictate::Language::en);
    check(decoded.size() == 1 && decoded[0].text == "kubernetis", "canned backend decodes the misspelled word");
    const auto tmp_vocab = std::filesystem::temp_directory_path() / "ane-dictate-snap-vocab.txt";
    {
        std::ofstream out(tmp_vocab);
        out << "Kubernetes +3.0\n";
    }
    backend.set_vocab(tmp_vocab.string());
    const auto snapped = backend.words(clip, dictate::Language::en);
    std::filesystem::remove(tmp_vocab);
    check(decoded.size() == 1 && !(decoded[0].margin >= 0.35f && decoded[0].confidence >= 0.72f),
          "the canned word is unsure");
    check(snapped.size() == 1 && snapped[0].text == "Kubernetes" && snapped[0].start_sample == decoded[0].start_sample &&
              snapped[0].end_sample == decoded[0].end_sample,
          "transcribe_words snaps an unsure near-hotword and keeps its timestamps");
}

void test_coreml_medium_bucket_plan() {
    using dictate::coreml_loads_medium_bucket;
    using dictate::CoreMLBuckets;
    check(coreml_loads_medium_bucket(CoreMLBuckets::both, {112, 64, 32}), "3-bucket shared bundle loads medium");
    check(!coreml_loads_medium_bucket(CoreMLBuckets::both, {112, 32}), "2-bucket shared bundle skips medium");
    check(!coreml_loads_medium_bucket(CoreMLBuckets::both, {}), "fixed-shape pair has no medium bucket");
    check(!coreml_loads_medium_bucket(CoreMLBuckets::large_only, {112, 64, 32}),
          "large bucket alone loads no medium instance");
}

void test_active_language_script_mask() {
    using dictate::Language;
    using dictate::LanguageMask;
    check(dictate::parakeet_language_count == 25 && dictate::language_codes.size() == 30,
          "all 25 Parakeet European + 5 Cohere non-European languages supported");
    check(LanguageMask::parse("auto") == LanguageMask::all_supported(), "auto mask parses to all 25");
    check(!LanguageMask::parse("").has_value() && !LanguageMask::parse("en,zz").has_value(), "invalid masks rejected");
    const auto ru_pt_el = LanguageMask::parse("ru, pt_BR, el_GR");
    check(ru_pt_el.has_value() && ru_pt_el->contains(Language::ru) && ru_pt_el->contains(Language::pt) &&
              ru_pt_el->contains(Language::el) && !ru_pt_el->contains(Language::de),
          "Russian, Portuguese, and Greek parse cleanly in 25-language mask");
    const auto en_de = LanguageMask::parse("en_US, de_DE");
    check(en_de.has_value() && en_de->contains(Language::en) && en_de->contains(Language::de) &&
              !en_de->contains(Language::es) && !en_de->single_language().has_value(),
          "BCP-47 comma list parses cleanly");
    const auto only_es = LanguageMask::parse("es-419");
    check(only_es.has_value() && only_es->single_language() == Language::es, "single BCP-47 tag resolves to Language::es");

    std::vector<std::string> pieces(size_t(pk::vocab), "\xE2\x96\x81" "ok");
    pieces[7] = "\xE2\x96\x81\xD0\xBC\xD0\xB8\xD1\x80"; // ▁мир (Cyrillic RU/BG)
    pieces[9] = "\xE2\x96\x81\xCE\xBA\xCF\x8C\xCF\x83"; // ▁κόσ (Greek EL)
    pieces[11] = "\xE2\x96\x81\xC5\x99\xC4\x9B";        // ▁řě (Czech CS)
    pieces[13] = "\xE2\x96\x81" "gr\xC3\xBC\xC3\x9F";   // ▁grüß (German DE)
    pieces[15] = "\xE2\x96\x81" "ni\xC3\xB1" "o";       // ▁niño (Spanish ES)
    pieces[17] = "\xE2\x96\x81" "g\xC5\x82" "os";       // ▁głos (Polish PL)
    pieces[19] = "\xE2\x96\x81" "hello";                // ▁hello (ASCII)

    const auto has_id = [](const std::vector<uint16_t> &v, uint16_t id) {
        return std::binary_search(v.begin(), v.end(), id);
    };
    const auto dis_all25 = pk::build_disallowed_pieces(pieces, LanguageMask::all_supported());
    check(dis_all25.empty(), "all_supported (25 languages) masks 0 valid pieces");

    const auto dis_ru = pk::build_disallowed_pieces(pieces, LanguageMask::from_language(Language::ru));
    check(!has_id(dis_ru, 7) && has_id(dis_ru, 9) && has_id(dis_ru, 13) && !has_id(dis_ru, 19),
          "Russian mask keeps Cyrillic + ASCII and bans Greek/German");

    const auto dis_ios6 = pk::build_disallowed_pieces(pieces, *LanguageMask::parse("en,de,fr,es,it,nl"));
    check(has_id(dis_ios6, 7) && has_id(dis_ios6, 9) && has_id(dis_ios6, 11) && has_id(dis_ios6, 17) &&
              !has_id(dis_ios6, 13) && !has_id(dis_ios6, 15),
          "6-language iOS mask bans Cyrillic, Greek, Czech, and Polish while keeping DE/ES");

    const auto dis_en = pk::build_disallowed_pieces(pieces, LanguageMask::from_language(Language::en));
    check(has_id(dis_en, 13) && has_id(dis_en, 15) && has_id(dis_en, 17) && !has_id(dis_en, 19),
          "English-only mask bans all foreign diacritic pieces while keeping ASCII");

    // End-to-end decoder masking using feature_decoder()'s active rows {7, 9, 11}:
    // slot 7 = Cyrillic, slot 9 = German, slot 11 = ASCII English.
    std::vector<std::string> dec_pieces(size_t(pk::vocab), "\xE2\x96\x81" "ok");
    dec_pieces[7] = "\xE2\x96\x81\xD0\xBC\xD0\xB8\xD1\x80"; // ▁мир (Cyrillic)
    dec_pieces[9] = "\xE2\x96\x81" "gr\xC3\xBC\xC3\x9F";   // ▁grüß (German)
    dec_pieces[11] = "\xE2\x96\x81" "hello";               // ▁hello (ASCII)
    CannedBackend backend(feature_decoder(), dec_pieces);
    backend.enc.assign(1 * pk::joint_dim, 0.f);
    set_frame(backend.enc, 0, 7, {{9, 2.0f}, {11, 4.0f}});
    backend.valid_t = 1;
    const std::vector<float> clip(dictate::sample_rate, 0.f);
    backend.set_active_languages(*LanguageMask::parse("en,de"));
    const auto w_de = backend.words(clip, Language::detect);
    check(w_de.size() == 1 && w_de[0].text == "gr\xC3\xBC\xC3\x9F",
          "decoder masks Cyrillic winner and emits German runner-up when en,de active");
    backend.set_active_languages(LanguageMask::from_language(Language::en));
    const auto w_en = backend.words(clip, Language::detect);
    check(w_en.size() == 1 && w_en[0].text == "hello",
          "decoder masks both Cyrillic and German pieces when only English is active");

    // Real tokenizer.vocab audit when installed on developer machine.
    const auto home = std::getenv("HOME");
    if (home) {
        const auto vocab_file = std::filesystem::path(home) /
                                "Library/Application Support/ane-dictate/parakeet/tokenizer.vocab";
        if (std::filesystem::is_regular_file(vocab_file)) {
            const auto real_pieces = pk::read_pieces(vocab_file.string());
            const auto real_all25 = pk::build_disallowed_pieces(real_pieces, LanguageMask::all_supported());
            const auto real_ios6 = pk::build_disallowed_pieces(real_pieces, *LanguageMask::parse("en,de,fr,es,it,nl"));
            const auto real_en = pk::build_disallowed_pieces(real_pieces, LanguageMask::from_language(Language::en));
            check(real_all25.empty() && real_ios6.size() >= 1600 && real_en.size() > real_ios6.size(),
                  "real 8192-piece vocab keeps all 8192 pieces under 25-lang auto and masks >1600 under 6-lang iOS");
        }
    }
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
        {"decode_predictor_cache", test_decode_predictor_cache},
        {"detokenize", test_detokenize},
        {"tdt_word_spans", test_tdt_word_spans},
        {"detokenize_hesitations", test_detokenize_hesitations},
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
        {"vocab_config", test_vocab_config},
        {"bpe_and_hotword_trie", test_bpe_and_hotword_trie},
        {"hotword_snap", test_hotword_snap},
        {"coreml_bundle_resolution", test_coreml_bundle_resolution},
        {"warm_seam_resume", test_warm_seam_resume},
        {"coreml_medium_bucket_plan", test_coreml_medium_bucket_plan},
        {"active_language_script_mask", test_active_language_script_mask},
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
