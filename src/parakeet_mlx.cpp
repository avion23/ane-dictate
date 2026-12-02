#include "parakeet_mlx.hpp"

#include <mlx/mlx.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace dictate {
namespace {
namespace mx = mlx::core;

// Preprocessor, encoder and decoder geometry of parakeet-tdt-0.6b-v3 (config.json); load() checks every tensor shape.
constexpr int mels = 128, n_fft = 512, window = 400, hop = 160, bins = n_fft / 2 + 1;
constexpr float preemphasis = 0.97f, log_guard = 1e-5f, norm_eps = 1e-5f;
constexpr int d_model = 1024, heads = 8, head_dim = d_model / heads, layers = 24, ff_dim = 4 * d_model, kernel = 9;
constexpr int sub_channels = 256, sub_freq = mels / 8;
constexpr int pred_dim = 640, joint_dim = 640, vocab = 8192, blank = vocab, lstm_layers = 2;
constexpr std::array<int, 5> durations{0, 1, 2, 3, 4};
constexpr int outputs = vocab + 1 + int(durations.size());
// Greedy TDT moves on one frame after this many symbols without advancing (decoding.greedy.max_symbols).
constexpr int max_symbols = 10;
constexpr int group_size = 64;
constexpr auto compute = mx::float16;
// The joint net scores this many frames per GPU round trip after an emission, doubling up to max_window while blank.
constexpr int min_window = 8, max_window = 128;
constexpr size_t cache_limit = 256ULL << 20;

using Clock = std::chrono::steady_clock;
using Weights = std::unordered_map<std::string, mx::array>;

double ms_between(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

int bits_of(Precision precision) {
    switch (precision) {
    case Precision::fp16:
        return 0;
    case Precision::q8:
        return 8;
    case Precision::q4:
        return 4;
    }
    throw std::invalid_argument("unknown precision");
}

class Loader {
    Weights weights_;

  public:
    explicit Loader(const std::string &path) : weights_(mx::load_safetensors(path).first) {}
    // Removes the named float32 tensor, so its memory goes once the converted copy is evaluated.
    mx::array take(const std::string &name, const mx::Shape &shape) {
        const auto at = weights_.find(name);
        if (at == weights_.end())
            throw std::runtime_error("model.safetensors: missing " + name);
        if (at->second.shape() != shape || at->second.dtype() != mx::float32)
            throw std::runtime_error("model.safetensors: " + name + " is not float32 of the expected shape");
        auto a = at->second;
        weights_.erase(at);
        return a;
    }
    void check_consumed() const {
        if (!weights_.empty())
            throw std::runtime_error("model.safetensors: unexpected tensor " + weights_.begin()->first);
    }
};

// y = x W^T + b with W [out][in] dense in the compute dtype or affine-quantized along `in`.
class Linear {
    mx::array w_;
    std::optional<mx::array> scales_, biases_, bias_;
    int bits_;

  public:
    Linear(mx::array w, std::optional<mx::array> bias, int bits) : w_(mx::astype(std::move(w), compute)), bits_(bits) {
        if (bits_) {
            auto q = mx::quantize(w_, group_size, bits_);
            w_ = q[0];
            scales_ = q[1];
            biases_ = q[2];
        }
        if (bias)
            bias_ = mx::astype(*bias, compute);
        std::vector<mx::array> all{w_};
        for (const auto *a : {&scales_, &biases_, &bias_})
            if (*a)
                all.push_back(**a);
        mx::eval(all);
    }
    mx::array operator()(const mx::array &x) const {
        auto y = bits_ ? mx::quantized_matmul(x, w_, *scales_, biases_, true, group_size, bits_)
                       : mx::matmul(x, mx::transpose(w_));
        return bias_ ? y + *bias_ : y;
    }
};

struct Norm {
    mx::array weight, bias;
    mx::array operator()(const mx::array &x) const { return mx::fast::layer_norm(x, weight, bias, norm_eps); }
};

struct Layer {
    Norm ff1_norm, att_norm, conv_norm, ff2_norm, out_norm;
    Linear ff1_up, ff1_down, q, k, v, out, pos, pw1, pw2, ff2_up, ff2_down;
    mx::array pos_bias_u, pos_bias_v, dw_weight, dw_bias; // the depthwise conv with BatchNorm folded in
};

struct Lstm {
    mx::array wx, wh, bias; // gates i, f, g, o
};

// librosa's Slaney mel filter bank [mels][bins] as parakeet-mlx builds it: triangles rounded to float32, then scaled.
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

struct Model {
    mx::array filterbank, window;
    std::vector<mx::array> sub_weight, sub_bias; // pre_encode.conv.{0,2,3,5,6}
    Linear sub_out;
    std::vector<Layer> layers;
    mx::array embed;
    std::vector<Lstm> lstm;
    Linear joint_enc, joint_pred, joint_out;
    std::vector<std::string> pieces;
};

std::vector<std::string> read_pieces(const std::string &path) {
    std::ifstream file(path);
    if (!file)
        throw std::runtime_error(path + ": cannot open");
    std::vector<std::string> pieces;
    for (std::string line; std::getline(file, line);)
        pieces.push_back(line.substr(0, line.find('\t')));
    if (pieces.size() != size_t(vocab))
        throw std::runtime_error(path + ": expected " + std::to_string(vocab) + " pieces");
    return pieces;
}

// Periodic Hann of `window` samples, zero-padded at the end to n_fft.
mx::array hann() {
    std::vector<float> w(n_fft, 0.f);
    for (int i = 0; i < window; ++i)
        w[size_t(i)] = float(0.5 - 0.5 * std::cos(2 * M_PI * i / window));
    return mx::array(w.data(), {n_fft}, mx::float32);
}

Model load(const std::string &dir, Precision precision) {
    mx::set_cache_limit(cache_limit);
    const int bits = bits_of(precision);
    Loader w(dir + "/model.safetensors");
    const auto cast = [](mx::array a) {
        a = mx::astype(a, compute);
        mx::eval(a);
        return a;
    };
    const auto linear = [&](const std::string &name, int out, int in, bool bias, int linear_bits) {
        auto weight = w.take(name + ".weight", {out, in});
        std::optional<mx::array> b;
        if (bias)
            b = w.take(name + ".bias", {out});
        return Linear(weight, b, linear_bits);
    };
    const auto pointwise = [&](const std::string &name, int out, int in) {
        return Linear(mx::reshape(w.take(name + ".weight", {out, 1, in}), {out, in}), std::nullopt, bits);
    };
    const auto norm = [&](const std::string &name) {
        return Norm{cast(w.take(name + ".weight", {d_model})), cast(w.take(name + ".bias", {d_model}))};
    };

    // The subsampling convolutions stay float32 like the reference's float32 mel input.
    std::vector<mx::array> sub_weight, sub_bias;
    for (const int i : {0, 2, 3, 5, 6}) {
        const auto name = "encoder.pre_encode.conv." + std::to_string(i);
        const bool pointwise_conv = i == 3 || i == 6;
        sub_weight.push_back(w.take(name + ".weight", pointwise_conv ? mx::Shape{sub_channels, 1, 1, sub_channels}
                                                                     : mx::Shape{sub_channels, 3, 3, 1}));
        sub_bias.push_back(w.take(name + ".bias", {sub_channels}));
    }
    mx::eval(sub_weight);
    mx::eval(sub_bias);
    // At 4 bits this first projection alone turns "tombe dehors" in say_fr.wav into "tombe d'or" (as parakeet-mlx
    // quantized to 4 bits does), so it keeps 8.
    auto sub_out = linear("encoder.pre_encode.out", d_model, sub_channels * sub_freq, true, bits ? 8 : 0);

    std::vector<Layer> layers_list;
    layers_list.reserve(layers);
    for (int i = 0; i < layers; ++i) {
        const auto p = "encoder.layers." + std::to_string(i) + ".";
        // BatchNorm (eps 1e-5, running statistics) folded into the depthwise conv: w * s, b = beta - mean * s.
        const auto gamma = w.take(p + "conv.batch_norm.weight", {d_model});
        const auto beta = w.take(p + "conv.batch_norm.bias", {d_model});
        const auto mean = w.take(p + "conv.batch_norm.running_mean", {d_model});
        const auto var = w.take(p + "conv.batch_norm.running_var", {d_model});
        const auto scale = gamma * mx::rsqrt(var + mx::array(1e-5f));
        layers_list.push_back(Layer{
            norm(p + "norm_feed_forward1"),
            norm(p + "norm_self_att"),
            norm(p + "norm_conv"),
            norm(p + "norm_feed_forward2"),
            norm(p + "norm_out"),
            linear(p + "feed_forward1.linear1", ff_dim, d_model, false, bits),
            linear(p + "feed_forward1.linear2", d_model, ff_dim, false, bits),
            linear(p + "self_attn.linear_q", d_model, d_model, false, bits),
            linear(p + "self_attn.linear_k", d_model, d_model, false, bits),
            linear(p + "self_attn.linear_v", d_model, d_model, false, bits),
            linear(p + "self_attn.linear_out", d_model, d_model, false, bits),
            linear(p + "self_attn.linear_pos", d_model, d_model, false, bits),
            pointwise(p + "conv.pointwise_conv1", 2 * d_model, d_model),
            pointwise(p + "conv.pointwise_conv2", d_model, d_model),
            linear(p + "feed_forward2.linear1", ff_dim, d_model, false, bits),
            linear(p + "feed_forward2.linear2", d_model, ff_dim, false, bits),
            cast(w.take(p + "self_attn.pos_bias_u", {heads, head_dim})),
            cast(w.take(p + "self_attn.pos_bias_v", {heads, head_dim})),
            cast(w.take(p + "conv.depthwise_conv.weight", {d_model, kernel, 1}) * mx::reshape(scale, {d_model, 1, 1})),
            cast(beta - mean * scale),
        });
    }

    auto embed = cast(w.take("decoder.prediction.embed.weight", {vocab + 1, pred_dim}));
    std::vector<Lstm> lstm;
    for (int i = 0; i < lstm_layers; ++i) {
        const auto p = "decoder.prediction.dec_rnn.lstm." + std::to_string(i) + ".";
        lstm.push_back(Lstm{cast(w.take(p + "Wx", {4 * pred_dim, pred_dim})),
                            cast(w.take(p + "Wh", {4 * pred_dim, pred_dim})),
                            cast(w.take(p + "bias", {4 * pred_dim}))});
    }
    auto joint_enc = linear("joint.enc", joint_dim, d_model, true, bits);
    auto joint_pred = linear("joint.pred", joint_dim, pred_dim, true, bits);
    auto joint_out = linear("joint.joint_net.2", outputs, joint_dim, true, bits);
    w.check_consumed();
    const auto bank = slaney_filterbank();
    return Model{mx::array(bank.data(), {mels, bins}, mx::float32),
                 hann(),
                 std::move(sub_weight),
                 std::move(sub_bias),
                 std::move(sub_out),
                 std::move(layers_list),
                 std::move(embed),
                 std::move(lstm),
                 std::move(joint_enc),
                 std::move(joint_pred),
                 std::move(joint_out),
                 read_pieces(dir + "/tokenizer.vocab")};
}

class Parakeet final : public Transcriber {
    Model m_;

    static mx::array scalar(float v) { return mx::array(v, compute); }
    static mx::array silu(const mx::array &x) { return x * mx::sigmoid(x); }

    // Normalized log-mel [1][frames][mels] in float32, as parakeet_mlx.audio.get_logmel.
    mx::array features(const float *samples, int n) const {
        constexpr int pad = n_fft / 2;
        const int frames = (n + 2 * pad - window + hop) / hop;
        // Pre-emphasis, reflect padding, and zeros past the end that only meet the window's zero tail.
        std::vector<float> padded(size_t((frames - 1) * hop + n_fft), 0.f);
        float *x = padded.data() + pad;
        x[0] = samples[0];
        for (int i = 1; i < n; ++i) {
            const float previous = preemphasis * samples[i - 1];
            x[i] = samples[i] - previous;
        }
        for (int i = 1; i <= pad; ++i) {
            x[-i] = x[i];
            x[n - 1 + i] = x[n - 1 - i];
        }
        const mx::array signal(padded.data(), {int(padded.size())}, mx::float32);
        const auto spectrum =
            mx::fft::rfft(mx::as_strided(signal, {frames, n_fft}, {hop, 1}, 0) * m_.window, n_fft, -1);
        const auto magnitude = mx::power(mx::abs(mx::real(spectrum)) + mx::abs(mx::imag(spectrum)), mx::array(2.f));
        const auto mel = mx::log(mx::matmul(m_.filterbank, mx::transpose(magnitude)) + mx::array(log_guard));
        const auto mean = mx::mean(mel, 1, true), deviation = mx::std(mel, 1, true);
        return mx::expand_dims(mx::transpose((mel - mean) / (deviation + mx::array(norm_eps))), 0);
    }

    // Relative positions T-1 .. -(T-1) as sinusoids [1][2T-1][d_model], sin at even and cos at odd channels.
    mx::array positions(int t) const {
        const auto position = mx::expand_dims(mx::arange(double(t - 1), double(-t), -1.0, mx::float32), 1);
        const auto inverse = mx::exp(mx::arange(0.0, double(d_model), 2.0, mx::float32) *
                                     mx::array(float(-std::log(10000.0) / d_model)));
        const auto angle = position * inverse;
        return mx::astype(mx::reshape(mx::stack({mx::sin(angle), mx::cos(angle)}, -1), {1, 2 * t - 1, d_model}),
                          compute);
    }

    // Transformer-XL attention with relative positions (RelPositionMultiHeadAttention).
    mx::array attention(const Layer &l, const mx::array &x, const mx::array &pos) const {
        const int t = x.shape(1);
        const float scale = 1.f / std::sqrt(float(head_dim));
        const auto split = [&](const mx::array &a, int len) { return mx::reshape(a, {1, len, heads, head_dim}); };
        const auto heads_first = [](const mx::array &a) { return mx::transpose(a, {0, 2, 1, 3}); };
        const auto q = split(l.q(x), t);
        const auto k = heads_first(split(l.k(x), t)), v = heads_first(split(l.v(x), t));
        const auto p = heads_first(split(l.pos(pos), 2 * t - 1));
        const auto q_u = heads_first(q + l.pos_bias_u), q_v = heads_first(q + l.pos_bias_v);
        // rel_shift: score (i, j) takes column j + T-1 - i of q_v p^T, so a strided view of its rows replaces
        // the pad-reshape-slice of the reference.
        const auto bd_full = mx::contiguous(mx::matmul(q_v, mx::swapaxes(p, -2, -1)));
        const auto bd =
            mx::as_strided(bd_full, {1, heads, t, t},
                           {int64_t(heads) * t * (2 * t - 1), int64_t(t) * (2 * t - 1), 2 * t - 2, 1}, size_t(t - 1)) *
            scalar(scale);
        const auto o = mx::fast::scaled_dot_product_attention(q_u, k, v, scale, -1, "array", bd);
        return l.out(mx::reshape(heads_first(o), {1, t, d_model}));
    }

    mx::array convolution(const Layer &l, const mx::array &x) const {
        const int t = x.shape(1);
        const auto y = l.pw1(x);
        auto z =
            mx::slice(y, {0, 0, 0}, {1, t, d_model}) * mx::sigmoid(mx::slice(y, {0, 0, d_model}, {1, t, 2 * d_model}));
        z = mx::conv1d(z, l.dw_weight, 1, (kernel - 1) / 2, 1, d_model) + l.dw_bias;
        return l.pw2(silu(z));
    }

    mx::array block(const Layer &l, mx::array x, const mx::array &pos) const {
        x = x + scalar(0.5f) * l.ff1_down(silu(l.ff1_up(l.ff1_norm(x))));
        x = x + attention(l, l.att_norm(x), pos);
        x = x + convolution(l, l.conv_norm(x));
        x = x + scalar(0.5f) * l.ff2_down(silu(l.ff2_up(l.ff2_norm(x))));
        return l.out_norm(x);
    }

    // FastConformer: 8x depthwise-striding subsampling, then the conformer blocks; [1][T/8][d_model].
    mx::array encode(const mx::array &mel) const {
        const auto relu = [](const mx::array &a) { return mx::maximum(a, mx::array(0.f, a.dtype())); };
        auto x = mx::expand_dims(mel, -1); // NHWC: time, frequency, one channel
        x = relu(mx::conv2d(x, m_.sub_weight[0], {2, 2}, {1, 1}) + m_.sub_bias[0]);
        x = mx::conv2d(x, m_.sub_weight[1], {2, 2}, {1, 1}, {1, 1}, sub_channels) + m_.sub_bias[1];
        x = relu(mx::conv2d(x, m_.sub_weight[2]) + m_.sub_bias[2]);
        x = mx::conv2d(x, m_.sub_weight[3], {2, 2}, {1, 1}, {1, 1}, sub_channels) + m_.sub_bias[3];
        x = relu(mx::conv2d(x, m_.sub_weight[4]) + m_.sub_bias[4]);
        const int t = x.shape(1);
        // Channel-major features per frame, as the reference's (0, 3, 1, 2) transpose and reshape.
        x = m_.sub_out(
            mx::astype(mx::reshape(mx::transpose(x, {0, 1, 3, 2}), {1, t, sub_channels * sub_freq}), compute));
        const auto pos = positions(t);
        for (const auto &l : m_.layers)
            x = block(l, x, pos);
        return x;
    }

    // One step of the 2-layer prediction LSTM; updates h and c and returns the top hidden state.
    mx::array predict(mx::array x, std::vector<mx::array> &h, std::vector<mx::array> &c) const {
        for (size_t i = 0; i < m_.lstm.size(); ++i) {
            const auto &w = m_.lstm[i];
            const auto gates =
                mx::split(mx::addmm(w.bias, x, mx::transpose(w.wx)) + mx::matmul(h[i], mx::transpose(w.wh)), 4, -1);
            c[i] = mx::sigmoid(gates[1]) * c[i] + mx::sigmoid(gates[0]) * mx::tanh(gates[2]);
            h[i] = mx::sigmoid(gates[3]) * mx::tanh(c[i]);
            x = h[i];
        }
        return x;
    }

    // Greedy TDT decoding as ParakeetTDT.decode_greedy. The prediction net only changes on an emission, so the joint
    // net scores a window of frames against it at once and the walk over its argmaxes runs on the CPU.
    std::vector<int> decode(const mx::array &encoded) const {
        const int t = encoded.shape(1);
        const auto enc = m_.joint_enc(mx::reshape(encoded, {t, d_model}));
        std::vector<mx::array> h(m_.lstm.size(), mx::zeros({1, pred_dim}, compute)), c = h;
        auto input = mx::zeros({1, pred_dim}, compute); // the start symbol embeds to zeros
        std::optional<mx::array> pred;
        std::vector<int> tokens;
        int step = 0, symbols = 0, span = min_window;
        while (step < t) {
            if (!pred)
                pred = m_.joint_pred(predict(input, h, c));
            const int base = step, width = std::min(span, t - step);
            const auto hidden = mx::maximum(mx::slice(enc, {base, 0}, {base + width, joint_dim}) + *pred, scalar(0.f));
            const auto logits = m_.joint_out(hidden);
            auto token = mx::argmax(mx::slice(logits, {0, 0}, {width, vocab + 1}), 1);
            auto duration = mx::argmax(mx::slice(logits, {0, vocab + 1}, {width, outputs}), 1);
            std::vector<mx::array> results{token, duration, *pred};
            results.insert(results.end(), h.begin(), h.end());
            results.insert(results.end(), c.begin(), c.end());
            mx::eval(results);
            const auto *tokens_at = token.data<uint32_t>();
            const auto *durations_at = duration.data<uint32_t>();
            bool emitted = false;
            while (!emitted && step < base + width) {
                const int i = step - base, id = int(tokens_at[i]), skip = durations[durations_at[i]];
                if (id != blank) {
                    tokens.push_back(id);
                    input = mx::slice(m_.embed, {id, 0}, {id + 1, pred_dim});
                    pred.reset();
                    emitted = true;
                }
                step += skip;
                ++symbols;
                if (skip != 0)
                    symbols = 0;
                else if (symbols >= max_symbols) {
                    ++step;
                    symbols = 0;
                }
            }
            span = emitted ? min_window : std::min(2 * span, max_window);
        }
        return tokens;
    }

    // SentencePiece pieces with U+2581 as a space; a space a piece puts before . ! ? is dropped (NeMo's decode).
    std::string detokenize(const std::vector<int> &tokens) const {
        std::string text;
        for (const int id : tokens) {
            std::string piece;
            const std::string &raw = m_.pieces[size_t(id)];
            for (size_t at = 0; at < raw.size();) {
                if (raw.compare(at, 3, "\xE2\x96\x81") == 0) {
                    piece += ' ';
                    at += 3;
                } else {
                    piece += raw[at++];
                }
            }
            std::string cleaned;
            for (size_t i = 0; i < piece.size(); ++i) {
                const bool space = piece[i] == ' ' || piece[i] == '\t' || piece[i] == '\n' || piece[i] == '\r' ||
                                   piece[i] == '\f' || piece[i] == '\v';
                if (space && i + 1 < piece.size() &&
                    (piece[i + 1] == '.' || piece[i + 1] == '!' || piece[i + 1] == '?'))
                    continue;
                cleaned += piece[i];
            }
            text += cleaned;
        }
        return text;
    }

  protected:
    std::string transcribe(const float *samples, size_t n, Language) override {
        // Reflect padding needs more than n_fft / 2 samples; 32 ms holds no word.
        if (n < size_t(n_fft))
            return {};
        const auto t0 = Clock::now();
        const auto mel = features(samples, int(n));
        mx::eval(mel);
        const auto t1 = Clock::now();
        const auto encoded = encode(mel);
        mx::eval(encoded);
        const auto t2 = Clock::now();
        auto text = detokenize(decode(encoded));
        timing_.frontend_ms += ms_between(t0, t1);
        timing_.encoder_ms += ms_between(t1, t2);
        timing_.decoder_ms += ms_between(t2, Clock::now());
        return text;
    }

  public:
    // The cache limit keeps the long-running daemon from holding on to the buffers of every clip length it saw.
    Parakeet(const std::string &dir, Precision precision) : m_(load(dir, precision)) { mx::clear_cache(); }

    const char *encoder_device() const override { return "GPU"; }
};
} // namespace

std::unique_ptr<Transcriber> make_parakeet_transcriber(const std::string &model_dir, Precision precision) {
    return std::make_unique<Parakeet>(model_dir, precision);
}
} // namespace dictate
