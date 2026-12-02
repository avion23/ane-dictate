#include "parakeet_mlx.hpp"

#include <mlx/mlx.h>

#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <arm_neon.h>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <dispatch/dispatch.h>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string>
#include <sys/sysctl.h>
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
constexpr int sub_channels = 256, sub_freq = mels / 8, max_pos_t = 400;
static_assert(((max_piece_samples + n_fft - window + hop) / hop + 7) / 8 <= max_pos_t,
              "max_pos_t must cover max_piece_samples after 8x subsampling");
constexpr int pred_dim = 640, joint_dim = 640, vocab = 8192, blank = vocab, lstm_layers = 2;
constexpr std::array<int, 5> durations{0, 1, 2, 3, 4};
constexpr int outputs = vocab + 1 + int(durations.size());
// Greedy TDT moves on one frame after this many symbols without advancing (decoding.greedy.max_symbols).
constexpr int max_symbols = 10;
constexpr int group_size = 64;
constexpr auto compute = mx::float16;
constexpr size_t cache_limit = 64ULL << 20;

size_t pick_decoder_lanes() {
    uint32_t p_cores = 0;
    size_t size = sizeof p_cores;
    if (sysctlbyname("hw.perflevel0.physicalcpu", &p_cores, &size, nullptr, 0) != 0 || p_cores == 0)
        return 4;
    return std::clamp<size_t>(p_cores, 1, 6);
}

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
    }
    void collect(std::vector<mx::array> &out) const {
        out.push_back(w_);
        for (const auto *a : {&scales_, &biases_, &bias_})
            if (*a)
                out.push_back(**a);
    }
    mx::array operator()(const mx::array &x) const {
        auto y = bits_ ? mx::quantized_matmul(x, w_, *scales_, biases_, true, group_size, bits_)
                       : mx::matmul(x, mx::transpose(w_));
        return bias_ ? y + *bias_ : y;
    }
};

struct Norm {
    mx::array weight, bias;
    void collect(std::vector<mx::array> &out) const {
        out.push_back(weight);
        out.push_back(bias);
    }
    mx::array operator()(const mx::array &x) const { return mx::fast::layer_norm(x, weight, bias, norm_eps); }
};

struct Layer {
    Norm ff1_norm, att_norm, conv_norm, ff2_norm, out_norm;
    Linear ff1_up, ff1_down, qkv, out, pos, pw1, pw2, ff2_up, ff2_down;
    mx::array pos_bias_u, pos_bias_v, dw_weight, dw_bias; // the depthwise conv with BatchNorm folded in
    void collect(std::vector<mx::array> &out_vec) const {
        for (const auto *n : {&ff1_norm, &att_norm, &conv_norm, &ff2_norm, &out_norm})
            n->collect(out_vec);
        for (const auto *l : {&ff1_up, &ff1_down, &qkv, &out, &pos, &pw1, &pw2, &ff2_up, &ff2_down})
            l->collect(out_vec);
        out_vec.insert(out_vec.end(), {pos_bias_u, pos_bias_v, dw_weight, dw_bias});
    }
};

// Per-row symmetric INT8 matrix [rows][cols] with row dequantization scales (cols % 64 == 0).
struct Matrix8 {
    std::vector<int8_t> w;
    std::vector<float> scale, bias;
    size_t rows = 0, cols = 0;
};

// Quantizes w [rows][cols] to per-row symmetric INT8 on the GPU before transferring to CPU, avoiding FP32 staging.
Matrix8 quantize_rows(mx::array w, mx::array bias) {
    const size_t rows = size_t(w.shape(0)), cols = size_t(w.shape(1));
    const auto peak = mx::max(mx::abs(w), -1, true);
    const auto scale = peak / mx::array(127.f);
    const auto safe = mx::where(peak > mx::array(0.f), scale, mx::array(1.f));
    auto q = mx::contiguous(mx::astype(mx::clip(mx::round(w / safe), mx::array(-127.f), mx::array(127.f)), mx::int8));
    auto s = mx::contiguous(mx::squeeze(scale, -1));
    auto b = mx::contiguous(std::move(bias));
    mx::eval({q, s, b});
    return Matrix8{
        {q.data<int8_t>(), q.data<int8_t>() + q.size()},
        {s.data<float>(), s.data<float>() + s.size()},
        {b.data<float>(), b.data<float>() + b.size()},
        rows,
        cols,
    };
}

std::vector<float16_t> halves(mx::array a) {
    a = mx::contiguous(mx::astype(std::move(a), mx::float16));
    mx::eval(a);
    return {a.data<float16_t>(), a.data<float16_t>() + a.size()};
}

// The prediction and joint networks on the CPU. A greedy TDT step is a few matrix-vector products whose result picks
// the next step, so on the GPU every token cost one command buffer and a wait (0.33 ms) for 12 M multiply-adds.
// As per-row INT8 the weights (~12 MB) stay inside one 16 MB P-core L2 cache and run via NEON SDOT across cores.
struct Decoder {
    std::vector<float16_t> embed; // [vocab + 1][pred_dim]
    std::array<Matrix8, lstm_layers> lstm;
    Matrix8 pred, out; // joint.pred [joint_dim][pred_dim], joint.joint_net.2 [outputs][joint_dim]
};

// Quantizes float32 x[n] into symmetric int8 q[n] and returns its scale (n % 16 == 0).
float quantize_vec(const float *x, int8_t *q, size_t n) {
    float peak = 0;
    vDSP_maxmgv(x, 1, &peak, n);
    if (peak == 0.f) {
        std::memset(q, 0, n);
        return 0.f;
    }
    const float inv = 127.f / peak;
    const float32x4_t vinv = vdupq_n_f32(inv);
    for (size_t i = 0; i < n; i += 16) {
        const int32x4_t a0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i), vinv));
        const int32x4_t a1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i + 4), vinv));
        const int32x4_t a2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i + 8), vinv));
        const int32x4_t a3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i + 12), vinv));
        const int16x8_t b0 = vcombine_s16(vqmovn_s32(a0), vqmovn_s32(a1));
        const int16x8_t b1 = vcombine_s16(vqmovn_s32(a2), vqmovn_s32(a3));
        vst1q_s8(q + i, vcombine_s8(vqmovn_s16(b0), vqmovn_s16(b1)));
    }
    return peak / 127.f;
}

// y[R] = bias[R] + (scale[R] * x_scale) * (w[R][cols] . x[cols]); cols % 64 == 0.
template <size_t R>
void dot_rows8(const int8_t *w, const float *scale, const float *bias, const int8_t *x, float x_scale, size_t cols,
               float *y) {
    int32x4_t acc[R][4];
    for (auto &row : acc)
        for (auto &v : row)
            v = vdupq_n_s32(0);
    for (size_t c = 0; c < cols; c += 64) {
        const int8x16_t x0 = vld1q_s8(x + c), x1 = vld1q_s8(x + c + 16);
        const int8x16_t x2 = vld1q_s8(x + c + 32), x3 = vld1q_s8(x + c + 48);
        for (size_t r = 0; r < R; ++r) {
            const int8_t *wr = w + r * cols + c;
            acc[r][0] = vdotq_s32(acc[r][0], vld1q_s8(wr), x0);
            acc[r][1] = vdotq_s32(acc[r][1], vld1q_s8(wr + 16), x1);
            acc[r][2] = vdotq_s32(acc[r][2], vld1q_s8(wr + 32), x2);
            acc[r][3] = vdotq_s32(acc[r][3], vld1q_s8(wr + 48), x3);
        }
    }
    for (size_t r = 0; r < R; ++r) {
        const int32_t sum = vaddvq_s32(vaddq_s32(vaddq_s32(acc[r][0], acc[r][1]), vaddq_s32(acc[r][2], acc[r][3])));
        y[r] = bias[r] + float(sum) * (scale[r] * x_scale);
    }
}

struct Product8 {
    const Matrix8 *m;
    const int8_t *x;
    float x_scale;
    float *y;
    size_t share;
};

void product8_lane(void *context, size_t lane) {
    const auto &p = *static_cast<const Product8 *>(context);
    const auto &m = *p.m;
    size_t r = lane * p.share;
    const size_t end = std::min(m.rows, r + p.share);
    for (; r + 4 <= end; r += 4)
        dot_rows8<4>(m.w.data() + r * m.cols, m.scale.data() + r, m.bias.data() + r, p.x, p.x_scale, m.cols, p.y + r);
    for (; r < end; ++r)
        dot_rows8<1>(m.w.data() + r * m.cols, m.scale.data() + r, m.bias.data() + r, p.x, p.x_scale, m.cols, p.y + r);
}

void affine8(const Matrix8 &m, const int8_t *x, float x_scale, float *y, size_t lanes) {
    Product8 p{&m, x, x_scale, y, (m.rows + lanes - 1) / lanes};
    if (lanes == 1)
        return product8_lane(&p, 0);
    dispatch_apply_f(lanes, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), &p, product8_lane);
}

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
    mx::array filterbank, window, pos_table; // pos_table: [1][2*max_pos_t-1][d_model], pre-scaled by 1/sqrt(head_dim)
    std::vector<mx::array> sub_weight, sub_bias; // pre_encode.conv.{0,2,3,5,6}
    Linear sub_out;
    std::vector<Layer> layers;
    Linear joint_enc;
    Decoder decoder;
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

// Relative positions T-1 .. -(T-1) as sinusoids [1][2T-1][d_model], pre-scaled by 1/sqrt(head_dim).
mx::array build_positions(int t) {
    const float inv_sqrt_d = 1.f / std::sqrt(float(head_dim));
    const auto position = mx::expand_dims(mx::arange(double(t - 1), double(-t), -1.0, mx::float32), 1);
    const auto inverse =
        mx::exp(mx::arange(0.0, double(d_model), 2.0, mx::float32) * mx::array(float(-std::log(10000.0) / d_model)));
    const auto angle = position * inverse;
    const auto table = mx::astype(
        mx::reshape(mx::stack({mx::sin(angle), mx::cos(angle)}, -1), {1, 2 * t - 1, d_model}) * mx::array(inv_sqrt_d),
        compute);
    mx::eval(table);
    return table;
}

Model load(const std::string &dir, Precision precision) {
    // Keep the buffer cache at 0 while loading so temporary FP32 source tensors are freed after each layer.
    mx::set_cache_limit(0);
    const int bits = bits_of(precision);
    Loader w(dir + "/model.safetensors");
    const auto cast = [](mx::array a) { return mx::astype(std::move(a), compute); };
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
    std::vector<mx::array> sub_weight, sub_bias, batch;
    for (const int i : {0, 2, 3, 5, 6}) {
        const auto name = "encoder.pre_encode.conv." + std::to_string(i);
        const bool pointwise_conv = i == 3 || i == 6;
        sub_weight.push_back(w.take(name + ".weight", pointwise_conv ? mx::Shape{sub_channels, 1, 1, sub_channels}
                                                                     : mx::Shape{sub_channels, 3, 3, 1}));
        sub_bias.push_back(w.take(name + ".bias", {sub_channels}));
    }
    // At 4 bits this first projection alone turns "tombe dehors" in say_fr.wav into "tombe d'or" (as parakeet-mlx
    // quantized to 4 bits does), so it keeps 8.
    auto sub_out = linear("encoder.pre_encode.out", d_model, sub_channels * sub_freq, true, bits ? 8 : 0);
    batch.insert(batch.end(), sub_weight.begin(), sub_weight.end());
    batch.insert(batch.end(), sub_bias.begin(), sub_bias.end());
    sub_out.collect(batch);
    mx::eval(batch);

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
        const auto qkv = mx::concatenate({w.take(p + "self_attn.linear_q.weight", {d_model, d_model}),
                                          w.take(p + "self_attn.linear_k.weight", {d_model, d_model}),
                                          w.take(p + "self_attn.linear_v.weight", {d_model, d_model})},
                                         0);
        // The 0.5 Macaron residual scale folds losslessly into the bias-free down-projection weights.
        auto ff1_down = Linear(w.take(p + "feed_forward1.linear2.weight", {d_model, ff_dim}) * mx::array(0.5f),
                               std::nullopt, bits);
        auto ff2_down = Linear(w.take(p + "feed_forward2.linear2.weight", {d_model, ff_dim}) * mx::array(0.5f),
                               std::nullopt, bits);
        layers_list.push_back(Layer{
            norm(p + "norm_feed_forward1"),
            norm(p + "norm_self_att"),
            norm(p + "norm_conv"),
            norm(p + "norm_feed_forward2"),
            norm(p + "norm_out"),
            linear(p + "feed_forward1.linear1", ff_dim, d_model, false, bits),
            std::move(ff1_down),
            Linear(qkv, std::nullopt, bits),
            linear(p + "self_attn.linear_out", d_model, d_model, false, bits),
            linear(p + "self_attn.linear_pos", d_model, d_model, false, bits),
            pointwise(p + "conv.pointwise_conv1", 2 * d_model, d_model),
            pointwise(p + "conv.pointwise_conv2", d_model, d_model),
            linear(p + "feed_forward2.linear1", ff_dim, d_model, false, bits),
            std::move(ff2_down),
            cast(w.take(p + "self_attn.pos_bias_u", {heads, head_dim})),
            cast(w.take(p + "self_attn.pos_bias_v", {heads, head_dim})),
            cast(w.take(p + "conv.depthwise_conv.weight", {d_model, kernel, 1}) * mx::reshape(scale, {d_model, 1, 1})),
            cast(beta - mean * scale),
        });
        // One batched GPU evaluation per layer eliminates ~200 syncs and frees each layer's FP32 source immediately.
        batch.clear();
        layers_list.back().collect(batch);
        mx::eval(batch);
    }

    Decoder decoder;
    decoder.embed = halves(w.take("decoder.prediction.embed.weight", {vocab + 1, pred_dim}));
    for (int i = 0; i < lstm_layers; ++i) {
        const auto p = "decoder.prediction.dec_rnn.lstm." + std::to_string(i) + ".";
        const auto wx = w.take(p + "Wx", {4 * pred_dim, pred_dim}), wh = w.take(p + "Wh", {4 * pred_dim, pred_dim});
        decoder.lstm[size_t(i)] = quantize_rows(mx::concatenate({wx, wh}, 1), w.take(p + "bias", {4 * pred_dim}));
    }
    auto joint_enc = linear("joint.enc", joint_dim, d_model, true, bits);
    batch.clear();
    joint_enc.collect(batch);
    mx::eval(batch);
    decoder.pred = quantize_rows(w.take("joint.pred.weight", {joint_dim, pred_dim}),
                                 w.take("joint.pred.bias", {joint_dim}));
    decoder.out = quantize_rows(w.take("joint.joint_net.2.weight", {outputs, joint_dim}),
                                w.take("joint.joint_net.2.bias", {outputs}));
    w.check_consumed();
    mx::set_cache_limit(cache_limit);
    const auto bank = slaney_filterbank();
    return Model{mx::array(bank.data(), {mels, bins}, mx::float32),
                 hann(),
                 build_positions(max_pos_t),
                 std::move(sub_weight),
                 std::move(sub_bias),
                 std::move(sub_out),
                 std::move(layers_list),
                 std::move(joint_enc),
                 std::move(decoder),
                 read_pieces(dir + "/tokenizer.vocab")};
}

class Parakeet final : public Transcriber {
    Model m_;
    size_t lanes_;
    using Compiled = std::function<std::vector<mx::array>(const std::vector<mx::array> &)>;
    Compiled silu_fn_, glu_fn_, dw_act_fn_, q_uv_fn_, sub_relu_fn_, mel_norm_fn_;

    static Compiled make_silu() {
        return mx::compile(
            [](const std::vector<mx::array> &in) -> std::vector<mx::array> { return {in[0] * mx::sigmoid(in[0])}; },
            true);
    }
    static Compiled make_glu() {
        return mx::compile(
            [](const std::vector<mx::array> &in) -> std::vector<mx::array> { return {in[0] * mx::sigmoid(in[1])}; },
            true);
    }
    static Compiled make_dw_act() {
        return mx::compile(
            [](const std::vector<mx::array> &in) -> std::vector<mx::array> {
                const auto v = in[0] + in[1];
                return {v * mx::sigmoid(v)};
            },
            true);
    }
    static Compiled make_q_uv() {
        return mx::compile(
            [](const std::vector<mx::array> &in) -> std::vector<mx::array> {
                return {mx::transpose(in[0] + in[1], {0, 2, 1, 3}), mx::transpose(in[0] + in[2], {0, 2, 1, 3})};
            },
            true);
    }
    static Compiled make_sub_relu() {
        return mx::compile(
            [](const std::vector<mx::array> &in) -> std::vector<mx::array> {
                const auto v = in[0] + in[1];
                return {mx::maximum(v, mx::array(0.f, v.dtype()))};
            },
            true);
    }
    static Compiled make_mel_norm() {
        return mx::compile(
            [](const std::vector<mx::array> &in) -> std::vector<mx::array> {
                const auto mag = mx::square(mx::abs(mx::real(in[0])) + mx::abs(mx::imag(in[0])));
                const auto mel = mx::log(mx::matmul(in[1], mx::transpose(mag)) + mx::array(log_guard));
                const auto mean = mx::mean(mel, 1, true), deviation = mx::std(mel, 1, true);
                return {mx::expand_dims(mx::transpose((mel - mean) / (deviation + mx::array(norm_eps))), 0)};
            },
            true);
    }

    mx::array silu(const mx::array &x) const { return silu_fn_({x})[0]; }

    // Normalized log-mel [1][frames][mels] in float32, as parakeet_mlx.audio.get_logmel.
    mx::array features(const float *samples, int n) const {
        constexpr int pad = n_fft / 2;
        const int frames = (n + 2 * pad - window + hop) / hop;
        // Pre-emphasis, reflect padding (needs n + 2*pad), and zeros past the end for the window's zero tail.
        const size_t total = std::max(size_t(n + 2 * pad), size_t((frames - 1) * hop + n_fft));
        std::vector<float> padded(total, 0.f);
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
        return mel_norm_fn_({spectrum, m_.filterbank})[0];
    }

    // Slices the precomputed pre-scaled sinusoidal table for length t (bounded by max_piece_samples <= max_pos_t).
    mx::array positions(int t) const {
        if (t > max_pos_t)
            return build_positions(t);
        return mx::slice(m_.pos_table, {0, max_pos_t - t, 0}, {1, max_pos_t + t - 1, d_model});
    }

    // Transformer-XL attention with relative positions (RelPositionMultiHeadAttention).
    mx::array attention(const Layer &l, const mx::array &x, const mx::array &pos) const {
        const int t = x.shape(1);
        const float scale = 1.f / std::sqrt(float(head_dim));
        const auto split = [&](const mx::array &a, int len) { return mx::reshape(a, {1, len, heads, head_dim}); };
        const auto heads_first = [](const mx::array &a) { return mx::transpose(a, {0, 2, 1, 3}); };
        const auto qkv = mx::split(l.qkv(x), 3, -1);
        const auto q = split(qkv[0], t);
        const auto k = heads_first(split(qkv[1], t)), v = heads_first(split(qkv[2], t));
        const auto p = heads_first(split(l.pos(pos), 2 * t - 1));
        const auto quv = q_uv_fn_({q, l.pos_bias_u, l.pos_bias_v});
        // rel_shift: score (i, j) takes column j + T-1 - i of q_v p^T, where p is already scaled by 1/sqrt(head_dim).
        const auto bd_full = mx::contiguous(mx::matmul(quv[1], mx::swapaxes(p, -2, -1)));
        const auto bd = mx::as_strided(bd_full, {1, heads, t, t},
                                       {int64_t(heads) * t * (2 * t - 1), int64_t(t) * (2 * t - 1), 2 * t - 2, 1},
                                       size_t(t - 1));
        const auto o = mx::fast::scaled_dot_product_attention(quv[0], k, v, scale, -1, "array", bd);
        return l.out(mx::reshape(heads_first(o), {1, t, d_model}));
    }

    mx::array convolution(const Layer &l, const mx::array &x) const {
        const auto parts = mx::split(l.pw1(x), 2, -1);
        const auto z = mx::conv1d(glu_fn_({parts[0], parts[1]})[0], l.dw_weight, 1, (kernel - 1) / 2, 1, d_model);
        return l.pw2(dw_act_fn_({z, l.dw_bias})[0]);
    }

    mx::array block(const Layer &l, mx::array x, const mx::array &pos) const {
        x = x + l.ff1_down(silu(l.ff1_up(l.ff1_norm(x))));
        x = x + attention(l, l.att_norm(x), pos);
        x = x + convolution(l, l.conv_norm(x));
        x = x + l.ff2_down(silu(l.ff2_up(l.ff2_norm(x))));
        return l.out_norm(x);
    }

    // FastConformer: 8x depthwise-striding subsampling, then the conformer blocks; [1][T/8][d_model].
    mx::array encode(const mx::array &mel) const {
        auto x = mx::expand_dims(mel, -1); // NHWC: time, frequency, one channel
        x = sub_relu_fn_({mx::conv2d(x, m_.sub_weight[0], {2, 2}, {1, 1}), m_.sub_bias[0]})[0];
        x = mx::conv2d(x, m_.sub_weight[1], {2, 2}, {1, 1}, {1, 1}, sub_channels) + m_.sub_bias[1];
        x = sub_relu_fn_({mx::conv2d(x, m_.sub_weight[2]), m_.sub_bias[2]})[0];
        x = mx::conv2d(x, m_.sub_weight[3], {2, 2}, {1, 1}, {1, 1}, sub_channels) + m_.sub_bias[3];
        x = sub_relu_fn_({mx::conv2d(x, m_.sub_weight[4]), m_.sub_bias[4]})[0];
        const int t = x.shape(1);
        // Channel-major features per frame, as the reference's (0, 3, 1, 2) transpose and reshape.
        x = m_.sub_out(
            mx::astype(mx::reshape(mx::transpose(x, {0, 1, 3, 2}), {1, t, sub_channels * sub_freq}), compute));
        const auto pos = positions(t);
        for (const auto &l : m_.layers)
            x = block(l, x, pos);
        return x;
    }

    // Feeds one token embedding through the 2-layer prediction LSTM and joint.pred; h and c are [layer][pred_dim].
    // sigmoid(x) = (1 + tanh(x / 2)) / 2, so one vectorized tanh covers all four gates.
    void predict(const float *input, float *h, float *c, float *pred) const {
        constexpr float half = 0.5f;
        constexpr int n = pred_dim;
        std::array<float, 2 * n> xh;
        std::array<int8_t, 2 * n> qxh;
        std::array<float, 4 * n> gates;
        std::array<float, n> squashed;
        const auto &d = m_.decoder;
        for (size_t layer = 0; layer < d.lstm.size(); ++layer, h += n, c += n) {
            std::memcpy(xh.data(), input, sizeof(float) * n);
            std::memcpy(xh.data() + n, h, sizeof(float) * n);
            const float xs = quantize_vec(xh.data(), qxh.data(), 2 * n);
            affine8(d.lstm[layer], qxh.data(), xs, gates.data(), lanes_);
            vDSP_vsmul(gates.data(), 1, &half, gates.data(), 1, 2 * n);
            vDSP_vsmul(gates.data() + 3 * n, 1, &half, gates.data() + 3 * n, 1, n);
            const int count = 4 * n;
            vvtanhf(gates.data(), gates.data(), &count);
            for (int j = 0; j < n; ++j) {
                const float in = half * gates[size_t(j)] + half, forget = half * gates[size_t(n + j)] + half;
                c[j] = forget * c[j] + in * gates[size_t(2 * n + j)];
            }
            vvtanhf(squashed.data(), c, &n);
            for (int j = 0; j < n; ++j)
                h[j] = (half * gates[size_t(3 * n + j)] + half) * squashed[size_t(j)];
            input = h;
        }
        const float xs = quantize_vec(input, qxh.data(), n);
        affine8(d.pred, qxh.data(), xs, pred, 1);
    }

    struct Token {
        int id, end_frame;
        float prob;
    };

    // Greedy TDT decoding as ParakeetTDT.decode_greedy over enc [t][joint_dim], recording frame end and softmax prob.
    std::vector<Token> decode(const float *enc, int t) const {
        const auto &d = m_.decoder;
        std::array<float, lstm_layers * pred_dim> h{}, c{};
        std::array<float, pred_dim> embed_row{}; // the start symbol embeds to zeros
        std::array<float, joint_dim> pred, hidden;
        std::array<int8_t, joint_dim> qhidden;
        std::array<float, outputs> logits;
        bool stale = true; // pred is behind the last emitted token
        std::vector<Token> tokens;
        for (int step = 0, symbols = 0; step < t;) {
            if (stale)
                predict(embed_row.data(), h.data(), c.data(), pred.data());
            stale = false;
            constexpr float zero = 0;
            vDSP_vadd(enc + size_t(step) * joint_dim, 1, pred.data(), 1, hidden.data(), 1, joint_dim);
            vDSP_vthres(hidden.data(), 1, &zero, hidden.data(), 1, joint_dim);
            const float hs = quantize_vec(hidden.data(), qhidden.data(), joint_dim);
            affine8(d.out, qhidden.data(), hs, logits.data(), lanes_);
            float best = 0;
            vDSP_Length id_at = 0;
            vDSP_maxvi(logits.data(), 1, &best, &id_at, vocab + 1);
            const int id = int(id_at);
            const int skip = durations[size_t(std::max_element(logits.begin() + vocab + 1, logits.end()) -
                                             (logits.begin() + vocab + 1))];
            if (id != blank) {
                // Exact softmax probability of the winning token (logits > 12 below best contribute < 6e-6).
                float sum_exp = 0.f;
                const float cutoff = best - 12.f;
                for (int i = 0; i <= vocab; ++i)
                    if (logits[size_t(i)] > cutoff)
                        sum_exp += std::exp(logits[size_t(i)] - best);
                tokens.push_back({id, step + std::max(skip, 1), 1.f / std::max(sum_exp, 1.f)});
                const float16_t *src = d.embed.data() + size_t(id) * pred_dim;
                for (size_t i = 0; i < pred_dim; i += 4)
                    vst1q_f32(embed_row.data() + i, vcvt_f32_f16(vld1_f16(src + i)));
                stale = true;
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
        return tokens;
    }

    // SentencePiece pieces with U+2581 as a space and <0xNN> byte fallbacks; a space before . ! ? is dropped (NeMo).
    // Groups pieces into words carrying end timestamp (80 ms/frame = 1280 samples) and geometric-mean token confidence.
    std::vector<Word> detokenize_words(const std::vector<Token> &tokens) const {
        constexpr size_t frame_samples = size_t(hop) * 8; // 1280 samples (80 ms) per encoder frame
        const auto hex = [](char c) -> int {
            if (c >= '0' && c <= '9')
                return c - '0';
            if (c >= 'A' && c <= 'F')
                return 10 + (c - 'A');
            if (c >= 'a' && c <= 'f')
                return 10 + (c - 'a');
            return -1;
        };
        const auto is_space = [](char c) {
            return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
        };
        std::vector<Word> words;
        std::string cur;
        size_t cur_end = 0;
        double cur_logp = 0.0;
        int cur_n = 0;
        const auto flush_word = [&] {
            if (cur.empty())
                return;
            const float conf = cur_n ? float(std::exp(cur_logp / double(cur_n))) : 1.f;
            words.push_back({std::move(cur), cur_end, std::clamp(conf, 0.f, 1.f)});
            cur.clear();
            cur_end = 0;
            cur_logp = 0.0;
            cur_n = 0;
        };
        for (const auto &tok : tokens) {
            const std::string &raw = m_.pieces[size_t(tok.id)];
            std::string cleaned;
            if (raw.size() == 6 && raw.rfind("<0x", 0) == 0 && raw[5] == '>') {
                const int hi = hex(raw[3]), lo = hex(raw[4]);
                if (hi >= 0 && lo >= 0)
                    cleaned += static_cast<char>((hi << 4) | lo);
            }
            if (cleaned.empty()) {
                std::string piece;
                for (size_t at = 0; at < raw.size();) {
                    if (raw.compare(at, 3, "\xE2\x96\x81") == 0) {
                        piece += ' ';
                        at += 3;
                    } else {
                        piece += raw[at++];
                    }
                }
                for (size_t i = 0; i < piece.size(); ++i) {
                    if (is_space(piece[i]) && i + 1 < piece.size() &&
                        (piece[i + 1] == '.' || piece[i + 1] == '!' || piece[i + 1] == '?'))
                        continue;
                    cleaned += piece[i];
                }
            }
            const size_t end_sample = size_t(tok.end_frame) * frame_samples;
            const double logp = std::log(double(std::max(tok.prob, 1e-6f)));
            bool counted = false;
            for (const char c : cleaned) {
                if (is_space(c)) {
                    flush_word();
                    counted = false;
                } else {
                    cur += c;
                    cur_end = end_sample;
                    if (!counted) {
                        cur_logp += logp;
                        ++cur_n;
                        counted = true;
                    }
                }
            }
        }
        flush_word();
        return words;
    }

  protected:
    std::vector<Word> transcribe_words(const float *samples, size_t n, Language) override {
        // Reflect padding needs more than n_fft / 2 samples; 32 ms holds no word.
        if (n < size_t(n_fft))
            return {};
        const auto t0 = Clock::now();
        const auto mel = features(samples, int(n));
        const auto t1 = Clock::now();
        // mel and joint.enc ride in the encoder's graph, so the GPU runs one continuous stream with a single sync.
        // frontend_ms reflects CPU pre-emphasis/padding; GPU FFT + mel norm are included in encoder_ms.
        const auto enc = mx::astype(m_.joint_enc(mx::reshape(encode(mel), {-1, d_model})), mx::float32);
        mx::eval(enc);
        float finite_check = 0;
        vDSP_sve(enc.data<float>(), 1, &finite_check, size_t(enc.size()));
        if (!std::isfinite(finite_check))
            throw std::runtime_error("non-finite encoder output");
        const auto t2 = Clock::now();
        auto words = detokenize_words(decode(enc.data<float>(), enc.shape(0)));
        timing_.frontend_ms += ms_between(t0, t1);
        timing_.encoder_ms += ms_between(t1, t2);
        timing_.decoder_ms += ms_between(t2, Clock::now());
        return words;
    }

    std::string transcribe(const float *samples, size_t n, Language language) override {
        const auto words = transcribe_words(samples, n, language);
        std::string text;
        for (const auto &w : words) {
            if (!text.empty())
                text += ' ';
            text += w.text;
        }
        return text;
    }

  public:
    // Pre-compiles Metal shaders on a short and medium zero clip so the very first dictation runs warm (~20 ms).
    Parakeet(const std::string &dir, Precision precision)
        : m_(load(dir, precision)), lanes_(pick_decoder_lanes()), silu_fn_(make_silu()), glu_fn_(make_glu()),
          dw_act_fn_(make_dw_act()), q_uv_fn_(make_q_uv()), sub_relu_fn_(make_sub_relu()),
          mel_norm_fn_(make_mel_norm()) {
        for (const int warmup_samples : {16000, 16 * 16000}) {
            const std::vector<float> zeros(size_t(warmup_samples), 0.f);
            const auto enc = mx::astype(m_.joint_enc(mx::reshape(encode(features(zeros.data(), warmup_samples)),
                                                                 {-1, d_model})),
                                        mx::float32);
            mx::eval(enc);
        }
        mx::clear_cache();
    }

    const char *encoder_device() const override { return "GPU"; }
};
} // namespace

std::unique_ptr<Transcriber> make_parakeet_transcriber(const std::string &model_dir, Precision precision) {
    return std::make_unique<Parakeet>(model_dir, precision);
}
} // namespace dictate
