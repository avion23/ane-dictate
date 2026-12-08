#include "asr/parakeet/parakeet_mlx.hpp"

#include "asr/int8_gemv.hpp"
#include "asr/parakeet/common.hpp"

#include <mlx/mlx.h>

#include <arm_neon.h>
#include <cmath>
#include <cstdint>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace dictate {
namespace {
namespace mx = mlx::core;
using namespace parakeet;

constexpr int group_size = 64;
constexpr auto compute = mx::float16;
constexpr size_t cache_limit = 64ULL << 20;

// MLX >= 0.30 added `int window_size` before `mask_mode`; older bottles omit it.
template <class Q, class K, class V, class M>
mx::array sdpa(const Q &q, const K &k, const V &v, float scale, const M &mask) {
    if constexpr (requires { mx::fast::scaled_dot_product_attention(q, k, v, scale, -1, "array", mask); })
        return mx::fast::scaled_dot_product_attention(q, k, v, scale, -1, "array", mask);
    else
        return mx::fast::scaled_dot_product_attention(q, k, v, scale, "array", mask);
}

using Weights = std::unordered_map<std::string, mx::array>;

int bits_of(Precision precision) {
    switch (precision) {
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

// y = x W^T + b with W [out][in] affine-quantized along `in` to `bits` bits.
class Linear {
    mx::array w_;
    std::optional<mx::array> scales_, biases_, bias_;
    int bits_;

  public:
    Linear(mx::array w, std::optional<mx::array> bias, int bits) : w_(mx::astype(std::move(w), compute)), bits_(bits) {
        auto q = mx::quantize(w_, group_size, bits_);
        w_ = q[0];
        scales_ = q[1];
        biases_ = q[2];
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
        auto y = mx::quantized_matmul(x, w_, *scales_, biases_, true, group_size, bits_);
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

using simd::Matrix8;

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

struct Model {
    mx::array filterbank, window, pos_table; // pos_table: [1][2*max_pos_t-1][d_model], pre-scaled by 1/sqrt(head_dim)
    std::vector<mx::array> sub_weight, sub_bias; // pre_encode.conv.{0,2,3,5,6}
    Linear sub_out;
    std::vector<Layer> layers;
    Linear joint_enc;
};

struct Loaded {
    Model model;
    TdtDecoder decoder;
    std::vector<std::string> pieces;
};

mx::array build_positions(int t) {
    const auto table_f32 = relative_positions(t);
    auto table = mx::astype(mx::array(table_f32.data(), {1, 2 * t - 1, d_model}, mx::float32), compute);
    mx::eval(table);
    return table;
}

Loaded load(const std::string &dir, Precision precision) {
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
    auto sub_out = linear("encoder.pre_encode.out", d_model, sub_channels * sub_freq, true, 8);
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

    TdtDecoder decoder;
    decoder.embed = halves(w.take("decoder.prediction.embed.weight", {vocab + 1, pred_dim}));
    for (int i = 0; i < lstm_layers; ++i) {
        const auto p = "decoder.prediction.dec_rnn.lstm." + std::to_string(i) + ".";
        decoder.wx[size_t(i)] = quantize_rows(w.take(p + "Wx", {4 * pred_dim, pred_dim}),
                                              w.take(p + "bias", {4 * pred_dim}));
        decoder.wh[size_t(i)] = quantize_rows(w.take(p + "Wh", {4 * pred_dim, pred_dim}),
                                              mx::zeros({4 * pred_dim}, mx::float32));
        decoder.wh[size_t(i)].bias.clear();
    }
    auto joint_enc = linear("joint.enc", joint_dim, d_model, true, bits);
    batch.clear();
    joint_enc.collect(batch);
    mx::eval(batch);
    {
        auto pw = mx::contiguous(w.take("joint.pred.weight", {joint_dim, pred_dim}));
        auto pb = mx::contiguous(w.take("joint.pred.bias", {joint_dim}));
        mx::eval({pw, pb});
        decoder.pred_w.assign(pw.data<float>(), pw.data<float>() + pw.size());
        decoder.pred_b.assign(pb.data<float>(), pb.data<float>() + pb.size());
    }
    {
        auto ow = w.take("joint.joint_net.2.weight", {outputs, joint_dim});
        auto ob = w.take("joint.joint_net.2.bias", {outputs});
        auto vw = mx::slice(ow, {0, 0}, {vocab + 1, joint_dim});
        auto vb = mx::slice(ob, {0}, {vocab + 1});
        decoder.out = quantize_rows(vw, vb);
        auto dw = mx::contiguous(mx::slice(ow, {vocab + 1, 0}, {outputs, joint_dim}));
        auto db = mx::contiguous(mx::slice(ob, {vocab + 1}, {outputs}));
        mx::eval({dw, db});
        decoder.dur_w.assign(dw.data<float>(), dw.data<float>() + dw.size());
        std::copy_n(db.data<float>(), durations.size(), decoder.dur_b.data());
    }
    w.check_consumed();
    mx::set_cache_limit(cache_limit);
    const auto bank = slaney_filterbank();
    const auto win = hann_window();
    return Loaded{Model{mx::array(bank.data(), {mels, bins}, mx::float32),
                        mx::array(win.data(), {n_fft}, mx::float32),
                        build_positions(max_pos_t),
                        std::move(sub_weight),
                        std::move(sub_bias),
                        std::move(sub_out),
                        std::move(layers_list),
                        std::move(joint_enc)},
                  std::move(decoder),
                  read_pieces(dir + "/tokenizer.vocab")};
}

class ParakeetMlx final : public ParakeetBackend {
    Model m_;
    std::optional<mx::array> enc_; // the last piece's encoder output, which encode_piece() hands out a pointer into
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
                const auto mag = mx::square(mx::real(in[0])) + mx::square(mx::imag(in[0]));
                const auto mel = mx::log(mx::matmul(in[1], mx::transpose(mag)) + mx::array(log_guard));
                const auto mean = mx::mean(mel, 1, true), deviation = mx::std(mel, 1, true);
                return {mx::expand_dims(mx::transpose((mel - mean) / (deviation + mx::array(norm_eps))), 0)};
            },
            true);
    }

    mx::array silu(const mx::array &x) const { return silu_fn_({x})[0]; }

    // Normalized log-mel [1][frames][mels] in float32, as parakeet_mlx.audio.get_logmel.
    mx::array features(const float *samples, int n) const {
        int frames = 0;
        const auto padded = padded_signal(samples, n, frames);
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
        const auto o = sdpa(quv[0], k, v, scale, bd);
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

    // The warm-up runs before any piece does. Pre-compiles Metal shaders on a short and medium zero clip so the very
    // first dictation runs warm (~20 ms).
    explicit ParakeetMlx(Loaded &&loaded)
        : ParakeetBackend(std::move(loaded.decoder), std::move(loaded.pieces)), m_(std::move(loaded.model)),
          silu_fn_(make_silu()), glu_fn_(make_glu()), dw_act_fn_(make_dw_act()), q_uv_fn_(make_q_uv()),
          sub_relu_fn_(make_sub_relu()), mel_norm_fn_(make_mel_norm()) {
        for (const int warmup_samples : {16000, 16 * 16000}) {
            const std::vector<float> zeros(size_t(warmup_samples), 0.f);
            const auto enc = mx::astype(m_.joint_enc(mx::reshape(encode(features(zeros.data(), warmup_samples)),
                                                                 {-1, d_model})),
                                        mx::float32);
            mx::eval(enc);
        }
        mx::clear_cache();
    }

  protected:
    int encode_piece(const float *samples, size_t n, const float *&enc_out) override {
        // Reflect padding needs more than n_fft / 2 samples; 32 ms holds no word.
        if (n < size_t(n_fft))
            return 0;
        const auto t0 = Clock::now();
        const auto mel = features(samples, int(n));
        const auto t1 = Clock::now();
        // mel and joint.enc ride in the encoder's graph, so the GPU runs one continuous stream with a single sync.
        // frontend_ms reflects CPU pre-emphasis/padding; GPU FFT + mel norm are included in encoder_ms.
        enc_.emplace(mx::astype(m_.joint_enc(mx::reshape(encode(mel), {-1, d_model})), mx::float32));
        mx::eval(*enc_);
        if (!all_finite(enc_->data<float>(), size_t(enc_->size())))
            throw std::runtime_error("non-finite encoder output");
        timing_.frontend_ms += ms_between(t0, t1);
        timing_.encoder_ms += ms_since(t1);
        const int valid_t = int(enc_->shape(0));
        // Unpadded: the encoder runs at the length of the piece.
        timing_.valid_frames += size_t(valid_t);
        timing_.bucket_frames += size_t(valid_t);
        enc_out = enc_->data<float>();
        return valid_t;
    }

  public:
    ParakeetMlx(const std::string &dir, Precision precision) : ParakeetMlx(load(dir, precision)) {}

    const char *encoder_device() const override { return "GPU"; }
};
} // namespace

std::unique_ptr<Transcriber> make_parakeet_mlx_transcriber(const std::string &model_dir, Precision precision) {
    return std::make_unique<ParakeetMlx>(model_dir, precision);
}
} // namespace dictate
