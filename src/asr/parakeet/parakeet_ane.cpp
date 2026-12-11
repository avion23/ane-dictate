#include "asr/parakeet/parakeet_ane.hpp"

#include "ane/fp16.hpp"
#include "ane/mil_blob.hpp"
#include "ane/mil_ir.hpp"
#include "asr/parakeet/common.hpp"

#include <Accelerate/Accelerate.h>
#include <ane/ane.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace dictate {
namespace {
using namespace parakeet;

struct LayerRefs {
    uint64_t ff1_norm_w, ff1_norm_b;
    uint64_t att_norm_w, att_norm_b;
    uint64_t conv_norm_w, conv_norm_b;
    uint64_t ff2_norm_w, ff2_norm_b;
    uint64_t out_norm_w, out_norm_b;

    MilBlob::WeightRef ff1_up, ff1_down;
    MilBlob::WeightRef qkv, att_out;
    MilBlob::WeightRef pw1, pw2;
    MilBlob::WeightRef ff2_up, ff2_down;

    uint64_t pos_bias_u, pos_bias_v;
    uint64_t pos_small, pos_large; // linear_pos(positions) per bucket: [1, heads, head_dim, 2*T - 1]
    uint64_t dw_w, dw_b;
    uint64_t dw_scale = 0; // optional [1, d_model, 1, 1] post-conv multiplier when high-BN channels are pre-scaled
};

struct ProgramRefs {
    std::vector<LayerRefs> layers;
    MilBlob::WeightRef joint_enc_w;
    uint64_t joint_enc_b = 0;
    uint64_t zero_small = 0; // [1, heads, bucket_small, 1]
    uint64_t zero_large = 0; // [1, heads, bucket_large, 1]
};

std::string build_conformer_func(const std::string &func_name, int t, const ProgramRefs &refs,
                                 uint64_t LayerRefs::*pos, uint64_t zero_off, bool fast_ane,
                                 LnGuard ln_guard) {
    static_assert(head_dim == 128, "ac attention scale literal assumes head_dim == 128");
    MilFunc ir(fast_ane);
    const std::string sh_x = MilFunc::shape4(1, d_model, 1, t);
    const std::string sh_ff = MilFunc::shape4(1, ff_dim, 1, t);
    const std::string sh_hdt = MilFunc::shape4(1, heads, head_dim, t);
    const std::string sh_htt = MilFunc::shape4(1, heads, t, t);
    const int pos_len = 2 * t - 1;
    const std::string sh_pos_bd = MilFunc::shape4(1, heads, t, pos_len);

    const std::string zero_col = ir.const_f16(MilFunc::shape4(1, heads, t, 1), zero_off, "zcol");

    std::string x = "x";
    for (int i = 0; i < layers; ++i) {
        const auto &L = refs.layers[size_t(i)];
        const bool guarded = ln_is_guarded(ln_guard, i);

        // 1. FF1 (Macaron 0.5 folded into ff1_down)
        {
            std::string h = ir.layer_norm(x, d_model, t, L.ff1_norm_w, L.ff1_norm_b, guarded);
            h = ir.conv1x1(h, ff_dim, d_model, t, L.ff1_up);
            h = ir.silu_op(sh_ff, h);
            h = ir.conv1x1(h, d_model, ff_dim, t, L.ff1_down);
            x = ir.add(sh_x, x, h);
        }

        // 2. Relative-Position Multi-Head Attention (zero transpose ops: [1, H, D, T] native matmul!)
        {
            const std::string h = ir.layer_norm(x, d_model, t, L.att_norm_w, L.att_norm_b, guarded);
            const std::string qkv = ir.conv1x1(h, 3 * d_model, d_model, t, L.qkv);
            const std::string q = ir.reshape4(ir.slice4(qkv, {0, 0, 0, 0}, {1, d_model, 1, t}), 1, heads, head_dim, t);
            const std::string k =
                ir.reshape4(ir.slice4(qkv, {0, d_model, 0, 0}, {1, 2 * d_model, 1, t}), 1, heads, head_dim, t);
            const std::string v =
                ir.reshape4(ir.slice4(qkv, {0, 2 * d_model, 0, 0}, {1, 3 * d_model, 1, t}), 1, heads, head_dim, t);

            const std::string bias_u = ir.const_f16(MilFunc::shape4(1, heads, head_dim, 1), L.pos_bias_u, "bu");
            const std::string bias_v = ir.const_f16(MilFunc::shape4(1, heads, head_dim, 1), L.pos_bias_v, "bv");
            const std::string q_u = ir.add(sh_hdt, q, bias_u);
            const std::string q_v = ir.add(sh_hdt, q, bias_v);

            // ac = (q_u^T @ k) * (1 / sqrt(head_dim)) -> [1, H, T, T]
            const std::string ac_raw = ir.matmul(sh_htt, q_u, k, true, false);
            const std::string ac = ir.mul_scalar(sh_htt, ac_raw, "0.0883883476");

            // p = linear_pos(positions) [1, H, D, 2T-1], pre-folded at load and pre-scaled by 1/sqrt(head_dim)
            const std::string p = ir.const_f16(MilFunc::shape4(1, heads, head_dim, pos_len), L.*pos, "pos");
            const std::string bd_full = ir.matmul(sh_pos_bd, q_v, p, true, false);

            // Rel-shift: (i, j) picks column j + (T - 1) - i from bd_full
            const std::string bd_pad = ir.concat4(MilFunc::shape4(1, heads, t, 2 * t), zero_col, bd_full, 3);
            const std::string bd_r1 = ir.reshape4(bd_pad, 1, heads, 2 * t, t);
            const std::string bd_s1 = ir.slice4(bd_r1, {0, 0, 1, 0}, {1, heads, 2 * t, t});
            const std::string bd_r2 = ir.reshape4(bd_s1, 1, heads, t, pos_len);
            const std::string bd = ir.slice4(bd_r2, {0, 0, 0, 0}, {1, heads, t, t});

            const std::string scores = ir.add(sh_htt, ir.add(sh_htt, ac, bd), "attn_mask");
            const std::string probs = ir.softmax(sh_htt, scores, 3);
            // o [1, H, D, T] = v [1, H, D, T] @ probs^T [1, H, T, T]
            const std::string o = ir.matmul(sh_hdt, v, probs, false, true);
            const std::string o_flat = ir.reshape4(o, 1, d_model, 1, t);
            const std::string out = ir.conv1x1(o_flat, d_model, d_model, t, L.att_out);
            x = ir.add(sh_x, x, out);
        }

        // 3. Conformer Convolution Module
        {
            const std::string h = ir.layer_norm(x, d_model, t, L.conv_norm_w, L.conv_norm_b, guarded);
            const std::string pw1 = ir.conv1x1(h, 2 * d_model, d_model, t, L.pw1);
            const std::string a = ir.slice4(pw1, {0, 0, 0, 0}, {1, d_model, 1, t});
            const std::string b = ir.slice4(pw1, {0, d_model, 0, 0}, {1, 2 * d_model, 1, t});
            const std::string g = ir.mul(sh_x, a, ir.sigmoid_op(sh_x, b));
            const std::string g_masked = ir.mul(sh_x, g, "valid_mask");
            const std::string z = ir.dw_conv(g_masked, d_model, t, kernel, L.dw_w, L.dw_b, L.dw_scale);
            const std::string z_act = ir.silu_op(sh_x, z);
            const std::string out = ir.conv1x1(z_act, d_model, d_model, t, L.pw2);
            x = ir.add(sh_x, x, out);
        }

        // 4. FF2 (Macaron 0.5 folded into ff2_down)
        {
            std::string h = ir.layer_norm(x, d_model, t, L.ff2_norm_w, L.ff2_norm_b, guarded);
            h = ir.conv1x1(h, ff_dim, d_model, t, L.ff2_up);
            h = ir.silu_op(sh_ff, h);
            h = ir.conv1x1(h, d_model, ff_dim, t, L.ff2_down);
            x = ir.add(sh_x, x, h);
        }

        // 5. Out norm
        x = ir.layer_norm(x, d_model, t, L.out_norm_w, L.out_norm_b, guarded);
    }

    // Joint encoder projection inside ANE: [1, 1024, 1, T] -> [1, 640, 1, T]
    const std::string je_b = ir.const_f16("[" + std::to_string(joint_dim) + "]", refs.joint_enc_b, "jeb");
    const std::string enc = ir.conv1x1(x, joint_dim, d_model, t, refs.joint_enc_w, je_b);

    const std::string params = "tensor<fp16, " + sh_x + "> x, tensor<fp16, " + MilFunc::shape4(1, 1, 1, t) +
                               "> attn_mask, tensor<fp16, " + MilFunc::shape4(1, 1, 1, t) + "> valid_mask";
    return ir.finish(func_name, params, enc);
}

LayerRefs pack_layer(SafetensorsFile &st, MilBlob &blob, int layer_idx, const std::vector<float> &pos_small, const std::vector<float> &pos_large,
                     std::vector<float> &proj_scratch) {
    const std::string p = "encoder.layers." + std::to_string(layer_idx) + ".";
    LayerRefs L{};

    const auto add_norm = [&](const std::string &name, uint64_t &w_off, uint64_t &b_off) {
        const auto w = st.take_f32(name + ".weight", {d_model});
        const auto b = st.take_f32(name + ".bias", {d_model});
        w_off = blob.add_f16(w.data(), w.size());
        b_off = blob.add_f16(b.data(), b.size());
    };
    add_norm(p + "norm_feed_forward1", L.ff1_norm_w, L.ff1_norm_b);
    add_norm(p + "norm_self_att", L.att_norm_w, L.att_norm_b);
    add_norm(p + "norm_conv", L.conv_norm_w, L.conv_norm_b);
    add_norm(p + "norm_feed_forward2", L.ff2_norm_w, L.ff2_norm_b);
    add_norm(p + "norm_out", L.out_norm_w, L.out_norm_b);

    {
        const auto w = st.take_f32(p + "feed_forward1.linear1.weight", {ff_dim, d_model});
        L.ff1_up = blob.add_linear(w.data(), ff_dim, d_model, true);
    }
    {
        const auto w = st.take_f32(p + "feed_forward1.linear2.weight", {d_model, ff_dim});
        L.ff1_down = blob.add_linear(w.data(), d_model, ff_dim, true, 0.5f);
    }
    {
        auto q = st.take_f32(p + "self_attn.linear_q.weight", {d_model, d_model});
        const auto k = st.take_f32(p + "self_attn.linear_k.weight", {d_model, d_model});
        const auto v = st.take_f32(p + "self_attn.linear_v.weight", {d_model, d_model});
        q.reserve(3 * size_t(d_model) * size_t(d_model));
        q.insert(q.end(), k.begin(), k.end());
        q.insert(q.end(), v.begin(), v.end());
        L.qkv = blob.add_linear(q.data(), 3 * d_model, d_model, true);
    }
    {
        const auto w = st.take_f32(p + "self_attn.linear_out.weight", {d_model, d_model});
        // Keep L0.att_out in FP16 so un-normed attention outputs on 0 dBFS impulses cannot hit the M2
        // pre-scale INT8 accumulator cliff (q*x up to 42,740 >= 32,768 before *s).
        L.att_out = blob.add_linear(w.data(), d_model, d_model, layer_idx != 0);
    }
    {
        // The positions are constants, so their projection is too: fold it here in FP32 rather than run a
        // 1024x1024 conv over 2T-1 positions in every layer of every ANE evaluation.
        const auto w = st.take_f32(p + "self_attn.linear_pos.weight", {d_model, d_model});
        const auto project = [&](const std::vector<float> &pos, int t) {
            const int len = 2 * t - 1;
            proj_scratch.resize(size_t(d_model) * size_t(len));
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, d_model, len, d_model, 1.f, w.data(), d_model,
                        pos.data(), len, 0.f, proj_scratch.data(), len);
            return blob.add_f16(proj_scratch.data(), proj_scratch.size());
        };
        L.pos_small = project(pos_small, bucket_small);
        L.pos_large = project(pos_large, bucket_large);
    }
    {
        const auto u = st.take_f32(p + "self_attn.pos_bias_u", {heads, head_dim});
        const auto v = st.take_f32(p + "self_attn.pos_bias_v", {heads, head_dim});
        L.pos_bias_u = blob.add_f16(u.data(), u.size());
        L.pos_bias_v = blob.add_f16(v.data(), v.size());
    }
    {
        const auto w = st.take_f32(p + "conv.pointwise_conv1.weight", {2 * d_model, 1, d_model});
        L.pw1 = blob.add_linear(w.data(), 2 * d_model, d_model, true);
    }
    {
        const auto w = st.take_f32(p + "conv.pointwise_conv2.weight", {d_model, 1, d_model});
        // Keep early pw2 (L0..L2) in FP16 so SiLU(dw_conv) spikes cannot approach the M2 Q8 pre-scale cliff
        // (L1=20.8k, L2=30.7k vs FP16 <= 1.5k).
        L.pw2 = blob.add_linear(w.data(), d_model, d_model, layer_idx > 2);
    }
    {
        // Fold BatchNorm (eps 1e-5) into depthwise conv: w' = w * scale, b' = beta - mean * scale.
        // Pre-scale channels with L1(w') > 128 (e.g. L1 283x and L22 660.3x BN scales) by 1/8 inside the
        // accumulator and restore * 8 after conv so M2 fixed-point running sums stay well below 32,768.
        const auto gamma = st.take_f32(p + "conv.batch_norm.weight", {d_model});
        const auto beta = st.take_f32(p + "conv.batch_norm.bias", {d_model});
        const auto mean = st.take_f32(p + "conv.batch_norm.running_mean", {d_model});
        const auto var = st.take_f32(p + "conv.batch_norm.running_var", {d_model});
        auto dw = st.take_f32(p + "conv.depthwise_conv.weight", {d_model, kernel, 1});
        std::vector<float> db(static_cast<size_t>(d_model));
        std::vector<float> dw_post_scale(static_cast<size_t>(d_model), 1.f);
        bool has_scaled_ch = false;
        for (int c = 0; c < d_model; ++c) {
            const float s = gamma[size_t(c)] / std::sqrt(var[size_t(c)] + 1e-5f);
            db[size_t(c)] = beta[size_t(c)] - mean[size_t(c)] * s;
            float l1 = 0.f;
            for (int k_i = 0; k_i < kernel; ++k_i) {
                const float wv = dw[size_t(c) * kernel + size_t(k_i)] * s;
                dw[size_t(c) * kernel + size_t(k_i)] = wv;
                l1 += std::fabs(wv);
            }
            if (l1 > 128.f) {
                db[size_t(c)] *= 0.125f;
                for (int k_i = 0; k_i < kernel; ++k_i)
                    dw[size_t(c) * kernel + size_t(k_i)] *= 0.125f;
                dw_post_scale[size_t(c)] = 8.f;
                has_scaled_ch = true;
            }
        }
        L.dw_w = blob.add_f16(dw.data(), dw.size());
        L.dw_b = blob.add_f16(db.data(), db.size());
        L.dw_scale = has_scaled_ch ? blob.add_f16(dw_post_scale.data(), dw_post_scale.size()) : 0;
    }
    {
        const auto w = st.take_f32(p + "feed_forward2.linear1.weight", {ff_dim, d_model});
        L.ff2_up = blob.add_linear(w.data(), ff_dim, d_model, true);
    }
    {
        const auto w = st.take_f32(p + "feed_forward2.linear2.weight", {d_model, ff_dim});
        L.ff2_down = blob.add_linear(w.data(), d_model, ff_dim, true, 0.5f);
    }
    return L;
}

// One compiled procedure with inputs of its own, which persist between evaluations: what they hold is tracked here so
// a call rewrites only what changed.
struct Bucket {
    size_t proc = 0;
    size_t in_x = 0, in_attn = 0, in_valid = 0, out_enc = 0;
    int t = 0;
    std::vector<uint16_t> x_f16; // staging for in_x: planar IEEE binary16 [d_model][t], zero from last_x_valid_t on
    int last_x_valid_t = 0;
    int last_mask_t = -1; // valid_t both mask inputs are written for; -1: not written yet
};

struct LoadedAne {
    MelFrontend mel;
    Subsampling sub;
    ane::session session;
    std::array<Bucket, 2> buckets;
    TdtDecoder decoder;
    std::vector<std::string> pieces;
};

Bucket inspect_bucket(ane::session &s, const char *name, int expected_t) {
    const size_t proc = s.procedure_index(name);
    s.select_procedure(proc);
    const size_t in_x = s.tensor_index(ANE_INPUT, "x");
    const size_t in_attn = s.tensor_index(ANE_INPUT, "attn_mask");
    const size_t in_valid = s.tensor_index(ANE_INPUT, "valid_mask");
    if (s.count(ANE_OUTPUT) != 1)
        throw std::runtime_error("parakeet-ane: expected 1 output tensor");
    const size_t out_enc = 0;
    const auto &tx = s.info(ANE_INPUT, in_x);
    const auto &ta = s.info(ANE_INPUT, in_attn);
    const auto &tv = s.info(ANE_INPUT, in_valid);
    const auto &to = s.info(ANE_OUTPUT, out_enc);
    if (tx.dtype != ANE_FP16 || ta.dtype != ANE_FP16 || tv.dtype != ANE_FP16 || to.dtype != ANE_FP16 ||
        tx.channels != size_t(d_model) || tx.height != 1 || tx.width != size_t(expected_t) ||
        to.channels != size_t(joint_dim) || to.height != 1 || to.width != size_t(expected_t))
        throw std::runtime_error("parakeet-ane: unexpected compiled IOSurface layout");
    return {proc, in_x, in_attn, in_valid, out_enc, expected_t,
            std::vector<uint16_t>(size_t(d_model) * size_t(expected_t), 0u), 0, -1};
}

LoadedAne load_ane(const std::string &dir, Precision precision) {
    if (precision != Precision::q8)
        throw std::invalid_argument("the parakeet-ane backend supports only q8 precision");

    SafetensorsFile st(dir + "/model.safetensors");
    Subsampling sub = load_subsampling(st);

    // Reserve MILBlob size upfront (~620 MiB for mixed q8/outlier-fp16) to avoid reallocs.
    MilBlob blob(660ULL << 20);
    ProgramRefs refs{};
    refs.layers.resize(size_t(layers));
    const auto pos_small = planar_positions(bucket_small), pos_large = planar_positions(bucket_large);
    std::vector<float> proj_scratch;

    for (int i = 0; i < layers; ++i)
        refs.layers[size_t(i)] = pack_layer(st, blob, i, pos_small, pos_large, proj_scratch);

    {
        const auto w = st.take_f32("joint.enc.weight", {joint_dim, d_model});
        const auto b = st.take_f32("joint.enc.bias", {joint_dim});
        refs.joint_enc_w = blob.add_linear(w.data(), joint_dim, d_model, true);
        refs.joint_enc_b = blob.add_f16(b.data(), b.size());
    }

    TdtDecoder decoder = load_tdt_decoder(st);
    st.check_consumed();

    // Zero padding columns of the relative shift for both bucket procedures.
    const std::vector<float> z_s(size_t(heads) * size_t(bucket_small), 0.f);
    const std::vector<float> z_l(size_t(heads) * size_t(bucket_large), 0.f);
    refs.zero_small = blob.add_f16(z_s.data(), z_s.size());
    refs.zero_large = blob.add_f16(z_l.data(), z_l.size());

    const bool fast_ane = fast_ane_enabled();
    const LnGuard ln_guard = ln_guard_from_env();
    std::string mil = "program(1.3)\n{\n";
    mil += build_conformer_func("main", bucket_large, refs, &LayerRefs::pos_large, refs.zero_large, fast_ane, ln_guard);
    mil += build_conformer_func("t32", bucket_small, refs, &LayerRefs::pos_small, refs.zero_small, fast_ane, ln_guard);
    mil += "}\n";

    const ane_weight weight{"weight.bin", blob.data(), blob.size()};
    ane::session session(ane_program{mil.data(), mil.size(), &weight, 1});

    std::array<Bucket, 2> buckets{
        inspect_bucket(session, "t32", bucket_small),
        inspect_bucket(session, "main", bucket_large),
    };
    session.select_procedure(buckets[1].proc);

    return LoadedAne{
        MelFrontend{},
        std::move(sub),
        std::move(session),
        std::move(buckets),
        std::move(decoder),
        read_pieces(dir + "/tokenizer.vocab"),
    };
}

class ParakeetAne final : public ParakeetBackend {
    MelFrontend mel_;
    Subsampling sub_;
    ane::session session_;
    std::array<Bucket, 2> buckets_;
    // Reusable staging buffers sized to bucket_large so encode_piece() does zero large allocations in the hot path.
    MelScratch mel_scratch_;
    Subsampling::Scratch sub_scratch_;
    std::vector<uint16_t> mask_f16_;
    std::vector<uint16_t> enc_planar_f16_;
    std::vector<float> enc_row_;

    explicit ParakeetAne(LoadedAne &&loaded)
        : ParakeetBackend(std::move(loaded.decoder), std::move(loaded.pieces)), mel_(std::move(loaded.mel)),
          sub_(std::move(loaded.sub)), session_(std::move(loaded.session)), buckets_(std::move(loaded.buckets)),
          mask_f16_(size_t(bucket_large), 0u), enc_planar_f16_(size_t(joint_dim) * size_t(bucket_large), 0u),
          enc_row_(size_t(bucket_large) * size_t(joint_dim), 0.f) {}

  protected:
    size_t max_chunk_samples() const override { return ane_max_chunk_samples; }

    int encode_piece(const float *samples, size_t n, const float *&enc_out) override {
        if (n < size_t(n_fft))
            return 0;
        const auto t0 = Clock::now();
        int mel_frames = 0;
        const auto &mel = mel_.compute(samples, int(n), mel_frames, mel_scratch_);
        int valid_t = 0;
        const auto &planar_x = sub_.run(mel.data(), mel_frames, sub_scratch_, valid_t);
        const auto t1 = Clock::now();
        if (valid_t <= 0)
            return 0;
        if (valid_t > bucket_large)
            throw std::runtime_error("parakeet-ane: chunk exceeded bucket capacity");

        Bucket &b = valid_t <= bucket_small ? buckets_[0] : buckets_[1];
        const size_t cap = size_t(b.t), valid = size_t(valid_t);

        // Pack planar [d_model][valid_t] into zero-padded binary16 [d_model][cap] via NEON before IOSurfaceLock,
        // rejecting any non-finite or FP16-overflowing subsampling output at ingress.
        const int dirty_end = std::max(valid_t, b.last_x_valid_t);
        const size_t stale = size_t(dirty_end) - valid;
        // If to_f16_bits throws mid-loop, rows < c already wrote up to valid_t; restore last_x_valid_t to
        // max(valid_t, previous last_x_valid_t) so the zero-from-last_x_valid_t invariant holds on every row.
        struct PaddingWatermarkGuard {
            int &watermark;
            int dirty;
            bool committed = false;
            ~PaddingWatermarkGuard() {
                if (!committed)
                    watermark = dirty;
            }
        } pad_guard{b.last_x_valid_t, dirty_end};
        for (size_t c = 0; c < size_t(d_model); ++c) {
            uint16_t *row = b.x_f16.data() + c * cap;
            if (!to_f16_bits(planar_x.data() + c * valid, row, valid))
                throw std::runtime_error("parakeet-ane: subsampling output exceeded FP16 range");
            std::fill_n(row + valid, stale, uint16_t(0));
        }
        b.last_x_valid_t = valid_t;
        pad_guard.committed = true;

        session_.select_procedure(b.proc);
        session_.write_f16(b.in_x, b.x_f16.data(), size_t(d_model) * cap);
        if (valid_t != b.last_mask_t) {
            constexpr uint16_t f16_zero = 0x0000u;
            constexpr uint16_t f16_one = 0x3C00u;      // +1.0 in IEEE binary16
            constexpr uint16_t f16_neg_1e4 = 0xE0E2u;  // -10000.0 in IEEE binary16
            b.last_mask_t = -1;
            mask_f16_.assign(cap, f16_neg_1e4);
            std::fill_n(mask_f16_.begin(), valid, f16_zero);
            session_.write_f16(b.in_attn, mask_f16_.data(), cap);
            mask_f16_.assign(cap, f16_zero);
            std::fill_n(mask_f16_.begin(), valid, f16_one);
            session_.write_f16(b.in_valid, mask_f16_.data(), cap);
            b.last_mask_t = valid_t;
        }
        session_.evaluate();
        session_.read_f16(b.out_enc, enc_planar_f16_.data(), size_t(joint_dim) * cap);

        // Extract valid_t frames, widen binary16 -> float32, and transpose [joint_dim][cap] -> [valid_t][joint_dim].
        enc_row_.resize(valid * size_t(joint_dim));
        if (!transpose_planar_f16_bits_to_row_checked(enc_planar_f16_.data(), cap, size_t(joint_dim), valid,
                                                      enc_row_.data()))
            throw std::runtime_error("non-finite ANE encoder output");

        timing_.frontend_ms += ms_between(t0, t1);
        timing_.encoder_ms += ms_since(t1);
        timing_.valid_frames += valid;
        timing_.bucket_frames += cap;
        enc_out = enc_row_.data();
        return valid_t;
    }

  public:
    ParakeetAne(const std::string &dir, Precision precision) : ParakeetAne(load_ane(dir, precision)) {}

    const char *encoder_device() const override { return "ANE"; }
};

} // namespace

std::unique_ptr<Transcriber> make_parakeet_ane_transcriber(const std::string &model_dir, Precision precision) {
    return std::make_unique<ParakeetAne>(model_dir, precision);
}
} // namespace dictate
