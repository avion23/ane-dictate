#include "asr/parakeet/parakeet_ane.hpp"

#include "asr/int8_gemv.hpp"
#include "asr/parakeet/common.hpp"

#include <Accelerate/Accelerate.h>
#include <ane/ane.hpp>
#include <algorithm>
#include <arm_neon.h>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace dictate {
namespace {
using namespace parakeet;
using Clock = std::chrono::steady_clock;

double ms_between(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

// Multi-procedure ANE buckets sharing one weight blob:
// - t32 (T=32, 2.56 s) covers short commands and early live-dictation ticks (~5 ms).
// - main (T=112, 8.96 s) covers full utterances and the bounded 6 s live window (~12 ms) without hitting the T=264
//   ANE throughput cliff. Clips > 8.8 s are quiet-point chunked by Transcriber into <= 8.8 s pieces.
constexpr int bucket_small = 32;
constexpr int bucket_large = 112;
// 8.8 s -> 881 mel frames -> 111 subsampled frames <= bucket_large (112).
constexpr size_t ane_max_chunk_samples = 8800 * sample_rate / 1000;

constexpr uint32_t blob_dtype_fp16 = 1;
constexpr uint32_t blob_dtype_int8 = 4;

// Canonical little-endian MILBlob v2 writer (64-byte header + 64-byte aligned metadata/payload records).
class MilBlob {
    std::vector<uint8_t> buf_;
    uint32_t count_ = 0;

    void write_u32(size_t off, uint32_t v) { std::memcpy(buf_.data() + off, &v, sizeof(v)); }
    void write_u64(size_t off, uint64_t v) { std::memcpy(buf_.data() + off, &v, sizeof(v)); }

    uint64_t reserve_record(uint32_t dtype, size_t payload_bytes, size_t &data_start) {
        const size_t meta = buf_.empty() ? 64 : (buf_.size() + 63) & ~size_t(63);
        data_start = meta + 64;
        buf_.resize(data_start + payload_bytes, 0);
        ++count_;
        write_u32(0, count_);
        write_u32(4, 2); // MILBlob v2
        write_u32(meta, 0xdeadbeefu);
        write_u32(meta + 4, dtype);
        write_u64(meta + 8, uint64_t(payload_bytes));
        write_u64(meta + 16, uint64_t(data_start));
        return uint64_t(meta);
    }

  public:
    explicit MilBlob(size_t reserve_bytes) { buf_.reserve(reserve_bytes); }

    uint64_t add_f16(const float *data, size_t n) {
        size_t data_start = 0;
        const uint64_t meta = reserve_record(blob_dtype_fp16, n * sizeof(float16_t), data_start);
        auto *dst = reinterpret_cast<float16_t *>(buf_.data() + data_start);
        size_t i = 0;
        for (; i + 4 <= n; i += 4)
            vst1_f16(dst + i, vcvt_f16_f32(vld1q_f32(data + i)));
        for (; i < n; ++i)
            dst[i] = float16_t(data[i]);
        return meta;
    }

    uint64_t add_i8(const int8_t *data, size_t n) {
        size_t data_start = 0;
        const uint64_t meta = reserve_record(blob_dtype_int8, n, data_start);
        std::memcpy(buf_.data() + data_start, data, n);
        return meta;
    }

    struct WeightRef {
        uint64_t data_off = 0;
        uint64_t scale_off = 0; // non-zero when quantized (q8)
        bool quantized = false;
    };

    // Stores a [out_c][in_c] matrix either as FP16 or per-output-channel symmetric INT8 + FP16 scale.
    WeightRef add_linear(const float *w, int out_c, int in_c, bool quantize, float mul_scale = 1.f) {
        const size_t n = size_t(out_c) * size_t(in_c);
        if (!quantize) {
            if (mul_scale == 1.f)
                return {add_f16(w, n), 0, false};
            std::vector<float> scaled(n);
            vDSP_vsmul(w, 1, &mul_scale, scaled.data(), 1, n);
            return {add_f16(scaled.data(), n), 0, false};
        }
        std::vector<int8_t> q(n);
        std::vector<float> scales(static_cast<size_t>(out_c));
        for (int o = 0; o < out_c; ++o) {
            const float *row = w + size_t(o) * size_t(in_c);
            int8_t *dst = q.data() + size_t(o) * size_t(in_c);
            float peak = 0.f;
            vDSP_maxmgv(row, 1, &peak, size_t(in_c));
            peak *= std::fabs(mul_scale);
            // Avoid FP16 subnormal/zero scales for tiny or zero rows.
            if (peak <= 1e-6f) {
                scales[size_t(o)] = 1.f;
                std::memset(dst, 0, size_t(in_c));
                continue;
            }
            const float s = peak / 127.f;
            // Quantize against the FP16-rounded scale so ANE's dequantized values match cleanly.
            const float s16 = float(float16_t(s));
            scales[size_t(o)] = s16 > 0.f ? s16 : s;
            const float inv = mul_scale / scales[size_t(o)];
            for (int i = 0; i < in_c; ++i)
                dst[i] = int8_t(std::clamp(std::nearbyint(row[i] * inv), -127.f, 127.f));
        }
        const uint64_t q_off = add_i8(q.data(), n);
        const uint64_t s_off = add_f16(scales.data(), size_t(out_c));
        return {q_off, s_off, true};
    }

    const void *data() const { return buf_.data(); }
    size_t size() const { return buf_.size(); }
};

struct LayerRefs {
    uint64_t ff1_norm_w, ff1_norm_b;
    uint64_t att_norm_w, att_norm_b;
    uint64_t conv_norm_w, conv_norm_b;
    uint64_t ff2_norm_w, ff2_norm_b;
    uint64_t out_norm_w, out_norm_b;

    MilBlob::WeightRef ff1_up, ff1_down;
    MilBlob::WeightRef qkv, att_out, att_pos;
    MilBlob::WeightRef pw1, pw2;
    MilBlob::WeightRef ff2_up, ff2_down;

    uint64_t pos_bias_u, pos_bias_v;
    uint64_t dw_w, dw_b;
};

struct ProgramRefs {
    std::vector<LayerRefs> layers;
    MilBlob::WeightRef joint_enc_w;
    uint64_t joint_enc_b = 0;
    uint64_t pos_small = 0; // [1, d_model, 1, 2*bucket_small - 1]
    uint64_t pos_large = 0; // [1, d_model, 1, 2*bucket_large - 1]
    uint64_t zero_small = 0; // [1, heads, bucket_small, 1]
    uint64_t zero_large = 0; // [1, heads, bucket_large, 1]
};

// Minimal MIL 1.3 text builder for one FastConformer + joint.enc procedure of fixed length T.
class MilFunc {
    std::string body_;
    int next_id_ = 0;

    std::string fresh(const char *stem) { return std::string(stem) + "_" + std::to_string(next_id_++); }

    static std::string shape4(int a, int b, int c, int d) {
        return "[" + std::to_string(a) + "," + std::to_string(b) + "," + std::to_string(c) + "," + std::to_string(d) +
               "]";
    }

    static std::string blob(uint64_t off) {
        return "BLOBFILE(path=string(\"@model_path/weights/weight.bin\"), offset=uint64(" + std::to_string(off) + "))";
    }

    void line(const std::string &s) {
        body_ += "        ";
        body_ += s;
        body_ += '\n';
    }

  public:
    MilFunc() { body_.reserve(256ULL << 10); }

    std::string const_f16(const std::string &shape, uint64_t off, const char *stem = "c") {
        const std::string v = fresh(stem);
        line("tensor<fp16, " + shape + "> " + v + " = const()[name=string(\"" + v + "\"), val=tensor<fp16, " + shape +
             ">(" + blob(off) + ")];");
        return v;
    }

    std::string linear_weight(int out_c, int in_c, const MilBlob::WeightRef &ref, const char *stem = "w") {
        const std::string sh = shape4(out_c, in_c, 1, 1);
        if (!ref.quantized)
            return const_f16(sh, ref.data_off, stem);
        const std::string v = fresh(stem);
        line("tensor<fp16, " + sh +
             "> " + v + " = constexpr_blockwise_shift_scale(data=tensor<int8, " + sh + ">(" + blob(ref.data_off) +
             "), scale=tensor<fp16, " + shape4(out_c, 1, 1, 1) + ">(" + blob(ref.scale_off) + "))[name=string(\"" + v +
             "\")];");
        return v;
    }

    std::string layer_norm(const std::string &x, int c, int t, uint64_t g_off, uint64_t b_off) {
        const std::string g = const_f16("[" + std::to_string(c) + "]", g_off, "lng");
        const std::string b = const_f16("[" + std::to_string(c) + "]", b_off, "lnb");
        const std::string v = fresh("ln");
        line("tensor<fp16, " + shape4(1, c, 1, t) + "> " + v + " = layer_norm(x=" + x +
             ", axes=tensor<int32, [1]>([1]), gamma=" + g + ", beta=" + b + ", epsilon=fp16(1e-5))[name=string(\"" + v +
             "\")];");
        return v;
    }

    std::string conv1x1(const std::string &x, int out_c, int in_c, int t, const MilBlob::WeightRef &w_ref,
                        const std::string &bias_var = {}) {
        const std::string w = linear_weight(out_c, in_c, w_ref, "cw");
        const std::string v = fresh("c1");
        std::string args = "x=" + x + ", weight=" + w;
        if (!bias_var.empty())
            args += ", bias=" + bias_var;
        args += ", groups=int32(1), pad=tensor<int32, [4]>([0,0,0,0]), pad_type=string(\"custom\"), "
                "strides=tensor<int32, [2]>([1,1]), dilations=tensor<int32, [2]>([1,1])";
        line("tensor<fp16, " + shape4(1, out_c, 1, t) + "> " + v + " = conv(" + args + ")[name=string(\"" + v +
             "\")];");
        return v;
    }

    std::string dw_conv(const std::string &x, int c, int t, uint64_t w_off, uint64_t b_off) {
        const std::string w = const_f16(shape4(c, 1, 1, kernel), w_off, "dww");
        const std::string b = const_f16("[" + std::to_string(c) + "]", b_off, "dwb");
        const std::string v = fresh("dw");
        constexpr int p = (kernel - 1) / 2;
        line("tensor<fp16, " + shape4(1, c, 1, t) + "> " + v + " = conv(x=" + x + ", weight=" + w + ", bias=" + b +
             ", groups=int32(" + std::to_string(c) + "), pad=tensor<int32, [4]>([0,0," + std::to_string(p) + "," +
             std::to_string(p) + "]), pad_type=string(\"custom\"), strides=tensor<int32, [2]>([1,1]), "
                                 "dilations=tensor<int32, [2]>([1,1]))[name=string(\"" +
             v + "\")];");
        return v;
    }

    std::string add(const std::string &sh, const std::string &a, const std::string &b) {
        const std::string v = fresh("add");
        line("tensor<fp16, " + sh + "> " + v + " = add(x=" + a + ", y=" + b + ")[name=string(\"" + v + "\")];");
        return v;
    }

    std::string add_scalar(const std::string &sh, const std::string &a, const char *lit) {
        const std::string v = fresh("adds");
        line("tensor<fp16, " + sh + "> " + v + " = add(x=" + a + ", y=fp16(" + lit + "))[name=string(\"" + v + "\")];");
        return v;
    }

    std::string mul(const std::string &sh, const std::string &a, const std::string &b) {
        const std::string v = fresh("mul");
        line("tensor<fp16, " + sh + "> " + v + " = mul(x=" + a + ", y=" + b + ")[name=string(\"" + v + "\")];");
        return v;
    }

    std::string mul_scalar(const std::string &sh, const std::string &a, const char *lit) {
        const std::string v = fresh("muls");
        line("tensor<fp16, " + sh + "> " + v + " = mul(x=" + a + ", y=fp16(" + lit + "))[name=string(\"" + v + "\")];");
        return v;
    }

    std::string tanh_op(const std::string &sh, const std::string &a) {
        const std::string v = fresh("th");
        line("tensor<fp16, " + sh + "> " + v + " = tanh(x=" + a + ")[name=string(\"" + v + "\")];");
        return v;
    }

    // Overflow-proof, high-accuracy sigmoid on ANE: 0.5 * tanh(0.5 * x) + 0.5.
    // Avoids native ANE sigmoid/silu approximation drift (up to 0.0146, amplified ~200x by BN-folded dw conv).
    std::string accurate_sigmoid(const std::string &sh, const std::string &x) {
        const std::string half_x = mul_scalar(sh, x, "0.5");
        const std::string th = tanh_op(sh, half_x);
        const std::string half_th = mul_scalar(sh, th, "0.5");
        return add_scalar(sh, half_th, "0.5");
    }

    std::string accurate_silu(const std::string &sh, const std::string &x) {
        return mul(sh, x, accurate_sigmoid(sh, x));
    }

    std::string slice4(const std::string &x, std::array<int, 4> begin, std::array<int, 4> end) {
        const std::string sh = shape4(end[0] - begin[0], end[1] - begin[1], end[2] - begin[2], end[3] - begin[3]);
        const std::string v = fresh("sl");
        line("tensor<fp16, " + sh + "> " + v + " = slice_by_index(x=" + x + ", begin=tensor<int32, [4]>(" +
             shape4(begin[0], begin[1], begin[2], begin[3]) + "), end=tensor<int32, [4]>(" +
             shape4(end[0], end[1], end[2], end[3]) + "), stride=tensor<int32, [4]>([1,1,1,1]))[name=string(\"" + v +
             "\")];");
        return v;
    }

    std::string reshape4(const std::string &x, int a, int b, int c, int d) {
        const std::string sh = shape4(a, b, c, d);
        const std::string v = fresh("rs");
        line("tensor<fp16, " + sh + "> " + v + " = reshape(x=" + x + ", shape=tensor<int32, [4]>(" + sh +
             "))[name=string(\"" + v + "\")];");
        return v;
    }

    std::string concat4(const std::string &sh, const std::string &a, const std::string &b, int axis) {
        const std::string v = fresh("cat");
        line("tensor<fp16, " + sh + "> " + v + " = concat(values=(" + a + ", " + b + "), axis=int32(" +
             std::to_string(axis) + "), interleave=bool(false))[name=string(\"" + v + "\")];");
        return v;
    }

    std::string matmul(const std::string &sh, const std::string &a, const std::string &b, bool tx, bool ty) {
        const std::string v = fresh("mm");
        line("tensor<fp16, " + sh + "> " + v + " = matmul(x=" + a + ", y=" + b + ", transpose_x=bool(" +
             (tx ? "true" : "false") + "), transpose_y=bool(" + (ty ? "true" : "false") + "))[name=string(\"" + v +
             "\")];");
        return v;
    }

    std::string softmax(const std::string &sh, const std::string &x, int axis) {
        const std::string v = fresh("sm");
        line("tensor<fp16, " + sh + "> " + v + " = softmax(x=" + x + ", axis=int32(" + std::to_string(axis) +
             "))[name=string(\"" + v + "\")];");
        return v;
    }

    std::string build(const std::string &func_name, int t, const ProgramRefs &refs, uint64_t pos_off,
                      uint64_t zero_off) {
        const std::string sh_x = shape4(1, d_model, 1, t);
        const std::string sh_ff = shape4(1, ff_dim, 1, t);
        const std::string sh_hdt = shape4(1, heads, head_dim, t);
        const std::string sh_htt = shape4(1, heads, t, t);
        const int pos_len = 2 * t - 1;
        const std::string sh_pos_bd = shape4(1, heads, t, pos_len);

        const std::string pos_enc = const_f16(shape4(1, d_model, 1, pos_len), pos_off, "pos_enc");
        const std::string zero_col = const_f16(shape4(1, heads, t, 1), zero_off, "zcol");

        std::string x = "x";
        for (int i = 0; i < layers; ++i) {
            const auto &L = refs.layers[size_t(i)];

            // 1. FF1 (Macaron 0.5 folded into ff1_down)
            {
                std::string h = layer_norm(x, d_model, t, L.ff1_norm_w, L.ff1_norm_b);
                h = conv1x1(h, ff_dim, d_model, t, L.ff1_up);
                h = accurate_silu(sh_ff, h);
                h = conv1x1(h, d_model, ff_dim, t, L.ff1_down);
                x = add(sh_x, x, h);
            }

            // 2. Relative-Position Multi-Head Attention (zero transpose ops: [1, H, D, T] native matmul!)
            {
                const std::string h = layer_norm(x, d_model, t, L.att_norm_w, L.att_norm_b);
                const std::string qkv = conv1x1(h, 3 * d_model, d_model, t, L.qkv);
                const std::string q = reshape4(slice4(qkv, {0, 0, 0, 0}, {1, d_model, 1, t}), 1, heads, head_dim, t);
                const std::string k =
                    reshape4(slice4(qkv, {0, d_model, 0, 0}, {1, 2 * d_model, 1, t}), 1, heads, head_dim, t);
                const std::string v =
                    reshape4(slice4(qkv, {0, 2 * d_model, 0, 0}, {1, 3 * d_model, 1, t}), 1, heads, head_dim, t);

                const std::string bias_u = const_f16(shape4(1, heads, head_dim, 1), L.pos_bias_u, "bu");
                const std::string bias_v = const_f16(shape4(1, heads, head_dim, 1), L.pos_bias_v, "bv");
                const std::string q_u = add(sh_hdt, q, bias_u);
                const std::string q_v = add(sh_hdt, q, bias_v);

                // ac = (q_u^T @ k) * (1 / sqrt(head_dim)) -> [1, H, T, T]
                const std::string ac_raw = matmul(sh_htt, q_u, k, true, false);
                const std::string ac = mul_scalar(sh_htt, ac_raw, "0.0883883476");

                // p = linear_pos(pos_enc) -> [1, H, D, 2T-1]; pos_enc is already pre-scaled by 1/sqrt(head_dim)
                const std::string p = reshape4(conv1x1(pos_enc, d_model, d_model, pos_len, L.att_pos), 1, heads,
                                               head_dim, pos_len);
                const std::string bd_full = matmul(sh_pos_bd, q_v, p, true, false);

                // Rel-shift: (i, j) picks column j + (T - 1) - i from bd_full
                const std::string bd_pad = concat4(shape4(1, heads, t, 2 * t), zero_col, bd_full, 3);
                const std::string bd_r1 = reshape4(bd_pad, 1, heads, 2 * t, t);
                const std::string bd_s1 = slice4(bd_r1, {0, 0, 1, 0}, {1, heads, 2 * t, t});
                const std::string bd_r2 = reshape4(bd_s1, 1, heads, t, pos_len);
                const std::string bd = slice4(bd_r2, {0, 0, 0, 0}, {1, heads, t, t});

                const std::string scores = add(sh_htt, add(sh_htt, ac, bd), "attn_mask");
                const std::string probs = softmax(sh_htt, scores, 3);
                // o [1, H, D, T] = v [1, H, D, T] @ probs^T [1, H, T, T]
                const std::string o = matmul(sh_hdt, v, probs, false, true);
                const std::string o_flat = reshape4(o, 1, d_model, 1, t);
                const std::string out = conv1x1(o_flat, d_model, d_model, t, L.att_out);
                x = add(sh_x, x, out);
            }

            // 3. Conformer Convolution Module
            {
                const std::string h = layer_norm(x, d_model, t, L.conv_norm_w, L.conv_norm_b);
                const std::string pw1 = conv1x1(h, 2 * d_model, d_model, t, L.pw1);
                const std::string a = slice4(pw1, {0, 0, 0, 0}, {1, d_model, 1, t});
                const std::string b = slice4(pw1, {0, d_model, 0, 0}, {1, 2 * d_model, 1, t});
                const std::string g = mul(sh_x, a, accurate_sigmoid(sh_x, b));
                const std::string g_masked = mul(sh_x, g, "valid_mask");
                const std::string z = dw_conv(g_masked, d_model, t, L.dw_w, L.dw_b);
                const std::string z_act = accurate_silu(sh_x, z);
                const std::string out = conv1x1(z_act, d_model, d_model, t, L.pw2);
                x = add(sh_x, x, out);
            }

            // 4. FF2 (Macaron 0.5 folded into ff2_down)
            {
                std::string h = layer_norm(x, d_model, t, L.ff2_norm_w, L.ff2_norm_b);
                h = conv1x1(h, ff_dim, d_model, t, L.ff2_up);
                h = accurate_silu(sh_ff, h);
                h = conv1x1(h, d_model, ff_dim, t, L.ff2_down);
                x = add(sh_x, x, h);
            }

            // 5. Out norm
            x = layer_norm(x, d_model, t, L.out_norm_w, L.out_norm_b);
        }

        // Joint encoder projection inside ANE: [1, 1024, 1, T] -> [1, 640, 1, T]
        const std::string je_b = const_f16("[" + std::to_string(joint_dim) + "]", refs.joint_enc_b, "jeb");
        const std::string enc = conv1x1(x, joint_dim, d_model, t, refs.joint_enc_w, je_b);

        std::string fn = "    func " + func_name + "<ios18>(tensor<fp16, " + sh_x + "> x, tensor<fp16, " +
                         shape4(1, 1, 1, t) + "> attn_mask, tensor<fp16, " + shape4(1, 1, 1, t) + "> valid_mask) {\n";
        fn += body_;
        fn += "    } -> (" + enc + ");\n";
        return fn;
    }
};

// CPU Accelerate FP32 8x Conv2d subsampling + pre_encode.out, producing planar [d_model][T] for ANE.
struct Subsampling {
    struct Scratch {
        std::vector<float> col, x1, x2, x3, x5, x6, feat, planar;
    };

    std::vector<float> c0_w, c0_b; // [256, 3, 3, 1], [256]
    std::vector<float> c2_w, c2_b; // [256, 3, 3, 1] depthwise, [256]
    std::vector<float> c3_w, c3_b; // [256, 256] pointwise, [256]
    std::vector<float> c5_w, c5_b; // [256, 3, 3, 1] depthwise, [256]
    std::vector<float> c6_w, c6_b; // [256, 256] pointwise, [256]
    std::vector<float> out_w, out_b; // [1024, 4096], [1024]

    static float dw_pixel(const float *src, int h_in, int w_in, const float *k, float b, int oh, int ow) {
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
                    acc += srow[iw] * krow[kw];
            }
        }
        return acc;
    }

    static void depthwise_3x3_s2(const float *in, int h_in, int w_in, const float *weight, const float *bias,
                                 std::vector<float> &out, int &h_out, int &w_out) {
        h_out = (h_in + 1) / 2;
        w_out = (w_in + 1) / 2;
        out.resize(size_t(sub_channels) * size_t(h_out) * size_t(w_out));
        for (int c = 0; c < sub_channels; ++c) {
            const float *src = in + size_t(c) * size_t(h_in) * size_t(w_in);
            const float *k = weight + size_t(c) * 9;
            float *dst = out.data() + size_t(c) * size_t(h_out) * size_t(w_out);
            const float b = bias[c];
            const float32x4_t vb = vdupq_n_f32(b);
            for (int oh = 0; oh < h_out; ++oh) {
                float *drow = dst + size_t(oh) * size_t(w_out);
                const bool interior_h = (oh > 0 && oh * 2 + 1 < h_in);
                if (!interior_h) {
                    for (int ow = 0; ow < w_out; ++ow)
                        drow[ow] = dw_pixel(src, h_in, w_in, k, b, oh, ow);
                    continue;
                }
                const float *r0 = src + size_t(oh * 2 - 1) * size_t(w_in);
                const float *r1 = src + size_t(oh * 2) * size_t(w_in);
                const float *r2 = src + size_t(oh * 2 + 1) * size_t(w_in);
                drow[0] = dw_pixel(src, h_in, w_in, k, b, oh, 0);
                int ow = 1;
                // NEON 4-wide branchless interior: vld2q_f32 reads 8 floats from off2 (ow*2+1..ow*2+8).
                for (; ow + 4 <= w_out && ow * 2 + 8 <= w_in; ow += 4) {
                    const size_t off0 = size_t(ow * 2 - 1);
                    const size_t off2 = size_t(ow * 2 + 1);
                    float32x4_t acc = vb;
                    const auto a0 = vld2q_f32(r0 + off0);
                    const auto b0 = vld2q_f32(r0 + off2);
                    acc = vfmaq_n_f32(acc, a0.val[0], k[0]);
                    acc = vfmaq_n_f32(acc, a0.val[1], k[1]);
                    acc = vfmaq_n_f32(acc, b0.val[0], k[2]);
                    const auto a1 = vld2q_f32(r1 + off0);
                    const auto b1 = vld2q_f32(r1 + off2);
                    acc = vfmaq_n_f32(acc, a1.val[0], k[3]);
                    acc = vfmaq_n_f32(acc, a1.val[1], k[4]);
                    acc = vfmaq_n_f32(acc, b1.val[0], k[5]);
                    const auto a2 = vld2q_f32(r2 + off0);
                    const auto b2 = vld2q_f32(r2 + off2);
                    acc = vfmaq_n_f32(acc, a2.val[0], k[6]);
                    acc = vfmaq_n_f32(acc, a2.val[1], k[7]);
                    acc = vfmaq_n_f32(acc, b2.val[0], k[8]);
                    vst1q_f32(drow + ow, acc);
                }
                for (; ow < w_out; ++ow)
                    drow[ow] = dw_pixel(src, h_in, w_in, k, b, oh, ow);
            }
        }
    }

    static void pointwise_relu(const float *in, int spatial, const float *weight, const float *bias,
                               std::vector<float> &out) {
        out.resize(size_t(sub_channels) * size_t(spatial));
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, sub_channels, spatial, sub_channels, 1.f, weight,
                    sub_channels, in, spatial, 0.f, out.data(), spatial);
        constexpr float zero = 0.f;
        for (int c = 0; c < sub_channels; ++c) {
            float *row = out.data() + size_t(c) * size_t(spatial);
            const float b = bias[c];
            vDSP_vsadd(row, 1, &b, row, 1, size_t(spatial));
            vDSP_vthres(row, 1, &zero, row, 1, size_t(spatial));
        }
    }

    // mel: [frames][128]. Writes planar [d_model][out_t] into scratch.planar with zero per-call reallocations.
    const std::vector<float> &run(const float *mel, int frames, Scratch &sc, int &out_t) const {
        // Conv 0: 1 -> 256, 3x3 stride 2 pad 1 + ReLU via im2col + sgemm.
        const int h1 = (frames + 1) / 2;
        const int w1 = mels / 2; // 64
        const int hw1 = h1 * w1;
        sc.col.assign(9 * size_t(hw1), 0.f);
        for (int oh = 0; oh < h1; ++oh) {
            const int ih_base = oh * 2 - 1;
            const int row_base = oh * w1;
            for (int kh = 0; kh < 3; ++kh) {
                const int ih = ih_base + kh;
                if (ih < 0 || ih >= frames)
                    continue;
                const float *mrow = mel + size_t(ih) * mels;
                float *c0 = sc.col.data() + size_t(kh * 3 + 0) * size_t(hw1) + size_t(row_base);
                float *c1 = sc.col.data() + size_t(kh * 3 + 1) * size_t(hw1) + size_t(row_base);
                float *c2 = sc.col.data() + size_t(kh * 3 + 2) * size_t(hw1) + size_t(row_base);
                // ow = 0: kw=0 out of bounds (already 0)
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
        sc.x1.resize(size_t(sub_channels) * size_t(hw1));
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, sub_channels, hw1, 9, 1.f, c0_w.data(), 9, sc.col.data(),
                    hw1, 0.f, sc.x1.data(), hw1);
        constexpr float zero = 0.f;
        for (int c = 0; c < sub_channels; ++c) {
            float *row = sc.x1.data() + size_t(c) * size_t(hw1);
            const float b = c0_b[size_t(c)];
            vDSP_vsadd(row, 1, &b, row, 1, size_t(hw1));
            vDSP_vthres(row, 1, &zero, row, 1, size_t(hw1));
        }

        // Conv 2 (depthwise 3x3 s2, no ReLU) -> Conv 3 (pointwise 1x1 + ReLU)
        int h2 = 0, w2 = 0;
        depthwise_3x3_s2(sc.x1.data(), h1, w1, c2_w.data(), c2_b.data(), sc.x2, h2, w2);
        pointwise_relu(sc.x2.data(), h2 * w2, c3_w.data(), c3_b.data(), sc.x3);

        // Conv 5 (depthwise 3x3 s2, no ReLU) -> Conv 6 (pointwise 1x1 + ReLU)
        int h3 = 0, w3 = 0;
        depthwise_3x3_s2(sc.x3.data(), h2, w2, c5_w.data(), c5_b.data(), sc.x5, h3, w3);
        pointwise_relu(sc.x5.data(), h3 * w3, c6_w.data(), c6_b.data(), sc.x6);

        out_t = h3;
        // x6 is [C=256][T=h3][F=16]. Repack to [C*F=4096][T=h3] so sgemm produces planar [d_model=1024][T=h3] directly!
        const int feat_dim = sub_channels * sub_freq; // 4096
        sc.feat.resize(size_t(feat_dim) * size_t(out_t));
        for (int c = 0; c < sub_channels; ++c) {
            const float *cbase = sc.x6.data() + size_t(c) * size_t(out_t) * size_t(w3);
            vDSP_mtrans(cbase, 1, sc.feat.data() + size_t(c * w3) * size_t(out_t), 1, size_t(w3), size_t(out_t));
        }

        sc.planar.resize(size_t(d_model) * size_t(out_t));
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, d_model, out_t, feat_dim, 1.f, out_w.data(), feat_dim,
                    sc.feat.data(), out_t, 0.f, sc.planar.data(), out_t);
        for (int c = 0; c < d_model; ++c) {
            float *row = sc.planar.data() + size_t(c) * size_t(out_t);
            const float b = out_b[size_t(c)];
            vDSP_vsadd(row, 1, &b, row, 1, size_t(out_t));
        }
        return sc.planar;
    }
};

struct Bucket {
    size_t proc = 0;
    size_t in_x = 0, in_attn = 0, in_valid = 0, out_enc = 0;
    int t = 0;
};

struct LoadedAne {
    std::vector<float> filterbank, hann;
    Subsampling sub;
    ane::session session;
    std::array<Bucket, 2> buckets;
    TdtDecoder decoder;
    std::vector<std::string> pieces;
};

// Transposes [pos_len][d_model] to planar [d_model][pos_len] for MIL [1, d_model, 1, pos_len].
std::vector<float> planar_positions(int t) {
    const int len = 2 * t - 1;
    const auto row_major = relative_positions(t);
    std::vector<float> planar(size_t(d_model) * size_t(len));
    vDSP_mtrans(row_major.data(), 1, planar.data(), 1, size_t(d_model), size_t(len));
    return planar;
}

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
    const auto &to = s.info(ANE_OUTPUT, out_enc);
    if (tx.channels != size_t(d_model) || tx.height != 1 || tx.width != size_t(expected_t) ||
        to.channels != size_t(joint_dim) || to.height != 1 || to.width != size_t(expected_t))
        throw std::runtime_error("parakeet-ane: unexpected compiled IOSurface layout");
    return {proc, in_x, in_attn, in_valid, out_enc, expected_t};
}

LoadedAne load_ane(const std::string &dir, Precision precision) {
    if (precision == Precision::q4)
        throw std::invalid_argument("the parakeet-ane backend supports q8 (default) or fp16 precision");
    const bool quantize = (precision == Precision::q8);

    SafetensorsFile st(dir + "/model.safetensors");

    Subsampling sub{};
    sub.c0_w = st.take_f32("encoder.pre_encode.conv.0.weight", {sub_channels, 3, 3, 1});
    sub.c0_b = st.take_f32("encoder.pre_encode.conv.0.bias", {sub_channels});
    sub.c2_w = st.take_f32("encoder.pre_encode.conv.2.weight", {sub_channels, 3, 3, 1});
    sub.c2_b = st.take_f32("encoder.pre_encode.conv.2.bias", {sub_channels});
    sub.c3_w = st.take_f32("encoder.pre_encode.conv.3.weight", {sub_channels, 1, 1, sub_channels});
    sub.c3_b = st.take_f32("encoder.pre_encode.conv.3.bias", {sub_channels});
    sub.c5_w = st.take_f32("encoder.pre_encode.conv.5.weight", {sub_channels, 3, 3, 1});
    sub.c5_b = st.take_f32("encoder.pre_encode.conv.5.bias", {sub_channels});
    sub.c6_w = st.take_f32("encoder.pre_encode.conv.6.weight", {sub_channels, 1, 1, sub_channels});
    sub.c6_b = st.take_f32("encoder.pre_encode.conv.6.bias", {sub_channels});
    sub.out_w = st.take_f32("encoder.pre_encode.out.weight", {d_model, sub_channels * sub_freq});
    sub.out_b = st.take_f32("encoder.pre_encode.out.bias", {d_model});

    // Reserve exact MILBlob size upfront (~582 MiB for q8, ~1158 MiB for fp16) to avoid reallocs.
    MilBlob blob(quantize ? (600ULL << 20) : (1200ULL << 20));
    ProgramRefs refs{};
    refs.layers.resize(size_t(layers));

    for (int i = 0; i < layers; ++i) {
        const std::string p = "encoder.layers." + std::to_string(i) + ".";
        auto &L = refs.layers[size_t(i)];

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
            L.ff1_up = blob.add_linear(w.data(), ff_dim, d_model, quantize);
        }
        {
            const auto w = st.take_f32(p + "feed_forward1.linear2.weight", {d_model, ff_dim});
            L.ff1_down = blob.add_linear(w.data(), d_model, ff_dim, quantize, 0.5f);
        }
        {
            auto q = st.take_f32(p + "self_attn.linear_q.weight", {d_model, d_model});
            const auto k = st.take_f32(p + "self_attn.linear_k.weight", {d_model, d_model});
            const auto v = st.take_f32(p + "self_attn.linear_v.weight", {d_model, d_model});
            q.reserve(3 * size_t(d_model) * size_t(d_model));
            q.insert(q.end(), k.begin(), k.end());
            q.insert(q.end(), v.begin(), v.end());
            L.qkv = blob.add_linear(q.data(), 3 * d_model, d_model, quantize);
        }
        {
            const auto w = st.take_f32(p + "self_attn.linear_out.weight", {d_model, d_model});
            L.att_out = blob.add_linear(w.data(), d_model, d_model, quantize);
        }
        {
            const auto w = st.take_f32(p + "self_attn.linear_pos.weight", {d_model, d_model});
            L.att_pos = blob.add_linear(w.data(), d_model, d_model, quantize);
        }
        {
            const auto u = st.take_f32(p + "self_attn.pos_bias_u", {heads, head_dim});
            const auto v = st.take_f32(p + "self_attn.pos_bias_v", {heads, head_dim});
            L.pos_bias_u = blob.add_f16(u.data(), u.size());
            L.pos_bias_v = blob.add_f16(v.data(), v.size());
        }
        {
            const auto w = st.take_f32(p + "conv.pointwise_conv1.weight", {2 * d_model, 1, d_model});
            L.pw1 = blob.add_linear(w.data(), 2 * d_model, d_model, quantize);
        }
        {
            const auto w = st.take_f32(p + "conv.pointwise_conv2.weight", {d_model, 1, d_model});
            L.pw2 = blob.add_linear(w.data(), d_model, d_model, quantize);
        }
        {
            // Fold BatchNorm (eps 1e-5) into depthwise conv: w' = w * scale, b' = beta - mean * scale.
            const auto gamma = st.take_f32(p + "conv.batch_norm.weight", {d_model});
            const auto beta = st.take_f32(p + "conv.batch_norm.bias", {d_model});
            const auto mean = st.take_f32(p + "conv.batch_norm.running_mean", {d_model});
            const auto var = st.take_f32(p + "conv.batch_norm.running_var", {d_model});
            auto dw = st.take_f32(p + "conv.depthwise_conv.weight", {d_model, kernel, 1});
            std::vector<float> db(static_cast<size_t>(d_model));
            for (int c = 0; c < d_model; ++c) {
                const float s = gamma[size_t(c)] / std::sqrt(var[size_t(c)] + 1e-5f);
                db[size_t(c)] = beta[size_t(c)] - mean[size_t(c)] * s;
                for (int k_i = 0; k_i < kernel; ++k_i)
                    dw[size_t(c) * kernel + size_t(k_i)] *= s;
            }
            L.dw_w = blob.add_f16(dw.data(), dw.size());
            L.dw_b = blob.add_f16(db.data(), db.size());
        }
        {
            const auto w = st.take_f32(p + "feed_forward2.linear1.weight", {ff_dim, d_model});
            L.ff2_up = blob.add_linear(w.data(), ff_dim, d_model, quantize);
        }
        {
            const auto w = st.take_f32(p + "feed_forward2.linear2.weight", {d_model, ff_dim});
            L.ff2_down = blob.add_linear(w.data(), d_model, ff_dim, quantize, 0.5f);
        }
    }

    {
        const auto w = st.take_f32("joint.enc.weight", {joint_dim, d_model});
        const auto b = st.take_f32("joint.enc.bias", {joint_dim});
        refs.joint_enc_w = blob.add_linear(w.data(), joint_dim, d_model, quantize);
        refs.joint_enc_b = blob.add_f16(b.data(), b.size());
    }

    TdtDecoder decoder = load_tdt_decoder(st);
    st.check_consumed();

    // Shared position encodings and zero padding columns for both bucket procedures.
    const auto pos_s = planar_positions(bucket_small);
    const auto pos_l = planar_positions(bucket_large);
    refs.pos_small = blob.add_f16(pos_s.data(), pos_s.size());
    refs.pos_large = blob.add_f16(pos_l.data(), pos_l.size());
    const std::vector<float> z_s(size_t(heads) * size_t(bucket_small), 0.f);
    const std::vector<float> z_l(size_t(heads) * size_t(bucket_large), 0.f);
    refs.zero_small = blob.add_f16(z_s.data(), z_s.size());
    refs.zero_large = blob.add_f16(z_l.data(), z_l.size());

    std::string mil = "program(1.3)\n{\n";
    mil += MilFunc().build("main", bucket_large, refs, refs.pos_large, refs.zero_large);
    mil += MilFunc().build("t32", bucket_small, refs, refs.pos_small, refs.zero_small);
    mil += "}\n";

    const ane_weight weight{"weight.bin", blob.data(), blob.size()};
    ane_setup_times times{};
    ane::session session(ane_program{mil.data(), mil.size(), &weight, 1}, &times);

    std::array<Bucket, 2> buckets{
        inspect_bucket(session, "t32", bucket_small),
        inspect_bucket(session, "main", bucket_large),
    };
    session.select_procedure(buckets[1].proc);

    return LoadedAne{
        slaney_filterbank(),
        hann_window(),
        std::move(sub),
        std::move(session),
        buckets,
        std::move(decoder),
        read_pieces(dir + "/tokenizer.vocab"),
    };
}

// Quiet-point split for internal multi-chunk handling inside transcribe_words() when a live window > 8.8 s.
size_t quiet_split(const float *samples, size_t n) {
    constexpr size_t quiet = sample_rate / 10, min_tail = 2 * sample_rate;
    const size_t hi = std::min(ane_max_chunk_samples, n - min_tail);
    const size_t search = std::min(size_t(3 * sample_rate), hi / 2);
    size_t best = hi;
    float least = std::numeric_limits<float>::infinity();
    for (size_t at = hi - search; at + quiet <= hi; at += quiet / 2) {
        float energy = 0.f;
        vDSP_svesq(samples + at, 1, &energy, quiet);
        if (energy < least) {
            least = energy;
            best = at + quiet / 2;
        }
    }
    return best;
}

class ParakeetAne final : public Transcriber {
    LoadedAne m_;
    size_t lanes_;
    // Reusable staging buffers sized to bucket_large so transcribe() does zero large allocations in the hot path.
    Subsampling::Scratch sub_scratch_;
    std::vector<float> x_buf_;
    std::vector<float> attn_buf_;
    std::vector<float> valid_buf_;
    std::vector<float> enc_planar_;
    std::vector<float> enc_row_;

    std::vector<Word> transcribe_single_chunk(const float *samples, size_t n) {
        if (n < size_t(n_fft))
            return {};
        const auto t0 = Clock::now();
        int mel_frames = 0;
        const auto mel = compute_mel(samples, int(n), m_.filterbank, m_.hann, mel_frames);
        int valid_t = 0;
        const auto &planar_x = m_.sub.run(mel.data(), mel_frames, sub_scratch_, valid_t);
        const auto t1 = Clock::now();
        if (valid_t <= 0)
            return {};
        if (valid_t > bucket_large)
            throw std::runtime_error("parakeet-ane: chunk exceeded bucket capacity");

        const Bucket &b = valid_t <= bucket_small ? m_.buckets[0] : m_.buckets[1];
        const int cap = b.t;

        // Pack planar [d_model][valid_t] into zero-padded [d_model][cap].
        x_buf_.assign(size_t(d_model) * size_t(cap), 0.f);
        for (int c = 0; c < d_model; ++c)
            std::memcpy(x_buf_.data() + size_t(c) * size_t(cap), planar_x.data() + size_t(c) * size_t(valid_t),
                        sizeof(float) * size_t(valid_t));

        attn_buf_.assign(size_t(cap), -1e4f);
        std::fill_n(attn_buf_.begin(), valid_t, 0.f);
        valid_buf_.assign(size_t(cap), 0.f);
        std::fill_n(valid_buf_.begin(), valid_t, 1.f);

        m_.session.select_procedure(b.proc);
        m_.session.write(b.in_x, x_buf_.data(), size_t(d_model) * size_t(cap));
        m_.session.write(b.in_attn, attn_buf_.data(), size_t(cap));
        m_.session.write(b.in_valid, valid_buf_.data(), size_t(cap));
        m_.session.evaluate();
        m_.session.read(b.out_enc, enc_planar_.data(), size_t(joint_dim) * size_t(cap));

        // Extract valid_t frames and transpose [joint_dim][cap] -> [valid_t][joint_dim].
        enc_row_.resize(size_t(valid_t) * size_t(joint_dim));
        for (int c = 0; c < joint_dim; ++c) {
            const float *src = enc_planar_.data() + size_t(c) * size_t(cap);
            for (int t = 0; t < valid_t; ++t)
                enc_row_[size_t(t) * size_t(joint_dim) + size_t(c)] = src[t];
        }
        float finite_check = 0.f;
        vDSP_sve(enc_row_.data(), 1, &finite_check, enc_row_.size());
        if (!std::isfinite(finite_check))
            throw std::runtime_error("non-finite ANE encoder output");
        const auto t2 = Clock::now();

        auto words = detokenize_words(m_.pieces, decode_greedy(m_.decoder, enc_row_.data(), valid_t, lanes_));
        timing_.frontend_ms += ms_between(t0, t1);
        timing_.encoder_ms += ms_between(t1, t2);
        timing_.decoder_ms += ms_between(t2, Clock::now());
        return words;
    }

  protected:
    size_t max_chunk_samples() const override { return ane_max_chunk_samples; }

    std::vector<Word> transcribe_words(const float *samples, size_t n, Language) override {
        if (n <= ane_max_chunk_samples)
            return transcribe_single_chunk(samples, n);
        std::vector<Word> all;
        for (size_t at = 0, len = 0; at < n; at += len) {
            len = (n - at <= ane_max_chunk_samples) ? (n - at) : quiet_split(samples + at, n - at);
            auto chunk_words = transcribe_single_chunk(samples + at, len);
            for (auto &w : chunk_words) {
                if (w.end_sample > 0)
                    w.end_sample += at;
                all.push_back(std::move(w));
            }
        }
        return all;
    }

    std::string transcribe(const float *samples, size_t n, Language language) override {
        return join_words(transcribe_words(samples, n, language));
    }

  public:
    ParakeetAne(const std::string &dir, Precision precision)
        : m_(load_ane(dir, precision)), lanes_(simd::perf_lanes()),
          x_buf_(size_t(d_model) * size_t(bucket_large), 0.f), attn_buf_(size_t(bucket_large), 0.f),
          valid_buf_(size_t(bucket_large), 0.f), enc_planar_(size_t(joint_dim) * size_t(bucket_large), 0.f),
          enc_row_(size_t(bucket_large) * size_t(joint_dim), 0.f) {}

    const char *encoder_device() const override { return "ANE"; }
};

} // namespace

std::unique_ptr<Transcriber> make_parakeet_ane_transcriber(const std::string &model_dir, Precision precision) {
    return std::make_unique<ParakeetAne>(model_dir, precision);
}
} // namespace dictate
