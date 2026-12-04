#include "asr/parakeet/mil_ir.hpp"

#include <cstdlib>
#include <stdexcept>

namespace dictate::parakeet {

bool fast_ane_enabled() {
    const char *fast_env = std::getenv("ANE_DICTATE_FAST_ANE");
    return fast_env != nullptr && std::string_view(fast_env) == "1";
}

LnGuard ln_guard_from_env() {
    const char *env = std::getenv("ANE_DICTATE_UNGUARDED_LN");
    if (env == nullptr)
        return LnGuard::All;
    const std::string_view value(env);
    if (value == "1")
        return LnGuard::None;
    if (value == "l0")
        return LnGuard::L0Only;
    return LnGuard::All;
}

bool unguarded_ln_enabled() { return ln_guard_from_env() == LnGuard::None; }

MilFunc::MilFunc(bool fast_ane) : fast_ane_(fast_ane) { body_.reserve(256ULL << 10); }

std::string MilFunc::fresh(const char *stem) { return std::string(stem) + "_" + std::to_string(next_id_++); }

std::string MilFunc::shape4(int a, int b, int c, int d) {
    return "[" + std::to_string(a) + "," + std::to_string(b) + "," + std::to_string(c) + "," + std::to_string(d) +
           "]";
}

std::string MilFunc::blob(uint64_t off) {
    return "BLOBFILE(path=string(\"@model_path/weights/weight.bin\"), offset=uint64(" + std::to_string(off) + "))";
}

void MilFunc::line(const std::string &s) {
    body_ += "        ";
    body_ += s;
    body_ += '\n';
}

std::string MilFunc::const_f16(const std::string &shape, uint64_t off, const char *stem) {
    const std::string v = fresh(stem);
    line("tensor<fp16, " + shape + "> " + v + " = const()[name=string(\"" + v + "\"), val=tensor<fp16, " + shape +
         ">(" + blob(off) + ")];");
    return v;
}

std::string MilFunc::linear_weight(int out_c, int in_c, const MilBlob::WeightRef &ref, const char *stem) {
    if (out_c <= 0 || in_c <= 0)
        throw std::invalid_argument("mil_ir: linear_weight dimensions must be positive");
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

std::string MilFunc::peak_scale_down(const std::string &x, int c, int t, const char *inv_max_abs,
                                     std::string &safe_peak_out) {
    if (c <= 0 || t <= 0)
        throw std::invalid_argument("mil_ir: peak_scale_down dimensions must be positive");
    const std::string sh_x = shape4(1, c, 1, t);
    const std::string sh_peak = shape4(1, 1, 1, t);
    const std::string abs_x = fresh("ax");
    line("tensor<fp16, " + sh_x + "> " + abs_x + " = abs(x=" + x + ")[name=string(\"" + abs_x + "\")];");
    const std::string peak = fresh("pk");
    line("tensor<fp16, " + sh_peak + "> " + peak + " = reduce_max(x=" + abs_x +
         ", axes=tensor<int32, [1]>([1]), keep_dims=bool(true))[name=string(\"" + peak + "\")];");
    const std::string scaled_pk = inv_max_abs ? mul_scalar(sh_peak, peak, inv_max_abs) : peak;
    safe_peak_out = fresh("spk");
    line("tensor<fp16, " + sh_peak + "> " + safe_peak_out + " = maximum(x=" + scaled_pk +
         ", y=fp16(1.0))[name=string(\"" + safe_peak_out + "\")];");
    const std::string x_scaled = fresh("xsd");
    line("tensor<fp16, " + sh_x + "> " + x_scaled + " = real_div(x=" + x + ", y=" + safe_peak_out +
         ")[name=string(\"" + x_scaled + "\")];");
    return x_scaled;
}

std::string MilFunc::layer_norm(const std::string &x, int c, int t, uint64_t g_off, uint64_t b_off, bool guarded) {
    if (c <= 0 || t <= 0)
        throw std::invalid_argument("mil_ir: layer_norm dimensions must be positive");
    // Bound |x_norm_in| <= 4.0 so sum_{c=0}^{1023} x_norm_in^2 <= 16,384 < 32,768 (M2 ANE sticky-Inf cliff),
    // while preserving exact behavior when peak <= 4.0 and keeping 16x larger variance than scaling to 1.0
    // relative to the fixed epsilon=2^-14. Unguarded, the residual-stream gauge of the checkpoint is the bound.
    std::string unused_peak;
    const std::string x_norm_in = guarded ? peak_scale_down(x, c, t, "0.25", unused_peak) : x;
    const std::string g = const_f16("[" + std::to_string(c) + "]", g_off, "lng");
    const std::string b = const_f16("[" + std::to_string(c) + "]", b_off, "lnb");
    const std::string v = fresh("ln");
    // Use smallest normal FP16 (2^-14) so zero-padded frames cannot divide 0/0 if FP16 subnormals flush.
    line("tensor<fp16, " + shape4(1, c, 1, t) + "> " + v + " = layer_norm(x=" + x_norm_in +
         ", axes=tensor<int32, [1]>([1]), gamma=" + g + ", beta=" + b +
         ", epsilon=fp16(6.10352e-5))[name=string(\"" + v + "\")];");
    return v;
}

std::string MilFunc::conv1x1(const std::string &x, int out_c, int in_c, int t, const MilBlob::WeightRef &w_ref,
                             const std::string &bias_var) {
    if (out_c <= 0 || in_c <= 0 || t <= 0)
        throw std::invalid_argument("mil_ir: conv1x1 dimensions must be positive");
    const std::string w = linear_weight(out_c, in_c, w_ref, "cw");
    const std::string v = fresh("c1");
    std::string args = "x=" + x + ", weight=" + w;
    if (!bias_var.empty())
        args += ", bias=" + bias_var;
    args += ", groups=int32(1), pad=tensor<int32, [4]>([0,0,0,0]), pad_type=string(\"custom\"), "
            "strides=tensor<int32, [2]>([1,1]), dilations=tensor<int32, [2]>([1,1])";
    line("tensor<fp16, " + shape4(1, out_c, 1, t) + "> " + v + " = conv(" + args + ")[name=string(\"" + v + "\")];");
    return v;
}

std::string MilFunc::dw_conv(const std::string &x, int c, int t, int kernel_w, uint64_t w_off, uint64_t b_off,
                             uint64_t scale_off) {
    if (c <= 0 || t <= 0 || kernel_w <= 0 || kernel_w % 2 == 0)
        throw std::invalid_argument("mil_ir: dw_conv requires positive dims and an odd kernel width");
    const std::string w = const_f16(shape4(c, 1, 1, kernel_w), w_off, "dww");
    const std::string b = const_f16("[" + std::to_string(c) + "]", b_off, "dwb");
    const std::string v = fresh("dw");
    const int p = (kernel_w - 1) / 2;
    const std::string sh = shape4(1, c, 1, t);
    line("tensor<fp16, " + sh + "> " + v + " = conv(x=" + x + ", weight=" + w + ", bias=" + b + ", groups=int32(" +
         std::to_string(c) + "), pad=tensor<int32, [4]>([0,0," + std::to_string(p) + "," + std::to_string(p) +
         "]), pad_type=string(\"custom\"), strides=tensor<int32, [2]>([1,1]), "
         "dilations=tensor<int32, [2]>([1,1]))[name=string(\"" +
         v + "\")];");
    if (scale_off)
        return mul(sh, v, const_f16(shape4(1, c, 1, 1), scale_off, "dws"));
    return v;
}

std::string MilFunc::add(const std::string &sh, const std::string &a, const std::string &b) {
    const std::string v = fresh("add");
    line("tensor<fp16, " + sh + "> " + v + " = add(x=" + a + ", y=" + b + ")[name=string(\"" + v + "\")];");
    return v;
}

std::string MilFunc::add_scalar(const std::string &sh, const std::string &a, const char *lit) {
    const std::string v = fresh("adds");
    line("tensor<fp16, " + sh + "> " + v + " = add(x=" + a + ", y=fp16(" + lit + "))[name=string(\"" + v + "\")];");
    return v;
}

std::string MilFunc::mul(const std::string &sh, const std::string &a, const std::string &b) {
    const std::string v = fresh("mul");
    line("tensor<fp16, " + sh + "> " + v + " = mul(x=" + a + ", y=" + b + ")[name=string(\"" + v + "\")];");
    return v;
}

std::string MilFunc::mul_scalar(const std::string &sh, const std::string &a, const char *lit) {
    const std::string v = fresh("muls");
    line("tensor<fp16, " + sh + "> " + v + " = mul(x=" + a + ", y=fp16(" + lit + "))[name=string(\"" + v + "\")];");
    return v;
}

std::string MilFunc::tanh_op(const std::string &sh, const std::string &a) {
    const std::string v = fresh("th");
    line("tensor<fp16, " + sh + "> " + v + " = tanh(x=" + a + ")[name=string(\"" + v + "\")];");
    return v;
}

// Avoids native ANE sigmoid/silu approximation drift (up to 0.0146, amplified ~200x by BN-folded dw conv).
std::string MilFunc::accurate_sigmoid(const std::string &sh, const std::string &x) {
    const std::string half_x = mul_scalar(sh, x, "0.5");
    const std::string th = tanh_op(sh, half_x);
    const std::string half_th = mul_scalar(sh, th, "0.5");
    return add_scalar(sh, half_th, "0.5");
}

std::string MilFunc::accurate_silu(const std::string &sh, const std::string &x) {
    return mul(sh, x, accurate_sigmoid(sh, x));
}

std::string MilFunc::native_sigmoid(const std::string &sh, const std::string &x) {
    const std::string v = fresh("sig");
    line("tensor<fp16, " + sh + "> " + v + " = sigmoid(x=" + x + ")[name=string(\"" + v + "\")];");
    return v;
}

std::string MilFunc::sigmoid_op(const std::string &sh, const std::string &x) {
    return fast_ane_ ? native_sigmoid(sh, x) : accurate_sigmoid(sh, x);
}

std::string MilFunc::silu_op(const std::string &sh, const std::string &x) {
    return fast_ane_ ? mul(sh, x, native_sigmoid(sh, x)) : accurate_silu(sh, x);
}

std::string MilFunc::slice4(const std::string &x, std::array<int, 4> begin, std::array<int, 4> end) {
    for (size_t k = 0; k < 4; ++k) {
        if (begin[k] < 0 || begin[k] >= end[k])
            throw std::invalid_argument("mil_ir: invalid slice4 bounds");
    }
    const std::string sh = shape4(end[0] - begin[0], end[1] - begin[1], end[2] - begin[2], end[3] - begin[3]);
    const std::string v = fresh("sl");
    line("tensor<fp16, " + sh + "> " + v + " = slice_by_index(x=" + x + ", begin=tensor<int32, [4]>(" +
         shape4(begin[0], begin[1], begin[2], begin[3]) + "), end=tensor<int32, [4]>(" +
         shape4(end[0], end[1], end[2], end[3]) + "), stride=tensor<int32, [4]>([1,1,1,1]))[name=string(\"" + v +
         "\")];");
    return v;
}

std::string MilFunc::reshape4(const std::string &x, int a, int b, int c, int d) {
    if (a <= 0 || b <= 0 || c <= 0 || d <= 0)
        throw std::invalid_argument("mil_ir: reshape4 dimensions must be positive");
    const std::string sh = shape4(a, b, c, d);
    const std::string v = fresh("rs");
    line("tensor<fp16, " + sh + "> " + v + " = reshape(x=" + x + ", shape=tensor<int32, [4]>(" + sh +
         "))[name=string(\"" + v + "\")];");
    return v;
}

std::string MilFunc::concat4(const std::string &sh, const std::string &a, const std::string &b, int axis) {
    const std::string v = fresh("cat");
    line("tensor<fp16, " + sh + "> " + v + " = concat(values=(" + a + ", " + b + "), axis=int32(" +
         std::to_string(axis) + "), interleave=bool(false))[name=string(\"" + v + "\")];");
    return v;
}

std::string MilFunc::matmul(const std::string &sh, const std::string &a, const std::string &b, bool tx, bool ty) {
    const std::string v = fresh("mm");
    line("tensor<fp16, " + sh + "> " + v + " = matmul(x=" + a + ", y=" + b + ", transpose_x=bool(" +
         (tx ? "true" : "false") + "), transpose_y=bool(" + (ty ? "true" : "false") + "))[name=string(\"" + v +
         "\")];");
    return v;
}

std::string MilFunc::softmax(const std::string &sh, const std::string &x, int axis) {
    const std::string v = fresh("sm");
    line("tensor<fp16, " + sh + "> " + v + " = softmax(x=" + x + ", axis=int32(" + std::to_string(axis) +
         "))[name=string(\"" + v + "\")];");
    return v;
}

std::string MilFunc::finish(std::string_view func_name, std::string_view params, std::string_view ret_var) const {
    std::string fn = "    func ";
    fn += func_name;
    fn += "<ios18>(";
    fn += params;
    fn += ") {\n";
    fn += body_;
    fn += "    } -> (";
    fn += ret_var;
    fn += ");\n";
    return fn;
}

} // namespace dictate::parakeet
