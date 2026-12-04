#pragma once
#include "asr/parakeet/mil_blob.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <string_view>

namespace dictate::parakeet {

// Reads the ANE_DICTATE_FAST_ANE=1 environment opt-in for native (approximate) ANE sigmoid/silu ops.
bool fast_ane_enabled();

// Which encoder layers wrap their LayerNorms in the x / max(0.25 * peak, 1) accumulator guard.
enum class LnGuard : uint8_t { All, L0Only, None };

// Reads ANE_DICTATE_UNGUARDED_LN: "1" drops the guard in all layers, "l0" keeps it on layer 0 only; anything
// else (and unset) keeps it everywhere. Only for checkpoints whose residual-stream gauge bounds sum(x^2).
LnGuard ln_guard_from_env();
// True when ANE_DICTATE_UNGUARDED_LN=1 opts every LayerNorm out of the peak guard.
bool unguarded_ln_enabled();
constexpr bool ln_is_guarded(LnGuard guard, int layer) {
    switch (guard) {
    case LnGuard::All:
        return true;
    case LnGuard::L0Only:
        return layer == 0;
    case LnGuard::None:
        return false;
    }
    return true;
}

// Minimal MIL 1.3 IR text builder for one ANE procedure, including optionally 0.25-peak guarded LayerNorm and
// overflow-proof polynomial sigmoid/silu alternatives to native ANE approximations.
class MilFunc {
    std::string body_;
    int next_id_ = 0;
    bool fast_ane_ = false;

    std::string fresh(const char *stem);
    void line(const std::string &s);

  public:
    explicit MilFunc(bool fast_ane = false);

    static std::string shape4(int a, int b, int c, int d);
    static std::string blob(uint64_t off);

    bool fast_ane() const { return fast_ane_; }

    std::string const_f16(const std::string &shape, uint64_t off, const char *stem = "c");
    std::string linear_weight(int out_c, int in_c, const MilBlob::WeightRef &ref, const char *stem = "w");

    // Scales channels with |x| > max_abs down to <= max_abs before an accumulation-bounded op and returns the scale.
    std::string peak_scale_down(const std::string &x, int c, int t, const char *inv_max_abs, std::string &safe_peak_out);
    // guarded = false emits the bare 1-op layer_norm: the caller vouches that sum(x^2) stays below 32,768.
    std::string layer_norm(const std::string &x, int c, int t, uint64_t g_off, uint64_t b_off, bool guarded = true);

    std::string conv1x1(const std::string &x, int out_c, int in_c, int t, const MilBlob::WeightRef &w_ref,
                        const std::string &bias_var = {});
    std::string dw_conv(const std::string &x, int c, int t, int kernel_w, uint64_t w_off, uint64_t b_off,
                        uint64_t scale_off = 0);

    std::string add(const std::string &sh, const std::string &a, const std::string &b);
    std::string add_scalar(const std::string &sh, const std::string &a, const char *lit);
    std::string mul(const std::string &sh, const std::string &a, const std::string &b);
    std::string mul_scalar(const std::string &sh, const std::string &a, const char *lit);
    std::string tanh_op(const std::string &sh, const std::string &a);

    // Overflow-proof, high-accuracy sigmoid on ANE: 0.5 * tanh(0.5 * x) + 0.5.
    std::string accurate_sigmoid(const std::string &sh, const std::string &x);
    std::string accurate_silu(const std::string &sh, const std::string &x);
    std::string native_sigmoid(const std::string &sh, const std::string &x);
    std::string sigmoid_op(const std::string &sh, const std::string &x);
    std::string silu_op(const std::string &sh, const std::string &x);

    std::string slice4(const std::string &x, std::array<int, 4> begin, std::array<int, 4> end);
    std::string reshape4(const std::string &x, int a, int b, int c, int d);
    std::string concat4(const std::string &sh, const std::string &a, const std::string &b, int axis);
    std::string matmul(const std::string &sh, const std::string &a, const std::string &b, bool tx, bool ty);
    std::string softmax(const std::string &sh, const std::string &x, int axis);

    std::string finish(std::string_view func_name, std::string_view params, std::string_view ret_var) const;
};

} // namespace dictate::parakeet
