#include "asr/int8_gemv.hpp"

#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <arm_neon.h>
#include <cstring>
#include <dispatch/dispatch.h>
#include <sys/sysctl.h>

namespace dictate::simd {
namespace {
template <size_t R, bool HasBias>
void dot_rows8(const int8_t *w, const float *scale, const float *bias, const int8_t *x, float x_scale, size_t cols,
               float *y) {
    int32x4_t acc[R][4];
    for (auto &row : acc)
        for (auto &v : row)
            v = vdupq_n_s32(0);
    size_t c = 0;
    for (; c + 64 <= cols; c += 64) {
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
    for (; c < cols; c += 16) {
        const int8x16_t x0 = vld1q_s8(x + c);
        for (size_t r = 0; r < R; ++r)
            acc[r][0] = vdotq_s32(acc[r][0], vld1q_s8(w + r * cols + c), x0);
    }
    for (size_t r = 0; r < R; ++r) {
        const int32_t sum = vaddvq_s32(vaddq_s32(vaddq_s32(acc[r][0], acc[r][1]), vaddq_s32(acc[r][2], acc[r][3])));
        const float prod = float(sum) * (scale[r] * x_scale);
        if constexpr (HasBias)
            y[r] = bias[r] + prod;
        else
            y[r] = prod;
    }
}

struct Job {
    const Matrix8 *m;
    const int8_t *x;
    float x_scale;
    float *y;
    size_t share;
};

template <bool HasBias> void run_lane(void *ctx, size_t lane) {
    const auto &p = *static_cast<const Job *>(ctx);
    const auto &m = *p.m;
    size_t r = lane * p.share;
    const size_t end = std::min(m.rows, r + p.share);
    const float *bias = HasBias ? m.bias.data() : nullptr;
    for (; r + 8 <= end; r += 8)
        dot_rows8<8, HasBias>(m.w.data() + r * m.cols, m.scale.data() + r, HasBias ? bias + r : nullptr, p.x, p.x_scale,
                              m.cols, p.y + r);
    for (; r + 4 <= end; r += 4)
        dot_rows8<4, HasBias>(m.w.data() + r * m.cols, m.scale.data() + r, HasBias ? bias + r : nullptr, p.x, p.x_scale,
                              m.cols, p.y + r);
    for (; r < end; ++r)
        dot_rows8<1, HasBias>(m.w.data() + r * m.cols, m.scale.data() + r, HasBias ? bias + r : nullptr, p.x, p.x_scale,
                              m.cols, p.y + r);
}
} // namespace

float quantize_vec(const float *x, int8_t *q, size_t n) {
    float peak = 0;
    vDSP_maxmgv(x, 1, &peak, n);
    // Below this 127 / peak nears overflow: the codes would saturate (the negative peak to -128) and lose their
    // ratios. Such a vector contributes nothing at float32 resolution, so it quantizes as zero. NaN is not below.
    constexpr float min_peak = 0x1p-100f;
    if (peak < min_peak) {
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

Matrix8 quantize_matrix(const float *w, const float *bias, size_t rows, size_t cols) {
    Matrix8 m{};
    m.rows = rows;
    m.cols = cols;
    m.w.resize(rows * cols);
    m.scale.resize(rows);
    if (bias)
        m.bias.assign(bias, bias + rows);
    for (size_t r = 0; r < rows; ++r)
        m.scale[r] = quantize_vec(w + r * cols, m.w.data() + r * cols, cols);
    return m;
}

void dequantize_row(const Matrix8 &m, size_t row, float *out) {
    const int8_t *src = m.w.data() + row * m.cols;
    const float s = m.scale[row];
    if (s == 0.f) {
        std::fill_n(out, m.cols, 0.f);
        return;
    }
    const float32x4_t vs = vdupq_n_f32(s);
    for (size_t c = 0; c < m.cols; c += 16) {
        const int8x16_t v8 = vld1q_s8(src + c);
        const int16x8_t lo16 = vmovl_s8(vget_low_s8(v8));
        const int16x8_t hi16 = vmovl_s8(vget_high_s8(v8));
        vst1q_f32(out + c, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))), vs));
        vst1q_f32(out + c + 4, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16))), vs));
        vst1q_f32(out + c + 8, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))), vs));
        vst1q_f32(out + c + 12, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16))), vs));
    }
}

// Waking GCD workers costs tens of microseconds, more than a whole GEMV below this many weights takes on the calling
// core (the 2560 x 640 LSTM gate matrices take about 20 us inline). Past 4 lanes (one P-cluster) inter-cluster
// wake-ups outweigh the shorter shares even for the 8193 x 640 vocabulary head.
constexpr size_t parallel_min_weights = size_t(2) << 20;
constexpr size_t max_lanes = 4;

void gemv8(const Matrix8 &m, const int8_t *x, float x_scale, float *y, size_t lanes) {
    if (x_scale == 0.f) {
        if (!m.bias.empty())
            std::copy_n(m.bias.data(), m.rows, y);
        else
            std::fill_n(y, m.rows, 0.f);
        return;
    }
    lanes = m.rows * m.cols >= parallel_min_weights ? std::clamp<size_t>(lanes, 1, max_lanes) : 1;
    Job job{&m, x, x_scale, y, (m.rows + lanes - 1) / lanes};
    const auto fn = m.bias.empty() ? &run_lane<false> : &run_lane<true>;
    if (lanes == 1)
        return fn(&job, 0);
    dispatch_apply_f(lanes, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), &job, fn);
}

size_t perf_lanes() {
    uint32_t cores = 1;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.physicalcpu", &cores, &sz, nullptr, 0) != 0)
        cores = 1;
    return std::clamp<size_t>(cores, 1, 6);
}
} // namespace dictate::simd
