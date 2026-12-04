#include "asr/parakeet/mil_blob.hpp"
#include "asr/parakeet/safetensors.hpp"

#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <arm_neon.h>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace dictate::parakeet {
namespace {

MilBlob::WeightRef add_scaled_f16(MilBlob &blob, const float *w, size_t n, float mul_scale) {
    if (mul_scale == 1.f)
        return {blob.add_f16(w, n), 0, false};
    std::vector<float> scaled(n);
    vDSP_vsmul(w, 1, &mul_scale, scaled.data(), 1, n);
    return {blob.add_f16(scaled.data(), n), 0, false};
}

} // namespace

MilBlob::MilBlob(size_t reserve_bytes) {
    buf_.reserve(std::max<size_t>(reserve_bytes, 64));
    buf_.assign(64, 0);
    write_u32(4, 2); // MILBlob v2
}

void MilBlob::write_u32(size_t off, uint32_t v) { std::memcpy(buf_.data() + off, &v, sizeof(v)); }

void MilBlob::write_u64(size_t off, uint64_t v) { std::memcpy(buf_.data() + off, &v, sizeof(v)); }

uint64_t MilBlob::reserve_record(uint32_t dtype, size_t payload_bytes, size_t &data_start) {
    const size_t meta = (buf_.size() + 63) & ~size_t(63);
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

uint64_t MilBlob::add_f16(const float *data, size_t n) {
    if (n > 0 && !data)
        throw std::invalid_argument("parakeet-ane: null FP16 weight pointer");
    const size_t prev_size = buf_.size();
    const uint32_t prev_count = count_;
    size_t data_start = 0;
    const uint64_t meta = reserve_record(blob_dtype_fp16, n * sizeof(float16_t), data_start);
    // ANE computes in FP16: an Inf/NaN constant (also one produced by BatchNorm folding or a quantization scale)
    // would poison every evaluation, so refuse the model at load and roll back the header cleanly.
    if (!to_f16(data, reinterpret_cast<float16_t *>(buf_.data() + data_start), n)) {
        buf_.resize(prev_size);
        count_ = prev_count;
        write_u32(0, count_);
        throw std::runtime_error("parakeet-ane: model weights exceed the FP16 range");
    }
    return meta;
}

uint64_t MilBlob::add_i8(const int8_t *data, size_t n) {
    if (n > 0 && !data)
        throw std::invalid_argument("parakeet-ane: null INT8 weight pointer");
    size_t data_start = 0;
    const uint64_t meta = reserve_record(blob_dtype_int8, n, data_start);
    if (n > 0)
        std::memcpy(buf_.data() + data_start, data, n);
    return meta;
}

MilBlob::WeightRef MilBlob::add_linear(const float *w, int out_c, int in_c, bool quantize, float mul_scale) {
    if (out_c <= 0 || in_c <= 0 || !w)
        throw std::invalid_argument("parakeet-ane: invalid linear matrix shape or null pointer");
    const size_t n = size_t(out_c) * size_t(in_c);
    if (!std::isfinite(mul_scale) || !all_finite(w, n))
        throw std::runtime_error("parakeet-ane: model weights exceed the FP16 range");
    if (!quantize)
        return add_scaled_f16(*this, w, n, mul_scale);

    std::vector<int8_t> q(n);
    std::vector<float> scales(static_cast<size_t>(out_c));
    constexpr double max_rel_err_sq = 0.04 * 0.04;
    for (int o = 0; o < out_c; ++o) {
        const float *row = w + size_t(o) * size_t(in_c);
        int8_t *dst = q.data() + size_t(o) * size_t(in_c);
        float peak = 0.f;
        vDSP_maxmgv(row, 1, &peak, size_t(in_c));
        // The scale is stored as FP16. Flooring it at the smallest normal FP16 keeps tiny and all-zero rows from
        // a subnormal or zero scale (and a division by zero); quantizing against the FP16-rounded value makes
        // ANE's dequantized weights the ones chosen here.
        const float s = float(float16_t(std::max(peak * std::fabs(mul_scale) / 127.f, fp16_min_normal)));
        if (!std::isfinite(s))
            return add_scaled_f16(*this, w, n, mul_scale);
        scales[size_t(o)] = s;
        const float inv = mul_scale / s;
        double row_sq = 0.0, err_sq = 0.0;
        for (int i = 0; i < in_c; ++i) {
            const float target = row[i] * mul_scale;
            const int8_t qi = int8_t(std::clamp(std::nearbyint(row[i] * inv), -127.f, 127.f));
            dst[i] = qi;
            const double diff = double(target) - double(qi) * double(s);
            row_sq += double(target) * double(target);
            err_sq += diff * diff;
        }
        if (row_sq > 1e-12 && err_sq > max_rel_err_sq * row_sq)
            return add_scaled_f16(*this, w, n, mul_scale);
    }
    const uint64_t q_off = add_i8(q.data(), n);
    const uint64_t s_off = add_f16(scales.data(), size_t(out_c));
    return {q_off, s_off, true};
}

} // namespace dictate::parakeet
