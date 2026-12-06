#include "asr/whistle/encoder.hpp"

#include "ane/fp16.hpp"
#include "asr/whistle/decoder.hpp"

#include <algorithm>
#include <stdexcept>

namespace whistle {
namespace {
ane::session open(const std::string &dir) {
    const auto mil = read_binary(dir + "/encoder.mil"), blob = read_binary(dir + "/weight.bin");
    const ane_weight weight{"weight.bin", blob.data(), blob.size()};
    return ane::session(ane_program{mil.data(), mil.size(), &weight, 1});
}
size_t subsample(size_t frames) { return (((frames + 1) / 2 + 1) / 2 + 1) / 2; }
// Every procedure is a bucket: FP16 inputs mel [1][mels][frames] and valid [frames], and FP16 output encoder
// [dim][1][capacity]; any other outputs are probes.
std::vector<Encoder::Bucket> inspect(ane::session &s) {
    std::vector<Encoder::Bucket> buckets;
    for (size_t p = 0; p < s.procedure_count(); ++p) {
        s.select_procedure(p);
        const size_t mel = s.tensor_index(ANE_INPUT, "mel"), valid = s.tensor_index(ANE_INPUT, "valid"),
                     output = s.tensor_index(ANE_OUTPUT, "encoder@output");
        const auto &m = s.info(ANE_INPUT, mel), &v = s.info(ANE_INPUT, valid), &o = s.info(ANE_OUTPUT, output);
        if (m.dtype != ANE_FP16 || v.dtype != ANE_FP16 || o.dtype != ANE_FP16 || m.channels != 1 ||
            m.height != mels || m.width < 2 || m.width > frames || v.elements != m.width || o.channels != dim ||
            o.height != 1 || o.width != subsample(m.width))
            throw std::runtime_error("compiled model does not have the Whistle FP16 encoder layout");
        buckets.push_back({p, mel, valid, output, m.width, o.width});
    }
    std::sort(buckets.begin(), buckets.end(), [](const auto &a, const auto &b) { return a.frames < b.frames; });
    if (buckets.empty() || buckets.back().frames != frames)
        throw std::runtime_error("compiled model has no 30 s encoder bucket");
    return buckets;
}
} // namespace

Encoder::Encoder(const std::string &dir)
    : session_(open(dir)), buckets_(inspect(session_)), packed_(mels * frames), mask_f16_(frames),
      packed_f16_(mels * frames), planar_f16_(dim * capacity()) {
    session_.select_procedure(buckets_.back().procedure);
}

size_t Encoder::operator()(const float *mel, size_t valid, float *out) {
    if (!valid || valid >= frames)
        throw std::invalid_argument("valid mel frames out of range");
    const auto &b = *std::find_if(buckets_.begin(), buckets_.end(), [=](const Bucket &x) { return valid < x.frames; });
    constexpr uint16_t f16_zero = 0x0000u;
    constexpr uint16_t f16_one = 0x3C00u;
    std::fill_n(mask_f16_.begin(), valid, f16_one);
    std::fill(mask_f16_.begin() + ptrdiff_t(valid), mask_f16_.begin() + ptrdiff_t(b.frames), f16_zero);
    vDSP_mmov(mel, packed_.data(), b.frames, mels, frames, b.frames);
    if (!dictate::ane_io::to_f16_bits(packed_.data(), packed_f16_.data(), mels * b.frames))
        throw std::runtime_error("Whistle mel features exceeded FP16 range");
    session_.select_procedure(b.procedure);
    session_.write_f16(b.mel, packed_f16_.data(), mels * b.frames);
    session_.write_f16(b.valid, mask_f16_.data(), b.frames);
    session_.evaluate();
    session_.read_f16(b.output, planar_f16_.data(), dim * b.capacity);
    const size_t result = subsample(valid);
    if (!dictate::ane_io::transpose_planar_f16_bits_to_row_checked(planar_f16_.data(), b.capacity, dim, result, out))
        throw std::runtime_error("non-finite Whistle encoder output");
    return result;
}
} // namespace whistle
