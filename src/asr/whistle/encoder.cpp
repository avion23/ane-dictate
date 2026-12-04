#include "asr/whistle/encoder.hpp"

#include "asr/whistle/decoder.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace whistle {
namespace {
ane::session open(const std::string &dir) {
    const auto mil = read_binary(dir + "/encoder.mil"), blob = read_binary(dir + "/weight.bin");
    const ane_weight weight{"weight.bin", blob.data(), blob.size()};
    return ane::session(ane_program{mil.data(), mil.size(), &weight, 1});
}
size_t subsample(size_t frames) { return (((frames + 1) / 2 + 1) / 2 + 1) / 2; }
// Every procedure is a bucket: inputs mel [1][mels][frames] and valid [frames], and an output encoder
// [dim][1][capacity]; any other outputs are probes.
std::vector<Encoder::Bucket> inspect(ane::session &s) {
    std::vector<Encoder::Bucket> buckets;
    for (size_t p = 0; p < s.procedure_count(); ++p) {
        s.select_procedure(p);
        const size_t mel = s.tensor_index(ANE_INPUT, "mel"), valid = s.tensor_index(ANE_INPUT, "valid"),
                     output = s.tensor_index(ANE_OUTPUT, "encoder@output");
        const auto &m = s.info(ANE_INPUT, mel), &v = s.info(ANE_INPUT, valid), &o = s.info(ANE_OUTPUT, output);
        if (m.channels != 1 || m.height != mels || m.width < 2 || m.width > frames || v.elements != m.width ||
            o.channels != dim || o.height != 1 || o.width != subsample(m.width))
            throw std::runtime_error("compiled model does not have the Whistle encoder layout");
        buckets.push_back({p, mel, valid, output, m.width, o.width});
    }
    std::sort(buckets.begin(), buckets.end(), [](const auto &a, const auto &b) { return a.frames < b.frames; });
    if (buckets.empty() || buckets.back().frames != frames)
        throw std::runtime_error("compiled model has no 30 s encoder bucket");
    return buckets;
}
} // namespace

Encoder::Encoder(const std::string &dir)
    : session_(open(dir)), buckets_(inspect(session_)), mask_(frames), packed_(mels * frames),
      planar_(dim * capacity()) {
    session_.select_procedure(buckets_.back().procedure);
}

size_t Encoder::operator()(const float *mel, size_t valid, float *out) {
    if (!valid || valid >= frames)
        throw std::invalid_argument("valid mel frames out of range");
    const auto &b = *std::find_if(buckets_.begin(), buckets_.end(), [=](const Bucket &x) { return valid < x.frames; });
    std::fill_n(mask_.begin(), valid, 1.f);
    std::fill(mask_.begin() + ptrdiff_t(valid), mask_.begin() + ptrdiff_t(b.frames), 0.f);
    vDSP_mmov(mel, packed_.data(), b.frames, mels, frames, b.frames);
    session_.select_procedure(b.procedure);
    session_.write(b.mel, packed_.data(), mels * b.frames);
    session_.write(b.valid, mask_.data(), b.frames);
    session_.evaluate();
    session_.read(b.output, planar_.data(), dim * b.capacity);
    vDSP_mtrans(planar_.data(), 1, out, 1, b.capacity, dim);
    // FP16 overflow on the ANE would otherwise decode into arbitrary text.
    const size_t result = subsample(valid);
    float finite_check = 0;
    vDSP_sve(out, 1, &finite_check, result * dim);
    if (!std::isfinite(finite_check))
        throw std::runtime_error("non-finite Whistle encoder output");
    return result;
}
} // namespace whistle
