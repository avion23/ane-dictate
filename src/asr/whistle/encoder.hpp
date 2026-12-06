#pragma once
#include "asr/whistle/frontend.hpp"

#include <ane/ane.hpp>
#include <cstdint>
#include <string>
#include <vector>

namespace whistle {
inline constexpr size_t dim = 512;

class Encoder {
  public:
    // One procedure of the compiled model: a clip of fewer than `frames` valid mel frames fits it.
    struct Bucket {
        size_t procedure, mel, valid, output, frames, capacity;
    };

  private:
    ane::session session_;
    std::vector<Bucket> buckets_; // by ascending frames; the last one is the whole 30 s
    std::vector<float> packed_;
    std::vector<uint16_t> mask_f16_, packed_f16_, planar_f16_;

  public:
    // Compiles DIR/encoder.mil with DIR/weight.bin as written by export.py.
    explicit Encoder(const std::string &dir);
    size_t capacity() const { return buckets_.back().capacity; }
    // mel [mels][frames] from Frontend, run in the smallest bucket that holds `valid` frames; writes [result][dim]
    // time-major into out, which needs capacity() rows. Throws std::runtime_error if a valid row is not finite.
    size_t operator()(const float *mel, size_t valid, float *out);
};
} // namespace whistle
