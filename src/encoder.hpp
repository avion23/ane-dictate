#pragma once
#include "frontend.hpp"

#include <ane/ane.hpp>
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
    ane_setup_times times_{};
    ane::session session_;
    std::vector<Bucket> buckets_; // by ascending frames; the last one is the whole 30 s
    size_t bucket_;
    std::vector<float> mask_, packed_, planar_;

  public:
    // Compiles DIR/encoder.mil with DIR/weight.bin as written by export.py.
    explicit Encoder(const std::string &dir);
    const ane_setup_times &setup() const { return times_; }
    const std::vector<Bucket> &buckets() const { return buckets_; }
    // The bucket of the last call, whose procedure stays selected on session().
    const Bucket &bucket() const { return buckets_[bucket_]; }
    size_t capacity() const { return buckets_.back().capacity; }
    ane::session &session() { return session_; }
    // mel [mels][frames] from Frontend, run in the smallest bucket that holds `valid` frames; writes [result][dim]
    // time-major into out, which needs capacity() rows.
    size_t operator()(const float *mel, size_t valid, float *out);
};
} // namespace whistle
