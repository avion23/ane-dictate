#pragma once
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace dictate::ane_io {

inline constexpr uint32_t blob_dtype_fp16 = 1;
inline constexpr uint32_t blob_dtype_int8 = 4;

// macOS `aned` verifyBundleAtPath hashes MILBlob files using a 32-bit length and rejects files >= 4 GiB - 1 byte.
inline constexpr size_t max_milblob_bytes = std::numeric_limits<uint32_t>::max();

// Canonical little-endian MILBlob v2 writer (64-byte header + 64-byte aligned 0xdeadbeef metadata/payload records)
// with per-output-channel symmetric Q8 quantization, FP16 outlier promotion, and 4 GiB - 1 byte `aned` cap enforcement.
class MilBlob {
    std::vector<uint8_t> buf_;
    uint32_t count_ = 0;

    void write_u32(size_t off, uint32_t v);
    void write_u64(size_t off, uint64_t v);
    uint64_t reserve_record(uint32_t dtype, size_t payload_bytes, size_t &data_start);

  public:
    struct WeightRef {
        uint64_t data_off = 0;
        uint64_t scale_off = 0; // non-zero when quantized (q8)
        bool quantized = false;
    };

    explicit MilBlob(size_t reserve_bytes = 0);

    uint64_t add_f16(const float *data, size_t n);
    uint64_t add_i8(const int8_t *data, size_t n);

    // Stores a [out_c][in_c] matrix either as FP16 or per-output-channel symmetric INT8 + FP16 scale,
    // automatically promoting outlier-heavy matrices (worst-row rel-L2 > 4%) to FP16 so ANE W8A16 never degrades.
    WeightRef add_linear(const float *w, int out_c, int in_c, bool quantize, float mul_scale = 1.f);

    const void *data() const { return buf_.data(); }
    size_t size() const { return buf_.size(); }
    uint32_t count() const { return count_; }
};

} // namespace dictate::ane_io

namespace dictate::parakeet {
using ane_io::blob_dtype_fp16;
using ane_io::blob_dtype_int8;
using ane_io::max_milblob_bytes;
using ane_io::MilBlob;
} // namespace dictate::parakeet
