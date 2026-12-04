#pragma once
#include <arm_neon.h>
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace dictate::parakeet {

inline constexpr float fp16_min_normal = 0x1p-14f;

// True when no value is NaN or +-Inf (IEEE-754 binary32 exponent field all ones).
bool all_finite(const float *x, size_t n);

// Converts float32 values to IEEE FP16 via NEON into caller-provided `dst`. Returns false when a result is Inf or NaN
// (|x| >= 65520 or a non-finite source), which a weight loader must refuse.
bool to_f16(const float *src, float16_t *dst, size_t n);

// Widens IEEE FP16 values to float32 via NEON into caller-provided `dst`.
void f16_to_f32(const float16_t *src, float *dst, size_t n);

// Read-only safetensors reader with strict JSON header validation and alignment-safe F32 pread() reads.
class SafetensorsFile {
    struct Entry {
        std::string dtype;
        std::vector<int64_t> shape;
        size_t begin = 0, end = 0;
    };

    std::string path_;
    int fd_ = -1;
    size_t file_size_ = 0;
    size_t data_offset_ = 0;
    std::unordered_map<std::string, Entry> entries_;

  public:
    explicit SafetensorsFile(const std::string &path);
    SafetensorsFile(const SafetensorsFile &) = delete;
    SafetensorsFile &operator=(const SafetensorsFile &) = delete;
    SafetensorsFile(SafetensorsFile &&o) noexcept;
    SafetensorsFile &operator=(SafetensorsFile &&o) noexcept;
    ~SafetensorsFile();

    bool contains(const std::string &name) const { return entries_.find(name) != entries_.end(); }
    // Reads the named float32 tensor into a contiguous vector and marks it consumed; throws on NaN or Inf values.
    std::vector<float> take_f32(const std::string &name, const std::vector<int64_t> &shape);
    void check_consumed() const;
};

} // namespace dictate::parakeet
