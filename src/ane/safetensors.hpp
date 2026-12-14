#pragma once
#include "ane/fp16.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace dictate::ane_io {

inline constexpr size_t max_safetensors_header_bytes = 16ULL << 20;

struct SafetensorsEntry {
    std::string dtype;
    std::vector<int64_t> shape;
    size_t begin = 0, end = 0;
};

// Strictly parses and validates a safetensors JSON header against data_bytes payload length.
std::unordered_map<std::string, SafetensorsEntry>
parse_safetensors_header(std::string_view json_header, size_t data_bytes, const std::string &path);

// Checked element count product across shape (throws on negative dimensions or size_t overflow).
size_t safetensors_elem_count(const std::vector<int64_t> &shape, const std::string &path, const std::string &name);

// Read-only safetensors reader with strict JSON header validation and alignment-safe F16/F32 pread() reads.
// Widens validated F16 tensors via NEON into caller float32 vectors at model-load time.
class SafetensorsFile {
    std::string path_;
    int fd_ = -1;
    size_t file_size_ = 0;
    size_t data_offset_ = 0;
    std::unordered_map<std::string, SafetensorsEntry> entries_;

  public:
    explicit SafetensorsFile(const std::string &path);
    SafetensorsFile(const SafetensorsFile &) = delete;
    SafetensorsFile &operator=(const SafetensorsFile &) = delete;
    SafetensorsFile(SafetensorsFile &&o) noexcept;
    SafetensorsFile &operator=(SafetensorsFile &&o) noexcept;
    ~SafetensorsFile();

    bool contains(const std::string &name) const { return entries_.find(name) != entries_.end(); }
    // Returns the declared shape of name or throws if absent.
    const std::vector<int64_t> &shape_of(const std::string &name) const;
    // Reads the named F16 or F32 tensor into a contiguous float32 vector and marks it consumed; throws on NaN or Inf.
    std::vector<float> take_f32(const std::string &name, const std::vector<int64_t> &shape);
    // Reads the named I8 tensor into a contiguous int8 vector and marks it consumed.
    std::vector<int8_t> take_i8(const std::string &name, const std::vector<int64_t> &shape);
    // Reads the named U16 tensor into a contiguous uint16 vector and marks it consumed.
    std::vector<uint16_t> take_u16(const std::string &name, const std::vector<int64_t> &shape);
    void check_consumed() const;
};

} // namespace dictate::ane_io
