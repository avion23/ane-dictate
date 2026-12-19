#pragma once
#include "ane/fp16.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace dictate::ane_io {

inline constexpr size_t max_safetensors_header_bytes = 16ULL << 20;

// Read-only RAII POSIX mmap wrapper (non-copyable, movable). Clean file-backed pages stay out of dirty phys_footprint.
class MappedFile {
    const uint8_t *data_ = nullptr;
    size_t size_ = 0;

  public:
    MappedFile() = default;
    explicit MappedFile(const std::string &path);
    ~MappedFile();

    MappedFile(const MappedFile &) = delete;
    MappedFile &operator=(const MappedFile &) = delete;
    MappedFile(MappedFile &&o) noexcept;
    MappedFile &operator=(MappedFile &&o) noexcept;

    const uint8_t *data() const noexcept { return data_; }
    size_t size() const noexcept { return size_; }
    bool empty() const noexcept { return data_ == nullptr || size_ == 0; }

    // Page-cache lifecycle hints: prefaults hot resident decoder weights off the critical path (WILLNEED + PTE fault)
    // and releases clean resident pages on idle / memory-pressure trim without unmapping views (DONTNEED).
    void advise_willneed(size_t offset = 0, size_t length = 0) const noexcept;
    void fault_pages_only(size_t offset = 0, size_t length = 0) const noexcept;
    void prefault_pages(size_t offset = 0, size_t length = 0) const noexcept;
    void advise_dontneed(size_t offset = 0, size_t length = 0) const noexcept;
};

// Issues asynchronous kernel file-cache read-ahead (F_RDADVISE on Darwin) without mapping pages into address space.
void readahead_file(const std::string &path) noexcept;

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

// Read-only mmap-backed safetensors reader with strict JSON header validation, zero-copy aligned views,
// and alignment-safe F16/F32/I8/U16 extraction. Throws std::runtime_error on malformed metadata or non-finite floats.
class SafetensorsFile {
    void verify_entry_bytes(const SafetensorsEntry &e, size_t elems, size_t elem_bytes,
                            const std::string &name) const;
    const SafetensorsEntry &find_entry(const std::string &name) const;
    std::unordered_map<std::string, SafetensorsEntry>::iterator
    find_checked(const std::string &name, const std::vector<int64_t> &shape, const char *expected_dtype,
                 size_t elem_bytes, size_t &elems_out);

    std::string path_;
    std::shared_ptr<const MappedFile> file_;
    size_t data_offset_ = 0;
    std::unordered_map<std::string, SafetensorsEntry> entries_;

  public:
    explicit SafetensorsFile(const std::string &path);
    SafetensorsFile(const std::string &path, std::shared_ptr<const MappedFile> file);
    SafetensorsFile(const SafetensorsFile &) = delete;
    SafetensorsFile &operator=(const SafetensorsFile &) = delete;
    SafetensorsFile(SafetensorsFile &&o) noexcept = default;
    SafetensorsFile &operator=(SafetensorsFile &&o) noexcept = default;
    ~SafetensorsFile() = default;

    const std::shared_ptr<const MappedFile> &mapped_file() const noexcept { return file_; }
    bool contains(const std::string &name) const { return entries_.find(name) != entries_.end(); }
    const std::string &dtype_of(const std::string &name) const;
    const std::vector<int64_t> &shape_of(const std::string &name) const;

    // Zero-copy views into mapped_file() when aligned (populating owned_fallback and returning nullptr if unaligned).
    const int8_t *take_i8_view(const std::string &name, const std::vector<int64_t> &shape);
    const uint8_t *take_u8_view(const std::string &name, const std::vector<int64_t> &shape);
    const float *take_f32_scale_view(const std::string &name, const std::vector<int64_t> &shape,
                                     std::vector<float> &owned_fallback);
    const float16_t *take_f16_view(const std::string &name, const std::vector<int64_t> &shape,
                                   std::vector<float16_t> &owned_fallback);

    // Owned copies (widens validated F16 tensors via NEON into float32; throws on NaN or Inf).
    std::vector<float> take_f32(const std::string &name, const std::vector<int64_t> &shape);
    std::vector<int8_t> take_i8(const std::string &name, const std::vector<int64_t> &shape);
    std::vector<uint16_t> take_u16(const std::string &name, const std::vector<int64_t> &shape);
    void check_consumed() const;
};

} // namespace dictate::ane_io
