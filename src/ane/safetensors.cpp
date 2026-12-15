#include "ane/safetensors.hpp"
#include "core/json.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>

namespace dictate::ane_io {
namespace {

template <typename T>
const T *aligned_view_or_copy(const uint8_t *raw, size_t elems, std::vector<T> &owned_fallback, const T *&check_ptr) {
    if ((reinterpret_cast<uintptr_t>(raw) % alignof(T)) == 0) {
        owned_fallback.clear();
        const T *view_ptr = reinterpret_cast<const T *>(raw);
        check_ptr = view_ptr;
        return view_ptr;
    }
    owned_fallback.resize(elems);
    if (elems)
        std::memcpy(owned_fallback.data(), raw, elems * sizeof(T));
    check_ptr = owned_fallback.data();
    return nullptr;
}

} // namespace

MappedFile::MappedFile(const std::string &path) {
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0)
        throw std::runtime_error(path + ": " + std::strerror(errno));
    struct stat st {};
    if (::fstat(fd, &st) != 0) {
        const int err = errno;
        ::close(fd);
        throw std::runtime_error(path + ": " + std::strerror(err));
    }
    if (!S_ISREG(st.st_mode) || st.st_size <= 0) {
        ::close(fd);
        throw std::runtime_error(path + ": not a non-empty regular file");
    }
    const size_t len = size_t(st.st_size);
    void *ptr = ::mmap(nullptr, len, PROT_READ, MAP_PRIVATE, fd, 0);
    const int mmap_err = errno;
    ::close(fd);
    if (ptr == MAP_FAILED)
        throw std::runtime_error(path + ": mmap failed: " + std::strerror(mmap_err));
    data_ = static_cast<const uint8_t *>(ptr);
    size_ = len;
}

MappedFile::~MappedFile() {
    if (data_)
        ::munmap(const_cast<uint8_t *>(data_), size_);
}

MappedFile::MappedFile(MappedFile &&o) noexcept
    : data_(std::exchange(o.data_, nullptr)), size_(std::exchange(o.size_, 0)) {}

MappedFile &MappedFile::operator=(MappedFile &&o) noexcept {
    if (this != &o) {
        if (data_)
            ::munmap(const_cast<uint8_t *>(data_), size_);
        data_ = std::exchange(o.data_, nullptr);
        size_ = std::exchange(o.size_, 0);
    }
    return *this;
}

size_t safetensors_elem_count(const std::vector<int64_t> &shape, const std::string &path, const std::string &name) {
    size_t elems = 1;
    for (const int64_t d : shape) {
        if (d < 0 || (d > 0 && elems > std::numeric_limits<size_t>::max() / size_t(d)))
            throw std::runtime_error(path + ": invalid shape for " + name);
        elems *= size_t(d);
    }
    return elems;
}

std::unordered_map<std::string, SafetensorsEntry>
parse_safetensors_header(std::string_view json_header, size_t data_bytes, const std::string &path) {
    std::unordered_map<std::string, SafetensorsEntry> entries;
    JsonReader jp(json_header, path);
    jp.expect('{');
    if (!jp.try_consume('}')) {
        for (;;) {
            const std::string key = jp.read_string();
            jp.expect(':');
            if (key == "__metadata__") {
                jp.skip_value();
            } else {
                SafetensorsEntry e{};
                bool has_dtype = false, has_shape = false, has_offsets = false;
                jp.expect('{');
                if (!jp.try_consume('}')) {
                    for (;;) {
                        const std::string field = jp.read_string();
                        jp.expect(':');
                        if (field == "dtype") {
                            e.dtype = jp.read_string();
                            has_dtype = true;
                        } else if (field == "shape") {
                            jp.expect('[');
                            if (!jp.try_consume(']')) {
                                for (;;) {
                                    const uint64_t dim = jp.read_u64();
                                    if (dim > uint64_t(std::numeric_limits<int64_t>::max()))
                                        throw std::runtime_error(path + ": shape dimension overflow");
                                    e.shape.push_back(int64_t(dim));
                                    if (jp.try_consume(']'))
                                        break;
                                    jp.expect(',');
                                }
                            }
                            has_shape = true;
                        } else if (field == "data_offsets") {
                            jp.expect('[');
                            const uint64_t b = jp.read_u64();
                            jp.expect(',');
                            const uint64_t end = jp.read_u64();
                            jp.expect(']');
                            if (b > end || end > data_bytes)
                                throw std::runtime_error(path + ": tensor " + key + " offsets out of range");
                            e.begin = size_t(b);
                            e.end = size_t(end);
                            has_offsets = true;
                        } else {
                            jp.skip_value();
                        }
                        if (jp.try_consume('}'))
                            break;
                        jp.expect(',');
                    }
                }
                if (!has_dtype || !has_shape || !has_offsets)
                    throw std::runtime_error(path + ": incomplete metadata for " + key);
                if (!entries.emplace(key, std::move(e)).second)
                    throw std::runtime_error(path + ": duplicate tensor " + key);
            }
            if (jp.try_consume('}'))
                break;
            jp.expect(',');
        }
    }
    jp.expect_eof();
    return entries;
}

SafetensorsFile::SafetensorsFile(const std::string &path)
    : SafetensorsFile(path, std::make_shared<MappedFile>(path)) {}

SafetensorsFile::SafetensorsFile(const std::string &path, std::shared_ptr<const MappedFile> file)
    : path_(path), file_(std::move(file)) {
    if (!file_ || file_->size() < 8)
        throw std::runtime_error(path_ + ": not a valid safetensors file");
    const uint8_t *base = file_->data();
    const size_t fsize = file_->size();
    uint64_t header_len = 0;
    std::memcpy(&header_len, base, sizeof(header_len));
    if (header_len == 0 || header_len > max_safetensors_header_bytes || header_len > fsize - 8)
        throw std::runtime_error(path_ + ": invalid safetensors header length");
    data_offset_ = 8 + size_t(header_len);
    const std::string_view hdr(reinterpret_cast<const char *>(base + 8), size_t(header_len));
    entries_ = parse_safetensors_header(hdr, fsize - data_offset_, path_);
}

std::unordered_map<std::string, SafetensorsEntry>::iterator
SafetensorsFile::find_checked(const std::string &name, const std::vector<int64_t> &shape, const char *expected_dtype,
                              size_t elem_bytes, size_t &elems_out) {
    const auto it = entries_.find(name);
    if (it == entries_.end())
        throw std::runtime_error(path_ + ": missing " + name);
    const SafetensorsEntry &e = it->second;
    if (e.shape != shape)
        throw std::runtime_error(path_ + ": " + name + " has unexpected shape");
    if (expected_dtype && e.dtype != expected_dtype)
        throw std::runtime_error(path_ + ": " + name + " is not " + expected_dtype + " (got " + e.dtype + ")");
    elems_out = safetensors_elem_count(shape, path_, name);
    if (elem_bytes > 0 &&
        (elems_out > std::numeric_limits<size_t>::max() / elem_bytes || (e.end - e.begin) != elems_out * elem_bytes))
        throw std::runtime_error(path_ + ": byte size mismatch for " + name);
    return it;
}

const std::string &SafetensorsFile::dtype_of(const std::string &name) const {
    const auto it = entries_.find(name);
    if (it == entries_.end())
        throw std::runtime_error(path_ + ": missing " + name);
    return it->second.dtype;
}

const std::vector<int64_t> &SafetensorsFile::shape_of(const std::string &name) const {
    const auto it = entries_.find(name);
    if (it == entries_.end())
        throw std::runtime_error(path_ + ": missing " + name);
    return it->second.shape;
}

const int8_t *SafetensorsFile::take_i8_view(const std::string &name, const std::vector<int64_t> &shape) {
    size_t elems = 0;
    const auto it = find_checked(name, shape, "I8", sizeof(int8_t), elems);
    const int8_t *ptr = reinterpret_cast<const int8_t *>(file_->data() + data_offset_ + it->second.begin);
    entries_.erase(it);
    return ptr;
}

const float *SafetensorsFile::take_f32_scale_view(const std::string &name, const std::vector<int64_t> &shape,
                                                  std::vector<float> &owned_fallback) {
    size_t elems = 0;
    const auto it = find_checked(name, shape, "F32", sizeof(float), elems);
    const float *check_ptr = nullptr;
    const float *view_ptr =
        aligned_view_or_copy(file_->data() + data_offset_ + it->second.begin, elems, owned_fallback, check_ptr);
    for (size_t i = 0; i < elems; ++i) {
        if (!std::isfinite(check_ptr[i]) || check_ptr[i] < 0.f)
            throw std::runtime_error(path_ + ": invalid Matrix8 scale in " + name);
    }
    entries_.erase(it);
    return view_ptr;
}

const float16_t *SafetensorsFile::take_f16_view(const std::string &name, const std::vector<int64_t> &shape,
                                                std::vector<float16_t> &owned_fallback) {
    size_t elems = 0;
    const auto it = find_checked(name, shape, "F16", sizeof(float16_t), elems);
    const float16_t *check_ptr = nullptr;
    const float16_t *view_ptr =
        aligned_view_or_copy(file_->data() + data_offset_ + it->second.begin, elems, owned_fallback, check_ptr);
    if (!all_finite_f16(check_ptr, elems))
        throw std::runtime_error(path_ + ": non-finite values in " + name);
    entries_.erase(it);
    return view_ptr;
}

std::vector<float> SafetensorsFile::take_f32(const std::string &name, const std::vector<int64_t> &shape) {
    size_t elems = 0;
    const auto it = find_checked(name, shape, nullptr, 0, elems);
    const SafetensorsEntry &e = it->second;
    const uint8_t *raw = file_->data() + data_offset_ + e.begin;
    std::vector<float> out(elems);
    if (e.dtype == "F16") {
        if (elems > std::numeric_limits<size_t>::max() / sizeof(float16_t) ||
            (e.end - e.begin) != elems * sizeof(float16_t))
            throw std::runtime_error(path_ + ": byte size mismatch for " + name);
        if ((reinterpret_cast<uintptr_t>(raw) % alignof(float16_t)) == 0) {
            const auto *h = reinterpret_cast<const float16_t *>(raw);
            if (!all_finite_f16(h, elems))
                throw std::runtime_error(path_ + ": non-finite values in " + name);
            f16_to_f32(h, out.data(), elems);
        } else {
            std::array<float16_t, 4096> chunk{};
            for (size_t off = 0; off < elems; off += chunk.size()) {
                const size_t n = std::min(chunk.size(), elems - off);
                std::memcpy(chunk.data(), raw + off * sizeof(float16_t), n * sizeof(float16_t));
                if (!all_finite_f16(chunk.data(), n))
                    throw std::runtime_error(path_ + ": non-finite values in " + name);
                f16_to_f32(chunk.data(), out.data() + off, n);
            }
        }
    } else if (e.dtype == "F32") {
        if (elems > std::numeric_limits<size_t>::max() / sizeof(float) || (e.end - e.begin) != elems * sizeof(float))
            throw std::runtime_error(path_ + ": byte size mismatch for " + name);
        if (elems)
            std::memcpy(out.data(), raw, elems * sizeof(float));
        if (!all_finite(out.data(), out.size()))
            throw std::runtime_error(path_ + ": non-finite values in " + name);
    } else {
        throw std::runtime_error(path_ + ": " + name + " is not F16 or F32 (got " + e.dtype + ")");
    }
    entries_.erase(it);
    return out;
}

std::vector<int8_t> SafetensorsFile::take_i8(const std::string &name, const std::vector<int64_t> &shape) {
    size_t elems = 0;
    const auto it = find_checked(name, shape, "I8", sizeof(int8_t), elems);
    std::vector<int8_t> out(elems);
    if (elems)
        std::memcpy(out.data(), file_->data() + data_offset_ + it->second.begin, elems);
    entries_.erase(it);
    return out;
}

std::vector<uint16_t> SafetensorsFile::take_u16(const std::string &name, const std::vector<int64_t> &shape) {
    size_t elems = 0;
    const auto it = find_checked(name, shape, "U16", sizeof(uint16_t), elems);
    std::vector<uint16_t> out(elems);
    if (elems)
        std::memcpy(out.data(), file_->data() + data_offset_ + it->second.begin, elems * sizeof(uint16_t));
    entries_.erase(it);
    return out;
}

void SafetensorsFile::check_consumed() const {
    if (!entries_.empty())
        throw std::runtime_error(path_ + ": unexpected tensor " + entries_.begin()->first);
}

} // namespace dictate::ane_io
