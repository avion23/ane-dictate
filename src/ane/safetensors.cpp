#include "ane/safetensors.hpp"
#include "core/json.hpp"

#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>

namespace dictate::ane_io {
namespace {

void pread_exact(int fd, void *dst, size_t bytes, size_t offset, const char *what) {
    auto *p = static_cast<uint8_t *>(dst);
    size_t done = 0;
    while (done < bytes) {
        const ssize_t got = ::pread(fd, p + done, bytes - done, off_t(offset + done));
        if (got < 0) {
            if (errno == EINTR)
                continue;
            throw std::runtime_error(std::string(what) + ": " + std::strerror(errno));
        }
        if (got == 0)
            throw std::runtime_error(std::string(what) + ": unexpected EOF");
        done += size_t(got);
    }
}

} // namespace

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

SafetensorsFile::SafetensorsFile(const std::string &path) : path_(path) {
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0)
        throw std::runtime_error(path + ": " + std::strerror(errno));
    try {
        struct stat st {};
        if (::fstat(fd_, &st) != 0)
            throw std::runtime_error(path + ": " + std::strerror(errno));
        if (!S_ISREG(st.st_mode) || st.st_size < 8)
            throw std::runtime_error(path + ": not a valid safetensors file");
        file_size_ = size_t(st.st_size);

        uint64_t header_len = 0;
        pread_exact(fd_, &header_len, sizeof(header_len), 0, path.c_str());
        if (header_len == 0 || header_len > max_safetensors_header_bytes || header_len > file_size_ - 8)
            throw std::runtime_error(path + ": invalid safetensors header length");
        data_offset_ = 8 + size_t(header_len);
        const size_t data_bytes = file_size_ - data_offset_;

        std::string header(size_t(header_len), '\0');
        pread_exact(fd_, header.data(), size_t(header_len), 8, path.c_str());
        entries_ = parse_safetensors_header(header, data_bytes, path);
    } catch (...) {
        ::close(fd_);
        fd_ = -1;
        file_size_ = 0;
        throw;
    }
}

SafetensorsFile::SafetensorsFile(SafetensorsFile &&o) noexcept
    : path_(std::move(o.path_)), fd_(std::exchange(o.fd_, -1)), file_size_(std::exchange(o.file_size_, 0)),
      data_offset_(std::exchange(o.data_offset_, 0)), entries_(std::move(o.entries_)) {}

SafetensorsFile &SafetensorsFile::operator=(SafetensorsFile &&o) noexcept {
    if (this != &o) {
        if (fd_ >= 0)
            ::close(fd_);
        path_ = std::move(o.path_);
        fd_ = std::exchange(o.fd_, -1);
        file_size_ = std::exchange(o.file_size_, 0);
        data_offset_ = std::exchange(o.data_offset_, 0);
        entries_ = std::move(o.entries_);
    }
    return *this;
}

SafetensorsFile::~SafetensorsFile() {
    if (fd_ >= 0)
        ::close(fd_);
}

const std::vector<int64_t> &SafetensorsFile::shape_of(const std::string &name) const {
    const auto it = entries_.find(name);
    if (it == entries_.end())
        throw std::runtime_error(path_ + ": missing " + name);
    return it->second.shape;
}

std::vector<float> SafetensorsFile::take_f32(const std::string &name, const std::vector<int64_t> &shape) {
    const auto it = entries_.find(name);
    if (it == entries_.end())
        throw std::runtime_error(path_ + ": missing " + name);
    const SafetensorsEntry &e = it->second;
    if (e.shape != shape)
        throw std::runtime_error(path_ + ": " + name + " has unexpected shape");
    const size_t elems = safetensors_elem_count(shape, path_, name);
    std::vector<float> out(elems);
    if (e.dtype == "F16") {
        if (elems > std::numeric_limits<size_t>::max() / sizeof(float16_t) ||
            (e.end - e.begin) != elems * sizeof(float16_t))
            throw std::runtime_error(path_ + ": byte size mismatch for " + name);
        std::vector<float16_t> raw(elems);
        if (elems)
            pread_exact(fd_, raw.data(), elems * sizeof(float16_t), data_offset_ + e.begin, name.c_str());
        if (!all_finite_f16(raw.data(), raw.size()))
            throw std::runtime_error(path_ + ": non-finite values in " + name);
        f16_to_f32(raw.data(), out.data(), elems);
    } else if (e.dtype == "F32") {
        if (elems > std::numeric_limits<size_t>::max() / sizeof(float) || (e.end - e.begin) != elems * sizeof(float))
            throw std::runtime_error(path_ + ": byte size mismatch for " + name);
        if (elems)
            pread_exact(fd_, out.data(), elems * sizeof(float), data_offset_ + e.begin, name.c_str());
        if (!all_finite(out.data(), out.size()))
            throw std::runtime_error(path_ + ": non-finite values in " + name);
    } else {
        throw std::runtime_error(path_ + ": " + name + " is not F16 or F32 (got " + e.dtype + ")");
    }
    entries_.erase(it);
    return out;
}

std::vector<int8_t> SafetensorsFile::take_i8(const std::string &name, const std::vector<int64_t> &shape) {
    const auto it = entries_.find(name);
    if (it == entries_.end())
        throw std::runtime_error(path_ + ": missing " + name);
    const SafetensorsEntry &e = it->second;
    if (e.shape != shape)
        throw std::runtime_error(path_ + ": " + name + " has unexpected shape");
    if (e.dtype != "I8")
        throw std::runtime_error(path_ + ": " + name + " is not I8 (got " + e.dtype + ")");
    const size_t elems = safetensors_elem_count(shape, path_, name);
    if ((e.end - e.begin) != elems)
        throw std::runtime_error(path_ + ": byte size mismatch for " + name);
    std::vector<int8_t> out(elems);
    if (elems)
        pread_exact(fd_, out.data(), elems, data_offset_ + e.begin, name.c_str());
    entries_.erase(it);
    return out;
}

std::vector<uint16_t> SafetensorsFile::take_u16(const std::string &name, const std::vector<int64_t> &shape) {
    const auto it = entries_.find(name);
    if (it == entries_.end())
        throw std::runtime_error(path_ + ": missing " + name);
    const SafetensorsEntry &e = it->second;
    if (e.shape != shape)
        throw std::runtime_error(path_ + ": " + name + " has unexpected shape");
    if (e.dtype != "U16")
        throw std::runtime_error(path_ + ": " + name + " is not U16 (got " + e.dtype + ")");
    const size_t elems = safetensors_elem_count(shape, path_, name);
    if (elems > std::numeric_limits<size_t>::max() / sizeof(uint16_t) || (e.end - e.begin) != elems * sizeof(uint16_t))
        throw std::runtime_error(path_ + ": byte size mismatch for " + name);
    std::vector<uint16_t> out(elems);
    if (elems)
        pread_exact(fd_, out.data(), elems * sizeof(uint16_t), data_offset_ + e.begin, name.c_str());
    entries_.erase(it);
    return out;
}

void SafetensorsFile::check_consumed() const {
    if (!entries_.empty())
        throw std::runtime_error(path_ + ": unexpected tensor " + entries_.begin()->first);
}

} // namespace dictate::ane_io
