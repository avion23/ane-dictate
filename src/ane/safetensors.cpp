#include "ane/safetensors.hpp"
#include "core/json.hpp"

#include <algorithm>
#include <arm_neon.h>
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

void issue_fd_readahead(int fd, size_t len) noexcept {
#if defined(F_RDADVISE)
    constexpr size_t kMaxChunk = 256ULL << 20;
    size_t off = 0;
    while (off < len) {
        const size_t step = std::min(kMaxChunk, len - off);
        struct radvisory ra {};
        ra.ra_offset = static_cast<off_t>(off);
        ra.ra_count = static_cast<int>(step);
        if (::fcntl(fd, F_RDADVISE, &ra) != 0)
            break;
        off += step;
    }
#else
    (void)fd;
    (void)len;
#endif
}

} // namespace

void readahead_file(const std::string &path) noexcept {
    if (path.empty())
        return;
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0)
        return;
    struct stat st {};
    if (::fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0)
        issue_fd_readahead(fd, static_cast<size_t>(st.st_size));
    ::close(fd);
}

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
    issue_fd_readahead(fd, len);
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

namespace {
void apply_madvise(const uint8_t *base, size_t total, size_t offset, size_t length, int advice) noexcept {
    if (!base || total == 0 || offset >= total)
        return;
    const size_t raw_len = (length == 0 || length > total - offset) ? (total - offset) : length;
    const long ps_raw = ::sysconf(_SC_PAGESIZE);
    const size_t ps = ps_raw > 0 ? size_t(ps_raw) : size_t(4096);
    const uintptr_t start_addr = reinterpret_cast<uintptr_t>(base + offset) & ~(ps - 1u);
    const uintptr_t base_addr = reinterpret_cast<uintptr_t>(base);
    const uintptr_t clamped_start = start_addr < base_addr ? base_addr : start_addr;
    const uintptr_t end_addr = reinterpret_cast<uintptr_t>(base + offset + raw_len);
    const size_t len = end_addr > clamped_start ? size_t(end_addr - clamped_start) : 0;
    if (len > 0)
        (void)::madvise(reinterpret_cast<void *>(clamped_start), len, advice);
}
} // namespace

void MappedFile::advise_willneed(size_t offset, size_t length) const noexcept {
    apply_madvise(data_, size_, offset, length, MADV_WILLNEED);
}

void MappedFile::fault_pages_only(size_t offset, size_t length) const noexcept {
    if (!data_ || size_ == 0 || offset >= size_)
        return;
    const size_t raw_len = (length == 0 || length > size_ - offset) ? (size_ - offset) : length;
    const long ps_raw = ::sysconf(_SC_PAGESIZE);
    const size_t ps = ps_raw > 0 ? size_t(ps_raw) : size_t(4096);
    const size_t end = offset + raw_len;
    volatile uint8_t sink = 0;
    for (size_t pos = offset; pos < end; pos += ps)
        sink = static_cast<uint8_t>(sink ^ data_[pos]);
    sink = static_cast<uint8_t>(sink ^ data_[end - 1]);
    (void)sink;
}

void MappedFile::prefault_pages(size_t offset, size_t length) const noexcept {
    if (!data_ || size_ == 0 || offset >= size_)
        return;
    const size_t raw_len = (length == 0 || length > size_ - offset) ? (size_ - offset) : length;
    advise_willneed(offset, raw_len);
    fault_pages_only(offset, raw_len);
}

void MappedFile::advise_dontneed(size_t offset, size_t length) const noexcept {
    apply_madvise(data_, size_, offset, length, MADV_DONTNEED);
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
    jp.for_each_member([&](std::string key) {
        if (key == "__metadata__") {
            jp.skip_value();
            return;
        }
        SafetensorsEntry e{};
        bool has_dtype = false, has_shape = false, has_offsets = false;
        jp.for_each_member([&](std::string_view field) {
            if (field == "dtype") {
                e.dtype = jp.read_string();
                has_dtype = true;
            } else if (field == "shape") {
                jp.for_each_element([&] {
                    const uint64_t dim = jp.read_u64();
                    if (dim > uint64_t(std::numeric_limits<int64_t>::max()))
                        throw std::runtime_error(path + ": shape dimension overflow");
                    e.shape.push_back(int64_t(dim));
                });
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
        });
        if (!has_dtype || !has_shape || !has_offsets)
            throw std::runtime_error(path + ": incomplete metadata for " + key);
        if (!entries.emplace(key, std::move(e)).second)
            throw std::runtime_error(path + ": duplicate tensor " + key);
    });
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

void SafetensorsFile::verify_entry_bytes(const SafetensorsEntry &e, size_t elems, size_t elem_bytes,
                                         const std::string &name) const {
    if (elem_bytes > 0 &&
        (elems > std::numeric_limits<size_t>::max() / elem_bytes || (e.end - e.begin) != elems * elem_bytes))
        throw std::runtime_error(path_ + ": byte size mismatch for " + name);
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
    verify_entry_bytes(e, elems_out, elem_bytes, name);
    return it;
}

const SafetensorsEntry &SafetensorsFile::find_entry(const std::string &name) const {
    const auto it = entries_.find(name);
    if (it == entries_.end())
        throw std::runtime_error(path_ + ": missing " + name);
    return it->second;
}

const std::string &SafetensorsFile::dtype_of(const std::string &name) const { return find_entry(name).dtype; }

const std::vector<int64_t> &SafetensorsFile::shape_of(const std::string &name) const { return find_entry(name).shape; }

const int8_t *SafetensorsFile::take_i8_view(const std::string &name, const std::vector<int64_t> &shape) {
    size_t elems = 0;
    const auto it = find_checked(name, shape, "I8", sizeof(int8_t), elems);
    const int8_t *ptr = reinterpret_cast<const int8_t *>(file_->data() + data_offset_ + it->second.begin);
    entries_.erase(it);
    return ptr;
}

const uint8_t *SafetensorsFile::take_u8_view(const std::string &name, const std::vector<int64_t> &shape) {
    size_t elems = 0;
    const auto it = find_checked(name, shape, "U8", sizeof(uint8_t), elems);
    const uint8_t *ptr = file_->data() + data_offset_ + it->second.begin;
    entries_.erase(it);
    return ptr;
}

namespace {
// Exact IEEE-754 binary32 check for (std::isfinite(x) && !(x < 0.f)):
// accepts +0.0f..FLT_MAX (0x00000000..0x7F7FFFFF) and -0.0f (0x80000000); rejects all negative values, +-Inf, and NaNs.
constexpr bool is_finite_nonneg_f32_bits(uint32_t bits) noexcept {
    return bits < f32_exponent_mask || bits == 0x80000000u;
}
static_assert(is_finite_nonneg_f32_bits(0x00000000u) && is_finite_nonneg_f32_bits(0x80000000u) &&
              is_finite_nonneg_f32_bits(0x7F7FFFFFu) && !is_finite_nonneg_f32_bits(0x7F800000u) &&
              !is_finite_nonneg_f32_bits(0x7FC00000u) && !is_finite_nonneg_f32_bits(0x80000001u) &&
              !is_finite_nonneg_f32_bits(0xBF800000u) && !is_finite_nonneg_f32_bits(0xFF800000u));

bool all_finite_nonneg_f32(const float *x, size_t n) noexcept {
    if (n == 0)
        return true;
    const uint32x4_t exp_lim = vdupq_n_u32(f32_exponent_mask);
    const uint32x4_t neg_zero = vdupq_n_u32(0x80000000u);
    uint32x4_t all_ok = vdupq_n_u32(0xFFFFFFFFu);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const uint32x4_t v = vreinterpretq_u32_f32(vld1q_f32(x + i));
        const uint32x4_t ok = vorrq_u32(vcltq_u32(v, exp_lim), vceqq_u32(v, neg_zero));
        all_ok = vandq_u32(all_ok, ok);
    }
    if (vminvq_u32(all_ok) != 0xFFFFFFFFu)
        return false;
    for (; i < n; ++i) {
        uint32_t bits = 0;
        std::memcpy(&bits, x + i, sizeof(bits));
        if (!is_finite_nonneg_f32_bits(bits))
            return false;
    }
    return true;
}
} // namespace

const float *SafetensorsFile::take_f32_scale_view(const std::string &name, const std::vector<int64_t> &shape,
                                                  std::vector<float> &owned_fallback) {
    size_t elems = 0;
    const auto it = find_checked(name, shape, "F32", sizeof(float), elems);
    const float *check_ptr = nullptr;
    const float *view_ptr =
        aligned_view_or_copy(file_->data() + data_offset_ + it->second.begin, elems, owned_fallback, check_ptr);
    if (!all_finite_nonneg_f32(check_ptr, elems))
        throw std::runtime_error(path_ + ": invalid Matrix8 scale in " + name);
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
        verify_entry_bytes(e, elems, sizeof(float16_t), name);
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
        verify_entry_bytes(e, elems, sizeof(float), name);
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
