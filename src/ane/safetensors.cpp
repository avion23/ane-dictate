#include "ane/safetensors.hpp"

#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>

namespace dictate::ane_io {
namespace {

constexpr size_t max_header_bytes = 16ULL << 20;

// Minimal strict JSON reader tailored to safetensors headers (objects, strings, unsigned integers, arrays).
class JsonParser {
    std::string_view s_;
    size_t pos_ = 0;

    void skip_ws() {
        while (pos_ < s_.size() && (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\n' || s_[pos_] == '\r'))
            ++pos_;
    }

    char peek() {
        skip_ws();
        if (pos_ >= s_.size())
            throw std::runtime_error("safetensors: unexpected end of JSON header");
        return s_[pos_];
    }

    void expect(char c) {
        if (peek() != c)
            throw std::runtime_error(std::string("safetensors: expected '") + c + "' in header");
        ++pos_;
    }

  public:
    explicit JsonParser(std::string_view s) : s_(s) {}

    bool try_consume(char c) {
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == c) {
            ++pos_;
            return true;
        }
        return false;
    }

    uint32_t read_hex4() {
        if (pos_ + 4 > s_.size())
            throw std::runtime_error("safetensors: truncated \\u escape");
        uint32_t cp = 0;
        for (int i = 0; i < 4; ++i) {
            const char h = s_[pos_++];
            cp <<= 4;
            if (h >= '0' && h <= '9')
                cp |= uint32_t(h - '0');
            else if (h >= 'a' && h <= 'f')
                cp |= uint32_t(10 + h - 'a');
            else if (h >= 'A' && h <= 'F')
                cp |= uint32_t(10 + h - 'A');
            else
                throw std::runtime_error("safetensors: invalid \\u hex escape");
        }
        return cp;
    }

    static void append_utf8(std::string &out, uint32_t cp) {
        if (cp <= 0x7Fu) {
            out += char(cp);
        } else if (cp <= 0x7FFu) {
            out += char(0xC0u | (cp >> 6));
            out += char(0x80u | (cp & 0x3Fu));
        } else if (cp <= 0xFFFFu) {
            out += char(0xE0u | (cp >> 12));
            out += char(0x80u | ((cp >> 6) & 0x3Fu));
            out += char(0x80u | (cp & 0x3Fu));
        } else {
            out += char(0xF0u | (cp >> 18));
            out += char(0x80u | ((cp >> 12) & 0x3Fu));
            out += char(0x80u | ((cp >> 6) & 0x3Fu));
            out += char(0x80u | (cp & 0x3Fu));
        }
    }

    void expect_char(char c) { expect(c); }

    std::string read_string() {
        expect('"');
        std::string out;
        while (pos_ < s_.size()) {
            const char c = s_[pos_++];
            if (c == '"')
                return out;
            if (static_cast<unsigned char>(c) < 0x20u)
                throw std::runtime_error("safetensors: unescaped control character in string");
            if (c == '\\') {
                if (pos_ >= s_.size())
                    throw std::runtime_error("safetensors: truncated string escape");
                const char e = s_[pos_++];
                switch (e) {
                case '"':
                case '\\':
                case '/':
                    out += e;
                    break;
                case 'b':
                    out += '\b';
                    break;
                case 'f':
                    out += '\f';
                    break;
                case 'n':
                    out += '\n';
                    break;
                case 'r':
                    out += '\r';
                    break;
                case 't':
                    out += '\t';
                    break;
                case 'u': {
                    uint32_t cp = read_hex4();
                    if (cp >= 0xD800u && cp <= 0xDBFFu) {
                        if (pos_ + 6 > s_.size() || s_[pos_] != '\\' || s_[pos_ + 1] != 'u')
                            throw std::runtime_error("safetensors: unpaired high UTF-16 surrogate in \\u escape");
                        pos_ += 2;
                        const uint32_t lo = read_hex4();
                        if (lo < 0xDC00u || lo > 0xDFFFu)
                            throw std::runtime_error("safetensors: invalid low UTF-16 surrogate in \\u escape");
                        cp = 0x10000u + ((cp - 0xD800u) << 10) + (lo - 0xDC00u);
                    } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                        throw std::runtime_error("safetensors: unexpected low UTF-16 surrogate in \\u escape");
                    }
                    append_utf8(out, cp);
                    break;
                }
                default:
                    throw std::runtime_error("safetensors: invalid string escape");
                }
            } else {
                out += c;
            }
        }
        throw std::runtime_error("safetensors: unterminated string");
    }

    uint64_t read_u64() {
        skip_ws();
        if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9')
            throw std::runtime_error("safetensors: expected unsigned integer");
        uint64_t v = 0;
        while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') {
            const uint64_t d = uint64_t(s_[pos_++] - '0');
            if (v > (std::numeric_limits<uint64_t>::max() - d) / 10)
                throw std::runtime_error("safetensors: integer overflow in header");
            v = v * 10 + d;
        }
        return v;
    }

    void skip_value(int depth = 0) {
        if (depth > 32)
            throw std::runtime_error("safetensors: JSON nesting too deep");
        const char c = peek();
        if (c == '"') {
            (void)read_string();
        } else if (c == '{') {
            ++pos_;
            if (try_consume('}'))
                return;
            for (;;) {
                (void)read_string();
                expect(':');
                skip_value(depth + 1);
                if (try_consume('}'))
                    return;
                expect(',');
            }
        } else if (c == '[') {
            ++pos_;
            if (try_consume(']'))
                return;
            for (;;) {
                skip_value(depth + 1);
                if (try_consume(']'))
                    return;
                expect(',');
            }
        } else if (c == '-' || (c >= '0' && c <= '9')) {
            if (c == '-') {
                ++pos_;
                if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9')
                    throw std::runtime_error("safetensors: invalid JSON number");
            }
            while (pos_ < s_.size() &&
                   ((s_[pos_] >= '0' && s_[pos_] <= '9') || s_[pos_] == '.' || s_[pos_] == 'e' || s_[pos_] == 'E' ||
                    s_[pos_] == '+' || s_[pos_] == '-'))
                ++pos_;
        } else if (s_.compare(pos_, 4, "true") == 0) {
            pos_ += 4;
        } else if (s_.compare(pos_, 5, "false") == 0) {
            pos_ += 5;
        } else if (s_.compare(pos_, 4, "null") == 0) {
            pos_ += 4;
        } else {
            throw std::runtime_error("safetensors: invalid JSON value");
        }
    }

    void expect_eof() {
        skip_ws();
        if (pos_ != s_.size())
            throw std::runtime_error("safetensors: trailing bytes in JSON header");
    }
};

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

size_t shape_element_count(const std::vector<int64_t> &shape, const std::string &path, const std::string &name) {
    size_t elems = 1;
    for (const int64_t d : shape) {
        if (d < 0 || (d > 0 && elems > std::numeric_limits<size_t>::max() / size_t(d)))
            throw std::runtime_error(path + ": invalid shape for " + name);
        elems *= size_t(d);
    }
    return elems;
}

} // namespace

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
        if (header_len == 0 || header_len > max_header_bytes || header_len > file_size_ - 8)
            throw std::runtime_error(path + ": invalid safetensors header length");
        data_offset_ = 8 + size_t(header_len);
        const size_t data_bytes = file_size_ - data_offset_;

        std::string header(size_t(header_len), '\0');
        pread_exact(fd_, header.data(), size_t(header_len), 8, path.c_str());

        JsonParser jp(header);
        jp.expect_char('{');
        if (!jp.try_consume('}')) {
            for (;;) {
                const std::string key = jp.read_string();
                jp.expect_char(':');
                if (key == "__metadata__") {
                    jp.skip_value();
                } else {
                    Entry e{};
                    bool has_dtype = false, has_shape = false, has_offsets = false;
                    jp.expect_char('{');
                    if (!jp.try_consume('}')) {
                        for (;;) {
                            const std::string field = jp.read_string();
                            jp.expect_char(':');
                            if (field == "dtype") {
                                e.dtype = jp.read_string();
                                has_dtype = true;
                            } else if (field == "shape") {
                                jp.expect_char('[');
                                if (!jp.try_consume(']')) {
                                    for (;;) {
                                        const uint64_t dim = jp.read_u64();
                                        if (dim > uint64_t(std::numeric_limits<int64_t>::max()))
                                            throw std::runtime_error(path + ": shape dimension overflow");
                                        e.shape.push_back(int64_t(dim));
                                        if (jp.try_consume(']'))
                                            break;
                                        jp.expect_char(',');
                                    }
                                }
                                has_shape = true;
                            } else if (field == "data_offsets") {
                                jp.expect_char('[');
                                const uint64_t b = jp.read_u64();
                                jp.expect_char(',');
                                const uint64_t end = jp.read_u64();
                                jp.expect_char(']');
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
                            jp.expect_char(',');
                        }
                    }
                    if (!has_dtype || !has_shape || !has_offsets)
                        throw std::runtime_error(path + ": incomplete metadata for " + key);
                    if (!entries_.emplace(key, std::move(e)).second)
                        throw std::runtime_error(path + ": duplicate tensor " + key);
                }
                if (jp.try_consume('}'))
                    break;
                jp.expect_char(',');
            }
        }
        jp.expect_eof();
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
    const Entry &e = it->second;
    if (e.shape != shape)
        throw std::runtime_error(path_ + ": " + name + " has unexpected shape");
    const size_t elems = shape_element_count(shape, path_, name);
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
    const Entry &e = it->second;
    if (e.shape != shape)
        throw std::runtime_error(path_ + ": " + name + " has unexpected shape");
    if (e.dtype != "I8")
        throw std::runtime_error(path_ + ": " + name + " is not I8 (got " + e.dtype + ")");
    const size_t elems = shape_element_count(shape, path_, name);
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
    const Entry &e = it->second;
    if (e.shape != shape)
        throw std::runtime_error(path_ + ": " + name + " has unexpected shape");
    if (e.dtype != "U16")
        throw std::runtime_error(path_ + ": " + name + " is not U16 (got " + e.dtype + ")");
    const size_t elems = shape_element_count(shape, path_, name);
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
