#include "asr/cohere/cohere_cpu.hpp"

#include "asr/dsp_frontend.hpp"
#include "core/stream.hpp"
#include "core/transcript.hpp"

#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <arm_neon.h>
#include <array>
#include <atomic>
#include <cassert>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <fstream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <type_traits>
#include <unistd.h>
#include <utility>

namespace dictate::cohere {
namespace {

constexpr int feat_dim = sub_channels * sub_freq; // 4096
constexpr int conv0_block = 16;
constexpr int conv0_tile_h2 = 56;
constexpr size_t max_safetensors_header_bytes = 16ULL << 20;
static_assert(mels == dsp::mel_bands && n_fft == dsp::mel_n_fft && hop == dsp::mel_hop && bins == dsp::mel_bins);

inline size_t align_up_32(size_t n) noexcept { return (n + 31u) & ~size_t(31u); }

// Vectorized NEON SiLU: x / (1 + exp(-x)) using range-reduced degree-5 Horner polynomial for exp(-x).
// Max absolute error < 2e-6 across [-100, +100], exact 0 for x < -87, exact x for x > 20, preserves NaN.
inline float32x4_t fast_silu_f32x4(float32x4_t x) {
    const float32x4_t vmin = vdupq_n_f32(-87.f);
    const float32x4_t vmax = vdupq_n_f32(87.f);
    const float32x4_t inv_ln2 = vdupq_n_f32(1.4426950408889634f);
    const float32x4_t ln2_hi = vdupq_n_f32(0.693145751953125f);
    const float32x4_t ln2_lo = vdupq_n_f32(1.428606765330187e-6f);
    const float32x4_t vone = vdupq_n_f32(1.f);
    const float32x4_t vz = vdupq_n_f32(0.f);

    const float32x4_t t = vminq_f32(vmaxq_f32(vnegq_f32(x), vmin), vmax);
    const float32x4_t k = vrndnq_f32(vmulq_f32(t, inv_ln2));
    const int32x4_t n = vcvtq_s32_f32(k);
    const float32x4_t r = vfmsq_f32(vfmsq_f32(t, k, ln2_hi), k, ln2_lo);

    float32x4_t p = vdupq_n_f32(1.f / 120.f);
    p = vfmaq_f32(vdupq_n_f32(1.f / 24.f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.f / 6.f), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.5f), p, r);
    p = vfmaq_f32(vone, p, r);
    p = vfmaq_f32(vone, p, r);

    const uint32x4_t pow2_u = vshlq_n_u32(vreinterpretq_u32_s32(vaddq_s32(n, vdupq_n_s32(127))), 23);
    const float32x4_t e = vmulq_f32(p, vreinterpretq_f32_u32(pow2_u));
    const float32x4_t res = vdivq_f32(x, vaddq_f32(vone, e));
    // vcltq_f32 returns false for NaN, so NaN propagates cleanly through `res`.
    return vbslq_f32(vcltq_f32(x, vmin), vz, res);
}

inline float fast_silu_scalar(float x) {
    if (x < -87.f)
        return 0.f;
    return x / (1.f + std::exp(std::clamp(-x, -87.f, 87.f)));
}

void bias_silu_fast_inplace(float *buf, size_t len, float bias) {
    const float32x4_t vb = vdupq_n_f32(bias);
    size_t i = 0;
    for (; i + 16 <= len; i += 16) {
        vst1q_f32(buf + i, fast_silu_f32x4(vaddq_f32(vld1q_f32(buf + i), vb)));
        vst1q_f32(buf + i + 4, fast_silu_f32x4(vaddq_f32(vld1q_f32(buf + i + 4), vb)));
        vst1q_f32(buf + i + 8, fast_silu_f32x4(vaddq_f32(vld1q_f32(buf + i + 8), vb)));
        vst1q_f32(buf + i + 12, fast_silu_f32x4(vaddq_f32(vld1q_f32(buf + i + 12), vb)));
    }
    for (; i + 4 <= len; i += 4)
        vst1q_f32(buf + i, fast_silu_f32x4(vaddq_f32(vld1q_f32(buf + i), vb)));
    for (; i < len; ++i)
        buf[i] = fast_silu_scalar(buf[i] + bias);
}

struct StemTileJobCohere {
    const float *w0, *col, *dw1_w, *dw1_b;
    float *x1_lanes, *x2;
    size_t lane_stride;
    int tile_h1, w1, tile_hw1, h1_total, ih1_lo, h2_0, tile_h2, h2_total, hw2;
    size_t lanes;
};

void stem_tile_lane_cohere(void *ctx, size_t lane) {
    const auto &j = *static_cast<const StemTileJobCohere *>(ctx);
    float *x1 = j.x1_lanes + lane * j.lane_stride;
    for (int c = int(lane) * conv0_block; c < sub_channels; c += int(j.lanes) * conv0_block) {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, conv0_block, j.tile_hw1, dsp::conv0_taps, 1.f,
                    j.w0 + size_t(c) * dsp::conv0_taps, dsp::conv0_taps, j.col, j.tile_hw1, 0.f, x1, j.tile_hw1);
        silu_fast_inplace(x1, size_t(conv0_block) * size_t(j.tile_hw1));
        dsp::depthwise_3x3_s2_tile<dsp::DwInputAct::none>(x1, conv0_block, j.tile_h1, j.w1, j.h1_total, j.ih1_lo,
                                                          j.h2_0, j.tile_h2, j.h2_total, j.dw1_w + size_t(c) * 9,
                                                          j.dw1_b + c, nullptr, j.x2 + size_t(c) * size_t(j.hw2));
    }
}

struct Pw1Dw2JobCohere {
    const float *pw1_w, *pw1_b, *dw2_w, *dw2_b, *x2;
    float *tmp_lanes, *x5;
    size_t lane_stride;
    int h2, w2, hw2, h3, hw3;
    size_t lanes;
};

void pw1_dw2_lane_cohere(void *ctx, size_t lane) {
    const auto &j = *static_cast<const Pw1Dw2JobCohere *>(ctx);
    float *x3 = j.tmp_lanes + lane * j.lane_stride;
    for (int c = int(lane) * conv0_block; c < sub_channels; c += int(j.lanes) * conv0_block) {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, conv0_block, j.hw2, sub_channels, 1.f,
                    j.pw1_w + size_t(c) * size_t(sub_channels), sub_channels, j.x2, j.hw2, 0.f, x3, j.hw2);
        for (int k = 0; k < conv0_block; ++k)
            bias_silu_fast_inplace(x3 + size_t(k) * size_t(j.hw2), size_t(j.hw2), j.pw1_b[c + k]);
        dsp::depthwise_3x3_s2_tile<dsp::DwInputAct::none>(x3, conv0_block, j.h2, j.w2, j.h2, 0, 0, j.h3, j.h3,
                                                          j.dw2_w + size_t(c) * 9, j.dw2_b + c, nullptr,
                                                          j.x5 + size_t(c) * size_t(j.hw3));
    }
}

struct Pw2RepackJobCohere {
    const float *pw2_w, *pw2_b, *x5;
    float *tmp_lanes, *feat;
    size_t lane_stride;
    int h3, hw3;
    size_t lanes;
};

void pw2_repack_lane_cohere(void *ctx, size_t lane) {
    const auto &j = *static_cast<const Pw2RepackJobCohere *>(ctx);
    float *x6 = j.tmp_lanes + lane * j.lane_stride;
    for (int c = int(lane) * conv0_block; c < sub_channels; c += int(j.lanes) * conv0_block) {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, conv0_block, j.hw3, sub_channels, 1.f,
                    j.pw2_w + size_t(c) * size_t(sub_channels), sub_channels, j.x5, j.hw3, 0.f, x6, j.hw3);
        for (int k = 0; k < conv0_block; ++k) {
            float *src = x6 + size_t(k) * size_t(j.hw3);
            bias_silu_fast_inplace(src, size_t(j.hw3), j.pw2_b[c + k]);
            vDSP_mtrans(src, 1, j.feat + size_t((c + k) * sub_freq) * size_t(j.h3), 1, size_t(sub_freq), size_t(j.h3));
        }
    }
}

struct OutProjF16JobCohere {
    const float16_t *w_f16;
    const float *feat, *out_b;
    float *w_lanes, *planar;
    size_t lane_stride;
    int enc_hidden, out_t, row_tile;
    size_t lanes;
};

void out_proj_f16_lane_cohere(void *ctx, size_t lane) {
    const auto &j = *static_cast<const OutProjF16JobCohere *>(ctx);
    float *w_tile = j.w_lanes + lane * j.lane_stride;
    const size_t t_len = size_t(j.out_t);
    for (int r0 = int(lane) * j.row_tile; r0 < j.enc_hidden; r0 += int(j.lanes) * j.row_tile) {
        const int r_cnt = std::min(j.row_tile, j.enc_hidden - r0);
        ane_io::f16_to_f32(j.w_f16 + size_t(r0) * size_t(feat_dim), w_tile, size_t(r_cnt) * size_t(feat_dim));
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, r_cnt, j.out_t, feat_dim, 1.f, w_tile, feat_dim, j.feat,
                    j.out_t, 0.f, j.planar + size_t(r0) * t_len, j.out_t);
        for (int k = 0; k < r_cnt; ++k) {
            float *row = j.planar + size_t(r0 + k) * t_len;
            vDSP_vsadd(row, 1, j.out_b + r0 + k, row, 1, t_len);
        }
    }
}

int hex_nibble(char ch) noexcept {
    if (ch >= '0' && ch <= '9')
        return ch - '0';
    if (ch >= 'a' && ch <= 'f')
        return 10 + (ch - 'a');
    if (ch >= 'A' && ch <= 'F')
        return 10 + (ch - 'A');
    return -1;
}

// Strict zero-dependency JSON cursor shared by safetensors header parsing and cohere_vocab.json.
class JsonCursor {
    std::string_view src_;
    const char *origin_;
    size_t pos_ = 0;

    [[noreturn]] void fail(const std::string &msg) const {
        throw std::runtime_error(std::string(origin_) + ": " + msg);
    }

    void skip_ws() {
        while (pos_ < src_.size() &&
               (src_[pos_] == ' ' || src_[pos_] == '\t' || src_[pos_] == '\n' || src_[pos_] == '\r'))
            ++pos_;
    }

    char peek() {
        skip_ws();
        if (pos_ >= src_.size())
            fail("unexpected end of JSON");
        return src_[pos_];
    }

    uint32_t read_hex4() {
        if (pos_ + 4 > src_.size())
            fail("truncated \\u escape");
        uint32_t cp = 0;
        for (int k = 0; k < 4; ++k) {
            const int nib = hex_nibble(src_[pos_++]);
            if (nib < 0)
                fail("invalid hex digit in \\u escape");
            cp = (cp << 4) | uint32_t(nib);
        }
        return cp;
    }

    static void append_utf8(std::string &out, uint32_t cp) {
        if (cp < 0x80) {
            out += char(cp);
        } else if (cp < 0x800) {
            out += char(0xC0 | (cp >> 6));
            out += char(0x80 | (cp & 0x3F));
        } else if (cp < 0x10000) {
            out += char(0xE0 | (cp >> 12));
            out += char(0x80 | ((cp >> 6) & 0x3F));
            out += char(0x80 | (cp & 0x3F));
        } else {
            out += char(0xF0 | (cp >> 18));
            out += char(0x80 | ((cp >> 12) & 0x3F));
            out += char(0x80 | ((cp >> 6) & 0x3F));
            out += char(0x80 | (cp & 0x3F));
        }
    }

  public:
    JsonCursor(std::string_view src, const char *origin) : src_(src), origin_(origin) {}

    bool try_consume(char ch) {
        skip_ws();
        if (pos_ < src_.size() && src_[pos_] == ch) {
            ++pos_;
            return true;
        }
        return false;
    }

    void expect(char ch) {
        if (peek() != ch)
            fail(std::string("expected '") + ch + "'");
        ++pos_;
    }

    std::string read_string() {
        expect('"');
        std::string out;
        while (pos_ < src_.size()) {
            const char ch = src_[pos_++];
            if (ch == '"')
                return out;
            if (static_cast<unsigned char>(ch) < 0x20u)
                fail("unescaped control character in string");
            if (ch == '\\') {
                if (pos_ >= src_.size())
                    fail("truncated string escape");
                const char esc = src_[pos_++];
                switch (esc) {
                case '"':
                case '\\':
                case '/':
                    out += esc;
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
                        if (pos_ + 6 > src_.size() || src_[pos_] != '\\' || src_[pos_ + 1] != 'u')
                            fail("unpaired high UTF-16 surrogate in \\u escape");
                        pos_ += 2;
                        const uint32_t lo = read_hex4();
                        if (lo < 0xDC00u || lo > 0xDFFFu)
                            fail("invalid low UTF-16 surrogate in \\u escape");
                        cp = 0x10000u + ((cp - 0xD800u) << 10) + (lo - 0xDC00u);
                    } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                        fail("unexpected low UTF-16 surrogate in \\u escape");
                    }
                    append_utf8(out, cp);
                    break;
                }
                default:
                    fail("invalid string escape");
                }
            } else {
                out += ch;
            }
        }
        fail("unterminated string");
    }

    uint64_t read_u64() {
        skip_ws();
        if (pos_ >= src_.size() || src_[pos_] < '0' || src_[pos_] > '9')
            fail("expected unsigned integer");
        uint64_t v = 0;
        while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') {
            const uint64_t d = uint64_t(src_[pos_++] - '0');
            if (v > (std::numeric_limits<uint64_t>::max() - d) / 10)
                fail("integer overflow");
            v = v * 10 + d;
        }
        return v;
    }

    double read_number() {
        skip_ws();
        const size_t start = pos_;
        if (pos_ < src_.size() && (src_[pos_] == '-' || src_[pos_] == '+'))
            ++pos_;
        while (pos_ < src_.size() &&
               (std::isdigit(static_cast<unsigned char>(src_[pos_])) || src_[pos_] == '.' || src_[pos_] == 'e' ||
                src_[pos_] == 'E' || src_[pos_] == '+' || src_[pos_] == '-'))
            ++pos_;
        if (pos_ == start)
            fail("expected number");
        const std::string token(src_.substr(start, pos_ - start));
        char *end_ptr = nullptr;
        const double val = std::strtod(token.c_str(), &end_ptr);
        if (!end_ptr || *end_ptr != '\0' || !std::isfinite(val))
            fail("invalid number");
        return val;
    }

    int read_int() { return int(std::llround(read_number())); }

    void skip_value(int depth = 0) {
        if (depth > 32)
            fail("JSON nesting too deep");
        const char ch = peek();
        if (ch == '"') {
            (void)read_string();
        } else if (ch == '{') {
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
        } else if (ch == '[') {
            ++pos_;
            if (try_consume(']'))
                return;
            for (;;) {
                skip_value(depth + 1);
                if (try_consume(']'))
                    return;
                expect(',');
            }
        } else if (src_.compare(pos_, 4, "true") == 0) {
            pos_ += 4;
        } else if (src_.compare(pos_, 5, "false") == 0) {
            pos_ += 5;
        } else if (src_.compare(pos_, 4, "null") == 0) {
            pos_ += 4;
        } else if (ch == '-' || (ch >= '0' && ch <= '9')) {
            (void)read_number();
        } else {
            fail("invalid JSON value");
        }
    }

    void expect_eof() {
        skip_ws();
        if (pos_ != src_.size())
            fail("trailing bytes after JSON");
    }
};

// Strict zero-copy safetensors reader over a read-only MappedFile.
class MappedSafetensors {
    struct Entry {
        std::string dtype;
        std::vector<int64_t> shape;
        size_t begin = 0, end = 0;
    };

    static size_t checked_elems(const std::vector<int64_t> &shape, const std::string &path, const std::string &name) {
        size_t elems = 1;
        for (const int64_t d : shape) {
            if (d < 0 || (d > 0 && elems > std::numeric_limits<size_t>::max() / size_t(d)))
                throw std::runtime_error(path + ": invalid shape for " + name);
            elems *= size_t(d);
        }
        return elems;
    }

    std::unordered_map<std::string, Entry>::iterator find_checked(const std::string &name,
                                                                  const std::vector<int64_t> &shape,
                                                                  const char *expected_dtype, size_t elem_bytes,
                                                                  size_t &elems_out) {
        const auto it = entries_.find(name);
        if (it == entries_.end())
            throw std::runtime_error(path_ + ": missing " + name);
        const Entry &e = it->second;
        if (e.shape != shape)
            throw std::runtime_error(path_ + ": " + name + " has unexpected shape");
        if (expected_dtype && e.dtype != expected_dtype)
            throw std::runtime_error(path_ + ": " + name + " is not " + expected_dtype + " (got " + e.dtype + ")");
        elems_out = checked_elems(shape, path_, name);
        if (elem_bytes > 0 &&
            (elems_out > std::numeric_limits<size_t>::max() / elem_bytes || (e.end - e.begin) != elems_out * elem_bytes))
            throw std::runtime_error(path_ + ": byte size mismatch for " + name);
        return it;
    }

    template <typename T>
    const T *aligned_view_or_copy(const uint8_t *raw, size_t elems, std::vector<T> &owned_fallback,
                                  const T *&check_ptr) const {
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

    std::string path_;
    std::shared_ptr<const MappedFile> file_;
    size_t data_offset_ = 0;
    std::unordered_map<std::string, Entry> entries_;

  public:
    MappedSafetensors(const std::string &path, std::shared_ptr<const MappedFile> file)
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
        const size_t data_bytes = fsize - data_offset_;

        const std::string_view hdr(reinterpret_cast<const char *>(base + 8), size_t(header_len));
        JsonCursor jp(hdr, "safetensors");
        jp.expect('{');
        if (!jp.try_consume('}')) {
            for (;;) {
                const std::string key = jp.read_string();
                jp.expect(':');
                if (key == "__metadata__") {
                    jp.skip_value();
                } else {
                    Entry e{};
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
                                            throw std::runtime_error(path_ + ": shape dimension overflow");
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
                                    throw std::runtime_error(path_ + ": tensor " + key + " offsets out of range");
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
                        throw std::runtime_error(path_ + ": incomplete metadata for " + key);
                    if (!entries_.emplace(key, std::move(e)).second)
                        throw std::runtime_error(path_ + ": duplicate tensor " + key);
                }
                if (jp.try_consume('}'))
                    break;
                jp.expect(',');
            }
        }
        jp.expect_eof();
    }

    bool contains(const std::string &name) const { return entries_.find(name) != entries_.end(); }

    const std::string &dtype_of(const std::string &name) const {
        const auto it = entries_.find(name);
        if (it == entries_.end())
            throw std::runtime_error(path_ + ": missing " + name);
        return it->second.dtype;
    }

    const std::vector<int64_t> &shape_of(const std::string &name) const {
        const auto it = entries_.find(name);
        if (it == entries_.end())
            throw std::runtime_error(path_ + ": missing " + name);
        return it->second.shape;
    }

    const int8_t *take_i8_view(const std::string &name, const std::vector<int64_t> &shape) {
        size_t elems = 0;
        const auto it = find_checked(name, shape, "I8", sizeof(int8_t), elems);
        const int8_t *ptr = reinterpret_cast<const int8_t *>(file_->data() + data_offset_ + it->second.begin);
        entries_.erase(it);
        return ptr;
    }

    const float *take_f32_scale_view(const std::string &name, const std::vector<int64_t> &shape,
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

    const float16_t *take_f16_view(const std::string &name, const std::vector<int64_t> &shape,
                                   std::vector<float16_t> &owned_fallback) {
        size_t elems = 0;
        const auto it = find_checked(name, shape, "F16", sizeof(float16_t), elems);
        const float16_t *check_ptr = nullptr;
        const float16_t *view_ptr =
            aligned_view_or_copy(file_->data() + data_offset_ + it->second.begin, elems, owned_fallback, check_ptr);
        if (!ane_io::all_finite_f16(check_ptr, elems))
            throw std::runtime_error(path_ + ": non-finite values in " + name);
        entries_.erase(it);
        return view_ptr;
    }

    std::vector<float> take_f32(const std::string &name, const std::vector<int64_t> &shape) {
        size_t elems = 0;
        const auto it = find_checked(name, shape, nullptr, 0, elems);
        const Entry &e = it->second;
        const uint8_t *raw = file_->data() + data_offset_ + e.begin;
        std::vector<float> out(elems);
        if (e.dtype == "F16") {
            if (elems > std::numeric_limits<size_t>::max() / sizeof(float16_t) ||
                (e.end - e.begin) != elems * sizeof(float16_t))
                throw std::runtime_error(path_ + ": byte size mismatch for " + name);
            if ((reinterpret_cast<uintptr_t>(raw) % alignof(float16_t)) == 0) {
                const auto *h = reinterpret_cast<const float16_t *>(raw);
                if (!ane_io::all_finite_f16(h, elems))
                    throw std::runtime_error(path_ + ": non-finite values in " + name);
                ane_io::f16_to_f32(h, out.data(), elems);
            } else {
                std::array<float16_t, 4096> chunk{};
                for (size_t off = 0; off < elems; off += chunk.size()) {
                    const size_t n = std::min(chunk.size(), elems - off);
                    std::memcpy(chunk.data(), raw + off * sizeof(float16_t), n * sizeof(float16_t));
                    if (!ane_io::all_finite_f16(chunk.data(), n))
                        throw std::runtime_error(path_ + ": non-finite values in " + name);
                    ane_io::f16_to_f32(chunk.data(), out.data() + off, n);
                }
            }
        } else if (e.dtype == "F32") {
            if (elems > std::numeric_limits<size_t>::max() / sizeof(float) || (e.end - e.begin) != elems * sizeof(float))
                throw std::runtime_error(path_ + ": byte size mismatch for " + name);
            if (elems)
                std::memcpy(out.data(), raw, elems * sizeof(float));
            if (!ane_io::all_finite(out.data(), out.size()))
                throw std::runtime_error(path_ + ": non-finite values in " + name);
        } else {
            throw std::runtime_error(path_ + ": " + name + " is not F16 or F32 (got " + e.dtype + ")");
        }
        entries_.erase(it);
        return out;
    }

    std::vector<uint16_t> take_u16(const std::string &name, const std::vector<int64_t> &shape) {
        size_t elems = 0;
        const auto it = find_checked(name, shape, "U16", sizeof(uint16_t), elems);
        std::vector<uint16_t> out(elems);
        if (elems)
            std::memcpy(out.data(), file_->data() + data_offset_ + it->second.begin, elems * sizeof(uint16_t));
        entries_.erase(it);
        return out;
    }

    void check_consumed() const {
        if (!entries_.empty())
            throw std::runtime_error(path_ + ": unexpected tensor " + entries_.begin()->first);
    }
};

int parse_hex_byte(std::string_view piece) {
    if (piece.size() != 6 || piece.substr(0, 3) != "<0x" || piece[5] != '>')
        return -1;
    const int hi = hex_nibble(piece[3]), lo = hex_nibble(piece[4]);
    return (hi >= 0 && lo >= 0) ? ((hi << 4) | lo) : -1;
}

std::string decode_vocab_piece(const std::string &piece) {
    const int hex_b = parse_hex_byte(piece);
    if (hex_b >= 0)
        return std::string(1, char(uint8_t(hex_b)));
    std::string out;
    out.reserve(piece.size());
    for (size_t i = 0; i < piece.size();) {
        if (i + 3 <= piece.size() && static_cast<unsigned char>(piece[i]) == 0xE2 &&
            static_cast<unsigned char>(piece[i + 1]) == 0x96 && static_cast<unsigned char>(piece[i + 2]) == 0x81) {
            out += ' ';
            i += 3;
        } else {
            out += piece[i++];
        }
    }
    return out;
}

double sum_sq_f64_neon(const float *x, size_t dim) {
    float64x2_t s0 = vdupq_n_f64(0.0), s1 = vdupq_n_f64(0.0);
    float64x2_t s2 = vdupq_n_f64(0.0), s3 = vdupq_n_f64(0.0);
    size_t i = 0;
    for (; i + 8 <= dim; i += 8) {
        const float32x4_t v0 = vld1q_f32(x + i);
        const float32x4_t v1 = vld1q_f32(x + i + 4);
        const float64x2_t d0 = vcvt_f64_f32(vget_low_f32(v0));
        const float64x2_t d1 = vcvt_high_f64_f32(v0);
        const float64x2_t d2 = vcvt_f64_f32(vget_low_f32(v1));
        const float64x2_t d3 = vcvt_high_f64_f32(v1);
        s0 = vfmaq_f64(s0, d0, d0);
        s1 = vfmaq_f64(s1, d1, d1);
        s2 = vfmaq_f64(s2, d2, d2);
        s3 = vfmaq_f64(s3, d3, d3);
    }
    double sum = vaddvq_f64(vaddq_f64(vaddq_f64(s0, s1), vaddq_f64(s2, s3)));
    for (; i < dim; ++i) {
        const double v = double(x[i]);
        sum += v * v;
    }
    return sum;
}

void rmsnorm_vec(const float *x, const float *w, size_t dim, float eps, float *out) {
    const double sum_sq = sum_sq_f64_neon(x, dim);
    const float inv_rms = float(1.0 / std::sqrt(sum_sq / double(dim) + double(eps)));
    const float32x4_t vinv = vdupq_n_f32(inv_rms);
    size_t i = 0;
    for (; i + 16 <= dim; i += 16) {
        vst1q_f32(out + i, vmulq_f32(vmulq_f32(vld1q_f32(x + i), vinv), vld1q_f32(w + i)));
        vst1q_f32(out + i + 4, vmulq_f32(vmulq_f32(vld1q_f32(x + i + 4), vinv), vld1q_f32(w + i + 4)));
        vst1q_f32(out + i + 8, vmulq_f32(vmulq_f32(vld1q_f32(x + i + 8), vinv), vld1q_f32(w + i + 8)));
        vst1q_f32(out + i + 12, vmulq_f32(vmulq_f32(vld1q_f32(x + i + 12), vinv), vld1q_f32(w + i + 12)));
    }
    for (; i + 4 <= dim; i += 4)
        vst1q_f32(out + i, vmulq_f32(vmulq_f32(vld1q_f32(x + i), vinv), vld1q_f32(w + i)));
    for (; i < dim; ++i)
        out[i] = x[i] * inv_rms * w[i];
}

void rmsnorm_inplace(float *x, const float *w, size_t dim, float eps) {
    rmsnorm_vec(x, w, dim, eps, x);
}

// Fuses FP64-variance RMSNorm and NEON binary16 conversion with strict Inf/NaN detection.
bool rmsnorm_to_f16(const float *x, const float *w, size_t dim, float eps, float16_t *out) {
    const double sum_sq = sum_sq_f64_neon(x, dim);
    const float inv_rms = float(1.0 / std::sqrt(sum_sq / double(dim) + double(eps)));
    const float32x4_t vinv = vdupq_n_f32(inv_rms);
    const uint32x4_t abs_mask = vdupq_n_u32(0x7FFFFFFFu);
    const uint32x4_t limit = vdupq_n_u32(0x477FF000u); // |x| == 65520.0f
    uint32x4_t any_bad = vdupq_n_u32(0);
    size_t i = 0;
    for (; i + 8 <= dim; i += 8) {
        const float32x4_t y0 = vmulq_f32(vmulq_f32(vld1q_f32(x + i), vinv), vld1q_f32(w + i));
        const float32x4_t y1 = vmulq_f32(vmulq_f32(vld1q_f32(x + i + 4), vinv), vld1q_f32(w + i + 4));
        any_bad = vorrq_u32(any_bad, vcgeq_u32(vandq_u32(vreinterpretq_u32_f32(y0), abs_mask), limit));
        any_bad = vorrq_u32(any_bad, vcgeq_u32(vandq_u32(vreinterpretq_u32_f32(y1), abs_mask), limit));
        const float16x8_t h = vcombine_f16(vcvt_f16_f32(y0), vcvt_f16_f32(y1));
        vst1q_f16(out + i, h);
    }
    bool ok = vmaxvq_u32(any_bad) == 0u;
    for (; i < dim; ++i) {
        const float y = x[i] * inv_rms * w[i];
        uint32_t ybits = 0;
        std::memcpy(&ybits, &y, sizeof ybits);
        if ((ybits & 0x7FFFFFFFu) >= 0x477FF000u)
            ok = false;
        out[i] = static_cast<float16_t>(y);
    }
    return ok;
}

float quantize_with_peak_neon(const float *x, int8_t *q, size_t n, float peak) {
    if (!std::isfinite(peak))
        throw std::runtime_error("cohere: non-finite activation during quantization");
    constexpr float min_peak = 0x1p-100f;
    if (peak < min_peak) {
        std::memset(q, 0, n);
        return 0.f;
    }
    const float inv = 127.f / peak;
    const float32x4_t vinv = vdupq_n_f32(inv);
    for (size_t i = 0; i < n; i += 16) {
        const int32x4_t a0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i), vinv));
        const int32x4_t a1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i + 4), vinv));
        const int32x4_t a2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i + 8), vinv));
        const int32x4_t a3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i + 12), vinv));
        const int16x8_t b0 = vcombine_s16(vqmovn_s32(a0), vqmovn_s32(a1));
        const int16x8_t b1 = vcombine_s16(vqmovn_s32(a2), vqmovn_s32(a3));
        vst1q_s8(q + i, vcombine_s8(vqmovn_s16(b0), vqmovn_s16(b1)));
    }
    return peak / 127.f;
}

float rmsnorm_and_quantize(const float *x, const float *w, size_t dim, float eps, float *tmp, int8_t *q_out) {
    const double sum_sq = sum_sq_f64_neon(x, dim);
    const float inv_rms = float(1.0 / std::sqrt(sum_sq / double(dim) + double(eps)));
    const float32x4_t vinv = vdupq_n_f32(inv_rms);
    float32x4_t m0 = vdupq_n_f32(0.f), m1 = vdupq_n_f32(0.f);
    float32x4_t m2 = vdupq_n_f32(0.f), m3 = vdupq_n_f32(0.f);
    for (size_t i = 0; i < dim; i += 16) {
        const float32x4_t y0 = vmulq_f32(vmulq_f32(vld1q_f32(x + i), vinv), vld1q_f32(w + i));
        const float32x4_t y1 = vmulq_f32(vmulq_f32(vld1q_f32(x + i + 4), vinv), vld1q_f32(w + i + 4));
        const float32x4_t y2 = vmulq_f32(vmulq_f32(vld1q_f32(x + i + 8), vinv), vld1q_f32(w + i + 8));
        const float32x4_t y3 = vmulq_f32(vmulq_f32(vld1q_f32(x + i + 12), vinv), vld1q_f32(w + i + 12));
        vst1q_f32(tmp + i, y0);
        vst1q_f32(tmp + i + 4, y1);
        vst1q_f32(tmp + i + 8, y2);
        vst1q_f32(tmp + i + 12, y3);
        m0 = vmaxq_f32(m0, vabsq_f32(y0));
        m1 = vmaxq_f32(m1, vabsq_f32(y1));
        m2 = vmaxq_f32(m2, vabsq_f32(y2));
        m3 = vmaxq_f32(m3, vabsq_f32(y3));
    }
    const float peak = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
    return quantize_with_peak_neon(tmp, q_out, dim, peak);
}

// Single-pass NEON SwiGLU (silu(gate) * up) + peak scan + symmetric INT8 quantization (zero vvexpf/stack overhead).
float swiglu_and_quantize(const float *gu, size_t d_ffn, float *tmp, int8_t *q_out) {
    const float *gate = gu;
    const float *up = gu + d_ffn;
    float32x4_t m0 = vdupq_n_f32(0.f), m1 = vdupq_n_f32(0.f);
    float32x4_t m2 = vdupq_n_f32(0.f), m3 = vdupq_n_f32(0.f);
    for (size_t i = 0; i < d_ffn; i += 16) {
        const float32x4_t y0 = vmulq_f32(fast_silu_f32x4(vld1q_f32(gate + i)), vld1q_f32(up + i));
        const float32x4_t y1 = vmulq_f32(fast_silu_f32x4(vld1q_f32(gate + i + 4)), vld1q_f32(up + i + 4));
        const float32x4_t y2 = vmulq_f32(fast_silu_f32x4(vld1q_f32(gate + i + 8)), vld1q_f32(up + i + 8));
        const float32x4_t y3 = vmulq_f32(fast_silu_f32x4(vld1q_f32(gate + i + 12)), vld1q_f32(up + i + 12));
        vst1q_f32(tmp + i, y0);
        vst1q_f32(tmp + i + 4, y1);
        vst1q_f32(tmp + i + 8, y2);
        vst1q_f32(tmp + i + 12, y3);
        m0 = vmaxq_f32(m0, vabsq_f32(y0));
        m1 = vmaxq_f32(m1, vabsq_f32(y1));
        m2 = vmaxq_f32(m2, vabsq_f32(y2));
        m3 = vmaxq_f32(m3, vabsq_f32(y3));
    }
    const float peak = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
    return quantize_with_peak_neon(tmp, q_out, d_ffn, peak);
}

void add_inplace_neon(float *dst, const float *src, size_t n) {
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        vst1q_f32(dst + i, vaddq_f32(vld1q_f32(dst + i), vld1q_f32(src + i)));
        vst1q_f32(dst + i + 4, vaddq_f32(vld1q_f32(dst + i + 4), vld1q_f32(src + i + 4)));
        vst1q_f32(dst + i + 8, vaddq_f32(vld1q_f32(dst + i + 8), vld1q_f32(src + i + 8)));
        vst1q_f32(dst + i + 12, vaddq_f32(vld1q_f32(dst + i + 12), vld1q_f32(src + i + 12)));
    }
    for (; i + 4 <= n; i += 4)
        vst1q_f32(dst + i, vaddq_f32(vld1q_f32(dst + i), vld1q_f32(src + i)));
    for (; i < n; ++i)
        dst[i] += src[i];
}

void apply_rope_1d_vec(float *vec, const float *cos_tab, const float *sin_tab, int head_dim) {
    const int half = head_dim / 2;
    float *hi = vec + half;
    int j = 0;
    for (; j + 4 <= half; j += 4) {
        const float32x4_t x1 = vld1q_f32(vec + j);
        const float32x4_t x2 = vld1q_f32(hi + j);
        const float32x4_t c = vld1q_f32(cos_tab + j);
        const float32x4_t s = vld1q_f32(sin_tab + j);
        vst1q_f32(vec + j, vfmsq_f32(vmulq_f32(x1, c), x2, s));
        vst1q_f32(hi + j, vfmaq_f32(vmulq_f32(x2, c), x1, s));
    }
    for (; j < half; ++j) {
        const float x1 = vec[j];
        const float x2 = hi[j];
        const float c = cos_tab[j];
        const float s = sin_tab[j];
        vec[j] = x1 * c - x2 * s;
        hi[j] = x2 * c + x1 * s;
    }
}

template <typename T> inline void load_f32x8(const T *p, float32x4_t &lo, float32x4_t &hi) {
    if constexpr (std::is_same_v<T, float16_t>) {
        const float16x8_t h = vld1q_f16(p);
        lo = vcvt_f32_f16(vget_low_f16(h));
        hi = vcvt_high_f32_f16(h);
    } else {
        lo = vld1q_f32(p);
        hi = vld1q_f32(p + 4);
    }
}

template <typename T> float dot_neon(const float *a, const T *b, int dim) {
    float32x4_t acc0 = vdupq_n_f32(0.f);
    float32x4_t acc1 = vdupq_n_f32(0.f);
    int i = 0;
    for (; i + 8 <= dim; i += 8) {
        float32x4_t b0, b1;
        load_f32x8(b + i, b0, b1);
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), b0);
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4), b1);
    }
    float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; i < dim; ++i)
        sum += a[i] * float(b[i]);
    return sum;
}

// 4-row tiled attention scores over FP32 or FP16 K rows widened into FP32 FMA accumulators.
template <typename T> void attn_scores_neon(const float *q, const T *k_rows, int n_rows, int hd, float scale, float *scores) {
    const float32x4_t vscale = vdupq_n_f32(scale);
    int t = 0;
    for (; t + 4 <= n_rows; t += 4) {
        const T *k0 = k_rows + size_t(t) * size_t(hd);
        const T *k1 = k0 + hd;
        const T *k2 = k1 + hd;
        const T *k3 = k2 + hd;
        float32x4_t a0 = vdupq_n_f32(0.f), b0 = vdupq_n_f32(0.f);
        float32x4_t a1 = vdupq_n_f32(0.f), b1 = vdupq_n_f32(0.f);
        float32x4_t a2 = vdupq_n_f32(0.f), b2 = vdupq_n_f32(0.f);
        float32x4_t a3 = vdupq_n_f32(0.f), b3 = vdupq_n_f32(0.f);
        int j = 0;
        for (; j + 8 <= hd; j += 8) {
            const float32x4_t q0 = vld1q_f32(q + j);
            const float32x4_t q1 = vld1q_f32(q + j + 4);
            float32x4_t l0, h0, l1, h1, l2, h2, l3, h3;
            load_f32x8(k0 + j, l0, h0);
            load_f32x8(k1 + j, l1, h1);
            load_f32x8(k2 + j, l2, h2);
            load_f32x8(k3 + j, l3, h3);
            a0 = vfmaq_f32(a0, q0, l0);
            b0 = vfmaq_f32(b0, q1, h0);
            a1 = vfmaq_f32(a1, q0, l1);
            b1 = vfmaq_f32(b1, q1, h1);
            a2 = vfmaq_f32(a2, q0, l2);
            b2 = vfmaq_f32(b2, q1, h2);
            a3 = vfmaq_f32(a3, q0, l3);
            b3 = vfmaq_f32(b3, q1, h3);
        }
        const float32x4_t s0 = vaddq_f32(a0, b0), s1 = vaddq_f32(a1, b1);
        const float32x4_t s2 = vaddq_f32(a2, b2), s3 = vaddq_f32(a3, b3);
        vst1q_f32(scores + t, vmulq_f32(vpaddq_f32(vpaddq_f32(s0, s1), vpaddq_f32(s2, s3)), vscale));
        if (j < hd) {
            for (int r = 0; r < 4; ++r) {
                float tail = 0.f;
                const T *kr = k_rows + size_t(t + r) * size_t(hd);
                for (int jj = j; jj < hd; ++jj)
                    tail += q[jj] * float(kr[jj]);
                scores[t + r] += tail * scale;
            }
        }
    }
    for (; t < n_rows; ++t)
        scores[t] = dot_neon(q, k_rows + size_t(t) * size_t(hd), hd) * scale;
}

// Paired GQA-2 attention scores: computes both Q heads sharing a KV head in one pass over k_rows.
void attn_scores_gqa2_f32_neon(const float *q0, const float *q1, const float *k_rows, int n_rows, int hd, float scale,
                               float *scores0, float *scores1) {
    const float32x4_t vscale = vdupq_n_f32(scale);
    int t = 0;
    for (; t + 4 <= n_rows; t += 4) {
        const float *k0 = k_rows + size_t(t) * size_t(hd);
        const float *k1 = k0 + hd;
        const float *k2 = k1 + hd;
        const float *k3 = k2 + hd;
        float32x4_t p0 = vdupq_n_f32(0.f), p1 = vdupq_n_f32(0.f), p2 = vdupq_n_f32(0.f), p3 = vdupq_n_f32(0.f);
        float32x4_t r0 = vdupq_n_f32(0.f), r1 = vdupq_n_f32(0.f), r2 = vdupq_n_f32(0.f), r3 = vdupq_n_f32(0.f);
        int j = 0;
        for (; j + 4 <= hd; j += 4) {
            const float32x4_t vq0 = vld1q_f32(q0 + j);
            const float32x4_t vq1 = vld1q_f32(q1 + j);
            const float32x4_t vk0 = vld1q_f32(k0 + j);
            const float32x4_t vk1 = vld1q_f32(k1 + j);
            const float32x4_t vk2 = vld1q_f32(k2 + j);
            const float32x4_t vk3 = vld1q_f32(k3 + j);
            p0 = vfmaq_f32(p0, vq0, vk0);
            r0 = vfmaq_f32(r0, vq1, vk0);
            p1 = vfmaq_f32(p1, vq0, vk1);
            r1 = vfmaq_f32(r1, vq1, vk1);
            p2 = vfmaq_f32(p2, vq0, vk2);
            r2 = vfmaq_f32(r2, vq1, vk2);
            p3 = vfmaq_f32(p3, vq0, vk3);
            r3 = vfmaq_f32(r3, vq1, vk3);
        }
        vst1q_f32(scores0 + t, vmulq_f32(vpaddq_f32(vpaddq_f32(p0, p1), vpaddq_f32(p2, p3)), vscale));
        vst1q_f32(scores1 + t, vmulq_f32(vpaddq_f32(vpaddq_f32(r0, r1), vpaddq_f32(r2, r3)), vscale));
        if (j < hd) {
            for (int r = 0; r < 4; ++r) {
                float t0 = 0.f, t1 = 0.f;
                const float *kr = k_rows + size_t(t + r) * size_t(hd);
                for (int jj = j; jj < hd; ++jj) {
                    t0 += q0[jj] * kr[jj];
                    t1 += q1[jj] * kr[jj];
                }
                scores0[t + r] += t0 * scale;
                scores1[t + r] += t1 * scale;
            }
        }
    }
    for (; t < n_rows; ++t) {
        const float *kr = k_rows + size_t(t) * size_t(hd);
        scores0[t] = dot_neon(q0, kr, hd) * scale;
        scores1[t] = dot_neon(q1, kr, hd) * scale;
    }
}

[[nodiscard]] bool softmax_inplace(float *scores, int len) noexcept {
    if (len <= 0)
        return true;
    if (len == 1) {
        if (!std::isfinite(scores[0]))
            return false;
        scores[0] = 1.f;
        return true;
    }
    float max_v = scores[0];
    int i = 0;
    if (len >= 4) {
        float32x4_t vmax = vld1q_f32(scores);
        for (i = 4; i + 4 <= len; i += 4)
            vmax = vmaxq_f32(vmax, vld1q_f32(scores + i));
        max_v = vmaxvq_f32(vmax);
    }
    for (; i < len; ++i) {
        if (std::isnan(scores[i]) || scores[i] > max_v)
            max_v = scores[i];
    }
    if (!std::isfinite(max_v))
        return false;

    const float32x4_t vmax_v = vdupq_n_f32(max_v);
    i = 0;
    for (; i + 4 <= len; i += 4)
        vst1q_f32(scores + i, vsubq_f32(vld1q_f32(scores + i), vmax_v));
    for (; i < len; ++i)
        scores[i] -= max_v;

    vvexpf(scores, scores, &len);

    float64x2_t d0 = vdupq_n_f64(0.0), d1 = vdupq_n_f64(0.0);
    i = 0;
    for (; i + 4 <= len; i += 4) {
        const float32x4_t v = vld1q_f32(scores + i);
        d0 = vaddq_f64(d0, vcvt_f64_f32(vget_low_f32(v)));
        d1 = vaddq_f64(d1, vcvt_high_f64_f32(v));
    }
    double sum = vaddvq_f64(vaddq_f64(d0, d1));
    for (; i < len; ++i)
        sum += double(scores[i]);

    if (!std::isfinite(sum) || !(sum > 0.0))
        return false;

    const float inv = float(1.0 / sum);
    const float32x4_t vinv = vdupq_n_f32(inv);
    i = 0;
    for (; i + 4 <= len; i += 4)
        vst1q_f32(scores + i, vmulq_f32(vld1q_f32(scores + i), vinv));
    for (; i < len; ++i)
        scores[i] *= inv;
    return true;
}

// Register-tiled weighted sum over FP32 or FP16 V rows: holds 64 floats (16 NEON regs) across all t rows.
template <typename T> void weighted_sum_rows_neon(const float *probs, const T *rows, int n_rows, int head_dim, float *out) {
    int j = 0;
    for (; j + 64 <= head_dim; j += 64) {
        float32x4_t a0 = vdupq_n_f32(0.f), a1 = vdupq_n_f32(0.f), a2 = vdupq_n_f32(0.f), a3 = vdupq_n_f32(0.f);
        float32x4_t a4 = vdupq_n_f32(0.f), a5 = vdupq_n_f32(0.f), a6 = vdupq_n_f32(0.f), a7 = vdupq_n_f32(0.f);
        float32x4_t a8 = vdupq_n_f32(0.f), a9 = vdupq_n_f32(0.f), a10 = vdupq_n_f32(0.f), a11 = vdupq_n_f32(0.f);
        float32x4_t a12 = vdupq_n_f32(0.f), a13 = vdupq_n_f32(0.f), a14 = vdupq_n_f32(0.f), a15 = vdupq_n_f32(0.f);
        for (int t = 0; t < n_rows; ++t) {
            const float p = probs[t];
            if (p == 0.f)
                continue;
            const T *v = rows + size_t(t) * size_t(head_dim) + j;
            const float32x4_t vp = vdupq_n_f32(p);
            float32x4_t lo, hi;
            load_f32x8(v, lo, hi);      a0 = vfmaq_f32(a0, lo, vp);   a1 = vfmaq_f32(a1, hi, vp);
            load_f32x8(v + 8, lo, hi);  a2 = vfmaq_f32(a2, lo, vp);   a3 = vfmaq_f32(a3, hi, vp);
            load_f32x8(v + 16, lo, hi); a4 = vfmaq_f32(a4, lo, vp);   a5 = vfmaq_f32(a5, hi, vp);
            load_f32x8(v + 24, lo, hi); a6 = vfmaq_f32(a6, lo, vp);   a7 = vfmaq_f32(a7, hi, vp);
            load_f32x8(v + 32, lo, hi); a8 = vfmaq_f32(a8, lo, vp);   a9 = vfmaq_f32(a9, hi, vp);
            load_f32x8(v + 40, lo, hi); a10 = vfmaq_f32(a10, lo, vp); a11 = vfmaq_f32(a11, hi, vp);
            load_f32x8(v + 48, lo, hi); a12 = vfmaq_f32(a12, lo, vp); a13 = vfmaq_f32(a13, hi, vp);
            load_f32x8(v + 56, lo, hi); a14 = vfmaq_f32(a14, lo, vp); a15 = vfmaq_f32(a15, hi, vp);
        }
        vst1q_f32(out + j, a0);      vst1q_f32(out + j + 4, a1);
        vst1q_f32(out + j + 8, a2);  vst1q_f32(out + j + 12, a3);
        vst1q_f32(out + j + 16, a4); vst1q_f32(out + j + 20, a5);
        vst1q_f32(out + j + 24, a6); vst1q_f32(out + j + 28, a7);
        vst1q_f32(out + j + 32, a8); vst1q_f32(out + j + 36, a9);
        vst1q_f32(out + j + 40, a10); vst1q_f32(out + j + 44, a11);
        vst1q_f32(out + j + 48, a12); vst1q_f32(out + j + 52, a13);
        vst1q_f32(out + j + 56, a14); vst1q_f32(out + j + 60, a15);
    }
    if (j < head_dim) {
        std::fill_n(out + j, size_t(head_dim - j), 0.f);
        for (int t = 0; t < n_rows; ++t) {
            const float p = probs[t];
            if (p == 0.f)
                continue;
            const T *v_row = rows + size_t(t) * size_t(head_dim);
            const float32x4_t vp = vdupq_n_f32(p);
            int jj = j;
            for (; jj + 4 <= head_dim; jj += 4) {
                float32x4_t vv;
                if constexpr (std::is_same_v<T, float16_t>)
                    vv = vcvt_f32_f16(vld1_f16(v_row + jj));
                else
                    vv = vld1q_f32(v_row + jj);
                vst1q_f32(out + jj, vfmaq_f32(vld1q_f32(out + jj), vv, vp));
            }
            for (; jj < head_dim; ++jj)
                out[jj] += p * float(v_row[jj]);
        }
    }
}

// Paired GQA-2 weighted sum: reads each V row once for both Q heads sharing a KV head.
void weighted_sum_rows_gqa2(const float *probs0, const float *probs1, const float *rows, int n_rows, int head_dim,
                            float *out0, float *out1) {
    int j = 0;
    for (; j + 32 <= head_dim; j += 32) {
        float32x4_t a0 = vdupq_n_f32(0.f), a1 = vdupq_n_f32(0.f), a2 = vdupq_n_f32(0.f), a3 = vdupq_n_f32(0.f);
        float32x4_t a4 = vdupq_n_f32(0.f), a5 = vdupq_n_f32(0.f), a6 = vdupq_n_f32(0.f), a7 = vdupq_n_f32(0.f);
        float32x4_t b0 = vdupq_n_f32(0.f), b1 = vdupq_n_f32(0.f), b2 = vdupq_n_f32(0.f), b3 = vdupq_n_f32(0.f);
        float32x4_t b4 = vdupq_n_f32(0.f), b5 = vdupq_n_f32(0.f), b6 = vdupq_n_f32(0.f), b7 = vdupq_n_f32(0.f);
        for (int t = 0; t < n_rows; ++t) {
            const float p0 = probs0[t], p1 = probs1[t];
            if (p0 == 0.f && p1 == 0.f)
                continue;
            const float *v = rows + size_t(t) * size_t(head_dim) + j;
            const float32x4_t vp0 = vdupq_n_f32(p0), vp1 = vdupq_n_f32(p1);
            const float32x4_t v0 = vld1q_f32(v), v1 = vld1q_f32(v + 4);
            const float32x4_t v2 = vld1q_f32(v + 8), v3 = vld1q_f32(v + 12);
            const float32x4_t v4 = vld1q_f32(v + 16), v5 = vld1q_f32(v + 20);
            const float32x4_t v6 = vld1q_f32(v + 24), v7 = vld1q_f32(v + 28);
            a0 = vfmaq_f32(a0, v0, vp0); b0 = vfmaq_f32(b0, v0, vp1);
            a1 = vfmaq_f32(a1, v1, vp0); b1 = vfmaq_f32(b1, v1, vp1);
            a2 = vfmaq_f32(a2, v2, vp0); b2 = vfmaq_f32(b2, v2, vp1);
            a3 = vfmaq_f32(a3, v3, vp0); b3 = vfmaq_f32(b3, v3, vp1);
            a4 = vfmaq_f32(a4, v4, vp0); b4 = vfmaq_f32(b4, v4, vp1);
            a5 = vfmaq_f32(a5, v5, vp0); b5 = vfmaq_f32(b5, v5, vp1);
            a6 = vfmaq_f32(a6, v6, vp0); b6 = vfmaq_f32(b6, v6, vp1);
            a7 = vfmaq_f32(a7, v7, vp0); b7 = vfmaq_f32(b7, v7, vp1);
        }
        vst1q_f32(out0 + j, a0);      vst1q_f32(out0 + j + 4, a1);
        vst1q_f32(out0 + j + 8, a2);  vst1q_f32(out0 + j + 12, a3);
        vst1q_f32(out0 + j + 16, a4); vst1q_f32(out0 + j + 20, a5);
        vst1q_f32(out0 + j + 24, a6); vst1q_f32(out0 + j + 28, a7);
        vst1q_f32(out1 + j, b0);      vst1q_f32(out1 + j + 4, b1);
        vst1q_f32(out1 + j + 8, b2);  vst1q_f32(out1 + j + 12, b3);
        vst1q_f32(out1 + j + 16, b4); vst1q_f32(out1 + j + 20, b5);
        vst1q_f32(out1 + j + 24, b6); vst1q_f32(out1 + j + 28, b7);
    }
    if (j < head_dim) {
        weighted_sum_rows_neon(probs0, rows, n_rows, head_dim, out0);
        weighted_sum_rows_neon(probs1, rows, n_rows, head_dim, out1);
    }
}

template <typename Fn> void parallel_for_heads(simd::LaneTeam &team, int n_heads, bool enable_parallel, Fn &&fn) {
    if (enable_parallel && team.lanes() > 1 && n_heads > 1) {
        struct HeadJob {
            Fn *func;
            size_t count;
            alignas(128) std::atomic<size_t> next{0};
            HeadJob(Fn *f, size_t n) : func(f), count(n) {}
        };
        HeadJob job(&fn, size_t(n_heads));
        const auto worker = [](void *ctx, size_t /*lane*/) {
            auto &j = *static_cast<HeadJob *>(ctx);
            for (;;) {
                const size_t qh = j.next.fetch_add(1, std::memory_order_relaxed);
                if (qh >= j.count)
                    break;
                (*j.func)(int(qh));
            }
        };
        team.parallel_for(std::min(size_t(n_heads), team.lanes()), worker, &job);
    } else {
        for (int qh = 0; qh < n_heads; ++qh)
            fn(qh);
    }
}

struct LogitSummary {
    int best_id = 0;
    float best_logit = -std::numeric_limits<float>::infinity();
    float second_logit = -std::numeric_limits<float>::infinity();
    double z_sum = 0.0;
};

// NEON 16-wide top-1/top-2 + tail-pruned partition sum (diff > -22.f), exact on ties and non-finite edge cases.
LogitSummary summarize_logits_neon(const float *logits, int n_vocab) {
    LogitSummary out{};
    if (n_vocab <= 0)
        return out;

    float best_logit = logits[0];
    int v = 0;
    if (n_vocab >= 16) {
        float32x4_t m0 = vld1q_f32(logits);
        float32x4_t m1 = vld1q_f32(logits + 4);
        float32x4_t m2 = vld1q_f32(logits + 8);
        float32x4_t m3 = vld1q_f32(logits + 12);
        for (v = 16; v + 16 <= n_vocab; v += 16) {
            m0 = vmaxq_f32(m0, vld1q_f32(logits + v));
            m1 = vmaxq_f32(m1, vld1q_f32(logits + v + 4));
            m2 = vmaxq_f32(m2, vld1q_f32(logits + v + 8));
            m3 = vmaxq_f32(m3, vld1q_f32(logits + v + 12));
        }
        best_logit = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
    }
    for (; v < n_vocab; ++v) {
        if (std::isnan(logits[v]) || logits[v] > best_logit)
            best_logit = logits[v];
    }

    if (!std::isfinite(best_logit)) {
        out.best_logit = best_logit;
        return out;
    }

    int best_id = -1;
    float second_logit = -std::numeric_limits<float>::infinity();
    double z_sum = 0.0;
    const float32x4_t vbest = vdupq_n_f32(best_logit);
    const float32x4_t vcut = vdupq_n_f32(-22.f);
    float32x4_t s0 = vdupq_n_f32(-std::numeric_limits<float>::infinity());
    float32x4_t s1 = s0, s2 = s0, s3 = s0;

    v = 0;
    for (; v + 16 <= n_vocab; v += 16) {
        const float32x4_t a0 = vld1q_f32(logits + v);
        const float32x4_t a1 = vld1q_f32(logits + v + 4);
        const float32x4_t a2 = vld1q_f32(logits + v + 8);
        const float32x4_t a3 = vld1q_f32(logits + v + 12);
        const uint32x4_t mask = vorrq_u32(
            vorrq_u32(vcgtq_f32(vsubq_f32(a0, vbest), vcut), vcgtq_f32(vsubq_f32(a1, vbest), vcut)),
            vorrq_u32(vcgtq_f32(vsubq_f32(a2, vbest), vcut), vcgtq_f32(vsubq_f32(a3, vbest), vcut)));
        if (vmaxvq_u32(mask) == 0u) {
            s0 = vmaxq_f32(s0, a0);
            s1 = vmaxq_f32(s1, a1);
            s2 = vmaxq_f32(s2, a2);
            s3 = vmaxq_f32(s3, a3);
            continue;
        }
        for (int k = 0; k < 16; ++k) {
            const float lg = logits[v + k];
            if (best_id < 0 && lg == best_logit) {
                best_id = v + k;
            } else if (lg > second_logit) {
                second_logit = lg;
            }
            const float diff = lg - best_logit;
            if (diff > -22.f)
                z_sum += double(std::exp(diff));
        }
    }
    for (; v < n_vocab; ++v) {
        const float lg = logits[v];
        if (best_id < 0 && lg == best_logit) {
            best_id = v;
        } else if (lg > second_logit) {
            second_logit = lg;
        }
        const float diff = lg - best_logit;
        if (diff > -22.f)
            z_sum += double(std::exp(diff));
    }
    const float sec_vec = vmaxvq_f32(vmaxq_f32(vmaxq_f32(s0, s1), vmaxq_f32(s2, s3)));
    assert(best_id >= 0 && z_sum >= 1.0);
    if (best_id < 0 || !(z_sum >= 1.0))
        throw std::runtime_error("cohere: invalid logit summary");
    out.best_id = best_id;
    out.best_logit = best_logit;
    out.second_logit = std::max(second_logit, sec_vec);
    out.z_sum = z_sum;
    return out;
}

void validate_cohere_vocab(const CohereVocab &v) {
    if (!(v.rms_norm_eps > 0.f) || !std::isfinite(v.rms_norm_eps))
        throw std::runtime_error("cohere: rms_norm_eps must be finite and positive");
    if (!(v.rope_theta > 0.f) || !std::isfinite(v.rope_theta))
        throw std::runtime_error("cohere: rope_theta must be finite and positive");
    if (v.max_length <= 6)
        throw std::runtime_error("cohere: max_length must be > 6");
    if (v.dec_vocab <= 0 || v.dec_vocab > 65536)
        throw std::runtime_error("cohere: dec_vocab must be in [1, 65536]");
    if (v.eos_id < 0 || v.eos_id >= v.dec_vocab || v.nospeech_id < 0 || v.nospeech_id >= v.dec_vocab ||
        v.eos_id == v.nospeech_id) {
        throw std::runtime_error("cohere: invalid eos_id / nospeech_id");
    }
    const bool has_pieces = !v.raw_pieces.empty();
    if (has_pieces && int(v.raw_pieces.size()) != v.dec_vocab)
        throw std::runtime_error("cohere: raw_pieces size mismatch");
    for (const auto &[tok, tid] : v.control_ids) {
        if (tid < 0 || tid >= v.dec_vocab)
            throw std::runtime_error("cohere: control token id out of range for " + tok);
        if (has_pieces && v.raw_pieces[size_t(tid)] != tok)
            throw std::runtime_error("cohere: control_ids mismatch against vocabulary piece for " + tok);
    }
    if (const auto it = v.control_ids.find("<|endoftext|>"); it != v.control_ids.end() && it->second != v.eos_id)
        throw std::runtime_error("cohere: eos_id mismatches <|endoftext|> control token");
    if (const auto it = v.control_ids.find("<|nospeech|>"); it != v.control_ids.end() && it->second != v.nospeech_id)
        throw std::runtime_error("cohere: nospeech_id mismatches <|nospeech|> control token");
    if (has_pieces) {
        if (v.raw_pieces[size_t(v.eos_id)] != "<|endoftext|>")
            throw std::runtime_error("cohere: vocabulary piece at eos_id is not <|endoftext|>");
        if (v.raw_pieces[size_t(v.nospeech_id)] != "<|nospeech|>")
            throw std::runtime_error("cohere: vocabulary piece at nospeech_id is not <|nospeech|>");
    }
}

template <typename T> inline size_t vec_capacity_bytes(const std::vector<T> &v) noexcept {
    return v.capacity() * sizeof(T);
}

template <typename T> inline void release_vector(std::vector<T> &v) noexcept { std::vector<T>().swap(v); }

template <typename ScratchT, typename Fn> inline void visit_decoder_scratch(ScratchT &sc, Fn &&fn) noexcept {
    fn(sc.cross_k);
    fn(sc.cross_v);
    fn(sc.self_k);
    fn(sc.self_v);
    fn(sc.logits);
    fn(sc.scores);
    fn(sc.scores2);
    fn(sc.cross_scores);
    fn(sc.gu_buf);
    fn(sc.ffn_mid);
    fn(sc.q_buf);
    fn(sc.enc_q);
    fn(sc.enc_s);
    fn(sc.kv_tmp);
    fn(sc.cos_tab);
    fn(sc.sin_tab);
    fn(sc.cur_x);
    fn(sc.norm_x);
    fn(sc.proj_out);
    fn(sc.attn_cat);
    fn(sc.qkv_buf);
    fn(sc.cq_buf);
    fn(sc.pf_x);
    fn(sc.pf_norm);
    fn(sc.pf_q);
    fn(sc.pf_s);
    fn(sc.pf_qkv);
    fn(sc.pf_cq);
    fn(sc.pf_attn);
    fn(sc.pf_proj);
    fn(sc.pf_gu);
    fn(sc.pf_ffn);
    fn(sc.align_attn);
    fn(sc.token_attn);
    fn(sc.history);
    fn(sc.gen_ids);
    fn(sc.gen_probs);
    fn(sc.gen_margins);
    fn(sc.dp);
    fn(sc.back);
    fn(sc.onset_f);
}

} // namespace

size_t CohereMelScratch::capacity_bytes() const noexcept {
    return vec_capacity_bytes(padded) + vec_capacity_bytes(power) + vec_capacity_bytes(mel_mf) +
           vec_capacity_bytes(mel) + vec_capacity_bytes(prev_samples);
}

void CohereMelScratch::trim() noexcept {
    release_vector(padded);
    release_vector(power);
    release_vector(mel_mf);
    release_vector(mel);
    release_vector(prev_samples);
    prev_fb = nullptr;
    prev_hann = nullptr;
    prev_len = 0;
    cached_frames = 0;
    last_prefix_same = 0;
}

size_t CohereSubsampling::Scratch::capacity_bytes() const noexcept {
    return vec_capacity_bytes(a) + vec_capacity_bytes(block) + vec_capacity_bytes(planar);
}

void CohereSubsampling::Scratch::trim() noexcept {
    release_vector(a);
    release_vector(block);
    release_vector(planar);
}

size_t CohereDecoder::Scratch::capacity_bytes() const noexcept {
    size_t total = 0;
    visit_decoder_scratch(*this, [&](const auto &v) noexcept { total += vec_capacity_bytes(v); });
    return total;
}

void CohereDecoder::Scratch::trim() noexcept {
    visit_decoder_scratch(*this, [](auto &v) noexcept { release_vector(v); });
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

void silu_fast_inplace(float *buf, size_t len) {
    size_t i = 0;
    for (; i + 16 <= len; i += 16) {
        vst1q_f32(buf + i, fast_silu_f32x4(vld1q_f32(buf + i)));
        vst1q_f32(buf + i + 4, fast_silu_f32x4(vld1q_f32(buf + i + 4)));
        vst1q_f32(buf + i + 8, fast_silu_f32x4(vld1q_f32(buf + i + 8)));
        vst1q_f32(buf + i + 12, fast_silu_f32x4(vld1q_f32(buf + i + 12)));
    }
    for (; i + 4 <= len; i += 4)
        vst1q_f32(buf + i, fast_silu_f32x4(vld1q_f32(buf + i)));
    for (; i < len; ++i)
        buf[i] = fast_silu_scalar(buf[i]);
}

std::array<int, 6> CohereVocab::build_prompt(Language language, bool clean, bool punctuate) const {
    if (!punctuate)
        throw std::invalid_argument("cohere: <|nopnc|> is untrained in Cohere Transcribe 2.0; punctuate=false is unsupported");
    const auto req = [&](const std::string &tok) -> int {
        const auto it = control_ids.find(tok);
        if (it == control_ids.end())
            throw std::runtime_error("cohere: missing control token " + tok);
        return it->second;
    };
    int lang_id = req("<|unklang|>");
    if (language != Language::detect && size_t(language) < language_codes.size()) {
        const std::string key = "<|" + std::string(language_codes[size_t(language)]) + "|>";
        const auto it = control_ids.find(key);
        if (it != control_ids.end())
            lang_id = it->second;
    }
    const char sp_bytes[4] = {char(0xE2), char(0x96), char(0x81), char(0)};
    const std::string sp_space(sp_bytes);
    return {
        req(sp_space),
        req("<|startofcontext|>"),
        req("<|startoftranscript|>"),
        req("<|pnc|>"),
        req(clean ? "<|clean|>" : "<|verbatim|>"),
        lang_id,
    };
}

CohereVocab load_cohere_vocab(const std::string &json_path) {
    std::ifstream in(json_path, std::ios::binary);
    if (!in)
        throw std::runtime_error("cohere: cannot open " + json_path);
    const std::string raw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    JsonCursor r(raw, "cohere_vocab.json");
    CohereVocab voc{};
    std::vector<int> special_list;

    r.expect('{');
    if (!r.try_consume('}')) {
        for (;;) {
            const std::string key = r.read_string();
            r.expect(':');
            if (key == "enc_hidden")
                voc.enc_hidden = r.read_int();
            else if (key == "enc_layers")
                voc.enc_layers = r.read_int();
            else if (key == "enc_heads")
                voc.enc_heads = r.read_int();
            else if (key == "dec_hidden")
                voc.dec_hidden = r.read_int();
            else if (key == "dec_layers")
                voc.dec_layers = r.read_int();
            else if (key == "dec_q_heads")
                voc.dec_q_heads = r.read_int();
            else if (key == "dec_kv_heads")
                voc.dec_kv_heads = r.read_int();
            else if (key == "dec_head_dim")
                voc.dec_head_dim = r.read_int();
            else if (key == "dec_ffn")
                voc.dec_ffn = r.read_int();
            else if (key == "dec_vocab")
                voc.dec_vocab = r.read_int();
            else if (key == "rms_norm_eps")
                voc.rms_norm_eps = float(r.read_number());
            else if (key == "rope_theta")
                voc.rope_theta = float(r.read_number());
            else if (key == "eos_id")
                voc.eos_id = r.read_int();
            else if (key == "nospeech_id")
                voc.nospeech_id = r.read_int();
            else if (key == "max_length")
                voc.max_length = r.read_int();
            else if (key == "control_ids") {
                r.expect('{');
                if (!r.try_consume('}')) {
                    for (;;) {
                        const std::string ckey = r.read_string();
                        r.expect(':');
                        voc.control_ids[ckey] = r.read_int();
                        if (r.try_consume('}'))
                            break;
                        r.expect(',');
                    }
                }
            } else if (key == "special_ids") {
                r.expect('[');
                if (!r.try_consume(']')) {
                    for (;;) {
                        special_list.push_back(r.read_int());
                        if (r.try_consume(']'))
                            break;
                        r.expect(',');
                    }
                }
            } else if (key == "pieces") {
                r.expect('[');
                if (!r.try_consume(']')) {
                    for (;;) {
                        voc.raw_pieces.push_back(r.read_string());
                        if (r.try_consume(']'))
                            break;
                        r.expect(',');
                    }
                }
            } else {
                r.skip_value();
            }
            if (r.try_consume('}'))
                break;
            r.expect(',');
        }
    }

    if (voc.dec_vocab <= 0 || voc.dec_vocab > 65536 || int(voc.raw_pieces.size()) != voc.dec_vocab)
        throw std::runtime_error("cohere: invalid pieces count in " + json_path);
    validate_cohere_vocab(voc);
    voc.is_special.assign(size_t(voc.dec_vocab), 0);
    for (int sid : special_list) {
        if (sid >= 0 && sid < voc.dec_vocab)
            voc.is_special[size_t(sid)] = 1;
    }
    voc.decoded_bytes.resize(size_t(voc.dec_vocab));
    for (int idx = 0; idx < voc.dec_vocab; ++idx)
        voc.decoded_bytes[size_t(idx)] = decode_vocab_piece(voc.raw_pieces[size_t(idx)]);
    (void)voc.build_prompt(Language::detect, true, true);
    return voc;
}

namespace {
constexpr dsp::MelSpec kCohereMelSpec{
    preemphasis,
    log_guard,
    norm_eps,
    dsp::PadMode::zero,
    true,
    2 * hop,
    "cohere: non-finite mel spectrogram",
};
} // namespace

CohereMelFrontend::CohereMelFrontend(std::vector<float> fb, const std::vector<float> &win400)
    : filterbank_(std::move(fb)), hann512_(size_t(n_fft), 0.f) {
    if (filterbank_.size() != size_t(mels) * size_t(bins) || win400.size() != size_t(win_length))
        throw std::invalid_argument("cohere: invalid mel filterbank or 400-sample Hann window");
    const size_t pad_left = size_t(n_fft - win_length) / 2; // 56
    std::copy(win400.begin(), win400.end(), hann512_.begin() + std::ptrdiff_t(pad_left));
    cache_key_ = dsp::make_mel_cache_key(filterbank_.data(), hann512_.data(), kCohereMelSpec);
}

const std::vector<float> &CohereMelFrontend::compute(const float *samples, int n, int &out_frames,
                                                     CohereMelScratch &sc) const {
    if (filterbank_.size() != size_t(mels) * size_t(bins) || hann512_.size() != size_t(n_fft))
        throw std::invalid_argument("cohere: mel frontend uninitialized");
    if (!samples || n < 2 * hop) {
        out_frames = 0;
        sc.last_prefix_same = 0;
        sc.mel.clear();
        return sc.mel;
    }
    const int frames = n / hop;
    out_frames = frames;
    return dsp::compute_log_mel_512(samples, n, frames, filterbank_.data(), hann512_.data(), kCohereMelSpec, sc,
                                    &cache_key_);
}

size_t CohereSubsampling::heap_weight_bytes() const noexcept {
    size_t total = (c0_wb.size() + dw1_w.size() + dw1_b.size() + pw1_w.size() + pw1_b.size() + dw2_w.size() +
                    dw2_b.size() + pw2_w.size() + pw2_b.size() + out_w.size() + out_b.size()) *
                   sizeof(float);
    total += out_w_f16.size() * sizeof(float16_t);
    return total;
}

const std::vector<float> &CohereSubsampling::run(const float *mel, int frames, Scratch &sc, int &out_t) const {
    if (frames <= 0 || !mel) {
        out_t = 0;
        sc.planar.clear();
        return sc.planar;
    }
    const int h1 = (frames + 1) / 2, w1 = mels / 2; // 64
    const int h2 = (h1 + 1) / 2, w2 = w1 / 2;       // 32
    const int h3 = (h2 + 1) / 2, w3 = w2 / 2;       // 16
    const int hw2 = h2 * w2, hw3 = h3 * w3;

    static const size_t stem_lanes = std::min<size_t>(simd::perf_lanes(), dsp::max_stem_lanes);
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

    // Pre-size sc.a [max(256*hw2, 4096*h3)] and sc.block once for all fused stages (zero mid-run reallocs).
    float *x2 = dsp::reserve_buf(sc.a, std::max(size_t(sub_channels) * size_t(hw2), size_t(feat_dim) * size_t(h3)));

    const int max_tile_h1 = std::min(h1, 2 * conv0_tile_h2 + 1);
    const size_t max_tile_hw1 = size_t(max_tile_h1) * size_t(w1);
    const size_t conv0_col_floats = align_up_32(size_t(dsp::conv0_taps) * max_tile_hw1);
    const size_t conv0_lane_stride = align_up_32(size_t(conv0_block) * max_tile_hw1);
    const size_t conv0_need = conv0_col_floats + stem_lanes * conv0_lane_stride;

    const size_t x5_floats = align_up_32(size_t(sub_channels) * size_t(hw3));
    const size_t pw1_lane_stride = align_up_32(size_t(conv0_block) * size_t(hw2));
    const size_t pw1_need = x5_floats + stem_lanes * pw1_lane_stride;

    const size_t pw2_lane_stride = align_up_32(size_t(conv0_block) * size_t(hw3));
    const size_t pw2_need = x5_floats + stem_lanes * pw2_lane_stride;

    constexpr int out_row_tile = 32;
    const size_t out_lane_stride = align_up_32(size_t(out_row_tile) * size_t(feat_dim));
    const size_t out_tile_need = stem_lanes * out_lane_stride;

    float *blk = dsp::reserve_buf(sc.block, std::max({conv0_need, pw1_need, pw2_need, out_tile_need}));

    // 1. Height-tiled Conv0 (NEON im2col + sgemm + fast NEON SiLU) fused with DW1 into x2 [256][hw2].
    for (int h2_0 = 0; h2_0 < h2; h2_0 += conv0_tile_h2) {
        const int h2_1 = std::min(h2, h2_0 + conv0_tile_h2);
        const int ih1_lo = std::max(0, 2 * h2_0 - 1);
        const int ih1_hi = std::min(h1, 2 * h2_1);
        const int tile_h1 = ih1_hi - ih1_lo;
        const int tile_hw1 = tile_h1 * w1;
        const size_t col_floats = align_up_32(size_t(dsp::conv0_taps) * size_t(tile_hw1));
        const size_t lane_stride = align_up_32(size_t(conv0_block) * size_t(tile_hw1));
        float *col = blk;
        float *x1_lanes = blk + col_floats;

        dsp::im2col_3x3_s2_mel(mel, frames, w1, ih1_lo, tile_h1, col);

        StemTileJobCohere job{c0_wb.data(), col, dw1_w.data(), dw1_b.data(), x1_lanes, x2, lane_stride,
                              tile_h1, w1, tile_hw1, h1, ih1_lo, h2_0, h2_1 - h2_0, h2, hw2, stem_lanes};
        if (stem_lanes == 1)
            stem_tile_lane_cohere(&job, 0);
        else
            dispatch_apply_f(stem_lanes, q, &job, stem_tile_lane_cohere);
    }

    // 2. Fused PW1 (1x1 + bias + fast NEON SiLU) + DW2 (3x3 stride 2) in L2-resident 16-ch blocks -> x5 [256][hw3].
    float *x5 = blk;
    float *pw1_tmp = blk + x5_floats;
    Pw1Dw2JobCohere pw1_job{pw1_w.data(), pw1_b.data(), dw2_w.data(), dw2_b.data(), x2, pw1_tmp, x5,
                            pw1_lane_stride, h2, w2, hw2, h3, hw3, stem_lanes};
    if (stem_lanes == 1)
        pw1_dw2_lane_cohere(&pw1_job, 0);
    else
        dispatch_apply_f(stem_lanes, q, &pw1_job, pw1_dw2_lane_cohere);

    // 3. Fused PW2 (1x1 + bias + fast NEON SiLU) + repack [256][h3][16] -> feat [4096][h3] in sc.a.
    out_t = h3;
    const size_t t_len = size_t(out_t);
    float *feat = sc.a.data();
    float *pw2_tmp = blk + x5_floats;
    Pw2RepackJobCohere pw2_job{pw2_w.data(), pw2_b.data(), x5, pw2_tmp, feat, pw2_lane_stride, h3, hw3, stem_lanes};
    if (stem_lanes == 1)
        pw2_repack_lane_cohere(&pw2_job, 0);
    else
        dispatch_apply_f(stem_lanes, q, &pw2_job, pw2_repack_lane_cohere);

    // 4. Final linear projection planar = out_w * feat + out_b.
    // Keep sub.out.w in native FP16 (zero-copy mmap view) and widen 32-row L2-hot tiles per lane via NEON
    // vcvt_f32_f16 in parallel before cblas_sgemm + bias add.
    sc.planar.resize(size_t(enc_hidden) * t_len);
    const float16_t *w_f16 = out_weights_f16();
    if (w_f16) {
        OutProjF16JobCohere out_job{w_f16, feat, out_b.data(), blk, sc.planar.data(), out_lane_stride, enc_hidden,
                                    out_t, out_row_tile, stem_lanes};
        if (stem_lanes == 1)
            out_proj_f16_lane_cohere(&out_job, 0);
        else
            dispatch_apply_f(stem_lanes, q, &out_job, out_proj_f16_lane_cohere);
    } else {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, enc_hidden, out_t, feat_dim, 1.f, out_w.data(), feat_dim,
                    feat, out_t, 0.f, sc.planar.data(), out_t);
        for (int c = 0; c < enc_hidden; ++c) {
            float *row = sc.planar.data() + size_t(c) * t_len;
            vDSP_vsadd(row, 1, out_b.data() + c, row, 1, t_len);
        }
    }
    return sc.planar;
}

void CohereDecoder::lookup_embedding(int tok_id, float *dst) const {
    const size_t d_dec = size_t(vocab.dec_hidden);
    if (tok_id < 0 || size_t(tok_id) >= lm_head.rows)
        throw std::out_of_range("cohere: token id out of embedding range");
    const uint16_t key = static_cast<uint16_t>(tok_id);
    const auto it = std::lower_bound(special_embeds.ids.begin(), special_embeds.ids.end(), key);
    if (it != special_embeds.ids.end() && *it == key) {
        const size_t idx = size_t(it - special_embeds.ids.begin());
        std::copy_n(special_embeds.vecs.data() + idx * d_dec, d_dec, dst);
        return;
    }
    simd::dequantize_row(lm_head.view(), size_t(tok_id), dst);
}

std::vector<Word> CohereDecoder::decode(const float *enc_row, int valid_t, size_t n_samples, Language language,
                                        bool clean_mode, size_t lanes, Scratch &sc, const int *draft_ids,
                                        size_t draft_count) const {
    if (!enc_row || valid_t <= 0)
        return {};

    const int n_layers = vocab.dec_layers;
    const int d_dec = vocab.dec_hidden;
    const int d_enc = vocab.enc_hidden;
    const int q_heads = vocab.dec_q_heads;
    const int kv_heads = vocab.dec_kv_heads;
    const int hd = vocab.dec_head_dim;
    const int gqa_group = q_heads / kv_heads;
    const int d_ffn = vocab.dec_ffn;
    const int n_vocab = vocab.dec_vocab;
    const float eps = vocab.rms_norm_eps;
    const float inv_sqrt_hd = 1.f / std::sqrt(float(hd));

    const auto prompt = vocab.build_prompt(language, clean_mode, true);
    const int prompt_len = int(prompt.size());
    const int max_gen = std::min(vocab.max_length - prompt_len, std::max(32, valid_t * 4));
    if (max_gen <= 0)
        return {};
    const int max_pos = prompt_len + max_gen;
    const int half_hd = hd / 2;
    const int qkv_dim = (q_heads + 2 * kv_heads) * hd;
    const int cq_dim = q_heads * hd;

    // Size prefill & verification scratch deterministically from valid_t (never draft_count) so repeated decode()
    // calls with non-increasing valid_t incur zero heap reallocations regardless of draft_count.
    const int max_draft_cap = std::min(std::max(0, max_gen - 1), max_spec_draft_tokens);
    const int pf_cap = prompt_len + max_draft_cap;
    const int verif_cap = 1 + max_draft_cap;

    int draft_len = 0;
    if (draft_ids && draft_count > 0 && max_draft_cap > 0) {
        const int acoustic_cap = std::max(12, valid_t);
        const int max_allowed = std::min(max_draft_cap, acoustic_cap);
        draft_len = int(std::min<size_t>(draft_count, size_t(max_allowed)));
        for (int i = 0; i < draft_len; ++i) {
            const int tid = draft_ids[i];
            if (tid < 0 || tid >= n_vocab || tid == vocab.eos_id || tid == vocab.nospeech_id) {
                draft_len = i;
                break;
            }
        }
    }
    const int batch_len = prompt_len + draft_len;
    const int verif_len = 1 + draft_len;

    const size_t cross_score_stride = align_up_32(size_t(valid_t));
    dsp::reserve_buf(sc.cross_k, size_t(n_layers) * size_t(q_heads) * size_t(valid_t) * size_t(hd));
    dsp::reserve_buf(sc.cross_v, size_t(n_layers) * size_t(q_heads) * size_t(valid_t) * size_t(hd));
    dsp::reserve_buf(sc.self_k, size_t(n_layers) * size_t(kv_heads) * size_t(max_pos) * size_t(hd));
    dsp::reserve_buf(sc.self_v, size_t(n_layers) * size_t(kv_heads) * size_t(max_pos) * size_t(hd));
    dsp::reserve_buf(sc.logits, size_t(verif_cap) * size_t(n_vocab));
    dsp::reserve_buf(sc.scores, size_t(std::max(max_pos, valid_t)));
    dsp::reserve_buf(sc.scores2, size_t(std::max(max_pos, valid_t)));
    dsp::reserve_buf(sc.cross_scores, size_t(q_heads) * cross_score_stride);
    dsp::reserve_buf(sc.gu_buf, size_t(2 * d_ffn));
    dsp::reserve_buf(sc.ffn_mid, size_t(d_ffn));
    dsp::reserve_buf(sc.q_buf, size_t(std::max({d_dec, d_enc, d_ffn})));
    dsp::reserve_buf(sc.enc_q, size_t(valid_t) * size_t(d_enc));
    dsp::reserve_buf(sc.enc_s, size_t(valid_t));
    dsp::reserve_buf(sc.kv_tmp, size_t(valid_t) * size_t(2 * q_heads * hd));
    dsp::reserve_buf(sc.cos_tab, size_t(half_hd));
    dsp::reserve_buf(sc.sin_tab, size_t(half_hd));
    dsp::reserve_buf(sc.cur_x, size_t(d_dec));
    dsp::reserve_buf(sc.norm_x, size_t(d_dec));
    dsp::reserve_buf(sc.proj_out, size_t(d_dec));
    dsp::reserve_buf(sc.attn_cat, size_t(d_dec));
    dsp::reserve_buf(sc.qkv_buf, size_t(qkv_dim));
    dsp::reserve_buf(sc.cq_buf, size_t(cq_dim));
    dsp::reserve_buf(sc.pf_x, size_t(pf_cap) * size_t(d_dec));
    dsp::reserve_buf(sc.pf_norm, size_t(pf_cap) * size_t(d_dec));
    dsp::reserve_buf(sc.pf_q, size_t(pf_cap) * size_t(std::max(d_dec, d_ffn)));
    dsp::reserve_buf(sc.pf_s, size_t(pf_cap));
    dsp::reserve_buf(sc.pf_qkv, size_t(pf_cap) * size_t(qkv_dim));
    dsp::reserve_buf(sc.pf_cq, size_t(pf_cap) * size_t(cq_dim));
    dsp::reserve_buf(sc.pf_attn, size_t(pf_cap) * size_t(d_dec));
    dsp::reserve_buf(sc.pf_proj, size_t(pf_cap) * size_t(d_dec));
    dsp::reserve_buf(sc.pf_gu, size_t(pf_cap) * size_t(2 * d_ffn));
    dsp::reserve_buf(sc.pf_ffn, size_t(pf_cap) * size_t(d_ffn));
    dsp::reserve_buf(sc.align_attn, size_t(valid_t));
    dsp::reserve_buf(sc.token_attn, size_t(max_gen) * size_t(valid_t));
    sc.history.clear();
    sc.history.reserve(size_t(max_pos));
    sc.gen_ids.clear();
    sc.gen_ids.reserve(size_t(max_gen));
    sc.gen_probs.clear();
    sc.gen_probs.reserve(size_t(max_gen));
    sc.gen_margins.clear();
    sc.gen_margins.reserve(size_t(max_gen));

    const bool has_rope_table =
        rope_cos.size() >= size_t(max_pos) * size_t(half_hd) && rope_sin.size() >= size_t(max_pos) * size_t(half_hd);
    const auto rope_for = [&](int pos, const float *&c_ptr, const float *&s_ptr) {
        if (has_rope_table) {
            c_ptr = rope_cos.data() + size_t(pos) * size_t(half_hd);
            s_ptr = rope_sin.data() + size_t(pos) * size_t(half_hd);
        } else {
            for (int j = 0; j < half_hd; ++j) {
                const double angle = double(pos) * double(rope_inv_freq[size_t(j)]);
                sc.cos_tab[size_t(j)] = float(std::cos(angle));
                sc.sin_tab[size_t(j)] = float(std::sin(angle));
            }
            c_ptr = sc.cos_tab.data();
            s_ptr = sc.sin_tab.data();
        }
    };

    const auto run_self_attn = [&](int l, int seq_len, const float *q_ptr, float *attn_out) {
        if (gqa_group == 2) {
            for (int kh = 0; kh < kv_heads; ++kh) {
                const int qh0 = 2 * kh;
                const float *k_base =
                    sc.self_k.data() + (size_t(l) * size_t(kv_heads) + size_t(kh)) * size_t(max_pos) * size_t(hd);
                const float *v_base =
                    sc.self_v.data() + (size_t(l) * size_t(kv_heads) + size_t(kh)) * size_t(max_pos) * size_t(hd);
                attn_scores_gqa2_f32_neon(q_ptr + size_t(qh0 * hd), q_ptr + size_t((qh0 + 1) * hd), k_base, seq_len, hd,
                                          inv_sqrt_hd, sc.scores.data(), sc.scores2.data());
                if (!softmax_inplace(sc.scores.data(), seq_len) || !softmax_inplace(sc.scores2.data(), seq_len))
                    throw std::runtime_error("cohere: non-finite self-attention scores");
                weighted_sum_rows_gqa2(sc.scores.data(), sc.scores2.data(), v_base, seq_len, hd,
                                       attn_out + size_t(qh0 * hd), attn_out + size_t((qh0 + 1) * hd));
            }
            return;
        }
        for (int qh = 0; qh < q_heads; ++qh) {
            const int kh = qh / gqa_group;
            const float *k_base =
                sc.self_k.data() + (size_t(l) * size_t(kv_heads) + size_t(kh)) * size_t(max_pos) * size_t(hd);
            const float *v_base =
                sc.self_v.data() + (size_t(l) * size_t(kv_heads) + size_t(kh)) * size_t(max_pos) * size_t(hd);
            attn_scores_neon(q_ptr + size_t(qh * hd), k_base, seq_len, hd, inv_sqrt_hd, sc.scores.data());
            if (!softmax_inplace(sc.scores.data(), seq_len))
                throw std::runtime_error("cohere: non-finite self-attention scores");
            weighted_sum_rows_neon(sc.scores.data(), v_base, seq_len, hd, attn_out + size_t(qh * hd));
        }
    };

    // Persistent RAII-scoped lock-free LaneTeam owned by CohereDecoder across chunks/utterances (zero globals).
    const size_t eff_lanes = std::clamp<size_t>(lanes, 1, simd::LaneTeam::max_team_lanes);
    if (!team_ || team_->lanes() != eff_lanes)
        team_ = std::make_unique<simd::LaneTeam>(eff_lanes);
    simd::LaneTeam &team = *team_;

    const auto run_cross_attn = [&](int l, float *align_dst, float *cq_ptr, const float *cross_qn, float *attn_out) {
        const size_t head_stride = size_t(valid_t) * size_t(hd);
        const float16_t *ck_layer = sc.cross_k.data() + size_t(l) * size_t(q_heads) * head_stride;
        const float16_t *cv_layer = sc.cross_v.data() + size_t(l) * size_t(q_heads) * head_stride;

        // Even at max bucket valid_t=112, all 8 heads span <= 448 KiB of L2-resident FP16 KV (~1.4 us total NEON work),
        // which is smaller than a cross-cluster 8-core barrier + L1D cache-line invalidation of sc.attn_cat/cq_buf.
        for (int qh = 0; qh < q_heads; ++qh) {
            float *cq_vec = cq_ptr + size_t(qh * hd);
            rmsnorm_inplace(cq_vec, cross_qn, size_t(hd), eps);
            float *h_scores = sc.cross_scores.data() + size_t(qh) * cross_score_stride;
            attn_scores_neon(cq_vec, ck_layer + size_t(qh) * head_stride, valid_t, hd, inv_sqrt_hd, h_scores);
            if (!softmax_inplace(h_scores, valid_t))
                throw std::runtime_error("cohere: non-finite cross-attention scores");
            weighted_sum_rows_neon(h_scores, cv_layer + size_t(qh) * head_stride, valid_t, hd,
                                   attn_out + size_t(qh * hd));
        }

        if (align_dst) {
            const float inv_qh = 1.f / float(q_heads);
            for (int qh = 0; qh < q_heads; ++qh) {
                const float *h_scores = sc.cross_scores.data() + size_t(qh) * cross_score_stride;
                for (int t = 0; t < valid_t; ++t)
                    align_dst[size_t(t)] += h_scores[t] * inv_qh;
            }
        }
    };

    // 1. Precompute fused cross-attention K (with cross.kn RMSNorm) & V in IEEE binary16 across [0..<valid_t] via
    // cache-blocked gemm8 and parallel per-head transpose/quantization.
    for (int t = 0; t < valid_t; ++t) {
        sc.enc_s[size_t(t)] = simd::quantize_vec(enc_row + size_t(t) * size_t(d_enc),
                                                 sc.enc_q.data() + size_t(t) * size_t(d_enc), size_t(d_enc));
    }
    const size_t kv_stride = size_t(2 * q_heads * hd);
    for (int l = 0; l < n_layers; ++l) {
        const auto &ly = layers[size_t(l)];
        team.gemm8(ly.cross_kv.view(), sc.enc_q.data(), sc.enc_s.data(), size_t(valid_t), sc.kv_tmp.data());
        const size_t head_stride = size_t(valid_t) * size_t(hd);
        float16_t *k_layer = sc.cross_k.data() + size_t(l) * size_t(q_heads) * head_stride;
        float16_t *v_layer = sc.cross_v.data() + size_t(l) * size_t(q_heads) * head_stride;
        std::atomic<bool> kv_ok{true};
        parallel_for_heads(team, q_heads, valid_t >= 8, [&](int qh) {
            float16_t *k_head = k_layer + size_t(qh) * head_stride;
            float16_t *v_head = v_layer + size_t(qh) * head_stride;
            bool ok = true;
            for (int t = 0; t < valid_t; ++t) {
                const float *row = sc.kv_tmp.data() + size_t(t) * kv_stride;
                const float *v_src = row + size_t(q_heads * hd);
                const size_t t_off = size_t(t) * size_t(hd);
                if (!rmsnorm_to_f16(row + size_t(qh * hd), ly.cross_kn.data(), size_t(hd), eps, k_head + t_off))
                    ok = false;
                if (!ane_io::to_f16(v_src + size_t(qh * hd), v_head + t_off, size_t(hd)))
                    ok = false;
            }
            if (!ok)
                kv_ok.store(false, std::memory_order_relaxed);
        });
        if (!kv_ok.load(std::memory_order_relaxed))
            throw std::runtime_error("cohere: non-finite or out-of-range cross-attention KV");
    }

    const int align_layer = n_layers >= 2 ? (n_layers / 2) : 0;

    // Shared Q/K RMSNorm + 1D RoPE + self-KV cache write for one position `pos` of layer `l`.
    const auto apply_qk_rope_and_cache = [&](int l, int pos, float *q_ptr, bool norm_q, const float *c_tab,
                                             const float *s_tab) {
        const auto &ly = layers[size_t(l)];
        float *k_ptr = q_ptr + size_t(q_heads * hd);
        const float *v_ptr = k_ptr + size_t(kv_heads * hd);
        if (norm_q) {
            for (int qh = 0; qh < q_heads; ++qh) {
                float *qh_vec = q_ptr + size_t(qh * hd);
                rmsnorm_inplace(qh_vec, ly.self_qn.data(), size_t(hd), eps);
                apply_rope_1d_vec(qh_vec, c_tab, s_tab, hd);
            }
        }
        for (int kh = 0; kh < kv_heads; ++kh) {
            float *kh_vec = k_ptr + size_t(kh * hd);
            rmsnorm_inplace(kh_vec, ly.self_kn.data(), size_t(hd), eps);
            apply_rope_1d_vec(kh_vec, c_tab, s_tab, hd);
            const size_t cache_off =
                ((size_t(l) * size_t(kv_heads) + size_t(kh)) * size_t(max_pos) + size_t(pos)) * size_t(hd);
            std::copy_n(kh_vec, hd, sc.self_k.data() + cache_off);
            std::copy_n(v_ptr + size_t(kh * hd), hd, sc.self_v.data() + cache_off);
        }
    };

    // Shared single-token post-QKV layer body (self_attn + self_o + cross_attn + cross_o + SwiGLU FFN) on sc.cur_x.
    const auto finish_token_layer = [&](int l, int seq_len, const float *q_ptr) {
        const auto &ly = layers[size_t(l)];
        run_self_attn(l, seq_len, q_ptr, sc.attn_cat.data());
        const float s_ao = simd::quantize_vec(sc.attn_cat.data(), sc.q_buf.data(), size_t(d_dec));
        team.gemv8(ly.self_o.view(), sc.q_buf.data(), s_ao, sc.proj_out.data());
        add_inplace_neon(sc.cur_x.data(), sc.proj_out.data(), size_t(d_dec));

        const float s_cq =
            rmsnorm_and_quantize(sc.cur_x.data(), ly.cross_norm.data(), size_t(d_dec), eps, sc.norm_x.data(),
                                 sc.q_buf.data());
        team.gemv8(ly.cross_q.view(), sc.q_buf.data(), s_cq, sc.cq_buf.data());
        run_cross_attn(l, l == align_layer ? sc.align_attn.data() : nullptr, sc.cq_buf.data(), ly.cross_qn.data(),
                       sc.attn_cat.data());
        const float s_co = simd::quantize_vec(sc.attn_cat.data(), sc.q_buf.data(), size_t(d_dec));
        team.gemv8(ly.cross_o.view(), sc.q_buf.data(), s_co, sc.proj_out.data());
        add_inplace_neon(sc.cur_x.data(), sc.proj_out.data(), size_t(d_dec));

        const float s_ffn =
            rmsnorm_and_quantize(sc.cur_x.data(), ly.ffn_norm.data(), size_t(d_dec), eps, sc.norm_x.data(),
                                 sc.q_buf.data());
        team.gemv8(ly.ffn_gu.view(), sc.q_buf.data(), s_ffn, sc.gu_buf.data());
        const float s_mid = swiglu_and_quantize(sc.gu_buf.data(), size_t(d_ffn), sc.ffn_mid.data(), sc.q_buf.data());
        team.gemv8(ly.ffn_down.view(), sc.q_buf.data(), s_mid, sc.proj_out.data());
        add_inplace_neon(sc.cur_x.data(), sc.proj_out.data(), size_t(d_dec));
    };

    // Guard against degenerate periodic repetition loops (periods 1..8) within generated tokens.
    // Verbatim mode (!clean_mode) preserves intentional repetitions, and clean mode preserves repetitions
    // whenever the L2 cross-attention acoustic centroid is strictly advancing across the period.
    const auto check_and_trim_rep_loop = [&]() -> bool {
        if (!clean_mode)
            return false;
        const size_t g_sz = sc.gen_ids.size();
        const auto step_centroid = [&](size_t step_idx) -> double {
            const float *attn = sc.token_attn.data() + step_idx * size_t(valid_t);
            double num = 0.0;
            for (int t = 0; t < valid_t; ++t)
                num += double(t) * double(attn[t]);
            return num;
        };
        for (size_t p = 1; p <= 8; ++p) {
            const size_t reps = p <= 4 ? 4 : 3;
            const size_t span = reps * p;
            if (g_sz < span)
                continue;
            const size_t cmp = (reps - 1) * p;
            bool match = true;
            for (size_t off = 0; off < cmp; ++off) {
                if (sc.gen_ids[g_sz - 1 - off] != sc.gen_ids[g_sz - 1 - p - off]) {
                    match = false;
                    break;
                }
            }
            if (match && step_centroid(g_sz - 1) <= step_centroid(g_sz - 1 - p)) {
                const size_t trimmed = g_sz - cmp;
                sc.gen_ids.resize(trimmed);
                sc.gen_probs.resize(trimmed);
                sc.gen_margins.resize(trimmed);
                return true;
            }
        }
        return false;
    };

    // 2a. Batched causal prompt + optional self-speculative draft prefill: streams all decoder Matrix8 weights 1x
    // across [prompt_0..prompt_5, draft_0..draft_{K-1}] with exact integer-identical SDOT accumulators.
    // On the final decoder layer (l == n_layers - 1), self-KV is still populated for all positions, while post-KV
    // projections run only on [prompt_len - 1, batch_len) — the verif_len = 1 + draft_len positions feeding logits.
    for (int p = 0; p < prompt_len; ++p) {
        sc.history.push_back(prompt[size_t(p)]);
        lookup_embedding(prompt[size_t(p)], sc.pf_x.data() + size_t(p) * size_t(d_dec));
    }
    for (int d = 0; d < draft_len; ++d)
        lookup_embedding(draft_ids[d], sc.pf_x.data() + size_t(prompt_len + d) * size_t(d_dec));
    std::fill_n(sc.align_attn.data(), size_t(valid_t), 0.f);
    if (draft_len > 0)
        std::fill_n(sc.token_attn.data(), size_t(verif_len) * size_t(valid_t), 0.f);

    for (int l = 0; l < n_layers; ++l) {
        const auto &ly = layers[size_t(l)];
        const bool last_layer = (l == n_layers - 1);
        const int post_begin = last_layer ? (prompt_len - 1) : 0;
        const int post_cnt = batch_len - post_begin;

        // a) Batched self-attention QKV + causal self-attention + O
        for (int p = 0; p < batch_len; ++p) {
            sc.pf_s[size_t(p)] = rmsnorm_and_quantize(sc.pf_x.data() + size_t(p) * size_t(d_dec), ly.self_norm.data(),
                                                      size_t(d_dec), eps, sc.pf_norm.data() + size_t(p) * size_t(d_dec),
                                                      sc.pf_q.data() + size_t(p) * size_t(d_dec));
        }
        team.gemm8(ly.self_qkv.view(), sc.pf_q.data(), sc.pf_s.data(), size_t(batch_len), sc.pf_qkv.data());
        for (int p = 0; p < batch_len; ++p) {
            const float *c_tab = nullptr, *s_tab = nullptr;
            rope_for(p, c_tab, s_tab);
            apply_qk_rope_and_cache(l, p, sc.pf_qkv.data() + size_t(p) * size_t(qkv_dim), p >= post_begin, c_tab,
                                    s_tab);
        }
        if (last_layer && draft_len == 0) {
            std::copy_n(sc.pf_x.data() + size_t(prompt_len - 1) * size_t(d_dec), d_dec, sc.cur_x.data());
            finish_token_layer(l, prompt_len, sc.pf_qkv.data() + size_t(prompt_len - 1) * size_t(qkv_dim));
            break;
        }
        for (int i = 0; i < post_cnt; ++i) {
            const int p = post_begin + i;
            const float *q_ptr = sc.pf_qkv.data() + size_t(p) * size_t(qkv_dim);
            float *attn_out = sc.pf_attn.data() + size_t(i) * size_t(d_dec);
            run_self_attn(l, p + 1, q_ptr, attn_out);
            sc.pf_s[size_t(i)] = simd::quantize_vec(attn_out, sc.pf_q.data() + size_t(i) * size_t(d_dec), size_t(d_dec));
        }
        team.gemm8(ly.self_o.view(), sc.pf_q.data(), sc.pf_s.data(), size_t(post_cnt), sc.pf_proj.data());
        add_inplace_neon(sc.pf_x.data() + size_t(post_begin) * size_t(d_dec), sc.pf_proj.data(),
                         size_t(post_cnt) * size_t(d_dec));

        // b) Batched cross-attention Q + cross-attention + O
        for (int i = 0; i < post_cnt; ++i) {
            const int p = post_begin + i;
            sc.pf_s[size_t(i)] = rmsnorm_and_quantize(sc.pf_x.data() + size_t(p) * size_t(d_dec), ly.cross_norm.data(),
                                                      size_t(d_dec), eps, sc.pf_norm.data() + size_t(i) * size_t(d_dec),
                                                      sc.pf_q.data() + size_t(i) * size_t(d_dec));
        }
        team.gemm8(ly.cross_q.view(), sc.pf_q.data(), sc.pf_s.data(), size_t(post_cnt), sc.pf_cq.data());
        for (int i = 0; i < post_cnt; ++i) {
            const int p = post_begin + i;
            float *cq_ptr = sc.pf_cq.data() + size_t(i) * size_t(cq_dim);
            float *attn_out = sc.pf_attn.data() + size_t(i) * size_t(d_dec);
            float *align_dst = nullptr;
            if (l == align_layer && p >= prompt_len - 1) {
                align_dst = draft_len > 0 ? (sc.token_attn.data() + size_t(p - (prompt_len - 1)) * size_t(valid_t))
                                          : sc.align_attn.data();
            }
            run_cross_attn(l, align_dst, cq_ptr, ly.cross_qn.data(), attn_out);
            sc.pf_s[size_t(i)] = simd::quantize_vec(attn_out, sc.pf_q.data() + size_t(i) * size_t(d_dec), size_t(d_dec));
        }
        team.gemm8(ly.cross_o.view(), sc.pf_q.data(), sc.pf_s.data(), size_t(post_cnt), sc.pf_proj.data());
        add_inplace_neon(sc.pf_x.data() + size_t(post_begin) * size_t(d_dec), sc.pf_proj.data(),
                         size_t(post_cnt) * size_t(d_dec));

        // c) Batched SwiGLU FFN
        for (int i = 0; i < post_cnt; ++i) {
            const int p = post_begin + i;
            sc.pf_s[size_t(i)] = rmsnorm_and_quantize(sc.pf_x.data() + size_t(p) * size_t(d_dec), ly.ffn_norm.data(),
                                                      size_t(d_dec), eps, sc.pf_norm.data() + size_t(i) * size_t(d_dec),
                                                      sc.pf_q.data() + size_t(i) * size_t(d_dec));
        }
        team.gemm8(ly.ffn_gu.view(), sc.pf_q.data(), sc.pf_s.data(), size_t(post_cnt), sc.pf_gu.data());
        for (int i = 0; i < post_cnt; ++i) {
            sc.pf_s[size_t(i)] =
                swiglu_and_quantize(sc.pf_gu.data() + size_t(i) * size_t(2 * d_ffn), size_t(d_ffn),
                                    sc.pf_ffn.data() + size_t(i) * size_t(d_ffn),
                                    sc.pf_q.data() + size_t(i) * size_t(d_ffn));
        }
        team.gemm8(ly.ffn_down.view(), sc.pf_q.data(), sc.pf_s.data(), size_t(post_cnt), sc.pf_proj.data());
        add_inplace_neon(sc.pf_x.data() + size_t(post_begin) * size_t(d_dec), sc.pf_proj.data(),
                         size_t(post_cnt) * size_t(d_dec));
    }

    // 2b. Exact greedy draft verification (when draft_len > 0) + residual single-token autoregressive decode.
    int start_pos = prompt_len - 1;
    bool decode_done = false;
    if (draft_len > 0) {
        for (int v = 0; v < verif_len; ++v) {
            const int p = (prompt_len - 1) + v;
            sc.pf_s[size_t(v)] =
                rmsnorm_and_quantize(sc.pf_x.data() + size_t(p) * size_t(d_dec), final_norm.data(), size_t(d_dec), eps,
                                     sc.pf_norm.data() + size_t(v) * size_t(d_dec),
                                     sc.pf_q.data() + size_t(v) * size_t(d_dec));
        }
        team.gemm8(lm_head.view(), sc.pf_q.data(), sc.pf_s.data(), size_t(verif_len), sc.logits.data());
        for (int v = 0; v < verif_len; ++v) {
            float *logits_v = sc.logits.data() + size_t(v) * size_t(n_vocab);
            const float *norm_v = sc.pf_norm.data() + size_t(v) * size_t(d_dec);
            for (size_t i = 0; i < special_embeds.ids.size(); ++i) {
                const int tid = int(special_embeds.ids[i]);
                if (tid < n_vocab && std::isfinite(logits_v[size_t(tid)]))
                    logits_v[size_t(tid)] = dot_neon(norm_v, special_embeds.vecs.data() + i * size_t(d_dec), d_dec);
            }
            const LogitSummary ls = summarize_logits_neon(logits_v, n_vocab);
            if (!std::isfinite(ls.best_logit))
                throw std::runtime_error("cohere: non-finite decoder logits");
            if (ls.best_id == vocab.eos_id || ls.best_id == vocab.nospeech_id) {
                decode_done = true;
                break;
            }
            const float p1 = ls.z_sum > 0.0 ? float(1.0 / ls.z_sum) : 1.f;
            const float p2 = ls.z_sum > 0.0 ? float(double(std::exp(ls.second_logit - ls.best_logit)) / ls.z_sum) : 0.f;
            sc.gen_ids.push_back(ls.best_id);
            sc.gen_probs.push_back(std::clamp(p1, 0.f, 1.f));
            sc.gen_margins.push_back(std::clamp(p1 - p2, 0.f, 1.f));
            sc.history.push_back(ls.best_id);
            if (check_and_trim_rep_loop()) {
                decode_done = true;
                break;
            }
            if (v < draft_len && ls.best_id != draft_ids[v])
                break;
        }
        start_pos = int(sc.history.size()) - 1;
    }

    for (int pos = start_pos; !decode_done && pos < max_pos - 1; ++pos) {
        if (pos >= prompt_len) {
            const int tok_id = sc.history[size_t(pos)];
            lookup_embedding(tok_id, sc.cur_x.data());

            const float *c_tab = nullptr, *s_tab = nullptr;
            rope_for(pos, c_tab, s_tab);
            std::fill_n(sc.align_attn.data(), size_t(valid_t), 0.f);

            for (int l = 0; l < n_layers; ++l) {
                const auto &ly = layers[size_t(l)];
                const float s_self =
                    rmsnorm_and_quantize(sc.cur_x.data(), ly.self_norm.data(), size_t(d_dec), eps, sc.norm_x.data(),
                                         sc.q_buf.data());
                team.gemv8(ly.self_qkv.view(), sc.q_buf.data(), s_self, sc.qkv_buf.data());
                apply_qk_rope_and_cache(l, pos, sc.qkv_buf.data(), true, c_tab, s_tab);
                finish_token_layer(l, pos + 1, sc.qkv_buf.data());
            }
        }

        const float s_out =
            rmsnorm_and_quantize(sc.cur_x.data(), final_norm.data(), size_t(d_dec), eps, sc.norm_x.data(),
                                 sc.q_buf.data());
        team.gemv8(lm_head.view(), sc.q_buf.data(), s_out, sc.logits.data());
        for (size_t i = 0; i < special_embeds.ids.size(); ++i) {
            const int tid = int(special_embeds.ids[i]);
            if (tid < n_vocab && std::isfinite(sc.logits[size_t(tid)])) {
                sc.logits[size_t(tid)] =
                    dot_neon(sc.norm_x.data(), special_embeds.vecs.data() + i * size_t(d_dec), d_dec);
            }
        }

        const LogitSummary ls = summarize_logits_neon(sc.logits.data(), n_vocab);
        if (!std::isfinite(ls.best_logit))
            throw std::runtime_error("cohere: non-finite decoder logits");
        if (ls.best_id == vocab.eos_id || ls.best_id == vocab.nospeech_id)
            break;

        const float p1 = ls.z_sum > 0.0 ? float(1.0 / ls.z_sum) : 1.f;
        const float p2 = ls.z_sum > 0.0 ? float(double(std::exp(ls.second_logit - ls.best_logit)) / ls.z_sum) : 0.f;

        const size_t step = sc.gen_ids.size();
        std::copy_n(sc.align_attn.data(), size_t(valid_t), sc.token_attn.data() + step * size_t(valid_t));
        sc.gen_ids.push_back(ls.best_id);
        sc.gen_probs.push_back(std::clamp(p1, 0.f, 1.f));
        sc.gen_margins.push_back(std::clamp(p1 - p2, 0.f, 1.f));
        sc.history.push_back(ls.best_id);

        if (check_and_trim_rep_loop())
            break;
    }

    // 3. Group decoded bytes into whitespace-delimited words, referencing onset/last cross-attention by step index.
    // Track the last non-punctuation token step separately so trailing sentence punctuation ('.', '?', '!', '。', ...)
    // whose cross-attention slides into trailing silence does not drag the final word's end_sample past speech end.
    const auto is_punct_only_slice = [](std::string_view s) -> bool {
        if (s.empty())
            return true;
        size_t pos = 0;
        while (pos < s.size()) {
            const unsigned char b0 = static_cast<unsigned char>(s[pos]);
            uint32_t cp = b0;
            if (b0 < 0x80u) {
                ++pos;
            } else if ((b0 & 0xE0u) == 0xC0u && pos + 1 < s.size() &&
                       (static_cast<unsigned char>(s[pos + 1]) & 0xC0u) == 0x80u) {
                cp = ((uint32_t(b0 & 0x1Fu) << 6) | uint32_t(static_cast<unsigned char>(s[pos + 1]) & 0x3Fu));
                pos += 2;
            } else if ((b0 & 0xF0u) == 0xE0u && pos + 2 < s.size() &&
                       (static_cast<unsigned char>(s[pos + 1]) & 0xC0u) == 0x80u &&
                       (static_cast<unsigned char>(s[pos + 2]) & 0xC0u) == 0x80u) {
                cp = ((uint32_t(b0 & 0x0Fu) << 12) | (uint32_t(static_cast<unsigned char>(s[pos + 1]) & 0x3Fu) << 6) |
                      uint32_t(static_cast<unsigned char>(s[pos + 2]) & 0x3Fu));
                pos += 3;
            } else if ((b0 & 0xF8u) == 0xF0u && pos + 3 < s.size() &&
                       (static_cast<unsigned char>(s[pos + 1]) & 0xC0u) == 0x80u &&
                       (static_cast<unsigned char>(s[pos + 2]) & 0xC0u) == 0x80u &&
                       (static_cast<unsigned char>(s[pos + 3]) & 0xC0u) == 0x80u) {
                cp = ((uint32_t(b0 & 0x07u) << 18) | (uint32_t(static_cast<unsigned char>(s[pos + 1]) & 0x3Fu) << 12) |
                      (uint32_t(static_cast<unsigned char>(s[pos + 2]) & 0x3Fu) << 6) |
                      uint32_t(static_cast<unsigned char>(s[pos + 3]) & 0x3Fu));
                pos += 4;
            } else {
                ++pos;
            }
            const bool punct =
                (cp < 0x80u && (cp == '.' || cp == ',' || cp == '!' || cp == '?' || cp == ';' || cp == ':' ||
                                cp == '(' || cp == ')' || cp == '[' || cp == ']' || cp == '"' || cp == '\'')) ||
                cp == 0x00A1u || cp == 0x00ABu || cp == 0x00BBu || cp == 0x00BFu || cp == 0x060Cu || cp == 0x061Bu ||
                cp == 0x061Fu || (cp >= 0x2018u && cp <= 0x201Fu) || cp == 0x2026u || cp == 0x2039u || cp == 0x203Au ||
                cp == 0x3001u || cp == 0x3002u || (cp >= 0x300Cu && cp <= 0x300Fu) || cp == 0xFF01u ||
                cp == 0xFF08u || cp == 0xFF09u || cp == 0xFF0Cu || cp == 0xFF1Au || cp == 0xFF1Bu || cp == 0xFF1Fu;
            if (!punct)
                return false;
        }
        return true;
    };
    struct RawWord {
        std::string text;
        double log_prob_sum = 0.0;
        size_t n_toks = 0;
        size_t lexical_toks = 0;
        float min_margin = 1.f;
        int onset_step = -1;
        int last_step = -1;
        int last_lexical_step = -1;
    };
    std::vector<RawWord> raw_words;
    RawWord cur_word{};
    bool in_word = false;

    const auto flush_cur = [&]() {
        if (in_word && !cur_word.text.empty()) {
            raw_words.push_back(std::move(cur_word));
        }
        cur_word = RawWord{};
        in_word = false;
    };

    for (size_t step = 0; step < sc.gen_ids.size(); ++step) {
        const int gid = sc.gen_ids[step];
        if (gid < 0 || gid >= n_vocab || vocab.is_special[size_t(gid)])
            continue;
        const float gprob = sc.gen_probs[step];
        const float gmargin = sc.gen_margins[step];
        const std::string &bytes = vocab.decoded_bytes[size_t(gid)];
        bool tok_recorded = false;
        for (size_t bi = 0; bi < bytes.size();) {
            const char ch = bytes[bi];
            if (ch == ' ' || ch == char(9) || ch == char(10) || ch == char(13)) {
                flush_cur();
                ++bi;
                continue;
            }
            size_t bj = bi + 1;
            while (bj < bytes.size() && bytes[bj] != ' ' && bytes[bj] != char(9) && bytes[bj] != char(10) &&
                   bytes[bj] != char(13)) {
                ++bj;
            }
            const std::string_view slice(bytes.data() + bi, bj - bi);
            if (!in_word) {
                in_word = true;
                cur_word.onset_step = int(step);
            }
            cur_word.last_step = int(step);
            if (!is_punct_only_slice(slice)) {
                cur_word.last_lexical_step = int(step);
                cur_word.lexical_toks += 1;
            }
            cur_word.text.append(slice);
            if (!tok_recorded) {
                cur_word.log_prob_sum += std::log(double(std::max(gprob, 1e-6f)));
                cur_word.n_toks += 1;
                cur_word.min_margin = std::min(cur_word.min_margin, gmargin);
                tok_recorded = true;
            }
            bi = bj;
        }
    }
    flush_cur();

    if (raw_words.empty())
        return {};

    // 4. Monotonic Viterbi DP over L2 word-onset cross-attention (excluding trailing silent sink frame valid_t - 1).
    const size_t w_cnt = raw_words.size();
    const int f_cap = valid_t > 2 ? (valid_t - 1) : valid_t;
    sc.dp.assign(w_cnt * size_t(f_cap), -1e30);
    sc.back.assign(w_cnt * size_t(f_cap), 0);

    const auto onset_at = [&](size_t wi, int f) -> float {
        const int st_idx = raw_words[wi].onset_step;
        if (st_idx < 0 || size_t(st_idx) >= sc.gen_ids.size() || f < 0 || f >= valid_t)
            return 0.f;
        return sc.token_attn[size_t(st_idx) * size_t(valid_t) + size_t(f)];
    };

    for (int f = 0; f < f_cap; ++f) {
        sc.dp[size_t(f)] = std::log(double(std::max(onset_at(0, f), 1e-9f)));
    }
    for (size_t wi = 1; wi < w_cnt; ++wi) {
        double best_prev = -1e30;
        int best_prev_f = 0;
        for (int f = 0; f < f_cap; ++f) {
            const double prev_v = sc.dp[(wi - 1) * size_t(f_cap) + size_t(f)];
            if (prev_v > best_prev) {
                best_prev = prev_v;
                best_prev_f = f;
            }
            sc.dp[wi * size_t(f_cap) + size_t(f)] = best_prev + std::log(double(std::max(onset_at(wi, f), 1e-9f)));
            sc.back[wi * size_t(f_cap) + size_t(f)] = best_prev_f;
        }
    }

    sc.onset_f.assign(w_cnt, 0);
    int best_last_f = 0;
    double best_last_v = sc.dp[(w_cnt - 1) * size_t(f_cap)];
    for (int f = 1; f < f_cap; ++f) {
        const double v = sc.dp[(w_cnt - 1) * size_t(f_cap) + size_t(f)];
        if (v > best_last_v) {
            best_last_v = v;
            best_last_f = f;
        }
    }
    sc.onset_f[w_cnt - 1] = best_last_f;
    for (size_t wi = w_cnt - 1; wi > 0; --wi) {
        sc.onset_f[wi - 1] = sc.back[wi * size_t(f_cap) + size_t(sc.onset_f[wi])];
    }

    std::vector<Word> words;
    words.reserve(w_cnt);
    for (size_t wi = 0; wi < w_cnt; ++wi) {
        const auto &rw = raw_words[wi];
        const float conf =
            rw.n_toks > 0 ? float(std::exp(rw.log_prob_sum / double(rw.n_toks))) : 1.f;
        const size_t start_s = std::min(n_samples, size_t(std::max(0, sc.onset_f[wi])) * frame_samples);
        size_t end_s = n_samples;
        if (wi + 1 < w_cnt) {
            const size_t next_s = std::min(n_samples, size_t(std::max(sc.onset_f[wi], sc.onset_f[wi + 1])) * frame_samples);
            end_s = std::max(std::min(n_samples, start_s + frame_samples / 2), next_s);
        } else {
            int peak_f = std::max(0, sc.onset_f[wi]);
            const int end_step = rw.last_lexical_step >= 0 ? rw.last_lexical_step : rw.last_step;
            if (end_step >= 0 && size_t(end_step) < sc.gen_ids.size() && peak_f < f_cap) {
                const float *attn = sc.token_attn.data() + size_t(end_step) * size_t(valid_t);
                float best_a = attn[size_t(peak_f)];
                for (int f = peak_f + 1; f < f_cap; ++f) {
                    if (attn[size_t(f)] > best_a) {
                        best_a = attn[size_t(f)];
                        peak_f = f;
                    }
                }
            }
            const size_t peak_end = std::min(n_samples, size_t(peak_f + 2) * frame_samples);
            const size_t n_lex = rw.lexical_toks > 0 ? rw.lexical_toks : rw.n_toks;
            const size_t span_frames = std::max<size_t>(2, std::min<size_t>(6, n_lex + 1));
            const size_t fallback_end = std::min(n_samples, start_s + span_frames * frame_samples);
            end_s = std::max({peak_end, fallback_end, std::min(n_samples, start_s + frame_samples / 2)});
        }
        words.push_back(Word{rw.text, start_s, end_s, std::clamp(conf, 0.f, 1.f), std::clamp(rw.min_margin, 0.f, 1.f)});
    }
    return words;
}

namespace {
template <typename MatrixBytesFn> size_t sum_matrix_bytes(const CohereDecoder &dec, MatrixBytesFn &&fn) {
    size_t total = fn(dec.lm_head);
    for (const auto &ly : dec.layers) {
        total += fn(ly.self_qkv) + fn(ly.self_o);
        total += fn(ly.cross_q) + fn(ly.cross_kv) + fn(ly.cross_o);
        total += fn(ly.ffn_gu) + fn(ly.ffn_down);
    }
    return total;
}

size_t unquantized_weight_bytes(const CohereDecoder &dec) {
    size_t total = dec.special_embeds.ids.size() * sizeof(uint16_t) + dec.special_embeds.vecs.size() * sizeof(float);
    total += (dec.final_norm.size() + dec.rope_inv_freq.size() + dec.rope_cos.size() + dec.rope_sin.size()) *
             sizeof(float);
    for (const auto &ly : dec.layers) {
        total += (ly.self_norm.size() + ly.self_qn.size() + ly.self_kn.size() + ly.cross_norm.size() +
                  ly.cross_qn.size() + ly.cross_kn.size() + ly.ffn_norm.size()) *
                 sizeof(float);
    }
    return total;
}
} // namespace

size_t CohereDecoder::quantized_weight_bytes() const {
    return sum_matrix_bytes(*this, [](const CohereMatrix8 &m) -> size_t {
        return (m.weights() ? m.rows * m.cols * sizeof(int8_t) : 0) + (m.scales() ? m.rows * sizeof(float) : 0);
    });
}

size_t CohereDecoder::total_weight_bytes() const { return quantized_weight_bytes() + unquantized_weight_bytes(*this); }

size_t CohereDecoder::heap_weight_bytes() const {
    return sum_matrix_bytes(*this, [](const CohereMatrix8 &m) -> size_t {
               return m.owned_w.size() * sizeof(int8_t) + m.scale.size() * sizeof(float) + m.bias.size() * sizeof(float);
           }) +
           unquantized_weight_bytes(*this);
}

CohereCpuHead load_cohere_cpu_head(const std::string &safetensors_path, CohereVocab vocab) {
    const int d_dec = vocab.dec_hidden;
    const int d_enc = vocab.enc_hidden;
    const int qh = vocab.dec_q_heads;
    const int kvh = vocab.dec_kv_heads;
    const int hd = vocab.dec_head_dim;
    const int ffn = vocab.dec_ffn;
    const int n_voc = vocab.dec_vocab;

    if (d_dec <= 0 || d_dec % 16 != 0 || d_enc <= 0 || d_enc % 16 != 0 || ffn <= 0 || ffn % 16 != 0)
        throw std::runtime_error("cohere: dec_hidden, enc_hidden, and dec_ffn must be positive multiples of 16");
    if (qh <= 0 || kvh <= 0 || hd <= 0 || hd % 2 != 0 || qh % kvh != 0 || int64_t(qh) * int64_t(hd) != int64_t(d_dec))
        throw std::runtime_error("cohere: invalid decoder head geometry (require qh % kvh == 0, qh * hd == d_dec)");
    if (vocab.dec_layers <= 0)
        throw std::runtime_error("cohere: dec_layers must be positive");
    validate_cohere_vocab(vocab);

    auto mapped = std::make_shared<MappedFile>(safetensors_path);
    MappedSafetensors st(safetensors_path, mapped);

    auto fb = st.take_f32("mel.filters", {mels, bins});
    const auto win400 = st.take_f32("mel.window", {win_length});
    CohereMelFrontend mel(std::move(fb), win400);

    CohereSubsampling sub{};
    sub.enc_hidden = vocab.enc_hidden;
    {
        const auto w0 = st.take_f32("sub.conv0.w", {sub_channels, 1, 3, 3});
        const auto b0 = st.take_f32("sub.conv0.b", {sub_channels});
        sub.c0_wb.resize(size_t(sub_channels) * size_t(dsp::conv0_taps));
        dsp::pack_conv0_weights(w0.data(), b0.data(), sub_channels, sub.c0_wb.data());
    }
    sub.dw1_w = st.take_f32("sub.dw1.w", {sub_channels, 1, 3, 3});
    sub.dw1_b = st.take_f32("sub.dw1.b", {sub_channels});
    sub.pw1_w = st.take_f32("sub.pw1.w", {sub_channels, sub_channels});
    sub.pw1_b = st.take_f32("sub.pw1.b", {sub_channels});
    sub.dw2_w = st.take_f32("sub.dw2.w", {sub_channels, 1, 3, 3});
    sub.dw2_b = st.take_f32("sub.dw2.b", {sub_channels});
    sub.pw2_w = st.take_f32("sub.pw2.w", {sub_channels, sub_channels});
    sub.pw2_b = st.take_f32("sub.pw2.b", {sub_channels});
    if (st.dtype_of("sub.out.w") == "F16") {
        sub.out_w_f16_ptr = st.take_f16_view("sub.out.w", {vocab.enc_hidden, feat_dim}, sub.out_w_f16);
        if (sub.out_w_f16_ptr != nullptr)
            sub.mapped_file = mapped;
    } else {
        sub.out_w = st.take_f32("sub.out.w", {vocab.enc_hidden, feat_dim});
    }
    sub.out_b = st.take_f32("sub.out.b", {vocab.enc_hidden});

    CohereDecoder dec{};

    // Supports both v2 zero-copy mmap Matrix8 (I8 + F32 scales + FP32 special override table, 0 dirty heap copy)
    // and legacy v1 F16 bundles; both schemas enforce strict st.check_consumed().
    const bool is_v2 = st.contains("dec.lm_head.q");
    if (is_v2)
        dec.mapped_file = mapped;
    const auto take_matrix8 = [&](const std::string &base, int rows, int cols) -> CohereMatrix8 {
        if (rows <= 0 || cols <= 0 || cols % 16 != 0)
            throw std::runtime_error("cohere: invalid Matrix8 shape for " + base);
        if (is_v2) {
            CohereMatrix8 m{};
            m.rows = size_t(rows);
            m.cols = size_t(cols);
            m.w_ptr = st.take_i8_view(base + ".q", {rows, cols});
            m.scale_ptr = st.take_f32_scale_view(base + ".scale", {rows}, m.scale);
            return m;
        }
        const auto w = st.take_f32(base + ".w", {rows, cols});
        return CohereMatrix8(simd::quantize_matrix(w.data(), nullptr, size_t(rows), size_t(cols)));
    };

    if (is_v2) {
        dec.lm_head = take_matrix8("dec.lm_head", n_voc, d_dec);
        const auto &id_shape = st.shape_of("dec.embed_special.ids");
        if (id_shape.size() != 1 || id_shape[0] <= 0 || id_shape[0] > 256)
            throw std::runtime_error("cohere: invalid dec.embed_special.ids shape");
        const int64_t n_spec = id_shape[0];
        dec.special_embeds.ids = st.take_u16("dec.embed_special.ids", {n_spec});
        dec.special_embeds.vecs = st.take_f32("dec.embed_special.vecs", {n_spec, d_dec});
        for (size_t i = 0; i < dec.special_embeds.ids.size(); ++i) {
            if (int(dec.special_embeds.ids[i]) >= n_voc)
                throw std::runtime_error("cohere: special embed token id out of range");
            if (i > 0 && dec.special_embeds.ids[i] <= dec.special_embeds.ids[i - 1])
                throw std::runtime_error("cohere: dec.embed_special.ids must be strictly sorted");
        }
    } else {
        const auto emb_f32 = st.take_f32("dec.embed", {n_voc, d_dec});
        dec.lm_head = CohereMatrix8(simd::quantize_matrix(emb_f32.data(), nullptr, size_t(n_voc), size_t(d_dec)));
        std::vector<uint16_t> sp_ids;
        sp_ids.reserve(vocab.control_ids.size());
        for (const auto &[tok, tid] : vocab.control_ids) {
            (void)tok;
            if (tid >= 0 && tid < n_voc)
                sp_ids.push_back(static_cast<uint16_t>(tid));
        }
        std::sort(sp_ids.begin(), sp_ids.end());
        sp_ids.erase(std::unique(sp_ids.begin(), sp_ids.end()), sp_ids.end());
        dec.special_embeds.ids = std::move(sp_ids);
        dec.special_embeds.vecs.resize(dec.special_embeds.ids.size() * size_t(d_dec));
        for (size_t i = 0; i < dec.special_embeds.ids.size(); ++i) {
            const size_t tid = dec.special_embeds.ids[i];
            std::copy_n(emb_f32.data() + tid * size_t(d_dec), size_t(d_dec),
                        dec.special_embeds.vecs.data() + i * size_t(d_dec));
        }
    }
    dec.final_norm = st.take_f32("dec.final_norm", {d_dec});

    dec.layers.resize(size_t(vocab.dec_layers));
    for (int l = 0; l < vocab.dec_layers; ++l) {
        const std::string p = "dec." + std::to_string(l) + ".";
        auto &ly = dec.layers[size_t(l)];

        ly.self_norm = st.take_f32(p + "self_norm", {d_dec});
        ly.self_qkv = take_matrix8(p + "self.qkv", (qh + 2 * kvh) * hd, d_dec);
        ly.self_o = take_matrix8(p + "self.o", d_dec, qh * hd);
        ly.self_qn = st.take_f32(p + "self.qn", {hd});
        ly.self_kn = st.take_f32(p + "self.kn", {hd});

        ly.cross_norm = st.take_f32(p + "cross_norm", {d_dec});
        ly.cross_q = take_matrix8(p + "cross.q", qh * hd, d_dec);
        ly.cross_kv = take_matrix8(p + "cross.kv", 2 * qh * hd, d_enc);
        ly.cross_o = take_matrix8(p + "cross.o", d_dec, qh * hd);
        ly.cross_qn = st.take_f32(p + "cross.qn", {hd});
        ly.cross_kn = st.take_f32(p + "cross.kn", {hd});

        ly.ffn_norm = st.take_f32(p + "ffn_norm", {d_dec});
        ly.ffn_gu = take_matrix8(p + "ffn.gu", 2 * ffn, d_dec);
        ly.ffn_down = take_matrix8(p + "ffn.down", d_dec, ffn);
    }
    st.check_consumed();

    const int half_hd = hd / 2;
    dec.rope_inv_freq.resize(size_t(half_hd));
    std::vector<double> rope_denom_d(static_cast<size_t>(half_hd));
    for (int j = 0; j < half_hd; ++j) {
        rope_denom_d[size_t(j)] = std::pow(double(vocab.rope_theta), double(2 * j) / double(hd));
        dec.rope_inv_freq[size_t(j)] = float(1.0 / rope_denom_d[size_t(j)]);
    }
    const int max_len = std::max(1, vocab.max_length);
    dec.rope_cos.resize(size_t(max_len) * size_t(half_hd));
    dec.rope_sin.resize(size_t(max_len) * size_t(half_hd));
    for (int p = 0; p < max_len; ++p) {
        float *c_row = dec.rope_cos.data() + size_t(p) * size_t(half_hd);
        float *s_row = dec.rope_sin.data() + size_t(p) * size_t(half_hd);
        for (int j = 0; j < half_hd; ++j) {
            const double angle = double(p) / rope_denom_d[size_t(j)];
            c_row[j] = float(std::cos(angle));
            s_row[j] = float(std::sin(angle));
        }
    }
    dec.vocab = std::move(vocab);
    std::shared_ptr<const MappedFile> head_map = (sub.mapped_file || dec.mapped_file) ? std::move(mapped) : nullptr;
    return CohereCpuHead{std::move(head_map), std::move(mel), std::move(sub), std::move(dec)};
}

CohereBackend::CohereBackend(CohereCpuHead &&head)
    : mel_(std::move(head.mel)), sub_(std::move(head.sub)), decoder_(std::move(head.decoder)),
      lanes_(simd::perf_lanes()) {}

void CohereBackend::set_active_languages(LanguageMask mask) {
    active_languages_ = mask.empty() ? LanguageMask::all_supported() : mask;
}

void CohereBackend::trim_idle_scratch() {
    mel_scratch_.trim();
    sub_scratch_.trim();
    dec_scratch_.trim();
    draft_cache_.trim();
    decoder_.trim_team();
}

size_t CohereBackend::scratch_capacity_bytes() const noexcept {
    return mel_scratch_.capacity_bytes() + sub_scratch_.capacity_bytes() + dec_scratch_.capacity_bytes() +
           draft_cache_.capacity_bytes();
}

Language CohereBackend::resolve_language(Language language) const noexcept {
    if (language == Language::detect) {
        if (const auto single = active_languages_.single_language())
            return *single;
    }
    return language;
}

std::vector<Word> CohereBackend::decode_encoded_piece(const float *enc_out, int valid_t, size_t n_samples,
                                                      Language language, const int *draft_ids, size_t draft_count) {
    if (valid_t <= 0 || !enc_out)
        return {};
    const Language eff_lang = resolve_language(language);
    const auto t_dec0 = Clock::now();
    std::vector<Word> words =
        decoder_.decode(enc_out, valid_t, n_samples, eff_lang, clean_mode_, lanes_, dec_scratch_, draft_ids, draft_count);
    timing_.decoder_ms += ms_since(t_dec0);
    return words;
}

std::vector<Word> CohereBackend::transcribe_words(const float *samples, size_t n, Language language) {
    if (!samples || n < size_t(2 * hop))
        return {};
    mel_scratch_.last_prefix_same = 0;
    const float *enc_out = nullptr;
    int valid_t = 0;
    {
        ScratchShareGuard share(sub_scratch_, dec_scratch_);
        valid_t = encode_piece(samples, n, enc_out);
    }
    if (valid_t <= 0 || !enc_out) {
        draft_cache_.clear();
        return {};
    }
    const Language eff_lang = resolve_language(language);
    // LiveStream::conditioned_window modifies at most the trailing 25 ms right_fade (400 samples) + 240 ms pad_sil
    // (3,840 samples) = 4,240 samples of the previous window when extending from the same offset_.
    constexpr size_t kConditionedTailSlack = 4480;
    const size_t prefix_same = mel_scratch_.last_prefix_same;
    const bool use_draft = !draft_cache_.token_ids.empty() && draft_cache_.language == eff_lang &&
                           draft_cache_.clean_mode == clean_mode_ && prefix_same >= size_t(2 * hop) &&
                           n + frame_samples >= draft_cache_.prev_samples &&
                           prefix_same + kConditionedTailSlack >= draft_cache_.prev_samples;
    std::vector<Word> words =
        decode_encoded_piece(enc_out, valid_t, n, language,
                             use_draft ? draft_cache_.token_ids.data() : nullptr,
                             use_draft ? draft_cache_.token_ids.size() : 0);
    draft_cache_.token_ids.reserve(size_t(max_spec_draft_tokens));
    const size_t keep = std::min(dec_scratch_.gen_ids.size(), size_t(max_spec_draft_tokens));
    draft_cache_.token_ids.assign(dec_scratch_.gen_ids.begin(),
                                  dec_scratch_.gen_ids.begin() + std::ptrdiff_t(keep));
    draft_cache_.prev_samples = n;
    draft_cache_.language = eff_lang;
    draft_cache_.clean_mode = clean_mode_;
    return words;
}

std::string CohereBackend::transcribe(const float *samples, size_t n, Language language) {
    return dictate::join_words(transcribe_words(samples, n, language));
}

} // namespace dictate::cohere
