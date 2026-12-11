#include "asr/cohere/cohere_cpu.hpp"

#include "core/stream.hpp"

#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <arm_neon.h>
#include <array>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <dispatch/dispatch.h>
#include <fstream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace dictate::cohere {
namespace {

struct FftSetup512 {
    FFTSetup setup = nullptr;
    FftSetup512() : setup(vDSP_create_fftsetup(9, kFFTRadix2)) {
        if (!setup)
            throw std::runtime_error("cohere: vDSP_create_fftsetup failed");
    }
    ~FftSetup512() {
        if (setup)
            vDSP_destroy_fftsetup(setup);
    }
    FftSetup512(const FftSetup512 &) = delete;
    FftSetup512 &operator=(const FftSetup512 &) = delete;
};

FFTSetup fft512_setup() {
    static const FftSetup512 instance;
    return instance.setup;
}

constexpr int feat_dim = sub_channels * sub_freq; // 4096
constexpr int conv0_block = 16;
constexpr int conv0_taps = 10; // 3x3 + bias
constexpr size_t max_stem_lanes = 4;

template <typename T> T *reserve_buf(std::vector<T> &v, size_t count) {
    if (v.size() < count)
        v.resize(count);
    return v.data();
}

void silu_inplace(float *buf, size_t len) {
    constexpr size_t chunk_cap = 4096;
    std::array<float, chunk_cap> neg;
    const float32x4_t vmin = vdupq_n_f32(-40.f);
    const float32x4_t vmax = vdupq_n_f32(40.f);
    const float32x4_t vone = vdupq_n_f32(1.f);
    for (size_t off = 0; off < len; off += chunk_cap) {
        const size_t cur = std::min(chunk_cap, len - off);
        float *p = buf + off;
        size_t k = 0;
        for (; k + 4 <= cur; k += 4) {
            const float32x4_t nx = vnegq_f32(vld1q_f32(p + k));
            vst1q_f32(neg.data() + k, vminq_f32(vmaxq_f32(nx, vmin), vmax));
        }
        for (; k < cur; ++k) {
            const float x = p[k];
            neg[k] = x < -40.f ? 40.f : (x > 40.f ? -40.f : -x);
        }
        const int cur_i = int(cur);
        vvexpf(neg.data(), neg.data(), &cur_i);
        k = 0;
        for (; k + 4 <= cur; k += 4) {
            const float32x4_t d = vaddq_f32(vone, vld1q_f32(neg.data() + k));
            vst1q_f32(p + k, vdivq_f32(vld1q_f32(p + k), d));
        }
        for (; k < cur; ++k)
            p[k] = p[k] / (1.f + neg[k]);
    }
}

float dw_pixel(const float *src, int h_in, int w_in, const float *k, float b_val, int oh, int ow) {
    const int ih_base = oh * 2 - 1;
    const int iw_base = ow * 2 - 1;
    float acc = b_val;
    for (int kh = 0; kh < 3; ++kh) {
        const int ih = ih_base + kh;
        if (ih < 0 || ih >= h_in)
            continue;
        const float *srow = src + size_t(ih) * size_t(w_in);
        const float *krow = k + size_t(kh) * 3;
        for (int kw = 0; kw < 3; ++kw) {
            const int iw = iw_base + kw;
            if (iw >= 0 && iw < w_in)
                acc += srow[iw] * krow[kw];
        }
    }
    return acc;
}

void depthwise_3x3_s2_plain(const float *in, int channels, int h_in, int w_in, const float *weight, const float *bias,
                            float *out) {
    const int h_out = (h_in + 1) / 2, w_out = (w_in + 1) / 2;
    for (int c = 0; c < channels; ++c) {
        const float *src = in + size_t(c) * size_t(h_in) * size_t(w_in);
        const float *k = weight + size_t(c) * 9;
        float *dst = out + size_t(c) * size_t(h_out) * size_t(w_out);
        const float b_val = bias[c];
        const float32x4_t vb = vdupq_n_f32(b_val);
        for (int oh = 0; oh < h_out; ++oh) {
            float *drow = dst + size_t(oh) * size_t(w_out);
            const bool interior_h = (oh > 0 && oh * 2 + 1 < h_in);
            if (!interior_h) {
                for (int ow = 0; ow < w_out; ++ow)
                    drow[ow] = dw_pixel(src, h_in, w_in, k, b_val, oh, ow);
                continue;
            }
            const float *r0 = src + size_t(oh * 2 - 1) * size_t(w_in);
            const float *r1 = src + size_t(oh * 2) * size_t(w_in);
            const float *r2 = src + size_t(oh * 2 + 1) * size_t(w_in);
            drow[0] = dw_pixel(src, h_in, w_in, k, b_val, oh, 0);
            int ow = 1;
            for (; ow + 4 <= w_out && ow * 2 + 8 < w_in; ow += 4) {
                const size_t off0 = size_t(ow * 2 - 1);
                const size_t off2 = size_t(ow * 2 + 1);
                float32x4_t acc = vb;
                const auto a0 = vld2q_f32(r0 + off0);
                const auto b0 = vld2q_f32(r0 + off2);
                acc = vfmaq_n_f32(acc, a0.val[0], k[0]);
                acc = vfmaq_n_f32(acc, a0.val[1], k[1]);
                acc = vfmaq_n_f32(acc, b0.val[0], k[2]);
                const auto a1 = vld2q_f32(r1 + off0);
                const auto b1 = vld2q_f32(r1 + off2);
                acc = vfmaq_n_f32(acc, a1.val[0], k[3]);
                acc = vfmaq_n_f32(acc, a1.val[1], k[4]);
                acc = vfmaq_n_f32(acc, b1.val[0], k[5]);
                const auto a2 = vld2q_f32(r2 + off0);
                const auto b2 = vld2q_f32(r2 + off2);
                acc = vfmaq_n_f32(acc, a2.val[0], k[6]);
                acc = vfmaq_n_f32(acc, a2.val[1], k[7]);
                acc = vfmaq_n_f32(acc, b2.val[0], k[8]);
                vst1q_f32(drow + ow, acc);
            }
            for (; ow < w_out; ++ow)
                drow[ow] = dw_pixel(src, h_in, w_in, k, b_val, oh, ow);
        }
    }
}

void pointwise_silu(const float *in, int spatial, const float *weight, const float *bias, float *out) {
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, sub_channels, spatial, sub_channels, 1.f, weight,
                sub_channels, in, spatial, 0.f, out, spatial);
    for (int c = 0; c < sub_channels; ++c) {
        float *row = out + size_t(c) * size_t(spatial);
        vDSP_vsadd(row, 1, bias + c, row, 1, size_t(spatial));
    }
    silu_inplace(out, size_t(sub_channels) * size_t(spatial));
}

struct StemJobCohere {
    const float *w0, *col, *dw1_w, *dw1_b;
    float *x1, *x2;
    int h1, w1, hw1, hw2;
    size_t lanes;
};

void stem_lane_cohere(void *ctx, size_t lane) {
    const auto &j = *static_cast<const StemJobCohere *>(ctx);
    float *x1 = j.x1 + lane * size_t(conv0_block) * size_t(j.hw1);
    for (int c = int(lane) * conv0_block; c < sub_channels; c += int(j.lanes) * conv0_block) {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, conv0_block, j.hw1, conv0_taps, 1.f,
                    j.w0 + size_t(c) * conv0_taps, conv0_taps, j.col, j.hw1, 0.f, x1, j.hw1);
        silu_inplace(x1, size_t(conv0_block) * size_t(j.hw1));
        depthwise_3x3_s2_plain(x1, conv0_block, j.h1, j.w1, j.dw1_w + size_t(c) * 9, j.dw1_b + c,
                               j.x2 + size_t(c) * size_t(j.hw2));
    }
}

// Strict zero-dependency JSON reader for cohere_vocab.json.
class VocabJsonReader {
    std::string_view src_;
    size_t pos_ = 0;

    void skip_ws() {
        while (pos_ < src_.size() &&
               (src_[pos_] == ' ' || src_[pos_] == char(9) || src_[pos_] == char(10) || src_[pos_] == char(13)))
            ++pos_;
    }

    char peek() {
        skip_ws();
        if (pos_ >= src_.size())
            throw std::runtime_error("cohere_vocab.json: unexpected end of JSON");
        return src_[pos_];
    }

    uint32_t read_hex4() {
        if (pos_ + 4 > src_.size())
            throw std::runtime_error("cohere_vocab.json: truncated unicode escape");
        uint32_t cp = 0;
        for (int k = 0; k < 4; ++k) {
            const char h = src_[pos_++];
            cp <<= 4;
            if (h >= '0' && h <= '9')
                cp |= uint32_t(h - '0');
            else if (h >= 'a' && h <= 'f')
                cp |= uint32_t(10 + h - 'a');
            else if (h >= 'A' && h <= 'F')
                cp |= uint32_t(10 + h - 'A');
            else
                throw std::runtime_error("cohere_vocab.json: invalid hex digit");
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
    explicit VocabJsonReader(std::string_view src) : src_(src) {}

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
            throw std::runtime_error(std::string("cohere_vocab.json: expected '") + ch + "'");
        ++pos_;
    }

    std::string read_string() {
        expect('"');
        std::string out;
        while (pos_ < src_.size()) {
            const char ch = src_[pos_++];
            if (ch == '"')
                return out;
            if (ch == char(92)) {
                if (pos_ >= src_.size())
                    throw std::runtime_error("cohere_vocab.json: truncated escape");
                const char esc = src_[pos_++];
                if (esc == '"' || esc == char(92) || esc == '/') {
                    out += esc;
                } else if (esc == 'b') {
                    out += char(8);
                } else if (esc == 'f') {
                    out += char(12);
                } else if (esc == 'n') {
                    out += char(10);
                } else if (esc == 'r') {
                    out += char(13);
                } else if (esc == 't') {
                    out += char(9);
                } else if (esc == 'u') {
                    uint32_t cp = read_hex4();
                    if (cp >= 0xD800 && cp <= 0xDBFF && pos_ + 6 <= src_.size() && src_[pos_] == char(92) &&
                        src_[pos_ + 1] == 'u') {
                        pos_ += 2;
                        const uint32_t lo = read_hex4();
                        if (lo >= 0xDC00 && lo <= 0xDFFF)
                            cp = 0x10000u + ((cp - 0xD800u) << 10) + (lo - 0xDC00u);
                    }
                    append_utf8(out, cp);
                } else {
                    throw std::runtime_error("cohere_vocab.json: unknown escape");
                }
            } else {
                out += ch;
            }
        }
        throw std::runtime_error("cohere_vocab.json: unterminated string");
    }

    double read_number() {
        skip_ws();
        const size_t start = pos_;
        if (pos_ < src_.size() && (src_[pos_] == '-' || src_[pos_] == '+'))
            ++pos_;
        while (pos_ < src_.size() &&
               (std::isdigit(static_cast<unsigned char>(src_[pos_])) || src_[pos_] == '.' || src_[pos_] == 'e' ||
                src_[pos_] == 'E' || src_[pos_] == '+' || src_[pos_] == '-')) {
            ++pos_;
        }
        if (pos_ == start)
            throw std::runtime_error("cohere_vocab.json: expected number");
        const std::string token(src_.substr(start, pos_ - start));
        char *end_ptr = nullptr;
        const double val = std::strtod(token.c_str(), &end_ptr);
        if (!end_ptr || *end_ptr != char(0) || !std::isfinite(val))
            throw std::runtime_error("cohere_vocab.json: invalid number");
        return val;
    }

    int read_int() { return int(std::llround(read_number())); }

    void skip_value(int depth = 0) {
        if (depth > 32)
            throw std::runtime_error("cohere_vocab.json: nesting too deep");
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
        } else if (ch == 't') {
            if (src_.substr(pos_, 4) != "true")
                throw std::runtime_error("cohere_vocab.json: invalid literal");
            pos_ += 4;
        } else if (ch == 'f') {
            if (src_.substr(pos_, 5) != "false")
                throw std::runtime_error("cohere_vocab.json: invalid literal");
            pos_ += 5;
        } else if (ch == 'n') {
            if (src_.substr(pos_, 4) != "null")
                throw std::runtime_error("cohere_vocab.json: invalid literal");
            pos_ += 4;
        } else {
            (void)read_number();
        }
    }
};

int parse_hex_byte(std::string_view piece) {
    if (piece.size() != 6 || piece.substr(0, 3) != "<0x" || piece[5] != '>')
        return -1;
    int val = 0;
    for (int k = 3; k < 5; ++k) {
        const char ch = piece[size_t(k)];
        val <<= 4;
        if (ch >= '0' && ch <= '9')
            val |= (ch - '0');
        else if (ch >= 'a' && ch <= 'f')
            val |= 10 + (ch - 'a');
        else if (ch >= 'A' && ch <= 'F')
            val |= 10 + (ch - 'A');
        else
            return -1;
    }
    return val;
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
    const uint16x8_t exp_mask = vdupq_n_u16(0x7c00u);
    uint16x8_t any_nonfinite = vdupq_n_u16(0);
    size_t i = 0;
    for (; i + 8 <= dim; i += 8) {
        const float32x4_t y0 = vmulq_f32(vmulq_f32(vld1q_f32(x + i), vinv), vld1q_f32(w + i));
        const float32x4_t y1 = vmulq_f32(vmulq_f32(vld1q_f32(x + i + 4), vinv), vld1q_f32(w + i + 4));
        const float16x8_t h = vcombine_f16(vcvt_f16_f32(y0), vcvt_f16_f32(y1));
        const uint16x8_t bits = vreinterpretq_u16_f16(h);
        any_nonfinite = vorrq_u16(any_nonfinite, vceqq_u16(vandq_u16(bits, exp_mask), exp_mask));
        vst1q_f16(out + i, h);
    }
    bool ok = vmaxvq_u16(any_nonfinite) == 0u;
    for (; i < dim; ++i) {
        const float y = x[i] * inv_rms * w[i];
        const float16_t h = static_cast<float16_t>(y);
        uint16_t bits = 0;
        std::memcpy(&bits, &h, sizeof(bits));
        if ((bits & 0x7c00u) == 0x7c00u)
            ok = false;
        out[i] = h;
    }
    return ok;
}

float quantize_with_peak_neon(const float *x, int8_t *q, size_t n, float peak) {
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

// Fuses silu(gate) * up + peak scan + symmetric INT8 quantization without intermediate copies or stack buffers.
float swiglu_and_quantize(const float *gu, size_t d_ffn, float *tmp, int8_t *q_out) {
    const float *gate = gu;
    const float *up = gu + d_ffn;
    const float32x4_t vmin = vdupq_n_f32(-40.f);
    const float32x4_t vmax = vdupq_n_f32(40.f);
    const float32x4_t vone = vdupq_n_f32(1.f);
    for (size_t i = 0; i < d_ffn; i += 16) {
        vst1q_f32(tmp + i, vminq_f32(vmaxq_f32(vnegq_f32(vld1q_f32(gate + i)), vmin), vmax));
        vst1q_f32(tmp + i + 4, vminq_f32(vmaxq_f32(vnegq_f32(vld1q_f32(gate + i + 4)), vmin), vmax));
        vst1q_f32(tmp + i + 8, vminq_f32(vmaxq_f32(vnegq_f32(vld1q_f32(gate + i + 8)), vmin), vmax));
        vst1q_f32(tmp + i + 12, vminq_f32(vmaxq_f32(vnegq_f32(vld1q_f32(gate + i + 12)), vmin), vmax));
    }
    const int n_i = int(d_ffn);
    vvexpf(tmp, tmp, &n_i);
    float32x4_t m0 = vdupq_n_f32(0.f), m1 = vdupq_n_f32(0.f);
    float32x4_t m2 = vdupq_n_f32(0.f), m3 = vdupq_n_f32(0.f);
    for (size_t i = 0; i < d_ffn; i += 16) {
        const float32x4_t y0 =
            vmulq_f32(vdivq_f32(vld1q_f32(gate + i), vaddq_f32(vone, vld1q_f32(tmp + i))), vld1q_f32(up + i));
        const float32x4_t y1 = vmulq_f32(
            vdivq_f32(vld1q_f32(gate + i + 4), vaddq_f32(vone, vld1q_f32(tmp + i + 4))), vld1q_f32(up + i + 4));
        const float32x4_t y2 = vmulq_f32(
            vdivq_f32(vld1q_f32(gate + i + 8), vaddq_f32(vone, vld1q_f32(tmp + i + 8))), vld1q_f32(up + i + 8));
        const float32x4_t y3 = vmulq_f32(
            vdivq_f32(vld1q_f32(gate + i + 12), vaddq_f32(vone, vld1q_f32(tmp + i + 12))), vld1q_f32(up + i + 12));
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

float dot_f32_neon(const float *a, const float *b, int dim) {
    float32x4_t acc0 = vdupq_n_f32(0.f);
    float32x4_t acc1 = vdupq_n_f32(0.f);
    int i = 0;
    for (; i + 8 <= dim; i += 8) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    }
    float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; i < dim; ++i)
        sum += a[i] * b[i];
    return sum;
}

// 4-row tiled attention scores: loads q once per 4 K rows and stores 4 scaled scores via vpaddq_f32.
void attn_scores_f32_neon(const float *q, const float *k_rows, int n_rows, int hd, float scale, float *scores) {
    const float32x4_t vscale = vdupq_n_f32(scale);
    int t = 0;
    for (; t + 4 <= n_rows; t += 4) {
        const float *k0 = k_rows + size_t(t) * size_t(hd);
        const float *k1 = k0 + hd;
        const float *k2 = k1 + hd;
        const float *k3 = k2 + hd;
        float32x4_t a0 = vdupq_n_f32(0.f), b0 = vdupq_n_f32(0.f);
        float32x4_t a1 = vdupq_n_f32(0.f), b1 = vdupq_n_f32(0.f);
        float32x4_t a2 = vdupq_n_f32(0.f), b2 = vdupq_n_f32(0.f);
        float32x4_t a3 = vdupq_n_f32(0.f), b3 = vdupq_n_f32(0.f);
        int j = 0;
        for (; j + 8 <= hd; j += 8) {
            const float32x4_t q0 = vld1q_f32(q + j);
            const float32x4_t q1 = vld1q_f32(q + j + 4);
            a0 = vfmaq_f32(a0, q0, vld1q_f32(k0 + j));
            b0 = vfmaq_f32(b0, q1, vld1q_f32(k0 + j + 4));
            a1 = vfmaq_f32(a1, q0, vld1q_f32(k1 + j));
            b1 = vfmaq_f32(b1, q1, vld1q_f32(k1 + j + 4));
            a2 = vfmaq_f32(a2, q0, vld1q_f32(k2 + j));
            b2 = vfmaq_f32(b2, q1, vld1q_f32(k2 + j + 4));
            a3 = vfmaq_f32(a3, q0, vld1q_f32(k3 + j));
            b3 = vfmaq_f32(b3, q1, vld1q_f32(k3 + j + 4));
        }
        const float32x4_t s0 = vaddq_f32(a0, b0), s1 = vaddq_f32(a1, b1);
        const float32x4_t s2 = vaddq_f32(a2, b2), s3 = vaddq_f32(a3, b3);
        const float32x4_t sum4 = vpaddq_f32(vpaddq_f32(s0, s1), vpaddq_f32(s2, s3));
        vst1q_f32(scores + t, vmulq_f32(sum4, vscale));
        if (j < hd) {
            for (int r = 0; r < 4; ++r) {
                float tail = 0.f;
                const float *kr = k_rows + size_t(t + r) * size_t(hd);
                for (int jj = j; jj < hd; ++jj)
                    tail += q[jj] * kr[jj];
                scores[t + r] += tail * scale;
            }
        }
    }
    for (; t < n_rows; ++t)
        scores[t] = dot_f32_neon(q, k_rows + size_t(t) * size_t(hd), hd) * scale;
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
        scores0[t] = dot_f32_neon(q0, kr, hd) * scale;
        scores1[t] = dot_f32_neon(q1, kr, hd) * scale;
    }
}

void softmax_inplace(float *scores, int len) {
    if (len <= 0)
        return;
    if (len == 1) {
        scores[0] = 1.f;
        return;
    }
    float max_v = scores[0];
    int i = 0;
    if (len >= 4) {
        float32x4_t vmax = vld1q_f32(scores);
        for (i = 4; i + 4 <= len; i += 4)
            vmax = vmaxq_f32(vmax, vld1q_f32(scores + i));
        max_v = vmaxvq_f32(vmax);
    }
    for (; i < len; ++i)
        max_v = std::max(max_v, scores[i]);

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

    const float inv = sum > 0.0 ? float(1.0 / sum) : (1.f / float(len));
    const float32x4_t vinv = vdupq_n_f32(inv);
    i = 0;
    for (; i + 4 <= len; i += 4)
        vst1q_f32(scores + i, vmulq_f32(vld1q_f32(scores + i), vinv));
    for (; i < len; ++i)
        scores[i] *= inv;
}

// Register-tiled weighted sum over V rows: holds 64 floats (16 NEON regs) in registers across all t rows.
void weighted_sum_rows(const float *probs, const float *rows, int n_rows, int head_dim, float *out) {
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
            const float *v = rows + size_t(t) * size_t(head_dim) + j;
            const float32x4_t vp = vdupq_n_f32(p);
            a0 = vfmaq_f32(a0, vld1q_f32(v), vp);
            a1 = vfmaq_f32(a1, vld1q_f32(v + 4), vp);
            a2 = vfmaq_f32(a2, vld1q_f32(v + 8), vp);
            a3 = vfmaq_f32(a3, vld1q_f32(v + 12), vp);
            a4 = vfmaq_f32(a4, vld1q_f32(v + 16), vp);
            a5 = vfmaq_f32(a5, vld1q_f32(v + 20), vp);
            a6 = vfmaq_f32(a6, vld1q_f32(v + 24), vp);
            a7 = vfmaq_f32(a7, vld1q_f32(v + 28), vp);
            a8 = vfmaq_f32(a8, vld1q_f32(v + 32), vp);
            a9 = vfmaq_f32(a9, vld1q_f32(v + 36), vp);
            a10 = vfmaq_f32(a10, vld1q_f32(v + 40), vp);
            a11 = vfmaq_f32(a11, vld1q_f32(v + 44), vp);
            a12 = vfmaq_f32(a12, vld1q_f32(v + 48), vp);
            a13 = vfmaq_f32(a13, vld1q_f32(v + 52), vp);
            a14 = vfmaq_f32(a14, vld1q_f32(v + 56), vp);
            a15 = vfmaq_f32(a15, vld1q_f32(v + 60), vp);
        }
        vst1q_f32(out + j, a0);
        vst1q_f32(out + j + 4, a1);
        vst1q_f32(out + j + 8, a2);
        vst1q_f32(out + j + 12, a3);
        vst1q_f32(out + j + 16, a4);
        vst1q_f32(out + j + 20, a5);
        vst1q_f32(out + j + 24, a6);
        vst1q_f32(out + j + 28, a7);
        vst1q_f32(out + j + 32, a8);
        vst1q_f32(out + j + 36, a9);
        vst1q_f32(out + j + 40, a10);
        vst1q_f32(out + j + 44, a11);
        vst1q_f32(out + j + 48, a12);
        vst1q_f32(out + j + 52, a13);
        vst1q_f32(out + j + 56, a14);
        vst1q_f32(out + j + 60, a15);
    }
    if (j < head_dim) {
        std::fill_n(out + j, size_t(head_dim - j), 0.f);
        for (int t = 0; t < n_rows; ++t) {
            const float p = probs[t];
            if (p == 0.f)
                continue;
            const float *v_row = rows + size_t(t) * size_t(head_dim);
            const float32x4_t vp = vdupq_n_f32(p);
            int jj = j;
            for (; jj + 4 <= head_dim; jj += 4)
                vst1q_f32(out + jj, vfmaq_f32(vld1q_f32(out + jj), vld1q_f32(v_row + jj), vp));
            for (; jj < head_dim; ++jj)
                out[jj] += p * v_row[jj];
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
            a0 = vfmaq_f32(a0, v0, vp0);
            b0 = vfmaq_f32(b0, v0, vp1);
            a1 = vfmaq_f32(a1, v1, vp0);
            b1 = vfmaq_f32(b1, v1, vp1);
            a2 = vfmaq_f32(a2, v2, vp0);
            b2 = vfmaq_f32(b2, v2, vp1);
            a3 = vfmaq_f32(a3, v3, vp0);
            b3 = vfmaq_f32(b3, v3, vp1);
            a4 = vfmaq_f32(a4, v4, vp0);
            b4 = vfmaq_f32(b4, v4, vp1);
            a5 = vfmaq_f32(a5, v5, vp0);
            b5 = vfmaq_f32(b5, v5, vp1);
            a6 = vfmaq_f32(a6, v6, vp0);
            b6 = vfmaq_f32(b6, v6, vp1);
            a7 = vfmaq_f32(a7, v7, vp0);
            b7 = vfmaq_f32(b7, v7, vp1);
        }
        vst1q_f32(out0 + j, a0);
        vst1q_f32(out0 + j + 4, a1);
        vst1q_f32(out0 + j + 8, a2);
        vst1q_f32(out0 + j + 12, a3);
        vst1q_f32(out0 + j + 16, a4);
        vst1q_f32(out0 + j + 20, a5);
        vst1q_f32(out0 + j + 24, a6);
        vst1q_f32(out0 + j + 28, a7);
        vst1q_f32(out1 + j, b0);
        vst1q_f32(out1 + j + 4, b1);
        vst1q_f32(out1 + j + 8, b2);
        vst1q_f32(out1 + j + 12, b3);
        vst1q_f32(out1 + j + 16, b4);
        vst1q_f32(out1 + j + 20, b5);
        vst1q_f32(out1 + j + 24, b6);
        vst1q_f32(out1 + j + 28, b7);
    }
    if (j < head_dim) {
        weighted_sum_rows(probs0, rows, n_rows, head_dim, out0);
        weighted_sum_rows(probs1, rows, n_rows, head_dim, out1);
    }
}

float dot_f32_f16_neon(const float *a, const float16_t *b, int dim) {
    float32x4_t acc0 = vdupq_n_f32(0.f);
    float32x4_t acc1 = vdupq_n_f32(0.f);
    int i = 0;
    for (; i + 8 <= dim; i += 8) {
        const float16x8_t hb = vld1q_f16(b + i);
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vcvt_f32_f16(vget_low_f16(hb)));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4), vcvt_high_f32_f16(hb));
    }
    float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; i < dim; ++i)
        sum += a[i] * float(b[i]);
    return sum;
}

// 4-row tiled attention scores over FP16 K rows widened into FP32 FMA accumulators (2x lower KV memory bandwidth).
void attn_scores_f16_neon(const float *q, const float16_t *k_rows, int n_rows, int hd, float scale, float *scores) {
    const float32x4_t vscale = vdupq_n_f32(scale);
    int t = 0;
    for (; t + 4 <= n_rows; t += 4) {
        const float16_t *k0 = k_rows + size_t(t) * size_t(hd);
        const float16_t *k1 = k0 + hd;
        const float16_t *k2 = k1 + hd;
        const float16_t *k3 = k2 + hd;
        float32x4_t a0 = vdupq_n_f32(0.f), b0 = vdupq_n_f32(0.f);
        float32x4_t a1 = vdupq_n_f32(0.f), b1 = vdupq_n_f32(0.f);
        float32x4_t a2 = vdupq_n_f32(0.f), b2 = vdupq_n_f32(0.f);
        float32x4_t a3 = vdupq_n_f32(0.f), b3 = vdupq_n_f32(0.f);
        int j = 0;
        for (; j + 8 <= hd; j += 8) {
            const float32x4_t q0 = vld1q_f32(q + j);
            const float32x4_t q1 = vld1q_f32(q + j + 4);
            const float16x8_t hk0 = vld1q_f16(k0 + j);
            const float16x8_t hk1 = vld1q_f16(k1 + j);
            const float16x8_t hk2 = vld1q_f16(k2 + j);
            const float16x8_t hk3 = vld1q_f16(k3 + j);
            a0 = vfmaq_f32(a0, q0, vcvt_f32_f16(vget_low_f16(hk0)));
            b0 = vfmaq_f32(b0, q1, vcvt_high_f32_f16(hk0));
            a1 = vfmaq_f32(a1, q0, vcvt_f32_f16(vget_low_f16(hk1)));
            b1 = vfmaq_f32(b1, q1, vcvt_high_f32_f16(hk1));
            a2 = vfmaq_f32(a2, q0, vcvt_f32_f16(vget_low_f16(hk2)));
            b2 = vfmaq_f32(b2, q1, vcvt_high_f32_f16(hk2));
            a3 = vfmaq_f32(a3, q0, vcvt_f32_f16(vget_low_f16(hk3)));
            b3 = vfmaq_f32(b3, q1, vcvt_high_f32_f16(hk3));
        }
        const float32x4_t s0 = vaddq_f32(a0, b0), s1 = vaddq_f32(a1, b1);
        const float32x4_t s2 = vaddq_f32(a2, b2), s3 = vaddq_f32(a3, b3);
        const float32x4_t sum4 = vpaddq_f32(vpaddq_f32(s0, s1), vpaddq_f32(s2, s3));
        vst1q_f32(scores + t, vmulq_f32(sum4, vscale));
        if (j < hd) {
            for (int r = 0; r < 4; ++r) {
                float tail = 0.f;
                const float16_t *kr = k_rows + size_t(t + r) * size_t(hd);
                for (int jj = j; jj < hd; ++jj)
                    tail += q[jj] * float(kr[jj]);
                scores[t + r] += tail * scale;
            }
        }
    }
    for (; t < n_rows; ++t)
        scores[t] = dot_f32_f16_neon(q, k_rows + size_t(t) * size_t(hd), hd) * scale;
}

// Register-tiled weighted sum over FP16 V rows widened into FP32 FMA accumulators (64 elements = 1 cache line / load).
void weighted_sum_rows_f16(const float *probs, const float16_t *rows, int n_rows, int head_dim, float *out) {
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
            const float16_t *v = rows + size_t(t) * size_t(head_dim) + j;
            const float32x4_t vp = vdupq_n_f32(p);
            const float16x8_t h0 = vld1q_f16(v);
            const float16x8_t h1 = vld1q_f16(v + 8);
            const float16x8_t h2 = vld1q_f16(v + 16);
            const float16x8_t h3 = vld1q_f16(v + 24);
            const float16x8_t h4 = vld1q_f16(v + 32);
            const float16x8_t h5 = vld1q_f16(v + 40);
            const float16x8_t h6 = vld1q_f16(v + 48);
            const float16x8_t h7 = vld1q_f16(v + 56);
            a0 = vfmaq_f32(a0, vcvt_f32_f16(vget_low_f16(h0)), vp);
            a1 = vfmaq_f32(a1, vcvt_high_f32_f16(h0), vp);
            a2 = vfmaq_f32(a2, vcvt_f32_f16(vget_low_f16(h1)), vp);
            a3 = vfmaq_f32(a3, vcvt_high_f32_f16(h1), vp);
            a4 = vfmaq_f32(a4, vcvt_f32_f16(vget_low_f16(h2)), vp);
            a5 = vfmaq_f32(a5, vcvt_high_f32_f16(h2), vp);
            a6 = vfmaq_f32(a6, vcvt_f32_f16(vget_low_f16(h3)), vp);
            a7 = vfmaq_f32(a7, vcvt_high_f32_f16(h3), vp);
            a8 = vfmaq_f32(a8, vcvt_f32_f16(vget_low_f16(h4)), vp);
            a9 = vfmaq_f32(a9, vcvt_high_f32_f16(h4), vp);
            a10 = vfmaq_f32(a10, vcvt_f32_f16(vget_low_f16(h5)), vp);
            a11 = vfmaq_f32(a11, vcvt_high_f32_f16(h5), vp);
            a12 = vfmaq_f32(a12, vcvt_f32_f16(vget_low_f16(h6)), vp);
            a13 = vfmaq_f32(a13, vcvt_high_f32_f16(h6), vp);
            a14 = vfmaq_f32(a14, vcvt_f32_f16(vget_low_f16(h7)), vp);
            a15 = vfmaq_f32(a15, vcvt_high_f32_f16(h7), vp);
        }
        vst1q_f32(out + j, a0);
        vst1q_f32(out + j + 4, a1);
        vst1q_f32(out + j + 8, a2);
        vst1q_f32(out + j + 12, a3);
        vst1q_f32(out + j + 16, a4);
        vst1q_f32(out + j + 20, a5);
        vst1q_f32(out + j + 24, a6);
        vst1q_f32(out + j + 28, a7);
        vst1q_f32(out + j + 32, a8);
        vst1q_f32(out + j + 36, a9);
        vst1q_f32(out + j + 40, a10);
        vst1q_f32(out + j + 44, a11);
        vst1q_f32(out + j + 48, a12);
        vst1q_f32(out + j + 52, a13);
        vst1q_f32(out + j + 56, a14);
        vst1q_f32(out + j + 60, a15);
    }
    if (j < head_dim) {
        std::fill_n(out + j, size_t(head_dim - j), 0.f);
        for (int t = 0; t < n_rows; ++t) {
            const float p = probs[t];
            if (p == 0.f)
                continue;
            const float16_t *v_row = rows + size_t(t) * size_t(head_dim);
            const float32x4_t vp = vdupq_n_f32(p);
            int jj = j;
            for (; jj + 4 <= head_dim; jj += 4)
                vst1q_f32(out + jj, vfmaq_f32(vld1q_f32(out + jj), vcvt_f32_f16(vld1_f16(v_row + jj)), vp));
            for (; jj < head_dim; ++jj)
                out[jj] += p * float(v_row[jj]);
        }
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
    const float thresh = best_logit - 22.f;
    const float32x4_t vthresh = vdupq_n_f32(thresh);
    float32x4_t s0 = vdupq_n_f32(-std::numeric_limits<float>::infinity());
    float32x4_t s1 = s0, s2 = s0, s3 = s0;

    v = 0;
    for (; v + 16 <= n_vocab; v += 16) {
        const float32x4_t a0 = vld1q_f32(logits + v);
        const float32x4_t a1 = vld1q_f32(logits + v + 4);
        const float32x4_t a2 = vld1q_f32(logits + v + 8);
        const float32x4_t a3 = vld1q_f32(logits + v + 12);
        const uint32x4_t mask = vorrq_u32(vorrq_u32(vcgtq_f32(a0, vthresh), vcgtq_f32(a1, vthresh)),
                                          vorrq_u32(vcgtq_f32(a2, vthresh), vcgtq_f32(a3, vthresh)));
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
    out.best_id = best_id >= 0 ? best_id : 0;
    out.best_logit = best_logit;
    out.second_logit = std::max(second_logit, sec_vec);
    out.z_sum = z_sum;
    return out;
}

} // namespace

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
    VocabJsonReader r(raw);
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

    if (voc.dec_vocab <= 0 || int(voc.raw_pieces.size()) != voc.dec_vocab)
        throw std::runtime_error("cohere: invalid pieces count in " + json_path);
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

CohereMelFrontend::CohereMelFrontend(std::vector<float> fb, const std::vector<float> &win400)
    : filterbank(std::move(fb)), hann512(size_t(n_fft), 0.f) {
    if (filterbank.size() != size_t(mels) * size_t(bins) || win400.size() != size_t(win_length))
        throw std::invalid_argument("cohere: invalid mel filterbank or 400-sample Hann window");
    const size_t pad_left = size_t(n_fft - win_length) / 2; // 56
    std::copy(win400.begin(), win400.end(), hann512.begin() + std::ptrdiff_t(pad_left));
}

const std::vector<float> &CohereMelFrontend::compute(const float *samples, int n, int &out_frames,
                                                     CohereMelScratch &sc) const {
    if (filterbank.size() != size_t(mels) * size_t(bins) || hann512.size() != size_t(n_fft))
        throw std::invalid_argument("cohere: mel frontend uninitialized");
    if (!samples || n < 2 * hop) {
        out_frames = 0;
        sc.mel.clear();
        return sc.mel;
    }

    constexpr int pad = n_fft / 2; // 256 zero-padding on both sides (torch.stft center=True, pad_mode='constant')
    const int frames = n / hop;
    out_frames = frames;
    const size_t count = size_t(frames);

    size_t same = 0;
    if (sc.prev_len >= 2 * hop && sc.cached_frames > 0 && sc.prev_samples.size() >= size_t(sc.prev_len)) {
        const size_t lim = std::min(size_t(n), size_t(sc.prev_len));
        const auto *cur_bits = reinterpret_cast<const uint32_t *>(samples);
        const auto *prev_bits = reinterpret_cast<const uint32_t *>(sc.prev_samples.data());
        while (same < lim && cur_bits[same] == prev_bits[same])
            ++same;
    }

    const size_t signal_end = size_t(pad + n);
    const size_t total_padded = std::max(size_t(n + 2 * pad), size_t((frames - 1) * hop + n_fft));
    float *padded_base = reserve_buf(sc.padded, total_padded);
    std::fill_n(padded_base, size_t(pad), 0.f);
    float *x = padded_base + pad;
    x[0] = samples[0];
    constexpr float minus_preemph = -preemphasis;
    vDSP_vsma(samples, 1, &minus_preemph, samples + 1, 1, x + 1, 1, size_t(n - 1));
    std::fill(padded_base + signal_end, padded_base + total_padded, 0.f);

    const size_t reusable =
        (same == size_t(n) && n == sc.prev_len)
            ? std::min(count, size_t(sc.cached_frames))
            : (same > size_t(pad) ? std::min({count, size_t(sc.cached_frames), (same - size_t(pad)) / size_t(hop) + 1})
                                  : 0);
    sc.cached_frames = 0;
    sc.prev_len = 0;

    constexpr int half = n_fft / 2;
    float *power = reserve_buf(sc.power, count * size_t(bins));
    const FFTSetup setup = fft512_setup();
    static const size_t stft_lanes = std::min<size_t>(simd::perf_lanes(), max_stem_lanes);
    const size_t dirty = count - reusable;

    struct StftJob {
        const float *padded;
        const float *hann;
        float *power;
        FFTSetup setup;
        size_t base;
        size_t count;
        size_t share;
    };
    const auto run_stft = [](void *ctx, size_t lane) {
        const auto &j = *static_cast<const StftJob *>(ctx);
        const size_t begin = j.base + lane * j.share;
        const size_t end = std::min(j.count, begin + j.share);
        if (begin >= end)
            return;
        alignas(64) std::array<float, n_fft + 4> split_buf{};
        DSPSplitComplex split{split_buf.data(), split_buf.data() + half + 4};
        constexpr float quarter = 0.25f;
        for (size_t f = begin; f < end; ++f) {
            const float *frame_x = j.padded + f * size_t(hop);
            vDSP_vmul(frame_x, 2, j.hann, 2, split.realp, 1, half);
            vDSP_vmul(frame_x + 1, 2, j.hann + 1, 2, split.imagp, 1, half);
            vDSP_fft_zrip(j.setup, &split, 1, 9, kFFTDirection_Forward);
            const float dc = 0.5f * split.realp[0], nyquist = 0.5f * split.imagp[0];
            float *row = j.power + f * size_t(bins);
            vDSP_zvmags(&split, 1, row, 1, half);
            vDSP_vsmul(row, 1, &quarter, row, 1, half);
            row[0] = dc * dc;
            row[half] = nyquist * nyquist;
        }
    };
    if (dirty > 0) {
        if (stft_lanes > 1 && dirty >= 640) {
            StftJob job{sc.padded.data(), hann512.data(), power, setup, reusable, count,
                        (dirty + stft_lanes - 1) / stft_lanes};
            dispatch_apply_f(stft_lanes, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), &job, run_stft);
        } else {
            StftJob job{sc.padded.data(), hann512.data(), power, setup, reusable, count, dirty};
            run_stft(&job, 0);
        }
    }

    const size_t total = size_t(mels) * count;
    float *mel_mf = reserve_buf(sc.mel_mf, total);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, mels, frames, bins, 1.f, filterbank.data(), bins, power, bins,
                0.f, mel_mf, frames);
    const float guard = log_guard;
    vDSP_vsadd(mel_mf, 1, &guard, mel_mf, 1, total);
    const int total_i = int(total);
    vvlogf(mel_mf, mel_mf, &total_i);

    // Per-bin Bessel sample standard deviation (frames - 1 degrees of freedom).
    const float dof = float(std::max(1, frames - 1));
    for (int m = 0; m < mels; ++m) {
        float *row = mel_mf + size_t(m) * count;
        float mean = 0.f, sum_sq = 0.f;
        vDSP_meanv(row, 1, &mean, count);
        const float shift = -mean;
        vDSP_vsadd(row, 1, &shift, row, 1, count);
        vDSP_svesq(row, 1, &sum_sq, count);
        const float inv_std = 1.f / (std::sqrt(sum_sq / dof) + norm_eps);
        vDSP_vsmul(row, 1, &inv_std, row, 1, count);
    }

    sc.mel.resize(total);
    vDSP_mtrans(mel_mf, 1, sc.mel.data(), 1, count, size_t(mels));
    if (!ane_io::all_finite(sc.mel.data(), sc.mel.size()))
        throw std::invalid_argument("cohere: non-finite mel spectrogram");

    float *prev_dst = reserve_buf(sc.prev_samples, size_t(n));
    if (same < size_t(n))
        std::copy_n(samples + same, size_t(n) - same, prev_dst + same);
    sc.prev_len = n;
    sc.cached_frames = frames;
    return sc.mel;
}

const std::vector<float> &CohereSubsampling::run(const float *mel, int frames, Scratch &sc, int &out_t) const {
    if (frames <= 0 || !mel) {
        out_t = 0;
        sc.planar.clear();
        return sc.planar;
    }
    const int h1 = (frames + 1) / 2, w1 = mels / 2;
    const int h2 = (h1 + 1) / 2, w2 = w1 / 2;
    const int hw1 = h1 * w1, hw2 = h2 * w2;
    float *col = reserve_buf(sc.b, std::max(size_t(conv0_taps) * size_t(hw1), size_t(sub_channels) * size_t(hw2)));
    std::fill_n(col + 9 * size_t(hw1), size_t(hw1), 1.f);

    for (int oh = 0; oh < h1; ++oh) {
        const int ih_base = oh * 2 - 1;
        const int row_base = oh * w1;
        for (int kh = 0; kh < 3; ++kh) {
            const int ih = ih_base + kh;
            float *c0 = col + size_t(kh * 3 + 0) * size_t(hw1) + size_t(row_base);
            float *c1 = col + size_t(kh * 3 + 1) * size_t(hw1) + size_t(row_base);
            float *c2 = col + size_t(kh * 3 + 2) * size_t(hw1) + size_t(row_base);
            if (ih < 0 || ih >= frames) {
                std::fill_n(c0, w1, 0.f);
                std::fill_n(c1, w1, 0.f);
                std::fill_n(c2, w1, 0.f);
                continue;
            }
            const float *mrow = mel + size_t(ih) * size_t(mels);
            c0[0] = 0.f;
            c1[0] = mrow[0];
            c2[0] = mrow[1];
            for (int ow = 1; ow < w1 - 1; ++ow) {
                const int iw = ow * 2;
                c0[ow] = mrow[iw - 1];
                c1[ow] = mrow[iw];
                c2[ow] = mrow[iw + 1];
            }
            c0[w1 - 1] = mrow[mels - 3];
            c1[w1 - 1] = mrow[mels - 2];
            c2[w1 - 1] = mrow[mels - 1];
        }
    }

    float *x2 = reserve_buf(sc.a, size_t(sub_channels) * size_t(hw2));
    static const size_t stem_lanes = std::min<size_t>(simd::perf_lanes(), max_stem_lanes);
    float *x1 = reserve_buf(sc.block, stem_lanes * size_t(conv0_block) * size_t(hw1));
    StemJobCohere job{c0_wb.data(), col, dw1_w.data(), dw1_b.data(), x1, x2, h1, w1, hw1, hw2, stem_lanes};
    if (stem_lanes == 1)
        stem_lane_cohere(&job, 0);
    else
        dispatch_apply_f(stem_lanes, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), &job, stem_lane_cohere);

    float *x3 = sc.b.data();
    pointwise_silu(x2, hw2, pw1_w.data(), pw1_b.data(), x3);
    const int h3 = (h2 + 1) / 2, w3 = w2 / 2, hw3 = h3 * w3;
    float *x5 = sc.a.data();
    depthwise_3x3_s2_plain(x3, sub_channels, h2, w2, dw2_w.data(), dw2_b.data(), x5);
    float *x6 = sc.b.data();
    pointwise_silu(x5, hw3, pw2_w.data(), pw2_b.data(), x6);

    out_t = h3;
    const size_t t_len = size_t(out_t);
    float *feat = sc.a.data();
    for (int c = 0; c < sub_channels; ++c)
        vDSP_mtrans(x6 + size_t(c) * t_len * size_t(w3), 1, feat + size_t(c * w3) * t_len, 1, size_t(w3), t_len);

    sc.planar.resize(size_t(enc_hidden) * t_len);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, enc_hidden, out_t, feat_dim, 1.f, out_w.data(), feat_dim,
                feat, out_t, 0.f, sc.planar.data(), out_t);
    for (int c = 0; c < enc_hidden; ++c) {
        float *row = sc.planar.data() + size_t(c) * t_len;
        vDSP_vsadd(row, 1, out_b.data() + c, row, 1, t_len);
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
    simd::dequantize_row(lm_head, size_t(tok_id), dst);
}

std::vector<Word> CohereDecoder::decode(const float *enc_row, int valid_t, size_t n_samples, Language language,
                                        bool clean_mode, size_t lanes, Scratch &sc) const {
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

    const size_t cross_score_stride = (size_t(valid_t) + 31u) & ~size_t(31u);
    reserve_buf(sc.cross_k, size_t(n_layers) * size_t(q_heads) * size_t(valid_t) * size_t(hd));
    reserve_buf(sc.cross_v, size_t(n_layers) * size_t(q_heads) * size_t(valid_t) * size_t(hd));
    reserve_buf(sc.self_k, size_t(n_layers) * size_t(kv_heads) * size_t(max_pos) * size_t(hd));
    reserve_buf(sc.self_v, size_t(n_layers) * size_t(kv_heads) * size_t(max_pos) * size_t(hd));
    reserve_buf(sc.logits, size_t(n_vocab));
    reserve_buf(sc.scores, size_t(std::max(max_pos, valid_t)));
    reserve_buf(sc.scores2, size_t(std::max(max_pos, valid_t)));
    reserve_buf(sc.cross_scores, size_t(q_heads) * cross_score_stride);
    reserve_buf(sc.gu_buf, size_t(2 * d_ffn));
    reserve_buf(sc.ffn_mid, size_t(d_ffn));
    reserve_buf(sc.q_buf, size_t(std::max({d_dec, d_enc, d_ffn})));
    reserve_buf(sc.enc_q, size_t(valid_t) * size_t(d_enc));
    reserve_buf(sc.enc_s, size_t(valid_t));
    reserve_buf(sc.kv_tmp, size_t(valid_t) * size_t(2 * q_heads * hd));
    reserve_buf(sc.cos_tab, size_t(half_hd));
    reserve_buf(sc.sin_tab, size_t(half_hd));
    reserve_buf(sc.cur_x, size_t(d_dec));
    reserve_buf(sc.norm_x, size_t(d_dec));
    reserve_buf(sc.proj_out, size_t(d_dec));
    reserve_buf(sc.attn_cat, size_t(d_dec));
    reserve_buf(sc.qkv_buf, size_t(qkv_dim));
    reserve_buf(sc.cq_buf, size_t(cq_dim));
    reserve_buf(sc.pf_x, size_t(prompt_len) * size_t(d_dec));
    reserve_buf(sc.pf_norm, size_t(prompt_len) * size_t(d_dec));
    reserve_buf(sc.pf_q, size_t(prompt_len) * size_t(std::max(d_dec, d_ffn)));
    reserve_buf(sc.pf_s, size_t(prompt_len));
    reserve_buf(sc.pf_qkv, size_t(prompt_len) * size_t(qkv_dim));
    reserve_buf(sc.pf_cq, size_t(prompt_len) * size_t(cq_dim));
    reserve_buf(sc.pf_attn, size_t(prompt_len) * size_t(d_dec));
    reserve_buf(sc.pf_proj, size_t(prompt_len) * size_t(d_dec));
    reserve_buf(sc.pf_gu, size_t(prompt_len) * size_t(2 * d_ffn));
    reserve_buf(sc.pf_ffn, size_t(prompt_len) * size_t(d_ffn));
    reserve_buf(sc.align_attn, size_t(valid_t));
    reserve_buf(sc.token_attn, size_t(max_gen) * size_t(valid_t));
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
                const float angle = float(pos) * rope_inv_freq[size_t(j)];
                sc.cos_tab[size_t(j)] = std::cos(angle);
                sc.sin_tab[size_t(j)] = std::sin(angle);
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
                softmax_inplace(sc.scores.data(), seq_len);
                softmax_inplace(sc.scores2.data(), seq_len);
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
            attn_scores_f32_neon(q_ptr + size_t(qh * hd), k_base, seq_len, hd, inv_sqrt_hd, sc.scores.data());
            softmax_inplace(sc.scores.data(), seq_len);
            weighted_sum_rows(sc.scores.data(), v_base, seq_len, hd, attn_out + size_t(qh * hd));
        }
    };

    // Persistent RAII-scoped lock-free LaneTeam owned by CohereDecoder across chunks/utterances (zero globals).
    const size_t eff_lanes = std::clamp<size_t>(lanes, 1, simd::LaneTeam::max_team_lanes);
    if (!team_ || team_->lanes() != eff_lanes)
        team_ = std::make_unique<simd::LaneTeam>(eff_lanes);
    simd::LaneTeam &team = *team_;

    const auto run_cross_attn = [&](int l, bool record_align, float *cq_ptr, const float *cross_qn, float *attn_out) {
        const size_t head_stride = size_t(valid_t) * size_t(hd);
        const float16_t *ck_layer = sc.cross_k.data() + size_t(l) * size_t(q_heads) * head_stride;
        const float16_t *cv_layer = sc.cross_v.data() + size_t(l) * size_t(q_heads) * head_stride;

        const auto run_head = [&](int qh) {
            float *cq_vec = cq_ptr + size_t(qh * hd);
            rmsnorm_inplace(cq_vec, cross_qn, size_t(hd), eps);
            float *h_scores = sc.cross_scores.data() + size_t(qh) * cross_score_stride;
            attn_scores_f16_neon(cq_vec, ck_layer + size_t(qh) * head_stride, valid_t, hd, inv_sqrt_hd, h_scores);
            softmax_inplace(h_scores, valid_t);
            weighted_sum_rows_f16(h_scores, cv_layer + size_t(qh) * head_stride, valid_t, hd,
                                  attn_out + size_t(qh * hd));
        };

        if (team.lanes() > 1 && q_heads > 1 && valid_t >= 8) {
            struct CrossHeadJob {
                decltype(run_head) *fn;
                size_t n_heads;
                alignas(128) std::atomic<size_t> next_head;
                CrossHeadJob(decltype(run_head) *f, size_t n) : fn(f), n_heads(n), next_head(0) {}
            };
            CrossHeadJob job(&run_head, size_t(q_heads));
            const auto worker = [](void *ctx, size_t /*lane*/) {
                auto &j = *static_cast<CrossHeadJob *>(ctx);
                for (;;) {
                    const size_t qh = j.next_head.fetch_add(1, std::memory_order_relaxed);
                    if (qh >= j.n_heads)
                        break;
                    (*j.fn)(int(qh));
                }
            };
            team.parallel_for(std::min(size_t(q_heads), team.lanes()), worker, &job);
        } else {
            for (int qh = 0; qh < q_heads; ++qh)
                run_head(qh);
        }

        if (record_align) {
            const float inv_qh = 1.f / float(q_heads);
            for (int qh = 0; qh < q_heads; ++qh) {
                const float *h_scores = sc.cross_scores.data() + size_t(qh) * cross_score_stride;
                for (int t = 0; t < valid_t; ++t)
                    sc.align_attn[size_t(t)] += h_scores[t] * inv_qh;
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
        team.gemm8(ly.cross_kv, sc.enc_q.data(), sc.enc_s.data(), size_t(valid_t), sc.kv_tmp.data());
        const size_t head_stride = size_t(valid_t) * size_t(hd);
        float16_t *k_layer = sc.cross_k.data() + size_t(l) * size_t(q_heads) * head_stride;
        float16_t *v_layer = sc.cross_v.data() + size_t(l) * size_t(q_heads) * head_stride;
        std::atomic<bool> kv_ok{true};
        const auto pack_head = [&](int qh) {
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
        };
        if (team.lanes() > 1 && q_heads > 1 && valid_t >= 8) {
            struct PackHeadJob {
                decltype(pack_head) *fn;
                size_t n_heads;
                alignas(128) std::atomic<size_t> next_head;
                PackHeadJob(decltype(pack_head) *f, size_t n) : fn(f), n_heads(n), next_head(0) {}
            };
            PackHeadJob job(&pack_head, size_t(q_heads));
            const auto worker = [](void *ctx, size_t /*lane*/) {
                auto &j = *static_cast<PackHeadJob *>(ctx);
                for (;;) {
                    const size_t qh = j.next_head.fetch_add(1, std::memory_order_relaxed);
                    if (qh >= j.n_heads)
                        break;
                    (*j.fn)(int(qh));
                }
            };
            team.parallel_for(std::min(size_t(q_heads), team.lanes()), worker, &job);
        } else {
            for (int qh = 0; qh < q_heads; ++qh)
                pack_head(qh);
        }
        if (!kv_ok.load(std::memory_order_relaxed))
            throw std::runtime_error("cohere: non-finite or out-of-range cross-attention KV");
    }

    // 2a. Batched 6-token prompt prefill: streams all decoder weights 1x instead of 6x (exact integer-identical dots).
    // On the final decoder layer (l == n_layers - 1), self-KV is still populated for all prompt positions, while
    // post-KV projections (self_attn/self_o/cross_attn/FFN) run only on the final prompt token (p == prompt_len - 1),
    // because prefix hidden states p < prompt_len - 1 have no downstream consumers (0-ULP identical).
    const int align_layer = n_layers >= 2 ? (n_layers / 2) : 0;
    for (int p = 0; p < prompt_len; ++p) {
        sc.history.push_back(prompt[size_t(p)]);
        lookup_embedding(prompt[size_t(p)], sc.pf_x.data() + size_t(p) * size_t(d_dec));
    }
    std::fill_n(sc.align_attn.data(), size_t(valid_t), 0.f);

    for (int l = 0; l < n_layers; ++l) {
        const auto &ly = layers[size_t(l)];
        const bool last_layer = (l == n_layers - 1);

        // a) Batched self-attention QKV + causal self-attention + O
        for (int p = 0; p < prompt_len; ++p) {
            sc.pf_s[size_t(p)] = rmsnorm_and_quantize(sc.pf_x.data() + size_t(p) * size_t(d_dec), ly.self_norm.data(),
                                                      size_t(d_dec), eps, sc.pf_norm.data() + size_t(p) * size_t(d_dec),
                                                      sc.pf_q.data() + size_t(p) * size_t(d_dec));
        }
        team.gemm8(ly.self_qkv, sc.pf_q.data(), sc.pf_s.data(), size_t(prompt_len), sc.pf_qkv.data());
        for (int p = 0; p < prompt_len; ++p) {
            const float *c_tab = nullptr, *s_tab = nullptr;
            rope_for(p, c_tab, s_tab);
            float *q_ptr = sc.pf_qkv.data() + size_t(p) * size_t(qkv_dim);
            float *k_ptr = q_ptr + size_t(q_heads * hd);
            const float *v_ptr = k_ptr + size_t(kv_heads * hd);
            if (!last_layer || p == prompt_len - 1) {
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
                    ((size_t(l) * size_t(kv_heads) + size_t(kh)) * size_t(max_pos) + size_t(p)) * size_t(hd);
                std::copy_n(kh_vec, hd, sc.self_k.data() + cache_off);
                std::copy_n(v_ptr + size_t(kh * hd), hd, sc.self_v.data() + cache_off);
            }
        }
        if (last_layer) {
            std::copy_n(sc.pf_x.data() + size_t(prompt_len - 1) * size_t(d_dec), d_dec, sc.cur_x.data());
            const float *last_q = sc.pf_qkv.data() + size_t(prompt_len - 1) * size_t(qkv_dim);
            run_self_attn(l, prompt_len, last_q, sc.attn_cat.data());
            const float s_ao = simd::quantize_vec(sc.attn_cat.data(), sc.q_buf.data(), size_t(d_dec));
            team.gemv8(ly.self_o, sc.q_buf.data(), s_ao, sc.proj_out.data());
            add_inplace_neon(sc.cur_x.data(), sc.proj_out.data(), size_t(d_dec));

            const float s_cq =
                rmsnorm_and_quantize(sc.cur_x.data(), ly.cross_norm.data(), size_t(d_dec), eps, sc.norm_x.data(),
                                     sc.q_buf.data());
            team.gemv8(ly.cross_q, sc.q_buf.data(), s_cq, sc.cq_buf.data());
            run_cross_attn(l, l == align_layer, sc.cq_buf.data(), ly.cross_qn.data(), sc.attn_cat.data());
            const float s_co = simd::quantize_vec(sc.attn_cat.data(), sc.q_buf.data(), size_t(d_dec));
            team.gemv8(ly.cross_o, sc.q_buf.data(), s_co, sc.proj_out.data());
            add_inplace_neon(sc.cur_x.data(), sc.proj_out.data(), size_t(d_dec));

            const float s_ffn =
                rmsnorm_and_quantize(sc.cur_x.data(), ly.ffn_norm.data(), size_t(d_dec), eps, sc.norm_x.data(),
                                     sc.q_buf.data());
            team.gemv8(ly.ffn_gu, sc.q_buf.data(), s_ffn, sc.gu_buf.data());
            const float s_mid =
                swiglu_and_quantize(sc.gu_buf.data(), size_t(d_ffn), sc.ffn_mid.data(), sc.q_buf.data());
            team.gemv8(ly.ffn_down, sc.q_buf.data(), s_mid, sc.proj_out.data());
            add_inplace_neon(sc.cur_x.data(), sc.proj_out.data(), size_t(d_dec));
            break;
        }
        for (int p = 0; p < prompt_len; ++p) {
            const float *q_ptr = sc.pf_qkv.data() + size_t(p) * size_t(qkv_dim);
            float *attn_out = sc.pf_attn.data() + size_t(p) * size_t(d_dec);
            run_self_attn(l, p + 1, q_ptr, attn_out);
            sc.pf_s[size_t(p)] = simd::quantize_vec(attn_out, sc.pf_q.data() + size_t(p) * size_t(d_dec), size_t(d_dec));
        }
        team.gemm8(ly.self_o, sc.pf_q.data(), sc.pf_s.data(), size_t(prompt_len), sc.pf_proj.data());
        add_inplace_neon(sc.pf_x.data(), sc.pf_proj.data(), size_t(prompt_len) * size_t(d_dec));

        // b) Batched cross-attention Q + cross-attention + O
        for (int p = 0; p < prompt_len; ++p) {
            sc.pf_s[size_t(p)] = rmsnorm_and_quantize(sc.pf_x.data() + size_t(p) * size_t(d_dec), ly.cross_norm.data(),
                                                      size_t(d_dec), eps, sc.pf_norm.data() + size_t(p) * size_t(d_dec),
                                                      sc.pf_q.data() + size_t(p) * size_t(d_dec));
        }
        team.gemm8(ly.cross_q, sc.pf_q.data(), sc.pf_s.data(), size_t(prompt_len), sc.pf_cq.data());
        for (int p = 0; p < prompt_len; ++p) {
            float *cq_ptr = sc.pf_cq.data() + size_t(p) * size_t(cq_dim);
            float *attn_out = sc.pf_attn.data() + size_t(p) * size_t(d_dec);
            run_cross_attn(l, (p == prompt_len - 1 && l == align_layer), cq_ptr, ly.cross_qn.data(), attn_out);
            sc.pf_s[size_t(p)] = simd::quantize_vec(attn_out, sc.pf_q.data() + size_t(p) * size_t(d_dec), size_t(d_dec));
        }
        team.gemm8(ly.cross_o, sc.pf_q.data(), sc.pf_s.data(), size_t(prompt_len), sc.pf_proj.data());
        add_inplace_neon(sc.pf_x.data(), sc.pf_proj.data(), size_t(prompt_len) * size_t(d_dec));

        // c) Batched SwiGLU FFN
        for (int p = 0; p < prompt_len; ++p) {
            sc.pf_s[size_t(p)] = rmsnorm_and_quantize(sc.pf_x.data() + size_t(p) * size_t(d_dec), ly.ffn_norm.data(),
                                                      size_t(d_dec), eps, sc.pf_norm.data() + size_t(p) * size_t(d_dec),
                                                      sc.pf_q.data() + size_t(p) * size_t(d_dec));
        }
        team.gemm8(ly.ffn_gu, sc.pf_q.data(), sc.pf_s.data(), size_t(prompt_len), sc.pf_gu.data());
        for (int p = 0; p < prompt_len; ++p) {
            sc.pf_s[size_t(p)] =
                swiglu_and_quantize(sc.pf_gu.data() + size_t(p) * size_t(2 * d_ffn), size_t(d_ffn),
                                    sc.pf_ffn.data() + size_t(p) * size_t(d_ffn),
                                    sc.pf_q.data() + size_t(p) * size_t(d_ffn));
        }
        team.gemm8(ly.ffn_down, sc.pf_q.data(), sc.pf_s.data(), size_t(prompt_len), sc.pf_proj.data());
        add_inplace_neon(sc.pf_x.data(), sc.pf_proj.data(), size_t(prompt_len) * size_t(d_dec));
    }

    // 2b. Autoregressive greedy decode (pos = prompt_len - 1 emits the first generated token from prefill state;
    // running up to max_pos - 2 yields at most max_gen steps so step < max_gen always holds for sc.token_attn).
    for (int pos = prompt_len - 1; pos < max_pos - 1; ++pos) {
        if (pos >= prompt_len) {
            const int tok_id = sc.history[size_t(pos)];
            lookup_embedding(tok_id, sc.cur_x.data());

            const float *c_tab = nullptr, *s_tab = nullptr;
            rope_for(pos, c_tab, s_tab);
            std::fill_n(sc.align_attn.data(), size_t(valid_t), 0.f);

            for (int l = 0; l < n_layers; ++l) {
                const auto &ly = layers[size_t(l)];

                // a) Self-attention (GQA 8Q / 4KV + QK RMSNorm + 1D RoPE)
                const float s_self =
                    rmsnorm_and_quantize(sc.cur_x.data(), ly.self_norm.data(), size_t(d_dec), eps, sc.norm_x.data(),
                                         sc.q_buf.data());
                team.gemv8(ly.self_qkv, sc.q_buf.data(), s_self, sc.qkv_buf.data());

                float *q_ptr = sc.qkv_buf.data();
                float *k_ptr = sc.qkv_buf.data() + size_t(q_heads * hd);
                const float *v_ptr = k_ptr + size_t(kv_heads * hd);

                for (int qh = 0; qh < q_heads; ++qh) {
                    float *qh_vec = q_ptr + size_t(qh * hd);
                    rmsnorm_inplace(qh_vec, ly.self_qn.data(), size_t(hd), eps);
                    apply_rope_1d_vec(qh_vec, c_tab, s_tab, hd);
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

                run_self_attn(l, pos + 1, q_ptr, sc.attn_cat.data());

                const float s_ao = simd::quantize_vec(sc.attn_cat.data(), sc.q_buf.data(), size_t(d_dec));
                team.gemv8(ly.self_o, sc.q_buf.data(), s_ao, sc.proj_out.data());
                add_inplace_neon(sc.cur_x.data(), sc.proj_out.data(), size_t(d_dec));

                // b) Cross-attention (8Q / 8KV + QK RMSNorm, no RoPE)
                const float s_cq =
                    rmsnorm_and_quantize(sc.cur_x.data(), ly.cross_norm.data(), size_t(d_dec), eps, sc.norm_x.data(),
                                         sc.q_buf.data());
                team.gemv8(ly.cross_q, sc.q_buf.data(), s_cq, sc.cq_buf.data());

                run_cross_attn(l, l == align_layer, sc.cq_buf.data(), ly.cross_qn.data(), sc.attn_cat.data());

                const float s_co = simd::quantize_vec(sc.attn_cat.data(), sc.q_buf.data(), size_t(d_dec));
                team.gemv8(ly.cross_o, sc.q_buf.data(), s_co, sc.proj_out.data());
                add_inplace_neon(sc.cur_x.data(), sc.proj_out.data(), size_t(d_dec));

                // c) SwiGLU FFN
                const float s_ffn =
                    rmsnorm_and_quantize(sc.cur_x.data(), ly.ffn_norm.data(), size_t(d_dec), eps, sc.norm_x.data(),
                                         sc.q_buf.data());
                team.gemv8(ly.ffn_gu, sc.q_buf.data(), s_ffn, sc.gu_buf.data());
                const float s_mid =
                    swiglu_and_quantize(sc.gu_buf.data(), size_t(d_ffn), sc.ffn_mid.data(), sc.q_buf.data());
                team.gemv8(ly.ffn_down, sc.q_buf.data(), s_mid, sc.proj_out.data());
                add_inplace_neon(sc.cur_x.data(), sc.proj_out.data(), size_t(d_dec));
            }
        }

        const float s_out =
            rmsnorm_and_quantize(sc.cur_x.data(), final_norm.data(), size_t(d_dec), eps, sc.norm_x.data(),
                                 sc.q_buf.data());
        team.gemv8(lm_head, sc.q_buf.data(), s_out, sc.logits.data());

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

        // Guard against degenerate periodic repetition loops (periods 1..8) within generated tokens.
        const size_t g_sz = sc.gen_ids.size();
        bool rep_loop = false;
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
            if (match) {
                const size_t trimmed = g_sz - cmp;
                sc.gen_ids.resize(trimmed);
                sc.gen_probs.resize(trimmed);
                sc.gen_margins.resize(trimmed);
                rep_loop = true;
                break;
            }
        }
        if (rep_loop)
            break;
    }

    // 3. Group decoded bytes into whitespace-delimited words, referencing onset/last cross-attention by step index.
    struct RawWord {
        std::string text;
        double log_prob_sum = 0.0;
        size_t n_toks = 0;
        float min_margin = 1.f;
        int onset_step = -1;
        int last_step = -1;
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
        for (char ch : bytes) {
            if (ch == ' ' || ch == char(9) || ch == char(10) || ch == char(13)) {
                flush_cur();
            } else {
                if (!in_word) {
                    in_word = true;
                    cur_word.onset_step = int(step);
                }
                cur_word.last_step = int(step);
                cur_word.text += ch;
                if (!tok_recorded) {
                    cur_word.log_prob_sum += std::log(double(std::max(gprob, 1e-6f)));
                    cur_word.n_toks += 1;
                    cur_word.min_margin = std::min(cur_word.min_margin, gmargin);
                    tok_recorded = true;
                }
            }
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
            if (rw.last_step >= 0 && size_t(rw.last_step) < sc.gen_ids.size() && peak_f < f_cap) {
                const float *attn = sc.token_attn.data() + size_t(rw.last_step) * size_t(valid_t);
                float best_a = attn[size_t(peak_f)];
                for (int f = peak_f + 1; f < f_cap; ++f) {
                    if (attn[size_t(f)] > best_a) {
                        best_a = attn[size_t(f)];
                        peak_f = f;
                    }
                }
            }
            const size_t peak_end = std::min(n_samples, size_t(peak_f + 2) * frame_samples);
            const size_t span_frames = std::max<size_t>(2, std::min<size_t>(6, rw.n_toks + 1));
            const size_t fallback_end = std::min(n_samples, start_s + span_frames * frame_samples);
            end_s = std::max({peak_end, fallback_end, std::min(n_samples, start_s + frame_samples / 2)});
        }
        words.push_back(Word{rw.text, start_s, end_s, std::clamp(conf, 0.f, 1.f), std::clamp(rw.min_margin, 0.f, 1.f)});
    }
    return words;
}

size_t CohereDecoder::quantized_weight_bytes() const {
    const auto m8_bytes = [](const simd::Matrix8 &m) -> size_t {
        return m.w.size() * sizeof(int8_t) + m.scale.size() * sizeof(float);
    };
    size_t total = m8_bytes(lm_head);
    for (const auto &ly : layers) {
        total += m8_bytes(ly.self_qkv) + m8_bytes(ly.self_o);
        total += m8_bytes(ly.cross_q) + m8_bytes(ly.cross_kv) + m8_bytes(ly.cross_o);
        total += m8_bytes(ly.ffn_gu) + m8_bytes(ly.ffn_down);
    }
    return total;
}

size_t CohereDecoder::total_weight_bytes() const {
    size_t total = quantized_weight_bytes();
    total += special_embeds.ids.size() * sizeof(uint16_t) + special_embeds.vecs.size() * sizeof(float);
    total += final_norm.size() * sizeof(float) + rope_inv_freq.size() * sizeof(float);
    total += (rope_cos.size() + rope_sin.size()) * sizeof(float);
    for (const auto &ly : layers) {
        total += (ly.self_norm.size() + ly.self_qn.size() + ly.self_kn.size() + ly.cross_norm.size() +
                  ly.cross_qn.size() + ly.cross_kn.size() + ly.ffn_norm.size()) *
                 sizeof(float);
    }
    return total;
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
    if (vocab.dec_layers <= 0 || n_voc <= 0)
        throw std::runtime_error("cohere: dec_layers and dec_vocab must be positive");

    ane_io::SafetensorsFile st(safetensors_path);

    auto fb = st.take_f32("mel.filters", {mels, bins});
    const auto win400 = st.take_f32("mel.window", {win_length});
    CohereMelFrontend mel(std::move(fb), win400);

    CohereSubsampling sub{};
    sub.enc_hidden = vocab.enc_hidden;
    {
        const auto w0 = st.take_f32("sub.conv0.w", {sub_channels, 1, 3, 3});
        const auto b0 = st.take_f32("sub.conv0.b", {sub_channels});
        sub.c0_wb.resize(size_t(sub_channels) * size_t(conv0_taps));
        for (int c = 0; c < sub_channels; ++c) {
            std::copy_n(w0.data() + size_t(c) * 9, 9, sub.c0_wb.data() + size_t(c) * size_t(conv0_taps));
            sub.c0_wb[size_t(c) * size_t(conv0_taps) + 9] = b0[size_t(c)];
        }
    }
    sub.dw1_w = st.take_f32("sub.dw1.w", {sub_channels, 1, 3, 3});
    sub.dw1_b = st.take_f32("sub.dw1.b", {sub_channels});
    sub.pw1_w = st.take_f32("sub.pw1.w", {sub_channels, sub_channels});
    sub.pw1_b = st.take_f32("sub.pw1.b", {sub_channels});
    sub.dw2_w = st.take_f32("sub.dw2.w", {sub_channels, 1, 3, 3});
    sub.dw2_b = st.take_f32("sub.dw2.b", {sub_channels});
    sub.pw2_w = st.take_f32("sub.pw2.w", {sub_channels, sub_channels});
    sub.pw2_b = st.take_f32("sub.pw2.b", {sub_channels});
    sub.out_w = st.take_f32("sub.out.w", {vocab.enc_hidden, feat_dim});
    sub.out_b = st.take_f32("sub.out.b", {vocab.enc_hidden});

    CohereDecoder dec{};

    // Supports both v2 pre-quantized Matrix8 (I8 + F32 scales + FP32 special override table, zero load-time widening)
    // and legacy v1 F16 bundles; both schemas enforce strict st.check_consumed().
    const bool is_v2 = st.contains("dec.lm_head.q");
    const auto take_matrix8 = [&](const std::string &base, int rows, int cols) -> simd::Matrix8 {
        if (rows <= 0 || cols <= 0 || cols % 16 != 0)
            throw std::runtime_error("cohere: invalid Matrix8 shape for " + base);
        if (is_v2) {
            simd::Matrix8 m{};
            m.rows = size_t(rows);
            m.cols = size_t(cols);
            m.w = st.take_i8(base + ".q", {rows, cols});
            m.scale = st.take_f32(base + ".scale", {rows});
            for (float s : m.scale) {
                if (!std::isfinite(s) || s < 0.f)
                    throw std::runtime_error("cohere: invalid Matrix8 scale in " + base);
            }
            return m;
        }
        const auto w = st.take_f32(base + ".w", {rows, cols});
        return simd::quantize_matrix(w.data(), nullptr, size_t(rows), size_t(cols));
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
        dec.lm_head = simd::quantize_matrix(emb_f32.data(), nullptr, size_t(n_voc), size_t(d_dec));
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
    for (int j = 0; j < half_hd; ++j) {
        dec.rope_inv_freq[size_t(j)] = float(1.0 / std::pow(double(vocab.rope_theta), double(2 * j) / double(hd)));
    }
    const int max_len = std::max(1, vocab.max_length);
    dec.rope_cos.resize(size_t(max_len) * size_t(half_hd));
    dec.rope_sin.resize(size_t(max_len) * size_t(half_hd));
    for (int p = 0; p < max_len; ++p) {
        float *c_row = dec.rope_cos.data() + size_t(p) * size_t(half_hd);
        float *s_row = dec.rope_sin.data() + size_t(p) * size_t(half_hd);
        for (int j = 0; j < half_hd; ++j) {
            const float angle = float(p) * dec.rope_inv_freq[size_t(j)];
            c_row[j] = std::cos(angle);
            s_row[j] = std::sin(angle);
        }
    }
    dec.vocab = std::move(vocab);
    return CohereCpuHead{std::move(mel), std::move(sub), std::move(dec)};
}

CohereBackend::CohereBackend(CohereCpuHead &&head)
    : mel_(std::move(head.mel)), sub_(std::move(head.sub)), decoder_(std::move(head.decoder)),
      lanes_(simd::perf_lanes()) {}

void CohereBackend::set_active_languages(LanguageMask mask) {
    active_languages_ = mask.empty() ? LanguageMask::all_supported() : mask;
}

PieceWords CohereBackend::transcribe_words(const float *samples, size_t n, Language language,
                                           std::optional<size_t> /*resume_at*/) {
    PieceWords out;
    if (!samples || n < size_t(2 * hop))
        return out;
    const float *enc_out = nullptr;
    const int valid_t = encode_piece(samples, n, enc_out);
    if (valid_t <= 0 || !enc_out)
        return out;

    Language eff_lang = language;
    if (eff_lang == Language::detect) {
        if (const auto single = active_languages_.single_language())
            eff_lang = *single;
    }

    const auto t_dec0 = Clock::now();
    out.words = decoder_.decode(enc_out, valid_t, n, eff_lang, clean_mode_, lanes_, dec_scratch_);
    timing_.decoder_ms += ms_since(t_dec0);
    return out;
}

std::string CohereBackend::transcribe(const float *samples, size_t n, Language language) {
    const auto pw = transcribe_words(samples, n, language, std::nullopt);
    std::string text;
    for (const auto &w : pw.words) {
        if (!text.empty())
            text += ' ';
        text += w.text;
    }
    return text;
}

} // namespace dictate::cohere
