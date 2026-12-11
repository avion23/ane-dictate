#include "asr/cohere/cohere_cpu.hpp"

#include "core/stream.hpp"

#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <arm_neon.h>
#include <array>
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

float *reserve_buf(std::vector<float> &v, size_t count) {
    if (v.size() < count)
        v.resize(count);
    return v.data();
}

void silu_inplace(float *buf, size_t len) {
    constexpr size_t chunk_cap = 4096;
    std::array<float, chunk_cap> neg{};
    for (size_t off = 0; off < len; off += chunk_cap) {
        const size_t cur = std::min(chunk_cap, len - off);
        float *p = buf + off;
        for (size_t k = 0; k < cur; ++k) {
            const float x = p[k];
            neg[k] = x < -40.f ? 40.f : (x > 40.f ? -40.f : -x);
        }
        const int cur_i = int(cur);
        vvexpf(neg.data(), neg.data(), &cur_i);
        for (size_t k = 0; k < cur; ++k) {
            p[k] = p[k] / (1.f + neg[k]);
        }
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

void rmsnorm_vec(const float *x, const float *w, size_t dim, float eps, float *out) {
    double sum_sq = 0.0;
    for (size_t i = 0; i < dim; ++i) {
        const double v = double(x[i]);
        sum_sq += v * v;
    }
    const float inv_rms = float(1.0 / std::sqrt(sum_sq / double(dim) + double(eps)));
    for (size_t i = 0; i < dim; ++i)
        out[i] = x[i] * inv_rms * w[i];
}

void rmsnorm_inplace(float *x, const float *w, size_t dim, float eps) {
    rmsnorm_vec(x, w, dim, eps, x);
}

void apply_rope_1d_vec(float *vec, const float *cos_tab, const float *sin_tab, int head_dim) {
    const int half = head_dim / 2;
    for (int j = 0; j < half; ++j) {
        const float x1 = vec[j];
        const float x2 = vec[half + j];
        const float c = cos_tab[j];
        const float s = sin_tab[j];
        vec[j] = x1 * c - x2 * s;
        vec[half + j] = x2 * c + x1 * s;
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

void softmax_inplace(float *scores, int len) {
    float max_v = scores[0];
    for (int i = 1; i < len; ++i)
        max_v = std::max(max_v, scores[i]);
    double sum = 0.0;
    for (int i = 0; i < len; ++i) {
        const float e = std::exp(scores[i] - max_v);
        scores[i] = e;
        sum += double(e);
    }
    const float inv = sum > 0.0 ? float(1.0 / sum) : (1.f / float(len));
    for (int i = 0; i < len; ++i)
        scores[i] *= inv;
}

void weighted_sum_rows(const float *probs, const float *rows, int n_rows, int head_dim, float *out) {
    std::fill_n(out, head_dim, 0.f);
    for (int t = 0; t < n_rows; ++t) {
        const float p = probs[t];
        if (p == 0.f)
            continue;
        const float *v_row = rows + size_t(t) * size_t(head_dim);
        const float32x4_t vp = vdupq_n_f32(p);
        int j = 0;
        for (; j + 4 <= head_dim; j += 4) {
            vst1q_f32(out + j, vfmaq_f32(vld1q_f32(out + j), vld1q_f32(v_row + j), vp));
        }
        for (; j < head_dim; ++j)
            out[j] += p * v_row[j];
    }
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
    const int max_gen = std::min(vocab.max_length - int(prompt.size()), std::max(32, valid_t * 4));
    const int max_pos = int(prompt.size()) + max_gen;
    const int half_hd = hd / 2;

    sc.cross_k.resize(size_t(n_layers) * size_t(q_heads) * size_t(valid_t) * size_t(hd));
    sc.cross_v.resize(size_t(n_layers) * size_t(q_heads) * size_t(valid_t) * size_t(hd));
    sc.self_k.resize(size_t(n_layers) * size_t(kv_heads) * size_t(max_pos) * size_t(hd));
    sc.self_v.resize(size_t(n_layers) * size_t(kv_heads) * size_t(max_pos) * size_t(hd));
    sc.logits.resize(size_t(n_vocab));
    sc.scores.resize(size_t(std::max(max_pos, valid_t)));
    sc.gu_buf.resize(size_t(2 * d_ffn));
    sc.ffn_mid.resize(size_t(d_ffn));
    sc.q_buf.resize(size_t(std::max({d_dec, d_enc, d_ffn})));
    sc.enc_q.resize(size_t(valid_t) * size_t(d_enc));
    sc.enc_s.resize(size_t(valid_t));
    sc.kv_tmp.resize(size_t(valid_t) * size_t(2 * q_heads * hd));
    sc.cos_tab.resize(size_t(half_hd));
    sc.sin_tab.resize(size_t(half_hd));
    sc.cur_x.resize(size_t(d_dec));
    sc.norm_x.resize(size_t(d_dec));
    sc.proj_out.resize(size_t(d_dec));
    sc.attn_cat.resize(size_t(d_dec));
    sc.qkv_buf.resize(size_t((q_heads + 2 * kv_heads) * hd));
    sc.cq_buf.resize(size_t(q_heads * hd));
    sc.align_attn.resize(size_t(valid_t));
    sc.token_attn.resize(size_t(max_gen) * size_t(valid_t));
    sc.history.clear();
    sc.history.reserve(size_t(max_pos));
    sc.gen_ids.clear();
    sc.gen_ids.reserve(size_t(max_gen));
    sc.gen_probs.clear();
    sc.gen_probs.reserve(size_t(max_gen));
    sc.gen_margins.clear();
    sc.gen_margins.reserve(size_t(max_gen));

    // 1. Precompute fused cross-attention K (with cross.kn RMSNorm) & V across [0..<valid_t].
    // Layer-outer + parallel frame-inner keeps each 2.62 MB cross_kv matrix hot in L2 cache instead of
    // re-streaming 8 x 2.62 MB = 21 MB across all 112 frames single-threaded.
    for (int t = 0; t < valid_t; ++t) {
        sc.enc_s[size_t(t)] = simd::quantize_vec(enc_row + size_t(t) * size_t(d_enc),
                                                 sc.enc_q.data() + size_t(t) * size_t(d_enc), size_t(d_enc));
    }
    struct CrossKvJob {
        const simd::Matrix8 *cross_kv;
        const float *cross_kn;
        const int8_t *enc_q;
        const float *enc_s;
        float *kv_all;
        float *cross_k;
        float *cross_v;
        int l, valid_t, d_enc, q_heads, hd;
        float eps;
    };
    const auto cross_kv_frame = [](void *ctx, size_t ti) {
        const auto &j = *static_cast<const CrossKvJob *>(ctx);
        const int t = int(ti);
        const size_t kv_stride = size_t(2 * j.q_heads * j.hd);
        float *kv_out = j.kv_all + size_t(t) * kv_stride;
        simd::gemv8(*j.cross_kv, j.enc_q + size_t(t) * size_t(j.d_enc), j.enc_s[size_t(t)], kv_out, 1);
        const float *k_src = kv_out;
        const float *v_src = kv_out + size_t(j.q_heads * j.hd);
        for (int qh = 0; qh < j.q_heads; ++qh) {
            const size_t dst_off =
                ((size_t(j.l) * size_t(j.q_heads) + size_t(qh)) * size_t(j.valid_t) + size_t(t)) * size_t(j.hd);
            rmsnorm_vec(k_src + size_t(qh * j.hd), j.cross_kn, size_t(j.hd), j.eps, j.cross_k + dst_off);
            std::copy_n(v_src + size_t(qh * j.hd), j.hd, j.cross_v + dst_off);
        }
    };
    for (int l = 0; l < n_layers; ++l) {
        const auto &ly = layers[size_t(l)];
        CrossKvJob job{&ly.cross_kv, ly.cross_kn.data(), sc.enc_q.data(), sc.enc_s.data(), sc.kv_tmp.data(),
                       sc.cross_k.data(), sc.cross_v.data(), l, valid_t, d_enc, q_heads, hd, eps};
        if (lanes > 1 && valid_t >= 4) {
            dispatch_apply_f(size_t(valid_t), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &job,
                             cross_kv_frame);
        } else {
            for (int t = 0; t < valid_t; ++t)
                cross_kv_frame(&job, size_t(t));
        }
    }

    // 2. Autoregressive forward pass (6-token prompt + greedy decode).
    const int align_layer = n_layers >= 2 ? (n_layers / 2) : 0;
    for (int p_id : prompt)
        sc.history.push_back(p_id);

    for (int pos = 0; pos < max_pos; ++pos) {
        const int tok_id = sc.history[size_t(pos)];
        lookup_embedding(tok_id, sc.cur_x.data());

        for (int j = 0; j < half_hd; ++j) {
            const float angle = float(pos) * rope_inv_freq[size_t(j)];
            sc.cos_tab[size_t(j)] = std::cos(angle);
            sc.sin_tab[size_t(j)] = std::sin(angle);
        }

        const bool want_output = (pos + 1 >= int(prompt.size()));
        if (want_output)
            std::fill_n(sc.align_attn.data(), size_t(valid_t), 0.f);

        for (int l = 0; l < n_layers; ++l) {
            const auto &ly = layers[size_t(l)];

            // a) Self-attention (GQA 8Q / 4KV + QK RMSNorm + 1D RoPE)
            rmsnorm_vec(sc.cur_x.data(), ly.self_norm.data(), size_t(d_dec), eps, sc.norm_x.data());
            const float s_self = simd::quantize_vec(sc.norm_x.data(), sc.q_buf.data(), size_t(d_dec));
            simd::gemv8(ly.self_qkv, sc.q_buf.data(), s_self, sc.qkv_buf.data(), 1);

            float *q_ptr = sc.qkv_buf.data();
            float *k_ptr = sc.qkv_buf.data() + size_t(q_heads * hd);
            const float *v_ptr = k_ptr + size_t(kv_heads * hd);

            for (int qh = 0; qh < q_heads; ++qh) {
                float *qh_vec = q_ptr + size_t(qh * hd);
                rmsnorm_inplace(qh_vec, ly.self_qn.data(), size_t(hd), eps);
                apply_rope_1d_vec(qh_vec, sc.cos_tab.data(), sc.sin_tab.data(), hd);
            }
            for (int kh = 0; kh < kv_heads; ++kh) {
                float *kh_vec = k_ptr + size_t(kh * hd);
                rmsnorm_inplace(kh_vec, ly.self_kn.data(), size_t(hd), eps);
                apply_rope_1d_vec(kh_vec, sc.cos_tab.data(), sc.sin_tab.data(), hd);
                const size_t cache_off =
                    ((size_t(l) * size_t(kv_heads) + size_t(kh)) * size_t(max_pos) + size_t(pos)) * size_t(hd);
                std::copy_n(kh_vec, hd, sc.self_k.data() + cache_off);
                std::copy_n(v_ptr + size_t(kh * hd), hd, sc.self_v.data() + cache_off);
            }

            const int seq_len = pos + 1;
            for (int qh = 0; qh < q_heads; ++qh) {
                const int kh = qh / gqa_group;
                const float *qh_vec = q_ptr + size_t(qh * hd);
                const float *k_base =
                    sc.self_k.data() + (size_t(l) * size_t(kv_heads) + size_t(kh)) * size_t(max_pos) * size_t(hd);
                const float *v_base =
                    sc.self_v.data() + (size_t(l) * size_t(kv_heads) + size_t(kh)) * size_t(max_pos) * size_t(hd);
                for (int t = 0; t < seq_len; ++t)
                    sc.scores[size_t(t)] = dot_f32_neon(qh_vec, k_base + size_t(t) * size_t(hd), hd) * inv_sqrt_hd;
                softmax_inplace(sc.scores.data(), seq_len);
                weighted_sum_rows(sc.scores.data(), v_base, seq_len, hd, sc.attn_cat.data() + size_t(qh * hd));
            }

            const float s_ao = simd::quantize_vec(sc.attn_cat.data(), sc.q_buf.data(), size_t(d_dec));
            simd::gemv8(ly.self_o, sc.q_buf.data(), s_ao, sc.proj_out.data(), 1);
            vDSP_vadd(sc.cur_x.data(), 1, sc.proj_out.data(), 1, sc.cur_x.data(), 1, size_t(d_dec));

            // b) Cross-attention (8Q / 8KV + QK RMSNorm, no RoPE)
            rmsnorm_vec(sc.cur_x.data(), ly.cross_norm.data(), size_t(d_dec), eps, sc.norm_x.data());
            const float s_cq = simd::quantize_vec(sc.norm_x.data(), sc.q_buf.data(), size_t(d_dec));
            simd::gemv8(ly.cross_q, sc.q_buf.data(), s_cq, sc.cq_buf.data(), 1);

            for (int qh = 0; qh < q_heads; ++qh) {
                float *cq_vec = sc.cq_buf.data() + size_t(qh * hd);
                rmsnorm_inplace(cq_vec, ly.cross_qn.data(), size_t(hd), eps);
                const float *ck_base =
                    sc.cross_k.data() + (size_t(l) * size_t(q_heads) + size_t(qh)) * size_t(valid_t) * size_t(hd);
                const float *cv_base =
                    sc.cross_v.data() + (size_t(l) * size_t(q_heads) + size_t(qh)) * size_t(valid_t) * size_t(hd);
                for (int t = 0; t < valid_t; ++t)
                    sc.scores[size_t(t)] = dot_f32_neon(cq_vec, ck_base + size_t(t) * size_t(hd), hd) * inv_sqrt_hd;
                softmax_inplace(sc.scores.data(), valid_t);
                if (want_output && l == align_layer) {
                    const float inv_qh = 1.f / float(q_heads);
                    for (int t = 0; t < valid_t; ++t)
                        sc.align_attn[size_t(t)] += sc.scores[size_t(t)] * inv_qh;
                }
                weighted_sum_rows(sc.scores.data(), cv_base, valid_t, hd, sc.attn_cat.data() + size_t(qh * hd));
            }

            const float s_co = simd::quantize_vec(sc.attn_cat.data(), sc.q_buf.data(), size_t(d_dec));
            simd::gemv8(ly.cross_o, sc.q_buf.data(), s_co, sc.proj_out.data(), 1);
            vDSP_vadd(sc.cur_x.data(), 1, sc.proj_out.data(), 1, sc.cur_x.data(), 1, size_t(d_dec));

            // c) SwiGLU FFN
            rmsnorm_vec(sc.cur_x.data(), ly.ffn_norm.data(), size_t(d_dec), eps, sc.norm_x.data());
            const float s_ffn = simd::quantize_vec(sc.norm_x.data(), sc.q_buf.data(), size_t(d_dec));
            simd::gemv8(ly.ffn_gu, sc.q_buf.data(), s_ffn, sc.gu_buf.data(), lanes);
            std::copy_n(sc.gu_buf.data(), d_ffn, sc.ffn_mid.data());
            silu_inplace(sc.ffn_mid.data(), size_t(d_ffn));
            vDSP_vmul(sc.ffn_mid.data(), 1, sc.gu_buf.data() + d_ffn, 1, sc.ffn_mid.data(), 1, size_t(d_ffn));
            const float s_mid = simd::quantize_vec(sc.ffn_mid.data(), sc.q_buf.data(), size_t(d_ffn));
            simd::gemv8(ly.ffn_down, sc.q_buf.data(), s_mid, sc.proj_out.data(), lanes);
            vDSP_vadd(sc.cur_x.data(), 1, sc.proj_out.data(), 1, sc.cur_x.data(), 1, size_t(d_dec));
        }

        if (!want_output)
            continue;

        rmsnorm_vec(sc.cur_x.data(), final_norm.data(), size_t(d_dec), eps, sc.norm_x.data());
        const float s_out = simd::quantize_vec(sc.norm_x.data(), sc.q_buf.data(), size_t(d_dec));
        simd::gemv8(lm_head, sc.q_buf.data(), s_out, sc.logits.data(), lanes);

        int best_id = 0;
        float best_logit = sc.logits[0];
        float second_logit = -std::numeric_limits<float>::infinity();
        for (int v = 1; v < n_vocab; ++v) {
            const float lg = sc.logits[size_t(v)];
            if (lg > best_logit) {
                second_logit = best_logit;
                best_logit = lg;
                best_id = v;
            } else if (lg > second_logit) {
                second_logit = lg;
            }
        }

        if (best_id == vocab.eos_id || best_id == vocab.nospeech_id)
            break;

        // Exact tail-pruned partition sum: sum_{v: diff <= -22} exp(diff) < 16384 * exp(-22) = 4.57e-6,
        // skipping >99.5% of scalar exp() calls with zero ECE/AURC distortion.
        double z_sum = 0.0;
        for (int v = 0; v < n_vocab; ++v) {
            const float diff = sc.logits[size_t(v)] - best_logit;
            if (diff > -22.f)
                z_sum += double(std::exp(diff));
        }
        const float p1 = z_sum > 0.0 ? float(1.0 / z_sum) : 1.f;
        const float p2 = z_sum > 0.0 ? float(double(std::exp(second_logit - best_logit)) / z_sum) : 0.f;

        const size_t step = sc.gen_ids.size();
        std::copy_n(sc.align_attn.data(), size_t(valid_t), sc.token_attn.data() + step * size_t(valid_t));
        sc.gen_ids.push_back(best_id);
        sc.gen_probs.push_back(std::clamp(p1, 0.f, 1.f));
        sc.gen_margins.push_back(std::clamp(p1 - p2, 0.f, 1.f));
        sc.history.push_back(best_id);

        // Guard against degenerate 4-gram repetition loops on unvoiced noise.
        const size_t h_sz = sc.history.size();
        if (h_sz >= size_t(prompt.size()) + 16) {
            bool loop4 = true;
            for (size_t off = 0; off < 12; ++off) {
                if (sc.history[h_sz - 1 - off] != sc.history[h_sz - 5 - off]) {
                    loop4 = false;
                    break;
                }
            }
            if (loop4) {
                const size_t trimmed = sc.gen_ids.size() >= 12 ? sc.gen_ids.size() - 12 : 0;
                sc.gen_ids.resize(trimmed);
                sc.gen_probs.resize(trimmed);
                sc.gen_margins.resize(trimmed);
                break;
            }
        }
    }

    // 3. Group decoded bytes into whitespace-delimited words, referencing onset cross-attention by step index.
    struct RawWord {
        std::string text;
        double log_prob_sum = 0.0;
        size_t n_toks = 0;
        float min_margin = 1.f;
        int onset_step = -1;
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
        if (st_idx < 0 || f < 0 || f >= valid_t)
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
            const size_t span_frames = std::max<size_t>(2, std::min<size_t>(6, rw.n_toks + 1));
            end_s = std::min(n_samples, start_s + span_frames * frame_samples);
            end_s = std::max(end_s, std::min(n_samples, start_s + frame_samples / 2));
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
    for (const auto &ly : layers) {
        total += (ly.self_norm.size() + ly.self_qn.size() + ly.self_kn.size() + ly.cross_norm.size() +
                  ly.cross_qn.size() + ly.cross_kn.size() + ly.ffn_norm.size()) *
                 sizeof(float);
    }
    return total;
}

CohereCpuHead load_cohere_cpu_head(const std::string &safetensors_path, CohereVocab vocab) {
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
    const int d_dec = vocab.dec_hidden;
    const int d_enc = vocab.enc_hidden;
    const int qh = vocab.dec_q_heads;
    const int kvh = vocab.dec_kv_heads;
    const int hd = vocab.dec_head_dim;
    const int ffn = vocab.dec_ffn;
    const int n_voc = vocab.dec_vocab;

    // Supports both v2 pre-quantized Matrix8 (I8 + F32 scales + FP32 special override table, zero load-time widening)
    // and legacy v1 F16 bundles; both schemas enforce strict st.check_consumed().
    const bool is_v2 = st.contains("dec.lm_head.q");
    const auto take_matrix8 = [&](const std::string &base, int rows, int cols) -> simd::Matrix8 {
        if (is_v2) {
            simd::Matrix8 m{};
            m.rows = size_t(rows);
            m.cols = size_t(cols);
            m.w = st.take_i8(base + ".q", {rows, cols});
            m.scale = st.take_f32(base + ".scale", {rows});
            for (float s : m.scale) {
                if (s < 0.f)
                    throw std::runtime_error("cohere: negative Matrix8 scale in " + base);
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

    dec.rope_inv_freq.resize(size_t(hd / 2));
    for (int j = 0; j < hd / 2; ++j) {
        dec.rope_inv_freq[size_t(j)] = float(1.0 / std::pow(double(vocab.rope_theta), double(2 * j) / double(hd)));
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
