#include "asr/parakeet/common.hpp"

#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>

namespace dictate::parakeet {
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

    void expect_char(char c) { expect(c); }

    std::string read_string() {
        expect('"');
        std::string out;
        while (pos_ < s_.size()) {
            const char c = s_[pos_++];
            if (c == '"')
                return out;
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
                    if (cp < 0x80) {
                        out += char(cp);
                    } else if (cp < 0x800) {
                        out += char(0xC0 | (cp >> 6));
                        out += char(0x80 | (cp & 0x3F));
                    } else {
                        out += char(0xE0 | (cp >> 12));
                        out += char(0x80 | ((cp >> 6) & 0x3F));
                        out += char(0x80 | (cp & 0x3F));
                    }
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
            if (c == '-')
                ++pos_;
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

struct FftSetup {
    FFTSetup setup = nullptr;
    FftSetup() : setup(vDSP_create_fftsetup(9, kFFTRadix2)) {
        if (!setup)
            throw std::runtime_error("vDSP_create_fftsetup failed");
    }
    ~FftSetup() {
        if (setup)
            vDSP_destroy_fftsetup(setup);
    }
    FftSetup(const FftSetup &) = delete;
    FftSetup &operator=(const FftSetup &) = delete;
};

FFTSetup fft512_setup() {
    static const FftSetup instance;
    return instance.setup;
}

// Feeds one token embedding through the 2-layer prediction LSTM and joint.pred; h and c are [layer][pred_dim].
// sigmoid(x) = (1 + tanh(x / 2)) / 2, so one vectorized tanh covers all four gates.
void predict_step(const TdtDecoder &d, const float *input, float *h, float *c, float *pred, size_t lanes) {
    constexpr float half = 0.5f;
    constexpr int n = pred_dim;
    std::array<float, 2 * n> xh;
    std::array<int8_t, 2 * n> qxh;
    std::array<float, 4 * n> gates;
    std::array<float, n> squashed;
    for (size_t layer = 0; layer < d.lstm.size(); ++layer, h += n, c += n) {
        std::memcpy(xh.data(), input, sizeof(float) * n);
        std::memcpy(xh.data() + n, h, sizeof(float) * n);
        const float xs = simd::quantize_vec(xh.data(), qxh.data(), 2 * n);
        simd::gemv8(d.lstm[layer], qxh.data(), xs, gates.data(), lanes);
        vDSP_vsmul(gates.data(), 1, &half, gates.data(), 1, 2 * n);
        vDSP_vsmul(gates.data() + 3 * n, 1, &half, gates.data() + 3 * n, 1, n);
        const int count = 4 * n;
        vvtanhf(gates.data(), gates.data(), &count);
        for (int j = 0; j < n; ++j) {
            const float in = half * gates[size_t(j)] + half, forget = half * gates[size_t(n + j)] + half;
            c[j] = forget * c[j] + in * gates[size_t(2 * n + j)];
        }
        vvtanhf(squashed.data(), c, &n);
        for (int j = 0; j < n; ++j)
            h[j] = (half * gates[size_t(3 * n + j)] + half) * squashed[size_t(j)];
        input = h;
    }
    const float xs = simd::quantize_vec(input, qxh.data(), n);
    simd::gemv8(d.pred, qxh.data(), xs, pred, 1);
}

} // namespace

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

SafetensorsFile::SafetensorsFile(const std::string &path) {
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
    : fd_(std::exchange(o.fd_, -1)), file_size_(std::exchange(o.file_size_, 0)),
      data_offset_(std::exchange(o.data_offset_, 0)), entries_(std::move(o.entries_)) {}

SafetensorsFile &SafetensorsFile::operator=(SafetensorsFile &&o) noexcept {
    if (this != &o) {
        if (fd_ >= 0)
            ::close(fd_);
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

std::vector<float> SafetensorsFile::take_f32(const std::string &name, const std::vector<int64_t> &shape) {
    const auto it = entries_.find(name);
    if (it == entries_.end())
        throw std::runtime_error("model.safetensors: missing " + name);
    const Entry e = std::move(it->second);
    entries_.erase(it);
    if (e.dtype != "F32" || e.shape != shape)
        throw std::runtime_error("model.safetensors: " + name + " is not float32 of the expected shape");
    size_t elems = 1;
    for (const int64_t d : shape) {
        if (d < 0 || (d > 0 && elems > std::numeric_limits<size_t>::max() / size_t(d)))
            throw std::runtime_error("model.safetensors: invalid shape for " + name);
        elems *= size_t(d);
    }
    if (elems > std::numeric_limits<size_t>::max() / sizeof(float) || (e.end - e.begin) != elems * sizeof(float))
        throw std::runtime_error("model.safetensors: byte size mismatch for " + name);
    std::vector<float> out(elems);
    if (elems)
        pread_exact(fd_, out.data(), elems * sizeof(float), data_offset_ + e.begin, name.c_str());
    return out;
}

void SafetensorsFile::check_consumed() const {
    if (!entries_.empty())
        throw std::runtime_error("model.safetensors: unexpected tensor " + entries_.begin()->first);
}

std::vector<float> slaney_filterbank() {
    constexpr double sp = 200.0 / 3, min_log_hz = 1000, min_log_mel = min_log_hz / sp;
    const double log_step = std::log(6.4) / 27;
    const auto to_mel = [&](double hz) {
        return hz >= min_log_hz ? min_log_mel + std::log(hz / min_log_hz) / log_step : hz / sp;
    };
    const auto to_hz = [&](double m) {
        return m >= min_log_mel ? min_log_hz * std::exp(log_step * (m - min_log_mel)) : sp * m;
    };
    std::array<double, mels + 2> edges{};
    const double top = to_mel(8000), step = top / double(mels + 1);
    for (int i = 0; i < mels + 2; ++i)
        edges[size_t(i)] = to_hz(i == mels + 1 ? top : double(i) * step);
    std::vector<float> bank(size_t(mels) * bins);
    for (int m = 0; m < mels; ++m) {
        const double lo = edges[size_t(m)], mid = edges[size_t(m) + 1], hi = edges[size_t(m) + 2];
        for (int k = 0; k < bins; ++k) {
            const double f = double(k) * 16000.0 / n_fft;
            const double rising = (f - lo) / (mid - lo), falling = (hi - f) / (hi - mid);
            const float w = float(std::max(0.0, std::min(rising, falling)));
            bank[size_t(m) * bins + size_t(k)] = float(double(w) * (2.0 / (hi - lo)));
        }
    }
    return bank;
}

std::vector<float> hann_window() {
    std::vector<float> w(n_fft, 0.f);
    for (int i = 0; i < window; ++i)
        w[size_t(i)] = float(0.5 - 0.5 * std::cos(2 * M_PI * i / window));
    return w;
}

std::vector<float> padded_signal(const float *samples, int n, int &frames) {
    constexpr int pad = n_fft / 2;
    if (n <= pad)
        throw std::invalid_argument("parakeet: clip too short for reflect padding");
    frames = (n + 2 * pad - window + hop) / hop;
    const size_t total = std::max(size_t(n + 2 * pad), size_t((frames - 1) * hop + n_fft));
    std::vector<float> padded(total, 0.f);
    float *x = padded.data() + pad;
    x[0] = samples[0];
    for (int i = 1; i < n; ++i)
        x[i] = samples[i] - preemphasis * samples[i - 1];
    for (int i = 1; i <= pad; ++i) {
        x[-i] = x[i];
        x[n - 1 + i] = x[n - 1 - i];
    }
    return padded;
}

std::vector<float> compute_mel(const float *samples, int n, const std::vector<float> &filterbank,
                               const std::vector<float> &hann, int &out_frames) {
    int frames = 0;
    const auto padded = padded_signal(samples, n, frames);
    out_frames = frames;

    // FFT per frame via Accelerate vDSP_fft_zrip -> mag_t [bins][frames].
    // Matches parakeet_mlx.audio.get_logmel: mag = (|re| + |im|)^2.
    std::vector<float> mag_t(size_t(bins) * size_t(frames));
    std::array<float, n_fft> frame_buf{};
    std::array<float, n_fft / 2> real_buf{}, imag_buf{};
    DSPSplitComplex split{real_buf.data(), imag_buf.data()};
    const FFTSetup setup = fft512_setup();
    for (int f = 0; f < frames; ++f) {
        vDSP_vmul(padded.data() + size_t(f) * hop, 1, hann.data(), 1, frame_buf.data(), 1, n_fft);
        vDSP_ctoz(reinterpret_cast<const DSPComplex *>(frame_buf.data()), 2, &split, 1, n_fft / 2);
        vDSP_fft_zrip(setup, &split, 1, 9, kFFTDirection_Forward);
        // vDSP_fft_zrip scales by 2.0, so (0.5 * (|re| + |im|))^2 = 0.25 * (|re| + |im|)^2.
        const float dc = 0.5f * real_buf[0];
        const float nyq = 0.5f * imag_buf[0];
        mag_t[size_t(f)] = dc * dc;
        mag_t[size_t(bins - 1) * size_t(frames) + size_t(f)] = nyq * nyq;
        for (int k = 1; k < n_fft / 2; ++k) {
            const float v = 0.5f * (std::fabs(real_buf[size_t(k)]) + std::fabs(imag_buf[size_t(k)]));
            mag_t[size_t(k) * size_t(frames) + size_t(f)] = v * v;
        }
    }

    // mel_raw [mels][frames] = filterbank [mels][bins] * mag_t [bins][frames]
    std::vector<float> mel_mf(size_t(mels) * size_t(frames));
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, mels, frames, bins, 1.f, filterbank.data(), bins,
                mag_t.data(), frames, 0.f, mel_mf.data(), frames);

    const float guard = log_guard;
    vDSP_vsadd(mel_mf.data(), 1, &guard, mel_mf.data(), 1, mel_mf.size());
    const int total_mel = int(mel_mf.size());
    vvlogf(mel_mf.data(), mel_mf.data(), &total_mel);

    // Per-mel-bin population mean/std normalization, transposed into [frames][mels].
    std::vector<float> out(size_t(frames) * size_t(mels));
    for (int m = 0; m < mels; ++m) {
        const float *row = mel_mf.data() + size_t(m) * size_t(frames);
        float mean = 0.f;
        vDSP_meanv(row, 1, &mean, size_t(frames));
        double var = 0.0;
        for (int f = 0; f < frames; ++f) {
            const double d = double(row[f]) - double(mean);
            var += d * d;
        }
        const float inv_std = 1.f / (std::sqrt(float(var / double(frames))) + norm_eps);
        for (int f = 0; f < frames; ++f)
            out[size_t(f) * size_t(mels) + size_t(m)] = (row[f] - mean) * inv_std;
    }
    return out;
}

std::vector<float> relative_positions(int t) {
    const int len = 2 * t - 1;
    const float inv_sqrt_d = 1.f / std::sqrt(float(head_dim));
    std::array<float, d_model / 2> inv_freq{};
    const double step = -std::log(10000.0) / double(d_model);
    for (int i = 0; i < d_model / 2; ++i)
        inv_freq[size_t(i)] = float(std::exp(double(2 * i) * step));
    std::vector<float> out(size_t(len) * size_t(d_model));
    for (int p = 0; p < len; ++p) {
        const float pos = float(t - 1 - p);
        float *row = out.data() + size_t(p) * size_t(d_model);
        for (int i = 0; i < d_model / 2; ++i) {
            const float angle = pos * inv_freq[size_t(i)];
            row[2 * i] = std::sin(angle) * inv_sqrt_d;
            row[2 * i + 1] = std::cos(angle) * inv_sqrt_d;
        }
    }
    return out;
}

simd::Matrix8 quantize_matrix8(const float *w, const float *bias, size_t rows, size_t cols) {
    simd::Matrix8 m{};
    m.rows = rows;
    m.cols = cols;
    m.w.resize(rows * cols);
    m.scale.resize(rows);
    m.bias.assign(bias, bias + rows);
    for (size_t r = 0; r < rows; ++r) {
        const float *src = w + r * cols;
        int8_t *dst = m.w.data() + r * cols;
        float peak = 0.f;
        vDSP_maxmgv(src, 1, &peak, cols);
        const float scale = peak / 127.f;
        m.scale[r] = scale;
        if (peak == 0.f) {
            std::memset(dst, 0, cols);
            continue;
        }
        const float inv = 127.f / peak;
        for (size_t c = 0; c < cols; ++c)
            dst[c] = int8_t(std::clamp(std::nearbyint(src[c] * inv), -127.f, 127.f));
    }
    return m;
}

std::vector<float16_t> to_f16(const float *src, size_t n) {
    std::vector<float16_t> out(n);
    size_t i = 0;
    for (; i + 4 <= n; i += 4)
        vst1_f16(out.data() + i, vcvt_f16_f32(vld1q_f32(src + i)));
    for (; i < n; ++i)
        out[i] = float16_t(src[i]);
    return out;
}

TdtDecoder load_tdt_decoder(SafetensorsFile &st) {
    TdtDecoder d{};
    const auto embed_f32 = st.take_f32("decoder.prediction.embed.weight", {vocab + 1, pred_dim});
    d.embed = to_f16(embed_f32.data(), embed_f32.size());
    for (int i = 0; i < lstm_layers; ++i) {
        const auto p = "decoder.prediction.dec_rnn.lstm." + std::to_string(i) + ".";
        const auto wx = st.take_f32(p + "Wx", {4 * pred_dim, pred_dim});
        const auto wh = st.take_f32(p + "Wh", {4 * pred_dim, pred_dim});
        const auto bias = st.take_f32(p + "bias", {4 * pred_dim});
        std::vector<float> cat(size_t(4 * pred_dim) * size_t(2 * pred_dim));
        for (int r = 0; r < 4 * pred_dim; ++r) {
            std::memcpy(cat.data() + size_t(r) * size_t(2 * pred_dim), wx.data() + size_t(r) * pred_dim,
                        sizeof(float) * pred_dim);
            std::memcpy(cat.data() + size_t(r) * size_t(2 * pred_dim) + pred_dim, wh.data() + size_t(r) * pred_dim,
                        sizeof(float) * pred_dim);
        }
        d.lstm[size_t(i)] = quantize_matrix8(cat.data(), bias.data(), size_t(4 * pred_dim), size_t(2 * pred_dim));
    }
    const auto pred_w = st.take_f32("joint.pred.weight", {joint_dim, pred_dim});
    const auto pred_b = st.take_f32("joint.pred.bias", {joint_dim});
    d.pred = quantize_matrix8(pred_w.data(), pred_b.data(), joint_dim, pred_dim);

    const auto out_w = st.take_f32("joint.joint_net.2.weight", {outputs, joint_dim});
    const auto out_b = st.take_f32("joint.joint_net.2.bias", {outputs});
    d.out = quantize_matrix8(out_w.data(), out_b.data(), outputs, joint_dim);
    return d;
}

std::vector<Token> decode_greedy(const TdtDecoder &d, const float *enc, int t, size_t lanes) {
    std::array<float, lstm_layers * pred_dim> h{}, c{};
    std::array<float, pred_dim> embed_row{}; // the start symbol embeds to zeros
    std::array<float, joint_dim> pred, hidden;
    std::array<int8_t, joint_dim> qhidden;
    std::array<float, outputs> logits;
    bool stale = true; // pred is behind the last emitted token
    std::vector<Token> tokens;
    for (int step = 0, symbols = 0; step < t;) {
        if (stale)
            predict_step(d, embed_row.data(), h.data(), c.data(), pred.data(), lanes);
        stale = false;
        constexpr float zero = 0;
        vDSP_vadd(enc + size_t(step) * joint_dim, 1, pred.data(), 1, hidden.data(), 1, joint_dim);
        vDSP_vthres(hidden.data(), 1, &zero, hidden.data(), 1, joint_dim);
        const float hs = simd::quantize_vec(hidden.data(), qhidden.data(), joint_dim);
        simd::gemv8(d.out, qhidden.data(), hs, logits.data(), lanes);
        float best = 0;
        vDSP_Length id_at = 0;
        vDSP_maxvi(logits.data(), 1, &best, &id_at, vocab + 1);
        const int id = int(id_at);
        const int skip = durations[size_t(std::max_element(logits.begin() + vocab + 1, logits.end()) -
                                         (logits.begin() + vocab + 1))];
        if (id != blank) {
            // Exact softmax probability of the winning token (logits > 12 below best contribute < 6e-6).
            float sum_exp = 0.f;
            const float cutoff = best - 12.f;
            for (int i = 0; i <= vocab; ++i)
                if (logits[size_t(i)] > cutoff)
                    sum_exp += std::exp(logits[size_t(i)] - best);
            tokens.push_back({id, std::min(step + std::max(skip, 1), t), 1.f / std::max(sum_exp, 1.f)});
            const float16_t *src = d.embed.data() + size_t(id) * pred_dim;
            for (size_t i = 0; i < pred_dim; i += 4)
                vst1q_f32(embed_row.data() + i, vcvt_f32_f16(vld1_f16(src + i)));
            stale = true;
        }
        // A blank with duration 0 changes no state, so re-evaluating the frame would only repeat it max_symbols
        // times; advance one frame at once (as NeMo's greedy TDT does).
        const int advance = id == blank && skip == 0 ? 1 : skip;
        step += advance;
        if (advance != 0)
            symbols = 0;
        else if (++symbols >= max_symbols) {
            ++step;
            symbols = 0;
        }
    }
    return tokens;
}

std::vector<std::string> read_pieces(const std::string &path) {
    std::ifstream file(path);
    if (!file)
        throw std::runtime_error(path + ": cannot open");
    std::vector<std::string> pieces;
    for (std::string line; std::getline(file, line);)
        pieces.push_back(line.substr(0, line.find('\t')));
    if (pieces.size() != size_t(vocab))
        throw std::runtime_error(path + ": expected " + std::to_string(vocab) + " pieces");
    return pieces;
}

std::vector<Word> detokenize_words(const std::vector<std::string> &pieces, const std::vector<Token> &tokens) {
    constexpr size_t frame_samples = size_t(hop) * 8; // 1280 samples (80 ms) per encoder frame
    const auto hex = [](char c) -> int {
        if (c >= '0' && c <= '9')
            return c - '0';
        if (c >= 'A' && c <= 'F')
            return 10 + (c - 'A');
        if (c >= 'a' && c <= 'f')
            return 10 + (c - 'a');
        return -1;
    };
    const auto is_space = [](char c) {
        return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
    };
    std::vector<Word> words;
    std::string cur;
    size_t cur_end = 0;
    double cur_logp = 0.0;
    int cur_n = 0;
    const auto flush_word = [&] {
        if (cur.empty())
            return;
        const float conf = cur_n ? float(std::exp(cur_logp / double(cur_n))) : 1.f;
        words.push_back({std::move(cur), cur_end, std::clamp(conf, 0.f, 1.f)});
        cur.clear();
        cur_end = 0;
        cur_logp = 0.0;
        cur_n = 0;
    };
    for (const auto &tok : tokens) {
        const std::string &raw = pieces[size_t(tok.id)];
        std::string cleaned;
        if (raw.size() == 6 && raw.rfind("<0x", 0) == 0 && raw[5] == '>') {
            const int hi = hex(raw[3]), lo = hex(raw[4]);
            if (hi >= 0 && lo >= 0)
                cleaned += static_cast<char>((hi << 4) | lo);
        }
        if (cleaned.empty()) {
            std::string piece;
            for (size_t at = 0; at < raw.size();) {
                if (raw.compare(at, 3, "\xE2\x96\x81") == 0) {
                    piece += ' ';
                    at += 3;
                } else {
                    piece += raw[at++];
                }
            }
            for (size_t i = 0; i < piece.size(); ++i) {
                if (is_space(piece[i]) && i + 1 < piece.size() &&
                    (piece[i + 1] == '.' || piece[i + 1] == '!' || piece[i + 1] == '?'))
                    continue;
                cleaned += piece[i];
            }
        }
        const size_t end_sample = size_t(tok.end_frame) * frame_samples;
        const double logp = std::log(double(std::max(tok.prob, 1e-6f)));
        bool counted = false;
        for (const char c : cleaned) {
            if (is_space(c)) {
                flush_word();
                counted = false;
            } else {
                cur += c;
                cur_end = end_sample;
                if (!counted) {
                    cur_logp += logp;
                    ++cur_n;
                    counted = true;
                }
            }
        }
    }
    flush_word();
    return words;
}

std::string join_words(const std::vector<Word> &words) {
    std::string text;
    for (const auto &w : words) {
        if (!text.empty())
            text += ' ';
        text += w.text;
    }
    return text;
}

} // namespace dictate::parakeet
