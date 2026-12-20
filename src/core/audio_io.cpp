#include "core/audio_io.hpp"

#include <algorithm>
#include <arm_neon.h>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace dictate {
namespace {
template <class T> T read_le(const char *p) {
    T v;
    std::memcpy(&v, p, sizeof v);
    return v;
}

double sum_f64_neon(const float *samples, size_t n) {
    float64x2_t s0 = vdupq_n_f64(0.0), s1 = vdupq_n_f64(0.0);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const float32x4_t v = vld1q_f32(samples + i);
        s0 = vaddq_f64(s0, vcvt_f64_f32(vget_low_f32(v)));
        s1 = vaddq_f64(s1, vcvt_high_f64_f32(v));
    }
    double sum = vaddvq_f64(vaddq_f64(s0, s1));
    for (; i < n; ++i)
        sum += double(samples[i]);
    return sum;
}

double centered_sq_f64_neon(const float *samples, size_t n, double mean) {
    const float64x2_t vm = vdupq_n_f64(mean);
    float64x2_t q0 = vdupq_n_f64(0.0), q1 = vdupq_n_f64(0.0);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const float32x4_t v = vld1q_f32(samples + i);
        const float64x2_t lo = vsubq_f64(vcvt_f64_f32(vget_low_f32(v)), vm);
        const float64x2_t hi = vsubq_f64(vcvt_high_f64_f32(v), vm);
        q0 = vfmaq_f64(q0, lo, lo);
        q1 = vfmaq_f64(q1, hi, hi);
    }
    double sq = vaddvq_f64(vaddq_f64(q0, q1));
    for (; i < n; ++i) {
        const double d = double(samples[i]) - mean;
        sq += d * d;
    }
    return sq;
}

bool valid_f32_samples(const float *samples, size_t n) {
    const float32x4_t vlim = vdupq_n_f32(16.f);
    uint32x4_t ok = vdupq_n_u32(0xFFFFFFFFu);
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        // vcleq_f32(|v|, 16.f) yields 0 for NaN, +-Inf, and |v| > 16.f.
        ok = vandq_u32(ok, vcleq_f32(vabsq_f32(vld1q_f32(samples + i)), vlim));
        ok = vandq_u32(ok, vcleq_f32(vabsq_f32(vld1q_f32(samples + i + 4)), vlim));
        ok = vandq_u32(ok, vcleq_f32(vabsq_f32(vld1q_f32(samples + i + 8)), vlim));
        ok = vandq_u32(ok, vcleq_f32(vabsq_f32(vld1q_f32(samples + i + 12)), vlim));
    }
    for (; i + 4 <= n; i += 4)
        ok = vandq_u32(ok, vcleq_f32(vabsq_f32(vld1q_f32(samples + i)), vlim));
    if (vminvq_u32(ok) == 0u)
        return false;
    for (; i < n; ++i) {
        if (!std::isfinite(samples[i]) || std::fabs(samples[i]) > 16.f)
            return false;
    }
    return true;
}

void pcm16_to_f32_neon(const int16_t *src, float *dst, size_t n) {
    // 1/32768 == 2^-15 is exact in IEEE binary32, so multiplying matches float(x) / 32768.f bit-for-bit.
    constexpr float scale = 1.f / 32768.f;
    const float32x4_t vscale = vdupq_n_f32(scale);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const int16x8_t s = vld1q_s16(src + i);
        const float32x4_t lo = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s))), vscale);
        const float32x4_t hi = vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(s)), vscale);
        vst1q_f32(dst + i, lo);
        vst1q_f32(dst + i + 4, hi);
    }
    for (; i < n; ++i)
        dst[i] = float(src[i]) * scale;
}
} // namespace

std::vector<float> read_wav(const std::string &path) {
    // A device or FIFO never ends or never opens; the daemon reads whatever path a client names.
    std::error_code ec;
    const auto status = std::filesystem::status(path, ec);
    if (std::filesystem::exists(status) && !std::filesystem::is_regular_file(status))
        throw std::runtime_error(path + ": not a regular file");
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file)
        throw std::runtime_error(path + ": cannot open");
    const auto end_pos = file.tellg();
    if (end_pos < 0)
        throw std::runtime_error(path + ": cannot open");
    const size_t file_size = size_t(end_pos);
    file.seekg(0, std::ios::beg);

    char riff[12];
    if (file_size < sizeof riff || !file.read(riff, sizeof riff) || std::memcmp(riff, "RIFF", 4) ||
        std::memcmp(riff + 8, "WAVE", 4))
        throw std::runtime_error(path + ": not a RIFF/WAVE file");

    uint16_t format = 0, channels = 0, bits = 0;
    uint32_t rate = 0;
    for (size_t at = 12; at + 8 <= file_size;) {
        char hdr[8];
        if (!file.read(hdr, sizeof hdr))
            throw std::runtime_error(path + ": truncated chunk");
        const auto size = read_le<uint32_t>(hdr + 4);
        const size_t body = at + 8;
        if (size > file_size - body)
            throw std::runtime_error(path + ": truncated chunk");
        if (!std::memcmp(hdr, "fmt ", 4)) {
            if (size < 16)
                throw std::runtime_error(path + ": malformed fmt chunk");
            char fmt_buf[26];
            const size_t want = std::min<size_t>(size, sizeof fmt_buf);
            if (!file.read(fmt_buf, std::streamsize(want)))
                throw std::runtime_error(path + ": truncated chunk");
            format = read_le<uint16_t>(fmt_buf);
            channels = read_le<uint16_t>(fmt_buf + 2);
            rate = read_le<uint32_t>(fmt_buf + 4);
            bits = read_le<uint16_t>(fmt_buf + 14);
            if (format == 0xfffe && size < 26)
                throw std::runtime_error(path + ": malformed fmt chunk");
            if (format == 0xfffe)
                format = read_le<uint16_t>(fmt_buf + 24);
        } else if (!std::memcmp(hdr, "data", 4)) {
            if (!channels)
                throw std::runtime_error(path + ": data chunk before fmt chunk");
            if (channels != 1 || rate != sample_rate)
                throw std::runtime_error(path + ": expected mono 16 kHz audio");
            if (format == 1 && bits == 16) {
                const size_t total_samples = size / 2;
                std::vector<float> samples(total_samples);
                std::array<int16_t, 32768> buf;
                size_t done = 0;
                while (done < total_samples) {
                    const size_t chunk = std::min(buf.size(), total_samples - done);
                    if (!file.read(reinterpret_cast<char *>(buf.data()), std::streamsize(chunk * sizeof(int16_t))))
                        throw std::runtime_error(path + ": truncated chunk");
                    pcm16_to_f32_neon(buf.data(), samples.data() + done, chunk);
                    done += chunk;
                }
                return samples;
            }
            if (format == 3 && bits == 32) {
                const size_t total_samples = size / 4;
                std::vector<float> samples(total_samples);
                if (total_samples > 0 &&
                    !file.read(reinterpret_cast<char *>(samples.data()), std::streamsize(total_samples * sizeof(float))))
                    throw std::runtime_error(path + ": truncated chunk");
                if (!valid_f32_samples(samples.data(), samples.size()))
                    throw std::runtime_error(path + ": out-of-range or non-finite samples");
                return samples;
            }
            throw std::runtime_error(path + ": expected PCM16 or float32 samples");
        }
        at = body + size + (size & 1);
        if (at + 8 <= file_size)
            file.seekg(std::streamoff(at), std::ios::beg);
    }
    throw std::runtime_error(path + ": no data chunk");
}

namespace {
void sanitize_samples_copy(float *out, const float *src, size_t n) noexcept {
    if (n == 0)
        return;
    const float32x4_t vneg1 = vdupq_n_f32(-1.f), vpos1 = vdupq_n_f32(1.f), vzero = vdupq_n_f32(0.f);
    auto sanitize4 = [&](float32x4_t v) noexcept {
        // NaN fails self-equality and selects 0; +-Inf clamps to +-1; finite values in [-1, 1] pass bit-exact.
        const uint32x4_t valid = vceqq_f32(v, v);
        const float32x4_t clamped = vminq_f32(vmaxq_f32(v, vneg1), vpos1);
        return vbslq_f32(valid, clamped, vzero);
    };
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        vst1q_f32(out + i, sanitize4(vld1q_f32(src + i)));
        vst1q_f32(out + i + 4, sanitize4(vld1q_f32(src + i + 4)));
    }
    for (; i + 4 <= n; i += 4)
        vst1q_f32(out + i, sanitize4(vld1q_f32(src + i)));
    constexpr auto clamp_nan_zero = [](float s) constexpr noexcept {
        return s >= 1.f ? 1.f : (s <= -1.f ? -1.f : (s == s ? s : 0.f));
    };
    for (; i < n; ++i)
        out[i] = clamp_nan_zero(src[i]);
}
} // namespace

void sanitize_samples_inplace(float *samples, size_t n) noexcept {
    if (samples)
        sanitize_samples_copy(samples, samples, n);
}

void append_sanitized(std::vector<float> &dst, const float *src, size_t n) {
    if (n == 0)
        return;
    const size_t at = dst.size();
    dst.resize(at + n);
    sanitize_samples_copy(dst.data() + at, src, n);
}

bool is_silent(const float *samples, size_t n, double floor_rms) {
    if (!samples || n < audio::min_speech_span)
        return true;

    if (!std::isfinite(sum_f64_neon(samples, n)))
        return true;

    // Real audio: look for sustained speech-band energy on a 10 ms grid. A cell is loud when its variance (its energy
    // about its own mean) reaches -60 dBFS RMS, and onset_ratio times the ambient noise floor when one is given: the
    // cell energy of stationary noise stays near its mean, so what is that much louder is an onset, not the noise. A
    // 20 ms frame (two cells, 10 ms hop) is active when both of its cells are loud and its first-difference energy is
    // >= 0.035^2 of its energy about the frame mean. For a sinusoid that
    // ratio is 4 sin^2(pi f / 16000), i.e. a ~90 Hz crossover independent of amplitude: 50 and 60 Hz mains hum (0.020
    // and 0.024, at most 1.14x that over a partial cycle) never passes, voiced speech from 120 Hz up (>= 0.047) does.
    // Speech is >= 3 active frames among 6 consecutive ones (70 ms). Every statistic is local to its cell or frame, so
    // no DC offset and no event elsewhere in the buffer changes it. A burst of L samples of any shape therefore
    // touches at most ceil(L / 160) + 1 cells and makes at most ceil(L / 160) frames active: a click, pop or thump of
    // up to 20 ms activates at most 2 and is never speech, while sound sustained for 50 ms always fills 3.
    constexpr size_t cell = audio::sample_rate / 100; // 10 ms (160 samples)
    static_assert(cell % 4 == 0, "10 ms cell must be 4-sample aligned for NEON");
    const double min_cell_rms = std::max(audio::speech_gate_rms, audio::onset_ratio * floor_rms);
    const double min_cell_sq = min_cell_rms * min_cell_rms * double(cell);
    constexpr double min_diff_ratio = 0.035 * 0.035;

    int active_run = 0;
    uint32_t mask = 0;
    // Of the previous cell: sum, sum of squares, whether it is loud, and the first-difference energy between its own
    // samples.
    double prev_sum = 0.0, prev_sq = 0.0, prev_inner = 0.0;
    bool prev_loud = false;
    double prev = 0.0;
    for (size_t at = 0; at + cell <= n; at += cell) {
        const float *cptr = samples + at;
        const double lead_d = double(cptr[0]) - prev;
        const double lead = lead_d * lead_d;
        float64x2_t s0 = vdupq_n_f64(0.0), s1 = vdupq_n_f64(0.0);
        float64x2_t q0 = vdupq_n_f64(0.0), q1 = vdupq_n_f64(0.0);
        float64x2_t d0 = vdupq_n_f64(0.0), d1 = vdupq_n_f64(0.0);
        // Prime lane 3 with cptr[0] so lane 0 of the first block computes cptr[0] - cptr[0] == 0 (all samples finite).
        float32x4_t prv = vdupq_n_f32(cptr[0]);
        for (size_t i = 0; i < cell; i += 4) {
            const float32x4_t cur = vld1q_f32(cptr + i);
            const float32x4_t shf = vextq_f32(prv, cur, 3);
            prv = cur;
            const float64x2_t x_lo = vcvt_f64_f32(vget_low_f32(cur));
            const float64x2_t x_hi = vcvt_high_f64_f32(cur);
            const float64x2_t p_lo = vcvt_f64_f32(vget_low_f32(shf));
            const float64x2_t p_hi = vcvt_high_f64_f32(shf);
            s0 = vaddq_f64(s0, x_lo);
            s1 = vaddq_f64(s1, x_hi);
            q0 = vfmaq_f64(q0, x_lo, x_lo);
            q1 = vfmaq_f64(q1, x_hi, x_hi);
            const float64x2_t df_lo = vsubq_f64(x_lo, p_lo);
            const float64x2_t df_hi = vsubq_f64(x_hi, p_hi);
            d0 = vfmaq_f64(d0, df_lo, df_lo);
            d1 = vfmaq_f64(d1, df_hi, df_hi);
        }
        prev = double(cptr[cell - 1]);
        const double cell_sum = vaddvq_f64(vaddq_f64(s0, s1));
        const double cell_sq = vaddvq_f64(vaddq_f64(q0, q1));
        const double inner = vaddvq_f64(vaddq_f64(d0, d1));
        const bool loud = cell_sq - cell_sum * cell_sum / double(cell) >= min_cell_sq;
        if (at > 0) {
            const double frame_sum = prev_sum + cell_sum;
            const double frame_ac = prev_sq + cell_sq - frame_sum * frame_sum / double(2 * cell);
            const bool active = prev_loud && loud && prev_inner + lead + inner >= min_diff_ratio * frame_ac;
            mask = ((mask << 1) | (active ? 1u : 0u)) & 0x3Fu; // 6-frame (70 ms) sliding density window
            active_run = active ? active_run + 1 : 0;
            if (active_run >= 3 || __builtin_popcount(mask) >= 3)
                return false;
        }
        prev_sum = cell_sum;
        prev_sq = cell_sq;
        prev_inner = inner;
        prev_loud = loud;
    }
    return true;
}

bool is_silent(const std::vector<float> &samples) { return is_silent(samples.data(), samples.size()); }

SpeechSpan find_speech_span(const float *samples, size_t n) noexcept {
    constexpr size_t cell = audio::sample_rate / 100; // 10 ms (160 samples)
    constexpr double min_cell_rms = audio::speech_gate_rms;
    constexpr double min_cell_sq = min_cell_rms * min_cell_rms * double(cell);
    constexpr double min_diff_ratio = 0.035 * 0.035;
    if (!samples || n < 2 * cell)
        return {};
    const size_t n_cells = n / cell;
    double prev_sum = 0.0, prev_sq = 0.0, prev_diff = 0.0;
    float prev_last = samples[0];
    bool prev_loud = false;
    uint32_t mask = 0;
    int active_run = 0;
    SpeechSpan span{};
    double rms_mean = 0.0;
    double rms_m2 = 0.0;
    size_t rms_cnt = 0;
    for (size_t c = 0; c < n_cells; ++c) {
        const float *p = samples + c * cell;
        double sum = 0.0, sq = 0.0, diff = 0.0;
        float last = (c == 0) ? p[0] : prev_last;
        for (size_t i = 0; i < cell; ++i) {
            const float x = p[i];
            sum += double(x);
            sq += double(x) * double(x);
            const double d = double(x) - double(last);
            diff += d * d;
            last = x;
        }
        const double var = sq - (sum * sum) / double(cell);
        const bool loud = var >= min_cell_sq;
        const double cell_rms = std::sqrt(std::max(0.0, var / double(cell)));
        ++rms_cnt;
        const double delta = cell_rms - rms_mean;
        rms_mean += delta / double(rms_cnt);
        rms_m2 += delta * (cell_rms - rms_mean);
        if (c > 0) {
            const double f_sum = prev_sum + sum;
            const double f_sq = prev_sq + sq;
            const double f_var = f_sq - (f_sum * f_sum) / double(2 * cell);
            const double f_diff = prev_diff + diff;
            const bool active = prev_loud && loud && f_var > 0.0 && f_diff >= min_diff_ratio * f_var;
            active_run -= int((mask >> 5) & 1u);
            mask = ((mask << 1) & 0x3Fu) | (active ? 1u : 0u);
            active_run += active ? 1 : 0;
            if (active_run >= 3) {
                const size_t win_start = (c >= 6 ? c - 6 : 0) * cell;
                const size_t win_end = std::min(n, (c + 1) * cell);
                if (!span.found) {
                    span.found = true;
                    span.start = win_start;
                }
                span.end = win_end;
            }
        }
        prev_sum = sum;
        prev_sq = sq;
        prev_diff = diff;
        prev_loud = loud;
        prev_last = last;
    }
    // Reject stationary pure tones / steady fan hums (envelope CV < 0.12) that carry zero syllable modulation.
    if (span.found && rms_cnt >= 10) {
        const double rms_var = std::max(0.0, rms_m2 / double(rms_cnt));
        if (rms_mean <= 0.0 || std::sqrt(rms_var) < 0.12 * rms_mean)
            return {};
    }
    return span;
}

void fill_voiced_frames(const float *samples, size_t n, size_t frame_samples, uint8_t *out_voiced,
                        size_t n_frames) noexcept {
    if (!out_voiced || n_frames == 0)
        return;
    std::memset(out_voiced, 0, n_frames);
    constexpr size_t cell = audio::sample_rate / 100; // 10 ms (160 samples)
    constexpr double min_cell_rms = audio::speech_gate_rms;
    constexpr double min_cell_sq = min_cell_rms * min_cell_rms * double(cell);
    constexpr double min_diff_ratio = 0.035 * 0.035;
    if (!samples || frame_samples == 0 || n < 2 * cell)
        return;
    const size_t n_cells = n / cell;
    double prev_sum = 0.0, prev_sq = 0.0, prev_diff = 0.0;
    float prev_last = samples[0];
    bool prev_loud = false;
    uint32_t mask = 0;
    int active_run = 0;
    bool any_voiced = false;
    double rms_mean = 0.0;
    double rms_m2 = 0.0;
    size_t rms_cnt = 0;
    for (size_t c = 0; c < n_cells; ++c) {
        const float *p = samples + c * cell;
        double sum = 0.0, sq = 0.0, diff = 0.0;
        float last = (c == 0) ? p[0] : prev_last;
        for (size_t i = 0; i < cell; ++i) {
            const float x = p[i];
            sum += double(x);
            sq += double(x) * double(x);
            const double d = double(x) - double(last);
            diff += d * d;
            last = x;
        }
        const double var = sq - (sum * sum) / double(cell);
        const bool loud = var >= min_cell_sq;
        const double cell_rms = std::sqrt(std::max(0.0, var / double(cell)));
        ++rms_cnt;
        const double delta = cell_rms - rms_mean;
        rms_mean += delta / double(rms_cnt);
        rms_m2 += delta * (cell_rms - rms_mean);
        if (c > 0) {
            const double f_sum = prev_sum + sum;
            const double f_sq = prev_sq + sq;
            const double f_var = f_sq - (f_sum * f_sum) / double(2 * cell);
            const double f_diff = prev_diff + diff;
            const bool active = prev_loud && loud && f_var > 0.0 && f_diff >= min_diff_ratio * f_var;
            active_run -= int((mask >> 5) & 1u);
            mask = ((mask << 1) & 0x3Fu) | (active ? 1u : 0u);
            active_run += active ? 1 : 0;
            if (active_run >= 3) {
                const size_t f_lo = ((c >= 6 ? c - 6 : 0) * cell) / frame_samples;
                const size_t f_hi = std::min(n_frames, ((c + 1) * cell + frame_samples - 1) / frame_samples);
                for (size_t f = f_lo; f < f_hi; ++f)
                    out_voiced[f] = 1;
                any_voiced = true;
            }
        }
        prev_sum = sum;
        prev_sq = sq;
        prev_diff = diff;
        prev_loud = loud;
        prev_last = last;
    }
    if (any_voiced && rms_cnt >= 10) {
        const double rms_var = std::max(0.0, rms_m2 / double(rms_cnt));
        if (rms_mean <= 0.0 || std::sqrt(rms_var) < 0.12 * rms_mean)
            std::memset(out_voiced, 0, n_frames);
    }
}

namespace {
struct Ambient {
    double rms;  // AC RMS
    bool silent; // is_silent(): the level alone makes it a pause
};

// What ambient_level() tells of samples[0, n), and whether the span is silent outright.
std::optional<Ambient> ambient(const float *samples, size_t n) {
    if (!samples || n == 0)
        return std::nullopt;
    const double mean = sum_f64_neon(samples, n) / double(n);
    if (!std::isfinite(mean))
        return std::nullopt;
    // Besides the level of the span, how steady it is: the energy of its consecutive 20 ms frames.
    constexpr size_t frame = sample_rate / 50;
    static_assert(frame % 4 == 0, "20 ms frame must be 4-sample aligned for NEON");
    const size_t frames = n / frame;
    const float64x2_t vm = vdupq_n_f64(mean);
    double ac_sq = 0.0, sum_e = 0.0, sum_e2 = 0.0;
    for (size_t f = 0; f < frames; ++f) {
        const float *fptr = samples + f * frame;
        float64x2_t a0 = vdupq_n_f64(0.0), a1 = vdupq_n_f64(0.0);
        for (size_t i = 0; i < frame; i += 4) {
            const float32x4_t v = vld1q_f32(fptr + i);
            const float64x2_t alo = vsubq_f64(vcvt_f64_f32(vget_low_f32(v)), vm);
            const float64x2_t ahi = vsubq_f64(vcvt_high_f64_f32(v), vm);
            a0 = vfmaq_f64(a0, alo, alo);
            a1 = vfmaq_f64(a1, ahi, ahi);
        }
        const double frame_sq = vaddvq_f64(vaddq_f64(a0, a1));
        ac_sq += frame_sq;
        sum_e += frame_sq;
        sum_e2 += frame_sq * frame_sq;
    }
    for (size_t i = frames * frame; i < n; ++i) {
        const double ac = double(samples[i]) - mean;
        ac_sq += ac * ac;
    }
    const double ac_rms = std::sqrt(ac_sq / double(n));
    if (ac_rms >= audio::ambient_ceiling_rms)
        return std::nullopt;
    if (is_silent(samples, n))
        return Ambient{ac_rms, true};
    // The span holds sound between the -60 dBFS speech gate and -43 dBFS: quiet speech or ambient noise. Level cannot
    // tell them apart (a fan at -47 dBFS is louder than speech at -55 dBFS), steadiness can: the frame energy of
    // stationary noise varies little (coefficient of variation ~sqrt(2 / degrees of freedom), under 0.3 for anything
    // broadband), that of speech swings with its syllables (~1).
    if (frames < 4)
        return std::nullopt;
    const double mean_e = sum_e / double(frames);
    const double var_e = sum_e2 / double(frames) - mean_e * mean_e;
    if (!(var_e < audio::ambient_max_cv * audio::ambient_max_cv * mean_e * mean_e))
        return std::nullopt;
    return Ambient{ac_rms, false};
}
} // namespace

std::optional<double> ambient_level(const float *samples, size_t n) {
    const auto level = ambient(samples, n);
    return level ? std::optional<double>(level->rms) : std::nullopt;
}

namespace {
// The RMS of samples[0, n) on is_silent()'s 10 ms grid, each cell about its own mean: of the whole span, and of
// its quietest 60 ms (6 cells in a row; 0 for a shorter span).
struct CellLevels {
    double mean_rms, min_rms;
};
constexpr size_t level_cell = audio::sample_rate / 100; // 10 ms (160 samples)
static_assert(level_cell % 4 == 0, "level_cell must be 4-sample aligned for NEON");

// The variance of the cell samples[0, level_cell): its mean square about its own mean.
double cell_variance(const float *samples) {
    float64x2_t s0 = vdupq_n_f64(0.0), s1 = vdupq_n_f64(0.0);
    float64x2_t q0 = vdupq_n_f64(0.0), q1 = vdupq_n_f64(0.0);
    for (size_t i = 0; i < level_cell; i += 4) {
        const float32x4_t v = vld1q_f32(samples + i);
        const float64x2_t lo = vcvt_f64_f32(vget_low_f32(v));
        const float64x2_t hi = vcvt_high_f64_f32(v);
        s0 = vaddq_f64(s0, lo);
        s1 = vaddq_f64(s1, hi);
        q0 = vfmaq_f64(q0, lo, lo);
        q1 = vfmaq_f64(q1, hi, hi);
    }
    const double sum = vaddvq_f64(vaddq_f64(s0, s1));
    const double sq = vaddvq_f64(vaddq_f64(q0, q1));
    return std::max(0.0, sq - sum * sum / double(level_cell)) / double(level_cell);
}

CellLevels cell_levels(const float *samples, size_t n) {
    constexpr size_t cell = level_cell, run = 6;
    std::array<double, run> ring{};
    double run_sum = 0.0, total = 0.0, least = std::numeric_limits<double>::infinity();
    size_t cells = 0;
    for (size_t at = 0; samples && at + cell <= n; at += cell, ++cells) {
        const double var = cell_variance(samples + at);
        total += var;
        run_sum += var - ring[cells % run];
        ring[cells % run] = var;
        if (cells + 1 >= run)
            least = std::min(least, run_sum);
    }
    if (cells == 0 || !std::isfinite(total))
        return {0.0, 0.0};
    return {std::sqrt(total / double(cells)), cells < run ? 0.0 : std::sqrt(std::max(0.0, least) / double(run))};
}
} // namespace

double cell_variance_10ms(const float *samples) noexcept { return cell_variance(samples); }

double noise_floor(const float *samples, size_t n) { return cell_levels(samples, n).min_rms; }
double ac_level(const float *samples, size_t n) { return cell_levels(samples, n).mean_rms; }

double trimmed_ac_level(const float *samples, size_t n) {
    constexpr size_t min_trimmed_cells = 7; // the fewest cells 15% of which is a whole cell
    const size_t cells = samples ? n / level_cell : 0;
    if (cells < min_trimmed_cells)
        return ac_level(samples, n);
    // Avoid per-call heap allocations on all live pause windows (<= 2.56 s); spill to heap only for longer spans.
    std::array<double, 256> stack_vars;
    std::vector<double> heap_vars;
    double *vars = stack_vars.data();
    if (cells > stack_vars.size()) {
        heap_vars.resize(cells);
        vars = heap_vars.data();
    }
    for (size_t c = 0; c < cells; ++c)
        vars[c] = cell_variance(samples + c * level_cell);
    const size_t kept = cells - cells * 3 / 20;
    std::nth_element(vars, vars + std::ptrdiff_t(kept), vars + std::ptrdiff_t(cells));
    double total = 0.0;
    for (size_t c = 0; c < kept; ++c)
        total += vars[c];
    return std::sqrt(total / double(kept));
}

bool trailing_silence(const float *samples, size_t n, size_t tail_samples) {
    if (!samples || n < tail_samples || tail_samples == 0)
        return false;
    const size_t split = n - tail_samples;
    const auto tail = ambient(samples + split, tail_samples);
    if (!tail)
        return false;
    if (tail->silent)
        return true;
    // Steady noise is a pause well below (< 0.18x) the audio before it.
    if (split < sample_rate / 5)
        return false;
    const double head_mean = sum_f64_neon(samples, split) / double(split);
    if (!std::isfinite(head_mean))
        return false;
    const double head_ac_rms = std::sqrt(centered_sq_f64_neon(samples, split, head_mean) / double(split));
    if (tail->rms < audio::ambient_tail_ratio * head_ac_rms)
        return true;
    // Or no louder than the room was in the gaps of that audio. Speech that is less than 15 dB above the noise of
    // its room (a phone at arm's length) ends in a pause all the same, and the level of the speech cannot tell it:
    // the level the speech itself fell back to between its words can.
    return cell_levels(samples + split, tail_samples).mean_rms <= audio::floor_headroom * noise_floor(samples, split);
}

bool trailing_silence(const std::vector<float> &samples, size_t tail_samples) {
    return trailing_silence(samples.data(), samples.size(), tail_samples);
}

namespace {
// 2nd-order Butterworth high-pass (Q = 1/sqrt(2)) at 80 Hz for 16 kHz audio, transposed direct form II.
struct Biquad {
    double b0, b1, b2, a1, a2;
};
constexpr double ct_cos(double x) noexcept {
    const double x2 = x * x;
    return 1.0 - x2 * (1.0 / 2.0 - x2 * (1.0 / 24.0 - x2 * (1.0 / 720.0 - x2 * (1.0 / 40320.0 - x2 / 3628800.0))));
}
constexpr double ct_sin(double x) noexcept {
    const double x2 = x * x;
    return x * (1.0 - x2 * (1.0 / 6.0 - x2 * (1.0 / 120.0 - x2 * (1.0 / 5040.0 - x2 * (1.0 / 362880.0 - x2 / 39916800.0)))));
}
constexpr double ct_sqrt(double v) noexcept {
    double x = v;
    for (int i = 0; i < 16; ++i)
        x = 0.5 * (x + v / x);
    return x;
}
constexpr Biquad make_hpf_80hz() noexcept {
    constexpr double pi = 3.14159265358979323846;
    constexpr double w0 = 2.0 * pi * 80.0 / double(sample_rate);
    constexpr double cos_w0 = ct_cos(w0);
    constexpr double alpha = ct_sin(w0) / ct_sqrt(2.0);
    constexpr double inv_a0 = 1.0 / (1.0 + alpha);
    constexpr double b0 = 0.5 * (1.0 + cos_w0) * inv_a0;
    return Biquad{b0, -(1.0 + cos_w0) * inv_a0, b0, -2.0 * cos_w0 * inv_a0, (1.0 - alpha) * inv_a0};
}
constexpr Biquad hpf_80hz = make_hpf_80hz();
constexpr double ct_abs(double x) noexcept { return x < 0.0 ? -x : x; }
// Compile-time proof of 80 Hz Butterworth HPF: exact DC rejection, exact bilinear Nyquist unity gain, and Jury IIR stability.
static_assert(ct_abs(hpf_80hz.b0 + hpf_80hz.b1 + hpf_80hz.b2) < 1e-15 &&
              ct_abs((hpf_80hz.b0 - hpf_80hz.b1 + hpf_80hz.b2) / (1.0 - hpf_80hz.a1 + hpf_80hz.a2) - 1.0) < 1e-14 &&
              ct_abs(hpf_80hz.a2) < 1.0 && (1.0 + hpf_80hz.a1 + hpf_80hz.a2) > 0.0 &&
              (1.0 - hpf_80hz.a1 + hpf_80hz.a2) > 0.0);
} // namespace

float HighPassFilter::process(double x) noexcept DICTATE_NONBLOCKING {
    // Sanitize non-finite input before touching filter state so a single NaN/Inf sample from a float capture path
    // cannot poison z1_/z2_ permanently.
    if (!std::isfinite(x))
        x = std::isnan(x) ? 0.0 : (x > 0.0 ? 1.0 : -1.0);
    const Biquad &c = hpf_80hz;
    const double y = c.b0 * x + z1_;
    z1_ = c.b1 * x - c.a1 * y + z2_;
    z2_ = c.b2 * x - c.a2 * y;
    const double gain = seen_ < fade_in_samples ? double(seen_) / double(fade_in_samples) : 1.0;
    if (seen_ < fade_in_samples)
        ++seen_;
    const double scaled = y * gain;
    const double clamped = scaled < -1.0 ? -1.0 : (scaled > 1.0 ? 1.0 : scaled);
    return float(clamped);
}
} // namespace dictate
