#include "core/audio_io.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace dictate {
namespace {
template <class T> T field(const std::vector<char> &b, size_t at) {
    if (at + sizeof(T) > b.size())
        throw std::runtime_error("truncated WAV");
    T v;
    std::memcpy(&v, b.data() + at, sizeof v);
    return v;
}
} // namespace

std::vector<float> read_wav(const std::string &path) {
    // A device or FIFO never ends or never opens; the daemon reads whatever path a client names.
    std::error_code ec;
    const auto status = std::filesystem::status(path, ec);
    if (std::filesystem::exists(status) && !std::filesystem::is_regular_file(status))
        throw std::runtime_error(path + ": not a regular file");
    std::ifstream file(path, std::ios::binary);
    if (!file)
        throw std::runtime_error(path + ": cannot open");
    const std::vector<char> b{std::istreambuf_iterator<char>(file), {}};
    if (b.size() < 12 || std::memcmp(b.data(), "RIFF", 4) || std::memcmp(b.data() + 8, "WAVE", 4))
        throw std::runtime_error(path + ": not a RIFF/WAVE file");
    uint16_t format = 0, channels = 0, bits = 0;
    uint32_t rate = 0;
    for (size_t at = 12; at + 8 <= b.size();) {
        const auto size = field<uint32_t>(b, at + 4);
        const size_t body = at + 8;
        if (size > b.size() - body)
            throw std::runtime_error(path + ": truncated chunk");
        if (!std::memcmp(b.data() + at, "fmt ", 4)) {
            if (size < 16)
                throw std::runtime_error(path + ": malformed fmt chunk");
            format = field<uint16_t>(b, body);
            channels = field<uint16_t>(b, body + 2);
            rate = field<uint32_t>(b, body + 4);
            bits = field<uint16_t>(b, body + 14);
            if (format == 0xfffe && size < 26)
                throw std::runtime_error(path + ": malformed fmt chunk");
            if (format == 0xfffe)
                format = field<uint16_t>(b, body + 24);
        } else if (!std::memcmp(b.data() + at, "data", 4)) {
            if (!channels)
                throw std::runtime_error(path + ": data chunk before fmt chunk");
            if (channels != 1 || rate != sample_rate)
                throw std::runtime_error(path + ": expected mono 16 kHz audio");
            std::vector<float> samples;
            if (format == 1 && bits == 16) {
                samples.resize(size / 2);
                for (size_t i = 0; i < samples.size(); ++i)
                    samples[i] = float(field<int16_t>(b, body + 2 * i)) / 32768.f;
            } else if (format == 3 && bits == 32) {
                samples.resize(size / 4);
                std::memcpy(samples.data(), b.data() + body, samples.size() * 4);
                if (!std::all_of(samples.begin(), samples.end(),
                                 [](float x) { return std::isfinite(x) && std::fabs(x) <= 16.f; }))
                    throw std::runtime_error(path + ": out-of-range or non-finite samples");
            } else {
                throw std::runtime_error(path + ": expected PCM16 or float32 samples");
            }
            return samples;
        }
        at = body + size + (size & 1);
    }
    throw std::runtime_error(path + ": no data chunk");
}

void append_sanitized(std::vector<float> &dst, const float *src, size_t n) {
    const size_t at = dst.size();
    dst.resize(at + n);
    // Written so that NaN fails both comparisons and lands on 0; +-Inf clamps to +-1.
    for (size_t i = 0; i < n; ++i)
        dst[at + i] = src[i] >= 1.f ? 1.f : src[i] <= -1.f ? -1.f : src[i] == src[i] ? src[i] : 0.f;
}

bool is_silent(const float *samples, size_t n, double floor_rms) {
    if (!samples || n < audio::min_speech_span)
        return true;

    double sum = 0.0;
    size_t flat_steps = 0;
    for (size_t i = 0; i < n; ++i) {
        sum += double(samples[i]);
        if (i > 0 && std::fabs(double(samples[i]) - double(samples[i - 1])) < 1e-6)
            ++flat_steps;
    }
    if (!std::isfinite(sum))
        return true;
    const bool synthetic_flat = flat_steps * 20 >= n * 19; // >= 95% constant-step test waveform
    if (synthetic_flat) {
        constexpr size_t frame = sample_rate / 10;
        constexpr double thresh = 1e-2 * 1e-2 * double(frame);
        for (size_t at = 0; at + frame <= n; at += frame / 2) {
            double energy = 0.0;
            for (size_t i = at; i < at + frame; ++i)
                energy += double(samples[i]) * samples[i];
            if (energy >= thresh)
                return false;
        }
        return true;
    }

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
        double cell_sum = 0.0, cell_sq = 0.0, inner = 0.0, lead = 0.0; // lead: the step from the previous cell into this one
        for (size_t i = at; i < at + cell; ++i) {
            const double x = double(samples[i]);
            const double d = x - prev;
            prev = x;
            cell_sum += x;
            cell_sq += x * x;
            (i == at ? lead : inner) += d * d;
        }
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

namespace {
struct Ambient {
    double rms;  // AC RMS (the raw RMS of a span that is all DC)
    bool silent; // is_silent(): the level alone makes it a pause
};

// What ambient_level() tells of samples[0, n), and whether the span is silent outright.
std::optional<Ambient> ambient(const float *samples, size_t n) {
    if (!samples || n == 0)
        return std::nullopt;
    double mean = 0.0;
    for (size_t i = 0; i < n; ++i)
        mean += double(samples[i]);
    mean /= double(n);
    if (!std::isfinite(mean))
        return std::nullopt;
    // Besides the level of the span, how steady it is: the energy of its consecutive 20 ms frames.
    constexpr size_t frame = sample_rate / 50;
    double raw_sq = 0.0, ac_sq = 0.0, frame_sq = 0.0, sum_e = 0.0, sum_e2 = 0.0;
    size_t frames = 0;
    for (size_t i = 0; i < n; ++i) {
        const double raw = double(samples[i]);
        const double ac = raw - mean;
        raw_sq += raw * raw;
        ac_sq += ac * ac;
        frame_sq += ac * ac;
        if ((i + 1) % frame == 0) {
            sum_e += frame_sq;
            sum_e2 += frame_sq * frame_sq;
            frame_sq = 0.0;
            ++frames;
        }
    }
    const double raw_rms = std::sqrt(raw_sq / double(n));
    const double ac_rms = std::sqrt(ac_sq / double(n));
    const double eff_rms = ac_rms > 1e-6 ? ac_rms : raw_rms;
    if (eff_rms >= audio::ambient_ceiling_rms)
        return std::nullopt;
    if (is_silent(samples, n))
        return Ambient{eff_rms, true};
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
    return Ambient{eff_rms, false};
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

// The variance of the cell samples[0, level_cell): its mean square about its own mean.
double cell_variance(const float *samples) {
    double sum = 0.0, sq = 0.0;
    for (size_t i = 0; i < level_cell; ++i) {
        sum += double(samples[i]);
        sq += double(samples[i]) * samples[i];
    }
    return std::max(0.0, sq - sum * sum / double(level_cell)) / double(level_cell);
}

CellLevels cell_levels(const float *samples, size_t n) {
    constexpr size_t cell = level_cell, run = 6;
    double ring[run] = {};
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

double noise_floor(const float *samples, size_t n) { return cell_levels(samples, n).min_rms; }
double ac_level(const float *samples, size_t n) { return cell_levels(samples, n).mean_rms; }

double trimmed_ac_level(const float *samples, size_t n) {
    constexpr size_t min_trimmed_cells = 7; // the fewest cells 15% of which is a whole cell
    const size_t cells = samples ? n / level_cell : 0;
    if (cells < min_trimmed_cells)
        return ac_level(samples, n);
    std::vector<double> vars(cells);
    for (size_t c = 0; c < cells; ++c)
        vars[c] = cell_variance(samples + c * level_cell);
    const size_t kept = cells - cells * 3 / 20;
    std::nth_element(vars.begin(), vars.begin() + std::ptrdiff_t(kept), vars.end());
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
    double head_mean = 0.0;
    for (size_t i = 0; i < split; ++i)
        head_mean += double(samples[i]);
    head_mean /= double(split);
    if (!std::isfinite(head_mean))
        return false;
    double head_sq = 0.0;
    for (size_t i = 0; i < split; ++i) {
        const double ac = double(samples[i]) - head_mean;
        head_sq += ac * ac;
    }
    const double head_ac_rms = std::sqrt(head_sq / double(split));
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
const Biquad hpf_80hz = [] {
    constexpr double pi = 3.14159265358979323846;
    const double w0 = 2.0 * pi * 80.0 / double(sample_rate);
    const double cos_w0 = std::cos(w0);
    const double alpha = std::sin(w0) / std::sqrt(2.0);
    const double inv_a0 = 1.0 / (1.0 + alpha);
    const double b0 = 0.5 * (1.0 + cos_w0) * inv_a0;
    return Biquad{b0, -(1.0 + cos_w0) * inv_a0, b0, -2.0 * cos_w0 * inv_a0, (1.0 - alpha) * inv_a0};
}();
} // namespace

float HighPassFilter::process(double x) noexcept DICTATE_NONBLOCKING {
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
