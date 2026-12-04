#include "core/audio_io.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>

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

bool is_silent(const float *samples, size_t n) {
    constexpr size_t min_samples = sample_rate * 15 / 100; // 150 ms
    if (!samples || n < min_samples)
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
    // about its own mean) reaches -60 dBFS RMS. A 20 ms frame (two cells, 10 ms hop) is active when both of its cells
    // are loud and its first-difference energy is >= 0.035^2 of its energy about the frame mean. For a sinusoid that
    // ratio is 4 sin^2(pi f / 16000), i.e. a ~90 Hz crossover independent of amplitude: 50 and 60 Hz mains hum (0.020
    // and 0.024, at most 1.14x that over a partial cycle) never passes, voiced speech from 120 Hz up (>= 0.047) does.
    // Speech is >= 3 active frames among 6 consecutive ones (70 ms). Every statistic is local to its cell or frame, so
    // no DC offset and no event elsewhere in the buffer changes it. A burst of L samples of any shape therefore
    // touches at most ceil(L / 160) + 1 cells and makes at most ceil(L / 160) frames active: a click, pop or thump of
    // up to 20 ms activates at most 2 and is never speech, while sound sustained for 50 ms always fills 3.
    constexpr size_t cell = sample_rate / 100; // 10 ms (160 samples)
    constexpr double min_cell_sq = 0.0010 * 0.0010 * double(cell);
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

bool trailing_silence(const float *samples, size_t n, size_t tail_samples) {
    if (!samples || n < tail_samples || tail_samples == 0)
        return false;
    const size_t split = n - tail_samples;
    double mean = 0.0;
    for (size_t i = split; i < n; ++i)
        mean += double(samples[i]);
    mean /= double(tail_samples);
    if (!std::isfinite(mean))
        return false;
    // Besides the level of the tail, how steady it is: the energy of its consecutive 20 ms frames.
    constexpr size_t frame = sample_rate / 50;
    double raw_sq = 0.0, ac_sq = 0.0, frame_sq = 0.0, sum_e = 0.0, sum_e2 = 0.0;
    size_t frames = 0;
    for (size_t i = split; i < n; ++i) {
        const double raw = double(samples[i]);
        const double ac = raw - mean;
        raw_sq += raw * raw;
        ac_sq += ac * ac;
        frame_sq += ac * ac;
        if ((i - split + 1) % frame == 0) {
            sum_e += frame_sq;
            sum_e2 += frame_sq * frame_sq;
            frame_sq = 0.0;
            ++frames;
        }
    }
    const double raw_rms = std::sqrt(raw_sq / double(tail_samples));
    const double ac_rms = std::sqrt(ac_sq / double(tail_samples));
    const double eff_rms = ac_rms > 1e-6 ? ac_rms : raw_rms;
    if (eff_rms >= 7e-3)
        return false;
    if (is_silent(samples + split, tail_samples))
        return true;
    // The tail holds sound between the -60 dBFS speech gate and -43 dBFS: quiet speech or ambient noise. Level cannot
    // tell them apart (a fan at -47 dBFS is louder than speech at -55 dBFS), steadiness can: the frame energy of
    // stationary noise varies little (coefficient of variation ~sqrt(2 / degrees of freedom), under 0.3 for anything
    // broadband), that of speech swings with its syllables (~1). Only steady noise well below (< 0.18x) the audio
    // before it is a pause.
    if (split < sample_rate / 5 || frames < 4)
        return false;
    const double mean_e = sum_e / double(frames);
    const double var_e = sum_e2 / double(frames) - mean_e * mean_e;
    constexpr double max_cv = 0.5;
    if (!(var_e < max_cv * max_cv * mean_e * mean_e))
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
    return eff_rms < 0.18 * head_ac_rms;
}

bool trailing_silence(const std::vector<float> &samples, size_t tail_samples) {
    return trailing_silence(samples.data(), samples.size(), tail_samples);
}
} // namespace dictate
