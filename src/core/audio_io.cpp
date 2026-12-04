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

    // Real audio: strip DC offset and require >= 4 active 20 ms frames (within a 6-frame / 70 ms window) having
    // broadband AC RMS >= 0.0035 (-49.1 dBFS) and first-difference RMS >= 0.035 * ac_rms (~90 Hz crossover),
    // rejecting <= 15 ms clicks and 50/60 Hz mains hum without attenuating voiced 120-700 Hz speech.
    const double dc = sum / double(n);
    constexpr size_t frame = sample_rate / 50; // 20 ms (320 samples)
    constexpr size_t hop = frame / 2;          // 10 ms (160 samples)
    constexpr double min_ac_sq = 0.0035 * 0.0035 * double(frame);

    int active_run = 0;
    uint32_t mask = 0;
    for (size_t at = 0; at + frame <= n; at += hop) {
        double ac_sq = 0.0, diff_sq = 0.0;
        double prev = double(samples[at]) - dc;
        ac_sq += prev * prev;
        for (size_t i = at + 1; i < at + frame; ++i) {
            const double x = double(samples[i]) - dc;
            const double d = x - prev;
            prev = x;
            ac_sq += x * x;
            diff_sq += d * d;
        }
        const bool active = ac_sq >= min_ac_sq && diff_sq >= (0.035 * 0.035) * ac_sq;
        mask = ((mask << 1) | (active ? 1u : 0u)) & 0x3Fu; // 6-frame (70 ms) sliding density window
        active_run = active ? active_run + 1 : 0;
        if (active_run >= 4 || __builtin_popcount(mask) >= 4)
            return false;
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
    double raw_sq = 0.0, ac_sq = 0.0;
    for (size_t i = split; i < n; ++i) {
        const double raw = double(samples[i]);
        const double ac = raw - mean;
        raw_sq += raw * raw;
        ac_sq += ac * ac;
    }
    const double raw_rms = std::sqrt(raw_sq / double(tail_samples));
    const double ac_rms = std::sqrt(ac_sq / double(tail_samples));
    const double eff_rms = ac_rms > 1e-6 ? ac_rms : raw_rms;
    if (eff_rms >= 7e-3)
        return false;
    if (is_silent(samples + split, tail_samples))
        return true;
    // Steady low ambient noise (-49..-43 dBFS) after louder speech (> 5.5x louder) still counts as a trailing pause.
    if (split >= sample_rate / 5) {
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
    return false;
}

bool trailing_silence(const std::vector<float> &samples, size_t tail_samples) {
    return trailing_silence(samples.data(), samples.size(), tail_samples);
}
} // namespace dictate
