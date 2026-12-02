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

bool is_silent(const std::vector<float> &samples) {
    constexpr size_t min_samples = sample_rate * 15 / 100, frame = sample_rate / 10;
    constexpr double min_rms = 1e-2; // -40 dBFS active-frame floor; rejects quiet room noise (-55..-45 dBFS)
    if (samples.size() < min_samples)
        return true;
    const double thresh = min_rms * min_rms * double(frame);
    for (size_t at = 0; at + frame <= samples.size(); at += frame / 2) {
        double energy = 0;
        for (size_t i = at; i < at + frame; ++i)
            energy += double(samples[i]) * samples[i];
        if (energy >= thresh)
            return false;
    }
    return true;
}

bool trailing_silence(const std::vector<float> &samples, size_t tail_samples) {
    if (samples.size() < tail_samples || tail_samples == 0)
        return false;
    double total = 0, tail = 0;
    const size_t split = samples.size() - tail_samples;
    for (size_t i = 0; i < split; ++i)
        total += double(samples[i]) * samples[i];
    for (size_t i = split; i < samples.size(); ++i)
        tail += double(samples[i]) * samples[i];
    const double window_rms = std::sqrt((total + tail) / double(samples.size()));
    const double tail_rms = std::sqrt(tail / double(tail_samples));
    return tail_rms < std::max(3e-3, 0.12 * window_rms);
}
} // namespace dictate
