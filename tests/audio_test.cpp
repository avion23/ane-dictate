// Checks WAV decoding, bounds/NaN rejection, silence detection, and trailing-silence pause detection.
#include "core/audio_io.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace dictate;

namespace {
int failures = 0;

void check(bool cond, const char *what) {
    if (cond)
        return;
    std::fprintf(stderr, "FAIL %s\n", what);
    ++failures;
}

template <typename F> void expect_throw(F &&fn, const char *what) {
    try {
        fn();
    } catch (const std::runtime_error &) {
        return;
    }
    std::fprintf(stderr, "FAIL %s: expected exception\n", what);
    ++failures;
}

void write_wav(const std::filesystem::path &path, uint16_t format, uint16_t channels, uint32_t rate, uint16_t bits,
               const void *data, uint32_t bytes) {
    const uint32_t fmt_size = 16;
    const uint32_t byte_rate = rate * channels * (bits / 8);
    const uint16_t block_align = uint16_t(channels * (bits / 8));
    const uint32_t riff_size = 4 + (8 + fmt_size) + (8 + bytes);
    std::ofstream out(path, std::ios::binary);
    out.write("RIFF", 4);
    out.write(reinterpret_cast<const char *>(&riff_size), 4);
    out.write("WAVEfmt ", 8);
    out.write(reinterpret_cast<const char *>(&fmt_size), 4);
    out.write(reinterpret_cast<const char *>(&format), 2);
    out.write(reinterpret_cast<const char *>(&channels), 2);
    out.write(reinterpret_cast<const char *>(&rate), 4);
    out.write(reinterpret_cast<const char *>(&byte_rate), 4);
    out.write(reinterpret_cast<const char *>(&block_align), 2);
    out.write(reinterpret_cast<const char *>(&bits), 2);
    out.write("data", 4);
    out.write(reinterpret_cast<const char *>(&bytes), 4);
    out.write(reinterpret_cast<const char *>(data), bytes);
}
} // namespace

int main() {
    const auto dir = std::filesystem::temp_directory_path() / "ane_dictate_audio_test";
    std::filesystem::create_directories(dir);

    {
        const std::vector<int16_t> pcm{0, 16384, -16384, 32767, -32768};
        const auto p = dir / "pcm16.wav";
        write_wav(p, 1, 1, sample_rate, 16, pcm.data(), uint32_t(pcm.size() * sizeof(int16_t)));
        const auto got = read_wav(p.string());
        check(got.size() == pcm.size(), "pcm16 length");
        check(std::fabs(got[1] - 0.5f) < 1e-5f && std::fabs(got[2] + 0.5f) < 1e-5f, "pcm16 scale");
    }
    {
        const std::vector<float> f32{0.f, 0.25f, -0.75f};
        const auto p = dir / "f32.wav";
        write_wav(p, 3, 1, sample_rate, 32, f32.data(), uint32_t(f32.size() * sizeof(float)));
        const auto got = read_wav(p.string());
        check(got.size() == 3 && std::fabs(got[2] + 0.75f) < 1e-6f, "float32 round-trip");
    }
    {
        const std::vector<float> bad{0.f, std::numeric_limits<float>::quiet_NaN(), 0.f};
        const auto p = dir / "nan.wav";
        write_wav(p, 3, 1, sample_rate, 32, bad.data(), uint32_t(bad.size() * sizeof(float)));
        expect_throw([&] { read_wav(p.string()); }, "reject NaN float32 WAV");
    }
    {
        const std::vector<float> huge{0.f, 1e20f, 0.f};
        const auto p = dir / "huge.wav";
        write_wav(p, 3, 1, sample_rate, 32, huge.data(), uint32_t(huge.size() * sizeof(float)));
        expect_throw([&] { read_wav(p.string()); }, "reject out-of-range float32 WAV");
    }
    {
        const std::vector<int16_t> stereo{0, 0, 100, 100};
        const auto p = dir / "stereo.wav";
        write_wav(p, 1, 2, sample_rate, 16, stereo.data(), uint32_t(stereo.size() * sizeof(int16_t)));
        expect_throw([&] { read_wav(p.string()); }, "reject stereo WAV");
    }
    // The daemon reads any path a client names: an endless device must be refused, not read into memory.
    expect_throw([] { read_wav("/dev/zero"); }, "reject a device");
    expect_throw([&] { read_wav(dir.string()); }, "reject a directory");
    expect_throw([&] { read_wav((dir / "missing.wav").string()); }, "reject a missing file");
    {
        check(is_silent(std::vector<float>(sample_rate / 10, 0.5f)), "sub-0.15s counts as silent");
        check(is_silent(std::vector<float>(sample_rate, 0.f)), "zero buffer counts as silent");
        check(is_silent(std::vector<float>(sample_rate * 2, 0.005f)), "-46 dBFS room noise counts as silent");
        std::vector<float> sparse(sample_rate * 4, 0.004f);
        std::fill(sparse.begin() + sample_rate, sparse.begin() + sample_rate + sample_rate / 5, 0.05f);
        check(!is_silent(sparse), "short soft word inside quiet room tone is not silent");
        std::vector<float> speech(sample_rate * 2, 0.1f);
        check(!is_silent(speech), "active speech is not silent");
        check(!trailing_silence(speech, sample_rate / 2), "active speech has no trailing silence");
        std::fill(speech.end() - sample_rate / 2, speech.end(), 0.001f);
        check(trailing_silence(speech, sample_rate / 2), "quiet tail triggers trailing_silence");
    }

    std::filesystem::remove_all(dir);
    if (failures)
        return EXIT_FAILURE;
    std::puts("audio-test: all passed");
    return EXIT_SUCCESS;
}
