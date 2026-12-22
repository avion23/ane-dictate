// Unit tests for src/cli/batch.{hpp,cpp} (plan_batch validation, error reporting, broken symlinks, hidden entries,
// collision detection, atomic run_batch output + cleanup on bad audio) and AudioFile on a real WAV fixture.
#include "cli/batch.hpp"
#include "platform/audio_file.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

using namespace dictate;
namespace fs = std::filesystem;

namespace {
int failures = 0;

void check(bool cond, const char *what) {
    if (cond)
        return;
    std::fprintf(stderr, "FAIL %s\n", what);
    ++failures;
}

template <typename F> std::string catch_error(F &&f) {
    try {
        f();
    } catch (const std::exception &e) {
        return e.what();
    }
    return {};
}

// Writes a minimal valid 16 kHz mono PCM16 WAV file containing a 0.25 s 440 Hz tone.
void write_test_wav(const fs::path &path) {
    constexpr uint32_t sr = 16000;
    constexpr uint32_t n = sr / 4;
    constexpr uint32_t data_bytes = n * sizeof(int16_t);
    constexpr uint32_t riff_size = 36 + data_bytes;
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    const auto put32 = [&](uint32_t v) {
        const char b[4] = {char(v & 0xff), char((v >> 8) & 0xff), char((v >> 16) & 0xff), char((v >> 24) & 0xff)};
        out.write(b, 4);
    };
    const auto put16 = [&](uint16_t v) {
        const char b[2] = {char(v & 0xff), char((v >> 8) & 0xff)};
        out.write(b, 2);
    };
    out.write("RIFF", 4);
    put32(riff_size);
    out.write("WAVEfmt ", 8);
    put32(16);
    put16(1);
    put16(1);
    put32(sr);
    put32(sr * 2);
    put16(2);
    put16(16);
    out.write("data", 4);
    put32(data_bytes);
    for (uint32_t i = 0; i < n; ++i) {
        const int16_t s = static_cast<int16_t>(12000.0 * std::sin(2.0 * M_PI * 440.0 * double(i) / double(sr)));
        put16(static_cast<uint16_t>(s));
    }
}

void write_f32_test_wav(const fs::path &path, const std::vector<float> &samples) {
    constexpr uint32_t sr = 16000;
    const uint32_t data_bytes = uint32_t(samples.size() * sizeof(float));
    const uint32_t riff_size = 36 + data_bytes;
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    const auto put32 = [&](uint32_t v) {
        const char b[4] = {char(v & 0xff), char((v >> 8) & 0xff), char((v >> 16) & 0xff), char((v >> 24) & 0xff)};
        out.write(b, 4);
    };
    const auto put16 = [&](uint16_t v) {
        const char b[2] = {char(v & 0xff), char((v >> 8) & 0xff)};
        out.write(b, 2);
    };
    out.write("RIFF", 4);
    put32(riff_size);
    out.write("WAVEfmt ", 8);
    put32(16);
    put16(3); // IEEE float
    put16(1);
    put32(sr);
    put32(sr * 4);
    put16(4);
    put16(32);
    out.write("data", 4);
    put32(data_bytes);
    out.write(reinterpret_cast<const char *>(samples.data()), std::streamsize(data_bytes));
}

class StubTranscriber final : public Transcriber {
  public:
    const char *encoder_device() const override { return "CPU"; }

  protected:
    std::string transcribe(const float *samples, size_t n, Language) override {
        if (!samples || n == 0)
            return "";
        return "hello world";
    }
};
} // namespace

int main() {
    char dir_tmpl[] = "/tmp/ane-dictate-batch-test.XXXXXX";
    const char *made = mkdtemp(dir_tmpl);
    if (!made)
        std::abort();
    const fs::path root(made);

    try {
        const fs::path in_dir = root / "in";
        fs::create_directories(in_dir / "sub");
        fs::create_directories(in_dir / ".hidden_dir");

        const fs::path wav1 = in_dir / "a.wav";
        const fs::path wav2 = in_dir / "sub" / "b.wav";
        const fs::path hidden_wav = in_dir / ".secret.wav";
        const fs::path hidden_sub_wav = in_dir / ".hidden_dir" / "c.wav";
        write_test_wav(wav1);
        write_test_wav(wav2);
        write_test_wav(hidden_wav);
        write_test_wav(hidden_sub_wav);
        // Broken symlink inside scanned directory must not crash plan_batch.
        std::error_code sym_ec;
        fs::create_symlink(in_dir / "missing_target.wav", in_dir / "broken_link.wav", sym_ec);

        // 1. AudioFile decodes real WAV cleanly with finite samples.
        {
            AudioFile af(wav1.string());
            check(af.estimated_samples() == 4000, "AudioFile estimates 4000 samples for 0.25 s 16 kHz WAV");
            std::vector<float> buf(5000);
            check(af.read(buf.data(), 0) == 0, "AudioFile::read with max=0 returns 0");
            const size_t got = af.read(buf.data(), buf.size());
            check(got == 4000, "AudioFile reads all 4000 samples");
            bool all_finite = true;
            for (size_t i = 0; i < got; ++i)
                all_finite = all_finite && std::isfinite(buf[i]);
            check(all_finite, "AudioFile samples are all finite");

            const fs::path f32_wav = in_dir / "overshoot_f32.wav";
            write_f32_test_wav(f32_wav, {2.25f, -1.75f, NAN, INFINITY, -INFINITY, 0.25f});
            AudioFile af32(f32_wav.string());
            std::vector<float> f32_buf(16, -9.f);
            const size_t got32 = af32.read(f32_buf.data(), f32_buf.size());
            check(got32 == 6 && f32_buf[0] == 1.f && f32_buf[1] == -1.f && f32_buf[2] == 0.f && f32_buf[3] == 0.f &&
                      f32_buf[4] == 0.f && f32_buf[5] == 0.25f,
                  "AudioFile clamps float32 overshoots to [-1, 1] and maps non-finite values to 0");
            fs::remove(f32_wav);
        }

        // 2. plan_batch directory scan skips hidden files/dirs and broken symlinks.
        {
            BatchOptions opts;
            opts.inputs = {in_dir.string()};
            opts.recursive = false;
            const auto flat = plan_batch(opts);
            check(flat.size() == 1 && flat[0].title == "a.wav",
                  "non-recursive scan finds only top-level visible a.wav (skips broken symlink & hidden)");

            opts.recursive = true;
            opts.output_dir = (root / "out").string();
            opts.format = TranscriptFormat::txt;
            const auto deep = plan_batch(opts);
            check(deep.size() == 2 && deep[0].title == "a.wav" && deep[1].title == "b.wav",
                  "recursive scan skips .hidden_dir and finds a.wav + sub/b.wav");
        }

        // 3. plan_batch fails fast when --output-dir is an existing regular file or --output is a directory.
        {
            const fs::path regular_file = root / "not_a_dir";
            {
                std::ofstream f(regular_file);
                f << "x\n";
            }
            BatchOptions opts;
            opts.inputs = {wav1.string()};
            opts.output_dir = regular_file.string();
            const auto err = catch_error([&] { (void)plan_batch(opts); });
            check(err.find("not a directory") != std::string::npos,
                  "plan_batch rejects --output-dir pointing to an existing regular file");

            BatchOptions opts2;
            opts2.inputs = {wav1.string()};
            opts2.output = in_dir.string();
            const auto err2 = catch_error([&] { (void)plan_batch(opts2); });
            check(err2.find("is a directory") != std::string::npos,
                  "plan_batch rejects --output pointing to an existing directory");
        }

        // 4. plan_batch distinguishes missing files from permission errors (when running non-root).
        {
            BatchOptions missing;
            missing.inputs = {(root / "nope.wav").string()};
            const auto err = catch_error([&] { (void)plan_batch(missing); });
            check(err.find("no such file or directory") != std::string::npos,
                  "plan_batch reports missing file accurately");

            if (geteuid() != 0) {
                const fs::path locked = root / "locked";
                fs::create_directories(locked);
                write_test_wav(locked / "x.wav");
                chmod(locked.c_str(), 0000);
                BatchOptions perm;
                perm.inputs = {(locked / "x.wav").string()};
                const auto perr = catch_error([&] { (void)plan_batch(perm); });
                chmod(locked.c_str(), 0700);
                check(!perr.empty() && perr.find("no such file or directory") == std::string::npos,
                      "plan_batch reports real OS permission error instead of 'no such file or directory'");
            }
        }

        // 5. plan_batch catches output replacing input and duplicate outputs.
        {
            BatchOptions overwrite;
            overwrite.inputs = {wav1.string()};
            overwrite.output = wav1.string();
            const auto err = catch_error([&] { (void)plan_batch(overwrite); });
            check(err.find("replace a recording") != std::string::npos,
                  "plan_batch prevents transcript overwriting input recording");

            const fs::path dup_dir = root / "dup";
            fs::create_directories(dup_dir);
            const fs::path wav_dup = dup_dir / "a.wav";
            write_test_wav(wav_dup);
            BatchOptions dup;
            dup.inputs = {wav1.string(), wav_dup.string()};
            dup.output_dir = (root / "dup_out").string();
            const auto derr = catch_error([&] { (void)plan_batch(dup); });
            check(derr.find("would be written there") != std::string::npos,
                  "plan_batch detects colliding output paths");
        }

        // 6. run_batch writes atomic output cleanly and leaves no .part file on success or failure.
        {
            const fs::path bad_wav = root / "corrupt.wav";
            {
                std::ofstream f(bad_wav);
                f << "garbage\n";
            }
            BatchOptions opts;
            opts.inputs = {bad_wav.string(), wav1.string()};
            opts.output_dir = (root / "run_out").string();
            opts.format = TranscriptFormat::txt;
            opts.quiet = true;
            const auto jobs = plan_batch(opts);
            StubTranscriber stub;
            const int rc = run_batch(opts, jobs, stub);
            check(rc == 1, "run_batch returns 1 when one recording is corrupt");
            check(fs::is_regular_file(root / "run_out" / "a.txt"),
                  "run_batch still writes valid recording's transcript");
            check(!fs::exists(root / "run_out" / "a.txt.part"), "run_batch removes .part after atomic rename");
            check(!fs::exists(root / "run_out" / "corrupt.txt") && !fs::exists(root / "run_out" / "corrupt.txt.part"),
                  "run_batch leaves neither final nor .part file for corrupt recording");
        }
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FAIL unexpected exception: %s\n", e.what());
        ++failures;
    }

    std::error_code ec;
    fs::remove_all(root, ec);

    if (failures)
        return EXIT_FAILURE;
    std::puts("batch-test: all passed");
    return EXIT_SUCCESS;
}
