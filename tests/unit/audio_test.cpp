// Checks WAV decoding, bounds/NaN rejection, silence detection, and trailing-silence pause detection.
#include "core/audio_io.hpp"
#include "core/sample_window.hpp"

#include <algorithm>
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

        // Real AC waveforms: DC + a -63 dBFS 120 Hz bed + 12.5 ms click must stay silent; -33 dBFS quiet speech after
        // -14 dBFS must NOT look silent.
        std::vector<float> click_dc(sample_rate * 2, 0.018f);
        for (size_t i = 0; i < click_dc.size(); ++i)
            click_dc[i] += 0.001f * std::sin(2.f * 3.1415926f * 120.f * float(i) / float(sample_rate));
        for (size_t i = 0; i < 200; ++i)
            click_dc[sample_rate + i] += 0.08f * std::sin(2.f * 3.1415926f * 1800.f * float(i) / float(sample_rate));
        check(is_silent(click_dc), "DC offset + 12.5 ms click counts as silent");

        std::vector<float> dropoff(sample_rate * 2, 0.f);
        for (size_t i = 0; i < sample_rate; ++i)
            dropoff[i] = 0.25f * std::sin(2.f * 3.1415926f * 650.f * float(i) / float(sample_rate));
        for (size_t i = sample_rate; i < dropoff.size(); ++i)
            dropoff[i] = 0.030f * std::sin(2.f * 3.1415926f * 750.f * float(i) / float(sample_rate));
        check(!trailing_silence(dropoff, sample_rate / 2), "quiet -33 dBFS speech after loud speech is not silence");

        auto tone = [](size_t len, float amp, float hz) {
            std::vector<float> v(len);
            for (size_t i = 0; i < len; ++i)
                v[i] = amp * std::sin(2.f * 3.1415926f * hz * float(i) / float(sample_rate));
            return v;
        };
        check(!is_silent(tone(sample_rate * 2, 0.006f, 500.f)), "-47 dBFS 500 Hz vowel is detected as speech");
        check(!is_silent(tone(sample_rate * 2, 0.006f, 130.f)), "-47 dBFS 130 Hz fundamental is detected as speech");
        check(is_silent(tone(sample_rate * 2, 0.010f, 50.f)), "-43 dBFS 50 Hz mains hum counts as silent");
        check(is_silent(tone(sample_rate * 2, 0.010f, 60.f)), "-43 dBFS 60 Hz mains hum counts as silent");

        // Steady -47 dBFS ambient fan noise for 1.2 s after 2.0 s of -26 dBFS speech triggers trailing_silence.
        std::vector<float> fan_pause(sample_rate * 32 / 10, 0.f);
        for (size_t i = 0; i < fan_pause.size(); ++i) {
            const float fan = 0.0040f * std::sin(2.f * 3.1415926f * 240.f * float(i) / float(sample_rate)) +
                              0.0045f * std::sin(2.f * 3.1415926f * 520.f * float(i) / float(sample_rate));
            const float voice =
                i < sample_rate * 2 ? 0.07f * std::sin(2.f * 3.1415926f * 400.f * float(i) / float(sample_rate)) : 0.f;
            fan_pause[i] = fan + voice;
        }
        check(trailing_silence(fan_pause, sample_rate * 12 / 10),
              "steady -47 dBFS ambient noise after louder speech triggers trailing_silence");

        // The -60 dBFS gate. Deterministic uniform white noise of a given RMS:
        uint32_t seed = 12345;
        const auto noise = [&seed](size_t len, float rms) {
            std::vector<float> v(len);
            for (float &x : v) {
                seed = seed * 1664525u + 1013904223u;
                x = rms * 1.7320508f * (float(seed >> 8) / 8388608.f - 1.f); // uniform in [-sqrt(3) rms, sqrt(3) rms)
            }
            return v;
        };
        const auto rms_of = [](const std::vector<float> &v) {
            double sq = 0.0;
            for (const float x : v)
                sq += double(x) * x;
            return std::sqrt(sq / double(v.size()));
        };
        // Voiced speech as a laptop microphone hears a soft speaker: a 140 Hz pitch with 8 harmonics in 4 Hz
        // syllables, scaled to -55 dBFS RMS (0.00178), which puts its peak near 0.01.
        const auto soft_speech = [&](size_t len) {
            std::vector<float> v(len);
            for (size_t i = 0; i < len; ++i) {
                const float time = float(i) / float(sample_rate);
                float x = 0.f;
                for (int k = 1; k <= 8; ++k)
                    x += std::cos(2.f * 3.1415926f * 140.f * float(k) * time) / float(k);
                v[i] = x * (0.5f - 0.5f * std::cos(2.f * 3.1415926f * 4.f * time));
            }
            const float gain = 0.00178f / float(rms_of(v));
            for (float &x : v)
                x *= gain;
            return v;
        };
        const auto quiet = soft_speech(sample_rate * 2);
        float quiet_peak = 0.f;
        for (const float x : quiet)
            quiet_peak = std::max(quiet_peak, std::fabs(x));
        check(std::fabs(rms_of(quiet) - 0.00178) < 1e-5 && quiet_peak > 0.007f && quiet_peak < 0.014f,
              "soft speech fixture: -55 dBFS RMS, peak ~0.01");
        check(!is_silent(quiet), "-55 dBFS voiced speech is detected as speech");
        check(!is_silent(quiet.data(), sample_rate * 3 / 10), "one -55 dBFS syllable is detected as speech");
        check(!trailing_silence(quiet, sample_rate * 9 / 10), "-55 dBFS speech on its own has no trailing silence");

        const auto floor_noise = noise(sample_rate * 2, 0.00056f);
        check(is_silent(floor_noise), "-65 dBFS noise counts as silent");
        check(!is_silent(noise(sample_rate * 2, 0.0018f)), "-55 dBFS broadband noise is above the gate");

        // A click of up to 20 ms fills at most two frames wherever it falls on the 10 ms grid; 50 ms always fills 3.
        const auto burst_silent = [&](size_t burst, size_t shift) {
            auto v = floor_noise;
            for (size_t i = 0; i < burst; ++i)
                v[sample_rate + shift + i] += 0.08f * std::sin(2.f * 3.1415926f * 1800.f * float(i) / float(sample_rate));
            return is_silent(v);
        };
        bool clicks_silent = true, bursts_heard = true;
        for (const size_t shift : {size_t(0), size_t(1), size_t(40), size_t(80), size_t(120), size_t(159)}) {
            clicks_silent = clicks_silent && burst_silent(sample_rate * 15 / 1000, shift) &&
                            burst_silent(sample_rate * 20 / 1000, shift);
            bursts_heard = bursts_heard && !burst_silent(sample_rate * 50 / 1000, shift);
        }
        check(clicks_silent, "15 ms and 20 ms clicks count as silent at any grid phase");
        check(bursts_heard, "a 50 ms burst is heard at any grid phase");

        // Pops and thumps are one-sided: they shift the mean of the whole buffer, which must not make the rest of it
        // look loud. A rectangular pulse, a half-sine thump and a decaying pop of 10 and 20 ms in 1 s of floor noise.
        bool pops_silent = true;
        for (const size_t len : {size_t(sample_rate / 100), size_t(sample_rate / 50)})
            for (int shape = 0; shape < 3; ++shape)
                for (const size_t shift : {size_t(0), size_t(1), size_t(40), size_t(80), size_t(120), size_t(159)}) {
                    auto v = noise(sample_rate, 0.0001f);
                    for (size_t i = 0; i < len; ++i) {
                        const float u = float(i) / float(len);
                        v[sample_rate / 2 + shift + i] +=
                            shape == 0 ? 0.5f : shape == 1 ? 0.8f * std::sin(3.1415926f * u) : 0.8f * std::exp(-8.f * u);
                    }
                    pops_silent = pops_silent && is_silent(v);
                }
        check(pops_silent, "one-sided pops of up to 20 ms count as silent at any grid phase");
        // A DC offset far above the gate changes nothing either way.
        auto biased = floor_noise, biased_speech = quiet;
        for (float &x : biased)
            x += 0.2f;
        for (float &x : biased_speech)
            x += 0.2f;
        check(is_silent(biased) && !is_silent(biased_speech), "a DC offset neither opens nor closes the gate");

        // Mains hum fails the ~90 Hz crossover at every level, alone or on a noise floor.
        bool hum_silent = true;
        for (const float hz : {50.f, 60.f})
            for (const float amp : {0.002f, 0.010f, 0.2f, 0.9f}) {
                hum_silent = hum_silent && is_silent(tone(sample_rate * 2, amp, hz)) &&
                             is_silent(tone(sample_rate * 2 + 1234, amp, hz));
            }
        check(hum_silent, "50/60 Hz hum counts as silent from -57 to -4 dBFS");

        // After 2 s of -22 dBFS speech: soft speech going on is not a pause, a steady broadband fan at -47 dBFS is,
        // although the fan is the louder of the two.
        const auto after_loud = [&](const std::vector<float> &tail) {
            auto v = tone(sample_rate * 2, 0.113f, 400.f);
            v.insert(v.end(), tail.begin(), tail.end());
            return v;
        };
        for (const size_t pause : {size_t(sample_rate * 6 / 10), size_t(sample_rate * 9 / 10)}) {
            check(!trailing_silence(after_loud(soft_speech(sample_rate * 12 / 10)), pause),
                  "-55 dBFS speech after louder speech is not a pause");
            check(trailing_silence(after_loud(noise(sample_rate * 12 / 10, 0.0045f)), pause),
                  "-47 dBFS fan noise after louder speech is a pause");
            check(trailing_silence(after_loud(noise(sample_rate * 12 / 10, 0.00056f)), pause),
                  "-65 dBFS noise after speech is a pause");
        }
        // The level the audio fell back to in its gaps tells a pause too, with no 15 dB of speech above the room: a
        // fan that goes on as it was is one, and so is the room after speech only 9 dB above it. Speech that goes on
        // softly there is not, and neither is a fan that has become 6 dB louder than the room was.
        check(trailing_silence(noise(sample_rate * 3, 0.0045f), sample_rate * 9 / 10),
              "a fan that goes on at the level it had is a pause");
        const float room = 0.00316f; // -50 dBFS
        auto near_speech = noise(sample_rate * 4, room);
        for (size_t i = sample_rate / 2; i < sample_rate * 2; ++i) { // -41 dBFS RMS in 4 Hz syllables
            const float time = float(i) / float(sample_rate);
            near_speech[i] += 0.029f * std::sin(2.f * 3.1415926f * 300.f * time) *
                              (0.5f - 0.5f * std::cos(2.f * 3.1415926f * 4.f * time));
        }
        const double floor = noise_floor(near_speech.data(), sample_rate * 2);
        check(floor > 0.8 * room && floor < 1.05 * room, "noise_floor finds the room under speech");
        check(std::fabs(ac_level(near_speech.data() + sample_rate * 2, sample_rate) - room) < 0.03 * room,
              "ac_level measures the room");
        check(noise_floor(near_speech.data(), sample_rate / 20) == 0.0 && noise_floor(nullptr, 0) == 0.0 &&
                      ac_level(nullptr, 0) == 0.0,
              "under 60 ms there is no noise floor");
        for (const size_t pause : {size_t(sample_rate * 45 / 100), size_t(sample_rate * 9 / 10)})
            check(trailing_silence(near_speech, pause), "the room after speech 9 dB above it is a pause");
        check(!trailing_silence(near_speech.data(), sample_rate * 2, sample_rate * 45 / 100),
              "speech 9 dB above the room is not a pause");
        auto soft_on = near_speech;
        const auto soft_tail = soft_speech(sample_rate * 2);
        for (size_t i = 0; i < soft_tail.size(); ++i)
            soft_on[sample_rate * 2 + i] += 2.f * soft_tail[i]; // -49 dBFS: as loud as the room, in syllables
        check(!trailing_silence(soft_on, sample_rate * 9 / 10), "soft speech going on in the room is not a pause");
        auto louder = near_speech;
        const auto swell = noise(sample_rate * 2, 1.73f * room); // the room and this: 2x the room
        for (size_t i = 0; i < swell.size(); ++i)
            louder[sample_rate * 2 + i] += swell[i];
        check(!trailing_silence(louder, sample_rate * 9 / 10), "a fan 6 dB louder than the room was is not a pause");
    }

    {
        // One non-finite sample from a float capture path poisons the DC estimate, so the whole window reads as
        // silent for as long as it stays inside; append_sanitized keeps it out.
        std::vector<float> raw(sample_rate * 2);
        for (size_t i = 0; i < raw.size(); ++i)
            raw[i] = 0.1f * std::sin(2.f * 3.1415926f * 700.f * float(i) / float(sample_rate));
        raw[100] = std::numeric_limits<float>::quiet_NaN();
        raw[200] = std::numeric_limits<float>::infinity();
        raw[300] = -std::numeric_limits<float>::infinity();
        raw[400] = 3.f;
        raw[500] = -3.f;
        check(is_silent(raw), "a NaN sample hides speech from the detector");
        std::vector<float> clean{0.25f};
        append_sanitized(clean, raw.data(), raw.size());
        check(clean.size() == raw.size() + 1 && clean[0] == 0.25f, "append_sanitized appends");
        bool finite = true;
        for (const float x : clean)
            finite = finite && std::isfinite(x) && std::fabs(x) <= 1.f;
        check(finite, "append_sanitized leaves only finite samples in [-1, 1]");
        check(clean[101] == 0.f && clean[201] == 1.f && clean[301] == -1.f && clean[401] == 1.f && clean[501] == -1.f,
              "append_sanitized maps NaN to 0 and clamps the rest");
        check(clean[51] == raw[50], "append_sanitized keeps valid samples bit-exact");
        check(!is_silent(clean), "sanitized speech is detected again");
        append_sanitized(clean, nullptr, 0);
        check(clean.size() == raw.size() + 1, "append_sanitized of nothing");
    }

    {
        // The value of a sample names its absolute index, so any misaddressed read shows.
        const auto value = [](size_t abs) { return float(abs % 60000); };
        const auto feed = [&](SampleWindow &w, size_t n) {
            const size_t first = w.end(), keep = w.accept(n);
            for (size_t i = 0; i < keep; ++i)
                w.push(value(first + i));
            return keep;
        };
        constexpr size_t tick = sample_rate / 5, block = sample_rate / 25;

        // Bounded (socket START/STOP): everything is kept up to max_record_samples, nothing is ever discarded.
        SampleWindow bounded;
        bounded.reset(false);
        check(feed(bounded, max_record_samples - 10) == max_record_samples - 10, "bounded window accepts up to the limit");
        check(feed(bounded, 100) == 10 && feed(bounded, 100) == 0, "bounded window drops audio past the limit");
        bounded.discard_before(max_record_samples);
        check(bounded.held() == max_record_samples, "bounded window ignores discard_before");
        const auto all = bounded.take_from(0);
        check(all.size() == max_record_samples && all[12345] == value(12345) && bounded.held() == 0,
              "bounded window returns the whole recording");

        // Unlimited (live dictation): 20 minutes through a reader that keeps a 22 s window, well past the old
        // 5 minute stop, with memory staying at the 64 s reserve.
        SampleWindow live;
        live.reset(true);
        check(live.capacity() >= SampleWindow::unlimited_reserve && live.capacity() < max_record_samples / 2,
              "unlimited window reserves 64 s, not 5 minutes");
        const size_t reserved = live.capacity();
        constexpr size_t total = 20 * 60 * sample_rate, window = 22 * sample_rate;
        size_t offset = 0, worst_held = 0;
        bool exact = true;
        while (live.end() < total) {
            for (size_t fed = 0; fed < tick; fed += block)
                exact = exact && feed(live, block) == block;
            offset = live.end() > window ? live.end() - window : 0;
            const auto snap = live.snapshot(offset);
            exact = exact && snap.size() == live.end() - offset && snap.front() == value(offset) &&
                    snap.back() == value(live.end() - 1);
            live.discard_before(offset);
            worst_held = std::max(worst_held, live.held());
        }
        check(exact, "unlimited window addresses samples by absolute index across discards");
        check(live.end() == total, "unlimited window never drops audio");
        check(worst_held <= window + SampleWindow::discard_step + tick, "unlimited window holds window + one step");
        check(live.capacity() == reserved, "unlimited window never reallocates while its reader keeps up");

        // Below one step nothing moves; an index before the oldest held sample clamps to it.
        const size_t before = live.held();
        live.discard_before(live.end() - live.held() + SampleWindow::discard_step - 1);
        check(live.held() == before, "discard_before waits for a full step");
        const size_t oldest = live.end() - live.held();
        check(live.snapshot(0).size() == live.held() && live.snapshot(0).front() == value(oldest),
              "snapshot before the oldest held sample clamps");
        check(live.snapshot(live.end()).empty() && live.snapshot(live.end() + 5).empty(), "snapshot past the end is empty");
        const auto tail = live.take_from(total - 100);
        check(tail.size() == 100 && tail.front() == value(total - 100) && live.held() == 0, "take_from by absolute index");

        // A reader that stalls: the window grows instead of losing audio, and discarding past the end empties it.
        SampleWindow stalled;
        stalled.reset(true);
        check(feed(stalled, 100 * sample_rate) == 100 * sample_rate && stalled.held() == 100 * sample_rate,
              "unlimited window grows past its reserve rather than drop audio");
        stalled.discard_before(stalled.end() + 1000);
        check(stalled.held() == 0 && stalled.end() == 100 * sample_rate, "discard_before past the end");
        check(feed(stalled, 3) == 3 && stalled.snapshot(100 * sample_rate).front() == value(100 * sample_rate),
              "window continues at the right index after a full discard");
        check(stalled.base() == 100 * sample_rate && bounded.base() == 0, "base is the oldest absolute index held");

        // Unlimited with a cap on what is unread: the reserve is the cap when that is smaller, a stalled reader makes
        // it saturate instead of grow, and what the reader releases is room again.
        constexpr size_t cap = 10 * sample_rate;
        SampleWindow capped;
        capped.reset(true, cap);
        check(capped.capacity() >= cap && capped.capacity() < SampleWindow::unlimited_reserve,
              "capped window reserves its cap, not 64 s");
        const size_t cap_reserved = capped.capacity();
        check(feed(capped, cap - 10) == cap - 10 && feed(capped, 100) == 10 && feed(capped, 100) == 0 &&
                  capped.accept(0) == 0,
              "capped window saturates at max_unread");
        check(capped.held() == cap && capped.end() == cap && capped.capacity() == cap_reserved,
              "capped window never grows past max_unread");
        capped.discard_before(cap - sample_rate);
        check(capped.held() == sample_rate && capped.base() == cap - sample_rate &&
                  capped.snapshot(0).front() == value(cap - sample_rate),
              "capped window compacts on discard_before");
        check(feed(capped, 2 * cap) == cap - sample_rate && capped.held() == cap && capped.end() == 2 * cap - sample_rate &&
                  capped.snapshot(capped.end() - 1).front() == value(2 * cap - sample_rate - 1) &&
                  capped.capacity() == cap_reserved,
              "discarded samples are room again, at continuing absolute indices");

        // A cap above the 64 s reserve: the window grows up to it, exactly, and no further.
        constexpr size_t wide = 70 * sample_rate;
        SampleWindow growing;
        growing.reset(true, wide);
        check(growing.capacity() >= SampleWindow::unlimited_reserve && growing.capacity() < wide,
              "a cap above the reserve starts at the reserve");
        check(feed(growing, wide + 5) == wide && growing.held() == wide && growing.capacity() == wide &&
                  feed(growing, 1) == 0,
              "growth stops at max_unread");

        // The cap belongs to unlimited windows: a bounded one keeps its own limit, and 0 means no cap.
        SampleWindow plain;
        plain.reset(false, 100);
        check(feed(plain, 1000) == 1000, "max_unread does not bound a bounded window");
        plain.reset(true, 0);
        check(plain.held() == 0 && plain.base() == 0 && feed(plain, 70 * sample_rate) == 70 * sample_rate,
              "max_unread 0 leaves an unlimited window unbounded");

        // append_sanitized: accept() and the sanitizing append in one step, for all three kinds of window.
        const float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
        const float raw[] = {0.25f, nan, 2.f, -3.f, inf, -inf, -0.5f};
        constexpr size_t raw_n = sizeof raw / sizeof raw[0];
        const auto sanitized = [](const float *p, size_t n) {
            const float want[] = {0.25f, 0.f, 1.f, -1.f, 1.f, -1.f, -0.5f};
            return std::equal(p, p + n, want);
        };
        for (const bool unlimited : {false, true}) {
            SampleWindow w;
            w.reset(unlimited);
            size_t kept = 99;
            const float *first = w.append_sanitized(raw, raw_n, kept);
            check(kept == raw_n && w.held() == raw_n && sanitized(first, kept), "append_sanitized appends clean samples");
            const float *second = w.append_sanitized(raw, 3, kept);
            check(kept == 3 && w.end() == raw_n + 3 && second == first + raw_n && sanitized(second, kept) &&
                      w.snapshot(raw_n) == std::vector<float>(second, second + kept),
                  "append_sanitized returns the slice it appended");
            (void)w.append_sanitized(nullptr, 0, kept);
            check(kept == 0 && w.held() == raw_n + 3, "append_sanitized of nothing");
        }
        SampleWindow tight;
        tight.reset(true, raw_n + 2);
        size_t kept = 0;
        (void)tight.append_sanitized(raw, raw_n, kept);
        const float *clipped = tight.append_sanitized(raw, raw_n, kept);
        check(kept == 2 && tight.held() == raw_n + 2 && clipped[0] == 0.25f && clipped[1] == 0.f,
              "append_sanitized keeps what the cap leaves room for");
        (void)tight.append_sanitized(raw, raw_n, kept);
        check(kept == 0 && tight.held() == raw_n + 2, "append_sanitized on a full window appends nothing");
        SampleWindow full;
        full.reset(false);
        check(feed(full, max_record_samples - 4) == max_record_samples - 4, "bounded window filled to 4 short");
        const float *last = full.append_sanitized(raw, raw_n, kept);
        check(kept == 4 && full.held() == max_record_samples && sanitized(last, kept),
              "append_sanitized stops at max_record_samples");
    }

    {
        // The noise floor of a pause: ambient_level() measures it, and is_silent() given that floor hears nothing in
        // the same noise but still hears whatever is 5 dB above it.
        uint32_t seed = 4321;
        const auto noise = [&seed](size_t len, float rms) {
            std::vector<float> v(len);
            for (auto &x : v) {
                seed = seed * 1664525u + 1013904223u;
                x = rms * 1.7320508f * (float(seed >> 8) / 8388608.f - 1.f);
            }
            return v;
        };
        const float fan_rms = 0.00316f; // -50 dBFS
        const auto fan = noise(sample_rate, fan_rms);
        check(!is_silent(fan), "-50 dBFS fan noise is above the -60 dBFS gate");
        const auto level = ambient_level(fan.data(), fan.size());
        check(level && std::fabs(*level - fan_rms) < 0.05 * fan_rms, "ambient_level measures the fan");
        check(is_silent(fan.data(), fan.size(), *level), "the fan is silent against its own floor");
        check(is_silent(noise(sample_rate, 1.5f * fan_rms).data(), sample_rate, *level), "3.5 dB above the floor is still the room");
        check(!is_silent(noise(sample_rate, 2.f * fan_rms).data(), sample_rate, *level), "6 dB above the floor is an onset");
        auto onset = fan;
        for (size_t i = sample_rate / 2; i < sample_rate / 2 + sample_rate / 10; ++i)
            onset[i] += 0.02f * std::sin(2.f * 3.1415926f * 300.f * float(i) / float(sample_rate));
        check(!is_silent(onset.data(), onset.size(), *level), "100 ms of -37 dBFS voice in the fan is an onset");
        check(!ambient_level(onset.data(), onset.size()), "a span with an onset is not ambient");
        auto click = fan;
        for (size_t i = sample_rate / 2; i < sample_rate / 2 + 160; ++i)
            click[i] += 0.2f;
        check(is_silent(click.data(), click.size(), *level), "a 10 ms click in the fan is no onset");
        const std::vector<float> zeros(sample_rate, 0.f);
        const auto none = ambient_level(zeros.data(), zeros.size());
        check(none && *none == 0.0, "digital silence is ambient at level 0");
        check(is_silent(zeros.data(), zeros.size(), 0.0) && !is_silent(fan.data(), fan.size(), 0.0),
              "a floor of 0 leaves the -60 dBFS gate");
        check(!ambient_level(noise(sample_rate, 0.01f).data(), sample_rate), "-40 dBFS is too loud to be ambient");
        check(!ambient_level(nullptr, 0), "no samples are not ambient");
    }

    {
        // HighPassFilter: the microphone conditioning of every front end. DC is removed, speech passes, the first
        // 20 ms fade in, and reset() starts over.
        HighPassFilter hpf;
        check(hpf.process(1.0) == 0.f, "HighPassFilter starts at gain 0");
        float peak = 0.f;
        for (size_t i = 1; i < sample_rate; ++i) {
            const float y = hpf.process(0.5);
            if (i >= sample_rate / 2)
                peak = std::max(peak, std::fabs(y));
        }
        check(peak < 1e-4f, "HighPassFilter removes a DC offset");
        const auto gain_at = [](double hz) {
            HighPassFilter f;
            double in = 0.0, out = 0.0;
            for (size_t i = 0; i < sample_rate; ++i) {
                const double x = 0.5 * std::sin(2.0 * 3.14159265358979 * hz * double(i) / double(sample_rate));
                const double y = double(f.process(x));
                if (i >= sample_rate / 2) {
                    in += x * x;
                    out += y * y;
                }
            }
            return std::sqrt(out / in);
        };
        check(std::fabs(gain_at(80.0) - std::sqrt(0.5)) < 0.01, "HighPassFilter is 3 dB down at 80 Hz");
        check(gain_at(50.0) < 0.4 && gain_at(20.0) < 0.07, "HighPassFilter cuts mains hum and rumble");
        check(std::fabs(gain_at(300.0) - 1.0) < 0.01 && std::fabs(gain_at(3000.0) - 1.0) < 0.001, "HighPassFilter passes speech");
        HighPassFilter ramp;
        std::vector<float> first;
        for (size_t i = 0; i < 2 * HighPassFilter::fade_in_samples; ++i)
            first.push_back(ramp.process(i % 2 ? 0.5 : -0.5)); // 8 kHz: passes unchanged, so the output is the gain
        check(first[0] == 0.f && std::fabs(std::fabs(first[HighPassFilter::fade_in_samples / 2]) - 0.25f) < 0.01f &&
                  std::fabs(std::fabs(first[HighPassFilter::fade_in_samples]) - 0.5f) < 0.01f,
              "HighPassFilter fades in linearly over 20 ms");
        check(ramp.process(1e9) == 1.f && ramp.process(-1e9) == -1.f, "HighPassFilter clamps to [-1, 1]");
        ramp.reset();
        check(ramp.process(1.0) == 0.f, "HighPassFilter::reset starts over");
    }

    std::filesystem::remove_all(dir);
    if (failures)
        return EXIT_FAILURE;
    std::puts("audio-test: all passed");
    return EXIT_SUCCESS;
}
