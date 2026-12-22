#pragma once
#include "core/realtime.hpp"
#include "core/types.hpp"

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace dictate {
// Mono 16 kHz PCM16 or float32 samples of a RIFF/WAVE file, in [-1, 1) for PCM16.
std::vector<float> read_wav(const std::string &path);

// Sanitizes samples[0..n) in place (NaN and +-Inf become 0; out-of-range finite values clamp to [-1, 1]).
void sanitize_samples_inplace(float *samples, size_t n) noexcept;

// Appends src[0..n) to `dst` as valid samples: NaN and +-Inf become 0 and finite values clamp to [-1, 1], so audio
// from a float capture path cannot carry a non-finite value into the detectors or the model.
void append_sanitized(std::vector<float> &dst, const float *src, size_t n);

// Mean square about the cell mean for one 10 ms cell samples[0, sample_rate / 100) (4-wide FP64 NEON).
double cell_variance_10ms(const float *samples) noexcept;

// True for a recording that cannot hold speech: shorter than 0.15 s or without 3 active 20 ms frames within 70 ms
// (>= -60 dBFS AC RMS above ~90 Hz). Clicks of up to 20 ms, 50/60 Hz hum and a DC offset of any level are silent.
// Given `floor_rms`, the level of the stationary noise of the room (see ambient_level), a frame must also be 1.8x
// (5 dB) louder than that noise: the recording then is silent when it holds nothing but the noise, at any level.
bool is_silent(const float *samples, size_t n, double floor_rms = 0.0);
bool is_silent(const std::vector<float> &samples);

// Active syllable-modulated speech bounds returned by find_speech_span().
struct SpeechSpan {
    bool found = false;
    size_t start = 0;
    size_t end = 0;
};

// Lightweight O(N) zero-alloc active-speech detector sharing is_silent()'s 10 ms cell grid and speech-band gate.
// Rejects stationary tones / steady fan hums whose envelope coefficient of variation is below 0.12 (Welford variance).
SpeechSpan find_speech_span(const float *samples, size_t n) noexcept;
// Marks out_voiced[t] = 1 for each encoder frame t in [0, n_frames) containing syllable-modulated active speech
// (sharing find_speech_span()'s 10 ms cell grid, speech-band gate, and CV >= 0.12 tone/hum rejection). Zero heap.
void fill_voiced_frames(const float *samples, size_t n, size_t frame_samples, uint8_t *out_voiced,
                        size_t n_frames) noexcept;

// The AC RMS of samples[0, n) if they are ambient: below -43 dBFS and either silent or steady (the energy of their
// 20 ms frames varies by less than half its mean, which holds for stationary noise and not for speech). nullopt for
// anything louder or syllable-modulated, and for a non-silent span of under 80 ms.
std::optional<double> ambient_level(const float *samples, size_t n);

// The level of the stationary noise under samples[0, n): the RMS of their quietest 60 ms (minimum statistics on
// is_silent()'s 10 ms grid, each cell about its own mean, so a DC offset adds nothing). Speech falls back to the
// noise of its room between words and in stop closures; a span without such a gap gives its quietest sound
// instead, which is at least the noise. 0 for a span under 60 ms.
double noise_floor(const float *samples, size_t n);
// The RMS of samples[0, n) on the same grid: their level whatever they hold, without a DC offset. 0 under 10 ms.
double ac_level(const float *samples, size_t n);
// ac_level() without the loudest 15% of the 10 ms cells (cells * 3 / 20 of them, from 7 cells on): the level of what
// goes on in samples[0, n), whatever short transients it holds. A burst of L ms touches at most ceil(L / 10) + 1
// cells, so one of up to 30 ms in 300 ms (4 cells dropped) or 120 ms in 900 ms (13 dropped), such as a cup set down
// in a cafe, adds nothing at any offset to the cells, where it would dominate a mean square. Sound that goes on
// keeps the cells that are not dropped: 100 ms of speech in 300 ms still read 0.48x its level (6 of 26 cells), 80 ms
// read 0.39x. Under 70 ms nothing is dropped. 0 under 10 ms; a cell with a non-finite sample counts as silent, as in
// ac_level() (cell_variance() clamps it to 0), which append_sanitized() keeps out of every capture path.
double trimmed_ac_level(const float *samples, size_t n);

// True when `samples` ends with `tail_samples` of pause: below -43 dBFS and either silent or steady ambient noise
// that is more than 5.5x quieter than the audio before it or within 1.5x (3.5 dB) of that audio's noise_floor().
// Quiet speech (>= -60 dBFS, syllable-modulated) is not a pause.
bool trailing_silence(const float *samples, size_t n, size_t tail_samples);
bool trailing_silence(const std::vector<float> &samples, size_t tail_samples);

// What a microphone delivers before it is speech input: a 2nd-order 80 Hz Butterworth high-pass (no DC offset, mains
// hum or breath puffs) whose first 20 ms fade in linearly (the start pop of an ADC or a Bluetooth link). One sample
// in, one out, clamped to [-1, 1]; O(1) state.
namespace detail {
struct HpfBiquadCoeffs {
    double b0, b1, b2, a1, a2;
};
constexpr double hpf_ct_abs(double x) noexcept DICTATE_NONBLOCKING { return x < 0.0 ? -x : x; }
constexpr double hpf_ct_cos(double x) noexcept DICTATE_NONBLOCKING {
    const double x2 = x * x;
    return 1.0 - x2 * (1.0 / 2.0 - x2 * (1.0 / 24.0 - x2 * (1.0 / 720.0 - x2 * (1.0 / 40320.0 - x2 / 3628800.0))));
}
constexpr double hpf_ct_sin(double x) noexcept DICTATE_NONBLOCKING {
    const double x2 = x * x;
    return x * (1.0 - x2 * (1.0 / 6.0 - x2 * (1.0 / 120.0 - x2 * (1.0 / 5040.0 - x2 * (1.0 / 362880.0 - x2 / 39916800.0)))));
}
constexpr double hpf_ct_sqrt(double v) noexcept DICTATE_NONBLOCKING {
    double x = v;
    for (int i = 0; i < 16; ++i)
        x = 0.5 * (x + v / x);
    return x;
}
constexpr HpfBiquadCoeffs make_hpf_80hz() noexcept DICTATE_NONBLOCKING {
    constexpr double pi = 3.14159265358979323846;
    constexpr double w0 = 2.0 * pi * 80.0 / double(sample_rate);
    constexpr double cos_w0 = hpf_ct_cos(w0);
    constexpr double alpha = hpf_ct_sin(w0) / hpf_ct_sqrt(2.0);
    constexpr double inv_a0 = 1.0 / (1.0 + alpha);
    constexpr double b0 = 0.5 * (1.0 + cos_w0) * inv_a0;
    return HpfBiquadCoeffs{b0, -(1.0 + cos_w0) * inv_a0, b0, -2.0 * cos_w0 * inv_a0, (1.0 - alpha) * inv_a0};
}
inline constexpr HpfBiquadCoeffs kHpf80HzCoeffs = make_hpf_80hz();
// Compile-time proof of 80 Hz Butterworth HPF: exact DC rejection, exact bilinear Nyquist unity gain, and Jury IIR stability.
static_assert(hpf_ct_abs(kHpf80HzCoeffs.b0 + kHpf80HzCoeffs.b1 + kHpf80HzCoeffs.b2) < 1e-15 &&
              hpf_ct_abs((kHpf80HzCoeffs.b0 - kHpf80HzCoeffs.b1 + kHpf80HzCoeffs.b2) /
                             (1.0 - kHpf80HzCoeffs.a1 + kHpf80HzCoeffs.a2) -
                         1.0) < 1e-14 &&
              hpf_ct_abs(kHpf80HzCoeffs.a2) < 1.0 &&
              (1.0 + kHpf80HzCoeffs.a1 + kHpf80HzCoeffs.a2) > 0.0 &&
              (1.0 - kHpf80HzCoeffs.a1 + kHpf80HzCoeffs.a2) > 0.0);
} // namespace detail

class HighPassFilter {
    double z1_ = 0.0, z2_ = 0.0;
    size_t seen_ = 0; // samples faded in so far, up to fade_in_samples

  public:
    using BiquadCoeffs = detail::HpfBiquadCoeffs;
    static constexpr size_t fade_in_samples = sample_rate / 50;
    static constexpr BiquadCoeffs coeffs_80hz = detail::kHpf80HzCoeffs;
    constexpr HighPassFilter() noexcept = default;
    constexpr HighPassFilter(double z1, double z2, size_t seen) noexcept DICTATE_NONBLOCKING
        : z1_(z1), z2_(z2), seen_(seen) {}
    float process(double x) noexcept DICTATE_NONBLOCKING;
    constexpr void reset() noexcept DICTATE_NONBLOCKING { *this = {}; }
    constexpr double z1() const noexcept DICTATE_NONBLOCKING { return z1_; }
    constexpr double z2() const noexcept DICTATE_NONBLOCKING { return z2_; }
    constexpr size_t seen() const noexcept DICTATE_NONBLOCKING { return seen_; }
};
} // namespace dictate
