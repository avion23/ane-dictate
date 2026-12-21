#include "core/stream_internal.hpp"

#include "core/audio_io.hpp"

#include <algorithm>
#include <arm_neon.h>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

namespace dictate {

namespace stream_detail {

// True when at least half of samples[0, n)'s 10 ms cells sit below 2x ambient_ceiling_rms (-37 dBFS),
// separating intermittent open-mic transients (keyboard clacking over a quiet room floor) from sustained
// speech-level audio whose early prefix temporarily decoded to zero tokens.
bool sparse_wordless_noise(const float *samples, size_t n) {
    constexpr size_t cell = stream_rate / 100; // 10 ms (160 samples)
    constexpr double quiet_var = (2.0 * audio::ambient_ceiling_rms) * (2.0 * audio::ambient_ceiling_rms);
    const size_t cells = samples ? n / cell : 0;
    if (cells == 0)
        return true;
    size_t quiet = 0;
    for (size_t c = 0; c < cells; ++c) {
        if (cell_variance_10ms(samples + c * cell) < quiet_var)
            ++quiet;
    }
    return quiet * 2 >= cells;
}


// Leading ADC warmup mute / ±LSB dither offset in samples, plus the 20 ms HighPassFilter linear ramp following it.
// Skips leading 10 ms cells below -72 dBFS (0.25x speech_gate_rms: safely above 16-bit ±3 LSB dither ~1e-4 and safely
// below -66 dBFS clean studio floors) so CoreAudio startup warmup never poisons noise_floor() / env_floor_rms_.
size_t leading_mute_offset(const float *window, size_t n) {
    constexpr size_t cell = stream_rate / 100; // 10 ms (160 samples)
    constexpr double mute_rms = 0.25 * audio::speech_gate_rms; // 2.5e-4 (-72 dBFS)
    constexpr double mute_var = mute_rms * mute_rms;
    if (!window || n == 0)
        return 0;
    size_t lead = 0;
    while (lead + cell <= n) {
        if (cell_variance_10ms(window + lead) >= mute_var)
            break;
        lead += cell;
    }
    if (lead == 0) {
        while (lead < n && std::fabs(window[lead]) < 1e-6f)
            ++lead;
    }
    if (lead > 0 && lead < n)
        lead = std::min(n, lead + HighPassFilter::fade_in_samples);
    return lead;
}


size_t first_voiced_sample(const float *window, size_t n) { return voiced_span(window, n).first; }

// Repairs physically impossible frame-0 attention-sink collapses where >= 2 leading words all claim start_sample == 0
// (e.g. Cohere L2 cross-attention pinning prefix words to [0.00, 0.04 s]), spreading that prefix proportionally across
// [voiced.first, next_word_start] (or [voiced.first, voiced.last] on full collapse, falling back to window_len only
// when acoustic speech-over-noise separation is unavailable). Idempotent; leaves untimed (end_sample == 0) and
// well-formed transcripts untouched.
void repair_collapsed_timestamps(std::vector<Word> &timed, const VoicedSpan &voiced, size_t window_len) {
    if (timed.empty() || window_len == 0)
        return;
    constexpr size_t min_word_span = stream_rate / 25; // 40 ms
    if (timed.size() == 1) {
        if (timed[0].start_sample == 0 && timed[0].end_sample > 0) {
            const size_t hi = voiced.last > 0 ? std::min(window_len, voiced.last) : window_len;
            const size_t lo = voiced.first;
            if (lo > 0 && lo < hi) {
                const size_t orig_end = timed[0].end_sample;
                timed[0].start_sample = lo;
                if (orig_end <= lo) {
                    timed[0].end_sample = std::min(hi, lo + orig_end);
                } else {
                    const size_t cap = std::min(window_len, hi + min_word_span);
                    timed[0].end_sample = std::max(std::min(window_len, lo + min_word_span), std::min(orig_end, cap));
                }
            }
        }
        return;
    }
    if (timed[0].end_sample == 0 || timed[0].start_sample != 0 || timed[1].start_sample != 0)
        return;
    size_t p = 1;
    while (p + 1 < timed.size() && timed[p + 1].start_sample == 0)
        ++p;
    const size_t hi = [&]() -> size_t {
        if (p + 1 < timed.size())
            return std::min(window_len, timed[p + 1].start_sample);
        if (voiced.last > 0)
            return std::min(window_len, voiced.last);
        return window_len;
    }();
    if (hi == 0)
        return;
    size_t lo = voiced.first;
    if (lo >= hi || hi - lo < (p + 1) * min_word_span)
        lo = 0;
    size_t chars = 0;
    for (size_t i = 0; i <= p; ++i)
        chars += timed[i].text.size() + 1;
    size_t seen = 0;
    const size_t span = hi - lo;
    for (size_t i = 0; i <= p; ++i) {
        timed[i].start_sample = lo + span * seen / chars;
        seen += timed[i].text.size() + 1;
        timed[i].end_sample = std::max(timed[i].start_sample, lo + span * seen / chars);
    }
}

namespace {
struct VoicedWindowStats {
    VoicedSpan span{};
    size_t lead = 0;
    size_t cells = 0;
    double last_min_var = -1.0;
};

// Single-pass 10 ms cell variance + Martin minimum-statistics VoicedSpan computation, populating caller scratch so
// clamp_and_repair_timestamps() reuses the exact cell variances for extend_contiguous_word_end() without a second scan.
VoicedWindowStats compute_voiced_window_stats(const float *window, size_t n, std::array<double, 1024> &stack_vars,
                                              std::vector<double> &heap_vars, const double *&out_vars) {
    constexpr size_t cell = stream_rate / 100; // 10 ms (160 samples)
    constexpr size_t run = 6;                  // 60 ms min/max RMS statistics window
    constexpr double min_stat_bias = 1.10;     // +0.8 dB Martin minimum-statistics bias correction
    out_vars = nullptr;
    if (!window || n < 2 * cell)
        return {};
    const size_t lead = leading_mute_offset(window, n);
    if (lead + 2 * cell > n)
        return {};
    const size_t cells = (n - lead) / cell;
    double *vars = stack_vars.data();
    if (cells > stack_vars.size()) {
        heap_vars.resize(cells);
        vars = heap_vars.data();
    }
    double ring[run] = {};
    double run_sum = 0.0, total = 0.0;
    double min_run = std::numeric_limits<double>::infinity();
    double max_run = 0.0;
    for (size_t c = 0; c < cells; ++c) {
        const double var = cell_variance_10ms(window + lead + c * cell);
        vars[c] = var;
        total += var;
        run_sum += var - ring[c % run];
        ring[c % run] = var;
        if (c + 1 >= run) {
            min_run = std::min(min_run, run_sum);
            max_run = std::max(max_run, run_sum);
        }
    }
    if (!std::isfinite(total))
        return {};
    const double win_rms = std::sqrt(total / double(cells));
    const double floor = cells >= run ? std::sqrt(std::max(0.0, min_run) / double(run)) : 0.0;
    const double peak_rms = cells >= run ? std::sqrt(std::max(0.0, max_run) / double(run)) : win_rms;

    VoicedWindowStats st{};
    st.lead = lead;
    st.cells = cells;
    const double first_thresh =
        std::max({audio::speech_gate_rms, audio::onset_ratio * floor, audio::ambient_tail_ratio * win_rms});
    const double first_min_var = first_thresh * first_thresh;
    bool prev_loud = false;
    for (size_t c = 0; c < cells; ++c) {
        const bool loud = vars[c] >= first_min_var;
        if (prev_loud && loud) {
            st.span.first = lead + (c - 1) * cell;
            break;
        }
        prev_loud = loud;
    }
    if (st.span.first == 0 && lead > 0 && win_rms >= audio::speech_gate_rms)
        st.span.first = lead;

    const double ambient_peak_thresh =
        std::min(audio::ambient_tail_ratio * peak_rms, 2.0 * audio::ambient_ceiling_rms);
    const double last_thresh = std::max({audio::speech_gate_rms, audio::onset_ratio * min_stat_bias * floor,
                                         audio::ambient_tail_ratio * win_rms, ambient_peak_thresh});
    st.last_min_var = last_thresh * last_thresh;
    const size_t need_run = cells >= 3 ? 3 : 2;
    size_t loud_run = 0;
    for (size_t c = cells; c-- > 0;) {
        if (vars[c] >= st.last_min_var) {
            if (++loud_run >= need_run) {
                const size_t end_cell = c + need_run;
                st.span.last = end_cell == cells ? n : (lead + end_cell * cell);
                break;
            }
        } else {
            loud_run = 0;
        }
    }
    out_vars = vars;
    return st;
}

// Extends an onset-anchored underestimated final-word end_sample forward across its contiguous voiced syllable body,
// bridging internal stop-closure dips up to 100 ms (10 cells) and stopping on any >= 120 ms quiet gap or 2.0 s max
// single-word duration so it never bridges across a pause into a newly started untranscribed word.
size_t extend_contiguous_word_end(const double *vars, const VoicedWindowStats &st, size_t window_len,
                                  size_t start_sample, size_t end_sample) noexcept {
    constexpr size_t cell = stream_rate / 100;         // 10 ms (160 samples)
    constexpr size_t max_word_span = stream_rate * 2; // 2.0 s (covers long German compounds)
    constexpr size_t max_quiet_cells = 11;             // bridge <= 100 ms stop dips; stop on >= 120 ms (12 cells)
    if (!vars || st.last_min_var < 0.0 || st.span.last <= end_sample || end_sample == 0 || start_sample >= st.span.last)
        return end_sample;
    const size_t limit = std::min({window_len, st.span.last, start_sample + max_word_span});
    if (limit <= end_sample)
        return end_sample;
    const size_t c_start = end_sample > st.lead ? (end_sample - st.lead) / cell : 0;
    const size_t c_end = std::min(st.cells, ((limit - st.lead) + cell - 1) / cell);
    size_t quiet_run = 0;
    size_t contiguous_end = end_sample;
    bool found_voiced = false;
    for (size_t c = c_start; c < c_end; ++c) {
        if (vars[c] >= st.last_min_var) {
            quiet_run = 0;
            found_voiced = true;
            contiguous_end = std::min(limit, st.lead + (c + 1) * cell);
        } else {
            if (++quiet_run > max_quiet_cells)
                break;
        }
    }
    return found_voiced ? std::max(end_sample, contiguous_end) : end_sample;
}

double sum_sq_span_f64_neon(const float *p, size_t len) noexcept {
    float64x2_t q0 = vdupq_n_f64(0.0), q1 = vdupq_n_f64(0.0);
    size_t i = 0;
    for (; i + 4 <= len; i += 4) {
        const float32x4_t v = vld1q_f32(p + i);
        const float64x2_t lo = vcvt_f64_f32(vget_low_f32(v));
        const float64x2_t hi = vcvt_high_f64_f32(v);
        q0 = vfmaq_f64(q0, lo, lo);
        q1 = vfmaq_f64(q1, hi, hi);
    }
    double sum = vaddvq_f64(vaddq_f64(q0, q1));
    for (; i < len; ++i) {
        const double x = double(p[i]);
        sum += x * x;
    }
    return sum;
}
} // namespace

void clamp_and_repair_timestamps(std::vector<Word> &timed, const float *window, size_t window_len) {
    if (timed.empty() || window_len == 0)
        return;
    for (auto &w : timed) {
        w.start_sample = std::min(w.start_sample, window_len);
        w.end_sample = std::min(w.end_sample, window_len);
    }
    std::array<double, 1024> stack_vars;
    std::vector<double> heap_vars;
    const double *vars = nullptr;
    const VoicedWindowStats st =
        window ? compute_voiced_window_stats(window, window_len, stack_vars, heap_vars, vars) : VoicedWindowStats{};
    const VoicedSpan voiced = st.span;
    repair_collapsed_timestamps(timed, voiced, window_len);
    if (window && voiced.last > timed.back().end_sample && timed.back().end_sample > 0 &&
        timed.back().start_sample < voiced.last) {
        timed.back().end_sample =
            extend_contiguous_word_end(vars, st, window_len, timed.back().start_sample, timed.back().end_sample);
    }
    // Defense-in-depth: cap an inflated final-word end_sample that drifted deep into trailing silence/room noise past
    // the acoustic speech end (+40 ms slack for soft voiceless releases), preserving quieter whispered tails starting
    // past voiced.last.
    constexpr size_t tail_slack = stream_rate / 25; // 40 ms
    if (voiced.last > 0 && timed.back().end_sample > 0 && timed.back().start_sample < voiced.last) {
        const size_t cap = std::min(window_len, voiced.last + tail_slack);
        if (timed.back().end_sample > cap)
            timed.back().end_sample = cap;
    }
}

} // namespace stream_detail

// Symmetric first/last sustained speech-level boundaries in window[0, n) (pure, zero-alloc for <= 10.24 s, single
// statistics pass).
VoicedSpan voiced_span(const float *window, size_t n) {
    std::array<double, 1024> stack_vars;
    std::vector<double> heap_vars;
    const double *vars = nullptr;
    return stream_detail::compute_voiced_window_stats(window, n, stack_vars, heap_vars, vars).span;
}

size_t quietest_point(const float *samples, size_t lo, size_t hi) {
    constexpr size_t span = stream_rate / 10;
    constexpr size_t half = span / 2;
    static_assert(span == 2 * half && (half % 4) == 0, "quietest_point half-window must align to 4 samples");
    if (hi <= lo || hi - lo < span)
        return hi;
    size_t best = hi;
    double least = std::numeric_limits<double>::infinity();
    double prev_half = stream_detail::sum_sq_span_f64_neon(samples + lo, half);
    for (size_t at = lo; at + span <= hi; at += half) {
        const double next_half = stream_detail::sum_sq_span_f64_neon(samples + at + half, half);
        const double energy = prev_half + next_half;
        prev_half = next_half;
        if (energy < least) {
            least = energy;
            best = at + half;
        }
    }
    return best;
}

size_t window_cut(const float *samples, size_t n, size_t committed, size_t words) {
    constexpr size_t range = 6 * stream_rate;
    const size_t estimate = words ? size_t(double(n) * double(committed) / double(words)) : 0;
    const size_t hi = std::clamp(estimate, range, n - 2 * stream_rate);
    const size_t lo = std::max(stream_rate, hi - range);
    return quietest_point(samples, lo, hi);
}


} // namespace dictate
