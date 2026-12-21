#pragma once
#include "core/audio_io.hpp"
#include "core/stream.hpp"
#include "core/transcript.hpp"
#include "core/utf8.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace dictate::stream_detail {
using detail::stem;
using Words = std::vector<std::string>;

constexpr size_t anchor = 4, slack = 8; // words matched to locate a prefix; how far it may have shifted
// How far the end timestamp of one word moves between two transcripts of the same audio (measured: up to 400 ms at the
// right edge of a growing window). A word ending further than this past the committed audio holds untyped speech.
constexpr size_t frontier_slack = stream_rate / 2;
constexpr size_t anchor_time_slack = stream_rate * 64 / 100; // max drift (8 frames = 640 ms) of an anchored committed word
constexpr size_t back_time_slack = stream_rate * 32 / 100;   // max backward jitter (4 frames = 320 ms) behind frontier
static_assert(LiveStream::fast_horizon < LiveStream::right_horizon);



struct Match {
    size_t end, score, rank;
    bool tail; // the last prefix word itself is words[end - 1]
};

// A transcript as the agreement logic reads it, in place: the text of word i and, where known, its start and end
// sample (0 otherwise). `timed()` tells whether every word has an end sample.
struct PlainWords {
    const Words &words;
    const std::vector<size_t> *ends = nullptr; // per word, or null; one of another length is used where it reaches

    size_t size() const noexcept { return words.size(); }
    const std::string &text(size_t i) const noexcept { return words[i]; }
    size_t start(size_t) const noexcept { return 0; }
    size_t end(size_t i) const noexcept { return ends && i < ends->size() ? (*ends)[i] : 0; }
    bool timed() const noexcept { return ends && ends->size() == words.size(); }
    bool has_starts() const noexcept { return false; }
};
struct TimedWords {
    const std::vector<Word> &words;

    size_t size() const noexcept { return words.size(); }
    const std::string &text(size_t i) const noexcept { return words[i].text; }
    size_t start(size_t i) const noexcept { return words[i].start_sample; }
    size_t end(size_t i) const noexcept { return words[i].end_sample; }
    bool timed() const noexcept { return true; }
    bool has_starts() const noexcept { return true; }
};


// The sentence punctuation a word ends with ("." of "while.", "?!" of "what?!"); none for a word that is nothing else.
constexpr std::string_view trailing_punct(std::string_view word) noexcept {
    size_t n = word.size();
    while (n > 0) {
        size_t seq_len = 0;
        const uint32_t cp = decode_utf8_last(word.substr(0, n), seq_len);
        if (!is_trailing_punct_cp(cp))
            break;
        n -= seq_len;
    }
    return n == 0 ? std::string_view() : word.substr(n);
}

static_assert(trailing_punct("what?!") == "?!" && trailing_punct("...").empty() &&
              trailing_punct("ok\xE3\x80\x82") == "\xE3\x80\x82" &&
              trailing_punct("ok\xEF\xBC\x8C") == "\xEF\xBC\x8C" &&
              trailing_punct("ok\xE3\x80\x81") == "\xE3\x80\x81" &&
              trailing_punct("ok\xD8\x9F") == "\xD8\x9F");

// What becomes of the punctuation after the last word of a transcript: typed with the word, held back when the word is
// typed at a word pause (Agreement::open_tail), or typed now because the utterance has ended.
enum class Tail : uint8_t { keep, open, close };

constexpr bool ends_with_sentence_stop(std::string_view word) noexcept {
    while (!word.empty() && (word.back() == '"' || word.back() == '\'' || word.back() == ')' || word.back() == ']'))
        word.remove_suffix(1);
    return ends_with_sentence_terminator(word);
}


struct CommitResult {
    std::string text;
    size_t from = 0;
    size_t emitted = 0;
};

// The text typed for `words`, or nullopt (state untouched) when nothing places them after the committed words. Word
// i is typed once `min_runs(i)` consecutive transcripts, this one included, had it at its place after the committed

constexpr size_t gate_span = audio::min_speech_span; // 150 ms: the least audio silence is judged on
constexpr double floor_rise = 0.1; // +0.8 dB: how much of itself the noise floor of a pause may rise in a second
constexpr size_t left_fade = stream_rate * 15 / 1000;  // 15 ms (240 samples)
constexpr size_t right_fade = stream_rate * 25 / 1000; // 25 ms (400 samples)
constexpr size_t uncertain_agreement = 4; // extra stabilization ticks for fresh low-confidence guesses
constexpr size_t uncertain_decay_start = stream_rate * 88 / 100; // 880 ms behind frontier -> 3 (non-sure -> 2)
constexpr size_t uncertain_decay_step = back_time_slack;         // +320 ms per step (-> 2 at 1.2 s)
constexpr float uncertain_confidence = 0.65f;
constexpr float uncertain_margin_conf = 0.80f;
constexpr float uncertain_margin = 0.15f;

// Compile-time cos(pi * i / n) for 0 <= i <= n using symmetry onto [0, pi/2] and a 9-term FP64 Maclaurin series
// (max error < 4.1e-13 in double -> < 0.5 ULP in float, eliminating runtime Magic Static locks on fade tables).
inline constexpr double cos_pi_ratio(size_t i, size_t n) noexcept {
    constexpr double pi = 3.141592653589793238462643383279502884;
    const double theta = pi * double(i) / double(n);
    const bool upper_half = theta > (0.5 * pi);
    const double u = upper_half ? (pi - theta) : theta;
    const double u2 = u * u;
    double term = 1.0;
    double sum = 1.0;
    for (int k = 1; k <= 8; ++k) {
        term *= -u2 / double((2 * k - 1) * (2 * k));
        sum += term;
    }
    return upper_half ? -sum : sum;
}

// Raised-cosine gain i of an n-sample fade: rising from 0 (`sign` -1) or falling from 1 (`sign` +1).
inline constexpr float fade_gain(size_t i, size_t n, float sign) noexcept {
    return float(0.5 * (1.0 + double(sign) * cos_pi_ratio(i, n)));
}

template <size_t N> inline constexpr std::array<float, N> fade_table(float sign) noexcept {
    std::array<float, N> gains{};
    for (size_t i = 0; i < N; ++i)
        gains[i] = fade_gain(i, N, sign);
    return gains;
}

// Multiplies x[0, n) by an n-sample fade: from the table when it is the full-length one, computed for a window
// shorter than the fade.
template <size_t N> inline void apply_fade(float *x, size_t n, const std::array<float, N> &full, float sign) {
    if (n == N) {
        for (size_t i = 0; i < N; ++i)
            x[i] *= full[i];
        return;
    }
    for (size_t i = 0; i < n; ++i)
        x[i] *= fade_gain(i, n, sign);
}


using MinRunsFn = size_t (*)(const void *ctx, size_t idx);

// stream_audio.cpp
bool sparse_wordless_noise(const float *samples, size_t n);
size_t leading_mute_offset(const float *window, size_t n);
size_t first_voiced_sample(const float *window, size_t n);
void clamp_and_repair_timestamps(std::vector<Word> &timed, const float *window, size_t window_len);

// stream_agreement.cpp
size_t watermark_index_timed(const TimedWords &words, size_t frontier);
std::optional<size_t> locate_held_timed(const Words &pending, const TimedWords &words, size_t hint,
                                         size_t min_frontier = 0);
std::string emit_timed(Agreement &state, const TimedWords &words, size_t from, size_t to, Tail tail = Tail::keep);
std::string emit_plain(Agreement &state, const PlainWords &words, size_t from, size_t to, Tail tail = Tail::keep);
std::optional<size_t> resume_point_plain(const Agreement &state, const PlainWords &words);
std::optional<size_t> resume_point_timed(const Agreement &state, const TimedWords &words);
std::optional<CommitResult> commit_each_timed(Agreement &state, const TimedWords &words, size_t hold,
                                              MinRunsFn min_runs, const void *ctx, Tail tail = Tail::keep);
bool matches_words_suffix(const std::vector<Word> &hyp, const Words &suffix);
bool matches_words_seq_timed(const TimedWords &a, const std::vector<Word> &b);
bool matches_words_seq_plain(const PlainWords &a, const std::vector<Word> &b);
std::string settle_from_cache(Agreement &state, const std::vector<Word> &last_words);
void clear_words(Agreement &state);
void shift_committed_origin(Agreement &state, size_t cut_sample) noexcept;

} // namespace dictate::stream_detail
