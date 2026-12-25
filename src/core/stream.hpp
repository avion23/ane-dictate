#pragma once
#include "core/types.hpp"
#include "core/utf8.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

// Live dictation re-transcribes a bounded speech window every tick and types only what consecutive transcripts
// agree on (LocalAgreement-2: two consecutive transcripts). Typed text is never taken back.
//
// A session is a finite-state machine over what the microphone holds (LiveStream::Phase):
//
//   listening --speech--> speech --450 ms pause, transcript aligned and typed--> paused --900 ms--> settled
//   settled --1.6 s of pause--> idle;  paused, settled, idle --speech onset--> speech
//   speech --a window of nothing but steady room noise in which the model finds no word--> idle
//
// The model runs on every tick of `speech` and never in the other phases. A pause is told from speech by
// trailing_silence() while there is speech in the window to compare with, and by is_silent() against the noise floor
// measured in that pause afterwards, so the stationary noise of a room (a fan at -50 dBFS) is a pause like silence is.
namespace dictate {
inline constexpr size_t stream_rate = audio::sample_rate;
// A window longer than this is cut, so every tick stays one encoder pass of at most 30 s.
inline constexpr size_t window_limit = 22 * stream_rate;

// The words of the current window: those already typed (with optional start/end timestamps in window samples) and
// those of its last transcript that follow them.
struct Agreement {
    std::vector<std::string> committed, pending;
    std::vector<uint32_t> pending_runs;   // parallel to `pending`: transcripts in a row with that word; 1 if missing
    std::vector<size_t> committed_starts; // parallel to `committed`; 0 when unavailable
    std::vector<size_t> committed_ends;   // parallel to `committed`; 0 when unavailable
    size_t typed_end = 0;                 // high-water window sample already typed (preserved across anchor recovery)
    bool typed = false;                   // anything typed this session, so the next text needs a leading space
    // The last committed word was typed at a word pause without its sentence punctuation ("while" of "while."): a
    // pause that short does not tell the end of a sentence from a breath. The punctuation the newest transcript gives
    // that word is typed in front of the next word, or alone once the utterance has ended.
    bool open_tail = false;
    std::string open_tail_punct;      // last trailing_punct observed on committed.back() while open_tail is true
    uint32_t open_tail_punct_runs = 0; // consecutive aligned ticks agreeing on open_tail_punct
    uint32_t pending_revisions = 0;    // non-prefix replacements of pending words (additive churn telemetry)
};

struct VoicedSpan {
    size_t first = 0; // 0 when no distinct onset stands out (e.g. severe 0 dB noise)
    size_t last = 0;  // 0 when no distinct offset stands out (caller keeps window_len)
};

VoicedSpan voiced_span(const float *window, size_t n);

std::vector<std::string> split_words(std::string_view text);
// Incremental word delta for newly emitted live text (punct-glue spans without a leading space attach to the prior word).
inline size_t count_typed_words(std::string_view text, size_t before) {
    const size_t words = split_words(text).size();
    return words - (words > 0 && before > 0 && text.front() != ' ' ? 1 : 0);
}
namespace detail {
constexpr bool is_edge_punct(uint32_t cp) noexcept {
    if (is_trailing_punct_cp(cp))
        return true;
    if (cp < 0x80u)
        return cp == '(' || cp == ')' || cp == '[' || cp == ']' || cp == '"' || cp == '\'';
    return cp == 0x00A1u || cp == 0x00ABu || cp == 0x00BBu || cp == 0x00BFu ||
           (cp >= 0x2018u && cp <= 0x201Fu) || cp == 0x2026u || cp == 0x2039u || cp == 0x203Au;
}

constexpr uint32_t fold_case_cp(uint32_t cp) noexcept {
    if (cp >= 'A' && cp <= 'Z')
        return cp + 0x20u;
    if ((cp >= 0x00C0u && cp <= 0x00D6u) || (cp >= 0x00D8u && cp <= 0x00DEu))
        return cp + 0x20u;
    if (cp == 0x0152u) // Œ -> œ
        return 0x0153u;
    if (cp == 0x0178u) // Ÿ -> ÿ
        return 0x00FFu;
    if (cp >= 0x0100u && cp <= 0x017Eu) {
        if ((cp <= 0x012Eu || (cp >= 0x0132u && cp <= 0x0136u) || (cp >= 0x014Au && cp <= 0x0176u)) && (cp & 1u) == 0u)
            return cp + 1u;
        if (((cp >= 0x0139u && cp <= 0x0147u) || (cp >= 0x0179u && cp <= 0x017Du)) && (cp & 1u) == 1u)
            return cp + 1u;
    }
    if (cp == 0x01A0u || cp == 0x01AFu) // Vietnamese Ơ -> ơ, Ư -> ư
        return cp + 1u;
    if (cp == 0x1E9Eu) // German capital sharp s ẞ -> ß
        return 0x00DFu;
    if (cp == 0x0386u) // Greek Ά -> ά
        return 0x03ACu;
    if (cp >= 0x0388u && cp <= 0x038Au) // Greek ΈΉΊ -> έήί
        return cp + 0x25u;
    if (cp == 0x038Cu) // Greek Ό -> ό
        return 0x03CCu;
    if (cp == 0x038Eu || cp == 0x038Fu) // Greek ΎΏ -> ύώ
        return cp + 0x3Fu;
    if ((cp >= 0x0391u && cp <= 0x03A1u) || (cp >= 0x03A3u && cp <= 0x03ABu)) // Greek Α-Ρ, Σ-Ϋ -> α-ρ, σ-ϋ
        return cp + 0x20u;
    if (cp == 0x03C2u) // Greek final sigma ς -> σ
        return 0x03C3u;
    if (cp >= 0x0410u && cp <= 0x042Fu) // Cyrillic А-Я -> а-я
        return cp + 0x20u;
    if (cp == 0x0401u) // Ё -> ё
        return 0x0451u;
    if (cp >= 0x1EA0u && cp <= 0x1EF8u && (cp & 1u) == 0u) // Vietnamese Latin Extended Additional
        return cp + 1u;
    return cp;
}

constexpr std::string_view stem(std::string_view word) noexcept {
    while (!word.empty()) {
        size_t next = 0;
        if (!is_edge_punct(decode_utf8_advance(word, next)))
            break;
        word.remove_prefix(next);
    }
    while (!word.empty()) {
        size_t tail = 0;
        if (!is_edge_punct(decode_utf8_last(word, tail)))
            break;
        word.remove_suffix(tail);
    }
    return word;
}

constexpr bool is_ignorable_arabic_mark(uint32_t cp) noexcept {
    return cp == 0x0640u || (cp >= 0x064Bu && cp <= 0x0655u) || cp == 0x0670u;
}

constexpr bool is_unicode_upper_cp(uint32_t cp) noexcept {
    if (cp >= 'A' && cp <= 'Z')
        return true;
    if ((cp >= 0x00C0u && cp <= 0x00D6u) || (cp >= 0x00D8u && cp <= 0x00DEu))
        return true;
    if (cp == 0x0152u || cp == 0x0178u || cp == 0x01A0u || cp == 0x01AFu || cp == 0x1E9Eu)
        return true;
    if (cp >= 0x0100u && cp <= 0x017Eu) {
        if ((cp <= 0x012Eu || (cp >= 0x0132u && cp <= 0x0136u) || (cp >= 0x014Au && cp <= 0x0176u)) && (cp & 1u) == 0u)
            return true;
        if (((cp >= 0x0139u && cp <= 0x0147u) || (cp >= 0x0179u && cp <= 0x017Du)) && (cp & 1u) == 1u)
            return true;
    }
    if (cp == 0x0386u || (cp >= 0x0388u && cp <= 0x038Au) || cp == 0x038Cu || cp == 0x038Eu || cp == 0x038Fu ||
        (cp >= 0x0391u && cp <= 0x03A1u) || (cp >= 0x03A3u && cp <= 0x03ABu))
        return true;
    if ((cp >= 0x0410u && cp <= 0x042Fu) || cp == 0x0401u)
        return true;
    return cp >= 0x1EA0u && cp <= 0x1EF8u && (cp & 1u) == 0u;
}

constexpr bool is_unicode_lower_cp(uint32_t cp) noexcept {
    if (cp >= 'a' && cp <= 'z')
        return true;
    if ((cp >= 0x00DFu && cp <= 0x00F6u) || (cp >= 0x00F8u && cp <= 0x00FFu))
        return true;
    if (cp == 0x0153u || cp == 0x01A1u || cp == 0x01B0u)
        return true;
    if (cp >= 0x0101u && cp <= 0x017Eu) {
        if ((cp <= 0x012Fu || (cp >= 0x0133u && cp <= 0x0137u) || (cp >= 0x014Bu && cp <= 0x0177u)) && (cp & 1u) == 1u)
            return true;
        if (((cp >= 0x013Au && cp <= 0x0148u) || (cp >= 0x017Au && cp <= 0x017Eu)) && (cp & 1u) == 0u)
            return true;
    }
    if (cp == 0x03ACu || (cp >= 0x03ADu && cp <= 0x03AFu) || (cp >= 0x03B1u && cp <= 0x03CEu))
        return true;
    if ((cp >= 0x0430u && cp <= 0x044Fu) || cp == 0x0451u)
        return true;
    return cp >= 0x1EA1u && cp <= 0x1EF9u && (cp & 1u) == 1u;
}

constexpr bool eq_utf8_ci(std::string_view x, std::string_view y) noexcept {
    size_t px = 0, py = 0;
    while (true) {
        uint32_t cx = 0;
        bool has_x = false;
        size_t next_px = px;
        while (px < x.size()) {
            next_px = px;
            cx = decode_utf8_advance(x, next_px);
            px = next_px;
            if (!is_ignorable_arabic_mark(cx)) {
                has_x = true;
                break;
            }
        }
        uint32_t cy = 0;
        bool has_y = false;
        size_t next_py = py;
        while (py < y.size()) {
            next_py = py;
            cy = decode_utf8_advance(y, next_py);
            py = next_py;
            if (!is_ignorable_arabic_mark(cy)) {
                has_y = true;
                break;
            }
        }
        if (has_x != has_y)
            return false;
        if (!has_x)
            return true;
        if (cx == 0xFFFDu || cy == 0xFFFDu) {
            if (cx != cy || x[px - 1] != y[py - 1])
                return false;
        } else if (fold_case_cp(cx) != fold_case_cp(cy)) {
            return false;
        }
    }
}

constexpr std::string_view fold_title_alias(std::string_view s) noexcept {
    constexpr std::pair<std::string_view, std::string_view> kTitleAliases[] = {
        {"mr", "mister"}, {"mrs", "missus"}, {"dr", "doctor"}};
    for (const auto &[abbr, full] : kTitleAliases) {
        if (eq_utf8_ci(s, abbr))
            return full;
    }
    return s;
}
} // namespace detail

// Equal up to Unicode Latin/Vietnamese/Greek/Cyrillic case, title aliases, and leading/trailing punctuation.
constexpr bool same_word(std::string_view a, std::string_view b) noexcept {
    const auto sa = detail::stem(a), sb = detail::stem(b);
    if (sa.empty() && sb.empty())
        return a == b;
    return detail::eq_utf8_ci(detail::fold_title_alias(sa), detail::fold_title_alias(sb));
}

// True when `word` ends with a single synthetic boundary ASCII '.' (excluding '...', '?', '!', common multilingual
// abbreviations such as "Mr."/"Mrs."/"Dr."/"usw."/"Hr."/"Sra."/"Dott."/"ecc.", and single uppercase initials).
constexpr bool has_synthetic_boundary_period(std::string_view word) noexcept {
    if (word.size() < 2 || word.back() != '.' || word[word.size() - 2] == '.')
        return false;
    const std::string_view body = word.substr(0, word.size() - 1);
    const std::string_view st = detail::stem(body);
    if (st.empty())
        return false;
    size_t first_end = 0;
    const uint32_t first_cp = decode_utf8_advance(st, first_end);
    if (first_end == st.size() && detail::is_unicode_upper_cp(first_cp))
        return false;
    constexpr std::string_view kKeepPeriodAbbrs[] = {
        "mr",  "mrs", "ms",  "dr",  "prof", "st",   "vs",   "fig", "vol", "etc",  "hr",  "fr",  "bzw",
        "usw", "ca",  "nr",  "mme", "mlle", "sr",   "sra",  "srta","dott","sig",  "ecc", "bijv",
    };
    if (st.size() <= 4) {
        for (const std::string_view abbr : kKeepPeriodAbbrs) {
            if (detail::eq_utf8_ci(st, abbr))
                return false;
        }
    }
    return true;
}

inline bool strip_synthetic_boundary_period(std::string &word) noexcept {
    if (!has_synthetic_boundary_period(word))
        return false;
    word.pop_back();
    return true;
}

static_assert(has_synthetic_boundary_period("across.") && has_synthetic_boundary_period("kann.") &&
              !has_synthetic_boundary_period("Mr.") && !has_synthetic_boundary_period("dr.") &&
              !has_synthetic_boundary_period("Mrs.") && !has_synthetic_boundary_period("J.") &&
              !has_synthetic_boundary_period("wait...") && !has_synthetic_boundary_period("done?") &&
              !has_synthetic_boundary_period("done!") && !has_synthetic_boundary_period("."));

static_assert(detail::stem("\xC2\xABHello!\xC2\xBB") == "Hello" && detail::fold_case_cp(0x0152u) == 0x0153u &&
              detail::fold_case_cp(0x0391u) == 0x03B1u && detail::fold_case_cp(0x0386u) == 0x03ACu &&
              detail::fold_case_cp(0x038Fu) == 0x03CEu && detail::fold_case_cp(0x03C2u) == 0x03C3u &&
              detail::fold_case_cp(0x01A0u) == 0x01A1u && detail::fold_case_cp(0x01AFu) == 0x01B0u &&
              detail::fold_case_cp(0x1EC0u) == 0x1EC1u && detail::fold_case_cp(0x1EF8u) == 0x1EF9u);
static_assert(same_word("Bad", "bad?") && same_word("Mr.", "mister") && same_word("Dr.", "DOCTOR") &&
              same_word("\xC2\xAB\xC3\x9C" "ber!\xC2\xBB", "\xC3\xBC" "ber") && same_word("...", "...") &&
              !same_word("...", "?!") && !same_word("bad", ""));
// Returns the text to type for `hypothesis`, the window's newest transcript. Its words after the committed ones
// (found by their last words, so an earlier word that splits or merges does not shift them) that also start the
// pending words of the previous transcript are typed. `hold_words` words are held back at the tail (e.g. 1 during
// active speech, 0 in a pause).
// When the last committed word itself is gone (the model rewrote "twenty eight dollars" into "$28" after "twenty" was
// typed), typing resumes no later than the first word ending more than 500 ms past the committed audio and no later
// than the pending words: such a word is typed in full rather than dropped, at the cost of repeating its typed part.
std::string commit(Agreement &state, std::string_view hypothesis, bool settled = false);
std::string commit(Agreement &state, const std::vector<std::string> &words, const std::vector<size_t> &ends,
                   bool settled = false);
// A held word is typed once `min_runs` consecutive transcripts had it (see Agreement::pending_runs).
std::string commit(Agreement &state, const std::vector<Word> &words, size_t hold_words, size_t min_runs = 2);
// Drops committed words ending at or before `cut_sample` (or starting before `cut_sample` and ending at or before
// `drop_end`) and shifts remaining timestamps by `-cut_sample`.
size_t trim_committed(Agreement &state, size_t cut_sample, size_t drop_end = 0);
// Returns the text to type for the window's final transcript, all its words after the committed ones, and starts an
// empty window.
std::string flush(Agreement &state, std::string_view final_text);
// Starts the next window at a cut whose first part transcribes to `head`. If `head` ends inside the committed words,
// the committed words after it carry over and nothing is typed; otherwise this is flush(state, head).
std::string advance(Agreement &state, std::string_view head);
// Midpoint of the lowest-energy 100 ms window (50 ms hop) inside [lo, hi]; falls back to hi if hi - lo < 100 ms.
size_t quietest_point(const float *samples, size_t lo, size_t hi);
// Where to cut a window of n > window_limit samples: the middle of its quietest 100 ms in the 6 s before the estimated
// end of the committed words (their share of all words of the last transcript), kept 6 s to n - 2 s.
size_t window_cut(const float *samples, size_t n, size_t committed, size_t words);

// One word as the HUD shows it: typed already, or still pending with the model's confidence in it.
struct HudWord {
    std::string text;
    float confidence = 1.f;
    bool pending = false;
};
inline bool operator==(const HudWord &a, const HudWord &b) noexcept {
    return a.text == b.text && a.confidence == b.confidence && a.pending == b.pending;
}

// What a live session shows: the last typed words followed by the pending ones, and how decided the model is about
// the pending ones (the geometric mean of their confidences; 1 without pending words).
struct HudSnapshot {
    std::vector<HudWord> words;
    float decidedness = 1.f;
    bool settling_tail = false; // words are pending: the last one shown is not typed yet
};
// Bit-exact on purpose: this only decides whether the HUD has anything new to draw.
inline bool operator==(const HudSnapshot &a, const HudSnapshot &b) noexcept {
    return a.words == b.words && a.decidedness == b.decidedness && a.settling_tail == b.settling_tail;
}

// Pure state machine governing live dictation windowing, VAD pause gating (0% ANE on silence), inter-word
// quiet-point trimming, and rolling HUD display text. Shared identically by the daemon and eval-stream.
class LiveStream {
  public:
    static constexpr size_t min_window = stream_rate * 32 / 100;       // 320 ms before the first tick is planned
    static constexpr size_t word_pause = stream_rate * 30 / 100;       // 300 ms -> type the last word, hold its '.'
    static constexpr size_t utterance_pause = stream_rate * 90 / 100;  // 900 ms -> type the '.', keep context
    static constexpr size_t compact_pause = stream_rate * 16 / 10;     // 1.6 s -> drop the settled utterance
    static constexpr size_t pre_roll = stream_rate / 2;                // 500 ms kept in front of resumed speech
    static constexpr size_t anchor_patience = 3; // ticks in a row without the typed words before the window is cut
    static constexpr size_t timed_window_limit = stream_rate * 78 / 10;  // 7.8 s (+80 ms tick + 240 ms pad < 8.8 s ANE)
    static constexpr size_t single_bucket_limit = stream_rate * 84 / 10; // 8.4 s (+240 ms pad <= 8.96 s encoder_t112)
    static constexpr size_t timed_context = stream_rate * 22 / 10;       // 2.2 s spoken anchor context
    static constexpr size_t min_bucket_context = stream_rate * 18 / 10;  // 1.8 s fallback anchor context > 8.4 s
    static constexpr size_t onset_speech_span = stream_rate * 32 / 100; // 320 ms (4 frames) voiced span before unsure word-0 freeze
    static constexpr size_t right_horizon = stream_rate * 40 / 100;     // 400 ms (5 frames) active-speech right context for non-sure words
    // A word with >= fast_confidence and >= fast_margin followed by a confident word needs only fast_horizon.
    static constexpr size_t fast_horizon = stream_rate * 16 / 100; // 160 ms (2 frames)
    static constexpr float fast_confidence = 0.90f;
    static constexpr float fast_margin = 0.35f;
    static constexpr float follower_confidence = 0.90f;
    static constexpr size_t live_tick_ms = audio::live_tick_ms; // 80 ms = 1 8x-subsampled encoder frame
    static constexpr size_t next_tick_sample(size_t scheduled, size_t total_samples) {
        return std::max(scheduled + audio::live_tick_samples, total_samples + audio::live_tick_samples / 2);
    }
    static constexpr size_t active_agreement = 3;   // consecutive transcripts for non-sure words during active speech
    static constexpr size_t fast_agreement = 2;     // consecutive transcripts for sure words and pauses
    static constexpr size_t active_hold = 1;        // last words never typed during active speech
    // Eternal-law bounded tail release: even when background noise/AGC prevents an acoustic pause, a final word whose
    // spoken end lies >= tail_release_age behind the frontier and stayed identical for >= tail_release_runs ticks
    // releases with Tail::open (staying in Phase::speech) so the last word can never stay trapped in pending.
    static constexpr size_t tail_release_age = stream_rate * 56 / 100; // 560 ms (7 frames)
    static constexpr size_t tail_release_runs = 5;

    enum class Action : uint8_t { skip, run_words, run_long_cut };
    enum class Phase : uint8_t {
        listening, // nothing heard yet: the gate is closed and up to 4 s of pre-roll are kept
        speech,    // the model runs every tick
        paused,    // a word pause whose transcript is typed, but for the punctuation of its last word
        settled,   // an utterance pause: everything is typed, the window still holds the utterance as context
        idle,      // a long pause: the window is the pre-roll alone and slides with the audio
    };
    // What the model is asked for: the transcript of a tick's window, of the head of a window cut for its length, or
    // of everything left when the session stops.
    enum class Pass : uint8_t { tick, long_cut, finish };
    // The model: the words of `samples` with timestamps counting from their start.
    using Transcribe = std::function<std::vector<Word>(const std::vector<float> &samples, Pass pass)>;
    using TranscribeSpan = std::function<std::vector<Word>(const float *samples, size_t n, Pass pass)>;

    struct TickPlan {
        Action action = Action::skip;
        size_t hold_words = active_hold;
        size_t cut_at = 0; // valid when action == run_long_cut
        bool active_speech = false;
    };

    // What one step did: the text to type is `settled` followed by `typed`.
    struct Step {
        Action action = Action::skip; // run_words and run_long_cut ran the model
        std::string settled;          // typed from the cached transcript when a pause settled
        std::string typed;            // typed from `words`
        std::vector<Word> words;      // the transcript of the model pass; its timestamps count from `origin`
        size_t origin = 0;            // absolute sample index
        size_t typed_word_begin = 0;  // start index in `words` of newly committed words in `typed`
        size_t typed_word_end = 0;    // exclusive end index in `words` of newly committed words in `typed`
        std::string text() const { return settled + typed; }
    };

    // One live tick over `window` (the recorded samples from offset() on): plans it, runs the model if the plan asks
    // for it (on conditioned_window(), or on the head of a window cut for its length unless that is silent) and
    // applies the transcript. The daemon, eval-stream and any other front end drive a session through this alone.
    Step step(const float *window, size_t window_len, const TranscribeSpan &transcribe);
    Step step(const float *window, size_t window_len, const Transcribe &transcribe);
    // The end of the session over `tail` (the recorded samples from offset() on): runs the model on
    // conditioned_window(tail) if needs_finish_asr() and types what is left. `action` tells whether the model ran.
    Step finish_with(const float *tail, size_t tail_len, const TranscribeSpan &transcribe);
    Step finish_with(const float *tail, size_t tail_len, const Transcribe &transcribe);

    size_t offset() const noexcept { return offset_; }
    Phase phase() const noexcept { return phase_; }
    const Agreement &agreement() const noexcept { return agreement_; }
    uint32_t pending_revisions() const noexcept { return agreement_.pending_revisions; }
    // The transcript held words settle from, in window samples; empty until one aligns and after a long cut.
    const std::vector<Word> &last_hypothesis() const noexcept { return last_words_; }
    std::string hud_pending() const;
    // Writes clamped [0, 1] confidences parallel to agreement().pending into `out` with 0 string allocations.
    void pending_confidences_into(std::vector<float> &out) const;
    // The last `max_committed` typed words and the pending words, for the HUD.
    HudSnapshot hud_snapshot(size_t max_committed = 10) const;

    // Advances an unstarted (listening) stream's origin when leading silent audio was discarded by the recorder.
    void rebase(size_t new_offset);

    // Copies `window[0..window_len)` with a 15 ms left fade-in (when offset_ > 0), a 25 ms half-cosine right taper,
    // and a 240 ms zero-silence landing pad so reflect-padding never fabricates mid-syllable edge hallucinations.
    void conditioned_window_into(std::vector<float> &out, const float *window, size_t window_len) const;
    std::vector<float> conditioned_window(const float *window, size_t window_len) const;
    // Releases reusable conditioned-window scratch capacity when a session goes idle.
    void trim_scratch() noexcept { std::vector<float>().swap(conditioned_buf_); }
    // True while cut-boundary echo suppression is active after a mid-speech window cut.
    bool has_cut_echo_guard() const noexcept { return cut_echo_count_ > 0; }

    // Inspects `window` (= recorded samples from `offset()` up to current sample count `offset_ + window_len`).
    // May advance `offset()` when discarding leading silence or a settled pause, and types what the cached transcript
    // still holds once the pause is an utterance_pause (`settled_text`).
    TickPlan plan_tick(const float *window, size_t window_len, std::string &settled_text);

    // Applies fresh word-timed transcription for the window, as the last plan_tick() planned it (active speech until
    // the first plan); returns newly committed text to type and trims window cleanly at an inter-word quietest point
    // when > timed_window_limit. A transcription that does not contain the committed anchor types nothing and
    // replaces neither the pending words nor the hypothesis cached for settling. After anchor_patience of them in a
    // row the model has rewritten the typed words for good: the words it now has in the typed audio (by their
    // timestamps) take their place and typing goes on behind them, or, when it has none there, the window is cut
    // behind the typed audio. Either way no typed word is typed again and none is waited for.
    std::string apply_words(const float *window, size_t window_len, std::vector<Word> timed, size_t hold_words);

    // Applies fallback long-window cut transcription for [0, cut_at) and advances offset by cut_at; committed words
    // carried past the cut get their timestamps moved to the new window origin.
    std::string apply_long_cut(std::string_view head_text, size_t cut_at);

    // True if `tail` holds speech no transcript has covered, or words a transcript held back or dropped. A
    // session in which the gate never opened is double-checked by the model when its last >= 200 ms hold any sample
    // of at least 0.002, so a soft or short utterance is not dropped unheard.
    bool needs_finish_asr(const float *tail, size_t tail_len) const;
    // Emits remaining uncommitted words (either from `final_text` when `needs_finish_asr` was true, or from cache).
    // A `final_text` that is empty or holds neither the committed anchor nor the pending words settles from cache too,
    // and so does one that merely stops short of the held words when it had no `new_speech` to judge them by: the
    // final pass heard the same audio as the transcript that held them, so its silence about them drops nothing.
    std::string finish(std::optional<std::string_view> final_text = std::nullopt, bool new_speech = true);

  private:
    std::string apply_words_impl(const float *window, size_t window_len, std::vector<Word> timed, size_t hold_words,
                                 std::vector<Word> *out_repaired, size_t *out_begin, size_t *out_end);
    void apply_trim_cut(size_t cut, size_t window_len, size_t drop_end = 0);
    void trim_if_needed(const float *window, size_t window_len);
    void append_hud_committed(const std::string &newly_typed);
    void enter_settled_floor(const float *window, size_t window_len, size_t max_rest_since);
    void settle(const float *window, size_t window_len, std::string &settled_text);
    void rest(const float *window, size_t window_len);
    double update_env_floor(const float *window, size_t window_len);
    // Makes `timed`, a transcript without the committed words, place them again. True if it does now; false if the
    // window was cut instead and `timed` no longer applies.
    bool recover_anchor(const float *window, size_t window_len, const std::vector<Word> &timed);
    void record_mid_speech_cut_guard() noexcept;
    void clear_cut_echo_guard() noexcept;
    void reset_finish_state(const std::string &typed);
    void absorb_cut_boundary_echo(const std::vector<Word> &timed);
    bool rest_quiet(const float *window, size_t window_len) const;
    bool unheard_quiet(const float *window, size_t window_len) const;

    Agreement agreement_{};
    std::vector<float> conditioned_buf_; // reused per-tick conditioned audio scratch (zero hot-path realloc)
    std::vector<Word> last_words_;       // the hypothesis `agreement_.pending` is the tail of
    std::vector<std::string> hud_committed_;
    float decidedness_ = 1.f; // of `agreement_.pending`; 1 when nothing is pending
    size_t offset_ = 0;
    size_t seen_len_ = 0;
    size_t last_eval_end_ = 0; // absolute sample index of the end of the last ASR pass
    // settled and idle: the absolute sample index the pause is judged up to and the one it began at, and the AC RMS
    // of its ambient noise.
    size_t judged_end_ = 0;
    size_t rest_since_ = 0;
    double floor_rms_ = 0.0;
    double floor_cap_ = 0.0;  // the most floor_rms_ may rise to while the pause lasts
    double speech_rms_ = 0.0; // AC RMS of the last spoken words for noisy-room pause gating
    double env_floor_rms_ = -1.0; // running min-RMS ambient envelope across trims (< 0 until observed)
    size_t env_floor_end_ = 0;    // absolute sample index of last env_floor_rms_ update
    size_t unaligned_ticks_ = 0;       // transcripts in a row without the committed anchor
    size_t stalled_tail_ticks_ = 0;    // consecutive active ticks stopping at/before frontier with tail speech
    size_t empty_retraction_ticks_ = 0; // consecutive empty passes retracting an uncommitted cold-onset guess
    struct CutEchoWord {
        std::string text;
        size_t abs_start = 0;
        size_t abs_end = 0;
    };
    static constexpr size_t kMaxCutEchoWords = 3;
    std::array<CutEchoWord, kMaxCutEchoWords> cut_echo_words_{};
    size_t cut_echo_count_ = 0;
    Phase phase_ = Phase::listening;
    bool active_speech_ = true; // the last planned tick was not in a word pause
    bool tail_dropped_ = false; // the last transcripts lost untyped words: the final pass must run
    bool punct_pass_attempted_ = false; // one-shot utterance-pause pass already ran for open_tail
};
} // namespace dictate
