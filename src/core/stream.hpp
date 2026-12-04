#pragma once
#include "core/types.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

// Live dictation re-transcribes a bounded speech window every tick and types only what consecutive transcripts
// agree on (LocalAgreement: three transcripts during active speech, two otherwise). Typed text is never taken back.
namespace dictate {
inline constexpr size_t stream_rate = 16000;
// A window longer than this is cut, so every tick stays one encoder pass of at most 30 s.
inline constexpr size_t window_limit = 22 * stream_rate;

// The words of the current window: those already typed (with optional start/end timestamps in window samples) and
// those of its last transcript that follow them.
struct Agreement {
    std::vector<std::string> committed, pending;
    std::vector<uint32_t> pending_runs;   // parallel to `pending`: transcripts in a row with that word; 1 if missing
    std::vector<size_t> committed_starts; // parallel to `committed`; 0 when unavailable
    std::vector<size_t> committed_ends;   // parallel to `committed`; 0 when unavailable
    bool typed = false;                   // anything typed this session, so the next text needs a leading space
};

std::vector<std::string> split_words(std::string_view text);
// Equal up to ASCII case and leading/trailing punctuation, so "Bad" and "bad?" agree.
bool same_word(std::string_view a, std::string_view b);
// Returns the text to type for `hypothesis`, the window's newest transcript. Its words after the committed ones
// (found by their last words, so an earlier word that splits or merges does not shift them) that also start the
// pending words of the previous transcript are typed. `hold_words` words are held back at the tail (e.g. 1 during
// active speech and on a brief clause pause, 0 when settled at utterance end).
// When the last committed word itself is gone (the model rewrote "twenty eight dollars" into "$28" after "twenty" was
// typed), typing resumes no later than the first word ending more than 500 ms past the committed audio and no later
// than the pending words: such a word is typed in full rather than dropped, at the cost of repeating its typed part.
std::string commit(Agreement &state, std::string_view hypothesis, bool settled = false);
std::string commit(Agreement &state, const std::vector<std::string> &words, const std::vector<size_t> &ends,
                   bool settled = false);
// A held word is typed once `min_runs` consecutive transcripts had it (see Agreement::pending_runs).
std::string commit(Agreement &state, const std::vector<Word> &words, size_t hold_words, size_t min_runs = 2);
// Drops committed words ending at or before `cut_sample` and shifts remaining timestamps by `-cut_sample`.
size_t trim_committed(Agreement &state, size_t cut_sample);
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
inline bool operator==(const HudWord &a, const HudWord &b) {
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
inline bool operator==(const HudSnapshot &a, const HudSnapshot &b) {
    return a.words == b.words && a.decidedness == b.decidedness && a.settling_tail == b.settling_tail;
}

// Pure state machine governing live dictation windowing, VAD pause gating (0% ANE on silence), inter-word
// quiet-point trimming, and rolling HUD display text. Shared identically by the daemon and eval-stream.
class LiveStream {
  public:
    static constexpr size_t min_window = stream_rate * 32 / 100;       // 320 ms before the first tick is planned
    static constexpr size_t clause_pause = stream_rate * 60 / 100;     // 600 ms -> hold 1 word (avoid premature '.')
    static constexpr size_t utterance_pause = stream_rate * 90 / 100;  // 900 ms -> settle final word, keep context
    static constexpr size_t timed_window_limit = stream_rate * 70 / 10; // 7.0 s (+240 ms pad <= 8.8 s ANE bucket)
    static constexpr size_t timed_context = stream_rate * 28 / 10;      // 2.8 s spoken anchor context
    static constexpr size_t right_horizon = stream_rate * 35 / 100;     // 350 ms active-speech right context
    // A word the model gives at least fast_confidence, followed by another such word, needs only this much.
    static constexpr size_t fast_horizon = stream_rate * 20 / 100; // 200 ms
    static constexpr float fast_confidence = 0.9f;
    static constexpr size_t live_tick_ms = 100;     // between two ticks, in the daemon and in eval-stream
    static constexpr size_t active_agreement = 3;   // transcripts that must agree on a word during active speech
    static constexpr size_t active_hold = 1;        // last words never typed during active speech

    enum class Action : uint8_t { skip, run_words, run_long_cut };

    struct TickPlan {
        Action action = Action::skip;
        size_t hold_words = active_hold;
        size_t cut_at = 0; // valid when action == run_long_cut
        bool active_speech = false;
    };

    size_t offset() const { return offset_; }
    const Agreement &agreement() const { return agreement_; }
    // The transcript held words settle from, in window samples; empty until one aligns and after a long cut.
    const std::vector<Word> &last_hypothesis() const { return last_words_; }
    std::string hud_pending() const;
    // The last `max_committed` typed words and the pending words, for the HUD.
    HudSnapshot hud_snapshot(size_t max_committed = 10) const;

    // Copies `window[0..window_len)` with a 15 ms left fade-in (when offset_ > 0), a 25 ms half-cosine right taper,
    // and a 240 ms zero-silence landing pad so reflect-padding never fabricates mid-syllable edge hallucinations.
    std::vector<float> conditioned_window(const float *window, size_t window_len) const;

    // Inspects `window` (= recorded samples from `offset()` up to current sample count `offset_ + window_len`).
    // May advance `offset()` when discarding pure leading/excess silence or settle cached words at utterance_pause.
    TickPlan plan_tick(const float *window, size_t window_len, std::string &settled_text);

    // Applies fresh word-timed transcription for the window, as the last plan_tick() planned it (active speech until
    // the first plan); returns newly committed text to type and trims window cleanly at an inter-word quietest point
    // when > timed_window_limit. A transcription that does not contain the committed anchor types nothing and
    // replaces neither the pending words nor the hypothesis cached for settling.
    std::string apply_words(const float *window, size_t window_len, std::vector<Word> timed, size_t hold_words);

    // Applies fallback long-window cut transcription for [0, cut_at) and advances offset by cut_at; committed words
    // carried past the cut get their timestamps moved to the new window origin.
    std::string apply_long_cut(std::string_view head_text, size_t cut_at);

    // True if `tail` contains new un-evaluated speech beyond what `plan_tick`/`apply_words` already processed. A
    // session in which the gate never opened is double-checked by the model when its last >= 200 ms hold any sample
    // of at least 0.002, so a soft or short utterance is not dropped unheard.
    bool needs_finish_asr(const float *tail, size_t tail_len) const;
    // Emits remaining uncommitted words (either from `final_text` when `needs_finish_asr` was true, or from cache).
    // A `final_text` that is empty or holds neither the committed anchor nor the pending words settles from cache too.
    std::string finish(std::optional<std::string_view> final_text = std::nullopt);

  private:
    void trim_if_needed(const float *window, size_t window_len);
    void append_hud_committed(const std::string &newly_typed);

    Agreement agreement_{};
    std::vector<Word> last_words_; // the hypothesis `agreement_.pending` is the tail of
    std::vector<std::string> hud_committed_;
    float decidedness_ = 1.f; // of `agreement_.pending`; 1 when nothing is pending
    size_t offset_ = 0;
    size_t seen_len_ = 0;
    size_t last_eval_end_ = 0; // absolute sample index of the end of the last ASR pass
    bool speech_started_ = false;
    bool active_speech_ = true; // the last planned tick was not in a clause pause
    bool tail_dropped_ = false; // the last transcripts lost untyped words: the final pass must run
    bool clause_settled_ = false;
    bool utterance_settled_ = false;
};
} // namespace dictate
