#pragma once
#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

// Live dictation re-transcribes a growing window of the recording every tick and types only what two consecutive
// transcripts agree on (LocalAgreement-2). Typed text is never taken back.
namespace dictate {
inline constexpr size_t stream_rate = 16000;
// A window longer than this is cut, so every tick stays one encoder pass of at most 30 s.
inline constexpr size_t window_limit = 22 * stream_rate;

// The words of the current window: those already typed (with optional end timestamps in window samples) and those of
// its last transcript that follow them.
struct Agreement {
    std::vector<std::string> committed, pending;
    std::vector<size_t> committed_ends; // parallel to `committed`; 0 when timestamps are unavailable
    bool typed = false;                 // anything typed this session, so the next text needs a leading space
};

std::vector<std::string> split_words(std::string_view text);
// Equal up to ASCII case and leading/trailing punctuation, so "Bad" and "bad?" agree.
bool same_word(std::string_view a, std::string_view b);
// Returns the text to type for `hypothesis`, the window's newest transcript. Its words after the committed ones
// (found by their last words, so an earlier word that splits or merges does not shift them) that also start the
// pending words of the previous transcript are typed. When `settled` is false, the last word is held back because it
// may still be cut off mid-speech; when `settled` is true (trailing speech pause), the agreed last word is emitted.
std::string commit(Agreement &state, std::string_view hypothesis, bool settled = false);
std::string commit(Agreement &state, const std::vector<std::string> &words, const std::vector<size_t> &ends,
                   bool settled = false);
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
} // namespace dictate
