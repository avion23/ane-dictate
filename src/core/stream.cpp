#include "core/stream.hpp"

#include "core/audio_io.hpp"
#include "core/transcript.hpp"
#include "core/utf8.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <utility>

namespace dictate {
namespace {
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

template <class Transcript>
size_t watermark_index(const Transcript &words, size_t frontier) {
    if (frontier == 0 || !words.timed() || words.size() == 0 || words.end(words.size() - 1) == 0)
        return 0;
    size_t idx = 0;
    for (size_t i = 0; i < words.size(); ++i) {
        const size_t e = words.end(i);
        if (e > 0 && e <= frontier)
            idx = i + 1;
    }
    return idx;
}

// Where `prefix`, transcribed separately, ends in `words`: the position after the best match of its last `anchor`
// words within `slack` of prefix.size(). Strict contiguous suffix matches rank highest, while positional matches
// across the anchor window still anchor alignment if the final committed word was revised; nearest wins ties.
// When `min_frontier` is active, anchor endpoints behind the committed watermark are excluded unless no feasible
// anchor exists past it (in which case `tail` is never claimed so typing never re-emits words with e_i <= frontier).
template <class Transcript>
Match locate(const Words &prefix, const Transcript &words, const std::vector<size_t> *prefix_ends = nullptr,
             const std::vector<size_t> *prefix_starts = nullptr, size_t min_frontier = 0) {
    const size_t m = prefix.size();
    Match best{std::min(m, words.size()), 0, 0, false};
    const size_t last = std::min(words.size(), m + slack);
    if (m == 0 || last == 0)
        return best;
    const bool check_times = prefix_ends && !prefix_ends->empty() && prefix_ends->back() > 0 && words.timed() &&
                             words.size() > 0 && words.end(words.size() - 1) > 0;
    const bool check_starts = check_times && prefix_starts && !prefix_starts->empty() && words.has_starts();
    const size_t first = m > slack && m - slack <= last ? m - slack : 1;
    const size_t tail_frontier = min_frontier > back_time_slack ? (min_frontier - back_time_slack) : 0;
    const size_t f_idx =
        (min_frontier > 0 && words.timed() && words.size() > 0 && words.end(words.size() - 1) > 0)
            ? watermark_index(words, tail_frontier)
            : 0;
    const auto score_range = [&](size_t lo, size_t hi, bool allow_tail) {
        if (lo > hi)
            return;
        for (size_t end = lo; end <= hi; ++end) {
            const size_t len = std::min({anchor, m, end});
            size_t suffix = 0, matches = 0;
            bool unbroken = true;
            for (size_t k = 0; k < len; ++k) {
                bool time_ok = true;
                if (check_times) {
                    const size_t idx = m - 1 - k;
                    const size_t widx = end - 1 - k;
                    const size_t ce = idx < prefix_ends->size() ? (*prefix_ends)[idx] : 0;
                    const size_t we = words.end(widx);
                    if (ce > 0 && we > 0) {
                        const size_t end_diff = we >= ce ? we - ce : ce - we;
                        time_ok = end_diff <= anchor_time_slack;
                        // Onset-anchored backends (e.g. Cohere L2 cross-attention) define end_sample as the next word's
                        // onset once a word follows a pause, so end_sample jumps across the pause while start_sample stays
                        // pinned to the word's acoustic onset. Accept matching onset when end_sample expanded over a pause.
                        if (!time_ok && check_starts && idx < prefix_starts->size()) {
                            const size_t cs = (*prefix_starts)[idx];
                            const size_t ws = words.start(widx);
                            if (ws < ce && we > cs && ((cs > 0 && ws > 0) || (idx == 0 && widx == 0))) {
                                const size_t start_diff = ws >= cs ? ws - cs : cs - ws;
                                time_ok = start_diff <= anchor_time_slack;
                            }
                        }
                        if (time_ok && k == 0 && min_frontier > 0 && check_starts && idx < prefix_starts->size()) {
                            const size_t cs = (*prefix_starts)[idx];
                            const size_t ws = words.start(widx);
                            const bool prev_covered_tail =
                                widx > 0 && words.end(widx - 1) >= min_frontier &&
                                (idx == 0 || words.start(widx - 1) >= cs ||
                                 !same_word(prefix[idx - 1], words.text(widx - 1)));
                            if (prev_covered_tail && cs < ce && ce <= min_frontier && ws >= min_frontier)
                                time_ok = false;
                        }
                    }
                }
                if (time_ok && same_word(prefix[m - 1 - k], words.text(end - 1 - k))) {
                    ++matches;
                    if (unbroken)
                        ++suffix;
                } else {
                    unbroken = false;
                }
            }
            const size_t rank = (allow_tail ? suffix : 0) * (anchor + 1) + matches;
            const auto distance = [m](size_t e) { return e > m ? e - m : m - e; };
            if (rank > best.rank || (rank && rank == best.rank && distance(end) < distance(best.end)))
                best = {end, matches, rank, allow_tail && suffix > 0};
        }
    };
    const size_t primary_lo = std::max(first, f_idx);
    if (primary_lo <= last) {
        score_range(primary_lo, last, true);
        if (best.score > 0)
            return best;
    }
    if (f_idx > first)
        score_range(first, std::min(last, f_idx - 1), false);
    return best;
}

// Where the held words start in `words`: the index nearest `hint`, within `slack`, at which `words` continue with the
// first two of them (the first one if it is the only one held or the last of `words`), never jumping > back_time_slack
// behind already-committed audio `min_frontier`.
template <class Transcript>
std::optional<size_t> locate_held(const Words &pending, const Transcript &words, size_t hint, size_t min_frontier = 0) {
    if (pending.empty())
        return std::nullopt;
    const bool check_times = min_frontier > 0 && words.timed() && words.size() > 0 && words.end(words.size() - 1) > 0;
    const auto starts_at = [&](size_t j) {
        if (j >= words.size())
            return false;
        if (check_times && words.end(j) > 0 && words.end(j) + back_time_slack < min_frontier)
            return false;
        return same_word(words.text(j), pending[0]) &&
               (pending.size() < 2 || j + 1 == words.size() || same_word(words.text(j + 1), pending[1]));
    };
    for (size_t d = 0; d <= slack; ++d) {
        if (starts_at(hint + d))
            return hint + d;
        if (d && d <= hint && starts_at(hint - d))
            return hint - d;
    }
    return std::nullopt;
}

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

// Where typing resumes in `words`, the newest transcript of the window: after the committed words. nullopt when `words` hold neither an established (>= 2 words) committed anchor nor the held
// words, so nothing places them.
template <class Transcript> std::optional<size_t> resume_point(const Agreement &state, const Transcript &words) {
    if (words.size() == 0 && (!state.committed.empty() || !state.pending.empty()))
        return std::nullopt;
    const size_t last_end = state.committed_ends.empty() ? 0 : state.committed_ends.back();
    const size_t frontier = std::max(last_end, state.typed_end);
    const bool has_times = words.timed() && frontier > 0 && words.size() > 0 && words.end(words.size() - 1) > 0;
    // Only skip past omitted spans when recover_anchor shrank committed_ends (>500 ms) behind typed_end.
    const bool omitted_gap = has_times && state.typed_end > last_end + frontier_slack;
    const size_t f_idx = has_times ? watermark_index(words, frontier) : 0;
    const auto enforce_frontier = [&](size_t idx) {
        if (!has_times)
            return idx;
        idx = std::max(idx, f_idx);
        if (omitted_gap) {
            while (idx < words.size() && words.end(idx) > 0 &&
                   (words.start(idx) + words.end(idx)) / 2 <= state.typed_end)
                ++idx;
        }
        return idx;
    };
    const Match loc = locate(state.committed, words, (has_times && last_end > 0) ? &state.committed_ends : nullptr,
                             (has_times && last_end > 0) ? &state.committed_starts : nullptr,
                             has_times ? frontier : 0);
    if (state.committed.empty())
        return enforce_frontier(loc.end);
    if (loc.tail) {
        // When no unanchored recovery gap lies ahead of committed.back() (state.typed_end <= last_end), frontier
        // came from committed.back()'s own right-edge end_sample on the previous tick. Once more right-context audio
        // arrives, Cohere refines that anchored word's end_sample leftward by up to 1-4 frames (back_time_slack) and
        // places the next newly spoken word inside [new_anchor_end, old_frontier]. Anchor the watermark to the
        // matched word's updated end_sample (unless words[loc.end] is an immediate duplicate of committed.back()
        // still inside frontier) so right-edge timestamp shrinkage never deletes the following word.
        if (has_times && !omitted_gap && state.typed_end <= last_end && loc.end > 0 && loc.end <= words.size()) {
            const size_t anchored_end = words.end(loc.end - 1);
            const bool dup_at_frontier = loc.end < words.size() &&
                                         same_word(words.text(loc.end), state.committed.back()) &&
                                         words.end(loc.end) <= frontier;
            if (!dup_at_frontier && anchored_end > 0 && anchored_end + back_time_slack >= frontier) {
                const size_t shrunk_frontier =
                    std::min(frontier, std::max(anchored_end, frontier > back_time_slack ? frontier - back_time_slack : 0));
                return std::max(loc.end, watermark_index(words, shrunk_frontier));
            }
        }
        return enforce_frontier(loc.end);
    }
    const auto held = locate_held(state.pending, words, loc.end, has_times ? frontier : 0);
    // Held words at the very start mean the transcript dropped the committed speech altogether: a glitch, and its
    // first word is cased as a sentence start. However, a word whose onset lies strictly >500 ms beyond the committed
    // watermark is clearly future speech and must never be discarded solely by |committed|.
    if (loc.score == 0 && state.committed.size() >= 2) {
        if (held && *held > 0)
            return enforce_frontier(*held);
        if (has_times && words.start(0) > frontier + frontier_slack)
            return enforce_frontier(0);
        return std::nullopt;
    }
    size_t from = loc.end;
    if (has_times) {
        size_t covered = 0;
        while (covered < from) {
            if (words.end(covered) <= frontier + frontier_slack) {
                ++covered;
                continue;
            }
            if (words.has_starts() && covered + 1 == from && words.start(covered) <= frontier + frontier_slack &&
                (same_word(words.text(covered), state.committed.back()) ||
                 (words.start(covered) < frontier && covered + 1 < words.size() &&
                  words.end(covered) == words.start(covered + 1)))) {
                ++covered;
                continue;
            }
            break;
        }
        from = covered;
    }
    const size_t res = held ? std::min(from, *held) : from;
    size_t out = enforce_frontier(res);
    if (has_times && words.has_starts() && out < words.size() && !state.committed.empty() &&
        same_word(words.text(out), state.committed.back())) {
        const size_t last_start = state.committed_starts.empty() ? 0 : state.committed_starts.back();
        const size_t ws = words.start(out);
        const size_t we = words.end(out);
        if (intervals_compete(last_start, frontier, ws, we))
            ++out;
    }
    return out;
}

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

// Types words[from, to) and appends them (with their start/end timestamps) to the committed words. Punctuation held
// back before is typed first, as words[from - 1] has it now, when a word follows it or `tail` closes it.
template <class Transcript>
std::string emit(Agreement &state, const Transcript &words, size_t from, size_t to, Tail tail = Tail::keep) {
    const bool had_open_tail = state.open_tail;
    std::string text;
    if (state.open_tail && (to > from || tail == Tail::close)) {
        if (from > 0 && from <= words.size() && !state.committed.empty() &&
            same_word(words.text(from - 1), state.committed.back())) {
            const auto punct = trailing_punct(words.text(from - 1));
            if (!punct.empty()) {
                text += punct;
                state.committed.back().append(punct);
            }
        }
        state.open_tail = false;
    }
    for (size_t i = from; i < to; ++i) {
        if (state.typed || !text.empty())
            text += ' ';
        std::string_view word = words.text(i);
        if (tail == Tail::open && i + 1 == words.size()) {
            word.remove_suffix(trailing_punct(word).size());
            state.open_tail = true;
        }
        std::string emitted_word(word);
        if (i == from && !had_open_tail && !state.committed.empty() &&
            ends_with_sentence_stop(state.committed.back()) && from > 0 && from <= words.size() &&
            !ends_with_sentence_stop(words.text(from - 1)) && !emitted_word.empty() &&
            emitted_word.front() >= 'a' && emitted_word.front() <= 'z') {
            emitted_word.front() = static_cast<char>(emitted_word.front() - ('a' - 'A'));
        }
        text += emitted_word;
        state.committed.push_back(std::move(emitted_word));
        state.committed_starts.push_back(words.start(i));
        state.committed_ends.push_back(words.end(i));
        state.typed_end = std::max(state.typed_end, words.end(i));
    }
    state.typed = state.typed || !text.empty();
    return text;
}

struct CommitResult {
    std::string text;
    size_t from = 0;
    size_t emitted = 0;
};

// The text typed for `words`, or nullopt (state untouched) when nothing places them after the committed words. Word
// i is typed once `min_runs(i)` consecutive transcripts, this one included, had it at its place after the committed
// words, and every word before it is typed.
template <class Transcript, class MinRuns>
std::optional<CommitResult> commit_each(Agreement &state, const Transcript &words, size_t hold,
                                        const MinRuns &min_runs, Tail tail = Tail::keep) {
    // If an established anchor completely vanishes in a transient hypothesis, wait for the next tick rather than
    // blindly skipping `committed.size()` words into the middle of new speech.
    const auto resume = resume_point(state, words);
    if (!resume)
        return std::nullopt;
    const size_t from = *resume;
    const size_t avail = words.size() > from + hold ? words.size() - from - hold : 0;
    const size_t rest = words.size() - std::min(from, words.size());
    // The pending words this transcript repeats, and how many transcripts in a row then had word i.
    const size_t n = std::min(state.pending.size(), rest);
    size_t matched = 0;
    while (matched < n && same_word(state.pending[matched], words.text(from + matched)))
        ++matched;
    const auto run = [&](size_t i) { return (i < state.pending_runs.size() ? state.pending_runs[i] : 1u) + 1u; };
    size_t agreed = 0;
    while (agreed < std::min(matched, avail) && run(agreed) >= min_runs(from + agreed))
        ++agreed;
    auto text = emit(state, words, from, from + agreed, tail);
    const size_t first = from + agreed;
    // A repeated word that stays pending keeps its run; one that is new or follows a changed word starts at 1.
    // Reuse state.pending_runs storage in-place (agreed + k >= k prevents overwriting unread entries).
    const size_t new_pending = words.size() - std::min(first, words.size());
    const size_t keep_runs = matched > agreed ? (matched - agreed) : 0;
    const size_t old_runs_sz = state.pending_runs.size();
    if (old_runs_sz < new_pending)
        state.pending_runs.resize(new_pending, 1u);
    for (size_t k = 0; k < keep_runs; ++k) {
        const size_t src = agreed + k;
        state.pending_runs[k] = (src < old_runs_sz ? state.pending_runs[src] : 1u) + 1u;
    }
    if (new_pending > keep_runs) {
        std::fill(state.pending_runs.begin() + std::ptrdiff_t(keep_runs),
                  state.pending_runs.begin() + std::ptrdiff_t(new_pending), 1u);
    }
    state.pending_runs.resize(new_pending);
    // Assigned word by word, so the strings already held keep their storage.
    state.pending.resize(words.size() - first);
    for (size_t i = first; i < words.size(); ++i)
        state.pending[i - first] = words.text(i);
    return CommitResult{std::move(text), from, agreed};
}

// The same with one `min_runs` for every word.
template <class Transcript>
std::optional<std::string> commit_impl(Agreement &state, const Transcript &words, size_t hold, size_t min_runs,
                                       Tail tail = Tail::keep) {
    auto res = commit_each(state, words, hold, [min_runs](size_t) { return min_runs; }, tail);
    if (!res)
        return std::nullopt;
    return std::move(res->text);
}

bool matches_words_suffix(const std::vector<Word> &hyp, const Words &suffix) {
    if (suffix.size() > hyp.size())
        return false;
    const size_t off = hyp.size() - suffix.size();
    for (size_t i = 0; i < suffix.size(); ++i)
        if (!same_word(hyp[off + i].text, suffix[i]))
            return false;
    return true;
}

template <class Transcript>
bool matches_words_seq(const Transcript &a, const std::vector<Word> &b) {
    if (a.size() != b.size())
        return false;
    for (size_t i = 0; i < b.size(); ++i)
        if (!same_word(a.text(i), b[i].text))
            return false;
    return true;
}

std::string settle_from_cache(Agreement &state, const std::vector<Word> &last_words) {
    if (last_words.empty())
        return {};
    if (matches_words_suffix(last_words, state.pending)) {
        const size_t r_cache = last_words.size() - state.pending.size();
        std::string text = emit(state, TimedWords{last_words}, r_cache, last_words.size(), Tail::close);
        state.pending.clear();
        state.pending_runs.clear();
        return text;
    }
    if (auto committed = commit_impl(state, TimedWords{last_words}, 0, 2, Tail::close))
        return std::move(*committed);
    if (!state.pending.empty() && state.pending.size() <= last_words.size()) {
        const size_t from = last_words.size() - state.pending.size();
        std::string text = emit(state, TimedWords{last_words}, from, last_words.size(), Tail::close);
        state.pending.clear();
        state.pending_runs.clear();
        return text;
    }
    return {};
}

// Compile-time cos(pi * i / n) for 0 <= i <= n using symmetry onto [0, pi/2] and a 9-term FP64 Maclaurin series
// (max error < 4.1e-13 in double -> < 0.5 ULP in float, eliminating runtime Magic Static locks on fade tables).
constexpr double cos_pi_ratio(size_t i, size_t n) noexcept {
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
constexpr float fade_gain(size_t i, size_t n, float sign) noexcept {
    return float(0.5 * (1.0 + double(sign) * cos_pi_ratio(i, n)));
}

template <size_t N> constexpr std::array<float, N> fade_table(float sign) noexcept {
    std::array<float, N> gains{};
    for (size_t i = 0; i < N; ++i)
        gains[i] = fade_gain(i, N, sign);
    return gains;
}

// Multiplies x[0, n) by an n-sample fade: from the table when it is the full-length one, computed for a window
// shorter than the fade.
template <size_t N> void apply_fade(float *x, size_t n, const std::array<float, N> &full, float sign) {
    if (n == N) {
        for (size_t i = 0; i < N; ++i)
            x[i] *= full[i];
        return;
    }
    for (size_t i = 0; i < n; ++i)
        x[i] *= fade_gain(i, n, sign);
}

void clear_words(Agreement &state) {
    state.committed.clear();
    state.committed_starts.clear();
    state.committed_ends.clear();
    state.typed_end = 0;
    state.pending.clear();
    state.pending_runs.clear();
    state.open_tail = false;
}

void drop_committed_prefix(Agreement &state, size_t count) {
    const size_t n = std::min(count, state.committed.size());
    state.committed.erase(state.committed.begin(), state.committed.begin() + std::ptrdiff_t(n));
    if (count <= state.committed_starts.size())
        state.committed_starts.erase(state.committed_starts.begin(),
                                     state.committed_starts.begin() + std::ptrdiff_t(count));
    else
        state.committed_starts.clear();
    if (count <= state.committed_ends.size())
        state.committed_ends.erase(state.committed_ends.begin(),
                                   state.committed_ends.begin() + std::ptrdiff_t(count));
    else
        state.committed_ends.clear();
    if (state.committed.empty())
        state.open_tail = false;
}

void shift_committed_origin(Agreement &state, size_t cut_sample) noexcept {
    for (size_t &start : state.committed_starts)
        start = start > cut_sample ? start - cut_sample : 0;
    for (size_t &end : state.committed_ends)
        end = end > cut_sample ? end - cut_sample : 0;
    state.typed_end = state.typed_end > cut_sample ? state.typed_end - cut_sample : 0;
}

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

} // namespace

// Symmetric first/last sustained speech-level boundaries in window[0, n) (pure, zero-alloc for <= 10.24 s, single
// statistics pass).
// `first`: start of the first >= 20 ms sustained speech span above speech gate, onset_ratio * room_floor, and
// ambient_tail_ratio * window RMS (falling back to leading_mute_offset when window[lead, n) is uniformly audible).
// `last`: end of the last >= 30 ms sustained speech span above speech gate, onset_ratio * 1.10 * room_floor (Martin
// minimum-statistics bias correction), ambient_tail_ratio * window RMS, and min(ambient_tail_ratio * peak_60ms_rms,
// 2x ambient_ceiling_rms), so steady/unsteady room noise up to -37 dBFS cannot masquerade as speech while soft
// trailing words and severe 0 dB noise (returning 0) remain safe.
VoicedSpan voiced_span(const float *window, size_t n) {
    constexpr size_t cell = stream_rate / 100; // 10 ms (160 samples)
    constexpr size_t run = 6;                  // 60 ms min/max RMS statistics window
    constexpr double min_stat_bias = 1.10;     // +0.8 dB Martin minimum-statistics bias correction
    if (!window || n < 2 * cell)
        return {};
    const size_t lead = leading_mute_offset(window, n);
    if (lead + 2 * cell > n)
        return {};
    const size_t cells = (n - lead) / cell;
    std::array<double, 1024> stack_vars;
    std::vector<double> heap_vars;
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

    VoicedSpan out{};
    const double first_thresh =
        std::max({audio::speech_gate_rms, audio::onset_ratio * floor, audio::ambient_tail_ratio * win_rms});
    const double first_min_var = first_thresh * first_thresh;
    bool prev_loud = false;
    for (size_t c = 0; c < cells; ++c) {
        const bool loud = vars[c] >= first_min_var;
        if (prev_loud && loud) {
            out.first = lead + (c - 1) * cell;
            break;
        }
        prev_loud = loud;
    }
    if (out.first == 0 && lead > 0 && win_rms >= audio::speech_gate_rms)
        out.first = lead;

    const double ambient_peak_thresh =
        std::min(audio::ambient_tail_ratio * peak_rms, 2.0 * audio::ambient_ceiling_rms);
    const double last_thresh = std::max({audio::speech_gate_rms, audio::onset_ratio * min_stat_bias * floor,
                                         audio::ambient_tail_ratio * win_rms, ambient_peak_thresh});
    const double last_min_var = last_thresh * last_thresh;
    const size_t need_run = cells >= 3 ? 3 : 2;
    size_t loud_run = 0;
    for (size_t c = cells; c-- > 0;) {
        if (vars[c] >= last_min_var) {
            if (++loud_run >= need_run) {
                const size_t end_cell = c + need_run;
                out.last = end_cell == cells ? n : (lead + end_cell * cell);
                break;
            }
        } else {
            loud_run = 0;
        }
    }
    return out;
}

namespace {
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

void clamp_and_repair_timestamps(std::vector<Word> &timed, const float *window, size_t window_len) {
    if (timed.empty() || window_len == 0)
        return;
    for (auto &w : timed) {
        w.start_sample = std::min(w.start_sample, window_len);
        w.end_sample = std::min(w.end_sample, window_len);
    }
    const VoicedSpan voiced = window ? voiced_span(window, window_len) : VoicedSpan{};
    repair_collapsed_timestamps(timed, voiced, window_len);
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

// Upper-surviving-third 10 ms AC RMS after discarding the loudest 15% transient cells (cells * 3 / 20, matching
// trimmed_ac_level so <= 30 ms cafe clinks in 300 ms add zero). For Gaussian/uniform room noise (Chi^2_159 per cell,
// CV ~ 0.112), 0.90x of the 60th-85th percentile cell RMS stays <= 0.94x of the noise RMS, whereas syllable-modulated
// quiet human speech (-34 dBFS, where 50% stop-closure cells dilute trimmed_ac_level by ~2x) retains its voiced
// vowel energy in the 60th-85th percentile band and cleanly exceeds ambient_drop_cap.
double sustained_ac_level(const float *samples, size_t n) {
    constexpr size_t cell = stream_rate / 100; // 10 ms (160 samples)
    const size_t cells = samples ? (n / cell) : 0;
    if (cells == 0)
        return 0.0;
    if (cells < 7)
        return ac_level(samples, n);
    std::array<double, 128> stack_vars{};
    std::vector<double> heap_vars;
    double *vars = stack_vars.data();
    if (cells > stack_vars.size()) {
        heap_vars.resize(cells);
        vars = heap_vars.data();
    }
    for (size_t c = 0; c < cells; ++c)
        vars[c] = cell_variance_10ms(samples + c * cell);
    const size_t drop = (cells * 3) / 20; // top 15% transient trim
    const size_t survive = cells - drop;
    std::nth_element(vars, vars + survive, vars + cells);
    double trimmed_sum = 0.0;
    for (size_t i = 0; i < survive; ++i)
        trimmed_sum += vars[i];
    const double trimmed_rms = std::sqrt(trimmed_sum / double(survive));
    const size_t upper_cnt = std::max<size_t>(1, survive / 3);
    const size_t upper_lo = survive - upper_cnt;
    std::nth_element(vars, vars + upper_lo, vars + survive);
    double upper_sum = 0.0;
    for (size_t i = upper_lo; i < survive; ++i)
        upper_sum += vars[i];
    const double upper_rms = 0.90 * std::sqrt(upper_sum / double(upper_cnt));
    return std::max(trimmed_rms, upper_rms);
}

enum class PauseKind : uint8_t { none, excess, gated };

// Classifies whether window[word_end, window_len) has dropped to the room's noise floor (<= onset_ratio above
// room_floor) for at least `span` samples:
// - `gated`: total RMS also fell <= 0.45x speech_rms (SNR >= +5.95 dB, or digital silence) -> safe to freeze ANE in
//   Phase::paused/settled because resumed speech stands well above the 1.8x amplitude wake gate.
// - `excess`: excess RMS above the bias-corrected noise floor fell <= 0.45x of spoken excess RMS (severe +5/0/-5 dB
//   noise) -> safe to flush held words and close punctuation immediately, while staying in Phase::speech so an
//   amplitude-only wake gate never goes deaf to quieter resumed syllables.
// - `none`: ongoing speech or flat tone with no speech-over-floor separation.
PauseKind model_pause_quiet(const float *window, size_t window_len, size_t word_end, size_t span, double speech_rms,
                            double room_floor, size_t eval_rel = 0, bool check_unheard = false) {
    if (!window || word_end >= window_len || window_len - word_end < span || window_len < span)
        return PauseKind::none;
    const size_t unheard = check_unheard && eval_rel <= window_len ? (window_len - eval_rel) : 0;
    const float *const span_ptr = window + (window_len - span);
    if (is_silent(span_ptr, span) && (!check_unheard || unheard == 0 || is_silent(window + eval_rel, unheard)))
        return PauseKind::gated;
    if (speech_rms <= 0.0)
        return PauseKind::none;
    constexpr double model_pause_drop_ratio = 0.45;
    constexpr double min_speech_floor_ratio = 1.05; // +0.4 dB: flat tones with zero speech-over-floor excess never pause
    constexpr double min_stat_bias = 1.10;          // +0.8 dB Martin minimum-statistics bias correction for 60 ms min RMS
    if (speech_rms <= min_speech_floor_ratio * room_floor)
        return PauseKind::none;
    const double raw_cap = model_pause_drop_ratio * speech_rms;
    const double n_hat = std::min(min_stat_bias * room_floor, room_floor + 0.5 * (speech_rms - room_floor));
    const double cap = std::sqrt(n_hat * n_hat + model_pause_drop_ratio * model_pause_drop_ratio *
                                                     (speech_rms * speech_rms - n_hat * n_hat));
    const size_t recent = std::min(span, LiveStream::word_pause);
    const double recent_level = sustained_ac_level(window + (window_len - recent), recent);
    // Accept trailing audio either near the stationary room floor OR well below speech (-15 dB) at ambient level
    // (<= -37 dBFS), so unsteady room noise / breathing / HVAC wobble whose 60 ms trough dips low never traps the last
    // word, while softer ongoing speech (-24..-34 dBFS) is rejected via sustained_ac_level's 60th-85th percentile band.
    const double ambient_drop_cap = std::min(audio::ambient_tail_ratio * speech_rms, 2.0 * audio::ambient_ceiling_rms);
    const double floor_cap =
        std::max(audio::onset_ratio * std::max(audio::speech_gate_rms, room_floor), ambient_drop_cap);
    if (recent_level > floor_cap)
        return PauseKind::none;
    const double span_level = sustained_ac_level(span_ptr, span);
    if (span_level > floor_cap)
        return PauseKind::none;
    if (span > LiveStream::word_pause) {
        // Guard >= 900 ms utterance settlement against a newly spoken word inside [word_end, window_len - recent)
        // whose 135 ms top-15% trim over 900 ms would otherwise shave off its vowel nucleus (e.g. 'matter.' in +12 dB
        // noise). Each 300 ms sub-window still drops its top 4 cells (40 ms), keeping 30 ms cafe clinks at zero cost.
        constexpr size_t hop_samples = stream_rate * 8 / 100; // 80 ms
        const size_t scan_start = std::max(word_end + hop_samples, window_len - span);
        for (size_t pos = scan_start; pos + LiveStream::word_pause <= window_len; pos += hop_samples) {
            if (sustained_ac_level(window + pos, LiveStream::word_pause) > floor_cap)
                return PauseKind::none;
        }
    }
    if (check_unheard && window_len - word_end >= LiveStream::word_pause) {
        const double pause_floor = std::min(trimmed_ac_level(window + word_end, gate_span),
                                            trimmed_ac_level(window + word_end, LiveStream::word_pause));
        const double wake_cap = audio::floor_headroom * std::max(audio::speech_gate_rms, pause_floor);
        if (recent_level > wake_cap)
            return PauseKind::none;
    }
    const double unheard_level =
        (check_unheard && unheard > 0) ? trimmed_ac_level(window + eval_rel, unheard) : 0.0;
    const double worst = std::max({span_level, recent_level, unheard_level});
    if (worst > cap)
        return PauseKind::none;
    return worst <= raw_cap ? PauseKind::gated : PauseKind::excess;
}
} // namespace

std::vector<std::string> split_words(std::string_view text) {
    Words words;
    for (size_t at = 0;;) {
        at = text.find_first_not_of(" \t\r\n", at);
        if (at == std::string_view::npos)
            return words;
        const size_t end = std::min(text.find_first_of(" \t\r\n", at), text.size());
        words.emplace_back(text.substr(at, end - at));
        at = end;
    }
}

std::string commit(Agreement &state, const std::vector<Word> &words, size_t hold_words, size_t min_runs) {
    return commit_impl(state, TimedWords{words}, hold_words, min_runs).value_or(std::string());
}

std::string commit(Agreement &state, const Words &words, const std::vector<size_t> &ends, bool settled) {
    return commit_impl(state, PlainWords{words, &ends}, settled ? 0 : 1, 2).value_or(std::string());
}

std::string commit(Agreement &state, std::string_view hypothesis, bool settled) {
    const std::vector<size_t> no_ends;
    return commit(state, split_words(hypothesis), no_ends, settled);
}

size_t trim_committed(Agreement &state, size_t cut_sample, size_t drop_end) {
    const size_t retired_end = std::max(cut_sample, drop_end);
    size_t drop = 0;
    while (drop < state.committed.size() && drop < state.committed_ends.size()) {
        const size_t end = state.committed_ends[drop];
        const size_t start = drop < state.committed_starts.size() ? state.committed_starts[drop] : 0;
        if (end <= cut_sample || (start < cut_sample && end <= retired_end))
            ++drop;
        else
            break;
    }
    drop_committed_prefix(state, drop);
    shift_committed_origin(state, cut_sample);
    return drop;
}

std::string flush(Agreement &state, std::string_view final_text) {
    const auto words = split_words(final_text);
    const PlainWords plain{words};
    const size_t from = resume_point(state, plain).value_or(std::min(state.committed.size(), words.size()));
    auto text = emit(state, plain, from, words.size(), Tail::close);
    clear_words(state);
    return text;
}

std::string advance(Agreement &state, std::string_view head) {
    const auto words = split_words(head);
    const auto inside = locate(words, PlainWords{state.committed});
    if (inside.score < std::min<size_t>(2, words.size()))
        return flush(state, head);
    drop_committed_prefix(state, inside.end);
    state.pending.clear();
    state.pending_runs.clear();
    return {};
}

size_t quietest_point(const float *samples, size_t lo, size_t hi) {
    constexpr size_t span = stream_rate / 10;
    if (hi <= lo || hi - lo < span)
        return hi;
    size_t best = hi;
    double least = std::numeric_limits<double>::infinity();
    for (size_t at = lo; at + span <= hi; at += span / 2) {
        double energy = 0;
        for (size_t i = at; i < at + span; ++i)
            energy += double(samples[i]) * samples[i];
        if (energy < least) {
            least = energy;
            best = at + span / 2;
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

std::string LiveStream::hud_pending() const {
    std::string out;
    for (const auto &w : agreement_.pending) {
        if (!out.empty())
            out += ' ';
        out += w;
    }
    return out;
}

void LiveStream::pending_confidences_into(std::vector<float> &out) const {
    const auto &pending = agreement_.pending;
    out.resize(pending.size());
    const bool timed = pending.size() <= last_words_.size();
    const size_t tail = timed ? (last_words_.size() - pending.size()) : 0;
    for (size_t i = 0; i < pending.size(); ++i)
        out[i] = timed ? std::clamp(last_words_[tail + i].confidence, 0.f, 1.f) : 1.f;
}

HudSnapshot LiveStream::hud_snapshot(size_t max_committed) const {
    HudSnapshot snap;
    const size_t first = hud_committed_.size() > max_committed ? hud_committed_.size() - max_committed : 0;
    const auto &pending = agreement_.pending;
    snap.words.reserve(hud_committed_.size() - first + pending.size());
    for (size_t i = first; i < hud_committed_.size(); ++i)
        snap.words.push_back({hud_committed_[i], 1.f, false});
    // The pending words are the last words of last_words_, which carry the confidences.
    const bool timed = pending.size() <= last_words_.size();
    const size_t tail = timed ? last_words_.size() - pending.size() : 0;
    for (size_t i = 0; i < pending.size(); ++i)
        snap.words.push_back({pending[i], timed ? std::clamp(last_words_[tail + i].confidence, 0.f, 1.f) : 1.f, true});
    snap.settling_tail = !pending.empty();
    if (snap.settling_tail)
        snap.decidedness = decidedness_;
    return snap;
}

void LiveStream::append_hud_committed(const std::string &newly_typed) {
    // Text that does not start with a space continues the last typed word: the punctuation held back at a word pause.
    bool glue = !newly_typed.empty() && newly_typed.front() != ' ' && !hud_committed_.empty();
    for (auto &w : split_words(newly_typed)) {
        if (std::exchange(glue, false))
            hud_committed_.back() += w;
        else
            hud_committed_.push_back(std::move(w));
    }
    if (hud_committed_.size() > 32)
        hud_committed_.erase(hud_committed_.begin(), hud_committed_.begin() + std::ptrdiff_t(hud_committed_.size() - 32));
}

bool LiveStream::rest_quiet(const float *window, size_t window_len) const {
    // What the last tick judged is judged again only as far as an onset can hide in it: sound sustained for 50 ms is
    // an onset wherever it lies, so 80 ms of overlap (and never less than the 150 ms silence is judged on) lose none.
    constexpr size_t overlap = stream_rate * 8 / 100;
    const size_t judged = judged_end_ > offset_ ? std::min(window_len, judged_end_ - offset_) : 0;
    const size_t from = std::min(judged > overlap ? judged - overlap : 0, window_len > gate_span ? window_len - gate_span : 0);
    return is_silent(window + from, window_len - from, floor_rms_);
}

bool LiveStream::unheard_quiet(const float *window, size_t window_len) const {
    if (phase_ == Phase::settled || phase_ == Phase::idle)
        return rest_quiet(window, window_len);
    const size_t eval_rel = last_eval_end_ > offset_ ? std::min(window_len, last_eval_end_ - offset_) : 0;
    const size_t unheard = window_len - eval_rel;
    if (unheard == 0)
        return true;
    // Require actual new acoustic evidence inside U = [last_eval_end_, now) so pure zeros/silence padding
    // cannot trigger contextual overlap into old speech and misclassify an omission as a revision.
    if (unheard < stream_rate / 100) {
        double max_abs = 0.0;
        for (size_t i = eval_rel; i < window_len; ++i) {
            const float x = window[i];
            if (std::isfinite(x))
                max_abs = std::max(max_abs, double(std::fabs(x)));
        }
        if (max_abs < double(audio::finish_audible_peak))
            return true;
    } else if (ac_level(window + eval_rel, unheard) < audio::speech_gate_rms) {
        return true;
    } else if (unheard >= gate_span && is_silent(window + eval_rel, unheard)) {
        return true;
    }
    constexpr size_t overlap = stream_rate * 8 / 100;
    const size_t from = std::min(eval_rel > overlap ? eval_rel - overlap : 0,
                                 window_len > gate_span ? window_len - gate_span : 0);
    const size_t span = window_len - from;
    if (is_silent(window + from, span) || trailing_silence(window, window_len, span))
        return true;
    // In rooms louder than -43 dBFS ambient_ceiling_rms where trailing_silence() is false, unheard audio after the
    // last word that sits at the room noise floor (well below speech_rms_) is still quiet, not new speech.
    if (speech_rms_ > 0.0 && env_floor_rms_ >= 0.0 && !last_words_.empty() &&
        window_len > last_words_.back().end_sample) {
        const size_t word_end = std::min(last_words_.back().end_sample, window_len);
        const size_t check_span = std::min(span, window_len - word_end);
        if (check_span >= stream_rate * 6 / 100 &&
            model_pause_quiet(window, window_len, word_end, check_span, speech_rms_, env_floor_rms_, eval_rel, true) !=
                PauseKind::none)
            return true;
    }
    return false;
}

void LiveStream::enter_settled_floor(const float *window, size_t window_len, size_t max_rest_since) {
    decidedness_ = 1.f;
    speech_rms_ = 0.0;
    punct_pass_attempted_ = false;
    phase_ = Phase::settled;
    const size_t tail = std::min(window_len, utterance_pause);
    judged_end_ = offset_ + window_len;
    rest_since_ = std::min(judged_end_ - tail, max_rest_since);
    if (tail > 0 && window) {
        if (const auto amb = ambient_level(window + (window_len - tail), tail)) {
            floor_rms_ = *amb;
        } else {
            const double trimmed_tail = trimmed_ac_level(window + (window_len - tail), tail);
            floor_rms_ = env_floor_rms_ > 0.0
                             ? std::min(trimmed_tail,
                                        audio::floor_headroom * std::max(env_floor_rms_, audio::speech_gate_rms))
                             : trimmed_tail;
        }
    } else {
        floor_rms_ = 0.0;
    }
    floor_cap_ = audio::floor_headroom * floor_rms_;
    env_floor_rms_ = floor_rms_;
    env_floor_end_ = judged_end_;
}

void LiveStream::settle(const float *window, size_t window_len, std::string &settled_text) {
    if (!last_words_.empty()) {
        settled_text = settle_from_cache(agreement_, last_words_);
        append_hud_committed(settled_text);
    }
    enter_settled_floor(window, window_len, std::numeric_limits<size_t>::max());
}

double LiveStream::update_env_floor(const float *window, size_t window_len) {
    size_t lead = leading_mute_offset(window, window_len);
    if (offset_ == 0 && lead == 0 && window_len > HighPassFilter::fade_in_samples + stream_rate * 6 / 100)
        lead = HighPassFilter::fade_in_samples;
    if (!window || lead + stream_rate * 6 / 100 > window_len)
        return env_floor_rms_ >= 0.0 ? env_floor_rms_ : 0.0;
    const double w_floor = noise_floor(window + lead, window_len - lead);
    const size_t now = offset_ + window_len;
    if (env_floor_rms_ < 0.0 || w_floor <= env_floor_rms_) {
        env_floor_rms_ = w_floor;
    } else {
        const size_t elapsed = std::min(now - std::min(env_floor_end_, now), stream_rate);
        const double rise = floor_rise * std::max(env_floor_rms_, audio::speech_gate_rms / audio::onset_ratio) *
                            double(elapsed) / double(stream_rate);
        env_floor_rms_ = std::min(w_floor, env_floor_rms_ + rise);
    }
    env_floor_end_ = now;
    return std::min(w_floor, env_floor_rms_);
}

void LiveStream::rest(const float *window, size_t window_len) {
    const size_t judged_before = std::exchange(judged_end_, offset_ + window_len);
    // The floor follows the room: a quarter of the way to the level of the last 200 ms, when those are ambient. It
    // rises no further than floor_headroom above the level the pause began at, so a sound that swells slowly cannot
    // carry it along: past that it is an onset, and a window of nothing but louder noise idles on a floor of its own.
    // Up it goes by no more than floor_rise a second: a room grows louder over seconds, speech within a syllable,
    // and 200 ms of speech close to the noise are as steady as the noise. A floor that took those in at once would
    // have risen above the speech before the onset was heard. A room that grows louder faster than that opens the
    // gate, and idles on a floor of its own once the model has found no word in it.
    // Down it follows any room, steady or not: a floor is no higher than the level the room has just had. One
    // taken from a sound that has ended since (a breath, a passing car, the noise that opened the gate) would
    // otherwise stay above a room whose noise is not steady, and keep the gate shut to speech below it.
    constexpr size_t span = stream_rate / 5;
    if (window_len >= span) {
        const float *const last = window + (window_len - span);
        const auto ambient = ambient_level(last, span);
        const double level = ambient ? *ambient : ac_level(last, span);
        if (level < floor_rms_) {
            floor_rms_ += 0.25 * (level - floor_rms_);
        } else if (ambient) {
            const size_t elapsed = std::min(judged_end_ - std::min(judged_before, judged_end_), stream_rate);
            const double rise = floor_rise * std::max(floor_rms_, audio::speech_gate_rms / audio::onset_ratio) *
                                double(elapsed) / double(stream_rate);
            floor_rms_ = std::min({floor_rms_ + 0.25 * (level - floor_rms_), floor_rms_ + rise, floor_cap_});
        }
        env_floor_rms_ = floor_rms_;
        env_floor_end_ = judged_end_;
    }
    // Past compact_pause the utterance is no context for what is said next, only a long silent head that makes the
    // model revise it: the window starts over. Dropped words wait for the final pass as long as the window is small.
    if (phase_ == Phase::settled && judged_end_ - rest_since_ >= compact_pause && agreement_.pending.empty() &&
        (!tail_dropped_ || window_len > timed_window_limit)) {
        clear_words(agreement_);
        last_words_.clear();
        decidedness_ = 1.f;
        speech_rms_ = 0.0;
        tail_dropped_ = false;
        punct_pass_attempted_ = false;
        phase_ = Phase::idle;
    }
    if (phase_ != Phase::idle)
        return;
    // Compacting a long pause is not a new session: the gate stays open, and speech resumes on its first audible
    // tick with the pre-roll in front of it, in an empty window.
    if (window_len > pre_roll) {
        offset_ += window_len - pre_roll;
        seen_len_ = pre_roll;
    }
    last_eval_end_ = offset_;
}

LiveStream::TickPlan LiveStream::plan_tick(const float *window, size_t window_len, std::string &settled_text) {
    settled_text.clear();
    if (window_len == seen_len_ || window_len < min_window)
        return {};
    seen_len_ = window_len;

    if (phase_ == Phase::listening) {
        if (is_silent(window, window_len)) {
            if (window_len > 4 * stream_rate) {
                const size_t keep = 2 * stream_rate; // pre-roll: the onset of speech the gate has yet to confirm
                offset_ += window_len - keep;
                seen_len_ = keep;
            }
            return {};
        }
        phase_ = Phase::speech;
    }

    if (phase_ == Phase::settled || phase_ == Phase::idle) {
        // A settled pause costs no model pass while the new audio holds nothing above the floor of the pause.
        if (rest_quiet(window, window_len)) {
            rest(window, window_len);
            return {};
        }
        // An onset is speech until a transcript and the pause after it say otherwise.
        phase_ = Phase::speech;
        active_speech_ = true;
        punct_pass_attempted_ = false;
    } else {
        // A pause counts from the last transcript on: audio no transcript has seen is a pause only as a whole.
        const size_t eval_rel = last_eval_end_ > offset_ ? std::min(window_len, last_eval_end_ - offset_) : 0;
        const size_t unheard = window_len - eval_rel;
        // When the model already verified window[0..eval_rel) holds zero words and the trailing >= ambient_idle_span
        // (covering all unheard audio) is stationary room noise or silence, any opening transient is over: idle on
        // that trailing floor and compact down to pre_roll instead of letting the early transient block ambient_level.
        const size_t ambient_idle_span = floor_rms_ == 0.0 ? stream_rate * 72 / 100 : utterance_pause;
        const size_t idle_tail = std::max(ambient_idle_span, unheard);
        if (eval_rel > 0 && window_len >= idle_tail && !tail_dropped_ && last_words_.empty() &&
            agreement_.committed.empty() && agreement_.pending.empty()) {
            if (const auto level = ambient_level(window + (window_len - idle_tail), idle_tail)) {
                phase_ = Phase::idle;
                floor_rms_ = *level;
                floor_cap_ = audio::floor_headroom * floor_rms_;
                env_floor_rms_ = floor_rms_;
                env_floor_end_ = offset_ + window_len;
                rest_since_ = offset_ + (window_len - idle_tail);
                rest(window, window_len);
                return {};
            }
        }
        // If a word pause opened the tail before terminal punctuation (.?!) resolved, run one final pass on the
        // full utterance pause before settling so trailing '?' or '.' is never lost.
        const bool need_punct_pass =
            !punct_pass_attempted_ && agreement_.open_tail &&
            (last_words_.empty() || trailing_punct(last_words_.back().text).empty()) &&
            window_len >= eval_rel + stream_rate / 5;
        std::optional<bool> word_tail_silent;
        const auto trailing_sil_for = [&](size_t span) -> bool {
            if (span == word_pause) {
                if (!word_tail_silent)
                    word_tail_silent = trailing_silence(window, window_len, word_pause);
                return *word_tail_silent;
            }
            return trailing_silence(window, window_len, span);
        };
        const auto paused_for = [&](size_t pause) { return trailing_sil_for(std::max(pause, unheard)); };
        if (paused_for(utterance_pause)) {
            if (!need_punct_pass) {
                settle(window, window_len, settled_text);
                return {};
            }
            punct_pass_attempted_ = true;
            active_speech_ = false;
            return {Action::run_words, 0, 0, false};
        }
        if (phase_ == Phase::paused) {
            const double room_floor = update_env_floor(window, window_len);
            const auto dropped_below_speech = [&](size_t span) {
                if (last_words_.empty())
                    return false;
                const size_t word_end = std::min(last_words_.back().end_sample, window_len);
                return model_pause_quiet(window, window_len, word_end, span, speech_rms_, room_floor, eval_rel, true) ==
                       PauseKind::gated;
            };
            if (eval_rel > 0 && !last_words_.empty() && window_len >= last_words_.back().end_sample + utterance_pause &&
                (unheard_quiet(window, window_len) || dropped_below_speech(utterance_pause))) {
                if (!need_punct_pass) {
                    settle(window, window_len, settled_text);
                    return {};
                }
                punct_pass_attempted_ = true;
                active_speech_ = false;
                return {Action::run_words, 0, 0, false};
            }
            if (paused_for(word_pause) || dropped_below_speech(word_pause))
                return {};
            phase_ = Phase::speech;
            punct_pass_attempted_ = false;
        }
        active_speech_ = !trailing_sil_for(word_pause);
        // Freeze redundant pre-word-pause ANE ticks (`150..299 ms` silence) once at most active_hold words remain
        // pending, every held word already has LocalAgreement-2 confirmation, and zero speech arrived since `last_eval_end_`.
        if (active_speech_ && eval_rel > 0 && unaligned_ticks_ == 0 && !tail_dropped_ &&
            (last_words_.empty() || window_len < last_words_.back().end_sample + word_pause) &&
            agreement_.pending.size() <= active_hold &&
            std::all_of(agreement_.pending_runs.begin(), agreement_.pending_runs.end(),
                        [](uint32_t runs) { return runs >= fast_agreement; }) &&
            trailing_sil_for(std::max(gate_span, unheard))) {
            return {};
        }
    }

    if (window_len > window_limit) {
        const size_t cut = window_cut(window, window_len, agreement_.committed.size(),
                                      agreement_.committed.size() + agreement_.pending.size());
        return {Action::run_long_cut, 2, cut, true};
    }
    return {Action::run_words, active_speech_ ? active_hold : 0, 0, active_speech_};
}

void LiveStream::rebase(size_t new_offset) {
    if (phase_ != Phase::listening || new_offset <= offset_)
        return;
    offset_ = new_offset;
    seen_len_ = 0;
    last_eval_end_ = new_offset;
    punct_pass_attempted_ = false;
}

void LiveStream::conditioned_window_into(std::vector<float> &out, const float *window, size_t window_len) const {
    constexpr size_t pad_sil = stream_rate * 240 / 1000; // 240 ms (3840 samples)
    static constexpr std::array<float, left_fade> fade_in = fade_table<left_fade>(-1.f);
    static constexpr std::array<float, right_fade> fade_out = fade_table<right_fade>(1.f);

    const size_t total = window_len + pad_sil;
    out.resize(total);
    if (window_len > 0) {
        std::copy_n(window, window_len, out.data());
        if (offset_ > 0)
            apply_fade(out.data(), std::min(window_len, left_fade), fade_in, -1.f);
        const size_t n_out = std::min(window_len, right_fade);
        apply_fade(out.data() + (window_len - n_out), n_out, fade_out, 1.f);
    }
    std::fill_n(out.data() + window_len, pad_sil, 0.f);
}

std::vector<float> LiveStream::conditioned_window(const float *window, size_t window_len) const {
    std::vector<float> out;
    conditioned_window_into(out, window, window_len);
    return out;
}

std::string LiveStream::apply_words(const float *window, size_t window_len, std::vector<Word> timed,
                                    size_t hold_words) {
    return apply_words_impl(window, window_len, std::move(timed), hold_words, nullptr, nullptr, nullptr);
}

std::string LiveStream::apply_words_impl(const float *window, size_t window_len, std::vector<Word> timed,
                                         size_t hold_words, std::vector<Word> *out_repaired, size_t *out_begin,
                                         size_t *out_end) {
    if (window_len == 0 || !window) {
        for (auto &w : timed) {
            w.start_sample = 0;
            w.end_sample = 0;
        }
    }
    clamp_and_repair_timestamps(timed, window, window_len);

    // A word the model is confident of (with clear rival-token lead), followed by a plausible onset word.
    // Written so that a NaN confidence or margin is not.
    const auto sure = [&timed](size_t i) {
        if (!(timed[i].confidence >= fast_confidence && timed[i].margin >= fast_margin && i + 1 < timed.size() &&
              timed[i + 1].confidence >= follower_confidence))
            return false;
        const bool tiny_pair =
            stem(timed[i].text).size() <= 2 && stem(timed[i + 1].text).size() <= 2 &&
            timed[i + 1].end_sample <= timed[i].start_sample + stream_rate * 24 / 100 &&
            (timed[i].end_sample <= timed[i].start_sample + stream_rate * 16 / 100) &&
            (timed[i + 1].end_sample <= timed[i + 1].start_sample + stream_rate * 8 / 100);
        return !tiny_pair;
    };
    // Even when steady room/street noise (>= -43.1 dBFS) or unsteady transients (CV >= 0.5) keep trailing_silence()
    // false, word-end timestamps combined with a real acoustic drop to the room's noise floor (>= ~7 dB below the
    // spoken words' AC RMS and <= onset_ratio above room_floor) tell when speech has stopped for >= word_pause (300 ms)
    // or >= utterance_pause (900 ms), without mistaking ongoing quieter mid-sentence speech for a pause.
    double speech_rms = 0.0;
    if (window && window_len > 0) {
        for (size_t k = timed.size(); k-- > 0 && timed.size() - k <= 2;) {
            if (timed[k].end_sample <= window_len && timed[k].end_sample > timed[k].start_sample + stream_rate / 25)
                speech_rms = std::max(
                    speech_rms, ac_level(window + timed[k].start_sample, timed[k].end_sample - timed[k].start_sample));
        }
    }
    if (speech_rms > 0.0)
        speech_rms_ = speech_rms;
    else if (timed.empty() && agreement_.committed.empty() && agreement_.pending.empty() && !agreement_.open_tail)
        speech_rms_ = 0.0;
    const double room_floor = update_env_floor(window, window_len);
    const size_t last_word_end = !timed.empty() ? timed.back().end_sample : window_len;
    const auto tail_dropped_below_speech = [&](size_t span) {
        if (phase_ != Phase::speech || hold_words > active_hold || timed.empty())
            return PauseKind::none;
        return model_pause_quiet(window, window_len, last_word_end, span, speech_rms, room_floor);
    };
    const PauseKind utt_pause_kind = tail_dropped_below_speech(utterance_pause);
    const PauseKind word_pause_kind =
        utt_pause_kind != PauseKind::none ? utt_pause_kind : tail_dropped_below_speech(word_pause);
    const bool model_utterance_paused = utt_pause_kind != PauseKind::none;
    const bool model_word_paused = word_pause_kind != PauseKind::none;

    // During active speech the words ending inside the right horizon are held back too: the model still revises them
    // as audio arrives. A sure word ending before the fast horizon is the exception, as long as no held word
    // precedes it. Once the model itself confirms >= word_pause of wordless audio after the final word, hold_words
    // drops to 0 so the final word is never trapped pending in noisy environments. Even if acoustic pause detection is
    // defeated (e.g. macOS AGC gain-pumping, music, or babble), a final word >= tail_release_age past its spoken end
    // releases once tail_release_runs consecutive transcripts agree on it, using Tail::open while staying in speech.
    const bool mature_tail_release =
        active_speech_ && !model_word_paused && hold_words <= active_hold && !timed.empty() &&
        timed.back().end_sample > 0 && window_len >= timed.back().end_sample + tail_release_age;
    // Defense-in-depth when neither acoustic pause nor end_sample age fires (e.g. constant babble/AGC plus a broken
    // model end_sample tracking window_len): if a single trailing word stayed identical for >= stuck_tail_runs ticks
    // past its onset + tail_release_age, release it with Tail::open so it can never remain trapped indefinitely.
    constexpr size_t stuck_tail_runs = 8; // 640 ms at 80 ms/tick
    const bool stuck_tail_release =
        active_speech_ && !model_word_paused && !mature_tail_release && hold_words <= active_hold && !timed.empty() &&
        timed.back().end_sample > 0 && window_len >= timed.back().start_sample + tail_release_age &&
        agreement_.pending.size() == 1 && !agreement_.pending_runs.empty() &&
        same_word(agreement_.pending[0], timed.back().text) && agreement_.pending_runs[0] + 1u >= stuck_tail_runs;
    const bool tail_release = mature_tail_release || stuck_tail_release;
    const bool cold_uncertain_onset =
        agreement_.committed.empty() && !agreement_.typed && !agreement_.open_tail && !timed.empty() &&
        timed.size() <= 2 && !(timed.front().confidence >= uncertain_confidence);
    size_t effective_hold = (model_word_paused || tail_release) ? 0 : hold_words;
    // Cold-onset language-ID & hallucination guard: when silent pre-roll triggered a tick before 320 ms (4 frames) of
    // actual voiced speech from word 0's onset has arrived and word 0+1 are not already high-confidence (`sure(0)`),
    // keep word 0 tentative on the HUD so 1-syllable cold-BOS ambiguities never freeze; 0 ms steady-state lag.
    if (active_speech_ && !model_word_paused && !tail_release && agreement_.committed.empty() && !timed.empty() &&
        !sure(0) && timed.front().end_sample > 0) {
        const size_t speech_onset =
            timed.front().start_sample > 0 ? timed.front().start_sample : first_voiced_sample(window, window_len);
        if (window_len < speech_onset + onset_speech_span)
            effective_hold = std::max(effective_hold, timed.size());
    }
    // Do not let a 300 ms post-breath pause immediately commit a sub-0.65 cold-onset guess before the >= 640 ms
    // expanded window gets a chance to retract short keyclicks/breaths to empty.
    if (cold_uncertain_onset && !model_utterance_paused && !tail_release &&
        window_len < timed.front().start_sample + stream_rate * 64 / 100) {
        effective_hold = std::max(effective_hold, timed.size());
    }
    if (active_speech_ && !model_word_paused && !stuck_tail_release) {
        size_t tail_words = 0;
        for (size_t i = timed.size(); i-- > 0;) {
            if (timed[i].end_sample == 0)
                continue;
            const size_t age_i = window_len - std::min(window_len, timed[i].end_sample);
            if (age_i >= right_horizon)
                break;
            if (!(age_i >= fast_horizon && sure(i)))
                tail_words = timed.size() - i;
        }
        effective_hold = std::max(effective_hold, tail_words);
    }

    const size_t untyped_before = agreement_.pending.size();
    // Words are typed once consecutive transcripts agree: LocalAgreement-2 (`fast_agreement`) for confident `sure`
    // words and pauses, LocalAgreement-3 (`active_agreement`) for non-sure words during active speech, and 4 ticks for
    // genuinely low-confidence / low-margin guesses (decaying with age so mature words never HoL-block).
    // At a word pause or mature tail release the transcript is typed to its last word, whose punctuation waits for the
    // utterance to end.
    const Tail tail = model_utterance_paused
                          ? Tail::close
                          : ((!active_speech_ || model_word_paused || tail_release) ? Tail::open : Tail::keep);
    const auto word_min_runs = [&](size_t i) -> size_t {
        if (i >= timed.size())
            return fast_agreement;
        if ((!active_speech_ || model_word_paused) && !cold_uncertain_onset)
            return fast_agreement;
        if (mature_tail_release && i + 1 == timed.size())
            return tail_release_runs;
        if (stuck_tail_release && i + 1 == timed.size())
            return stuck_tail_runs;
        const float c = timed[i].confidence;
        const float m = timed[i].margin;
        const bool uncertain = !(c >= uncertain_confidence) || (c < uncertain_margin_conf && !(m >= uncertain_margin));
        const size_t age =
            (timed[i].end_sample > 0 && window_len > timed[i].end_sample) ? (window_len - timed[i].end_sample) : 0;
        if (uncertain) {
            // Decay extra agreement ticks once a word has aged past acoustic lookahead + drift slack so mature
            // low-confidence words never HoL-block subsequent confident words or window trimming.
            if (age < uncertain_decay_start)
                return uncertain_agreement;
            const size_t decay = 1 + (age - uncertain_decay_start) / uncertain_decay_step;
            return uncertain_agreement > fast_agreement + decay ? uncertain_agreement - decay : fast_agreement;
        }
        if (sure(i))
            return fast_agreement;
        return age >= uncertain_decay_start ? fast_agreement : active_agreement;
    };
    if (timed.empty() && agreement_.committed.empty() && !agreement_.open_tail && !agreement_.pending.empty()) {
        ++empty_retraction_ticks_;
        if (decidedness_ < uncertain_confidence || empty_retraction_ticks_ >= 2) {
            clear_words(agreement_);
            last_words_.clear();
            decidedness_ = 1.f;
            speech_rms_ = 0.0;
            tail_dropped_ = false;
            unaligned_ticks_ = 0;
            empty_retraction_ticks_ = 0;
            punct_pass_attempted_ = false;
            last_eval_end_ = offset_ + window_len;
            phase_ = !active_speech_ ? Phase::paused : Phase::speech;
            trim_if_needed(window, window_len);
            if (out_repaired)
                *out_repaired = std::move(timed);
            return {};
        }
    } else if (!timed.empty()) {
        empty_retraction_ticks_ = 0;
    }
    auto aligned = commit_each(agreement_, TimedWords{timed}, effective_hold, word_min_runs, tail);
    if (!aligned) {
        if (punct_pass_attempted_ && timed.empty()) {
            agreement_.open_tail = false;
            punct_pass_attempted_ = false;
            last_eval_end_ = offset_ + window_len;
            phase_ = !active_speech_ ? Phase::paused : Phase::speech;
            trim_if_needed(window, window_len);
            if (out_repaired)
                *out_repaired = std::move(timed);
            return {};
        }
        // The hypothesis lost the committed anchor, so `pending` still belongs to the previous one. Keep that one as
        // the settle cache and leave the pause gates open: the next tick retries instead of settling on this one.
        phase_ = Phase::speech;
        const size_t frontier =
            std::max(agreement_.typed_end, agreement_.committed_ends.empty() ? size_t(0) : agreement_.committed_ends.back());
        const bool has_tail_speech = !agreement_.committed.empty() && window_len > frontier + stream_rate * 3 / 2 &&
                                     !is_silent(window + frontier, window_len - frontier);
        // Code-switch prefix-drop guard: when two consecutive active ticks drop the committed prefix and start after
        // frontier while active speech continues beyond frontier, trim behind frontier so the next tick decodes L2 cleanly.
        if (has_tail_speech && !timed.empty() && timed.front().start_sample > frontier) {
            if (++unaligned_ticks_ >= 2) {
                const size_t lo = std::min(frontier, window_len);
                const size_t hi = std::clamp(timed.front().start_sample, lo, window_len);
                const size_t cut = quietest_point(window, std::max(lo, hi - std::min(hi, pre_roll)), hi);
                clear_words(agreement_);
                last_words_.clear();
                decidedness_ = 1.f;
                punct_pass_attempted_ = false;
                unaligned_ticks_ = 0;
                stalled_tail_ticks_ = 0;
                offset_ += cut;
                seen_len_ = window_len - cut;
                last_eval_end_ = offset_;
                if (out_repaired)
                    *out_repaired = std::move(timed);
                return {};
            }
            trim_if_needed(window, window_len);
            if (out_repaired)
                *out_repaired = std::move(timed);
            return {};
        }
        // A transcript without any word (the model returns none for some windows of clear speech) rewrites nothing.
        const bool lost = !timed.empty() && ++unaligned_ticks_ >= anchor_patience;
        if (lost && recover_anchor(window, window_len, timed))
            aligned = commit_each(agreement_, TimedWords{timed}, effective_hold, word_min_runs, tail);
        if (!aligned) {
            if (!lost)
                trim_if_needed(window, window_len);
            if (out_repaired)
                *out_repaired = std::move(timed);
            return {};
        }
    }
    last_eval_end_ = offset_ + window_len;
    unaligned_ticks_ = 0;
    if (out_begin)
        *out_begin = aligned->from;
    if (out_end)
        *out_end = aligned->from + aligned->emitted;
    const size_t emitted_count = aligned->emitted;
    std::string typed = std::move(aligned->text);
    // The pending words are the last words of `timed`. Their geometric mean confidence, in log space; written so that
    // a NaN confidence takes the floor.
    const size_t pending = agreement_.pending.size();
    double log_conf = 0.0;
    for (size_t i = timed.size() - pending; i < timed.size(); ++i)
        log_conf += std::log(double(timed[i].confidence >= 1e-6f ? std::min(timed[i].confidence, 1.f) : 1e-6f));
    decidedness_ = pending ? float(std::exp(log_conf / double(pending))) : 1.f;
    if (out_repaired) {
        last_words_ = timed;
        *out_repaired = std::move(timed);
    } else {
        last_words_ = std::move(timed);
    }
    // A transcript with fewer untyped words than the one before it dropped speech that was heard: the final pass
    // decides about it, until a later transcript holds untyped words again.
    if (agreement_.pending.size() + emitted_count < untyped_before)
        tail_dropped_ = true;
    else if (!agreement_.pending.empty())
        tail_dropped_ = false;
    if (emitted_count > 0 || !agreement_.pending.empty() || !agreement_.open_tail) {
        punct_pass_attempted_ = false;
    } else if (punct_pass_attempted_ &&
               (last_words_.empty() || trailing_punct(last_words_.back().text).empty())) {
        agreement_.open_tail = false;
        punct_pass_attempted_ = false;
    }
    // A word pause is over for the model once its transcript is typed; an utterance pause (>= 900 ms wordless tail)
    // with all words and trailing punctuation committed enters Phase::settled so loud ambient rooms stop polling ANE.
    // Freeze ANE ticks in Phase::paused/settled only on a `gated` pause (SNR >= +5.95 dB or acoustic trailing_silence),
    // where resumed speech safely clears the 1.8x amplitude wake gate. On an `excess`-only pause (+5/0/-5 dB noise),
    // held words and terminal punctuation already committed above while Phase::speech stays awake for resumed speech.
    if (utt_pause_kind == PauseKind::gated && agreement_.pending.empty() && !agreement_.open_tail && !tail_dropped_) {
        // The pause began where the last word ended, however often a transient woke it since: a pause that began
        // again 900 ms before every clink of a cafe would never reach compact_pause.
        enter_settled_floor(window, window_len, offset_ + last_word_end);
    } else {
        phase_ = ((!active_speech_ || word_pause_kind == PauseKind::gated) && agreement_.pending.empty())
                     ? Phase::paused
                     : Phase::speech;
    }
    append_hud_committed(typed);
    // Code-switch stall guard: when committed speech is followed by >1.5 s of active speech energy beyond frontier
    // and 2 consecutive active ticks stop at/before frontier (yielding 0 new words), trim behind frontier so the next
    // tick decodes cleanly in the new language.
    const size_t stall_frontier =
        std::max(agreement_.typed_end, agreement_.committed_ends.empty() ? size_t(0) : agreement_.committed_ends.back());
    if (emitted_count == 0 && active_speech_ && !agreement_.committed.empty() &&
        window_len > stall_frontier + stream_rate * 3 / 2 && !last_words_.empty() &&
        last_words_.back().end_sample <= stall_frontier + frontier_slack &&
        !is_silent(window + stall_frontier, window_len - stall_frontier)) {
        if (++stalled_tail_ticks_ >= 2) {
            stalled_tail_ticks_ = 0;
            const size_t hi = std::min(stall_frontier, window_len);
            const size_t lo = hi > pre_roll ? hi - pre_roll : 0;
            const size_t cut = lo < hi ? quietest_point(window, lo, hi) : hi;
            if (cut > 0) {
                apply_trim_cut(cut, window_len, stall_frontier);
                last_eval_end_ = offset_;
                return typed;
            }
        }
    } else {
        stalled_tail_ticks_ = 0;
    }

    trim_if_needed(window, window_len);
    return typed;
}

bool LiveStream::recover_anchor(const float *window, size_t window_len, const std::vector<Word> &timed) {
    unaligned_ticks_ = 0;
    stalled_tail_ticks_ = 0;
    const size_t frontier =
        std::max(agreement_.typed_end, agreement_.committed_ends.empty() ? size_t(0) : agreement_.committed_ends.back());
    // The words of the transcript that lie in the typed audio: those whose middle does (timestamps this far from the
    // right edge are steady to a frame or two), or as many words as were typed when no timestamp tells. The held
    // words are untyped wherever they lie.
    size_t covered = 0;
    if (frontier > 0) {
        while (covered < timed.size() && (timed[covered].start_sample + timed[covered].end_sample) / 2 <= frontier)
            ++covered;
        if (covered < timed.size() && !agreement_.committed.empty() &&
            same_word(timed[covered].text, agreement_.committed.back())) {
            const size_t last_start =
                agreement_.committed_starts.empty() ? 0 : agreement_.committed_starts.back();
            const size_t ws = timed[covered].start_sample;
            const size_t we = timed[covered].end_sample;
            const bool adj_dup = ws < frontier && covered + 1 < timed.size() && we == timed[covered + 1].start_sample;
            if (adj_dup || intervals_compete(last_start, frontier, ws, we))
                ++covered;
        }
    } else
        covered = std::min(agreement_.committed.size(), timed.size());
    if (const auto held = locate_held(agreement_.pending, TimedWords{timed}, covered, frontier))
        covered = std::min(covered, *held);
    if (covered > 0 || frontier == 0) {
        // They are what the model calls the typed speech now: they take the place of the committed words, typing
        // nothing, and the words after them are untyped. The end of the typed audio stays where it is, and so does
        // punctuation still owed to its last word.
        const bool open_tail = agreement_.open_tail && covered > 0;
        clear_words(agreement_);
        agreement_.open_tail = open_tail;
        agreement_.typed_end = frontier;
        for (size_t i = 0; i < covered; ++i) {
            agreement_.committed.push_back(timed[i].text);
            agreement_.committed_starts.push_back(std::min(timed[i].start_sample, frontier));
            agreement_.committed_ends.push_back(std::min(timed[i].end_sample, frontier));
        }
        return true;
    }
    // The transcript holds none of the typed speech. With no word left to place it by, a later transcript that holds
    // it again would have it typed again, so the window is cut behind it: at the quietest point before the first
    // word, no further ahead of it than the pre-roll and not inside the typed audio.
    const size_t lo = std::min(frontier, window_len);
    const size_t hi = std::clamp(timed.front().start_sample, lo, window_len);
    const size_t cut = quietest_point(window, std::max(lo, hi - std::min(hi, pre_roll)), hi);
    clear_words(agreement_);
    last_words_.clear();
    decidedness_ = 1.f;
    punct_pass_attempted_ = false;
    offset_ += cut;
    seen_len_ = window_len - cut;
    last_eval_end_ = offset_;
    return false;
}

void LiveStream::apply_trim_cut(size_t cut, size_t window_len, size_t drop_end) {
    const size_t retired_end = std::max(cut, drop_end);
    (void)trim_committed(agreement_, cut, drop_end);
    stalled_tail_ticks_ = 0;

    offset_ += cut;
    seen_len_ = window_len - cut;
    // Keep last_words_ aligned with the trimmed window so pause-settling cache stays valid: the words
    // surviving the cut move to the front, in place. Untimed words (end_sample == 0) are never evicted by sample cut.
    size_t kept = 0;
    for (size_t at = 0; at < last_words_.size(); ++at) {
        Word &w = last_words_[at];
        if (w.end_sample > 0) {
            if (w.end_sample <= cut || (w.start_sample < cut && w.end_sample <= retired_end))
                continue;
            w.start_sample = w.start_sample > cut ? w.start_sample - cut : 0;
            w.end_sample -= cut;
        } else {
            w.start_sample = 0;
        }
        if (kept != at)
            last_words_[kept] = std::move(w);
        ++kept;
    }
    last_words_.resize(kept);
}

void LiveStream::trim_if_needed(const float *window, size_t window_len) {
    // Unsteady wordless room/desk noise (CV >= 0.5 so ambient_level never idles, while ASR finds 0 words):
    // compact at a quietest point once window_len > timed_context (2.8 s), keeping >= min_bucket_context (1.8 s)
    // inside single-pass small encoder buckets instead of drifting to 22 s run_long_cut passes.
    if (!tail_dropped_ && last_words_.empty() && agreement_.committed.empty() && agreement_.pending.empty()) {
        const size_t fast_cap = std::max(timed_context, stream_rate + min_bucket_context);
        if (window_len > fast_cap) {
            const bool sparse_noise = sparse_wordless_noise(window, window_len);
            const size_t wordless_cap = sparse_noise ? fast_cap : single_bucket_limit;
            const size_t wordless_keep = sparse_noise ? min_bucket_context : (timed_window_limit - stream_rate);
            if (window_len > wordless_cap) {
                const size_t lo = std::max(stream_rate, window_len - wordless_cap);
                const size_t cut = quietest_point(window, lo, window_len - wordless_keep);
                if (cut >= stream_rate && window_len - cut >= wordless_keep)
                    apply_trim_cut(cut, window_len);
                return;
            }
        }
    }

    if (window_len <= timed_window_limit)
        return;

    // Adjacent TDT words can share one 80 ms encoder boundary frame (`start_next` up to 1 frame before `end_i`).
    // Never search or cut past `start_next`: the next anchor word's onset may be an unvoiced consonant
    // (f, s, p, t, k, h) quieter than the room, and because `boundary_slack` (80 ms) < `quietest_point`'s 100 ms
    // window, searching up to `end_i > start_next` falls back to `end_i` and clips <= 80 ms off word i + 1.
    constexpr size_t boundary_slack = stream_rate * 8 / 100;
    const auto try_inter_word_cut = [&](size_t min_anchor, size_t min_context) {
        if (agreement_.committed.size() < min_anchor + 1)
            return false;
        for (size_t i = agreement_.committed.size() - (min_anchor + 1);; --i) {
            const size_t end_i = i < agreement_.committed_ends.size() ? agreement_.committed_ends[i] : 0;
            const size_t start_next =
                (i + 1) < agreement_.committed_starts.size() ? agreement_.committed_starts[i + 1] : 0;
            const size_t hi_edge = std::max(end_i, start_next);
            if (end_i > 0 && start_next > 0 && start_next + boundary_slack >= end_i &&
                window_len >= hi_edge + min_context) {
                const size_t hi_search = std::min(window_len, start_next);
                const size_t lo_search = std::min(end_i, hi_search);
                const size_t cut = quietest_point(window, lo_search, hi_search);
                if (cut >= stream_rate) {
                    apply_trim_cut(cut, window_len, end_i);
                    return true;
                }
            }
            if (i == 0)
                break;
        }
        return false;
    };

    // Primary trim past 7.0 s: keep >= 4 committed anchor words and >= 2.8 s of audio context.
    if (try_inter_word_cut(4, timed_context))
        return;

    // Single-bucket guard past 8.4 s (before 8.72 s + 0.24 s pad spills out of encoder_t112 into 2 ANE passes/tick):
    // allow >= 1 committed anchor word with >= 1.8 s context, or trim >= 1.0 s of dead pre-speech air before word 0.
    if (window_len <= single_bucket_limit)
        return;
    if (try_inter_word_cut(1, min_bucket_context))
        return;

    size_t first_start = 0;
    if (!agreement_.committed_starts.empty() && agreement_.committed_starts.front() > 0)
        first_start = agreement_.committed_starts.front();
    else if (!last_words_.empty())
        first_start = last_words_.front().start_sample;
    const size_t min_cut = std::max(stream_rate, window_len - single_bucket_limit);
    if (first_start >= min_cut + pre_roll && window_len + pre_roll >= first_start + min_bucket_context) {
        const size_t cut = quietest_point(window, min_cut, first_start - pre_roll);
        if (cut >= min_cut && window_len - cut <= single_bucket_limit)
            apply_trim_cut(cut, window_len);
    }
}

std::string LiveStream::apply_long_cut(std::string_view head_text, size_t cut_at) {
    std::string typed = advance(agreement_, head_text);
    // Committed words carried past the cut keep their place in the audio: move them to the new window origin.
    shift_committed_origin(agreement_, cut_at);
    append_hud_committed(typed);
    last_words_.clear();
    decidedness_ = 1.f;
    punct_pass_attempted_ = false;
    offset_ += cut_at;
    seen_len_ = 0;
    last_eval_end_ = offset_;
    phase_ = Phase::speech;
    return typed;
}

bool LiveStream::needs_finish_asr(const float *tail, size_t tail_len) const {
    if (phase_ == Phase::listening) {
        // The gate never opened, so no tick ran the model. It gets the last word on anything audible; `tail` is at
        // most the 4 s the closed gate keeps.
        return tail_len >= audio::sample_rate / 5 &&
               std::any_of(tail, tail + tail_len, [](float x) { return std::fabs(x) >= audio::finish_audible_peak; });
    }
    if (tail_len < gate_span || is_silent(tail, tail_len))
        return false;
    if (phase_ == Phase::settled || phase_ == Phase::idle) // tail_dropped_: rest() kept the window for this pass
        return tail_dropped_ || !rest_quiet(tail, tail_len);
    const size_t eval_rel = last_eval_end_ > offset_ ? std::min(tail_len, last_eval_end_ - offset_) : 0;
    const bool owed_open_punct = agreement_.open_tail &&
                                 (last_words_.empty() || trailing_punct(last_words_.back().text).empty()) &&
                                 tail_len > eval_rel;
    if (owed_open_punct)
        return true;
    return !(eval_rel > 0 && agreement_.pending.empty() && !tail_dropped_ && unheard_quiet(tail, tail_len));
}

std::string LiveStream::finish(std::optional<std::string_view> final_text, bool new_speech) {
    std::string typed;
    const bool held = !agreement_.pending.empty() && !last_words_.empty();
    // A final transcript says nothing about the held words, and must not discard them, when it is empty or nothing
    // places it after the committed words (the model returns no words at all for some windows of clear speech), or
    // when it ends inside the held words without having heard more than the transcript that held them (the model
    // omits a last word the window stops right behind). The held words then settle from that transcript instead.
    const auto says_nothing = [&](std::string_view text) {
        const auto words = split_words(text);
        const auto resume = words.empty() ? std::nullopt : resume_point(agreement_, PlainWords{words});
        if (!resume)
            return true;
        const size_t rest = words.size() - std::min(*resume, words.size());
        if (new_speech || rest >= agreement_.pending.size())
            return false;
        for (size_t i = 0; i < rest; ++i)
            if (!same_word(words[*resume + i], agreement_.pending[i]))
                return false; // it replaces a held word: a revision, not an omission
        return true;
    };
    if (final_text.has_value() && !(held && says_nothing(*final_text))) {
        const auto words = split_words(*final_text);
        const PlainWords plain{words};
        if ((held || agreement_.open_tail) && matches_words_suffix(last_words_, agreement_.pending) &&
            matches_words_seq(plain, last_words_)) {
            const size_t r_cache = words.size() - agreement_.pending.size();
            typed = emit(agreement_, plain, r_cache, words.size(), Tail::close);
            clear_words(agreement_);
        } else {
            typed = flush(agreement_, *final_text);
        }
    } else if (!last_words_.empty() && (held || agreement_.open_tail)) {
        typed = settle_from_cache(agreement_, last_words_);
        clear_words(agreement_);
    }
    append_hud_committed(typed);
    last_words_.clear();
    decidedness_ = 1.f;
    punct_pass_attempted_ = false;
    return typed;
}

LiveStream::Step LiveStream::step(const float *window, size_t window_len, const TranscribeSpan &transcribe) {
    Step out;
    const size_t before_offset = offset_;
    const TickPlan plan = plan_tick(window, window_len, out.settled);
    const size_t shift = offset_ > before_offset ? std::min(window_len, offset_ - before_offset) : 0;
    window += shift;
    window_len -= shift;
    out.origin = offset_;
    out.action = plan.action;
    switch (plan.action) {
    case Action::skip:
        break;
    case Action::run_words: {
        conditioned_window_into(conditioned_buf_, window, window_len);
        auto words = transcribe(conditioned_buf_.data(), conditioned_buf_.size(), Pass::tick);
        out.typed = apply_words_impl(window, window_len, std::move(words), plan.hold_words, &out.words,
                                     &out.typed_word_begin, &out.typed_word_end);
        break;
    }
    case Action::run_long_cut: {
        // The model turns a silent head into a hallucinated phrase.
        if (plan.cut_at > 0 && !is_silent(window, plan.cut_at))
            out.words = transcribe(window, plan.cut_at, Pass::long_cut);
        out.typed = apply_long_cut(join_words(out.words), plan.cut_at);
        break;
    }
    }
    return out;
}

LiveStream::Step LiveStream::step(const float *window, size_t window_len, const Transcribe &transcribe) {
    std::vector<float> tmp;
    return step(window, window_len, [&](const float *samples, size_t n, Pass pass) {
        tmp.assign(samples, samples + n);
        return transcribe(tmp, pass);
    });
}

LiveStream::Step LiveStream::finish_with(const float *tail, size_t tail_len, const TranscribeSpan &transcribe) {
    Step out;
    out.origin = offset_;
    if (!needs_finish_asr(tail, tail_len)) {
        out.typed = finish();
        return out;
    }
    const bool new_speech = phase_ == Phase::listening || !unheard_quiet(tail, tail_len);
    out.action = Action::run_words;
    conditioned_window_into(conditioned_buf_, tail, tail_len);
    out.words = transcribe(conditioned_buf_.data(), conditioned_buf_.size(), Pass::finish);
    if (!out.words.empty()) {
        clamp_and_repair_timestamps(out.words, tail, tail_len);
        const TimedWords timed{out.words};
        const auto emit_final_tail = [&](size_t from) {
            out.typed_word_begin = from;
            out.typed_word_end = timed.size();
            out.typed = emit(agreement_, timed, from, timed.size(), Tail::close);
            clear_words(agreement_);
            append_hud_committed(out.typed);
            last_words_.clear();
            decidedness_ = 1.f;
            punct_pass_attempted_ = false;
        };
        const bool held = !agreement_.pending.empty() && !last_words_.empty();
        if ((held || agreement_.open_tail) && matches_words_suffix(last_words_, agreement_.pending) &&
            matches_words_seq(timed, last_words_)) {
            emit_final_tail(timed.size() - agreement_.pending.size());
            return out;
        }
        const auto says_nothing = [&] {
            const auto resume = resume_point(agreement_, timed);
            if (!resume)
                return true;
            const size_t rest = timed.size() - std::min(*resume, timed.size());
            if (new_speech || rest >= agreement_.pending.size())
                return false;
            for (size_t i = 0; i < rest; ++i)
                if (!same_word(timed.text(*resume + i), agreement_.pending[i]))
                    return false;
            return true;
        };
        if (!(held && says_nothing())) {
            const size_t frontier =
                std::max(agreement_.typed_end,
                         agreement_.committed_ends.empty() ? size_t(0) : agreement_.committed_ends.back());
            const size_t fallback = [&] {
                size_t fb = std::min(agreement_.committed.size(), timed.size());
                if (frontier > 0 && timed.end(timed.size() - 1) > 0) {
                    for (size_t i = 0; i < timed.size(); ++i) {
                        if (timed.end(i) > frontier && timed.start(i) > frontier + frontier_slack) {
                            fb = std::min(fb, i);
                            break;
                        }
                    }
                    fb = std::max(fb, watermark_index(timed, frontier));
                }
                return fb;
            }();
            emit_final_tail(resume_point(agreement_, timed).value_or(fallback));
            return out;
        }
        // Timed final pass said nothing about held pending words: settle directly from last_words_ cache rather than
        // re-matching untimed PlainWords (which can falsely drop pending when new_speech is true).
        out.typed = finish(std::nullopt, new_speech);
        return out;
    }
    if (agreement_.committed.empty() && !agreement_.open_tail && !agreement_.pending.empty() &&
        (decidedness_ < uncertain_confidence || empty_retraction_ticks_ >= 1)) {
        clear_words(agreement_);
        last_words_.clear();
        decidedness_ = 1.f;
        tail_dropped_ = false;
        empty_retraction_ticks_ = 0;
        punct_pass_attempted_ = false;
    }
    out.typed = finish(join_words(out.words), new_speech);
    return out;
}

LiveStream::Step LiveStream::finish_with(const float *tail, size_t tail_len, const Transcribe &transcribe) {
    std::vector<float> tmp;
    return finish_with(tail, tail_len, [&](const float *samples, size_t n, Pass pass) {
        tmp.assign(samples, samples + n);
        return transcribe(tmp, pass);
    });
}
} // namespace dictate
