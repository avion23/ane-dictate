#include "core/stream_internal.hpp"

#include "core/audio_io.hpp"
#include "core/transcript.hpp"
#include "core/utf8.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace dictate {
namespace {
using namespace stream_detail;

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


// Skips a single seam echo of `state.committed.back()` at `words[out]` after anchor drift or recovery,
// without swallowing a genuine adjacent repeat already present in `words` itself.
// `allow_shifted_echo` is only enabled when anchor matching failed (`loc.score == 0` via `locate_held`) so
// non-overlapping future repeated words on normal anchored matches (`ws >= frontier`) are never swallowed.
template <class Transcript>
size_t skip_committed_tail_echo(const Agreement &state, const Transcript &words, size_t out,
                                bool allow_shifted_echo = false) {
    if (out >= words.size() || state.committed.empty() || !same_word(words.text(out), state.committed.back()))
        return out;
    if (out > 0 && same_word(words.text(out - 1), state.committed.back()))
        return out;
    const size_t last_end = state.committed_ends.empty() ? 0 : state.committed_ends.back();
    const size_t frontier = std::max(last_end, state.typed_end);
    const bool has_times = words.timed() && frontier > 0 && words.size() > 0 && words.end(words.size() - 1) > 0 &&
                           state.committed_ends.size() >= state.committed.size();
    if (!has_times)
        return out + 1;
    const size_t we = words.end(out);
    if (words.has_starts()) {
        const size_t last_start = state.committed_starts.empty() ? 0 : state.committed_starts.back();
        const size_t ws = words.start(out);
        if (intervals_compete(last_start, frontier, ws, we))
            return out + 1;
        if (allow_shifted_echo && ws <= frontier + anchor_time_slack && we <= frontier + anchor_time_slack)
            return out + 1;
        return out;
    }
    if (allow_shifted_echo && we <= frontier + anchor_time_slack)
        return out + 1;
    return out;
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
                return skip_committed_tail_echo(state, words,
                                                std::max(loc.end, watermark_index(words, shrunk_frontier)));
            }
        }
        return skip_committed_tail_echo(state, words, enforce_frontier(loc.end));
    }
    const auto held = locate_held(state.pending, words, loc.end, has_times ? frontier : 0);
    // Held words at the very start mean the transcript dropped the committed speech altogether: a glitch, and its
    // first word is cased as a sentence start. However, a word whose onset lies strictly >500 ms beyond the committed
    // watermark is clearly future speech and must never be discarded solely by |committed|.
    if (loc.score == 0 && state.committed.size() >= 2) {
        if (held && *held > 0)
            return skip_committed_tail_echo(state, words, enforce_frontier(*held), /*allow_shifted_echo=*/true);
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
            if (words.has_starts() && covered + 1 == from && words.start(covered) <= frontier + frontier_slack) {
                const size_t last_start = state.committed_starts.empty() ? 0 : state.committed_starts.back();
                const bool competes_with_last =
                    intervals_compete(last_start, frontier, words.start(covered), words.end(covered));
                if (same_word(words.text(covered), state.committed.back()) || competes_with_last ||
                    (words.start(covered) < frontier && covered + 1 < words.size() &&
                     words.end(covered) == words.start(covered + 1))) {
                    ++covered;
                    continue;
                }
            }
            break;
        }
        from = covered;
    }
    const size_t res = held ? std::min(from, *held) : from;
    return skip_committed_tail_echo(state, words, enforce_frontier(res));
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
        state.open_tail_punct.clear();
        state.open_tail_punct_runs = 0;
    }
    for (size_t i = from; i < to; ++i) {
        if (state.typed || !text.empty())
            text += ' ';
        std::string_view word = words.text(i);
        if (tail == Tail::open && i + 1 == words.size()) {
            const std::string_view held_punct = trailing_punct(word);
            word.remove_suffix(held_punct.size());
            state.open_tail = true;
            state.open_tail_punct.assign(held_punct);
            state.open_tail_punct_runs = 1u;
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
    // LocalAgreement-2 for irreversible punctuation: hold back emitting open_tail punctuation on a 1-tick flip,
    // and hold back active-speech words whose terminal sentence stop was absent on the previous tick.
    if (state.open_tail && tail != Tail::close) {
        std::string_view cur_open_punct;
        if (from > 0 && from <= words.size() && !state.committed.empty() &&
            same_word(words.text(from - 1), state.committed.back())) {
            cur_open_punct = trailing_punct(words.text(from - 1));
        }
        if (state.open_tail_punct_runs > 0 && cur_open_punct == state.open_tail_punct) {
            ++state.open_tail_punct_runs;
        } else {
            state.open_tail_punct.assign(cur_open_punct);
            state.open_tail_punct_runs = 1u;
        }
        if (tail == Tail::keep && agreed > 0 && state.open_tail_punct_runs < 2u)
            agreed = 0;
    }
    if (tail != Tail::close) {
        for (size_t k = 0; k < agreed; ++k) {
            const bool is_interior = (from + k + 1) < words.size();
            if ((tail == Tail::keep || is_interior) && k < state.pending.size() &&
                ends_with_sentence_stop(words.text(from + k)) && !ends_with_sentence_stop(state.pending[k])) {
                agreed = k;
                break;
            }
        }
    }
    auto text = emit(state, words, from, from + agreed, tail);
    const size_t first = from + agreed;
    const size_t matched_before = matched;
    const size_t old_pending_sz = state.pending.size();
    const size_t new_pending = words.size() - std::min(first, words.size());
    if (old_pending_sz > 0 && matched_before < old_pending_sz && new_pending > 0)
        ++state.pending_revisions;
    // A repeated word that stays pending keeps its run; one that is new or follows a changed word starts at 1.
    // Reuse state.pending_runs storage in-place (agreed + k >= k prevents overwriting unread entries).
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


template <class Transcript>
bool matches_words_seq(const Transcript &a, const std::vector<Word> &b) {
    if (a.size() != b.size())
        return false;
    for (size_t i = 0; i < b.size(); ++i)
        if (!same_word(a.text(i), b[i].text))
            return false;
    return true;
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
    if (state.committed.empty()) {
        state.open_tail = false;
        state.open_tail_punct.clear();
        state.open_tail_punct_runs = 0;
    }
}


} // namespace

namespace stream_detail {

bool matches_words_suffix(const std::vector<Word> &hyp, const Words &suffix) {
    if (suffix.size() > hyp.size())
        return false;
    const size_t off = hyp.size() - suffix.size();
    for (size_t i = 0; i < suffix.size(); ++i)
        if (!same_word(hyp[off + i].text, suffix[i]))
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

void clear_words(Agreement &state) {
    state.committed.clear();
    state.committed_starts.clear();
    state.committed_ends.clear();
    state.typed_end = 0;
    state.pending.clear();
    state.pending_runs.clear();
    state.open_tail = false;
    state.open_tail_punct.clear();
    state.open_tail_punct_runs = 0;
    state.pending_revisions = 0;
}


void shift_committed_origin(Agreement &state, size_t cut_sample) noexcept {
    for (size_t &start : state.committed_starts)
        start = start > cut_sample ? start - cut_sample : 0;
    for (size_t &end : state.committed_ends)
        end = end > cut_sample ? end - cut_sample : 0;
    state.typed_end = state.typed_end > cut_sample ? state.typed_end - cut_sample : 0;
}


size_t watermark_index_timed(const TimedWords &words, size_t frontier) {
    return watermark_index(words, frontier);
}

std::optional<size_t> locate_held_timed(const Words &pending, const TimedWords &words, size_t hint,
                                         size_t min_frontier) {
    return locate_held(pending, words, hint, min_frontier);
}

std::string emit_timed(Agreement &state, const TimedWords &words, size_t from, size_t to, Tail tail) {
    return emit(state, words, from, to, tail);
}

std::string emit_plain(Agreement &state, const PlainWords &words, size_t from, size_t to, Tail tail) {
    return emit(state, words, from, to, tail);
}

std::optional<size_t> resume_point_plain(const Agreement &state, const PlainWords &words) {
    return resume_point(state, words);
}

std::optional<size_t> resume_point_timed(const Agreement &state, const TimedWords &words) {
    return resume_point(state, words);
}

std::optional<CommitResult> commit_each_timed(Agreement &state, const TimedWords &words, size_t hold,
                                              MinRunsFn min_runs, const void *ctx, Tail tail) {
    return commit_each(state, words, hold, [min_runs, ctx](size_t i) { return min_runs(ctx, i); }, tail);
}

bool matches_words_seq_timed(const TimedWords &a, const std::vector<Word> &b) {
    return matches_words_seq(a, b);
}

bool matches_words_seq_plain(const PlainWords &a, const std::vector<Word> &b) {
    return matches_words_seq(a, b);
}

} // namespace stream_detail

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


} // namespace dictate
