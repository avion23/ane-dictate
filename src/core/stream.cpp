#include "core/stream.hpp"

#include <algorithm>
#include <cctype>
#include <limits>

namespace dictate {
namespace {
using Words = std::vector<std::string>;
constexpr size_t anchor = 4, slack = 8; // words matched to locate a prefix; how far it may have shifted

std::string_view stem(std::string_view word) {
    while (!word.empty() && std::ispunct(static_cast<unsigned char>(word.front())))
        word.remove_prefix(1);
    while (!word.empty() && std::ispunct(static_cast<unsigned char>(word.back())))
        word.remove_suffix(1);
    return word;
}

struct Match {
    size_t end, score, rank;
};

// Where `prefix`, transcribed separately, ends in `words`: the position after the best match of its last `anchor`
// words within `slack` of prefix.size(). Strict contiguous suffix matches rank highest, while positional matches
// across the anchor window still anchor alignment if the final committed word was revised; nearest wins ties.
Match locate(const Words &prefix, const Words &words) {
    const size_t m = prefix.size();
    Match best{std::min(m, words.size()), 0, 0};
    const size_t last = std::min(words.size(), m + slack);
    if (m == 0 || last == 0)
        return best;
    const size_t first = m > slack && m - slack <= last ? m - slack : 1;
    for (size_t end = first; end <= last; ++end) {
        const size_t len = std::min({anchor, m, end});
        size_t suffix = 0, matches = 0;
        bool unbroken = true;
        for (size_t k = 0; k < len; ++k) {
            if (same_word(prefix[m - 1 - k], words[end - 1 - k])) {
                ++matches;
                if (unbroken)
                    ++suffix;
            } else {
                unbroken = false;
            }
        }
        const size_t rank = suffix * (anchor + 1) + matches;
        const auto distance = [m](size_t e) { return e > m ? e - m : m - e; };
        if (rank > best.rank || (rank && rank == best.rank && distance(end) < distance(best.end)))
            best = {end, matches, rank};
    }
    return best;
}

// Types words[from, to) and appends them (and optional end timestamps) to the committed words.
std::string emit(Agreement &state, const Words &words, const std::vector<size_t> *ends, size_t from, size_t to) {
    std::string text;
    for (size_t i = from; i < to; ++i) {
        if (state.typed || !text.empty())
            text += ' ';
        text += words[i];
        state.committed.push_back(words[i]);
        state.committed_ends.push_back(ends && i < ends->size() ? (*ends)[i] : 0);
    }
    state.typed = state.typed || !text.empty();
    return text;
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

bool same_word(std::string_view a, std::string_view b) {
    const auto sa = stem(a), sb = stem(b);
    if (sa.empty() && sb.empty())
        return a == b;
    return sa.size() == sb.size() && std::equal(sa.begin(), sa.end(), sb.begin(), [](char x, char y) {
               return std::tolower(static_cast<unsigned char>(x)) == std::tolower(static_cast<unsigned char>(y));
           });
}

std::string commit(Agreement &state, const Words &words, const std::vector<size_t> &ends, bool settled) {
    const auto match = locate(state.committed, words);
    size_t from = match.end;
    if (match.score == 0 && from < words.size() && !state.committed.empty() &&
        same_word(state.committed.back(), words[from]))
        ++from;
    const size_t hold = settled ? 0 : 1;
    const size_t avail = words.size() > from + hold ? words.size() - from - hold : 0;
    const size_t n = std::min(state.pending.size(), avail);
    size_t agreed = 0;
    while (agreed < n && same_word(state.pending[agreed], words[from + agreed]))
        ++agreed;
    auto text = emit(state, words, &ends, from, from + agreed);
    state.pending.assign(words.begin() + std::ptrdiff_t(from + agreed), words.end());
    return text;
}

std::string commit(Agreement &state, std::string_view hypothesis, bool settled) {
    static const std::vector<size_t> no_ends;
    return commit(state, split_words(hypothesis), no_ends, settled);
}

size_t trim_committed(Agreement &state, size_t cut_sample) {
    size_t drop = 0;
    while (drop < state.committed.size() && drop < state.committed_ends.size() &&
           state.committed_ends[drop] <= cut_sample)
        ++drop;
    state.committed.erase(state.committed.begin(), state.committed.begin() + std::ptrdiff_t(drop));
    state.committed_ends.erase(state.committed_ends.begin(), state.committed_ends.begin() + std::ptrdiff_t(drop));
    for (size_t &end : state.committed_ends)
        end = end > cut_sample ? end - cut_sample : 0;
    return drop;
}

std::string flush(Agreement &state, std::string_view final_text) {
    const auto words = split_words(final_text);
    const auto match = locate(state.committed, words);
    size_t from = match.end;
    if (match.score == 0 && from < words.size() && !state.committed.empty() &&
        same_word(state.committed.back(), words[from]))
        ++from;
    auto text = emit(state, words, nullptr, from, words.size());
    state.committed.clear();
    state.committed_ends.clear();
    state.pending.clear();
    return text;
}

std::string advance(Agreement &state, std::string_view head) {
    const auto words = split_words(head);
    const auto inside = locate(words, state.committed);
    if (inside.score < std::min<size_t>(2, words.size()))
        return flush(state, head);
    state.committed.erase(state.committed.begin(), state.committed.begin() + std::ptrdiff_t(inside.end));
    if (inside.end <= state.committed_ends.size())
        state.committed_ends.erase(state.committed_ends.begin(),
                                   state.committed_ends.begin() + std::ptrdiff_t(inside.end));
    else
        state.committed_ends.clear();
    state.pending.clear();
    return {};
}

size_t window_cut(const float *samples, size_t n, size_t committed, size_t words) {
    constexpr size_t span = stream_rate / 10, range = 6 * stream_rate;
    const size_t estimate = words ? size_t(double(n) * double(committed) / double(words)) : 0;
    const size_t hi = std::clamp(estimate, range, n - 2 * stream_rate), lo = hi - range;
    size_t best = hi - span / 2;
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
} // namespace dictate
