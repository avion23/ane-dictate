#include "asr/transcriber.hpp"

#include "core/audio_io.hpp"
#include "core/stream.hpp"
#include "core/transcript.hpp"
#include "core/voice_commands.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace dictate {
namespace {
// A clip over `limit` is cut at the quietest 100 ms window within the last `search` samples, leaving at least `min_tail`.
constexpr size_t max_search = 8 * sample_rate, min_tail = Transcriber::piece_lookahead;
static_assert(max_piece_samples == 30 * sample_rate);

// The length of the first piece of a clip of n > limit samples.
size_t split_point(const float *samples, size_t n, size_t limit) {
    const size_t tail = n > min_tail ? min_tail : n / 2;
    const size_t hi = std::min(limit, n - tail);
    const size_t search = std::min(max_search, hi / 3);
    return quietest_point(samples, hi - search, hi);
}

// The length of the first piece of n samples: all of them up to `limit`.
size_t piece_size(const float *samples, size_t n, size_t limit) {
    return n <= limit ? n : split_point(samples, n, limit);
}

// The consecutive pieces of at most `limit` samples a clip is transcribed in.
template <typename PieceT>
std::vector<PieceT> plan_pieces(const float *samples, size_t n, size_t limit) {
    std::vector<PieceT> plan;
    for (size_t at = 0; at < n;) {
        const float *rest = samples + at;
        const size_t left = n - at;
        const size_t size = piece_size(rest, left, limit);
        const bool overlaps_next = cut_needs_overlap(rest, left, size, Transcriber::piece_overlap);
        plan.push_back({at, size, overlaps_next});
        at += overlaps_next ? size - Transcriber::piece_overlap : size;
    }
    return plan;
}

constexpr size_t span_midpoint(size_t start_sample, size_t end_sample) noexcept {
    return end_sample > start_sample ? start_sample + (end_sample - start_sample) / 2 : start_sample;
}

inline size_t midpoint(const Word &w) noexcept { return span_midpoint(w.start_sample, w.end_sample); }

constexpr size_t scalar_weight(std::string_view text) noexcept { return count_utf_metrics(text).utf8_chars + 1; }

// Distributes timestamps across words[begin..end) proportionally by Unicode scalar count over [lo, hi).
void distribute_by_scalars(std::vector<Word> &words, size_t begin, size_t end, size_t lo, size_t hi) {
    if (begin >= end)
        return;
    const size_t span = hi > lo ? hi - lo : 0;
    size_t total_w = 0;
    for (size_t i = begin; i < end; ++i)
        total_w += scalar_weight(words[i].text);
    size_t seen = 0;
    for (size_t i = begin; i < end; ++i) {
        words[i].start_sample = lo + span * seen / total_w;
        seen += scalar_weight(words[i].text);
        words[i].end_sample = std::max(words[i].start_sample, lo + span * seen / total_w);
    }
}

struct DpCell {
    uint32_t mass = 0; // 2 per (1,1) match, 3 per (1,2)/(2,1) compound match
    uint64_t dist = 0; // aggregate timestamp disagreement (minimized)
    uint64_t qual = 0; // aggregate quantized confidence (maximized)
};

constexpr bool dp_better(const DpCell &a, const DpCell &b) noexcept {
    if (a.mass != b.mass)
        return a.mass > b.mass;
    if (a.dist != b.dist)
        return a.dist < b.dist;
    return a.qual > b.qual;
}

constexpr uint64_t quantize_conf(float c) noexcept {
    if (!(c >= 0.f))
        return 0;
    const double clamped = c < 1.f ? double(c) : 1.0;
    return static_cast<uint64_t>(1000.0 * clamped + 0.5);
}

constexpr bool has_lexical_content(std::string_view s) noexcept {
    return !same_word(s, "");
}

constexpr bool spans_correspond(size_t a_start, size_t a_end, size_t b_start, size_t b_end, size_t seam,
                                size_t max_drift, size_t &out_dist) noexcept {
    const size_t mid_a = span_midpoint(a_start, a_end), mid_b = span_midpoint(b_start, b_end);
    const bool disjoint = a_start >= b_end || b_start >= a_end;
    const size_t gap = a_start >= b_end ? (a_start - b_end) : (b_start >= a_end ? (b_start - a_end) : 0);
    const size_t mid_diff = mid_a > mid_b ? mid_a - mid_b : mid_b - mid_a;
    const size_t start_diff = a_start > b_start ? a_start - b_start : b_start - a_start;
    const bool time_aligned =
        mid_diff <= max_drift || ((!disjoint || gap <= max_drift / 2) && start_diff <= max_drift);
    if (!time_aligned || (disjoint && mid_a > seam && mid_b <= seam))
        return false;
    out_dist = (disjoint && gap > max_drift / 2) ? mid_diff : std::min(mid_diff, start_diff);
    return true;
}

// True when 'whole' (after stripping edge punctuation) is a hyphenated compound whose leading ('prefix == true',
// e.g. "Jong-Un." vs "Jong") or trailing ('prefix == false', e.g. "Jong-Un" vs "Un.") segment equals 'part' CI.
constexpr bool hyphen_compound_subsumes(std::string_view whole, std::string_view part, bool prefix) noexcept {
    const std::string_view sw = detail::stem(whole);
    const std::string_view sp = detail::stem(part);
    if (sp.empty() || sw.size() <= sp.size() + 1)
        return false;
    if (prefix) {
        return sw[sp.size()] == '-' && detail::eq_utf8_ci(sw.substr(0, sp.size()), sp) &&
               has_lexical_content(sw.substr(sp.size() + 1));
    }
    const size_t sep = sw.size() - sp.size() - 1;
    return sw[sep] == '-' && detail::eq_utf8_ci(sw.substr(sep + 1), sp) && has_lexical_content(sw.substr(0, sep));
}

bool competing_overlap(const Word &a, const Word &b) noexcept {
    return intervals_compete(a.start_sample, a.end_sample, b.start_sample, b.end_sample);
}

static_assert(span_midpoint(100, 300) == 200 && span_midpoint(300, 100) == 300);
static_assert(scalar_weight("Hi \xF0\x9F\xA6\x8A") == 5);
static_assert(quantize_conf(-0.2f) == 0 && quantize_conf(0.5556f) == 556 && quantize_conf(1.5f) == 1000 &&
              quantize_conf(std::numeric_limits<float>::quiet_NaN()) == 0);
static_assert(has_lexical_content("word!") && !has_lexical_content(""));
static_assert(dp_better(DpCell{3, 100, 10}, DpCell{2, 0, 99}) &&
              dp_better(DpCell{2, 50, 10}, DpCell{2, 80, 99}));
static_assert([]() constexpr {
    size_t d = 0;
    return spans_correspond(100, 300, 120, 320, 200, 100, d) && d == 20 &&
           !spans_correspond(300, 400, 100, 200, 250, 500, d);
}());
static_assert(hyphen_compound_subsumes("Jong-Un.", "Jong", true) &&
              hyphen_compound_subsumes("Jong-Un.", "un.", false) &&
              !hyphen_compound_subsumes("Jong-Un.", "Jon", true));
} // namespace

bool cut_needs_overlap(const float *samples, size_t n, size_t cut, size_t overlap) {
    constexpr size_t half = audio::min_speech_span / 2;    // 75 ms -> 150 ms local cut window
    constexpr size_t quiet_half = sample_rate / 20;        // 50 ms -> 100 ms quietest_point window
    constexpr size_t min_utt_pause = sample_rate * 6 / 10; // 600 ms contiguous inter-utterance pause
    constexpr size_t cell = sample_rate / 100;             // 10 ms
    static_assert(2 * half >= sample_rate / 10, "the window covers the 100 ms quietest_point() centers the cut in");
    if (cut >= n || cut <= 2 * overlap || cut < half)
        return false;
    const size_t q_end = std::min(n, cut + quiet_half);
    const size_t q_len = q_end - (cut - quiet_half);
    const size_t h_end = std::min(n, cut + half);
    const size_t h_len = h_end - (cut - half);
    const bool locally_quiet = ac_level(samples + cut - quiet_half, q_len) < audio::speech_gate_rms ||
                               trailing_silence(samples, h_end, h_len) || is_silent(samples + cut - half, h_len);
    if (!locally_quiet)
        return true;

    // Expand left and right from `cut` in 10 ms cells to measure the true contiguous pause duration regardless
    // of where quietest_point() landed inside the silence. Brief <=300 ms mid-sentence breaths keep 1.0 s overlap
    // for bidirectional punctuation/casing context; >=600 ms inter-utterance pauses skip overlap.
    const size_t ref_lo = cut > 2 * sample_rate ? cut - 2 * sample_rate : 0;
    const double ref_rms = ac_level(samples + ref_lo, cut - ref_lo);
    const double quiet_thresh =
        std::max(audio::speech_gate_rms, std::min(audio::ambient_ceiling_rms, audio::ambient_tail_ratio * ref_rms));
    const double quiet_var = quiet_thresh * quiet_thresh;
    const size_t left_lim = cut > min_utt_pause ? cut - min_utt_pause : 0;
    const size_t right_lim = std::min(n, cut + min_utt_pause);

    size_t pause_lo = cut;
    while (pause_lo >= left_lim + cell && cell_variance_10ms(samples + pause_lo - cell) < quiet_var)
        pause_lo -= cell;
    size_t pause_hi = cut;
    while (pause_hi + cell <= right_lim && cell_variance_10ms(samples + pause_hi) < quiet_var) {
        pause_hi += cell;
        if (pause_hi - pause_lo >= min_utt_pause)
            return false;
    }
    return (pause_hi - pause_lo) < min_utt_pause;
}

void place_untimed(std::vector<Word> &words, size_t size) {
    if (words.empty() || size == 0)
        return;
    // Interpolate only maximal missing runs (end_sample == 0) between valid anchors so existing anchors stay exact.
    const size_t n = words.size();
    for (size_t i = 0; i < n;) {
        if (words[i].end_sample != 0) {
            ++i;
            continue;
        }
        size_t j = i + 1;
        while (j < n && words[j].end_sample == 0)
            ++j;
        const size_t lo = (i == 0) ? 0 : std::min(size, words[i - 1].end_sample);
        const size_t hi = (j == n) ? size : std::max(lo, std::min(size, words[j].start_sample));
        distribute_by_scalars(words, i, j, lo, hi);
        i = j;
    }
    // Repair collapsed frame-0 attention-sink prefixes (>= 2 leading words starting at sample 0) when bounded by a
    // later non-zero anchor so overlap seams align against true acoustic positions instead of [0, 40 ms].
    // Leave full collapses (every word starting at sample 0) intact: `size` may include trailing silence/noise or
    // LiveStream's 240 ms conditioned pad, so callers with audio (LiveStream::repair_collapsed_timestamps) bound them
    // acoustically instead of stretching end_sample to `size`.
    if (words.size() >= 2 && words[0].start_sample == 0 && words[1].start_sample == 0) {
        size_t p = 1;
        while (p + 1 < words.size() && words[p + 1].start_sample == 0)
            ++p;
        if (p + 1 < words.size()) {
            const size_t hi = std::min(size, words[p + 1].start_sample);
            if (hi > 0)
                distribute_by_scalars(words, 0, p + 1, 0, hi);
        }
    }
}

void finalize_piece_timestamps(std::vector<Word> &words, size_t base, size_t size, VoicedSpan voiced) {
    // Repair causal violation on 1-word leading-silence pieces where frame-0 attention sink pins the sole word
    // completely before the first sustained voiced audio in the piece (e.g. [0.00, 0.24 s] when speech starts at 5.12 s).
    if (words.size() == 1 && words[0].start_sample == 0 && words[0].end_sample > 0 &&
        voiced.first >= words[0].end_sample && voiced.first < size) {
        const size_t dur = words[0].end_sample;
        const size_t hi = voiced.last > voiced.first ? std::min(size, voiced.last) : size;
        words[0].start_sample = voiced.first;
        words[0].end_sample = std::max(words[0].start_sample + 1, std::min(hi, voiced.first + dur));
    }
    if (words.size() >= 2 &&
        std::all_of(words.begin(), words.end(), [](const Word &w) { return w.start_sample == 0; })) {
        const size_t lo = voiced.first < size ? voiced.first : 0;
        const size_t hi = (voiced.last > lo && voiced.last <= size) ? voiced.last : size;
        if (hi > lo)
            distribute_by_scalars(words, 0, words.size(), lo, hi);
    }
    place_untimed(words, size);
    for (auto &w : words) {
        w.end_sample = base + std::min(w.end_sample, size);
        w.start_sample = std::min(base + w.start_sample, w.end_sample);
    }
}

bool same_word_concat(std::string_view s0, std::string_view s1, std::string_view target) {
    const size_t total = s0.size() + s1.size();
    std::array<char, 256> buf;
    if (total <= buf.size()) {
        if (!s0.empty())
            std::memcpy(buf.data(), s0.data(), s0.size());
        if (!s1.empty())
            std::memcpy(buf.data() + s0.size(), s1.data(), s1.size());
        return same_word(std::string_view(buf.data(), total), target);
    }
    std::string heap;
    heap.reserve(total);
    heap.append(s0).append(s1);
    return same_word(heap, target);
}

bool starts_unicode_lower(std::string_view text) noexcept {
    if (text.empty())
        return false;
    size_t first_len = 0;
    const uint32_t first_cp = decode_utf8_advance(text, first_len);
    return detail::is_unicode_lower_cp(first_cp);
}

void strip_if_continuous_seam_period(Word &prev, const Word &next) noexcept {
    constexpr size_t kContinuousSeamGap = sample_rate * 4 / 10; // 400 ms
    if (!has_synthetic_boundary_period(prev.text))
        return;
    if (starts_unicode_lower(next.text) || next.start_sample <= prev.end_sample + kContinuousSeamGap)
        (void)strip_synthetic_boundary_period(prev.text);
}

void merge_overlap_words_impl(std::vector<Word> &tail_a, const std::vector<Word> &head_b, size_t overlap_start,
                              size_t overlap_end, const Word *next_after_head, bool *out_tail_unmatched_from_a) {
    if (out_tail_unmatched_from_a)
        *out_tail_unmatched_from_a = false;
    constexpr size_t max_drift = sample_rate * 64 / 100; // 640 ms
    const size_t seam = overlap_start + (overlap_end - overlap_start) / 2;
    const size_t m = tail_a.size(), n = head_b.size();

    const auto match_11 = [&](size_t i, size_t j, size_t &dist) -> bool {
        const Word &a = tail_a[i], &b = head_b[j];
        return spans_correspond(a.start_sample, a.end_sample, b.start_sample, b.end_sample, seam, max_drift, dist) &&
               same_word(a.text, b.text);
    };
    const auto compound_span = [&](const std::vector<Word> &v, size_t idx, size_t &s0, size_t &e1) -> bool {
        if (idx + 1 >= v.size())
            return false;
        const Word &w0 = v[idx], &w1 = v[idx + 1];
        if (!has_lexical_content(w0.text) || !has_lexical_content(w1.text))
            return false;
        if (w1.start_sample > w0.end_sample && w1.start_sample - w0.end_sample > max_drift)
            return false;
        s0 = w0.start_sample;
        e1 = std::max(w0.end_sample, w1.end_sample);
        return true;
    };
    const auto match_21 = [&](size_t i, size_t j, size_t &dist) -> bool {
        size_t s0 = 0, e1 = 0;
        return compound_span(tail_a, i, s0, e1) &&
               spans_correspond(s0, e1, head_b[j].start_sample, head_b[j].end_sample, seam, max_drift, dist) &&
               same_word_concat(tail_a[i].text, tail_a[i + 1].text, head_b[j].text);
    };
    const auto match_12 = [&](size_t i, size_t j, size_t &dist) -> bool {
        size_t s0 = 0, e1 = 0;
        return compound_span(head_b, j, s0, e1) &&
               spans_correspond(tail_a[i].start_sample, tail_a[i].end_sample, s0, e1, seam, max_drift, dist) &&
               same_word_concat(head_b[j].text, head_b[j + 1].text, tail_a[i].text);
    };

    enum class DpChoice : uint8_t { skip_a, skip_b, match_11, match_21, match_12 };
    const size_t stride = n + 1;
    constexpr size_t kStackStride = 64;
    constexpr size_t kStackChoices = 1024;
    std::array<DpCell, 3 * kStackStride> dp_stack{};
    std::vector<DpCell> dp_heap;
    DpCell *const dp_base = [&]() -> DpCell * {
        if (stride <= kStackStride)
            return dp_stack.data();
        dp_heap.assign(3 * stride, DpCell{});
        return dp_heap.data();
    }();
    const size_t mn = (n == 0 || m <= std::numeric_limits<size_t>::max() / n)
                          ? (m * n)
                          : throw std::length_error("merge_overlap_words: choice table overflow");
    std::array<DpChoice, kStackChoices> choice_stack{};
    std::vector<DpChoice> choice_heap;
    DpChoice *const choice = [&]() -> DpChoice * {
        if (mn <= kStackChoices)
            return choice_stack.data();
        choice_heap.assign(mn, DpChoice::skip_a);
        return choice_heap.data();
    }();
    const auto dp_row = [&](size_t i) noexcept -> DpCell * { return dp_base + (i % 3u) * stride; };
    for (size_t i = m; i-- > 0;) {
        DpCell *cur = dp_row(i);
        const DpCell *nxt1 = dp_row(i + 1);
        const DpCell *nxt2 = dp_row(i + 2);
        cur[n] = DpCell{};
        for (size_t j = n; j-- > 0;) {
            DpCell best = nxt1[j];
            DpChoice ch = DpChoice::skip_a;
            if (dp_better(cur[j + 1], best)) {
                best = cur[j + 1];
                ch = DpChoice::skip_b;
            }
            // Evaluate matches in reverse tie-break priority (12 < 21 < 11) with !dp_better(best, cand)
            // so exact ties pick match_11 over match_21 over match_12 over skip_a over skip_b.
            size_t dist = 0;
            if (match_12(i, j, dist)) {
                const DpCell &nxt = nxt1[j + 2];
                const uint64_t q = quantize_conf(tail_a[i].confidence) +
                                   std::min(quantize_conf(head_b[j].confidence), quantize_conf(head_b[j + 1].confidence));
                const DpCell c12{nxt.mass + 3u, nxt.dist + dist, nxt.qual + q};
                if (!dp_better(best, c12)) {
                    best = c12;
                    ch = DpChoice::match_12;
                }
            }
            if (match_21(i, j, dist)) {
                const DpCell &nxt = nxt2[j + 1];
                const uint64_t q = std::min(quantize_conf(tail_a[i].confidence), quantize_conf(tail_a[i + 1].confidence)) +
                                   quantize_conf(head_b[j].confidence);
                const DpCell c21{nxt.mass + 3u, nxt.dist + dist, nxt.qual + q};
                if (!dp_better(best, c21)) {
                    best = c21;
                    ch = DpChoice::match_21;
                }
            }
            if (match_11(i, j, dist)) {
                const DpCell &nxt = nxt1[j + 1];
                const DpCell c11{nxt.mass + 2u, nxt.dist + dist,
                                 nxt.qual + quantize_conf(tail_a[i].confidence) + quantize_conf(head_b[j].confidence)};
                if (!dp_better(best, c11)) {
                    best = c11;
                    ch = DpChoice::match_11;
                }
            }
            cur[j] = best;
            choice[i * n + j] = ch;
        }
    }

    std::vector<Word> merged;
    merged.reserve(m + n);
    bool last_unmatched_from_a = false;
    size_t i0 = 0, j0 = 0; // the words before these are merged
    // Between two anchors each piece is believed on its side of the seam, and past it where the other piece heard
    // nothing at all: after the last word of the earlier piece, before the first word of the later one.
    const size_t a_heard_to = m ? tail_a[m - 1].end_sample : 0;
    const size_t b_heard_from = n ? head_b[0].start_sample : SIZE_MAX;
    constexpr size_t kStackKeep = 64;
    std::array<size_t, kStackKeep> a_keep_stack{};
    std::array<size_t, kStackKeep> b_keep_stack{};
    std::vector<size_t> a_keep_heap;
    std::vector<size_t> b_keep_heap;
    size_t *const a_keep = m <= kStackKeep ? a_keep_stack.data() : (a_keep_heap.resize(m), a_keep_heap.data());
    size_t *const b_keep = n <= kStackKeep ? b_keep_stack.data() : (b_keep_heap.resize(n), b_keep_heap.data());
    const auto take_unmatched = [&](size_t i1, size_t j1) {
        size_t a_len = 0;
        size_t b_head = 0;
        size_t b_tail = 0;
        // Unified physical predicate: when head_b[0] starts near overlap_start and extends clearly past overlap_end
        // while wa ends cleanly inside the overlap with high confidence, head_b[0] is a later word stretched back to
        // frame 0 — never let it suppress or erase wa (reproduces libri_ls_05 and cohere_pt_br-1797).
        const auto b0_is_later_word = [&](const Word &wa, const Word &wb) noexcept -> bool {
            return !same_word(wa.text, wb.text) && wa.confidence >= 0.70f && wa.end_sample <= overlap_end &&
                   wb.end_sample > overlap_end && wb.end_sample >= wa.end_sample + sample_rate * 32 / 100 &&
                   wb.start_sample <= overlap_start + sample_rate * 4 / 10;
        };
        const bool has_b0 = (j0 == 0 && j1 > 0);
        for (size_t k = i0; k < i1; ++k) {
            const bool later_b0 = has_b0 && midpoint(tail_a[k]) > seam && b0_is_later_word(tail_a[k], head_b[0]);
            if (midpoint(tail_a[k]) <= seam || tail_a[k].end_sample <= b_heard_from || later_b0)
                a_keep[a_len++] = k;
        }
        for (size_t l = j0; l < j1; ++l)
            if (midpoint(head_b[l]) > seam || head_b[l].start_sample >= a_heard_to)
                b_keep[b_tail++] = l;
        // Subcase B1: Piece A heard words and Piece B heard nothing in this gap.
        if (i0 < i1 && j0 == j1) {
            const bool interior = (i1 < m && j1 < n);
            const bool trailing = (i1 == m && j1 == n);
            if (interior || trailing) {
                size_t kept_pos = 0;
                size_t write_len = 0;
                for (size_t k = i0; k < i1; ++k) {
                    const bool already = kept_pos < a_len && a_keep[kept_pos] == k;
                    if (already) {
                        ++kept_pos;
                        a_keep[write_len++] = k;
                        continue;
                    }
                    if (interior) {
                        if (!competing_overlap(tail_a[k], head_b[j1]))
                            a_keep[write_len++] = k;
                    } else {
                        const bool no_next_conflict =
                            next_after_head == nullptr ||
                            (!competing_overlap(tail_a[k], *next_after_head) &&
                             !same_word(tail_a[k].text, next_after_head->text));
                        const bool not_cut_edge_frag =
                            (tail_a[k].end_sample + sample_rate / 20 <= overlap_end) ||
                            (tail_a[k].confidence >= 0.70f &&
                             (next_after_head == nullptr ||
                              tail_a[k].end_sample <= next_after_head->start_sample + sample_rate / 12));
                        if (no_next_conflict && not_cut_edge_frag)
                            a_keep[write_len++] = k;
                    }
                }
                a_len = write_len;
            }
        } else if (i0 == i1 && j0 < j1 && i0 > 0 && j0 > 0) {
            // Subcase B2: Piece B heard words and Piece A heard nothing in an interior gap after a matched anchor.
            size_t kept_pos = 0;
            size_t write_len = 0;
            for (size_t l = j0; l < j1; ++l) {
                const bool already = kept_pos < b_tail && b_keep[kept_pos] == l;
                if (already) {
                    ++kept_pos;
                    b_keep[write_len++] = l;
                    continue;
                }
                if (!competing_overlap(tail_a[i0 - 1], head_b[l]))
                    b_keep[write_len++] = l;
            }
            b_tail = write_len;
        }
        if (a_len == 0 && b_head == b_tail && i0 < i1 && j0 < j1) {
            const size_t a_lo = tail_a[i0].start_sample, a_hi = tail_a[i1 - 1].end_sample;
            const size_t b_lo = head_b[j0].start_sample, b_hi = head_b[j1 - 1].end_sample;
            const size_t mid_a = span_midpoint(a_lo, a_hi);
            const size_t mid_b = span_midpoint(b_lo, b_hi);
            const size_t dist_a = mid_a > seam ? mid_a - seam : seam - mid_a;
            const size_t dist_b = mid_b > seam ? mid_b - seam : seam - mid_b;
            if (dist_a <= dist_b) {
                for (size_t k = i0; k < i1; ++k)
                    a_keep[a_len++] = k;
            } else {
                for (size_t l = j0; l < j1; ++l)
                    b_keep[b_tail++] = l;
            }
        } else {
            while (a_len > 0 && b_head < b_tail &&
                   competing_overlap(tail_a[a_keep[a_len - 1]], head_b[b_keep[b_head]])) {
                const Word &wa = tail_a[a_keep[a_len - 1]];
                const Word &wb = head_b[b_keep[b_head]];
                if (has_b0 && b_keep[b_head] == 0 && b0_is_later_word(wa, wb))
                    break;
                const size_t mid_a = midpoint(wa), mid_b = midpoint(wb);
                const size_t dist_a = mid_a > seam ? mid_a - seam : seam - mid_a;
                const size_t dist_b = mid_b > seam ? mid_b - seam : seam - mid_b;
                const bool prefer_a =
                    dist_a < dist_b || (dist_a == dist_b && (wa.confidence > wb.confidence ||
                                                             (wa.confidence == wb.confidence && wa.margin >= wb.margin)));
                if (prefer_a)
                    ++b_head;
                else
                    --a_len;
            }
            while (a_len > 0 && b_head < b_tail) {
                const Word &wa = tail_a[a_keep[a_len - 1]];
                const Word &wb = head_b[b_keep[b_head]];
                if (wb.start_sample > wa.end_sample + max_drift / 2 || wa.start_sample > wb.end_sample + max_drift / 2)
                    break;
                if (hyphen_compound_subsumes(wb.text, wa.text, /*prefix=*/true))
                    --a_len;
                else if (hyphen_compound_subsumes(wa.text, wb.text, /*prefix=*/false))
                    ++b_head;
                else
                    break;
            }
        }
        for (size_t idx = 0; idx < a_len; ++idx) {
            merged.push_back(std::move(tail_a[a_keep[idx]]));
            last_unmatched_from_a = true;
        }
        for (size_t idx = b_head; idx < b_tail; ++idx) {
            if (last_unmatched_from_a && !merged.empty())
                strip_if_continuous_seam_period(merged.back(), head_b[b_keep[idx]]);
            merged.push_back(head_b[b_keep[idx]]);
            last_unmatched_from_a = false;
        }
        i0 = i1;
        j0 = j1;
    };
    for (size_t i = 0, j = 0; i < m && j < n;) {
        switch (choice[i * n + j]) {
        case DpChoice::match_11: {
            take_unmatched(i, j);
            const float confidence = std::max(tail_a[i].confidence, head_b[j].confidence);
            const float margin = std::max(tail_a[i].margin, head_b[j].margin);
            const bool prefer_a = midpoint(tail_a[i]) <= seam;
            Word chosen = prefer_a ? std::move(tail_a[i]) : head_b[j];
            // A chunk cut through speech induces spurious terminal punctuation on tail_a's final/seam-crossing word
            // and spurious sentence-initial capitalization on head_b's first word; prefer the interior hearing's
            // orthography whenever head_b continues in lowercase across the seam.
            const bool has_continuation = (j + 1 < n) || (next_after_head != nullptr);
            const Word *next_word = (j + 1 < n) ? &head_b[j + 1] : next_after_head;
            const bool a_at_seam_edge =
                (i + 1 == m) ||
                (next_word != nullptr && (j + 1 == n || midpoint(tail_a[i + 1]) > seam) && !next_word->text.empty() &&
                 next_word->text.front() >= 'a' && next_word->text.front() <= 'z');
            if (prefer_a && a_at_seam_edge && has_continuation && ends_with_sentence_terminator(chosen.text) &&
                !ends_with_sentence_terminator(head_b[j].text)) {
                if (!starts_ascii_upper(head_b[j].text) ||
                    (starts_ascii_upper(chosen.text) && next_word != nullptr &&
                     starts_unicode_lower(next_word->text))) {
                    chosen.text = head_b[j].text;
                } else if (j == 0 && !starts_ascii_upper(chosen.text)) {
                    (void)strip_synthetic_boundary_period(chosen.text);
                }
            } else if (!prefer_a && j == 0 && i > 0 && starts_ascii_upper(chosen.text) &&
                       !starts_ascii_upper(tail_a[i].text) && !ends_with_sentence_terminator(tail_a[i].text)) {
                chosen.text = tail_a[i].text;
            }
            chosen.confidence = confidence;
            chosen.margin = margin;
            merged.push_back(std::move(chosen));
            last_unmatched_from_a = false;
            i0 = ++i;
            j0 = ++j;
            break;
        }
        case DpChoice::match_21: {
            take_unmatched(i, j);
            Word chosen = head_b[j];
            chosen.confidence =
                std::max(chosen.confidence, std::min(tail_a[i].confidence, tail_a[i + 1].confidence));
            chosen.margin = std::max(chosen.margin, std::min(tail_a[i].margin, tail_a[i + 1].margin));
            if (j == 0 && i > 0 && starts_ascii_upper(chosen.text) && !starts_ascii_upper(tail_a[i].text) &&
                !ends_with_sentence_terminator(tail_a[i].text)) {
                chosen.text[0] = fold_ascii_lower(chosen.text[0]);
            }
            merged.push_back(std::move(chosen));
            last_unmatched_from_a = false;
            i += 2;
            j += 1;
            i0 = i;
            j0 = j;
            break;
        }
        case DpChoice::match_12: {
            take_unmatched(i, j);
            Word chosen = std::move(tail_a[i]);
            chosen.confidence =
                std::max(chosen.confidence, std::min(head_b[j].confidence, head_b[j + 1].confidence));
            chosen.margin = std::max(chosen.margin, std::min(head_b[j].margin, head_b[j + 1].margin));
            if (i + 1 == m && j + 2 < n && ends_with_sentence_terminator(chosen.text) &&
                !ends_with_sentence_terminator(head_b[j + 1].text) && !starts_ascii_upper(head_b[j + 1].text)) {
                const std::string_view trimmed = trim_trailing_sentence_terminator(chosen.text);
                chosen.text.resize(trimmed.size());
            }
            merged.push_back(std::move(chosen));
            last_unmatched_from_a = false;
            i += 1;
            j += 2;
            i0 = i;
            j0 = j;
            break;
        }
        case DpChoice::skip_a:
            ++i;
            break;
        case DpChoice::skip_b:
            ++j;
            break;
        }
    }
    take_unmatched(m, n);
    if (out_tail_unmatched_from_a)
        *out_tail_unmatched_from_a = last_unmatched_from_a;
    for (size_t k = 0; k < merged.size(); ++k) {
        if (k > 0)
            merged[k].start_sample = std::max(merged[k].start_sample, merged[k - 1].start_sample);
        merged[k].end_sample = std::max(merged[k].end_sample, merged[k].start_sample);
    }
    tail_a = std::move(merged);
}

void strip_synthetic_period_before_lower(Word &prev, const Word &next) noexcept {
    if (has_synthetic_boundary_period(prev.text) && starts_unicode_lower(next.text))
        (void)strip_synthetic_boundary_period(prev.text);
}

void merge_overlap_words(std::vector<Word> &tail_a, const std::vector<Word> &head_b, size_t overlap_start,
                         size_t overlap_end) {
    merge_overlap_words_impl(tail_a, head_b, overlap_start, overlap_end, nullptr, nullptr);
}

bool stitch_piece(Seam &seam, std::vector<Word> &words, size_t piece_end, bool overlaps_next, bool has_model_timestamps) {
    constexpr size_t cut_echo_window = sample_rate * 12 / 100; // 120 ms (~1.5 encoder 80 ms frames)
    bool merged = false;
    if (seam.overlap_end != 0) {
        const size_t overlap_start = seam.overlap_end - Transcriber::piece_overlap;
        const bool pending_was_empty = seam.pending.empty();
        if (!words.empty()) {
            const auto head_end = std::find_if(words.begin(), words.end(),
                                               [&](const Word &w) { return w.start_sample >= seam.overlap_end; });
            const size_t head_count = static_cast<size_t>(head_end - words.begin());
            const std::vector<Word> head(std::make_move_iterator(words.begin()), std::make_move_iterator(head_end));
            const bool head_unheard_tail =
                !seam.pending.empty() &&
                (head.empty() || head.back().end_sample <= seam.pending.back().start_sample + sample_rate * 4 / 100);
            const Word *next_after_head = head_count < words.size() ? &words[head_count] : nullptr;
            bool tail_unmatched_from_a = false;
            merge_overlap_words_impl(seam.pending, head, overlap_start, seam.overlap_end, next_after_head,
                                     &tail_unmatched_from_a);
            size_t tail_begin = head_count;
            if (has_model_timestamps && (head_unheard_tail || tail_unmatched_from_a) && !seam.pending.empty() &&
                tail_begin < words.size() &&
                seam.pending.back().end_sample + cut_echo_window >= seam.overlap_end &&
                words[tail_begin].start_sample <= seam.overlap_end + cut_echo_window &&
                words[tail_begin].start_sample <= seam.pending.back().end_sample + cut_echo_window &&
                same_word(seam.pending.back().text, words[tail_begin].text)) {
                ++tail_begin;
            }
            if (tail_unmatched_from_a && !seam.pending.empty() && tail_begin < words.size())
                strip_if_continuous_seam_period(seam.pending.back(), words[tail_begin]);
            const size_t tail_count = words.size() - tail_begin;
            if (seam.pending.size() <= tail_begin) {
                std::move(seam.pending.begin(), seam.pending.end(), words.begin());
                if (tail_count > 0 && seam.pending.size() != tail_begin) {
                    std::move(words.begin() + std::ptrdiff_t(tail_begin), words.end(),
                              words.begin() + std::ptrdiff_t(seam.pending.size()));
                }
                words.resize(seam.pending.size() + tail_count);
            } else {
                seam.pending.reserve(seam.pending.size() + tail_count);
                seam.pending.insert(seam.pending.end(),
                                    std::make_move_iterator(words.begin() + std::ptrdiff_t(tail_begin)),
                                    std::make_move_iterator(words.end()));
                words.swap(seam.pending);
            }
            merged = true;
        } else {
            words = std::move(seam.pending);
        }
        // When the earlier piece heard a word end just before overlap_start and heard zero words across the entire
        // [overlap_start, overlap_end) window, a matching word starting right at overlap_start in the later piece
        // (which lacks left context at overlap_start) is a boundary release-tail echo rather than a second utterance.
        if (has_model_timestamps && pending_was_empty && !seam.prev_tail_text.empty() && !words.empty() &&
            seam.prev_tail_end + cut_echo_window >= overlap_start &&
            words.front().start_sample <= overlap_start + cut_echo_window &&
            words.front().start_sample <= seam.prev_tail_end + cut_echo_window &&
            same_word(seam.prev_tail_text, words.front().text)) {
            words.erase(words.begin());
        }
        seam.pending.clear();
        seam.overlap_end = 0;
    }
    seam.prev_tail_text.clear();
    seam.prev_tail_end = 0;
    if (overlaps_next) {
        const size_t overlap_start = piece_end - Transcriber::piece_overlap;
        const auto tail = std::find_if(words.begin(), words.end(),
                                       [&](const Word &w) { return w.end_sample > overlap_start; });
        seam.pending.assign(std::make_move_iterator(tail), std::make_move_iterator(words.end()));
        words.erase(tail, words.end());
        if (has_model_timestamps && !words.empty()) {
            seam.prev_tail_text = words.back().text;
            seam.prev_tail_end = words.back().end_sample;
        }
        seam.overlap_end = piece_end;
    }
    return merged;
}

size_t Transcriber::first_piece(const float *samples, size_t n) const { return piece_size(samples, n, chunk_limit()); }

std::vector<Word> Transcriber::transcribe_words(const float *samples, size_t n, Language language) {
    std::vector<Word> out;
    for (auto &word : split_words(transcribe(samples, n, language)))
        out.push_back({std::move(word), 0, 0, 1.f});
    return out;
}

std::vector<Word> Transcriber::piece_words(const float *samples, size_t n, Language language) {
    if (n > chunk_limit())
        throw std::invalid_argument("a piece is longer than the model's chunk limit");
    timing_ = {};
    std::vector<Word> out;
    if (n >= sample_rate / 100)
        out = transcribe_words(samples, n, language);
    timing_.chunks = 1;
    return out;
}

bool Transcriber::is_piece_silent_or_bleed(const float *piece, size_t size, double &running_speech_trimmed) {
    if (!piece || is_silent(piece, size))
        return true;
    constexpr size_t cell = sample_rate / 100; // 10 ms
    constexpr size_t min_trimmed_cells = 7;
    constexpr size_t kStackCells = max_piece_samples / cell; // 3,000 cells (30 s = 24 KiB stack)
    constexpr double gate_var = audio::speech_gate_rms * audio::speech_gate_rms;
    const size_t n_cells = size / cell;
    const bool track_bleed = (running_speech_trimmed > 0.0 && n_cells > 0);
    std::array<double, kStackCells> stack_vars;
    std::vector<double> heap_vars;
    double *vars = nullptr;
    if (track_bleed) {
        if (n_cells <= stack_vars.size()) {
            vars = stack_vars.data();
        } else {
            heap_vars.resize(n_cells);
            vars = heap_vars.data();
        }
    }
    double active_var_sum = 0.0;
    double total_var_sum = 0.0;
    size_t active_cells = 0;
    for (size_t c = 0; c < n_cells; ++c) {
        const double v = cell_variance_10ms(piece + c * cell);
        total_var_sum += v;
        if (vars)
            vars[c] = v;
        if (v >= gate_var) {
            active_var_sum += v;
            ++active_cells;
        }
    }
    const double active_rms = active_cells >= 15 ? std::sqrt(active_var_sum / double(active_cells)) : 0.0;
    if (track_bleed && active_rms * 8.0 < running_speech_trimmed) {
        const double ac_rms = std::isfinite(total_var_sum) ? std::sqrt(total_var_sum / double(n_cells)) : 0.0;
        if (ac_rms * 10.0 < running_speech_trimmed) {
            double trim_rms = ac_rms;
            if (n_cells >= min_trimmed_cells) {
                const size_t kept = n_cells - n_cells * 3 / 20;
                std::nth_element(vars, vars + std::ptrdiff_t(kept), vars + std::ptrdiff_t(n_cells));
                double trim_total = 0.0;
                for (size_t c = 0; c < kept; ++c)
                    trim_total += vars[c];
                trim_rms = std::sqrt(trim_total / double(kept));
            }
            if (trim_rms < audio::ambient_ceiling_rms && trim_rms * 16.0 < running_speech_trimmed)
                return true;
        }
    }
    if (active_rms >= audio::speech_gate_rms)
        running_speech_trimmed = std::max(running_speech_trimmed, active_rms);
    return false;
}

std::vector<std::vector<Word>> Transcriber::transcribe_planned_pieces(const float *samples,
                                                                      const std::vector<PlannedPiece> &plan,
                                                                      Language language) {
    std::vector<std::vector<Word>> pieces;
    pieces.reserve(plan.size());
    double running_speech_trimmed = 0.0;
    for (const PlannedPiece &p : plan) {
        if (is_piece_silent_or_bleed(samples + p.at, p.size, running_speech_trimmed))
            pieces.emplace_back();
        else
            pieces.push_back(transcribe_words(samples + p.at, p.size, language));
    }
    return pieces;
}

void Transcriber::transcribe_piece_stream(const PullStreamPiece &pull_piece, Language language,
                                          const EmitStreamPiece &emit_piece) {
    for (;;) {
        bool silent = false;
        std::vector<Word> words;
        Timing piece_timing{};
        const bool has_piece = pull_piece([&](const StreamPieceView &piece) {
            silent = piece.silent;
            if (!silent) {
                words = piece_words(piece.samples, piece.size, language);
                piece_timing = timing_;
            }
        });
        if (!has_piece)
            break;
        emit_piece(std::move(words), piece_timing, silent);
    }
}

std::vector<Word> Transcriber::words(const float *samples, size_t n, Language language) {
    timing_ = {};
    std::vector<Word> out;
    if (!samples || n < sample_rate / 100)
        return out;
    const size_t limit = chunk_limit();
    if (n <= limit) {
        // Fast path for 100% of live streaming ticks and single-chunk clips: skip plan_pieces + nested vector
        // wrapper allocations and skip is_piece_silent_or_bleed()'s full-window 10 ms cell_variance scan (which
        // cannot trigger studio-bleed gating on chunk 0 because running_speech_trimmed == 0.0).
        if (!is_silent(samples, n)) {
            out = transcribe_words_non_silent(samples, n, language);
            const bool has_model_ts = !out.empty() && out.front().end_sample != 0 && out.back().end_sample != 0;
            const VoicedSpan v = (has_model_ts && out.size() == 1) ? voiced_span(samples, n) : VoicedSpan{};
            finalize_piece_timestamps(out, 0, n, v);
        }
        timing_.chunks = 1;
        return out;
    }
    const auto plan = plan_pieces<PlannedPiece>(samples, n, limit);
    auto piece_words = transcribe_planned_pieces(samples, plan, language);
    if (piece_words.size() != plan.size())
        throw std::logic_error("transcribe_planned_pieces count mismatch");
    Seam seam;
    for (size_t idx = 0; idx < plan.size(); ++idx) {
        const PlannedPiece &p = plan[idx];
        auto &piece = piece_words[idx];
        const bool has_model_ts = !piece.empty() && piece.front().end_sample != 0 && piece.back().end_sample != 0;
        const VoicedSpan v = (has_model_ts && piece.size() == 1) ? voiced_span(samples + p.at, p.size) : VoicedSpan{};
        finalize_piece_timestamps(piece, p.at, p.size, v);
        if (plan.size() > 1)
            stitch_piece(seam, piece, p.at + p.size, p.overlaps_next, has_model_ts);
        if (!out.empty() && !piece.empty())
            strip_synthetic_period_before_lower(out.back(), piece.front());
        out.insert(out.end(), std::make_move_iterator(piece.begin()), std::make_move_iterator(piece.end()));
    }
    timing_.chunks = plan.size();
    return out;
}

std::vector<Word> Transcriber::words(const std::vector<float> &samples, Language language) {
    return words(samples.empty() ? nullptr : samples.data(), samples.size(), language);
}

std::string Transcriber::operator()(const std::vector<float> &samples, Language language) {
    return join_words(words(samples, language));
}
} // namespace dictate
