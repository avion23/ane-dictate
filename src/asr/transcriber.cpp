#include "asr/transcriber.hpp"

#include "asr/cohere/cohere_coreml.hpp"
#include "core/audio_io.hpp"
#include "core/stream.hpp"
#include "core/transcript.hpp"
#include "core/voice_commands.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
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
    const size_t hi = std::min(limit, n - min_tail);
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

size_t span_midpoint(size_t start_sample, size_t end_sample) {
    return end_sample > start_sample ? start_sample + (end_sample - start_sample) / 2 : start_sample;
}

size_t midpoint(const Word &w) { return span_midpoint(w.start_sample, w.end_sample); }

size_t scalar_weight(std::string_view text) { return count_utf_metrics(text).utf8_chars + 1; }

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

bool dp_better(const DpCell &a, const DpCell &b) {
    if (a.mass != b.mass)
        return a.mass > b.mass;
    if (a.dist != b.dist)
        return a.dist < b.dist;
    return a.qual > b.qual;
}

uint64_t quantize_conf(float c) {
    if (!(c >= 0.f))
        return 0;
    return static_cast<uint64_t>(std::lround(1000.0 * double(std::min(c, 1.f))));
}

bool has_lexical_content(std::string_view s) {
    return !same_word(s, "");
}

bool spans_correspond(size_t a_start, size_t a_end, size_t b_start, size_t b_end, size_t seam, size_t max_drift,
                      size_t &out_dist) {
    const size_t mid_a = span_midpoint(a_start, a_end), mid_b = span_midpoint(b_start, b_end);
    const bool disjoint = a_start >= b_end || b_start >= a_end;
    const size_t mid_diff = mid_a > mid_b ? mid_a - mid_b : mid_b - mid_a;
    const size_t start_diff = a_start > b_start ? a_start - b_start : b_start - a_start;
    const bool time_aligned = mid_diff <= max_drift || (!disjoint && start_diff <= max_drift);
    if (!time_aligned || (disjoint && mid_a > seam && mid_b <= seam))
        return false;
    out_dist = disjoint ? mid_diff : std::min(mid_diff, start_diff);
    return true;
}

bool competing_overlap(const Word &a, const Word &b) {
    if (a.start_sample >= b.end_sample || b.start_sample >= a.end_sample)
        return false;
    const size_t lo_i = std::max(a.start_sample, b.start_sample);
    const size_t hi_i = std::min(a.end_sample, b.end_sample);
    const size_t inter = hi_i > lo_i ? hi_i - lo_i : 0;
    if (inter == 0)
        return false;
    const size_t lo_u = std::min(a.start_sample, b.start_sample);
    const size_t hi_u = std::max(a.end_sample, b.end_sample);
    const size_t uni = hi_u > lo_u ? hi_u - lo_u : 1;
    const size_t dur_a = a.end_sample > a.start_sample ? a.end_sample - a.start_sample : 0;
    const size_t dur_b = b.end_sample > b.start_sample ? b.end_sample - b.start_sample : 0;
    return (inter * 4 >= uni) ||
           (b.start_sample >= a.start_sample && inter * 2 >= std::min(dur_a, dur_b) &&
            dur_b <= 3 * std::max<size_t>(dur_a, 1));
}
} // namespace

bool cut_needs_overlap(const float *samples, size_t n, size_t cut, size_t overlap) {
    constexpr size_t half = audio::min_speech_span / 2;
    static_assert(2 * half >= sample_rate / 10, "the window covers the 100 ms quietest_point() centers the cut in");
    constexpr size_t quiet_half = sample_rate / 20;
    if (cut >= n || cut <= 2 * overlap || cut < half)
        return false;
    const size_t q_end = std::min(n, cut + quiet_half);
    const size_t q_len = q_end - (cut - quiet_half);
    // The 100 ms quietest_point() centered the cut in are below the level of speech or are steady room ambient
    // pause relative to the piece before the cut: a real pause needs no overlap.
    if (ac_level(samples + cut - quiet_half, q_len) < audio::speech_gate_rms)
        return false;
    const size_t h_end = std::min(n, cut + half);
    const size_t h_len = h_end - (cut - half);
    // Require at least min_speech_span (150 ms) of steady room floor so brief 100 ms consonant closures inside
    // rapid Italian/Romance phrases still overlap cleanly, while real >=150 ms inter-clause pauses skip overlap.
    if (trailing_silence(samples, h_end, h_len))
        return false;
    return !is_silent(samples + cut - half, h_len);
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

void finalize_piece_timestamps(std::vector<Word> &words, size_t base, size_t size) {
    place_untimed(words, size);
    for (auto &w : words) {
        w.end_sample = base + std::min(w.end_sample, size);
        w.start_sample = std::min(base + w.start_sample, w.end_sample);
    }
}

void merge_overlap_words(std::vector<Word> &tail_a, const std::vector<Word> &head_b, size_t overlap_start,
                         size_t overlap_end) {
    constexpr size_t max_drift = sample_rate * 64 / 100; // 640 ms
    const size_t seam = overlap_start + (overlap_end - overlap_start) / 2;
    const size_t m = tail_a.size(), n = head_b.size();

    const auto match_11 = [&](size_t i, size_t j, size_t &dist) -> bool {
        const Word &a = tail_a[i], &b = head_b[j];
        return same_word(a.text, b.text) &&
               spans_correspond(a.start_sample, a.end_sample, b.start_sample, b.end_sample, seam, max_drift, dist);
    };
    const auto match_21 = [&](size_t i, size_t j, size_t &dist) -> bool {
        if (i + 1 >= m)
            return false;
        const Word &a0 = tail_a[i], &a1 = tail_a[i + 1], &b = head_b[j];
        if (!has_lexical_content(a0.text) || !has_lexical_content(a1.text))
            return false;
        const size_t gap = a1.start_sample > a0.end_sample ? a1.start_sample - a0.end_sample : 0;
        if (gap > max_drift)
            return false;
        const std::string cat = a0.text + a1.text;
        return same_word(cat, b.text) &&
               spans_correspond(a0.start_sample, std::max(a0.end_sample, a1.end_sample), b.start_sample, b.end_sample,
                                seam, max_drift, dist);
    };
    const auto match_12 = [&](size_t i, size_t j, size_t &dist) -> bool {
        if (j + 1 >= n)
            return false;
        const Word &a = tail_a[i], &b0 = head_b[j], &b1 = head_b[j + 1];
        if (!has_lexical_content(b0.text) || !has_lexical_content(b1.text))
            return false;
        const size_t gap = b1.start_sample > b0.end_sample ? b1.start_sample - b0.end_sample : 0;
        if (gap > max_drift)
            return false;
        const std::string cat = b0.text + b1.text;
        return same_word(a.text, cat) &&
               spans_correspond(a.start_sample, a.end_sample, b0.start_sample, std::max(b0.end_sample, b1.end_sample),
                                seam, max_drift, dist);
    };

    std::vector<DpCell> dp((m + 1) * (n + 1));
    const auto at = [&](size_t i, size_t j) -> const DpCell & { return dp[i * (n + 1) + j]; };
    for (size_t i = m; i-- > 0;) {
        for (size_t j = n; j-- > 0;) {
            DpCell best = dp_better(at(i + 1, j), at(i, j + 1)) ? at(i + 1, j) : at(i, j + 1);
            size_t dist = 0;
            if (match_11(i, j, dist)) {
                const DpCell &nxt = at(i + 1, j + 1);
                const DpCell cand{nxt.mass + 2u, nxt.dist + dist,
                                  nxt.qual + quantize_conf(tail_a[i].confidence) + quantize_conf(head_b[j].confidence)};
                if (dp_better(cand, best))
                    best = cand;
            }
            if (match_21(i, j, dist)) {
                const DpCell &nxt = at(i + 2, j + 1);
                const uint64_t q =
                    std::min(quantize_conf(tail_a[i].confidence), quantize_conf(tail_a[i + 1].confidence)) +
                    quantize_conf(head_b[j].confidence);
                const DpCell cand{nxt.mass + 3u, nxt.dist + dist, nxt.qual + q};
                if (dp_better(cand, best))
                    best = cand;
            }
            if (match_12(i, j, dist)) {
                const DpCell &nxt = at(i + 1, j + 2);
                const uint64_t q =
                    quantize_conf(tail_a[i].confidence) +
                    std::min(quantize_conf(head_b[j].confidence), quantize_conf(head_b[j + 1].confidence));
                const DpCell cand{nxt.mass + 3u, nxt.dist + dist, nxt.qual + q};
                if (dp_better(cand, best))
                    best = cand;
            }
            dp[i * (n + 1) + j] = best;
        }
    }

    std::vector<Word> merged;
    merged.reserve(m + n);
    size_t i0 = 0, j0 = 0; // the words before these are merged
    // Between two anchors each piece is believed on its side of the seam, and past it where the other piece heard
    // nothing at all: after the last word of the earlier piece, before the first word of the later one.
    const size_t a_heard_to = m ? tail_a[m - 1].end_sample : 0;
    const size_t b_heard_from = n ? head_b[0].start_sample : SIZE_MAX;
    const auto take_unmatched = [&](size_t i1, size_t j1) {
        std::vector<size_t> a_keep, b_keep;
        for (size_t k = i0; k < i1; ++k)
            if (midpoint(tail_a[k]) <= seam || tail_a[k].end_sample <= b_heard_from)
                a_keep.push_back(k);
        for (size_t l = j0; l < j1; ++l)
            if (midpoint(head_b[l]) > seam || head_b[l].start_sample >= a_heard_to)
                b_keep.push_back(l);
        if (a_keep.empty() && b_keep.empty() && i0 < i1 && j0 < j1) {
            const size_t a_lo = tail_a[i0].start_sample, a_hi = tail_a[i1 - 1].end_sample;
            const size_t b_lo = head_b[j0].start_sample, b_hi = head_b[j1 - 1].end_sample;
            const size_t mid_a = span_midpoint(a_lo, a_hi);
            const size_t mid_b = span_midpoint(b_lo, b_hi);
            const size_t dist_a = mid_a > seam ? mid_a - seam : seam - mid_a;
            const size_t dist_b = mid_b > seam ? mid_b - seam : seam - mid_b;
            if (dist_a <= dist_b) {
                for (size_t k = i0; k < i1; ++k)
                    a_keep.push_back(k);
            } else {
                for (size_t l = j0; l < j1; ++l)
                    b_keep.push_back(l);
            }
        } else {
            while (!a_keep.empty() && !b_keep.empty() && competing_overlap(tail_a[a_keep.back()], head_b[b_keep.front()])) {
                const Word &wa = tail_a[a_keep.back()];
                const Word &wb = head_b[b_keep.front()];
                const size_t mid_a = midpoint(wa), mid_b = midpoint(wb);
                const size_t dist_a = mid_a > seam ? mid_a - seam : seam - mid_a;
                const size_t dist_b = mid_b > seam ? mid_b - seam : seam - mid_b;
                const bool prefer_a =
                    dist_a < dist_b || (dist_a == dist_b && (wa.confidence > wb.confidence ||
                                                             (wa.confidence == wb.confidence && wa.margin >= wb.margin)));
                if (prefer_a)
                    b_keep.erase(b_keep.begin());
                else
                    a_keep.pop_back();
            }
        }
        for (const size_t k : a_keep)
            merged.push_back(std::move(tail_a[k]));
        for (const size_t l : b_keep)
            merged.push_back(head_b[l]);
        i0 = i1;
        j0 = j1;
    };
    const auto ends_sentence = [](std::string_view s) {
        return !s.empty() && (s.back() == '.' || s.back() == '!' || s.back() == '?');
    };
    const auto starts_upper = [](std::string_view s) {
        return !s.empty() && std::isupper(static_cast<unsigned char>(s.front())) != 0;
    };
    for (size_t i = 0, j = 0; i < m && j < n;) {
        size_t dist = 0;
        const bool ok11 = match_11(i, j, dist);
        const DpCell c11 = ok11
                               ? DpCell{at(i + 1, j + 1).mass + 2u, at(i + 1, j + 1).dist + dist,
                                        at(i + 1, j + 1).qual + quantize_conf(tail_a[i].confidence) +
                                            quantize_conf(head_b[j].confidence)}
                               : DpCell{};
        if (ok11 && !dp_better(at(i, j), c11)) {
            take_unmatched(i, j);
            const float confidence = std::max(tail_a[i].confidence, head_b[j].confidence);
            const float margin = std::max(tail_a[i].margin, head_b[j].margin);
            const bool prefer_a = midpoint(tail_a[i]) <= seam;
            Word chosen = prefer_a ? std::move(tail_a[i]) : head_b[j];
            // A chunk cut through speech induces spurious terminal punctuation on tail_a's final word and spurious
            // sentence-initial capitalization on head_b's first word; prefer the interior hearing's orthography.
            if (prefer_a && i + 1 == m && j + 1 < n && ends_sentence(chosen.text) && !ends_sentence(head_b[j].text) &&
                !starts_upper(head_b[j].text)) {
                chosen.text = head_b[j].text;
            } else if (!prefer_a && j == 0 && i > 0 && starts_upper(chosen.text) && !starts_upper(tail_a[i].text) &&
                       !ends_sentence(tail_a[i].text)) {
                chosen.text = tail_a[i].text;
            }
            chosen.confidence = confidence;
            chosen.margin = margin;
            merged.push_back(std::move(chosen));
            i0 = ++i;
            j0 = ++j;
            continue;
        }
        const bool ok21 = match_21(i, j, dist);
        const DpCell c21 = ok21
                               ? DpCell{at(i + 2, j + 1).mass + 3u, at(i + 2, j + 1).dist + dist,
                                        at(i + 2, j + 1).qual +
                                            std::min(quantize_conf(tail_a[i].confidence),
                                                     quantize_conf(tail_a[i + 1].confidence)) +
                                            quantize_conf(head_b[j].confidence)}
                               : DpCell{};
        if (ok21 && !dp_better(at(i, j), c21)) {
            take_unmatched(i, j);
            Word chosen = head_b[j];
            chosen.confidence =
                std::max(chosen.confidence, std::min(tail_a[i].confidence, tail_a[i + 1].confidence));
            chosen.margin = std::max(chosen.margin, std::min(tail_a[i].margin, tail_a[i + 1].margin));
            if (j == 0 && i > 0 && starts_upper(chosen.text) && !starts_upper(tail_a[i].text) &&
                !ends_sentence(tail_a[i].text)) {
                chosen.text[0] = static_cast<char>(std::tolower(static_cast<unsigned char>(chosen.text[0])));
            }
            merged.push_back(std::move(chosen));
            i += 2;
            j += 1;
            i0 = i;
            j0 = j;
            continue;
        }
        const bool ok12 = match_12(i, j, dist);
        const DpCell c12 = ok12
                               ? DpCell{at(i + 1, j + 2).mass + 3u, at(i + 1, j + 2).dist + dist,
                                        at(i + 1, j + 2).qual + quantize_conf(tail_a[i].confidence) +
                                            std::min(quantize_conf(head_b[j].confidence),
                                                     quantize_conf(head_b[j + 1].confidence))}
                               : DpCell{};
        if (ok12 && !dp_better(at(i, j), c12)) {
            take_unmatched(i, j);
            Word chosen = std::move(tail_a[i]);
            chosen.confidence =
                std::max(chosen.confidence, std::min(head_b[j].confidence, head_b[j + 1].confidence));
            chosen.margin = std::max(chosen.margin, std::min(head_b[j].margin, head_b[j + 1].margin));
            if (i + 1 == m && j + 2 < n && ends_sentence(chosen.text) && !ends_sentence(head_b[j + 1].text) &&
                !starts_upper(head_b[j + 1].text)) {
                chosen.text.pop_back();
            }
            merged.push_back(std::move(chosen));
            i += 1;
            j += 2;
            i0 = i;
            j0 = j;
            continue;
        }
        if (!dp_better(at(i, j + 1), at(i + 1, j))) {
            ++i;
        } else {
            ++j;
        }
    }
    take_unmatched(m, n);
    for (size_t k = 0; k < merged.size(); ++k) {
        if (k > 0)
            merged[k].start_sample = std::max(merged[k].start_sample, merged[k - 1].start_sample);
        merged[k].end_sample = std::max(merged[k].end_sample, merged[k].start_sample);
    }
    tail_a = std::move(merged);
}

bool stitch_piece(Seam &seam, std::vector<Word> &words, size_t piece_end, bool overlaps_next) {
    bool merged = false;
    if (seam.overlap_end != 0) {
        if (!words.empty()) {
            const auto head_end = std::find_if(words.begin(), words.end(),
                                               [&](const Word &w) { return w.start_sample >= seam.overlap_end; });
            const std::vector<Word> head(std::make_move_iterator(words.begin()), std::make_move_iterator(head_end));
            words.erase(words.begin(), head_end);
            merge_overlap_words(seam.pending, head, seam.overlap_end - Transcriber::piece_overlap, seam.overlap_end);
            merged = true;
        }
        words.insert(words.begin(), std::make_move_iterator(seam.pending.begin()),
                     std::make_move_iterator(seam.pending.end()));
        seam.pending.clear();
        seam.overlap_end = 0;
    }
    if (overlaps_next) {
        const size_t overlap_start = piece_end - Transcriber::piece_overlap;
        const auto tail = std::find_if(words.begin(), words.end(),
                                       [&](const Word &w) { return w.end_sample > overlap_start; });
        seam.pending.assign(std::make_move_iterator(tail), std::make_move_iterator(words.end()));
        words.erase(tail, words.end());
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

std::vector<std::vector<Word>> Transcriber::transcribe_planned_pieces(const float *samples,
                                                                      const std::vector<PlannedPiece> &plan,
                                                                      Language language) {
    std::vector<std::vector<Word>> pieces;
    pieces.reserve(plan.size());
    for (const PlannedPiece &p : plan)
        pieces.push_back(transcribe_words(samples + p.at, p.size, language));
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
    const auto plan = plan_pieces<PlannedPiece>(samples, n, chunk_limit());
    auto piece_words = transcribe_planned_pieces(samples, plan, language);
    if (piece_words.size() != plan.size())
        throw std::logic_error("transcribe_planned_pieces count mismatch");
    Seam seam;
    for (size_t idx = 0; idx < plan.size(); ++idx) {
        const PlannedPiece &p = plan[idx];
        auto &piece = piece_words[idx];
        // A piece that shares samples with a neighbour is merged with it by the place of its words.
        const bool seamed = p.overlaps_next || seam.overlap_end != 0;
        finalize_piece_timestamps(piece, p.at, p.size);
        if (seamed)
            stitch_piece(seam, piece, p.at + p.size, p.overlaps_next);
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

std::unique_ptr<Transcriber> make_transcriber(Backend backend, const std::string &model_dir, Precision precision) {
    if (backend != Backend::cohere_coreml)
        throw std::invalid_argument("unknown backend");
    return make_cohere_coreml_transcriber(model_dir, precision);
}
} // namespace dictate
