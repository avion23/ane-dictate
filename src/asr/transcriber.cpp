#include "asr/transcriber.hpp"

#include "asr/cohere/cohere_coreml.hpp"
#include "asr/parakeet/parakeet_coreml.hpp"
#if !defined(ANE_DICTATE_COREML_ONLY)
#include "asr/parakeet/parakeet_ane.hpp"
#include "asr/whistle/backend.hpp"
#endif
#include "core/audio_io.hpp"
#include "core/stream.hpp"
#if ANE_DICTATE_MLX
#include "asr/parakeet/parakeet_mlx.hpp"
#endif

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <iterator>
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

struct Piece {
    size_t at, size;
    bool overlaps_next; // cut through speech: the next piece starts piece_overlap before this one ends
};

// The consecutive pieces of at most `limit` samples a clip is transcribed in.
std::vector<Piece> plan_pieces(const std::vector<float> &samples, size_t limit) {
    std::vector<Piece> plan;
    for (size_t at = 0; at < samples.size();) {
        const float *rest = samples.data() + at;
        const size_t left = samples.size() - at;
        const size_t size = piece_size(rest, left, limit);
        const bool overlaps_next = cut_needs_overlap(rest, left, size, Transcriber::piece_overlap);
        plan.push_back({at, size, overlaps_next});
        at += overlaps_next ? size - Transcriber::piece_overlap : size;
    }
    return plan;
}

// The words as one line of text.
std::string join_words(const std::vector<Word> &words) {
    std::string text;
    for (const auto &w : words) {
        if (!text.empty())
            text += ' ';
        text += w.text;
    }
    return text;
}

size_t midpoint(const Word &w) {
    return w.end_sample > w.start_sample ? w.start_sample + (w.end_sample - w.start_sample) / 2 : w.start_sample;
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
    if (std::any_of(words.begin(), words.end(), [](const Word &w) { return w.end_sample == 0; })) {
        size_t chars = 0;
        for (const auto &w : words)
            chars += w.text.size() + 1;
        size_t seen = 0;
        for (auto &w : words) {
            w.start_sample = size * seen / chars;
            seen += w.text.size() + 1;
            w.end_sample = size * seen / chars;
        }
        return;
    }
    // Repair collapsed frame-0 attention-sink prefixes (>= 2 leading words starting at sample 0) so overlap seams
    // align against true acoustic positions instead of [0, 40 ms].
    if (words.size() >= 2 && words[0].start_sample == 0 && words[1].start_sample == 0) {
        size_t p = 1;
        while (p + 1 < words.size() && words[p + 1].start_sample == 0)
            ++p;
        const size_t hi = (p + 1 < words.size()) ? std::min(size, words[p + 1].start_sample) : size;
        if (hi > 0) {
            size_t chars = 0;
            for (size_t i = 0; i <= p; ++i)
                chars += words[i].text.size() + 1;
            size_t seen = 0;
            for (size_t i = 0; i <= p; ++i) {
                words[i].start_sample = hi * seen / chars;
                seen += words[i].text.size() + 1;
                words[i].end_sample = std::max(words[i].start_sample, hi * seen / chars);
            }
        }
    }
}

void merge_overlap_words(std::vector<Word> &tail_a, const std::vector<Word> &head_b, size_t overlap_start,
                         size_t overlap_end) {
    constexpr size_t max_drift = sample_rate * 64 / 100; // 640 ms
    const size_t seam = overlap_start + (overlap_end - overlap_start) / 2;
    const size_t m = tail_a.size(), n = head_b.size();
    // The same word heard twice. A piece that starts inside speech places its first words late, by up to a few
    // hundred ms, so the two hearings need not share samples; conversely, an onset-anchored model whose end_sample
    // spans a trailing pause can shift the midpoint past max_drift while the two hearings overlap and share the same
    // onset. Two hearings that share no samples and lie each on the side of its own piece's edge are two fragments.
    const auto same = [&](size_t i, size_t j) {
        const Word &a = tail_a[i], &b = head_b[j];
        const size_t mid_a = midpoint(a), mid_b = midpoint(b);
        const bool disjoint = a.start_sample >= b.end_sample || b.start_sample >= a.end_sample;
        const size_t mid_diff = mid_a > mid_b ? mid_a - mid_b : mid_b - mid_a;
        const size_t start_diff =
            a.start_sample > b.start_sample ? a.start_sample - b.start_sample : b.start_sample - a.start_sample;
        const bool time_aligned = mid_diff <= max_drift || (!disjoint && start_diff <= max_drift);
        return time_aligned && !(disjoint && mid_a > seam && mid_b <= seam) && same_word(a.text, b.text);
    };
    // lcs[i * (n + 1) + j]: the most words tail_a[i, m) and head_b[j, n) have in common, in order.
    std::vector<uint32_t> lcs((m + 1) * (n + 1), 0);
    const auto at = [&](size_t i, size_t j) -> uint32_t & { return lcs[i * (n + 1) + j]; };
    for (size_t i = m; i-- > 0;)
        for (size_t j = n; j-- > 0;)
            at(i, j) = std::max({at(i + 1, j), at(i, j + 1), same(i, j) ? at(i + 1, j + 1) + 1 : 0});

    std::vector<Word> merged;
    merged.reserve(m + n);
    size_t i0 = 0, j0 = 0; // the words before these are merged
    // Between two anchors each piece is believed on its side of the seam, and past it where the other piece heard
    // nothing at all: after the last word of the earlier piece, before the first word of the later one.
    const size_t a_heard_to = m ? tail_a[m - 1].end_sample : 0;
    const size_t b_heard_from = n ? head_b[0].start_sample : SIZE_MAX;
    const auto take_unmatched = [&](size_t i1, size_t j1) {
        const size_t i_start = i0, j_start = j0;
        const size_t before = merged.size();
        for (; i0 < i1; ++i0)
            if (midpoint(tail_a[i0]) <= seam || tail_a[i0].end_sample <= b_heard_from)
                merged.push_back(std::move(tail_a[i0]));
        for (; j0 < j1; ++j0)
            if (midpoint(head_b[j0]) > seam || head_b[j0].start_sample >= a_heard_to)
                merged.push_back(head_b[j0]);
        if (merged.size() == before && i_start < i1 && j_start < j1) {
            const size_t a_lo = tail_a[i_start].start_sample, a_hi = tail_a[i1 - 1].end_sample;
            const size_t b_lo = head_b[j_start].start_sample, b_hi = head_b[j1 - 1].end_sample;
            const size_t mid_a = a_hi > a_lo ? a_lo + (a_hi - a_lo) / 2 : a_lo;
            const size_t mid_b = b_hi > b_lo ? b_lo + (b_hi - b_lo) / 2 : b_lo;
            const size_t dist_a = mid_a > seam ? mid_a - seam : seam - mid_a;
            const size_t dist_b = mid_b > seam ? mid_b - seam : seam - mid_b;
            if (dist_a <= dist_b) {
                for (size_t k = i_start; k < i1; ++k)
                    merged.push_back(std::move(tail_a[k]));
            } else {
                for (size_t k = j_start; k < j1; ++k)
                    merged.push_back(head_b[k]);
            }
        }
    };
    const auto ends_sentence = [](std::string_view s) {
        return !s.empty() && (s.back() == '.' || s.back() == '!' || s.back() == '?');
    };
    const auto starts_upper = [](std::string_view s) {
        return !s.empty() && std::isupper(static_cast<unsigned char>(s.front())) != 0;
    };
    for (size_t i = 0, j = 0; i < m && j < n;) {
        if (same(i, j) && at(i, j) == at(i + 1, j + 1) + 1) {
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
        } else if (at(i + 1, j) >= at(i, j + 1)) {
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

void join_resumed(std::vector<Word> &tail_a, std::vector<Word> &words_b, size_t from, size_t overlap_end) {
    constexpr size_t max_drift = sample_rate * 64 / 100; // 640 ms, as merge_overlap_words()
    const size_t m = tail_a.size();
    const size_t n = size_t(std::find_if(words_b.begin(), words_b.end(),
                                         [&](const Word &w) { return w.start_sample >= overlap_end; }) -
                            words_b.begin());
    const auto same = [&](size_t i, size_t j) {
        const Word &a = tail_a[i], &b = words_b[j];
        const size_t mid_a = midpoint(a), mid_b = midpoint(b);
        if ((mid_a > mid_b ? mid_a - mid_b : mid_b - mid_a) > max_drift)
            return false;
        const bool disjoint = a.start_sample >= b.end_sample || b.start_sample >= a.end_sample;
        const bool across_from = (mid_a < from) != (mid_b < from);
        if (disjoint && across_from && (i + 1 < m || j > 0))
            return false;
        return same_word(a.text, b.text);
    };
    // lcs[i * (n + 1) + j]: the most words tail_a[i, m) and words_b[j, n) have in common, in order.
    std::vector<uint32_t> lcs((m + 1) * (n + 1), 0);
    const auto at = [&](size_t i, size_t j) -> uint32_t & { return lcs[i * (n + 1) + j]; };
    for (size_t i = m; i-- > 0;)
        for (size_t j = n; j-- > 0;)
            at(i, j) = std::max({at(i + 1, j), at(i, j + 1), same(i, j) ? at(i + 1, j + 1) + 1 : 0});
    for (size_t i = 0, j = 0; i < m && j < n;) {
        if (same(i, j) && at(i, j) == at(i + 1, j + 1) + 1) {
            // The first word both wrote: the earlier piece up to it, the later piece from it on.
            tail_a.resize(i);
            words_b.erase(words_b.begin(), words_b.begin() + std::ptrdiff_t(j));
            return;
        }
        if (at(i + 1, j) >= at(i, j + 1))
            ++i;
        else
            ++j;
    }
    tail_a.erase(std::remove_if(tail_a.begin(), tail_a.end(), [&](const Word &w) { return w.start_sample >= from; }),
                 tail_a.end());
}

bool stitch_piece(Seam &seam, std::vector<Word> &words, size_t piece_end, bool overlaps_next,
                  std::optional<size_t> from) {
    bool merged = false;
    if (seam.overlap_end != 0) {
        if (from && !words.empty()) {
            join_resumed(seam.pending, words, *from, seam.overlap_end);
            merged = true;
        } else if (!words.empty()) {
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

PieceWords Transcriber::transcribe_words(const float *samples, size_t n, Language language, std::optional<size_t>) {
    PieceWords out;
    for (auto &word : split_words(transcribe(samples, n, language)))
        out.words.push_back({std::move(word), 0, 0, 1.f});
    return out;
}

PieceWords Transcriber::piece_words(const float *samples, size_t n, Language language,
                                    std::optional<size_t> resume_at) {
    if (n > chunk_limit())
        throw std::invalid_argument("a piece is longer than the model's chunk limit");
    timing_ = {};
    PieceWords out;
    if (n >= sample_rate / 100)
        out = transcribe_words(samples, n, language, resume_at);
    timing_.chunks = 1;
    return out;
}


std::vector<Word> Transcriber::words(const std::vector<float> &samples, Language language) {
    timing_ = {};
    std::vector<Word> out;
    if (samples.size() < sample_rate / 100)
        return out;
    const auto plan = plan_pieces(samples, chunk_limit());
    Seam seam;
    std::optional<size_t> resume_at; // set behind a piece that is cut through speech
    for (const Piece &p : plan) {
        auto [piece, from] = transcribe_words(samples.data() + p.at, p.size, language, resume_at);
        resume_at = p.overlaps_next ? std::optional<size_t>(p.size - piece_overlap) : std::nullopt;
        // A piece that shares samples with a neighbour is merged with it by the place of its words.
        const bool seamed = p.overlaps_next || seam.overlap_end != 0;
        if (seamed)
            place_untimed(piece, p.size);
        for (auto &word : piece) {
            if (word.end_sample) {
                word.start_sample += p.at;
                word.end_sample += p.at;
            }
        }
        if (seamed)
            stitch_piece(seam, piece, p.at + p.size, p.overlaps_next,
                         from ? std::optional<size_t>(p.at + *from) : std::nullopt);
        out.insert(out.end(), std::make_move_iterator(piece.begin()), std::make_move_iterator(piece.end()));
    }
    timing_.chunks = plan.size();
    return out;
}

std::string Transcriber::operator()(const std::vector<float> &samples, Language language) {
    return join_words(words(samples, language));
}

std::unique_ptr<Transcriber> make_transcriber(Backend backend, const std::string &model_dir, Precision precision) {
    switch (backend) {
    case Backend::parakeet_coreml:
        return make_parakeet_coreml_transcriber(model_dir, precision);
    case Backend::cohere_coreml:
        return make_cohere_coreml_transcriber(model_dir, precision);
#if !defined(ANE_DICTATE_COREML_ONLY)
    case Backend::parakeet_ane:
        return make_parakeet_ane_transcriber(model_dir, precision);
    case Backend::parakeet_mlx:
#if ANE_DICTATE_MLX
        return make_parakeet_mlx_transcriber(model_dir, precision);
#else
        throw std::runtime_error(
            "this build has no MLX backend (configure with -DANE_DICTATE_MLX=ON and MLX, or use --backend parakeet-ane)");
#endif
    case Backend::whistle: // one model, no precision to choose
        return make_whistle_transcriber(model_dir);
#else
    case Backend::parakeet_ane:
    case Backend::parakeet_mlx:
    case Backend::whistle:
        throw std::runtime_error("only parakeet-coreml and cohere-coreml are enabled in CoreML-only builds");
#endif
    }
    throw std::invalid_argument("unknown backend");
}
} // namespace dictate
