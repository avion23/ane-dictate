#include "asr/cohere/coverage.hpp"

#include "core/audio_io.hpp"
#include "core/stream.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <utility>

namespace dictate::cohere {
namespace {
constexpr std::size_t kSeamDedupGap = 2 * kHoleSnapSamples; // 300 ms, matching +-150 ms hole-snap window

// Largest k in [1, min(4, left_n, right_n)] where left's trailing k words match right's leading k words
// across an acoustically adjacent seam (skipping disjoint genuine repeats separated by > max_gap_samples).
std::size_t seam_overlap_count(const Word *left, std::size_t left_n, const Word *right, std::size_t right_n,
                               std::size_t max_gap_samples) noexcept {
    if (left_n == 0 || right_n == 0)
        return 0;
    if (left[left_n - 1].end_sample > 0 && right[0].end_sample > 0 &&
        right[0].start_sample > left[left_n - 1].end_sample + max_gap_samples) {
        return 0;
    }
    const std::size_t max_k = std::min({std::size_t(4), left_n, right_n});
    for (std::size_t k = max_k; k > 0; --k) {
        bool match = true;
        for (std::size_t i = 0; i < k; ++i) {
            if (!same_word(left[left_n - k + i].text, right[i].text)) {
                match = false;
                break;
            }
        }
        if (match)
            return k;
    }
    return 0;
}
} // namespace

Coverage detect_holes(const float *pcm, std::size_t samples, const float *attention, std::size_t frames) noexcept {
    if (!pcm || !attention || frames > kMaxCoverageFrames || frames < std::size_t(kMinHoleFrames + 2) ||
        samples < std::size_t(audio::sample_rate)) {
        return Coverage{};
    }
    for (std::size_t t = 0; t < frames; ++t) {
        if (!std::isfinite(attention[t]))
            return Coverage{};
    }

    std::array<uint8_t, kMaxCoverageFrames> voiced{};
    std::array<float, kMaxCoverageFrames> robust_attn{};
    fill_voiced_frames(pcm, samples, frame_samples, voiced.data(), frames);
    const double piece_rms = ac_level(pcm, samples);
    const double hole_min_rms = std::max(audio::speech_gate_rms, 0.22 * piece_rms);

    // 7-frame trimmed-mean coverage over interior frames [1, valid_t - 1), dropping the single peak element so
    // isolated 1-frame attention spikes (e.g. BOS bleed or stray consonant peak) never shatter a missed clause.
    const int valid_t = static_cast<int>(frames);
    const int t_start = 1;
    const int t_end = valid_t - 1;
    for (int t = t_start; t < t_end; ++t) {
        const int w_lo = std::max(t_start, t - 3);
        const int w_hi = std::min(t_end - 1, t + 3);
        float sum = 0.f;
        float max_v = 0.f;
        int cnt = 0;
        for (int w = w_lo; w <= w_hi; ++w) {
            const float v = attention[std::size_t(w)];
            sum += v;
            if (v > max_v)
                max_v = v;
            ++cnt;
        }
        robust_attn[std::size_t(t)] = cnt > 1 ? ((sum - max_v) / float(cnt - 1)) : sum;
    }

    constexpr std::size_t kMaxCandidateHoles = kMaxCoverageFrames / std::size_t(kMinHoleFrames) + 1;
    std::array<VoicedHole, kMaxCandidateHoles> all{};
    std::size_t all_count = 0;
    int run_lo = -1;
    for (int t = t_start; t <= t_end; ++t) {
        const bool low = (t < t_end) && robust_attn[std::size_t(t)] < kHoleRobustAttnThreshold;
        if (low) {
            if (run_lo < 0)
                run_lo = t;
        } else if (run_lo >= 0) {
            const int run_hi = t;
            if (run_hi - run_lo >= kMinHoleFrames) {
                int last_solid_before = -1;
                for (int k = run_lo - 1; k >= t_start; --k) {
                    if (robust_attn[std::size_t(k)] >= kSolidAttnThreshold) {
                        last_solid_before = k;
                        break;
                    }
                }
                int search_lo = run_lo;
                if (last_solid_before >= 0) {
                    // Exclude the preceding word's own continuously voiced syllable tail past last_solid_before
                    // (both interior and tail holes) before measuring uncovered speech, stopping on >= 2 unvoiced frames.
                    const int tail_cap = std::min(run_hi, last_solid_before + 1 + kMaxAttachedWordTailFrames);
                    int unvoiced_run = 0;
                    int attached_end = last_solid_before + 1;
                    for (int k = last_solid_before + 1; k < tail_cap; ++k) {
                        if (voiced[std::size_t(k)] != 0) {
                            unvoiced_run = 0;
                            attached_end = k + 1;
                        } else if (++unvoiced_run >= 2) {
                            break;
                        }
                    }
                    search_lo = std::max(run_lo, attached_end);
                }
                int v_lo = -1;
                int v_hi = -1;
                int v_cnt = 0;
                for (int k = search_lo; k < run_hi; ++k) {
                    if (voiced[std::size_t(k)] != 0) {
                        if (v_lo < 0)
                            v_lo = k;
                        v_hi = k + 1;
                        ++v_cnt;
                    }
                }
                if (v_cnt >= kMinVoicedFrames && v_hi - v_lo >= kMinVoicedSpan) {
                    bool solid_after = false;
                    for (int k = v_hi; k < t_end; ++k) {
                        if (robust_attn[std::size_t(k)] >= kSolidAttnThreshold) {
                            solid_after = true;
                            break;
                        }
                    }
                    const bool is_head = (last_solid_before < 0);
                    const bool is_tail = !solid_after;
                    bool keep_hole = true;
                    if (is_tail && !is_head) {
                        // A single-token multisyllabic word ("implementation") concentrates L2 attention on its onset
                        // while leaving its remaining voiced syllables continuously attached after last_solid_before.
                        int max_unvoiced_gap = 0;
                        int cur_gap = 0;
                        for (int k = last_solid_before + 1; k < v_lo; ++k) {
                            if (voiced[std::size_t(k)] == 0) {
                                ++cur_gap;
                                if (cur_gap > max_unvoiced_gap)
                                    max_unvoiced_gap = cur_gap;
                            } else {
                                cur_gap = 0;
                            }
                        }
                        if (max_unvoiced_gap < 2 &&
                            (v_hi - v_lo < kMinAttachedTailVoicedSpan || v_cnt < kMinAttachedTailVoicedFrames)) {
                            keep_hole = false;
                        }
                    }
                    if (keep_hole) {
                        const std::size_t lo_s = std::size_t(v_lo) * frame_samples;
                        const std::size_t hi_s = std::min(samples, std::size_t(v_hi) * frame_samples);
                        if (hi_s <= lo_s || ac_level(pcm + lo_s, hi_s - lo_s) < hole_min_rms)
                            keep_hole = false;
                    }
                    if (keep_hole && all_count < all.size())
                        all[all_count++] = VoicedHole{is_head ? 0 : v_lo, is_tail ? valid_t : v_hi, is_head, is_tail};
                }
            }
            run_lo = -1;
        }
    }
    if (all_count == 0)
        return Coverage{};
    std::sort(all.begin(), all.begin() + std::ptrdiff_t(all_count),
              [](VoicedHole a, VoicedHole b) { return (a.t_hi - a.t_lo) > (b.t_hi - b.t_lo); });
    Coverage out{};
    out.count = std::min<std::size_t>(all_count, kMaxRecoveredHoles);
    for (std::size_t i = 0; i < out.count; ++i)
        out.holes[i] = all[i];
    std::sort(out.holes.begin(), out.holes.begin() + std::ptrdiff_t(out.count),
              [](VoicedHole a, VoicedHole b) { return a.t_lo < b.t_lo; });
    return out;
}

SliceWindow compute_hole_slice(const float *samples, std::size_t n, std::size_t eff_n, const VoicedHole &hole,
                               const std::vector<Word> &words) {
    if (!samples || eff_n == 0 || hole.t_lo < 0 || hole.t_hi <= hole.t_lo)
        return SliceWindow{};
    const std::size_t raw_lo = std::size_t(hole.t_lo) * frame_samples;
    const std::size_t raw_hi = std::min(eff_n, std::size_t(hole.t_hi) * frame_samples);
    std::size_t slice_start =
        hole.is_head ? 0
                     : quietest_point(samples, raw_lo > kHoleSnapSamples ? raw_lo - kHoleSnapSamples : 0,
                                      std::min(eff_n, raw_lo + kHoleSnapSamples));
    if (hole.is_tail && !hole.is_head && !words.empty() && words.back().start_sample > 0) {
        const std::size_t min_tail_start = words.back().start_sample + kTailMinStartWordOffsetFrames * frame_samples;
        if (slice_start < min_tail_start)
            slice_start = std::min(eff_n, min_tail_start);
    }
    const std::size_t slice_end =
        hole.is_tail ? std::min(n, eff_n)
                     : quietest_point(samples, raw_hi > kHoleSnapSamples ? raw_hi - kHoleSnapSamples : 0,
                                      std::min(eff_n, raw_hi + kHoleSnapSamples));
    if (slice_end <= slice_start || slice_end - slice_start < std::size_t(2 * hop) ||
        is_silent(samples + slice_start, slice_end - slice_start)) {
        return SliceWindow{slice_start, slice_end, false};
    }
    return SliceWindow{slice_start, slice_end, true};
}

bool should_accept_hole_words(const VoicedHole &hole, const std::vector<Word> &existing_words,
                              const std::vector<Word> &hole_words, std::size_t slice_start) noexcept {
    if (hole_words.empty())
        return false;
    const bool effective_tail =
        !hole.is_head && !existing_words.empty() &&
        (hole.is_tail ||
         (existing_words.back().end_sample > 0 && slice_start + kSeamDedupGap >= existing_words.back().end_sample));
    if (effective_tail) {
        float sum_conf = 0.0f;
        for (const Word &w : hole_words)
            sum_conf += w.confidence;
        const float mean_conf = sum_conf / float(hole_words.size());
        if (mean_conf < 0.72f)
            return false;
        if (hole_words.size() == 1 && existing_words.back().end_sample > 0) {
            if (hole_words.front().confidence < kMinSingleWordTailConfidence &&
                slice_start <= existing_words.back().end_sample + kTailRejectEndSlackFrames * frame_samples) {
                return false;
            }
            const std::string &prev = existing_words.back().text;
            const bool prev_has_digit =
                std::any_of(prev.begin(), prev.end(), [](unsigned char c) { return c >= '0' && c <= '9'; });
            if (prev_has_digit && slice_start <= existing_words.back().end_sample + std::size_t(audio::sample_rate) * 12 / 10)
                return false;
        }
    }
    return true;
}

void splice_hole_words(std::vector<Word> &words, std::vector<Word> &&hole_words, std::size_t slice_start,
                       std::size_t slice_end, bool is_head, bool is_tail) {
    if (hole_words.empty())
        return;
    for (Word &w : hole_words) {
        if (w.end_sample > 0) {
            w.start_sample += slice_start;
            w.end_sample += slice_start;
        }
    }
    if (words.empty()) {
        words = std::move(hole_words);
        return;
    }

    if (is_head && !is_tail) {
        const std::size_t overlap =
            seam_overlap_count(hole_words.data(), hole_words.size(), words.data(), words.size(), kSeamDedupGap);
        if (overlap > 0)
            hole_words.resize(hole_words.size() - overlap);
        if (hole_words.empty())
            return;
        for (Word &w : words) {
            if (w.start_sample < slice_end) {
                w.start_sample = slice_end;
                if (w.end_sample < w.start_sample)
                    w.end_sample = w.start_sample;
            } else {
                break;
            }
        }
        if (words.front().start_sample <= hole_words.back().end_sample + kMaxMidSentenceSpliceGap)
            (void)strip_synthetic_boundary_period(hole_words.back().text);
        hole_words.reserve(hole_words.size() + words.size());
        for (Word &w : words)
            hole_words.push_back(std::move(w));
        words = std::move(hole_words);
        return;
    }

    if (is_tail && !is_head) {
        const std::size_t tail_gap =
            (words.back().end_sample > 0 && slice_start <= words.back().end_sample + std::size_t(audio::sample_rate))
                ? std::size_t(audio::sample_rate)
                : kSeamDedupGap;
        const std::size_t start_idx =
            seam_overlap_count(words.data(), words.size(), hole_words.data(), hole_words.size(), tail_gap);
        if (start_idx < hole_words.size() &&
            (hole_words[start_idx].start_sample <= words.back().end_sample + kMaxMidSentenceSpliceGap ||
             slice_start <= words.back().end_sample + kMaxMidSentenceSpliceGap)) {
            (void)strip_synthetic_boundary_period(words.back().text);
        }
        words.reserve(words.size() + (hole_words.size() - start_idx));
        for (std::size_t i = start_idx; i < hole_words.size(); ++i)
            words.push_back(std::move(hole_words[i]));
        return;
    }

    if (is_head && is_tail) {
        if (hole_words.size() > words.size())
            words = std::move(hole_words);
        return;
    }

    // Interior hole: replace existing words whose midpoint lies strictly inside (slice_start, slice_end)
    // when the re-decoded span covers at least as many words, deduplicating up to 4 words on each seam.
    std::size_t insert_at = 0;
    while (insert_at < words.size() && (words[insert_at].start_sample + words[insert_at].end_sample) / 2 <= slice_start)
        ++insert_at;
    std::size_t keep_after = insert_at;
    while (keep_after < words.size() && (words[keep_after].start_sample + words[keep_after].end_sample) / 2 < slice_end)
        ++keep_after;
    const std::size_t left_gap =
        (insert_at == words.size() && insert_at > 0 && words.back().end_sample > 0 &&
         slice_start <= words.back().end_sample + std::size_t(audio::sample_rate))
            ? std::size_t(audio::sample_rate)
            : kSeamDedupGap;
    const std::size_t start_idx =
        insert_at > 0 ? seam_overlap_count(words.data(), insert_at, hole_words.data(), hole_words.size(), left_gap)
                      : 0;
    const std::size_t right_overlap =
        (keep_after < words.size() && hole_words.size() > start_idx)
            ? seam_overlap_count(hole_words.data() + start_idx, hole_words.size() - start_idx,
                                 words.data() + keep_after, words.size() - keep_after, kSeamDedupGap)
            : 0;
    const std::size_t end_idx = hole_words.size() - right_overlap;
    if (keep_after > insert_at) {
        if (end_idx - start_idx < keep_after - insert_at)
            return;
        words.erase(words.begin() + std::ptrdiff_t(insert_at), words.begin() + std::ptrdiff_t(keep_after));
        keep_after = insert_at;
    }
    if (end_idx > start_idx) {
        if (insert_at > 0 &&
            hole_words[start_idx].start_sample <= words[insert_at - 1].end_sample + kMaxMidSentenceSpliceGap) {
            (void)strip_synthetic_boundary_period(words[insert_at - 1].text);
        }
        if (keep_after < words.size() &&
            words[keep_after].start_sample <= hole_words[end_idx - 1].end_sample + kMaxMidSentenceSpliceGap) {
            (void)strip_synthetic_boundary_period(hole_words[end_idx - 1].text);
        }
    }
    words.insert(words.begin() + std::ptrdiff_t(insert_at),
                 std::make_move_iterator(hole_words.begin() + std::ptrdiff_t(start_idx)),
                 std::make_move_iterator(hole_words.begin() + std::ptrdiff_t(end_idx)));
}

} // namespace dictate::cohere
