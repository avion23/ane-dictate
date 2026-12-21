#pragma once

#include "asr/cohere/cohere_kernels.hpp"
#include "core/types.hpp"

#include <array>
#include <cstddef>
#include <vector>

namespace dictate::cohere {

inline constexpr float kHoleRobustAttnThreshold = 0.035f;
inline constexpr float kSolidAttnThreshold = 0.05f;
inline constexpr int kMinHoleFrames = 9;                // >= 0.72 s raw low-attention run
inline constexpr int kMinVoicedSpan = 9;                // >= 0.72 s trimmed voiced span
inline constexpr int kMinVoicedFrames = 7;              // >= 0.56 s active voiced frames
inline constexpr int kMaxAttachedWordTailFrames = 14;   // <= 1.12 s single-word tail past last solid attention frame
inline constexpr int kMinAttachedTailVoicedSpan = 13;   // >= 1.04 s when continuously voiced off last attended word
inline constexpr int kMinAttachedTailVoicedFrames = 10; // >= 0.80 s active voiced frames for attached tail
inline constexpr float kMinSingleWordTailConfidence = 0.75f;
inline constexpr std::size_t kTailMinStartWordOffsetFrames = 3;
inline constexpr std::size_t kTailRejectEndSlackFrames = 4;
inline constexpr std::size_t kHoleSnapSamples = std::size_t(audio::sample_rate) * 15 / 100; // +-150 ms
inline constexpr std::size_t kMaxMidSentenceSpliceGap = std::size_t(audio::sample_rate) * 6 / 10; // 600 ms
inline constexpr std::size_t kMaxCoverageFrames = std::size_t(bucket_large);
inline constexpr std::size_t kMaxCoverageHoles = 4;
inline constexpr std::size_t kMaxRecoveredHoles = 2;

struct VoicedHole {
    int t_lo = 0;
    int t_hi = 0;
    bool is_head = false;
    bool is_tail = false;
};

struct Coverage {
    std::array<VoicedHole, kMaxCoverageHoles> holes{};
    std::size_t count = 0;
};

static_assert(sizeof(Coverage) <= 64);

struct SliceWindow {
    std::size_t start = 0;
    std::size_t end = 0;
    bool valid = false;
};

// Detects up to kMaxRecoveredHoles longest uncovered voiced holes within kMaxCoverageFrames.
// Zero heap allocation; rejects null pointers, frames > kMaxCoverageFrames, and non-finite attention values.
Coverage detect_holes(const float *pcm, std::size_t samples, const float *attention, std::size_t frames) noexcept;

// Computes quiet-point-snapped audio slice bounds for a detected hole (preserving tail word-start protection).
SliceWindow compute_hole_slice(const float *samples, std::size_t n, std::size_t eff_n, const VoicedHole &hole,
                               const std::vector<Word> &words);

// Rejects empty results and low-confidence (< 0.75) 1-word tail slices adjacent to the preceding word.
bool should_accept_hole_words(const VoicedHole &hole, const std::vector<Word> &existing_words,
                              const std::vector<Word> &hole_words, std::size_t slice_start) noexcept;

// Splices re-decoded hole words into `words`, stripping synthetic boundary periods across mid-sentence seams.
void splice_hole_words(std::vector<Word> &words, std::vector<Word> &&hole_words, std::size_t slice_start,
                       std::size_t slice_end, bool is_head, bool is_tail);

} // namespace dictate::cohere
