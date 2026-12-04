#pragma once
#include "core/audio_io.hpp"
#include "core/types.hpp"

#include <algorithm>
#include <cstddef>
#include <utility>
#include <vector>

namespace dictate {
// The samples of one recording, addressed by their absolute index since reset(). A bounded window keeps all of them
// and accepts at most max_record_samples. An unlimited one accepts everything (or, given a cap, everything its reader
// has not let pile up past it); its reader releases the samples it is done with through discard_before(), so memory
// follows what is still unread instead of the recording's length.
class SampleWindow {
    std::vector<float> samples_; // samples_[i] is absolute sample base_ + i
    size_t base_ = 0;
    size_t limit_ = max_record_samples; // the most samples held at once; 0: no limit
    bool unlimited_ = false;

    size_t rel(size_t abs_sample) const { return abs_sample > base_ ? abs_sample - base_ : 0; }

  public:
    // An unlimited recording holds the live window (at most 22 s) plus the step discard_before() lets accumulate, so
    // 64 s (4 MB) is not outgrown while its reader keeps up.
    static constexpr size_t unlimited_reserve = 64 * sample_rate;
    static constexpr size_t discard_step = 8 * sample_rate;

    // Empties the window and reserves it up front (untouched pages cost nothing), so appending does not reallocate.
    // `max_unread` > 0 caps how many samples an unlimited window holds at once (a platform that must bound memory
    // when its reader stalls); 0 leaves it to grow. A bounded window always holds at most max_record_samples.
    void reset(bool unlimited, size_t max_unread = 0) {
        samples_.clear();
        base_ = 0;
        unlimited_ = unlimited;
        limit_ = unlimited ? max_unread : max_record_samples;
        samples_.reserve(!unlimited ? max_record_samples : limit_ ? std::min(limit_, unlimited_reserve) : unlimited_reserve);
    }

    // How many of `n` incoming samples the window takes, with room made for them: what is left of its limit, or all
    // of them without one (growing geometrically if a stalled reader let the reserve fill up, never past the limit).
    size_t accept(size_t n) {
        const size_t keep = limit_ ? std::min(n, limit_ - std::min(limit_, samples_.size())) : n;
        if (samples_.capacity() - samples_.size() < keep) {
            const size_t grown = std::max(2 * samples_.capacity(), samples_.size() + keep);
            samples_.reserve(limit_ ? std::min(grown, limit_) : grown);
        }
        return keep;
    }
    void push(float sample) { samples_.push_back(sample); }

    // accept(n), then appends the `kept` first samples of src sanitized (NaN becomes 0, the rest is clamped to
    // [-1, 1]). Returns the appended samples, valid until the window changes again.
    const float *append_sanitized(const float *src, size_t n, size_t &kept) {
        kept = accept(n);
        const size_t at = samples_.size();
        dictate::append_sanitized(samples_, src, kept);
        return samples_.data() + at;
    }

    // The absolute index of the oldest sample still held.
    size_t base() const { return base_; }
    // One past the absolute index of the newest sample.
    size_t end() const { return base_ + samples_.size(); }
    size_t held() const { return samples_.size(); }
    size_t capacity() const { return samples_.capacity(); }

    // A copy of the samples from absolute index `from` on (empty if there are none). A `from` that was already
    // discarded yields the samples from the oldest one still held.
    std::vector<float> snapshot(size_t from) const {
        const size_t at = rel(from);
        if (at >= samples_.size())
            return {};
        return {samples_.begin() + std::ptrdiff_t(at), samples_.end()};
    }

    // Empties the window and returns the samples from absolute index `from` on.
    std::vector<float> take_from(size_t from) {
        auto all = std::exchange(samples_, {});
        const size_t drop = std::min(rel(from), all.size());
        all.erase(all.begin(), all.begin() + std::ptrdiff_t(drop));
        base_ = 0;
        return all;
    }

    // Unlimited windows only: releases the samples before absolute index `abs_sample` once at least discard_step of
    // them have accumulated, so the window is compacted about every 8 s rather than on every call. Keeps the capacity.
    void discard_before(size_t abs_sample) {
        if (!unlimited_ || abs_sample < base_ + discard_step)
            return;
        const size_t drop = std::min(abs_sample - base_, samples_.size());
        samples_.erase(samples_.begin(), samples_.begin() + std::ptrdiff_t(drop));
        base_ += drop;
    }
};
} // namespace dictate
