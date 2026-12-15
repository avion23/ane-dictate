#pragma once
#include "core/audio_io.hpp"
#include "core/types.hpp"

#include <algorithm>
#include <cstddef>
#include <utility>
#include <vector>

namespace dictate {
// The samples of one recording, addressed by their absolute index since reset(). An unbounded window keeps every
// sample without cap and ignores discard_before(). A sliding_window accepts everything its reader has not let pile
// up past max_unread; its reader releases processed samples through discard_before(), so memory follows what is still
// unread instead of the recording's length.
class SampleWindow {
  public:
    enum class Mode : uint8_t { unbounded, sliding_window };

  private:
    std::vector<float> samples_; // samples_[i] is absolute sample base_ + i
    size_t base_ = 0;
    size_t released_to_ = 0; // high-water abs index released by discard_before() in sliding_window mode
    size_t limit_ = 0;       // the most samples held at once in sliding_window mode; 0: no limit
    Mode mode_ = Mode::unbounded;

    size_t rel(size_t abs_sample) const noexcept { return abs_sample > base_ ? abs_sample - base_ : 0; }

    void compact_released() {
        if (mode_ != Mode::sliding_window || released_to_ <= base_)
            return;
        const size_t drop = std::min(released_to_ - base_, samples_.size());
        if (drop == 0)
            return;
        if (drop == samples_.size())
            samples_.clear();
        else
            samples_.erase(samples_.begin(), samples_.begin() + std::ptrdiff_t(drop));
        base_ += drop;
    }

  public:
    struct AudioView {
        const float *data = nullptr;
        size_t size = 0;
        size_t start = 0; // max(from, base()): absolute index of data[0]
        size_t end = 0;   // one past the absolute index of the newest sample
    };
    // A sliding_window holds the live window (at most 22 s) plus the step discard_before() lets accumulate, so
    // 64 s (4 MB) is not outgrown while its reader keeps up. Unbounded recordings grow geometrically as needed.
    static constexpr size_t unlimited_reserve = 64 * sample_rate;
    static constexpr size_t discard_step = 8 * sample_rate;

    // Empties the window and reserves it up front (untouched pages cost nothing), so appending does not reallocate.
    // `max_unread` > 0 caps how many samples a sliding_window holds at once (bounds memory when its reader stalls);
    // 0 leaves it to grow. An unbounded window ignores `max_unread` and holds every sample until stopped.
    void reset(Mode mode = Mode::unbounded, size_t max_unread = 0) {
        samples_.clear();
        base_ = 0;
        released_to_ = 0;
        mode_ = mode;
        limit_ = mode == Mode::sliding_window ? max_unread : 0;
        samples_.reserve(limit_ ? std::min(limit_, unlimited_reserve) : unlimited_reserve);
    }

    // How many of `n` incoming samples the window takes, with room made for them: what is left of its limit, or all
    // of them without one (growing geometrically if a stalled reader let the reserve fill up, never past the limit).
    size_t accept(size_t n) {
        if (limit_ && n > limit_ - std::min(limit_, samples_.size()) && released_to_ > base_)
            compact_released();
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
    size_t base() const noexcept { return base_; }
    // One past the absolute index of the newest sample.
    size_t end() const noexcept { return base_ + samples_.size(); }
    size_t held() const noexcept { return samples_.size(); }
    size_t capacity() const noexcept { return samples_.capacity(); }

    // Releases unused heap capacity (drops the backing buffer completely when empty).
    void shrink_to_fit() {
        compact_released();
        if (samples_.empty()) {
            std::vector<float>().swap(samples_);
        } else {
            samples_.shrink_to_fit();
        }
    }

    // Non-owning contiguous view of the samples from absolute index `from` on (valid until the window mutates).
    // A `from` that was already discarded yields the samples from the oldest one still held.
    AudioView view_from(size_t from) const noexcept {
        const size_t at = rel(from);
        const size_t cur_end = end();
        if (at >= samples_.size())
            return {nullptr, 0, std::max(from, base_), cur_end};
        return {samples_.data() + at, samples_.size() - at, base_ + at, cur_end};
    }

    // A copy of the samples from absolute index `from` on (empty if there are none). A `from` that was already
    // discarded yields the samples from the oldest one still held.
    std::vector<float> snapshot(size_t from) const {
        const AudioView v = view_from(from);
        if (v.size == 0)
            return {};
        return {v.data, v.data + v.size};
    }

    // Empties the window and returns the samples from absolute index `from` on.
    std::vector<float> take_from(size_t from) {
        auto all = std::exchange(samples_, {});
        const size_t drop = std::min(rel(from), all.size());
        all.erase(all.begin(), all.begin() + std::ptrdiff_t(drop));
        base_ = 0;
        released_to_ = 0;
        return all;
    }

    // Sliding windows only: releases the samples before absolute index `abs_sample` once at least discard_step of
    // them (or max_unread when smaller) have accumulated, or when accept() needs room for incoming audio.
    void discard_before(size_t abs_sample) {
        if (mode_ != Mode::sliding_window)
            return;
        const size_t capped = std::min(abs_sample, end());
        if (capped > released_to_)
            released_to_ = capped;
        const size_t step = limit_ ? std::min(discard_step, limit_) : discard_step;
        if (released_to_ > base_ && ((released_to_ - base_) >= step || released_to_ == end()))
            compact_released();
    }
};
} // namespace dictate
