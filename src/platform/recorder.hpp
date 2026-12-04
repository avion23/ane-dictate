#pragma once
#include "core/sample_window.hpp"
#include "core/types.hpp"

#include <AudioToolbox/AudioToolbox.h>
#include <atomic>
#include <cstddef>
#include <functional>
#include <memory>
#include <mutex>
#include <vector>

namespace dictate {
// Records the default input device as 16 kHz mono PCM16 into float samples in [-1, 1), addressed by their absolute
// index since start(). A bounded recording drops audio beyond max_record_samples; an unlimited one drops none and
// relies on discard_before() to stay small (see SampleWindow). Not movable: the AudioQueue callback holds `this`.
class Recorder {
    struct Close {
        void operator()(AudioQueueRef queue) const;
    };
    std::unique_ptr<OpaqueAudioQueue, Close> queue_;
    std::atomic<bool> recording_{false};
    mutable std::mutex mutex_;
    SampleWindow samples_; // guarded by mutex_
    std::function<void(float)> on_level_;
    // 2nd-order 80 Hz Butterworth high-pass state + fade-in sample counter (AudioQueue callback thread only).
    double hpf_z1_ = 0.0;
    double hpf_z2_ = 0.0;
    size_t captured_ = 0;
    std::atomic<float> peak_{0.f};

    static void on_input(void *self, AudioQueueRef queue, AudioQueueBufferRef buffer, const AudioTimeStamp *, UInt32,
                         const AudioStreamPacketDescription *);
    void close();

  public:
    Recorder() = default;
    Recorder(const Recorder &) = delete;
    Recorder &operator=(const Recorder &) = delete;
    ~Recorder() { close(); }

    // Optional real-time RMS callback (invoked on the AudioQueue thread every ~40 ms); set before start().
    void set_level_callback(std::function<void(float)> cb) { on_level_ = std::move(cb); }
    // Peak |sample| observed since the most recent start().
    float peak() const { return peak_.load(std::memory_order_relaxed); }

    // Throws std::runtime_error if already recording or the input queue cannot start.
    void start(bool unlimited = false);
    // Stops and returns every sample still held; empty if not recording.
    std::vector<float> stop() { return stop_from(0); }
    // Stops and returns the samples from absolute index `from` on; empty if not recording or fewer were recorded.
    std::vector<float> stop_from(size_t from);
    // Copies the samples recorded so far from absolute index `from` on (empty if fewer) while recording continues.
    std::vector<float> snapshot(size_t from) const;
    // Unlimited recordings only: releases the samples before absolute index `abs_sample` (in steps of 8 s).
    void discard_before(size_t abs_sample);
    // Stops and discards the recording.
    void abort();
};
} // namespace dictate
