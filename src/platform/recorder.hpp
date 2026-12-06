#pragma once
#include "core/sample_window.hpp"
#include "core/types.hpp"

#include <AudioToolbox/AudioToolbox.h>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <functional>
#include <memory>
#include <mutex>
#include <vector>

namespace dictate {
// Records the default input device as 16 kHz mono PCM16 into float samples in [-1, 1), addressed by their absolute
// index since start(). An unbounded recording keeps every sample without cap; a sliding_window drops none while its
// reader keeps up and relies on discard_before() to stay small (see SampleWindow). Not movable: the AudioQueue callback
// holds `this`. A reader sleeps in wait_for() until the callback has delivered the sample it asks for: no polling, no
// extra thread.
class Recorder {
    struct Close {
        void operator()(AudioQueueRef queue) const;
    };
    std::unique_ptr<OpaqueAudioQueue, Close> queue_;
    std::atomic<bool> recording_{false};
    mutable std::mutex mutex_;
    SampleWindow samples_; // guarded by mutex_
    std::function<void(float)> on_level_;
    HighPassFilter filter_; // AudioQueue callback thread only
    static constexpr size_t no_waiter = ~size_t(0);
    size_t wake_at_ = no_waiter; // guarded by mutex_: the sample count the waiter in wait_for() sleeps for
    std::condition_variable audio_;
    std::atomic<float> peak_{0.f};

    static void on_input(void *self, AudioQueueRef queue, AudioQueueBufferRef buffer, const AudioTimeStamp *, UInt32,
                         const AudioStreamPacketDescription *);
    void close();

  public:
    Recorder() = default;
    Recorder(const Recorder &) = delete;
    Recorder &operator=(const Recorder &) = delete;
    ~Recorder() { close(); }

    // Optional real-time RMS callback (invoked on the AudioQueue thread every ~20 ms); set before start().
    void set_level_callback(std::function<void(float)> cb) { on_level_ = std::move(cb); }
    // Peak |sample| observed since the most recent start().
    float peak() const { return peak_.load(std::memory_order_relaxed); }

    // Throws std::runtime_error if already recording or the input queue cannot start.
    void start(SampleWindow::Mode mode = SampleWindow::Mode::unbounded);
    // Stops and returns every sample still held; empty if not recording.
    std::vector<float> stop() { return stop_from(0); }
    // Stops and returns the samples from absolute index `from` on; empty if not recording or fewer were recorded.
    std::vector<float> stop_from(size_t from);
    // Copies the samples recorded so far from absolute index `from` on (empty if fewer) while recording continues.
    std::vector<float> snapshot(size_t from) const;
    struct AudioSlice {
        std::vector<float> samples;
        size_t start = 0; // max(from, base()): absolute index of samples[0]
        size_t end = 0;   // total samples recorded since start()
    };
    AudioSlice slice_from(size_t from) const;
    // Stops and returns the samples from absolute index `from` on along with [start, end) sample indices.
    AudioSlice stop_slice_from(size_t from);
    // Sliding-window recordings only: releases the samples before absolute index `abs_sample` (in steps of 8 s).
    void discard_before(size_t abs_sample);
    // Stops and discards the recording.
    void abort();

    enum class Wake : uint8_t { audio, interrupted, stopped, timeout };
    // Sleeps until `until_sample` samples have been recorded since start() (audio), `interrupted` returns true
    // (checked first, on entry and after every interrupt()), the recording is stopped or aborted (stopped; also when
    // it never started), or `deadline` passes (timeout). `interrupted` runs with the recorder's lock held and must
    // not call back into the recorder. One waiter at a time.
    Wake wait_for(size_t until_sample, std::chrono::steady_clock::time_point deadline,
                  const std::function<bool()> &interrupted);
    // Makes a wait_for() in progress check `interrupted` again. Call it after changing what `interrupted` reads.
    void interrupt();
};
} // namespace dictate
