#pragma once
#include "core/sample_window.hpp"
#include "core/spsc_queue.hpp"
#include "core/types.hpp"
#include "platform/wake_signal.hpp"

#include <AudioToolbox/AudioToolbox.h>
#include <CoreAudio/CoreAudio.h>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <vector>

namespace dictate {
// Records the default input device as 16 kHz mono Float32 into float samples in [-1, 1], addressed by their absolute
// index since start(). An unbounded recording keeps every sample without cap; a sliding_window drops none while its
// reader keeps up and relies on discard_before() to stay small (see SampleWindow). Not movable: the AudioQueue callback
// holds `this`. Producer (AudioQueue RT callback) writes lock-free into an SpscSampleRing and wakes the single
// consumer thread sleeping in wait_for() via WakeSignal: zero mutexes, zero condition variables, zero polling.
// CoreAudio HAL and AudioQueue property listeners flag route/device/sample-rate/sleep-wake events atomically so
// wait_for() seamlessly reopens the queue on the consumer thread without touching CoreAudio from RT callbacks.
class Recorder {
  public:
    using LevelCallback = void (*)(void *ctx, float rms) noexcept DICTATE_NONBLOCKING;

    enum class CaptureState : uint8_t { stopped, starting, running, recovering, frozen, stopping };

    enum RouteEvent : uint32_t {
        route_none = 0,
        route_default_device = 1u << 0,
        route_sample_rate = 1u << 1,
        route_device_died = 1u << 2,
        route_queue_stopped = 1u << 3,
        route_service_restarted = 1u << 4,
        route_enqueue_failed = 1u << 5,
    };

    struct IngestResult {
        size_t kept = 0;
        double sum_sq = 0.0;
        bool wake = false;
    };

  private:
    struct Close {
        void operator()(AudioQueueRef queue) const;
    };
    struct alignas(16) LevelSink {
        LevelCallback cb = nullptr;
        void *ctx = nullptr;
    };
    static_assert(std::atomic<LevelSink>::is_always_lock_free,
                  "Recorder::LevelSink atomic must be lock-free on arm64");

    std::unique_ptr<OpaqueAudioQueue, Close> queue_;
    std::atomic<CaptureState> state_{CaptureState::stopped};
    mutable SpscSampleRing ring_;
    mutable SampleWindow samples_; // consumer thread only
    std::shared_ptr<WakeSignal> wake_;
    WakeSignal stopped_wake_;
    std::atomic<LevelSink> level_sink_{LevelSink{}};
    // RT AudioQueue producer-hot state isolated on its own 128 B Apple Silicon cache line.
    alignas(128) HighPassFilter filter_; // AudioQueue callback thread while running; consumer thread while stopped/recovering
    std::atomic<size_t> produced_{0};
    std::atomic<float> peak_{0.f};
    // Consumer / route-recovery coordination isolated from producer-hot cache line.
    static constexpr size_t no_waiter = ~size_t(0);
    alignas(128) std::atomic<size_t> wake_at_{no_waiter};
    std::atomic<uint32_t> recovery_flags_{route_none};
    std::atomic<size_t> recovery_count_{0};
    AudioDeviceID watched_device_ = kAudioObjectUnknown; // consumer thread only
    bool system_listeners_installed_ = false;            // consumer thread only

    static void on_input(void *self, AudioQueueRef queue, AudioQueueBufferRef buffer, const AudioTimeStamp *, UInt32,
                         const AudioStreamPacketDescription *);
    static void on_queue_property(void *self, AudioQueueRef queue, AudioQueuePropertyID property);
    static OSStatus on_system_property(AudioObjectID, UInt32 count, const AudioObjectPropertyAddress *addresses,
                                       void *self);
    static OSStatus on_device_property(AudioObjectID device, UInt32 count, const AudioObjectPropertyAddress *addresses,
                                       void *self);

    void request_recovery(uint32_t event_bits) noexcept;
    void install_system_listeners();
    void remove_system_listeners();
    void watch_default_device();
    void unwatch_device();
    void open_queue();
    void teardown_queue();
    void publish_stopped() noexcept;
    void close();
    void drain_ring() const { (void)ring_.drain(samples_); }
    template <typename Sample, typename ToDouble>
    IngestResult ingest_samples(const Sample *src, size_t n, ToDouble to_double) noexcept DICTATE_NONBLOCKING;

  public:
    enum class Wake : uint8_t { audio, interrupted, stopped, timeout };

    explicit Recorder(std::shared_ptr<WakeSignal> wake = std::make_shared<WakeSignal>())
        : wake_(std::move(wake)) {}
    Recorder(const Recorder &) = delete;
    Recorder &operator=(const Recorder &) = delete;
    ~Recorder() { close(); }

    const std::shared_ptr<WakeSignal> &wake_signal() const { return wake_; }

    // Optional real-time RMS callback (invoked on the AudioQueue RT thread; statically verified nonblocking).
    // Stored as a single 16-byte lock-free atomic pair so concurrent set/clear can never deliver a null or mismatched ctx.
    void set_level_callback(LevelCallback cb, void *ctx = nullptr) noexcept DICTATE_NONBLOCKING {
        level_sink_.store(LevelSink{cb, ctx}, std::memory_order_release);
    }
    void clear_level_callback() noexcept DICTATE_NONBLOCKING {
        level_sink_.store(LevelSink{nullptr, nullptr}, std::memory_order_release);
    }
    void dispatch_level(float rms) const noexcept DICTATE_NONBLOCKING {
        const LevelSink sink = level_sink_.load(std::memory_order_acquire);
        if (sink.cb)
            sink.cb(sink.ctx, rms);
    }
    // Peak |sample| observed since the most recent start().
    float peak() const noexcept DICTATE_NONBLOCKING { return peak_.load(std::memory_order_relaxed); }
    // Total samples dropped due to SPSC ring overflow since construction/reset.
    size_t dropped_samples() const noexcept DICTATE_NONBLOCKING { return ring_.dropped(); }
    // Total successful CoreAudio route/sleep-wake recoveries since the most recent start().
    size_t recovery_count() const noexcept DICTATE_NONBLOCKING {
        return recovery_count_.load(std::memory_order_relaxed);
    }
    CaptureState capture_state() const noexcept DICTATE_NONBLOCKING { return state_.load(std::memory_order_acquire); }

    // Pure RT audio ingestion kernels: high-pass filter Float32 (with +24 dBFS pre-filter plosive/DC headroom and
    // non-finite sanitization) or PCM16, push sanitized floats to SpscSampleRing, track peak/sum_sq, and check
    // wake_at_. Zero locks, zero heap allocs, statically verified nonblocking.
    IngestResult ingest_f32(const float *samples, size_t n) noexcept DICTATE_NONBLOCKING;
    IngestResult ingest_pcm16(const int16_t *pcm, size_t n) noexcept DICTATE_NONBLOCKING;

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
    using AudioView = SampleWindow::AudioView;
    AudioSlice slice_from(size_t from) const;
    // Consumer-thread-only non-owning view of samples from `from` on (valid until the next mutating Recorder call).
    AudioView view_from(size_t from) const;
    // Consumer-thread-only: drains queued ring samples into SampleWindow and returns the total sample count so far.
    size_t drain() const;
    // Freezes capture atomically and returns samples from `from` on without waiting for CoreAudio teardown;
    // pair with finish_stop() once final transcription/typing completes so AudioQueueDispose never delays text output.
    AudioSlice freeze_slice_from(size_t from);
    void finish_stop();
    // Stops and returns the samples from absolute index `from` on along with [start, end) sample indices.
    AudioSlice stop_slice_from(size_t from);
    // Sliding-window recordings only: releases the samples before absolute index `abs_sample` (in steps of 8 s).
    void discard_before(size_t abs_sample);
    // Stops and discards the recording.
    void abort();

    // Sleeps until `until_sample` samples have been recorded since start() (audio), `interrupted` returns true
    // (checked first, on entry and after every interrupt()), the recording is stopped or aborted (stopped; also when
    // it never started), or `deadline` passes (timeout). One waiter at a time. Transparently recovers CoreAudio route
    // switches (AirPods HFP, default-device change, sample-rate change, sleep/wake) before `deadline`.
    Wake wait_for(size_t until_sample, std::chrono::steady_clock::time_point deadline,
                  const std::function<bool()> &interrupted);
    // Makes a wait_for() in progress check `interrupted` again. Call it after changing what `interrupted` reads.
    void interrupt();

  private:
    std::optional<Wake> recover_route(std::chrono::steady_clock::time_point deadline,
                                      const std::function<bool()> &interrupted);
};
} // namespace dictate
