#include "platform/recorder.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace dictate {
namespace {
// 10 x 16 ms (256 samples). MacBook Pro CoreAudio DMA bursts arrive in 64 ms (1,024-sample = 4 x 256) quanta and
// FastConformer frames span 80 ms (1,280 = 5 x 256), so 256-sample buffers flush every burst with zero remainder.
constexpr size_t buffers = audio::capture_buffer_count, buffer_samples = audio::capture_buffer_samples;

void check(OSStatus status, const char *what) {
    if (status != noErr)
        throw std::runtime_error(std::string(what) + " failed (OSStatus " + std::to_string(status) + ")");
}
} // namespace

void Recorder::Close::operator()(AudioQueueRef queue) const {
    // Synchronous: returns after the last callback, so nothing touches the Recorder afterwards.
    AudioQueueStop(queue, true);
    AudioQueueDispose(queue, true);
}

void Recorder::on_input(void *self, AudioQueueRef queue, AudioQueueBufferRef buffer, const AudioTimeStamp *, UInt32,
                        const AudioStreamPacketDescription *) {
    auto &r = *static_cast<Recorder *>(self);
    if (!r.recording_.load(std::memory_order_acquire))
        return;
    const auto *pcm = static_cast<const int16_t *>(buffer->mAudioData);
    const size_t n = buffer->mAudioDataByteSize / sizeof(int16_t);
    constexpr size_t chunk_cap = 512;
    std::array<float, chunk_cap> filtered{};
    double sum_sq = 0.0;
    float buf_peak = 0.f;
    bool wake = false;
    for (size_t off = 0; off < n; off += chunk_cap) {
        const size_t chunk = std::min(n - off, chunk_cap);
        for (size_t i = 0; i < chunk; ++i) {
            const float s = r.filter_.process(double(pcm[off + i]) / 32768.0);
            filtered[i] = s;
            sum_sq += double(s) * s;
            buf_peak = std::max(buf_peak, std::fabs(s));
        }
        const size_t kept = r.ring_.push(filtered.data(), chunk);
        const size_t total = r.produced_.fetch_add(kept, std::memory_order_seq_cst) + kept;
        // Only a waiter whose sample has arrived is woken: one signal per tick, not one per 20 ms buffer.
        if (total >= r.wake_at_.load(std::memory_order_seq_cst) &&
            r.wake_at_.exchange(no_waiter, std::memory_order_acq_rel) != no_waiter) {
            wake = true;
        }
        if (kept < chunk)
            break;
    }
    if (wake && r.wake_)
        r.wake_->signal();
    float cur = r.peak_.load(std::memory_order_relaxed);
    while (buf_peak > cur && !r.peak_.compare_exchange_weak(cur, buf_peak, std::memory_order_relaxed)) {
    }
    if (r.on_level_ && n > 0)
        r.on_level_(r.on_level_ctx_, float(std::sqrt(sum_sq / double(n))));
    if (r.recording_.load(std::memory_order_acquire))
        AudioQueueEnqueueBuffer(queue, buffer, 0, nullptr);
}

void Recorder::start(SampleWindow::Mode mode) {
    if (recording_.load(std::memory_order_acquire))
        throw std::runtime_error("already recording");
    ring_.discard_all();
    // Reserved here so consumer drains do not reallocate on small ticks.
    samples_.reset(mode, mode == SampleWindow::Mode::sliding_window ? audio::window_cap_samples : 0);
    produced_.store(0, std::memory_order_release);
    wake_at_.store(no_waiter, std::memory_order_release);
    filter_.reset();
    peak_.store(0.f, std::memory_order_relaxed);
    AudioStreamBasicDescription format{};
    format.mSampleRate = sample_rate;
    format.mFormatID = kAudioFormatLinearPCM;
    format.mFormatFlags = kLinearPCMFormatFlagIsSignedInteger | kLinearPCMFormatFlagIsPacked;
    format.mBitsPerChannel = 16;
    format.mChannelsPerFrame = 1;
    format.mBytesPerFrame = format.mBytesPerPacket = sizeof(int16_t);
    format.mFramesPerPacket = 1;
    AudioQueueRef queue = nullptr;
    check(AudioQueueNewInput(&format, on_input, this, nullptr, nullptr, 0, &queue), "AudioQueueNewInput");
    queue_.reset(queue);
    try {
        for (size_t i = 0; i < buffers; ++i) {
            AudioQueueBufferRef buffer = nullptr;
            check(AudioQueueAllocateBuffer(queue, buffer_samples * sizeof(int16_t), &buffer), "AudioQueueAllocateBuffer");
            check(AudioQueueEnqueueBuffer(queue, buffer, 0, nullptr), "AudioQueueEnqueueBuffer");
        }
        recording_.store(true, std::memory_order_seq_cst);
        check(AudioQueueStart(queue, nullptr), "AudioQueueStart");
    } catch (...) {
        close();
        throw;
    }
}

void Recorder::close() {
    recording_.store(false, std::memory_order_seq_cst);
    if (wake_)
        wake_->signal(); // a waiter learns that no more audio comes
    queue_.reset();
}

void Recorder::interrupt() {
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (wake_)
        wake_->signal();
}

Recorder::Wake Recorder::wait_for(size_t until_sample, std::chrono::steady_clock::time_point deadline,
                                  const std::function<bool()> &interrupted) {
    for (;;) {
        if (interrupted())
            return Wake::interrupted;
        if (!recording_.load(std::memory_order_seq_cst))
            return Wake::stopped;
        if (produced_.load(std::memory_order_seq_cst) >= until_sample)
            return Wake::audio;

        wake_at_.store(until_sample, std::memory_order_seq_cst);
        if (interrupted()) {
            wake_at_.store(no_waiter, std::memory_order_relaxed);
            return Wake::interrupted;
        }
        if (!recording_.load(std::memory_order_seq_cst)) {
            wake_at_.store(no_waiter, std::memory_order_relaxed);
            return Wake::stopped;
        }
        if (produced_.load(std::memory_order_seq_cst) >= until_sample) {
            wake_at_.store(no_waiter, std::memory_order_relaxed);
            return Wake::audio;
        }

        const bool signalled = wake_ ? wake_->wait_until(deadline) : false;
        wake_at_.store(no_waiter, std::memory_order_relaxed);
        if (!signalled) {
            return interrupted()                                  ? Wake::interrupted
                   : !recording_.load(std::memory_order_seq_cst) ? Wake::stopped
                   : produced_.load(std::memory_order_seq_cst) >= until_sample ? Wake::audio
                                                                               : Wake::timeout;
        }
    }
}

std::vector<float> Recorder::stop_from(size_t from) {
    return stop_slice_from(from).samples;
}

Recorder::AudioSlice Recorder::freeze_slice_from(size_t from) {
    if (!recording_.exchange(false, std::memory_order_seq_cst))
        return {};
    if (wake_)
        wake_->signal();
    drain_ring();
    const size_t start = std::max(from, samples_.base());
    const size_t end = samples_.end();
    return {samples_.take_from(from), start, end};
}

void Recorder::finish_stop() {
    close();
    ring_.discard_all();
    (void)samples_.take_from(0);
}

Recorder::AudioSlice Recorder::stop_slice_from(size_t from) {
    auto slice = freeze_slice_from(from);
    finish_stop();
    return slice;
}

std::vector<float> Recorder::snapshot(size_t from) const {
    drain_ring();
    return samples_.snapshot(from);
}

Recorder::AudioSlice Recorder::slice_from(size_t from) const {
    drain_ring();
    return {samples_.snapshot(from), std::max(from, samples_.base()), samples_.end()};
}

void Recorder::discard_before(size_t abs_sample) {
    drain_ring();
    samples_.discard_before(abs_sample);
}

void Recorder::abort() {
    close();
    ring_.discard_all();
    (void)samples_.take_from(0);
}
} // namespace dictate
