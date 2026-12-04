#include "platform/recorder.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace dictate {
namespace {
// 8 x 20 ms. The device hands audio over in bursts of its own size (64 ms on a MacBook microphone); what does not
// fill a buffer waits for the next burst, so a smaller buffer keeps less audio from the live tick. 160 ms in all.
constexpr size_t buffers = 8, buffer_samples = sample_rate / 50;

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
    const auto *pcm = static_cast<const int16_t *>(buffer->mAudioData);
    const size_t n = buffer->mAudioDataByteSize / sizeof(int16_t);
    double sum_sq = 0.0;
    float buf_peak = 0.f;
    bool wake = false;
    {
        const std::lock_guard lock(r.mutex_);
        const size_t keep = r.samples_.accept(n);
        for (size_t i = 0; i < keep; ++i) {
            const float s = r.filter_.process(double(pcm[i]) / 32768.0);
            r.samples_.push(s);
            sum_sq += double(s) * s;
            buf_peak = std::max(buf_peak, std::fabs(s));
        }
        // Only a waiter whose sample has arrived is woken: one notify per tick, not one per 20 ms buffer.
        wake = r.samples_.end() >= r.wake_at_;
        if (wake)
            r.wake_at_ = no_waiter;
    }
    if (wake)
        r.audio_.notify_all();
    float cur = r.peak_.load(std::memory_order_relaxed);
    while (buf_peak > cur && !r.peak_.compare_exchange_weak(cur, buf_peak, std::memory_order_relaxed)) {
    }
    if (r.on_level_ && n > 0)
        r.on_level_(float(std::sqrt(sum_sq / double(n))));
    if (r.recording_)
        AudioQueueEnqueueBuffer(queue, buffer, 0, nullptr);
}

void Recorder::start(bool unlimited) {
    if (recording_)
        throw std::runtime_error("already recording");
    {
        const std::lock_guard lock(mutex_);
        // Reserved here so the callback does not reallocate: an exact reserve per buffer there copied everything
        // recorded so far every 20 ms.
        samples_.reset(unlimited);
    }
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
        recording_ = true;
        check(AudioQueueStart(queue, nullptr), "AudioQueueStart");
    } catch (...) {
        close();
        throw;
    }
}

void Recorder::close() {
    recording_ = false;
    queue_.reset();
    interrupt(); // a waiter learns that no more audio comes
}

void Recorder::interrupt() {
    // Taking the mutex orders this after the predicate check of a waiter about to sleep, so the notify is not lost.
    { const std::lock_guard lock(mutex_); }
    audio_.notify_all();
}

Recorder::Wake Recorder::wait_for(size_t until_sample, std::chrono::steady_clock::time_point deadline,
                                  const std::function<bool()> &interrupted) {
    std::unique_lock lock(mutex_);
    for (;;) {
        if (interrupted())
            return Wake::interrupted;
        if (!recording_)
            return Wake::stopped;
        if (samples_.end() >= until_sample)
            return Wake::audio;
        wake_at_ = until_sample;
        const bool timed_out = audio_.wait_until(lock, deadline) == std::cv_status::timeout;
        wake_at_ = no_waiter;
        if (timed_out)
            return interrupted() ? Wake::interrupted : !recording_ ? Wake::stopped :
                   samples_.end() >= until_sample ? Wake::audio : Wake::timeout;
    }
}

std::vector<float> Recorder::stop_from(size_t from) {
    if (!recording_)
        return {};
    close();
    const std::lock_guard lock(mutex_);
    return samples_.take_from(from);
}

std::vector<float> Recorder::snapshot(size_t from) const {
    const std::lock_guard lock(mutex_);
    return samples_.snapshot(from);
}

void Recorder::discard_before(size_t abs_sample) {
    const std::lock_guard lock(mutex_);
    samples_.discard_before(abs_sample);
}

void Recorder::abort() {
    close();
    const std::lock_guard lock(mutex_);
    (void)samples_.take_from(0);
}
} // namespace dictate
