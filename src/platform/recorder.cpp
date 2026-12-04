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
constexpr size_t fade_in_samples = sample_rate / 50;             // 20 ms ADC/Bluetooth start-pop ramp

// 2nd-order 80 Hz Butterworth high-pass filter @ 16 kHz (Q = 1/sqrt(2)): removes DC offset, 60 Hz hum, and breath puffs.
struct HpfCoeffs {
    double b0, b1, b2, a1, a2;
};

const HpfCoeffs &hpf_80hz() {
    static const HpfCoeffs c = [] {
        const double w0 = 2.0 * M_PI * 80.0 / double(sample_rate);
        const double cos_w0 = std::cos(w0);
        const double alpha = std::sin(w0) / std::sqrt(2.0);
        const double inv_a0 = 1.0 / (1.0 + alpha);
        const double b0 = 0.5 * (1.0 + cos_w0) * inv_a0;
        return HpfCoeffs{b0, -(1.0 + cos_w0) * inv_a0, b0, -2.0 * cos_w0 * inv_a0, (1.0 - alpha) * inv_a0};
    }();
    return c;
}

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
    const auto &c = hpf_80hz();
    double sum_sq = 0.0;
    float buf_peak = 0.f;
    {
        const std::lock_guard lock(r.mutex_);
        const size_t keep = r.samples_.accept(n);
        for (size_t i = 0; i < keep; ++i) {
            const double x = double(pcm[i]) / 32768.0;
            const double y = c.b0 * x + r.hpf_z1_;
            r.hpf_z1_ = c.b1 * x - c.a1 * y + r.hpf_z2_;
            r.hpf_z2_ = c.b2 * x - c.a2 * y;
            const double gain = r.captured_ < fade_in_samples
                                    ? double(r.captured_) / double(fade_in_samples)
                                    : 1.0;
            ++r.captured_;
            const float s = float(std::clamp(y * gain, -1.0, 1.0));
            r.samples_.push(s);
            sum_sq += double(s) * s;
            buf_peak = std::max(buf_peak, std::fabs(s));
        }
    }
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
    hpf_z1_ = 0.0;
    hpf_z2_ = 0.0;
    captured_ = 0;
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
