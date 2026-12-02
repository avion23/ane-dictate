#include "platform/recorder.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <stdexcept>
#include <string>

namespace dictate {
namespace {
constexpr size_t buffers = 4, buffer_samples = sample_rate / 25; // 40 ms each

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
    {
        const std::lock_guard lock(r.mutex_);
        const size_t keep = std::min(n, max_record_samples - r.samples_.size());
        for (size_t i = 0; i < keep; ++i) {
            const float s = float(pcm[i]) / 32768.f;
            r.samples_.push_back(s);
            sum_sq += double(s) * s;
        }
    }
    if (r.on_level_ && n > 0)
        r.on_level_(float(std::sqrt(sum_sq / double(n))));
    if (r.recording_)
        AudioQueueEnqueueBuffer(queue, buffer, 0, nullptr);
}

void Recorder::start() {
    if (recording_)
        throw std::runtime_error("already recording");
    {
        const std::lock_guard lock(mutex_);
        samples_.clear();
        // The whole recording up front (untouched pages cost nothing), so the callback never reallocates: an exact
        // reserve per buffer there copied everything recorded so far every 40 ms.
        samples_.reserve(max_record_samples);
    }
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

std::vector<float> Recorder::stop() {
    if (!recording_)
        return {};
    close();
    const std::lock_guard lock(mutex_);
    return std::move(samples_);
}

std::vector<float> Recorder::snapshot(size_t from) const {
    const std::lock_guard lock(mutex_);
    if (from >= samples_.size())
        return {};
    return {samples_.begin() + std::ptrdiff_t(from), samples_.end()};
}

void Recorder::abort() {
    close();
    const std::lock_guard lock(mutex_);
    samples_ = {};
}
} // namespace dictate
