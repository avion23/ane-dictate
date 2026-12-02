#pragma once
#include <AudioToolbox/AudioToolbox.h>
#include <atomic>
#include <cstddef>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace dictate {
inline constexpr size_t sample_rate = 16000, max_record_samples = 5 * 60 * sample_rate;

// Mono 16 kHz PCM16 or float32 samples of a RIFF/WAVE file, in [-1, 1) for PCM16.
std::vector<float> read_wav(const std::string &path);

// True for a recording that cannot hold speech: shorter than 0.15 s (an accidental key tap) or with an RMS below
// -60 dBFS (a muted or denied microphone). The model turns such input into a hallucinated phrase.
bool is_silent(const std::vector<float> &samples);

// True when `samples` ends with at least `tail_samples` of quiet relative to the window's active speech level,
// signalling a pause where the held-back last word of live dictation is safe to commit.
bool trailing_silence(const std::vector<float> &samples, size_t tail_samples);

// Records the default input device as 16 kHz mono PCM16 into float samples in [-1, 1). Audio beyond
// max_record_samples is dropped. Not movable: the AudioQueue callback holds `this`.
class Recorder {
    struct Close {
        void operator()(AudioQueueRef queue) const;
    };
    std::unique_ptr<OpaqueAudioQueue, Close> queue_;
    std::atomic<bool> recording_{false};
    mutable std::mutex mutex_;
    std::vector<float> samples_; // guarded by mutex_

    static void on_input(void *self, AudioQueueRef queue, AudioQueueBufferRef buffer, const AudioTimeStamp *,
                         UInt32, const AudioStreamPacketDescription *);
    void close();

  public:
    Recorder() = default;
    Recorder(const Recorder &) = delete;
    Recorder &operator=(const Recorder &) = delete;
    ~Recorder() { close(); }

    // Throws std::runtime_error if already recording or the input queue cannot start.
    void start();
    // Stops and returns everything recorded; empty if not recording.
    std::vector<float> stop();
    // Copies the samples recorded so far from index `from` on (empty if fewer) while recording continues.
    std::vector<float> snapshot(size_t from) const;
    // Stops and discards the recording.
    void abort();
    bool is_recording() const { return recording_; }
};
} // namespace dictate
