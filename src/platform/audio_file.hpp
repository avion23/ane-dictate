#pragma once
#include <cstddef>
#include <memory>
#include <string>

namespace dictate {
// An audio file of any format Core Audio reads (WAV, AIFF, CAF, M4A and MP4 with AAC or Apple Lossless, MP3, FLAC,
// ...) as 16 kHz mono float samples, decoded as they are read: a file of any length costs one block of memory.
// Several channels are averaged into one. Not copyable; the file stays open for the object's lifetime.
class AudioFile {
  public:
    // Throws std::runtime_error when `path` cannot be opened or holds no audio Core Audio can decode.
    explicit AudioFile(const std::string &path);
    ~AudioFile();
    AudioFile(const AudioFile &) = delete;
    AudioFile &operator=(const AudioFile &) = delete;

    // Writes up to `max` of the next samples to `dst` and returns how many; 0 at the end of the file. Throws
    // std::runtime_error when the file turns out to be damaged.
    size_t read(float *dst, size_t max);
    // The length of the file in 16 kHz samples as its header gives it: an estimate (exact for PCM, approximate for
    // compressed formats), 0 when the header does not tell.
    size_t estimated_samples() const { return estimated_; }

  private:
    struct State;
    std::unique_ptr<State> state_;
    size_t estimated_ = 0;
};
} // namespace dictate
