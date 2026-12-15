#include "platform/audio_file.hpp"

#include "core/audio_constants.hpp"
#include "core/audio_io.hpp"

#include <AudioToolbox/AudioToolbox.h>
#include <CoreFoundation/CoreFoundation.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace dictate {
struct AudioFile::State {
    ExtAudioFileRef file = nullptr;
    UInt32 channels = 0;
    std::string path;
    std::vector<float> frames; // interleaved scratch for files of several channels

    ~State() {
        if (file)
            ExtAudioFileDispose(file);
    }
};

namespace {
constexpr UInt32 max_supported_channels = 64;
constexpr size_t max_read_bytes = 4u * 1024u * 1024u; // caps scratch buffer & prevents UInt32 byte-size overflow

constexpr std::array<unsigned char, 4> fourcc_bytes(OSStatus status) noexcept {
    const uint32_t u = static_cast<uint32_t>(status);
    return {static_cast<unsigned char>(u >> 24), static_cast<unsigned char>(u >> 16),
            static_cast<unsigned char>(u >> 8), static_cast<unsigned char>(u)};
}

constexpr bool is_printable_fourcc(const std::array<unsigned char, 4> &c) noexcept {
    for (const unsigned char b : c) {
        if (b < 0x20u || b >= 0x7fu)
            return false;
    }
    return true;
}

static_assert(is_printable_fourcc(fourcc_bytes(0x666D743F)) && !is_printable_fourcc(fourcc_bytes(-50)));

std::runtime_error failure(const std::string &path, const char *what, OSStatus status) {
    // Core Audio reports most errors as four printable characters ('typ?', 'fmt?', 'dta?').
    char code[16];
    const auto c = fourcc_bytes(status);
    if (is_printable_fourcc(c))
        std::snprintf(code, sizeof code, "'%c%c%c%c'", c[0], c[1], c[2], c[3]);
    else
        std::snprintf(code, sizeof code, "%d", int(status));
    return std::runtime_error(path + ": " + what + " (Core Audio error " + code + ")");
}
} // namespace

AudioFile::AudioFile(const std::string &path) : state_(std::make_unique<State>()) {
    state_->path = path;
    struct CfRelease {
        void operator()(CFTypeRef ref) const noexcept { CFRelease(ref); }
    };
    const std::unique_ptr<std::remove_pointer_t<CFURLRef>, CfRelease> url(CFURLCreateFromFileSystemRepresentation(
        kCFAllocatorDefault, reinterpret_cast<const UInt8 *>(path.data()), CFIndex(path.size()), false));
    OSStatus status = url ? ExtAudioFileOpenURL(url.get(), &state_->file) : OSStatus(kAudio_ParamError);
    if (status != noErr)
        throw failure(path, "not an audio file Core Audio can read", status);
    AudioStreamBasicDescription in{};
    UInt32 size = sizeof in;
    status = ExtAudioFileGetProperty(state_->file, kExtAudioFileProperty_FileDataFormat, &size, &in);
    if (status != noErr || in.mChannelsPerFrame == 0 || in.mChannelsPerFrame > max_supported_channels ||
        !std::isfinite(in.mSampleRate) || !(in.mSampleRate > 0.0))
        throw failure(path, "no readable audio format", status);
    state_->channels = in.mChannelsPerFrame;
    // The converter resamples to 16 kHz and keeps the channels, which are averaged here: what it does with them
    // when asked for one channel depends on the layout of the file.
    AudioStreamBasicDescription out{};
    out.mSampleRate = double(audio::sample_rate);
    out.mFormatID = kAudioFormatLinearPCM;
    out.mFormatFlags = kAudioFormatFlagsNativeFloatPacked;
    out.mChannelsPerFrame = state_->channels;
    out.mBitsPerChannel = 32;
    out.mBytesPerFrame = UInt32(sizeof(float)) * state_->channels;
    out.mFramesPerPacket = 1;
    out.mBytesPerPacket = out.mBytesPerFrame;
    status = ExtAudioFileSetProperty(state_->file, kExtAudioFileProperty_ClientDataFormat, sizeof out, &out);
    if (status != noErr)
        throw failure(path, "cannot be decoded to 16 kHz PCM", status);
    SInt64 file_frames = 0;
    size = sizeof file_frames;
    if (ExtAudioFileGetProperty(state_->file, kExtAudioFileProperty_FileLengthFrames, &size, &file_frames) == noErr &&
        file_frames > 0) {
        const double est = double(file_frames) * double(audio::sample_rate) / in.mSampleRate;
        if (std::isfinite(est) && est > 0.0 && est < double(size_t(1) << 50))
            estimated_ = size_t(est);
    }
}

AudioFile::~AudioFile() = default;

size_t AudioFile::read(float *dst, size_t max) {
    if (!dst || max == 0)
        return 0;
    const UInt32 channels = state_->channels;
    const size_t max_frames = std::max<size_t>(1, max_read_bytes / (size_t(channels) * sizeof(float)));
    UInt32 frames = UInt32(std::min<size_t>(max, max_frames));
    float *into = dst;
    if (channels > 1) {
        state_->frames.resize(size_t(frames) * channels);
        into = state_->frames.data();
    }
    AudioBufferList list;
    list.mNumberBuffers = 1;
    list.mBuffers[0].mNumberChannels = channels;
    list.mBuffers[0].mDataByteSize = frames * channels * UInt32(sizeof(float));
    list.mBuffers[0].mData = into;
    const OSStatus status = ExtAudioFileRead(state_->file, &frames, &list);
    if (status != noErr)
        throw failure(state_->path, "damaged audio data", status);
    if (channels > 1) {
        const float scale = 1.f / float(channels);
        for (UInt32 i = 0; i < frames; ++i) {
            float sum = 0.f;
            for (UInt32 c = 0; c < channels; ++c) {
                const float s = into[size_t(i) * channels + c];
                if (std::isfinite(s))
                    sum += s;
            }
            dst[i] = sum * scale;
        }
    }
    sanitize_samples_inplace(dst, frames);
    return frames;
}
} // namespace dictate
