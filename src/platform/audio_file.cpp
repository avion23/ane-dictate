#include "platform/audio_file.hpp"

#include "core/audio_constants.hpp"

#include <AudioToolbox/AudioToolbox.h>
#include <CoreFoundation/CoreFoundation.h>
#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace dictate {
struct AudioFile::State {
    ExtAudioFileRef file = nullptr;
    UInt32 channels = 0;
    std::string path;
    std::vector<float> frames; // interleaved scratch for files of several channels
};

namespace {
std::runtime_error failure(const std::string &path, const char *what, OSStatus status) {
    // Core Audio reports most errors as four printable characters ('typ?', 'fmt?', 'dta?').
    char code[16];
    const unsigned char c[4] = {static_cast<unsigned char>(status >> 24), static_cast<unsigned char>(status >> 16),
                                static_cast<unsigned char>(status >> 8), static_cast<unsigned char>(status)};
    if (std::all_of(c, c + 4, [](unsigned char b) { return b >= 0x20 && b < 0x7f; }))
        std::snprintf(code, sizeof code, "'%c%c%c%c'", c[0], c[1], c[2], c[3]);
    else
        std::snprintf(code, sizeof code, "%d", int(status));
    return std::runtime_error(path + ": " + what + " (Core Audio error " + code + ")");
}
} // namespace

AudioFile::AudioFile(const std::string &path) : state_(new State) {
    state_->path = path;
    const CFURLRef url = CFURLCreateFromFileSystemRepresentation(
        kCFAllocatorDefault, reinterpret_cast<const UInt8 *>(path.data()), CFIndex(path.size()), false);
    OSStatus status = url ? ExtAudioFileOpenURL(url, &state_->file) : OSStatus(kAudio_ParamError);
    if (url)
        CFRelease(url);
    try {
        if (status != noErr)
            throw failure(path, "not an audio file Core Audio can read", status);
        AudioStreamBasicDescription in{};
        UInt32 size = sizeof in;
        status = ExtAudioFileGetProperty(state_->file, kExtAudioFileProperty_FileDataFormat, &size, &in);
        if (status != noErr || in.mChannelsPerFrame == 0 || !(in.mSampleRate > 0.0))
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
            file_frames > 0)
            estimated_ = size_t(double(file_frames) * double(audio::sample_rate) / in.mSampleRate);
    } catch (...) {
        if (state_->file)
            ExtAudioFileDispose(state_->file);
        delete state_;
        throw;
    }
}

AudioFile::~AudioFile() {
    ExtAudioFileDispose(state_->file);
    delete state_;
}

size_t AudioFile::read(float *dst, size_t max) {
    const UInt32 channels = state_->channels;
    UInt32 frames = UInt32(std::min<size_t>(max, 1u << 20));
    if (frames == 0)
        return 0;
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
            for (UInt32 c = 0; c < channels; ++c)
                sum += into[size_t(i) * channels + c];
            dst[i] = sum * scale;
        }
    }
    return frames;
}
} // namespace dictate
