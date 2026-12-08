#include "asr/long_audio.hpp"

#include "core/audio_io.hpp"
#include "core/stream.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <utility>

namespace dictate {
namespace {
constexpr size_t read_block = sample_rate; // 1 s

// Gives the words of a piece of `size` samples that have no timestamp one by their share of its characters.
void place_untimed(std::vector<Word> &words, size_t size) {
    if (std::none_of(words.begin(), words.end(), [](const Word &w) { return w.end_sample == 0; }))
        return;
    size_t chars = 0;
    for (const auto &w : words)
        chars += w.text.size() + 1;
    size_t seen = 0;
    for (auto &w : words) {
        w.start_sample = size * seen / chars;
        seen += w.text.size() + 1;
        w.end_sample = size * seen / chars;
    }
}
} // namespace

LongAudioResult transcribe_long(Transcriber &transcriber, const SampleSource &source, Language language,
                                const std::function<void(std::vector<Word> &&words, size_t end_sample)> &on_piece) {
    const size_t limit = transcriber.chunk_limit();
    const size_t want = limit + Transcriber::piece_lookahead; // what first_piece() reads at most
    LongAudioResult result;
    std::vector<float> held, piece; // held[0] is sample `base` of the recording
    held.reserve(want + read_block);
    piece.reserve(limit);
    size_t base = 0;
    bool ended = false;
    for (;;) {
        while (!ended && held.size() < want) {
            const size_t at = held.size();
            held.resize(at + read_block);
            const size_t got = std::min(source(held.data() + at, read_block), read_block);
            // What a decoder hands over is not trusted to be audio: NaN becomes 0, the rest is clamped to [-1, 1].
            for (size_t i = at; i < at + got; ++i)
                held[i] = held[i] >= 1.f ? 1.f : held[i] <= -1.f ? -1.f : held[i] == held[i] ? held[i] : 0.f;
            held.resize(at + got);
            ended = got == 0;
        }
        result.peak_buffered = std::max(result.peak_buffered, held.size());
        if (held.empty())
            break;
        const size_t size = transcriber.first_piece(held.data(), held.size());
        piece.assign(held.begin(), held.begin() + std::ptrdiff_t(size));
        std::vector<Word> words;
        // The model turns a piece without speech into a hallucinated phrase.
        if (is_silent(piece)) {
            ++result.silent_pieces;
        } else {
            words = transcriber.words(piece, language);
            const auto &timing = transcriber.timing();
            result.frontend_ms += timing.frontend_ms;
            result.encoder_ms += timing.encoder_ms;
            result.decoder_ms += timing.decoder_ms;
            place_untimed(words, size);
            for (auto &w : words) {
                w.end_sample = base + std::min(w.end_sample, size);
                w.start_sample = std::min(base + w.start_sample, w.end_sample);
            }
        }
        ++result.pieces;
        held.erase(held.begin(), held.begin() + std::ptrdiff_t(size));
        base += size;
        on_piece(std::move(words), base);
    }
    result.samples = base;
    return result;
}
} // namespace dictate
