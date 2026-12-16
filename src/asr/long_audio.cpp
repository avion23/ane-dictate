#include "asr/long_audio.hpp"

#include "core/audio_io.hpp"
#include "core/stream.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace dictate {
namespace {
constexpr size_t read_block = sample_rate; // 1 s

struct InFlightPiece {
    size_t base = 0;
    size_t size = 0;
    size_t next_base = 0;
    VoicedSpan voiced{};
    bool silent = false;
    bool overlaps_next = false;
};

} // namespace

struct LongAudioPipeline {
    static LongAudioResult run(Transcriber &transcriber, const SampleSource &source, Language language,
                               const std::function<void(std::vector<Word> &&words, size_t end_sample)> &on_piece) {
        const size_t limit = transcriber.chunk_limit();
        const size_t want = limit + Transcriber::piece_lookahead; // what first_piece() reads at most
        LongAudioResult result;
        std::vector<float> held; // held[0] is sample `base` of the recording
        held.reserve(want + read_block);
        size_t base = 0;
        bool ended = false;
        Seam seam; // the words of a piece cut through speech that wait for the next piece: under a second of them
        double running_speech_trimmed = 0.0;
        std::array<InFlightPiece, 2> queue{};
        size_t q_head = 0;
        size_t q_count = 0;

        transcriber.transcribe_piece_stream(
            [&](const Transcriber::StreamPieceVisitor &visit) -> bool {
                while (!ended && held.size() < want) {
                    const size_t at = held.size();
                    held.resize(at + read_block);
                    const size_t got = std::min(source(held.data() + at, read_block), read_block);
                    // What a decoder hands over is not trusted to be audio: NaN becomes 0, rest clamped to [-1, 1].
                    sanitize_samples_inplace(held.data() + at, got);
                    held.resize(at + got);
                    ended = got == 0;
                }
                result.peak_buffered = std::max(result.peak_buffered, held.size());
                if (held.empty())
                    return false;
                const size_t size = transcriber.first_piece(held.data(), held.size());
                // The model turns a piece without speech (or -24+ dB trailing studio bleed) into a hallucinated phrase.
                const bool silent = Transcriber::is_piece_silent_or_bleed(held.data(), size, running_speech_trimmed);
                const bool overlaps_next =
                    !silent && cut_needs_overlap(held.data(), held.size(), size, Transcriber::piece_overlap);
                const size_t step = overlaps_next ? size - Transcriber::piece_overlap : size;
                if (q_count >= queue.size())
                    throw std::logic_error("transcribe_long: in-flight piece queue overflow");
                const VoicedSpan voiced = silent ? VoicedSpan{} : voiced_span(held.data(), size);
                queue[(q_head + q_count) % queue.size()] =
                    InFlightPiece{base, size, base + step, voiced, silent, overlaps_next};
                ++q_count;
                visit(Transcriber::StreamPieceView{held.data(), size, silent});
                held.erase(held.begin(), held.begin() + std::ptrdiff_t(step));
                base += step;
                return true;
            },
            language,
            [&](std::vector<Word> &&words, const Transcriber::Timing &timing, bool silent) {
                if (q_count == 0)
                    throw std::logic_error("transcribe_long: piece emitted without matching pull");
                const InFlightPiece meta = queue[q_head];
                q_head = (q_head + 1) % queue.size();
                --q_count;
                bool has_model_ts = false;
                if (silent || meta.silent) {
                    ++result.silent_pieces;
                    words.clear();
                } else {
                    has_model_ts = !words.empty() && words.front().end_sample != 0 && words.back().end_sample != 0;
                    result.frontend_ms += timing.frontend_ms;
                    result.encoder_ms += timing.encoder_ms;
                    result.decoder_ms += timing.decoder_ms;
                    finalize_piece_timestamps(words, meta.base, meta.size, has_model_ts ? meta.voiced : VoicedSpan{});
                }
                if (stitch_piece(seam, words, meta.base + meta.size, meta.overlaps_next, has_model_ts))
                    ++result.overlap_merges;
                ++result.pieces;
                on_piece(std::move(words), meta.next_base);
            });

        if (q_count != 0)
            throw std::logic_error("transcribe_long: unemitted in-flight piece");
        result.samples = base;
        return result;
    }
};

LongAudioResult transcribe_long(Transcriber &transcriber, const SampleSource &source, Language language,
                                const std::function<void(std::vector<Word> &&words, size_t end_sample)> &on_piece) {
    return LongAudioPipeline::run(transcriber, source, language, on_piece);
}
} // namespace dictate
