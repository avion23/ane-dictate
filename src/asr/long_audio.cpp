#include "asr/long_audio.hpp"

#include "core/audio_io.hpp"
#include "core/stream.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <optional>
#include <utility>

namespace dictate {
namespace {
constexpr size_t read_block = sample_rate; // 1 s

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
    Seam seam; // the words of a piece cut through speech that wait for the next piece: under a second of them
    std::optional<size_t> resume_at; // set behind a piece that is cut through speech: where in it the next one starts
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
        std::optional<size_t> from; // where this piece took up the piece before (PieceWords::from), in the recording
        // The model turns a piece without speech into a hallucinated phrase.
        const bool silent = is_silent(piece);
        const bool overlaps_next =
            !silent && cut_needs_overlap(held.data(), held.size(), size, Transcriber::piece_overlap);
        if (silent) {
            ++result.silent_pieces;
        } else {
            auto heard = transcriber.piece_words(piece.data(), piece.size(), language, resume_at);
            words = std::move(heard.words);
            if (heard.from)
                from = base + *heard.from;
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
        if (stitch_piece(seam, words, base + size, overlaps_next, from))
            ++result.overlap_merges;
        ++result.pieces;
        const size_t step = overlaps_next ? size - Transcriber::piece_overlap : size;
        resume_at = overlaps_next ? std::optional<size_t>(step) : std::nullopt;
        held.erase(held.begin(), held.begin() + std::ptrdiff_t(step));
        base += step;
        on_piece(std::move(words), base);
    }
    result.samples = base;
    return result;
}
} // namespace dictate
