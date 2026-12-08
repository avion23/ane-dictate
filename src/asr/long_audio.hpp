#pragma once
#include "asr/transcriber.hpp"
#include "core/types.hpp"

#include <cstddef>
#include <functional>
#include <vector>

namespace dictate {
// Where a recording comes from: writes up to `max` of its next 16 kHz mono samples to `dst` and returns how many,
// 0 at its end.
using SampleSource = std::function<size_t(float *dst, size_t max)>;

struct LongAudioResult {
    size_t samples = 0;       // the length of the recording
    size_t pieces = 0;        // pieces it was cut into
    size_t silent_pieces = 0; // of those, pieces without speech, which the model was not run on
    size_t peak_buffered = 0; // the most samples held at once
    size_t overlap_merges = 0; // seams through speech: pairs of pieces that overlap and whose words were merged
    double frontend_ms = 0.0, encoder_ms = 0.0, decoder_ms = 0.0;
};

// Transcribes a recording of any length in constant memory. It is cut into the pieces Transcriber::words() cuts a
// recording held whole into (at most chunk_limit() samples each, at the quietest 100 ms near that limit, so no piece
// outgrows an encoder window), holding chunk_limit() + piece_lookahead samples and one read block at a time. After
// each piece `on_piece` gets the words that are final, their timestamps counted from the start of the recording, and
// the sample they are final up to: the end of the piece, or, for a piece cut through speech, the start of the
// Transcriber::piece_overlap samples the next piece hears again; the words in those come merged with the next piece.
// A word a backend gives no timestamp is placed by its share of the characters of its piece.
LongAudioResult transcribe_long(Transcriber &transcriber, const SampleSource &source, Language language,
                                const std::function<void(std::vector<Word> &&words, size_t end_sample)> &on_piece);
} // namespace dictate
