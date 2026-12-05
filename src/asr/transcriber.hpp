#pragma once
#include "core/types.hpp"

#include <algorithm>
#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace dictate {
// A speech model loaded once; 16 kHz mono samples in, one line of text out.
class Transcriber {
  public:
    struct Timing {
        double frontend_ms, encoder_ms, decoder_ms;
        size_t chunks;
    };

    virtual ~Transcriber() = default;
    // Transcribes clips longer than max_chunk_samples() in pieces cut at the quietest point near the end of each
    // window, joined by a space; the text is one line. Parakeet detects the language itself; it uses `language` only
    // to tell hesitation sounds from words ("um", "er" are words in de and nl).
    std::string operator()(const std::vector<float> &samples, Language language);
    // The same pieces as words with end timestamps (samples from the start of `samples`) and softmax confidences.
    std::vector<Word> words(const std::vector<float> &samples, Language language);
    const Timing &timing() const { return timing_; }
    // The most samples of one piece.
    size_t chunk_limit() const { return std::min(max_chunk_samples(), max_piece_samples); }
    // The length of the first piece operator() and words() cut from samples[0, n): all of them up to chunk_limit(),
    // else up to the middle of the quietest 100 ms near the end of that limit. It reads no more than chunk_limit() +
    // piece_lookahead samples, so a caller that streams a recording cuts the same pieces as one that holds it whole
    // as long as it offers that many, or all that are left.
    size_t first_piece(const float *samples, size_t n) const;
    static constexpr size_t piece_lookahead = 2 * sample_rate;
    // Loads custom vocabulary hotwords and replacement rules from `vocab_path` (empty clears them).
    virtual void set_vocab(const std::string &vocab_path) { (void)vocab_path; }
    // Where the encoder runs: "ANE" or "GPU".
    virtual const char *encoder_device() const = 0;

  protected:
    // Preferred chunk ceiling for operator(); defaults to max_piece_samples (30 s).
    virtual size_t max_chunk_samples() const { return max_piece_samples; }
    // One piece of 1 to max_piece_samples samples; adds its stages to timing_.
    virtual std::string transcribe(const float *samples, size_t n, Language language) = 0;
    virtual std::vector<Word> transcribe_words(const float *samples, size_t n, Language language);
    Timing timing_{};
};

// Throws if the backend is not built in or DIR does not hold its model. The Whistle backend has one model and
// ignores `precision`.
std::unique_ptr<Transcriber> make_transcriber(Backend backend, const std::string &model_dir, Precision precision);
} // namespace dictate
