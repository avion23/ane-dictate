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
    // window, joined by a space; the text is one line. Parakeet detects the language itself and ignores `language`.
    std::string operator()(const std::vector<float> &samples, Language language);
    // The same pieces as words with end timestamps (samples from the start of `samples`) and softmax confidences.
    std::vector<Word> words(const std::vector<float> &samples, Language language);
    // words() plus what else the end of the clip could have been and how decided the model was about it (both of the
    // last piece). `words` equals what words() returns. Backends that cannot tell report no alternatives and
    // decidedness 1.
    virtual WordsWithAlternatives words_with_alternatives(const std::vector<float> &samples, Language language);
    const Timing &timing() const { return timing_; }
    // Where the encoder runs: "ANE" or "GPU".
    virtual const char *encoder_device() const = 0;

  protected:
    // Preferred chunk ceiling for operator(); defaults to max_piece_samples (30 s).
    virtual size_t max_chunk_samples() const { return max_piece_samples; }
    // One piece of 1 to max_piece_samples samples; adds its stages to timing_.
    virtual std::string transcribe(const float *samples, size_t n, Language language) = 0;
    virtual std::vector<Word> transcribe_words(const float *samples, size_t n, Language language);
    // One piece for words_with_alternatives(); by default transcribe_words() without alternatives.
    virtual WordsWithAlternatives transcribe_alternatives(const float *samples, size_t n, Language language);
    Timing timing_{};

  private:
    size_t chunk_limit() const { return std::min(max_chunk_samples(), max_piece_samples); }
};

// Throws if the backend is not built in or DIR does not hold its model.
std::unique_ptr<Transcriber> make_transcriber(Backend backend, const std::string &model_dir, Precision precision);
} // namespace dictate
