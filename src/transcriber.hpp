#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace dictate {
enum class Backend : uint8_t { whistle, parakeet };
enum class Precision : uint8_t { fp16, q8, q4 };
enum class Language : uint8_t { en, de, fr, es, it, nl, pl, detect };
inline constexpr std::array<std::string_view, 7> language_codes{"en", "de", "fr", "es", "it", "nl", "pl"};

// Every backend transcribes at most this much audio in one pass.
inline constexpr size_t max_piece_samples = 30 * 16000;

// One recognized word with optional end timestamp (16 kHz samples from window start; 0 if unavailable) and token
// softmax confidence in [0, 1].
struct Word {
    std::string text;
    size_t end_sample = 0;
    float confidence = 1.f;
};

// A speech model loaded once; 16 kHz mono samples in, one line of text out.
class Transcriber {
  public:
    struct Timing {
        double frontend_ms, encoder_ms, decoder_ms;
        size_t chunks;
    };

    virtual ~Transcriber() = default;
    // Transcribes clips longer than max_piece_samples in pieces cut at the quietest point of the last 8 s of each 30 s
    // window, joined by a space; the text is one line. Parakeet detects the language itself and ignores `language`.
    std::string operator()(const std::vector<float> &samples, Language language);
    // Single-window transcription (n <= max_piece_samples) returning words with end timestamps and logit confidences.
    std::vector<Word> words(const std::vector<float> &samples, Language language);
    const Timing &timing() const { return timing_; }
    // Where the encoder runs: "ANE" or "GPU".
    virtual const char *encoder_device() const = 0;

  protected:
    // One piece of 1 to max_piece_samples samples; adds its stages to timing_.
    virtual std::string transcribe(const float *samples, size_t n, Language language) = 0;
    virtual std::vector<Word> transcribe_words(const float *samples, size_t n, Language language);
    Timing timing_{};
};

// Throws if the backend is not built in or DIR does not hold its model.
std::unique_ptr<Transcriber> make_transcriber(Backend backend, const std::string &model_dir, Precision precision);
} // namespace dictate
