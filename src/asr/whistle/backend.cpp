#include "asr/whistle/backend.hpp"

#include "asr/whistle/decoder.hpp"
#include "asr/whistle/encoder.hpp"
#include "asr/whistle/frontend.hpp"

#include <stdexcept>
#include <vector>

namespace dictate {
namespace {
static_assert(max_piece_samples == whistle::max_samples);

class Whistle final : public Transcriber {
    whistle::Encoder encoder_;
    whistle::Decoder decoder_;
    whistle::Frontend frontend_;
    std::vector<float> mel_, embeddings_;

  protected:
    std::string transcribe(const float *samples, size_t n, Language language) override {
        const auto t0 = Clock::now();
        const size_t valid = frontend_(samples, n, mel_.data());
        const auto t1 = Clock::now();
        const size_t frames = encoder_(mel_.data(), valid, embeddings_.data());
        const auto t2 = Clock::now();
        auto text = decoder_.decode(embeddings_.data(), frames, language).text;
        timing_.frontend_ms += ms_between(t0, t1);
        timing_.encoder_ms += ms_between(t1, t2);
        timing_.decoder_ms += ms_between(t2, Clock::now());
        return text;
    }

  public:
    explicit Whistle(const std::string &model_dir)
        : encoder_(model_dir), decoder_(model_dir), mel_(whistle::mels * whistle::frames),
          embeddings_(encoder_.capacity() * whistle::dim) {
        if (decoder_.dim() != whistle::dim || decoder_.frames() < encoder_.capacity())
            throw std::runtime_error(model_dir + ": decoder.bin does not match the encoder's width or frame count");
    }
    const char *encoder_device() const override { return "ANE"; }
};
} // namespace

std::unique_ptr<Transcriber> make_whistle_transcriber(const std::string &model_dir) {
    return std::make_unique<Whistle>(model_dir);
}
} // namespace dictate
