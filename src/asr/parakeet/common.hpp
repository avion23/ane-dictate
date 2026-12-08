#pragma once
#include "ane/fp16.hpp"
#include "ane/safetensors.hpp"
#include "asr/parakeet/frontend.hpp"
#include "asr/parakeet/hotwords.hpp"
#include "asr/parakeet/tdt_decoder.hpp"
#include "asr/transcriber.hpp"

#include <cstddef>
#include <string>
#include <vector>

namespace dictate::parakeet {

struct CpuHead {
    Subsampling sub;
    TdtDecoder decoder;
};

// Loads CPU subsampling + TDT decoder from `cpu_head.safetensors` (verifying all tensors consumed) or falls back
// to full `model.safetensors` without consuming encoder weights.
CpuHead load_cpu_head(const std::string &path);

// What the Parakeet backends share: the CPU TDT decoder and detokenizer behind an encoder that differs per backend.
class ParakeetBackend : public Transcriber {
  public:
    void set_vocab(const std::string &vocab_path) final;

  protected:
    ParakeetBackend(TdtDecoder decoder, std::vector<std::string> pieces);

    // Encodes one piece: sets `enc_out` to row-major finite [valid_t][joint_dim] floats owned by the subclass (valid
    // until its next call) and returns valid_t, or 0 for a piece too short to hold a word. Adds to
    // timing_.frontend_ms and timing_.encoder_ms.
    virtual int encode_piece(const float *samples, size_t n, const float *&enc_out) = 0;

    std::string transcribe(const float *samples, size_t n, Language language) final;
    std::vector<Word> transcribe_words(const float *samples, size_t n, Language language) final;

    TdtDecoder decoder_;
    std::vector<std::string> pieces_;
    HotwordTrie hotwords_;
    PredictorCache predictor_cache_; // of decoder_, kept from one piece to the next
    std::vector<float> padded_piece_; // [lead_in_samples zeros | piece | <= tail_out_samples zeros]
    size_t lanes_;                   // P-cores the decoder's large matrix products are split across
};

} // namespace dictate::parakeet
