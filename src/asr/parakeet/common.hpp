#pragma once
#include "asr/parakeet/frontend.hpp"
#include "asr/parakeet/hotwords.hpp"
#include "asr/parakeet/safetensors.hpp"
#include "asr/parakeet/tdt_decoder.hpp"
#include "asr/transcriber.hpp"

#include <arm_neon.h>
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

// Planar src [channels][src_stride] (row c starts at src + c * src_stride, src_stride >= valid_t) to row-major
// dst [valid_t][channels], in 4x4 NEON register blocks so every store extends one of four contiguous output rows.
// Returns false when any of the channels * valid_t values read is NaN or +-Inf; columns at or past valid_t are
// neither read nor checked. The FP16 form widens exactly.
bool transpose_planar_f16_to_row_checked(const float16_t *src, size_t src_stride, size_t channels, size_t valid_t,
                                         float *dst);
bool transpose_planar_f32_to_row_checked(const float *src, size_t src_stride, size_t channels, size_t valid_t,
                                         float *dst);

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
    // Greedy decoding of the encoded piece, timed as the decoder stage; no words for a piece too short. The model
    // detects the language itself; `language` only tells the detokenizer which hesitation words to leave out.
    std::vector<Word> transcribe_words(const float *samples, size_t n, Language language) final;

    TdtDecoder decoder_;
    std::vector<std::string> pieces_;
    HotwordTrie hotwords_;
    PredictorCache predictor_cache_; // of decoder_, kept from one piece to the next
    size_t lanes_; // P-cores the decoder's large matrix products are split across
};

} // namespace dictate::parakeet
