#pragma once
#include "asr/parakeet/frontend.hpp"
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
    // How many final encoder frames (80 ms each) the tail beam of transcribe_alternatives() covers.
    static constexpr int tail_frames = 12;

  protected:
    ParakeetBackend(TdtDecoder decoder, std::vector<std::string> pieces);

    // Encodes one piece: sets `enc_out` to row-major finite [valid_t][joint_dim] floats owned by the subclass (valid
    // until its next call) and returns valid_t, or 0 for a piece too short to hold a word. Adds to
    // timing_.frontend_ms and timing_.encoder_ms.
    virtual int encode_piece(const float *samples, size_t n, const float *&enc_out) = 0;

    std::string transcribe(const float *samples, size_t n, Language language) final;
    std::vector<Word> transcribe_words(const float *samples, size_t n, Language language) final;
    WordsWithAlternatives transcribe_alternatives(const float *samples, size_t n, Language language) final;

    TdtDecoder decoder_;
    std::vector<std::string> pieces_;
    size_t lanes_; // P-cores the decoder's large matrix products are split across

  private:
    // decode(enc, valid_t) on the encoded piece, timed as the decoder stage; an empty result for a piece too short.
    template <class Decode> auto decode_piece(const float *samples, size_t n, Decode &&decode);
};

} // namespace dictate::parakeet
