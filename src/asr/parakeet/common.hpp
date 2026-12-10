#pragma once
#include "ane/fp16.hpp"
#include "ane/safetensors.hpp"
#include "asr/parakeet/frontend.hpp"
#include "asr/parakeet/hotwords.hpp"
#include "asr/parakeet/tdt_decoder.hpp"
#include "asr/transcriber.hpp"

#include <cstddef>
#include <optional>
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
    void set_active_languages(LanguageMask mask) final;

  protected:
    ParakeetBackend(TdtDecoder decoder, std::vector<std::string> pieces);

    // Encodes one piece: sets `enc_out` to row-major finite [valid_t][joint_dim] floats owned by the subclass (valid
    // until its next call) and returns valid_t, or 0 for a piece too short to hold a word. Adds to
    // timing_.frontend_ms and timing_.encoder_ms.
    virtual int encode_piece(const float *samples, size_t n, const float *&enc_out) = 0;

    std::string transcribe(const float *samples, size_t n, Language language) final;
    PieceWords transcribe_words(const float *samples, size_t n, Language language,
                                std::optional<size_t> resume_at) final;

    TdtDecoder decoder_;
    std::vector<std::string> pieces_;
    HotwordTrie hotwords_;
    LanguageMask active_languages_ = LanguageMask::all_supported();
    std::vector<uint16_t> disallowed_pieces_;
    Language cached_single_lang_ = Language::detect;
    std::vector<uint16_t> single_lang_disallowed_;
    PredictorCache predictor_cache_; // of decoder_, kept from one piece to the next
    // The decode of the piece before, which a piece that shares samples with it takes up (resume()): its tokens (in
    // frames of that piece), its length, and the state its decode started from when it took up a piece itself.
    struct Heard {
        std::vector<Token> tokens;
        size_t samples = 0;
        std::optional<PredictorCache::State> start;
    };
    // Where the decode of a piece takes up the piece before: the sample of this piece the words it writes begin at,
    // the frame (of the piece without its lead-in) that holds that sample, and the prediction network there.
    struct Resumed {
        PredictorCache::State state;
        size_t from = 0;
        int frame = 0;    };
    Resumed resume(size_t resume_at) const;
    Heard heard_;
    std::vector<float> padded_piece_; // [lead_in_samples zeros | piece | <= tail_out_samples zeros]
    size_t lanes_;                   // P-cores the decoder's large matrix products are split across
};

} // namespace dictate::parakeet
