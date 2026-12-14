#pragma once
#include "ane/fp16.hpp"
#include "ane/safetensors.hpp"
#include "asr/dsp_frontend.hpp"
#include "asr/int8_gemv.hpp"
#include "asr/transcriber.hpp"
#include "core/types.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace dictate::cohere {

// Read-only RAII POSIX mmap wrapper (non-copyable, movable). Clean file-backed pages stay out of dirty phys_footprint.
class MappedFile {
    const uint8_t *data_ = nullptr;
    size_t size_ = 0;

  public:
    MappedFile() = default;
    explicit MappedFile(const std::string &path);
    ~MappedFile();

    MappedFile(const MappedFile &) = delete;
    MappedFile &operator=(const MappedFile &) = delete;
    MappedFile(MappedFile &&o) noexcept;
    MappedFile &operator=(MappedFile &&o) noexcept;

    const uint8_t *data() const noexcept { return data_; }
    size_t size() const noexcept { return size_; }
    bool empty() const noexcept { return data_ == nullptr || size_ == 0; }
};

// Per-row symmetric INT8 matrix [rows][cols] supporting both zero-copy mmap views (owned_w empty, w_ptr into
// MappedFile) and heap-owned matrices (synthetic tests / legacy v1 bundles). Always 100% exact INT8.
struct CohereMatrix8 {
    std::vector<int8_t> owned_w;
    const int8_t *w_ptr = nullptr;
    std::vector<float> scale;         // owned scales (synthetic / v1 / unaligned mmap fallback)
    const float *scale_ptr = nullptr; // zero-copy 4B-aligned mmap scales when scale is empty
    std::vector<float> bias;
    size_t rows = 0, cols = 0;

    CohereMatrix8() = default;
    CohereMatrix8(simd::Matrix8 m)
        : owned_w(std::move(m.w)), w_ptr(nullptr), scale(std::move(m.scale)), scale_ptr(nullptr),
          bias(std::move(m.bias)), rows(m.rows), cols(m.cols) {}
    CohereMatrix8 &operator=(simd::Matrix8 m) {
        owned_w = std::move(m.w);
        w_ptr = nullptr;
        scale = std::move(m.scale);
        scale_ptr = nullptr;
        bias = std::move(m.bias);
        rows = m.rows;
        cols = m.cols;
        return *this;
    }

    const int8_t *weights() const noexcept { return owned_w.empty() ? w_ptr : owned_w.data(); }
    const float *scales() const noexcept { return scale.empty() ? scale_ptr : scale.data(); }
    bool is_mapped_weights() const noexcept { return owned_w.empty() && w_ptr != nullptr; }
    simd::Matrix8View view() const noexcept {
        return simd::Matrix8View(weights(), scales(), bias.empty() ? nullptr : bias.data(), rows, cols);
    }
};

// Fast vectorized NEON SiLU activation: x / (1 + exp(-x)) with < 2e-6 max error across finite inputs, NaN-preserving.
void silu_fast_inplace(float *buf, size_t len);

inline constexpr int mels = 128, n_fft = 512, win_length = 400, hop = 160, bins = n_fft / 2 + 1;
inline constexpr float preemphasis = 0.97f, log_guard = 0x1p-24f, norm_eps = 1e-5f;
inline constexpr int sub_channels = 256, sub_freq = mels / 8;
inline constexpr int bucket_small = 32, bucket_large = 112;
// Prompt (6) + 42 draft tokens = 48 <= gemm_batch_blk(3072) and <= gemm_batch_blk(1024): every decoder Matrix8
// streams in a single contiguous L1D-hot gemm8 pass during self-speculative live prefix verification.
inline constexpr int max_spec_draft_tokens = 42;
inline constexpr size_t frame_samples = size_t(hop) * 8; // 80 ms = 1,280 samples per 8x subsampled encoder frame
inline constexpr size_t ane_max_chunk_samples = size_t(bucket_large) * frame_samples; // 143,360 samples = 8.96 s

struct CohereVocab {
    int enc_hidden = 768;
    int enc_layers = 24;
    int enc_heads = 8;
    int dec_hidden = 1024;
    int dec_layers = 4;
    int dec_q_heads = 8;
    int dec_kv_heads = 4;
    int dec_head_dim = 128;
    int dec_ffn = 3072;
    int dec_vocab = 16384;
    float rms_norm_eps = 2.44140625e-10f;
    float rope_theta = 10000.0f;
    int eos_id = -1;
    int nospeech_id = -1;
    int max_length = 512;

    std::unordered_map<std::string, int> control_ids;
    std::vector<uint8_t> is_special;        // [dec_vocab], 1 if special token
    std::vector<std::string> raw_pieces;    // [dec_vocab], original piece string
    std::vector<std::string> decoded_bytes; // [dec_vocab], UTF-8 bytes (<0xNN> -> raw byte, U+2581 -> ' ')

    // Builds the deterministic 6-token CohereAsrV2Processor prompt prefix.
    std::array<int, 6> build_prompt(Language language, bool clean = true, bool punctuate = true) const;
};

CohereVocab load_cohere_vocab(const std::string &json_path);

struct CohereMelScratch {
    std::vector<float> padded;
    std::vector<float> power;
    std::vector<float> mel_mf;
    std::vector<float> mel;
    std::vector<float> prev_samples;
    const float *prev_fb = nullptr;
    const float *prev_hann = nullptr;
    int prev_len = 0;
    int cached_frames = 0;
    size_t last_prefix_same = 0;

    size_t capacity_bytes() const noexcept;
    void trim() noexcept;
};

struct CohereMelFrontend {
    CohereMelFrontend() = default;
    CohereMelFrontend(std::vector<float> fb, const std::vector<float> &win400);

    const std::vector<float> &filterbank() const noexcept { return filterbank_; }
    const std::vector<float> &hann512() const noexcept { return hann512_; }

    // Computes Bessel-standardized log-mel [frames][128] (frames = n / 160; 0 if n < 320).
    const std::vector<float> &compute(const float *samples, int n, int &out_frames, CohereMelScratch &sc) const;

  private:
    std::vector<float> filterbank_; // [128][257]
    std::vector<float> hann512_;    // [512], 400-sample Hann centered at [56..456)
    std::shared_ptr<const dsp::FftSetup512> fft_setup_;
    size_t stft_lanes_ = 1;
    dsp::MelCacheKey cache_key_{};  // precomputed once at construction (immutable weights)
};

struct CohereSubsampling {
    struct Scratch {
        std::vector<float> a;      // [256 * hw2] (x2) and reused for feat [4096 * h3]
        std::vector<float> block;  // tiled col / per-lane L2-hot blocks / x5 / FP16->FP32 out_w tile
        std::vector<float> planar; // [enc_hidden][out_t]

        size_t capacity_bytes() const noexcept;
        void trim() noexcept;
    };

    int enc_hidden = 768;
    std::shared_ptr<const MappedFile> mapped_file; // keeps zero-copy out_w_f16_ptr alive
    std::vector<float> c0_wb;        // [256][10] (9 taps + bias)
    std::vector<float> dw1_w, dw1_b; // [256][9], [256]
    std::vector<float> pw1_w, pw1_b; // [256][256], [256]
    std::vector<float> dw2_w, dw2_b; // [256][9], [256]
    std::vector<float> pw2_w, pw2_b; // [256][256], [256]
    std::vector<float> out_w, out_b; // out_w: F32 fallback (synthetic / v1); empty when out_w_f16 is active
    const float16_t *out_w_f16_ptr = nullptr; // zero-copy mmap FP16 view [enc_hidden][4096]
    std::vector<float16_t> out_w_f16;         // alignment fallback if mmap offset % 2 != 0
    size_t stem_lanes = 0;                    // precomputed P-core lane count (0 falls back to simd::perf_lanes())

    const float16_t *out_weights_f16() const noexcept { return out_w_f16.empty() ? out_w_f16_ptr : out_w_f16.data(); }
    size_t heap_weight_bytes() const noexcept;

    const std::vector<float> &run(const float *mel, int frames, Scratch &sc, int &out_t) const;
};

struct CohereDecoderLayer {
    std::vector<float> self_norm; // [dec_hidden]
    CohereMatrix8 self_qkv;       // [(q_heads + 2 * kv_heads) * head_dim, dec_hidden]
    CohereMatrix8 self_o;         // [dec_hidden, q_heads * head_dim]
    std::vector<float> self_qn;   // [head_dim]
    std::vector<float> self_kn;   // [head_dim]

    std::vector<float> cross_norm; // [dec_hidden]
    CohereMatrix8 cross_q;         // [q_heads * head_dim, dec_hidden]
    CohereMatrix8 cross_kv;        // [2 * q_heads * head_dim, enc_hidden] (absorbs encoder_bridge)
    CohereMatrix8 cross_o;         // [dec_hidden, q_heads * head_dim]
    std::vector<float> cross_qn;   // [head_dim]
    std::vector<float> cross_kn;   // [head_dim]

    std::vector<float> ffn_norm; // [dec_hidden]
    CohereMatrix8 ffn_gu;        // [2 * dec_ffn, dec_hidden]
    CohereMatrix8 ffn_down;      // [dec_hidden, dec_ffn]
};

class CohereDecoder {
  public:
    struct SpecialEmbedTable {
        std::vector<uint16_t> ids; // sorted token IDs (trained control/language + unklang tokens)
        std::vector<float> vecs;   // [ids.size() * dec_hidden] exact FP32 rows (~86 KB)
    };

    struct Scratch {
        std::vector<float16_t> cross_k; // [layers][q_heads][valid_t][head_dim] (IEEE binary16)
        std::vector<float16_t> cross_v; // [layers][q_heads][valid_t][head_dim] (IEEE binary16)
        std::vector<float> self_k;      // [layers][kv_heads][max_pos][head_dim]
        std::vector<float> self_v;      // [layers][kv_heads][max_pos][head_dim]
        std::vector<float> logits;      // [dec_vocab]
        std::vector<float> scores;
        std::vector<float> scores2;     // second GQA head scores for paired KV reuse
        std::vector<float> cross_scores; // [q_heads][align_up_32(valid_t)] per-head parallel cross-attn scores
        std::vector<float> gu_buf;
        std::vector<float> ffn_mid;
        std::vector<int8_t> q_buf;
        std::vector<int8_t> enc_q;      // [valid_t * enc_hidden] pre-quantized encoder frames for L2-hot cross_kv
        std::vector<float> enc_s;       // [valid_t] per-frame quantization scales
        std::vector<float> kv_tmp;      // [valid_t * 2 * q_heads * head_dim] parallel cross_kv scratch
        std::vector<float> cos_tab;     // [head_dim / 2] fallback when rope_cos is empty
        std::vector<float> sin_tab;     // [head_dim / 2] fallback when rope_sin is empty
        std::vector<float> cur_x;       // [dec_hidden]
        std::vector<float> norm_x;      // [dec_hidden]
        std::vector<float> proj_out;    // [dec_hidden]
        std::vector<float> attn_cat;    // [dec_hidden]
        std::vector<float> qkv_buf;     // [(q_heads + 2 * kv_heads) * head_dim]
        std::vector<float> cq_buf;      // [q_heads * head_dim]
        std::vector<float> pf_x;        // [6 * dec_hidden] batched prompt prefill hidden states
        std::vector<float> pf_norm;     // [6 * dec_hidden]
        std::vector<int8_t> pf_q;       // [6 * max(dec_hidden, dec_ffn)]
        std::vector<float> pf_s;        // [6]
        std::vector<float> pf_qkv;      // [6 * (q_heads + 2 * kv_heads) * head_dim]
        std::vector<float> pf_cq;       // [6 * q_heads * head_dim]
        std::vector<float> pf_attn;     // [6 * dec_hidden]
        std::vector<float> pf_proj;     // [6 * dec_hidden]
        std::vector<float> pf_gu;       // [6 * 2 * dec_ffn]
        std::vector<float> pf_ffn;      // [6 * dec_ffn]
        std::vector<float> align_attn;  // [valid_t]
        std::vector<float> token_attn;  // [max_gen * valid_t] flat SoA onset attention
        std::vector<int> history;       // [max_pos]
        std::vector<int> gen_ids;       // [max_gen]
        std::vector<float> gen_probs;   // [max_gen]
        std::vector<float> gen_margins; // [max_gen]
        std::vector<double> dp;         // [words * f_cap]
        std::vector<int> back;          // [words * f_cap]
        std::vector<int> onset_f;       // [words]

        size_t capacity_bytes() const noexcept;
        void trim() noexcept;
    };

    std::shared_ptr<const MappedFile> mapped_file; // keeps zero-copy Matrix8 mmap views alive
    CohereVocab vocab;
    SpecialEmbedTable special_embeds; // exact FP32 rows for high-kurtosis prompt/special tokens (~86 KB)
    CohereMatrix8 lm_head;            // [dec_vocab, dec_hidden] tied INT8 output projection & fallback embedding
    std::vector<float> final_norm;    // [dec_hidden]
    std::vector<CohereDecoderLayer> layers;
    std::vector<float> rope_inv_freq; // [head_dim / 2]
    std::vector<float> rope_cos;      // [max_length * (head_dim / 2)] precomputed at load
    std::vector<float> rope_sin;      // [max_length * (head_dim / 2)] precomputed at load

    // Loads embedding vector for `tok_id` into dst[dec_hidden]: exact FP32 if in special_embeds, else NEON Q8 dequant.
    void lookup_embedding(int tok_id, float *dst) const;

    // Exact resident weight accounting (used by memory-amplification Eternal Law tests).
    size_t quantized_weight_bytes() const;
    size_t total_weight_bytes() const;
    size_t heap_weight_bytes() const;

    // Greedy autoregressive decode over row-major enc_row [valid_t][enc_hidden], returning words with
    // per-word confidence, top1-top2 margin, and monotonic L2 cross-attention acoustic [start_sample, end_sample].
    // When optional `draft_ids[0..draft_count)` is supplied (e.g. previous live tick's tokens over a shared audio
    // prefix), verifies the draft causally in a single batched Matrix8 gemm8 pass with bit-identical greedy output.
    std::vector<Word> decode(const float *enc_row, int valid_t, size_t n_samples, Language language,
                             bool clean_mode, size_t lanes, Scratch &sc, const int *draft_ids = nullptr,
                             size_t draft_count = 0) const;

    // Read-only introspection for verifying RAII worker-team reuse across repeated decodes.
    const simd::LaneTeam *persistent_team() const { return team_.get(); }
    // Releases idle worker threads (~2.5 MB thread stacks); lazily recreated on next decode().
    void trim_team() noexcept { team_.reset(); }

  private:
    mutable std::unique_ptr<simd::LaneTeam> team_;
};

struct CohereCpuHead {
    std::shared_ptr<const MappedFile> mapped_file;
    CohereMelFrontend mel;
    CohereSubsampling sub;
    CohereDecoder decoder;
};

CohereCpuHead load_cohere_cpu_head(const std::string &safetensors_path, CohereVocab vocab);

class CohereBackend : public Transcriber {
  public:
    void set_active_languages(LanguageMask mask) final;
    void set_clean_mode(bool clean) final { clean_mode_ = clean; }
    void trim_idle_scratch() override;
    size_t scratch_capacity_bytes() const noexcept;

  protected:
    explicit CohereBackend(CohereCpuHead &&head);

    // Shares sub_scratch_.{a,block} with dec_scratch_.{self_k,self_v} during CPU frontend execution (disjoint from
    // decoder_.decode()) via RAII O(1) std::swap with zero extra heap allocation.
    struct ScratchShareGuard {
        std::vector<float> &a, &blk, &sk, &sv;
        ScratchShareGuard(CohereSubsampling::Scratch &sub_sc, CohereDecoder::Scratch &dec_sc) noexcept
            : a(sub_sc.a), blk(sub_sc.block), sk(dec_sc.self_k), sv(dec_sc.self_v) {
            std::swap(a, sk);
            std::swap(blk, sv);
        }
        ~ScratchShareGuard() noexcept {
            std::swap(a, sk);
            std::swap(blk, sv);
        }
        ScratchShareGuard(const ScratchShareGuard &) = delete;
        ScratchShareGuard &operator=(const ScratchShareGuard &) = delete;
    };

    struct PrefixDraftCache {
        std::vector<int> token_ids;
        size_t prev_samples = 0;
        Language language = Language::detect;
        bool clean_mode = true;

        size_t capacity_bytes() const noexcept { return token_ids.capacity() * sizeof(int); }
        void clear() noexcept {
            token_ids.clear();
            prev_samples = 0;
        }
        void trim() noexcept {
            std::vector<int>().swap(token_ids);
            prev_samples = 0;
        }
    };

    Language resolve_language(Language language) const noexcept;
    std::vector<Word> decode_encoded_piece(const float *enc_out, int valid_t, size_t n_samples, Language language,
                                           const int *draft_ids = nullptr, size_t draft_count = 0);

    // Encodes samples[0..n) -> row-major [valid_t][enc_hidden] owned by subclass; returns valid_t (0 if too short).
    virtual int encode_piece(const float *samples, size_t n, const float *&enc_out) = 0;

    size_t max_chunk_samples() const override { return ane_max_chunk_samples; }
    std::string transcribe(const float *samples, size_t n, Language language) final;
    std::vector<Word> transcribe_words(const float *samples, size_t n, Language language) final;

    CohereMelFrontend mel_;
    CohereSubsampling sub_;
    CohereDecoder decoder_;
    CohereMelScratch mel_scratch_;
    CohereSubsampling::Scratch sub_scratch_;
    CohereDecoder::Scratch dec_scratch_;
    PrefixDraftCache draft_cache_{};
    LanguageMask active_languages_ = LanguageMask::all_supported();
    bool clean_mode_ = true;
    size_t lanes_ = 1;
};

} // namespace dictate::cohere
