#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace whistle {
enum class Language : uint8_t { en, de, fr, es, it, nl, pl, detect };
inline constexpr std::array<std::string_view, 7> language_codes{"en", "de", "fr", "es", "it", "nl", "pl"};
inline constexpr size_t text_vocab = 8192, vocab = text_vocab + language_codes.size();

struct Transcript {
    std::vector<int32_t> tokens; // BOS, language tag, text, and EOS unless the sequence hit max_tokens()
    std::string text;
    Language language;
};

class Decoder {
    // Read from the decoder.bin header (layers .. frames) and derived from it (q_dim ..).
    struct Geometry {
        size_t layers, lanes, dim, heads, kv_heads, qk, vd, hada_a, hada_b, max_tokens, frames;
        size_t group, q_dim, k_dim, v_dim, qkv, self_cols, cross_cols, cross_kv, mhc;
    };
    // Per-row symmetric INT8 matrix [rows][cols] with row dequantization scales (cols % 16 == 0).
    struct Matrix8 {
        std::vector<int8_t> w;
        std::vector<float> scale;
        size_t rows = 0, cols = 0;
    };
    // Quantized projection matrices are [out][in]; float32 vectors, small matrices and Kronecker factors as in export.py.
    struct Layer {
        Matrix8 mhc_w, self_w, self_out, cross_w, cross_out;
        const float *mhc_b, *taps, *q_gain, *k_gain, *self_post, *cq_gain, *ck_gain, *cross_post, *cond_v, *cond_u, *d2,
            *b2, *d1, *w1a, *w1b, *w2a, *w2b, *d3, *w3a, *w3b, *d4;
    };
    struct Site {
        std::vector<uint16_t> tables;
        Matrix8 kv;
        const float *taps;
    };

    Geometry g_;
    size_t dispatch_lanes_ = 1;
    std::vector<float> f32_, wide_;
    std::vector<uint16_t> embedding_, perm1_, perm2_;
    std::vector<int8_t> x8_;
    Matrix8 lm_head_;
    const float *final_scale_, *pe_, *cross_kv_;
    std::vector<Layer> layers_;
    std::vector<Site> sites_;
    std::string pieces_;
    std::vector<uint32_t> offsets_;
    std::vector<float> arena_;
    float *mem_, *ckv_, *kcache_, *vcache_, *ring_, *vring_, *ek_, *ev_, *stream_, *next_, *nx_, *proj_, *u_, *x_,
        *n_, *h_, *qkv_, *scores_, *att_, *out_, *e_, *ekv_, *cond_, *gain_, *logits_, *cos_, *sin_;

    void gemv8(const Matrix8 &m, const float *x, float *y);
    void prepare(const float *embeddings, size_t frames);
    void step(const int32_t *tokens, size_t pos, size_t frames);
    void engram(size_t site, const int32_t *tokens, size_t pos);
    void self_attention(const Layer &w, size_t layer, size_t pos);
    void cross_attention(const Layer &w, size_t layer, size_t frames);
    void hadamard(const Layer &w);

  public:
    // Reads DIR/decoder.bin and DIR/vocab.bin as written by export.py.
    explicit Decoder(const std::string &dir);
    Decoder(const Decoder &) = delete;
    Decoder &operator=(const Decoder &) = delete;
    size_t frames() const { return g_.frames; }
    size_t dim() const { return g_.dim; }
    // Greedy decode of [frames][dim()] valid encoder states; logits, if given, receives [tokens.size() - 1][vocab].
    Transcript decode(const float *embeddings, size_t frames, Language language, float *logits = nullptr);
};
} // namespace whistle
