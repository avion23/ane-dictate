#pragma once
#include "core/types.hpp"
#include "core/utf8.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace dictate::cohere_detail {

constexpr bool is_cohere_punct_cp(uint32_t cp) noexcept {
    if (cp < 0x80u) {
        return cp == '.' || cp == ',' || cp == '!' || cp == '?' || cp == ';' || cp == ':' || cp == '(' || cp == ')' ||
               cp == '[' || cp == ']' || cp == '"' || cp == '\'';
    }
    return cp == 0x00A1u || cp == 0x00ABu || cp == 0x00BBu || cp == 0x00BFu || cp == 0x060Cu || cp == 0x061Bu ||
           cp == 0x061Fu || (cp >= 0x2018u && cp <= 0x201Fu) || cp == 0x2026u || cp == 0x2039u || cp == 0x203Au ||
           cp == 0x3001u || cp == 0x3002u || (cp >= 0x300Cu && cp <= 0x300Fu) || cp == 0xFF01u || cp == 0xFF08u ||
           cp == 0xFF09u || cp == 0xFF0Cu || cp == 0xFF1Au || cp == 0xFF1Bu || cp == 0xFF1Fu;
}

constexpr bool is_punct_only_slice(std::string_view s) noexcept {
    for (size_t pos = 0; pos < s.size();) {
        if (!is_cohere_punct_cp(decode_utf8_advance(s, pos)))
            return false;
    }
    return true;
}

static_assert(is_punct_only_slice("...\xE2\x80\x9D") && !is_punct_only_slice("a."));

constexpr bool is_word_space_byte(char ch) noexcept {
    return ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r';
}

struct RawWord {
    std::string text;
    double log_prob_sum = 0.0;
    size_t n_toks = 0;
    size_t lexical_toks = 0;
    float min_margin = 1.f;
    double punct_log_prob_sum = 0.0;
    size_t punct_n_toks = 0;
    float punct_min_margin = 1.f;
    int onset_step = -1;
    int last_step = -1;
    int last_lexical_step = -1;
};

struct AlignVocabView {
    const uint8_t *is_special = nullptr;
    const char *decoded_bytes = nullptr;
    const uint32_t *decoded_offsets = nullptr;
    int n_vocab = 0;

    std::string_view piece(int tok_id) const noexcept {
        const uint32_t b = decoded_offsets[size_t(tok_id)];
        const uint32_t e = decoded_offsets[size_t(tok_id) + 1u];
        return std::string_view(decoded_bytes + b, size_t(e - b));
    }
};

struct AlignTokenBuffers {
    const int *gen_ids = nullptr;
    const float *gen_probs = nullptr;
    const float *gen_margins = nullptr;
    size_t gen_count = 0;
    const float *token_attn = nullptr;
};

struct AlignWorkBuffers {
    std::vector<double> &dp;
    std::vector<int> &back;
    std::vector<int> &onset_f;
    std::vector<float> &frame_attn;
};

// Groups decoded UTF-8 token bytes into whitespace-delimited words, tracking last lexical step separately
// so trailing sentence punctuation cross-attention never drags final-word end_sample into trailing silence.
std::vector<RawWord> group_words(const AlignVocabView &vocab, const AlignTokenBuffers &tokens);

// Monotonic Viterbi DP over L2 word-onset cross-attention (excluding trailing silent sink frame valid_t - 1).
std::vector<Word> align_words_viterbi(const std::vector<RawWord> &raw_words, size_t n_samples, int valid_t,
                                      size_t frame_samples, const AlignVocabView &vocab,
                                      const AlignTokenBuffers &tokens, AlignWorkBuffers work);

} // namespace dictate::cohere_detail
