#pragma once
#include "asr/int8_gemv.hpp"
#include "asr/parakeet/safetensors.hpp"
#include "core/types.hpp"

#include <arm_neon.h>
#include <array>
#include <cstddef>
#include <string>
#include <vector>

namespace dictate::parakeet {

// Prediction, joint, and TDT decoding geometry of parakeet-tdt-0.6b-v3.
inline constexpr int pred_dim = 640, joint_dim = 640, vocab = 8192, blank = vocab, lstm_layers = 2;
inline constexpr std::array<int, 5> durations{0, 1, 2, 3, 4};
inline constexpr int outputs = vocab + 1 + int(durations.size());
// Greedy TDT moves on one frame after this many symbols without advancing (decoding.greedy.max_symbols).
inline constexpr int max_symbols = 10;

// The prediction and joint networks on the CPU (INT8 LSTM/vocab + FP32 joint.pred & TDT durations).
struct TdtDecoder {
    std::vector<float16_t> embed;              // [vocab + 1][pred_dim]
    std::array<simd::Matrix8, lstm_layers> wx; // [4 * pred_dim][pred_dim] with bias
    std::array<simd::Matrix8, lstm_layers> wh; // [4 * pred_dim][pred_dim] no bias
    std::vector<float> pred_w, pred_b;         // joint.pred [joint_dim][pred_dim] + [joint_dim]
    simd::Matrix8 out;                         // joint.joint_net.2 [vocab + 1][joint_dim]
    std::vector<float> dur_w;                  // [durations.size()][joint_dim]
    std::array<float, durations.size()> dur_b{};
};

TdtDecoder load_tdt_decoder(SafetensorsFile &st);

struct Token {
    int id = 0;
    int start_frame = 0;
    int end_frame = 0;
    float prob = 1.f;
    float margin = 1.f; // prob minus the softmax probability of the runner-up (another token or blank)
};

// Greedy TDT decoding over enc [t][joint_dim], recording frame end (at most t), the winning token's softmax
// probability, and its margin over the runner-up.
std::vector<Token> decode_greedy(const TdtDecoder &decoder, const float *enc, int t, size_t lanes);

// A choice is uncertain, and the tail beam branches on it, while its top-1 probability is below this.
inline constexpr float decided_prob = 0.92f;
inline constexpr int beam_width = 3;

// The greedy transcript and what else the last `tail_frames` frames could have been.
struct TailDecode {
    struct Alternative {
        std::vector<Token> tokens; // a whole transcript: equal to `primary` up to where it branched off in the tail
        float probability = 0.f;
    };
    std::vector<Token> primary;            // exactly decode_greedy(decoder, enc, t, lanes)
    std::vector<Alternative> alternatives; // at most beam_width - 1, most probable first, token ids unlike primary's
    // Share of the primary among all kept hypotheses. With the alternatives' probabilities it sums to 1.
    float primary_probability = 1.f;
    // Geometric mean of the top-1 probabilities of the primary's tokens emitted in the tail; 1 when there are none.
    float decidedness = 1.f;
};

// Greedy decoding up to frame max(0, t - tail_frames), then a width-3 beam over the tail that branches into the
// runner-up tokens wherever a hypothesis is uncertain (top-1 probability < decided_prob). The greedy hypothesis is
// always kept, so `primary` never differs from decode_greedy; a tail decided everywhere runs that one hypothesis and
// costs what greedy costs. Hypotheses are scored by the sum of their token log-probabilities (the duration is always
// the most likely one), those that arrive at the same token sequence at the same frame are merged, and probabilities
// are normalized over the survivors.
TailDecode decode_with_alternatives(const TdtDecoder &decoder, const float *enc, int t, size_t lanes,
                                    int tail_frames = 30);

// Reads the 8192 SentencePiece pieces from tokenizer.vocab.
std::vector<std::string> read_pieces(const std::string &path);

// Groups SentencePiece tokens into words with end timestamps (80 ms/frame = 1280 samples) and geometric-mean prob.
// Word text is well-formed UTF-8 (ill-formed <0xNN> byte runs become U+FFFD) and confidence lies in [0, 1]. Throws
// std::out_of_range for a token id outside `pieces` or frames that are negative or reversed.
std::vector<Word> detokenize_words(const std::vector<std::string> &pieces, const std::vector<Token> &tokens);

// The words of `decode.primary` plus, for each alternative whose words differ, its words from the first differing one
// on (from the last word when it merely ends earlier). Alternatives that spell the same words are merged; those with
// a share below 1% are left out.
WordsWithAlternatives detokenize_with_alternatives(const std::vector<std::string> &pieces, const TailDecode &decode);

std::string join_words(const std::vector<Word> &words);

} // namespace dictate::parakeet
