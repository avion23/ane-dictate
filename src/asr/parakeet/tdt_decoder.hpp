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

class HotwordTrie;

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

// The prediction network along the tokens of the last decode. Its state after a token is a function of the tokens up
// to it alone, so a decode that starts with the same tokens (live dictation transcribes its growing window again on
// every tick) takes those states from here instead of running the LSTM, bit for bit the same. One cache belongs to
// one decoder; it holds at most max_states states of 12.8 kB.
struct PredictorCache {
    struct State {
        std::array<float, lstm_layers * pred_dim> h{}, c{};
        std::array<float, joint_dim> pred{}; // joint.pred of the top layer's h
    };
    static constexpr size_t max_states = 256;
    std::vector<int> ids;      // the tokens of the cached sequence
    std::vector<State> states; // states[k]: after ids[0, k); at most ids.size() + 1 of them
};

// Greedy TDT decoding over enc [t][joint_dim], recording frame end (at most t), the winning token's softmax
// probability, and its margin over the runner-up. Optionally applies hotword shallow fusion when `hotwords` is
// non-empty, and reads and refills `cache` (of this decoder) when one is given; the tokens are the same without it.
std::vector<Token> decode_greedy(const TdtDecoder &decoder, const float *enc, int t, size_t lanes,
                                 const HotwordTrie *hotwords = nullptr, PredictorCache *cache = nullptr);

// Reads the 8192 SentencePiece pieces from tokenizer.vocab.
std::vector<std::string> read_pieces(const std::string &path);

// Groups SentencePiece tokens into words with end timestamps (80 ms/frame = 1280 samples) and geometric-mean prob.
// Word text is well-formed UTF-8 (ill-formed <0xNN> byte runs become U+FFFD) and confidence lies in [0, 1]. Throws
// std::out_of_range for a token id outside `pieces` or frames that are negative or reversed.
//
// Vocalized hesitations are left out: a word that, without its outer . , ! ? ; : and in ASCII lowercase, is one of
// uh, uhh, um, umm, hm, hmm, mm, mm-hmm, er, erm, and "yeah" unless the model was sure of it (confidence >= 0.78 and
// margin >= 0.45; the model also writes it for a breath or a hum). Kept as they are: a word in capitals throughout
// ("ER", "MM": an abbreviation), and "um" and "er" when `language` is one in which they are words (de, nl).
std::vector<Word> detokenize_words(const std::vector<std::string> &pieces, const std::vector<Token> &tokens,
                                   Language language);

std::string join_words(const std::vector<Word> &words);

} // namespace dictate::parakeet
