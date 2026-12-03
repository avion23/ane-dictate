#pragma once
#include "asr/int8_gemv.hpp"
#include "core/types.hpp"

#include <arm_neon.h>
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace dictate::parakeet {

// Preprocessor, encoder, and decoder geometry of parakeet-tdt-0.6b-v3 (config.json).
inline constexpr int mels = 128, n_fft = 512, window = 400, hop = 160, bins = n_fft / 2 + 1;
inline constexpr float preemphasis = 0.97f, log_guard = 1e-5f, norm_eps = 1e-5f;
inline constexpr int d_model = 1024, heads = 8, head_dim = d_model / heads, layers = 24, ff_dim = 4 * d_model,
                     kernel = 9;
inline constexpr int sub_channels = 256, sub_freq = mels / 8, max_pos_t = 400;
static_assert(((max_piece_samples + n_fft - window + hop) / hop + 7) / 8 <= max_pos_t,
              "max_pos_t must cover max_piece_samples after 8x subsampling");
inline constexpr int pred_dim = 640, joint_dim = 640, vocab = 8192, blank = vocab, lstm_layers = 2;
inline constexpr std::array<int, 5> durations{0, 1, 2, 3, 4};
inline constexpr int outputs = vocab + 1 + int(durations.size());
// Greedy TDT moves on one frame after this many symbols without advancing (decoding.greedy.max_symbols).
inline constexpr int max_symbols = 10;

// Read-only safetensors reader with strict JSON header validation and alignment-safe F32 pread() reads.
class SafetensorsFile {
    struct Entry {
        std::string dtype;
        std::vector<int64_t> shape;
        size_t begin = 0, end = 0;
    };

    int fd_ = -1;
    size_t file_size_ = 0;
    size_t data_offset_ = 0;
    std::unordered_map<std::string, Entry> entries_;

  public:
    explicit SafetensorsFile(const std::string &path);
    SafetensorsFile(const SafetensorsFile &) = delete;
    SafetensorsFile &operator=(const SafetensorsFile &) = delete;
    SafetensorsFile(SafetensorsFile &&o) noexcept;
    SafetensorsFile &operator=(SafetensorsFile &&o) noexcept;
    ~SafetensorsFile();

    // Reads the named float32 tensor into a contiguous vector and marks it consumed.
    std::vector<float> take_f32(const std::string &name, const std::vector<int64_t> &shape);
    void check_consumed() const;
};

// librosa's Slaney mel filter bank [mels][bins] matching parakeet-mlx.
std::vector<float> slaney_filterbank();

// Periodic Hann window of `window` samples, zero-padded to `n_fft`.
std::vector<float> hann_window();

// Pre-emphasized samples, reflect-padded by n_fft / 2 on both sides and zero-extended so each of the `frames` hops
// holds n_fft samples. Reflection needs n > n_fft / 2; throws std::invalid_argument otherwise.
std::vector<float> padded_signal(const float *samples, int n, int &frames);

// Normalized log-mel [frames][mels] in float32 via Accelerate vDSP/BLAS, matching parakeet-mlx (n > n_fft / 2).
std::vector<float> compute_mel(const float *samples, int n, const std::vector<float> &filterbank,
                               const std::vector<float> &hann, int &out_frames);

// Relative positions T-1 .. -(T-1) as sinusoids [2T-1][d_model] in float32, pre-scaled by 1/sqrt(head_dim).
std::vector<float> relative_positions(int t);

// Per-row symmetric INT8 quantization on CPU for the prediction/joint decoder matrices.
simd::Matrix8 quantize_matrix8(const float *w, const float *bias, size_t rows, size_t cols);

// Converts float32 values to IEEE FP16.
std::vector<float16_t> to_f16(const float *src, size_t n);

// The prediction and joint networks on the CPU (~12 MB INT8 weights, NEON SDOT).
struct TdtDecoder {
    std::vector<float16_t> embed; // [vocab + 1][pred_dim]
    std::array<simd::Matrix8, lstm_layers> lstm;
    simd::Matrix8 pred, out; // joint.pred [joint_dim][pred_dim], joint.joint_net.2 [outputs][joint_dim]
};

TdtDecoder load_tdt_decoder(SafetensorsFile &st);

struct Token {
    int id = 0;
    int end_frame = 0;
    float prob = 1.f;
};

// Greedy TDT decoding over enc [t][joint_dim], recording frame end (at most t) and winning token softmax probability.
std::vector<Token> decode_greedy(const TdtDecoder &decoder, const float *enc, int t, size_t lanes);

// Reads the 8192 SentencePiece pieces from tokenizer.vocab.
std::vector<std::string> read_pieces(const std::string &path);

// Groups SentencePiece tokens into words with end timestamps (80 ms/frame = 1280 samples) and geometric-mean prob.
std::vector<Word> detokenize_words(const std::vector<std::string> &pieces, const std::vector<Token> &tokens);

std::string join_words(const std::vector<Word> &words);

} // namespace dictate::parakeet
