#include "asr/transcriber.hpp"

#include "asr/parakeet/parakeet_coreml.hpp"
#if !defined(ANE_DICTATE_COREML_ONLY)
#include "asr/parakeet/parakeet_ane.hpp"
#include "asr/whistle/backend.hpp"
#endif
#include "core/stream.hpp"
#if ANE_DICTATE_MLX
#include "asr/parakeet/parakeet_mlx.hpp"
#endif

#include <algorithm>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace dictate {
namespace {
// A clip over `limit` is cut at the quietest 100 ms window within the last `search` samples, leaving at least `min_tail`.
constexpr size_t max_search = 8 * sample_rate, min_tail = Transcriber::piece_lookahead;
static_assert(max_piece_samples == 30 * sample_rate);

// The length of the first piece of a clip of n > limit samples.
size_t split_point(const float *samples, size_t n, size_t limit) {
    const size_t hi = std::min(limit, n - min_tail);
    const size_t search = std::min(max_search, hi / 3);
    return quietest_point(samples, hi - search, hi);
}

// The length of the first piece of n samples: all of them up to `limit`.
size_t piece_size(const float *samples, size_t n, size_t limit) {
    return n <= limit ? n : split_point(samples, n, limit);
}

// Calls piece(offset, size) for each consecutive piece of at most `limit` samples and returns how many there were.
template <class Fn> size_t for_each_piece(const std::vector<float> &samples, size_t limit, Fn &&piece) {
    size_t count = 0;
    for (size_t at = 0, size = 0; at < samples.size(); at += size, ++count) {
        size = piece_size(samples.data() + at, samples.size() - at, limit);
        piece(at, size);
    }
    return count;
}
} // namespace

size_t Transcriber::first_piece(const float *samples, size_t n) const { return piece_size(samples, n, chunk_limit()); }

std::vector<Word> Transcriber::transcribe_words(const float *samples, size_t n, Language language) {
    std::vector<Word> out;
    for (auto &word : split_words(transcribe(samples, n, language)))
        out.push_back({std::move(word), 0, 0, 1.f});
    return out;
}

// Appends the words of the piece at sample `at` to `out` with their timestamps moved to the clip's origin.
static void append_piece(std::vector<Word> &out, std::vector<Word> piece, size_t at) {
    for (auto &word : piece) {
        if (word.end_sample) {
            word.start_sample += at;
            word.end_sample += at;
        }
        out.push_back(std::move(word));
    }
}

std::vector<Word> Transcriber::words(const std::vector<float> &samples, Language language) {
    timing_ = {};
    std::vector<Word> out;
    if (samples.size() < sample_rate / 100)
        return out;
    timing_.chunks = for_each_piece(samples, chunk_limit(), [&](size_t at, size_t size) {
        append_piece(out, transcribe_words(samples.data() + at, size, language), at);
    });
    return out;
}

std::string Transcriber::operator()(const std::vector<float> &samples, Language language) {
    timing_ = {};
    std::string text;
    if (samples.size() < sample_rate / 100)
        return text;
    timing_.chunks = for_each_piece(samples, chunk_limit(), [&](size_t at, size_t size) {
        const auto piece = transcribe(samples.data() + at, size, language);
        const auto trimmed = trim(piece);
        if (trimmed.empty())
            return;
        if (!text.empty())
            text += ' ';
        text += trimmed;
    });
    std::replace_if(text.begin(), text.end(), [](char c) { return c == '\n' || c == '\r'; }, ' ');
    return text;
}

std::unique_ptr<Transcriber> make_transcriber(Backend backend, const std::string &model_dir, Precision precision) {
    switch (backend) {
    case Backend::parakeet_coreml:
        return make_parakeet_coreml_transcriber(model_dir, precision);
#if !defined(ANE_DICTATE_COREML_ONLY)
    case Backend::parakeet_ane:
        return make_parakeet_ane_transcriber(model_dir, precision);
    case Backend::parakeet_mlx:
#if ANE_DICTATE_MLX
        return make_parakeet_mlx_transcriber(model_dir, precision);
#else
        throw std::runtime_error(
            "this build has no MLX backend (configure with -DANE_DICTATE_MLX=ON and MLX, or use --backend parakeet-ane)");
#endif
    case Backend::whistle: // one model, no precision to choose
        return make_whistle_transcriber(model_dir);
#else
    case Backend::parakeet_ane:
    case Backend::parakeet_mlx:
    case Backend::whistle:
        throw std::runtime_error("only parakeet-coreml is enabled in CoreML-only builds");
#endif
    }
    throw std::invalid_argument("unknown backend");
}
} // namespace dictate
