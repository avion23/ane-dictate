#include "asr/transcriber.hpp"

#include "asr/whistle/backend.hpp"
#if ANE_DICTATE_MLX
#include "asr/parakeet/parakeet_mlx.hpp"
#endif

#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <limits>
#include <stdexcept>

namespace dictate {
namespace {
// A clip over 30 s is cut at the quietest `quiet` samples within the last `search` samples of each 30 s window,
// leaving at least `min_tail` for the next piece.
constexpr size_t search = 8 * sample_rate, quiet = sample_rate / 10, min_tail = 2 * sample_rate;
static_assert(max_piece_samples == 30 * sample_rate);

// The length of the first piece of a clip of n > max_piece_samples samples.
size_t split_point(const float *samples, size_t n) {
    const size_t hi = std::min(max_piece_samples, n - min_tail);
    size_t best = hi;
    float least = std::numeric_limits<float>::infinity();
    for (size_t at = hi - search; at + quiet <= hi; at += quiet / 2) {
        float energy = 0;
        vDSP_svesq(samples + at, 1, &energy, quiet);
        if (energy < least) {
            least = energy;
            best = at + quiet / 2;
        }
    }
    return best;
}

std::string_view trim(std::string_view s) {
    const auto first = s.find_first_not_of(" \t\r\n");
    if (first == std::string_view::npos)
        return {};
    return s.substr(first, s.find_last_not_of(" \t\r\n") - first + 1);
}
} // namespace

std::vector<Word> Transcriber::transcribe_words(const float *samples, size_t n, Language language) {
    const auto text = transcribe(samples, n, language);
    std::vector<Word> out;
    for (size_t at = 0;;) {
        at = text.find_first_not_of(" \t\r\n", at);
        if (at == std::string::npos)
            return out;
        const size_t end = std::min(text.find_first_of(" \t\r\n", at), text.size());
        out.push_back({text.substr(at, end - at), 0, 1.f});
        at = end;
    }
}

std::vector<Word> Transcriber::words(const std::vector<float> &samples, Language language) {
    timing_ = {};
    if (samples.size() < sample_rate / 100)
        return {};
    auto out = transcribe_words(samples.data(), std::min(samples.size(), max_piece_samples), language);
    timing_.chunks = 1;
    return out;
}

std::string Transcriber::operator()(const std::vector<float> &samples, Language language) {
    timing_ = {};
    const size_t n = samples.size();
    if (n < sample_rate / 100)
        return {};
    std::string text;
    for (size_t at = 0, size = 0; at < n; at += size) {
        size = n - at <= max_piece_samples ? n - at : split_point(samples.data() + at, n - at);
        const auto piece = transcribe(samples.data() + at, size, language);
        ++timing_.chunks;
        const auto trimmed = trim(piece);
        if (trimmed.empty())
            continue;
        if (!text.empty())
            text += ' ';
        text += trimmed;
    }
    std::replace_if(text.begin(), text.end(), [](char c) { return c == '\n' || c == '\r'; }, ' ');
    return text;
}

std::unique_ptr<Transcriber> make_transcriber(Backend backend, const std::string &model_dir, Precision precision) {
    switch (backend) {
    case Backend::whistle:
        if (precision != Precision::fp16)
            throw std::invalid_argument("the whistle backend runs only in fp16");
        return make_whistle_transcriber(model_dir);
    case Backend::parakeet:
#if ANE_DICTATE_MLX
        return make_parakeet_transcriber(model_dir, precision);
#else
        throw std::runtime_error("this build has no Parakeet backend (configure with -DANE_DICTATE_MLX=ON and MLX)");
#endif
    }
    throw std::invalid_argument("unknown backend");
}
} // namespace dictate
