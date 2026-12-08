#include "asr/parakeet/common.hpp"

#include <utility>

namespace dictate::parakeet {

static_assert(joint_dim > 0 && joint_dim % 4 == 0 && d_model % 4 == 0, "encoder widths must be multiples of 4");

CpuHead load_cpu_head(const std::string &path) {
    SafetensorsFile st(path);
    const bool has_encoder =
        st.contains("encoder.layers.0.norm_feed_forward1.weight") || st.contains("joint.enc.weight");
    CpuHead head{load_subsampling(st), load_tdt_decoder(st)};
    if (!has_encoder)
        st.check_consumed();
    return head;
}

ParakeetBackend::ParakeetBackend(TdtDecoder decoder, std::vector<std::string> pieces)
    : decoder_(std::move(decoder)), pieces_(std::move(pieces)), lanes_(simd::perf_lanes()) {
    predictor_cache_.ids.reserve(PredictorCache::max_states);
    predictor_cache_.states.reserve(PredictorCache::max_states);
}

void ParakeetBackend::set_vocab(const std::string &vocab_path) {
    if (vocab_path.empty()) {
        hotwords_ = HotwordTrie{};
        return;
    }
    hotwords_.compile(pieces_, load_vocab_config(vocab_path));
}

std::vector<Word> ParakeetBackend::transcribe_words(const float *samples, size_t n, Language language) {
    const float *enc = nullptr;
    const int valid_t = encode_piece(samples, n, enc);
    if (valid_t <= 0)
        return {};
    const auto start = Clock::now();
    auto words =
        detokenize_words(pieces_, decode_greedy(decoder_, enc, valid_t, lanes_, &hotwords_, &predictor_cache_), language);
    hotwords_.apply_replacements(words);
    timing_.decoder_ms += ms_since(start);
    return words;
}

std::string ParakeetBackend::transcribe(const float *samples, size_t n, Language language) {
    return join_words(transcribe_words(samples, n, language));
}

} // namespace dictate::parakeet
