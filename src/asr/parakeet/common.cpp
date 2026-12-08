#include "asr/parakeet/common.hpp"

#include <algorithm>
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
    if (!samples || n == 0)
        return {};
    size_t trailing_zeros = 0;
    const size_t check_zeros = std::min(n, tail_out_samples);
    while (trailing_zeros < check_zeros && samples[n - 1 - trailing_zeros] == 0.f)
        ++trailing_zeros;
    const size_t max_chunk = max_chunk_samples();
    const size_t cap = max_chunk <= ane_max_chunk_samples
                           ? ane_padded_max_samples
                           : max_chunk + lead_in_samples + tail_out_samples;
    const size_t room = cap > lead_in_samples + n ? cap - (lead_in_samples + n) : 0;
    const size_t tail_pad = std::min(tail_out_samples - trailing_zeros, room);
    padded_piece_.assign(lead_in_samples, 0.f);
    padded_piece_.insert(padded_piece_.end(), samples, samples + n);
    padded_piece_.insert(padded_piece_.end(), tail_pad, 0.f);

    const float *enc = nullptr;
    const int valid_t = encode_piece(padded_piece_.data(), padded_piece_.size(), enc);
    if (valid_t <= 0)
        return {};
    const auto start = Clock::now();
    auto tokens = decode_greedy(decoder_, enc, valid_t, lanes_, &hotwords_, &predictor_cache_);
    constexpr int lead_frames = int(lead_in_samples / (size_t(hop) * 8));
    for (auto &token : tokens) { // back to the frames of samples[0..n)
        token.start_frame = std::max(token.start_frame - lead_frames, 0);
        token.end_frame = std::max(token.end_frame - lead_frames, token.start_frame + 1);
    }
    auto words = detokenize_words(pieces_, tokens, language);
    hotwords_.apply_replacements(words);
    hotwords_.snap_uncertain_words(words);
    for (auto &w : words) {
        w.end_sample = std::min(w.end_sample, n);
        w.start_sample = std::min(w.start_sample, w.end_sample);
    }
    timing_.decoder_ms += ms_since(start);
    return words;
}

std::string ParakeetBackend::transcribe(const float *samples, size_t n, Language language) {
    return join_words(transcribe_words(samples, n, language));
}

} // namespace dictate::parakeet
