#include "asr/parakeet/common.hpp"

#include <algorithm>
#include <stdexcept>
#include <string_view>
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
    : decoder_(std::move(decoder)), pieces_(std::move(pieces)),
      disallowed_pieces_(build_disallowed_pieces(pieces_, active_languages_)), lanes_(simd::perf_lanes()) {
    predictor_cache_.ids.reserve(PredictorCache::max_states);
    predictor_cache_.states.reserve(PredictorCache::max_states);
}

void ParakeetBackend::set_active_languages(LanguageMask mask) {
    const LanguageMask eff = mask.empty() ? LanguageMask::all_supported() : mask;
    if (eff == active_languages_)
        return;
    active_languages_ = eff;
    disallowed_pieces_ = build_disallowed_pieces(pieces_, active_languages_);
}

void ParakeetBackend::set_vocab(const std::string &vocab_path) {
    if (vocab_path.empty()) {
        hotwords_ = HotwordTrie{};
        return;
    }
    hotwords_.compile(pieces_, load_vocab_config(vocab_path));
}

// Where the decode of a piece that starts `resume_at` samples into the piece `heard` takes it up: behind the words
// `heard` wrote before the word boundary nearest to the middle of the samples the two share, where each piece has
// as much of the audio on both sides as the two can have at once. A boundary is the first frame of a token that opens
// a word and that no earlier token shares, the end of the tokens (not before that middle), or their start.
ParakeetBackend::Resumed ParakeetBackend::resume(size_t resume_at) const {
    constexpr size_t frame_samples = size_t(hop) * 8;
    if (resume_at > heard_.samples)
        throw std::invalid_argument("parakeet: a piece resumes the piece before it past its end");
    const auto &tokens = heard_.tokens;
    const int seam = int((resume_at + (heard_.samples - resume_at) / 2) / frame_samples);
    const auto opens_word = [&](size_t k) {
        constexpr std::string_view word_mark = "\xE2\x96\x81"; // U+2581, SentencePiece's word start
        const std::string &piece = pieces_[size_t(tokens[k].id)];
        return piece.compare(0, word_mark.size(), word_mark) == 0;
    };
    const auto is_punct_token = [&](size_t k) {
        const std::string &piece = pieces_[size_t(tokens[k].id)];
        bool any = false;
        for (size_t i = 0; i < piece.size();) {
            if (piece.compare(i, 3, "\xE2\x96\x81") == 0) {
                i += 3;
                continue;
            }
            const char c = piece[i++];
            if (c == ' ')
                continue;
            if (c != '.' && c != ',' && c != '!' && c != '?' && c != ';' && c != ':')
                return false;
            any = true;
        }
        return any;
    };
    const auto distance = [seam](int frame) { return frame > seam ? frame - seam : seam - frame; };
    const int min_frame = int(resume_at / frame_samples);
    int spoken_end = min_frame;
    for (size_t k = tokens.size(); k-- > 0;) {
        if (!is_punct_token(k)) {
            spoken_end = std::max(min_frame, tokens[k].end_frame);
            break;
        }
    }
    // Behind all tokens: read from where the last spoken sound ended (never jumping to a delayed trailing period
    // emitted hundreds of ms into a pause, and never skipping [spoken_end, seam) when Piece 1 wrote nothing there).
    size_t count = tokens.size();
    int frame = tokens.empty() ? seam : spoken_end;
    for (size_t k = tokens.size(); k-- > 0;) {
        const bool boundary = k == 0 || (opens_word(k) && tokens[k - 1].start_frame < tokens[k].start_frame);
        if (boundary && size_t(tokens[k].start_frame) * frame_samples >= resume_at &&
            distance(tokens[k].start_frame) <= distance(frame)) {
            count = k;
            frame = tokens[k].start_frame;
        }
    }
    Resumed resumed;
    // The frame of this piece that holds the boundary: a piece that starts between two frames of `heard` starts
    // reading a part of a frame early rather than late, so that it misses nothing of the word behind the boundary.
    const size_t b = size_t(std::max(0, frame)) * frame_samples;
    resumed.from = b > resume_at ? b - resume_at : 0;
    resumed.frame = int(resumed.from / frame_samples);
    std::vector<int> ids(count);
    for (size_t k = 0; k < count; ++k)
        ids[k] = tokens[k].id;
    resumed.state = predictor_state(decoder_, heard_.start ? &*heard_.start : nullptr, ids.data(), ids.size(), lanes_);
    return resumed;
}

PieceWords ParakeetBackend::transcribe_words(const float *samples, size_t n, Language language,
                                             std::optional<size_t> resume_at) {
    constexpr size_t frame_samples = size_t(hop) * 8;
    constexpr int lead_frames = int(lead_in_samples / frame_samples);
    const std::optional<Resumed> resumed = resume_at ? std::optional<Resumed>(resume(*resume_at)) : std::nullopt;
    heard_.tokens.clear();
    heard_.samples = n;
    heard_.start.reset();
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
    const auto decode_begin = Clock::now();
    const LanguageMask eff_mask =
        language != Language::detect ? LanguageMask::from_language(language) : active_languages_;
    const std::vector<uint16_t> *disallowed = &disallowed_pieces_;
    if (language != Language::detect && eff_mask != active_languages_) {
        if (cached_single_lang_ != language) {
            single_lang_disallowed_ = build_disallowed_pieces(pieces_, eff_mask);
            cached_single_lang_ = language;
        }
        disallowed = &single_lang_disallowed_;
    }
    PieceWords out;
    std::vector<Token> tokens;
    if (resumed) {
        // In the frames of the padded piece; a piece shorter than the samples it shares has nothing left to read.
        const int start_frame = std::min(resumed->frame + lead_frames, valid_t);
        const DecodeStart start{resumed->state, start_frame};
        tokens = decode_greedy(decoder_, enc, valid_t, lanes_, &hotwords_, &predictor_cache_, &start, disallowed);
        // Zero-ANE-cost CPU lockout guard: if warm predictor state mismatches the acoustic frame and blanks out
        // > 960 ms (12 frames) at onset or > 2.0 s (25 frames) on a >= 3 s body, check cold-BOS on the same `enc`.
        const bool suspect_lockout =
            (valid_t > start_frame + 12) &&
            (tokens.empty() || tokens.front().start_frame > start_frame + 12 ||
             (valid_t - start_frame >= 38 && tokens.back().end_frame + 25 < valid_t));
        bool used_warm = true;
        if (suspect_lockout) {
            auto cold = decode_greedy(decoder_, enc, valid_t, lanes_, &hotwords_, nullptr, nullptr, disallowed);
            const auto count_after = [&](const std::vector<Token> &toks) {
                size_t c = 0;
                for (const auto &tk : toks)
                    if (tk.end_frame > start_frame)
                        ++c;
                return c;
            };
            if (count_after(cold) > count_after(tokens) + 3) {
                tokens = std::move(cold);
                used_warm = false;
            }
        }
        if (used_warm) {
            heard_.start = resumed->state;
            out.from = std::min(resumed->from, n);
        }
    } else {
        tokens = decode_greedy(decoder_, enc, valid_t, lanes_, &hotwords_, &predictor_cache_, nullptr, disallowed);
    }
    for (auto &token : tokens) { // back to the frames of samples[0..n)
        token.start_frame = std::max(token.start_frame - lead_frames, 0);
        token.end_frame = std::max(token.end_frame - lead_frames, token.start_frame + 1);
    }
    out.words = detokenize_words(pieces_, tokens, language, eff_mask);
    heard_.tokens = std::move(tokens);
    hotwords_.apply_replacements(out.words);
    hotwords_.snap_uncertain_words(out.words);
    for (auto &w : out.words) {
        w.end_sample = std::min(w.end_sample, n);
        w.start_sample = std::min(w.start_sample, w.end_sample);
    }
    timing_.decoder_ms += ms_since(decode_begin);
    return out;
}

std::string ParakeetBackend::transcribe(const float *samples, size_t n, Language language) {
    return join_words(transcribe_words(samples, n, language, std::nullopt).words);
}

} // namespace dictate::parakeet
