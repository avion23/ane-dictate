#include "asr/cohere/cohere_align.hpp"

#include <algorithm>
#include <cmath>
#include <string_view>
#include <utility>

namespace dictate::cohere_detail {

std::vector<RawWord> group_words(const AlignVocabView &vocab, const AlignTokenBuffers &tokens) {
    std::vector<RawWord> raw_words;
    RawWord cur{};
    bool in_word = false;
    const auto flush = [&]() {
        if (in_word && !cur.text.empty()) {
            if (cur.n_toks == 0 && cur.punct_n_toks > 0) {
                cur.log_prob_sum = cur.punct_log_prob_sum;
                cur.n_toks = cur.punct_n_toks;
                cur.min_margin = cur.punct_min_margin;
            }
            raw_words.push_back(std::move(cur));
        }
        cur = RawWord{};
        in_word = false;
    };

    for (size_t step = 0; step < tokens.gen_count; ++step) {
        const int gid = tokens.gen_ids[step];
        if (gid < 0 || gid >= vocab.n_vocab || vocab.is_special[size_t(gid)])
            continue;
        const float gprob = tokens.gen_probs[step];
        const float gmargin = tokens.gen_margins[step];
        const double glp = std::log(double(std::max(gprob, 1e-6f)));
        const std::string_view bytes = vocab.piece(gid);
        bool lex_recorded = false;
        bool punct_recorded = false;
        for (size_t bi = 0; bi < bytes.size();) {
            if (is_word_space_byte(bytes[bi])) {
                flush();
                ++bi;
                continue;
            }
            size_t bj = bi + 1;
            while (bj < bytes.size() && !is_word_space_byte(bytes[bj]))
                ++bj;
            const std::string_view slice(bytes.data() + bi, bj - bi);
            if (!in_word) {
                in_word = true;
                cur.onset_step = int(step);
            }
            cur.last_step = int(step);
            const bool is_punct = is_punct_only_slice(slice);
            if (!is_punct) {
                cur.last_lexical_step = int(step);
                cur.lexical_toks += 1;
            }
            cur.text.append(slice);
            if (is_punct) {
                if (!punct_recorded) {
                    cur.punct_log_prob_sum += glp;
                    cur.punct_n_toks += 1;
                    cur.punct_min_margin = std::min(cur.punct_min_margin, gmargin);
                    punct_recorded = true;
                }
            } else if (!lex_recorded) {
                cur.log_prob_sum += glp;
                cur.n_toks += 1;
                cur.min_margin = std::min(cur.min_margin, gmargin);
                lex_recorded = true;
            }
            bi = bj;
        }
    }
    flush();
    return raw_words;
}

std::vector<Word> align_words_viterbi(const std::vector<RawWord> &raw_words, size_t n_samples, int valid_t,
                                      size_t frame_samples, const AlignVocabView &vocab,
                                      const AlignTokenBuffers &tokens, AlignWorkBuffers work) {
    if (raw_words.empty())
        return {};
    const size_t w_cnt = raw_words.size();
    const int f_cap = valid_t > 2 ? (valid_t - 1) : valid_t;
    work.dp.assign(w_cnt * size_t(f_cap), -1e30);
    work.back.assign(w_cnt * size_t(f_cap), 0);

    const auto onset_at = [&](size_t wi, int f) noexcept -> float {
        const int st_idx = raw_words[wi].onset_step;
        if (st_idx < 0 || size_t(st_idx) >= tokens.gen_count || f < 0 || f >= valid_t)
            return 0.f;
        return tokens.token_attn[size_t(st_idx) * size_t(valid_t) + size_t(f)];
    };

    for (int f = 0; f < f_cap; ++f)
        work.dp[size_t(f)] = std::log(double(std::max(onset_at(0, f), 1e-9f)));
    for (size_t wi = 1; wi < w_cnt; ++wi) {
        double best_prev = -1e30;
        int best_prev_f = 0;
        for (int f = 0; f < f_cap; ++f) {
            const double prev_v = work.dp[(wi - 1) * size_t(f_cap) + size_t(f)];
            if (prev_v > best_prev) {
                best_prev = prev_v;
                best_prev_f = f;
            }
            work.dp[wi * size_t(f_cap) + size_t(f)] = best_prev + std::log(double(std::max(onset_at(wi, f), 1e-9f)));
            work.back[wi * size_t(f_cap) + size_t(f)] = best_prev_f;
        }
    }

    work.onset_f.assign(w_cnt, 0);
    int best_last_f = 0;
    double best_last_v = work.dp[(w_cnt - 1) * size_t(f_cap)];
    for (int f = 1; f < f_cap; ++f) {
        const double v = work.dp[(w_cnt - 1) * size_t(f_cap) + size_t(f)];
        if (v > best_last_v) {
            best_last_v = v;
            best_last_f = f;
        }
    }
    work.onset_f[w_cnt - 1] = best_last_f;
    for (size_t wi = w_cnt - 1; wi > 0; --wi)
        work.onset_f[wi - 1] = work.back[wi * size_t(f_cap) + size_t(work.onset_f[wi])];

    // Re-anchor word 0 off frame-0 softmax sink when attention has a clear isolated peak at f >= 2.
    if (work.onset_f[0] == 0 && f_cap >= 4) {
        const int hi_f = w_cnt > 1 ? std::max(1, work.onset_f[1]) : (f_cap - 1);
        int peak_f = 1;
        float peak_a = onset_at(0, 1);
        for (int f = 2; f <= hi_f && f < f_cap; ++f) {
            const float a = onset_at(0, f);
            if (a > peak_a) {
                peak_a = a;
                peak_f = f;
            }
        }
        if (peak_f >= 2 && peak_a >= 0.05f) {
            float gap_max = 0.f;
            for (int f = 1; f < peak_f; ++f)
                gap_max = std::max(gap_max, onset_at(0, f));
            if (gap_max < 0.02f && gap_max < 0.25f * peak_a)
                work.onset_f[0] = peak_f;
        }
    }

    // Accumulate per-encoder-frame max L2 cross-attention coverage across all lexical generated steps.
    work.frame_attn.assign(size_t(valid_t), 0.f);
    for (size_t step = 0; step < tokens.gen_count; ++step) {
        const int gid = tokens.gen_ids[step];
        if (gid < 0 || gid >= vocab.n_vocab || vocab.is_special[size_t(gid)])
            continue;
        const std::string_view bytes = vocab.piece(gid);
        if (is_punct_only_slice(bytes))
            continue;
        const float *attn = tokens.token_attn + step * size_t(valid_t);
        for (int t = 0; t < valid_t; ++t)
            work.frame_attn[size_t(t)] = std::max(work.frame_attn[size_t(t)], attn[t]);
    }

    std::vector<Word> words;
    words.reserve(w_cnt);
    const bool cap_short_bos_conf =
        w_cnt <= 2 && tokens.gen_count > 0 && tokens.gen_probs[0] < 0.65f && raw_words[0].onset_step == 0;
    for (size_t wi = 0; wi < w_cnt; ++wi) {
        const auto &rw = raw_words[wi];
        float conf = rw.n_toks > 0 ? float(std::exp(rw.log_prob_sum / double(rw.n_toks))) : 1.f;
        // By the probability chain rule P(w_0, w_1 | E) = P(w_0 | E) P(w_1 | w_0, E) <= P(w_0 | E):
        // prevent LM-completed continuations ("you." at 0.998 after "Thank" at 0.25) from inflating BOS confidence.
        if (cap_short_bos_conf)
            conf = std::min(conf, tokens.gen_probs[0]);
        const size_t start_s = std::min(n_samples, size_t(std::max(0, work.onset_f[wi])) * frame_samples);
        size_t end_s = n_samples;
        if (wi + 1 < w_cnt) {
            const size_t next_s =
                std::min(n_samples, size_t(std::max(work.onset_f[wi], work.onset_f[wi + 1])) * frame_samples);
            end_s = std::max(std::min(n_samples, start_s + frame_samples / 2), next_s);
        } else {
            int peak_f = std::max(0, work.onset_f[wi]);
            const int end_step = rw.last_lexical_step >= 0 ? rw.last_lexical_step : rw.last_step;
            if (end_step >= 0 && size_t(end_step) < tokens.gen_count && peak_f < f_cap) {
                const float *attn = tokens.token_attn + size_t(end_step) * size_t(valid_t);
                float best_a = attn[size_t(peak_f)];
                for (int f = peak_f + 1; f < f_cap; ++f) {
                    if (attn[size_t(f)] > best_a) {
                        best_a = attn[size_t(f)];
                        peak_f = f;
                    }
                }
            }
            const size_t peak_end = std::min(n_samples, size_t(peak_f + 2) * frame_samples);
            const size_t n_lex = rw.lexical_toks > 0 ? rw.lexical_toks : rw.n_toks;
            const size_t span_frames = std::max<size_t>(2, std::min<size_t>(6, n_lex + 1));
            const size_t fallback_end = std::min(n_samples, start_s + span_frames * frame_samples);
            end_s = std::max({peak_end, fallback_end, std::min(n_samples, start_s + frame_samples / 2)});
        }
        words.push_back(Word{rw.text, start_s, end_s, std::clamp(conf, 0.f, 1.f), std::clamp(rw.min_margin, 0.f, 1.f)});
    }
    return words;
}

} // namespace dictate::cohere_detail
