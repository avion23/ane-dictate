#include "asr/cohere/cohere_cpu.hpp"
#include "asr/cohere/e5rt_cache.hpp"
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace dictate::detail {
bool transpose_planar_f16_to_row_f16_checked(const float16_t *src, size_t stride, size_t channels, size_t valid_t,
                                             float16_t *dst) noexcept;
} // namespace dictate::detail

namespace {
namespace fs = std::filesystem;

void check(bool cond, const char *msg) {
    if (!cond)
        throw std::runtime_error(msg);
}

dictate::simd::Matrix8 make_zero_m8(size_t rows, size_t cols) {
    std::vector<float> buf(rows * cols, 0.f);
    return dictate::simd::quantize_matrix(buf.data(), nullptr, rows, cols);
}

// Builds a synthetic CohereDecoder that deterministically emits a period-11 non-special token cycle.
// Because period 11 > 8 (the repetition guard scans periods 1..8), decode() runs all the way to max_gen
// saturation without early EOS or repetition termination, exercising the exact max_pos - 2 loop bound
// and every sc.token_attn / sc.self_k / sc.self_v slot under ASan + UBSan.
dictate::cohere::CohereDecoder make_nonrepeating_decoder(int enc_hidden, int dec_hidden, int q_heads, int kv_heads,
                                                         int head_dim, int dec_ffn, int dec_layers, int max_length,
                                                         bool with_rope_table) {
    constexpr int kVocab = 32;
    constexpr std::array<int, 11> kCycle = {2, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21};

    dictate::cohere::CohereDecoder dec{};
    dec.vocab.enc_hidden = enc_hidden;
    dec.vocab.dec_hidden = dec_hidden;
    dec.vocab.dec_layers = dec_layers;
    dec.vocab.dec_q_heads = q_heads;
    dec.vocab.dec_kv_heads = kv_heads;
    dec.vocab.dec_head_dim = head_dim;
    dec.vocab.dec_ffn = dec_ffn;
    dec.vocab.dec_vocab = kVocab;
    dec.vocab.eos_id = 3;
    dec.vocab.nospeech_id = 1;
    dec.vocab.max_length = max_length;
    dec.vocab.control_ids = {
        {"\xE2\x96\x81", 0}, {"<|nospeech|>", 1}, {"<|endoftext|>", 3}, {"<|startoftranscript|>", 4},
        {"<|pnc|>", 5},      {"<|startofcontext|>", 7}, {"<|unklang|>", 8}, {"<|clean|>", 9},
        {"<|verbatim|>", 10}, {"<|en|>", 11},
    };
    dec.vocab.is_special.assign(size_t(kVocab), 0);
    for (int id : {1, 3, 4, 5, 7, 8, 9, 10, 11})
        dec.vocab.is_special[size_t(id)] = 1;
    dec.vocab.decoded_bytes.assign(size_t(kVocab), "x");
    dec.vocab.decoded_bytes[0] = " ";
    for (size_t k = 0; k < kCycle.size(); ++k) {
        // Alternate word-starting spaces so Viterbi DP exercises multi-word alignment up to max_gen.
        dec.vocab.decoded_bytes[size_t(kCycle[k])] = (k % 2 == 0 ? " w" : "t") + std::to_string(k);
    }

    const size_t d_dec = size_t(dec_hidden);
    const size_t d_enc = size_t(enc_hidden);
    const size_t d_ffn = size_t(dec_ffn);

    // Map cycle token kCycle[k] -> unit basis vector e_k along axes 0..10.
    std::vector<float> lm(size_t(kVocab) * d_dec, 0.f);
    for (size_t k = 0; k < kCycle.size(); ++k)
        lm[size_t(kCycle[k]) * d_dec + k] = 1.0f;
    dec.lm_head = dictate::simd::quantize_matrix(lm.data(), nullptr, size_t(kVocab), d_dec);

    // Prompt last token (id=11, index 7) embeds as e_10 so layer 0 shifts e_10 -> e_0 -> emits kCycle[0].
    dec.special_embeds.ids = {0, 3, 4, 5, 7, 8, 9, 11};
    dec.special_embeds.vecs.assign(dec.special_embeds.ids.size() * d_dec, 0.f);
    dec.special_embeds.vecs[7 * d_dec + (kCycle.size() - 1)] = 1.0f;

    dec.final_norm.assign(d_dec, 1.0f);
    const size_t half_hd = size_t(head_dim / 2);
    dec.rope_inv_freq.resize(half_hd);
    for (size_t j = 0; j < half_hd; ++j)
        dec.rope_inv_freq[j] = float(1.0 / std::pow(10000.0, double(2 * j) / double(head_dim)));

    if (with_rope_table && max_length > 0) {
        dec.rope_cos.resize(size_t(max_length) * half_hd);
        dec.rope_sin.resize(size_t(max_length) * half_hd);
        for (int p = 0; p < max_length; ++p) {
            for (size_t j = 0; j < half_hd; ++j) {
                const float angle = float(p) * dec.rope_inv_freq[j];
                dec.rope_cos[size_t(p) * half_hd + j] = std::cos(angle);
                dec.rope_sin[size_t(p) * half_hd + j] = std::sin(angle);
            }
        }
    }

    const size_t qkv_rows = size_t((q_heads + 2 * kv_heads) * head_dim);
    const size_t cq_rows = size_t(q_heads * head_dim);
    const size_t ckv_rows = size_t(2 * q_heads * head_dim);

    for (int l = 0; l < dec_layers; ++l) {
        dictate::cohere::CohereDecoderLayer ly{};
        ly.self_norm.assign(d_dec, 1.0f);
        ly.self_qkv = make_zero_m8(qkv_rows, d_dec);
        ly.self_o = make_zero_m8(d_dec, cq_rows);
        ly.self_qn.assign(size_t(head_dim), 1.0f);
        ly.self_kn.assign(size_t(head_dim), 1.0f);

        ly.cross_norm.assign(d_dec, 1.0f);
        ly.cross_q = make_zero_m8(cq_rows, d_dec);
        ly.cross_kv = make_zero_m8(ckv_rows, d_enc);
        ly.cross_o = make_zero_m8(d_dec, cq_rows);
        ly.cross_qn.assign(size_t(head_dim), 1.0f);
        ly.cross_kn.assign(size_t(head_dim), 1.0f);

        ly.ffn_norm.assign(d_dec, 1.0f);
        if (l == 0) {
            // Shift e_k -> 6.0 * e_{(k+1)%11} via SwiGLU so greedy argmax cycles strictly with period 11.
            std::vector<float> gu(2 * d_ffn * d_dec, 0.f);
            std::vector<float> down(d_dec * d_ffn, 0.f);
            for (size_t k = 0; k < kCycle.size(); ++k) {
                gu[k * d_dec + k] = 1.0f;
                gu[(d_ffn + k) * d_dec + k] = 1.0f;
                down[((k + 1) % kCycle.size()) * d_ffn + k] = 6.0f;
            }
            ly.ffn_gu = dictate::simd::quantize_matrix(gu.data(), nullptr, 2 * d_ffn, d_dec);
            ly.ffn_down = dictate::simd::quantize_matrix(down.data(), nullptr, d_dec, d_ffn);
        } else {
            ly.ffn_gu = make_zero_m8(2 * d_ffn, d_dec);
            ly.ffn_down = make_zero_m8(d_dec, d_ffn);
        }
        dec.layers.push_back(std::move(ly));
    }
    return dec;
}

void test_max_gen_saturation_and_scratch_reuse() {
    // 1. Tight max_length caps (max_gen = 1, 2, 12) where max_length - prompt_len binds, including matching,
    //    mismatching, and oversized speculative drafts under ASan + UBSan + TSan.
    for (int max_len : {7, 8, 18}) {
        const int expected_gen = max_len - 6;
        auto dec = make_nonrepeating_decoder(16, 16, 2, 1, 8, 16, 1, max_len, true);
        std::vector<float> enc_row(8 * 16, 0.05f);
        dictate::cohere::CohereDecoder::Scratch sc{};
        const auto words =
            dec.decode(enc_row.data(), 8, 8 * dictate::cohere::frame_samples, dictate::Language::en, true, 1, sc);
        check(int(sc.gen_ids.size()) == expected_gen, "tight max_length saturates at exact max_gen");
        check(int(sc.history.size()) == max_len, "tight max_length keeps history == max_pos");
        check(sc.token_attn.size() == size_t(expected_gen) * 8, "tight max_length token_attn matches max_gen * valid_t");
        check(!words.empty(), "tight max_length produces decoded words");

        std::vector<int> exact_draft = sc.gen_ids;
        exact_draft.insert(exact_draft.end(), {2, 12, 13, 14}); // exceed max_gen to verify clamping
        dictate::cohere::CohereDecoder::Scratch dsc{};
        const auto drafted = dec.decode(enc_row.data(), 8, 8 * dictate::cohere::frame_samples, dictate::Language::en,
                                        true, 2, dsc, exact_draft.data(), exact_draft.size());
        check(dsc.gen_ids == sc.gen_ids && int(dsc.history.size()) == max_len && drafted.size() == words.size(),
              "tight max_length with oversized matching draft clamps cleanly and matches bit-for-bit");

        std::vector<int> bad_draft(size_t(expected_gen + 3), 25);
        const auto missed = dec.decode(enc_row.data(), 8, 8 * dictate::cohere::frame_samples, dictate::Language::en,
                                       true, 2, dsc, bad_draft.data(), bad_draft.size());
        check(dsc.gen_ids == sc.gen_ids && int(dsc.history.size()) == max_len && missed.size() == words.size(),
              "tight max_length with mismatching draft saturates cleanly and matches bit-for-bit");
    }

    // 2. Acoustic cap saturation: max_length = 512, valid_t = 4 -> max_gen = max(32, 16) = 32;
    //    valid_t = 9 -> max_gen = 36; valid_t = 16 -> max_gen = 64.
    //    Tests both single-lane and 4-lane execution plus scratch reuse across growing/shrinking calls.
    {
        auto dec = make_nonrepeating_decoder(32, 32, 4, 2, 8, 32, 2, 512, true);
        dictate::cohere::CohereDecoder::Scratch sc{};

        for (int valid_t : {1, 4, 9, 16, 2, 9}) {
            const int expected_gen = std::min(512 - 6, std::max(32, valid_t * 4));
            std::vector<float> enc_row(size_t(valid_t) * 32, 0.02f);
            const size_t lanes = (valid_t % 2 == 0) ? 4 : 1;
            const auto words = dec.decode(enc_row.data(), valid_t, size_t(valid_t) * dictate::cohere::frame_samples,
                                          dictate::Language::en, true, lanes, sc);
            check(int(sc.gen_ids.size()) == expected_gen, "acoustic cap saturates at exact max_gen without overflow");
            check(int(sc.history.size()) == 6 + expected_gen, "acoustic cap keeps history == prompt_len + max_gen");
            check(sc.token_attn.size() >= size_t(expected_gen) * size_t(valid_t),
                  "token_attn capacity covers saturated max_gen * valid_t");
            check(!words.empty(), "saturated decode emits non-empty words");
            for (size_t i = 0; i < words.size(); ++i) {
                check(words[i].end_sample >= words[i].start_sample, "saturated decode word timestamps are ordered");
                if (i > 0)
                    check(words[i].start_sample >= words[i - 1].start_sample,
                          "saturated decode word starts are monotonic");
            }
        }
    }

    // 3. Degenerate max_length <= prompt_len (max_gen <= 0) must return empty cleanly.
    for (int max_len : {0, 4, 6}) {
        auto dec = make_nonrepeating_decoder(16, 16, 2, 1, 8, 16, 1, max_len, false);
        std::vector<float> enc_row(4 * 16, 0.1f);
        dictate::cohere::CohereDecoder::Scratch sc{};
        const auto words =
            dec.decode(enc_row.data(), 4, 4 * dictate::cohere::frame_samples, dictate::Language::en, true, 1, sc);
        check(words.empty(), "max_length <= prompt_len returns empty cleanly");
    }
}

void test_empty_audio_and_edge_lengths() {
    // 1. CohereMelFrontend: nullptr, empty, sub-2-hop, exact 2-hop, and pure silence.
    {
        std::vector<float> fb(size_t(dictate::cohere::mels) * size_t(dictate::cohere::bins), 0.01f);
        std::vector<float> win(size_t(dictate::cohere::win_length), 1.0f);
        dictate::cohere::CohereMelFrontend mel(std::move(fb), win);
        dictate::cohere::CohereMelScratch sc;

        int frames = -1;
        check(mel.compute(nullptr, 0, frames, sc).empty() && frames == 0, "mel(nullptr, 0) returns 0 frames");
        check(mel.compute(nullptr, 1600, frames, sc).empty() && frames == 0, "mel(nullptr, 1600) returns 0 frames");

        std::vector<float> tiny(319, 0.1f);
        check(mel.compute(tiny.data(), 0, frames, sc).empty() && frames == 0, "mel(n=0) returns 0 frames");
        check(mel.compute(tiny.data(), 1, frames, sc).empty() && frames == 0, "mel(n=1) returns 0 frames");
        check(mel.compute(tiny.data(), 319, frames, sc).empty() && frames == 0, "mel(n=319) returns 0 frames");

        std::vector<float> silence(320, 0.f);
        const auto &m2 = mel.compute(silence.data(), 320, frames, sc);
        check(frames == 2 && m2.size() == 2 * size_t(dictate::cohere::mels), "mel(n=320 silence) yields 2 frames");
        check(dictate::ane_io::all_finite(m2.data(), m2.size()), "mel(silence) stays finite under zero variance");

        std::vector<float> odd_len(481, 0.f);
        for (size_t i = 0; i < odd_len.size(); ++i)
            odd_len[i] = 0.05f * std::sin(float(i) * 0.2f);
        const auto &m3 = mel.compute(odd_len.data(), int(odd_len.size()), frames, sc);
        check(frames == 3 && m3.size() == 3 * size_t(dictate::cohere::mels), "mel(n=481) yields 3 frames");
        check(dictate::ane_io::all_finite(m3.data(), m3.size()), "mel(n=481) stays finite");
    }

    // 2. CohereSubsampling: nullptr, frames <= 0, and edge small frame counts (1, 2, 3, 8).
    {
        dictate::cohere::CohereSubsampling sub{};
        sub.enc_hidden = 16;
        sub.c0_wb.assign(size_t(dictate::cohere::sub_channels) * 10, 0.001f);
        sub.dw1_w.assign(size_t(dictate::cohere::sub_channels) * 9, 0.001f);
        sub.dw1_b.assign(size_t(dictate::cohere::sub_channels), 0.f);
        sub.pw1_w.assign(size_t(dictate::cohere::sub_channels) * size_t(dictate::cohere::sub_channels), 0.001f);
        sub.pw1_b.assign(size_t(dictate::cohere::sub_channels), 0.f);
        sub.dw2_w.assign(size_t(dictate::cohere::sub_channels) * 9, 0.001f);
        sub.dw2_b.assign(size_t(dictate::cohere::sub_channels), 0.f);
        sub.pw2_w.assign(size_t(dictate::cohere::sub_channels) * size_t(dictate::cohere::sub_channels), 0.001f);
        sub.pw2_b.assign(size_t(dictate::cohere::sub_channels), 0.f);
        sub.out_w.assign(size_t(sub.enc_hidden) * size_t(dictate::cohere::sub_channels * dictate::cohere::sub_freq),
                         0.001f);
        sub.out_b.assign(size_t(sub.enc_hidden), 0.f);

        dictate::cohere::CohereSubsampling::Scratch sc{};
        int out_t = -1;
        check(sub.run(nullptr, 0, sc, out_t).empty() && out_t == 0, "subsampling(nullptr, 0) returns 0");
        check(sub.run(nullptr, -4, sc, out_t).empty() && out_t == 0, "subsampling(nullptr, -4) returns 0");

        for (int frames : {1, 2, 3, 8}) {
            std::vector<float> mel(size_t(frames) * size_t(dictate::cohere::mels), 0.05f);
            const auto &planar = sub.run(mel.data(), frames, sc, out_t);
            check(out_t > 0 && planar.size() == size_t(sub.enc_hidden) * size_t(out_t),
                  "subsampling handles edge small frame counts without OOB");
            check(dictate::ane_io::all_finite(planar.data(), planar.size()), "subsampling output is finite");
        }
    }

    // 3. CohereDecoder::decode: nullptr, valid_t <= 0, valid_t in {1, 2, 3}, and n_samples == 0.
    {
        auto dec = make_nonrepeating_decoder(16, 16, 2, 1, 8, 16, 1, 16, true);
        dictate::cohere::CohereDecoder::Scratch sc{};
        check(dec.decode(nullptr, 4, 5120, dictate::Language::en, true, 1, sc).empty(),
              "decode(nullptr) returns empty");
        std::vector<float> enc_row(4 * 16, 0.1f);
        check(dec.decode(enc_row.data(), 0, 0, dictate::Language::en, true, 1, sc).empty(),
              "decode(valid_t=0) returns empty");
        check(dec.decode(enc_row.data(), -3, 0, dictate::Language::en, true, 1, sc).empty(),
              "decode(valid_t=-3) returns empty");

        for (int valid_t : {1, 2, 3}) {
            const auto words_zero_ns = dec.decode(enc_row.data(), valid_t, 0, dictate::Language::en, true, 1, sc);
            check(!words_zero_ns.empty(), "decode(n_samples=0) still produces words");
            for (const auto &w : words_zero_ns)
                check(w.start_sample == 0 && w.end_sample == 0, "decode(n_samples=0) clamps timestamps cleanly to 0");
        }
    }
}

void test_extreme_dims_gqa_and_validation() {
    // Exercise GQA ratios 1 (MHA), 2 (paired GQA-2 NEON fast path), and 4 (general GQA),
    // head_dims spanning tail (<32), 32-wide, 64-wide, and 128-wide NEON register tiles,
    // and asymmetric enc_hidden != dec_hidden.
    struct Geom {
        int enc_h, dec_h, qh, kvh, hd, ffn;
        bool rope_tab;
    };
    const std::array<Geom, 5> geoms = {{
        {16, 16, 2, 2, 8, 16, false},     // gqa=1, hd=8 (tail path), fallback RoPE
        {64, 32, 4, 1, 8, 48, true},      // gqa=4, enc_h > dec_h, hd=8
        {32, 64, 2, 1, 32, 64, true},     // gqa=2, enc_h < dec_h, hd=32 (gqa2 tile)
        {64, 128, 2, 2, 64, 128, false},  // gqa=1, hd=64 (64-wide tile)
        {128, 256, 2, 1, 128, 256, true}, // gqa=2, hd=128 (2x 64-wide / 4x 32-wide tile)
    }};

    for (const auto &g : geoms) {
        auto dec = make_nonrepeating_decoder(g.enc_h, g.dec_h, g.qh, g.kvh, g.hd, g.ffn, 2, 20, g.rope_tab);
        std::vector<float> enc_row(5 * size_t(g.enc_h), 0.03f);
        dictate::cohere::CohereDecoder::Scratch sc{};
        const auto words =
            dec.decode(enc_row.data(), 5, 5 * dictate::cohere::frame_samples, dictate::Language::en, true, 2, sc);
        check(sc.gen_ids.size() == 14, "geometry saturation stops at exact max_gen = 20 - 6");
        check(!words.empty(), "geometry saturation produces words");
    }

    // lookup_embedding out-of-range throws std::out_of_range.
    {
        auto dec = make_nonrepeating_decoder(16, 16, 2, 1, 8, 16, 1, 16, true);
        std::vector<float> dst(16, 0.f);
        for (int bad_id : {-1, 32, 999999}) {
            bool threw = false;
            try {
                dec.lookup_embedding(bad_id, dst.data());
            } catch (const std::out_of_range &) {
                threw = true;
            }
            check(threw, "lookup_embedding rejects out-of-range token id");
        }
    }

    // Extreme invalid vocab dimensions rejected before touching safetensors payload.
    {
        const fs::path dummy_st = fs::temp_directory_path() / "cohere_sanitizer_bad_dims.safetensors";
        {
            std::ofstream out(dummy_st, std::ios::binary);
            const uint64_t len = 2;
            out.write(reinterpret_cast<const char *>(&len), sizeof(len));
            out.write("{}", 2);
        }
        const auto expect_reject = [&](dictate::cohere::CohereVocab v, const char *what) {
            bool threw = false;
            try {
                (void)dictate::cohere::load_cohere_cpu_head(dummy_st.string(), std::move(v));
            } catch (const std::runtime_error &) {
                threw = true;
            }
            check(threw, what);
        };

        auto base_v = []() {
            dictate::cohere::CohereVocab v{};
            v.enc_hidden = 16;
            v.dec_hidden = 16;
            v.dec_layers = 1;
            v.dec_q_heads = 2;
            v.dec_kv_heads = 1;
            v.dec_head_dim = 8;
            v.dec_ffn = 16;
            v.dec_vocab = 16;
            return v;
        };

        {
            auto v = base_v();
            v.dec_hidden = -16;
            expect_reject(v, "rejects negative dec_hidden");
        }
        {
            auto v = base_v();
            v.enc_hidden = 24;
            expect_reject(v, "rejects enc_hidden not multiple of 16");
        }
        {
            auto v = base_v();
            v.dec_ffn = 0;
            expect_reject(v, "rejects zero dec_ffn");
        }
        {
            auto v = base_v();
            v.dec_q_heads = 1;
            v.dec_kv_heads = 1;
            v.dec_head_dim = 15;
            v.dec_hidden = 16;
            expect_reject(v, "rejects odd head_dim");
        }
        {
            auto v = base_v();
            v.dec_layers = 0;
            expect_reject(v, "rejects zero dec_layers");
        }
        {
            auto v = base_v();
            v.dec_vocab = -1;
            expect_reject(v, "rejects negative dec_vocab");
        }
        {
            // Overflow guard: large qh * hd would wrap 32-bit int if not widened to int64_t.
            auto v = base_v();
            v.dec_q_heads = 65536;
            v.dec_kv_heads = 1;
            v.dec_head_dim = 65536;
            v.dec_hidden = 16;
            expect_reject(v, "rejects 32-bit-overflowing qh * hd geometry");
        }
        fs::remove(dummy_st);
    }
}

void test_non_finite_logits_and_extreme_inputs() {
    // 1. Single-row NaN and +Inf in lm_head.scale must fail loudly via std::runtime_error.
    for (float bad : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}) {
        auto dec = make_nonrepeating_decoder(16, 16, 2, 1, 8, 16, 1, 16, true);
        dec.lm_head.scale[2] = bad;
        std::vector<float> enc_row(4 * 16, 0.1f);
        dictate::cohere::CohereDecoder::Scratch sc{};
        bool threw = false;
        try {
            (void)dec.decode(enc_row.data(), 4, 4 * dictate::cohere::frame_samples, dictate::Language::en, true, 1, sc);
        } catch (const std::runtime_error &) {
            threw = true;
        }
        check(threw, "NaN/+Inf lm_head scale throws std::runtime_error");
    }

    // 2. All -Inf logits (best_logit == -Inf) must also fail loudly via std::runtime_error.
    {
        auto dec = make_nonrepeating_decoder(16, 16, 2, 1, 8, 16, 1, 16, true);
        std::vector<float> lm(32 * 16, 1.0f);
        dec.lm_head = dictate::simd::quantize_matrix(lm.data(), nullptr, 32, 16);
        std::fill(dec.lm_head.scale.begin(), dec.lm_head.scale.end(), -std::numeric_limits<float>::infinity());
        std::vector<float> enc_row(4 * 16, 0.1f);
        dictate::cohere::CohereDecoder::Scratch sc{};
        bool threw = false;
        try {
            (void)dec.decode(enc_row.data(), 4, 4 * dictate::cohere::frame_samples, dictate::Language::en, true, 1, sc);
        } catch (const std::runtime_error &) {
            threw = true;
        }
        check(threw, "all -Inf logits throws std::runtime_error");
    }

    // 3. Single masked -Inf logit alongside finite logits must stay clean (no UB, finite output).
    {
        auto dec = make_nonrepeating_decoder(16, 16, 2, 1, 8, 16, 1, 10, true);
        dec.lm_head.scale[2] = -std::numeric_limits<float>::infinity();
        std::vector<float> enc_row(4 * 16, 0.1f);
        dictate::cohere::CohereDecoder::Scratch sc{};
        const auto words =
            dec.decode(enc_row.data(), 4, 4 * dictate::cohere::frame_samples, dictate::Language::en, true, 1, sc);
        for (const auto &w : words) {
            check(std::isfinite(w.confidence) && std::isfinite(w.margin),
                  "single -Inf masked logit preserves finite metrics");
        }
    }

    // 4. Non-finite final_norm also fails loudly without UB.
    {
        auto dec = make_nonrepeating_decoder(16, 16, 2, 1, 8, 16, 1, 16, true);
        dec.final_norm[0] = std::numeric_limits<float>::quiet_NaN();
        std::vector<float> enc_row(4 * 16, 0.1f);
        dictate::cohere::CohereDecoder::Scratch sc{};
        bool threw = false;
        try {
            (void)dec.decode(enc_row.data(), 4, 4 * dictate::cohere::frame_samples, dictate::Language::en, true, 1, sc);
        } catch (const std::runtime_error &) {
            threw = true;
        }
        check(threw, "NaN in final_norm throws std::runtime_error");
    }

    // 5. Extreme finite encoder magnitudes (1e30f) must not cause ASan/UBSan violations.
    {
        auto dec = make_nonrepeating_decoder(16, 16, 2, 1, 8, 16, 1, 16, true);
        std::vector<float> enc_row(4 * 16, 1e30f);
        dictate::cohere::CohereDecoder::Scratch sc{};
        try {
            const auto words =
                dec.decode(enc_row.data(), 4, 4 * dictate::cohere::frame_samples, dictate::Language::en, true, 1, sc);
            for (const auto &w : words) {
                check(std::isfinite(w.confidence) && std::isfinite(w.margin),
                      "extreme finite encoder input yields finite word metrics");
            }
        } catch (const std::runtime_error &) {
            // Loud non-finite rejection is also acceptable.
        }
    }
}

void test_fp16_handoff_transpose_parity_and_nan_guard() {
    constexpr uint16_t kFp16QuietNaN = 0x7E00u;
    constexpr uint16_t kFp16PosInf = 0x7C00u;
    constexpr uint16_t kFp16NegInf = 0xFC00u;

    // Test both 8x8-aligned full 2.0B ANE geometry (1280 x 112 with padded 128 IOSurface stride)
    // and unaligned scalar tail geometries (channels in {1, 7, 13}, valid_t in {1, 7, 9, 29, 32, 73, 111, 112}).
    struct ShapeCase {
        size_t channels;
        size_t valid_t;
        size_t stride;
    };
    const std::array<ShapeCase, 7> shapes = {{
        {1280, 112, 128},
        {1280, 73, 128},
        {1280, 32, 32},
        {1280, 29, 64},
        {13, 19, 24},
        {7, 9, 16},
        {1, 1, 4},
    }};

    for (const auto &sh : shapes) {
        // Fill entire planar buffer (including [valid_t..stride) alignment padding) with quiet-NaN poison.
        std::vector<uint16_t> planar_bits(sh.channels * sh.stride, kFp16QuietNaN);
        for (size_t c = 0; c < sh.channels; ++c) {
            for (size_t t = 0; t < sh.valid_t; ++t) {
                const float v = float(int((c * 31 + t * 17) % 512) - 256) * 0.03125f;
                const float16_t h = static_cast<float16_t>(v);
                std::memcpy(&planar_bits[c * sh.stride + t], &h, sizeof(uint16_t));
            }
        }
        const auto *src_f16 = reinterpret_cast<const float16_t *>(planar_bits.data());

        std::vector<float> ref_f32(sh.valid_t * sh.channels, -999.f);
        const bool ref_ok =
            dictate::ane_io::transpose_planar_f16_to_row_checked(src_f16, sh.stride, sh.channels, sh.valid_t, ref_f32.data());
        check(ref_ok, "reference FP32 planar->row transpose succeeds on finite active window with NaN stride pad");

        dictate::cohere::ScratchVec<float16_t> handoff_f16(sh.valid_t * sh.channels);
        const bool f16_ok = dictate::detail::transpose_planar_f16_to_row_f16_checked(
            src_f16, sh.stride, sh.channels, sh.valid_t, handoff_f16.data());
        check(f16_ok, "FP16 planar->row transpose succeeds without reading [valid_t..stride) NaN padding");

        std::vector<float> widened_f32(sh.valid_t * sh.channels, -888.f);
        dictate::ane_io::f16_to_f32(handoff_f16.data(), widened_f32.data(), widened_f32.size());
        check(std::memcmp(ref_f32.data(), widened_f32.data(), ref_f32.size() * sizeof(float)) == 0,
              "FP16 handoff + f16_to_f32 matches FP32 transpose 0-ULP bit-for-bit");

        // Inject NaN, +Inf, and -Inf at (0,0) (8x8 tile) and (channels-1, valid_t-1) (tail): all must fail closed.
        for (const uint16_t poison : {kFp16QuietNaN, kFp16PosInf, kFp16NegInf}) {
            for (const auto [pc, pt] : {std::pair<size_t, size_t>{0, 0},
                                        std::pair<size_t, size_t>{sh.channels - 1, sh.valid_t - 1}}) {
                const uint16_t saved = planar_bits[pc * sh.stride + pt];
                planar_bits[pc * sh.stride + pt] = poison;
                const bool accepted = dictate::detail::transpose_planar_f16_to_row_f16_checked(
                    src_f16, sh.stride, sh.channels, sh.valid_t, handoff_f16.data());
                planar_bits[pc * sh.stride + pt] = saved;
                check(!accepted, "FP16 planar->row transpose rejects NaN/+-Inf inside active [0..valid_t) window");
            }
        }
    }
}

void test_e5rt_fast_stamp_and_fingerprint() {
    namespace e5rt = dictate::cohere::e5rt;
    const fs::path root = fs::temp_directory_path() / ("cohere_sanitizer_e5rt_" + std::to_string(::getpid()));
    std::error_code ec;
    fs::remove_all(root, ec);
    fs::create_directories(root / "bundle" / "encoder_s0.mlmodelc" / "weights", ec);
    {
        std::ofstream f(root / "bundle" / "encoder_s0.mlmodelc" / "model.mil", std::ios::binary);
        f << "mil_payload";
    }
    {
        std::ofstream f(root / "bundle" / "encoder_s0.mlmodelc" / "weights" / "weight.bin", std::ios::binary);
        const std::string w(2048, 'w');
        f.write(w.data(), std::streamsize(w.size()));
    }

    const std::vector<fs::path> stages = {root / "bundle" / "encoder_s0.mlmodelc"};
    const std::string fp = e5rt::stage_cache_fingerprint(stages, "24C69", "t112", "0123456789abcdef0123456789abcdef");
    check(dictate::starts_with(fp, "v2;os=24C69;k=1;fn=t112;bin=0123456789abcdef0123456789abcdef;s=bundle/encoder_s0.mlmodelc|"),
          "stage_cache_fingerprint formats canonical v2 prefix without ostringstream");
    check(e5rt::required_cold_e5_storage_bytes(stages) == 2048ULL + e5rt::kColdCompileHeadroomBytes,
          "required_cold_e5_storage_bytes computes exact O(K) max weight size + headroom");
    check(e5rt::required_cold_e5_storage_bytes({}) == e5rt::kDefaultStageWeightBytes + e5rt::kColdCompileHeadroomBytes,
          "required_cold_e5_storage_bytes falls back to default stage size when empty");

    // Multi-chunk (> 1024 B) warm stamp verification: exact match, size mismatch, and 1-byte tail mismatch.
    std::string long_fp(2600, 'a');
    for (size_t i = 0; i < long_fp.size(); ++i)
        long_fp[i] = char('a' + (i % 26));
    const fs::path stamp = e5rt::warm_stamp_path(root, long_fp);
    e5rt::write_warm_stamp(stamp, long_fp);
    check(e5rt::has_warm_stamp(stamp, long_fp), "has_warm_stamp matches multi-chunk >1024 B fingerprint");
    check(!e5rt::has_warm_stamp(stamp, std::string_view(long_fp).substr(0, long_fp.size() - 1)),
          "has_warm_stamp rejects size mismatch via fstat fast gate");
    std::string tail_corrupt = long_fp;
    tail_corrupt.back() ^= 0x01;
    check(!e5rt::has_warm_stamp(stamp, tail_corrupt),
          "has_warm_stamp rejects 1-byte mismatch in final >1024 B chunk");
    check(!e5rt::has_warm_stamp(root, long_fp), "has_warm_stamp rejects directory path");

    // has_complete_e5_sub_bundle completeness & 1-stat analytics.mil fast-reject checks:
    const fs::path sb = root / "sub_bundle";
    fs::create_directories(sb / "main" / "main_ane", ec);
    {
        std::ofstream e5f(sb / "H15.e5", std::ios::binary);
        e5f << "compiled_e5_descriptor";
    }
    check(!e5rt::has_complete_e5_sub_bundle(sb),
          "has_complete_e5_sub_bundle rejects main_ane directory missing model.anehash");
    {
        std::ofstream ah(sb / "main" / "main_ane" / "model.anehash", std::ios::binary);
        ah << "0123456789abcdef";
    }
    check(e5rt::has_complete_e5_sub_bundle(sb),
          "has_complete_e5_sub_bundle accepts complete H15.e5 + main/main_ane/model.anehash sub-bundle");
    {
        std::ofstream top_an(sb / "analytics.mil", std::ios::binary);
        top_an << "incomplete";
    }
    check(!e5rt::has_complete_e5_sub_bundle(sb),
          "has_complete_e5_sub_bundle fast-rejects top-level analytics.mil");
    fs::remove(sb / "analytics.mil", ec);
    {
        std::ofstream nested_an(sb / "main" / "analytics.mil", std::ios::binary);
        nested_an << "incomplete";
    }
    check(!e5rt::has_complete_e5_sub_bundle(sb),
          "has_complete_e5_sub_bundle rejects nested main/analytics.mil");

    fs::remove_all(root, ec);
}

} // namespace

int main() try {
    test_max_gen_saturation_and_scratch_reuse();
    test_empty_audio_and_edge_lengths();
    test_extreme_dims_gqa_and_validation();
    test_non_finite_logits_and_extreme_inputs();
    test_fp16_handoff_transpose_parity_and_nan_guard();
    test_e5rt_fast_stamp_and_fingerprint();
    return 0;
} catch (const std::exception &e) {
    std::cerr << "cohere-sanitizer-test FAILED: " << e.what() << std::endl;
    return 1;
}
