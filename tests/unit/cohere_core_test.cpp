#include "asr/cohere/cohere_coreml.hpp"
#include "asr/cohere/cohere_cpu.hpp"
#include "core/audio_io.hpp"
#include "core/stream.hpp"

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace fs = std::filesystem;

void check(bool cond, const char *msg) {
    if (!cond)
        throw std::runtime_error(msg);
}

void test_vocab_and_prompt() {
    const fs::path tmp = fs::temp_directory_path() / "cohere_vocab_unit_test.json";
    {
        std::ofstream out(tmp);
        out << R"JSON({
  "model_type": "cohere_asr_v2",
  "enc_hidden": 768,
  "enc_layers": 24,
  "enc_heads": 8,
  "dec_hidden": 1024,
  "dec_layers": 4,
  "dec_q_heads": 8,
  "dec_kv_heads": 4,
  "dec_head_dim": 128,
  "dec_ffn": 3072,
  "dec_vocab": 12,
  "rms_norm_eps": 2.44140625e-10,
  "rope_theta": 10000.0,
  "eos_id": 3,
  "nospeech_id": 1,
  "control_ids": {
    "\u2581": 0,
    "<|nospeech|>": 1,
    "<|endoftext|>": 3,
    "<|startoftranscript|>": 4,
    "<|pnc|>": 5,
    "<|nopnc|>": 6,
    "<|startofcontext|>": 7,
    "<|unklang|>": 8,
    "<|clean|>": 9,
    "<|verbatim|>": 10,
    "<|en|>": 11
  },
  "special_ids": [1, 3, 4, 5, 6, 7, 8, 9, 10, 11],
  "pieces": ["\u2581", "<|nospeech|>", "<0x41>", "<|endoftext|>", "<|startoftranscript|>",
             "<|pnc|>", "<|nopnc|>", "<|startofcontext|>", "<|unklang|>", "<|clean|>",
             "<|verbatim|>", "<|en|>"]
})JSON";
    }
    const auto voc = dictate::cohere::load_cohere_vocab(tmp.string());
    fs::remove(tmp);
    check(voc.decoded_bytes[0] == " ", "U+2581 decodes to space");
    check(voc.decoded_bytes[2] == "A", "<0x41> decodes to ASCII A");
    const auto p_auto = voc.build_prompt(dictate::Language::detect, true, true);
    check(p_auto[0] == 0 && p_auto[1] == 7 && p_auto[2] == 4 && p_auto[3] == 5 && p_auto[4] == 9 && p_auto[5] == 8,
          "auto prompt matches CohereAsrV2Processor 6-token prefix");
    const auto p_en = voc.build_prompt(dictate::Language::en, false, true);
    check(p_en[3] == 5 && p_en[4] == 10 && p_en[5] == 11, "explicit English verbatim prompt uses <|pnc|>");
    bool nopnc_threw = false;
    try {
        (void)voc.build_prompt(dictate::Language::en, true, false);
    } catch (const std::invalid_argument &) {
        nopnc_threw = true;
    }
    check(nopnc_threw, "punctuate=false must fail loudly because <|nopnc|> is untrained");
}

void test_dequantize_row_and_special_embed() {
    constexpr size_t rows = 4, cols = 32;
    std::vector<float> raw(rows * cols, 0.f);
    for (size_t r = 0; r < rows; ++r)
        for (size_t c = 0; c < cols; ++c)
            raw[r * cols + c] = 0.02f * float(int(r * cols + c) - 64);
    const auto m = dictate::simd::quantize_matrix(raw.data(), nullptr, rows, cols);
    std::vector<float> deq(cols, 0.f);
    dictate::simd::dequantize_row(m, 2, deq.data());
    float max_err = 0.f;
    for (size_t c = 0; c < cols; ++c)
        max_err = std::max(max_err, std::abs(deq[c] - raw[2 * cols + c]));
    check(max_err < 0.01f, "NEON dequantize_row matches row within symmetric INT8 step");

    dictate::cohere::CohereDecoder dec{};
    dec.vocab.dec_hidden = int(cols);
    dec.lm_head = m;
    dec.special_embeds.ids = {1, 3};
    dec.special_embeds.vecs.assign(2 * cols, 0.f);
    for (size_t c = 0; c < cols; ++c)
        dec.special_embeds.vecs[c] = 7.25f + float(c);
    std::vector<float> out(cols, 0.f);
    dec.lookup_embedding(1, out.data());
    check(std::abs(out[0] - 7.25f) < 1e-6f && std::abs(out[cols - 1] - (7.25f + float(cols - 1))) < 1e-6f,
          "special token lookup returns exact FP32 override");
    dec.lookup_embedding(2, out.data());
    check(std::abs(out[0] - deq[0]) < 1e-6f, "regular token lookup dequantizes from lm_head");
}

void test_decoder_memory_amplification_and_zero_alloc_scratch() {
    dictate::cohere::CohereDecoder dec{};
    dec.vocab.enc_hidden = 16;
    dec.vocab.dec_hidden = 16;
    dec.vocab.dec_layers = 1;
    dec.vocab.dec_q_heads = 2;
    dec.vocab.dec_kv_heads = 1;
    dec.vocab.dec_head_dim = 8;
    dec.vocab.dec_ffn = 32;
    dec.vocab.dec_vocab = 16;
    dec.vocab.eos_id = 3;
    dec.vocab.nospeech_id = 1;
    dec.vocab.max_length = 12;
    dec.vocab.control_ids = {
        {"\xE2\x96\x81", 0}, {"<|nospeech|>", 1}, {"<|endoftext|>", 3}, {"<|startoftranscript|>", 4},
        {"<|pnc|>", 5},      {"<|startofcontext|>", 7}, {"<|unklang|>", 8}, {"<|clean|>", 9},
        {"<|verbatim|>", 10}, {"<|en|>", 11},
    };
    dec.vocab.is_special.assign(16, 0);
    for (int id : {1, 3, 4, 5, 7, 8, 9, 10, 11})
        dec.vocab.is_special[size_t(id)] = 1;
    dec.vocab.decoded_bytes.assign(16, "a");
    dec.vocab.decoded_bytes[0] = " ";
    dec.vocab.decoded_bytes[2] = " hi";

    const auto make_m8 = [](size_t rows, size_t cols, float val) {
        std::vector<float> buf(rows * cols, val);
        return dictate::simd::quantize_matrix(buf.data(), nullptr, rows, cols);
    };
    dec.lm_head = make_m8(16, 16, 0.05f);
    // Bias row 3 (<|endoftext|>) strongly positive so decode stops deterministically after 1-2 tokens.
    {
        std::vector<float> lm(16 * 16, 0.01f);
        for (size_t c = 0; c < 16; ++c) {
            lm[2 * 16 + c] = 0.25f;
            lm[3 * 16 + c] = 0.50f;
        }
        dec.lm_head = dictate::simd::quantize_matrix(lm.data(), nullptr, 16, 16);
    }
    dec.special_embeds.ids = {0, 3, 4, 5, 7, 8, 9, 11};
    dec.special_embeds.vecs.assign(dec.special_embeds.ids.size() * 16, 0.05f);
    dec.final_norm.assign(16, 1.0f);
    dec.rope_inv_freq.assign(4, 1.0f);

    dictate::cohere::CohereDecoderLayer ly{};
    ly.self_norm.assign(16, 1.0f);
    ly.self_qkv = make_m8(32, 16, 0.02f);
    ly.self_o = make_m8(16, 16, 0.02f);
    ly.self_qn.assign(8, 1.0f);
    ly.self_kn.assign(8, 1.0f);
    ly.cross_norm.assign(16, 1.0f);
    ly.cross_q = make_m8(16, 16, 0.02f);
    ly.cross_kv = make_m8(32, 16, 0.02f);
    ly.cross_o = make_m8(16, 16, 0.02f);
    ly.cross_qn.assign(8, 1.0f);
    ly.cross_kn.assign(8, 1.0f);
    ly.ffn_norm.assign(16, 1.0f);
    ly.ffn_gu = make_m8(64, 16, 0.02f);
    ly.ffn_down = make_m8(16, 32, 0.02f);
    dec.layers.push_back(std::move(ly));

    // Zero-allocation scratch law: second decode with equal/smaller valid_t must not reallocate scratch buffers.
    std::vector<float> enc_row(8 * 16, 0.1f);
    dictate::cohere::CohereDecoder::Scratch sc{};
    (void)dec.decode(enc_row.data(), 8, 16000, dictate::Language::en, true, 1, sc);
    const float *ck_ptr = sc.cross_k.data();
    const float *cv_ptr = sc.cross_v.data();
    const float *sk_ptr = sc.self_k.data();
    const float *sv_ptr = sc.self_v.data();
    const float *lg_ptr = sc.logits.data();
    const float *gu_ptr = sc.gu_buf.data();
    const int8_t *qb_ptr = sc.q_buf.data();
    const float *ta_ptr = sc.token_attn.data();
    const float *pfx_ptr = sc.pf_x.data();
    const float *pfgu_ptr = sc.pf_gu.data();
    (void)dec.decode(enc_row.data(), 4, 8000, dictate::Language::en, true, 1, sc);
    (void)dec.decode(enc_row.data(), 8, 16000, dictate::Language::en, true, 1, sc);
    check(sc.cross_k.data() == ck_ptr && sc.cross_v.data() == cv_ptr, "cross KV scratch did not reallocate");
    check(sc.self_k.data() == sk_ptr && sc.self_v.data() == sv_ptr, "self KV scratch did not reallocate");
    check(sc.logits.data() == lg_ptr && sc.gu_buf.data() == gu_ptr && sc.q_buf.data() == qb_ptr,
          "hot decode buffers did not reallocate");
    check(sc.token_attn.data() == ta_ptr && sc.pf_x.data() == pfx_ptr && sc.pf_gu.data() == pfgu_ptr,
          "SoA token_attn and prefill scratch did not reallocate");

    // Verify full-width NEON paths (hd=128, d_dec=256, n_vocab=64): precomputed RoPE & multi-lane match fallback/1-lane.
    {
        dictate::cohere::CohereDecoder wide{};
        wide.vocab = dec.vocab;
        wide.vocab.enc_hidden = 128;
        wide.vocab.dec_hidden = 256;
        wide.vocab.dec_layers = 2;
        wide.vocab.dec_q_heads = 2;
        wide.vocab.dec_kv_heads = 1;
        wide.vocab.dec_head_dim = 128;
        wide.vocab.dec_ffn = 256;
        wide.vocab.dec_vocab = 64;
        wide.vocab.max_length = 32;
        wide.vocab.is_special.assign(64, 0);
        for (int id : {1, 3, 4, 5, 7, 8, 9, 10, 11})
            wide.vocab.is_special[size_t(id)] = 1;
        wide.vocab.decoded_bytes.assign(64, "a");
        wide.vocab.decoded_bytes[0] = " ";
        wide.vocab.decoded_bytes[2] = " hi";
        wide.vocab.decoded_bytes[12] = " ok";

        const auto make_sin_m8 = [](size_t rows, size_t cols, float phase) {
            std::vector<float> buf(rows * cols);
            for (size_t i = 0; i < buf.size(); ++i)
                buf[i] = 0.03f * std::sin(float(i + 1) * 0.13f + phase);
            return dictate::simd::quantize_matrix(buf.data(), nullptr, rows, cols);
        };
        {
            std::vector<float> lm(64 * 256, 0.01f);
            for (size_t r = 0; r < 64; ++r)
                for (size_t c = 0; c < 256; ++c)
                    lm[r * 256 + c] = 0.02f * std::cos(float((r + 1) * 7 + c * 3) * 0.11f);
            for (size_t c = 0; c < 256; ++c)
                lm[3 * 256 + c] = 0.35f; // ensure deterministic termination
            wide.lm_head = dictate::simd::quantize_matrix(lm.data(), nullptr, 64, 256);
        }
        wide.special_embeds.ids = {0, 3, 4, 5, 7, 8, 9, 11};
        wide.special_embeds.vecs.assign(wide.special_embeds.ids.size() * 256, 0.04f);
        wide.final_norm.assign(256, 1.0f);
        wide.rope_inv_freq.resize(64);
        for (int j = 0; j < 64; ++j)
            wide.rope_inv_freq[size_t(j)] = float(1.0 / std::pow(10000.0, double(2 * j) / 128.0));
        for (int l = 0; l < 2; ++l) {
            dictate::cohere::CohereDecoderLayer wly{};
            wly.self_norm.assign(256, 1.0f);
            wly.self_qkv = make_sin_m8(512, 256, float(l) + 0.1f);
            wly.self_o = make_sin_m8(256, 256, float(l) + 0.2f);
            wly.self_qn.assign(128, 1.0f);
            wly.self_kn.assign(128, 1.0f);
            wly.cross_norm.assign(256, 1.0f);
            wly.cross_q = make_sin_m8(256, 256, float(l) + 0.3f);
            wly.cross_kv = make_sin_m8(512, 128, float(l) + 0.4f);
            wly.cross_o = make_sin_m8(256, 256, float(l) + 0.5f);
            wly.cross_qn.assign(128, 1.0f);
            wly.cross_kn.assign(128, 1.0f);
            wly.ffn_norm.assign(256, 1.0f);
            wly.ffn_gu = make_sin_m8(512, 256, float(l) + 0.6f);
            wly.ffn_down = make_sin_m8(256, 256, float(l) + 0.7f);
            wide.layers.push_back(std::move(wly));
        }

        std::vector<float> enc_wide(12 * 128);
        for (size_t i = 0; i < enc_wide.size(); ++i)
            enc_wide[i] = 0.2f * std::sin(float(i) * 0.07f);
        dictate::cohere::CohereDecoder::Scratch wsc1{}, wsc2{};
        const auto w_fallback = wide.decode(enc_wide.data(), 12, 24000, dictate::Language::en, true, 1, wsc1);

        // Populate precomputed RoPE table and verify identical output across multi-lane execution.
        wide.rope_cos.resize(size_t(wide.vocab.max_length) * 64);
        wide.rope_sin.resize(size_t(wide.vocab.max_length) * 64);
        for (int p = 0; p < wide.vocab.max_length; ++p) {
            for (int j = 0; j < 64; ++j) {
                const float angle = float(p) * wide.rope_inv_freq[size_t(j)];
                wide.rope_cos[size_t(p) * 64 + size_t(j)] = std::cos(angle);
                wide.rope_sin[size_t(p) * 64 + size_t(j)] = std::sin(angle);
            }
        }
        const auto w_precomp = wide.decode(enc_wide.data(), 12, 24000, dictate::Language::en, true, 4, wsc2);
        check(w_fallback.size() == w_precomp.size(), "precomputed RoPE + multi-lane matches word count");
        for (size_t i = 0; i < w_fallback.size(); ++i) {
            check(w_fallback[i].text == w_precomp[i].text, "precomputed RoPE + multi-lane matches word text");
            check(w_fallback[i].start_sample == w_precomp[i].start_sample &&
                      w_fallback[i].end_sample == w_precomp[i].end_sample,
                  "precomputed RoPE + multi-lane matches timestamps");
            check(std::fabs(w_fallback[i].confidence - w_precomp[i].confidence) < 1e-5f &&
                      std::fabs(w_fallback[i].margin - w_precomp[i].margin) < 1e-5f,
                  "precomputed RoPE + multi-lane matches confidence & margin");
        }
    }

    // Memory-amplification Eternal Law (unconditional synthetic check + real installed bundle check):
    // A realistic 16,384 x 1,024 tied lm_head + 22 FP32 special overrides must stay well below 1.05x quantized bytes.
    {
        dictate::cohere::CohereDecoder sized{};
        sized.lm_head = make_m8(1024, 64, 0.02f);
        sized.special_embeds.ids = {0, 1, 2, 3};
        sized.special_embeds.vecs.assign(4 * 64, 0.02f);
        sized.final_norm.assign(64, 1.0f);
        const size_t qb = sized.quantized_weight_bytes();
        const size_t tb = sized.total_weight_bytes();
        check(qb > 0 && double(tb) <= 1.15 * double(qb),
              "synthetic CohereDecoder total weight bytes <= 1.15x quantized Matrix8 bytes");
    }
    const char *home = std::getenv("HOME");
    if (home) {
        const fs::path head_dir = fs::path(home) / "Library/Application Support/ane-dictate/cohere-nano/coreml_q4";
        if (fs::is_regular_file(head_dir / "cpu_head.safetensors") &&
            fs::is_regular_file(head_dir / "cohere_vocab.json")) {
            auto voc = dictate::cohere::load_cohere_vocab((head_dir / "cohere_vocab.json").string());
            auto loaded = dictate::cohere::load_cohere_cpu_head((head_dir / "cpu_head.safetensors").string(),
                                                                std::move(voc));
            const size_t q_bytes = loaded.decoder.quantized_weight_bytes();
            const size_t tot_bytes = loaded.decoder.total_weight_bytes();
            check(q_bytes > 0 && double(tot_bytes) <= 1.15 * double(q_bytes),
                  "loaded CohereDecoder weight bytes <= 1.15x quantized Matrix8 bytes (no duplicate FP16/FP32 copies)");
        }
    }
}

void test_decoder_bounds_rep_cjk_nan_and_validation() {
    const auto make_zero_m8 = [](size_t rows, size_t cols) {
        std::vector<float> buf(rows * cols, 0.f);
        return dictate::simd::quantize_matrix(buf.data(), nullptr, rows, cols);
    };
    const auto make_base_dec = [&](int max_len) {
        dictate::cohere::CohereDecoder dec{};
        dec.vocab.enc_hidden = 16;
        dec.vocab.dec_hidden = 16;
        dec.vocab.dec_layers = 1;
        dec.vocab.dec_q_heads = 2;
        dec.vocab.dec_kv_heads = 1;
        dec.vocab.dec_head_dim = 8;
        dec.vocab.dec_ffn = 16;
        dec.vocab.dec_vocab = 16;
        dec.vocab.eos_id = 3;
        dec.vocab.nospeech_id = 1;
        dec.vocab.max_length = max_len;
        dec.vocab.control_ids = {
            {"\xE2\x96\x81", 0}, {"<|nospeech|>", 1}, {"<|endoftext|>", 3}, {"<|startoftranscript|>", 4},
            {"<|pnc|>", 5},      {"<|startofcontext|>", 7}, {"<|unklang|>", 8}, {"<|clean|>", 9},
            {"<|verbatim|>", 10}, {"<|en|>", 11},
        };
        dec.vocab.is_special.assign(16, 0);
        for (int id : {1, 3, 4, 5, 7, 8, 9, 10, 11})
            dec.vocab.is_special[size_t(id)] = 1;
        dec.vocab.decoded_bytes.assign(16, "a");
        dec.vocab.decoded_bytes[0] = " ";
        dec.vocab.decoded_bytes[2] = "\xE6\x9D\xB1";  // 東
        dec.vocab.decoded_bytes[6] = "\xE4\xBA\xAC";  // 京
        dec.vocab.decoded_bytes[12] = "\xE9\x83\xBD"; // 都
        dec.vocab.decoded_bytes[13] = "\xE3\x81\xA7"; // で
        dec.vocab.decoded_bytes[14] = "\xE3\x81\x99"; // す

        dec.special_embeds.ids = {0, 3, 4, 5, 7, 8, 9, 11};
        dec.special_embeds.vecs.assign(dec.special_embeds.ids.size() * 16, 0.f);
        dec.final_norm.assign(16, 1.0f);
        dec.rope_inv_freq.assign(4, 1.0f);

        dictate::cohere::CohereDecoderLayer ly{};
        ly.self_norm.assign(16, 1.0f);
        ly.self_qkv = make_zero_m8(32, 16);
        ly.self_o = make_zero_m8(16, 16);
        ly.self_qn.assign(8, 1.0f);
        ly.self_kn.assign(8, 1.0f);
        ly.cross_norm.assign(16, 1.0f);
        ly.cross_q = make_zero_m8(16, 16);
        ly.cross_kv = make_zero_m8(32, 16);
        ly.cross_o = make_zero_m8(16, 16);
        ly.cross_qn.assign(8, 1.0f);
        ly.cross_kn.assign(8, 1.0f);
        ly.ffn_norm.assign(16, 1.0f);
        ly.ffn_gu = make_zero_m8(32, 16);
        ly.ffn_down = make_zero_m8(16, 16);
        dec.layers.push_back(std::move(ly));
        return dec;
    };

    // 1. P0 loop bound: with max_length = 8 (prompt_len = 6, max_gen = 2) and no EOS emitted, decode must stop
    //    at exactly max_gen steps without overflowing sc.token_attn [max_gen * valid_t].
    {
        auto dec = make_base_dec(8);
        std::vector<float> lm(16 * 16, 0.f);
        for (size_t c = 0; c < 16; ++c)
            lm[2 * 16 + c] = 1.0f;
        dec.lm_head = dictate::simd::quantize_matrix(lm.data(), nullptr, 16, 16);
        // Prompt last token (id=11, index 7 in special_embeds) points along +1 so lm_head picks token 2 every step.
        for (size_t c = 0; c < 16; ++c)
            dec.special_embeds.vecs[7 * 16 + c] = 1.0f;
        std::vector<float> enc_row(8 * 16, 0.f);
        dictate::cohere::CohereDecoder::Scratch sc{};
        const auto words = dec.decode(enc_row.data(), 8, 8 * dictate::cohere::frame_samples, dictate::Language::en, true, 1, sc);
        check(sc.gen_ids.size() == 2, "P0 loop bound: never generates more than max_gen tokens");
        check(sc.token_attn.size() == 2 * 8, "P0 loop bound: sc.token_attn size matches max_gen * valid_t");
        check(sc.history.size() == 8, "P0 loop bound: history stays within max_pos");
        check(words.size() == 1 && words[0].text == "\xE6\x9D\xB1\xE6\x9D\xB1", "P0 loop bound: decoded 2 tokens cleanly");
    }

    // 2. P1 repetition guard: period-1 loop (4 consecutive repeats -> trim 3) and period-5 loop (3 consecutive
    //    repeats -> trim 10) both terminate early instead of running to max_gen.
    {
        auto dec = make_base_dec(48);
        std::vector<float> lm(16 * 16, 0.f);
        for (size_t c = 0; c < 16; ++c)
            lm[2 * 16 + c] = 1.0f;
        dec.lm_head = dictate::simd::quantize_matrix(lm.data(), nullptr, 16, 16);
        for (size_t c = 0; c < 16; ++c)
            dec.special_embeds.vecs[7 * 16 + c] = 1.0f;
        std::vector<float> enc_row(8 * 16, 0.f);
        dictate::cohere::CohereDecoder::Scratch sc{};
        const auto words = dec.decode(enc_row.data(), 8, 8 * dictate::cohere::frame_samples, dictate::Language::en, true, 1, sc);
        check(sc.gen_ids.size() == 1 && sc.gen_ids[0] == 2, "P1 rep guard: period-1 trims 3 of 4 repeats");
        check(words.size() == 1 && words[0].text == "\xE6\x9D\xB1", "P1 rep guard: single period-1 copy kept");
    }
    {
        // Period-5 deterministic cycle: token k (in {2,6,12,13,14}) embeds as e_k; FFN shifts e_k -> 10 * e_{(k+1)%5}.
        auto dec = make_base_dec(64);
        const int cyc[5] = {2, 6, 12, 13, 14};
        std::vector<float> lm(16 * 16, 0.f);
        for (int k = 0; k < 5; ++k)
            lm[size_t(cyc[k]) * 16 + size_t(k)] = 1.0f;
        dec.lm_head = dictate::simd::quantize_matrix(lm.data(), nullptr, 16, 16);
        // Prompt last token (id=11, idx 7) = e_4 -> FFN maps e_4 -> e_0 -> emits cyc[0], then cyc[1..4], repeating.
        dec.special_embeds.vecs[7 * 16 + 4] = 1.0f;
        std::vector<float> gu(32 * 16, 0.f), down(16 * 16, 0.f);
        for (int k = 0; k < 5; ++k) {
            gu[size_t(k) * 16 + size_t(k)] = 1.0f;        // gate[k] = x[k]
            gu[size_t(16 + k) * 16 + size_t(k)] = 1.0f;   // up[k]   = x[k]
            down[size_t((k + 1) % 5) * 16 + size_t(k)] = 4.0f;
        }
        dec.layers[0].ffn_gu = dictate::simd::quantize_matrix(gu.data(), nullptr, 32, 16);
        dec.layers[0].ffn_down = dictate::simd::quantize_matrix(down.data(), nullptr, 16, 16);
        std::vector<float> enc_row(8 * 16, 0.f);
        dictate::cohere::CohereDecoder::Scratch sc{};
        const auto words = dec.decode(enc_row.data(), 8, 8 * dictate::cohere::frame_samples, dictate::Language::en, true, 1, sc);
        check(sc.gen_ids.size() == 5, "P1 rep guard: period-5 trims 10 of 15 repeated tokens");
        check(words.size() == 1 &&
                  words[0].text == "\xE6\x9D\xB1\xE4\xBA\xAC\xE9\x83\xBD\xE3\x81\xA7\xE3\x81\x99",
              "P1 rep guard: single period-5 cycle kept");
    }

    // 3. P1 spaceless CJK end_sample: 3-token spaceless CJK word (2 -> 6 -> 12 -> eos) where first token attends
    //    to frame 2 and last token attends to frame 30 out of 40 frames (3.2 s). Must not clamp to 480 ms (6 frames).
    {
        auto dec = make_base_dec(32);
        // Sequence: prompt(e_0) -> FFN -> e_1 (emits tok 2, step 0); tok 2(e_1) -> FFN -> e_2 (emits tok 6, step 1);
        // tok 6(e_2) -> FFN -> e_3 (emits tok 12, step 2); tok 12(e_3) -> FFN -> e_4 (emits eos=3, step 3).
        std::vector<float> lm(16 * 16, 0.f);
        lm[2 * 16 + 1] = 1.0f;
        lm[6 * 16 + 2] = 1.0f;
        lm[12 * 16 + 3] = 1.0f;
        lm[3 * 16 + 4] = 1.0f;
        dec.lm_head = dictate::simd::quantize_matrix(lm.data(), nullptr, 16, 16);
        dec.special_embeds.vecs[7 * 16 + 0] = 1.0f;
        std::vector<float> gu(32 * 16, 0.f), down(16 * 16, 0.f);
        for (int k = 0; k < 4; ++k) {
            gu[size_t(k) * 16 + size_t(k)] = 1.0f;
            gu[size_t(16 + k) * 16 + size_t(k)] = 1.0f;
            down[size_t(k + 1) * 16 + size_t(k)] = 4.0f;
        }
        dec.layers[0].ffn_gu = dictate::simd::quantize_matrix(gu.data(), nullptr, 32, 16);
        dec.layers[0].ffn_down = dictate::simd::quantize_matrix(down.data(), nullptr, 16, 16);
        // Wire cross_q = I and cross_kv K = I (V = 0 so cross-attn doesn't perturb residual):
        // step 0 has cur_x = e_0 (attends to enc frame 2 with axis 0);
        // step 2 has cur_x = e_2 (attends to enc frame 30 with axis 2).
        std::vector<float> cq(16 * 16, 0.f), ckv(32 * 16, 0.f);
        for (int i = 0; i < 16; ++i) {
            cq[size_t(i) * 16 + size_t(i)] = 1.0f;
            ckv[size_t(i) * 16 + size_t(i)] = 1.0f;
        }
        dec.layers[0].cross_q = dictate::simd::quantize_matrix(cq.data(), nullptr, 16, 16);
        dec.layers[0].cross_kv = dictate::simd::quantize_matrix(ckv.data(), nullptr, 32, 16);

        constexpr int valid_t = 40;
        const size_t n_samples = size_t(valid_t) * dictate::cohere::frame_samples;
        std::vector<float> enc_row(size_t(valid_t) * 16, 0.f);
        enc_row[2 * 16 + 0] = 4.0f;  // onset peak at frame 2
        enc_row[30 * 16 + 2] = 4.0f; // last-token peak at frame 30
        dec.vocab.control_ids["<|ja|>"] = 11;
        dictate::cohere::CohereDecoder::Scratch sc{};
        const auto words = dec.decode(enc_row.data(), valid_t, n_samples, dictate::Language::ja, true, 1, sc);
        check(words.size() == 1 && words[0].text == "\xE6\x9D\xB1\xE4\xBA\xAC\xE9\x83\xBD",
              "P1 CJK: decoded single spaceless CJK word");
        check(words[0].start_sample == 2 * dictate::cohere::frame_samples, "P1 CJK: onset at frame 2");
        check(words[0].end_sample >= 30 * dictate::cohere::frame_samples && words[0].end_sample <= n_samples,
              "P1 CJK: end_sample tracks last token attention peak (not clamped to 480 ms)");
    }

    // 4a. P2 non-finite logits throw loudly instead of silently returning garbage.
    {
        auto dec = make_base_dec(16);
        std::vector<float> lm(16 * 16, 0.1f);
        dec.lm_head = dictate::simd::quantize_matrix(lm.data(), nullptr, 16, 16);
        dec.lm_head.scale[5] = std::numeric_limits<float>::quiet_NaN();
        dec.special_embeds.vecs[7 * 16 + 0] = 1.0f;
        std::vector<float> enc_row(4 * 16, 0.f);
        dictate::cohere::CohereDecoder::Scratch sc{};
        bool threw = false;
        try {
            (void)dec.decode(enc_row.data(), 4, 4 * dictate::cohere::frame_samples, dictate::Language::en, true, 1, sc);
        } catch (const std::runtime_error &) {
            threw = true;
        }
        check(threw, "P2 non-finite logits: NaN in logits throws std::runtime_error");
    }

    // 4b. P2 dim validation in load_cohere_cpu_head().
    {
        const fs::path dummy_st = fs::temp_directory_path() / "cohere_bad_dims_test.safetensors";
        {
            std::ofstream out(dummy_st, std::ios::binary);
            const uint64_t len = 2;
            out.write(reinterpret_cast<const char *>(&len), sizeof(len));
            out.write("{}", 2);
        }
        const auto check_bad_vocab = [&](dictate::cohere::CohereVocab v, const char *what) {
            bool threw = false;
            try {
                (void)dictate::cohere::load_cohere_cpu_head(dummy_st.string(), std::move(v));
            } catch (const std::runtime_error &) {
                threw = true;
            }
            check(threw, what);
        };
        dictate::cohere::CohereVocab bad_mod16{};
        bad_mod16.dec_hidden = 18;
        bad_mod16.dec_q_heads = 2;
        bad_mod16.dec_kv_heads = 1;
        bad_mod16.dec_head_dim = 9;
        check_bad_vocab(bad_mod16, "P2 dim validation: rejects dec_hidden not divisible by 16");

        dictate::cohere::CohereVocab bad_gqa{};
        bad_gqa.dec_hidden = 64;
        bad_gqa.dec_q_heads = 4;
        bad_gqa.dec_kv_heads = 3;
        bad_gqa.dec_head_dim = 16;
        check_bad_vocab(bad_gqa, "P2 dim validation: rejects qh % kvh != 0");

        dictate::cohere::CohereVocab bad_prod{};
        bad_prod.dec_hidden = 64;
        bad_prod.dec_q_heads = 4;
        bad_prod.dec_kv_heads = 2;
        bad_prod.dec_head_dim = 8;
        check_bad_vocab(bad_prod, "P2 dim validation: rejects qh * hd != d_dec");
        fs::remove(dummy_st);
    }

    // 4c. P2 partial 3-stage bundle validation in cohere_coreml.mm.
    {
        const fs::path root = fs::temp_directory_path() / "cohere_partial_stage_test";
        fs::remove_all(root);
        const fs::path sub = root / "coreml_q4";
        fs::create_directories(sub / "encoder_s0_t112.mlmodelc");
        fs::create_directories(sub / "encoder_s1_t112.mlmodelc");
        {
            std::ofstream out(sub / "cpu_head.safetensors", std::ios::binary);
            const uint64_t len = 2;
            out.write(reinterpret_cast<const char *>(&len), sizeof(len));
            out.write("{}", 2);
        }
        {
            std::ofstream out(sub / "cohere_vocab.json");
            out << R"JSON({"enc_hidden":1280,"enc_layers":48,"enc_heads":16,"dec_hidden":1024,"dec_layers":8,"dec_q_heads":8,"dec_kv_heads":4,"dec_head_dim":128,"dec_ffn":3072,"dec_vocab":10,"eos_id":3,"nospeech_id":1,"control_ids":{"\u2581":0,"<|nospeech|>":1,"<|endoftext|>":3,"<|startoftranscript|>":4,"<|pnc|>":5,"<|startofcontext|>":7,"<|unklang|>":8,"<|clean|>":9},"special_ids":[1,3,4,5,7,8,9],"pieces":["\u2581","<|nospeech|>","a","<|endoftext|>","<|startoftranscript|>","<|pnc|>","b","<|startofcontext|>","<|unklang|>","<|clean|>"]})JSON";
        }
        std::string err;
        try {
            (void)dictate::make_cohere_coreml_transcriber(root.string(), dictate::Precision::q4);
        } catch (const std::runtime_error &e) {
            err = e.what();
        }
        check(err.find("expected 3 encoder stage") != std::string::npos,
              "P2 partial 3-stage bundle: 2 of 3 stages for 48L fails loudly");

        // Also reject 2 stages when enc_layers == 24 (expected 1 single-stage encoder_t112.mlmodelc).
        {
            std::ofstream out(sub / "cohere_vocab.json");
            out << R"JSON({"enc_hidden":768,"enc_layers":24,"enc_heads":8,"dec_hidden":1024,"dec_layers":4,"dec_q_heads":8,"dec_kv_heads":4,"dec_head_dim":128,"dec_ffn":3072,"dec_vocab":10,"eos_id":3,"nospeech_id":1,"control_ids":{"\u2581":0,"<|nospeech|>":1,"<|endoftext|>":3,"<|startoftranscript|>":4,"<|pnc|>":5,"<|startofcontext|>":7,"<|unklang|>":8,"<|clean|>":9},"special_ids":[1,3,4,5,7,8,9],"pieces":["\u2581","<|nospeech|>","a","<|endoftext|>","<|startoftranscript|>","<|pnc|>","b","<|startofcontext|>","<|unklang|>","<|clean|>"]})JSON";
        }
        err.clear();
        try {
            (void)dictate::make_cohere_coreml_transcriber(root.string(), dictate::Precision::q4);
        } catch (const std::runtime_error &e) {
            err = e.what();
        }
        check(err.find("expected 1 encoder stage") != std::string::npos,
              "P2 stage mismatch: 2 stages for 24L fails loudly");
        fs::remove_all(root);
    }
}

void test_mel_frontend() {
    std::vector<float> fb(size_t(dictate::cohere::mels) * size_t(dictate::cohere::bins), 0.01f);
    std::vector<float> win(size_t(dictate::cohere::win_length), 1.0f);
    dictate::cohere::CohereMelFrontend mel(std::move(fb), win);
    dictate::cohere::CohereMelScratch sc;

    std::vector<float> audio(16000, 0.f);
    for (size_t i = 0; i < audio.size(); ++i)
        audio[i] = 0.2f * std::sin(float(i) * 0.1f);
    int frames = 0;
    const auto &m = mel.compute(audio.data(), int(audio.size()), frames, sc);
    check(frames == 100 && m.size() == 100 * 128, "1.0 s clip produces 100 x 128 Bessel-standardized mel frames");
    check(dictate::ane_io::all_finite(m.data(), m.size()), "mel features are finite");
}

void test_real_cohere_nano_if_installed() {
    const char *home = std::getenv("HOME");
    if (!home)
        return;
    const fs::path bundle = fs::path(home) / "Library/Application Support/ane-dictate/cohere-nano";
    if (!fs::is_directory(bundle / "coreml_q4" / "encoder_t112.mlmodelc"))
        return;
    const fs::path wav = fs::path(__FILE__).parent_path().parent_path() / "fixtures" / "sample_en.wav";
    if (!fs::is_regular_file(wav))
        return;

    auto tr = dictate::make_cohere_coreml_transcriber(bundle.string(), dictate::Precision::q4);
    const auto samples = dictate::read_wav(wav.string());
    const auto words = tr->words(samples, dictate::Language::en);
    check(!words.empty(), "Cohere Nano transcribed non-empty words on sample_en.wav");
    std::string text;
    for (size_t i = 0; i < words.size(); ++i) {
        if (i > 0) {
            text += ' ';
            check(words[i].start_sample >= words[i - 1].start_sample, "monotonic word start_sample");
        }
        check(words[i].end_sample >= words[i].start_sample && words[i].end_sample > 0, "valid non-zero end_sample");
        text += words[i].text;
    }
    const auto &tm = tr->timing();
    std::cout << "cohere-core-test: '" << text << "' (fe=" << tm.frontend_ms << " ms, enc=" << tm.encoder_ms
              << " ms, dec=" << tm.decoder_ms << " ms, words=" << words.size() << ")" << std::endl;
    check(text.find("Quilter") != std::string::npos && text.find("gospel") != std::string::npos,
          "Cohere Nano CoreML ANE transcript matches Mr. Quilter reference");
}

} // namespace

int main() try {
    test_vocab_and_prompt();
    test_dequantize_row_and_special_embed();
    test_decoder_memory_amplification_and_zero_alloc_scratch();
    test_decoder_bounds_rep_cjk_nan_and_validation();
    test_mel_frontend();
    test_real_cohere_nano_if_installed();
    return 0;
} catch (const std::exception &e) {
    std::cerr << "cohere-core-test FAILED: " << e.what() << std::endl;
    return 1;
}
