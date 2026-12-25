#include "asr/coreml_backend.hpp"
#include "asr/cohere/cohere_cpu.hpp"
#include "asr/cohere/cohere_internal.hpp"
#include "asr/cohere/cohere_kernels.hpp"
#include "asr/cohere/e5rt_cache.hpp"
#include "asr/long_audio.hpp"
#include "core/audio_io.hpp"
#include "core/stream.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <sys/time.h>
#include <thread>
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
    check(voc.raw_pieces.empty(), "transient raw_pieces arena freed after load_cohere_vocab validation");
    check(voc.decoded_bytes.size() == 12 && voc.decoded_bytes.arena_bytes() > 0, "decoded_bytes packed into flat arena");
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

    // Verify RFC 8259 surrogate-pair decoding and rejection of lone surrogates / unescaped control chars.
    {
        std::ofstream out(tmp);
        out << R"JSON({
  "model_type": "cohere_asr_v2",
  "enc_hidden": 768, "enc_layers": 24, "enc_heads": 8,
  "dec_hidden": 1024, "dec_layers": 4, "dec_q_heads": 8, "dec_kv_heads": 4,
  "dec_head_dim": 128, "dec_ffn": 3072, "dec_vocab": 12,
  "eos_id": 3, "nospeech_id": 1,
  "control_ids": {
    "\u2581": 0, "<|nospeech|>": 1, "<|endoftext|>": 3, "<|startoftranscript|>": 4,
    "<|pnc|>": 5, "<|nopnc|>": 6, "<|startofcontext|>": 7, "<|unklang|>": 8,
    "<|clean|>": 9, "<|verbatim|>": 10, "<|en|>": 11
  },
  "special_ids": [1, 3, 4, 5, 6, 7, 8, 9, 10, 11],
  "pieces": ["\u2581", "<|nospeech|>", "\uD83D\uDE80", "<|endoftext|>", "<|startoftranscript|>",
             "<|pnc|>", "<|nopnc|>", "<|startofcontext|>", "<|unklang|>", "<|clean|>",
             "<|verbatim|>", "<|en|>"]
})JSON";
    }
    const auto voc_emoji = dictate::cohere::load_cohere_vocab(tmp.string());
    check(voc_emoji.decoded_bytes[2] == "\xF0\x9F\x9A\x80", "vocab JSON decodes valid UTF-16 surrogate pair");

    for (const std::string &bad_json : {
             std::string(R"({"model_type":"\uD83D"})"),
             std::string(R"({"model_type":"\uD83D\u0041"})"),
             std::string(R"({"model_type":"\uDE80"})"),
             std::string("{\"model_type\":\"bad\x01\"}"),
         }) {
        {
            std::ofstream out(tmp, std::ios::binary);
            out.write(bad_json.data(), std::streamsize(bad_json.size()));
        }
        bool threw = false;
        try {
            (void)dictate::cohere::load_cohere_vocab(tmp.string());
        } catch (const std::runtime_error &) {
            threw = true;
        }
        check(threw, "vocab JSON rejects malformed UTF-16 surrogate or unescaped control char");
    }
    fs::remove(tmp);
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
    std::fill_n(dec.special_embeds.vecs.data() + 1 * 16, 16, 0.50f); // id=3 matches lm_head row 3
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
    const float16_t *ck_ptr = sc.cross_k.data();
    const float16_t *cv_ptr = sc.cross_v.data();
    const float *cs_ptr = sc.cross_scores.data();
    const float16_t *sk_ptr = sc.self_k.data();
    const float16_t *sv_ptr = sc.self_v.data();
    const float *lg_ptr = sc.logits.data();
    const float *ac_ptr = sc.attn_cat.data();
    const int8_t *qb_ptr = sc.q_buf.data();
    const float *ta_ptr = sc.token_attn.data();
    const float *pfx_ptr = sc.pf_x.data();
    const float *pfgu_ptr = sc.pf_gu.data();
    const size_t cap_after_first = sc.capacity_bytes();
    (void)dec.decode(enc_row.data(), 4, 8000, dictate::Language::en, true, 1, sc);
    (void)dec.decode(enc_row.data(), 8, 16000, dictate::Language::en, true, 1, sc);
    check(sc.cross_k.data() == ck_ptr && sc.cross_v.data() == cv_ptr && sc.cross_scores.data() == cs_ptr,
          "cross KV and parallel score scratch did not reallocate");
    check(sc.self_k.data() == sk_ptr && sc.self_v.data() == sv_ptr, "self KV scratch did not reallocate");
    check(sc.logits.data() == lg_ptr && sc.attn_cat.data() == ac_ptr && sc.q_buf.data() == qb_ptr,
          "hot decode buffers did not reallocate");
    check(sc.token_attn.data() == ta_ptr && sc.pf_x.data() == pfx_ptr && sc.pf_gu.data() == pfgu_ptr,
          "SoA token_attn and prefill scratch did not reallocate");
    check(sc.capacity_bytes() == cap_after_first, "zero total scratch capacity growth across repeated decodes");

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
        std::fill_n(wide.special_embeds.vecs.data() + 1 * 256, 256, 0.35f); // id=3 matches lm_head row 3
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
        const fs::path cohere_root = fs::path(home) / "Library/Application Support/ane-dictate/cohere";
        const fs::path head_dir = cohere_root / "coreml_q4";
        if (fs::is_regular_file(head_dir / "cpu_head.safetensors") &&
            fs::is_regular_file(head_dir / "cohere_vocab.json")) {
            auto voc = dictate::cohere::load_cohere_vocab((head_dir / "cohere_vocab.json").string());
            auto loaded = dictate::cohere::load_cohere_cpu_head((head_dir / "cpu_head.safetensors").string(),
                                                                std::move(voc));
            const size_t q_bytes = loaded.decoder.quantized_weight_bytes();
            const size_t tot_bytes = loaded.decoder.total_weight_bytes();
            const size_t heap_dec = loaded.decoder.heap_weight_bytes();
            const size_t heap_sub = loaded.sub.heap_weight_bytes();
            check(q_bytes > 0 && double(tot_bytes) <= 1.15 * double(q_bytes),
                  "loaded CohereDecoder weight bytes <= 1.15x quantized Matrix8 bytes (no duplicate FP16/FP32 copies)");
            check(loaded.mapped_file != nullptr && loaded.decoder.lm_head.is_mapped_weights(),
                  "v2 cpu_head.safetensors keeps INT8 weights zero-copy mmap'd");
            check(heap_dec < 2u * 1024u * 1024u,
                  "v2 CohereDecoder dirty heap weights stay < 2 MiB (zero-copy mmap)");
            check(loaded.sub.out_w.empty() && loaded.sub.out_weights_f16() != nullptr &&
                      heap_sub < 1024u * 1024u,
                  "v2 CohereSubsampling keeps sub.out.w native FP16 (no 12-20 MiB dirty F32 copy)");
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
        const auto words = dec.decode(enc_row.data(), 8, 8 * dictate::cohere::frame_samples, dictate::Language::en, false, 1, sc);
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
        // Prompt last token (id=11, idx 7) = e_5 (disjoint from cyc) -> FFN maps e_5 -> e_0 -> emits cyc[0..4].
        dec.special_embeds.vecs[7 * 16 + 5] = 1.0f;
        std::vector<float> gu(32 * 16, 0.f), down(16 * 16, 0.f);
        for (int k = 0; k < 5; ++k) {
            gu[size_t(k) * 16 + size_t(k)] = 1.0f;        // gate[k] = x[k]
            gu[size_t(16 + k) * 16 + size_t(k)] = 1.0f;   // up[k]   = x[k]
            down[size_t((k + 1) % 5) * 16 + size_t(k)] = 4.0f;
        }
        gu[5 * 16 + 5] = 1.0f;
        gu[21 * 16 + 5] = 1.0f;
        down[0 * 16 + 5] = 4.0f;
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
        dec.special_embeds.vecs[1 * 16 + 4] = 1.0f; // id=3 (EOS) matches lm_head row 3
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

    // 3b. Trailing punctuation attention must NOT drag final-word end_sample into trailing silence:
    //     word token (step 0, "done") attends to frame 6; trailing "." token (step 1) attends to frame 35 of 40.
    //     end_sample must anchor to step 0 (frame 6 + 2 = 8), not frame 35 + 2 = 37.
    {
        auto dec = make_base_dec(32);
        dec.vocab.decoded_bytes[2] = "done";
        dec.vocab.decoded_bytes[6] = ".";
        std::vector<float> lm(16 * 16, 0.f);
        lm[2 * 16 + 1] = 1.0f; // step 0 -> "done"
        lm[6 * 16 + 2] = 1.0f; // step 1 -> "."
        lm[3 * 16 + 3] = 1.0f; // step 2 -> eos
        dec.lm_head = dictate::simd::quantize_matrix(lm.data(), nullptr, 16, 16);
        dec.special_embeds.vecs[1 * 16 + 3] = 1.0f;
        dec.special_embeds.vecs[7 * 16 + 0] = 1.0f;
        std::vector<float> gu(32 * 16, 0.f), down(16 * 16, 0.f);
        for (int k = 0; k < 3; ++k) {
            gu[size_t(k) * 16 + size_t(k)] = 1.0f;
            gu[size_t(16 + k) * 16 + size_t(k)] = 1.0f;
            down[size_t(k + 1) * 16 + size_t(k)] = 4.0f;
        }
        dec.layers[0].ffn_gu = dictate::simd::quantize_matrix(gu.data(), nullptr, 32, 16);
        dec.layers[0].ffn_down = dictate::simd::quantize_matrix(down.data(), nullptr, 16, 16);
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
        enc_row[6 * 16 + 0] = 4.0f;  // step 0 ("done") attends to frame 6
        enc_row[35 * 16 + 1] = 4.0f; // step 1 (".") attends to frame 35 (trailing silence)
        dictate::cohere::CohereDecoder::Scratch sc{};
        const auto words = dec.decode(enc_row.data(), valid_t, n_samples, dictate::Language::en, true, 1, sc);
        check(words.size() == 1 && words[0].text == "done.", "trailing punct: decoded 'done.'");
        check(words[0].start_sample == 6 * dictate::cohere::frame_samples, "trailing punct: onset at frame 6");
        check(words[0].end_sample == 8 * dictate::cohere::frame_samples,
              "trailing punct: end_sample ignores '.' cross-attention drift into trailing silence");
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
            (void)dictate::make_coreml_transcriber(root.string(), dictate::Precision::q4);
        } catch (const std::runtime_error &e) {
            err = e.what();
        }
        check(err.find("invalid encoder stage count 2 for 48 layers") != std::string::npos,
              "P2 partial 3-stage bundle: 2 of 3 stages for 48L fails loudly");

        // Also reject 2 stages when enc_layers == 24 (expected 1 single-stage encoder_t112.mlmodelc).
        {
            std::ofstream out(sub / "cohere_vocab.json");
            out << R"JSON({"enc_hidden":768,"enc_layers":24,"enc_heads":8,"dec_hidden":1024,"dec_layers":4,"dec_q_heads":8,"dec_kv_heads":4,"dec_head_dim":128,"dec_ffn":3072,"dec_vocab":10,"eos_id":3,"nospeech_id":1,"control_ids":{"\u2581":0,"<|nospeech|>":1,"<|endoftext|>":3,"<|startoftranscript|>":4,"<|pnc|>":5,"<|startofcontext|>":7,"<|unklang|>":8,"<|clean|>":9},"special_ids":[1,3,4,5,7,8,9],"pieces":["\u2581","<|nospeech|>","a","<|endoftext|>","<|startoftranscript|>","<|pnc|>","b","<|startofcontext|>","<|unklang|>","<|clean|>"]})JSON";
        }
        err.clear();
        try {
            (void)dictate::make_coreml_transcriber(root.string(), dictate::Precision::q4);
        } catch (const std::runtime_error &e) {
            err = e.what();
        }
        check(err.find("invalid encoder stage count 2 for 24 layers") != std::string::npos,
              "P2 stage mismatch: 2 stages for 24L fails loudly");

        // Reordered JSON where "pieces" precedes "enc_hidden"/"enc_layers" still falls back cleanly from
        // peek_cohere_encoder_dims() to load_cohere_vocab() and enforces stage count identically.
        {
            std::ofstream out(sub / "cohere_vocab.json");
            out << R"JSON({"pieces":["▁","<|nospeech|>","a","<|endoftext|>","<|startoftranscript|>","<|pnc|>","b","<|startofcontext|>","<|unklang|>","<|clean|>"],"enc_hidden":1280,"enc_layers":48,"enc_heads":16,"dec_hidden":1024,"dec_layers":8,"dec_q_heads":8,"dec_kv_heads":4,"dec_head_dim":128,"dec_ffn":3072,"dec_vocab":10,"eos_id":3,"nospeech_id":1,"control_ids":{"▁":0,"<|nospeech|>":1,"<|endoftext|>":3,"<|startoftranscript|>":4,"<|pnc|>":5,"<|startofcontext|>":7,"<|unklang|>":8,"<|clean|>":9},"special_ids":[1,3,4,5,7,8,9]})JSON";
        }
        err.clear();
        try {
            (void)dictate::make_coreml_transcriber(root.string(), dictate::Precision::q4);
        } catch (const std::runtime_error &e) {
            err = e.what();
        }
        check(err.find("invalid encoder stage count 2 for 48 layers") != std::string::npos,
              "reordered cohere_vocab.json falls back cleanly and rejects partial stages");
        fs::remove_all(root);
    }
}

void test_mel_frontend() {
    std::vector<float> fb(size_t(dictate::cohere::mels) * size_t(dictate::cohere::bins), 0.01f);
    std::vector<float> win(size_t(dictate::cohere::win_length), 1.0f);
    dictate::cohere::CohereMelFrontend mel(std::move(fb), win);
    dictate::cohere::CohereMelScratch sc;

    std::vector<float> audio(40000, 0.f); // 2.5 s -> 250 frames (exercises parallel STFT >= 160)
    for (size_t i = 0; i < audio.size(); ++i)
        audio[i] = 0.2f * std::sin(float(i) * 0.1f) + 0.05f * std::cos(float(i) * 0.037f);
    int frames = 0;
    const auto &m = mel.compute(audio.data(), 16000, frames, sc);
    check(frames == 100 && m.size() == 100 * 128, "1.0 s clip produces 100 x 128 Bessel-standardized mel frames");
    check(dictate::ane_io::all_finite(m.data(), m.size()), "mel features are finite");

    // Verify incremental prefix caching + parallel STFT matches fresh non-cached compute closely.
    const auto &m_inc = mel.compute(audio.data(), int(audio.size()), frames, sc);
    check(frames == 250 && m_inc.size() == 250 * 128, "2.5 s clip produces 250 x 128 mel frames");
    dictate::cohere::CohereMelScratch fresh_sc;
    int fresh_frames = 0;
    const auto &m_fresh = mel.compute(audio.data(), int(audio.size()), fresh_frames, fresh_sc);
    check(fresh_frames == frames && m_fresh.size() == m_inc.size(), "incremental mel matches fresh frame count");
    float max_diff = 0.f;
    for (size_t i = 0; i < m_inc.size(); ++i)
        max_diff = std::max(max_diff, std::fabs(m_inc[i] - m_fresh[i]));
    check(max_diff < 1e-5f, "incremental cached mel matches fresh mel within 1e-5");
    check(max_diff == 0.f, "incremental cached mel is bit-identical to fresh mel");

    // Sparse [lo4, hi4) CohereMelFrontend must match dense compute_log_mel_512(..., nullptr) 0-ULP bit-for-bit,
    // and reject negative filterbank weights loudly.
    {
        std::vector<float> sparse_fb(size_t(dictate::cohere::mels) * size_t(dictate::cohere::bins), 0.f);
        for (int m_idx = 0; m_idx < dictate::cohere::mels; ++m_idx) {
            const int center = 1 + (m_idx * 2) % (dictate::cohere::bins - 2);
            sparse_fb[size_t(m_idx) * size_t(dictate::cohere::bins) + size_t(center - 1)] = 0.25f;
            sparse_fb[size_t(m_idx) * size_t(dictate::cohere::bins) + size_t(center)] = 0.5f;
            sparse_fb[size_t(m_idx) * size_t(dictate::cohere::bins) + size_t(center + 1)] = 0.25f;
        }
        sparse_fb[127 * size_t(dictate::cohere::bins) + size_t(dictate::cohere::bins - 1)] = 0.125f; // Nyquist nonzero
        dictate::cohere::CohereMelFrontend sparse_mel(sparse_fb, win);
        dictate::cohere::CohereMelScratch sc_sparse, sc_dense;
        int f_sp = 0;
        const auto &m_sp = sparse_mel.compute(audio.data(), int(audio.size()), f_sp, sc_sparse);
        constexpr dictate::dsp::MelSpec spec{dictate::cohere::preemphasis, dictate::cohere::log_guard,
                                             dictate::cohere::norm_eps,    dictate::dsp::PadMode::zero,
                                             true,                         2 * dictate::cohere::hop,
                                             "non-finite"};
        const dictate::dsp::FftSetup512 fft;
        const auto &m_dn = dictate::dsp::compute_log_mel_512(
            audio.data(), int(audio.size()), f_sp, sparse_mel.filterbank().data(), sparse_mel.hann512().data(), spec,
            sc_dense, fft.setup, 1, nullptr, nullptr);
        check(m_sp.size() == m_dn.size() && std::memcmp(m_sp.data(), m_dn.data(), m_sp.size() * sizeof(float)) == 0,
              "sparse mel filterbank matches dense compute_log_mel_512 0-ULP bit-for-bit");

        // Mixed packed (<=48-bin) + unpacked (>48-bin) + all-zero mel bands match dense 0-ULP across multi-lane STFT.
        std::vector<float> mixed_fb = sparse_fb;
        for (int k = 8; k < 92; ++k)
            mixed_fb[3 * size_t(dictate::cohere::bins) + size_t(k)] = 0.03125f; // 84-bin wide band (> max_packed_bins)
        std::fill_n(mixed_fb.data() + 7 * size_t(dictate::cohere::bins), size_t(dictate::cohere::bins), 0.f);
        const auto mixed_spans = dictate::dsp::compute_mel_band_spans(mixed_fb.data(), true);
        check(mixed_spans[0].packed == 1 && mixed_spans[3].packed == 0 && mixed_spans[7].packed == 1,
              "MelBandSpan classifies narrow, wide (>48), and zero bands accurately");
        dictate::cohere::CohereMelScratch sc_mix_sp, sc_mix_dn;
        const auto &m_mix_sp = dictate::dsp::compute_log_mel_512(
            audio.data(), int(audio.size()), f_sp, mixed_fb.data(), sparse_mel.hann512().data(), spec,
            sc_mix_sp, fft.setup, 4, nullptr, mixed_spans.data());
        const auto &m_mix_dn = dictate::dsp::compute_log_mel_512(
            audio.data(), int(audio.size()), f_sp, mixed_fb.data(), sparse_mel.hann512().data(), spec,
            sc_mix_dn, fft.setup, 1, nullptr, nullptr);
        check(m_mix_sp.size() == m_mix_dn.size() &&
                  std::memcmp(m_mix_sp.data(), m_mix_dn.data(), m_mix_sp.size() * sizeof(float)) == 0,
              "mixed packed+wide multi-lane mel filterbank matches dense single-lane 0-ULP bit-for-bit");

        sparse_fb[10] = -0.01f;
        bool threw_neg = false;
        try {
            (void)dictate::cohere::CohereMelFrontend(sparse_fb, win);
        } catch (const std::invalid_argument &) {
            threw_neg = true;
        }
        check(threw_neg, "CohereMelFrontend rejects negative filterbank weight loudly");
    }
}

void test_fast_neon_silu_accuracy() {
    constexpr size_t n = 20003; // non-multiple of 16 to test NEON 16-wide, 4-wide, and scalar tail
    std::vector<float> xs(n);
    for (size_t i = 0; i < n; ++i)
        xs[i] = -100.f + 200.f * float(i) / float(n - 1);
    std::vector<float> got = xs;
    dictate::cohere::silu_fast_inplace(got.data(), got.size());
    float max_abs = 0.f;
    for (size_t i = 0; i < n; ++i) {
        const double xd = double(xs[i]);
        const float exact = float(xd / (1.0 + std::exp(-xd)));
        max_abs = std::max(max_abs, std::fabs(got[i] - exact));
    }
    check(max_abs < 1e-5f, "fast NEON SiLU max abs error < 1e-5 across [-100, +100]");

    std::vector<float> edge = {-1e38f, -88.f, -87.f, -20.f, 0.f, 20.f, 88.f, 1e38f,
                               std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
                               std::numeric_limits<float>::quiet_NaN()};
    dictate::cohere::silu_fast_inplace(edge.data(), edge.size());
    check(edge[0] == 0.f && edge[1] == 0.f, "fast NEON SiLU clamps extreme negative inputs cleanly to 0");
    check(edge[4] == 0.f, "fast NEON SiLU(0) == 0");
    check(std::fabs(edge[5] - 20.f) < 1e-5f && edge[7] == 1e38f, "fast NEON SiLU preserves large positive x");
    check(std::isinf(edge[8]) && edge[8] > 0.f, "fast NEON SiLU(+Inf) == +Inf");
    check(edge[9] == 0.f, "fast NEON SiLU(-Inf) == 0");
    check(std::isnan(edge[10]), "fast NEON SiLU propagates NaN without silent fallback");
}

void test_subsampling_fused_neon_and_fp16_out_parity() {
    using namespace dictate::cohere;
    constexpr int enc_h = 32;
    CohereSubsampling sub{};
    sub.enc_hidden = enc_h;
    sub.c0_wb.resize(size_t(sub_channels) * 10);
    sub.dw1_w.resize(size_t(sub_channels) * 9);
    sub.dw1_b.resize(size_t(sub_channels));
    sub.pw1_w.resize(size_t(sub_channels) * size_t(sub_channels));
    sub.pw1_b.resize(size_t(sub_channels));
    sub.dw2_w.resize(size_t(sub_channels) * 9);
    sub.dw2_b.resize(size_t(sub_channels));
    sub.pw2_w.resize(size_t(sub_channels) * size_t(sub_channels));
    sub.pw2_b.resize(size_t(sub_channels));
    sub.out_b.resize(size_t(enc_h));

    auto fill_sin = [](std::vector<float> &v, float scale, float phase) {
        for (size_t i = 0; i < v.size(); ++i)
            v[i] = scale * std::sin(float(i + 1) * 0.031f + phase);
    };
    fill_sin(sub.c0_wb, 0.08f, 0.1f);
    fill_sin(sub.dw1_w, 0.09f, 0.2f);
    fill_sin(sub.dw1_b, 0.05f, 0.3f);
    fill_sin(sub.pw1_w, 0.03f, 0.4f);
    fill_sin(sub.pw1_b, 0.04f, 0.5f);
    fill_sin(sub.dw2_w, 0.09f, 0.6f);
    fill_sin(sub.dw2_b, 0.05f, 0.7f);
    fill_sin(sub.pw2_w, 0.03f, 0.8f);
    fill_sin(sub.pw2_b, 0.04f, 0.9f);
    fill_sin(sub.out_b, 0.1f, 1.0f);

    std::vector<float> out_w_f32(size_t(enc_h) * size_t(sub_channels * sub_freq));
    fill_sin(out_w_f32, 0.02f, 1.1f);
    sub.out_w_f16.resize(out_w_f32.size());
    check(dictate::ane_io::to_f16(out_w_f32.data(), sub.out_w_f16.data(), out_w_f32.size()), "sub.out.w fits FP16");
    // Round-trip reference out_w through FP16 so we compare exact arithmetic against the FP16 weights.
    dictate::ane_io::f16_to_f32(sub.out_w_f16.data(), out_w_f32.data(), out_w_f32.size());

    auto scalar_ref = [&](const std::vector<float> &mel, int frames, int &ref_t) {
        const auto silu_d = [](double x) -> float { return float(x / (1.0 + std::exp(-x))); };
        const int h1 = (frames + 1) / 2, w1 = mels / 2;
        const int h2 = (h1 + 1) / 2, w2 = w1 / 2;
        const int h3 = (h2 + 1) / 2, w3 = w2 / 2;
        std::vector<float> x1(size_t(sub_channels) * size_t(h1) * size_t(w1), 0.f);
        for (int c = 0; c < sub_channels; ++c) {
            const float *k = sub.c0_wb.data() + size_t(c) * 10;
            for (int oh = 0; oh < h1; ++oh) {
                for (int ow = 0; ow < w1; ++ow) {
                    double acc = double(k[9]);
                    for (int kh = 0; kh < 3; ++kh) {
                        const int ih = oh * 2 - 1 + kh;
                        if (ih < 0 || ih >= frames)
                            continue;
                        for (int kw = 0; kw < 3; ++kw) {
                            const int iw = ow * 2 - 1 + kw;
                            if (iw >= 0 && iw < mels)
                                acc += double(mel[size_t(ih) * size_t(mels) + size_t(iw)]) * double(k[kh * 3 + kw]);
                        }
                    }
                    x1[(size_t(c) * size_t(h1) + size_t(oh)) * size_t(w1) + size_t(ow)] = silu_d(acc);
                }
            }
        }
        auto run_dw = [](const std::vector<float> &in, int hi, int wi, const std::vector<float> &w,
                         const std::vector<float> &b) {
            const int ho = (hi + 1) / 2, wo = (wi + 1) / 2;
            std::vector<float> out(size_t(sub_channels) * size_t(ho) * size_t(wo), 0.f);
            for (int c = 0; c < sub_channels; ++c) {
                const float *k = w.data() + size_t(c) * 9;
                for (int oh = 0; oh < ho; ++oh) {
                    for (int ow = 0; ow < wo; ++ow) {
                        double acc = double(b[size_t(c)]);
                        for (int kh = 0; kh < 3; ++kh) {
                            const int ih = oh * 2 - 1 + kh;
                            if (ih < 0 || ih >= hi)
                                continue;
                            for (int kw = 0; kw < 3; ++kw) {
                                const int iw = ow * 2 - 1 + kw;
                                if (iw >= 0 && iw < wi)
                                    acc += double(in[(size_t(c) * size_t(hi) + size_t(ih)) * size_t(wi) + size_t(iw)]) *
                                           double(k[kh * 3 + kw]);
                            }
                        }
                        out[(size_t(c) * size_t(ho) + size_t(oh)) * size_t(wo) + size_t(ow)] = float(acc);
                    }
                }
            }
            return out;
        };
        auto run_pw_silu = [&](const std::vector<float> &in, int sp, const std::vector<float> &w,
                               const std::vector<float> &b) {
            std::vector<float> out(size_t(sub_channels) * size_t(sp), 0.f);
            for (int oc = 0; oc < sub_channels; ++oc) {
                for (int s = 0; s < sp; ++s) {
                    double acc = double(b[size_t(oc)]);
                    for (int ic = 0; ic < sub_channels; ++ic)
                        acc += double(w[size_t(oc) * size_t(sub_channels) + size_t(ic)]) *
                               double(in[size_t(ic) * size_t(sp) + size_t(s)]);
                    out[size_t(oc) * size_t(sp) + size_t(s)] = silu_d(acc);
                }
            }
            return out;
        };
        const auto x2 = run_dw(x1, h1, w1, sub.dw1_w, sub.dw1_b);
        const auto x3 = run_pw_silu(x2, h2 * w2, sub.pw1_w, sub.pw1_b);
        const auto x5 = run_dw(x3, h2, w2, sub.dw2_w, sub.dw2_b);
        const auto x6 = run_pw_silu(x5, h3 * w3, sub.pw2_w, sub.pw2_b);
        ref_t = h3;
        std::vector<float> planar(size_t(enc_h) * size_t(h3), 0.f);
        for (int r = 0; r < enc_h; ++r) {
            for (int t = 0; t < h3; ++t) {
                double acc = double(sub.out_b[size_t(r)]);
                for (int c = 0; c < sub_channels; ++c) {
                    for (int f = 0; f < w3; ++f) {
                        const float feat_v = x6[(size_t(c) * size_t(h3) + size_t(t)) * size_t(w3) + size_t(f)];
                        acc += double(out_w_f32[size_t(r) * size_t(sub_channels * sub_freq) + size_t(c * w3 + f)]) *
                               double(feat_v);
                    }
                }
                planar[size_t(r) * size_t(h3) + size_t(t)] = float(acc);
            }
        }
        return planar;
    };

    CohereSubsampling::Scratch sc{};
    dictate::simd::LaneTeam stem_team(4);
    // Test edge small frames (1, 3, 17) AND multi-height-tile frame count (260 -> h2=65, h3=33 > sub_tile_h3=16!).
    for (int frames : {1, 3, 17, 260}) {
        std::vector<float> mel(size_t(frames) * size_t(mels));
        for (size_t i = 0; i < mel.size(); ++i)
            mel[i] = 0.6f * std::sin(float(i + 1) * 0.017f) - 0.2f * std::cos(float(i) * 0.043f);
        int out_t = 0, out_t_par = 0, ref_t = 0;
        const auto got_1l = sub.run(mel.data(), frames, sc, out_t);
        const auto &got = sub.run(mel.data(), frames, sc, out_t_par, &stem_team);
        const auto ref = scalar_ref(mel, frames, ref_t);
        check(out_t == ref_t && out_t_par == ref_t && got.size() == ref.size() && got_1l.size() == ref.size(),
              "fused subsampler output shape matches scalar reference");
        float max_err = 0.f;
        float max_par_err = 0.f;
        for (size_t i = 0; i < got.size(); ++i) {
            max_err = std::max(max_err, std::fabs(got[i] - ref[i]));
            max_par_err = std::max(max_par_err, std::fabs(got[i] - got_1l[i]));
        }
        check(max_err < 1e-4f && max_par_err < 1e-5f,
              "height-tiled LaneTeam + fused NEON SiLU + FP16 out_w subsampler matches scalar & 1-lane references");
    }
}

struct SyntheticTensorSpec {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
};

std::vector<uint8_t> make_f32_tensor_bytes(size_t n, float val) {
    std::vector<float> v(n, val);
    std::vector<uint8_t> b(n * sizeof(float));
    std::memcpy(b.data(), v.data(), b.size());
    return b;
}

std::vector<uint8_t> make_f16_tensor_bytes(size_t n, float val) {
    std::vector<float16_t> v(n, float16_t(val));
    std::vector<uint8_t> b(n * sizeof(float16_t));
    std::memcpy(b.data(), v.data(), b.size());
    return b;
}

std::vector<uint8_t> make_u16_tensor_bytes(const std::vector<uint16_t> &v) {
    std::vector<uint8_t> b(v.size() * sizeof(uint16_t));
    std::memcpy(b.data(), v.data(), b.size());
    return b;
}

void push_f32_tensor(std::vector<SyntheticTensorSpec> &ts, const std::string &name, std::vector<int64_t> sh,
                     float val) {
    size_t n = 1;
    for (auto d : sh)
        n *= size_t(d);
    ts.push_back({name, "F32", std::move(sh), make_f32_tensor_bytes(n, val)});
}

void append_minimal_frontend_tensors(std::vector<SyntheticTensorSpec> &ts, int enc_hidden, bool nan_out_w = false) {
    using namespace dictate::cohere;
    push_f32_tensor(ts, "mel.filters", {mels, bins}, 0.01f);
    push_f32_tensor(ts, "mel.window", {win_length}, 1.0f);
    push_f32_tensor(ts, "sub.conv0.w", {sub_channels, 1, 3, 3}, 0.001f);
    push_f32_tensor(ts, "sub.conv0.b", {sub_channels}, 0.f);
    push_f32_tensor(ts, "sub.dw1.w", {sub_channels, 1, 3, 3}, 0.001f);
    push_f32_tensor(ts, "sub.dw1.b", {sub_channels}, 0.f);
    push_f32_tensor(ts, "sub.pw1.w", {sub_channels, sub_channels}, 0.001f);
    push_f32_tensor(ts, "sub.pw1.b", {sub_channels}, 0.f);
    push_f32_tensor(ts, "sub.dw2.w", {sub_channels, 1, 3, 3}, 0.001f);
    push_f32_tensor(ts, "sub.dw2.b", {sub_channels}, 0.f);
    push_f32_tensor(ts, "sub.pw2.w", {sub_channels, sub_channels}, 0.001f);
    push_f32_tensor(ts, "sub.pw2.b", {sub_channels}, 0.f);
    auto out_w_b = make_f16_tensor_bytes(size_t(enc_hidden) * size_t(sub_channels * sub_freq), 0.001f);
    if (nan_out_w) {
        const uint16_t f16_nan = 0x7E00u;
        std::memcpy(out_w_b.data(), &f16_nan, sizeof(f16_nan));
    }
    ts.push_back({"sub.out.w", "F16", {enc_hidden, sub_channels * sub_freq}, std::move(out_w_b)});
    push_f32_tensor(ts, "sub.out.b", {enc_hidden}, 0.f);
}

void write_synthetic_safetensors(const fs::path &path, const std::vector<SyntheticTensorSpec> &tensors,
                                 size_t extra_hdr_spaces = 0, const char *schema_version = nullptr) {
    std::ostringstream hdr;
    hdr << "{";
    bool first = true;
    if (schema_version != nullptr) {
        hdr << "\"__metadata__\":{\"schema_version\":\"" << schema_version << "\"}";
        first = false;
    }
    size_t off = 0;
    for (const auto &t : tensors) {
        if (!first)
            hdr << ",";
        first = false;
        hdr << "\"" << t.name << "\":{\"dtype\":\"" << t.dtype << "\",\"shape\":[";
        for (size_t d = 0; d < t.shape.size(); ++d) {
            if (d > 0)
                hdr << ",";
            hdr << t.shape[d];
        }
        hdr << "],\"data_offsets\":[" << off << "," << (off + t.bytes.size()) << "]}";
        off += t.bytes.size();
    }
    for (size_t s = 0; s < extra_hdr_spaces; ++s)
        hdr << ' ';
    hdr << "}";
    const std::string hstr = hdr.str();
    const uint64_t hlen = uint64_t(hstr.size());
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char *>(&hlen), sizeof(hlen));
    out.write(hstr.data(), std::streamsize(hstr.size()));
    for (const auto &t : tensors)
        out.write(reinterpret_cast<const char *>(t.bytes.data()), std::streamsize(t.bytes.size()));
}

void test_mmap_v2_alignment_and_corruption() {
    using namespace dictate::cohere;
    auto make_i8_bytes = [](size_t n, int8_t val) {
        return std::vector<uint8_t>(n, uint8_t(val));
    };

    auto make_vocab = []() {
        CohereVocab v{};
        v.enc_hidden = 16;
        v.enc_layers = 1;
        v.enc_heads = 2;
        v.dec_hidden = 16;
        v.dec_layers = 1;
        v.dec_q_heads = 2;
        v.dec_kv_heads = 1;
        v.dec_head_dim = 8;
        v.dec_ffn = 16;
        v.dec_vocab = 16;
        v.eos_id = 3;
        v.nospeech_id = 1;
        v.max_length = 12;
        v.control_ids = {
            {"\xE2\x96\x81", 0}, {"<|nospeech|>", 1}, {"<|endoftext|>", 3}, {"<|startoftranscript|>", 4},
            {"<|pnc|>", 5},      {"<|startofcontext|>", 7}, {"<|unklang|>", 8}, {"<|clean|>", 9},
            {"<|verbatim|>", 10}, {"<|en|>", 11},
        };
        v.is_special.assign(16, 0);
        for (int id : {1, 3, 4, 5, 7, 8, 9, 10, 11})
            v.is_special[size_t(id)] = 1;
        v.decoded_bytes.assign(16, "a");
        v.decoded_bytes[0] = " ";
        v.decoded_bytes[2] = " ok";
        return v;
    };

    auto build_v2_tensors = [&](bool bad_scale, bool nan_out_w) {
        std::vector<SyntheticTensorSpec> ts;
        auto add_f32 = [&](const std::string &name, std::vector<int64_t> sh, float val) {
            push_f32_tensor(ts, name, std::move(sh), val);
        };
        auto add_m8 = [&](const std::string &base, int rows, int cols, int8_t qv, float sv) {
            ts.push_back({base + ".q", "I8", {rows, cols}, make_i8_bytes(size_t(rows) * size_t(cols), qv)});
            ts.push_back({base + ".scale", "F32", {rows}, make_f32_tensor_bytes(size_t(rows), sv)});
        };
        append_minimal_frontend_tensors(ts, 16, nan_out_w);

        // Put a strong positive row 3 (EOS) in lm_head so decode stops immediately after 1 step.
        std::vector<uint8_t> lm_q(16 * 16, uint8_t(int8_t(1)));
        for (size_t c = 0; c < 16; ++c)
            lm_q[3 * 16 + c] = uint8_t(int8_t(100));
        ts.push_back({"dec.lm_head.q", "I8", {16, 16}, std::move(lm_q)});
        ts.push_back({"dec.lm_head.scale", "F32", {16}, make_f32_tensor_bytes(16, bad_scale ? -0.5f : 0.01f)});
        ts.push_back({"dec.embed_special.ids", "U16", {2}, make_u16_tensor_bytes({3, 11})});
        {
            std::vector<float> sp_v(2 * 16, 0.1f);
            std::fill_n(sp_v.data(), 16, 1.0f); // id=3 matches lm_head row 3 (100 * 0.01)
            std::vector<uint8_t> sp_b(sp_v.size() * sizeof(float));
            std::memcpy(sp_b.data(), sp_v.data(), sp_b.size());
            ts.push_back({"dec.embed_special.vecs", "F32", {2, 16}, std::move(sp_b)});
        }
        add_f32("dec.final_norm", {16}, 1.0f);

        add_f32("dec.0.self_norm", {16}, 1.0f);
        add_m8("dec.0.self.qkv", 32, 16, 0, 0.01f);
        add_m8("dec.0.self.o", 16, 16, 0, 0.01f);
        add_f32("dec.0.self.qn", {8}, 1.0f);
        add_f32("dec.0.self.kn", {8}, 1.0f);
        add_f32("dec.0.cross_norm", {16}, 1.0f);
        add_m8("dec.0.cross.q", 16, 16, 0, 0.01f);
        add_m8("dec.0.cross.kv", 32, 16, 0, 0.01f);
        add_m8("dec.0.cross.o", 16, 16, 0, 0.01f);
        add_f32("dec.0.cross.qn", {8}, 1.0f);
        add_f32("dec.0.cross.kn", {8}, 1.0f);
        add_f32("dec.0.ffn_norm", {16}, 1.0f);
        add_m8("dec.0.ffn.gu", 32, 16, 0, 0.01f);
        add_m8("dec.0.ffn.down", 16, 16, 0, 0.01f);
        return ts;
    };

    const fs::path tmp_st = fs::temp_directory_path() / "cohere_mmap_v2_test.safetensors";
    const auto ts = build_v2_tensors(false, false);

    // 1. Test ALL 4 header alignment residues (0, 1, 2, 3 mod 4) under ASan + UBSan!
    bool saw_aligned = false, saw_unaligned = false;
    for (size_t pad = 0; pad < 4; ++pad) {
        write_synthetic_safetensors(tmp_st, ts, pad);
        auto head = load_cohere_cpu_head(tmp_st.string(), make_vocab());
        check(head.mapped_file != nullptr && !head.mapped_file->empty(), "v2 load attaches MappedFile");
        check(head.decoder.lm_head.is_mapped_weights(), "INT8 lm_head stays zero-copy mmap'd for all header alignments");
        check(head.decoder.layers[0].ffn_gu.is_mapped_weights(), "INT8 layer weights stay zero-copy mmap'd");
        check(head.sub.out_w.empty() && head.sub.out_weights_f16() != nullptr, "sub.out.w stays native FP16");
        if (head.decoder.lm_head.scale_ptr != nullptr && head.decoder.lm_head.scale.empty())
            saw_aligned = true;
        else if (head.decoder.lm_head.scale_ptr == nullptr && !head.decoder.lm_head.scale.empty())
            saw_unaligned = true;

        // Run subsampling + decoder directly on mmap'd tensors (exercises NEON loads under ASan/UBSan).
        CohereSubsampling::Scratch sub_sc{};
        std::vector<float> mel_in(8 * size_t(mels), 0.1f);
        int out_t = 0;
        const auto &planar = head.sub.run(mel_in.data(), 8, sub_sc, out_t);
        check(out_t == 1 && planar.size() == 16, "mmap subsampling run succeeds");

        // Move decoder out and destroy CohereCpuHead to verify shared_ptr<const MappedFile> lifetime safety.
        CohereDecoder moved_dec = std::move(head.decoder);
        head = CohereCpuHead{};
        std::vector<float> enc_row(4 * 16, 0.05f);
        CohereDecoder::Scratch dec_sc{};
        (void)moved_dec.decode(enc_row.data(), 4, 4 * frame_samples, dictate::Language::en, true, 2, dec_sc);
        check(moved_dec.mapped_file != nullptr, "moved CohereDecoder keeps MappedFile alive");
    }
    check(saw_aligned && saw_unaligned, "tested both 4B-aligned zero-copy and unaligned-fallback F32 scale paths");

    // 2. Corruption & unmappable file loud failures (zero silent fallbacks).
    const auto expect_load_fail = [&](const fs::path &p, const char *what) {
        bool threw = false;
        try {
            (void)load_cohere_cpu_head(p.string(), make_vocab());
        } catch (const std::runtime_error &) {
            threw = true;
        }
        check(threw, what);
    };
    expect_load_fail(fs::temp_directory_path() / "does_not_exist_cohere_mmap.safetensors",
                     "missing file fails loudly");
    {
        std::ofstream empty_f(tmp_st, std::ios::binary | std::ios::trunc);
    }
    expect_load_fail(tmp_st, "0-byte empty file fails loudly");
    {
        write_synthetic_safetensors(tmp_st, ts, 0);
        const auto full_sz = fs::file_size(tmp_st);
        fs::resize_file(tmp_st, full_sz - 16); // truncate payload
    }
    expect_load_fail(tmp_st, "truncated tensor payload fails loudly");
    write_synthetic_safetensors(tmp_st, build_v2_tensors(true, false), 0);
    expect_load_fail(tmp_st, "negative Matrix8 scale fails loudly");
    write_synthetic_safetensors(tmp_st, build_v2_tensors(false, true), 0);
    expect_load_fail(tmp_st, "NaN in FP16 sub.out.w fails loudly");
    fs::remove(tmp_st);
}

void test_dynamic_row_stealing_gemv_parity() {
    const size_t row_cases[] = {1, 17, 63, 64, 65, 1024};
    const size_t col_cases[] = {64, 1024};
    for (size_t cols : col_cases) {
        std::vector<float> xf(cols);
        for (size_t c = 0; c < cols; ++c)
            xf[c] = 0.7f * std::cos(float(c * 11 + 5) * 0.13f);
        std::vector<int8_t> xq(cols);
        const float xs = dictate::simd::quantize_vec(xf.data(), xq.data(), cols);

        for (size_t rows : row_cases) {
            for (bool with_bias : {false, true}) {
                std::vector<float> wf(rows * cols), bf(rows);
                for (size_t r = 0; r < rows; ++r) {
                    bf[r] = float(int(r % 11) - 5) * 0.125f;
                    for (size_t c = 0; c < cols; ++c)
                        wf[r * cols + c] = 0.5f * std::sin(float((r + 1) * 17 + c * 7) * 0.19f);
                }
                const auto m = dictate::simd::quantize_matrix(wf.data(), with_bias ? bf.data() : nullptr, rows, cols);

                std::vector<float> ref(rows, 0.f);
                for (size_t r = 0; r < rows; ++r) {
                    int32_t acc = 0;
                    for (size_t c = 0; c < cols; ++c)
                        acc += int32_t(m.w[r * cols + c]) * int32_t(xq[c]);
                    ref[r] = (with_bias ? m.bias[r] : 0.f) + float(acc) * (m.scale[r] * xs);
                }

                for (size_t lanes : {size_t(1), size_t(4), size_t(6)}) {
                    dictate::simd::LaneTeam team(lanes);
                    std::vector<float> y_team(rows, -777.f);
                    team.gemv8(m, xq.data(), xs, y_team.data());
                    for (size_t r = 0; r < rows; ++r) {
                        const float tol = 1e-5f * (1.f + std::fabs(ref[r]));
                        check(std::fabs(y_team[r] - ref[r]) <= tol,
                              "dynamic row-stealing LaneTeam::gemv8 matches scalar reference");
                    }

                    // Also verify batched gemm8 across the same edge row counts (batch = 6).
                    constexpr size_t batch = 6;
                    std::vector<int8_t> xb(batch * cols);
                    std::vector<float> xsb(batch);
                    for (size_t b = 0; b < batch; ++b) {
                        std::vector<float> xbf(cols);
                        for (size_t c = 0; c < cols; ++c)
                            xbf[c] = 0.6f * std::sin(float((b + 1) * 23 + c * 5) * 0.11f);
                        xsb[b] = dictate::simd::quantize_vec(xbf.data(), xb.data() + b * cols, cols);
                    }
                    std::vector<float> yb(batch * rows, -777.f);
                    team.gemm8(m, xb.data(), xsb.data(), batch, yb.data());
                    for (size_t b = 0; b < batch; ++b) {
                        for (size_t r = 0; r < rows; ++r) {
                            int32_t acc = 0;
                            for (size_t c = 0; c < cols; ++c)
                                acc += int32_t(m.w[r * cols + c]) * int32_t(xb[b * cols + c]);
                            const float exp_v = (with_bias ? m.bias[r] : 0.f) + float(acc) * (m.scale[r] * xsb[b]);
                            const float tol = 1e-5f * (1.f + std::fabs(exp_v));
                            check(std::fabs(yb[b * rows + r] - exp_v) <= tol,
                                  "dynamic row-stealing LaneTeam::gemm8 matches scalar reference");
                        }
                    }
                }
            }
        }
    }
}

void test_fp16_cross_kv_parity_and_persistent_team_reuse() {
    // Build a 1-layer 8-head decoder (hd=128, d_dec=1024, d_enc=128) where self_o and ffn_down are zero so
    // the output logits depend directly on cross-attention over FP16 cross_k / cross_v across all 8 heads.
    constexpr int d_enc = 128;
    constexpr int q_heads = 8;
    constexpr int kv_heads = 4;
    constexpr int hd = 128;
    constexpr int d_dec = q_heads * hd; // 1024
    constexpr int d_ffn = 128;
    constexpr int n_vocab = 64;
    constexpr int valid_t = 32;

    const auto make_zero_m8 = [](size_t rows, size_t cols) {
        std::vector<float> buf(rows * cols, 0.f);
        return dictate::simd::quantize_matrix(buf.data(), nullptr, rows, cols);
    };
    const auto make_sin_m8 = [](size_t rows, size_t cols, float scale, float phase) {
        std::vector<float> buf(rows * cols);
        for (size_t i = 0; i < buf.size(); ++i)
            buf[i] = scale * std::sin(float(i + 1) * 0.071f + phase);
        return dictate::simd::quantize_matrix(buf.data(), nullptr, rows, cols);
    };

    dictate::cohere::CohereDecoder dec{};
    dec.vocab.enc_hidden = d_enc;
    dec.vocab.dec_hidden = d_dec;
    dec.vocab.dec_layers = 1;
    dec.vocab.dec_q_heads = q_heads;
    dec.vocab.dec_kv_heads = kv_heads;
    dec.vocab.dec_head_dim = hd;
    dec.vocab.dec_ffn = d_ffn;
    dec.vocab.dec_vocab = n_vocab;
    dec.vocab.eos_id = 3;
    dec.vocab.nospeech_id = 1;
    dec.vocab.max_length = 16;
    dec.vocab.control_ids = {
        {"\xE2\x96\x81", 0}, {"<|nospeech|>", 1}, {"<|endoftext|>", 3}, {"<|startoftranscript|>", 4},
        {"<|pnc|>", 5},      {"<|startofcontext|>", 7}, {"<|unklang|>", 8}, {"<|clean|>", 9},
        {"<|verbatim|>", 10}, {"<|en|>", 11},
    };
    dec.vocab.is_special.assign(size_t(n_vocab), 0);
    for (int id : {1, 3, 4, 5, 7, 8, 9, 10, 11})
        dec.vocab.is_special[size_t(id)] = 1;
    dec.vocab.decoded_bytes.assign(size_t(n_vocab), "a");
    dec.vocab.decoded_bytes[0] = " ";
    dec.vocab.decoded_bytes[2] = " ok";

    // Make row 3 (EOS) dominant so step 0 computes logits from cross-attention and stops immediately after 1 step.
    {
        std::vector<float> lm(size_t(n_vocab) * size_t(d_dec));
        for (size_t r = 0; r < size_t(n_vocab); ++r)
            for (size_t c = 0; c < size_t(d_dec); ++c)
                lm[r * size_t(d_dec) + c] = 0.02f * std::cos(float((r + 1) * 13 + c * 3) * 0.05f);
        for (size_t c = 0; c < size_t(d_dec); ++c)
            lm[3 * size_t(d_dec) + c] = 0.4f;
        dec.lm_head = dictate::simd::quantize_matrix(lm.data(), nullptr, size_t(n_vocab), size_t(d_dec));
    }
    dec.special_embeds.ids = {0, 3, 4, 5, 7, 8, 9, 11};
    dec.special_embeds.vecs.resize(dec.special_embeds.ids.size() * size_t(d_dec));
    for (size_t i = 0; i < dec.special_embeds.vecs.size(); ++i)
        dec.special_embeds.vecs[i] = 0.15f + 0.05f * std::sin(float(i) * 0.13f);
    std::fill_n(dec.special_embeds.vecs.data() + size_t(d_dec), size_t(d_dec), 0.4f); // id=3 matches lm_head row 3
    dec.final_norm.assign(size_t(d_dec), 1.0f);
    dec.rope_inv_freq.resize(size_t(hd / 2));
    for (int j = 0; j < hd / 2; ++j)
        dec.rope_inv_freq[size_t(j)] = float(1.0 / std::pow(10000.0, double(2 * j) / double(hd)));

    dictate::cohere::CohereDecoderLayer ly{};
    ly.self_norm.assign(size_t(d_dec), 1.0f);
    ly.self_qkv = make_zero_m8(size_t((q_heads + 2 * kv_heads) * hd), size_t(d_dec));
    ly.self_o = make_zero_m8(size_t(d_dec), size_t(d_dec));
    ly.self_qn.assign(size_t(hd), 1.0f);
    ly.self_kn.assign(size_t(hd), 1.0f);
    ly.cross_norm.assign(size_t(d_dec), 1.0f);
    ly.cross_q = make_sin_m8(size_t(d_dec), size_t(d_dec), 0.05f, 0.3f);
    ly.cross_kv = make_sin_m8(size_t(2 * d_dec), size_t(d_enc), 0.08f, 0.7f);
    ly.cross_o = make_sin_m8(size_t(d_dec), size_t(d_dec), 0.05f, 1.1f);
    ly.cross_qn.assign(size_t(hd), 1.0f);
    ly.cross_kn.assign(size_t(hd), 1.0f);
    ly.ffn_norm.assign(size_t(d_dec), 1.0f);
    ly.ffn_gu = make_zero_m8(size_t(2 * d_ffn), size_t(d_dec));
    ly.ffn_down = make_zero_m8(size_t(d_dec), size_t(d_ffn));
    dec.layers.push_back(std::move(ly));

    std::vector<float> enc_row(size_t(valid_t) * size_t(d_enc));
    for (size_t i = 0; i < enc_row.size(); ++i)
        enc_row[i] = 0.6f * std::sin(float(i) * 0.09f) + 0.2f * std::cos(float(i) * 0.03f);

    // Independent FP32 reference for the exact cross-attention + final lm_head path on the final prompt token.
    const auto ref_rmsnorm = [&](const float *x, const float *w, size_t n, float *out) {
        double ss = 0.0;
        for (size_t i = 0; i < n; ++i)
            ss += double(x[i]) * double(x[i]);
        const float inv = float(1.0 / std::sqrt(ss / double(n) + double(dec.vocab.rms_norm_eps)));
        for (size_t i = 0; i < n; ++i)
            out[i] = x[i] * inv * w[i];
    };
    const auto ref_gemv_b64 = [](const dictate::cohere::CohereMatrix8 &m, const int8_t *xq, const float *xs, float *y) {
        const int8_t *w = m.weights();
        const float *sc = m.scales();
        const size_t n_blk = dictate::simd::act_blocks(m.cols);
        for (size_t r = 0; r < m.rows; ++r) {
            double acc = 0.0;
            for (size_t blk = 0; blk < n_blk; ++blk) {
                const size_t c0 = blk * dictate::simd::act_block_size;
                const size_t c1 = std::min(m.cols, c0 + dictate::simd::act_block_size);
                int32_t b_sum = 0;
                for (size_t c = c0; c < c1; ++c)
                    b_sum += int32_t(w[r * m.cols + c]) * int32_t(xq[c]);
                acc += double(b_sum) * double(xs[blk]);
            }
            y[r] = float(acc * double(sc[r]));
        }
    };
    const auto &ref_ly = dec.layers[0];
    std::vector<float> ref_ck(size_t(q_heads) * size_t(valid_t) * size_t(hd), 0.f);
    std::vector<float> ref_cv(size_t(q_heads) * size_t(valid_t) * size_t(hd), 0.f);
    std::vector<int8_t> eq(size_t(d_enc), 0);
    std::vector<float> es_blk(dictate::simd::act_blocks(size_t(d_enc)), 0.f);
    std::vector<float> kv_row(size_t(2 * d_dec), 0.f);
    for (int t = 0; t < valid_t; ++t) {
        (void)dictate::simd::quantize_vec_b64(enc_row.data() + size_t(t) * size_t(d_enc), eq.data(), es_blk.data(),
                                              size_t(d_enc));
        ref_gemv_b64(ref_ly.cross_kv.m8, eq.data(), es_blk.data(), kv_row.data());
        for (int qh = 0; qh < q_heads; ++qh) {
            const size_t off = (size_t(qh) * size_t(valid_t) + size_t(t)) * size_t(hd);
            ref_rmsnorm(kv_row.data() + size_t(qh * hd), ref_ly.cross_kn.data(), size_t(hd), ref_ck.data() + off);
            std::copy_n(kv_row.data() + size_t(d_dec + qh * hd), size_t(hd), ref_cv.data() + off);
        }
    }
    std::vector<float> cur_x(size_t(d_dec), 0.f), norm_x(size_t(d_dec), 0.f), cq(size_t(d_dec), 0.f),
        attn_out(size_t(d_dec), 0.f);
    std::vector<float> proj_out(size_t(d_dec), 0.f), ref_logits(size_t(n_vocab), 0.f);
    std::vector<int8_t> qbuf(size_t(d_dec), 0);
    std::vector<float> qscales(dictate::simd::act_blocks(size_t(d_dec)), 0.f);
    dec.lookup_embedding(11, cur_x.data()); // prompt last token for Language::en
    ref_rmsnorm(cur_x.data(), ref_ly.cross_norm.data(), size_t(d_dec), norm_x.data());
    (void)dictate::simd::quantize_vec_b64(norm_x.data(), qbuf.data(), qscales.data(), size_t(d_dec));
    ref_gemv_b64(ref_ly.cross_q.m8, qbuf.data(), qscales.data(), cq.data());
    const float inv_sqrt_hd = 1.f / std::sqrt(float(hd));
    for (int qh = 0; qh < q_heads; ++qh) {
        ref_rmsnorm(cq.data() + size_t(qh * hd), ref_ly.cross_qn.data(), size_t(hd), cq.data() + size_t(qh * hd));
        std::vector<float> sc_ref(size_t(valid_t), 0.f);
        float max_s = -std::numeric_limits<float>::infinity();
        for (int t = 0; t < valid_t; ++t) {
            const float *k_row = ref_ck.data() + (size_t(qh) * size_t(valid_t) + size_t(t)) * size_t(hd);
            float dot = 0.f;
            for (int j = 0; j < hd; ++j)
                dot += cq[size_t(qh * hd + j)] * k_row[j];
            sc_ref[size_t(t)] = dot * inv_sqrt_hd;
            max_s = std::max(max_s, sc_ref[size_t(t)]);
        }
        double z = 0.0;
        for (int t = 0; t < valid_t; ++t) {
            sc_ref[size_t(t)] = std::exp(sc_ref[size_t(t)] - max_s);
            z += double(sc_ref[size_t(t)]);
        }
        for (int t = 0; t < valid_t; ++t)
            sc_ref[size_t(t)] = float(double(sc_ref[size_t(t)]) / z);
        for (int t = 0; t < valid_t; ++t) {
            const float *v_row = ref_cv.data() + (size_t(qh) * size_t(valid_t) + size_t(t)) * size_t(hd);
            for (int j = 0; j < hd; ++j)
                attn_out[size_t(qh * hd + j)] += sc_ref[size_t(t)] * v_row[j];
        }
    }
    (void)dictate::simd::quantize_vec_b64(attn_out.data(), qbuf.data(), qscales.data(), size_t(d_dec));
    ref_gemv_b64(ref_ly.cross_o.m8, qbuf.data(), qscales.data(), proj_out.data());
    for (size_t i = 0; i < size_t(d_dec); ++i)
        cur_x[i] += proj_out[i];
    ref_rmsnorm(cur_x.data(), dec.final_norm.data(), size_t(d_dec), norm_x.data());
    (void)dictate::simd::quantize_vec_b64(norm_x.data(), qbuf.data(), qscales.data(), size_t(d_dec));
    ref_gemv_b64(dec.lm_head, qbuf.data(), qscales.data(), ref_logits.data());
    for (size_t i = 0; i < dec.special_embeds.ids.size(); ++i) {
        const size_t tid = dec.special_embeds.ids[i];
        double acc = 0.0;
        for (size_t c = 0; c < size_t(d_dec); ++c)
            acc += double(norm_x[c]) * double(dec.special_embeds.vecs[i * size_t(d_dec) + c]);
        ref_logits[tid] = float(acc);
    }

    // Run CohereDecoder::decode with 1 lane and 6 lanes (FP16 cross-KV + parallel 8-head cross-attn).
    dictate::cohere::CohereDecoder::Scratch sc1{}, sc6{};
    (void)dec.decode(enc_row.data(), valid_t, size_t(valid_t) * dictate::cohere::frame_samples, dictate::Language::en,
                     true, 1, sc1);
    check(dec.persistent_team() != nullptr && dec.persistent_team()->lanes() == 1,
          "1-lane decode initializes persistent LaneTeam with 1 lane");

    // Verify stored FP16 cross_k and cross_v match FP32 reference within binary16 rounding error.
    float max_kv_err = 0.f;
    for (size_t i = 0; i < ref_ck.size(); ++i) {
        max_kv_err = std::max(max_kv_err, std::fabs(float(sc1.cross_k[i]) - ref_ck[i]));
        max_kv_err = std::max(max_kv_err, std::fabs(float(sc1.cross_v[i]) - ref_cv[i]));
    }
    check(max_kv_err < 2e-3f, "FP16 cross_k and cross_v match FP32 reference within binary16 precision");

    float max_attn_err = 0.f;
    for (size_t i = 0; i < size_t(d_dec); ++i)
        max_attn_err = std::max(max_attn_err, std::fabs(sc1.attn_cat[i] - attn_out[i]));
    float max_logit_err = 0.f, max_ref_logit = 0.f;
    for (size_t i = 0; i < size_t(n_vocab); ++i) {
        max_logit_err = std::max(max_logit_err, std::fabs(sc1.logits[i] - ref_logits[i]));
        max_ref_logit = std::max(max_ref_logit, std::fabs(ref_logits[i]));
    }
    std::cout << "fp16-cross-kv-parity: max_kv_err=" << max_kv_err << " max_attn_err=" << max_attn_err
              << " max_logit_err=" << max_logit_err << " max_ref_logit=" << max_ref_logit << std::endl;
    check(max_attn_err < 2e-3f, "FP16 cross-KV attention output matches FP32 reference within binary16 precision");
    check(max_logit_err < 5e-3f * (1.f + max_ref_logit), "FP16 cross-KV decoder logits match FP32 reference closely");

    // Persistent LaneTeam reuse across repeated multi-lane decodes + bit-exact parity vs 1-lane.
    (void)dec.decode(enc_row.data(), valid_t, size_t(valid_t) * dictate::cohere::frame_samples, dictate::Language::en,
                     true, 6, sc6);
    const dictate::simd::LaneTeam *team_ptr = dec.persistent_team();
    check(team_ptr != nullptr && team_ptr->lanes() == 6, "6-lane decode initializes persistent LaneTeam");

    float max_lane_diff = 0.f;
    for (size_t i = 0; i < size_t(n_vocab); ++i)
        max_lane_diff = std::max(max_lane_diff, std::fabs(sc6.logits[i] - sc1.logits[i]));
    check(max_lane_diff == 0.f, "parallel 8-head cross-attn + dynamic stealing matches 1-lane bit-for-bit");

    for (int rep = 0; rep < 4; ++rep) {
        const int vt = (rep % 2 == 0) ? valid_t : (valid_t / 2);
        (void)dec.decode(enc_row.data(), vt, size_t(vt) * dictate::cohere::frame_samples, dictate::Language::en, true, 6,
                         sc6);
        check(dec.persistent_team() == team_ptr, "persistent LaneTeam pointer reused across repeated decodes");
        if (vt == valid_t) {
            for (size_t i = 0; i < size_t(n_vocab); ++i)
                check(sc6.logits[i] == sc1.logits[i], "repeated persistent-team decode produces identical logits");
        }
    }
}

void test_real_cohere_if_installed() {
    const char *home = std::getenv("HOME");
    if (!home)
        return;
    const fs::path bundle = fs::path(home) / "Library/Application Support/ane-dictate/cohere";
    const fs::path q4_dir = bundle / "coreml_q4";
    const bool has_q4_bundle = fs::is_directory(q4_dir / "encoder_s0.mlmodelc") ||
                               fs::is_directory(q4_dir / "encoder.mlmodelc") ||
                               fs::is_directory(q4_dir / "encoder_s0_t112.mlmodelc") ||
                               fs::is_directory(q4_dir / "encoder_t112.mlmodelc");
    if (!has_q4_bundle)
        return;
    const fs::path wav = fs::path(__FILE__).parent_path().parent_path() / "fixtures" / "sample_en.wav";
    if (!fs::is_regular_file(wav))
        return;

    auto tr = dictate::make_coreml_transcriber(bundle.string(), dictate::Precision::q4);
    const auto samples = dictate::read_wav(wav.string());
    const auto words = tr->words(samples, dictate::Language::en);
    check(!words.empty(), "Cohere 2.0B transcribed non-empty words on sample_en.wav");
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
          "Cohere 2.0B CoreML ANE transcript matches Mr. Quilter reference");

    // Exact-window cross-tick reuse (Luoke-inspired): identical audio window skips mel + subsampler + 3-stage ANE
    // encoder (0.00 ms) AND precompute_cross_kv + L0 prompt self-attention, verifying 100% of draft tokens in 1 pass.
    const auto words_exact = tr->words(samples, dictate::Language::en);
    const auto tm_exact = tr->timing();
    std::cout << "cohere-core-test exact-window reuse: fe=" << tm_exact.frontend_ms << " ms, enc=" << tm_exact.encoder_ms
              << " ms, dec=" << tm_exact.decoder_ms << " ms, draft=" << tm_exact.draft_accepted << "/"
              << tm_exact.draft_offered << std::endl;
    check(tm_exact.frontend_ms == 0.0 && tm_exact.encoder_ms == 0.0,
          "Exact-window Cohere 2.0B pass reports 0.0 ms frontend_ms and 0.0 ms encoder_ms");
    check(tm_exact.draft_offered > 0 && tm_exact.draft_accepted == tm_exact.draft_offered,
          "Exact-window Cohere 2.0B pass accepts 100% of speculative prefix draft tokens");
    check(words_exact.size() == words.size(), "Exact-window Cohere 2.0B pass preserves exact word count");
    for (size_t i = 0; i < words.size(); ++i) {
        check(words_exact[i].text == words[i].text && words_exact[i].start_sample == words[i].start_sample &&
                  words_exact[i].end_sample == words[i].end_sample &&
                  words_exact[i].confidence == words[i].confidence && words_exact[i].margin == words[i].margin,
              "Exact-window Cohere 2.0B pass is 0-ULP bit-for-bit identical to cold pass");
    }
    // Mutating 1 sample must invalidate exact-window encoder cache and re-run ANE stages.
    std::vector<float> perturbed = samples;
    perturbed[samples.size() / 2] += 0.01f;
    (void)tr->words(perturbed, dictate::Language::en);
    check(tr->timing().encoder_ms > 0.0, "1-sample perturbation invalidates exact-window ANE encoder cache");

    // Trim idle scratch while keeping CoreML MLModel stages & mmap cpu_head resident, then verify exact replay.
    tr->trim_idle_scratch();
    const auto words_after = tr->words(samples, dictate::Language::en);
    check(words_after.size() == words.size(),
          "Cohere 2.0B CoreML ANE produces identical word count after trim_idle_scratch");
    for (size_t i = 0; i < words.size(); ++i) {
        check(words_after[i].text == words[i].text && words_after[i].start_sample == words[i].start_sample &&
                  words_after[i].end_sample == words[i].end_sample &&
                  words_after[i].confidence == words[i].confidence &&
                  words_after[i].margin == words[i].margin,
              "Cohere 2.0B CoreML ANE output is 0-ULP bit-for-bit identical after trim_idle_scratch");
    }

    // Multi-chunk (>= 3 pieces) heterogeneous ANE || CPU pipeline bit-exact equivalence against piece-by-piece
    // sequential transcribe_long(), plus post-trim multi-chunk replay.
    std::vector<float> multi_samples;
    multi_samples.reserve(samples.size() * 3 + dictate::sample_rate);
    for (int rep = 0; rep < 3; ++rep) {
        if (rep > 0)
            multi_samples.insert(multi_samples.end(), dictate::sample_rate / 2, 0.f);
        multi_samples.insert(multi_samples.end(), samples.begin(), samples.end());
    }
    const auto piped_words = tr->words(multi_samples, dictate::Language::en);
    const auto piped_tm = tr->timing();
    check(piped_tm.chunks >= 3 && piped_tm.elapsed_ms > 0.0,
          "Multi-chunk Cohere CoreML exercises >= 3 pipelined chunks with non-zero elapsed_ms");

    size_t read_pos = 0;
    std::vector<dictate::Word> seq_words;
    const auto seq_res = dictate::transcribe_long(
        *tr,
        [&](float *dst, size_t max_n) -> size_t {
            const size_t avail = multi_samples.size() - read_pos;
            const size_t take = std::min(avail, max_n);
            if (take > 0) {
                std::memcpy(dst, multi_samples.data() + read_pos, take * sizeof(float));
                read_pos += take;
            }
            return take;
        },
        dictate::Language::en,
        [&](std::vector<dictate::Word> &&piece_out, size_t) {
            seq_words.insert(seq_words.end(), std::make_move_iterator(piece_out.begin()),
                             std::make_move_iterator(piece_out.end()));
        });
    check(seq_res.pieces == piped_tm.chunks, "pipelined words() and sequential transcribe_long() cut identical pieces");
    check(piped_words.size() == seq_words.size(),
          "pipelined ANE||CPU words() produces identical word count to sequential transcribe_long()");
    for (size_t i = 0; i < piped_words.size(); ++i) {
        check(piped_words[i].text == seq_words[i].text &&
                  piped_words[i].start_sample == seq_words[i].start_sample &&
                  piped_words[i].end_sample == seq_words[i].end_sample &&
                  piped_words[i].confidence == seq_words[i].confidence &&
                  piped_words[i].margin == seq_words[i].margin,
              "pipelined ANE||CPU words() is bit-for-bit identical to sequential piece_words()");
    }
    tr->trim_idle_scratch();
    const auto piped_after_trim = tr->words(multi_samples, dictate::Language::en);
    check(piped_after_trim.size() == piped_words.size(), "multi-chunk replay after trim_idle_scratch matches count");
}

void test_dsp_frontend_eternal_laws() {
    using namespace dictate::cohere;

    // 1. P2.1: Trailing NaN/Inf beyond the final valid FFT window (N=479 -> 2 frames, samples[478]=NaN)
    //    must throw std::invalid_argument on BOTH fresh calls and cached prefix reuse, leaving scratch valid.
    {
        std::vector<float> fb(size_t(mels) * size_t(bins), 0.01f);
        std::vector<float> win(size_t(win_length), 1.0f);
        CohereMelFrontend mel(std::move(fb), win);
        CohereMelScratch sc;

        for (const float bad : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(),
                                -std::numeric_limits<float>::infinity()}) {
            // Fresh scratch
            std::vector<float> x(479, 0.f);
            x.back() = bad;
            int frames = 0;
            bool rejected = false;
            try {
                (void)mel.compute(x.data(), int(x.size()), frames, sc);
            } catch (const std::invalid_argument &) {
                rejected = true;
            }
            check(rejected, "P2.1: fresh N=479 with trailing NaN/Inf throws std::invalid_argument");

            // After cached prefix (N=480 finite), appending/shrinking with non-finite samples[478] also throws.
            std::vector<float> prefix(480, 0.1f);
            (void)mel.compute(prefix.data(), int(prefix.size()), frames, sc);
            prefix[478] = bad;
            rejected = false;
            try {
                (void)mel.compute(prefix.data(), 479, frames, sc);
            } catch (const std::invalid_argument &) {
                rejected = true;
            }
            check(rejected, "P2.1: cached prefix N=479 with trailing NaN/Inf throws std::invalid_argument");

            // Scratch remains usable and matches fresh scratch on the next valid input.
            std::vector<float> clean(480, 0.05f);
            clean[10] = 0.25f;
            CohereMelScratch fresh;
            int f_a = 0, f_b = 0;
            const auto &after_err = mel.compute(clean.data(), int(clean.size()), f_a, sc);
            const auto &ref = mel.compute(clean.data(), int(clean.size()), f_b, fresh);
            check(f_a == f_b && after_err == ref, "P2.1: scratch after failed validation matches fresh scratch");
        }
    }

    // 2. P2.7: Replacing CohereMelFrontend (precomputed cache_key_) OR mutating raw filterbank/Hann buffers in
    //    dsp::compute_log_mel_512 invalidates incremental cache (never returns stale frames).
    {
        std::vector<float> fb(size_t(mels) * size_t(bins), 0.01f);
        std::vector<float> win(size_t(win_length), 1.0f);
        CohereMelFrontend mel(fb, win);

        std::vector<float> x(16000, 0.f);
        x[0] = 1.f;
        x[5000] = 0.5f;
        CohereMelScratch cached, fresh;
        int a = 0, b = 0;
        (void)mel.compute(x.data(), int(x.size()), a, cached);

        std::vector<float> fb_zero(size_t(mels) * size_t(bins), 0.f);
        mel = CohereMelFrontend(fb_zero, win);
        const auto &hit_fb = mel.compute(x.data(), int(x.size()), a, cached);
        const auto &ref_fb = mel.compute(x.data(), int(x.size()), b, fresh);
        check(a == b && hit_fb == ref_fb, "P2.7: replaced filterbank invalidates mel cache via precomputed key");

        std::vector<float> fb2(size_t(mels) * size_t(bins), 0.02f);
        mel = CohereMelFrontend(fb2, win);
        (void)mel.compute(x.data(), int(x.size()), a, cached);
        std::vector<float> win2 = win;
        win2[144] = 0.f;
        mel = CohereMelFrontend(fb2, win2);
        CohereMelScratch fresh2;
        const auto &hit_win = mel.compute(x.data(), int(x.size()), a, cached);
        const auto &ref_win = mel.compute(x.data(), int(x.size()), b, fresh2);
        check(a == b && hit_win == ref_win, "P2.7: replaced hann window invalidates mel cache via precomputed key");

        // Direct dsp::compute_log_mel_512 without precomputed key still hashes and detects in-place buffer mutation.
        std::vector<float> raw_fb(size_t(mels) * size_t(bins), 0.01f);
        std::vector<float> raw_hann(size_t(n_fft), 1.f);
        constexpr dictate::dsp::MelSpec raw_spec{preemphasis, log_guard, norm_eps, dictate::dsp::PadMode::zero,
                                                 true,        2 * hop,   "non-finite"};
        CohereMelScratch raw_cached, raw_fresh;
        const dictate::dsp::FftSetup512 raw_fft;
        const int nf = int(x.size()) / hop;
        (void)dictate::dsp::compute_log_mel_512(x.data(), int(x.size()), nf, raw_fb.data(), raw_hann.data(), raw_spec,
                                                raw_cached, raw_fft.setup, 1);
        raw_hann[200] = 0.f;
        const auto &raw_hit = dictate::dsp::compute_log_mel_512(x.data(), int(x.size()), nf, raw_fb.data(),
                                                                raw_hann.data(), raw_spec, raw_cached, raw_fft.setup, 1);
        const auto &raw_ref = dictate::dsp::compute_log_mel_512(x.data(), int(x.size()), nf, raw_fb.data(),
                                                                raw_hann.data(), raw_spec, raw_fresh, raw_fft.setup, 1);
        check(raw_hit == raw_ref, "P2.7: raw compute_log_mel_512 detects in-place Hann mutation");
    }

    // 2b. PadMode::reflect with n <= mel_half (256) clamps reflection indices into [0, n-1] without reading
    //     uninitialized/stale sc.padded[n..256], and memcmp prefix reuse handles -0.0f/+0.0f cleanly.
    {
        std::vector<float> fb(size_t(mels) * size_t(bins), 0.01f);
        std::vector<float> hann(size_t(n_fft), 1.0f);
        constexpr dictate::dsp::MelSpec reflect_spec{preemphasis, log_guard, norm_eps, dictate::dsp::PadMode::reflect,
                                                     true,        2 * hop,   "non-finite"};
        const dictate::dsp::FftSetup512 fft;
        for (const int n_short : {1, 17, 160, 256}) {
            CohereMelScratch sc_dirty, sc_fresh;
            // Poison sc_dirty.padded with NaNs first (simulating stale buffer reuse).
            sc_dirty.padded.assign(4096, std::numeric_limits<float>::quiet_NaN());
            std::vector<float> xs(size_t(n_short), 0.1f);
            xs[0] = -0.25f;
            if (n_short > 1)
                xs.back() = 0.35f;
            const auto &got = dictate::dsp::compute_log_mel_512(xs.data(), n_short, 2, fb.data(), hann.data(),
                                                                reflect_spec, sc_dirty, fft.setup, 1);
            const auto &ref = dictate::dsp::compute_log_mel_512(xs.data(), n_short, 2, fb.data(), hann.data(),
                                                                reflect_spec, sc_fresh, fft.setup, 1);
            check(got == ref, "dsp: PadMode::reflect n <= 256 matches fresh scratch with NaN-poisoned prior buffer");
            for (float v : got)
                check(std::isfinite(v), "dsp: PadMode::reflect n <= 256 produces finite log-mel");
        }
        // Prefix comparison bit-exactness (-0.0f vs +0.0f) without strict-aliasing UB.
        CohereMelScratch sc_sign;
        std::vector<float> x_pos(640, 0.f);
        x_pos[10] = 0.2f;
        (void)dictate::dsp::compute_log_mel_512(x_pos.data(), int(x_pos.size()), 4, fb.data(), hann.data(),
                                                reflect_spec, sc_sign, fft.setup, 1);
        check(sc_sign.last_prefix_same == 0, "dsp: first call prefix_same == 0");
        x_pos[0] = -0.0f;
        (void)dictate::dsp::compute_log_mel_512(x_pos.data(), int(x_pos.size()), 4, fb.data(), hann.data(),
                                                reflect_spec, sc_sign, fft.setup, 1);
        check(sc_sign.last_prefix_same == 0, "dsp: memcmp distinguishes -0.0f from +0.0f at index 0");
        (void)dictate::dsp::compute_log_mel_512(x_pos.data(), int(x_pos.size()), 4, fb.data(), hann.data(),
                                                reflect_spec, sc_sign, fft.setup, 1);
        check(sc_sign.last_prefix_same == x_pos.size(), "dsp: exact -0.0f repeat reuses full prefix");
    }

    // 3. P1.1: Unconditional synthetic 1-ULP centering symmetry test + deployed-tensor parity check when installed.
    {
        std::vector<float> fb(size_t(mels) * size_t(bins), 0.f);
        for (int b_idx = 0; b_idx < bins; ++b_idx)
            fb[60 * size_t(bins) + size_t(b_idx)] = 0.25f;
        std::vector<float> win(size_t(win_length), 1.0f);
        CohereMelFrontend mel(std::move(fb), win);
        std::vector<float> x(320, 0.f);
        x[0] = 0x1p-19f;
        CohereMelScratch sc;
        int frames = 0;
        const auto &y = mel.compute(x.data(), int(x.size()), frames, sc);
        check(frames == 2, "P1.1 synthetic: 320 samples produce 2 frames");
        check(std::abs(y[60] + y[188]) < 1e-6f, "P1.1 synthetic: 2-frame normalized mean is zero within 1e-6");

        const char *home = std::getenv("HOME");
        if (home) {
            const fs::path head_dir = fs::path(home) / "Library/Application Support/ane-dictate/cohere/coreml_q4";
            if (fs::is_regular_file(head_dir / "cpu_head.safetensors") &&
                fs::is_regular_file(head_dir / "cohere_vocab.json")) {
                auto voc = load_cohere_vocab((head_dir / "cohere_vocab.json").string());
                auto loaded = load_cohere_cpu_head((head_dir / "cpu_head.safetensors").string(), std::move(voc));
                CohereMelScratch dep_sc;
                int dep_frames = 0;
                const auto &dep_y = loaded.mel.compute(x.data(), int(x.size()), dep_frames, dep_sc);
                check(dep_frames == 2, "P1.1 deployed: 320 samples produce 2 frames");
                check(std::abs(dep_y[60] + dep_y[188]) < 1e-6f,
                      "P1.1 deployed: exact FP64 centering symmetry on 1-ULP difference");
                check(std::abs(dep_y[60] - 0.08403380f) < 1e-6f,
                      "P1.1 deployed: matches FP64 reference [0.08403380, -0.08403380]");
            }
        }
    }
}

void test_cohere_decoder_eternal_laws() {
    using namespace dictate::cohere;

    auto make_minimal_dec = [](int n_vocab, int d_dec, int max_len) {
        CohereDecoder dec{};
        dec.vocab.enc_hidden = 16;
        dec.vocab.dec_hidden = d_dec;
        dec.vocab.dec_layers = 1;
        dec.vocab.dec_q_heads = 2;
        dec.vocab.dec_kv_heads = 1;
        dec.vocab.dec_head_dim = d_dec / 2;
        dec.vocab.dec_ffn = 16;
        dec.vocab.dec_vocab = n_vocab;
        dec.vocab.eos_id = 3;
        dec.vocab.nospeech_id = 1;
        dec.vocab.max_length = max_len;
        dec.vocab.control_ids = {
            {"\xE2\x96\x81", 0}, {"<|nospeech|>", 1}, {"<|endoftext|>", 3}, {"<|startoftranscript|>", 4},
            {"<|pnc|>", 5},      {"<|startofcontext|>", 7}, {"<|unklang|>", 8}, {"<|clean|>", 9},
            {"<|verbatim|>", 10}, {"<|en|>", 11},
        };
        dec.vocab.is_special.assign(size_t(n_vocab), 0);
        for (int id : {1, 3, 4, 5, 7, 8, 9, 10, 11})
            dec.vocab.is_special[size_t(id)] = 1;
        dec.vocab.decoded_bytes.assign(size_t(n_vocab), "a");
        dec.vocab.decoded_bytes[0] = " ";
        dec.vocab.decoded_bytes[2] = "\xE6\x9D\xB1";
        dec.vocab.decoded_bytes[12] = " hit";

        const auto zero_m8 = [](size_t rows, size_t cols) {
            std::vector<float> buf(rows * cols, 0.f);
            return dictate::simd::quantize_matrix(buf.data(), nullptr, rows, cols);
        };
        dec.special_embeds.ids = {0, 3, 4, 5, 7, 8, 9, 11};
        dec.special_embeds.vecs.assign(dec.special_embeds.ids.size() * size_t(d_dec), 0.f);
        dec.final_norm.assign(size_t(d_dec), 1.0f);
        dec.rope_inv_freq.assign(size_t(d_dec / 4), 1.0f);
        dec.lm_head = zero_m8(size_t(n_vocab), size_t(d_dec));

        CohereDecoderLayer ly{};
        ly.self_norm.assign(size_t(d_dec), 1.0f);
        ly.self_qkv = zero_m8(size_t((2 + 2 * 1) * (d_dec / 2)), size_t(d_dec));
        ly.self_o = zero_m8(size_t(d_dec), size_t(d_dec));
        ly.self_qn.assign(size_t(d_dec / 2), 1.0f);
        ly.self_kn.assign(size_t(d_dec / 2), 1.0f);
        ly.cross_norm.assign(size_t(d_dec), 1.0f);
        ly.cross_q = zero_m8(size_t(d_dec), size_t(d_dec));
        ly.cross_kv = zero_m8(size_t(2 * d_dec), 16);
        ly.cross_o = zero_m8(size_t(d_dec), size_t(d_dec));
        ly.cross_qn.assign(size_t(d_dec / 2), 1.0f);
        ly.cross_kn.assign(size_t(d_dec / 2), 1.0f);
        ly.ffn_norm.assign(size_t(d_dec), 1.0f);
        ly.ffn_gu = zero_m8(32, size_t(d_dec));
        ly.ffn_down = zero_m8(size_t(d_dec), 16);
        dec.layers.push_back(std::move(ly));
        return dec;
    };

    // 1. P1.1: Exact FP32 SpecialEmbedTable LM-head scoring prevents premature Matrix8 EOS flip.
    //    Put an outlier on row 3 (EOS) so Matrix8 quantizes row 3 above row 2, while exact FP32 special_embeds
    //    row 3 stays below row 2.
    {
        auto dec = make_minimal_dec(16, 16, 8);
        std::vector<float> lm(16 * 16, 0.f);
        // x after RMSNorm is [4, 0, ..., 0] (prompt token 11 has e_0 = 1.0 -> self-dot = 4.0).
        // Row 2 has w[2][0] = 2.00 -> dot = 8.0.
        lm[2 * 16 + 0] = 2.00f;
        // Row 3 (EOS) has true w[3][0] = 1.98 (dot = 7.92 < 8.0), plus high-kurtosis w[3][1] = 100.0.
        // Matrix8 quantizes w[3][0] = 1.98 with step 100/127 -> round(2.5146)=3 -> 300/127 * 4 = 9.45 > 8.0!
        lm[3 * 16 + 0] = 1.98f;
        lm[3 * 16 + 1] = 100.0f;
        dec.lm_head = dictate::simd::quantize_matrix(lm.data(), nullptr, 16, 16);
        dec.special_embeds.vecs[1 * 16 + 0] = 1.98f; // exact FP32 EOS row (id=3)
        dec.special_embeds.vecs[1 * 16 + 1] = 100.0f;
        dec.special_embeds.vecs[7 * 16 + 0] = 1.0f;  // prompt last token (id=11) = e_0

        std::vector<float> enc_row(4 * 16, 0.f);
        CohereDecoder::Scratch sc{};
        (void)dec.decode(enc_row.data(), 4, 4 * frame_samples, dictate::Language::en, true, 1, sc);
        check(!sc.gen_ids.empty() && sc.gen_ids[0] == 2,
              "P1.1: exact FP32 SpecialEmbedTable LM-head scoring prevents premature Matrix8 EOS flip");
    }

    // 2. P1.2: Verbatim mode (!clean_mode) preserves up to 5 repetitions, caps stuck loops at reps >= 6 (keeping
    //    sc.history trimmed), AND clean mode does not terminate repetitions when cross-attention centroid advances.
    {
        auto dec5 = make_minimal_dec(16, 16, 11); // prompt(6) + max_gen(5)
        std::vector<float> lm(16 * 16, 0.f);
        for (size_t c = 0; c < 16; ++c)
            lm[2 * 16 + c] = 1.0f;
        dec5.lm_head = dictate::simd::quantize_matrix(lm.data(), nullptr, 16, 16);
        for (size_t c = 0; c < 16; ++c)
            dec5.special_embeds.vecs[7 * 16 + c] = 1.0f;
        std::vector<float> enc_row(8 * 16, 0.f);
        CohereDecoder::Scratch sc5{};
        const auto words5 = dec5.decode(enc_row.data(), 8, 8 * frame_samples, dictate::Language::en, false, 1, sc5);
        check(sc5.gen_ids.size() == 5 && sc5.history.size() == 11 && !words5.empty(),
              "P1.2: verbatim mode preserves repetitions below emergency cap (5 < 6)");

        auto dec = make_minimal_dec(16, 16, 48);
        dec.lm_head = dictate::simd::quantize_matrix(lm.data(), nullptr, 16, 16);
        for (size_t c = 0; c < 16; ++c)
            dec.special_embeds.vecs[7 * 16 + c] = 1.0f;
        CohereDecoder::Scratch sc{};
        const auto words = dec.decode(enc_row.data(), 8, 8 * frame_samples, dictate::Language::en, false, 1, sc);
        check(sc.gen_ids.size() == 1 && sc.history.size() == 7 && !words.empty(),
              "P1.2: verbatim emergency loop cap trims stuck reps >= 6 and keeps sc.history trimmed");
    }
    {
        // Clean mode preserves genuine 2x word repeats ("had had", "that that") and trims runaway 4x zero-advance loops.
        auto dec_rep = make_minimal_dec(16, 16, 14); // prompt(6) + max_gen(8)
        std::vector<float> lm(16 * 16, 0.f);
        for (size_t c = 0; c < 16; ++c)
            lm[2 * 16 + c] = 1.0f;
        dec_rep.lm_head = dictate::simd::quantize_matrix(lm.data(), nullptr, 16, 16);
        for (size_t c = 0; c < 16; ++c)
            dec_rep.special_embeds.vecs[7 * 16 + c] = 1.0f;
        std::vector<float> enc_flat(8 * 16, 0.f);
        CohereDecoder::Scratch sc_flat{};
        const auto w_flat =
            dec_rep.decode(enc_flat.data(), 8, 8 * frame_samples, dictate::Language::en, true, 1, sc_flat);
        check(sc_flat.gen_ids.size() == 1 && !w_flat.empty(),
              "P1.2: clean mode trims runaway 4x period-1 zero-advance loop to 1 copy");

        auto dec_two = make_minimal_dec(16, 16, 8); // prompt(6) + max_gen(2)
        dec_two.lm_head = dictate::simd::quantize_matrix(lm.data(), nullptr, 16, 16);
        for (size_t c = 0; c < 16; ++c)
            dec_two.special_embeds.vecs[7 * 16 + c] = 1.0f;
        CohereDecoder::Scratch sc_two{};
        const auto w_two =
            dec_two.decode(enc_flat.data(), 8, 8 * frame_samples, dictate::Language::en, true, 1, sc_two);
        check(sc_two.gen_ids.size() == 2 && !w_two.empty(),
              "P1.2: clean mode preserves genuine 2x repeat without early-aborting decode");
    }
    {
        // Clean mode with strictly advancing cross-attention centroid:
        // Prompt last token (11) = e_0; token 2 = e_0 + e_8. Self-attention uniform over history puts k / (6 + k)
        // along axis 9 (vs constant along axis 10), steering cross-attention across frames 0..7 monotonically.
        auto dec = make_minimal_dec(16, 16, 14); // max_gen = 8
        std::vector<float> lm(16 * 16, 0.f);
        lm[2 * 16 + 0] = 1.0f;
        lm[2 * 16 + 8] = 1.0f;
        dec.lm_head = dictate::simd::quantize_matrix(lm.data(), nullptr, 16, 16);
        dec.special_embeds.vecs[7 * 16 + 0] = 1.0f;

        std::vector<float> sqkv(32 * 16, 0.f), so(16 * 16, 0.f);
        // V base at row 24..31: V_0[0] = 1.0 (from axis 0), V_0[1] = 4.0 (from axis 8).
        sqkv[24 * 16 + 0] = 1.0f;
        sqkv[25 * 16 + 8] = 4.0f;
        so[10 * 16 + 0] = 1.0f; // attn_cat[0] -> cur_x[10] (constant)
        so[9 * 16 + 1] = 1.0f;  // attn_cat[1] -> cur_x[9]  (growing with k / (6 + k))
        dec.layers[0].self_qkv = dictate::simd::quantize_matrix(sqkv.data(), nullptr, 32, 16);
        dec.layers[0].self_o = dictate::simd::quantize_matrix(so.data(), nullptr, 16, 16);

        std::vector<float> cq(16 * 16, 0.f), ckv(32 * 16, 0.f);
        cq[0 * 16 + 9] = 1.0f;
        cq[1 * 16 + 10] = 1.0f;
        cq[8 * 16 + 9] = 1.0f;
        cq[9 * 16 + 10] = 1.0f;
        for (int h = 0; h < 2; ++h) {
            ckv[size_t(h * 8 + 0) * 16 + 0] = 1.0f;
            ckv[size_t(h * 8 + 1) * 16 + 1] = 1.0f;
        }
        dec.layers[0].cross_q = dictate::simd::quantize_matrix(cq.data(), nullptr, 16, 16);
        dec.layers[0].cross_kv = dictate::simd::quantize_matrix(ckv.data(), nullptr, 32, 16);

        std::vector<float> enc_row(8 * 16, 0.f);
        for (int t = 0; t < 8; ++t) {
            const float th = float(t) * 0.2f;
            enc_row[size_t(t) * 16 + 0] = 4.0f * std::sin(th);
            enc_row[size_t(t) * 16 + 1] = 4.0f * std::cos(th);
        }
        CohereDecoder::Scratch sc{};
        (void)dec.decode(enc_row.data(), 8, 8 * frame_samples, dictate::Language::en, true, 1, sc);
        check(sc.gen_ids.size() == 8,
              "P1.2: clean mode preserves legitimate repetitions while acoustic centroid strictly advances");
    }

    // 3. P2.6: Difference-space summarize_logits_neon handles huge finite logits (2^30) without dropping argmax.
    //    Keep token 7 non-special by moving <|startofcontext|> to ID 15 in a 32-token vocab.
    {
        auto dec = make_minimal_dec(32, 16, 8);
        dec.vocab.control_ids["<|startofcontext|>"] = 15;
        dec.vocab.is_special.assign(32, 0);
        for (int id : {1, 3, 4, 5, 8, 9, 10, 11, 15})
            dec.vocab.is_special[size_t(id)] = 1;
        dec.vocab.decoded_bytes[7] = " big";
        dec.special_embeds.ids = {0, 3, 4, 5, 8, 9, 11, 15};
        dec.special_embeds.vecs[6 * 16 + 0] = 1.0f; // id=11 -> e_0

        std::vector<int8_t> lmq(32 * 16, 0);
        std::vector<float> lms(32, 1.0f);
        std::fill_n(lmq.data() + 7 * 16, 16, int8_t(127));
        lms[7] = 0x1p23f; // logit[7] ~ 2^25 * 4 = 2^27..2^30 (> 2^24 where m - 22 == m in FP32!)
        dec.lm_head.owned_w = std::move(lmq);
        dec.lm_head.scale = std::move(lms);

        std::vector<float> enc_row(4 * 16, 0.f);
        CohereDecoder::Scratch sc{};
        const auto words = dec.decode(enc_row.data(), 4, 4 * frame_samples, dictate::Language::en, false, 1, sc);
        check(sc.gen_ids.size() == 2 && sc.gen_ids[0] == 7,
              "P2.6: huge finite logit (m - 22 == m) preserves argmax at index 7");
        check(std::isfinite(sc.gen_probs[0]) && sc.gen_probs[0] > 0.99f && !words.empty(),
              "P2.6: huge finite logit produces valid finite probability >= 0.99");
    }

    // 4. P2.5 & P2.2: Fail-closed softmax (singleton [NaN], [-inf,-inf], [inf,0], and parallel worker cross-attn)
    //    and non-finite RMSNorm quantization peak rejection.
    {
        const float nan_v = std::numeric_limits<float>::quiet_NaN();
        const float inf_v = std::numeric_limits<float>::infinity();

        // Singleton NaN in self-attention at pos=0 (seq_len=1) via self_qn[0]=NaN.
        for (const float bad : {nan_v, inf_v}) {
            auto dec = make_minimal_dec(16, 16, 10);
            dec.special_embeds.vecs[7 * 16 + 0] = 1.0f;
            dec.layers[0].self_qn[0] = bad;
            std::vector<float> enc_row(8 * 16, 0.1f);
            CohereDecoder::Scratch sc{};
            bool threw = false;
            try {
                (void)dec.decode(enc_row.data(), 8, 8 * frame_samples, dictate::Language::en, true, 1, sc);
            } catch (const std::runtime_error &) {
                threw = true;
            }
            check(threw, "P2.5: non-finite self-attention scores fail closed (including len=1)");
        }

        // Parallel multi-lane cross-attention (valid_t >= 8, lanes = 4) propagates non-finite failure safely.
        {
            auto dec = make_minimal_dec(16, 16, 10);
            dec.special_embeds.vecs[7 * 16 + 0] = 1.0f;
            dec.layers[0].cross_qn[0] = nan_v;
            std::vector<float> enc_row(8 * 16, 0.1f);
            CohereDecoder::Scratch sc{};
            bool threw = false;
            try {
                (void)dec.decode(enc_row.data(), 8, 8 * frame_samples, dictate::Language::en, true, 4, sc);
            } catch (const std::runtime_error &) {
                threw = true;
            }
            check(threw, "P2.5: parallel worker cross-attention fails closed without throwing across threads");
        }

        // P2.2: Non-finite peak in fused rmsnorm_and_quantize fails loudly.
        for (const float bad : {nan_v, inf_v, -inf_v}) {
            auto dec = make_minimal_dec(16, 16, 10);
            dec.special_embeds.vecs[7 * 16 + 0] = 1.0f;
            dec.layers[0].self_norm[7] = bad;
            std::vector<float> enc_row(4 * 16, 0.1f);
            CohereDecoder::Scratch sc{};
            bool threw = false;
            try {
                (void)dec.decode(enc_row.data(), 4, 4 * frame_samples, dictate::Language::en, true, 1, sc);
            } catch (const std::runtime_error &) {
                threw = true;
            }
            check(threw, "P2.2: non-finite rmsnorm_and_quantize activation throws std::runtime_error");
        }
    }

    // 5. P2.4 + FP64 RoPE: Validate numerical metadata at load + verify FP64 RoPE phase accuracy at pos=452, j=1.
    {
        const fs::path tmp_st = fs::temp_directory_path() / "cohere_p24_rope_test.safetensors";
        const fs::path tmp_voc = fs::temp_directory_path() / "cohere_p24_vocab_test.json";

        auto make_v2_head_file = [&](int d_dec, int qh, int kvh, int hd, int ffn, int n_voc) {
            std::vector<SyntheticTensorSpec> ts;
            auto add_f32 = [&](const std::string &name, std::vector<int64_t> sh, float val) {
                push_f32_tensor(ts, name, std::move(sh), val);
            };
            auto add_m8 = [&](const std::string &base, int rows, int cols) {
                ts.push_back({base + ".q", "I8", {rows, cols}, std::vector<uint8_t>(size_t(rows) * size_t(cols), 0u)});
                add_f32(base + ".scale", {rows}, 0.01f);
            };
            append_minimal_frontend_tensors(ts, 16);
            add_m8("dec.lm_head", n_voc, d_dec);
            ts.push_back({"dec.embed_special.ids", "U16", {2}, make_u16_tensor_bytes({3, 11})});
            add_f32("dec.embed_special.vecs", {2, d_dec}, 0.01f);
            add_f32("dec.final_norm", {d_dec}, 1.0f);
            add_f32("dec.0.self_norm", {d_dec}, 1.0f);
            add_m8("dec.0.self.qkv", (qh + 2 * kvh) * hd, d_dec);
            add_m8("dec.0.self.o", d_dec, qh * hd);
            add_f32("dec.0.self.qn", {hd}, 1.0f);
            add_f32("dec.0.self.kn", {hd}, 1.0f);
            add_f32("dec.0.cross_norm", {d_dec}, 1.0f);
            add_m8("dec.0.cross.q", qh * hd, d_dec);
            add_m8("dec.0.cross.kv", 2 * qh * hd, 16);
            add_m8("dec.0.cross.o", d_dec, qh * hd);
            add_f32("dec.0.cross.qn", {hd}, 1.0f);
            add_f32("dec.0.cross.kn", {hd}, 1.0f);
            add_f32("dec.0.ffn_norm", {d_dec}, 1.0f);
            add_m8("dec.0.ffn.gu", 2 * ffn, d_dec);
            add_m8("dec.0.ffn.down", d_dec, ffn);

            write_synthetic_safetensors(tmp_st, ts);
        };

        make_v2_head_file(128, 1, 1, 128, 128, 16);
        const auto valid_vocab = []() {
            CohereVocab v{};
            v.enc_hidden = 16;
            v.dec_hidden = 128;
            v.dec_layers = 1;
            v.dec_q_heads = 1;
            v.dec_kv_heads = 1;
            v.dec_head_dim = 128;
            v.dec_ffn = 128;
            v.dec_vocab = 16;
            v.eos_id = 3;
            v.nospeech_id = 1;
            v.max_length = 512;
            v.control_ids = {
                {"\xE2\x96\x81", 0}, {"<|nospeech|>", 1}, {"<|endoftext|>", 3}, {"<|startoftranscript|>", 4},
                {"<|pnc|>", 5},      {"<|startofcontext|>", 7}, {"<|unklang|>", 8}, {"<|clean|>", 9},
                {"<|verbatim|>", 10}, {"<|en|>", 11},
            };
            return v;
        };

        // Verify FP64 RoPE phase precision at position 452, j=1 (hd=128, rope_theta=10000).
        {
            const auto head = load_cohere_cpu_head(tmp_st.string(), valid_vocab());
            const double angle_ref = 452.0 / std::pow(10000.0, 2.0 / 128.0);
            const size_t idx = size_t(452) * 64u + 1u;
            check(std::fabs(double(head.decoder.rope_cos[idx]) - std::cos(angle_ref)) < 1e-6,
                  "FP64 RoPE cos matches double-precision reference within 1e-6");
            check(std::fabs(double(head.decoder.rope_sin[idx]) - std::sin(angle_ref)) < 1e-6,
                  "FP64 RoPE sin matches double-precision reference within 1e-6");
        }

        // Verify load-time rejection of invalid rms_norm_eps, rope_theta, max_length, dec_vocab, eos/nospeech.
        const auto expect_reject_head = [&](CohereVocab v, const char *what) {
            bool threw = false;
            try {
                (void)load_cohere_cpu_head(tmp_st.string(), std::move(v));
            } catch (const std::runtime_error &) {
                threw = true;
            }
            check(threw, what);
        };
        for (const float bad : {0.f, -1.f, std::numeric_limits<float>::infinity(),
                                std::numeric_limits<float>::quiet_NaN()}) {
            auto v1 = valid_vocab();
            v1.rms_norm_eps = bad;
            expect_reject_head(v1, "P2.4: invalid rms_norm_eps rejected at load");
            auto v2 = valid_vocab();
            v2.rope_theta = bad;
            expect_reject_head(v2, "P2.4: invalid rope_theta rejected at load");
        }
        for (const int bad_len : {-1, 0, 6}) {
            auto v = valid_vocab();
            v.max_length = bad_len;
            expect_reject_head(v, "P2.4: max_length <= 6 rejected at load");
        }
        for (const int bad_voc : {0, -1, 65537}) {
            auto v = valid_vocab();
            v.dec_vocab = bad_voc;
            expect_reject_head(v, "P2.4: dec_vocab outside [1, 65536] rejected at load");
        }
        {
            CohereVocab def_v{};
            check(def_v.eos_id == -1 && def_v.nospeech_id == -1,
                  "CohereVocab defaults eos_id and nospeech_id to invalid sentinel -1 (zero magic token IDs)");
            auto v = valid_vocab();
            v.eos_id = def_v.eos_id;
            expect_reject_head(v, "P2.4: negative eos_id rejected at load");
        }
        {
            auto v = valid_vocab();
            v.eos_id = 16;
            expect_reject_head(v, "P2.4: eos_id >= dec_vocab rejected at load");
        }
        {
            auto v = valid_vocab();
            v.nospeech_id = -1;
            expect_reject_head(v, "P2.4: negative nospeech_id rejected at load");
        }
        {
            auto v = valid_vocab();
            v.nospeech_id = 3; // equals eos_id
            expect_reject_head(v, "P2.4: eos_id == nospeech_id rejected at load");
        }

        // Verify JSON vocab loader catches rms_norm_eps=1e-100 (underflows to 0.f) and piece mismatches.
        {
            std::ofstream out(tmp_voc);
            out << R"JSON({
  "dec_vocab": 10,
  "rms_norm_eps": 1e-100,
  "rope_theta": 10000.0,
  "eos_id": 3,
  "nospeech_id": 1,
  "max_length": 512,
  "control_ids": {"\u2581":0,"<|nospeech|>":1,"<|endoftext|>":3,"<|startoftranscript|>":4,"<|pnc|>":5,"<|startofcontext|>":7,"<|unklang|>":8,"<|clean|>":9},
  "special_ids": [1,3,4,5,7,8,9],
  "pieces": ["\u2581","<|nospeech|>","a","<|endoftext|>","<|startoftranscript|>","<|pnc|>","b","<|startofcontext|>","<|unklang|>","<|clean|>"]
})JSON";
        }
        bool voc_rejected = false;
        try {
            (void)load_cohere_vocab(tmp_voc.string());
        } catch (const std::runtime_error &) {
            voc_rejected = true;
        }
        check(voc_rejected, "P2.4: load_cohere_vocab rejects rms_norm_eps=1e-100 underflowing to zero");

        {
            std::ofstream out(tmp_voc);
            out << R"JSON({
  "dec_vocab": 10,
  "rms_norm_eps": 1e-6,
  "rope_theta": 10000.0,
  "eos_id": 2,
  "nospeech_id": 1,
  "max_length": 512,
  "control_ids": {"\u2581":0,"<|nospeech|>":1,"<|endoftext|>":3,"<|startoftranscript|>":4,"<|pnc|>":5,"<|startofcontext|>":7,"<|unklang|>":8,"<|clean|>":9},
  "special_ids": [1,3,4,5,7,8,9],
  "pieces": ["\u2581","<|nospeech|>","a","<|endoftext|>","<|startoftranscript|>","<|pnc|>","b","<|startofcontext|>","<|unklang|>","<|clean|>"]
})JSON";
        }
        voc_rejected = false;
        try {
            (void)load_cohere_vocab(tmp_voc.string());
        } catch (const std::runtime_error &) {
            voc_rejected = true;
        }
        check(voc_rejected, "P2.4: load_cohere_vocab rejects eos_id mismatching <|endoftext|>");

        fs::remove(tmp_st);
        fs::remove(tmp_voc);
    }
}

void test_idle_scratch_reclaim() {
    using namespace dictate::cohere;

    // 1. End-to-end CohereBackend subclass (mel + subsampling + ScratchShareGuard + decoder):
    //    verifies scratch grows during transcription, drops to 0 bytes on trim_idle_scratch() while weights stay
    //    resident, and produces bit-for-bit identical output on replay.
    {
        auto zero_m8 = [](size_t rows, size_t cols) {
            CohereMatrix8 m{};
            m.owned_w.assign(rows * cols, int8_t(0));
            m.scale.assign(rows, 1.0f);
            m.rows = rows;
            m.cols = cols;
            return m;
        };

        CohereVocab voc{};
        voc.enc_hidden = 768;
        voc.enc_layers = 24;
        voc.enc_heads = 8;
        voc.dec_hidden = 1024;
        voc.dec_layers = 4;
        voc.dec_q_heads = 8;
        voc.dec_kv_heads = 4;
        voc.dec_head_dim = 128;
        voc.dec_ffn = 3072;
        voc.dec_vocab = 64; // compact vocab for fast synthetic unit test; full 16384 checked below
        voc.eos_id = 3;
        voc.nospeech_id = 1;
        voc.max_length = 512;
        voc.control_ids = {
            {"\xE2\x96\x81", 0}, {"<|nospeech|>", 1}, {"<|endoftext|>", 3}, {"<|startoftranscript|>", 4},
            {"<|pnc|>", 5},      {"<|startofcontext|>", 7}, {"<|unklang|>", 8}, {"<|clean|>", 9},
            {"<|verbatim|>", 10}, {"<|en|>", 11},
        };
        voc.is_special.assign(size_t(voc.dec_vocab), 0);
        for (const auto &[tok, id] : voc.control_ids) {
            (void)tok;
            voc.is_special[size_t(id)] = 1;
        }
        voc.raw_pieces.assign(size_t(voc.dec_vocab), "tok");
        voc.decoded_bytes.assign(size_t(voc.dec_vocab), " tok");
        voc.decoded_bytes[2] = " hello";
        voc.decoded_bytes[6] = " world";

        std::vector<float> fb(size_t(mels) * size_t(bins), 0.005f);
        std::vector<float> win(size_t(win_length), 1.0f);
        CohereMelFrontend mel(std::move(fb), win);

        CohereSubsampling sub{};
        sub.enc_hidden = voc.enc_hidden;
        sub.c0_wb.assign(size_t(sub_channels) * 10u, 0.001f);
        sub.dw1_w.assign(size_t(sub_channels) * 9u, 0.001f);
        sub.dw1_b.assign(size_t(sub_channels), 0.f);
        sub.pw1_w.assign(size_t(sub_channels) * size_t(sub_channels), 0.001f);
        sub.pw1_b.assign(size_t(sub_channels), 0.f);
        sub.dw2_w.assign(size_t(sub_channels) * 9u, 0.001f);
        sub.dw2_b.assign(size_t(sub_channels), 0.f);
        sub.pw2_w.assign(size_t(sub_channels) * size_t(sub_channels), 0.001f);
        sub.pw2_b.assign(size_t(sub_channels), 0.f);
        sub.out_w_f16.assign(size_t(voc.enc_hidden) * size_t(sub_channels * sub_freq), float16_t(0.001f));
        sub.out_b.assign(size_t(voc.enc_hidden), 0.f);

        CohereDecoder dec{};
        dec.vocab = voc;
        dec.final_norm.assign(size_t(voc.dec_hidden), 1.0f);
        dec.rope_inv_freq.assign(size_t(voc.dec_head_dim / 2), 1.0f);
        dec.special_embeds.ids = {0, 1, 3, 4, 5, 7, 8, 9, 10, 11};
        dec.special_embeds.vecs.assign(dec.special_embeds.ids.size() * size_t(voc.dec_hidden), 0.f);
        // Prompt last token (id=11 -> index 9) has e_0 = 1.0 -> RMSNorm outputs [32, 0, ...].
        dec.special_embeds.vecs[9 * size_t(voc.dec_hidden) + 0] = 1.0f;

        std::vector<float> lm(size_t(voc.dec_vocab) * size_t(voc.dec_hidden), 0.f);
        // From prompt (axis 0) -> token 2 (" hello"): dot(lm[2])=1 > 0.
        // From token 2 ([1, 4, 0]) -> token 6 (" world"): dot(lm[6])=20 > dot(lm[2])=17.
        // From token 6 ([0, 5, 8]) -> token 3 (EOS): dot(lm[3])=96 > dot(lm[6])=89.
        lm[2 * size_t(voc.dec_hidden) + 0] = 1.0f;
        lm[2 * size_t(voc.dec_hidden) + 1] = 4.0f;
        lm[6 * size_t(voc.dec_hidden) + 1] = 5.0f;
        lm[6 * size_t(voc.dec_hidden) + 2] = 8.0f;
        lm[3 * size_t(voc.dec_hidden) + 2] = 12.0f;
        dec.lm_head = dictate::simd::quantize_matrix(lm.data(), nullptr, size_t(voc.dec_vocab), size_t(voc.dec_hidden));
        dec.special_embeds.vecs[2 * size_t(voc.dec_hidden) + 2] = 12.0f; // exact FP32 EOS row (id=3)

        const int qkv_rows = (voc.dec_q_heads + 2 * voc.dec_kv_heads) * voc.dec_head_dim;
        for (int l = 0; l < voc.dec_layers; ++l) {
            CohereDecoderLayer ly{};
            ly.self_norm.assign(size_t(voc.dec_hidden), 1.0f);
            ly.self_qkv = zero_m8(size_t(qkv_rows), size_t(voc.dec_hidden));
            ly.self_o = zero_m8(size_t(voc.dec_hidden), size_t(voc.dec_hidden));
            ly.self_qn.assign(size_t(voc.dec_head_dim), 1.0f);
            ly.self_kn.assign(size_t(voc.dec_head_dim), 1.0f);
            ly.cross_norm.assign(size_t(voc.dec_hidden), 1.0f);
            ly.cross_q = zero_m8(size_t(voc.dec_hidden), size_t(voc.dec_hidden));
            ly.cross_kv = zero_m8(size_t(2 * voc.dec_hidden), size_t(voc.enc_hidden));
            ly.cross_o = zero_m8(size_t(voc.dec_hidden), size_t(voc.dec_hidden));
            ly.cross_qn.assign(size_t(voc.dec_head_dim), 1.0f);
            ly.cross_kn.assign(size_t(voc.dec_head_dim), 1.0f);
            ly.ffn_norm.assign(size_t(voc.dec_hidden), 1.0f);
            ly.ffn_gu = zero_m8(size_t(2 * voc.dec_ffn), size_t(voc.dec_hidden));
            ly.ffn_down = zero_m8(size_t(voc.dec_hidden), size_t(voc.dec_ffn));
            dec.layers.push_back(std::move(ly));
        }

        class SyntheticCohereBackend final : public CohereBackend {
            std::vector<float> enc_row_;

          protected:
            int encode_piece(const float *samples, size_t n, const float *&enc_out) override {
                int mel_frames = 0;
                const auto &mel_out = mel_.compute(samples, int(n), mel_frames, mel_scratch_);
                if (mel_frames <= 0)
                    return 0;
                int valid_t = 0;
                const auto &planar = sub_.run(mel_out.data(), mel_frames, sub_scratch_, valid_t);
                if (valid_t <= 0)
                    return 0;
                const int d_enc = sub_.enc_hidden;
                enc_row_.resize(size_t(valid_t) * size_t(d_enc));
                for (int t = 0; t < valid_t; ++t) {
                    for (int c = 0; c < d_enc; ++c)
                        enc_row_[size_t(t) * size_t(d_enc) + size_t(c)] = planar[size_t(c) * size_t(valid_t) + size_t(t)];
                }
                enc_out = enc_row_.data();
                return valid_t;
            }

          public:
            explicit SyntheticCohereBackend(CohereCpuHead &&head) : CohereBackend(std::move(head)) {}
            const char *encoder_device() const override { return "Synthetic"; }
            void trim_idle_scratch() override {
                CohereBackend::trim_idle_scratch();
                std::vector<float>().swap(enc_row_);
            }
            size_t total_scratch_bytes() const noexcept {
                return scratch_capacity_bytes() + enc_row_.capacity() * sizeof(float);
            }
            size_t mel_bytes() const noexcept { return mel_scratch_.capacity_bytes(); }
            size_t sub_bytes() const noexcept { return sub_scratch_.capacity_bytes(); }
            size_t dec_bytes() const noexcept { return dec_scratch_.capacity_bytes(); }
            size_t enc_row_bytes() const noexcept { return enc_row_.capacity() * sizeof(float); }
            size_t weight_bytes() const noexcept { return decoder_.total_weight_bytes() + sub_.heap_weight_bytes(); }
            const dictate::simd::LaneTeam *decoder_team() const noexcept { return decoder_.persistent_team(); }
        };

        SyntheticCohereBackend backend(CohereCpuHead{nullptr, std::move(mel), std::move(sub), std::move(dec)});
        const size_t weights_before = backend.weight_bytes();
        check(backend.total_scratch_bytes() == 0, "fresh CohereBackend starts with 0 scratch capacity");

        // Full 8.96 s ANE bucket chunk (143,360 samples -> 896 mel frames -> 112 encoder frames).
        std::vector<float> audio(ane_max_chunk_samples, 0.f);
        for (size_t i = 0; i < audio.size(); ++i)
            audio[i] = 0.25f * std::sin(float(i) * 0.05f);

        const auto words_before = backend.words(audio, dictate::Language::en);
        check(words_before.size() == 2 && words_before[0].text == "hello" && words_before[1].text == "world",
              "synthetic CohereBackend decodes expected 'hello world' sequence");

        const size_t mel_b = backend.mel_bytes();
        const size_t sub_b = backend.sub_bytes();
        const size_t dec_b = backend.dec_bytes();
        const size_t enc_b = backend.enc_row_bytes();
        const size_t peak_scratch = backend.total_scratch_bytes();
        std::cout << "cohere-core-test: peak idle scratch at 8.96 s = " << (double(peak_scratch) / (1024.0 * 1024.0))
                  << " MiB (mel=" << (double(mel_b) / (1024.0 * 1024.0))
                  << " MiB, sub=" << (double(sub_b) / (1024.0 * 1024.0))
                  << " MiB, dec+shared=" << (double(dec_b) / (1024.0 * 1024.0))
                  << " MiB, enc_row=" << (double(enc_b) / (1024.0 * 1024.0)) << " MiB)" << std::endl;
        check(mel_b > 1900u * 1024u, "mel scratch exceeds 1.9 MiB on full 8.96 s chunk");
        check(sub_b > 300u * 1024u, "subsampling planar scratch exceeds 300 KiB on full 8.96 s chunk");
        check(dec_b > 8u * 1024u * 1024u && dec_b < 13u * 1024u * 1024u,
              "decoder + height-tiled ScratchShareGuard arenas stay bounded in (8, 13) MiB on full 8.96 s chunk");
        check(enc_b >= size_t(bucket_large) * 768u * sizeof(float), "enc_row holds full [112][768] float output");
        check(peak_scratch > 12u * 1024u * 1024u && peak_scratch < 16u * 1024u * 1024u,
              "total CohereBackend scratch stays bounded in (12, 16) MiB before trim");

        // Reclaim idle scratch and verify EVERY scratch vector drops to 0 bytes, LaneTeam releases idle worker
        // stacks, and all loaded weights stay intact.
        check(backend.decoder_team() != nullptr, "decode populates persistent LaneTeam");
        backend.trim_idle_scratch();
        check(backend.mel_bytes() == 0 && backend.sub_bytes() == 0 && backend.dec_bytes() == 0 &&
                  backend.enc_row_bytes() == 0 && backend.total_scratch_bytes() == 0,
              "trim_idle_scratch drops all Cohere scratch buffer capacities to 0");
        check(backend.decoder_team() == nullptr,
              "trim_idle_scratch resets decoder LaneTeam to release idle worker stacks");
        check(backend.weight_bytes() == weights_before,
              "trim_idle_scratch keeps all loaded decoder & subsampling weights completely resident");

        // Second transcription after trim must lazily regrow scratch + LaneTeam and produce bit-identical words.
        const auto words_after = backend.words(audio, dictate::Language::en);
        check(backend.decoder_team() != nullptr, "subsequent decode lazily recreates decoder LaneTeam");
        check(words_after.size() == words_before.size(),
              "transcription after trim_idle_scratch returns identical word count");
        for (size_t i = 0; i < words_before.size(); ++i) {
            check(words_after[i].text == words_before[i].text &&
                      words_after[i].start_sample == words_before[i].start_sample &&
                      words_after[i].end_sample == words_before[i].end_sample &&
                      words_after[i].confidence == words_before[i].confidence &&
                      words_after[i].margin == words_before[i].margin,
                  "transcription after trim_idle_scratch is bit-for-bit identical");
        }
        check(backend.total_scratch_bytes() == peak_scratch,
              "scratch regrows cleanly to steady-state size on subsequent transcription");
    }

    // 2. Direct standalone CohereMelScratch::trim() + CohereSubsampling::Scratch::trim() + CohereDecoder::Scratch::trim().
    {
        std::vector<float> fb(size_t(mels) * size_t(bins), 0.01f);
        std::vector<float> win(size_t(win_length), 1.0f);
        CohereMelFrontend mel(std::move(fb), win);
        CohereMelScratch mel_sc;
        std::vector<float> wav(1600, 0.15f);
        int f1 = 0, f2 = 0;
        const std::vector<float> ref_mel = mel.compute(wav.data(), int(wav.size()), f1, mel_sc);
        check(mel_sc.capacity_bytes() > 0 && mel_sc.cached_frames == f1 && mel_sc.prev_len == int(wav.size()),
              "CohereMelScratch populates buffers and prefix cache");
        mel_sc.trim();
        check(mel_sc.capacity_bytes() == 0 && mel_sc.cached_frames == 0 && mel_sc.prev_len == 0 &&
                  mel_sc.last_prefix_same == 0 && mel_sc.prev_fb == nullptr && mel_sc.prev_hann == nullptr,
              "CohereMelScratch::trim zeroes capacity and invalidates prefix cache metadata");
        const std::vector<float> replay_mel = mel.compute(wav.data(), int(wav.size()), f2, mel_sc);
        check(f1 == f2 && ref_mel == replay_mel, "CohereMelFrontend output is bit-identical after mel_sc.trim()");
        (void)mel.compute(wav.data(), int(wav.size()), f2, mel_sc);
        check(mel_sc.last_prefix_same == wav.size(), "CohereMelFrontend records exact bit-identical prefix length");
    }
}

void test_self_speculative_prefix_batch_bit_exactness() {
    using namespace dictate::cohere;

    // 1. Multi-layer (3L, GQA 4Q/2KV, hd=64, d_dec=256) deterministic 6-token sequence -> EOS:
    //    verifies bit-for-bit identity across full draft match, prefix draft + continuation, mismatch at 0,
    //    mid-draft mismatch, over-long draft (early EOS), malformed/EOS draft truncation, 1-lane vs 4-lane,
    //    and zero scratch buffer reallocation across draft_count transitions.
    {
        CohereDecoder dec{};
        dec.vocab.enc_hidden = 64;
        dec.vocab.dec_hidden = 256;
        dec.vocab.dec_layers = 3;
        dec.vocab.dec_q_heads = 4;
        dec.vocab.dec_kv_heads = 2;
        dec.vocab.dec_head_dim = 64;
        dec.vocab.dec_ffn = 256;
        dec.vocab.dec_vocab = 32;
        dec.vocab.eos_id = 3;
        dec.vocab.nospeech_id = 1;
        dec.vocab.max_length = 32;
        dec.vocab.control_ids = {
            {"\xE2\x96\x81", 0}, {"<|nospeech|>", 1}, {"<|endoftext|>", 3}, {"<|startoftranscript|>", 4},
            {"<|pnc|>", 5},      {"<|startofcontext|>", 7}, {"<|unklang|>", 8}, {"<|clean|>", 9},
            {"<|verbatim|>", 10}, {"<|en|>", 11},
        };
        dec.vocab.is_special.assign(32, 0);
        for (int id : {1, 3, 4, 5, 7, 8, 9, 10, 11})
            dec.vocab.is_special[size_t(id)] = 1;
        dec.vocab.decoded_bytes.assign(32, "x");
        dec.vocab.decoded_bytes[0] = " ";
        const std::array<int, 6> seq_toks = {12, 13, 14, 15, 16, 17};
        const std::array<const char *, 6> seq_pieces = {" alpha", " beta", " gamma", ",", " delta", "."};
        for (size_t i = 0; i < seq_toks.size(); ++i)
            dec.vocab.decoded_bytes[size_t(seq_toks[i])] = seq_pieces[i];

        const auto make_sin_m8 = [](size_t rows, size_t cols, float scale, float phase) {
            std::vector<float> buf(rows * cols);
            for (size_t i = 0; i < buf.size(); ++i)
                buf[i] = scale * std::sin(float(i + 1) * 0.053f + phase);
            return dictate::simd::quantize_matrix(buf.data(), nullptr, rows, cols);
        };

        // Chain basis axes 0..6 via layer-0 FFN while keeping non-zero self/cross attention on layers 1..2 so causal
        // self-KV cache and L1 cross-attention alignment (align_layer = 1) actively depend on every token position.
        std::vector<float> lm(32 * 256, 0.f);
        for (size_t i = 0; i < seq_toks.size(); ++i)
            lm[size_t(seq_toks[i]) * 256 + i + 1] = 1.0f;
        lm[3 * 256 + 7] = 1.0f; // step 6 -> EOS (id=3)
        dec.lm_head = dictate::simd::quantize_matrix(lm.data(), nullptr, 32, 256);

        dec.special_embeds.ids = {0, 1, 3, 4, 5, 7, 8, 9, 10, 11};
        dec.special_embeds.vecs.assign(dec.special_embeds.ids.size() * 256, 0.f);
        dec.special_embeds.vecs[2 * 256 + 7] = 1.0f; // id=3 exact FP32 EOS override
        dec.special_embeds.vecs[9 * 256 + 0] = 1.0f; // id=11 (<|en|>) -> axis 0
        dec.final_norm.assign(256, 1.0f);
        dec.rope_inv_freq.resize(32);
        for (int j = 0; j < 32; ++j)
            dec.rope_inv_freq[size_t(j)] = float(1.0 / std::pow(10000.0, double(2 * j) / 64.0));

        for (int l = 0; l < 3; ++l) {
            CohereDecoderLayer ly{};
            ly.self_norm.assign(256, 1.0f);
            ly.self_qkv = make_sin_m8(size_t((4 + 2 * 2) * 64), 256, 0.015f, float(l) + 0.1f);
            ly.self_o = make_sin_m8(256, 256, 0.005f, float(l) + 0.2f);
            ly.self_qn.assign(64, 1.0f);
            ly.self_kn.assign(64, 1.0f);
            ly.cross_norm.assign(256, 1.0f);
            ly.cross_q = make_sin_m8(256, 256, 0.02f, float(l) + 0.3f);
            ly.cross_kv = make_sin_m8(512, 64, 0.03f, float(l) + 0.4f);
            ly.cross_o = make_sin_m8(256, 256, 0.005f, float(l) + 0.5f);
            ly.cross_qn.assign(64, 1.0f);
            ly.cross_kn.assign(64, 1.0f);
            ly.ffn_norm.assign(256, 1.0f);
            if (l == 0) {
                std::vector<float> gu(512 * 256, 0.f), down(256 * 256, 0.f);
                for (size_t k = 0; k < 7; ++k) {
                    gu[k * 256 + k] = 1.0f;
                    gu[(256 + k) * 256 + k] = 1.0f;
                    down[(k + 1) * 256 + k] = 12.0f;
                }
                ly.ffn_gu = dictate::simd::quantize_matrix(gu.data(), nullptr, 512, 256);
                ly.ffn_down = dictate::simd::quantize_matrix(down.data(), nullptr, 256, 256);
            } else {
                ly.ffn_gu = make_sin_m8(512, 256, 0.004f, float(l) + 0.6f);
                ly.ffn_down = make_sin_m8(256, 256, 0.004f, float(l) + 0.7f);
            }
            dec.layers.push_back(std::move(ly));
        }

        constexpr int valid_t = 20;
        const size_t n_samples = size_t(valid_t) * frame_samples;
        std::vector<float> enc_row(size_t(valid_t) * 64);
        for (size_t i = 0; i < enc_row.size(); ++i)
            enc_row[i] = 0.25f * std::sin(float(i + 1) * 0.09f);

        CohereDecoder::Scratch ref_sc{};
        const auto ref_words = dec.decode(enc_row.data(), valid_t, n_samples, dictate::Language::en, true, 1, ref_sc);
        check(ref_sc.gen_ids.size() == 6 && !ref_words.empty(), "speculative ref: generated expected 6-token sequence");

        const std::vector<std::vector<int>> drafts = {
            ref_sc.gen_ids,                                         // exact full match -> EOS in 0 single-token steps
            {12, 13, 14},                                           // partial prefix match + 3 single-token steps
            {20, 13, 14, 15, 16, 17},                               // mismatch at index 0
            {12, 13, 14, 22, 16, 17},                               // mismatch at index 3
            {12, 13, 14, 15, 16, 17, 18, 19, 20},                   // over-long draft (early EOS at step 6)
            {12, 13, 3, 15, 16},                                    // EOS inside draft (cleanly truncated before EOS)
            {12, 13, -1, 999},                                      // out-of-range IDs inside draft (cleanly truncated)
        };

        CohereDecoder::Scratch reuse_sc{};
        (void)dec.decode(enc_row.data(), valid_t, n_samples, dictate::Language::en, true, 4, reuse_sc);
        const float *pfx_ptr = reuse_sc.pf_x.data();
        const float *pfgu_ptr = reuse_sc.pf_gu.data();
        const float *lg_ptr = reuse_sc.logits.data();
        const float16_t *sk_ptr = reuse_sc.self_k.data();
        const float *ta_ptr = reuse_sc.token_attn.data();

        for (size_t lanes : {size_t(1), size_t(4)}) {
            for (const auto &draft : drafts) {
                const auto got = dec.decode(enc_row.data(), valid_t, n_samples, dictate::Language::en, true, lanes,
                                            reuse_sc, draft.data(), draft.size());
                check(reuse_sc.gen_ids == ref_sc.gen_ids, "speculative draft: gen_ids bit-for-bit identical");
                check(reuse_sc.gen_probs == ref_sc.gen_probs, "speculative draft: gen_probs bit-for-bit identical");
                check(reuse_sc.gen_margins == ref_sc.gen_margins, "speculative draft: gen_margins bit-for-bit identical");
                check(got.size() == ref_words.size(), "speculative draft: word count identical");
                for (size_t i = 0; i < got.size(); ++i) {
                    check(got[i].text == ref_words[i].text && got[i].start_sample == ref_words[i].start_sample &&
                              got[i].end_sample == ref_words[i].end_sample &&
                              got[i].confidence == ref_words[i].confidence && got[i].margin == ref_words[i].margin,
                          "speculative draft: Word fields bit-for-bit identical to non-drafted decode");
                }
                check(reuse_sc.pf_x.data() == pfx_ptr && reuse_sc.pf_gu.data() == pfgu_ptr &&
                          reuse_sc.logits.data() == lg_ptr && reuse_sc.self_k.data() == sk_ptr &&
                          reuse_sc.token_attn.data() == ta_ptr,
                      "speculative draft: zero scratch buffer reallocations across draft lengths");
            }
        }
    }

    // 2. Periodic repetition loop firing INSIDE batched draft verification must trim identically to sequential decode.
    {
        CohereDecoder dec{};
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
        dec.vocab.max_length = 48;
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
        dec.vocab.decoded_bytes[2] = " rep";

        const auto zero_m8 = [](size_t rows, size_t cols) {
            std::vector<float> buf(rows * cols, 0.f);
            return dictate::simd::quantize_matrix(buf.data(), nullptr, rows, cols);
        };
        std::vector<float> lm(16 * 16, 0.f);
        for (size_t c = 0; c < 16; ++c)
            lm[2 * 16 + c] = 1.0f;
        dec.lm_head = dictate::simd::quantize_matrix(lm.data(), nullptr, 16, 16);
        dec.special_embeds.ids = {0, 3, 4, 5, 7, 8, 9, 11};
        dec.special_embeds.vecs.assign(dec.special_embeds.ids.size() * 16, 0.f);
        for (size_t c = 0; c < 16; ++c)
            dec.special_embeds.vecs[7 * 16 + c] = 1.0f;
        dec.final_norm.assign(16, 1.0f);
        dec.rope_inv_freq.assign(4, 1.0f);

        CohereDecoderLayer ly{};
        ly.self_norm.assign(16, 1.0f);
        ly.self_qkv = zero_m8(32, 16);
        ly.self_o = zero_m8(16, 16);
        ly.self_qn.assign(8, 1.0f);
        ly.self_kn.assign(8, 1.0f);
        ly.cross_norm.assign(16, 1.0f);
        ly.cross_q = zero_m8(16, 16);
        ly.cross_kv = zero_m8(32, 16);
        ly.cross_o = zero_m8(16, 16);
        ly.cross_qn.assign(8, 1.0f);
        ly.cross_kn.assign(8, 1.0f);
        ly.ffn_norm.assign(16, 1.0f);
        ly.ffn_gu = zero_m8(32, 16);
        ly.ffn_down = zero_m8(16, 16);
        dec.layers.push_back(std::move(ly));

        std::vector<float> enc_row(8 * 16, 0.f);
        const std::vector<int> rep_draft(8, 2);
        CohereDecoder::Scratch sc{};
        const auto words = dec.decode(enc_row.data(), 8, 8 * frame_samples, dictate::Language::en, true, 1, sc,
                                      rep_draft.data(), rep_draft.size());
        check(sc.gen_ids.size() == 1 && sc.gen_ids[0] == 2 && words.size() == 1 && words[0].text == "rep",
              "speculative draft: repetition guard fires inside verified batch and trims identically");
    }
}

void test_nonspeech_null_dominance_bos_chain_cap_and_zero_pad_trim() {
    using namespace dictate::cohere;

    // 1. trim_trailing_zero_pad strips >= 512 trailing exact-0.0f digital pad samples (LiveStream's 3,840-sample pad)
    //    while keeping short natural zero-crossing tails (< 512) untouched.
    {
        std::vector<float> cond(4800 + 3840, 0.f);
        for (size_t i = 0; i < 4800; ++i)
            cond[i] = 0.1f * std::sin(float(i + 1) * 0.1f);
        check(trim_trailing_zero_pad(cond.data(), cond.size()) == 4800,
              "trim_trailing_zero_pad strips 240 ms conditioned-window zero pad");
        std::vector<float> short_tail(4800 + 200, 0.f);
        for (size_t i = 0; i < 4800; ++i)
            short_tail[i] = 0.1f;
        check(trim_trailing_zero_pad(short_tail.data(), short_tail.size()) == short_tail.size(),
              "trim_trailing_zero_pad preserves < 512 trailing zero samples");
        std::vector<float> all_zero(4096, 0.f);
        check(trim_trailing_zero_pad(all_zero.data(), all_zero.size()) == 0,
              "trim_trailing_zero_pad returns 0 on pure digital silence");
    }

    // 2. Step-0 Bayes null dominance: on short cold snippets (<= 6 active frames, even when valid_t=9 due to 3 frames
    //    of conditioned-window zero pad), split null mass P(EOS) + P(<|nospeech|>) >= P(top1) abstains immediately
    //    instead of rolling BOS LM completion ("Thank you."), while > 6 active frames decode normally.
    {
        CohereDecoder dec{};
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
        dec.vocab.max_length = 16;
        dec.vocab.control_ids = {
            {"\xE2\x96\x81", 0}, {"<|nospeech|>", 1}, {"<|endoftext|>", 3}, {"<|startoftranscript|>", 4},
            {"<|pnc|>", 5},      {"<|startofcontext|>", 7}, {"<|unklang|>", 8}, {"<|clean|>", 9},
            {"<|verbatim|>", 10}, {"<|en|>", 11},
        };
        dec.vocab.is_special.assign(16, 0);
        for (int id : {1, 3, 4, 5, 7, 8, 9, 10, 11})
            dec.vocab.is_special[size_t(id)] = 1;
        dec.vocab.decoded_bytes.assign(16, "x");
        dec.vocab.decoded_bytes[0] = " ";
        dec.vocab.decoded_bytes[2] = " Thank";
        dec.vocab.decoded_bytes[6] = " you.";

        const auto zero_m8 = [](size_t rows, size_t cols) {
            std::vector<float> buf(rows * cols, 0.f);
            return dictate::simd::quantize_matrix(buf.data(), nullptr, rows, cols);
        };

        // At step 0 (prompt id=11 -> e_0, RMSNorm -> [4, 0, ...]):
        //   logit[2 (" Thank")] = 8.0, logit[3 (EOS)] = 7.8, logit[1 (nospeech)] = 7.8.
        // Neither EOS nor nospeech beats " Thank" individually, yet exp(-0.2) + exp(-0.2) = 1.637 > 1.0 (P_null > P_1)!
        std::vector<float> lm(16 * 16, 0.f);
        lm[2 * 16 + 0] = 2.0f;
        lm[2 * 16 + 1] = 2.0f; // embedding of token 2 activates axis 1 for step 1 (self-dot = 11.31)
        lm[6 * 16 + 1] = 6.0f; // step 1 strongly favors token 6 (" you.", dot = 16.97 > 11.31, P > 0.99)
        lm[6 * 16 + 2] = 2.0f; // embedding of token 6 activates axis 2 for step 2 -> EOS
        lm[3 * 16 + 2] = 25.0f;
        dec.lm_head = dictate::simd::quantize_matrix(lm.data(), nullptr, 16, 16);

        dec.special_embeds.ids = {0, 1, 3, 4, 5, 7, 8, 9, 11};
        dec.special_embeds.vecs.assign(dec.special_embeds.ids.size() * 16, 0.f);
        dec.special_embeds.vecs[1 * 16 + 0] = 1.95f; // id=1 (<|nospeech|>): dot = 7.8
        dec.special_embeds.vecs[2 * 16 + 0] = 1.95f; // id=3 (<|endoftext|>): dot = 7.8 at step 0
        dec.special_embeds.vecs[2 * 16 + 2] = 25.0f; // step 2 -> EOS (dot = 31.62 > 25.30)
        dec.special_embeds.vecs[8 * 16 + 0] = 1.0f;  // id=11 (<|en|>) -> e_0
        dec.final_norm.assign(16, 1.0f);
        dec.rope_inv_freq.assign(4, 1.0f);

        CohereDecoderLayer ly{};
        ly.self_norm.assign(16, 1.0f);
        ly.self_qkv = zero_m8(32, 16);
        ly.self_o = zero_m8(16, 16);
        ly.self_qn.assign(8, 1.0f);
        ly.self_kn.assign(8, 1.0f);
        ly.cross_norm.assign(16, 1.0f);
        ly.cross_q = zero_m8(16, 16);
        ly.cross_kv = zero_m8(32, 16);
        ly.cross_o = zero_m8(16, 16);
        ly.cross_qn.assign(8, 1.0f);
        ly.cross_kn.assign(8, 1.0f);
        ly.ffn_norm.assign(16, 1.0f);
        ly.ffn_gu = zero_m8(32, 16);
        ly.ffn_down = zero_m8(16, 16);
        dec.layers.push_back(std::move(ly));

        std::vector<float> enc_row(9 * 16, 0.f);
        CohereDecoder::Scratch sc{};
        // 5 active frames + 3 zero-pad frames (valid_t=8, active_samples=5*frame_samples) -> abstains!
        const auto short_words = dec.decode(enc_row.data(), 8, 8 * frame_samples, dictate::Language::en, true, 1, sc,
                                            nullptr, 0, 5 * frame_samples);
        check(short_words.empty() && sc.gen_ids.empty(),
              "step0_null_dominates: abstains on <= 6 active frames when P(EOS)+P(nospeech) >= P(top1)");

        // 8 active frames (> 6) -> decodes "Thank" (p0 < 0.65) + "you." (raw p1 > 0.99), AND chain-rule BOS cap
        // bounds word 1 ("you.") confidence to <= sc.gen_probs[0] (< 0.65)!
        const auto long_words = dec.decode(enc_row.data(), 8, 8 * frame_samples, dictate::Language::en, true, 1, sc,
                                           nullptr, 0, 8 * frame_samples);
        check(long_words.size() == 2 && long_words[0].text == "Thank" && long_words[1].text == "you.",
              "step0_null_dominates: > 6 active frames decode normally");
        check(sc.gen_probs.size() == 2 && sc.gen_probs[0] < 0.65f && sc.gen_probs[1] > 0.90f,
              "BOS chain-rule setup: step 0 is uncertain (< 0.65) while LM continuation step 1 is > 0.90");
        check(long_words[1].confidence <= sc.gen_probs[0] + 1e-6f,
              "BOS chain-rule cap: word 1 confidence is bounded by step-0 BOS probability");
    }
}

void test_e5rt_cache_sanitizer_stamps_fingerprint_and_storage_preflight() {
    namespace e5rt = dictate::cohere::e5rt;
    const fs::path root = fs::temp_directory_path() / "cohere_e5rt_cache_unit_test";
    fs::remove_all(root);
    fs::create_directories(root);

    const auto write_bytes = [](const fs::path &p, std::string_view data) {
        fs::create_directories(p.parent_path());
        std::ofstream out(p, std::ios::binary | std::ios::trunc);
        out.write(data.data(), std::streamsize(data.size()));
    };

    // 1. Hollow .bundle pruning, analytics.mil reclamation, active .tmp. preservation,
    //    and valid vs self-hashed vs dangling model.milhash alias handling.
    {
        const fs::path os_dir = root / "os_23A341";
        fs::create_directories(os_dir);

        // Valid iOS 27 ~3 KB descriptor bundle (H15.e5 + main/main_ane/model.anehash).
        const std::string valid_hash = "1111111111111111111111111111111111111111";
        write_bytes(os_dir / valid_hash / "H15.bundle" / "H15.e5", std::string(3072, 'E'));
        write_bytes(os_dir / valid_hash / "H15.bundle" / "main" / "main_ane" / "model.anehash", std::string(129, 'H'));

        // Analytics sub-bundle alongside valid bundle: must be reclaimed while valid H15.bundle survives.
        write_bytes(os_dir / valid_hash / "analytics.bundle" / "analytics.mil", "mil");
        write_bytes(os_dir / valid_hash / "analytics.bundle" / "H15.e5", "e5");

        // Hollow .bundle dirs: (a) missing .e5, (b) 0-byte .e5, (c) main_ane present without model.anehash.
        const std::string hollow_no_e5 = "2222222222222222222222222222222222222222";
        write_bytes(os_dir / hollow_no_e5 / "H15.bundle" / "main" / "main_ane" / "model.anehash", "hash");
        const std::string hollow_zero_e5 = "3333333333333333333333333333333333333333";
        write_bytes(os_dir / hollow_zero_e5 / "H15.bundle" / "H15.e5", "");
        const std::string hollow_no_anehash = "4444444444444444444444444444444444444444";
        write_bytes(os_dir / hollow_no_anehash / "H15.bundle" / "H15.e5", "e5data");
        fs::create_directories(os_dir / hollow_no_anehash / "H15.bundle" / "main" / "main_ane");

        // Active compiler .tmp. bundles (both top-level and nested) must survive untouched.
        write_bytes(os_dir / ".tmp.top_compile.bundle" / "partial.bin", "wip");
        const std::string active_parent = "5555555555555555555555555555555555555555";
        write_bytes(os_dir / active_parent / "H15.tmp.99.bundle" / "partial.bin", "wip");

        // Valid cross-dir alias with whitespace/newline -> preserved.
        const std::string alias_ok = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        write_bytes(os_dir / alias_ok / "model.milhash", "  " + valid_hash + "\r\n");

        // Self-hashed alias -> deleted.
        const std::string alias_self = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
        write_bytes(os_dir / alias_self / "model.milhash", alias_self + "\n");

        // Dangling alias pointing to pruned/missing dir -> deleted.
        const std::string alias_dangling = "cccccccccccccccccccccccccccccccccccccccc";
        write_bytes(os_dir / alias_dangling / "model.milhash", hollow_no_e5 + "\n");

        // Dir that had a hollow .bundle AND a valid model.milhash -> deleted (saw_sub_bundle == true).
        const std::string alias_hollow = "dddddddddddddddddddddddddddddddddddddddd";
        write_bytes(os_dir / alias_hollow / "model.milhash", valid_hash + "\n");
        write_bytes(os_dir / alias_hollow / "H15.bundle" / "H15.e5", "");

        check(e5rt::has_complete_e5_sub_bundle(os_dir / valid_hash / "H15.bundle") &&
                  !e5rt::has_complete_e5_sub_bundle(os_dir / valid_hash / "analytics.bundle") &&
                  !e5rt::has_complete_e5_sub_bundle(os_dir / hollow_no_anehash / "H15.bundle") &&
                  e5rt::read_trimmed_milhash_target(os_dir / alias_ok / "model.milhash") == valid_hash,
              "e5rt: lightweight has_complete_e5_sub_bundle and POSIX read_trimmed_milhash_target match");
        check(e5rt::count_compiled_e5_bundles(os_dir) == 1, "e5rt: counts only complete non-analytics .e5 hash dirs");
        e5rt::sanitize_e5_bundle_cache(os_dir, /*reset_if_no_e5=*/true);

        check(fs::is_directory(os_dir / valid_hash / "H15.bundle"), "e5rt: valid H15.bundle survives");
        check(!fs::exists(os_dir / valid_hash / "analytics.bundle"), "e5rt: analytics.mil sub-bundle reclaimed");
        check(!fs::exists(os_dir / hollow_no_e5), "e5rt: hollow bundle missing .e5 deleted");
        check(!fs::exists(os_dir / hollow_zero_e5), "e5rt: hollow bundle with 0-byte .e5 deleted");
        check(!fs::exists(os_dir / hollow_no_anehash), "e5rt: hollow bundle missing model.anehash deleted");
        check(fs::is_directory(os_dir / ".tmp.top_compile.bundle"), "e5rt: top-level .tmp. bundle preserved");
        check(fs::is_directory(os_dir / active_parent / "H15.tmp.99.bundle"), "e5rt: nested .tmp. bundle preserved");
        check(fs::is_directory(os_dir / alias_ok), "e5rt: valid cross-dir model.milhash alias preserved");
        check(!fs::exists(os_dir / alias_self), "e5rt: self-hashed model.milhash alias deleted");
        check(!fs::exists(os_dir / alias_dangling), "e5rt: dangling model.milhash alias deleted");
        check(!fs::exists(os_dir / alias_hollow), "e5rt: alias dir with hollow .bundle deleted");
        check(e5rt::count_compiled_e5_bundles(os_dir) == 1, "e5rt: valid bundle count unchanged after sanitize");

        // 1b. Coherent iOS 27 1:1 self-hashed <H_mil>/model.milhash pairing + e5vault snapshot/CacheDelete restore
        //     + oldest-first excess self-hash eviction on partial eviction.
        const fs::path os_ios27 = root / "os_24B156";
        const fs::path vault_root = root / "e5vault";
        for (int i = 0; i < 4; ++i) {
            const std::string e5_h(40, char('1' + i));
            const std::string mil_h(40, char('a' + i));
            write_bytes(os_ios27 / e5_h / "sub.bundle" / "H15.e5", std::string(3072, 'E'));
            write_bytes(os_ios27 / e5_h / "sub.bundle" / "main" / "main_ane" / "model.anehash", std::string(129, 'H'));
            const fs::path mf = os_ios27 / mil_h / "model.milhash";
            write_bytes(mf, mil_h + "\n");
            const struct timeval tv[2] = {{1700000100 + i * 10, 0}, {1700000100 + i * 10, 0}};
            check(::utimes(mf.c_str(), tv) == 0, "e5rt: set ordered mtimes on self-hashed model.milhash");
        }
        e5rt::sanitize_e5_bundle_cache(os_ios27, /*reset_if_no_e5=*/true, /*min_coherent_entries=*/3);
        const e5rt::E5CacheCounts c4 = e5rt::count_e5_cache_entries(os_ios27);
        check(c4.e5_bundles == 4 && c4.milhash_dirs == 4 && e5rt::is_coherent_warm_cache(c4, 3),
              "e5rt: all 4 iOS 27 self-hashed <H_mil>/model.milhash dirs survive when paired 1:1 with 4 .e5 bundles");

        // Snapshot to e5vault, simulate full CacheDelete wipe of os_ios27, and verify instant coherent restore.
        write_bytes(vault_root / "23A999" / "obsolete" / "old.bin", "stale_os");
        e5rt::snapshot_e5_cache_to_vault(os_ios27, vault_root / "24B156");
        fs::remove_all(os_ios27);
        fs::create_directories(os_ios27);
        e5rt::restore_e5_cache_from_vault(os_ios27, vault_root, "24B156", /*min_coherent_entries=*/3,
                                          /*reset_if_incomplete=*/true);
        check(!fs::exists(vault_root / "23A999"), "e5rt: vault restore GCs obsolete OS-build subdirectories");
        const e5rt::E5CacheCounts c_restored = e5rt::count_e5_cache_entries(os_ios27);
        check(c_restored.e5_bundles == 4 && c_restored.milhash_dirs == 4,
              "e5rt: e5vault restores all 4 .e5 bundles and 4 self-hashed model.milhash dirs after CacheDelete wipe");

        // Partial eviction of 2 .e5 dirs without manual utimes reset: proves snapshot + restore preserved exact
        // ordered mtimes across vault roundtrip, so oldest 2 ('a', 'b') evict first and newest 2 ('c', 'd') survive!
        fs::remove_all(os_ios27 / std::string(40, '1'));
        fs::remove_all(os_ios27 / std::string(40, '2'));
        e5rt::sanitize_e5_bundle_cache(os_ios27, /*reset_if_no_e5=*/false);
        check(!fs::exists(os_ios27 / std::string(40, 'a')) && !fs::exists(os_ios27 / std::string(40, 'b')),
              "e5rt: oldest excess self-hashed model.milhash dirs evicted first via preserved vault mtimes");
        check(fs::is_regular_file(os_ios27 / std::string(40, 'c') / "model.milhash") &&
                  fs::is_regular_file(os_ios27 / std::string(40, 'd') / "model.milhash"),
              "e5rt: newest paired self-hashed model.milhash dirs preserved on partial LRU eviction");

        // 1c. Zombie-resurrection & mtime-inversion regression test (20 legacy entries in e5vault, max_e5_entries=16):
        //     restore_e5_cache_from_vault must sanitize vault_os oldest-first by .e5/model.milhash file mtime and
        //     preserve mtimes when restoring, never evicting the newest 4 live build pairs!
        const fs::path os_zombie = root / "os_zombie_24B156";
        const fs::path vault_zombie = root / "e5vault_zombie";
        const auto hex40 = [](int idx, char prefix) {
            char buf[41];
            std::snprintf(buf, sizeof(buf), "%c%039d", prefix, idx);
            return std::string(buf);
        };
        for (int i = 0; i < 20; ++i) {
            const std::string eh = hex40(i, 'e');
            const std::string mh = hex40(i, 'f');
            const fs::path e5_file = vault_zombie / "24B156" / eh / "sub.bundle" / "H15.e5";
            const fs::path ane_file = vault_zombie / "24B156" / eh / "sub.bundle" / "main" / "main_ane" / "model.anehash";
            const fs::path mil_file = vault_zombie / "24B156" / mh / "model.milhash";
            write_bytes(e5_file, std::string(3072, 'E'));
            write_bytes(ane_file, std::string(129, 'H'));
            write_bytes(mil_file, mh + "\n");
            const struct timeval tv[2] = {{1700010000 + i * 60, 0}, {1700010000 + i * 60, 0}};
            check(::utimes(e5_file.c_str(), tv) == 0 && ::utimes(mil_file.c_str(), tv) == 0,
                  "e5rt: set monotonic mtimes on 20 vault entries");
            if (i >= 16) {
                // Live os_dir currently holds only the 4 newest entries [16..19] with their original mtimes.
                const fs::path live_e5 = os_zombie / eh / "sub.bundle" / "H15.e5";
                const fs::path live_ane = os_zombie / eh / "sub.bundle" / "main" / "main_ane" / "model.anehash";
                const fs::path live_mil = os_zombie / mh / "model.milhash";
                write_bytes(live_e5, std::string(3072, 'E'));
                write_bytes(live_ane, std::string(129, 'H'));
                write_bytes(live_mil, mh + "\n");
                check(::utimes(live_e5.c_str(), tv) == 0 && ::utimes(live_mil.c_str(), tv) == 0,
                      "e5rt: set live mtimes on newest 4 os_dir entries");
            }
        }
        e5rt::restore_e5_cache_from_vault(os_zombie, vault_zombie, "24B156", /*min_coherent_entries=*/3,
                                          /*reset_if_incomplete=*/true, /*max_e5_entries=*/16);
        e5rt::sanitize_e5_bundle_cache(os_zombie, /*reset_if_no_e5=*/true, /*min_coherent_entries=*/3,
                                       /*max_e5_entries=*/16);
        e5rt::snapshot_e5_cache_to_vault(os_zombie, vault_zombie / "24B156", /*max_e5_entries=*/16);
        const e5rt::E5CacheCounts cz_live = e5rt::count_e5_cache_entries(os_zombie);
        const e5rt::E5CacheCounts cz_vault = e5rt::count_e5_cache_entries(vault_zombie / "24B156");
        check(cz_live.e5_bundles == 16 && cz_live.milhash_dirs == 16 && cz_vault.e5_bundles == 16 &&
                  cz_vault.milhash_dirs == 16,
              "e5rt: both os_dir and e5vault converge to exact 16:16 bounded LRU cap");
        for (int i = 0; i < 4; ++i) {
            check(!fs::exists(os_zombie / hex40(i, 'e')) && !fs::exists(os_zombie / hex40(i, 'f')) &&
                      !fs::exists(vault_zombie / "24B156" / hex40(i, 'e')) &&
                      !fs::exists(vault_zombie / "24B156" / hex40(i, 'f')),
                  "e5rt: oldest 4 zombies permanently evicted from both os_dir and e5vault");
        }
        for (int i = 16; i < 20; ++i) {
            const fs::path live_e5 = os_zombie / hex40(i, 'e') / "sub.bundle" / "H15.e5";
            const fs::path live_mil = os_zombie / hex40(i, 'f') / "model.milhash";
            check(fs::is_regular_file(live_e5) && fs::is_regular_file(live_mil),
                  "e5rt: newest 4 live build pairs survive restore+prune without mtime inversion");
            check(e5rt::path_mtime_ns(live_e5) == int64_t(1700010000 + i * 60) * 1000000000LL,
                  "e5rt: live .e5 mtime_ns preserved identically");
        }
    }

    // 2. Child-only reset_if_no_e5: keeps os_dir inode alive while removing stray children,
    //    unless an active .tmp. compile is in flight.
    {
        const fs::path os_dir = root / "os_reset";
        fs::create_directories(os_dir);
        struct stat before_st {};
        check(::stat(os_dir.c_str(), &before_st) == 0, "e5rt: stat os_dir before reset");

        // Active .tmp. blocks reset_if_no_e5 from wiping stray dot-entries.
        write_bytes(os_dir / ".tmp.live.bundle" / "wip", "x");
        write_bytes(os_dir / ".stray_dot" / "keep", "k");
        e5rt::sanitize_e5_bundle_cache(os_dir, /*reset_if_no_e5=*/true);
        check(fs::exists(os_dir / ".tmp.live.bundle") && fs::exists(os_dir / ".stray_dot"),
              "e5rt: active .tmp. prevents reset_if_no_e5 wipe");

        // Once .tmp. finishes/disappears and 0 valid .e5 exist, reset_if_no_e5 wipes children but preserves os_dir.
        fs::remove_all(os_dir / ".tmp.live.bundle");
        write_bytes(os_dir / "stray_file.txt", "stale");
        e5rt::sanitize_e5_bundle_cache(os_dir, /*reset_if_no_e5=*/true);
        check(fs::is_directory(os_dir), "e5rt: reset_if_no_e5 keeps os_dir alive");
        struct stat after_st {};
        check(::stat(os_dir.c_str(), &after_st) == 0 && after_st.st_ino == before_st.st_ino,
              "e5rt: reset_if_no_e5 preserves os_dir inode");
        check(fs::is_empty(os_dir), "e5rt: reset_if_no_e5 clears all stale children inside os_dir");
    }

    // 3. Atomic warm-stamp & plan-cache roundtrip + dual-bucket sibling preservation + bounded LRU GC.
    {
        const fs::path caches = root / "caches";
        fs::create_directories(caches);
        const std::string fp1 = "v2;os=23A1;k=1;fn=t112;s=coreml_q4/encoder_s0.mlmodelc";
        const std::string fp2 = "v2;os=23A1;k=1;fn=t32;s=coreml_q4/encoder_s0.mlmodelc";
        const fs::path stamp1 = e5rt::warm_stamp_path(caches, fp1);
        const fs::path stamp2 = e5rt::warm_stamp_path(caches, fp2);
        const fs::path unrelated = caches / "keep-me.stamp";
        write_bytes(unrelated, "unrelated");

        check(!e5rt::has_warm_stamp(stamp1, fp1), "e5rt: missing warm stamp returns false");
        e5rt::write_warm_stamp(stamp1, fp1);
        check(e5rt::has_warm_stamp(stamp1, fp1), "e5rt: written warm stamp matches exact fingerprint");
        check(!e5rt::has_warm_stamp(stamp1, fp2), "e5rt: warm stamp rejects mismatched fingerprint");

        e5rt::write_warm_stamp(stamp2, fp2);
        check(e5rt::has_warm_stamp(stamp2, fp2), "e5rt: new warm stamp matches");
        check(e5rt::has_warm_stamp(stamp1, fp1),
              "e5rt: writing t32 warm stamp preserves sibling t112 warm stamp");
        check(fs::is_regular_file(unrelated), "e5rt: warm stamp GC preserves unrelated files");

        const fs::path plan1 = e5rt::plan_cache_path(caches, fp1, "encoder_t112");
        const fs::path plan2 = e5rt::plan_cache_path(caches, fp2, "encoder_t32");
        const dictate::CoreMLPlanStats s_in{5583, 5583, 0, 0, 16};
        const dictate::CoreMLPlanStats s_t32{5583, 5583, 0, 0, 16};
        check(!e5rt::read_cached_plan_stats(plan1, fp1).has_value(), "e5rt: missing plan cache returns nullopt");
        e5rt::write_cached_plan_stats(plan1, fp1, s_in);
        const auto s_got = e5rt::read_cached_plan_stats(plan1, fp1);
        check(s_got.has_value() && s_got->total_ops == 5583 && s_got->ane_ops == 5583 && s_got->ane_cores == 16,
              "e5rt: plan cache roundtrips exact CoreMLPlanStats");
        check(!e5rt::read_cached_plan_stats(plan1, fp2).has_value(), "e5rt: plan cache rejects wrong fingerprint");

        // Zero total_ops is ignored; corrupt sum > total_ops is rejected.
        const fs::path plan_zero = caches / "ane-dictate-plan-zero.cache";
        e5rt::write_cached_plan_stats(plan_zero, fp1, dictate::CoreMLPlanStats{0, 0, 0, 0, 0});
        check(!fs::exists(plan_zero), "e5rt: write_cached_plan_stats ignores total_ops == 0");
        const fs::path plan_bad = caches / "ane-dictate-plan-bad.cache";
        write_bytes(plan_bad, fp1 + "\n10 8 4 0 16\n");
        check(!e5rt::read_cached_plan_stats(plan_bad, fp1).has_value(), "e5rt: rejects corrupt op sums > total_ops");

        e5rt::write_cached_plan_stats(plan2, fp2, s_t32);
        check(e5rt::read_cached_plan_stats(plan2, fp2).has_value(), "e5rt: new t32 plan cache readable");
        check(e5rt::read_cached_plan_stats(plan1, fp1).has_value(),
              "e5rt: write_cached_plan_stats preserves sibling t112 plan cache alongside t32");

        // Bounded LRU cap (8) evicts only the oldest files beyond the cap while keeping the newest 8.
        const struct timeval old_tv[2] = {{1700000000, 0}, {1700000000, 0}};
        check(::utimes(stamp1.c_str(), old_tv) == 0 && ::utimes(stamp2.c_str(), old_tv) == 0 &&
                  ::utimes(plan1.c_str(), old_tv) == 0 && ::utimes(plan2.c_str(), old_tv) == 0 &&
                  ::utimes(plan_bad.c_str(), old_tv) == 0,
              "e5rt: set baseline old mtimes for bounded LRU check");
        std::vector<fs::path> extra_stamps;
        std::vector<fs::path> extra_plans;
        for (int idx = 0; idx < 8; ++idx) {
            const std::string fp_n = "v2;os=23B" + std::to_string(idx) + ";k=1;fn=t112;s=coreml_q4/encoder_s0.mlmodelc";
            const fs::path st_n = e5rt::warm_stamp_path(caches, fp_n);
            const fs::path pl_n = e5rt::plan_cache_path(caches, fp_n, "encoder_t112");
            const struct timeval tv_n[2] = {{1700001000 + idx * 10, 0}, {1700001000 + idx * 10, 0}};
            e5rt::write_warm_stamp(st_n, fp_n);
            e5rt::write_cached_plan_stats(pl_n, fp_n, s_in);
            check(::utimes(st_n.c_str(), tv_n) == 0 && ::utimes(pl_n.c_str(), tv_n) == 0,
                  "e5rt: set ordered mtime on LRU entry");
            extra_stamps.push_back(st_n);
            extra_plans.push_back(pl_n);
        }
        check(!fs::exists(stamp1) && !fs::exists(stamp2),
              "e5rt: write_warm_stamp evicts oldest warm stamps beyond LRU cap 8");
        check(!fs::exists(plan1) && !fs::exists(plan2) && !fs::exists(plan_bad),
              "e5rt: write_cached_plan_stats evicts oldest stale plan caches beyond LRU cap 8");
        for (size_t idx = 0; idx < extra_stamps.size(); ++idx) {
            check(fs::exists(extra_stamps[idx]) && fs::exists(extra_plans[idx]),
                  "e5rt: newest 8 warm stamps and 8 plan caches survive LRU cap");
        }
        check(fs::is_regular_file(unrelated), "e5rt: LRU eviction preserves unrelated files");
    }

    // 4. stage_cache_fingerprint container-UUID invariance, MultiFunction function_name isolation & sensitivity.
    {
        const fs::path stage_a = root / "Container-UUID-AAAA" / "coreml_q4" / "encoder_s0.mlmodelc";
        const fs::path stage_b = root / "Container-UUID-BBBB" / "coreml_q4" / "encoder_s0.mlmodelc";
        const struct timeval fixed_tv[2] = {{1700000000, 0}, {1700000000, 0}};
        for (const fs::path &sp : {stage_a, stage_b}) {
            write_bytes(sp / "coremldata.bin", "meta-1234");
            write_bytes(sp / "model.mil", "program(1.3){}");
            write_bytes(sp / "weights" / "weight.bin", std::string(1024, 'W'));
            for (const char *rel : {"coremldata.bin", "model.mil", "weights/weight.bin"}) {
                const fs::path f = sp / rel;
                check(::utimes(f.c_str(), fixed_tv) == 0, "e5rt: set deterministic mtime");
            }
        }
        const std::string fp_a = e5rt::stage_cache_fingerprint({stage_a}, "23A341");
        const std::string fp_b = e5rt::stage_cache_fingerprint({stage_b}, "23A341");
        check(fp_a == fp_b, "e5rt: stage_cache_fingerprint is invariant to iOS Data-container UUID rotation");
        check(e5rt::stage_cache_fingerprint({stage_a}, "23A341", "") == fp_a,
              "e5rt: empty function_name preserves base fingerprint format");
        check(e5rt::stage_cache_fingerprint({stage_a}, "23A342") != fp_a,
              "e5rt: stage_cache_fingerprint changes when OS build changes");

        const std::string fp_t32_a = e5rt::stage_cache_fingerprint({stage_a}, "23A341", "t32");
        const std::string fp_t32_b = e5rt::stage_cache_fingerprint({stage_b}, "23A341", "t32");
        const std::string fp_t112_a = e5rt::stage_cache_fingerprint({stage_a}, "23A341", "t112");
        check(fp_t32_a == fp_t32_b,
              "e5rt: MultiFunction stage_cache_fingerprint remains invariant to container UUID rotation");
        check(fp_t32_a != fp_t112_a && fp_t32_a != fp_a && fp_t112_a != fp_a,
              "e5rt: stage_cache_fingerprint differs between t32, t112, and legacy on identical stage paths");
        check(e5rt::warm_stamp_path(root, fp_t32_a) != e5rt::warm_stamp_path(root, fp_t112_a),
              "e5rt: MultiFunction t32 and t112 produce distinct warm stamp paths");
        const std::string fp_bin1 =
            e5rt::stage_cache_fingerprint({stage_a}, "23A341", "t112", "00112233445566778899aabbccddeeff");
        const std::string fp_bin2 =
            e5rt::stage_cache_fingerprint({stage_a}, "23A341", "t112", "ffeeddccbbaa99887766554433221100");
        check(e5rt::stage_cache_fingerprint({stage_a}, "23A341", "t112", "") == fp_t112_a,
              "e5rt: empty binary_uuid preserves backward-compatible fingerprint");
        check(fp_bin1 != fp_t112_a && fp_bin1 != fp_bin2 &&
                  e5rt::warm_stamp_path(root, fp_bin1) != e5rt::warm_stamp_path(root, fp_bin2),
              "e5rt: binary_uuid isolates warm stamps across re-linked/re-signed Mach-O builds");
        const std::string fp_sig1 = e5rt::stage_cache_fingerprint(
            {stage_a}, "23A341", "t112", "00112233445566778899aabbccddeeff:aaaabbbbccccdddd0000111122223333");
        const std::string fp_sig2 = e5rt::stage_cache_fingerprint(
            {stage_a}, "23A341", "t112", "00112233445566778899aabbccddeeff:ffff0000eeee1111dddd2222cccc3333");
        check(fp_sig1 != fp_sig2 &&
                  e5rt::warm_stamp_path(root, fp_sig1) != e5rt::warm_stamp_path(root, fp_sig2),
              "e5rt: identical LC_UUID with distinct code-signature digests produce distinct warm stamps");

        write_bytes(stage_b / "weights" / "weight.bin", std::string(2048, 'W'));
        check(e5rt::stage_cache_fingerprint({stage_b}, "23A341") != fp_a,
              "e5rt: stage_cache_fingerprint changes when weight.bin size changes");
    }

    // 4b. iOS MultiFunction dual-bucket safety gate & dual-bucket E5 warm coherence.
    {
        check(e5rt::should_enable_ios_small_bucket(true, true, 512ULL << 20),
              "e5rt: iOS dual-bucket enabled for MultiFunction at >= 512 MiB available memory");
        check(!e5rt::should_enable_ios_small_bucket(true, true, (512ULL << 20) - 1),
              "e5rt: iOS dual-bucket gated off below 512 MiB (low-RAM extensions)");
        check(!e5rt::should_enable_ios_small_bucket(true, true, 0),
              "e5rt: iOS dual-bucket gated off when available memory is 0");
        check(!e5rt::should_enable_ios_small_bucket(true, false, 4ULL << 30),
              "e5rt: iOS dual-bucket gated off for legacy separate-weight _t32.mlmodelc bundles");
        check(!e5rt::should_enable_ios_small_bucket(false, true, 4ULL << 30),
              "e5rt: iOS dual-bucket gated off when t32 is disabled or absent");

        const e5rt::E5CacheCounts large_only{3, 3};
        const e5rt::E5CacheCounts dual_warm{6, 6};
        check(e5rt::is_coherent_warm_cache(large_only, 3),
              "e5rt: 3 entries satisfies single-bucket (3-stage) warm coherence");
        check(!e5rt::is_coherent_warm_cache(large_only, 6),
              "e5rt: 3 large entries does NOT satisfy dual-bucket (6-entry) warm coherence for cold t32");
        check(e5rt::is_coherent_warm_cache(dual_warm, 6) && e5rt::is_coherent_warm_cache(dual_warm, 3),
              "e5rt: 6 entries satisfies both dual-bucket and single-bucket warm coherence");
        check(!e5rt::should_use_parallel_warm_load(large_only, 3, /*had_stamp=*/false, 2048ULL << 20),
              "e5rt: parallel warm load MUST be disabled when warm stamp is missing (prevents parallel cold compile)");
        check(!e5rt::should_use_parallel_warm_load(large_only, 3, /*had_stamp=*/true, (1024ULL << 20) - 1),
              "e5rt: parallel warm load disabled below 1 GiB available memory");
        check(e5rt::should_use_parallel_warm_load(large_only, 3, /*had_stamp=*/true, 1024ULL << 20),
              "e5rt: parallel warm load enabled only with coherent cache + matching stamp + >= 1 GiB");
        check(e5rt::should_use_parallel_cold_load(3, 1024ULL << 20),
              "e5rt: parallel cold load allowed for multi-stage host with >= 1 GiB free");
        check(!e5rt::should_use_parallel_cold_load(3, (1024ULL << 20) - 1),
              "e5rt: parallel cold load denied below 1 GiB headroom (low-RAM appex stays serial)");
        check(!e5rt::should_use_parallel_cold_load(1, 4096ULL << 20),
              "e5rt: parallel cold load denied for single stage");
        check(e5rt::parallel_stage_cold_threshold_ms(3, true) == 4500.0 &&
                  1708.3 < e5rt::parallel_stage_cold_threshold_ms(3, true),
              "e5rt: 3-stage parallel_warm queued stage time (1708.3 ms) stays below warm threshold (4500 ms)");
        check(e5rt::parallel_stage_cold_threshold_ms(3, false) == 1500.0 &&
                  e5rt::parallel_stage_cold_threshold_ms(1, true) == 1500.0,
              "e5rt: cold or single-stage threshold stays at 1500 ms");

        // Round E1: cold t112 skips cold t32, and cold cpu_head overlaps only with >= 512 MiB headroom.
        check(e5rt::should_load_ios_small_bucket_on_cold_start(true, true, dual_warm, 6),
              "e5rt: cold t112 loads t32 only when t32 stamp exists and cache covers t112 + t32");
        check(!e5rt::should_load_ios_small_bucket_on_cold_start(true, false, dual_warm, 6),
              "e5rt: cold t112 skips t32 when t32 warm stamp is missing");
        check(!e5rt::should_load_ios_small_bucket_on_cold_start(true, true, large_only, 6),
              "e5rt: cold t112 skips t32 when cache only covers 3 large entries");
        check(!e5rt::should_load_ios_small_bucket_on_cold_start(false, true, dual_warm, 6),
              "e5rt: cold t112 skips t32 when small bucket is disabled");
        check(e5rt::should_overlap_head_on_cold_final_stage(false, 3, 512ULL << 20),
              "e5rt: cold cpu_head overlaps final stage at >= 512 MiB available memory");
        check(e5rt::should_overlap_head_on_cold_final_stage(false, 1, 512ULL << 20),
              "e5rt: cold cpu_head overlaps single-stage encoder at >= 512 MiB available memory");
        check(!e5rt::should_overlap_head_on_cold_final_stage(false, 3, (512ULL << 20) - 1),
              "e5rt: cold cpu_head stays serialized below 512 MiB (low-RAM appex)");
        check(!e5rt::should_overlap_head_on_cold_final_stage(true, 3, 4ULL << 30),
              "e5rt: warm load uses dedicated full-overlap path, not cold final-stage hook");
        check(!e5rt::should_overlap_head_on_cold_final_stage(false, 0, 4ULL << 30),
              "e5rt: zero-stage cold load never overlaps head");

        // Item #16: projected-peak yield gate for low-RAM cold prewarm & serial cold load gate.
        check(!e5rt::should_yield_after_cold_prewarm_stage(false, 1, 3, 0, 0),
              "e5rt: yield gate false when no cold compile occurred");
        check(!e5rt::should_yield_after_cold_prewarm_stage(true, 3, 3, 0, 0),
              "e5rt: yield gate false on final stage");
        check(e5rt::should_yield_after_cold_prewarm_stage(true, 1, 3, (34ULL << 20) - 1, 0),
              "e5rt: yield gate triggers below default 24+6+4 = 34 MiB projected peak");
        check(!e5rt::should_yield_after_cold_prewarm_stage(true, 1, 3, 34ULL << 20, 0),
              "e5rt: yield gate allows continuation at exact 34 MiB projected peak");
        check(e5rt::should_yield_after_cold_prewarm_stage(true, 1, 3, 36ULL << 20, 30ULL << 20),
              "e5rt: yield gate raises threshold when observed stage delta exceeds 24 MiB");
        check(!e5rt::should_yield_after_cold_prewarm_stage(true, 1, 3, 40ULL << 20, 30ULL << 20),
              "e5rt: yield gate passes when avail meets observed 30+6+4 = 40 MiB projected peak");
        check(e5rt::should_force_serial_cold_load(false, 2ULL << 30, e5rt::kWarmStageLoadProjectedDeltaBytes),
              "e5rt: forces serial cold load when large E5 cache is cold");
        check(e5rt::should_force_serial_cold_load(true, e5rt::kWarmStageLoadProjectedDeltaBytes - 1,
                                                  e5rt::kWarmStageLoadProjectedDeltaBytes),
              "e5rt: forces serial cold load when avail is below projected warm load delta");
        check(!e5rt::should_force_serial_cold_load(true, e5rt::kWarmStageLoadProjectedDeltaBytes,
                                                   e5rt::kWarmStageLoadProjectedDeltaBytes),
              "e5rt: permits warm load path when avail meets projected warm load delta");
    }

    // 5. Cold storage preflight threshold checks & CPU fallback footprint detector.
    {
        const fs::path st0 = root / "preflight" / "encoder_s0_t112.mlmodelc";
        const fs::path st1 = root / "preflight" / "encoder_s1_t112.mlmodelc";
        write_bytes(st0 / "weights" / "weight.bin", std::string(2ULL << 20, 'a'));
        write_bytes(st1 / "weights" / "weight.bin", std::string(4ULL << 20, 'b'));
        const std::vector<fs::path> stages{st0, st1};

        const uint64_t expected_req = (4ULL << 20) + e5rt::kColdCompileHeadroomBytes; // 100 MiB
        check(e5rt::required_cold_e5_storage_bytes(stages) == expected_req,
              "e5rt: cold preflight requires max(weight.bin) + 96 MiB headroom");

        // Warm cache (compiled_e5 >= stages.size()) skips preflight even when avail_bytes == 0.
        e5rt::verify_cold_e5_storage_or_throw(stages, 2, 0);
        // Unknown free bytes (UINT64_MAX) and exact threshold pass.
        e5rt::verify_cold_e5_storage_or_throw(stages, 0, UINT64_MAX);
        e5rt::verify_cold_e5_storage_or_throw(stages, 0, expected_req);

        bool threw = false;
        std::string msg;
        try {
            e5rt::verify_cold_e5_storage_or_throw(stages, 1, expected_req - 1);
        } catch (const std::runtime_error &e) {
            threw = true;
            msg = e.what();
        }
        check(threw && msg.find("Not enough free iPhone storage") != std::string::npos &&
                  msg.find("100 MB needed") != std::string::npos,
              "e5rt: cold preflight throws clear storage error below threshold");

        check(e5rt::did_stage_fall_back_to_cpu(0, 0, 100ULL << 20, 110ULL << 20), "e5rt: 0 total .e5 -> CPU fallback");
        check(!e5rt::did_stage_fall_back_to_cpu(0, 1, 100ULL << 20, 900ULL << 20), "e5rt: new .e5 written -> ANE ok");
        check(!e5rt::did_stage_fall_back_to_cpu(1, 1, 100ULL << 20, 200ULL << 20),
              "e5rt: unchanged .e5 + <320 MiB delta -> ANE in-place re-JIT ok");
        check(e5rt::did_stage_fall_back_to_cpu(1, 1, 100ULL << 20, 500ULL << 20),
              "e5rt: unchanged .e5 + >320 MiB delta -> CPU fallback detected");
        check(e5rt::did_chain_fall_back_to_cpu(0, 0, 3, 100ULL << 20, 110ULL << 20, false),
              "e5rt: chain fallback detects 0 total .e5");
        check(e5rt::did_chain_fall_back_to_cpu(0, 2, 3, 100ULL << 20, 900ULL << 20, true),
              "e5rt: chain fallback detects single-stage >320 MiB jump when fewer than K new .e5 exist");
        check(!e5rt::did_chain_fall_back_to_cpu(0, 3, 3, 100ULL << 20, 900ULL << 20, true),
              "e5rt: chain fallback accepts K new .e5 bundles even after transient compile spike");
        check(!e5rt::did_chain_fall_back_to_cpu(3, 3, 3, 100ULL << 20, 160ULL << 20, false),
              "e5rt: chain fallback allows in-place ANE re-JIT without >320 MiB jump");
        check(e5rt::did_chain_fall_back_to_cpu(3, 3, 3, 100ULL << 20, 500ULL << 20, false),
              "e5rt: chain fallback detects cumulative >320 MiB jump with unchanged .e5");
        check(!e5rt::did_chain_fall_back_to_cpu(3, 6, 3, 100ULL << 20, 900ULL << 20, true),
              "e5rt: chain fallback accepts cold t32 adding 3 .e5 bundles on top of warm t112");
        check(e5rt::did_chain_fall_back_to_cpu(5, 3, 3, 100ULL << 20, 500ULL << 20, true),
              "e5rt: chain fallback handles final_e5 < initial_e5 without unsigned underflow");

        // Round E1: F_RDADVISE lookahead fails soft on missing/empty/directory paths and advises regular stage files.
        const fs::path ra_stage = root / "rdadvise_stage";
        const fs::path ra_empty = root / "rdadvise_empty.bin";
        write_bytes(ra_stage / "model.mil", std::string(4096, 'M'));
        write_bytes(ra_stage / "weights" / "weight.bin", std::string(8192, 'W'));
        write_bytes(ra_empty, "");
        check(!e5rt::advise_file_readahead(root / "does_not_exist.bin"),
              "e5rt: advise_file_readahead fails soft on missing file");
        check(!e5rt::advise_file_readahead(ra_empty),
              "e5rt: advise_file_readahead fails soft on empty file");
        check(!e5rt::advise_file_readahead(ra_stage),
              "e5rt: advise_file_readahead fails soft on directory");
        check(e5rt::advise_stage_readahead(root / "missing_stage") == 0,
              "e5rt: advise_stage_readahead fails soft on missing stage directory");
#if defined(F_RDADVISE)
        check(e5rt::advise_file_readahead(ra_stage / "model.mil"),
              "e5rt: advise_file_readahead succeeds on non-empty regular file");
        check(e5rt::advise_stage_readahead(ra_stage) == 2,
              "e5rt: advise_stage_readahead advises both model.mil and weights/weight.bin");
        fs::remove(ra_stage / "weights" / "weight.bin");
        check(e5rt::advise_stage_readahead(ra_stage) == 1,
              "e5rt: advise_stage_readahead advises model.mil even when weight.bin is absent");
#endif
    }

    // 6. Concurrent atomic_copy_dir_tree in same PID, 3-entry t112 restore survival, and error_code isolation.
    {
        const fs::path src_sub = root / "conc_src" / "H15.bundle";
        write_bytes(src_sub / "H15.e5", std::string(1024, 'C'));
        write_bytes(src_sub / "main" / "main_ane" / "model.anehash", std::string(129, 'A'));
        const fs::path conc_parent = root / "conc_dst";
        std::array<bool, 4> ok_distinct{};
        std::vector<std::thread> workers;
        for (size_t t = 0; t < ok_distinct.size(); ++t) {
            workers.emplace_back([&, t] {
                ok_distinct[t] =
                    e5rt::atomic_copy_dir_tree(src_sub, conc_parent / ("H15_" + std::to_string(t) + ".bundle"));
            });
        }
        for (auto &w : workers)
            w.join();
        for (size_t t = 0; t < ok_distinct.size(); ++t) {
            check(ok_distinct[t], "e5rt: concurrent atomic_copy_dir_tree to distinct targets in same parent succeeds");
            check(e5rt::is_complete_e5_sub_bundle(
                      e5rt::inspect_e5_sub_bundle(conc_parent / ("H15_" + std::to_string(t) + ".bundle"))),
                  "e5rt: concurrent atomic_copy_dir_tree target is complete");
        }
        // Same-target concurrent race: tmp_dir never collides, at least one thread wins rename, dst stays complete,
        // and zero .vault_tmp_* leftovers remain.
        const fs::path dst_same = conc_parent / "H15_same.bundle";
        std::array<bool, 4> ok_same{};
        workers.clear();
        for (size_t t = 0; t < ok_same.size(); ++t)
            workers.emplace_back([&, t] { ok_same[t] = e5rt::atomic_copy_dir_tree(src_sub, dst_same); });
        for (auto &w : workers)
            w.join();
        check(std::any_of(ok_same.begin(), ok_same.end(), [](bool b) { return b; }),
              "e5rt: same-target concurrent atomic_copy_dir_tree has >= 1 winner");
        check(e5rt::is_complete_e5_sub_bundle(e5rt::inspect_e5_sub_bundle(dst_same)),
              "e5rt: same-target concurrent atomic_copy_dir_tree leaves complete sub-bundle");
        for (const auto &entry : fs::directory_iterator(conc_parent)) {
            check(entry.path().filename().string().find(".vault_tmp_") == std::string::npos,
                  "e5rt: zero .vault_tmp_ leftovers after concurrent atomic_copy_dir_tree");
        }

        // Error-code isolation in restore_e5_cache_from_vault and snapshot_e5_cache_to_vault:
        // a 3-entry vault survives min_coherent_entries=3, and an unreadable dir does not abort outer loops or pruning.
        const fs::path os_iso = root / "os_iso";
        const fs::path vault_iso = root / "vault_iso";
        const fs::path vault_os = vault_iso / "24C100";
        for (int i = 0; i < 3; ++i) {
            const std::string eh(40, char('1' + i));
            const std::string mh(40, char('a' + i));
            write_bytes(os_iso / eh / "H15.bundle" / "H15.e5", std::string(512, 'E'));
            write_bytes(os_iso / eh / "H15.bundle" / "main" / "main_ane" / "model.anehash", std::string(129, 'H'));
            write_bytes(os_iso / mh / "model.milhash", mh + "\n");
        }
        // Stale entry in vault_os must be pruned even if os_iso has an unreadable subdirectory.
        write_bytes(vault_os / std::string(40, 'z') / "H15.bundle" / "H15.e5", "stale");
        const fs::path unreadable = os_iso / "0000000000000000000000000000000000000000";
        fs::create_directories(unreadable);
        ::chmod(unreadable.c_str(), 0000);
        e5rt::snapshot_e5_cache_to_vault(os_iso, vault_os);
        ::chmod(unreadable.c_str(), 0755);
        check(!fs::exists(vault_os / std::string(40, 'z')),
              "e5rt: snapshot_e5_cache_to_vault still prunes stale vault entries after inner error");
        const e5rt::E5CacheCounts vc = e5rt::count_e5_cache_entries(vault_os);
        check(vc.e5_bundles == 3 && vc.milhash_dirs == 3,
              "e5rt: snapshot_e5_cache_to_vault preserved all 3 valid entries alongside unreadable dir");

        fs::remove_all(os_iso);
        fs::create_directories(os_iso);
        const fs::path v_unreadable = vault_os / "0000000000000000000000000000000000000000";
        fs::create_directories(v_unreadable);
        ::chmod(v_unreadable.c_str(), 0000);
        e5rt::restore_e5_cache_from_vault(os_iso, vault_iso, "24C100", /*min_coherent_entries=*/3,
                                          /*reset_if_incomplete=*/true);
        ::chmod(v_unreadable.c_str(), 0755);
        const e5rt::E5CacheCounts rc = e5rt::count_e5_cache_entries(os_iso);
        check(rc.e5_bundles == 3 && rc.milhash_dirs == 3,
              "e5rt: restore_e5_cache_from_vault restores 3-entry t112 cache and isolates inner ec errors");

        // Multi-process vault namespace isolation: host app keeps legacy dev.anedictate.e5vault while
        // app extensions (.appex) get a disjoint bundle-scoped vault so host sync never wipes worker E5 entries.
        const std::string host_vault = e5rt::vault_dir_name_for_bundle("dev.anedictate.AneDictate", false);
        const std::string worker_vault =
            e5rt::vault_dir_name_for_bundle("dev.anedictate.AneDictate.SilbaSpeechWorker", true);
        check(host_vault == "dev.anedictate.e5vault", "e5rt: host app uses canonical dev.anedictate.e5vault");
        check(worker_vault == "dev.anedictate.e5vault.dev.anedictate.AneDictate.SilbaSpeechWorker",
              "e5rt: appex gets disjoint bundle-scoped vault name");
        check(e5rt::vault_dir_name_for_bundle("../bad/path", true) == "dev.anedictate.e5vault...badpath",
              "e5rt: vault_dir_name_for_bundle strips path separators");
        check(e5rt::vault_dir_name_for_bundle("", true) == "dev.anedictate.e5vault.appex",
              "e5rt: empty appex bundle_id stays isolated from host vault");
        check(e5rt::vault_dir_name_for_bundle("/", true) == "dev.anedictate.e5vault.appex",
              "e5rt: sanitized-empty appex bundle_id stays isolated from host vault");
        const fs::path multi_base = root / "multi_app_group";
        const fs::path host_os = root / "host_os";
        const fs::path worker_os = root / "worker_os";
        const std::string h_eh(40, '7'), h_mh(40, '8');
        const std::string w_eh(40, '9'), w_mh(40, 'a');
        write_bytes(host_os / h_eh / "H15.bundle" / "H15.e5", std::string(512, 'H'));
        write_bytes(host_os / h_eh / "H15.bundle" / "main" / "main_ane" / "model.anehash", std::string(129, 'H'));
        write_bytes(host_os / h_mh / "model.milhash", h_mh + "\n");
        write_bytes(worker_os / w_eh / "H15.bundle" / "H15.e5", std::string(512, 'W'));
        write_bytes(worker_os / w_eh / "H15.bundle" / "main" / "main_ane" / "model.anehash", std::string(129, 'W'));
        write_bytes(worker_os / w_mh / "model.milhash", w_mh + "\n");
        e5rt::snapshot_e5_cache_to_vault(worker_os, multi_base / worker_vault / "24C69");
        e5rt::snapshot_e5_cache_to_vault(host_os, multi_base / host_vault / "24C69");
        check(fs::exists(multi_base / worker_vault / "24C69" / w_eh / "H15.bundle" / "H15.e5"),
              "e5rt: host sync preserves worker appex vault entries");
        check(fs::exists(multi_base / host_vault / "24C69" / h_eh / "H15.bundle" / "H15.e5"),
              "e5rt: worker sync preserves host app vault entries");

        // Incremental 1-stage-at-a-time appex cold prewarm preservation across process recycles:
        // When had_stamp == false (min_coherent_entries = 1), 1:1 and 2:2 coherent stage pairs must survive
        // restore + sanitize across worker respawns instead of being wiped for < 3 entries, while 0:1 dangling
        // milhash entries still reset cleanly.
        const fs::path inc_os = root / "inc_worker_os";
        const fs::path inc_vault = root / "inc_worker_vault";
        write_bytes(inc_os / std::string(40, 'b') / "model.milhash", std::string(40, 'b') + "\n");
        e5rt::sanitize_e5_bundle_cache(inc_os, /*reset_if_no_e5=*/true, /*min_coherent_entries=*/1);
        check(e5rt::count_e5_cache_entries(inc_os).milhash_dirs == 0,
              "e5rt: min_coherent_entries=1 still resets 0:1 dangling milhash entries");

        const std::string s0_eh(40, '1'), s0_mh(40, '2');
        write_bytes(inc_os / s0_eh / "H15.bundle" / "H15.e5", std::string(512, '0'));
        write_bytes(inc_os / s0_eh / "H15.bundle" / "main" / "main_ane" / "model.anehash", std::string(129, '0'));
        write_bytes(inc_os / s0_mh / "model.milhash", s0_mh + "\n");
        e5rt::snapshot_e5_cache_to_vault(inc_os, inc_vault / "24C69");
        fs::remove_all(inc_os);
        fs::create_directories(inc_os);
        e5rt::restore_e5_cache_from_vault(inc_os, inc_vault, "24C69", /*min_coherent_entries=*/1,
                                          /*reset_if_incomplete=*/true);
        e5rt::sanitize_e5_bundle_cache(inc_os, /*reset_if_no_e5=*/true, /*min_coherent_entries=*/1);
        const e5rt::E5CacheCounts inc1 = e5rt::count_e5_cache_entries(inc_os);
        check(inc1.e5_bundles == 1 && inc1.milhash_dirs == 1,
              "e5rt: incremental 1:1 prewarm stage survives worker process recycle");
    }

    // 7. Bounded self-healing E5 artifact detection and purge (has_any_e5_cache_or_vault_artifacts + purge).
    {
        const fs::path heal_os = root / "heal_os_24C69";
        const fs::path heal_vault = root / "heal_vault";
        check(!e5rt::has_any_e5_cache_or_vault_artifacts(heal_os, heal_vault, "24C69"),
              "e5rt: non-existent dirs report zero prior E5 artifacts");
        fs::create_directories(heal_os);
        fs::create_directories(heal_vault);
        write_bytes(heal_os / ".DS_Store", "dot");
        write_bytes(heal_vault / "unrelated.txt", "keep");
        check(!e5rt::has_any_e5_cache_or_vault_artifacts(heal_os, heal_vault, "24C69"),
              "e5rt: non-compiler dotfiles and unrelated vault files do not trigger false self-heal retry");

        const fs::path st = e5rt::warm_stamp_path(heal_vault, "fp_heal");
        e5rt::write_warm_stamp(st, "fp_heal");
        check(e5rt::has_any_e5_cache_or_vault_artifacts(heal_os, heal_vault, "24C69"),
              "e5rt: warm stamp in vault_root reports prior E5 artifact");

        struct stat before_ino {};
        check(::stat(heal_os.c_str(), &before_ino) == 0, "e5rt: stat heal_os before purge");
        write_bytes(heal_os / ".tmp.partial.bundle" / "wip.bin", "wip");
        write_bytes(heal_os / std::string(40, 'a') / "H15.bundle" / "H15.e5", "corrupt");
        write_bytes(heal_vault / "24C69" / std::string(40, 'a') / "H15.bundle" / "H15.e5", "corrupt");
        write_bytes(heal_vault / "23Z999" / "legacy" / "old.e5", "old");
        const fs::path pl = e5rt::plan_cache_path(heal_vault, "fp_heal", "encoder_t112");
        e5rt::write_cached_plan_stats(pl, "fp_heal", dictate::CoreMLPlanStats{10, 10, 0, 0, 16});

        const size_t purged = e5rt::purge_e5_cache_vault_and_stamps(heal_os, heal_vault, "24C69");
        check(purged > 0, "e5rt: purge_e5_cache_vault_and_stamps removes corrupted entries");
        struct stat after_ino {};
        check(::stat(heal_os.c_str(), &after_ino) == 0 && after_ino.st_ino == before_ino.st_ino,
              "e5rt: purge preserves os_dir inode while unlinking children");
        check(!e5rt::has_any_e5_cache_or_vault_artifacts(heal_os, heal_vault, "24C69"),
              "e5rt: zero E5 artifacts remain after purge_e5_cache_vault_and_stamps");
        check(!fs::exists(st) && !fs::exists(pl) && !fs::exists(heal_vault / "23Z999"),
              "e5rt: purge removes warm stamps, plan caches, and legacy vault OS dirs");
        check(fs::is_regular_file(heal_vault / "unrelated.txt"),
              "e5rt: purge preserves non-E5 files in shared vault parent");

        // 7b. Blueprint B3 pure policy matrix (e5rt::decide).
        {
            const uint64_t req = 500ULL << 20;
            check(e5rt::decide(e5rt::Observation{3, 3, 0, req, true, true, false, false}) == e5rt::Action::use_warm,
                  "e5rt::decide: coherent matching warm cache uses warm even with 0 free cold bytes");
            check(e5rt::decide(e5rt::Observation{3, 3, req, req, false, true, true, false}) == e5rt::Action::restore,
                  "e5rt::decide: missing/stale stamp with verified vault restores");
            check(e5rt::decide(e5rt::Observation{2, 3, 0, req, true, true, true, false}) == e5rt::Action::restore,
                  "e5rt::decide: entries < required with verified vault restores");
            check(e5rt::decide(e5rt::Observation{3, 3, req, req, true, false, true, false}) == e5rt::Action::restore,
                  "e5rt::decide: incoherent cache with verified vault restores");
            check(e5rt::decide(e5rt::Observation{3, 3, req, req, false, true, false, false}) ==
                      e5rt::Action::compile_cold,
                  "e5rt::decide: stale stamp without verified vault compiles cold at threshold");
            check(e5rt::decide(e5rt::Observation{3, 3, UINT64_MAX, req, false, true, false, false}) ==
                      e5rt::Action::compile_cold,
                  "e5rt::decide: unknown free bytes allows cold compile");
            check(e5rt::decide(e5rt::Observation{3, 3, req - 1, req, false, true, false, false}) ==
                      e5rt::Action::refuse,
                  "e5rt::decide: insufficient free bytes refuses cold compile");
            check(e5rt::decide(e5rt::Observation{0, 3, req, req, false, false, false, true}) ==
                      e5rt::Action::compile_cold,
                  "e5rt::decide: already_retried allows single cold compile when space suffices");
            check(e5rt::decide(e5rt::Observation{0, 3, req - 1, req, false, false, false, true}) ==
                      e5rt::Action::refuse,
                  "e5rt::decide: already_retried refuses cold compile below threshold");
            check(e5rt::decide(e5rt::Observation{3, 3, req, req, true, true, false, true}) ==
                      e5rt::Action::compile_cold,
                  "e5rt::decide: already_retried never loops use_warm");
            check(e5rt::decide(e5rt::Observation{2, 3, req, req, false, false, true, true}) ==
                      e5rt::Action::compile_cold,
                  "e5rt::decide: already_retried never loops restore");
            check(e5rt::decide(e5rt::Observation{0, 0, req, req, true, true, false, false}) ==
                      e5rt::Action::compile_cold,
                  "e5rt::decide: zero required entries never returns use_warm");
            check(e5rt::should_retry_cold_after_failure(true, false, true),
                  "e5rt::should_retry_cold_after_failure: allows single cold retry with prior artifacts");
            check(!e5rt::should_retry_cold_after_failure(true, true, true),
                  "e5rt::should_retry_cold_after_failure: denies second cold retry");
            check(!e5rt::should_retry_cold_after_failure(true, false, false),
                  "e5rt::should_retry_cold_after_failure: denies retry without prior artifacts");
            check(!e5rt::should_retry_cold_after_failure(false, false, true),
                  "e5rt::should_retry_cold_after_failure: denies retry when self-heal disabled");
        }

        // 7c. Zero-file-lease stamped snapshot semantics: returns false on purged stamp or empty/incoherent source.
        const std::string h1 = std::string(40, '1');
        const std::string h2 = std::string(40, '2');
        write_bytes(heal_os / h1 / "H15.bundle" / "H15.e5", std::string(64, 'E'));
        write_bytes(heal_os / h2 / "model.milhash", h1 + "\n");
        const fs::path stamp_a = e5rt::warm_stamp_path(heal_vault, "fp_stamp_a");
        e5rt::write_warm_stamp(stamp_a, "fp_stamp_a");
        check(e5rt::snapshot_e5_cache_to_vault_if_stamped(heal_os, heal_vault, "24C69", stamp_a, "fp_stamp_a"),
              "e5rt: stamped snapshot copies coherent E5 cache into vault");
        const fs::path empty_os = root / "empty_os_for_snap";
        fs::create_directories(empty_os);
        check(!e5rt::snapshot_e5_cache_to_vault_if_stamped(empty_os, heal_vault, "24C69", stamp_a, "fp_stamp_a"),
              "e5rt: stamped snapshot returns false when source cache is empty/incoherent");
        (void)e5rt::purge_e5_cache_vault_and_stamps(heal_os, heal_vault, "24C69");
        check(!e5rt::has_any_e5_cache_or_vault_artifacts(heal_os, heal_vault, "24C69"),
              "e5rt: zero artifacts remain after purge");
        write_bytes(heal_os / h1 / "H15.bundle" / "H15.e5", std::string(64, 'E'));
        write_bytes(heal_os / h2 / "model.milhash", h1 + "\n");
        check(!e5rt::snapshot_e5_cache_to_vault_if_stamped(heal_os, heal_vault, "24C69", stamp_a, "fp_stamp_a"),
              "e5rt: stale async snapshot aborts after self-heal purge removed its warm stamp");
        check(!fs::exists(heal_vault / "24C69"),
              "e5rt: aborted stale snapshot leaves purged vault untouched");

        // 7d. Immutable generation publish_snapshot: monotonicity, stale fingerprint rejection,
        //     failed copy preserving previous snapshot, concurrent staging integrity, and zero .lock files.
        const fs::path pub_src1 = root / "pub_src_g1";
        const fs::path pub_src2 = root / "pub_src_g2";
        const fs::path pub_bad = root / "pub_src_bad";
        const fs::path pub_vault = root / "pub_vault";
        write_bytes(pub_src1 / h1 / "H15.bundle" / "H15.e5", std::string(64, '1'));
        write_bytes(pub_src1 / h2 / "model.milhash", h1 + "\n");
        write_bytes(pub_src2 / h1 / "H15.bundle" / "H15.e5", std::string(64, '2'));
        write_bytes(pub_src2 / h2 / "model.milhash", h1 + "\n");

        const e5rt::SnapshotKey key_g1{"24C69", "bin_v1", "fp_v1", 1};
        const e5rt::SnapshotKey key_g0{"24C69", "bin_v1", "fp_v0", 0};
        const e5rt::SnapshotKey key_g2{"24C69", "bin_v2", "fp_v2", 2};
        check(e5rt::publish_snapshot(pub_src1, pub_vault, key_g1) == e5rt::SnapshotResult::published,
              "e5rt: publish_snapshot publishes initial generation 1");
        const auto m1 = e5rt::read_snapshot_manifest(pub_vault / "24C69");
        check(m1.has_value() && m1->os_build == "24C69" && m1->binary_id == "bin_v1" && m1->fingerprint == "fp_v1" &&
                  m1->generation == 1,
              "e5rt: read_snapshot_manifest roundtrips exact generation 1 key");

        check(e5rt::publish_snapshot(pub_src2, pub_vault, key_g1) == e5rt::SnapshotResult::superseded,
              "e5rt: publish_snapshot rejects equal generation as superseded");
        check(e5rt::publish_snapshot(pub_src2, pub_vault, key_g0) == e5rt::SnapshotResult::superseded,
              "e5rt: publish_snapshot rejects older generation as superseded");
        const auto m1_after = e5rt::read_snapshot_manifest(pub_vault / "24C69");
        check(m1_after.has_value() && m1_after->fingerprint == "fp_v1" && m1_after->generation == 1,
              "e5rt: superseded publishes leave generation 1 intact");

        // Stale binary fingerprint rejection: manifest binary_id/fingerprint differs from current build.
        const bool vault_matches_v2 = m1_after.has_value() && m1_after->binary_id == "bin_v2" &&
                                      m1_after->fingerprint == "fp_v2";
        check(!vault_matches_v2, "e5rt: stale binary_id/fingerprint in vault manifest is rejected");
        check(e5rt::decide(e5rt::Observation{0, 3, 500ULL << 20, 500ULL << 20, false, false, vault_matches_v2,
                                             false}) == e5rt::Action::compile_cold,
              "e5rt: rejected stale vault fingerprint forces compile_cold instead of restore");

        check(e5rt::publish_snapshot(pub_src2, pub_vault, key_g2) == e5rt::SnapshotResult::published,
              "e5rt: publish_snapshot publishes newer generation 2");
        const auto m2 = e5rt::read_snapshot_manifest(pub_vault / "24C69");
        check(m2.has_value() && m2->binary_id == "bin_v2" && m2->fingerprint == "fp_v2" && m2->generation == 2,
              "e5rt: generation 2 manifest atomically replaces generation 1");

        // Invalid keys fail loudly with io_error without touching destination.
        check(e5rt::publish_snapshot(pub_src1, pub_vault, e5rt::SnapshotKey{"../escape", "b", "fp", 9}) ==
                  e5rt::SnapshotResult::io_error,
              "e5rt: publish_snapshot rejects path-traversal os_build");
        check(e5rt::publish_snapshot(pub_src1, pub_vault, e5rt::SnapshotKey{"24C69", "b\ninj", "fp", 9}) ==
                  e5rt::SnapshotResult::io_error,
              "e5rt: publish_snapshot rejects newline injection in binary_id");
        check(e5rt::publish_snapshot(pub_src1, pub_vault, e5rt::SnapshotKey{"24C69", "b", "", 9}) ==
                  e5rt::SnapshotResult::io_error,
              "e5rt: publish_snapshot rejects empty fingerprint");

        // Interrupted/failed copy (unreadable source file) returns io_error and preserves generation 2 intact.
        const fs::path bad_e5 = pub_bad / h1 / "H15.bundle" / "H15.e5";
        write_bytes(bad_e5, std::string(64, 'X'));
        ::chmod(bad_e5.c_str(), 0000);
        const e5rt::SnapshotKey key_g3{"24C69", "bin_v3", "fp_v3", 3};
        const auto bad_res = e5rt::publish_snapshot(pub_bad, pub_vault, key_g3);
        ::chmod(bad_e5.c_str(), 0644);
        check(bad_res == e5rt::SnapshotResult::io_error,
              "e5rt: failed copy returns SnapshotResult::io_error");
        const auto m2_intact = e5rt::read_snapshot_manifest(pub_vault / "24C69");
        check(m2_intact.has_value() && m2_intact->generation == 2 && m2_intact->fingerprint == "fp_v2",
              "e5rt: failed copy leaves previous generation 2 manifest completely intact");
        check(fs::is_regular_file(pub_vault / "24C69" / h1 / "H15.bundle" / "H15.e5") &&
                  fs::file_size(pub_vault / "24C69" / h1 / "H15.bundle" / "H15.e5") == 64,
              "e5rt: failed copy leaves previous generation 2 bundle completely intact");
        std::ifstream verify_g2(pub_vault / "24C69" / h1 / "H15.bundle" / "H15.e5", std::ios::binary);
        std::string g2_bytes((std::istreambuf_iterator<char>(verify_g2)), std::istreambuf_iterator<char>());
        check(g2_bytes == std::string(64, '2'),
              "e5rt: failed copy preserves exact byte contents of previous snapshot");

        // Failed atomic_copy_dir_tree also never unlinks existing destination directory.
        const fs::path dst_keep = root / "dst_keep_bundle";
        write_bytes(dst_keep / "H15.e5", std::string(32, 'K'));
        check(!e5rt::atomic_copy_dir_tree(root / "missing_src_bundle", dst_keep),
              "e5rt: atomic_copy_dir_tree fails on missing source");
        check(fs::is_regular_file(dst_keep / "H15.e5") && fs::file_size(dst_keep / "H15.e5") == 32,
              "e5rt: failed atomic_copy_dir_tree leaves existing destination intact");

        // Concurrent staging against the same vault root: unique per-attempt staging dirs, zero leftovers,
        // and the published snapshot is always a complete, self-consistent generation.
        std::array<e5rt::SnapshotResult, 4> pub_results{};
        std::vector<std::thread> pub_workers;
        for (size_t t = 0; t < pub_results.size(); ++t) {
            pub_workers.emplace_back([&, t] {
                const e5rt::SnapshotKey k{"24C69", "bin_c", "fp_c" + std::to_string(t),
                                          static_cast<uint64_t>(10 + t)};
                pub_results[t] = e5rt::publish_snapshot(pub_src2, pub_vault, k);
            });
        }
        for (auto &w : pub_workers)
            w.join();
        check(std::any_of(pub_results.begin(), pub_results.end(),
                          [](e5rt::SnapshotResult r) { return r == e5rt::SnapshotResult::published; }),
              "e5rt: concurrent publish_snapshot has at least one published winner");
        check(std::all_of(pub_results.begin(), pub_results.end(),
                          [](e5rt::SnapshotResult r) { return r != e5rt::SnapshotResult::io_error; }),
              "e5rt: concurrent publish_snapshot produces zero io_error failures");
        const auto m_conc = e5rt::read_snapshot_manifest(pub_vault / "24C69");
        check(m_conc.has_value() && m_conc->generation >= 10 &&
                  fs::is_regular_file(pub_vault / "24C69" / h1 / "H15.bundle" / "H15.e5"),
              "e5rt: concurrent publish_snapshot leaves complete self-consistent generation");
        for (const auto &entry : fs::directory_iterator(pub_vault)) {
            check(entry.path().filename().string().find(".snapshot_stage_") == std::string::npos,
                  "e5rt: zero .snapshot_stage_ leftovers after failed and concurrent publishes");
        }

        // Verify zero .lock files anywhere under the test root.
        for (const auto &entry : fs::recursive_directory_iterator(root)) {
            const std::string fname = entry.path().filename().string();
            check(fname != ".e5vault.lock" && !e5rt::has_nonempty_stem_ext(fname, ".lock"),
                  "e5rt: zero .lock files created anywhere under test root");
        }
    }

    fs::remove_all(root);
}

void test_cohere_hotwords_and_replacements() {
    using namespace dictate::cohere;
    const auto cfg_json = parse_vocab_config(
        R"JSON({"boost":3.5,"hotwords":["Silba",{"phrase":"CoreML","boost":4.2}],"replacements":{"core ml":"CoreML","z\u00fcrich":"Z\u00fcrich"}})JSON");
    check(std::fabs(cfg_json.default_boost - 3.5f) < 1e-6f && cfg_json.hotwords.size() == 2 &&
              cfg_json.replacements.size() == 2,
          "hotword JSON: parses boost, string/object hotwords, and Unicode replacements");
    const auto cfg_txt = parse_vocab_config("# comment\nSilba\t4.0\ncast relics => Kestrelix\n");
    check(cfg_txt.hotwords.size() == 1 && std::fabs(cfg_txt.hotwords[0].boost - 4.0f) < 1e-6f &&
              cfg_txt.replacements.size() == 1 && cfg_txt.replacements[0].replacement == "Kestrelix",
          "hotword plain-text: parses tab boost and => replacement");

    CohereDecoder dec{};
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
    dec.vocab.max_length = 16;
    dec.vocab.control_ids = {
        {"\xE2\x96\x81", 0}, {"<|nospeech|>", 1}, {"<|endoftext|>", 3}, {"<|startoftranscript|>", 4},
        {"<|pnc|>", 5},      {"<|startofcontext|>", 7}, {"<|unklang|>", 8}, {"<|clean|>", 9},
        {"<|verbatim|>", 10}, {"<|en|>", 11},
    };
    dec.vocab.is_special.assign(16, 0);
    for (int id : {1, 3, 4, 5, 7, 8, 9, 10, 11})
        dec.vocab.is_special[size_t(id)] = 1;
    dec.vocab.decoded_bytes.assign(16, "x");
    dec.vocab.decoded_bytes[0] = " ";
    dec.vocab.decoded_bytes[2] = " Silva";
    dec.vocab.decoded_bytes[6] = " Sil";
    dec.vocab.decoded_bytes[12] = "va";
    dec.vocab.decoded_bytes[13] = "ba";
    dec.vocab.decoded_bytes[14] = " core";
    dec.vocab.decoded_bytes[15] = " ml.";

    const auto enc_silba = CohereHotwordTrie::encode_phrase("Silba", dec.vocab);
    check(enc_silba.size() == 2 && enc_silba[0] == 6 && enc_silba[1] == 13,
          "hotword BPE: encodes 'Silba' to [' Sil', 'ba']");

    const auto zero_m8 = [](size_t rows, size_t cols) {
        std::vector<float> buf(rows * cols, 0.f);
        return dictate::simd::quantize_matrix(buf.data(), nullptr, rows, cols);
    };
    std::vector<float> lm(16 * 16, 0.f);
    lm[2 * 16 + 0] = 2.0f;  // ' Silva': dot = 8.0 on axis 0
    lm[2 * 16 + 2] = 2.0f;  // ' Silva' embed activates axis 2 -> EOS
    lm[6 * 16 + 0] = 1.8f;  // ' Sil': dot = 7.2 on axis 0 (within 5.0 acoustic gate)
    lm[6 * 16 + 1] = 2.0f;  // ' Sil' embed activates axis 1
    lm[12 * 16 + 1] = 4.0f; // 'va' rival on axis 1
    lm[13 * 16 + 1] = 3.5f; // 'ba' target on axis 1 (boosted past 'va')
    lm[13 * 16 + 2] = 2.0f; // 'ba' embed activates axis 2 -> EOS
    lm[3 * 16 + 2] = 20.0f;
    dec.lm_head = dictate::simd::quantize_matrix(lm.data(), nullptr, 16, 16);
    dec.special_embeds.ids = {0, 1, 3, 4, 5, 7, 8, 9, 11};
    dec.special_embeds.vecs.assign(dec.special_embeds.ids.size() * 16, 0.f);
    dec.special_embeds.vecs[2 * 16 + 2] = 20.0f; // EOS on axis 2
    dec.special_embeds.vecs[8 * 16 + 0] = 1.0f;  // <|en|> -> axis 0
    dec.final_norm.assign(16, 1.0f);
    dec.rope_inv_freq.assign(4, 1.0f);

    CohereDecoderLayer ly{};
    ly.self_norm.assign(16, 1.0f);
    ly.self_qkv = zero_m8(32, 16);
    ly.self_o = zero_m8(16, 16);
    ly.self_qn.assign(8, 1.0f);
    ly.self_kn.assign(8, 1.0f);
    ly.cross_norm.assign(16, 1.0f);
    ly.cross_q = zero_m8(16, 16);
    ly.cross_kv = zero_m8(32, 16);
    ly.cross_o = zero_m8(16, 16);
    ly.cross_qn.assign(8, 1.0f);
    ly.cross_kn.assign(8, 1.0f);
    ly.ffn_norm.assign(16, 1.0f);
    ly.ffn_gu = zero_m8(32, 16);
    ly.ffn_down = zero_m8(16, 16);
    dec.layers.push_back(std::move(ly));

    std::vector<float> enc_row(8 * 16, 0.f);
    CohereDecoder::Scratch sc_unbiased{};
    const auto w_unbiased =
        dec.decode(enc_row.data(), 8, 8 * frame_samples, dictate::Language::en, true, 1, sc_unbiased);
    check(w_unbiased.size() == 1 && w_unbiased[0].text == "Silva" && sc_unbiased.hotword_hits == 0u,
          "hotword baseline: decodes 'Silva' without trie (0 hotword_hits)");

    CohereHotwordTrie trie(cfg_json, dec.vocab);
    const std::array<int, 2> partial_prefix = {6, 12}; // ' Sil' + 'va' -> incomplete prefix, 0 terminal matches
    check(trie.count_matches(partial_prefix.data(), partial_prefix.size()) == 0u,
          "hotword count_matches: partial prefix collision yields 0 false-positive hits");

    CohereDecoder::Scratch sc{};
    const auto w_biased =
        dec.decode(enc_row.data(), 8, 8 * frame_samples, dictate::Language::en, true, 1, sc, nullptr, 0, 0, &trie);
    check(w_biased.size() == 1 && w_biased[0].text == "Silba" && sc.hotword_hits == 1u,
          "hotword shallow fusion: biases acoustically plausible 'Sil' + 'ba' over 'Silva' (1 hotword_hit)");
    // Step 0 (' Sil' boosted +2.45 to 9.65 past ' Silva' 8.0) jumps from pre-boost p1=0.688/margin=0.379 to
    // post-boost p1=0.838/margin=0.677; Step 1 ('ba' boosted +3.5 to 13.91 vs AC fail-link ' Sil' 13.21 & 'va' 11.89)
    // records post-boost p1=0.612/margin=0.306 (vs pre-boost raw_p1=0.646/raw_margin=0.437).
    check(sc.gen_probs.size() == 2 && !sc_unbiased.gen_probs.empty() &&
              sc.gen_probs[0] > sc_unbiased.gen_probs[0] + 0.12f &&
              sc.gen_margins[0] > sc_unbiased.gen_margins[0] + 0.25f &&
              sc.gen_probs[1] > 0.58f && sc.gen_probs[1] < 0.64f &&
              sc.gen_margins[1] > 0.28f && sc.gen_margins[1] < 0.34f &&
              w_biased[0].confidence > 0.70f && w_biased[0].margin > 0.28f,
          "hotword shallow fusion: flipped steps recompute post-boost gen_probs, gen_margins, and Word confidence/margin");

    // Near-tie hotword flip + cold-onset step0_null_dominates silence protection regression test:
    // Rival ' Silva' (logit ~ 8.00) vs target ' Sil' (logit ~ 7.96) has pre-boost margin < 0.02 (raw_p1 ~ 0.50);
    // hotword boost (+4.5 -> +3.15 at depth 1) flips best_id to ' Sil' with post-boost p1 > 0.95 & margin > 0.90,
    // while <= 6 active frames with dominant raw null mass P_raw(EOS)+P_raw(nospeech) >= raw_p1 still abstain pre-boost.
    {
        CohereDecoder tie_dec = std::move(dec);
        std::vector<float> tie_lm(16 * 16, 0.f);
        tie_lm[2 * 16 + 0] = 2.00f;  // ' Silva': dot = 8.00 on axis 0
        tie_lm[2 * 16 + 2] = 2.00f;
        tie_lm[6 * 16 + 0] = 1.99f;  // ' Sil': dot ~ 7.96 on axis 0 (near-tie pre-boost!)
        tie_lm[6 * 16 + 1] = 2.00f;
        tie_lm[12 * 16 + 1] = 4.00f; // 'va' rival
        tie_lm[13 * 16 + 1] = 3.98f; // 'ba' target (near-tie pre-boost on step 1 too!)
        tie_lm[13 * 16 + 2] = 2.00f;
        tie_lm[3 * 16 + 2] = 20.00f;
        tie_dec.lm_head = dictate::simd::quantize_matrix(tie_lm.data(), nullptr, 16, 16);

        const auto tie_cfg = parse_vocab_config(R"JSON({"boost":5.0,"hotwords":["Silba"]})JSON");
        const CohereHotwordTrie tie_trie(tie_cfg, tie_dec.vocab);

        CohereDecoder::Scratch sc_tie_raw{}, sc_tie_boost{};
        (void)tie_dec.decode(enc_row.data(), 8, 8 * frame_samples, dictate::Language::en, true, 1, sc_tie_raw);
        check(!sc_tie_raw.gen_ids.empty() && sc_tie_raw.gen_ids[0] == 2 && sc_tie_raw.gen_margins[0] < 0.05f,
              "hotword flip setup: unboosted near-tie picks ' Silva' with tiny pre-boost margin < 0.05");

        const auto w_flip = tie_dec.decode(enc_row.data(), 8, 8 * frame_samples, dictate::Language::en, true, 1,
                                           sc_tie_boost, nullptr, 0, 0, &tie_trie);
        check(w_flip.size() == 1 && w_flip[0].text == "Silba" && sc_tie_boost.gen_ids.size() == 2 &&
                  sc_tie_boost.gen_ids[0] == 6 && sc_tie_boost.gen_ids[1] == 13,
              "hotword flip: shallow fusion flips both step 0 and step 1 to 'Silba'");
        check(sc_tie_boost.gen_probs[0] > 0.95f && sc_tie_boost.gen_margins[0] > 0.90f &&
                  sc_tie_boost.gen_probs[1] > 0.78f && sc_tie_boost.gen_margins[1] > 0.58f &&
                  w_flip[0].confidence > 0.85f && w_flip[0].margin > 0.58f,
              "hotword flip: post-boost probabilities and margins reflect boosted winner instead of pre-boost near-tie");

        // Now raise raw <|nospeech|> (id=1) and <|endoftext|> (id=3) on axis 0 to 1.95 each (7.80 + 7.80 -> null dominates
        // raw_p1 on <= 6 active frames) and verify hotword boost does NOT bypass step0_null_dominates!
        tie_dec.special_embeds.vecs[1 * 16 + 0] = 1.95f;
        tie_dec.special_embeds.vecs[2 * 16 + 0] = 1.95f;
        CohereDecoder::Scratch sc_null{};
        const auto w_null = tie_dec.decode(enc_row.data(), 8, 8 * frame_samples, dictate::Language::en, true, 1,
                                           sc_null, nullptr, 0, 5 * frame_samples, &tie_trie);
        check(w_null.empty() && sc_null.gen_ids.empty(),
              "hotword flip: step0_null_dominates uses pre-boost raw_p1 so cold-onset silence still abstains");

        // Restore dec for subsequent checks in this test function.
        tie_dec.special_embeds.vecs[1 * 16 + 0] = 0.f;
        tie_dec.special_embeds.vecs[2 * 16 + 0] = 0.f;
        dec = std::move(tie_dec);
    }

    const std::array<int, 1> wrong_draft = {2};
    const auto w_spec = dec.decode(enc_row.data(), 8, 8 * frame_samples, dictate::Language::en, true, 1, sc,
                                   wrong_draft.data(), wrong_draft.size(), 0, &trie);
    check(w_spec.size() == 1 && w_spec[0].text == "Silba" && sc.hotword_hits == 1u,
          "hotword speculative parity: draft verification rejects unboosted draft and matches greedy 'Silba'");

    std::vector<dictate::Word> rep_words{
        {"Use", 0, 1600, 0.95f, 0.9f},
        {"\"core", 1600, 3200, 0.90f, 0.8f},
        {"ML\",", 3200, 4800, 0.85f, 0.7f},
        {"z\xC3\xBCrich!", 4800, 6400, 0.92f, 0.8f},
    };
    const size_t rep_applied = trie.apply_replacements(rep_words);
    check(rep_applied == 2u && rep_words.size() == 3 && rep_words[1].text == "\"CoreML\"," &&
              rep_words[1].start_sample == 1600 && rep_words[1].end_sample == 4800 &&
              rep_words[2].text == "Z\xC3\xBCrich!",
          "hotword replacements: multi-word & Unicode case-insensitive replacement preserves edge punctuation");

    // Non-ASCII sentence terminators (CJK 。, Arabic ؟) must block multi-word replacement across sentence boundaries.
    std::vector<dictate::Word> cjk_words{
        {"core\xE3\x80\x82", 0, 1600, 0.9f, 0.9f},
        {"ml", 1600, 3200, 0.9f, 0.9f},
    };
    std::vector<dictate::Word> ar_words{
        {"core\xD8\x9F", 0, 1600, 0.9f, 0.9f},
        {"ml", 1600, 3200, 0.9f, 0.9f},
    };
    check(trie.apply_replacements(cjk_words) == 0u && trie.apply_replacements(ar_words) == 0u,
          "hotword replacements: CJK 。 and Arabic ؟ block cross-sentence replacement");
}

void test_decoder_q4_b64_parity() {
    using namespace dictate::cohere;
    CohereDecoder dec{};
    dec.vocab.enc_hidden = 128;
    dec.vocab.dec_hidden = 128;
    dec.vocab.dec_layers = 2;
    dec.vocab.dec_q_heads = 2;
    dec.vocab.dec_kv_heads = 1;
    dec.vocab.dec_head_dim = 64;
    dec.vocab.dec_ffn = 256;
    dec.vocab.dec_vocab = 64;
    dec.vocab.eos_id = 3;
    dec.vocab.nospeech_id = 1;
    dec.vocab.max_length = 32;
    dec.vocab.control_ids = {
        {"\xE2\x96\x81", 0}, {"<|nospeech|>", 1}, {"<|endoftext|>", 3}, {"<|startoftranscript|>", 4},
        {"<|pnc|>", 5},      {"<|startofcontext|>", 7}, {"<|unklang|>", 8}, {"<|clean|>", 9},
        {"<|verbatim|>", 10}, {"<|en|>", 11},
    };
    dec.vocab.is_special.assign(64, 0);
    for (int id : {1, 3, 4, 5, 7, 8, 9, 10, 11})
        dec.vocab.is_special[size_t(id)] = 1;
    dec.vocab.decoded_bytes.assign(64, "a");
    dec.vocab.decoded_bytes[0] = " ";
    dec.vocab.decoded_bytes[2] = " hi";
    dec.vocab.decoded_bytes[12] = " ok";

    const auto make_sin_q4 = [](size_t rows, size_t cols, float phase) {
        std::vector<float> buf(rows * cols);
        for (size_t i = 0; i < buf.size(); ++i)
            buf[i] = 0.03f * std::sin(float(i + 1) * 0.13f + phase);
        return dictate::simd::quantize_matrix4_b64(buf.data(), nullptr, rows, cols);
    };
    {
        std::vector<float> lm(64 * 128, 0.01f);
        for (size_t r = 0; r < 64; ++r)
            for (size_t c = 0; c < 128; ++c)
                lm[r * 128 + c] = 0.02f * std::cos(float((r + 1) * 7 + c * 3) * 0.11f);
        for (size_t c = 0; c < 128; ++c)
            lm[3 * 128 + c] = 0.35f;
        dec.lm_head = dictate::simd::quantize_matrix(lm.data(), nullptr, 64, 128);
    }
    dec.special_embeds.ids = {0, 3, 4, 5, 7, 8, 9, 11};
    dec.special_embeds.vecs.assign(dec.special_embeds.ids.size() * 128, 0.04f);
    std::fill_n(dec.special_embeds.vecs.data() + 1 * 128, 128, 0.35f);
    dec.final_norm.assign(128, 1.0f);
    dec.rope_inv_freq.resize(32);
    for (int j = 0; j < 32; ++j)
        dec.rope_inv_freq[size_t(j)] = float(1.0 / std::pow(10000.0, double(2 * j) / 64.0));
    for (int l = 0; l < 2; ++l) {
        CohereDecoderLayer ly{};
        ly.self_norm.assign(128, 1.0f);
        ly.self_qkv = make_sin_q4(256, 128, float(l) + 0.1f);
        ly.self_o = make_sin_q4(128, 128, float(l) + 0.2f);
        ly.self_qn.assign(64, 1.0f);
        ly.self_kn.assign(64, 1.0f);
        ly.cross_norm.assign(128, 1.0f);
        ly.cross_q = make_sin_q4(128, 128, float(l) + 0.3f);
        ly.cross_kv = make_sin_q4(256, 128, float(l) + 0.4f);
        ly.cross_o = make_sin_q4(128, 128, float(l) + 0.5f);
        ly.cross_qn.assign(64, 1.0f);
        ly.cross_kn.assign(64, 1.0f);
        ly.ffn_norm.assign(128, 1.0f);
        ly.ffn_gu = make_sin_q4(512, 128, float(l) + 0.6f);
        ly.ffn_down = make_sin_q4(128, 256, float(l) + 0.7f);
        dec.layers.push_back(std::move(ly));
    }

    check(dec.quantized_weight_bytes() > 0 && double(dec.total_weight_bytes()) <= 1.25 * double(dec.quantized_weight_bytes()),
          "Q4_b64 CohereDecoder quantized weight accounting");
    std::vector<float> enc_row(12 * 128);
    for (size_t i = 0; i < enc_row.size(); ++i)
        enc_row[i] = 0.2f * std::sin(float(i) * 0.07f);
    CohereDecoder::Scratch sc1{}, sc4{};
    const auto w1 = dec.decode(enc_row.data(), 12, 24000, dictate::Language::en, true, 1, sc1);
    const auto w4 = dec.decode(enc_row.data(), 12, 24000, dictate::Language::en, true, 4, sc4);
    check(w1.size() == w4.size(), "Q4_b64 CohereDecoder 1-lane and 4-lane word count parity");
    for (size_t i = 0; i < w1.size(); ++i)
        check(w1[i].text == w4[i].text && w1[i].start_sample == w4[i].start_sample &&
                  std::fabs(w1[i].confidence - w4[i].confidence) < 1e-5f,
              "Q4_b64 CohereDecoder 1-lane and 4-lane exact output parity");

    // Self-speculative draft verification parity under Q4_b64 layers.
    const std::array<int, 2> draft = {2, 12};
    CohereDecoder::Scratch sc_draft{};
    const auto wd =
        dec.decode(enc_row.data(), 12, 24000, dictate::Language::en, true, 4, sc_draft, draft.data(), draft.size());
    check(wd.size() == w4.size(), "Q4_b64 speculative draft verification matches greedy word count");
    for (size_t i = 0; i < wd.size(); ++i)
        check(wd[i].text == w4[i].text, "Q4_b64 speculative draft verification matches greedy text");
}

void test_fp16_self_kv_and_chunked_logit_summary_parity() {
    using namespace dictate::cohere;

    // 1. Chunked monoid LogitSummary exact parity vs single-pass summarize_logits across normal, cross-chunk ties,
    //    huge finite logits (2^30), near-cutoff boundaries, -Inf/all--Inf, +Inf, and NaN poisoning.
    {
        constexpr int n_vocab = 16384;
        std::vector<float> logits(static_cast<size_t>(n_vocab));
        for (int i = 0; i < n_vocab; ++i)
            logits[size_t(i)] = -8.f + 12.f * std::sin(float(i * 17 + 3) * 0.013f);
        logits[3123] = 9.5f;
        logits[12007] = 9.1f;
        const auto ref = summarize_logits(logits.data(), n_vocab);
        for (const int chunk : {16, 128, 456, 2048, 2732, 16384}) {
            const auto got = summarize_logits_chunked(logits.data(), n_vocab, chunk);
            check(got.valid && got.best_id == ref.best_id && got.best_logit == ref.best_logit &&
                      got.second_logit == ref.second_logit,
                  "chunked LogitSummary matches best_id/best_logit/second_logit exactly");
            const float ref_p1 = float(1.0 / ref.z_sum);
            const float got_p1 = float(1.0 / got.z_sum);
            const float ref_m = ref_p1 - float(std::exp(double(ref.second_logit - ref.best_logit)) / ref.z_sum);
            const float got_m = got_p1 - float(std::exp(double(got.second_logit - got.best_logit)) / got.z_sum);
            check(std::fabs(got_p1 - ref_p1) < 1e-6f && std::fabs(got_m - ref_m) < 1e-6f,
                  "chunked LogitSummary matches p1 and margin within 1e-6");
        }

        // Cross-chunk exact tie: smallest best_id wins and second_logit == best_logit.
        logits[12007] = 9.5f;
        const auto tie_ref = summarize_logits(logits.data(), n_vocab);
        const auto tie_got = summarize_logits_chunked(logits.data(), n_vocab, 456);
        check(tie_ref.best_id == 3123 && tie_got.best_id == 3123 && tie_got.second_logit == 9.5f &&
                  std::fabs(float(1.0 / tie_got.z_sum) - float(1.0 / tie_ref.z_sum)) < 1e-6f,
              "chunked LogitSummary handles cross-chunk ties identically");

        // Huge finite logit (m - 22 == m in FP32) and -Inf elements.
        logits.assign(size_t(n_vocab), -std::numeric_limits<float>::infinity());
        logits[500] = 0x1p26f;
        logits[9000] = 0x1p26f - 1024.f;
        const auto huge_ref = summarize_logits(logits.data(), n_vocab);
        const auto huge_got = summarize_logits_chunked(logits.data(), n_vocab, 128);
        check(huge_got.best_id == huge_ref.best_id && huge_got.best_logit == huge_ref.best_logit &&
                  huge_got.second_logit == huge_ref.second_logit,
              "chunked LogitSummary handles huge finite logits and -Inf chunks");

        // Non-finite propagation: +Inf and NaN across chunks.
        logits[14000] = std::numeric_limits<float>::infinity();
        check(std::isinf(summarize_logits_chunked(logits.data(), n_vocab, 128).best_logit),
              "chunked LogitSummary propagates +Inf across chunks");
        logits[120] = std::numeric_limits<float>::quiet_NaN();
        check(std::isnan(summarize_logits_chunked(logits.data(), n_vocab, 128).best_logit),
              "chunked LogitSummary propagates NaN across chunks");
    }

    // 2. FP16 self_k / self_v numerical parity vs an independent FP32 self-attention reference (multi-step GQA-2).
    {
        constexpr int d_enc = 128, d_dec = 256, q_heads = 4, kv_heads = 2, hd = 64, d_ffn = 256, n_vocab = 32;
        constexpr int valid_t = 12;
        CohereDecoder dec{};
        dec.vocab.enc_hidden = d_enc;
        dec.vocab.dec_hidden = d_dec;
        dec.vocab.dec_layers = 1;
        dec.vocab.dec_q_heads = q_heads;
        dec.vocab.dec_kv_heads = kv_heads;
        dec.vocab.dec_head_dim = hd;
        dec.vocab.dec_ffn = d_ffn;
        dec.vocab.dec_vocab = n_vocab;
        dec.vocab.eos_id = 3;
        dec.vocab.nospeech_id = 1;
        dec.vocab.max_length = 24;
        dec.vocab.control_ids = {
            {"\xE2\x96\x81", 0}, {"<|nospeech|>", 1}, {"<|endoftext|>", 3}, {"<|startoftranscript|>", 4},
            {"<|pnc|>", 5},      {"<|startofcontext|>", 7}, {"<|unklang|>", 8}, {"<|clean|>", 9},
            {"<|verbatim|>", 10}, {"<|en|>", 11},
        };
        dec.vocab.is_special.assign(size_t(n_vocab), 0);
        for (int id : {1, 3, 4, 5, 7, 8, 9, 10, 11})
            dec.vocab.is_special[size_t(id)] = 1;
        dec.vocab.decoded_bytes.assign(size_t(n_vocab), "a");
        dec.vocab.decoded_bytes[0] = " ";

        const auto make_zero_m8 = [](size_t rows, size_t cols) {
            std::vector<float> buf(rows * cols, 0.f);
            return dictate::simd::quantize_matrix(buf.data(), nullptr, rows, cols);
        };
        const auto make_sin_m8 = [](size_t rows, size_t cols, float scale, float phase) {
            std::vector<float> buf(rows * cols);
            for (size_t i = 0; i < buf.size(); ++i)
                buf[i] = scale * std::sin(float(i + 1) * 0.059f + phase);
            return dictate::simd::quantize_matrix(buf.data(), nullptr, rows, cols);
        };
        {
            std::vector<float> lm(size_t(n_vocab) * size_t(d_dec));
            for (size_t r = 0; r < size_t(n_vocab); ++r)
                for (size_t c = 0; c < size_t(d_dec); ++c)
                    lm[r * size_t(d_dec) + c] = 0.03f * std::cos(float((r + 1) * 11 + c * 5) * 0.07f);
            for (size_t c = 0; c < size_t(d_dec); ++c)
                lm[3 * size_t(d_dec) + c] = 0.4f;
            dec.lm_head = dictate::simd::quantize_matrix(lm.data(), nullptr, size_t(n_vocab), size_t(d_dec));
        }
        dec.special_embeds.ids = {0, 3, 4, 5, 7, 8, 9, 11};
        dec.special_embeds.vecs.resize(dec.special_embeds.ids.size() * size_t(d_dec));
        for (size_t i = 0; i < dec.special_embeds.vecs.size(); ++i)
            dec.special_embeds.vecs[i] = 0.15f + 0.06f * std::sin(float(i) * 0.17f);
        std::fill_n(dec.special_embeds.vecs.data() + size_t(d_dec), size_t(d_dec), 0.4f);
        dec.final_norm.assign(size_t(d_dec), 1.0f);
        dec.rope_inv_freq.resize(size_t(hd / 2));
        for (int j = 0; j < hd / 2; ++j)
            dec.rope_inv_freq[size_t(j)] = float(1.0 / std::pow(10000.0, double(2 * j) / double(hd)));

        CohereDecoderLayer ly{};
        ly.self_norm.assign(size_t(d_dec), 1.0f);
        ly.self_qkv = make_sin_m8(size_t((q_heads + 2 * kv_heads) * hd), size_t(d_dec), 0.08f, 0.2f);
        ly.self_o = make_sin_m8(size_t(d_dec), size_t(d_dec), 0.06f, 0.5f);
        ly.self_qn.assign(size_t(hd), 1.0f);
        ly.self_kn.assign(size_t(hd), 1.0f);
        ly.cross_norm.assign(size_t(d_dec), 1.0f);
        ly.cross_q = make_zero_m8(size_t(d_dec), size_t(d_dec));
        ly.cross_kv = make_zero_m8(size_t(2 * d_dec), size_t(d_enc));
        ly.cross_o = make_zero_m8(size_t(d_dec), size_t(d_dec));
        ly.cross_qn.assign(size_t(hd), 1.0f);
        ly.cross_kn.assign(size_t(hd), 1.0f);
        ly.ffn_norm.assign(size_t(d_dec), 1.0f);
        ly.ffn_gu = make_zero_m8(size_t(2 * d_ffn), size_t(d_dec));
        ly.ffn_down = make_zero_m8(size_t(d_dec), size_t(d_ffn));
        dec.layers.push_back(std::move(ly));

        const auto ref_rmsnorm = [&](const float *x, const float *w, size_t n, float *out) {
            double ss = 0.0;
            for (size_t i = 0; i < n; ++i)
                ss += double(x[i]) * double(x[i]);
            const float inv = float(1.0 / std::sqrt(ss / double(n) + double(dec.vocab.rms_norm_eps)));
            for (size_t i = 0; i < n; ++i)
                out[i] = x[i] * inv * w[i];
        };
        const auto ref_rope = [&](float *v, int pos) {
            const int half = hd / 2;
            for (int j = 0; j < half; ++j) {
                const double ang = double(pos) * double(dec.rope_inv_freq[size_t(j)]);
                const float c = float(std::cos(ang)), s = float(std::sin(ang));
                const float x1 = v[j], x2 = v[j + half];
                v[j] = x1 * c - x2 * s;
                v[j + half] = x2 * c + x1 * s;
            }
        };
        const auto ref_gemv_b64 = [](const CohereMatrix8 &m, const int8_t *xq, const float *xs, float *y) {
            const size_t n_blk = dictate::simd::act_blocks(m.cols);
            for (size_t r = 0; r < m.rows; ++r) {
                double acc = 0.0;
                for (size_t blk = 0; blk < n_blk; ++blk) {
                    const size_t c0 = blk * dictate::simd::act_block_size;
                    const size_t c1 = std::min(m.cols, c0 + dictate::simd::act_block_size);
                    int32_t bs = 0;
                    for (size_t c = c0; c < c1; ++c)
                        bs += int32_t(m.weights()[r * m.cols + c]) * int32_t(xq[c]);
                    acc += double(bs) * double(xs[blk]);
                }
                y[r] = float(acc * double(m.scales()[r]));
            }
        };

        const auto prompt = dec.vocab.build_prompt(dictate::Language::en, true, true);
        const int plen = int(prompt.size());
        const auto &rly = dec.layers[0];
        const int qkv_dim = (q_heads + 2 * kv_heads) * hd;
        std::vector<float> ref_sk(size_t(kv_heads) * size_t(plen) * size_t(hd), 0.f);
        std::vector<float> ref_sv(size_t(kv_heads) * size_t(plen) * size_t(hd), 0.f);
        std::vector<float> last_x(static_cast<size_t>(d_dec)), last_qkv(static_cast<size_t>(qkv_dim));
        std::vector<float> tmp_n(static_cast<size_t>(d_dec)), tmp_qkv(static_cast<size_t>(qkv_dim));
        std::vector<int8_t> qb(static_cast<size_t>(d_dec));
        std::vector<float> qs(dictate::simd::act_blocks(size_t(d_dec)));
        for (int p = 0; p < plen; ++p) {
            std::vector<float> xp(static_cast<size_t>(d_dec));
            dec.lookup_embedding(prompt[size_t(p)], xp.data());
            ref_rmsnorm(xp.data(), rly.self_norm.data(), size_t(d_dec), tmp_n.data());
            (void)dictate::simd::quantize_vec_b64(tmp_n.data(), qb.data(), qs.data(), size_t(d_dec));
            ref_gemv_b64(rly.self_qkv.m8, qb.data(), qs.data(), tmp_qkv.data());
            for (int kh = 0; kh < kv_heads; ++kh) {
                float *k_dst = ref_sk.data() + (size_t(kh) * size_t(plen) + size_t(p)) * size_t(hd);
                float *v_dst = ref_sv.data() + (size_t(kh) * size_t(plen) + size_t(p)) * size_t(hd);
                ref_rmsnorm(tmp_qkv.data() + size_t((q_heads + kh) * hd), rly.self_kn.data(), size_t(hd), k_dst);
                ref_rope(k_dst, p);
                std::copy_n(tmp_qkv.data() + size_t((q_heads + kv_heads + kh) * hd), size_t(hd), v_dst);
            }
            if (p == plen - 1) {
                last_x = xp;
                last_qkv = tmp_qkv;
            }
        }
        std::vector<float> attn_out(size_t(d_dec), 0.f);
        const float inv_sqrt_hd = 1.f / std::sqrt(float(hd));
        for (int qh = 0; qh < q_heads; ++qh) {
            const int kh = qh / (q_heads / kv_heads);
            float *qv = last_qkv.data() + size_t(qh * hd);
            ref_rmsnorm(qv, rly.self_qn.data(), size_t(hd), qv);
            ref_rope(qv, plen - 1);
            std::vector<float> sc_ref(static_cast<size_t>(plen));
            float mx = -std::numeric_limits<float>::infinity();
            for (int t = 0; t < plen; ++t) {
                const float *kr = ref_sk.data() + (size_t(kh) * size_t(plen) + size_t(t)) * size_t(hd);
                float d = 0.f;
                for (int j = 0; j < hd; ++j)
                    d += qv[j] * kr[j];
                sc_ref[size_t(t)] = d * inv_sqrt_hd;
                mx = std::max(mx, sc_ref[size_t(t)]);
            }
            double z = 0.0;
            for (int t = 0; t < plen; ++t) {
                sc_ref[size_t(t)] = std::exp(sc_ref[size_t(t)] - mx);
                z += double(sc_ref[size_t(t)]);
            }
            for (int t = 0; t < plen; ++t) {
                const float pr = float(double(sc_ref[size_t(t)]) / z);
                const float *vr = ref_sv.data() + (size_t(kh) * size_t(plen) + size_t(t)) * size_t(hd);
                for (int j = 0; j < hd; ++j)
                    attn_out[size_t(qh * hd + j)] += pr * vr[j];
            }
        }
        (void)dictate::simd::quantize_vec_b64(attn_out.data(), qb.data(), qs.data(), size_t(d_dec));
        std::vector<float> proj_out(static_cast<size_t>(d_dec)), ref_logits(static_cast<size_t>(n_vocab));
        ref_gemv_b64(rly.self_o.m8, qb.data(), qs.data(), proj_out.data());
        for (size_t i = 0; i < size_t(d_dec); ++i)
            last_x[i] += proj_out[i];
        ref_rmsnorm(last_x.data(), dec.final_norm.data(), size_t(d_dec), tmp_n.data());
        (void)dictate::simd::quantize_vec_b64(tmp_n.data(), qb.data(), qs.data(), size_t(d_dec));
        ref_gemv_b64(dec.lm_head, qb.data(), qs.data(), ref_logits.data());
        for (size_t i = 0; i < dec.special_embeds.ids.size(); ++i) {
            const size_t tid = dec.special_embeds.ids[i];
            double acc = 0.0;
            for (size_t c = 0; c < size_t(d_dec); ++c)
                acc += double(tmp_n[c]) * double(dec.special_embeds.vecs[i * size_t(d_dec) + c]);
            ref_logits[tid] = float(acc);
        }

        std::vector<float> enc_row(size_t(valid_t) * size_t(d_enc), 0.f);
        CohereDecoder::Scratch sc1{}, sc4{};
        (void)dec.decode(enc_row.data(), valid_t, size_t(valid_t) * frame_samples, dictate::Language::en, true, 1, sc1);
        (void)dec.decode(enc_row.data(), valid_t, size_t(valid_t) * frame_samples, dictate::Language::en, true, 4, sc4);
        float max_kv_err = 0.f, max_logit_diff = 0.f, max_ref_logit = 0.f;
        for (size_t kh = 0; kh < size_t(kv_heads); ++kh) {
            for (int p = 0; p < plen; ++p) {
                for (int j = 0; j < hd; ++j) {
                    const size_t cache_off = (kh * size_t(sc1.self_k.size() / (size_t(kv_heads) * size_t(hd))) + size_t(p)) * size_t(hd) + size_t(j);
                    const size_t ref_off = (kh * size_t(plen) + size_t(p)) * size_t(hd) + size_t(j);
                    max_kv_err = std::max(max_kv_err, std::fabs(float(sc1.self_k[cache_off]) - ref_sk[ref_off]));
                    max_kv_err = std::max(max_kv_err, std::fabs(float(sc1.self_v[cache_off]) - ref_sv[ref_off]));
                }
            }
        }
        for (size_t i = 0; i < size_t(n_vocab); ++i) {
            max_logit_diff = std::max(max_logit_diff, std::fabs(sc1.logits[i] - ref_logits[i]));
            max_ref_logit = std::max(max_ref_logit, std::fabs(ref_logits[i]));
            check(sc1.logits[i] == sc4.logits[i], "FP16 self-KV 1-lane and 4-lane logits match bit-for-bit");
        }
        std::cout << "fp16-self-kv-parity: gen_ids=" << sc1.gen_ids.size() << " max_kv_err=" << max_kv_err
                  << " max_logit_diff=" << max_logit_diff << " max_ref_logit=" << max_ref_logit
                  << " rel=" << (max_logit_diff / (1.f + max_ref_logit)) << std::endl;
        check(max_kv_err < 2e-3f, "FP16 self_k and self_v match FP32 reference within binary16 precision");
        check(max_logit_diff < 5e-3f * (1.f + max_ref_logit),
              "FP16 self-KV relative logit diff vs FP32 reference < 5e-3");

        // Non-finite self_kn fails closed via rmsnorm_and_rope_to_f16.
        dec.layers[0].self_kn[0] = std::numeric_limits<float>::quiet_NaN();
        bool threw = false;
        try {
            (void)dec.decode(enc_row.data(), valid_t, size_t(valid_t) * frame_samples, dictate::Language::en, true, 1,
                             sc1);
        } catch (const std::runtime_error &) {
            threw = true;
        }
        check(threw, "FP16 self-KV rejects NaN self_kn loudly");
    }
}

void test_luoke_cross_kv_l0_prompt_receptive_field_and_hybrid_v3() {
    using namespace dictate::cohere;

    // 1. Subsampler exact receptive-field proof: M_max(t) = 8*t + 7.
    {
        constexpr int enc_h = 32;
        CohereSubsampling sub{};
        sub.enc_hidden = enc_h;
        sub.c0_wb.assign(size_t(sub_channels) * 10, 0.05f);
        sub.dw1_w.assign(size_t(sub_channels) * 9, 0.06f);
        sub.dw1_b.assign(size_t(sub_channels), 0.01f);
        sub.pw1_w.assign(size_t(sub_channels) * size_t(sub_channels), 0.02f);
        sub.pw1_b.assign(size_t(sub_channels), -0.01f);
        sub.dw2_w.assign(size_t(sub_channels) * 9, 0.06f);
        sub.dw2_b.assign(size_t(sub_channels), 0.01f);
        sub.pw2_w.assign(size_t(sub_channels) * size_t(sub_channels), 0.02f);
        sub.pw2_b.assign(size_t(sub_channels), -0.01f);
        sub.out_w_f16.assign(size_t(enc_h) * size_t(sub_channels * sub_freq), float16_t(0.025f));
        sub.out_b.assign(size_t(enc_h), 0.03f);

        constexpr int frames = 120; // -> out_t = 15
        constexpr int t0 = 5;       // M_max(5) = 47
        std::vector<float> base_mel(size_t(frames) * size_t(mels));
        for (size_t i = 0; i < base_mel.size(); ++i)
            base_mel[i] = 0.4f * std::sin(float(i + 1) * 0.019f);

        CohereSubsampling::Scratch sc_a{}, sc_b{}, sc_c{};
        int t_base = 0, t_after = 0, t_edge = 0;
        const auto base_out = sub.run(base_mel.data(), frames, sc_a, t_base);
        check(t_base == 15, "receptive-field proof: 120 mel frames -> 15 subsampled frames");

        std::vector<float> mel_beyond = base_mel;
        for (size_t i = size_t(8 * t0 + 8) * size_t(mels); i < mel_beyond.size(); ++i)
            mel_beyond[i] += 50.0f;
        const auto out_beyond = sub.run(mel_beyond.data(), frames, sc_b, t_after);
        for (int c = 0; c < enc_h; ++c) {
            for (int t = 0; t <= t0; ++t) {
                check(out_beyond[size_t(c * t_base + t)] == base_out[size_t(c * t_base + t)],
                      "receptive-field proof: mel frames >= 8*t0+8 have 0-ULP effect on subsampled frames <= t0");
            }
        }

        std::vector<float> mel_edge = base_mel;
        for (size_t f = 0; f < size_t(mels); ++f)
            mel_edge[size_t(8 * t0 + 7) * size_t(mels) + f] += 50.0f;
        const auto out_edge = sub.run(mel_edge.data(), frames, sc_c, t_edge);
        bool t0_changed = false;
        for (int c = 0; c < enc_h; ++c) {
            for (int t = 0; t < t0; ++t) {
                check(out_edge[size_t(c * t_base + t)] == base_out[size_t(c * t_base + t)],
                      "receptive-field proof: mel frame 8*t0+7 leaves subsampled frames < t0 0-ULP identical");
            }
            if (out_edge[size_t(c * t_base + t0)] != base_out[size_t(c * t_base + t0)])
                t0_changed = true;
        }
        check(t0_changed, "receptive-field proof: mel frame 8*t0+7 sits inside receptive field of frame t0");
    }

    // 2. Cross-KV epoch reuse (0-ULP + NaN-poison skip proof) & Layer-0 fixed-prompt SA KV reuse + draft telemetry.
    {
        CohereDecoder dec{};
        dec.vocab.enc_hidden = 64;
        dec.vocab.dec_hidden = 256;
        dec.vocab.dec_layers = 3;
        dec.vocab.dec_q_heads = 4;
        dec.vocab.dec_kv_heads = 2;
        dec.vocab.dec_head_dim = 64;
        dec.vocab.dec_ffn = 256;
        dec.vocab.dec_vocab = 32;
        dec.vocab.eos_id = 3;
        dec.vocab.nospeech_id = 1;
        dec.vocab.max_length = 32;
        dec.vocab.control_ids = {
            {"\xE2\x96\x81", 0}, {"<|nospeech|>", 1}, {"<|endoftext|>", 3}, {"<|startoftranscript|>", 4},
            {"<|pnc|>", 5},      {"<|startofcontext|>", 7}, {"<|unklang|>", 8}, {"<|clean|>", 9},
            {"<|verbatim|>", 10}, {"<|en|>", 11}, {"<|fr|>", 18},
        };
        dec.vocab.is_special.assign(32, 0);
        for (int id : {1, 3, 4, 5, 7, 8, 9, 10, 11, 18})
            dec.vocab.is_special[size_t(id)] = 1;
        dec.vocab.decoded_bytes.assign(32, "x");
        dec.vocab.decoded_bytes[0] = " ";
        const std::array<int, 5> seq_toks = {12, 13, 14, 15, 16};
        const std::array<const char *, 5> seq_pieces = {" one", " two", " three", " four", "."};
        for (size_t i = 0; i < seq_toks.size(); ++i)
            dec.vocab.decoded_bytes[size_t(seq_toks[i])] = seq_pieces[i];

        const auto make_sin_m8 = [](size_t rows, size_t cols, float scale, float phase) {
            std::vector<float> buf(rows * cols);
            for (size_t i = 0; i < buf.size(); ++i)
                buf[i] = scale * std::sin(float(i + 1) * 0.047f + phase);
            return dictate::simd::quantize_matrix(buf.data(), nullptr, rows, cols);
        };

        std::vector<float> lm(32 * 256, 0.f);
        for (size_t i = 0; i < seq_toks.size(); ++i)
            lm[size_t(seq_toks[i]) * 256 + i + 1] = 1.0f;
        lm[3 * 256 + 6] = 1.0f;
        dec.lm_head = dictate::simd::quantize_matrix(lm.data(), nullptr, 32, 256);

        dec.special_embeds.ids = {0, 1, 3, 4, 5, 7, 8, 9, 10, 11, 18};
        dec.special_embeds.vecs.assign(dec.special_embeds.ids.size() * 256, 0.f);
        dec.special_embeds.vecs[2 * 256 + 6] = 1.0f;
        dec.special_embeds.vecs[9 * 256 + 0] = 1.0f;
        dec.special_embeds.vecs[10 * 256 + 0] = 0.9f;
        dec.final_norm.assign(256, 1.0f);
        dec.rope_inv_freq.resize(32);
        for (int j = 0; j < 32; ++j)
            dec.rope_inv_freq[size_t(j)] = float(1.0 / std::pow(10000.0, double(2 * j) / 64.0));

        for (int l = 0; l < 3; ++l) {
            CohereDecoderLayer ly{};
            ly.self_norm.assign(256, 1.0f);
            ly.self_qkv = make_sin_m8(size_t((4 + 2 * 2) * 64), 256, 0.015f, float(l) + 0.1f);
            ly.self_o = make_sin_m8(256, 256, 0.005f, float(l) + 0.2f);
            ly.self_qn.assign(64, 1.0f);
            ly.self_kn.assign(64, 1.0f);
            ly.cross_norm.assign(256, 1.0f);
            ly.cross_q = make_sin_m8(256, 256, 0.02f, float(l) + 0.3f);
            ly.cross_kv = make_sin_m8(512, 64, 0.03f, float(l) + 0.4f);
            ly.cross_o = make_sin_m8(256, 256, 0.005f, float(l) + 0.5f);
            ly.cross_qn.assign(64, 1.0f);
            ly.cross_kn.assign(64, 1.0f);
            ly.ffn_norm.assign(256, 1.0f);
            if (l == 0) {
                std::vector<float> gu(512 * 256, 0.f), down(256 * 256, 0.f);
                for (size_t k = 0; k < 6; ++k) {
                    gu[k * 256 + k] = 1.0f;
                    gu[(256 + k) * 256 + k] = 1.0f;
                    down[(k + 1) * 256 + k] = 12.0f;
                }
                ly.ffn_gu = dictate::simd::quantize_matrix(gu.data(), nullptr, 512, 256);
                ly.ffn_down = dictate::simd::quantize_matrix(down.data(), nullptr, 256, 256);
            } else {
                ly.ffn_gu = make_sin_m8(512, 256, 0.004f, float(l) + 0.6f);
                ly.ffn_down = make_sin_m8(256, 256, 0.004f, float(l) + 0.7f);
            }
            dec.layers.push_back(std::move(ly));
        }

        constexpr int valid_t = 16;
        const size_t n_samples = size_t(valid_t) * frame_samples;
        std::vector<float> enc_row(size_t(valid_t) * 64);
        for (size_t i = 0; i < enc_row.size(); ++i)
            enc_row[i] = 0.25f * std::sin(float(i + 1) * 0.08f);

        CohereDecoder::Scratch fresh_ref{}, sc{};
        const auto ref_words =
            dec.decode(enc_row.data(), valid_t, n_samples, dictate::Language::en, true, 4, fresh_ref);
        check(fresh_ref.gen_ids.size() == 5 && fresh_ref.draft_offered == 0 && fresh_ref.draft_accepted == 0 &&
                  fresh_ref.decoder_steps == 6 && fresh_ref.cross_kv_reuses == 0 && fresh_ref.l0_prompt_reuses == 0,
              "cold decode baseline generates 5 tokens in 6 step_span calls with 0 cache reuses");

        (void)dec.decode(enc_row.data(), valid_t, n_samples, dictate::Language::en, true, 4, sc, nullptr,
                         0, 0, nullptr, 777);
        check(sc.cached_cross_kv_epoch == 777 && sc.cached_cross_kv_valid_t == valid_t && sc.has_cached_l0_prompt &&
                  sc.l0_prompt_cq.size() == size_t(6 * dec.vocab.dec_q_heads * dec.vocab.dec_head_dim) &&
                  sc.cross_kv_reuses == 0 && sc.l0_prompt_reuses == 0,
              "decode populates cross_kv epoch=777 and L0 prompt self-attn + post-cross_qn cross-Q cache");
        check(sc.gen_ids == fresh_ref.gen_ids && sc.gen_probs == fresh_ref.gen_probs &&
                  sc.gen_margins == fresh_ref.gen_margins,
              "epoch=777 populate pass is 0-ULP identical to fresh scratch");

        std::vector<float> nan_enc(enc_row.size(), std::numeric_limits<float>::quiet_NaN());
        const std::array<int, 5> full_draft = {12, 13, 14, 15, 16};
        const std::array<int, 4> partial_mismatch_draft = {12, 13, 25, 15};

        const auto w_hit_nodraft = dec.decode(nan_enc.data(), valid_t, n_samples, dictate::Language::en, true, 4, sc,
                                              nullptr, 0, 0, nullptr, 777);
        check(sc.gen_ids == fresh_ref.gen_ids && sc.gen_probs == fresh_ref.gen_probs &&
                  sc.gen_margins == fresh_ref.gen_margins && w_hit_nodraft.size() == ref_words.size(),
              "cross_kv epoch hit + L0 prompt hit (draft=0) skips NaN enc_row with 0-ULP parity");

        const auto w_hit_full = dec.decode(nan_enc.data(), valid_t, n_samples, dictate::Language::en, true, 4, sc,
                                           full_draft.data(), full_draft.size(), 0, nullptr, 777);
        check(sc.draft_offered == 5 && sc.draft_accepted == 5 && sc.decoder_steps == 1 &&
                  sc.cross_kv_reuses == 1 && sc.l0_prompt_reuses == 1 && sc.gen_ids == fresh_ref.gen_ids &&
                  sc.gen_probs == fresh_ref.gen_probs && sc.gen_margins == fresh_ref.gen_margins &&
                  w_hit_full.size() == ref_words.size(),
              "cross_kv epoch hit + L0 prompt hit (full draft 5/5) completes in 1 step_span with 0-ULP parity");

        (void)dec.decode(nan_enc.data(), valid_t, n_samples, dictate::Language::en, true, 4, sc,
                         partial_mismatch_draft.data(), partial_mismatch_draft.size(), 0, nullptr, 777);
        check(sc.draft_offered == 4 && sc.draft_accepted == 2 && sc.gen_ids == fresh_ref.gen_ids &&
                  sc.gen_probs == fresh_ref.gen_probs,
              "partial draft mismatch records exact draft_offered=4, draft_accepted=2 with 0-ULP parity");

        // Prove L0 prompt hit consumes cached sc.l0_prompt_cq directly (failing closed if l0_prompt_cq is NaN).
        const float saved_cq0 = sc.l0_prompt_cq[0];
        sc.l0_prompt_cq[0] = std::numeric_limits<float>::quiet_NaN();
        bool cq_nan_threw = false;
        try {
            (void)dec.decode(nan_enc.data(), valid_t, n_samples, dictate::Language::en, true, 4, sc,
                             full_draft.data(), full_draft.size(), 0, nullptr, 777);
        } catch (const std::runtime_error &) {
            cq_nan_threw = true;
        }
        sc.l0_prompt_cq[0] = saved_cq0;
        check(cq_nan_threw, "L0 prompt cache hit consumes sc.l0_prompt_cq and fails closed on NaN");

        bool nan_threw = false;
        try {
            (void)dec.decode(nan_enc.data(), valid_t, n_samples, dictate::Language::en, true, 4, sc, nullptr, 0, 0,
                             nullptr, 778);
        } catch (const std::invalid_argument &) {
            nan_threw = true;
        }
        check(nan_threw, "advancing enc_epoch invalidates cached_cross_kv and fails closed on NaN enc_row");

        CohereDecoder::Scratch fresh_fr{};
        (void)dec.decode(enc_row.data(), valid_t, n_samples, dictate::Language::fr, false, 4, fresh_fr);
        (void)dec.decode(enc_row.data(), valid_t, n_samples, dictate::Language::fr, false, 4, sc, nullptr, 0, 0,
                         nullptr, 779);
        check(sc.gen_ids == fresh_fr.gen_ids && sc.gen_probs == fresh_fr.gen_probs &&
                  sc.gen_margins == fresh_fr.gen_margins,
              "language + clean_mode switch refreshes L0 prompt cache with 0-ULP parity vs fresh scratch");

        sc.trim();
        check(sc.cached_cross_kv_epoch == 0 && !sc.has_cached_l0_prompt && sc.capacity_bytes() == 0 &&
                  sc.l0_prompt_cq.capacity() == 0,
              "Scratch::trim clears cross_kv epoch, L0 prompt cache flag, l0_prompt_cq, and all capacities");
    }

    // 3. Hybrid v3_hybrid (Q4_b64 + INT8 ffn.down) load_cohere_cpu_head & decode parity test.
    {
        const fs::path tmp_st = fs::temp_directory_path() / "cohere_v3_hybrid_test.safetensors";
        CohereVocab v{};
        v.enc_hidden = 64;
        v.dec_hidden = 64;
        v.dec_layers = 2;
        v.dec_q_heads = 2;
        v.dec_kv_heads = 1;
        v.dec_head_dim = 32;
        v.dec_ffn = 128;
        v.dec_vocab = 16;
        v.eos_id = 3;
        v.nospeech_id = 1;
        v.max_length = 16;
        v.control_ids = {
            {"\xE2\x96\x81", 0}, {"<|nospeech|>", 1}, {"<|endoftext|>", 3}, {"<|startoftranscript|>", 4},
            {"<|pnc|>", 5},      {"<|startofcontext|>", 7}, {"<|unklang|>", 8}, {"<|clean|>", 9},
            {"<|verbatim|>", 10}, {"<|en|>", 11},
        };
        v.is_special.assign(16, 0);
        for (int id : {1, 3, 4, 5, 7, 8, 9, 10, 11})
            v.is_special[size_t(id)] = 1;
        v.decoded_bytes.assign(16, "a");
        v.decoded_bytes[0] = " ";
        v.decoded_bytes[2] = " hybrid";

        std::vector<SyntheticTensorSpec> ts;
        auto add_f32 = [&](const std::string &name, std::vector<int64_t> sh, float val) {
            push_f32_tensor(ts, name, std::move(sh), val);
        };
        auto add_m8 = [&](const std::string &base, int rows, int cols, float phase) {
            std::vector<float> wf(size_t(rows) * size_t(cols));
            for (size_t i = 0; i < wf.size(); ++i)
                wf[i] = 0.04f * std::sin(float(i + 1) * 0.11f + phase);
            auto m8 = dictate::simd::quantize_matrix(wf.data(), nullptr, size_t(rows), size_t(cols));
            std::vector<uint8_t> qb(m8.w.size());
            std::memcpy(qb.data(), m8.w.data(), qb.size());
            std::vector<uint8_t> sb(m8.scale.size() * sizeof(float));
            std::memcpy(sb.data(), m8.scale.data(), sb.size());
            ts.push_back({base + ".q", "I8", {rows, cols}, std::move(qb)});
            ts.push_back({base + ".scale", "F32", {rows}, std::move(sb)});
        };
        auto add_q4 = [&](const std::string &base, int rows, int cols, float phase) {
            std::vector<float> wf(size_t(rows) * size_t(cols));
            for (size_t i = 0; i < wf.size(); ++i)
                wf[i] = 0.04f * std::cos(float(i + 1) * 0.09f + phase);
            auto m4 = dictate::simd::quantize_matrix4_b64(wf.data(), nullptr, size_t(rows), size_t(cols));
            std::vector<uint8_t> sb(m4.scale.size() * sizeof(float16_t));
            std::memcpy(sb.data(), m4.scale.data(), sb.size());
            ts.push_back({base + ".q4", "U8", {rows, cols / 2}, std::move(m4.w)});
            ts.push_back({base + ".s4", "F16", {rows, cols / 64}, std::move(sb)});
        };

        append_minimal_frontend_tensors(ts, 64);
        add_m8("dec.lm_head", 16, 64, 0.1f);
        ts.push_back({"dec.embed_special.ids", "U16", {2}, make_u16_tensor_bytes({3, 11})});
        add_f32("dec.embed_special.vecs", {2, 64}, 0.25f);
        add_f32("dec.final_norm", {64}, 1.0f);
        for (int l = 0; l < 2; ++l) {
            const std::string p = "dec." + std::to_string(l);
            add_f32(p + ".self_norm", {64}, 1.0f);
            add_q4(p + ".self.qkv", 128, 64, float(l) + 0.1f);
            add_q4(p + ".self.o", 64, 64, float(l) + 0.2f);
            add_f32(p + ".self.qn", {32}, 1.0f);
            add_f32(p + ".self.kn", {32}, 1.0f);
            add_f32(p + ".cross_norm", {64}, 1.0f);
            add_q4(p + ".cross.q", 64, 64, float(l) + 0.3f);
            add_q4(p + ".cross.kv", 128, 64, float(l) + 0.4f);
            add_q4(p + ".cross.o", 64, 64, float(l) + 0.5f);
            add_f32(p + ".cross.qn", {32}, 1.0f);
            add_f32(p + ".cross.kn", {32}, 1.0f);
            add_f32(p + ".ffn_norm", {64}, 1.0f);
            add_q4(p + ".ffn.gu", 256, 64, float(l) + 0.6f);
            add_m8(p + ".ffn.down", 64, 128, float(l) + 0.7f);
        }
        write_synthetic_safetensors(tmp_st, ts, 0, "cohere_cpu_head_v3_hybrid");
        auto head = load_cohere_cpu_head(tmp_st.string(), v);
        for (int l = 0; l < 2; ++l) {
            check(head.decoder.layers[size_t(l)].self_qkv.kind == CohereLinear::Kind::q4 &&
                      head.decoder.layers[size_t(l)].ffn_gu.kind == CohereLinear::Kind::q4 &&
                      head.decoder.layers[size_t(l)].ffn_down.kind == CohereLinear::Kind::i8,
                  "v3_hybrid loader keeps ffn_down in INT8 Matrix8 while mapping 6 other layer projections as Q4_b64");
        }
        std::vector<float> enc_row(10 * 64, 0.1f);
        CohereDecoder::Scratch sc1{}, sc4{};
        const auto w1 = head.decoder.decode(enc_row.data(), 10, 10 * frame_samples, dictate::Language::en, true, 1, sc1);
        const auto w4 = head.decoder.decode(enc_row.data(), 10, 10 * frame_samples, dictate::Language::en, true, 4, sc4);
        check(sc1.gen_ids == sc4.gen_ids && sc1.gen_probs == sc4.gen_probs && w1.size() == w4.size(),
              "v3_hybrid CohereDecoder 1-lane and 4-lane outputs are 0-ULP identical");
        static_assert(std::is_same_v<decltype(sc4.l0_prompt_k)::value_type, float16_t> &&
                          std::is_same_v<decltype(sc4.l0_prompt_v)::value_type, float16_t>,
                      "L0 prompt self-attention K/V cache must store IEEE binary16 matching self_k/self_v");
        const std::array<int, 2> hyb_draft2 = {2, 2};
        const std::array<int, 8> hyb_draft8 = {2, 2, 2, 2, 2, 2, 2, 2};
        (void)head.decoder.decode(enc_row.data(), 10, 10 * frame_samples, dictate::Language::en, true, 4, sc4, nullptr,
                                  0, 0, nullptr, 901);
        check(sc4.has_cached_l0_prompt && sc4.gen_ids == sc1.gen_ids && sc4.gen_probs == sc1.gen_probs &&
                  sc4.gen_margins == sc1.gen_margins,
              "v3_hybrid FP16 L0 prompt hit (draft_len == 0) is 0-ULP identical to cold decode");
        (void)head.decoder.decode(enc_row.data(), 10, 10 * frame_samples, dictate::Language::en, true, 4, sc4,
                                  hyb_draft2.data(), hyb_draft2.size(), 0, nullptr, 901);
        check(sc4.gen_ids == sc1.gen_ids && sc4.gen_probs == sc1.gen_probs && sc4.gen_margins == sc1.gen_margins,
              "v3_hybrid FP16 L0 prompt hit (draft_len == 2) is 0-ULP identical to draft_len == 0");
        (void)head.decoder.decode(enc_row.data(), 10, 10 * frame_samples, dictate::Language::en, true, 4, sc4,
                                  hyb_draft8.data(), hyb_draft8.size(), 0, nullptr, 901);
        check(sc4.gen_ids == sc1.gen_ids && sc4.gen_probs == sc1.gen_probs && sc4.gen_margins == sc1.gen_margins,
              "v3_hybrid FP16 L0 prompt hit (draft_len == 8, FEAT_I8MM 4x8) is 0-ULP identical to draft_len == 0");
        fs::remove(tmp_st);
    }
}

} // namespace

void test_adaptive_spec_draft_cap_and_fused_q4_cross_kv() {
    using namespace dictate::cohere;

    // 1. Adaptive draft_len EMA cap on noisy live ticks + fast recovery + 0-ULP greedy invariance + fused Q4 cross_kv
    //    at both t32 (valid_t = 32) and t112 (valid_t = 112) with hd = 64 and hd = 128!
    for (const int hd : {64, 128}) {
        const int q_heads = 2;
        const int kv_heads = 1;
        const int d_dec = q_heads * hd; // 128 or 256 (both multiples of 64 for Q4_b64)
        const int d_enc = 128;
        const int d_ffn = 128;
        const int n_vocab = 64;

        CohereDecoder dec{};
        dec.vocab.enc_hidden = d_enc;
        dec.vocab.dec_hidden = d_dec;
        dec.vocab.dec_layers = 2;
        dec.vocab.dec_q_heads = q_heads;
        dec.vocab.dec_kv_heads = kv_heads;
        dec.vocab.dec_head_dim = hd;
        dec.vocab.dec_ffn = d_ffn;
        dec.vocab.dec_vocab = n_vocab;
        dec.vocab.eos_id = 3;
        dec.vocab.nospeech_id = 1;
        dec.vocab.max_length = 40;
        dec.vocab.control_ids = {
            {"\xE2\x96\x81", 0}, {"<|nospeech|>", 1}, {"<|endoftext|>", 3}, {"<|startoftranscript|>", 4},
            {"<|pnc|>", 5},      {"<|startofcontext|>", 7}, {"<|unklang|>", 8}, {"<|clean|>", 9},
            {"<|verbatim|>", 10}, {"<|en|>", 11},
        };
        dec.vocab.is_special.assign(size_t(n_vocab), 0);
        for (int id : {1, 3, 4, 5, 7, 8, 9, 10, 11})
            dec.vocab.is_special[size_t(id)] = 1;
        dec.vocab.decoded_bytes.assign(size_t(n_vocab), "a");
        dec.vocab.decoded_bytes[0] = " ";
        constexpr int kSeqLen = 20;
        std::array<int, kSeqLen> seq_toks{};
        for (int i = 0; i < kSeqLen; ++i) {
            seq_toks[size_t(i)] = 12 + i;
            dec.vocab.decoded_bytes[size_t(12 + i)] = (i % 2 == 0) ? " tok" : "x";
        }

        const auto make_sin_q4 = [](size_t rows, size_t cols, float scale, float phase) {
            std::vector<float> buf(rows * cols);
            for (size_t i = 0; i < buf.size(); ++i)
                buf[i] = scale * std::sin(float(i + 1) * 0.061f + phase);
            return dictate::simd::quantize_matrix4_b64(buf.data(), nullptr, rows, cols);
        };

        std::vector<float> lm(size_t(n_vocab) * size_t(d_dec), 0.f);
        for (int i = 0; i < kSeqLen; ++i)
            lm[size_t(seq_toks[size_t(i)]) * size_t(d_dec) + size_t(i + 1)] = 1.0f;
        lm[3 * size_t(d_dec) + size_t(kSeqLen + 1)] = 1.0f; // step kSeqLen -> EOS
        dec.lm_head = dictate::simd::quantize_matrix(lm.data(), nullptr, size_t(n_vocab), size_t(d_dec));

        dec.special_embeds.ids = {0, 1, 3, 4, 5, 7, 8, 9, 10, 11};
        dec.special_embeds.vecs.assign(dec.special_embeds.ids.size() * size_t(d_dec), 0.f);
        dec.special_embeds.vecs[2 * size_t(d_dec) + size_t(kSeqLen + 1)] = 1.0f; // EOS override
        dec.special_embeds.vecs[9 * size_t(d_dec) + 0] = 1.0f;                   // <|en|> -> axis 0
        dec.final_norm.assign(size_t(d_dec), 1.0f);
        dec.rope_inv_freq.resize(size_t(hd / 2));
        for (int j = 0; j < hd / 2; ++j)
            dec.rope_inv_freq[size_t(j)] = float(1.0 / std::pow(10000.0, double(2 * j) / double(hd)));

        for (int l = 0; l < 2; ++l) {
            CohereDecoderLayer ly{};
            ly.self_norm.assign(size_t(d_dec), 1.0f);
            ly.self_qkv = make_sin_q4(size_t((q_heads + 2 * kv_heads) * hd), size_t(d_dec), 0.01f, float(l) + 0.1f);
            ly.self_o = make_sin_q4(size_t(d_dec), size_t(d_dec), 0.004f, float(l) + 0.2f);
            ly.self_qn.assign(size_t(hd), 1.0f);
            ly.self_kn.assign(size_t(hd), 1.0f);
            ly.cross_norm.assign(size_t(d_dec), 1.0f);
            ly.cross_q = make_sin_q4(size_t(d_dec), size_t(d_dec), 0.015f, float(l) + 0.3f);
            ly.cross_kv = make_sin_q4(size_t(2 * d_dec), size_t(d_enc), 0.025f, float(l) + 0.4f);
            ly.cross_o = make_sin_q4(size_t(d_dec), size_t(d_dec), 0.004f, float(l) + 0.5f);
            ly.cross_qn.assign(size_t(hd), 1.0f);
            ly.cross_kn.assign(size_t(hd), 1.0f);
            ly.ffn_norm.assign(size_t(d_dec), 1.0f);
            if (l == 0) {
                std::vector<float> gu(size_t(2 * d_ffn) * size_t(d_dec), 0.f);
                std::vector<float> down(size_t(d_dec) * size_t(d_ffn), 0.f);
                for (size_t k = 0; k <= size_t(kSeqLen); ++k) {
                    gu[k * size_t(d_dec) + k] = 1.0f;
                    gu[(size_t(d_ffn) + k) * size_t(d_dec) + k] = 1.0f;
                    down[(k + 1) * size_t(d_ffn) + k] = 14.0f;
                }
                ly.ffn_gu = dictate::simd::quantize_matrix4_b64(gu.data(), nullptr, size_t(2 * d_ffn), size_t(d_dec));
                ly.ffn_down = dictate::simd::quantize_matrix4_b64(down.data(), nullptr, size_t(d_dec), size_t(d_ffn));
            } else {
                ly.ffn_gu = make_sin_q4(size_t(2 * d_ffn), size_t(d_dec), 0.003f, 1.6f);
                ly.ffn_down = make_sin_q4(size_t(d_dec), size_t(d_ffn), 0.003f, 1.7f);
            }
            dec.layers.push_back(std::move(ly));
        }

        // Verify fused RowChunkHook Q4_b64 precompute_cross_kv 0-ULP parity (1-lane vs 6-lane) at t1, t32, and t112!
        for (const int vt : {1, 32, 112}) {
            std::vector<float> enc_row(size_t(vt) * size_t(d_enc));
            for (size_t i = 0; i < enc_row.size(); ++i)
                enc_row[i] = 0.3f * std::sin(float(i + 1) * 0.043f);
            CohereDecoder::Scratch sc1{}, sc6{};
            const auto w1 =
                dec.decode(enc_row.data(), vt, size_t(vt) * frame_samples, dictate::Language::en, true, 1, sc1);
            const auto w6 =
                dec.decode(enc_row.data(), vt, size_t(vt) * frame_samples, dictate::Language::en, true, 6, sc6);
            check(sc1.gen_ids.size() == size_t(kSeqLen) && sc1.gen_ids == sc6.gen_ids &&
                      sc1.gen_probs == sc6.gen_probs && sc1.gen_margins == sc6.gen_margins && w1.size() == w6.size(),
                  "fused RowChunkHook Q4_b64 cross_kv: 1-lane and 6-lane match 0-ULP across t1, t32, and t112");
            check(std::memcmp(sc1.cross_k.data(), sc6.cross_k.data(), sc1.cross_k.size() * sizeof(float16_t)) == 0 &&
                      std::memcmp(sc1.cross_v.data(), sc6.cross_v.data(), sc1.cross_v.size() * sizeof(float16_t)) == 0,
                  "fused RowChunkHook Q4_b64 cross_kv: binary16 cross_k/cross_v tensors are bit-for-bit identical");

            if (vt == 32 && hd == 128) {
                // Simulate noisy/unstable live ticks offering 20 mismatched draft tokens:
                // Tick 1 probes all 20 (0/20 accepted), Tick 2 caps below 20, Tick 3-4 cap down to floor=3 (verif_len=4),
                // then clean matching drafts ramp cap back up to full 20/20 in 2 ticks — all 0-ULP identical to sc6!
                std::vector<int> bad_draft(size_t(kSeqLen), 45);
                CohereDecoder::Scratch live_sc{};
                (void)dec.decode(enc_row.data(), vt, size_t(vt) * frame_samples, dictate::Language::en, true, 6,
                                 live_sc);
                check(live_sc.draft_accept_ema == 1.0f, "non-drafted decode initializes draft_accept_ema to 1.0");
                const int8_t *xp_ptr = live_sc.xp_buf.data();

                (void)dec.decode(enc_row.data(), vt, size_t(vt) * frame_samples, dictate::Language::en, true, 6,
                                 live_sc, bad_draft.data(), bad_draft.size());
                check(live_sc.draft_offered == size_t(kSeqLen) && live_sc.draft_accepted == 0 &&
                          live_sc.gen_ids == sc6.gen_ids && live_sc.gen_probs == sc6.gen_probs,
                      "noisy tick 1: initial probe offers 20, accepts 0, preserves 0-ULP greedy output");

                (void)dec.decode(enc_row.data(), vt, size_t(vt) * frame_samples, dictate::Language::en, true, 6,
                                 live_sc, bad_draft.data(), bad_draft.size());
                const size_t cap_tick2 = live_sc.draft_offered;
                check(cap_tick2 < size_t(kSeqLen) && cap_tick2 >= 3u && ((cap_tick2 + 1u) % 4u) == 0u &&
                          live_sc.gen_ids == sc6.gen_ids,
                      "noisy tick 2: adaptive EMA cap throttles draft_len to 4x4 lm_head tile boundary");

                (void)dec.decode(enc_row.data(), vt, size_t(vt) * frame_samples, dictate::Language::en, true, 6,
                                 live_sc, bad_draft.data(), bad_draft.size());
                (void)dec.decode(enc_row.data(), vt, size_t(vt) * frame_samples, dictate::Language::en, true, 6,
                                 live_sc, bad_draft.data(), bad_draft.size());
                check(live_sc.draft_offered == 3u && live_sc.gen_ids == sc6.gen_ids &&
                          live_sc.gen_probs == sc6.gen_probs && live_sc.gen_margins == sc6.gen_margins,
                      "sustained noisy ticks clamp draft_len to floor=3 (verif_len=4) with 0-ULP parity");

                // Exact-window enc_epoch hit bypasses adaptive cap immediately even when EMA was low!
                (void)dec.decode(enc_row.data(), vt, size_t(vt) * frame_samples, dictate::Language::en, true, 6,
                                 live_sc, bad_draft.data(), bad_draft.size(), 0, nullptr, 555);
                (void)dec.decode(enc_row.data(), vt, size_t(vt) * frame_samples, dictate::Language::en, true, 6,
                                 live_sc, sc6.gen_ids.data(), sc6.gen_ids.size(), 0, nullptr, 555);
                check(live_sc.cross_kv_reuses == 1u && live_sc.draft_offered == size_t(kSeqLen) &&
                          live_sc.draft_accepted == size_t(kSeqLen) && live_sc.decoder_steps == 1u,
                      "exact-window cross_kv reuse bypasses noisy EMA cap and accepts 20/20 in 1 step");

                // Drive EMA back down on non-cached ticks, then verify clean recovery on non-cached ticks in 2 steps!
                for (int k = 0; k < 4; ++k) {
                    (void)dec.decode(enc_row.data(), vt, size_t(vt) * frame_samples, dictate::Language::en, true, 6,
                                     live_sc, bad_draft.data(), bad_draft.size());
                }
                check(live_sc.draft_offered == 3u, "non-cached noisy ticks return to floor=3");
                (void)dec.decode(enc_row.data(), vt, size_t(vt) * frame_samples, dictate::Language::en, true, 6,
                                 live_sc, sc6.gen_ids.data(), sc6.gen_ids.size());
                check(live_sc.draft_offered == 3u && live_sc.draft_accepted == 3u,
                      "recovery tick 1: accepts 3/3 probe");
                (void)dec.decode(enc_row.data(), vt, size_t(vt) * frame_samples, dictate::Language::en, true, 6,
                                 live_sc, sc6.gen_ids.data(), sc6.gen_ids.size());
                check(live_sc.draft_offered > 3u && live_sc.draft_accepted == live_sc.draft_offered,
                      "recovery tick 2: EMA expands draft cap immediately");
                (void)dec.decode(enc_row.data(), vt, size_t(vt) * frame_samples, dictate::Language::en, true, 6,
                                 live_sc, sc6.gen_ids.data(), sc6.gen_ids.size());
                check(live_sc.draft_offered == size_t(kSeqLen) && live_sc.draft_accepted == size_t(kSeqLen) &&
                          live_sc.decoder_steps == 1u && live_sc.xp_buf.data() == xp_ptr,
                      "recovery tick 3: full 20/20 draft capacity restored in 1 step with zero xp_buf reallocations");

                // Mid-utterance single-token mismatch in a 20-token draft recovers via Step-3 suffix continuation
                // with 0-ULP bit-identical output, fewer decoder_steps than plain AR, and zero scratch reallocation.
                std::vector<int> mid_bad_draft = sc6.gen_ids;
                mid_bad_draft[4] = 45;
                const size_t cap_before_suffix = live_sc.capacity_bytes();
                (void)dec.decode(enc_row.data(), vt, size_t(vt) * frame_samples, dictate::Language::en, true, 6,
                                 live_sc, mid_bad_draft.data(), mid_bad_draft.size());
                check(live_sc.draft_offered == size_t(kSeqLen) && live_sc.draft_accepted == 4u &&
                          live_sc.suffix_draft_accepted > 0u &&
                          live_sc.decoder_steps < sc6.gen_ids.size() &&
                          live_sc.gen_ids == sc6.gen_ids && live_sc.gen_probs == sc6.gen_probs &&
                          live_sc.gen_margins == sc6.gen_margins &&
                          live_sc.capacity_bytes() == cap_before_suffix,
                      "mid-utterance mismatch recovers via suffix drafting with 0-ULP parity and zero alloc");

                // Sliding-window left-trim (DraftMode::suffix_only with shifted prefix noise prepended) locks on
                // via 3->2->1 suffix matching without running Pass-0 prefix verification.
                std::vector<int> shifted_pool = {50, 51, 52, 53, 54};
                shifted_pool.insert(shifted_pool.end(), sc6.gen_ids.begin(), sc6.gen_ids.end());
                CohereDecoder::Scratch base_ar{};
                (void)dec.decode(enc_row.data(), vt, size_t(vt) * frame_samples, dictate::Language::en, true, 6,
                                 base_ar, nullptr, 0, 0, nullptr, 0, dictate::LanguageMask::all_supported(),
                                 dictate::BeamConfig{}, DraftMode::none);
                (void)dec.decode(enc_row.data(), vt, size_t(vt) * frame_samples, dictate::Language::en, true, 6,
                                 live_sc, shifted_pool.data(), shifted_pool.size(), 0, nullptr, 0,
                                 dictate::LanguageMask::all_supported(), dictate::BeamConfig{},
                                 DraftMode::suffix_only);
                check(live_sc.draft_offered == 0u && live_sc.draft_accepted == 0u &&
                          live_sc.suffix_draft_accepted >= 10u &&
                          live_sc.decoder_steps * 2u < base_ar.decoder_steps &&
                          live_sc.gen_ids == base_ar.gen_ids && live_sc.gen_probs == base_ar.gen_probs &&
                          live_sc.gen_margins == base_ar.gen_margins &&
                          live_sc.capacity_bytes() == cap_before_suffix,
                      "suffix_only shifted left-trim locks on with >=10 accepted, <50% AR steps, 0-ULP parity");
            }
        }

        // Fail-closed check: NaN in cross_kn propagates out of fused CrossKvHookCtx across worker threads cleanly.
        dec.layers[0].cross_kn[0] = std::numeric_limits<float>::quiet_NaN();
        std::vector<float> enc_row(32 * size_t(d_enc), 0.2f);
        CohereDecoder::Scratch bad_sc{};
        bool threw_nan = false;
        try {
            (void)dec.decode(enc_row.data(), 32, 32 * frame_samples, dictate::Language::en, true, 6, bad_sc);
        } catch (const std::runtime_error &) {
            threw_nan = true;
        }
        check(threw_nan, "fused RowChunkHook Q4_b64 cross_kv fails closed on non-finite cross_kn");
    }
}

namespace dictate::test_support {
void test_coreml_strided_iosurface_runtime();
}

void test_cohere_detail_kernels_direct() {
    std::array<float, 16> x{};
    std::array<float, 16> w{};
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = float(i + 1);
        w[i] = 1.0f;
    }
    const float dot_ref = [&] {
        float acc = 0.0f;
        for (size_t i = 0; i < x.size(); ++i)
            acc += x[i] * w[i];
        return acc;
    }();
    const float dot_got = dictate::cohere_detail::dot_neon_f32(x.data(), w.data(), int(x.size()));
    check(std::fabs(dot_got - dot_ref) < 1e-4f, "cohere_detail::dot_neon_f32 matches scalar dot");

    std::array<float, 4> logits{1.0f, 2.0f, 3.0f, 4.0f};
    check(dictate::cohere_detail::softmax_inplace(logits.data(), int(logits.size())),
          "cohere_detail::softmax_inplace succeeds on finite logits");
    const float prob_sum = logits[0] + logits[1] + logits[2] + logits[3];
    check(std::fabs(prob_sum - 1.0f) < 1e-5f && logits[3] > logits[2] && logits[2] > logits[1] && logits[1] > logits[0],
          "cohere_detail::softmax_inplace normalizes strictly monotonically");

    dictate::cohere_detail::rmsnorm_inplace(x.data(), w.data(), x.size(), 1e-5f);
    float sq_mean = 0.0f;
    for (float v : x)
        sq_mean += v * v;
    sq_mean /= float(x.size());
    check(std::fabs(sq_mean - 1.0f) < 1e-3f, "cohere_detail::rmsnorm_inplace produces unit RMS");
    check(dictate::cohere_detail::is_punct_only_slice("...,") && !dictate::cohere_detail::is_punct_only_slice("ok."),
          "cohere_detail::is_punct_only_slice classifies punctuation slices accurately");
}

void test_soft_language_prior_and_cache_invalidation() {
    using namespace dictate::cohere;
    CohereDecoder dec{};
    dec.vocab.enc_hidden = 64;
    dec.vocab.dec_hidden = 64;
    dec.vocab.dec_layers = 2;
    dec.vocab.dec_q_heads = 2;
    dec.vocab.dec_kv_heads = 1;
    dec.vocab.dec_head_dim = 32;
    dec.vocab.dec_ffn = 128;
    dec.vocab.dec_vocab = 24;
    dec.vocab.eos_id = 3;
    dec.vocab.nospeech_id = 2;
    dec.vocab.max_length = 32;
    dec.vocab.control_ids = {
        {"<|startoftranscript|>", 1}, {"<|nospeech|>", 2}, {"<|endoftext|>", 3}, {"\u2581", 4},
        {"<|pnc|>", 5},               {"<|startofcontext|>", 7}, {"<|unklang|>", 8}, {"<|clean|>", 9},
        {"<|verbatim|>", 10},         {"<|en|>", 11},      {"<|de|>", 12},        {"<|it|>", 13},
    };
    dec.vocab.lang_token_ids[size_t(dictate::Language::en)] = 11;
    dec.vocab.lang_token_ids[size_t(dictate::Language::de)] = 12;
    dec.vocab.lang_token_ids[size_t(dictate::Language::it)] = 13;
    dec.vocab.is_special.assign(24, 0);
    for (int id : {1, 2, 3, 5, 7, 8, 9, 10, 11, 12, 13})
        dec.vocab.is_special[size_t(id)] = 1;
    dec.vocab.decoded_bytes.assign(24, "x");
    dec.vocab.decoded_bytes[14] = " hi";

    const auto make_sin_m8 = [](size_t rows, size_t cols, float scale, float phase) {
        std::vector<float> buf(rows * cols);
        for (size_t i = 0; i < buf.size(); ++i)
            buf[i] = scale * std::sin(float(i + 1) * 0.053f + phase);
        return dictate::simd::quantize_matrix(buf.data(), nullptr, rows, cols);
    };

    dec.lm_head = make_sin_m8(24, 64, 0.02f, 0.3f);
    dec.special_embeds.ids = {0, 1, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13};
    dec.special_embeds.vecs.assign(dec.special_embeds.ids.size() * 64, 0.f);
    for (size_t i = 0; i < 64; ++i) {
        // Distinct norms: ||unklang|| << ||en||, ||de||, ||it||, and orthogonal directions so ordering and
        // contrastive inactive repulsion both reshape position-5 while preserving ||unklang||.
        dec.special_embeds.vecs[6 * 64 + i] = (i == 0) ? 0.027f : 0.0f;  // <|unklang|> (id 8)
        dec.special_embeds.vecs[9 * 64 + i] = (i == 1) ? 0.085f : 0.0f;  // <|en|> (id 11)
        dec.special_embeds.vecs[10 * 64 + i] = (i == 2) ? 0.085f : 0.0f; // <|de|> (id 12)
        dec.special_embeds.vecs[11 * 64 + i] = (i == 3) ? 0.085f : 0.0f; // <|it|> (id 13, inactive)
    }
    dec.final_norm.assign(64, 1.0f);
    dec.rope_inv_freq.resize(16);
    for (int j = 0; j < 16; ++j)
        dec.rope_inv_freq[size_t(j)] = float(1.0 / std::pow(10000.0, double(2 * j) / 32.0));
    for (int l = 0; l < 2; ++l) {
        CohereDecoderLayer ly{};
        ly.self_norm.assign(64, 1.0f);
        ly.self_qkv = make_sin_m8(size_t((2 + 2 * 1) * 32), 64, 0.015f, float(l) + 0.1f);
        ly.self_o = make_sin_m8(64, 64, 0.01f, float(l) + 0.2f);
        ly.self_qn.assign(32, 1.0f);
        ly.self_kn.assign(32, 1.0f);
        ly.cross_norm.assign(64, 1.0f);
        ly.cross_q = make_sin_m8(64, 64, 0.02f, float(l) + 0.3f);
        ly.cross_kv = make_sin_m8(128, 64, 0.02f, float(l) + 0.4f);
        ly.cross_o = make_sin_m8(64, 64, 0.01f, float(l) + 0.5f);
        ly.cross_qn.assign(32, 1.0f);
        ly.cross_kn.assign(32, 1.0f);
        ly.ffn_norm.assign(64, 1.0f);
        ly.ffn_gu = make_sin_m8(256, 64, 0.01f, float(l) + 0.6f);
        ly.ffn_down = make_sin_m8(64, 128, 0.01f, float(l) + 0.7f);
        dec.layers.push_back(std::move(ly));
    }

    constexpr int valid_t = 4;
    std::vector<float> enc_row(size_t(valid_t) * 64);
    for (size_t i = 0; i < enc_row.size(); ++i)
        enc_row[i] = 0.2f * std::sin(float(i + 1) * 0.07f);

    const auto mask_auto = *dictate::LanguageMask::parse("auto");
    const auto mask_de_en = *dictate::LanguageMask::parse("de,en");
    const auto mask_en_de = *dictate::LanguageMask::parse("en,de");

    CohereDecoder::Scratch sc_auto{}, sc_de_en{}, sc_en_de_fresh{}, sc_switch{};
    (void)dec.decode(enc_row.data(), valid_t, size_t(valid_t) * frame_samples, dictate::Language::detect, true, 1,
                     sc_auto, nullptr, 0, 0, nullptr, 10, mask_auto);
    (void)dec.decode(enc_row.data(), valid_t, size_t(valid_t) * frame_samples, dictate::Language::detect, true, 1,
                     sc_de_en, nullptr, 0, 0, nullptr, 10, mask_de_en);
    (void)dec.decode(enc_row.data(), valid_t, size_t(valid_t) * frame_samples, dictate::Language::detect, true, 1,
                     sc_en_de_fresh, nullptr, 0, 0, nullptr, 10, mask_en_de);

    // 1. Soft unit-sphere prior modifies position-5 residual relative to unconstrained <|unklang|>.
    const size_t pos5_off = 5u * 64u;
    float max_diff_auto_de = 0.f;
    float max_diff_order = 0.f;
    for (size_t j = 0; j < 64; ++j) {
        max_diff_auto_de = std::max(max_diff_auto_de, std::fabs(sc_auto.l0_prompt_x[pos5_off + j] -
                                                                sc_de_en.l0_prompt_x[pos5_off + j]));
        max_diff_order = std::max(max_diff_order, std::fabs(sc_de_en.l0_prompt_x[pos5_off + j] -
                                                            sc_en_de_fresh.l0_prompt_x[pos5_off + j]));
    }
    check(max_diff_auto_de > 1e-4f, "soft active-language prior modifies prompt position-5 hidden state");
    check(max_diff_order > 1e-4f, "primary language order (de,en vs en,de) changes prompt position-5 hidden state");
    // Contrastive repulsion pushes inactive <|it|> (axis 3) negative while preserving exact ||unklang|| norm.
    double pos5_norm_sq = 0.0;
    for (size_t j = 0; j < 64; ++j)
        pos5_norm_sq += double(sc_de_en.pos5_embed[j]) * double(sc_de_en.pos5_embed[j]);
    check(std::fabs(std::sqrt(pos5_norm_sq) - 0.027) < 1e-5,
          "contrastive soft language prior preserves <|unklang|> L2 norm");
    check(sc_de_en.pos5_embed[3] < -1e-4f,
          "contrastive soft language prior repels inactive <|it|> embedding axis");
    check(sc_de_en.pos5_embed[2] > sc_de_en.pos5_embed[1],
          "contrastive soft language prior gives primary <|de|> higher weight than secondary <|en|>");

    // 2. L0 prompt cache invalidates when switching "de,en" -> "en,de" with 0-ULP parity vs fresh scratch.
    (void)dec.decode(enc_row.data(), valid_t, size_t(valid_t) * frame_samples, dictate::Language::detect, true, 1,
                     sc_switch, nullptr, 0, 0, nullptr, 11, mask_de_en);
    check(sc_switch.l0_prompt_reuses == 0 && sc_switch.cached_l0_active_languages == mask_de_en,
          "initial decode populates L0 prompt cache with de,en mask");
    (void)dec.decode(enc_row.data(), valid_t, size_t(valid_t) * frame_samples, dictate::Language::detect, true, 1,
                     sc_switch, nullptr, 0, 0, nullptr, 11, mask_en_de);
    check(sc_switch.l0_prompt_reuses == 0 && sc_switch.cached_l0_active_languages == mask_en_de &&
              sc_switch.l0_prompt_x == sc_en_de_fresh.l0_prompt_x &&
              sc_switch.l0_prompt_cq == sc_en_de_fresh.l0_prompt_cq &&
              sc_switch.gen_ids == sc_en_de_fresh.gen_ids,
          "switching de,en -> en,de invalidates L0 prompt cache with 0-ULP parity vs fresh scratch");
    (void)dec.decode(enc_row.data(), valid_t, size_t(valid_t) * frame_samples, dictate::Language::detect, true, 1,
                     sc_switch, nullptr, 0, 0, nullptr, 11, mask_en_de);
    check(sc_switch.l0_prompt_reuses == 1, "repeating identical en,de mask hits L0 prompt cache");

    // 2b. All-14 mask with primary applies gentle primary-only soft tilt (kAlphaAllPrimary=0.15), zero repulsion,
    // stays close to <|unklang|> (cos > 0.95), preserves exact norm, and invalidates L0 cache on primary switch.
    const auto mask_all_de = *dictate::LanguageMask::parse("de,ar,el,en,es,fr,it,ja,ko,nl,pl,pt,vi,zh");
    const auto mask_all_en = *dictate::LanguageMask::parse("en,ar,de,el,es,fr,it,ja,ko,nl,pl,pt,vi,zh");
    CohereDecoder::Scratch sc_all_de{}, sc_all_en{};
    (void)dec.decode(enc_row.data(), valid_t, size_t(valid_t) * frame_samples, dictate::Language::detect, true, 1,
                     sc_all_de, nullptr, 0, 0, nullptr, 12, mask_all_de);
    double all_de_norm_sq = 0.0;
    double all_de_dot_unk = 0.0;
    for (size_t j = 0; j < 64; ++j) {
        const double v = double(sc_all_de.pos5_embed[j]);
        const double u = double(sc_auto.pos5_embed[j]);
        all_de_norm_sq += v * v;
        all_de_dot_unk += v * u;
    }
    const double all_de_norm = std::sqrt(all_de_norm_sq);
    const double all_de_cos_unk = all_de_dot_unk / (all_de_norm * 0.027);
    check(std::fabs(all_de_norm - 0.027) < 1e-5, "all-14 primary soft prior preserves <|unklang|> L2 norm");
    check(all_de_cos_unk > 0.95, "all-14 primary soft prior stays near <|unklang|> manifold (cos > 0.95)");
    check(sc_all_de.pos5_embed[2] > sc_auto.pos5_embed[2] + 1e-4f,
          "all-14 de-primary soft prior tilts toward <|de|>");
    check(std::fabs(sc_all_de.pos5_embed[1]) < 1e-6f && std::fabs(sc_all_de.pos5_embed[3]) < 1e-6f,
          "all-14 de-primary soft prior does not distort non-primary <|en|> or <|it|>");
    sc_all_en = sc_all_de;
    (void)dec.decode(enc_row.data(), valid_t, size_t(valid_t) * frame_samples, dictate::Language::detect, true, 1,
                     sc_all_en, nullptr, 0, 0, nullptr, 12, mask_all_en);
    check(sc_all_en.l0_prompt_reuses == 0 && sc_all_en.cached_l0_active_languages == mask_all_en &&
              sc_all_en.pos5_embed != sc_all_de.pos5_embed,
          "switching all-14 primary de -> en invalidates L0 prompt cache");
    check(sc_all_en.pos5_embed[1] > sc_all_de.pos5_embed[1] + 1e-4f,
          "all-14 en-primary soft prior tilts toward <|en|>");

    // 3. CohereBackend::set_active_languages invalidates draft_cache_ when mask/primary changes.
    struct DraftProbeBackend final : CohereBackend {
        std::vector<float> dummy_enc;
        explicit DraftProbeBackend(CohereCpuHead &&head) : CohereBackend(std::move(head)) {}
        const char *encoder_device() const noexcept override { return "Synthetic"; }
        int encode_piece(const float *, size_t, const float *&enc_out) override {
            dummy_enc.assign(4 * 64, 0.f);
            enc_out = dummy_enc.data();
            return 4;
        }
        void seed_draft() {
            draft_cache_.token_ids = {13};
            draft_cache_.prev_samples = 1600;
            draft_cache_.active_languages = active_languages_;
        }
        size_t draft_size() const noexcept { return draft_cache_.token_ids.size(); }
    };
    CohereCpuHead probe_head{};
    probe_head.decoder = std::move(dec);
    DraftProbeBackend probe(std::move(probe_head));
    probe.set_active_languages(mask_de_en);
    probe.seed_draft();
    probe.set_active_languages(mask_de_en);
    check(probe.draft_size() == 1, "identical set_active_languages preserves draft_cache_");
    probe.set_active_languages(mask_en_de);
    check(probe.draft_size() == 0, "changed active-language primary invalidates draft_cache_");
}

void test_micro_beam_search() {
    using namespace dictate::cohere;
    auto make_m8 = [](size_t rows, size_t cols, float scale, float phase) {
        std::vector<float> w(rows * cols);
        for (size_t r = 0; r < rows; ++r)
            for (size_t c = 0; c < cols; ++c)
                w[r * cols + c] = scale * std::sin(float(r * 13 + c * 7 + 1) * 0.11f + phase);
        return dictate::simd::quantize_matrix(w.data(), nullptr, rows, cols);
    };
    auto build_dec = [&](int max_len = 64) {
        CohereDecoder dec{};
        dec.vocab.enc_hidden = 64;
        dec.vocab.dec_hidden = 64;
        dec.vocab.dec_layers = 2;
        dec.vocab.dec_q_heads = 2;
        dec.vocab.dec_kv_heads = 1;
        dec.vocab.dec_head_dim = 32;
        dec.vocab.dec_ffn = 128;
        dec.vocab.dec_vocab = 16;
        dec.vocab.max_length = max_len;
        dec.vocab.rms_norm_eps = 1e-5f;
        dec.vocab.rope_theta = 10000.f;
        dec.vocab.eos_id = 3;
        dec.vocab.nospeech_id = 1;
        dec.vocab.control_ids = {
            {"\xE2\x96\x81", 0},       {"<|nospeech|>", 1},   {"<|endoftext|>", 3},
            {"<|startoftranscript|>", 4}, {"<|pnc|>", 5},     {"<|nopnc|>", 6},
            {"<|startofcontext|>", 7}, {"<|unklang|>", 8},    {"<|clean|>", 9},
            {"<|verbatim|>", 10},      {"<|en|>", 11},        {"<|de|>", 12},
        };
        dec.vocab.is_special.assign(16, 0);
        for (int s : {1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12})
            dec.vocab.is_special[size_t(s)] = 1;
        dec.vocab.decoded_bytes.reserve(16, 64);
        const char *pieces[16] = {" ",  "", "", "", "", "", "", "", "", "", "", "", "", " a", " b", " c"};
        for (int i = 0; i < 16; ++i)
            dec.vocab.decoded_bytes.push_back(pieces[i]);
        // Boost lexical rows slightly so synthetic decoder emits lexical tokens (13..15) and triggers beam search.
        {
            std::vector<float> w(16 * 64);
            for (size_t r = 0; r < 16; ++r)
                for (size_t c = 0; c < 64; ++c)
                    w[r * 64 + c] = (r >= 13 ? 0.14f : 0.04f) * std::sin(float(r * 13 + c * 7 + 1) * 0.11f);
            dec.lm_head = dictate::simd::quantize_matrix(w.data(), nullptr, 16, 64);
        }
        dec.final_norm.assign(64, 1.0f);
        dec.rope_inv_freq.resize(16);
        for (int j = 0; j < 16; ++j)
            dec.rope_inv_freq[size_t(j)] = float(1.0 / std::pow(10000.0, double(2 * j) / 32.0));
        for (int l = 0; l < 2; ++l) {
            CohereDecoderLayer ly{};
            ly.self_norm.assign(64, 1.0f);
            ly.self_qkv = make_m8(128, 64, 0.02f, float(l) + 0.1f);
            ly.self_o = make_m8(64, 64, 0.02f, float(l) + 0.2f);
            ly.self_qn.assign(32, 1.0f);
            ly.self_kn.assign(32, 1.0f);
            ly.cross_norm.assign(64, 1.0f);
            ly.cross_q = make_m8(64, 64, 0.02f, float(l) + 0.3f);
            ly.cross_kv = make_m8(128, 64, 0.02f, float(l) + 0.4f);
            ly.cross_o = make_m8(64, 64, 0.02f, float(l) + 0.5f);
            ly.cross_qn.assign(32, 1.0f);
            ly.cross_kn.assign(32, 1.0f);
            ly.ffn_norm.assign(64, 1.0f);
            ly.ffn_gu = make_m8(256, 64, 0.02f, float(l) + 0.6f);
            ly.ffn_down = make_m8(64, 128, 0.02f, float(l) + 0.7f);
            dec.layers.push_back(std::move(ly));
        }
        return dec;
    };

    const auto dec = build_dec();
    constexpr int valid_t = 4;
    std::vector<float> enc_row(size_t(valid_t) * 64);
    for (size_t i = 0; i < enc_row.size(); ++i)
        enc_row[i] = 0.2f * std::sin(float(i + 1) * 0.13f);

    // 1. Confident fast path (margin_tau = 0.0f) never triggers beam search and matches greedy bit-for-bit.
    CohereDecoder::Scratch sc_greedy{}, sc_conf{}, sc_beam{};
    const auto w_greedy = dec.decode(enc_row.data(), valid_t, size_t(valid_t) * frame_samples, dictate::Language::en,
                                     true, 1, sc_greedy);
    dictate::BeamConfig cfg_conf{4, 0.0f, 0.8};
    const auto w_conf = dec.decode(enc_row.data(), valid_t, size_t(valid_t) * frame_samples, dictate::Language::en,
                                   true, 1, sc_conf, nullptr, 0, 0, nullptr, 0,
                                   dictate::LanguageMask::all_supported(), cfg_conf);
    check(sc_conf.beam_triggered == 0, "confident decode skips micro-beam search");
    check(sc_conf.gen_ids == sc_greedy.gen_ids && w_conf.size() == w_greedy.size(),
          "confident decode matches greedy bit-for-bit");

    // 2. Forced uncertain decode (margin_tau = 1e6f) triggers Beam-4, preserves monotonic timestamps, and reaches
    // zero heap growth on repeated calls.
    dictate::BeamConfig cfg_force{4, 1e6f, 0.8};
    const auto w_beam1 = dec.decode(enc_row.data(), valid_t, size_t(valid_t) * frame_samples, dictate::Language::en,
                                    true, 1, sc_beam, nullptr, 0, 0, nullptr, 0,
                                    dictate::LanguageMask::all_supported(), cfg_force);
    if (!sc_greedy.gen_ids.empty()) {
        check(sc_beam.beam_triggered == 1, "forced uncertain decode triggers micro-beam search");
        const size_t cap_after_first = sc_beam.capacity_bytes();
        size_t prev_end = 0;
        for (const auto &w : w_beam1) {
            check(w.start_sample <= w.end_sample && w.end_sample >= prev_end,
                  "beam-search word timestamps stay monotonic");
            prev_end = w.end_sample;
        }
        const auto w_beam2 = dec.decode(enc_row.data(), valid_t, size_t(valid_t) * frame_samples,
                                        dictate::Language::en, true, 1, sc_beam, nullptr, 0, 0, nullptr, 0,
                                        dictate::LanguageMask::all_supported(), cfg_force);
        check(sc_beam.capacity_bytes() == cap_after_first, "repeated beam decode performs zero heap growth");
        check(w_beam2.size() == w_beam1.size(), "repeated beam decode is deterministic");
    }

    // 3. Real model sanity check (if installed): compare forced beam vs greedy on crafted token-override check is
    // covered by the unit test + real-audio eval-stream matrix below.
}

void test_propose_suffix_draft_rules() {
    using dictate::cohere::SuffixDraftConfig;
    using dictate::cohere::SuffixDraftProposal;
    using dictate::cohere::SuffixDraftState;
    using dictate::cohere::advance_suffix_draft_state;
    using dictate::cohere::detect_left_trim_shift;
    using dictate::cohere::propose_suffix_draft;
    constexpr int kVocab = 100;
    constexpr int kEos = 3;
    constexpr int kNs = 4;

    const auto cfg = [](int max_k) { return SuffixDraftConfig{max_k, kVocab, kEos, kNs}; };
    const auto st = [](bool has_cursor, size_t cursor, uint8_t misses = 0, uint8_t streak = 0) {
        return SuffixDraftState{cursor, misses, streak, has_cursor};
    };

    // Empty / invalid inputs fail cleanly.
    check(propose_suffix_draft(nullptr, 0, nullptr, 0, cfg(7), st(false, 0)).count == 0,
          "propose_suffix_draft rejects null pointers");
    // Build a pool long enough to verify L=3 caps of 15 (normal) and 23 (full_accept_streak >= 1).
    std::vector<int> pool = {10, 20, 30, 40, 50, 20, 30};
    for (int i = 0; i < 30; ++i)
        pool.push_back(60 + (i % 30));

    // 3-gram beats 2-gram and 1-gram; normal L=3 cap is 15, streak>=1 raises to 23, miss drops to 7.
    const std::vector<int> g3 = {99, 10, 20, 30};
    const auto p3 = propose_suffix_draft(g3.data(), g3.size(), pool.data(), pool.size(), cfg(42), st(false, 0));
    check(p3.match_len == 3 && p3.next_pos == 3 && p3.count == 15 && p3.tokens[0] == 40,
          "propose_suffix_draft prefers 3-gram and caps normal L=3 at 15");
    const auto p3_streak =
        propose_suffix_draft(g3.data(), g3.size(), pool.data(), pool.size(), cfg(42), st(false, 0, 0, 1));
    check(p3_streak.match_len == 3 && p3_streak.count == 23,
          "propose_suffix_draft raises L=3 cap to 23 when full_accept_streak >= 1");
    const auto p3_miss =
        propose_suffix_draft(g3.data(), g3.size(), pool.data(), pool.size(), cfg(42), st(false, 0, 1, 0));
    check(p3_miss.match_len == 3 && p3_miss.count == 7,
          "propose_suffix_draft halves L=3 cap to 7 after a miss");

    // 2-gram without cursor picks the latest occurrence; cap is 7 normally, 3 after a miss.
    const std::vector<int> g2 = {99, 20, 30};
    const auto p2_latest = propose_suffix_draft(g2.data(), g2.size(), pool.data(), pool.size(), cfg(16), st(false, 0));
    check(p2_latest.match_len == 2 && p2_latest.next_pos == 7 && p2_latest.tokens[0] == 60 && p2_latest.count == 7,
          "propose_suffix_draft without cursor selects latest 2-gram match and caps at 7");
    const auto p2_miss = propose_suffix_draft(g2.data(), g2.size(), pool.data(), pool.size(), cfg(16), st(false, 0, 1));
    check(p2_miss.match_len == 2 && p2_miss.count == 3,
          "propose_suffix_draft drops L=2 cap to 3 after a miss");

    // 2-gram with cursor picks occurrence closest to cursor.
    const auto p2_cur = propose_suffix_draft(g2.data(), g2.size(), pool.data(), pool.size(), cfg(16), st(true, 3));
    check(p2_cur.match_len == 2 && p2_cur.next_pos == 3 && p2_cur.tokens[0] == 40,
          "propose_suffix_draft with cursor selects nearest 2-gram match");

    // Unigram without cursor: unique token allowed when gen_len <= 4, duplicate rejected, gen_len > 4 rejected.
    const std::vector<int> g1_uniq = {50};
    const auto p1_uniq =
        propose_suffix_draft(g1_uniq.data(), g1_uniq.size(), pool.data(), pool.size(), cfg(16), st(false, 0));
    check(p1_uniq.match_len == 1 && p1_uniq.next_pos == 5 && p1_uniq.count == 3 && p1_uniq.tokens[0] == 20,
          "propose_suffix_draft allows unique unigram without cursor when gen_len<=4 and caps at 3");

    const std::vector<int> g1_dup = {20};
    check(propose_suffix_draft(g1_dup.data(), g1_dup.size(), pool.data(), pool.size(), cfg(16), st(false, 0)).count ==
              0,
          "propose_suffix_draft rejects non-unique unigram without cursor");

    const std::vector<int> g1_long = {1, 2, 3, 4, 50};
    check(propose_suffix_draft(g1_long.data(), g1_long.size(), pool.data(), pool.size(), cfg(16), st(false, 0)).count ==
              0,
          "propose_suffix_draft rejects unigram without cursor when gen_len>4");

    // consec_misses >= 2 suppresses L=1 even with cursor.
    check(propose_suffix_draft(g1_uniq.data(), g1_uniq.size(), pool.data(), pool.size(), cfg(16), st(true, 5, 2))
              .count == 0,
          "propose_suffix_draft suppresses L=1 when consec_misses >= 2");

    // With cursor, L=1 recovers forward-only within [cursor, cursor+4] before falling back to cursor-1.
    const auto p1_fwd = propose_suffix_draft(g1_dup.data(), g1_dup.size(), pool.data(), pool.size(), cfg(16), st(true, 5));
    check(p1_fwd.match_len == 1 && p1_fwd.next_pos == 6 && p1_fwd.tokens[0] == 30 && p1_fwd.count == 3,
          "propose_suffix_draft with cursor performs forward L=1 recovery");
    // -1 insertion recovery when forward window misses.
    const std::vector<int> ins_pool = {11, 22, 33, 44, 55, 66};
    const std::vector<int> g1_ins = {22};
    const auto p1_back =
        propose_suffix_draft(g1_ins.data(), g1_ins.size(), ins_pool.data(), ins_pool.size(), cfg(16), st(true, 3));
    check(p1_back.match_len == 1 && p1_back.next_pos == 2 && p1_back.tokens[0] == 33,
          "propose_suffix_draft recovers L=1 at cursor-1 when forward misses");
    // Forward beats cursor-1 on tie.
    const std::vector<int> tie_pool = {11, 22, 33, 22, 44, 55};
    const auto p1_tie =
        propose_suffix_draft(g1_ins.data(), g1_ins.size(), tie_pool.data(), tie_pool.size(), cfg(16), st(true, 3));
    check(p1_tie.match_len == 1 && p1_tie.next_pos == 4 && p1_tie.tokens[0] == 44,
          "propose_suffix_draft prefers forward L=1 over cursor-1 on tie");

    // Right-edge walk-off: cursor == pool_len blocks L=2/L=1; cursor > pool_len + 2 returns empty even for L=3.
    check(propose_suffix_draft(g2.data(), g2.size(), pool.data(), pool.size(), cfg(16), st(true, pool.size())).count ==
              0,
          "propose_suffix_draft blocks backward L=2 match when cursor >= pool_len");
    check(propose_suffix_draft(g1_uniq.data(), g1_uniq.size(), pool.data(), pool.size(), cfg(16), st(true, pool.size()))
              .count == 0,
          "propose_suffix_draft skips L=1 when cursor >= pool_len");
    check(propose_suffix_draft(g3.data(), g3.size(), pool.data(), pool.size(), cfg(16), st(true, pool.size() + 3))
              .count == 0,
          "propose_suffix_draft disables all matching when cursor > pool_len + 2");

    // Global L=3 fallback recovers self-healing cursor drift outside [cursor-6, cursor+24].
    std::vector<int> far_pool(60, 77);
    far_pool[5] = 10;
    far_pool[6] = 20;
    far_pool[7] = 30;
    far_pool[8] = 40;
    far_pool[9] = 41;
    const auto p3_far =
        propose_suffix_draft(g3.data(), g3.size(), far_pool.data(), far_pool.size(), cfg(16), st(true, 45));
    check(p3_far.match_len == 3 && p3_far.next_pos == 8 && p3_far.tokens[0] == 40,
          "propose_suffix_draft falls back globally on L=3 when local cursor window misses");

    // Terminal token does not shadow a valid earlier match.
    const std::vector<int> shadow_pool = {11, 12, 13, 14, 15, 11, 12, kEos, 16};
    const std::vector<int> g_shadow = {11, 12};
    const auto p_shadow =
        propose_suffix_draft(g_shadow.data(), g_shadow.size(), shadow_pool.data(), shadow_pool.size(), cfg(16),
                             st(false, 0));
    check(p_shadow.match_len == 2 && p_shadow.next_pos == 2 && p_shadow.count == 5 && p_shadow.tokens[0] == 13,
          "propose_suffix_draft skips terminal-shadowed candidate to return valid match");
    // Terminal token clipping and max_k clamp.
    const std::vector<int> term_pool = {11, 12, 13, 14, kEos, 15, 16};
    const auto p_term =
        propose_suffix_draft(g_shadow.data(), g_shadow.size(), term_pool.data(), term_pool.size(), cfg(16),
                             st(false, 0));
    check(p_term.match_len == 2 && p_term.count == 2 && p_term.tokens[0] == 13 && p_term.tokens[1] == 14,
          "propose_suffix_draft clips before terminal EOS token");
    const auto p_clamp = propose_suffix_draft(g3.data(), g3.size(), pool.data(), pool.size(), cfg(2), st(false, 0));
    check(p_clamp.count == 2, "propose_suffix_draft clamps count to max_k");

    // advance_suffix_draft_state FSM transitions.
    {
        SuffixDraftState s{};
        const SuffixDraftProposal prop{pool.data() + 3, 5, 3, 3};
        advance_suffix_draft_state(s, prop, 5, 20);
        check(s.has_cursor && s.cursor == 9 && s.consec_misses == 0 && s.full_accept_streak == 1,
              "advance_suffix_draft_state increments streak and skips bonus token on full accept");
        advance_suffix_draft_state(s, prop, 2, 20);
        check(s.cursor == 5 && s.consec_misses == 0 && s.full_accept_streak == 0,
              "advance_suffix_draft_state resets streak on partial accept");
        advance_suffix_draft_state(s, prop, 0, 20);
        check(s.cursor == 6 && s.consec_misses == 1 && s.full_accept_streak == 0,
              "advance_suffix_draft_state increments misses and advances cursor by 1 on miss");
        s.cursor = 23;
        advance_suffix_draft_state(s, SuffixDraftProposal{}, 0, 20);
        check(s.cursor == 24, "advance_suffix_draft_state advances empty proposal cursor up to pool_len+4");
        advance_suffix_draft_state(s, SuffixDraftProposal{}, 0, 20);
        check(s.cursor == 24, "advance_suffix_draft_state clamps cursor at pool_len+4");
    }

    // detect_left_trim_shift: null/short, silence, prefix-aligned, unrelated, exact unfaded & faded shift.
    {
        check(detect_left_trim_shift(nullptr, 0, nullptr, 0) == 0u, "detect_left_trim_shift rejects null");
        std::vector<float> sig(4000, 0.f);
        for (size_t i = 0; i < sig.size(); ++i)
            sig[i] = 0.25f * std::sin(float(i) * 0.17f + float(i * i % 97) * 0.03f);
        std::vector<float> sil(4000, 0.f);
        check(detect_left_trim_shift(sil.data(), sil.size(), sil.data(), sil.size()) == 0u,
              "detect_left_trim_shift returns 0 on silence");
        check(detect_left_trim_shift(sig.data(), sig.size(), sig.data(), sig.size()) == 0u,
              "detect_left_trim_shift returns 0 on prefix-aligned identical audio");
        std::vector<float> other(4000, 0.f);
        for (size_t i = 0; i < other.size(); ++i)
            other[i] = 0.25f * std::cos(float(i) * 0.31f);
        check(detect_left_trim_shift(sig.data(), sig.size(), other.data(), other.size()) == 0u,
              "detect_left_trim_shift returns 0 on unrelated audio");
        const size_t shift = 1234u;
        std::vector<float> trimmed(sig.begin() + std::ptrdiff_t(shift), sig.end());
        check(detect_left_trim_shift(sig.data(), sig.size(), trimmed.data(), trimmed.size()) == shift,
              "detect_left_trim_shift recovers exact unfaded left-trim shift");
        // Apply 320-sample left/right fades matching LiveStream::conditioned_window_into.
        std::vector<float> faded = trimmed;
        for (size_t i = 0; i < 320u; ++i) {
            faded[i] *= float(i) / 320.f;
            faded[faded.size() - 1u - i] *= float(i) / 320.f;
        }
        check(detect_left_trim_shift(sig.data(), sig.size(), faded.data(), faded.size()) == shift,
              "detect_left_trim_shift recovers exact faded left-trim shift");
    }
}

void test_hybrid_w1a5_v4_loader_and_decode_parity() {
    using namespace dictate::cohere;
    const fs::path tmp_st = fs::temp_directory_path() / "cohere_v4_w1a5_test.safetensors";
    CohereVocab v{};
    v.enc_hidden = 64;
    v.enc_layers = 1;
    v.enc_heads = 2;
    v.dec_hidden = 64;
    v.dec_layers = 2;
    v.dec_q_heads = 2;
    v.dec_kv_heads = 1;
    v.dec_head_dim = 32;
    v.dec_ffn = 128;
    v.dec_vocab = 16;
    v.eos_id = 3;
    v.nospeech_id = 1;
    v.max_length = 24;
    v.control_ids = {
        {"\xE2\x96\x81", 0}, {"<|nospeech|>", 1}, {"<|endoftext|>", 3}, {"<|startoftranscript|>", 4},
        {"<|pnc|>", 5},      {"<|startofcontext|>", 7}, {"<|unklang|>", 8}, {"<|clean|>", 9},
        {"<|verbatim|>", 10}, {"<|en|>", 11},
    };
    v.is_special.assign(16, 0);
    for (int id : {1, 3, 4, 5, 7, 8, 9, 10, 11})
        v.is_special[size_t(id)] = 1;
    v.decoded_bytes.assign(16, "x");
    v.decoded_bytes[0] = " ";
    v.decoded_bytes[2] = " w1a5";

    auto build_v4_tensors = [&](bool bad_neg_s1, bool bad_neg_g1) {
        std::vector<SyntheticTensorSpec> ts;
        auto add_f32 = [&](const std::string &name, std::vector<int64_t> sh, float val) {
            push_f32_tensor(ts, name, std::move(sh), val);
        };
        auto add_m8 = [&](const std::string &base, int rows, int cols, float phase) {
            std::vector<float> wf(size_t(rows) * size_t(cols));
            for (size_t i = 0; i < wf.size(); ++i)
                wf[i] = 0.05f * std::sin(float(i + 1) * 0.11f + phase);
            auto m8 = dictate::simd::quantize_matrix(wf.data(), nullptr, size_t(rows), size_t(cols));
            std::vector<uint8_t> qb(m8.w.size()), sb(m8.scale.size() * sizeof(float));
            std::memcpy(qb.data(), m8.w.data(), qb.size());
            std::memcpy(sb.data(), m8.scale.data(), sb.size());
            ts.push_back({base + ".q", "I8", {rows, cols}, std::move(qb)});
            ts.push_back({base + ".scale", "F32", {rows}, std::move(sb)});
        };
        auto add_q4 = [&](const std::string &base, int rows, int cols, float phase) {
            std::vector<float> wf(size_t(rows) * size_t(cols));
            for (size_t i = 0; i < wf.size(); ++i)
                wf[i] = 0.04f * std::cos(float(i + 1) * 0.09f + phase);
            auto m4 = dictate::simd::quantize_matrix4_b64(wf.data(), nullptr, size_t(rows), size_t(cols));
            std::vector<uint8_t> sb(m4.scale.size() * sizeof(float16_t));
            std::memcpy(sb.data(), m4.scale.data(), sb.size());
            ts.push_back({base + ".q4", "U8", {rows, cols / 2}, std::move(m4.w)});
            ts.push_back({base + ".s4", "F16", {rows, cols / 64}, std::move(sb)});
        };
        auto add_w1 = [&](const std::string &base, int rows, int cols, float phase) {
            std::vector<float> wf(size_t(rows) * size_t(cols));
            for (size_t i = 0; i < wf.size(); ++i)
                wf[i] = 0.04f * std::sin(float(i + 3) * 0.07f + phase);
            auto m1 = dictate::simd::quantize_matrix1_b64(wf.data(), nullptr, size_t(rows), size_t(cols));
            if (bad_neg_s1 && !m1.scale.empty())
                m1.scale[0] = static_cast<float16_t>(-0.25f);
            if (bad_neg_g1 && !m1.col_gain.empty())
                m1.col_gain[0] = static_cast<float16_t>(-0.5f);
            const int n_tiles = (rows + 31) / 32;
            const int n_blk = cols / 64;
            std::vector<uint8_t> sb(m1.scale.size() * sizeof(float16_t));
            std::vector<uint8_t> bb(m1.mean.size() * sizeof(float16_t));
            std::vector<uint8_t> gb(m1.col_gain.size() * sizeof(float16_t));
            std::memcpy(sb.data(), m1.scale.data(), sb.size());
            std::memcpy(bb.data(), m1.mean.data(), bb.size());
            std::memcpy(gb.data(), m1.col_gain.data(), gb.size());
            ts.push_back({base + ".w1", "U8", {n_tiles, n_blk * 256}, std::move(m1.w)});
            ts.push_back({base + ".s1", "F16", {rows, n_blk}, std::move(sb)});
            ts.push_back({base + ".b1", "F16", {rows, n_blk}, std::move(bb)});
            ts.push_back({base + ".g1", "F16", {cols}, std::move(gb)});
        };

        append_minimal_frontend_tensors(ts, 64);
        add_m8("dec.lm_head", 16, 64, 0.1f);
        ts.push_back({"dec.embed_special.ids", "U16", {2}, make_u16_tensor_bytes({3, 11})});
        add_f32("dec.embed_special.vecs", {2, 64}, 0.25f);
        add_f32("dec.final_norm", {64}, 1.0f);
        for (int l = 0; l < 2; ++l) {
            const std::string p = "dec." + std::to_string(l);
            add_f32(p + ".self_norm", {64}, 1.0f);
            add_w1(p + ".self.qkv", 128, 64, float(l) + 0.1f);
            add_w1(p + ".self.o", 64, 64, float(l) + 0.2f);
            add_f32(p + ".self.qn", {32}, 1.0f);
            add_f32(p + ".self.kn", {32}, 1.0f);
            add_f32(p + ".cross_norm", {64}, 1.0f);
            add_q4(p + ".cross.q", 64, 64, float(l) + 0.3f);
            add_q4(p + ".cross.kv", 128, 64, float(l) + 0.4f);
            add_q4(p + ".cross.o", 64, 64, float(l) + 0.5f);
            add_f32(p + ".cross.qn", {32}, 1.0f);
            add_f32(p + ".cross.kn", {32}, 1.0f);
            add_f32(p + ".ffn_norm", {64}, 1.0f);
            add_w1(p + ".ffn.gu", 256, 64, float(l) + 0.6f);
            add_q4(p + ".ffn.down", 64, 128, float(l) + 0.7f);
        }
        return ts;
    };

    const auto ts_ok = build_v4_tensors(false, false);
    for (size_t pad = 0; pad < 4u; ++pad) {
        write_synthetic_safetensors(tmp_st, ts_ok, pad, "cohere_cpu_head_v4_w1a5");
        auto head = load_cohere_cpu_head(tmp_st.string(), v);
        for (int l = 0; l < 2; ++l) {
            const auto &ly = head.decoder.layers[size_t(l)];
            check(ly.self_qkv.kind == CohereLinear::Kind::w1 && ly.self_o.kind == CohereLinear::Kind::w1 &&
                      ly.ffn_gu.kind == CohereLinear::Kind::w1 && ly.ffn_down.kind == CohereLinear::Kind::q4 &&
                      ly.cross_kv.kind == CohereLinear::Kind::q4 && ly.self_qkv.is_mapped_weights(),
                  "v4_w1a5 maps self.qkv/self.o/ffn.gu as zero-copy Matrix1 and cross.*/ffn.down as Q4_b64");
        }
        check(head.decoder.quantized_weight_bytes() > 0u, "v4_w1a5 quantized_weight_bytes accounts Matrix1 tensors");
        std::vector<float> enc_row(10 * 64, 0.1f);
        CohereDecoder::Scratch sc1{}, sc4{};
        const auto w1 = head.decoder.decode(enc_row.data(), 10, 10 * frame_samples, dictate::Language::en, true, 1, sc1);
        const auto w4 = head.decoder.decode(enc_row.data(), 10, 10 * frame_samples, dictate::Language::en, true, 4, sc4);
        check(sc1.gen_ids == sc4.gen_ids && sc1.gen_probs == sc4.gen_probs && w1.size() == w4.size(),
              "v4_w1a5 1-lane and 4-lane decode outputs are 0-ULP identical");
        const std::array<int, 2> draft2 = {2, 2};
        const std::array<int, 8> draft8 = {2, 2, 2, 2, 2, 2, 2, 2};
        (void)head.decoder.decode(enc_row.data(), 10, 10 * frame_samples, dictate::Language::en, true, 4, sc4,
                                  draft2.data(), draft2.size(), 0, nullptr, 777);
        check(sc4.gen_ids == sc1.gen_ids && sc4.gen_probs == sc1.gen_probs,
              "v4_w1a5 speculative draft_len=2 matches greedy 0-ULP");
        const size_t cap_after_draft8_init = [&] {
            (void)head.decoder.decode(enc_row.data(), 10, 10 * frame_samples, dictate::Language::en, true, 4, sc4,
                                      draft8.data(), draft8.size(), 0, nullptr, 777);
            return sc4.capacity_bytes();
        }();
        check(sc4.gen_ids == sc1.gen_ids && sc4.gen_probs == sc1.gen_probs,
              "v4_w1a5 speculative draft_len=8 matches greedy 0-ULP");
        (void)head.decoder.decode(enc_row.data(), 10, 10 * frame_samples, dictate::Language::en, true, 4, sc4,
                                  draft8.data(), draft8.size(), 0, nullptr, 777);
        check(sc4.capacity_bytes() == cap_after_draft8_init, "v4_w1a5 repeated draft_len=8 incurs zero heap growth");
    }

    // Reject negative .s1 and negative .g1 loudly.
    for (const bool neg_s1 : {true, false}) {
        write_synthetic_safetensors(tmp_st, build_v4_tensors(neg_s1, !neg_s1), 0, "cohere_cpu_head_v4_w1a5");
        bool threw = false;
        try {
            (void)load_cohere_cpu_head(tmp_st.string(), v);
        } catch (const std::runtime_error &) {
            threw = true;
        }
        check(threw, "v4_w1a5 loader rejects negative Matrix1 .s1 or .g1 scales");
    }
    // Reject non-finite (NaN / +Inf / -Inf) signed .b1 means loudly.
    for (const uint16_t bad_b1_bits : {uint16_t(0x7E00u), uint16_t(0x7C00u), uint16_t(0xFC00u)}) {
        auto ts_bad_b1 = build_v4_tensors(false, false);
        bool patched = false;
        for (auto &t : ts_bad_b1) {
            if (t.name == "dec.0.self.qkv.b1" && t.bytes.size() >= sizeof(uint16_t)) {
                std::memcpy(t.bytes.data(), &bad_b1_bits, sizeof(bad_b1_bits));
                patched = true;
                break;
            }
        }
        check(patched, "v4_w1a5 test patched dec.0.self.qkv.b1");
        write_synthetic_safetensors(tmp_st, ts_bad_b1, 0, "cohere_cpu_head_v4_w1a5");
        bool threw = false;
        try {
            (void)load_cohere_cpu_head(tmp_st.string(), v);
        } catch (const std::runtime_error &) {
            threw = true;
        }
        check(threw, "v4_w1a5 loader rejects non-finite Matrix1 .b1 mean");
    }
    fs::remove(tmp_st);
}

int main() try {
    test_hybrid_w1a5_v4_loader_and_decode_parity();
    test_propose_suffix_draft_rules();
    test_cohere_detail_kernels_direct();
    dictate::test_support::test_coreml_strided_iosurface_runtime();
    test_vocab_and_prompt();
    test_cohere_hotwords_and_replacements();
    test_dequantize_row_and_special_embed();
    test_decoder_memory_amplification_and_zero_alloc_scratch();
    test_decoder_q4_b64_parity();
    test_adaptive_spec_draft_cap_and_fused_q4_cross_kv();
    test_luoke_cross_kv_l0_prompt_receptive_field_and_hybrid_v3();
    test_soft_language_prior_and_cache_invalidation();
    test_micro_beam_search();
    test_decoder_bounds_rep_cjk_nan_and_validation();
    test_dynamic_row_stealing_gemv_parity();
    test_fp16_cross_kv_parity_and_persistent_team_reuse();
    test_fp16_self_kv_and_chunked_logit_summary_parity();
    test_mel_frontend();
    test_fast_neon_silu_accuracy();
    test_subsampling_fused_neon_and_fp16_out_parity();
    test_mmap_v2_alignment_and_corruption();
    test_dsp_frontend_eternal_laws();
    test_cohere_decoder_eternal_laws();
    test_idle_scratch_reclaim();
    test_self_speculative_prefix_batch_bit_exactness();
    test_nonspeech_null_dominance_bos_chain_cap_and_zero_pad_trim();
    test_e5rt_cache_sanitizer_stamps_fingerprint_and_storage_preflight();
    test_real_cohere_if_installed();
    return 0;
} catch (const std::exception &e) {
    std::cerr << "cohere-core-test FAILED: " << e.what() << std::endl;
    return 1;
}
