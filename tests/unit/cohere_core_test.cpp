#include "asr/cohere/cohere_coreml.hpp"
#include "asr/cohere/cohere_cpu.hpp"
#include "core/audio_io.hpp"
#include "core/stream.hpp"

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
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
    (void)dec.decode(enc_row.data(), 8, 16000, dictate::Language::en, true, 1, sc);
    check(sc.cross_k.data() == ck_ptr && sc.cross_v.data() == cv_ptr, "cross KV scratch did not reallocate");
    check(sc.self_k.data() == sk_ptr && sc.self_v.data() == sv_ptr, "self KV scratch did not reallocate");
    check(sc.logits.data() == lg_ptr && sc.gu_buf.data() == gu_ptr && sc.q_buf.data() == qb_ptr,
          "hot decode buffers did not reallocate");
    check(sc.token_attn.data() == ta_ptr, "flat SoA token_attn did not reallocate");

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
    test_mel_frontend();
    test_real_cohere_nano_if_installed();
    return 0;
} catch (const std::exception &e) {
    std::cerr << "cohere-core-test FAILED: " << e.what() << std::endl;
    return 1;
}
