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
    const auto p_en = voc.build_prompt(dictate::Language::en, false, false);
    check(p_en[3] == 6 && p_en[4] == 10 && p_en[5] == 11, "explicit English verbatim nopnc prompt");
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
    test_mel_frontend();
    test_real_cohere_nano_if_installed();
    return 0;
} catch (const std::exception &e) {
    std::cerr << "cohere-core-test FAILED: " << e.what() << std::endl;
    return 1;
}
