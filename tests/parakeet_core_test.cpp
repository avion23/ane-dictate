#include "asr/parakeet/common.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace pk = dictate::parakeet;

void check(bool ok, const char *what) {
    if (!ok)
        throw std::runtime_error(std::string("failed: ") + what);
}

void write_safetensors(const std::filesystem::path &path, const std::string &header, const std::vector<float> &data) {
    std::ofstream out(path, std::ios::binary);
    const uint64_t len = uint64_t(header.size());
    out.write(reinterpret_cast<const char *>(&len), sizeof(len));
    out.write(header.data(), std::streamsize(header.size()));
    out.write(reinterpret_cast<const char *>(data.data()), std::streamsize(data.size() * sizeof(float)));
}

void test_safetensors() {
    const auto tmp = std::filesystem::temp_directory_path() / "ane-dictate-st-test.safetensors";

    // Intentionally odd header length to prove unaligned data_offset is handled safely under UBSan.
    const std::string hdr =
        R"({"__metadata__":{"fmt":"pt","nested":{"a":[1,2,3]}},"a":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]},"b":{"dtype":"F32","shape":[1],"data_offsets":[16,20]}})";
    check((8 + hdr.size()) % 4 != 0, "unaligned data start");
    write_safetensors(tmp, hdr, {1.5f, -2.25f, 3.0f, 4.75f, 9.5f});

    {
        pk::SafetensorsFile st(tmp.string());
        const auto a = st.take_f32("a", {2, 2});
        check(a.size() == 4 && a[0] == 1.5f && a[1] == -2.25f && a[2] == 3.0f && a[3] == 4.75f, "tensor a values");
        bool threw = false;
        try {
            st.check_consumed();
        } catch (const std::runtime_error &) {
            threw = true;
        }
        check(threw, "unconsumed tensor throws");
        const auto b = st.take_f32("b", {1});
        check(b.size() == 1 && b[0] == 9.5f, "tensor b values");
        st.check_consumed();
    }

    // Wrong shape throws.
    {
        pk::SafetensorsFile st(tmp.string());
        bool threw = false;
        try {
            (void)st.take_f32("a", {4});
        } catch (const std::runtime_error &) {
            threw = true;
        }
        check(threw, "shape mismatch throws");
    }

    // Truncated file throws.
    {
        std::ofstream out(tmp, std::ios::binary);
        const uint64_t len = 100;
        out.write(reinterpret_cast<const char *>(&len), sizeof(len));
        out.write("{}", 2);
    }
    {
        bool threw = false;
        try {
            pk::SafetensorsFile st(tmp.string());
        } catch (const std::runtime_error &) {
            threw = true;
        }
        check(threw, "truncated header throws");
    }

    std::filesystem::remove(tmp);
}

void test_mel() {
    const auto bank = pk::slaney_filterbank();
    const auto hann = pk::hann_window();
    check(bank.size() == size_t(pk::mels) * size_t(pk::bins), "filterbank size");
    check(hann.size() == size_t(pk::n_fft), "hann size");

    std::vector<float> audio(16000);
    for (size_t i = 0; i < audio.size(); ++i)
        audio[i] = 0.25f * std::sin(2.f * float(M_PI) * 440.f * float(i) / 16000.f);
    int frames = 0;
    const auto mel = pk::compute_mel(audio.data(), int(audio.size()), bank, hann, frames);
    check(frames == 101, "1s clip mel frame count");
    check(mel.size() == size_t(frames) * size_t(pk::mels), "mel element count");
    for (const float v : mel)
        check(std::isfinite(v), "mel values finite");

    // Reflect padding reads n_fft / 2 samples past each end, so shorter clips are rejected instead of read out of
    // bounds.
    bool threw = false;
    try {
        (void)pk::compute_mel(audio.data(), pk::n_fft / 2, bank, hann, frames);
    } catch (const std::invalid_argument &) {
        threw = true;
    }
    check(threw, "too-short clip throws");
}

// A decoder with all-zero weights: every frame's logits are the output bias.
pk::TdtDecoder constant_decoder(int token, int duration_index) {
    const auto zeros = [](size_t rows, size_t cols) {
        return dictate::simd::Matrix8{std::vector<int8_t>(rows * cols), std::vector<float>(rows),
                                      std::vector<float>(rows), rows, cols};
    };
    pk::TdtDecoder d;
    d.embed.assign(size_t(pk::vocab + 1) * pk::pred_dim, 0);
    for (auto &m : d.lstm)
        m = zeros(4 * pk::pred_dim, 2 * pk::pred_dim);
    d.pred = zeros(pk::joint_dim, pk::pred_dim);
    d.out = zeros(pk::outputs, pk::joint_dim);
    d.out.bias[size_t(token)] = 5.f;
    d.out.bias[size_t(pk::vocab + 1 + duration_index)] = 5.f;
    return d;
}

void test_decode() {
    constexpr int t = 6;
    const std::vector<float> enc(size_t(t) * pk::joint_dim, 0.f);

    // Token 7 with duration 4 at frames 0 and 4: the second would end at frame 8, past the 6 encoder frames.
    const auto tokens = pk::decode_greedy(constant_decoder(7, 4), enc.data(), t, 1);
    check(tokens.size() == 2 && tokens[0].id == 7 && tokens[1].id == 7, "one token per duration step");
    check(tokens[0].end_frame == 4 && tokens[1].end_frame == t, "end frame clamped to the clip");

    // Blank with duration 0 on every frame advances frame by frame and emits nothing.
    check(pk::decode_greedy(constant_decoder(pk::blank, 0), enc.data(), t, 1).empty(), "blank duration 0 ends");
}

void test_detokenize() {
    std::vector<std::string> pieces = {
        "\xE2\x96\x81Hello",
        "\xE2\x96\x81wor",
        "ld",
        "\xE2\x96\x81!",
        "<0x3F>",
    };
    const std::vector<pk::Token> tokens = {
        {0, 2, 0.9f},
        {1, 4, 0.8f},
        {2, 5, 0.5f},
        {3, 6, 0.95f},
        {4, 7, 1.0f},
    };
    const auto words = pk::detokenize_words(pieces, tokens);
    check(words.size() == 2, "two words");
    check(words[0].text == "Hello" && words[0].end_sample == 2 * 1280, "first word + timestamp");
    check(words[1].text == "world!?" && words[1].end_sample == 7 * 1280, "second word + punct merge + byte fallback");
    check(pk::join_words(words) == "Hello world!?", "join_words");
}
} // namespace

int main() {
    test_safetensors();
    test_mel();
    test_decode();
    test_detokenize();
    return 0;
}
