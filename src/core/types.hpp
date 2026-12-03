#pragma once
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace dictate {
using Clock = std::chrono::steady_clock;

inline double ms_between(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

inline double ms_since(Clock::time_point t) { return ms_between(t, Clock::now()); }

inline std::string_view trim(std::string_view s) {
    const auto first = s.find_first_not_of(" \t\r\n");
    if (first == std::string_view::npos)
        return {};
    return s.substr(first, s.find_last_not_of(" \t\r\n") - first + 1);
}
enum class Backend : uint8_t { parakeet_ane, parakeet_mlx, whistle };
enum class Precision : uint8_t { fp16, q8, q4 };
enum class Language : uint8_t { en, de, fr, es, it, nl, pl, detect };

inline constexpr std::array<std::string_view, 7> language_codes{"en", "de", "fr", "es", "it", "nl", "pl"};

inline constexpr size_t sample_rate = 16000;
inline constexpr size_t max_record_samples = 5 * 60 * sample_rate;
// Every backend transcribes at most this much audio in one pass (backends with tighter buckets may chunk earlier).
inline constexpr size_t max_piece_samples = 30 * sample_rate;

// One recognized word with optional end timestamp (16 kHz samples from window start; 0 if unavailable) and token
// softmax confidence in [0, 1].
struct Word {
    std::string text;
    size_t end_sample = 0;
    float confidence = 1.f;
};

inline std::optional<Backend> parse_backend(std::string_view name) {
    if (name == "parakeet-ane" || name == "parakeet")
        return Backend::parakeet_ane;
    if (name == "parakeet-mlx")
        return Backend::parakeet_mlx;
    if (name == "whistle")
        return Backend::whistle;
    return std::nullopt;
}

inline std::optional<Precision> parse_precision(std::string_view name) {
    if (name == "fp16")
        return Precision::fp16;
    if (name == "q8")
        return Precision::q8;
    if (name == "q4")
        return Precision::q4;
    return std::nullopt;
}

inline std::optional<Language> parse_language(std::string_view code) {
    if (code == "auto")
        return Language::detect;
    for (size_t i = 0; i < language_codes.size(); ++i)
        if (code == language_codes[i])
            return Language(i);
    return std::nullopt;
}
} // namespace dictate
