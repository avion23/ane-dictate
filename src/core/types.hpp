#pragma once
#include "core/audio_constants.hpp"
#include "core/utf8.hpp"

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <ctime>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace dictate {
using Clock = std::chrono::steady_clock;

constexpr double ms_between(Clock::time_point a, Clock::time_point b) noexcept {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

inline double ms_since(Clock::time_point t) noexcept { return ms_between(t, Clock::now()); }

// Clamps (deadline - now) to [0, 24h] so steady_clock::time_point::max() never overflows int64_t nanosecond casts.
constexpr Clock::duration clamp_wait_duration(Clock::time_point now, Clock::time_point deadline) noexcept {
    if (deadline <= now)
        return Clock::duration::zero();
    constexpr auto max_slice = std::chrono::hours(24);
    const auto rem = deadline - now;
    return rem > max_slice ? max_slice : rem;
}

constexpr struct timespec clamp_deadline_to_timespec(Clock::time_point now, Clock::time_point deadline) noexcept {
    struct timespec ts {};
    const auto rem = clamp_wait_duration(now, deadline);
    if (rem > Clock::duration::zero()) {
        const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(rem).count();
        ts.tv_sec = static_cast<decltype(ts.tv_sec)>(ns / 1000000000LL);
        ts.tv_nsec = static_cast<decltype(ts.tv_nsec)>(ns % 1000000000LL);
    }
    return ts;
}

constexpr std::string_view trim(std::string_view s) noexcept {
    const auto first = s.find_first_not_of(" \t\r\n");
    if (first == std::string_view::npos)
        return {};
    return s.substr(first, s.find_last_not_of(" \t\r\n") - first + 1);
}

constexpr bool starts_with(std::string_view s, std::string_view prefix) noexcept {
    return s.size() >= prefix.size() && s.substr(0, prefix.size()) == prefix;
}

constexpr bool ends_with(std::string_view s, std::string_view suffix) noexcept {
    return s.size() >= suffix.size() && s.substr(s.size() - suffix.size()) == suffix;
}

constexpr char fold_ascii_lower(char c) noexcept {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c + ('a' - 'A')) : c;
}

constexpr bool is_ascii_letter(unsigned char c) noexcept {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
}

constexpr bool starts_ascii_upper(std::string_view s) noexcept {
    return !s.empty() && s.front() >= 'A' && s.front() <= 'Z';
}

constexpr bool is_sentence_terminator(char c) noexcept { return c == '.' || c == '!' || c == '?'; }

constexpr bool is_sentence_terminator_cp(uint32_t cp) noexcept {
    return cp == '.' || cp == '!' || cp == '?' ||
           cp == 0x061Fu || // Arabic ؟
           cp == 0x3002u || // CJK 。
           cp == 0xFF01u || // Fullwidth ！
           cp == 0xFF1Fu;   // Fullwidth ？
}

constexpr bool is_trailing_punct_cp(uint32_t cp) noexcept {
    return is_sentence_terminator_cp(cp) || cp == ',' || cp == ';' || cp == ':' ||
           cp == 0x060Cu || // Arabic ،
           cp == 0x061Bu || // Arabic ؛
           cp == 0x3001u || // CJK 、
           cp == 0xFF0Cu || // Fullwidth ，
           cp == 0xFF1Bu || // Fullwidth ；
           cp == 0xFF1Au;   // Fullwidth ：
}

constexpr bool ends_with_sentence_terminator(std::string_view s) noexcept {
    if (s.empty())
        return false;
    size_t seq_len = 0;
    return is_sentence_terminator_cp(decode_utf8_last(s, seq_len));
}

constexpr std::string_view trim_trailing_sentence_terminator(std::string_view s) noexcept {
    if (s.empty())
        return s;
    size_t seq_len = 0;
    if (is_sentence_terminator_cp(decode_utf8_last(s, seq_len)))
        s.remove_suffix(seq_len);
    return s;
}

constexpr bool equals_ascii_ci(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size())
        return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (fold_ascii_lower(a[i]) != fold_ascii_lower(b[i]))
            return false;
    }
    return true;
}

constexpr std::array<char, 2> byte_to_hex(uint8_t b) noexcept {
    constexpr char kHex[] = "0123456789abcdef";
    return {kHex[(b >> 4u) & 0x0Fu], kHex[b & 0x0Fu]};
}

template <typename Fn>
constexpr bool for_each_comma_token(std::string_view spec, Fn &&fn) noexcept(noexcept(fn(std::string_view{}))) {
    for (size_t at = 0; at <= spec.size();) {
        const size_t comma = spec.find(',', at);
        const std::string_view part =
            spec.substr(at, comma == std::string_view::npos ? spec.size() - at : comma - at);
        if (!fn(part))
            return false;
        if (comma == std::string_view::npos)
            break;
        at = comma + 1;
    }
    return true;
}

static_assert(starts_with("coreml_q4", "coreml_") && ends_with("model.safetensors", ".safetensors") &&
              !starts_with("q4", "coreml_") && !ends_with("mil", ".mil"));
static_assert(fold_ascii_lower('Z') == 'z' && fold_ascii_lower('9') == '9' &&
              starts_ascii_upper("Cohere") && !starts_ascii_upper("cohere") &&
              ends_with_sentence_terminator("done?") && ends_with_sentence_terminator("\xE3\x80\x82") &&
              ends_with_sentence_terminator("\xEF\xBC\x81") && ends_with_sentence_terminator("\xEF\xBC\x9F") &&
              ends_with_sentence_terminator("\xD8\x9F") && !ends_with_sentence_terminator("done") &&
              !ends_with_sentence_terminator("\xEF\xBC\x8C") && !ends_with_sentence_terminator("\xE3\x80\x81") &&
              trim_trailing_sentence_terminator("ok\xE3\x80\x82") == "ok" &&
              trim_trailing_sentence_terminator("ok\xD8\x9F") == "ok" &&
              equals_ascii_ci(".WAV", ".wav") && !equals_ascii_ci(".wav", ".mp3") &&
              byte_to_hex(0xAFu)[0] == 'a' && byte_to_hex(0xAFu)[1] == 'f');
enum class Backend : uint8_t { cohere_coreml };
enum class Precision : uint8_t { q4 };
enum class Language : uint8_t {
    ar, de, el, en, es, fr, it, ja, ko, nl, pl, pt, vi, zh,
    detect
};

// 14 Cohere Transcribe 2.0 ISO 639-1 language codes fitting inside LanguageMask's 32-bit bitset.
inline constexpr std::array<std::string_view, 14> language_codes{
    "ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"
};
static_assert(size_t(Language::detect) == language_codes.size());

inline constexpr size_t sample_rate = audio::sample_rate;
// Every backend transcribes at most this much audio in one pass (backends with tighter buckets may chunk earlier).
inline constexpr size_t max_piece_samples = 30 * sample_rate;

// One recognized word with optional start/end timestamps (16 kHz samples from window start; 0 if unavailable) and token
// softmax confidence in [0, 1]. `margin` is the smallest lead of a chosen token over its runner-up (top-1 minus top-2
// probability) among the word's tokens: near 0 when the model nearly chose something else, 1 when unavailable.
struct Word {
    std::string text;
    size_t start_sample = 0;
    size_t end_sample = 0;
    float confidence = 1.f;
    float margin = 1.f;
};

constexpr std::optional<Backend> parse_backend(std::string_view name) noexcept {
    if (name == "cohere-coreml" || name == "cohere")
        return Backend::cohere_coreml;
    return std::nullopt;
}

constexpr const char *precision_name(Precision p) noexcept {
    switch (p) {
    case Precision::q4:
        return "q4";
    }
    return "q4";
}

constexpr const char *coreml_subdir_name(Precision p) noexcept {
    switch (p) {
    case Precision::q4:
        return "coreml_q4";
    }
    return "coreml_q4";
}

constexpr std::optional<Precision> parse_precision(std::string_view name) noexcept {
    if (name == "q4")
        return Precision::q4;
    return std::nullopt;
}

constexpr std::optional<Language> parse_language(std::string_view code) noexcept {
    code = trim(code);
    if (code == "auto")
        return Language::detect;
    // Accept primary ISO 639-1 subtag of BCP-47 tags such as "de_DE" or "es-419".
    if (const size_t sep = code.find_first_of("_- "); sep != std::string_view::npos)
        code = code.substr(0, sep);
    for (size_t i = 0; i < language_codes.size(); ++i)
        if (code == language_codes[i])
            return Language(i);
    return std::nullopt;
}

// Compact 32-bit bitset over all 14 supported Cohere ISO 639-1 languages, plus optional primary language order prior.
// Under `--lang auto` (`all_supported()`), Cohere uses `<|unklang|>` directly; when a constrained mask/primary is
// active, Cohere applies an RMSNorm-invariant soft unit-sphere prior over `<|unklang|>` without hard-locking decode.
struct LanguageMask {
    uint32_t bits = all_bits;
    Language primary = Language::detect;
    static constexpr uint32_t all_bits = (uint32_t(1) << language_codes.size()) - 1u;

    static constexpr LanguageMask all_supported() noexcept { return {all_bits, Language::detect}; }

    static constexpr LanguageMask from_language(Language lang) noexcept {
        if (lang == Language::detect || size_t(lang) >= language_codes.size())
            return all_supported();
        return {uint32_t(1) << uint32_t(lang), lang};
    }

    constexpr bool empty() const noexcept { return bits == 0; }
    constexpr bool is_unconstrained() const noexcept { return bits == all_bits && primary == Language::detect; }

    constexpr bool contains(Language lang) const noexcept {
        if (lang == Language::detect)
            return bits == all_bits;
        if (size_t(lang) >= language_codes.size())
            return false;
        return (bits & (uint32_t(1) << uint32_t(lang))) != 0;
    }

    constexpr std::optional<Language> single_language() const noexcept {
        if (bits == 0 || (bits & (bits - 1u)) != 0)
            return std::nullopt;
        for (size_t i = 0; i < language_codes.size(); ++i)
            if (bits == (uint32_t(1) << i))
                return Language(i);
        return std::nullopt;
    }

    // Returns the first listed language if non-detect, else the lone bit, else Language::detect.
    constexpr Language primary_or_detect() const noexcept {
        if (primary != Language::detect)
            return primary;
        const auto single = single_language();
        return single ? *single : Language::detect;
    }

    constexpr bool operator==(LanguageMask other) const noexcept {
        return bits == other.bits && primary == other.primary;
    }
    constexpr bool operator!=(LanguageMask other) const noexcept { return !(*this == other); }

    // Parses "auto" or a comma-separated list of supported codes ("de", "en,de,es,pt,ja", "de_DE,en_US").
    // Records the first valid non-detect token as `primary`.
    static constexpr std::optional<LanguageMask> parse(std::string_view spec) noexcept {
        spec = trim(spec);
        if (spec.empty())
            return std::nullopt;
        if (spec == "auto")
            return all_supported();
        uint32_t acc = 0;
        Language first = Language::detect;
        const bool ok = for_each_comma_token(spec, [&](std::string_view raw) noexcept {
            const std::string_view part = trim(raw);
            if (part.empty())
                return false;
            const auto lang = parse_language(part);
            if (!lang)
                return false;
            if (first == Language::detect && *lang != Language::detect)
                first = *lang;
            acc |= from_language(*lang).bits;
            return true;
        });
        return (ok && acc != 0) ? std::optional<LanguageMask>(LanguageMask{acc, first}) : std::nullopt;
    }

    // Parses spec strictly when valid, or salvages recognized ISO 639-1 subtags from mixed comma-separated FFI inputs.
    // Records the first valid non-detect token as `primary`.
    static constexpr std::optional<LanguageMask> parse_lenient(std::string_view spec) noexcept {
        if (const auto exact = parse(spec))
            return exact;
        uint32_t acc = 0;
        Language first = Language::detect;
        (void)for_each_comma_token(spec, [&](std::string_view part) noexcept {
            if (const auto lang = parse_language(part); lang && *lang != Language::detect) {
                if (first == Language::detect)
                    first = *lang;
                acc |= from_language(*lang).bits;
            }
            return true;
        });
        return acc ? std::optional<LanguageMask>(LanguageMask{acc, first}) : std::nullopt;
    }
};

static_assert(trim("  hello \n") == "hello");
static_assert(parse_backend("cohere") == Backend::cohere_coreml && !parse_backend("invalid").has_value());
static_assert(parse_precision("q4") == Precision::q4 && !parse_precision("q8").has_value() &&
              std::string_view(precision_name(Precision::q4)) == "q4" &&
              std::string_view(coreml_subdir_name(Precision::q4)) == "coreml_q4");
static_assert(parse_language("de_DE") == Language::de && parse_language("auto") == Language::detect);
static_assert(LanguageMask::parse("en, de")->contains(Language::en) &&
              LanguageMask::parse("en, de")->contains(Language::de));
static_assert(LanguageMask::parse("es,de,en")->primary == Language::es &&
              LanguageMask::parse("de,en,es")->primary == Language::de &&
              *LanguageMask::parse("de,en") != *LanguageMask::parse("en,de") &&
              LanguageMask::parse("auto")->is_unconstrained());
static_assert(LanguageMask::parse_lenient("xx,es-419")->single_language() == Language::es &&
              LanguageMask::parse_lenient("xx,es-419")->primary == Language::es);
} // namespace dictate
