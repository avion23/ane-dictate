#pragma once
#include "core/utf8.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

// Deterministic bilingual (English + German) voice-editing post-processor for committed dictation spans.
// Pure C++17 domain core: zero OS/Apple frameworks, zero locks, zero mutable globals, zero exceptions, and a
// fixed-capacity (16-span) history ring tracking exact UTF-8 codepoint and UTF-16 code-unit lengths for
// macOS CGEvent / iOS UITextDocumentProxy parity.
namespace dictate {

enum class VoiceCommandKind : uint8_t {
    none,
    new_line,
    new_paragraph,
    scratch_that,
    undo_sentence,
};

struct UtfMetrics {
    size_t utf8_chars = 0;
    size_t utf16_units = 0;
};

constexpr bool operator==(UtfMetrics a, UtfMetrics b) noexcept {
    return a.utf8_chars == b.utf8_chars && a.utf16_units == b.utf16_units;
}
constexpr bool operator!=(UtfMetrics a, UtfMetrics b) noexcept { return !(a == b); }

struct VoiceEditAction {
    size_t erase_utf8_chars = 0;
    size_t erase_utf16_units = 0;
    std::string insert_text;
    VoiceCommandKind command = VoiceCommandKind::none;
    std::string erased_text{};
};

inline bool operator==(const VoiceEditAction &a, const VoiceEditAction &b) noexcept {
    return a.erase_utf8_chars == b.erase_utf8_chars && a.erase_utf16_units == b.erase_utf16_units &&
           a.insert_text == b.insert_text && a.command == b.command && a.erased_text == b.erased_text;
}
inline bool operator!=(const VoiceEditAction &a, const VoiceEditAction &b) noexcept { return !(a == b); }

// Counts exact Unicode scalar values (UTF-8 codepoints) and UTF-16 code units (BMP = 1, supplementary = 2).
// Malformed UTF-8 bytes each count as 1 replacement character (1 UTF-8 codepoint, 1 UTF-16 code unit).
constexpr UtfMetrics count_utf_metrics(std::string_view text) noexcept {
    UtfMetrics metrics{};
    for (size_t i = 0; i < text.size();) {
        const size_t n = utf8_seq_len(text, i);
        if (n == 0) {
            ++metrics.utf8_chars;
            ++metrics.utf16_units;
            ++i;
            continue;
        }
        ++metrics.utf8_chars;
        metrics.utf16_units += (n == 4) ? 2 : 1;
        i += n;
    }
    return metrics;
}

// Stable ASCII name for diagnostics and tests (exhaustive switch over VoiceCommandKind).
constexpr const char *voice_command_name(VoiceCommandKind kind) noexcept {
    switch (kind) {
    case VoiceCommandKind::none:
        return "none";
    case VoiceCommandKind::new_line:
        return "new_line";
    case VoiceCommandKind::new_paragraph:
        return "new_paragraph";
    case VoiceCommandKind::scratch_that:
        return "scratch_that";
    case VoiceCommandKind::undo_sentence:
        return "undo_sentence";
    }
    return "none";
}

static_assert(count_utf_metrics("Hi \xF0\x9F\xA6\x8A") == UtfMetrics{4, 5});

// Stateful, single-owner post-processor over committed transcript spans.
//
// Supported standalone or sentence-boundary-delimited commands (case-insensitive, optional single trailing
// '.', ',' or '!'):
//   - "new line" / "neue zeile"               -> inserts "\n"
//   - "new paragraph" / "neuer absatz"        -> inserts "\n\n"
//   - "scratch that" / "lösch das" /
//     "rückgängig" / "streich das"            -> erases the previous committed span from the ring
//   - "delete last sentence" /
//     "letzten satz löschen"                  -> erases back to the previous sentence boundary in the ring
//
// False-positive guard: command phrases embedded inside normal prose (e.g. "don't scratch that itch",
// "draw a new line on the chart", "Wait, scratch that.") are never triggered and pass through unchanged.
class VoiceCommandProcessor {
  public:
    static constexpr size_t history_capacity = 16;

    // Post-processes newly committed text. When `enabled == false`, performs a pure passthrough and does not
    // record or mutate history.
    VoiceEditAction process(std::string_view committed_text, bool enabled);

    // Clears all tracked spans in the history ring.
    void reset() noexcept;

    // Number of spans currently stored in the bounded history ring (0..history_capacity).
    size_t history_size() const noexcept { return count_; }

  private:
    struct CommittedSpan {
        std::string text;
        size_t utf8_chars = 0;
        size_t utf16_units = 0;
        bool ends_sentence = false;
        bool on_screen = true;

        void clear() noexcept {
            text.clear();
            utf8_chars = 0;
            utf16_units = 0;
            ends_sentence = false;
            on_screen = true;
        }
    };

    CommittedSpan &ring_at(size_t logical_index) noexcept {
        return ring_[(head_ + logical_index) % history_capacity];
    }
    const CommittedSpan &ring_at(size_t logical_index) const noexcept {
        return ring_[(head_ + logical_index) % history_capacity];
    }

    std::string_view consume_prose_prefix(std::string_view piece) noexcept;
    void push_span(std::string text, bool on_screen);
    void pop_span() noexcept;
    void apply_scratch_that(VoiceEditAction &action);
    void apply_undo_sentence(VoiceEditAction &action);

    std::array<CommittedSpan, history_capacity> ring_{};
    size_t head_ = 0;
    size_t count_ = 0;
    bool trim_next_prose_space_ = false;
};

} // namespace dictate
