#pragma once
#include "core/types.hpp"

#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

// A transcript as a document: timed words in, one of five text formats out, written as the words arrive so a
// recording of any length costs the memory of one cue.
namespace dictate {
enum class TranscriptFormat : uint8_t {
    line, // the whole text on one line: what `ane-dictate transcribe FILE` has always printed
    txt,  // plain text, one paragraph a line
    srt,  // SubRip cues
    vtt,  // WebVTT cues
    json, // segments with their words, timestamps in seconds
    md,   // a Markdown heading and time-stamped paragraphs
};

// "txt", "srt", "vtt", "json" or "md"; `line` has no name of its own.
constexpr std::optional<TranscriptFormat> parse_transcript_format(std::string_view name) noexcept {
    if (name == "txt")
        return TranscriptFormat::txt;
    if (name == "srt")
        return TranscriptFormat::srt;
    if (name == "vtt")
        return TranscriptFormat::vtt;
    if (name == "json")
        return TranscriptFormat::json;
    if (name == "md")
        return TranscriptFormat::md;
    return std::nullopt;
}

// The file extension of a format, without the dot.
constexpr const char *transcript_extension(TranscriptFormat format) {
    switch (format) {
    case TranscriptFormat::line:
    case TranscriptFormat::txt:
        return "txt";
    case TranscriptFormat::srt:
        return "srt";
    case TranscriptFormat::vtt:
        return "vtt";
    case TranscriptFormat::json:
        return "json";
    case TranscriptFormat::md:
        return "md";
    }
    throw std::logic_error("unknown transcript format");
}

static_assert(parse_transcript_format("srt") == TranscriptFormat::srt &&
              !parse_transcript_format("line").has_value());
static_assert(std::string_view(transcript_extension(TranscriptFormat::line)) == "txt" &&
              std::string_view(transcript_extension(TranscriptFormat::vtt)) == "vtt");

// A run of words shown together: one subtitle cue, one JSON segment.
struct Segment {
    size_t start_sample = 0, end_sample = 0; // 16 kHz samples from the start of the recording; start < end
    std::vector<Word> words;
    bool paragraph = false; // follows a pause of paragraph_gap or more, or is the first
    std::string text() const;
};

// Cuts words into segments as they arrive. A segment ends with the sentence (once it is 24 characters long), before
// a word that would make it longer than 84 characters (two subtitle lines of 42) or 7 s, and at a pause of 0.8 s;
// a pause of 2 s starts a paragraph. Timestamps come out in order whatever the words carry: a segment starts no
// earlier than the one before it ended and lasts at least 10 ms.
class Segmenter {
  public:
    static constexpr size_t max_chars = 84, sentence_chars = 24;
    static constexpr size_t max_samples = 7 * sample_rate;
    static constexpr size_t cue_gap = sample_rate * 8 / 10, paragraph_gap = 2 * sample_rate;

    // Takes the next word; the segment it completes, if any, is appended to `out`.
    void push(Word word, std::vector<Segment> &out);
    // Appends the segment still open, if any.
    void finish(std::vector<Segment> &out);

  private:
    void close(std::vector<Segment> &out);

    Segment open_;
    size_t chars_ = 0;
    size_t last_end_ = 0; // of the last word taken
    size_t floor_ = 0;    // where the next segment may start
    bool any_ = false;
};

// Writes one transcript to `out` in `format`. add() takes the words of the recording in order, in as many calls as
// they come in; finish() completes the document. `title` names the recording (the Markdown heading, "file" in JSON).
class TranscriptWriter {
  public:
    TranscriptWriter(std::ostream &out, TranscriptFormat format, std::string title);
    void add(const std::vector<Word> &words);
    // `total_samples` is the length of the recording.
    void finish(size_t total_samples);
    size_t segments() const noexcept { return count_; }

  private:
    void flush_ready();
    void write(const Segment &segment);

    std::ostream &out_;
    TranscriptFormat format_;
    std::string title_;
    Segmenter segmenter_;
    std::vector<Segment> ready_;
    std::string json_text_; // JSON only: the whole text, for the "text" field behind the segments
    size_t count_ = 0;
};

// "01:02:03" for whole-second clock timestamps (Markdown headings and CLI batch progress).
std::string format_hms(size_t total_seconds);
// "01:02:03,456" (`millis_sep` = ',') for SRT, "01:02:03.456" for WebVTT, of a 16 kHz sample index.
std::string cue_time(size_t sample, char millis_sep);
// `text` on at most two lines of about `width` characters, broken at the space nearest its middle.
std::string cue_lines(std::string_view text, size_t width = 42);
// `text` as a JSON string literal, quotes included; bytes that are not valid UTF-8 become U+FFFD.
std::string json_string(std::string_view text);
// Joins words with single ASCII spaces into one line of text.
std::string join_words(const std::vector<Word> &words);
} // namespace dictate
