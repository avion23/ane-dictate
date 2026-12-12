#include "core/transcript.hpp"
#include "core/voice_commands.hpp"

#include <algorithm>
#include <cstdio>
#include <ostream>
#include <stdexcept>
#include <utility>

namespace dictate {
namespace {
bool ends_sentence(std::string_view word) {
    // Behind closing quotes and brackets: "done." and (done?) end a sentence too.
    while (!word.empty() && (word.back() == '"' || word.back() == '\'' || word.back() == ')' || word.back() == ']'))
        word.remove_suffix(1);
    return !word.empty() && (word.back() == '.' || word.back() == '?' || word.back() == '!');
}

// The bytes of the UTF-8 sequence at text[at], or 0 if there is none (a stray or truncated byte, an overlong form,
// a surrogate, a code point past U+10FFFF).
size_t utf8_length(std::string_view text, size_t at) {
    const auto byte = [&](size_t i) { return static_cast<unsigned char>(text[i]); };
    const unsigned char lead = byte(at);
    const size_t n = lead < 0x80 ? 1 : lead >= 0xc2 && lead < 0xe0 ? 2 : lead >= 0xe0 && lead < 0xf0 ? 3 : lead >= 0xf0 && lead < 0xf5 ? 4 : 0;
    if (n == 0 || at + n > text.size())
        return 0;
    for (size_t i = 1; i < n; ++i)
        if ((byte(at + i) & 0xc0) != 0x80)
            return 0;
    if (n == 3 && ((lead == 0xe0 && byte(at + 1) < 0xa0) || (lead == 0xed && byte(at + 1) >= 0xa0)))
        return 0;
    if (n == 4 && ((lead == 0xf0 && byte(at + 1) < 0x90) || (lead == 0xf4 && byte(at + 1) >= 0x90)))
        return 0;
    return n;
}

// Seconds with millisecond digits, exact: a sample is 1/16 ms.
std::string seconds(size_t sample) {
    const size_t ms = sample * 1000 / sample_rate;
    char buf[32];
    std::snprintf(buf, sizeof buf, "%zu.%03zu", ms / 1000, ms % 1000);
    return buf;
}

std::string clock(size_t sample) {
    const size_t s = sample / sample_rate;
    char buf[32];
    std::snprintf(buf, sizeof buf, "%02zu:%02zu:%02zu", s / 3600, s / 60 % 60, s % 60);
    return buf;
}

// WebVTT cue text may not hold these three as themselves.
std::string vtt_escape(std::string_view text) {
    std::string out;
    for (const char c : text) {
        if (c == '&')
            out += "&amp;";
        else if (c == '<')
            out += "&lt;";
        else if (c == '>')
            out += "&gt;";
        else
            out += c;
    }
    return out;
}
} // namespace

std::optional<TranscriptFormat> parse_transcript_format(std::string_view name) {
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

const char *transcript_extension(TranscriptFormat format) {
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

std::string join_words(const std::vector<Word> &words) {
    std::string out;
    for (const auto &w : words) {
        if (!out.empty())
            out += ' ';
        out += w.text;
    }
    return out;
}

std::string Segment::text() const { return join_words(words); }

void Segmenter::close(std::vector<Segment> &out) {
    if (open_.words.empty())
        return;
    constexpr size_t shortest = sample_rate / 100;
    open_.start_sample = std::max(open_.words.front().start_sample, floor_);
    open_.end_sample = std::max(open_.words.back().end_sample, open_.start_sample + shortest);
    floor_ = open_.end_sample;
    out.push_back(std::move(open_));
    open_ = {};
    chars_ = 0;
}

void Segmenter::push(Word word, std::vector<Segment> &out) {
    if (word.text.empty())
        return;
    // Words in order: none starts before the one before it ended, none ends before it starts.
    const size_t gap = any_ && word.start_sample > last_end_ ? word.start_sample - last_end_ : 0;
    word.start_sample = std::max(word.start_sample, last_end_);
    word.end_sample = std::max(word.end_sample, word.start_sample);
    const size_t word_chars = count_utf_metrics(word.text).utf8_chars;
    if (!open_.words.empty() && (gap >= cue_gap || chars_ + 1 + word_chars > max_chars ||
                                 word.end_sample - open_.words.front().start_sample > max_samples))
        close(out);
    if (open_.words.empty())
        open_.paragraph = !any_ || gap >= paragraph_gap;
    chars_ += (open_.words.empty() ? 0 : 1) + word_chars;
    last_end_ = word.end_sample;
    any_ = true;
    const bool sentence = ends_sentence(word.text);
    open_.words.push_back(std::move(word));
    if (sentence && chars_ >= sentence_chars)
        close(out);
}

void Segmenter::finish(std::vector<Segment> &out) { close(out); }

std::string cue_time(size_t sample, char millis_sep) {
    const size_t ms = sample * 1000 / sample_rate;
    char buf[40];
    std::snprintf(buf, sizeof buf, "%02zu:%02zu:%02zu%c%03zu", ms / 3600000, ms / 60000 % 60, ms / 1000 % 60, millis_sep,
                  ms % 1000);
    return buf;
}

std::string cue_lines(std::string_view text, size_t width) {
    const size_t total_chars = count_utf_metrics(text).utf8_chars;
    if (total_chars <= width)
        return std::string(text);
    // The space nearest the middle in Unicode scalars: two lines of about the same visual length read best.
    const size_t middle = total_chars / 2;
    size_t best = std::string_view::npos;
    size_t best_dist = total_chars;
    size_t char_pos = 0;
    for (size_t i = 0; i < text.size();) {
        if (text[i] == ' ') {
            const size_t dist = char_pos > middle ? char_pos - middle : middle - char_pos;
            if (best == std::string_view::npos || dist < best_dist) {
                best = i;
                best_dist = dist;
            }
        }
        const size_t n = utf8_length(text, i);
        i += n > 0 ? n : 1;
        ++char_pos;
    }
    if (best == std::string_view::npos)
        return std::string(text);
    std::string out(text);
    out[best] = '\n';
    return out;
}

std::string json_string(std::string_view text) {
    std::string out = "\"";
    for (size_t at = 0; at < text.size();) {
        const char c = text[at];
        const size_t n = utf8_length(text, at);
        if (n == 0) {
            out += "\\ufffd";
            ++at;
        } else if (n > 1) {
            out.append(text, at, n);
            at += n;
            continue;
        } else if (c == '"' || c == '\\') {
            out += '\\';
            out += c;
            ++at;
        } else if (static_cast<unsigned char>(c) < 0x20 || c == 0x7f) {
            char buf[8];
            std::snprintf(buf, sizeof buf, "\\u%04x", static_cast<unsigned>(static_cast<unsigned char>(c)));
            out += buf;
            ++at;
        } else {
            out += c;
            ++at;
        }
    }
    out += '"';
    return out;
}

TranscriptWriter::TranscriptWriter(std::ostream &out, TranscriptFormat format, std::string title)
    : out_(out), format_(format), title_(std::move(title)) {
    switch (format_) {
    case TranscriptFormat::line:
    case TranscriptFormat::txt:
    case TranscriptFormat::srt:
        break;
    case TranscriptFormat::vtt:
        out_ << "WEBVTT\n\n";
        break;
    case TranscriptFormat::json:
        out_ << "{\n  \"file\": " << json_string(title_) << ",\n  \"segments\": [";
        break;
    case TranscriptFormat::md:
        out_ << "# " << title_ << "\n";
        break;
    }
}

void TranscriptWriter::write(const Segment &segment) {
    const std::string text = segment.text();
    const bool first = count_ == 0;
    switch (format_) {
    case TranscriptFormat::line:
        out_ << (first ? "" : " ") << text;
        break;
    case TranscriptFormat::txt:
        out_ << (first ? "" : segment.paragraph ? "\n" : " ") << text;
        break;
    case TranscriptFormat::md:
        if (segment.paragraph) // a blank line in front: under the heading, and between paragraphs
            out_ << (first ? "\n" : "\n\n") << "**[" << clock(segment.start_sample) << "]** " << text;
        else
            out_ << ' ' << text;
        break;
    case TranscriptFormat::srt:
        out_ << count_ + 1 << '\n'
             << cue_time(segment.start_sample, ',') << " --> " << cue_time(segment.end_sample, ',') << '\n'
             << cue_lines(text) << "\n\n";
        break;
    case TranscriptFormat::vtt:
        out_ << cue_time(segment.start_sample, '.') << " --> " << cue_time(segment.end_sample, '.') << '\n'
             << vtt_escape(cue_lines(text)) << "\n\n";
        break;
    case TranscriptFormat::json: {
        out_ << (first ? "\n" : ",\n") << "    {\"id\": " << count_ << ", \"start\": " << seconds(segment.start_sample)
             << ", \"end\": " << seconds(segment.end_sample) << ", \"text\": " << json_string(text) << ", \"words\": [";
        for (size_t i = 0; i < segment.words.size(); ++i) {
            const Word &w = segment.words[i];
            // A word lies inside its segment, whose bounds were put in order.
            const size_t start = std::clamp(w.start_sample, segment.start_sample, segment.end_sample);
            const size_t end = std::clamp(w.end_sample, start, segment.end_sample);
            char confidence[16];
            const float c = w.confidence >= 0.f && w.confidence <= 1.f ? w.confidence : 0.f; // NaN lands on 0
            std::snprintf(confidence, sizeof confidence, "%.3f", double(c));
            out_ << (i ? ", " : "") << "{\"word\": " << json_string(w.text) << ", \"start\": " << seconds(start)
                 << ", \"end\": " << seconds(end) << ", \"confidence\": " << confidence << '}';
        }
        out_ << "]}";
        json_text_ += (first ? "" : " ") + text;
        break;
    }
    }
    ++count_;
}

void TranscriptWriter::add(const std::vector<Word> &words) {
    for (const auto &word : words)
        segmenter_.push(word, ready_);
    for (const auto &segment : ready_)
        write(segment);
    ready_.clear();
}

void TranscriptWriter::finish(size_t total_samples) {
    segmenter_.finish(ready_);
    for (const auto &segment : ready_)
        write(segment);
    ready_.clear();
    switch (format_) {
    case TranscriptFormat::line:
    case TranscriptFormat::txt:
    case TranscriptFormat::md:
        if (count_) // a recording without a word is an empty document
            out_ << '\n';
        break;
    case TranscriptFormat::srt:
    case TranscriptFormat::vtt:
        break;
    case TranscriptFormat::json:
        out_ << (count_ ? "\n  " : "") << "],\n  \"text\": " << json_string(json_text_)
             << ",\n  \"duration\": " << seconds(total_samples) << "\n}\n";
        break;
    }
    out_.flush();
}
} // namespace dictate
