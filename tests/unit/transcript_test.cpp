// Checks the transcript documents (txt, srt, vtt, json, md) and how words are cut into their segments.
#include "core/transcript.hpp"
#include "core/utf8.hpp"

#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

using namespace dictate;

namespace {
int failures = 0;

void expect(const std::string &got, const std::string &want, const char *what) {
    if (got == want)
        return;
    std::fprintf(stderr, "FAIL %s:\n--- got\n%s\n--- want\n%s\n---\n", what, got.c_str(), want.c_str());
    ++failures;
}
void expect(size_t got, size_t want, const char *what) { expect(std::to_string(got), std::to_string(want), what); }
void expect_true(bool ok, const char *what) {
    if (ok)
        return;
    std::fprintf(stderr, "FAIL %s\n", what);
    ++failures;
}

constexpr size_t ms = sample_rate / 1000;

Word word(const char *text, size_t start_ms, size_t end_ms, float confidence = 0.9f) {
    return {text, start_ms * ms, end_ms * ms, confidence};
}

std::string document(TranscriptFormat format, const std::vector<std::vector<Word>> &pieces, size_t total_ms,
                     const char *title = "talk.m4a") {
    std::ostringstream out;
    TranscriptWriter writer(out, format, title);
    for (const auto &piece : pieces)
        writer.add(piece);
    writer.finish(total_ms * ms);
    return out.str();
}

std::vector<Segment> segments(const std::vector<Word> &words) {
    Segmenter segmenter;
    std::vector<Segment> out;
    for (const auto &w : words)
        segmenter.push(w, out);
    segmenter.finish(out);
    return out;
}
} // namespace

int main() {
    // Two sentences, a pause of 2.5 s, a third: three cues in two paragraphs. The words arrive in two pieces that do
    // not end where a cue does.
    const std::vector<std::vector<Word>> talk{
        {word("Good", 320, 560), word("morning", 560, 1040), word("everyone", 1040, 1680), word("and", 1680, 1840),
         word("welcome.", 1840, 2480, 0.75f), word("The", 2600, 2720), word("meeting", 2720, 3120)},
        {word("starts", 3120, 3520), word("at", 3520, 3640), word("noon", 3640, 3960), word("today.", 3960, 4400),
         word("Please", 6900, 7300), word("bring", 7300, 7600), word("your", 7600, 7800), word("<notes>", 7800, 8400),
         word("&", 8400, 8500), word("pens.", 8500, 9000)},
    };
    expect(document(TranscriptFormat::line, talk, 9500),
           "Good morning everyone and welcome. The meeting starts at noon today. Please bring your <notes> & pens.\n",
           "line: the whole text on one line");
    expect(document(TranscriptFormat::txt, talk, 9500),
           "Good morning everyone and welcome. The meeting starts at noon today.\n"
           "Please bring your <notes> & pens.\n",
           "txt: a paragraph a line");
    expect(document(TranscriptFormat::md, talk, 9500),
           "# talk.m4a\n\n"
           "**[00:00:00]** Good morning everyone and welcome. The meeting starts at noon today.\n\n"
           "**[00:00:06]** Please bring your <notes> & pens.\n",
           "md: a heading and time-stamped paragraphs");
    expect(document(TranscriptFormat::srt, talk, 9500),
           "1\n00:00:00,320 --> 00:00:02,480\nGood morning everyone and welcome.\n\n"
           "2\n00:00:02,600 --> 00:00:04,400\nThe meeting starts at noon today.\n\n"
           "3\n00:00:06,900 --> 00:00:09,000\nPlease bring your <notes> & pens.\n\n",
           "srt: numbered cues");
    expect(document(TranscriptFormat::vtt, talk, 9500),
           "WEBVTT\n\n"
           "00:00:00.320 --> 00:00:02.480\nGood morning everyone and welcome.\n\n"
           "00:00:02.600 --> 00:00:04.400\nThe meeting starts at noon today.\n\n"
           "00:00:06.900 --> 00:00:09.000\nPlease bring your &lt;notes&gt; &amp; pens.\n\n",
           "vtt: a header, cues, and escaped markup characters");
    expect(document(TranscriptFormat::json, {{word("Hi", 100, 300, 0.5f), word("\"there\".", 300, 800, 1.f)}}, 1000, "a \"b\".wav"),
           "{\n  \"file\": \"a \\\"b\\\".wav\",\n  \"segments\": [\n"
           "    {\"id\": 0, \"start\": 0.100, \"end\": 0.800, \"text\": \"Hi \\\"there\\\".\", \"words\": ["
           "{\"word\": \"Hi\", \"start\": 0.100, \"end\": 0.300, \"confidence\": 0.500}, "
           "{\"word\": \"\\\"there\\\".\", \"start\": 0.300, \"end\": 0.800, \"confidence\": 1.000}]}\n"
           "  ],\n  \"text\": \"Hi \\\"there\\\".\",\n  \"duration\": 1.000\n}\n",
           "json: segments with their words");
    {
        // The JSON of the talk: three segments one after another, every word inside its segment.
        const std::string json = document(TranscriptFormat::json, talk, 9500);
        size_t ids = 0;
        for (size_t at = json.find("{\"id\": "); at != std::string::npos; at = json.find("{\"id\": ", at + 1))
            ++ids;
        expect(ids, 3, "json: one segment per cue");
        expect(json.find("\"text\": \"Good morning everyone and welcome. The meeting starts at noon today. Please bring "
                         "your <notes> & pens.\"") != std::string::npos
                   ? "whole"
                   : "missing",
               "whole", "json: the whole text behind the segments");
        expect(json.substr(json.size() - 22), "  \"duration\": 9.500\n}\n", "json: the length of the recording");
    }

    // A recording without a word: an empty text, an empty cue list, valid JSON and a bare heading.
    expect(document(TranscriptFormat::line, {}, 3000), "", "empty: line");
    expect(document(TranscriptFormat::txt, {{}}, 3000), "", "empty: txt");
    expect(document(TranscriptFormat::srt, {}, 3000), "", "empty: srt");
    expect(document(TranscriptFormat::vtt, {}, 3000), "WEBVTT\n\n", "empty: vtt");
    expect(document(TranscriptFormat::md, {}, 3000), "# talk.m4a\n", "empty: md");
    expect(document(TranscriptFormat::json, {}, 3000, "x"),
           "{\n  \"file\": \"x\",\n  \"segments\": [],\n  \"text\": \"\",\n  \"duration\": 3.000\n}\n", "empty: json");

    {
        // A short sentence does not end a cue; the next one does.
        const auto cues = segments({word("Yes.", 0, 300), word("That", 400, 600), word("works", 600, 900),
                                    word("for", 900, 1000), word("me", 1000, 1100), word("too.", 1100, 1300),
                                    word("Next.", 1400, 1800)});
        expect(cues.size(), 2, "segments: a sentence under 24 characters is joined to the next");
        expect(cues[0].text(), "Yes. That works for me too.", "segments: the joined sentences");
        expect(cues[1].text(), "Next.", "segments: the last words are a cue of their own");
        expect(cues[0].paragraph && !cues[1].paragraph ? "first" : "other", "first", "segments: the first cue starts a paragraph");
    }
    {
        // No punctuation at all: cues of at most 84 characters and 7 s.
        std::vector<Word> words;
        for (size_t i = 0; i < 60; ++i)
            words.push_back(word("lorem", i * 300, i * 300 + 250));
        const auto cues = segments(words);
        bool bounded = !cues.empty();
        size_t total = 0;
        for (const auto &cue : cues) {
            bounded = bounded && cue.text().size() <= Segmenter::max_chars &&
                      cue.end_sample - cue.start_sample <= Segmenter::max_samples && cue.start_sample < cue.end_sample;
            total += cue.words.size();
        }
        expect(bounded ? "bounded" : "over", "bounded", "segments: no cue is longer than 84 characters or 7 s");
        expect(total, 60, "segments: every word is in a cue");
        expect(cues[0].words.size(), 14, "segments: 14 five-letter words fill 84 characters");
        // Slow speech: the 7 s end a cue before the 84 characters do.
        std::vector<Word> slow;
        for (size_t i = 0; i < 12; ++i)
            slow.push_back(word("slow", i * 1500, i * 1500 + 1000));
        expect(segments(slow)[0].words.size(), 5, "segments: 7 s end a cue of slow words");
    }
    {
        // A pause of 0.8 s ends a cue, one of 2 s starts a paragraph.
        const auto cues = segments({word("one", 0, 400), word("two", 1200, 1600), word("three", 3600, 4000)});
        expect(cues.size(), 3, "segments: a pause ends a cue");
        expect(!cues[1].paragraph && cues[2].paragraph ? "second" : "other", "second", "segments: 2 s start a paragraph");
    }
    {
        // Timestamps that are not in order (the last word of a piece and the first of the next, or none at all) come
        // out in order: no cue starts before the one before it ended, none is empty.
        const auto cues = segments({word("This sentence ends late.", 0, 3000), word("This one starts early.", 2500, 2600),
                                    word("And", 0, 0), word("these have no time at all.", 0, 0)});
        bool ordered = cues.size() == 2;
        for (size_t i = 0; ordered && i < cues.size(); ++i)
            ordered = cues[i].start_sample < cues[i].end_sample && (i == 0 || cues[i - 1].end_sample <= cues[i].start_sample);
        expect(ordered ? "ordered" : "tangled", "ordered", "segments: cues are in order whatever the words carry");
        const std::string srt = document(TranscriptFormat::srt, {{word("a b c d e f g h i j k l.", 5000, 4000)}}, 6000);
        expect(srt, "1\n00:00:05,000 --> 00:00:05,010\na b c d e f g h i j k l.\n\n", "segments: a word that ends before it starts");
    }

    expect(cue_time(0, ','), "00:00:00,000", "cue_time: zero");
    expect(cue_time((3 * 3600 + 25 * 60 + 7) * sample_rate + 8 * ms, '.'), "03:25:07.008", "cue_time: hours");
    expect(cue_time(100 * 3600 * sample_rate, ','), "100:00:00,000", "cue_time: past 99 hours");
    expect(cue_time(15, ','), "00:00:00,000", "cue_time: under a millisecond rounds down");
    expect(cue_lines("short"), "short", "cue_lines: a short cue is one line");
    expect(cue_lines("Speech recognition on Apple silicon is fast and efficient."),
           "Speech recognition on Apple\nsilicon is fast and efficient.", "cue_lines: two lines broken near the middle");
    expect(cue_lines(std::string(60, 'x')), std::string(60, 'x'), "cue_lines: a word is not broken");
    {
        // P2.2 T12: cue_lines and Segmenter measure width in Unicode scalars rather than UTF-8 bytes.
        std::string accented;
        for (int i = 0; i < 11; ++i)
            accented += "\xC3\xA9";
        accented += " " + accented; // 23 scalars, 45 UTF-8 bytes (< 42 scalar width)
        expect(cue_lines(accented), accented, "P2.2 T12: accented cue <= 42 scalars stays on one line");

        std::string cjk_word = "\xE6\x97\xA5\xE6\x9C\xAC\xE8\xAA\x9E"; // 3 scalars, 9 UTF-8 bytes
        std::vector<Word> cjk_words;
        for (size_t i = 0; i < 9; ++i)
            cjk_words.push_back(word(cjk_word.c_str(), i * 200, i * 200 + 150)); // 9*3 + 8 = 35 scalars, 89 bytes
        const auto cjk_cues = segments(cjk_words);
        expect(cjk_cues.size(), 1, "P2.2: 35-scalar CJK line fits in one <= 84-scalar cue despite >84 UTF-8 bytes");
    }
    expect(json_string("a\tb\n\"c\"\\ \x01 \x7f"), "\"a\\u0009b\\u000a\\\"c\\\"\\\\ \\u0001 \\u007f\"", "json_string: escapes");
    expect(json_string("Gr\xc3\xbc\xc3\x9f""e \xe2\x82\xac \xf0\x9f\x8e\x99"), "\"Gr\xc3\xbc\xc3\x9f""e \xe2\x82\xac \xf0\x9f\x8e\x99\"",
           "json_string: UTF-8 stays as it is");
    expect(json_string("bad \xff\xc3 \xed\xa0\x80 end"), "\"bad \\ufffd\\ufffd \\ufffd\\ufffd\\ufffd end\"",
           "json_string: bytes that are not UTF-8 become U+FFFD");
    expect(strip_ill_formed_utf8("ok \xc3\xa9 \xff\xc0\xae\xed\xa0\x80\xf4\x90\x80\x80 end"), "ok \xc3\xa9  end",
           "strip_ill_formed_utf8: drops overlong, surrogate, >U+10FFFF, and stray bytes");
    expect(document(TranscriptFormat::json, {{word("x.", 0, 100, std::numeric_limits<float>::quiet_NaN())}}, 100, "n")
                       .find("\"confidence\": 0.000") != std::string::npos
               ? "zero"
               : "nan",
           "zero", "json: a NaN confidence is written as 0");

    static_assert(parse_transcript_format("srt") == TranscriptFormat::srt &&
                  parse_transcript_format("md") == TranscriptFormat::md &&
                  parse_transcript_format("json") == TranscriptFormat::json &&
                  parse_transcript_format("vtt") == TranscriptFormat::vtt &&
                  parse_transcript_format("txt") == TranscriptFormat::txt && !parse_transcript_format("line") &&
                  !parse_transcript_format("docx") && !parse_transcript_format(""));
    {
        const std::pair<std::string_view, std::optional<TranscriptFormat>> cases[] = {
            {"srt", TranscriptFormat::srt},   {"md", TranscriptFormat::md}, {"json", TranscriptFormat::json},
            {"vtt", TranscriptFormat::vtt},   {"txt", TranscriptFormat::txt}, {"line", std::nullopt},
            {"docx", std::nullopt},           {"", std::nullopt},
        };
        bool all_ok = true;
        for (const auto &[name, want] : cases) {
            const std::string runtime_name(name);
            all_ok = all_ok && (parse_transcript_format(runtime_name) == want);
        }
        expect_true(all_ok, "parse_transcript_format: the five formats and nothing else");
    }
    expect(std::string(transcript_extension(TranscriptFormat::line)) + transcript_extension(TranscriptFormat::vtt), "txtvtt",
           "transcript_extension");

    if (failures)
        return EXIT_FAILURE;
    std::puts("transcript-test: all passed");
    return EXIT_SUCCESS;
}
