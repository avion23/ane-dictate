// Checks transcribe_long(): a recording of any length is cut into encoder-sized pieces in constant memory, the
// same pieces Transcriber::words() cuts a recording held whole into, with every word at its place in the recording.
#include "asr/long_audio.hpp"
#include "core/audio_io.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

using namespace dictate;

namespace {
int failures = 0;

void check(bool cond, const char *what) {
    if (cond)
        return;
    std::fprintf(stderr, "FAIL %s\n", what);
    ++failures;
}

constexpr size_t burst_len = sample_rate / 2;
constexpr float quiet = 0.05f;

// A recording that is never held whole: 0.5 s bursts of a 440 Hz tone between 0.7 s and 3.5 s of digital silence,
// read block by block.
class Recording {
    std::vector<size_t> starts_; // of the bursts
    size_t length_, at_ = 0, next_ = 0;

  public:
    explicit Recording(size_t length) : length_(length) {
        uint32_t seed = 99;
        for (size_t start = sample_rate / 4; start + burst_len < length;) {
            starts_.push_back(start);
            seed = seed * 1664525u + 1013904223u;
            start += burst_len + sample_rate * 7 / 10 + size_t(seed >> 8) % (sample_rate * 28 / 10);
        }
    }
    const std::vector<size_t> &starts() const { return starts_; }
    size_t length() const { return length_; }

    size_t read(float *dst, size_t max) {
        const size_t n = std::min(max, length_ - at_);
        for (size_t i = 0; i < n; ++i, ++at_) {
            while (next_ < starts_.size() && at_ >= starts_[next_] + burst_len)
                ++next_;
            const bool in_burst = next_ < starts_.size() && at_ >= starts_[next_];
            dst[i] = in_burst ? 0.2f * std::sin(2.f * 3.1415926f * 440.f * float(at_ - starts_[next_]) / float(sample_rate)) : 0.f;
        }
        return n;
    }
    SampleSource source() {
        return [this](float *dst, size_t max) { return read(dst, max); };
    }
};

// A model that hears one word in every burst of a piece, from its first loud sample to its last.
class BurstModel final : public Transcriber {
    size_t limit_;
    bool timed_;

  public:
    size_t calls = 0, longest = 0;
    bool finite = true;

    BurstModel(size_t limit, bool timed) : limit_(limit), timed_(timed) {}
    const char *encoder_device() const override { return "test"; }

  protected:
    size_t max_chunk_samples() const override { return limit_; }
    std::string transcribe(const float *, size_t, Language) override { return {}; }
    std::vector<Word> transcribe_words(const float *samples, size_t n, Language) override {
        ++calls;
        longest = std::max(longest, n);
        timing_.encoder_ms += 1.0;
        std::vector<Word> words;
        constexpr size_t gap = sample_rate / 100; // a tone crosses zero; 10 ms of quiet end a burst
        size_t first = n, last = 0;
        for (size_t i = 0; i <= n; ++i) {
            finite = finite && (i == n || (std::isfinite(samples[i]) && std::fabs(samples[i]) <= 1.f));
            const bool loud = i < n && std::fabs(samples[i]) >= quiet;
            if (loud) {
                first = std::min(first, i);
                last = i;
            } else if (first < n && (i == n || i - last > gap)) {
                words.push_back({"word", timed_ ? first : 0, timed_ ? last + 1 : 0, 0.9f});
                first = n;
            }
        }
        return words;
    }
};

struct Heard {
    std::vector<Word> words;
    std::vector<size_t> ends; // of the pieces
    LongAudioResult result;
};

Heard hear(Transcriber &model, const SampleSource &source) {
    Heard heard;
    heard.result = transcribe_long(model, source, Language::detect, [&](std::vector<Word> &&words, size_t end) {
        heard.words.insert(heard.words.end(), words.begin(), words.end());
        heard.ends.push_back(end);
    });
    return heard;
}

// Speech without a pause: a word every 350 ms, each a 1 kHz square wave at a level of its own, by which a model
// that hears any stretch of the recording knows the word. The levels go up and down from word to word, so the
// quietest 100 ms near the end of a window lie inside a word.
constexpr size_t word_len = sample_rate * 35 / 100;
constexpr size_t spoken = 100; // 35 s
constexpr size_t edge_margin = sample_rate * 24 / 100;

float spoken_sample(size_t i) {
    const float level = 0.1f + 0.005f * float((i / word_len) * 37 % spoken);
    return i % 16 < 8 ? level : -level;
}

size_t spoken_word(float sample) { // 73 * 37 = 1 (mod 100)
    return size_t(std::lround((std::fabs(sample) - 0.1f) / 0.005f)) * 73 % spoken;
}

std::string word_name(size_t k) {
    char name[8];
    std::snprintf(name, sizeof(name), "w%03zu", k);
    return name;
}

// A model that, like an encoder with a receptive field, hears a word cleanly only with 240 ms of the recording on
// both sides of it inside the piece (the recording's own start and end are no cut). A word closer to an edge of the
// piece comes out as "frag", a word the edge runs through as the part of its name on this side of the edge.
class ContinuousSpeechBoundaryModel final : public Transcriber {
    size_t limit_;

  public:
    size_t longest = 0;

    explicit ContinuousSpeechBoundaryModel(size_t limit) : limit_(limit) {}
    const char *encoder_device() const override { return "test"; }

  protected:
    size_t max_chunk_samples() const override { return limit_; }
    std::string transcribe(const float *, size_t, Language) override { return {}; }
    std::vector<Word> transcribe_words(const float *samples, size_t n, Language) override {
        longest = std::max(longest, n);
        std::vector<Word> words;
        for (size_t a = 0; a < n;) {
            if (samples[a] == 0.f) { // the lead-in transcribe_long() pads an abrupt start with
                ++a;
                continue;
            }
            const size_t k = spoken_word(samples[a]);
            size_t b = a;
            while (b < n && samples[b] != 0.f && spoken_word(samples[b]) == k)
                ++b;
            const bool whole = b - a == word_len;
            const bool context = (k == 0 || a >= edge_margin) && (k + 1 == spoken || n - b >= edge_margin);
            const std::string name = word_name(k);
            words.push_back({!whole ? (b == n ? name.substr(0, 2) : name.substr(2)) : context ? name : "frag", a, b, 0.9f});
            a = b;
        }
        return words;
    }
};

// What is wrong with `words` as a transcript of the continuous speech: nothing when every word is there once, in
// order and at its place.
struct Damage {
    size_t frags = 0, doubled = 0, missing = 0, misplaced = 0;
    bool none() const { return frags + doubled + missing + misplaced == 0; }
};

Damage damage(const std::vector<Word> &words) {
    Damage d;
    std::vector<size_t> seen(spoken, 0);
    for (size_t i = 0; i < words.size(); ++i) {
        const Word &w = words[i];
        size_t k = spoken;
        for (size_t c = 0; c < spoken && k == spoken; ++c)
            if (w.text == word_name(c))
                k = c;
        if (k == spoken) {
            ++d.frags;
            continue;
        }
        ++seen[k];
        d.misplaced += (k != i || w.start_sample != k * word_len || w.end_sample != (k + 1) * word_len) ? 1 : 0;
    }
    for (const size_t count : seen) {
        d.missing += count == 0 ? 1 : 0;
        d.doubled += count > 1 ? count - 1 : 0;
    }
    return d;
}

std::string join_words(const std::vector<Word> &words) {
    std::string text;
    for (const auto &w : words)
        text += (text.empty() ? "" : " ") + w.text;
    return text;
}

bool same_words(const std::vector<Word> &a, const std::vector<Word> &b) {
    return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin(), [](const Word &x, const Word &y) {
               return x.text == y.text && x.start_sample == y.start_sample && x.end_sample == y.end_sample;
           });
}
} // namespace

int main() {
    constexpr size_t limit = 8800 * sample_rate / 1000; // the ANE encoder window
    constexpr size_t most_held = limit + Transcriber::piece_lookahead + sample_rate;

    {
        // Two hours, 115 million samples: nothing but one piece and its look-ahead is ever held.
        Recording recording(2 * 3600 * sample_rate);
        BurstModel model(limit, true);
        const auto heard = hear(model, recording.source());
        const auto &starts = recording.starts();
        check(heard.result.samples == recording.length() && heard.ends.back() == recording.length(),
              "two hours: the whole recording is read");
        check(heard.result.peak_buffered <= most_held, "two hours: no more than a piece, its look-ahead and a block is held");
        check(model.longest <= limit && model.calls == heard.result.pieces - heard.result.silent_pieces,
              "two hours: no piece outgrows the encoder window");
        check(heard.result.pieces == heard.ends.size() && heard.result.pieces >= recording.length() / limit,
              "two hours: pieces of up to 8.8 s");
        check(heard.result.encoder_ms == double(model.calls), "two hours: the timings of the pieces add up");
        check(heard.words.size() == starts.size(), "two hours: every word once, none lost or doubled where pieces meet");
        bool placed = heard.words.size() == starts.size();
        for (size_t i = 0; placed && i < starts.size(); ++i) {
            // The tone passes the threshold a few samples after it begins and before it ends.
            const Word &w = heard.words[i];
            placed = w.start_sample >= starts[i] && w.start_sample < starts[i] + 16 && w.end_sample <= starts[i] + burst_len &&
                     w.end_sample + 16 > starts[i] + burst_len;
        }
        check(placed, "two hours: every word carries its place in the recording, to the last one");
        bool between = true;
        for (size_t i = 0, burst = 0; between && i + 1 < heard.ends.size(); ++i) {
            while (burst < starts.size() && starts[burst] + burst_len <= heard.ends[i])
                ++burst;
            between = burst == starts.size() || heard.ends[i] <= starts[burst];
        }
        check(between, "two hours: every cut lies in the silence between two words");
    }

    {
        // Five minutes read in blocks give the pieces and words of the same five minutes held whole.
        const size_t length = 5 * 60 * sample_rate + 1234;
        Recording streamed(length), whole(length);
        std::vector<float> samples(length);
        check(whole.read(samples.data(), length) == length, "equivalence: the recording as a vector");
        BurstModel a(limit, true), b(limit, true);
        const auto heard = hear(a, streamed.source());
        const auto reference = b.words(samples, Language::detect);
        bool same = heard.words.size() == reference.size() && heard.result.pieces == b.timing().chunks;
        for (size_t i = 0; same && i < reference.size(); ++i)
            same = heard.words[i].start_sample == reference[i].start_sample && heard.words[i].end_sample == reference[i].end_sample;
        check(same && !reference.empty(), "equivalence: streaming cuts the pieces words() cuts");
        // A source that hands out a few samples at a time changes nothing.
        Recording trickle(length);
        BurstModel c(limit, true);
        const auto slow = hear(c, [&](float *dst, size_t max) { return trickle.read(dst, std::min<size_t>(max, 777)); });
        check(slow.ends == heard.ends && slow.words.size() == heard.words.size(), "equivalence: the size of the reads does not matter");
    }

    {
        // A 30 s window (the MLX backend): fewer, longer pieces, the same words.
        Recording recording(10 * 60 * sample_rate);
        BurstModel model(max_piece_samples, true);
        const auto heard = hear(model, recording.source());
        check(model.longest <= max_piece_samples && model.longest > limit && heard.words.size() == recording.starts().size(),
              "30 s window: pieces up to the window of the backend");
        check(heard.result.peak_buffered <= max_piece_samples + Transcriber::piece_lookahead + sample_rate, "30 s window: bounded");
    }

    {
        // Words a backend gives no timestamp are spread over their piece, in order.
        Recording recording(60 * sample_rate);
        BurstModel model(limit, false);
        const auto heard = hear(model, recording.source());
        bool ordered = heard.words.size() == recording.starts().size();
        size_t piece = 0, before = 0;
        for (const auto &w : heard.words) {
            while (piece < heard.ends.size() && heard.ends[piece] < w.end_sample)
                ++piece;
            ordered = ordered && piece < heard.ends.size() && w.start_sample >= before && w.start_sample < w.end_sample &&
                      w.start_sample >= (piece ? heard.ends[piece - 1] : 0);
            before = w.end_sample;
        }
        check(ordered, "untimed: every word lies in its piece, after the word before it");
    }

    {
        // Silence costs no model pass; an empty recording is no piece at all.
        BurstModel model(limit, true);
        size_t left = 60 * sample_rate;
        const auto silent = hear(model, [&](float *dst, size_t max) {
            const size_t n = std::min(max, left);
            std::fill(dst, dst + n, 0.f);
            left -= n;
            return n;
        });
        check(model.calls == 0 && silent.result.pieces > 0 && silent.result.silent_pieces == silent.result.pieces &&
                      silent.words.empty() && silent.result.samples == 60 * sample_rate,
              "silence: read to its end without the model");
        const auto empty = hear(model, [](float *, size_t) { return size_t(0); });
        check(empty.result.pieces == 0 && empty.result.samples == 0 && empty.ends.empty(), "empty: no piece");
    }

    {
        // What a decoder hands over is made audio before the model sees it.
        Recording recording(20 * sample_rate);
        BurstModel model(limit, true);
        size_t at = 0;
        const auto heard = hear(model, [&](float *dst, size_t max) {
            const size_t n = recording.read(dst, max);
            for (size_t i = 0; i < n; ++i, ++at)
                if (at % 1000 == 0)
                    dst[i] = at % 3000 == 0 ? std::numeric_limits<float>::quiet_NaN()
                                            : at % 2000 == 0 ? std::numeric_limits<float>::infinity() : -7.f;
            return n;
        });
        check(model.finite && model.calls > 0 && heard.result.samples == 20 * sample_rate, "sanitized: no NaN, nothing past 1");
    }

    {
        // Abrupt zero-lead-in recording starting right at sample 0: gets 80 ms silent pre-roll without overflowing
        // `limit` and shifts returned timestamps back to [0, burst_len].
        const size_t total = limit + 2 * sample_rate;
        size_t pos = 0;
        BurstModel model(limit, true);
        const auto heard = hear(model, [&](float *dst, size_t max) {
            const size_t n = std::min(max, total - pos);
            for (size_t i = 0; i < n; ++i, ++pos) {
                dst[i] = (pos < burst_len)
                             ? 0.2f * std::sin(2.f * 3.1415926f * 440.f * float(pos) / float(sample_rate))
                             : 0.f;
            }
            return n;
        });
        check(model.longest <= limit, "abrupt onset: padded first piece stays within encoder window limit");
        check(heard.words.size() == 1 && heard.words[0].start_sample < 16 &&
                  heard.words[0].end_sample <= burst_len && heard.words[0].end_sample + 16 > burst_len,
              "abrupt onset: word timestamp shifted back accurately to sample 0");
    }

    {
        // Dense multi-piece speech with tight 40 ms inter-word gaps across >2.5x the 8.8 s ANE window: every cut
        // lands <= 20 ms from adjacent speech, and every burst including the final piece survives in exact order.
        constexpr size_t gap_40ms = sample_rate * 40 / 1000;
        constexpr size_t stride = burst_len + gap_40ms;
        constexpr size_t n_bursts = 42; // 42 * 0.54 s = 22.68 s -> 3 ANE pieces
        const size_t total = n_bursts * stride;
        size_t pos = 0;
        BurstModel streamed_model(limit, true), whole_model(limit, true);
        std::vector<float> all_samples(total, 0.f);
        for (size_t b = 0; b < n_bursts; ++b)
            for (size_t i = 0; i < burst_len; ++i)
                all_samples[b * stride + i] =
                    0.2f * std::sin(2.f * 3.1415926f * 440.f * float(i) / float(sample_rate));
        const auto heard = hear(streamed_model, [&](float *dst, size_t max) {
            const size_t n = std::min(max, total - pos);
            std::copy_n(all_samples.data() + pos, n, dst);
            pos += n;
            return n;
        });
        const auto whole_words = whole_model.words(all_samples, Language::detect);
        check(heard.result.pieces >= 3 && heard.words.size() == n_bursts && whole_words.size() == n_bursts,
              "tight 40 ms multi-piece: all 42 bursts survive across 3 ANE pieces");
        bool exact = heard.words.size() == n_bursts;
        for (size_t b = 0; exact && b < n_bursts; ++b) {
            const size_t want_s = b * stride, want_e = want_s + burst_len;
            exact = heard.words[b].start_sample >= want_s && heard.words[b].start_sample < want_s + 16 &&
                    heard.words[b].end_sample <= want_e && heard.words[b].end_sample + 16 > want_e &&
                    whole_words[b].start_sample == heard.words[b].start_sample &&
                    whole_words[b].end_sample == heard.words[b].end_sample;
        }
        check(exact, "tight 40 ms multi-piece: timestamps match streamed and whole-clip paths");
    }

    {
        // 35 s of speech without a pause, four encoder windows and more: every cut runs through a word, so the
        // pieces overlap by a second and what both heard is merged. Every word once, in order, at its place.
        std::vector<float> samples(spoken * word_len);
        for (size_t i = 0; i < samples.size(); ++i)
            samples[i] = spoken_sample(i);
        std::string expected;
        for (size_t k = 0; k < spoken; ++k)
            expected += (k ? " " : "") + word_name(k);

        ContinuousSpeechBoundaryModel whole(limit);
        const auto reference = whole.words(samples, Language::detect);
        const Damage in_words = damage(reference);
        std::fprintf(stderr, "continuous words(): %zu words in %zu pieces, %zu frag, %zu doubled, %zu missing, %zu misplaced\n",
                     reference.size(), whole.timing().chunks, in_words.frags, in_words.doubled, in_words.missing,
                     in_words.misplaced);
        check(whole.timing().chunks >= 4 && whole.longest <= limit, "continuous: four encoder windows or more");
        check(in_words.frags == 0, "continuous words(): no word corrupted at a cut");
        check(in_words.doubled == 0, "continuous words(): no word twice");
        check(in_words.missing == 0 && in_words.misplaced == 0 && reference.size() == spoken,
              "continuous words(): every word once, in order, at its place");
        check(whole(samples, Language::detect) == expected, "continuous operator(): every word once, in order");
        check(whole(samples, Language::detect) == join_words(whole.words(samples, Language::detect)),
              "continuous: operator() is the words of words()");

        for (const size_t most_read : {size_t(sample_rate), size_t(777)}) {
            ContinuousSpeechBoundaryModel model(limit);
            size_t at = 0;
            const auto heard = hear(model, [&](float *dst, size_t max) {
                const size_t n = std::min({max, most_read, samples.size() - at});
                std::copy_n(samples.begin() + std::ptrdiff_t(at), n, dst);
                at += n;
                return n;
            });
            const Damage streamed = damage(heard.words);
            std::fprintf(stderr, "continuous transcribe_long(%zu): %zu words in %zu pieces, %zu merges, %zu frag, %zu doubled, %zu missing\n",
                         most_read, heard.words.size(), heard.result.pieces, heard.result.overlap_merges, streamed.frags,
                         streamed.doubled, streamed.missing);
            check(heard.result.samples == samples.size() && heard.ends.back() == samples.size(),
                  "continuous streamed: the whole recording is read");
            check(heard.result.overlap_merges >= 3 && heard.result.overlap_merges + 1 == heard.result.pieces,
                  "continuous streamed: every seam is an overlap that was merged");
            check(streamed.frags == 0 && streamed.doubled == 0, "continuous streamed: no word corrupted or twice");
            check(streamed.none() && heard.words.size() == spoken, "continuous streamed: every word once, in order, at its place");
            check(same_words(heard.words, reference), "continuous streamed: the words of words()");
            check(heard.result.peak_buffered <= most_held && model.longest <= limit, "continuous streamed: bounded");
            bool final_words = true; // no word is handed over before the sample it is final up to
            for (size_t i = 0, w = 0; i < heard.ends.size(); ++i)
                for (; w < heard.words.size() && heard.words[w].end_sample <= heard.ends[i]; ++w)
                    final_words = final_words && (i == 0 || heard.words[w].end_sample > heard.ends[i - 1]);
            check(final_words, "continuous streamed: words come with the piece that makes them final");
        }

        // Speech with pauses is cut in them: no overlap, no extra pass.
        Recording pauses(2 * 3600 * sample_rate);
        BurstModel bursts(limit, true);
        const auto clean = hear(bursts, pauses.source());
        check(clean.result.overlap_merges == 0 && clean.words.size() == pauses.starts().size(),
              "pauses: a cut in silence needs no overlap");
    }

    {
        // merge_overlap_words(): one second both pieces heard, the seam in its middle at sample 8000.
        const auto texts = [](const std::vector<Word> &words) { return join_words(words); };
        // The earlier piece mangles its last word, the later one its first; "the" is said twice within 640 ms.
        std::vector<Word> a = {{"so", 0, 2000, 0.9f, 0.5f}, {"the", 2500, 4500, 0.6f, 0.9f}, {"cat,", 5000, 7600, 0.7f, 0.2f},
                               {"the", 8400, 10000, 0.8f, 0.8f}, {"ma", 11000, 16000, 0.3f, 0.1f}};
        const std::vector<Word> b = {{"oh", 0, 2200, 0.2f, 0.1f}, {"The", 2600, 4400, 0.9f, 0.3f}, {"cat", 5100, 7700, 0.9f, 0.9f},
                                     {"the", 8500, 10100, 0.9f, 0.7f}, {"mat", 11000, 15000, 0.9f, 0.9f}, {"sat", 15500, 19000, 0.9f, 0.9f}};
        merge_overlap_words(a, b, 0, 16000);
        check(texts(a) == "so the cat, the mat sat", "merge: each side of the seam from the piece that heard it whole");
        check(a.size() == 6 && a[1].confidence == 0.9f && a[1].margin == 0.9f && a[2].start_sample == 5000 &&
                  a[3].start_sample == 8500 && a[3].confidence == 0.9f && a[3].margin == 0.8f,
              "merge: an anchor has the place of its piece and the higher confidence and margin of the two");
        // The same word a frame apart across the seam is one word, not none and not two.
        std::vector<Word> jitter = {{"seam", 6900, 9000, 0.9f, 0.9f}};
        merge_overlap_words(jitter, {{"seam", 7100, 9200, 0.9f, 0.9f}}, 0, 16000);
        check(jitter.size() == 1 && jitter[0].start_sample == 6900, "merge: a word on the seam is kept once");
        // A piece that starts inside speech places its first words late: the same words, once. (Timestamps of the
        // ANE model on a seam of 22 s of synthesized speech.)
        std::vector<Word> lagging = {{"bridge", 78080, 81920, 0.9f, 0.9f}, {"where", 83200, 85760, 0.9f, 0.9f}, {"seven", 85760, 88320, 0.9f, 0.9f}};
        merge_overlap_words(lagging, {{"Where", 88907, 91467, 0.7f, 0.9f}, {"seven", 91467, 95307, 0.9f, 0.9f}, {"small", 95307, 100427, 0.9f, 0.9f}},
                            78667, 94667);
        check(texts(lagging) == "bridge where seven small", "merge: words the later piece places late are the same words");
        // Two hearings apart from each other, each at the edge of its own piece, are no anchor and no word.
        std::vector<Word> edges = {{"x", 1000, 3000, 0.9f, 0.9f}, {"frag", 9000, 12000, 0.9f, 0.9f}};
        merge_overlap_words(edges, {{"frag", 2000, 6000, 0.9f, 0.9f}, {"y", 9000, 13000, 0.9f, 0.9f}}, 0, 16000);
        check(texts(edges) == "x y", "merge: fragments at the two edges do not anchor each other");
        // Words that do not match are no anchors: a repeated word more than 640 ms away stays two.
        std::vector<Word> twice = {{"no", 1000, 3000, 0.9f, 0.9f}};
        merge_overlap_words(twice, {{"no", 12000, 14000, 0.9f, 0.9f}}, 0, 16000);
        check(texts(twice) == "no no", "merge: the same word said twice is kept twice");
        // Whatever the pieces claim, the merged words do not go back in time.
        std::vector<Word> crossed = {{"late", 7000, 9000, 0.9f, 0.9f}};
        merge_overlap_words(crossed, {{"early", 3000, 14000, 0.9f, 0.9f}}, 0, 16000);
        check(crossed.size() == 2 && crossed[1].start_sample == 7000 && crossed[1].end_sample == 14000,
              "merge: start samples never decrease");
        // Where one piece heard nothing, the other is believed past the seam as well.
        std::vector<Word> alone = {{"left", 5000, 7000, 0.9f, 0.9f}, {"over", 9000, 12000, 0.9f, 0.9f}};
        merge_overlap_words(alone, {}, 0, 16000);
        check(texts(alone) == "left over", "merge: the later piece heard nothing, the earlier one keeps its words");
        merge_overlap_words(alone, {{"words", 13000, 15000, 0.9f, 0.9f}}, 0, 16000);
        check(texts(alone) == "left over words", "merge: a word before the first word of the later piece is kept");
        std::vector<Word> mute;
        merge_overlap_words(mute, {{"early", 1000, 3000, 0.9f, 0.9f}, {"on", 9000, 11000, 0.9f, 0.9f}}, 0, 16000);
        check(texts(mute) == "early on", "merge: the earlier piece heard nothing, the later one keeps its words");
        std::vector<Word> none;
        merge_overlap_words(none, {}, 0, 16000);
        check(none.empty(), "merge: nothing heard twice is nothing");

        // cut_needs_overlap(): keep overlap across brief stop closures (100 ms) and breaths (300 ms);
        // skip overlap only for the last piece, a short piece, or a >= 600 ms inter-utterance pause.
        std::vector<float> tone(6 * sample_rate);
        for (size_t i = 0; i < tone.size(); ++i)
            tone[i] = 0.2f * std::sin(2.f * 3.1415926f * 440.f * float(i) / float(sample_rate));
        const size_t cut = 4 * sample_rate, overlap = Transcriber::piece_overlap;
        check(cut_needs_overlap(tone.data(), tone.size(), cut, overlap), "overlap: a cut through speech");
        check(!cut_needs_overlap(tone.data(), cut, cut, overlap), "overlap: not after the last piece");
        check(!cut_needs_overlap(tone.data(), tone.size(), 2 * overlap, overlap), "overlap: not for a piece of two overlaps");
        std::fill(tone.begin() + std::ptrdiff_t(cut - sample_rate / 20), tone.begin() + std::ptrdiff_t(cut + sample_rate / 20), 0.f);
        check(cut_needs_overlap(tone.data(), tone.size(), cut, overlap), "overlap: keeps overlap across 100 ms stop closure");
        std::fill(tone.begin() + std::ptrdiff_t(cut - sample_rate * 15 / 100), tone.begin() + std::ptrdiff_t(cut + sample_rate * 15 / 100), 0.f);
        check(cut_needs_overlap(tone.data(), tone.size(), cut, overlap), "overlap: keeps overlap across 300 ms mid-sentence breath");
        std::fill(tone.begin() + std::ptrdiff_t(cut - sample_rate * 325 / 1000), tone.begin() + std::ptrdiff_t(cut + sample_rate * 325 / 1000), 0.f);
        check(!cut_needs_overlap(tone.data(), tone.size(), cut, overlap), "overlap: not in a >=600 ms inter-utterance pause");

        // Steady -48 dBFS room hiss (> -60 dBFS speech_gate_rms, > 20 dB below -14 dBFS speech) is an ambient pause:
        // trailing_silence() recognizes it relative to the preceding speech so cut_needs_overlap() skips overlap
        // once the pause reaches >= 600 ms.
        std::vector<float> room_speech(6 * sample_rate);
        uint32_t lcg = 1234567u;
        for (size_t i = 0; i < room_speech.size(); ++i) {
            lcg = lcg * 1664525u + 1013904223u;
            const float hiss = 0.004f * (float(int32_t(lcg >> 8) - 8388608) / 8388608.f);
            const bool in_pause = i >= cut - sample_rate * 325 / 1000 && i < cut + sample_rate * 325 / 1000;
            room_speech[i] = in_pause ? hiss : hiss + 0.2f * std::sin(2.f * 3.1415926f * 440.f * float(i) / float(sample_rate));
        }
        check(!cut_needs_overlap(room_speech.data(), room_speech.size(), cut, overlap),
              "overlap: steady room-floor >=600 ms pause 20 dB below speech needs no overlap");

        // stitch_piece(): unmatched Piece-A tail word with non-empty onset-anchored head echoing into words[tail_begin]
        // within 120 ms is deduplicated; genuine disjoint repeated word ("had had") is preserved.
        {
            Seam s;
            std::vector<Word> pa{{"keep", 104000, 105000, 0.95f, 0.90f}, {"track", 105000, 118500, 0.95f, 0.90f}};
            stitch_piece(s, pa, 120000, /*overlaps_next=*/true, /*has_model_timestamps=*/true);
            std::vector<Word> pb{{"keep", 104000, 120000, 0.95f, 0.90f},
                                 {"track", 120000, 124000, 0.95f, 0.90f},
                                 {"of", 124000, 128000, 0.95f, 0.90f}};
            stitch_piece(s, pb, 140000, /*overlaps_next=*/false, /*has_model_timestamps=*/true);
            check(texts(pb) == "keep track of",
                  "stitch_piece: unmatched tail echo with non-empty onset-anchored head is deduplicated");
        }
        {
            Seam s;
            std::vector<Word> pa{{"she", 104000, 105000, 0.95f, 0.90f}, {"had", 105000, 118500, 0.95f, 0.90f}};
            stitch_piece(s, pa, 120000, /*overlaps_next=*/true, /*has_model_timestamps=*/true);
            std::vector<Word> pb{{"she", 104000, 123000, 0.95f, 0.90f},
                                 {"had", 123000, 127000, 0.95f, 0.90f},
                                 {"time", 127000, 132000, 0.95f, 0.90f}};
            stitch_piece(s, pb, 140000, /*overlaps_next=*/false, /*has_model_timestamps=*/true);
            check(texts(pb) == "she had had time",
                  "stitch_piece: genuine repeated word beyond 120 ms echo window is preserved");
        }

        // stitch_piece(): when the overlapping next piece produces zero words, pending words must survive.
        {
            Seam s;
            s.pending = {{"keep", 10000, 13000, 0.9f}, {"me", 13200, 15500, 0.9f}};
            s.overlap_end = 16000;
            std::vector<Word> empty_piece;
            const bool merged = stitch_piece(s, empty_piece, 24000, false);
            check(!merged && texts(empty_piece) == "keep me",
                  "stitch_piece: empty overlapping piece preserves pending words");
        }

        // merge_overlap_words(): mid-seam fallback when an unmatched disagreement straddles `seam` (A mid > seam,
        // B mid <= seam) emits the hearing closer to seam instead of dropping both.
        {
            std::vector<Word> mid_a = {{"cat", 1000, 4000, 0.9f}, {"dogs", 6500, 10200, 0.8f}, {"bird", 11000, 14000, 0.9f}};
            const std::vector<Word> mid_b = {{"cat", 1000, 4000, 0.9f}, {"dog", 5800, 9600, 0.9f}, {"bird", 11000, 14000, 0.9f}};
            merge_overlap_words(mid_a, mid_b, 0, 16000);
            check(texts(mid_a) == "cat dog bird",
                  "merge: mid-seam unmatched disagreement keeps closer-to-seam B hearing instead of dropping both");

            std::vector<Word> mid_a2 = {{"cat", 1000, 4000, 0.9f}, {"dogs", 6400, 9800, 0.9f}, {"bird", 11000, 14000, 0.9f}};
            const std::vector<Word> mid_b2 = {{"cat", 1000, 4000, 0.9f}, {"dog", 5000, 9000, 0.8f}, {"bird", 11000, 14000, 0.9f}};
            merge_overlap_words(mid_a2, mid_b2, 0, 16000);
            check(texts(mid_a2) == "cat dogs bird",
                  "merge: mid-seam unmatched disagreement keeps closer-to-seam A hearing instead of dropping both");
        }

        // Cohere pause-stretched overlap seam (replays clause_pauses_breaths/pause_1):
        // Piece A ends with "buffers." [5.84-6.24 s] (mid 6.04 s, spurious chunk-end period); Piece B starts with
        // "buffers" [5.97-7.41 s] (mid 6.69 s, end stretched across pause to "and" at 7.41 s).
        // |mid_b - mid_a| = 650 ms > 640 ms max_drift, yet spans overlap on [5.97, 6.24] with |start_diff| = 130 ms.
        // merge_overlap_words() must anchor them as ONE word and prefer the interior hearing without the cut-end '.'.
        std::vector<Word> pause_a = {
            {"ring", 85000, 93440, 0.95f, 0.90f},
            {"buffers.", 93440, 99840, 0.95f, 0.90f},
        };
        const std::vector<Word> pause_b = {
            {"buffers", 95520, 118560, 0.95f, 0.90f},
            {"and", 118560, 123680, 0.95f, 0.90f},
            {"queues.", 123680, 130000, 0.95f, 0.90f},
        };
        merge_overlap_words(pause_a, pause_b, 92000, 108000);
        check(texts(pause_a) == "ring buffers and queues.",
              "merge: pause-stretched overlapping seam merges once and drops chunk-end spurious period");

        // Chunk-start spurious capitalization: Piece B starts mid-sentence with "Buffers" while Piece A heard it
        // cleanly in the interior as lowercase "buffers" -> keeps lowercase "buffers".
        std::vector<Word> cap_a = {
            {"ring", 85000, 93440, 0.95f, 0.90f},
            {"buffers", 93440, 101000, 0.95f, 0.90f},
            {"and", 101000, 106000, 0.95f, 0.90f},
        };
        const std::vector<Word> cap_b = {
            {"Buffers", 93600, 101200, 0.95f, 0.90f},
            {"and", 101200, 106200, 0.95f, 0.90f},
            {"queues.", 106200, 114000, 0.95f, 0.90f},
        };
        merge_overlap_words(cap_a, cap_b, 90000, 106000);
        check(texts(cap_a) == "ring buffers and queues.",
              "merge: interior lowercase hearing wins over chunk-start spurious capitalization");

        // Chunk-cut period when match_11 is at j == 0 with chunk-start capitalization on head_b[0] ("across." / "Across"):
        std::vector<Word> j0_a = {
            {"inconsistencies", 90000, 101000, 0.95f, 0.90f},
            {"across.", 101000, 107000, 0.95f, 0.90f},
        };
        const std::vector<Word> j0_b = {
            {"Across", 101200, 107200, 0.95f, 0.90f},
            {"distributed", 107200, 115000, 0.95f, 0.90f},
        };
        merge_overlap_words(j0_a, j0_b, 100000, 116000);
        check(texts(j0_a) == "inconsistencies across distributed",
              "merge: strips chunk-end period when matched j==0 word only capitalized at chunk B start");

        // Unmatched seam edge: tail_a ends with "across." (before seam), head_b continues lowercase "distributed"
        // (and continuous "track." -> "Of" within 400 ms), while real '?' and pause-separated '.' stay intact.
        {
            Seam s;
            std::vector<Word> sa{{"across.", 104000, 107500, 0.95f, 0.90f}};
            stitch_piece(s, sa, 120000, /*overlaps_next=*/true, /*has_model_timestamps=*/true);
            std::vector<Word> sb{{"distributed", 113200, 125000, 0.95f, 0.90f}};
            stitch_piece(s, sb, 140000, /*overlaps_next=*/false, /*has_model_timestamps=*/true);
            check(texts(sb) == "across distributed",
                  "stitch: strips unmatched chunk-cut period before lowercase continuation in chunk B");
        }
        {
            Seam s;
            std::vector<Word> sa{{"track.", 104000, 108000, 0.95f, 0.90f}};
            stitch_piece(s, sa, 120000, /*overlaps_next=*/true, /*has_model_timestamps=*/true);
            std::vector<Word> sb{{"Of", 110000, 114000, 0.95f, 0.90f}};
            stitch_piece(s, sb, 140000, /*overlaps_next=*/false, /*has_model_timestamps=*/true);
            check(texts(sb) == "track Of",
                  "stitch: strips unmatched chunk-cut period across continuous <=400ms speech seam");
        }
        {
            Seam s;
            std::vector<Word> sa{{"done?", 104000, 108000, 0.95f, 0.90f}};
            stitch_piece(s, sa, 120000, /*overlaps_next=*/true, /*has_model_timestamps=*/true);
            std::vector<Word> sb{{"Next", 110000, 114000, 0.95f, 0.90f}};
            stitch_piece(s, sb, 140000, /*overlaps_next=*/false, /*has_model_timestamps=*/true);
            check(texts(sb) == "done? Next",
                  "stitch: preserves genuine '?' across continuous overlap seam");
        }
        {
            Seam s;
            std::vector<Word> sa{{"end.", 104000, 108000, 0.95f, 0.90f}};
            stitch_piece(s, sa, 120000, /*overlaps_next=*/true, /*has_model_timestamps=*/true);
            std::vector<Word> sb{{"Next", 118000, 122000, 0.95f, 0.90f}};
            stitch_piece(s, sb, 140000, /*overlaps_next=*/false, /*has_model_timestamps=*/true);
            check(texts(sb) == "end. Next",
                  "stitch: preserves genuine '.' across >=400ms pause seam");
        }
        // Proper noun / capitalized interior match ('Plata.' vs 'Plata,' before lowercase 'une'): reproduces 001219_fr.
        {
            std::vector<Word> pn_a = {
                {"à", 119040, 121600, 0.61f, 0.50f},
                {"La", 121600, 122240, 0.99f, 0.90f},
                {"Plata.", 121600, 128000, 0.99f, 0.90f},
            };
            const std::vector<Word> pn_b = {
                {"à", 117974, 123094, 0.67f, 0.50f},
                {"La", 123094, 124374, 0.99f, 0.90f},
                {"Plata,", 124374, 134614, 0.99f, 0.90f},
                {"une", 134614, 135894, 0.99f, 0.90f},
            };
            merge_overlap_words(pn_a, pn_b, 117974, 133974);
            check(texts(pn_a) == "à La Plata, une",
                  "merge: replaces capitalized chunk-end period with interior comma hearing before lowercase continuation");
        }
        // Non-overlapping pause seam ('spiagge.' + 'che'): reproduces 002070_it.
        {
            Word prev{"spiagge.", 84480, 92160, 0.99f, 0.90f};
            Word next{"che", 100374, 106774, 0.64f, 0.50f};
            strip_synthetic_period_before_lower(prev, next);
            check(prev.text == "spiagge",
                  "seam: strips synthetic boundary period before lowercase word even across non-overlapping pause");
            Word real_end{"werken.", 71680, 76800, 0.99f, 0.90f};
            Word next_upper{"Terwijl", 77867, 89387, 0.99f, 0.90f};
            strip_synthetic_period_before_lower(real_end, next_upper);
            check(real_end.text == "werken.",
                  "seam: preserves boundary period before uppercase word across non-overlapping pause");
        }
    }

    {
        // place_untimed() and transcribe_long() repair frame-0 collapsed prefix timestamps ([0, 640] on multiple
        // leading words) proportionally across [0, next.start_sample] while leaving valid timestamps untouched.
        std::vector<Word> collapsed{
            {"I", 0, 640, 0.9f},
            {"have", 0, 640, 0.9f},
            {"been", 0, 640, 0.9f},
            {"using", 24000, 32000, 0.95f},
        };
        place_untimed(collapsed, 3 * sample_rate);
        check(collapsed[0].end_sample > 640 && collapsed[0].end_sample <= collapsed[1].start_sample &&
                  collapsed[1].end_sample <= collapsed[2].start_sample && collapsed[2].end_sample == 24000 &&
                  collapsed[3].start_sample == 24000 && collapsed[3].end_sample == 32000,
              "collapsed prefix: place_untimed() spreads [0, 640] prefix across [0, next.start_sample]");

        // Full frame-0 collapse (every word starts at 0, no later non-zero anchor): place_untimed() must NOT stretch
        // words across [0, size] (which includes trailing silence/room noise and LiveStream's 240 ms zero-pad).
        std::vector<Word> full_collapsed{
            {"Okay,", 0, 640, 0.95f},
            {"done.", 0, 1600, 0.95f},
        };
        place_untimed(full_collapsed, 6 * sample_rate);
        check(full_collapsed[0].start_sample == 0 && full_collapsed[0].end_sample == 640 &&
                  full_collapsed[1].start_sample == 0 && full_collapsed[1].end_sample == 1600,
              "full collapse: place_untimed() preserves collapse marker instead of stretching end_sample to size");

        class CollapsedModel final : public Transcriber {
          public:
            const char *encoder_device() const override { return "test"; }

          protected:
            size_t max_chunk_samples() const override { return 8 * sample_rate; }
            std::string transcribe(const float *, size_t, Language) override { return {}; }
            std::vector<Word> transcribe_words(const float *, size_t, Language) override {
                return {{"I", 0, 640, 0.9f},
                        {"have", 0, 640, 0.9f},
                        {"been", 0, 640, 0.9f},
                        {"using", 24000, 32000, 0.95f}};
            }
        };
        std::vector<float> clip(3 * sample_rate, 0.f);
        for (size_t i = sample_rate / 4; i < sample_rate * 2; ++i)
            clip[i] = 0.15f * std::sin(2.f * 3.1415926f * 440.f * float(i) / float(sample_rate));
        size_t pos = 0;
        CollapsedModel model;
        const auto heard = hear(model, [&](float *dst, size_t max) {
            const size_t n = std::min(max, clip.size() - pos);
            std::copy_n(clip.data() + pos, n, dst);
            pos += n;
            return n;
        });
        const auto &words = heard.words;
        check(words.size() == 4 && words[0].end_sample > 640 && words[0].end_sample <= words[1].start_sample &&
                  words[1].end_sample <= words[2].start_sample && words[2].end_sample == 24000 &&
                  words[3].start_sample == 24000 && words[3].end_sample == 32000,
              "collapsed prefix: transcribe_long() spreads [0, 640] prefix across [0, next.start_sample]");
        // Flow 4: Transcriber::words() shares canonical finalize_piece_timestamps() with transcribe_long().
        const auto batch_collapsed = model.words(clip, Language::detect);
        check(same_words(batch_collapsed, words),
              "timestamp parity: Transcriber::words() matches transcribe_long() on collapsed prefix");

        // Untimed single/multi-piece and overshooting timestamps also match identically between batch and streaming.
        {
            BurstModel untimed_stream(limit, false), untimed_batch(limit, false);
            size_t upos = 0;
            const auto u_streamed = hear(untimed_stream, [&](float *dst, size_t max) {
                const size_t n = std::min(max, clip.size() - upos);
                std::copy_n(clip.data() + upos, n, dst);
                upos += n;
                return n;
            });
            const auto u_batch = untimed_batch.words(clip, Language::detect);
            check(!u_batch.empty() && same_words(u_batch, u_streamed.words),
                  "timestamp parity: untimed Transcriber::words() matches transcribe_long()");

            class OvershootModel final : public Transcriber {
              public:
                const char *encoder_device() const override { return "test"; }

              protected:
                size_t max_chunk_samples() const override { return 8 * sample_rate; }
                std::string transcribe(const float *, size_t, Language) override { return {}; }
                std::vector<Word> transcribe_words(const float *, size_t n, Language) override {
                    return {{"edge", n + 5000, n + 9000, 0.9f}};
                }
            };
            OvershootModel ov;
            size_t opos = 0;
            const auto ov_streamed = hear(ov, [&](float *dst, size_t max) {
                const size_t n = std::min(max, clip.size() - opos);
                std::copy_n(clip.data() + opos, n, dst);
                opos += n;
                return n;
            });
            const auto ov_batch = ov.words(clip, Language::detect);
            check(ov_batch.size() == 1 && ov_batch[0].end_sample == clip.size() &&
                      ov_batch[0].start_sample == clip.size() && same_words(ov_batch, ov_streamed.words),
                  "timestamp parity: overshooting timestamps clamp identically in words() and transcribe_long()");
        }
        // P1.5 T7: Lexicographic LCS breaks cardinality ties by minimizing timestamp disagreement so repeated words at
        // the overlap seam ("that that is") are never deleted.
        {
            const Word t{"that", 8500, 11600, 0.9f, 0.9f};
            const Word z{"is", 11600, 15500, 0.9f, 0.9f};
            std::vector<Word> rep_a{{"that", 3200, 6400, 0.9f, 0.9f}, t, z};
            merge_overlap_words(rep_a, {t, z}, 0, 16000);
            check(join_words(rep_a) == "that that is", "P1.5 T7: repeated word at seam is preserved by timestamp tie-break");
        }

        // P1.6 T8a/T8b: Bounded (2,1)/(1,2) compound transitions merge split/compound equivalents once ("Datenschutz")
        // instead of emitting "Daten Datenschutz" or "schutz", and competing overlapping words emit one realization.
        {
            std::vector<Word> split_a{{"Daten", 3000, 7500, 0.9f, 0.9f}, {"schutz", 7500, 14000, 0.9f, 0.9f}};
            const std::vector<Word> comp_b{{"Datenschutz", 3200, 14000, 0.9f, 0.9f}};
            merge_overlap_words(split_a, comp_b, 0, 16000);
            check(join_words(split_a) == "Datenschutz", "P1.6 T8a: split-to-compound emits one compound token");

            std::vector<Word> comp_a{{"Datenschutz", 3200, 14000, 0.9f, 0.9f}};
            const std::vector<Word> split_b{{"Daten", 3000, 7500, 0.9f, 0.9f}, {"schutz", 7500, 14000, 0.9f, 0.9f}};
            merge_overlap_words(comp_a, split_b, 0, 16000);
            check(join_words(comp_a) == "Datenschutz", "P1.6 T8b: compound-to-split emits one compound token");

            std::vector<Word> rival_a{{"cat", 5000, 8000, 0.9f, 0.9f}};
            const std::vector<Word> rival_b{{"cap", 5500, 10600, 0.9f, 0.9f}};
            merge_overlap_words(rival_a, rival_b, 0, 16000);
            check(rival_a.size() == 1 && (rival_a[0].text == "cat" || rival_a[0].text == "cap"),
                  "P1.6: competing overlapping realizations emit one coherent word, never 'cat cap'");
        }

        // P2.1 T11: place_untimed() preserves valid word anchors and interpolates only missing runs with Unicode
        // scalar weights instead of UTF-8 byte lengths.
        {
            std::vector<Word> mixed{{"a", 1200, 3200, 0.9f}, {"b", 0, 0, 0.9f}, {"c", 12000, 16000, 0.9f}};
            place_untimed(mixed, 16000);
            check(mixed[0].start_sample == 1200 && mixed[0].end_sample == 3200 &&
                      mixed[1].start_sample == 3200 && mixed[1].end_sample == 12000 &&
                      mixed[2].start_sample == 12000 && mixed[2].end_sample == 16000,
                  "P2.1 T11: place_untimed preserves valid anchors and fills missing interval");

            // Two missing words of equal scalar count (2 ASCII vs 2 multi-byte scalars) must receive equal duration.
            std::vector<Word> scalars{{"ab", 0, 0, 0.9f}, {"\xC3\xA9\xC3\xA9", 0, 0, 0.9f}};
            place_untimed(scalars, 10000);
            check(scalars[0].start_sample == 0 && scalars[0].end_sample == 5000 &&
                      scalars[1].start_sample == 5000 && scalars[1].end_sample == 10000,
                  "P2.1: missing timestamp interpolation weights by Unicode scalars, not UTF-8 bytes");
        }
    }

    {
        // Heterogeneous 2-stage lookahead pipeline (mirroring CohereCoreML::transcribe_piece_stream): holds 1 encoded
        // speech piece in flight while pulling and encoding the next speech piece, flushing cleanly across silent
        // gaps and EOF without increasing peak_buffered beyond most_held.
        class PipelinedBurstModel final : public Transcriber {
            size_t limit_;

          public:
            size_t overlapped_pairs = 0;
            size_t encoded_pieces = 0;

            explicit PipelinedBurstModel(size_t limit) : limit_(limit) {}
            const char *encoder_device() const override { return "test-ane"; }

          protected:
            size_t max_chunk_samples() const override { return limit_; }
            std::string transcribe(const float *, size_t, Language) override { return {}; }
            std::vector<Word> transcribe_words(const float *samples, size_t n, Language) override {
                std::vector<Word> words;
                constexpr size_t gap = sample_rate / 100;
                size_t first = n, last = 0;
                for (size_t i = 0; i <= n; ++i) {
                    const bool loud = i < n && std::fabs(samples[i]) >= quiet;
                    if (loud) {
                        first = std::min(first, i);
                        last = i;
                    } else if (first < n && (i == n || i - last > gap)) {
                        words.push_back({"word", first, last + 1, 0.9f});
                        first = n;
                    }
                }
                return words;
            }
            void transcribe_piece_stream(const PullStreamPiece &pull_piece, Language lang,
                                         const EmitStreamPiece &emit_piece) override {
                struct Pending {
                    std::vector<Word> encoded_words;
                    Timing tm{};
                };
                std::optional<Pending> curr;
                const auto flush = [&]() {
                    if (!curr.has_value())
                        return;
                    emit_piece(std::move(curr->encoded_words), curr->tm, false);
                    curr.reset();
                };
                for (;;) {
                    bool silent = false;
                    std::vector<Word> next_words;
                    const bool has_next = pull_piece([&](const StreamPieceView &piece) {
                        silent = piece.silent;
                        if (!silent) {
                            ++encoded_pieces;
                            next_words = transcribe_words(piece.samples, piece.size, lang);
                        }
                    });
                    if (!has_next) {
                        flush();
                        break;
                    }
                    if (silent) {
                        flush();
                        emit_piece({}, Timing{}, true);
                        continue;
                    }
                    Timing next_tm{0.25, 1.0, 0.5, 1};
                    if (!curr.has_value()) {
                        curr = Pending{std::move(next_words), next_tm};
                        continue;
                    }
                    ++overlapped_pairs;
                    emit_piece(std::move(curr->encoded_words), curr->tm, false);
                    curr = Pending{std::move(next_words), next_tm};
                }
            }
        };

        // Interleave multi-piece speech, 20 s of silence, and multi-piece speech to exercise all 4 FSM branches.
        const size_t seg = 25 * sample_rate;
        const size_t sil_gap = 20 * sample_rate;
        const size_t total = seg + sil_gap + seg;
        Recording rec_a(seg), rec_b(seg);
        std::vector<float> full(total, 0.f);
        rec_a.read(full.data(), seg);
        rec_b.read(full.data() + seg + sil_gap, seg);

        BurstModel serial_model(limit, true);
        PipelinedBurstModel pipe_model(limit);
        size_t pos_s = 0, pos_p = 0;
        const auto serial_heard = hear(serial_model, [&](float *dst, size_t max) {
            const size_t n = std::min(max, total - pos_s);
            std::copy_n(full.data() + pos_s, n, dst);
            pos_s += n;
            return n;
        });
        const auto pipe_heard = hear(pipe_model, [&](float *dst, size_t max) {
            const size_t n = std::min(max, total - pos_p);
            std::copy_n(full.data() + pos_p, n, dst);
            pos_p += n;
            return n;
        });
        check(pipe_model.overlapped_pairs >= 2 && pipe_heard.result.silent_pieces >= 1,
              "pipelined stream: overlaps contiguous speech pieces and flushes cleanly across silent pieces");
        check(pipe_heard.result.peak_buffered <= most_held,
              "pipelined stream: constant O(1) memory bound (<= 1 piece + look-ahead + block) preserved");
        check(pipe_heard.ends == serial_heard.ends && same_words(pipe_heard.words, serial_heard.words),
              "pipelined stream: piece boundaries, words, and timestamps match serial execution bit-for-bit");
        check(pipe_heard.result.encoder_ms == double(pipe_model.encoded_pieces),
              "pipelined stream: per-piece timings accumulate accurately");
    }

    {
        // Causal multi-piece studio-bleed gate (Transcriber::is_piece_silent_or_bleed):
        // After a loud (-15 dBFS) speech piece, a trailing -48 dBFS unsteady studio-bleed piece (< -43.1 dBFS
        // ambient_ceiling_rms and > 24 dB below prior speech) is gated as silent so per-piece mel standardization
        // cannot amplify it into a hallucinated phrase, while -32 dBFS genuine quiet follow-up speech runs normally.
        class BleedProbeModel final : public Transcriber {
            size_t limit_;

          public:
            size_t calls = 0;
            explicit BleedProbeModel(size_t lim) : limit_(lim) {}
            const char *encoder_device() const override { return "test"; }

          protected:
            size_t max_chunk_samples() const override { return limit_; }
            std::string transcribe(const float *, size_t, Language) override { return {}; }
            std::vector<Word> transcribe_words(const float *, size_t n, Language) override {
                ++calls;
                return {{"piece", 0, n / 2, 0.95f}};
            }
        };

        const size_t piece_n = limit;
        const size_t tail_n = Transcriber::piece_lookahead;
        std::vector<float> rec_bleed(piece_n + tail_n, 0.f);
        for (size_t i = 0; i < piece_n - sample_rate / 2; ++i)
            rec_bleed[i] = 0.25f * std::sin(2.f * 3.1415926f * 340.f * float(i) / float(sample_rate));
        // Unsteady -48 dBFS bleed bursts in piece 2 (CV > 0.5 so standalone is_silent() is false, yet >30 dB below piece 1).
        for (size_t i = piece_n; i < piece_n + tail_n; ++i) {
            const float env = ((i / (sample_rate / 5)) % 2 == 0) ? 0.0055f : 0.0010f;
            rec_bleed[i] = env * std::sin(2.f * 3.1415926f * 510.f * float(i) / float(sample_rate));
        }
        check(!is_silent(rec_bleed.data() + piece_n, tail_n),
              "bleed setup: unsteady -48 dBFS bleed is not caught by standalone single-piece is_silent()");

        BleedProbeModel batch_m(piece_n), stream_m(piece_n);
        const auto b_words = batch_m.words(rec_bleed, Language::en);
        size_t b_pos = 0;
        const auto s_heard = hear(stream_m, [&](float *dst, size_t max) {
            const size_t n = std::min(max, rec_bleed.size() - b_pos);
            std::copy_n(rec_bleed.data() + b_pos, n, dst);
            b_pos += n;
            return n;
        });
        check(batch_m.calls == 1 && b_words.size() == 1 && stream_m.calls == 1 && s_heard.words.size() == 1 &&
                  s_heard.result.silent_pieces == 1,
              "studio-bleed gate: skips -48 dBFS bleed tail piece identically in words() and transcribe_long()");

        // Genuine quiet follow-up speech (-30 dBFS = 0.032 RMS > ambient_ceiling_rms) MUST NOT be skipped!
        std::vector<float> rec_quiet = rec_bleed;
        for (size_t i = piece_n + sample_rate / 4; i < piece_n + tail_n - sample_rate / 4; ++i)
            rec_quiet[i] = 0.045f * std::sin(2.f * 3.1415926f * 340.f * float(i) / float(sample_rate));
        BleedProbeModel quiet_m(piece_n);
        const auto q_words = quiet_m.words(rec_quiet, Language::en);
        check(quiet_m.calls == 2 && q_words.size() == 2,
              "studio-bleed gate: preserves genuine -30 dBFS quiet follow-up speech");
    }

    {
        // Three real multi-piece seam regressions uncovered on locked_human_mde050_v1:
        // (1) Hyphenated compound truncation across overlap ('Jong' + 'Jong-Un.' -> 'Jong-Un.').
        std::vector<Word> hy_a{{"Kim", 85760, 90880, 1.0f, 0.9f}, {"Jong", 90880, 94720, 0.99f, 0.9f}};
        const std::vector<Word> hy_b{{"Kim", 85760, 90880, 1.0f, 0.9f},
                                     {"Jong-Un.", 94720, 109760, 0.87f, 0.8f},
                                     {"The", 109760, 111040, 1.0f, 0.9f}};
        merge_overlap_words(hy_a, hy_b, 86400, 102400);
        check(join_words(hy_a) == "Kim Jong-Un. The",
              "hyphenated compound seam: truncated prefix before full hyphenated token merges once");

        // (2) 1-word leading-silence frame-0 attention-sink collapse ([0, 3840] when voiced speech begins at 81920)
        // shifts to voiced.first identically in finalize_piece_timestamps().
        std::vector<Word> sink_one{{"Angel.", 0, 3840, 0.60f, 0.4f}};
        finalize_piece_timestamps(sink_one, 0, 96000, VoicedSpan{81920, 94000});
        check(sink_one[0].start_sample == 81920 && sink_one[0].end_sample == 85760,
              "1-word leading-silence sink: moves causally impossible frame-0 span to voiced.first");

        // (3) Boundary release-tail echo across overlap_start when earlier piece heard zero words in [overlap_start, overlap_end).
        Seam echo_seam;
        std::vector<Word> p1{{"scelta", 192320, 203840, 1.0f}, {"di", 203840, 206400, 1.0f}, {"negozi.", 206400, 208960, 0.99f}};
        stitch_piece(echo_seam, p1, 225552, /*overlaps_next=*/true, /*has_model_timestamps=*/true);
        std::vector<Word> p2{{"Negozi.", 209600, 230880, 0.85f}, {"Si", 230880, 239040, 1.0f}};
        stitch_piece(echo_seam, p2, 310080, /*overlaps_next=*/false, /*has_model_timestamps=*/true);
        check(join_words(p1) == "scelta di negozi." && join_words(p2) == "Si",
              "overlap_start release-tail echo: drops duplicate when earlier piece heard empty overlap window");

        // (4) Seam-crossing spurious period when tail_a has trailing words past seam ('all.' -> 'all' before 'and').
        std::vector<Word> seam_dot_a{
            {"after", 70000, 74000, 0.95f, 0.9f},
            {"all.", 74000, 78000, 0.92f, 0.8f},
            {"And", 81000, 85000, 0.70f, 0.4f},
        };
        const std::vector<Word> seam_dot_b{
            {"after", 70000, 74000, 0.95f, 0.9f},
            {"all", 74000, 78000, 0.96f, 0.9f},
            {"and", 81000, 85000, 0.97f, 0.9f},
            {"can", 85000, 89000, 0.98f, 0.9f},
        };
        merge_overlap_words(seam_dot_a, seam_dot_b, 72000, 88000);
        check(join_words(seam_dot_a) == "after all and can",
              "seam-crossing spurious period: drops tail_a period when head_b continues lowercase across seam");
    }

    {
        // CompactingSampleArena stress across adversarial source chunk sizes (1, 257, 4096, 16000, and oversized
        // max-clamped returns), alternating overlap speech + silence + post-EOF multi-piece drain:
        // verifies bit-exact equivalence against Transcriber::words() and strict peak_buffered bound.
        const size_t len = 4 * limit + 3 * sample_rate + 513;
        std::vector<float> signal(len, 0.f);
        for (size_t i = 0; i < len; ++i) {
            // Alternate 12 s continuous speech (forcing overlap cuts) and 3 s silence (forcing non-overlap cuts).
            const size_t phase = i % (15 * sample_rate);
            if (phase < 12 * sample_rate)
                signal[i] = spoken_sample(i);
        }
        ContinuousSpeechBoundaryModel batch_ref(limit);
        const auto ref_words = batch_ref.words(signal, Language::detect);

        for (const size_t read_step : {size_t(257), size_t(4096), size_t(sample_rate), size_t(sample_rate * 3)}) {
            ContinuousSpeechBoundaryModel stream_m(limit);
            size_t pos = 0;
            const auto got = hear(stream_m, [&](float *dst, size_t max) {
                const size_t n = std::min({max, read_step, len - pos});
                std::copy_n(signal.data() + pos, n, dst);
                pos += n;
                return n;
            });
            check(got.result.samples == len && got.result.peak_buffered <= most_held,
                  "compacting cursor arena: preserves strict constant-memory peak_buffered ceiling");
            check(same_words(got.words, ref_words),
                  "compacting cursor arena: matches whole-buffer Transcriber::words() bit-for-bit across read sizes");
        }
    }

    {
        // Single-pass is_piece_silent_or_bleed parity: loud speech establishes running_speech_trimmed,
        // subsequent -32 dB studio bleed (above -60 dBFS speech_gate_rms so not is_silent(), but >24 dB below
        // prior speech) is rejected cleanly, and resumed speech passes.
        std::vector<float> loud(2 * sample_rate, 0.f);
        std::vector<float> bleed(2 * sample_rate, 0.f);
        for (size_t i = 0; i < loud.size(); ++i) {
            loud[i] = spoken_sample(i);
            bleed[i] = 0.01f * spoken_sample(i); // ~0.0038 RMS (-48 dBFS): > speech_gate_rms, < ambient_ceiling_rms
        }
        struct BleedProbe : Transcriber {
            using Transcriber::is_piece_silent_or_bleed;
        };
        check(!is_silent(bleed.data(), bleed.size()), "studio bleed fixture is above standalone -60 dBFS silence gate");
        double running_trimmed = 0.0;
        check(!BleedProbe::is_piece_silent_or_bleed(loud.data(), loud.size(), running_trimmed) &&
                  running_trimmed >= audio::speech_gate_rms,
              "is_piece_silent_or_bleed accepts normal speech and updates running_speech_trimmed");
        check(BleedProbe::is_piece_silent_or_bleed(bleed.data(), bleed.size(), running_trimmed),
              "is_piece_silent_or_bleed rejects -40 dB trailing studio bleed in single pass");
        check(!BleedProbe::is_piece_silent_or_bleed(loud.data(), loud.size(), running_trimmed),
              "is_piece_silent_or_bleed accepts subsequent normal speech after bleed");

        // Exercise >64-word overlap seam DP heap-spill fallback path alongside stack fast-path.
        std::vector<Word> big_a, big_b;
        constexpr size_t kBigWords = 72;
        const size_t ov_start = 10 * sample_rate;
        const size_t ov_end = ov_start + Transcriber::piece_overlap;
        const size_t step_s = Transcriber::piece_overlap / (kBigWords + 2);
        for (size_t i = 0; i < kBigWords; ++i) {
            const size_t s = ov_start + i * step_s;
            const std::string w = "w" + std::to_string(i);
            big_a.push_back({w, s, s + step_s, 0.9f, 0.5f});
            big_b.push_back({w, s, s + step_s, 0.95f, 0.6f});
        }
        merge_overlap_words(big_a, big_b, ov_start, ov_end);
        check(big_a.size() == kBigWords && big_a.front().text == "w0" && big_a.back().text == "w71",
              "merge_overlap_words heap-spill fallback (>64 overlap words) preserves exact 1:1 alignment");

        // Single-piece (n <= chunk_limit()) fast path in Transcriber::words():
        // 1. Silent single piece skips transcribe_words() and sets timing().chunks == 1.
        // 2. 1-word leading-silence attention-sink piece repairs frame-0 timestamp via voiced_span identically to transcribe_long().
        class SinglePieceFastPathModel final : public Transcriber {
          public:
            size_t calls = 0;
            const char *encoder_device() const override { return "test"; }

          protected:
            size_t max_chunk_samples() const override { return 8 * sample_rate; }
            std::string transcribe(const float *, size_t, Language) override { return {}; }
            std::vector<Word> transcribe_words(const float *, size_t, Language) override {
                ++calls;
                return {{"Hello.", 0, 3200, 0.92f, 0.8f}};
            }
        };
        SinglePieceFastPathModel sp_model;
        std::vector<float> silent_single(2 * sample_rate, 0.f);
        const auto sp_silent = sp_model.words(silent_single, Language::en);
        check(sp_silent.empty() && sp_model.calls == 0 && sp_model.timing().chunks == 1,
              "single-piece fast path: skips silent clip without invoking transcribe_words and sets chunks == 1");

        std::vector<float> late_voice(4 * sample_rate, 0.f);
        for (size_t i = 2 * sample_rate; i < 3 * sample_rate; ++i)
            late_voice[i] = spoken_sample(i);
        const auto sp_voiced = sp_model.words(late_voice, Language::en);
        SinglePieceFastPathModel sp_stream_model;
        size_t sp_pos = 0;
        const auto sp_streamed = hear(sp_stream_model, [&](float *dst, size_t max) {
            const size_t n = std::min(max, late_voice.size() - sp_pos);
            std::copy_n(late_voice.data() + sp_pos, n, dst);
            sp_pos += n;
            return n;
        });
        check(sp_model.calls == 1 && sp_voiced.size() == 1 && sp_voiced[0].start_sample >= sample_rate &&
                  same_words(sp_voiced, sp_streamed.words) && sp_model.timing().chunks == 1,
              "single-piece fast path: repairs 1-word frame-0 attention-sink timestamp identically to transcribe_long()");

        // Fix A: full multi-word frame-0 attention-sink collapse distributes monotonically across voiced span
        // and survives stitch_piece() (reproduces libri_ls_07 dropping "Adding more fact.").
        std::vector<Word> collapsed{{"Adding", 0, 640, 0.9f, 0.9f}, {"more", 0, 640, 0.9f, 0.9f}, {"fact.", 0, 2560, 0.9f, 0.9f}};
        finalize_piece_timestamps(collapsed, 102400, 45440, VoicedSpan{10000, 42000});
        check(collapsed[0].start_sample >= 112400 && collapsed[0].end_sample > collapsed[0].start_sample &&
                  collapsed[1].start_sample >= collapsed[0].end_sample &&
                  collapsed[2].start_sample >= collapsed[1].end_sample && collapsed[2].end_sample <= 144400,
              "finalize_piece_timestamps: repairs full multi-word frame-0 collapse across voiced span");

        // Fix B: one-sided unmatched preservation in merge_overlap_words().
        {
            // B1 interior: Piece A heard "transporte." where Piece B heard nothing between anchors "de" and "Quase".
            std::vector<Word> b1_int_a = {{"de", 2000, 4000, 0.95f}, {"transporte.", 8500, 11500, 0.95f}, {"Quase", 12000, 15000, 0.95f}};
            const std::vector<Word> b1_int_b = {{"de", 2100, 4100, 0.95f}, {"Quase", 12000, 15000, 0.95f}};
            merge_overlap_words(b1_int_a, b1_int_b, 0, 16000);
            check(join_words(b1_int_a) == "de transporte. Quase",
                  "merge B1 interior: preserves A-only word past seam between anchors");

            // B1 trailing: Piece A heard "Speicher" past seam before Piece B continues cleanly after overlap_end.
            Seam s;
            std::vector<Word> pa = {{"begrenztem", 102000, 106000, 0.95f}, {"Speicher.", 109000, 115000, 0.95f}};
            stitch_piece(s, pa, 116000, /*overlaps_next=*/true, /*has_model_timestamps=*/true);
            std::vector<Word> pb = {{"begrenztem", 102000, 106000, 0.95f}, {"Und", 116500, 119000, 0.95f}};
            stitch_piece(s, pb, 130000, /*overlaps_next=*/false, /*has_model_timestamps=*/true);
            check(join_words(pb) == "begrenztem Speicher Und" || join_words(pb) == "begrenztem Speicher. Und",
                  "merge B1 trailing: preserves A-only trailing word before next piece");

            // B2 interior: Piece B heard "und" where Piece A heard nothing between anchors "sind" and "dass".
            std::vector<Word> b2_a = {{"sind", 2000, 4000, 0.95f}, {"dass", 12000, 15000, 0.95f}};
            const std::vector<Word> b2_b = {{"sind", 2000, 4000, 0.95f}, {"und", 4500, 7000, 0.95f}, {"dass", 12000, 15000, 0.95f}};
            merge_overlap_words(b2_a, b2_b, 0, 16000);
            check(join_words(b2_a) == "sind und dass",
                  "merge B2 interior: preserves B-only word before seam between anchors");

            // B3 ls_05: Piece B's "delicate" starts 333 ms past overlap_start and extends past overlap_end.
            std::vector<Word> b3_a = {{"are,", 1000, 4000, 0.95f}, {"how.", 8200, 10200, 0.92f}};
            const std::vector<Word> b3_b = {{"delicate", 5328, 17700, 0.95f}, {"in", 17700, 21000, 0.95f}};
            merge_overlap_words(b3_a, b3_b, 0, 16000);
            check(join_words(b3_a) == "are, how delicate in" || join_words(b3_a) == "are, how. delicate in",
                  "merge B3 ls_05: preserves A word past seam before stretched head_b[0]");

            // B3 pt_br-1797: "transporte." has midpoint <= seam while stretched "Quase" extends past overlap_end.
            std::vector<Word> pt_a = {{"de", 0, 1000, 0.95f}, {"transporte.", 1000, 9600, 0.95f}};
            const std::vector<Word> pt_b = {{"Quase", 0, 21760, 0.95f}, {"todos", 21760, 28160, 0.95f}};
            merge_overlap_words(pt_a, pt_b, 0, 16000);
            check(join_words(pt_a) == "de transporte Quase todos" || join_words(pt_a) == "de transporte. Quase todos",
                  "merge B3 pt_br-1797: preserves A word with midpoint <= seam before stretched head_b[0]");
        }
    }

    if (failures)
        return EXIT_FAILURE;
    std::puts("long-audio-test: all passed");
    return EXIT_SUCCESS;
}
