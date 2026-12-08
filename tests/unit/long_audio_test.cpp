// Checks transcribe_long(): a recording of any length is cut into encoder-sized pieces in constant memory, the
// same pieces Transcriber::words() cuts a recording held whole into, with every word at its place in the recording.
#include "asr/long_audio.hpp"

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

Heard hear(BurstModel &model, const SampleSource &source) {
    Heard heard;
    heard.result = transcribe_long(model, source, Language::detect, [&](std::vector<Word> &&words, size_t end) {
        heard.words.insert(heard.words.end(), words.begin(), words.end());
        heard.ends.push_back(end);
    });
    return heard;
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

    if (failures)
        return EXIT_FAILURE;
    std::puts("long-audio-test: all passed");
    return EXIT_SUCCESS;
}
