// Checks the LocalAgreement-2 committer and the window cut; exits non-zero on the first failure.
#include "core/audio_io.hpp"
#include "core/stream.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <algorithm>
#include <cstdlib>
#include <initializer_list>
#include <string>
#include <vector>

using namespace dictate;

namespace {
int failures = 0;

void expect(const std::string &got, const std::string &want, const char *what) {
    if (got == want)
        return;
    std::fprintf(stderr, "FAIL %s: got '%s', want '%s'\n", what, got.c_str(), want.c_str());
    ++failures;
}

void expect(size_t got, size_t want, const char *what) { expect(std::to_string(got), std::to_string(want), what); }

// Feeds hypotheses as ticks, then the final transcript; returns everything typed.
std::string session(const std::vector<const char *> &ticks, const char *final_text) {
    Agreement state;
    std::string typed;
    for (const char *h : ticks)
        typed += commit(state, h);
    return typed + flush(state, final_text);
}

constexpr size_t tick = stream_rate * LiveStream::live_tick_ms / 1000;

// A recording of `n` samples: a 700 Hz tone wherever a word of `spoken` (absolute samples) is, over a room that is
// digital silence or, given `noise_rms`, stationary white noise of that level.
std::vector<float> record(const std::vector<Word> &spoken, size_t n, float noise_rms = 0.f) {
    std::vector<float> audio(n, 0.f);
    uint32_t seed = 12345;
    for (size_t i = 0; i < n; ++i) {
        seed = seed * 1664525u + 1013904223u;
        // Uniform in [-a, a] has an RMS of a / sqrt(3).
        audio[i] = noise_rms * 1.7320508f * (float(seed >> 8) / 8388608.f - 1.f);
    }
    for (const auto &w : spoken)
        for (size_t i = w.start_sample; i < std::min(w.end_sample, n); ++i)
            audio[i] += 0.15f * std::sin(2.0f * 3.1415926f * 700.0f * float(i) / float(stream_rate));
    return audio;
}

// A model that hears every word of `spoken` lying wholly in the window [off, end) of the recording.
std::vector<Word> heard(const std::vector<Word> &spoken, size_t off, size_t end) {
    std::vector<Word> words;
    for (Word w : spoken) {
        if (w.start_sample < off || w.end_sample > end)
            continue;
        w.start_sample -= off;
        w.end_sample -= off;
        words.push_back(std::move(w));
    }
    return words;
}

// What a stretch of a session did: the text typed, the model passes run, and when (samples recorded) text was typed.
struct Driven {
    std::string typed;
    size_t evals = 0;
    std::vector<std::pair<size_t, std::string>> at;
};

// Drives `ls` over audio[0, end) for every live tick in (from, to], as the daemon and eval-stream do, with
// `model(off, end)` as the transcript of the window [off, end).
template <class Model>
Driven drive(LiveStream &ls, const std::vector<float> &audio, size_t from, size_t to, Model &&model) {
    Driven out;
    for (size_t end = from + tick; end <= to; end += tick) {
        const size_t off = std::min(ls.offset(), end);
        const auto step = ls.step(audio.data() + off, end - off, [&](const std::vector<float> &, LiveStream::Pass) {
            ++out.evals;
            return model(off, end);
        });
        if (!step.text().empty())
            out.at.emplace_back(end, step.text());
        out.typed += step.text();
    }
    return out;
}

// When (samples recorded) `text` was typed as a whole, or 0.
size_t typed_at(const Driven &d, const std::string &text) {
    for (const auto &[end, typed] : d.at)
        if (typed == text)
            return end;
    return 0;
}
} // namespace

int main() {
    expect(split_words("  hello \t world\n").size(), 2, "split ignores runs of whitespace");
    expect(split_words("   ").size(), 0, "split of blanks");
    expect(same_word("Bad", "bad?") ? "1" : "0", "1", "case and trailing punctuation");
    expect(same_word("\"Active.", "(active)") ? "1" : "0", "1", "leading and trailing punctuation");
    expect(same_word("bad", "bat") ? "1" : "0", "0", "different words");
    expect(same_word("...", "") ? "1" : "0", "0", "punctuation only does not match empty");
    expect(same_word("...", "...") ? "1" : "0", "1", "identical punctuation");

    {
        Agreement s;
        expect(commit(s, "Hello"), "", "first hypothesis commits nothing");
        expect(commit(s, "Hello world"), "Hello", "agreed prefix, last word held back");
        expect(commit(s, "Hello world, this"), " world,", "emits the newest formatting with a leading space");
        expect(commit(s, "Hello world. This is"), " This", "punctuation flip in a committed word does not stall");
        expect(s.committed.size(), 3, "committed count");
        expect(commit(s, "Hello world. This was"), "", "disagreement commits nothing");
        expect(commit(s, "Hello"), "", "shorter hypothesis never takes text back");
        expect(flush(s, "Hello world. This was it."), " was it.", "final flush emits the uncommitted tail");
        expect(s.committed.size() + s.pending.size(), 0, "flush starts an empty window");
    }

    expect(session({"That's bad?", "That's bad? Anyway", "That's bad? Anyway we go"}, "That's bad? Anyway we go on."),
           "That's bad? Anyway we go on.", "chunks never glue together");
    expect(session({}, ""), "", "empty session");
    expect(session({"", "", ""}, ""), "", "silence ticks");
    expect(session({}, "Only the final pass."), "Only the final pass.", "stop before any agreement");
    expect(session({"one two three", "one two three"}, ""), "one two", "empty final keeps the commits");
    expect(session({"So quick brown", "So quick brown fox", "The quick brown fox jumps", "The quick brown fox jumps over"},
                   "The quick brown fox jumps over the dog."),
           "So quick brown fox jumps over the dog.", "a changed first word does not skip or repeat words");
    expect(session({"I can not go", "I can not go home", "I cannot go home now", "I cannot go home now please"},
                   "I cannot go home now please."),
           "I can not go home now please.", "a merged committed word does not shift the tail");
    {
        // Trailing speech pause (settled=true) commits the agreed final word without waiting for stop.
        Agreement s;
        expect(commit(s, "Hello world", true), "", "settled still requires two ticks to agree");
        expect(commit(s, "Hello world", true), "Hello world", "settled commits agreed final word");
        expect(commit(s, "Hello world", true), "", "settled does not repeat committed words");
        expect(flush(s, "Hello world."), "", "final flush after settled emits nothing extra");
    }
    {
        // Revised final committed word + earlier word insertion stays aligned and never duplicates the boundary word.
        Agreement s;
        commit(s, "Thank now streaming is active.");
        expect(commit(s, "Thank now streaming is active. But"), "Thank now streaming is active.", "initial commit");
        expect(commit(s, "Thank you now streaming is actively. But it"), " But", "revised tail + insertion stays aligned");
        expect(commit(s, "Thank you now streaming is actively. But it works"), " it", "continues cleanly after revision");
        expect(flush(s, "Thank you now streaming is actively. But it works."), " works.", "final flush without duplication");
    }
    {
        // Hypothesis shrinking by more than `slack` (8) words must still locate without skipping alignment.
        Agreement s;
        commit(s, "w1 w2 w3 w4 w5 w6 w7 w8 w9 w10 w11 w12");
        expect(commit(s, "w1 w2 w3 w4 w5 w6 w7 w8 w9 w10 w11 w12 w13"),
               "w1 w2 w3 w4 w5 w6 w7 w8 w9 w10 w11 w12", "commit 12 words");
        expect(flush(s, "w11 w12 tail"), " tail", "shrunk by >slack words still locates tail");
    }
    {
        // TDT timestamp-bounded window trimming drops old committed words and shifts remaining timestamps cleanly.
        Agreement s;
        const std::vector<std::string> w1{"one", "two", "three", "four", "five"};
        const std::vector<size_t> e1{16000, 32000, 48000, 64000, 80000};
        expect(commit(s, w1, e1), "", "first timed tick holds all pending");
        const std::vector<std::string> w2{"one", "two", "three", "four", "five", "six"};
        const std::vector<size_t> e2{16000, 32000, 48000, 64000, 80000, 96000};
        expect(commit(s, w2, e2), "one two three four five", "timed commit emits agreed prefix");
        expect(trim_committed(s, 48000), 3, "trim drops words ending <= cut");
        expect(s.committed.size(), 2, "remaining committed anchor words");
        expect(s.committed_ends.size() == 2 && s.committed_ends[0] == 16000 && s.committed_ends[1] == 32000 ? "ok"
                                                                                                              : "bad",
               "ok", "remaining timestamps shifted by cut");
        expect(flush(s, "four five six."), " six.", "continuation after timestamp trim emits no duplicates");
    }

    {
        // The cut falls inside the committed words: the ones after it carry over and are not typed again.
        Agreement s;
        commit(s, "a b c d e");
        expect(commit(s, "a b c d e f"), "a b c d e", "commit before the cut");
        expect(advance(s, "a b c"), "", "cut inside the committed words types nothing");
        expect(s.committed.size(), 2, "carried committed words");
        expect(commit(s, "d e f g"), "", "new window starts with the carried words");
        expect(commit(s, "d e f g h"), " f g", "next window continues after the carried words");
        expect(flush(s, "d e f g h."), " h.", "final flush of the next window");
    }
    {
        // Nothing committed: the cut types the head as final.
        Agreement s;
        commit(s, "x y");
        expect(advance(s, "x y z."), "x y z.", "cut with no agreement flushes the head");
        expect(advance(s, ""), "", "silent head carries nothing");
    }

    {
        // 25 s of noise with a silent 100 ms at 12 s; 60 of 100 words committed puts the estimate at 15 s.
        std::vector<float> audio(25 * stream_rate);
        for (size_t i = 0; i < audio.size(); ++i)
            audio[i] = float(i % 7) * 0.1f - 0.3f;
        const size_t quiet = 12 * stream_rate;
        for (size_t i = quiet; i < quiet + stream_rate / 10; ++i)
            audio[i] = 0;
        expect(window_cut(audio.data(), audio.size(), 60, 100), quiet + stream_rate / 20, "cut at the pause");
        const size_t cut = window_cut(audio.data(), audio.size(), 0, 0);
        expect(cut > 0 && cut <= 6 * stream_rate ? "in range" : std::to_string(cut), "in range",
               "no commits: cut within the first 6 s");
    }

    {
        // Random transcripts over a tiny vocabulary (many repeated words), random cuts: under the sanitizers this
        // checks the index math; everywhere it checks that no call types a word twice or takes one back.
        uint32_t seed = 1;
        const auto next = [&seed](uint32_t n) { return ((seed = seed * 1664525u + 1013904223u) >> 16) % n; };
        const char *vocabulary[] = {"a", "a.", "A", "the", "the,", "no", "...", "x"};
        for (int round = 0; round < 20000; ++round) {
            Agreement s;
            for (int step = 0; step < 12; ++step) {
                std::string text(next(3), ' ');
                for (uint32_t words = next(30); words > 0; --words)
                    text += std::string(vocabulary[next(8)]) + (next(4) ? " " : " \t\n ");
                const size_t before = s.committed.size();
                const uint32_t op = next(8);
                const auto typed =
                    op == 0 ? flush(s, text) : op == 1 ? advance(s, text) : commit(s, text, (op & 1) != 0);
                if (op > 1 && s.committed.size() != before + split_words(typed).size())
                    expect(s.committed.size(), before + split_words(typed).size(), "commit appends exactly what it types");
                if (op == 0 && s.committed.size() + s.pending.size() != 0)
                    expect(s.committed.size() + s.pending.size(), 0, "fuzzed flush starts an empty window");
                if (op == 1 && (s.committed.size() > before || !s.pending.empty()) && typed.empty())
                    expect("grew", "carried", "advance that types nothing only drops committed words");
            }
        }
        std::vector<float> audio(40 * stream_rate, 0.25f);
        for (size_t n = window_limit + 1; n <= audio.size(); n += 7919)
            for (const size_t committed : {size_t(0), size_t(1), size_t(50), size_t(100)}) {
                const size_t cut = window_cut(audio.data(), n, committed, 100);
                if (cut == 0 || cut + 2 * stream_rate > n)
                    expect(cut, n / 2, "cut leaves audio on both sides");
            }
    }

    {
        // Anchor-loss guard: when >= 2 words are committed and a transient hypothesis has zero anchor overlap,
        // commit() holds state untouched rather than blindly skipping committed.size() words.
        Agreement s;
        commit(s, "one two three four");
        expect(commit(s, "one two three four five"), "one two three four", "anchor established");
        expect(commit(s, "unrelated transient glitch"), "", "zero-anchor hypothesis skips nothing");
        expect(commit(s, "three four five six"), " five", "recovery aligns on restored anchor");
        expect(flush(s, "three four five six."), " six.", "flush after recovery emits no duplicates");
    }

    {
        // LiveStream: 0 evals on silence, conditioned_window taper+pad, 240 ms right-horizon holdback, and
        // pause settling without wiping context.
        LiveStream ls;
        std::vector<float> silence(stream_rate * 2, 0.f);
        std::string settled;
        auto plan = ls.plan_tick(silence.data(), silence.size(), settled);
        expect(plan.action == LiveStream::Action::skip ? "skip" : "run", "skip", "silence skips encoder");

        // 3.0 s active speech followed by 0.7 s silence (clause pause) and 1.3 s silence (utterance pause).
        std::vector<float> audio(stream_rate * 4 + stream_rate / 2, 0.f);
        for (size_t i = 0; i < stream_rate * 3; ++i)
            audio[i] = 0.15f * std::sin(2.0f * 3.1415926f * 700.0f * float(i) / float(stream_rate));
        const auto cond = ls.conditioned_window(audio.data(), stream_rate * 3);
        expect(cond.size(), stream_rate * 3 + stream_rate * 240 / 1000, "conditioned_window appends 240 ms pad");

        plan = ls.plan_tick(audio.data(), stream_rate * 3, settled);
        expect(plan.action == LiveStream::Action::run_words ? "run" : "skip", "run", "speech triggers run_words");
        const std::vector<Word> w1{
            {"alpha", 4000, 12000, 0.8f},
            {"beta", 12000, 22000, 0.8f},
            {"gamma", 22000, 34000, 0.8f},
            {"speculative", 42000, 47000, 0.4f},
        };
        expect(ls.apply_words(audio.data(), stream_rate * 3, w1, plan.hold_words), "", "first tick holds pending");
        // Second active tick at 3.2 s: 'speculative' is inside 240 ms horizon so it stays held back.
        std::vector<Word> w2 = w1;
        w2[3].end_sample = stream_rate * 3 + 2000;
        w2.push_back({"tail", stream_rate * 3 + 2000, stream_rate * 3 + 3000, 0.5f});
        const auto typed = ls.apply_words(audio.data(), stream_rate * 3 + stream_rate / 5, w2, 2);
        expect(typed, "alpha beta gamma", "right-horizon holds back speculative tail words");

        // After 1.3 s trailing silence, utterance settles cached words with 0 extra encoder evals.
        plan = ls.plan_tick(audio.data(), audio.size(), settled);
        expect(plan.action == LiveStream::Action::skip ? "skip" : "run", "skip", "settled silence skips encoder");
        expect(settled, " speculative tail", "utterance pause settles cached tail without context wipe");
        expect(ls.needs_finish_asr(audio.data(), audio.size()) ? "yes" : "no", "no",
               "settled tail skips redundant finish ASR");
    }

    {
        // A hypothesis that loses the committed anchor on the clause-pause tick must not replace the settle cache or
        // gate further evals: the held words of the last aligned hypothesis still settle and are not lost at stop.
        LiveStream ls;
        std::vector<float> audio(stream_rate * 4 + stream_rate / 2, 0.f);
        for (size_t i = 0; i < stream_rate * 3; ++i)
            audio[i] = 0.15f * std::sin(2.0f * 3.1415926f * 700.0f * float(i) / float(stream_rate));
        std::string settled;
        auto plan = ls.plan_tick(audio.data(), stream_rate * 3, settled);
        const std::vector<Word> good{
            {"a", 4000, 12000, 0.95f},  {"b", 12000, 20000, 0.95f}, {"c", 20000, 28000, 0.95f}, {"d", 28000, 34000, 0.95f},
            {"e", 34000, 38000, 0.95f}, {"f", 38000, 42000, 0.95f}, {"g", 42000, 46000, 0.95f},
        };
        expect(ls.apply_words(audio.data(), stream_rate * 3, good, plan.hold_words), "", "anchor-loss: first tick");
        expect(ls.apply_words(audio.data(), stream_rate * 3 + 1600, good, 2), "a b c d e", "anchor-loss: agreed prefix");
        // 650 ms of silence is a word pause; the retry 200 ms later (850 ms) still comes before the utterance pause.
        const size_t clause_len = stream_rate * 3 + stream_rate * 65 / 100;
        plan = ls.plan_tick(audio.data(), clause_len, settled);
        expect(plan.action == LiveStream::Action::run_words && plan.hold_words == 0 && !plan.active_speech ? "pause" : "other",
               "pause", "anchor-loss: a word pause runs the model and holds no word");
        const std::vector<Word> glitch{{"unrelated", 4000, 12000, 0.2f}, {"glitch", 12000, 20000, 0.2f}};
        expect(ls.apply_words(audio.data(), clause_len, glitch, plan.hold_words), "", "anchor-loss: glitch types nothing");
        expect(ls.hud_pending(), "f g", "anchor-loss: pending survives the glitch");
        plan = ls.plan_tick(audio.data(), clause_len + 3200, settled);
        expect(plan.action == LiveStream::Action::run_words ? "run" : "skip", "run",
               "anchor-loss: an unaligned clause tick is retried, not gated");
        plan = ls.plan_tick(audio.data(), audio.size(), settled);
        expect(settled, " f g", "anchor-loss: utterance pause settles the last aligned hypothesis");
        expect(ls.needs_finish_asr(audio.data(), audio.size()) ? "yes" : "no", "no", "anchor-loss: settled");
        expect(ls.finish(), "", "anchor-loss: finish repeats nothing");
    }

    {
        // Same glitch, then stop before the utterance pause with a silent tail: finish() falls back to the cache and
        // must still type the held words.
        LiveStream ls;
        std::vector<float> audio(stream_rate * 4, 0.f);
        for (size_t i = 0; i < stream_rate * 3; ++i)
            audio[i] = 0.15f * std::sin(2.0f * 3.1415926f * 700.0f * float(i) / float(stream_rate));
        std::string settled;
        ls.plan_tick(audio.data(), stream_rate * 3, settled);
        const std::vector<Word> good{
            {"a", 4000, 12000, 0.95f},  {"b", 12000, 20000, 0.95f}, {"c", 20000, 28000, 0.95f}, {"d", 28000, 34000, 0.95f},
            {"e", 34000, 38000, 0.95f}, {"f", 38000, 42000, 0.95f}, {"g", 42000, 46000, 0.95f},
        };
        ls.apply_words(audio.data(), stream_rate * 3, good, 2);
        ls.apply_words(audio.data(), stream_rate * 3 + 1600, good, 2);
        ls.apply_words(audio.data(), audio.size(), {}, 1);
        expect(ls.finish(), " f g", "anchor-loss: cached finish types the held words after an empty hypothesis");
    }

    {
        // A long-window cut inside the committed words carries the later ones into the next window; their
        // timestamps must move to the new window origin or the next timestamp trim cuts cut_at samples too late.
        LiveStream ls;
        std::vector<float> audio(20 * stream_rate);
        for (size_t i = 0; i < audio.size(); ++i)
            audio[i] = 0.15f * std::sin(2.0f * 3.1415926f * 700.0f * float(i) / float(stream_rate));
        // Overlapping word spans leave no inter-word boundary, so the timestamp trim cannot shorten this window.
        std::vector<Word> words;
        for (size_t k = 0; k < 8; ++k)
            words.push_back({"w" + std::to_string(k), k * 2 * stream_rate, k * 2 * stream_rate + stream_rate * 5 / 2, 0.8f});
        ls.apply_words(audio.data(), audio.size(), words, 2);
        expect(ls.apply_words(audio.data(), audio.size(), words, 2), "w0 w1 w2 w3 w4 w5", "long cut: six committed");
        expect(ls.offset(), 0, "long cut: no timestamp trim happened");
        const size_t cut = 7 * stream_rate;
        expect(ls.apply_long_cut("w0 w1 w2", cut), "", "long cut: head inside the committed words types nothing");
        expect(ls.offset(), cut, "long cut: offset advanced");
        const auto &a = ls.agreement();
        expect(a.committed.size(), 3, "long cut: carried words");
        std::string starts, ends;
        for (size_t i = 0; i < a.committed_starts.size(); ++i)
            starts += std::to_string(a.committed_starts[i]) + " ";
        for (size_t i = 0; i < a.committed_ends.size(); ++i)
            ends += std::to_string(a.committed_ends[i]) + " ";
        expect(starts, "0 16000 48000 ", "long cut: carried starts are relative to the new window");
        expect(ends, "24000 56000 88000 ", "long cut: carried ends are relative to the new window");
    }

    // The cases below replay word timestamps recorded from parakeet-coreml q8 on Kokoro "numbers_dates_currency" clips,
    // where the model rewrites a spelled-out number into digits once it has heard all of it.
    {
        // "twenty" is typed, then "twenty eight dollars seventy five cents" becomes the single word "$28.75" over
        // 1.7 s more audio. Counting words takes it for a rewrite of "twenty" and drops the price.
        Agreement s;
        const std::vector<Word> spelled{{"sells", 29440, 34560, 0.9f},  {"for", 34560, 37120, 1.f},
                                        {"twenty", 37120, 39680, 0.8f}, {"eight", 39680, 42240, 1.f},
                                        {"dollars.", 42240, 48640, 0.6f}};
        commit(s, spelled, 2);
        expect(commit(s, spelled, 2), "sells for twenty", "itn merge: spelled prefix typed");
        const std::vector<Word> digits{{"sells", 30720, 35840, 1.f},  {"for", 35840, 38400, 1.f},
                                       {"$28.75", 39680, 66560, 0.9f}, {"when", 75520, 79360, 1.f},
                                       {"purchased", 79360, 85760, 1.f}, {"in", 85760, 87040, 1.f}};
        expect(commit(s, digits, 2), "", "itn merge: the rewrite needs a second transcript");
        expect(commit(s, digits, 2), " $28.75 when", "itn merge: a word reaching far past the typed audio is typed");
    }
    {
        // "nine hundred" is typed, then "$960 for" replaces "nine hundred sixty dollars for": two words fewer, so
        // counting resumes after "for" and drops it as well.
        Agreement s;
        const std::vector<Word> spelled{{"The", 3840, 6400, 0.9f},      {"contractor", 6400, 17920, 1.f},
                                        {"quoted", 17920, 26880, 1.f},  {"nine", 26880, 30720, 0.8f},
                                        {"hundred", 30720, 33280, 1.f}, {"sixty", 34560, 39680, 1.f},
                                        {"dollars.", 39680, 44800, 0.6f}};
        commit(s, spelled, 2);
        expect(commit(s, spelled, 2), "The contractor quoted nine hundred", "itn shrink: spelled prefix typed");
        const std::vector<Word> digits{{"The", 2560, 6400, 0.9f},      {"contractor", 6400, 17920, 1.f},
                                       {"quoted", 17920, 26880, 1.f},  {"$960", 29440, 46080, 1.f},
                                       {"for", 56320, 60160, 1.f},     {"rewiring", 60160, 72960, 1.f},
                                       {"24", 75520, 83200, 1.f},      {"shielded", 84480, 93440, 1.f}};
        commit(s, digits, 2);
        expect(commit(s, digits, 2), " $960 for rewiring", "itn shrink: resumes at the first word past the typed audio");
    }
    {
        // A rewrite of the last typed word over the same audio ("cells" -> "sells", its end 2 frames later) is still
        // one word for one word: it is neither typed again nor does it shift the words after it.
        Agreement s;
        const std::vector<Word> first{{"copper", 16640, 24320, 1.f}, {"reel", 24320, 29440, 0.9f},
                                      {"cells", 29440, 34560, 0.9f}, {"for", 34560, 35840, 1.f},
                                      {"twenty", 35840, 38400, 0.8f}};
        commit(s, first, 2);
        expect(commit(s, first, 2), "copper reel cells", "revision: prefix typed");
        const std::vector<Word> revised{{"copper", 17920, 24320, 1.f}, {"reel", 24320, 29440, 1.f},
                                        {"sells", 29440, 37120, 0.9f}, {"for", 37120, 38400, 1.f},
                                        {"twenty", 38400, 40960, 0.8f}, {"eight", 42240, 46080, 1.f}};
        expect(commit(s, revised, 2), " for", "revision: a same-audio rewrite of the last typed word is not retyped");
    }
    {
        // All four anchor words are rewritten ("eight. forty five AM" -> "8, 45 a.m."), so no committed word is left
        // to find. The held words still are: typing goes on instead of stalling until the session ends.
        Agreement s;
        const std::vector<Word> spelled{{"at", 53760, 56320, 1.f},    {"eight,", 56320, 67840, 0.9f},
                                        {"forty", 67840, 70400, 1.f}, {"five", 72960, 76800, 1.f},
                                        {"AM", 76800, 79360, 0.6f},   {"from", 83200, 85760, 1.f},
                                        {"terminal.", 85760, 96000, 0.7f}};
        commit(s, spelled, 2);
        expect(commit(s, spelled, 2), "at eight, forty five AM", "anchor rewrite: spelled prefix typed");
        const std::vector<Word> digits{{"at", 53760, 57600, 1.f},   {"8,", 60160, 67840, 0.9f},
                                       {"45", 69120, 74240, 1.f},   {"a.m.", 78080, 84480, 0.8f},
                                       {"from", 85760, 88320, 1.f}, {"Terminal", 88320, 96000, 0.8f},
                                       {"3.", 97280, 101120, 0.9f}};
        expect(commit(s, digits, 2), " from", "anchor rewrite: the held words place the transcript");
        expect(commit(s, digits, 1), " Terminal", "anchor rewrite: typing goes on");
        expect(flush(s, "at 8, 45 a.m. from Terminal 3."), " 3.", "anchor rewrite: final flush types only the rest");
    }
    {
        // A transcript that starts with the held words dropped the committed speech altogether (recorded on
        // conversational_pauses: "Or insert unexplained." for a 3.6 s window). The held words do not place it: it
        // would type its sentence-start casing. The next whole transcript types its own.
        Agreement s;
        const std::vector<Word> whole{{"never", 7680, 11520, 1.f},     {"jump", 11520, 19200, 1.f},
                                      {"backward.", 19200, 29440, 1.f}, {"or", 37120, 42240, 1.f},
                                      {"insert", 42240, 55040, 0.9f}};
        commit(s, whole, 2);
        expect(commit(s, whole, 2), "never jump backward.", "truncated: prefix typed");
        const std::vector<Word> truncated{{"Or", 37120, 42240, 0.6f}, {"insert", 42240, 48640, 0.9f},
                                          {"unexplained.", 48640, 57600, 0.5f}};
        expect(commit(s, truncated, 2), "", "truncated: a transcript without the committed speech types nothing");
        expect(s.pending.size(), 2, "truncated: held words survive");
        std::vector<Word> next = whole;
        next.push_back({"unexpected", 48640, 57600, 0.9f});
        next.push_back({"capital", 57600, 62720, 0.9f});
        expect(commit(s, next, 2), " or insert", "truncated: the next whole transcript types its own casing");
    }
    {
        // Final transcript without timestamps: "4 bit" merged into "4-bit", so counting resumes after "lookup",
        // which was held and never typed.
        Agreement s;
        s.committed = {"after", "applying", "4", "bit"};
        s.committed_starts.assign(4, 0);
        s.committed_ends.assign(4, 0);
        s.pending = {"lookup", "quantization."};
        s.typed = true;
        expect(flush(s, "after applying 4-bit lookup quantization."), " lookup quantization.",
               "held bound: flush resumes at the held words");
    }
    for (const char *final_text : {"", "  ", "unrelated glitch"}) {
        // The model returns no words at all for some windows of clear speech (recorded on technical_dictation: the
        // final pass over 4.4 s came back empty and dropped "mathematical references."). Such a final transcript
        // must not discard the held words.
        LiveStream ls;
        std::vector<float> audio(stream_rate * 3 + 3200);
        for (size_t i = 0; i < audio.size(); ++i)
            audio[i] = 0.15f * std::sin(2.0f * 3.1415926f * 700.0f * float(i) / float(stream_rate));
        std::string settled;
        ls.plan_tick(audio.data(), stream_rate * 3, settled);
        const std::vector<Word> good{
            {"a", 4000, 12000, 0.95f},  {"b", 12000, 20000, 0.95f}, {"c", 20000, 28000, 0.95f}, {"d", 28000, 34000, 0.95f},
            {"e", 34000, 38000, 0.95f}, {"f", 38000, 42000, 0.95f}, {"g", 42000, 46000, 0.95f},
        };
        ls.apply_words(audio.data(), stream_rate * 3, good, 2);
        expect(ls.apply_words(audio.data(), stream_rate * 3 + 1600, good, 2), "a b c d e", "empty final: agreed prefix");
        expect(ls.needs_finish_asr(audio.data(), audio.size()) ? "yes" : "no", "yes", "empty final: stop mid-speech");
        expect(ls.finish(final_text), " f g", "empty final: an empty or unanchored final transcript keeps the held words");
        expect(ls.hud_pending(), "", "empty final: nothing left pending");
    }

    {
        // The HUD snapshot: typed words, pending words with their confidences, and the decidedness of the pending
        // tail. The utterance pause is 900 ms, the word pause 300 ms.
        expect(LiveStream::utterance_pause, stream_rate * 9 / 10, "utterance pause is 900 ms");
        expect(LiveStream::word_pause, stream_rate * 30 / 100, "word pause is 300 ms");
        LiveStream ls;
        std::vector<float> audio(stream_rate * 5, 0.f);
        for (size_t i = 0; i < stream_rate * 3; ++i)
            audio[i] = 0.15f * std::sin(2.0f * 3.1415926f * 700.0f * float(i) / float(stream_rate));
        std::string settled;
        expect(ls.hud_snapshot() == HudSnapshot{} ? "empty" : "other", "empty", "hud: a new session shows nothing");
        ls.plan_tick(audio.data(), stream_rate * 3, settled);
        const std::vector<Word> good{
            {"a", 4000, 12000, 0.95f},  {"b", 12000, 20000, 0.95f}, {"c", 20000, 28000, 0.95f}, {"d", 28000, 34000, 0.95f},
            {"e", 34000, 38000, 0.95f}, {"f", 38000, 42000, 0.7f},  {"g", 42000, 46000, 0.3f},
        };
        const auto near = [](float got, double want) { return std::fabs(double(got) - want) < 1e-5; };
        ls.apply_words(audio.data(), stream_rate * 3, good, 2);
        auto snap = ls.hud_snapshot();
        expect(snap.words.size(), 7, "hud: first hypothesis is all pending");
        expect(snap.settling_tail && snap.words.front().pending ? "pending" : "other", "pending", "hud: settling");
        expect(near(snap.decidedness, std::pow(0.95 * 0.95 * 0.95 * 0.95 * 0.95 * 0.7 * 0.3, 1.0 / 7.0)) ? "mean" : "other",
               "mean", "hud: decidedness is the geometric mean of all seven pending confidences");
        std::string hud_typed = ls.apply_words(audio.data(), stream_rate * 3 + 1600, good, 2);
        hud_typed += ls.apply_words(audio.data(), stream_rate * 3 + 3200, good, 2);
        expect(hud_typed, "a b c d e", "hud: agreed prefix is typed");
        snap = ls.hud_snapshot();
        expect(snap.words.size(), 7, "hud: typed and pending words");
        expect(!snap.words[4].pending && snap.words[4].text == "e" && snap.words[4].confidence == 1.f ? "typed" : "other",
               "typed", "hud: typed words are not pending");
        expect(snap.words[5].pending && snap.words[5].text == "f" && snap.words[5].confidence == 0.7f &&
                       snap.words[6].pending && snap.words[6].text == "g" && snap.words[6].confidence == 0.3f
                   ? "confident"
                   : "other",
               "confident", "hud: pending words carry their own confidence");
        expect(snap.settling_tail && near(snap.decidedness, std::sqrt(0.7 * 0.3)) ? "mean" : "other", "mean",
               "hud: decidedness is the geometric mean of the pending confidences");
        expect(ls.hud_snapshot(2).words.size(), 4, "hud: committed tail is bounded");
        expect(ls.hud_snapshot(2).words.front().text, "d", "hud: the newest typed words are kept");
        expect(ls.hud_snapshot() == snap ? "same" : "other", "same", "hud: snapshot is stable between ticks");

        // A hypothesis without the committed anchor replaces neither the pending words nor their decidedness.
        const std::vector<Word> glitch{{"unrelated", 4000, 12000, 0.2f}, {"glitch", 12000, 20000, 0.2f}};
        ls.apply_words(audio.data(), stream_rate * 3 + 3200, glitch, 2);
        expect(ls.hud_snapshot() == snap ? "kept" : "other", "kept", "hud: an unaligned hypothesis changes nothing shown");

        // 850 ms of silence is a word pause, not yet an utterance pause.
        const auto plan = ls.plan_tick(audio.data(), stream_rate * 3 + stream_rate * 85 / 100, settled);
        expect(plan.action == LiveStream::Action::run_words && plan.hold_words == 0 && settled.empty() ? "pause" : "other",
               "pause", "hud: 850 ms of silence does not settle the utterance");

        // 900 ms settles: everything is typed, nothing is pending, and nothing is undecided.
        ls.plan_tick(audio.data(), stream_rate * 3 + stream_rate * 9 / 10, settled);
        expect(settled, " f g", "hud: 900 ms of silence settles the tail");
        snap = ls.hud_snapshot();
        expect(snap.words.size(), 7, "hud: settled words stay on show");
        expect(!snap.settling_tail && !snap.words.back().pending && snap.decidedness == 1.f ? "settled" : "other",
               "settled", "hud: a settled tail is decided");
    }

    {
        // Decidedness stays in (0, 1] whatever confidences a backend reports: each one is clamped to [1e-6, 1] and a
        // NaN takes the floor.
        const std::vector<float> audio(stream_rate * 3, 0.1f);
        const auto decidedness_of = [&](float first, float second) {
            LiveStream ls;
            ls.apply_words(audio.data(), audio.size(), {{"a", 4000, 12000, first}, {"b", 12000, 20000, second}}, 2);
            return double(ls.hud_snapshot().decidedness);
        };
        const auto near = [](double got, double want) { return std::fabs(got - want) < 1e-6 * want + 1e-9; };
        expect(near(decidedness_of(0.25f, 1.f), 0.5) ? "0.5" : "other", "0.5", "hud: geometric mean of two words");
        expect(near(decidedness_of(std::nanf(""), 1.f), 1e-3) ? "floor" : "other", "floor", "hud: NaN confidence takes the floor");
        expect(near(decidedness_of(-3.f, 0.f), 1e-6) ? "floor" : "other", "floor", "hud: confidences at or below 0 take the floor");
        expect(decidedness_of(7.f, 1.f) == 1.0 ? "1" : "other", "1", "hud: confidences above 1 clamp to 1");
        LiveStream ls;
        ls.apply_words(audio.data(), audio.size(), {{"a", 4000, 12000, 0.9f}, {"b", 12000, 20000, 0.9f}}, 2);
        expect(ls.hud_snapshot().settling_tail ? "pending" : "done", "pending", "hud: words are pending");
        ls.finish();
        const auto snap = ls.hud_snapshot();
        expect(!snap.settling_tail && snap.decidedness == 1.f ? "done" : "pending", "done",
               "hud: finish leaves nothing pending");
    }

    {
        // Startup: the first tick is planned from 320 ms on, and a gate that stays closed keeps 2 s of pre-roll.
        expect(LiveStream::min_window, 5120, "min_window is 320 ms");
        const auto speech = [](size_t len) {
            std::vector<float> v(len);
            for (size_t i = 0; i < len; ++i)
                v[i] = 0.15f * std::sin(2.0f * 3.1415926f * 700.0f * float(i) / float(stream_rate));
            return v;
        };
        const auto voiced = speech(stream_rate);
        std::string settled;
        LiveStream early;
        expect(early.plan_tick(voiced.data(), LiveStream::min_window - 1, settled).action == LiveStream::Action::skip
                   ? "skip"
                   : "run",
               "skip", "startup: under 320 ms nothing is planned");
        expect(early.plan_tick(voiced.data(), LiveStream::min_window, settled).action == LiveStream::Action::run_words
                   ? "run"
                   : "skip",
               "run", "startup: 320 ms of speech runs the model");

        LiveStream idle;
        const std::vector<float> silence(stream_rate * 5, 0.f);
        idle.plan_tick(silence.data(), 4 * stream_rate, settled);
        expect(idle.offset(), 0, "startup: 4 s of silence is kept whole");
        idle.plan_tick(silence.data(), 4 * stream_rate + 3200, settled);
        expect(idle.offset(), 2 * stream_rate + 3200, "startup: past 4 s of silence, 2 s of pre-roll stay");

        // Stop with the gate still closed: the model double-checks anything audible in >= 200 ms.
        std::vector<float> faint(stream_rate / 2, 0.0005f);
        expect(idle.needs_finish_asr(faint.data(), faint.size()) ? "yes" : "no", "no", "stop: nothing audible, no ASR");
        faint[1000] = -0.002f;
        expect(idle.needs_finish_asr(faint.data(), faint.size()) ? "yes" : "no", "yes",
               "stop: a sample of 0.002 behind a closed gate is double-checked");
        expect(idle.needs_finish_asr(faint.data(), stream_rate / 5) ? "yes" : "no", "yes", "stop: 200 ms is enough");
        expect(idle.needs_finish_asr(faint.data(), stream_rate / 5 - 1) ? "yes" : "no", "no", "stop: under 200 ms is not");
        expect(idle.needs_finish_asr(nullptr, 0) ? "yes" : "no", "no", "stop: an empty tail needs no ASR");
    }

    {
        // A long pause is compacted without closing the gate again: 1.6 s into it the window is the 500 ms pre-roll
        // alone, the silence after it costs no evals, and speech resumes on its first tick. 3 s of speech, 14 s of
        // silence, then speech.
        expect(LiveStream::compact_pause, stream_rate * 16 / 10, "compaction: after 1.6 s of pause");
        expect(LiveStream::pre_roll, stream_rate / 2, "compaction: the pre-roll is 500 ms");
        LiveStream ls;
        std::vector<float> audio(stream_rate * 19, 0.f);
        const auto fill = [&](size_t from, size_t to) {
            for (size_t i = from; i < to; ++i)
                audio[i] = 0.15f * std::sin(2.0f * 3.1415926f * 700.0f * float(i) / float(stream_rate));
        };
        fill(0, stream_rate * 3);
        std::string settled;
        auto plan = ls.plan_tick(audio.data(), stream_rate * 3, settled);
        const std::vector<Word> words{{"a", 4000, 12000, 0.8f}, {"b", 12000, 20000, 0.8f}, {"c", 20000, 28000, 0.8f}};
        ls.apply_words(audio.data(), stream_rate * 3, words, plan.hold_words);
        expect(ls.apply_words(audio.data(), stream_rate * 3 + 1600, words, 2), "a", "compaction: agreed prefix");
        plan = ls.plan_tick(audio.data(), stream_rate * 4, settled);
        expect(settled, " b c", "compaction: the pause settles the tail");
        expect(ls.phase() == LiveStream::Phase::settled ? "settled" : "other", "settled", "compaction: an utterance pause");
        plan = ls.plan_tick(audio.data(), stream_rate * 4 + stream_rate * 6 / 10, settled);
        expect(ls.offset(), 0, "compaction: 1.5 s into the pause the utterance is still the context");
        expect(ls.agreement().committed.size(), 3, "compaction: its words are still the anchor");
        const size_t at = stream_rate * 4 + stream_rate * 7 / 10;
        plan = ls.plan_tick(audio.data(), at, settled);
        expect(ls.offset(), at - LiveStream::pre_roll, "compaction: 1.6 s into the pause the window is the pre-roll");
        expect(plan.action == LiveStream::Action::skip && settled.empty() && ls.agreement().committed.empty() &&
                       ls.last_hypothesis().empty() && ls.agreement().typed && ls.phase() == LiveStream::Phase::idle
                   ? "compacted"
                   : "other",
               "compacted", "compaction: the window starts empty, nothing is typed, and the session stays typed");
        // Silence goes on: every tick is skipped, however little audio it adds, and the window slides with it.
        size_t runs = 0;
        runs += ls.plan_tick(audio.data() + ls.offset(), at + 160 - ls.offset(), settled).action != LiveStream::Action::skip;
        size_t last = at + 160;
        for (size_t end = at + 3200; end <= stream_rate * 18; last = end, end += 3200)
            runs += ls.plan_tick(audio.data() + ls.offset(), end - ls.offset(), settled).action != LiveStream::Action::skip;
        expect(runs, 0, "compaction: silence after it costs no evals");
        expect(ls.offset(), last - LiveStream::pre_roll, "compaction: the pre-roll slides with the silence");
        expect(ls.needs_finish_asr(audio.data() + ls.offset(), stream_rate * 18 - ls.offset()) ? "yes" : "no", "no",
               "compaction: a stop in the silence needs no ASR");
        // Speech resumes at 18 s: the first tick holding 200 ms of it runs the model.
        fill(stream_rate * 18, audio.size());
        const size_t resumed = stream_rate * 18 + 3200;
        plan = ls.plan_tick(audio.data() + ls.offset(), resumed - ls.offset(), settled);
        expect(plan.action == LiveStream::Action::run_words && plan.hold_words == LiveStream::active_hold ? "run" : "skip",
               "run", "compaction: speech resumes on its first tick");
        expect(ls.offset(), last - LiveStream::pre_roll, "compaction: resumed speech starts behind the pre-roll");
        expect(ls.needs_finish_asr(audio.data() + ls.offset(), resumed - ls.offset()) ? "yes" : "no", "yes",
               "compaction: a stop in resumed speech runs the final ASR");
    }

    {
        // Agreement::pending_runs: with min_runs 3 a word is typed once three transcripts in a row had it, and a
        // changed word restarts the count for itself and every word after it.
        const auto timed = [](std::initializer_list<const char *> texts) {
            std::vector<Word> words;
            for (const char *t : texts)
                words.push_back({t, words.size() * 8000, (words.size() + 1) * 8000, 0.9f});
            return words;
        };
        const auto runs = [](const Agreement &s) {
            std::string out;
            for (const uint32_t r : s.pending_runs)
                out += std::to_string(r);
            return out;
        };
        Agreement s;
        expect(commit(s, timed({"a", "b", "c"}), 1, 3), "", "runs: first transcript");
        expect(runs(s), "111", "runs: every pending word was seen once");
        expect(commit(s, timed({"a", "b", "c", "d"}), 1, 3), "", "runs: two transcripts are not three");
        expect(runs(s), "2221", "runs: repeated words count up, a new word starts at 1");
        expect(commit(s, timed({"a", "b", "x", "d", "e"}), 1, 3), "a b", "runs: three transcripts type the agreed prefix");
        expect(s.pending.size() == 3 && s.pending[0] == "x" ? runs(s) : "other", "111",
               "runs: a changed word restarts itself and the words after it");
        expect(commit(s, timed({"a", "b", "x", "d", "e"}), 1, 3), "", "runs: the changed words need three again");
        expect(runs(s), "222", "runs: the changed words count up");
        expect(commit(s, timed({"a", "b", "x", "d", "e", "f"}), 1, 3), " x d e", "runs: typed on their third transcript");
        expect(runs(s), "1", "runs: only the new word is pending");

        // A word kept back by the hold keeps its run and is typed as soon as the hold lets go of it.
        Agreement held;
        commit(held, timed({"p", "q"}), 1, 3);
        commit(held, timed({"p", "q"}), 1, 3);
        expect(commit(held, timed({"p", "q"}), 1, 3), "p", "runs: the held last word is not typed");
        expect(runs(held), "3", "runs: the held word keeps its run");
        expect(commit(held, timed({"p", "q", "r"}), 1, 3), " q", "runs: the held word is typed once another follows");
        expect(commit(held, timed({"p", "q", "r"}), 0, 2), " r", "runs: two transcripts are enough with min_runs 2");
        expect(runs(held), "", "runs: nothing pending, no runs");

        Agreement two;
        commit(two, timed({"a", "b"}), 1);
        expect(commit(two, timed({"a", "b"}), 1), "a", "runs: min_runs defaults to LocalAgreement-2");
        flush(two, "a b");
        expect(two.pending_runs.size(), 0, "runs: flush clears them");
    }

    {
        // Active speech: the tick is 80 ms (one 8x encoder frame); non-sure words need three agreeing transcripts and
        // 400 ms right horizon, while sure words (>= 0.90 confidence, >= 0.35 margin, >= 0.90 follower) need two
        // transcripts and 160 ms fast horizon.
        expect(LiveStream::live_tick_ms, 80, "live tick is 80 ms");
        expect(LiveStream::right_horizon, stream_rate * 40 / 100, "right horizon is 400 ms");
        expect(LiveStream::fast_horizon, stream_rate * 16 / 100, "fast horizon is 160 ms");
        expect(LiveStream::active_agreement, 3, "active speech needs three transcripts for non-sure words");
        expect(LiveStream::fast_agreement, 2, "a sure word needs two transcripts");
        expect(LiveStream::fast_confidence == 0.90f ? "0.90" : std::to_string(LiveStream::fast_confidence), "0.90",
               "fast confidence is 0.90");
        expect(LiveStream::fast_margin == 0.35f ? "0.35" : std::to_string(LiveStream::fast_margin), "0.35",
               "fast margin is 0.35");
        expect(LiveStream::follower_confidence == 0.90f ? "0.90" : std::to_string(LiveStream::follower_confidence),
               "0.90", "follower confidence is 0.90");
        expect(LiveStream::timed_context, stream_rate * 22 / 10, "timed context is 2.2 s");
        expect(LiveStream::min_bucket_context, stream_rate * 18 / 10, "min bucket context is 1.8 s");
        expect(LiveStream::tail_release_age, stream_rate * 56 / 100, "tail release age is 560 ms");
        expect(LiveStream::tail_release_runs, 5, "tail release runs is 5");
        const size_t len = stream_rate * 3; // right from 41600, fast from 45440
        std::vector<float> audio(len + stream_rate, 0.f);
        for (size_t i = 0; i < len; ++i)
            audio[i] = 0.15f * std::sin(2.0f * 3.1415926f * 700.0f * float(i) / float(stream_rate));
        // The text typed by `ticks` identical active ticks together; c, d and e end inside the right horizon.
        const auto typed_by = [&](size_t ticks, float c_conf, float d_conf, float e_conf, size_t d_end) {
            const std::vector<Word> words{{"a", 4000, 12000, 0.95f},   {"b", 12000, 20000, 0.95f},
                                          {"c", 36000, 43000, c_conf}, {"d", 43000, d_end, d_conf},
                                          {"e", d_end, 47900, e_conf}};
            LiveStream ls;
            std::string settled;
            const auto plan = ls.plan_tick(audio.data(), len, settled);
            expect(plan.active_speech && plan.hold_words == LiveStream::active_hold ? "active" : "other", "active",
                   "horizon: speech up to the window's end is active");
            expect(ls.apply_words(audio.data(), len, words, plan.hold_words), "", "horizon: first transcript");
            std::string typed;
            for (size_t step = 1; step < ticks; ++step)
                typed += ls.apply_words(audio.data(), len, words, plan.hold_words);
            return typed;
        };
        const auto second_tick = [&](float c_conf, float d_conf, float e_conf, size_t d_end) {
            return typed_by(2, c_conf, d_conf, e_conf, d_end);
        };
        // A sure word (a to d here; e has no word after it) commits up to the 160 ms fast horizon on 2 transcripts.
        expect(second_tick(0.92f, 0.92f, 0.92f, 45000), "a b c d", "fast commit: confident words 160 ms back are typed");
        expect(second_tick(0.92f, 0.92f, 0.92f, 46000), "a b c", "fast commit: a word inside the fast horizon is held");
        expect(second_tick(0.92f, 0.92f, 0.5f, 45000), "a b c", "fast commit: a word before an unsure one is held");
        expect(second_tick(0.92f, 0.5f, 0.92f, 45000), "a b", "fast commit: an unsure word holds itself and the one before");
        expect(second_tick(0.5f, 0.92f, 0.92f, 45000), "a b", "fast commit: nothing is typed past a held word");
        expect(second_tick(0.89f, 0.92f, 0.92f, 45000), "a b", "fast commit: 0.89 is not confident, holding inside right horizon");
        // Outside right_horizon, a non-sure word (0.80) waits for active_agreement (3 ticks) rather than committing on tick 2.
        {
            const std::vector<Word> non_sure{{"a", 4000, 12000, 0.95f},
                                             {"mid", 34000, 40000, 0.80f},
                                             {"tail", 40000, 47000, 0.95f}};
            LiveStream ns;
            expect(ns.apply_words(audio.data(), len, non_sure, 1), "", "non-sure: tick 1 pending");
            expect(ns.apply_words(audio.data(), len, non_sure, 1), "a", "non-sure: tick 2 holds 0.80 word inside 880 ms");
            expect(ns.apply_words(audio.data(), len, non_sure, 1), " mid", "non-sure: tick 3 commits 0.80 word");
        }

        // Regression: revising the last committed word when an identical function word ("an") appeared 6 words
        // earlier (>640 ms before frontier) must align by timestamp rather than re-typing the 6-word phrase.
        {
            Agreement s;
            const std::vector<Word> t1{
                {"an", 4000, 8000, 0.95f},       {"idea", 8000, 14000, 0.95f},  {"if", 14000, 18000, 0.95f},
                {"we", 18000, 22000, 0.95f},     {"have", 22000, 28000, 0.95f}, {"an", 28000, 34000, 0.90f},
                {"unlimited", 34000, 42000, 0.9f}};
            commit(s, t1, 1);
            expect(commit(s, t1, 1), "an idea if we have an", "timestamp anchor: initial phrase committed");
            const std::vector<Word> t2{
                {"an", 4000, 8000, 0.95f},       {"idea", 8000, 14000, 0.95f},  {"if", 14000, 18000, 0.95f},
                {"we", 18000, 22000, 0.95f},     {"have", 22000, 28000, 0.95f}, {"a", 28000, 34000, 0.90f},
                {"unlimited", 34000, 42000, 0.95f}, {"concept", 42000, 47000, 0.95f}};
            expect(commit(s, t2, 1), " unlimited", "timestamp anchor: revised tail word aligns by timestamp without back-jumping to earlier 'an'");
            expect(commit(s, t2, 0), " concept", "timestamp anchor: continues cleanly with zero duplicate words");
        }

        // A word pause is not active speech: two transcripts agree and every word is typed, the last one without its
        // punctuation, which follows when the pause has become an utterance pause.
        const std::vector<Word> words{{"a", 4000, 12000, 0.5f}, {"b", 12000, 20000, 0.5f}, {"c", 36000, 43000, 0.5f},
                                      {"d", 43000, 44000, 0.5f}, {"e.", 44000, 47000, 0.5f}};
        LiveStream ls;
        std::string settled;
        auto plan = ls.plan_tick(audio.data(), len, settled);
        expect(ls.apply_words(audio.data(), len, words, plan.hold_words), "", "clause: first transcript");
        const size_t clause_len = len + stream_rate * 65 / 100;
        plan = ls.plan_tick(audio.data(), clause_len, settled);
        expect(!plan.active_speech && plan.hold_words == 0 ? "pause" : "other", "pause", "word pause: 650 ms of silence");
        expect(ls.apply_words(audio.data(), clause_len, words, plan.hold_words), "a b c d e",
               "word pause: the second transcript types every word, the last without its period");
        expect(ls.phase() == LiveStream::Phase::paused && ls.agreement().open_tail ? "open" : "other", "open",
               "word pause: the period is held back");
        plan = ls.plan_tick(audio.data(), clause_len + 1600, settled);
        expect(plan.action == LiveStream::Action::skip && settled.empty() ? "skip" : "run", "skip",
               "word pause: the pause is not transcribed again");
        plan = ls.plan_tick(audio.data(), len + stream_rate * 9 / 10, settled);
        expect(settled, ".", "word pause: the utterance pause types the period");
        expect(ls.hud_snapshot().words.back().text, "e.", "word pause: the HUD shows the period on its word");
        expect(ls.finish(), "", "word pause: nothing is left for the stop");
    }

    {
        // A transcript that drops untyped words leaves nothing pending, yet the speech was heard: the stop must run
        // the final pass instead of taking the session for settled.
        LiveStream ls;
        std::vector<float> audio(stream_rate * 3);
        for (size_t i = 0; i < audio.size(); ++i)
            audio[i] = 0.15f * std::sin(2.0f * 3.1415926f * 700.0f * float(i) / float(stream_rate));
        std::string settled;
        ls.plan_tick(audio.data(), audio.size(), settled);
        std::vector<Word> words{{"a", 4000, 12000, 0.95f},  {"b", 12000, 20000, 0.95f}, {"c", 20000, 28000, 0.95f},
                                {"d", 28000, 34000, 0.95f}, {"e", 34000, 38000, 0.95f}, {"f", 38000, 42000, 0.95f},
                                {"g", 42000, 46000, 0.95f}};
        ls.apply_words(audio.data(), audio.size(), words, 2);
        expect(ls.apply_words(audio.data(), audio.size(), words, 2), "a b c d e", "dropped tail: agreed prefix");
        words.resize(5);
        expect(ls.apply_words(audio.data(), audio.size(), words, 2), "", "dropped tail: the shorter transcript types nothing");
        expect(ls.hud_pending(), "", "dropped tail: nothing is pending");
        expect(ls.needs_finish_asr(audio.data(), audio.size()) ? "yes" : "no", "yes",
               "dropped tail: the final pass still runs");
        // A pause settles the session and nothing is said in it; the dropped words still get their final pass, and
        // the window that holds them is kept for it.
        audio.resize(stream_rate * 6, 0.f);
        ls.plan_tick(audio.data(), stream_rate * 4 + 3200, settled);
        expect(ls.phase() == LiveStream::Phase::settled ? "settled" : "other", "settled", "dropped tail: the pause settles");
        ls.plan_tick(audio.data(), audio.size(), settled);
        expect(ls.phase() == LiveStream::Phase::settled && ls.offset() == 0 ? "kept" : "compacted", "kept",
               "dropped tail: the window is kept past the compaction pause");
        expect(ls.needs_finish_asr(audio.data(), audio.size()) ? "yes" : "no", "yes",
               "dropped tail: the final pass runs after a settled pause too");
        expect(ls.finish("a b c d e f g"), " f g", "dropped tail: and types the words");
    }

    // The cases below run whole sessions tick by tick through step() and finish_with(), the path of the daemon and of
    // eval-stream, against a model that hears every word lying wholly in its window.
    for (const float noise : {0.f, 0.00316f}) {     // digital silence and -50 dBFS stationary room noise
        for (const size_t pause_s : {size_t(3), size_t(6)}) {
            // A short utterance (three words: too few for the timestamp trim), a pause of 3 s or 6 s, resumed speech.
            // Every word is typed once, the last word of each utterance within 600 ms of its end and its period when
            // the pause has become an utterance pause; the pause costs no model pass once it has settled; and speech
            // resumes in an empty window behind the pre-roll, small enough for the 2.56 s encoder bucket.
            const std::string name = std::string(noise > 0.f ? "fan noise" : "silence") + ", " + std::to_string(pause_s) + " s pause: ";
            const auto what = [&](const char *text) { return name + text; };
            const size_t sr = stream_rate, first_end = sr * 13 / 10, second = first_end + pause_s * sr;
            const std::vector<Word> spoken{
                {"Open", sr * 3 / 10, sr * 6 / 10, 0.95f},
                {"the", sr * 6 / 10, sr * 8 / 10, 0.95f},
                {"window.", sr * 8 / 10, first_end, 0.95f},
                {"Then", second, second + sr * 3 / 10, 0.95f},
                {"we", second + sr * 3 / 10, second + sr * 5 / 10, 0.95f},
                {"walked.", second + sr * 5 / 10, second + sr * 11 / 10, 0.95f},
            };
            const size_t second_end = second + sr * 11 / 10, total = second_end + 2 * sr;
            const auto audio = record(spoken, total, noise);
            const auto model = [&](size_t off, size_t end) { return heard(spoken, off, end); };
            LiveStream ls;
            const auto first = drive(ls, audio, 0, first_end + sr, model);
            expect(first.typed, "Open the window.", what("the first utterance is typed").c_str());
            const size_t word_at = typed_at(first, " window"), period_at = typed_at(first, ".");
            expect(word_at > 0 && word_at <= first_end + sr * 6 / 10 ? "prompt" : "late", "prompt",
                   what("the last word is typed within 600 ms of its end").c_str());
            expect(period_at >= first_end + LiveStream::utterance_pause && period_at <= first_end + sr ? "settled" : "other",
                   "settled", what("its period follows at the utterance pause").c_str());
            expect(ls.phase() == LiveStream::Phase::settled ? "settled" : "other", "settled", what("the pause settles").c_str());
            const auto rest = drive(ls, audio, first_end + sr, second, model);
            expect(rest.typed, "", what("the pause types nothing").c_str());
            expect(rest.evals, 0, what("a settled pause costs no model pass").c_str());
            const size_t rest_end = (first_end + sr) + ((second - (first_end + sr)) / tick) * tick;
            expect(ls.phase() == LiveStream::Phase::idle && ls.agreement().committed.empty() && ls.agreement().typed &&
                           rest_end - ls.offset() == LiveStream::pre_roll
                       ? "compacted"
                       : "other",
                   "compacted", what("the pause is compacted to the pre-roll").c_str());
            size_t longest = 0;
            const auto resumed = drive(ls, audio, second, total, [&](size_t off, size_t end) {
                longest = std::max(longest, end - off);
                return heard(spoken, off, end);
            });
            expect(resumed.typed, " Then we walked.", what("resumed speech is typed once").c_str());
            expect(longest <= sr * 232 / 100 ? "small" : "large", "small",
                   what("resumed speech is transcribed in windows of at most 2.32 s").c_str());
            const size_t resumed_at = typed_at(resumed, " walked");
            expect(resumed_at > 0 && resumed_at <= second_end + sr * 6 / 10 ? "prompt" : "late", "prompt",
                   what("the last resumed word is typed within 600 ms of its end").c_str());
            size_t passes = 0;
            const auto last = ls.finish_with(audio.data() + ls.offset(), total - ls.offset(),
                                             [&](const std::vector<float> &, LiveStream::Pass) {
                                                 ++passes;
                                                 return std::vector<Word>();
                                             });
            expect(last.typed.empty() && passes == 0 ? "done" : "other", "done", what("the stop has nothing left to type").c_str());
        }
    }

    {
        // A noisy room before the first word: the noise opens the gate, the model finds no word in it, and after
        // 900 ms of it the session idles on the pre-roll until speech stands out of the noise.
        const size_t sr = stream_rate, start = 5 * sr;
        const std::vector<Word> spoken{{"Hello", start, start + sr * 4 / 10, 0.95f}, {"there.", start + sr * 4 / 10, start + sr, 0.95f}};
        const auto audio = record(spoken, start + 3 * sr, 0.00316f);
        const auto model = [&](size_t off, size_t end) { return heard(spoken, off, end); };
        LiveStream ls;
        const auto noise = drive(ls, audio, 0, start, model);
        expect(noise.typed, "", "noisy start: noise types nothing");
        expect(noise.evals > 0 && noise.evals <= 6 ? "few" : "many", "few", "noisy start: the model hears 900 ms of the noise");
        const size_t noise_end = (start / tick) * tick;
        expect(ls.phase() == LiveStream::Phase::idle && noise_end - ls.offset() == LiveStream::pre_roll ? "idle" : "other", "idle",
               "noisy start: then the session idles on the pre-roll");
        expect(drive(ls, audio, start, audio.size(), model).typed, "Hello there.", "noisy start: speech is typed");
    }

    {
        // A pause too short to end the utterance: the last word is typed at the word pause without its period, and
        // what the model makes of it once speech has resumed decides the punctuation.
        const size_t sr = stream_rate, first_end = sr * 13 / 10, second = first_end + sr * 7 / 10;
        const auto session = [&](const char *before, const char *after) {
            // The model hears "while." as long as the audio ends in the pause, and `before` once "and" has followed.
            const std::vector<Word> spoken{
                {"for", sr * 3 / 10, sr * 6 / 10, 0.95f}, {"a", sr * 6 / 10, sr * 8 / 10, 0.95f},
                {"while.", sr * 8 / 10, first_end, 0.95f}, {after, second, second + sr * 3 / 10, 0.95f},
                {"I", second + sr * 3 / 10, second + sr * 5 / 10, 0.95f}, {"think.", second + sr * 5 / 10, second + sr, 0.95f},
            };
            const auto audio = record(spoken, second + 3 * sr);
            LiveStream ls;
            const auto d = drive(ls, audio, 0, audio.size(), [&](size_t off, size_t end) {
                auto words = heard(spoken, off, end);
                if (words.size() > 3)
                    words[2].text = before;
                return words;
            });
            expect(typed_at(d, " while") > 0 && typed_at(d, " while") <= first_end + sr * 6 / 10 ? "prompt" : "late", "prompt",
                   "open tail: the word before a short pause is typed at the word pause");
            return d.typed;
        };
        expect(session("while", "and"), "for a while and I think.", "open tail: a breath does not end the sentence");
        expect(session("while,", "and"), "for a while, and I think.", "open tail: the newest punctuation is typed");
        expect(session("while.", "And"), "for a while. And I think.", "open tail: a sentence end the model keeps is typed");
    }

    {
        // Anchor loss. Five words are typed, two held. A transcript that has lost the typed words types nothing and
        // changes nothing for up to two ticks; from the third on the session recovers instead of waiting for ever.
        const size_t len = stream_rate * 3;
        std::vector<float> audio(len + stream_rate * 2);
        for (size_t i = 0; i < audio.size(); ++i)
            audio[i] = 0.15f * std::sin(2.0f * 3.1415926f * 700.0f * float(i) / float(stream_rate));
        const std::vector<Word> good{
            {"a", 4000, 12000, 0.95f},  {"b", 12000, 20000, 0.95f}, {"c", 20000, 28000, 0.95f}, {"d", 28000, 34000, 0.95f},
            {"e", 34000, 38000, 0.95f}, {"f", 38000, 42000, 0.95f}, {"g", 42000, 46000, 0.95f},
        };
        const auto typed_five = [&](LiveStream &ls) {
            std::string settled;
            ls.plan_tick(audio.data(), len, settled);
            ls.apply_words(audio.data(), len, good, 2);
            expect(ls.apply_words(audio.data(), len, good, 2), "a b c d e", "anchor recovery: agreed prefix");
        };
        std::vector<Word> more = good;
        more.push_back({"h", 46000, 50000, 0.95f});
        more.push_back({"i", 50000, 54000, 0.95f});
        more.push_back({"j", 54000, 58000, 0.95f});
        {
            // A prefix dropped for two ticks comes back: typing goes on where it was, nothing is typed twice.
            LiveStream ls;
            typed_five(ls);
            const std::vector<Word> dropped(good.begin() + 5, good.end());
            expect(ls.apply_words(audio.data(), len, dropped, 2), "", "anchor recovery: a dropped prefix types nothing");
            expect(ls.apply_words(audio.data(), len, dropped, 2), "", "anchor recovery: nor does a second one");
            expect(ls.hud_pending(), "f g", "anchor recovery: the held words survive two glitches");
            expect(ls.offset(), 0, "anchor recovery: and so does the window");
            expect(ls.apply_words(audio.data(), len + stream_rate, more, 2), " f g", "anchor recovery: the prefix is back");
            expect(ls.finish("a b c d e f g h i j."), " h i j.", "anchor recovery: nothing was typed twice");
        }
        {
            // The model has rewritten the typed words for good (and the held ones with them): after three ticks the
            // words it now has in the typed audio stand for the typed ones, and typing goes on behind them.
            LiveStream ls;
            typed_five(ls);
            std::vector<Word> rewritten = more;
            for (size_t i = 0; i < 7; ++i)
                rewritten[i].text = "r" + std::to_string(i);
            const size_t end = len + stream_rate;
            expect(ls.apply_words(audio.data(), end, rewritten, 2), "", "anchor recovery: a rewrite types nothing");
            expect(ls.apply_words(audio.data(), end, rewritten, 2), "", "anchor recovery: nor the second time");
            expect(ls.apply_words(audio.data(), end, rewritten, 2), "", "anchor recovery: the third one is realigned");
            expect(ls.agreement().committed.size(), 5, "anchor recovery: five words lie in the typed audio");
            expect(ls.agreement().committed.back(), "r4", "anchor recovery: they are the anchor now");
            expect(ls.hud_pending(), "r5 r6 h i j", "anchor recovery: the words behind them are untyped");
            expect(ls.offset(), 0, "anchor recovery: the window is kept");
            expect(ls.apply_words(audio.data(), end, rewritten, 2), " r5 r6 h", "anchor recovery: typing goes on");
            expect(ls.finish("r0 r1 r2 r3 r4 r5 r6 h i j."), " i j.", "anchor recovery: no typed word is typed again");
        }
        {
            // The model has dropped the typed speech for good: no word places the rest, so the window is cut behind
            // the typed audio. What is left is typed once, and the typed words cannot come back.
            LiveStream ls;
            typed_five(ls);
            const std::vector<Word> dropped(more.begin() + 5, more.end());
            const size_t end = len + stream_rate;
            ls.apply_words(audio.data(), end, dropped, 2);
            ls.apply_words(audio.data(), end, dropped, 2);
            expect(ls.apply_words(audio.data(), end, dropped, 2), "", "anchor recovery: the cut types nothing");
            expect(ls.offset(), 38000, "anchor recovery: the window starts behind the typed audio");
            expect(ls.agreement().committed.size() + ls.agreement().pending.size(), 0, "anchor recovery: and starts empty");
            expect(ls.needs_finish_asr(audio.data() + ls.offset(), end - ls.offset()) ? "yes" : "no", "yes",
                   "anchor recovery: a stop right after the cut transcribes what is left");
            std::vector<Word> left = dropped;
            for (auto &w : left) {
                w.start_sample -= 38000;
                w.end_sample -= 38000;
            }
            std::string typed;
            for (int i = 0; i < 3; ++i)
                typed += ls.apply_words(audio.data() + ls.offset(), end - ls.offset(), left, 2);
            expect(typed, " f g h", "anchor recovery: untyped speech is typed once after the cut");
            expect(ls.finish("f g h i j."), " i j.", "anchor recovery: the stop types the rest");
        }
        {
            // A transcript without any word is no rewrite: it never counts towards a recovery.
            LiveStream ls;
            typed_five(ls);
            for (int i = 0; i < 10; ++i)
                expect(ls.apply_words(audio.data(), len, {}, 2), "", "anchor recovery: an empty transcript types nothing");
            expect(ls.offset(), 0, "anchor recovery: empty transcripts cut nothing");
            expect(ls.agreement().committed.size(), 5, "anchor recovery: and keep the anchor");
            expect(ls.hud_pending(), "f g", "anchor recovery: and the held words");
        }
    }

    {
        // Stop right after the last word. The final pass runs on the conditioned tail (240 ms of zeros behind it); a
        // final transcript that stops short of the held words without having heard more than the transcript that
        // held them swallows nothing.
        const size_t len = stream_rate * 3;
        std::vector<float> audio(len + stream_rate / 2);
        for (size_t i = 0; i < audio.size(); ++i)
            audio[i] = 0.15f * std::sin(2.0f * 3.1415926f * 700.0f * float(i) / float(stream_rate));
        const std::vector<Word> good{
            {"a", 4000, 12000, 0.95f},  {"b", 12000, 20000, 0.95f}, {"c", 20000, 28000, 0.95f}, {"d", 28000, 34000, 0.95f},
            {"e", 34000, 38000, 0.95f}, {"f", 38000, 42000, 0.95f}, {"g.", 42000, 46000, 0.95f},
        };
        // What the stop types when `tail_len` samples are recorded and the final pass returns the first `n` words
        // of `final_words`.
        const auto stop = [&](size_t tail_len, std::vector<Word> final_words, size_t n) {
            LiveStream ls;
            std::string settled;
            ls.plan_tick(audio.data(), len, settled);
            ls.apply_words(audio.data(), len, good, 2);
            expect(ls.apply_words(audio.data(), len, good, 2), "a b c d e", "stop: agreed prefix");
            final_words.resize(n);
            size_t passes = 0;
            const auto last = ls.finish_with(audio.data(), tail_len, [&](const std::vector<float> &samples, LiveStream::Pass pass) {
                ++passes;
                expect(pass == LiveStream::Pass::finish ? "finish" : "other", "finish", "stop: the pass is the final one");
                expect(samples.size(), tail_len + stream_rate * 240 / 1000, "stop: the final pass gets the landing pad");
                expect(samples.back() == 0.f && std::fabs(samples[tail_len - 1]) < 1e-4f &&
                               samples[tail_len / 2] == audio[tail_len / 2]
                           ? "faded"
                           : "raw",
                       "faded", "stop: the final pass gets the tail faded out");
                return final_words;
            });
            expect(passes, 1, "stop: held words get a final pass");
            expect(last.action == LiveStream::Action::run_words ? "ran" : "skipped", "ran", "stop: the step tells so");
            expect(ls.hud_pending(), "", "stop: nothing stays pending");
            return last.typed;
        };
        expect(stop(len, good, 7), " f g.", "stop: a final transcript with the held words types them");
        expect(stop(len, good, 6), " f g.", "stop: a final transcript without the last word does not swallow it");
        expect(stop(len, good, 5), " f g.", "stop: nor does one that ends with the typed words");
        expect(stop(len, good, 0), " f g.", "stop: nor an empty one");
        expect(stop(len + 1600, good, 6), " f", "stop: 100 ms of active speech is new speech and final transcript is believed");
        {
            // 100 ms of trailing silence after g. ended is no new speech: held word survives omission.
            std::vector<float> quiet_after = audio;
            std::fill(quiet_after.begin() + 46000, quiet_after.end(), 0.f);
            LiveStream ls;
            std::string settled;
            ls.plan_tick(quiet_after.data(), len, settled);
            ls.apply_words(quiet_after.data(), len, good, 2);
            expect(ls.apply_words(quiet_after.data(), len, good, 2), "a b c d e", "stop quiet tail: agreed prefix");
            std::vector<Word> short_final(good.begin(), good.begin() + 6);
            const auto last = ls.finish_with(quiet_after.data(), len + 1600,
                                             [&](const std::vector<float> &, LiveStream::Pass) { return short_final; });
            expect(last.typed, " f g.", "stop: 100 ms of silent audio is no new speech");
        }
        std::vector<Word> revised = good;
        revised[5].text = "eff";
        expect(stop(len, revised, 6), " eff", "stop: a final transcript that replaces a held word is a revision");
        revised[6].text = "gee";
        expect(stop(len, revised, 7), " eff gee", "stop: and so is one of the same length");
        expect(stop(len + stream_rate / 2, good, 6), " f", "stop: a final transcript that heard 500 ms more is believed");
        std::vector<Word> longer = good;
        longer.push_back({"h", 46000, 50000, 0.8f});
        expect(stop(len + stream_rate / 2, longer, 8), " f g. h", "stop: new speech is typed");
    }

    {
        // Stop in a word pause: the last word is typed already, the stop types its period without a model pass.
        const size_t sr = stream_rate;
        const std::vector<Word> spoken{{"Hello", sr * 3 / 10, sr * 7 / 10, 0.95f}, {"world.", sr * 7 / 10, sr * 12 / 10, 0.95f}};
        const auto audio = record(spoken, 3 * sr);
        const auto model = [&](size_t off, size_t end) { return heard(spoken, off, end); };
        LiveStream ls;
        const size_t stop_at = sr * 12 / 10 + sr * 6 / 10;
        expect(drive(ls, audio, 0, stop_at, model).typed, "Hello world", "stop in a word pause: the word is typed");
        expect(ls.phase() == LiveStream::Phase::paused ? "paused" : "other", "paused", "stop in a word pause: paused");
        size_t passes = 0;
        const auto last = ls.finish_with(audio.data(), stop_at, [&](const std::vector<float> &, LiveStream::Pass) {
            ++passes;
            return std::vector<Word>();
        });
        expect(last.typed, ".", "stop in a word pause: the stop types the period");
        expect(passes, 0, "stop in a word pause: without a model pass");
    }

    {
        // Unified dictate::audio::* constants, tick scheduler, and stream rebase.
        static_assert(audio::sample_rate == sample_rate && audio::sample_rate == stream_rate);
        static_assert(audio::live_tick_ms == LiveStream::live_tick_ms);
        static_assert(audio::live_tick_samples == audio::sample_rate * audio::live_tick_ms / 1000);
        static_assert(audio::capture_buffer_samples == audio::sample_rate * audio::capture_buffer_ms / 1000);
        static_assert(audio::speech_gate_rms > 0.0 && audio::speech_gate_rms < audio::ambient_ceiling_rms);
        static_assert(audio::window_cap_samples > window_limit);

        expect(LiveStream::next_tick_sample(audio::live_tick_samples, audio::live_tick_samples),
               2 * audio::live_tick_samples, "next_tick_sample: on-time tick advances by one tick");
        expect(LiveStream::next_tick_sample(audio::live_tick_samples, audio::live_tick_samples + 400),
               2 * audio::live_tick_samples, "next_tick_sample: slightly ahead keeps regular cadence");
        expect(LiveStream::next_tick_sample(audio::live_tick_samples, audio::live_tick_samples + audio::live_tick_samples / 2),
               2 * audio::live_tick_samples, "next_tick_sample: half-tick boundary matches regular cadence");
        expect(LiveStream::next_tick_sample(audio::live_tick_samples, 5000),
               5000 + audio::live_tick_samples / 2, "next_tick_sample: lagging model schedules half tick ahead");

        LiveStream rebased;
        rebased.rebase(128000);
        expect(rebased.offset(), 128000, "rebase advances listening offset");
        rebased.rebase(64000);
        expect(rebased.offset(), 128000, "rebase never moves backward");
    }

    {
        // Speech is taken up again after a long pause, whatever the room did in it.
        uint32_t seed = 2026;
        const auto uniform = [&seed] { // in [-sqrt(3), sqrt(3)): unit RMS
            seed = seed * 1664525u + 1013904223u;
            return 1.7320508f * (float(seed >> 8) / 8388608.f - 1.f);
        };
        // Words as a microphone at arm's length hears them: a 300 Hz voice in 4 Hz syllables that peaks at `peak`.
        const auto speak = [](std::vector<float> &audio, const std::vector<Word> &words, float peak) {
            for (const auto &w : words)
                for (size_t i = w.start_sample; i < w.end_sample; ++i) {
                    const float time = float(i - w.start_sample) / float(stream_rate);
                    audio[i] += peak * std::sin(2.f * 3.1415926f * 300.f * time) *
                                (0.5f - 0.5f * std::cos(2.f * 3.1415926f * 4.f * time));
                }
        };
        const auto words_at = [](size_t from, std::initializer_list<const char *> texts) {
            std::vector<Word> words;
            for (const char *text : texts) {
                words.push_back({text, from, from + stream_rate / 2, 0.95f});
                from += stream_rate * 3 / 4;
            }
            return words;
        };
        const size_t pause_from = stream_rate * 3, resume = stream_rate * 15, n = stream_rate * 20;
        auto spoken = words_at(stream_rate / 2, {"a", "b", "c"});
        const auto later = words_at(resume, {"d", "e", "f"});
        spoken.insert(spoken.end(), later.begin(), later.end());
        const auto model = [&](size_t off, size_t end) { return heard(spoken, off, end); };

        {
            // Speech 12 dB above a -50 dBFS fan that grows 3 dB louder during the 12 s pause. The pause is one
            // although the speech is not 15 dB above the fan: it ends the utterance, costs no model pass, and the
            // words after it are typed as they are spoken.
            std::vector<float> audio(n);
            for (size_t i = 0; i < n; ++i) {
                const float drift = i < pause_from ? 0.f : std::min(1.f, float(i - pause_from) / float(resume - pause_from));
                audio[i] = 0.00316f * std::pow(10.f, 3.f * drift / 20.f) * uniform();
            }
            speak(audio, spoken, 0.03f); // -38 dBFS RMS
            LiveStream ls;
            const auto first = drive(ls, audio, 0, pause_from + stream_rate * 2, model);
            expect(first.typed, "a b c", "near noise: the pause types the utterance");
            expect(ls.phase() == LiveStream::Phase::idle ? "idle" : "other", "idle", "near noise: a pause 12 dB under the speech is one");
            const auto pause = drive(ls, audio, pause_from + stream_rate * 2, resume, model);
            expect(pause.evals, 0, "near noise: the pause costs no model pass, drifting fan or not");
            const auto second = drive(ls, audio, resume, n, model);
            expect(second.typed, " d e f", "near noise: the words after the pause are typed");
            expect(typed_at(second, " d") != 0 && typed_at(second, " d") <= resume + stream_rate * 3 / 2 ? "prompt" : "late",
                   "prompt", "near noise: speech is taken up again within its second word");
        }

        {
            // The floor of a pause taken from a sound that ends: a -46 dBFS fan runs for the first 4 s of the pause,
            // then the room is left with -56 dBFS noise that is not steady (it swells five times a second). The floor
            // comes down with the room, so quiet speech (-45 dBFS, under the fan) opens the gate again.
            std::vector<float> audio(n);
            const size_t fan_until = stream_rate * 7;
            for (size_t i = 0; i < n; ++i) {
                const float swell = 1.f - 0.8f * std::cos(2.f * 3.1415926f * 5.f * float(i) / float(stream_rate));
                audio[i] = (i < pause_from ? 0.0004f : i < fan_until ? 0.005f : 0.0016f / 1.149f * swell) * uniform();
            }
            const auto loud = words_at(stream_rate / 2, {"a", "b", "c"});
            for (const auto &w : loud)
                for (size_t i = w.start_sample; i < w.end_sample; ++i)
                    audio[i] += 0.15f * std::sin(2.0f * 3.1415926f * 700.0f * float(i) / float(stream_rate));
            speak(audio, later, 0.011f);
            LiveStream ls;
            const auto first = drive(ls, audio, 0, fan_until, model);
            expect(first.typed, "a b c", "falling floor: the pause under the fan types the utterance");
            expect(ls.phase() == LiveStream::Phase::idle ? "idle" : "other", "idle", "falling floor: the fan is a pause");
            const auto pause = drive(ls, audio, fan_until, resume, model);
            expect(pause.evals, 0, "falling floor: the room after the fan costs no model pass");
            const auto second = drive(ls, audio, resume, n, model);
            expect(second.evals > 0 ? "heard" : "deaf", "heard", "falling floor: quiet speech opens the gate after the fan");
            // A room that is not steady is no pause to tell the last word by: it is typed when the session stops.
            const auto last = ls.finish_with(audio.data() + ls.offset(), n - ls.offset(),
                                             [&](const std::vector<float> &, LiveStream::Pass) { return model(ls.offset(), n); });
            expect(second.typed + last.text(), " d e f", "falling floor: the words after the pause are typed");
            expect(typed_at(second, " d") != 0 && typed_at(second, " d") <= resume + stream_rate * 3 / 2 ? "prompt" : "late",
                   "prompt", "falling floor: speech is taken up again within its second word");
        }
    }

    {
        // The floor of a pause does not rise with the speech that ends it. After loud words and 10 s of a -50 dBFS
        // fan, a word begins with 400 ms of breath 4 dB above the fan (steady, and under the onset ratio) and goes on
        // 7.6 dB above it. A floor that followed the breath at once would be above the voice when it comes.
        uint32_t seed = 77;
        const size_t resume = stream_rate * 13, n = stream_rate * 17;
        std::vector<float> audio(n);
        for (size_t i = 0; i < n; ++i) {
            seed = seed * 1664525u + 1013904223u;
            const float unit = 1.7320508f * (float(seed >> 8) / 8388608.f - 1.f);
            const bool breath = i >= resume && i < resume + stream_rate * 4 / 10;
            audio[i] = (breath ? 1.6f : 1.f) * 0.00316f * unit;
        }
        const std::vector<Word> spoken{{"a", 8000, 16000, 0.95f},   {"b", 20000, 28000, 0.95f},
                                       {"c", 32000, 40000, 0.95f},  {"d", resume + 6400, resume + 12800, 0.95f},
                                       {"e", resume + 16000, resume + 24000, 0.95f}};
        for (size_t w = 0; w < spoken.size(); ++w)
            for (size_t i = spoken[w].start_sample; i < spoken[w].end_sample; ++i) {
                const float time = float(i - spoken[w].start_sample) / float(stream_rate);
                const float voice = std::sin(2.f * 3.1415926f * 300.f * time);
                audio[i] += w < 3 ? 0.15f * voice : 0.0101f * voice * (0.6f - 0.4f * std::cos(2.f * 3.1415926f * 4.f * time));
            }
        const auto model = [&](size_t off, size_t end) { return heard(spoken, off, end); };
        LiveStream ls;
        const auto first = drive(ls, audio, 0, resume, model);
        expect(first.typed, "a b c", "onset: the pause types the utterance");
        expect(ls.phase() == LiveStream::Phase::idle ? "idle" : "other", "idle", "onset: the fan is a pause");
        const auto second = drive(ls, audio, resume, n, model);
        expect(second.evals > 0 ? "heard" : "deaf", "heard", "onset: a breath before the voice does not raise the floor over it");
        const auto last = ls.finish_with(audio.data() + ls.offset(), n - ls.offset(),
                                         [&](const std::vector<float> &, LiveStream::Pass) { return model(ls.offset(), n); });
        expect(second.typed + last.text(), " d e", "onset: the words after the pause are typed");
    }

    {
        // Pre-word-pause silence freezing: once held words already have LocalAgreement-2 confirmation, silent hops in
        // [150 ms, 300 ms) skip redundant ANE ticks, then run at the 300 ms word_pause boundary and freeze again.
        LiveStream ls;
        std::vector<float> audio(stream_rate * 4, 0.f);
        for (size_t i = 0; i < stream_rate * 3; ++i)
            audio[i] = 0.15f * std::sin(2.0f * 3.1415926f * 700.0f * float(i) / float(stream_rate));
        std::string settled;
        const std::vector<Word> good{
            {"alpha", 4000, 14000, 0.9f},
            {"beta", 16000, 30000, 0.9f},
            {"gamma", 32000, 47000, 0.9f},
        };
        auto plan = ls.plan_tick(audio.data(), stream_rate * 3, settled);
        expect(plan.action == LiveStream::Action::run_words ? "run" : "skip", "run", "pre-pause: speech end runs");
        ls.apply_words(audio.data(), stream_rate * 3, good, plan.hold_words);
        // 100 ms silence (< 150 ms gate_span): confirms run=2 on held word 'gamma'.
        plan = ls.plan_tick(audio.data(), stream_rate * 3 + 1600, settled);
        expect(plan.action == LiveStream::Action::run_words ? "run" : "skip", "run", "pre-pause: 100 ms confirms run=2");
        expect(ls.apply_words(audio.data(), stream_rate * 3 + 1600, good, plan.hold_words), "alpha beta",
               "pre-pause: agreed prefix committed");
        // 200 ms silence (>= 150 ms gate_span, < 300 ms word_pause, pending_runs == [2]): frozen!
        plan = ls.plan_tick(audio.data(), stream_rate * 3 + 3200, settled);
        expect(plan.action == LiveStream::Action::skip ? "skip" : "run", "skip",
               "pre-pause: 200 ms silent hop with agreed pending freezes ANE");
        // 300 ms silence (== word_pause): runs hold_words=0 to commit 'gamma' and enter Phase::paused.
        plan = ls.plan_tick(audio.data(), stream_rate * 3 + 4800, settled);
        expect(plan.action == LiveStream::Action::run_words && plan.hold_words == 0 ? "pause_run" : "other",
               "pause_run", "pre-pause: 300 ms word_pause flushes held word");
        expect(ls.apply_words(audio.data(), stream_rate * 3 + 4800, good, plan.hold_words), " gamma",
               "pre-pause: word_pause types held word");
        expect(ls.phase() == LiveStream::Phase::paused ? "paused" : "other", "paused", "pre-pause: enters Phase::paused");
    }

    {
        // Single-bucket window guard (> 8.4 s with < 5 committed words, or >= 1.5 s dead pre-speech air): trims the
        // live window back under single_bucket_limit (8.4 s) so ticks never spill out of encoder_t112 (8.96 s) into
        // two ANE passes per tick.
        {
            LiveStream ls;
            std::vector<float> audio(stream_rate * 9, 0.f);
            for (size_t i = 0; i < audio.size(); ++i)
                audio[i] = 0.15f * std::sin(2.0f * 3.1415926f * 700.0f * float(i) / float(stream_rate));
            // Silent inter-word pause around 2.8 s between w1 and w2.
            for (size_t i = stream_rate * 27 / 10; i < stream_rate * 30 / 10; ++i)
                audio[i] = 0.f;
            std::string settled;
            ls.plan_tick(audio.data(), audio.size(), settled);
            const std::vector<Word> sparse{
                {"w0", stream_rate * 5 / 10, stream_rate * 14 / 10, 0.9f},
                {"w1", stream_rate * 16 / 10, stream_rate * 27 / 10, 0.9f},
                {"w2", stream_rate * 30 / 10, stream_rate * 55 / 10, 0.9f},
                {"w3", stream_rate * 60 / 10, stream_rate * 86 / 10, 0.9f},
            };
            ls.apply_words(audio.data(), audio.size(), sparse, 1);
            expect(ls.apply_words(audio.data(), audio.size(), sparse, 1), "w0 w1 w2",
                   "single-bucket guard: 3 committed words (< 5)");
            expect(ls.offset() >= stream_rate * 27 / 10 && audio.size() - ls.offset() <= LiveStream::single_bucket_limit
                       ? "trimmed"
                       : "spilled",
                   "trimmed", "single-bucket guard: 9 s sparse window trims below 8.4 s single_bucket_limit");
            expect(ls.agreement().committed.size(), 1, "single-bucket guard: keeps >= 1 anchor word");
            expect(ls.agreement().committed.front(), "w2", "single-bucket guard: anchor word is w2");
        }
        {
            LiveStream ls;
            std::vector<float> audio(stream_rate * 9, 0.f);
            for (size_t i = 0; i < audio.size(); ++i)
                audio[i] = 0.04f * std::sin(2.0f * 3.1415926f * 440.0f * float(i) / float(stream_rate));
            for (size_t i = stream_rate * 2; i < stream_rate * 23 / 10; ++i)
                audio[i] = 0.f;
            std::string settled;
            ls.plan_tick(audio.data(), audio.size(), settled);
            const std::vector<Word> late_onset{
                {"hello", stream_rate * 50 / 10, stream_rate * 62 / 10, 0.9f},
                {"world", stream_rate * 64 / 10, stream_rate * 85 / 10, 0.9f},
            };
            ls.apply_words(audio.data() + ls.offset(), audio.size() - ls.offset(), late_onset, 1);
            expect(ls.offset() >= stream_rate * 2 && audio.size() - ls.offset() <= LiveStream::single_bucket_limit
                       ? "trimmed"
                       : "spilled",
                   "trimmed", "single-bucket guard: dead pre-speech head trims below 8.4 s with 0 committed words");
            expect(ls.hud_pending(), "hello world", "single-bucket guard: pending words survive pre-speech trim");
        }
    }

    {
        // Long open-mic ambient regressions (reproducing the 293.62 s session where an opening F18/desk transient
        // followed by room fan or unsteady wordless desk noise pinned LiveStream out of Phase::idle until 22 s
        // run_long_cut thrashing):
        // (1) 60 ms ADC warmup + 60 ms peak-0.35 hotkey thump + 25 s of -46 dBFS steady fan -> idles after 900 ms
        //     with 0 long cuts and <= 12 tick evals, then types speech at 25 s.
        {
            const size_t sr = stream_rate, speech_at = 25 * sr;
            const std::vector<Word> spoken{
                {"Two", speech_at, speech_at + sr * 4 / 10, 0.95f},
                {"words.", speech_at + sr * 45 / 100, speech_at + sr, 0.95f},
            };
            auto audio = record(spoken, speech_at + 3 * sr, 0.005f);
            std::fill(audio.begin(), audio.begin() + sr * 6 / 100, 0.f); // 60 ms CoreAudio startup mute
            for (size_t i = sr * 6 / 100; i < sr * 26 / 100; ++i)
                audio[i] += 0.03f * std::sin(2.0f * 3.1415926f * 420.0f * float(i) / float(sr));
            LiveStream ls;
            size_t tick_evals = 0, long_cuts = 0;
            for (size_t end = tick; end <= speech_at; end += tick) {
                const size_t off = std::min(ls.offset(), end);
                const auto st = ls.step(audio.data() + off, end - off, [&](const std::vector<float> &, LiveStream::Pass p) {
                    if (p == LiveStream::Pass::long_cut)
                        ++long_cuts;
                    else
                        ++tick_evals;
                    return heard(spoken, off, end);
                });
                expect(st.text(), "", "open-mic transient+fan: noise types nothing");
            }
            expect(long_cuts, 0, "open-mic transient+fan: zero 22 s long cuts");
            expect(tick_evals > 0 && tick_evals <= 12 ? "idled" : std::to_string(tick_evals), "idled",
                   "open-mic transient+fan: idles right after 900 ms trailing fan");
            const size_t fan_end = (speech_at / tick) * tick;
            expect(ls.phase() == LiveStream::Phase::idle && fan_end - ls.offset() == LiveStream::pre_roll ? "compacted"
                                                                                                          : "drifted",
                   "compacted", "open-mic transient+fan: compacted to 500 ms pre-roll");
            const auto tail = drive(ls, audio, speech_at, audio.size(), [&](size_t off, size_t end) {
                return heard(spoken, off, end);
            });
            expect(tail.typed, "Two words.", "open-mic transient+fan: speech after 25 s fan is typed");
        }
        // (2) 30 s of unsteady wordless desk/keyboard clacking (70 ms 0.25-peak bursts every 350 ms over -48 dBFS
        //     room noise, CV >= 0.5 continuously, 0 ASR words): trim_if_needed caps the wordless window at
        //     <= timed_context (never spilling past single_bucket_limit or hitting 22 s run_long_cut).
        {
            const size_t sr = stream_rate, speech_at = 30 * sr;
            const std::vector<Word> spoken{
                {"Two", speech_at + sr / 2, speech_at + sr * 9 / 10, 0.95f},
                {"words.", speech_at + sr, speech_at + sr * 15 / 10, 0.95f},
            };
            auto audio = record(spoken, speech_at + 4 * sr, 0.004f);
            for (size_t burst = sr / 5; burst + sr * 7 / 100 < speech_at; burst += sr * 35 / 100)
                for (size_t i = burst; i < burst + sr * 7 / 100; ++i)
                    audio[i] += 0.25f * std::sin(2.0f * 3.1415926f * 520.0f * float(i) / float(sr));
            LiveStream ls;
            size_t long_cuts = 0, max_unpadded_win = 0;
            constexpr size_t pad_sil = sr * 240 / 1000;
            for (size_t end = tick; end <= speech_at; end += tick) {
                const size_t off = std::min(ls.offset(), end);
                ls.step(audio.data() + off, end - off, [&](const std::vector<float> &cond, LiveStream::Pass p) {
                    if (p == LiveStream::Pass::long_cut)
                        ++long_cuts;
                    if (cond.size() > pad_sil)
                        max_unpadded_win = std::max(max_unpadded_win, cond.size() - pad_sil);
                    return heard(spoken, off, end);
                });
            }
            expect(long_cuts, 0, "open-mic unsteady clacking: zero 22 s long cuts");
            expect(max_unpadded_win <= LiveStream::timed_context + LiveStream::utterance_pause
                       ? "bounded"
                       : std::to_string(max_unpadded_win),
                   "bounded", "open-mic unsteady clacking: wordless window stays <= 3.7 s single-bucket");
            const auto tail = drive(ls, audio, speech_at, audio.size(), [&](size_t off, size_t end) {
                return heard(spoken, off, end);
            });
            expect(tail.typed, "Two words.", "open-mic unsteady clacking: speech after 30 s clacking is typed");
        }
    }

    {
        // Last-word commit in loud (-35 dBFS > -43.1 dBFS ambient_ceiling_rms) and unsteady (CV >= 0.5) background
        // noise where trailing_silence() is permanently false: TDT word-end timestamps release the final word at
        // >= 300 ms (Tail::open) and close its trailing punctuation + settle at >= 900 ms (Tail::close) without waiting
        // for manual Stop, then freeze ANE ticks during continued loud steady noise until louder speech resumes.
        const size_t sr = stream_rate;
        uint32_t seed = 424242u;
        const auto uniform = [&] {
            seed = seed * 1664525u + 1013904223u;
            return 1.7320508f * (float(seed >> 8) / 8388608.f - 1.f);
        };
        std::vector<float> audio(8 * sr, 0.f);
        // -34.9 dBFS steady noise (0.018 RMS > 0.007 ambient_ceiling_rms) + periodic 18 ms clicks in [1.65 s, 2.45 s).
        for (size_t i = 0; i < audio.size(); ++i)
            audio[i] = 0.018f * uniform();
        for (size_t b = sr * 165 / 100; b < sr * 245 / 100; b += sr * 22 / 100)
            for (size_t i = b; i < std::min(audio.size(), b + sr * 18 / 1000); ++i)
                audio[i] += 0.14f * std::sin(2.0f * 3.1415926f * 540.0f * float(i) / float(sr));
        const std::vector<Word> spoken{
            {"Hello", sr * 4 / 10, sr * 9 / 10, 0.95f},
            {"world.", sr * 10 / 10, sr * 16 / 10, 0.95f},
            {"Again!", sr * 55 / 10, sr * 62 / 10, 0.95f},
        };
        for (const auto &w : spoken)
            for (size_t i = w.start_sample; i < w.end_sample; ++i)
                audio[i] += 0.22f * std::sin(2.0f * 3.1415926f * 320.0f * float(i) / float(sr));

        const auto model = [&](size_t off, size_t end) { return heard(spoken, off, end); };
        LiveStream ls;
        // Drive up to 2.2 s (600 ms past 'world.' end at 1.6 s, < 900 ms utterance_pause): 'world' must already be
        // typed WITHOUT trailing '.' while trailing_silence() is false!
        const auto at_word_pause = drive(ls, audio, 0, sr * 22 / 10, model);
        expect(at_word_pause.typed, "Hello world", "noisy tail: last word commits at >= 300 ms without manual Stop");
        expect(ls.agreement().pending.empty() ? "empty" : "held", "empty", "noisy tail: zero held pending words");
        expect(ls.agreement().open_tail ? "open" : "closed", "open", "noisy tail: sentence period held until 900 ms");

        expect(ls.phase() == LiveStream::Phase::paused ? "paused" : "other", "paused",
               "noisy tail: stays in Phase::paused during 300..899 ms noisy pause");

        // Drive past 2.8 s (>= 900 ms past 1.6 s): '.' closes from cached hypothesis with ZERO extra ANE passes!
        const auto at_utt_pause = drive(ls, audio, sr * 22 / 10, sr * 30 / 10, model);
        expect(at_utt_pause.typed, ".", "noisy tail: period commits once >= 900 ms wordless audio passes");
        expect(at_utt_pause.evals, 0, "noisy tail: 300..900 ms noisy pause + period settle costs zero ANE passes");
        expect(ls.phase() == LiveStream::Phase::settled || ls.phase() == LiveStream::Phase::idle ? "settled" : "speech",
               "settled", "noisy tail: enters Phase::settled/idle in -35 dBFS room");

        // Continued -35 dBFS steady noise [3.0 s, 5.2 s) costs ZERO ANE passes!
        const auto noisy_rest = drive(ls, audio, sr * 30 / 10, sr * 52 / 10, model);
        expect(noisy_rest.evals, 0, "noisy tail: steady -35 dBFS room costs zero ANE passes once settled");

        // Resumed speech at 5.5 s wakes the gate and commits 'Again!' promptly before Stop.
        const auto resumed = drive(ls, audio, sr * 52 / 10, audio.size(), model);
        expect(resumed.typed, " Again!", "noisy tail: resumed speech and its final word commit live");
    }

    {
        // Cafe-noise regression: when TDT emits trailing sentence punctuation '.' at the very end of the growing
        // noisy window while the spoken letters of "gospel" ended at 1.6 s, detokenize_words keeps end_sample at 1.6 s
        // so LiveStream still detects the >= 300 ms word pause and >= 900 ms utterance pause in -35 dBFS unsteady
        // babble without letting the window grow past single_bucket_limit.
        const size_t sr = stream_rate;
        uint32_t seed = 918273u;
        const auto uniform = [&] {
            seed = seed * 1664525u + 1013904223u;
            return 1.7320508f * (float(seed >> 8) / 8388608.f - 1.f);
        };
        std::vector<float> audio(4 * sr, 0.f);
        for (size_t i = 0; i < audio.size(); ++i)
            audio[i] = 0.018f * uniform();
        for (size_t b = sr * 17 / 10; b < sr * 35 / 10; b += sr * 25 / 100)
            for (size_t i = b; i < std::min(audio.size(), b + sr * 20 / 1000); ++i)
                audio[i] += 0.12f * std::sin(2.0f * 3.1415926f * 510.0f * float(i) / float(sr));
        for (size_t i = sr * 4 / 10; i < sr * 16 / 10; ++i)
            audio[i] += 0.22f * std::sin(2.0f * 3.1415926f * 320.0f * float(i) / float(sr));

        expect(trailing_silence(audio.data(), sr * 30 / 10, LiveStream::word_pause) ? "quiet" : "noisy", "noisy",
               "cafe babble + clinks keep acoustic trailing_silence false");
        const std::vector<Word> spoken{
            {"welcome", sr * 4 / 10, sr * 9 / 10, 0.96f},
            {"gospel.", sr * 10 / 10, sr * 16 / 10, 0.95f},
        };
        const auto model = [&](size_t off, size_t end) { return heard(spoken, off, end); };
        LiveStream ls;
        const auto wp = drive(ls, audio, 0, sr * 22 / 10, model);
        expect(wp.typed, "welcome gospel", "cafe babble: word commits at word pause via spoken end_sample");
        const auto up = drive(ls, audio, sr * 22 / 10, sr * 30 / 10, model);
        expect(up.typed, ".", "cafe babble: period settles cleanly at utterance pause despite unsteady bursts");
        const auto compacted = drive(ls, audio, sr * 30 / 10, audio.size(), model);
        expect(ls.offset() > 0 ? "compacted" : "uncompacted", "compacted",
               "cafe babble: pause compacts window before single_bucket_limit trim");
        expect(compacted.typed, "", "cafe babble: post-settle babble emits no duplicate words");
    }

    {
        // Espresso-cup clinks in a cafe pause: 30 ms at -6 dBFS peak (0.5) every 700 ms over -35 dBFS babble. Each
        // one is 10x the energy of everything else in a 300 ms span, so an untrimmed mean-square level takes the
        // pause for speech, and each one that wakes Phase::settled restarts the pause at "now - 900 ms". The 15%-
        // trimmed level and a pause clock anchored at the spoken word end keep the three deadlines: the last word at
        // 300 ms, its '.' at 900 ms, the compaction at 1.6 s.
        const size_t sr = stream_rate;
        uint32_t seed = 60606u;
        std::vector<float> audio(8 * sr, 0.f);
        for (float &x : audio) {
            seed = seed * 1664525u + 1013904223u;
            x = 0.018f * 1.7320508f * (float(seed >> 8) / 8388608.f - 1.f);
        }
        const size_t word_end = sr * 16 / 10;
        // The third one lies half a 10 ms cell off the grid: it fills 4 cells, 3 frames in a row, and so wakes the
        // settled pause, which 30 ms on the grid (3 cells, 2 frames) do not.
        for (const size_t at : {sr * 175 / 100, sr * 245 / 100, sr * 315 / 100 + 80})
            for (size_t i = at; i < at + sr * 30 / 1000; ++i)
                audio[i] += 0.5f * std::sin(2.0f * 3.1415926f * 3100.0f * float(i - at) / float(sr));
        const std::vector<Word> spoken{
            {"Hello", sr * 4 / 10, sr * 9 / 10, 0.95f},
            {"world.", sr * 10 / 10, word_end, 0.95f},
            {"Again!", sr * 55 / 10, sr * 62 / 10, 0.95f},
        };
        for (const auto &w : spoken)
            for (size_t i = w.start_sample; i < w.end_sample; ++i)
                audio[i] += 0.22f * std::sin(2.0f * 3.1415926f * 320.0f * float(i) / float(sr));
        const auto model = [&](size_t off, size_t end) { return heard(spoken, off, end); };
        LiveStream ls;
        const auto wp = drive(ls, audio, 0, sr * 20 / 10, model);
        expect(wp.typed, "Hello world", "cafe clink: the last word commits with a -6 dBFS clink in its 300 ms pause");
        expect(!wp.at.empty() && wp.at.back().first <= word_end + LiveStream::word_pause + 2 * tick ? "on time" : "late",
               "on time", "cafe clink: the word commits within two ticks of the 300 ms word pause");
        expect(ls.phase() == LiveStream::Phase::paused ? "paused" : "other", "paused", "cafe clink: the pause is a pause");
        const auto up = drive(ls, audio, sr * 20 / 10, sr * 26 / 10, model);
        expect(up.typed, ".", "cafe clink: the period settles at 900 ms with two clinks in the pause");
        expect(up.evals, 0, "cafe clink: a clink in a typed pause costs no model pass");
        expect(ls.phase() == LiveStream::Phase::settled ? "settled" : "other", "settled", "cafe clink: the pause settles");
        const auto rest = drive(ls, audio, sr * 26 / 10, sr * 35 / 10, model);
        expect(rest.typed, "", "cafe clink: a clink that wakes the settled pause types nothing");
        expect(rest.evals > 0 ? "woke" : "slept", "woke", "cafe clink: the third clink wakes the settled pause");
        expect(ls.phase() == LiveStream::Phase::idle && ls.offset() > 0 && ls.agreement().committed.empty()
                   ? "compacted"
                   : "kept",
               "compacted", "cafe clink: a clink 1.55 s into the pause does not put off the 1.6 s compaction");
        const auto resumed = drive(ls, audio, sr * 35 / 10, audio.size(), model);
        expect(resumed.typed, " Again!", "cafe clink: speech after the compacted pause is typed");
    }

    {
        // The inter-word trim cuts in the gap between two committed words, never in the word after it. That word may
        // start with an unvoiced consonant (f, s, p, t, k, h) far quieter than the room in the gap: the quietest
        // 100 ms of [end_i, start_next + 80 ms] then lie in the consonant, and a cut there takes it off the word.
        const size_t sr = stream_rate, frame = sr * 8 / 100;
        const auto trimmed_at = [&](size_t end_1, size_t start_2, const char *what) {
            std::vector<float> audio(sr * 9);
            uint32_t seed = 4711u;
            for (size_t i = 0; i < audio.size(); ++i) {
                seed = seed * 1664525u + 1013904223u;
                audio[i] = 0.15f * std::sin(2.0f * 3.1415926f * 700.0f * float(i) / float(sr)) +
                           0.01f * 1.7320508f * (float(seed >> 8) / 8388608.f - 1.f);
            }
            // The gap between w1 and w2 holds the room alone; the first 100 ms of w2 are a consonant 20 dB under it.
            for (size_t i = std::min(end_1, start_2); i < start_2; ++i)
                audio[i] -= 0.15f * std::sin(2.0f * 3.1415926f * 700.0f * float(i) / float(sr));
            for (size_t i = start_2; i < start_2 + sr / 10; ++i)
                audio[i] = 0.001f * std::sin(2.0f * 3.1415926f * 4000.0f * float(i) / float(sr));
            LiveStream ls;
            std::string settled;
            ls.plan_tick(audio.data(), audio.size(), settled);
            const std::vector<Word> sparse{
                {"w0", sr * 5 / 10, sr * 14 / 10, 0.9f},
                {"w1", sr * 16 / 10, end_1, 0.9f},
                {"fine", start_2, sr * 55 / 10, 0.9f},
                {"w3", sr * 60 / 10, sr * 86 / 10, 0.9f},
            };
            ls.apply_words(audio.data(), audio.size(), sparse, 1);
            expect(ls.apply_words(audio.data(), audio.size(), sparse, 1), "w0 w1 fine", what);
            expect(ls.agreement().committed.size(), 1, what);
            expect(ls.offset() >= sr && ls.offset() <= start_2 ? "trimmed" : std::to_string(ls.offset()),
                   "trimmed", what);
            return ls.offset();
        };
        const size_t start_2 = 38 * frame;
        const size_t gap_cut = trimmed_at(34 * frame, start_2, "trim: a 320 ms gap before a quiet consonant");
        expect(gap_cut >= 34 * frame && gap_cut <= start_2 ? "in the gap" : std::to_string(gap_cut), "in the gap",
               "trim: the cut lies in the gap, not in the consonant of the next word");
        expect(trimmed_at(start_2, start_2, "trim: adjacent words"), start_2,
               "trim: adjacent words are cut where they meet, not 80 ms into the next one");
        expect(trimmed_at(start_2 + frame, start_2, "trim: words sharing a frame"), start_2,
               "trim: words sharing an 80 ms frame never clip into the next anchor word");
        expect(trimmed_at(start_2 + frame / 2, start_2, "trim: words sharing half a frame"), start_2,
               "trim: partial boundary overlap never clips into the next anchor word");
        // Verify anchor & last_words_ continuity immediately after a shared-frame trim: anchor word starts at 0 and
        // the next tick emits only new words with zero duplication.
        {
            std::vector<float> audio(sr * 10, 0.f);
            for (size_t i = 0; i < audio.size(); ++i)
                audio[i] = 0.15f * std::sin(2.0f * 3.1415926f * 700.0f * float(i) / float(sr));
            LiveStream ls;
            std::string settled;
            ls.plan_tick(audio.data(), sr * 9, settled);
            const std::vector<Word> w{
                {"w0", sr * 5 / 10, sr * 14 / 10, 0.9f},
                {"w1", sr * 16 / 10, start_2 + frame, 0.9f},
                {"fine", start_2, sr * 55 / 10, 0.9f},
                {"w3", sr * 60 / 10, sr * 86 / 10, 0.9f},
            };
            ls.apply_words(audio.data(), sr * 9, w, 1);
            expect(ls.apply_words(audio.data(), sr * 9, w, 1), "w0 w1 fine", "shared-frame trim: initial commit");
            expect(ls.offset(), start_2, "shared-frame trim: cut lands at exact onset of 'fine'");
            expect(ls.agreement().committed.size() == 1 && ls.agreement().committed.front() == "fine" &&
                           ls.agreement().committed_starts.front() == 0
                       ? "intact"
                       : "corrupt",
                   "intact", "shared-frame trim: anchor 'fine' survives intact at sample 0");
            expect(!ls.last_hypothesis().empty() && ls.last_hypothesis().front().text == "fine" &&
                           ls.last_hypothesis().front().start_sample == 0
                       ? "aligned"
                       : "misaligned",
                   "aligned", "shared-frame trim: last_hypothesis drops severed w1 and aligns 'fine' at 0");
            const size_t off = ls.offset();
            const std::vector<Word> next{
                {"fine", 0, sr * 55 / 10 - off, 0.95f},
                {"w3", sr * 60 / 10 - off, sr * 86 / 10 - off, 0.95f},
                {"w4", sr * 87 / 10 - off, sr * 94 / 10 - off, 0.95f},
            };
            expect(ls.apply_words(audio.data() + off, sr * 10 - off, next, 1), " w3",
                   "shared-frame trim: continuation aligns on 'fine' with zero duplicates");
        }
    }

    {
        // Loud-to-quiet dropoff across a >= 300 ms word pause: first clause at -16 dBFS (0.16 RMS), 420 ms quiet
        // pause (-66 dBFS = 0.0005 RMS) entering Phase::paused, then resumed quiet speech at -34 dBFS (0.020 RMS,
        // below 0.45 * speech_rms_ = 0.072 but 40x above the pause floor). Phase::paused must wake immediately and
        // commit the quiet clause live instead of freezing under 0.45 * speech_rms_.
        const size_t sr = stream_rate;
        uint32_t seed = 202612u;
        std::vector<float> audio(6 * sr, 0.f);
        for (float &x : audio) {
            seed = seed * 1664525u + 1013904223u;
            x = 0.0005f * 1.7320508f * (float(seed >> 8) / 8388608.f - 1.f);
        }
        const std::vector<Word> spoken{
            {"Loud", sr * 3 / 10, sr * 8 / 10, 0.96f},
            {"opening", sr * 9 / 10, sr * 15 / 10, 0.96f},
            {"quiet", sr * 195 / 100, sr * 245 / 100, 0.94f},
            {"followup.", sr * 255 / 100, sr * 315 / 100, 0.95f},
        };
        for (size_t i = sr * 3 / 10; i < sr * 15 / 10; ++i)
            audio[i] += 0.226f * std::sin(2.0f * 3.1415926f * 310.0f * float(i) / float(sr));
        for (size_t i = sr * 195 / 100; i < sr * 315 / 100; ++i)
            audio[i] += 0.028f * std::sin(2.0f * 3.1415926f * 310.0f * float(i) / float(sr));
        const auto model = [&](size_t off, size_t end) { return heard(spoken, off, end); };
        LiveStream ls;
        const auto first = drive(ls, audio, 0, sr * 19 / 10, model);
        expect(first.typed, "Loud opening", "quiet dropoff: loud opening clause commits at word pause");
        expect(ls.phase() == LiveStream::Phase::paused ? "paused" : "other", "paused",
               "quiet dropoff: enters Phase::paused in the 450 ms pause");
        const auto second = drive(ls, audio, sr * 19 / 10, sr * 44 / 10, model);
        expect(second.typed, " quiet followup.",
               "quiet dropoff: -34 dBFS speech wakes Phase::paused and settles cleanly");
    }

    {
        // Cold-onset language-ID stability guard: when agreement_.committed is empty, a 2-syllable onset (< 480 ms
        // of spoken span from word 0's start) stays tentative on the HUD rather than freezing a wrong-language word 0,
        // then commits as soon as spoken span >= 480 ms (or immediately on a pause/stop).
        LiveStream ls;
        std::vector<float> audio(stream_rate * 2, 0.f);
        for (size_t i = stream_rate / 2; i < stream_rate * 3 / 2; ++i)
            audio[i] = 0.15f * std::sin(2.0f * 3.1415926f * 520.0f * float(i) / float(stream_rate));
        std::string settled;
        // 500 ms silent pre-roll + 160..240 ms unsure speech (window_len = 740 ms, spoken span = 240 ms < 320 ms):
        const size_t w_early1 = stream_rate / 2 + stream_rate * 16 / 100;
        const size_t w_early2 = stream_rate / 2 + stream_rate * 24 / 100;
        const std::vector<Word> wrong_lang{
            {"Who", stream_rate / 2, stream_rate / 2 + stream_rate * 10 / 100, 0.72f},
            {"is", stream_rate / 2 + stream_rate * 10 / 100, stream_rate / 2 + stream_rate * 22 / 100, 0.70f},
        };
        auto plan = ls.plan_tick(audio.data(), w_early1, settled);
        expect(ls.apply_words(audio.data(), w_early1, wrong_lang, plan.hold_words), "", "onset-guard: tick 1 pending");
        plan = ls.plan_tick(audio.data(), w_early2, settled);
        expect(ls.apply_words(audio.data(), w_early2, wrong_lang, plan.hold_words), "",
               "onset-guard: 240 ms unsure spoken span stays tentative on HUD and does NOT freeze wrong-language word 0");
        expect(ls.hud_pending(), "Who is", "onset-guard: tentative words remain live on HUD");
        // At 560 ms spoken span (>= 320 ms), acoustic LID resolves French 'Où est-ce que' cleanly:
        const size_t w_stabilized = stream_rate / 2 + stream_rate * 56 / 100;
        const std::vector<Word> french{
            {"O\xC3\xB9", stream_rate / 2, stream_rate / 2 + stream_rate * 18 / 100, 0.95f},
            {"est-ce", stream_rate / 2 + stream_rate * 18 / 100, stream_rate / 2 + stream_rate * 38 / 100, 0.95f},
            {"que", stream_rate / 2 + stream_rate * 38 / 100, w_stabilized, 0.90f},
        };
        plan = ls.plan_tick(audio.data(), w_stabilized, settled);
        expect(ls.apply_words(audio.data(), w_stabilized, french, plan.hold_words), "", "onset-guard: French run 1");
        const size_t w_commit = w_stabilized + stream_rate * 8 / 100;
        plan = ls.plan_tick(audio.data(), w_commit, settled);
        expect(ls.apply_words(audio.data(), w_commit, french, plan.hold_words), "O\xC3\xB9 est-ce",
               "onset-guard: stabilized French prefix commits cleanly once >= 480 ms spoken");
    }

    {
        // Title abbreviation equivalence (Cohere 2.0B emits 'Mr.' on short windows and 'mister' on longer windows).
        expect(same_word("Mr.", "mister") && same_word("MRS.", "missus") && same_word("Dr.", "Doctor") &&
                       !same_word("Mr.", "Mrs.")
                   ? "ok"
                   : "bad",
               "ok", "same_word folds unambiguous English title abbreviations");
        expect(session({"Mr. Quilter", "Mr. Quilter is", "mister Quilter is the"}, "mister Quilter is the apostle."),
               "Mr. Quilter is the apostle.", "Agreement preserves committed 'Mr.' without duplicating 'mister'");
    }

    {
        // Multilingual UTF-8 punctuation stripping and Latin/Cyrillic case folding in same_word().
        expect(same_word("\xC2\xBF" "D\xC3\xB3nde", "d\xC3\xB3nde?") ? "1" : "0", "1", "utf8: Spanish ¿Dónde == dónde?");
        expect(same_word("\xC3\x9C" "ber", "\xC3\xBC" "ber,") ? "1" : "0", "1", "utf8: German Über == über,");
        expect(same_word("\xC3\x87" "a", "\xC3\xA7" "a.") ? "1" : "0", "1", "utf8: French Ça == ça.");
        expect(same_word("\xC3\x89" "coute", "\xC3\xA9" "coute") ? "1" : "0", "1", "utf8: French Écoute == écoute");
        expect(same_word("\xC2\xAB" "Bonjour\xC2\xBB", "bonjour!") ? "1" : "0", "1", "utf8: guillemets stripped");
        expect(same_word("\xE2\x80\x9C" "Hello\xE2\x80\x9D", "hello") ? "1" : "0", "1", "utf8: curly quotes stripped");
        expect(same_word("\xC3\x89" "t\xC3\xA9", "\xC3\xA9" "t\xC3\xA9") ? "1" : "0", "1", "utf8: accented uppercase folds");
        expect(same_word("\xC3\x89" "t\xC3\xA9", "ete") ? "1" : "0", "0", "utf8: distinct diacritics do not fold falsely");
    }

    {
        // Cohere L2 frame-0 attention-sink timestamp collapse: on early partial windows, multiple prefix words share
        // [0, 640] (0.00-0.04 s) before snapping to true timestamps on a later tick. Repairing collapsed prefixes
        // keeps right-horizon protection active, prevents duplication on snap, and stops recover_anchor() from
        // discarding words whose raw midpoint was 0.02 s <= committed frontier.
        const size_t sr = stream_rate;
        std::vector<float> audio(sr * 3, 0.f);
        for (size_t i = sr * 2 / 10; i < sr * 26 / 10; ++i)
            audio[i] = 0.14f * std::sin(2.0f * 3.1415926f * 540.0f * float(i) / float(sr));

        // 4-word frame-0 collapse across 3 ticks followed by snapped timestamps (replays snr_0db/dict_0).
        LiveStream ls;
        std::string typed, settled;
        const std::vector<Word> collapsed{
            {"I", 0, 640, 0.90f, 0.85f},
            {"have", 0, 640, 0.90f, 0.85f},
            {"been", 0, 640, 0.90f, 0.85f},
            {"using", 0, 640, 0.90f, 0.85f},
        };
        for (const size_t len : {sr * 80 / 100, sr * 96 / 100, sr * 112 / 100}) {
            auto plan = ls.plan_tick(audio.data(), len, settled);
            typed += ls.apply_words(audio.data(), len, collapsed, plan.hold_words);
        }
        const std::vector<Word> snapped{
            {"I", sr * 20 / 100, sr * 40 / 100, 0.95f, 0.90f},
            {"have", sr * 40 / 100, sr * 64 / 100, 0.95f, 0.90f},
            {"been", sr * 64 / 100, sr * 88 / 100, 0.95f, 0.90f},
            {"using", sr * 88 / 100, sr * 120 / 100, 0.95f, 0.90f},
            {"this", sr * 120 / 100, sr * 152 / 100, 0.95f, 0.90f},
            {"model.", sr * 152 / 100, sr * 192 / 100, 0.95f, 0.90f},
        };
        for (const size_t len : {sr * 200 / 100, sr * 216 / 100}) {
            auto plan = ls.plan_tick(audio.data(), len, settled);
            typed += ls.apply_words(audio.data(), len, snapped, plan.hold_words);
        }
        typed += ls.finish("I have been using this model.");
        expect(typed, "I have been using this model.", "frame-0 collapse: snapped timestamps never duplicate prefix");
    }

    {
        // Cohere pause-spanning end_sample jump: while 'while.' is the final word, end_sample is its spoken end
        // (2.80 s); when speech resumes after a 720 ms pause, Cohere stretches end_sample to next.start_sample
        // (3.52 s, +720 ms > 640 ms anchor_time_slack) while start_sample stays pinned at 2.56 s. locate() must
        // align on start_sample so 'while' is never emitted twice and open_tail closes punctuation cleanly.
        const size_t sr = stream_rate;
        std::vector<float> audio(sr * 5, 0.f);
        for (size_t i = sr * 18 / 10; i < sr * 28 / 10; ++i)
            audio[i] = 0.14f * std::sin(2.0f * 3.1415926f * 500.0f * float(i) / float(sr));
        for (size_t i = sr * 352 / 100; i < sr * 43 / 10; ++i)
            audio[i] = 0.14f * std::sin(2.0f * 3.1415926f * 500.0f * float(i) / float(sr));
        LiveStream ls;
        std::string settled, typed;
        const std::vector<Word> before_pause{
            {"Wait", sr * 180 / 100, sr * 220 / 100, 0.95f, 0.90f},
            {"a", sr * 220 / 100, sr * 256 / 100, 0.95f, 0.90f},
            {"while.", sr * 256 / 100, sr * 280 / 100, 0.95f, 0.90f},
        };
        auto plan = ls.plan_tick(audio.data(), sr * 285 / 100, settled);
        typed += ls.apply_words(audio.data(), sr * 285 / 100, before_pause, plan.hold_words);
        // 400 ms word pause -> commits open tail "Wait a while" (holding '.').
        plan = ls.plan_tick(audio.data(), sr * 320 / 100, settled);
        typed += ls.apply_words(audio.data(), sr * 320 / 100, before_pause, plan.hold_words);
        expect(typed, "Wait a while", "pause jump: commits open tail before pause");
        // Speech resumes after 720 ms pause: 'while,' end_sample jumps from 2.80 s to 3.52 s (+720 ms > 640 ms).
        const std::vector<Word> after_pause{
            {"Wait", sr * 180 / 100, sr * 220 / 100, 0.95f, 0.90f},
            {"a", sr * 220 / 100, sr * 256 / 100, 0.95f, 0.90f},
            {"while,", sr * 256 / 100, sr * 352 / 100, 0.95f, 0.90f},
            {"then", sr * 352 / 100, sr * 380 / 100, 0.95f, 0.90f},
            {"start.", sr * 380 / 100, sr * 410 / 100, 0.95f, 0.90f},
        };
        plan = ls.plan_tick(audio.data(), sr * 415 / 100, settled);
        typed += ls.apply_words(audio.data(), sr * 415 / 100, after_pause, plan.hold_words);
        plan = ls.plan_tick(audio.data(), sr * 423 / 100, settled);
        typed += ls.apply_words(audio.data(), sr * 423 / 100, after_pause, plan.hold_words);
        typed += ls.finish("Wait a while, then start.");
        expect(typed, "Wait a while, then start.", "pause jump: aligns via start_sample without duplicating 'while'");
    }

    {
        // Continuing softer mid-sentence speech (replays ls_05 -15 dBFS -> -24 dBFS): when a stressed clause is
        // followed immediately by quieter ongoing speech while the model's last word temporarily lags > 900 ms behind
        // window_len, model_pause_quiet() must NOT confuse -24 dBFS speech (>> room floor) with an utterance pause.
        const size_t sr = stream_rate;
        uint32_t seed = 777111u;
        std::vector<float> audio(sr * 5, 0.f);
        for (float &x : audio) {
            seed = seed * 1664525u + 1013904223u;
            x = 0.0005f * 1.7320508f * (float(seed >> 8) / 8388608.f - 1.f); // -66 dBFS room floor
        }
        // [0.3 s, 1.5 s): loud speech (-15 dBFS, peak 0.25); [1.5 s, 3.6 s): softer continuing speech (-24 dBFS, peak 0.09).
        for (size_t i = sr * 3 / 10; i < sr * 15 / 10; ++i)
            audio[i] += 0.25f * std::sin(2.0f * 3.1415926f * 320.0f * float(i) / float(sr));
        for (size_t i = sr * 15 / 10; i < sr * 36 / 10; ++i)
            audio[i] += 0.09f * std::sin(2.0f * 3.1415926f * 340.0f * float(i) / float(sr));

        LiveStream ls;
        std::string settled, typed;
        const std::vector<Word> loud_only{
            {"Loud", sr * 3 / 10, sr * 8 / 10, 0.96f, 0.92f},
            {"clause", sr * 8 / 10, sr * 14 / 10, 0.96f, 0.92f},
        };
        // Feed ticks up to 2.5 s (1.1 s past word_end at 1.4 s, while audio is actively -24 dBFS speech!).
        for (size_t len = sr * 15 / 10; len <= sr * 25 / 10; len += sr * 16 / 100) {
            auto plan = ls.plan_tick(audio.data(), len, settled);
            expect(settled, "", "softer speech: never falsely settles mid-sentence");
            expect(plan.action == LiveStream::Action::run_words ? "run" : "skip", "run",
                   "softer speech: keeps running encoder during -24 dBFS speech");
            expect(ls.phase() == LiveStream::Phase::speech ? "speech" : "other", "speech",
                   "softer speech: stays in Phase::speech");
            typed += ls.apply_words(audio.data(), len, loud_only, plan.hold_words);
        }
        const std::vector<Word> all_words{
            {"Loud", sr * 3 / 10, sr * 8 / 10, 0.96f, 0.92f},
            {"clause", sr * 8 / 10, sr * 14 / 10, 0.96f, 0.92f},
            {"these", sr * 15 / 10, sr * 20 / 10, 0.95f, 0.90f},
            {"criticisms", sr * 20 / 10, sr * 28 / 10, 0.95f, 0.90f},
            {"are", sr * 28 / 10, sr * 32 / 10, 0.95f, 0.90f},
            {"true.", sr * 32 / 10, sr * 36 / 10, 0.95f, 0.90f},
        };
        for (const size_t len : {sr * 36 / 10, sr * 376 / 100}) {
            auto plan = ls.plan_tick(audio.data(), len, settled);
            typed += ls.apply_words(audio.data(), len, all_words, plan.hold_words);
        }
        typed += ls.finish("Loud clause these criticisms are true.");
        expect(typed, "Loud clause these criticisms are true.", "softer speech: zero words dropped");
    }

    {
        // Cold-onset guard with start_sample == 0 (Cohere often anchors word 0 at frame 0 despite leading room floor)
        // AND uncertainty-monotonic min_runs (low-confidence guess requires 4 agreeing ticks during active speech while
        // confident word commits in 2).
        const size_t sr = stream_rate;
        std::vector<float> audio(sr * 3, 0.f);
        // 500 ms digital silence followed by speech from 0.5 s to 2.5 s.
        for (size_t i = sr / 2; i < sr * 25 / 10; ++i)
            audio[i] = 0.15f * std::sin(2.0f * 3.1415926f * 480.0f * float(i) / float(sr));
        LiveStream ls;
        std::string settled;
        // At 0.72 s, only 220 ms of actual speech have arrived (< 320 ms), even though timed[0].start_sample == 0.
        const std::vector<Word> early_zero_start{
            {"Um", 0, sr * 56 / 100, 0.70f, 0.40f},
            {"well", sr * 56 / 100, sr * 68 / 100, 0.70f, 0.40f},
        };
        auto plan = ls.plan_tick(audio.data(), sr * 68 / 100, settled);
        expect(ls.apply_words(audio.data(), sr * 68 / 100, early_zero_start, plan.hold_words), "",
               "zero-start onset: tick 1 pending");
        plan = ls.plan_tick(audio.data(), sr * 72 / 100, settled);
        expect(ls.apply_words(audio.data(), sr * 72 / 100, early_zero_start, plan.hold_words), "",
               "zero-start onset: holds tentative onset when actual voiced span < 320 ms despite start_sample == 0");

        // Once speech reaches 1.6 s, a low-confidence word (c=0.40, m=0.06) needs 4 agreeing ticks during active speech
        // instead of committing on tick 2.
        const std::vector<Word> low_conf{
            {"Under", sr * 50 / 100, sr * 90 / 100, 0.40f, 0.06f},
            {"pressure", sr * 90 / 100, sr * 130 / 100, 0.95f, 0.90f},
            {"now", sr * 130 / 100, sr * 155 / 100, 0.95f, 0.90f},
        };
        LiveStream ls_conf;
        expect(ls_conf.apply_words(audio.data(), sr * 160 / 100, low_conf, 2), "", "low-conf: tick 1 held");
        expect(ls_conf.apply_words(audio.data(), sr * 168 / 100, low_conf, 2), "", "low-conf: tick 2 still held");
        expect(ls_conf.apply_words(audio.data(), sr * 176 / 100, low_conf, 2), "", "low-conf: tick 3 still held");
        expect(ls_conf.apply_words(audio.data(), sr * 184 / 100, low_conf, 2), "Under",
               "low-conf: commits once 4 consecutive ticks agree");
    }

    {
        // finish_with() must clamp pad-overshoot timestamps to tail_len and repair collapsed frame-0 prefixes just like
        // step()/apply_words(), so a Pass::finish collapse + prefix contraction ("I have" -> "I've") never loses the
        // anchor and skips an untyped word ("new").
        const size_t sr = stream_rate;
        std::vector<float> audio(sr * 3, 0.f);
        for (size_t i = sr * 2 / 10; i < sr * 26 / 10; ++i)
            audio[i] = 0.14f * std::sin(2.0f * 3.1415926f * 520.0f * float(i) / float(sr));
        LiveStream ls;
        std::string settled, typed;
        const std::vector<Word> committed_tick{
            {"I", sr * 20 / 100, sr * 40 / 100, 0.95f, 0.90f},
            {"have", sr * 40 / 100, sr * 64 / 100, 0.95f, 0.90f},
            {"been", sr * 64 / 100, sr * 88 / 100, 0.95f, 0.90f},
            {"using", sr * 88 / 100, sr * 120 / 100, 0.95f, 0.90f},
            {"this", sr * 120 / 100, sr * 152 / 100, 0.95f, 0.90f},
        };
        // Commit all 5 words across 3 agreeing ticks (leaving pending empty).
        for (const size_t len : {sr * 156 / 100, sr * 182 / 100, sr * 196 / 100}) {
            (void)ls.plan_tick(audio.data(), len, settled);
            typed += ls.apply_words(audio.data(), len, committed_tick, 0);
        }
        expect(typed, "I have been using this", "finish_with collapse: prefix committed");
        const size_t tail_len = sr * 240 / 100;
        const auto fin = ls.finish_with(audio.data(), tail_len, [&](const std::vector<float> &, LiveStream::Pass) {
            return std::vector<Word>{
                {"I've", 0, 640, 0.95f, 0.90f},
                {"been", 0, 640, 0.95f, 0.90f},
                {"using", 0, 640, 0.95f, 0.90f},
                {"this", 0, 640, 0.95f, 0.90f},
                {"new", sr * 152 / 100, sr * 190 / 100, 0.95f, 0.90f},
                {"model.", sr * 190 / 100, tail_len + sr * 16 / 100, 0.95f, 0.90f},
            };
        });
        typed += fin.typed;
        expect(typed, "I have been using this new model.",
               "finish_with collapse: repairs collapsed prefix so 'new' is never dropped");
        expect(fin.words.back().end_sample <= tail_len ? "clamped" : "overshoot", "clamped",
               "finish_with collapse: clamps pad-overshoot end_sample to tail_len");
    }

    {
        // unheard_quiet(): a short (< 150 ms gate_span) speech onset after the last evaluated word pause must NOT be
        // treated as quiet, while unheard == 0 or a short silent tail still skips redundant finish ASR.
        const size_t sr = stream_rate;
        // 1.0 s speech, 0.65 s pause (word_pause reached at 1.65 s), then 0.10 s (< 150 ms) new speech.
        const size_t eval_end = sr * 165 / 100;
        const size_t short_unheard = sr * 10 / 100; // 100 ms < 150 ms gate_span
        std::vector<float> silent_tail(eval_end + short_unheard, 0.f);
        for (size_t i = sr * 2 / 10; i < sr; ++i)
            silent_tail[i] = 0.15f * std::sin(2.0f * 3.1415926f * 600.0f * float(i) / float(sr));
        std::vector<float> speech_tail = silent_tail;
        for (size_t i = eval_end; i < eval_end + short_unheard; ++i)
            speech_tail[i] = 0.15f * std::sin(2.0f * 3.1415926f * 600.0f * float(i) / float(sr));

        LiveStream ls;
        std::string settled;
        const std::vector<Word> w{{"hello.", sr * 2 / 10, sr, 0.95f, 0.90f}};
        (void)ls.plan_tick(silent_tail.data(), sr, settled);
        (void)ls.apply_words(silent_tail.data(), sr, w, 2);
        const auto pause_plan = ls.plan_tick(silent_tail.data(), eval_end, settled);
        expect(pause_plan.action == LiveStream::Action::run_words && pause_plan.hold_words == 0 ? "pause" : "other",
               "pause", "unheard_quiet: word pause commits pending");
        expect(ls.apply_words(silent_tail.data(), eval_end, w, 0), "hello", "unheard_quiet: pending cleared");
        expect(ls.needs_finish_asr(silent_tail.data(), eval_end) ? "yes" : "no", "no",
               "unheard_quiet: unheard == 0 skips finish ASR");
        expect(ls.needs_finish_asr(silent_tail.data(), silent_tail.size()) ? "yes" : "no", "no",
               "unheard_quiet: 100 ms silent tail skips finish ASR");
        expect(ls.needs_finish_asr(speech_tail.data(), speech_tail.size()) ? "yes" : "no", "yes",
               "unheard_quiet: 100 ms (< 150 ms gate_span) speech onset triggers finish ASR");
    }

    {
        // FP-4 Defect 1: Severe-noise (+5 dB, 0 dB, and -5 dB SNR) pause detection without the +5.95 dB singularity:
        // commits final words at 300 ms and '.' at 900 ms across all SNRs, freezes ANE ticks when speech stands above
        // the 1.8x wake gate (+5 dB), stays awake in 0/-5 dB noise so resumed speech is never missed, and rejects
        // ongoing 0 dB speech or post-trim softer clean speech.
        const size_t sr = stream_rate;
        const auto run_severe_snr = [&](float noise_rms, float speech_rms_target, bool expect_gated, const char *label) {
            uint32_t seed = 54321u;
            std::vector<float> audio(6 * sr, 0.f);
            for (float &x : audio) {
                seed = seed * 1664525u + 1013904223u;
                x = noise_rms * 1.7320508f * (float(seed >> 8) / 8388608.f - 1.f);
            }
            const std::vector<Word> spoken{
                {"Signal", sr * 4 / 10, sr * 9 / 10, 0.95f},
                {"clear.", sr * 10 / 10, sr * 16 / 10, 0.95f},
                {"Resumed!", sr * 38 / 10, sr * 45 / 10, 0.95f},
            };
            const float peak = speech_rms_target * 1.41421356f;
            for (const auto &w : spoken)
                for (size_t i = w.start_sample; i < w.end_sample; ++i)
                    audio[i] += peak * std::sin(2.0f * 3.1415926f * 320.0f * float(i) / float(sr));

            const auto model = [&](size_t off, size_t end) { return heard(spoken, off, end); };
            LiveStream ls;
            const auto wp = drive(ls, audio, 0, sr * 22 / 10, model);
            expect(wp.typed, "Signal clear", (std::string(label) + ": last word commits at word pause").c_str());
            expect(ls.agreement().open_tail ? "open" : "closed", "open",
                   (std::string(label) + ": period held until utterance pause").c_str());
            if (expect_gated) {
                expect(ls.phase() == LiveStream::Phase::paused ? "paused" : "other", "paused",
                       (std::string(label) + ": enters Phase::paused above wake gate").c_str());
            }
            const auto up = drive(ls, audio, sr * 22 / 10, sr * 30 / 10, model);
            expect(up.typed, ".", (std::string(label) + ": period settles at utterance pause").c_str());
            if (expect_gated) {
                expect(up.evals, 0, (std::string(label) + ": settled pause costs zero ANE passes").c_str());
                expect(ls.phase() == LiveStream::Phase::settled || ls.phase() == LiveStream::Phase::idle ? "settled"
                                                                                                          : "speech",
                       "settled", (std::string(label) + ": enters Phase::settled/idle").c_str());
            }
            // Speech resuming at the same SNR after a 2.2 s pause must NEVER be missed by a deaf wake gate.
            const auto resumed = drive(ls, audio, sr * 30 / 10, audio.size(), model);
            expect(resumed.typed, " Resumed!", (std::string(label) + ": resumed speech after pause is typed live").c_str());
        };
        run_severe_snr(0.08f, 0.1422f, false, "+5 dB SNR");
        run_severe_snr(0.08f, 0.08f, false, "0 dB SNR");
        run_severe_snr(0.10f, 0.05623f, false, "-5 dB SNR");
        run_severe_snr(0.03f, 0.095f, true, "+10 dB SNR");

        // Control: ongoing 0 dB speech (while ASR lags > 900 ms) must NOT falsely trigger a word/utterance pause.
        {
            uint32_t seed = 98765u;
            std::vector<float> audio(3 * sr, 0.f);
            for (float &x : audio) {
                seed = seed * 1664525u + 1013904223u;
                x = 0.08f * 1.7320508f * (float(seed >> 8) / 8388608.f - 1.f);
            }
            for (size_t i = sr * 4 / 10; i < sr * 28 / 10; ++i)
                audio[i] += 0.08f * 1.41421356f * std::sin(2.0f * 3.1415926f * 320.0f * float(i) / float(sr));
            LiveStream ls;
            std::string settled;
            const std::vector<Word> lagging{
                {"Ongoing", sr * 4 / 10, sr * 9 / 10, 0.95f},
                {"speech", sr * 9 / 10, sr * 14 / 10, 0.95f},
            };
            for (size_t len = sr * 15 / 10; len <= sr * 25 / 10; len += sr * 16 / 100) {
                const auto plan = ls.plan_tick(audio.data(), len, settled);
                expect(settled, "", "0 dB ongoing speech: never falsely settles");
                expect(plan.action == LiveStream::Action::run_words ? "run" : "skip", "run",
                       "0 dB ongoing speech: keeps running encoder");
                expect(ls.phase() == LiveStream::Phase::speech ? "speech" : "other", "speech",
                       "0 dB ongoing speech: stays in Phase::speech");
                (void)ls.apply_words(audio.data(), len, lagging, plan.hold_words);
            }
        }

        // Control: post-trim clean room with zero silence left in window — running noise floor must remember the
        // pre-trim room floor so softer continuing speech (0.156 -> 0.078 RMS) never falsely splits mid-sentence.
        {
            uint32_t seed = 13579u;
            std::vector<float> audio(sr * 10, 0.f);
            for (float &x : audio) {
                seed = seed * 1664525u + 1013904223u;
                x = 0.0005f * 1.7320508f * (float(seed >> 8) / 8388608.f - 1.f); // -66 dBFS room floor
            }
            for (size_t i = sr * 3 / 10; i < sr * 85 / 10; ++i)
                audio[i] += 0.22f * std::sin(2.0f * 3.1415926f * 320.0f * float(i) / float(sr));
            for (size_t i = sr * 85 / 10; i < audio.size(); ++i)
                audio[i] += 0.11f * std::sin(2.0f * 3.1415926f * 340.0f * float(i) / float(sr));
            LiveStream ls;
            std::string settled;
            const std::vector<Word> before_trim{
                {"w0", sr * 3 / 10, sr * 15 / 10, 0.95f},
                {"w1", sr * 15 / 10, sr * 30 / 10, 0.95f},
                {"w2", sr * 30 / 10, sr * 55 / 10, 0.95f},
                {"w3", sr * 60 / 10, sr * 84 / 10, 0.95f},
            };
            ls.plan_tick(audio.data(), sr * 86 / 10, settled);
            ls.apply_words(audio.data(), sr * 86 / 10, before_trim, 1);
            ls.apply_words(audio.data(), sr * 86 / 10, before_trim, 1);
            expect(ls.offset() >= sr * 30 / 10 ? "trimmed" : "untrimmed", "trimmed",
                   "post-trim floor: leading room silence trimmed out of window");
            const size_t off = ls.offset();
            const std::vector<Word> shifted{
                {"w2", sr * 30 / 10 - off, sr * 55 / 10 - off, 0.95f},
                {"w3", sr * 60 / 10 - off, sr * 84 / 10 - off, 0.95f},
            };
            for (size_t abs_end = sr * 88 / 10; abs_end <= sr * 98 / 10; abs_end += sr * 16 / 100) {
                const auto plan = ls.plan_tick(audio.data() + off, abs_end - off, settled);
                expect(settled, "", "post-trim floor: softer ongoing speech never falsely settles");
                expect(ls.phase() == LiveStream::Phase::speech ? "speech" : "other", "speech",
                       "post-trim floor: stays in Phase::speech after trim");
                (void)ls.apply_words(audio.data() + off, abs_end - off, shifted, plan.hold_words);
            }
        }
    }

    {
        // FP-4 Defect 2: Age-decayed uncertain_agreement prevents mature low-confidence words from HoL-blocking
        // subsequent confident words while preserving 4-tick stability for fresh frontier words.
        const size_t sr = stream_rate;
        std::vector<float> audio(sr * 3, 0.f);
        for (size_t i = sr * 3 / 10; i < sr * 25 / 10; ++i)
            audio[i] = 0.15f * std::sin(2.0f * 3.1415926f * 480.0f * float(i) / float(sr));

        // (a) Mature uncertain word (>= 1200 ms behind frontier) commits on 2 agreeing ticks and unblocks following words.
        {
            const std::vector<Word> mature{
                {"opaque", sr * 30 / 100, sr * 60 / 100, 0.40f, 0.06f},
                {"and", sr * 60 / 100, sr * 90 / 100, 0.96f, 0.90f},
                {"clear", sr * 90 / 100, sr * 130 / 100, 0.96f, 0.90f},
                {"words", sr * 130 / 100, sr * 170 / 100, 0.96f, 0.90f},
                {"tail", sr * 170 / 100, sr * 195 / 100, 0.96f, 0.90f},
            };
            LiveStream ls;
            expect(ls.apply_words(audio.data(), sr * 200 / 100, mature, 1), "", "mature uncertain: tick 1 pending");
            expect(ls.apply_words(audio.data(), sr * 208 / 100, mature, 1), "opaque and clear words",
                   "mature uncertain: >= 1200 ms old commits in 2 ticks and unblocks confident followers");
        }
        // (b) Mid-age uncertain word (in [880 ms, 1200 ms) behind frontier) decays to 3 agreeing ticks.
        {
            const std::vector<Word> mid_age{
                {"mid", sr * 40 / 100, sr * 80 / 100, 0.40f, 0.06f},
                {"next", sr * 80 / 100, sr * 130 / 100, 0.95f, 0.90f},
                {"tail", sr * 130 / 100, sr * 165 / 100, 0.95f, 0.90f},
            };
            LiveStream ls;
            expect(ls.apply_words(audio.data(), sr * 172 / 100, mid_age, 2), "", "mid-age uncertain: tick 1 held");
            expect(ls.apply_words(audio.data(), sr * 180 / 100, mid_age, 2), "", "mid-age uncertain: tick 2 held");
            expect(ls.apply_words(audio.data(), sr * 188 / 100, mid_age, 2), "mid",
                   "mid-age uncertain: commits on tick 3 once age >= 880 ms");
        }
        // (c) Fresh frontier uncertain word (< 880 ms behind frontier) still requires 4 agreeing ticks.
        {
            const std::vector<Word> fresh{
                {"fresh", sr * 80 / 100, sr * 120 / 100, 0.40f, 0.06f},
                {"next", sr * 120 / 100, sr * 145 / 100, 0.95f, 0.90f},
                {"tail", sr * 145 / 100, sr * 158 / 100, 0.95f, 0.90f},
            };
            LiveStream ls;
            expect(ls.apply_words(audio.data(), sr * 160 / 100, fresh, 2), "", "fresh uncertain: tick 1 held");
            expect(ls.apply_words(audio.data(), sr * 168 / 100, fresh, 2), "", "fresh uncertain: tick 2 held");
            expect(ls.apply_words(audio.data(), sr * 176 / 100, fresh, 2), "", "fresh uncertain: tick 3 held");
            expect(ls.apply_words(audio.data(), sr * 184 / 100, fresh, 2), "fresh",
                   "fresh uncertain: requires 4 agreeing ticks inside 880 ms frontier");
        }
    }

    {
        // macOS stuck-last-word regressions:
        // (1) CoreAudio ±2 LSB (6e-5 RMS) startup warmup + 20 ms HPF fade-in + -40 dBFS steady room noise:
        //     env_floor_rms_ must NOT latch to the 6e-5 warmup and permanently trap the last word in pending.
        const size_t sr = stream_rate;
        {
            uint32_t seed = 314159u;
            const auto uniform = [&] {
                seed = seed * 1664525u + 1013904223u;
                return 1.7320508f * (float(seed >> 8) / 8388608.f - 1.f);
            };
            std::vector<float> audio(sr * 5, 0.f);
            const size_t warmup = sr * 8 / 100; // 80 ms ADC warmup at +-2 LSB (~6e-5 RMS > 1e-6)
            for (size_t i = 0; i < warmup; ++i)
                audio[i] = 6e-5f * uniform();
            for (size_t i = warmup; i < audio.size(); ++i) {
                const float gain = (i - warmup) < HighPassFilter::fade_in_samples
                                       ? float(i - warmup) / float(HighPassFilter::fade_in_samples)
                                       : 1.f;
                audio[i] = gain * 0.010f * uniform(); // -40 dBFS room noise (> -43 dBFS ambient_ceiling_rms)
            }
            const std::vector<Word> spoken{
                {"Open", sr * 4 / 10, sr * 9 / 10, 0.95f},
                {"the", sr * 9 / 10, sr * 12 / 10, 0.95f},
                {"window.", sr * 12 / 10, sr * 18 / 10, 0.95f},
            };
            for (const auto &w : spoken)
                for (size_t i = w.start_sample; i < w.end_sample; ++i)
                    audio[i] += 0.18f * std::sin(2.0f * 3.1415926f * 340.0f * float(i) / float(sr));
            LiveStream ls;
            const auto wp = drive(ls, audio, 0, sr * 24 / 10, [&](size_t off, size_t end) { return heard(spoken, off, end); });
            expect(wp.typed, "Open the window",
                   "macos warmup -40 dBFS: last word commits at word pause instead of staying stuck");
            expect(ls.agreement().pending.empty() ? "empty" : "stuck", "empty",
                   "macos warmup -40 dBFS: zero pending words after word pause");
            const auto up = drive(ls, audio, sr * 24 / 10, sr * 32 / 10,
                                  [&](size_t off, size_t end) { return heard(spoken, off, end); });
            expect(up.typed, ".", "macos warmup -40 dBFS: period settles at utterance pause");
            expect(ls.phase() == LiveStream::Phase::settled || ls.phase() == LiveStream::Phase::idle ? "settled" : "speech",
                   "settled", "macos warmup -40 dBFS: enters Phase::settled");
        }
        // (2) Unsteady room noise (-42 dBFS oscillating 1.5 Hz, CV > 0.5, breathing/HVAC/traffic):
        //     must commit the last word promptly instead of rejecting on 60 ms trough noise_floor.
        {
            uint32_t seed = 271828u;
            const auto uniform = [&] {
                seed = seed * 1664525u + 1013904223u;
                return 1.7320508f * (float(seed >> 8) / 8388608.f - 1.f);
            };
            std::vector<float> audio(sr * 5, 0.f);
            for (size_t i = 0; i < audio.size(); ++i) {
                const float mod = 1.f + 0.85f * std::sin(2.0f * 3.1415926f * 1.5f * float(i) / float(sr));
                audio[i] = 0.008f * mod * uniform();
            }
            const std::vector<Word> spoken{
                {"Check", sr * 4 / 10, sr * 9 / 10, 0.95f},
                {"pauses.", sr * 9 / 10, sr * 16 / 10, 0.95f},
            };
            for (const auto &w : spoken)
                for (size_t i = w.start_sample; i < w.end_sample; ++i)
                    audio[i] += 0.18f * std::sin(2.0f * 3.1415926f * 320.0f * float(i) / float(sr));
            LiveStream ls;
            const auto wp = drive(ls, audio, 0, sr * 24 / 10, [&](size_t off, size_t end) { return heard(spoken, off, end); });
            expect(wp.typed, "Check pauses",
                   "unsteady room noise: last word commits at word pause instead of staying stuck");
            expect(ls.agreement().pending.empty() ? "empty" : "stuck", "empty",
                   "unsteady room noise: zero pending words after word pause");
        }
        // (3) Early word_end timestamp (model ends word 350 ms before trailing fricative /z/ stops):
        //     pause detection must judge the trailing quiet span rather than letting full_level poison it for 2+ s.
        {
            uint32_t seed = 161803u;
            const auto uniform = [&] {
                seed = seed * 1664525u + 1013904223u;
                return 1.7320508f * (float(seed >> 8) / 8388608.f - 1.f);
            };
            std::vector<float> audio(sr * 5, 0.f);
            for (float &x : audio)
                x = 0.012f * uniform(); // -38 dBFS room noise
            // Acoustic speech runs to 2.0 s, but model reports word_end at 1.65 s (350 ms early).
            for (size_t i = sr * 4 / 10; i < sr * 20 / 10; ++i)
                audio[i] += 0.18f * std::sin(2.0f * 3.1415926f * 320.0f * float(i) / float(sr));
            const std::vector<Word> spoken{
                {"across", sr * 4 / 10, sr * 10 / 10, 0.95f},
                {"pauses.", sr * 10 / 10, sr * 165 / 100, 0.95f},
            };
            LiveStream ls;
            // Drive to 2.5 s (500 ms after true speech end at 2.0 s): must already be typed!
            const auto wp = drive(ls, audio, 0, sr * 25 / 10, [&](size_t off, size_t end) { return heard(spoken, off, end); });
            expect(wp.typed, "across pauses",
                   "early word_end: last word commits 300 ms after acoustic tail ends despite early word_end");
        }
        // (4) Eternal-law bounded tail release under AGC/music/babble where noise NEVER drops below speech:
        //     once the model stops adding words and repeats the final word identically for >= tail_release_runs
        //     with >= tail_release_age wordless tail, the word releases with Tail::open while Phase stays speech.
        {
            std::vector<float> audio(sr * 4, 0.f);
            // Constant 0.15 peak tone + louder AGC/music swell after speech so amplitude VAD NEVER triggers!
            for (size_t i = 0; i < audio.size(); ++i) {
                const float amp = i < sr * 14 / 10 ? 0.15f : 0.20f;
                audio[i] = amp * std::sin(2.0f * 3.1415926f * 380.0f * float(i) / float(sr));
            }
            const std::vector<Word> spoken{
                {"Done", sr * 4 / 10, sr * 9 / 10, 0.95f},
                {"now.", sr * 9 / 10, sr * 14 / 10, 0.95f},
            };
            LiveStream ls;
            const auto d = drive(ls, audio, 0, sr * 22 / 10, [&](size_t off, size_t end) { return heard(spoken, off, end); });
            expect(d.typed, "Done now", "agc/babble eternal law: mature stable last word releases without acoustic pause");
            expect(ls.agreement().pending.empty() ? "empty" : "stuck", "empty",
                   "agc/babble eternal law: nothing stays trapped in pending");
            expect(ls.agreement().open_tail ? "open" : "closed", "open",
                   "agc/babble eternal law: terminal period stays open until pause or stop");
            expect(ls.phase() == LiveStream::Phase::speech ? "speech" : "other", "speech",
                   "agc/babble eternal law: stays in Phase::speech so encoder never goes deaf");
            const auto fin = ls.finish_with(audio.data(), sr * 22 / 10,
                                            [&](const std::vector<float> &, LiveStream::Pass) { return spoken; });
            expect(fin.typed, ".", "agc/babble eternal law: stop closes the held period cleanly");
        }
        // (5) finish_with() timed says_nothing fallback: when Pass::finish returns an unanchored/drifted timed
        //     transcript (TimedWords resume_point == nullopt, but PlainWords would wrongly match/drop pending when
        //     new_speech is true), finish_with() must settle the held last word from last_words_ rather than dropping it.
        {
            std::vector<float> audio(sr * 3 + sr / 5);
            for (size_t i = 0; i < audio.size(); ++i)
                audio[i] = 0.15f * std::sin(2.0f * 3.1415926f * 440.0f * float(i) / float(sr));
            LiveStream ls;
            std::string settled;
            ls.plan_tick(audio.data(), sr * 3, settled);
            const std::vector<Word> good{
                {"one", 4000, 12000, 0.95f},   {"two", 12000, 20000, 0.95f}, {"three", 20000, 28000, 0.95f},
                {"four", 28000, 36000, 0.95f}, {"five.", 36000, 44000, 0.95f},
            };
            ls.apply_words(audio.data(), sr * 3, good, 1);
            expect(ls.apply_words(audio.data(), sr * 3, good, 1), "one two three four",
                   "finish fallback: prefix committed");
            // Pass::finish has timestamps drifted > 640 ms and drops 'five.' (e.g. abrupt stop glitch) with 200 ms
            // extra audio (new_speech == true): TimedWords resume_point fails (says_nothing == true), must settle
            // 'five.' from cache instead of falling through to untimed PlainWords and dropping it!
            const std::vector<Word> drifted_short{
                {"one", 40000, 42000, 0.95f},
                {"two", 42000, 44000, 0.95f},
                {"three", 44000, 46000, 0.95f},
                {"four", 46000, 48000, 0.95f},
            };
            const auto fin = ls.finish_with(audio.data(), sr * 3 + sr / 5,
                                            [&](const std::vector<float> &, LiveStream::Pass) { return drifted_short; });
            expect(fin.typed, " five.",
                   "finish fallback: timed says_nothing settles held last word from cache instead of untimed drop");
        }
    }

    {
        // Eternal laws P0.1, P0.2, P1.1, P1.2, P1.3, P1.4, P1.7 (Astra T3..T6, T9).
        const size_t sr = stream_rate;
        std::vector<float> active(50000);
        for (size_t i = 0; i < active.size(); ++i)
            active[i] = (i % 16 < 8) ? 0.1f : -0.1f;

        // T3 (P0.1): Cached settlement & finish_with() conserve identical repeated pending final word (" go").
        {
            LiveStream ls;
            const std::vector<Word> u{{"foo", 0, 1600, 1.f}, {"bar", 1600, 3200, 1.f}, {"different", 3200, 5000, 1.f}};
            std::vector<Word> v{{"bar", 1600, 3200, 1.f}};
            for (size_t i = 2; i < 7; ++i)
                v.push_back({"go", 1600 * i, 1600 * (i + 1), 1.f});
            ls.step(active.data(), 7680, [&](const std::vector<float> &, LiveStream::Pass) { return u; });
            ls.step(active.data(), 8960, [&](const std::vector<float> &, LiveStream::Pass) { return u; });
            ls.step(active.data(), 11520, [&](const std::vector<float> &, LiveStream::Pass) { return v; });
            ls.step(active.data(), 12800, [&](const std::vector<float> &, LiveStream::Pass) { return v; });
            const auto fin = ls.finish_with(active.data(), 12800,
                                            [&](const std::vector<float> &, LiveStream::Pass) { return v; });
            expect(fin.text(), " go", "P0.1 T3: finish_with conserves identical repeated pending word");

            // Also verify utterance-pause settle() conserves the identical repeated pending word via r_cache.
            LiveStream ls_settle;
            std::vector<float> padded = active;
            padded.resize(12800 + sr * 2, 0.f);
            std::fill(padded.begin() + 12800, padded.end(), 0.f);
            ls_settle.step(padded.data(), 7680, [&](const std::vector<float> &, LiveStream::Pass) { return u; });
            ls_settle.step(padded.data(), 8960, [&](const std::vector<float> &, LiveStream::Pass) { return u; });
            ls_settle.step(padded.data(), 11520, [&](const std::vector<float> &, LiveStream::Pass) { return v; });
            ls_settle.step(padded.data(), 12800, [&](const std::vector<float> &, LiveStream::Pass) { return v; });
            const auto settled_step = ls_settle.step(
                padded.data(), 12800 + LiveStream::utterance_pause,
                [&](const std::vector<float> &, LiveStream::Pass) { return v; });
            expect(settled_step.settled, " go", "P0.1 T3: cached settle() conserves identical repeated pending word");
        }

        // T4a (P0.2): Authoritative watermark typed_end forbids re-emitting words with end <= typed_end.
        {
            const std::vector<Word> w{
                {"go", 0, 3200, 1.f}, {"stop", 3200, 6400, 1.f}, {"go", 6400, 9600, 1.f}, {"last", 9600, 12800, 1.f}};
            LiveStream ls;
            ls.step(active.data(), 12800, [&](const std::vector<float> &, LiveStream::Pass) { return w; });
            ls.step(active.data(), 14080, [&](const std::vector<float> &, LiveStream::Pass) { return w; });
            auto revised = w;
            revised[2].text = "now";
            const auto fin = ls.finish_with(active.data(), 14080,
                                            [&](const std::vector<float> &, LiveStream::Pass) { return revised; });
            expect(fin.text(), " last", "P0.2 T4a: watermark prevents lexical back-jump behind typed_end");

            // Variant where a new identical word follows past typed_end: must emit " go last", not swallow "go".
            LiveStream ls2;
            ls2.step(active.data(), 12800, [&](const std::vector<float> &, LiveStream::Pass) { return w; });
            ls2.step(active.data(), 14080, [&](const std::vector<float> &, LiveStream::Pass) { return w; });
            const std::vector<Word> shifted_go{{"go", 0, 3200, 1.f},
                                               {"stop", 3200, 6400, 1.f},
                                               {"now", 6400, 9600, 1.f},
                                               {"go", 9600, 12800, 1.f},
                                               {"last", 12800, 16000, 1.f}};
            const auto fin2 = ls2.finish_with(active.data(), 16000,
                                              [&](const std::vector<float> &, LiveStream::Pass) { return shifted_go; });
            expect(fin2.text(), " go last", "P0.2 T4a: future repeated word past watermark is never swallowed");
        }

        // T4b (P0.2): Future final word with s_i > typed_end + 8000 survives missing anchor instead of min(|C|, |W|).
        {
            LiveStream ls;
            for (const size_t n : {size_t(11520), size_t(12800), size_t(14080), size_t(15360), size_t(16640)}) {
                ls.step(active.data(), n, [&](const std::vector<float> &, LiveStream::Pass) {
                    return std::vector<Word>{{"one", 0, 3200, 1.f}, {"two", 3200, 6400, 1.f}};
                });
            }
            const auto fin = ls.finish_with(active.data(), 20480, [&](const std::vector<float> &, LiveStream::Pass) {
                return std::vector<Word>{{"three", 16960, 20160, 1.f}};
            });
            expect(fin.text(), " three", "P0.2 T4b: future word >500 ms past typed_end survives missing anchor");
        }

        // T5a (P1.1): Anchor recovery shrinking committed_count must not underflow size_t in dropped-tail detection.
        {
            const std::vector<Word> w{
                {"go", 0, 3200, 1.f}, {"stop", 3200, 6400, 1.f}, {"go", 6400, 9600, 1.f}, {"last", 9600, 12800, 1.f}};
            LiveStream ls;
            ls.step(active.data(), 12800, [&](const std::vector<float> &, LiveStream::Pass) { return w; });
            ls.step(active.data(), 14080, [&](const std::vector<float> &, LiveStream::Pass) { return w; });
            for (const size_t n : {size_t(15360), size_t(16640), size_t(17920)}) {
                ls.step(active.data(), n, [&](const std::vector<float> &, LiveStream::Pass) {
                    return std::vector<Word>{{"revision", 0, 6400, 1.f}};
                });
            }
            expect(ls.needs_finish_asr(active.data(), 17920) ? "yes" : "no", "yes",
                   "P1.1 T5a: anchor shrink sets tail_dropped_ without unsigned underflow");
        }

        // T5b & T5c (P1.2, P1.3): 1 zero sample is no new speech; empty hypothesis preserves recoverable pending word.
        {
            const std::vector<Word> v{{"first", 0, 3200, 1.f}, {"last", 3200, 9000, 1.f}};
            std::vector<float> zero_tail = active;
            zero_tail[12800] = 0.f;
            for (const size_t extra : {size_t(0), size_t(1), size_t(1280)}) {
                LiveStream ls;
                ls.step(zero_tail.data(), 11520, [&](const std::vector<float> &, LiveStream::Pass) { return v; });
                ls.step(zero_tail.data(), 12800, [&](const std::vector<float> &, LiveStream::Pass) { return v; });
                if (extra == 1280) {
                    ls.step(zero_tail.data(), 14080,
                            [&](const std::vector<float> &, LiveStream::Pass) { return std::vector<Word>{}; });
                }
                const auto fin = ls.finish_with(zero_tail.data(), 12800 + extra,
                                                [&](const std::vector<float> &, LiveStream::Pass) {
                                                    return extra == 1280 ? std::vector<Word>{}
                                                                         : std::vector<Word>{v[0]};
                                                });
                expect(fin.text(), " last",
                       extra == 0   ? "P1.2 control: zero-extension preserves held word"
                       : extra == 1 ? "P1.2 T5b: single zero sample never triggers revision omission"
                                    : "P1.3 T5c: empty hypothesis preserves recoverable final word");
            }
        }

        // T6 (P1.4): Right-horizon applies at window_len == right_horizon (6400 samples = 400 ms).
        {
            LiveStream ls;
            const std::vector<Word> t{{"early", 0, 5120, 1.f}, {"end", 5120, 7680, 1.f}};
            ls.step(active.data(), 5120, [&](const std::vector<float> &, LiveStream::Pass) { return t; });
            const auto tick2 = ls.step(active.data(), 6400, [&](const std::vector<float> &, LiveStream::Pass) { return t; });
            expect(tick2.text(), "", "P1.4 T6: 400 ms boundary enforces 160 ms fast_horizon on word age");
        }

        // T9 (P1.7): same_word preserves meaning-bearing signs/operators/units while folding sentence decoration,
        // and rejects overlong RFC 3629 UTF-8 / UTF-16 surrogate halves rather than folding them as ASCII punctuation.
        expect(!same_word("-5", "5") && !same_word("C++", "C") && !same_word("$100", "100") &&
                       !same_word("50%", "50") && same_word("hello,", "Hello") &&
                       same_word("\xE2\x80\x9EJa.\xE2\x80\x9C", "ja") &&
                       !same_word("hello\xC0\xAE", "hello") && !same_word("hello\xE0\x80\xAE", "hello") &&
                       !same_word("a\xED\xA0\x80", "a\xED\xBF\xBF")
                   ? "ok"
                   : "bad",
               "ok", "P1.7 T9: same_word preserves meaning-bearing punctuation and enforces RFC 3629 UTF-8");
    }

    {
        // macOS word-doubling regressions (frame-0 collapse + pre_roll, mid-utterance pause + onset jitter,
        // 1-for-1 revision across >500 ms pause, and pause-stretched recover_anchor).
        const size_t sr = stream_rate;
        const auto add_tone = [&](std::vector<float> &buf, size_t from, size_t to) {
            for (size_t i = from; i < std::min(to, buf.size()); ++i)
                buf[i] = 0.15f * std::sin(2.0f * 3.1415926f * 520.0f * float(i) / float(sr));
        };

        // (1a) Word 0 frame-0 collapse + 500 ms pre_roll ("Fix Fix the").
        {
            std::vector<float> audio(sr * 3, 0.f);
            add_tone(audio, LiveStream::pre_roll, 12800); // "Fix" after 500 ms pre_roll
            // 400 ms pause [12800, 19200) commits "Fix" while still 1 word
            add_tone(audio, 19200, 24000); // "the"
            add_tone(audio, 24000, 28800); // "bug."
            LiveStream ls;
            const std::vector<Word> collapsed{{"Fix", 0, 1280, 0.95f}};
            const std::vector<Word> expanded{
                {"Fix", LiveStream::pre_roll, 19200, 0.95f},
                {"the", 19200, 24000, 0.95f},
                {"bug.", 24000, 28800, 0.95f},
            };
            std::string typed;
            typed += ls.step(audio.data(), 17600, [&](const std::vector<float> &, LiveStream::Pass) { return collapsed; }).text();
            typed += ls.step(audio.data(), 19200, [&](const std::vector<float> &, LiveStream::Pass) { return collapsed; }).text();
            typed += ls.step(audio.data(), 28800, [&](const std::vector<float> &, LiveStream::Pass) { return expanded; }).text();
            typed += ls.step(audio.data(), 30400, [&](const std::vector<float> &, LiveStream::Pass) { return expanded; }).text();
            typed += ls.finish_with(audio.data(), 32000, [&](const std::vector<float> &, LiveStream::Pass) { return expanded; }).text();
            expect(typed, "Fix the bug.", "doubling 1a: word 0 frame-0 collapse + 500 ms pre_roll never doubles");
        }

        // (1b) Word 0 frame-0 collapse with >640 ms leading silence ("AI AI Ultra"): directly requires single-word repair.
        {
            std::vector<float> audio(sr * 3, 0.f);
            add_tone(audio, 11200, 16000); // "AI" at 700 ms (> 640 ms anchor_time_slack)
            // 400 ms pause [16000, 22400) commits "AI" while still 1 word
            add_tone(audio, 22400, 28800); // "Ultra."
            LiveStream ls;
            const std::vector<Word> collapsed{{"AI", 0, 1280, 0.95f}};
            const std::vector<Word> expanded{
                {"AI", 11200, 22400, 0.95f},
                {"Ultra.", 22400, 28800, 0.95f},
            };
            std::string typed;
            typed += ls.step(audio.data(), 20800, [&](const std::vector<float> &, LiveStream::Pass) { return collapsed; }).text();
            typed += ls.step(audio.data(), 22400, [&](const std::vector<float> &, LiveStream::Pass) { return collapsed; }).text();
            typed += ls.step(audio.data(), 30400, [&](const std::vector<float> &, LiveStream::Pass) { return expanded; }).text();
            typed += ls.step(audio.data(), 32000, [&](const std::vector<float> &, LiveStream::Pass) { return expanded; }).text();
            typed += ls.finish_with(audio.data(), 33600, [&](const std::vector<float> &, LiveStream::Pass) { return expanded; }).text();
            expect(typed, "AI Ultra.", "doubling 1b: word 0 frame-0 collapse past 640 ms never doubles");
        }

        // (2) Mid-utterance pause + 2-frame onset jitter ("first principles principles implementation").
        {
            std::vector<float> audio(sr * 4, 0.f);
            add_tone(audio, 4000, 10000);  // "first"
            add_tone(audio, 10000, 16000); // "principles"
            // 1.0 s pause [16000, 32000)
            add_tone(audio, 32000, 40000); // "implementation."
            LiveStream ls;
            const std::vector<Word> before_pause{
                {"first", 4000, 10000, 0.95f},
                {"principles", 13440, 16000, 0.95f},
            };
            const std::vector<Word> after_pause{
                {"first", 4000, 10000, 0.95f},
                {"principles", 16000, 32000, 0.95f}, // +2-frame (+160 ms) onset jitter + pause-stretched end
                {"implementation.", 32000, 40000, 0.95f},
            };
            std::string typed;
            typed += ls.step(audio.data(), 22400, [&](const std::vector<float> &, LiveStream::Pass) { return before_pause; }).text();
            typed += ls.step(audio.data(), 24000, [&](const std::vector<float> &, LiveStream::Pass) { return before_pause; }).text();
            typed += ls.step(audio.data(), 44800, [&](const std::vector<float> &, LiveStream::Pass) { return after_pause; }).text();
            typed += ls.step(audio.data(), 46400, [&](const std::vector<float> &, LiveStream::Pass) { return after_pause; }).text();
            typed += ls.finish_with(audio.data(), 48000, [&](const std::vector<float> &, LiveStream::Pass) { return after_pause; }).text();
            expect(typed, "first principles implementation.",
                   "doubling 2: mid-utterance pause + 2-frame onset jitter never doubles");
        }

        // (3) 1-for-1 revision across >500 ms Cohere pause ("principle" -> "principles" before "implementation").
        {
            std::vector<float> audio(sr * 4, 0.f);
            add_tone(audio, 4000, 10000);  // "first"
            add_tone(audio, 10000, 16000); // "principle"
            // 1.0 s pause [16000, 32000)
            add_tone(audio, 32000, 40000); // "implementation."
            LiveStream ls;
            const std::vector<Word> before_pause{
                {"first", 4000, 10000, 0.95f},
                {"principle", 10000, 16000, 0.95f},
            };
            const std::vector<Word> after_pause{
                {"first", 4000, 10000, 0.95f},
                {"principles", 10000, 32000, 0.95f}, // revised 1-for-1 + pause-stretched end
                {"implementation.", 32000, 40000, 0.95f},
            };
            std::string typed;
            typed += ls.step(audio.data(), 22400, [&](const std::vector<float> &, LiveStream::Pass) { return before_pause; }).text();
            typed += ls.step(audio.data(), 24000, [&](const std::vector<float> &, LiveStream::Pass) { return before_pause; }).text();
            typed += ls.step(audio.data(), 44800, [&](const std::vector<float> &, LiveStream::Pass) { return after_pause; }).text();
            typed += ls.step(audio.data(), 46400, [&](const std::vector<float> &, LiveStream::Pass) { return after_pause; }).text();
            typed += ls.finish_with(audio.data(), 48000, [&](const std::vector<float> &, LiveStream::Pass) { return after_pause; }).text();
            expect(typed, "first principle implementation.",
                   "doubling 3: 1-for-1 revision across >500 ms pause never doubles");
        }

        // (3b) Anchor recovery with pause-stretched committed tail: recover_anchor advances past midpoint > frontier.
        {
            std::vector<float> audio(sr * 4, 0.f);
            add_tone(audio, 1000, 16000);
            add_tone(audio, 32000, 40000);
            LiveStream ls_rec;
            const std::vector<Word> before_rec{
                {"alpha", 1000, 3000, 0.95f},
                {"principles", 3000, 16000, 0.95f},
            };
            const std::vector<Word> after_rec{
                {"omega", 1000, 10000, 0.95f},
                {"principles", 14000, 32000, 0.95f}, // start 14000 < 16000 frontier, midpoint 23000 > 16000, diff 11000 > 10240
                {"implementation.", 32000, 40000, 0.95f},
            };
            std::string rec_typed;
            rec_typed += ls_rec.step(audio.data(), 22400, [&](const std::vector<float> &, LiveStream::Pass) { return before_rec; }).text();
            rec_typed += ls_rec.step(audio.data(), 24000, [&](const std::vector<float> &, LiveStream::Pass) { return before_rec; }).text();
            for (const size_t n : {size_t(41600), size_t(43200), size_t(44800), size_t(46400), size_t(48000)}) {
                rec_typed += ls_rec.step(audio.data(), n, [&](const std::vector<float> &, LiveStream::Pass) { return after_rec; }).text();
            }
            rec_typed += ls_rec.finish_with(audio.data(), 49600, [&](const std::vector<float> &, LiveStream::Pass) { return after_rec; }).text();
            expect(rec_typed, "alpha principles implementation.",
                   "doubling 3b: recover_anchor advances past pause-stretched committed tail");
        }

        // Flow 1: apply_words must NOT advance last_eval_end_ on a transient unaligned/empty pass,
        // so needs_finish_asr() stays true and finish_with() never drops final speech.
        {
            std::vector<float> audio(sr * 3, 0.f);
            add_tone(audio, 4000, 16000);  // "hello world"
            add_tone(audio, 24000, 36000); // "today."
            LiveStream ls;
            const std::vector<Word> first_two{
                {"hello", 4000, 10000, 0.96f, 0.9f},
                {"world", 10000, 16000, 0.96f, 0.9f},
            };
            const std::vector<Word> all_three{
                {"hello", 4000, 10000, 0.96f, 0.9f},
                {"world", 10000, 16000, 0.96f, 0.9f},
                {"today.", 24000, 36000, 0.96f, 0.9f},
            };
            // Commit "hello world" cleanly during a 400 ms word pause so pending is empty.
            std::string typed;
            typed += ls.step(audio.data(), 22400, [&](const std::vector<float> &, LiveStream::Pass) { return first_two; }).text();
            typed += ls.step(audio.data(), 23680, [&](const std::vector<float> &, LiveStream::Pass) { return first_two; }).text();
            expect(typed, "hello world", "unaligned watermark: committed anchor before new speech");
            expect(ls.agreement().pending.empty() ? "empty" : "pending", "empty",
                   "unaligned watermark: pending is empty before new speech");

            // New speech arrives [24000, 36000) and the tick returns an empty (unaligned) glitch.
            // last_eval_end_ MUST NOT advance to 36000; needs_finish_asr(audio, 36000) MUST remain true.
            const auto glitch = ls.step(audio.data(), 36000, [&](const std::vector<float> &, LiveStream::Pass) {
                return std::vector<Word>{};
            });
            expect(glitch.typed, "", "unaligned watermark: empty glitch commits nothing");
            expect(ls.needs_finish_asr(audio.data(), 36000) ? "needed" : "skipped", "needed",
                   "unaligned watermark: needs_finish_asr stays true after unaligned empty pass");

            // Also verify non-empty unaligned glitch (missing committed anchor) preserves needs_finish_asr().
            const auto glitch2 = ls.step(audio.data(), 37280, [&](const std::vector<float> &, LiveStream::Pass) {
                return std::vector<Word>{{"noise", 24000, 36000, 0.5f, 0.1f}};
            });
            expect(glitch2.typed, "", "unaligned watermark: unaligned non-empty glitch commits nothing");
            expect(ls.needs_finish_asr(audio.data(), 37280) ? "needed" : "skipped", "needed",
                   "unaligned watermark: needs_finish_asr stays true after unaligned non-empty pass");

            size_t finish_passes = 0;
            const auto fin = ls.finish_with(audio.data(), 37280, [&](const std::vector<float> &, LiveStream::Pass) {
                ++finish_passes;
                return all_three;
            });
            expect(finish_passes, 1, "unaligned watermark: finish_with runs final ASR pass");
            expect(fin.typed, " today.", "unaligned watermark: final speech is recovered, not silently dropped");
            expect(fin.typed_word_begin == 2 && fin.typed_word_end == 3 ? "ok" : "bad", "ok",
                   "unaligned watermark: Step reports exact newly committed word range");
        }

        // Flow 1: LiveStream::rebase() enforces Phase::listening invariant and never corrupts active speech.
        {
            std::vector<float> audio(sr * 2, 0.f);
            add_tone(audio, 2000, 12000);
            LiveStream ls;
            ls.rebase(16000);
            expect(ls.offset(), 16000, "rebase: listening phase advances offset");
            const std::vector<Word> w{
                {"alpha", 2000, 6000, 0.96f, 0.9f},
                {"beta", 6000, 12000, 0.96f, 0.9f},
            };
            (void)ls.step(audio.data(), 18000, [&](const std::vector<float> &, LiveStream::Pass) { return w; });
            expect(ls.phase() == LiveStream::Phase::speech ? "speech" : "other", "speech",
                   "rebase: stream entered speech phase");
            ls.rebase(64000);
            expect(ls.offset(), 16000, "rebase: ignored once phase != listening (timestamps preserved)");
        }

        // Regression: full frame-0 collapse + -38 dBFS room noise (e.g. short 2-word "Okay, done." + 5 s pause),
        // inflated final-word end_sample in room noise, and constant-AGC/babble stuck-end_sample safety bound.
        {
            const auto add_room_noise = [&](std::vector<float> &buf, float rms, uint32_t seed) {
                for (float &x : buf) {
                    seed = seed * 1664525u + 1013904223u;
                    x += rms * 1.7320508f * (float(seed >> 8) / 8388608.f - 1.f);
                }
            };
            // (A) Full frame-0 collapse on all words + 5 s of -38 dBFS room noise: must commit within <= 560 ms of
            // acoustic speech end (never stretching to window_len / stalling until hard stop) and never double words.
            {
                const size_t speech_start = sr * 4 / 10; // 0.4 s
                const size_t speech_end = sr * 16 / 10;  // 1.6 s
                const size_t total_len = speech_end + sr * 5;
                std::vector<float> audio(total_len, 0.f);
                add_tone(audio, speech_start, speech_end);
                add_room_noise(audio, 0.0126f, 202601u); // -38 dBFS room floor
                const std::vector<Word> full_collapse{
                    {"Okay,", 0, 640, 0.95f, 0.90f},
                    {"done.", 0, 1280, 0.95f, 0.90f},
                };
                LiveStream ls;
                std::string typed;
                size_t done_commit_pos = 0;
                size_t evals = 0;
                for (size_t pos = audio::live_tick_samples; pos <= total_len; pos += audio::live_tick_samples) {
                    const size_t off = std::min(ls.offset(), pos);
                    const auto st = ls.step(audio.data() + off, pos - off,
                                            [&](const std::vector<float> &, LiveStream::Pass) {
                                                ++evals;
                                                return full_collapse;
                                            });
                    typed += st.text();
                    if (done_commit_pos == 0 && typed.find("done") != std::string::npos)
                        done_commit_pos = pos;
                }
                const size_t off = std::min(ls.offset(), total_len);
                typed += ls.finish_with(audio.data() + off, total_len - off,
                                        [&](const std::vector<float> &, LiveStream::Pass) { return full_collapse; })
                             .text();
                expect(typed, "Okay, done.", "full collapse + -38 dBFS noise: exact transcript without doubling");
                expect(done_commit_pos > 0 && done_commit_pos <= speech_end + sr * 56 / 100 ? "ok" : "stalled", "ok",
                       "full collapse + -38 dBFS noise: final word commits promptly during pause, not at hard stop");
                expect(evals < 35 ? "ok" : "polling", "ok",
                       "full collapse + -38 dBFS noise: settles during pause instead of polling ANE for 5 s");
            }

            // (B) Inflated non-collapsed final-word end_sample tracking window_len in -38 dBFS room noise:
            // acoustic voiced-end cap bounds end_sample so the last word commits during the pause, not at hard stop.
            {
                const size_t speech_start = sr * 4 / 10;
                const size_t speech_end = sr * 12 / 10;
                const size_t total_len = speech_end + sr * 4;
                std::vector<float> audio(total_len, 0.f);
                add_tone(audio, speech_start, speech_end);
                add_room_noise(audio, 0.0126f, 202602u); // -38 dBFS room floor
                LiveStream ls;
                std::string typed;
                size_t world_commit_pos = 0;
                for (size_t pos = audio::live_tick_samples; pos <= total_len; pos += audio::live_tick_samples) {
                    const size_t off = std::min(ls.offset(), pos);
                    const auto st = ls.step(audio.data() + off, pos - off,
                                            [&](const std::vector<float> &samples, LiveStream::Pass) {
                                                return std::vector<Word>{
                                                    {"Hello", speech_start, sr * 8 / 10, 0.96f, 0.90f},
                                                    {"world.", sr * 8 / 10, samples.size(), 0.96f, 0.90f},
                                                };
                                            });
                    typed += st.text();
                    if (world_commit_pos == 0 && typed.find("world") != std::string::npos)
                        world_commit_pos = pos;
                }
                const size_t off = std::min(ls.offset(), total_len);
                typed += ls.finish_with(audio.data() + off, total_len - off,
                                        [&](const std::vector<float> &samples, LiveStream::Pass) {
                                            return std::vector<Word>{
                                                {"Hello", speech_start, sr * 8 / 10, 0.96f, 0.90f},
                                                {"world.", sr * 8 / 10, samples.size(), 0.96f, 0.90f},
                                            };
                                        })
                             .text();
                expect(typed, "Hello world.", "inflated end_sample + -38 dBFS noise: exact transcript without doubling");
                expect(world_commit_pos > 0 && world_commit_pos <= speech_end + sr * 56 / 100 ? "ok" : "stalled", "ok",
                       "inflated end_sample + -38 dBFS noise: capped to acoustic speech end and committed promptly");
            }

            // (C) Defense-in-depth under constant loud AGC/babble (no acoustic pause) + broken end_sample == window_len:
            // stuck_tail_release still releases the stable final word with Tail::open within <= 1 s instead of trapping it.
            {
                const size_t total_len = sr * 4;
                std::vector<float> audio(total_len, 0.f);
                for (size_t i = 0; i < total_len; ++i)
                    audio[i] = 0.16f * std::sin(2.0f * 3.1415926f * 360.0f * float(i) / float(sr));
                LiveStream ls;
                std::string typed;
                size_t stuck_commit_pos = 0;
                for (size_t pos = sr * 12 / 10; pos <= total_len; pos += audio::live_tick_samples) {
                    const size_t off = std::min(ls.offset(), pos);
                    const auto st = ls.step(audio.data() + off, pos - off,
                                            [&](const std::vector<float> &samples, LiveStream::Pass) {
                                                return std::vector<Word>{
                                                    {"All", sr * 3 / 10, sr * 7 / 10, 0.96f, 0.90f},
                                                    {"done.", sr * 7 / 10, samples.size(), 0.96f, 0.90f},
                                                };
                                            });
                    typed += st.text();
                    if (stuck_commit_pos == 0 && typed.find("done") != std::string::npos)
                        stuck_commit_pos = pos;
                }
                expect(stuck_commit_pos > 0 && stuck_commit_pos <= sr * 24 / 10 ? "ok" : "stalled", "ok",
                       "stuck end_sample + constant AGC: releases stable final word without stalling until stop");
                expect(typed, "All done", "stuck end_sample + constant AGC: releases with Tail::open");
                const size_t off = std::min(ls.offset(), total_len);
                const auto fin = ls.finish_with(audio.data() + off, total_len - off,
                                                [&](const std::vector<float> &samples, LiveStream::Pass) {
                                                    return std::vector<Word>{
                                                        {"All", sr * 3 / 10, sr * 7 / 10, 0.96f, 0.90f},
                                                        {"done.", sr * 7 / 10, samples.size(), 0.96f, 0.90f},
                                                    };
                                                });
                expect(fin.typed, ".", "stuck end_sample + constant AGC: stop closes held period cleanly");
            }
        }
    }

    {
        // Zero-copy TranscribeSpan path: conditioned_buf_ reuses heap capacity across equal/smaller windows,
        // run_long_cut passes the raw window pointer directly in-place without allocating a head copy, and
        // trim_scratch() releases conditioned_buf_ capacity cleanly.
        const size_t sr = stream_rate;
        std::vector<float> audio(23 * sr, 0.f);
        for (size_t i = 0; i < audio.size(); ++i)
            audio[i] = 0.14f * std::sin(2.0f * 3.1415926f * 440.0f * float(i) / float(sr));

        LiveStream ls;
        const float *first_buf = nullptr;
        size_t span_calls = 0;
        const LiveStream::TranscribeSpan span_cb = [&](const float *samples, size_t n, LiveStream::Pass pass) {
            ++span_calls;
            if (pass == LiveStream::Pass::tick) {
                const auto ref = ls.conditioned_window(audio.data(), n - sr * 240 / 1000);
                if (ref.size() != n || !std::equal(ref.begin(), ref.end(), samples))
                    expect("mismatch", "equal", "TranscribeSpan: conditioned buffer matches conditioned_window()");
                if (!first_buf)
                    first_buf = samples;
                else if (samples != first_buf)
                    expect("reallocated", "reused", "TranscribeSpan: reuses conditioned_buf_ without reallocating");
            }
            return std::vector<Word>{
                {"steady", sr * 3 / 10, sr * 8 / 10, 0.96f, 0.90f},
                {"stream.", sr * 9 / 10, sr * 15 / 10, 0.96f, 0.90f},
            };
        };
        // Pre-warm conditioned_buf_ at 2.2 s, then step at 1.6 s and 2.0 s -> zero reallocation.
        (void)ls.step(audio.data(), sr * 22 / 10, span_cb);
        ls.rebase(0);
        LiveStream ls_reuse;
        first_buf = nullptr;
        (void)ls_reuse.step(audio.data(), sr * 22 / 10, [&](const float *samples, size_t, LiveStream::Pass) {
            first_buf = samples;
            return std::vector<Word>{{"alpha", sr * 3 / 10, sr * 8 / 10, 0.96f, 0.90f}};
        });
        // Trigger trim/shrink window or smaller finish_with window: capacity >= needed so pointer stays identical.
        bool finish_reused = false;
        (void)ls_reuse.finish_with(audio.data(), sr * 18 / 10, [&](const float *samples, size_t, LiveStream::Pass) {
            finish_reused = (samples == first_buf);
            return std::vector<Word>{{"alpha.", sr * 3 / 10, sr * 8 / 10, 0.96f, 0.90f}};
        });
        expect(finish_reused ? "reused" : "reallocated", "reused",
               "TranscribeSpan: finish_with reuses conditioned_buf_ capacity without reallocating");
        ls_reuse.trim_scratch();

        // Verify run_long_cut (> 22 s window_limit) passes audio.data() directly in-place with zero head copy.
        LiveStream ls_long;
        bool long_cut_inplace = false;
        (void)ls_long.step(audio.data(), audio.size(), [&](const float *samples, size_t n, LiveStream::Pass pass) {
            if (pass == LiveStream::Pass::long_cut)
                long_cut_inplace = (samples == audio.data() && n > 0 && n < audio.size());
            return std::vector<Word>{{"cut", sr * 3 / 10, sr * 9 / 10, 0.96f, 0.90f}};
        });
        expect(long_cut_inplace ? "inplace" : "copied", "inplace",
               "TranscribeSpan: run_long_cut passes raw window pointer in-place without allocating head vector");

        // Verify compile-time constexpr raised-cosine fade tables match IEEE-754 std::cos across left/right fades.
        constexpr size_t kLeftFade = stream_rate * 15 / 1000;
        constexpr size_t kRightFade = stream_rate * 25 / 1000;
        constexpr double kPi = 3.141592653589793238462643383279502884;
        std::vector<float> ones(sr, 1.f);
        LiveStream ls_fade;
        ls_fade.rebase(sr); // offset_ > 0 activates both left_fade (240) and right_fade (400)
        const auto cond = ls_fade.conditioned_window(ones.data(), ones.size());
        float max_err = 0.f;
        for (size_t i = 0; i < kLeftFade; ++i) {
            const float ref = float(0.5 * (1.0 - std::cos(kPi * double(i) / double(kLeftFade))));
            max_err = std::max(max_err, std::fabs(cond[i] - ref));
        }
        for (size_t i = 0; i < kRightFade; ++i) {
            const float ref = float(0.5 * (1.0 + std::cos(kPi * double(i) / double(kRightFade))));
            max_err = std::max(max_err, std::fabs(cond[ones.size() - kRightFade + i] - ref));
        }
        expect(max_err <= 1e-7f ? "exact" : std::to_string(max_err), "exact",
               "conditioned_window constexpr fade tables match std::cos within <= 1e-7f");
    }

    {
        // Cold-onset uncertain non-speech retraction: a short breath/click that initially produces an uncertain
        // (confidence < 0.65) 1-2 word BOS hallucination ("Thank you.") followed by a 300 ms pause must NOT commit at
        // word_pause before 640 ms of context arrives, and when the expanded window retracts to empty ({}), LiveStream
        // retracts uncommitted pending cleanly to "" (0 typed words on tick and finish_with) while preserving the
        // committed-anchor invariant whenever words have already been committed.
        const size_t sr = stream_rate;
        std::vector<float> audio(sr * 2, 0.f);
        for (size_t i = 0; i < sr * 25 / 100; ++i)
            audio[i] = 0.08f * std::sin(2.0f * 3.1415926f * 360.0f * float(i) / float(sr));
        LiveStream ls;
        const std::vector<Word> cold_hallucination{
            {"Thank", 0, sr * 12 / 100, 0.30f, 0.05f},
            {"you.", sr * 12 / 100, sr * 24 / 100, 0.30f, 0.05f},
        };
        std::string typed;
        // Tick 1 at 320 ms (active) and Tick 2 at 560 ms (320 ms pause >= 300 ms word_pause, still < 640 ms window):
        // must hold tentative pending without typing "Thank you"!
        typed += ls.step(audio.data(), sr * 32 / 100,
                         [&](const std::vector<float> &, LiveStream::Pass) { return cold_hallucination; })
                     .text();
        typed += ls.step(audio.data(), sr * 56 / 100,
                         [&](const std::vector<float> &, LiveStream::Pass) { return cold_hallucination; })
                     .text();
        expect(typed, "", "cold uncertain onset: 300 ms post-breath pause before 640 ms does NOT commit 'Thank you'");
        expect(ls.hud_pending(), "Thank you.", "cold uncertain onset: stays tentative on HUD before retraction");

        // Tick 3 at 640 ms retracts to empty -> clears pending so neither tick nor finish_with types anything!
        typed += ls.step(audio.data(), sr * 64 / 100,
                         [&](const std::vector<float> &, LiveStream::Pass) { return std::vector<Word>{}; })
                     .text();
        expect(ls.agreement().pending.empty() ? "retracted" : "stuck", "retracted",
               "cold uncertain onset: empty pass on expanded window retracts uncommitted sub-0.65 pending");
        typed += ls.finish_with(audio.data(), sr * 72 / 100,
                                [&](const std::vector<float> &, LiveStream::Pass) { return std::vector<Word>{}; })
                     .text();
        expect(typed, "", "cold uncertain onset: 0 hallucinated words typed across entire breath + stop lifecycle");
    }

    {
        // iPhone near-field quiet-dropoff, right-edge end_sample shrinkage, noisy trailing syllable, and post-settle
        // sentence-initial capitalization regressions:
        const size_t sr = stream_rate;

        // (1) Quiet-voice mid-sentence dropoff (-16 dBFS -> -34 dBFS syllable-modulated speech over -56 dBFS room):
        //     sustained_ac_level() must NOT mistake syllable-modulated -34 dBFS speech for ambient noise.
        {
            uint32_t seed = 424242u;
            std::vector<float> audio(sr * 5, 0.f);
            for (float &x : audio) {
                seed = seed * 1664525u + 1013904223u;
                x = 0.0012f * 1.7320508f * (float(seed >> 8) / 8388608.f - 1.f);
            }
            for (size_t i = sr * 2 / 10; i < sr * 14 / 10; ++i)
                audio[i] += 0.22f * std::sin(2.0f * 3.1415926f * 310.0f * float(i) / float(sr));
            for (size_t i = sr * 17 / 10; i < sr * 38 / 10; ++i) {
                const bool voiced_syllable = ((i / (sr * 9 / 100)) % 2) == 0;
                const float amp = voiced_syllable ? 0.034f : 0.003f;
                audio[i] += amp * std::sin(2.0f * 3.1415926f * 330.0f * float(i) / float(sr));
            }
            LiveStream ls;
            std::string settled;
            const std::vector<Word> first_clause{
                {"First", sr * 2 / 10, sr * 8 / 10, 0.96f, 0.90f},
                {"principle", sr * 8 / 10, sr * 14 / 10, 0.96f, 0.90f},
            };
            for (size_t len = sr * 15 / 10; len <= sr * 26 / 10; len += sr * 16 / 100) {
                const auto plan = ls.plan_tick(audio.data(), len, settled);
                expect(settled, "", "quiet dropoff syllables: never settles mid-sentence on -34 dBFS syllables");
                expect(ls.phase() == LiveStream::Phase::speech ? "speech" : "other", "speech",
                       "quiet dropoff syllables: stays in Phase::speech across -34 dBFS continuation");
                (void)ls.apply_words(audio.data(), len, first_clause, plan.hold_words);
            }
        }

        // (2) Right-edge end_sample shrinkage (replays reverb_rt60_450ms/ls_03 'really' -> 'Greek'):
        {
            Agreement st;
            const std::vector<Word> tick1{
                {"was", 40000, 44800, 0.95f},
                {"a", 44800, 46400, 0.95f},
                {"really", 46400, 54400, 0.95f},
                {"great", 54400, 58000, 0.95f},
            };
            (void)commit(st, tick1, 1, 2);
            expect(commit(st, tick1, 1, 2), "was a really", "shrinkage setup: commits 'was a really' at 54400");
            const std::vector<Word> tick2{
                {"was", 40000, 44800, 0.95f},
                {"a", 44800, 46400, 0.95f},
                {"really", 46400, 52800, 0.95f},
                {"Greek", 52800, 54400, 0.95f},
                {"philosopher.", 54400, 62000, 0.95f},
            };
            (void)commit(st, tick2, 0, 2);
            expect(commit(st, tick2, 0, 2), " Greek philosopher.",
                   "right-edge shrinkage: 'Greek' inside [new_anchor_end, old_frontier] is preserved, never deleted");
        }

        // (3) Post-settle sentence-initial capitalization ('right.' settled, model later hears 'right, while'):
        {
            Agreement st;
            (void)commit(st, "That feels right.", true);
            expect(commit(st, "That feels right.", true), "That feels right.", "post-settle cap: settled sentence 1");
            (void)commit(st, "That feels right, while the rest", true);
            expect(commit(st, "That feels right, while the rest", true), " While the rest",
                   "post-settle cap: capitalizes 'while' after already-typed period when model revised '.' to ','");
        }
    }

    {
        // Regression 1: apply_words() with window_len == 0 / nullptr must not perform pointer arithmetic on
        // window + timed[k].start_sample.
        LiveStream ls;
        std::vector<Word> timed{{"tiny", 1600, 4800, 0.95f, 0.8f}};
        expect(ls.apply_words(nullptr, 0, timed, 0), "", "zero-length window apply_words handles unclamped words safely");
    }

    {
        // Regression 2: steady -50 dBFS (-60..-43 dBFS) noise with <= 40 ms final word (speech_rms == 0.0) and
        // no terminal punctuation must run at most one need_punct_pass, clear open_tail when zero new words and
        // no terminal punctuation arrive, and settle cleanly to Phase::idle instead of looping forever.
        const size_t sr = stream_rate;
        const std::vector<Word> spoken{
            {"Hi", sr * 20 / 100, sr * 24 / 100, 0.96f, 0.90f}, // 40 ms == stream_rate/25 -> speech_rms == 0.0
        };
        const auto audio = record(spoken, sr * 5, 0.00316f); // -50 dBFS stationary noise
        const auto model = [&](size_t off, size_t end) { return heard(spoken, off, end); };
        LiveStream ls;
        const auto wp = drive(ls, audio, 0, sr * 8 / 10, model);
        expect(wp.typed, "Hi", "short <=40ms word in -50dBFS noise commits at word pause");
        expect(ls.agreement().open_tail ? "open" : "closed", "open",
               "short <=40ms word in -50dBFS noise opens tail before utterance pause");

        // Drive past utterance_pause (0.8s..1.4s): exactly 1 punct pass runs, produces no new words/punct, and clears open_tail.
        const auto up = drive(ls, audio, sr * 8 / 10, sr * 18 / 10, model);
        expect(up.evals, 1, "need_punct_pass runs at most once when speech_rms == 0.0");
        expect(ls.phase() == LiveStream::Phase::settled ? "settled" : "other", "settled",
               "need_punct_pass clears open_tail and settles when punct pass adds zero words/punct");

        // Continued -50 dBFS noise [1.8s..5.0s) compacts to Phase::idle with zero further model evals.
        const auto rest = drive(ls, audio, sr * 18 / 10, audio.size(), model);
        expect(rest.evals, 0, "settled short <=40ms utterance compacts to idle with zero re-eval loop");
        expect(ls.phase() == LiveStream::Phase::idle ? "idle" : "other", "idle",
               "short <=40ms utterance reaches Phase::idle cleanly");

        // Positive control: if that one punct pass DOES add '.', '.' is emitted and settles cleanly.
        LiveStream ls_punct;
        (void)drive(ls_punct, audio, 0, sr * 8 / 10, model);
        const auto punct_model = [&](size_t off, size_t end) {
            auto w = heard(spoken, off, end);
            if (!w.empty() && end >= sr * 11 / 10)
                w.back().text = "Hi.";
            return w;
        };
        const auto up_punct = drive(ls_punct, audio, sr * 8 / 10, sr * 18 / 10, punct_model);
        expect(up_punct.typed, ".", "short <=40ms punct pass still emits '.' when model supplies it");
        expect(up_punct.evals, 1, "short <=40ms punct pass with '.' still runs once");
        expect(ls_punct.phase() == LiveStream::Phase::settled ? "settled" : "other", "settled",
               "short <=40ms punct pass with '.' enters Phase::settled");
    }

    {
        // Boundary duplicate-word suppression after anchor drift (loc.tail == false):
        // Committed ["alpha", "principles"] ends at 16000; next decode changes "alpha" -> "beta" and shifts
        // "principles" to [13600, 20000] (competes with [8000, 16000] across the same audio).
        // Must NOT re-emit "principles", and must emit "works." cleanly.
        const size_t sr = stream_rate;
        std::vector<float> audio(sr * 3, 0.f);
        for (size_t i = 2000; i < sr * 2; ++i)
            audio[i] = 0.15f * std::sin(2.0f * 3.1415926f * 440.0f * float(i) / float(sr));
        LiveStream ls;
        const std::vector<Word> init{
            {"alpha", 2000, 8000, 0.96f, 0.90f},
            {"principles", 8000, 16000, 0.96f, 0.90f},
        };
        const std::vector<Word> drifted{
            {"beta", 2000, 10000, 0.96f, 0.90f},
            {"principles", 13600, 20000, 0.96f, 0.90f},
            {"works.", 20000, 28800, 0.96f, 0.90f},
        };
        std::string typed;
        typed += ls.step(audio.data(), 22400, [&](const std::vector<float> &, LiveStream::Pass) { return init; }).text();
        typed += ls.step(audio.data(), 24000, [&](const std::vector<float> &, LiveStream::Pass) { return init; }).text();
        for (const size_t n : {size_t(32000), size_t(33600), size_t(35200), size_t(36800)})
            typed += ls.step(audio.data(), n, [&](const std::vector<float> &, LiveStream::Pass) { return drifted; }).text();
        typed += ls.finish_with(audio.data(), 38400, [&](const std::vector<float> &, LiveStream::Pass) { return drifted; }).text();
        expect(typed, "alpha principles works.",
               "boundary dup: non-tail anchor drift skips overlapping duplicate committed.back()");
    }
    {
        // Genuine consecutive repeated word ("had had") with disjoint acoustic intervals across a non-tail
        // anchor drift (end_diff > anchor_time_slack so locate() does not alias it to committed.back())
        // MUST preserve both copies.
        const size_t sr = stream_rate;
        std::vector<float> audio(sr * 3, 0.f);
        for (size_t i = 2000; i < 16000; ++i)
            audio[i] = 0.15f * std::sin(2.0f * 3.1415926f * 440.0f * float(i) / float(sr));
        LiveStream ls;
        const std::vector<Word> init{
            {"she", 2000, 8000, 0.96f, 0.90f},
            {"had", 8000, 16000, 0.96f, 0.90f},
        };
        const std::vector<Word> drifted{
            {"he", 2000, 10000, 0.96f, 0.90f},
            {"had", 16000, 27000, 0.96f, 0.90f},
            {"time.", 27000, 34000, 0.96f, 0.90f},
        };
        std::string typed;
        typed += ls.step(audio.data(), 20800, [&](const std::vector<float> &, LiveStream::Pass) { return init; }).text();
        typed += ls.step(audio.data(), 24000, [&](const std::vector<float> &, LiveStream::Pass) { return init; }).text();
        // Resume speech past frontier so both ticks run active decode with committed == {"she", "had"}.
        for (size_t i = 24000; i < sr * 3; ++i)
            audio[i] = 0.15f * std::sin(2.0f * 3.1415926f * 440.0f * float(i) / float(sr));
        for (const size_t n : {size_t(32000), size_t(33600), size_t(35200), size_t(36800)})
            typed += ls.step(audio.data(), n, [&](const std::vector<float> &, LiveStream::Pass) { return drifted; }).text();
        typed += ls.finish_with(audio.data(), 38400, [&](const std::vector<float> &, LiveStream::Pass) { return drifted; }).text();
        expect(typed, "she had had time.",
               "genuine repeat: disjoint consecutive identical word across anchor drift is preserved");
    }

    {
        // Underestimated final-word end_sample + premature Phase::paused settlement regression:
        // "probably" has onset-derived span [960 ms, 1120 ms] while contiguous speech actually runs to 1540 ms,
        // followed by a 500 ms pause (< 900 ms utterance_pause) and resumed speech at 2040 ms.
        // LiveStream must extend end_sample to the contiguous voiced end (~1540 ms), must NOT bridge across the
        // 500 ms pause into resumed speech, and must NOT settle '.' before 900 ms of actual post-word silence.
        const size_t sr = stream_rate;
        std::vector<float> audio(sr * 35 / 10, 0.f);
        // Word 1 ("I think we should probably") spans [200, 1540] ms with a 60 ms internal stop dip at [1240, 1300] ms.
        for (size_t i = sr * 20 / 100; i < sr * 154 / 100; ++i) {
            if (i >= sr * 124 / 100 && i < sr * 130 / 100)
                continue;
            audio[i] = 0.16f * std::sin(2.0f * 3.1415926f * 360.0f * float(i) / float(sr));
        }
        // 500 ms pause [1540, 2040] ms, then resumed speech ("go") [2040, 2600] ms.
        for (size_t i = sr * 204 / 100; i < sr * 260 / 100; ++i)
            audio[i] = 0.16f * std::sin(2.0f * 3.1415926f * 420.0f * float(i) / float(sr));

        const std::vector<Word> clause{
            {"I", sr * 20 / 100, sr * 48 / 100, 0.96f, 0.9f},
            {"probably.", sr * 96 / 100, sr * 112 / 100, 0.96f, 0.9f},
        };
        LiveStream ls;
        std::string settled;
        const size_t t_end = sr * 154 / 100;
        // At 1540 ms and 1880 ms (340 ms into pause): still active/word-pause; after 2 ticks commit "probably" open.
        (void)ls.plan_tick(audio.data(), t_end, settled);
        (void)ls.apply_words(audio.data(), t_end, clause, 1);
        const size_t p_open = sr * 190 / 100; // 360 ms real silence after 1540 ms (780 ms past stale 1120 ms!)
        auto plan = ls.plan_tick(audio.data(), p_open, settled);
        expect(ls.apply_words(audio.data(), p_open, clause, plan.hold_words), "I probably",
               "extended end_sample: commits clause without '.' at 360 ms word pause");
        expect(ls.phase() == LiveStream::Phase::paused && ls.agreement().open_tail ? "paused_open" : "other",
               "paused_open", "extended end_sample: enters Phase::paused with open_tail");
        // Verify last_words_.back().end_sample was extended to ~1540 ms and did NOT bridge past 1540 ms.
        const size_t ext_end = ls.last_hypothesis().back().end_sample;
        expect(ext_end >= sr * 150 / 100 && ext_end <= sr * 158 / 100 ? "exact" : "bad", "exact",
               "extended end_sample: bridges 60 ms internal stop dip to 1540 ms acoustic end");

        // At 2040 ms (500 ms real silence, >= 900 ms past stale 1120 ms!): MUST NOT settle '.' prematurely!
        const size_t p_mid = sr * 204 / 100;
        plan = ls.plan_tick(audio.data(), p_mid, settled);
        expect(settled, "", "no premature settle: unheard_quiet bypass removed before 900 ms real pause");
        expect(ls.phase() == LiveStream::Phase::paused && ls.agreement().open_tail ? "paused_open" : "other",
               "paused_open", "no premature settle: stays paused with open_tail at 500 ms real pause");

        // Resumed speech at 2040..2600 ms must NOT allow extend_contiguous_word_end to jump across the 500 ms pause.
        {
            LiveStream ls_no_bridge;
            std::string s2;
            (void)ls_no_bridge.plan_tick(audio.data(), sr * 260 / 100, s2);
            (void)ls_no_bridge.apply_words(audio.data(), sr * 260 / 100, clause, 1);
            const size_t capped_end = ls_no_bridge.last_hypothesis().back().end_sample;
            expect(capped_end >= sr * 150 / 100 && capped_end <= sr * 158 / 100 ? "no_bridge" : "bridged", "no_bridge",
                   "extended end_sample: stops at >= 120 ms pause and never bridges into resumed speech");
        }

        // Continuation word without period cancels open_tail cleanly without emitting '.'.
        const std::vector<Word> cont{
            {"I", sr * 20 / 100, sr * 48 / 100, 0.96f, 0.9f},
            {"probably", sr * 96 / 100, sr * 204 / 100, 0.96f, 0.9f},
            {"go.", sr * 204 / 100, sr * 260 / 100, 0.96f, 0.9f},
        };
        std::string tail_out;
        for (const size_t n : {sr * 230 / 100, sr * 246 / 100, sr * 260 / 100}) {
            plan = ls.plan_tick(audio.data(), n, settled);
            tail_out += settled;
            if (plan.action == LiveStream::Action::run_words)
                tail_out += ls.apply_words(audio.data(), n, cont, plan.hold_words);
        }
        tail_out += ls.finish_with(audio.data(), sr * 260 / 100, [&](const std::vector<float> &, LiveStream::Pass) {
            return cont;
        }).text();
        expect(tail_out, " go.", "extended end_sample: continuation emits no spurious mid-sentence '.'");
    }

    {
        // Code-switch stall-guard cut regression ("vegetables. vegetables." on pause_1050ms.wav):
        // When committed.back() ("vegetables.") ends at stall_frontier and 2 consecutive active ticks stall with
        // >1.5 s of speech beyond stall_frontier, the stall guard must cut at or past stall_frontier (never inside
        // committed.back()'s audio span) so the evicted word is never re-transcribed and doubled.
        const size_t sr = stream_rate;
        std::vector<float> audio(sr * 5, 0.f);
        // "vegetables." [0.30, 0.90] s, brief dip [0.90, 1.05] s, then resumed speech [1.05, 3.20] s.
        for (size_t i = sr * 30 / 100; i < sr * 90 / 100; ++i)
            audio[i] = 0.16f * std::sin(2.0f * 3.1415926f * 360.0f * float(i) / float(sr));
        for (size_t i = sr * 105 / 100; i < sr * 320 / 100; ++i)
            audio[i] = 0.16f * std::sin(2.0f * 3.1415926f * 420.0f * float(i) / float(sr));
        const size_t veg_end = sr * 90 / 100;
        const std::vector<Word> veg{
            {"fresh", sr * 10 / 100, sr * 30 / 100, 0.96f, 0.9f},
            {"vegetables.", sr * 30 / 100, veg_end, 0.96f, 0.9f},
        };
        LiveStream ls;
        std::string out;
        // Commit "fresh" + "vegetables" (open_tail, stall_frontier == veg_end) via 5 mature_tail_release ticks
        // while speech stays active past veg_end.
        for (const size_t n : {sr * 150 / 100, sr * 166 / 100, sr * 182 / 100, sr * 198 / 100, sr * 214 / 100})
            out += ls.step(audio.data(), n, [&](const std::vector<float> &, LiveStream::Pass) { return veg; }).text();
        expect(out, "fresh vegetables", "stall guard setup: committed 'fresh vegetables' with frontier at veg_end");
        // Trigger stall guard with >1.5 s active energy beyond veg_end (900 ms + 1500 ms = 2400 ms) while still
        // returning only `veg` on two consecutive active ticks.
        for (const size_t n : {sr * 260 / 100, sr * 280 / 100})
            out += ls.step(audio.data(), n, [&](const std::vector<float> &, LiveStream::Pass) { return veg; }).text();
        expect(ls.offset() >= veg_end ? "at_or_past_frontier" : "inside_word", "at_or_past_frontier",
               "stall guard: never cuts inside committed.back() audio span");
        expect(out, "fresh vegetables", "stall guard: committed words emitted once without mid-word cut");

        // Post-cut acoustic release-tail echo after stall_frontier cut empties committed:
        // word 0 repeating last_cut_word_ ("vegetables") at frame 0/1 is absorbed instead of doubling.
        const size_t off_after = ls.offset();
        const std::vector<Word> echo_after_cut{
            {"vegetables", 0, sr * 12 / 100, 0.95f, 0.9f},
            {"before", sr * 16 / 100, sr * 48 / 100, 0.96f, 0.9f},
            {"dark.", sr * 52 / 100, sr * 90 / 100, 0.96f, 0.9f},
        };
        std::string post_out;
        for (const size_t n : {off_after + sr * 110 / 100, off_after + sr * 126 / 100, off_after + sr * 142 / 100})
            post_out += ls.step(audio.data() + off_after, n - off_after,
                                [&](const std::vector<float> &, LiveStream::Pass) { return echo_after_cut; })
                            .text();
        post_out += ls.finish_with(audio.data() + off_after, audio.size() - off_after,
                                   [&](const std::vector<float> &, LiveStream::Pass) { return echo_after_cut; })
                        .text();
        expect(post_out, " before dark.",
               "post-cut echo guard: absorbs frame-0 repeat of last_cut_word_ after stall_frontier cut");
    }

    {
        // LocalAgreement-2 for irreversible punctuation (de_gap_450ms/600ms replay):
        // (1) 1-tick open_tail boundary period flicker ("" -> "." + uppercase -> "") emits NO period and lowercase.
        const size_t sr = stream_rate;
        std::vector<float> audio(sr * 3, 0.f);
        for (size_t i = sr * 20 / 100; i < sr * 90 / 100; ++i)
            audio[i] = 0.16f * std::sin(2.0f * 3.1415926f * 360.0f * float(i) / float(sr));
        for (size_t i = sr * 135 / 100; i < sr * 240 / 100; ++i)
            audio[i] = 0.16f * std::sin(2.0f * 3.1415926f * 420.0f * float(i) / float(sr));
        const std::vector<Word> de_base{
            {"die", sr * 20 / 100, sr * 40 / 100, 0.96f, 0.9f},
            {"Geschwindigkeitsbegrenzung.", sr * 40 / 100, sr * 90 / 100, 0.96f, 0.9f},
        };
        const std::vector<Word> de_cont_clean{
            {"die", sr * 20 / 100, sr * 40 / 100, 0.96f, 0.9f},
            {"Geschwindigkeitsbegrenzung", sr * 40 / 100, sr * 135 / 100, 0.96f, 0.9f},
            {"noch", sr * 135 / 100, sr * 165 / 100, 0.96f, 0.9f},
            {"einmal.", sr * 165 / 100, sr * 210 / 100, 0.96f, 0.9f},
        };
        const std::vector<Word> de_cont_flicker{
            {"die", sr * 20 / 100, sr * 40 / 100, 0.96f, 0.9f},
            {"Geschwindigkeitsbegrenzung.", sr * 40 / 100, sr * 135 / 100, 0.96f, 0.9f},
            {"Noch", sr * 135 / 100, sr * 165 / 100, 0.96f, 0.9f},
            {"einmal.", sr * 165 / 100, sr * 210 / 100, 0.96f, 0.9f},
        };
        LiveStream ls;
        std::string settled, out;
        (void)ls.plan_tick(audio.data(), sr * 90 / 100, settled);
        out += ls.apply_words(audio.data(), sr * 90 / 100, de_base, 1);
        auto p = ls.plan_tick(audio.data(), sr * 125 / 100, settled);
        out += settled + ls.apply_words(audio.data(), sr * 125 / 100, de_base, p.hold_words);
        expect(out, "die Geschwindigkeitsbegrenzung", "open_tail punct LA-2: paused with open_tail");
        // Clean continuation -> 1-tick flicker -> clean continuation -> finish (plan_tick resumes Phase::speech).
        p = ls.plan_tick(audio.data(), sr * 220 / 100, settled);
        out += settled + ls.apply_words(audio.data(), sr * 220 / 100, de_cont_clean, p.hold_words);
        p = ls.plan_tick(audio.data(), sr * 228 / 100, settled);
        out += settled + ls.apply_words(audio.data(), sr * 228 / 100, de_cont_flicker, p.hold_words);
        p = ls.plan_tick(audio.data(), sr * 236 / 100, settled);
        out += settled + ls.apply_words(audio.data(), sr * 236 / 100, de_cont_clean, p.hold_words);
        out += ls.finish_with(audio.data(), sr * 240 / 100,
                              [&](const std::vector<float> &, LiveStream::Pass) { return de_cont_clean; })
                   .text();
        expect(out, "die Geschwindigkeitsbegrenzung noch einmal.",
               "open_tail punct LA-2: 1-tick boundary '.' flicker suppressed with lowercase continuation");

        // (2) Genuine sentence stop (2 consecutive ticks with '.') emits '.' cleanly.
        LiveStream ls2;
        std::string out2;
        (void)ls2.plan_tick(audio.data(), sr * 90 / 100, settled);
        out2 += ls2.apply_words(audio.data(), sr * 90 / 100, de_base, 1);
        p = ls2.plan_tick(audio.data(), sr * 125 / 100, settled);
        out2 += settled + ls2.apply_words(audio.data(), sr * 125 / 100, de_base, p.hold_words);
        p = ls2.plan_tick(audio.data(), sr * 220 / 100, settled);
        out2 += settled + ls2.apply_words(audio.data(), sr * 220 / 100, de_cont_flicker, p.hold_words);
        p = ls2.plan_tick(audio.data(), sr * 228 / 100, settled);
        out2 += settled + ls2.apply_words(audio.data(), sr * 228 / 100, de_cont_flicker, p.hold_words);
        out2 += ls2.finish_with(audio.data(), sr * 240 / 100,
                                [&](const std::vector<float> &, LiveStream::Pass) { return de_cont_flicker; })
                    .text();
        expect(out2, "die Geschwindigkeitsbegrenzung. Noch einmal.",
               "open_tail punct LA-2: 2-tick consistent sentence stop emits '.' cleanly");

        // (3) Mid-sentence active-speech (Tail::keep) 1-tick '.' flicker is held back, 2-tick genuine '.' commits.
        std::vector<float> active_audio(sr * 3, 0.f);
        for (size_t i = sr * 20 / 100; i < sr * 220 / 100; ++i)
            active_audio[i] = 0.16f * std::sin(2.0f * 3.1415926f * 380.0f * float(i) / float(sr));
        const std::vector<Word> act_no_dot{
            {"we", sr * 20 / 100, sr * 40 / 100, 0.96f, 0.9f},
            {"check", sr * 40 / 100, sr * 80 / 100, 0.96f, 0.9f},
            {"now", sr * 80 / 100, sr * 150 / 100, 0.96f, 0.9f},
        };
        const std::vector<Word> act_flicker_dot{
            {"we", sr * 20 / 100, sr * 40 / 100, 0.96f, 0.9f},
            {"check.", sr * 40 / 100, sr * 80 / 100, 0.96f, 0.9f},
            {"Now", sr * 80 / 100, sr * 150 / 100, 0.96f, 0.9f},
        };
        LiveStream ls3;
        std::string out3;
        p = ls3.plan_tick(active_audio.data(), sr * 156 / 100, settled);
        out3 += ls3.apply_words(active_audio.data(), sr * 156 / 100, act_no_dot, p.hold_words);
        p = ls3.plan_tick(active_audio.data(), sr * 164 / 100, settled);
        const std::string flick_emit =
            ls3.apply_words(active_audio.data(), sr * 164 / 100, act_flicker_dot, p.hold_words);
        expect(flick_emit, "we", "active punct LA-2: 1-tick '.' flicker holds back 'check.'");
        out3 += flick_emit;
        p = ls3.plan_tick(active_audio.data(), sr * 172 / 100, settled);
        out3 += ls3.apply_words(active_audio.data(), sr * 172 / 100, act_no_dot, p.hold_words);
        out3 += ls3.finish_with(active_audio.data(), sr * 180 / 100,
                                [&](const std::vector<float> &, LiveStream::Pass) { return act_no_dot; })
                    .text();
        expect(out3, "we check now", "active punct LA-2: reverted flicker commits without spurious '.'");

        LiveStream ls4;
        std::string out4;
        p = ls4.plan_tick(active_audio.data(), sr * 156 / 100, settled);
        out4 += ls4.apply_words(active_audio.data(), sr * 156 / 100, act_no_dot, p.hold_words);
        p = ls4.plan_tick(active_audio.data(), sr * 164 / 100, settled);
        out4 += ls4.apply_words(active_audio.data(), sr * 164 / 100, act_flicker_dot, p.hold_words);
        p = ls4.plan_tick(active_audio.data(), sr * 172 / 100, settled);
        out4 += ls4.apply_words(active_audio.data(), sr * 172 / 100, act_flicker_dot, p.hold_words);
        out4 += ls4.finish_with(active_audio.data(), sr * 180 / 100,
                                [&](const std::vector<float> &, LiveStream::Pass) { return act_flicker_dot; })
                    .text();
        expect(out4, "we check. Now", "active punct LA-2: 2 consecutive ticks with '.' emits '.' cleanly");

        // (4) Single-word committed revision ("Maybe" -> "Baby" overlapping [start, frontier]) must NOT double.
        const std::vector<Word> one_init{
            {"Maybe", sr * 20 / 100, sr * 80 / 100, 0.96f, 0.9f},
            {"later", sr * 90 / 100, sr * 140 / 100, 0.96f, 0.9f},
        };
        const std::vector<Word> one_revised{
            {"Baby", sr * 24 / 100, sr * 88 / 100, 0.96f, 0.9f},
            {"later", sr * 92 / 100, sr * 140 / 100, 0.96f, 0.9f},
            {"works.", sr * 145 / 100, sr * 195 / 100, 0.96f, 0.9f},
        };
        LiveStream ls5;
        std::string out5;
        (void)ls5.plan_tick(audio.data(), sr * 200 / 100, settled);
        out5 += ls5.apply_words(audio.data(), sr * 200 / 100, one_init, 1);
        out5 += ls5.apply_words(audio.data(), sr * 208 / 100, one_init, 1);
        expect(out5, "Maybe", "single-word revision setup: committed 'Maybe'");
        out5 += ls5.apply_words(audio.data(), sr * 220 / 100, one_revised, 1);
        out5 += ls5.apply_words(audio.data(), sr * 228 / 100, one_revised, 1);
        out5 += ls5.finish_with(audio.data(), sr * 240 / 100,
                                [&](const std::vector<float> &, LiveStream::Pass) { return one_revised; })
                    .text();
        expect(out5, "Maybe later works.",
               "single-word revision guard: overlapping 'Baby' revision does not double 'Maybe'");

        // (5) Two-word mid-speech cut echo guard: after anchor-loss cut behind frontier, a 2-word boundary echo
        //     must be absorbed rather than emitted a second time.
        const std::vector<Word> two_init{
            {"Alpha", sr * 10 / 100, sr * 50 / 100, 0.96f, 0.9f},
            {"beta", sr * 55 / 100, sr * 95 / 100, 0.96f, 0.9f},
            {"gamma", sr * 105 / 100, sr * 150 / 100, 0.96f, 0.9f},
        };
        const std::vector<Word> anchor_lost{
            {"delta", sr * 155 / 100, sr * 195 / 100, 0.96f, 0.9f},
        };
        LiveStream ls6;
        std::string out6;
        (void)ls6.plan_tick(audio.data(), sr * 200 / 100, settled);
        out6 += ls6.apply_words(audio.data(), sr * 200 / 100, two_init, 1);
        out6 += ls6.apply_words(audio.data(), sr * 208 / 100, two_init, 1);
        expect(out6, "Alpha beta", "2-word cut echo setup: committed 'Alpha beta'");
        // Force anchor_patience (3) unaligned ticks to trigger mid-speech cut behind frontier.
        for (int i = 0; i < 3; ++i)
            out6 += ls6.apply_words(audio.data(), sr * 208 / 100, anchor_lost, 1);
        const size_t cut_off = ls6.offset();
        // Now emit a transcript echoing "Alpha beta" right at the cut boundary (timestamps shifted slightly past cut).
        const size_t rel_alpha_s = (sr * 10 / 100 > cut_off) ? (sr * 10 / 100 - cut_off) : 0;
        const size_t rel_alpha_e = (sr * 55 / 100 > cut_off) ? (sr * 55 / 100 - cut_off) : sr * 12 / 100;
        const size_t rel_beta_s = rel_alpha_e + sr * 2 / 100;
        const size_t rel_beta_e = rel_beta_s + sr * 25 / 100;
        const std::vector<Word> two_echo{
            {"Alpha", rel_alpha_s, rel_alpha_e, 0.96f, 0.9f},
            {"beta", rel_beta_s, rel_beta_e, 0.96f, 0.9f},
            {"gamma", rel_beta_e + sr * 5 / 100, rel_beta_e + sr * 40 / 100, 0.96f, 0.9f},
        };
        const size_t tail_len = sr * 250 / 100 > cut_off ? sr * 250 / 100 - cut_off : sr * 100 / 100;
        std::vector<float> echo_win(tail_len, 0.1f);
        out6 += ls6.apply_words(echo_win.data(), echo_win.size(), two_echo, 1);
        out6 += ls6.apply_words(echo_win.data(), echo_win.size(), two_echo, 1);
        out6 += ls6.finish_with(echo_win.data(), echo_win.size(),
                                [&](const std::vector<float> &, LiveStream::Pass) { return two_echo; })
                    .text();
        expect(out6, "Alpha beta gamma",
               "2-word cut echo guard: echoed 'Alpha beta' after mid-speech cut is absorbed without doubling");

        // (6) Legitimate immediate 2-word repeat starting 50 ms after frontier and extending past frontier+240 ms
        //     ("thank you, thank you") must NOT be dropped by recover_anchor() or finish_with().
        {
            const std::vector<Word> first_ty{
                {"thank", sr * 10 / 100, sr * 35 / 100, 0.96f, 0.9f},
                {"you", sr * 35 / 100, sr * 60 / 100, 0.96f, 0.9f},
            };
            const std::vector<Word> both_ty{
                {"thank", sr * 10 / 100, sr * 35 / 100, 0.96f, 0.9f},
                {"you", sr * 35 / 100, sr * 60 / 100, 0.96f, 0.9f},
                {"thank", sr * 65 / 100, sr * 95 / 100, 0.96f, 0.9f},
                {"you", sr * 95 / 100, sr * 125 / 100, 0.96f, 0.9f},
            };
            LiveStream ls_rep;
            std::string out_rep, settled_rep;
            std::vector<float> rep_audio(sr * 2, 0.f);
            for (size_t i = sr * 10 / 100; i < sr * 60 / 100; ++i)
                rep_audio[i] = 0.14f * std::sin(2.0f * 3.1415926f * 440.0f * float(i) / float(sr));
            // Brief quiet gap [600, 950) lets word_pause commit "thank you", then second "thank you" speaks at [650, 1250).
            std::vector<float> commit_audio(sr * 100 / 100, 0.f);
            for (size_t i = sr * 10 / 100; i < sr * 60 / 100; ++i)
                commit_audio[i] = 0.14f * std::sin(2.0f * 3.1415926f * 440.0f * float(i) / float(sr));
            auto plan_rep = ls_rep.plan_tick(commit_audio.data(), sr * 96 / 100, settled_rep);
            out_rep += settled_rep;
            out_rep += ls_rep.apply_words(commit_audio.data(), sr * 96 / 100, first_ty, plan_rep.hold_words);
            plan_rep = ls_rep.plan_tick(commit_audio.data(), sr * 100 / 100, settled_rep);
            out_rep += settled_rep;
            out_rep += ls_rep.apply_words(commit_audio.data(), sr * 100 / 100, first_ty, plan_rep.hold_words);
            expect(out_rep, "thank you", "legitimate 2-word repeat setup: committed first 'thank you'");
            for (size_t i = sr * 65 / 100; i < sr * 125 / 100; ++i)
                rep_audio[i] = 0.14f * std::sin(2.0f * 3.1415926f * 440.0f * float(i) / float(sr));
            out_rep += ls_rep.finish_with(rep_audio.data(), sr * 150 / 100,
                                          [&](const std::vector<float> &, LiveStream::Pass) {
                                              return both_ty;
                                          })
                           .text();
            expect(out_rep, "thank you thank you",
                   "finish_with echo guard: preserves legitimate immediate 2-word repeat starting 50 ms after frontier");

            // Also verify overlapping 3-word echo in finish_with() is dropped.
            const std::vector<Word> three_init{
                {"we", sr * 10 / 100, sr * 30 / 100, 0.96f, 0.9f},
                {"want", sr * 30 / 100, sr * 55 / 100, 0.96f, 0.9f},
                {"this", sr * 55 / 100, sr * 80 / 100, 0.96f, 0.9f},
            };
            const std::vector<Word> three_echo_tail{
                {"we", sr * 60 / 100, sr * 72 / 100, 0.96f, 0.9f},
                {"want", sr * 72 / 100, sr * 85 / 100, 0.96f, 0.9f},
                {"this", sr * 85 / 100, sr * 98 / 100, 0.96f, 0.9f},
                {"now", sr * 98 / 100, sr * 130 / 100, 0.96f, 0.9f},
            };
            LiveStream ls_3;
            std::string out_3, settled_3;
            std::vector<float> three_commit(sr * 120 / 100, 0.f);
            for (size_t i = sr * 10 / 100; i < sr * 80 / 100; ++i)
                three_commit[i] = 0.14f * std::sin(2.0f * 3.1415926f * 440.0f * float(i) / float(sr));
            auto plan_3 = ls_3.plan_tick(three_commit.data(), sr * 116 / 100, settled_3);
            out_3 += settled_3;
            out_3 += ls_3.apply_words(three_commit.data(), sr * 116 / 100, three_init, plan_3.hold_words);
            plan_3 = ls_3.plan_tick(three_commit.data(), sr * 120 / 100, settled_3);
            out_3 += settled_3;
            out_3 += ls_3.apply_words(three_commit.data(), sr * 120 / 100, three_init, plan_3.hold_words);
            expect(out_3, "we want this", "3-word echo guard setup: committed 'we want this'");
            std::vector<float> three_finish = three_commit;
            three_finish.resize(sr * 150 / 100, 0.f);
            for (size_t i = sr * 98 / 100; i < sr * 130 / 100; ++i)
                three_finish[i] = 0.14f * std::sin(2.0f * 3.1415926f * 440.0f * float(i) / float(sr));
            out_3 += ls_3.finish_with(three_finish.data(), three_finish.size(),
                                      [&](const std::vector<float> &, LiveStream::Pass) {
                                          return three_echo_tail;
                                      })
                         .text();
            expect(out_3, "we want this now",
                   "finish_with 3-word echo guard: drops overlapping 3-word echo while keeping 'now'");
        }
    }

    {
        // Seam echo suppression after language-drift anchor recovery:
        // "Però non sfalta un" committed, followed by corrected "Pero nos falta un último empujón" where "un"
        // shifts slightly past the committed frontier. Must emit "último empujón" without doubling "un".
        const size_t sr = stream_rate;
        std::vector<float> audio(sr * 4, 0.f);
        for (size_t i = sr * 20 / 100; i < sr * 320 / 100; ++i)
            audio[i] = 0.15f * std::sin(2.0f * 3.1415926f * 440.0f * float(i) / float(sr));
        const std::vector<Word> drifted_es{
            {"Però", sr * 20 / 100, sr * 55 / 100, 0.96f, 0.90f},
            {"non", sr * 55 / 100, sr * 85 / 100, 0.96f, 0.90f},
            {"sfalta", sr * 85 / 100, sr * 125 / 100, 0.96f, 0.90f},
            {"un", sr * 125 / 100, sr * 145 / 100, 0.96f, 0.90f},
            {"ultimo", sr * 145 / 100, sr * 185 / 100, 0.70f, 0.20f},
        };
        const std::vector<Word> corrected_es{
            {"Pero", sr * 20 / 100, sr * 55 / 100, 0.96f, 0.90f},
            {"nos", sr * 55 / 100, sr * 85 / 100, 0.96f, 0.90f},
            {"falta", sr * 85 / 100, sr * 125 / 100, 0.96f, 0.90f},
            {"un", sr * 150 / 100, sr * 175 / 100, 0.96f, 0.90f},
            {"último", sr * 180 / 100, sr * 230 / 100, 0.96f, 0.90f},
            {"empujón", sr * 230 / 100, sr * 280 / 100, 0.96f, 0.90f},
        };
        {
            // (a) Via recover_anchor() with pending tail after language-drift correction.
            LiveStream ls;
            std::string out;
            out += ls.apply_words(audio.data(), sr * 190 / 100, drifted_es, 1);
            out += ls.apply_words(audio.data(), sr * 198 / 100, drifted_es, 1);
            out += ls.apply_words(audio.data(), sr * 206 / 100, drifted_es, 1);
            expect(out, "Però non sfalta un", "seam echo setup: committed drifted prefix");
            // 3 unaligned ticks trigger recover_anchor(), followed by steady-state emission.
            for (int i = 0; i < 4; ++i)
                out += ls.apply_words(audio.data(), sr * 310 / 100, corrected_es, 1);
            out += ls.finish_with(audio.data(), sr * 330 / 100,
                                  [&](const std::vector<float> &, LiveStream::Pass) { return corrected_es; })
                       .text();
            expect(out, "Però non sfalta un último empujón",
                   "seam echo (recover_anchor): shifted 'un' after language-drift correction is not doubled");
        }
        {
            // (b) Via locate_held() early-return path when loc.score == 0 and pending starts with drifted tail "un".
            Agreement st;
            st.committed = {"Claro", "non", "sfalta", "un"};
            st.committed_starts = {sr * 20 / 100, sr * 55 / 100, sr * 85 / 100, sr * 125 / 100};
            st.committed_ends = {sr * 55 / 100, sr * 85 / 100, sr * 125 / 100, sr * 145 / 100};
            st.typed_end = sr * 145 / 100;
            st.typed = true;
            st.pending = {"un", "último"};
            st.pending_runs = {1u, 1u};
            const std::vector<Word> held_shifted{
                {"Pero", sr * 20 / 100, sr * 55 / 100, 0.96f, 0.90f},
                {"nos", sr * 55 / 100, sr * 85 / 100, 0.96f, 0.90f},
                {"falta", sr * 85 / 100, sr * 150 / 100, 0.96f, 0.90f},
                {"un", sr * 150 / 100, sr * 175 / 100, 0.96f, 0.90f},
                {"último", sr * 180 / 100, sr * 225 / 100, 0.96f, 0.90f},
                {"empujón", sr * 225 / 100, sr * 270 / 100, 0.96f, 0.90f},
            };
            // Tick 1 hits loc.score == 0 -> locate_held() = 3 ("un"), skipped to 4 ("último"); tick 2 emits " último".
            std::string emitted = commit(st, held_shifted, 1, 2);
            emitted += commit(st, held_shifted, 1, 2);
            expect(emitted, " último",
                   "seam echo (locate_held): early-return path skips drifted tail echo 'un'");
        }
        {
            // (c) Genuine adjacent repeats ("that that" and "dinero, dinero") must be preserved intact.
            Agreement en;
            const std::vector<Word> en_first{
                {"I", sr * 10 / 100, sr * 25 / 100, 0.96f, 0.90f},
                {"know", sr * 25 / 100, sr * 55 / 100, 0.96f, 0.90f},
                {"that", sr * 55 / 100, sr * 80 / 100, 0.96f, 0.90f},
            };
            const std::vector<Word> en_both{
                {"I", sr * 10 / 100, sr * 25 / 100, 0.96f, 0.90f},
                {"know", sr * 25 / 100, sr * 55 / 100, 0.96f, 0.90f},
                {"that", sr * 55 / 100, sr * 80 / 100, 0.96f, 0.90f},
                {"that", sr * 82 / 100, sr * 105 / 100, 0.96f, 0.90f},
                {"works.", sr * 105 / 100, sr * 140 / 100, 0.96f, 0.90f},
            };
            std::string en_out = commit(en, en_first, 0, 2);
            en_out += commit(en, en_first, 0, 2);
            en_out += commit(en, en_both, 0, 2);
            en_out += commit(en, en_both, 0, 2);
            expect(en_out, "I know that that works.", "genuine adjacent repeat: 'that that' preserved intact");

            Agreement es;
            const std::vector<Word> es_first{
                {"solo", sr * 10 / 100, sr * 40 / 100, 0.96f, 0.90f},
                {"dinero,", sr * 40 / 100, sr * 80 / 100, 0.96f, 0.90f},
            };
            const std::vector<Word> es_both{
                {"solo", sr * 10 / 100, sr * 40 / 100, 0.96f, 0.90f},
                {"dinero,", sr * 40 / 100, sr * 80 / 100, 0.96f, 0.90f},
                {"dinero", sr * 82 / 100, sr * 118 / 100, 0.96f, 0.90f},
                {"real.", sr * 118 / 100, sr * 155 / 100, 0.96f, 0.90f},
            };
            std::string es_out = commit(es, es_first, 0, 2);
            es_out += commit(es, es_first, 0, 2);
            es_out += commit(es, es_both, 0, 2);
            es_out += commit(es, es_both, 0, 2);
            expect(es_out, "solo dinero, dinero real.", "genuine adjacent repeat: 'dinero, dinero' preserved intact");
        }

        // Multilingual folding (ẞ, Arabic harakat/tatweel), abbreviations, Unicode case helpers.
        {
            static_assert(same_word("STRASSE", "strasse"));
            static_assert(same_word("GRO\xE1\xBA\x9E", "gro\xC3\x9F")); // GROẞ vs groß
            static_assert(same_word("\xD8\xB3\xD8\xA7\xD8\xAE\xD9\x86\xD9\x8B\xD8\xA7",
                                    "\xD8\xB3\xD8\xA7\xD8\xAE\xD9\x86\xD8\xA7")); // ساخنًا vs ساخنا
            static_assert(same_word("\xD9\x83\xD9\x80\xD8\xAA\xD9\x80\xD8\xA7\xD8\xA8",
                                    "\xD9\x83\xD8\xAA\xD8\xA7\xD8\xA8")); // كـتـاب vs كتاب
            static_assert(!same_word("\xD9\x83\xD8\xAA\xD8\xA7\xD8\xA8", "\xD9\x83\xD8\xAA\xD8\xA8"));
            static_assert(!has_synthetic_boundary_period("usw.") && !has_synthetic_boundary_period("Hr.") &&
                          !has_synthetic_boundary_period("Sra.") && !has_synthetic_boundary_period("Dott.") &&
                          !has_synthetic_boundary_period("ecc.") && !has_synthetic_boundary_period("Mme.") &&
                          !has_synthetic_boundary_period("\xC3\x9C.")); // Ü.
            static_assert(has_synthetic_boundary_period("Hallo."));
            static_assert(detail::is_unicode_lower_cp(0x00FCu) && detail::is_unicode_lower_cp(0x00EAu) &&
                          !detail::is_unicode_lower_cp(0x00DCu) && !detail::is_unicode_lower_cp('A'));
        }

        // pending_revisions telemetry: increments on non-prefix replacement, stays 0 on monotonic extension.
        {
            Agreement ag;
            (void)commit(ag, std::vector<Word>{{"alpha", 0, 1000, 0.9f}, {"beta", 1000, 2000, 0.9f}}, 2, 2);
            expect(ag.pending_revisions, 0u, "pending_revisions: initial pending has 0 revisions");
            (void)commit(ag, std::vector<Word>{{"alpha", 0, 1000, 0.9f}, {"gamma", 1000, 2000, 0.9f}}, 2, 2);
            expect(ag.pending_revisions, 1u, "pending_revisions: replacing beta->gamma increments count");
            (void)commit(ag, std::vector<Word>{{"alpha", 0, 1000, 0.9f}, {"gamma", 1000, 2000, 0.9f}, {"delta", 2000, 3000, 0.9f}}, 2, 2);
            expect(ag.pending_revisions, 1u, "pending_revisions: monotonic extension keeps count unchanged");
            // Commit "alpha" (agreed=1) while simultaneously revising trailing "gamma" -> "epsilon" (new_pending=1).
            Agreement ag2;
            (void)commit(ag2, std::vector<Word>{{"alpha", 0, 1000, 0.9f}, {"beta", 1000, 2000, 0.9f}}, 0, 2);
            (void)commit(ag2, std::vector<Word>{{"alpha", 0, 1000, 0.9f}, {"gamma", 1000, 2000, 0.9f}}, 1, 2);
            expect(ag2.pending_revisions, 1u,
                   "pending_revisions: revising trailing pending word while agreed >= 1 increments count");
        }

        // Anchor-free last-resort trim fires before 22 s window_limit when anchors have missing/zero timestamps.
        {
            constexpr size_t dur = 21 * stream_rate;
            std::vector<float> stall_audio(dur, 0.f);
            for (size_t i = 0; i < dur; ++i) {
                const float t = float(i) / float(stream_rate);
                // Periodic 300 Hz speech-like bursts with quieter dips so quietest_point finds a valley.
                const float env = ((i / (stream_rate / 2)) % 2 == 0) ? 0.08f : 0.005f;
                stall_audio[i] = env * std::sin(2.f * 3.1415926f * 300.f * t);
            }
            LiveStream ls;
            std::string settled;
            size_t len = 10 * stream_rate;
            (void)ls.plan_tick(stall_audio.data(), len, settled);
            // Commit untimed words (end_sample == 0) so inter-word anchor cut cannot fire.
            (void)ls.apply_words(stall_audio.data(), len, {{"one", 0, 0, 0.9f}, {"two", 0, 0, 0.9f}}, 1);
            (void)ls.apply_words(stall_audio.data(), len, {{"one", 0, 0, 0.9f}, {"two", 0, 0, 0.9f}}, 1);
            const size_t offset_before = ls.offset();
            (void)ls.apply_words(stall_audio.data(), dur, {{"one", 0, 0, 0.9f}, {"two", 0, 0, 0.9f}, {"three", 0, 0, 0.9f}}, 1);
            expect(ls.offset() > offset_before ? 1 : 0, 1,
                   "anchor-free trim: advances offset before 22 s run_long_cut stall when timestamps are 0");
            expect(dur - ls.offset() < window_limit ? 1 : 0, 1,
                   "anchor-free trim: remaining window stays below 22 s window_limit");
        }
    }

    if (failures)
        return EXIT_FAILURE;
    std::puts("stream-test: all passed");
    return EXIT_SUCCESS;
}
