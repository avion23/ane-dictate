// Checks the LocalAgreement-2 committer and the window cut; exits non-zero on the first failure.
#include "core/stream.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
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
        // LiveStream: 0 evals on silence, conditioned_window taper+pad, 350 ms right-horizon holdback, and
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
            {"alpha", 4000, 12000, 0.9f},
            {"beta", 12000, 22000, 0.9f},
            {"gamma", 22000, 34000, 0.9f},
            {"speculative", 42000, 47000, 0.4f},
        };
        expect(ls.apply_words(audio.data(), stream_rate * 3, w1, plan.hold_words), "", "first tick holds pending");
        expect(ls.apply_words(audio.data(), stream_rate * 3 + stream_rate / 10, w1, plan.hold_words), "",
               "active speech: two transcripts do not agree yet");
        // Third active tick at 3.2 s: 'speculative' is inside 350 ms horizon so it stays held back.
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
            {"a", 4000, 12000, 0.9f},  {"b", 12000, 20000, 0.9f}, {"c", 20000, 28000, 0.9f}, {"d", 28000, 34000, 0.9f},
            {"e", 34000, 38000, 0.9f}, {"f", 38000, 42000, 0.9f}, {"g", 42000, 46000, 0.9f},
        };
        expect(ls.apply_words(audio.data(), stream_rate * 3, good, plan.hold_words), "", "anchor-loss: first tick");
        expect(ls.apply_words(audio.data(), stream_rate * 3 + 1600, good, 2), "", "anchor-loss: second tick");
        expect(ls.apply_words(audio.data(), stream_rate * 3 + 3200, good, 2), "a b c d e", "anchor-loss: agreed prefix");
        // 650 ms of silence, so the retry 200 ms later (850 ms) still comes before the 900 ms utterance pause.
        const size_t clause_len = stream_rate * 3 + stream_rate * 65 / 100;
        plan = ls.plan_tick(audio.data(), clause_len, settled);
        expect(plan.action == LiveStream::Action::run_words && plan.hold_words == 1 ? "clause" : "other", "clause",
               "anchor-loss: clause pause runs with hold 1");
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
            {"a", 4000, 12000, 0.9f},  {"b", 12000, 20000, 0.9f}, {"c", 20000, 28000, 0.9f}, {"d", 28000, 34000, 0.9f},
            {"e", 34000, 38000, 0.9f}, {"f", 38000, 42000, 0.9f}, {"g", 42000, 46000, 0.9f},
        };
        ls.apply_words(audio.data(), stream_rate * 3, good, 2);
        ls.apply_words(audio.data(), stream_rate * 3 + 1600, good, 2);
        ls.apply_words(audio.data(), stream_rate * 3 + 3200, good, 2);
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
            words.push_back({"w" + std::to_string(k), k * 2 * stream_rate, k * 2 * stream_rate + stream_rate * 5 / 2, 0.9f});
        ls.apply_words(audio.data(), audio.size(), words, 2);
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
            {"a", 4000, 12000, 0.9f},  {"b", 12000, 20000, 0.9f}, {"c", 20000, 28000, 0.9f}, {"d", 28000, 34000, 0.9f},
            {"e", 34000, 38000, 0.9f}, {"f", 38000, 42000, 0.9f}, {"g", 42000, 46000, 0.9f},
        };
        ls.apply_words(audio.data(), stream_rate * 3, good, 2);
        ls.apply_words(audio.data(), stream_rate * 3 + 1600, good, 2);
        expect(ls.apply_words(audio.data(), audio.size(), good, 2), "a b c d e", "empty final: agreed prefix");
        expect(ls.needs_finish_asr(audio.data(), audio.size()) ? "yes" : "no", "yes", "empty final: stop mid-speech");
        expect(ls.finish(final_text), " f g", "empty final: an empty or unanchored final transcript keeps the held words");
        expect(ls.hud_pending(), "", "empty final: nothing left pending");
    }

    {
        // The HUD snapshot: typed words, pending words with their confidences, and the decidedness of the pending
        // tail. The utterance pause is 900 ms; the clause pause stays at 600 ms.
        expect(LiveStream::utterance_pause, stream_rate * 9 / 10, "utterance pause is 900 ms");
        expect(LiveStream::clause_pause, stream_rate * 6 / 10, "clause pause is 600 ms");
        LiveStream ls;
        std::vector<float> audio(stream_rate * 5, 0.f);
        for (size_t i = 0; i < stream_rate * 3; ++i)
            audio[i] = 0.15f * std::sin(2.0f * 3.1415926f * 700.0f * float(i) / float(stream_rate));
        std::string settled;
        expect(ls.hud_snapshot() == HudSnapshot{} ? "empty" : "other", "empty", "hud: a new session shows nothing");
        ls.plan_tick(audio.data(), stream_rate * 3, settled);
        const std::vector<Word> good{
            {"a", 4000, 12000, 0.9f},  {"b", 12000, 20000, 0.9f}, {"c", 20000, 28000, 0.9f}, {"d", 28000, 34000, 0.9f},
            {"e", 34000, 38000, 0.9f}, {"f", 38000, 42000, 0.7f}, {"g", 42000, 46000, 0.3f},
        };
        const auto near = [](float got, double want) { return std::fabs(double(got) - want) < 1e-5; };
        ls.apply_words(audio.data(), stream_rate * 3, good, 2);
        auto snap = ls.hud_snapshot();
        expect(snap.words.size(), 7, "hud: first hypothesis is all pending");
        expect(snap.settling_tail && snap.words.front().pending ? "pending" : "other", "pending", "hud: settling");
        expect(near(snap.decidedness, std::pow(0.9 * 0.9 * 0.9 * 0.9 * 0.9 * 0.7 * 0.3, 1.0 / 7.0)) ? "mean" : "other",
               "mean", "hud: decidedness is the geometric mean of all seven pending confidences");
        expect(ls.apply_words(audio.data(), stream_rate * 3 + 1600, good, 2), "", "hud: two transcripts type nothing");
        expect(ls.apply_words(audio.data(), stream_rate * 3 + 3200, good, 2), "a b c d e", "hud: agreed prefix is typed");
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

        // 850 ms of silence is a clause pause, not yet an utterance pause.
        const auto plan = ls.plan_tick(audio.data(), stream_rate * 3 + stream_rate * 85 / 100, settled);
        expect(plan.action == LiveStream::Action::run_words && plan.hold_words == 1 && settled.empty() ? "clause" : "other",
               "clause", "hud: 850 ms of silence does not settle the utterance");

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
        // A long pause is compacted without closing the gate again: the silence after it costs no evals, and speech
        // resumes on its first tick. 3 s of speech, 14 s of silence, then speech.
        LiveStream ls;
        std::vector<float> audio(stream_rate * 19, 0.f);
        const auto fill = [&](size_t from, size_t to) {
            for (size_t i = from; i < to; ++i)
                audio[i] = 0.15f * std::sin(2.0f * 3.1415926f * 700.0f * float(i) / float(stream_rate));
        };
        fill(0, stream_rate * 3);
        std::string settled;
        auto plan = ls.plan_tick(audio.data(), stream_rate * 3, settled);
        const std::vector<Word> words{{"a", 4000, 12000, 0.9f}, {"b", 12000, 20000, 0.9f}, {"c", 20000, 28000, 0.9f}};
        ls.apply_words(audio.data(), stream_rate * 3, words, plan.hold_words);
        ls.apply_words(audio.data(), stream_rate * 3 + 1600, words, 2);
        expect(ls.apply_words(audio.data(), stream_rate * 3 + 3200, words, 2), "a", "compaction: agreed prefix");
        plan = ls.plan_tick(audio.data(), stream_rate * 5, settled);
        expect(settled, " b c", "compaction: the pause settles the tail");
        plan = ls.plan_tick(audio.data(), stream_rate * 16, settled);
        expect(ls.offset(), 0, "compaction: a 16 s window is kept");
        const size_t at = stream_rate * 16 + 3200;
        plan = ls.plan_tick(audio.data(), at, settled);
        expect(ls.offset(), at - LiveStream::utterance_pause, "compaction: past 16 s the window shrinks to its last 900 ms");
        expect(plan.action == LiveStream::Action::skip && settled.empty() && ls.agreement().committed.empty() &&
                       ls.last_hypothesis().empty()
                   ? "compacted"
                   : "other",
               "compacted", "compaction: the window starts empty and nothing is typed");
        // Silence goes on: every tick is skipped, however little audio it adds.
        size_t runs = 0;
        runs += ls.plan_tick(audio.data() + ls.offset(), at + 160 - ls.offset(), settled).action != LiveStream::Action::skip;
        for (size_t end = at + 3200; end <= stream_rate * 18; end += 3200)
            runs += ls.plan_tick(audio.data() + ls.offset(), end - ls.offset(), settled).action != LiveStream::Action::skip;
        expect(runs, 0, "compaction: silence after it costs no evals");
        expect(ls.needs_finish_asr(audio.data() + ls.offset(), stream_rate * 18 - ls.offset()) ? "yes" : "no", "no",
               "compaction: a stop in the silence needs no ASR");
        // Speech resumes at 18 s: the first tick holding 200 ms of it runs the model.
        fill(stream_rate * 18, audio.size());
        const size_t resumed = stream_rate * 18 + 3200;
        plan = ls.plan_tick(audio.data() + ls.offset(), resumed - ls.offset(), settled);
        expect(plan.action == LiveStream::Action::run_words && plan.hold_words == LiveStream::active_hold ? "run" : "skip",
               "run", "compaction: speech resumes on its first tick");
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
        // Active speech: the tick is 100 ms, a word needs three agreeing transcripts and must end 350 ms before the
        // window's end, or 200 ms when the model gives it and the word after it at least 0.9.
        expect(LiveStream::live_tick_ms, 100, "live tick is 100 ms");
        expect(LiveStream::right_horizon, stream_rate * 35 / 100, "right horizon is 350 ms");
        expect(LiveStream::fast_horizon, stream_rate * 20 / 100, "fast horizon is 200 ms");
        expect(LiveStream::active_agreement, 3, "active speech needs three transcripts");
        const size_t len = stream_rate * 3; // horizon from 42400, fast horizon from 44800
        std::vector<float> audio(len + stream_rate, 0.f);
        for (size_t i = 0; i < len; ++i)
            audio[i] = 0.15f * std::sin(2.0f * 3.1415926f * 700.0f * float(i) / float(stream_rate));
        // The text typed by the third of three identical active ticks; c, d and e end inside the right horizon.
        const auto third_tick = [&](float c_conf, float d_conf, float e_conf, size_t d_end) {
            const std::vector<Word> words{{"a", 4000, 12000, 0.95f},   {"b", 12000, 20000, 0.95f},
                                          {"c", 36000, 43000, c_conf}, {"d", 43000, d_end, d_conf},
                                          {"e", d_end, 47000, e_conf}};
            LiveStream ls;
            std::string settled;
            const auto plan = ls.plan_tick(audio.data(), len, settled);
            expect(plan.active_speech && plan.hold_words == LiveStream::active_hold ? "active" : "other", "active",
                   "horizon: speech up to the window's end is active");
            expect(ls.apply_words(audio.data(), len, words, plan.hold_words), "", "horizon: first transcript");
            expect(ls.apply_words(audio.data(), len, words, plan.hold_words), "", "horizon: second transcript");
            return ls.apply_words(audio.data(), len, words, plan.hold_words);
        };
        expect(third_tick(0.95f, 0.95f, 0.95f, 44000), "a b c d", "fast commit: confident words 200 ms back are typed");
        expect(third_tick(0.95f, 0.95f, 0.95f, 45000), "a b c", "fast commit: a word inside the fast horizon is held");
        expect(third_tick(0.95f, 0.95f, 0.5f, 44000), "a b c", "fast commit: a word before an unsure one is held");
        expect(third_tick(0.95f, 0.5f, 0.95f, 44000), "a b", "fast commit: an unsure word holds itself and the one before");
        expect(third_tick(0.5f, 0.95f, 0.95f, 44000), "a b", "fast commit: nothing is typed past a held word");
        expect(third_tick(0.89f, 0.95f, 0.95f, 44000), "a b", "fast commit: 0.89 is not confident");

        // A clause pause is not active speech: two transcripts agree, and only the last word is held.
        const std::vector<Word> words{{"a", 4000, 12000, 0.5f}, {"b", 12000, 20000, 0.5f}, {"c", 36000, 43000, 0.5f},
                                      {"d", 43000, 44000, 0.5f}, {"e", 44000, 47000, 0.5f}};
        LiveStream ls;
        std::string settled;
        auto plan = ls.plan_tick(audio.data(), len, settled);
        expect(ls.apply_words(audio.data(), len, words, plan.hold_words), "", "clause: first transcript");
        const size_t clause_len = len + stream_rate * 65 / 100;
        plan = ls.plan_tick(audio.data(), clause_len, settled);
        expect(!plan.active_speech && plan.hold_words == 1 ? "clause" : "other", "clause", "clause: 650 ms of silence");
        expect(ls.apply_words(audio.data(), clause_len, words, plan.hold_words), "a b c d",
               "clause: the second transcript types all but the last word");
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
        std::vector<Word> words{{"a", 4000, 12000, 0.9f},  {"b", 12000, 20000, 0.9f}, {"c", 20000, 28000, 0.9f},
                                {"d", 28000, 34000, 0.9f}, {"e", 34000, 38000, 0.9f}, {"f", 38000, 42000, 0.9f},
                                {"g", 42000, 46000, 0.9f}};
        ls.apply_words(audio.data(), audio.size(), words, 2);
        ls.apply_words(audio.data(), audio.size(), words, 2);
        expect(ls.apply_words(audio.data(), audio.size(), words, 2), "a b c d e", "dropped tail: agreed prefix");
        words.resize(5);
        expect(ls.apply_words(audio.data(), audio.size(), words, 2), "", "dropped tail: the shorter transcript types nothing");
        expect(ls.hud_pending(), "", "dropped tail: nothing is pending");
        expect(ls.needs_finish_asr(audio.data(), audio.size()) ? "yes" : "no", "yes",
               "dropped tail: the final pass still runs");
    }

    if (failures)
        return EXIT_FAILURE;
    std::puts("stream-test: all passed");
    return EXIT_SUCCESS;
}
