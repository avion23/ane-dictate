// Checks the LocalAgreement-2 committer and the window cut; exits non-zero on the first failure.
#include "core/stream.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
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

    if (failures)
        return EXIT_FAILURE;
    std::puts("stream-test: all passed");
    return EXIT_SUCCESS;
}
