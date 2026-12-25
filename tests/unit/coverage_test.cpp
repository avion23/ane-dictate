#include "asr/cohere/coverage.hpp"
#include "core/types.hpp"

#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace dictate;
using namespace dictate::cohere;

void check(bool cond, const char *msg) {
    if (!cond)
        throw std::runtime_error(msg);
}

// Writes syllable-modulated 220 Hz speech-like signal across encoder frames [f_lo, f_hi).
void paint_voiced_frames(std::vector<float> &pcm, int f_lo, int f_hi) {
    constexpr double kPi = 3.14159265358979323846;
    const size_t s_lo = size_t(f_lo) * frame_samples;
    const size_t s_hi = std::min(pcm.size(), size_t(f_hi) * frame_samples);
    for (size_t i = s_lo; i < s_hi; ++i) {
        const double t = double(i) / double(audio::sample_rate);
        // 4 Hz syllable envelope keeps CV well above 0.12 so tone/hum rejection accepts it as speech.
        const double env = 0.20 + 0.15 * std::sin(2.0 * kPi * 4.0 * t);
        pcm[i] = float(env * std::sin(2.0 * kPi * 220.0 * t));
    }
}

Word make_word(std::string text, size_t start_s, size_t end_s, float conf = 0.95f) {
    Word w{};
    w.text = std::move(text);
    w.start_sample = start_s;
    w.end_sample = end_s;
    w.confidence = conf;
    return w;
}

void test_zero_holes_and_silence() {
    constexpr int frames = 48;
    std::vector<float> pcm(size_t(frames) * frame_samples, 0.f);
    paint_voiced_frames(pcm, 0, frames);
    std::vector<float> attn(size_t(frames), 0.10f);

    const Coverage full = detect_holes(pcm.data(), pcm.size(), attn.data(), attn.size());
    check(full.count == 0, "fully attended voiced audio reports zero holes");

    std::vector<float> silent(size_t(frames) * frame_samples, 0.f);
    std::vector<float> zero_attn(size_t(frames), 0.0f);
    const Coverage sil = detect_holes(silent.data(), silent.size(), zero_attn.data(), zero_attn.size());
    check(sil.count == 0, "silent audio reports zero holes despite zero attention");

    check(detect_holes(nullptr, pcm.size(), attn.data(), attn.size()).count == 0, "null pcm rejected");
    check(detect_holes(pcm.data(), pcm.size(), nullptr, attn.size()).count == 0, "null attention rejected");
    check(detect_holes(pcm.data(), size_t(audio::sample_rate) - 1, attn.data(), attn.size()).count == 0,
          "sub-1s audio rejected");
}

void test_head_and_tail_holes() {
    constexpr int frames = 60;
    std::vector<float> pcm(size_t(frames) * frame_samples, 0.f);
    paint_voiced_frames(pcm, 0, frames);

    // Head hole: frames [1..18) low attention, [18..59) solid.
    {
        std::vector<float> attn(size_t(frames), 0.10f);
        for (int t = 1; t < 18; ++t)
            attn[size_t(t)] = 0.0f;
        const Coverage cov = detect_holes(pcm.data(), pcm.size(), attn.data(), attn.size());
        check(cov.count == 1, "head hole detected");
        check(cov.holes[0].is_head && !cov.holes[0].is_tail, "head hole flags set correctly");
        check(cov.holes[0].t_lo == 0 && cov.holes[0].t_hi > 0, "head hole starts at frame 0");
    }

    // Tail hole separated from last solid attention by >= 2 unvoiced frames.
    {
        std::vector<float> tail_pcm(size_t(frames) * frame_samples, 0.f);
        paint_voiced_frames(tail_pcm, 0, 26);
        paint_voiced_frames(tail_pcm, 32, frames);
        std::vector<float> attn(size_t(frames), 0.10f);
        for (int t = 28; t < frames; ++t)
            attn[size_t(t)] = 0.0f;
        const Coverage cov = detect_holes(tail_pcm.data(), tail_pcm.size(), attn.data(), attn.size());
        check(cov.count == 1, "tail hole detected");
        check(!cov.holes[0].is_head && cov.holes[0].is_tail, "tail hole flags set correctly");
        check(cov.holes[0].t_hi == frames, "tail hole extends to final frame");
    }
}

void test_four_isolated_holes_selects_top_two_sorted() {
    constexpr int frames = 112;
    std::vector<float> pcm(size_t(frames) * frame_samples, 0.f);
    std::vector<float> attn(size_t(frames), 0.08f);

    // 4 disjoint holes separated by solid-attention islands and real unvoiced pauses after last_solid_before:
    // H1: [6,22) (~12 voiced), H2: [29,55) (~22 voiced, longest), H3: [62,78) (~12 voiced), H4: [85,105) (~16 voiced).
    auto make_hole = [&](int solid_lo, int solid_hi, int hole_lo, int hole_hi) {
        paint_voiced_frames(pcm, solid_lo, solid_hi - 2);
        paint_voiced_frames(pcm, hole_lo + 2, hole_hi - 2);
        for (int t = hole_lo; t < hole_hi; ++t)
            attn[size_t(t)] = 0.0f;
    };
    make_hole(1, 6, 6, 22);
    make_hole(22, 29, 29, 55);
    make_hole(55, 62, 62, 78);
    make_hole(78, 85, 85, 105);
    paint_voiced_frames(pcm, 105, 111);

    const Coverage cov = detect_holes(pcm.data(), pcm.size(), attn.data(), attn.size());
    check(cov.count == kMaxRecoveredHoles, "four isolated holes capped to kMaxRecoveredHoles (2)");
    check(cov.holes[0].t_lo < cov.holes[1].t_lo, "selected holes sorted ascending by t_lo");
    // The two longest holes are H2 (around 29..55) and H4 (around 85..105).
    check(cov.holes[0].t_lo >= 29 && cov.holes[0].t_hi <= 56, "first selected hole is longest interior hole H2");
    check(cov.holes[1].t_lo >= 85 && cov.holes[1].t_hi <= 106, "second selected hole is second-longest hole H4");
}

void test_frame_cap_and_cap_plus_one() {
    constexpr std::size_t cap = kMaxCoverageFrames;
    static_assert(cap == std::size_t(bucket_large));

    std::vector<float> pcm( (cap + 1) * frame_samples, 0.f);
    paint_voiced_frames(pcm, 0, int(cap + 1));
    std::vector<float> attn(cap + 1, 0.12f);
    for (std::size_t t = 1; t < 20; ++t)
        attn[t] = 0.0f;

    const Coverage at_cap = detect_holes(pcm.data(), cap * frame_samples, attn.data(), cap);
    check(at_cap.count == 1, "detect_holes accepts frames == kMaxCoverageFrames");

    const Coverage over_cap = detect_holes(pcm.data(), (cap + 1) * frame_samples, attn.data(), cap + 1);
    check(over_cap.count == 0, "detect_holes safely rejects frames == kMaxCoverageFrames + 1 without allocating");
}

void test_non_finite_attention_rejected() {
    constexpr int frames = 48;
    std::vector<float> pcm(size_t(frames) * frame_samples, 0.f);
    paint_voiced_frames(pcm, 0, frames);

    const float bad_vals[] = {
        std::numeric_limits<float>::quiet_NaN(),
        std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity(),
    };
    for (float bad : bad_vals) {
        std::vector<float> attn(size_t(frames), 0.10f);
        for (int t = 1; t < 20; ++t)
            attn[size_t(t)] = 0.0f;
        attn[10] = bad;
        check(detect_holes(pcm.data(), pcm.size(), attn.data(), attn.size()).count == 0,
              "non-finite interior attention rejected");

        std::vector<float> boundary(size_t(frames), 0.10f);
        for (int t = 1; t < 20; ++t)
            boundary[size_t(t)] = 0.0f;
        boundary[0] = bad;
        check(detect_holes(pcm.data(), pcm.size(), boundary.data(), boundary.size()).count == 0,
              "non-finite boundary attention rejected");
    }
}

void test_attached_word_tail_masking_and_tail_rejection() {
    constexpr int frames = 72;
    // Continuous voiced speech past last_solid_before with span < kMinAttachedTailVoicedSpan (after masking 14 frames).
    {
        std::vector<float> pcm(size_t(frames) * frame_samples, 0.f);
        // Solid attention ends around frame 10; continuously voiced up to frame 32 (21 frames after solid: 14 masked,
        // leaving ~7-8 voiced frames < 13 attached tail span and < 10 voiced frames).
        paint_voiced_frames(pcm, 0, 32);
        std::vector<float> attn(size_t(frames), 0.0f);
        for (int t = 1; t <= 12; ++t)
            attn[size_t(t)] = 0.12f;
        const Coverage short_tail = detect_holes(pcm.data(), pcm.size(), attn.data(), attn.size());
        check(short_tail.count == 0, "short continuously-voiced attached tail masked and suppressed");
    }

    // Long continuously-voiced tail past last_solid_before survives masking (14 masked + >= 13 remaining).
    {
        std::vector<float> pcm(size_t(frames) * frame_samples, 0.f);
        paint_voiced_frames(pcm, 0, 60);
        std::vector<float> attn(size_t(frames), 0.0f);
        for (int t = 1; t <= 12; ++t)
            attn[size_t(t)] = 0.12f;
        const Coverage long_tail = detect_holes(pcm.data(), pcm.size(), attn.data(), attn.size());
        check(long_tail.count == 1 && long_tail.holes[0].is_tail,
              "long continuously-voiced tail (>= 14 + 13 frames) still triggers tail recovery");
    }

    // Interior hole also applies uniform kMaxAttachedWordTailFrames masking.
    {
        std::vector<float> pcm(size_t(frames) * frame_samples, 0.f);
        paint_voiced_frames(pcm, 0, 30);
        paint_voiced_frames(pcm, 48, 65);
        std::vector<float> attn(size_t(frames), 0.0f);
        for (int t = 1; t <= 12; ++t)
            attn[size_t(t)] = 0.12f;
        for (int t = 48; t < frames; ++t)
            attn[size_t(t)] = 0.12f;
        const Coverage interior_masked = detect_holes(pcm.data(), pcm.size(), attn.data(), attn.size());
        check(interior_masked.count == 0, "interior hole applies uniform attached word-tail masking");
    }

    // Tail slice start guard: >= words.back().start_sample + 3 * frame_samples.
    {
        std::vector<float> pcm(size_t(frames) * frame_samples, 0.f);
        paint_voiced_frames(pcm, 0, frames);
        const std::vector<Word> existing = {make_word("implementation", 10 * frame_samples, 20 * frame_samples)};
        const VoicedHole h{11, frames, false, true};
        const SliceWindow win = compute_hole_slice(pcm.data(), pcm.size(), pcm.size(), h, existing);
        check(win.valid, "tail slice window valid");
        check(win.start >= existing.back().start_sample + 3 * frame_samples,
              "tail slice_start clamped >= words.back().start_sample + 3 * frame_samples");
        check(win.end == pcm.size(), "tail slice_end covers eff_n");
    }

    // Low-confidence (< 0.75) 1-word tail slice rejection when adjacent to words.back().end_sample.
    {
        const VoicedHole h{22, 40, false, true};
        const std::vector<Word> existing = {make_word("implementation", 10 * frame_samples, 20 * frame_samples)};
        const std::vector<Word> low_one = {make_word("tion", 0, 4 * frame_samples, 0.74f)};
        const std::vector<Word> ok_one = {make_word("next", 0, 4 * frame_samples, 0.75f)};
        const std::vector<Word> low_two = {make_word("and", 0, 2 * frame_samples, 0.40f),
                                           make_word("more", 2 * frame_samples, 5 * frame_samples, 0.40f)};
        const std::vector<Word> ok_two = {make_word("and", 0, 2 * frame_samples, 0.72f),
                                          make_word("more", 2 * frame_samples, 5 * frame_samples, 0.72f)};
        check(!should_accept_hole_words(h, existing, low_one, 24 * frame_samples),
              "low-confidence 1-word tail rejected within 4 frames of words.back().end_sample");
        check(should_accept_hole_words(h, existing, low_one, 25 * frame_samples),
              "low-confidence 1-word tail accepted when > 4 frames after words.back().end_sample");
        check(should_accept_hole_words(h, existing, ok_one, 24 * frame_samples),
              "1-word tail with confidence >= 0.75 accepted");
        check(!should_accept_hole_words(h, existing, low_two, 24 * frame_samples),
              "multi-word tail hallucination with mean confidence < 0.72 rejected");
        check(should_accept_hole_words(h, existing, ok_two, 24 * frame_samples),
              "multi-word tail with mean confidence >= 0.72 accepted");
        check(!should_accept_hole_words(h, existing, {}, 24 * frame_samples), "empty hole_words rejected");

        // Digit-ending previous word rejects attached 1-word numeral-tail re-decode ("403" -> "Quattrocentotré.").
        const std::vector<Word> digit_prev = {make_word("403", 10 * frame_samples, 20 * frame_samples)};
        check(!should_accept_hole_words(h, digit_prev, ok_one, 20 * frame_samples + audio::sample_rate),
              "1-word tail attached within 1.2s of digit-ending word rejected");
        check(should_accept_hole_words(h, digit_prev, ok_one, 20 * frame_samples + audio::sample_rate * 13 / 10),
              "1-word tail > 1.2s after digit-ending word accepted");

        // effective_tail: even when an EOS spike sets is_tail=false, holes past existing_words.back() are gated.
        const VoicedHole eos_spiked{20, 35, false, false};
        check(!should_accept_hole_words(eos_spiked, digit_prev, ok_one, 20 * frame_samples),
              "effective_tail rejects numeral-tail re-decode even when is_tail=false");
        check(!should_accept_hole_words(eos_spiked, existing, low_two, 20 * frame_samples),
              "effective_tail rejects low-confidence multi-word hallucination even when is_tail=false");
    }

    // Quiet tail noise (< 0.22 * piece_rms) rejected by detect_holes relative RMS gate.
    {
        std::vector<float> pcm(size_t(frames) * frame_samples, 0.f);
        paint_voiced_frames(pcm, 0, 26);
        paint_voiced_frames(pcm, 32, frames);
        for (size_t i = size_t(32) * frame_samples; i < pcm.size(); ++i)
            pcm[i] *= 0.10f; // 10% amplitude of speech -> well below 0.22 * piece_rms
        std::vector<float> attn(size_t(frames), 0.10f);
        for (int t = 28; t < frames; ++t)
            attn[size_t(t)] = 0.0f;
        const Coverage quiet_tail = detect_holes(pcm.data(), pcm.size(), attn.data(), attn.size());
        check(quiet_tail.count == 0, "quiet tail breath/noise (< 0.22 * piece_rms) rejected by detect_holes");
    }

    // Quiet trailing chatter (~0.25 * covered_rms) rejected even when surrounding silence dilutes piece_rms.
    {
        constexpr int long_frames = 108;
        std::vector<float> pcm(size_t(long_frames) * frame_samples, 0.f);
        paint_voiced_frames(pcm, 4, 30);   // solid covered speech
        // long silence [30..84) lowers piece_rms relative to covered_rms (~0.49 * covered_rms)
        paint_voiced_frames(pcm, 84, 102);
        for (size_t i = size_t(84) * frame_samples; i < size_t(102) * frame_samples; ++i)
            pcm[i] *= 0.25f; // > 0.22 * piece_rms (~0.11 * cov), but < 0.30 * covered_rms
        std::vector<float> attn(size_t(long_frames), 0.0f);
        for (int t = 4; t < 30; ++t)
            attn[size_t(t)] = 0.12f;
        const Coverage chatter = detect_holes(pcm.data(), pcm.size(), attn.data(), attn.size());
        check(chatter.count == 0, "quiet trailing chatter (0.25 * covered_rms) rejected despite silence-diluted piece_rms");

        // Same-speaker tail clause at 0.45 * covered_rms is still detected.
        std::vector<float> real_tail(size_t(long_frames) * frame_samples, 0.f);
        paint_voiced_frames(real_tail, 4, 30);
        paint_voiced_frames(real_tail, 84, 102);
        for (size_t i = size_t(84) * frame_samples; i < size_t(102) * frame_samples; ++i)
            real_tail[i] *= 0.45f;
        const Coverage valid_tail = detect_holes(real_tail.data(), real_tail.size(), attn.data(), attn.size());
        check(valid_tail.count == 1 && valid_tail.holes[0].is_tail,
              "same-speaker tail clause (0.45 * covered_rms) still detected");
    }

    // Head hole gating: reject low confidence (< 0.72) and cross-script hallucinations; keep matching Latin/code-switch.
    {
        const VoicedHole head_h{0, 12, true, false};
        const std::vector<Word> existing_en = {make_word("Well", 12 * frame_samples, 16 * frame_samples),
                                               make_word("I", 16 * frame_samples, 18 * frame_samples),
                                               make_word("did", 18 * frame_samples, 22 * frame_samples)};
        const std::vector<Word> low_head = {make_word("Actually", 0, 6 * frame_samples, 0.65f)};
        const std::vector<Word> cjk_hall = {make_word("ははは。", 0, 6 * frame_samples, 0.99f)};
        const std::vector<Word> ok_head_de = {make_word("Übrigens", 0, 6 * frame_samples, 0.90f)};
        check(!should_accept_hole_words(head_h, existing_en, low_head, 0),
              "low-confidence is_head hole rejected");
        check(!should_accept_hole_words(head_h, existing_en, cjk_hall, 0),
              "cross-script CJK is_head hallucination rejected before Latin words");
        check(should_accept_hole_words(head_h, existing_en, ok_head_de, 0),
              "matching-script high-confidence is_head hole (including Latin code-switch) accepted");
    }
}

void test_splice_seam_period_stripping_and_timestamps() {
    const size_t gap_599ms = size_t(audio::sample_rate) * 599 / 1000;
    const size_t gap_600ms = kMaxMidSentenceSpliceGap;
    const size_t gap_601ms = kMaxMidSentenceSpliceGap + 1;

    // Head splice: gap < 600 ms strips synthetic period; > 600 ms keeps it; clamps overlapping start timestamp.
    {
        std::vector<Word> words = {make_word("world", 10000, 15000)};
        std::vector<Word> hole = {make_word("hello.", 1000, 11000 - gap_599ms)};
        splice_hole_words(words, std::move(hole), 0, 11000, true, false);
        check(words.size() == 2 && words[0].text == "hello", "head splice strips period when gap < 600 ms");
        check(words[1].start_sample == 11000 && words[1].end_sample == 15000,
              "head splice clamps overlapping word start_sample to slice_end");
    }
    {
        std::vector<Word> words = {make_word("world", 20000, 25000)};
        std::vector<Word> hole = {make_word("hello.", 1000, 20000 - gap_601ms)};
        splice_hole_words(words, std::move(hole), 0, 10000, true, false);
        check(words.size() == 2 && words[0].text == "hello.", "head splice keeps period when gap > 600 ms");
    }

    // Exact 600 ms boundary: preserves existing <= kMaxMidSentenceSpliceGap contract.
    {
        std::vector<Word> words = {make_word("alpha.", 1000, 5000)};
        std::vector<Word> hole = {make_word("beta", 0, 3000)};
        const size_t slice_start = 5000 + gap_600ms;
        splice_hole_words(words, std::move(hole), slice_start, slice_start + 3000, false, true);
        check(words.size() == 2 && words[0].text == "alpha", "tail splice strips period at exact 600 ms boundary");
        check(words[1].start_sample == slice_start && words[1].end_sample == slice_start + 3000,
              "tail splice offsets hole word timestamps by slice_start");
    }
    {
        std::vector<Word> words = {make_word("alpha.", 1000, 5000)};
        std::vector<Word> hole = {make_word("beta", 0, 3000)};
        const size_t slice_start = 5000 + gap_601ms;
        splice_hole_words(words, std::move(hole), slice_start, slice_start + 3000, false, true);
        check(words.size() == 2 && words[0].text == "alpha.", "tail splice preserves period when gap > 600 ms");
    }

    // Preserve ?, !, ..., and abbreviations (Mr., Dr., Mrs., J.) even on tight < 600 ms seams.
    for (const char *keep_tok : {"why?", "wait!", "well...", "Mr.", "Dr.", "Mrs.", "J."}) {
        std::vector<Word> words = {make_word(keep_tok, 1000, 5000)};
        std::vector<Word> hole = {make_word("next", 0, 3000)};
        splice_hole_words(words, std::move(hole), 5500, 9000, false, true);
        check(words[0].text == keep_tok, "non-synthetic punctuation/abbreviation preserved across mid-sentence seam");
    }

    // Interior splice: strips periods on both left and right tight seams, deduplicates edge words, preserves order.
    {
        std::vector<Word> words = {make_word("one.", 0, 4000), make_word("four", 16000, 20000)};
        std::vector<Word> hole = {make_word("one", 0, 1000), make_word("two", 1000, 4000),
                                  make_word("three.", 4000, 11000), make_word("four", 11000, 12000)};
        splice_hole_words(words, std::move(hole), 4500, 17000, false, false);
        check(words.size() == 4, "interior splice deduplicates both boundary words");
        check(words[0].text == "one" && words[1].text == "two" && words[2].text == "three" && words[3].text == "four",
              "interior splice strips periods on both mid-sentence seams and maintains order");
        for (size_t i = 1; i < words.size(); ++i)
            check(words[i].start_sample >= words[i - 1].start_sample, "interior splice maintains monotonic start");
    }

    // Full-span head+tail replacement only when hole_words has strictly more words.
    {
        std::vector<Word> words = {make_word("a", 0, 1000), make_word("b", 1000, 2000)};
        std::vector<Word> fewer = {make_word("x", 0, 2000)};
        splice_hole_words(words, std::move(fewer), 0, 2000, true, true);
        check(words.size() == 2 && words[0].text == "a", "head+tail keeps existing words when hole has fewer");
        std::vector<Word> more = {make_word("x", 0, 500), make_word("y", 500, 1200), make_word("z", 1200, 2000)};
        splice_hole_words(words, std::move(more), 0, 2000, true, true);
        check(words.size() == 3 && words[0].text == "x", "head+tail replaces when hole has strictly more words");
    }

    // Multi-word (2- and 3-word) seam deduplication on head, tail, and interior holes.
    {
        std::vector<Word> words = {make_word("we", 10000, 12000), make_word("should", 12000, 15000),
                                   make_word("go", 15000, 18000)};
        std::vector<Word> hole = {make_word("today", 2000, 6000), make_word("we", 6000, 8000),
                                  make_word("should", 8000, 10000)};
        splice_hole_words(words, std::move(hole), 0, 12000, true, false);
        check(words.size() == 4 && words[0].text == "today" && words[1].text == "we" && words[2].text == "should" &&
                  words[3].text == "go",
              "head splice deduplicates 2-word overlap phrase");
    }
    {
        std::vector<Word> words = {make_word("keep", 1000, 3000), make_word("track", 3000, 6000),
                                   make_word("of", 6000, 8000)};
        std::vector<Word> hole = {make_word("keep", 0, 2000), make_word("track", 2000, 4000),
                                  make_word("of", 4000, 6000), make_word("context", 6000, 9000)};
        splice_hole_words(words, std::move(hole), 3500, 14000, false, true);
        check(words.size() == 4 && words[0].text == "keep" && words[1].text == "track" && words[2].text == "of" &&
                  words[3].text == "context",
              "tail splice deduplicates 3-word overlap phrase");
    }
    {
        // Interior hole replaces existing stray word inside (slice_start, slice_end) and dedups 2-word seams.
        std::vector<Word> words = {make_word("a", 0, 2000), make_word("b", 2000, 4000),
                                   make_word("stray", 7000, 9000), make_word("e", 13000, 15000),
                                   make_word("f", 15000, 17000)};
        std::vector<Word> hole = {make_word("a", 0, 1000), make_word("b", 1000, 2000),
                                  make_word("c", 2500, 4500), make_word("d", 4500, 6500),
                                  make_word("e", 7500, 9500), make_word("f", 9500, 11500)};
        splice_hole_words(words, std::move(hole), 5000, 12000, false, false);
        check(words.size() == 6 && words[0].text == "a" && words[1].text == "b" && words[2].text == "c" &&
                  words[3].text == "d" && words[4].text == "e" && words[5].text == "f",
              "interior splice replaces stray word inside slice and deduplicates 2-word seams");
    }
    {
        // Genuine spoken repeat ("that that") inside a hole is preserved (never collapsed within hole_words).
        std::vector<Word> words = {make_word("know", 0, 4000), make_word("works", 16000, 20000)};
        std::vector<Word> hole = {make_word("that", 1000, 3500), make_word("that", 4000, 6500)};
        splice_hole_words(words, std::move(hole), 5000, 15000, false, false);
        check(words.size() == 4 && words[0].text == "know" && words[1].text == "that" && words[2].text == "that" &&
                  words[3].text == "works",
              "interior splice preserves genuine spoken 'that that' inside hole");
    }
    {
        // Wide tail seam dedup (up to 1.0 s) deduplicates repeated year tokens like "2002." + "2002.".
        std::vector<Word> words = {make_word("Proactive", 1000, 4000), make_word("2002.", 4000, 8000)};
        std::vector<Word> hole = {make_word("2002.", 0, 6000)};
        splice_hole_words(words, std::move(hole), 20000, 28000, false, true);
        check(words.size() == 2 && words[0].text == "Proactive" && words[1].text == "2002.",
              "tail splice deduplicates repeated '2002.' across 1.0s seam");

        // Interior-flagged trailing hole (EOS spike sets is_tail=false) also deduplicates trailing "2002.".
        std::vector<Word> words_int = {make_word("Proactive", 1000, 4000), make_word("2002.", 4000, 8000)};
        std::vector<Word> hole_int = {make_word("2002.", 0, 6000)};
        splice_hole_words(words_int, std::move(hole_int), 20000, 28000, false, false);
        check(words_int.size() == 2 && words_int[0].text == "Proactive" && words_int[1].text == "2002.",
              "interior-flagged trailing hole deduplicates repeated '2002.' across 1.0s seam");
    }
}

} // namespace

int main() try {
    static_assert(sizeof(Coverage) <= 64);
    test_zero_holes_and_silence();
    test_head_and_tail_holes();
    test_four_isolated_holes_selects_top_two_sorted();
    test_frame_cap_and_cap_plus_one();
    test_non_finite_attention_rejected();
    test_attached_word_tail_masking_and_tail_rejection();
    test_splice_seam_period_stripping_and_timestamps();
    std::cout << "coverage-test PASSED\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << "coverage-test FAILED: " << e.what() << "\n";
    return 1;
}
