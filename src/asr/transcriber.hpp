#pragma once
#include "core/stream.hpp"
#include "core/types.hpp"

#include <algorithm>
#include <cstddef>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace dictate {
struct LongAudioPipeline;

// Uncertainty-gated length-normalized micro-beam search settings (width <= 1 disables beam search).
struct BeamConfig {
    int width = 1;
    float margin_tau = 0.5f;
    double length_alpha = 0.8;
};

// A speech model loaded once; 16 kHz mono samples in, one line of text out.
class Transcriber {
    friend struct LongAudioPipeline;

  public:
    struct Timing {
        double frontend_ms, encoder_ms, decoder_ms;
        size_t chunks;
        // Encoder frames that held audio, and the frames of the shape buckets they ran in (the same number for a
        // backend that runs unpadded): bucket_frames - valid_frames frames were padding.
        size_t valid_frames = 0;
        size_t bucket_frames = 0;
        // Exact Aho-Corasick hotword shallow-fusion phrase matches + spoken->canonical replacement hits in this pass.
        size_t hotword_hits = 0;
        // Self-speculative prefix draft verification counts (0 <= draft_accepted <= draft_offered).
        size_t draft_offered = 0;
        size_t draft_accepted = 0;
        // Step-3 transcript-suffix speculative draft counts (0 <= suffix_draft_accepted <= suffix_draft_offered).
        size_t suffix_draft_offered = 0;
        size_t suffix_draft_accepted = 0;
        // Decoder autoregressive token & forward-pass step counts, plus encoder/KV cache reuse hits.
        size_t generated_tokens = 0;
        size_t decoder_steps = 0;
        size_t exact_window_hits = 0;
        size_t cross_kv_reuses = 0;
        size_t l0_prompt_reuses = 0;
        // Uncertainty-gated micro-beam search counters.
        size_t beam_triggered = 0;
        size_t beam_changed = 0;
        // Overlapped wall-clock duration when a heterogeneous backend pipelines ANE and CPU across chunks (0 = serial).
        double elapsed_ms = 0.0;
    };

    struct LoadTiming {
        static constexpr size_t kMaxStageTimingCount = 12;
        char mode[24]{};
        bool e5_warm = false;
        bool head_overlapped = false;
        bool t32_skipped_cold = false;
        double e5_hk_ms = 0.0;
        double rdadvise_ms = 0.0;
        double t112_ms = 0.0;
        double stage_ms[kMaxStageTimingCount]{};
        size_t stage_ms_count = 0;
        double t32_ms = 0.0;
        double head_ms = 0.0;
        double overlap_ms = 0.0;
        double avail_mb = 0.0;
        double footprint_mb = 0.0;
    };

    virtual ~Transcriber() = default;
    // Transcribes clips longer than max_chunk_samples() in pieces cut at the quietest point near the end of each
    // window; the text is the words of words() joined by a space, one line. Where such a cut runs through speech the
    // next piece starts piece_overlap earlier and the words both pieces heard are merged (merge_overlap_words).
    std::string operator()(const std::vector<float> &samples, Language language);
    // The same pieces as words with end timestamps (samples from the start of `samples`) and softmax confidences.
    std::vector<Word> words(const float *samples, size_t n, Language language);
    std::vector<Word> words(const std::vector<float> &samples, Language language);
    // One piece of a recording that the caller cuts into pieces itself, as words() does (transcribe_long): at most
    // chunk_limit() samples. timing() is of this piece alone.
    std::vector<Word> piece_words(const float *samples, size_t n, Language language);
    const Timing &timing() const { return timing_; }
    const LoadTiming &load_timing() const noexcept { return load_timing_; }
    // The most samples of one piece.
    size_t chunk_limit() const { return std::min(max_chunk_samples(), max_piece_samples); }
    // The length of the first piece operator() and words() cut from samples[0, n): all of them up to chunk_limit(),
    // else up to the middle of the quietest 100 ms near the end of that limit. It reads no more than chunk_limit() +
    // piece_lookahead samples, so a caller that streams a recording cuts the same pieces as one that holds it whole
    // as long as it offers that many, or all that are left.
    size_t first_piece(const float *samples, size_t n) const;
    static constexpr size_t piece_lookahead = 2 * sample_rate;
    // How much of a piece cut through speech the next piece hears again: 1 s, so that either side of the seam in its
    // middle lies 500 ms inside one of the two pieces, past the encoder's +-320 ms of convolution context.
    static constexpr size_t piece_overlap = sample_rate;
    // Loads custom vocabulary hotwords and replacement rules from `vocab_path` (empty clears them).
    virtual void set_vocab(const std::string &vocab_path) { (void)vocab_path; }
    // Restricts subword decoding and hesitation rules to the active language set's scripts and orthography.
    virtual void set_active_languages(LanguageMask mask) { (void)mask; }
    // Toggles native decoder disfluency cleanup vs. verbatim mode on models with prompt-controlled modes (Cohere).
    virtual void set_clean_mode(bool clean) { (void)clean; }
    // Configures optional uncertainty-gated length-normalized micro-beam search (width <= 1 keeps greedy decode).
    virtual void set_beam_config(BeamConfig cfg) { (void)cfg; }
    // Releases reusable intermediate scratch buffers while keeping loaded model weights/stages warm and resident.
    // Must only be called when no transcription is in flight.
    virtual void trim_idle_scratch() {}
    // Clears exact-window / prefix inference caches so subsequent benchmark or diagnostic calls execute fresh
    // frontend + encoder + decoder passes while keeping loaded weights and static prompt caches warm.
    virtual void reset_inference_cache() {}
    // Where the encoder runs: "ANE" or "GPU".
    virtual const char *encoder_device() const = 0;
    // True when the loaded backend holds an active small (t32) encoder bucket in memory.
    virtual bool has_t32_bucket() const noexcept { return false; }

  protected:
    struct PlannedPiece {
        size_t at = 0;
        size_t size = 0;
        bool overlaps_next = false; // cut through speech: next piece starts piece_overlap before this one ends
    };

    // Preferred chunk ceiling for operator(); defaults to max_piece_samples (30 s).
    virtual size_t max_chunk_samples() const { return max_piece_samples; }
    // One piece of 1 to max_piece_samples samples; adds its stages to timing_.
    virtual std::string transcribe(const float *samples, size_t n, Language language) = 0;
    // The same as words. The default, for a backend without word timestamps, splits transcribe().
    virtual std::vector<Word> transcribe_words(const float *samples, size_t n, Language language);
    // Called after the caller already confirmed !is_silent(samples, n); backends may skip a duplicate silence scan.
    virtual std::vector<Word> transcribe_words_non_silent(const float *samples, size_t n, Language language) {
        return transcribe_words(samples, n, language);
    }
    struct StreamPieceView {
        const float *samples = nullptr; // valid only during the PullStreamPiece visitor call
        size_t size = 0;
        bool silent = false;
    };
    using StreamPieceVisitor = std::function<void(const StreamPieceView &piece)>;
    using PullStreamPiece = std::function<bool(const StreamPieceVisitor &visit)>;
    using EmitStreamPiece = std::function<void(std::vector<Word> &&words, const Timing &piece_timing, bool silent)>;

    // Causal multi-piece silence & trailing studio-bleed gate: skips silent pieces and quiet ambient tails
    // (< -43.1 dBFS trimmed RMS and > 24 dB below prior speech in the same recording) before per-piece mel scaling.
    static bool is_piece_silent_or_bleed(const float *piece, size_t size, double &running_speech_trimmed);

    // Transcribes pre-planned pieces in order; heterogeneous backends (CohereCoreML) override to overlap piece k+1's
    // pure-ANE encoder stages with piece k's CPU P-core GQA decode when plan.size() >= 2.
    virtual std::vector<std::vector<Word>> transcribe_planned_pieces(const float *samples,
                                                                     const std::vector<PlannedPiece> &plan,
                                                                     Language language);
    // Streams pieces pulled one at a time via pull_piece(visit) (so consumed PCM samples are erased immediately after
    // visit returns) and emits each piece's words + timing in strict FIFO order. Heterogeneous backends override to
    // overlap piece (k + 1)'s pure-ANE encoder chain with piece k's CPU P-core GQA decode in constant memory.
    virtual void transcribe_piece_stream(const PullStreamPiece &pull_piece, Language language,
                                         const EmitStreamPiece &emit_piece);
    Timing timing_{};
    LoadTiming load_timing_{};
};

// Whether the piece samples[0, cut) of samples[0, n) ends inside speech, so that the next piece has to start
// `overlap` samples before `cut`. False for the last piece (cut >= n), for a piece of no more than two overlaps, and
// when `cut` lies inside a contiguous >= 600 ms inter-utterance pause (below speech/room-floor threshold); brief
// <= 300 ms breaths keep overlap for bidirectional sentence context.
bool cut_needs_overlap(const float *samples, size_t n, size_t cut, size_t overlap);

// Gives the words of a piece of `size` samples that have no timestamp one by their share of its characters.
void place_untimed(std::vector<Word> &words, size_t size);

// Canonical piece-word timestamp finalization shared by Transcriber::words() and transcribe_long():
// places untimed/collapsed-prefix words within [0, size], clamps end/start to [0, size] with start <= end,
// and shifts into recording coordinates by `base`.
void finalize_piece_timestamps(std::vector<Word> &words, size_t base, size_t size, VoicedSpan voiced = {});

// Merges what two overlapping pieces heard in the samples [overlap_start, overlap_end) both hold: `tail_a`, the
// words of the earlier piece that end after overlap_start, and `head_b`, the words of the later piece that start
// before overlap_end, all with timestamps in the recording. `tail_a` becomes the merged words. A word both pieces
// heard (an anchor of the longest common subsequence of the two lists; equal by same_word(), midpoints within 640 ms,
// and not two hearings without a common sample that each lie on the side of their own piece's edge) is taken from the piece whose edge is farther away: the earlier piece up to the middle of
// the overlap, the later piece past it, with the higher confidence and margin of the two. Words between anchors
// are kept by the same rule, and beyond it where the other piece heard nothing: words of the earlier piece that end
// before the first word of the later one, words of the later piece that start after the last word of the earlier
// one (a piece that starts inside speech may hear nothing for a while). Start samples never decrease along the
// merged words.
void merge_overlap_words(std::vector<Word> &tail_a, const std::vector<Word> &head_b, size_t overlap_start,
                         size_t overlap_end);

// The seam between a piece cut through speech and the piece after it.
struct Seam {
    std::vector<Word> pending; // the words of the earlier piece that end inside the overlap
    size_t overlap_end = 0;    // where the earlier piece ends; 0: the piece before was cut in silence
    std::string prev_tail_text;
    size_t prev_tail_end = 0;
};

// Strips a synthetic chunk-boundary '.' from `prev` when `next` begins with a Unicode lowercase letter.
void strip_synthetic_period_before_lower(Word &prev, const Word &next) noexcept;

// Passes the words of the piece that ends at `piece_end` (timestamps in the recording) through `seam`: merges the
// pending words of the piece before into them via merge_overlap_words(), then, if this piece is cut through speech
// (`overlaps_next`), holds back its words that end in its last Transcriber::piece_overlap samples. `words` is left
// with the words that are final; a piece without any word leaves the pending words as they are. Returns whether two
// pieces were merged.
bool stitch_piece(Seam &seam, std::vector<Word> &words, size_t piece_end, bool overlaps_next, bool has_model_timestamps = true);
} // namespace dictate
