#pragma once
#include "core/types.hpp"

#include <algorithm>
#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace dictate {
// The words of one piece of a recording. `from` is set by a backend that took up the piece before (resume_at): the
// sample of this piece its words begin at. The words the piece before wrote from there on are not said twice: these
// words take their place. Without it the two pieces heard the shared samples each on its own (merge_overlap_words).
struct PieceWords {
    std::vector<Word> words;
    std::optional<size_t> from;
};

// A speech model loaded once; 16 kHz mono samples in, one line of text out.
class Transcriber {
  public:
    struct Timing {
        double frontend_ms, encoder_ms, decoder_ms;
        size_t chunks;
        // Encoder frames that held audio, and the frames of the shape buckets they ran in (the same number for a
        // backend that runs unpadded): bucket_frames - valid_frames frames were padding.
        size_t valid_frames = 0;
        size_t bucket_frames = 0;
    };

    virtual ~Transcriber() = default;
    // Transcribes clips longer than max_chunk_samples() in pieces cut at the quietest point near the end of each
    // window; the text is the words of words() joined by a space, one line. Where such a cut runs through speech the
    // next piece starts piece_overlap earlier and the words both pieces heard are merged (merge_overlap_words).
    // Parakeet detects the language itself; it uses `language` only to tell hesitation sounds from words ("um", "er"
    // are words in de and nl).
    std::string operator()(const std::vector<float> &samples, Language language);
    // The same pieces as words with end timestamps (samples from the start of `samples`) and softmax confidences.
    std::vector<Word> words(const std::vector<float> &samples, Language language);
    // One piece of a recording that the caller cuts into pieces itself, as words() does (transcribe_long): at most
    // chunk_limit() samples. `resume_at`: the piece shares samples with the piece of the previous call, starting at
    // that sample of it. timing() is of this piece alone.
    PieceWords piece_words(const float *samples, size_t n, Language language, std::optional<size_t> resume_at);
    const Timing &timing() const { return timing_; }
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
    // True when the backend performs punctuation & filler stripping natively in-pass (<|clean|> + <|pnc|>).
    virtual bool has_native_clean_punctuation() const { return false; }
    // Where the encoder runs: "ANE" or "GPU".
    virtual const char *encoder_device() const = 0;

  protected:
    // Preferred chunk ceiling for operator(); defaults to max_piece_samples (30 s).
    virtual size_t max_chunk_samples() const { return max_piece_samples; }
    // One piece of 1 to max_piece_samples samples; adds its stages to timing_.
    virtual std::string transcribe(const float *samples, size_t n, Language language) = 0;
    // The same as words. `resume_at`: the piece starts at that sample of the piece of the previous call (the two
    // share its samples from there on). A backend whose decoder can read on from the words of that piece does so
    // instead of starting an utterance inside speech, and says where (PieceWords::from; see
    // parakeet::decode_greedy). The default, for a backend without word timestamps, splits transcribe().
    virtual PieceWords transcribe_words(const float *samples, size_t n, Language language,
                                        std::optional<size_t> resume_at);
    Timing timing_{};
};

// Whether the piece samples[0, cut) of samples[0, n) ends inside speech, so that the next piece has to start
// `overlap` samples before `cut`. False for the last piece (cut >= n), for a piece of no more than two overlaps, and
// when the audio around the cut is silent: the 100 ms centered at the cut (the window of quietest_point()) are below
// the level of speech (-60 dBFS), or is_silent() holds for the shortest span it judges, those 100 ms widened by
// 25 ms on each side.
bool cut_needs_overlap(const float *samples, size_t n, size_t cut, size_t overlap);

// Gives the words of a piece of `size` samples that have no timestamp one by their share of its characters.
void place_untimed(std::vector<Word> &words, size_t size);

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

// Joins a piece that took up the piece before it (PieceWords::from) to it. `tail_a`: the words of the earlier piece
// that end in the samples both hold, `words_b`: the words of the later one, which begin at `from`; all timestamps
// in the recording, the shared samples ending at `overlap_end`. A model writes a word as soon as it is sure of it,
// up to half a second before it has been said and sooner at the end of a piece than inside one, so the later piece
// can hear the last words before `from` once more. The two are therefore joined by what they wrote: at the first
// word both have (the first anchor of their longest common subsequence; equal by same_word(), midpoints within
// 640 ms), the earlier piece up to it and the later piece, which has heard more of what follows, from it on. With no
// word in common the earlier piece keeps its words that start before `from` and the later piece all of its own.
void join_resumed(std::vector<Word> &tail_a, std::vector<Word> &words_b, size_t from, size_t overlap_end);

// The seam between a piece cut through speech and the piece after it.
struct Seam {
    std::vector<Word> pending; // the words of the earlier piece that end inside the overlap
    size_t overlap_end = 0;    // where the earlier piece ends; 0: the piece before was cut in silence
};

// Passes the words of the piece that ends at `piece_end` (timestamps in the recording) through `seam`: merges the
// pending words of the piece before into them, then, if this piece is cut through speech (`overlaps_next`), holds
// back its words that end in its last Transcriber::piece_overlap samples. `words` is left with the words that are
// final. `from` (a sample of the recording; PieceWords::from) says that this piece took up the piece before there:
// the two are joined by join_resumed(). Without it they are merged by merge_overlap_words(), and a piece without
// any word leaves the pending words as they are. Returns whether two pieces were joined.
bool stitch_piece(Seam &seam, std::vector<Word> &words, size_t piece_end, bool overlaps_next,
                  std::optional<size_t> from = std::nullopt);

// Throws if the backend is not built in or DIR does not hold its model. The Whistle backend has one model and
// ignores `precision`.
std::unique_ptr<Transcriber> make_transcriber(Backend backend, const std::string &model_dir, Precision precision);
} // namespace dictate
