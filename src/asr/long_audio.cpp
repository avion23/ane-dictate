#include "asr/long_audio.hpp"

#include "core/audio_io.hpp"
#include "core/stream.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>

namespace dictate {
namespace {
constexpr size_t read_block = sample_rate; // 1 s

struct InFlightPiece {
    size_t base = 0;
    size_t size = 0;
    size_t next_base = 0;
    VoicedSpan voiced{};
    bool silent = false;
    bool overlaps_next = false;
};

// Contiguous uninitialized float arena with an O(1) read cursor and lazy remainder compaction.
// Eliminates per-read std::vector::resize zero-fills (64 KiB/read) and per-chunk vector::erase memmoves:
// consuming `step` samples is an O(1) cursor advance (resetting to 0 in O(1) whenever drained), and only
// the minimal post-consume lookahead/overlap remainder is compacted when refilling toward `want`.
class CompactingSampleArena {
    std::unique_ptr<float[]> buf_;
    size_t cap_ = 0;
    size_t head_ = 0;
    size_t tail_ = 0;

  public:
    explicit CompactingSampleArena(size_t capacity)
        : buf_(capacity > 0 ? new float[capacity] : nullptr), cap_(capacity) {}

    const float *data() const noexcept { return buf_.get() + head_; }
    size_t size() const noexcept { return tail_ - head_; }
    bool empty() const noexcept { return head_ == tail_; }

    // Because cap_ == want + read_block and refills run only while size() < want, compacting once when
    // cap_ - tail_ < read_block leaves tail_ == rem < want and guarantees cap_ - tail_ > read_block for the
    // remainder of the chunk refill loop (at most one remainder memmove per chunk).
    float *prepare_write(size_t need) noexcept {
        if (head_ >= tail_) {
            head_ = 0;
            tail_ = 0;
        } else if (head_ > 0 && cap_ - tail_ < need) {
            const size_t rem = tail_ - head_;
            std::memmove(buf_.get(), buf_.get() + head_, rem * sizeof(float));
            head_ = 0;
            tail_ = rem;
        }
        return buf_.get() + tail_;
    }

    void commit_write(size_t n) noexcept { tail_ += n; }

    void consume(size_t step) noexcept {
        head_ += step;
        if (head_ >= tail_) {
            head_ = 0;
            tail_ = 0;
        }
    }
};

} // namespace

struct LongAudioPipeline {
    static LongAudioResult run(Transcriber &transcriber, const SampleSource &source, Language language,
                               const std::function<void(std::vector<Word> &&words, size_t end_sample)> &on_piece) {
        const size_t limit = transcriber.chunk_limit();
        const size_t want = limit + Transcriber::piece_lookahead; // what first_piece() reads at most
        LongAudioResult result;
        CompactingSampleArena held(want + read_block); // held.data()[0] is sample `base` of the recording
        size_t base = 0;
        bool ended = false;
        Seam seam; // the words of a piece cut through speech that wait for the next piece: under a second of them
        std::optional<Word> deferred_tail;
        size_t deferred_tail_base = 0;
        double running_speech_trimmed = 0.0;
        std::array<InFlightPiece, 2> queue{};
        static_assert(std::tuple_size<decltype(queue)>::value == 2, "queue bitmask assumes 2-slot double buffer");
        size_t q_head = 0;
        size_t q_count = 0;

        transcriber.transcribe_piece_stream(
            [&](const Transcriber::StreamPieceVisitor &visit) -> bool {
                while (!ended && held.size() < want) {
                    float *dst = held.prepare_write(read_block);
                    const size_t got = std::min(source(dst, read_block), read_block);
                    // What a decoder hands over is not trusted to be audio: NaN becomes 0, rest clamped to [-1, 1].
                    sanitize_samples_inplace(dst, got);
                    held.commit_write(got);
                    ended = got == 0;
                }
                result.peak_buffered = std::max(result.peak_buffered, held.size());
                if (held.empty())
                    return false;
                const size_t size = transcriber.first_piece(held.data(), held.size());
                // The model turns a piece without speech (or -24+ dB trailing studio bleed) into a hallucinated phrase.
                const bool silent = Transcriber::is_piece_silent_or_bleed(held.data(), size, running_speech_trimmed);
                const bool overlaps_next =
                    !silent && cut_needs_overlap(held.data(), held.size(), size, Transcriber::piece_overlap);
                const size_t step = overlaps_next ? size - Transcriber::piece_overlap : size;
                if (q_count >= queue.size())
                    throw std::logic_error("transcribe_long: in-flight piece queue overflow");
                const VoicedSpan voiced = silent ? VoicedSpan{} : voiced_span(held.data(), size);
                queue[(q_head + q_count) & 1u] =
                    InFlightPiece{base, size, base + step, voiced, silent, overlaps_next};
                ++q_count;
                visit(Transcriber::StreamPieceView{held.data(), size, silent});
                held.consume(step);
                base += step;
                return true;
            },
            language,
            [&](std::vector<Word> &&words, const Transcriber::Timing &timing, bool silent) {
                if (q_count == 0)
                    throw std::logic_error("transcribe_long: piece emitted without matching pull");
                const InFlightPiece meta = queue[q_head];
                q_head = (q_head + 1u) & 1u;
                --q_count;
                bool has_model_ts = false;
                if (silent || meta.silent) {
                    ++result.silent_pieces;
                    words.clear();
                } else {
                    has_model_ts = !words.empty() && words.front().end_sample != 0 && words.back().end_sample != 0;
                    result.frontend_ms += timing.frontend_ms;
                    result.encoder_ms += timing.encoder_ms;
                    result.decoder_ms += timing.decoder_ms;
                    finalize_piece_timestamps(words, meta.base, meta.size, has_model_ts ? meta.voiced : VoicedSpan{});
                }
                if (stitch_piece(seam, words, meta.base + meta.size, meta.overlaps_next, has_model_ts))
                    ++result.overlap_merges;
                if (deferred_tail.has_value()) {
                    if (!words.empty()) {
                        strip_synthetic_period_before_lower(*deferred_tail, words.front());
                        words.insert(words.begin(), std::move(*deferred_tail));
                        deferred_tail.reset();
                    } else if (silent || meta.silent) {
                        std::vector<Word> flush_one;
                        flush_one.push_back(std::move(*deferred_tail));
                        deferred_tail.reset();
                        on_piece(std::move(flush_one), deferred_tail_base);
                    }
                }
                if (!meta.overlaps_next && !words.empty() && has_synthetic_boundary_period(words.back().text)) {
                    deferred_tail = std::move(words.back());
                    deferred_tail_base = meta.next_base;
                    words.pop_back();
                }
                ++result.pieces;
                on_piece(std::move(words), meta.next_base);
            });

        if (deferred_tail.has_value()) {
            std::vector<Word> flush_one;
            flush_one.push_back(std::move(*deferred_tail));
            deferred_tail.reset();
            on_piece(std::move(flush_one), deferred_tail_base);
        }

        if (q_count != 0)
            throw std::logic_error("transcribe_long: unemitted in-flight piece");
        result.samples = base;
        return result;
    }
};

LongAudioResult transcribe_long(Transcriber &transcriber, const SampleSource &source, Language language,
                                const std::function<void(std::vector<Word> &&words, size_t end_sample)> &on_piece) {
    return LongAudioPipeline::run(transcriber, source, language, on_piece);
}
} // namespace dictate
