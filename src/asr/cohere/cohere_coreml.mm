#include "asr/coreml_backend.hpp"

#include "ane/safetensors.hpp"
#include "asr/cohere/cohere_coreml_loader.hpp"
#include "asr/cohere/cohere_cpu.hpp"
#include "asr/coreml_runtime.hpp"
#include "core/audio_io.hpp"

#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>
#include <algorithm>
#include <arm_neon.h>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <dispatch/dispatch.h>
#include <exception>
#include <malloc/malloc.h>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace dictate {
namespace detail {

// Transposes planar FP16 `src` [channels][stride] (stride >= valid_t) directly into row-major FP16 `dst`
// [valid_t][channels] in 8x8 NEON register tiles without intermediate FP32 doubling. Returns false iff any read
// element in [0..channels) x [0..valid_t) is NaN or +-Inf; alignment padding columns [valid_t..stride) are untouched.
bool transpose_planar_f16_to_row_f16_checked(const float16_t *src, size_t stride, size_t channels, size_t valid_t,
                                             float16_t *dst) noexcept {
    const size_t c8 = channels & ~size_t(7), t8 = valid_t & ~size_t(7);
    const uint16x8_t exp_mask = vdupq_n_u16(ane_io::f16_exponent_mask);
    uint16x8_t bad = vdupq_n_u16(0);
    const auto non_finite_f16 = [](float16_t v) noexcept -> bool {
        uint16_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        return (bits & ane_io::f16_exponent_mask) == ane_io::f16_exponent_mask;
    };
    const auto finish_row_f16 = [&](float32x4_t a, float32x4_t b, bool high_half, float16_t *out) noexcept {
        const float16x8_t hv = vreinterpretq_f16_f32(
            high_half ? vcombine_f32(vget_high_f32(a), vget_high_f32(b))
                      : vcombine_f32(vget_low_f32(a), vget_low_f32(b)));
        bad = vorrq_u16(bad, vceqq_u16(vandq_u16(vreinterpretq_u16_f16(hv), exp_mask), exp_mask));
        vst1q_f16(out, hv);
    };
    bool scalar_bad = false;
    size_t t = 0;
    for (; t < t8; t += 8) {
        float16_t *d0 = dst + t * channels, *d1 = d0 + channels, *d2 = d1 + channels, *d3 = d2 + channels;
        float16_t *d4 = d3 + channels, *d5 = d4 + channels, *d6 = d5 + channels, *d7 = d6 + channels;
        size_t c = 0;
        for (; c < c8; c += 8) {
            const float16_t *col = src + c * stride + t;
            const float16x8_t h0 = vld1q_f16(col);
            const float16x8_t h1 = vld1q_f16(col + stride);
            const float16x8_t h2 = vld1q_f16(col + 2 * stride);
            const float16x8_t h3 = vld1q_f16(col + 3 * stride);
            const float16x8_t h4 = vld1q_f16(col + 4 * stride);
            const float16x8_t h5 = vld1q_f16(col + 5 * stride);
            const float16x8_t h6 = vld1q_f16(col + 6 * stride);
            const float16x8_t h7 = vld1q_f16(col + 7 * stride);

            const float16x8x2_t p01 = vtrnq_f16(h0, h1);
            const float16x8x2_t p23 = vtrnq_f16(h2, h3);
            const float16x8x2_t p45 = vtrnq_f16(h4, h5);
            const float16x8x2_t p67 = vtrnq_f16(h6, h7);

            const float32x4x2_t q02_a =
                vtrnq_f32(vreinterpretq_f32_f16(p01.val[0]), vreinterpretq_f32_f16(p23.val[0]));
            const float32x4x2_t q02_b =
                vtrnq_f32(vreinterpretq_f32_f16(p01.val[1]), vreinterpretq_f32_f16(p23.val[1]));
            const float32x4x2_t q46_a =
                vtrnq_f32(vreinterpretq_f32_f16(p45.val[0]), vreinterpretq_f32_f16(p67.val[0]));
            const float32x4x2_t q46_b =
                vtrnq_f32(vreinterpretq_f32_f16(p45.val[1]), vreinterpretq_f32_f16(p67.val[1]));

            finish_row_f16(q02_a.val[0], q46_a.val[0], false, d0 + c);
            finish_row_f16(q02_b.val[0], q46_b.val[0], false, d1 + c);
            finish_row_f16(q02_a.val[1], q46_a.val[1], false, d2 + c);
            finish_row_f16(q02_b.val[1], q46_b.val[1], false, d3 + c);
            finish_row_f16(q02_a.val[0], q46_a.val[0], true, d4 + c);
            finish_row_f16(q02_b.val[0], q46_b.val[0], true, d5 + c);
            finish_row_f16(q02_a.val[1], q46_a.val[1], true, d6 + c);
            finish_row_f16(q02_b.val[1], q46_b.val[1], true, d7 + c);
        }
        for (; c < channels; ++c) {
            const float16_t *col = src + c * stride + t;
            for (size_t k = 0; k < 8; ++k) {
                const float16_t v = col[k];
                scalar_bad |= non_finite_f16(v);
                dst[(t + k) * channels + c] = v;
            }
        }
    }
    for (; t < valid_t; ++t) {
        float16_t *row = dst + t * channels;
        for (size_t c = 0; c < channels; ++c) {
            const float16_t v = src[c * stride + t];
            scalar_bad |= non_finite_f16(v);
            row[c] = v;
        }
    }
    return !scalar_bad && vmaxvq_u16(bad) == 0;
}

} // namespace detail

namespace {
using namespace cohere;
using namespace cohere::loader;

void read_planar_f16_output_to_row_f16(MLMultiArray *arr, int channels, int valid_t, int bucket_cap,
                                       ScratchVec<float16_t> &enc_row, const char *tag, const char *feat_name) {
    size_t c_stride = 0, w_stride = 0;
    coreml::validate_planar_f16_strides(arr, tag, feat_name, &c_stride, &w_stride);
    const size_t needed = coreml::planar_f16_min_bytes(channels, valid_t, c_stride, w_stride);
    const size_t reserve_cap = size_t(std::max(valid_t, bucket_cap)) * size_t(channels);
    if (enc_row.capacity() < reserve_cap) {
        enc_row.clear();
        enc_row.reserve(reserve_cap);
    }
    const size_t n_elem = size_t(valid_t) * size_t(channels);
    enc_row.resize(n_elem);
    float16_t *const dst = enc_row.data();

    __block std::string failure;
    [arr getBytesWithHandler:^(const void *bytes, NSInteger size) {
        if (!bytes || size < 0 || size_t(size) < needed) {
            failure = std::string(tag) + ": " + feat_name + " output buffer too small";
            return;
        }
        const auto *src = static_cast<const float16_t *>(bytes);
        bool finite = false;
        if (w_stride == 1) {
            finite =
                detail::transpose_planar_f16_to_row_f16_checked(src, c_stride, size_t(channels), size_t(valid_t), dst);
        } else {
            for (int c = 0; c < channels; ++c) {
                const size_t row = size_t(c) * c_stride;
                for (int t = 0; t < valid_t; ++t)
                    dst[size_t(t) * size_t(channels) + size_t(c)] = src[row + size_t(t) * w_stride];
            }
            finite = ane_io::all_finite_f16(dst, n_elem);
        }
        if (!finite)
            failure = std::string(tag) + ": non-finite CoreML ANE encoder output";
    }];
    if (!failure.empty())
        throw std::runtime_error(failure);
}

class CohereCoreML final : public CohereBackend {
    std::optional<CohereBucketChain> small_;
    CohereBucketChain large_;
    ScratchVec<float16_t> enc_row_;
    ScratchVec<float16_t> enc_row_next_;
    size_t cached_enc_eff_n_ = 0;
    int cached_enc_mel_frames_ = 0;
    int cached_enc_valid_t_ = 0;
    int cached_enc_bucket_cap_ = 0;
    uint64_t cached_planar_epoch_ = 0;

    void invalidate_cached_encode() noexcept {
        cached_enc_eff_n_ = 0;
        cached_enc_mel_frames_ = 0;
        cached_enc_valid_t_ = 0;
        cached_enc_bucket_cap_ = 0;
        cached_planar_epoch_ = 0;
    }

    uint64_t next_enc_epoch() noexcept {
        ++enc_epoch_;
        if (enc_epoch_ == 0)
            ++enc_epoch_;
        return enc_epoch_;
    }

    // Widens row-major FP16 `src_f16` [valid_t][d_enc] (280 KiB max) into the idle `sub_scratch_.planar` FP32 buffer
    // (already sized to [d_enc][valid_t] by subsampling during frontend preparation and unused throughout decode),
    // achieving 0-ULP bit-exact FP16->FP32 handoff with zero extra scratch allocation (-573 KiB peak RSS), and
    // reusing `sub_scratch_.planar` in O(1) when `epoch` matches `cached_planar_epoch_` on exact-window cache hits.
    const float *widen_enc_row_to_planar(const ScratchVec<float16_t> &src_f16, int valid_t, int d_enc,
                                         uint64_t epoch = 0) {
        const size_t n_elem = size_t(valid_t) * size_t(d_enc);
        if (epoch != 0 && cached_planar_epoch_ == epoch && sub_scratch_.planar.size() >= n_elem)
            return sub_scratch_.planar.data();
        if (src_f16.size() < n_elem)
            throw std::logic_error("cohere-coreml: FP16 encoder handoff buffer smaller than valid_t * enc_hidden");
        float *dst_f32 = dsp::reset_buf(sub_scratch_.planar, n_elem);
        ane_io::f16_to_f32(src_f16.data(), dst_f32, n_elem);
        cached_planar_epoch_ = epoch;
        return dst_f32;
    }

    struct PreparedPiece {
        CohereBucketChain *chain = nullptr;
        int valid_t = 0;
        double frontend_ms = 0.0;
        size_t active_samples = 0;
    };

    explicit CohereCoreML(LoadedCohereCoreML &&loaded)
        : CohereBackend(std::move(loaded.head)), small_(std::move(loaded.small)), large_(std::move(loaded.large)) {
        load_timing_ = loaded.load_timing;
    }

    // Runs CPU mel + 8x Conv2D subsampler and packs FP16 IOSurface inputs/masks while no ANE stage or CPU decoder
    // is in flight (preserving ScratchShareGuard zero-RAM arena sharing and avoiding P-core GCD contention).
    PreparedPiece prepare_piece_inputs(const float *samples, size_t n, double *running_speech_trimmed = nullptr,
                                       bool known_non_silent = false, size_t pretrimmed_eff_n = 0,
                                       bool known_trimmed_non_silent = false) {
        const size_t eff_n = pretrimmed_eff_n > 0 ? pretrimmed_eff_n : trim_trailing_zero_pad(samples, n);
        const bool silent = running_speech_trimmed
                                ? is_piece_silent_or_bleed(samples, eff_n, *running_speech_trimmed)
                                : ((known_trimmed_non_silent || (known_non_silent && eff_n == n))
                                       ? false
                                       : is_silent(samples, eff_n));
        if (!samples || eff_n < size_t(2 * hop) || silent)
            return {};
        const auto t0 = Clock::now();
        int mel_frames = 0;
        const auto &mel = mel_.compute(samples, int(n), mel_frames, mel_scratch_);
        if (mel_frames <= 0)
            return {nullptr, 0, ms_since(t0)};
        cached_planar_epoch_ = 0;
        int valid_t = 0;
        const auto &planar_x = sub_.run(mel.data(), mel_frames, sub_scratch_, valid_t, decoder_.mutable_team(lanes_));
        const auto t1 = Clock::now();
        const double fe_ms = ms_between(t0, t1);
        if (valid_t <= 0)
            return {nullptr, 0, fe_ms};
        if (valid_t > bucket_large)
            throw std::runtime_error("cohere-coreml: chunk exceeded encoder_t112 capacity");

        CohereBucketChain &b = (small_ && valid_t <= bucket_small) ? *small_ : large_;
        const int d_enc = b.enc_hidden;
        @autoreleasepool {
            ensure_chain_io(b);
            const int dirty_t = std::max(valid_t, b.last_x_valid_t);
            b.last_x_valid_t = dirty_t;
            coreml::write_planar_f16_input(b.io_bufs[0].array, planar_x.data(), d_enc, valid_t, dirty_t, b.cap, kTag,
                                           "cohere-coreml: subsampler activation overflows FP16");
            b.last_x_valid_t = valid_t;
            if (valid_t != b.last_mask_t) {
                b.last_mask_t = -1;
                if (b.any_attn_mask && b.in_attn.array != nil)
                    coreml::write_f16_mask(b.in_attn.array, float16_t(0.f), float16_t(-1e4f), valid_t, b.cap, kTag,
                                           "attn_mask");
                coreml::write_f16_mask(b.in_valid.array, float16_t(1.f), float16_t(0.f), valid_t, b.cap, kTag,
                                       "valid_mask");
                b.last_mask_t = valid_t;
            }
        }
        return {&b, valid_t, fe_ms, eff_n};
    }

    static double run_prepared_ane_stages(CohereBucketChain &b, int valid_t, ScratchVec<float16_t> &dst_row) {
        const auto t_ane = Clock::now();
        const int d_enc = b.enc_hidden;
        @autoreleasepool {
            MLMultiArray *final_arr = run_cohere_stages(b, "cohere-coreml:");
            read_planar_f16_output_to_row_f16(final_arr, d_enc, valid_t, b.cap, dst_row, kTag, "enc_final");
        }
        return ms_since(t_ane);
    }

    void record_encoder_timing(const PreparedPiece &prep, double enc_ms) noexcept {
        timing_.encoder_ms += enc_ms;
        timing_.valid_frames += size_t(prep.valid_t);
        timing_.bucket_frames += size_t(prep.chain->cap);
    }

    // Overlaps `next` piece's 100%-ANE encoder chain on `group`/`queue` with `decode_curr()` on the caller thread,
    // rethrowing any decoder or ANE exception cleanly after `dispatch_group_wait` and rotating `enc_row_`.
    template <typename DecodeFn>
    double run_overlapped_ane_and_decode(dispatch_group_t group, dispatch_queue_t queue, const PreparedPiece &next,
                                         bool run_curr_dec, DecodeFn &&decode_curr) {
        const bool run_next_ane = (next.chain != nullptr && next.valid_t > 0);
        double next_enc_ms = 0.0;
        std::exception_ptr ane_err;
        std::exception_ptr dec_err;

        if (run_next_ane) {
            const size_t next_cap =
                size_t(std::max(next.valid_t, next.chain->cap)) * size_t(next.chain->enc_hidden);
            if (enc_row_next_.capacity() < next_cap) {
                enc_row_next_.clear();
                enc_row_next_.reserve(next_cap);
            }
            enc_row_next_.resize(size_t(next.valid_t) * size_t(next.chain->enc_hidden));
            CohereBucketChain *const next_chain = next.chain;
            const int next_vt = next.valid_t;
            ScratchVec<float16_t> *const dst_next = &enc_row_next_;
            double *const enc_ms_out = &next_enc_ms;
            std::exception_ptr *const err_out = &ane_err;
            dispatch_group_async(group, queue, ^{
                try {
                    *enc_ms_out = run_prepared_ane_stages(*next_chain, next_vt, *dst_next);
                } catch (...) {
                    *err_out = std::current_exception();
                }
            });
        }

        if (run_curr_dec) {
            try {
                decode_curr();
            } catch (...) {
                dec_err = std::current_exception();
            }
        }

        if (run_next_ane)
            dispatch_group_wait(group, DISPATCH_TIME_FOREVER);

        if (dec_err)
            std::rethrow_exception(dec_err);
        if (ane_err)
            std::rethrow_exception(ane_err);

        if (run_next_ane) {
            record_encoder_timing(next, next_enc_ms);
            std::swap(enc_row_, enc_row_next_);
            (void)next_enc_epoch();
        }
        return next_enc_ms;
    }

  protected:
    int encode_piece(const float *samples, size_t n, const float *&enc_out) override {
        // Lossless exact-window encoder reuse: when a final-stop or settled-tail pass evaluates the identical spoken
        // window (verified bit-for-bit across [0..eff_n) with matching mel frame count), skip mel + subsampler + all 3
        // ANE stages in ~0.001 ms and preserve enc_epoch_ so DecodeSession also skips precompute_cross_kv.
        const size_t eff_n = trim_trailing_zero_pad(samples, n);
        const int mel_frames = int(n / size_t(hop));
        if (samples && eff_n >= size_t(2 * hop) && enc_epoch_ != 0 && cached_enc_valid_t_ > 0 &&
            eff_n == cached_enc_eff_n_ && mel_frames == cached_enc_mel_frames_ &&
            mel_scratch_.prev_len >= int(eff_n) && mel_scratch_.prev_samples.size() >= eff_n &&
            enc_row_.size() >= size_t(cached_enc_valid_t_) * size_t(large_.enc_hidden) &&
            std::memcmp(samples, mel_scratch_.prev_samples.data(), eff_n * sizeof(float)) == 0 &&
            (n == eff_n || !std::signbit(samples[eff_n])) &&
            (size_t(mel_scratch_.prev_len) == eff_n || !std::signbit(mel_scratch_.prev_samples[eff_n]))) {
            mel_scratch_.last_prefix_same = std::min(n, size_t(mel_scratch_.prev_len));
            ++timing_.exact_window_hits;
            timing_.valid_frames += size_t(cached_enc_valid_t_);
            timing_.bucket_frames += size_t(cached_enc_bucket_cap_);
            enc_out = widen_enc_row_to_planar(enc_row_, cached_enc_valid_t_, large_.enc_hidden, enc_epoch_);
            return cached_enc_valid_t_;
        }

        invalidate_cached_encode();
        // CohereBackend::transcribe_words already verified !is_silent(samples, eff_n) and holds ScratchShareGuard.
        const PreparedPiece prep =
            prepare_piece_inputs(samples, n, nullptr, /*known_non_silent=*/false, eff_n, /*known_trimmed_non_silent=*/true);
        timing_.frontend_ms += prep.frontend_ms;
        if (!prep.chain || prep.valid_t <= 0)
            return 0;
        record_encoder_timing(prep, run_prepared_ane_stages(*prep.chain, prep.valid_t, enc_row_));
        const uint64_t ep = next_enc_epoch();
        cached_enc_eff_n_ = eff_n;
        cached_enc_mel_frames_ = mel_frames;
        cached_enc_valid_t_ = prep.valid_t;
        cached_enc_bucket_cap_ = prep.chain->cap;
        enc_out = widen_enc_row_to_planar(enc_row_, prep.valid_t, prep.chain->enc_hidden, ep);
        return prep.valid_t;
    }

    // Heterogeneous double-buffered multi-chunk pipeline: overlaps piece (k + 1)'s 100%-ANE encoder chain with
    // piece k's 8-P-core Matrix8 GQA decoder via structured dispatch_group_t (zero locks/mutexes/semaphores,
    // zero shared cache lines during overlap, bit-identical outputs, and warm P-core DVFS clocks across chunks).
    struct ScopedNextRowRelease {
        ScratchVec<float16_t> &vec;
        ~ScopedNextRowRelease() noexcept { ScratchVec<float16_t>().swap(vec); }
    };

    struct ScopedEncRowBackup {
        ScratchVec<float16_t> &row;
        uint64_t &epoch;
        ScratchVec<float16_t> saved_row;
        uint64_t saved_epoch;
        bool active;

        ScopedEncRowBackup(ScratchVec<float16_t> &row_ref, uint64_t &epoch_ref, bool preserve) noexcept
            : row(row_ref), epoch(epoch_ref), saved_epoch(epoch_ref), active(preserve) {
            if (active)
                std::swap(saved_row, row);
        }
        ScopedEncRowBackup(const ScopedEncRowBackup &) = delete;
        ScopedEncRowBackup &operator=(const ScopedEncRowBackup &) = delete;
        ~ScopedEncRowBackup() noexcept {
            if (active) {
                std::swap(saved_row, row);
                epoch = saved_epoch;
            }
        }
    };

    std::vector<std::vector<Word>> transcribe_planned_pieces(const float *samples,
                                                             const std::vector<PlannedPiece> &plan,
                                                             Language language) override {
        if (plan.size() <= 1)
            return Transcriber::transcribe_planned_pieces(samples, plan, language);

        ScopedNextRowRelease release_next{enc_row_next_};
        invalidate_cached_encode();
        draft_cache_.clear();
        const auto t_pipe0 = Clock::now();
        std::vector<std::vector<Word>> out(plan.size());

        double running_speech_trimmed = 0.0;
        PreparedPiece curr{};
        {
            ScratchShareGuard share(sub_scratch_, dec_scratch_);
            curr = prepare_piece_inputs(samples + plan[0].at, plan[0].size, &running_speech_trimmed);
        }
        timing_.frontend_ms += curr.frontend_ms;
        if (curr.chain && curr.valid_t > 0) {
            record_encoder_timing(curr, run_prepared_ane_stages(*curr.chain, curr.valid_t, enc_row_));
            (void)next_enc_epoch();
        }

        dispatch_group_t group = dispatch_group_create();
        dispatch_queue_t queue = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

        for (size_t k = 0; k < plan.size(); ++k) {
            PreparedPiece next{};
            if (k + 1 < plan.size()) {
                ScratchShareGuard share(sub_scratch_, dec_scratch_);
                next = prepare_piece_inputs(samples + plan[k + 1].at, plan[k + 1].size, &running_speech_trimmed);
                timing_.frontend_ms += next.frontend_ms;
            }
            const bool run_curr_dec = (curr.chain != nullptr && curr.valid_t > 0);
            const size_t curr_at = plan[k].at;
            const size_t curr_sz = plan[k].size;
            const int curr_vt = curr.valid_t;
            (void)run_overlapped_ane_and_decode(group, queue, next, run_curr_dec, [&] {
                const float *enc_f32 =
                    widen_enc_row_to_planar(enc_row_, curr_vt, curr.chain->enc_hidden, enc_epoch_);
                out[k] = decode_encoded_piece(enc_f32, curr_vt, curr_sz, language, nullptr, 0,
                                              curr.active_samples, enc_epoch_);
            });
            if (run_curr_dec && has_uncovered_voiced_hole(samples + curr_at, curr_sz, curr_vt)) {
                ScopedEncRowBackup backup(enc_row_, enc_epoch_, next.chain != nullptr && next.valid_t > 0);
                if (recover_uncovered_speech(samples + curr_at, curr_sz, curr_sz, curr_vt, language, out[k]))
                    invalidate_cached_encode();
            }
            curr = next;
        }

        timing_.elapsed_ms += ms_since(t_pipe0);
        return out;
    }

    // Constant-memory heterogeneous streaming pipeline for transcribe_long(): prepares piece (k + 1)'s mel/subsampler
    // FP16 IOSurface inputs inside pull_piece's visitor (before transcribe_long erases piece (k + 1)'s raw PCM), then
    // overlaps piece (k + 1)'s 100%-ANE encoder stages with piece k's 8-P-core Matrix8 GQA decode in O(1) memory.
    void transcribe_piece_stream(const PullStreamPiece &pull_piece, Language language,
                                 const EmitStreamPiece &emit_piece) override {
        struct ActiveStreamPiece {
            PreparedPiece prep{};
            size_t size = 0;
            double encoder_ms = 0.0;
            int pcm_slot = 0;
        };

        ScopedNextRowRelease release_next{enc_row_next_};
        invalidate_cached_encode();
        timing_ = {};
        draft_cache_.clear();
        const auto t_pipe0 = Clock::now();
        std::optional<ActiveStreamPiece> curr;
        std::array<std::vector<float>, 2> stream_pcm;
        int next_pcm_slot = 0;
        dispatch_group_t group = dispatch_group_create();
        dispatch_queue_t queue = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

        const auto run_stream_coverage_recovery = [&](const ActiveStreamPiece &act, std::vector<Word> &words,
                                                      bool preserve_next_enc) {
            const auto &pcm = stream_pcm[size_t(act.pcm_slot)];
            if (pcm.empty() || !has_uncovered_voiced_hole(pcm.data(), act.size, act.prep.valid_t))
                return;
            ScopedEncRowBackup backup(enc_row_, enc_epoch_, preserve_next_enc);
            if (recover_uncovered_speech(pcm.data(), pcm.size(), act.size, act.prep.valid_t, language, words))
                invalidate_cached_encode();
        };

        const auto decode_active = [&](const ActiveStreamPiece &act, Timing &tm) -> std::vector<Word> {
            const Timing before = timing_;
            const float *enc_f32 =
                widen_enc_row_to_planar(enc_row_, act.prep.valid_t, act.prep.chain->enc_hidden, enc_epoch_);
            std::vector<Word> words = decode_encoded_piece(enc_f32, act.prep.valid_t, act.size, language,
                                                           nullptr, 0, act.prep.active_samples, enc_epoch_);
            tm = {};
            tm.frontend_ms = act.prep.frontend_ms;
            tm.encoder_ms = act.encoder_ms;
            tm.decoder_ms = timing_.decoder_ms - before.decoder_ms;
            tm.chunks = 1;
            tm.valid_frames = act.prep.valid_t > 0 ? size_t(act.prep.valid_t) : 0;
            tm.bucket_frames = (act.prep.chain && act.prep.valid_t > 0) ? size_t(act.prep.chain->cap) : 0;
            tm.hotword_hits = timing_.hotword_hits - before.hotword_hits;
            tm.draft_offered = timing_.draft_offered - before.draft_offered;
            tm.draft_accepted = timing_.draft_accepted - before.draft_accepted;
            tm.generated_tokens = timing_.generated_tokens - before.generated_tokens;
            tm.decoder_steps = timing_.decoder_steps - before.decoder_steps;
            tm.cross_kv_reuses = timing_.cross_kv_reuses - before.cross_kv_reuses;
            tm.l0_prompt_reuses = timing_.l0_prompt_reuses - before.l0_prompt_reuses;
            return words;
        };
        const auto flush_curr = [&]() {
            if (!curr.has_value())
                return;
            Timing tm{};
            std::vector<Word> words = decode_active(*curr, tm);
            run_stream_coverage_recovery(*curr, words, /*preserve_next_enc=*/false);
            ++timing_.chunks;
            curr.reset();
            emit_piece(std::move(words), tm, false);
        };

        for (;;) {
            bool pulled_silent = false;
            size_t pulled_size = 0;
            PreparedPiece pulled_prep{};
            const int pulled_slot = next_pcm_slot;
            const bool has_next = pull_piece([&](const StreamPieceView &piece) {
                if (piece.size > chunk_limit())
                    throw std::invalid_argument("a piece is longer than the model's chunk limit");
                pulled_silent = piece.silent;
                pulled_size = piece.size;
                if (!pulled_silent && piece.size >= sample_rate / 100) {
                    stream_pcm[size_t(pulled_slot)].assign(piece.samples, piece.samples + piece.size);
                    ScratchShareGuard share(sub_scratch_, dec_scratch_);
                    pulled_prep = prepare_piece_inputs(piece.samples, piece.size, nullptr, /*known_non_silent=*/true);
                } else {
                    stream_pcm[size_t(pulled_slot)].clear();
                }
            });

            if (!has_next) {
                flush_curr();
                break;
            }
            if (pulled_silent) {
                flush_curr();
                emit_piece({}, Timing{}, true);
                continue;
            }

            timing_.frontend_ms += pulled_prep.frontend_ms;
            const bool next_has_ane = (pulled_prep.chain != nullptr && pulled_prep.valid_t > 0);
            if (!next_has_ane) {
                flush_curr();
                ++timing_.chunks;
                Timing short_tm{};
                short_tm.frontend_ms = pulled_prep.frontend_ms;
                short_tm.chunks = 1;
                emit_piece({}, short_tm, false);
                continue;
            }

            next_pcm_slot = pulled_slot ^ 1;
            if (!curr.has_value()) {
                const double enc_ms = run_prepared_ane_stages(*pulled_prep.chain, pulled_prep.valid_t, enc_row_);
                record_encoder_timing(pulled_prep, enc_ms);
                (void)next_enc_epoch();
                curr = ActiveStreamPiece{pulled_prep, pulled_size, enc_ms, pulled_slot};
                continue;
            }

            std::vector<Word> curr_words;
            Timing curr_tm{};
            const ActiveStreamPiece finished_curr = *curr;
            const double next_enc_ms = run_overlapped_ane_and_decode(
                group, queue, pulled_prep, /*run_curr_dec=*/true,
                [&] { curr_words = decode_active(finished_curr, curr_tm); });
            run_stream_coverage_recovery(finished_curr, curr_words, /*preserve_next_enc=*/true);

            ++timing_.chunks;
            curr = ActiveStreamPiece{pulled_prep, pulled_size, next_enc_ms, pulled_slot};
            emit_piece(std::move(curr_words), curr_tm, false);
        }

        timing_.elapsed_ms = ms_since(t_pipe0);
    }

  public:
    CohereCoreML(const std::string &model_dir, Precision precision, CoreMLBuckets buckets,
                 const BundleInfo *bundle_info = nullptr, CoreMLLoadProgressFn on_progress = nullptr,
                 void *progress_ctx = nullptr)
        : CohereCoreML(load_cohere_coreml(model_dir, precision, buckets, bundle_info, on_progress, progress_ctx)) {}

    const char *encoder_device() const override { return "ANE (CoreML)"; }
    bool has_t32_bucket() const noexcept override { return small_.has_value(); }

    void trim_idle_scratch() override {
        invalidate_cached_encode();
        CohereBackend::trim_idle_scratch();
        ScratchVec<float16_t>().swap(enc_row_);
        ScratchVec<float16_t>().swap(enc_row_next_);
        @autoreleasepool {
            if (small_)
                release_chain_io(*small_);
            release_chain_io(large_);
        }
        malloc_zone_pressure_relief(nullptr, 0);
    }

    void reset_inference_cache() override {
        invalidate_cached_encode();
        mel_scratch_.prev_len = 0;
        mel_scratch_.last_prefix_same = 0;
    }
};

} // namespace

std::unique_ptr<Transcriber> make_transcriber(Backend backend, const std::string &model_dir, Precision precision) {
    if (backend != Backend::cohere_coreml)
        throw std::invalid_argument("unknown backend");
    return make_coreml_transcriber(model_dir, precision);
}

std::unique_ptr<Transcriber> make_coreml_transcriber(const std::string &model_dir, Precision precision,
                                                     CoreMLBuckets buckets, const BundleInfo *bundle_info,
                                                     CoreMLLoadProgressFn on_progress, void *progress_ctx) {
    return std::make_unique<CohereCoreML>(model_dir, precision, buckets, bundle_info, on_progress, progress_ctx);
}

} // namespace dictate
