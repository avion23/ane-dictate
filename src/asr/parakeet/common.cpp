#include "asr/parakeet/common.hpp"

#include <cstdint>
#include <cstring>
#include <utility>

namespace dictate::parakeet {
namespace {
// The encoder outputs the block transpose serves: whole 4-lane blocks, so its scalar channel tail never runs for them.
static_assert(joint_dim > 0 && joint_dim % 4 == 0 && d_model % 4 == 0, "encoder widths must be multiples of 4");
static_assert(ParakeetBackend::tail_frames > 0, "the tail beam needs at least one frame");

constexpr uint32_t exponent_mask = 0x7F800000u; // IEEE-754 binary32: all ones for NaN and +-Inf only

inline float32x4_t load4(const float *p) { return vld1q_f32(p); }
inline float32x4_t load4(const float16_t *p) { return vcvt_f32_f16(vld1_f16(p)); }

inline bool non_finite(float v) {
    uint32_t bits;
    std::memcpy(&bits, &v, sizeof bits);
    return (bits & exponent_mask) == exponent_mask;
}

template <class T>
bool transpose_planar_checked(const T *src, size_t stride, size_t channels, size_t valid_t, float *dst) {
    const size_t c4 = channels & ~size_t(3), t4 = valid_t & ~size_t(3);
    const uint32x4_t mask = vdupq_n_u32(exponent_mask);
    uint32x4_t bad = vdupq_n_u32(0);
    bool scalar_bad = false;
    for (size_t t = 0; t < t4; t += 4) {
        float *d0 = dst + t * channels, *d1 = d0 + channels, *d2 = d1 + channels, *d3 = d2 + channels;
        const T *col = src + t;
        size_t c = 0;
        for (; c < c4; c += 4, col += 4 * stride) {
            const float32x4_t r0 = load4(col), r1 = load4(col + stride), r2 = load4(col + 2 * stride),
                              r3 = load4(col + 3 * stride);
            const auto exponent_set = [&](float32x4_t v) {
                return vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v), mask), mask);
            };
            bad = vorrq_u32(vorrq_u32(bad, vorrq_u32(exponent_set(r0), exponent_set(r1))),
                            vorrq_u32(exponent_set(r2), exponent_set(r3)));
            const float32x4x2_t a = vtrnq_f32(r0, r1), b = vtrnq_f32(r2, r3);
            vst1q_f32(d0 + c, vcombine_f32(vget_low_f32(a.val[0]), vget_low_f32(b.val[0])));
            vst1q_f32(d1 + c, vcombine_f32(vget_low_f32(a.val[1]), vget_low_f32(b.val[1])));
            vst1q_f32(d2 + c, vcombine_f32(vget_high_f32(a.val[0]), vget_high_f32(b.val[0])));
            vst1q_f32(d3 + c, vcombine_f32(vget_high_f32(a.val[1]), vget_high_f32(b.val[1])));
        }
        for (; c < channels; ++c, col += stride)
            for (size_t k = 0; k < 4; ++k) {
                const float v = float(col[k]);
                scalar_bad |= non_finite(v);
                dst[(t + k) * channels + c] = v;
            }
    }
    for (size_t t = t4; t < valid_t; ++t) {
        float *row = dst + t * channels;
        for (size_t c = 0; c < channels; ++c) {
            const float v = float(src[c * stride + t]);
            scalar_bad |= non_finite(v);
            row[c] = v;
        }
    }
    return !scalar_bad && vmaxvq_u32(bad) == 0;
}
} // namespace

bool transpose_planar_f16_to_row_checked(const float16_t *src, size_t src_stride, size_t channels, size_t valid_t,
                                         float *dst) {
    return transpose_planar_checked(src, src_stride, channels, valid_t, dst);
}

bool transpose_planar_f32_to_row_checked(const float *src, size_t src_stride, size_t channels, size_t valid_t,
                                         float *dst) {
    return transpose_planar_checked(src, src_stride, channels, valid_t, dst);
}

CpuHead load_cpu_head(const std::string &path) {
    SafetensorsFile st(path);
    const bool has_encoder = st.contains("encoder.layers.0.norm_feed_forward1.weight") || st.contains("joint.enc.weight");
    CpuHead head{load_subsampling(st), load_tdt_decoder(st)};
    if (!has_encoder)
        st.check_consumed();
    return head;
}

ParakeetBackend::ParakeetBackend(TdtDecoder decoder, std::vector<std::string> pieces)
    : decoder_(std::move(decoder)), pieces_(std::move(pieces)), lanes_(simd::perf_lanes()) {}

template <class Decode> auto ParakeetBackend::decode_piece(const float *samples, size_t n, Decode &&decode) {
    const float *enc = nullptr;
    const int valid_t = encode_piece(samples, n, enc);
    if (valid_t <= 0)
        return decltype(decode(enc, valid_t)){};
    const auto start = Clock::now();
    auto result = decode(enc, valid_t);
    timing_.decoder_ms += ms_since(start);
    return result;
}

std::vector<Word> ParakeetBackend::transcribe_words(const float *samples, size_t n, Language) {
    return decode_piece(samples, n, [this](const float *enc, int valid_t) {
        return detokenize_words(pieces_, decode_greedy(decoder_, enc, valid_t, lanes_));
    });
}

WordsWithAlternatives ParakeetBackend::transcribe_alternatives(const float *samples, size_t n, Language) {
    return decode_piece(samples, n, [this](const float *enc, int valid_t) {
        return detokenize_with_alternatives(pieces_,
                                            decode_with_alternatives(decoder_, enc, valid_t, lanes_, tail_frames));
    });
}

std::string ParakeetBackend::transcribe(const float *samples, size_t n, Language language) {
    return join_words(transcribe_words(samples, n, language));
}

} // namespace dictate::parakeet
