#include "asr/cohere/cohere_internal.hpp"

#include <algorithm>
#include <arm_neon.h>
#include <cmath>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace dictate::cohere {
using namespace dictate::cohere_detail;
namespace {

// --- Weight Accounting & CPU Head Loader Helpers ---

void verify_nonneg_finite_f16(const float16_t *sc_ptr, size_t total_sc, const std::string &what) {
    // Fused IEEE-754 binary16 finite + non-negative check: accepts +0.0..65504 (< 0x7C00) and -0.0 (0x8000).
    const uint16x8_t exp_lim_f16 = vdupq_n_u16(0x7C00u);
    const uint16x8_t neg_zero_f16 = vdupq_n_u16(0x8000u);
    uint16x8_t all_ok = vdupq_n_u16(0xFFFFu);
    size_t i = 0;
    for (; i + 8 <= total_sc; i += 8) {
        const uint16x8_t v = vreinterpretq_u16_f16(vld1q_f16(sc_ptr + i));
        all_ok = vandq_u16(all_ok, vorrq_u16(vcltq_u16(v, exp_lim_f16), vceqq_u16(v, neg_zero_f16)));
    }
    bool ok = (vminvq_u16(all_ok) == 0xFFFFu);
    for (; ok && i < total_sc; ++i) {
        uint16_t bits = 0;
        std::memcpy(&bits, sc_ptr + i, sizeof(bits));
        if (!(bits < 0x7C00u || bits == 0x8000u))
            ok = false;
    }
    if (!ok)
        throw std::runtime_error(what);
}

void verify_finite_f16(const float16_t *ptr, size_t n, const std::string &what) {
    // Signed IEEE-754 binary16 finiteness check: rejects NaN and +/-Inf ((bits & 0x7C00) == 0x7C00).
    const uint16x8_t exp_mask = vdupq_n_u16(0x7C00u);
    uint16x8_t all_ok = vdupq_n_u16(0xFFFFu);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const uint16x8_t v = vreinterpretq_u16_f16(vld1q_f16(ptr + i));
        all_ok = vandq_u16(all_ok, vcltq_u16(vandq_u16(v, exp_mask), exp_mask));
    }
    bool ok = (vminvq_u16(all_ok) == 0xFFFFu);
    for (; ok && i < n; ++i) {
        uint16_t bits = 0;
        std::memcpy(&bits, ptr + i, sizeof(bits));
        if ((bits & 0x7C00u) == 0x7C00u)
            ok = false;
    }
    if (!ok)
        throw std::runtime_error(what);
}

template <typename Matrix8BytesFn, typename Matrix4BytesFn, typename Matrix1BytesFn>
size_t sum_decoder_matrix_bytes(const CohereDecoder &dec, Matrix8BytesFn &&fn8, Matrix4BytesFn &&fn4,
                                Matrix1BytesFn &&fn1) {
    const auto add_lin = [&](const CohereLinear &lin) -> size_t {
        switch (lin.kind) {
        case CohereLinear::Kind::i8:
            return fn8(lin.m8);
        case CohereLinear::Kind::q4:
            return fn4(lin.m4);
        case CohereLinear::Kind::w1:
            return fn1(lin.m1);
        }
    };
    size_t total = fn8(dec.lm_head);
    for (const auto &ly : dec.layers) {
        total += add_lin(ly.self_qkv) + add_lin(ly.self_o);
        total += add_lin(ly.cross_q) + add_lin(ly.cross_kv) + add_lin(ly.cross_o);
        total += add_lin(ly.ffn_gu) + add_lin(ly.ffn_down);
    }
    return total;
}

size_t unquantized_weight_bytes(const CohereDecoder &dec) noexcept {
    size_t total = dec.special_embeds.ids.size() * sizeof(uint16_t) + dec.special_embeds.vecs.size() * sizeof(float);
    total += (dec.final_norm.size() + dec.rope_inv_freq.size() + dec.rope_cos.size() + dec.rope_sin.size()) *
             sizeof(float);
    for (const auto &ly : dec.layers) {
        total += (ly.self_norm.size() + ly.self_qn.size() + ly.self_kn.size() + ly.cross_norm.size() +
                  ly.cross_qn.size() + ly.cross_kn.size() + ly.ffn_norm.size()) *
                 sizeof(float);
    }
    return total;
}

CohereSubsampling load_subsampling_weights(ane_io::SafetensorsFile &st, const std::shared_ptr<const MappedFile> &mapped,
                                           int enc_hidden) {
    CohereSubsampling sub{};
    sub.enc_hidden = enc_hidden;
    sub.stem_lanes = std::min<size_t>(simd::perf_lanes(), dsp::max_stem_lanes);
    {
        const auto w0 = st.take_f32("sub.conv0.w", {sub_channels, 1, 3, 3});
        const auto b0 = st.take_f32("sub.conv0.b", {sub_channels});
        sub.c0_wb.resize(size_t(sub_channels) * size_t(dsp::conv0_taps));
        dsp::pack_conv0_weights(w0.data(), b0.data(), sub_channels, sub.c0_wb.data());
    }
    sub.dw1_w = st.take_f32("sub.dw1.w", {sub_channels, 1, 3, 3});
    sub.dw1_b = st.take_f32("sub.dw1.b", {sub_channels});
    sub.pw1_w = st.take_f32("sub.pw1.w", {sub_channels, sub_channels});
    sub.pw1_b = st.take_f32("sub.pw1.b", {sub_channels});
    sub.dw2_w = st.take_f32("sub.dw2.w", {sub_channels, 1, 3, 3});
    sub.dw2_b = st.take_f32("sub.dw2.b", {sub_channels});
    sub.pw2_w = st.take_f32("sub.pw2.w", {sub_channels, sub_channels});
    sub.pw2_b = st.take_f32("sub.pw2.b", {sub_channels});
    if (st.dtype_of("sub.out.w") == "F16") {
        sub.out_w_f16_ptr = st.take_f16_view("sub.out.w", {enc_hidden, feat_dim}, sub.out_w_f16);
        if (sub.out_w_f16_ptr != nullptr)
            sub.mapped_file = mapped;
    } else {
        sub.out_w = st.take_f32("sub.out.w", {enc_hidden, feat_dim});
    }
    sub.out_b = st.take_f32("sub.out.b", {enc_hidden});
    return sub;
}

void sincos_d(double angle, double &out_sin, double &out_cos) noexcept {
#if defined(__APPLE__)
    ::__sincos(angle, &out_sin, &out_cos);
#else
    out_sin = std::sin(angle);
    out_cos = std::cos(angle);
#endif
}

// Block-64 re-anchored FP64 complex-rotation recurrence: reduces 32,768 scalar trig calls (512 x 64) to 576 while
// keeping FP64 drift < 7e-15 (bit-identical float32 output in < 40 microseconds).
void precompute_rope_tables(CohereDecoder &dec, int hd, int max_length, float rope_theta) {
    const int half_hd = hd / 2;
    dec.rope_inv_freq.resize(size_t(half_hd));
    std::vector<double> inv_w(static_cast<size_t>(half_hd));
    std::vector<double> step_cos(static_cast<size_t>(half_hd));
    std::vector<double> step_sin(static_cast<size_t>(half_hd));
    std::vector<double> cur_cos(static_cast<size_t>(half_hd));
    std::vector<double> cur_sin(static_cast<size_t>(half_hd));
    for (int j = 0; j < half_hd; ++j) {
        const double w = 1.0 / std::pow(double(rope_theta), double(2 * j) / double(hd));
        inv_w[size_t(j)] = w;
        dec.rope_inv_freq[size_t(j)] = float(w);
        sincos_d(w, step_sin[size_t(j)], step_cos[size_t(j)]);
    }
    const int max_len = std::max(1, max_length);
    dec.rope_cos.resize(size_t(max_len) * size_t(half_hd));
    dec.rope_sin.resize(size_t(max_len) * size_t(half_hd));
    constexpr int kReanchorStride = 64;
    for (int p = 0; p < max_len; ++p) {
        float *c_row = dec.rope_cos.data() + size_t(p) * size_t(half_hd);
        float *s_row = dec.rope_sin.data() + size_t(p) * size_t(half_hd);
        if ((p % kReanchorStride) == 0) {
            for (int j = 0; j < half_hd; ++j) {
                sincos_d(double(p) * inv_w[size_t(j)], cur_sin[size_t(j)], cur_cos[size_t(j)]);
                c_row[j] = float(cur_cos[size_t(j)]);
                s_row[j] = float(cur_sin[size_t(j)]);
            }
        } else {
            for (int j = 0; j < half_hd; ++j) {
                const double c = cur_cos[size_t(j)], s = cur_sin[size_t(j)];
                const double dc = step_cos[size_t(j)], ds = step_sin[size_t(j)];
                const double nc = c * dc - s * ds;
                const double ns = s * dc + c * ds;
                cur_cos[size_t(j)] = nc;
                cur_sin[size_t(j)] = ns;
                c_row[j] = float(nc);
                s_row[j] = float(ns);
            }
        }
    }
}

CohereDecoder load_decoder_weights(ane_io::SafetensorsFile &st, const std::shared_ptr<const MappedFile> &mapped,
                                   CohereVocab &&vocab) {
    const int d_dec = vocab.dec_hidden, d_enc = vocab.enc_hidden;
    const int qh = vocab.dec_q_heads, kvh = vocab.dec_kv_heads, hd = vocab.dec_head_dim;
    const int ffn = vocab.dec_ffn, n_voc = vocab.dec_vocab;

    CohereDecoder dec{};
    const bool is_v2 = st.contains("dec.lm_head.q");
    if (is_v2)
        dec.mapped_file = mapped;

    const auto take_matrix8 = [&](const std::string &base, int rows, int cols) -> CohereMatrix8 {
        if (rows <= 0 || cols <= 0 || cols % 16 != 0)
            throw std::runtime_error("cohere: invalid Matrix8 shape for " + base);
        if (is_v2) {
            CohereMatrix8 m{};
            m.rows = size_t(rows);
            m.cols = size_t(cols);
            m.w_ptr = st.take_i8_view(base + ".q", {rows, cols});
            m.scale_ptr = st.take_f32_scale_view(base + ".scale", {rows}, m.scale);
            return m;
        }
        const auto w = st.take_f32(base + ".w", {rows, cols});
        return CohereMatrix8(simd::quantize_matrix(w.data(), nullptr, size_t(rows), size_t(cols)));
    };

    const auto take_linear = [&](const std::string &base, int rows, int cols) -> CohereLinear {
        if (st.contains(base + ".w1")) {
            if (rows <= 0 || cols <= 0 || cols % int(simd::w1_block_size) != 0)
                throw std::runtime_error("cohere: invalid Matrix1 shape for " + base);
            CohereMatrix1 m{};
            m.rows = size_t(rows);
            m.cols = size_t(cols);
            const int n_tiles = (rows + int(simd::w1_row_tile) - 1) / int(simd::w1_row_tile);
            const int n_blk = cols / int(simd::w1_block_size);
            m.w_ptr = st.take_u8_view(base + ".w1", {n_tiles, n_blk * int(simd::w1_tile_bytes)});
            m.scale_ptr = st.take_f16_view(base + ".s1", {rows, n_blk}, m.scale);
            m.mean_ptr = st.take_f16_view(base + ".b1", {rows, n_blk}, m.mean);
            m.col_gain_ptr = st.take_f16_view(base + ".g1", {cols}, m.col_gain);
            verify_nonneg_finite_f16(m.scales(), size_t(rows) * size_t(n_blk),
                                     "cohere: invalid Matrix1 scale in " + base);
            verify_nonneg_finite_f16(m.col_gains(), size_t(cols), "cohere: invalid Matrix1 col_gain in " + base);
            verify_finite_f16(m.means(), size_t(rows) * size_t(n_blk), "cohere: non-finite Matrix1 mean in " + base);
            return CohereLinear(std::move(m));
        }
        if (st.contains(base + ".q4")) {
            if (rows <= 0 || cols <= 0 || cols % int(simd::q4_block_size) != 0)
                throw std::runtime_error("cohere: invalid Matrix4 shape for " + base);
            CohereMatrix4 m{};
            m.rows = size_t(rows);
            m.cols = size_t(cols);
            m.w_ptr = st.take_u8_view(base + ".q4", {rows, cols / 2});
            const int n_blk = cols / int(simd::q4_block_size);
            m.scale_ptr = st.take_f16_view(base + ".s4", {rows, n_blk}, m.scale);
            verify_nonneg_finite_f16(m.scales(), size_t(rows) * size_t(n_blk),
                                     "cohere: invalid Matrix4 scale in " + base);
            return CohereLinear(std::move(m));
        }
        return CohereLinear(take_matrix8(base, rows, cols));
    };

    if (is_v2) {
        dec.lm_head = take_matrix8("dec.lm_head", n_voc, d_dec);
        const auto &id_shape = st.shape_of("dec.embed_special.ids");
        if (id_shape.size() != 1 || id_shape[0] <= 0 || id_shape[0] > 256)
            throw std::runtime_error("cohere: invalid dec.embed_special.ids shape");
        const int64_t n_spec = id_shape[0];
        dec.special_embeds.ids = st.take_u16("dec.embed_special.ids", {n_spec});
        dec.special_embeds.vecs = st.take_f32("dec.embed_special.vecs", {n_spec, d_dec});
        for (size_t i = 0; i < dec.special_embeds.ids.size(); ++i) {
            if (int(dec.special_embeds.ids[i]) >= n_voc)
                throw std::runtime_error("cohere: special embed token id out of range");
            if (i > 0 && dec.special_embeds.ids[i] <= dec.special_embeds.ids[i - 1])
                throw std::runtime_error("cohere: dec.embed_special.ids must be strictly sorted");
        }
    } else {
        const auto emb_f32 = st.take_f32("dec.embed", {n_voc, d_dec});
        dec.lm_head = CohereMatrix8(simd::quantize_matrix(emb_f32.data(), nullptr, size_t(n_voc), size_t(d_dec)));
        std::vector<uint16_t> sp_ids;
        sp_ids.reserve(vocab.control_ids.size());
        for (const auto &[tok, tid] : vocab.control_ids) {
            (void)tok;
            if (tid >= 0 && tid < n_voc)
                sp_ids.push_back(static_cast<uint16_t>(tid));
        }
        std::sort(sp_ids.begin(), sp_ids.end());
        sp_ids.erase(std::unique(sp_ids.begin(), sp_ids.end()), sp_ids.end());
        dec.special_embeds.ids = std::move(sp_ids);
        dec.special_embeds.vecs.resize(dec.special_embeds.ids.size() * size_t(d_dec));
        for (size_t i = 0; i < dec.special_embeds.ids.size(); ++i) {
            const size_t tid = dec.special_embeds.ids[i];
            std::copy_n(emb_f32.data() + tid * size_t(d_dec), size_t(d_dec),
                        dec.special_embeds.vecs.data() + i * size_t(d_dec));
        }
    }
    dec.final_norm = st.take_f32("dec.final_norm", {d_dec});

    dec.layers.resize(size_t(vocab.dec_layers));
    for (int l = 0; l < vocab.dec_layers; ++l) {
        const std::string p = "dec." + std::to_string(l) + ".";
        auto &ly = dec.layers[size_t(l)];

        ly.self_norm = st.take_f32(p + "self_norm", {d_dec});
        ly.self_qkv = take_linear(p + "self.qkv", (qh + 2 * kvh) * hd, d_dec);
        ly.self_o = take_linear(p + "self.o", d_dec, qh * hd);
        ly.self_qn = st.take_f32(p + "self.qn", {hd});
        ly.self_kn = st.take_f32(p + "self.kn", {hd});

        ly.cross_norm = st.take_f32(p + "cross_norm", {d_dec});
        ly.cross_q = take_linear(p + "cross.q", qh * hd, d_dec);
        ly.cross_kv = take_linear(p + "cross.kv", 2 * qh * hd, d_enc);
        ly.cross_o = take_linear(p + "cross.o", d_dec, qh * hd);
        ly.cross_qn = st.take_f32(p + "cross.qn", {hd});
        ly.cross_kn = st.take_f32(p + "cross.kn", {hd});

        ly.ffn_norm = st.take_f32(p + "ffn_norm", {d_dec});
        ly.ffn_gu = take_linear(p + "ffn.gu", 2 * ffn, d_dec);
        ly.ffn_down = take_linear(p + "ffn.down", d_dec, ffn);
    }

    precompute_rope_tables(dec, hd, vocab.max_length, vocab.rope_theta);
    dec.vocab = std::move(vocab);
    return dec;
}


} // namespace

size_t CohereDecoder::quantized_weight_bytes() const {
    return sum_decoder_matrix_bytes(
        *this,
        [](const CohereMatrix8 &m) -> size_t {
            return (m.weights() ? m.rows * m.cols * sizeof(int8_t) : 0) + (m.scales() ? m.rows * sizeof(float) : 0);
        },
        [](const CohereMatrix4 &m) -> size_t {
            const size_t n_blk = m.cols / simd::q4_block_size;
            return (m.weights() ? m.rows * (m.cols >> 1) * sizeof(uint8_t) : 0) +
                   (m.scales() ? m.rows * n_blk * sizeof(float16_t) : 0);
        },
        [](const CohereMatrix1 &m) -> size_t {
            const size_t n_blk = m.cols / simd::w1_block_size;
            return (m.weights() ? simd::w1_packed_bytes(m.rows, m.cols) : 0) +
                   (m.scales() ? m.rows * n_blk * sizeof(float16_t) : 0) +
                   (m.means() ? m.rows * n_blk * sizeof(float16_t) : 0) +
                   (m.col_gains() ? m.cols * sizeof(float16_t) : 0);
        });
}

size_t CohereDecoder::total_weight_bytes() const { return quantized_weight_bytes() + unquantized_weight_bytes(*this); }

size_t CohereDecoder::heap_weight_bytes() const {
    return sum_decoder_matrix_bytes(
               *this,
               [](const CohereMatrix8 &m) -> size_t {
                   return m.owned_w.size() * sizeof(int8_t) + m.scale.size() * sizeof(float) +
                          m.bias.size() * sizeof(float);
               },
               [](const CohereMatrix4 &m) -> size_t {
                   return m.owned_w.size() * sizeof(uint8_t) + m.scale.size() * sizeof(float16_t) +
                          m.bias.size() * sizeof(float);
               },
               [](const CohereMatrix1 &m) -> size_t {
                   return m.owned_w.size() * sizeof(uint8_t) + m.scale.size() * sizeof(float16_t) +
                          m.mean.size() * sizeof(float16_t) + m.col_gain.size() * sizeof(float16_t) +
                          m.bias.size() * sizeof(float);
               }) +
           unquantized_weight_bytes(*this);
}

CohereCpuHead load_cohere_cpu_head(const std::string &safetensors_path, CohereVocab vocab, bool prewarm_team) {
    const int d_dec = vocab.dec_hidden, d_enc = vocab.enc_hidden, ffn = vocab.dec_ffn;
    const int qh = vocab.dec_q_heads, kvh = vocab.dec_kv_heads, hd = vocab.dec_head_dim;

    if (d_dec <= 0 || d_dec % 16 != 0 || d_enc <= 0 || d_enc % 16 != 0 || ffn <= 0 || ffn % 16 != 0)
        throw std::runtime_error("cohere: dec_hidden, enc_hidden, and dec_ffn must be positive multiples of 16");
    if (qh <= 0 || kvh <= 0 || hd <= 0 || hd % 2 != 0 || qh % kvh != 0 || int64_t(qh) * int64_t(hd) != int64_t(d_dec))
        throw std::runtime_error("cohere: invalid decoder head geometry (require qh % kvh == 0, qh * hd == d_dec)");
    if (vocab.dec_layers <= 0)
        throw std::runtime_error("cohere: dec_layers must be positive");
    validate_cohere_vocab(vocab);

    ane_io::SafetensorsFile st(safetensors_path);
    const auto &mapped = st.mapped_file();

    // MappedFile already issued F_RDADVISE across the file on Darwin; avoid duplicate MADV_WILLNEED and skip
    // synchronously faulting untouched .q/.q4 pages (82 MiB). Tensor extraction below faults only metadata,
    // norms, special embeds, sub.out.w, and .s4 scales.
    CohereMelFrontend mel(st.take_f32("mel.filters", {mels, bins}), st.take_f32("mel.window", {win_length}));
    CohereSubsampling sub = load_subsampling_weights(st, mapped, vocab.enc_hidden);
    CohereDecoder dec = load_decoder_weights(st, mapped, std::move(vocab));
    st.check_consumed();

    std::shared_ptr<const MappedFile> head_map = (sub.mapped_file || dec.mapped_file) ? mapped : nullptr;
    if (prewarm_team)
        dec.warm_team(simd::perf_lanes());
    return CohereCpuHead{std::move(head_map), std::move(mel), std::move(sub), std::move(dec)};
}


} // namespace dictate::cohere
