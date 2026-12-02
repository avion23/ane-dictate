#include "decoder.hpp"

#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <arm_neon.h>
#include <cmath>
#include <cstring>
#include <dispatch/dispatch.h>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <sys/sysctl.h>

namespace whistle {
namespace {
constexpr size_t taps = 3, cond_rank = 8, site_layers[] = {3, 7}, sites = std::size(site_layers), orders[] = {2, 3};
constexpr size_t hashes = 2, slots = 18432, sub = 128, tables = std::size(orders) * hashes, engram_taps = 4;
constexpr size_t dilation = 3, vring = (engram_taps - 1) * dilation + 1, sinkhorn_iterations = 20;
constexpr int32_t eos = 1, bos = 2;
constexpr float eps = 1e-6f;

struct Header {
    char magic[8];
    uint32_t version, vocab, text_vocab, layers, lanes, dim, heads, kv_heads, qk, vd, hada_a, hada_b, max_tokens,
        frames, f32, f16;
};
static_assert(sizeof(Header) == 72 && tables * sub % 16 == 0);

float rms_scale(const float *x, size_t n) {
    float ss = 0;
    vDSP_svesq(x, 1, &ss, n);
    return 1 / std::sqrt(ss / float(n) + eps);
}
void unit(const float *x, float *y, size_t n) {
    const float s = rms_scale(x, n);
    vDSP_vsmul(x, 1, &s, y, 1, n);
}
float sigmoid(float x) { return 1 / (1 + std::exp(-x)); }
void softmax(float *x, size_t n) {
    float m = 0;
    vDSP_maxv(x, 1, &m, n);
    const float neg = -m;
    vDSP_vsadd(x, 1, &neg, x, 1, n);
    const int ni = int(n);
    vvexpf(x, x, &ni);
    float sum = 0;
    vDSP_sve(x, 1, &sum, n);
    const float inv = 1 / sum;
    vDSP_vsmul(x, 1, &inv, x, 1, n);
}
float logsumexp(const float *x, size_t n, size_t stride) {
    float m = x[0];
    for (size_t i = 1; i < n; ++i)
        m = std::max(m, x[i * stride]);
    float sum = 0;
    for (size_t i = 0; i < n; ++i)
        sum += std::exp(x[i * stride] - m);
    return m + std::log(sum);
}
void sinkhorn(float *m, size_t n) {
    for (size_t it = 0; it < sinkhorn_iterations; ++it) {
        for (size_t i = 0; i < n; ++i) {
            const float l = logsumexp(m + i * n, n, 1);
            for (size_t j = 0; j < n; ++j)
                m[i * n + j] -= l;
        }
        for (size_t j = 0; j < n; ++j) {
            const float l = logsumexp(m + j, n, n);
            for (size_t i = 0; i < n; ++i)
                m[i * n + j] -= l;
        }
    }
    for (size_t i = 0; i < n * n; ++i)
        m[i] = std::exp(m[i]);
}
// y[cols] = x[rows] @ w[rows][cols] + beta * y
void gemv(const float *x, const float *w, size_t rows, size_t cols, float *y, float beta = 0) {
    cblas_sgemv(CblasRowMajor, CblasTrans, int(rows), int(cols), 1, w, int(cols), x, 1, beta, y, 1);
}
// FP16 to float32; n % 8 == 0.
void widen(const uint16_t *h, float *f, size_t n) {
    for (size_t i = 0; i < n; i += 8) {
        const float16x8_t v = vreinterpretq_f16_u16(vld1q_u16(h + i));
        vst1q_f32(f + i, vcvt_f32_f16(vget_low_f16(v)));
        vst1q_f32(f + i + 4, vcvt_high_f32_f16(v));
    }
}
// Quantizes float32 x[n] into symmetric int8 q[n] and returns its scale (n % 16 == 0).
float quantize_vec(const float *x, int8_t *q, size_t n) {
    float peak = 0;
    vDSP_maxmgv(x, 1, &peak, n);
    if (peak == 0.f) {
        std::memset(q, 0, n);
        return 0.f;
    }
    const float inv = 127.f / peak;
    const float32x4_t vinv = vdupq_n_f32(inv);
    for (size_t i = 0; i < n; i += 16) {
        const int32x4_t a0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i), vinv));
        const int32x4_t a1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i + 4), vinv));
        const int32x4_t a2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i + 8), vinv));
        const int32x4_t a3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i + 12), vinv));
        const int16x8_t b0 = vcombine_s16(vqmovn_s32(a0), vqmovn_s32(a1));
        const int16x8_t b1 = vcombine_s16(vqmovn_s32(a2), vqmovn_s32(a3));
        vst1q_s8(q + i, vcombine_s8(vqmovn_s16(b0), vqmovn_s16(b1)));
    }
    return peak / 127.f;
}
// y[R] = (scale[R] * x_scale) * (w[R][cols] . x[cols]); cols % 16 == 0.
template <size_t R>
void dot_rows8(const int8_t *w, const float *scale, const int8_t *x, float x_scale, size_t cols, float *y) {
    int32x4_t acc[R][4];
    for (auto &row : acc)
        for (auto &v : row)
            v = vdupq_n_s32(0);
    size_t c = 0;
    for (; c + 64 <= cols; c += 64) {
        const int8x16_t x0 = vld1q_s8(x + c), x1 = vld1q_s8(x + c + 16);
        const int8x16_t x2 = vld1q_s8(x + c + 32), x3 = vld1q_s8(x + c + 48);
        for (size_t r = 0; r < R; ++r) {
            const int8_t *wr = w + r * cols + c;
            acc[r][0] = vdotq_s32(acc[r][0], vld1q_s8(wr), x0);
            acc[r][1] = vdotq_s32(acc[r][1], vld1q_s8(wr + 16), x1);
            acc[r][2] = vdotq_s32(acc[r][2], vld1q_s8(wr + 32), x2);
            acc[r][3] = vdotq_s32(acc[r][3], vld1q_s8(wr + 48), x3);
        }
    }
    for (; c < cols; c += 16) {
        const int8x16_t x0 = vld1q_s8(x + c);
        for (size_t r = 0; r < R; ++r)
            acc[r][0] = vdotq_s32(acc[r][0], vld1q_s8(w + r * cols + c), x0);
    }
    for (size_t r = 0; r < R; ++r) {
        const int32_t sum = vaddvq_s32(vaddq_s32(vaddq_s32(acc[r][0], acc[r][1]), vaddq_s32(acc[r][2], acc[r][3])));
        y[r] = float(sum) * (scale[r] * x_scale);
    }
}
size_t perf_lanes() {
    uint32_t cores = 1;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.physicalcpu", &cores, &sz, nullptr, 0) != 0)
        cores = 1;
    return std::clamp<size_t>(cores, 1, 6);
}
// y[a][b] = kron(ka, kb) applied to x[a][b]: ka^T @ x @ kb, through tmp[a][b].
void kron(const float *ka, const float *kb, size_t a, size_t b, const float *x, float *tmp, float *y) {
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, int(a), int(b), int(b), 1, x, int(b), kb, int(b), 0, tmp,
                int(b));
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, int(a), int(b), int(a), 1, ka, int(a), tmp, int(b), 0, y,
                int(b));
}
void rope(float *z, size_t half, const float *cos, const float *sin) {
    for (size_t i = 0; i < half; ++i) {
        const float lo = z[i], hi = z[half + i];
        z[i] = lo * cos[i] - hi * sin[i];
        z[half + i] = hi * cos[i] + lo * sin[i];
    }
}
std::string slurp(const std::string &path) {
    std::ifstream file(path, std::ios::binary);
    if (!file)
        throw std::runtime_error(path + ": cannot open");
    return {std::istreambuf_iterator<char>(file), {}};
}
template <class T> T field(const char *at) {
    T v;
    std::memcpy(&v, at, sizeof v);
    return v;
}
bool is_permutation(const uint16_t *p, size_t n) {
    std::vector<bool> seen(n);
    for (size_t i = 0; i < n; ++i) {
        if (p[i] >= n || seen[p[i]])
            return false;
        seen[p[i]] = true;
    }
    return true;
}
} // namespace

Decoder::Decoder(const std::string &dir) {
    const auto path = dir + "/decoder.bin";
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const auto bytes = file ? size_t(file.tellg()) : 0;
    Header h{};
    if (bytes < sizeof h || !file.seekg(0).read(reinterpret_cast<char *>(&h), sizeof h))
        throw std::runtime_error(path + ": cannot open or not a decoder.bin");
    if (std::memcmp(h.magic, "WHSTLDEC", 8) || h.version != 2)
        throw std::runtime_error(path + ": not a version 2 Whistle decoder.bin; re-run export.py");
    if (h.vocab != vocab || h.text_vocab != text_vocab || h.layers <= site_layers[sites - 1] || h.layers > 64 ||
        !h.lanes || h.lanes > 16 || !h.dim || h.dim % 16 || h.dim > 8192 || !h.kv_heads || h.heads % h.kv_heads ||
        h.heads > 64 || !h.qk || h.qk % 2 || h.qk > 1024 || size_t(h.heads) * h.vd != h.dim ||
        size_t(h.hada_a) * h.hada_b != h.dim || h.max_tokens < 3 || h.max_tokens > 320 || !h.frames || h.frames > 65536)
        throw std::runtime_error(path + ": unsupported decoder geometry");
    auto &g = g_;
    g.layers = h.layers, g.lanes = h.lanes, g.dim = h.dim, g.heads = h.heads, g.kv_heads = h.kv_heads, g.qk = h.qk;
    g.vd = h.vd, g.hada_a = h.hada_a, g.hada_b = h.hada_b, g.max_tokens = h.max_tokens, g.frames = h.frames;
    g.group = g.heads / g.kv_heads, g.q_dim = g.heads * g.qk, g.k_dim = g.kv_heads * g.qk, g.v_dim = g.kv_heads * g.vd;
    g.qkv = g.q_dim + g.k_dim + g.v_dim, g.self_cols = g.qkv + g.dim, g.cross_cols = g.q_dim + g.dim;
    g.cross_kv = g.q_dim + g.heads * g.vd, g.mhc = 2 * g.lanes + g.lanes * g.lanes;
    const size_t expected = sizeof h + size_t(h.f32) * sizeof(float) + size_t(h.f16) * sizeof(uint16_t);
    if (bytes != expected)
        throw std::runtime_error(path + ": expected " + std::to_string(expected) + " bytes, got " +
                                 std::to_string(bytes));
    std::vector<uint16_t> f16_raw(h.f16);
    f32_.resize(h.f32);
    file.read(reinterpret_cast<char *>(f32_.data()), std::streamsize(f32_.size() * sizeof(float)))
        .read(reinterpret_cast<char *>(f16_raw.data()), std::streamsize(f16_raw.size() * sizeof(uint16_t)));
    if (!file)
        throw std::runtime_error(path + ": read failed");

    size_t n32 = 0, n16 = 0;
    auto take = [&path](auto &v, size_t &used, size_t n) {
        if (n > v.size() - used)
            throw std::runtime_error(path + ": sections shorter than the geometry needs");
        return v.data() + (used += n) - n;
    };
    auto f32 = [&](size_t n) { return take(f32_, n32, n); };
    auto f16 = [&](size_t n) { return take(f16_raw, n16, n); };
    std::vector<float> row_buf;
    auto quant = [&](const uint16_t *w, size_t rows, size_t cols) {
        Matrix8 m{std::vector<int8_t>(rows * cols), std::vector<float>(rows), rows, cols};
        row_buf.resize(cols);
        for (size_t r = 0; r < rows; ++r) {
            widen(w + r * cols, row_buf.data(), cols);
            m.scale[r] = quantize_vec(row_buf.data(), m.w.data() + r * cols, cols);
        }
        return m;
    };
    const size_t d = g.dim, a2 = g.hada_a * g.hada_a, b2 = g.hada_b * g.hada_b, ckv = g.layers * g.cross_kv;
    final_scale_ = f32(d);
    const uint16_t *emb = f16(vocab * d);
    embedding_.assign(emb, emb + vocab * d);
    lm_head_ = quant(emb, vocab, d);
    const uint16_t *pe = f16(g.frames * d), *cross_kv = f16(d * ckv);
    for (size_t l = 0; l < g.layers; ++l) {
        Layer w{};
        w.mhc_b = f32(g.mhc), w.taps = f32(taps * g.qkv), w.q_gain = f32(g.qk), w.k_gain = f32(g.qk);
        w.self_post = f32(d), w.cq_gain = f32(g.qk), w.ck_gain = f32(g.qk), w.cross_post = f32(d);
        w.cond_v = f32(d * cond_rank), w.cond_u = f32(cond_rank * d), w.d2 = f32(d), w.b2 = f32(d), w.d1 = f32(d);
        w.w1a = f32(a2), w.w1b = f32(b2), w.w2a = f32(a2), w.w2b = f32(b2), w.d3 = f32(d), w.w3a = f32(a2);
        w.w3b = f32(b2), w.d4 = f32(d);
        w.mhc_w = quant(f16(g.mhc * g.lanes * d), g.mhc, g.lanes * d);
        w.self_w = quant(f16(g.self_cols * d), g.self_cols, d);
        w.self_out = quant(f16(d * d), d, d);
        w.cross_w = quant(f16(g.cross_cols * d), g.cross_cols, d);
        w.cross_out = quant(f16(d * d), d, d);
        layers_.push_back(std::move(w));
    }
    for (size_t s = 0; s < sites; ++s) {
        const uint16_t *tbl = f16(tables * slots * sub);
        sites_.push_back({{tbl, tbl + tables * slots * sub}, quant(f16(2 * d * tables * sub), 2 * d, tables * sub),
                          f32(engram_taps * d)});
    }
    const uint16_t *p1 = f16(d), *p2 = f16(d);
    if (n32 != f32_.size() || n16 != f16_raw.size())
        throw std::runtime_error(path + ": sections longer than the geometry needs");
    if (!is_permutation(p1, d) || !is_permutation(p2, d))
        throw std::runtime_error(path + ": malformed HadamardMLP permutations");
    perm1_.assign(p1, p1 + d), perm2_.assign(p2, p2 + d);
    wide_.resize(g.frames * d + d * ckv);
    widen(pe, wide_.data(), g.frames * d);
    widen(cross_kv, wide_.data() + g.frames * d, d * ckv);
    pe_ = wide_.data(), cross_kv_ = pe_ + g.frames * d;
    x8_.resize(std::max(g.lanes * d, tables * sub));
    dispatch_lanes_ = perf_lanes();

    const auto table = slurp(dir + "/vocab.bin");
    const size_t count = table.size() >= 4 ? field<uint32_t>(table.data()) : 0, start = 4 + 4 * (count + 1);
    if (count != vocab || table.size() < start)
        throw std::runtime_error(dir + "/vocab.bin: expected " + std::to_string(vocab) + " pieces");
    offsets_.resize(count + 1);
    std::memcpy(offsets_.data(), table.data() + 4, offsets_.size() * sizeof(uint32_t));
    pieces_ = table.substr(start);
    if (offsets_[0] || !std::is_sorted(offsets_.begin(), offsets_.end()) || offsets_.back() != pieces_.size())
        throw std::runtime_error(dir + "/vocab.bin: malformed offsets");

    const size_t n = g.max_tokens, half = g.qk / 2;
    const size_t sizes[] = {g.frames * d,          g.frames * ckv,  g.layers * n * g.k_dim, g.layers * n * g.v_dim,
                            g.layers * taps * g.qkv, sites * vring * d, sites * d,              sites * d,
                            g.lanes * d,           g.lanes * d,     g.lanes * d,            g.mhc,
                            d,                     d,               d,                      g.self_cols,
                            g.qkv,                 std::max(g.group * n, g.frames),         d,
                            d,                     tables * sub,    2 * d,                  cond_rank,
                            d,                     vocab,           n * half,               n * half};
    float **slots_[] = {&mem_, &ckv_,  &kcache_, &vcache_, &ring_, &vring_, &ek_,   &ev_,  &stream_,
                        &next_, &nx_,  &proj_,   &u_,      &x_,    &n_,     &h_,    &qkv_, &scores_,
                        &att_,  &out_, &e_,      &ekv_,    &cond_, &gain_,  &logits_, &cos_, &sin_};
    static_assert(std::size(sizes) == std::size(slots_));
    size_t total = 0;
    for (auto s : sizes)
        total += s;
    arena_.assign(total, 0.f);
    total = 0;
    for (size_t i = 0; i < std::size(sizes); ++i)
        *slots_[i] = arena_.data() + total, total += sizes[i];
    for (size_t i = 0; i < half; ++i) {
        const float freq = 1 / std::pow(100000.f, float(2 * i) / float(g.qk));
        for (size_t p = 0; p < n; ++p)
            cos_[p * half + i] = std::cos(float(p) * freq), sin_[p * half + i] = std::sin(float(p) * freq);
    }
}

// y[rows] = m.w[rows][cols] @ x[cols] via per-row symmetric INT8 NEON SDOT.
void Decoder::gemv8(const Matrix8 &m, const float *x, float *y) {
    const float x_scale = quantize_vec(x, x8_.data(), m.cols);
    if (x_scale == 0.f) {
        std::fill_n(y, m.rows, 0.f);
        return;
    }
    struct Job {
        const Matrix8 *m;
        const int8_t *x;
        float x_scale;
        float *y;
        size_t share;
    };
    const size_t lanes = m.rows * m.cols >= (1u << 20) ? dispatch_lanes_ : 1;
    Job job{&m, x8_.data(), x_scale, y, (m.rows + lanes - 1) / lanes};
    const auto run = [](void *ctx, size_t lane) {
        const auto &p = *static_cast<const Job *>(ctx);
        const auto &mat = *p.m;
        size_t r = lane * p.share;
        const size_t end = std::min(mat.rows, r + p.share);
        for (; r + 4 <= end; r += 4)
            dot_rows8<4>(mat.w.data() + r * mat.cols, mat.scale.data() + r, p.x, p.x_scale, mat.cols, p.y + r);
        for (; r < end; ++r)
            dot_rows8<1>(mat.w.data() + r * mat.cols, mat.scale.data() + r, p.x, p.x_scale, mat.cols, p.y + r);
    };
    if (lanes == 1)
        return run(&job, 0);
    dispatch_apply_f(lanes, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), &job, run);
}

// ckv_ [layers * cross_kv][frames]: one row per cross-attention channel, per layer heads x qk keys then heads x vd
// values, so that a head's keys and values are the dense blocks [qk][frames] and [vd][frames] every token reads. Keys
// are unit-RMS per head and frame, times the layer's key gain.
void Decoder::prepare(const float *embeddings, size_t frames) {
    const auto &g = g_;
    const size_t rows = g.layers * g.cross_kv;
    const float mean = 1 / float(g.qk);
    float *scale = scores_;
    vDSP_vadd(embeddings, 1, pe_, 1, mem_, 1, frames * g.dim);
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasTrans, int(rows), int(frames), int(g.dim), 1, cross_kv_, int(rows),
                mem_, int(g.dim), 0, ckv_, int(frames));
    for (size_t l = 0; l < g.layers; ++l)
        for (size_t h = 0; h < g.heads; ++h) {
            float *k = ckv_ + (l * g.cross_kv + h * g.qk) * frames;
            vDSP_vsq(k, 1, scale, 1, frames);
            for (size_t i = 1; i < g.qk; ++i)
                vDSP_vma(k + i * frames, 1, k + i * frames, 1, scale, 1, scale, 1, frames);
            for (size_t f = 0; f < frames; ++f)
                scale[f] = 1 / std::sqrt(scale[f] * mean + eps);
            for (size_t i = 0; i < g.qk; ++i) {
                vDSP_vmul(k + i * frames, 1, scale, 1, k + i * frames, 1, frames);
                vDSP_vsmul(k + i * frames, 1, layers_[l].ck_gain + i, k + i * frames, 1, frames);
            }
        }
}

void Decoder::engram(size_t site, const int32_t *tokens, size_t pos) {
    const auto &w = sites_[site];
    const size_t d = g_.dim;
    for (size_t o = 0, t = 0; o < std::size(orders); ++o)
        for (size_t h = 0; h < hashes; ++h, ++t) {
            float *dst = e_ + t * sub;
            if (pos + 1 < orders[o]) {
                std::fill_n(dst, sub, 0.f);
                continue;
            }
            uint32_t acc = 0x9E3779B9u * uint32_t(o * hashes + h + 1);
            for (size_t j = 0; j < orders[o]; ++j)
                acc = (acc ^ uint32_t(tokens[pos - j])) * 0x01000193u;
            acc ^= acc >> 15;
            widen(w.tables.data() + (t * slots + acc % slots) * sub, dst, sub);
        }
    gemv8(w.kv, e_, ekv_);
    unit(ekv_, ek_ + site * d, d);
    std::copy_n(ekv_ + d, d, vring_ + (site * vring + pos % vring) * d);
    float *v = ev_ + site * d;
    std::fill_n(v, d, 0.f);
    for (size_t j = 0; j < engram_taps && j * dilation <= pos; ++j)
        vDSP_vma(w.taps + j * d, 1, vring_ + (site * vring + (pos - j * dilation) % vring) * d, 1, v, 1, v, 1, d);
}

void Decoder::self_attention(const Layer &w, size_t layer, size_t pos) {
    const auto &g = g_;
    const size_t n = pos + 1, half = g.qk / 2, d = g.dim;
    unit(x_, n_, d);
    gemv8(w.self_w, n_, h_);
    float *ring = ring_ + layer * taps * g.qkv;
    std::copy_n(h_, g.qkv, ring + pos % taps * g.qkv);
    std::fill_n(qkv_, g.qkv, 0.f);
    for (size_t j = 0; j < taps && j <= pos; ++j)
        vDSP_vma(w.taps + j * g.qkv, 1, ring + (pos - j) % taps * g.qkv, 1, qkv_, 1, qkv_, 1, g.qkv);
    float *k = kcache_ + (layer * g.max_tokens + pos) * g.k_dim, *v = vcache_ + (layer * g.max_tokens + pos) * g.v_dim;
    std::copy_n(qkv_ + g.q_dim, g.k_dim, k);
    std::copy_n(qkv_ + g.q_dim + g.k_dim, g.v_dim, v);
    for (size_t h = 0; h < g.heads + g.kv_heads; ++h) {
        float *z = h < g.heads ? qkv_ + h * g.qk : k + (h - g.heads) * g.qk;
        const float *gain = h < g.heads ? w.q_gain : w.k_gain;
        const float s = rms_scale(z, g.qk);
        for (size_t i = 0; i < g.qk; ++i)
            z[i] *= s * gain[i];
        rope(z, half, cos_ + pos * half, sin_ + pos * half);
    }
    const float *keys = kcache_ + layer * g.max_tokens * g.k_dim, *values = vcache_ + layer * g.max_tokens * g.v_dim;
    for (size_t kv = 0; kv < g.kv_heads; ++kv) {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, int(g.group), int(n), int(g.qk), 1,
                    qkv_ + kv * g.group * g.qk, int(g.qk), keys + kv * g.qk, int(g.k_dim), 0, scores_, int(n));
        for (size_t r = 0; r < g.group; ++r)
            softmax(scores_ + r * n, n);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, int(g.group), int(g.vd), int(n), 1, scores_, int(n),
                    values + kv * g.vd, int(g.v_dim), 0, att_ + kv * g.group * g.vd, int(g.vd));
    }
    for (size_t c = 0; c < d; ++c)
        att_[c] *= sigmoid(h_[g.qkv + c]);
    gemv8(w.self_out, att_, out_);
    const float s = rms_scale(out_, d);
    for (size_t c = 0; c < d; ++c)
        x_[c] += w.self_post[c] * s * out_[c];
}

void Decoder::cross_attention(const Layer &w, size_t layer, size_t frames) {
    const auto &g = g_;
    const size_t d = g.dim;
    unit(x_, n_, d);
    gemv8(w.cross_w, n_, h_);
    for (size_t h = 0; h < g.heads; ++h) {
        float *q = h_ + h * g.qk;
        const float s = rms_scale(q, g.qk);
        for (size_t i = 0; i < g.qk; ++i)
            q[i] *= s * w.cq_gain[i];
        const float *k = ckv_ + (layer * g.cross_kv + h * g.qk) * frames,
                    *v = ckv_ + (layer * g.cross_kv + g.q_dim + h * g.vd) * frames;
        cblas_sgemv(CblasRowMajor, CblasTrans, int(g.qk), int(frames), 1, k, int(frames), q, 1, 0, scores_, 1);
        softmax(scores_, frames);
        cblas_sgemv(CblasRowMajor, CblasNoTrans, int(g.vd), int(frames), 1, v, int(frames), scores_, 1, 0,
                    att_ + h * g.vd, 1);
    }
    for (size_t c = 0; c < d; ++c)
        att_[c] *= sigmoid(h_[g.q_dim + c]);
    gemv8(w.cross_out, att_, out_);
    const float s = rms_scale(out_, d);
    for (size_t c = 0; c < d; ++c)
        x_[c] += w.cross_post[c] * s * out_[c];
}

// HadamardMLP with its 512 x 512 maps kept as Kronecker factors (16 x 16 and 32 x 32 for Whistle):
// x += d4 * kron3(d3 * kron2(silu(gain * kron1(d1 * x)[perm1] + b2))[perm2]).
void Decoder::hadamard(const Layer &w) {
    const auto &g = g_;
    const size_t d = g.dim, a = g.hada_a, b = g.hada_b;
    unit(x_, n_, d);
    gemv(n_, w.cond_v, d, cond_rank, cond_);
    softmax(cond_, cond_rank);
    std::copy_n(w.d2, d, gain_);
    gemv(cond_, w.cond_u, cond_rank, d, gain_, 1);
    vDSP_vmul(n_, 1, w.d1, 1, h_, 1, d);
    kron(w.w1a, w.w1b, a, b, h_, att_, out_);
    for (size_t c = 0; c < d; ++c) {
        const float z = gain_[c] * out_[perm1_[c]] + w.b2[c];
        h_[c] = z * sigmoid(z);
    }
    kron(w.w2a, w.w2b, a, b, h_, att_, out_);
    for (size_t c = 0; c < d; ++c)
        h_[c] = w.d3[c] * out_[perm2_[c]];
    kron(w.w3a, w.w3b, a, b, h_, att_, out_);
    vDSP_vma(out_, 1, w.d4, 1, x_, 1, x_, 1, d);
}

void Decoder::step(const int32_t *tokens, size_t pos, size_t frames) {
    const auto &g = g_;
    const size_t d = g.dim;
    const float scale = std::sqrt(float(d));
    widen(embedding_.data() + size_t(tokens[pos]) * d, stream_, d);
    vDSP_vsmul(stream_, 1, &scale, stream_, 1, d);
    for (size_t i = 1; i < g.lanes; ++i)
        std::copy_n(stream_, d, stream_ + i * d);
    for (size_t s = 0; s < sites; ++s)
        engram(s, tokens, pos);
    for (size_t l = 0; l < g.layers; ++l) {
        const auto &w = layers_[l];
        unit(stream_, nx_, g.lanes * d);
        gemv8(w.mhc_w, nx_, proj_);
        vDSP_vadd(proj_, 1, w.mhc_b, 1, proj_, 1, g.mhc);
        float *res = proj_ + 2 * g.lanes;
        sinkhorn(res, g.lanes);
        std::fill_n(u_, d, 0.f);
        for (size_t i = 0; i < g.lanes; ++i) {
            const float pre = sigmoid(proj_[i]);
            vDSP_vsma(stream_ + i * d, 1, &pre, u_, 1, u_, 1, d);
        }
        std::copy_n(u_, d, x_);
        const auto site = std::find(std::begin(site_layers), std::end(site_layers), l) - std::begin(site_layers);
        if (size_t(site) < sites) {
            unit(x_, n_, d);
            float dot = 0;
            vDSP_dotpr(n_, 1, ek_ + site * d, 1, &dot, d);
            const float alpha = sigmoid(dot / std::sqrt(float(d)));
            vDSP_vsma(ev_ + site * d, 1, &alpha, x_, 1, x_, 1, d);
        }
        self_attention(w, l, pos);
        cross_attention(w, l, frames);
        hadamard(w);
        vDSP_vsub(u_, 1, x_, 1, x_, 1, d);
        for (size_t i = 0; i < g.lanes; ++i) {
            const float post = 2 * sigmoid(proj_[g.lanes + i]);
            float *dst = next_ + i * d;
            vDSP_vsmul(x_, 1, &post, dst, 1, d);
            for (size_t j = 0; j < g.lanes; ++j)
                vDSP_vsma(stream_ + j * d, 1, res + i * g.lanes + j, dst, 1, dst, 1, d);
        }
        std::swap(stream_, next_);
    }
    std::fill_n(x_, d, 0.f);
    for (size_t i = 0; i < g.lanes; ++i)
        vDSP_vadd(x_, 1, stream_ + i * d, 1, x_, 1, d);
    const float inv_lanes = 1.f / float(g.lanes);
    vDSP_vsmul(x_, 1, &inv_lanes, x_, 1, d);
    unit(x_, x_, d);
    vDSP_vmul(x_, 1, final_scale_, 1, x_, 1, d);
    gemv8(lm_head_, x_, logits_);
}

Transcript Decoder::decode(const float *embeddings, size_t frames, Language language, float *logits) {
    if (!frames || frames > g_.frames)
        throw std::invalid_argument("encoder frames out of the decoder's range");
    prepare(embeddings, frames);
    Transcript r{{}, {}, language};
    r.tokens.reserve(g_.max_tokens);
    r.tokens.push_back(bos);
    for (size_t pos = 0; pos + 1 < g_.max_tokens; ++pos) {
        step(r.tokens.data(), pos, frames);
        if (logits)
            std::copy_n(logits_, vocab, logits + pos * vocab);
        if (!pos) {
            const auto tag = language == Language::detect
                                 ? size_t(std::max_element(logits_ + text_vocab, logits_ + vocab) - logits_)
                                 : text_vocab + size_t(language);
            r.tokens.push_back(int32_t(tag));
            continue;
        }
        r.tokens.push_back(int32_t(std::max_element(logits_, logits_ + text_vocab) - logits_));
        if (r.tokens.back() == eos)
            break;
    }
    r.language = Language(r.tokens[1] - int32_t(text_vocab));
    for (size_t i = 2; i < r.tokens.size() && r.tokens[i] != eos; ++i) {
        const auto t = size_t(r.tokens[i]);
        r.text.append(pieces_, offsets_[t], offsets_[t + 1] - offsets_[t]);
    }
    return r;
}
} // namespace whistle
