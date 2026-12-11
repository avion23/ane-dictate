#include "asr/parakeet/tdt_decoder.hpp"
#include "asr/parakeet/frontend.hpp"
#include "asr/parakeet/hotwords.hpp"

#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <dispatch/dispatch.h>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string_view>

namespace dictate::parakeet {
namespace {

static_assert(pred_dim % 16 == 0 && joint_dim % 16 == 0, "INT8 GEMV requires dimensions divisible by 16");
static_assert(!durations.empty(), "TDT requires at least one duration bin");

bool valid_matrix8(const simd::Matrix8 &m, size_t rows, size_t cols) {
    return m.rows == rows && m.cols == cols && m.w.size() == rows * cols && m.scale.size() == rows &&
           (m.bias.empty() || m.bias.size() == rows);
}

bool valid_decoder(const TdtDecoder &d) {
    if (d.embed.size() != size_t(vocab + 1) * size_t(pred_dim))
        return false;
    for (size_t i = 0; i < d.wx.size(); ++i) {
        if (!valid_matrix8(d.wx[i], 4 * size_t(pred_dim), size_t(pred_dim)) ||
            !valid_matrix8(d.wh[i], 4 * size_t(pred_dim), size_t(pred_dim)))
            return false;
    }
    return d.pred_w.size() == size_t(joint_dim) * size_t(pred_dim) && d.pred_b.size() == size_t(joint_dim) &&
           valid_matrix8(d.out, size_t(vocab + 1), size_t(joint_dim)) &&
           d.dur_w.size() == durations.size() * size_t(joint_dim);
}

// Replaces every maximal ill-formed UTF-8 subsequence with U+FFFD (Unicode 3.9, table 3-7), as Python's
// bytes.decode("utf-8", errors="replace") does.
std::string well_formed_utf8(const std::string &s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size();) {
        const auto lead = uint8_t(s[i]);
        if (lead < 0x80) {
            out += s[i++];
            continue;
        }
        size_t need = 0;              // continuation bytes; 0 for a byte that cannot start a sequence
        uint8_t lo = 0x80, hi = 0xBF; // range of the first continuation byte
        if (lead >= 0xC2 && lead <= 0xDF) {
            need = 1;
        } else if (lead >= 0xE0 && lead <= 0xEF) {
            need = 2;
            if (lead == 0xE0)
                lo = 0xA0; // no overlong forms
            if (lead == 0xED)
                hi = 0x9F; // no UTF-16 surrogates
        } else if (lead >= 0xF0 && lead <= 0xF4) {
            need = 3;
            if (lead == 0xF0)
                lo = 0x90;
            if (lead == 0xF4)
                hi = 0x8F; // at most U+10FFFF
        }
        size_t got = 0;
        for (; got < need && i + 1 + got < s.size(); ++got) {
            const auto b = uint8_t(s[i + 1 + got]);
            if (b < lo || b > hi)
                break;
            lo = 0x80;
            hi = 0xBF;
        }
        if (need && got == need)
            out.append(s, i, need + 1);
        else
            out += "\xEF\xBF\xBD";
        i += 1 + got;
    }
    return out;
}

int hex_digit(char c) {
    if (c >= '0' && c <= '9')
        return c - '0';
    if (c >= 'A' && c <= 'F')
        return 10 + (c - 'A');
    if (c >= 'a' && c <= 'f')
        return 10 + (c - 'a');
    return -1;
}

bool is_ascii_space(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
}

// Decodes one SentencePiece token into raw bytes; returns nullopt for special/control tokens to ignore.
std::optional<std::string> decode_piece(const std::string &raw) {
    if (raw == "<unk>" || raw == "<pad>" ||
        (raw.size() >= 4 && raw.rfind("<|", 0) == 0 && raw.compare(raw.size() - 2, 2, "|>") == 0))
        return std::nullopt;
    if (raw.size() == 6 && raw.rfind("<0x", 0) == 0 && raw[5] == '>') {
        const int hi = hex_digit(raw[3]), lo = hex_digit(raw[4]);
        if (hi >= 0 && lo >= 0)
            return std::string(1, static_cast<char>((hi << 4) | lo));
    }
    std::string piece;
    for (size_t at = 0; at < raw.size();) {
        if (raw.compare(at, 3, "\xE2\x96\x81") == 0) {
            piece += ' ';
            at += 3;
        } else {
            piece += raw[at++];
        }
    }
    std::string cleaned;
    cleaned.reserve(piece.size());
    for (size_t i = 0; i < piece.size(); ++i) {
        if (is_ascii_space(piece[i]) && i + 1 < piece.size() &&
            (piece[i + 1] == '.' || piece[i + 1] == '!' || piece[i + 1] == '?'))
            continue;
        cleaned += piece[i];
    }
    return cleaned;
}

// One gate product of predict_step: y = m * x.
struct GateProduct {
    const simd::Matrix8 *m;
    const int8_t *x;
    float x_scale;
    float *y;
};

void gate_product(void *ctx, size_t i) {
    const GateProduct &p = static_cast<const GateProduct *>(ctx)[i];
    simd::gemv8(*p.m, p.x, p.x_scale, p.y);
}

// The gate products of a step that depend on nothing computed in it: Wx of the first layer and Wh of every layer
// (each layer's h is the one of the step before). From this many P-cores on they run side by side, one whole product
// per core, and only Wx of the layers above the first is left for after the layer below. With fewer cores (an
// iPhone has two) a product would be queued behind another or land on an efficiency core, so they run in line.
constexpr size_t early_products = lstm_layers + 1;

// Feeds one token embedding through the 2-layer prediction LSTM and joint.pred; h and c are [layer][pred_dim].
// sigmoid(x) = (1 + tanh(x / 2)) / 2, so one vectorized tanh covers all four gates.
void predict_step(const TdtDecoder &d, const float *input, float *h, float *c, float *pred, size_t lanes) {
    constexpr float half = 0.5f;
    constexpr int n = pred_dim;
    std::array<int8_t, n> qx;
    std::array<std::array<int8_t, n>, lstm_layers> qh;
    std::array<float, 4 * n> gates;
    std::array<std::array<float, 4 * n>, lstm_layers> gates_h;
    std::array<float, n> squashed;
    std::array<GateProduct, early_products> early;
    for (size_t layer = 0; layer < d.wh.size(); ++layer) {
        const float hs = simd::quantize_vec(h + layer * n, qh[layer].data(), n);
        early[layer] = {&d.wh[layer], qh[layer].data(), hs, gates_h[layer].data()};
    }
    early[lstm_layers] = {&d.wx[0], qx.data(), simd::quantize_vec(input, qx.data(), n), gates.data()};
    if (lanes >= early_products)
        dispatch_apply_f(early_products, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), early.data(),
                         gate_product);
    else
        for (size_t i = 0; i < early_products; ++i)
            gate_product(early.data(), i);
    for (size_t layer = 0; layer < d.wx.size(); ++layer, h += n, c += n) {
        if (layer > 0) {
            const float xs = simd::quantize_vec(input, qx.data(), n);
            simd::gemv8(d.wx[layer], qx.data(), xs, gates.data());
        }
        vDSP_vadd(gates.data(), 1, gates_h[layer].data(), 1, gates.data(), 1, 4 * n);
        vDSP_vsmul(gates.data(), 1, &half, gates.data(), 1, 2 * n);
        vDSP_vsmul(gates.data() + 3 * n, 1, &half, gates.data() + 3 * n, 1, n);
        const int count = 4 * n;
        vvtanhf(gates.data(), gates.data(), &count);
        for (int j = 0; j < n; ++j) {
            const float in = half * gates[size_t(j)] + half, forget = half * gates[size_t(n + j)] + half;
            c[j] = forget * c[j] + in * gates[size_t(2 * n + j)];
        }
        vvtanhf(squashed.data(), c, &n);
        for (int j = 0; j < n; ++j)
            h[j] = (half * gates[size_t(3 * n + j)] + half) * squashed[size_t(j)];
        input = h;
    }
    cblas_sgemv(CblasRowMajor, CblasNoTrans, joint_dim, n, 1.f, d.pred_w.data(), n, input, 1, 0.f, pred, 1);
    vDSP_vadd(pred, 1, d.pred_b.data(), 1, pred, 1, joint_dim);
}

} // namespace

TdtDecoder load_tdt_decoder(SafetensorsFile &st) {
    TdtDecoder d{};
    const auto embed_f32 = st.take_f32("decoder.prediction.embed.weight", {vocab + 1, pred_dim});
    d.embed.resize(embed_f32.size());
    if (!to_f16(embed_f32.data(), d.embed.data(), embed_f32.size()))
        throw std::runtime_error("parakeet: decoder.prediction.embed.weight exceeds the FP16 range");
    for (int i = 0; i < lstm_layers; ++i) {
        const auto p = "decoder.prediction.dec_rnn.lstm." + std::to_string(i) + ".";
        const auto wx = st.take_f32(p + "Wx", {4 * pred_dim, pred_dim});
        const auto wh = st.take_f32(p + "Wh", {4 * pred_dim, pred_dim});
        const auto bias = st.take_f32(p + "bias", {4 * pred_dim});
        d.wx[size_t(i)] = simd::quantize_matrix(wx.data(), bias.data(), size_t(4 * pred_dim), size_t(pred_dim));
        d.wh[size_t(i)] = simd::quantize_matrix(wh.data(), nullptr, size_t(4 * pred_dim), size_t(pred_dim));
    }
    d.pred_w = st.take_f32("joint.pred.weight", {joint_dim, pred_dim});
    d.pred_b = st.take_f32("joint.pred.bias", {joint_dim});

    const auto out_w = st.take_f32("joint.joint_net.2.weight", {outputs, joint_dim});
    const auto out_b = st.take_f32("joint.joint_net.2.bias", {outputs});
    d.out = simd::quantize_matrix(out_w.data(), out_b.data(), vocab + 1, joint_dim);
    const size_t dur_off = size_t(vocab + 1) * size_t(joint_dim);
    d.dur_w.assign(out_w.begin() + std::ptrdiff_t(dur_off), out_w.end());
    std::copy_n(out_b.data() + vocab + 1, durations.size(), d.dur_b.data());
    return d;
}

namespace {
// The greedy hypothesis: the prediction network's state after its tokens, and its place in the clip.
struct Hypothesis {
    PredictorCache::State net;
    std::array<float, pred_dim> embed_row{}; // the start symbol embeds to zeros
    std::vector<Token> tokens;
    int step = 0, symbols = 0, trie_state = 0;
    bool stale = true; // net is behind the last emitted token
};

// Brings hyp.net up to the tokens of `hyp`: from `cache` when it holds the state after exactly these tokens (take()
// keeps it to the ones this hypothesis shares), else through the LSTM, which the cache then remembers.
void refresh(const TdtDecoder &d, Hypothesis &hyp, size_t lanes, PredictorCache *cache) {
    const size_t k = hyp.tokens.size();
    if (cache && k < cache->states.size()) {
        hyp.net = cache->states[k];
    } else {
        predict_step(d, hyp.embed_row.data(), hyp.net.h.data(), hyp.net.c.data(), hyp.net.pred.data(), lanes);
        if (cache && k == cache->states.size() && k < PredictorCache::max_states)
            cache->states.push_back(hyp.net);
    }
    hyp.stale = false;
}

// What the joint network says at the hypothesis's frame.
struct Emission {
    int id = blank;
    int skip = 0;
    float prob = 1.f;   // softmax probability of `id`; exact for a token, unset for the blank
    float margin = 1.f; // prob minus the probability of the runner-up (0 if none is within e^-12); set with prob
};

struct Scratch {
    std::array<float, joint_dim> hidden;
    std::array<int8_t, joint_dim> qhidden;
    std::array<float, vocab + 1> logits;
    std::array<float, durations.size()> dur_logits;
};

// Runs the joint network for `hyp` at its frame. The softmax over 8193 logits is only paid for when a token wins,
// the case whose probability is used.
Emission emit_at(const TdtDecoder &d, const float *enc, Hypothesis &hyp, Scratch &s, size_t lanes,
                 const HotwordTrie *hotwords, PredictorCache *cache,
                 const std::vector<uint16_t> *disallowed_pieces) {
    if (hyp.stale)
        refresh(d, hyp, lanes, cache);
    constexpr float zero = 0;
    vDSP_vadd(enc + size_t(hyp.step) * joint_dim, 1, hyp.net.pred.data(), 1, s.hidden.data(), 1, joint_dim);
    vDSP_vthres(s.hidden.data(), 1, &zero, s.hidden.data(), 1, joint_dim);
    const float hs = simd::quantize_vec(s.hidden.data(), s.qhidden.data(), joint_dim);
    simd::gemv8(d.out, s.qhidden.data(), hs, s.logits.data(), lanes);
    cblas_sgemv(CblasRowMajor, CblasNoTrans, int(durations.size()), joint_dim, 1.f, d.dur_w.data(), joint_dim,
                s.hidden.data(), 1, 0.f, s.dur_logits.data(), 1);
    for (size_t di = 0; di < durations.size(); ++di)
        s.dur_logits[di] += d.dur_b[di];
    if (hotwords && !hotwords->empty())
        hotwords->apply_logits(hyp.trie_state, s.logits.data(), vocab + 1);
    if (disallowed_pieces) {
        for (const uint16_t id : *disallowed_pieces)
            if (id < vocab)
                s.logits[id] = -1e30f;
    }
    float best = 0;
    vDSP_Length id_at = 0;
    vDSP_maxvi(s.logits.data(), 1, &best, &id_at, vocab + 1);
    Emission e;
    e.id = int(id_at);
    e.skip = durations[size_t(std::max_element(s.dur_logits.begin(), s.dur_logits.end()) - s.dur_logits.begin())];
    if (e.id == blank)
        return e;
    // Exact softmax probability of the winner (logits > 12 below best contribute < 6e-6), and in the same pass the
    // best of the others. Sixteen logits at a time are screened by one NEON compare; surviving blocks are summed
    // in index order so results match the scalar scan bit-for-bit.
    float sum_exp = 0.f;
    const float cutoff = best - 12.f;
    const float32x4_t vcut = vdupq_n_f32(cutoff);
    float rival_logit = cutoff;
    const auto visit = [&](int i) {
        const float v = s.logits[size_t(i)];
        if (v <= cutoff)
            return;
        sum_exp += std::exp(v - best);
        if (i != e.id && v > rival_logit)
            rival_logit = v;
    };
    int i = 0;
    for (; i + 16 <= vocab + 1; i += 16) {
        const uint32x4_t near01 = vorrq_u32(vcgtq_f32(vld1q_f32(s.logits.data() + i), vcut),
                                            vcgtq_f32(vld1q_f32(s.logits.data() + i + 4), vcut));
        const uint32x4_t near23 = vorrq_u32(vcgtq_f32(vld1q_f32(s.logits.data() + i + 8), vcut),
                                            vcgtq_f32(vld1q_f32(s.logits.data() + i + 12), vcut));
        if (vmaxvq_u32(vorrq_u32(near01, near23)) == 0)
            continue;
        for (int j = i; j < i + 16; ++j)
            visit(j);
    }
    for (; i <= vocab; ++i)
        visit(i);
    e.prob = 1.f / std::max(sum_exp, 1.f);
    e.margin = e.prob - (rival_logit > cutoff ? std::exp(rival_logit - best) * e.prob : 0.f);
    return e;
}

// Moves `hyp` on by emission `e` in a clip of `t` frames.
void take(const TdtDecoder &d, Hypothesis &hyp, const Emission &e, int t, const HotwordTrie *hotwords,
          PredictorCache *cache) {
    if (e.id != blank) {
        // Where this hypothesis leaves the cached sequence, the cache follows it: the states after the cached
        // tokens from here on are not its states.
        if (const size_t k = hyp.tokens.size(); cache && !(k < cache->ids.size() && cache->ids[k] == e.id)) {
            cache->ids.resize(std::min(k, cache->ids.size()));
            cache->states.resize(std::min(k + 1, cache->states.size()));
            if (k == cache->ids.size() && k < PredictorCache::max_states)
                cache->ids.push_back(e.id);
        }
        hyp.tokens.push_back({e.id, hyp.step, std::min(hyp.step + std::max(e.skip, 1), t), e.prob, e.margin});
        f16_to_f32(d.embed.data() + size_t(e.id) * pred_dim, hyp.embed_row.data(), pred_dim);
        hyp.stale = true;
        if (hotwords && !hotwords->empty())
            hyp.trie_state = hotwords->advance(hyp.trie_state, e.id);
    }
    // A blank with duration 0 changes no state, so re-evaluating the frame would only repeat it max_symbols
    // times; advance one frame at once (as NeMo's greedy TDT does).
    const int advance = e.id == blank && e.skip == 0 ? 1 : e.skip;
    hyp.step += advance;
    if (advance != 0)
        hyp.symbols = 0;
    else if (++hyp.symbols >= max_symbols) {
        ++hyp.step;
        hyp.symbols = 0;
    }
}

// Whether `word` is a vocalized hesitation rather than something said; `after_digit` keeps SI units like "5 mm".
bool is_hesitation(std::string_view word, float confidence, float margin, Language language, bool after_digit) {
    constexpr std::string_view outer = ".,!?;:";
    const size_t first = word.find_first_not_of(outer);
    if (first == std::string_view::npos)
        return false;
    word = word.substr(first, word.find_last_not_of(outer) - first + 1);
    if (word.size() > 8) // longer than "mm-hmm" or UTF-8 "ähm"
        return false;
    std::array<char, 8> lower{};
    bool capitals = word.size() >= 2;
    for (size_t i = 0; i < word.size(); ++i) {
        const auto lead = static_cast<unsigned char>(word[i]);
        if (lead == 0xC3 && i + 1 < word.size()) {
            const auto next = static_cast<unsigned char>(word[i + 1]);
            capitals = false;
            lower[i] = char(0xC3);
            if (next == 0x84 || next == 0x96 || next == 0x9C)
                lower[i + 1] = char(next + 0x20); // Ä -> ä, Ö -> ö, Ü -> ü
            else
                lower[i + 1] = word[i + 1];
            ++i;
            continue;
        }
        const bool upper = word[i] >= 'A' && word[i] <= 'Z';
        capitals = capitals && upper;
        lower[i] = upper ? char(word[i] - 'A' + 'a') : word[i];
    }
    if (capitals)
        return false; // "ER", "MM": an abbreviation
    const std::string_view stem(lower.data(), word.size());
    if (after_digit && stem == "mm")
        return false; // "5 mm": millimeter unit following a number
    // Written so that a NaN confidence or margin counts as unsure.
    if (stem == "yeah")
        return !(confidence >= 0.78f && margin >= 0.45f);
    if (stem == "um" || stem == "er") {
        switch (language) {
        case Language::de:
        case Language::nl:
        case Language::pt: // Portuguese "um" (a/one)
        case Language::da: // Danish "er" (is/are)
        case Language::sv: // Swedish "er" (you/your)
            return false;
        case Language::en:
        case Language::fr:
        case Language::es:
        case Language::it:
        case Language::pl:
        case Language::ru:
        case Language::uk:
        case Language::bg:
        case Language::el:
        case Language::cs:
        case Language::sk:
        case Language::hu:
        case Language::ro:
        case Language::hr:
        case Language::sl:
        case Language::fi:
        case Language::et:
        case Language::lv:
        case Language::lt:
        case Language::mt:
        case Language::ar:
        case Language::ja:
        case Language::ko:
        case Language::vi:
        case Language::zh:
        case Language::detect:
            return true;
        }
    }
    if (language == Language::de && stem == "\xC3\xB6h")
        return true;
    if (language == Language::fr && stem == "heu")
        return true;
    for (const std::string_view filler :
         {"uh", "uhh", "uhm", "umm", "hm", "hmm", "mm", "mm-hmm", "erm", "äh", "ähm", "öhm", "euh", "ehm"})
        if (stem == filler)
            return true;
    return false;
}
} // namespace

PredictorCache::State predictor_state(const TdtDecoder &d, const PredictorCache::State *start, const int *ids, size_t n,
                                      size_t lanes) {
    if (!valid_decoder(d))
        throw std::invalid_argument("parakeet: invalid TDT decoder weights");
    if (n > 0 && !ids)
        throw std::invalid_argument("parakeet: invalid token buffer");
    PredictorCache::State state;
    std::array<float, pred_dim> embed_row{}; // the start symbol embeds to zeros
    if (start)
        state = *start;
    else
        predict_step(d, embed_row.data(), state.h.data(), state.c.data(), state.pred.data(), lanes);
    for (size_t i = 0; i < n; ++i) {
        if (ids[i] < 0 || ids[i] >= vocab)
            throw std::out_of_range("parakeet: token outside the vocabulary");
        f16_to_f32(d.embed.data() + size_t(ids[i]) * pred_dim, embed_row.data(), pred_dim);
        predict_step(d, embed_row.data(), state.h.data(), state.c.data(), state.pred.data(), lanes);
    }
    return state;
}

namespace {
bool is_control_or_byte_piece_allowed(std::string_view raw) {
    if (raw == "<unk>" || raw == "<pad>" ||
        (raw.size() >= 4 && raw.rfind("<|", 0) == 0 && raw.compare(raw.size() - 2, 2, "|>") == 0))
        return true;
    if (raw.size() == 6 && raw.rfind("<0x", 0) == 0 && raw[5] == '>')
        return hex_digit(raw[3]) >= 0 && hex_digit(raw[4]) >= 0;
    return false;
}

// Decodes one UTF-8 codepoint at `s[i..)`, advancing `i`; returns U+FFFD on malformed sequences.
uint32_t next_utf8_cp(std::string_view s, size_t &i) {
    const uint8_t b0 = static_cast<uint8_t>(s[i++]);
    if (b0 < 0x80)
        return b0;
    if ((b0 & 0xE0) == 0xC0 && i < s.size()) {
        const uint8_t b1 = static_cast<uint8_t>(s[i]);
        if ((b1 & 0xC0) == 0x80) {
            ++i;
            const uint32_t cp = (uint32_t(b0 & 0x1F) << 6) | uint32_t(b1 & 0x3F);
            return cp >= 0x80 ? cp : 0xFFFDu;
        }
        return 0xFFFDu;
    }
    if ((b0 & 0xF0) == 0xE0 && i + 1 < s.size()) {
        const uint8_t b1 = static_cast<uint8_t>(s[i]);
        const uint8_t b2 = static_cast<uint8_t>(s[i + 1]);
        if ((b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80) {
            i += 2;
            const uint32_t cp = (uint32_t(b0 & 0x0F) << 12) | (uint32_t(b1 & 0x3F) << 6) | uint32_t(b2 & 0x3F);
            return (cp >= 0x800 && !(cp >= 0xD800 && cp <= 0xDFFF)) ? cp : 0xFFFDu;
        }
        return 0xFFFDu;
    }
    if ((b0 & 0xF8) == 0xF0 && i + 2 < s.size()) {
        const uint8_t b1 = static_cast<uint8_t>(s[i]);
        const uint8_t b2 = static_cast<uint8_t>(s[i + 1]);
        const uint8_t b3 = static_cast<uint8_t>(s[i + 2]);
        if ((b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80 && (b3 & 0xC0) == 0x80) {
            i += 3;
            const uint32_t cp = (uint32_t(b0 & 0x07) << 18) | (uint32_t(b1 & 0x3F) << 12) |
                                (uint32_t(b2 & 0x3F) << 6) | uint32_t(b3 & 0x3F);
            return (cp >= 0x10000 && cp <= 0x10FFFF) ? cp : 0xFFFDu;
        }
        return 0xFFFDu;
    }
    return 0xFFFDu;
}

// Exact 25-language bitmask of every non-ASCII codepoint in Parakeet TDT v3's 8,192-piece vocabulary.
// Under `LanguageMask::all_supported()` (`--lang auto`), all 25 European languages are permitted (0 valid pieces lost);
// under any active subset (e.g. `en,de,es`), scripts and diacritics outside that subset are masked out in < 0.4 us.
uint32_t non_ascii_cp_languages(uint32_t cp) {
    constexpr auto bit = [](Language l) constexpr { return LanguageMask::from_language(l).bits; };
    constexpr uint32_t DE = bit(Language::de), FR = bit(Language::fr), ES = bit(Language::es);
    constexpr uint32_t IT = bit(Language::it), NL = bit(Language::nl), PL = bit(Language::pl);
    constexpr uint32_t PT = bit(Language::pt), RU = bit(Language::ru), UK = bit(Language::uk);
    constexpr uint32_t BG = bit(Language::bg), EL = bit(Language::el), CS = bit(Language::cs);
    constexpr uint32_t SK = bit(Language::sk), HU = bit(Language::hu), RO = bit(Language::ro);
    constexpr uint32_t HR = bit(Language::hr), SL = bit(Language::sl), DA = bit(Language::da);
    constexpr uint32_t SV = bit(Language::sv), FI = bit(Language::fi), ET = bit(Language::et);
    constexpr uint32_t LV = bit(Language::lv), LT = bit(Language::lt), MT = bit(Language::mt);

    // Greek script block (U+0370..U+03FF)
    if (cp >= 0x0370 && cp <= 0x03FF)
        return EL;
    // Cyrillic script block (U+0400..U+04FF): Ukrainian-specific letters vs shared RU/UK/BG Cyrillic
    if (cp >= 0x0400 && cp <= 0x04FF) {
        if (cp == 0x0404 || cp == 0x0454 || cp == 0x0406 || cp == 0x0456 ||
            cp == 0x0407 || cp == 0x0457 || cp == 0x0490 || cp == 0x0491)
            return UK;
        if (cp == 0x042B || cp == 0x044B || cp == 0x042D || cp == 0x044D || cp == 0x0401 || cp == 0x0451)
            return RU;
        return RU | UK | BG;
    }
    switch (cp) {
    case 0x2581: // SentencePiece word boundary
    case 0x00A3: // £
    case 0x20AC: // €
    case 0x00AB: // «
    case 0x00BB: // »
    case 0x2013: // –
    case 0x2014: // —
    case 0x2018: // ‘
    case 0x2019: // ’
    case 0x201C: // “
    case 0x201D: // ”
    case 0x2026: // …
        return LanguageMask::all_bits;
    case 0x00A1: case 0x00BF: case 0x00D1: case 0x00F1: // ¡ ¿ Ñ ñ
        return ES;
    case 0x00DF: case 0x1E9E: // ß ẞ
        return DE;
    case 0x00C4: case 0x00E4: // Ä ä
        return DE | NL | SK | SV | FI | ET;
    case 0x00D6: case 0x00F6: // Ö ö
        return DE | NL | HU | SV | FI | ET;
    case 0x00DC: case 0x00FC: // Ü ü
        return DE | FR | ES | NL | HU | ET;
    case 0x00C0: case 0x00E0: // À à
        return FR | IT | NL | PT | MT;
    case 0x00C8: case 0x00E8: // È è
        return FR | IT | NL | MT;
    case 0x00C9: case 0x00E9: // É é
        return DE | FR | ES | IT | NL | PT | CS | SK | HU;
    case 0x00C1: case 0x00E1: // Á á
        return ES | NL | PT | CS | SK | HU;
    case 0x00CD: case 0x00ED: // Í í
        return ES | IT | NL | PT | CS | SK | HU;
    case 0x00DA: case 0x00FA: // Ú ú
        return ES | IT | NL | PT | CS | SK | HU;
    case 0x00D3: case 0x00F3: // Ó ó
        return ES | IT | NL | PL | PT | CS | SK | HU;
    case 0x00CC: case 0x00EC: case 0x00D2: case 0x00F2: // Ì ì Ò ò
        return IT | MT;
    case 0x00D9: case 0x00F9: // Ù ù
        return FR | IT | MT;
    case 0x00CE: case 0x00EE: // Î î
        return FR | IT | NL | RO;
    case 0x00CA: case 0x00EA: // Ê ê
        return FR | NL | PT;
    case 0x00D4: case 0x00F4: // Ô ô
        return FR | NL | PT | SK;
    case 0x00CB: case 0x00EB: case 0x00CF: case 0x00EF: case 0x00DB: case 0x00FB: // Ë ë Ï ï Û û
        return FR | NL;
    case 0x00C2: case 0x00E2: // Â â
        return FR | PT | RO;
    case 0x00C3: case 0x00E3: // Ã ã
        return PT;
    case 0x00D5: case 0x00F5: // Õ õ
        return PT | ET;
    case 0x00C5: case 0x00E5: // Å å
        return DA | SV | FI;
    case 0x00C6: case 0x00E6: // Æ æ
        return FR | DA;
    case 0x00D8: case 0x00F8: // Ø ø
        return DA;
    case 0x00C7: case 0x00E7: // Ç ç
        return FR | PT;
    case 0x00DD: case 0x00FD: // Ý ý
        return CS | SK;
    case 0x0152: case 0x0153: case 0x0178: case 0x00FF: // Œ œ Ÿ ÿ
        return FR;
    case 0x0104: case 0x0105: case 0x0118: case 0x0119: // Ą ą Ę ę
        return PL | LT;
    case 0x0106: case 0x0107: // Ć ć
        return PL | HR;
    case 0x0141: case 0x0142: case 0x0143: case 0x0144: case 0x015A: case 0x015B: case 0x0179: case 0x017A: // Ł ł Ń ń Ś ś Ź ź
        return PL;
    case 0x017B: case 0x017C: // Ż ż
        return PL | MT;
    case 0x010A: case 0x010B: case 0x0120: case 0x0121: case 0x0126: case 0x0127: // Ċ ċ Ġ ġ Ħ ħ
        return MT;
    case 0x0102: case 0x0103: case 0x0218: case 0x0219: case 0x021A: case 0x021B: // Ă ă Ș ș Ț ț
        return RO;
    case 0x0150: case 0x0151: case 0x0170: case 0x0171: // Ő ő Ű ű
        return HU;
    case 0x010C: case 0x010D: // Č č
        return CS | SK | HR | SL | LV | LT;
    case 0x0160: case 0x0161: case 0x017D: case 0x017E: // Š š Ž ž
        return CS | SK | HR | SL | FI | ET | LV | LT;
    case 0x010E: case 0x010F: case 0x0147: case 0x0148: case 0x0164: case 0x0165: // Ď ď Ň ň Ť ť
        return CS | SK;
    case 0x011A: case 0x011B: case 0x0158: case 0x0159: case 0x016E: case 0x016F: // Ě ě Ř ř Ů ů
        return CS;
    case 0x0139: case 0x013A: case 0x013D: case 0x013E: case 0x0154: case 0x0155: // Ĺ ĺ Ľ ľ Ŕ ŕ
        return SK;
    case 0x0110: case 0x0111: // Đ đ
        return HR;
    case 0x0100: case 0x0101: case 0x0112: case 0x0113: case 0x0122: case 0x0123: // Ā ā Ē ē Ģ ģ
    case 0x012A: case 0x012B: case 0x0136: case 0x0137: case 0x013B: case 0x013C: // Ī ī Ķ ķ Ļ ļ
    case 0x0145: case 0x0146: // Ņ ņ
        return LV;
    case 0x016A: case 0x016B: // Ū ū
        return LV | LT;
    case 0x0116: case 0x0117: case 0x012E: case 0x012F: case 0x0172: case 0x0173: // Ė ė Į į Ų ų
        return LT;
    default:
        return 0;
    }
}
} // namespace

std::vector<uint16_t> build_disallowed_pieces(const std::vector<std::string> &pieces, LanguageMask mask) {
    std::vector<uint16_t> disallowed;
    if (mask.empty() || mask == LanguageMask::all_supported())
        return disallowed;
    const size_t limit = std::min(pieces.size(), size_t(vocab));
    for (size_t id = 0; id < limit; ++id) {
        const std::string_view p = pieces[id];
        if (is_control_or_byte_piece_allowed(p))
            continue;
        bool ok = true;
        for (size_t i = 0; i < p.size();) {
            const uint32_t cp = next_utf8_cp(p, i);
            if (cp < 0x80)
                continue;
            if ((non_ascii_cp_languages(cp) & mask.bits) == 0) {
                ok = false;
                break;
            }
        }
        if (!ok)
            disallowed.push_back(static_cast<uint16_t>(id));
    }
    return disallowed;
}

std::vector<Token> decode_greedy(const TdtDecoder &d, const float *enc, int t, size_t lanes,
                                 const HotwordTrie *hotwords, PredictorCache *cache, const DecodeStart *start,
                                 const std::vector<uint16_t> *disallowed_pieces) {
    if (!valid_decoder(d))
        throw std::invalid_argument("parakeet: invalid TDT decoder weights");
    if (t < 0 || (t > 0 && !enc))
        throw std::invalid_argument("parakeet: invalid encoder frame buffer");
    if (t > 0 && !all_finite(enc, size_t(t) * size_t(joint_dim)))
        throw std::invalid_argument("parakeet: encoder output must be finite");
    if (start && (start->frame < 0 || start->frame > t))
        throw std::invalid_argument("parakeet: decode start outside the clip");
    Hypothesis hyp;
    Scratch scratch;
    if (cache) {
        // states[0] is what this decode starts from, or the cache was filled by a decode that started elsewhere.
        const auto same_state = [](const PredictorCache::State &a, const PredictorCache::State &b) {
            return std::memcmp(a.h.data(), b.h.data(), sizeof(float) * a.h.size()) == 0 &&
                   std::memcmp(a.c.data(), b.c.data(), sizeof(float) * a.c.size()) == 0;
        };
        const bool kept = start ? cache->continued && !cache->states.empty() &&
                                      same_state(cache->states[0], start->state)
                                : !cache->continued;
        if (!kept) {
            cache->ids.clear();
            cache->states.clear();
            if (start)
                cache->states.push_back(start->state);
            cache->continued = start != nullptr;
        }
    }
    if (start) {
        hyp.net = start->state;
        hyp.stale = false;
        hyp.step = start->frame;
    }
    while (hyp.step < t)
        take(d, hyp, emit_at(d, enc, hyp, scratch, lanes, hotwords, cache, disallowed_pieces), t, hotwords, cache);
    return std::move(hyp.tokens);
}

std::vector<std::string> read_pieces(const std::string &path) {
    std::ifstream file(path);
    if (!file)
        throw std::runtime_error(path + ": cannot open");
    std::vector<std::string> pieces;
    for (std::string line; std::getline(file, line);)
        pieces.push_back(line.substr(0, line.find('\t')));
    if (pieces.size() != size_t(vocab))
        throw std::runtime_error(path + ": expected " + std::to_string(vocab) + " pieces");
    return pieces;
}

bool has_german_or_dutch_markers(const std::vector<std::string> &raw_words) {
    constexpr std::string_view outer = ".,!?;:\"'()[]{}";
    for (std::string_view w : raw_words) {
        // Any Latin-1 umlaut / Eszett UTF-8 sequence (ä, ö, ü, ß, Ä, Ö, Ü) inside the utterance
        for (size_t i = 0; i + 1 < w.size(); ++i) {
            if (static_cast<unsigned char>(w[i]) == 0xC3) {
                const auto b = static_cast<unsigned char>(w[i + 1]);
                if (b == 0xA4 || b == 0xB6 || b == 0xBC || b == 0x9F || b == 0x84 || b == 0x96 || b == 0x9C)
                    return true;
            }
        }
        const size_t first = w.find_first_not_of(outer);
        if (first == std::string_view::npos)
            continue;
        w = w.substr(first, w.find_last_not_of(outer) - first + 1);
        if (w.empty() || w.size() > 12)
            continue;
        std::array<char, 12> low{};
        bool ascii_alpha = true;
        for (size_t i = 0; i < w.size(); ++i) {
            const char c = w[i];
            if (c >= 'A' && c <= 'Z')
                low[i] = char(c - 'A' + 'a');
            else if (c >= 'a' && c <= 'z')
                low[i] = c;
            else {
                ascii_alpha = false;
                break;
            }
        }
        if (!ascii_alpha)
            continue;
        const std::string_view stem(low.data(), w.size());
        for (const std::string_view kw :
             {"der",         "das",     "und",    "wir",   "ich",   "nicht",  "uhr",    "mit",         "von",
              "auf",         "dem",     "den",    "ein",   "eine",  "morgen", "heute",  "bitte",       "bitten",
              "sagte",       "treffen", "bevor",  "neue",  "bahnhof","ist",   "sind",   "hat",         "haben",
              "wird",        "kann",    "muss",   "soll",  "kommt", "geht",   "macht",  "sagt",        "gibt",
              "dein",        "unser",   "aber",   "oder",  "wenn",  "weil",   "noch",   "schon",       "jetzt",
              "auch",        "sehr",    "nein",   "danke", "hallo", "zwei",   "drei",   "vier",        "sechs",
              "sieben",      "acht",    "neun",   "zehn",  "halb",  "het",    "een",
              "voor",        "naar",    "maar",   "niet",  "zijn",  "heeft",  "hebben", "moet",        "komt",
              "gaat",        "goed",    "kantoor","vergadering", "goedemorgen"}) {
            if (stem == kw)
                return true;
        }
    }
    return false;
}

std::vector<Word> detokenize_words(const std::vector<std::string> &pieces, const std::vector<Token> &tokens,
                                   Language language, LanguageMask active_mask) {
    constexpr size_t frame_samples = size_t(hop) * 8; // 1280 samples (80 ms) per encoder frame
    struct RawWord {
        std::string text;
        size_t start_sample = 0;
        size_t end_sample = 0;
        float conf = 1.f;
        float margin = 1.f;
    };
    std::vector<RawWord> raw_words;
    std::string cur;
    size_t cur_start = 0, cur_end = 0;
    double cur_logp = 0.0;
    float cur_margin = 1.f;
    int cur_n = 0;
    const auto flush_word = [&] {
        if (cur.empty())
            return;
        const float conf = std::clamp(cur_n ? float(std::exp(cur_logp / double(cur_n))) : 1.f, 0.f, 1.f);
        raw_words.push_back({well_formed_utf8(cur), cur_start, cur_end, conf, cur_margin});
        cur.clear();
        cur_start = 0;
        cur_end = 0;
        cur_logp = 0.0;
        cur_margin = 1.f;
        cur_n = 0;
    };
    for (const auto &tok : tokens) {
        if (tok.id < 0 || size_t(tok.id) >= pieces.size() || tok.start_frame < 0 || tok.end_frame < tok.start_frame)
            throw std::out_of_range("parakeet: token outside the vocabulary or clip");
        const auto cleaned = decode_piece(pieces[size_t(tok.id)]);
        if (!cleaned)
            continue;
        const size_t start_sample = size_t(tok.start_frame) * frame_samples;
        const size_t end_sample = size_t(tok.end_frame) * frame_samples;
        // Written so that a NaN probability takes the floor as well.
        const double logp = std::log(double(tok.prob >= 1e-6f ? std::min(tok.prob, 1.f) : 1e-6f));
        // NaN takes the floor here too.
        const float margin = tok.margin >= -1.f ? std::min(tok.margin, 1.f) : -1.f;
        bool counted = false;
        for (const char c : *cleaned) {
            if (is_ascii_space(c)) {
                flush_word();
                counted = false;
            } else {
                // Punctuation has no sound of its own: TDT often emits '.' or '?' at the end of a trailing pause
                // seconds after the word finished, while the spoken word ends at its last non-punctuation token.
                // A closing quote or bracket attached to a word comes with that punctuation and is as silent.
                const bool mark = c == '.' || c == ',' || c == '!' || c == '?' || c == ';' || c == ':' ||
                                  (!cur.empty() && (c == '"' || c == '\'' || c == ')' || c == ']'));
                if (cur.empty())
                    cur_start = start_sample;
                if (cur.empty() || !mark)
                    cur_end = end_sample;
                cur += c;
                if (!counted) {
                    cur_logp += logp;
                    cur_margin = std::min(cur_margin, margin);
                    ++cur_n;
                    counted = true;
                }
            }
        }
    }
    flush_word();

    Language eff_lang = language;
    if (eff_lang == Language::detect) {
        if (const auto single = active_mask.single_language()) {
            eff_lang = *single;
        } else if ((active_mask.contains(Language::de) || active_mask.contains(Language::nl)) && !raw_words.empty()) {
            std::vector<std::string> texts;
            texts.reserve(raw_words.size());
            for (const auto &rw : raw_words)
                texts.push_back(rw.text);
            if (has_german_or_dutch_markers(texts))
                eff_lang = active_mask.contains(Language::de) ? Language::de : Language::nl;
        }
    }

    std::vector<Word> words;
    words.reserve(raw_words.size());
    for (size_t idx = 0; idx < raw_words.size(); ++idx) {
        auto &rw = raw_words[idx];
        const bool after_digit = !words.empty() && !words.back().text.empty() &&
                                 std::isdigit(static_cast<unsigned char>(words.back().text.back()));
        // Protect German time preposition "Um 5" / "um 14:30" (no pause comma on "um") when auto-detecting short clips.
        const bool bare_um_before_digit =
            eff_lang == Language::detect && (rw.text == "um" || rw.text == "Um") && idx + 1 < raw_words.size() &&
            !raw_words[idx + 1].text.empty() &&
            std::isdigit(static_cast<unsigned char>(raw_words[idx + 1].text.front()));
        if (bare_um_before_digit || !is_hesitation(rw.text, rw.conf, rw.margin, eff_lang, after_digit))
            words.push_back({std::move(rw.text), rw.start_sample, rw.end_sample, rw.conf, rw.margin});
    }
    return words;
}

std::string join_words(const std::vector<Word> &words) {
    std::string text;
    for (const auto &w : words) {
        if (!text.empty())
            text += ' ';
        text += w.text;
    }
    return text;
}

} // namespace dictate::parakeet
