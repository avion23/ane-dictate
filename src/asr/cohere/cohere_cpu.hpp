#pragma once
#include "ane/fp16.hpp"
#include "ane/safetensors.hpp"
#include "asr/cohere/cohere_kernels.hpp"
#include "asr/dsp_frontend.hpp"
#include "asr/int8_gemv.hpp"
#include "asr/transcriber.hpp"
#include "core/types.hpp"

#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <unordered_map>
#include <utility>
#include <vector>

namespace dictate::cohere {

using MappedFile = ane_io::MappedFile;

// Symmetric quantized matrix [rows][cols] supporting both zero-copy mmap views (owned_w empty, w_ptr into
// MappedFile) and heap-owned matrices (synthetic tests / legacy v1 bundles).
template <class TWeight, class TScale, class TMatrix, class TView> struct CohereMatrix {
    std::vector<TWeight> owned_w;
    const TWeight *w_ptr = nullptr;
    std::vector<TScale> scale;         // owned scales (synthetic / v1 / unaligned mmap fallback)
    const TScale *scale_ptr = nullptr; // zero-copy aligned mmap scales when scale is empty
    std::vector<float> bias;
    size_t rows = 0, cols = 0;

    CohereMatrix() = default;
    CohereMatrix(TMatrix m)
        : owned_w(std::move(m.w)), w_ptr(nullptr), scale(std::move(m.scale)), scale_ptr(nullptr),
          bias(std::move(m.bias)), rows(m.rows), cols(m.cols) {}
    CohereMatrix &operator=(TMatrix m) {
        owned_w = std::move(m.w);
        w_ptr = nullptr;
        scale = std::move(m.scale);
        scale_ptr = nullptr;
        bias = std::move(m.bias);
        rows = m.rows;
        cols = m.cols;
        return *this;
    }

    const TWeight *weights() const noexcept { return owned_w.empty() ? w_ptr : owned_w.data(); }
    const TScale *scales() const noexcept { return scale.empty() ? scale_ptr : scale.data(); }
    bool is_mapped_weights() const noexcept { return owned_w.empty() && w_ptr != nullptr; }
    TView view() const noexcept {
        return TView(weights(), scales(), bias.empty() ? nullptr : bias.data(), rows, cols);
    }
};

using CohereMatrix8 = CohereMatrix<int8_t, float, simd::Matrix8, simd::Matrix8View>;
using CohereMatrix4 = CohereMatrix<uint8_t, float16_t, simd::Matrix4, simd::Matrix4View>;

// Block-64 1-Bit SVID+FBI matrix supporting zero-copy mmap views (.w1/.s1/.b1/.g1) and heap-owned matrices.
struct CohereMatrix1 {
    std::vector<uint8_t> owned_w;
    const uint8_t *w_ptr = nullptr;
    std::vector<float16_t> scale;
    const float16_t *scale_ptr = nullptr;
    std::vector<float16_t> mean;
    const float16_t *mean_ptr = nullptr;
    std::vector<float16_t> col_gain;
    const float16_t *col_gain_ptr = nullptr;
    std::vector<float> bias;
    size_t rows = 0, cols = 0;

    CohereMatrix1() = default;
    CohereMatrix1(simd::Matrix1 m)
        : owned_w(std::move(m.w)), w_ptr(nullptr), scale(std::move(m.scale)), scale_ptr(nullptr),
          mean(std::move(m.mean)), mean_ptr(nullptr), col_gain(std::move(m.col_gain)), col_gain_ptr(nullptr),
          bias(std::move(m.bias)), rows(m.rows), cols(m.cols) {}
    CohereMatrix1 &operator=(simd::Matrix1 m) {
        owned_w = std::move(m.w);
        w_ptr = nullptr;
        scale = std::move(m.scale);
        scale_ptr = nullptr;
        mean = std::move(m.mean);
        mean_ptr = nullptr;
        col_gain = std::move(m.col_gain);
        col_gain_ptr = nullptr;
        bias = std::move(m.bias);
        rows = m.rows;
        cols = m.cols;
        return *this;
    }

    const uint8_t *weights() const noexcept { return owned_w.empty() ? w_ptr : owned_w.data(); }
    const float16_t *scales() const noexcept { return scale.empty() ? scale_ptr : scale.data(); }
    const float16_t *means() const noexcept { return mean.empty() ? mean_ptr : mean.data(); }
    const float16_t *col_gains() const noexcept { return col_gain.empty() ? col_gain_ptr : col_gain.data(); }
    bool is_mapped_weights() const noexcept { return owned_w.empty() && w_ptr != nullptr; }
    simd::Matrix1View view() const noexcept {
        return simd::Matrix1View(weights(), scales(), means(), col_gains(), bias.empty() ? nullptr : bias.data(), rows,
                                 cols);
    }
};

// Exhaustive tagged linear weight matrix (I8 per-row, Q4 block-64, or W1A5 block-64 SVID+FBI) with zero virtual dispatch.
struct CohereLinear {
    enum class Kind : uint8_t { i8, q4, w1 };
    Kind kind = Kind::i8;
    CohereMatrix8 m8;
    CohereMatrix4 m4;
    CohereMatrix1 m1;

    CohereLinear() = default;
    CohereLinear(CohereMatrix8 m) : kind(Kind::i8), m8(std::move(m)) {}
    CohereLinear(simd::Matrix8 m) : kind(Kind::i8), m8(std::move(m)) {}
    CohereLinear(CohereMatrix4 m) : kind(Kind::q4), m4(std::move(m)) {}
    CohereLinear(simd::Matrix4 m) : kind(Kind::q4), m4(std::move(m)) {}
    CohereLinear(CohereMatrix1 m) : kind(Kind::w1), m1(std::move(m)) {}
    CohereLinear(simd::Matrix1 m) : kind(Kind::w1), m1(std::move(m)) {}

    CohereLinear &operator=(CohereMatrix8 m) {
        kind = Kind::i8;
        m8 = std::move(m);
        m4 = CohereMatrix4{};
        m1 = CohereMatrix1{};
        return *this;
    }
    CohereLinear &operator=(simd::Matrix8 m) {
        kind = Kind::i8;
        m8 = std::move(m);
        m4 = CohereMatrix4{};
        m1 = CohereMatrix1{};
        return *this;
    }
    CohereLinear &operator=(CohereMatrix4 m) {
        kind = Kind::q4;
        m4 = std::move(m);
        m8 = CohereMatrix8{};
        m1 = CohereMatrix1{};
        return *this;
    }
    CohereLinear &operator=(simd::Matrix4 m) {
        kind = Kind::q4;
        m4 = std::move(m);
        m8 = CohereMatrix8{};
        m1 = CohereMatrix1{};
        return *this;
    }
    CohereLinear &operator=(CohereMatrix1 m) {
        kind = Kind::w1;
        m1 = std::move(m);
        m8 = CohereMatrix8{};
        m4 = CohereMatrix4{};
        return *this;
    }
    CohereLinear &operator=(simd::Matrix1 m) {
        kind = Kind::w1;
        m1 = std::move(m);
        m8 = CohereMatrix8{};
        m4 = CohereMatrix4{};
        return *this;
    }

    bool is_mapped_weights() const noexcept {
        switch (kind) {
        case Kind::i8:
            return m8.is_mapped_weights();
        case Kind::q4:
            return m4.is_mapped_weights();
        case Kind::w1:
            return m1.is_mapped_weights();
        }
    }
};

// Strips synthetic trailing exact-0.0f digital landing pads (>= n_fft = 512 samples, e.g. LiveStream's 240 ms pad)
// so active-audio silence gates, cold-onset Bayes checks, and PrefixDraftCache see true spoken duration.
constexpr size_t trim_trailing_zero_pad(const float *samples, size_t n) noexcept {
    if (!samples || n <= size_t(n_fft))
        return n;
    size_t end = n;
    while (end > 0 && samples[end - 1] == 0.f)
        --end;
    if (end == 0)
        return 0;
    if (n - end < size_t(n_fft))
        return n;
    return end > size_t(2 * hop) ? end : size_t(2 * hop);
}

// Data-oriented flat string table: packs all token slices into one contiguous byte arena + uint32_t offset array
// (2 heap allocations instead of N std::string headers/allocations, cache-line contiguous during decode, O(1) free).
class PackedStringTable {
    std::vector<char> bytes_;
    std::vector<uint32_t> offsets_;

  public:
    struct EntryRef {
        PackedStringTable *table = nullptr;
        size_t idx = 0;

        operator std::string_view() const noexcept { return table->view(idx); }
        EntryRef &operator=(std::string_view sv) {
            table->set(idx, sv);
            return *this;
        }
        EntryRef &operator=(const EntryRef &o) {
            if (this != &o)
                table->set(idx, std::string_view(o));
            return *this;
        }
        size_t size() const noexcept { return table->view(idx).size(); }
        bool empty() const noexcept { return table->view(idx).empty(); }
        const char *data() const noexcept { return table->view(idx).data(); }
        char operator[](size_t i) const noexcept { return table->view(idx)[i]; }

        friend bool operator==(EntryRef a, std::string_view b) noexcept { return std::string_view(a) == b; }
        friend bool operator==(std::string_view a, EntryRef b) noexcept { return a == std::string_view(b); }
        friend bool operator!=(EntryRef a, std::string_view b) noexcept { return std::string_view(a) != b; }
        friend bool operator!=(std::string_view a, EntryRef b) noexcept { return a != std::string_view(b); }
    };

    size_t size() const noexcept { return offsets_.empty() ? 0 : (offsets_.size() - 1); }
    bool empty() const noexcept { return size() == 0; }
    size_t arena_bytes() const noexcept { return bytes_.size(); }
    const char *bytes_data() const noexcept { return bytes_.data(); }
    const uint32_t *offsets_data() const noexcept { return offsets_.data(); }

    void clear() noexcept {
        std::vector<char>().swap(bytes_);
        std::vector<uint32_t>().swap(offsets_);
    }

    void reserve(size_t count, size_t byte_cap) {
        offsets_.reserve(count + 1);
        bytes_.reserve(byte_cap);
    }

    void push_back(std::string_view sv) {
        if (offsets_.empty())
            offsets_.push_back(0);
        if (sv.size() > size_t(std::numeric_limits<uint32_t>::max()) - bytes_.size())
            throw std::overflow_error("cohere: PackedStringTable arena exceeds 4 GiB");
        bytes_.insert(bytes_.end(), sv.data(), sv.data() + sv.size());
        offsets_.push_back(static_cast<uint32_t>(bytes_.size()));
    }

    void assign(size_t count, std::string_view sv) {
        bytes_.clear();
        offsets_.clear();
        if (count == 0)
            return;
        if (sv.size() > size_t(std::numeric_limits<uint32_t>::max()) / count)
            throw std::overflow_error("cohere: PackedStringTable assign exceeds 4 GiB");
        const size_t total = count * sv.size();
        bytes_.resize(total);
        offsets_.resize(count + 1);
        offsets_[0] = 0;
        for (size_t i = 0; i < count; ++i) {
            if (!sv.empty())
                std::memcpy(bytes_.data() + i * sv.size(), sv.data(), sv.size());
            offsets_[i + 1] = static_cast<uint32_t>((i + 1) * sv.size());
        }
    }

    std::string_view view(size_t idx) const noexcept {
        const uint32_t b = offsets_[idx];
        const uint32_t e = offsets_[idx + 1];
        return std::string_view(bytes_.data() + b, size_t(e - b));
    }

    void set(size_t idx, std::string_view sv) {
        if (idx >= size())
            throw std::out_of_range("cohere: PackedStringTable index out of range");
        const uint32_t b = offsets_[idx];
        const uint32_t e = offsets_[idx + 1];
        const size_t old_len = size_t(e - b);
        const size_t new_len = sv.size();
        if (new_len == old_len) {
            if (new_len > 0)
                std::memcpy(bytes_.data() + b, sv.data(), new_len);
            return;
        }
        if (new_len > old_len) {
            const size_t delta = new_len - old_len;
            if (delta > size_t(std::numeric_limits<uint32_t>::max()) - bytes_.size())
                throw std::overflow_error("cohere: PackedStringTable set exceeds 4 GiB");
            bytes_.insert(bytes_.begin() + std::ptrdiff_t(e), delta, char(0));
            std::memcpy(bytes_.data() + b, sv.data(), new_len);
            for (size_t k = idx + 1; k < offsets_.size(); ++k)
                offsets_[k] += static_cast<uint32_t>(delta);
        } else {
            const size_t delta = old_len - new_len;
            if (new_len > 0)
                std::memcpy(bytes_.data() + b, sv.data(), new_len);
            bytes_.erase(bytes_.begin() + std::ptrdiff_t(b + new_len), bytes_.begin() + std::ptrdiff_t(e));
            for (size_t k = idx + 1; k < offsets_.size(); ++k)
                offsets_[k] -= static_cast<uint32_t>(delta);
        }
    }

    std::string_view operator[](size_t idx) const noexcept { return view(idx); }
    EntryRef operator[](size_t idx) noexcept { return EntryRef{this, idx}; }
};

struct CohereVocab {
    int enc_hidden = 768;
    int enc_layers = 24;
    int enc_heads = 8;
    int dec_hidden = 1024;
    int dec_layers = 4;
    int dec_q_heads = 8;
    int dec_kv_heads = 4;
    int dec_head_dim = 128;
    int dec_ffn = 3072;
    int dec_vocab = 16384;
    float rms_norm_eps = 2.44140625e-10f;
    float rope_theta = 10000.0f;
    int eos_id = -1;
    int nospeech_id = -1;
    int max_length = 512;

    std::array<int, language_codes.size()> lang_token_ids; // O(1) lookup for <|xx|> control token IDs (-1 if missing)
    std::unordered_map<std::string, int> control_ids;
    std::vector<uint8_t> is_special;         // [dec_vocab], 1 if special token
    std::array<int, 256> byte_fallback_ids;  // token ID of <0xNN> byte piece, or -1
    PackedStringTable raw_pieces;            // transient validation table (freed after load_cohere_vocab)
    PackedStringTable decoded_bytes;         // [dec_vocab], contiguous UTF-8 byte arena (<0xNN> -> raw byte, U+2581 -> ' ')

    CohereVocab() {
        lang_token_ids.fill(-1);
        byte_fallback_ids.fill(-1);
    }

    // Builds the deterministic 6-token CohereAsrV2Processor prompt prefix.
    std::array<int, 6> build_prompt(Language language, bool clean = true, bool punctuate = true) const;
};

CohereVocab load_cohere_vocab(const std::string &json_path);

struct HotwordEntry {
    std::string phrase;
    float boost = 0.f; // <= 0 uses VocabConfig::default_boost
};

struct ReplacementRule {
    std::vector<std::string> pattern;
    std::string replacement;
};

struct VocabConfig {
    float default_boost = 3.0f;
    std::vector<HotwordEntry> hotwords;
    std::vector<ReplacementRule> replacements;

    bool empty() const noexcept { return hotwords.empty() && replacements.empty(); }
};

VocabConfig parse_vocab_config(std::string_view content, std::string_view origin = "vocab");
VocabConfig load_vocab_config(const std::string &path);

// Aho-Corasick token-level shallow-fusion hotword trie + Unicode spoken->canonical phrase replacement table.
class CohereHotwordTrie {
  public:
    struct Boost {
        int token_id = 0;
        float delta = 0.f;
    };

    CohereHotwordTrie() = default;
    CohereHotwordTrie(const VocabConfig &cfg, const CohereVocab &vocab);

    bool empty() const noexcept { return nodes_.size() <= 1 && replacements_.empty(); }
    bool has_trie() const noexcept { return nodes_.size() > 1; }
    size_t pattern_count() const noexcept { return pattern_count_; }
    size_t replacement_count() const noexcept { return replacements_.size(); }

    size_t collect_boosts(int state, Boost *out, size_t cap) const noexcept;
    int advance(int state, int token_id) const noexcept;
    size_t count_matches(const int *token_ids, size_t count) const noexcept;
    size_t apply_replacements(std::vector<Word> &words) const;

    static std::vector<int> encode_phrase(std::string_view phrase, const CohereVocab &vocab);

  private:
    struct Edge {
        int token_id = 0;
        int next_state = 0;
    };
    struct Node {
        std::vector<Edge> edges;
        int fail = 0;
        float step_boost = 0.f;
        uint16_t depth = 0;
        bool terminal = false;
    };

    std::vector<Node> nodes_;
    std::vector<ReplacementRule> replacements_;
    size_t pattern_count_ = 0;
};

// Uninitialized mmap-backed allocator (>= 256 KiB via MAP_ANON, unmapped immediately on deallocate) so large
// transient Cohere scratch arenas neither trigger MALLOC_LARGE cache retention nor fault untouched tail pages.
template <typename T> struct ScratchAllocator {
    static_assert(std::is_trivially_default_constructible_v<T> && std::is_trivially_destructible_v<T> &&
                      alignof(T) <= __STDCPP_DEFAULT_NEW_ALIGNMENT__,
                  "ScratchAllocator requires trivial types with default-new alignment");
    using value_type = T;
    static constexpr size_t mmap_threshold_bytes = size_t(256) << 10;

    ScratchAllocator() noexcept = default;
    template <typename U> ScratchAllocator(const ScratchAllocator<U> &) noexcept {}

    static constexpr bool use_mmap_for(size_t bytes) noexcept {
#if defined(__SANITIZE_ADDRESS__)
        (void)bytes;
        return false;
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
        (void)bytes;
        return false;
#else
        return bytes >= mmap_threshold_bytes;
#endif
#else
        return bytes >= mmap_threshold_bytes;
#endif
    }

    T *allocate(size_t n) {
        if (n > std::numeric_limits<size_t>::max() / sizeof(T))
            throw std::bad_alloc();
        const size_t bytes = n * sizeof(T);
        if (use_mmap_for(bytes)) {
            void *p = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
            if (p == MAP_FAILED)
                throw std::bad_alloc();
            return static_cast<T *>(p);
        }
        return static_cast<T *>(::operator new(bytes));
    }

    void deallocate(T *p, size_t n) noexcept {
        if (!p)
            return;
        const size_t bytes = n * sizeof(T);
        if (use_mmap_for(bytes)) {
            ::munmap(p, bytes);
            return;
        }
        ::operator delete(p);
    }

    template <typename U> void construct(U *) noexcept {}
    template <typename U, typename... Args> void construct(U *p, Args &&...args) {
        ::new (static_cast<void *>(p)) U(std::forward<Args>(args)...);
    }

    template <typename U> bool operator==(const ScratchAllocator<U> &) const noexcept { return true; }
    template <typename U> bool operator!=(const ScratchAllocator<U> &) const noexcept { return false; }
};

template <typename T> using ScratchVec = std::vector<T, ScratchAllocator<T>>;

// Typed view over mmap/new byte storage allowing zero-copy O(1) std::swap aliasing across disjoint phases
// with distinct element widths (e.g. FP32 subsampling arenas shared with FP16 decoder self-KV cache).
template <typename T> struct SharedScratchVec {
    static_assert(std::is_trivially_copyable_v<T> && alignof(T) <= __STDCPP_DEFAULT_NEW_ALIGNMENT__,
                  "SharedScratchVec requires trivially copyable types within default-new alignment");
    using value_type = T;
    ScratchVec<uint8_t> raw;

    T *data() noexcept {
        assert(raw.empty() || (reinterpret_cast<uintptr_t>(raw.data()) % alignof(T)) == 0);
        return reinterpret_cast<T *>(raw.data());
    }
    const T *data() const noexcept {
        assert(raw.empty() || (reinterpret_cast<uintptr_t>(raw.data()) % alignof(T)) == 0);
        return reinterpret_cast<const T *>(raw.data());
    }
    T &operator[](size_t i) noexcept { return data()[i]; }
    const T &operator[](size_t i) const noexcept { return data()[i]; }
    size_t size() const noexcept { return raw.size() / sizeof(T); }
    size_t capacity() const noexcept { return raw.capacity() / sizeof(T); }
    size_t capacity_bytes() const noexcept { return raw.capacity(); }
    bool empty() const noexcept { return size() == 0; }
    void clear() noexcept { raw.clear(); }
    void reserve(size_t n) {
        if (n > std::numeric_limits<size_t>::max() / sizeof(T))
            throw std::bad_alloc();
        raw.reserve(n * sizeof(T));
    }
    void resize(size_t n) {
        if (n > std::numeric_limits<size_t>::max() / sizeof(T))
            throw std::bad_alloc();
        raw.resize(n * sizeof(T));
    }
};

struct CohereMelScratch {
    std::vector<float> padded;
    std::vector<float> mel_mf;
    std::vector<float> mel;
    std::vector<float> prev_samples;
    const float *prev_fb = nullptr;
    const float *prev_hann = nullptr;
    int prev_len = 0;
    int cached_frames = 0;
    size_t last_prefix_same = 0;

    size_t capacity_bytes() const noexcept;
    void trim() noexcept;
};

struct CohereMelFrontend {
    CohereMelFrontend() = default;
    CohereMelFrontend(std::vector<float> fb, const std::vector<float> &win400);

    const std::vector<float> &filterbank() const noexcept { return filterbank_; }
    const std::vector<float> &hann512() const noexcept { return hann512_; }

    // Computes Bessel-standardized log-mel [frames][128] (frames = n / 160; 0 if n < 320).
    const std::vector<float> &compute(const float *samples, int n, int &out_frames, CohereMelScratch &sc) const;

  private:
    std::vector<float> filterbank_; // [128][257]
    std::vector<float> hann512_;    // [512], 400-sample Hann centered at [56..456)
    std::shared_ptr<const dsp::FftSetup512> fft_setup_;
    size_t stft_lanes_ = 1;
    dsp::MelCacheKey cache_key_{};  // precomputed once at construction (immutable weights)
    std::array<dsp::MelBandSpan, dsp::mel_bands> band_spans_{}; // precomputed nonzero 4-bin spans per mel band
};

struct CohereSubsampling {
    struct Scratch {
        SharedScratchVec<float> a;     // [256 * hw2] (x2) and reused for feat [4096 * h3]
        SharedScratchVec<float> block; // tiled col / per-lane L2-hot blocks / x5 / FP16->FP32 out_w tile
        std::vector<float> planar;     // [enc_hidden][out_t]

        size_t capacity_bytes() const noexcept;
        void trim() noexcept;
    };

    int enc_hidden = 768;
    std::shared_ptr<const MappedFile> mapped_file; // keeps zero-copy out_w_f16_ptr alive
    std::vector<float> c0_wb;        // [256][10] (9 taps + bias)
    std::vector<float> dw1_w, dw1_b; // [256][9], [256]
    std::vector<float> pw1_w, pw1_b; // [256][256], [256]
    std::vector<float> dw2_w, dw2_b; // [256][9], [256]
    std::vector<float> pw2_w, pw2_b; // [256][256], [256]
    std::vector<float> out_w, out_b; // out_w: F32 fallback (synthetic / v1); empty when out_w_f16 is active
    const float16_t *out_w_f16_ptr = nullptr; // zero-copy mmap FP16 view [enc_hidden][4096]
    std::vector<float16_t> out_w_f16;         // alignment fallback if mmap offset % 2 != 0
    size_t stem_lanes = 0;                    // precomputed P-core lane count (0 falls back to simd::perf_lanes())

    const float16_t *out_weights_f16() const noexcept { return out_w_f16.empty() ? out_w_f16_ptr : out_w_f16.data(); }
    size_t heap_weight_bytes() const noexcept;

    const std::vector<float> &run(const float *mel, int frames, Scratch &sc, int &out_t,
                                  simd::LaneTeam *team = nullptr) const;
};

struct CohereDecoderLayer {
    std::vector<float> self_norm; // [dec_hidden]
    CohereLinear self_qkv;        // [(q_heads + 2 * kv_heads) * head_dim, dec_hidden]
    CohereLinear self_o;          // [dec_hidden, q_heads * head_dim]
    std::vector<float> self_qn;   // [head_dim]
    std::vector<float> self_kn;   // [head_dim]

    std::vector<float> cross_norm; // [dec_hidden]
    CohereLinear cross_q;          // [q_heads * head_dim, dec_hidden]
    CohereLinear cross_kv;         // [2 * q_heads * head_dim, enc_hidden] (absorbs encoder_bridge)
    CohereLinear cross_o;          // [dec_hidden, q_heads * head_dim]
    std::vector<float> cross_qn;   // [head_dim]
    std::vector<float> cross_kn;   // [head_dim]

    std::vector<float> ffn_norm; // [dec_hidden]
    CohereLinear ffn_gu;         // [2 * dec_ffn, dec_hidden]
    CohereLinear ffn_down;       // [dec_hidden, dec_ffn]
};

enum class DraftMode : uint8_t { none, prefix_and_suffix, suffix_only };

struct SuffixDraftConfig {
    int max_k = 0;
    int dec_vocab = 0;
    int eos_id = -1;
    int nospeech_id = -1;
};

struct SuffixDraftState {
    size_t cursor = 0;
    uint8_t consec_misses = 0;
    uint8_t full_accept_streak = 0;
    bool has_cursor = false;
};

struct SuffixDraftProposal {
    const int *tokens = nullptr;
    int count = 0;
    int match_len = 0;   // 1, 2, or 3 (0 if no match)
    size_t next_pos = 0; // pool index of tokens[0]
};

size_t detect_left_trim_shift(const float *prev, size_t prev_len, const float *cur, size_t cur_len) noexcept;
SuffixDraftProposal propose_suffix_draft(const int *gen_ids, size_t gen_len, const int *pool, size_t pool_len,
                                         SuffixDraftConfig cfg, SuffixDraftState state) noexcept;
void advance_suffix_draft_state(SuffixDraftState &state, const SuffixDraftProposal &prop, size_t accepted,
                                size_t pool_len) noexcept;

class CohereDecoder {
  public:
    struct SpecialEmbedTable {
        std::vector<uint16_t> ids; // sorted token IDs (trained control/language + unklang tokens)
        std::vector<float> vecs;   // [ids.size() * dec_hidden] exact FP32 rows (~86 KB)
    };

    struct Scratch {
        ScratchVec<float16_t> cross_k;       // [layers][q_heads][valid_t][head_dim] (IEEE binary16)
        ScratchVec<float16_t> cross_v;       // [layers][q_heads][valid_t][head_dim] (IEEE binary16)
        SharedScratchVec<float16_t> self_k;  // [layers][kv_heads][max_pos][head_dim] (IEEE binary16)
        SharedScratchVec<float16_t> self_v;  // [layers][kv_heads][max_pos][head_dim] (IEEE binary16)
        ScratchVec<float> logits;        // [verif_cap * dec_vocab] (reused in Phase 1 as cross_kv workspace)
        std::vector<float> scores;       // [max_pos] self-attention score slice
        std::vector<float> cross_scores; // [q_heads][align_up_32(valid_t)] per-head cross-attn scores
        std::vector<float> cos_tab;      // [head_dim] fallback [cos(hd/2), sin(hd/2)] when rope_cos is empty
        ScratchVec<int8_t> q_buf;        // [max(pf_cap * max(dec_hidden, dec_ffn), valid_t * enc_hidden)]
        ScratchVec<int8_t> xp_buf;       // 128 B-aligned caller scratch for pre-packed FEAT_I8MM 2x8 Q4_b64 x panels
        std::vector<float> pf_s;         // [pf_cap * act_blocks(max(dec_hidden, dec_ffn))] block-64 INT8 scales
        std::vector<int32_t> pf_b8;      // [max(pf_cap * max_pf_blocks, valid_t * enc_blocks)] block-64 Q4 x_bias8
        std::vector<float> pf_x;         // [pf_cap * dec_hidden] span residual hidden states
        std::vector<float> attn_cat;     // [pf_cap * dec_hidden] multi-head attention output
        ScratchVec<float> pf_gu;         // [pf_cap * max(2*dec_ffn, qkv_dim, dec_hidden)] shared intra-layer FP32 buf
        ScratchVec<float> token_attn;    // [max_gen * valid_t] flat SoA L2 cross-attention per generated step
        std::vector<int> history;        // [max_pos]
        std::vector<int> gen_ids;        // [max_gen]
        std::vector<float> gen_probs;    // [max_gen]
        std::vector<float> gen_margins;  // [max_gen]
        std::vector<double> dp;          // [words * f_cap]
        std::vector<int> back;           // [words * f_cap]
        std::vector<int> onset_f;        // [words]
        std::vector<float> frame_attn;   // [valid_t] max L2 cross-attention mass across lexical steps
        std::vector<float> l0_prompt_x;     // [6 * dec_hidden] cached post-L0 self-attn 6-token prompt residual
        std::vector<float> l0_prompt_cq;    // [6 * dec_q_heads * head_dim] cached post-cross_qn L0 prompt cross-Q
        std::vector<float16_t> l0_prompt_k; // [kv_heads][6][head_dim] cached post-RoPE L0 prompt self-attn K (FP16)
        std::vector<float16_t> l0_prompt_v; // [kv_heads][6][head_dim] cached L0 prompt self-attn V (FP16)
        std::vector<LogitSummary> logit_tiles; // [n_logit_tiles * verif_cap] canonical 128-row tile summaries
        // Lazy reusable micro-beam search scratch (allocated only when beam search actually triggers).
        ScratchVec<float16_t> beam_self_k; // [kMaxBeamWidth][layers][kv_heads][max_pos][head_dim]
        ScratchVec<float16_t> beam_self_v; // [kMaxBeamWidth][layers][kv_heads][max_pos][head_dim]
        ScratchVec<float> beam_token_attn; // [kMaxBeamWidth][max_gen][valid_t]
        ScratchVec<float> beam_logits;     // [kMaxBeamWidth][dec_vocab]
        std::vector<int> beam_gen_ids;     // [kMaxBeamWidth * max_gen]
        std::vector<float> beam_gen_probs; // [kMaxBeamWidth * max_gen]
        std::vector<float> beam_gen_margins; // [kMaxBeamWidth * max_gen]
        std::vector<float> pos5_embed;     // [dec_hidden] cached position-5 embedding (incl. soft language blend)
        std::vector<int> beam_greedy_ids;  // [max_gen] snapshot of greedy ids for beam_changed detection
        std::vector<int> beam_fin_ids;     // [kMaxBeamWidth * max_gen] finished beam ids
        std::vector<float> beam_fin_probs; // [kMaxBeamWidth * max_gen] finished beam probs
        std::vector<float> beam_fin_margins; // [kMaxBeamWidth * max_gen] finished beam margins
        std::vector<float> beam_fin_attn;  // [kMaxBeamWidth * max_gen * valid_t] finished beam alignment attn
        const CohereDecoder *cached_cross_kv_owner = nullptr;
        uint64_t cached_cross_kv_epoch = 0;
        int cached_cross_kv_valid_t = 0;
        const CohereDecoder *cached_l0_prompt_owner = nullptr;
        std::array<int, 6> cached_l0_prompt_ids{{-1, -1, -1, -1, -1, -1}};
        LanguageMask cached_l0_active_languages = LanguageMask::all_supported();
        bool has_cached_l0_prompt = false;
        size_t hotword_hits = 0;         // terminal hotword trie matches in finalized gen_ids
        size_t draft_offered = 0;        // speculative draft tokens offered in batched prefill
        size_t draft_accepted = 0;       // speculative draft tokens matching greedy argmax
        size_t suffix_draft_offered = 0; // speculative draft tokens offered during Step-3 suffix continuation
        size_t suffix_draft_accepted = 0; // Step-3 suffix draft tokens matching greedy argmax
        float draft_accept_ema = 1.0f;   // EMA of recent draft_accepted / draft_offered for adaptive draft_len cap
        size_t decoder_steps = 0;        // forward step_span invocations (1 prefill/verify + autoregressive steps)
        size_t cross_kv_reuses = 0;      // 1 when precomputed cross_k/cross_v matched enc_epoch
        size_t l0_prompt_reuses = 0;     // 1 when L0 fixed-prompt self-attention K/V cache hit
        size_t beam_triggered = 0;       // 1 when uncertainty-gated micro-beam search executed
        size_t beam_changed = 0;         // 1 when micro-beam search replaced the greedy token sequence

        size_t capacity_bytes() const noexcept;
        void trim() noexcept;
    };

    std::shared_ptr<const MappedFile> mapped_file; // keeps zero-copy Matrix8 mmap views alive
    CohereVocab vocab;
    SpecialEmbedTable special_embeds; // exact FP32 rows for high-kurtosis prompt/special tokens (~86 KB)
    CohereMatrix8 lm_head;            // [dec_vocab, dec_hidden] tied INT8 output projection & fallback embedding
    std::vector<float> final_norm;    // [dec_hidden]
    std::vector<CohereDecoderLayer> layers;
    std::vector<float> rope_inv_freq; // [head_dim / 2]
    std::vector<float> rope_cos;      // [max_length * (head_dim / 2)] precomputed at load
    std::vector<float> rope_sin;      // [max_length * (head_dim / 2)] precomputed at load

    // Loads embedding vector for `tok_id` into dst[dec_hidden]: exact FP32 if in special_embeds, else NEON Q8 dequant.
    void lookup_embedding(int tok_id, float *dst) const;

    // Exact resident weight accounting (used by memory-amplification Eternal Law tests).
    size_t quantized_weight_bytes() const;
    size_t total_weight_bytes() const;
    size_t heap_weight_bytes() const;

    // Greedy autoregressive decode over row-major enc_row [valid_t][enc_hidden], returning words with
    // per-word confidence, top1-top2 margin, and monotonic L2 cross-attention acoustic [start_sample, end_sample].
    // When optional `draft_ids[0..draft_count)` is supplied (e.g. previous live tick's tokens over a shared audio
    // prefix), verifies the draft causally in a single batched Matrix8 gemm8 pass with bit-identical greedy output.
    std::vector<Word> decode(const float *enc_row, int valid_t, size_t n_samples, Language language,
                             bool clean_mode, size_t lanes, Scratch &sc, const int *draft_ids = nullptr,
                             size_t draft_count = 0, size_t active_samples = 0,
                             const CohereHotwordTrie *hotwords = nullptr, uint64_t enc_epoch = 0,
                             LanguageMask active_languages = LanguageMask::all_supported(),
                             BeamConfig beam_cfg = {}, DraftMode draft_mode = DraftMode::prefix_and_suffix) const;

    // Read-only introspection for verifying RAII worker-team reuse across repeated decodes.
    const simd::LaneTeam *persistent_team() const { return team_.get(); }
    // Pre-spawns the lock-free worker team off the first-utterance critical path.
    void warm_team(size_t lanes) const;
    // Ensures and returns the persistent worker team for shared frontend/decoder execution.
    simd::LaneTeam *mutable_team(size_t lanes) const;
    // Releases idle worker threads (~2.5 MB thread stacks); lazily recreated on next decode().
    void trim_team() noexcept { team_.reset(); }

  private:
    mutable std::unique_ptr<simd::LaneTeam> team_;
};

struct CohereCpuHead {
    std::shared_ptr<const MappedFile> mapped_file;
    CohereMelFrontend mel;
    CohereSubsampling sub;
    CohereDecoder decoder;
};

CohereCpuHead load_cohere_cpu_head(const std::string &safetensors_path, CohereVocab vocab, bool prewarm_team = false);

class CohereBackend : public Transcriber {
  public:
    void set_vocab(const std::string &vocab_path) override;
    void set_active_languages(LanguageMask mask) final;
    void set_clean_mode(bool clean) final { clean_mode_ = clean; }
    void set_beam_config(BeamConfig cfg) final { beam_cfg_ = cfg; }
    void trim_idle_scratch() override;
    size_t scratch_capacity_bytes() const noexcept;

  protected:
    explicit CohereBackend(CohereCpuHead &&head);

    // Shares sub_scratch_.{a,block} (FP32) with dec_scratch_.{self_k,self_v} (FP16) during CPU frontend execution
    // (disjoint from decoder_.decode()) via RAII O(1) raw byte-storage swap with zero extra heap allocation.
    struct ScratchShareGuard {
        SharedScratchVec<float> &a, &blk;
        SharedScratchVec<float16_t> &sk, &sv;
        ScratchShareGuard(CohereSubsampling::Scratch &sub_sc, CohereDecoder::Scratch &dec_sc) noexcept
            : a(sub_sc.a), blk(sub_sc.block), sk(dec_sc.self_k), sv(dec_sc.self_v) {
            std::swap(a.raw, sk.raw);
            std::swap(blk.raw, sv.raw);
        }
        ~ScratchShareGuard() noexcept {
            std::swap(a.raw, sk.raw);
            std::swap(blk.raw, sv.raw);
        }
        ScratchShareGuard(const ScratchShareGuard &) = delete;
        ScratchShareGuard &operator=(const ScratchShareGuard &) = delete;
    };

    struct PrefixDraftCache {
        std::vector<int> token_ids;
        size_t prev_samples = 0;
        Language language = Language::detect;
        LanguageMask active_languages = LanguageMask::all_supported();
        bool clean_mode = true;

        size_t capacity_bytes() const noexcept { return token_ids.capacity() * sizeof(int); }
        void clear() noexcept {
            token_ids.clear();
            prev_samples = 0;
        }
        void trim() noexcept {
            std::vector<int>().swap(token_ids);
            prev_samples = 0;
        }
    };

    std::vector<Word> decode_encoded_piece(const float *enc_out, int valid_t, size_t n_samples, Language language,
                                           const int *draft_ids = nullptr, size_t draft_count = 0,
                                           size_t active_samples = 0, uint64_t enc_epoch = 0,
                                           DraftMode draft_mode = DraftMode::prefix_and_suffix);
    bool has_uncovered_voiced_hole(const float *samples, size_t eff_n, int valid_t) const noexcept;
    bool recover_uncovered_speech(const float *samples, size_t n, size_t eff_n, int valid_t, Language language,
                                  std::vector<Word> &words);

    // Encodes samples[0..n) -> row-major [valid_t][enc_hidden] owned by subclass; returns valid_t (0 if too short).
    virtual int encode_piece(const float *samples, size_t n, const float *&enc_out) = 0;

    size_t max_chunk_samples() const override { return ane_max_chunk_samples; }
    std::string transcribe(const float *samples, size_t n, Language language) final;
    std::vector<Word> transcribe_words(const float *samples, size_t n, Language language) final;
    std::vector<Word> transcribe_words_non_silent(const float *samples, size_t n, Language language) final;
    std::vector<Word> transcribe_words_impl(const float *samples, size_t n, Language language, bool skip_silence_check);

    CohereMelFrontend mel_;
    CohereSubsampling sub_;
    CohereDecoder decoder_;
    CohereMelScratch mel_scratch_;
    CohereSubsampling::Scratch sub_scratch_;
    CohereDecoder::Scratch dec_scratch_;
    PrefixDraftCache draft_cache_{};
    CohereHotwordTrie hotwords_{};
    LanguageMask active_languages_ = LanguageMask::all_supported();
    BeamConfig beam_cfg_{};
    bool clean_mode_ = true;
    size_t lanes_ = 1;
    uint64_t enc_epoch_ = 0;
};

} // namespace dictate::cohere
