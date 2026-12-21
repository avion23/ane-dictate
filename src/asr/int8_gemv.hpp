#pragma once
#include <arm_neon.h>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <thread>
#include <vector>

namespace dictate::simd {
// Maximum K enforcing 16-element alignment and overflow-free signed INT32 SDOT accumulation even at |q_i| <= 128.
inline constexpr size_t max_k = (size_t(INT32_MAX) / (128u * 128u)) & ~size_t(15);
static_assert(max_k == 131056);

// Fine-grained 64-element activation quantization block width (4 NEON int8x16 vectors = half an Apple Silicon cache
// line), isolating high-kurtosis RMSNorm / quadratic SwiGLU channel spikes without altering Matrix8 weight layout.
inline constexpr size_t act_block_size = 64;
constexpr size_t act_blocks(size_t cols) noexcept { return (cols + act_block_size - 1u) / act_block_size; }
static_assert(act_blocks(16) == 1 && act_blocks(64) == 1 && act_blocks(80) == 2 && act_blocks(3072) == 48);

// Per-row symmetric INT8 matrix [rows][cols] with row dequantization scales and optional per-row bias (cols % 16 == 0).
struct Matrix8 {
    std::vector<int8_t> w;
    std::vector<float> scale, bias; // bias may be empty for bias-free projections
    size_t rows = 0, cols = 0;
};

// Non-owning read-only view over a row-major symmetric INT8 matrix (backed by Matrix8 heap vectors or mmap).
struct Matrix8View {
    const int8_t *w = nullptr;
    const float *scale = nullptr;
    const float *bias = nullptr; // nullptr for bias-free projections
    size_t rows = 0, cols = 0;

    constexpr Matrix8View() noexcept = default;
    constexpr Matrix8View(const int8_t *w_, const float *scale_, const float *bias_, size_t rows_,
                          size_t cols_) noexcept
        : w(w_), scale(scale_), bias(bias_), rows(rows_), cols(cols_) {}
    Matrix8View(const Matrix8 &m) noexcept
        : w(m.w.data()), scale(m.scale.data()), bias(m.bias.empty() ? nullptr : m.bias.data()), rows(m.rows),
          cols(m.cols) {}
};

// Quantizes finite float32 x[0..n) (n > 0, n % 16 == 0) using a caller-verified finite peak |x| >= 0; returns 0 and
// zeroes q[0..n) when peak < 2^-100. Shared by quantize_vec and fused RMSNorm/SwiGLU decoder quantizers.
float quantize_finite_with_peak(const float *x, int8_t *q, size_t n, float peak) noexcept;

// Quantizes float32 x[n] into symmetric int8 q[n] and returns its scale (n > 0, n % 16 == 0, n <= max_k); returns 0
// and all-zero q for a peak magnitude below 2^-100 (in particular all-zero input). Throws on invalid n or non-finite.
float quantize_vec(const float *x, int8_t *q, size_t n);

// Quantizes float32 x[n] in contiguous 64-element blocks into symmetric int8 q[n] and writes per-block scales into
// scales[act_blocks(n)] (n > 0, n % 16 == 0, n <= max_k). Blocks with peak < 2^-100 emit scale 0 and all-zero codes;
// returns true iff at least one block has a non-zero scale. Throws on invalid n, null pointers, or non-finite values.
bool quantize_vec_b64(const float *x, int8_t *q, float *scales, size_t n);
// Overload emitting per-block `x_bias8[b] = 8 * sum(q[b*64..b*64+64))` in NEON registers during quantization
// so Q4_b64 GEMV/GEMM skips the redundant standalone x-sum pass (`x_bias8` may be null to skip emitting sums).
bool quantize_vec_b64(const float *x, int8_t *q, float *scales, int32_t *x_bias8, size_t n);

// Quantizes row-major float32 w[rows][cols] into per-row symmetric INT8 (cols > 0, cols % 16 == 0, cols <= max_k).
Matrix8 quantize_matrix(const float *w, const float *bias, size_t rows, size_t cols);

// Dequantizes row `row` of `m` into float32 out[m.cols] via NEON (cols > 0, cols % 16 == 0, cols <= max_k).
void dequantize_row(Matrix8View m, size_t row, float *out);

// y[rows] = (bias[r] +) (scale[r] * x_scale) * (w[r] . x) via NEON SDOT (vdotq_s32). A matrix of at least 2^21
// weights is split across min(lanes, 8) P-cores; a smaller one runs on the calling thread whatever `lanes` is.
void gemv8(Matrix8View m, const int8_t *x, float x_scale, float *y, size_t lanes = 1);

// Batched Y[b][r] = (bias[r] +) (scale[r] * x_scale[b]) * (w[r] . x[b]) for b in [0, batch), via cache-blocked
// NEON SDOT tiles. x is row-major [batch][m.cols], y is row-major [batch][m.rows].
void gemm8(Matrix8View m, const int8_t *x, const float *x_scale, size_t batch, float *y, size_t lanes = 1);

// Runtime ISA selector for batched block-64 GEMM kernels (enables exact 0-ULP parity tests and shape microbenchmarks).
enum class GemmIsa : uint8_t { auto_dispatch, sdot, i8mm };

// Queries hw.optional.arm.FEAT_I8MM without static/global state (zero __cxa_guard_acquire).
bool cpu_has_i8mm() noexcept;

// Canonical row-tile granularity guaranteed when a non-null RowChunkHook is supplied: every dispatched [r_start, r_end)
// chunk has r_start % hook_row_tile == 0 and (r_end == m.rows || r_end % hook_row_tile == 0) across GEMV and GEMM.
inline constexpr size_t hook_row_tile = 128u;

// Optional per-row-chunk post-write callback invoked on the owning worker lane while output rows remain L1/L2-hot.
using RowChunkHook = void (*)(void *ctx, size_t lane, size_t r_start, size_t r_end);

// Block-64 activation-scaled Matrix8 GEMV/GEMM: x_scales has act_blocks(m.cols) floats per vector (row-major
// [batch][act_blocks(m.cols)] for gemm8_b64), accumulated in exact IEEE-754 FP64 block order so gemv8_b64 and
// gemm8_b64 agree bit-for-bit across single-token and self-speculative batched verification passes.
void gemv8_b64(Matrix8View m, const int8_t *x, const float *x_scales, float *y, size_t lanes = 1);
void gemm8_b64(Matrix8View m, const int8_t *x, const float *x_scales, size_t batch, float *y, size_t lanes = 1);

// Per-block-64 symmetric 4-bit matrix [rows][cols] (cols % 64 == 0, cols <= max_k).
// Each 64-weight block packs 32 bytes: low nibble of byte[j] = u4[j] (w[0..31] + 8), high nibble = u4[j+32] (w[32..63]
// + 8), where q in [-7, +7] -> u4 in [1, 15]. Scales are [rows][cols / 64] IEEE binary16.
// Enables zero-vsub on-the-fly NEON nibble unpack directly into vdotq_s32: dot(u4 - 8, x) = dot(u4, x) - 8 * sum(x).
inline constexpr size_t q4_block_size = 64;
static_assert(q4_block_size == act_block_size);

struct Matrix4 {
    std::vector<uint8_t> w;       // [rows * (cols / 2)]
    std::vector<float16_t> scale; // [rows * (cols / 64)]
    std::vector<float> bias;      // optional [rows]
    size_t rows = 0, cols = 0;
};

struct Matrix4View {
    const uint8_t *w = nullptr;
    const float16_t *scale = nullptr;
    const float *bias = nullptr;
    size_t rows = 0, cols = 0;

    constexpr Matrix4View() noexcept = default;
    constexpr Matrix4View(const uint8_t *w_, const float16_t *scale_, const float *bias_, size_t rows_,
                          size_t cols_) noexcept
        : w(w_), scale(scale_), bias(bias_), rows(rows_), cols(cols_) {}
    Matrix4View(const Matrix4 &m) noexcept
        : w(m.w.data()), scale(m.scale.data()), bias(m.bias.empty() ? nullptr : m.bias.data()), rows(m.rows),
          cols(m.cols) {}
};

// Quantizes row-major float32 w[rows][cols] into block-64 symmetric Q4 (cols > 0, cols % 64 == 0, cols <= max_k).
Matrix4 quantize_matrix4_b64(const float *w, const float *bias, size_t rows, size_t cols);

// Block-64 activation-scaled Matrix4 GEMV/GEMM with on-the-fly NEON nibble unpack into SDOT and deterministic FP32
// block-64 accumulation (gemv4_b64 and gemm4_b64 agree bit-for-bit across single-token and batched passes).
void gemv4_b64(Matrix4View m, const int8_t *x, const float *x_scales, float *y, size_t lanes = 1);
void gemm4_b64(Matrix4View m, const int8_t *x, const float *x_scales, size_t batch, float *y, size_t lanes = 1);
// Precomputed `x_bias8` overloads (`x_bias8[t * (cols / 64) + b] = 8 * sum(x[t][b*64..b*64+64))`).
// Passing non-null `x_bias8` eliminates the standalone reduction pass and stack buffer initialization.
void gemv4_b64(Matrix4View m, const int8_t *x, const float *x_scales, const int32_t *x_bias8, float *y,
               size_t lanes = 1);
void gemm4_b64(Matrix4View m, const int8_t *x, const float *x_scales, const int32_t *x_bias8, size_t batch, float *y,
               size_t lanes = 1);
void gemm4_b64_isa(Matrix4View m, const int8_t *x, const float *x_scales, const int32_t *x_bias8, size_t batch,
                   float *y, size_t lanes, GemmIsa isa);

// Interactive worker lane count clamped to [1, 8] (engages both P-core L2 clusters on 8P+ M-series Pro/Max/Ultra,
// or P+E cores with dynamic stealing on 2P+4E iPhone chips).
size_t perf_lanes();

// RAII-scoped lock-free worker team (zero mutexes/locks/globals) eliminating per-projection GCD barrier latency
// across autoregressive decode loops. Spawns (lanes - 1) P-core workers on construction and joins on destruction.
class LaneTeam {
  public:
    static constexpr size_t max_team_lanes = 8;

    explicit LaneTeam(size_t lanes);
    ~LaneTeam();

    LaneTeam(const LaneTeam &) = delete;
    LaneTeam &operator=(const LaneTeam &) = delete;
    LaneTeam(LaneTeam &&) = delete;
    LaneTeam &operator=(LaneTeam &&) = delete;

    size_t lanes() const noexcept { return n_lanes_; }
    bool static_gemv() const noexcept { return static_gemv_; }
    bool has_i8mm() const noexcept { return has_i8mm_; }
    void parallel_for(size_t active_lanes, void (*fn)(void *, size_t), void *ctx);
    // Work-stealing variant where fn(ctx, 0) returns only after 100% of dynamic work items have been claimed;
    // atomically reclaims any preempted worker that has not yet claimed the current generation so XNU P-core
    // contention (e.g. concurrent compiler builds) never stalls barriers waiting on zero-work stragglers.
    void parallel_for_steal(size_t active_lanes, void (*fn)(void *, size_t), void *ctx);
    void gemv8(Matrix8View m, const int8_t *x, float x_scale, float *y);
    void gemm8(Matrix8View m, const int8_t *x, const float *x_scale, size_t batch, float *y);
    void gemv8_b64(Matrix8View m, const int8_t *x, const float *x_scales, float *y);
    void gemv8_b64(Matrix8View m, const int8_t *x, const float *x_scales, float *y, RowChunkHook hook, void *hook_ctx);
    void gemm8_b64(Matrix8View m, const int8_t *x, const float *x_scales, size_t batch, float *y);
    void gemm8_b64(Matrix8View m, const int8_t *x, const float *x_scales, size_t batch, float *y, RowChunkHook hook,
                   void *hook_ctx);
    void gemv4_b64(Matrix4View m, const int8_t *x, const float *x_scales, float *y);
    void gemm4_b64(Matrix4View m, const int8_t *x, const float *x_scales, size_t batch, float *y);
    void gemv4_b64(Matrix4View m, const int8_t *x, const float *x_scales, const int32_t *x_bias8, float *y);
    void gemm4_b64(Matrix4View m, const int8_t *x, const float *x_scales, const int32_t *x_bias8, size_t batch,
                   float *y);
    void gemm4_b64_isa(Matrix4View m, const int8_t *x, const float *x_scales, const int32_t *x_bias8, size_t batch,
                       float *y, GemmIsa isa);

  private:
    static constexpr uint64_t kPhaseMask = 3ull;
    static constexpr uint64_t kPhaseReady = 0ull;
    static constexpr uint64_t kPhaseRunning = 1ull;
    static constexpr uint64_t kPhaseSkipped = 2ull;

    static constexpr uint64_t pack_worker_state(uint64_t gen, uint64_t phase) noexcept {
        return (gen << 2u) | (phase & kPhaseMask);
    }
    static constexpr uint64_t unpack_worker_gen(uint64_t st) noexcept { return st >> 2u; }
    static constexpr uint64_t unpack_worker_phase(uint64_t st) noexcept { return st & kPhaseMask; }

    struct alignas(128) Task {
        void (*fn)(void *, size_t) = nullptr;
        void *ctx = nullptr;
        size_t active_lanes = 0;
    };

    struct alignas(128) WorkerSlot {
        std::atomic<uint64_t> state{0};
        std::atomic<bool> parked{false};
    };

    struct alignas(128) DoneSlot {
        std::atomic<uint64_t> gen{0};
        std::atomic<bool> waiting{false};
    };

    void dispatch_lanes(size_t active_lanes, void (*fn)(void *, size_t), void *ctx, bool reclaim_unclaimed);
    void worker_loop(size_t lane_id);
    void wake_worker(size_t lane_id) noexcept;
    void park_worker(size_t lane_id, uint64_t expected) noexcept;
    void wake_done(size_t lane_id) noexcept;
    void park_done(size_t lane_id, uint64_t expected) noexcept;
    void shutdown_workers(size_t started_workers) noexcept;
    void close_fallback_kqs() noexcept;

    Task task_{};
    alignas(128) std::atomic<bool> stop_{false};
    std::array<WorkerSlot, max_team_lanes> worker_{};
    std::array<DoneSlot, max_team_lanes> done_{};
    uint64_t next_gen_ = 0;
    size_t n_lanes_ = 1;
    bool static_gemv_ = false;
    bool has_i8mm_ = false;
    uint64_t spin_ticks_ = 0;
    bool use_wait_on_addr_ = false;
    std::array<int, max_team_lanes - 1> worker_kq_{};
    std::array<int, max_team_lanes> done_kq_{};
    std::array<std::thread, max_team_lanes - 1> workers_{};
};

void team_gemv4_b64_hook(LaneTeam &team, Matrix4View m, const int8_t *x, const float *x_scales,
                         const int32_t *x_bias8, float *y, RowChunkHook hook = nullptr, void *hook_ctx = nullptr);
const int8_t *prepack_gemm4_x_panels(const LaneTeam &team, size_t cols, const int8_t *x, size_t batch,
                                     int8_t *xp_scratch, size_t xp_scratch_bytes,
                                     GemmIsa isa = GemmIsa::auto_dispatch) noexcept;
void team_gemm4_b64_scratch(LaneTeam &team, Matrix4View m, const int8_t *x, const float *x_scales,
                            const int32_t *x_bias8, size_t batch, float *y, int8_t *xp_scratch = nullptr,
                            size_t xp_scratch_bytes = 0, RowChunkHook hook = nullptr, void *hook_ctx = nullptr,
                            GemmIsa isa = GemmIsa::auto_dispatch, size_t hook_tile = hook_row_tile,
                            const int8_t *prepacked_xp = nullptr);
} // namespace dictate::simd
