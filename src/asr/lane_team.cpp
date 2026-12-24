#include "asr/gemv_internal.hpp"

#include <algorithm>
#include <cerrno>
#include <fcntl.h>
#include <os/os_sync_wait_on_address.h>
#include <pthread/qos.h>
#include <sys/event.h>
#include <sys/sysctl.h>
#include <system_error>
#include <unistd.h>

namespace dictate::simd {
using detail::gemm1_b64_dispatch;
using detail::gemm4_b64_dispatch;
using detail::gemm8_b64_dispatch;
using detail::gemm8_dispatch;
using detail::gemm_chunk_rows;
using detail::gemv1_b64_dispatch;
using detail::gemv4_b64_dispatch;
using detail::gemv8_b64_dispatch;
using detail::gemv8_dispatch;
using detail::kMaxLanes;
using detail::kTeamMinWeights;
using detail::probe_i8mm;
using detail::stream_chunk_rows;

namespace {

inline uint64_t read_cntvct() {
    uint64_t v = 0;
    asm volatile("mrs %0, cntvct_el0" : "=r"(v));
    return v;
}

inline uint64_t read_cntfrq() {
    uint64_t f = 0;
    asm volatile("mrs %0, cntfrq_el0" : "=r"(f));
    return f;
}

constexpr uint64_t us_to_ticks(uint64_t freq_hz, uint64_t us) noexcept {
    const uint64_t eff_freq = freq_hz > 0 ? freq_hz : 24000000ull;
    return (eff_freq * us + 999999ull) / 1000000ull;
}

static_assert(stream_chunk_rows(16384, 6) == 456 && gemm_chunk_rows(16384, 48, 6) == 128 &&
              gemm_chunk_rows(16384, 48, 8) == 128 && gemm_chunk_rows(6144, 48, 8) == 32 &&
              us_to_ticks(24000000, 100) == 2400);

constexpr uintptr_t kLaneWakeIdent = 1;

int open_user_kq() {
    const int kq = kqueue();
    if (kq < 0)
        throw std::system_error(errno, std::generic_category(), "LaneTeam kqueue");
    (void)fcntl(kq, F_SETFD, FD_CLOEXEC);
    struct kevent ev {};
    EV_SET(&ev, kLaneWakeIdent, EVFILT_USER, EV_ADD | EV_CLEAR, 0, 0, nullptr);
    if (kevent(kq, &ev, 1, nullptr, 0, nullptr) != 0) {
        const int err = errno;
        ::close(kq);
        throw std::system_error(err, std::generic_category(), "LaneTeam kevent(EV_ADD EVFILT_USER)");
    }
    return kq;
}

void trigger_user_kq(int kq) noexcept {
    if (kq < 0)
        return;
    struct kevent ev {};
    EV_SET(&ev, kLaneWakeIdent, EVFILT_USER, 0, NOTE_TRIGGER, 0, nullptr);
    while (kevent(kq, &ev, 1, nullptr, 0, nullptr) < 0 && errno == EINTR) {
    }
}

void wait_user_kq(int kq) noexcept {
    if (kq < 0)
        return;
    for (;;) {
        struct kevent out {};
        const int n = kevent(kq, nullptr, 0, &out, 1, nullptr);
        if (n > 0)
            return;
        if (n < 0 && errno == EINTR)
            continue;
        return;
    }
}

// Two-stage lock-free barrier wait: bounded <= 100 us hardware cntvct_el0/isb micro-pause -> seq_cst Dekker park.
// Zero thread yields and zero software busy-spin retry loops.
template <typename ReadyFn, typename AbortFn, typename ParkFn>
uint64_t wait_or_park(const std::atomic<uint64_t> &word, std::atomic<bool> &wait_flag, uint64_t cur,
                      uint64_t spin_ticks, ReadyFn &&is_ready, AbortFn &&should_abort, ParkFn &&park_fn) noexcept {
    if (is_ready(cur))
        return cur;
    const uint64_t start = read_cntvct();
    while (!is_ready(cur)) {
        if (should_abort(false))
            return cur;
        if (read_cntvct() - start < spin_ticks) {
            asm volatile("isb");
        } else {
            wait_flag.store(true, std::memory_order_seq_cst);
            cur = word.load(std::memory_order_seq_cst);
            if (!is_ready(cur) && !should_abort(true))
                park_fn(cur);
            wait_flag.store(false, std::memory_order_release);
        }
        cur = word.load(std::memory_order_acquire);
    }
    return cur;
}


uint32_t read_p_cores() noexcept {
    uint32_t p_cores = 0;
    size_t sz = sizeof p_cores;
    if (sysctlbyname("hw.perflevel0.physicalcpu", &p_cores, &sz, nullptr, 0) != 0 || p_cores == 0)
        p_cores = 1;
    return p_cores;
}


void team_dispatch_static(void *ctx, size_t eff, void (*fn)(void *, size_t), void *job) {
    static_cast<LaneTeam *>(ctx)->parallel_for(eff, fn, job);
}

void team_dispatch_steal(void *ctx, size_t eff, void (*fn)(void *, size_t), void *job) {
    static_cast<LaneTeam *>(ctx)->parallel_for_steal(eff, fn, job);
}

} // namespace

namespace detail {
bool is_homogeneous_pcore_team(size_t n_lanes) noexcept {
    const uint32_t p_cores = read_p_cores();
    return p_cores >= 4u && n_lanes <= size_t(p_cores);
}

} // namespace detail

// Interactive worker lane count clamped to [1, 8]: uses all P-cores on multi-cluster M-series for full DRAM bandwidth,
// while P+E cores share dynamic stealing on 2P+4E iPhones.
size_t perf_lanes() {
    const uint32_t p_cores = read_p_cores();
    uint32_t total = p_cores;
    // On 2P+4E Apple Silicon (iPhone A15-A18), P-cores alone under-utilize memory bandwidth; dynamic row stealing
    // lets P+E cores cooperate cleanly without straggler stalls while keeping M-series (4P+) strictly on P-cores.
    if (p_cores < 4) {
        uint32_t e_cores = 0;
        size_t sz = sizeof e_cores;
        if (sysctlbyname("hw.perflevel1.physicalcpu", &e_cores, &sz, nullptr, 0) == 0)
            total += e_cores;
    }
    return std::clamp<size_t>(total, 1, kMaxLanes);
}

static_assert(std::atomic<uint64_t>::is_always_lock_free, "LaneTeam requires lock-free atomic uint64_t");
static_assert(std::atomic<uint32_t>::is_always_lock_free, "LaneTeam requires lock-free atomic uint32_t");
static_assert(std::atomic<size_t>::is_always_lock_free, "LaneTeam requires lock-free atomic size_t");
static_assert(std::atomic<bool>::is_always_lock_free, "LaneTeam requires lock-free atomic bool");
static_assert(sizeof(std::atomic<uint64_t>) == sizeof(uint64_t) && alignof(std::atomic<uint64_t>) >= sizeof(uint64_t),
              "LaneTeam requires 8-byte layout-compatible atomic<uint64_t> for os_sync_wait_on_address");

// On homogeneous P-core M-series (p_cores >= 4 and lanes <= p_cores), single contiguous static row slices avoid
// cross-cluster atomic fetch_add bouncing and L2 stream-prefetcher breaks across all active P-cores.
LaneTeam::LaneTeam(size_t lanes)
    : n_lanes_(std::clamp<size_t>(lanes, 1, max_team_lanes)),
      static_gemv_(detail::is_homogeneous_pcore_team(n_lanes_)),
      has_i8mm_(probe_i8mm()),
      spin_ticks_(us_to_ticks(read_cntfrq(), 100)) {
    worker_kq_.fill(-1);
    done_kq_.fill(-1);
    if (__builtin_available(macOS 14.4, iOS 17.4, *))
        use_wait_on_addr_ = true;
    size_t started = 0;
    try {
        if (n_lanes_ > 1 && !use_wait_on_addr_) {
            for (size_t id = 1; id < n_lanes_; ++id) {
                worker_kq_[id - 1] = open_user_kq();
                done_kq_[id] = open_user_kq();
            }
        }
        for (size_t id = 1; id < n_lanes_; ++id) {
            workers_[id - 1] = std::thread(&LaneTeam::worker_loop, this, id);
            ++started;
        }
    } catch (...) {
        shutdown_workers(started);
        throw;
    }
}

LaneTeam::~LaneTeam() {
    static_assert(unpack_worker_gen(pack_worker_state(0x123456789ULL, kPhaseSkipped)) == 0x123456789ULL &&
                  unpack_worker_phase(pack_worker_state(7u, kPhaseRunning)) == kPhaseRunning);
    shutdown_workers(n_lanes_ > 1 ? n_lanes_ - 1 : 0);
}

void LaneTeam::shutdown_workers(size_t started_workers) noexcept {
    if (started_workers > 0) {
        stop_.store(true, std::memory_order_release);
        const uint64_t g = ++next_gen_;
        for (size_t i = 0; i < started_workers; ++i) {
            const size_t id = i + 1;
            worker_[id].state.store(pack_worker_state(g, kPhaseSkipped), std::memory_order_seq_cst);
            if (worker_[id].parked.load(std::memory_order_seq_cst))
                wake_worker(id);
        }
        for (size_t i = 0; i < started_workers; ++i) {
            if (workers_[i].joinable())
                workers_[i].join();
        }
    }
    close_fallback_kqs();
}

void LaneTeam::close_fallback_kqs() noexcept {
    for (int &fd : worker_kq_) {
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
    }
    for (int &fd : done_kq_) {
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
    }
}

void LaneTeam::wake_worker(size_t lane_id) noexcept {
    if (use_wait_on_addr_) {
        if (__builtin_available(macOS 14.4, iOS 17.4, *)) {
            (void)os_sync_wake_by_address_any(static_cast<void *>(&worker_[lane_id].state), sizeof(uint64_t),
                                              OS_SYNC_WAKE_BY_ADDRESS_NONE);
            return;
        }
    }
    trigger_user_kq(worker_kq_[lane_id - 1]);
}

void LaneTeam::park_worker(size_t lane_id, uint64_t expected) noexcept {
    if (use_wait_on_addr_) {
        if (__builtin_available(macOS 14.4, iOS 17.4, *)) {
            (void)os_sync_wait_on_address(static_cast<void *>(&worker_[lane_id].state), expected,
                                            sizeof(uint64_t), OS_SYNC_WAIT_ON_ADDRESS_NONE);
            return;
        }
    }
    wait_user_kq(worker_kq_[lane_id - 1]);
}

void LaneTeam::wake_done(size_t lane_id) noexcept {
    if (use_wait_on_addr_) {
        if (__builtin_available(macOS 14.4, iOS 17.4, *)) {
            (void)os_sync_wake_by_address_any(static_cast<void *>(&done_[lane_id].gen), sizeof(uint64_t),
                                              OS_SYNC_WAKE_BY_ADDRESS_NONE);
            return;
        }
    }
    trigger_user_kq(done_kq_[lane_id]);
}

void LaneTeam::park_done(size_t lane_id, uint64_t expected) noexcept {
    if (use_wait_on_addr_) {
        if (__builtin_available(macOS 14.4, iOS 17.4, *)) {
            (void)os_sync_wait_on_address(static_cast<void *>(&done_[lane_id].gen), expected,
                                            sizeof(uint64_t), OS_SYNC_WAIT_ON_ADDRESS_NONE);
            return;
        }
    }
    wait_user_kq(done_kq_[lane_id]);
}

void LaneTeam::worker_loop(size_t lane_id) {
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    uint64_t seen_gen = 0;
    for (;;) {
        uint64_t cur = wait_or_park(
            worker_[lane_id].state, worker_[lane_id].parked, worker_[lane_id].state.load(std::memory_order_acquire),
            spin_ticks_, [seen_gen](uint64_t v) noexcept { return unpack_worker_gen(v) > seen_gen; },
            [this](bool seq_cst) noexcept {
                return stop_.load(seq_cst ? std::memory_order_seq_cst : std::memory_order_acquire);
            },
            [this, lane_id](uint64_t expected) noexcept { park_worker(lane_id, expected); });
        if (stop_.load(std::memory_order_acquire))
            return;
        const uint64_t g = unpack_worker_gen(cur);
        if (unpack_worker_phase(cur) != kPhaseReady) {
            // Lane 0 already reclaimed generation g as kPhaseSkipped after active lanes stole all chunks.
            seen_gen = g;
            continue;
        }
        uint64_t expected = pack_worker_state(g, kPhaseReady);
        if (!worker_[lane_id].state.compare_exchange_strong(expected, pack_worker_state(g, kPhaseRunning),
                                                            std::memory_order_acq_rel, std::memory_order_acquire)) {
            // Either lane 0 reclaimed generation g as kPhaseSkipped, or already dispatched generation g' > g.
            // Advance seen_gen only to g so any newer generation g' > g runs immediately on the next loop iteration.
            seen_gen = g;
            continue;
        }
        seen_gen = g;
        if (stop_.load(std::memory_order_acquire))
            return;
        if (lane_id < task_.active_lanes)
            task_.fn(task_.ctx, lane_id);
        done_[lane_id].gen.store(g, std::memory_order_seq_cst);
        if (done_[lane_id].waiting.load(std::memory_order_seq_cst))
            wake_done(lane_id);
    }
}

void LaneTeam::dispatch_lanes(size_t active_lanes, void (*fn)(void *, size_t), void *ctx, bool reclaim_unclaimed) {
    if (active_lanes == 0)
        return;
    if (n_lanes_ <= 1 || active_lanes == 1) {
        for (size_t i = 0; i < active_lanes; ++i)
            fn(ctx, i);
        return;
    }
    const size_t clamped = std::min(active_lanes, n_lanes_);
    task_ = Task{fn, ctx, clamped};
    const uint64_t g = ++next_gen_;
    // Wake ONLY the active_lanes - 1 workers needed for this projection; idle lanes stay parked.
    for (size_t id = 1; id < clamped; ++id) {
        worker_[id].state.store(pack_worker_state(g, kPhaseReady), std::memory_order_seq_cst);
        if (worker_[id].parked.load(std::memory_order_seq_cst))
            wake_worker(id);
    }
    fn(ctx, 0);
    for (size_t id = 1; id < clamped; ++id) {
        uint64_t cur = done_[id].gen.load(std::memory_order_acquire);
        if (cur >= g)
            continue;
        if (reclaim_unclaimed) {
            // fn(ctx, 0) returned after dynamic chunk stealing exhausted all rows; if worker id is still preempted
            // on a busy P-core in kPhaseReady, atomically mark it kPhaseSkipped so it never touches task_ (ctx)
            // and never stalls lane 0 across a scheduler quantum.
            uint64_t expected = pack_worker_state(g, kPhaseReady);
            if (worker_[id].state.compare_exchange_strong(expected, pack_worker_state(g, kPhaseSkipped),
                                                          std::memory_order_seq_cst, std::memory_order_seq_cst)) {
                continue;
            }
            cur = done_[id].gen.load(std::memory_order_acquire);
            if (cur >= g)
                continue;
        }
        (void)wait_or_park(
            done_[id].gen, done_[id].waiting, cur, spin_ticks_, [g](uint64_t v) noexcept { return v >= g; },
            [](bool) noexcept { return false; },
            [this, id](uint64_t expected) noexcept { park_done(id, expected); });
    }
}

void LaneTeam::parallel_for(size_t active_lanes, void (*fn)(void *, size_t), void *ctx) {
    dispatch_lanes(active_lanes, fn, ctx, /*reclaim_unclaimed=*/false);
}

void LaneTeam::parallel_for_steal(size_t active_lanes, void (*fn)(void *, size_t), void *ctx) {
    dispatch_lanes(active_lanes, fn, ctx, /*reclaim_unclaimed=*/true);
}

void LaneTeam::gemv8(Matrix8View m, const int8_t *x, float x_scale, float *y) {
    const detail::DispatchFn dispatch_fn = static_gemv_ ? &team_dispatch_static : &team_dispatch_steal;
    gemv8_dispatch(m, x, x_scale, y, n_lanes_, kTeamMinWeights, static_gemv_, "LaneTeam::gemv8", dispatch_fn, this);
}

void LaneTeam::gemm8(Matrix8View m, const int8_t *x, const float *x_scale, size_t batch, float *y) {
    gemm8_dispatch(m, x, x_scale, batch, y, n_lanes_, kTeamMinWeights, "LaneTeam::gemm8",
               team_dispatch_steal, this);
}

void LaneTeam::gemv8_b64(Matrix8View m, const int8_t *x, const float *x_scales, float *y, RowChunkHook hook,
                         void *hook_ctx) {
    const detail::DispatchFn dispatch_fn = static_gemv_ ? &team_dispatch_static : &team_dispatch_steal;
    gemv8_b64_dispatch(m, x, x_scales, y, n_lanes_, kTeamMinWeights, static_gemv_, hook, hook_ctx,
                       "LaneTeam::gemv8_b64", dispatch_fn, this);
}

void LaneTeam::gemv8_b64(Matrix8View m, const int8_t *x, const float *x_scales, float *y) {
    gemv8_b64(m, x, x_scales, y, nullptr, nullptr);
}

void LaneTeam::gemm8_b64(Matrix8View m, const int8_t *x, const float *x_scales, size_t batch, float *y,
                         RowChunkHook hook, void *hook_ctx) {
    gemm8_b64_dispatch(m, x, x_scales, batch, y, n_lanes_, kTeamMinWeights, hook, hook_ctx, "LaneTeam::gemm8_b64",
                   team_dispatch_steal, this);
}

void LaneTeam::gemm8_b64(Matrix8View m, const int8_t *x, const float *x_scales, size_t batch, float *y) {
    gemm8_b64(m, x, x_scales, batch, y, nullptr, nullptr);
}

void LaneTeam::gemv4_b64(Matrix4View m, const int8_t *x, const float *x_scales, const int32_t *x_bias8, float *y) {
    const detail::DispatchFn dispatch_fn = static_gemv_ ? &team_dispatch_static : &team_dispatch_steal;
    gemv4_b64_dispatch(m, x, x_scales, x_bias8, y, n_lanes_, kTeamMinWeights, static_gemv_, nullptr, nullptr,
                       hook_row_tile, "LaneTeam::gemv4_b64", dispatch_fn, this);
}

void LaneTeam::gemm4_b64_isa(Matrix4View m, const int8_t *x, const float *x_scales, const int32_t *x_bias8,
                             size_t batch, float *y, GemmIsa isa) {
    gemm4_b64_dispatch(m, x, x_scales, x_bias8, batch, y, n_lanes_, kTeamMinWeights, has_i8mm_, isa, nullptr, 0, nullptr,
                   nullptr, hook_row_tile, "LaneTeam::gemm4_b64",
                   team_dispatch_steal, this);
}

void LaneTeam::gemm4_b64(Matrix4View m, const int8_t *x, const float *x_scales, const int32_t *x_bias8, size_t batch,
                         float *y) {
    gemm4_b64_isa(m, x, x_scales, x_bias8, batch, y, GemmIsa::auto_dispatch);
}

void LaneTeam::gemv4_b64(Matrix4View m, const int8_t *x, const float *x_scales, float *y) {
    gemv4_b64(m, x, x_scales, nullptr, y);
}

void LaneTeam::gemm4_b64(Matrix4View m, const int8_t *x, const float *x_scales, size_t batch, float *y) {
    gemm4_b64(m, x, x_scales, nullptr, batch, y);
}

void LaneTeam::gemv1_b64(Matrix1View m, const int8_t *x, const float *x_scales, const int32_t *x_bias8, float *y) {
    const detail::DispatchFn dispatch_fn = static_gemv_ ? &team_dispatch_static : &team_dispatch_steal;
    gemv1_b64_dispatch(m, x, x_scales, x_bias8, y, n_lanes_, kTeamMinWeights, static_gemv_, nullptr, nullptr,
                       hook_row_tile, "LaneTeam::gemv1_b64", dispatch_fn, this);
}

void LaneTeam::gemm1_b64(Matrix1View m, const int8_t *x, const float *x_scales, const int32_t *x_bias8, size_t batch,
                         float *y) {
    gemm1_b64_dispatch(m, x, x_scales, x_bias8, batch, y, n_lanes_, kTeamMinWeights, nullptr, 0, nullptr, nullptr,
                       hook_row_tile, "LaneTeam::gemm1_b64", team_dispatch_steal, this);
}

void LaneTeam::gemv1_b64(Matrix1View m, const int8_t *x, const float *x_scales, float *y) {
    gemv1_b64(m, x, x_scales, nullptr, y);
}

void LaneTeam::gemm1_b64(Matrix1View m, const int8_t *x, const float *x_scales, size_t batch, float *y) {
    gemm1_b64(m, x, x_scales, nullptr, batch, y);
}

} // namespace dictate::simd
