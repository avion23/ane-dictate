#include "asr/cohere/cohere_coreml_loader.hpp"

#include "asr/coreml_backend.hpp"
#include "core/json.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <dispatch/dispatch.h>
#include <exception>
#include <fcntl.h>
#include <malloc/malloc.h>
#if TARGET_OS_IPHONE
#include <os/log.h>
#include <os/proc.h>
#include <os/signpost.h>
#include <unordered_set>
#endif
#include <stdexcept>
#include <unistd.h>
#include <utility>

namespace dictate::cohere::loader {
namespace fs = std::filesystem;
using namespace e5rt_platform;

namespace {

void populate_load_timing_stages(Transcriber::LoadTiming &lt, const char *mode,
                                 const std::vector<double> &stages) noexcept {
    if (mode) {
        const size_t n = std::min(sizeof(lt.mode) - 1, std::strlen(mode));
        if (n > 0)
            std::memcpy(lt.mode, mode, n);
        lt.mode[n] = '\0';
    }
    const size_t cnt = std::min<size_t>(Transcriber::LoadTiming::kMaxStageTimingCount, stages.size());
    lt.stage_ms_count = cnt;
    for (size_t i = 0; i < cnt; ++i)
        lt.stage_ms[i] = stages[i];
}

fs::path require_bundle_file(const fs::path &bundle_dir, const fs::path &root, const char *filename) {
    std::error_code ec;
    for (const fs::path &cand : {bundle_dir / filename, root / filename}) {
        if (fs::is_regular_file(cand, ec))
            return cand;
    }
    throw std::runtime_error("cohere-coreml: missing " + (bundle_dir / filename).string());
}

struct AsyncCpuHeadLoadCtx {
    dispatch_group_t group;
    dispatch_queue_t queue;
    std::string weights_path;
    std::string vocab_path;
    std::optional<CohereVocab> *preloaded_vocab;
    bool prewarm_team;
    std::optional<CohereCpuHead> *out;
    double *head_ms_out;
    std::exception_ptr *err;

    static void run_worker(void *raw) {
        auto &c = *static_cast<AsyncCpuHeadLoadCtx *>(raw);
        @autoreleasepool {
            try {
                const auto th0 = Clock::now();
                CohereVocab voc =
                    c.preloaded_vocab->has_value() ? std::move(**c.preloaded_vocab) : load_cohere_vocab(c.vocab_path);
                *c.out = load_cohere_cpu_head(c.weights_path, std::move(voc), c.prewarm_team);
                *c.head_ms_out = ms_since(th0);
            } catch (...) {
                *c.err = std::current_exception();
            }
        }
    }

    void schedule() { dispatch_group_async_f(group, queue, this, &AsyncCpuHeadLoadCtx::run_worker); }

    static void schedule_callback(void *raw) { static_cast<AsyncCpuHeadLoadCtx *>(raw)->schedule(); }
};

enum class HeadOverlapMode {
    none,
#if TARGET_OS_IPHONE
    on_last_large_stage,
#endif
    immediate,
};

struct OverlappedLoadResult {
    CohereCpuHead head;
    std::optional<CohereBucketChain> small;
    CohereBucketChain large;
    std::vector<double> t112_ms;
    std::vector<double> t112_start_ms;
    std::vector<double> t112_end_ms;
    std::vector<double> t32_ms;
    double rdadvise_ms = 0.0;
    double backing_ms = 0.0;
    double unit_bind_ms = 0.0;
    double t112_total_ms = 0.0;
    double t32_total_ms = 0.0;
    double head_ms = 0.0;
    double overlap_ms = 0.0;
};

struct LoadProgressReporter {
    CoreMLLoadProgressFn fn = nullptr;
    void *ctx = nullptr;
    std::atomic<uint32_t> completed{0};
    std::atomic<uint32_t> warm{0};
    uint32_t total = 0;

    void emit(LoadPhase phase) noexcept {
        if (!fn)
            return;
        fn(completed.load(std::memory_order_relaxed), total, warm.load(std::memory_order_relaxed), phase, ctx);
    }

    void reset_chain(uint32_t base_completed, uint32_t base_warm, LoadPhase phase) noexcept {
        completed.store(base_completed, std::memory_order_relaxed);
        warm.store(base_warm, std::memory_order_relaxed);
        emit(phase);
    }

    void stage_finished(bool was_warm) noexcept {
        completed.fetch_add(1u, std::memory_order_relaxed);
        if (was_warm)
            warm.fetch_add(1u, std::memory_order_relaxed);
        emit(LoadPhase::compiling_stage);
    }
};

struct StageLoadOptions {
    const char *function_name = nullptr;
    bool known_warm_cache = false;
    bool allow_self_heal = true;
    bool *out_purged_e5 = nullptr;
    std::vector<double> *out_stage_ms = nullptr;
    std::vector<double> *out_stage_start_ms = nullptr;
    std::vector<double> *out_stage_end_ms = nullptr;
    double *out_rdadvise_ms = nullptr;
    double *out_backing_ms = nullptr;
    double *out_unit_bind_ms = nullptr;
    LoadProgressReporter *progress = nullptr;
#if TARGET_OS_IPHONE
    const IosE5Env *ios_env = nullptr;
    const size_t *prechecked_e5_bundles = nullptr;
    void (*before_last_stage)(void *) = nullptr;
    void *before_last_ctx = nullptr;
    bool *out_needs_vault_snapshot = nullptr;
#endif
};

bool load_stages_sequential(const std::vector<fs::path> &stage_paths, CohereBucketChain &chain,
                            const StageLoadOptions &opts = {}) {
    const size_t k_cnt = stage_paths.size();
    bool did_cold_compile = false;
    const uint32_t base_completed = opts.progress ? opts.progress->completed.load(std::memory_order_relaxed) : 0u;
    const uint32_t base_warm = opts.progress ? opts.progress->warm.load(std::memory_order_relaxed) : 0u;
#if TARGET_OS_IPHONE
    bool fast_warm = opts.known_warm_cache;
#else
    (void)opts.known_warm_cache;
#endif
    bool self_healed_once = false;
    double rdadvise_ms = 0.0;
    if (opts.out_stage_ms)
        opts.out_stage_ms->assign(k_cnt, 0.0);
    if (opts.out_stage_start_ms)
        opts.out_stage_start_ms->assign(k_cnt, -1.0);
    if (opts.out_stage_end_ms)
        opts.out_stage_end_ms->assign(k_cnt, -1.0);
    const auto t_chain0 = Clock::now();
    double unit_bind_ms = 0.0;
#if TARGET_OS_IPHONE
    os_log_t sp_log = os_log_create("dev.anedictate", "LoadProfile");
    bool fired_before_last = false;
    const std::string os_ver = opts.ios_env ? opts.ios_env->os_ver : os_build_version();
    const fs::path vault_root = opts.ios_env ? opts.ios_env->vault_root : ensure_e5_vault_root_dir();
#if !TARGET_OS_SIMULATOR
    size_t initial_e5 =
        fast_warm ? k_cnt
                  : (opts.prechecked_e5_bundles ? *opts.prechecked_e5_bundles : count_compiled_e5_bundles(os_ver));
    uint64_t initial_fp = darwin_phys_footprint_bytes();
    bool any_stage_fp_jump = false;
#else
    (void)opts.prechecked_e5_bundles;
#endif
#endif
    // Synchronous F_RDADVISE across 1.17 GB weight.bin stalls cold iOS loads by ~1.02 s with zero macOS gain
    // because ANECompilerService mmaps weight.bin directly under its global serial queue.
    if (opts.progress)
        opts.progress->emit(LoadPhase::compiling_stage);
    for (size_t k = 0; k < k_cnt;) {
#if TARGET_OS_IPHONE
        if (opts.before_last_stage && !fired_before_last && k + 1 == k_cnt) {
            fired_before_last = true;
            opts.before_last_stage(opts.before_last_ctx);
        }
        if (k + 1 < k_cnt && !fast_warm) {
            const fs::path next_stage = stage_paths[k + 1];
            dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
                (void)e5rt::advise_stage_readahead(next_stage);
            });
        }
#if !TARGET_OS_SIMULATOR
        const size_t stage_before_e5 = !fast_warm ? count_compiled_e5_bundles(os_ver) : 0;
        const uint64_t stage_before_fp = darwin_phys_footprint_bytes();
#endif
#endif
        double stage_ms = 0.0;
        double stage_start_ms = -1.0;
        double stage_end_ms = -1.0;
        MLModel *loaded_stage_model = nil;
        try {
            @autoreleasepool {
                const auto t0 = Clock::now();
                stage_start_ms = ms_since(t_chain0);
#if TARGET_OS_IPHONE
                const os_signpost_id_t sp_id = os_signpost_id_generate(sp_log);
                os_signpost_interval_begin(sp_log, sp_id, "stage_load_seq", "stage=%zu", k);
#endif
                loaded_stage_model = coreml::load_model(stage_paths[k], kTag, opts.function_name);
#if TARGET_OS_IPHONE
                os_signpost_interval_end(sp_log, sp_id, "stage_load_seq", "stage=%zu", k);
#endif
                stage_end_ms = ms_since(t_chain0);
                stage_ms = ms_since(t0);
            }
        } catch (const std::exception &e) {
            @autoreleasepool {
                chain.stages.assign(k_cnt, CohereStageUnit{});
                chain.any_attn_mask = false;
            }
            if (!begin_cold_retry_after_stage_failure(stage_paths, e.what(), opts.allow_self_heal, self_healed_once
#if TARGET_OS_IPHONE
                                                      ,
                                                      os_ver, vault_root
#endif
                                                      ))
                throw;
            self_healed_once = true;
            if (opts.out_purged_e5)
                *opts.out_purged_e5 = true;
            if (opts.out_stage_ms)
                opts.out_stage_ms->assign(k_cnt, 0.0);
#if TARGET_OS_IPHONE && !TARGET_OS_SIMULATOR
            initial_e5 = 0;
            initial_fp = darwin_phys_footprint_bytes();
            any_stage_fp_jump = false;
#endif
            did_cold_compile = true;
#if TARGET_OS_IPHONE
            fast_warm = false;
#endif
            if (opts.progress)
                opts.progress->reset_chain(base_completed, base_warm, LoadPhase::compiling_stage);
            k = 0;
            continue;
        }
        @autoreleasepool {
            const auto tb0 = Clock::now();
            chain.stages[k] = make_stage_unit(loaded_stage_model, chain, k);
            unit_bind_ms += ms_since(tb0);
            loaded_stage_model = nil;
        }
        if (opts.out_stage_ms && k < opts.out_stage_ms->size())
            (*opts.out_stage_ms)[k] = stage_ms;
        if (opts.out_stage_start_ms && k < opts.out_stage_start_ms->size())
            (*opts.out_stage_start_ms)[k] = stage_start_ms;
        if (opts.out_stage_end_ms && k < opts.out_stage_end_ms->size())
            (*opts.out_stage_end_ms)[k] = stage_end_ms;
        const bool was_warm = stage_ms < kColdCompileThresholdMs;
        if (!was_warm) {
            did_cold_compile = true;
#if TARGET_OS_IPHONE
            fast_warm = false;
#endif
            malloc_zone_pressure_relief(nullptr, 0);
        }
        if (opts.progress)
            opts.progress->stage_finished(was_warm);
#if TARGET_OS_IPHONE && !TARGET_OS_SIMULATOR
        const size_t stage_after_e5 = !fast_warm ? count_compiled_e5_bundles(os_ver) : 0;
        const uint64_t stage_loaded_fp = darwin_phys_footprint_bytes();
        const bool stage_fp_jumped =
            stage_before_fp > 0 && stage_loaded_fp > stage_before_fp + e5rt::kCpuFallbackFootprintDeltaBytes;
        if (stage_fp_jumped) {
            any_stage_fp_jump = true;
        }
        if (!fast_warm &&
            e5rt::did_stage_fall_back_to_cpu(stage_before_e5, stage_after_e5, stage_before_fp, stage_loaded_fp)) {
            @autoreleasepool {
                chain.stages.clear();
                release_chain_io(chain);
            }
            malloc_zone_pressure_relief(nullptr, 0);
            sanitize_and_restore_e5_cache(/*reset_if_incomplete=*/false, os_ver, vault_root);
            throw_ane_cpu_fallback_error();
        }
#endif
        ++k;
    }
    if (opts.out_rdadvise_ms)
        *opts.out_rdadvise_ms = rdadvise_ms;
    if (opts.out_unit_bind_ms)
        *opts.out_unit_bind_ms = unit_bind_ms;
#if TARGET_OS_IPHONE
#if !TARGET_OS_SIMULATOR
    if (!fast_warm) {
        const size_t final_e5 = count_compiled_e5_bundles(os_ver);
        const uint64_t final_fp = darwin_phys_footprint_bytes();
        if (e5rt::did_chain_fall_back_to_cpu(initial_e5, final_e5, k_cnt, initial_fp, final_fp, any_stage_fp_jump)) {
            @autoreleasepool {
                chain.stages.clear();
                release_chain_io(chain);
            }
            malloc_zone_pressure_relief(nullptr, 0);
            sanitize_and_restore_e5_cache(/*reset_if_incomplete=*/false, os_ver, vault_root);
            throw_ane_cpu_fallback_error();
        }
    }
#endif
    if (opts.out_needs_vault_snapshot)
        *opts.out_needs_vault_snapshot = (!fast_warm || did_cold_compile);
#endif
    if (did_cold_compile)
        malloc_zone_pressure_relief(nullptr, 0);
    return did_cold_compile;
}

CohereBucketChain make_cohere_chain(const std::vector<fs::path> &stage_paths, int cap, int enc_hidden,
                                    bool allow_parallel_stages = true, const char *function_name = nullptr,
                                    size_t min_coherent_entries = 0, std::vector<double> *out_stage_ms = nullptr,
                                    double *out_rdadvise_ms = nullptr, LoadProgressReporter *progress = nullptr
#if TARGET_OS_IPHONE
                                    ,
                                    const IosE5Env *ios_env = nullptr,
                                    const PrecheckedIosE5State *prechecked = nullptr,
                                    void (*before_last_stage)(void *) = nullptr,
                                    void *before_last_ctx = nullptr,
                                    bool defer_async_vault_snapshot = false,
                                    bool *out_needs_vault_snapshot = nullptr,
                                    std::vector<double> *out_stage_start_ms = nullptr,
                                    std::vector<double> *out_stage_end_ms = nullptr,
                                    double *out_backing_ms = nullptr,
                                    double *out_unit_bind_ms = nullptr
#endif
) {
    if (stage_paths.empty())
        throw std::invalid_argument("cohere-coreml: empty stage_paths");
    CohereBucketChain chain{};
    chain.cap = cap;
    chain.enc_hidden = enc_hidden;
    const size_t k_cnt = stage_paths.size();
    chain.stages.resize(k_cnt);
    // For parallel E5 loads, overlap IOSurface backing allocation concurrently with LPT MLModel stage loads
    // on the calling thread instead of serializing 3-4 IOSurface kernel allocations on the critical path ahead of aned.
    bool deferred_backing_alloc = false;

    size_t max_parallel_stages = allow_parallel_stages ? k_cnt : 1;
#if TARGET_OS_IPHONE
    bool needs_vault_snapshot = false;
    const IosE5Env local_env = ios_env ? *ios_env : make_ios_e5_env();
    const e5rt::E5CacheCounts e5_counts = prechecked ? prechecked->counts : count_e5_cache_entries(local_env.os_ver);
    const std::string stamp_fp =
        prechecked ? prechecked->stamp_fp
                   : stage_cache_fingerprint_for_env(stage_paths, local_env, function_name);
    const fs::path stamp_file = prechecked ? prechecked->stamp_file : e5rt::warm_stamp_path(local_env.vault_root, stamp_fp);
    bool had_stamp = prechecked ? prechecked->had_stamp : e5rt::has_warm_stamp(stamp_file, stamp_fp);
    const size_t min_entries = std::max(k_cnt, min_coherent_entries);
    const bool cache_coherent = e5rt::is_coherent_warm_cache(e5_counts, min_entries);
    const bool e5_warm = cache_coherent && had_stamp;
    verify_cold_e5_storage_or_throw(stage_paths, e5_warm);
    const size_t avail_bytes = os_proc_available_memory();
    const bool par_ok = e5_warm
                            ? e5rt::should_use_parallel_warm_load(e5_counts, min_entries, had_stamp,
                                                                 static_cast<uint64_t>(avail_bytes))
                            : e5rt::should_use_parallel_cold_load(k_cnt, static_cast<uint64_t>(avail_bytes));
    if (allow_parallel_stages && par_ok) {
        max_parallel_stages = k_cnt;
    } else {
        max_parallel_stages = 1;
    }
#else
    constexpr bool e5_warm = false;
    (void)min_coherent_entries;
#endif

    if (k_cnt == 1 || max_parallel_stages <= 1) {
        const auto t_bk0 = Clock::now();
        alloc_chain_backing(chain);
#if TARGET_OS_IPHONE
        if (out_backing_ms)
            *out_backing_ms = ms_since(t_bk0);
#else
        (void)t_bk0;
#endif
    } else {
        deferred_backing_alloc = true;
    }
    bool seq_purged_e5 = false;
    const uint32_t chain_base_completed = progress ? progress->completed.load(std::memory_order_relaxed) : 0u;
    const uint32_t chain_base_warm = progress ? progress->warm.load(std::memory_order_relaxed) : 0u;
    if (k_cnt == 1 || max_parallel_stages <= 1) {
        StageLoadOptions seq_opts{};
        seq_opts.function_name = function_name;
        seq_opts.known_warm_cache = e5_warm;
        seq_opts.allow_self_heal = true;
        seq_opts.out_purged_e5 = &seq_purged_e5;
        seq_opts.out_stage_ms = out_stage_ms;
#if TARGET_OS_IPHONE
        seq_opts.out_stage_start_ms = out_stage_start_ms;
        seq_opts.out_stage_end_ms = out_stage_end_ms;
        seq_opts.out_unit_bind_ms = out_unit_bind_ms;
#endif
        seq_opts.out_rdadvise_ms = out_rdadvise_ms;
        seq_opts.progress = progress;
#if TARGET_OS_IPHONE
        seq_opts.ios_env = &local_env;
        seq_opts.prechecked_e5_bundles = &e5_counts.e5_bundles;
        seq_opts.before_last_stage = before_last_stage;
        seq_opts.before_last_ctx = before_last_ctx;
        seq_opts.out_needs_vault_snapshot = &needs_vault_snapshot;
#endif
        (void)load_stages_sequential(stage_paths, chain, seq_opts);
#if TARGET_OS_IPHONE
        if (seq_purged_e5)
            had_stamp = false;
#endif
    } else {
        if (progress)
            progress->emit(LoadPhase::compiling_stage);
#if TARGET_OS_IPHONE && !TARGET_OS_SIMULATOR
        const uint64_t before_par_fp = darwin_phys_footprint_bytes();
#endif
        if (out_stage_ms)
            out_stage_ms->assign(k_cnt, 0.0);
#if TARGET_OS_IPHONE
        if (out_stage_start_ms)
            out_stage_start_ms->assign(k_cnt, -1.0);
        if (out_stage_end_ms)
            out_stage_end_ms->assign(k_cnt, -1.0);
        os_log_t sp_log = os_log_create("dev.anedictate", "LoadProfile");
#endif
        if (out_rdadvise_ms)
            *out_rdadvise_ms = 0.0;
        const auto t_par_chain0 = Clock::now();
        std::vector<MLModel *> loaded_models(k_cnt, nil);
        std::vector<std::exception_ptr> stage_errors(k_cnt);
        std::atomic<size_t> next_slot{0};
        std::atomic<bool> failed{false};
        std::atomic<bool> did_cold_compile{false};

        struct StageLoadCtx {
            const std::vector<fs::path> *paths;
            MLModel *__strong *models;
            double *stage_ms;
            double *stage_start_ms;
            double *stage_end_ms;
            Clock::time_point chain_t0;
            std::exception_ptr *errors;
            std::atomic<size_t> *next;
            std::atomic<bool> *failed;
            std::atomic<bool> *did_cold;
            size_t count;
            double cold_threshold_ms;
            const char *fn_name;
            LoadProgressReporter *progress;
#if TARGET_OS_IPHONE
            os_log_t sp_log;
#endif
        } ctx{&stage_paths,
              loaded_models.data(),
              out_stage_ms ? out_stage_ms->data() : nullptr,
#if TARGET_OS_IPHONE
              out_stage_start_ms ? out_stage_start_ms->data() : nullptr,
              out_stage_end_ms ? out_stage_end_ms->data() : nullptr,
#else
              nullptr,
              nullptr,
#endif
              t_par_chain0,
              stage_errors.data(),
              &next_slot,
              &failed,
              &did_cold_compile,
              k_cnt,
              e5rt::parallel_stage_cold_threshold_ms(k_cnt, e5_warm),
              function_name,
              progress
#if TARGET_OS_IPHONE
              ,
              sp_log
#endif
        };

        // Longest-Processing-Time-First (LPT) dispatch: slot 0 allocates IOSurface backings in parallel with s2..s0 loads.
        CohereBucketChain *chain_ptr = deferred_backing_alloc ? &chain : nullptr;
        std::exception_ptr backing_err;
        std::atomic<double> backing_ms_atom{0.0};
        std::atomic<double> *backing_ms_ptr = &backing_ms_atom;
        dispatch_group_t io_grp = dispatch_group_create();
        if (chain_ptr) {
            std::exception_ptr *berr_ptr = &backing_err;
            dispatch_group_async(io_grp, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
                try {
                    const auto tb0 = Clock::now();
                    alloc_chain_backing(*chain_ptr);
                    backing_ms_ptr->store(ms_since(tb0), std::memory_order_relaxed);
                } catch (...) {
                    *berr_ptr = std::current_exception();
                }
            });
        }
        dispatch_apply_f(k_cnt, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &ctx,
                         [](void *raw, size_t) {
                             auto &c = *static_cast<StageLoadCtx *>(raw);
                             for (;;) {
                                 if (c.failed->load(std::memory_order_relaxed))
                                     return;
                                 const size_t slot = c.next->fetch_add(1, std::memory_order_relaxed);
                                 if (slot >= c.count)
                                     return;
                                 const size_t k = (c.count - 1) - slot;
                                 @autoreleasepool {
                                     try {
                                         const auto t0 = Clock::now();
                                         const double st0 = ms_since(c.chain_t0);
#if TARGET_OS_IPHONE
                                         const os_signpost_id_t sp_id = os_signpost_id_generate(c.sp_log);
                                         os_signpost_interval_begin(c.sp_log, sp_id, "stage_load_par", "stage=%zu", k);
#endif
                                         c.models[k] = coreml::load_model((*c.paths)[k], kTag, c.fn_name);
#if TARGET_OS_IPHONE
                                         os_signpost_interval_end(c.sp_log, sp_id, "stage_load_par", "stage=%zu", k);
#endif
                                         const double st1 = ms_since(c.chain_t0);
                                         const double dt = ms_since(t0);
                                         if (c.stage_ms)
                                             c.stage_ms[k] = dt;
                                         if (c.stage_start_ms)
                                             c.stage_start_ms[k] = st0;
                                         if (c.stage_end_ms)
                                             c.stage_end_ms[k] = st1;
                                         const bool was_warm = dt < c.cold_threshold_ms;
                                         if (!was_warm)
                                             c.did_cold->store(true, std::memory_order_relaxed);
                                         if (c.progress)
                                             c.progress->stage_finished(was_warm);
                                     } catch (...) {
                                         c.errors[k] = std::current_exception();
                                         c.failed->store(true, std::memory_order_relaxed);
                                         return;
                                     }
                                 }
                             }
                         });

        dispatch_group_wait(io_grp, DISPATCH_TIME_FOREVER);
#if TARGET_OS_IPHONE
        if (out_backing_ms)
            *out_backing_ms = backing_ms_atom.load(std::memory_order_relaxed);
#endif
        if (backing_err) {
            for (size_t k = 0; k < k_cnt; ++k)
                loaded_models[k] = nil;
            release_chain_io(chain);
            std::rethrow_exception(backing_err);
        }
        std::exception_ptr first_err;
        for (const auto &err : stage_errors) {
            if (err) {
                first_err = err;
                break;
            }
        }
        if (first_err) {
            for (size_t k = 0; k < k_cnt; ++k)
                loaded_models[k] = nil;
            std::string first_what = "parallel stage load failed";
            try {
                std::rethrow_exception(first_err);
            } catch (const std::exception &e) {
                first_what = e.what();
            } catch (...) {
            }
            if (!begin_cold_retry_after_stage_failure(stage_paths, first_what.c_str(), true, false
#if TARGET_OS_IPHONE
                                                      ,
                                                      local_env.os_ver, local_env.vault_root
#endif
                                                      ))
                std::rethrow_exception(first_err);
            if (progress)
                progress->reset_chain(chain_base_completed, chain_base_warm, LoadPhase::compiling_stage);
            StageLoadOptions retry_opts{};
            retry_opts.function_name = function_name;
            retry_opts.known_warm_cache = false;
            retry_opts.allow_self_heal = false;
            retry_opts.out_stage_ms = out_stage_ms;
            retry_opts.out_rdadvise_ms = out_rdadvise_ms;
            retry_opts.progress = progress;
#if TARGET_OS_IPHONE
            had_stamp = false;
            const size_t zero_e5 = 0;
            retry_opts.ios_env = &local_env;
            retry_opts.prechecked_e5_bundles = &zero_e5;
            retry_opts.out_needs_vault_snapshot = &needs_vault_snapshot;
#endif
            (void)load_stages_sequential(stage_paths, chain, retry_opts);
        } else {
            const auto tub0 = Clock::now();
            for (size_t k = 0; k < k_cnt; ++k) {
                chain.stages[k] = make_stage_unit(loaded_models[k], chain, k);
                loaded_models[k] = nil;
            }
#if TARGET_OS_IPHONE
            if (out_unit_bind_ms)
                *out_unit_bind_ms = ms_since(tub0);
#else
            (void)tub0;
#endif
            if (!chain.any_attn_mask)
                chain.in_attn = {};
            bool par_compiled_cold = did_cold_compile.load(std::memory_order_relaxed);
#if TARGET_OS_IPHONE
#if !TARGET_OS_SIMULATOR
            const size_t after_par_e5 =
                (par_compiled_cold || !had_stamp) ? count_compiled_e5_bundles(local_env.os_ver) : e5_counts.e5_bundles;
            if (had_stamp && after_par_e5 <= e5_counts.e5_bundles)
                par_compiled_cold = false;
            if (par_compiled_cold || !had_stamp)
                needs_vault_snapshot = true;
#else
            if (par_compiled_cold || !had_stamp)
                needs_vault_snapshot = true;
#endif
#if !TARGET_OS_SIMULATOR
            const uint64_t after_par_fp = darwin_phys_footprint_bytes();
            const bool par_fp_jump =
                (before_par_fp > 0 && after_par_fp > before_par_fp + e5rt::kCpuFallbackFootprintDeltaBytes);
            if (e5rt::did_chain_fall_back_to_cpu(e5_counts.e5_bundles, after_par_e5, k_cnt, before_par_fp, after_par_fp,
                                                 par_fp_jump)) {
                os_log_error(OS_LOG_DEFAULT,
                             "ane-dictate: cohere-coreml %s load hit CPU fallback (e5 %zu->%zu); retrying "
                             "sequentially",
                             e5_warm ? "parallel warm" : "parallel cold", e5_counts.e5_bundles, after_par_e5);
                {
                    std::error_code rm_ec;
                    fs::remove(stamp_file, rm_ec);
                }
                @autoreleasepool {
                    chain.stages.clear();
                    release_chain_io(chain);
                }
                malloc_zone_pressure_relief(nullptr, 0);
                // Parallel warm load encountered an unexpected E5 cache miss / plan build fallback (e.g. different
                // filesystem path with a matching stamp). Retry once sequentially; `load_stages_sequential` still
                // fails loud via `throw_ane_cpu_fallback_error()` if ANE compilation genuinely falls back to CPU.
                had_stamp = false;
                sanitize_and_restore_e5_cache(/*reset_if_incomplete=*/false, local_env.os_ver, local_env.vault_root);
                alloc_chain_backing(chain);
                chain.stages.resize(k_cnt);
                if (progress)
                    progress->reset_chain(chain_base_completed, chain_base_warm, LoadPhase::compiling_stage);
                StageLoadOptions fallback_opts{};
                fallback_opts.function_name = function_name;
                fallback_opts.known_warm_cache = false;
                fallback_opts.allow_self_heal = false;
                fallback_opts.out_stage_ms = out_stage_ms;
                fallback_opts.out_rdadvise_ms = out_rdadvise_ms;
                fallback_opts.progress = progress;
                fallback_opts.ios_env = &local_env;
                fallback_opts.out_needs_vault_snapshot = &needs_vault_snapshot;
                (void)load_stages_sequential(stage_paths, chain, fallback_opts);
            }
#endif
#endif
            if (par_compiled_cold)
                malloc_zone_pressure_relief(nullptr, 0);
        }
    }

#if TARGET_OS_IPHONE
    if (!had_stamp) {
        e5rt::write_warm_stamp(stamp_file, stamp_fp);
    }
    if (out_needs_vault_snapshot)
        *out_needs_vault_snapshot = needs_vault_snapshot;
    if (needs_vault_snapshot && !defer_async_vault_snapshot)
        persist_stamped_e5_vault_snapshot(local_env.os_ver, local_env.vault_root, stamp_file, stamp_fp);
#endif

    return chain;
}

int read_cohere_enc_layers(const fs::path &vocab_path) {
    if (const auto dims = peek_cohere_encoder_dims(vocab_path))
        return dims->enc_layers;
    const CohereVocab voc = load_cohere_vocab(vocab_path.string());
    return voc.enc_layers;
}

bool prewarm_cohere_stages(const std::vector<fs::path> &stage_paths, const char *fn_name, size_t min_coherent_entries,
                           bool reset_if_incomplete) {
    const size_t k_cnt = stage_paths.size();
    if (k_cnt == 0)
        return false;
#if TARGET_OS_IPHONE
    const IosE5Env ios_env = make_ios_e5_env();
    const std::string stamp_fp = stage_cache_fingerprint_for_env(stage_paths, ios_env, fn_name);
    const fs::path stamp_file = e5rt::warm_stamp_path(ios_env.vault_root, stamp_fp);
    bool had_stamp = e5rt::has_warm_stamp(stamp_file, stamp_fp);
    e5rt::E5CacheCounts e5_counts = count_e5_cache_entries(ios_env.os_ver);
    if (had_stamp && e5rt::is_coherent_warm_cache(e5_counts, min_coherent_entries))
        return false;
    sanitize_and_restore_e5_cache(reset_if_incomplete, ios_env.os_ver, ios_env.vault_root,
                                  had_stamp ? min_coherent_entries : 1, /*allow_vault_restore=*/had_stamp);
    e5_counts = count_e5_cache_entries(ios_env.os_ver);
    if (had_stamp && e5rt::is_coherent_warm_cache(e5_counts, min_coherent_entries))
        return false;
    verify_cold_e5_storage_or_throw(stage_paths, false);
#if !TARGET_OS_SIMULATOR
    size_t initial_e5 = e5_counts.e5_bundles;
    uint64_t initial_fp = darwin_phys_footprint_bytes();
    uint64_t peak_stage_fp = initial_fp;
    bool any_stage_fp_jump = false;
#endif
#else
    (void)min_coherent_entries;
    (void)reset_if_incomplete;
#endif
    bool prewarm_self_healed = false;
#if TARGET_OS_IPHONE
    bool prev_did_cold_compile = false;
#endif
    for (size_t k = 0; k < k_cnt;) {
#if TARGET_OS_IPHONE
        if (k > 0 && prev_did_cold_compile)
            sanitize_and_restore_e5_cache(/*reset_if_incomplete=*/false, ios_env.os_ver, ios_env.vault_root, 1,
                                          /*allow_vault_restore=*/had_stamp);
#endif
#if TARGET_OS_IPHONE && !TARGET_OS_SIMULATOR
        const size_t stage_before_e5 = count_compiled_e5_bundles(ios_env.os_ver);
        const uint64_t stage_before_fp = darwin_phys_footprint_bytes();
        uint64_t observed_stage_delta = 0;
#endif
        bool fell_back = false;
        bool did_cold_compile = false;
        try {
            @autoreleasepool {
                MLModel *model = coreml::load_model(stage_paths[k], kTag, fn_name);
                (void)model;
#if TARGET_OS_IPHONE
#if !TARGET_OS_SIMULATOR
                const size_t stage_after_e5 = count_compiled_e5_bundles(ios_env.os_ver);
                const uint64_t stage_loaded_fp = darwin_phys_footprint_bytes();
                observed_stage_delta = (stage_loaded_fp > stage_before_fp) ? (stage_loaded_fp - stage_before_fp) : 0;
                did_cold_compile = (stage_after_e5 > stage_before_e5);
                fell_back = e5rt::did_stage_fall_back_to_cpu(stage_before_e5, stage_after_e5, stage_before_fp,
                                                             stage_loaded_fp);
                peak_stage_fp = std::max(peak_stage_fp, stage_loaded_fp);
                if (stage_before_fp > 0 && stage_loaded_fp > stage_before_fp + e5rt::kCpuFallbackFootprintDeltaBytes)
                    any_stage_fp_jump = true;
#endif
                if (did_cold_compile)
                    snapshot_e5_cache_to_vault(ios_env.os_ver, ios_env.vault_root);
#endif
                model = nil;
            }
        } catch (const std::exception &e) {
            if (!begin_cold_retry_after_stage_failure(stage_paths, e.what(), true, prewarm_self_healed
#if TARGET_OS_IPHONE
                                                      ,
                                                      ios_env.os_ver, ios_env.vault_root
#endif
                                                      ))
                throw;
            prewarm_self_healed = true;
#if TARGET_OS_IPHONE
            had_stamp = false;
            prev_did_cold_compile = false;
#if !TARGET_OS_SIMULATOR
            initial_e5 = 0;
            initial_fp = darwin_phys_footprint_bytes();
            peak_stage_fp = initial_fp;
            any_stage_fp_jump = false;
#endif
#endif
            k = 0;
            continue;
        }
#if TARGET_OS_IPHONE
        prev_did_cold_compile = did_cold_compile;
#endif
        malloc_zone_pressure_relief(nullptr, 0);
#if TARGET_OS_IPHONE && !TARGET_OS_SIMULATOR
        if (fell_back) {
            sanitize_and_restore_e5_cache(/*reset_if_incomplete=*/false, ios_env.os_ver, ios_env.vault_root);
            throw_ane_cpu_fallback_error();
        }
        if (e5rt::should_yield_after_cold_prewarm_stage(did_cold_compile, k + 1, k_cnt,
                                                         static_cast<uint64_t>(os_proc_available_memory()),
                                                         observed_stage_delta)) {
            // Low-RAM (< 64 MiB) iOS app extensions retain ~5-8 MiB of CoreML/MIL compiler singletons per cold
            // stage compile (~27 MiB peak against RunningBoard's 35 MiB per-process Jetsam ceiling). Yield
            // cleanly after persisting 1 newly compiled stage so the host recycles the AppExtensionProcess and
            // compiles the next stage from a fresh ~3 MiB heap with zero per-process-limit(7) kills.
            return true;
        }
#else
        (void)fell_back;
        (void)did_cold_compile;
#endif
        ++k;
    }
#if TARGET_OS_IPHONE
#if !TARGET_OS_SIMULATOR
    const size_t final_e5 = count_compiled_e5_bundles(ios_env.os_ver);
    if (e5rt::did_chain_fall_back_to_cpu(initial_e5, final_e5, k_cnt, initial_fp, peak_stage_fp, any_stage_fp_jump)) {
        sanitize_and_restore_e5_cache(/*reset_if_incomplete=*/false, ios_env.os_ver, ios_env.vault_root);
        throw_ane_cpu_fallback_error();
    }
#endif
    sanitize_and_restore_e5_cache(/*reset_if_incomplete=*/false, ios_env.os_ver, ios_env.vault_root);
    if (!had_stamp) {
        e5rt::write_warm_stamp(stamp_file, stamp_fp);
    }
    snapshot_e5_cache_to_vault(ios_env.os_ver, ios_env.vault_root);
#endif
    malloc_zone_pressure_relief(nullptr, 0);
    return false;
}

} // namespace

size_t expected_stage_count(int enc_layers) {
    const size_t n = expected_stage_count_or_zero(enc_layers);
    if (n == 0)
        throw std::runtime_error("cohere-coreml: invalid enc_layers=" + std::to_string(enc_layers));
    return n;
}

std::vector<fs::path> find_stage_dirs(const fs::path &dir, int cap) {
    std::error_code ec;
    const std::string suffix = "_t" + std::to_string(cap) + ".mlmodelc";
    if (fs::is_directory(dir / ("encoder_s0" + suffix), ec)) {
        std::vector<fs::path> stages;
        for (int s = 0;; ++s) {
            const fs::path cand = dir / ("encoder_s" + std::to_string(s) + suffix);
            if (!fs::is_directory(cand, ec))
                break;
            stages.push_back(cand);
        }
        return stages;
    }
    const fs::path single = dir / ("encoder_t" + std::to_string(cap) + ".mlmodelc");
    if (fs::is_directory(single, ec))
        return {single};
    return {};
}

std::vector<fs::path> find_multifunc_stage_dirs(const fs::path &dir) {
    std::error_code ec;
    if (fs::is_directory(dir / "encoder_s0.mlmodelc", ec)) {
        std::vector<fs::path> stages;
        for (int s = 0;; ++s) {
            const fs::path cand = dir / ("encoder_s" + std::to_string(s) + ".mlmodelc");
            if (!fs::is_directory(cand, ec))
                break;
            stages.push_back(cand);
        }
        return stages;
    }
    const fs::path single = dir / "encoder.mlmodelc";
    if (fs::is_directory(single, ec))
        return {single};
    return {};
}

void validate_stage_dirs(const std::vector<fs::path> &stages, int enc_layers, int cap, bool multifunction,
                         size_t manifest_stage_count) {
    if (stages.empty()) {
        throw std::runtime_error("cohere-coreml: expected encoder stage(s) for " + std::to_string(enc_layers) +
                                 " layers (T=" + std::to_string(cap) + "), found 0");
    }
    if (!is_valid_stage_count(enc_layers, stages.size())) {
        const size_t want = expected_stage_count(enc_layers);
        throw std::runtime_error("cohere-coreml: invalid encoder stage count " + std::to_string(stages.size()) +
                                 " for " + std::to_string(enc_layers) + " layers (T=" + std::to_string(cap) +
                                 ", default=" + std::to_string(want) + ")");
    }
    if (manifest_stage_count > 0 && stages.size() != manifest_stage_count) {
        throw std::runtime_error("cohere-coreml: manifest declares " + std::to_string(manifest_stage_count) +
                                 " encoder stage(s), found " + std::to_string(stages.size()));
    }
    if (stages.size() == 1) {
        const std::string want_name = multifunction ? "encoder.mlmodelc" : ("encoder_t" + std::to_string(cap) + ".mlmodelc");
        if (stages[0].filename().string() != want_name) {
            throw std::runtime_error("cohere-coreml: expected single-stage " + want_name + " for " +
                                     std::to_string(enc_layers) + " layers, found " + stages[0].filename().string());
        }
    }
}

std::optional<PeekedEncoderDims> peek_cohere_encoder_dims(const fs::path &vocab_path) noexcept {
    const int fd = ::open(vocab_path.c_str(), O_RDONLY);
    if (fd < 0)
        return std::nullopt;
    char buf[4096];
    const ssize_t n = ::pread(fd, buf, sizeof(buf), 0);
    ::close(fd);
    if (n <= 2)
        return std::nullopt;
    try {
        JsonReader r(std::string_view(buf, static_cast<size_t>(n)), "cohere_vocab.json");
        r.expect('{');
        if (r.try_consume('}'))
            return std::nullopt;
        PeekedEncoderDims dims{};
        bool saw_hidden = false;
        bool saw_layers = false;
        for (;;) {
            const std::string key = r.read_string();
            r.expect(':');
            if (key == "enc_hidden") {
                dims.enc_hidden = r.read_int();
                saw_hidden = true;
            } else if (key == "enc_layers") {
                dims.enc_layers = r.read_int();
                saw_layers = true;
            } else {
                r.skip_value();
            }
            if (saw_hidden && saw_layers)
                return (dims.enc_hidden > 0 && dims.enc_layers > 0) ? std::optional<PeekedEncoderDims>(dims)
                                                                    : std::nullopt;
            if (r.try_consume('}'))
                return std::nullopt;
            r.expect(',');
        }
    } catch (...) {
        return std::nullopt;
    }
}

CohereResolvedPaths resolve_cohere_paths(const std::string &model_dir, Precision precision, CoreMLBuckets buckets,
                                         const BundleInfo *bundle_info) {
    if (bundle_info) {
        const fs::path bundle_dir(bundle_info->bundle_dir);
        std::vector<fs::path> t112;
        std::vector<fs::path> t32;
        const bool multifunction = bundle_info->is_multifunction;
        if (bundle_info->layout == EncoderLayout::staged_chain) {
            t112.reserve(bundle_info->stage_count);
            for (size_t s = 0; s < bundle_info->stage_count; ++s) {
                t112.push_back(bundle_dir /
                               (multifunction ? ("encoder_s" + std::to_string(s) + ".mlmodelc")
                                              : ("encoder_s" + std::to_string(s) + "_t112.mlmodelc")));
            }
            if (buckets == CoreMLBuckets::both && bundle_info->has_t32_bucket) {
                if (multifunction) {
                    t32 = t112;
                } else {
                    t32.reserve(bundle_info->stage_count);
                    for (size_t s = 0; s < bundle_info->stage_count; ++s)
                        t32.push_back(bundle_dir / ("encoder_s" + std::to_string(s) + "_t32.mlmodelc"));
                }
            }
        } else {
            t112.push_back(bundle_dir / (multifunction ? "encoder.mlmodelc" : "encoder_t112.mlmodelc"));
            if (buckets == CoreMLBuckets::both && bundle_info->has_t32_bucket)
                t32.push_back(bundle_dir / (multifunction ? "encoder.mlmodelc" : "encoder_t32.mlmodelc"));
        }
        return {std::move(t32), std::move(t112), fs::path(bundle_info->head_path), fs::path(bundle_info->vocab_path),
                multifunction};
    }

    const fs::path root(model_dir);
    const fs::path sub = root / coreml_subdir_name(precision);

    std::error_code sub_ec;
    const bool has_sub = fs::is_directory(sub, sub_ec);
    fs::path bundle_dir = has_sub ? sub : root;
    bool multifunction = false;
    std::vector<fs::path> t112 = has_sub ? find_stage_dirs(bundle_dir, bucket_large) : std::vector<fs::path>{};
    if (has_sub && t112.empty()) {
        t112 = find_multifunc_stage_dirs(bundle_dir);
        if (!t112.empty())
            multifunction = true;
    }
    if (t112.empty()) {
        t112 = find_stage_dirs(root, bucket_large);
        if (!t112.empty()) {
            bundle_dir = root;
        } else {
            t112 = find_multifunc_stage_dirs(root);
            if (!t112.empty()) {
                bundle_dir = root;
                multifunction = true;
            } else {
                throw std::runtime_error(
                    "cohere-coreml: missing " + (sub / "encoder_t112.mlmodelc").string() +
                    " (or encoder_s0_t112.mlmodelc / encoder_s0.mlmodelc); export with: "
                    "ane-weights cohere-pipeline --model \"" + model_dir + "\" --out <dir>");
            }
        }
    }

    std::vector<fs::path> t32;
    if (buckets == CoreMLBuckets::both) {
        if (multifunction) {
            t32 = t112;
        } else {
            t32 = find_stage_dirs(bundle_dir, bucket_small);
            if (t32.size() != t112.size())
                t32.clear();
        }
    }

    fs::path weights_path = require_bundle_file(bundle_dir, root, "cpu_head.safetensors");
    fs::path vocab_path = require_bundle_file(bundle_dir, root, "cohere_vocab.json");
    return {std::move(t32), std::move(t112), std::move(weights_path), std::move(vocab_path), multifunction};
}

MLMultiArray *run_cohere_stages(CohereBucketChain &b, const char *err_prefix) {
    MLMultiArray *final_arr = nil;
    const size_t k_cnt = b.stages.size();
    // In ping-pong mode (k_cnt >= 2), stage 1 overwrites io_bufs[0] across [0..cap). Mark the full capacity dirty
    // before prediction so a mid-chain failure cannot leave stale FP16 padding unzeroed on the next call.
    if (k_cnt >= 2)
        b.last_x_valid_t = b.cap;
    for (size_t k = 0; k < k_cnt; ++k) {
        CohereStageUnit &u = b.stages[k];
        NSError *err = nil;
        id<MLFeatureProvider> out_provider = [u.model predictionFromFeatures:u.inputs options:u.options error:&err];
        if (!out_provider)
            throw std::runtime_error(std::string(err_prefix) + " prediction failed at stage " + std::to_string(k) +
                                     ": " + coreml::ns_error_str(err));
        MLMultiArray *out_arr = [out_provider featureValueForName:@"enc_final"].multiArrayValue;
        if (!out_arr)
            throw std::runtime_error(std::string(err_prefix) + " missing 'enc_final' output feature");
        if (k + 1 < k_cnt) {
            if (out_arr != u.expected_out)
                coreml::copy_planar_f16_output(out_arr, b.enc_hidden, b.cap, u.expected_out, kTag,
                                               "intermediate stage");
        } else {
            final_arr = out_arr;
        }
    }
    return final_arr;
}

void bind_stage_io(CohereStageUnit &u, CohereBucketChain &chain, size_t k) {
    NSMutableDictionary<NSString *, id> *feat_dict = [NSMutableDictionary dictionaryWithCapacity:3];
    feat_dict[@"x"] = chain.io_bufs[k % 2].array;
    feat_dict[@"valid_mask"] = chain.in_valid.array;
    if (u.has_attn_mask) {
        if (!chain.in_attn.array)
            chain.in_attn = coreml::make_fp16_array(1, chain.cap, kTag);
        feat_dict[@"attn_mask"] = chain.in_attn.array;
    }
    NSError *err = nil;
    u.inputs = [[MLDictionaryFeatureProvider alloc] initWithDictionary:feat_dict error:&err];
    if (!u.inputs)
        throw std::runtime_error("cohere-coreml: failed to create feature provider: " + coreml::ns_error_str(err));
    u.expected_out = chain.io_bufs[(k + 1) % 2].array;
    u.options = [[MLPredictionOptions alloc] init];
    u.options.outputBackings = @{@"enc_final" : u.expected_out};
}

void release_chain_io(CohereBucketChain &chain) noexcept {
    for (CohereStageUnit &u : chain.stages) {
        u.inputs = nil;
        u.options = nil;
        u.expected_out = nil;
    }
    std::vector<coreml::Fp16Backing>().swap(chain.io_bufs);
    chain.in_attn = {};
    chain.in_valid = {};
    chain.last_mask_t = -1;
    chain.last_x_valid_t = 0;
}

// Note: alloc_chain_backing() already faults and zeros all 4 IOSurface-backed MLMultiArray buffers at load time, and
// prepare_piece_inputs() writes exact attn_mask / valid_mask values on first use (last_mask_t == -1), avoiding a ~51 ms
// synchronous dummy 48-layer ANE inference pass on the load critical path.
void alloc_chain_backing(CohereBucketChain &chain) {
    chain.io_bufs.resize(2);
    chain.io_bufs[0] = coreml::make_fp16_array(chain.enc_hidden, chain.cap, kTag);
    chain.io_bufs[1] = coreml::make_fp16_array(chain.enc_hidden, chain.cap, kTag);
    chain.in_valid = coreml::make_fp16_array(1, chain.cap, kTag);
    // Padded encoder buckets (cap > 1) always bind attn_mask; pre-allocating here ensures parallel warm loads
    // overlap all 4 IOSurface kernel allocations concurrently with LPT stage loads instead of stalling in bind_stage_io.
    if (chain.cap > 1 || chain.any_attn_mask)
        chain.in_attn = coreml::make_fp16_array(1, chain.cap, kTag);
    else
        chain.in_attn = {};
    chain.last_mask_t = -1;
    chain.last_x_valid_t = 0;
}

void ensure_chain_io(CohereBucketChain &chain) {
    if (chain.io_bufs.size() == 2)
        return;
    try {
        alloc_chain_backing(chain);
        for (size_t k = 0; k < chain.stages.size(); ++k)
            bind_stage_io(chain.stages[k], chain, k);
    } catch (...) {
        release_chain_io(chain);
        throw;
    }
}

CohereStageUnit make_stage_unit(MLModel *model, CohereBucketChain &chain, size_t k) {
    CohereStageUnit u{};
    u.model = model;
    u.has_attn_mask = (u.model.modelDescription.inputDescriptionsByName[@"attn_mask"] != nil);
    if (chain.cap > 1 && !u.has_attn_mask) {
        throw std::runtime_error("cohere-coreml: padded encoder stage " + std::to_string(k) + " (T=" +
                                 std::to_string(chain.cap) + ") is missing required 'attn_mask' input");
    }
    if (u.has_attn_mask)
        chain.any_attn_mask = true;
    bind_stage_io(u, chain, k);
    return u;
}

namespace {

OverlappedLoadResult load_chains_overlapped(const CohereResolvedPaths &paths, int enc_hidden,
                                            std::optional<CohereVocab> &preloaded_voc, bool prewarm_team,
                                            bool allow_parallel_large, bool load_small_now,
                                            HeadOverlapMode head_mode, const char *fn_large, const char *fn_small,
                                            size_t min_e5_entries, LoadProgressReporter *progress
#if TARGET_OS_IPHONE
                                            ,
                                            const IosE5Env &ios_env, const PrecheckedIosE5State &prechecked_large,
                                            const PrecheckedIosE5State *prechecked_small, bool record_t32_stages
#endif
) {
    std::optional<CohereCpuHead> head_opt;
    std::optional<CohereBucketChain> small;
    CohereBucketChain large;
    std::vector<double> t112_ms;
    std::vector<double> t112_start_ms;
    std::vector<double> t112_end_ms;
    std::vector<double> t32_ms;
    double rdadvise_ms = 0.0;
    double backing_ms = 0.0;
    double unit_bind_ms = 0.0;
    double t112_total_ms = 0.0;
    double t32_total_ms = 0.0;
    double head_ms = 0.0;
    double overlap_ms = 0.0;

    auto load_small_chain = [&](
#if TARGET_OS_IPHONE
                                bool *out_need_small_snap
#endif
                            ) {
        if (!load_small_now)
            return;
        double small_ra_ms = 0.0;
        const auto t_s0 = Clock::now();
        small = make_cohere_chain(paths.t32_stages, bucket_small, enc_hidden, /*allow_parallel_warm=*/false, fn_small,
                                  paths.t32_stages.size(),
#if TARGET_OS_IPHONE
                                  record_t32_stages ? &t32_ms : nullptr, &small_ra_ms, progress, &ios_env,
                                  prechecked_small, nullptr, nullptr, /*defer_async_vault_snapshot=*/true,
                                  out_need_small_snap
#else
                                  nullptr, &small_ra_ms, progress
#endif
        );
        rdadvise_ms += small_ra_ms;
        t32_total_ms = ms_since(t_s0);
    };

#if TARGET_OS_IPHONE
    bool need_large_snap = false;
    bool need_small_snap = false;
#endif

    if (head_mode == HeadOverlapMode::none) {
        const auto t_l0 = Clock::now();
        large = make_cohere_chain(paths.t112_stages, bucket_large, enc_hidden, allow_parallel_large, fn_large,
                                  min_e5_entries, &t112_ms, &rdadvise_ms, progress
#if TARGET_OS_IPHONE
                                  ,
                                  &ios_env, &prechecked_large, nullptr, nullptr, /*defer_async_vault_snapshot=*/true,
                                  &need_large_snap, &t112_start_ms, &t112_end_ms, &backing_ms, &unit_bind_ms
#endif
        );
        t112_total_ms = ms_since(t_l0);
        load_small_chain(
#if TARGET_OS_IPHONE
            &need_small_snap
#endif
        );
#if TARGET_OS_IPHONE
        if (need_large_snap || need_small_snap) {
            const std::string snap_os = ios_env.os_ver;
            const fs::path snap_vault = ios_env.vault_root;
            const fs::path snap_stamp_file = prechecked_large.stamp_file;
            const std::string snap_stamp_fp = prechecked_large.stamp_fp;
            dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
                persist_stamped_e5_vault_snapshot(snap_os, snap_vault, snap_stamp_file, snap_stamp_fp);
            });
        }
#endif
        malloc_zone_pressure_relief(nullptr, 0);
        if (progress)
            progress->emit(LoadPhase::loading_cpu_head);
        const auto t_h0 = Clock::now();
        CohereVocab voc = preloaded_voc ? std::move(*preloaded_voc) : load_cohere_vocab(paths.vocab_path.string());
        head_opt = load_cohere_cpu_head(paths.weights_path.string(), std::move(voc), prewarm_team);
        head_ms = ms_since(t_h0);
    } else {
        std::array<std::exception_ptr, 2> errors{};
        dispatch_group_t group = dispatch_group_create();
        dispatch_queue_attr_t head_q_attr =
            dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE, 0);
        dispatch_queue_t queue = dispatch_queue_create("dev.anedictate.cohere-head-load", head_q_attr);
        AsyncCpuHeadLoadCtx head_ctx{group,
                                     queue,
                                     paths.weights_path.string(),
                                     paths.vocab_path.string(),
                                     &preloaded_voc,
                                     prewarm_team,
                                     &head_opt,
                                     &head_ms,
                                     &errors[1]};
#if TARGET_OS_IPHONE
        const bool defer_head_to_last_stage = (head_mode == HeadOverlapMode::on_last_large_stage);
#else
        constexpr bool defer_head_to_last_stage = false;
#endif
        const auto t_par0 = Clock::now();
        if (!defer_head_to_last_stage)
            head_ctx.schedule();
        try {
            const auto t_l0 = Clock::now();
            large = make_cohere_chain(paths.t112_stages, bucket_large, enc_hidden, allow_parallel_large, fn_large,
                                      min_e5_entries, &t112_ms, &rdadvise_ms, progress
#if TARGET_OS_IPHONE
                                      ,
                                      &ios_env, &prechecked_large,
                                      defer_head_to_last_stage ? &AsyncCpuHeadLoadCtx::schedule_callback : nullptr,
                                      defer_head_to_last_stage ? &head_ctx : nullptr,
                                      /*defer_async_vault_snapshot=*/true, &need_large_snap, &t112_start_ms,
                                      &t112_end_ms, &backing_ms, &unit_bind_ms
#endif
            );
            t112_total_ms = ms_since(t_l0);
            if (!defer_head_to_last_stage) {
                load_small_chain(
#if TARGET_OS_IPHONE
                    &need_small_snap
#endif
                );
            }
        } catch (...) {
            errors[0] = std::current_exception();
        }
        if (progress && !errors[0])
            progress->emit(LoadPhase::loading_cpu_head);
        dispatch_group_wait(group, DISPATCH_TIME_FOREVER);
        for (const auto &err : errors) {
            if (err)
                std::rethrow_exception(err);
        }
        if (defer_head_to_last_stage) {
            load_small_chain(
#if TARGET_OS_IPHONE
                &need_small_snap
#endif
            );
        }
#if TARGET_OS_IPHONE
        if (need_large_snap || need_small_snap) {
            const std::string snap_os = ios_env.os_ver;
            const fs::path snap_vault = ios_env.vault_root;
            const fs::path snap_stamp_file = prechecked_large.stamp_file;
            const std::string snap_stamp_fp = prechecked_large.stamp_fp;
            dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
                persist_stamped_e5_vault_snapshot(snap_os, snap_vault, snap_stamp_file, snap_stamp_fp);
            });
        }
#endif
        overlap_ms = defer_head_to_last_stage ? t112_total_ms : ms_since(t_par0);
    }

    return OverlappedLoadResult{std::move(*head_opt),
                                std::move(small),
                                std::move(large),
                                std::move(t112_ms),
                                std::move(t112_start_ms),
                                std::move(t112_end_ms),
                                std::move(t32_ms),
                                rdadvise_ms,
                                backing_ms,
                                unit_bind_ms,
                                t112_total_ms,
                                t32_total_ms,
                                head_ms,
                                overlap_ms};
}

} // namespace

LoadedCohereCoreML load_cohere_coreml(const std::string &model_dir, Precision precision, CoreMLBuckets buckets,
                                      const BundleInfo *bundle_info, CoreMLLoadProgressFn on_progress,
                                      void *progress_ctx) {
    @autoreleasepool {
        LoadProgressReporter progress{on_progress, progress_ctx, 0, 0, 0};
        progress.emit(LoadPhase::checking_cache);
        const CohereResolvedPaths paths = resolve_cohere_paths(model_dir, precision, buckets, bundle_info);
        std::optional<CohereVocab> preloaded_voc;
        int enc_hidden = 0;
        int enc_layers = 0;
        if (const auto dims = peek_cohere_encoder_dims(paths.vocab_path)) {
            enc_hidden = dims->enc_hidden;
            enc_layers = dims->enc_layers;
        } else {
            preloaded_voc = load_cohere_vocab(paths.vocab_path.string());
            enc_hidden = preloaded_voc->enc_hidden;
            enc_layers = preloaded_voc->enc_layers;
        }
        const size_t manifest_stages = (bundle_info && bundle_info->from_manifest) ? bundle_info->stage_count : 0u;
        validate_stage_dirs(paths.t112_stages, enc_layers, bucket_large, paths.multifunction, manifest_stages);
#if TARGET_OS_IPHONE
        const size_t avail_bytes = os_proc_available_memory();
        const bool load_small = e5rt::should_enable_ios_small_bucket(!paths.t32_stages.empty(), paths.multifunction,
                                                                     static_cast<uint64_t>(avail_bytes));
#else
        const bool load_small = !paths.t32_stages.empty();
#endif
        if (load_small)
            validate_stage_dirs(paths.t32_stages, enc_layers, bucket_small, paths.multifunction, manifest_stages);
        const char *const fn_large = paths.multifunction ? "t112" : nullptr;
        const char *const fn_small = paths.multifunction ? "t32" : nullptr;
        const size_t min_e5_entries = paths.t112_stages.size();
        progress.total =
            static_cast<uint32_t>(paths.t112_stages.size() + (load_small ? paths.t32_stages.size() : 0u));

#if TARGET_OS_IPHONE
        const auto t_load_all0 = Clock::now();
        const auto t_e5_0 = Clock::now();
        const IosE5Env ios_env = make_ios_e5_env();
        const std::string large_stamp_fp =
            stage_cache_fingerprint_for_env(paths.t112_stages, ios_env, fn_large);
        const fs::path large_stamp_file = e5rt::warm_stamp_path(ios_env.vault_root, large_stamp_fp);
        const bool had_large_stamp = e5rt::has_warm_stamp(large_stamp_file, large_stamp_fp);
        e5rt::E5CacheCounts e5_counts = count_e5_cache_entries(ios_env.os_ver);
        const bool initial_coherent = e5rt::is_coherent_warm_cache(e5_counts, min_e5_entries);
        const e5rt::Action initial_action = e5rt::decide(e5rt::Observation{
            e5_counts.e5_bundles,
            min_e5_entries,
            UINT64_MAX,
            e5rt::required_cold_e5_storage_bytes(paths.t112_stages),
            had_large_stamp,
            initial_coherent,
            /*verified_vault=*/true,
            /*already_retried=*/false,
        });
        if (initial_action != e5rt::Action::use_warm) {
            sanitize_and_restore_e5_cache(/*reset_if_incomplete=*/true, ios_env.os_ver, ios_env.vault_root,
                                          had_large_stamp ? min_e5_entries : 1,
                                          /*allow_vault_restore=*/had_large_stamp);
            e5_counts = count_e5_cache_entries(ios_env.os_ver);
        }
        const double e5_hk_ms = ms_since(t_e5_0);
        const PrecheckedIosE5State prechecked_large{e5_counts, large_stamp_fp, large_stamp_file, had_large_stamp};
        const bool large_e5_warm = had_large_stamp && e5rt::is_coherent_warm_cache(e5_counts, min_e5_entries);
        const bool high_headroom = (avail_bytes >= (1024ULL << 20));
        const bool prewarm_team = (avail_bytes >= (64ULL << 20));
        const bool parallel_warm = e5rt::should_use_parallel_warm_load(
            e5_counts, min_e5_entries, had_large_stamp, static_cast<uint64_t>(avail_bytes));
        // Lens 2 syslog + DVT stackshot on physical iOS 27.3.1 A16 proved CoreML's client `com.apple.anef.p4`
        // weight serializer and `ANECompilerService` both serialize cold compiles anyway, so `parallel_cold(3)`
        // adds 3-thread flash contention and +17 MB peak RSS with zero overlap. Keep iOS cold loads strictly serial
        // (and overlap `cpu_head` behind the final stage when >= 512 MiB headroom); keep `parallel_warm` for warm loads.
        const bool parallel_cold = false;
        // On high-headroom hosts (>= 1 GiB free RAM), dispatch cold stages concurrently so client-side MIL parsing
        // and weight mmap overlap behind ANECompilerService's global serial queue (saving ~1.8-2 s and ~40 MB peak
        // on macOS vs serial, and dropping synchronous F_RDADVISE's ~1.02 s iOS stall). Low-RAM appex workers
        // remain strictly serialized stage-by-stage ahead of cpu_head.safetensors.
        if (e5rt::should_force_serial_cold_load(large_e5_warm, static_cast<uint64_t>(avail_bytes),
                                                e5rt::kWarmStageLoadProjectedDeltaBytes)) {
            bool load_small_now = load_small;
            bool t32_skipped_cold = false;
            std::optional<PrecheckedIosE5State> prechecked_small;
            if (!large_e5_warm && load_small) {
                const std::string small_stamp_fp =
                    stage_cache_fingerprint_for_env(paths.t32_stages, ios_env, fn_small);
                const fs::path small_stamp_file = e5rt::warm_stamp_path(ios_env.vault_root, small_stamp_fp);
                const bool had_small_stamp = e5rt::has_warm_stamp(small_stamp_file, small_stamp_fp);
                const size_t min_dual_entries = min_e5_entries + paths.t32_stages.size();
                if (e5rt::should_load_ios_small_bucket_on_cold_start(load_small, had_small_stamp, e5_counts,
                                                                    min_dual_entries)) {
                    prechecked_small.emplace(
                        PrecheckedIosE5State{e5_counts, small_stamp_fp, small_stamp_file, had_small_stamp});
                } else {
                    load_small_now = false;
                    t32_skipped_cold = true;
                    progress.total = static_cast<uint32_t>(paths.t112_stages.size());
                }
            }
            const bool overlap_head = e5rt::should_overlap_head_on_cold_final_stage(
                large_e5_warm, paths.t112_stages.size(), static_cast<uint64_t>(avail_bytes));
            const HeadOverlapMode head_mode =
                parallel_cold ? HeadOverlapMode::none
                              : (overlap_head ? HeadOverlapMode::on_last_large_stage : HeadOverlapMode::none);
            const char *const cold_mode = parallel_cold ? "parallel_cold" : "serial";
            OverlappedLoadResult loaded = load_chains_overlapped(
                paths, enc_hidden, preloaded_voc, prewarm_team, /*allow_parallel_large=*/parallel_cold, load_small_now,
                head_mode, fn_large, fn_small, min_e5_entries, &progress, ios_env, prechecked_large,
                prechecked_small ? &*prechecked_small : nullptr, /*record_t32_stages=*/true);
            progress.emit(LoadPhase::ready);
            const double total_ms = ms_since(t_load_all0);
            const double avail_mb = double(avail_bytes) / double(1ULL << 20);
#if !TARGET_OS_SIMULATOR
            const double fp_mb = double(darwin_phys_footprint_bytes()) / double(1ULL << 20);
#else
            const double fp_mb = -1.0;
#endif
            Transcriber::LoadTiming lt{};
            populate_load_timing_stages(lt, cold_mode, loaded.t112_ms);
            lt.e5_warm = large_e5_warm;
            lt.head_overlapped = (head_mode != HeadOverlapMode::none);
            lt.t32_skipped_cold = t32_skipped_cold;
            lt.e5_hk_ms = e5_hk_ms;
            lt.rdadvise_ms = loaded.rdadvise_ms;
            lt.t112_ms = loaded.t112_total_ms;
            lt.t32_ms = loaded.t32_total_ms;
            lt.head_ms = loaded.head_ms;
            lt.overlap_ms = loaded.overlap_ms;
            lt.avail_mb = avail_mb;
            lt.footprint_mb = fp_mb >= 0.0 ? fp_mb : 0.0;

            char stages_buf[256];
            size_t spos = 0;
            stages_buf[0] = '\0';
            for (size_t i = 0; i < loaded.t112_ms.size() && spos + 1 < sizeof(stages_buf); ++i) {
                const double st = loaded.t112_start_ms.size() > i ? loaded.t112_start_ms[i] : -1.0;
                const double se = loaded.t112_end_ms.size() > i ? loaded.t112_end_ms[i] : -1.0;
                const int w = std::snprintf(stages_buf + spos, sizeof(stages_buf) - spos, "%ss%zu=%.1f(%.0f..%.0f)",
                                            i == 0 ? "" : " ", i, loaded.t112_ms[i], st, se);
                if (w <= 0)
                    break;
                spos += std::min<size_t>(static_cast<size_t>(w), sizeof(stages_buf) - spos - 1);
            }
            char line[640];
            std::snprintf(line, sizeof(line),
                          "SILBA_LOAD_TIMING mode=%s warm=%d load_small=%d t32_skipped_cold=%d overlap_head=%d "
                          "avail_mb=%.1f fp_mb=%.1f e5_hk_ms=%.1f rdadvise_ms=%.1f backing_ms=%.1f bind_ms=%.1f "
                          "t112_ms=%.1f [%s] t32_ms=%.1f head_ms=%.1f total_ms=%.1f",
                          cold_mode, large_e5_warm ? 1 : 0, load_small_now ? 1 : 0, t32_skipped_cold ? 1 : 0,
                          (head_mode != HeadOverlapMode::none) ? 1 : 0, avail_mb, fp_mb, e5_hk_ms, loaded.rdadvise_ms,
                          loaded.backing_ms, loaded.unit_bind_ms, loaded.t112_total_ms, stages_buf,
                          loaded.t32_total_ms, loaded.head_ms, total_ms);
            emit_ios_load_timing_log(line);
            return LoadedCohereCoreML{std::move(loaded.head), std::move(loaded.small), std::move(loaded.large), lt};
        }

        const bool allow_parallel_stages = high_headroom && parallel_warm;
        OverlappedLoadResult loaded = load_chains_overlapped(
            paths, enc_hidden, preloaded_voc, prewarm_team, allow_parallel_stages, load_small,
            HeadOverlapMode::immediate, fn_large, fn_small, min_e5_entries, &progress, ios_env, prechecked_large,
            nullptr, /*record_t32_stages=*/false);
        progress.emit(LoadPhase::ready);
        const double total_ms = ms_since(t_load_all0);
        const double avail_mb = double(avail_bytes) / double(1ULL << 20);
#if !TARGET_OS_SIMULATOR
        const double fp_mb = double(darwin_phys_footprint_bytes()) / double(1ULL << 20);
#else
        const double fp_mb = -1.0;
#endif
        const char *const warm_mode = allow_parallel_stages ? "parallel_warm" : "serial_warm";
        Transcriber::LoadTiming lt{};
        populate_load_timing_stages(lt, warm_mode, loaded.t112_ms);
        lt.e5_warm = true;
        lt.head_overlapped = true;
        lt.t32_skipped_cold = false;
        lt.e5_hk_ms = e5_hk_ms;
        lt.rdadvise_ms = loaded.rdadvise_ms;
        lt.t112_ms = loaded.t112_total_ms;
        lt.t32_ms = loaded.t32_total_ms;
        lt.head_ms = loaded.head_ms;
        lt.overlap_ms = loaded.overlap_ms;
        lt.avail_mb = avail_mb;
        lt.footprint_mb = fp_mb >= 0.0 ? fp_mb : 0.0;

        char line[384];
        std::snprintf(line, sizeof(line),
                      "SILBA_LOAD_TIMING mode=%s warm=1 load_small=%d avail_mb=%.1f fp_mb=%.1f e5_hk_ms=%.1f "
                      "t112_ms=%.1f t32_ms=%.1f head_ms=%.1f overlap_ms=%.1f total_ms=%.1f",
                      warm_mode, load_small ? 1 : 0, avail_mb, fp_mb, e5_hk_ms, loaded.t112_total_ms,
                      loaded.t32_total_ms, loaded.head_ms, loaded.overlap_ms, total_ms);
        emit_ios_load_timing_log(line);

        return LoadedCohereCoreML{std::move(loaded.head), std::move(loaded.small), std::move(loaded.large), lt};
#else
        // Reap crashed-PID compiler temp bundles on macOS (e.g. ~315 MiB leaked .tmp.<pid>_*.bundle) and dispatch
        // stages concurrently so client-side MIL parsing/mmap overlap behind ANECompilerService's serial queue.
        reap_dead_compiler_tmp_bundles(macos_app_e5_bundle_cache_root_dir(), macos_app_e5_bundle_cache_os_dir());
        OverlappedLoadResult loaded = load_chains_overlapped(
            paths, enc_hidden, preloaded_voc, /*prewarm_team=*/true, /*allow_parallel_large=*/true, load_small,
            HeadOverlapMode::immediate, fn_large, fn_small, min_e5_entries, &progress);
        progress.emit(LoadPhase::ready);
        bool any_cold_stage = false;
        for (const double sm : loaded.t112_ms) {
            if (sm >= kColdCompileThresholdMs)
                any_cold_stage = true;
        }
        Transcriber::LoadTiming lt{};
        populate_load_timing_stages(lt, "macos_overlap", loaded.t112_ms);
        lt.e5_warm = !any_cold_stage && !loaded.t112_ms.empty();
        lt.head_overlapped = true;
        lt.t32_skipped_cold = false;
        lt.rdadvise_ms = loaded.rdadvise_ms;
        lt.t112_ms = loaded.t112_total_ms;
        lt.t32_ms = loaded.t32_total_ms;
        lt.head_ms = loaded.head_ms;
        lt.overlap_ms = loaded.overlap_ms;
        lt.footprint_mb = double(darwin_phys_footprint_bytes()) / double(1ULL << 20);
        return LoadedCohereCoreML{std::move(loaded.head), std::move(loaded.small), std::move(loaded.large), lt};
#endif
    }
}

} // namespace dictate::cohere::loader

namespace dictate {
namespace fs = std::filesystem;
using namespace cohere;
using namespace cohere::e5rt_platform;
using namespace cohere::loader;

CoreMLPlanStats inspect_coreml_plan(const std::string &model_dir, Precision precision, const std::string &bucket) {
    if (bucket != "encoder_t32" && bucket != "encoder_t112" && bucket != "encoder")
        throw std::invalid_argument("cohere-coreml: unknown bucket '" + bucket + "'");
    const CoreMLBuckets lookup = bucket == "encoder_t32" ? CoreMLBuckets::both : CoreMLBuckets::large_only;
    const CohereResolvedPaths paths = resolve_cohere_paths(model_dir, precision, lookup);
    const CohereVocab voc = load_cohere_vocab(paths.vocab_path.string());
    const std::vector<fs::path> &stages = (bucket == "encoder_t32") ? paths.t32_stages : paths.t112_stages;
    if (stages.empty())
        throw std::runtime_error("cohere-coreml: no compiled stages for " + bucket);
    validate_stage_dirs(stages, voc.enc_layers, bucket == "encoder_t32" ? bucket_small : bucket_large,
                        paths.multifunction);
    const char *const plan_fn = paths.multifunction ? (bucket == "encoder_t32" ? "t32" : "t112") : nullptr;
#if TARGET_OS_IPHONE
    const IosE5Env ios_env = make_ios_e5_env();
    const std::string plan_fp = stage_cache_fingerprint_for_env(stages, ios_env, plan_fn);
    const fs::path plan_file = e5rt::plan_cache_path(ios_env.vault_root, plan_fp, bucket);
    if (const auto cached = e5rt::read_cached_plan_stats(plan_file, plan_fp))
        return *cached;
    std::unordered_set<std::string> pre_plan_dirs;
    bool pre_plan_snapshot_ok = false;
    {
        const fs::path os_dir = e5_bundle_cache_os_dir(ios_env.os_ver);
        if (!os_dir.empty()) {
            std::error_code pre_ec;
            const fs::file_status st = fs::status(os_dir, pre_ec);
            if (st.type() == fs::file_type::not_found) {
                pre_plan_snapshot_ok = true;
            } else if (!pre_ec && fs::is_directory(st)) {
                for (fs::directory_iterator it(os_dir, pre_ec), end; !pre_ec && it != end; it.increment(pre_ec))
                    pre_plan_dirs.insert(it->path().filename().string());
                pre_plan_snapshot_ok = !pre_ec;
            }
        }
    }
#endif
    CoreMLPlanStats total{};
    for (const fs::path &st : stages) {
        @autoreleasepool {
            const CoreMLPlanStats s = coreml::inspect_mlmodelc_plan_sync(st, kTag, 120, st.string(), plan_fn);
            total.total_ops += s.total_ops;
            total.ane_ops += s.ane_ops;
            total.cpu_ops += s.cpu_ops;
            total.gpu_ops += s.gpu_ops;
            total.ane_cores = std::max(total.ane_cores, s.ane_cores);
        }
#if TARGET_OS_IPHONE
        if (pre_plan_snapshot_ok) {
            const fs::path os_dir = e5_bundle_cache_os_dir(ios_env.os_ver);
            std::error_code cl_ec;
            if (!os_dir.empty() && fs::is_directory(os_dir, cl_ec)) {
                for (fs::directory_iterator it(os_dir, cl_ec), end; !cl_ec && it != end; it.increment(cl_ec)) {
                    if (pre_plan_dirs.count(it->path().filename().string()) == 0) {
                        std::error_code rm_ec;
                        fs::remove_all(it->path(), rm_ec);
                    }
                }
            }
        }
        sanitize_and_restore_e5_cache(/*reset_if_incomplete=*/false, ios_env.os_ver, ios_env.vault_root);
#endif
        malloc_zone_pressure_relief(nullptr, 0);
    }
#if TARGET_OS_IPHONE
    e5rt::write_cached_plan_stats(plan_file, plan_fp, total);
#endif
    return total;
}

PrewarmResult prewarm_coreml_e5_cache(const std::string &model_dir, Precision precision) {
    const auto t0 = Clock::now();
    bool yielded_early = false;
    @autoreleasepool {
        const CohereResolvedPaths paths = resolve_cohere_paths(model_dir, precision, CoreMLBuckets::large_only);
        validate_stage_dirs(paths.t112_stages, read_cohere_enc_layers(paths.vocab_path), bucket_large,
                            paths.multifunction);
        malloc_zone_pressure_relief(nullptr, 0);
        const char *const fn_large = paths.multifunction ? "t112" : nullptr;
#if !TARGET_OS_IPHONE
        reap_dead_compiler_tmp_bundles(macos_app_e5_bundle_cache_root_dir(), macos_app_e5_bundle_cache_os_dir());
#endif
        yielded_early =
            prewarm_cohere_stages(paths.t112_stages, fn_large, paths.t112_stages.size(), /*reset_if_incomplete=*/true);
    }
    return PrewarmResult{ms_since(t0), yielded_early};
}

PrewarmResult prewarm_single_coreml_stage(const std::string &stage_mlmodelc_dir, size_t expected_total_stages) {
    const auto t0 = Clock::now();
    const fs::path stage_path(stage_mlmodelc_dir);
    std::error_code ec;
    if (stage_mlmodelc_dir.empty() || !fs::is_directory(stage_path, ec) ||
        (!fs::is_regular_file(stage_path / "coremldata.bin", ec) &&
         !fs::is_regular_file(stage_path / "model.mil", ec))) {
        throw std::runtime_error("cohere-coreml: invalid compiled stage .mlmodelc directory: " + stage_mlmodelc_dir);
    }
    const std::string fname = stage_path.filename().string();
    const bool is_multifunc =
        (fname == "encoder.mlmodelc") ||
        (starts_with(fname, "encoder_s") && ends_with(fname, ".mlmodelc") &&
         fname.find("_t") == std::string::npos);
    const char *const fn_large = is_multifunc ? "t112" : nullptr;

    @autoreleasepool {
#if TARGET_OS_IPHONE
        const IosE5Env ios_env = make_ios_e5_env();
        sanitize_and_restore_e5_cache(/*reset_if_incomplete=*/false, ios_env.os_ver, ios_env.vault_root);
        verify_cold_e5_storage_or_throw({stage_path}, /*cache_warm=*/false);
#if !TARGET_OS_SIMULATOR
        const size_t stage_before_e5 = count_compiled_e5_bundles(ios_env.os_ver);
        const uint64_t stage_before_fp = darwin_phys_footprint_bytes();
#endif
#else
        reap_dead_compiler_tmp_bundles(macos_app_e5_bundle_cache_root_dir(), macos_app_e5_bundle_cache_os_dir());
#endif
        MLModel *model = coreml::load_model(stage_path, kTag, fn_large);
        (void)model;
#if TARGET_OS_IPHONE
        snapshot_e5_cache_to_vault(ios_env.os_ver, ios_env.vault_root);
#if !TARGET_OS_SIMULATOR
        const size_t stage_after_e5 = count_compiled_e5_bundles(ios_env.os_ver);
        const uint64_t stage_loaded_fp = darwin_phys_footprint_bytes();
        const bool fell_back =
            e5rt::did_stage_fall_back_to_cpu(stage_before_e5, stage_after_e5, stage_before_fp, stage_loaded_fp);
#endif
#endif
        model = nil;
        malloc_zone_pressure_relief(nullptr, 0);
#if TARGET_OS_IPHONE
#if !TARGET_OS_SIMULATOR
        if (fell_back) {
            sanitize_and_restore_e5_cache(/*reset_if_incomplete=*/false, ios_env.os_ver, ios_env.vault_root);
            throw_ane_cpu_fallback_error();
        }
#endif
        sanitize_and_restore_e5_cache(/*reset_if_incomplete=*/false, ios_env.os_ver, ios_env.vault_root);
        if (expected_total_stages > 0) {
            const fs::path parent = stage_path.parent_path();
            const std::vector<fs::path> stages =
                is_multifunc ? find_multifunc_stage_dirs(parent) : find_stage_dirs(parent, bucket_large);
            if (stages.size() == expected_total_stages) {
                const e5rt::E5CacheCounts counts = count_e5_cache_entries(ios_env.os_ver);
                if (e5rt::is_coherent_warm_cache(counts, expected_total_stages)) {
                    const std::string stamp_fp = stage_cache_fingerprint_for_env(stages, ios_env, fn_large);
                    const fs::path stamp_file = e5rt::warm_stamp_path(ios_env.vault_root, stamp_fp);
                    if (!e5rt::has_warm_stamp(stamp_file, stamp_fp)) {
                        e5rt::write_warm_stamp(stamp_file, stamp_fp);
                    }
                    snapshot_e5_cache_to_vault(ios_env.os_ver, ios_env.vault_root);
                }
            }
        }
#else
        (void)expected_total_stages;
#endif
    }
    malloc_zone_pressure_relief(nullptr, 0);
    return PrewarmResult{ms_since(t0), false};
}

void sync_coreml_e5_cache_vault() {
#if TARGET_OS_IPHONE
    const std::string os_ver = os_build_version();
    const fs::path vault_root = ensure_e5_vault_root_dir();
    if (vault_root.empty())
        return;
    reap_dead_compiler_tmp_bundles(e5_bundle_cache_root_dir(), e5_bundle_cache_os_dir(os_ver));
    (void)e5rt::snapshot_e5_cache_to_vault(e5_bundle_cache_os_dir(os_ver), vault_root / os_ver);
#endif
}

} // namespace dictate
