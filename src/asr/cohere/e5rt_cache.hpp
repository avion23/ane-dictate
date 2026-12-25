#pragma once

#include "asr/coreml_types.hpp"
#include "core/types.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace dictate::cohere::e5rt {

inline constexpr uint64_t kDefaultStageWeightBytes = (350ULL << 20);
inline constexpr uint64_t kColdCompileHeadroomBytes = (96ULL << 20);
inline constexpr uint64_t kCpuFallbackFootprintDeltaBytes = (320ULL << 20);
inline constexpr uint64_t kMaxVaultSubBundleBytes = (4ULL << 20);
inline constexpr size_t kDefaultMaxE5Entries = 128;
static_assert(kDefaultMaxE5Entries >= 128);
inline constexpr uint64_t kIosDualBucketMinAvailBytes = (512ULL << 20);
inline constexpr uint64_t kSpeechWorkerPrewarmStageTransientPeakBytes = (24ULL << 20);
inline constexpr uint64_t kSpeechWorkerPrewarmCompactStageTransientPeakBytes = (14ULL << 20);
inline constexpr uint64_t kSpeechWorkerPrewarmRetainedPerStageBytes = (6ULL << 20);
inline constexpr uint64_t kSpeechWorkerPrewarmCompactRetainedPerStageBytes = (4ULL << 20);
inline constexpr uint64_t kSpeechWorkerPrewarmSafetyMarginBytes = (4ULL << 20);
inline constexpr uint64_t kWarmStageLoadProjectedDeltaBytes = (12ULL << 20);
inline constexpr size_t kDefaultMaxPlanCacheFiles = 8;
inline constexpr size_t kDefaultMaxWarmStampFiles = 8;

// Projected-peak yield gate for low-RAM SpeechWorker cold prewarm: yields after persisting a newly compiled stage
// when remaining available memory cannot cover max(observed_delta, floor) + retained + 4 MiB safety margin.
// For stage_count >= 6 (<= 8L stages, measured peakMiB 10.6..15.8 MiB vs 35 MiB Jetsam), uses a compact 14 MiB
// floor and 4 MiB retained estimate so multiple stages compile per spawn without O(K^2) warm re-loads.
constexpr bool should_yield_after_cold_prewarm_stage(bool did_cold_compile, size_t next_stage_index, size_t stage_count,
                                                     uint64_t avail_bytes,
                                                     uint64_t observed_stage_live_delta_bytes) noexcept {
    if (!did_cold_compile || next_stage_index >= stage_count)
        return false;
    const bool compact_stages = stage_count >= 6;
    const uint64_t floor_peak = compact_stages ? kSpeechWorkerPrewarmCompactStageTransientPeakBytes
                                               : kSpeechWorkerPrewarmStageTransientPeakBytes;
    const uint64_t retained = compact_stages ? kSpeechWorkerPrewarmCompactRetainedPerStageBytes
                                             : kSpeechWorkerPrewarmRetainedPerStageBytes;
    const uint64_t base_peak = observed_stage_live_delta_bytes > floor_peak ? observed_stage_live_delta_bytes : floor_peak;
    const uint64_t projected_next_peak = base_peak + retained + kSpeechWorkerPrewarmSafetyMarginBytes;
    return avail_bytes < projected_next_peak;
}

static_assert(!should_yield_after_cold_prewarm_stage(false, 1, 3, 0, 0));
static_assert(!should_yield_after_cold_prewarm_stage(true, 3, 3, 0, 0));
static_assert(!should_yield_after_cold_prewarm_stage(true, 4, 3, 0, 0));
static_assert(should_yield_after_cold_prewarm_stage(true, 1, 3, (34ULL << 20) - 1, 0));
static_assert(!should_yield_after_cold_prewarm_stage(true, 1, 3, 34ULL << 20, 0));
static_assert(should_yield_after_cold_prewarm_stage(true, 1, 3, 36ULL << 20, 30ULL << 20));
static_assert(!should_yield_after_cold_prewarm_stage(true, 1, 3, 40ULL << 20, 30ULL << 20));
static_assert(should_yield_after_cold_prewarm_stage(true, 1, 6, (22ULL << 20) - 1, 0));
static_assert(!should_yield_after_cold_prewarm_stage(true, 1, 6, 22ULL << 20, 0));
static_assert(should_yield_after_cold_prewarm_stage(true, 1, 6, 27ULL << 20, 20ULL << 20));
static_assert(!should_yield_after_cold_prewarm_stage(true, 1, 6, 28ULL << 20, 20ULL << 20));

// Forces serial cold load path when the large bucket E5 cache is cold or available memory is below projected delta.
constexpr bool should_force_serial_cold_load(bool large_e5_warm, uint64_t avail_bytes,
                                             uint64_t projected_load_delta_bytes) noexcept {
    return !large_e5_warm || avail_bytes < projected_load_delta_bytes;
}

static_assert(should_force_serial_cold_load(false, 1024ULL << 20, kWarmStageLoadProjectedDeltaBytes));
static_assert(should_force_serial_cold_load(true, kWarmStageLoadProjectedDeltaBytes - 1,
                                            kWarmStageLoadProjectedDeltaBytes));
static_assert(!should_force_serial_cold_load(true, kWarmStageLoadProjectedDeltaBytes,
                                             kWarmStageLoadProjectedDeltaBytes));

// On iOS, secondary t32 loading is safe only for shared-weight MultiFunction stages when
// os_proc_available_memory() has >= 512 MiB headroom (preventing Jetsam OOM in low-RAM extensions
// and double-loading legacy separate-weight _t32.mlmodelc bundles).
constexpr bool should_enable_ios_small_bucket(bool has_t32_stages, bool is_multifunction,
                                              uint64_t avail_bytes) noexcept {
    return has_t32_stages && is_multifunction && avail_bytes >= kIosDualBucketMinAvailBytes;
}

static_assert(should_enable_ios_small_bucket(true, true, kIosDualBucketMinAvailBytes));
static_assert(!should_enable_ios_small_bucket(true, true, kIosDualBucketMinAvailBytes - 1));
static_assert(!should_enable_ios_small_bucket(true, false, 4ULL << 30));
static_assert(!should_enable_ios_small_bucket(false, true, 4ULL << 30));

struct E5CacheCounts {
    size_t e5_bundles = 0;
    size_t milhash_dirs = 0;
};

constexpr bool is_coherent_warm_cache(const E5CacheCounts &c, size_t min_entries) noexcept {
    return c.e5_bundles >= min_entries && c.milhash_dirs >= min_entries && c.e5_bundles >= c.milhash_dirs;
}

// During a cold t112 load (!large_e5_warm), only load t32 synchronously if t32 itself is already warm
// (matching warm stamp AND coherent E5 cache covering t112 + t32); otherwise skip t32 on the critical path.
constexpr bool should_load_ios_small_bucket_on_cold_start(bool load_small_enabled, bool had_small_stamp,
                                                          const E5CacheCounts &c,
                                                          size_t min_dual_entries) noexcept {
    return load_small_enabled && had_small_stamp && is_coherent_warm_cache(c, min_dual_entries);
}

static_assert(should_load_ios_small_bucket_on_cold_start(true, true, E5CacheCounts{6, 6}, 6));
static_assert(!should_load_ios_small_bucket_on_cold_start(true, false, E5CacheCounts{6, 6}, 6));
static_assert(!should_load_ios_small_bucket_on_cold_start(true, true, E5CacheCounts{3, 3}, 6));
static_assert(!should_load_ios_small_bucket_on_cold_start(false, true, E5CacheCounts{6, 6}, 6));

// During a cold load, overlap vocab + cpu_head + LaneTeam behind the final stage s_{K-1} only when available
// memory has >= 512 MiB headroom (keeping low-RAM appex workers strictly serialized).
constexpr bool should_overlap_head_on_cold_final_stage(bool large_e5_warm, size_t stage_count,
                                                       uint64_t avail_bytes) noexcept {
    return !large_e5_warm && stage_count > 0 && avail_bytes >= kIosDualBucketMinAvailBytes;
}

static_assert(should_overlap_head_on_cold_final_stage(false, 3, kIosDualBucketMinAvailBytes));
static_assert(should_overlap_head_on_cold_final_stage(false, 1, kIosDualBucketMinAvailBytes));
static_assert(!should_overlap_head_on_cold_final_stage(false, 3, kIosDualBucketMinAvailBytes - 1));
static_assert(!should_overlap_head_on_cold_final_stage(true, 3, 4ULL << 30));
static_assert(!should_overlap_head_on_cold_final_stage(false, 0, 4ULL << 30));

// Issues non-blocking kernel read-ahead (Darwin F_RDADVISE) for a single regular file. Fails soft on missing
// files, directories, special files, or unsupported filesystems.
bool advise_file_readahead(const std::filesystem::path &path) noexcept;

size_t advise_stage_readahead(const std::filesystem::path &stage_dir) noexcept;

constexpr uint64_t fnv1a_64(std::string_view s) noexcept {
    uint64_t h = 14695981039346656037ULL;
    for (const char ch : s) {
        h ^= uint64_t(static_cast<unsigned char>(ch));
        h *= 1099511628211ULL;
    }
    return h;
}

static_assert(fnv1a_64("") == 14695981039346656037ULL && fnv1a_64("abc") == 0xE71FA2190541574BULL);

constexpr bool is_ascii_ws(char ch) noexcept {
    return ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n';
}

constexpr bool is_valid_milhash_token(std::string_view s) noexcept {
    if (s.size() < 32 || s.size() > 128)
        return false;
    for (const char ch : s) {
        const bool ok = (ch >= '0' && ch <= '9') || (ch >= 'A' && ch <= 'F') || (ch >= 'a' && ch <= 'f') ||
                        ch == '_' || ch == '-';
        if (!ok)
            return false;
    }
    return true;
}

constexpr bool is_compiler_tmp_bundle_name(std::string_view name) noexcept {
    if (!ends_with(name, ".bundle"))
        return false;
    return starts_with(name, ".tmp.") || name.find(".tmp.") != std::string_view::npos;
}

static_assert(is_compiler_tmp_bundle_name(".tmp.abc.bundle") && is_compiler_tmp_bundle_name("H15.tmp.123.bundle") &&
              !is_compiler_tmp_bundle_name("H15.bundle") && !is_compiler_tmp_bundle_name(".tmp.notbundle"));

// Matches std::filesystem::path(filename).extension() == ext with zero heap/path construction.
constexpr bool has_nonempty_stem_ext(std::string_view filename, std::string_view ext) noexcept {
    return !ext.empty() && filename.size() > ext.size() && ends_with(filename, ext);
}

static_assert(has_nonempty_stem_ext("H15.e5", ".e5") && has_nonempty_stem_ext("H15.bundle", ".bundle") &&
              has_nonempty_stem_ext("..e5", ".e5") && !has_nonempty_stem_ext(".e5", ".e5") &&
              !has_nonempty_stem_ext(".bundle", ".bundle") && !has_nonempty_stem_ext("H15.e5.tmp", ".e5"));

int64_t path_mtime_ns(const std::filesystem::path &p) noexcept;

void copy_path_mtime(const std::filesystem::path &src, const std::filesystem::path &dst) noexcept;

struct E5SubBundleInspection {
    bool has_analytics = false;
    bool has_e5 = false;
    bool has_anehash = false;
    bool saw_main_ane_dir = false;
    uint64_t total_bytes = 0;
    int64_t newest_e5_mtime_ns = 0;
};

E5SubBundleInspection inspect_e5_sub_bundle(const std::filesystem::path &sub_bundle);

// On iOS 27+, a compiled ANE E5BundleCache entry in the app sandbox stores only H15.e5 (~3 KB) +
// main/main_ane/model.anehash (129 B) while aned retains the hardware binary in its system daemon cache.
constexpr bool is_complete_e5_sub_bundle(const E5SubBundleInspection &info) noexcept {
    return !info.has_analytics && info.has_e5 && (!info.saw_main_ane_dir || info.has_anehash);
}

// Lightweight completeness predicate skipping stat/mtime and unused byte summation (early-exits on analytics.mil).
bool has_complete_e5_sub_bundle(const std::filesystem::path &sub_bundle);

std::string read_trimmed_milhash_target(const std::filesystem::path &milhash_file);

constexpr uint64_t kIosParallelWarmMinAvailBytes = 1024ULL << 20;
inline constexpr double kSingleStageColdCompileThresholdMs = 1500.0;

// Under parallel_warm dispatch_apply_f(K), all K stages start t0 concurrently at t=0 while aned binds them
// sequentially, so the K-th warm stage's queued wall time is ~K * single_stage_warm_ms (~1.35-1.85 s for K=3).
// Scaling the warm classification ceiling by K prevents false-positive cold vault snapshots (+1.24 s stall).
constexpr double parallel_stage_cold_threshold_ms(size_t stage_count, bool known_warm_cache) noexcept {
    return (known_warm_cache && stage_count > 1)
               ? (kSingleStageColdCompileThresholdMs * static_cast<double>(stage_count))
               : kSingleStageColdCompileThresholdMs;
}

static_assert(parallel_stage_cold_threshold_ms(3, true) == 4500.0);
static_assert(parallel_stage_cold_threshold_ms(3, false) == 1500.0);
static_assert(parallel_stage_cold_threshold_ms(1, true) == 1500.0);
static_assert(parallel_stage_cold_threshold_ms(0, true) == 1500.0);

// Parallel multi-stage ANE loading is only safe on iOS when BOTH the E5 cache has enough coherent bundles
// AND a matching warm stamp exists for the exact stage fingerprint being loaded (preventing concurrent cold
// E5 compiles when an older/different model path already populated the cache) with >= 1 GiB headroom.
constexpr bool should_use_parallel_warm_load(const E5CacheCounts &c, size_t min_entries, bool had_stamp,
                                             uint64_t avail_bytes) noexcept {
    return is_coherent_warm_cache(c, min_entries) && had_stamp && avail_bytes >= kIosParallelWarmMinAvailBytes;
}

// On high-headroom hosts (>= 1 GiB free RAM), dispatching all cold stages concurrently overlaps client-side
// MIL parsing/hashing (~1.0 s/stage) behind ANECompilerService's global serial queue while lowering steady-state
// footprint; low-RAM app extensions (e.g. SilbaSpeechWorker's 35 MiB ceiling) stay strictly serialized.
constexpr bool should_use_parallel_cold_load(size_t stage_count, uint64_t avail_bytes) noexcept {
    return stage_count > 1 && avail_bytes >= kIosParallelWarmMinAvailBytes;
}

static_assert(should_use_parallel_cold_load(3, kIosParallelWarmMinAvailBytes));
static_assert(!should_use_parallel_cold_load(3, kIosParallelWarmMinAvailBytes - 1));
static_assert(!should_use_parallel_cold_load(1, 4ULL << 30));
static_assert(!should_use_parallel_cold_load(0, 4ULL << 30));

E5CacheCounts count_e5_cache_entries(const std::filesystem::path &os_dir);

size_t count_compiled_e5_bundles(const std::filesystem::path &os_dir);

// Reclaims ~450 MB MLComputePlan analytics.mil sub-bundles, enforces oldest-first max_e5_entries LRU eviction by
// compiled .e5 file mtime, and heals iOS CacheDelete partial purges (hollow H15.bundle dirs missing .e5 or
// dangling/excess self-hashed <urlHash> dirs whose .bundle was purged, which otherwise cause E5RT error 11 or false
// cold compiles). On iOS 27+, CoreML writes one self-hashed <H_mil>/model.milhash index dir alongside each compiled
// <H_e5>/<subHash>.bundle; paired self-hashed entries (milhash_dirs <= surviving_e5_dirs) are preserved, while excess
// self-hashed entries are evicted oldest-first.
void sanitize_e5_bundle_cache(const std::filesystem::path &os_dir, bool reset_if_no_e5,
                                     size_t min_coherent_entries = 0,
                                     size_t max_e5_entries = kDefaultMaxE5Entries);

std::string current_pid_tid_tag();

// Atomically copies src_dir -> dst_dir while preserving nanosecond file and directory mtimes so vault restore/snapshot
// never stamps older entries with newer copy mtimes (preventing LRU age inversion against live builds).
bool atomic_copy_dir_tree(const std::filesystem::path &src_dir, const std::filesystem::path &dst_dir);

// Restores missing compiled H15.e5 + model.anehash + model.milhash descriptors (~26 KB total) from the non-purgeable
// e5vault into os_dir if iOS CacheDelete cleared Library/Caches, enforces max_e5_entries LRU on vault_os so pruned
// legacy entries never resurrect as zombies, and GCs obsolete OS-build subdirectories in vault_root.
void restore_e5_cache_from_vault(const std::filesystem::path &os_dir, const std::filesystem::path &vault_root,
                                        std::string_view os_ver, size_t min_coherent_entries,
                                        bool reset_if_incomplete,
                                        size_t max_e5_entries = kDefaultMaxE5Entries);

// Pure E5 cache policy (Blueprint B3): maps an immutable observation snapshot to a single bounded action.
struct Observation {
    std::size_t entries = 0;
    std::size_t required = 0;
    std::uint64_t available_bytes = 0;
    std::uint64_t required_cold_bytes = 0;
    bool stamp_matches = false;
    bool coherent = false;
    bool verified_vault = false;
    bool already_retried = false;
};

enum class Action : std::uint8_t { use_warm, restore, compile_cold, refuse };

constexpr Action decide(Observation obs) noexcept {
    const bool has_warm = obs.required > 0 && obs.stamp_matches && obs.coherent && obs.entries >= obs.required;
    if (has_warm && !obs.already_retried)
        return Action::use_warm;
    if (obs.verified_vault && !obs.already_retried)
        return Action::restore;
    const bool has_storage = (obs.available_bytes == std::numeric_limits<std::uint64_t>::max()) ||
                             (obs.available_bytes >= obs.required_cold_bytes);
    if (!has_storage)
        return Action::refuse;
    return Action::compile_cold;
}

static_assert(decide(Observation{3, 3, 0, 500, true, true, false, false}) == Action::use_warm);
static_assert(decide(Observation{3, 3, 0, 500, false, true, true, false}) == Action::restore);
static_assert(decide(Observation{2, 3, 0, 500, true, true, true, false}) == Action::restore);
static_assert(decide(Observation{3, 3, 500, 500, false, true, false, false}) == Action::compile_cold);
static_assert(decide(Observation{3, 3, 499, 500, false, true, false, false}) == Action::refuse);
static_assert(decide(Observation{0, 3, 500, 500, false, false, false, true}) == Action::compile_cold);
static_assert(decide(Observation{0, 3, 499, 500, false, false, false, true}) == Action::refuse);
static_assert(decide(Observation{3, 3, 500, 500, true, true, false, true}) == Action::compile_cold);
static_assert(decide(Observation{3, 3, 499, 500, true, true, false, true}) == Action::refuse);
static_assert(decide(Observation{2, 3, 500, 500, false, false, true, true}) == Action::compile_cold);
static_assert(decide(Observation{0, 0, 500, 500, true, true, false, false}) == Action::compile_cold);

// Bounds self-healing cold retry to at most once when prior cache/vault artifacts existed.
constexpr bool should_retry_cold_after_failure(bool allow_self_heal, bool already_retried, bool had_prior) noexcept {
    return allow_self_heal && !already_retried && had_prior;
}

static_assert(should_retry_cold_after_failure(true, false, true));
static_assert(!should_retry_cold_after_failure(false, false, true));
static_assert(!should_retry_cold_after_failure(true, true, true));
static_assert(!should_retry_cold_after_failure(true, false, false));

enum class SnapshotResult : std::uint8_t { published, superseded, io_error };

struct SnapshotKey {
    std::string os_build;
    std::string binary_id;
    std::string fingerprint;
    std::uint64_t generation = 0;
};

inline constexpr std::string_view kSnapshotManifestFileName = ".snapshot_manifest";

// Reads and validates a published generation manifest inside vault_os (returns nullopt if missing or corrupt).
std::optional<SnapshotKey> read_snapshot_manifest(const std::filesystem::path &vault_os);

// Publishes an immutable verified E5 snapshot generation from source -> vault/key.os_build using a unique
// per-attempt staging directory, file-size completeness verification, manifest fsync, and atomic same-volume
// rename/RENAME_SWAP. Never unlinks an existing destination on copy or publish failure.
SnapshotResult publish_snapshot(const std::filesystem::path &source,
                                const std::filesystem::path &vault,
                                const SnapshotKey &key);

// Sanitizes os_dir to <= max_e5_entries coherent pairs and atomically mirrors small (< 4 MiB per sub-bundle)
// compiled E5 descriptors and model.milhash indices into vault_os with preserved file mtimes.
// Returns true iff a coherent non-empty snapshot was verified and atomically published.
bool snapshot_e5_cache_to_vault(const std::filesystem::path &os_dir, const std::filesystem::path &vault_os,
                                size_t max_e5_entries = kDefaultMaxE5Entries);

// Container-UUID-invariant stage cache fingerprint: hashes OS build + optional MultiFunction entrypoint + optional
// signed Mach-O LC_UUID (isolating warm stamps across re-signed/re-linked binaries whose CDHash changed) + canonical
// relative bundle/stage names + coremldata.bin/model.mil/weight.bin byte sizes and mtimes so iOS Data-container
// UUID rotation never forces false cold-probe passes and MultiFunction buckets (t32 vs t112) stay distinct.
std::string stage_cache_fingerprint(const std::vector<std::filesystem::path> &stage_paths,
                                           std::string_view os_build, std::string_view function_name = {},
                                           std::string_view binary_uuid = {});

// Keeps `keep_name` plus up to `(max_keep - 1)` newest matching sibling files in `parent`, evicting older siblings
// oldest-first by mtime (tiebreaking by filename) so dual-bucket warm stamps and plan caches coexist cleanly.
void prune_sibling_cache_files(const std::filesystem::path &parent, std::string_view keep_name,
                                      std::string_view prefix, std::string_view ext, size_t max_keep);

std::filesystem::path warm_stamp_path(const std::filesystem::path &caches_dir, std::string_view fingerprint);

bool has_warm_stamp(const std::filesystem::path &stamp_path, std::string_view fingerprint) noexcept;

void write_warm_stamp(const std::filesystem::path &stamp_path, std::string_view fingerprint,
                             size_t max_stamps = kDefaultMaxWarmStampFiles);

std::filesystem::path plan_cache_path(const std::filesystem::path &caches_dir, std::string_view fingerprint,
                                             std::string_view bucket);

std::optional<CoreMLPlanStats> read_cached_plan_stats(const std::filesystem::path &cache_file,
                                                             std::string_view fingerprint);

void write_cached_plan_stats(const std::filesystem::path &cache_file, std::string_view fingerprint,
                                    const CoreMLPlanStats &stats,
                                    size_t max_caches = kDefaultMaxPlanCacheFiles);

// An ANE-backed Cohere stage holds only an E5RT program handle (< 40 MiB footprint delta), whereas a silent
// CoreML CPU Espresso/BNNSGraph fallback unpacks ~900-1,100 MiB of CPU plan buffers per stage and writes zero
// new .e5 bundles. Requiring both no new .e5 bundle and a >= 320 MiB footprint jump (or 0 total .e5 bundles)
// avoids false positives on iOS 27 ~3 KB .e5 descriptors and in-place aned daemon re-JITs.
constexpr bool did_stage_fall_back_to_cpu(size_t before_e5, size_t after_e5, uint64_t before_fp,
                                          uint64_t loaded_fp) noexcept {
    if (after_e5 == 0)
        return true;
    if (after_e5 > before_e5)
        return false;
    return before_fp > 0 && loaded_fp > before_fp + kCpuFallbackFootprintDeltaBytes;
}

// Chain-level CPU fallback check comparing E5 counts once before stage 0 vs after stage K-1 (eliminating
// redundant per-stage directory walks). Flags fallback if zero .e5 bundles exist, if any single stage jumped
// > 320 MiB without every stage producing a new .e5 bundle, or if cumulative footprint jumped without any new .e5.
constexpr bool did_chain_fall_back_to_cpu(size_t initial_e5, size_t final_e5, size_t stage_count, uint64_t initial_fp,
                                          uint64_t final_fp, bool any_stage_fp_jump) noexcept {
    if (final_e5 == 0)
        return true;
    if (initial_e5 < stage_count && final_e5 < stage_count)
        return true;
    if (any_stage_fp_jump && (final_e5 < initial_e5 || (final_e5 - initial_e5) < stage_count))
        return true;
    return did_stage_fall_back_to_cpu(initial_e5, final_e5, initial_fp, final_fp);
}

static_assert(did_chain_fall_back_to_cpu(0, 0, 3, 100ULL << 20, 110ULL << 20, false));
static_assert(did_chain_fall_back_to_cpu(0, 2, 3, 100ULL << 20, 900ULL << 20, true));
static_assert(did_chain_fall_back_to_cpu(0, 5, 6, 100ULL << 20, 250ULL << 20, false));
static_assert(!did_chain_fall_back_to_cpu(0, 6, 6, 100ULL << 20, 250ULL << 20, false));
static_assert(!did_chain_fall_back_to_cpu(0, 3, 3, 100ULL << 20, 900ULL << 20, true));
static_assert(!did_chain_fall_back_to_cpu(3, 3, 3, 100ULL << 20, 160ULL << 20, false));
static_assert(did_chain_fall_back_to_cpu(3, 3, 3, 100ULL << 20, 500ULL << 20, false));
static_assert(!did_chain_fall_back_to_cpu(3, 6, 3, 100ULL << 20, 900ULL << 20, true));
static_assert(did_chain_fall_back_to_cpu(5, 3, 3, 100ULL << 20, 500ULL << 20, true));

uint64_t required_cold_e5_storage_bytes(const std::vector<std::filesystem::path> &stage_paths) noexcept;

void verify_cold_e5_storage_or_throw(const std::vector<std::filesystem::path> &stage_paths, size_t compiled_e5,
                                            uint64_t avail_bytes);

// Atomically snapshots os_dir -> vault_root/os_ver only if expected_stamp_file still matches expected_stamp_fp
// (preventing a stale post-load snapshot from resurrecting artifacts after a self-heal purge).
// Returns true iff the stamp matched before and after publishing and the snapshot actually succeeded.
bool snapshot_e5_cache_to_vault_if_stamped(const std::filesystem::path &os_dir,
                                           const std::filesystem::path &vault_root, std::string_view os_ver,
                                           const std::filesystem::path &expected_stamp_file,
                                           std::string_view expected_stamp_fp,
                                           size_t max_e5_entries = kDefaultMaxE5Entries);

inline bool is_e5_vault_metadata_file_name(std::string_view name) noexcept {
    return starts_with(name, "ane-dictate-e5rt-warm-") || starts_with(name, "ane-dictate-plan-");
}

// Returns true iff prior compiled E5BundleCache entries, e5vault descriptors, warm stamps, or plan caches exist on
// disk (gating at-most-once self-healing cold retry so genuinely empty cold installs never double-fail on bad inputs).
bool has_any_e5_cache_or_vault_artifacts(const std::filesystem::path &os_dir,
                                                const std::filesystem::path &vault_root = {},
                                                std::string_view os_ver = {});

// Purges corrupted E5BundleCache children (without unlinking os_dir itself while CoreML holds its directory fd),
// e5vault OS directories, and all ane-dictate-e5rt-warm-*.stamp / ane-dictate-plan-*.cache files in vault_root.
size_t purge_e5_cache_vault_and_stamps(const std::filesystem::path &os_dir,
                                              const std::filesystem::path &vault_root = {},
                                              std::string_view os_ver = {});

std::string vault_dir_name_for_bundle(std::string_view bundle_id, bool is_appex);

} // namespace dictate::cohere::e5rt
