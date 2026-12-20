#pragma once

#include "asr/coreml_types.hpp"
#include "core/types.hpp"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sys/file.h>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <optional>
#include <pthread.h>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_set>
#include <vector>

namespace dictate::cohere::e5rt {

inline constexpr uint64_t kDefaultStageWeightBytes = (350ULL << 20);
inline constexpr uint64_t kColdCompileHeadroomBytes = (96ULL << 20);
inline constexpr uint64_t kCpuFallbackFootprintDeltaBytes = (320ULL << 20);
inline constexpr uint64_t kMaxVaultSubBundleBytes = (4ULL << 20);
inline constexpr size_t kDefaultMaxE5Entries = 128;
static_assert(kDefaultMaxE5Entries >= 128);
inline constexpr uint64_t kIosDualBucketMinAvailBytes = (512ULL << 20);
inline constexpr size_t kDefaultMaxPlanCacheFiles = 8;
inline constexpr size_t kDefaultMaxWarmStampFiles = 8;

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
inline bool advise_file_readahead(const std::filesystem::path &path) noexcept {
#if defined(F_RDADVISE)
    const int fd = ::open(path.c_str(), O_RDONLY | O_NONBLOCK);
    if (fd < 0)
        return false;
    bool ok = false;
    struct stat st {};
    if (::fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0) {
        constexpr uint64_t kMaxChunk = static_cast<uint64_t>(std::numeric_limits<int>::max());
        struct radvisory ra {};
        ra.ra_offset = 0;
        ra.ra_count = static_cast<int>(std::min<uint64_t>(static_cast<uint64_t>(st.st_size), kMaxChunk));
        ok = (::fcntl(fd, F_RDADVISE, &ra) == 0);
    }
    ::close(fd);
    return ok;
#else
    (void)path;
    return false;
#endif
}

inline size_t advise_stage_readahead(const std::filesystem::path &stage_dir) noexcept {
    size_t advised = 0;
    if (advise_file_readahead(stage_dir / "model.mil"))
        ++advised;
    if (advise_file_readahead(stage_dir / "weights" / "weight.bin"))
        ++advised;
    return advised;
}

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

inline int64_t path_mtime_ns(const std::filesystem::path &p) noexcept {
    struct stat st {};
    if (::stat(p.c_str(), &st) != 0)
        return 0;
#if defined(__APPLE__)
    return int64_t(st.st_mtimespec.tv_sec) * 1000000000LL + int64_t(st.st_mtimespec.tv_nsec);
#else
    return int64_t(st.st_mtim.tv_sec) * 1000000000LL + int64_t(st.st_mtim.tv_nsec);
#endif
}

inline void copy_path_mtime(const std::filesystem::path &src, const std::filesystem::path &dst) noexcept {
    struct stat st {};
    if (::stat(src.c_str(), &st) != 0)
        return;
#if defined(__APPLE__)
    const struct timespec ts[2] = {st.st_atimespec, st.st_mtimespec};
#else
    const struct timespec ts[2] = {st.st_atim, st.st_mtim};
#endif
    (void)::utimensat(AT_FDCWD, dst.c_str(), ts, AT_SYMLINK_NOFOLLOW);
}

struct E5SubBundleInspection {
    bool has_analytics = false;
    bool has_e5 = false;
    bool has_anehash = false;
    bool saw_main_ane_dir = false;
    uint64_t total_bytes = 0;
    int64_t newest_e5_mtime_ns = 0;
};

inline E5SubBundleInspection inspect_e5_sub_bundle(const std::filesystem::path &sub_bundle) {
    namespace fs = std::filesystem;
    E5SubBundleInspection res{};
    std::error_code ec;
    for (fs::recursive_directory_iterator it(sub_bundle, ec), end; !ec && it != end; it.increment(ec)) {
        const std::string fname = it->path().filename().string();
        if (it->is_directory(ec)) {
            if (fname == "main_ane")
                res.saw_main_ane_dir = true;
            continue;
        }
        if (!it->is_regular_file(ec))
            continue;
        std::error_code sz_ec;
        const uintmax_t fsz = it->file_size(sz_ec);
        const uint64_t sz = (!sz_ec && fsz != static_cast<uintmax_t>(-1)) ? static_cast<uint64_t>(fsz) : 0ULL;
        res.total_bytes += sz;
        if (fname == "analytics.mil")
            res.has_analytics = true;
        else if (fname == "model.anehash" && sz > 0)
            res.has_anehash = true;
        else if (has_nonempty_stem_ext(fname, ".e5") && sz > 0) {
            res.has_e5 = true;
            res.newest_e5_mtime_ns = std::max(res.newest_e5_mtime_ns, path_mtime_ns(it->path()));
        }
    }
    return res;
}

// On iOS 27+, a compiled ANE E5BundleCache entry in the app sandbox stores only H15.e5 (~3 KB) +
// main/main_ane/model.anehash (129 B) while aned retains the hardware binary in its system daemon cache.
constexpr bool is_complete_e5_sub_bundle(const E5SubBundleInspection &info) noexcept {
    return !info.has_analytics && info.has_e5 && (!info.saw_main_ane_dir || info.has_anehash);
}

// Lightweight completeness predicate skipping stat/mtime and unused byte summation (early-exits on analytics.mil).
inline bool has_complete_e5_sub_bundle(const std::filesystem::path &sub_bundle) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (fs::is_regular_file(sub_bundle / "analytics.mil", ec))
        return false;
    bool has_e5 = false;
    bool has_anehash = false;
    bool saw_main_ane_dir = false;
    ec.clear();
    for (fs::recursive_directory_iterator it(sub_bundle, ec), end; !ec && it != end; it.increment(ec)) {
        const std::string fname = it->path().filename().string();
        if (it->is_directory(ec)) {
            if (fname == "main_ane")
                saw_main_ane_dir = true;
            continue;
        }
        if (!it->is_regular_file(ec))
            continue;
        if (fname == "analytics.mil")
            return false;
        if (!has_anehash && fname == "model.anehash") {
            std::error_code sz_ec;
            const uintmax_t fsz = it->file_size(sz_ec);
            if (!sz_ec && fsz != static_cast<uintmax_t>(-1) && fsz > 0)
                has_anehash = true;
        } else if (!has_e5 && has_nonempty_stem_ext(fname, ".e5")) {
            std::error_code sz_ec;
            const uintmax_t fsz = it->file_size(sz_ec);
            if (!sz_ec && fsz != static_cast<uintmax_t>(-1) && fsz > 0)
                has_e5 = true;
        }
    }
    return has_e5 && (!saw_main_ane_dir || has_anehash);
}

inline std::string read_trimmed_milhash_target(const std::filesystem::path &milhash_file) {
    const int fd = ::open(milhash_file.c_str(), O_RDONLY);
    if (fd < 0)
        return {};
    struct stat st {};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 32 || st.st_size > 256) {
        ::close(fd);
        return {};
    }
    char buf[256];
    const size_t want = static_cast<size_t>(st.st_size);
    size_t got = 0;
    while (got < want) {
        const ssize_t n = ::read(fd, buf + got, want - got);
        if (n <= 0)
            break;
        got += static_cast<size_t>(n);
    }
    ::close(fd);
    if (got == 0)
        return {};
    size_t lo = 0;
    while (lo < got && is_ascii_ws(buf[lo]))
        ++lo;
    size_t hi = got;
    while (hi > lo && is_ascii_ws(buf[hi - 1]))
        --hi;
    const std::string_view sv(buf + lo, hi - lo);
    return is_valid_milhash_token(sv) ? std::string(sv) : std::string{};
}

constexpr uint64_t kIosParallelWarmMinAvailBytes = 1024ULL << 20;

// Parallel multi-stage ANE loading is only safe on iOS when BOTH the E5 cache has enough coherent bundles
// AND a matching warm stamp exists for the exact stage fingerprint being loaded (preventing concurrent cold
// E5 compiles when an older/different model path already populated the cache) with >= 1 GiB headroom.
constexpr bool should_use_parallel_warm_load(const E5CacheCounts &c, size_t min_entries, bool had_stamp,
                                             uint64_t avail_bytes) noexcept {
    return is_coherent_warm_cache(c, min_entries) && had_stamp && avail_bytes >= kIosParallelWarmMinAvailBytes;
}

inline E5CacheCounts count_e5_cache_entries(const std::filesystem::path &os_dir) {
    namespace fs = std::filesystem;
    E5CacheCounts counts{};
    std::error_code ec;
    if (os_dir.empty() || !fs::is_directory(os_dir, ec))
        return counts;
    for (fs::directory_iterator it(os_dir, ec), end; !ec && it != end; it.increment(ec)) {
        if (!it->is_directory(ec))
            continue;
        const std::string hname = it->path().filename().string();
        if (starts_with(hname, ".") || is_compiler_tmp_bundle_name(hname))
            continue;
        bool saw_sub_bundle = false;
        bool dir_has_e5 = false;
        std::error_code sub_ec;
        for (fs::directory_iterator sub_it(it->path(), sub_ec), sub_end; !sub_ec && sub_it != sub_end;
             sub_it.increment(sub_ec)) {
            if (!sub_it->is_directory(sub_ec))
                continue;
            const std::string sname = sub_it->path().filename().string();
            if (!has_nonempty_stem_ext(sname, ".bundle"))
                continue;
            saw_sub_bundle = true;
            if (is_compiler_tmp_bundle_name(sname))
                continue;
            if (has_complete_e5_sub_bundle(sub_it->path())) {
                dir_has_e5 = true;
                break;
            }
        }
        if (dir_has_e5)
            ++counts.e5_bundles;
        else if (!saw_sub_bundle && !read_trimmed_milhash_target(it->path() / "model.milhash").empty())
            ++counts.milhash_dirs;
    }
    return counts;
}

inline size_t count_compiled_e5_bundles(const std::filesystem::path &os_dir) {
    return count_e5_cache_entries(os_dir).e5_bundles;
}

// Reclaims ~450 MB MLComputePlan analytics.mil sub-bundles, enforces oldest-first max_e5_entries LRU eviction by
// compiled .e5 file mtime, and heals iOS CacheDelete partial purges (hollow H15.bundle dirs missing .e5 or
// dangling/excess self-hashed <urlHash> dirs whose .bundle was purged, which otherwise cause E5RT error 11 or false
// cold compiles). On iOS 27+, CoreML writes one self-hashed <H_mil>/model.milhash index dir alongside each compiled
// <H_e5>/<subHash>.bundle; paired self-hashed entries (milhash_dirs <= surviving_e5_dirs) are preserved, while excess
// self-hashed entries are evicted oldest-first.
inline void sanitize_e5_bundle_cache(const std::filesystem::path &os_dir, bool reset_if_no_e5,
                                     size_t min_coherent_entries = 0,
                                     size_t max_e5_entries = kDefaultMaxE5Entries) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (os_dir.empty() || !fs::is_directory(os_dir, ec))
        return;

    struct ValidE5Dir {
        fs::path path;
        std::string name;
        int64_t mtime_ns = 0;
    };
    struct MilhashCandidate {
        fs::path path;
        std::string name;
        bool saw_sub_bundle = false;
    };

    std::vector<ValidE5Dir> valid_e5_list;
    std::vector<MilhashCandidate> candidates;
    bool any_active_tmp = false;

    // Pass 1: prune analytics.mil / hollow .bundle subdirs and collect all surviving valid .e5 hash dirs.
    for (fs::directory_iterator it(os_dir, ec), end; !ec && it != end; it.increment(ec)) {
        if (!it->is_directory(ec))
            continue;
        const std::string hname = it->path().filename().string();
        if (is_compiler_tmp_bundle_name(hname)) {
            any_active_tmp = true;
            continue;
        }
        if (starts_with(hname, "."))
            continue;
        bool saw_sub_bundle = false;
        size_t kept_e5_bundles = 0;
        int64_t newest_e5_ns = 0;
        bool has_tmp_sub = false;
        std::error_code sub_ec;
        for (fs::directory_iterator sub_it(it->path(), sub_ec), sub_end; !sub_ec && sub_it != sub_end;
             sub_it.increment(sub_ec)) {
            if (!sub_it->is_directory(sub_ec))
                continue;
            const std::string sname = sub_it->path().filename().string();
            if (!has_nonempty_stem_ext(sname, ".bundle"))
                continue;
            saw_sub_bundle = true;
            if (is_compiler_tmp_bundle_name(sname)) {
                has_tmp_sub = true;
                any_active_tmp = true;
                continue;
            }
            const E5SubBundleInspection info = inspect_e5_sub_bundle(sub_it->path());
            if (!is_complete_e5_sub_bundle(info)) {
                std::error_code rm_ec;
                fs::remove_all(sub_it->path(), rm_ec);
            } else {
                ++kept_e5_bundles;
                newest_e5_ns = std::max(newest_e5_ns, info.newest_e5_mtime_ns);
            }
        }
        if (kept_e5_bundles > 0) {
            if (newest_e5_ns == 0)
                newest_e5_ns = path_mtime_ns(it->path());
            valid_e5_list.push_back(ValidE5Dir{it->path(), hname, newest_e5_ns});
            continue;
        }
        if (has_tmp_sub)
            continue;
        candidates.push_back(MilhashCandidate{it->path(), hname, saw_sub_bundle});
    }

    if (!any_active_tmp && max_e5_entries > 0 && valid_e5_list.size() > max_e5_entries) {
        std::sort(valid_e5_list.begin(), valid_e5_list.end(), [](const ValidE5Dir &a, const ValidE5Dir &b) {
            if (a.mtime_ns != b.mtime_ns)
                return a.mtime_ns < b.mtime_ns;
            return a.name < b.name;
        });
        const size_t evict_cnt = valid_e5_list.size() - max_e5_entries;
        for (size_t i = 0; i < evict_cnt; ++i) {
            std::error_code rm_ec;
            fs::remove_all(valid_e5_list[i].path, rm_ec);
        }
        valid_e5_list.erase(valid_e5_list.begin(), valid_e5_list.begin() + static_cast<std::ptrdiff_t>(evict_cnt));
    }

    std::unordered_set<std::string> valid_e5_dirs;
    valid_e5_dirs.reserve(valid_e5_list.size());
    for (const ValidE5Dir &entry : valid_e5_list)
        valid_e5_dirs.insert(entry.name);
    const size_t surviving_e5_dirs = valid_e5_list.size();

    // Pass 2: delete hollow/dangling model.milhash dirs; preserve paired iOS 27 self-hashed <H_mil>/model.milhash
    // index dirs and evict only excess self-hashed dirs oldest-first when valid_milhash_dirs > surviving_e5_dirs.
    struct ValidMilhashDir {
        fs::path path;
        std::string name;
        bool is_self_hash = false;
        int64_t mtime_ns = 0;
    };
    std::vector<ValidMilhashDir> valid_milhash_dirs;
    for (const MilhashCandidate &cand : candidates) {
        if (cand.saw_sub_bundle) {
            std::error_code rm_ec;
            fs::remove_all(cand.path, rm_ec);
            continue;
        }
        const fs::path mf = cand.path / "model.milhash";
        const std::string target = read_trimmed_milhash_target(mf);
        const bool is_self = (!target.empty() && target == cand.name);
        const bool is_valid_cross = (!target.empty() && target != cand.name && valid_e5_dirs.count(target) > 0);
        if (!is_self && !is_valid_cross) {
            std::error_code rm_ec;
            fs::remove_all(cand.path, rm_ec);
            continue;
        }
        valid_milhash_dirs.push_back(ValidMilhashDir{cand.path, cand.name, is_self, path_mtime_ns(mf)});
    }

    size_t surviving_milhash_dirs = valid_milhash_dirs.size();
    if (valid_milhash_dirs.size() > surviving_e5_dirs) {
        size_t excess = valid_milhash_dirs.size() - surviving_e5_dirs;
        std::vector<size_t> self_indices;
        for (size_t idx = 0; idx < valid_milhash_dirs.size(); ++idx) {
            if (valid_milhash_dirs[idx].is_self_hash)
                self_indices.push_back(idx);
        }
        std::sort(self_indices.begin(), self_indices.end(), [&](size_t a, size_t b) {
            if (valid_milhash_dirs[a].mtime_ns != valid_milhash_dirs[b].mtime_ns)
                return valid_milhash_dirs[a].mtime_ns < valid_milhash_dirs[b].mtime_ns;
            return valid_milhash_dirs[a].name < valid_milhash_dirs[b].name;
        });
        for (size_t k = 0; k < self_indices.size() && excess > 0; ++k, --excess) {
            std::error_code rm_ec;
            fs::remove_all(valid_milhash_dirs[self_indices[k]].path, rm_ec);
            --surviving_milhash_dirs;
        }
    }

    const bool should_reset =
        reset_if_no_e5 && !any_active_tmp &&
        (surviving_e5_dirs == 0 ||
         (min_coherent_entries > 0 &&
          !is_coherent_warm_cache(E5CacheCounts{surviving_e5_dirs, surviving_milhash_dirs}, min_coherent_entries)));
    if (should_reset) {
        // Remove stale child entries inside os_dir without unlinking os_dir itself while CoreML's singleton holds it.
        std::error_code child_ec;
        for (fs::directory_iterator child_it(os_dir, child_ec), child_end; !child_ec && child_it != child_end;
             child_it.increment(child_ec)) {
            std::error_code rm_ec;
            fs::remove_all(child_it->path(), rm_ec);
        }
    }
}

inline std::string current_pid_tid_tag() {
    uint64_t tid = 0;
#if defined(__APPLE__)
    if (::pthread_threadid_np(nullptr, &tid) != 0)
        tid = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(::pthread_self()));
#else
    tid = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(::pthread_self()));
#endif
    return std::to_string(static_cast<long>(::getpid())) + "_" + std::to_string(static_cast<unsigned long long>(tid));
}

// Atomically copies src_dir -> dst_dir while preserving nanosecond file and directory mtimes so vault restore/snapshot
// never stamps older entries with newer copy mtimes (preventing LRU age inversion against live builds).
inline bool atomic_copy_dir_tree(const std::filesystem::path &src_dir, const std::filesystem::path &dst_dir) {
    namespace fs = std::filesystem;
    std::error_code mk_ec;
    fs::create_directories(dst_dir.parent_path(), mk_ec);
    if (mk_ec)
        return false;
    const std::string tag = current_pid_tid_tag();
    const fs::path tmp_dir =
        dst_dir.parent_path() / (".vault_tmp_" + tag + "_" + dst_dir.filename().string() + ".staging");
    const fs::path old_dir =
        dst_dir.parent_path() / (".vault_old_" + tag + "_" + dst_dir.filename().string() + ".staging");
    std::error_code rm_ec;
    fs::remove_all(tmp_dir, rm_ec);
    fs::remove_all(old_dir, rm_ec);
    std::error_code cp_ec;
    fs::copy(src_dir, tmp_dir, fs::copy_options::recursive | fs::copy_options::overwrite_existing, cp_ec);
    if (cp_ec) {
        fs::remove_all(tmp_dir, rm_ec);
        return false;
    }
    std::vector<std::pair<fs::path, fs::path>> dir_pairs;
    std::error_code it_ec;
    for (fs::recursive_directory_iterator it(src_dir, it_ec), end; !it_ec && it != end; it.increment(it_ec)) {
        std::error_code rel_ec;
        const fs::path rel = fs::relative(it->path(), src_dir, rel_ec);
        if (rel_ec || rel.empty())
            continue;
        const fs::path dst_entry = tmp_dir / rel;
        std::error_code dir_ec;
        if (it->is_directory(dir_ec))
            dir_pairs.emplace_back(it->path(), dst_entry);
        else
            copy_path_mtime(it->path(), dst_entry);
    }
    for (auto rit = dir_pairs.rbegin(); rit != dir_pairs.rend(); ++rit)
        copy_path_mtime(rit->first, rit->second);
    copy_path_mtime(src_dir, tmp_dir);

    bool moved_old = false;
    std::error_code ex_ec;
    if (fs::exists(dst_dir, ex_ec)) {
        std::error_code old_mv_ec;
        fs::rename(dst_dir, old_dir, old_mv_ec);
        if (old_mv_ec) {
            fs::remove_all(dst_dir, rm_ec);
        } else {
            moved_old = true;
        }
    }
    std::error_code mv_ec;
    fs::rename(tmp_dir, dst_dir, mv_ec);
    if (mv_ec) {
        if (moved_old) {
            std::error_code restore_ec;
            fs::rename(old_dir, dst_dir, restore_ec);
        }
        fs::remove_all(tmp_dir, rm_ec);
        return false;
    }
    if (moved_old)
        fs::remove_all(old_dir, rm_ec);
    return true;
}

// Restores missing compiled H15.e5 + model.anehash + model.milhash descriptors (~26 KB total) from the non-purgeable
// e5vault into os_dir if iOS CacheDelete cleared Library/Caches, enforces max_e5_entries LRU on vault_os so pruned
// legacy entries never resurrect as zombies, and GCs obsolete OS-build subdirectories in vault_root.
inline void restore_e5_cache_from_vault(const std::filesystem::path &os_dir, const std::filesystem::path &vault_root,
                                        std::string_view os_ver, size_t min_coherent_entries,
                                        bool reset_if_incomplete,
                                        size_t max_e5_entries = kDefaultMaxE5Entries) {
    namespace fs = std::filesystem;
    if (vault_root.empty() || os_dir.empty() || os_ver.empty())
        return;
    std::error_code root_ec;
    if (!fs::is_directory(vault_root, root_ec))
        return;
    std::error_code vit_ec;
    for (fs::directory_iterator vit(vault_root, vit_ec), vend; !vit_ec && vit != vend; vit.increment(vit_ec)) {
        std::error_code vdir_ec;
        if (!vit->is_directory(vdir_ec))
            continue;
        if (vit->path().filename().string() != os_ver) {
            std::error_code rm_ec;
            fs::remove_all(vit->path(), rm_ec);
        }
    }
    const fs::path vault_os = vault_root / std::string(os_ver);
    std::error_code vos_ec;
    if (!fs::is_directory(vault_os, vos_ec))
        return;
    sanitize_e5_bundle_cache(vault_os, /*reset_if_no_e5=*/false, /*min_coherent_entries=*/0, max_e5_entries);
    const E5CacheCounts v_counts = count_e5_cache_entries(vault_os);
    if (is_coherent_warm_cache(v_counts, std::max<size_t>(1, min_coherent_entries))) {
        std::error_code hit_ec;
        for (fs::directory_iterator hit(vault_os, hit_ec), hend; !hit_ec && hit != hend; hit.increment(hit_ec)) {
            std::error_code hdir_ec;
            if (!hit->is_directory(hdir_ec))
                continue;
            const std::string hname = hit->path().filename().string();
            if (starts_with(hname, "."))
                continue;
            bool vault_has_bundle = false;
            std::error_code sit_ec;
            for (fs::directory_iterator sit(hit->path(), sit_ec), send; !sit_ec && sit != send; sit.increment(sit_ec)) {
                std::error_code sdir_ec;
                if (!sit->is_directory(sdir_ec))
                    continue;
                const std::string sname = sit->path().filename().string();
                if (!has_nonempty_stem_ext(sname, ".bundle"))
                    continue;
                vault_has_bundle = true;
                if (!has_complete_e5_sub_bundle(sit->path()))
                    continue;
                const fs::path dst_sub = os_dir / hname / sname;
                std::error_code dst_ec;
                if (!fs::is_directory(dst_sub, dst_ec) || !has_complete_e5_sub_bundle(dst_sub)) {
                    if (atomic_copy_dir_tree(sit->path(), dst_sub))
                        copy_path_mtime(hit->path(), os_dir / hname);
                }
            }
            if (!vault_has_bundle) {
                const std::string target = read_trimmed_milhash_target(hit->path() / "model.milhash");
                if (!target.empty() && read_trimmed_milhash_target(os_dir / hname / "model.milhash") != target)
                    (void)atomic_copy_dir_tree(hit->path(), os_dir / hname);
            }
        }
    } else if (reset_if_incomplete) {
        std::error_code rm_ec;
        fs::remove_all(vault_os, rm_ec);
    }
}

// Sanitizes os_dir to <= max_e5_entries coherent pairs and mirrors small (< 4 MiB per sub-bundle) compiled E5
// descriptors and model.milhash indices into vault_os with preserved file mtimes.
inline void snapshot_e5_cache_to_vault(const std::filesystem::path &os_dir, const std::filesystem::path &vault_os,
                                       size_t max_e5_entries = kDefaultMaxE5Entries) {
    namespace fs = std::filesystem;
    std::error_code os_ec;
    if (os_dir.empty() || vault_os.empty() || !fs::is_directory(os_dir, os_ec))
        return;
    sanitize_e5_bundle_cache(os_dir, /*reset_if_no_e5=*/false, /*min_coherent_entries=*/0, max_e5_entries);
    const E5CacheCounts live_counts = count_e5_cache_entries(os_dir);
    if (!is_coherent_warm_cache(live_counts, 1))
        return;
    std::error_code mk_ec;
    fs::create_directories(vault_os, mk_ec);
    if (mk_ec)
        return;

    std::unordered_set<std::string> live_names;
    std::error_code it_ec;
    for (fs::directory_iterator it(os_dir, it_ec), end; !it_ec && it != end; it.increment(it_ec)) {
        std::error_code dir_ec;
        if (!it->is_directory(dir_ec))
            continue;
        const std::string hname = it->path().filename().string();
        if (starts_with(hname, ".") || is_compiler_tmp_bundle_name(hname))
            continue;
        bool copied_bundle = false;
        bool saw_bundle = false;
        std::error_code sub_ec;
        for (fs::directory_iterator sub_it(it->path(), sub_ec), sub_end; !sub_ec && sub_it != sub_end;
             sub_it.increment(sub_ec)) {
            std::error_code sdir_ec;
            if (!sub_it->is_directory(sdir_ec))
                continue;
            const std::string sname = sub_it->path().filename().string();
            if (!has_nonempty_stem_ext(sname, ".bundle"))
                continue;
            saw_bundle = true;
            if (is_compiler_tmp_bundle_name(sname))
                continue;
            const E5SubBundleInspection info = inspect_e5_sub_bundle(sub_it->path());
            if (!is_complete_e5_sub_bundle(info) || info.total_bytes > kMaxVaultSubBundleBytes)
                continue;
            copied_bundle = true;
            const fs::path vault_sub = vault_os / hname / sname;
            std::error_code vsub_ec;
            if (fs::is_directory(vault_sub, vsub_ec) && has_complete_e5_sub_bundle(vault_sub))
                continue;
            if (atomic_copy_dir_tree(sub_it->path(), vault_sub))
                copy_path_mtime(it->path(), vault_os / hname);
        }
        if (copied_bundle) {
            live_names.insert(hname);
            continue;
        }
        if (!saw_bundle) {
            const std::string target = read_trimmed_milhash_target(it->path() / "model.milhash");
            if (!target.empty()) {
                live_names.insert(hname);
                if (read_trimmed_milhash_target(vault_os / hname / "model.milhash") != target)
                    (void)atomic_copy_dir_tree(it->path(), vault_os / hname);
            }
        }
    }
    std::error_code vit_ec;
    for (fs::directory_iterator vit(vault_os, vit_ec), vend; !vit_ec && vit != vend; vit.increment(vit_ec)) {
        const std::string vname = vit->path().filename().string();
        if (starts_with(vname, ".") || live_names.count(vname) == 0) {
            std::error_code rm_ec;
            fs::remove_all(vit->path(), rm_ec);
        }
    }
}

// Container-UUID-invariant stage cache fingerprint: hashes OS build + optional MultiFunction entrypoint + optional
// signed Mach-O LC_UUID (isolating warm stamps across re-signed/re-linked binaries whose CDHash changed) + canonical
// relative bundle/stage names + coremldata.bin/model.mil/weight.bin byte sizes and mtimes so iOS Data-container
// UUID rotation never forces false cold-probe passes and MultiFunction buckets (t32 vs t112) stay distinct.
inline std::string stage_cache_fingerprint(const std::vector<std::filesystem::path> &stage_paths,
                                           std::string_view os_build, std::string_view function_name = {},
                                           std::string_view binary_uuid = {}) {
    namespace fs = std::filesystem;
    std::string out;
    out.reserve(96 + function_name.size() + binary_uuid.size() + stage_paths.size() * 192);
    out.append("v2;os=");
    out.append(os_build);
    char num_buf[128];
    const int k_len = std::snprintf(num_buf, sizeof(num_buf), ";k=%zu", stage_paths.size());
    if (k_len > 0)
        out.append(num_buf, static_cast<size_t>(k_len));
    if (!function_name.empty()) {
        out.append(";fn=");
        out.append(function_name);
    }
    if (!binary_uuid.empty()) {
        out.append(";bin=");
        out.append(binary_uuid);
    }
    for (const fs::path &sp : stage_paths) {
        out.append(";s=");
        out.append(sp.parent_path().filename().string());
        out.push_back('/');
        out.append(sp.filename().string());
        for (const char *rel : {"coremldata.bin", "model.mil", "weights/weight.bin"}) {
            struct stat st {};
            const fs::path f = sp / rel;
            if (::stat(f.c_str(), &st) == 0) {
#if defined(__APPLE__)
                const long long m_sec = static_cast<long long>(st.st_mtimespec.tv_sec);
                const long m_nsec = static_cast<long>(st.st_mtimespec.tv_nsec);
#else
                const long long m_sec = static_cast<long long>(st.st_mtim.tv_sec);
                const long m_nsec = static_cast<long>(st.st_mtim.tv_nsec);
#endif
                const int n = std::snprintf(num_buf, sizeof(num_buf), "|%s:%lld:%lld.%ld", rel,
                                            static_cast<long long>(st.st_size), m_sec, m_nsec);
                if (n > 0)
                    out.append(num_buf, static_cast<size_t>(std::min<size_t>(static_cast<size_t>(n), sizeof(num_buf) - 1)));
            }
        }
    }
    return out;
}

// Keeps `keep_name` plus up to `(max_keep - 1)` newest matching sibling files in `parent`, evicting older siblings
// oldest-first by mtime (tiebreaking by filename) so dual-bucket warm stamps and plan caches coexist cleanly.
inline void prune_sibling_cache_files(const std::filesystem::path &parent, std::string_view keep_name,
                                      std::string_view prefix, std::string_view ext, size_t max_keep) {
    namespace fs = std::filesystem;
    if (parent.empty() || max_keep == 0)
        return;
    struct SiblingFile {
        fs::path path;
        std::string name;
        int64_t mtime_ns = 0;
    };
    std::vector<SiblingFile> siblings;
    std::error_code ec;
    for (fs::directory_iterator it(parent, ec), end; !ec && it != end; it.increment(ec)) {
        if (it->is_directory(ec))
            continue;
        const std::string name = it->path().filename().string();
        if (name != keep_name && starts_with(name, prefix) && has_nonempty_stem_ext(name, ext)) {
            siblings.push_back(SiblingFile{it->path(), name, path_mtime_ns(it->path())});
        }
    }
    const size_t max_siblings = max_keep - 1;
    if (siblings.size() <= max_siblings)
        return;
    std::sort(siblings.begin(), siblings.end(), [](const SiblingFile &a, const SiblingFile &b) {
        if (a.mtime_ns != b.mtime_ns)
            return a.mtime_ns < b.mtime_ns;
        return a.name < b.name;
    });
    const size_t evict_cnt = siblings.size() - max_siblings;
    for (size_t i = 0; i < evict_cnt; ++i) {
        std::error_code rm_ec;
        fs::remove(siblings[i].path, rm_ec);
    }
}

inline std::filesystem::path warm_stamp_path(const std::filesystem::path &caches_dir, std::string_view fingerprint) {
    if (caches_dir.empty())
        return {};
    char hex[32];
    std::snprintf(hex, sizeof(hex), "%016llx", static_cast<unsigned long long>(fnv1a_64(fingerprint)));
    return caches_dir / (std::string("ane-dictate-e5rt-warm-") + hex + ".stamp");
}

inline bool has_warm_stamp(const std::filesystem::path &stamp_path, std::string_view fingerprint) noexcept {
    if (stamp_path.empty())
        return false;
    const int fd = ::open(stamp_path.c_str(), O_RDONLY);
    if (fd < 0)
        return false;
    struct stat st {};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0 ||
        static_cast<uint64_t>(st.st_size) != fingerprint.size()) {
        (void)::close(fd);
        return false;
    }
    char stack_buf[1024];
    size_t offset = 0;
    while (offset < fingerprint.size()) {
        const size_t chunk = std::min(sizeof(stack_buf), fingerprint.size() - offset);
        const ssize_t n = ::read(fd, stack_buf, chunk);
        if (n < 0) {
            if (errno == EINTR)
                continue;
            (void)::close(fd);
            return false;
        }
        if (n == 0 || std::memcmp(stack_buf, fingerprint.data() + offset, static_cast<size_t>(n)) != 0) {
            (void)::close(fd);
            return false;
        }
        offset += static_cast<size_t>(n);
    }
    (void)::close(fd);
    return true;
}

inline void write_warm_stamp(const std::filesystem::path &stamp_path, std::string_view fingerprint,
                             size_t max_stamps = kDefaultMaxWarmStampFiles) {
    namespace fs = std::filesystem;
    if (stamp_path.empty())
        return;
    std::error_code ec;
    const fs::path tmp = stamp_path.string() + ".tmp." + current_pid_tid_tag();
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out)
            return;
        out.write(fingerprint.data(), std::streamsize(fingerprint.size()));
        out.flush();
        if (!out.good()) {
            out.close();
            fs::remove(tmp, ec);
            return;
        }
    }
    fs::rename(tmp, stamp_path, ec);
    if (ec) {
        fs::remove(tmp, ec);
        return;
    }
    prune_sibling_cache_files(stamp_path.parent_path(), stamp_path.filename().string(), "ane-dictate-e5rt-warm-",
                              ".stamp", max_stamps);
}

inline std::filesystem::path plan_cache_path(const std::filesystem::path &caches_dir, std::string_view fingerprint,
                                             std::string_view bucket) {
    if (caches_dir.empty())
        return {};
    std::string key;
    key.reserve(fingerprint.size() + 3 + bucket.size());
    key.append(fingerprint);
    key.append(";b=");
    key.append(bucket);
    char hex[32];
    std::snprintf(hex, sizeof(hex), "%016llx", static_cast<unsigned long long>(fnv1a_64(key)));
    return caches_dir / (std::string("ane-dictate-plan-") + hex + ".cache");
}

inline std::optional<CoreMLPlanStats> read_cached_plan_stats(const std::filesystem::path &cache_file,
                                                             std::string_view fingerprint) {
    if (cache_file.empty())
        return std::nullopt;
    std::ifstream in(cache_file);
    if (!in)
        return std::nullopt;
    std::string fp_line;
    if (!std::getline(in, fp_line) || fp_line != fingerprint)
        return std::nullopt;
    CoreMLPlanStats stats{};
    if (!(in >> stats.total_ops >> stats.ane_ops >> stats.cpu_ops >> stats.gpu_ops >> stats.ane_cores))
        return std::nullopt;
    if (stats.total_ops == 0 || stats.ane_ops + stats.cpu_ops + stats.gpu_ops > stats.total_ops)
        return std::nullopt;
    return stats;
}

inline void write_cached_plan_stats(const std::filesystem::path &cache_file, std::string_view fingerprint,
                                    const CoreMLPlanStats &stats,
                                    size_t max_caches = kDefaultMaxPlanCacheFiles) {
    namespace fs = std::filesystem;
    if (cache_file.empty() || stats.total_ops == 0)
        return;
    std::error_code ec;
    const fs::path tmp = cache_file.string() + ".tmp." + current_pid_tid_tag();
    {
        std::ofstream out(tmp, std::ios::trunc);
        if (!out)
            return;
        out << fingerprint << "\n"
            << stats.total_ops << " " << stats.ane_ops << " " << stats.cpu_ops << " " << stats.gpu_ops << " "
            << stats.ane_cores << "\n";
        out.flush();
        if (!out.good()) {
            out.close();
            fs::remove(tmp, ec);
            return;
        }
    }
    fs::rename(tmp, cache_file, ec);
    if (ec) {
        fs::remove(tmp, ec);
        return;
    }
    prune_sibling_cache_files(cache_file.parent_path(), cache_file.filename().string(), "ane-dictate-plan-", ".cache",
                              max_caches);
}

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
    if (any_stage_fp_jump && (final_e5 < initial_e5 || (final_e5 - initial_e5) < stage_count))
        return true;
    return did_stage_fall_back_to_cpu(initial_e5, final_e5, initial_fp, final_fp);
}

static_assert(did_chain_fall_back_to_cpu(0, 0, 3, 100ULL << 20, 110ULL << 20, false));
static_assert(did_chain_fall_back_to_cpu(0, 2, 3, 100ULL << 20, 900ULL << 20, true));
static_assert(!did_chain_fall_back_to_cpu(0, 3, 3, 100ULL << 20, 900ULL << 20, true));
static_assert(!did_chain_fall_back_to_cpu(3, 3, 3, 100ULL << 20, 160ULL << 20, false));
static_assert(did_chain_fall_back_to_cpu(3, 3, 3, 100ULL << 20, 500ULL << 20, false));
static_assert(!did_chain_fall_back_to_cpu(3, 6, 3, 100ULL << 20, 900ULL << 20, true));
static_assert(did_chain_fall_back_to_cpu(5, 3, 3, 100ULL << 20, 500ULL << 20, true));

inline uint64_t required_cold_e5_storage_bytes(const std::vector<std::filesystem::path> &stage_paths) noexcept {
    namespace fs = std::filesystem;
    if (stage_paths.empty())
        return kDefaultStageWeightBytes + kColdCompileHeadroomBytes;
    // Sequential cold compilation stages one temporary weight copy at a time (~410 MB max) plus 96 MB headroom.
    uint64_t max_single_stage = 0;
    for (const fs::path &sp : stage_paths) {
        std::error_code ec;
        const uintmax_t sz = fs::file_size(sp / "weights" / "weight.bin", ec);
        const uint64_t bytes =
            (!ec && sz != static_cast<uintmax_t>(-1)) ? static_cast<uint64_t>(sz) : kDefaultStageWeightBytes;
        max_single_stage = std::max(max_single_stage, bytes);
    }
    return max_single_stage + kColdCompileHeadroomBytes;
}

inline void verify_cold_e5_storage_or_throw(const std::vector<std::filesystem::path> &stage_paths, size_t compiled_e5,
                                            uint64_t avail_bytes) {
    if (compiled_e5 >= stage_paths.size())
        return;
    const uint64_t required_bytes = required_cold_e5_storage_bytes(stage_paths);
    if (avail_bytes != UINT64_MAX && avail_bytes < required_bytes) {
        const uint64_t avail_mb = avail_bytes >> 20;
        const uint64_t req_mb = (required_bytes + (1ULL << 20) - 1ULL) >> 20;
        throw std::runtime_error(
            "cohere-coreml: Not enough free iPhone storage to prepare the Neural Engine voice model (" +
            std::to_string(avail_mb) + " MB immediately free; " + std::to_string(req_mb) +
            " MB needed after iOS cleared its cache). Free ~1 GB in iOS Settings > General > iPhone Storage, then tap "
            "Retry.");
    }
}

inline constexpr std::string_view kVaultLeaseFileName = ".e5vault.lock";

// Advisory POSIX flock(2) file lease serializing vault/E5BundleCache restore, async post-load snapshot, and
// self-healing purge across concurrent GCD tasks and extensions without process-local mutexes or globals.
class VaultFileLease {
    int fd_ = -1;

  public:
    explicit VaultFileLease(const std::filesystem::path &lock_dir) noexcept {
        if (lock_dir.empty())
            return;
        std::error_code ec;
        std::filesystem::create_directories(lock_dir, ec);
        if (ec)
            return;
        const std::filesystem::path lock_file = lock_dir / std::string(kVaultLeaseFileName);
        fd_ = ::open(lock_file.c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0600);
        if (fd_ < 0)
            return;
        while (::flock(fd_, LOCK_EX) != 0) {
            if (errno != EINTR) {
                (void)::close(fd_);
                fd_ = -1;
                break;
            }
        }
    }
    ~VaultFileLease() noexcept {
        if (fd_ >= 0) {
            (void)::flock(fd_, LOCK_UN);
            (void)::close(fd_);
        }
    }
    bool acquired() const noexcept { return fd_ >= 0; }
    VaultFileLease(const VaultFileLease &) = delete;
    VaultFileLease &operator=(const VaultFileLease &) = delete;
};

// Atomically snapshots os_dir -> vault_root/os_ver under VaultFileLease only if expected_stamp_file still matches
// expected_stamp_fp (preventing a queued async post-load snapshot from resurrecting artifacts after a self-heal purge).
inline bool snapshot_e5_cache_to_vault_if_stamped(const std::filesystem::path &os_dir,
                                                  const std::filesystem::path &vault_root, std::string_view os_ver,
                                                  const std::filesystem::path &expected_stamp_file,
                                                  std::string_view expected_stamp_fp,
                                                  size_t max_e5_entries = kDefaultMaxE5Entries,
                                                  const std::filesystem::path &lock_dir = {}) {
    if (os_dir.empty() || vault_root.empty() || os_ver.empty())
        return false;
    VaultFileLease lease(lock_dir.empty() ? vault_root : lock_dir);
    if (!expected_stamp_file.empty() && !has_warm_stamp(expected_stamp_file, expected_stamp_fp))
        return false;
    snapshot_e5_cache_to_vault(os_dir, vault_root / std::string(os_ver), max_e5_entries);
    return true;
}

inline bool is_e5_vault_metadata_file_name(std::string_view name) noexcept {
    return starts_with(name, "ane-dictate-e5rt-warm-") || starts_with(name, "ane-dictate-plan-");
}

// Returns true iff prior compiled E5BundleCache entries, e5vault descriptors, warm stamps, or plan caches exist on
// disk (gating at-most-once self-healing cold retry so genuinely empty cold installs never double-fail on bad inputs).
inline bool has_any_e5_cache_or_vault_artifacts(const std::filesystem::path &os_dir,
                                                const std::filesystem::path &vault_root = {},
                                                std::string_view os_ver = {}) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!os_dir.empty() && fs::is_directory(os_dir, ec)) {
        for (fs::directory_iterator it(os_dir, ec), end; !ec && it != end; it.increment(ec)) {
            const std::string name = it->path().filename().string();
            if (!starts_with(name, ".") || is_compiler_tmp_bundle_name(name))
                return true;
        }
    }
    if (!vault_root.empty() && fs::is_directory(vault_root, ec)) {
        if (!os_ver.empty()) {
            const fs::path vault_os = vault_root / std::string(os_ver);
            std::error_code vos_ec;
            if (fs::is_directory(vault_os, vos_ec)) {
                for (fs::directory_iterator vit(vault_os, vos_ec), vend; !vos_ec && vit != vend; vit.increment(vos_ec)) {
                    if (!starts_with(vit->path().filename().string(), "."))
                        return true;
                }
            }
        }
        std::error_code rit_ec;
        for (fs::directory_iterator rit(vault_root, rit_ec), rend; !rit_ec && rit != rend; rit.increment(rit_ec)) {
            std::error_code dir_ec;
            const std::string name = rit->path().filename().string();
            if (!rit->is_directory(dir_ec) && is_e5_vault_metadata_file_name(name))
                return true;
        }
    }
    return false;
}

// Purges corrupted E5BundleCache children (without unlinking os_dir itself while CoreML holds its directory fd),
// e5vault OS directories, and all ane-dictate-e5rt-warm-*.stamp / ane-dictate-plan-*.cache files in vault_root.
inline size_t purge_e5_cache_vault_and_stamps(const std::filesystem::path &os_dir,
                                              const std::filesystem::path &vault_root = {},
                                              std::string_view os_ver = {}) {
    namespace fs = std::filesystem;
    size_t removed = 0;
    std::error_code ec;
    if (!os_dir.empty() && fs::is_directory(os_dir, ec)) {
        for (fs::directory_iterator child_it(os_dir, ec), child_end; !ec && child_it != child_end;
             child_it.increment(ec)) {
            if (child_it->path().filename().string() == kVaultLeaseFileName)
                continue;
            std::error_code rm_ec;
            const uintmax_t n = fs::remove_all(child_it->path(), rm_ec);
            if (!rm_ec && n != static_cast<uintmax_t>(-1))
                removed += static_cast<size_t>(n);
        }
    }
    if (!vault_root.empty() && fs::is_directory(vault_root, ec)) {
        if (!os_ver.empty()) {
            std::error_code rm_ec;
            const uintmax_t n = fs::remove_all(vault_root / std::string(os_ver), rm_ec);
            if (!rm_ec && n != static_cast<uintmax_t>(-1))
                removed += static_cast<size_t>(n);
        }
        std::error_code rit_ec;
        for (fs::directory_iterator rit(vault_root, rit_ec), rend; !rit_ec && rit != rend; rit.increment(rit_ec)) {
            std::error_code dir_ec;
            const std::string name = rit->path().filename().string();
            if (rit->is_directory(dir_ec)) {
                if (!starts_with(name, ".") && (os_ver.empty() || name != os_ver)) {
                    std::error_code rm_ec;
                    const uintmax_t n = fs::remove_all(rit->path(), rm_ec);
                    if (!rm_ec && n != static_cast<uintmax_t>(-1))
                        removed += static_cast<size_t>(n);
                }
            } else if (is_e5_vault_metadata_file_name(name)) {
                std::error_code rm_ec;
                if (fs::remove(rit->path(), rm_ec) && !rm_ec)
                    ++removed;
            }
        }
    }
    return removed;
}

inline std::string vault_dir_name_for_bundle(std::string_view bundle_id, bool is_appex) {
    if (!is_appex)
        return "dev.anedictate.e5vault";
    std::string safe;
    safe.reserve(bundle_id.size());
    for (const char ch : bundle_id) {
        const bool ok = (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') ||
                        ch == '.' || ch == '-' || ch == '_';
        if (ok)
            safe.push_back(ch);
    }
    if (safe.empty() || safe == "." || safe == "..")
        return "dev.anedictate.e5vault.appex";
    return "dev.anedictate.e5vault." + safe;
}

} // namespace dictate::cohere::e5rt
