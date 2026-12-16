#pragma once

#include "asr/coreml_types.hpp"
#include "core/types.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <unordered_set>
#include <vector>

namespace dictate::cohere::e5rt {

inline constexpr uint64_t kDefaultStageWeightBytes = (350ULL << 20);
inline constexpr uint64_t kColdCompileHeadroomBytes = (96ULL << 20);
inline constexpr uint64_t kCpuFallbackFootprintDeltaBytes = (320ULL << 20);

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

constexpr bool is_compiler_tmp_bundle_name(std::string_view name) noexcept {
    if (!ends_with(name, ".bundle"))
        return false;
    return starts_with(name, ".tmp.") || name.find(".tmp.") != std::string_view::npos;
}

static_assert(is_compiler_tmp_bundle_name(".tmp.abc.bundle") && is_compiler_tmp_bundle_name("H15.tmp.123.bundle") &&
              !is_compiler_tmp_bundle_name("H15.bundle") && !is_compiler_tmp_bundle_name(".tmp.notbundle"));

struct E5SubBundleInspection {
    bool has_analytics = false;
    bool has_e5 = false;
    bool has_anehash = false;
    bool saw_main_ane_dir = false;
    uint64_t total_bytes = 0;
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
        else if (it->path().extension() == ".e5" && sz > 0)
            res.has_e5 = true;
    }
    return res;
}

// On iOS 27+, a compiled ANE E5BundleCache entry in the app sandbox stores only H15.e5 (~3 KB) +
// main/main_ane/model.anehash (129 B) while aned retains the hardware binary in its system daemon cache.
constexpr bool is_complete_e5_sub_bundle(const E5SubBundleInspection &info) noexcept {
    return !info.has_analytics && info.has_e5 && (!info.saw_main_ane_dir || info.has_anehash);
}

inline size_t count_compiled_e5_bundles(const std::filesystem::path &os_dir) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (os_dir.empty() || !fs::is_directory(os_dir, ec))
        return 0;
    size_t valid_hash_dirs = 0;
    for (fs::directory_iterator it(os_dir, ec), end; !ec && it != end; it.increment(ec)) {
        if (!it->is_directory(ec))
            continue;
        const std::string hname = it->path().filename().string();
        if (starts_with(hname, ".") || is_compiler_tmp_bundle_name(hname))
            continue;
        bool dir_has_e5 = false;
        std::error_code sub_ec;
        for (fs::directory_iterator sub_it(it->path(), sub_ec), sub_end; !sub_ec && sub_it != sub_end;
             sub_it.increment(sub_ec)) {
            if (!sub_it->is_directory(sub_ec))
                continue;
            const std::string sname = sub_it->path().filename().string();
            if (sub_it->path().extension() != ".bundle" || is_compiler_tmp_bundle_name(sname))
                continue;
            if (is_complete_e5_sub_bundle(inspect_e5_sub_bundle(sub_it->path()))) {
                dir_has_e5 = true;
                break;
            }
        }
        if (dir_has_e5)
            ++valid_hash_dirs;
    }
    return valid_hash_dirs;
}

inline std::string read_trimmed_milhash_target(const std::filesystem::path &milhash_file) {
    namespace fs = std::filesystem;
    std::error_code st_ec;
    if (!fs::is_regular_file(milhash_file, st_ec) || st_ec)
        return {};
    const uintmax_t fsz = fs::file_size(milhash_file, st_ec);
    if (st_ec || fsz < 32 || fsz > 256)
        return {};
    std::ifstream in(milhash_file, std::ios::binary);
    if (!in)
        return {};
    std::string target(static_cast<size_t>(fsz), '\0');
    in.read(target.data(), static_cast<std::streamsize>(target.size()));
    if (in.gcount() <= 0)
        return {};
    target.resize(static_cast<size_t>(in.gcount()));
    size_t lo = 0;
    while (lo < target.size() && is_ascii_ws(target[lo]))
        ++lo;
    size_t hi = target.size();
    while (hi > lo && is_ascii_ws(target[hi - 1]))
        --hi;
    return target.substr(lo, hi - lo);
}

// Reclaims ~450 MB MLComputePlan analytics.mil sub-bundles and heals iOS CacheDelete partial purges (hollow H15.bundle
// dirs missing .e5 or dangling/self-hashed <urlHash> dirs whose model.milhash no longer points at a surviving .e5
// directory, which otherwise cause E5RT error 11 and force CoreML onto the 3.4 GB Espresso fallback). If zero valid
// .e5 bundles remain and no active .tmp compile is in flight, clears os_dir children without unlinking os_dir itself.
inline void sanitize_e5_bundle_cache(const std::filesystem::path &os_dir, bool reset_if_no_e5) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (os_dir.empty() || !fs::is_directory(os_dir, ec))
        return;

    struct MilhashCandidate {
        fs::path path;
        std::string name;
        bool saw_sub_bundle = false;
    };

    std::unordered_set<std::string> valid_e5_dirs;
    std::vector<MilhashCandidate> candidates;
    size_t surviving_e5_dirs = 0;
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
        bool has_tmp_sub = false;
        std::error_code sub_ec;
        for (fs::directory_iterator sub_it(it->path(), sub_ec), sub_end; !sub_ec && sub_it != sub_end;
             sub_it.increment(sub_ec)) {
            if (!sub_it->is_directory(sub_ec) || sub_it->path().extension() != ".bundle")
                continue;
            saw_sub_bundle = true;
            const std::string sname = sub_it->path().filename().string();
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
            }
        }
        if (kept_e5_bundles > 0) {
            valid_e5_dirs.insert(hname);
            ++surviving_e5_dirs;
            continue;
        }
        if (has_tmp_sub)
            continue;
        candidates.push_back(MilhashCandidate{it->path(), hname, saw_sub_bundle});
    }

    // Pass 2: validate model.milhash dirs. Always delete dangling cross-dir aliases; preserve iOS 27 self-hashed
    // <H_mil>/model.milhash index dirs when paired <= surviving_e5_dirs, pruning excess self-hashes on partial purge.
    struct ValidMilhashDir {
        fs::path path;
        bool is_self_hash = false;
    };
    std::vector<ValidMilhashDir> valid_milhash_dirs;
    for (const MilhashCandidate &cand : candidates) {
        if (cand.saw_sub_bundle) {
            std::error_code rm_ec;
            fs::remove_all(cand.path, rm_ec);
            continue;
        }
        const std::string target = read_trimmed_milhash_target(cand.path / "model.milhash");
        const bool is_self = (!target.empty() && target == cand.name);
        const bool is_valid_cross = (!target.empty() && target != cand.name && valid_e5_dirs.count(target) > 0);
        if (!is_self && !is_valid_cross) {
            std::error_code rm_ec;
            fs::remove_all(cand.path, rm_ec);
            continue;
        }
        valid_milhash_dirs.push_back(ValidMilhashDir{cand.path, is_self});
    }
    if (valid_milhash_dirs.size() > surviving_e5_dirs) {
        for (const ValidMilhashDir &entry : valid_milhash_dirs) {
            if (entry.is_self_hash) {
                std::error_code rm_ec;
                fs::remove_all(entry.path, rm_ec);
            }
        }
    }

    if (reset_if_no_e5 && surviving_e5_dirs == 0 && !any_active_tmp) {
        // Remove stale child entries inside os_dir without unlinking os_dir itself while CoreML's singleton holds it.
        std::error_code child_ec;
        for (fs::directory_iterator child_it(os_dir, child_ec), child_end; !child_ec && child_it != child_end;
             child_it.increment(child_ec)) {
            std::error_code rm_ec;
            fs::remove_all(child_it->path(), rm_ec);
        }
    }
}

// Container-UUID-invariant stage cache fingerprint: hashes OS build + canonical relative bundle/stage names +
// coremldata.bin/model.mil/weight.bin byte sizes and mtimes so iOS Data-container UUID rotation never forces
// false cold-probe passes.
inline std::string stage_cache_fingerprint(const std::vector<std::filesystem::path> &stage_paths,
                                           std::string_view os_build) {
    namespace fs = std::filesystem;
    std::ostringstream oss;
    oss << "v2;os=" << os_build << ";k=" << stage_paths.size();
    for (const fs::path &sp : stage_paths) {
        oss << ";s=" << sp.parent_path().filename().string() << "/" << sp.filename().string();
        for (const char *rel : {"coremldata.bin", "model.mil", "weights/weight.bin"}) {
            struct stat st {};
            const fs::path f = sp / rel;
            if (::stat(f.c_str(), &st) == 0)
                oss << "|" << rel << ":" << st.st_size << ":" << st.st_mtimespec.tv_sec << "." << st.st_mtimespec.tv_nsec;
        }
    }
    return oss.str();
}

inline std::filesystem::path warm_stamp_path(const std::filesystem::path &caches_dir, std::string_view fingerprint) {
    if (caches_dir.empty())
        return {};
    char hex[32];
    std::snprintf(hex, sizeof(hex), "%016llx", static_cast<unsigned long long>(fnv1a_64(fingerprint)));
    return caches_dir / (std::string("ane-dictate-e5rt-warm-") + hex + ".stamp");
}

inline bool has_warm_stamp(const std::filesystem::path &stamp_path, std::string_view fingerprint) {
    if (stamp_path.empty())
        return false;
    std::ifstream in(stamp_path, std::ios::binary);
    if (!in)
        return false;
    const std::string got((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    return got == fingerprint;
}

inline void write_warm_stamp(const std::filesystem::path &stamp_path, std::string_view fingerprint) {
    namespace fs = std::filesystem;
    if (stamp_path.empty())
        return;
    std::error_code ec;
    const fs::path tmp = stamp_path.string() + ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out)
            return;
        out.write(fingerprint.data(), std::streamsize(fingerprint.size()));
        if (!out.good())
            return;
    }
    fs::rename(tmp, stamp_path, ec);
    if (ec) {
        fs::remove(tmp, ec);
        return;
    }
    const fs::path parent = stamp_path.parent_path();
    const std::string keep_name = stamp_path.filename().string();
    for (fs::directory_iterator it(parent, ec), end; !ec && it != end; it.increment(ec)) {
        const std::string name = it->path().filename().string();
        if (name != keep_name && starts_with(name, "ane-dictate-e5rt-warm-") && it->path().extension() == ".stamp") {
            std::error_code rm_ec;
            fs::remove(it->path(), rm_ec);
        }
    }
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
                                    const CoreMLPlanStats &stats) {
    namespace fs = std::filesystem;
    if (cache_file.empty() || stats.total_ops == 0)
        return;
    std::error_code ec;
    const fs::path tmp = cache_file.string() + ".tmp";
    {
        std::ofstream out(tmp, std::ios::trunc);
        if (!out)
            return;
        out << fingerprint << "\n"
            << stats.total_ops << " " << stats.ane_ops << " " << stats.cpu_ops << " " << stats.gpu_ops << " "
            << stats.ane_cores << "\n";
        if (!out.good())
            return;
    }
    fs::rename(tmp, cache_file, ec);
    if (ec) {
        fs::remove(tmp, ec);
        return;
    }
    const fs::path parent = cache_file.parent_path();
    const std::string keep_name = cache_file.filename().string();
    for (fs::directory_iterator it(parent, ec), end; !ec && it != end; it.increment(ec)) {
        const std::string name = it->path().filename().string();
        if (name != keep_name && starts_with(name, "ane-dictate-plan-") && it->path().extension() == ".cache") {
            std::error_code rm_ec;
            fs::remove(it->path(), rm_ec);
        }
    }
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

inline uint64_t required_cold_e5_storage_bytes(const std::vector<std::filesystem::path> &stage_paths) {
    namespace fs = std::filesystem;
    std::vector<uint64_t> weight_sizes;
    weight_sizes.reserve(stage_paths.size());
    for (const fs::path &sp : stage_paths) {
        std::error_code ec;
        const uintmax_t sz = fs::file_size(sp / "weights" / "weight.bin", ec);
        weight_sizes.push_back((!ec && sz != static_cast<uintmax_t>(-1)) ? static_cast<uint64_t>(sz)
                                                                         : kDefaultStageWeightBytes);
    }
    std::sort(weight_sizes.begin(), weight_sizes.end(), std::greater<uint64_t>());
    // Sequential cold compilation stages one temporary weight copy at a time (~410 MB max) plus 96 MB headroom.
    const uint64_t max_single_stage = weight_sizes.empty() ? kDefaultStageWeightBytes : weight_sizes.front();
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

} // namespace dictate::cohere::e5rt
