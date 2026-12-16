#include "asr/cohere/cohere_coreml.hpp"

#include "asr/cohere/cohere_cpu.hpp"
#include "asr/coreml_runtime.hpp"
#include "core/audio_io.hpp"

#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>
#include <algorithm>
#include <arm_neon.h>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <dispatch/dispatch.h>
#include <exception>
#include <filesystem>
#include <fstream>
#include <malloc/malloc.h>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#if TARGET_OS_IPHONE
#include <cerrno>
#include <csignal>
#include <os/proc.h>
#if !TARGET_OS_SIMULATOR
#include <mach/mach.h>
#include <sys/statvfs.h>
#endif
#include <unistd.h>
#include <unordered_set>
#endif
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <utility>
#include <vector>

namespace dictate {
namespace {
namespace fs = std::filesystem;
using namespace cohere;

constexpr const char *kTag = "cohere-coreml";
constexpr double kColdCompileThresholdMs = 1500.0;

struct CohereResolvedPaths {
    std::vector<fs::path> t32_stages;
    std::vector<fs::path> t112_stages;
    fs::path weights_path;
    fs::path vocab_path;
};

constexpr size_t expected_stage_count_or_zero(int enc_layers) noexcept {
    if (enc_layers <= 0)
        return 0;
    constexpr int max_layers_per_stage = 24;
    if (enc_layers <= max_layers_per_stage)
        return 1;
    const int step = enc_layers >= 48 ? 16 : max_layers_per_stage;
    return size_t((enc_layers + step - 1) / step);
}

static_assert(expected_stage_count_or_zero(0) == 0 && expected_stage_count_or_zero(24) == 1 &&
              expected_stage_count_or_zero(36) == 2 && expected_stage_count_or_zero(48) == 3);

size_t expected_stage_count(int enc_layers) {
    const size_t n = expected_stage_count_or_zero(enc_layers);
    if (n == 0)
        throw std::runtime_error("cohere-coreml: invalid enc_layers=" + std::to_string(enc_layers));
    return n;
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

void validate_stage_dirs(const std::vector<fs::path> &stages, int enc_layers, int cap) {
    const size_t want = expected_stage_count(enc_layers);
    if (stages.size() != want) {
        throw std::runtime_error("cohere-coreml: expected " + std::to_string(want) + " encoder stage(s) for " +
                                 std::to_string(enc_layers) + " layers (T=" + std::to_string(cap) + "), found " +
                                 std::to_string(stages.size()));
    }
    if (want == 1) {
        const std::string want_name = "encoder_t" + std::to_string(cap) + ".mlmodelc";
        if (stages[0].filename().string() != want_name) {
            throw std::runtime_error("cohere-coreml: expected single-stage " + want_name + " for " +
                                     std::to_string(enc_layers) + " layers, found " + stages[0].filename().string());
        }
    }
}

fs::path require_bundle_file(const fs::path &bundle_dir, const fs::path &root, const char *filename) {
    std::error_code ec;
    for (const fs::path &cand : {bundle_dir / filename, root / filename}) {
        if (fs::is_regular_file(cand, ec))
            return cand;
    }
    throw std::runtime_error("cohere-coreml: missing " + (bundle_dir / filename).string());
}

CohereResolvedPaths resolve_cohere_paths(const std::string &model_dir, Precision precision, CoreMLBuckets buckets) {
    const char *tag = precision_name(precision);
    const fs::path root(model_dir);
    const fs::path sub = root / coreml_subdir_name(precision);

    fs::path bundle_dir = sub;
    std::vector<fs::path> t112 = find_stage_dirs(bundle_dir, bucket_large);
    if (t112.empty()) {
        t112 = find_stage_dirs(root, bucket_large);
        if (!t112.empty()) {
            bundle_dir = root;
        } else {
            throw std::runtime_error(
                "cohere-coreml: missing " + (sub / "encoder_t112.mlmodelc").string() +
                " (or encoder_s0_t112.mlmodelc); export with: uv run --script export/cohere_coreml.py --precision " +
                tag + " --buckets 112 --model \"" + model_dir + "\"");
        }
    }

    std::vector<fs::path> t32;
    if (buckets == CoreMLBuckets::both) {
        t32 = find_stage_dirs(bundle_dir, bucket_small);
        if (t32.size() != t112.size())
            t32.clear();
    }

    fs::path weights_path = require_bundle_file(bundle_dir, root, "cpu_head.safetensors");
    fs::path vocab_path = require_bundle_file(bundle_dir, root, "cohere_vocab.json");
    return {std::move(t32), std::move(t112), std::move(weights_path), std::move(vocab_path)};
}

struct CohereStageUnit {
    MLModel *model = nil;
    MLDictionaryFeatureProvider *inputs = nil;
    MLPredictionOptions *options = nil;
    MLMultiArray *expected_out = nil;
    float16_t *expected_out_ptr = nullptr;
    bool has_attn_mask = true;
};

struct CohereBucketChain {
    int cap = 0;
    int enc_hidden = 768;
    bool any_attn_mask = false;
    std::vector<coreml::Fp16Backing> io_bufs; // 2 ping-pong planar [1, enc_hidden, 1, cap] buffers
    coreml::Fp16Backing in_attn{};
    coreml::Fp16Backing in_valid{};
    std::vector<CohereStageUnit> stages;
    int last_mask_t = -1;
    int last_x_valid_t = 0;
};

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
                coreml::copy_planar_f16_output(out_arr, b.enc_hidden, b.cap, u.expected_out_ptr, kTag,
                                               "intermediate stage");
        } else {
            final_arr = out_arr;
        }
    }
    return final_arr;
}

// Lightweight 1-shot ANE warmup pass at load so the first user utterance pays steady-state ANE latency instead of
// first-dispatch E5RT/ANE wake overhead. Uses existing ping-pong buffers (0 extra RAM).
void warmup_cohere_chain(CohereBucketChain &b) {
    @autoreleasepool {
        if (b.any_attn_mask && b.in_attn.ptr)
            coreml::write_f16_mask(b.in_attn.ptr, 0, float16_t(0.f), float16_t(-1e4f), 1, b.cap);
        coreml::write_f16_mask(b.in_valid.ptr, 0, float16_t(1.f), float16_t(0.f), 1, b.cap);
        b.last_mask_t = 1;
        b.last_x_valid_t = 0;
        (void)run_cohere_stages(b, "cohere-coreml: warmup");
    }
}

#if TARGET_OS_IPHONE
std::string os_build_version() {
    char buf[128]{};
    size_t sz = sizeof(buf) - 1;
    if (sysctlbyname("kern.osversion", buf, &sz, nullptr, 0) != 0 || sz == 0)
        return "unknown";
    buf[sz] = '\0';
    return std::string(buf);
}

// Container-UUID-invariant stage cache fingerprint: hashes OS build + canonical relative bundle/stage names +
// coremldata.bin/model.mil/weight.bin byte sizes and mtimes so iOS Data-container UUID rotation never forces
// false cold-probe passes.
std::string stage_cache_fingerprint(const std::vector<fs::path> &stage_paths) {
    std::ostringstream oss;
    oss << "v2;os=" << os_build_version() << ";k=" << stage_paths.size();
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

fs::path e5_bundle_cache_root_dir() {
    NSArray<NSString *> *dirs = NSSearchPathForDirectoriesInDomains(NSCachesDirectory, NSUserDomainMask, YES);
    if (dirs.count == 0)
        return {};
    NSString *bundle_id = NSBundle.mainBundle.bundleIdentifier;
    if (!bundle_id.length)
        bundle_id = @"dev.anedictate.AneDictate";
    return fs::path(dirs.firstObject.UTF8String) / bundle_id.UTF8String / "com.apple.e5rt.e5bundlecache";
}

fs::path e5_bundle_cache_os_dir() {
    const fs::path root = e5_bundle_cache_root_dir();
    return root.empty() ? fs::path{} : (root / os_build_version());
}

// Non-purgeable ~10 KB vault in Library/Application Support/dev.anedictate.e5vault (excluded from iCloud backup,
// untouched by iOS CacheDelete) mirroring compiled H15.e5 + model.anehash + model.milhash descriptors, warm stamps,
// and 48-byte MLComputePlan caches so low-disk CacheDelete sweeps never force 30s recompiles.
fs::path ensure_e5_vault_root_dir() {
    NSArray<NSString *> *dirs =
        NSSearchPathForDirectoriesInDomains(NSApplicationSupportDirectory, NSUserDomainMask, YES);
    if (dirs.count == 0)
        return {};
    const fs::path root = fs::path(dirs.firstObject.UTF8String) / "dev.anedictate.e5vault";
    std::error_code ec;
    if (!fs::is_directory(root, ec)) {
        fs::create_directories(root, ec);
        if (ec)
            return {};
        NSString *ns_root = [NSString stringWithUTF8String:root.c_str()];
        if (ns_root) {
            NSURL *url = [NSURL fileURLWithPath:ns_root isDirectory:YES];
            [url setResourceValue:@YES forKey:NSURLIsExcludedFromBackupKey error:nil];
        }
    }
    return root;
}

fs::path warm_stamp_path(const std::string &fingerprint) {
    const fs::path root = ensure_e5_vault_root_dir();
    if (root.empty())
        return {};
    char hex[32];
    std::snprintf(hex, sizeof(hex), "%016llx", static_cast<unsigned long long>(fnv1a_64(fingerprint)));
    return root / (std::string("ane-dictate-e5rt-warm-") + hex + ".stamp");
}

bool is_compiler_tmp_bundle_name(std::string_view name) noexcept {
    if (name.size() < 7 || name.substr(name.size() - 7) != ".bundle")
        return false;
    return starts_with(name, ".tmp.") || name.find(".tmp.") != std::string_view::npos;
}

bool is_live_compiler_tmp_bundle(std::string_view name) noexcept {
    const size_t pos = name.find(".tmp.");
    if (pos == std::string_view::npos)
        return false;
    const std::string_view rest = name.substr(pos + 5);
    size_t digits = 0;
    long pid_val = 0;
    while (digits < rest.size() && rest[digits] >= '0' && rest[digits] <= '9') {
        pid_val = pid_val * 10 + long(rest[digits] - '0');
        if (pid_val > 10000000L)
            return false;
        ++digits;
    }
    if (digits == 0 || pid_val <= 0)
        return false;
    if (pid_val == static_cast<long>(::getpid()))
        return true;
    return ::kill(static_cast<pid_t>(pid_val), 0) == 0 || errno == EPERM;
}

struct E5SubBundleInspection {
    bool has_analytics = false;
    bool has_e5 = false;
    bool has_anehash = false;
    bool saw_main_ane_dir = false;
    uint64_t total_bytes = 0;
};

E5SubBundleInspection inspect_e5_sub_bundle(const fs::path &sub_bundle) {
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

// On iOS 27+, a compiled ANE E5BundleCache entry stores only H15.e5 (~3 KB) + main/main_ane/model.anehash (129 B)
// (the compiled hardware binary resides in aned's system cache). Require both when main_ane/ is present.
constexpr bool is_complete_e5_sub_bundle(const E5SubBundleInspection &info) noexcept {
    return !info.has_analytics && info.has_e5 && (!info.saw_main_ane_dir || info.has_anehash);
}

constexpr bool is_ascii_ws(char ch) noexcept {
    return ch == ' ' || ch == char(9) || ch == char(10) || ch == char(13);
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

std::string read_trimmed_milhash_target(const fs::path &milhash_file) {
    std::error_code st_ec;
    if (!fs::is_regular_file(milhash_file, st_ec) || st_ec)
        return {};
    const uintmax_t fsz = fs::file_size(milhash_file, st_ec);
    if (st_ec || fsz < 32 || fsz > 256)
        return {};
    std::ifstream in(milhash_file, std::ios::binary);
    if (!in)
        return {};
    std::string target(static_cast<size_t>(fsz), char(0));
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
    std::string out = target.substr(lo, hi - lo);
    return is_valid_milhash_token(out) ? out : std::string{};
}

struct E5CacheCounts {
    size_t e5_bundles = 0;
    size_t milhash_dirs = 0;
};

constexpr bool is_coherent_warm_cache(const E5CacheCounts &c, size_t min_entries) noexcept {
    return c.e5_bundles >= min_entries && c.milhash_dirs >= min_entries && c.e5_bundles >= c.milhash_dirs;
}

E5CacheCounts count_e5_cache_entries_in(const fs::path &os_dir) {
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
            if (!sub_it->is_directory(sub_ec) || sub_it->path().extension() != ".bundle")
                continue;
            saw_sub_bundle = true;
            if (is_compiler_tmp_bundle_name(sub_it->path().filename().string()))
                continue;
            if (is_complete_e5_sub_bundle(inspect_e5_sub_bundle(sub_it->path()))) {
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

E5CacheCounts count_e5_cache_entries() { return count_e5_cache_entries_in(e5_bundle_cache_os_dir()); }
size_t count_compiled_e5_bundles() { return count_e5_cache_entries().e5_bundles; }

bool atomic_copy_dir_tree(const fs::path &src_dir, const fs::path &dst_dir) {
    std::error_code ec;
    fs::create_directories(dst_dir.parent_path(), ec);
    if (ec)
        return false;
    const fs::path tmp_dir =
        dst_dir.parent_path() / (".vault_tmp_" + std::to_string(static_cast<long>(::getpid())) + "_" +
                                 dst_dir.filename().string());
    fs::remove_all(tmp_dir, ec);
    fs::copy(src_dir, tmp_dir, fs::copy_options::recursive | fs::copy_options::overwrite_existing, ec);
    if (ec) {
        fs::remove_all(tmp_dir, ec);
        return false;
    }
    fs::remove_all(dst_dir, ec);
    fs::rename(tmp_dir, dst_dir, ec);
    if (ec) {
        fs::remove_all(tmp_dir, ec);
        return false;
    }
    return true;
}

#if !TARGET_OS_SIMULATOR
uint64_t unreserved_caches_free_bytes() noexcept {
    NSArray<NSString *> *dirs = NSSearchPathForDirectoriesInDomains(NSCachesDirectory, NSUserDomainMask, YES);
    if (dirs.count == 0)
        return UINT64_MAX;
    struct statvfs svfs {};
    if (::statvfs(dirs.firstObject.UTF8String, &svfs) != 0)
        return UINT64_MAX;
    const uint64_t block_sz = svfs.f_frsize ? static_cast<uint64_t>(svfs.f_frsize) : static_cast<uint64_t>(svfs.f_bsize);
    return static_cast<uint64_t>(svfs.f_bavail) * block_sz;
}

uint64_t current_phys_footprint_bytes() noexcept {
    task_vm_info_data_t vm_info{};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (::task_info(::mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&vm_info), &count) != KERN_SUCCESS)
        return 0;
    return static_cast<uint64_t>(vm_info.phys_footprint);
}

constexpr uint64_t kCpuFallbackFootprintDeltaBytes = (320ULL << 20);
constexpr bool did_stage_fall_back_to_cpu(size_t before_e5, size_t after_e5, uint64_t before_fp,
                                          uint64_t loaded_fp) noexcept {
    if (after_e5 == 0)
        return true;
    if (after_e5 > before_e5)
        return false;
    return before_fp > 0 && loaded_fp > before_fp + kCpuFallbackFootprintDeltaBytes;
}

[[noreturn]] void throw_ane_cpu_fallback_error() {
    const uint64_t avail = unreserved_caches_free_bytes();
    if (avail != UINT64_MAX && avail < (1024ULL << 20)) {
        throw std::runtime_error(
            "cohere-coreml: Neural Engine compilation could not write its cache (" + std::to_string(avail >> 20) +
            " MB immediately free storage) and CoreML fell back to CPU. Free ~1-2 GB in iOS Settings > General > "
            "iPhone Storage, then tap Retry.");
    }
    const std::string free_note =
        (avail != UINT64_MAX) ? (" (" + std::to_string(avail >> 20) + " MB free)") : "";
    throw std::runtime_error(
        "cohere-coreml: Neural Engine compilation fell back to CPU" + free_note +
        ". Tap Retry to rebuild the Neural Engine cache.");
}
#endif

void verify_cold_e5_storage_or_throw(const std::vector<fs::path> &stage_paths, bool cache_warm) {
#if !TARGET_OS_SIMULATOR
    if (cache_warm)
        return;
    std::vector<uint64_t> weight_sizes;
    weight_sizes.reserve(stage_paths.size());
    for (const fs::path &sp : stage_paths) {
        std::error_code ec;
        const uintmax_t sz = fs::file_size(sp / "weights" / "weight.bin", ec);
        weight_sizes.push_back((!ec && sz != static_cast<uintmax_t>(-1)) ? static_cast<uint64_t>(sz) : (350ULL << 20));
    }
    std::sort(weight_sizes.begin(), weight_sizes.end(), std::greater<uint64_t>());
    const uint64_t max_single_stage = weight_sizes.empty() ? (350ULL << 20) : weight_sizes.front();
    const uint64_t required_bytes = max_single_stage + (96ULL << 20);
    const uint64_t avail = unreserved_caches_free_bytes();
    if (avail != UINT64_MAX && avail < required_bytes) {
        const uint64_t avail_mb = avail >> 20;
        const uint64_t req_mb = (required_bytes + (1ULL << 20) - 1ULL) >> 20;
        throw std::runtime_error(
            "cohere-coreml: Not enough free iPhone storage to prepare the Neural Engine voice model (" +
            std::to_string(avail_mb) + " MB immediately free; " + std::to_string(req_mb) +
            " MB needed after iOS cleared its cache). Free ~1 GB in iOS Settings > General > iPhone Storage, then tap Retry.");
    }
#else
    (void)stage_paths;
    (void)cache_warm;
#endif
}

void sanitize_and_restore_e5_cache(bool reset_if_incomplete, size_t min_coherent_entries = 1) {
    const fs::path cache_root = e5_bundle_cache_root_dir();
    const std::string os_ver = os_build_version();
    const fs::path os_dir = cache_root.empty() ? fs::path{} : (cache_root / os_ver);
    std::error_code ec;

    if (!cache_root.empty() && fs::is_directory(cache_root, ec)) {
        for (fs::directory_iterator root_it(cache_root, ec), root_end; !ec && root_it != root_end;
             root_it.increment(ec)) {
            const std::string rname = root_it->path().filename().string();
            if (is_compiler_tmp_bundle_name(rname) && !is_live_compiler_tmp_bundle(rname)) {
                std::error_code rm_ec;
                fs::remove_all(root_it->path(), rm_ec);
            }
        }
    }

    const fs::path vault_root = ensure_e5_vault_root_dir();
    const fs::path vault_os = vault_root.empty() ? fs::path{} : (vault_root / os_ver);
    if (!vault_root.empty() && !os_dir.empty()) {
        for (fs::directory_iterator vit(vault_root, ec), vend; !ec && vit != vend; vit.increment(ec)) {
            if (!vit->is_directory(ec))
                continue;
            if (vit->path().filename().string() != os_ver) {
                std::error_code rm_ec;
                fs::remove_all(vit->path(), rm_ec);
            }
        }
        if (fs::is_directory(vault_os, ec)) {
            const E5CacheCounts v_counts = count_e5_cache_entries_in(vault_os);
            if (is_coherent_warm_cache(v_counts, min_coherent_entries)) {
                for (fs::directory_iterator hit(vault_os, ec), hend; !ec && hit != hend; hit.increment(ec)) {
                    if (!hit->is_directory(ec))
                        continue;
                    const std::string hname = hit->path().filename().string();
                    if (starts_with(hname, "."))
                        continue;
                    bool vault_has_bundle = false;
                    for (fs::directory_iterator sit(hit->path(), ec), send; !ec && sit != send; sit.increment(ec)) {
                        if (!sit->is_directory(ec) || sit->path().extension() != ".bundle")
                            continue;
                        vault_has_bundle = true;
                        if (!is_complete_e5_sub_bundle(inspect_e5_sub_bundle(sit->path())))
                            continue;
                        const fs::path dst_sub = os_dir / hname / sit->path().filename();
                        if (!fs::is_directory(dst_sub, ec) ||
                            !is_complete_e5_sub_bundle(inspect_e5_sub_bundle(dst_sub))) {
                            (void)atomic_copy_dir_tree(sit->path(), dst_sub);
                        }
                    }
                    if (!vault_has_bundle) {
                        const std::string target = read_trimmed_milhash_target(hit->path() / "model.milhash");
                        if (!target.empty() && read_trimmed_milhash_target(os_dir / hname / "model.milhash") != target)
                            (void)atomic_copy_dir_tree(hit->path(), os_dir / hname);
                    }
                }
            } else if (reset_if_incomplete) {
                fs::remove_all(vault_os, ec);
            }
        }
    }

    if (os_dir.empty() || !fs::is_directory(os_dir, ec))
        return;

    struct MilhashCandidate {
        fs::path path;
        std::string name;
        std::string target;
    };

    std::unordered_set<std::string> valid_e5_dirs;
    std::vector<MilhashCandidate> valid_milhash_cands;
    size_t surviving_e5_dirs = 0;
    bool any_active_tmp = false;

    for (fs::directory_iterator it(os_dir, ec), end; !ec && it != end; it.increment(ec)) {
        if (!it->is_directory(ec))
            continue;
        const std::string hname = it->path().filename().string();
        if (is_compiler_tmp_bundle_name(hname)) {
            if (is_live_compiler_tmp_bundle(hname))
                any_active_tmp = true;
            else {
                std::error_code rm_ec;
                fs::remove_all(it->path(), rm_ec);
            }
            continue;
        }
        if (starts_with(hname, ".")) {
            std::error_code rm_ec;
            fs::remove_all(it->path(), rm_ec);
            continue;
        }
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
                if (is_live_compiler_tmp_bundle(sname)) {
                    has_tmp_sub = true;
                    any_active_tmp = true;
                } else {
                    std::error_code rm_ec;
                    fs::remove_all(sub_it->path(), rm_ec);
                }
                continue;
            }
            if (!is_complete_e5_sub_bundle(inspect_e5_sub_bundle(sub_it->path()))) {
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
        const std::string target = saw_sub_bundle ? std::string{} : read_trimmed_milhash_target(it->path() / "model.milhash");
        if (target.empty()) {
            std::error_code rm_ec;
            fs::remove_all(it->path(), rm_ec);
            continue;
        }
        valid_milhash_cands.push_back(MilhashCandidate{it->path(), hname, target});
    }

    size_t surviving_milhash_dirs = valid_milhash_cands.size();
    if (valid_milhash_cands.size() > surviving_e5_dirs) {
        surviving_milhash_dirs = 0;
        for (const MilhashCandidate &cand : valid_milhash_cands) {
            const bool explicitly_paired = (cand.target != cand.name) && (valid_e5_dirs.count(cand.target) > 0);
            if (explicitly_paired) {
                ++surviving_milhash_dirs;
            } else {
                std::error_code rm_ec;
                fs::remove_all(cand.path, rm_ec);
            }
        }
    }

    if (reset_if_incomplete && !any_active_tmp &&
        !is_coherent_warm_cache(E5CacheCounts{surviving_e5_dirs, surviving_milhash_dirs}, min_coherent_entries)) {
        std::error_code child_ec;
        for (fs::directory_iterator child_it(os_dir, child_ec), child_end; !child_ec && child_it != child_end;
             child_it.increment(child_ec)) {
            std::error_code rm_ec;
            fs::remove_all(child_it->path(), rm_ec);
        }
        if (!vault_os.empty())
            fs::remove_all(vault_os, child_ec);
    }
}

void snapshot_e5_cache_to_vault() {
    const fs::path os_dir = e5_bundle_cache_os_dir();
    std::error_code ec;
    if (os_dir.empty() || !fs::is_directory(os_dir, ec))
        return;
    const E5CacheCounts live_counts = count_e5_cache_entries_in(os_dir);
    if (!is_coherent_warm_cache(live_counts, 1))
        return;
    const fs::path vault_root = ensure_e5_vault_root_dir();
    if (vault_root.empty())
        return;
    const fs::path vault_os = vault_root / os_build_version();
    fs::create_directories(vault_os, ec);
    if (ec)
        return;

    constexpr uint64_t kMaxVaultSubBundleBytes = 4ULL << 20;
    std::unordered_set<std::string> live_names;
    for (fs::directory_iterator it(os_dir, ec), end; !ec && it != end; it.increment(ec)) {
        if (!it->is_directory(ec))
            continue;
        const std::string hname = it->path().filename().string();
        if (starts_with(hname, ".") || is_compiler_tmp_bundle_name(hname))
            continue;
        bool copied_bundle = false;
        bool saw_bundle = false;
        for (fs::directory_iterator sub_it(it->path(), ec), sub_end; !ec && sub_it != sub_end; sub_it.increment(ec)) {
            if (!sub_it->is_directory(ec) || sub_it->path().extension() != ".bundle")
                continue;
            saw_bundle = true;
            const std::string sname = sub_it->path().filename().string();
            if (is_compiler_tmp_bundle_name(sname))
                continue;
            const E5SubBundleInspection info = inspect_e5_sub_bundle(sub_it->path());
            if (!is_complete_e5_sub_bundle(info) || info.total_bytes > kMaxVaultSubBundleBytes)
                continue;
            copied_bundle = true;
            const fs::path vault_sub = vault_os / hname / sname;
            if (fs::is_directory(vault_sub, ec) && is_complete_e5_sub_bundle(inspect_e5_sub_bundle(vault_sub)))
                continue;
            (void)atomic_copy_dir_tree(sub_it->path(), vault_sub);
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
    for (fs::directory_iterator vit(vault_os, ec), vend; !ec && vit != vend; vit.increment(ec)) {
        const std::string vname = vit->path().filename().string();
        if (starts_with(vname, ".") || live_names.count(vname) == 0) {
            std::error_code rm_ec;
            fs::remove_all(vit->path(), rm_ec);
        }
    }
}

void clear_e5_cache_and_vault_for_current_os() {
    std::error_code ec;
    const fs::path os_dir = e5_bundle_cache_os_dir();
    if (!os_dir.empty() && fs::is_directory(os_dir, ec)) {
        for (fs::directory_iterator child_it(os_dir, ec), child_end; !ec && child_it != child_end;
             child_it.increment(ec)) {
            std::error_code rm_ec;
            fs::remove_all(child_it->path(), rm_ec);
        }
    }
    const fs::path vault_root = ensure_e5_vault_root_dir();
    if (!vault_root.empty())
        fs::remove_all(vault_root / os_build_version(), ec);
}

bool has_warm_stamp(const fs::path &stamp_path, const std::string &fingerprint) {
    if (stamp_path.empty())
        return false;
    std::ifstream in(stamp_path, std::ios::binary);
    if (!in)
        return false;
    const std::string got((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    return got == fingerprint;
}

void write_warm_stamp(const fs::path &stamp_path, const std::string &fingerprint) {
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

fs::path plan_cache_path(const std::string &fingerprint, const std::string &bucket) {
    const fs::path vault_root = ensure_e5_vault_root_dir();
    if (vault_root.empty())
        return {};
    char hex[32];
    std::snprintf(hex, sizeof(hex), "%016llx",
                  static_cast<unsigned long long>(fnv1a_64(fingerprint + ";b=" + bucket)));
    return vault_root / (std::string("ane-dictate-plan-") + hex + ".cache");
}

std::optional<CoreMLPlanStats> read_cached_plan_stats(const fs::path &cache_file, const std::string &fingerprint) {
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

void write_cached_plan_stats(const fs::path &cache_file, const std::string &fingerprint, const CoreMLPlanStats &stats) {
    if (cache_file.empty() || stats.total_ops == 0)
        return;
    std::error_code ec;
    const fs::path tmp = cache_file.string() + ".tmp";
    {
        std::ofstream out(tmp, std::ios::trunc);
        if (!out)
            return;
        out << fingerprint << char(10)
            << stats.total_ops << ' ' << stats.ane_ops << ' ' << stats.cpu_ops << ' ' << stats.gpu_ops << ' '
            << stats.ane_cores << char(10);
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
#endif

void bind_stage_io(CohereStageUnit &u, CohereBucketChain &chain, size_t k) {
    NSMutableDictionary<NSString *, id> *feat_dict = [NSMutableDictionary dictionaryWithCapacity:3];
    feat_dict[@"x"] = chain.io_bufs[k % 2].array;
    feat_dict[@"valid_mask"] = chain.in_valid.array;
    if (u.has_attn_mask)
        feat_dict[@"attn_mask"] = chain.in_attn.array;
    NSError *err = nil;
    u.inputs = [[MLDictionaryFeatureProvider alloc] initWithDictionary:feat_dict error:&err];
    if (!u.inputs)
        throw std::runtime_error("cohere-coreml: failed to create feature provider: " + coreml::ns_error_str(err));
    u.expected_out = chain.io_bufs[(k + 1) % 2].array;
    u.expected_out_ptr = chain.io_bufs[(k + 1) % 2].ptr;
    u.options = [[MLPredictionOptions alloc] init];
    u.options.outputBackings = @{@"enc_final" : u.expected_out};
}

void release_chain_io(CohereBucketChain &chain) noexcept {
    for (CohereStageUnit &u : chain.stages) {
        u.inputs = nil;
        u.options = nil;
        u.expected_out = nil;
        u.expected_out_ptr = nullptr;
    }
    std::vector<coreml::Fp16Backing>().swap(chain.io_bufs);
    chain.in_attn = {};
    chain.in_valid = {};
    chain.last_mask_t = -1;
    chain.last_x_valid_t = 0;
}

struct CohereChainSlab {
    void *base = nullptr;
    explicit CohereChainSlab(size_t bytes) {
        const size_t ps = size_t(vm_page_size);
        if (::posix_memalign(&base, ps, bytes) != 0 || !base)
            throw std::runtime_error(std::string(kTag) + ": slab posix_memalign failed");
        std::memset(base, 0, bytes);
    }
    ~CohereChainSlab() { std::free(base); }
    CohereChainSlab(const CohereChainSlab &) = delete;
    CohereChainSlab &operator=(const CohereChainSlab &) = delete;
};

coreml::Fp16Backing make_slab_fp16_slice(const std::shared_ptr<CohereChainSlab> &slab, size_t byte_offset,
                                         int channels, int cap) {
    void *ptr = static_cast<char *>(slab->base) + byte_offset;
    NSArray<NSNumber *> *shape = @[@1, @(channels), @1, @(cap)];
    NSArray<NSNumber *> *strides = @[@(channels * cap), @(cap), @(cap), @1];
    std::shared_ptr<CohereChainSlab> keep = slab;
    NSError *err = nil;
    MLMultiArray *arr = [[MLMultiArray alloc] initWithDataPointer:ptr
                                                            shape:shape
                                                         dataType:MLMultiArrayDataTypeFloat16
                                                          strides:strides
                                                      deallocator:^(void *) {
                                                          (void)keep;
                                                      }
                                                            error:&err];
    if (!arr)
        throw std::runtime_error(std::string(kTag) + ": failed to create slab MLMultiArray: " + coreml::ns_error_str(err));
    return {arr, static_cast<float16_t *>(ptr)};
}

void alloc_chain_backing(CohereBucketChain &chain) {
    const size_t ps = size_t(vm_page_size);
    const size_t io_bytes = coreml::align_up_pow2(size_t(chain.enc_hidden) * size_t(chain.cap) * sizeof(float16_t), ps);
    const size_t mask_bytes = coreml::align_up_pow2(size_t(chain.cap) * sizeof(float16_t), ps);
    auto slab = std::make_shared<CohereChainSlab>(2 * io_bytes + 2 * mask_bytes);
    chain.io_bufs.resize(2);
    chain.io_bufs[0] = make_slab_fp16_slice(slab, 0, chain.enc_hidden, chain.cap);
    chain.io_bufs[1] = make_slab_fp16_slice(slab, io_bytes, chain.enc_hidden, chain.cap);
    chain.in_valid = make_slab_fp16_slice(slab, 2 * io_bytes, 1, chain.cap);
    chain.in_attn = make_slab_fp16_slice(slab, 2 * io_bytes + mask_bytes, 1, chain.cap);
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

void load_stages_sequential(const std::vector<fs::path> &stage_paths, CohereBucketChain &chain) {
    const size_t k_cnt = stage_paths.size();
    bool did_cold_compile = false;
    for (size_t k = 0; k < k_cnt; ++k) {
#if TARGET_OS_IPHONE
        if (k > 0)
            sanitize_and_restore_e5_cache(/*reset_if_no_e5=*/false);
#if !TARGET_OS_SIMULATOR
        const size_t before_e5 = count_compiled_e5_bundles();
        const uint64_t before_fp = current_phys_footprint_bytes();
#endif
#endif
        double stage_ms = 0.0;
        @autoreleasepool {
            const auto t0 = Clock::now();
            MLModel *model = coreml::load_model(stage_paths[k], kTag);
            stage_ms = ms_since(t0);
            chain.stages[k] = make_stage_unit(model, chain, k);
        }
#if TARGET_OS_IPHONE
        snapshot_e5_cache_to_vault();
#if !TARGET_OS_SIMULATOR
        const size_t after_e5 = count_compiled_e5_bundles();
        const uint64_t loaded_fp = current_phys_footprint_bytes();
        if (did_stage_fall_back_to_cpu(before_e5, after_e5, before_fp, loaded_fp)) {
            @autoreleasepool {
                chain.stages.clear();
                release_chain_io(chain);
            }
            malloc_zone_pressure_relief(nullptr, 0);
            sanitize_and_restore_e5_cache(/*reset_if_no_e5=*/false);
            throw_ane_cpu_fallback_error();
        }
#endif
#endif
        if (stage_ms >= kColdCompileThresholdMs) {
            did_cold_compile = true;
            malloc_zone_pressure_relief(nullptr, 0);
        }
    }
#if TARGET_OS_IPHONE
    sanitize_and_restore_e5_cache(/*reset_if_no_e5=*/false);
#endif
    if (did_cold_compile)
        malloc_zone_pressure_relief(nullptr, 0);
}

CohereBucketChain make_cohere_chain(const std::vector<fs::path> &stage_paths, int cap, int enc_hidden,
                                    bool allow_parallel_warm = true) {
    if (stage_paths.empty())
        throw std::invalid_argument("cohere-coreml: empty stage_paths");
    CohereBucketChain chain{};
    chain.cap = cap;
    chain.enc_hidden = enc_hidden;
    const size_t k_cnt = stage_paths.size();
    alloc_chain_backing(chain);
    chain.stages.resize(k_cnt);

    size_t max_parallel_stages = allow_parallel_warm ? k_cnt : 1;
#if TARGET_OS_IPHONE
    const E5CacheCounts e5_counts = count_e5_cache_entries();
    const size_t compiled_e5 = e5_counts.e5_bundles;
    const std::string stamp_fp = stage_cache_fingerprint(stage_paths);
    const fs::path stamp_file = warm_stamp_path(stamp_fp);
    const bool had_stamp = has_warm_stamp(stamp_file, stamp_fp);
    const bool e5_warm = is_coherent_warm_cache(e5_counts, k_cnt);
    verify_cold_e5_storage_or_throw(stage_paths, e5_warm);
    const size_t avail_bytes = os_proc_available_memory();
    if (allow_parallel_warm && e5_warm && avail_bytes >= (1024ULL << 20)) {
        max_parallel_stages = k_cnt;
    } else {
        max_parallel_stages = 1;
    }
#endif

    if (k_cnt == 1 || max_parallel_stages <= 1) {
        load_stages_sequential(stage_paths, chain);
    } else {
#if TARGET_OS_IPHONE && !TARGET_OS_SIMULATOR
        const uint64_t before_par_fp = current_phys_footprint_bytes();
#endif
        std::vector<MLModel *> loaded_models(k_cnt, nil);
        std::vector<std::exception_ptr> stage_errors(k_cnt);
        std::atomic<size_t> next_slot{0};
        std::atomic<bool> failed{false};
        std::atomic<bool> did_cold_compile{false};

        struct StageLoadCtx {
            const std::vector<fs::path> *paths;
            MLModel *__strong *models;
            std::exception_ptr *errors;
            std::atomic<size_t> *next;
            std::atomic<bool> *failed;
            std::atomic<bool> *did_cold;
            size_t count;
            double cold_threshold_ms;
        } ctx{&stage_paths, loaded_models.data(), stage_errors.data(), &next_slot,
              &failed,      &did_cold_compile,    k_cnt,               kColdCompileThresholdMs};

        // Longest-Processing-Time-First (LPT) dispatch: s2 (~480 ms) starts first, then s1 (~395 ms), then s0 (~100 ms).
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
                                         c.models[k] = coreml::load_model((*c.paths)[k], kTag);
                                         if (ms_since(t0) >= c.cold_threshold_ms)
                                             c.did_cold->store(true, std::memory_order_relaxed);
                                     } catch (...) {
                                         c.errors[k] = std::current_exception();
                                         c.failed->store(true, std::memory_order_relaxed);
                                         return;
                                     }
                                 }
                             }
                         });

        std::exception_ptr first_err;
        for (const auto &err : stage_errors) {
            if (err) {
                first_err = err;
                break;
            }
        }
        if (first_err) {
#if TARGET_OS_IPHONE
            for (size_t k = 0; k < k_cnt; ++k)
                loaded_models[k] = nil;
            clear_e5_cache_and_vault_for_current_os();
            verify_cold_e5_storage_or_throw(stage_paths, false);
            load_stages_sequential(stage_paths, chain);
#else
            std::rethrow_exception(first_err);
#endif
        } else {
            for (size_t k = 0; k < k_cnt; ++k) {
                chain.stages[k] = make_stage_unit(loaded_models[k], chain, k);
                loaded_models[k] = nil;
            }
#if TARGET_OS_IPHONE
            snapshot_e5_cache_to_vault();
#if !TARGET_OS_SIMULATOR
            const size_t after_par_e5 = count_compiled_e5_bundles();
            const uint64_t after_par_fp = current_phys_footprint_bytes();
            if (did_stage_fall_back_to_cpu(compiled_e5, after_par_e5, before_par_fp, after_par_fp)) {
                std::error_code rm_ec;
                fs::remove(stamp_file, rm_ec);
                @autoreleasepool {
                    chain.stages.clear();
                    release_chain_io(chain);
                }
                malloc_zone_pressure_relief(nullptr, 0);
                sanitize_and_restore_e5_cache(/*reset_if_no_e5=*/false);
                throw_ane_cpu_fallback_error();
            }
#endif
#endif
            if (did_cold_compile.load(std::memory_order_relaxed))
                malloc_zone_pressure_relief(nullptr, 0);
        }
    }

#if TARGET_OS_IPHONE
    if (!had_stamp)
        write_warm_stamp(stamp_file, stamp_fp);
#endif

    warmup_cohere_chain(chain);
    return chain;
}

struct LoadedCohereCoreML {
    CohereCpuHead head;
    std::optional<CohereBucketChain> small;
    CohereBucketChain large;
};

LoadedCohereCoreML load_cohere_coreml(const std::string &model_dir, Precision precision, CoreMLBuckets buckets) {
    @autoreleasepool {
        const CohereResolvedPaths paths = resolve_cohere_paths(model_dir, precision, buckets);
        CohereVocab voc = load_cohere_vocab(paths.vocab_path.string());
        validate_stage_dirs(paths.t112_stages, voc.enc_layers, bucket_large);
        if (!paths.t32_stages.empty())
            validate_stage_dirs(paths.t32_stages, voc.enc_layers, bucket_small);
        const int enc_hidden = voc.enc_hidden;

        bool parallel_warm = true;
#if TARGET_OS_IPHONE
        sanitize_and_restore_e5_cache(/*reset_if_incomplete=*/true, paths.t112_stages.size());
        const E5CacheCounts e5_counts = count_e5_cache_entries();
        const size_t avail_bytes = os_proc_available_memory();
        parallel_warm = is_coherent_warm_cache(e5_counts, paths.t112_stages.size()) && (avail_bytes >= (1024ULL << 20));
        if (!parallel_warm) {
            CohereBucketChain large = make_cohere_chain(paths.t112_stages, bucket_large, enc_hidden, /*allow_parallel_warm=*/false);
            std::optional<CohereBucketChain> small;
            if (!paths.t32_stages.empty())
                small = make_cohere_chain(paths.t32_stages, bucket_small, enc_hidden, /*allow_parallel_warm=*/false);
            malloc_zone_pressure_relief(nullptr, 0);
            CohereCpuHead head = load_cohere_cpu_head(paths.weights_path.string(), std::move(voc));
            return LoadedCohereCoreML{std::move(head), std::move(small), std::move(large)};
        }
#endif

        std::optional<CohereCpuHead> head_opt;
        std::optional<CohereBucketChain> small;
        CohereBucketChain large;
        std::array<std::exception_ptr, 3> errors{};

        dispatch_group_t group = dispatch_group_create();
        dispatch_queue_t queue = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

        struct HeadLoadCtx {
            std::string weights_path;
            CohereVocab *vocab;
            std::optional<CohereCpuHead> *out;
            std::exception_ptr *err;
        } head_ctx{paths.weights_path.string(), &voc, &head_opt, &errors[2]};

        dispatch_group_async_f(group, queue, &head_ctx, [](void *raw) {
            auto &c = *static_cast<HeadLoadCtx *>(raw);
            @autoreleasepool {
                try {
                    *c.out = load_cohere_cpu_head(c.weights_path, std::move(*c.vocab));
                } catch (...) {
                    *c.err = std::current_exception();
                }
            }
        });

        struct SmallChainCtx {
            const std::vector<fs::path> *stages;
            int enc_hidden;
            std::optional<CohereBucketChain> *out;
            std::exception_ptr *err;
        } small_ctx{&paths.t32_stages, enc_hidden, &small, &errors[1]};

        if (!paths.t32_stages.empty() && paths.t112_stages.size() == 1) {
            dispatch_group_async_f(group, queue, &small_ctx, [](void *raw) {
                auto &c = *static_cast<SmallChainCtx *>(raw);
                @autoreleasepool {
                    try {
                        *c.out = make_cohere_chain(*c.stages, bucket_small, c.enc_hidden, true);
                    } catch (...) {
                        *c.err = std::current_exception();
                    }
                }
            });
        }

        try {
            large = make_cohere_chain(paths.t112_stages, bucket_large, enc_hidden, parallel_warm);
            if (!paths.t32_stages.empty() && paths.t112_stages.size() > 1)
                small = make_cohere_chain(paths.t32_stages, bucket_small, enc_hidden, false);
        } catch (...) {
            errors[0] = std::current_exception();
        }

        dispatch_group_wait(group, DISPATCH_TIME_FOREVER);
        for (const auto &e : errors) {
            if (e)
                std::rethrow_exception(e);
        }

        return LoadedCohereCoreML{std::move(*head_opt), std::move(small), std::move(large)};
    }
}

class CohereCoreML final : public CohereBackend {
    std::optional<CohereBucketChain> small_;
    CohereBucketChain large_;
    std::vector<float> enc_row_;
    std::vector<float> enc_row_next_;

    struct PreparedPiece {
        CohereBucketChain *chain = nullptr;
        int valid_t = 0;
        double frontend_ms = 0.0;
        size_t active_samples = 0;
    };

    explicit CohereCoreML(LoadedCohereCoreML &&loaded)
        : CohereBackend(std::move(loaded.head)), small_(std::move(loaded.small)), large_(std::move(loaded.large)),
          enc_row_(size_t(bucket_large) * size_t(large_.enc_hidden), 0.f) {}

    // Runs CPU mel + 8x Conv2D subsampler and packs FP16 IOSurface inputs/masks while no ANE stage or CPU decoder
    // is in flight (preserving ScratchShareGuard zero-RAM arena sharing and avoiding P-core GCD contention).
    PreparedPiece prepare_piece_inputs(const float *samples, size_t n, double *running_speech_trimmed = nullptr) {
        const size_t eff_n = trim_trailing_zero_pad(samples, n);
        const bool silent = running_speech_trimmed
                                ? is_piece_silent_or_bleed(samples, eff_n, *running_speech_trimmed)
                                : is_silent(samples, eff_n);
        if (!samples || eff_n < size_t(2 * hop) || silent)
            return {};
        const auto t0 = Clock::now();
        int mel_frames = 0;
        const auto &mel = mel_.compute(samples, int(n), mel_frames, mel_scratch_);
        if (mel_frames <= 0)
            return {nullptr, 0, ms_since(t0)};
        int valid_t = 0;
        const auto &planar_x = sub_.run(mel.data(), mel_frames, sub_scratch_, valid_t);
        const auto t1 = Clock::now();
        const double fe_ms = ms_between(t0, t1);
        if (valid_t <= 0)
            return {nullptr, 0, fe_ms};
        if (valid_t > bucket_large)
            throw std::runtime_error("cohere-coreml: chunk exceeded encoder_t112 capacity");

        CohereBucketChain &b = (small_ && valid_t <= bucket_small) ? *small_ : large_;
        const int d_enc = b.enc_hidden;
        @autoreleasepool {
            ensure_chain_io(b);
            const int dirty_t = std::max(valid_t, b.last_x_valid_t);
            b.last_x_valid_t = dirty_t;
            coreml::write_planar_f16_input(b.io_bufs[0].ptr, planar_x.data(), d_enc, valid_t, dirty_t, b.cap,
                                           "cohere-coreml: subsampler activation overflows FP16");
            b.last_x_valid_t = valid_t;
            if (valid_t != b.last_mask_t) {
                b.last_mask_t = -1;
                if (b.any_attn_mask && b.in_attn.ptr)
                    coreml::write_f16_mask(b.in_attn.ptr, 0, float16_t(0.f), float16_t(-1e4f), valid_t, b.cap);
                coreml::write_f16_mask(b.in_valid.ptr, 0, float16_t(1.f), float16_t(0.f), valid_t, b.cap);
                b.last_mask_t = valid_t;
            }
        }
        return {&b, valid_t, fe_ms, eff_n};
    }

    static double run_prepared_ane_stages(CohereBucketChain &b, int valid_t, std::vector<float> &dst_row) {
        const auto t_ane = Clock::now();
        const int d_enc = b.enc_hidden;
        @autoreleasepool {
            MLMultiArray *final_arr = run_cohere_stages(b, "cohere-coreml:");
            CohereStageUnit &last_u = b.stages.back();
            if (final_arr == last_u.expected_out && last_u.expected_out_ptr != nullptr) {
                dst_row.resize(size_t(valid_t) * size_t(d_enc));
                if (!ane_io::transpose_planar_f16_to_row_checked(last_u.expected_out_ptr, size_t(b.cap), size_t(d_enc),
                                                                 size_t(valid_t), dst_row.data()))
                    throw std::runtime_error("cohere-coreml: non-finite CoreML ANE encoder output");
            } else {
                coreml::read_planar_f16_output(final_arr, d_enc, valid_t, dst_row, kTag, "enc_final");
            }
        }
        return ms_since(t_ane);
    }

    void record_encoder_timing(const PreparedPiece &prep, double enc_ms) noexcept {
        timing_.encoder_ms += enc_ms;
        timing_.valid_frames += size_t(prep.valid_t);
        timing_.bucket_frames += size_t(prep.chain->cap);
    }

    // Overlaps `next` piece's 100%-ANE encoder chain on `group`/`queue` with `decode_curr()` on the caller thread,
    // rethrowing any decoder or ANE exception cleanly after `dispatch_group_wait` and rotating `enc_row_`.
    template <typename DecodeFn>
    double run_overlapped_ane_and_decode(dispatch_group_t group, dispatch_queue_t queue, const PreparedPiece &next,
                                         bool run_curr_dec, DecodeFn &&decode_curr) {
        const bool run_next_ane = (next.chain != nullptr && next.valid_t > 0);
        double next_enc_ms = 0.0;
        std::exception_ptr ane_err;
        std::exception_ptr dec_err;

        if (run_next_ane) {
            enc_row_next_.resize(size_t(next.valid_t) * size_t(next.chain->enc_hidden));
            CohereBucketChain *const next_chain = next.chain;
            const int next_vt = next.valid_t;
            std::vector<float> *const dst_next = &enc_row_next_;
            double *const enc_ms_out = &next_enc_ms;
            std::exception_ptr *const err_out = &ane_err;
            dispatch_group_async(group, queue, ^{
                try {
                    *enc_ms_out = run_prepared_ane_stages(*next_chain, next_vt, *dst_next);
                } catch (...) {
                    *err_out = std::current_exception();
                }
            });
        }

        if (run_curr_dec) {
            try {
                decode_curr();
            } catch (...) {
                dec_err = std::current_exception();
            }
        }

        if (run_next_ane)
            dispatch_group_wait(group, DISPATCH_TIME_FOREVER);

        if (dec_err)
            std::rethrow_exception(dec_err);
        if (ane_err)
            std::rethrow_exception(ane_err);

        if (run_next_ane) {
            record_encoder_timing(next, next_enc_ms);
            std::swap(enc_row_, enc_row_next_);
        }
        return next_enc_ms;
    }

  protected:
    int encode_piece(const float *samples, size_t n, const float *&enc_out) override {
        const PreparedPiece prep = prepare_piece_inputs(samples, n);
        timing_.frontend_ms += prep.frontend_ms;
        if (!prep.chain || prep.valid_t <= 0)
            return 0;
        record_encoder_timing(prep, run_prepared_ane_stages(*prep.chain, prep.valid_t, enc_row_));
        enc_out = enc_row_.data();
        return prep.valid_t;
    }

    // Heterogeneous double-buffered multi-chunk pipeline: overlaps piece (k + 1)'s 100%-ANE encoder chain with
    // piece k's 8-P-core Matrix8 GQA decoder via structured dispatch_group_t (zero locks/mutexes/semaphores,
    // zero shared cache lines during overlap, bit-identical outputs, and warm P-core DVFS clocks across chunks).
    std::vector<std::vector<Word>> transcribe_planned_pieces(const float *samples,
                                                             const std::vector<PlannedPiece> &plan,
                                                             Language language) override {
        if (plan.size() <= 1)
            return Transcriber::transcribe_planned_pieces(samples, plan, language);

        draft_cache_.clear();
        const auto t_pipe0 = Clock::now();
        std::vector<std::vector<Word>> out(plan.size());

        double running_speech_trimmed = 0.0;
        PreparedPiece curr{};
        {
            ScratchShareGuard share(sub_scratch_, dec_scratch_);
            curr = prepare_piece_inputs(samples + plan[0].at, plan[0].size, &running_speech_trimmed);
        }
        timing_.frontend_ms += curr.frontend_ms;
        if (curr.chain && curr.valid_t > 0)
            record_encoder_timing(curr, run_prepared_ane_stages(*curr.chain, curr.valid_t, enc_row_));

        dispatch_group_t group = dispatch_group_create();
        dispatch_queue_t queue = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

        for (size_t k = 0; k < plan.size(); ++k) {
            PreparedPiece next{};
            if (k + 1 < plan.size()) {
                ScratchShareGuard share(sub_scratch_, dec_scratch_);
                next = prepare_piece_inputs(samples + plan[k + 1].at, plan[k + 1].size, &running_speech_trimmed);
                timing_.frontend_ms += next.frontend_ms;
            }
            const bool run_curr_dec = (curr.chain != nullptr && curr.valid_t > 0);
            (void)run_overlapped_ane_and_decode(group, queue, next, run_curr_dec, [&] {
                out[k] = decode_encoded_piece(enc_row_.data(), curr.valid_t, plan[k].size, language, nullptr, 0,
                                              curr.active_samples);
            });
            curr = next;
        }

        timing_.elapsed_ms += ms_since(t_pipe0);
        return out;
    }

    // Constant-memory heterogeneous streaming pipeline for transcribe_long(): prepares piece (k + 1)'s mel/subsampler
    // FP16 IOSurface inputs inside pull_piece's visitor (before transcribe_long erases piece (k + 1)'s raw PCM), then
    // overlaps piece (k + 1)'s 100%-ANE encoder stages with piece k's 8-P-core Matrix8 GQA decode in O(1) memory.
    void transcribe_piece_stream(const PullStreamPiece &pull_piece, Language language,
                                 const EmitStreamPiece &emit_piece) override {
        struct ActiveStreamPiece {
            PreparedPiece prep{};
            size_t size = 0;
            double encoder_ms = 0.0;
        };

        timing_ = {};
        draft_cache_.clear();
        const auto t_pipe0 = Clock::now();
        std::optional<ActiveStreamPiece> curr;
        dispatch_group_t group = dispatch_group_create();
        dispatch_queue_t queue = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

        const auto decode_active = [&](const ActiveStreamPiece &act, double &out_dec_ms) -> std::vector<Word> {
            const double dec_before = timing_.decoder_ms;
            std::vector<Word> words = decode_encoded_piece(enc_row_.data(), act.prep.valid_t, act.size, language,
                                                           nullptr, 0, act.prep.active_samples);
            out_dec_ms = timing_.decoder_ms - dec_before;
            return words;
        };
        const auto make_piece_timing = [](const ActiveStreamPiece &act, double dec_ms) -> Timing {
            Timing tm{};
            tm.frontend_ms = act.prep.frontend_ms;
            tm.encoder_ms = act.encoder_ms;
            tm.decoder_ms = dec_ms;
            tm.chunks = 1;
            tm.valid_frames = act.prep.valid_t > 0 ? size_t(act.prep.valid_t) : 0;
            tm.bucket_frames = (act.prep.chain && act.prep.valid_t > 0) ? size_t(act.prep.chain->cap) : 0;
            return tm;
        };
        const auto flush_curr = [&]() {
            if (!curr.has_value())
                return;
            double dec_ms = 0.0;
            std::vector<Word> words = decode_active(*curr, dec_ms);
            ++timing_.chunks;
            const Timing tm = make_piece_timing(*curr, dec_ms);
            curr.reset();
            emit_piece(std::move(words), tm, false);
        };

        for (;;) {
            bool pulled_silent = false;
            size_t pulled_size = 0;
            PreparedPiece pulled_prep{};
            const bool has_next = pull_piece([&](const StreamPieceView &piece) {
                if (piece.size > chunk_limit())
                    throw std::invalid_argument("a piece is longer than the model's chunk limit");
                pulled_silent = piece.silent;
                pulled_size = piece.size;
                if (!pulled_silent && piece.size >= sample_rate / 100) {
                    ScratchShareGuard share(sub_scratch_, dec_scratch_);
                    pulled_prep = prepare_piece_inputs(piece.samples, piece.size);
                }
            });

            if (!has_next) {
                flush_curr();
                break;
            }
            if (pulled_silent) {
                flush_curr();
                emit_piece({}, Timing{}, true);
                continue;
            }

            timing_.frontend_ms += pulled_prep.frontend_ms;
            const bool next_has_ane = (pulled_prep.chain != nullptr && pulled_prep.valid_t > 0);
            if (!next_has_ane) {
                flush_curr();
                ++timing_.chunks;
                Timing short_tm{};
                short_tm.frontend_ms = pulled_prep.frontend_ms;
                short_tm.chunks = 1;
                emit_piece({}, short_tm, false);
                continue;
            }

            if (!curr.has_value()) {
                const double enc_ms = run_prepared_ane_stages(*pulled_prep.chain, pulled_prep.valid_t, enc_row_);
                record_encoder_timing(pulled_prep, enc_ms);
                curr = ActiveStreamPiece{pulled_prep, pulled_size, enc_ms};
                continue;
            }

            std::vector<Word> curr_words;
            double curr_dec_ms = 0.0;
            const double next_enc_ms = run_overlapped_ane_and_decode(
                group, queue, pulled_prep, /*run_curr_dec=*/true,
                [&] { curr_words = decode_active(*curr, curr_dec_ms); });

            ++timing_.chunks;
            const Timing curr_tm = make_piece_timing(*curr, curr_dec_ms);
            curr = ActiveStreamPiece{pulled_prep, pulled_size, next_enc_ms};
            emit_piece(std::move(curr_words), curr_tm, false);
        }

        timing_.elapsed_ms = ms_since(t_pipe0);
    }

  public:
    CohereCoreML(const std::string &model_dir, Precision precision, CoreMLBuckets buckets)
        : CohereCoreML(load_cohere_coreml(model_dir, precision, buckets)) {}

    const char *encoder_device() const override { return "ANE (CoreML)"; }

    void trim_idle_scratch() override {
        CohereBackend::trim_idle_scratch();
        std::vector<float>().swap(enc_row_);
        std::vector<float>().swap(enc_row_next_);
        @autoreleasepool {
            if (small_)
                release_chain_io(*small_);
            release_chain_io(large_);
        }
        malloc_zone_pressure_relief(nullptr, 0);
    }
};

} // namespace

std::unique_ptr<Transcriber> make_cohere_coreml_transcriber(const std::string &model_dir, Precision precision,
                                                            CoreMLBuckets buckets) {
    return std::make_unique<CohereCoreML>(model_dir, precision, buckets);
}

CoreMLPlanStats inspect_cohere_coreml_plan(const std::string &model_dir, Precision precision,
                                           const std::string &bucket) {
    if (bucket != "encoder_t32" && bucket != "encoder_t112" && bucket != "encoder")
        throw std::invalid_argument("cohere-coreml: unknown bucket '" + bucket + "'");
    const CoreMLBuckets lookup = bucket == "encoder_t32" ? CoreMLBuckets::both : CoreMLBuckets::large_only;
    const CohereResolvedPaths paths = resolve_cohere_paths(model_dir, precision, lookup);
    const CohereVocab voc = load_cohere_vocab(paths.vocab_path.string());
    const std::vector<fs::path> &stages = (bucket == "encoder_t32") ? paths.t32_stages : paths.t112_stages;
    if (stages.empty())
        throw std::runtime_error("cohere-coreml: no compiled stages for " + bucket);
    validate_stage_dirs(stages, voc.enc_layers, bucket == "encoder_t32" ? bucket_small : bucket_large);
#if TARGET_OS_IPHONE
    const std::string plan_fp = stage_cache_fingerprint(stages);
    const fs::path plan_file = plan_cache_path(plan_fp, bucket);
    if (const auto cached = read_cached_plan_stats(plan_file, plan_fp))
        return *cached;
#endif
#if TARGET_OS_IPHONE
    std::unordered_set<std::string> pre_plan_dirs;
    {
        const fs::path os_dir = e5_bundle_cache_os_dir();
        std::error_code pre_ec;
        if (!os_dir.empty() && fs::is_directory(os_dir, pre_ec)) {
            for (fs::directory_iterator it(os_dir, pre_ec), end; !pre_ec && it != end; it.increment(pre_ec))
                pre_plan_dirs.insert(it->path().filename().string());
        }
    }
#endif
    CoreMLPlanStats total{};
    for (const fs::path &st : stages) {
        @autoreleasepool {
            const CoreMLPlanStats s = coreml::inspect_mlmodelc_plan_sync(st, kTag, 120, st.string());
            total.total_ops += s.total_ops;
            total.ane_ops += s.ane_ops;
            total.cpu_ops += s.cpu_ops;
            total.gpu_ops += s.gpu_ops;
            total.ane_cores = std::max(total.ane_cores, s.ane_cores);
        }
#if TARGET_OS_IPHONE
        if (!pre_plan_dirs.empty()) {
            const fs::path os_dir = e5_bundle_cache_os_dir();
            std::error_code cl_ec;
            for (fs::directory_iterator it(os_dir, cl_ec), end; !cl_ec && it != end; it.increment(cl_ec)) {
                if (pre_plan_dirs.count(it->path().filename().string()) == 0) {
                    std::error_code rm_ec;
                    fs::remove_all(it->path(), rm_ec);
                }
            }
        }
        sanitize_and_restore_e5_cache(/*reset_if_incomplete=*/false);
#endif
        malloc_zone_pressure_relief(nullptr, 0);
    }
#if TARGET_OS_IPHONE
    write_cached_plan_stats(plan_file, plan_fp, total);
#endif
    return total;
}

void inspect_cohere_coreml_plan_async(
    const std::string &model_dir, Precision precision, const std::string &bucket,
    std::function<void(std::optional<CoreMLPlanStats>, std::string)> completion) {
    const std::string model_dir_copy(model_dir);
    const std::string bucket_copy(bucket);
    auto cb = std::make_shared<std::function<void(std::optional<CoreMLPlanStats>, std::string)>>(std::move(completion));
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        try {
            CoreMLPlanStats s = inspect_cohere_coreml_plan(model_dir_copy, precision, bucket_copy);
            (*cb)(s, {});
        } catch (const std::exception &e) {
            (*cb)(std::nullopt, e.what());
        }
    });
}

} // namespace dictate
