#include "asr/cohere/e5rt_platform.hpp"

#include "core/types.hpp"

#import <Foundation/Foundation.h>
#include <algorithm>
#include <cerrno>
#include <csignal>
#include <cstdio>
#include <fcntl.h>
#include <mach/mach.h>
#include <malloc/malloc.h>
#include <os/log.h>
#include <stdexcept>
#include <sys/sysctl.h>
#include <unistd.h>
#if TARGET_OS_IPHONE
#include <CommonCrypto/CommonDigest.h>
#include <mach-o/ldsyms.h>
#include <mach-o/loader.h>
#if !TARGET_OS_SIMULATOR
#include <sys/statvfs.h>
#endif
#endif

namespace dictate::cohere::e5rt_platform {
namespace fs = std::filesystem;

void log_e5_purge(const char *reason) noexcept {
    const char *msg = (reason && reason[0] != '\0') ? reason : "CoreML load failure";
    std::fprintf(stderr,
                 "cohere-coreml: purged corrupted E5 cache after load failure; retrying cold ANE compile once (%s)\n",
                 msg);
    os_log_error(OS_LOG_DEFAULT,
                 "cohere-coreml: purged corrupted E5 cache after load failure; retrying cold ANE compile once "
                 "(%{public}s)",
                 msg);
}

uint64_t darwin_phys_footprint_bytes() noexcept {
    task_vm_info_data_t vm_info{};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (::task_info(::mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&vm_info), &count) != KERN_SUCCESS)
        return 0;
    return static_cast<uint64_t>(vm_info.phys_footprint);
}

bool is_dead_pid_compiler_tmp_bundle(std::string_view name) noexcept {
    if (!e5rt::is_compiler_tmp_bundle_name(name))
        return false;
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
        return false;
    return !(::kill(static_cast<pid_t>(pid_val), 0) == 0 || errno == EPERM);
}

void reap_dead_compiler_tmp_bundles(const fs::path &cache_root, const fs::path &os_dir) {
    std::error_code ec;
    if (!cache_root.empty() && fs::is_directory(cache_root, ec)) {
        for (fs::directory_iterator it(cache_root, ec), end; !ec && it != end; it.increment(ec)) {
            if (is_dead_pid_compiler_tmp_bundle(it->path().filename().string())) {
                std::error_code rm_ec;
                fs::remove_all(it->path(), rm_ec);
            }
        }
    }
    if (!os_dir.empty() && fs::is_directory(os_dir, ec)) {
        for (fs::directory_iterator it(os_dir, ec), end; !ec && it != end; it.increment(ec)) {
            if (!it->is_directory(ec))
                continue;
            const std::string hname = it->path().filename().string();
            if (is_dead_pid_compiler_tmp_bundle(hname)) {
                std::error_code rm_ec;
                fs::remove_all(it->path(), rm_ec);
                continue;
            }
            std::error_code sub_ec;
            for (fs::directory_iterator sub_it(it->path(), sub_ec), sub_end; !sub_ec && sub_it != sub_end;
                 sub_it.increment(sub_ec)) {
                if (is_dead_pid_compiler_tmp_bundle(sub_it->path().filename().string())) {
                    std::error_code rm_ec;
                    fs::remove_all(sub_it->path(), rm_ec);
                }
            }
        }
    }
}

#if TARGET_OS_IPHONE
// Reads the active Mach-O image's 16-byte LC_UUID and hashes its LC_CODE_SIGNATURE blob via SHA-256 (first 16 bytes)
// directly from the executable on disk (zero globals/statics, zero heap alloc in hash loop).
// Tying warm stamps to both LC_UUID and code signature prevents a freshly built OR re-signed binary (same LC_UUID,
// new CDHash -> CoreML exists=0) from mistaking the prior binary's stamp for warm and launching 3 contended cold compiles.
std::string current_binary_identity_hex() {
    const auto *hdr = reinterpret_cast<const struct mach_header_64 *>(&__dso_handle);
    if (hdr->magic != MH_MAGIC_64 || hdr->ncmds == 0 || hdr->sizeofcmds > (1u << 20))
        return {};
    std::string uuid_hex;
    uint32_t cs_off = 0;
    uint32_t cs_size = 0;
    const uint8_t *cmd_ptr = reinterpret_cast<const uint8_t *>(hdr + 1);
    const uint8_t *const cmd_end = cmd_ptr + hdr->sizeofcmds;
    for (uint32_t i = 0; i < hdr->ncmds && cmd_ptr + sizeof(struct load_command) <= cmd_end; ++i) {
        const auto *lc = reinterpret_cast<const struct load_command *>(cmd_ptr);
        if (lc->cmdsize < sizeof(struct load_command) || cmd_ptr + lc->cmdsize > cmd_end)
            break;
        if (lc->cmd == LC_UUID && lc->cmdsize >= sizeof(struct uuid_command)) {
            const auto *uc = reinterpret_cast<const struct uuid_command *>(cmd_ptr);
            uuid_hex.reserve(65);
            for (size_t b = 0; b < 16; ++b) {
                const auto pair = byte_to_hex(uc->uuid[b]);
                uuid_hex.push_back(pair[0]);
                uuid_hex.push_back(pair[1]);
            }
        } else if (lc->cmd == LC_CODE_SIGNATURE && lc->cmdsize >= sizeof(struct linkedit_data_command)) {
            const auto *ldc = reinterpret_cast<const struct linkedit_data_command *>(cmd_ptr);
            cs_off = ldc->dataoff;
            cs_size = ldc->datasize;
        }
        cmd_ptr += lc->cmdsize;
    }
    if (cs_size > 0 && cs_size <= (16u << 20)) {
        NSString *exec_path = NSBundle.mainBundle.executablePath;
        if (exec_path.length > 0) {
            const int fd = ::open(exec_path.fileSystemRepresentation, O_RDONLY | O_CLOEXEC);
            if (fd >= 0) {
                uint32_t file_magic = 0;
                if (::pread(fd, &file_magic, sizeof(file_magic), 0) == static_cast<ssize_t>(sizeof(file_magic)) &&
                    file_magic == MH_MAGIC_64) {
                    CC_SHA256_CTX sha_ctx{};
                    CC_SHA256_Init(&sha_ctx);
                    uint8_t buf[8192];
                    uint32_t total = 0;
                    bool ok = true;
                    while (total < cs_size) {
                        const size_t want = std::min<size_t>(sizeof(buf), cs_size - total);
                        const ssize_t n = ::pread(fd, buf, want, static_cast<off_t>(cs_off) + static_cast<off_t>(total));
                        if (n < 0) {
                            if (errno == EINTR)
                                continue;
                            ok = false;
                            break;
                        }
                        if (n == 0) {
                            ok = false;
                            break;
                        }
                        CC_SHA256_Update(&sha_ctx, buf, static_cast<CC_LONG>(n));
                        total += static_cast<uint32_t>(n);
                    }
                    if (ok && total == cs_size) {
                        uint8_t digest[CC_SHA256_DIGEST_LENGTH];
                        CC_SHA256_Final(digest, &sha_ctx);
                        uuid_hex.push_back(':');
                        for (size_t b = 0; b < 16; ++b) {
                            const auto pair = byte_to_hex(digest[b]);
                            uuid_hex.push_back(pair[0]);
                            uuid_hex.push_back(pair[1]);
                        }
                    }
                }
                (void)::close(fd);
            }
        }
    }
    return uuid_hex;
}

std::string os_build_version() {
    char buf[128]{};
    size_t sz = sizeof(buf) - 1;
    if (sysctlbyname("kern.osversion", buf, &sz, nullptr, 0) != 0 || sz == 0)
        return "unknown";
    buf[sz] = '\0';
    return std::string(buf);
}

fs::path e5_bundle_cache_root_dir() {
    NSArray<NSString *> *dirs = NSSearchPathForDirectoriesInDomains(NSCachesDirectory, NSUserDomainMask, YES);
    if (dirs.count == 0)
        return {};
    const char *caches_path = dirs.firstObject.fileSystemRepresentation;
    if (!caches_path || !*caches_path)
        return {};
    NSString *bundle_id = NSBundle.mainBundle.bundleIdentifier;
    const char *bid_cstr = (bundle_id.length > 0) ? bundle_id.UTF8String : nullptr;
    if (!bid_cstr || !*bid_cstr)
        bid_cstr = "dev.anedictate.AneDictate";
    return fs::path(caches_path) / bid_cstr / "com.apple.e5rt.e5bundlecache";
}

fs::path e5_bundle_cache_os_dir(const std::string &os_ver) {
    const fs::path root = e5_bundle_cache_root_dir();
    return root.empty() ? fs::path{} : (root / os_ver);
}

// Non-purgeable ~26 KB vault in Library/Application Support/dev.anedictate.e5vault (excluded from iCloud backup,
// untouched by iOS CacheDelete) mirroring compiled H15.e5 + model.anehash + model.milhash descriptors, warm stamps,
// and 48-byte MLComputePlan caches so low-disk CacheDelete sweeps never force 30-45s recompiles.
fs::path ensure_e5_vault_root_dir() {
    fs::path base_dir;
    id raw_group = [NSBundle.mainBundle objectForInfoDictionaryKey:@"AneDictateAppGroup"];
    if ([raw_group isKindOfClass:[NSString class]]) {
        NSString *trimmed = [(NSString *)raw_group
            stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceAndNewlineCharacterSet]];
        if (trimmed.length > 0 && [trimmed rangeOfString:@"$("].location == NSNotFound) {
            NSURL *container =
                [[NSFileManager defaultManager] containerURLForSecurityApplicationGroupIdentifier:trimmed];
            const char *container_path = container.path.length > 0 ? container.path.fileSystemRepresentation : nullptr;
            if (container_path && *container_path) {
                base_dir = fs::path(container_path) / "Library" / "Application Support";
            }
        }
    }
    if (base_dir.empty()) {
        NSArray<NSString *> *dirs =
            NSSearchPathForDirectoriesInDomains(NSApplicationSupportDirectory, NSUserDomainMask, YES);
        if (dirs.count == 0)
            return {};
        const char *app_support_path = dirs.firstObject.fileSystemRepresentation;
        if (!app_support_path || !*app_support_path)
            return {};
        base_dir = fs::path(app_support_path);
    }
    NSString *bundle_path = NSBundle.mainBundle.bundlePath;
    const bool is_appex = bundle_path.length > 0 && [bundle_path hasSuffix:@".appex"];
    NSString *bundle_id = NSBundle.mainBundle.bundleIdentifier;
    const char *bid_cstr = bundle_id.length > 0 ? bundle_id.UTF8String : nullptr;
    const std::string_view bid = (bid_cstr && *bid_cstr) ? std::string_view(bid_cstr) : std::string_view{};
    const fs::path root = base_dir / e5rt::vault_dir_name_for_bundle(bid, is_appex);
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

e5rt::E5CacheCounts count_e5_cache_entries(const std::string &os_ver) {
    return e5rt::count_e5_cache_entries(e5_bundle_cache_os_dir(os_ver));
}
#if !TARGET_OS_SIMULATOR
size_t count_compiled_e5_bundles(const std::string &os_ver) { return count_e5_cache_entries(os_ver).e5_bundles; }
#endif

void sanitize_and_restore_e5_cache(bool reset_if_incomplete, const std::string &os_ver, const fs::path &vault_root,
                                   size_t min_coherent_entries, bool allow_vault_restore) {
    const fs::path cache_root = e5_bundle_cache_root_dir();
    const fs::path os_dir = cache_root.empty() ? fs::path{} : (cache_root / os_ver);
    std::error_code ec;
    const bool has_os_dir = !os_dir.empty() && fs::is_directory(os_dir, ec);
    const bool has_vault = !vault_root.empty() && fs::is_directory(vault_root, ec);
    if (!has_os_dir && !(allow_vault_restore && has_vault))
        return;
    reap_dead_compiler_tmp_bundles(cache_root, has_os_dir ? os_dir : fs::path{});
    if (allow_vault_restore && has_vault)
        e5rt::restore_e5_cache_from_vault(os_dir, vault_root, os_ver, min_coherent_entries, reset_if_incomplete);
    if (has_os_dir || (!os_dir.empty() && fs::is_directory(os_dir, ec)))
        e5rt::sanitize_e5_bundle_cache(os_dir, reset_if_incomplete, reset_if_incomplete ? min_coherent_entries : 0);
}

void snapshot_e5_cache_to_vault(const std::string &os_ver, const fs::path &vault_root) {
    if (vault_root.empty())
        return;
    (void)e5rt::snapshot_e5_cache_to_vault(e5_bundle_cache_os_dir(os_ver), vault_root / os_ver);
}

void persist_stamped_e5_vault_snapshot(const std::string &os_ver, const fs::path &vault_root,
                                       const fs::path &stamp_file, const std::string &stamp_fp) {
    if (vault_root.empty())
        return;
    (void)e5rt::snapshot_e5_cache_to_vault_if_stamped(
        e5_bundle_cache_os_dir(os_ver), vault_root, os_ver, stamp_file, stamp_fp, e5rt::kDefaultMaxE5Entries);
}

bool has_prior_e5_artifacts_for_current_os(const std::string &os_ver, const fs::path &vault_root) {
    const fs::path os_dir = e5_bundle_cache_os_dir(os_ver);
    return e5rt::has_any_e5_cache_or_vault_artifacts(os_dir, vault_root, os_ver);
}

void purge_e5_cache_vault_and_stamps_for_current_os(const std::string &os_ver, const fs::path &vault_root,
                                                    const char *reason) {
    const fs::path os_dir = e5_bundle_cache_os_dir(os_ver);
    (void)e5rt::purge_e5_cache_vault_and_stamps(os_dir, vault_root, os_ver);
    log_e5_purge(reason);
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
    const size_t effective_compiled = cache_warm ? stage_paths.size() : 0;
    e5rt::verify_cold_e5_storage_or_throw(stage_paths, effective_compiled, unreserved_caches_free_bytes());
#else
    (void)stage_paths;
    (void)cache_warm;
#endif
}

IosE5Env make_ios_e5_env() {
    return IosE5Env{os_build_version(), ensure_e5_vault_root_dir(), current_binary_identity_hex()};
}

std::string stage_cache_fingerprint_for_env(const std::vector<fs::path> &stage_paths, const IosE5Env &env,
                                            const char *function_name) {
    const std::string_view fn =
        (function_name && function_name[0] != '\0') ? std::string_view(function_name) : std::string_view{};
    if (!env.bin_id.empty())
        return e5rt::stage_cache_fingerprint(stage_paths, env.os_ver, fn, env.bin_id);
    return e5rt::stage_cache_fingerprint(stage_paths, env.os_ver, fn, current_binary_identity_hex());
}

void emit_ios_load_timing_log(const char *line) noexcept {
    if (!line)
        return;
    os_log_t log = os_log_create("dev.anedictate", "LoadTiming");
    os_log(log, "%{public}s", line);
    std::fprintf(stdout, "%s\n", line);
    std::fflush(stdout);
}
#else
fs::path macos_app_e5_bundle_cache_root_dir() {
    NSString *bundle_id = NSBundle.mainBundle.bundleIdentifier;
    if (!bundle_id.length)
        return {};
    NSArray<NSString *> *dirs = NSSearchPathForDirectoriesInDomains(NSCachesDirectory, NSUserDomainMask, YES);
    if (dirs.count == 0)
        return {};
    return fs::path(dirs.firstObject.UTF8String) / bundle_id.UTF8String / "com.apple.e5rt.e5bundlecache";
}

fs::path macos_app_e5_bundle_cache_os_dir() {
    const fs::path root = macos_app_e5_bundle_cache_root_dir();
    if (root.empty())
        return {};
    char buf[128]{};
    size_t sz = sizeof(buf) - 1;
    if (sysctlbyname("kern.osversion", buf, &sz, nullptr, 0) != 0 || sz == 0)
        return {};
    buf[sz] = '\0';
    return root / buf;
}

bool has_prior_e5_artifacts_for_current_os() {
    const fs::path os_dir = macos_app_e5_bundle_cache_os_dir();
    return e5rt::has_any_e5_cache_or_vault_artifacts(os_dir);
}

void purge_e5_cache_vault_and_stamps_for_current_os(const char *reason) {
    const fs::path os_dir = macos_app_e5_bundle_cache_os_dir();
    (void)e5rt::purge_e5_cache_vault_and_stamps(os_dir);
    log_e5_purge(reason);
}
#endif

bool begin_cold_retry_after_stage_failure(const std::vector<fs::path> &stage_paths, const char *reason,
                                          bool allow_self_heal, bool already_retried
#if TARGET_OS_IPHONE
                                          ,
                                          const std::string &os_ver, const fs::path &vault_root
#endif
) {
#if TARGET_OS_IPHONE
    const bool had_prior = has_prior_e5_artifacts_for_current_os(os_ver, vault_root);
#else
    const bool had_prior = has_prior_e5_artifacts_for_current_os();
#endif
    if (!e5rt::should_retry_cold_after_failure(allow_self_heal, already_retried, had_prior))
        return false;
    malloc_zone_pressure_relief(nullptr, 0);
#if TARGET_OS_IPHONE
    purge_e5_cache_vault_and_stamps_for_current_os(os_ver, vault_root, reason);
    verify_cold_e5_storage_or_throw(stage_paths, false);
#else
    (void)stage_paths;
    purge_e5_cache_vault_and_stamps_for_current_os(reason);
#endif
    return true;
}

} // namespace dictate::cohere::e5rt_platform
