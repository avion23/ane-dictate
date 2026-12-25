#pragma once

#include "asr/cohere/e5rt_cache.hpp"

#include <TargetConditionals.h>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace dictate::cohere::e5rt_platform {

void log_e5_purge(const char *reason) noexcept;
uint64_t darwin_phys_footprint_bytes() noexcept;
bool is_dead_pid_compiler_tmp_bundle(std::string_view name) noexcept;
void reap_dead_compiler_tmp_bundles(const std::filesystem::path &cache_root, const std::filesystem::path &os_dir);

#if TARGET_OS_IPHONE
struct IosE5Env {
    std::string os_ver;
    std::filesystem::path vault_root;
    std::string bin_id;
};

struct PrecheckedIosE5State {
    e5rt::E5CacheCounts counts{};
    std::string stamp_fp;
    std::filesystem::path stamp_file;
    bool had_stamp = false;
};

std::string current_binary_identity_hex();
std::string os_build_version();
std::filesystem::path e5_bundle_cache_root_dir();
std::filesystem::path e5_bundle_cache_os_dir(const std::string &os_ver);
std::filesystem::path ensure_e5_vault_root_dir();
e5rt::E5CacheCounts count_e5_cache_entries(const std::string &os_ver);
#if !TARGET_OS_SIMULATOR
size_t count_compiled_e5_bundles(const std::string &os_ver);
#endif
void sanitize_and_restore_e5_cache(bool reset_if_incomplete, const std::string &os_ver,
                                   const std::filesystem::path &vault_root, size_t min_coherent_entries = 1,
                                   bool allow_vault_restore = true);
void snapshot_e5_cache_to_vault(const std::string &os_ver, const std::filesystem::path &vault_root);
void persist_stamped_e5_vault_snapshot(const std::string &os_ver, const std::filesystem::path &vault_root,
                                       const std::filesystem::path &stamp_file, const std::string &stamp_fp);
bool has_prior_e5_artifacts_for_current_os(const std::string &os_ver, const std::filesystem::path &vault_root);
void purge_e5_cache_vault_and_stamps_for_current_os(const std::string &os_ver, const std::filesystem::path &vault_root,
                                                    const char *reason);
#if !TARGET_OS_SIMULATOR
uint64_t unreserved_caches_free_bytes() noexcept;
[[noreturn]] void throw_ane_cpu_fallback_error();
#endif
void verify_cold_e5_storage_or_throw(const std::vector<std::filesystem::path> &stage_paths, bool cache_warm);
IosE5Env make_ios_e5_env();
std::string stage_cache_fingerprint_for_env(const std::vector<std::filesystem::path> &stage_paths, const IosE5Env &env,
                                            const char *function_name = nullptr);
void emit_ios_load_timing_log(const char *line) noexcept;
#else
std::filesystem::path macos_app_e5_bundle_cache_root_dir();
std::filesystem::path macos_app_e5_bundle_cache_os_dir();
bool has_prior_e5_artifacts_for_current_os();
void purge_e5_cache_vault_and_stamps_for_current_os(const char *reason);
#endif

// Checks prior E5 artifacts and, if a one-time cold retry is allowed, releases allocator pressure,
// purges stale cache/vault/stamps, and verifies iOS cold storage headroom.
bool begin_cold_retry_after_stage_failure(const std::vector<std::filesystem::path> &stage_paths, const char *reason,
                                          bool allow_self_heal, bool already_retried
#if TARGET_OS_IPHONE
                                          ,
                                          const std::string &os_ver, const std::filesystem::path &vault_root
#endif
);

} // namespace dictate::cohere::e5rt_platform
