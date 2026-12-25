#include "asr/cohere/e5rt_cache.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <limits>
#include <pthread.h>
#include <csignal>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_set>

namespace dictate::cohere::e5rt {

namespace {

uint64_t next_unique_token() noexcept {
    uint64_t rnd = 0;
#if defined(__APPLE__)
    ::arc4random_buf(&rnd, sizeof(rnd));
#else
    const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
    rnd = static_cast<uint64_t>(now) ^ reinterpret_cast<uintptr_t>(&rnd);
#endif
    return rnd;
}

std::filesystem::path create_unique_staging_dir(const std::filesystem::path &parent, std::string_view prefix) {
    namespace fs = std::filesystem;
    const std::string tag = current_pid_tid_tag();
    for (int attempt = 0; attempt < 32; ++attempt) {
        char tok[32];
        const int n = std::snprintf(tok, sizeof(tok), "%016llx",
                                    static_cast<unsigned long long>(next_unique_token()));
        if (n <= 0)
            return {};
        const std::string name = std::string(prefix) + "_" + tag + "_" + std::string(tok, static_cast<size_t>(n)) +
                                 ".staging";
        const fs::path cand = parent / name;
        if (::mkdir(cand.c_str(), 0700) == 0)
            return cand;
        if (errno != EEXIST)
            return {};
    }
    return {};
}

bool is_valid_manifest_component(std::string_view s, bool disallow_path_sep, bool require_nonempty) noexcept {
    if (require_nonempty && s.empty())
        return false;
    if (disallow_path_sep && (s == "." || s == ".."))
        return false;
    for (const char ch : s) {
        if (ch == '\0' || ch == '\n' || ch == '\r')
            return false;
        if (disallow_path_sep && (ch == '/' || ch == '\\'))
            return false;
    }
    return true;
}

bool copy_regular_file_verified(const std::filesystem::path &src, const std::filesystem::path &dst) {
    namespace fs = std::filesystem;
    std::error_code sz_ec;
    const uintmax_t src_sz = fs::file_size(src, sz_ec);
    if (sz_ec || src_sz == static_cast<uintmax_t>(-1))
        return false;
    std::error_code cp_ec;
    if (!fs::copy_file(src, dst, fs::copy_options::none, cp_ec) || cp_ec)
        return false;
    std::error_code dst_sz_ec;
    const uintmax_t dst_sz = fs::file_size(dst, dst_sz_ec);
    if (dst_sz_ec || dst_sz != src_sz)
        return false;
    copy_path_mtime(src, dst);
    return true;
}

bool copy_tree_verified(const std::filesystem::path &src_dir, const std::filesystem::path &dst_dir, bool skip_dotfiles,
                        size_t *out_copied_files) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!fs::is_directory(src_dir, ec))
        return false;
    size_t copied_files = 0;
    std::vector<std::pair<fs::path, fs::path>> dir_pairs;
    for (fs::recursive_directory_iterator it(src_dir, ec), end; !ec && it != end; it.increment(ec)) {
        std::error_code rel_ec;
        const fs::path rel = fs::relative(it->path(), src_dir, rel_ec);
        if (rel_ec || rel.empty())
            return false;
        if (skip_dotfiles) {
            bool hidden = false;
            for (const fs::path &part : rel) {
                if (starts_with(part.string(), ".")) {
                    hidden = true;
                    break;
                }
            }
            if (hidden) {
                std::error_code d_ec;
                if (it->is_directory(d_ec))
                    it.disable_recursion_pending();
                continue;
            }
        }
        const fs::path dst_entry = dst_dir / rel;
        std::error_code st_ec;
        const fs::file_status st = it->symlink_status(st_ec);
        if (st_ec)
            return false;
        if (fs::is_directory(st)) {
            std::error_code mk_ec;
            fs::create_directories(dst_entry, mk_ec);
            if (mk_ec)
                return false;
            dir_pairs.emplace_back(it->path(), dst_entry);
        } else if (fs::is_regular_file(st)) {
            if (!copy_regular_file_verified(it->path(), dst_entry))
                return false;
            ++copied_files;
        } else {
            return false;
        }
    }
    if (ec)
        return false;
    for (auto rit = dir_pairs.rbegin(); rit != dir_pairs.rend(); ++rit)
        copy_path_mtime(rit->first, rit->second);
    copy_path_mtime(src_dir, dst_dir);
    if (out_copied_files)
        *out_copied_files = copied_files;
    return true;
}

bool write_snapshot_manifest(const std::filesystem::path &stage_dir, const SnapshotKey &key) {
    const std::filesystem::path manifest_path = stage_dir / std::string(kSnapshotManifestFileName);
    std::string body;
    body.reserve(64 + key.os_build.size() + key.binary_id.size() + key.fingerprint.size());
    body.append("v1\nos_build=");
    body.append(key.os_build);
    body.append("\nbinary_id=");
    body.append(key.binary_id);
    body.append("\nfingerprint=");
    body.append(key.fingerprint);
    body.append("\ngeneration=");
    body.append(std::to_string(key.generation));
    body.push_back('\n');

    const int fd = ::open(manifest_path.c_str(), O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC, 0600);
    if (fd < 0)
        return false;
    size_t written = 0;
    while (written < body.size()) {
        const ssize_t n = ::write(fd, body.data() + written, body.size() - written);
        if (n < 0) {
            if (errno == EINTR)
                continue;
            (void)::close(fd);
            return false;
        }
        written += static_cast<size_t>(n);
    }
    const bool sync_ok = (::fsync(fd) == 0);
    const bool close_ok = (::close(fd) == 0);
    return sync_ok && close_ok;
}

bool parse_uint64_strict(std::string_view sv, uint64_t &out) noexcept {
    if (sv.empty())
        return false;
    uint64_t val = 0;
    for (const char ch : sv) {
        if (ch < '0' || ch > '9')
            return false;
        const uint64_t digit = static_cast<uint64_t>(ch - '0');
        if (val > (std::numeric_limits<uint64_t>::max() - digit) / 10ULL)
            return false;
        val = val * 10ULL + digit;
    }
    out = val;
    return true;
}

// Atomically replaces dst_dir with stage_dir on the same volume without ever unlinking dst_dir on failure.
// On Darwin, uses renameatx_np(RENAME_EXCL) when absent and renameatx_np(RENAME_SWAP) when present.
bool atomic_swap_dir_into_place(const std::filesystem::path &stage_dir, const std::filesystem::path &dst_dir,
                                std::filesystem::path *out_swapped_old = nullptr) {
    namespace fs = std::filesystem;
    std::error_code rm_ec;
#if defined(__APPLE__) && defined(RENAME_SWAP) && defined(RENAME_EXCL)
    for (int attempt = 0; attempt < 4; ++attempt) {
        if (::renameatx_np(AT_FDCWD, stage_dir.c_str(), AT_FDCWD, dst_dir.c_str(), RENAME_EXCL) == 0)
            return true;
        if (errno != EEXIST)
            return false;
        if (::renameatx_np(AT_FDCWD, stage_dir.c_str(), AT_FDCWD, dst_dir.c_str(), RENAME_SWAP) == 0) {
            if (out_swapped_old)
                *out_swapped_old = stage_dir;
            else
                fs::remove_all(stage_dir, rm_ec);
            return true;
        }
        if (errno != ENOENT)
            return false;
    }
    return false;
#else
    std::error_code ex_ec;
    if (!fs::exists(dst_dir, ex_ec)) {
        std::error_code mv_ec;
        fs::rename(stage_dir, dst_dir, mv_ec);
        return !mv_ec;
    }
    const fs::path old_dir = create_unique_staging_dir(dst_dir.parent_path(), ".vault_old_" + dst_dir.filename().string());
    if (old_dir.empty())
        return false;
    fs::remove(old_dir, rm_ec);
    std::error_code old_mv_ec;
    fs::rename(dst_dir, old_dir, old_mv_ec);
    if (old_mv_ec)
        return false;
    std::error_code mv_ec;
    fs::rename(stage_dir, dst_dir, mv_ec);
    if (mv_ec) {
        std::error_code restore_ec;
        fs::rename(old_dir, dst_dir, restore_ec);
        return false;
    }
    if (out_swapped_old)
        *out_swapped_old = old_dir;
    else
        fs::remove_all(old_dir, rm_ec);
    return true;
#endif
}

} // namespace

bool advise_file_readahead(const std::filesystem::path &path) noexcept {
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

size_t advise_stage_readahead(const std::filesystem::path &stage_dir) noexcept {
    size_t advised = 0;
    if (advise_file_readahead(stage_dir / "model.mil"))
        ++advised;
    if (advise_file_readahead(stage_dir / "weights" / "weight.bin"))
        ++advised;
    return advised;
}

int64_t path_mtime_ns(const std::filesystem::path &p) noexcept {
    struct stat st {};
    if (::stat(p.c_str(), &st) != 0)
        return 0;
#if defined(__APPLE__)
    return int64_t(st.st_mtimespec.tv_sec) * 1000000000LL + int64_t(st.st_mtimespec.tv_nsec);
#else
    return int64_t(st.st_mtim.tv_sec) * 1000000000LL + int64_t(st.st_mtim.tv_nsec);
#endif
}

void copy_path_mtime(const std::filesystem::path &src, const std::filesystem::path &dst) noexcept {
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

E5SubBundleInspection inspect_e5_sub_bundle(const std::filesystem::path &sub_bundle) {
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

bool has_complete_e5_sub_bundle(const std::filesystem::path &sub_bundle) {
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

std::string read_trimmed_milhash_target(const std::filesystem::path &milhash_file) {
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

E5CacheCounts count_e5_cache_entries(const std::filesystem::path &os_dir) {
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

size_t count_compiled_e5_bundles(const std::filesystem::path &os_dir) {
    return count_e5_cache_entries(os_dir).e5_bundles;
}

void sanitize_e5_bundle_cache(const std::filesystem::path &os_dir, bool reset_if_no_e5,
                                     size_t min_coherent_entries,
                                     size_t max_e5_entries) {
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

std::string current_pid_tid_tag() {
    uint64_t tid = 0;
#if defined(__APPLE__)
    if (::pthread_threadid_np(nullptr, &tid) != 0)
        tid = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(::pthread_self()));
#else
    tid = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(::pthread_self()));
#endif
    return std::to_string(static_cast<long>(::getpid())) + "_" + std::to_string(static_cast<unsigned long long>(tid));
}

bool atomic_copy_dir_tree(const std::filesystem::path &src_dir, const std::filesystem::path &dst_dir) {
    namespace fs = std::filesystem;
    if (src_dir.empty() || dst_dir.empty())
        return false;
    const fs::path parent = dst_dir.parent_path().empty() ? fs::path(".") : dst_dir.parent_path();
    std::error_code mk_ec;
    fs::create_directories(parent, mk_ec);
    if (mk_ec)
        return false;
    const fs::path tmp_dir = create_unique_staging_dir(parent, ".vault_tmp_" + dst_dir.filename().string());
    if (tmp_dir.empty())
        return false;
    std::error_code rm_ec;
    if (!copy_tree_verified(src_dir, tmp_dir, /*skip_dotfiles=*/false, nullptr)) {
        fs::remove_all(tmp_dir, rm_ec);
        return false;
    }
    if (!atomic_swap_dir_into_place(tmp_dir, dst_dir)) {
        fs::remove_all(tmp_dir, rm_ec);
        return false;
    }
    return true;
}

void restore_e5_cache_from_vault(const std::filesystem::path &os_dir, const std::filesystem::path &vault_root,
                                        std::string_view os_ver, size_t min_coherent_entries,
                                        bool reset_if_incomplete,
                                        size_t max_e5_entries) {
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
        const std::string vname = vit->path().filename().string();
        if (!starts_with(vname, ".") && vname != os_ver) {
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

std::optional<SnapshotKey> read_snapshot_manifest(const std::filesystem::path &vault_os) {
    if (vault_os.empty())
        return std::nullopt;
    const std::filesystem::path manifest_path = vault_os / std::string(kSnapshotManifestFileName);
    const int fd = ::open(manifest_path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0)
        return std::nullopt;
    struct stat st {};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0 || st.st_size > 4096) {
        (void)::close(fd);
        return std::nullopt;
    }
    std::string buf(static_cast<size_t>(st.st_size), '\0');
    size_t got = 0;
    while (got < buf.size()) {
        const ssize_t n = ::read(fd, buf.data() + got, buf.size() - got);
        if (n < 0) {
            if (errno == EINTR)
                continue;
            (void)::close(fd);
            return std::nullopt;
        }
        if (n == 0)
            break;
        got += static_cast<size_t>(n);
    }
    (void)::close(fd);
    buf.resize(got);

    SnapshotKey key{};
    bool saw_version = false;
    bool saw_os = false;
    bool saw_bin = false;
    bool saw_fp = false;
    bool saw_gen = false;
    size_t pos = 0;
    while (pos < buf.size()) {
        const size_t nl = buf.find('\n', pos);
        const std::string_view line =
            (nl == std::string::npos) ? std::string_view(buf).substr(pos) : std::string_view(buf).substr(pos, nl - pos);
        pos = (nl == std::string::npos) ? buf.size() : nl + 1;
        if (!saw_version) {
            if (line != "v1")
                return std::nullopt;
            saw_version = true;
            continue;
        }
        if (line.empty())
            continue;
        const size_t eq = line.find('=');
        if (eq == std::string_view::npos)
            return std::nullopt;
        const std::string_view k = line.substr(0, eq);
        const std::string_view v = line.substr(eq + 1);
        if (k == "os_build") {
            if (saw_os || !is_valid_manifest_component(v, true, true))
                return std::nullopt;
            key.os_build.assign(v);
            saw_os = true;
        } else if (k == "binary_id") {
            if (saw_bin || !is_valid_manifest_component(v, false, false))
                return std::nullopt;
            key.binary_id.assign(v);
            saw_bin = true;
        } else if (k == "fingerprint") {
            if (saw_fp || !is_valid_manifest_component(v, false, true))
                return std::nullopt;
            key.fingerprint.assign(v);
            saw_fp = true;
        } else if (k == "generation") {
            if (saw_gen || !parse_uint64_strict(v, key.generation))
                return std::nullopt;
            saw_gen = true;
        } else {
            return std::nullopt;
        }
    }
    if (!saw_version || !saw_os || !saw_bin || !saw_fp || !saw_gen)
        return std::nullopt;
    return key;
}

SnapshotResult publish_snapshot(const std::filesystem::path &source,
                                const std::filesystem::path &vault,
                                const SnapshotKey &key) {
    namespace fs = std::filesystem;
    if (source.empty() || vault.empty() ||
        !is_valid_manifest_component(key.os_build, true, true) ||
        !is_valid_manifest_component(key.binary_id, false, false) ||
        !is_valid_manifest_component(key.fingerprint, false, true)) {
        return SnapshotResult::io_error;
    }
    std::error_code src_ec;
    if (!fs::is_directory(source, src_ec))
        return SnapshotResult::io_error;
    std::error_code mk_ec;
    fs::create_directories(vault, mk_ec);
    if (mk_ec)
        return SnapshotResult::io_error;

    const fs::path dst_os = vault / key.os_build;
    if (const auto existing = read_snapshot_manifest(dst_os)) {
        if (existing->generation >= key.generation)
            return SnapshotResult::superseded;
    }

    const fs::path stage_dir = create_unique_staging_dir(vault, ".snapshot_stage_" + key.os_build);
    if (stage_dir.empty())
        return SnapshotResult::io_error;
    std::error_code rm_ec;
    size_t copied_files = 0;
    if (!copy_tree_verified(source, stage_dir, /*skip_dotfiles=*/true, &copied_files) || copied_files == 0 ||
        !write_snapshot_manifest(stage_dir, key)) {
        fs::remove_all(stage_dir, rm_ec);
        return SnapshotResult::io_error;
    }

    if (const auto existing = read_snapshot_manifest(dst_os)) {
        if (existing->generation >= key.generation) {
            fs::remove_all(stage_dir, rm_ec);
            return SnapshotResult::superseded;
        }
    }

    fs::path swapped_old;
    if (!atomic_swap_dir_into_place(stage_dir, dst_os, &swapped_old)) {
        fs::remove_all(stage_dir, rm_ec);
        return SnapshotResult::io_error;
    }
    if (!swapped_old.empty()) {
        if (const auto prev = read_snapshot_manifest(swapped_old)) {
            if (prev->generation >= key.generation) {
                // Concurrent newer-or-equal writer won the slot: swap back immediately to avoid regressing dst_os.
                fs::path restored;
                if (atomic_swap_dir_into_place(swapped_old, dst_os, &restored)) {
                    fs::remove_all(restored.empty() ? swapped_old : restored, rm_ec);
                    return SnapshotResult::superseded;
                }
            }
        }
        fs::remove_all(swapped_old, rm_ec);
    }
    return SnapshotResult::published;
}

bool snapshot_e5_cache_to_vault(const std::filesystem::path &os_dir, const std::filesystem::path &vault_os,
                                size_t max_e5_entries) {
    namespace fs = std::filesystem;
    std::error_code os_ec;
    if (os_dir.empty() || vault_os.empty() || !fs::is_directory(os_dir, os_ec))
        return false;
    sanitize_e5_bundle_cache(os_dir, /*reset_if_no_e5=*/false, /*min_coherent_entries=*/0, max_e5_entries);
    const E5CacheCounts live_counts = count_e5_cache_entries(os_dir);
    if (!is_coherent_warm_cache(live_counts, 1))
        return false;
    const fs::path vault_parent = vault_os.parent_path().empty() ? fs::path(".") : vault_os.parent_path();
    std::error_code mk_ec;
    fs::create_directories(vault_parent, mk_ec);
    if (mk_ec)
        return false;

    // Reap orphaned .vault_snap_*.staging / .vault_tmp_*.staging directories left by killed/aborted snapshots.
    {
        const auto now_ft = fs::file_time_type::clock::now();
        const pid_t self_pid = ::getpid();
        std::error_code reap_ec;
        for (fs::directory_iterator it(vault_parent, reap_ec), end; !reap_ec && it != end; it.increment(reap_ec)) {
            const std::string name = it->path().filename().string();
            const bool is_vault_staging =
                (starts_with(name, ".vault_snap_") || starts_with(name, ".vault_tmp_")) &&
                has_nonempty_stem_ext(name, ".staging");
            if (!is_vault_staging)
                continue;
            bool stale = false;
            const std::string_view stem(name.data(), name.size() - 8); // strip ".staging"
            const size_t u3 = stem.rfind('_');
            const size_t u2 = (u3 != std::string_view::npos && u3 > 0) ? stem.rfind('_', u3 - 1) : std::string_view::npos;
            const size_t u1 = (u2 != std::string_view::npos && u2 > 0) ? stem.rfind('_', u2 - 1) : std::string_view::npos;
            if (u1 != std::string_view::npos && u2 != std::string_view::npos && u2 > u1 + 1) {
                const std::string_view pid_sv = stem.substr(u1 + 1, u2 - u1 - 1);
                char pid_buf[24];
                if (pid_sv.size() < sizeof(pid_buf)) {
                    std::memcpy(pid_buf, pid_sv.data(), pid_sv.size());
                    pid_buf[pid_sv.size()] = '\0';
                    char *endp = nullptr;
                    const long parsed = std::strtol(pid_buf, &endp, 10);
                    if (endp == pid_buf + pid_sv.size() && parsed > 0 && static_cast<pid_t>(parsed) != self_pid) {
                        if (::kill(static_cast<pid_t>(parsed), 0) != 0 && errno == ESRCH)
                            stale = true;
                    }
                }
            }
            if (!stale) {
                std::error_code mt_ec;
                const auto mtime = fs::last_write_time(it->path(), mt_ec);
                if (!mt_ec && (now_ft - mtime) >= std::chrono::seconds(600))
                    stale = true;
            }
            if (stale) {
                std::error_code rm_stale_ec;
                fs::remove_all(it->path(), rm_stale_ec);
            }
        }
    }

    const fs::path stage_os = create_unique_staging_dir(vault_parent, ".vault_snap_" + vault_os.filename().string());
    if (stage_os.empty())
        return false;
    std::error_code rm_ec;

    size_t staged_entries = 0;
    std::error_code it_ec;
    for (fs::directory_iterator it(os_dir, it_ec), end; !it_ec && it != end; it.increment(it_ec)) {
        std::error_code dir_ec;
        if (!it->is_directory(dir_ec))
            continue;
        const std::string hname = it->path().filename().string();
        if (starts_with(hname, ".") || is_compiler_tmp_bundle_name(hname))
            continue;
        bool staged_bundle = false;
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
            const fs::path stage_sub = stage_os / hname / sname;
            std::error_code smk_ec;
            fs::create_directories(stage_sub, smk_ec);
            if (smk_ec || !copy_tree_verified(sub_it->path(), stage_sub, /*skip_dotfiles=*/false, nullptr)) {
                fs::remove_all(stage_os, rm_ec);
                return false;
            }
            staged_bundle = true;
        }
        if (staged_bundle) {
            copy_path_mtime(it->path(), stage_os / hname);
            ++staged_entries;
            continue;
        }
        if (!saw_bundle) {
            const std::string target = read_trimmed_milhash_target(it->path() / "model.milhash");
            if (!target.empty()) {
                const fs::path stage_hash = stage_os / hname;
                std::error_code smk_ec;
                fs::create_directories(stage_hash, smk_ec);
                if (smk_ec || !copy_tree_verified(it->path(), stage_hash, /*skip_dotfiles=*/false, nullptr)) {
                    fs::remove_all(stage_os, rm_ec);
                    return false;
                }
                ++staged_entries;
            }
        }
    }
    if (staged_entries == 0) {
        fs::remove_all(stage_os, rm_ec);
        return false;
    }
    if (!atomic_swap_dir_into_place(stage_os, vault_os)) {
        fs::remove_all(stage_os, rm_ec);
        return false;
    }
    return true;
}

std::string stage_cache_fingerprint(const std::vector<std::filesystem::path> &stage_paths,
                                           std::string_view os_build, std::string_view function_name,
                                           std::string_view binary_uuid) {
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

void prune_sibling_cache_files(const std::filesystem::path &parent, std::string_view keep_name,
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

std::filesystem::path warm_stamp_path(const std::filesystem::path &caches_dir, std::string_view fingerprint) {
    if (caches_dir.empty())
        return {};
    char hex[32];
    std::snprintf(hex, sizeof(hex), "%016llx", static_cast<unsigned long long>(fnv1a_64(fingerprint)));
    return caches_dir / (std::string("ane-dictate-e5rt-warm-") + hex + ".stamp");
}

bool has_warm_stamp(const std::filesystem::path &stamp_path, std::string_view fingerprint) noexcept {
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

void write_warm_stamp(const std::filesystem::path &stamp_path, std::string_view fingerprint,
                             size_t max_stamps) {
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

std::filesystem::path plan_cache_path(const std::filesystem::path &caches_dir, std::string_view fingerprint,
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

std::optional<CoreMLPlanStats> read_cached_plan_stats(const std::filesystem::path &cache_file,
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

void write_cached_plan_stats(const std::filesystem::path &cache_file, std::string_view fingerprint,
                                    const CoreMLPlanStats &stats,
                                    size_t max_caches) {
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

uint64_t required_cold_e5_storage_bytes(const std::vector<std::filesystem::path> &stage_paths) noexcept {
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

void verify_cold_e5_storage_or_throw(const std::vector<std::filesystem::path> &stage_paths, size_t compiled_e5,
                                       uint64_t avail_bytes) {
    const size_t required = stage_paths.size();
    const bool warm = (required == 0) || (compiled_e5 >= required);
    const uint64_t required_bytes = required_cold_e5_storage_bytes(stage_paths);
    const Action action = decide(Observation{
        compiled_e5,
        required,
        avail_bytes,
        required_bytes,
        /*stamp_matches=*/warm,
        /*coherent=*/warm,
        /*verified_vault=*/false,
        /*already_retried=*/false,
    });
    if (warm || action != Action::refuse)
        return;
    const uint64_t avail_mb = avail_bytes >> 20;
    const uint64_t req_mb = (required_bytes + (1ULL << 20) - 1ULL) >> 20;
    throw std::runtime_error(
        "cohere-coreml: Not enough free iPhone storage to prepare the Neural Engine voice model (" +
        std::to_string(avail_mb) + " MB immediately free; " + std::to_string(req_mb) +
        " MB needed after iOS cleared its cache). Free ~1 GB in iOS Settings > General > iPhone Storage, then tap "
        "Retry.");
}

bool snapshot_e5_cache_to_vault_if_stamped(const std::filesystem::path &os_dir,
                                           const std::filesystem::path &vault_root, std::string_view os_ver,
                                           const std::filesystem::path &expected_stamp_file,
                                           std::string_view expected_stamp_fp,
                                           size_t max_e5_entries) {
    if (os_dir.empty() || vault_root.empty() || os_ver.empty())
        return false;
    if (!expected_stamp_file.empty() && !has_warm_stamp(expected_stamp_file, expected_stamp_fp))
        return false;
    if (!snapshot_e5_cache_to_vault(os_dir, vault_root / std::string(os_ver), max_e5_entries))
        return false;
    if (!expected_stamp_file.empty() && !has_warm_stamp(expected_stamp_file, expected_stamp_fp))
        return false;
    return true;
}

bool has_any_e5_cache_or_vault_artifacts(const std::filesystem::path &os_dir,
                                                const std::filesystem::path &vault_root,
                                                std::string_view os_ver) {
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

size_t purge_e5_cache_vault_and_stamps(const std::filesystem::path &os_dir,
                                              const std::filesystem::path &vault_root,
                                              std::string_view os_ver) {
    namespace fs = std::filesystem;
    size_t removed = 0;
    std::error_code ec;
    if (!os_dir.empty() && fs::is_directory(os_dir, ec)) {
        for (fs::directory_iterator child_it(os_dir, ec), child_end; !ec && child_it != child_end;
             child_it.increment(ec)) {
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

std::string vault_dir_name_for_bundle(std::string_view bundle_id, bool is_appex) {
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
