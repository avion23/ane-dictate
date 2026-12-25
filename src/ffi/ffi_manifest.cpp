#include "ffi/ffi_internal.hpp"

#include "asr/bundle_manifest.hpp"
#include "core/types.hpp"

#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <string_view>

namespace {
using namespace dictate;
using namespace dictate::ffi_detail;
namespace fs = std::filesystem;

void populate_parsed_manifest(dictate_bundle_manifest_c &out, const BundleManifest &parsed) {
    uint64_t total = 0;
    for (const auto &entry : parsed.files) {
        if (entry.bytes > std::numeric_limits<uint64_t>::max() - total)
            throw std::runtime_error("bundle_manifest.json: total bundle byte size overflows uint64");
        total += entry.bytes;
    }

    int *buckets = nullptr;
    if (!parsed.buckets.empty()) {
        buckets = static_cast<int *>(std::malloc(parsed.buckets.size() * sizeof(int)));
        if (!buckets)
            throw std::bad_alloc();
        std::memcpy(buckets, parsed.buckets.data(), parsed.buckets.size() * sizeof(int));
    }

    dictate_manifest_file_c *files = nullptr;
    size_t built_files = 0;
    try {
        if (!parsed.files.empty()) {
            files = static_cast<dictate_manifest_file_c *>(
                std::calloc(parsed.files.size(), sizeof(dictate_manifest_file_c)));
            if (!files)
                throw std::bad_alloc();
            for (; built_files < parsed.files.size(); ++built_files) {
                const auto &src = parsed.files[built_files];
                files[built_files].rel_path = dup_cstr(src.rel_path);
                files[built_files].bytes = src.bytes;
                write_str(files[built_files].sha256, sizeof(files[built_files].sha256), src.sha256);
            }
        }
    } catch (...) {
        std::free(buckets);
        if (files) {
            for (size_t i = 0; i < built_files; ++i)
                std::free(files[i].rel_path);
            std::free(files);
        }
        throw;
    }

    out.has_parsed_manifest = true;
    out.schema_version = parsed.schema_version;
    write_str(out.model_family, sizeof(out.model_family), model_family_name(parsed.family));
    write_str(out.model_type, sizeof(out.model_type), parsed.model_type);
    out.precision = to_c_precision(parsed.precision);
    write_str(out.precision_name, sizeof(out.precision_name), precision_name(parsed.precision));
    write_str(out.encoder_layout, sizeof(out.encoder_layout), parsed.encoder_layout);
    out.stages = parsed.stages;
    out.buckets = buckets;
    out.bucket_count = parsed.buckets.size();
    write_str(out.head_file, sizeof(out.head_file), parsed.head_file);
    write_str(out.vocab_file, sizeof(out.vocab_file), parsed.vocab_file);
    out.files = files;
    out.file_count = parsed.files.size();
    out.total_bytes = total;
}


enum class ManifestLoadStatus : uint8_t {
    ok,
    retired_precision,
    unsafe_path,
    invalid,
};

// Populates full file/SHA-256 metadata when bundle_manifest.json exists; returns ManifestLoadStatus::ok when absent
// or valid, retired_precision for legacy q8 manifests, unsafe_path on traversal, and invalid when unreadable/malformed.
ManifestLoadStatus try_populate_manifest_json(const fs::path &bundle_dir, dictate_bundle_manifest_c &out, char *err_buf,
                                              size_t err_cap) {
    constexpr uintmax_t kMaxManifestBytes = 4u * 1024u * 1024u;
    std::error_code ec;
    const fs::path manifest_path = bundle_dir / "bundle_manifest.json";
    if (!fs::exists(manifest_path, ec)) {
        if (ec) {
            write_str(err_buf, err_cap, "cannot stat bundle_manifest.json: " + ec.message());
            return ManifestLoadStatus::invalid;
        }
        return ManifestLoadStatus::ok;
    }
    if (!fs::is_regular_file(manifest_path, ec) || ec) {
        write_str(err_buf, err_cap, "bundle_manifest.json is not a regular file");
        return ManifestLoadStatus::invalid;
    }
    const uintmax_t file_size = fs::file_size(manifest_path, ec);
    if (ec || file_size > kMaxManifestBytes) {
        write_str(err_buf, err_cap,
                  ec ? ("cannot read bundle_manifest.json size: " + ec.message())
                     : "bundle_manifest.json exceeds 4 MiB limit");
        return ManifestLoadStatus::invalid;
    }
    std::ifstream f(manifest_path, std::ios::binary);
    if (!f) {
        write_str(err_buf, err_cap, "cannot open bundle_manifest.json");
        return ManifestLoadStatus::invalid;
    }
    std::string json_text(static_cast<size_t>(file_size), '\0');
    if (file_size > 0 && !f.read(json_text.data(), static_cast<std::streamsize>(file_size))) {
        write_str(err_buf, err_cap, "failed reading bundle_manifest.json");
        return ManifestLoadStatus::invalid;
    }
    try {
        populate_parsed_manifest(out, parse_bundle_manifest(json_text));
    } catch (const ManifestParseError &e) {
        switch (e.kind()) {
        case ManifestErrorKind::unsafe_path:
            write_str(err_buf, err_cap, e.what());
            return ManifestLoadStatus::unsafe_path;
        // Lightweight pre-v1 manifests omit 'precision' or 'files' and still expose has_bundle_info.
        case ManifestErrorKind::missing_precision:
        case ManifestErrorKind::missing_files:
            return ManifestLoadStatus::ok;
        case ManifestErrorKind::retired_precision:
            write_str(err_buf, err_cap, e.what());
            return ManifestLoadStatus::retired_precision;
        case ManifestErrorKind::invalid:
            write_str(err_buf, err_cap, e.what());
            return ManifestLoadStatus::invalid;
        }
    } catch (const std::exception &e) {
        write_str(err_buf, err_cap, e.what());
        return ManifestLoadStatus::invalid;
    } catch (...) {
        write_str(err_buf, err_cap, "unknown error parsing bundle_manifest.json");
        return ManifestLoadStatus::invalid;
    }
    return ManifestLoadStatus::ok;
}

constexpr dictate_manifest_err_c to_manifest_err(ManifestLoadStatus status) noexcept {
    switch (status) {
    case ManifestLoadStatus::ok:
        return DICTATE_MANIFEST_OK;
    case ManifestLoadStatus::unsafe_path:
        return DICTATE_MANIFEST_ERR_UNSAFE_PATH;
    case ManifestLoadStatus::retired_precision:
    case ManifestLoadStatus::invalid:
        return DICTATE_MANIFEST_ERR_INVALID;
    }
}


} // namespace

namespace dictate::ffi_detail {
bool dir_contains_uncompiled_mlpackage(const std::string &directory, Precision precision) {
    std::error_code ec;
    const fs::path root(directory);
    const fs::path sub = root / coreml_subdir_name(precision);
    for (const fs::path &cand : {sub, root}) {
        if (!fs::is_directory(cand, ec))
            continue;
        if (fs::is_directory(cand / "encoder.mlpackage", ec) ||
            fs::is_directory(cand / "encoder_s0.mlpackage", ec) ||
            fs::is_directory(cand / "encoder_t112.mlpackage", ec) ||
            fs::is_directory(cand / "encoder_s0_t112.mlpackage", ec))
            return true;
    }
    return false;
}


} // namespace dictate::ffi_detail

extern "C" {

bool dictate_is_safe_manifest_rel_path(const char *rel_path) {
    try {
        return rel_path && is_safe_manifest_rel_path(std::string_view(rel_path));
    } catch (...) {
        return false;
    }
}

bool dictate_is_valid_sha256_hex(const char *hex) {
    try {
        return hex && is_valid_sha256_hex(std::string_view(hex));
    } catch (...) {
        return false;
    }
}

void dictate_bundle_manifest_free(dictate_bundle_manifest_c *manifest) {
    if (!manifest)
        return;
    std::free(manifest->buckets);
    if (manifest->files) {
        for (size_t i = 0; i < manifest->file_count; ++i)
            std::free(manifest->files[i].rel_path);
        std::free(manifest->files);
    }
    *manifest = {};
}

dictate_manifest_err_c dictate_parse_bundle_manifest(const char *json_utf8, size_t json_len,
                                                     dictate_bundle_manifest_c *out_manifest, char *err_buf,
                                                     size_t err_cap) {
    constexpr size_t kMaxManifestBytes = 4u * 1024u * 1024u;
    if (out_manifest)
        *out_manifest = {};
    if (!out_manifest || !json_utf8) {
        write_str(err_buf, err_cap, "Manifest JSON pointer and output struct must be non-null.");
        return DICTATE_MANIFEST_ERR_INVALID_ARG;
    }
    if (json_len > kMaxManifestBytes) {
        write_str(err_buf, err_cap, "bundle_manifest.json exceeds 4 MiB safety limit.");
        return DICTATE_MANIFEST_ERR_INVALID;
    }
    try {
        ManifestGuard guard;
        const BundleManifest parsed = parse_bundle_manifest(std::string_view(json_utf8, json_len));
        populate_parsed_manifest(*guard, parsed);
        *out_manifest = guard.release();
        return DICTATE_MANIFEST_OK;
    } catch (const ManifestParseError &e) {
        dictate_bundle_manifest_free(out_manifest);
        write_str(err_buf, err_cap, e.what());
        switch (e.kind()) {
        case ManifestErrorKind::unsafe_path:
            return DICTATE_MANIFEST_ERR_UNSAFE_PATH;
        case ManifestErrorKind::invalid:
        case ManifestErrorKind::missing_precision:
        case ManifestErrorKind::missing_files:
        case ManifestErrorKind::retired_precision:
            return DICTATE_MANIFEST_ERR_INVALID;
        }
    } catch (const std::exception &e) {
        dictate_bundle_manifest_free(out_manifest);
        write_str(err_buf, err_cap, e.what());
        return DICTATE_MANIFEST_ERR_INVALID;
    } catch (...) {
        dictate_bundle_manifest_free(out_manifest);
        write_str(err_buf, err_cap, "Unknown manifest parse error.");
        return DICTATE_MANIFEST_ERR_INVALID;
    }
}

dictate_manifest_err_c dictate_inspect_bundle_manifest(const char *dir_path, int precision_filter,
                                                       bool allow_nested_children,
                                                       dictate_bundle_manifest_c *out_manifest, char *err_buf,
                                                       size_t err_cap) {
    if (out_manifest)
        *out_manifest = {};
    if (!out_manifest || !dir_path || !*dir_path) {
        write_str(err_buf, err_cap, "Bundle directory path and output struct must be non-null.");
        return DICTATE_MANIFEST_ERR_INVALID_ARG;
    }
    std::optional<Precision> prec_opt;
    if (precision_filter == int(DICTATE_PRECISION_Q4)) {
        prec_opt = Precision::q4;
    } else if (precision_filter != -1) {
        write_str(err_buf, err_cap, "Invalid precision_filter; expected -1 or Q4 (0).");
        return DICTATE_MANIFEST_ERR_INVALID_ARG;
    }

    const int rc = ffi_try_code(err_buf, err_cap, DICTATE_MANIFEST_ERR_INVALID,
                                "Unknown error inspecting bundle manifest.", [&] {
        ManifestGuard guard;
        const auto inspected = inspect_coreml_bundle(dir_path, prec_opt, allow_nested_children);
        if (!inspected.has_value()) {
            const fs::path root(dir_path);
            for (const fs::path &candidate : {root, root / "coreml_q4"}) {
                std::error_code mf_ec;
                if (fs::exists(candidate / "bundle_manifest.json", mf_ec)) {
                    const ManifestLoadStatus status =
                        try_populate_manifest_json(candidate, *guard, err_buf, err_cap);
                    if (status == ManifestLoadStatus::retired_precision) {
                        // Retired q8 manifests report NOT_FOUND rather than INVALID for legacy compatibility.
                        if (err_buf && err_cap > 0)
                            err_buf[0] = '\0';
                        continue;
                    }
                    if (status != ManifestLoadStatus::ok)
                        return int(to_manifest_err(status));
                }
            }
            if (prec_opt.has_value() && dir_contains_uncompiled_mlpackage(dir_path, *prec_opt)) {
                write_str(err_buf, err_cap,
                          "Found uncompiled .mlpackage; compile .mlmodelc on macOS before deploying to iOS.");
            } else {
                write_str(err_buf, err_cap, std::string("No valid CoreML bundle found in ") + dir_path);
            }
            return int(DICTATE_MANIFEST_ERR_NOT_FOUND);
        }

        guard->has_bundle_info = true;
        write_str(guard->resolved_directory, sizeof(guard->resolved_directory), inspected->bundle_dir);
        write_str(guard->head_path, sizeof(guard->head_path), inspected->head_path);
        write_str(guard->vocab_path, sizeof(guard->vocab_path), inspected->vocab_path);
        write_str(guard->model_family, sizeof(guard->model_family), model_family_name(inspected->family));
        write_str(guard->layout_name, sizeof(guard->layout_name), encoder_layout_name(inspected->layout));
        guard->has_shared_encoder = inspected->has_shared_encoder;
        guard->has_t32_bucket = inspected->has_t32_bucket;
        guard->has_t112_bucket = inspected->has_t112_bucket;
        guard->stage_count = inspected->stage_count;
        guard->from_manifest = inspected->from_manifest;

        const ManifestLoadStatus manifest_status =
            try_populate_manifest_json(fs::path(inspected->bundle_dir), *guard, err_buf, err_cap);
        if (manifest_status != ManifestLoadStatus::ok)
            return int(to_manifest_err(manifest_status));

        *out_manifest = guard.release();
        return int(DICTATE_MANIFEST_OK);
    });
    if (rc != DICTATE_MANIFEST_OK)
        dictate_bundle_manifest_free(out_manifest);
    return static_cast<dictate_manifest_err_c>(rc);
}

void dictate_visit_stale_ios_entries(const char *bundle_dir, dictate_entry_visitor_fn visitor, void *ctx) {
    if (!bundle_dir || !*bundle_dir || !visitor)
        return;
    ffi_try_ignore([&] {
        for (const auto &entry : stale_ios_bundle_entries(bundle_dir))
            visitor(entry.c_str(), ctx);
    });
}


} // extern "C"
