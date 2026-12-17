#include "asr/bundle_manifest.hpp"
#include "core/json.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace dictate {
namespace {
namespace fs = std::filesystem;

constexpr bool is_cohere_family_tag(std::string_view fam) noexcept {
    return fam == "cohere" || fam == "cohere_asr_v2";
}
static_assert(is_cohere_family_tag("cohere") && is_cohere_family_tag("cohere_asr_v2") &&
              !is_cohere_family_tag("whisper"));

bool has_compiled_mlmodelc_payload(const fs::path &mlmodelc_dir) {
    std::error_code ec;
    if (!fs::is_directory(mlmodelc_dir, ec))
        return false;
    return fs::is_regular_file(mlmodelc_dir / "model.mil", ec) ||
           fs::is_regular_file(mlmodelc_dir / "coremldata.bin", ec);
}

struct StageScan {
    size_t contiguous = 0;
    bool has_gap_or_orphan = false;
};

StageScan scan_stages_suffix(const fs::path &dir, const std::string &suffix) {
    StageScan res{};
    bool ended = false;
    for (size_t s = 0; s < 32; ++s) {
        const fs::path stage_dir = dir / ("encoder_s" + std::to_string(s) + suffix);
        std::error_code ec;
        const bool exists = fs::exists(stage_dir, ec);
        const bool valid = exists && has_compiled_mlmodelc_payload(stage_dir);
        if (exists && !valid) {
            res.has_gap_or_orphan = true;
        }
        if (!ended) {
            if (valid) {
                ++res.contiguous;
            } else {
                ended = true;
            }
        } else if (exists) {
            res.has_gap_or_orphan = true;
        }
    }
    return res;
}

StageScan scan_stages(const fs::path &dir, int cap) {
    return scan_stages_suffix(dir, "_t" + std::to_string(cap) + ".mlmodelc");
}

StageScan scan_multifunc_stages(const fs::path &dir) { return scan_stages_suffix(dir, ".mlmodelc"); }

struct ManifestHint {
    bool present = false;
    std::optional<size_t> stages;
};

// Reads top-level 'model_family', 'precision', and 'stages' from bundle_manifest.json via JsonReader; returns
// std::nullopt on malformed JSON, unsupported model_family, or retired/unknown precision so invalid manifests never
// silently masquerade as valid bundles.
std::optional<ManifestHint> read_manifest_hint(std::string_view json_text) {
    ManifestHint hint{};
    try {
        JsonReader jr(json_text, "bundle_manifest.json");
        jr.for_each_member([&](std::string_view key) {
            if (key == "stages") {
                const uint64_t st = jr.read_u64();
                if (st > std::numeric_limits<size_t>::max())
                    throw std::runtime_error("stages overflow");
                hint.stages = static_cast<size_t>(st);
            } else if (key == "model_family") {
                if (!is_cohere_family_tag(jr.read_string()))
                    throw std::runtime_error("unsupported model_family");
                hint.present = true;
            } else if (key == "precision") {
                if (!parse_precision(jr.read_string()).has_value())
                    throw std::runtime_error("unsupported precision");
            } else {
                jr.skip_value(1);
            }
        });
        jr.expect_eof();
    } catch (...) {
        return std::nullopt;
    }
    return hint;
}

fs::path find_file_in_bundle_or_parent(const fs::path &bundle_dir, const fs::path &root_dir,
                                       std::initializer_list<const char *> names) {
    std::error_code ec;
    for (const char *name : names) {
        if (fs::is_regular_file(bundle_dir / name, ec))
            return bundle_dir / name;
        if (root_dir != bundle_dir && fs::is_regular_file(root_dir / name, ec))
            return root_dir / name;
    }
    return {};
}

std::optional<BundleInfo> inspect_single_dir(const fs::path &bundle_dir, const fs::path &root_dir) {
    std::error_code ec;
    if (!fs::is_directory(bundle_dir, ec))
        return std::nullopt;

    bool manifest_present = false;
    std::optional<size_t> manifest_stages;
    const fs::path manifest_path = bundle_dir / "bundle_manifest.json";
    if (fs::is_regular_file(manifest_path, ec)) {
        std::ifstream f(manifest_path);
        if (!f)
            return std::nullopt;
        const std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        const auto hint = read_manifest_hint(text);
        if (!hint.has_value())
            return std::nullopt;
        manifest_present = hint->present;
        manifest_stages = hint->stages;
    }

    const fs::path cohere_vocab = find_file_in_bundle_or_parent(bundle_dir, root_dir, {"cohere_vocab.json"});
    const fs::path head =
        find_file_in_bundle_or_parent(bundle_dir, root_dir, {"cpu_head.safetensors", "model.safetensors"});

    const StageScan scan_112 = scan_stages(bundle_dir, 112);
    const StageScan scan_32 = scan_stages(bundle_dir, 32);
    const StageScan scan_mf = scan_multifunc_stages(bundle_dir);
    const bool has_single_112 = has_compiled_mlmodelc_payload(bundle_dir / "encoder_t112.mlmodelc");
    const bool has_single_32 = has_compiled_mlmodelc_payload(bundle_dir / "encoder_t32.mlmodelc");
    const bool has_single_mf = has_compiled_mlmodelc_payload(bundle_dir / "encoder.mlmodelc");

    if (head.empty() || cohere_vocab.empty())
        return std::nullopt;

    BundleInfo info{};
    info.family = ModelFamily::cohere;
    info.bundle_dir = bundle_dir.string();
    info.head_path = head.string();
    info.vocab_path = cohere_vocab.string();
    info.from_manifest = manifest_present;

    const auto make_single_stage = [&]() -> std::optional<BundleInfo> {
        if (has_single_112) {
            info.layout = has_single_32 ? EncoderLayout::dual_bucket : EncoderLayout::single_bucket;
            info.stage_count = 1;
            info.has_t112_bucket = true;
            info.has_t32_bucket = has_single_32;
            return info;
        }
        if (has_single_mf) {
            info.layout = EncoderLayout::dual_bucket;
            info.stage_count = 1;
            info.has_t112_bucket = true;
            info.has_t32_bucket = true;
            return info;
        }
        return std::nullopt;
    };
    const auto make_staged_chain = [&](size_t stages) -> std::optional<BundleInfo> {
        if (!scan_112.has_gap_or_orphan && scan_112.contiguous == stages) {
            info.layout = EncoderLayout::staged_chain;
            info.stage_count = stages;
            info.has_t112_bucket = true;
            info.has_t32_bucket = (!scan_32.has_gap_or_orphan && scan_32.contiguous == stages);
            return info;
        }
        if (!scan_mf.has_gap_or_orphan && scan_mf.contiguous == stages) {
            info.layout = EncoderLayout::staged_chain;
            info.stage_count = stages;
            info.has_t112_bucket = true;
            info.has_t32_bucket = true;
            return info;
        }
        return std::nullopt;
    };

    if (manifest_stages.has_value()) {
        if (*manifest_stages == 0)
            return std::nullopt;
        return *manifest_stages == 1 ? make_single_stage() : make_staged_chain(*manifest_stages);
    }
    if (scan_112.has_gap_or_orphan || scan_112.contiguous == 1)
        return std::nullopt; // gap/orphan or partial multi-stage bundle (s0 alone without s1)
    if (scan_112.contiguous >= 2)
        return make_staged_chain(scan_112.contiguous);
    if (scan_mf.has_gap_or_orphan || scan_mf.contiguous == 1)
        return std::nullopt; // gap/orphan or partial MultiFunction multi-stage bundle (s0 alone without s1)
    if (scan_mf.contiguous >= 2)
        return make_staged_chain(scan_mf.contiguous);
    return make_single_stage();
}

class ManifestJsonParser {
    JsonReader jr_;

    static void mark_unique_key(bool &seen, const std::string &desc) {
        if (seen)
            throw std::runtime_error("bundle_manifest.json: duplicate " + desc);
        seen = true;
    }

    std::vector<int> parse_int_array() {
        std::vector<int> out;
        jr_.for_each_element(
            [&] {
                const uint64_t val = jr_.read_u64();
                if (val == 0 || val > 65536ULL)
                    throw std::runtime_error("bundle_manifest.json: invalid bucket capacity");
                out.push_back(int(val));
            },
            "at start of buckets array", "in buckets array");
        return out;
    }

    ManifestFileEntry parse_file_entry(std::string rel_path) {
        if (!is_safe_manifest_rel_path(rel_path))
            throw std::runtime_error("bundle_manifest.json: unsafe file path '" + rel_path + "'");
        bool has_bytes = false;
        bool has_sha = false;
        ManifestFileEntry entry{};
        entry.rel_path = std::move(rel_path);
        jr_.for_each_member(
            [&](std::string_view field) {
                if (field == "bytes") {
                    mark_unique_key(has_bytes, "'bytes' for " + entry.rel_path);
                    entry.bytes = jr_.read_u64();
                } else if (field == "sha256") {
                    mark_unique_key(has_sha, "'sha256' for " + entry.rel_path);
                    entry.sha256 = jr_.read_string();
                } else {
                    jr_.skip_value(1);
                }
            },
            "at start of file entry", "after file entry key", "in file entry");
        if (!has_bytes || entry.bytes == 0)
            throw std::runtime_error("bundle_manifest.json: missing or zero 'bytes' for " + entry.rel_path);
        if (!has_sha || !is_valid_sha256_hex(entry.sha256))
            throw std::runtime_error("bundle_manifest.json: invalid 'sha256' for " + entry.rel_path);
        return entry;
    }

    std::vector<ManifestFileEntry> parse_files_object() {
        std::vector<ManifestFileEntry> out;
        jr_.for_each_member(
            [&](std::string rel_path) { out.push_back(parse_file_entry(std::move(rel_path))); },
            "at start of 'files' object", "after file path key", "in 'files' object");
        return out;
    }

  public:
    explicit ManifestJsonParser(std::string_view src) noexcept : jr_(src, "bundle_manifest.json") {}

    BundleManifest parse_root() {
        BundleManifest manifest{};
        bool has_schema = false;
        bool has_family = false;
        bool has_precision = false;
        bool has_stages = false;
        bool has_head = false;
        bool has_vocab = false;
        bool has_files = false;

        jr_.for_each_member(
            [&](std::string_view key) {
                if (key == "schema_version") {
                    mark_unique_key(has_schema, "'schema_version' key");
                    const uint64_t ver = jr_.read_u64();
                    if (ver != 1ULL)
                        throw std::runtime_error("bundle_manifest.json: unsupported schema_version " +
                                                 std::to_string(ver));
                    manifest.schema_version = uint32_t(ver);
                } else if (key == "model_family") {
                    mark_unique_key(has_family, "'model_family' key");
                    const std::string fam = jr_.read_string();
                    if (!is_cohere_family_tag(fam))
                        throw std::runtime_error("bundle_manifest.json: unsupported model_family '" + fam + "'");
                    manifest.family = ModelFamily::cohere;
                } else if (key == "model_type") {
                    manifest.model_type = jr_.read_string();
                } else if (key == "precision") {
                    mark_unique_key(has_precision, "'precision' key");
                    const std::string prec = jr_.read_string();
                    const auto parsed_prec = parse_precision(prec);
                    if (!parsed_prec)
                        throw std::runtime_error("bundle_manifest.json: unknown precision '" + prec + "'");
                    manifest.precision = *parsed_prec;
                } else if (key == "encoder_layout") {
                    manifest.encoder_layout = jr_.read_string();
                } else if (key == "stages") {
                    mark_unique_key(has_stages, "'stages' key");
                    const uint64_t st = jr_.read_u64();
                    if (st == 0 || st > 32ULL)
                        throw std::runtime_error("bundle_manifest.json: stages out of range [1, 32]");
                    manifest.stages = size_t(st);
                } else if (key == "buckets") {
                    manifest.buckets = parse_int_array();
                } else if (key == "head_file") {
                    mark_unique_key(has_head, "'head_file' key");
                    manifest.head_file = jr_.read_string();
                } else if (key == "vocab_file") {
                    mark_unique_key(has_vocab, "'vocab_file' key");
                    manifest.vocab_file = jr_.read_string();
                } else if (key == "files") {
                    mark_unique_key(has_files, "'files' key");
                    manifest.files = parse_files_object();
                } else {
                    jr_.skip_value(1);
                }
            },
            "at start of bundle_manifest.json", "after top-level key", "at top level of bundle_manifest.json");
        jr_.expect_eof();
        if (!has_schema)
            throw std::runtime_error("bundle_manifest.json: missing 'schema_version'");
        if (!has_family)
            throw std::runtime_error("bundle_manifest.json: missing 'model_family'");
        if (!has_precision)
            throw std::runtime_error("bundle_manifest.json: missing 'precision'");
        if (!has_files || manifest.files.empty())
            throw std::runtime_error("bundle_manifest.json: missing or empty 'files' table");

        std::sort(manifest.files.begin(), manifest.files.end(),
                  [](const ManifestFileEntry &a, const ManifestFileEntry &b) { return a.rel_path < b.rel_path; });
        for (size_t idx = 1; idx < manifest.files.size(); ++idx) {
            if (manifest.files[idx].rel_path == manifest.files[idx - 1].rel_path) {
                throw std::runtime_error("bundle_manifest.json: duplicate file entry '" +
                                         manifest.files[idx].rel_path + "'");
            }
        }

        const auto has_file = [&](std::string_view rel) {
            const auto it = std::lower_bound(
                manifest.files.begin(), manifest.files.end(), rel,
                [](const ManifestFileEntry &entry, std::string_view target) { return entry.rel_path < target; });
            return it != manifest.files.end() && it->rel_path == rel;
        };

        const auto has_encoder_payload = [&](const std::string &prefix) {
            return has_file(prefix + "model.mil") || has_file(prefix + "coremldata.bin");
        };
        if (manifest.head_file.empty() || !has_file(manifest.head_file))
            throw std::runtime_error("bundle_manifest.json: missing Cohere head_file in 'files'");
        if (manifest.vocab_file.empty() || !has_file(manifest.vocab_file))
            throw std::runtime_error("bundle_manifest.json: missing Cohere vocab_file in 'files'");
        if (manifest.stages >= 2) {
            for (size_t s = 0; s < manifest.stages; ++s) {
                const std::string p_t112 = "encoder_s" + std::to_string(s) + "_t112.mlmodelc/";
                const std::string p_mf = "encoder_s" + std::to_string(s) + ".mlmodelc/";
                if (!has_encoder_payload(p_t112) && !has_encoder_payload(p_mf)) {
                    throw std::runtime_error("bundle_manifest.json: missing staged encoder payload for stage " +
                                             std::to_string(s));
                }
            }
        } else if (!has_encoder_payload("encoder_t112.mlmodelc/") && !has_encoder_payload("encoder.mlmodelc/")) {
            throw std::runtime_error("bundle_manifest.json: missing single-stage encoder_t112.mlmodelc payload");
        }

        return manifest;
    }
};

} // namespace

BundleManifest parse_bundle_manifest(std::string_view json_text) {
    ManifestJsonParser parser(json_text);
    return parser.parse_root();
}

std::optional<BundleInfo> inspect_coreml_bundle(const std::string &directory, std::optional<Precision> precision,
                                                bool allow_nested_children) {
    if (directory.empty())
        return std::nullopt;
    const fs::path root(directory);
    std::vector<std::pair<fs::path, fs::path>> candidates;
    if (precision.has_value()) {
        candidates.emplace_back(root / coreml_subdir_name(*precision), root);
    }
    candidates.emplace_back(root, root);

    if (allow_nested_children) {
        std::error_code ec;
        std::vector<fs::path> children;
        if (fs::is_directory(root, ec)) {
            for (const auto &entry : fs::directory_iterator(root, ec)) {
                if (!entry.is_directory(ec))
                    continue;
                const std::string name = entry.path().filename().string();
                if (starts_with(name, "coreml_") || starts_with(name, "."))
                    continue;
                children.push_back(entry.path());
            }
        }
        std::sort(children.begin(), children.end());
        for (const auto &child : children) {
            if (precision.has_value())
                candidates.emplace_back(child / coreml_subdir_name(*precision), child);
            candidates.emplace_back(child, child);
        }
    }

    for (const auto &[cand, parent_root] : candidates) {
        if (auto info = inspect_single_dir(cand, parent_root))
            return info;
    }
    return std::nullopt;
}

bool has_valid_coreml_bundle(const std::string &root_dir, Precision precision) {
    if (root_dir.empty())
        return false;
    const fs::path root(root_dir);
    const fs::path sub = root / coreml_subdir_name(precision);
    return inspect_single_dir(sub, root).has_value();
}

std::vector<std::string> stale_ios_bundle_entries(const std::string &bundle_dir) {
    std::error_code ec;
    const fs::path dir(bundle_dir);
    if (!fs::is_directory(dir, ec))
        return {};

    const fs::path parent = dir.parent_path();
    const auto info = inspect_single_dir(dir, parent.empty() ? dir : parent);
    if (!info.has_value())
        return {}; // never delete entries from an incomplete or invalid bundle

    const bool single_mf_active =
        info->stage_count == 1 && !has_compiled_mlmodelc_payload(dir / "encoder_t112.mlmodelc") &&
        has_compiled_mlmodelc_payload(dir / "encoder.mlmodelc");
    std::vector<std::string> candidates;
    if (!single_mf_active)
        candidates.push_back("encoder.mlmodelc");
    candidates.push_back("encoder_t32.mlmodelc");
    candidates.push_back("tokenizer.vocab");
    if (info->layout == EncoderLayout::staged_chain) {
        candidates.push_back("encoder_t112.mlmodelc");
        for (size_t s = 0; s < 32; ++s) {
            candidates.push_back("encoder_s" + std::to_string(s) + "_t32.mlmodelc");
            if (s >= info->stage_count)
                candidates.push_back("encoder_s" + std::to_string(s) + "_t112.mlmodelc");
        }
    } else {
        for (size_t s = 0; s < 32; ++s) {
            candidates.push_back("encoder_s" + std::to_string(s) + "_t32.mlmodelc");
            candidates.push_back("encoder_s" + std::to_string(s) + "_t112.mlmodelc");
        }
    }

    std::vector<std::string> existing;
    for (const auto &name : candidates) {
        if (fs::exists(dir / name, ec))
            existing.push_back(name);
    }
    return existing;
}

} // namespace dictate
