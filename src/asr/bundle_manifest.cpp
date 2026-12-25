#include "asr/bundle_manifest.hpp"
#include "core/json.hpp"

#include <algorithm>
#include <fcntl.h>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>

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

constexpr StageScan summarize_stage_masks(uint32_t present_mask, uint32_t valid_mask) noexcept {
    StageScan res{};
    bool ended = false;
    for (size_t s = 0; s < 32; ++s) {
        const uint32_t bit = (uint32_t(1) << s);
        const bool exists = (present_mask & bit) != 0;
        const bool valid = (valid_mask & bit) != 0;
        if (exists && !valid)
            res.has_gap_or_orphan = true;
        if (!ended) {
            if (valid)
                ++res.contiguous;
            else
                ended = true;
        } else if (exists) {
            res.has_gap_or_orphan = true;
        }
    }
    return res;
}

static_assert(summarize_stage_masks(0b111u, 0b111u).contiguous == 3 &&
              !summarize_stage_masks(0b111u, 0b111u).has_gap_or_orphan);
static_assert(summarize_stage_masks(0b101u, 0b101u).contiguous == 1 &&
              summarize_stage_masks(0b101u, 0b101u).has_gap_or_orphan);
static_assert(summarize_stage_masks(0b111u, 0b011u).contiguous == 2 &&
              summarize_stage_masks(0b111u, 0b011u).has_gap_or_orphan);
static_assert(summarize_stage_masks(0b010u, 0b010u).contiguous == 0 &&
              summarize_stage_masks(0b010u, 0b010u).has_gap_or_orphan);

constexpr int parse_stage_index_under_32(std::string_view digits) noexcept {
    if (digits.empty() || digits.size() > 2)
        return -1;
    if (digits.size() == 2 && digits[0] == '0')
        return -1;
    int val = 0;
    for (char ch : digits) {
        if (ch < '0' || ch > '9')
            return -1;
        val = val * 10 + (ch - '0');
    }
    return val < 32 ? val : -1;
}

static_assert(parse_stage_index_under_32("0") == 0 && parse_stage_index_under_32("31") == 31 &&
              parse_stage_index_under_32("32") == -1 && parse_stage_index_under_32("01") == -1 &&
              parse_stage_index_under_32("") == -1);

struct SinglePassDirScan {
    StageScan scan_112{};
    StageScan scan_32{};
    StageScan scan_mf{};
    uint32_t present_112 = 0;
    uint32_t present_32 = 0;
    bool has_single_112 = false;
    bool has_single_32 = false;
    bool has_single_mf = false;
    bool exists_single_112 = false;
    bool exists_single_32 = false;
    bool exists_single_mf = false;
    bool exists_tokenizer_vocab = false;
    bool has_manifest_file = false;
    bool has_vocab_file = false;
    bool has_cpu_head_file = false;
    bool has_model_st_file = false;
};

std::optional<std::string> read_small_file(const fs::path &path, size_t max_bytes = 16ULL << 20) {
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0)
        return std::nullopt;
    struct stat st {};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0 ||
        static_cast<uint64_t>(st.st_size) > max_bytes) {
        ::close(fd);
        return std::nullopt;
    }
    const size_t total = static_cast<size_t>(st.st_size);
    std::string out(total, '\0');
    size_t got = 0;
    while (got < total) {
        const ssize_t n = ::read(fd, out.data() + got, total - got);
        if (n <= 0) {
            ::close(fd);
            return std::nullopt;
        }
        got += static_cast<size_t>(n);
    }
    ::close(fd);
    return out;
}

// Single getdirentries pass over bundle_dir: collapses 102 XNU sandboxed stat() probes per load/prewarm down to
// 1 readdir + payload checks solely on .mlmodelc entries that actually exist.
SinglePassDirScan scan_bundle_dir_once(const fs::path &dir) {
    SinglePassDirScan out{};
    uint32_t pres_112 = 0, val_112 = 0;
    uint32_t pres_32 = 0, val_32 = 0;
    uint32_t pres_mf = 0, val_mf = 0;
    std::error_code ec;
    for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        const fs::path &entry_path = it->path();
        const std::string fname = entry_path.filename().string();
        const std::string_view sv(fname);
        if (sv == "bundle_manifest.json") {
            std::error_code reg_ec;
            out.has_manifest_file = fs::is_regular_file(entry_path, reg_ec);
            continue;
        }
        if (sv == "cohere_vocab.json") {
            std::error_code reg_ec;
            out.has_vocab_file = fs::is_regular_file(entry_path, reg_ec);
            continue;
        }
        if (sv == "tokenizer.vocab") {
            out.exists_tokenizer_vocab = true;
            continue;
        }
        if (sv == "cpu_head.safetensors") {
            std::error_code reg_ec;
            out.has_cpu_head_file = fs::is_regular_file(entry_path, reg_ec);
            continue;
        }
        if (sv == "model.safetensors") {
            std::error_code reg_ec;
            out.has_model_st_file = fs::is_regular_file(entry_path, reg_ec);
            continue;
        }
        if (!ends_with(sv, ".mlmodelc"))
            continue;
        if (sv == "encoder_t112.mlmodelc") {
            out.exists_single_112 = true;
            out.has_single_112 = has_compiled_mlmodelc_payload(entry_path);
            continue;
        }
        if (sv == "encoder_t32.mlmodelc") {
            out.exists_single_32 = true;
            out.has_single_32 = has_compiled_mlmodelc_payload(entry_path);
            continue;
        }
        if (sv == "encoder.mlmodelc") {
            out.exists_single_mf = true;
            out.has_single_mf = has_compiled_mlmodelc_payload(entry_path);
            continue;
        }
        if (!starts_with(sv, "encoder_s"))
            continue;
        const std::string_view mid = sv.substr(9, sv.size() - 18); // between "encoder_s" and ".mlmodelc"
        uint32_t *pres_dst = nullptr;
        uint32_t *val_dst = nullptr;
        int stage_idx = -1;
        if (ends_with(mid, "_t112")) {
            stage_idx = parse_stage_index_under_32(mid.substr(0, mid.size() - 5));
            pres_dst = &pres_112;
            val_dst = &val_112;
        } else if (ends_with(mid, "_t32")) {
            stage_idx = parse_stage_index_under_32(mid.substr(0, mid.size() - 4));
            pres_dst = &pres_32;
            val_dst = &val_32;
        } else {
            stage_idx = parse_stage_index_under_32(mid);
            pres_dst = &pres_mf;
            val_dst = &val_mf;
        }
        if (stage_idx < 0)
            continue;
        const uint32_t bit = (uint32_t(1) << static_cast<uint32_t>(stage_idx));
        *pres_dst |= bit;
        if (has_compiled_mlmodelc_payload(entry_path))
            *val_dst |= bit;
    }
    out.present_112 = pres_112;
    out.present_32 = pres_32;
    out.scan_112 = summarize_stage_masks(pres_112, val_112);
    out.scan_32 = summarize_stage_masks(pres_32, val_32);
    out.scan_mf = summarize_stage_masks(pres_mf, val_mf);
    return out;
}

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

std::optional<BundleInfo> inspect_single_dir_with_scan(const fs::path &bundle_dir, const fs::path &root_dir,
                                                     const SinglePassDirScan &dir_scan) {
    std::error_code ec;
    bool manifest_present = false;
    std::optional<size_t> manifest_stages;
    if (dir_scan.has_manifest_file) {
        const auto text = read_small_file(bundle_dir / "bundle_manifest.json");
        if (!text.has_value())
            return std::nullopt;
        const auto hint = read_manifest_hint(*text);
        if (!hint.has_value())
            return std::nullopt;
        manifest_present = hint->present;
        manifest_stages = hint->stages;
    }

    fs::path cohere_vocab = dir_scan.has_vocab_file ? (bundle_dir / "cohere_vocab.json") : fs::path{};
    if (cohere_vocab.empty() && root_dir != bundle_dir)
        cohere_vocab = find_file_in_bundle_or_parent(root_dir, root_dir, {"cohere_vocab.json"});

    fs::path head;
    if (dir_scan.has_cpu_head_file) {
        head = bundle_dir / "cpu_head.safetensors";
    } else if (root_dir != bundle_dir && fs::is_regular_file(root_dir / "cpu_head.safetensors", ec)) {
        head = root_dir / "cpu_head.safetensors";
    } else if (dir_scan.has_model_st_file) {
        head = bundle_dir / "model.safetensors";
    } else if (root_dir != bundle_dir && fs::is_regular_file(root_dir / "model.safetensors", ec)) {
        head = root_dir / "model.safetensors";
    }

    const StageScan scan_112 = dir_scan.scan_112;
    const StageScan scan_32 = dir_scan.scan_32;
    const StageScan scan_mf = dir_scan.scan_mf;
    const bool has_single_112 = dir_scan.has_single_112;
    const bool has_single_32 = dir_scan.has_single_32;
    const bool has_single_mf = dir_scan.has_single_mf;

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
            info.is_multifunction = false;
            return info;
        }
        if (has_single_mf) {
            info.layout = EncoderLayout::dual_bucket;
            info.stage_count = 1;
            info.has_t112_bucket = true;
            info.has_t32_bucket = true;
            info.is_multifunction = true;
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
            info.is_multifunction = false;
            return info;
        }
        if (!scan_mf.has_gap_or_orphan && scan_mf.contiguous == stages) {
            info.layout = EncoderLayout::staged_chain;
            info.stage_count = stages;
            info.has_t112_bucket = true;
            info.has_t32_bucket = true;
            info.is_multifunction = true;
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

std::optional<BundleInfo> inspect_single_dir(const fs::path &bundle_dir, const fs::path &root_dir) {
    std::error_code ec;
    if (!fs::is_directory(bundle_dir, ec))
        return std::nullopt;
    return inspect_single_dir_with_scan(bundle_dir, root_dir, scan_bundle_dir_once(bundle_dir));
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
            throw ManifestParseError(ManifestErrorKind::unsafe_path,
                                     "bundle_manifest.json: unsafe file path '" + rel_path + "'");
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
                    if (!parsed_prec) {
                        const ManifestErrorKind kind =
                            (prec == "q8") ? ManifestErrorKind::retired_precision : ManifestErrorKind::invalid;
                        throw ManifestParseError(kind, "bundle_manifest.json: unknown precision '" + prec + "'");
                    }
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
            throw ManifestParseError(ManifestErrorKind::missing_precision,
                                     "bundle_manifest.json: missing 'precision'");
        if (!has_files || manifest.files.empty())
            throw ManifestParseError(ManifestErrorKind::missing_files,
                                     "bundle_manifest.json: missing or empty 'files' table");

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
    if (precision.has_value()) {
        if (auto info = inspect_single_dir(root / coreml_subdir_name(*precision), root))
            return info;
    }
    if (auto info = inspect_single_dir(root, root))
        return info;
    if (!allow_nested_children)
        return std::nullopt;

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
        if (precision.has_value()) {
            if (auto info = inspect_single_dir(child / coreml_subdir_name(*precision), child))
                return info;
        }
        if (auto info = inspect_single_dir(child, child))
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

    const SinglePassDirScan dir_scan = scan_bundle_dir_once(dir);
    const fs::path parent = dir.parent_path();
    const auto info = inspect_single_dir_with_scan(dir, parent.empty() ? dir : parent, dir_scan);
    if (!info.has_value())
        return {}; // never delete entries from an incomplete or invalid bundle

    const bool single_mf_active = info->stage_count == 1 && !dir_scan.has_single_112 && dir_scan.has_single_mf;
    std::vector<std::string> existing;
    if (!single_mf_active && dir_scan.exists_single_mf)
        existing.push_back("encoder.mlmodelc");
    if (dir_scan.exists_single_32)
        existing.push_back("encoder_t32.mlmodelc");
    if (dir_scan.exists_tokenizer_vocab)
        existing.push_back("tokenizer.vocab");
    if (info->layout == EncoderLayout::staged_chain) {
        if (dir_scan.exists_single_112)
            existing.push_back("encoder_t112.mlmodelc");
        for (size_t s = 0; s < 32; ++s) {
            const uint32_t bit = (uint32_t(1) << static_cast<uint32_t>(s));
            if ((dir_scan.present_32 & bit) != 0)
                existing.push_back("encoder_s" + std::to_string(s) + "_t32.mlmodelc");
            if (s >= info->stage_count && (dir_scan.present_112 & bit) != 0)
                existing.push_back("encoder_s" + std::to_string(s) + "_t112.mlmodelc");
        }
    } else {
        for (size_t s = 0; s < 32; ++s) {
            const uint32_t bit = (uint32_t(1) << static_cast<uint32_t>(s));
            if ((dir_scan.present_32 & bit) != 0)
                existing.push_back("encoder_s" + std::to_string(s) + "_t32.mlmodelc");
            if ((dir_scan.present_112 & bit) != 0)
                existing.push_back("encoder_s" + std::to_string(s) + "_t112.mlmodelc");
        }
    }
    return existing;
}

} // namespace dictate
