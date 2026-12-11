#pragma once
#include "core/types.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace dictate {

enum class ModelFamily : uint8_t { parakeet, cohere };

enum class EncoderLayout : uint8_t {
    single_bucket,     // encoder_t112.mlmodelc alone
    dual_bucket,       // encoder_t32.mlmodelc + encoder_t112.mlmodelc
    shared_enumerated, // encoder.mlmodelc (EnumeratedShapes)
    staged_chain       // encoder_s0_t112.mlmodelc .. encoder_s{K-1}_t112.mlmodelc (+ optional _t32 stages)
};

struct BundleInfo {
    ModelFamily family = ModelFamily::parakeet;
    EncoderLayout layout = EncoderLayout::single_bucket;
    std::string bundle_dir; // resolved directory containing .mlmodelc bundles
    std::string head_path;  // cpu_head.safetensors or model.safetensors
    std::string vocab_path; // cohere_vocab.json or tokenizer.vocab
    bool has_shared_encoder = false;
    bool has_t32_bucket = false;
    bool has_t112_bucket = false;
    size_t stage_count = 1;
    bool from_manifest = false;
};

struct ManifestFileEntry {
    std::string rel_path;
    uint64_t bytes = 0;
    std::string sha256; // 64 lowercase FIPS 180-4 hex characters
};

struct BundleManifest {
    uint32_t schema_version = 0;
    ModelFamily family = ModelFamily::cohere;
    std::string model_type;
    Precision precision = Precision::q4;
    std::string encoder_layout;
    size_t stages = 1;
    std::vector<int> buckets;
    std::string head_file;
    std::string vocab_file;
    std::vector<ManifestFileEntry> files; // sorted by rel_path
};

// Returns true iff `rel` is a safe bundle-relative POSIX file path (no traversal, no absolute/backslash/control chars,
// and not "bundle_manifest.json").
bool is_safe_manifest_rel_path(std::string_view rel) noexcept;

// Returns true iff `hex` is exactly 64 lowercase hexadecimal digits.
bool is_valid_sha256_hex(std::string_view hex) noexcept;

// Strictly parses and validates a downloadable `bundle_manifest.json` payload (schema v1, safe relative paths,
// non-zero byte counts, lowercase 64-hex SHA-256 digests, and required head/vocab/encoder coverage).
// Throws std::runtime_error with exact failure cause on malformed or incomplete manifests.
BundleManifest parse_bundle_manifest(std::string_view json_text);

// Inspects `directory/coreml_<precision>` (when `precision` is given) or `directory` itself (plus one child level
// when `allow_nested_children` is true, matching iOS imported folders). Reads `bundle_manifest.json` when present
// and validates that all referenced active encoder/head/vocab artifacts exist on disk; falls back deterministically
// to structural inspection for pre-manifest exports.
std::optional<BundleInfo> inspect_coreml_bundle(const std::string &directory,
                                                std::optional<Precision> precision = std::nullopt,
                                                bool allow_nested_children = false);

// Convenience predicate for CLI/daemon auto-detection: true iff `root_dir/coreml_<precision>` holds a complete
// loadable CoreML bundle (Parakeet shared/separate or Cohere single/K-stage).
bool has_valid_coreml_bundle(const std::string &root_dir, Precision precision);

// Returns relative entry names inside `bundle_dir` (e.g. "encoder_t32.mlmodelc", "encoder.mlmodelc", "tokenizer.vocab")
// that are stale leftovers for an iOS single-large-bucket deployment and safe to delete without harming the active model.
std::vector<std::string> stale_ios_bundle_entries(const std::string &bundle_dir);

const char *model_family_name(ModelFamily family) noexcept;
const char *encoder_layout_name(EncoderLayout layout) noexcept;

} // namespace dictate
