#pragma once
#include "core/types.hpp"

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace dictate {

enum class ModelFamily : uint8_t { cohere };

enum class ManifestErrorKind : uint8_t {
    invalid,
    unsafe_path,
    missing_precision,
    missing_files,
    retired_precision,
};

class ManifestParseError final : public std::runtime_error {
  public:
    ManifestParseError(ManifestErrorKind kind, const std::string &msg)
        : std::runtime_error(msg), kind_(kind) {}
    ManifestErrorKind kind() const noexcept { return kind_; }

  private:
    ManifestErrorKind kind_;
};

enum class EncoderLayout : uint8_t {
    single_bucket,     // encoder_t112.mlmodelc alone
    dual_bucket,       // encoder_t32.mlmodelc + encoder_t112.mlmodelc
    shared_enumerated, // legacy EnumeratedShapes layout (retained for ABI/enum stability)
    staged_chain       // encoder_s0_t112.mlmodelc .. encoder_s{K-1}_t112.mlmodelc (+ optional _t32 stages)
};

struct BundleInfo {
    ModelFamily family = ModelFamily::cohere;
    EncoderLayout layout = EncoderLayout::single_bucket;
    std::string bundle_dir; // resolved directory containing .mlmodelc bundles
    std::string head_path;  // cpu_head.safetensors or model.safetensors
    std::string vocab_path; // cohere_vocab.json
    bool has_shared_encoder = false;
    bool has_t32_bucket = false;
    bool has_t112_bucket = false;
    size_t stage_count = 1;
    bool from_manifest = false;
    bool is_multifunction = false;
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
constexpr bool is_safe_manifest_rel_path(std::string_view rel) noexcept {
    if (rel.empty() || rel == "bundle_manifest.json")
        return false;
    if (rel.front() == '/' || rel.back() == '/')
        return false;
    size_t seg_start = 0;
    for (size_t idx = 0; idx <= rel.size(); ++idx) {
        if (idx < rel.size()) {
            const unsigned char ch = static_cast<unsigned char>(rel[idx]);
            if (ch < 0x20u || ch == 0x7fu || ch == '\\')
                return false;
        }
        if (idx == rel.size() || rel[idx] == '/') {
            const std::string_view seg = rel.substr(seg_start, idx - seg_start);
            if (seg.empty() || seg == "." || seg == "..")
                return false;
            seg_start = idx + 1;
        }
    }
    return true;
}

// Returns true iff `hex` is exactly 64 lowercase hexadecimal digits.
constexpr bool is_valid_sha256_hex(std::string_view hex) noexcept {
    if (hex.size() != 64)
        return false;
    for (const char ch : hex) {
        const bool digit = (ch >= '0' && ch <= '9');
        const bool lower_hex = (ch >= 'a' && ch <= 'f');
        if (!digit && !lower_hex)
            return false;
    }
    return true;
}

static_assert(is_safe_manifest_rel_path("encoder_s0_t112.mlmodelc/weights/weight.bin"));
static_assert(!is_safe_manifest_rel_path("../escape") && !is_safe_manifest_rel_path("bundle_manifest.json"));
static_assert(is_valid_sha256_hex("e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"));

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
// loadable Cohere CoreML bundle (single-stage or K-stage).
bool has_valid_coreml_bundle(const std::string &root_dir, Precision precision);

// Returns relative entry names inside `bundle_dir` (e.g. "encoder_t32.mlmodelc", "encoder.mlmodelc", "tokenizer.vocab")
// that are stale leftovers for an iOS single-large-bucket deployment and safe to delete without harming the active model.
std::vector<std::string> stale_ios_bundle_entries(const std::string &bundle_dir);

constexpr const char *model_family_name(ModelFamily) noexcept { return "cohere"; }

constexpr const char *encoder_layout_name(EncoderLayout layout) noexcept {
    switch (layout) {
    case EncoderLayout::single_bucket:
        return "single_bucket";
    case EncoderLayout::dual_bucket:
        return "dual_bucket";
    case EncoderLayout::shared_enumerated:
        return "shared_enumerated";
    case EncoderLayout::staged_chain:
        return "staged_chain";
    }
    return "single_bucket";
}

} // namespace dictate
