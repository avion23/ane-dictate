#pragma once
#include "asr/bundle_manifest.hpp"
#include "core/types.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace dictate {
// Hugging Face repository and pinnable revision for Cohere Transcribe 2.0 ANE bundles.
// Pinned to the exact 40-hex commit SHA published to Hugging Face (avion23/cohere-transcribe-2.0-ane).
inline constexpr char cohere_ane_repo[] = "avion23/cohere-transcribe-2.0-ane";
inline constexpr char cohere_ane_revision[] = "183fc8382c6f5264da9eeff085844a4160a9df42";

enum class CohereBundleVariant : uint8_t { full_2b, nano };

// Returns the remote bundle prefix inside `cohere_ane_repo` ("coreml_q8", "coreml_q4", or "nano/coreml_q4").
// Throws std::invalid_argument on unsupported (variant, precision) combinations (e.g. nano + q8).
std::string cohere_bundle_remote_subdir(CohereBundleVariant variant, Precision precision);

// Returns the Hugging Face resolve base URL for the requested Cohere ANE bundle (with trailing '/').
std::string cohere_base_url(CohereBundleVariant variant, Precision precision,
                            std::string_view revision = cohere_ane_revision);

// Computes the lowercase hex SHA-256 digest of a file in streaming chunks; throws on read error.
std::string sha256_file(const std::string &path);

// Marks `path` with `NSURLIsExcludedFromBackupKey = true` so multi-GB model files stay out of backups.
bool exclude_from_backup(const std::string &path);

// Verifies every file listed in `manifest` under `bundle_dir`: safe relative paths, zero symlinks inside the bundle,
// exact byte sizes, structural file integrity, FIPS 180-4 SHA-256 digests, and loadable bundle topology.
// Throws std::runtime_error with exact failure cause on any mismatch or missing file.
void verify_bundle_against_manifest(const std::string &bundle_dir, const BundleManifest &manifest,
                                    std::optional<Precision> expected_precision = std::nullopt);

// Atomically promotes `stage_dir` to `final_dir`, rolling back any existing `final_dir` if the rename fails.
void promote_staged_bundle_dir(const std::string &stage_dir, const std::string &final_dir);

// Fetches a Cohere Transcribe 2.0 CoreML ANE bundle (`coreml_q8`, `coreml_q4`, or `nano/coreml_q4`) into
// `<dir>/coreml_<precision>` via an atomic staging directory, fetching `bundle_manifest.json` and verifying exact
// byte sizes, structural integrity, and FIPS 180-4 SHA-256 digests on every listed file.
void download_cohere_coreml(const std::string &dir, CohereBundleVariant variant = CohereBundleVariant::full_2b,
                            Precision precision = Precision::q8, bool allow_metered = false,
                            std::string_view revision = cohere_ane_revision);

// True for a whole safetensors file: an 8-byte header length, a JSON header of that length, and exactly the bytes
// its tensors' data_offsets span behind it.
bool safetensors_complete(const std::string &path);
// True for a Cohere JSON vocabulary file (non-empty UTF-8 JSON object without NUL bytes).
bool cohere_vocab_complete(const std::string &path);
// True for a MIL program text file (`program(` header and non-empty UTF-8 body without NUL bytes).
bool mil_complete(const std::string &path);
// True for a non-empty regular binary/JSON metadata file.
bool non_empty_file_complete(const std::string &path);
// True when `<bundle_dir>` contains a valid Cohere `bundle_manifest.json` for `precision` and every listed file
// exists on disk with exact byte size and structural integrity.
bool cohere_bundle_complete(const std::string &bundle_dir, Precision precision);
} // namespace dictate
