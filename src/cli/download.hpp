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
// Immutable pinned Hugging Face commit revisions and SHA-256 digests for Parakeet TDT 0.6B v3.
inline constexpr char parakeet_tuned_revision[] = "9f7b28ecfec9dc0b6c5c8d8093465de1657bbc62";
inline constexpr char parakeet_stock_revision[] = "ed2b7e8c15f9aaa0b5772e2efb986255eaef7e15";
inline constexpr char parakeet_tuned_safetensors_sha256[] =
    "0d5ef0e1a89fc67682db7a7b8cca4e014537d4d4fe9af35c37b2fb17c02ec256";
inline constexpr char parakeet_stock_safetensors_sha256[] =
    "05e01c7f396c298cf7d23f61da7b504adeab698f0aaeafd9c82d198625464592";
inline constexpr char parakeet_vocab_sha256[] =
    "41130ff456706304a1adec782ccc9e003c4d417e8e324353d281be958cac4e17";

// Hugging Face repository and pinnable revision for Cohere Transcribe 2.0 ANE bundles.
// Pinned to the exact 40-hex commit SHA published to Hugging Face (avion23/cohere-transcribe-2.0-ane).
inline constexpr char cohere_ane_repo[] = "avion23/cohere-transcribe-2.0-ane";
inline constexpr char cohere_ane_revision[] = "183fc8382c6f5264da9eeff085844a4160a9df42";

enum class CohereBundleVariant : uint8_t { full_2b, nano };

struct HostedAssetSpec {
    const char *rel_path;       // relative to bundle directory (e.g. "cpu_head.safetensors")
    uint64_t expected_bytes;    // exact byte length at parakeet_tuned_revision
    const char *expected_sha256;
    bool (*complete)(const std::string &path);
    bool resumable;
};

// Returns the immutable commit-pinned Hugging Face resolve base URL (never mutable `/resolve/main/`).
std::string parakeet_base_url(bool stock);

// Returns the remote bundle prefix inside `cohere_ane_repo` ("coreml_q8", "coreml_q4", or "nano/coreml_q4").
// Throws std::invalid_argument on unsupported (variant, precision) combinations (e.g. nano + q8).
std::string cohere_bundle_remote_subdir(CohereBundleVariant variant, Precision precision);

// Returns the Hugging Face resolve base URL for the requested Cohere ANE bundle (with trailing '/').
std::string cohere_base_url(CohereBundleVariant variant, Precision precision,
                            std::string_view revision = cohere_ane_revision);

// Returns the 13 pinned asset specs for `coreml_q4` or `coreml_q8`.
const std::vector<HostedAssetSpec> &coreml_bundle_assets(Precision precision);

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

// Fetches the pre-compiled CoreML ANE bundle (`coreml_q4` or `coreml_q8`) into `<dir>/coreml_<precision>` via an
// atomic staging directory, verifying structural completeness, exact byte size, and FIPS 180-4 SHA-256 on every file.
void download_parakeet_coreml(const std::string &dir, Precision precision = Precision::q4, bool allow_metered = false);

// Fetches raw Parakeet TDT 0.6B v3 weights (`model.safetensors` + `tokenizer.vocab`) into `dir` over HTTPS using
// NSURLSession with strict unmetered Wi-Fi guards unless `allow_metered` is explicitly true.
void download_parakeet(const std::string &dir, bool stock = false, bool allow_metered = false);

// True for a whole safetensors file: an 8-byte header length, a JSON header of that length, and exactly the bytes
// its tensors' data_offsets span behind it.
bool safetensors_complete(const std::string &path);
// True for a tokenizer vocabulary: a non-empty text file of one piece a line (no NUL byte).
bool vocab_complete(const std::string &path);
// True for a Cohere JSON vocabulary file (non-empty UTF-8 JSON object without NUL bytes).
bool cohere_vocab_complete(const std::string &path);
// True for a MIL program text file (`program(` header and non-empty UTF-8 body without NUL bytes).
bool mil_complete(const std::string &path);
// True for a non-empty regular binary/JSON metadata file.
bool non_empty_file_complete(const std::string &path);
// True when `<bundle_dir>` contains all 13 structurally valid files with exact pinned byte lengths.
bool coreml_bundle_complete(const std::string &bundle_dir, Precision precision);
// True when `<bundle_dir>` contains a valid Cohere `bundle_manifest.json` for `precision` and every listed file
// exists on disk with exact byte size and structural integrity.
bool cohere_bundle_complete(const std::string &bundle_dir, Precision precision);
} // namespace dictate
