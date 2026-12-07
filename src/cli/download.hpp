#pragma once
#include <string>

namespace dictate {
// Immutable pinned Hugging Face commit revisions and SHA-256 digests for Parakeet TDT 0.6B v3.
inline constexpr char parakeet_tuned_revision[] = "2133b7f1c9211836627e8917d4157413729e35ac";
inline constexpr char parakeet_stock_revision[] = "ed2b7e8c15f9aaa0b5772e2efb986255eaef7e15";
inline constexpr char parakeet_tuned_safetensors_sha256[] =
    "0d5ef0e1a89fc67682db7a7b8cca4e014537d4d4fe9af35c37b2fb17c02ec256";
inline constexpr char parakeet_stock_safetensors_sha256[] =
    "05e01c7f396c298cf7d23f61da7b504adeab698f0aaeafd9c82d198625464592";
inline constexpr char parakeet_vocab_sha256[] =
    "41130ff456706304a1adec782ccc9e003c4d417e8e324353d281be958cac4e17";

// Returns the immutable commit-pinned Hugging Face resolve base URL (never mutable `/resolve/main/`).
std::string parakeet_base_url(bool stock);

// Computes the lowercase hex SHA-256 digest of a file in streaming chunks; throws on read error.
std::string sha256_file(const std::string &path);

// Marks `path` with `NSURLIsExcludedFromBackupKey = true` so multi-GB model files stay out of backups.
bool exclude_from_backup(const std::string &path);

// Fetches Parakeet TDT 0.6B v3 weights into `dir` over HTTPS using NSURLSession with strict Wi-Fi-only
// network guards (`allowsCellularAccess = false`, `allowsExpensiveNetworkAccess = false` blocking Personal Hotspot,
// `allowsConstrainedNetworkAccess = false` respecting Low Data Mode) unless `allow_metered` is explicitly true.
// Verifies structural completeness AND exact SHA-256 digest on `<name>.part` before atomic rename, and marks
// artifacts excluded from Time Machine / iCloud backup.
void download_parakeet(const std::string &dir, bool stock = false, bool allow_metered = false);

// True for a whole safetensors file: an 8-byte header length, a JSON header of that length, and exactly the bytes
// its tensors' data_offsets span behind it.
bool safetensors_complete(const std::string &path);
// True for a tokenizer vocabulary: a non-empty text file of one piece a line (no NUL byte).
bool vocab_complete(const std::string &path);
} // namespace dictate
