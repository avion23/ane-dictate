#pragma once
#include <string>

namespace dictate {
// Fetches and SHA-256-verifies Parakeet TDT 0.6B v3 weights into `dir` using resumable curl.
// When `stock` is false (default), fetches ANE-tuned weights from avion23/parakeet-tdt-0.6b-v3-ane;
// when true, fetches upstream mlx-community/parakeet-tdt-0.6b-v3.
void download_parakeet(const std::string &dir, bool stock = false);
} // namespace dictate
