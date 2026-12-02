#pragma once
#include <string>

namespace dictate {
// Fetches and SHA-256-verifies Parakeet TDT 0.6B v3 weights into `dir` using resumable curl.
void download_parakeet(const std::string &dir);
} // namespace dictate
