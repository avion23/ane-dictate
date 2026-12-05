#pragma once
#include <string>

namespace dictate {
// Fetches Parakeet TDT 0.6B v3 weights into `dir` with resumable curl over HTTPS. Each file is downloaded next to
// its destination as NAME.part and renamed into place only once it is whole, so an interrupted run never leaves a
// broken model behind. When `stock` is false (default), fetches ANE-tuned weights from
// avion23/parakeet-tdt-0.6b-v3-ane; when true, fetches upstream mlx-community/parakeet-tdt-0.6b-v3.
void download_parakeet(const std::string &dir, bool stock = false);

// True for a whole safetensors file: an 8-byte header length, a JSON header of that length, and exactly the bytes
// its tensors' data_offsets span behind it. A file cut short by an interrupted transfer, an HTML error page saved
// in its place and an empty file are not.
bool safetensors_complete(const std::string &path);
// True for a tokenizer vocabulary: a non-empty text file of one piece a line (no NUL byte).
bool vocab_complete(const std::string &path);
} // namespace dictate
