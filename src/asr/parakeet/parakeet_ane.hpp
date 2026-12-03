#pragma once
#include "asr/transcriber.hpp"

#include <memory>
#include <string>

namespace dictate {
// NVIDIA Parakeet TDT 0.6B v3 on the Apple Neural Engine (CPU Accelerate mel + 8x subsampling, 24-layer FastConformer
// + joint.enc in a single multi-bucket ANE session, CPU INT8 NEON SDOT TDT decoder). Zero Metal/GPU usage.
// Reads the same model.safetensors and tokenizer.vocab as parakeet-mlx; supports q8 (W8A16 INT8, default) and fp16.
std::unique_ptr<Transcriber> make_parakeet_ane_transcriber(const std::string &model_dir, Precision precision);
} // namespace dictate
