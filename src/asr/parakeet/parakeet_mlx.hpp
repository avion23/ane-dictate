#pragma once
#include "asr/transcriber.hpp"

#include <memory>
#include <string>

namespace dictate {
// NVIDIA Parakeet TDT 0.6B v3 on the GPU through MLX, from DIR as published by mlx-community/parakeet-tdt-0.6b-v3
// (model.safetensors, tokenizer.vocab). fp16 casts the float32 weights; q8 and q4 quantize the linear and pointwise
// layers (group size 64). Greedy TDT decoding as parakeet-mlx; detects the language itself.
std::unique_ptr<Transcriber> make_parakeet_mlx_transcriber(const std::string &model_dir, Precision precision);
} // namespace dictate
