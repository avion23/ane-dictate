#pragma once
#include "asr/transcriber.hpp"

#include <cstddef>
#include <memory>
#include <string>

namespace dictate {
struct CoreMLPlanStats {
    size_t total_ops = 0;
    size_t ane_ops = 0;
    size_t cpu_ops = 0;
    size_t gpu_ops = 0;
    size_t ane_cores = 0;
};
std::unique_ptr<Transcriber> make_parakeet_coreml_transcriber(const std::string &model_dir, Precision precision);
// Loads `model_dir/coreml_<precision>` (or `model_dir` itself): encoder.mlmodelc, one model for both bucket lengths
// with the weights on disk once, or else the pair encoder_t32.mlmodelc and encoder_t112.mlmodelc of earlier exports.
// Where Core ML would run the operations of one encoder bucket of the model, "encoder_t32" (windows of up to 2.56 s)
// or "encoder_t112" (up to 8.96 s); a shared encoder.mlmodelc is one program, planned at its default length, for
// both names. Throws std::invalid_argument for any other bucket.
CoreMLPlanStats inspect_parakeet_coreml_plan(const std::string &model_dir, Precision precision,
                                             const std::string &bucket = "encoder_t112");
} // namespace dictate
