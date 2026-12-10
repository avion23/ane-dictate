#pragma once
#include "asr/coreml_types.hpp"
#include "asr/transcriber.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace dictate {

// Whether loading gives the medium length (windows of up to 5.12 s) a model instance of its own: only with both
// buckets, and only when `enumerated_t`, the lengths the encoder enumerates (none for a fixed-shape model), holds
// it. An instance for a length the model does not take would be loaded for nothing.
bool coreml_loads_medium_bucket(CoreMLBuckets buckets, const std::vector<int> &enumerated_t);

// Loads `model_dir/coreml_<precision>` (or `model_dir` itself). With both buckets: encoder.mlmodelc, one model for
// both lengths with the weights on disk once, or else the pair encoder_t32.mlmodelc and encoder_t112.mlmodelc. With
// the large bucket alone: encoder_t112.mlmodelc, which needs no encoder_t32 beside it, or else encoder.mlmodelc.
std::unique_ptr<Transcriber> make_parakeet_coreml_transcriber(const std::string &model_dir, Precision precision,
                                                              CoreMLBuckets buckets = default_coreml_buckets);
// Where Core ML would run the operations of one encoder bucket of the model, "encoder", "encoder_t32", or
// "encoder_t112"; a shared encoder.mlmodelc is one program, planned at its default length, for all three names.
// Throws std::invalid_argument for any other bucket, and std::runtime_error when the requested model is absent.
CoreMLPlanStats inspect_parakeet_coreml_plan(const std::string &model_dir, Precision precision,
                                             const std::string &bucket = "encoder_t112");
// Non-blocking async variant for UI/actor callers: invokes `completion(stats, {})` on success or
// `completion(std::nullopt, error_message)` on failure without blocking any thread.
void inspect_parakeet_coreml_plan_async(
    const std::string &model_dir, Precision precision, const std::string &bucket,
    std::function<void(std::optional<CoreMLPlanStats>, std::string)> completion);
} // namespace dictate
