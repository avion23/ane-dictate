#pragma once
#include "asr/bundle_manifest.hpp"
#include "asr/coreml_types.hpp"
#include "asr/transcriber.hpp"

#include <functional>
#include <memory>
#include <optional>
#include <string>

namespace dictate {

// Loads Cohere Transcribe 2.0 CoreML ANE encoder(s) (staged encoder_s*_t{32,112}.mlmodelc or single-stage)
// alongside cpu_head.safetensors and cohere_vocab.json. Runs 100% on CPU + ANE (0% Metal GPU).
std::unique_ptr<Transcriber> make_cohere_coreml_transcriber(const std::string &model_dir, Precision precision,
                                                            CoreMLBuckets buckets = default_coreml_buckets,
                                                            const BundleInfo *bundle_info = nullptr);

// Device placement summary of one Cohere encoder bucket ("encoder_t32" or "encoder_t112").
CoreMLPlanStats inspect_cohere_coreml_plan(const std::string &model_dir, Precision precision,
                                           const std::string &bucket = "encoder_t112");

void inspect_cohere_coreml_plan_async(
    const std::string &model_dir, Precision precision, const std::string &bucket,
    std::function<void(std::optional<CoreMLPlanStats>, std::string)> completion);

// Pre-compiles and vaults CoreML ANE E5BundleCache stages one at a time without retaining MLModel objects,
// slab buffers, vocabulary tables, or cpu_head.safetensors (< 18 MiB peak footprint for 35 MiB iOS appex workers).
// Fast no-op when the current Mach-O binary UUID + OS build + model stage fingerprint is already warm.
double prewarm_cohere_e5_cache(const std::string &model_dir, Precision precision);

// Pre-compiles and vaults CoreML ANE E5BundleCache stages for the secondary MultiFunction t32 bucket (0..2.56 s)
// during idle background time without retaining MLModel objects, slab buffers, vocabulary tables, or
// cpu_head.safetensors. Fast no-op when not MultiFunction, lacking t32 stages, below 512 MiB iOS headroom, or
// already coherently warm with a matching warm stamp.
double prewarm_cohere_small_bucket_e5_cache(const std::string &model_dir, Precision precision);

// Sanitizes E5BundleCache to the bounded oldest-first LRU cap and mirrors all live compiled E5 descriptors +
// model.milhash indices (including companion ANE models such as SilbaTouchHot) into the non-purgeable iOS e5vault.
void sync_cohere_e5_cache_vault();

} // namespace dictate
