#pragma once
#include "asr/bundle_manifest.hpp"
#include "asr/coreml_types.hpp"
#include "asr/transcriber.hpp"

#include <memory>
#include <string>

namespace dictate {

// Backend selection and CoreML lifecycle declarations live outside `asr/transcriber.hpp`
// so `libdictate_asr.a` carries zero references to the Cohere CoreML backend archive.

// Throws if the backend is unknown or `model_dir` does not hold a valid CoreML bundle.
std::unique_ptr<Transcriber> make_transcriber(Backend backend, const std::string &model_dir, Precision precision);

// Loads Cohere Transcribe 2.0 CoreML ANE encoder(s) (staged encoder_s*_t{32,112}.mlmodelc or single-stage)
// alongside cpu_head.safetensors and cohere_vocab.json. Runs 100% on CPU + ANE (0% Metal GPU).
std::unique_ptr<Transcriber> make_coreml_transcriber(const std::string &model_dir, Precision precision,
                                                     CoreMLBuckets buckets = default_coreml_buckets,
                                                     const BundleInfo *bundle_info = nullptr,
                                                     CoreMLLoadProgressFn on_progress = nullptr,
                                                     void *progress_ctx = nullptr);

// Device placement summary of one CoreML encoder bucket ("encoder_t32", "encoder_t112", or "encoder").
CoreMLPlanStats inspect_coreml_plan(const std::string &model_dir, Precision precision,
                                    const std::string &bucket = "encoder_t112");

struct PrewarmResult {
    double elapsed_ms = 0.0;
    bool yielded_after_stage = false;
};

// Pre-compiles and vaults CoreML ANE E5BundleCache stages one at a time without retaining MLModel objects,
// slab buffers, vocabulary tables, or cpu_head.safetensors (< 18 MiB peak footprint for 35 MiB iOS appex workers).
// Fast no-op when the current Mach-O binary UUID + OS build + model stage fingerprint is already warm.
PrewarmResult prewarm_coreml_e5_cache(const std::string &model_dir, Precision precision);

// Pre-compiles and vaults a single final-URL .mlmodelc encoder stage during pipelined bundle download; when
// expected_total_stages > 0 and all expected sibling stages are present and coherent in E5BundleCache, writes
// the warm stamp so the immediately following loadModel takes the ~1.4 s parallel_warm path.
PrewarmResult prewarm_single_coreml_stage(const std::string &stage_mlmodelc_dir, size_t expected_total_stages = 0);

// Sanitizes E5BundleCache to the bounded oldest-first LRU cap and mirrors all live compiled E5 descriptors +
// model.milhash indices (including companion ANE models such as SilbaTouchHot) into the non-purgeable iOS e5vault.
void sync_coreml_e5_cache_vault();

} // namespace dictate
