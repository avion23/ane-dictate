#pragma once

#include "asr/bundle_manifest.hpp"
#include "asr/cohere/cohere_cpu.hpp"
#include "asr/cohere/e5rt_cache.hpp"
#include "asr/cohere/e5rt_platform.hpp"
#include "asr/coreml_runtime.hpp"

#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>
#include <cstddef>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace dictate::cohere::loader {

inline constexpr const char *kTag = "cohere-coreml";
inline constexpr double kColdCompileThresholdMs = e5rt::kSingleStageColdCompileThresholdMs;

struct CohereResolvedPaths {
    std::vector<std::filesystem::path> t32_stages;
    std::vector<std::filesystem::path> t112_stages;
    std::filesystem::path weights_path;
    std::filesystem::path vocab_path;
    bool multifunction = false;
};

constexpr size_t expected_stage_count_or_zero(int enc_layers) noexcept {
    if (enc_layers <= 0)
        return 0;
    constexpr int max_layers_per_stage = 24;
    if (enc_layers <= max_layers_per_stage)
        return 1;
    const int step = enc_layers >= 40 ? 8 : max_layers_per_stage;
    return size_t((enc_layers + step - 1) / step);
}

constexpr bool is_valid_stage_count(int enc_layers, size_t n_stages) noexcept {
    if (enc_layers <= 0 || n_stages == 0 || n_stages > Transcriber::LoadTiming::kMaxStageTimingCount)
        return false;
    if (enc_layers <= 24)
        return n_stages == 1;
    if (enc_layers >= 40) {
        if (n_stages == expected_stage_count_or_zero(enc_layers))
            return true;
        return n_stages >= 3 && (enc_layers % static_cast<int>(n_stages)) == 0;
    }
    return n_stages == expected_stage_count_or_zero(enc_layers);
}

static_assert(expected_stage_count_or_zero(0) == 0 && expected_stage_count_or_zero(24) == 1 &&
              expected_stage_count_or_zero(36) == 2 && expected_stage_count_or_zero(42) == 6 &&
              expected_stage_count_or_zero(44) == 6 && expected_stage_count_or_zero(48) == 6);
static_assert(is_valid_stage_count(48, 3) && is_valid_stage_count(48, 6) && is_valid_stage_count(48, 12));
static_assert(!is_valid_stage_count(48, 0) && !is_valid_stage_count(48, 2) && !is_valid_stage_count(48, 5) &&
              !is_valid_stage_count(48, 13));

size_t expected_stage_count(int enc_layers);
std::vector<std::filesystem::path> find_stage_dirs(const std::filesystem::path &dir, int cap);
std::vector<std::filesystem::path> find_multifunc_stage_dirs(const std::filesystem::path &dir);
void validate_stage_dirs(const std::vector<std::filesystem::path> &stages, int enc_layers, int cap,
                         bool multifunction = false, size_t manifest_stage_count = 0);

struct PeekedEncoderDims {
    int enc_hidden = 0;
    int enc_layers = 0;
};

// Fast zero-heap header peek over the first 4 KiB of cohere_vocab.json (where exported bundles emit enc_hidden and
// enc_layers ahead of pieces), allowing CoreML stage loading to dispatch immediately while full vocabulary parsing
// overlaps on the CPU-head worker thread. Falls back cleanly to full load_cohere_vocab if keys are absent or later.
std::optional<PeekedEncoderDims> peek_cohere_encoder_dims(const std::filesystem::path &vocab_path) noexcept;

CohereResolvedPaths resolve_cohere_paths(const std::string &model_dir, Precision precision, CoreMLBuckets buckets,
                                         const BundleInfo *bundle_info = nullptr);

struct CohereStageUnit {
    MLModel *model = nil;
    MLDictionaryFeatureProvider *inputs = nil;
    MLPredictionOptions *options = nil;
    MLMultiArray *expected_out = nil;
    bool has_attn_mask = true;
};

struct CohereBucketChain {
    int cap = 0;
    int enc_hidden = 768;
    bool any_attn_mask = false;
    std::vector<coreml::Fp16Backing> io_bufs; // 2 ping-pong planar [1, enc_hidden, 1, cap] buffers
    coreml::Fp16Backing in_attn{};
    coreml::Fp16Backing in_valid{};
    std::vector<CohereStageUnit> stages;
    int last_mask_t = -1;
    int last_x_valid_t = 0;
};

MLMultiArray *run_cohere_stages(CohereBucketChain &b, const char *err_prefix);
void bind_stage_io(CohereStageUnit &u, CohereBucketChain &chain, size_t k);
void release_chain_io(CohereBucketChain &chain) noexcept;
void alloc_chain_backing(CohereBucketChain &chain);
void ensure_chain_io(CohereBucketChain &chain);
CohereStageUnit make_stage_unit(MLModel *model, CohereBucketChain &chain, size_t k);

struct LoadedCohereCoreML {
    CohereCpuHead head;
    std::optional<CohereBucketChain> small;
    CohereBucketChain large;
    Transcriber::LoadTiming load_timing{};
};

LoadedCohereCoreML load_cohere_coreml(const std::string &model_dir, Precision precision, CoreMLBuckets buckets,
                                      const BundleInfo *bundle_info = nullptr,
                                      CoreMLLoadProgressFn on_progress = nullptr,
                                      void *progress_ctx = nullptr);

} // namespace dictate::cohere::loader
