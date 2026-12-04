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
CoreMLPlanStats inspect_parakeet_coreml_plan(const std::string &model_dir, Precision precision);
} // namespace dictate
