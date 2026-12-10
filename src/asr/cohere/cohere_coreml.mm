#include "asr/cohere/cohere_coreml.hpp"

#include "asr/cohere/cohere_cpu.hpp"

#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>
#include <algorithm>
#include <arm_neon.h>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dispatch/dispatch.h>
#include <exception>
#include <filesystem>
#include <mach/vm_page_size.h>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace dictate {
namespace {
namespace fs = std::filesystem;
using namespace cohere;

const char *precision_tag(Precision precision) {
    switch (precision) {
    case Precision::q8:
        return "q8";
    case Precision::q4:
        return "q4";
    }
    throw std::invalid_argument("unknown precision");
}

std::string ns_error_str(NSError *err) {
    if (!err)
        return "unknown error";
    const char *desc = err.localizedDescription.UTF8String;
    return desc ? std::string(desc) : "unknown error";
}

struct CohereResolvedPaths {
    std::optional<fs::path> t32_mlmodelc;
    fs::path t112_mlmodelc;
    fs::path weights_path;
    fs::path vocab_path;
};

CohereResolvedPaths resolve_cohere_paths(const std::string &model_dir, Precision precision, CoreMLBuckets buckets) {
    const std::string tag = precision_tag(precision);
    const fs::path root(model_dir);
    const fs::path sub = root / ("coreml_" + tag);
    std::error_code ec;

    fs::path bundle_dir = sub;
    if (!fs::is_directory(bundle_dir / "encoder_t112.mlmodelc", ec)) {
        if (fs::is_directory(root / "encoder_t112.mlmodelc", ec)) {
            bundle_dir = root;
        } else {
            throw std::runtime_error(
                "cohere-coreml: missing " + (sub / "encoder_t112.mlmodelc").string() +
                "; export with: uv run --script export/cohere_coreml.py --precision " + tag +
                " --buckets 32,112 --model \"" + model_dir + "\"");
        }
    }

    std::optional<fs::path> t32;
    if (buckets == CoreMLBuckets::both && fs::is_directory(bundle_dir / "encoder_t32.mlmodelc", ec)) {
        t32 = bundle_dir / "encoder_t32.mlmodelc";
    }

    fs::path weights_path;
    for (const fs::path &cand : {bundle_dir / "cpu_head.safetensors", root / "cpu_head.safetensors"}) {
        if (fs::is_regular_file(cand, ec)) {
            weights_path = cand;
            break;
        }
    }
    if (weights_path.empty()) {
        throw std::runtime_error("cohere-coreml: missing " + (bundle_dir / "cpu_head.safetensors").string());
    }

    fs::path vocab_path;
    for (const fs::path &cand : {bundle_dir / "cohere_vocab.json", root / "cohere_vocab.json"}) {
        if (fs::is_regular_file(cand, ec)) {
            vocab_path = cand;
            break;
        }
    }
    if (vocab_path.empty()) {
        throw std::runtime_error("cohere-coreml: missing " + (bundle_dir / "cohere_vocab.json").string());
    }

    return {std::move(t32), bundle_dir / "encoder_t112.mlmodelc", std::move(weights_path), std::move(vocab_path)};
}

struct Fp16Backing {
    MLMultiArray *array = nil;
    float16_t *ptr = nullptr;
};

Fp16Backing make_fp16_array(int channels, int cap) {
    NSArray<NSNumber *> *shape = @[@1, @(channels), @1, @(cap)];
    NSArray<NSNumber *> *strides = @[@(channels * cap), @(cap), @(cap), @1];
    const size_t raw_bytes = size_t(channels) * size_t(cap) * sizeof(float16_t);
    const size_t ps = size_t(vm_page_size);
    const size_t alloc_bytes = (raw_bytes + ps - 1) & ~(ps - 1);
    void *ptr = nullptr;
    if (::posix_memalign(&ptr, ps, alloc_bytes) != 0 || !ptr)
        throw std::runtime_error("cohere-coreml: posix_memalign failed");
    std::memset(ptr, 0, alloc_bytes);
    NSError *err = nil;
    MLMultiArray *arr = [[MLMultiArray alloc] initWithDataPointer:ptr
                                                            shape:shape
                                                         dataType:MLMultiArrayDataTypeFloat16
                                                          strides:strides
                                                      deallocator:^(void *bytes) { std::free(bytes); }
                                                            error:&err];
    if (!arr) {
        std::free(ptr);
        throw std::runtime_error("cohere-coreml: failed to create MLMultiArray: " + ns_error_str(err));
    }
    return {arr, static_cast<float16_t *>(ptr)};
}

MLModel *load_coreml_model(const fs::path &mlmodelc_path) {
    NSString *ns_path = [NSString stringWithUTF8String:mlmodelc_path.c_str()];
    NSURL *url = [NSURL fileURLWithPath:ns_path isDirectory:YES];
    MLModelConfiguration *cfg = [[MLModelConfiguration alloc] init];
    cfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
    NSError *err = nil;
    MLModel *model = [MLModel modelWithContentsOfURL:url configuration:cfg error:&err];
    if (!model) {
        throw std::runtime_error("cohere-coreml: failed to load " + mlmodelc_path.string() + ": " + ns_error_str(err));
    }
    return model;
}

struct CohereBucket {
    int cap = 0;
    int enc_hidden = 768;
    bool has_attn_mask = true;
    MLModel *model = nil;
    MLMultiArray *in_x = nil;
    MLMultiArray *in_attn = nil;
    MLMultiArray *in_valid = nil;
    float16_t *in_x_ptr = nullptr;
    float16_t *in_attn_ptr = nullptr;
    float16_t *in_valid_ptr = nullptr;
    MLMultiArray *out_enc = nil;
    float16_t *out_enc_ptr = nullptr;
    MLDictionaryFeatureProvider *inputs = nil;
    MLPredictionOptions *options = nil;
    int last_mask_t = -1;
    int last_x_valid_t = 0;
};

CohereBucket make_cohere_bucket(const fs::path &mlmodelc_path, int cap, int enc_hidden) {
    CohereBucket b{};
    b.cap = cap;
    b.enc_hidden = enc_hidden;
    b.model = load_coreml_model(mlmodelc_path);
    b.has_attn_mask = (b.model.modelDescription.inputDescriptionsByName[@"attn_mask"] != nil);

    const Fp16Backing x_back = make_fp16_array(enc_hidden, cap);
    b.in_x = x_back.array;
    b.in_x_ptr = x_back.ptr;

    const Fp16Backing valid_back = make_fp16_array(1, cap);
    b.in_valid = valid_back.array;
    b.in_valid_ptr = valid_back.ptr;

    NSMutableDictionary<NSString *, id> *feat_dict = [NSMutableDictionary dictionaryWithCapacity:3];
    feat_dict[@"x"] = b.in_x;
    feat_dict[@"valid_mask"] = b.in_valid;
    if (b.has_attn_mask) {
        const Fp16Backing attn_back = make_fp16_array(1, cap);
        b.in_attn = attn_back.array;
        b.in_attn_ptr = attn_back.ptr;
        feat_dict[@"attn_mask"] = b.in_attn;
    }

    const Fp16Backing out_back = make_fp16_array(enc_hidden, cap);
    b.out_enc = out_back.array;
    b.out_enc_ptr = out_back.ptr;

    NSError *err = nil;
    b.inputs = [[MLDictionaryFeatureProvider alloc] initWithDictionary:feat_dict error:&err];
    if (!b.inputs)
        throw std::runtime_error("cohere-coreml: failed to create feature provider: " + ns_error_str(err));
    b.options = [[MLPredictionOptions alloc] init];
    b.options.outputBackings = @{@"enc_final" : b.out_enc};
    return b;
}

void write_input_x(float16_t *dst, const float *planar_x, int enc_hidden, int valid_t, int dirty_t, int cap) {
    const size_t c_stride = size_t(cap);
    for (int c = 0; c < enc_hidden; ++c) {
        float16_t *row = dst + size_t(c) * c_stride;
        if (!ane_io::to_f16(planar_x + size_t(c) * size_t(valid_t), row, size_t(valid_t)))
            throw std::runtime_error("cohere-coreml: subsampler activation overflows FP16");
        if (valid_t < dirty_t)
            std::memset(row + valid_t, 0, sizeof(float16_t) * size_t(dirty_t - valid_t));
    }
}

void write_mask(float16_t *dst, float16_t active_val, float16_t pad_val, int valid_t, int cap) {
    std::fill_n(dst, valid_t, active_val);
    std::fill_n(dst + valid_t, cap - valid_t, pad_val);
}

void read_output_enc(MLMultiArray *arr, int enc_hidden, int valid_t, std::vector<float> &enc_row) {
    if (arr.dataType != MLMultiArrayDataTypeFloat16)
        throw std::runtime_error("cohere-coreml: expected Float16 enc_final output dtype");
    NSArray<NSNumber *> *strides = arr.strides;
    if (strides.count != 4)
        throw std::runtime_error("cohere-coreml: unexpected enc_final output strides rank");
    const size_t c_stride = size_t(strides[1].integerValue);
    const size_t w_stride = size_t(strides[3].integerValue);
    enc_row.resize(size_t(valid_t) * size_t(enc_hidden));
    float *const dst = enc_row.data();

    __block const char *failure = nullptr;
    [arr getBytesWithHandler:^(const void *bytes, NSInteger size) {
        const size_t needed =
            (size_t(enc_hidden - 1) * c_stride + size_t(valid_t - 1) * w_stride + 1) * sizeof(float16_t);
        if (size < 0 || size_t(size) < needed) {
            failure = "cohere-coreml: enc_final output buffer too small";
            return;
        }
        const auto *src = static_cast<const float16_t *>(bytes);
        bool finite = false;
        if (w_stride == 1) {
            finite = ane_io::transpose_planar_f16_to_row_checked(src, c_stride, size_t(enc_hidden), size_t(valid_t),
                                                                 dst);
        } else {
            for (int c = 0; c < enc_hidden; ++c) {
                const size_t row = size_t(c) * c_stride;
                for (int t = 0; t < valid_t; ++t) {
                    dst[size_t(t) * size_t(enc_hidden) + size_t(c)] = float(src[row + size_t(t) * w_stride]);
                }
            }
            finite = ane_io::all_finite(dst, size_t(valid_t) * size_t(enc_hidden));
        }
        if (!finite)
            failure = "cohere-coreml: non-finite CoreML ANE encoder output";
    }];
    if (failure)
        throw std::runtime_error(failure);
}

struct LoadedCohereCoreML {
    CohereCpuHead head;
    std::optional<CohereBucket> small;
    CohereBucket large;
};

LoadedCohereCoreML load_cohere_coreml(const std::string &model_dir, Precision precision, CoreMLBuckets buckets) {
    @autoreleasepool {
        const CohereResolvedPaths paths = resolve_cohere_paths(model_dir, precision, buckets);
        CohereVocab voc = load_cohere_vocab(paths.vocab_path.string());
        const int enc_hidden = voc.enc_hidden;

        CohereCpuHead head;
        std::optional<CohereBucket> small;
        CohereBucket large;
        std::array<std::exception_ptr, 3> errors;

        const CohereResolvedPaths *const p = &paths;
        CohereCpuHead *const head_out = &head;
        std::optional<CohereBucket> *const small_out = &small;
        std::exception_ptr *const err_out = errors.data();
        CohereVocab *const voc_ptr = &voc;

        dispatch_group_t group = dispatch_group_create();
        dispatch_queue_t queue = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

        dispatch_group_async(group, queue, ^{
            try {
                *head_out = load_cohere_cpu_head(p->weights_path.string(), std::move(*voc_ptr));
            } catch (...) {
                err_out[2] = std::current_exception();
            }
        });

        if (paths.t32_mlmodelc) {
            dispatch_group_async(group, queue, ^{
                @autoreleasepool {
                    try {
                        *small_out = make_cohere_bucket(*p->t32_mlmodelc, bucket_small, enc_hidden);
                    } catch (...) {
                        err_out[1] = std::current_exception();
                    }
                }
            });
        }

        try {
            large = make_cohere_bucket(paths.t112_mlmodelc, bucket_large, enc_hidden);
        } catch (...) {
            errors[0] = std::current_exception();
        }

        dispatch_group_wait(group, DISPATCH_TIME_FOREVER);
        for (const auto &e : errors)
            if (e)
                std::rethrow_exception(e);

        return LoadedCohereCoreML{std::move(head), std::move(small), std::move(large)};
    }
}

class CohereCoreML final : public CohereBackend {
    std::optional<CohereBucket> small_;
    CohereBucket large_;
    std::vector<float> enc_row_;

    explicit CohereCoreML(LoadedCohereCoreML &&loaded)
        : CohereBackend(std::move(loaded.head)), small_(std::move(loaded.small)), large_(std::move(loaded.large)),
          enc_row_(size_t(bucket_large) * size_t(large_.enc_hidden), 0.f) {}

  protected:
    int encode_piece(const float *samples, size_t n, const float *&enc_out) override {
        if (n < size_t(2 * hop))
            return 0;
        const auto t0 = Clock::now();
        int mel_frames = 0;
        const auto &mel = mel_.compute(samples, int(n), mel_frames, mel_scratch_);
        if (mel_frames <= 0)
            return 0;
        int valid_t = 0;
        const auto &planar_x = sub_.run(mel.data(), mel_frames, sub_scratch_, valid_t);
        const auto t1 = Clock::now();
        if (valid_t <= 0)
            return 0;
        if (valid_t > bucket_large)
            throw std::runtime_error("cohere-coreml: chunk exceeded encoder_t112 capacity");

        CohereBucket &b = (small_ && valid_t <= bucket_small) ? *small_ : large_;
        const int d_enc = b.enc_hidden;

        @autoreleasepool {
            const int dirty_t = std::max(valid_t, b.last_x_valid_t);
            b.last_x_valid_t = dirty_t;
            write_input_x(b.in_x_ptr, planar_x.data(), d_enc, valid_t, dirty_t, b.cap);
            b.last_x_valid_t = valid_t;
            if (valid_t != b.last_mask_t) {
                b.last_mask_t = -1;
                if (b.has_attn_mask && b.in_attn_ptr)
                    write_mask(b.in_attn_ptr, float16_t(0.f), float16_t(-1e4f), valid_t, b.cap);
                write_mask(b.in_valid_ptr, float16_t(1.f), float16_t(0.f), valid_t, b.cap);
                b.last_mask_t = valid_t;
            }

            NSError *err = nil;
            id<MLFeatureProvider> out_provider = [b.model predictionFromFeatures:b.inputs options:b.options error:&err];
            if (!out_provider)
                throw std::runtime_error("cohere-coreml: prediction failed: " + ns_error_str(err));

            MLMultiArray *out_arr = [out_provider featureValueForName:@"enc_final"].multiArrayValue;
            if (!out_arr)
                throw std::runtime_error("cohere-coreml: missing 'enc_final' output feature");
            if (out_arr == b.out_enc && b.out_enc_ptr != nullptr) {
                enc_row_.resize(size_t(valid_t) * size_t(d_enc));
                if (!ane_io::transpose_planar_f16_to_row_checked(b.out_enc_ptr, size_t(b.cap), size_t(d_enc),
                                                                 size_t(valid_t), enc_row_.data()))
                    throw std::runtime_error("cohere-coreml: non-finite CoreML ANE encoder output");
            } else {
                read_output_enc(out_arr, d_enc, valid_t, enc_row_);
            }
        }

        timing_.frontend_ms += ms_between(t0, t1);
        timing_.encoder_ms += ms_since(t1);
        timing_.valid_frames += size_t(valid_t);
        timing_.bucket_frames += size_t(b.cap);
        enc_out = enc_row_.data();
        return valid_t;
    }

  public:
    CohereCoreML(const std::string &model_dir, Precision precision, CoreMLBuckets buckets)
        : CohereCoreML(load_cohere_coreml(model_dir, precision, buckets)) {}

    const char *encoder_device() const override { return "ANE (CoreML)"; }
};

} // namespace

std::unique_ptr<Transcriber> make_cohere_coreml_transcriber(const std::string &model_dir, Precision precision,
                                                            CoreMLBuckets buckets) {
    return std::make_unique<CohereCoreML>(model_dir, precision, buckets);
}

void inspect_cohere_coreml_plan_async(
    const std::string &model_dir, Precision precision, const std::string &bucket,
    std::function<void(std::optional<CoreMLPlanStats>, std::string)> completion) {
    if (bucket != "encoder_t32" && bucket != "encoder_t112" && bucket != "encoder")
        throw std::invalid_argument("cohere-coreml: unknown bucket '" + bucket + "'");
    if (@available(macOS 14.4, iOS 17.4, *)) {
        @autoreleasepool {
            const CoreMLBuckets lookup = bucket == "encoder_t32" ? CoreMLBuckets::both : CoreMLBuckets::large_only;
            const CohereResolvedPaths paths = resolve_cohere_paths(model_dir, precision, lookup);
            fs::path mlmodelc = paths.t112_mlmodelc;
            if (bucket == "encoder_t32") {
                if (!paths.t32_mlmodelc)
                    throw std::runtime_error("cohere-coreml: no encoder_t32.mlmodelc beside " +
                                             paths.t112_mlmodelc.string());
                mlmodelc = *paths.t32_mlmodelc;
            }
            if (!fs::is_regular_file(mlmodelc / "coremldata.bin")) {
                throw std::runtime_error("cohere-coreml: missing coremldata.bin in " + mlmodelc.string());
            }
            const std::string path_label = mlmodelc.string();
            NSString *ns_path = [NSString stringWithUTF8String:path_label.c_str()];
            NSURL *url = [NSURL fileURLWithPath:ns_path isDirectory:YES];
            MLModelConfiguration *cfg = [[MLModelConfiguration alloc] init];
            cfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;

            auto cb = std::make_shared<std::function<void(std::optional<CoreMLPlanStats>, std::string)>>(
                std::move(completion));
            [MLComputePlan loadContentsOfURL:url
                               configuration:cfg
                           completionHandler:^(MLComputePlan *_Nullable plan, NSError *_Nullable err) {
                               if (!plan) {
                                   (*cb)(std::nullopt, "cohere-coreml: MLComputePlan failed for " + path_label + ": " +
                                                           ns_error_str(err));
                                   return;
                               }
                               MLModelStructureProgram *program = plan.modelStructure.program;
                               if (!program) {
                                   (*cb)(std::nullopt, "cohere-coreml: expected MLProgram model structure");
                                   return;
                               }
                               MLModelStructureProgramFunction *main_fn = program.functions[@"main"];
                               if (!main_fn) {
                                   (*cb)(std::nullopt, "cohere-coreml: missing main function in MLProgram");
                                   return;
                               }
                               CoreMLPlanStats stats{};
                               auto walk_block = [&](auto &self_fn, MLModelStructureProgramBlock *block) -> void {
                                   for (MLModelStructureProgramOperation *op in block.operations) {
                                       MLComputePlanDeviceUsage *usage =
                                           [plan computeDeviceUsageForMLProgramOperation:op];
                                       if (usage) {
                                           ++stats.total_ops;
                                           id<MLComputeDeviceProtocol> dev = usage.preferredComputeDevice;
                                           if ([dev isKindOfClass:[MLNeuralEngineComputeDevice class]]) {
                                               ++stats.ane_ops;
                                               MLNeuralEngineComputeDevice *ane_dev =
                                                   (MLNeuralEngineComputeDevice *)dev;
                                               if (ane_dev.totalCoreCount > 0 &&
                                                   size_t(ane_dev.totalCoreCount) > stats.ane_cores)
                                                   stats.ane_cores = size_t(ane_dev.totalCoreCount);
                                           } else if ([dev isKindOfClass:[MLCPUComputeDevice class]])
                                               ++stats.cpu_ops;
                                           else if ([dev isKindOfClass:[MLGPUComputeDevice class]])
                                               ++stats.gpu_ops;
                                       }
                                       for (MLModelStructureProgramBlock *sub in op.blocks)
                                           self_fn(self_fn, sub);
                                   }
                               };
                               walk_block(walk_block, main_fn.block);
                               (*cb)(stats, {});
                           }];
        }
    } else {
        throw std::runtime_error("cohere-coreml: MLComputePlan requires macOS 14.4+ or iOS 17.4+");
    }
}

CoreMLPlanStats inspect_cohere_coreml_plan(const std::string &model_dir, Precision precision,
                                           const std::string &bucket) {
    struct Outcome {
        std::atomic<bool> claimed{false};
        std::optional<CoreMLPlanStats> stats;
        std::string error;
    };
    auto box = std::make_shared<Outcome>();
    dispatch_group_t group = dispatch_group_create();
    dispatch_group_enter(group);
    try {
        inspect_cohere_coreml_plan_async(
            model_dir, precision, bucket,
            [box, group](std::optional<CoreMLPlanStats> stats, std::string err) {
                if (!box->claimed.exchange(true, std::memory_order_acq_rel)) {
                    box->stats = stats;
                    box->error = std::move(err);
                }
                dispatch_group_leave(group);
            });
    } catch (...) {
        dispatch_group_leave(group);
        throw;
    }
    if (dispatch_group_wait(group, dispatch_time(DISPATCH_TIME_NOW, 60LL * NSEC_PER_SEC)) != 0 ||
        box->claimed.exchange(true, std::memory_order_acq_rel) == false) {
        throw std::runtime_error("cohere-coreml: MLComputePlan timed out after 60 s for " + bucket);
    }
    if (!box->stats)
        throw std::runtime_error(box->error);
    return *box->stats;
}

} // namespace dictate
