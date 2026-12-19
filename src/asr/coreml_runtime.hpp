#pragma once
#include "ane/fp16.hpp"
#include "asr/coreml_types.hpp"
#include "core/types.hpp"

#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>
#include <algorithm>
#include <arm_neon.h>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dispatch/dispatch.h>
#include <filesystem>
#include <functional>
#include <mach/vm_page_size.h>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace dictate::coreml {

inline std::string ns_error_str(NSError *err) {
    if (!err)
        return "unknown error";
    std::string out;
    NSError *cur = err;
    constexpr int kMaxUnderlyingDepth = 4;
    for (int depth = 0; cur && depth < kMaxUnderlyingDepth; ++depth) {
        if (depth > 0)
            out += " | underlying: ";
        const char *dom = cur.domain.UTF8String;
        const char *desc = cur.localizedDescription.UTF8String;
        out += "[";
        out += dom ? dom : "NSError";
        out += " code=";
        out += std::to_string(static_cast<long long>(cur.code));
        out += "] ";
        out += desc ? desc : "unknown error";
        id next = cur.userInfo[NSUnderlyingErrorKey];
        cur = [next isKindOfClass:[NSError class]] ? static_cast<NSError *>(next) : nil;
    }
    return out;
}

constexpr size_t align_up_pow2(size_t bytes, size_t align) noexcept { return (bytes + align - 1u) & ~(align - 1u); }

struct Fp16Backing {
    MLMultiArray *array = nil;
};

inline Fp16Backing make_fp16_array(int channels, int cap, const char *tag) {
    if (channels <= 0 || cap <= 0)
        throw std::runtime_error(std::string(tag) + ": invalid MLMultiArray shape");
    NSArray<NSNumber *> *shape = @[@1, @(channels), @1, @(cap)];
    NSError *err = nil;
    MLMultiArray *arr = [[MLMultiArray alloc] initWithShape:shape
                                                   dataType:MLMultiArrayDataTypeFloat16
                                                      error:&err];
    if (!arr)
        throw std::runtime_error(std::string(tag) + ": failed to create MLMultiArray: " + ns_error_str(err));
    __block bool zeroed = false;
    [arr getMutableBytesWithHandler:^(void *mutableBytes, NSInteger size, NSArray<NSNumber *> *strides) {
        (void)strides;
        if (mutableBytes && size > 0) {
            std::memset(mutableBytes, 0, size_t(size));
            zeroed = true;
        }
    }];
    if (!zeroed)
        throw std::runtime_error(std::string(tag) + ": failed to lock MLMultiArray mutable bytes");
    return {arr};
}

inline MLModel *load_model(const std::filesystem::path &mlmodelc_path, const char *tag,
                           const char *function_name = nullptr) {
    NSString *ns_path = [NSString stringWithUTF8String:mlmodelc_path.c_str()];
    NSURL *url = [NSURL fileURLWithPath:ns_path isDirectory:YES];
    MLModelConfiguration *cfg = [[MLModelConfiguration alloc] init];
    cfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
    if (function_name && function_name[0] != '\0') {
        if (@available(macOS 15.0, iOS 18.0, *)) {
            cfg.functionName = [NSString stringWithUTF8String:function_name];
        } else {
            throw std::runtime_error(std::string(tag) + ": multi-function CoreML model requires macOS 15.0+ or iOS 18.0+");
        }
    }
    NSError *err = nil;
    MLModel *model = [MLModel modelWithContentsOfURL:url configuration:cfg error:&err];
    if (!model)
        throw std::runtime_error(std::string(tag) + ": failed to load " + mlmodelc_path.string() + ": " +
                                 ns_error_str(err));
    return model;
}

constexpr size_t planar_f16_min_bytes(int channels, int span_t, size_t c_stride, size_t w_stride) noexcept {
    return (size_t(channels - 1) * c_stride + size_t(span_t - 1) * w_stride + 1) * sizeof(float16_t);
}
static_assert(align_up_pow2(1, 16384) == 16384 && planar_f16_min_bytes(768, 112, 112, 1) == 768u * 112u * 2u);

// Stride-encapsulated mutable view over a locked [1, channels, 1, cap] Float16 IOSurface-backed MLMultiArray.
// Constructible strictly inside with_mutable_planar_f16() so unlocked pointer access and c_stride != cap bugs
// (e.g. T=112 -> 128 FP16 elements due to 64-byte IOSurface row alignment) fail to compile.
class StridedPlanarF16MutView {
  public:
    float16_t *row(int c) const noexcept { return base_ + size_t(c) * c_stride_; }
    int channels() const noexcept { return channels_; }
    int cap() const noexcept { return cap_; }
    size_t c_stride() const noexcept { return c_stride_; }

  private:
    float16_t *base_ = nullptr;
    int channels_ = 0;
    int cap_ = 0;
    size_t c_stride_ = 0;

    constexpr StridedPlanarF16MutView(float16_t *base, int channels, int cap, size_t c_stride) noexcept
        : base_(base), channels_(channels), cap_(cap), c_stride_(c_stride) {}

    template <typename Fn>
    friend void with_mutable_planar_f16(MLMultiArray *arr, int channels, int cap, const char *tag,
                                        const char *feat_name, Fn &&fn);
};

template <typename Fn>
inline void with_mutable_planar_f16(MLMultiArray *arr, int channels, int cap, const char *tag, const char *feat_name,
                                    Fn &&fn) {
    if (!arr)
        throw std::runtime_error(std::string(tag) + ": null " + feat_name + " MLMultiArray");
    if (channels <= 0 || cap <= 0)
        throw std::runtime_error(std::string(tag) + ": invalid " + feat_name + " planar dimensions");
    if (arr.dataType != MLMultiArrayDataTypeFloat16)
        throw std::runtime_error(std::string(tag) + ": expected Float16 " + feat_name + " dtype");

    auto *fn_ptr = &fn;
    __block bool invoked = false;
    __block std::string failure;
    __block std::exception_ptr callback_err;
    [arr getMutableBytesWithHandler:^(void *mutableBytes, NSInteger size, NSArray<NSNumber *> *strides) {
        invoked = true;
        if (!mutableBytes || !strides || strides.count != 4) {
            failure = std::string(tag) + ": unexpected " + feat_name + " mutable strides rank";
            return;
        }
        const NSInteger raw_c = strides[1].integerValue;
        const NSInteger raw_w = strides[3].integerValue;
        if (raw_w != 1 || raw_c < NSInteger(cap)) {
            failure = std::string(tag) + ": invalid " + feat_name + " planar strides";
            return;
        }
        const size_t c_stride = size_t(raw_c);
        const size_t needed = planar_f16_min_bytes(channels, cap, c_stride, 1);
        if (size < 0 || size_t(size) < needed) {
            failure = std::string(tag) + ": " + feat_name + " mutable buffer too small";
            return;
        }
        const StridedPlanarF16MutView view(static_cast<float16_t *>(mutableBytes), channels, cap, c_stride);
        try {
            (*fn_ptr)(view);
        } catch (...) {
            callback_err = std::current_exception();
        }
    }];
    if (callback_err)
        std::rethrow_exception(callback_err);
    if (!failure.empty())
        throw std::runtime_error(failure);
    if (!invoked)
        throw std::runtime_error(std::string(tag) + ": failed to lock " + feat_name + " mutable bytes");
}

// Writes planar_x [channels][valid_t] into an IOSurface-backed [1, channels, 1, cap] MLMultiArray using live c_stride,
// zeroing [valid_t..dirty_t) while leaving [cap..c_stride) row-alignment padding untouched.
inline void write_planar_f16_input(MLMultiArray *dst_arr, const float *planar_x, int channels, int valid_t,
                                   int dirty_t, int cap, const char *tag, const char *overflow_msg) {
    if (valid_t < 0 || dirty_t < valid_t || dirty_t > cap)
        throw std::runtime_error(std::string(tag) + ": invalid planar write window");
    with_mutable_planar_f16(dst_arr, channels, cap, tag, "x",
                            [planar_x, channels, valid_t, dirty_t, overflow_msg](StridedPlanarF16MutView dst) {
                                for (int c = 0; c < channels; ++c) {
                                    float16_t *row = dst.row(c);
                                    if (valid_t > 0 &&
                                        !ane_io::to_f16(planar_x + size_t(c) * size_t(valid_t), row, size_t(valid_t)))
                                        throw std::runtime_error(overflow_msg);
                                    if (valid_t < dirty_t)
                                        std::memset(row + valid_t, 0, sizeof(float16_t) * size_t(dirty_t - valid_t));
                                }
                            });
}

inline void write_f16_mask(MLMultiArray *mask_arr, float16_t active_val, float16_t pad_val, int valid_t, int cap,
                           const char *tag, const char *feat_name) {
    if (valid_t < 0 || valid_t > cap)
        throw std::runtime_error(std::string(tag) + ": invalid " + feat_name + " mask valid_t");
    with_mutable_planar_f16(mask_arr, 1, cap, tag, feat_name,
                            [active_val, pad_val, valid_t, cap](StridedPlanarF16MutView dst) {
                                float16_t *row = dst.row(0);
                                std::fill_n(row, valid_t, active_val);
                                std::fill_n(row + valid_t, cap - valid_t, pad_val);
                            });
}

inline void validate_planar_f16_strides(MLMultiArray *arr, const char *tag, const char *feat_name,
                                        size_t *out_c_stride, size_t *out_w_stride) {
    if (!arr)
        throw std::runtime_error(std::string(tag) + ": null " + feat_name + " MLMultiArray");
    if (arr.dataType != MLMultiArrayDataTypeFloat16)
        throw std::runtime_error(std::string(tag) + ": expected Float16 " + feat_name + " output dtype");
    NSArray<NSNumber *> *strides = arr.strides;
    if (strides.count != 4)
        throw std::runtime_error(std::string(tag) + ": unexpected " + feat_name + " output strides rank");
    const NSInteger raw_c = strides[1].integerValue;
    const NSInteger raw_w = strides[3].integerValue;
    if (raw_c <= 0 || raw_w <= 0)
        throw std::runtime_error(std::string(tag) + ": non-positive " + feat_name + " output strides");
    *out_c_stride = size_t(raw_c);
    *out_w_stride = size_t(raw_w);
}

// Copies a [1, channels, 1, cap] Float16 MLMultiArray into a destination [1, channels, 1, cap] MLMultiArray,
// locking both buffers and honoring each buffer's live IOSurface row stride.
inline void copy_planar_f16_output(MLMultiArray *src_arr, int channels, int cap, MLMultiArray *dst_arr,
                                   const char *tag, const char *feat_name) {
    if (src_arr == dst_arr)
        return;
    size_t src_c_stride = 0, src_w_stride = 0;
    validate_planar_f16_strides(src_arr, tag, feat_name, &src_c_stride, &src_w_stride);
    const size_t src_needed = planar_f16_min_bytes(channels, cap, src_c_stride, src_w_stride);
    with_mutable_planar_f16(dst_arr, channels, cap, tag, feat_name,
                            [src_arr, channels, cap, tag, feat_name, src_c_stride, src_w_stride,
                             src_needed](StridedPlanarF16MutView dst) {
                                __block bool src_invoked = false;
                                __block std::string failure;
                                [src_arr getBytesWithHandler:^(const void *bytes, NSInteger size) {
                                    src_invoked = true;
                                    if (!bytes || size < 0 || size_t(size) < src_needed) {
                                        failure = std::string(tag) + ": " + feat_name + " output buffer too small";
                                        return;
                                    }
                                    const auto *src = static_cast<const float16_t *>(bytes);
                                    for (int c = 0; c < channels; ++c) {
                                        const float16_t *srow = src + size_t(c) * src_c_stride;
                                        float16_t *drow = dst.row(c);
                                        if (src_w_stride == 1) {
                                            std::memcpy(drow, srow, size_t(cap) * sizeof(float16_t));
                                        } else {
                                            for (int t = 0; t < cap; ++t)
                                                drow[t] = srow[size_t(t) * src_w_stride];
                                        }
                                    }
                                }];
                                if (!failure.empty())
                                    throw std::runtime_error(failure);
                                if (!src_invoked)
                                    throw std::runtime_error(std::string(tag) + ": failed to lock " + feat_name +
                                                             " output bytes");
                            });
}

// Copies the first valid_t frames of planar [channels][cap] output into row-major enc_row [valid_t][channels],
// throwing unless all output values are finite.
inline void read_planar_f16_output(MLMultiArray *arr, int channels, int valid_t, std::vector<float> &enc_row,
                                   const char *tag, const char *feat_name) {
    size_t c_stride = 0, w_stride = 0;
    validate_planar_f16_strides(arr, tag, feat_name, &c_stride, &w_stride);
    const size_t needed = planar_f16_min_bytes(channels, valid_t, c_stride, w_stride);
    enc_row.resize(size_t(valid_t) * size_t(channels));
    float *const dst = enc_row.data();

    __block std::string failure;
    [arr getBytesWithHandler:^(const void *bytes, NSInteger size) {
        if (size < 0 || size_t(size) < needed) {
            failure = std::string(tag) + ": " + feat_name + " output buffer too small";
            return;
        }
        const auto *src = static_cast<const float16_t *>(bytes);
        bool finite = false;
        if (w_stride == 1) {
            finite = ane_io::transpose_planar_f16_to_row_checked(src, c_stride, size_t(channels), size_t(valid_t), dst);
        } else {
            for (int c = 0; c < channels; ++c) {
                const size_t row = size_t(c) * c_stride;
                for (int t = 0; t < valid_t; ++t)
                    dst[size_t(t) * size_t(channels) + size_t(c)] = float(src[row + size_t(t) * w_stride]);
            }
            finite = ane_io::all_finite(dst, size_t(valid_t) * size_t(channels));
        }
        if (!finite)
            failure = std::string(tag) + ": non-finite CoreML ANE encoder output";
    }];
    if (!failure.empty())
        throw std::runtime_error(failure);
}

inline void inspect_mlmodelc_plan_async(const std::filesystem::path &mlmodelc, const char *tag,
                                        std::function<void(std::optional<CoreMLPlanStats>, std::string)> completion,
                                        const char *function_name = nullptr) {
    if (@available(macOS 14.4, iOS 17.4, *)) {
        if (!std::filesystem::is_regular_file(mlmodelc / "coremldata.bin"))
            throw std::runtime_error(std::string(tag) + ": failed to load " + mlmodelc.string() +
                                     " (missing coremldata.bin)");
        const std::string tag_str(tag);
        const std::string path_label = mlmodelc.string();
        const std::string fn_str = (function_name && function_name[0] != '\0') ? std::string(function_name) : "main";
        NSString *ns_path = [NSString stringWithUTF8String:path_label.c_str()];
        NSURL *url = [NSURL fileURLWithPath:ns_path isDirectory:YES];
        MLModelConfiguration *cfg = [[MLModelConfiguration alloc] init];
        cfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
        if (function_name && function_name[0] != '\0') {
            if (@available(macOS 15.0, iOS 18.0, *)) {
                cfg.functionName = [NSString stringWithUTF8String:function_name];
            } else {
                throw std::runtime_error(tag_str + ": multi-function MLComputePlan requires macOS 15.0+ or iOS 18.0+");
            }
        }
        auto cb = std::make_shared<std::function<void(std::optional<CoreMLPlanStats>, std::string)>>(
            std::move(completion));
        [MLComputePlan loadContentsOfURL:url
                           configuration:cfg
                       completionHandler:^(MLComputePlan *_Nullable plan, NSError *_Nullable err) {
                           if (!plan) {
                               (*cb)(std::nullopt,
                                     tag_str + ": MLComputePlan failed for " + path_label + ": " + ns_error_str(err));
                               return;
                           }
                           MLModelStructureProgram *program = plan.modelStructure.program;
                           if (!program) {
                               (*cb)(std::nullopt, tag_str + ": expected MLProgram model structure");
                               return;
                           }
                           NSString *fn_key = [NSString stringWithUTF8String:fn_str.c_str()];
                           MLModelStructureProgramFunction *main_fn = program.functions[fn_key];
                           if (!main_fn) {
                               (*cb)(std::nullopt, tag_str + ": missing function '" + fn_str + "' in MLProgram");
                               return;
                           }
                           CoreMLPlanStats stats{};
                           auto walk_block = [&](auto &self_fn, MLModelStructureProgramBlock *block) -> void {
                               for (MLModelStructureProgramOperation *op in block.operations) {
                                   MLComputePlanDeviceUsage *usage = [plan computeDeviceUsageForMLProgramOperation:op];
                                   if (usage) {
                                       ++stats.total_ops;
                                       id<MLComputeDeviceProtocol> dev = usage.preferredComputeDevice;
                                       if ([dev isKindOfClass:[MLNeuralEngineComputeDevice class]]) {
                                           ++stats.ane_ops;
                                           MLNeuralEngineComputeDevice *ane_dev = (MLNeuralEngineComputeDevice *)dev;
                                           if (ane_dev.totalCoreCount > 0 &&
                                               size_t(ane_dev.totalCoreCount) > stats.ane_cores)
                                               stats.ane_cores = size_t(ane_dev.totalCoreCount);
                                       } else if ([dev isKindOfClass:[MLCPUComputeDevice class]]) {
                                           ++stats.cpu_ops;
                                       } else if ([dev isKindOfClass:[MLGPUComputeDevice class]]) {
                                           ++stats.gpu_ops;
                                       }
                                   }
                                   for (MLModelStructureProgramBlock *sub in op.blocks)
                                       self_fn(self_fn, sub);
                               }
                           };
                           walk_block(walk_block, main_fn.block);
                           (*cb)(stats, {});
                       }];
    } else {
        throw std::runtime_error(std::string(tag) + ": MLComputePlan requires macOS 14.4+ or iOS 17.4+");
    }
}

inline CoreMLPlanStats inspect_mlmodelc_plan_sync(const std::filesystem::path &mlmodelc, const char *tag,
                                                  int64_t timeout_sec, const std::string &timeout_label,
                                                  const char *function_name = nullptr) {
    struct Outcome {
        std::atomic<bool> claimed{false};
        std::optional<CoreMLPlanStats> stats;
        std::string error;
    };
    auto box = std::make_shared<Outcome>();
    dispatch_group_t group = dispatch_group_create();
    dispatch_group_enter(group);
    try {
        inspect_mlmodelc_plan_async(mlmodelc, tag,
                                    [box, group](std::optional<CoreMLPlanStats> stats, std::string err) {
                                        if (!box->claimed.exchange(true, std::memory_order_acq_rel)) {
                                            box->stats = stats;
                                            box->error = std::move(err);
                                        }
                                        dispatch_group_leave(group);
                                    },
                                    function_name);
    } catch (...) {
        dispatch_group_leave(group);
        throw;
    }
    if (dispatch_group_wait(group, dispatch_time(DISPATCH_TIME_NOW, timeout_sec * NSEC_PER_SEC)) != 0 ||
        !box->claimed.exchange(true, std::memory_order_acq_rel)) {
        throw std::runtime_error(std::string(tag) + ": MLComputePlan timed out after " + std::to_string(timeout_sec) +
                                 " s for " + timeout_label);
    }
    if (!box->stats)
        throw std::runtime_error(box->error);
    return *box->stats;
}

} // namespace dictate::coreml
