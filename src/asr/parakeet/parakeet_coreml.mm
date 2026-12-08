#include "asr/parakeet/parakeet_coreml.hpp"

#include "asr/int8_gemv.hpp"
#include "asr/parakeet/common.hpp"

#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>
#include <algorithm>
#include <arm_neon.h>
#include <array>
#include <atomic>
#include <cmath>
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
using namespace parakeet;

const char *precision_tag(Precision precision) {
    switch (precision) {
    case Precision::q8:
        return "q8";
    case Precision::q4:
        return "q4";
    }
    throw std::invalid_argument("unknown precision");
}

std::string ns_error_str(NSError *error) {
    if (!error)
        return "unknown error";
    const char *desc = error.localizedDescription.UTF8String;
    return desc ? std::string(desc) : "unknown error";
}

// How a bundle holds the encoder: one model that takes either bucket length (EnumeratedShapes; features and masks
// in one input, the weights on disk once), or the two fixed-shape models of earlier exports.
enum class Layout : uint8_t { shared, separate };

struct EncoderFiles {
    Layout layout;
    std::optional<fs::path> t32_mlmodelc; // encoder.mlmodelc, as t112_mlmodelc, in a shared bundle
    fs::path t112_mlmodelc;
};

struct ResolvedPaths {
    EncoderFiles encoder;
    fs::path weights_path;
    fs::path vocab_path;
};

// The models in `dir` that serve `buckets`, if it holds them. For both buckets the shared model before the pair:
// the weights on disk once, and the same first load. For the large bucket alone its fixed-shape model first, which
// is one compilation where the shared model is two.
std::optional<EncoderFiles> find_encoder(const fs::path &dir, CoreMLBuckets buckets) {
    std::error_code ec;
    const fs::path shared = dir / "encoder.mlmodelc", t32 = dir / "encoder_t32.mlmodelc",
                   t112 = dir / "encoder_t112.mlmodelc";
    const bool has_shared = fs::is_directory(shared, ec), has_t32 = fs::is_directory(t32, ec),
               has_t112 = fs::is_directory(t112, ec);
    const auto separate = [&] {
        return EncoderFiles{Layout::separate, has_t32 ? std::optional<fs::path>(t32) : std::nullopt, t112};
    };
    switch (buckets) {
    case CoreMLBuckets::both:
        if (has_shared)
            return EncoderFiles{Layout::shared, shared, shared};
        if (has_t32 && has_t112)
            return separate();
        return std::nullopt;
    case CoreMLBuckets::large_only:
        if (has_t112)
            return separate();
        if (has_shared)
            return EncoderFiles{Layout::shared, shared, shared};
        return std::nullopt;
    }
    throw std::invalid_argument("unknown bucket set");
}

ResolvedPaths resolve_coreml_paths(const std::string &model_dir, Precision precision, CoreMLBuckets buckets) {
    const std::string tag = precision_tag(precision);
    const fs::path root(model_dir);
    const fs::path sub = root / ("coreml_" + tag);

    // The precision's own directory before the model directory itself.
    fs::path bundle_dir = sub;
    std::optional<EncoderFiles> encoder = find_encoder(sub, buckets);
    if (!encoder) {
        bundle_dir = root;
        encoder = find_encoder(root, buckets);
    }
    if (!encoder) {
        // Half of a pair names the model that is missing; otherwise the model a fresh export writes.
        std::error_code ec;
        fs::path missing = sub / "encoder.mlmodelc";
        for (const fs::path &cand : {sub, root}) {
            const bool t32 = fs::is_directory(cand / "encoder_t32.mlmodelc", ec);
            const bool t112 = fs::is_directory(cand / "encoder_t112.mlmodelc", ec);
            if (t32 != t112) {
                missing = cand / (t32 ? "encoder_t112.mlmodelc" : "encoder_t32.mlmodelc");
                break;
            }
        }
        throw std::runtime_error("parakeet-coreml: missing " + missing.string() +
                                 "; export CoreML models with: uv run --script export/parakeet_coreml.py --precision " + tag +
                                 " --model \"" + model_dir + "\"");
    }

    fs::path weights_path;
    std::error_code ec;
    for (const fs::path &cand : {bundle_dir / "cpu_head.safetensors", root / "cpu_head.safetensors",
                                 root / "model.safetensors", bundle_dir / "model.safetensors"}) {
        if (fs::is_regular_file(cand, ec)) {
            weights_path = cand;
            break;
        }
    }
    if (weights_path.empty()) {
        throw std::runtime_error("parakeet-coreml: missing " + (bundle_dir / "cpu_head.safetensors").string() +
                                 " (or model.safetensors); run: uv run --script export/parakeet_coreml.py --precision " + tag +
                                 " --model \"" + model_dir + "\"");
    }

    fs::path vocab_path = bundle_dir / "tokenizer.vocab";
    if (!fs::is_regular_file(vocab_path, ec) && fs::is_regular_file(root / "tokenizer.vocab", ec))
        vocab_path = root / "tokenizer.vocab";

    return {std::move(*encoder), weights_path, vocab_path};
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
        throw std::runtime_error("parakeet-coreml: posix_memalign failed");
    std::memset(ptr, 0, alloc_bytes);
    NSError *error = nil;
    MLMultiArray *arr = [[MLMultiArray alloc] initWithDataPointer:ptr
                                                            shape:shape
                                                         dataType:MLMultiArrayDataTypeFloat16
                                                          strides:strides
                                                      deallocator:^(void *bytes) { std::free(bytes); }
                                                            error:&error];
    if (!arr) {
        std::free(ptr);
        throw std::runtime_error("parakeet-coreml: failed to create MLMultiArray: " + ns_error_str(error));
    }
    return {arr, static_cast<float16_t *>(ptr)};
}

MLModel *load_coreml_model(const fs::path &mlmodelc_path) {
    NSString *ns_path = [NSString stringWithUTF8String:mlmodelc_path.c_str()];
    NSURL *url = [NSURL fileURLWithPath:ns_path isDirectory:YES];
    MLModelConfiguration *cfg = [[MLModelConfiguration alloc] init];
    cfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
    NSError *error = nil;
    MLModel *model = [MLModel modelWithContentsOfURL:url configuration:cfg error:&error];
    if (!model) {
        throw std::runtime_error("parakeet-coreml: failed to load " + mlmodelc_path.string() + ": " +
                                 ns_error_str(error));
    }
    return model;
}

// One bucket length of the encoder with its own model instance and buffers. A shared bundle is loaded once per
// bucket all the same: an instance asked for the other length recompiles for it (35 ms per switch measured on an M4
// Max, where the pass itself takes 13 ms), an instance kept at one length never does, and both map the same weight
// file.
struct CoreMLBucket {
    int cap = 0;
    MLModel *model = nil;
    // The features [d_model][cap] and the two masks [1][cap]: three arrays for a fixed-shape model, or the channels
    // [0, d_model), d_model and d_model + 1 of the one input a shared model takes (in_attn and in_valid are in_x).
    MLMultiArray *in_x = nil;
    MLMultiArray *in_attn = nil;
    MLMultiArray *in_valid = nil;
    float16_t *in_x_ptr = nullptr;
    float16_t *in_attn_ptr = nullptr;
    float16_t *in_valid_ptr = nullptr;
    int attn_channel = 0, valid_channel = 0;
    MLMultiArray *out_enc = nil;
    float16_t *out_enc_ptr = nullptr;
    MLDictionaryFeatureProvider *inputs = nil;
    MLPredictionOptions *options = nil;
    // What the input buffers hold, so a call rewrites only what changed. The buffers start zeroed.
    int last_mask_t = -1;   // valid_t both masks are written for; -1: not written yet
    int last_x_valid_t = 0; // columns [last_x_valid_t, cap) of in_x are zero
};

CoreMLBucket make_bucket(const fs::path &mlmodelc_path, int cap, Layout layout) {
    CoreMLBucket b{};
    b.cap = cap;
    b.model = load_coreml_model(mlmodelc_path);
    const bool shared = layout == Layout::shared;
    // The file name chose the layout; the model has to agree, or its inputs would be fed the wrong arrays.
    if ((b.model.modelDescription.inputDescriptionsByName[@"packed"] != nil) != shared)
        throw std::runtime_error("parakeet-coreml: " + mlmodelc_path.string() +
                                 (shared ? " is not a shared-bucket encoder (no 'packed' input)"
                                         : " is a shared-bucket encoder; name it encoder.mlmodelc"));
    const Fp16Backing x_back = make_fp16_array(shared ? d_model + 2 : d_model, cap);
    b.in_x = x_back.array;
    b.in_x_ptr = x_back.ptr;
    if (shared) {
        b.in_attn = b.in_x;
        b.in_valid = b.in_x;
        b.in_attn_ptr = b.in_x_ptr;
        b.in_valid_ptr = b.in_x_ptr;
    } else {
        const Fp16Backing attn_back = make_fp16_array(1, cap);
        const Fp16Backing valid_back = make_fp16_array(1, cap);
        b.in_attn = attn_back.array;
        b.in_attn_ptr = attn_back.ptr;
        b.in_valid = valid_back.array;
        b.in_valid_ptr = valid_back.ptr;
    }
    b.attn_channel = shared ? d_model : 0;
    b.valid_channel = shared ? d_model + 1 : 0;
    const Fp16Backing out_back = make_fp16_array(joint_dim, cap);
    b.out_enc = out_back.array;
    b.out_enc_ptr = out_back.ptr;
    NSError *error = nil;
    NSDictionary<NSString *, id> *features =
        shared ? @{@"packed" : b.in_x} : @{@"x" : b.in_x, @"attn_mask" : b.in_attn, @"valid_mask" : b.in_valid};
    b.inputs = [[MLDictionaryFeatureProvider alloc] initWithDictionary:features error:&error];
    if (!b.inputs)
        throw std::runtime_error("parakeet-coreml: failed to create feature provider: " + ns_error_str(error));
    b.options = [[MLPredictionOptions alloc] init];
    b.options.outputBackings = @{@"enc" : b.out_enc};
    return b;
}

// Writes planar_x [d_model][valid_t] directly into contiguous page-aligned [d_model][cap] backing memory.
void write_input_x_fast(float16_t *dst, const float *planar_x, int valid_t, int dirty_t, int cap) {
    const size_t c_stride = size_t(cap);
    for (int c = 0; c < d_model; ++c) {
        float16_t *row = dst + size_t(c) * c_stride;
        if (!to_f16(planar_x + size_t(c) * size_t(valid_t), row, size_t(valid_t)))
            throw std::runtime_error("parakeet-coreml: stem activation overflows FP16");
        if (valid_t < dirty_t)
            std::memset(row + valid_t, 0, sizeof(float16_t) * size_t(dirty_t - valid_t));
    }
}

void write_mask_fast(float16_t *base, int channel, float16_t active_val, float16_t pad_val, int valid_t, int cap) {
    float16_t *dst = base + size_t(channel) * size_t(cap);
    std::fill_n(dst, valid_t, active_val);
    std::fill_n(dst + valid_t, cap - valid_t, pad_val);
}

// Copies the first valid_t frames of the planar [joint_dim][cap] output into row-major enc_row [valid_t][joint_dim]
// and throws unless all of them are finite.
void read_output_enc(MLMultiArray *arr, int valid_t, std::vector<float> &enc_row) {
    if (arr.dataType != MLMultiArrayDataTypeFloat16)
        throw std::runtime_error("parakeet-coreml: expected Float16 enc output dtype");
    NSArray<NSNumber *> *strides = arr.strides;
    if (strides.count != 4)
        throw std::runtime_error("parakeet-coreml: unexpected enc output strides rank");
    const size_t c_stride = size_t(strides[1].integerValue);
    const size_t w_stride = size_t(strides[3].integerValue);
    enc_row.resize(size_t(valid_t) * size_t(joint_dim));
    float *const dst = enc_row.data();

    __block const char *failure = nullptr;
    [arr getBytesWithHandler:^(const void *bytes, NSInteger size) {
        const size_t needed = (size_t(joint_dim - 1) * c_stride + size_t(valid_t - 1) * w_stride + 1) * sizeof(float16_t);
        if (size < 0 || size_t(size) < needed) {
            failure = "parakeet-coreml: enc output buffer too small";
            return;
        }
        const auto *src = static_cast<const float16_t *>(bytes);
        bool finite = false;
        if (w_stride == 1) {
            finite = transpose_planar_f16_to_row_checked(src, c_stride, size_t(joint_dim), size_t(valid_t), dst);
        } else {
            for (int c = 0; c < joint_dim; ++c) {
                const size_t row = size_t(c) * c_stride;
                for (int t = 0; t < valid_t; ++t) {
                    dst[size_t(t) * size_t(joint_dim) + size_t(c)] = float(src[row + size_t(t) * w_stride]);
                }
            }
            finite = all_finite(dst, size_t(valid_t) * size_t(joint_dim));
        }
        if (!finite)
            failure = "non-finite CoreML ANE encoder output";
    }];
    if (failure)
        throw std::runtime_error(failure);
}

// The lengths a model enumerates for its 'packed' input; none for a fixed-shape model.
std::vector<int> enumerated_lengths(MLModelDescription *description) {
    MLMultiArrayShapeConstraint *sc = description.inputDescriptionsByName[@"packed"].multiArrayConstraint.shapeConstraint;
    std::vector<int> lengths;
    if (!sc || sc.type != MLMultiArrayShapeConstraintTypeEnumerated)
        return lengths;
    for (NSArray<NSNumber *> *shape in sc.enumeratedShapes) {
        if (shape.count == 4)
            lengths.push_back(shape[3].intValue);
    }
    return lengths;
}

// The same from the model on disk, without loading it: 3 ms where a cached load takes 140 ms (q4 on an M4 Max). No
// value before macOS 15 and iOS 18, where only a loaded model has a description.
std::optional<std::vector<int>> enumerated_lengths_on_disk(const fs::path &mlmodelc_path) {
    if (@available(macOS 15.0, iOS 18.0, *)) {
        NSString *ns_path = [NSString stringWithUTF8String:mlmodelc_path.c_str()];
        NSError *asset_error = nil;
        MLModelAsset *asset = [MLModelAsset modelAssetWithURL:[NSURL fileURLWithPath:ns_path isDirectory:YES]
                                                        error:&asset_error];
        if (!asset)
            throw std::runtime_error("parakeet-coreml: failed to load " + mlmodelc_path.string() + ": " +
                                     ns_error_str(asset_error));
        __block MLModelDescription *description = nil;
        __block NSError *description_error = nil;
        dispatch_group_t described = dispatch_group_create();
        dispatch_group_enter(described);
        [asset modelDescriptionWithCompletionHandler:^(MLModelDescription *_Nullable d, NSError *_Nullable e) {
            description = d;
            description_error = e;
            dispatch_group_leave(described);
        }];
        dispatch_group_wait(described, DISPATCH_TIME_FOREVER);
        if (!description)
            throw std::runtime_error("parakeet-coreml: failed to load " + mlmodelc_path.string() + ": " +
                                     ns_error_str(description_error));
        return enumerated_lengths(description);
    }
    return std::nullopt;
}

struct LoadedCoreML {
    MelFrontend mel;
    CpuHead head;
    std::optional<CoreMLBucket> small;  // absent: larger bucket takes short windows
    std::optional<CoreMLBucket> medium; // present for 3-bucket shared encoder.mlmodelc (T=64)
    CoreMLBucket large;
    std::vector<std::string> pieces;
};

LoadedCoreML load_coreml(const std::string &model_dir, Precision precision, CoreMLBuckets buckets) {
    @autoreleasepool {
        const ResolvedPaths paths = resolve_coreml_paths(model_dir, precision, buckets);
        // A shared model gets an instance for the medium length only if it enumerates that length: an instance of
        // a model of two lengths would be a third load, of a model that then never runs. The model on disk says so
        // before anything is loaded, which keeps the medium load beside the others; where it cannot, the loaded
        // large bucket says so and the medium load follows it. This throws before any task holds this frame.
        const std::optional<std::vector<int>> lengths_on_disk =
            paths.encoder.layout == Layout::shared ? enumerated_lengths_on_disk(paths.encoder.t112_mlmodelc)
                                                   : std::optional<std::vector<int>>(std::vector<int>{});
        // The CPU head (87 MB read and quantized) and the CoreML models load independently, so they load side by
        // side: the head and the smaller buckets, where present, on GCD workers, the large bucket here. Side by
        // side saves no compilation, which the system does one model at a time, only the 60 ms of a cached load. A
        // block must not leak a C++ exception into GCD, and this frame must outlive the blocks that write into it,
        // so every task records its failure and the group is always waited for. A failed load then releases whatever
        // the other tasks loaded as the locals go out of scope. Of several failures the encoder's is reported.
        CpuHead head;
        std::optional<CoreMLBucket> small;
        std::optional<CoreMLBucket> medium;
        CoreMLBucket large;
        std::array<std::exception_ptr, 4> errors; // large, small, medium, head
        const ResolvedPaths *const p = &paths;
        CpuHead *const head_out = &head;
        std::optional<CoreMLBucket> *const small_out = &small;
        std::optional<CoreMLBucket> *const medium_out = &medium;
        std::exception_ptr *const error_out = errors.data();
        dispatch_group_t group = dispatch_group_create();
        dispatch_queue_t queue = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
        dispatch_group_async(group, queue, ^{
            try {
                *head_out = load_cpu_head(p->weights_path.string());
            } catch (...) {
                error_out[3] = std::current_exception();
            }
        });
        switch (buckets) {
        case CoreMLBuckets::both:
            dispatch_group_async(group, queue, ^{
                @autoreleasepool {
                    try {
                        // find_encoder() returns no pair without its encoder_t32.
                        *small_out = make_bucket(p->encoder.t32_mlmodelc.value(), bucket_small, p->encoder.layout);
                    } catch (...) {
                        error_out[1] = std::current_exception();
                    }
                }
            });
            if (lengths_on_disk && coreml_loads_medium_bucket(buckets, *lengths_on_disk)) {
                dispatch_group_async(group, queue, ^{
                    @autoreleasepool {
                        try {
                            *medium_out = make_bucket(p->encoder.t112_mlmodelc, bucket_medium, Layout::shared);
                        } catch (...) {
                            error_out[2] = std::current_exception();
                        }
                    }
                });
            }
            break;
        case CoreMLBuckets::large_only:
            break;
        }
        try {
            large = make_bucket(paths.encoder.t112_mlmodelc, bucket_large, paths.encoder.layout);
            if (!lengths_on_disk &&
                coreml_loads_medium_bucket(buckets, enumerated_lengths(large.model.modelDescription)))
                medium = make_bucket(paths.encoder.t112_mlmodelc, bucket_medium, Layout::shared);
        } catch (...) {
            errors[0] = std::current_exception();
        }
        dispatch_group_wait(group, DISPATCH_TIME_FOREVER);
        for (const auto &error : errors)
            if (error)
                std::rethrow_exception(error);
        return LoadedCoreML{
            MelFrontend{},
            std::move(head),
            std::move(small),
            std::move(medium),
            std::move(large),
            read_pieces(paths.vocab_path.string()),
        };
    }
}

class ParakeetCoreML final : public ParakeetBackend {
    MelFrontend mel_;
    Subsampling sub_;
    std::optional<CoreMLBucket> small_;
    std::optional<CoreMLBucket> medium_;
    CoreMLBucket large_;
    MelScratch mel_scratch_;
    Subsampling::Scratch sub_scratch_;
    std::vector<float> enc_row_;

    explicit ParakeetCoreML(LoadedCoreML &&loaded)
        : ParakeetBackend(std::move(loaded.head.decoder), std::move(loaded.pieces)), mel_(std::move(loaded.mel)),
          sub_(std::move(loaded.head.sub)), small_(std::move(loaded.small)), medium_(std::move(loaded.medium)),
          large_(std::move(loaded.large)),
          enc_row_(size_t(bucket_large) * size_t(joint_dim), 0.f) {}

  protected:
    size_t max_chunk_samples() const override { return ane_max_chunk_samples; }

    int encode_piece(const float *samples, size_t n, const float *&enc_out) override {
        if (n < size_t(n_fft))
            return 0;
        const auto t0 = Clock::now();
        int mel_frames = 0;
        const auto &mel = mel_.compute(samples, int(n), mel_frames, mel_scratch_);
        int valid_t = 0;
        const auto &planar_x = sub_.run(mel.data(), mel_frames, sub_scratch_, valid_t);
        const auto t1 = Clock::now();
        if (valid_t <= 0)
            return 0;
        if (valid_t > bucket_large)
            throw std::runtime_error("parakeet-coreml: chunk exceeded bucket capacity");

        CoreMLBucket &b = (small_ && valid_t <= bucket_small)     ? *small_
                          : (medium_ && valid_t <= bucket_medium) ? *medium_
                                                                  : large_;

        @autoreleasepool {
            // A failed write leaves columns up to the larger extent in an unknown state, so that is what is recorded
            // until the write has succeeded.
            const int dirty_t = std::max(valid_t, b.last_x_valid_t);
            b.last_x_valid_t = dirty_t;
            write_input_x_fast(b.in_x_ptr, planar_x.data(), valid_t, dirty_t, b.cap);
            b.last_x_valid_t = valid_t;
            if (valid_t != b.last_mask_t) {
                b.last_mask_t = -1;
                write_mask_fast(b.in_attn_ptr, b.attn_channel, float16_t(0.f), float16_t(-1e4f), valid_t, b.cap);
                write_mask_fast(b.in_valid_ptr, b.valid_channel, float16_t(1.f), float16_t(0.f), valid_t, b.cap);
                b.last_mask_t = valid_t;
            }

            NSError *error = nil;
            id<MLFeatureProvider> out_provider = [b.model predictionFromFeatures:b.inputs
                                                                         options:b.options
                                                                           error:&error];
            if (!out_provider)
                throw std::runtime_error("parakeet-coreml: prediction failed: " + ns_error_str(error));

            MLMultiArray *out_arr = [out_provider featureValueForName:@"enc"].multiArrayValue;
            if (!out_arr)
                throw std::runtime_error("parakeet-coreml: missing 'enc' output feature");
            if (out_arr == b.out_enc && b.out_enc_ptr != nullptr) {
                enc_row_.resize(size_t(valid_t) * size_t(joint_dim));
                if (!transpose_planar_f16_to_row_checked(b.out_enc_ptr, size_t(b.cap), size_t(joint_dim),
                                                         size_t(valid_t), enc_row_.data()))
                    throw std::runtime_error("non-finite CoreML ANE encoder output");
            } else {
                read_output_enc(out_arr, valid_t, enc_row_);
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
    ParakeetCoreML(const std::string &model_dir, Precision precision, CoreMLBuckets buckets)
        : ParakeetCoreML(load_coreml(model_dir, precision, buckets)) {}

    const char *encoder_device() const override { return "ANE (CoreML)"; }
};

} // namespace

bool coreml_loads_medium_bucket(CoreMLBuckets buckets, const std::vector<int> &enumerated_t) {
    switch (buckets) {
    case CoreMLBuckets::both:
        return std::find(enumerated_t.begin(), enumerated_t.end(), bucket_medium) != enumerated_t.end();
    case CoreMLBuckets::large_only:
        return false;
    }
    throw std::invalid_argument("unknown bucket set");
}

std::unique_ptr<Transcriber> make_parakeet_coreml_transcriber(const std::string &model_dir, Precision precision,
                                                              CoreMLBuckets buckets) {
    return std::make_unique<ParakeetCoreML>(model_dir, precision, buckets);
}

void inspect_parakeet_coreml_plan_async(
    const std::string &model_dir, Precision precision, const std::string &bucket,
    std::function<void(std::optional<CoreMLPlanStats>, std::string)> completion) {
    if (bucket != "encoder" && bucket != "encoder_t32" && bucket != "encoder_t112")
        throw std::invalid_argument("parakeet-coreml: unknown bucket '" + bucket +
                                    "' (encoder, encoder_t32, or encoder_t112)");
    if (@available(macOS 14.4, iOS 17.4, *)) {
        @autoreleasepool {
            const CoreMLBuckets lookup = bucket == "encoder_t112" ? CoreMLBuckets::large_only : CoreMLBuckets::both;
            const EncoderFiles encoder = resolve_coreml_paths(model_dir, precision, lookup).encoder;
            fs::path mlmodelc;
            if (bucket == "encoder") {
                if (encoder.layout != Layout::shared)
                    throw std::runtime_error("parakeet-coreml: no encoder.mlmodelc beside " +
                                             encoder.t112_mlmodelc.string());
                mlmodelc = encoder.t112_mlmodelc;
            } else if (bucket == "encoder_t32") {
                if (!encoder.t32_mlmodelc)
                    throw std::runtime_error("parakeet-coreml: no encoder_t32.mlmodelc beside " +
                                             encoder.t112_mlmodelc.string());
                mlmodelc = *encoder.t32_mlmodelc;
            } else {
                mlmodelc = encoder.t112_mlmodelc;
            }
            if (!fs::is_regular_file(mlmodelc / "coremldata.bin")) {
                throw std::runtime_error("parakeet-coreml: failed to load " + mlmodelc.string() +
                                         " (missing coremldata.bin)");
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
                           completionHandler:^(MLComputePlan *_Nullable plan, NSError *_Nullable error) {
                               if (!plan) {
                                   (*cb)(std::nullopt, "parakeet-coreml: MLComputePlan failed for " + path_label +
                                                           ": " + ns_error_str(error));
                                   return;
                               }
                               MLModelStructureProgram *program = plan.modelStructure.program;
                               if (!program) {
                                   (*cb)(std::nullopt, "parakeet-coreml: expected MLProgram model structure");
                                   return;
                               }
                               MLModelStructureProgramFunction *main_fn = program.functions[@"main"];
                               if (!main_fn) {
                                   (*cb)(std::nullopt, "parakeet-coreml: missing main function in MLProgram");
                                   return;
                               }
                               CoreMLPlanStats stats{};
                               auto walk_block = [&](auto &self, MLModelStructureProgramBlock *block) -> void {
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
                                           self(self, sub);
                                   }
                               };
                               walk_block(walk_block, main_fn.block);
                               (*cb)(stats, {});
                           }];
        }
    } else {
        throw std::runtime_error("parakeet-coreml: MLComputePlan requires macOS 14.4+ or iOS 17.4+");
    }
}

CoreMLPlanStats inspect_parakeet_coreml_plan(const std::string &model_dir, Precision precision,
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
        inspect_parakeet_coreml_plan_async(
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
        throw std::runtime_error("parakeet-coreml: MLComputePlan timed out after 60 s for " + bucket);
    }
    if (!box->stats)
        throw std::runtime_error(box->error);
    return *box->stats;
}

} // namespace dictate
