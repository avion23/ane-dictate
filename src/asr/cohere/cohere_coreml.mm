#include "asr/cohere/cohere_coreml.hpp"

#include "asr/cohere/cohere_cpu.hpp"

#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>
#include <algorithm>
#include <arm_neon.h>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dispatch/dispatch.h>
#include <exception>
#include <filesystem>
#include <fstream>
#include <mach/vm_page_size.h>
#include <malloc/malloc.h>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <sys/sysctl.h>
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
    std::vector<fs::path> t32_stages;
    std::vector<fs::path> t112_stages;
    fs::path weights_path;
    fs::path vocab_path;
};

size_t expected_stage_count(int enc_layers) {
    if (enc_layers <= 0)
        throw std::runtime_error("cohere-coreml: invalid enc_layers=" + std::to_string(enc_layers));
    constexpr int max_layers_per_stage = 24;
    if (enc_layers <= max_layers_per_stage)
        return 1;
    const int step = enc_layers >= 48 ? 16 : max_layers_per_stage;
    return size_t((enc_layers + step - 1) / step);
}

std::vector<fs::path> find_stage_dirs(const fs::path &dir, int cap) {
    std::error_code ec;
    const std::string suffix = "_t" + std::to_string(cap) + ".mlmodelc";
    if (fs::is_directory(dir / ("encoder_s0" + suffix), ec)) {
        std::vector<fs::path> stages;
        for (int s = 0;; ++s) {
            const fs::path cand = dir / ("encoder_s" + std::to_string(s) + suffix);
            if (!fs::is_directory(cand, ec))
                break;
            stages.push_back(cand);
        }
        return stages;
    }
    const fs::path single = dir / ("encoder_t" + std::to_string(cap) + ".mlmodelc");
    if (fs::is_directory(single, ec))
        return {single};
    return {};
}

void validate_stage_dirs(const std::vector<fs::path> &stages, int enc_layers, int cap) {
    const size_t want = expected_stage_count(enc_layers);
    if (stages.size() != want) {
        throw std::runtime_error("cohere-coreml: expected " + std::to_string(want) + " encoder stage(s) for " +
                                 std::to_string(enc_layers) + " layers (T=" + std::to_string(cap) + "), found " +
                                 std::to_string(stages.size()));
    }
    if (want == 1) {
        const std::string want_name = "encoder_t" + std::to_string(cap) + ".mlmodelc";
        if (stages[0].filename().string() != want_name) {
            throw std::runtime_error("cohere-coreml: expected single-stage " + want_name + " for " +
                                     std::to_string(enc_layers) + " layers, found " + stages[0].filename().string());
        }
    }
}

CohereResolvedPaths resolve_cohere_paths(const std::string &model_dir, Precision precision, CoreMLBuckets buckets) {
    const std::string tag = precision_tag(precision);
    const fs::path root(model_dir);
    const fs::path sub = root / ("coreml_" + tag);
    std::error_code ec;

    fs::path bundle_dir = sub;
    std::vector<fs::path> t112 = find_stage_dirs(bundle_dir, bucket_large);
    if (t112.empty()) {
        t112 = find_stage_dirs(root, bucket_large);
        if (!t112.empty()) {
            bundle_dir = root;
        } else {
            throw std::runtime_error(
                "cohere-coreml: missing " + (sub / "encoder_t112.mlmodelc").string() +
                " (or encoder_s0_t112.mlmodelc); export with: uv run --script export/cohere_coreml.py --precision " +
                tag + " --buckets 112 --model \"" + model_dir + "\"");
        }
    }

    std::vector<fs::path> t32;
    if (buckets == CoreMLBuckets::both) {
        t32 = find_stage_dirs(bundle_dir, bucket_small);
        if (t32.size() != t112.size())
            t32.clear();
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

    return {std::move(t32), std::move(t112), std::move(weights_path), std::move(vocab_path)};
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

struct CohereStageUnit {
    MLModel *model = nil;
    MLDictionaryFeatureProvider *inputs = nil;
    MLPredictionOptions *options = nil;
    MLMultiArray *expected_out = nil;
    float16_t *expected_out_ptr = nullptr;
    bool has_attn_mask = true;
};

struct CohereBucketChain {
    int cap = 0;
    int enc_hidden = 768;
    bool any_attn_mask = false;
    std::vector<Fp16Backing> io_bufs; // 2 ping-pong planar [1, enc_hidden, 1, cap] buffers
    Fp16Backing in_attn{};
    Fp16Backing in_valid{};
    std::vector<CohereStageUnit> stages;
    int last_mask_t = -1;
    int last_x_valid_t = 0;
};

void write_mask(float16_t *dst, float16_t active_val, float16_t pad_val, int valid_t, int cap);
void copy_planar_f16_fallback(MLMultiArray *arr, int enc_hidden, int cap, float16_t *dst_planar);

// Lightweight 1-shot ANE warmup pass at load so the first user utterance pays steady-state ANE latency instead of
// first-dispatch E5RT/ANE wake overhead. Uses existing ping-pong buffers (0 extra RAM).
void warmup_cohere_chain(CohereBucketChain &b) {
    @autoreleasepool {
        if (b.any_attn_mask && b.in_attn.ptr)
            write_mask(b.in_attn.ptr, float16_t(0.f), float16_t(-1e4f), 1, b.cap);
        write_mask(b.in_valid.ptr, float16_t(1.f), float16_t(0.f), 1, b.cap);
        b.last_mask_t = 1;

        const size_t k_cnt = b.stages.size();
        for (size_t k = 0; k < k_cnt; ++k) {
            CohereStageUnit &u = b.stages[k];
            NSError *err = nil;
            id<MLFeatureProvider> out_provider = [u.model predictionFromFeatures:u.inputs options:u.options error:&err];
            if (!out_provider)
                throw std::runtime_error("cohere-coreml: warmup prediction failed at stage " + std::to_string(k) +
                                         ": " + ns_error_str(err));
            MLMultiArray *out_arr = [out_provider featureValueForName:@"enc_final"].multiArrayValue;
            if (!out_arr)
                throw std::runtime_error("cohere-coreml: warmup missing 'enc_final' output feature");
            if (k + 1 < k_cnt && out_arr != u.expected_out)
                copy_planar_f16_fallback(out_arr, b.enc_hidden, b.cap, u.expected_out_ptr);
        }
        // When k_cnt >= 2, stage 1 overwrote io_bufs[0] across [0..cap), so mark full cap dirty for next write_input_x.
        b.last_x_valid_t = (k_cnt >= 2) ? b.cap : 0;
    }
}

#if TARGET_OS_IPHONE
std::string os_build_version() {
    char buf[128]{};
    size_t sz = sizeof(buf) - 1;
    if (sysctlbyname("kern.osversion", buf, &sz, nullptr, 0) != 0 || sz == 0)
        return "unknown";
    buf[sz] = '\0';
    return std::string(buf);
}

std::string stage_cache_fingerprint(const std::vector<fs::path> &stage_paths) {
    std::ostringstream oss;
    oss << "os=" << os_build_version() << ";k=" << stage_paths.size();
    for (const fs::path &sp : stage_paths) {
        oss << ";p=" << sp.string();
        for (const char *rel : {"coremldata.bin", "model.mil", "weights/weight.bin"}) {
            struct stat st {};
            const fs::path f = sp / rel;
            if (::stat(f.c_str(), &st) == 0)
                oss << "|" << rel << ":" << st.st_size << ":" << st.st_mtimespec.tv_sec << "." << st.st_mtimespec.tv_nsec;
        }
    }
    return oss.str();
}

uint64_t fnv1a_64(const std::string &s) noexcept {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s) {
        h ^= uint64_t(c);
        h *= 1099511628211ULL;
    }
    return h;
}

fs::path warm_stamp_path(const std::string &fingerprint) {
    NSArray<NSString *> *dirs = NSSearchPathForDirectoriesInDomains(NSCachesDirectory, NSUserDomainMask, YES);
    if (dirs.count == 0)
        return {};
    char hex[32];
    std::snprintf(hex, sizeof(hex), "%016llx", static_cast<unsigned long long>(fnv1a_64(fingerprint)));
    return fs::path(dirs.firstObject.UTF8String) / (std::string("ane-dictate-e5rt-warm-") + hex + ".stamp");
}

bool has_warm_stamp(const fs::path &stamp_path, const std::string &fingerprint) {
    if (stamp_path.empty())
        return false;
    std::ifstream in(stamp_path, std::ios::binary);
    if (!in)
        return false;
    const std::string got((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    return got == fingerprint;
}

void write_warm_stamp(const fs::path &stamp_path, const std::string &fingerprint) {
    if (stamp_path.empty())
        return;
    std::error_code ec;
    const fs::path tmp = stamp_path.string() + ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out)
            return;
        out.write(fingerprint.data(), std::streamsize(fingerprint.size()));
        if (!out.good())
            return;
    }
    fs::rename(tmp, stamp_path, ec);
    if (ec)
        fs::remove(tmp, ec);
}

void probe_compile_stages(const std::vector<fs::path> &stage_paths, size_t start_idx) {
    for (size_t j = start_idx; j < stage_paths.size(); ++j) {
        @autoreleasepool {
            MLModel *warm = load_coreml_model(stage_paths[j]);
            (void)warm;
        }
        malloc_zone_pressure_relief(nullptr, 0);
    }
}
#endif

CohereStageUnit make_stage_unit(MLModel *model, CohereBucketChain &chain, size_t k) {
    CohereStageUnit u{};
    u.model = model;
    u.has_attn_mask = (u.model.modelDescription.inputDescriptionsByName[@"attn_mask"] != nil);
    if (u.has_attn_mask)
        chain.any_attn_mask = true;
    NSMutableDictionary<NSString *, id> *feat_dict = [NSMutableDictionary dictionaryWithCapacity:3];
    feat_dict[@"x"] = chain.io_bufs[k % 2].array;
    feat_dict[@"valid_mask"] = chain.in_valid.array;
    if (u.has_attn_mask)
        feat_dict[@"attn_mask"] = chain.in_attn.array;
    NSError *err = nil;
    u.inputs = [[MLDictionaryFeatureProvider alloc] initWithDictionary:feat_dict error:&err];
    if (!u.inputs)
        throw std::runtime_error("cohere-coreml: failed to create feature provider: " + ns_error_str(err));
    u.expected_out = chain.io_bufs[(k + 1) % 2].array;
    u.expected_out_ptr = chain.io_bufs[(k + 1) % 2].ptr;
    u.options = [[MLPredictionOptions alloc] init];
    u.options.outputBackings = @{@"enc_final" : u.expected_out};
    return u;
}

CohereBucketChain make_cohere_chain(const std::vector<fs::path> &stage_paths, int cap, int enc_hidden) {
    if (stage_paths.empty())
        throw std::invalid_argument("cohere-coreml: empty stage_paths");
    CohereBucketChain chain{};
    chain.cap = cap;
    chain.enc_hidden = enc_hidden;
    const size_t k_cnt = stage_paths.size();
    chain.io_bufs.resize(2);
    chain.io_bufs[0] = make_fp16_array(enc_hidden, cap);
    chain.io_bufs[1] = make_fp16_array(enc_hidden, cap);
    chain.in_valid = make_fp16_array(1, cap);
    chain.in_attn = make_fp16_array(1, cap);
    chain.stages.resize(k_cnt);

#if TARGET_OS_IPHONE
    // On cold first-time compilation (OS update, model update, or recovery after a mid-compile Jetsam kill) of
    // multi-stage (e.g. 3 x 16L 2.0B) encoders on iOS, probe-compile and immediately release every stage one at a
    // time so earlier compiled stages do not occupy wired RAM while ANECompilerService compiles a later stage.
    // On warm boots (matching cache stamp), skip the redundant probe-compile pass; if stage 0 still takes >= 1500 ms
    // (silent E5RT cache eviction), drop stage 0 immediately, probe-compile remaining stages safely, and reload.
    std::string stamp_fp;
    fs::path stamp_file;
    bool assumed_warm = false;
    if (k_cnt > 1) {
        stamp_fp = stage_cache_fingerprint(stage_paths);
        stamp_file = warm_stamp_path(stamp_fp);
        assumed_warm = has_warm_stamp(stamp_file, stamp_fp);
        if (!assumed_warm)
            probe_compile_stages(stage_paths, 0);
    }
#endif

    // Load stages sequentially inside individual autoreleasepools so iOS ANECompilerService
    // never compiles more than one bounded stage in memory at a time.
    size_t start_k = 0;
#if TARGET_OS_IPHONE
    if (k_cnt > 1 && assumed_warm) {
        constexpr double cold_compile_threshold_ms = 1500.0;
        double s0_ms = 0.0;
        @autoreleasepool {
            const auto t0 = Clock::now();
            MLModel *m0 = load_coreml_model(stage_paths[0]);
            s0_ms = ms_since(t0);
            if (s0_ms < cold_compile_threshold_ms) {
                chain.stages[0] = make_stage_unit(m0, chain, 0);
                start_k = 1;
            }
        }
        malloc_zone_pressure_relief(nullptr, 0);
        if (start_k == 0) {
            std::error_code ec;
            fs::remove(stamp_file, ec);
            probe_compile_stages(stage_paths, 1);
        }
    }
#endif

    for (size_t k = start_k; k < k_cnt; ++k) {
        @autoreleasepool {
            MLModel *model = load_coreml_model(stage_paths[k]);
            chain.stages[k] = make_stage_unit(model, chain, k);
        }
        malloc_zone_pressure_relief(nullptr, 0);
    }

#if TARGET_OS_IPHONE
    if (k_cnt > 1)
        write_warm_stamp(stamp_file, stamp_fp);
#endif

    warmup_cohere_chain(chain);
    return chain;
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

void copy_planar_f16_fallback(MLMultiArray *arr, int enc_hidden, int cap, float16_t *dst_planar) {
    if (arr.dataType != MLMultiArrayDataTypeFloat16)
        throw std::runtime_error("cohere-coreml: expected Float16 intermediate stage output");
    NSArray<NSNumber *> *strides = arr.strides;
    if (strides.count != 4)
        throw std::runtime_error("cohere-coreml: unexpected intermediate stage strides rank");
    const size_t c_stride = size_t(strides[1].integerValue);
    const size_t w_stride = size_t(strides[3].integerValue);
    __block const char *failure = nullptr;
    [arr getBytesWithHandler:^(const void *bytes, NSInteger size) {
        const size_t needed = (size_t(enc_hidden - 1) * c_stride + size_t(cap - 1) * w_stride + 1) * sizeof(float16_t);
        if (size < 0 || size_t(size) < needed) {
            failure = "cohere-coreml: intermediate stage output buffer too small";
            return;
        }
        const auto *src = static_cast<const float16_t *>(bytes);
        for (int c = 0; c < enc_hidden; ++c) {
            const float16_t *srow = src + size_t(c) * c_stride;
            float16_t *drow = dst_planar + size_t(c) * size_t(cap);
            if (w_stride == 1) {
                std::memcpy(drow, srow, size_t(cap) * sizeof(float16_t));
            } else {
                for (int t = 0; t < cap; ++t)
                    drow[t] = srow[size_t(t) * w_stride];
            }
        }
    }];
    if (failure)
        throw std::runtime_error(failure);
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
    std::optional<CohereBucketChain> small;
    CohereBucketChain large;
};

LoadedCohereCoreML load_cohere_coreml(const std::string &model_dir, Precision precision, CoreMLBuckets buckets) {
    @autoreleasepool {
        const CohereResolvedPaths paths = resolve_cohere_paths(model_dir, precision, buckets);
        CohereVocab voc = load_cohere_vocab(paths.vocab_path.string());
        validate_stage_dirs(paths.t112_stages, voc.enc_layers, bucket_large);
        if (!paths.t32_stages.empty())
            validate_stage_dirs(paths.t32_stages, voc.enc_layers, bucket_small);
        const int enc_hidden = voc.enc_hidden;

        // Load CoreML ANE encoder chain(s) BEFORE mmap'ing cpu_head so peak CoreML/E5RT compilation memory never
        // overlaps with cpu_head residency.
        if (paths.t112_stages.size() > 1) {
            CohereBucketChain large = make_cohere_chain(paths.t112_stages, bucket_large, enc_hidden);
            std::optional<CohereBucketChain> small;
            if (!paths.t32_stages.empty())
                small = make_cohere_chain(paths.t32_stages, bucket_small, enc_hidden);
            malloc_zone_pressure_relief(nullptr, 0);
            CohereCpuHead head = load_cohere_cpu_head(paths.weights_path.string(), std::move(voc));
            return LoadedCohereCoreML{std::move(head), std::move(small), std::move(large)};
        }

        std::optional<CohereBucketChain> small;
        CohereBucketChain large;
        std::array<std::exception_ptr, 2> errors;

        const CohereResolvedPaths *const p = &paths;
        std::optional<CohereBucketChain> *const small_out = &small;
        std::exception_ptr *const err_out = errors.data();

        dispatch_group_t group = dispatch_group_create();
        dispatch_queue_t queue = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

        if (!paths.t32_stages.empty()) {
            dispatch_group_async(group, queue, ^{
                @autoreleasepool {
                    try {
                        *small_out = make_cohere_chain(p->t32_stages, bucket_small, enc_hidden);
                    } catch (...) {
                        err_out[1] = std::current_exception();
                    }
                }
            });
        }

        try {
            large = make_cohere_chain(paths.t112_stages, bucket_large, enc_hidden);
        } catch (...) {
            errors[0] = std::current_exception();
        }

        dispatch_group_wait(group, DISPATCH_TIME_FOREVER);
        for (const auto &e : errors)
            if (e)
                std::rethrow_exception(e);

        malloc_zone_pressure_relief(nullptr, 0);
        CohereCpuHead head = load_cohere_cpu_head(paths.weights_path.string(), std::move(voc));
        return LoadedCohereCoreML{std::move(head), std::move(small), std::move(large)};
    }
}

class CohereCoreML final : public CohereBackend {
    std::optional<CohereBucketChain> small_;
    CohereBucketChain large_;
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

        CohereBucketChain &b = (small_ && valid_t <= bucket_small) ? *small_ : large_;
        const int d_enc = b.enc_hidden;

        @autoreleasepool {
            const int dirty_t = std::max(valid_t, b.last_x_valid_t);
            b.last_x_valid_t = dirty_t;
            write_input_x(b.io_bufs[0].ptr, planar_x.data(), d_enc, valid_t, dirty_t, b.cap);
            b.last_x_valid_t = valid_t;
            if (valid_t != b.last_mask_t) {
                b.last_mask_t = -1;
                if (b.any_attn_mask && b.in_attn.ptr)
                    write_mask(b.in_attn.ptr, float16_t(0.f), float16_t(-1e4f), valid_t, b.cap);
                write_mask(b.in_valid.ptr, float16_t(1.f), float16_t(0.f), valid_t, b.cap);
                b.last_mask_t = valid_t;
            }

            MLMultiArray *final_arr = nil;
            const size_t k_cnt = b.stages.size();
            for (size_t k = 0; k < k_cnt; ++k) {
                CohereStageUnit &u = b.stages[k];
                NSError *err = nil;
                id<MLFeatureProvider> out_provider =
                    [u.model predictionFromFeatures:u.inputs options:u.options error:&err];
                if (!out_provider)
                    throw std::runtime_error("cohere-coreml: prediction failed at stage " + std::to_string(k) + ": " +
                                             ns_error_str(err));
                MLMultiArray *out_arr = [out_provider featureValueForName:@"enc_final"].multiArrayValue;
                if (!out_arr)
                    throw std::runtime_error("cohere-coreml: missing 'enc_final' output feature");
                if (k + 1 < k_cnt) {
                    if (out_arr != u.expected_out)
                        copy_planar_f16_fallback(out_arr, d_enc, b.cap, u.expected_out_ptr);
                } else {
                    final_arr = out_arr;
                }
            }
            // In ping-pong mode (k_cnt >= 2), stage 1 overwrote io_bufs[0] across [0..cap), so next call must zero
            // [valid_t..cap).
            if (k_cnt >= 2)
                b.last_x_valid_t = b.cap;

            CohereStageUnit &last_u = b.stages.back();
            if (final_arr == last_u.expected_out && last_u.expected_out_ptr != nullptr) {
                enc_row_.resize(size_t(valid_t) * size_t(d_enc));
                if (!ane_io::transpose_planar_f16_to_row_checked(last_u.expected_out_ptr, size_t(b.cap), size_t(d_enc),
                                                                 size_t(valid_t), enc_row_.data()))
                    throw std::runtime_error("cohere-coreml: non-finite CoreML ANE encoder output");
            } else {
                read_output_enc(final_arr, d_enc, valid_t, enc_row_);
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

CoreMLPlanStats inspect_single_mlmodelc_sync(const fs::path &mlmodelc) {
    if (!fs::is_regular_file(mlmodelc / "coremldata.bin"))
        throw std::runtime_error("cohere-coreml: missing coremldata.bin in " + mlmodelc.string());
    struct Outcome {
        std::atomic<bool> claimed{false};
        std::optional<CoreMLPlanStats> stats;
        std::string error;
    };
    auto box = std::make_shared<Outcome>();
    dispatch_group_t group = dispatch_group_create();
    dispatch_group_enter(group);
    const std::string path_label = mlmodelc.string();
    NSString *ns_path = [NSString stringWithUTF8String:path_label.c_str()];
    NSURL *url = [NSURL fileURLWithPath:ns_path isDirectory:YES];
    MLModelConfiguration *cfg = [[MLModelConfiguration alloc] init];
    cfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
    [MLComputePlan loadContentsOfURL:url
                       configuration:cfg
                   completionHandler:^(MLComputePlan *_Nullable plan, NSError *_Nullable err) {
                       if (!plan) {
                           if (!box->claimed.exchange(true, std::memory_order_acq_rel))
                               box->error = "cohere-coreml: MLComputePlan failed for " + path_label + ": " +
                                            ns_error_str(err);
                           dispatch_group_leave(group);
                           return;
                       }
                       MLModelStructureProgram *program = plan.modelStructure.program;
                       MLModelStructureProgramFunction *main_fn = program ? program.functions[@"main"] : nil;
                       if (!main_fn) {
                           if (!box->claimed.exchange(true, std::memory_order_acq_rel))
                               box->error = "cohere-coreml: missing main function in MLProgram";
                           dispatch_group_leave(group);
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
                       if (!box->claimed.exchange(true, std::memory_order_acq_rel))
                           box->stats = stats;
                       dispatch_group_leave(group);
                   }];
    if (dispatch_group_wait(group, dispatch_time(DISPATCH_TIME_NOW, 120LL * NSEC_PER_SEC)) != 0 ||
        !box->claimed.exchange(true, std::memory_order_acq_rel)) {
        throw std::runtime_error("cohere-coreml: MLComputePlan timed out for " + path_label);
    }
    if (!box->stats)
        throw std::runtime_error(box->error);
    return *box->stats;
}

} // namespace

std::unique_ptr<Transcriber> make_cohere_coreml_transcriber(const std::string &model_dir, Precision precision,
                                                            CoreMLBuckets buckets) {
    return std::make_unique<CohereCoreML>(model_dir, precision, buckets);
}

CoreMLPlanStats inspect_cohere_coreml_plan(const std::string &model_dir, Precision precision,
                                           const std::string &bucket) {
    if (bucket != "encoder_t32" && bucket != "encoder_t112" && bucket != "encoder")
        throw std::invalid_argument("cohere-coreml: unknown bucket '" + bucket + "'");
    if (@available(macOS 14.4, iOS 17.4, *)) {
        const CoreMLBuckets lookup = bucket == "encoder_t32" ? CoreMLBuckets::both : CoreMLBuckets::large_only;
        const CohereResolvedPaths paths = resolve_cohere_paths(model_dir, precision, lookup);
        const CohereVocab voc = load_cohere_vocab(paths.vocab_path.string());
        const std::vector<fs::path> &stages = (bucket == "encoder_t32") ? paths.t32_stages : paths.t112_stages;
        if (stages.empty())
            throw std::runtime_error("cohere-coreml: no compiled stages for " + bucket);
        validate_stage_dirs(stages, voc.enc_layers, bucket == "encoder_t32" ? bucket_small : bucket_large);
        CoreMLPlanStats total{};
        for (const fs::path &st : stages) {
            @autoreleasepool {
                const CoreMLPlanStats s = inspect_single_mlmodelc_sync(st);
                total.total_ops += s.total_ops;
                total.ane_ops += s.ane_ops;
                total.cpu_ops += s.cpu_ops;
                total.gpu_ops += s.gpu_ops;
                total.ane_cores = std::max(total.ane_cores, s.ane_cores);
            }
            malloc_zone_pressure_relief(nullptr, 0);
        }
        return total;
    }
    throw std::runtime_error("cohere-coreml: MLComputePlan requires macOS 14.4+ or iOS 17.4+");
}

void inspect_cohere_coreml_plan_async(
    const std::string &model_dir, Precision precision, const std::string &bucket,
    std::function<void(std::optional<CoreMLPlanStats>, std::string)> completion) {
    auto cb = std::make_shared<std::function<void(std::optional<CoreMLPlanStats>, std::string)>>(std::move(completion));
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        try {
            CoreMLPlanStats s = inspect_cohere_coreml_plan(model_dir, precision, bucket);
            (*cb)(s, {});
        } catch (const std::exception &e) {
            (*cb)(std::nullopt, e.what());
        }
    });
}

} // namespace dictate
