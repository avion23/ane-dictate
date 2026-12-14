#include "asr/cohere/cohere_coreml.hpp"

#include "asr/cohere/cohere_cpu.hpp"
#include "asr/coreml_runtime.hpp"

#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>
#include <algorithm>
#include <arm_neon.h>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <dispatch/dispatch.h>
#include <exception>
#include <filesystem>
#include <fstream>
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

constexpr const char *kTag = "cohere-coreml";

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

fs::path require_bundle_file(const fs::path &bundle_dir, const fs::path &root, const char *filename) {
    std::error_code ec;
    for (const fs::path &cand : {bundle_dir / filename, root / filename}) {
        if (fs::is_regular_file(cand, ec))
            return cand;
    }
    throw std::runtime_error("cohere-coreml: missing " + (bundle_dir / filename).string());
}

CohereResolvedPaths resolve_cohere_paths(const std::string &model_dir, Precision precision, CoreMLBuckets buckets) {
    const std::string tag = coreml::precision_tag(precision);
    const fs::path root(model_dir);
    const fs::path sub = root / ("coreml_" + tag);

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

    fs::path weights_path = require_bundle_file(bundle_dir, root, "cpu_head.safetensors");
    fs::path vocab_path = require_bundle_file(bundle_dir, root, "cohere_vocab.json");
    return {std::move(t32), std::move(t112), std::move(weights_path), std::move(vocab_path)};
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
    std::vector<coreml::Fp16Backing> io_bufs; // 2 ping-pong planar [1, enc_hidden, 1, cap] buffers
    coreml::Fp16Backing in_attn{};
    coreml::Fp16Backing in_valid{};
    std::vector<CohereStageUnit> stages;
    int last_mask_t = -1;
    int last_x_valid_t = 0;
};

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

MLMultiArray *run_cohere_stages(CohereBucketChain &b, const char *err_prefix) {
    MLMultiArray *final_arr = nil;
    const size_t k_cnt = b.stages.size();
    // In ping-pong mode (k_cnt >= 2), stage 1 overwrites io_bufs[0] across [0..cap). Mark the full capacity dirty
    // before prediction so a mid-chain failure cannot leave stale FP16 padding unzeroed on the next call.
    if (k_cnt >= 2)
        b.last_x_valid_t = b.cap;
    for (size_t k = 0; k < k_cnt; ++k) {
        CohereStageUnit &u = b.stages[k];
        NSError *err = nil;
        id<MLFeatureProvider> out_provider = [u.model predictionFromFeatures:u.inputs options:u.options error:&err];
        if (!out_provider)
            throw std::runtime_error(std::string(err_prefix) + " prediction failed at stage " + std::to_string(k) +
                                     ": " + coreml::ns_error_str(err));
        MLMultiArray *out_arr = [out_provider featureValueForName:@"enc_final"].multiArrayValue;
        if (!out_arr)
            throw std::runtime_error(std::string(err_prefix) + " missing 'enc_final' output feature");
        if (k + 1 < k_cnt) {
            if (out_arr != u.expected_out)
                copy_planar_f16_fallback(out_arr, b.enc_hidden, b.cap, u.expected_out_ptr);
        } else {
            final_arr = out_arr;
        }
    }
    return final_arr;
}

// Lightweight 1-shot ANE warmup pass at load so the first user utterance pays steady-state ANE latency instead of
// first-dispatch E5RT/ANE wake overhead. Uses existing ping-pong buffers (0 extra RAM).
void warmup_cohere_chain(CohereBucketChain &b) {
    @autoreleasepool {
        if (b.any_attn_mask && b.in_attn.ptr)
            coreml::write_f16_mask(b.in_attn.ptr, 0, float16_t(0.f), float16_t(-1e4f), 1, b.cap);
        coreml::write_f16_mask(b.in_valid.ptr, 0, float16_t(1.f), float16_t(0.f), 1, b.cap);
        b.last_mask_t = 1;
        b.last_x_valid_t = 0;
        (void)run_cohere_stages(b, "cohere-coreml: warmup");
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

void probe_compile_stages(const std::vector<fs::path> &stage_paths, size_t start_idx, size_t end_idx) {
    for (size_t j = start_idx; j < end_idx; ++j) {
        @autoreleasepool {
            MLModel *warm = coreml::load_model(stage_paths[j], kTag);
            (void)warm;
        }
        malloc_zone_pressure_relief(nullptr, 0);
    }
}
#endif

void bind_stage_io(CohereStageUnit &u, CohereBucketChain &chain, size_t k) {
    NSMutableDictionary<NSString *, id> *feat_dict = [NSMutableDictionary dictionaryWithCapacity:3];
    feat_dict[@"x"] = chain.io_bufs[k % 2].array;
    feat_dict[@"valid_mask"] = chain.in_valid.array;
    if (u.has_attn_mask)
        feat_dict[@"attn_mask"] = chain.in_attn.array;
    NSError *err = nil;
    u.inputs = [[MLDictionaryFeatureProvider alloc] initWithDictionary:feat_dict error:&err];
    if (!u.inputs)
        throw std::runtime_error("cohere-coreml: failed to create feature provider: " + coreml::ns_error_str(err));
    u.expected_out = chain.io_bufs[(k + 1) % 2].array;
    u.expected_out_ptr = chain.io_bufs[(k + 1) % 2].ptr;
    u.options = [[MLPredictionOptions alloc] init];
    u.options.outputBackings = @{@"enc_final" : u.expected_out};
}

void release_chain_io(CohereBucketChain &chain) noexcept {
    for (CohereStageUnit &u : chain.stages) {
        u.inputs = nil;
        u.options = nil;
        u.expected_out = nil;
        u.expected_out_ptr = nullptr;
    }
    std::vector<coreml::Fp16Backing>().swap(chain.io_bufs);
    chain.in_attn = {};
    chain.in_valid = {};
    chain.last_mask_t = -1;
    chain.last_x_valid_t = 0;
}

void ensure_chain_io(CohereBucketChain &chain) {
    if (chain.io_bufs.size() == 2)
        return;
    try {
        chain.io_bufs.resize(2);
        chain.io_bufs[0] = coreml::make_fp16_array(chain.enc_hidden, chain.cap, kTag);
        chain.io_bufs[1] = coreml::make_fp16_array(chain.enc_hidden, chain.cap, kTag);
        chain.in_valid = coreml::make_fp16_array(1, chain.cap, kTag);
        chain.in_attn = coreml::make_fp16_array(1, chain.cap, kTag);
        for (size_t k = 0; k < chain.stages.size(); ++k)
            bind_stage_io(chain.stages[k], chain, k);
        chain.last_mask_t = -1;
        chain.last_x_valid_t = 0;
    } catch (...) {
        release_chain_io(chain);
        throw;
    }
}

CohereStageUnit make_stage_unit(MLModel *model, CohereBucketChain &chain, size_t k) {
    CohereStageUnit u{};
    u.model = model;
    u.has_attn_mask = (u.model.modelDescription.inputDescriptionsByName[@"attn_mask"] != nil);
    if (chain.cap > 1 && !u.has_attn_mask) {
        throw std::runtime_error("cohere-coreml: padded encoder stage " + std::to_string(k) + " (T=" +
                                 std::to_string(chain.cap) + ") is missing required 'attn_mask' input");
    }
    if (u.has_attn_mask)
        chain.any_attn_mask = true;
    bind_stage_io(u, chain, k);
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
    chain.io_bufs[0] = coreml::make_fp16_array(enc_hidden, cap, kTag);
    chain.io_bufs[1] = coreml::make_fp16_array(enc_hidden, cap, kTag);
    chain.in_valid = coreml::make_fp16_array(1, cap, kTag);
    chain.in_attn = coreml::make_fp16_array(1, cap, kTag);
    chain.stages.resize(k_cnt);

    // Load stages sequentially inside individual autoreleasepools so iOS ANECompilerService
    // never compiles more than one bounded stage in memory at a time.
    size_t start_k = 0;
    size_t end_k = k_cnt;
#if TARGET_OS_IPHONE
    std::string stamp_fp;
    fs::path stamp_file;
    const auto probe_and_keep_last = [&](size_t first_probe) {
        if (first_probe + 1 < k_cnt)
            probe_compile_stages(stage_paths, first_probe, k_cnt - 1);
        @autoreleasepool {
            MLModel *last_model = coreml::load_model(stage_paths[k_cnt - 1], kTag);
            chain.stages[k_cnt - 1] = make_stage_unit(last_model, chain, k_cnt - 1);
        }
        malloc_zone_pressure_relief(nullptr, 0);
        end_k = k_cnt - 1;
    };
    if (k_cnt > 1) {
        stamp_fp = stage_cache_fingerprint(stage_paths);
        stamp_file = warm_stamp_path(stamp_fp);
        const bool assumed_warm = has_warm_stamp(stamp_file, stamp_fp);
        if (!assumed_warm) {
            probe_and_keep_last(0);
        } else {
            constexpr double cold_compile_threshold_ms = 1500.0;
            double s0_ms = 0.0;
            @autoreleasepool {
                const auto t0 = Clock::now();
                MLModel *m0 = coreml::load_model(stage_paths[0], kTag);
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
                probe_and_keep_last(1);
            }
        }
    }
#endif

    for (size_t k = start_k; k < end_k; ++k) {
        @autoreleasepool {
            MLModel *model = coreml::load_model(stage_paths[k], kTag);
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
        std::optional<CohereBucketChain> small;
        CohereBucketChain large;
        if (paths.t112_stages.size() > 1) {
            large = make_cohere_chain(paths.t112_stages, bucket_large, enc_hidden);
            if (!paths.t32_stages.empty())
                small = make_cohere_chain(paths.t32_stages, bucket_small, enc_hidden);
        } else {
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
        }

        malloc_zone_pressure_relief(nullptr, 0);
        CohereCpuHead head = load_cohere_cpu_head(paths.weights_path.string(), std::move(voc));
        return LoadedCohereCoreML{std::move(head), std::move(small), std::move(large)};
    }
}

class CohereCoreML final : public CohereBackend {
    std::optional<CohereBucketChain> small_;
    CohereBucketChain large_;
    std::vector<float> enc_row_;
    std::vector<float> enc_row_next_;

    struct PreparedPiece {
        CohereBucketChain *chain = nullptr;
        int valid_t = 0;
        double frontend_ms = 0.0;
    };

    explicit CohereCoreML(LoadedCohereCoreML &&loaded)
        : CohereBackend(std::move(loaded.head)), small_(std::move(loaded.small)), large_(std::move(loaded.large)),
          enc_row_(size_t(bucket_large) * size_t(large_.enc_hidden), 0.f) {}

    // Runs CPU mel + 8x Conv2D subsampler and packs FP16 IOSurface inputs/masks while no ANE stage or CPU decoder
    // is in flight (preserving ScratchShareGuard zero-RAM arena sharing and avoiding P-core GCD contention).
    PreparedPiece prepare_piece_inputs(const float *samples, size_t n) {
        if (!samples || n < size_t(2 * hop))
            return {};
        const auto t0 = Clock::now();
        int mel_frames = 0;
        const auto &mel = mel_.compute(samples, int(n), mel_frames, mel_scratch_);
        if (mel_frames <= 0)
            return {nullptr, 0, ms_since(t0)};
        int valid_t = 0;
        const auto &planar_x = sub_.run(mel.data(), mel_frames, sub_scratch_, valid_t);
        const auto t1 = Clock::now();
        const double fe_ms = ms_between(t0, t1);
        if (valid_t <= 0)
            return {nullptr, 0, fe_ms};
        if (valid_t > bucket_large)
            throw std::runtime_error("cohere-coreml: chunk exceeded encoder_t112 capacity");

        CohereBucketChain &b = (small_ && valid_t <= bucket_small) ? *small_ : large_;
        const int d_enc = b.enc_hidden;
        @autoreleasepool {
            ensure_chain_io(b);
            const int dirty_t = std::max(valid_t, b.last_x_valid_t);
            b.last_x_valid_t = dirty_t;
            coreml::write_planar_f16_input(b.io_bufs[0].ptr, planar_x.data(), d_enc, valid_t, dirty_t, b.cap,
                                           "cohere-coreml: subsampler activation overflows FP16");
            b.last_x_valid_t = valid_t;
            if (valid_t != b.last_mask_t) {
                b.last_mask_t = -1;
                if (b.any_attn_mask && b.in_attn.ptr)
                    coreml::write_f16_mask(b.in_attn.ptr, 0, float16_t(0.f), float16_t(-1e4f), valid_t, b.cap);
                coreml::write_f16_mask(b.in_valid.ptr, 0, float16_t(1.f), float16_t(0.f), valid_t, b.cap);
                b.last_mask_t = valid_t;
            }
        }
        return {&b, valid_t, fe_ms};
    }

    static double run_prepared_ane_stages(CohereBucketChain &b, int valid_t, std::vector<float> &dst_row) {
        const auto t_ane = Clock::now();
        const int d_enc = b.enc_hidden;
        @autoreleasepool {
            MLMultiArray *final_arr = run_cohere_stages(b, "cohere-coreml:");
            CohereStageUnit &last_u = b.stages.back();
            if (final_arr == last_u.expected_out && last_u.expected_out_ptr != nullptr) {
                dst_row.resize(size_t(valid_t) * size_t(d_enc));
                if (!ane_io::transpose_planar_f16_to_row_checked(last_u.expected_out_ptr, size_t(b.cap), size_t(d_enc),
                                                                 size_t(valid_t), dst_row.data()))
                    throw std::runtime_error("cohere-coreml: non-finite CoreML ANE encoder output");
            } else {
                coreml::read_planar_f16_output(final_arr, d_enc, valid_t, dst_row, kTag, "enc_final");
            }
        }
        return ms_since(t_ane);
    }

  protected:
    int encode_piece(const float *samples, size_t n, const float *&enc_out) override {
        const PreparedPiece prep = prepare_piece_inputs(samples, n);
        timing_.frontend_ms += prep.frontend_ms;
        if (!prep.chain || prep.valid_t <= 0)
            return 0;
        timing_.encoder_ms += run_prepared_ane_stages(*prep.chain, prep.valid_t, enc_row_);
        timing_.valid_frames += size_t(prep.valid_t);
        timing_.bucket_frames += size_t(prep.chain->cap);
        enc_out = enc_row_.data();
        return prep.valid_t;
    }

    // Heterogeneous double-buffered multi-chunk pipeline: overlaps piece (k + 1)'s 100%-ANE encoder chain with
    // piece k's 8-P-core Matrix8 GQA decoder via structured dispatch_group_t (zero locks/mutexes/semaphores,
    // zero shared cache lines during overlap, bit-identical outputs, and warm P-core DVFS clocks across chunks).
    std::vector<std::vector<Word>> transcribe_planned_pieces(const float *samples,
                                                             const std::vector<PlannedPiece> &plan,
                                                             Language language) override {
        if (plan.size() <= 1)
            return Transcriber::transcribe_planned_pieces(samples, plan, language);

        draft_cache_.clear();
        const auto t_pipe0 = Clock::now();
        std::vector<std::vector<Word>> out(plan.size());

        PreparedPiece curr{};
        {
            ScratchShareGuard share(sub_scratch_, dec_scratch_);
            curr = prepare_piece_inputs(samples + plan[0].at, plan[0].size);
        }
        timing_.frontend_ms += curr.frontend_ms;
        if (curr.chain && curr.valid_t > 0) {
            timing_.encoder_ms += run_prepared_ane_stages(*curr.chain, curr.valid_t, enc_row_);
            timing_.valid_frames += size_t(curr.valid_t);
            timing_.bucket_frames += size_t(curr.chain->cap);
        }

        dispatch_group_t group = dispatch_group_create();
        dispatch_queue_t queue = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

        for (size_t k = 0; k < plan.size(); ++k) {
            PreparedPiece next{};
            if (k + 1 < plan.size()) {
                ScratchShareGuard share(sub_scratch_, dec_scratch_);
                next = prepare_piece_inputs(samples + plan[k + 1].at, plan[k + 1].size);
                timing_.frontend_ms += next.frontend_ms;
            }

            const bool run_next_ane = (next.chain != nullptr && next.valid_t > 0);
            const bool run_curr_dec = (curr.chain != nullptr && curr.valid_t > 0);
            double next_enc_ms = 0.0;
            std::exception_ptr ane_err;
            std::exception_ptr dec_err;

            if (run_next_ane) {
                enc_row_next_.resize(size_t(next.valid_t) * size_t(next.chain->enc_hidden));
                CohereBucketChain *const next_chain = next.chain;
                const int next_vt = next.valid_t;
                std::vector<float> *const dst_next = &enc_row_next_;
                double *const enc_ms_out = &next_enc_ms;
                std::exception_ptr *const err_out = &ane_err;
                dispatch_group_async(group, queue, ^{
                    try {
                        *enc_ms_out = run_prepared_ane_stages(*next_chain, next_vt, *dst_next);
                    } catch (...) {
                        *err_out = std::current_exception();
                    }
                });
            }

            if (run_curr_dec) {
                try {
                    out[k] = decode_encoded_piece(enc_row_.data(), curr.valid_t, plan[k].size, language);
                } catch (...) {
                    dec_err = std::current_exception();
                }
            }

            if (run_next_ane)
                dispatch_group_wait(group, DISPATCH_TIME_FOREVER);

            if (dec_err)
                std::rethrow_exception(dec_err);
            if (ane_err)
                std::rethrow_exception(ane_err);

            if (run_next_ane) {
                timing_.encoder_ms += next_enc_ms;
                timing_.valid_frames += size_t(next.valid_t);
                timing_.bucket_frames += size_t(next.chain->cap);
                std::swap(enc_row_, enc_row_next_);
            }
            curr = next;
        }

        timing_.elapsed_ms += ms_since(t_pipe0);
        return out;
    }

    // Constant-memory heterogeneous streaming pipeline for transcribe_long(): prepares piece (k + 1)'s mel/subsampler
    // FP16 IOSurface inputs inside pull_piece's visitor (before transcribe_long erases piece (k + 1)'s raw PCM), then
    // overlaps piece (k + 1)'s 100%-ANE encoder stages with piece k's 8-P-core Matrix8 GQA decode in O(1) memory.
    void transcribe_piece_stream(const PullStreamPiece &pull_piece, Language language,
                                 const EmitStreamPiece &emit_piece) override {
        struct ActiveStreamPiece {
            PreparedPiece prep{};
            size_t size = 0;
            double encoder_ms = 0.0;
        };

        timing_ = {};
        draft_cache_.clear();
        const auto t_pipe0 = Clock::now();
        std::optional<ActiveStreamPiece> curr;
        dispatch_group_t group = dispatch_group_create();
        dispatch_queue_t queue = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

        const auto decode_active = [&](const ActiveStreamPiece &act, double &out_dec_ms) -> std::vector<Word> {
            const double dec_before = timing_.decoder_ms;
            std::vector<Word> words = decode_encoded_piece(enc_row_.data(), act.prep.valid_t, act.size, language);
            out_dec_ms = timing_.decoder_ms - dec_before;
            return words;
        };
        const auto make_piece_timing = [](const ActiveStreamPiece &act, double dec_ms) -> Timing {
            Timing tm{};
            tm.frontend_ms = act.prep.frontend_ms;
            tm.encoder_ms = act.encoder_ms;
            tm.decoder_ms = dec_ms;
            tm.chunks = 1;
            tm.valid_frames = act.prep.valid_t > 0 ? size_t(act.prep.valid_t) : 0;
            tm.bucket_frames = (act.prep.chain && act.prep.valid_t > 0) ? size_t(act.prep.chain->cap) : 0;
            return tm;
        };
        const auto flush_curr = [&]() {
            if (!curr.has_value())
                return;
            double dec_ms = 0.0;
            std::vector<Word> words = decode_active(*curr, dec_ms);
            ++timing_.chunks;
            const Timing tm = make_piece_timing(*curr, dec_ms);
            curr.reset();
            emit_piece(std::move(words), tm, false);
        };

        for (;;) {
            bool pulled_silent = false;
            size_t pulled_size = 0;
            PreparedPiece pulled_prep{};
            const bool has_next = pull_piece([&](const StreamPieceView &piece) {
                if (piece.size > chunk_limit())
                    throw std::invalid_argument("a piece is longer than the model's chunk limit");
                pulled_silent = piece.silent;
                pulled_size = piece.size;
                if (!pulled_silent && piece.size >= sample_rate / 100) {
                    ScratchShareGuard share(sub_scratch_, dec_scratch_);
                    pulled_prep = prepare_piece_inputs(piece.samples, piece.size);
                }
            });

            if (!has_next) {
                flush_curr();
                break;
            }
            if (pulled_silent) {
                flush_curr();
                emit_piece({}, Timing{}, true);
                continue;
            }

            timing_.frontend_ms += pulled_prep.frontend_ms;
            const bool next_has_ane = (pulled_prep.chain != nullptr && pulled_prep.valid_t > 0);
            if (!next_has_ane) {
                flush_curr();
                ++timing_.chunks;
                Timing short_tm{};
                short_tm.frontend_ms = pulled_prep.frontend_ms;
                short_tm.chunks = 1;
                emit_piece({}, short_tm, false);
                continue;
            }

            if (!curr.has_value()) {
                const double enc_ms = run_prepared_ane_stages(*pulled_prep.chain, pulled_prep.valid_t, enc_row_);
                timing_.encoder_ms += enc_ms;
                timing_.valid_frames += size_t(pulled_prep.valid_t);
                timing_.bucket_frames += size_t(pulled_prep.chain->cap);
                curr = ActiveStreamPiece{pulled_prep, pulled_size, enc_ms};
                continue;
            }

            enc_row_next_.resize(size_t(pulled_prep.valid_t) * size_t(pulled_prep.chain->enc_hidden));
            CohereBucketChain *const next_chain = pulled_prep.chain;
            const int next_vt = pulled_prep.valid_t;
            std::vector<float> *const dst_next = &enc_row_next_;
            double next_enc_ms = 0.0;
            double *const enc_ms_out = &next_enc_ms;
            std::exception_ptr ane_err;
            std::exception_ptr *const err_out = &ane_err;
            dispatch_group_async(group, queue, ^{
                try {
                    *enc_ms_out = run_prepared_ane_stages(*next_chain, next_vt, *dst_next);
                } catch (...) {
                    *err_out = std::current_exception();
                }
            });

            std::vector<Word> curr_words;
            double curr_dec_ms = 0.0;
            std::exception_ptr dec_err;
            try {
                curr_words = decode_active(*curr, curr_dec_ms);
            } catch (...) {
                dec_err = std::current_exception();
            }

            dispatch_group_wait(group, DISPATCH_TIME_FOREVER);
            if (dec_err)
                std::rethrow_exception(dec_err);
            if (ane_err)
                std::rethrow_exception(ane_err);

            ++timing_.chunks;
            timing_.encoder_ms += next_enc_ms;
            timing_.valid_frames += size_t(pulled_prep.valid_t);
            timing_.bucket_frames += size_t(pulled_prep.chain->cap);
            const Timing curr_tm = make_piece_timing(*curr, curr_dec_ms);
            std::swap(enc_row_, enc_row_next_);
            curr = ActiveStreamPiece{pulled_prep, pulled_size, next_enc_ms};
            emit_piece(std::move(curr_words), curr_tm, false);
        }

        timing_.elapsed_ms = ms_since(t_pipe0);
    }

  public:
    CohereCoreML(const std::string &model_dir, Precision precision, CoreMLBuckets buckets)
        : CohereCoreML(load_cohere_coreml(model_dir, precision, buckets)) {}

    const char *encoder_device() const override { return "ANE (CoreML)"; }

    void trim_idle_scratch() override {
        CohereBackend::trim_idle_scratch();
        std::vector<float>().swap(enc_row_);
        std::vector<float>().swap(enc_row_next_);
        @autoreleasepool {
            if (small_)
                release_chain_io(*small_);
            release_chain_io(large_);
        }
        malloc_zone_pressure_relief(nullptr, 0);
    }
};

} // namespace

std::unique_ptr<Transcriber> make_cohere_coreml_transcriber(const std::string &model_dir, Precision precision,
                                                            CoreMLBuckets buckets) {
    return std::make_unique<CohereCoreML>(model_dir, precision, buckets);
}

CoreMLPlanStats inspect_cohere_coreml_plan(const std::string &model_dir, Precision precision,
                                           const std::string &bucket) {
    if (bucket != "encoder_t32" && bucket != "encoder_t112" && bucket != "encoder")
        throw std::invalid_argument("cohere-coreml: unknown bucket '" + bucket + "'");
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
            const CoreMLPlanStats s = coreml::inspect_mlmodelc_plan_sync(st, kTag, 120, st.string());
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
