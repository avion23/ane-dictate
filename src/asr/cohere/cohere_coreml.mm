#include "asr/cohere/cohere_coreml.hpp"

#include "ane/safetensors.hpp"
#include "asr/cohere/cohere_cpu.hpp"
#include "asr/cohere/e5rt_cache.hpp"
#include "asr/coreml_runtime.hpp"
#include "core/audio_io.hpp"
#include "core/json.hpp"

#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>
#include <algorithm>
#include <arm_neon.h>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <os/log.h>
#include <dispatch/dispatch.h>
#include <exception>
#include <filesystem>
#include <fcntl.h>
#include <malloc/malloc.h>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <mach/mach.h>
#if TARGET_OS_IPHONE
#include <CommonCrypto/CommonDigest.h>
#include <cerrno>
#include <csignal>
#include <mach-o/ldsyms.h>
#include <mach-o/loader.h>
#include <os/proc.h>
#if !TARGET_OS_SIMULATOR
#include <sys/statvfs.h>
#endif
#include <unistd.h>
#include <unordered_set>
#endif
#include <sys/sysctl.h>
#include <utility>
#include <vector>

namespace dictate {
namespace detail {

// Transposes planar FP16 `src` [channels][stride] (stride >= valid_t) directly into row-major FP16 `dst`
// [valid_t][channels] in 8x8 NEON register tiles without intermediate FP32 doubling. Returns false iff any read
// element in [0..channels) x [0..valid_t) is NaN or +-Inf; alignment padding columns [valid_t..stride) are untouched.
bool transpose_planar_f16_to_row_f16_checked(const float16_t *src, size_t stride, size_t channels, size_t valid_t,
                                             float16_t *dst) noexcept {
    const size_t c8 = channels & ~size_t(7), t8 = valid_t & ~size_t(7);
    const uint16x8_t exp_mask = vdupq_n_u16(ane_io::f16_exponent_mask);
    uint16x8_t bad = vdupq_n_u16(0);
    const auto non_finite_f16 = [](float16_t v) noexcept -> bool {
        uint16_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        return (bits & ane_io::f16_exponent_mask) == ane_io::f16_exponent_mask;
    };
    const auto finish_row_f16 = [&](float32x4_t a, float32x4_t b, bool high_half, float16_t *out) noexcept {
        const float16x8_t hv = vreinterpretq_f16_f32(
            high_half ? vcombine_f32(vget_high_f32(a), vget_high_f32(b))
                      : vcombine_f32(vget_low_f32(a), vget_low_f32(b)));
        bad = vorrq_u16(bad, vceqq_u16(vandq_u16(vreinterpretq_u16_f16(hv), exp_mask), exp_mask));
        vst1q_f16(out, hv);
    };
    bool scalar_bad = false;
    size_t t = 0;
    for (; t < t8; t += 8) {
        float16_t *d0 = dst + t * channels, *d1 = d0 + channels, *d2 = d1 + channels, *d3 = d2 + channels;
        float16_t *d4 = d3 + channels, *d5 = d4 + channels, *d6 = d5 + channels, *d7 = d6 + channels;
        size_t c = 0;
        for (; c < c8; c += 8) {
            const float16_t *col = src + c * stride + t;
            const float16x8_t h0 = vld1q_f16(col);
            const float16x8_t h1 = vld1q_f16(col + stride);
            const float16x8_t h2 = vld1q_f16(col + 2 * stride);
            const float16x8_t h3 = vld1q_f16(col + 3 * stride);
            const float16x8_t h4 = vld1q_f16(col + 4 * stride);
            const float16x8_t h5 = vld1q_f16(col + 5 * stride);
            const float16x8_t h6 = vld1q_f16(col + 6 * stride);
            const float16x8_t h7 = vld1q_f16(col + 7 * stride);

            const float16x8x2_t p01 = vtrnq_f16(h0, h1);
            const float16x8x2_t p23 = vtrnq_f16(h2, h3);
            const float16x8x2_t p45 = vtrnq_f16(h4, h5);
            const float16x8x2_t p67 = vtrnq_f16(h6, h7);

            const float32x4x2_t q02_a =
                vtrnq_f32(vreinterpretq_f32_f16(p01.val[0]), vreinterpretq_f32_f16(p23.val[0]));
            const float32x4x2_t q02_b =
                vtrnq_f32(vreinterpretq_f32_f16(p01.val[1]), vreinterpretq_f32_f16(p23.val[1]));
            const float32x4x2_t q46_a =
                vtrnq_f32(vreinterpretq_f32_f16(p45.val[0]), vreinterpretq_f32_f16(p67.val[0]));
            const float32x4x2_t q46_b =
                vtrnq_f32(vreinterpretq_f32_f16(p45.val[1]), vreinterpretq_f32_f16(p67.val[1]));

            finish_row_f16(q02_a.val[0], q46_a.val[0], false, d0 + c);
            finish_row_f16(q02_b.val[0], q46_b.val[0], false, d1 + c);
            finish_row_f16(q02_a.val[1], q46_a.val[1], false, d2 + c);
            finish_row_f16(q02_b.val[1], q46_b.val[1], false, d3 + c);
            finish_row_f16(q02_a.val[0], q46_a.val[0], true, d4 + c);
            finish_row_f16(q02_b.val[0], q46_b.val[0], true, d5 + c);
            finish_row_f16(q02_a.val[1], q46_a.val[1], true, d6 + c);
            finish_row_f16(q02_b.val[1], q46_b.val[1], true, d7 + c);
        }
        for (; c < channels; ++c) {
            const float16_t *col = src + c * stride + t;
            for (size_t k = 0; k < 8; ++k) {
                const float16_t v = col[k];
                scalar_bad |= non_finite_f16(v);
                dst[(t + k) * channels + c] = v;
            }
        }
    }
    for (; t < valid_t; ++t) {
        float16_t *row = dst + t * channels;
        for (size_t c = 0; c < channels; ++c) {
            const float16_t v = src[c * stride + t];
            scalar_bad |= non_finite_f16(v);
            row[c] = v;
        }
    }
    return !scalar_bad && vmaxvq_u16(bad) == 0;
}

} // namespace detail

namespace {
namespace fs = std::filesystem;
using namespace cohere;

constexpr const char *kTag = "cohere-coreml";
constexpr double kColdCompileThresholdMs = 1500.0;

uint64_t darwin_phys_footprint_bytes() noexcept {
    task_vm_info_data_t vm_info{};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (::task_info(::mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&vm_info), &count) != KERN_SUCCESS)
        return 0;
    return static_cast<uint64_t>(vm_info.phys_footprint);
}

void populate_load_timing_stages(Transcriber::LoadTiming &lt, const char *mode, const std::vector<double> &stages) noexcept {
    if (mode) {
        const size_t n = std::min(sizeof(lt.mode) - 1, std::strlen(mode));
        if (n > 0)
            std::memcpy(lt.mode, mode, n);
        lt.mode[n] = '\0';
    }
    const size_t cnt = std::min<size_t>(4u, stages.size());
    lt.stage_ms_count = cnt;
    for (size_t i = 0; i < cnt; ++i)
        lt.stage_ms[i] = stages[i];
}

struct CohereResolvedPaths {
    std::vector<fs::path> t32_stages;
    std::vector<fs::path> t112_stages;
    fs::path weights_path;
    fs::path vocab_path;
    bool multifunction = false;
};

constexpr size_t expected_stage_count_or_zero(int enc_layers) noexcept {
    if (enc_layers <= 0)
        return 0;
    constexpr int max_layers_per_stage = 24;
    if (enc_layers <= max_layers_per_stage)
        return 1;
    const int step = enc_layers >= 48 ? 16 : max_layers_per_stage;
    return size_t((enc_layers + step - 1) / step);
}

static_assert(expected_stage_count_or_zero(0) == 0 && expected_stage_count_or_zero(24) == 1 &&
              expected_stage_count_or_zero(36) == 2 && expected_stage_count_or_zero(48) == 3);

size_t expected_stage_count(int enc_layers) {
    const size_t n = expected_stage_count_or_zero(enc_layers);
    if (n == 0)
        throw std::runtime_error("cohere-coreml: invalid enc_layers=" + std::to_string(enc_layers));
    return n;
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

std::vector<fs::path> find_multifunc_stage_dirs(const fs::path &dir) {
    std::error_code ec;
    if (fs::is_directory(dir / "encoder_s0.mlmodelc", ec)) {
        std::vector<fs::path> stages;
        for (int s = 0;; ++s) {
            const fs::path cand = dir / ("encoder_s" + std::to_string(s) + ".mlmodelc");
            if (!fs::is_directory(cand, ec))
                break;
            stages.push_back(cand);
        }
        return stages;
    }
    const fs::path single = dir / "encoder.mlmodelc";
    if (fs::is_directory(single, ec))
        return {single};
    return {};
}

void validate_stage_dirs(const std::vector<fs::path> &stages, int enc_layers, int cap, bool multifunction = false) {
    const size_t want = expected_stage_count(enc_layers);
    if (stages.size() != want) {
        throw std::runtime_error("cohere-coreml: expected " + std::to_string(want) + " encoder stage(s) for " +
                                 std::to_string(enc_layers) + " layers (T=" + std::to_string(cap) + "), found " +
                                 std::to_string(stages.size()));
    }
    if (want == 1) {
        const std::string want_name = multifunction ? "encoder.mlmodelc" : ("encoder_t" + std::to_string(cap) + ".mlmodelc");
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

struct PeekedEncoderDims {
    int enc_hidden = 0;
    int enc_layers = 0;
};

// Fast zero-heap header peek over the first 4 KiB of cohere_vocab.json (where exported bundles emit enc_hidden and
// enc_layers ahead of pieces), allowing CoreML stage loading to dispatch immediately while full vocabulary parsing
// overlaps on the CPU-head worker thread. Falls back cleanly to full load_cohere_vocab if keys are absent or later.
std::optional<PeekedEncoderDims> peek_cohere_encoder_dims(const fs::path &vocab_path) noexcept {
    const int fd = ::open(vocab_path.c_str(), O_RDONLY);
    if (fd < 0)
        return std::nullopt;
    char buf[4096];
    const ssize_t n = ::pread(fd, buf, sizeof(buf), 0);
    ::close(fd);
    if (n <= 2)
        return std::nullopt;
    try {
        JsonReader r(std::string_view(buf, static_cast<size_t>(n)), "cohere_vocab.json");
        r.expect('{');
        if (r.try_consume('}'))
            return std::nullopt;
        PeekedEncoderDims dims{};
        bool saw_hidden = false;
        bool saw_layers = false;
        for (;;) {
            const std::string key = r.read_string();
            r.expect(':');
            if (key == "enc_hidden") {
                dims.enc_hidden = r.read_int();
                saw_hidden = true;
            } else if (key == "enc_layers") {
                dims.enc_layers = r.read_int();
                saw_layers = true;
            } else {
                r.skip_value();
            }
            if (saw_hidden && saw_layers)
                return (dims.enc_hidden > 0 && dims.enc_layers > 0) ? std::optional<PeekedEncoderDims>(dims)
                                                                    : std::nullopt;
            if (r.try_consume('}'))
                return std::nullopt;
            r.expect(',');
        }
    } catch (...) {
        return std::nullopt;
    }
}

CohereResolvedPaths resolve_cohere_paths(const std::string &model_dir, Precision precision, CoreMLBuckets buckets,
                                         const BundleInfo *bundle_info = nullptr) {
    if (bundle_info) {
        const fs::path bundle_dir(bundle_info->bundle_dir);
        std::vector<fs::path> t112;
        std::vector<fs::path> t32;
        const bool multifunction = bundle_info->is_multifunction;
        if (bundle_info->layout == EncoderLayout::staged_chain) {
            t112.reserve(bundle_info->stage_count);
            for (size_t s = 0; s < bundle_info->stage_count; ++s) {
                t112.push_back(bundle_dir /
                               (multifunction ? ("encoder_s" + std::to_string(s) + ".mlmodelc")
                                              : ("encoder_s" + std::to_string(s) + "_t112.mlmodelc")));
            }
            if (buckets == CoreMLBuckets::both && bundle_info->has_t32_bucket) {
                if (multifunction) {
                    t32 = t112;
                } else {
                    t32.reserve(bundle_info->stage_count);
                    for (size_t s = 0; s < bundle_info->stage_count; ++s)
                        t32.push_back(bundle_dir / ("encoder_s" + std::to_string(s) + "_t32.mlmodelc"));
                }
            }
        } else {
            t112.push_back(bundle_dir / (multifunction ? "encoder.mlmodelc" : "encoder_t112.mlmodelc"));
            if (buckets == CoreMLBuckets::both && bundle_info->has_t32_bucket)
                t32.push_back(bundle_dir / (multifunction ? "encoder.mlmodelc" : "encoder_t32.mlmodelc"));
        }
        return {std::move(t32), std::move(t112), fs::path(bundle_info->head_path), fs::path(bundle_info->vocab_path),
                multifunction};
    }

    const char *tag = precision_name(precision);
    const fs::path root(model_dir);
    const fs::path sub = root / coreml_subdir_name(precision);

    std::error_code sub_ec;
    const bool has_sub = fs::is_directory(sub, sub_ec);
    fs::path bundle_dir = has_sub ? sub : root;
    bool multifunction = false;
    std::vector<fs::path> t112 = has_sub ? find_stage_dirs(bundle_dir, bucket_large) : std::vector<fs::path>{};
    if (has_sub && t112.empty()) {
        t112 = find_multifunc_stage_dirs(bundle_dir);
        if (!t112.empty())
            multifunction = true;
    }
    if (t112.empty()) {
        t112 = find_stage_dirs(root, bucket_large);
        if (!t112.empty()) {
            bundle_dir = root;
        } else {
            t112 = find_multifunc_stage_dirs(root);
            if (!t112.empty()) {
                bundle_dir = root;
                multifunction = true;
            } else {
                throw std::runtime_error(
                    "cohere-coreml: missing " + (sub / "encoder_t112.mlmodelc").string() +
                    " (or encoder_s0_t112.mlmodelc / encoder_s0.mlmodelc); export with: uv run --script "
                    "export/cohere_coreml.py --precision " +
                    tag + " --buckets 112 --model \"" + model_dir + "\"");
            }
        }
    }

    std::vector<fs::path> t32;
    if (buckets == CoreMLBuckets::both) {
        if (multifunction) {
            t32 = t112;
        } else {
            t32 = find_stage_dirs(bundle_dir, bucket_small);
            if (t32.size() != t112.size())
                t32.clear();
        }
    }

    fs::path weights_path = require_bundle_file(bundle_dir, root, "cpu_head.safetensors");
    fs::path vocab_path = require_bundle_file(bundle_dir, root, "cohere_vocab.json");
    return {std::move(t32), std::move(t112), std::move(weights_path), std::move(vocab_path), multifunction};
}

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
                coreml::copy_planar_f16_output(out_arr, b.enc_hidden, b.cap, u.expected_out, kTag,
                                               "intermediate stage");
        } else {
            final_arr = out_arr;
        }
    }
    return final_arr;
}

// Note: alloc_chain_backing() already faults and zeros all 4 IOSurface-backed MLMultiArray buffers at load time, and
// prepare_piece_inputs() writes exact attn_mask / valid_mask values on first use (last_mask_t == -1), avoiding a ~51 ms
// synchronous dummy 48-layer ANE inference pass on the load critical path.

#if TARGET_OS_IPHONE
// Reads the active Mach-O image's 16-byte LC_UUID and hashes its LC_CODE_SIGNATURE blob via SHA-256 (first 16 bytes)
// directly from the executable on disk (zero globals/statics, zero heap alloc in hash loop).
// Tying warm stamps to both LC_UUID and code signature prevents a freshly built OR re-signed binary (same LC_UUID,
// new CDHash -> CoreML exists=0) from mistaking the prior binary's stamp for warm and launching 3 contended cold compiles.
std::string current_binary_identity_hex() {
    const auto *hdr = reinterpret_cast<const struct mach_header_64 *>(&__dso_handle);
    if (hdr->magic != MH_MAGIC_64 || hdr->ncmds == 0 || hdr->sizeofcmds > (1u << 20))
        return {};
    std::string uuid_hex;
    uint32_t cs_off = 0;
    uint32_t cs_size = 0;
    const uint8_t *cmd_ptr = reinterpret_cast<const uint8_t *>(hdr + 1);
    const uint8_t *const cmd_end = cmd_ptr + hdr->sizeofcmds;
    for (uint32_t i = 0; i < hdr->ncmds && cmd_ptr + sizeof(struct load_command) <= cmd_end; ++i) {
        const auto *lc = reinterpret_cast<const struct load_command *>(cmd_ptr);
        if (lc->cmdsize < sizeof(struct load_command) || cmd_ptr + lc->cmdsize > cmd_end)
            break;
        if (lc->cmd == LC_UUID && lc->cmdsize >= sizeof(struct uuid_command)) {
            const auto *uc = reinterpret_cast<const struct uuid_command *>(cmd_ptr);
            uuid_hex.reserve(65);
            for (size_t b = 0; b < 16; ++b) {
                const auto pair = byte_to_hex(uc->uuid[b]);
                uuid_hex.push_back(pair[0]);
                uuid_hex.push_back(pair[1]);
            }
        } else if (lc->cmd == LC_CODE_SIGNATURE && lc->cmdsize >= sizeof(struct linkedit_data_command)) {
            const auto *ldc = reinterpret_cast<const struct linkedit_data_command *>(cmd_ptr);
            cs_off = ldc->dataoff;
            cs_size = ldc->datasize;
        }
        cmd_ptr += lc->cmdsize;
    }
    if (cs_size > 0 && cs_size <= (16u << 20)) {
        NSString *exec_path = NSBundle.mainBundle.executablePath;
        if (exec_path.length > 0) {
            const int fd = ::open(exec_path.fileSystemRepresentation, O_RDONLY | O_CLOEXEC);
            if (fd >= 0) {
                uint32_t file_magic = 0;
                if (::pread(fd, &file_magic, sizeof(file_magic), 0) == static_cast<ssize_t>(sizeof(file_magic)) &&
                    file_magic == MH_MAGIC_64) {
                    CC_SHA256_CTX sha_ctx{};
                    CC_SHA256_Init(&sha_ctx);
                    uint8_t buf[8192];
                    uint32_t total = 0;
                    bool ok = true;
                    while (total < cs_size) {
                        const size_t want = std::min<size_t>(sizeof(buf), cs_size - total);
                        const ssize_t n = ::pread(fd, buf, want, static_cast<off_t>(cs_off) + static_cast<off_t>(total));
                        if (n < 0) {
                            if (errno == EINTR)
                                continue;
                            ok = false;
                            break;
                        }
                        if (n == 0) {
                            ok = false;
                            break;
                        }
                        CC_SHA256_Update(&sha_ctx, buf, static_cast<CC_LONG>(n));
                        total += static_cast<uint32_t>(n);
                    }
                    if (ok && total == cs_size) {
                        uint8_t digest[CC_SHA256_DIGEST_LENGTH];
                        CC_SHA256_Final(digest, &sha_ctx);
                        uuid_hex.push_back(':');
                        for (size_t b = 0; b < 16; ++b) {
                            const auto pair = byte_to_hex(digest[b]);
                            uuid_hex.push_back(pair[0]);
                            uuid_hex.push_back(pair[1]);
                        }
                    }
                }
                (void)::close(fd);
            }
        }
    }
    return uuid_hex;
}

std::string os_build_version() {
    char buf[128]{};
    size_t sz = sizeof(buf) - 1;
    if (sysctlbyname("kern.osversion", buf, &sz, nullptr, 0) != 0 || sz == 0)
        return "unknown";
    buf[sz] = '\0';
    return std::string(buf);
}

fs::path e5_bundle_cache_root_dir() {
    NSArray<NSString *> *dirs = NSSearchPathForDirectoriesInDomains(NSCachesDirectory, NSUserDomainMask, YES);
    if (dirs.count == 0)
        return {};
    NSString *bundle_id = NSBundle.mainBundle.bundleIdentifier;
    if (!bundle_id.length)
        bundle_id = @"dev.anedictate.AneDictate";
    return fs::path(dirs.firstObject.UTF8String) / bundle_id.UTF8String / "com.apple.e5rt.e5bundlecache";
}

fs::path e5_bundle_cache_os_dir(const std::string &os_ver) {
    const fs::path root = e5_bundle_cache_root_dir();
    return root.empty() ? fs::path{} : (root / os_ver);
}

// Keep flock(2) lease files inside the process-private Caches directory, never in the shared App Group container,
// so RunningBoard suspension during a vault snapshot or background sync cannot kill the process with 0xdead10cc.
fs::path e5_vault_lock_dir() { return e5_bundle_cache_root_dir(); }

fs::path resolve_e5_vault_lock_dir(const fs::path &fallback_vault_root) {
    const fs::path lock_dir = e5_vault_lock_dir();
    return lock_dir.empty() ? fallback_vault_root : lock_dir;
}

// Non-purgeable ~26 KB vault in Library/Application Support/dev.anedictate.e5vault (excluded from iCloud backup,
// untouched by iOS CacheDelete) mirroring compiled H15.e5 + model.anehash + model.milhash descriptors, warm stamps,
// and 48-byte MLComputePlan caches so low-disk CacheDelete sweeps never force 30-45s recompiles.
fs::path ensure_e5_vault_root_dir() {
    fs::path base_dir;
    id raw_group = [NSBundle.mainBundle objectForInfoDictionaryKey:@"AneDictateAppGroup"];
    if ([raw_group isKindOfClass:[NSString class]]) {
        NSString *trimmed = [(NSString *)raw_group
            stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceAndNewlineCharacterSet]];
        if (trimmed.length > 0 && [trimmed rangeOfString:@"$("].location == NSNotFound) {
            NSURL *container =
                [[NSFileManager defaultManager] containerURLForSecurityApplicationGroupIdentifier:trimmed];
            if (container.path.length > 0) {
                base_dir = fs::path(container.path.UTF8String) / "Library" / "Application Support";
            }
        }
    }
    if (base_dir.empty()) {
        NSArray<NSString *> *dirs =
            NSSearchPathForDirectoriesInDomains(NSApplicationSupportDirectory, NSUserDomainMask, YES);
        if (dirs.count == 0)
            return {};
        base_dir = fs::path(dirs.firstObject.UTF8String);
    }
    NSString *bundle_path = NSBundle.mainBundle.bundlePath;
    const bool is_appex = bundle_path.length > 0 && [bundle_path hasSuffix:@".appex"];
    NSString *bundle_id = NSBundle.mainBundle.bundleIdentifier;
    const std::string_view bid = bundle_id.length > 0 ? std::string_view(bundle_id.UTF8String) : std::string_view{};
    const fs::path root = base_dir / e5rt::vault_dir_name_for_bundle(bid, is_appex);
    std::error_code ec;
    if (!fs::is_directory(root, ec)) {
        fs::create_directories(root, ec);
        if (ec)
            return {};
        NSString *ns_root = [NSString stringWithUTF8String:root.c_str()];
        if (ns_root) {
            NSURL *url = [NSURL fileURLWithPath:ns_root isDirectory:YES];
            [url setResourceValue:@YES forKey:NSURLIsExcludedFromBackupKey error:nil];
        }
    }
    return root;
}

std::string stage_cache_fingerprint(const std::vector<fs::path> &stage_paths, const std::string &os_ver,
                                    const char *function_name = nullptr) {
    const std::string_view fn =
        (function_name && function_name[0] != '\0') ? std::string_view(function_name) : std::string_view{};
    return e5rt::stage_cache_fingerprint(stage_paths, os_ver, fn);
}

std::string stage_cache_fingerprint_for_binary(const std::vector<fs::path> &stage_paths, const std::string &os_ver,
                                               const char *function_name = nullptr) {
    const std::string_view fn =
        (function_name && function_name[0] != '\0') ? std::string_view(function_name) : std::string_view{};
    return e5rt::stage_cache_fingerprint(stage_paths, os_ver, fn, current_binary_identity_hex());
}

fs::path warm_stamp_path(const fs::path &vault_root, const std::string &fingerprint) {
    return e5rt::warm_stamp_path(vault_root, fingerprint);
}

fs::path plan_cache_path(const fs::path &vault_root, const std::string &fingerprint, const std::string &bucket) {
    return e5rt::plan_cache_path(vault_root, fingerprint, bucket);
}

e5rt::E5CacheCounts count_e5_cache_entries(const std::string &os_ver) {
    return e5rt::count_e5_cache_entries(e5_bundle_cache_os_dir(os_ver));
}
#if !TARGET_OS_SIMULATOR
size_t count_compiled_e5_bundles(const std::string &os_ver) { return count_e5_cache_entries(os_ver).e5_bundles; }
#endif

bool is_dead_pid_compiler_tmp_bundle(std::string_view name) noexcept {
    if (!e5rt::is_compiler_tmp_bundle_name(name))
        return false;
    const size_t pos = name.find(".tmp.");
    if (pos == std::string_view::npos)
        return false;
    const std::string_view rest = name.substr(pos + 5);
    size_t digits = 0;
    long pid_val = 0;
    while (digits < rest.size() && rest[digits] >= '0' && rest[digits] <= '9') {
        pid_val = pid_val * 10 + long(rest[digits] - '0');
        if (pid_val > 10000000L)
            return false;
        ++digits;
    }
    if (digits == 0 || pid_val <= 0)
        return false;
    if (pid_val == static_cast<long>(::getpid()))
        return false;
    return !(::kill(static_cast<pid_t>(pid_val), 0) == 0 || errno == EPERM);
}

void reap_dead_compiler_tmp_bundles(const fs::path &cache_root, const fs::path &os_dir) {
    std::error_code ec;
    if (!cache_root.empty() && fs::is_directory(cache_root, ec)) {
        for (fs::directory_iterator it(cache_root, ec), end; !ec && it != end; it.increment(ec)) {
            if (is_dead_pid_compiler_tmp_bundle(it->path().filename().string())) {
                std::error_code rm_ec;
                fs::remove_all(it->path(), rm_ec);
            }
        }
    }
    if (!os_dir.empty() && fs::is_directory(os_dir, ec)) {
        for (fs::directory_iterator it(os_dir, ec), end; !ec && it != end; it.increment(ec)) {
            if (!it->is_directory(ec))
                continue;
            const std::string hname = it->path().filename().string();
            if (is_dead_pid_compiler_tmp_bundle(hname)) {
                std::error_code rm_ec;
                fs::remove_all(it->path(), rm_ec);
                continue;
            }
            std::error_code sub_ec;
            for (fs::directory_iterator sub_it(it->path(), sub_ec), sub_end; !sub_ec && sub_it != sub_end;
                 sub_it.increment(sub_ec)) {
                if (is_dead_pid_compiler_tmp_bundle(sub_it->path().filename().string())) {
                    std::error_code rm_ec;
                    fs::remove_all(sub_it->path(), rm_ec);
                }
            }
        }
    }
}

void sanitize_and_restore_e5_cache(bool reset_if_incomplete, const std::string &os_ver, const fs::path &vault_root,
                                   size_t min_coherent_entries = 1) {
    const fs::path cache_root = e5_bundle_cache_root_dir();
    const fs::path os_dir = cache_root.empty() ? fs::path{} : (cache_root / os_ver);
    e5rt::VaultFileLease lease(cache_root.empty() ? vault_root : cache_root);
    reap_dead_compiler_tmp_bundles(cache_root, os_dir);
    e5rt::restore_e5_cache_from_vault(os_dir, vault_root, os_ver, min_coherent_entries, reset_if_incomplete);
    e5rt::sanitize_e5_bundle_cache(os_dir, reset_if_incomplete, reset_if_incomplete ? min_coherent_entries : 0);
}

void snapshot_e5_cache_to_vault(const std::string &os_ver, const fs::path &vault_root) {
    if (vault_root.empty())
        return;
    e5rt::VaultFileLease lease(resolve_e5_vault_lock_dir(vault_root));
    e5rt::snapshot_e5_cache_to_vault(e5_bundle_cache_os_dir(os_ver), vault_root / os_ver);
}

void schedule_async_e5_vault_snapshot(const std::string &os_ver, const fs::path &vault_root,
                                      const fs::path &stamp_file, const std::string &stamp_fp) {
    if (vault_root.empty())
        return;
    const std::string os_ver_copy(os_ver);
    const fs::path vault_root_copy(vault_root);
    const fs::path stamp_file_copy(stamp_file);
    const std::string stamp_fp_copy(stamp_fp);
    const fs::path lock_dir_copy(resolve_e5_vault_lock_dir(vault_root));
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        @autoreleasepool {
            (void)e5rt::snapshot_e5_cache_to_vault_if_stamped(
                e5_bundle_cache_os_dir(os_ver_copy), vault_root_copy, os_ver_copy, stamp_file_copy, stamp_fp_copy,
                e5rt::kDefaultMaxE5Entries, lock_dir_copy);
        }
    });
}

bool has_prior_e5_artifacts_for_current_os(const std::string &os_ver, const fs::path &vault_root) {
    const fs::path os_dir = e5_bundle_cache_os_dir(os_ver);
    e5rt::VaultFileLease lease(resolve_e5_vault_lock_dir(vault_root));
    return e5rt::has_any_e5_cache_or_vault_artifacts(os_dir, vault_root, os_ver);
}

void purge_e5_cache_vault_and_stamps_for_current_os(const std::string &os_ver, const fs::path &vault_root,
                                                    const char *reason) {
    const fs::path os_dir = e5_bundle_cache_os_dir(os_ver);
    {
        e5rt::VaultFileLease lease(resolve_e5_vault_lock_dir(vault_root));
        (void)e5rt::purge_e5_cache_vault_and_stamps(os_dir, vault_root, os_ver);
    }
    const char *msg = (reason && reason[0] != '\0') ? reason : "CoreML load failure";
    std::fprintf(stderr,
                 "cohere-coreml: purged corrupted E5 cache after load failure; retrying cold ANE compile once (%s)\n",
                 msg);
    os_log_error(OS_LOG_DEFAULT,
                 "cohere-coreml: purged corrupted E5 cache after load failure; retrying cold ANE compile once "
                 "(%{public}s)",
                 msg);
}

#if !TARGET_OS_SIMULATOR
uint64_t unreserved_caches_free_bytes() noexcept {
    NSArray<NSString *> *dirs = NSSearchPathForDirectoriesInDomains(NSCachesDirectory, NSUserDomainMask, YES);
    if (dirs.count == 0)
        return UINT64_MAX;
    struct statvfs svfs {};
    if (::statvfs(dirs.firstObject.UTF8String, &svfs) != 0)
        return UINT64_MAX;
    const uint64_t block_sz = svfs.f_frsize ? static_cast<uint64_t>(svfs.f_frsize) : static_cast<uint64_t>(svfs.f_bsize);
    return static_cast<uint64_t>(svfs.f_bavail) * block_sz;
}

uint64_t current_phys_footprint_bytes() noexcept { return darwin_phys_footprint_bytes(); }

[[noreturn]] void throw_ane_cpu_fallback_error() {
    const uint64_t avail = unreserved_caches_free_bytes();
    if (avail != UINT64_MAX && avail < (1024ULL << 20)) {
        throw std::runtime_error(
            "cohere-coreml: Neural Engine compilation could not write its cache (" + std::to_string(avail >> 20) +
            " MB immediately free storage) and CoreML fell back to CPU. Free ~1-2 GB in iOS Settings > General > "
            "iPhone Storage, then tap Retry.");
    }
    const std::string free_note =
        (avail != UINT64_MAX) ? (" (" + std::to_string(avail >> 20) + " MB free)") : "";
    throw std::runtime_error(
        "cohere-coreml: Neural Engine compilation fell back to CPU" + free_note +
        ". Tap Retry to rebuild the Neural Engine cache.");
}
#endif

void verify_cold_e5_storage_or_throw(const std::vector<fs::path> &stage_paths, bool cache_warm) {
#if !TARGET_OS_SIMULATOR
    const size_t effective_compiled = cache_warm ? stage_paths.size() : 0;
    e5rt::verify_cold_e5_storage_or_throw(stage_paths, effective_compiled, unreserved_caches_free_bytes());
#else
    (void)stage_paths;
    (void)cache_warm;
#endif
}
#endif

void bind_stage_io(CohereStageUnit &u, CohereBucketChain &chain, size_t k) {
    NSMutableDictionary<NSString *, id> *feat_dict = [NSMutableDictionary dictionaryWithCapacity:3];
    feat_dict[@"x"] = chain.io_bufs[k % 2].array;
    feat_dict[@"valid_mask"] = chain.in_valid.array;
    if (u.has_attn_mask) {
        if (!chain.in_attn.array)
            chain.in_attn = coreml::make_fp16_array(1, chain.cap, kTag);
        feat_dict[@"attn_mask"] = chain.in_attn.array;
    }
    NSError *err = nil;
    u.inputs = [[MLDictionaryFeatureProvider alloc] initWithDictionary:feat_dict error:&err];
    if (!u.inputs)
        throw std::runtime_error("cohere-coreml: failed to create feature provider: " + coreml::ns_error_str(err));
    u.expected_out = chain.io_bufs[(k + 1) % 2].array;
    u.options = [[MLPredictionOptions alloc] init];
    u.options.outputBackings = @{@"enc_final" : u.expected_out};
}

void release_chain_io(CohereBucketChain &chain) noexcept {
    for (CohereStageUnit &u : chain.stages) {
        u.inputs = nil;
        u.options = nil;
        u.expected_out = nil;
    }
    std::vector<coreml::Fp16Backing>().swap(chain.io_bufs);
    chain.in_attn = {};
    chain.in_valid = {};
    chain.last_mask_t = -1;
    chain.last_x_valid_t = 0;
}

void alloc_chain_backing(CohereBucketChain &chain) {
    chain.io_bufs.resize(2);
    chain.io_bufs[0] = coreml::make_fp16_array(chain.enc_hidden, chain.cap, kTag);
    chain.io_bufs[1] = coreml::make_fp16_array(chain.enc_hidden, chain.cap, kTag);
    chain.in_valid = coreml::make_fp16_array(1, chain.cap, kTag);
    // Padded encoder buckets (cap > 1) always bind attn_mask; pre-allocating here ensures parallel warm loads
    // overlap all 4 IOSurface kernel allocations concurrently with LPT stage loads instead of stalling in bind_stage_io.
    if (chain.cap > 1 || chain.any_attn_mask)
        chain.in_attn = coreml::make_fp16_array(1, chain.cap, kTag);
    else
        chain.in_attn = {};
    chain.last_mask_t = -1;
    chain.last_x_valid_t = 0;
}

void ensure_chain_io(CohereBucketChain &chain) {
    if (chain.io_bufs.size() == 2)
        return;
    try {
        alloc_chain_backing(chain);
        for (size_t k = 0; k < chain.stages.size(); ++k)
            bind_stage_io(chain.stages[k], chain, k);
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

#if !TARGET_OS_IPHONE
fs::path macos_app_e5_bundle_cache_os_dir() {
    NSString *bundle_id = NSBundle.mainBundle.bundleIdentifier;
    if (!bundle_id.length)
        return {};
    NSArray<NSString *> *dirs = NSSearchPathForDirectoriesInDomains(NSCachesDirectory, NSUserDomainMask, YES);
    if (dirs.count == 0)
        return {};
    char buf[128]{};
    size_t sz = sizeof(buf) - 1;
    if (sysctlbyname("kern.osversion", buf, &sz, nullptr, 0) != 0 || sz == 0)
        return {};
    buf[sz] = '\0';
    return fs::path(dirs.firstObject.UTF8String) / bundle_id.UTF8String / "com.apple.e5rt.e5bundlecache" / buf;
}

bool has_prior_e5_artifacts_for_current_os() {
    const fs::path os_dir = macos_app_e5_bundle_cache_os_dir();
    e5rt::VaultFileLease lease(os_dir);
    return e5rt::has_any_e5_cache_or_vault_artifacts(os_dir);
}

void purge_e5_cache_vault_and_stamps_for_current_os(const char *reason) {
    const fs::path os_dir = macos_app_e5_bundle_cache_os_dir();
    {
        e5rt::VaultFileLease lease(os_dir);
        (void)e5rt::purge_e5_cache_vault_and_stamps(os_dir);
    }
    const char *msg = (reason && reason[0] != '\0') ? reason : "CoreML load failure";
    std::fprintf(stderr,
                 "cohere-coreml: purged corrupted E5 cache after load failure; retrying cold ANE compile once (%s)\n",
                 msg);
    os_log_error(OS_LOG_DEFAULT,
                 "cohere-coreml: purged corrupted E5 cache after load failure; retrying cold ANE compile once "
                 "(%{public}s)",
                 msg);
}
#endif

#if TARGET_OS_IPHONE
struct IosE5Env {
    std::string os_ver;
    fs::path vault_root;
    std::string bin_id;
};

IosE5Env make_ios_e5_env() {
    return IosE5Env{os_build_version(), ensure_e5_vault_root_dir(), current_binary_identity_hex()};
}

std::string stage_cache_fingerprint_for_env(const std::vector<fs::path> &stage_paths, const IosE5Env &env,
                                            const char *function_name = nullptr) {
    const std::string_view fn =
        (function_name && function_name[0] != '\0') ? std::string_view(function_name) : std::string_view{};
    if (!env.bin_id.empty())
        return e5rt::stage_cache_fingerprint(stage_paths, env.os_ver, fn, env.bin_id);
    return e5rt::stage_cache_fingerprint(stage_paths, env.os_ver, fn, current_binary_identity_hex());
}

void emit_ios_load_timing_log(const char *line) noexcept {
    if (!line)
        return;
    os_log_t log = os_log_create("dev.anedictate", "LoadTiming");
    os_log(log, "%{public}s", line);
    std::fprintf(stdout, "%s\n", line);
    std::fflush(stdout);
}

struct PrecheckedIosE5State {
    e5rt::E5CacheCounts counts{};
    std::string stamp_fp;
    fs::path stamp_file;
    bool had_stamp = false;
};
#endif

bool load_stages_sequential(const std::vector<fs::path> &stage_paths, CohereBucketChain &chain,
                            const char *function_name = nullptr, bool known_warm_cache = false,
                            bool allow_self_heal = true, bool *out_purged_e5 = nullptr,
                            std::vector<double> *out_stage_ms = nullptr, double *out_rdadvise_ms = nullptr
#if TARGET_OS_IPHONE
                            ,
                            const IosE5Env *ios_env = nullptr,
                            const size_t *prechecked_e5_bundles = nullptr,
                            void (*before_last_stage)(void *) = nullptr,
                            void *before_last_ctx = nullptr,
                            bool *out_needs_vault_snapshot = nullptr
#endif
) {
    const size_t k_cnt = stage_paths.size();
    bool did_cold_compile = false;
    bool fast_warm = known_warm_cache;
    bool self_healed_once = false;
    double rdadvise_ms = 0.0;
    if (out_stage_ms)
        out_stage_ms->assign(k_cnt, 0.0);
#if TARGET_OS_IPHONE
    bool fired_before_last = false;
    const std::string os_ver = ios_env ? ios_env->os_ver : os_build_version();
    const fs::path vault_root = ios_env ? ios_env->vault_root : ensure_e5_vault_root_dir();
#if !TARGET_OS_SIMULATOR
    size_t initial_e5 =
        fast_warm ? k_cnt : (prechecked_e5_bundles ? *prechecked_e5_bundles : count_compiled_e5_bundles(os_ver));
    uint64_t initial_fp = current_phys_footprint_bytes();
    bool any_stage_fp_jump = false;
#else
    (void)prechecked_e5_bundles;
#endif
#endif
    if (!fast_warm && k_cnt > 0) {
        const auto t_ra0 = Clock::now();
        (void)e5rt::advise_stage_readahead(stage_paths[0]);
        rdadvise_ms += ms_since(t_ra0);
    }
    for (size_t k = 0; k < k_cnt;) {
        if (!fast_warm && k + 1 < k_cnt) {
            const auto t_ra0 = Clock::now();
            (void)e5rt::advise_stage_readahead(stage_paths[k + 1]);
            rdadvise_ms += ms_since(t_ra0);
        }
#if TARGET_OS_IPHONE
        if (before_last_stage && !fired_before_last && k + 1 == k_cnt) {
            fired_before_last = true;
            before_last_stage(before_last_ctx);
        }
#if !TARGET_OS_SIMULATOR
        const uint64_t stage_before_fp = current_phys_footprint_bytes();
#endif
#endif
        double stage_ms = 0.0;
        MLModel *loaded_stage_model = nil;
        try {
            @autoreleasepool {
                const auto t0 = Clock::now();
                loaded_stage_model = coreml::load_model(stage_paths[k], kTag, function_name);
                stage_ms = ms_since(t0);
            }
        } catch (const std::exception &e) {
#if TARGET_OS_IPHONE
            const bool had_prior = has_prior_e5_artifacts_for_current_os(os_ver, vault_root);
#else
            const bool had_prior = has_prior_e5_artifacts_for_current_os();
#endif
            if (!allow_self_heal || self_healed_once || !had_prior)
                throw;
            self_healed_once = true;
            if (out_purged_e5)
                *out_purged_e5 = true;
            @autoreleasepool {
                chain.stages.assign(k_cnt, CohereStageUnit{});
                chain.any_attn_mask = false;
            }
            malloc_zone_pressure_relief(nullptr, 0);
            if (out_stage_ms)
                out_stage_ms->assign(k_cnt, 0.0);
#if TARGET_OS_IPHONE
            purge_e5_cache_vault_and_stamps_for_current_os(os_ver, vault_root, e.what());
#if !TARGET_OS_SIMULATOR
            initial_e5 = 0;
            initial_fp = current_phys_footprint_bytes();
            any_stage_fp_jump = false;
#endif
            verify_cold_e5_storage_or_throw(stage_paths, false);
#else
            purge_e5_cache_vault_and_stamps_for_current_os(e.what());
#endif
            if (k_cnt > 0) {
                const auto t_ra0 = Clock::now();
                (void)e5rt::advise_stage_readahead(stage_paths[0]);
                rdadvise_ms += ms_since(t_ra0);
            }
            did_cold_compile = true;
            fast_warm = false;
            k = 0;
            continue;
        }
        @autoreleasepool {
            chain.stages[k] = make_stage_unit(loaded_stage_model, chain, k);
            loaded_stage_model = nil;
        }
        if (out_stage_ms && k < out_stage_ms->size())
            (*out_stage_ms)[k] = stage_ms;
        if (stage_ms >= kColdCompileThresholdMs) {
            did_cold_compile = true;
            fast_warm = false;
            malloc_zone_pressure_relief(nullptr, 0);
        }
#if TARGET_OS_IPHONE && !TARGET_OS_SIMULATOR
        const uint64_t stage_loaded_fp = current_phys_footprint_bytes();
        if (stage_before_fp > 0 && stage_loaded_fp > stage_before_fp + e5rt::kCpuFallbackFootprintDeltaBytes)
            any_stage_fp_jump = true;
#endif
        ++k;
    }
    if (out_rdadvise_ms)
        *out_rdadvise_ms = rdadvise_ms;
#if TARGET_OS_IPHONE
#if !TARGET_OS_SIMULATOR
    if (!fast_warm) {
        const size_t final_e5 = count_compiled_e5_bundles(os_ver);
        const uint64_t final_fp = current_phys_footprint_bytes();
        if (e5rt::did_chain_fall_back_to_cpu(initial_e5, final_e5, k_cnt, initial_fp, final_fp, any_stage_fp_jump)) {
            @autoreleasepool {
                chain.stages.clear();
                release_chain_io(chain);
            }
            malloc_zone_pressure_relief(nullptr, 0);
            sanitize_and_restore_e5_cache(/*reset_if_incomplete=*/false, os_ver, vault_root);
            throw_ane_cpu_fallback_error();
        }
    }
#endif
    if (out_needs_vault_snapshot)
        *out_needs_vault_snapshot = (!fast_warm || did_cold_compile);
#endif
    if (did_cold_compile)
        malloc_zone_pressure_relief(nullptr, 0);
    return did_cold_compile;
}

CohereBucketChain make_cohere_chain(const std::vector<fs::path> &stage_paths, int cap, int enc_hidden,
                                    bool allow_parallel_warm = true, const char *function_name = nullptr,
                                    size_t min_coherent_entries = 0, std::vector<double> *out_stage_ms = nullptr,
                                    double *out_rdadvise_ms = nullptr
#if TARGET_OS_IPHONE
                                    ,
                                    const IosE5Env *ios_env = nullptr,
                                    const PrecheckedIosE5State *prechecked = nullptr,
                                    void (*before_last_stage)(void *) = nullptr,
                                    void *before_last_ctx = nullptr,
                                    bool defer_async_vault_snapshot = false,
                                    bool *out_needs_vault_snapshot = nullptr
#endif
) {
    if (stage_paths.empty())
        throw std::invalid_argument("cohere-coreml: empty stage_paths");
    CohereBucketChain chain{};
    chain.cap = cap;
    chain.enc_hidden = enc_hidden;
    const size_t k_cnt = stage_paths.size();
    chain.stages.resize(k_cnt);
    // For parallel warm E5 loads, overlap IOSurface backing allocation concurrently with LPT MLModel stage loads
    // on the calling thread instead of serializing 3-4 IOSurface kernel allocations on the critical path ahead of aned.
    bool deferred_backing_alloc = false;

    size_t max_parallel_stages = allow_parallel_warm ? k_cnt : 1;
#if TARGET_OS_IPHONE
    bool needs_vault_snapshot = false;
    const IosE5Env local_env = ios_env ? *ios_env : make_ios_e5_env();
    const e5rt::E5CacheCounts e5_counts = prechecked ? prechecked->counts : count_e5_cache_entries(local_env.os_ver);
    const std::string stamp_fp =
        prechecked ? prechecked->stamp_fp
                   : stage_cache_fingerprint_for_env(stage_paths, local_env, function_name);
    const fs::path stamp_file = prechecked ? prechecked->stamp_file : warm_stamp_path(local_env.vault_root, stamp_fp);
    bool had_stamp = prechecked ? prechecked->had_stamp : e5rt::has_warm_stamp(stamp_file, stamp_fp);
    const size_t min_entries = std::max(k_cnt, min_coherent_entries);
    const bool cache_coherent = e5rt::is_coherent_warm_cache(e5_counts, min_entries);
    const bool e5_warm = cache_coherent && had_stamp;
    verify_cold_e5_storage_or_throw(stage_paths, e5_warm);
    const size_t avail_bytes = os_proc_available_memory();
    if (allow_parallel_warm &&
        e5rt::should_use_parallel_warm_load(e5_counts, min_entries, had_stamp, static_cast<uint64_t>(avail_bytes))) {
        max_parallel_stages = k_cnt;
    } else {
        max_parallel_stages = 1;
    }
#else
    constexpr bool e5_warm = false;
    (void)min_coherent_entries;
#endif

    if (k_cnt == 1 || max_parallel_stages <= 1) {
        alloc_chain_backing(chain);
    } else {
        deferred_backing_alloc = true;
    }
    bool seq_purged_e5 = false;
    if (k_cnt == 1 || max_parallel_stages <= 1) {
        (void)load_stages_sequential(stage_paths, chain, function_name, e5_warm, /*allow_self_heal=*/true,
                                     &seq_purged_e5, out_stage_ms, out_rdadvise_ms
#if TARGET_OS_IPHONE
                                     ,
                                     &local_env, &e5_counts.e5_bundles, before_last_stage, before_last_ctx,
                                     &needs_vault_snapshot
#endif
        );
#if TARGET_OS_IPHONE
        if (seq_purged_e5)
            had_stamp = false;
#endif
    } else {
#if TARGET_OS_IPHONE && !TARGET_OS_SIMULATOR
        const uint64_t before_par_fp = current_phys_footprint_bytes();
#endif
        if (out_stage_ms)
            out_stage_ms->assign(k_cnt, 0.0);
        if (out_rdadvise_ms)
            *out_rdadvise_ms = 0.0;
        std::vector<MLModel *> loaded_models(k_cnt, nil);
        std::vector<std::exception_ptr> stage_errors(k_cnt);
        std::atomic<size_t> next_slot{0};
        std::atomic<bool> failed{false};
        std::atomic<bool> did_cold_compile{false};

        struct StageLoadCtx {
            const std::vector<fs::path> *paths;
            MLModel *__strong *models;
            double *stage_ms;
            std::exception_ptr *errors;
            std::atomic<size_t> *next;
            std::atomic<bool> *failed;
            std::atomic<bool> *did_cold;
            size_t count;
            double cold_threshold_ms;
            const char *fn_name;
        } ctx{&stage_paths,
              loaded_models.data(),
              out_stage_ms ? out_stage_ms->data() : nullptr,
              stage_errors.data(),
              &next_slot,
              &failed,
              &did_cold_compile,
              k_cnt,
              kColdCompileThresholdMs,
              function_name};

        // Longest-Processing-Time-First (LPT) dispatch: slot 0 allocates IOSurface backings in parallel with s2..s0 loads.
        CohereBucketChain *chain_ptr = deferred_backing_alloc ? &chain : nullptr;
        std::exception_ptr backing_err;
        dispatch_group_t io_grp = dispatch_group_create();
        if (chain_ptr) {
            std::exception_ptr *berr_ptr = &backing_err;
            dispatch_group_async(io_grp, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
                try {
                    alloc_chain_backing(*chain_ptr);
                } catch (...) {
                    *berr_ptr = std::current_exception();
                }
            });
        }
        dispatch_apply_f(k_cnt, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &ctx,
                         [](void *raw, size_t) {
                             auto &c = *static_cast<StageLoadCtx *>(raw);
                             for (;;) {
                                 if (c.failed->load(std::memory_order_relaxed))
                                     return;
                                 const size_t slot = c.next->fetch_add(1, std::memory_order_relaxed);
                                 if (slot >= c.count)
                                     return;
                                 const size_t k = (c.count - 1) - slot;
                                 @autoreleasepool {
                                     try {
                                         const auto t0 = Clock::now();
                                         c.models[k] = coreml::load_model((*c.paths)[k], kTag, c.fn_name);
                                         const double dt = ms_since(t0);
                                         if (c.stage_ms)
                                             c.stage_ms[k] = dt;
                                         if (dt >= c.cold_threshold_ms)
                                             c.did_cold->store(true, std::memory_order_relaxed);
                                     } catch (...) {
                                         c.errors[k] = std::current_exception();
                                         c.failed->store(true, std::memory_order_relaxed);
                                         return;
                                     }
                                 }
                             }
                         });

        dispatch_group_wait(io_grp, DISPATCH_TIME_FOREVER);
        if (backing_err) {
            for (size_t k = 0; k < k_cnt; ++k)
                loaded_models[k] = nil;
            release_chain_io(chain);
            std::rethrow_exception(backing_err);
        }
        std::exception_ptr first_err;
        for (const auto &err : stage_errors) {
            if (err) {
                first_err = err;
                break;
            }
        }
        if (first_err) {
            for (size_t k = 0; k < k_cnt; ++k)
                loaded_models[k] = nil;
#if TARGET_OS_IPHONE
            const bool had_prior = has_prior_e5_artifacts_for_current_os(local_env.os_ver, local_env.vault_root);
#else
            const bool had_prior = has_prior_e5_artifacts_for_current_os();
#endif
            if (!had_prior)
                std::rethrow_exception(first_err);
            std::string first_what = "parallel stage load failed";
            try {
                std::rethrow_exception(first_err);
            } catch (const std::exception &e) {
                first_what = e.what();
            } catch (...) {
            }
            malloc_zone_pressure_relief(nullptr, 0);
#if TARGET_OS_IPHONE
            purge_e5_cache_vault_and_stamps_for_current_os(local_env.os_ver, local_env.vault_root, first_what.c_str());
            had_stamp = false;
            verify_cold_e5_storage_or_throw(stage_paths, false);
            const size_t zero_e5 = 0;
            (void)load_stages_sequential(stage_paths, chain, function_name, /*known_warm_cache=*/false,
                                         /*allow_self_heal=*/false, nullptr, out_stage_ms, out_rdadvise_ms, &local_env,
                                         &zero_e5, nullptr, nullptr, &needs_vault_snapshot);
#else
            purge_e5_cache_vault_and_stamps_for_current_os(first_what.c_str());
            (void)load_stages_sequential(stage_paths, chain, function_name, /*known_warm_cache=*/false,
                                         /*allow_self_heal=*/false, nullptr, out_stage_ms, out_rdadvise_ms);
#endif
        } else {
            for (size_t k = 0; k < k_cnt; ++k) {
                chain.stages[k] = make_stage_unit(loaded_models[k], chain, k);
                loaded_models[k] = nil;
            }
            if (!chain.any_attn_mask)
                chain.in_attn = {};
            const bool par_compiled_cold = did_cold_compile.load(std::memory_order_relaxed);
#if TARGET_OS_IPHONE
            if (par_compiled_cold || !had_stamp)
                needs_vault_snapshot = true;
#if !TARGET_OS_SIMULATOR
            const size_t after_par_e5 =
                (par_compiled_cold || !had_stamp) ? count_compiled_e5_bundles(local_env.os_ver) : e5_counts.e5_bundles;
            const uint64_t after_par_fp = current_phys_footprint_bytes();
            if (e5rt::did_stage_fall_back_to_cpu(e5_counts.e5_bundles, after_par_e5, before_par_fp, after_par_fp)) {
                std::fprintf(stderr,
                             "ane-dictate: cohere-coreml parallel warm load hit CPU fallback (e5 %zu->%zu); retrying "
                             "sequentially\n",
                             e5_counts.e5_bundles, after_par_e5);
                {
                    e5rt::VaultFileLease lease(resolve_e5_vault_lock_dir(local_env.vault_root));
                    std::error_code rm_ec;
                    fs::remove(stamp_file, rm_ec);
                }
                @autoreleasepool {
                    chain.stages.clear();
                    release_chain_io(chain);
                }
                malloc_zone_pressure_relief(nullptr, 0);
                // Parallel warm load encountered an unexpected E5 cache miss / plan build fallback (e.g. different
                // filesystem path with a matching stamp). Retry once sequentially; `load_stages_sequential` still
                // fails loud via `throw_ane_cpu_fallback_error()` if ANE compilation genuinely falls back to CPU.
                had_stamp = false;
                sanitize_and_restore_e5_cache(/*reset_if_incomplete=*/false, local_env.os_ver, local_env.vault_root);
                alloc_chain_backing(chain);
                chain.stages.resize(k_cnt);
                (void)load_stages_sequential(stage_paths, chain, function_name, /*known_warm_cache=*/false,
                                             /*allow_self_heal=*/false, nullptr, out_stage_ms, out_rdadvise_ms,
                                             &local_env, nullptr, nullptr, nullptr, &needs_vault_snapshot);
            }
#endif
#endif
            if (par_compiled_cold)
                malloc_zone_pressure_relief(nullptr, 0);
        }
    }

#if TARGET_OS_IPHONE
    if (!had_stamp) {
        e5rt::VaultFileLease lease(resolve_e5_vault_lock_dir(local_env.vault_root));
        e5rt::write_warm_stamp(stamp_file, stamp_fp);
    }
    if (out_needs_vault_snapshot)
        *out_needs_vault_snapshot = needs_vault_snapshot;
    if (needs_vault_snapshot && !defer_async_vault_snapshot)
        schedule_async_e5_vault_snapshot(local_env.os_ver, local_env.vault_root, stamp_file, stamp_fp);
#endif

    return chain;
}

struct LoadedCohereCoreML {
    CohereCpuHead head;
    std::optional<CohereBucketChain> small;
    CohereBucketChain large;
    Transcriber::LoadTiming load_timing{};
};

struct AsyncCpuHeadLoadCtx {
    dispatch_group_t group;
    dispatch_queue_t queue;
    std::string weights_path;
    std::string vocab_path;
    std::optional<CohereVocab> *preloaded_vocab;
    bool prewarm_team;
    std::optional<CohereCpuHead> *out;
    double *head_ms_out;
    std::exception_ptr *err;

    static void run_worker(void *raw) {
        auto &c = *static_cast<AsyncCpuHeadLoadCtx *>(raw);
        @autoreleasepool {
            try {
                const auto th0 = Clock::now();
                CohereVocab voc =
                    c.preloaded_vocab->has_value() ? std::move(**c.preloaded_vocab) : load_cohere_vocab(c.vocab_path);
                *c.out = load_cohere_cpu_head(c.weights_path, std::move(voc), c.prewarm_team);
                *c.head_ms_out = ms_since(th0);
            } catch (...) {
                *c.err = std::current_exception();
            }
        }
    }

    void schedule() { dispatch_group_async_f(group, queue, this, &AsyncCpuHeadLoadCtx::run_worker); }

    static void schedule_callback(void *raw) { static_cast<AsyncCpuHeadLoadCtx *>(raw)->schedule(); }
};

LoadedCohereCoreML load_cohere_coreml(const std::string &model_dir, Precision precision, CoreMLBuckets buckets,
                                       const BundleInfo *bundle_info = nullptr) {
    @autoreleasepool {
        const CohereResolvedPaths paths = resolve_cohere_paths(model_dir, precision, buckets, bundle_info);
        std::optional<CohereVocab> preloaded_voc;
        int enc_hidden = 0;
        int enc_layers = 0;
        if (const auto dims = peek_cohere_encoder_dims(paths.vocab_path)) {
            enc_hidden = dims->enc_hidden;
            enc_layers = dims->enc_layers;
        } else {
            preloaded_voc = load_cohere_vocab(paths.vocab_path.string());
            enc_hidden = preloaded_voc->enc_hidden;
            enc_layers = preloaded_voc->enc_layers;
        }
        validate_stage_dirs(paths.t112_stages, enc_layers, bucket_large, paths.multifunction);
#if TARGET_OS_IPHONE
        const size_t avail_bytes = os_proc_available_memory();
        const bool load_small = e5rt::should_enable_ios_small_bucket(!paths.t32_stages.empty(), paths.multifunction,
                                                                     static_cast<uint64_t>(avail_bytes));
#else
        const bool load_small = !paths.t32_stages.empty();
#endif
        if (load_small)
            validate_stage_dirs(paths.t32_stages, enc_layers, bucket_small, paths.multifunction);
        const char *const fn_large = paths.multifunction ? "t112" : nullptr;
        const char *const fn_small = paths.multifunction ? "t32" : nullptr;
        const size_t min_e5_entries = paths.t112_stages.size();

#if TARGET_OS_IPHONE
        const auto t_load_all0 = Clock::now();
        const auto t_e5_0 = Clock::now();
        const IosE5Env ios_env = make_ios_e5_env();
        const std::string large_stamp_fp =
            stage_cache_fingerprint_for_env(paths.t112_stages, ios_env, fn_large);
        const fs::path large_stamp_file = warm_stamp_path(ios_env.vault_root, large_stamp_fp);
        const bool had_large_stamp = e5rt::has_warm_stamp(large_stamp_file, large_stamp_fp);
        e5rt::E5CacheCounts e5_counts = count_e5_cache_entries(ios_env.os_ver);
        if (!(had_large_stamp && e5rt::is_coherent_warm_cache(e5_counts, min_e5_entries))) {
            sanitize_and_restore_e5_cache(/*reset_if_incomplete=*/true, ios_env.os_ver, ios_env.vault_root,
                                          had_large_stamp ? min_e5_entries : 1);
            e5_counts = count_e5_cache_entries(ios_env.os_ver);
        }
        const double e5_hk_ms = ms_since(t_e5_0);
        const PrecheckedIosE5State prechecked_large{e5_counts, large_stamp_fp, large_stamp_file, had_large_stamp};
        const bool large_e5_warm = had_large_stamp && e5rt::is_coherent_warm_cache(e5_counts, min_e5_entries);
        const bool high_headroom = (avail_bytes >= (1024ULL << 20));
        const bool prewarm_team = (avail_bytes >= (64ULL << 20));
        const bool parallel_warm = e5rt::should_use_parallel_warm_load(
            e5_counts, min_e5_entries, had_large_stamp, static_cast<uint64_t>(avail_bytes));
        // Cold CDHash compilations (!large_e5_warm) and ultra-tight (< 12 MiB headroom) environments serialize ANE
        // stage compilation strictly before mapping cpu_head.safetensors so ANECompilerService gets 100% uncontended
        // NVMe bandwidth and cold appex prewarms stay below Jetsam. During a cold t112 load, skip cold t32 so the
        // user can dictate on t112 immediately, and when avail_bytes >= 512 MiB overlap vocab + cpu_head + LaneTeam
        // behind the final cold stage s_{K-1}. When E5BundleCache is warm (large_e5_warm), even 35 MiB SpeechWorker
        // appex overlaps CohereVocab + clean-mmap CohereCpuHead (~1.6 MiB dirty) behind sequential 1-at-a-time aned
        // XPC stage loading, while high-headroom .app overlaps 3-way LPT stage loading + LaneTeam.
        if (!large_e5_warm || avail_bytes < (12ULL << 20)) {
            bool load_small_now = load_small;
            bool t32_skipped_cold = false;
            std::optional<PrecheckedIosE5State> prechecked_small;
            if (!large_e5_warm && load_small) {
                const std::string small_stamp_fp =
                    stage_cache_fingerprint_for_env(paths.t32_stages, ios_env, fn_small);
                const fs::path small_stamp_file = warm_stamp_path(ios_env.vault_root, small_stamp_fp);
                const bool had_small_stamp = e5rt::has_warm_stamp(small_stamp_file, small_stamp_fp);
                const size_t min_dual_entries = min_e5_entries + paths.t32_stages.size();
                if (e5rt::should_load_ios_small_bucket_on_cold_start(load_small, had_small_stamp, e5_counts,
                                                                    min_dual_entries)) {
                    prechecked_small.emplace(
                        PrecheckedIosE5State{e5_counts, small_stamp_fp, small_stamp_file, had_small_stamp});
                } else {
                    load_small_now = false;
                    t32_skipped_cold = true;
                }
            }
            const bool overlap_head = e5rt::should_overlap_head_on_cold_final_stage(
                large_e5_warm, paths.t112_stages.size(), static_cast<uint64_t>(avail_bytes));
            std::vector<double> t112_ms;
            std::vector<double> t32_ms;
            double rdadvise_ms = 0.0;
            double head_ms = 0.0;
            double t112_total_ms = 0.0;
            double t32_total_ms = 0.0;
            std::optional<CohereBucketChain> small;
            CohereBucketChain large;
            std::optional<CohereCpuHead> head_opt;
            if (overlap_head) {
                std::array<std::exception_ptr, 2> errors{};
                dispatch_group_t group = dispatch_group_create();
                dispatch_queue_t queue = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
                AsyncCpuHeadLoadCtx head_ctx{group,
                                             queue,
                                             paths.weights_path.string(),
                                             paths.vocab_path.string(),
                                             &preloaded_voc,
                                             prewarm_team,
                                             &head_opt,
                                             &head_ms,
                                             &errors[1]};
                bool need_large_snap = false;
                bool need_small_snap = false;
                try {
                    const auto t_l0 = Clock::now();
                    large = make_cohere_chain(paths.t112_stages, bucket_large, enc_hidden,
                                              /*allow_parallel_warm=*/false, fn_large, min_e5_entries, &t112_ms,
                                              &rdadvise_ms, &ios_env, &prechecked_large,
                                              &AsyncCpuHeadLoadCtx::schedule_callback, &head_ctx,
                                              /*defer_async_vault_snapshot=*/true, &need_large_snap);
                    t112_total_ms = ms_since(t_l0);
                } catch (...) {
                    errors[0] = std::current_exception();
                }
                dispatch_group_wait(group, DISPATCH_TIME_FOREVER);
                for (const auto &e : errors) {
                    if (e)
                        std::rethrow_exception(e);
                }
                if (load_small_now) {
                    double small_ra_ms = 0.0;
                    const auto t_s0 = Clock::now();
                    small = make_cohere_chain(paths.t32_stages, bucket_small, enc_hidden,
                                              /*allow_parallel_warm=*/false, fn_small, paths.t32_stages.size(),
                                              &t32_ms, &small_ra_ms, &ios_env,
                                              prechecked_small ? &*prechecked_small : nullptr, nullptr, nullptr,
                                              /*defer_async_vault_snapshot=*/true, &need_small_snap);
                    rdadvise_ms += small_ra_ms;
                    t32_total_ms = ms_since(t_s0);
                }
                if (need_large_snap || need_small_snap)
                    schedule_async_e5_vault_snapshot(ios_env.os_ver, ios_env.vault_root, large_stamp_file,
                                                     large_stamp_fp);
            } else {
                bool need_large_snap = false;
                bool need_small_snap = false;
                const auto t_l0 = Clock::now();
                large = make_cohere_chain(paths.t112_stages, bucket_large, enc_hidden, /*allow_parallel_warm=*/false,
                                          fn_large, min_e5_entries, &t112_ms, &rdadvise_ms, &ios_env,
                                          &prechecked_large, nullptr, nullptr, /*defer_async_vault_snapshot=*/true,
                                          &need_large_snap);
                t112_total_ms = ms_since(t_l0);
                if (load_small_now) {
                    double small_ra_ms = 0.0;
                    const auto t_s0 = Clock::now();
                    small = make_cohere_chain(paths.t32_stages, bucket_small, enc_hidden,
                                              /*allow_parallel_warm=*/false, fn_small, paths.t32_stages.size(),
                                              &t32_ms, &small_ra_ms, &ios_env,
                                              prechecked_small ? &*prechecked_small : nullptr, nullptr, nullptr,
                                              /*defer_async_vault_snapshot=*/true, &need_small_snap);
                    rdadvise_ms += small_ra_ms;
                    t32_total_ms = ms_since(t_s0);
                }
                if (need_large_snap || need_small_snap)
                    schedule_async_e5_vault_snapshot(ios_env.os_ver, ios_env.vault_root, large_stamp_file,
                                                     large_stamp_fp);
                malloc_zone_pressure_relief(nullptr, 0);
                const auto t_h0 = Clock::now();
                CohereVocab voc =
                    preloaded_voc ? std::move(*preloaded_voc) : load_cohere_vocab(paths.vocab_path.string());
                head_opt = load_cohere_cpu_head(paths.weights_path.string(), std::move(voc), prewarm_team);
                head_ms = ms_since(t_h0);
            }
            const double total_ms = ms_since(t_load_all0);
            const double s0 = t112_ms.size() > 0 ? t112_ms[0] : -1.0;
            const double s1 = t112_ms.size() > 1 ? t112_ms[1] : -1.0;
            const double s2 = t112_ms.size() > 2 ? t112_ms[2] : -1.0;
            const double avail_mb = double(avail_bytes) / double(1ULL << 20);
#if !TARGET_OS_SIMULATOR
            const double fp_mb = double(current_phys_footprint_bytes()) / double(1ULL << 20);
#else
            const double fp_mb = -1.0;
#endif
            Transcriber::LoadTiming lt{};
            populate_load_timing_stages(lt, "serial", t112_ms);
            lt.e5_warm = large_e5_warm;
            lt.head_overlapped = overlap_head;
            lt.t32_skipped_cold = t32_skipped_cold;
            lt.e5_hk_ms = e5_hk_ms;
            lt.rdadvise_ms = rdadvise_ms;
            lt.t112_ms = t112_total_ms;
            lt.t32_ms = t32_total_ms;
            lt.head_ms = head_ms;
            lt.overlap_ms = overlap_head ? t112_total_ms : 0.0;
            lt.avail_mb = avail_mb;
            lt.footprint_mb = fp_mb >= 0.0 ? fp_mb : 0.0;

            char line[384];
            std::snprintf(line, sizeof(line),
                          "SILBA_LOAD_TIMING mode=serial warm=%d load_small=%d t32_skipped_cold=%d overlap_head=%d "
                          "avail_mb=%.1f fp_mb=%.1f e5_hk_ms=%.1f rdadvise_ms=%.1f "
                          "t112_ms=%.1f [s0=%.1f s1=%.1f s2=%.1f] t32_ms=%.1f head_ms=%.1f total_ms=%.1f",
                          large_e5_warm ? 1 : 0, load_small_now ? 1 : 0, t32_skipped_cold ? 1 : 0, overlap_head ? 1 : 0,
                          avail_mb, fp_mb, e5_hk_ms, rdadvise_ms, t112_total_ms, s0, s1,
                          s2, t32_total_ms, head_ms, total_ms);
            emit_ios_load_timing_log(line);
            return LoadedCohereCoreML{std::move(*head_opt), std::move(small), std::move(large), lt};
        }

        std::optional<CohereCpuHead> head_opt;
        std::optional<CohereBucketChain> small;
        CohereBucketChain large;
        std::array<std::exception_ptr, 2> errors{};

        dispatch_group_t group = dispatch_group_create();
        dispatch_queue_t queue = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

        double head_ms = 0.0;
        AsyncCpuHeadLoadCtx head_ctx{group,
                                     queue,
                                     paths.weights_path.string(),
                                     paths.vocab_path.string(),
                                     &preloaded_voc,
                                     prewarm_team,
                                     &head_opt,
                                     &head_ms,
                                     &errors[1]};

        const auto t_par0 = Clock::now();
        head_ctx.schedule();

        std::vector<double> t112_ms;
        double rdadvise_ms = 0.0;
        double t112_total_ms = 0.0;
        double t32_total_ms = 0.0;
        bool need_large_snap = false;
        bool need_small_snap = false;
        const bool allow_parallel_stages = high_headroom && parallel_warm;
        try {
            const auto tl0 = Clock::now();
            large = make_cohere_chain(paths.t112_stages, bucket_large, enc_hidden, allow_parallel_stages, fn_large,
                                      min_e5_entries, &t112_ms, &rdadvise_ms, &ios_env, &prechecked_large, nullptr,
                                      nullptr, /*defer_async_vault_snapshot=*/true, &need_large_snap);
            t112_total_ms = ms_since(tl0);
            if (load_small) {
                double small_ra_ms = 0.0;
                const auto ts0 = Clock::now();
                small = make_cohere_chain(paths.t32_stages, bucket_small, enc_hidden, false, fn_small,
                                          paths.t32_stages.size(), nullptr, &small_ra_ms, &ios_env, nullptr, nullptr,
                                          nullptr, /*defer_async_vault_snapshot=*/true, &need_small_snap);
                rdadvise_ms += small_ra_ms;
                t32_total_ms = ms_since(ts0);
            }
        } catch (...) {
            errors[0] = std::current_exception();
        }

        dispatch_group_wait(group, DISPATCH_TIME_FOREVER);
        for (const auto &e : errors) {
            if (e)
                std::rethrow_exception(e);
        }
        if (need_large_snap || need_small_snap)
            schedule_async_e5_vault_snapshot(ios_env.os_ver, ios_env.vault_root, large_stamp_file, large_stamp_fp);
        const double overlap_ms = ms_since(t_par0);
        const double total_ms = ms_since(t_load_all0);
        const double avail_mb = double(avail_bytes) / double(1ULL << 20);
#if !TARGET_OS_SIMULATOR
        const double fp_mb = double(current_phys_footprint_bytes()) / double(1ULL << 20);
#else
        const double fp_mb = -1.0;
#endif
        const char *const warm_mode = allow_parallel_stages ? "parallel_warm" : "serial_warm";
        Transcriber::LoadTiming lt{};
        populate_load_timing_stages(lt, warm_mode, t112_ms);
        lt.e5_warm = true;
        lt.head_overlapped = true;
        lt.t32_skipped_cold = false;
        lt.e5_hk_ms = e5_hk_ms;
        lt.rdadvise_ms = rdadvise_ms;
        lt.t112_ms = t112_total_ms;
        lt.t32_ms = t32_total_ms;
        lt.head_ms = head_ms;
        lt.overlap_ms = overlap_ms;
        lt.avail_mb = avail_mb;
        lt.footprint_mb = fp_mb >= 0.0 ? fp_mb : 0.0;

        char line[384];
        std::snprintf(line, sizeof(line),
                      "SILBA_LOAD_TIMING mode=%s warm=1 load_small=%d avail_mb=%.1f fp_mb=%.1f e5_hk_ms=%.1f "
                      "t112_ms=%.1f t32_ms=%.1f head_ms=%.1f overlap_ms=%.1f total_ms=%.1f",
                      warm_mode, load_small ? 1 : 0, avail_mb, fp_mb, e5_hk_ms, t112_total_ms, t32_total_ms, head_ms,
                      overlap_ms, total_ms);
        emit_ios_load_timing_log(line);

        return LoadedCohereCoreML{std::move(*head_opt), std::move(small), std::move(large), lt};
#else
        // Sequential CoreML stage load avoids 3-way E5 temporary heap spikes on macOS while still overlapping
        // vocabulary + cpu_head.safetensors prefaulting + LaneTeam creation on a concurrent P-core.
        std::optional<CohereCpuHead> head_opt;
        CohereBucketChain large;
        std::optional<CohereBucketChain> small;
        std::array<std::exception_ptr, 2> errors{};

        dispatch_group_t group = dispatch_group_create();
        dispatch_queue_t queue = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

        double head_ms = 0.0;
        AsyncCpuHeadLoadCtx head_ctx{group,
                                     queue,
                                     paths.weights_path.string(),
                                     paths.vocab_path.string(),
                                     &preloaded_voc,
                                     /*prewarm_team=*/true,
                                     &head_opt,
                                     &head_ms,
                                     &errors[1]};

        const auto t_par0 = Clock::now();
        head_ctx.schedule();

        std::vector<double> t112_ms;
        double rdadvise_ms = 0.0;
        double t112_total_ms = 0.0;
        double t32_total_ms = 0.0;
        try {
            const auto tl0 = Clock::now();
            large = make_cohere_chain(paths.t112_stages, bucket_large, enc_hidden, /*allow_parallel_warm=*/false,
                                      fn_large, min_e5_entries, &t112_ms, &rdadvise_ms);
            t112_total_ms = ms_since(tl0);
            if (load_small) {
                double small_ra_ms = 0.0;
                const auto ts0 = Clock::now();
                small = make_cohere_chain(paths.t32_stages, bucket_small, enc_hidden, /*allow_parallel_warm=*/false,
                                          fn_small, paths.t32_stages.size(), nullptr, &small_ra_ms);
                rdadvise_ms += small_ra_ms;
                t32_total_ms = ms_since(ts0);
            }
        } catch (...) {
            errors[0] = std::current_exception();
        }

        dispatch_group_wait(group, DISPATCH_TIME_FOREVER);
        for (const auto &e : errors) {
            if (e)
                std::rethrow_exception(e);
        }
        const double overlap_ms = ms_since(t_par0);
        bool any_cold_stage = false;
        for (const double sm : t112_ms) {
            if (sm >= kColdCompileThresholdMs)
                any_cold_stage = true;
        }
        Transcriber::LoadTiming lt{};
        populate_load_timing_stages(lt, "macos_overlap", t112_ms);
        lt.e5_warm = !any_cold_stage && !t112_ms.empty();
        lt.head_overlapped = true;
        lt.t32_skipped_cold = false;
        lt.rdadvise_ms = rdadvise_ms;
        lt.t112_ms = t112_total_ms;
        lt.t32_ms = t32_total_ms;
        lt.head_ms = head_ms;
        lt.overlap_ms = overlap_ms;
        lt.footprint_mb = double(darwin_phys_footprint_bytes()) / double(1ULL << 20);
        return LoadedCohereCoreML{std::move(*head_opt), std::move(small), std::move(large), lt};
#endif
    }
}

void read_planar_f16_output_to_row_f16(MLMultiArray *arr, int channels, int valid_t, int bucket_cap,
                                       ScratchVec<float16_t> &enc_row, const char *tag, const char *feat_name) {
    size_t c_stride = 0, w_stride = 0;
    coreml::validate_planar_f16_strides(arr, tag, feat_name, &c_stride, &w_stride);
    const size_t needed = coreml::planar_f16_min_bytes(channels, valid_t, c_stride, w_stride);
    const size_t reserve_cap = size_t(std::max(valid_t, bucket_cap)) * size_t(channels);
    if (enc_row.capacity() < reserve_cap) {
        enc_row.clear();
        enc_row.reserve(reserve_cap);
    }
    const size_t n_elem = size_t(valid_t) * size_t(channels);
    enc_row.resize(n_elem);
    float16_t *const dst = enc_row.data();

    __block std::string failure;
    [arr getBytesWithHandler:^(const void *bytes, NSInteger size) {
        if (!bytes || size < 0 || size_t(size) < needed) {
            failure = std::string(tag) + ": " + feat_name + " output buffer too small";
            return;
        }
        const auto *src = static_cast<const float16_t *>(bytes);
        bool finite = false;
        if (w_stride == 1) {
            finite =
                detail::transpose_planar_f16_to_row_f16_checked(src, c_stride, size_t(channels), size_t(valid_t), dst);
        } else {
            for (int c = 0; c < channels; ++c) {
                const size_t row = size_t(c) * c_stride;
                for (int t = 0; t < valid_t; ++t)
                    dst[size_t(t) * size_t(channels) + size_t(c)] = src[row + size_t(t) * w_stride];
            }
            finite = ane_io::all_finite_f16(dst, n_elem);
        }
        if (!finite)
            failure = std::string(tag) + ": non-finite CoreML ANE encoder output";
    }];
    if (!failure.empty())
        throw std::runtime_error(failure);
}

class CohereCoreML final : public CohereBackend {
    std::optional<CohereBucketChain> small_;
    CohereBucketChain large_;
    ScratchVec<float16_t> enc_row_;
    ScratchVec<float16_t> enc_row_next_;
    size_t cached_enc_eff_n_ = 0;
    int cached_enc_mel_frames_ = 0;
    int cached_enc_valid_t_ = 0;
    int cached_enc_bucket_cap_ = 0;
    uint64_t cached_planar_epoch_ = 0;

    void invalidate_cached_encode() noexcept {
        cached_enc_eff_n_ = 0;
        cached_enc_mel_frames_ = 0;
        cached_enc_valid_t_ = 0;
        cached_enc_bucket_cap_ = 0;
        cached_planar_epoch_ = 0;
    }

    uint64_t next_enc_epoch() noexcept {
        ++enc_epoch_;
        if (enc_epoch_ == 0)
            ++enc_epoch_;
        return enc_epoch_;
    }

    // Widens row-major FP16 `src_f16` [valid_t][d_enc] (280 KiB max) into the idle `sub_scratch_.planar` FP32 buffer
    // (already sized to [d_enc][valid_t] by subsampling during frontend preparation and unused throughout decode),
    // achieving 0-ULP bit-exact FP16->FP32 handoff with zero extra scratch allocation (-573 KiB peak RSS), and
    // reusing `sub_scratch_.planar` in O(1) when `epoch` matches `cached_planar_epoch_` on exact-window cache hits.
    const float *widen_enc_row_to_planar(const ScratchVec<float16_t> &src_f16, int valid_t, int d_enc,
                                         uint64_t epoch = 0) {
        const size_t n_elem = size_t(valid_t) * size_t(d_enc);
        if (epoch != 0 && cached_planar_epoch_ == epoch && sub_scratch_.planar.size() >= n_elem)
            return sub_scratch_.planar.data();
        if (src_f16.size() < n_elem)
            throw std::logic_error("cohere-coreml: FP16 encoder handoff buffer smaller than valid_t * enc_hidden");
        float *dst_f32 = dsp::reset_buf(sub_scratch_.planar, n_elem);
        ane_io::f16_to_f32(src_f16.data(), dst_f32, n_elem);
        cached_planar_epoch_ = epoch;
        return dst_f32;
    }

    struct PreparedPiece {
        CohereBucketChain *chain = nullptr;
        int valid_t = 0;
        double frontend_ms = 0.0;
        size_t active_samples = 0;
    };

    explicit CohereCoreML(LoadedCohereCoreML &&loaded)
        : CohereBackend(std::move(loaded.head)), small_(std::move(loaded.small)), large_(std::move(loaded.large)) {
        load_timing_ = loaded.load_timing;
    }

    // Runs CPU mel + 8x Conv2D subsampler and packs FP16 IOSurface inputs/masks while no ANE stage or CPU decoder
    // is in flight (preserving ScratchShareGuard zero-RAM arena sharing and avoiding P-core GCD contention).
    PreparedPiece prepare_piece_inputs(const float *samples, size_t n, double *running_speech_trimmed = nullptr,
                                       bool known_non_silent = false, size_t pretrimmed_eff_n = 0,
                                       bool known_trimmed_non_silent = false) {
        const size_t eff_n = pretrimmed_eff_n > 0 ? pretrimmed_eff_n : trim_trailing_zero_pad(samples, n);
        const bool silent = running_speech_trimmed
                                ? is_piece_silent_or_bleed(samples, eff_n, *running_speech_trimmed)
                                : ((known_trimmed_non_silent || (known_non_silent && eff_n == n))
                                       ? false
                                       : is_silent(samples, eff_n));
        if (!samples || eff_n < size_t(2 * hop) || silent)
            return {};
        const auto t0 = Clock::now();
        int mel_frames = 0;
        const auto &mel = mel_.compute(samples, int(n), mel_frames, mel_scratch_);
        if (mel_frames <= 0)
            return {nullptr, 0, ms_since(t0)};
        cached_planar_epoch_ = 0;
        int valid_t = 0;
        const auto &planar_x = sub_.run(mel.data(), mel_frames, sub_scratch_, valid_t, decoder_.mutable_team(lanes_));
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
            coreml::write_planar_f16_input(b.io_bufs[0].array, planar_x.data(), d_enc, valid_t, dirty_t, b.cap, kTag,
                                           "cohere-coreml: subsampler activation overflows FP16");
            b.last_x_valid_t = valid_t;
            if (valid_t != b.last_mask_t) {
                b.last_mask_t = -1;
                if (b.any_attn_mask && b.in_attn.array != nil)
                    coreml::write_f16_mask(b.in_attn.array, float16_t(0.f), float16_t(-1e4f), valid_t, b.cap, kTag,
                                           "attn_mask");
                coreml::write_f16_mask(b.in_valid.array, float16_t(1.f), float16_t(0.f), valid_t, b.cap, kTag,
                                       "valid_mask");
                b.last_mask_t = valid_t;
            }
        }
        return {&b, valid_t, fe_ms, eff_n};
    }

    static double run_prepared_ane_stages(CohereBucketChain &b, int valid_t, ScratchVec<float16_t> &dst_row) {
        const auto t_ane = Clock::now();
        const int d_enc = b.enc_hidden;
        @autoreleasepool {
            MLMultiArray *final_arr = run_cohere_stages(b, "cohere-coreml:");
            read_planar_f16_output_to_row_f16(final_arr, d_enc, valid_t, b.cap, dst_row, kTag, "enc_final");
        }
        return ms_since(t_ane);
    }

    void record_encoder_timing(const PreparedPiece &prep, double enc_ms) noexcept {
        timing_.encoder_ms += enc_ms;
        timing_.valid_frames += size_t(prep.valid_t);
        timing_.bucket_frames += size_t(prep.chain->cap);
    }

    // Overlaps `next` piece's 100%-ANE encoder chain on `group`/`queue` with `decode_curr()` on the caller thread,
    // rethrowing any decoder or ANE exception cleanly after `dispatch_group_wait` and rotating `enc_row_`.
    template <typename DecodeFn>
    double run_overlapped_ane_and_decode(dispatch_group_t group, dispatch_queue_t queue, const PreparedPiece &next,
                                         bool run_curr_dec, DecodeFn &&decode_curr) {
        const bool run_next_ane = (next.chain != nullptr && next.valid_t > 0);
        double next_enc_ms = 0.0;
        std::exception_ptr ane_err;
        std::exception_ptr dec_err;

        if (run_next_ane) {
            const size_t next_cap =
                size_t(std::max(next.valid_t, next.chain->cap)) * size_t(next.chain->enc_hidden);
            if (enc_row_next_.capacity() < next_cap) {
                enc_row_next_.clear();
                enc_row_next_.reserve(next_cap);
            }
            enc_row_next_.resize(size_t(next.valid_t) * size_t(next.chain->enc_hidden));
            CohereBucketChain *const next_chain = next.chain;
            const int next_vt = next.valid_t;
            ScratchVec<float16_t> *const dst_next = &enc_row_next_;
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
                decode_curr();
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
            record_encoder_timing(next, next_enc_ms);
            std::swap(enc_row_, enc_row_next_);
            (void)next_enc_epoch();
        }
        return next_enc_ms;
    }

  protected:
    int encode_piece(const float *samples, size_t n, const float *&enc_out) override {
        // Lossless exact-window encoder reuse: when a final-stop or settled-tail pass evaluates the identical spoken
        // window (verified bit-for-bit across [0..eff_n) with matching mel frame count), skip mel + subsampler + all 3
        // ANE stages in ~0.001 ms and preserve enc_epoch_ so DecodeSession also skips precompute_cross_kv.
        const size_t eff_n = trim_trailing_zero_pad(samples, n);
        const int mel_frames = int(n / size_t(hop));
        if (samples && eff_n >= size_t(2 * hop) && enc_epoch_ != 0 && cached_enc_valid_t_ > 0 &&
            eff_n == cached_enc_eff_n_ && mel_frames == cached_enc_mel_frames_ &&
            mel_scratch_.prev_len >= int(eff_n) && mel_scratch_.prev_samples.size() >= eff_n &&
            enc_row_.size() >= size_t(cached_enc_valid_t_) * size_t(large_.enc_hidden) &&
            std::memcmp(samples, mel_scratch_.prev_samples.data(), eff_n * sizeof(float)) == 0 &&
            (n == eff_n || !std::signbit(samples[eff_n])) &&
            (size_t(mel_scratch_.prev_len) == eff_n || !std::signbit(mel_scratch_.prev_samples[eff_n]))) {
            mel_scratch_.last_prefix_same = std::min(n, size_t(mel_scratch_.prev_len));
            ++timing_.exact_window_hits;
            timing_.valid_frames += size_t(cached_enc_valid_t_);
            timing_.bucket_frames += size_t(cached_enc_bucket_cap_);
            enc_out = widen_enc_row_to_planar(enc_row_, cached_enc_valid_t_, large_.enc_hidden, enc_epoch_);
            return cached_enc_valid_t_;
        }

        invalidate_cached_encode();
        // CohereBackend::transcribe_words already verified !is_silent(samples, eff_n) and holds ScratchShareGuard.
        const PreparedPiece prep =
            prepare_piece_inputs(samples, n, nullptr, /*known_non_silent=*/false, eff_n, /*known_trimmed_non_silent=*/true);
        timing_.frontend_ms += prep.frontend_ms;
        if (!prep.chain || prep.valid_t <= 0)
            return 0;
        record_encoder_timing(prep, run_prepared_ane_stages(*prep.chain, prep.valid_t, enc_row_));
        const uint64_t ep = next_enc_epoch();
        cached_enc_eff_n_ = eff_n;
        cached_enc_mel_frames_ = mel_frames;
        cached_enc_valid_t_ = prep.valid_t;
        cached_enc_bucket_cap_ = prep.chain->cap;
        enc_out = widen_enc_row_to_planar(enc_row_, prep.valid_t, prep.chain->enc_hidden, ep);
        return prep.valid_t;
    }

    // Heterogeneous double-buffered multi-chunk pipeline: overlaps piece (k + 1)'s 100%-ANE encoder chain with
    // piece k's 8-P-core Matrix8 GQA decoder via structured dispatch_group_t (zero locks/mutexes/semaphores,
    // zero shared cache lines during overlap, bit-identical outputs, and warm P-core DVFS clocks across chunks).
    struct ScopedNextRowRelease {
        ScratchVec<float16_t> &vec;
        ~ScopedNextRowRelease() noexcept { ScratchVec<float16_t>().swap(vec); }
    };

    std::vector<std::vector<Word>> transcribe_planned_pieces(const float *samples,
                                                             const std::vector<PlannedPiece> &plan,
                                                             Language language) override {
        if (plan.size() <= 1)
            return Transcriber::transcribe_planned_pieces(samples, plan, language);

        ScopedNextRowRelease release_next{enc_row_next_};
        invalidate_cached_encode();
        draft_cache_.clear();
        const auto t_pipe0 = Clock::now();
        std::vector<std::vector<Word>> out(plan.size());

        double running_speech_trimmed = 0.0;
        PreparedPiece curr{};
        {
            ScratchShareGuard share(sub_scratch_, dec_scratch_);
            curr = prepare_piece_inputs(samples + plan[0].at, plan[0].size, &running_speech_trimmed);
        }
        timing_.frontend_ms += curr.frontend_ms;
        if (curr.chain && curr.valid_t > 0) {
            record_encoder_timing(curr, run_prepared_ane_stages(*curr.chain, curr.valid_t, enc_row_));
            (void)next_enc_epoch();
        }

        dispatch_group_t group = dispatch_group_create();
        dispatch_queue_t queue = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

        for (size_t k = 0; k < plan.size(); ++k) {
            PreparedPiece next{};
            if (k + 1 < plan.size()) {
                ScratchShareGuard share(sub_scratch_, dec_scratch_);
                next = prepare_piece_inputs(samples + plan[k + 1].at, plan[k + 1].size, &running_speech_trimmed);
                timing_.frontend_ms += next.frontend_ms;
            }
            const bool run_curr_dec = (curr.chain != nullptr && curr.valid_t > 0);
            const size_t curr_at = plan[k].at;
            const size_t curr_sz = plan[k].size;
            const int curr_vt = curr.valid_t;
            (void)run_overlapped_ane_and_decode(group, queue, next, run_curr_dec, [&] {
                const float *enc_f32 =
                    widen_enc_row_to_planar(enc_row_, curr_vt, curr.chain->enc_hidden, enc_epoch_);
                out[k] = decode_encoded_piece(enc_f32, curr_vt, curr_sz, language, nullptr, 0,
                                              curr.active_samples, enc_epoch_);
            });
            if (run_curr_dec && has_uncovered_voiced_hole(samples + curr_at, curr_sz, curr_vt)) {
                ScratchVec<float16_t> saved_enc;
                const uint64_t saved_epoch = enc_epoch_;
                const bool preserve_next = (next.chain != nullptr && next.valid_t > 0);
                if (preserve_next)
                    std::swap(saved_enc, enc_row_);
                if (recover_uncovered_speech(samples + curr_at, curr_sz, curr_sz, curr_vt, language, out[k]))
                    invalidate_cached_encode();
                if (preserve_next) {
                    std::swap(saved_enc, enc_row_);
                    enc_epoch_ = saved_epoch;
                }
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
            int pcm_slot = 0;
        };

        ScopedNextRowRelease release_next{enc_row_next_};
        invalidate_cached_encode();
        timing_ = {};
        draft_cache_.clear();
        const auto t_pipe0 = Clock::now();
        std::optional<ActiveStreamPiece> curr;
        std::array<std::vector<float>, 2> stream_pcm;
        int next_pcm_slot = 0;
        dispatch_group_t group = dispatch_group_create();
        dispatch_queue_t queue = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

        const auto run_stream_coverage_recovery = [&](const ActiveStreamPiece &act, std::vector<Word> &words,
                                                      bool preserve_next_enc) {
            const auto &pcm = stream_pcm[size_t(act.pcm_slot)];
            if (pcm.empty() || !has_uncovered_voiced_hole(pcm.data(), act.size, act.prep.valid_t))
                return;
            ScratchVec<float16_t> saved_enc;
            const uint64_t saved_epoch = enc_epoch_;
            if (preserve_next_enc)
                std::swap(saved_enc, enc_row_);
            const bool changed =
                recover_uncovered_speech(pcm.data(), pcm.size(), act.size, act.prep.valid_t, language, words);
            if (preserve_next_enc) {
                std::swap(saved_enc, enc_row_);
                enc_epoch_ = saved_epoch;
            }
            if (changed)
                invalidate_cached_encode();
        };

        const auto decode_active = [&](const ActiveStreamPiece &act, Timing &tm) -> std::vector<Word> {
            const Timing before = timing_;
            const float *enc_f32 =
                widen_enc_row_to_planar(enc_row_, act.prep.valid_t, act.prep.chain->enc_hidden, enc_epoch_);
            std::vector<Word> words = decode_encoded_piece(enc_f32, act.prep.valid_t, act.size, language,
                                                           nullptr, 0, act.prep.active_samples, enc_epoch_);
            tm = {};
            tm.frontend_ms = act.prep.frontend_ms;
            tm.encoder_ms = act.encoder_ms;
            tm.decoder_ms = timing_.decoder_ms - before.decoder_ms;
            tm.chunks = 1;
            tm.valid_frames = act.prep.valid_t > 0 ? size_t(act.prep.valid_t) : 0;
            tm.bucket_frames = (act.prep.chain && act.prep.valid_t > 0) ? size_t(act.prep.chain->cap) : 0;
            tm.hotword_hits = timing_.hotword_hits - before.hotword_hits;
            tm.draft_offered = timing_.draft_offered - before.draft_offered;
            tm.draft_accepted = timing_.draft_accepted - before.draft_accepted;
            tm.generated_tokens = timing_.generated_tokens - before.generated_tokens;
            tm.decoder_steps = timing_.decoder_steps - before.decoder_steps;
            tm.cross_kv_reuses = timing_.cross_kv_reuses - before.cross_kv_reuses;
            tm.l0_prompt_reuses = timing_.l0_prompt_reuses - before.l0_prompt_reuses;
            return words;
        };
        const auto flush_curr = [&]() {
            if (!curr.has_value())
                return;
            Timing tm{};
            std::vector<Word> words = decode_active(*curr, tm);
            run_stream_coverage_recovery(*curr, words, /*preserve_next_enc=*/false);
            ++timing_.chunks;
            curr.reset();
            emit_piece(std::move(words), tm, false);
        };

        for (;;) {
            bool pulled_silent = false;
            size_t pulled_size = 0;
            PreparedPiece pulled_prep{};
            const int pulled_slot = next_pcm_slot;
            const bool has_next = pull_piece([&](const StreamPieceView &piece) {
                if (piece.size > chunk_limit())
                    throw std::invalid_argument("a piece is longer than the model's chunk limit");
                pulled_silent = piece.silent;
                pulled_size = piece.size;
                if (!pulled_silent && piece.size >= sample_rate / 100) {
                    stream_pcm[size_t(pulled_slot)].assign(piece.samples, piece.samples + piece.size);
                    ScratchShareGuard share(sub_scratch_, dec_scratch_);
                    pulled_prep = prepare_piece_inputs(piece.samples, piece.size, nullptr, /*known_non_silent=*/true);
                } else {
                    stream_pcm[size_t(pulled_slot)].clear();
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

            next_pcm_slot = pulled_slot ^ 1;
            if (!curr.has_value()) {
                const double enc_ms = run_prepared_ane_stages(*pulled_prep.chain, pulled_prep.valid_t, enc_row_);
                record_encoder_timing(pulled_prep, enc_ms);
                (void)next_enc_epoch();
                curr = ActiveStreamPiece{pulled_prep, pulled_size, enc_ms, pulled_slot};
                continue;
            }

            std::vector<Word> curr_words;
            Timing curr_tm{};
            const ActiveStreamPiece finished_curr = *curr;
            const double next_enc_ms = run_overlapped_ane_and_decode(
                group, queue, pulled_prep, /*run_curr_dec=*/true,
                [&] { curr_words = decode_active(finished_curr, curr_tm); });
            run_stream_coverage_recovery(finished_curr, curr_words, /*preserve_next_enc=*/true);

            ++timing_.chunks;
            curr = ActiveStreamPiece{pulled_prep, pulled_size, next_enc_ms, pulled_slot};
            emit_piece(std::move(curr_words), curr_tm, false);
        }

        timing_.elapsed_ms = ms_since(t_pipe0);
    }

  public:
    CohereCoreML(const std::string &model_dir, Precision precision, CoreMLBuckets buckets,
                 const BundleInfo *bundle_info = nullptr)
        : CohereCoreML(load_cohere_coreml(model_dir, precision, buckets, bundle_info)) {}

    const char *encoder_device() const override { return "ANE (CoreML)"; }
    bool has_t32_bucket() const noexcept override { return small_.has_value(); }

    void trim_idle_scratch() override {
        invalidate_cached_encode();
        CohereBackend::trim_idle_scratch();
        ScratchVec<float16_t>().swap(enc_row_);
        ScratchVec<float16_t>().swap(enc_row_next_);
        @autoreleasepool {
            if (small_)
                release_chain_io(*small_);
            release_chain_io(large_);
        }
        malloc_zone_pressure_relief(nullptr, 0);
    }
};

int read_cohere_enc_layers(const fs::path &vocab_path) {
    if (const auto dims = peek_cohere_encoder_dims(vocab_path))
        return dims->enc_layers;
    const CohereVocab voc = load_cohere_vocab(vocab_path.string());
    return voc.enc_layers;
}

bool prewarm_cohere_stages(const std::vector<fs::path> &stage_paths, const char *fn_name, size_t min_coherent_entries,
                           bool reset_if_incomplete) {
    const size_t k_cnt = stage_paths.size();
    if (k_cnt == 0)
        return false;
#if TARGET_OS_IPHONE
    const IosE5Env ios_env = make_ios_e5_env();
    const std::string stamp_fp = stage_cache_fingerprint_for_env(stage_paths, ios_env, fn_name);
    const fs::path stamp_file = warm_stamp_path(ios_env.vault_root, stamp_fp);
    bool had_stamp = e5rt::has_warm_stamp(stamp_file, stamp_fp);
    e5rt::E5CacheCounts e5_counts = count_e5_cache_entries(ios_env.os_ver);
    if (had_stamp && e5rt::is_coherent_warm_cache(e5_counts, min_coherent_entries))
        return false;
    sanitize_and_restore_e5_cache(reset_if_incomplete, ios_env.os_ver, ios_env.vault_root,
                                  had_stamp ? min_coherent_entries : 1);
    e5_counts = count_e5_cache_entries(ios_env.os_ver);
    if (had_stamp && e5rt::is_coherent_warm_cache(e5_counts, min_coherent_entries))
        return false;
    verify_cold_e5_storage_or_throw(stage_paths, false);
#if !TARGET_OS_SIMULATOR
    size_t initial_e5 = e5_counts.e5_bundles;
    uint64_t initial_fp = current_phys_footprint_bytes();
    uint64_t peak_stage_fp = initial_fp;
    bool any_stage_fp_jump = false;
#endif
#else
    (void)min_coherent_entries;
    (void)reset_if_incomplete;
#endif
    bool prewarm_self_healed = false;
    (void)e5rt::advise_stage_readahead(stage_paths[0]);
    for (size_t k = 0; k < k_cnt;) {
#if TARGET_OS_IPHONE
        if (k > 0)
            sanitize_and_restore_e5_cache(/*reset_if_incomplete=*/false, ios_env.os_ver, ios_env.vault_root);
#endif
        if (k + 1 < k_cnt)
            (void)e5rt::advise_stage_readahead(stage_paths[k + 1]);
#if TARGET_OS_IPHONE && !TARGET_OS_SIMULATOR
        const size_t stage_before_e5 = count_compiled_e5_bundles(ios_env.os_ver);
        const uint64_t stage_before_fp = current_phys_footprint_bytes();
#endif
        bool fell_back = false;
        bool did_cold_compile = false;
        try {
            @autoreleasepool {
                MLModel *model = coreml::load_model(stage_paths[k], kTag, fn_name);
                (void)model;
#if TARGET_OS_IPHONE
                snapshot_e5_cache_to_vault(ios_env.os_ver, ios_env.vault_root);
#if !TARGET_OS_SIMULATOR
                const size_t stage_after_e5 = count_compiled_e5_bundles(ios_env.os_ver);
                const uint64_t stage_loaded_fp = current_phys_footprint_bytes();
                did_cold_compile = (stage_after_e5 > stage_before_e5);
                fell_back = e5rt::did_stage_fall_back_to_cpu(stage_before_e5, stage_after_e5, stage_before_fp,
                                                             stage_loaded_fp);
                peak_stage_fp = std::max(peak_stage_fp, stage_loaded_fp);
                if (stage_before_fp > 0 && stage_loaded_fp > stage_before_fp + e5rt::kCpuFallbackFootprintDeltaBytes)
                    any_stage_fp_jump = true;
#endif
#endif
                model = nil;
            }
        } catch (const std::exception &e) {
#if TARGET_OS_IPHONE
            const bool had_prior = has_prior_e5_artifacts_for_current_os(ios_env.os_ver, ios_env.vault_root);
#else
            const bool had_prior = has_prior_e5_artifacts_for_current_os();
#endif
            if (prewarm_self_healed || !had_prior)
                throw;
            prewarm_self_healed = true;
            malloc_zone_pressure_relief(nullptr, 0);
#if TARGET_OS_IPHONE
            purge_e5_cache_vault_and_stamps_for_current_os(ios_env.os_ver, ios_env.vault_root, e.what());
            had_stamp = false;
#if !TARGET_OS_SIMULATOR
            initial_e5 = 0;
            initial_fp = current_phys_footprint_bytes();
            peak_stage_fp = initial_fp;
            any_stage_fp_jump = false;
#endif
            verify_cold_e5_storage_or_throw(stage_paths, false);
#else
            purge_e5_cache_vault_and_stamps_for_current_os(e.what());
#endif
            (void)e5rt::advise_stage_readahead(stage_paths[0]);
            k = 0;
            continue;
        }
        malloc_zone_pressure_relief(nullptr, 0);
#if TARGET_OS_IPHONE && !TARGET_OS_SIMULATOR
        if (fell_back) {
            sanitize_and_restore_e5_cache(/*reset_if_incomplete=*/false, ios_env.os_ver, ios_env.vault_root);
            throw_ane_cpu_fallback_error();
        }
        if (did_cold_compile && (k + 1) < k_cnt && os_proc_available_memory() < (32ULL << 20)) {
            // Low-RAM (< 64 MiB) iOS app extensions retain ~5-8 MiB of CoreML/MIL compiler singletons per cold
            // stage compile (~27 MiB peak against RunningBoard's 35 MiB per-process Jetsam ceiling). Yield
            // cleanly after persisting 1 newly compiled stage so the host recycles the AppExtensionProcess and
            // compiles the next stage from a fresh ~3 MiB heap with zero per-process-limit(7) kills.
            return true;
        }
#else
        (void)fell_back;
        (void)did_cold_compile;
#endif
        ++k;
    }
#if TARGET_OS_IPHONE
#if !TARGET_OS_SIMULATOR
    const size_t final_e5 = count_compiled_e5_bundles(ios_env.os_ver);
    if (e5rt::did_chain_fall_back_to_cpu(initial_e5, final_e5, k_cnt, initial_fp, peak_stage_fp, any_stage_fp_jump)) {
        sanitize_and_restore_e5_cache(/*reset_if_incomplete=*/false, ios_env.os_ver, ios_env.vault_root);
        throw_ane_cpu_fallback_error();
    }
#endif
    sanitize_and_restore_e5_cache(/*reset_if_incomplete=*/false, ios_env.os_ver, ios_env.vault_root);
    if (!had_stamp) {
        e5rt::VaultFileLease lease(resolve_e5_vault_lock_dir(ios_env.vault_root));
        e5rt::write_warm_stamp(stamp_file, stamp_fp);
    }
    snapshot_e5_cache_to_vault(ios_env.os_ver, ios_env.vault_root);
#endif
    malloc_zone_pressure_relief(nullptr, 0);
    return false;
}

} // namespace

std::unique_ptr<Transcriber> make_cohere_coreml_transcriber(const std::string &model_dir, Precision precision,
                                                            CoreMLBuckets buckets, const BundleInfo *bundle_info) {
    return std::make_unique<CohereCoreML>(model_dir, precision, buckets, bundle_info);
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
    validate_stage_dirs(stages, voc.enc_layers, bucket == "encoder_t32" ? bucket_small : bucket_large,
                        paths.multifunction);
    const char *const plan_fn = paths.multifunction ? (bucket == "encoder_t32" ? "t32" : "t112") : nullptr;
#if TARGET_OS_IPHONE
    const IosE5Env ios_env{os_build_version(), ensure_e5_vault_root_dir()};
    const std::string plan_fp = stage_cache_fingerprint(stages, ios_env.os_ver, plan_fn);
    const fs::path plan_file = plan_cache_path(ios_env.vault_root, plan_fp, bucket);
    if (const auto cached = e5rt::read_cached_plan_stats(plan_file, plan_fp))
        return *cached;
    std::unordered_set<std::string> pre_plan_dirs;
    bool pre_plan_snapshot_ok = false;
    {
        const fs::path os_dir = e5_bundle_cache_os_dir(ios_env.os_ver);
        if (!os_dir.empty()) {
            std::error_code pre_ec;
            const fs::file_status st = fs::status(os_dir, pre_ec);
            if (st.type() == fs::file_type::not_found) {
                pre_plan_snapshot_ok = true;
            } else if (!pre_ec && fs::is_directory(st)) {
                for (fs::directory_iterator it(os_dir, pre_ec), end; !pre_ec && it != end; it.increment(pre_ec))
                    pre_plan_dirs.insert(it->path().filename().string());
                pre_plan_snapshot_ok = !pre_ec;
            }
        }
    }
#endif
    CoreMLPlanStats total{};
    for (const fs::path &st : stages) {
        @autoreleasepool {
            const CoreMLPlanStats s = coreml::inspect_mlmodelc_plan_sync(st, kTag, 120, st.string(), plan_fn);
            total.total_ops += s.total_ops;
            total.ane_ops += s.ane_ops;
            total.cpu_ops += s.cpu_ops;
            total.gpu_ops += s.gpu_ops;
            total.ane_cores = std::max(total.ane_cores, s.ane_cores);
        }
#if TARGET_OS_IPHONE
        if (pre_plan_snapshot_ok) {
            const fs::path os_dir = e5_bundle_cache_os_dir(ios_env.os_ver);
            std::error_code cl_ec;
            if (!os_dir.empty() && fs::is_directory(os_dir, cl_ec)) {
                for (fs::directory_iterator it(os_dir, cl_ec), end; !cl_ec && it != end; it.increment(cl_ec)) {
                    if (pre_plan_dirs.count(it->path().filename().string()) == 0) {
                        std::error_code rm_ec;
                        fs::remove_all(it->path(), rm_ec);
                    }
                }
            }
        }
        sanitize_and_restore_e5_cache(/*reset_if_incomplete=*/false, ios_env.os_ver, ios_env.vault_root);
#endif
        malloc_zone_pressure_relief(nullptr, 0);
    }
#if TARGET_OS_IPHONE
    e5rt::write_cached_plan_stats(plan_file, plan_fp, total);
#endif
    return total;
}

double prewarm_cohere_e5_cache(const std::string &model_dir, Precision precision) {
    const auto t0 = Clock::now();
    bool yielded_early = false;
    @autoreleasepool {
        const CohereResolvedPaths paths = resolve_cohere_paths(model_dir, precision, CoreMLBuckets::large_only);
        validate_stage_dirs(paths.t112_stages, read_cohere_enc_layers(paths.vocab_path), bucket_large,
                            paths.multifunction);
        malloc_zone_pressure_relief(nullptr, 0);
        const char *const fn_large = paths.multifunction ? "t112" : nullptr;
        yielded_early =
            prewarm_cohere_stages(paths.t112_stages, fn_large, paths.t112_stages.size(), /*reset_if_incomplete=*/true);
    }
    return yielded_early ? -ms_since(t0) : ms_since(t0);
}

double prewarm_cohere_small_bucket_e5_cache(const std::string &model_dir, Precision precision) {
    const auto t0 = Clock::now();
    bool yielded_early = false;
    @autoreleasepool {
        const CohereResolvedPaths paths = resolve_cohere_paths(model_dir, precision, CoreMLBuckets::both);
        if (!paths.multifunction || paths.t32_stages.empty())
            return ms_since(t0);
#if TARGET_OS_IPHONE
        if (!e5rt::should_enable_ios_small_bucket(!paths.t32_stages.empty(), paths.multifunction,
                                                  static_cast<uint64_t>(os_proc_available_memory()))) {
            return ms_since(t0);
        }
#endif
        validate_stage_dirs(paths.t32_stages, read_cohere_enc_layers(paths.vocab_path), bucket_small,
                            paths.multifunction);
        malloc_zone_pressure_relief(nullptr, 0);
        const size_t min_dual_entries = paths.t112_stages.size() + paths.t32_stages.size();
        yielded_early =
            prewarm_cohere_stages(paths.t32_stages, "t32", min_dual_entries, /*reset_if_incomplete=*/false);
    }
    return yielded_early ? -ms_since(t0) : ms_since(t0);
}

void sync_cohere_e5_cache_vault() {
#if TARGET_OS_IPHONE
    const std::string os_ver = os_build_version();
    const fs::path vault_root = ensure_e5_vault_root_dir();
    if (vault_root.empty())
        return;
    e5rt::VaultFileLease lease(resolve_e5_vault_lock_dir(vault_root));
    reap_dead_compiler_tmp_bundles(e5_bundle_cache_root_dir(), e5_bundle_cache_os_dir(os_ver));
    e5rt::snapshot_e5_cache_to_vault(e5_bundle_cache_os_dir(os_ver), vault_root / os_ver);
#endif
}

void inspect_cohere_coreml_plan_async(
    const std::string &model_dir, Precision precision, const std::string &bucket,
    std::function<void(std::optional<CoreMLPlanStats>, std::string)> completion) {
    const std::string model_dir_copy(model_dir);
    const std::string bucket_copy(bucket);
    auto cb = std::make_shared<std::function<void(std::optional<CoreMLPlanStats>, std::string)>>(std::move(completion));
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        try {
            CoreMLPlanStats s = inspect_cohere_coreml_plan(model_dir_copy, precision, bucket_copy);
            (*cb)(s, {});
        } catch (const std::exception &e) {
            (*cb)(std::nullopt, e.what());
        }
    });
}

} // namespace dictate
