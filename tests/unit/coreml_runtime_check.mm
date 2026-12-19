#include "asr/coreml_runtime.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace dictate::test_support {
namespace {

void check_rt(bool cond, const char *msg) {
    if (!cond)
        throw std::runtime_error(msg);
}

} // namespace

void test_coreml_strided_iosurface_runtime() {
    @autoreleasepool {
        constexpr int kChannels = 8;
        constexpr int kCap = 112;
        constexpr int kPaddedStride = 128; // 112 * 2B = 224B -> 64B-aligned 256B = 128 FP16 elements
        constexpr uint16_t kFp16QuietNaN = 0x7E00u;

        // 1. Native IOSurface-backed make_fp16_array zero-initialization and stride contract.
        const auto native_backing = coreml::make_fp16_array(kChannels, kCap, "coreml-rt-test");
        check_rt(native_backing.array != nil, "make_fp16_array allocates non-nil MLMultiArray");
        check_rt(native_backing.array.strides.count == 4, "make_fp16_array has rank-4 strides");
        const NSInteger native_c_stride = native_backing.array.strides[1].integerValue;
        const NSInteger native_w_stride = native_backing.array.strides[3].integerValue;
        check_rt(native_w_stride == 1 && native_c_stride >= kCap,
                 "make_fp16_array produces contiguous w_stride=1 and c_stride >= cap");

        __block bool all_zero = true;
        [native_backing.array getBytesWithHandler:^(const void *bytes, NSInteger size) {
            const auto *u8 = static_cast<const uint8_t *>(bytes);
            for (NSInteger i = 0; i < size; ++i) {
                if (u8[i] != 0) {
                    all_zero = false;
                    break;
                }
            }
        }];
        check_rt(all_zero, "make_fp16_array zero-initializes full IOSurface including alignment padding");

        // 2. Explicit padded stride (c_stride = 128 > cap = 112) with quiet-NaN poison in [112..128) padding columns.
        //    Any writer or reader that mistakes cap (112) for c_stride (128) immediately hits NaN or corrupts rows.
        std::vector<uint16_t> raw_padded(size_t(kChannels) * size_t(kPaddedStride), kFp16QuietNaN);
        NSError *err = nil;
        MLMultiArray *padded_arr =
            [[MLMultiArray alloc] initWithDataPointer:raw_padded.data()
                                                shape:@[@1, @(kChannels), @1, @(kCap)]
                                             dataType:MLMultiArrayDataTypeFloat16
                                              strides:@[@(kChannels * kPaddedStride), @(kPaddedStride), @(kPaddedStride), @1]
                                          deallocator:nil
                                                error:&err];
        check_rt(padded_arr != nil, "constructed synthetic 128-stride T=112 MLMultiArray");

        constexpr int kValid1 = 73;
        std::vector<float> planar_in1(size_t(kChannels) * size_t(kValid1), 0.f);
        for (int c = 0; c < kChannels; ++c) {
            for (int t = 0; t < kValid1; ++t)
                planar_in1[size_t(c) * size_t(kValid1) + size_t(t)] = float(c + 1) * 0.25f + float(t) * 0.015625f;
        }
        coreml::write_planar_f16_input(padded_arr, planar_in1.data(), kChannels, kValid1, /*dirty_t=*/kCap, kCap,
                                       "coreml-rt-test", "overflow");

        // Verify [0..73) holds exact values, [73..112) was zeroed, and [112..128) NaN poison canaries stayed untouched!
        for (int c = 0; c < kChannels; ++c) {
            const uint16_t *row_bits = raw_padded.data() + size_t(c) * size_t(kPaddedStride);
            for (int t = kValid1; t < kCap; ++t)
                check_rt(row_bits[t] == 0u, "write_planar_f16_input zeroes [valid_t..dirty_t) across 128-stride rows");
            for (int t = kCap; t < kPaddedStride; ++t)
                check_rt(row_bits[t] == kFp16QuietNaN,
                         "write_planar_f16_input never touches [cap..c_stride) alignment padding");
        }

        // Read back row-major [valid_t][channels] from the NaN-padded 128-stride array.
        std::vector<float> row_out1;
        coreml::read_planar_f16_output(padded_arr, kChannels, kValid1, row_out1, "coreml-rt-test", "enc_final");
        check_rt(row_out1.size() == size_t(kValid1) * size_t(kChannels), "read_planar_f16_output output size");
        for (int t = 0; t < kValid1; ++t) {
            for (int c = 0; c < kChannels; ++c) {
                const float exp_v = float(float16_t(planar_in1[size_t(c) * size_t(kValid1) + size_t(t)]));
                check_rt(row_out1[size_t(t) * size_t(kChannels) + size_t(c)] == exp_v,
                         "read_planar_f16_output transposes 128-stride rows without NaN bleed from [112..128)");
            }
        }

        // Copy from 128-stride NaN-padded source into native IOSurface-backed destination and read back.
        coreml::copy_planar_f16_output(padded_arr, kChannels, kCap, native_backing.array, "coreml-rt-test",
                                       "intermediate stage");
        std::vector<float> row_out_copied;
        coreml::read_planar_f16_output(native_backing.array, kChannels, kValid1, row_out_copied, "coreml-rt-test",
                                       "enc_final");
        check_rt(row_out_copied == row_out1,
                 "copy_planar_f16_output -> read_planar_f16_output preserves bit-exact FP16 activations across strides");

        // Shrinking valid_t (73 -> 29) with dirty_t = 73 zeroes [29..73) on the native IOSurface array.
        constexpr int kValid2 = 29;
        std::vector<float> planar_in2(size_t(kChannels) * size_t(kValid2), -0.5f);
        coreml::write_planar_f16_input(native_backing.array, planar_in2.data(), kChannels, kValid2,
                                       /*dirty_t=*/kValid1, kCap, "coreml-rt-test", "overflow");
        std::vector<float> row_out2;
        coreml::read_planar_f16_output(native_backing.array, kChannels, kValid1, row_out2, "coreml-rt-test",
                                       "enc_final");
        for (int t = 0; t < kValid1; ++t) {
            const float expected = (t < kValid2) ? -0.5f : 0.f;
            for (int c = 0; c < kChannels; ++c)
                check_rt(row_out2[size_t(t) * size_t(kChannels) + size_t(c)] == expected,
                         "shrinking valid_t zeroes stale tail [29..73) on native IOSurface MLMultiArray");
        }

        // 3. write_f16_mask active & pad regions on native IOSurface 1-channel mask array.
        const auto mask_backing = coreml::make_fp16_array(1, kCap, "coreml-rt-test");
        coreml::write_f16_mask(mask_backing.array, float16_t(0.f), float16_t(-1e4f), 37, kCap, "coreml-rt-test",
                               "attn_mask");
        std::vector<float> mask_row;
        coreml::read_planar_f16_output(mask_backing.array, 1, kCap, mask_row, "coreml-rt-test", "attn_mask");
        for (int t = 0; t < kCap; ++t) {
            const float expected = (t < 37) ? float(float16_t(0.f)) : float(float16_t(-1e4f));
            check_rt(mask_row[size_t(t)] == expected, "write_f16_mask writes exact active/pad values");
        }

        // 4. Exception safety: FP16 overflow inside with_mutable_planar_f16 unlocks IOSurface cleanly before rethrow.
        std::vector<float> bad_in = planar_in2;
        bad_in[size_t(3) * size_t(kValid2) + 5u] = 1e6f; // exceeds FP16 max (65504)
        bool overflow_threw = false;
        try {
            coreml::write_planar_f16_input(native_backing.array, bad_in.data(), kChannels, kValid2, kValid2, kCap,
                                           "coreml-rt-test", "fp16-overflow-expected");
        } catch (const std::runtime_error &e) {
            overflow_threw = (std::string(e.what()).find("fp16-overflow-expected") != std::string::npos);
        }
        check_rt(overflow_threw, "FP16 overflow inside write_planar_f16_input throws expected runtime_error");

        // Re-locking and writing finite activations immediately afterwards must succeed.
        std::fill(planar_in2.begin(), planar_in2.end(), 0.75f);
        coreml::write_planar_f16_input(native_backing.array, planar_in2.data(), kChannels, kValid2, kValid2, kCap,
                                       "coreml-rt-test", "overflow");
        coreml::read_planar_f16_output(native_backing.array, kChannels, kValid2, row_out2, "coreml-rt-test",
                                       "enc_final");
        for (float v : row_out2)
            check_rt(v == 0.75f, "IOSurface MLMultiArray remains usable and unlocked after caught overflow exception");
    }
}

} // namespace dictate::test_support
