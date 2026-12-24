#include "asr/int8_gemv.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void check(bool ok, const char *what) {
    if (!ok)
        throw std::runtime_error(std::string("failed: ") + what);
}

void verify_shape(size_t rows, size_t cols, bool with_bias, size_t lanes) {
    dictate::simd::Matrix8 m{};
    m.rows = rows;
    m.cols = cols;
    m.w.resize(rows * cols);
    m.scale.resize(rows);
    if (with_bias)
        m.bias.resize(rows);

    std::vector<float> wf(rows * cols), xf(cols);
    for (size_t r = 0; r < rows; ++r) {
        if (with_bias)
            m.bias[r] = float(int(r % 7) - 3) * 0.25f;
        for (size_t c = 0; c < cols; ++c)
            wf[r * cols + c] = std::sin(float((r + 1) * 13 + c * 7) * 0.17f);
        m.scale[r] = dictate::simd::quantize_vec(wf.data() + r * cols, m.w.data() + r * cols, cols);
    }
    for (size_t c = 0; c < cols; ++c)
        xf[c] = std::cos(float(c * 11 + 3) * 0.13f);

    std::vector<int8_t> xq(cols);
    const float xs = dictate::simd::quantize_vec(xf.data(), xq.data(), cols);
    std::vector<float> y(rows, -999.f);
    dictate::simd::gemv8(m, xq.data(), xs, y.data(), lanes);

    for (size_t r = 0; r < rows; ++r) {
        int32_t acc = 0;
        for (size_t c = 0; c < cols; ++c)
            acc += int32_t(m.w[r * cols + c]) * int32_t(xq[c]);
        const float expected = (with_bias ? m.bias[r] : 0.f) + float(acc) * (m.scale[r] * xs);
        check(std::fabs(y[r] - expected) <= 1e-4f * (1.f + std::fabs(expected)), "exact int8 dot match");
    }

    // All-zero input vector must return bias (or 0 when bias-free).
    std::vector<float> zero(cols, 0.f);
    const float zs = dictate::simd::quantize_vec(zero.data(), xq.data(), cols);
    check(zs == 0.f, "zero scale");
    dictate::simd::gemv8(m, xq.data(), zs, y.data(), lanes);
    for (size_t r = 0; r < rows; ++r)
        check(y[r] == (with_bias ? m.bias[r] : 0.f), "zero input output");
}

// A peak so small that 127 / peak overflows used to saturate every non-zero element to +-127 and the negative peak
// to -128, outside the symmetric range; such a vector is zero at float32 resolution of any product it enters.
void verify_tiny_peak() {
    constexpr size_t n = 32;
    std::vector<float> x(n, 0.5e-39f);
    x[1] = -1e-39f;
    std::vector<int8_t> q(n, 99);
    const float s = dictate::simd::quantize_vec(x.data(), q.data(), n);
    check(s == 0.f, "tiny peak quantizes as zero");
    for (const int8_t v : q)
        check(v == 0, "tiny peak leaves no saturated codes");

    // The smallest peaks that still quantize keep the symmetric range and the element ratios.
    for (const float peak : {0x1p-100f, 1e-20f, 1.f, 1e20f}) {
        std::vector<float> y(n, 0.5f * peak);
        y[1] = -peak;
        const float ys = dictate::simd::quantize_vec(y.data(), q.data(), n);
        check(std::fabs(ys * 127.f - peak) <= 1e-6f * peak, "scale is peak / 127");
        check(q[0] == 64 && q[1] == -127, "codes stay in [-127, 127] and keep ratios");
    }
}

void verify_gemm(size_t rows, size_t cols, size_t batch, bool with_bias, size_t lanes) {
    dictate::simd::Matrix8 m{};
    m.rows = rows;
    m.cols = cols;
    m.w.resize(rows * cols);
    m.scale.resize(rows);
    if (with_bias)
        m.bias.resize(rows);

    std::vector<float> wf(rows * cols), xf(batch * cols);
    for (size_t r = 0; r < rows; ++r) {
        if (with_bias)
            m.bias[r] = float(int(r % 7) - 3) * 0.25f;
        for (size_t c = 0; c < cols; ++c)
            wf[r * cols + c] = std::sin(float((r + 1) * 13 + c * 7) * 0.17f);
        m.scale[r] = dictate::simd::quantize_vec(wf.data() + r * cols, m.w.data() + r * cols, cols);
    }

    std::vector<int8_t> xq(batch * cols);
    std::vector<float> xs(batch);
    for (size_t b = 0; b < batch; ++b) {
        if (b == 2 && batch > 3) {
            // Mix an all-zero vector inside a non-zero batch to verify per-batch zero-scale handling.
            std::fill_n(xf.data() + b * cols, cols, 0.f);
        } else {
            for (size_t c = 0; c < cols; ++c)
                xf[b * cols + c] = std::cos(float((b + 1) * 19 + c * 11 + 3) * 0.13f);
        }
        xs[b] = dictate::simd::quantize_vec(xf.data() + b * cols, xq.data() + b * cols, cols);
    }

    std::vector<float> y_gemm(batch * rows, -999.f);
    dictate::simd::gemm8(m, xq.data(), xs.data(), batch, y_gemm.data(), lanes);

    std::vector<float> y_team_gemm(batch * rows, -999.f);
    dictate::simd::LaneTeam team(lanes);
    team.gemm8(m, xq.data(), xs.data(), batch, y_team_gemm.data());

    std::vector<float> y_ref(rows, 0.f);
    std::vector<float> y_team_v(rows, -999.f);
    for (size_t b = 0; b < batch; ++b) {
        dictate::simd::gemv8(m, xq.data() + b * cols, xs[b], y_ref.data(), 1);
        team.gemv8(m, xq.data() + b * cols, xs[b], y_team_v.data());
        for (size_t r = 0; r < rows; ++r) {
            const float exp = y_ref[r];
            const float tol = 1e-5f * (1.f + std::fabs(exp));
            check(std::fabs(y_gemm[b * rows + r] - exp) <= tol, "gemm8 matches gemv8 exactly");
            check(std::fabs(y_team_gemm[b * rows + r] - exp) <= tol, "LaneTeam::gemm8 matches gemv8 exactly");
            check(std::fabs(y_team_v[r] - exp) <= tol, "LaneTeam::gemv8 matches gemv8 exactly");
        }
    }
}
void verify_k_contract_and_canary() {
    // P1.2: Non-multiple-of-16, zero, and > max_k widths must fail loudly before any SIMD read/write.
    std::array<float, 32> x{};
    x.fill(1.f);
    for (size_t n : {size_t(0), size_t(1), size_t(15), size_t(17), size_t(31)}) {
        std::array<int8_t, 34> q{};
        q.fill(42);
        bool rejected = false;
        try {
            (void)dictate::simd::quantize_vec(x.data(), q.data(), n);
        } catch (const std::invalid_argument &) {
            rejected = true;
        }
        check(rejected, "quantize_vec rejects invalid K");
        check(q[n] == 42, "quantize_vec leaves trailing canary untouched on rejected K");
    }

    for (size_t bad_k : {size_t(0), size_t(1), size_t(15), size_t(17), size_t(31),
                         dictate::simd::max_k + 16, size_t(133152)}) {
        bool threw_mat = false;
        try {
            (void)dictate::simd::quantize_matrix(x.data(), nullptr, 1, bad_k);
        } catch (const std::invalid_argument &) {
            threw_mat = true;
        }
        check(threw_mat, "quantize_matrix rejects invalid K");

        std::array<int8_t, 32> dummy_q{};
        float dummy_s = 1.f, dummy_y = 0.f;
        std::array<float, 32> dummy_out{};
        dictate::simd::Matrix8View bad_view(dummy_q.data(), &dummy_s, nullptr, 1, bad_k);

        auto expect_invalid = [&](auto &&fn, const char *what) {
            bool threw = false;
            try {
                fn();
            } catch (const std::invalid_argument &) {
                threw = true;
            }
            check(threw, what);
        };
        expect_invalid([&] { dictate::simd::dequantize_row(bad_view, 0, dummy_out.data()); },
                       "dequantize_row rejects invalid K");
        expect_invalid([&] { dictate::simd::gemv8(bad_view, dummy_q.data(), 1.f, &dummy_y, 1); },
                       "gemv8 rejects invalid K");
        expect_invalid([&] { dictate::simd::gemm8(bad_view, dummy_q.data(), &dummy_s, 1, &dummy_y, 1); },
                       "gemm8 rejects invalid K (batch=1)");
        expect_invalid([&] {
            std::array<float, 2> s2{1.f, 1.f};
            std::array<float, 2> y2{};
            dictate::simd::gemm8(bad_view, dummy_q.data(), s2.data(), 2, y2.data(), 1);
        }, "gemm8 rejects invalid K (batch=2)");
        dictate::simd::LaneTeam team(2);
        expect_invalid([&] { team.gemv8(bad_view, dummy_q.data(), 1.f, &dummy_y); },
                       "LaneTeam::gemv8 rejects invalid K");
        expect_invalid([&] {
            std::array<float, 2> s2{1.f, 1.f};
            std::array<float, 2> y2{};
            team.gemm8(bad_view, dummy_q.data(), s2.data(), 2, y2.data());
        }, "LaneTeam::gemm8 rejects invalid K");
    }

    // Overflowing rows * cols and batch * rows * cols must fail before allocating or indexing.
    {
        bool threw = false;
        try {
            (void)dictate::simd::quantize_matrix(x.data(), nullptr, std::numeric_limits<size_t>::max() / 16u + 1u, 32);
        } catch (const std::invalid_argument &) {
            threw = true;
        }
        check(threw, "quantize_matrix rejects rows * cols size_t overflow");
    }

    // P1.3: Largest aligned safe K = 131056 succeeds cleanly without INT32 wrap across gemv8, gemm8, and LaneTeam.
    {
        constexpr size_t k = dictate::simd::max_k;
        std::vector<int8_t> q(k, 127);
        float s = 1.f, y = 0.f;
        dictate::simd::Matrix8View m(q.data(), &s, nullptr, 1, k);
        dictate::simd::gemv8(m, q.data(), 1.f, &y, 1);
        const float expected = float(int64_t(k) * 16129LL);
        check(y == expected && y > 0.f, "max_k=131056 dot product matches exact positive sum");

        dictate::simd::LaneTeam team(2);
        y = 0.f;
        team.gemv8(m, q.data(), 1.f, &y);
        check(y == expected, "LaneTeam::gemv8 matches max_k exact sum");

        std::vector<int8_t> q2(2 * k, 127);
        std::array<float, 2> s2{1.f, 1.f}, y2{0.f, 0.f};
        team.gemm8(m, q2.data(), s2.data(), 2, y2.data());
        check(y2[0] == expected && y2[1] == expected, "LaneTeam::gemm8 matches max_k exact sum");
    }
}

void verify_nonfinite_rejection() {
    // P2.2: NaN, +Inf, -Inf at any element must throw std::invalid_argument rather than emitting non-finite scales.
    for (const float bad : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(),
                            -std::numeric_limits<float>::infinity()}) {
        for (size_t pos = 0; pos < 32; ++pos) {
            std::array<float, 32> x{};
            std::array<int8_t, 32> q{};
            x[pos] = bad;
            bool rejected = false;
            try {
                (void)dictate::simd::quantize_vec(x.data(), q.data(), x.size());
            } catch (const std::invalid_argument &) {
                rejected = true;
            }
            check(rejected, "quantize_vec rejects non-finite elements at every SIMD lane");
        }

        std::vector<float> mat(2 * 16, 0.f);
        mat[16 + 7] = bad;
        bool rejected_mat = false;
        try {
            (void)dictate::simd::quantize_matrix(mat.data(), nullptr, 2, 16);
        } catch (const std::invalid_argument &) {
            rejected_mat = true;
        }
        check(rejected_mat, "quantize_matrix rejects non-finite matrix row");
    }
}

void verify_wide_scale_product() {
    // P2.3: Subnormal/underflowing s_w * s_x recovers representable normal outputs; overflowing s_w * s_x with
    // zero dot avoids 0 * Inf = NaN across all 5 NEON kernels (r1, r2, r4, tile_4xT, tile_1xT).
    for (const size_t rows : {size_t(1), size_t(2), size_t(4), size_t(5)}) {
        for (const size_t k : {size_t(16), size_t(3072)}) {
            for (const bool with_bias : {false, true}) {
                std::vector<int8_t> w(rows * k, 127), x(2 * k, 127);
                std::vector<float> sw(rows, 0x1p-75f), bias(rows, 0x1p-120f);
                std::array<float, 2> sx{0x1p-75f, 0x1p-75f};
                dictate::simd::Matrix8View m(w.data(), sw.data(), with_bias ? bias.data() : nullptr, rows, k);
                const float expected = float((with_bias ? double(bias[0]) : 0.0) +
                                             double(int64_t(k) * 16129LL) * (double(0x1p-75f) * double(0x1p-75f)));
                check(expected > 0.f, "expected wide scale output is positive");
                if (k == 3072)
                    check(std::isnormal(expected), "expected wide scale output at K=3072 is normal FP32");

                std::vector<float> y(rows, 0.f), yg(2 * rows, 0.f);
                dictate::simd::gemv8(m, x.data(), sx[0], y.data(), 1);
                dictate::simd::gemm8(m, x.data(), sx.data(), 2, yg.data(), 1);
                for (size_t r = 0; r < rows; ++r) {
                    check(y[r] == expected, "gemv8 recovers representable product under scale underflow");
                    check(yg[r] == expected && yg[rows + r] == expected,
                          "gemm8 recovers representable product under scale underflow");
                }

                // Cancelling zero dot with huge scales (2^64 * 2^64 overflows FP32 to +Inf) must not yield NaN.
                std::vector<int8_t> x_cancel(2 * k);
                for (size_t i = 0; i < 2 * k; ++i)
                    x_cancel[i] = (i % 2 == 0) ? 1 : -1;
                std::fill(sw.begin(), sw.end(), 0x1p64f);
                sx = {0x1p64f, 0x1p64f};
                dictate::simd::gemv8(m, x_cancel.data(), sx[0], y.data(), 1);
                dictate::simd::gemm8(m, x_cancel.data(), sx.data(), 2, yg.data(), 1);
                const float expected_cancel = with_bias ? bias[0] : 0.f;
                for (size_t r = 0; r < rows; ++r) {
                    check(y[r] == expected_cancel, "gemv8 avoids 0 * Inf = NaN on cancelling dot");
                    check(yg[r] == expected_cancel && yg[rows + r] == expected_cancel,
                          "gemm8 avoids 0 * Inf = NaN on cancelling dot");
                }
            }
        }
    }
}
void verify_b64_exactness_and_outlier_isolation() {
    // 1. Exact bit-parity between gemv8_b64, gemm8_b64, LaneTeam::gemv8_b64, LaneTeam::gemm8_b64, and scalar FP64 ref
    //    across tail (<64), exact-64, 64+tail, >=1024 r2, and batched L1D-tiled shapes (including zero batch items).
    for (const size_t cols : {size_t(16), size_t(64), size_t(80), size_t(128), size_t(1024), size_t(1104), size_t(3072)}) {
        const size_t n_blk = dictate::simd::act_blocks(cols);
        for (const size_t rows : {size_t(5), size_t(67)}) {
            for (const bool with_bias : {false, true}) {
                std::vector<float> wf(rows * cols);
                std::vector<float> bf(rows, 0.f);
                for (size_t r = 0; r < rows; ++r) {
                    if (with_bias)
                        bf[r] = float(int(r % 5) - 2) * 0.375f;
                    for (size_t c = 0; c < cols; ++c)
                        wf[r * cols + c] = std::sin(float((r + 1) * 11 + c * 5) * 0.19f);
                }
                const auto m = dictate::simd::quantize_matrix(wf.data(), with_bias ? bf.data() : nullptr, rows, cols);
                constexpr size_t batch = 9;
                std::vector<float> xf(batch * cols, 0.f);
                std::vector<int8_t> xq(batch * cols, 0);
                std::vector<float> xs(batch * n_blk, 0.f);
                for (size_t b = 0; b < batch; ++b) {
                    if (b == 3)
                        continue; // all-zero item inside batch
                    for (size_t c = 0; c < cols; ++c) {
                        const float spike = (c == 7) ? 64.f : 1.f;
                        xf[b * cols + c] = spike * std::cos(float((b + 1) * 17 + c * 9) * 0.11f);
                    }
                    const bool nz = dictate::simd::quantize_vec_b64(xf.data() + b * cols, xq.data() + b * cols,
                                                                    xs.data() + b * n_blk, cols);
                    check(nz, "non-zero vector reports non-zero block scales");
                }
                check(!dictate::simd::quantize_vec_b64(xf.data() + 3 * cols, xq.data() + 3 * cols,
                                                       xs.data() + 3 * n_blk, cols),
                      "all-zero vector reports false from quantize_vec_b64");

                std::vector<float> yg(batch * rows, -999.f), ytg(batch * rows, -999.f);
                dictate::simd::gemm8_b64(m, xq.data(), xs.data(), batch, yg.data(), 4);
                dictate::simd::LaneTeam team(4);
                team.gemm8_b64(m, xq.data(), xs.data(), batch, ytg.data());

                std::vector<float> yv(rows, -999.f), ytv(rows, -999.f);
                for (size_t b = 0; b < batch; ++b) {
                    dictate::simd::gemv8_b64(m, xq.data() + b * cols, xs.data() + b * n_blk, yv.data(), 4);
                    team.gemv8_b64(m, xq.data() + b * cols, xs.data() + b * n_blk, ytv.data());
                    for (size_t r = 0; r < rows; ++r) {
                        double acc = 0.0;
                        for (size_t blk = 0; blk < n_blk; ++blk) {
                            const size_t c0 = blk * dictate::simd::act_block_size;
                            const size_t c1 = std::min(cols, c0 + dictate::simd::act_block_size);
                            int32_t s = 0;
                            for (size_t c = c0; c < c1; ++c)
                                s += int32_t(m.w[r * cols + c]) * int32_t(xq[b * cols + c]);
                            acc += double(s) * double(xs[b * n_blk + blk]);
                        }
                        const float expected = float((with_bias ? double(m.bias[r]) : 0.0) + acc * double(m.scale[r]));
                        check(yv[r] == expected, "gemv8_b64 matches FP64 reference bit-for-bit");
                        check(ytv[r] == expected, "LaneTeam::gemv8_b64 matches FP64 reference bit-for-bit");
                        check(yg[b * rows + r] == expected, "gemm8_b64 matches gemv8_b64 bit-for-bit");
                        check(ytg[b * rows + r] == expected, "LaneTeam::gemm8_b64 matches gemv8_b64 bit-for-bit");
                    }
                }
            }
        }
    }

    // 2. Outlier isolation proof: a 160x channel spike in block 0 (matching Cohere dec.final_norm / SwiGLU) must not
    //    degrade quantization fidelity in blocks 1..31 (>15x lower output MSE than full-vector quantize_vec).
    constexpr size_t cols = 2048, rows = 64;
    std::vector<float> wf(rows * cols), xf(cols);
    uint64_t rng = 0x9E3779B97F4A7C15ULL;
    auto next_u = [&]() -> float {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        const uint64_t z = rng * 2685821657736338717ULL;
        return float(int32_t(z >> 40)) / float(1 << 23) - 1.f;
    };
    for (size_t i = 0; i < wf.size(); ++i)
        wf[i] = next_u();
    const auto m = dictate::simd::quantize_matrix(wf.data(), nullptr, rows, cols);
    for (size_t c = 0; c < cols; ++c)
        xf[c] = next_u();
    xf[0] = 160.f; // single high-crest outlier in block 0

    std::vector<float> w_deq(cols), y_exact(rows, 0.f), y_full(rows, 0.f), y_b64(rows, 0.f);
    for (size_t r = 0; r < rows; ++r) {
        dictate::simd::dequantize_row(m, r, w_deq.data());
        double s = 0.0;
        for (size_t c = 0; c < cols; ++c)
            s += double(w_deq[c]) * double(xf[c]);
        y_exact[r] = float(s);
    }
    std::vector<int8_t> q_full(cols), q_b64(cols);
    const float s_full = dictate::simd::quantize_vec(xf.data(), q_full.data(), cols);
    std::vector<float> s_b64(dictate::simd::act_blocks(cols));
    (void)dictate::simd::quantize_vec_b64(xf.data(), q_b64.data(), s_b64.data(), cols);
    dictate::simd::gemv8(m, q_full.data(), s_full, y_full.data(), 1);
    dictate::simd::gemv8_b64(m, q_b64.data(), s_b64.data(), y_b64.data(), 1);
    double mse_full = 0.0, mse_b64 = 0.0;
    for (size_t r = 0; r < rows; ++r) {
        const double df = double(y_full[r]) - double(y_exact[r]);
        const double db = double(y_b64[r]) - double(y_exact[r]);
        mse_full += df * df;
        mse_b64 += db * db;
    }
    check(mse_b64 * 15.0 < mse_full, "block-64 activation quantization isolates channel spike (>15x lower MSE)");
}
void verify_q4_b64_exactness() {
    // Bit-for-bit parity between gemv4_b64, LaneTeam::gemv4_b64, gemm4_b64, LaneTeam::gemm4_b64, and scalar FP32
    // block-64 reference across multiple shapes, row remainders, bias on/off, and zero-scale batch items.
    for (const size_t cols : {size_t(64), size_t(128), size_t(1024), size_t(1280)}) {
        const size_t n_blk = cols / dictate::simd::q4_block_size;
        for (const size_t rows : {size_t(5), size_t(67)}) {
            for (const bool with_bias : {false, true}) {
                std::vector<float> wf(rows * cols);
                std::vector<float> bf(rows, 0.f);
                for (size_t r = 0; r < rows; ++r) {
                    if (with_bias)
                        bf[r] = float(int(r % 5) - 2) * 0.375f;
                    for (size_t c = 0; c < cols; ++c)
                        wf[r * cols + c] = std::sin(float((r + 1) * 11 + c * 5) * 0.19f);
                }
                // Include an all-zero block to verify zero-scale Q4 handling.
                std::fill_n(wf.data(), 64, 0.f);
                const auto m = dictate::simd::quantize_matrix4_b64(wf.data(), with_bias ? bf.data() : nullptr, rows, cols);

                constexpr size_t batch = 9;
                std::vector<float> xf(batch * cols, 0.f);
                std::vector<int8_t> xq(batch * cols, 0);
                std::vector<float> xs(batch * n_blk, 0.f);
                std::vector<int32_t> xb(batch * n_blk, -123456);
                for (size_t b = 0; b < batch; ++b) {
                    if (b == 3) {
                        std::fill_n(xb.data() + b * n_blk, n_blk, 0);
                        continue; // all-zero item inside batch
                    }
                    for (size_t c = 0; c < cols; ++c)
                        xf[b * cols + c] = std::cos(float((b + 1) * 17 + c * 9) * 0.11f);
                    (void)dictate::simd::quantize_vec_b64(xf.data() + b * cols, xq.data() + b * cols,
                                                          xs.data() + b * n_blk, xb.data() + b * n_blk, cols);
                    for (size_t blk = 0; blk < n_blk; ++blk) {
                        int32_t sum = 0;
                        for (size_t j = 0; j < 64u; ++j)
                            sum += int32_t(xq[b * cols + blk * 64u + j]);
                        check(xb[b * n_blk + blk] == sum * 8, "quantize_vec_b64 fused x_bias8 matches 8*sum(q)");
                    }
                }

                std::vector<float> yg(batch * rows, -999.f), ytg(batch * rows, -999.f);
                std::vector<float> ygp(batch * rows, -999.f), ytgp(batch * rows, -999.f);
                std::vector<float> yg_sdot(batch * rows, -999.f), yg_i8mm(batch * rows, -999.f);
                std::vector<float> ytg_sdot(batch * rows, -999.f), ytg_i8mm(batch * rows, -999.f);
                dictate::simd::gemm4_b64(m, xq.data(), xs.data(), batch, yg.data(), 4);
                dictate::simd::gemm4_b64(m, xq.data(), xs.data(), xb.data(), batch, ygp.data(), 4);
                dictate::simd::gemm4_b64_isa(m, xq.data(), xs.data(), xb.data(), batch, yg_sdot.data(), 4,
                                             dictate::simd::GemmIsa::sdot);
                dictate::simd::gemm4_b64_isa(m, xq.data(), xs.data(), xb.data(), batch, yg_i8mm.data(), 4,
                                             dictate::simd::GemmIsa::i8mm);
                dictate::simd::LaneTeam team(4);
                team.gemm4_b64(m, xq.data(), xs.data(), batch, ytg.data());
                team.gemm4_b64(m, xq.data(), xs.data(), xb.data(), batch, ytgp.data());
                team.gemm4_b64_isa(m, xq.data(), xs.data(), xb.data(), batch, ytg_sdot.data(),
                                   dictate::simd::GemmIsa::sdot);
                team.gemm4_b64_isa(m, xq.data(), xs.data(), xb.data(), batch, ytg_i8mm.data(),
                                   dictate::simd::GemmIsa::i8mm);

                std::vector<float> yv(rows, -999.f), ytv(rows, -999.f);
                std::vector<float> yvp(rows, -999.f), ytvp(rows, -999.f);
                const size_t stride = cols >> 1;
                for (size_t b = 0; b < batch; ++b) {
                    dictate::simd::gemv4_b64(m, xq.data() + b * cols, xs.data() + b * n_blk, yv.data(), 4);
                    dictate::simd::gemv4_b64(m, xq.data() + b * cols, xs.data() + b * n_blk, xb.data() + b * n_blk,
                                             yvp.data(), 4);
                    team.gemv4_b64(m, xq.data() + b * cols, xs.data() + b * n_blk, ytv.data());
                    team.gemv4_b64(m, xq.data() + b * cols, xs.data() + b * n_blk, xb.data() + b * n_blk, ytvp.data());
                    for (size_t r = 0; r < rows; ++r) {
                        float acc = 0.f;
                        for (size_t blk = 0; blk < n_blk; ++blk) {
                            const uint8_t *bp = m.w.data() + r * stride + blk * 32u;
                            int32_t s = 0;
                            for (size_t j = 0; j < 32u; ++j) {
                                const int q_lo = int(bp[j] & 0x0Fu) - 8;
                                const int q_hi = int(bp[j] >> 4u) - 8;
                                s += q_lo * int32_t(xq[b * cols + blk * 64u + j]);
                                s += q_hi * int32_t(xq[b * cols + blk * 64u + 32u + j]);
                            }
                            const float eff_s = float(m.scale[r * n_blk + blk]) * xs[b * n_blk + blk];
                            acc = std::fma(float(s), eff_s, acc);
                        }
                        const float expected = with_bias ? (m.bias[r] + acc) : acc;
                        check(yv[r] == expected, "gemv4_b64 matches scalar reference bit-for-bit");
                        check(yvp[r] == expected, "gemv4_b64(x_bias8) matches scalar reference bit-for-bit");
                        check(ytv[r] == expected, "LaneTeam::gemv4_b64 matches scalar reference bit-for-bit");
                        check(ytvp[r] == expected, "LaneTeam::gemv4_b64(x_bias8) matches scalar reference bit-for-bit");
                        check(yg[b * rows + r] == expected, "gemm4_b64 matches gemv4_b64 bit-for-bit");
                        check(ygp[b * rows + r] == expected, "gemm4_b64(x_bias8) matches gemv4_b64 bit-for-bit");
                        check(yg_sdot[b * rows + r] == expected, "gemm4_b64 sdot matches scalar ref 0-ULP");
                        check(yg_i8mm[b * rows + r] == yg_sdot[b * rows + r], "gemm4_b64 i8mm matches sdot 0-ULP");
                        check(ytg[b * rows + r] == expected, "LaneTeam::gemm4_b64 matches gemv4_b64 bit-for-bit");
                        check(ytgp[b * rows + r] == expected, "LaneTeam::gemm4_b64(x_bias8) matches gemv4_b64 bit-for-bit");
                        check(ytg_sdot[b * rows + r] == expected, "LaneTeam::gemm4_b64 sdot matches scalar ref 0-ULP");
                        check(ytg_i8mm[b * rows + r] == ytg_sdot[b * rows + r],
                              "LaneTeam::gemm4_b64 i8mm matches sdot 0-ULP");
                    }
                }
            }
        }
    }

    // Reject invalid K (not multiple of 64) and non-finite weights loudly.
    std::array<float, 64> bad{};
    bad.fill(1.f);
    for (const size_t bad_k : {size_t(0), size_t(16), size_t(32), size_t(48)}) {
        bool threw = false;
        try {
            (void)dictate::simd::quantize_matrix4_b64(bad.data(), nullptr, 1, bad_k);
        } catch (const std::invalid_argument &) {
            threw = true;
        }
        check(threw, "quantize_matrix4_b64 rejects K not multiple of 64");
    }
    bad[5] = std::numeric_limits<float>::quiet_NaN();
    bool threw_nan = false;
    try {
        (void)dictate::simd::quantize_matrix4_b64(bad.data(), nullptr, 1, 64);
    } catch (const std::invalid_argument &) {
        threw_nan = true;
    }
    check(threw_nan, "quantize_matrix4_b64 rejects NaN weights");
}
void verify_i8mm_batch15_q4_extremes() {
    // Exercise 4x8 x-packed i8mm + 4x4/4x2/1 sdot tails (batch = 15, non-mult-of-4 rows = 13) with extreme INT8 inputs.
    constexpr size_t rows = 13, cols = 128, batch = 15;
    std::vector<int8_t> x8(batch * cols);
    std::vector<float> wf(rows * cols), xs(batch * (cols / 64u), 1.f), bias(rows, 0.5f);
    for (size_t i = 0; i < x8.size(); ++i)
        x8[i] = static_cast<int8_t>((int(i * 53u + 7u) % 255) - 127);
    x8[0] = -128;
    for (size_t i = 0; i < wf.size(); ++i)
        wf[i] = std::sin(float(i + 1) * 0.21f);
    const auto m4 = dictate::simd::quantize_matrix4_b64(wf.data(), bias.data(), rows, cols);
    std::vector<int32_t> xb(batch * (cols / 64u), 0);
    for (size_t t = 0; t < batch; ++t) {
        for (size_t b = 0; b < cols / 64u; ++b) {
            int32_t sum = 0;
            for (size_t j = 0; j < 64u; ++j)
                sum += int32_t(x8[t * cols + b * 64u + j]);
            xb[t * (cols / 64u) + b] = sum * 8;
        }
    }
    std::vector<float> y_sdot(batch * rows), y_i8mm(batch * rows);
    dictate::simd::LaneTeam team(2);
    team.gemm4_b64_isa(m4, x8.data(), xs.data(), xb.data(), batch, y_sdot.data(), dictate::simd::GemmIsa::sdot);
    team.gemm4_b64_isa(m4, x8.data(), xs.data(), xb.data(), batch, y_i8mm.data(), dictate::simd::GemmIsa::i8mm);
    for (size_t i = 0; i < y_sdot.size(); ++i)
        check(y_i8mm[i] == y_sdot[i], "i8mm Q4_b64 batch=15 extreme INT8 matches sdot 0-ULP");
}

void verify_q4_b64_prepacked_multiblock_and_hooks() {
    // Exercises hoisted pre-packed x8 panels across multi-row_blk (rows = 384 > 32) and multi-batch_blk
    // (cols = 1280 -> raw batch_blk = 60 -> i8mm batch_blk = 56 across batch in {32, 60, 63, 112}),
    // unaligned caller xp_scratch offsets, and RowChunkHook tile-alignment invariants on gemv4_b64 + gemm4_b64.
    constexpr size_t rows = 384, cols = 1280;
    const size_t n_blk = cols / dictate::simd::q4_block_size;
    std::vector<float> wf(rows * cols), bias(rows);
    for (size_t r = 0; r < rows; ++r) {
        bias[r] = float(int(r % 9) - 4) * 0.125f;
        for (size_t c = 0; c < cols; ++c)
            wf[r * cols + c] = std::sin(float((r + 3) * 13 + c * 7) * 0.09f);
    }
    const auto m4 = dictate::simd::quantize_matrix4_b64(wf.data(), bias.data(), rows, cols);

    constexpr size_t max_batch = 112;
    std::vector<float> xf(max_batch * cols);
    std::vector<int8_t> xq(max_batch * cols);
    std::vector<float> xs(max_batch * n_blk);
    std::vector<int32_t> xb(max_batch * n_blk);
    for (size_t b = 0; b < max_batch; ++b) {
        for (size_t c = 0; c < cols; ++c)
            xf[b * cols + c] = std::cos(float((b + 1) * 19 + c * 11) * 0.07f);
        (void)dictate::simd::quantize_vec_b64(xf.data() + b * cols, xq.data() + b * cols, xs.data() + b * n_blk,
                                              xb.data() + b * n_blk, cols);
    }

    struct HookCheckCtx {
        size_t total_rows = 0;
        std::array<std::atomic<uint32_t>, rows> seen{};
        std::atomic<bool> aligned_ok{true};
    };
    const auto row_hook = [](void *raw, size_t /*lane*/, size_t r0, size_t r1) {
        auto &c = *static_cast<HookCheckCtx *>(raw);
        if ((r0 % dictate::simd::hook_row_tile) != 0u ||
            (r1 != c.total_rows && (r1 % dictate::simd::hook_row_tile) != 0u)) {
            c.aligned_ok.store(false, std::memory_order_relaxed);
        }
        for (size_t r = r0; r < r1; ++r)
            c.seen[r].fetch_add(1u, std::memory_order_relaxed);
    };

    for (const size_t lanes : {size_t(1), size_t(8)}) {
        dictate::simd::LaneTeam team(lanes);
        // 1. gemv4_b64 RowChunkHook on non-zero and all-zero x_scales.
        {
            HookCheckCtx hctx{};
            hctx.total_rows = rows;
            std::vector<float> y_hook(rows, -999.f), y_ref(rows, -777.f);
            dictate::simd::team_gemv4_b64_hook(team, m4, xq.data(), xs.data(), xb.data(), y_hook.data(), row_hook,
                                               &hctx);
            team.gemv4_b64(m4, xq.data(), xs.data(), xb.data(), y_ref.data());
            check(hctx.aligned_ok.load(std::memory_order_relaxed), "gemv4_b64 hook chunks align to hook_row_tile");
            for (size_t r = 0; r < rows; ++r) {
                check(hctx.seen[r].load(std::memory_order_relaxed) == 1u, "gemv4_b64 hook visits every row once");
                check(y_hook[r] == y_ref[r], "gemv4_b64 hook preserves 0-ULP output parity");
            }

            HookCheckCtx zctx{};
            zctx.total_rows = rows;
            std::vector<float> z_scales(n_blk, 0.f);
            dictate::simd::team_gemv4_b64_hook(team, m4, xq.data(), z_scales.data(), nullptr, y_hook.data(), row_hook,
                                               &zctx);
            for (size_t r = 0; r < rows; ++r) {
                check(zctx.seen[r].load(std::memory_order_relaxed) == 1u,
                      "gemv4_b64 all-zero fast path invokes RowChunkHook");
                check(y_hook[r] == bias[r], "gemv4_b64 all-zero fast path returns exact bias");
            }
        }

        // 2. Arbitrary-batch (2..7 prompt/draft tails + multi-batch_blk 63/74/112) 0-ULP parity across sdot, i8mm,
        //    prepack_gemm4_x_panels, caller xp_scratch, and gemv4_b64, verifying trailing output canary preservation.
        std::vector<int8_t> xp_arena((max_batch + 2u) * cols + 256u, int8_t(0x5A));
        for (const size_t batch : {size_t(2), size_t(3), size_t(4), size_t(5), size_t(6), size_t(7), size_t(9),
                                   size_t(14), size_t(15), size_t(23), size_t(29), size_t(32), size_t(60),
                                   size_t(63), size_t(74), size_t(112)}) {
            std::vector<float> y_sdot(batch * rows, -1.f), y_i8mm(batch * rows + rows, -77.f), y_sc(batch * rows, -3.f);
            team.gemm4_b64_isa(m4, xq.data(), xs.data(), xb.data(), batch, y_sdot.data(),
                               dictate::simd::GemmIsa::sdot);
            team.gemm4_b64_isa(m4, xq.data(), xs.data(), xb.data(), batch, y_i8mm.data(),
                               dictate::simd::GemmIsa::i8mm);
            for (size_t c_i = 0; c_i < rows; ++c_i)
                check(y_i8mm[batch * rows + c_i] == -77.f, "i8mm tail panel preserves trailing output canary");
            y_i8mm.resize(batch * rows);

            HookCheckCtx hctx{};
            hctx.total_rows = rows;
            // Deliberately pass misaligned (+37 B) scratch base to verify internal 128 B alignment up-rounding.
            dictate::simd::team_gemm4_b64_scratch(team, m4, xq.data(), xs.data(), xb.data(), batch, y_sc.data(),
                                                  xp_arena.data() + 37, xp_arena.size() - 37u, row_hook, &hctx,
                                                  dictate::simd::GemmIsa::i8mm);
            check(hctx.aligned_ok.load(std::memory_order_relaxed), "gemm4_b64 hook chunks align to hook_row_tile");
            for (size_t r = 0; r < rows; ++r)
                check(hctx.seen[r].load(std::memory_order_relaxed) == 1u, "gemm4_b64 hook visits every row once");

            // Also verify 32-row & 64-row sub-head hook_tiles (used by fused Q4_b64 precompute_cross_kv) preserve 0-ULP parity.
            std::vector<float> y_sc32(batch * rows, -5.f);
            HookCheckCtx hctx32{};
            hctx32.total_rows = rows;
            const auto row_hook32 = [](void *raw, size_t /*lane*/, size_t r0, size_t r1) {
                auto &c = *static_cast<HookCheckCtx *>(raw);
                if ((r0 % 32u) != 0u || (r1 != c.total_rows && (r1 % 32u) != 0u))
                    c.aligned_ok.store(false, std::memory_order_relaxed);
                for (size_t r = r0; r < r1; ++r)
                    c.seen[r].fetch_add(1u, std::memory_order_relaxed);
            };
            dictate::simd::team_gemm4_b64_scratch(team, m4, xq.data(), xs.data(), xb.data(), batch, y_sc32.data(),
                                                  xp_arena.data(), xp_arena.size(), row_hook32, &hctx32,
                                                  dictate::simd::GemmIsa::i8mm, 32u);
            check(hctx32.aligned_ok.load(std::memory_order_relaxed), "gemm4_b64 32-row hook chunks align to 32");
            for (size_t r = 0; r < rows; ++r)
                check(hctx32.seen[r].load(std::memory_order_relaxed) == 1u, "gemm4_b64 32-row hook visits every row once");
            check(y_sc32 == y_sc, "gemm4_b64 32-row hook_tile matches 128-row hook_tile 0-ULP");

            std::vector<float> y_sc64(batch * rows, -4.f);
            HookCheckCtx hctx64{};
            hctx64.total_rows = rows;
            const auto row_hook64 = [](void *raw, size_t /*lane*/, size_t r0, size_t r1) {
                auto &c = *static_cast<HookCheckCtx *>(raw);
                if ((r0 % 64u) != 0u || (r1 != c.total_rows && (r1 % 64u) != 0u))
                    c.aligned_ok.store(false, std::memory_order_relaxed);
                for (size_t r = r0; r < r1; ++r)
                    c.seen[r].fetch_add(1u, std::memory_order_relaxed);
            };
            dictate::simd::team_gemm4_b64_scratch(team, m4, xq.data(), xs.data(), xb.data(), batch, y_sc64.data(),
                                                  xp_arena.data(), xp_arena.size(), row_hook64, &hctx64,
                                                  dictate::simd::GemmIsa::i8mm, 64u);
            check(hctx64.aligned_ok.load(std::memory_order_relaxed), "gemm4_b64 64-row hook chunks align to 64");
            for (size_t r = 0; r < rows; ++r)
                check(hctx64.seen[r].load(std::memory_order_relaxed) == 1u, "gemm4_b64 64-row hook visits every row once");
            check(y_sc64 == y_sc, "gemm4_b64 64-row hook_tile matches 128-row hook_tile 0-ULP");

            // Verify once-per-tick prepack_gemm4_x_panels + prepacked_xp reuse matches per-layer packing 0-ULP.
            const int8_t *prepacked = dictate::simd::prepack_gemm4_x_panels(
                team, cols, xq.data(), batch, xp_arena.data() + 19, xp_arena.size() - 19u,
                dictate::simd::GemmIsa::i8mm);
            if (team.has_i8mm()) {
                if (batch < 6u) {
                    check(prepacked == nullptr, "prepack_gemm4_x_panels skips packing below batch=6 crossover");
                } else {
                    check(prepacked != nullptr && (reinterpret_cast<uintptr_t>(prepacked) & 127u) == 0u,
                          "prepack_gemm4_x_panels returns 128B-aligned packed pointer on FEAT_I8MM");
                std::vector<float> y_pre(batch * rows, -5.f);
                HookCheckCtx hctx_pre{};
                hctx_pre.total_rows = rows;
                dictate::simd::team_gemm4_b64_scratch(team, m4, xq.data(), xs.data(), xb.data(), batch, y_pre.data(),
                                                      nullptr, 0, row_hook64, &hctx_pre,
                                                      dictate::simd::GemmIsa::i8mm, 64u, prepacked);
                    check(y_pre == y_sc, "prepacked_xp multi-layer reuse matches gemm4_b64 0-ULP");
                }
            }

            std::vector<float> y_v(rows);
            for (size_t b = 0; b < batch; ++b) {
                team.gemv4_b64(m4, xq.data() + b * cols, xs.data() + b * n_blk, xb.data() + b * n_blk, y_v.data());
                for (size_t r = 0; r < rows; ++r) {
                    const float ref = y_v[r];
                    check(y_sdot[b * rows + r] == ref, "multi-block gemm4_b64 sdot matches gemv4_b64 0-ULP");
                    check(y_i8mm[b * rows + r] == ref, "multi-block prepacked gemm4_b64 i8mm matches gemv4_b64 0-ULP");
                    check(y_sc[b * rows + r] == ref, "caller-scratch hooked gemm4_b64 i8mm matches gemv4_b64 0-ULP");
                }
            }
        }
    }

    // 3. Wide cols = 4096 (> 3072) 128B-linear FEAT_I8MM 4x8 prepack + GEMM 0-ULP parity vs SDOT & gemv4_b64.
    {
        constexpr size_t wide_rows = 64, wide_cols = 4096, wide_batch = 16;
        constexpr size_t wide_blk = wide_cols / dictate::simd::q4_block_size;
        std::vector<float> ww(wide_rows * wide_cols);
        for (size_t i = 0; i < ww.size(); ++i)
            ww[i] = 0.05f * std::sin(float(i + 3) * 0.029f);
        const auto wm4 = dictate::simd::quantize_matrix4_b64(ww.data(), nullptr, wide_rows, wide_cols);
        std::vector<float> wxf(wide_batch * wide_cols), wxs(wide_batch * wide_blk);
        std::vector<int8_t> wxq(wide_batch * wide_cols);
        std::vector<int32_t> wxb(wide_batch * wide_blk);
        for (size_t b = 0; b < wide_batch; ++b) {
            for (size_t c = 0; c < wide_cols; ++c)
                wxf[b * wide_cols + c] = std::cos(float((b + 1) * 13 + c * 7) * 0.05f);
            (void)dictate::simd::quantize_vec_b64(wxf.data() + b * wide_cols, wxq.data() + b * wide_cols,
                                                  wxs.data() + b * wide_blk, wxb.data() + b * wide_blk, wide_cols);
        }
        dictate::simd::LaneTeam wteam(4);
        std::vector<int8_t> wxp(wide_batch * wide_cols + 256u);
        const int8_t *wpre = dictate::simd::prepack_gemm4_x_panels(
            wteam, wide_cols, wxq.data(), wide_batch, wxp.data() + 11, wxp.size() - 11u, dictate::simd::GemmIsa::i8mm);
        if (wteam.has_i8mm())
            check(wpre != nullptr, "prepack_gemm4_x_panels supports wide cols=4096 (> 3072)");
        std::vector<float> wy_sdot(wide_batch * wide_rows, -1.f), wy_i8mm(wide_batch * wide_rows, -2.f);
        wteam.gemm4_b64_isa(wm4, wxq.data(), wxs.data(), wxb.data(), wide_batch, wy_sdot.data(),
                            dictate::simd::GemmIsa::sdot);
        dictate::simd::team_gemm4_b64_scratch(wteam, wm4, wxq.data(), wxs.data(), wxb.data(), wide_batch,
                                              wy_i8mm.data(), nullptr, 0, nullptr, nullptr,
                                              dictate::simd::GemmIsa::i8mm, dictate::simd::hook_row_tile, wpre);
        check(wy_sdot == wy_i8mm, "wide cols=4096 128B-linear FEAT_I8MM 4x8 matches SDOT 0-ULP");
    }
}

void verify_w1_b64_exactness_and_hooks() {
    const auto scalar_w1_ref = [](dictate::simd::Matrix1View m, const int8_t *x_row, const float *xs_row, float *y_out) {
        const size_t n_blocks = m.cols / dictate::simd::w1_block_size;
        const size_t tile_row_bytes = n_blocks * dictate::simd::w1_tile_bytes;
        std::vector<int8_t> q5_all(m.cols, 0);
        std::vector<float> lsc(n_blocks, 0.f), xsum(n_blocks, 0.f);
        for (size_t b = 0; b < n_blocks; ++b) {
            const float xs = xs_row[b];
            if (!(xs != 0.f))
                continue;
            int32_t sq = 0;
            float peak = 0.f;
            std::array<float, 64> xg{};
            for (size_t j = 0; j < 64u; ++j) {
                const int8_t qv = x_row[b * 64u + j];
                sq += int32_t(qv);
                xg[j] = float(qv) * static_cast<float>(m.col_gain[b * 64u + j]);
                peak = std::max(peak, std::fabs(xg[j]));
            }
            xsum[b] = float(sq) * xs;
            if (!(peak >= 0x1p-100f))
                continue;
            lsc[b] = xs * (peak * (1.f / 31.f));
            const float inv = 31.f / peak;
            for (size_t j = 0; j < 64u; ++j) {
                const int32_t qi = std::clamp(int32_t(std::nearbyint(xg[j] * inv)), -31, 31);
                q5_all[b * 64u + j] = static_cast<int8_t>(qi);
            }
        }
        for (size_t r = 0; r < m.rows; ++r) {
            const size_t rt = r / dictate::simd::w1_row_tile;
            const size_t rem = r % dictate::simd::w1_row_tile;
            const size_t lane = rem & 15u;
            const bool hi_half = (rem >= 16u);
            float acc = 0.f;
            for (size_t b = 0; b < n_blocks; ++b) {
                const uint8_t *tp = m.w + rt * tile_row_bytes + b * dictate::simd::w1_tile_bytes;
                int32_t dot = 0;
                for (size_t k4 = 0; k4 < 16u; ++k4) {
                    const uint8_t packed = tp[k4 * 16u + lane];
                    const uint8_t nib = hi_half ? uint8_t(packed >> 4u) : uint8_t(packed & 0x0Fu);
                    for (size_t i = 0; i < 4u; ++i) {
                        const int32_t qv = int32_t(q5_all[b * 64u + k4 * 4u + i]);
                        dot += ((nib & (1u << i)) != 0u) ? -qv : qv;
                    }
                }
                const float b1 = static_cast<float>(m.mean[r * n_blocks + b]);
                const float s1 = static_cast<float>(m.scale[r * n_blocks + b]);
                acc = std::fma(b1, xsum[b], acc);
                acc = std::fma(float(dot), s1 * lsc[b], acc);
            }
            y_out[r] = m.bias ? (m.bias[r] + acc) : acc;
        }
    };

    for (const size_t cols : {size_t(64), size_t(128), size_t(1024), size_t(4160)}) {
        const size_t n_blk = cols / dictate::simd::w1_block_size;
        for (const size_t rows : {size_t(1), size_t(13), size_t(32), size_t(35), size_t(129)}) {
            if (cols == 4160u && rows > 35u)
                continue;
            for (const bool with_bias : {false, true}) {
                std::vector<float> wf(rows * cols), bias(rows);
                for (size_t r = 0; r < rows; ++r) {
                    bias[r] = float(int(r % 7) - 3) * 0.25f;
                    const float row_amp = 0.05f + 0.02f * float(r % 5);
                    for (size_t c = 0; c < cols; ++c) {
                        const float col_amp = 0.4f + 1.8f * float((c % 17) + 1) / 17.f;
                        wf[r * cols + c] = row_amp * col_amp * std::sin(float((r + 2) * 19 + c * 11) * 0.13f) -
                                           0.03f * float(int((r + c) % 3) - 1);
                    }
                }
                const auto m1 = dictate::simd::quantize_matrix1_b64(wf.data(), with_bias ? bias.data() : nullptr, rows,
                                                                    cols);
                constexpr size_t batch = 19; // spans kW1BatchBlk=16 + 2 + 1 tail
                std::vector<float> xf(batch * cols), xs(batch * n_blk);
                std::vector<int8_t> xq(batch * cols);
                std::vector<int32_t> xb(batch * n_blk);
                for (size_t b = 0; b < batch; ++b) {
                    for (size_t c = 0; c < cols; ++c)
                        xf[b * cols + c] = (b == 3 && c < 64u) ? 0.f : std::cos(float((b + 1) * 23 + c * 7) * 0.09f);
                    (void)dictate::simd::quantize_vec_b64(xf.data() + b * cols, xq.data() + b * cols,
                                                          xs.data() + b * n_blk, xb.data() + b * n_blk, cols);
                }

                for (const size_t lanes : {size_t(1), size_t(4), size_t(8)}) {
                    dictate::simd::LaneTeam team(lanes);
                    std::vector<float> yg_free(batch * rows, -11.f), yg_team(batch * rows, -22.f),
                        yg_xb(batch * rows + 4u, -77.f);
                    dictate::simd::gemm1_b64(m1, xq.data(), xs.data(), batch, yg_free.data(), lanes);
                    team.gemm1_b64(m1, xq.data(), xs.data(), batch, yg_team.data());
                    team.gemm1_b64(m1, xq.data(), xs.data(), xb.data(), batch, yg_xb.data());
                    for (size_t c_i = 0; c_i < 4u; ++c_i)
                        check(yg_xb[batch * rows + c_i] == -77.f, "gemm1_b64 preserves trailing output canary");
                    for (size_t b = 0; b < batch; ++b) {
                        std::vector<float> y_ref(rows, 0.f), yv_free(rows, -1.f), yv_team(rows, -2.f),
                            yv_xb(rows + 3u, -55.f);
                        scalar_w1_ref(m1, xq.data() + b * cols, xs.data() + b * n_blk, y_ref.data());
                        dictate::simd::gemv1_b64(m1, xq.data() + b * cols, xs.data() + b * n_blk, yv_free.data(),
                                                 lanes);
                        team.gemv1_b64(m1, xq.data() + b * cols, xs.data() + b * n_blk, yv_team.data());
                        team.gemv1_b64(m1, xq.data() + b * cols, xs.data() + b * n_blk, xb.data() + b * n_blk,
                                       yv_xb.data());
                        check(yv_xb[rows] == -55.f && yv_xb[rows + 1u] == -55.f, "gemv1_b64 preserves tail canary");
                        for (size_t r = 0; r < rows; ++r) {
                            const float exp_v = y_ref[r];
                            check(yv_free[r] == exp_v, "gemv1_b64 matches scalar ref 0-ULP");
                            check(yv_team[r] == exp_v, "LaneTeam::gemv1_b64 matches scalar ref 0-ULP");
                            check(yv_xb[r] == exp_v, "LaneTeam::gemv1_b64(x_bias8) matches scalar ref 0-ULP");
                            check(yg_free[b * rows + r] == exp_v, "gemm1_b64 matches gemv1_b64 0-ULP");
                            check(yg_team[b * rows + r] == exp_v, "LaneTeam::gemm1_b64 matches gemv1_b64 0-ULP");
                            check(yg_xb[b * rows + r] == exp_v, "LaneTeam::gemm1_b64(x_bias8) matches gemv1_b64 0-ULP");
                        }
                    }
                }
            }
        }
    }

    // Verify RowChunkHook alignment (128 and 32), caller misaligned scratch, and all-zero x_scales / all-zero weights.
    {
        constexpr size_t rows = 384, cols = 1024, batch = 17;
        constexpr size_t n_blk = cols / dictate::simd::w1_block_size;
        std::vector<float> wf(rows * cols, 0.f), bias(rows, 0.375f);
        const auto m1_zero = dictate::simd::quantize_matrix1_b64(wf.data(), bias.data(), rows, cols);
        for (size_t i = 0; i < wf.size(); ++i)
            wf[i] = 0.08f * std::sin(float(i + 5) * 0.037f);
        const auto m1 = dictate::simd::quantize_matrix1_b64(wf.data(), bias.data(), rows, cols);
        std::vector<float> xf(batch * cols), xs(batch * n_blk);
        std::vector<int8_t> xq(batch * cols);
        std::vector<int32_t> xb(batch * n_blk);
        for (size_t b = 0; b < batch; ++b) {
            for (size_t c = 0; c < cols; ++c)
                xf[b * cols + c] = std::cos(float((b + 2) * 17 + c * 9) * 0.05f);
            (void)dictate::simd::quantize_vec_b64(xf.data() + b * cols, xq.data() + b * cols, xs.data() + b * n_blk,
                                                  xb.data() + b * n_blk, cols);
        }
        struct W1HookCtx {
            size_t total_rows = rows;
            size_t tile = dictate::simd::hook_row_tile;
            std::array<std::atomic<uint32_t>, rows> seen{};
            std::atomic<bool> aligned{true};
        };
        const auto hook_fn = [](void *raw, size_t /*lane*/, size_t r0, size_t r1) {
            auto &c = *static_cast<W1HookCtx *>(raw);
            if ((r0 % c.tile) != 0u || (r1 != c.total_rows && (r1 % c.tile) != 0u))
                c.aligned.store(false, std::memory_order_relaxed);
            for (size_t r = r0; r < r1; ++r)
                c.seen[r].fetch_add(1u, std::memory_order_relaxed);
        };
        dictate::simd::LaneTeam team(8);
        std::vector<int8_t> xp_arena(dictate::simd::w1_packed_x_bytes(cols, batch) + 256u, int8_t(0x3C));
        std::vector<float> y_gv(rows, -1.f), y_gm(batch * rows, -2.f), y_zero(rows, -3.f);
        W1HookCtx hv{}, hm{};
        dictate::simd::team_gemv1_b64_hook(team, m1, xq.data(), xs.data(), xb.data(), y_gv.data(), hook_fn, &hv);
        dictate::simd::team_gemm1_b64_scratch(team, m1, xq.data(), xs.data(), xb.data(), batch, y_gm.data(),
                                              xp_arena.data() + 29, xp_arena.size() - 29u, hook_fn, &hm);
        check(hv.aligned.load(std::memory_order_relaxed) && hm.aligned.load(std::memory_order_relaxed),
              "W1 RowChunkHook chunks align to hook_row_tile");
        for (size_t r = 0; r < rows; ++r) {
            check(hv.seen[r].load(std::memory_order_relaxed) == 1u && hm.seen[r].load(std::memory_order_relaxed) == 1u,
                  "W1 RowChunkHook visits every row once");
            check(y_gm[r] == y_gv[r], "hooked team_gemm1_b64_scratch token 0 matches team_gemv1_b64_hook 0-ULP");
        }
        std::vector<float> z_scales(n_blk, 0.f);
        W1HookCtx hz{};
        dictate::simd::team_gemv1_b64_hook(team, m1, xq.data(), z_scales.data(), nullptr, y_zero.data(), hook_fn, &hz);
        for (size_t r = 0; r < rows; ++r)
            check(hz.seen[r].load(std::memory_order_relaxed) == 1u && y_zero[r] == 0.375f,
                  "gemv1_b64 all-zero scales returns exact bias and fires hook");
        team.gemv1_b64(m1_zero, xq.data(), xs.data(), xb.data(), y_zero.data());
        for (size_t r = 0; r < rows; ++r)
            check(y_zero[r] == 0.375f, "all-zero Matrix1 returns exact bias");
    }

    // Reject invalid K and non-finite weights loudly.
    std::array<float, 64> bad{};
    bad.fill(0.5f);
    for (const size_t bad_k : {size_t(0), size_t(16), size_t(32), size_t(48)}) {
        bool threw = false;
        try {
            (void)dictate::simd::quantize_matrix1_b64(bad.data(), nullptr, 2, bad_k);
        } catch (const std::invalid_argument &) {
            threw = true;
        }
        check(threw, "quantize_matrix1_b64 rejects K not multiple of 64");
    }
    bad[7] = std::numeric_limits<float>::infinity();
    bool threw_inf = false;
    try {
        (void)dictate::simd::quantize_matrix1_b64(bad.data(), nullptr, 1, 64);
    } catch (const std::invalid_argument &) {
        threw_inf = true;
    }
    check(threw_inf, "quantize_matrix1_b64 rejects non-finite weights");

    // NaN in x_scales or col_gain must propagate NaN (never silently zero the block).
    {
        std::array<float, 64> w_ok{};
        for (size_t i = 0; i < w_ok.size(); ++i)
            w_ok[i] = 0.25f * std::sin(float(i + 1) * 0.37f);
        auto m1_ok = dictate::simd::quantize_matrix1_b64(w_ok.data(), nullptr, 1, 64);
        std::array<int8_t, 64> xq{};
        xq.fill(7);
        const float xs_nan = std::numeric_limits<float>::quiet_NaN();
        float y_nan = 0.f;
        dictate::simd::gemv1_b64(m1_ok, xq.data(), &xs_nan, nullptr, &y_nan, 1);
        check(std::isnan(y_nan), "gemv1_b64 propagates NaN in x_scales");

        auto m1_nan_g = m1_ok;
        m1_nan_g.col_gain[3] = static_cast<float16_t>(std::numeric_limits<float>::quiet_NaN());
        const float xs_ok = 0.125f;
        y_nan = 0.f;
        dictate::simd::gemv1_b64(m1_nan_g, xq.data(), &xs_ok, nullptr, &y_nan, 1);
        check(std::isnan(y_nan), "gemv1_b64 propagates NaN in col_gain");

        // Null pointer and rows * cols overflow checks.
        bool threw_null_y = false;
        try {
            dictate::simd::gemv1_b64(m1_ok, xq.data(), &xs_ok, nullptr, nullptr, 1);
        } catch (const std::invalid_argument &) {
            threw_null_y = true;
        }
        check(threw_null_y, "gemv1_b64 rejects null output pointer");

        bool threw_null_x = false;
        try {
            dictate::simd::gemv1_b64(m1_ok, nullptr, &xs_ok, nullptr, &y_nan, 1);
        } catch (const std::invalid_argument &) {
            threw_null_x = true;
        }
        check(threw_null_x, "gemv1_b64 rejects null input pointer");

        dictate::simd::Matrix1View m_ovf(m1_ok.w.data(), m1_ok.scale.data(), m1_ok.mean.data(), m1_ok.col_gain.data(),
                                         nullptr, std::numeric_limits<size_t>::max() / 16u + 1u, 64u);
        bool threw_ovf = false;
        try {
            dictate::simd::gemm1_b64(m_ovf, xq.data(), &xs_ok, nullptr, 2u, &y_nan, 1);
        } catch (const std::invalid_argument &) {
            threw_ovf = true;
        }
        check(threw_ovf, "gemm1_b64 rejects rows * cols overflow");
    }
}
} // namespace

int main() {
    check(dictate::simd::perf_lanes() >= 1 && dictate::simd::perf_lanes() <= dictate::simd::LaneTeam::max_team_lanes,
          "perf_lanes bounds");
    verify_b64_exactness_and_outlier_isolation();
    verify_q4_b64_exactness();
    verify_i8mm_batch15_q4_extremes();
    verify_q4_b64_prepacked_multiblock_and_hooks();
    verify_w1_b64_exactness_and_hooks();
    verify_k_contract_and_canary();
    verify_nonfinite_rejection();
    verify_wide_scale_product();
    verify_shape(13, 16, false, 1);  // tail cols < 64, non-multiple-of-4 rows
    verify_shape(17, 64, true, 1);   // exact 64-col fast path, bias
    verify_shape(35, 80, false, 4);  // 64 + 16 tail
    verify_shape(129, 128, true, 6); // 4-row blocks with bias
    verify_shape(3, 16, true, 6);    // more lanes than rows
    // Below 2^21 weights standalone gemv8 stays inline; above, it splits across up to 6 lanes.
    verify_shape(4095, 512, true, 6);  // 2^21 - 512 weights: inline
    verify_shape(4099, 512, true, 6);  // parallel, bias, rows not a multiple of the lanes or of 4
    verify_shape(4099, 512, false, 3); // parallel without bias
    verify_shape(4096, 512, true, 0);  // exactly 2^21 weights; lanes == 0 means one
    verify_shape(131, 1024, false, 6); // >= 1024 cols 2-row NEON SDOT path + odd tail row
    verify_shape(131, 1040, true, 6);  // >= 1024 cols with 16-col tail and bias
    verify_shape(131, 1104, true, 1);  // >= 1024 cols with 64 + 16 tail, inline
    verify_shape(2051, 1024, false, 6); // coarse stream_chunk_rows (> 2048 rows) + odd tail
    verify_shape(1024, 2048, false, 6); // 6-lane balanced chunks for rows=1024
    verify_shape(2048, 1024, true, 6);  // 6-lane balanced chunks for rows=2048
    verify_shape(16384, 256, false, 6); // 6-lane balanced chunks for rows=16384 lm_head size
    verify_shape(16384, 256, false, 8); // 8-lane dual-cluster chunks for rows=16384 lm_head size
    verify_tiny_peak();

    verify_gemm(13, 16, 1, false, 1);
    verify_gemm(17, 64, 2, true, 1);
    verify_gemm(35, 80, 4, false, 4);
    verify_gemm(67, 128, 6, true, 6);     // 6-token prefill tile + row tail
    verify_gemm(129, 1024, 7, false, 6);  // 6 + 1 remainder with cols >= 1024 path
    verify_gemm(257, 256, 55, true, 6);   // > 48 batch_blk with parallel lanes + zero vector inside batch
    verify_gemm(71, 768, 103, false, 6);  // cols=768 adaptive batch_blk=96 boundary + row_blk=32 + zero vector
    verify_gemm(71, 768, 103, true, 1);   // single-threaded row_blk=32 + batch_blk=96 with bias
    verify_gemm(67, 1280, 55, false, 6);  // Cohere 2.0B cross_kv cols=1280 (> batch_blk=48) + row tail
    verify_gemm(67, 1280, 55, false, 8);  // 8-lane Cohere 2.0B cross_kv
    verify_gemm(256, 256, 6, false, 0);   // lanes == 0 means one

    // Verify LaneTeam per-lane done generation tracking across varying active_lanes counts,
    // including kernel-parked idle wakeups (> 5 ms idle past 100 us spin) and parked-worker shutdown.
    {
        dictate::simd::LaneTeam team(6);
        std::vector<int> hits(6, 0);
        for (size_t active : {size_t(1), size_t(2), size_t(6), size_t(3), size_t(6)}) {
            std::fill(hits.begin(), hits.end(), 0);
            auto fn = [](void *ctx, size_t lane) {
                (*static_cast<std::vector<int> *>(ctx))[lane] += 1;
            };
            team.parallel_for(active, fn, &hits);
            for (size_t l = 0; l < 6; ++l)
                check(hits[l] == (l < active ? 1 : 0), "LaneTeam active_lanes dispatch exactness");
        }
        // Let workers finish the ~100 us spin + yields and enter 0 Hz kernel park, then wake subsets and verify.
        std::this_thread::sleep_for(std::chrono::milliseconds(8));
        for (size_t active : {size_t(2), size_t(4), size_t(6)}) {
            std::fill(hits.begin(), hits.end(), 0);
            auto partial_fn = [](void *ctx, size_t lane) {
                (*static_cast<std::vector<int> *>(ctx))[lane] += 1;
            };
            team.parallel_for(active, partial_fn, &hits);
            for (size_t l = 0; l < 6; ++l)
                check(hits[l] == (l < active ? 1 : 0), "LaneTeam partial wake from kernel park dispatches exact subset");
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(8));
        std::fill(hits.begin(), hits.end(), 0);
        auto slow_lane = [](void *ctx, size_t lane) {
            if (lane == 3)
                std::this_thread::sleep_for(std::chrono::milliseconds(2)); // exercises dispatcher done-park
            (*static_cast<std::vector<int> *>(ctx))[lane] += 1;
        };
        team.parallel_for(6, slow_lane, &hits);
        for (size_t l = 0; l < 6; ++l)
            check(hits[l] == 1, "LaneTeam wakes cleanly from kernel park and waits on slow worker");
        // Park workers again before ~LaneTeam() to verify clean parked-worker shutdown.
        std::this_thread::sleep_for(std::chrono::milliseconds(8));
    }

    // Verify LaneTeam::parallel_for_steal + gemv8/gemm8 straggler reclamation under heavy P-core oversubscription:
    // stack-allocated stealing contexts must remain lifetime-safe across rapid back-to-back dispatches (ASan/TSan)
    // and produce bit-exact outputs when background burner threads preempt individual workers.
    {
        constexpr size_t rows = 256, cols = 256, batch = 8;
        dictate::simd::Matrix8 m{};
        m.rows = rows;
        m.cols = cols;
        m.w.resize(rows * cols);
        m.scale.resize(rows);
        std::vector<float> wf(rows * cols), xf(batch * cols);
        for (size_t r = 0; r < rows; ++r) {
            for (size_t c = 0; c < cols; ++c)
                wf[r * cols + c] = std::sin(float((r + 3) * 17 + c * 5) * 0.11f);
            m.scale[r] = dictate::simd::quantize_vec(wf.data() + r * cols, m.w.data() + r * cols, cols);
        }
        std::vector<int8_t> xq(batch * cols);
        std::vector<float> xs(batch);
        for (size_t b = 0; b < batch; ++b) {
            for (size_t c = 0; c < cols; ++c)
                xf[b * cols + c] = std::cos(float((b + 2) * 23 + c * 13) * 0.07f);
            xs[b] = dictate::simd::quantize_vec(xf.data() + b * cols, xq.data() + b * cols, cols);
        }
        std::vector<float> y_ref_v(rows, 0.f), y_ref_m(batch * rows, 0.f);
        dictate::simd::gemv8(m, xq.data(), xs[0], y_ref_v.data(), 1);
        dictate::simd::gemm8(m, xq.data(), xs.data(), batch, y_ref_m.data(), 1);

        std::atomic<bool> burn_stop{false};
        std::array<std::thread, 4> burners;
        for (auto &th : burners) {
            th = std::thread([&burn_stop] {
                uint64_t acc = 1;
                while (!burn_stop.load(std::memory_order_relaxed)) {
                    acc = acc * 6364136223846793005ull + 1ull;
                    asm volatile("" : "+r"(acc));
                }
            });
        }
        struct JoinBurners {
            std::atomic<bool> &stop;
            std::array<std::thread, 4> &threads;
            ~JoinBurners() {
                stop.store(true, std::memory_order_relaxed);
                for (auto &t : threads) {
                    if (t.joinable())
                        t.join();
                }
            }
        } guard{burn_stop, burners};

        dictate::simd::LaneTeam team(dictate::simd::LaneTeam::max_team_lanes);
        std::vector<float> y_v(rows, 0.f), y_m(batch * rows, 0.f);
        for (int iter = 0; iter < 300; ++iter) {
            // Alternate stack-scoped parallel_for_steal jobs with gemv8 and gemm8 to stress kPhaseSkipped CAS safety.
            struct StackStealCtx {
                std::atomic<size_t> next{0};
                std::array<uint32_t, 64> out{};
            } stack_ctx;
            team.parallel_for_steal(
                dictate::simd::LaneTeam::max_team_lanes,
                [](void *raw, size_t) {
                    auto &c = *static_cast<StackStealCtx *>(raw);
                    for (;;) {
                        const size_t i = c.next.fetch_add(1, std::memory_order_relaxed);
                        if (i >= c.out.size())
                            break;
                        c.out[i] = static_cast<uint32_t>(i * 3u + 7u);
                    }
                },
                &stack_ctx);
            for (size_t i = 0; i < stack_ctx.out.size(); ++i)
                check(stack_ctx.out[i] == static_cast<uint32_t>(i * 3u + 7u), "parallel_for_steal completes every item");

            team.gemv8(m, xq.data(), xs[0], y_v.data());
            team.gemm8(m, xq.data(), xs.data(), batch, y_m.data());
            if ((iter % 50) == 0) {
                for (size_t r = 0; r < rows; ++r)
                    check(y_v[r] == y_ref_v[r], "contended LaneTeam::gemv8 bit-exact");
                for (size_t idx = 0; idx < batch * rows; ++idx)
                    check(y_m[idx] == y_ref_m[idx], "contended LaneTeam::gemm8 bit-exact");
            }
        }
    }
    return 0;
}
