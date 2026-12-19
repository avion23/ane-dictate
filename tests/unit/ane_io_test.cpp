#include "ane/fp16.hpp"
#include "ane/safetensors.hpp"
#include "core/json.hpp"

#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
namespace io = dictate::ane_io;

void check(bool ok, const char *what) {
    if (!ok)
        throw std::runtime_error(std::string("failed: ") + what);
}

template <class Error, class Fn> bool throws(Fn &&fn) {
    try {
        fn();
    } catch (const Error &) {
        return true;
    }
    return false;
}

void write_safetensors(const std::filesystem::path &path, const std::string &header, const std::vector<float> &data) {
    std::ofstream out(path, std::ios::binary);
    const uint64_t len = uint64_t(header.size());
    out.write(reinterpret_cast<const char *>(&len), sizeof(len));
    out.write(header.data(), std::streamsize(header.size()));
    out.write(reinterpret_cast<const char *>(data.data()), std::streamsize(data.size() * sizeof(float)));
}

void write_raw_safetensors(const std::filesystem::path &path, uint64_t header_len, const std::string &header,
                           const std::vector<float> &data) {
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char *>(&header_len), sizeof(header_len));
    out.write(header.data(), std::streamsize(header.size()));
    out.write(reinterpret_cast<const char *>(data.data()), std::streamsize(data.size() * sizeof(float)));
}

void test_safetensors() {
    const auto tmp = std::filesystem::temp_directory_path() / "ane-dictate-st-test.safetensors";

    // Intentionally odd header length to prove unaligned data_offset is handled safely under UBSan.
    const std::string hdr =
        R"({"__metadata__":{"fmt":"pt","nested":{"a":[1,2,3]}},"a":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]},"b":{"dtype":"F32","shape":[1],"data_offsets":[16,20]}})";
    check((8 + hdr.size()) % 4 != 0, "unaligned data start");
    write_safetensors(tmp, hdr, {1.5f, -2.25f, 3.0f, 4.75f, 9.5f});

    {
        io::SafetensorsFile st(tmp.string());
        const auto a = st.take_f32("a", {2, 2});
        check(a.size() == 4 && a[0] == 1.5f && a[1] == -2.25f && a[2] == 3.0f && a[3] == 4.75f, "tensor a values");
        check(throws<std::runtime_error>([&] { st.check_consumed(); }), "unconsumed tensor throws");
        const auto b = st.take_f32("b", {1});
        check(b.size() == 1 && b[0] == 9.5f, "tensor b values");
        st.check_consumed();
    }

    // Wrong shape throws.
    {
        io::SafetensorsFile st(tmp.string());
        check(throws<std::runtime_error>([&] { (void)st.take_f32("a", {4}); }), "shape mismatch throws");
    }

    // Truncated file throws.
    {
        std::ofstream out(tmp, std::ios::binary);
        const uint64_t len = 100;
        out.write(reinterpret_cast<const char *>(&len), sizeof(len));
        out.write("{}", 2);
    }
    check(throws<std::runtime_error>([&] { io::SafetensorsFile st(tmp.string()); }), "truncated header throws");

    std::filesystem::remove(tmp);
}

// A NaN or Inf weight poisons every INT8 row scale and logit downstream, so the reader rejects it at ingress.
void test_safetensors_nonfinite() {
    const auto tmp = std::filesystem::temp_directory_path() / "ane-dictate-st-nonfinite-test.safetensors";
    const std::string hdr = R"({"a":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}})";
    for (const float bad : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(),
                            -std::numeric_limits<float>::infinity()}) {
        write_safetensors(tmp, hdr, {1.f, bad, 3.f, 4.f});
        io::SafetensorsFile st(tmp.string());
        check(throws<std::runtime_error>([&] { (void)st.take_f32("a", {4}); }), "non-finite tensor throws");
    }
    write_safetensors(tmp, hdr, {1.f, std::numeric_limits<float>::max(), -0.f, std::numeric_limits<float>::denorm_min()});
    {
        io::SafetensorsFile st(tmp.string());
        check(st.take_f32("a", {4}).size() == 4, "extreme finite tensor loads");
    }

    // Vectorized Matrix8 scale view check: accepts +0.0f, -0.0f, denormals, and FLT_MAX across NEON + tail;
    // rejects negative values, +-Inf, and NaNs at any lane.
    const std::string hdr9 = R"({"s":{"dtype":"F32","shape":[9],"data_offsets":[0,36]}})";
    const std::vector<float> good_scales{0.f, -0.f, 1.f, 0.25f, std::numeric_limits<float>::denorm_min(),
                                         std::numeric_limits<float>::max(), 2.5f, 0.f, -0.f};
    write_safetensors(tmp, hdr9, good_scales);
    {
        io::SafetensorsFile st(tmp.string());
        st.mapped_file()->fault_pages_only();
        std::vector<float> fallback;
        const float *ptr = st.take_f32_scale_view("s", {9}, fallback);
        const float *eff = ptr ? ptr : fallback.data();
        check(eff != nullptr && eff[2] == 1.f, "valid non-negative Matrix8 scales load across NEON + tail");
        st.check_consumed();
    }
    for (size_t lane = 0; lane < good_scales.size(); ++lane) {
        for (const float bad : {-std::numeric_limits<float>::denorm_min(), -1e-6f, -1.f,
                                std::numeric_limits<float>::quiet_NaN(), -std::numeric_limits<float>::quiet_NaN(),
                                std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()}) {
            auto poisoned = good_scales;
            poisoned[lane] = bad;
            write_safetensors(tmp, hdr9, poisoned);
            io::SafetensorsFile st(tmp.string());
            std::vector<float> fallback;
            check(throws<std::runtime_error>([&] { (void)st.take_f32_scale_view("s", {9}, fallback); }),
                  "negative or non-finite Matrix8 scale throws at every NEON/tail lane");
        }
    }
    std::filesystem::remove(tmp);
}

// FP16 holds |x| < 65520; to_f16 reports a value that became Inf/NaN so weight loaders can refuse it.
void test_f16_bounds() {
    std::array<float16_t, 6> half{};
    const std::array<float, 6> ok{0.f, -1.5f, 65504.f, -65504.f, 0x1p-14f, 1e-9f};
    check(io::to_f16(ok.data(), half.data(), ok.size()), "representable values convert");
    check(float(half[2]) == 65504.f && float(half[3]) == -65504.f && float(half[1]) == -1.5f, "FP16 values");
    for (const float bad : {65520.f, -1e6f, std::numeric_limits<float>::infinity(),
                            std::numeric_limits<float>::quiet_NaN()})
        for (size_t at = 0; at < ok.size(); ++at) { // both the 4-wide NEON body and the scalar tail
            auto v = ok;
            v[at] = bad;
            check(!io::to_f16(v.data(), half.data(), v.size()), "FP16 overflow reported");
        }
}

void test_safetensors_boundaries() {
    check(io::all_finite(nullptr, 0), "empty slice is finite");
    const std::array<float, 3> ok{0.f, -0.f, std::numeric_limits<float>::max()};
    check(io::all_finite(ok.data(), ok.size()), "finite extremes pass");
    for (const float bad : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(),
                            -std::numeric_limits<float>::infinity()}) {
        const std::array<float, 2> arr{1.f, bad};
        check(!io::all_finite(arr.data(), arr.size()), "non-finite rejected");
    }

    // f16_to_f32 round-trips exact FP16 values across 4-wide NEON and scalar tails.
    for (const size_t n : {size_t(0), size_t(1), size_t(5), size_t(8)}) {
        std::vector<float> src(n), dst(n, 0.f);
        std::vector<float16_t> half(n);
        for (size_t i = 0; i < n; ++i)
            src[i] = float(int(i) - 3) * 0.5f;
        check(io::to_f16(src.data(), half.data(), n), "to_f16 succeeds");
        io::f16_to_f32(half.data(), dst.data(), n);
        for (size_t i = 0; i < n; ++i)
            check(dst[i] == src[i], "f16_to_f32 round-trip");
    }

    const auto tmp = std::filesystem::temp_directory_path() / "ane-dictate-st-bounds-test.safetensors";
    write_raw_safetensors(tmp, 0, "{}", {});
    check(throws<std::runtime_error>([&] { io::SafetensorsFile st(tmp.string()); }), "zero header_len throws");

    const std::string hdr_inv = R"({"a":{"dtype":"F32","shape":[1],"data_offsets":[8,4]}})";
    write_raw_safetensors(tmp, hdr_inv.size(), hdr_inv, {1.f, 2.f});
    check(throws<std::runtime_error>([&] { io::SafetensorsFile st(tmp.string()); }), "inverted data_offsets throws");

    const std::string hdr_oob = R"({"a":{"dtype":"F32","shape":[1],"data_offsets":[0,12]}})";
    write_raw_safetensors(tmp, hdr_oob.size(), hdr_oob, {1.f});
    check(throws<std::runtime_error>([&] { io::SafetensorsFile st(tmp.string()); }), "past-EOF data_offsets throws");

    const std::string hdr_dup =
        R"({"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}})";
    write_raw_safetensors(tmp, hdr_dup.size(), hdr_dup, {1.f});
    check(throws<std::runtime_error>([&] { io::SafetensorsFile st(tmp.string()); }), "duplicate tensor throws");

    const std::string hdr_incomplete = R"({"a":{"dtype":"F32","shape":[1]}})";
    write_raw_safetensors(tmp, hdr_incomplete.size(), hdr_incomplete, {1.f});
    check(throws<std::runtime_error>([&] { io::SafetensorsFile st(tmp.string()); }), "incomplete metadata throws");

    const std::string hdr_i32 = R"({"a":{"dtype":"I32","shape":[2],"data_offsets":[0,8]}})";
    write_raw_safetensors(tmp, hdr_i32.size(), hdr_i32, {1.f, 2.f});
    {
        io::SafetensorsFile st(tmp.string());
        check(st.contains("a"), "contains tensor before failed take");
        check(throws<std::runtime_error>([&] { (void)st.take_f32("a", {2}); }), "wrong dtype throws");
        check(st.contains("a"), "failed take preserves contains() state");
    }

    const std::string hdr_bad_bytes = R"({"a":{"dtype":"F32","shape":[2],"data_offsets":[0,4]}})";
    write_raw_safetensors(tmp, hdr_bad_bytes.size(), hdr_bad_bytes, {1.f});
    {
        io::SafetensorsFile st(tmp.string());
        check(throws<std::runtime_error>([&] { (void)st.take_f32("a", {2}); }), "byte mismatch throws");
    }

    // RFC 8259 UTF-16 surrogate pair decoding & strict rejection of lone surrogates / unescaped control chars.
    const std::string hdr_surrogate_ok =
        R"({"__metadata__": {"note": "\uD83D\uDE80"}, "t_\uD83D\uDE80": {"dtype":"F32","shape":[1],"data_offsets":[0,4]}})";
    write_raw_safetensors(tmp, hdr_surrogate_ok.size(), hdr_surrogate_ok, {2.5f});
    {
        io::SafetensorsFile st(tmp.string());
        const auto v = st.take_f32("t_\xF0\x9F\x9A\x80", {1});
        check(v.size() == 1 && v[0] == 2.5f, "valid UTF-16 surrogate pair decodes to 4-byte UTF-8");
        st.check_consumed();
    }
    for (const std::string &bad_hdr : {
             std::string(R"({"a_\uD83D":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}})"),
             std::string(R"({"a_\uD83D\u0041":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}})"),
             std::string(R"({"a_\uDE80":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}})"),
             std::string("{\"a\x01\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}"),
         }) {
        write_raw_safetensors(tmp, bad_hdr.size(), bad_hdr, {1.f});
        check(throws<std::runtime_error>([&] { io::SafetensorsFile st(tmp.string()); }),
              "malformed JSON surrogate or unescaped control char throws");
    }
    std::filesystem::remove(tmp);
}

// Naive planar [channels][stride] -> row-major [valid_t][channels], the definition the block transpose must match.
std::vector<float> reference_transpose(const std::vector<float16_t> &src, size_t stride, size_t channels,
                                       size_t valid_t) {
    std::vector<float> out(valid_t * channels);
    for (size_t c = 0; c < channels; ++c)
        for (size_t t = 0; t < valid_t; ++t)
            out[t * channels + c] = float(src[c * stride + t]);
    return out;
}

// One geometry: `slack` columns past valid_t in every row hold NaN and Inf, which must be neither copied nor reported.
// Without slack the source ends at its last valid value, so ASan sees any read past it.
void check_transpose(size_t channels, size_t valid_t, size_t slack) {
    const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
    const size_t stride = valid_t + slack;
    std::vector<float16_t> src(valid_t == 0 ? 0 : (channels - 1) * stride + valid_t + slack);
    for (size_t c = 0; c < channels; ++c) {
        for (size_t t = 0; t < valid_t; ++t) // multiples of 1/8 below 1024: exact in FP16
            src[c * stride + t] = float16_t(float(int((c * 131 + t * 17) % 16001) - 8000) * 0.125f);
        for (size_t t = valid_t; t < stride && valid_t > 0; ++t)
            src[c * stride + t] = float16_t((c + t) % 2 ? nan : (c % 3 ? inf : -inf));
    }
    if (valid_t > 0 && channels > 2) { // values the checker must not mistake for non-finite ones
        src[0] = float16_t(-0.f);
        src[stride] = float16_t(65504.f);       // largest FP16
        src[2 * stride] = float16_t(0x1p-24f);  // denormal FP16
    }
    constexpr size_t guard = 8;
    constexpr float sentinel = -12345.5f;
    const size_t n = valid_t * channels;
    const auto want = reference_transpose(src, stride, channels, valid_t);
    std::vector<float> got(n + guard, sentinel);
    check(io::transpose_planar_f16_to_row_checked(src.data(), stride, channels, valid_t, got.data()),
          "finite planar input is accepted");
    check(n == 0 || std::memcmp(got.data(), want.data(), n * sizeof(float)) == 0, "block transpose is bit-exact");
    check(std::all_of(got.begin() + std::ptrdiff_t(n), got.end(), [&](float v) { return v == sentinel; }),
          "block transpose writes nothing past [valid_t][channels]");
    if (n == 0)
        return;

    // Every value of the last block row/column, the scalar tails and the corners, poisoned one at a time.
    std::vector<std::pair<size_t, size_t>> at{{0, 0}, {channels - 1, 0}, {0, valid_t - 1}, {channels - 1, valid_t - 1},
                                              {channels / 2, valid_t / 2}};
    for (size_t c = channels >= 5 ? channels - 5 : 0; c < channels; ++c)
        for (size_t t = valid_t >= 5 ? valid_t - 5 : 0; t < valid_t; ++t)
            at.emplace_back(c, t);
    for (const auto &[c, t] : at)
        for (const float poison : {nan, inf, -inf}) {
            const float16_t saved = std::exchange(src[c * stride + t], float16_t(poison));
            check(!io::transpose_planar_f16_to_row_checked(src.data(), stride, channels, valid_t, got.data()),
                  "NaN and +-Inf are reported wherever they sit");
            src[c * stride + t] = saved;
        }
    check(io::transpose_planar_f16_to_row_checked(src.data(), stride, channels, valid_t, got.data()),
          "restored input is finite again");
}

void test_transpose_planar() {
    for (const size_t channels : {size_t(1), size_t(3), size_t(4), size_t(5), size_t(8), size_t(13), size_t(768)})
        for (const size_t valid_t : {size_t(0), size_t(1), size_t(3), size_t(4), size_t(5), size_t(17), size_t(32)})
            for (const size_t slack : {size_t(0), size_t(3)})
                check_transpose(channels, valid_t, slack);
    // Large Cohere encoder bucket geometry: [1024][112] read at odd valid_t = 111.
    check_transpose(1024, 111, 1);

    // Verify 8-wide NEON to_f16_bits + all_finite_f16 ingress guard across aligned and tail lengths.
    for (const size_t len : {size_t(0), size_t(1), size_t(7), size_t(8), size_t(15), size_t(19)}) {
        std::vector<float> src(len, 1.5f);
        std::vector<uint16_t> dst(len, 0u);
        check(io::to_f16_bits(src.data(), dst.data(), len), "finite values convert cleanly to binary16");
        check(io::all_finite_f16(reinterpret_cast<const float16_t *>(dst.data()), len), "binary16 output is finite");
        if (len > 0) {
            src[len - 1] = 70000.f;
            check(!io::to_f16_bits(src.data(), dst.data(), len), "FP16 overflow (>= 65520) is rejected at ingress");
            check(!io::all_finite_f16(reinterpret_cast<const float16_t *>(dst.data()), len),
                  "all_finite_f16 detects overflowed Inf");
        }
    }
}

void test_f16_rounding_mode_and_exhaustive_roundtrip() {
    struct RoundGuard {
        int saved = std::fegetround();
        ~RoundGuard() { std::fesetround(saved); }
    } guard;

    for (const int mode : {FE_TONEAREST, FE_TOWARDZERO, FE_DOWNWARD, FE_UPWARD}) {
        std::fesetround(mode);
        for (const size_t n : {size_t(1), size_t(8), size_t(9), size_t(17)}) {
            std::vector<float> ok(n, 65519.996f);
            ok[0] = -65519.996f;
            std::vector<uint16_t> h(n, 0u);
            check(io::to_f16_bits(ok.data(), h.data(), n), "values strictly below 65520 accepted under all rounding modes");

            for (const float bad : {65520.f, -65520.f, 65536.f, -65536.f,
                                    std::numeric_limits<float>::infinity(),
                                    -std::numeric_limits<float>::infinity(),
                                    std::numeric_limits<float>::quiet_NaN()}) {
                for (const size_t at : {size_t(0), n - 1}) {
                    auto v = ok;
                    v[at] = bad;
                    check(!io::to_f16_bits(v.data(), h.data(), n),
                          "FP16 |x| >= 65520 or non-finite rejected independently of FPCR rounding mode");
                }
            }
        }
    }

    // Exhaustive round-trip over all 65,536 IEEE binary16 bit patterns.
    std::fesetround(FE_TONEAREST);
    std::vector<uint16_t> in(65536), out(65536);
    std::vector<float> f(65536);
    for (unsigned i = 0; i < 65536; ++i)
        in[i] = uint16_t(i);
    io::f16_bits_to_f32(in.data(), f.data(), in.size());
    check(!io::to_f16_bits(f.data(), out.data(), out.size()), "exhaustive binary16 set contains Inf/NaN");
    for (unsigned i = 0; i < 65536; ++i) {
        const bool is_nan = (i & 0x7FFFu) > 0x7C00u;
        if (!is_nan)
            check(out[i] == i, "exhaustive binary16 non-NaN bit-exact round-trip");
        else
            check((out[i] & 0x7E00u) == 0x7E00u, "exhaustive binary16 NaN quieting");
    }
}
} // namespace

void test_json_reader_strictness() {
    {
        dictate::JsonReader r(
            R"({"neg":-2147483648,"pos":2147483647,"eps":1e-5,"str":"a\/b\n\uD83D\uDE80","skip":[true,false,null,-0.25]})",
            "json_test");
        r.expect('{');
        check(r.read_string() == "neg", "key neg");
        r.expect(':');
        check(r.read_int() == std::numeric_limits<int>::min(), "INT_MIN parses without UB");
        r.expect(',');
        check(r.read_string() == "pos", "key pos");
        r.expect(':');
        check(r.read_int() == std::numeric_limits<int>::max(), "INT_MAX parses cleanly");
        r.expect(',');
        check(r.read_string() == "eps", "key eps");
        r.expect(':');
        check(std::fabs(r.read_double() - 1e-5) < 1e-12, "scientific double");
        r.expect(',');
        check(r.read_string() == "str", "key str");
        r.expect(':');
        check(r.read_string() == "a/b\n\xF0\x9F\x9A\x80", "escaped slash, newline, and surrogate pair");
        r.expect(',');
        check(r.read_string() == "skip", "key skip");
        r.expect(':');
        r.skip_value();
        r.expect('}');
        r.expect_eof();
    }
    for (const std::string_view bad : {
             std::string_view("01"),
             std::string_view("+1"),
             std::string_view("1.5"),
             std::string_view("2147483648"),
             std::string_view("-2147483649"),
         }) {
        check(throws<std::runtime_error>([&] {
                  dictate::JsonReader r(bad, "int_check");
                  (void)r.read_int();
              }),
              "strict read_int rejects leading zero, plus sign, float, and 32-bit overflow");
    }
    check(throws<std::runtime_error>([] {
              dictate::JsonReader r("{} trailing", "eof_check");
              r.skip_value();
              r.expect_eof();
          }),
          "expect_eof rejects trailing bytes");
}

void test_safetensors_zero_copy_views() {
    const auto tmp = std::filesystem::temp_directory_path() / "ane-dictate-st-views-test.safetensors";
    const auto write_mixed = [&](size_t pad_spaces, float scale_val, uint16_t f16_bits) {
        std::string hdr =
            R"({"q":{"dtype":"I8","shape":[2,2],"data_offsets":[0,4]},"s":{"dtype":"F32","shape":[2],"data_offsets":[4,12]},"h":{"dtype":"F16","shape":[2],"data_offsets":[12,16]},"u":{"dtype":"U16","shape":[2],"data_offsets":[16,20]}})";
        hdr.insert(hdr.size() - 1, pad_spaces, ' ');
        const uint64_t hlen = uint64_t(hdr.size());
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char *>(&hlen), sizeof(hlen));
        out.write(hdr.data(), std::streamsize(hdr.size()));
        const std::array<int8_t, 4> qv{-5, 12, 0, 127};
        const std::array<float, 2> sv{0.25f, scale_val};
        const std::array<uint16_t, 2> hv{0x3C00u, f16_bits}; // 1.0, custom
        const std::array<uint16_t, 2> uv{7u, 511u};
        out.write(reinterpret_cast<const char *>(qv.data()), sizeof(qv));
        out.write(reinterpret_cast<const char *>(sv.data()), sizeof(sv));
        out.write(reinterpret_cast<const char *>(hv.data()), sizeof(hv));
        out.write(reinterpret_cast<const char *>(uv.data()), sizeof(uv));
    };

    bool saw_aligned = false, saw_unaligned = false;
    for (size_t pad = 0; pad < 4; ++pad) {
        write_mixed(pad, 0.5f, 0x4000u); // 2.0 in FP16
        io::SafetensorsFile st(tmp.string());
        check(st.mapped_file() != nullptr && !st.mapped_file()->empty(), "mapped_file attached");
        check(st.dtype_of("q") == "I8" && st.shape_of("q") == std::vector<int64_t>{2, 2}, "dtype_of & shape_of");
        const int8_t *q_ptr = st.take_i8_view("q", {2, 2});
        check(q_ptr != nullptr && q_ptr[0] == -5 && q_ptr[3] == 127, "take_i8_view zero-copy values");

        std::vector<float> s_owned;
        const float *s_ptr = st.take_f32_scale_view("s", {2}, s_owned);
        if (s_ptr) {
            saw_aligned = true;
            check(s_owned.empty() && s_ptr[0] == 0.25f && s_ptr[1] == 0.5f, "aligned scale view");
        } else {
            saw_unaligned = true;
            check(s_owned.size() == 2 && s_owned[0] == 0.25f && s_owned[1] == 0.5f, "unaligned scale fallback");
        }

        std::vector<float16_t> h_owned;
        const float16_t *h_ptr = st.take_f16_view("h", {2}, h_owned);
        const float16_t *h_eff = h_ptr ? h_ptr : h_owned.data();
        check(float(h_eff[0]) == 1.0f && float(h_eff[1]) == 2.0f, "FP16 view values");

        const auto uv = st.take_u16("u", {2});
        check(uv.size() == 2 && uv[0] == 7u && uv[1] == 511u, "take_u16 values");
        st.check_consumed();

        io::SafetensorsFile st_copy(tmp.string());
        const auto q_vec = st_copy.take_i8("q", {2, 2});
        check(q_vec.size() == 4 && q_vec[0] == -5 && q_vec[1] == 12, "take_i8 owned values");
    }
    check(saw_aligned && saw_unaligned, "exercised both aligned view and unaligned fallback");

    // Negative scale and non-finite FP16 fail loudly without erasing unconsumed state.
    write_mixed(0, -0.01f, 0x4000u);
    {
        io::SafetensorsFile st(tmp.string());
        std::vector<float> s_owned;
        check(throws<std::runtime_error>([&] { (void)st.take_f32_scale_view("s", {2}, s_owned); }),
              "negative scale throws");
        check(st.contains("s"), "failed take_f32_scale_view preserves entry");
    }
    write_mixed(1, 0.5f, 0x7E00u); // FP16 quiet NaN on odd alignment
    {
        io::SafetensorsFile st(tmp.string());
        std::vector<float16_t> h_owned;
        check(throws<std::runtime_error>([&] { (void)st.take_f16_view("h", {2}, h_owned); }),
              "NaN in FP16 view throws");
        check(throws<std::runtime_error>([&] { (void)st.take_f32("h", {2}); }),
              "NaN in unaligned FP16 take_f32 throws");
    }
    std::filesystem::remove(tmp);
}

void test_mapped_file_page_advice() {
    dictate::ane_io::readahead_file("");
    dictate::ane_io::readahead_file("/nonexistent/ane_io_readahead_missing.bin");
    dictate::ane_io::MappedFile empty_map;
    empty_map.advise_willneed();
    empty_map.prefault_pages();
    empty_map.advise_dontneed();

    const std::filesystem::path tmp = std::filesystem::temp_directory_path() / "ane_io_madvise_test.bin";
    {
        std::ofstream out(tmp, std::ios::binary);
        std::vector<uint8_t> buf(40960, 0x5Au);
        out.write(reinterpret_cast<const char *>(buf.data()), std::streamsize(buf.size()));
    }
    dictate::ane_io::readahead_file(tmp.string());
    dictate::ane_io::MappedFile mf(tmp.string());
    mf.advise_willneed();
    mf.prefault_pages();
    mf.prefault_pages(123, 8192);
    mf.prefault_pages(mf.size() + 16, 64); // out-of-range is a safe no-op
    check(mf.data()[0] == 0x5Au && mf.data()[mf.size() - 1] == 0x5Au, "prefault_pages preserves mapped content");
    mf.advise_dontneed();
    mf.advise_dontneed(123, 8192);
    mf.advise_dontneed(mf.size() + 16, 64);
    check(mf.data()[0] == 0x5Au && mf.data()[mf.size() - 1] == 0x5Au, "advise_dontneed preserves readable file content");
    std::filesystem::remove(tmp);
}

int main() try {
    test_json_reader_strictness();
    test_mapped_file_page_advice();
    test_safetensors_zero_copy_views();
    test_safetensors();
    test_safetensors_nonfinite();
    test_f16_bounds();
    test_safetensors_boundaries();
    test_transpose_planar();
    test_f16_rounding_mode_and_exhaustive_roundtrip();
    std::puts("ane-io-test: all passed");
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "ane-io-test: %s\n", e.what());
    return 1;
}
