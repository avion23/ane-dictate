#pragma once
#include "ffi/dictate_ffi.h"

#include "core/types.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <new>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace dictate::ffi_detail {

inline void write_str(char *dst, size_t cap, std::string_view src) noexcept {
    if (!dst || cap == 0)
        return;
    const size_t n = std::min(cap - 1, src.size());
    if (n > 0)
        std::memcpy(dst, src.data(), n);
    dst[n] = '\0';
}

template <typename Fn>
inline int ffi_try_code(char *err_buf, size_t err_cap, int err_code, std::string_view unknown_msg, Fn &&fn) noexcept {
    try {
        return fn();
    } catch (const std::exception &e) {
        write_str(err_buf, err_cap, e.what());
        return err_code;
    } catch (...) {
        write_str(err_buf, err_cap, unknown_msg);
        return err_code;
    }
}

template <typename T, typename Fn>
inline T *ffi_try_alloc(Fn &&fn) noexcept {
    try {
        return fn();
    } catch (...) {
        return nullptr;
    }
}

template <typename Fn>
inline void ffi_try_ignore(Fn &&fn) noexcept {
    try {
        fn();
    } catch (...) {
    }
}

inline char *dup_cstr(std::string_view s) {
    char *p = static_cast<char *>(std::malloc(s.size() + 1));
    if (!p)
        throw std::bad_alloc();
    if (!s.empty())
        std::memcpy(p, s.data(), s.size());
    p[s.size()] = '\0';
    return p;
}

inline char *dup_joined_words(const std::vector<std::string> &words) {
    size_t total = 0;
    bool has_bytes = false;
    for (const auto &w : words) {
        const size_t sep = has_bytes ? 1u : 0u;
        if (w.size() > std::numeric_limits<size_t>::max() - 1u - sep - total)
            throw std::bad_alloc();
        total += sep + w.size();
        has_bytes = has_bytes || !w.empty();
    }
    char *p = static_cast<char *>(std::malloc(total + 1u));
    if (!p)
        throw std::bad_alloc();
    char *dst = p;
    bool wrote_bytes = false;
    for (const auto &w : words) {
        if (wrote_bytes)
            *dst++ = ' ';
        if (!w.empty()) {
            std::memcpy(dst, w.data(), w.size());
            dst += w.size();
            wrote_bytes = true;
        }
    }
    *dst = '\0';
    return p;
}

inline float *dup_floats(const std::vector<float> &v) {
    if (v.empty())
        return nullptr;
    float *p = static_cast<float *>(std::malloc(v.size() * sizeof(float)));
    if (!p)
        throw std::bad_alloc();
    std::memcpy(p, v.data(), v.size() * sizeof(float));
    return p;
}

constexpr Precision to_precision(dictate_precision_c p) noexcept {
    switch (p) {
    case DICTATE_PRECISION_Q4:
        return Precision::q4;
    }
    return Precision::q4;
}

constexpr dictate_precision_c to_c_precision(Precision p) noexcept {
    switch (p) {
    case Precision::q4:
        return DICTATE_PRECISION_Q4;
    }
    return DICTATE_PRECISION_Q4;
}

template <typename T, void (*FreeFn)(T *)>
struct CStructGuard {
    T value{};
    ~CStructGuard() { FreeFn(&value); }
    T *operator->() noexcept { return &value; }
    T &operator*() noexcept { return value; }
    T release() noexcept { return std::exchange(value, T{}); }
};

using SnapshotGuard = CStructGuard<dictate_poll_snapshot_c, dictate_poll_snapshot_free>;
using ManifestGuard = CStructGuard<dictate_bundle_manifest_c, dictate_bundle_manifest_free>;
using VoiceEditGuard = CStructGuard<dictate_voice_edit_c, dictate_voice_edit_free>;

static_assert(to_precision(DICTATE_PRECISION_Q4) == Precision::q4 &&
              to_c_precision(Precision::q4) == DICTATE_PRECISION_Q4);

bool dir_contains_uncompiled_mlpackage(const std::string &directory, Precision precision);

} // namespace dictate::ffi_detail
