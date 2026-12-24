"""Optional clang-compiled C99 + Apple GCD micro-kernels for GPTQ-W4 hot loops (pure-NumPy fallback on miss)."""

from __future__ import annotations

import ctypes
import functools
import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

_NATIVE_C_SOURCE = r"""
#include <dispatch/dispatch.h>
#include <stdint.h>
#include <stdlib.h>

static inline int32_t lut_search_left(float v, const float * restrict mids, float m_root, int32_t n_c) {
    if (n_c == 16) {
        int32_t idx = (v > m_root) ? 8 : 0;
        idx += (v > mids[idx + 3]) ? 4 : 0;
        idx += (v > mids[idx + 1]) ? 2 : 0;
        idx += (v > mids[idx]) ? 1 : 0;
        return idx;
    }
    if (n_c == 8) {
        int32_t idx = (v > m_root) ? 4 : 0;
        idx += (v > mids[idx + 1]) ? 2 : 0;
        idx += (v > mids[idx]) ? 1 : 0;
        return idx;
    }
    if (n_c == 4) {
        int32_t idx = (v > m_root) ? 2 : 0;
        idx += (v > mids[idx]) ? 1 : 0;
        return idx;
    }
    return (v > m_root) ? 1 : 0;
}

void als_row_scale_step_f32(
    const float * restrict w,
    int64_t out_c,
    int64_t in_c,
    const float * restrict inv_r,
    const float * restrict lut,
    const float * restrict mids,
    int32_t n_centroids,
    const float * restrict cw,
    double * restrict num_out,
    double * restrict den_out
) {
    const int32_t half_k = n_centroids >> 1;
    const float m_root = mids[half_k - 1];
    const int64_t total = out_c * in_c;
    const int64_t tile_r = 64;
    const size_t n_tiles = (total >= 65536) ? (size_t)((out_c + tile_r - 1) / tile_r) : 1;

    dispatch_apply(n_tiles, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t t) {
        const int64_t r0 = (n_tiles == 1) ? 0 : (int64_t)t * tile_r;
        const int64_t r1 = (n_tiles == 1) ? out_c : ((r0 + tile_r < out_c) ? (r0 + tile_r) : out_c);
        for (int64_t r = r0; r < r1; ++r) {
            const float * restrict wr = w + r * in_c;
            const float ir = inv_r[r];
            double acc_num = 0.0;
            double acc_den = 0.0;
            for (int64_t c = 0; c < in_c; ++c) {
                const float wv = wr[c];
                const float wn = wv * ir;
                const int32_t idx = lut_search_left(wn, mids, m_root, n_centroids);
                const float qv = lut[idx];
                const float qcw = qv * cw[c];
                acc_num += (double)wv * (double)qcw;
                acc_den += (double)qv * (double)qcw;
            }
            num_out[r] = acc_num;
            den_out[r] = acc_den;
        }
    });
}

void q4_even_pass_block_f32(
    float * restrict wb_t,
    int64_t cnt,
    int64_t out_c,
    int64_t n_groups,
    int64_t group_size,
    const float * restrict ub,
    int64_t ub_ld,
    const float * restrict c_flat,
    const float * restrict mids_flat,
    const float * restrict m_root,
    int32_t n_centroids,
    float dk_floor,
    float * restrict qb_t,
    float * restrict eb_t,
    uint8_t * restrict ib_t
) {
    const int64_t m_stride = (int64_t)(n_centroids - 1);
    const int64_t tile_r = 128;
    const size_t n_tiles = (cnt * out_c >= 32768) ? (size_t)((out_c + tile_r - 1) / tile_r) : 1;

    dispatch_apply(n_tiles, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t t) {
        const int64_t r0 = (n_tiles == 1) ? 0 : (int64_t)t * tile_r;
        const int64_t r1 = (n_tiles == 1) ? out_c : ((r0 + tile_r < out_c) ? (r0 + tile_r) : out_c);
        for (int64_t kk = 0; kk < cnt; ++kk) {
            const float dk_raw = ub[kk * ub_ld + kk];
            const float inv_dk = 1.0f / ((dk_raw > dk_floor) ? dk_raw : dk_floor);
            const float * restrict w_row = wb_t + kk * out_c;
            float * restrict q_row = qb_t + kk * out_c;
            float * restrict e_row = eb_t + kk * out_c;
            uint8_t * restrict i_row = ib_t + kk * out_c;
            if (n_groups == 1) {
                const float mr = m_root[0];
                const float * restrict ms = mids_flat;
                const float * restrict cs = c_flat;
                for (int64_t r = r0; r < r1; ++r) {
                    const float v = w_row[r];
                    const int32_t idx = lut_search_left(v, ms, mr, n_centroids);
                    const float qc = cs[idx];
                    i_row[r] = (uint8_t)idx;
                    q_row[r] = qc;
                    e_row[r] = (v - qc) * inv_dk;
                }
            } else {
                for (int64_t r = r0; r < r1; ++r) {
                    const int64_t g = r / group_size;
                    const float v = w_row[r];
                    const int32_t idx = lut_search_left(v, mids_flat + g * m_stride, m_root[g], n_centroids);
                    const float qc = c_flat[g * (int64_t)n_centroids + idx];
                    i_row[r] = (uint8_t)idx;
                    q_row[r] = qc;
                    e_row[r] = (v - qc) * inv_dk;
                }
            }
            for (int64_t j = kk + 1; j < cnt; ++j) {
                const float u_kj = ub[kk * ub_ld + j];
                float * restrict dst = wb_t + j * out_c;
                for (int64_t r = r0; r < r1; ++r) {
                    dst[r] -= u_kj * e_row[r];
                }
            }
        }
    });
}

void q4_refit_gram_f32(
    const int32_t * restrict inv_2d,
    const float * restrict rw,
    const float * restrict r_scaled_f32,
    int64_t out_c,
    int64_t in_c,
    int32_t k_eff,
    double * restrict g_out
) {
    // Column-slab outer parallelization keeps R[:, p0:p1] (~960 KB for 3840x64) L2-resident across all rows.
    const int64_t tile_p = 64;
    const size_t n_tiles = (size_t)((in_c + tile_p - 1) / tile_p);
    const int64_t k2 = (int64_t)k_eff * (int64_t)k_eff;
    double *tile_acc = (double *)calloc(n_tiles * (size_t)k2, sizeof(double));
    if (!tile_acc) {
        return;
    }

    dispatch_apply(n_tiles, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t t) {
        const int64_t p0 = (int64_t)t * tile_p;
        const int64_t p1 = (p0 + tile_p < in_c) ? (p0 + tile_p) : in_c;
        const int64_t pw = p1 - p0;
        double * restrict g_local = tile_acc + t * (size_t)k2;
        float s_buf[16][64];

        for (int64_t r = 0; r < out_c; ++r) {
            const double rw_r = (double)rw[r];
            const int32_t * restrict inv_r = inv_2d + r * in_c;
            for (int32_t k = 0; k < k_eff; ++k) {
                for (int64_t pp = 0; pp < pw; ++pp) {
                    s_buf[k][pp] = 0.0f;
                }
            }
            for (int64_t c = 0; c < p1; ++c) {
                const int32_t k = inv_r[c];
                const int64_t p_start = (c > p0) ? (c - p0) : 0;
                const float * restrict r_row = r_scaled_f32 + c * in_c + p0;
                float * restrict sk = s_buf[k];
                for (int64_t pp = p_start; pp < pw; ++pp) {
                    sk[pp] += r_row[pp];
                }
            }
            for (int32_t a = 0; a < k_eff; ++a) {
                const float * restrict sa = s_buf[a];
                for (int32_t b = a; b < k_eff; ++b) {
                    const float * restrict sb = s_buf[b];
                    double dot = 0.0;
                    for (int64_t pp = 0; pp < pw; ++pp) {
                        dot += (double)sa[pp] * (double)sb[pp];
                    }
                    g_local[a * k_eff + b] += rw_r * dot;
                }
            }
        }
    });

    for (int64_t i = 0; i < k2; ++i) {
        g_out[i] = 0.0;
    }
    for (size_t t = 0; t < n_tiles; ++t) {
        const double * restrict g_local = tile_acc + t * (size_t)k2;
        for (int32_t a = 0; a < k_eff; ++a) {
            for (int32_t b = a; b < k_eff; ++b) {
                g_out[a * k_eff + b] += g_local[a * k_eff + b];
            }
        }
    }
    for (int32_t a = 0; a < k_eff; ++a) {
        for (int32_t b = a + 1; b < k_eff; ++b) {
            g_out[b * k_eff + a] = g_out[a * k_eff + b];
        }
    }
    free(tile_acc);
}
"""


@functools.lru_cache(maxsize=1)
def load_gptq_native_lib() -> ctypes.CDLL | None:
    """Compiles and loads the tiny C99/GCD GPTQ micro-kernel library once per content hash, or returns None."""
    clang = shutil.which("clang")
    if clang is None or os.uname().sysname != "Darwin":
        return None
    digest = hashlib.sha256(_NATIVE_C_SOURCE.encode("utf-8")).hexdigest()[:16]
    cache_dir = Path.home() / ".cache" / "ane-dictate"
    dylib_path = cache_dir / f"gptq_kernels_{digest}.dylib"
    if not dylib_path.is_file():
        cache_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache_dir) as tmp:
            src_path = Path(tmp) / "gptq_kernels.c"
            out_tmp = Path(tmp) / "gptq_kernels.dylib"
            src_path.write_text(_NATIVE_C_SOURCE, encoding="utf-8")
            proc = subprocess.run(
                [
                    clang,
                    "-O3",
                    "-mcpu=native",
                    "-std=c99",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-shared",
                    "-fPIC",
                    str(src_path),
                    "-o",
                    str(out_tmp),
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"Failed to compile _gptq_native.c:\n{proc.stderr}")
            os.replace(out_tmp, dylib_path)
    lib = ctypes.CDLL(str(dylib_path))
    lib.als_row_scale_step_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.als_row_scale_step_f32.restype = None
    lib.q4_even_pass_block_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_float,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.q4_even_pass_block_f32.restype = None
    lib.q4_refit_gram_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_void_p,
    ]
    lib.q4_refit_gram_f32.restype = None
    return lib


def native_als_row_scale_step_f32(
    w_f32: np.ndarray,
    inv_r_f32: np.ndarray,
    lut_f32: np.ndarray,
    mids_f32: np.ndarray,
    cw_f32: np.ndarray,
    num_out: np.ndarray,
    den_out: np.ndarray,
) -> bool:
    """Fused ALS row-scale update via GCD/C99 for power-of-two `n_centroids in {2, 4, 8, 16}`."""
    n_c = int(lut_f32.size)
    if n_c not in (2, 4, 8, 16):
        return False
    lib = load_gptq_native_lib()
    if lib is None:
        return False
    w_c = np.ascontiguousarray(w_f32, dtype=np.float32)
    inv_r_c = np.ascontiguousarray(inv_r_f32, dtype=np.float32)
    lut_c = np.ascontiguousarray(lut_f32, dtype=np.float32)
    mids_c = np.ascontiguousarray(mids_f32, dtype=np.float32)
    cw_c = np.ascontiguousarray(cw_f32, dtype=np.float32)
    out_c, in_c = w_c.shape
    lib.als_row_scale_step_f32(
        w_c.ctypes.data,
        out_c,
        in_c,
        inv_r_c.ctypes.data,
        lut_c.ctypes.data,
        mids_c.ctypes.data,
        n_c,
        cw_c.ctypes.data,
        num_out.ctypes.data,
        den_out.ctypes.data,
    )
    return True


def native_q4_even_pass_block_f32(
    wb_t: np.ndarray,
    ub: np.ndarray,
    n_groups: int,
    group_size: int,
    c_flat: np.ndarray,
    mids_flat: np.ndarray,
    m_root: np.ndarray,
    n_centroids: int,
    dk_floor: float,
    qb_t: np.ndarray,
    eb_t: np.ndarray,
    ib_t: np.ndarray,
) -> bool:
    """Executes one blocked Cholesky OBC pass step in C99/GCD for `n_centroids in {2, 4, 8, 16}`."""
    if n_centroids not in (2, 4, 8, 16):
        return False
    if not (
        wb_t.flags.c_contiguous
        and qb_t.flags.c_contiguous
        and eb_t.flags.c_contiguous
        and ib_t.flags.c_contiguous
    ):
        return False
    lib = load_gptq_native_lib()
    if lib is None:
        return False
    cnt, out_c = wb_t.shape
    ub_ld = ub.strides[0] // ub.itemsize
    if ub.strides[1] != ub.itemsize:
        return False
    lib.q4_even_pass_block_f32(
        wb_t.ctypes.data,
        cnt,
        out_c,
        n_groups,
        group_size,
        ub.ctypes.data,
        ub_ld,
        c_flat.ctypes.data,
        mids_flat.ctypes.data,
        m_root.ctypes.data,
        n_centroids,
        float(dk_floor),
        qb_t.ctypes.data,
        eb_t.ctypes.data,
        ib_t.ctypes.data,
    )
    return True


def native_q4_refit_gram_f32(
    inv_2d: np.ndarray,
    rw_f32: np.ndarray,
    r_scaled_f32: np.ndarray,
    k_eff: int,
) -> np.ndarray | None:
    """Computes exact sparse upper-triangular KxK Gram matrix via L2-resident GCD/C99 column slabs."""
    if k_eff < 1 or k_eff > 16:
        return None
    lib = load_gptq_native_lib()
    if lib is None:
        return None
    inv_c = np.ascontiguousarray(inv_2d, dtype=np.int32)
    rw_c = np.ascontiguousarray(rw_f32, dtype=np.float32)
    r_c = np.ascontiguousarray(r_scaled_f32, dtype=np.float32)
    out_c, in_c = inv_c.shape
    g_out = np.empty((k_eff, k_eff), dtype=np.float64)
    lib.q4_refit_gram_f32(
        inv_c.ctypes.data,
        rw_c.ctypes.data,
        r_c.ctypes.data,
        out_c,
        in_c,
        int(k_eff),
        g_out.ctypes.data,
    )
    return g_out
