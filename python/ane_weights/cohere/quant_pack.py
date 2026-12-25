"""Pure-NumPy quantization, StreamingHessian, Q4 LUT packing, and pw2 FP8 scale profiling for Cohere 2.0.

Zero `torch` or `coremltools` dependencies so unit tests and audits import this directly in milliseconds.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from ane_weights.cohere.model import fold_depthwise_bn
from ane_weights.cohere.spec import (
    COHERE_ENCODER_MIL_LINEAR_SUFFIXES,
    PW2_DOWN_GAUGE,
    SWIGLU_DOWN_GAUGE,
    CohereConfig,
    ane_rmsnorm_exponent_gauge,
    cohere_ane_residual_scale,
    cohere_uses_rmsnorm_peak_guard,
    qk_subnormal_lift_scale,
)


class GptqMomentMode(StrEnum):
    """Activation second-moment mode for Cohere GPTQ-W4.

    - `UNCENTERED`: `S = E[x x^T] = Sigma_X + mu mu^T`, preserving both variance and massive-activation sink
      mean directions directly inside `W_q` without brittle static bias compensation.
    - `CENTERED`: `Sigma_X = S - mu mu^T` (paired with LS bias correction `b_hat = b + (W - W_q) @ mu`).
    """

    UNCENTERED = "uncentered"
    CENTERED = "centered"


def expected_encoder_linear_ops(cfg: CohereConfig) -> frozenset[str]:
    return frozenset(
        f"l{l_idx}_{suffix}"
        for l_idx in range(cfg.enc_layers)
        for suffix in COHERE_ENCODER_MIL_LINEAR_SUFFIXES
    )


def is_pre_palettized_q4(w: np.ndarray, *, group_size: int = 32, n_centroids: int = 16) -> bool:
    """Returns True when every `group_size`-row block already has <= `n_centroids` unique FP16 values."""
    raw = np.asarray(w)
    if raw.ndim == 0:
        return False
    out_c = int(raw.shape[0])
    if out_c == 0 or (out_c % group_size) != 0:
        return False
    n_groups = out_c // group_size
    f16 = raw if raw.dtype == np.float16 else np.asarray(raw, dtype=np.float32).astype(np.float16)
    grp = f16.reshape(n_groups, -1)
    if grp.shape[1] <= n_centroids:
        return True
    u = grp.view(np.uint16)
    for g in range(n_groups):
        sg = np.sort(u[g])
        cnt = 1 + int(np.count_nonzero(sg[1:] != sg[:-1]))
        if cnt > n_centroids:
            # uint16 distinguishes -0.0 from +0.0 and NaN payloads; confirm with np.unique on boundary.
            if cnt == n_centroids + 1 or np.isnan(grp[g]).any():
                if np.unique(grp[g]).size > n_centroids:
                    return False
            else:
                return False
    return True


def exact_lut_fn(group_weight: np.ndarray, *, n_centroids: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """Extracts a zero-loss sorted `n_centroids`-entry FP16 LUT and uint8 indices from a pre-palettized group."""
    flat = group_weight.reshape(-1)
    if flat.size == 0:
        return np.zeros(n_centroids, dtype=group_weight.dtype), np.empty(0, dtype=np.uint8)
    if flat.dtype != np.float16 or np.isnan(flat).any():
        uniq, inv = np.unique(flat, return_inverse=True)
        if uniq.size > n_centroids:
            raise ValueError(f"Expected <= {n_centroids} unique FP16 values per group, got {uniq.size}")
        lut = np.empty(n_centroids, dtype=group_weight.dtype)
        lut[: uniq.size] = uniq
        if uniq.size < n_centroids:
            lut[uniq.size :] = uniq[-1] if uniq.size > 0 else group_weight.dtype.type(0)
        return lut, inv.astype(np.uint8)
    # O(N) 64 KB L1-resident direct bitset/table over the finite uint16 FP16 domain (0 sort / 0 argsort).
    u = flat.view(np.uint16)
    seen = np.zeros(65536, dtype=np.bool_)
    seen[u] = True
    if seen[0x8000]:
        seen[0] = True
        seen[0x8000] = False
    raw = np.flatnonzero(seen).astype(np.uint16)
    k = int(raw.size)
    if k > n_centroids:
        raise ValueError(f"Expected <= {n_centroids} unique FP16 values per group, got {k}")
    f_vals = np.sort(raw.view(np.float16))
    table = np.zeros(65536, dtype=np.uint8)
    table[f_vals.view(np.uint16)] = np.arange(k, dtype=np.uint8)
    table[0x8000] = table[0]
    inv = table[u]
    lut = np.empty(n_centroids, dtype=np.float16)
    lut[:k] = f_vals
    if k < n_centroids:
        lut[k:] = f_vals[-1]
    return lut, inv


def exact_q4_lut_fn(group_weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extracts a zero-loss sorted 16-entry FP16 LUT and uint8 indices from a pre-palettized weight group."""
    return exact_lut_fn(group_weight, n_centroids=16)


def exact_q3_lut_fn(group_weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extracts a zero-loss sorted 8-entry FP16 LUT and uint8 indices from a pre-palettized weight group."""
    return exact_lut_fn(group_weight, n_centroids=8)


def exact_q2_lut_fn(group_weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extracts a zero-loss sorted 4-entry FP16 LUT and uint8 indices from a pre-palettized weight group."""
    return exact_lut_fn(group_weight, n_centroids=4)


def exact_q1_lut_fn(group_weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extracts a zero-loss sorted 2-entry FP16 LUT and uint8 indices from a pre-palettized weight group."""
    return exact_lut_fn(group_weight, n_centroids=2)


def pack_q4_lut_tensor(
    w_f16: np.ndarray, *, group_size: int = 32, n_centroids: int = 16
) -> tuple[np.ndarray, np.ndarray, tuple[int, int], int]:
    """Packs a pre-palettized 2D FP16 matrix into (lut_f16 [G, K], packed_u4 [(numel+1)//2], shape, group_size)."""
    if w_f16.dtype != np.float16 or w_f16.ndim != 2:
        raise ValueError(f"Expected 2D float16 pre-palettized weight, got {w_f16.dtype} {w_f16.shape}")
    out_c, in_c = w_f16.shape
    if out_c == 0 or (out_c % group_size) != 0:
        raise ValueError(f"out_c={out_c} must be non-zero and divisible by group_size={group_size}")
    if n_centroids > 16:
        raise ValueError(f"Q4 LUTs support at most 16 centroids, got {n_centroids}")
    if np.isnan(w_f16).any():
        raise ValueError("Cannot pack non-finite NaN values into Q4 LUT tensor")
    n_groups = out_c // group_size
    grp_elems = group_size * in_c
    u_all = np.ascontiguousarray(w_f16).view(np.uint16).reshape(n_groups, grp_elems)
    lut_width = 2 if n_centroids <= 2 else (4 if n_centroids <= 4 else (8 if n_centroids <= 8 else 16))
    lut_f16 = np.empty((n_groups, lut_width), dtype=np.float16)
    idx_u8 = np.empty((n_groups, grp_elems), dtype=np.uint8)
    # Reusable 128 KiB L1-resident uint16 bitset + LUT index map (O(N) 0-sort packing across all groups).
    seen = np.zeros(65536, dtype=np.bool_)
    table = np.zeros(65536, dtype=np.uint8)
    ar_k = np.arange(lut_width, dtype=np.uint8)
    for g in range(n_groups):
        u = u_all[g]
        seen[u] = True
        if seen[0x8000]:
            seen[0] = True
            seen[0x8000] = False
        raw = np.flatnonzero(seen).astype(np.uint16)
        seen[raw] = False
        k = int(raw.size)
        if k > n_centroids:
            raise RuntimeError(f"GPTQ LUT output exceeded {n_centroids} FP16 centroids per {group_size} rows")
        if k == 0:
            lut_f16[g] = np.float16(0.0)
            idx_u8[g] = np.uint8(0)
            continue
        uniq = np.sort(raw.view(np.float16))
        table[uniq.view(np.uint16)] = ar_k[:k]
        table[0x8000] = table[0]
        idx_u8[g] = table[u]
        lut_f16[g, :k] = uniq
        if k < lut_width:
            lut_f16[g, k:] = uniq[-1]
    flat_idx = idx_u8.ravel()
    if flat_idx.size & 1:
        flat_idx = np.concatenate([flat_idx, np.zeros(1, dtype=np.uint8)])
    packed_u4 = np.ascontiguousarray((flat_idx[0::2] | (flat_idx[1::2] << np.uint8(4))).astype(np.uint8))
    return np.ascontiguousarray(lut_f16), packed_u4, (out_c, in_c), group_size


def compute_w4_row_scales(
    w_mat: np.ndarray,
    *,
    bias: np.ndarray | None = None,
    name: str = "w4",
) -> np.ndarray:
    """Computes positive FP16 relative output-row RMS scales `r_rel = row_rms / median(row_rms[>0])`.

    Keeps weights and optional fused bias in well-conditioned FP16 range (never amplifies tiny rows by 1/raw_rms)
    so a single per-tensor 16-entry LUT matches per-row magnitudes across heterogeneous projections (e.g. Q/K vs V).
    """
    w64 = np.asarray(w_mat, dtype=np.float64)
    if w64.ndim < 2 or w64.shape[0] == 0 or w64.size == 0:
        raise ValueError(f"{name}: expected non-empty >=2D weight matrix, got shape {w64.shape}")
    w2d = w64.reshape(w64.shape[0], -1)
    if not np.all(np.isfinite(w2d)):
        raise ValueError(f"{name}: weight matrix contains non-finite values")
    row_rms = np.sqrt(np.mean(w2d * w2d, axis=1))
    pos = row_rms > 0.0
    med = float(np.median(row_rms[pos])) if np.any(pos) else 1.0
    if not (math.isfinite(med) and med > 0.0):
        raise ValueError(f"{name}: invalid median row RMS {med}")
    r_rel = np.where(pos, row_rms / med, 1.0)
    r_f16 = checked_f16(r_rel, f"{name}.row_scale")
    if np.any(pos & (r_f16 <= np.float16(0.0))):
        raise ValueError(f"{name}: non-zero row RMS underflowed FP16 relative scale to zero")
    r64 = r_f16.astype(np.float64)
    checked_f16(w2d / r64[:, None], f"{name}.w_div_row_scale")
    if bias is not None:
        b64 = np.asarray(bias, dtype=np.float64).reshape(-1)
        if b64.shape != (w2d.shape[0],) or not np.all(np.isfinite(b64)):
            raise ValueError(f"{name}: invalid bias shape/values {b64.shape} for out_c={w2d.shape[0]}")
        checked_f16(b64 / r64, f"{name}.b_div_row_scale")
    return np.ascontiguousarray(r_f16, dtype=np.float16)


def _searchsorted_left_branchless_1d(mids: np.ndarray, vals: np.ndarray) -> np.ndarray:
    """Exact `np.searchsorted(mids, vals, side='left')` via branchless binary search for <= 16-entry LUTs."""
    n_m = int(mids.size)
    if n_m == 15:
        idx = (vals > mids[7]).astype(np.intp) << 3
        idx += (vals > mids[idx + 3]).astype(np.intp) << 2
        idx += (vals > mids[idx + 1]).astype(np.intp) << 1
        idx += (vals > mids[idx]).astype(np.intp)
        return idx
    if n_m == 7:
        idx = (vals > mids[3]).astype(np.intp) << 2
        idx += (vals > mids[idx + 1]).astype(np.intp) << 1
        idx += (vals > mids[idx]).astype(np.intp)
        return idx
    if n_m == 3:
        idx = (vals > mids[1]).astype(np.intp) << 1
        idx += (vals > mids[idx]).astype(np.intp)
        return idx
    if n_m == 1:
        return (vals > mids[0]).astype(np.intp)
    return np.searchsorted(mids, vals)


def _als_lloyd_lut_f16(
    w2d: np.ndarray,
    r_cur: np.ndarray,
    rw_base: np.ndarray,
    cw_vec: np.ndarray,
    n_centroids: int,
    n_lloyd: int,
    qs: np.ndarray,
    step: int,
    max_samples: int,
) -> np.ndarray:
    """Subsampled weighted 1D Lloyd-Max FP16 LUT fit using branchless left-searchsorted."""
    # Strided 1D view matches `w2d.ravel()[::step][:max_samples]` without allocating full `w2d / r_cur[:, None]`.
    in_c = int(w2d.shape[1])
    sample_lin = np.arange(0, w2d.size, step, dtype=np.intp)[:max_samples]
    s_row = sample_lin // in_c
    s_col = sample_lin - s_row * in_c
    r_s = r_cur[s_row]
    ws = (w2d[s_row, s_col] / r_s).astype(np.float32)
    wts = (r_s * r_s) * rw_base[s_row] * cw_vec[s_col]
    c = np.sort(np.quantile(ws, qs).astype(np.float32))
    for _ll in range(max(1, int(n_lloyd))):
        mids = 0.5 * (c[:-1] + c[1:])
        idx = _searchsorted_left_branchless_1d(mids, ws)
        cnt = np.bincount(idx, weights=wts, minlength=n_centroids)
        sm = np.bincount(idx, weights=ws * wts, minlength=n_centroids)
        upd = np.where(cnt > 0.0, sm / np.maximum(cnt, 1e-30), c)
        c = np.sort(upd.astype(np.float16).astype(np.float32))
    return np.sort(c.astype(np.float16))


def compute_w4_row_scales_als(
    w_mat: np.ndarray,
    col_weights: np.ndarray,
    *,
    bias: np.ndarray | None = None,
    row_weights: np.ndarray | None = None,
    n_centroids: int = 16,
    n_iters: int = 3,
    n_lloyd: int = 8,
    name: str = "w4",
    return_lut: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Alternating least-squares FP16 relative output-row scales for per-tensor W4 LUT (`g1_row_scale`).

    Optimizes `(r_out, K-entry FP16 LUT)` jointly under `col_weights` (Hessian diagonal `H_diag`) so outlier
    rows/channels cannot collapse the global 1D LUT (measured 9x–29x lower real activation output error than
    fixed `row_rms / median` on `L04_ff2_down`, `L24_pw1`, `L44_ff1_down`). Keeps median(r) == 1.0 gauge and
    validates finite positive FP16 scales plus finite `w / r` and `bias / r`.
    """
    w64 = np.asarray(w_mat, dtype=np.float64)
    if w64.ndim < 2 or w64.shape[0] == 0 or w64.size == 0:
        raise ValueError(f"{name}: expected non-empty >=2D weight matrix, got shape {w64.shape}")
    w2d = w64.reshape(w64.shape[0], -1)
    if not np.all(np.isfinite(w2d)):
        raise ValueError(f"{name}: weight matrix contains non-finite values")
    if n_centroids < 2 or n_centroids > 16:
        raise ValueError(f"{name}: n_centroids must be in [2, 16], got {n_centroids}")
    out_c, in_c = w2d.shape
    cw = np.maximum(np.asarray(col_weights, dtype=np.float64).reshape(-1), 1e-12)
    if cw.shape != (in_c,) or not np.all(np.isfinite(cw)):
        raise ValueError(f"{name}: invalid col_weights shape={cw.shape} for in_c={in_c}")
    if row_weights is not None:
        rw_base = np.maximum(np.asarray(row_weights, dtype=np.float64).reshape(-1), 0.0)
        if rw_base.shape != (out_c,) or not np.all(np.isfinite(rw_base)):
            raise ValueError(f"{name}: invalid row_weights shape={rw_base.shape} for out_c={out_c}")
    else:
        rw_base = np.ones((out_c,), dtype=np.float64)

    r_init = compute_w4_row_scales(w2d, bias=bias, name=name).astype(np.float64)
    row_rms = np.sqrt(np.mean(w2d * w2d, axis=1))
    pos = row_rms > 0.0
    r = r_init.copy()
    qs = np.linspace(0.02, 0.98, n_centroids)
    max_samples = 131072
    total_elems = out_c * in_c
    step = max(1, total_elems // max_samples)
    w_f32 = w2d.astype(np.float32)
    cw_f32 = cw.astype(np.float32)
    tile_r = max(64, min(out_c, (2 * 1024 * 1024) // max(1, in_c * 4)))
    last_lut_f16 = np.zeros((1, n_centroids), dtype=np.float16)

    for _ in range(max(1, int(n_iters))):
        r_f16 = np.clip(r, 1e-4, 1e4).astype(np.float16)
        r_cur = np.where(r_f16 > np.float16(0.0), r_f16.astype(np.float64), r_init)
        lut_f16_iter = _als_lloyd_lut_f16(w2d, r_cur, rw_base, cw, n_centroids, n_lloyd, qs, step, max_samples)
        last_lut_f16 = lut_f16_iter.reshape(1, n_centroids)
        lut_f32 = lut_f16_iter.astype(np.float32)
        mids = 0.5 * (lut_f32[:-1] + lut_f32[1:])
        inv_r_f32 = (1.0 / r_cur).astype(np.float32)
        num = np.empty(out_c, dtype=np.float64)
        den = np.empty(out_c, dtype=np.float64)
        from ane_weights._gptq_native import native_als_row_scale_step_f32

        if not native_als_row_scale_step_f32(w_f32, inv_r_f32, lut_f32, mids, cw_f32, num, den):
            for r0 in range(0, out_c, tile_r):
                r1 = min(out_c, r0 + tile_r)
                wt = w_f32[r0:r1]
                wn_t = wt * inv_r_f32[r0:r1, None]
                idx_t = _searchsorted_left_branchless_1d(mids, wn_t)
                q_t = lut_f32[idx_t]
                q_cw = q_t * cw_f32[None, :]
                num[r0:r1] = np.sum(wt * q_cw, axis=1, dtype=np.float64)
                den[r0:r1] = np.sum(q_t * q_cw, axis=1, dtype=np.float64)
        r_next = np.where((den > 1e-18) & (num > 0.0), num / den, r_cur)
        med = float(np.median(r_next[pos])) if np.any(pos) else 1.0
        if not (math.isfinite(med) and med > 0.0):
            break
        r = np.clip(r_next / med, 1e-4, 1e4)

    r_final = checked_f16(r, f"{name}.row_scale_als")
    fallback_used = False
    if np.any(pos & (r_final <= np.float16(0.0))):
        r_final = compute_w4_row_scales(w2d, bias=bias, name=name)
        fallback_used = True
    else:
        r_f64 = r_final.astype(np.float64)
        try:
            checked_f16(w2d / r_f64[:, None], f"{name}.w_div_row_scale_als")
            if bias is not None:
                b64 = np.asarray(bias, dtype=np.float64).reshape(-1)
                checked_f16(b64 / r_f64, f"{name}.b_div_row_scale_als")
        except ValueError:
            r_final = compute_w4_row_scales(w2d, bias=bias, name=name)
            fallback_used = True
    r_out = np.ascontiguousarray(r_final, dtype=np.float16)
    if not return_lut:
        return r_out
    if fallback_used:
        r_fb64 = r_out.astype(np.float64)
        fb_lut = _als_lloyd_lut_f16(w2d, r_fb64, rw_base, cw, n_centroids, n_lloyd, qs, step, max_samples)
        last_lut_f16 = fb_lut.reshape(1, n_centroids)
    return r_out, np.ascontiguousarray(last_lut_f16, dtype=np.float16)


class PackedQ4Weights(Mapping[str, np.ndarray]):
    """Compact uint4+FP16-LUT Mapping[str, np.ndarray] (~4x smaller than retaining dense FP16 across 48L).

    When `row_scale` is attached (`g1_row_scale`), `__getitem__` and `unpack_lut_and_indices` return the raw
    pre-scaled `Q ~= W / row_scale` tensor matching the `conv` weight, while `row_scale(op_name)` supplies the
    exact post-conv FP16 multiplier `r_rel`.
    """

    def __init__(self) -> None:
        self._entries: dict[str, tuple[np.ndarray, np.ndarray, tuple[int, int], int]] = {}
        self._row_scales: dict[str, np.ndarray] = {}

    def set_packed(
        self,
        op_name: str,
        w_f16: np.ndarray,
        *,
        group_size: int = 32,
        n_centroids: int = 16,
        row_scale: np.ndarray | None = None,
    ) -> None:
        if row_scale is not None:
            rs = np.asarray(row_scale, dtype=np.float16).reshape(-1)
            if rs.shape != (int(w_f16.shape[0]),) or not np.all(np.isfinite(rs)) or np.any(rs <= np.float16(0.0)):
                raise ValueError(f"{op_name}: row_scale must be finite > 0 FP16 shape {(int(w_f16.shape[0]),)}")
            self._row_scales[op_name] = np.ascontiguousarray(rs, dtype=np.float16)
        else:
            self._row_scales.pop(op_name, None)
        self._entries[op_name] = pack_q4_lut_tensor(w_f16, group_size=group_size, n_centroids=n_centroids)

    def row_scale(self, op_name: str) -> np.ndarray | None:
        return self._row_scales.get(op_name)

    def group_size(self, op_name: str) -> int:
        return int(self._entries[op_name][3])

    def unpack_lut_and_indices(self, op_name: str) -> tuple[np.ndarray, np.ndarray]:
        """Returns `(lut_f16 [G, 16], idx_u8 [G, group_size * in_c])` directly for zero-scan CoreML replay."""
        lut_f16, packed_u4, shape, group_size = self._entries[op_name]
        out_c, in_c = shape
        n_groups = out_c // group_size
        n_elems = out_c * in_c
        unpacked = np.empty(packed_u4.size * 2, dtype=np.uint8)
        unpacked[0::2] = packed_u4 & np.uint8(0x0F)
        unpacked[1::2] = packed_u4 >> np.uint8(4)
        return lut_f16, np.ascontiguousarray(unpacked[:n_elems].reshape(n_groups, group_size * in_c))

    def __getitem__(self, op_name: str) -> np.ndarray:
        lut_f16, idx = self.unpack_lut_and_indices(op_name)
        shape = self._entries[op_name][2]
        g_idx = np.arange(lut_f16.shape[0])[:, None]
        return np.ascontiguousarray(lut_f16[g_idx, idx].reshape(shape))

    def __contains__(self, op_name: object) -> bool:
        return op_name in self._entries

    def __iter__(self) -> Iterator[str]:
        return iter(self._entries)

    def __len__(self) -> int:
        return len(self._entries)


class PackedW4LinearWeights(Mapping[str, np.ndarray]):
    """Compact signed-INT4 + per-channel FP16 scale Mapping for `constexpr_blockwise_shift_scale` replay.

    Stores 2 signed 4-bit two's-complement nibbles per byte (`q_int8 in [-7, +7]`) alongside per-row FP16
    `scale_f16 [out_c]` (`0.0` only for exact zero rows with all-zero codes).
    """

    def __init__(self) -> None:
        self._entries: dict[str, tuple[np.ndarray, np.ndarray, tuple[int, int]]] = {}

    def set_packed(self, op_name: str, q_int8: np.ndarray, scale_f16: np.ndarray) -> None:
        q = np.asarray(q_int8, dtype=np.int8)
        if q.ndim != 2 or q.shape[0] == 0 or q.shape[1] == 0:
            raise ValueError(f"{op_name}: expected non-empty 2D int8 codes, got {q.shape}")
        if int(np.min(q)) < -7 or int(np.max(q)) > 7:
            raise ValueError(
                f"{op_name}: int4 codes must be in [-7, +7], got [{int(np.min(q))}, {int(np.max(q))}]"
            )
        out_c, in_c = q.shape
        sc = np.asarray(scale_f16, dtype=np.float16).reshape(-1)
        if sc.shape != (out_c,) or not np.all(np.isfinite(sc)) or np.any(sc < np.float16(0.0)):
            raise ValueError(f"{op_name}: scale_f16 must be finite >= 0 shape {(out_c,)}, got {sc.shape}")
        if np.any(sc == np.float16(0.0)) and np.any(q[sc == np.float16(0.0)] != 0):
            raise ValueError(f"{op_name}: non-zero int4 codes under zero scale")
        nibbles = (q.ravel().view(np.uint8)) & np.uint8(0x0F)
        if nibbles.size & 1:
            nibbles = np.concatenate([nibbles, np.zeros(1, dtype=np.uint8)])
        packed_u4 = np.ascontiguousarray((nibbles[0::2] | (nibbles[1::2] << np.uint8(4))).astype(np.uint8))
        self._entries[op_name] = (packed_u4, np.ascontiguousarray(sc, dtype=np.float16), (out_c, in_c))

    def unpack_int4_and_scales(self, op_name: str) -> tuple[np.ndarray, np.ndarray]:
        """Returns sign-extended `(q_int8 [out_c, in_c], scale_f16 [out_c])` bit-for-bit."""
        packed_u4, sc_f16, (out_c, in_c) = self._entries[op_name]
        n_elems = out_c * in_c
        unpacked = np.empty(packed_u4.size * 2, dtype=np.uint8)
        unpacked[0::2] = packed_u4 & np.uint8(0x0F)
        unpacked[1::2] = packed_u4 >> np.uint8(4)
        raw = unpacked[:n_elems].astype(np.int8)
        q_i8 = np.where(raw >= 8, raw - 16, raw).astype(np.int8).reshape(out_c, in_c)
        return np.ascontiguousarray(q_i8), sc_f16

    def __getitem__(self, op_name: str) -> np.ndarray:
        q_i8, sc_f16 = self.unpack_int4_and_scales(op_name)
        return np.ascontiguousarray(
            (q_i8.astype(np.float32) * sc_f16.astype(np.float32)[:, None]).astype(np.float16)
        )

    def __contains__(self, op_name: object) -> bool:
        return op_name in self._entries

    def __iter__(self) -> Iterator[str]:
        return iter(self._entries)

    def __len__(self) -> int:
        return len(self._entries)


class StreamingHessian:
    """Streaming FP64 weighted West/Chan-Golub-LeVeque covariance + Bartlett-Kish effective sample size."""

    def __init__(self, in_c: int) -> None:
        if in_c < 1:
            raise ValueError(f"in_c must be >= 1, got {in_c}")
        self.in_c = int(in_c)
        self._centered_ss = np.zeros((self.in_c, self.in_c), dtype=np.float64)
        self._mean = np.zeros((self.in_c,), dtype=np.float64)
        self.n_tokens = 0
        self._w_sum = 0.0
        self._cluster_w2_sum = 0.0

    def update(self, acts: np.ndarray, *, sample_weights: np.ndarray | float | None = None) -> None:
        arr = np.asarray(acts, dtype=np.float64)
        if arr.ndim < 1 or arr.shape[-1] != self.in_c:
            raise ValueError(f"Expected trailing dim {self.in_c}, got shape {arr.shape}")
        a2d = arr.reshape(-1, self.in_c)
        n_b = int(a2d.shape[0])
        if n_b == 0:
            raise ValueError("StreamingHessian.update received zero tokens")
        if not np.all(np.isfinite(a2d)):
            raise ValueError("StreamingHessian.update received non-finite activations")

        if sample_weights is None:
            w_b = float(n_b)
            n_b_kish = float(n_b)
            mu_b = np.mean(a2d, axis=0, dtype=np.float64)
            centered_b = a2d - mu_b[None, :]
            css_b = centered_b.T @ centered_b
        elif isinstance(sample_weights, (int, float, np.floating)):
            sw_f = float(sample_weights)
            if not (math.isfinite(sw_f) and sw_f > 0.0):
                raise ValueError(f"sample_weights scalar must be finite and > 0, got {sample_weights}")
            w_b = sw_f * float(n_b)
            n_b_kish = float(n_b)
            mu_b = np.mean(a2d, axis=0, dtype=np.float64)
            centered_b = a2d - mu_b[None, :]
            css_b = sw_f * (centered_b.T @ centered_b)
        else:
            sw = np.asarray(sample_weights, dtype=np.float64).reshape(-1)
            if sw.shape != (n_b,) or not np.all(np.isfinite(sw)) or np.any(sw <= 0.0):
                raise ValueError(f"sample_weights must be finite > 0 of shape {(n_b,)}, got {sw.shape}")
            w_b = float(np.sum(sw))
            n_b_kish = (w_b * w_b) / max(float(np.sum(sw * sw)), 1e-300)
            mu_b = (sw @ a2d) / w_b
            centered_b = a2d - mu_b[None, :]
            css_b = (centered_b * sw[:, None]).T @ centered_b

        if n_b < 3:
            t_eff = max(1.0, n_b_kish)
        else:
            var_tot = float(np.sum(centered_b * centered_b))
            if var_tot <= 1e-30:
                t_eff = 1.0
            else:
                lag1 = float(np.sum(centered_b[:-1] * centered_b[1:]))
                denom = var_tot * (float(n_b - 1) / float(n_b))
                rho1 = float(np.clip(lag1 / max(denom, 1e-30), 0.0, 0.98))
                t_eff = max(1.0, n_b_kish * ((1.0 - rho1) / (1.0 + rho1)))

        cluster_w2 = (w_b * w_b) / t_eff
        if self.n_tokens == 0:
            self._mean = mu_b
            self._centered_ss = css_b
            self.n_tokens = n_b
            self._w_sum = w_b
            self._cluster_w2_sum = cluster_w2
            return
        w_a = self._w_sum
        w_total = w_a + w_b
        delta = mu_b - self._mean
        weight = (w_a * w_b) / w_total
        self._centered_ss += css_b + weight * np.outer(delta, delta)
        self._mean += (w_b / w_total) * delta
        self.n_tokens += n_b
        self._w_sum = w_total
        self._cluster_w2_sum += cluster_w2

    def update_batch(
        self,
        clips: Sequence[np.ndarray],
        sample_weights_list: Sequence[np.ndarray | float] | None = None,
    ) -> None:
        """Exact streaming two-pass batched Chan-Golub-LeVeque update without concatenating `x_all` in RAM."""
        if not clips:
            raise ValueError("StreamingHessian.update_batch received empty clips sequence")
        if sample_weights_list is not None and len(sample_weights_list) != len(clips):
            raise ValueError("sample_weights_list length mismatch in update_batch")

        row_step = 4096
        w_batch = 0.0
        n_batch = 0
        cw2_batch = 0.0
        weighted_sum = np.zeros(self.in_c, dtype=np.float64)
        norm_sws: list[np.ndarray | float | None] = []

        for idx, acts in enumerate(clips):
            arr = np.asarray(acts)
            if arr.ndim < 1 or arr.shape[-1] != self.in_c:
                raise ValueError(f"Expected trailing dim {self.in_c}, got shape {arr.shape}")
            a2d_raw = arr.reshape(-1, self.in_c)
            n_b = int(a2d_raw.shape[0])
            if n_b == 0:
                raise ValueError("StreamingHessian.update_batch received zero-token clip")
            a2d = a2d_raw if a2d_raw.dtype == np.float64 else a2d_raw.astype(np.float64)
            if not np.all(np.isfinite(a2d)):
                raise ValueError("StreamingHessian.update_batch received non-finite activations")
            raw_sw = None if sample_weights_list is None else sample_weights_list[idx]
            if raw_sw is None:
                w_b = float(n_b)
                n_b_kish = float(n_b)
                mu_b = np.mean(a2d, axis=0, dtype=np.float64)
                weighted_sum += mu_b * w_b
                norm_sws.append(None)
            elif isinstance(raw_sw, (int, float, np.floating)):
                sw_f = float(raw_sw)
                if not (math.isfinite(sw_f) and sw_f > 0.0):
                    raise ValueError(f"sample_weights scalar must be finite and > 0, got {raw_sw}")
                w_b = sw_f * float(n_b)
                n_b_kish = float(n_b)
                mu_b = np.mean(a2d, axis=0, dtype=np.float64)
                weighted_sum += mu_b * w_b
                norm_sws.append(sw_f)
            else:
                sw = np.asarray(raw_sw, dtype=np.float64).reshape(-1)
                if sw.shape != (n_b,) or not np.all(np.isfinite(sw)) or np.any(sw <= 0.0):
                    raise ValueError(f"sample_weights must be finite > 0 of shape {(n_b,)}, got {sw.shape}")
                w_b = float(np.sum(sw))
                n_b_kish = (w_b * w_b) / max(float(np.sum(sw * sw)), 1e-300)
                ws_clip = sw @ a2d
                mu_b = ws_clip / w_b
                weighted_sum += ws_clip
                norm_sws.append(sw)

            centered_b = a2d - mu_b[None, :]
            if n_b < 3:
                t_eff = max(1.0, n_b_kish)
            else:
                cb_flat = centered_b.ravel()
                var_tot = float(cb_flat @ cb_flat)
                if var_tot <= 1e-30:
                    t_eff = 1.0
                else:
                    lag1 = float(centered_b[:-1].ravel() @ centered_b[1:].ravel())
                    denom = var_tot * (float(n_b - 1) / float(n_b))
                    rho1 = float(np.clip(lag1 / max(denom, 1e-30), 0.0, 0.98))
                    t_eff = max(1.0, n_b_kish * ((1.0 - rho1) / (1.0 + rho1)))

            w_batch += w_b
            n_batch += n_b
            cw2_batch += (w_b * w_b) / t_eff

        mu_batch = weighted_sum / w_batch
        css_batch = np.zeros((self.in_c, self.in_c), dtype=np.float64)
        slab_rows = min(row_step, max(1, n_batch))
        slab = np.empty((slab_rows, self.in_c), dtype=np.float64)
        filled = 0
        for acts, norm_sw in zip(clips, norm_sws, strict=True):
            a2d_raw = np.asarray(acts).reshape(-1, self.in_c)
            n_b = int(a2d_raw.shape[0])
            pos = 0
            while pos < n_b:
                take = min(n_b - pos, slab_rows - filled)
                chunk = a2d_raw[pos : pos + take]
                dst = slab[filled : filled + take]
                np.subtract(chunk, mu_batch[None, :], out=dst, casting="unsafe")
                if isinstance(norm_sw, float):
                    dst *= math.sqrt(norm_sw)
                elif norm_sw is not None:
                    dst *= np.sqrt(norm_sw[pos : pos + take])[:, None]
                filled += take
                pos += take
                if filled == slab_rows:
                    css_batch += slab.T @ slab
                    filled = 0
        if filled > 0:
            active_slab = slab[:filled]
            css_batch += active_slab.T @ active_slab
        del slab

        if self.n_tokens == 0:
            self._mean = mu_batch
            self._centered_ss = css_batch
            self.n_tokens = n_batch
            self._w_sum = w_batch
            self._cluster_w2_sum = cw2_batch
            return
        w_a = self._w_sum
        w_total = w_a + w_batch
        delta = mu_batch - self._mean
        weight = (w_a * w_batch) / w_total
        self._centered_ss += css_batch + weight * np.outer(delta, delta)
        self._mean += (w_batch / w_total) * delta
        self.n_tokens += n_batch
        self._w_sum = w_total
        self._cluster_w2_sum += cw2_batch

    def merge(self, other: StreamingHessian) -> None:
        if other.in_c != self.in_c:
            raise ValueError(f"Dimension mismatch: {self.in_c} vs {other.in_c}")
        if other.n_tokens == 0:
            return
        if self.n_tokens == 0:
            self._centered_ss = other._centered_ss.copy()
            self._mean = other._mean.copy()
            self.n_tokens = other.n_tokens
            self._w_sum = other._w_sum
            self._cluster_w2_sum = other._cluster_w2_sum
            return
        w_a, w_b = self._w_sum, other._w_sum
        w_total = w_a + w_b
        delta = other._mean - self._mean
        weight = (w_a * w_b) / w_total
        self._centered_ss += other._centered_ss + weight * np.outer(delta, delta)
        self._mean += (w_b / w_total) * delta
        self.n_tokens += other.n_tokens
        self._w_sum = w_total
        self._cluster_w2_sum += other._cluster_w2_sum

    def kish_n_eff(self) -> float:
        if self.n_tokens == 0 or self._w_sum <= 0.0:
            raise ValueError("StreamingHessian accumulated zero tokens")
        return float((self._w_sum * self._w_sum) / max(self._cluster_w2_sum, 1e-300))

    def mean(self) -> np.ndarray:
        if self.n_tokens == 0 or self._w_sum <= 0.0:
            raise ValueError("StreamingHessian accumulated zero tokens")
        mu = self._mean.copy()
        if not np.all(np.isfinite(mu)):
            raise ValueError("StreamingHessian mean contains non-finite entries")
        return mu

    def covariance(self) -> np.ndarray:
        if self.n_tokens == 0 or self._w_sum <= 0.0:
            raise ValueError("StreamingHessian accumulated zero tokens")
        cov = self._centered_ss / self._w_sum
        cov = 0.5 * (cov + cov.T)
        if not np.all(np.isfinite(cov)):
            raise ValueError("StreamingHessian covariance contains non-finite entries")
        return cov

    def moments(self) -> tuple[np.ndarray, np.ndarray]:
        cov = self.covariance()
        mean = self._mean.copy()
        second_moment = cov + np.outer(mean, mean)
        second_moment = 0.5 * (second_moment + second_moment.T)
        if not (np.all(np.isfinite(second_moment)) and np.all(np.isfinite(mean))):
            raise ValueError("StreamingHessian moments contain non-finite entries")
        return second_moment, mean


def psd_gram_factor(moment: np.ndarray, *, rel_neg_tol: float = 1e-6) -> np.ndarray:
    """Factors a symmetric PSD moment matrix `M` into `X_eff` (`[r, d]`, `r <= d`) with `(1/r) X_eff^T X_eff == M`.

    Enables exact, bounded-RAM (`O(d^2)`) streaming calls into `solve_block_gptq_w4` without retaining
    full `[N_tokens, d]` activation matrices across calibration clips. Fails loudly on non-finite,
    zero-trace, or indefinite matrices.
    """
    m = np.asarray(moment, dtype=np.float64)
    if m.ndim != 2 or m.shape[0] != m.shape[1] or m.shape[0] == 0:
        raise ValueError(f"Expected non-empty square moment matrix, got {m.shape}")
    if not np.all(np.isfinite(m)):
        raise ValueError("Calibration moment matrix contains non-finite entries")
    m = 0.5 * (m + m.T)
    dim = m.shape[0]
    trace = float(np.trace(m))
    if not math.isfinite(trace) or trace <= 0.0:
        raise ValueError(f"Calibration Hessian has zero or non-positive trace: {trace}")
    try:
        chol = np.linalg.cholesky(m)
    except np.linalg.LinAlgError:
        eigvals, eigvecs = np.linalg.eigh(m)
        max_eig = float(eigvals[-1])
        min_eig = float(eigvals[0])
        if not (math.isfinite(max_eig) and max_eig > 0.0):
            raise ValueError(f"Calibration Hessian has zero or non-positive max eigenvalue: {max_eig}") from None
        if min_eig < -rel_neg_tol * max_eig:
            raise ValueError(
                f"Calibration Hessian is indefinite (min_eig={min_eig:.3e}, max_eig={max_eig:.3e})"
            ) from None
        pos = eigvals > (1e-12 * max_eig)
        rank = int(np.sum(pos))
        if rank == 0:
            raise ValueError("Calibration Hessian has zero positive eigenvalues") from None
        return np.sqrt(float(rank)) * (np.sqrt(eigvals[pos])[:, None] * eigvecs[:, pos].T)
    return np.sqrt(float(dim)) * chol.T


@dataclass(frozen=True)
class AneEncoderGaugeContext:
    """Shared ANE RMSNorm exponent gauge, residual scales, and FP16-rounded RoPE tables for encoder calibration."""

    res_scale: float
    lifted_eps: float
    eps_f16: float
    guarded: bool
    static_rmsnorm: bool
    inv_swiglu_gauge: np.float32
    inv_pw2_gauge: np.float32
    ff_res_scale: float
    ff_down_weight_scale: float
    att_res_scale: float
    conv_res_scale: float
    pw2_weight_scale: float
    inv_sqrt_d: float
    cos_tab_f32: np.ndarray
    sin_tab_f32: np.ndarray
    half_d: int

    def apply_rope_f16(self, xh: np.ndarray, t_len: int) -> np.ndarray:
        xh_f16 = checked_f16(xh, "qk_rmsnorm").astype(np.float32)
        c = self.cos_tab_f32[:, :t_len, :]
        s = self.sin_tab_f32[:, :t_len, :]
        x1 = xh_f16[:, :, : self.half_d]
        x2 = xh_f16[:, :, self.half_d :]
        r1 = checked_f16(x1 * c - x2 * s, "rope_r1").astype(np.float32)
        r2 = checked_f16(x2 * c + x1 * s, "rope_r2").astype(np.float32)
        return np.concatenate([r1, r2], axis=-1)


def build_ane_encoder_gauge_context(
    cfg: CohereConfig,
    max_t: int,
    *,
    use_peak_guard: bool | None = None,
    static_rmsnorm: bool = False,
) -> AneEncoderGaugeContext:
    """Constructs the shared ANE gauge and RoPE context matching exported encoder MIL ops."""
    res_scale, lifted_eps = ane_rmsnorm_exponent_gauge(cfg.rms_norm_eps, cohere_ane_residual_scale(cfg))
    eps_f16 = float(np.float16(max(lifted_eps, 9.536743e-7)))
    guarded = (
        False
        if static_rmsnorm
        else (cohere_uses_rmsnorm_peak_guard(cfg) if use_peak_guard is None else bool(use_peak_guard))
    )
    ff_res_scale = float(cfg.ffn_residual_scale) * float(res_scale)
    att_res_scale = float(res_scale)
    conv_res_scale = float(res_scale)
    cos_full_f16, sin_full_f16 = rope_cos_sin_tables(max_t, cfg.enc_head_dim, cfg.rope_theta)
    return AneEncoderGaugeContext(
        res_scale=res_scale,
        lifted_eps=lifted_eps,
        eps_f16=eps_f16,
        guarded=guarded,
        static_rmsnorm=bool(static_rmsnorm),
        inv_swiglu_gauge=np.float32(1.0 / SWIGLU_DOWN_GAUGE),
        inv_pw2_gauge=np.float32(1.0 / PW2_DOWN_GAUGE),
        ff_res_scale=ff_res_scale,
        ff_down_weight_scale=ff_res_scale * float(SWIGLU_DOWN_GAUGE),
        att_res_scale=att_res_scale,
        conv_res_scale=conv_res_scale,
        pw2_weight_scale=conv_res_scale * float(PW2_DOWN_GAUGE),
        inv_sqrt_d=float(np.float16(1.0 / math.sqrt(cfg.enc_head_dim))),
        cos_tab_f32=cos_full_f16[0, 0].T[None, :, :].astype(np.float32),
        sin_tab_f32=sin_full_f16[0, 0].T[None, :, :].astype(np.float32),
        half_d=cfg.enc_head_dim // 2,
    )


def validate_encoder_hidden_clips(
    initial_hidden_states: Sequence[np.ndarray],
    enc_hidden: int,
    *,
    require_finite: bool = False,
) -> list[np.ndarray]:
    """Validates and FP16-checks encoder calibration clip arrays `[T, enc_hidden]`."""
    h_clips: list[np.ndarray] = []
    for idx, h in enumerate(initial_hidden_states):
        arr = np.asarray(h, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] != enc_hidden:
            raise ValueError(
                f"initial_hidden_states[{idx}] shape {arr.shape} incompatible with enc_hidden={enc_hidden}"
            )
        if require_finite and not np.all(np.isfinite(arr)):
            raise ValueError(f"initial_hidden_states[{idx}] contains non-finite activations")
        h_clips.append(checked_f16(arr, "encoder input").astype(np.float32))
    return h_clips


def profile_cohere_pw2_fp8_scales(
    weights: Mapping[str, np.ndarray],
    cfg: CohereConfig,
    initial_hidden_states: Sequence[np.ndarray],
    *,
    layer_start: int = 0,
    layer_end: int | None = None,
    use_peak_guard: bool | None = None,
) -> dict[str, object]:
    """Profiles real deployed FP16-reference `pw2` (`silu(dw) / PW2_DOWN_GAUGE`) `fp8_scales` and INT8 MAC peaks."""
    if not initial_hidden_states:
        raise ValueError("profile_cohere_pw2_fp8_scales requires non-empty initial_hidden_states")
    l_hi = cfg.enc_layers if layer_end is None else int(layer_end)
    l_lo = int(layer_start)
    if not (0 <= l_lo <= l_hi <= cfg.enc_layers):
        raise ValueError(f"Invalid layer range [{l_lo}, {l_hi}) for enc_layers={cfg.enc_layers}")

    h_clips = validate_encoder_hidden_clips(initial_hidden_states, cfg.enc_hidden)
    max_t = max(int(hc.shape[0]) for hc in h_clips)
    gctx = build_ane_encoder_gauge_context(cfg, max_t, use_peak_guard=use_peak_guard)
    eps_f16 = gctx.eps_f16
    guarded = gctx.guarded
    inv_swiglu_gauge = gctx.inv_swiglu_gauge
    inv_pw2_gauge = gctx.inv_pw2_gauge
    ff_res_scale = gctx.ff_res_scale
    ff_down_weight_scale = gctx.ff_down_weight_scale
    att_res_scale = gctx.att_res_scale
    conv_res_scale = gctx.conv_res_scale
    pw2_weight_scale = gctx.pw2_weight_scale
    inv_sqrt_d = gctx.inv_sqrt_d
    _rope = gctx.apply_rope_f16

    def _lin(x: np.ndarray, w: np.ndarray, b: np.ndarray | None) -> np.ndarray:
        y = x.astype(np.float32) @ w.astype(np.float32).T
        return y if b is None else (y + b.astype(np.float32)[None, :])

    clip_bounds: list[tuple[int, int]] = []
    _cur = 0
    for _hc in h_clips:
        _nxt = _cur + int(_hc.shape[0])
        clip_bounds.append((_cur, _nxt))
        _cur = _nxt
    h_all = np.concatenate(h_clips, axis=0)
    del h_clips

    def _run_ffn_all(h_in: np.ndarray, p: str, ff_tag: str, norm_k: str, ff_k: str) -> np.ndarray:
        gu_w = checked_f16(
            np.concatenate([weights[p + f"{ff_k}.gate_proj.weight"], weights[p + f"{ff_k}.up_proj.weight"]], axis=0),
            f"{ff_tag}_gu.w",
        ).astype(np.float32)
        gu_b = checked_f16(
            np.concatenate([weights[p + f"{ff_k}.gate_proj.bias"], weights[p + f"{ff_k}.up_proj.bias"]], axis=0),
            f"{ff_tag}_gu.b",
        ).astype(np.float32)
        dn_w = checked_f16(weights[p + f"{ff_k}.down_proj.weight"] * ff_down_weight_scale, f"{ff_tag}_dn.w").astype(
            np.float32
        )
        dn_b = checked_f16(weights[p + f"{ff_k}.down_proj.bias"] * ff_res_scale, f"{ff_tag}_dn.b").astype(np.float32)
        n_in = cohere_ane_rmsnorm(h_in, weights[p + norm_k], eps_f16=eps_f16, guarded=guarded)
        gu = checked_f16(_lin(n_in, gu_w, gu_b), f"{ff_tag}_gu").astype(np.float32)
        ug = checked_f16(gu[:, cfg.enc_ffn :] * inv_swiglu_gauge, f"{ff_tag}_ug").astype(np.float32)
        mid = checked_f16(silu_np(gu[:, : cfg.enc_ffn]) * ug, f"{ff_tag}_mid").astype(np.float32)
        return checked_f16(h_in.astype(np.float64) + _lin(mid, dn_w, dn_b), f"{ff_tag}_res").astype(np.float32)

    gauged_scales: dict[str, float] = {}
    raw_scales: dict[str, float] = {}
    max_macs: dict[str, float] = {}
    k_sz = cfg.conv_kernel

    for l_idx in range(l_lo, l_hi):
        p = f"encoder.layers.{l_idx}."
        h_all = _run_ffn_all(h_all, p, f"l{l_idx}_ff1", "norm_feed_forward1.weight", "feed_forward1")

        # 2. Self-Attention
        w_q = weights[p + "self_attn.linear_q.weight"]
        w_k = weights[p + "self_attn.linear_k.weight"]
        lift = qk_subnormal_lift_scale(w_q, w_k)
        qkv_w = checked_f16(
            np.concatenate([w_q * lift, w_k * lift, weights[p + "self_attn.linear_v.weight"]], axis=0),
            f"l{l_idx}_qkv.w",
        ).astype(np.float32)
        qn_w = weights[p + "self_attn.q_norm.weight"]
        kn_w = weights[p + "self_attn.k_norm.weight"]
        ao_w = checked_f16(weights[p + "self_attn.linear_out.weight"] * att_res_scale, f"l{l_idx}_ao.w").astype(
            np.float32
        )
        ao_b = checked_f16(weights[p + "self_attn.linear_out.bias"] * att_res_scale, f"l{l_idx}_ao.b").astype(
            np.float32
        )
        na_all = cohere_ane_rmsnorm(h_all, weights[p + "norm_self_att.weight"], eps_f16=eps_f16, guarded=guarded)
        qkv_all = checked_f16(_lin(na_all, qkv_w, None), "qkv").astype(np.float32)
        del na_all
        ctx_all = np.empty_like(h_all)
        for s, e in clip_bounds:
            t_len = e - s
            qkv_c = qkv_all[s:e]
            q = qkv_c[:, : cfg.enc_hidden].reshape(t_len, cfg.enc_heads, cfg.enc_head_dim).transpose(1, 0, 2)
            k = (
                qkv_c[:, cfg.enc_hidden : 2 * cfg.enc_hidden]
                .reshape(t_len, cfg.enc_heads, cfg.enc_head_dim)
                .transpose(1, 0, 2)
            )
            v = qkv_c[:, 2 * cfg.enc_hidden :].reshape(t_len, cfg.enc_heads, cfg.enc_head_dim).transpose(1, 0, 2)
            qh = _rope(cohere_ane_rmsnorm(q, qn_w, eps_f16=eps_f16, guarded=False), t_len)
            kh = _rope(cohere_ane_rmsnorm(k, kn_w, eps_f16=eps_f16, guarded=False), t_len)
            scores = (qh.astype(np.float64) * inv_sqrt_d) @ kh.astype(np.float64).transpose(0, 2, 1)
            scores -= np.max(scores, axis=-1, keepdims=True)
            exp_s = np.exp(scores)
            probs = exp_s / np.sum(exp_s, axis=-1, keepdims=True)
            ctx_all[s:e] = checked_f16(
                (probs @ v.astype(np.float64)).transpose(1, 0, 2).reshape(t_len, cfg.enc_hidden), "ctx"
            ).astype(np.float32)
        del qkv_all
        h_all = checked_f16(h_all.astype(np.float64) + _lin(ctx_all, ao_w, ao_b), "att_res").astype(np.float32)
        del ctx_all

        # 3. Conformer Conv + pw2 fp8_scale measurement
        pw1_w = checked_f16(
            weights[p + "conv.pointwise_conv1.weight"].reshape(2 * cfg.enc_hidden, cfg.enc_hidden), f"l{l_idx}_pw1.w"
        ).astype(np.float32)
        pw1_b = checked_f16(weights[p + "conv.pointwise_conv1.bias"], f"l{l_idx}_pw1.b").astype(np.float32)
        dw_w, dw_b = fold_depthwise_bn(
            weights[p + "conv.depthwise_conv.weight"],
            weights.get(p + "conv.depthwise_conv.bias"),
            weights[p + "conv.batch_norm.weight"],
            weights[p + "conv.batch_norm.bias"],
            weights[p + "conv.batch_norm.running_mean"],
            weights[p + "conv.batch_norm.running_var"],
        )
        dw_w64 = checked_f16(dw_w, f"l{l_idx}_dw.w").astype(np.float64)
        dw_b64 = checked_f16(dw_b, f"l{l_idx}_dw.b").astype(np.float64)
        pw2_f16 = checked_f16(
            weights[p + "conv.pointwise_conv2.weight"].reshape(cfg.enc_hidden, cfg.enc_hidden) * pw2_weight_scale,
            f"l{l_idx}_pw2.w",
        )
        pw2_w = pw2_f16.astype(np.float32)
        pw2_b = checked_f16(weights[p + "conv.pointwise_conv2.bias"] * conv_res_scale, f"l{l_idx}_pw2.b").astype(
            np.float32
        )
        nc_all = cohere_ane_rmsnorm(h_all, weights[p + "norm_conv.weight"], eps_f16=eps_f16, guarded=guarded)
        pw1_all = checked_f16(_lin(nc_all, pw1_w, pw1_b), "pw1").astype(np.float32)
        del nc_all
        glu_all = checked_f16(
            pw1_all[:, : cfg.enc_hidden].astype(np.float64) * sigmoid_np(pw1_all[:, cfg.enc_hidden :]), "glu"
        ).astype(np.float64)
        del pw1_all
        z_all = cohere_conv_dw_silu_gauged(glu_all, clip_bounds, dw_w64, dw_b64, k_sz, inv_pw2_gauge, f"l{l_idx}")
        del glu_all
        q_codes = cohere_q8_sym_codes(pw2_f16)
        peak_z = float(np.max(np.abs(z_all)))
        peak_mac = float(np.max(np.abs(z_all @ q_codes.T)))
        del q_codes
        h_all = checked_f16(h_all.astype(np.float64) + _lin(z_all, pw2_w, pw2_b), "conv_res").astype(np.float32)
        del z_all

        key = f"{l_idx}.conv.pointwise_conv2"
        gauged_scales[key] = peak_z
        raw_scales[key] = float(peak_z * float(PW2_DOWN_GAUGE))
        max_macs[f"l{l_idx}_pw2"] = peak_mac

        # 4. FFN2
        h_all = _run_ffn_all(h_all, p, f"l{l_idx}_ff2", "norm_feed_forward2.weight", "feed_forward2")

    return {
        "pw2_down_gauge": float(PW2_DOWN_GAUGE),
        "gauged_fp8_scales": gauged_scales,
        "raw_fp8_scales": raw_scales,
        "max_gauged_fp8_scale": max(gauged_scales.values(), default=0.0),
        "max_raw_fp8_scale": max(raw_scales.values(), default=0.0),
        "max_q8_int8_mac": max(max_macs.values(), default=0.0),
        "op_max_q8_int8_mac": max_macs,
    }


def quantize_matrix4_b64(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-block-64 symmetric Q4 quantization matching `src/asr/int8_gemv.cpp::quantize_matrix4_b64`.

    Returns `(q4_u8 [R, C/2], scale_f16 [R, C/64])` where each 64-weight block packs 32 bytes:
    low nibble of byte[j] = u4[j] (w[0..31] + 8), high nibble = u4[j+32] (w[32..63] + 8), q in [-7, +7].
    """
    raw_arr = np.asarray(w)
    if np.issubdtype(raw_arr.dtype, np.integer) or np.issubdtype(raw_arr.dtype, np.bool_):
        raise ValueError(
            f"Refusing to quantize integer/pre-quantized tensor (dtype={raw_arr.dtype}) to Matrix4; "
            "export directly from floating-point source weights"
        )
    arr = np.ascontiguousarray(raw_arr, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] % 64 != 0:
        raise ValueError(f"Matrix4 requires 2D [R, C] with C % 64 == 0, got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Matrix4 input contains non-finite values")
    rows, cols = arr.shape
    n_blocks = cols // 64
    g = arr.reshape(rows, n_blocks, 64)
    min_peak = np.float32(2.0**-100)
    peaks = np.max(np.abs(g), axis=2)
    raw_s = np.where(peaks >= min_peak, peaks / np.float32(7.0), np.float32(0.0)).astype(np.float32)
    if np.any(raw_s >= np.float32(65520.0)):
        raise ValueError("Matrix4 block scale overflows FP16")
    scales_f16 = raw_s.astype(np.float16)
    scales_eff = scales_f16.astype(np.float32)
    active = scales_eff > np.float32(0.0)
    inv = np.where(active, np.float32(1.0) / np.where(active, scales_eff, np.float32(1.0)), np.float32(0.0))
    q = np.clip(np.rint(g * inv[:, :, None]), -7.0, 7.0).astype(np.int16)
    q = np.where(active[:, :, None], q, np.int16(0))
    u4 = (q + np.int16(8)).astype(np.uint8)
    packed = (u4[:, :, :32] | (u4[:, :, 32:] << np.uint8(4))).reshape(rows, cols // 2)
    return np.ascontiguousarray(packed), np.ascontiguousarray(scales_f16)


def quantize_matrix8_i8(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-row symmetric INT8 quantization matching `src/asr/int8_gemv.cpp::quantize_vec` (vcvtnq_s32_f32)."""
    raw_arr = np.asarray(w)
    if np.issubdtype(raw_arr.dtype, np.integer) or np.issubdtype(raw_arr.dtype, np.bool_):
        raise ValueError(
            f"Refusing to quantize integer/pre-quantized tensor (dtype={raw_arr.dtype}) to Matrix8; "
            "export directly from floating-point source weights"
        )
    arr = np.ascontiguousarray(raw_arr, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] % 16 != 0:
        raise ValueError(f"Matrix8 requires 2D [R, C] with C % 16 == 0, got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Matrix8 input contains non-finite values")
    min_peak = np.float32(2.0**-100)
    peaks = np.max(np.abs(arr), axis=1)
    active = peaks >= min_peak
    scales = np.where(active, peaks / np.float32(127.0), np.float32(0.0)).astype(np.float32)
    inv = np.where(active, np.float32(127.0) / np.maximum(peaks, min_peak), np.float32(0.0)).astype(np.float32)
    q = np.clip(np.rint(arr * inv[:, None]), -127.0, 127.0).astype(np.int8)
    return np.ascontiguousarray(q), np.ascontiguousarray(scales)


def dequantize_matrix4_b64(q4_u8: np.ndarray, s4_f16: np.ndarray) -> np.ndarray:
    """Inverse of `quantize_matrix4_b64`: unpacks `[R, C/2] U8` + `[R, C/64] F16` into `[R, C] F32`."""
    rows, half_cols = q4_u8.shape
    n_blocks = s4_f16.shape[1]
    packed = q4_u8.reshape(rows, n_blocks, 32)
    lo = (packed & np.uint8(0x0F)).astype(np.int16) - np.int16(8)
    hi = (packed >> np.uint8(4)).astype(np.int16) - np.int16(8)
    q = np.concatenate([lo, hi], axis=2).astype(np.float32)
    return (q * s4_f16.astype(np.float32)[:, :, None]).reshape(rows, half_cols * 2)


def quantize_matrix1_b64(w: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Block-64 1-Bit SVID+FBI quantization matching `src/asr/w1_b64_gemv.cpp::quantize_matrix1_b64`.

    Approximates `W[r, 64b+j] ~= b1[r, b] + s1[r, b] * sign[r, 64b+j] * g1[64b+j]` where `sign in {-1, +1}`.
    Packs 32x64 tiles into T-MAC NEON `vqtbl1q_s8` byte layout `w1_u8 [ceil(R/32), (C/64)*256]`:
      - Inside tile `(rt, b)`, 4-col group `k4 in 0..15`, byte `lane in 0..15`:
        low nibble = 4-bit negative-sign bitmask for row `rt*32 + lane`,
        high nibble = 4-bit negative-sign bitmask for row `rt*32 + 16 + lane`.
    Returns `(w1_u8, s1_f16 [R, C/64], b1_f16 [R, C/64], g1_f16 [C])`.
    """
    raw_arr = np.asarray(w)
    if np.issubdtype(raw_arr.dtype, np.integer) or np.issubdtype(raw_arr.dtype, np.bool_):
        raise ValueError(
            f"Refusing to quantize integer/pre-quantized tensor (dtype={raw_arr.dtype}) to Matrix1; "
            "export directly from floating-point source weights"
        )
    arr = np.ascontiguousarray(raw_arr, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] <= 0 or arr.shape[1] <= 0 or arr.shape[1] % 64 != 0:
        raise ValueError(f"Matrix1 requires 2D [R, C] with R > 0 and C % 64 == 0, got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Matrix1 input contains non-finite values")
    rows, cols = arr.shape
    n_blocks = cols // 64
    wg = arr.reshape(rows, n_blocks, 64)
    b1_f16 = checked_f16(np.mean(wg, axis=2), "Matrix1.b1")
    b1 = b1_f16.astype(np.float32)[:, :, None]
    wc = wg - b1
    absw = np.abs(wc).reshape(rows, cols)
    if not bool(np.any(arr != 0.0)):
        g1_f16 = np.ones((cols,), dtype=np.float16)
        s1_f16 = np.zeros((rows, n_blocks), dtype=np.float16)
        n_tiles_z = (rows + 31) // 32
        return (
            np.zeros((n_tiles_z, n_blocks * 256), dtype=np.uint8),
            s1_f16,
            np.zeros((rows, n_blocks), dtype=np.float16),
            g1_f16,
        )
    absw_pos = absw + np.float32(1e-8)
    g1 = np.ones((cols,), dtype=np.float32)
    for _ in range(12):
        u = (absw_pos @ g1) / np.float32(max(float(np.dot(g1, g1)), 1e-12))
        u = np.maximum(u, np.float32(1e-8))
        g1 = (absw_pos.T @ u) / np.float32(max(float(np.dot(u, u)), 1e-12))
        g1 = np.maximum(g1, np.float32(1e-6))
    g_rms = float(np.sqrt(np.mean(g1.astype(np.float64) ** 2) + 1e-24))
    g1_f16 = checked_f16(np.clip(g1 / max(g_rms, 1e-6), 1e-4, 65504.0), "Matrix1.g1")
    gg = g1_f16.astype(np.float32).reshape(1, n_blocks, 64)
    den = np.sum(gg * gg, axis=2, keepdims=True) + np.float32(1e-12)
    sgn = np.where(wc >= np.float32(0.0), np.float32(1.0), np.float32(-1.0))
    s1_f16 = np.zeros((rows, n_blocks), dtype=np.float16)
    for _ in range(3):
        raw_s = np.maximum(np.sum((wg - b1) * sgn * gg, axis=2, keepdims=True) / den, np.float32(0.0))
        s1_f16 = checked_f16(raw_s[:, :, 0], "Matrix1.s1")
        s1 = s1_f16.astype(np.float32)[:, :, None]
        b1_f16 = checked_f16(np.mean(wg - s1 * sgn * gg, axis=2), "Matrix1.b1")
        b1 = b1_f16.astype(np.float32)[:, :, None]
        sgn = np.where(wg - b1 >= np.float32(0.0), np.float32(1.0), np.float32(-1.0))
    raw_s = np.maximum(np.sum((wg - b1) * sgn * gg, axis=2, keepdims=True) / den, np.float32(0.0))
    s1_f16 = checked_f16(raw_s[:, :, 0], "Matrix1.s1")

    n_tiles = (rows + 31) // 32
    pad_rows = n_tiles * 32
    neg_bits = (sgn.reshape(rows, cols) < np.float32(0.0)).astype(np.uint8)
    if pad_rows > rows:
        neg_pad = np.zeros((pad_rows, cols), dtype=np.uint8)
        neg_pad[:rows] = neg_bits
        neg_bits = neg_pad
    b6 = neg_bits.reshape(n_tiles, 2, 16, n_blocks, 16, 4)
    shifts = np.array([1, 2, 4, 8], dtype=np.uint8).reshape(1, 1, 1, 1, 1, 4)
    nibs = np.sum(b6 * shifts, axis=5, dtype=np.uint8)
    lo_nibs = np.transpose(nibs[:, 0], (0, 2, 3, 1))
    hi_nibs = np.transpose(nibs[:, 1], (0, 2, 3, 1))
    packed_w1 = np.ascontiguousarray((lo_nibs | (hi_nibs << np.uint8(4))).reshape(n_tiles, n_blocks * 256))
    return (
        packed_w1,
        np.ascontiguousarray(s1_f16),
        np.ascontiguousarray(b1_f16),
        np.ascontiguousarray(g1_f16),
    )


def dequantize_matrix1_b64(
    w1_u8: np.ndarray, s1_f16: np.ndarray, b1_f16: np.ndarray, g1_f16: np.ndarray
) -> np.ndarray:
    """Inverse of `quantize_matrix1_b64`: reconstructs `[R, C] F32` from `.w1/.s1/.b1/.g1`."""
    rows, n_blocks = s1_f16.shape
    cols = n_blocks * 64
    n_tiles = (rows + 31) // 32
    tiles = np.asarray(w1_u8, dtype=np.uint8).reshape(n_tiles, n_blocks, 16, 16)
    lo = tiles & np.uint8(0x0F)
    hi = tiles >> np.uint8(4)
    shifts = np.array([0, 1, 2, 3], dtype=np.uint8).reshape(1, 1, 1, 1, 4)
    lo_bits = ((lo[:, :, :, :, None] >> shifts) & np.uint8(1)).transpose(0, 3, 1, 2, 4)
    hi_bits = ((hi[:, :, :, :, None] >> shifts) & np.uint8(1)).transpose(0, 3, 1, 2, 4)
    neg_pad = np.concatenate([lo_bits, hi_bits], axis=1).reshape(n_tiles * 32, cols)[:rows]
    sgn = np.where(neg_pad == 0, np.float32(1.0), np.float32(-1.0)).reshape(rows, n_blocks, 64)
    gg = np.asarray(g1_f16, dtype=np.float32).reshape(1, n_blocks, 64)
    s1 = np.asarray(s1_f16, dtype=np.float32)[:, :, None]
    b1 = np.asarray(b1_f16, dtype=np.float32)[:, :, None]
    return (b1 + s1 * sgn * gg).reshape(rows, cols).astype(np.float32)



def checked_f16(values: np.ndarray, name: str) -> np.ndarray:
    with np.errstate(over="ignore"):
        narrowed = values.astype(np.float16)
    if narrowed.size > 0:
        u16 = narrowed.view(np.uint16)
        if int(np.max(u16 & np.uint16(0x7FFF))) >= 0x7C00:
            raise ValueError(f"{name}: non-finite after FP16 conversion")
    return narrowed


def cohere_ane_rmsnorm(
    x: np.ndarray,
    gamma: np.ndarray,
    *,
    eps_f16: float,
    guarded: bool,
    static_scale: float | None = None,
) -> np.ndarray:
    """Matches `mil_rmsnorm` in `build_stage_mil_program` (peak-guard OR static 2^-k pre-scale + lifted FP16 eps)."""
    x64 = np.asarray(x, dtype=np.float64)
    if not np.all(np.isfinite(x64)):
        raise ValueError("cohere_ane_rmsnorm received non-finite activations")
    if static_scale is not None:
        xs = x64 * float(static_scale)
    elif guarded:
        peak = np.max(np.abs(x64), axis=-1, keepdims=True)
        guard = np.maximum(peak * 0.25, 1.0)
        xs = x64 / guard
    else:
        xs = x64
    ms = np.mean(xs * xs, axis=-1, keepdims=True)
    inv = 1.0 / np.sqrt(ms + float(eps_f16))
    out = (xs * inv * checked_f16(gamma, "RMSNorm gamma")).astype(np.float32)
    if not np.all(np.isfinite(out)):
        raise ValueError("cohere_ane_rmsnorm produced non-finite output")
    return out


def silu_np(x: np.ndarray) -> np.ndarray:
    x32 = np.asarray(x, dtype=np.float32)
    return x32 / (np.float32(1.0) + np.exp(-np.clip(x32, np.float32(-60.0), np.float32(60.0))))


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    x32 = np.asarray(x, dtype=np.float32)
    return np.float32(1.0) / (np.float32(1.0) + np.exp(-np.clip(x32, np.float32(-60.0), np.float32(60.0))))


def cohere_q8_sym_codes(w_mat: np.ndarray) -> np.ndarray:
    """Computes symmetric per-row INT8 codes [-127, 127] matching CoreML `constexpr_blockwise_shift_scale`."""
    w_f16 = np.asarray(w_mat, dtype=np.float16)
    peaks = np.max(np.abs(w_f16), axis=1, keepdims=True)
    scales = ((peaks - (-peaks)).astype(np.float16) / np.float16(254.0)).astype(np.float16)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(
            scales > np.float16(0.0),
            np.clip(np.rint(w_f16 / scales), np.float16(-127.0), np.float16(127.0)),
            np.float16(0.0),
        ).astype(np.float32)


def cohere_conv_dw_silu_gauged(
    glu_all: np.ndarray,
    clip_bounds: Sequence[tuple[int, int]],
    dw_w64: np.ndarray,
    dw_b64: np.ndarray,
    k_sz: int,
    inv_pw2_gauge: np.float32,
    tag: str,
) -> np.ndarray:
    """L2-resident per-clip 1D depthwise conv followed by batched FP16 `silu(dw) * (1 / PW2_DOWN_GAUGE)`."""
    pad = k_sz // 2
    enc_hidden = int(glu_all.shape[1])
    dw_all = np.empty((glu_all.shape[0], enc_hidden), dtype=np.float32)
    for s, e in clip_bounds:
        t_len = e - s
        padded = np.pad(glu_all[s:e], ((pad, pad), (0, 0)), mode="constant")
        dw_out = np.broadcast_to(dw_b64[None, :], (t_len, enc_hidden)).copy()
        for tap in range(k_sz):
            dw_out += padded[tap : tap + t_len] * dw_w64[:, 0, tap][None, :]
        dw_all[s:e] = checked_f16(dw_out, f"{tag}_dw").astype(np.float32)
    return checked_f16(silu_np(dw_all) * inv_pw2_gauge, f"{tag}_z").astype(np.float32)


def rope_cos_sin_tables(t_max: int, head_dim: int, theta: float = 10000.0) -> tuple[np.ndarray, np.ndarray]:
    """Precomputed `[1, 1, half_dim, t_max]` FP16 RoPE `(cos, sin)` tables matching torch fp32 inv_freq."""
    if head_dim % 2 != 0:
        raise ValueError(f"head_dim must be even, got {head_dim}")
    half = head_dim // 2
    inv_freq = (1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / float(head_dim)))).astype(np.float32)
    positions = np.arange(t_max, dtype=np.float32)
    angles = (inv_freq[:, None] * positions[None, :]).astype(np.float32)  # [half, t_max]
    cos = np.cos(angles).astype(np.float16).reshape(1, 1, half, t_max)
    sin = np.sin(angles).astype(np.float16).reshape(1, 1, half, t_max)
    return cos, sin


def simulate_q8_per_channel(w: np.ndarray) -> np.ndarray:
    """Symmetric per-output-channel INT8 round-trip matching CoreML `linear_quantize_weights` FP16 arithmetic."""
    arr_f32 = np.asarray(w, dtype=np.float32).reshape(w.shape[0], -1)
    if not np.all(np.isfinite(arr_f32)):
        raise ValueError("simulate_q8_per_channel received non-finite weights")
    w_f16 = arr_f32.astype(np.float16)
    if not np.all(np.isfinite(w_f16)):
        raise ValueError("simulate_q8_per_channel weights overflowed FP16")
    peaks = np.max(np.abs(w_f16), axis=1, keepdims=True)
    span_f16 = (peaks - (-peaks)).astype(np.float16)
    if not np.all(np.isfinite(span_f16)):
        raise ValueError("simulate_q8_per_channel symmetric range (max - min) overflowed FP16")
    scales_f16 = (span_f16 / np.float16(254.0)).astype(np.float16)
    nonzero_rows = peaks > np.float16(0.0)
    if np.any(nonzero_rows & (scales_f16 == np.float16(0.0))):
        raise ValueError("simulate_q8_per_channel collapsed non-zero row scale to FP16 zero")
    with np.errstate(divide="ignore", invalid="ignore"):
        scaled_f16 = np.where(scales_f16 > np.float16(0.0), w_f16 / scales_f16, np.float16(0.0)).astype(np.float16)
    if not np.all(np.isfinite(scaled_f16)):
        raise ValueError("simulate_q8_per_channel w_f16 / s_f16 overflowed FP16")
    q_codes = np.clip(np.rint(scaled_f16), np.float16(-127.0), np.float16(127.0))
    return (q_codes * scales_f16).astype(np.float32)
