"""Exact M2 ANE fixed-point running-sum simulator, Q8 linear planner, and MIL activation numerics.

See docs/ane-hardware.md for hardware numerics, quantization constraints, and CoreML ANE notes.
"""

from __future__ import annotations

import math
from typing import Any

import mlx.core as mx
import numpy as np

from ane_weights.geometry import ane_q8_quantize_rows
from ane_weights.policy import (
    ANE_M2_ACC_LIMIT,
    ANE_M2_DENORM_EXP,
    ANE_M2_DROP_EXP_SUM,
    ANE_M2_LIMIT_TICKS,
    ANE_M2_TICK_SCALE,
    FP16_OVERFLOW_THRESHOLD,
    LN_PEAK_GUARD_FLOOR,
    LN_PEAK_GUARD_SCALE,
    Q8_OUTLIER_REL_L2,
    Q8_ROW_ENERGY_FLOOR,
)
from ane_weights.types import HEADS, KERNEL

# A product dropped by the Ea + Eb < -16 rule is below 2^-15, i.e. it can be off by up to 2 ticks from exact.
_ANE_M2_MAX_TICK_ERR = 2.0 / ANE_M2_TICK_SCALE


def _m2_fp16_exp_and_zero(arr_f16: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """IEEE FP16 unbiased exponent (denormals count as -14), zero mask, and finite mask."""
    bits = np.asarray(arr_f16, dtype=np.float16).view(np.uint16).astype(np.int32)
    exp_bits = (bits >> 10) & 0x1F
    is_zero = (bits & 0x7FFF) == 0
    is_finite = exp_bits < 31
    exp = np.maximum(exp_bits - 15, ANE_M2_DENORM_EXP)
    return exp, is_zero, is_finite


def _m2_round_ticks_np(val_f64: np.ndarray) -> np.ndarray:
    """Rounds exact values to multiples of 2^-16 (1/65536), ties away from zero, as int64 ticks."""
    s = np.asarray(val_f64, dtype=np.float64) * ANE_M2_TICK_SCALE
    mag = np.floor(np.abs(s) + 0.5)
    return np.where(s >= 0.0, mag, -mag).astype(np.int64)


def _m2_round_ticks_mx(val_mx: mx.array) -> mx.array:
    """MLX equivalent of `_m2_round_ticks_np`: rounds to 2^-16 ticks, ties away from zero."""
    s = val_mx * ANE_M2_TICK_SCALE
    mag = mx.floor(mx.abs(s) + 0.5)
    return mx.where(s >= 0.0, mag, -mag).astype(mx.int64)


def _m2_fp16_unpack_mx(arr_f16: np.ndarray) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Uploads an FP16 array to MLX and returns (fp16, unbiased_exp, zero_mask, fp32)."""
    xm = mx.array(arr_f16)
    xb = xm.view(mx.uint16).astype(mx.int32)
    xe = mx.maximum(((xb >> 10) & 0x1F) - 15, ANE_M2_DENORM_EXP)
    xz = (xb & 0x7FFF) == 0
    xf = xm.astype(mx.float32)
    return xm, xe, xz, xf


def round_f64_to_f16_ties_away(val_f64: np.ndarray) -> np.ndarray:
    """Rounds float64 values to IEEE FP16 with nearest-ties-away-from-zero."""
    arr = np.asarray(val_f64, dtype=np.float64)
    abs_arr = np.abs(arr)
    finite_in = np.isfinite(abs_arr)
    in_range = finite_in & (abs_arr < FP16_OVERFLOW_THRESHOLD)
    safe_abs = np.where(in_range, abs_arr, 0.0)
    f16_even = safe_abs.astype(np.float16)
    f16_f64 = f16_even.astype(np.float64)

    # Ties-to-even differs from ties-away-from-zero only when even rounding stepped down on an exact tie.
    check = in_range & (f16_f64 < abs_arr)
    if np.any(check):
        lo_f16 = f16_even[check]
        hi_f16 = np.nextafter(lo_f16, np.float16(np.inf))
        hi_f64 = np.where(np.isfinite(hi_f16), hi_f16.astype(np.float64), 65536.0)
        is_tie = (2.0 * abs_arr[check]) == (f16_f64[check] + hi_f64)
        f16_even = f16_even.copy()
        f16_even[check] = np.where(is_tie, hi_f16, lo_f16)

    mag_f16 = np.where(
        in_range,
        f16_even,
        np.where(np.isnan(arr), np.float16(np.nan), np.float16(np.inf)),
    )
    return np.where(np.signbit(arr), -mag_f16, mag_f16).astype(np.float16)


def m2_ane_dot_exact(
    x_f16: np.ndarray,
    w_f16: np.ndarray,
    bias_f16: np.ndarray | None = None,
) -> dict[str, Any]:
    """Exact M2 ANE running-sum simulator over the last axis (-1) in channel order.

    Rules:
      - fp16 x fp16 product dropped to 0 if Ea + Eb < -16 (denormals count as -14 and are kept),
        otherwise rounded to a multiple of 2^-16, ties away from zero.
      - Exact 32-bit signed fixed-point accumulator (LSB 2^-16), initialized with bias rounded to 2^-16.
      - Any running partial sum with |sum| >= 32768.0 (|ticks| >= 2^31) sticks permanently at +-Inf. This
        latch is the only source of an Inf output from finite operands.
      - Final finite sum is converted to FP16 using ties-away-from-zero rounding. FP16 spacing below 2^15 is
        16, so a sum in [32760, 32768) rounds to the finite FP16 value +-32768.0 (0x7800 / 0xf800), as
        replayed on M4 Max silicon: 32752 + 8 -> 0x7800, 32752 + 7.98828125 -> 0x77ff, 32752 + 16 -> 0x7c00.
      - A NaN or Inf operand acts as an infinity carrying its own sign bit: times a finite zero it is an
        ordinary 0 product, otherwise it is a signed-infinity product that ends finite accumulation.
        Infinities of one sign give that Inf; infinities of both signs (including an earlier latch) give +0.
        A non-finite bias is such a product in lane -1.
    """
    xf16 = np.asarray(x_f16, dtype=np.float16)
    wf16 = np.asarray(w_f16, dtype=np.float16)
    if xf16.ndim == 0 or wf16.ndim == 0 or xf16.shape[-1] == 0 or wf16.shape[-1] == 0:
        raise ValueError("m2_ane_dot_exact requires non-empty reduction axis (-1)")

    xe, xz, xfin = _m2_fp16_exp_and_zero(xf16)
    we, wz, wfin = _m2_fp16_exp_and_zero(wf16)
    k_dim = np.broadcast_shapes(xf16.shape, wf16.shape)[-1]

    both_fin = xfin & wfin
    inf_prod = ~both_fin & ~((xfin & xz) | (wfin & wz))
    inf_neg = np.signbit(xf16) ^ np.signbit(wf16)
    safe_x = np.where(xfin, xf16.astype(np.float64), 0.0)
    safe_w = np.where(wfin, wf16.astype(np.float64), 0.0)
    drop = ((xe + we) < ANE_M2_DROP_EXP_SUM) | xz | wz
    prod = np.where(drop | ~both_fin, 0.0, safe_x * safe_w)
    prod_ticks = _m2_round_ticks_np(prod)

    out_shape = np.broadcast_shapes(xf16.shape[:-1], wf16.shape[:-1])
    if bias_f16 is not None:
        bf16 = np.broadcast_to(np.asarray(bias_f16, dtype=np.float16), out_shape)
        bfin = np.isfinite(bf16)
        bias_neg = np.signbit(bf16)
        safe_b = np.where(bfin, bf16.astype(np.float64), 0.0)
        bias_ticks = _m2_round_ticks_np(safe_b)
    else:
        bfin = np.ones(out_shape, dtype=bool)
        bias_neg = np.zeros(out_shape, dtype=bool)
        bias_ticks = np.zeros(out_shape, dtype=np.int64)

    running = bias_ticks[..., None] + np.cumsum(prod_ticks, axis=-1)
    bias_abs = np.abs(bias_ticks)
    run_abs = np.abs(running)
    max_abs_ticks = np.maximum(bias_abs, np.max(run_abs, axis=-1))
    final_ticks = running[..., -1]

    # Lane index of the first signed-infinity product (-1 for the bias lane, K when there is none).
    inf_prod = np.broadcast_to(inf_prod, running.shape)
    inf_neg = np.broadcast_to(inf_neg, running.shape)
    any_inf_prod = np.any(inf_prod, axis=-1)
    first_inf = np.where(~bfin, -1, np.where(any_inf_prod, np.argmax(inf_prod, axis=-1), k_dim))

    # Lane index and sign of the first prefix sum (bias lane or k) with |sum| >= 32768.0; it only latches if
    # no signed-infinity product stopped the finite accumulation earlier.
    bias_hit = bias_abs >= ANE_M2_LIMIT_TICKS
    step_hits = run_abs >= ANE_M2_LIMIT_TICKS
    first_k = np.argmax(step_hits, axis=-1)
    first_val = np.take_along_axis(running, first_k[..., None], axis=-1)[..., 0]
    over_idx = np.where(bias_hit, -1, np.where(np.any(step_hits, axis=-1), first_k, k_dim))
    latched = (over_idx < k_dim) & (over_idx < first_inf)
    latch_neg = np.where(bias_hit, bias_ticks, first_val) < 0

    any_nonfin_in = (~bfin) | any_inf_prod
    pos_inf = np.any(inf_prod & ~inf_neg, axis=-1) | (~bfin & ~bias_neg) | (latched & ~latch_neg)
    neg_inf = np.any(inf_prod & inf_neg, axis=-1) | (~bfin & bias_neg) | (latched & latch_neg)

    final_f16 = round_f64_to_f16_ties_away(final_ticks.astype(np.float64) / ANE_M2_TICK_SCALE)
    out_f16 = np.where(
        pos_inf & neg_inf,
        np.float16(0.0),
        np.where(pos_inf, np.float16(np.inf), np.where(neg_inf, np.float16(-np.inf), final_f16)),
    ).astype(np.float16)

    return {
        "out": out_f16,
        "max_abs_running_sum": float(np.max(max_abs_ticks, initial=0)) / ANE_M2_TICK_SCALE,
        "max_abs_final_sum": float(np.max(np.abs(final_ticks), initial=0)) / ANE_M2_TICK_SCALE,
        "sticky_inf_count": int(np.sum(latched)),
        "nonfinite_input_count": int(np.sum(any_nonfin_in)),
    }


def _m2_chunk_stats_mx(
    xe_b: mx.array,
    we_b: mx.array,
    xz_b: mx.array,
    wz_b: mx.array,
    xf_b: mx.array,
    wf_b: mx.array,
    bt_b: mx.array | None = None,
) -> tuple[mx.array, mx.array]:
    """Computes M2 exact peak running-sum ticks and sticky-latch count for one broadcast-compatible block."""
    drop = ((xe_b + we_b) < ANE_M2_DROP_EXP_SUM) | xz_b | wz_b
    ticks = _m2_round_ticks_mx(mx.where(drop, 0.0, xf_b * wf_b))
    if bt_b is not None:
        cs = bt_b[..., None] + mx.cumsum(ticks, axis=-1)
        peak_ticks = mx.maximum(mx.abs(bt_b), mx.max(mx.abs(cs), axis=-1))
    else:
        cs = mx.cumsum(ticks, axis=-1)
        peak_ticks = mx.max(mx.abs(cs), axis=-1)
    return mx.max(peak_ticks), mx.sum(peak_ticks >= ANE_M2_LIMIT_TICKS)


def _m2_dot_pairs_mx(
    xm: mx.array,
    xe: mx.array,
    we: mx.array,
    xz: mx.array,
    wz: mx.array,
    xf: mx.array,
    wf: mx.array,
    ts_np: np.ndarray,
    ms_np: np.ndarray,
    bt_mx: mx.array | None = None,
) -> tuple[float, int]:
    """Exact M2 running-sum max-abs and sticky-inf count for indexed (ts, ms) pairs on MLX GPU."""
    n = len(ts_np)
    if n == 0:
        return 0.0, 0
    k_dim = int(xm.shape[1])
    batch = max(1, min(n, (32 << 20) // max(k_dim * 8, 1)))
    max_ticks = mx.array(0, dtype=mx.int64)
    inf_cnt = mx.array(0, dtype=mx.int64)
    for i0 in range(0, n, batch):
        i1 = min(i0 + batch, n)
        ts_m = mx.array(ts_np[i0:i1], dtype=mx.int32)
        ms_m = mx.array(ms_np[i0:i1], dtype=mx.int32)
        bt = bt_mx[ms_m] if bt_mx is not None else None
        pk, inf_b = _m2_chunk_stats_mx(xe[ts_m], we[ms_m], xz[ts_m], wz[ms_m], xf[ts_m], wf[ms_m], bt)
        max_ticks = mx.maximum(max_ticks, pk)
        inf_cnt = inf_cnt + inf_b
    mx.eval(max_ticks, inf_cnt)
    return float(int(max_ticks)) / ANE_M2_TICK_SCALE, int(inf_cnt)


def _m2_scan_tiled_mx(
    xe: mx.array,
    we: mx.array,
    xz: mx.array,
    wz: mx.array,
    xf: mx.array,
    wf: mx.array,
    bt_mx: mx.array | None = None,
    t_block: int = 32,
    m_block: int = 256,
) -> tuple[float, int]:
    """Full coalesced tiled M2 running-sum scan on MLX GPU when many candidates exceed bound."""
    t_len, _ = xf.shape
    m_len = wf.shape[0]
    max_ticks = mx.array(0, dtype=mx.int64)
    inf_cnt = mx.array(0, dtype=mx.int64)
    for t0 in range(0, t_len, t_block):
        t1 = min(t0 + t_block, t_len)
        xe_t = xe[t0:t1, None, :]
        xz_t = xz[t0:t1, None, :]
        xf_t = xf[t0:t1, None, :]
        for m0 in range(0, m_len, m_block):
            m1 = min(m0 + m_block, m_len)
            bt = bt_mx[None, m0:m1] if bt_mx is not None else None
            pk, inf_b = _m2_chunk_stats_mx(
                xe_t,
                we[None, m0:m1, :],
                xz_t,
                wz[None, m0:m1, :],
                xf_t,
                wf[None, m0:m1, :],
                bt,
            )
            max_ticks = mx.maximum(max_ticks, pk)
            inf_cnt = inf_cnt + inf_b
    mx.eval(max_ticks, inf_cnt)
    return float(int(max_ticks)) / ANE_M2_TICK_SCALE, int(inf_cnt)


def _blocked_running_bound_mx(
    xf: mx.array,
    wf: mx.array,
    bt_mx: mx.array | None = None,
    block_k: int = 128,
) -> np.ndarray:
    """Computes a strict per-element upper bound on M2 running prefix max via blocked FP32 matmuls.

    Each accumulated tick value differs from the exact product by at most 2 ticks (half a tick of rounding
    for kept products, the whole sub-2^-15 product for dropped ones); 1e-4 * sum|x||w| covers FP32 matmul error.
    """
    t_len, k_dim = xf.shape
    m_len = wf.shape[0]
    axf = mx.abs(xf)
    awf = mx.abs(wf)
    acc = (
        (bt_mx.astype(mx.float32)[None, :] / ANE_M2_TICK_SCALE)
        if bt_mx is not None
        else mx.zeros((1, m_len), dtype=mx.float32)
    )
    err_acc = mx.full((t_len, m_len), _ANE_M2_MAX_TICK_ERR, dtype=mx.float32)
    u_max = mx.abs(acc) + err_acc
    for k0 in range(0, k_dim, block_k):
        k1 = min(k0 + block_k, k_dim)
        ck = float(k1 - k0)
        db = mx.matmul(xf[:, k0:k1], wf[:, k0:k1].T)
        lb = mx.matmul(axf[:, k0:k1], awf[:, k0:k1].T)
        eb = ck * _ANE_M2_MAX_TICK_ERR + 1e-4 * lb
        u_b = mx.abs(acc) + err_acc + lb + eb
        u_max = mx.maximum(u_max, u_b)
        acc = acc + db
        err_acc = err_acc + eb
    mx.eval(u_max)
    return np.array(u_max, dtype=np.float64)


def _prep_mx_weight(w_f16: np.ndarray) -> dict[str, mx.array]:
    """Pre-uploads an FP16 weight matrix and its extracted exponent/zero masks to MLX."""
    wm, we, wz, wf = _m2_fp16_unpack_mx(w_f16)
    mx.eval(wm, we, wz, wf)
    return {"wm": wm, "we": we, "wz": wz, "wf": wf}


def m2_audit_matmul_candidates(
    x_f16: np.ndarray,
    w_f16: np.ndarray,
    bias_f16: np.ndarray | None = None,
    w_pre: dict[str, mx.array] | None = None,
) -> dict[str, Any]:
    """Exact M2 running-sum audit for x_f16 [T, K] @ w_f16 [M, K]^T + bias [M] via blocked branch-and-bound."""
    x_arr = np.asarray(x_f16, dtype=np.float16)
    w_arr = np.asarray(w_f16, dtype=np.float16)
    if x_arr.ndim != 2 or w_arr.ndim != 2:
        raise ValueError(f"Expected 2D matrices, got {x_arr.shape} and {w_arr.shape}")
    if x_arr.shape[1] != w_arr.shape[1] or x_arr.shape[1] == 0:
        raise ValueError(f"Incompatible or empty reduction dimension: {x_arr.shape} vs {w_arr.shape}")
    t_len, k_dim = x_arr.shape
    m_len = w_arr.shape[0]
    b_arr = None if bias_f16 is None else np.asarray(bias_f16, dtype=np.float16)
    if b_arr is not None and b_arr.shape != (m_len,):
        raise ValueError(f"Expected bias shape {(m_len,)}, got {b_arr.shape}")
    bias_nonfin = b_arr is not None and not np.all(np.isfinite(b_arr))
    if not np.all(np.isfinite(x_arr)) or not np.all(np.isfinite(w_arr)) or bias_nonfin:
        return {
            "max_abs_running_sum": float("inf"),
            "max_blocked_upper_bound": float("inf"),
            "sticky_inf_count": int(t_len * m_len),
            "elements_total": int(t_len * m_len),
            "candidates_checked": 0,
        }

    xm, xe, xz, xf = _m2_fp16_unpack_mx(x_arr)

    if w_pre is None:
        w_pre = _prep_mx_weight(w_arr)
    we = w_pre["we"]
    wz = w_pre["wz"]
    wf = w_pre["wf"]

    bt_mx = _m2_round_ticks_mx(mx.array(b_arr).astype(mx.float32)) if b_arr is not None else None

    block_k = max(64, (k_dim + 15) // 16)
    u = _blocked_running_bound_mx(xf, wf, bt_mx=bt_mx, block_k=block_k)
    u_max_val = float(np.max(u))

    flat_u = u.ravel()
    hazard_idx = np.flatnonzero(flat_u >= ANE_M2_ACC_LIMIT)

    # If > 20% of entries can reach the sticky latch, run one full coalesced tiled GPU pass.
    if len(hazard_idx) > max(8192, (t_len * m_len) // 5):
        best_run, inf_count = _m2_scan_tiled_mx(xe, we, xz, wz, xf, wf, bt_mx=bt_mx)
        return {
            "max_abs_running_sum": best_run,
            "max_blocked_upper_bound": u_max_val,
            "sticky_inf_count": inf_count,
            "elements_total": int(t_len * m_len),
            "candidates_checked": int(t_len * m_len),
        }

    best_run = 0.0
    inf_count = 0
    checked = 0
    if len(hazard_idx) > 0:
        r_h, c_h = _m2_dot_pairs_mx(xm, xe, we, xz, wz, xf, wf, hazard_idx // m_len, hazard_idx % m_len, bt_mx)
        best_run = max(best_run, r_h)
        inf_count += c_h
        checked += int(len(hazard_idx))

    rem_idx = np.flatnonzero(flat_u < ANE_M2_ACC_LIMIT)
    if len(rem_idx) > 0:
        rem_u = flat_u[rem_idx]
        top_k = min(512, len(rem_u))
        if len(rem_u) > top_k:
            part = np.argpartition(rem_u, -top_k)[-top_k:]
            cand = rem_idx[part]
        else:
            part = np.arange(len(rem_idx))
            cand = rem_idx
        r_t, _ = _m2_dot_pairs_mx(xm, xe, we, xz, wz, xf, wf, cand // m_len, cand % m_len, bt_mx)
        best_run = max(best_run, r_t)
        checked += int(len(cand))

        if len(rem_u) > top_k:
            cand_set = np.ones(len(rem_idx), dtype=bool)
            cand_set[part] = False
            rest_mask = cand_set & (rem_u > best_run)
            rest_idx = rem_idx[rest_mask]
            if len(rest_idx) > max(16384, (t_len * m_len) // 5):
                r_all, c_all = _m2_scan_tiled_mx(xe, we, xz, wz, xf, wf, bt_mx=bt_mx)
                best_run = max(best_run, r_all)
                inf_count = max(inf_count, c_all)
                checked = int(t_len * m_len)
            elif len(rest_idx) > 0:
                rest_u = rem_u[rest_mask]
                order = np.argsort(rest_u)[::-1]
                rest_idx = rest_idx[order]
                rest_u = rest_u[order]
                pos = 0
                batch_sz = 4096
                while pos < len(rest_u) and rest_u[pos] > best_run:
                    end = min(pos + batch_sz, len(rest_u))
                    sub = rest_idx[pos:end]
                    r_b, _ = _m2_dot_pairs_mx(xm, xe, we, xz, wz, xf, wf, sub // m_len, sub % m_len, bt_mx)
                    best_run = max(best_run, r_b)
                    checked += int(len(sub))
                    pos = end

    return {
        "max_abs_running_sum": float(best_run),
        "max_blocked_upper_bound": u_max_val,
        "sticky_inf_count": int(inf_count),
        "elements_total": int(t_len * m_len),
        "candidates_checked": int(checked),
    }


def parakeet_ane_q8_plan(
    w_f32: np.ndarray,
    mul_scale: float = 1.0,
    force_fp16: bool = False,
) -> dict[str, Any]:
    """Vectorized replica of MilBlob::add_linear in parakeet_ane.cpp (q8 + 4% row rel-L2 promotion)."""
    w_arr = np.asarray(w_f32, dtype=np.float32)
    if w_arr.ndim == 0:
        raise ValueError("parakeet_ane_q8_plan requires at least a 1D weight array")
    mat = w_arr.reshape(w_arr.shape[0], -1)
    w_fp16 = (mat * np.float32(mul_scale)).astype(np.float16)
    if force_fp16:
        return {
            "quantized": False,
            "promoted_to_fp16": False,
            "forced_fp16": True,
            "w_fp16": w_fp16,
            "w_pre": _prep_mx_weight(w_fp16),
        }

    q, scales, row_sq, err_sq = ane_q8_quantize_rows(mat, mul_scale)
    promoted = bool(
        np.any((row_sq > Q8_ROW_ENERGY_FLOOR) & (err_sq > (Q8_OUTLIER_REL_L2 * Q8_OUTLIER_REL_L2) * row_sq))
    )
    out: dict[str, Any] = {
        "quantized": not promoted,
        "promoted_to_fp16": promoted,
        "forced_fp16": False,
        "w_fp16": w_fp16,
        "w_pre": _prep_mx_weight(w_fp16),
    }
    if not promoted:
        q_fp16 = q.astype(np.float16)
        out["q_fp16"] = q_fp16
        out["scales"] = scales
        out["q_pre"] = _prep_mx_weight(q_fp16)
    return out


def _audit_layer_norm_m2(x_f16: np.ndarray) -> dict[str, Any]:
    """Audits LayerNorm sum(x^2), sum((x-mu)^2), sum(x), and peak-normalized sum(x_norm^2) under M2 rules."""
    xf = x_f16.astype(np.float32)
    rms = np.sqrt(np.mean(xf * xf, axis=-1))
    peak = np.max(np.abs(xf), axis=-1)
    # Smallest centered variance over the frames that are finite (+inf when none is): what the fixed LayerNorm
    # epsilon competes with, and the `layer_min_var` input of the residual gauge.
    var = np.var(x_f16.astype(np.float64), axis=-1)
    min_var = float(np.min(var, where=np.isfinite(var), initial=math.inf))

    sim_x = m2_ane_dot_exact(x_f16, np.ones_like(x_f16))
    sim_x2 = m2_ane_dot_exact(x_f16, x_f16)
    mu = (sim_x["out"].astype(np.float32) / float(x_f16.shape[-1])).astype(np.float16)
    dx = (x_f16.astype(np.float32) - mu[..., None]).astype(np.float16)
    sim_dx2 = m2_ane_dot_exact(dx, dx)

    safe_peak = np.maximum(peak, LN_PEAK_GUARD_FLOOR).astype(np.float16)
    x_norm_in = (x_f16.astype(np.float32) / safe_peak[..., None].astype(np.float32)).astype(np.float16)
    sim_norm_x2 = m2_ane_dot_exact(x_norm_in, x_norm_in)

    safe_peak_q = np.maximum(
        (peak.astype(np.float16) * np.float16(LN_PEAK_GUARD_SCALE)).astype(np.float16),
        np.float16(LN_PEAK_GUARD_FLOOR),
    )
    x_norm_q_in = (x_f16.astype(np.float32) / safe_peak_q[..., None].astype(np.float32)).astype(np.float16)
    sim_norm_q_x2 = m2_ane_dot_exact(x_norm_q_in, x_norm_q_in)

    return {
        "max_abs_x": float(np.max(peak)),
        "max_rms": float(np.max(rms)),
        "min_var": min_var,
        "raw_sum_x_max_abs_running": sim_x["max_abs_running_sum"],
        "raw_sum_x2_max_abs_running": sim_x2["max_abs_running_sum"],
        "raw_sum_x2_sticky_inf_frames": sim_x2["sticky_inf_count"],
        "raw_sum_dx2_max_abs_running": sim_dx2["max_abs_running_sum"],
        "raw_sum_dx2_sticky_inf_frames": sim_dx2["sticky_inf_count"],
        "peak_norm_sum_x2_max_abs_running": sim_norm_x2["max_abs_running_sum"],
        "peak_norm_sum_x2_sticky_inf_frames": sim_norm_x2["sticky_inf_count"],
        "peak_norm_025_sum_x2_max_abs_running": sim_norm_q_x2["max_abs_running_sum"],
        "peak_norm_025_sum_x2_sticky_inf_frames": sim_norm_q_x2["sticky_inf_count"],
        "total_frames": int(np.prod(x_f16.shape[:-1])) if x_f16.ndim > 1 else 1,
    }


def _audit_dw_conv_m2(g_f16: np.ndarray, dw_w_f16: np.ndarray, dw_b_f16: np.ndarray) -> dict[str, Any]:
    """Exact M2 running-sum simulator for 1D depthwise conv (kernel=9, padding=4, groups=1024)."""
    t_len, c_dim = g_f16.shape
    pad = (KERNEL - 1) // 2
    g_pad = np.pad(g_f16, ((pad, pad), (0, 0)), mode="constant", constant_values=np.float16(0.0))
    windows = np.stack([g_pad[k : k + t_len, :] for k in range(KERNEL)], axis=-1)
    w_ck = dw_w_f16[:, :, 0]
    sim = m2_ane_dot_exact(windows, w_ck[None, :, :], bias_f16=dw_b_f16[None, :])
    return {
        "max_abs_running_sum": sim["max_abs_running_sum"],
        "max_abs_final_sum": sim["max_abs_final_sum"],
        "sticky_inf_count": sim["sticky_inf_count"],
        "elements_total": int(t_len * c_dim),
        "dw_w_max_abs": float(np.max(np.abs(dw_w_f16.astype(np.float32)))),
        "dw_b_max_abs": float(np.max(np.abs(dw_b_f16.astype(np.float32)))),
    }


def _audit_mha_matmuls_m2(
    q_u: np.ndarray,
    q_v: np.ndarray,
    k: np.ndarray,
    pos_proj: np.ndarray,
    probs: np.ndarray,
    v: np.ndarray,
) -> dict[str, dict[str, Any]]:
    """Audits Q@K^T, Q@P^T, and probs@V across all 8 heads under exact M2 running-sum rules."""
    v_t = np.transpose(v, (0, 2, 1))
    res: dict[str, dict[str, Any]] = {}
    for name, a_heads, b_heads in (
        ("qk_matmul", q_u, k),
        ("qp_matmul", q_v, pos_proj),
        ("pv_matmul", probs, v_t),
    ):
        max_run = 0.0
        sticky = 0
        total = 0
        for h in range(HEADS):
            r = m2_audit_matmul_candidates(a_heads[h], b_heads[h])
            max_run = max(max_run, r["max_abs_running_sum"])
            sticky += r["sticky_inf_count"]
            total += r["elements_total"]
        res[name] = {
            "max_abs_running_sum": max_run,
            "sticky_inf_count": sticky,
            "elements_total": total,
        }
    return res


def _audit_linear_op(
    x_f16: np.ndarray,
    plan: dict[str, Any],
    bias_f16: np.ndarray | None = None,
) -> dict[str, Any]:
    """Audits one conv1x1 in both FP16 weights and ANE Q8 (pre-scale int8 MAC + post-FP16 scale)."""
    fp16_res = m2_audit_matmul_candidates(x_f16, plan["w_fp16"], bias_f16=bias_f16, w_pre=plan["w_pre"])
    out: dict[str, Any] = {
        "fp16": fp16_res,
        "q8_promoted_to_fp16": bool(plan["promoted_to_fp16"]),
        "q8_forced_fp16": bool(plan.get("forced_fp16", False)),
    }
    if plan["quantized"]:
        q8_pre = m2_audit_matmul_candidates(x_f16, plan["q_fp16"], bias_f16=None, w_pre=plan["q_pre"])
        out["q8_prescale"] = q8_pre
    else:
        out["q8_prescale"] = fp16_res
    return out


def accurate_sigmoid_np(x: np.ndarray) -> np.ndarray:
    """Matches MilFunc::accurate_sigmoid: 0.5 * tanh(0.5 * x) + 0.5 in FP16."""
    xf = np.asarray(x, dtype=np.float16).astype(np.float32)
    half_x = (0.5 * xf).astype(np.float16).astype(np.float32)
    th = np.tanh(half_x).astype(np.float16).astype(np.float32)
    return ((0.5 * th).astype(np.float16).astype(np.float32) + 0.5).astype(np.float16)


def accurate_silu_np(x: np.ndarray) -> np.ndarray:
    """Matches MilFunc::accurate_silu: x * accurate_sigmoid(x) in FP16."""
    xf = np.asarray(x, dtype=np.float16).astype(np.float32)
    return (xf * accurate_sigmoid_np(x).astype(np.float32)).astype(np.float16)


__all__ = [
    "_audit_dw_conv_m2",
    "_audit_layer_norm_m2",
    "_audit_linear_op",
    "_audit_mha_matmuls_m2",
    "_m2_fp16_exp_and_zero",
    "_m2_round_ticks_np",
    "_prep_mx_weight",
    "accurate_sigmoid_np",
    "accurate_silu_np",
    "m2_ane_dot_exact",
    "m2_audit_matmul_candidates",
    "parakeet_ane_q8_plan",
    "round_f64_to_f16_ties_away",
]
