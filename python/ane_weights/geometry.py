"""Spectral statistics, effective rank, Cauchy-Schwarz bounds, and INT8 quantization geometry."""

from __future__ import annotations

import math
from typing import Any

import mlx.core as mx
import numpy as np

from ane_weights.policy import (
    FP16_MAX,
    FP16_MIN_NORMAL,
    FP16_MIN_SUBNORMAL,
    Q8_FP16_SCALE_FLOOR,
    Q8_INT8_MAX,
    Q8_ROW_ENERGY_FLOOR,
    conformer_bn_scale,
    discover_encoder_layer_indices,
    encoder_layer_prefix,
    is_fastconformer_linear_weight,
)
from ane_weights.types import BLANK_ID, OUTPUTS, VOCAB


def htsr_power_law_alpha(singular_values: np.ndarray) -> float:
    """Clauset-Shalizi-Newman KS-optimal Hill estimator for HT-SR eigenvalue tail alpha (lambda = sigma^2)."""
    sv = np.asarray(singular_values, dtype=np.float64)
    if len(sv) == 0 or not np.all(np.isfinite(sv)):
        return float("nan")
    lam = np.sort(sv**2)[::-1]
    lam = lam[lam > 1e-12 * max(float(lam[0]), 1e-30)]
    n = len(lam)
    if n < 20:
        return float("nan")
    log_lam = np.log(lam)
    cumsum_log = np.cumsum(log_lam)
    best_ks = float("inf")
    best_alpha = float("nan")
    k_candidates = np.unique(np.linspace(15, n - 1, min(64, n - 15), dtype=int))
    for k in k_candidates:
        x_min_log = log_lam[k]
        tail_n = k + 1
        denom = float(cumsum_log[k] - tail_n * x_min_log)
        if denom <= 1e-12:
            continue
        alpha = 1.0 + tail_n / denom
        if alpha <= 1.0 or not math.isfinite(alpha):
            continue
        tail_sorted_log = log_lam[:tail_n][::-1]
        ecdf = np.arange(1, tail_n + 1, dtype=np.float64) / tail_n
        pcdf = 1.0 - np.exp(-(alpha - 1.0) * (tail_sorted_log - x_min_log))
        ks = float(np.max(np.abs(ecdf - pcdf)))
        if ks < best_ks:
            best_ks = ks
            best_alpha = alpha
    return float(best_alpha)


def effective_rank(sv: np.ndarray) -> float:
    """Roy & Vetterli effective rank exp(H(p)) over singular values."""
    p = sv.astype(np.float64) ** 2
    s = float(np.sum(p))
    if s <= 1e-30:
        return 0.0
    p = p / s
    p = p[p > 1e-30]
    return float(math.exp(-float(np.sum(p * np.log(p)))))


def spectral_stats(w: np.ndarray) -> dict[str, Any]:
    """Computes sigma_max, sigma_min, Frobenius norm, stable rank, and HT-SR alpha for a matrix."""
    mat = w.reshape(w.shape[0], -1).astype(np.float32, copy=False)
    s = np.linalg.svd(mat, compute_uv=False).astype(np.float64)
    sigma_max = float(s[0])
    sigma_min = float(s[-1])
    frob_sq = float(np.sum(s**2))
    stable_rank = frob_sq / (sigma_max**2) if sigma_max > 0 else 0.0
    alpha = htsr_power_law_alpha(s)
    return {
        "shape": list(mat.shape),
        "sigma_max": sigma_max,
        "sigma_min": sigma_min,
        "cond": sigma_max / max(sigma_min, 1e-12),
        "frobenius": math.sqrt(frob_sq),
        "stable_rank": stable_rank,
        "htsr_alpha": alpha,
    }


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two arrays flattened to 1D vectors."""
    af = a.ravel().astype(np.float64)
    bf = b.ravel().astype(np.float64)
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    return float(np.dot(af, bf) / denom) if denom > 0 else 0.0


def _pre_ln_bounds_pair(
    w: np.ndarray,
    ln_gamma: np.ndarray,
    ln_beta: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Computes exact and prompt-form per-row worst-case Cauchy-Schwarz output bounds through pre-LayerNorm."""
    mat = np.asarray(w, dtype=np.float64)
    mat = mat.reshape(mat.shape[0], -1)
    g = np.asarray(ln_gamma, dtype=np.float64)
    b = np.asarray(ln_beta, dtype=np.float64)
    d = mat.shape[1]
    u = mat * g[None, :]
    s1 = np.sum(u, axis=1)
    s2 = np.sum(u * u, axis=1)
    mean_term = np.abs(mat @ b)
    centered_sq = np.maximum(0.0, d * s2 - s1 * s1)
    prompt_form_sq = np.maximum(0.0, d * s2 - (s1 * s1) / max(d, 1))
    return mean_term + np.sqrt(centered_sq), mean_term + np.sqrt(prompt_form_sq)


def pre_ln_row_bounds(w: np.ndarray, ln_gamma: np.ndarray, ln_beta: np.ndarray) -> np.ndarray:
    """Exact per-row worst-case Cauchy-Schwarz output bound over R^d through upstream LayerNorm."""
    b_exact, _ = _pre_ln_bounds_pair(w, ln_gamma, ln_beta)
    return b_exact


def pre_ln_analytical_bound(w: np.ndarray, ln_gamma: np.ndarray, ln_beta: np.ndarray) -> dict[str, Any]:
    """Closed-form worst-case Cauchy-Schwarz output bound over all R^d through pre-LayerNorm.

    For z = (x - mean) / sqrt(var + eps), sum(z) = 0 and ||z||_2^2 <= d.
    With u_i = W_{j,i} * gamma_i:
      max |w_j^T h| = |w_j^T beta| + sqrt(d * sum(u_i^2) - (sum u_i)^2).
    """
    b_exact, b_loose = _pre_ln_bounds_pair(w, ln_gamma, ln_beta)
    return {
        "max_bound": float(np.max(b_exact)),
        "p99_bound": float(np.percentile(b_exact, 99)),
        "median_bound": float(np.median(b_exact)),
        "max_bound_prompt_form": float(np.max(b_loose)),
        "fp16_headroom_ratio": float(FP16_MAX / max(float(np.max(b_exact)), 1e-12)),
        "exceeds_fp16": bool(np.max(b_exact) >= FP16_MAX),
    }


def _sym_int8_quant_blocks(blocks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-last-axis INT8 quantization to [-127, 127], bit-exact with simd::quantize_vec.

    The C++ kernel multiplies by the FP32 reciprocal ``127 / peak`` and rounds to nearest-even; dividing by
    ``peak / 127`` instead rounds differently on a few elements per million.
    """
    blocks32 = np.asarray(blocks, dtype=np.float32)
    peak = np.max(np.abs(blocks32), axis=-1, keepdims=True)
    live = peak > 0.0
    qmax = np.float32(Q8_INT8_MAX)
    inv = np.divide(qmax, peak, out=np.zeros_like(peak), where=live)
    q = np.clip(np.rint(blocks32 * inv), -Q8_INT8_MAX, Q8_INT8_MAX).astype(np.int8)
    return q, peak / qmax


def _sym_int8_error_metrics(mat: np.ndarray, q_unpad: np.ndarray, deq: np.ndarray) -> tuple[float, float]:
    """Computes (dead_zone_pct, rel_l2) for a quantized matrix and its dequantized counterpart."""
    norm = float(np.linalg.norm(mat))
    rel_l2 = float(np.linalg.norm(mat - deq) / norm) if norm > 0 else 0.0
    dead_pct = float(np.mean(q_unpad == 0) * 100.0) if mat.size else 0.0
    return dead_pct, rel_l2


def ane_q8_quantize_rows(
    w: np.ndarray, mul_scale: float = 1.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Bit-exact replica of the per-row INT8 quantizer in MilBlob::add_linear (parakeet_ane.cpp).

    Returns (q int8 [rows, cols], scale fp16 [rows], row_sq float64 [rows], err_sq float64 [rows]) for the
    effective weights ``w * mul_scale``. The scale is floored at the smallest normal FP16 and rounded to FP16
    before quantizing, exactly as the blob writer does; add_linear promotes the whole matrix to FP16 when any
    row has ``row_sq > 1e-12 and err_sq > 0.04**2 * row_sq``.
    """
    mat = np.asarray(w, dtype=np.float32)
    mat = mat.reshape(mat.shape[0], -1)
    mul = np.float32(mul_scale)
    peaks = np.max(np.abs(mat), axis=1) if mat.shape[1] else np.zeros(mat.shape[0], dtype=np.float32)
    scales = np.maximum(
        peaks * np.abs(mul) / np.float32(Q8_INT8_MAX),
        np.float32(Q8_FP16_SCALE_FLOOR),
    ).astype(np.float16)
    scales32 = scales.astype(np.float32)
    inv = mul / scales32
    q = np.clip(np.rint(mat * inv[:, None]), -Q8_INT8_MAX, Q8_INT8_MAX).astype(np.int8)
    target = (mat * mul).astype(np.float64)
    diff = target - q.astype(np.float64) * scales32.astype(np.float64)[:, None]
    return q, scales, np.sum(target * target, axis=1), np.sum(diff * diff, axis=1)


def ane_q8_row_rel_l2(w: np.ndarray, mul_scale: float = 1.0) -> np.ndarray:
    """Per-row relative L2 error of the add_linear INT8 quantizer (0 for rows add_linear treats as empty).

    Uses the FP16-rounded, 2^-14-floored row scale of the ANE blob writer (not the unrounded peak / 127 of
    int8_gemv), so `> 0.04` here is the FP16-promotion decision MilBlob::add_linear takes for `w * mul_scale`.
    """
    _, _, row_sq, err_sq = ane_q8_quantize_rows(w, mul_scale)
    return np.where(row_sq > Q8_ROW_ENERGY_FLOOR, np.sqrt(err_sq / np.maximum(row_sq, 1e-24)), 0.0)


def quantize_row_sym_int8(w: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Per-row symmetric INT8 matching src/asr/int8_gemv.cpp."""
    mat = w.reshape(w.shape[0], -1).astype(np.float32, copy=False)
    q, scale = _sym_int8_quant_blocks(mat)
    deq = q.astype(np.float32) * scale
    dead_pct, rel_l2 = _sym_int8_error_metrics(mat, q, deq)
    return q, scale[:, 0], dead_pct, rel_l2


def quantize_group64_sym_int8(w: np.ndarray) -> tuple[float, float]:
    """Group-64 symmetric INT8 dead-zone % and relative L2 error."""
    mat = w.reshape(w.shape[0], -1).astype(np.float32, copy=False)
    rows, cols = mat.shape
    pad = (64 - (cols % 64)) % 64
    mat_p = np.pad(mat, ((0, 0), (0, pad))) if pad else mat
    q, scale = _sym_int8_quant_blocks(mat_p.reshape(rows, -1, 64))
    deq = (q.astype(np.float32) * scale).reshape(rows, -1)[:, :cols]
    q_unpad = q.reshape(rows, -1)[:, :cols]
    return _sym_int8_error_metrics(mat, q_unpad, deq)


def quantize_group64_mlx_affine_int8(w: np.ndarray) -> float:
    """Exact MLX group-64 affine 8-bit quantization relative L2 error (matches parakeet_mlx.cpp)."""
    mat = w.reshape(w.shape[0], -1).astype(np.float32, copy=False)
    _, cols = mat.shape
    if cols % 64 != 0:
        return float("nan")
    arr = mx.array(mat)
    q, scales, biases = mx.quantize(arr, group_size=64, bits=8)
    deq = np.array(mx.dequantize(q, scales, biases, group_size=64, bits=8), dtype=np.float32)
    norm = float(np.linalg.norm(mat))
    return float(np.linalg.norm(mat - deq) / norm) if norm > 0 else 0.0


def fp16_zero_flush_count(arr: np.ndarray) -> int:
    """Counts non-zero values that round-to-nearest-even FP16 conversion turns into zero.

    The smallest FP16 subnormal is 2^-24, so the rounding boundary is its half: values in (2^-25, 2^-24) round
    up to 2^-24 and survive; only 0 < |x| <= 2^-25 flush (the exact tie goes to the even neighbour, zero).
    """
    abs_a = np.abs(np.asarray(arr))
    return int(np.sum((abs_a > 0.0) & (abs_a <= 0.5 * FP16_MIN_SUBNORMAL)))


def weight_precision_stats(w: np.ndarray) -> dict[str, Any]:
    """Subnormal counts, crest factors, and per-row vs group-64 INT8 dead-zone & L2 error."""
    arr = w.astype(np.float32, copy=False)
    abs_a = np.abs(arr)
    n = arr.size
    subnormals = int(np.sum((abs_a > 0.0) & (abs_a < FP16_MIN_NORMAL)))
    zero_flushes = fp16_zero_flush_count(arr)
    exact_zeros = int(np.sum(abs_a == 0.0))

    out: dict[str, Any] = {
        "numel": int(n),
        "fp16_subnormal_count": subnormals,
        "fp16_subnormal_pct": 100.0 * subnormals / max(n, 1),
        "fp16_zero_flush_count": zero_flushes,
        "fp16_zero_flush_pct": 100.0 * zero_flushes / max(n, 1),
        "exact_zero_count": exact_zeros,
    }
    if arr.ndim >= 2 and n > 0:
        mat = arr.reshape(arr.shape[0], -1)
        rms = np.sqrt(np.mean(mat**2, axis=1) + 1e-30)
        peak = np.max(np.abs(mat), axis=1)
        crest = peak / rms
        _, _, dz_row, err_row = quantize_row_sym_int8(mat)
        dz_g64, err_g64 = quantize_group64_sym_int8(mat)
        err_mlx = quantize_group64_mlx_affine_int8(mat)
        out.update(
            {
                "crest_median": float(np.median(crest)),
                "crest_p95": float(np.percentile(crest, 95)),
                "crest_max": float(np.max(crest)),
                "int8_row_dead_zone_pct": dz_row,
                "int8_row_rel_l2": err_row,
                "int8_g64_sym_dead_zone_pct": dz_g64,
                "int8_g64_sym_rel_l2": err_g64,
                "int8_g64_mlx_affine_rel_l2": err_mlx,
            }
        )
    return out


def analyze_checkpoint_stats(
    weights: dict[str, np.ndarray],
    *,
    compute_svd: bool = True,
) -> dict[str, Any]:
    """Computes global, per-layer, and softmax-head statistical health across a Parakeet checkpoint.

    Covers every floating tensor with ndim >= 2 and at least 128 elements, flattened to
    [shape[0], -1]. `kurtosis` is the raw fourth standardised moment (3.0 for a Gaussian), `gini`
    is over absolute values, and `eff_rank_ratio` is the Roy & Vetterli effective rank over
    min(rows, cols); it is None with compute_svd=False or when min(rows, cols) > 2048, and the
    aggregates built from it are None when no matrix has one. `softmax_health` is empty unless
    joint.joint_net.2.weight has exactly OUTPUTS rows. The result is strict-JSON serialisable.
    """
    records: list[dict[str, Any]] = []
    for key, arr in sorted(weights.items()):
        if not np.issubdtype(arr.dtype, np.floating) or arr.ndim < 2 or arr.size < 128:
            continue
        mat = arr.reshape(arr.shape[0], -1).astype(np.float64, copy=False)
        flat = mat.ravel()
        mean = float(np.mean(flat))
        std = float(np.std(flat))
        kurt = float(np.mean(((flat - mean) / max(std, 1e-12)) ** 4))
        abs_sorted = np.sort(np.abs(flat))
        n = flat.size
        sum_abs = max(float(np.sum(abs_sorted)), 1e-12)
        weighted = float(np.sum(np.arange(1, n + 1, dtype=np.float64) * abs_sorted))
        gini = float((2.0 * weighted / (n * sum_abs)) - (n + 1.0) / n)
        rn = np.linalg.norm(mat, axis=1)
        cn = np.linalg.norm(mat, axis=0)
        row_cv = float(np.std(rn) / max(float(np.mean(rn)), 1e-12))
        col_cv = float(np.std(cn) / max(float(np.mean(cn)), 1e-12))
        near_zero_pct = float(np.mean(np.abs(flat) < 1e-7) * 100.0)
        subnormal_pct = float(np.mean((np.abs(flat) > 0.0) & (np.abs(flat) < FP16_MIN_NORMAL)) * 100.0)

        eff_ratio: float | None = None
        if compute_svd and min(mat.shape) <= 2048:
            sv = np.linalg.svd(mat.astype(np.float32), compute_uv=False).astype(np.float64)
            eff_ratio = effective_rank(sv) / max(min(mat.shape), 1)

        records.append(
            {
                "name": key,
                "shape": list(mat.shape),
                "abs_mean": abs(mean),
                "std": std,
                "kurtosis": kurt,
                "gini": gini,
                "row_norm_cv": row_cv,
                "col_norm_cv": col_cv,
                "near_zero_pct": near_zero_pct,
                "fp16_subnormal_pct": subnormal_pct,
                "eff_rank_ratio": eff_ratio,
                "q8_outlier": bool(is_fastconformer_linear_weight(key) and np.any(ane_q8_row_rel_l2(arr) > 0.04)),
            }
        )

    eff_vals = [r["eff_rank_ratio"] for r in records if r["eff_rank_ratio"] is not None]

    def top(field: str, n: int = 3) -> list[dict[str, Any]]:
        return [
            {"name": r["name"], field: round(float(r[field]), 6)}
            for r in sorted(records, key=lambda item: float(item[field]), reverse=True)[:n]
        ]

    per_layer: list[dict[str, Any]] = []
    for layer_idx in discover_encoder_layer_indices(weights):
        prefix = encoder_layer_prefix(layer_idx)
        l_recs = [r for r in records if r["name"].startswith(prefix)]
        bn_w = weights.get(prefix + "conv.batch_norm.weight")
        bn_v = weights.get(prefix + "conv.batch_norm.running_var")
        bn_max = float(np.max(np.abs(conformer_bn_scale(bn_w, bn_v)))) if bn_w is not None and bn_v is not None else 0.0
        l_eff = [r["eff_rank_ratio"] for r in l_recs if r["eff_rank_ratio"] is not None]
        per_layer.append(
            {
                "layer": layer_idx,
                "matrices": len(l_recs),
                "max_kurtosis": max((r["kurtosis"] for r in l_recs), default=0.0),
                "mean_gini": float(np.mean([r["gini"] for r in l_recs])) if l_recs else 0.0,
                "max_row_norm_cv": max((r["row_norm_cv"] for r in l_recs), default=0.0),
                "max_col_norm_cv": max((r["col_norm_cv"] for r in l_recs), default=0.0),
                "mean_eff_rank_ratio": float(np.mean(l_eff)) if l_eff else None,
                "bn_max_abs_scale": bn_max,
            }
        )

    softmax_health: dict[str, Any] = {}
    jw = weights.get("joint.joint_net.2.weight")
    jb = weights.get("joint.joint_net.2.bias")
    if jw is not None and jw.ndim == 2 and jw.shape[0] == OUTPUTS:
        jw64 = jw.astype(np.float64)
        tok_rn = np.linalg.norm(jw64[:VOCAB], axis=1)
        head_rec = next((r for r in records if r["name"] == "joint.joint_net.2.weight"), None)
        softmax_health = {
            "tok_weight_mean": float(np.mean(jw64[: VOCAB + 1])),
            "dur_weight_mean": float(np.mean(jw64[VOCAB + 1 :])),
            "tok_rownorm_min": float(np.min(tok_rn)),
            "tok_rownorm_median": float(np.median(tok_rn)),
            "tok_rownorm_max": float(np.max(tok_rn)),
            "blank_rownorm": float(np.linalg.norm(jw64[BLANK_ID])),
            "head_eff_rank_ratio": head_rec["eff_rank_ratio"] if head_rec else None,
            "head_q8_max_rel_l2": float(np.max(ane_q8_row_rel_l2(jw))),
        }
        if jb is not None and jb.shape == (jw.shape[0],):
            jb64 = jb.astype(np.float64)
            softmax_health.update(
                {
                    "tok_bias_min": float(np.min(jb64[:VOCAB])),
                    "tok_bias_median": float(np.median(jb64[:VOCAB])),
                    "tok_bias_max": float(np.max(jb64[:VOCAB])),
                    "blank_bias": float(jb64[BLANK_ID]),
                    "dur_biases": [float(v) for v in jb64[VOCAB + 1 :]],
                }
            )

    return {
        "matrix_count": len(records),
        "q8_outlier_matrices": sum(1 for r in records if r["q8_outlier"]),
        "median_abs_mean": float(np.median([r["abs_mean"] for r in records])) if records else 0.0,
        "median_kurtosis": float(np.median([r["kurtosis"] for r in records])) if records else 0.0,
        "median_gini": float(np.median([r["gini"] for r in records])) if records else 0.0,
        "median_row_norm_cv": float(np.median([r["row_norm_cv"] for r in records])) if records else 0.0,
        "median_col_norm_cv": float(np.median([r["col_norm_cv"] for r in records])) if records else 0.0,
        "median_near_zero_pct": float(np.median([r["near_zero_pct"] for r in records])) if records else 0.0,
        "median_fp16_subnormal_pct": float(np.median([r["fp16_subnormal_pct"] for r in records])) if records else 0.0,
        "median_eff_rank_ratio": float(np.median(eff_vals)) if eff_vals else None,
        "top_abs_mean": top("abs_mean"),
        "top_kurtosis": top("kurtosis"),
        "top_gini": top("gini"),
        "top_near_zero_pct": top("near_zero_pct"),
        "top_row_norm_cv": top("row_norm_cv"),
        "top_col_norm_cv": top("col_norm_cv"),
        "softmax_health": softmax_health,
        "per_layer": per_layer,
    }


HEALTH_STAT_KEYS: tuple[str, ...] = ("q8_outlier_matrices", "median_abs_mean", "median_kurtosis", "median_gini")
HEALTH_SOFTMAX_KEYS: tuple[str, ...] = ("tok_weight_mean", "blank_bias")


def checkpoint_health_stats(weights: dict[str, np.ndarray]) -> dict[str, Any]:
    """The scalars of `analyze_checkpoint_stats(compute_svd=False)` a pipeline stage is compared on.

    `tok_weight_mean` and `blank_bias` are None for a checkpoint whose joint output layer does not have the
    Parakeet layout (no `softmax_health`).
    """
    stats = analyze_checkpoint_stats(weights, compute_svd=False)
    softmax = stats["softmax_health"]
    return {
        **{key: stats[key] for key in HEALTH_STAT_KEYS},
        **{key: softmax.get(key) for key in HEALTH_SOFTMAX_KEYS},
    }


__all__ = [
    "HEALTH_SOFTMAX_KEYS",
    "HEALTH_STAT_KEYS",
    "analyze_checkpoint_stats",
    "checkpoint_health_stats",
    "ane_q8_quantize_rows",
    "ane_q8_row_rel_l2",
    "cosine_sim",
    "effective_rank",
    "fp16_zero_flush_count",
    "htsr_power_law_alpha",
    "pre_ln_analytical_bound",
    "pre_ln_row_bounds",
    "quantize_group64_mlx_affine_int8",
    "quantize_group64_sym_int8",
    "quantize_row_sym_int8",
    "spectral_stats",
    "weight_precision_stats",
]
