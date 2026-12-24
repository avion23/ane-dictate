"""Post-quantization encoder-bridge Procrustes healing and STE QAT Conformer retraining.

Pure-NumPy + SciPy on Apple Accelerate BLAS (zero torch/mlx dependencies):
  1. heal_encoder_bridge_procrustes: Closed-form held-out-validated Ridge alignment of
     transf_decoder._decoder.encoder_bridge.weight ([1024, 1280], folded into dec.0..7.cross.kv at 0 runtime cost)
     mapping quantized ANE encoder outputs back onto the unquantized FP32 teacher subspace.
  2. qat_retrain_conformer_layers: Sequential blockwise Straight-Through Estimator (STE) QAT distillation
     for 1-bit (W1_LUT, K=2) and 2-bit (W2_LUT, K=4) per-row (group_size=1) free-centroid ANE LUTs,
     warm-started from GPTQ when provided and jointly optimizing per-row LUT centroids, latent weights,
     all 7 linear biases, and all 4 Conformer RMSNorm gain vectors via exact analytical reverse-mode VJPs.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ane_weights.cohere.kl_sensitivity import (
    _apply_rope_1d_typed,
    _dsilu_f64,
    _EncoderLayerCache,
    apply_rope_1d_vjp,
    encoder_layer_forward_cached,
    fast_rtn_lut_quant,
    rmsnorm_vjp,
)
from ane_weights.cohere.model import fold_depthwise_bn
from ane_weights.cohere.quant_pack import (
    PackedQ4Weights,
    checked_f16,
    simulate_q8_per_channel,
)
from ane_weights.cohere.spec import (
    COHERE_ENCODER_MIL_LINEAR_SUFFIXES,
    PW2_DOWN_GAUGE,
    SWIGLU_DOWN_GAUGE,
    CohereConfig,
    PrecisionTier,
    cohere_ane_residual_scale,
    qk_subnormal_lift_scale,
)

_FP16_MAX = 65504.0
_GAUSS_4_FACTORS = np.array([-1.5104, -0.4528, 0.4528, 1.5104], dtype=np.float32)


@dataclass(frozen=True)
class BridgeHealResult:
    """Held-out-validated closed-form encoder_bridge ridge healing result."""

    bridge_weight: np.ndarray
    best_ridge_rel: float
    train_rel_err_before: float
    train_rel_err_after: float
    val_rel_err_before: float
    val_rel_err_after: float
    promoted: bool


def heal_encoder_bridge_procrustes(
    w_bridge: np.ndarray,
    student_train: Sequence[np.ndarray],
    teacher_train: Sequence[np.ndarray],
    *,
    student_val: Sequence[np.ndarray] | None = None,
    teacher_val: Sequence[np.ndarray] | None = None,
    ridge_grid: Sequence[float] = (1e-3, 5e-3, 2e-2, 8e-2, 0.25, 1.0, 4.0),
    max_rel_delta_norm: float = 0.35,
) -> BridgeHealResult:
    """Solves W_bridge_star minimizing ||H_stu W_star^T - H_tea W_0^T||_F^2 + lambda ||W_star - W_0||_F^2.

    Selects lambda on disjoint validation frames (falling back to last 25% of frames if student_val is omitted)
    and rolls back cleanly to W_0 if held-out validation error does not strictly improve.
    """
    w0 = np.asarray(w_bridge, dtype=np.float64)
    if w0.ndim != 2:
        raise ValueError(f"Expected 2D encoder_bridge.weight, got shape {w0.shape}")
    if len(student_train) != len(teacher_train) or not student_train:
        raise ValueError("student_train and teacher_train must be non-empty equal-length sequences")

    hs_all = np.concatenate([np.asarray(s, dtype=np.float64) for s in student_train], axis=0)
    ht_all = np.concatenate([np.asarray(t, dtype=np.float64) for t in teacher_train], axis=0)
    if hs_all.shape != ht_all.shape or hs_all.ndim != 2 or hs_all.shape[1] != w0.shape[1]:
        raise ValueError(f"Mismatched bridge frame shapes: {hs_all.shape} vs {ht_all.shape} for bridge {w0.shape}")
    if hs_all.shape[0] < 16:
        raise ValueError(f"Need >= 16 frames for bridge healing, got {hs_all.shape[0]}")

    if student_val is not None and teacher_val is not None and len(student_val) > 0:
        hs_tr, ht_tr = hs_all, ht_all
        hs_va = np.concatenate([np.asarray(s, dtype=np.float64) for s in student_val], axis=0)
        ht_va = np.concatenate([np.asarray(t, dtype=np.float64) for t in teacher_val], axis=0)
    else:
        split = max(8, int(round(0.75 * hs_all.shape[0])))
        split = min(split, hs_all.shape[0] - 4)
        hs_tr, ht_tr = hs_all[:split], ht_all[:split]
        hs_va, ht_va = hs_all[split:], ht_all[split:]

    yt_tr = ht_tr @ w0.T
    yt_va = ht_va @ w0.T
    tr_denom = max(float(np.linalg.norm(yt_tr)), 1e-12)
    va_denom = max(float(np.linalg.norm(yt_va)), 1e-12)
    tr_before = float(np.linalg.norm(hs_tr @ w0.T - yt_tr)) / tr_denom
    va_before = float(np.linalg.norm(hs_va @ w0.T - yt_va)) / va_denom

    gram = hs_tr.T @ hs_tr
    cross = yt_tr.T @ hs_tr
    d_enc = w0.shape[1]
    mean_diag = max(float(np.trace(gram)) / float(d_enc), 1e-12)
    w0_norm = max(float(np.linalg.norm(w0)), 1e-12)

    best_w = w0.copy()
    best_va = va_before
    best_tr = tr_before
    best_lam = 0.0
    promoted = False

    eye = np.eye(d_enc, dtype=np.float64)
    for r_rel in ridge_grid:
        lam = float(r_rel) * mean_diag
        lhs = gram + lam * eye
        rhs = (cross + lam * w0).T
        try:
            w_cand = np.linalg.solve(lhs, rhs).T
        except np.linalg.LinAlgError:
            continue
        if not np.all(np.isfinite(w_cand)):
            continue
        delta = w_cand - w0
        rel_d = float(np.linalg.norm(delta)) / w0_norm
        if rel_d > max_rel_delta_norm:
            w_cand = w0 + delta * (max_rel_delta_norm / rel_d)
        va_err = float(np.linalg.norm(hs_va @ w_cand.T - yt_va)) / va_denom
        if va_err < best_va - 1e-6:
            best_va = va_err
            best_tr = float(np.linalg.norm(hs_tr @ w_cand.T - yt_tr)) / tr_denom
            best_w = w_cand
            best_lam = float(r_rel)
            promoted = True

    return BridgeHealResult(
        bridge_weight=best_w.astype(np.float32),
        best_ridge_rel=best_lam,
        train_rel_err_before=round(tr_before, 6),
        train_rel_err_after=round(best_tr, 6),
        val_rel_err_before=round(va_before, 6),
        val_rel_err_after=round(best_va, 6),
        promoted=promoted,
    )


def ste_per_row_lut_quantize(
    w: np.ndarray,
    *,
    n_centroids: int,
    row_offset: np.ndarray | None = None,
    row_scale: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per-row (group_size=1) 1-bit (K=2) or 2-bit (K=4) affine LUT STE quantizer."""
    if n_centroids not in (2, 4):
        raise ValueError(f"ste_per_row_lut_quantize supports n_centroids in (2, 4), got {n_centroids}")
    w32 = np.asarray(w, dtype=np.float32)
    b = np.mean(w32, axis=1, keepdims=True) if row_offset is None else np.asarray(row_offset, dtype=np.float32)
    centered = w32 - b
    if n_centroids == 2:
        s = (
            np.maximum(np.mean(np.abs(centered), axis=1, keepdims=True), np.float32(1e-6))
            if row_scale is None
            else np.maximum(np.asarray(row_scale, dtype=np.float32), np.float32(1e-6))
        )
        sgn = np.where(centered >= 0.0, np.float32(1.0), np.float32(-1.0))
        c_lo = np.clip(b - s, -_FP16_MAX, _FP16_MAX).astype(np.float16).astype(np.float32)
        c_hi = np.clip(b + s, -_FP16_MAX, _FP16_MAX).astype(np.float16).astype(np.float32)
        wq = np.where(sgn > 0.0, c_hi, c_lo)
        mask = (np.abs(centered) <= (2.5 * s)).astype(np.float32)
        return wq, b, s, mask

    s = (
        np.maximum(np.sqrt(np.mean(centered * centered, axis=1, keepdims=True)), np.float32(1e-6))
        if row_scale is None
        else np.maximum(np.asarray(row_scale, dtype=np.float32), np.float32(1e-6))
    )
    z = centered / s
    lut_r = np.clip(b + s * _GAUSS_4_FACTORS[None, :], -_FP16_MAX, _FP16_MAX).astype(np.float16).astype(np.float32)
    idx = np.where(z < -0.9816, 0, np.where(z < 0.0, 1, np.where(z < 0.9816, 2, 3)))
    rows_ar = np.arange(w32.shape[0])[:, None]
    wq = lut_r[rows_ar, idx]
    mask = (np.abs(z) <= 2.4).astype(np.float32)
    return wq, b, s, mask


def project_distinct_fp16_lut(centroids: np.ndarray) -> np.ndarray:
    """Projects `[R, K]` float centroids onto sorted, strictly distinct finite FP16 values."""
    c_sorted = np.sort(np.clip(np.asarray(centroids, dtype=np.float32), -65000.0, 65000.0), axis=1)
    c_f16 = c_sorted.astype(np.float16)
    k_c = c_f16.shape[1]
    min_step = np.float16(6.1035156e-5)
    for k in range(1, k_c):
        nxt = np.maximum(np.nextafter(c_f16[:, k - 1], np.float16(_FP16_MAX)), c_f16[:, k - 1] + min_step)
        c_f16[:, k] = np.maximum(c_f16[:, k], nxt)
    return c_f16


def ste_free_row_lut_quantize(
    w: np.ndarray,
    centroids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Free per-row K-centroid (`K in (2, 4)`) FP16 LUT STE quantizer.

    Returns `(wq_f32 [R, C], lut_f32 [R, K], idx_i32 [R, C], mask_f32 [R, C], bin_width_f32 [R, 1])`.
    """
    w32 = np.asarray(w, dtype=np.float32)
    c_f16 = project_distinct_fp16_lut(centroids)
    c_q = c_f16.astype(np.float32)
    k_c = c_q.shape[1]
    if k_c == 2:
        mid0 = 0.5 * (c_q[:, 0:1] + c_q[:, 1:2])
        idx = (w32 >= mid0).astype(np.int32)
    elif k_c == 4:
        m0 = 0.5 * (c_q[:, 0:1] + c_q[:, 1:2])
        m1 = 0.5 * (c_q[:, 1:2] + c_q[:, 2:3])
        m2 = 0.5 * (c_q[:, 2:3] + c_q[:, 3:4])
        idx = (w32 >= m0).astype(np.int32) + (w32 >= m1).astype(np.int32) + (w32 >= m2).astype(np.int32)
    else:
        raise ValueError(f"ste_free_row_lut_quantize supports K in (2, 4), got {k_c}")
    wq = np.take_along_axis(c_q, idx, axis=1)
    bin_w = np.maximum((c_q[:, -1:] - c_q[:, 0:1]) / float(max(k_c - 1, 1)), np.float32(1e-5))
    mask = ((w32 >= (c_q[:, 0:1] - 1.5 * bin_w)) & (w32 <= (c_q[:, -1:] + 1.5 * bin_w))).astype(np.float32)
    return wq, c_q, idx, mask, bin_w


def _init_row_centroids_lloyd(w: np.ndarray, n_centroids: int, iters: int = 8) -> np.ndarray:
    w32 = np.asarray(w, dtype=np.float32)
    b = np.mean(w32, axis=1, keepdims=True)
    centered = w32 - b
    if n_centroids == 2:
        s = np.maximum(np.mean(np.abs(centered), axis=1, keepdims=True), np.float32(1e-5))
        c = np.concatenate([b - s, b + s], axis=1)
    elif n_centroids == 4:
        s = np.maximum(np.sqrt(np.mean(centered * centered, axis=1, keepdims=True)), np.float32(1e-5))
        c = b + s * _GAUSS_4_FACTORS[None, :]
    else:
        raise ValueError(f"Unsupported n_centroids={n_centroids}")
    for _ in range(iters):
        c = project_distinct_fp16_lut(c).astype(np.float32)
        if n_centroids == 2:
            m0 = 0.5 * (c[:, 0:1] + c[:, 1:2])
            idx = (w32 >= m0).astype(np.int32)
        else:
            m0 = 0.5 * (c[:, 0:1] + c[:, 1:2])
            m1 = 0.5 * (c[:, 1:2] + c[:, 2:3])
            m2 = 0.5 * (c[:, 2:3] + c[:, 3:4])
            idx = (w32 >= m0).astype(np.int32) + (w32 >= m1).astype(np.int32) + (w32 >= m2).astype(np.int32)
        c_new = c.copy()
        for k in range(n_centroids):
            sel = idx == k
            cnt = np.sum(sel, axis=1)
            valid = cnt > 0
            if np.any(valid):
                sums = np.sum(np.where(sel, w32, np.float32(0.0)), axis=1)
                c_new[valid, k] = sums[valid] / cnt[valid].astype(np.float32)
        c = c_new
    return project_distinct_fp16_lut(c).astype(np.float32)


def _clamp_latent_to_voronoi(w0: np.ndarray, c_q: np.ndarray, idx_target: np.ndarray) -> np.ndarray:
    """Places latent weights inside the Voronoi cells of `idx_target` so step-0 quantizes identically."""
    w_lat = np.asarray(w0, dtype=np.float32).copy()
    k_c = c_q.shape[1]
    bin_w = np.maximum((c_q[:, -1:] - c_q[:, 0:1]) / float(max(k_c - 1, 1)), np.float32(1e-5))
    margin = 0.06 * bin_w[:, 0]
    mids = 0.5 * (c_q[:, :-1] + c_q[:, 1:])
    lo_bounds = np.empty_like(c_q)
    hi_bounds = np.empty_like(c_q)
    lo_bounds[:, 0] = c_q[:, 0] - 1.25 * bin_w[:, 0]
    hi_bounds[:, -1] = c_q[:, -1] + 1.25 * bin_w[:, 0]
    for k in range(k_c - 1):
        hi_bounds[:, k] = mids[:, k] - margin
        lo_bounds[:, k + 1] = mids[:, k] + margin
    lo_cell = np.take_along_axis(lo_bounds, idx_target, axis=1)
    hi_cell = np.take_along_axis(hi_bounds, idx_target, axis=1)
    hi_cell = np.maximum(hi_cell, lo_cell)
    return np.clip(w_lat, lo_cell, hi_cell)


def _rmsnorm_gamma_grad(x: np.ndarray, g_n: np.ndarray, eps: float) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    inv = 1.0 / np.sqrt(np.mean(x64 * x64, axis=-1, keepdims=True) + float(eps))
    axes = tuple(range(x64.ndim - 1))
    return np.sum(np.asarray(g_n, dtype=np.float64) * (x64 * inv), axis=axes)


def _layer_vjp_full(
    grad_out: np.ndarray,
    cache: _EncoderLayerCache,
    mats: Mapping[str, np.ndarray],
    cfg: CohereConfig,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Exact reverse-mode VJP returning `(g_h_in, linear_w_grads, bias_grads, norm_grads)`."""
    t_enc = cache.h_in.shape[0]
    h_dim = cfg.enc_hidden
    n_heads = cfg.enc_heads
    hd = cfg.enc_head_dim
    inv_sqrt_d = 1.0 / math.sqrt(hd)
    w_grads: dict[str, np.ndarray] = {}
    b_grads: dict[str, np.ndarray] = {}
    n_grads: dict[str, np.ndarray] = {}

    g_h = np.asarray(grad_out, dtype=np.float64)

    # 4. FF2 VJP
    g_ff2 = g_h * float(cfg.ffn_residual_scale)
    ff2_mid = (cache.ff2_sg * cache.ff2_u).astype(np.float64)
    w_grads["ff2_down"] = g_ff2.T @ ff2_mid
    b_grads["ff2_down_b"] = np.sum(g_ff2, axis=0)
    g_mid2 = g_ff2 @ mats["ff2_down"]
    g_u2 = g_mid2 * cache.ff2_sg.astype(np.float64)
    g_g2 = g_mid2 * cache.ff2_u.astype(np.float64) * _dsilu_f64(cache.ff2_g)
    g_gu2 = np.concatenate([g_g2, g_u2], axis=-1)
    w_grads["ff2_gu"] = g_gu2.T @ cache.n2.astype(np.float64)
    b_grads["ff2_gu_b"] = np.sum(g_gu2, axis=0)
    g_n2 = g_gu2 @ mats["ff2_gu"]
    n_grads["n2_w"] = _rmsnorm_gamma_grad(cache.h_after_conv, g_n2, cfg.rms_norm_eps)
    g_h = g_h + rmsnorm_vjp(cache.h_after_conv, mats["n2_w"], g_n2, cfg.rms_norm_eps)

    # 3. Conv VJP
    w_grads["pw2"] = g_h.T @ cache.z_act.astype(np.float64)
    b_grads["pw2_b"] = np.sum(g_h, axis=0)
    g_z = g_h @ mats["pw2"]
    g_dw = g_z * _dsilu_f64(cache.dw_out)
    pad_c = cfg.conv_kernel // 2
    g_glu = np.zeros_like(cache.glu, dtype=np.float64)
    for tap in range(cfg.conv_kernel):
        src_lo = max(0, pad_c - tap)
        src_hi = min(t_enc, t_enc + pad_c - tap)
        if src_lo < src_hi:
            dst_lo = src_lo + tap - pad_c
            g_glu[dst_lo : dst_lo + (src_hi - src_lo)] += g_dw[src_lo:src_hi] * cache.dw_w[:, 0, tap][None, :]
    sig_b64 = cache.sig_b.astype(np.float64)
    g_pw1_a = g_glu * sig_b64
    g_pw1_b = g_glu * cache.pw1_a.astype(np.float64) * sig_b64 * (1.0 - sig_b64)
    g_pw1 = np.concatenate([g_pw1_a, g_pw1_b], axis=-1)
    w_grads["pw1"] = g_pw1.T @ cache.nc.astype(np.float64)
    b_grads["pw1_b"] = np.sum(g_pw1, axis=0)
    g_nc = g_pw1 @ mats["pw1"]
    n_grads["nc_w"] = _rmsnorm_gamma_grad(cache.h_after_att, g_nc, cfg.rms_norm_eps)
    g_h = g_h + rmsnorm_vjp(cache.h_after_att, mats["nc_w"], g_nc, cfg.rms_norm_eps)

    # 2. MHSA VJP
    w_grads["att_out"] = g_h.T @ cache.ctx.astype(np.float64)
    b_grads["att_out_b"] = np.sum(g_h, axis=0)
    g_ctx = (g_h @ mats["att_out"]).reshape(t_enc, n_heads, hd).transpose(1, 0, 2)
    probs64 = cache.probs.astype(np.float64)
    v64 = cache.v.astype(np.float64)
    g_v = probs64.transpose(0, 2, 1) @ g_ctx
    g_probs = g_ctx @ v64.transpose(0, 2, 1)
    dot_p = np.sum(probs64 * g_probs, axis=-1, keepdims=True)
    g_scores = probs64 * (g_probs - dot_p)
    q_r = np.asarray(_apply_rope_1d_typed(cache.q_n, theta=cfg.rope_theta, offset=0, out_dtype=np.float64))
    k_r = np.asarray(_apply_rope_1d_typed(cache.k_n, theta=cfg.rope_theta, offset=0, out_dtype=np.float64))
    g_qr = (g_scores @ k_r) * inv_sqrt_d
    g_kr = (g_scores.transpose(0, 2, 1) @ q_r) * inv_sqrt_d
    g_qn = apply_rope_1d_vjp(g_qr, theta=cfg.rope_theta, offset=0)
    g_kn = apply_rope_1d_vjp(g_kr, theta=cfg.rope_theta, offset=0)
    g_qraw = rmsnorm_vjp(cache.q_raw, mats["q_norm"], g_qn, cfg.rms_norm_eps)
    g_kraw = rmsnorm_vjp(cache.k_raw, mats["k_norm"], g_kn, cfg.rms_norm_eps)
    g_qkv = np.concatenate(
        [
            g_qraw.transpose(1, 0, 2).reshape(t_enc, h_dim),
            g_kraw.transpose(1, 0, 2).reshape(t_enc, h_dim),
            g_v.transpose(1, 0, 2).reshape(t_enc, h_dim),
        ],
        axis=-1,
    )
    w_grads["qkv"] = g_qkv.T @ cache.na.astype(np.float64)
    g_na = g_qkv @ mats["qkv"]
    n_grads["na_w"] = _rmsnorm_gamma_grad(cache.h_after_ff1, g_na, cfg.rms_norm_eps)
    g_h = g_h + rmsnorm_vjp(cache.h_after_ff1, mats["na_w"], g_na, cfg.rms_norm_eps)

    # 1. FF1 VJP
    g_ff1 = g_h * float(cfg.ffn_residual_scale)
    ff1_mid = (cache.ff1_sg * cache.ff1_u).astype(np.float64)
    w_grads["ff1_down"] = g_ff1.T @ ff1_mid
    b_grads["ff1_down_b"] = np.sum(g_ff1, axis=0)
    g_mid1 = g_ff1 @ mats["ff1_down"]
    g_u1 = g_mid1 * cache.ff1_sg.astype(np.float64)
    g_g1 = g_mid1 * cache.ff1_u.astype(np.float64) * _dsilu_f64(cache.ff1_g)
    g_gu1 = np.concatenate([g_g1, g_u1], axis=-1)
    w_grads["ff1_gu"] = g_gu1.T @ cache.n1.astype(np.float64)
    b_grads["ff1_gu_b"] = np.sum(g_gu1, axis=0)
    g_n1 = g_gu1 @ mats["ff1_gu"]
    n_grads["n1_w"] = _rmsnorm_gamma_grad(cache.h_in, g_n1, cfg.rms_norm_eps)
    g_h_in = g_h + rmsnorm_vjp(cache.h_in, mats["n1_w"], g_n1, cfg.rms_norm_eps)

    return g_h_in, w_grads, b_grads, n_grads


def _load_unquantized_layer_dict(
    weights: Mapping[str, np.ndarray], cfg: CohereConfig, l_idx: int
) -> dict[str, np.ndarray]:
    p = f"encoder.layers.{l_idx}."
    h = cfg.enc_hidden
    dw_w, dw_b = fold_depthwise_bn(
        weights[p + "conv.depthwise_conv.weight"],
        weights[p + "conv.depthwise_conv.bias"] if (p + "conv.depthwise_conv.bias") in weights else None,
        weights[p + "conv.batch_norm.weight"],
        weights[p + "conv.batch_norm.bias"],
        weights[p + "conv.batch_norm.running_mean"],
        weights[p + "conv.batch_norm.running_var"],
    )
    return {
        "n1_w": weights[p + "norm_feed_forward1.weight"].astype(np.float64),
        "ff1_gu": np.concatenate(
            [weights[p + "feed_forward1.gate_proj.weight"], weights[p + "feed_forward1.up_proj.weight"]], axis=0
        ).astype(np.float64),
        "ff1_gu_b": np.concatenate(
            [weights[p + "feed_forward1.gate_proj.bias"], weights[p + "feed_forward1.up_proj.bias"]], axis=0
        ).astype(np.float64),
        "ff1_down": weights[p + "feed_forward1.down_proj.weight"].astype(np.float64),
        "ff1_down_b": weights[p + "feed_forward1.down_proj.bias"].astype(np.float64),
        "na_w": weights[p + "norm_self_att.weight"].astype(np.float64),
        "qkv": np.concatenate(
            [
                weights[p + "self_attn.linear_q.weight"],
                weights[p + "self_attn.linear_k.weight"],
                weights[p + "self_attn.linear_v.weight"],
            ],
            axis=0,
        ).astype(np.float64),
        "q_norm": weights[p + "self_attn.q_norm.weight"].astype(np.float64),
        "k_norm": weights[p + "self_attn.k_norm.weight"].astype(np.float64),
        "att_out": weights[p + "self_attn.linear_out.weight"].astype(np.float64),
        "att_out_b": weights[p + "self_attn.linear_out.bias"].astype(np.float64),
        "nc_w": weights[p + "norm_conv.weight"].astype(np.float64),
        "pw1": weights[p + "conv.pointwise_conv1.weight"].reshape(2 * h, h).astype(np.float64),
        "pw1_b": weights[p + "conv.pointwise_conv1.bias"].astype(np.float64),
        "dw_w": dw_w.astype(np.float64),
        "dw_b": dw_b.astype(np.float64),
        "pw2": weights[p + "conv.pointwise_conv2.weight"].reshape(h, h).astype(np.float64),
        "pw2_b": weights[p + "conv.pointwise_conv2.bias"].astype(np.float64),
        "n2_w": weights[p + "norm_feed_forward2.weight"].astype(np.float64),
        "ff2_gu": np.concatenate(
            [weights[p + "feed_forward2.gate_proj.weight"], weights[p + "feed_forward2.up_proj.weight"]], axis=0
        ).astype(np.float64),
        "ff2_gu_b": np.concatenate(
            [weights[p + "feed_forward2.gate_proj.bias"], weights[p + "feed_forward2.up_proj.bias"]], axis=0
        ).astype(np.float64),
        "ff2_down": weights[p + "feed_forward2.down_proj.weight"].astype(np.float64),
        "ff2_down_b": weights[p + "feed_forward2.down_proj.bias"].astype(np.float64),
    }


def _op_ane_weight_scale(
    suf: str,
    *,
    weights: Mapping[str, np.ndarray],
    cfg: CohereConfig,
    l_idx: int,
    res_scale: float,
    ff_down_scale: float,
    pw2_scale: float,
) -> np.ndarray | float:
    if suf in ("ff1_down", "ff2_down"):
        return float(ff_down_scale)
    if suf == "att_out":
        return float(res_scale)
    if suf == "pw2":
        return float(pw2_scale)
    if suf == "qkv":
        p = f"encoder.layers.{l_idx}."
        lift = float(
            qk_subnormal_lift_scale(
                weights[p + "self_attn.linear_q.weight"],
                weights[p + "self_attn.linear_k.weight"],
            )
        )
        sc = np.ones((3 * cfg.enc_hidden, 1), dtype=np.float32)
        sc[: 2 * cfg.enc_hidden, 0] = np.float32(lift)
        return sc
    return 1.0


def qat_retrain_conformer_layers(
    weights: Mapping[str, np.ndarray],
    cfg: CohereConfig,
    initial_hidden_states: Sequence[np.ndarray],
    op_tiers: Mapping[str, PrecisionTier],
    *,
    init_packed_ops: PackedQ4Weights | None = None,
    init_biases: Mapping[str, np.ndarray] | None = None,
    val_hidden_states: Sequence[np.ndarray] | None = None,
    layer_start: int = 0,
    layer_end: int | None = None,
    steps_per_layer: int = 24,
    batch_clips: int = 6,
    lr_weight_rel: float = 0.032,
    lr_lut_rel: float = 0.018,
    lr_bias: float = 6e-4,
    lr_norm: float = 8e-4,
    channel_weights: np.ndarray | None = None,
    seed: int = 20261223,
    progress: bool = False,
) -> tuple[PackedQ4Weights, dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    """Sequential blockwise STE QAT retraining for 1-bit (W1_LUT, gs=1) and 2-bit (W2_LUT, gs=1) encoder layers.

    Propagates quantized student hidden states layer-by-layer so layer l+1 learns to cancel accumulated
    upstream quantization error from layers 0..l, optimizing free per-row FP16 LUT centroids, latent weights,
    all 7 linear biases, and all 4 block RMSNorm gains via Adam with exact analytical reverse-mode VJPs.

    When `init_packed_ops` (e.g. from `run_sequential_cohere_gptq_w4`) is passed, W4/W3 ops preserve their
    exact GPTQ palettized tensors and W1/W2 ops warm-start directly from the GPTQ Voronoi cells.

    Returns `(packed_ops, override_biases, weight_overrides, qat_report)` ready for `export_cohere_bundle`.
    """
    l_hi = cfg.enc_layers if layer_end is None else int(layer_end)
    l_lo = int(layer_start)
    if not initial_hidden_states:
        raise ValueError("qat_retrain_conformer_layers requires non-empty initial_hidden_states")

    res_scale = float(cohere_ane_residual_scale(cfg))
    ff_res_scale = float(cfg.ffn_residual_scale) * res_scale
    ff_down_scale = ff_res_scale * float(SWIGLU_DOWN_GAUGE)
    pw2_scale = res_scale * float(PW2_DOWN_GAUGE)

    h_teacher = [np.asarray(h, dtype=np.float32) / np.float32(res_scale) for h in initial_hidden_states]
    h_student = [h.copy() for h in h_teacher]
    use_val = val_hidden_states is not None and len(val_hidden_states) > 0
    h_val_teacher: list[np.ndarray] = (
        [np.asarray(h, dtype=np.float32) / np.float32(res_scale) for h in val_hidden_states]
        if (use_val and val_hidden_states is not None)
        else []
    )
    h_val_student: list[np.ndarray] = [h.copy() for h in h_val_teacher]

    chan_w = (
        np.ones(cfg.enc_hidden, dtype=np.float64)
        if channel_weights is None
        else np.asarray(channel_weights, dtype=np.float64).reshape(cfg.enc_hidden)
    )
    chan_w = chan_w / max(float(np.mean(chan_w)), 1e-12)

    packed_ops = PackedQ4Weights()
    override_biases: dict[str, np.ndarray] = dict(init_biases) if init_biases is not None else {}
    weight_overrides: dict[str, np.ndarray] = {}
    if init_packed_ops is not None:
        for op_existing in init_packed_ops:
            gs_ex = init_packed_ops.group_size(op_existing)
            lut_ex, _ = init_packed_ops.unpack_lut_and_indices(op_existing)
            packed_ops.set_packed(
                op_existing,
                init_packed_ops[op_existing],
                group_size=gs_ex,
                n_centroids=int(lut_ex.shape[1]),
                row_scale=init_packed_ops.row_scale(op_existing),
            )

    layer_reports: dict[str, dict[str, float]] = {}
    rng = np.random.default_rng(seed)

    bias_specs: tuple[tuple[str, str, float], ...] = (
        ("ff1_gu_b", "ff1_gu", 1.0),
        ("ff1_down_b", "ff1_down", ff_res_scale),
        ("att_out_b", "att_out", res_scale),
        ("pw1_b", "pw1", 1.0),
        ("pw2_b", "pw2", res_scale),
        ("ff2_gu_b", "ff2_gu", 1.0),
        ("ff2_down_b", "ff2_down", ff_res_scale),
    )
    norm_specs: tuple[tuple[str, str], ...] = (
        ("n1_w", "norm_feed_forward1.weight"),
        ("na_w", "norm_self_att.weight"),
        ("nc_w", "norm_conv.weight"),
        ("n2_w", "norm_feed_forward2.weight"),
    )

    for l_idx in range(l_lo, l_hi):
        mats_t = _load_unquantized_layer_dict(weights, cfg, l_idx)
        h_teacher_next = [encoder_layer_forward_cached(ht, mats_t, cfg, work_dtype=np.float32)[0] for ht in h_teacher]
        h_val_teacher_next = (
            [encoder_layer_forward_cached(ht, mats_t, cfg, work_dtype=np.float32)[0] for ht in h_val_teacher]
            if use_val
            else []
        )

        mats_work = {k: v.copy() for k, v in mats_t.items()}
        for b_mat_k, b_suf, b_sc in bias_specs:
            b_op = f"l{l_idx}_{b_suf}"
            if b_op in override_biases:
                mats_work[b_mat_k] = np.asarray(override_biases[b_op], dtype=np.float64) / float(b_sc)

        latent_w: dict[str, np.ndarray] = {}
        row_c: dict[str, np.ndarray] = {}
        op_k: dict[str, int] = {}
        op_sc_map: dict[str, np.ndarray | float] = {}

        for suf in COHERE_ENCODER_MIL_LINEAR_SUFFIXES:
            op_name = f"l{l_idx}_{suf}"
            tier = op_tiers.get(op_name, PrecisionTier.W4_LUT)
            sc = _op_ane_weight_scale(
                suf,
                weights=weights,
                cfg=cfg,
                l_idx=l_idx,
                res_scale=res_scale,
                ff_down_scale=ff_down_scale,
                pw2_scale=pw2_scale,
            )
            op_sc_map[suf] = sc
            if tier in (PrecisionTier.W1_LUT, PrecisionTier.W2_LUT):
                k_c = 2 if tier is PrecisionTier.W1_LUT else 4
                w0 = mats_t[suf].astype(np.float32).copy()
                has_g1_init = (
                    init_packed_ops is not None
                    and op_name in init_packed_ops
                    and init_packed_ops.group_size(op_name) == 1
                )
                if has_g1_init and init_packed_ops is not None:
                    lut_ane, idx_ane = init_packed_ops.unpack_lut_and_indices(op_name)
                    c0_raw = lut_ane[:, :k_c].astype(np.float32) / np.asarray(sc, dtype=np.float32)
                    c0 = project_distinct_fp16_lut(c0_raw).astype(np.float32)
                    idx_init = np.clip(idx_ane.astype(np.int32), 0, k_c - 1)
                    w_lat0 = _clamp_latent_to_voronoi(w0, c0, idx_init)
                else:
                    c0 = _init_row_centroids_lloyd(w0, k_c)
                    w_lat0 = w0
                latent_w[suf] = w_lat0
                row_c[suf] = c0
                op_k[suf] = k_c
            elif tier is PrecisionTier.Q8_CHANNEL:
                mats_work[suf] = simulate_q8_per_channel(mats_t[suf].astype(np.float32)).astype(np.float64)
            elif tier in (PrecisionTier.W4_LUT, PrecisionTier.W3_LUT):
                if init_packed_ops is not None and op_name in init_packed_ops:
                    w_ane_q = init_packed_ops[op_name].astype(np.float32)
                    rs_opt = init_packed_ops.row_scale(op_name)
                    if rs_opt is not None:
                        w_ane_q = w_ane_q * rs_opt.astype(np.float32)[:, None]
                    mats_work[suf] = (w_ane_q / np.asarray(sc, dtype=np.float32)).astype(np.float64)
                else:
                    k_f = 8 if tier is PrecisionTier.W3_LUT else 16
                    mats_work[suf] = fast_rtn_lut_quant(
                        mats_t[suf].astype(np.float32), group_rows=32, n_centroids=k_f
                    ).astype(np.float64)

        if not latent_w:
            h_student = [encoder_layer_forward_cached(hs, mats_work, cfg, work_dtype=np.float32)[0] for hs in h_student]
            h_teacher = h_teacher_next
            if use_val:
                h_val_student = [
                    encoder_layer_forward_cached(hs, mats_work, cfg, work_dtype=np.float32)[0] for hs in h_val_student
                ]
                h_val_teacher = h_val_teacher_next
            continue

        def _eval_full_mse(
            lw_map: Mapping[str, np.ndarray],
            rc_map: Mapping[str, np.ndarray],
            mw_map: Mapping[str, np.ndarray],
            stu_seq: Sequence[np.ndarray],
            tea_seq: Sequence[np.ndarray],
        ) -> tuple[float, dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
            m_eval = dict(mw_map)
            q_mats: dict[str, np.ndarray] = {}
            c_map: dict[str, np.ndarray] = {}
            idx_map: dict[str, np.ndarray] = {}
            for s_k, w_lat in lw_map.items():
                wq, cq, idx_q, _, _ = ste_free_row_lut_quantize(w_lat, rc_map[s_k])
                q_mats[s_k] = wq
                c_map[s_k] = cq
                idx_map[s_k] = idx_q
                m_eval[s_k] = wq.astype(np.float64)
            err_num = 0.0
            err_den = 0.0
            sqrt_cw = np.sqrt(chan_w)[None, :]
            for hs, ht_out in zip(stu_seq, tea_seq, strict=True):
                ho, _ = encoder_layer_forward_cached(hs, m_eval, cfg, work_dtype=np.float32)
                ht64 = ht_out.astype(np.float64)
                inv_fe = 1.0 / np.maximum(np.mean(ht64 * ht64, axis=-1, keepdims=True), 1e-4)
                diff = (ho.astype(np.float64) - ht64) * sqrt_cw
                ref_w = ht64 * sqrt_cw
                err_num += float(np.sum((diff * diff) * inv_fe))
                err_den += float(np.sum((ref_w * ref_w) * inv_fe))
            return err_num / max(err_den, 1e-12), q_mats, c_map, idx_map

        mse_before, best_q_mats, best_row_c, best_idx = _eval_full_mse(
            latent_w, row_c, mats_work, h_student, h_teacher_next
        )
        val_mse_before = 0.0
        if use_val:
            val_mse_before, best_q_mats, best_row_c, best_idx = _eval_full_mse(
                latent_w, row_c, mats_work, h_val_student, h_val_teacher_next
            )
            best_mse = val_mse_before
            best_train_mse = mse_before
        else:
            best_mse = mse_before
            best_train_mse = mse_before
        best_biases = {b_k: mats_work[b_k].copy() for b_k, _, _ in bias_specs}
        best_norms = {n_k: mats_work[n_k].copy() for n_k, _ in norm_specs}

        m_w = {k: np.zeros_like(v) for k, v in latent_w.items()}
        v_w = {k: np.zeros_like(v) for k, v in latent_w.items()}
        m_rc = {k: np.zeros_like(v) for k, v in row_c.items()}
        v_rc = {k: np.zeros_like(v) for k, v in row_c.items()}
        m_bi = {k: np.zeros_like(v) for k, v in best_biases.items()}
        v_bi = {k: np.zeros_like(v) for k, v in best_biases.items()}
        m_nm = {k: np.zeros_like(v) for k, v in best_norms.items()}
        v_nm = {k: np.zeros_like(v) for k, v in best_norms.items()}

        n_clips = len(h_student)
        eff_batch = min(max(1, batch_clips), n_clips)
        beta1, beta2, eps_adam = 0.9, 0.98, 1e-8

        for step in range(1, steps_per_layer + 1):
            cos_decay = 0.5 * (1.0 + math.cos(math.pi * float(step - 1) / float(max(steps_per_layer, 1))))
            lr_mult = 0.12 + 0.88 * cos_decay
            batch_idx = rng.choice(n_clips, size=eff_batch, replace=False)

            cur_idx: dict[str, np.ndarray] = {}
            cur_masks: dict[str, np.ndarray] = {}
            cur_binw: dict[str, np.ndarray] = {}
            for s_k, w_lat in latent_w.items():
                wq, cq, idx_q, msk, bw = ste_free_row_lut_quantize(w_lat, row_c[s_k])
                row_c[s_k] = cq
                cur_idx[s_k] = idx_q
                cur_masks[s_k] = msk
                cur_binw[s_k] = bw
                mats_work[s_k] = wq.astype(np.float64)

            grad_w_acc = {k: np.zeros_like(v, dtype=np.float64) for k, v in latent_w.items()}
            grad_bi_acc = {k: np.zeros_like(v, dtype=np.float64) for k, v in best_biases.items()}
            grad_nm_acc = {k: np.zeros_like(v, dtype=np.float64) for k, v in best_norms.items()}
            tot_frames = 0

            for ci in batch_idx:
                hs = h_student[int(ci)]
                ht_out = h_teacher_next[int(ci)]
                ho, cache = encoder_layer_forward_cached(hs, mats_work, cfg, work_dtype=np.float32)
                tot_frames += int(hs.shape[0])
                ht64 = ht_out.astype(np.float64)
                inv_fe = 1.0 / np.maximum(np.mean(ht64 * ht64, axis=-1, keepdims=True), 1e-4)
                g_out = 2.0 * (ho.astype(np.float64) - ht64) * (chan_w[None, :] * inv_fe)
                _, wg, bg, ng = _layer_vjp_full(g_out, cache, mats_work, cfg)
                for s_k in latent_w:
                    grad_w_acc[s_k] += wg[s_k]
                for b_k in best_biases:
                    grad_bi_acc[b_k] += bg[b_k]
                for n_k in best_norms:
                    grad_nm_acc[n_k] += ng[n_k]

            inv_f = 1.0 / max(float(tot_frames), 1.0)
            bc1 = 1.0 - beta1**step
            bc2 = 1.0 - beta2**step

            for s_k in latent_w:
                gw = (grad_w_acc[s_k] * inv_f).astype(np.float32)
                k_c = op_k[s_k]
                idx_m = cur_idx[s_k]
                gc = np.empty_like(row_c[s_k])
                for k in range(k_c):
                    gc[:, k] = np.sum(np.where(idx_m == k, gw, np.float32(0.0)), axis=1)
                gw_ste = gw * cur_masks[s_k]
                bw_s = cur_binw[s_k]

                m_w[s_k] = beta1 * m_w[s_k] + (1.0 - beta1) * gw_ste
                v_w[s_k] = beta2 * v_w[s_k] + (1.0 - beta2) * (gw_ste * gw_ste)
                step_w = (m_w[s_k] / bc1) / (np.sqrt(v_w[s_k] / bc2) + eps_adam)
                latent_w[s_k] -= (lr_weight_rel * lr_mult) * bw_s * step_w

                m_rc[s_k] = beta1 * m_rc[s_k] + (1.0 - beta1) * gc
                v_rc[s_k] = beta2 * v_rc[s_k] + (1.0 - beta2) * (gc * gc)
                step_rc = (m_rc[s_k] / bc1) / (np.sqrt(v_rc[s_k] / bc2) + eps_adam)
                row_c[s_k] = project_distinct_fp16_lut(
                    row_c[s_k] - (lr_lut_rel * lr_mult) * bw_s * step_rc
                ).astype(np.float32)

            for b_k in best_biases:
                gbi = grad_bi_acc[b_k] * inv_f
                m_bi[b_k] = beta1 * m_bi[b_k] + (1.0 - beta1) * gbi
                v_bi[b_k] = beta2 * v_bi[b_k] + (1.0 - beta2) * (gbi * gbi)
                mats_work[b_k] -= (lr_bias * lr_mult) * (m_bi[b_k] / bc1) / (np.sqrt(v_bi[b_k] / bc2) + eps_adam)

            for n_k in best_norms:
                gnm = grad_nm_acc[n_k] * inv_f
                m_nm[n_k] = beta1 * m_nm[n_k] + (1.0 - beta1) * gnm
                v_nm[n_k] = beta2 * v_nm[n_k] + (1.0 - beta2) * (gnm * gnm)
                cand_nm = mats_work[n_k] - (lr_norm * lr_mult) * (m_nm[n_k] / bc1) / (
                    np.sqrt(v_nm[n_k] / bc2) + eps_adam
                )
                mats_work[n_k] = np.clip(cand_nm, -60.0, 60.0)

            if step == steps_per_layer or (step % max(1, steps_per_layer // 3) == 0):
                if use_val:
                    mse_cur, q_cur, c_cur, idx_cur = _eval_full_mse(
                        latent_w, row_c, mats_work, h_val_student, h_val_teacher_next
                    )
                    if mse_cur < best_mse:
                        best_mse = mse_cur
                        best_train_mse, _, _, _ = _eval_full_mse(
                            latent_w, row_c, mats_work, h_student, h_teacher_next
                        )
                        best_q_mats = q_cur
                        best_row_c = c_cur
                        best_idx = idx_cur
                        best_biases = {b_k: mats_work[b_k].copy() for b_k, _, _ in bias_specs}
                        best_norms = {n_k: mats_work[n_k].copy() for n_k, _ in norm_specs}
                else:
                    mse_cur, q_cur, c_cur, idx_cur = _eval_full_mse(
                        latent_w, row_c, mats_work, h_student, h_teacher_next
                    )
                    if mse_cur < best_mse:
                        best_mse = mse_cur
                        best_train_mse = mse_cur
                        best_q_mats = q_cur
                        best_row_c = c_cur
                        best_idx = idx_cur
                        best_biases = {b_k: mats_work[b_k].copy() for b_k, _, _ in bias_specs}
                        best_norms = {n_k: mats_work[n_k].copy() for n_k, _ in norm_specs}

        for b_k, b_val in best_biases.items():
            mats_work[b_k] = b_val
        for n_k, n_val in best_norms.items():
            mats_work[n_k] = n_val
        for s_k in best_q_mats:
            op_name = f"l{l_idx}_{s_k}"
            k_c = op_k[s_k]
            sc_arr = np.asarray(op_sc_map[s_k], dtype=np.float32)
            c_ane_f16 = project_distinct_fp16_lut(best_row_c[s_k] * sc_arr)
            w_ane_f16 = np.ascontiguousarray(np.take_along_axis(c_ane_f16, best_idx[s_k], axis=1))
            packed_ops.set_packed(op_name, checked_f16(w_ane_f16, op_name), group_size=1, n_centroids=k_c)
            mats_work[s_k] = (w_ane_f16.astype(np.float32) / sc_arr).astype(np.float64)

        for b_mat_k, b_suf, b_sc in bias_specs:
            override_biases[f"l{l_idx}_{b_suf}"] = (best_biases[b_mat_k] * float(b_sc)).astype(np.float32)
        p_l = f"encoder.layers.{l_idx}."
        for n_mat_k, n_hf_suf in norm_specs:
            weight_overrides[p_l + n_hf_suf] = best_norms[n_mat_k].astype(np.float32)

        h_student = [encoder_layer_forward_cached(hs, mats_work, cfg, work_dtype=np.float32)[0] for hs in h_student]
        h_teacher = h_teacher_next
        if use_val:
            h_val_student = [
                encoder_layer_forward_cached(hs, mats_work, cfg, work_dtype=np.float32)[0] for hs in h_val_student
            ]
            h_val_teacher = h_val_teacher_next
        layer_entry: dict[str, float] = {
            "rel_mse_before": round(float(mse_before), 6),
            "rel_mse_after": round(float(best_train_mse), 6),
            "improvement_pct": round(100.0 * (mse_before - best_train_mse) / max(mse_before, 1e-12), 2),
        }
        if use_val:
            layer_entry["val_rel_mse_before"] = round(float(val_mse_before), 6)
            layer_entry["val_rel_mse_after"] = round(float(best_mse), 6)
        layer_reports[f"l{l_idx}"] = layer_entry
        if progress:
            rep_l = layer_reports[f"l{l_idx}"]
            val_msg = (
                f" | val: {rep_l['val_rel_mse_before']:.5f} -> {rep_l['val_rel_mse_after']:.5f}"
                if use_val
                else ""
            )
            print(
                f"[qat_heal] L{l_idx:02d}/{l_hi - 1:02d} rel_mse: {rep_l['rel_mse_before']:.5f} -> "
                f"{rep_l['rel_mse_after']:.5f} (-{rep_l['improvement_pct']:.1f}%){val_msg}",
                flush=True,
            )

    mean_before = float(np.mean([v["rel_mse_before"] for v in layer_reports.values()])) if layer_reports else 0.0
    mean_after = float(np.mean([v["rel_mse_after"] for v in layer_reports.values()])) if layer_reports else 0.0
    report: dict[str, Any] = {
        "layers_trained": len(layer_reports),
        "steps_per_layer": steps_per_layer,
        "validated_on_holdout": bool(use_val),
        "mean_rel_mse_before": round(mean_before, 6),
        "mean_rel_mse_after": round(mean_after, 6),
        "layers": layer_reports,
    }
    return packed_ops, override_biases, weight_overrides, report
