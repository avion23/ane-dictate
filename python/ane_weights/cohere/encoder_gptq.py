"""Cohere 2.0 sequential GPTQ-W4 / GPTAQ encoder quantization solver."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from ane_weights.cohere.model import fold_depthwise_bn
from ane_weights.cohere.quant_pack import (
    AneEncoderGaugeContext,
    GptqMomentMode,
    PackedQ4Weights,
    PackedW4LinearWeights,
    StreamingHessian,
    build_ane_encoder_gauge_context,
    checked_f16,
    cohere_ane_rmsnorm,
    cohere_conv_dw_silu_gauged,
    cohere_q8_sym_codes,
    compute_w4_row_scales_als,
    sigmoid_np,
    silu_np,
    simulate_q8_per_channel,
    validate_encoder_hidden_clips,
)
from ane_weights.cohere.spec import (
    COHERE_ENCODER_MIL_LINEAR_SUFFIXES,
    COHERE_Q8_MAX_SAFE_FP8_SCALE,
    PW2_DOWN_GAUGE,
    SWIGLU_DOWN_GAUGE,
    CohereConfig,
    PrecisionTier,
    cohere_ane_rmsnorm_static_scale,
    qk_subnormal_lift_scale,
    resolve_encoder_op_fp8_scales,
    validate_encoder_op_precision_tiers,
)


def normalize_bounded_row_weights(
    raw_w: np.ndarray,
    *,
    lo: float = 0.35,
    hi: float = 3.0,
) -> np.ndarray:
    arr = np.asarray(raw_w, dtype=np.float64).reshape(-1)
    arr = np.where(np.isfinite(arr) & (arr > 0.0), arr, 0.0)
    med = float(np.median(arr[arr > 0.0])) if np.any(arr > 0.0) else 1.0
    if not math.isfinite(med) or med <= 0.0:
        return np.ones_like(arr, dtype=np.float64)
    clipped = np.clip(arr / med, lo, hi)
    return clipped / max(float(np.mean(clipped)), 1e-12)


def inv_residual_frame_weights(hc: np.ndarray, clip_weight: float) -> np.ndarray:
    ms = np.mean(np.asarray(hc, dtype=np.float64) ** 2, axis=-1)
    med = max(float(np.median(ms)), 1e-12)
    inv_rms = np.clip(np.sqrt(med / np.maximum(ms, 0.0625 * med)), 0.25, 4.0)
    return float(clip_weight) * inv_rms


def apply_gptaq_teacher_shift(
    w_base: np.ndarray,
    cross_rx_mean: np.ndarray,
    hess_acc: StreamingHessian,
    *,
    alpha: float,
    max_rel_row_norm: float = 0.08,
    cov_raw: np.ndarray | None = None,
    mu: np.ndarray | None = None,
    n_eff: float | None = None,
    cov_is_psd: bool = False,
) -> np.ndarray:
    """Closed-form Wiener-regularized GPTAQ weight target W* = W + alpha * E[r x^T] (S_oas + ridge I)^{-1}."""
    from scipy.linalg import cho_factor, cho_solve

    from ane_weights.gptq import oas_uncentered_moment
    from ane_weights.policy import FP16_MAX

    if alpha <= 0.0:
        return w_base
    cov_use = hess_acc.covariance() if cov_raw is None else cov_raw
    mu_use = hess_acc.mean() if mu is None else mu
    neff_use = hess_acc.kish_n_eff() if n_eff is None else n_eff
    s_reg = oas_uncentered_moment(
        cov_use,
        mu_use,
        neff_use,
        covariance=cov_use,
        assume_psd=cov_is_psd,
        iso_mix=1.0,
        min_shrink=0.08,
        max_shrink=0.25,
        base_ridge=0.05,
    )
    tr_mean = max(float(np.trace(s_reg)) / float(s_reg.shape[0]), 1e-12)
    s_reg[np.diag_indices(s_reg.shape[0])] += 0.10 * tr_mean
    c_fac = cho_factor(s_reg, lower=True, overwrite_a=True, check_finite=False)
    delta_t = cho_solve(c_fac, cross_rx_mean.T, check_finite=False)
    del c_fac, s_reg
    delta_w = float(alpha) * delta_t.T

    w64 = np.asarray(w_base, dtype=np.float64)
    row_nrm = np.maximum(np.linalg.norm(w64, axis=1, keepdims=True), 1e-12)
    d_nrm = np.maximum(np.linalg.norm(delta_w, axis=1, keepdims=True), 1e-30)
    cap = float(max_rel_row_norm) * row_nrm
    scale = np.minimum(1.0, cap / d_nrm)
    w_star = np.clip(w64 + delta_w * scale, -0.98 * FP16_MAX, 0.98 * FP16_MAX)
    return w_star.astype(np.float32)


def select_moment(
    cov: np.ndarray,
    mean: np.ndarray,
    *,
    mode: GptqMomentMode,
    has_bias: bool,
    oas_shrink: bool,
    covariance_is_psd: bool = False,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, bool, bool]:
    """Selects GPTQ activation second moment without mutating a borrowed covariance matrix.

    Returns `(moment, mean_for_oas, cov_for_oas, cov_is_psd, use_oas)`.
    """
    from ane_weights.gptq import centered_covariance, project_psd_symmetric

    use_oas = bool(oas_shrink) and not (mode is GptqMomentMode.CENTERED and has_bias)
    cov_out = cov
    cov_is_psd = bool(covariance_is_psd)
    if use_oas and not cov_is_psd:
        cov_out = project_psd_symmetric(cov, copy=True)
        cov_is_psd = True
    if mode is GptqMomentMode.CENTERED and has_bias:
        moment = centered_covariance(cov_out, np.zeros_like(mean))
        return moment, None, None, cov_is_psd, use_oas
    sm = cov_out + np.outer(mean, mean)
    moment = 0.5 * (sm + sm.T)
    return moment, mean, cov_out, cov_is_psd, use_oas


@dataclass
class _GptqLayerContext:
    weights: Mapping[str, np.ndarray]
    cfg: CohereConfig
    mode: GptqMomentMode
    op_tiers: dict[str, PrecisionTier]
    group_rows: int
    w2_group_rows: int
    w1_group_rows: int
    n_centroids: int
    damp_rel: float
    block_cols: int
    actorder: bool
    bias_correction: bool
    compute_rtn_baseline: bool
    oas_shrink: bool
    jlens_weighting: bool
    split_qkv_fisher: bool
    wk_obc: bool
    wk_use_col_weights: bool
    balanced_lut: bool
    per_tensor_row_scale: bool
    gptaq_alpha: float
    use_gptaq: bool
    res_chan_w: np.ndarray
    c_priors: list[float]
    gctx: AneEncoderGaugeContext
    h_clips: list[np.ndarray]
    h_teacher: list[np.ndarray]
    clip_bounds: list[tuple[int, int]]
    override_linear_ops: PackedQ4Weights | PackedW4LinearWeights
    override_biases: dict[str, np.ndarray]
    op_reports: dict[str, dict[str, float | int]]
    pw2_fp8_scales: dict[str, float]
    pw2_w4_rel_act_errors: dict[str, float]
    pw2_profile_ops: dict[str, dict[str, float | str]]
    smooth_alpha: float = 0.0
    norm_overrides: dict[str, np.ndarray] | None = None


_W4_QUANT_TIERS = (
    PrecisionTier.W4_LUT,
    PrecisionTier.W4_LINEAR,
    PrecisionTier.W3_LUT,
    PrecisionTier.W2_LUT,
    PrecisionTier.W1_LUT,
)


def _solve_w4_linear_matrix(
    ctx: _GptqLayerContext,
    op_label: str,
    w_f32: np.ndarray,
    hess_acc: StreamingHessian,
    *,
    has_bias: bool,
    precomputed_moments: tuple[np.ndarray, np.ndarray, float, bool] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, np.ndarray]:
    from ane_weights.cohere.healing import solve_moment_gptq_w4_linear

    if precomputed_moments is not None:
        cov_raw, mu, n_eff, cov_is_psd = precomputed_moments
    else:
        n_eff = hess_acc.kish_n_eff()
        cov_raw = hess_acc.covariance()
        mu = hess_acc.mean()
        cov_is_psd = False
    moment, mu_for_oas, cov_for_oas, cov_is_psd, use_oas = select_moment(
        cov_raw,
        mu,
        mode=ctx.mode,
        has_bias=has_bias,
        oas_shrink=ctx.oas_shrink,
        covariance_is_psd=cov_is_psd,
    )
    w_q, q_i8, sc_f16, mse_gptq, mse_rtn = solve_moment_gptq_w4_linear(
        w_f32,
        moment,
        damp_rel=ctx.damp_rel,
        block_cols=ctx.block_cols,
        actorder=ctx.actorder,
        compute_rtn_baseline=ctx.compute_rtn_baseline,
        mean=mu_for_oas,
        covariance=cov_for_oas,
        covariance_is_psd=cov_is_psd,
        n_eff=n_eff,
        oas_shrink=use_oas,
    )
    if not (np.all(np.isfinite(w_q)) and math.isfinite(mse_gptq)):
        raise ValueError(f"{op_label}: solve_moment_gptq_w4_linear produced non-finite output or MSE")
    return w_q, q_i8, sc_f16, mse_gptq, mse_rtn, mu


def _maybe_smooth_rmsnorm(
    ctx: _GptqLayerContext,
    norm_full_key: str,
    norm_w: np.ndarray,
    w_mats: Sequence[np.ndarray],
    n_in_all: np.ndarray,
    fw_all: np.ndarray,
) -> tuple[np.ndarray, list[np.ndarray], np.ndarray]:
    """Zero-cost AWQ/SmoothQuant scaling across an RMSNorm -> Linear boundary (`new_W @ (x / d) == W @ x`)."""
    from ane_weights.policy import FP16_MAX

    if ctx.smooth_alpha <= 0.0 or ctx.norm_overrides is None:
        return norm_w, [np.asarray(m, dtype=np.float32) for m in w_mats], n_in_all
    w_tot = float(np.sum(fw_all))
    if w_tot <= 0.0:
        return norm_w, [np.asarray(m, dtype=np.float32) for m in w_mats], n_in_all
    x64 = n_in_all.astype(np.float64)
    x_rms = np.sqrt(np.maximum((fw_all @ (x64 * x64)) / w_tot, 1e-12))
    w_stack = np.concatenate([np.asarray(m, dtype=np.float64).reshape(m.shape[0], -1) for m in w_mats], axis=0)
    w_rms = np.sqrt(np.maximum(np.mean(w_stack * w_stack, axis=0), 1e-12))
    raw_ratio = np.clip(x_rms / w_rms, 1e-3, 1e3)
    d = np.clip(np.power(raw_ratio, float(ctx.smooth_alpha)), 0.25, 4.0)
    d /= math.exp(float(np.mean(np.log(d))))
    d = np.clip(d, 0.25, 4.0)
    gamma_new = norm_w.astype(np.float64) / d
    max_g = float(np.max(np.abs(gamma_new)))
    w_new_list = [np.asarray(m, dtype=np.float64) * d[None, :] for m in w_mats]
    max_w = max(float(np.max(np.abs(wm))) for wm in w_new_list)
    if not (np.all(np.isfinite(gamma_new)) and max_g < 0.9 * FP16_MAX and max_w < 0.9 * FP16_MAX):
        return norm_w, [np.asarray(m, dtype=np.float32) for m in w_mats], n_in_all
    gamma_f16 = checked_f16(gamma_new, f"{norm_full_key}.smooth")
    ctx.norm_overrides[norm_full_key] = np.ascontiguousarray(gamma_f16.astype(np.float32))
    g_f64 = gamma_f16.astype(np.float64)
    d_eff = norm_w.astype(np.float64) / np.where(np.abs(g_f64) > 0.0, g_f64, 1.0)
    d_eff = np.where((np.abs(g_f64) > 0.0) & np.isfinite(d_eff), d_eff, 1.0)
    n_in_scaled = checked_f16(x64 / d_eff[None, :], f"{norm_full_key}.smooth_x").astype(np.float32)
    w_scaled_out = [np.asarray(m, dtype=np.float64) * d_eff[None, :] for m in w_mats]
    return gamma_f16.astype(np.float32), [wm.astype(np.float32) for wm in w_scaled_out], n_in_scaled


def _linear(x: np.ndarray, w: np.ndarray, b: np.ndarray | None) -> np.ndarray:
    y = x.astype(np.float32) @ w.astype(np.float32).T
    if b is not None:
        y = y + b.astype(np.float32)[None, :]
    return y


def _slice_clips(mat_all: np.ndarray, clip_bounds: Sequence[tuple[int, int]]) -> list[np.ndarray]:
    return [mat_all[s:e] for s, e in clip_bounds]


def _frame_weights_for_clips(ctx: _GptqLayerContext) -> list[np.ndarray]:
    return [
        inv_residual_frame_weights(hc, cw) if ctx.jlens_weighting else np.full(hc.shape[0], cw, dtype=np.float64)
        for hc, cw in zip(ctx.h_clips, ctx.c_priors, strict=True)
    ]


def _solve_w4_matrix(
    ctx: _GptqLayerContext,
    op_label: str,
    w_f32: np.ndarray,
    hess_acc: StreamingHessian,
    *,
    has_bias: bool,
    row_weights: np.ndarray | None = None,
    group_rows_override: int | None = None,
    force_row_weights: bool = False,
    precomputed_moments: tuple[np.ndarray, np.ndarray, float, bool] | None = None,
    fixed_lut: np.ndarray | None = None,
) -> tuple[np.ndarray, float, float, np.ndarray]:
    from ane_weights.cohere.healing import solve_moment_gptq_w4

    if precomputed_moments is not None:
        cov_raw, mu, n_eff, cov_is_psd = precomputed_moments
    else:
        n_eff = hess_acc.kish_n_eff()
        cov_raw = hess_acc.covariance()
        mu = hess_acc.mean()
        cov_is_psd = False
    moment, mu_for_oas, cov_for_oas, cov_is_psd, use_oas = select_moment(
        cov_raw,
        mu,
        mode=ctx.mode,
        has_bias=has_bias,
        oas_shrink=ctx.oas_shrink,
        covariance_is_psd=cov_is_psd,
    )

    eff_rw = row_weights if (ctx.jlens_weighting or force_row_weights) else None
    base_op = op_label.split(".", 1)[0]
    op_tier = ctx.op_tiers.get(base_op)
    default_grp = (
        ctx.w1_group_rows
        if op_tier is PrecisionTier.W1_LUT
        else (ctx.w2_group_rows if op_tier is PrecisionTier.W2_LUT else ctx.group_rows)
    )
    eff_group_rows = default_grp if group_rows_override is None else int(group_rows_override)
    eff_centroids = (
        2
        if op_tier is PrecisionTier.W1_LUT
        else (4 if op_tier is PrecisionTier.W2_LUT else (8 if op_tier is PrecisionTier.W3_LUT else ctx.n_centroids))
    )
    w_q, mse_gptq, mse_rtn = solve_moment_gptq_w4(
        w_f32,
        moment,
        group_rows=eff_group_rows,
        n_centroids=eff_centroids,
        damp_rel=ctx.damp_rel,
        block_cols=ctx.block_cols,
        actorder=ctx.actorder,
        compute_rtn_baseline=ctx.compute_rtn_baseline,
        mean=mu_for_oas,
        covariance=cov_for_oas,
        covariance_is_psd=cov_is_psd,
        n_eff=n_eff,
        oas_shrink=use_oas,
        row_weights=eff_rw,
        balanced_lut=ctx.balanced_lut,
        fixed_lut=fixed_lut,
    )
    if not (np.all(np.isfinite(w_q)) and math.isfinite(mse_gptq)):
        raise ValueError(f"{op_label}: solve_moment_gptq_w4 produced non-finite output or MSE")
    if ctx.compute_rtn_baseline and not math.isfinite(mse_rtn):
        raise ValueError(f"{op_label}: solve_moment_gptq_w4 produced non-finite RTN MSE")
    return w_q, mse_gptq, mse_rtn, mu


def _solve_op(
    ctx: _GptqLayerContext,
    op_name: str,
    w_mat: np.ndarray,
    b_mat: np.ndarray | None,
    hess_acc: StreamingHessian | None,
    *,
    row_weights: np.ndarray | None = None,
    target_w_override: np.ndarray | None = None,
    precomputed_moments: tuple[np.ndarray, np.ndarray, float, bool] | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    from ane_weights.gptq import gptq_bias_correction

    tier = ctx.op_tiers[op_name]
    w_f32 = np.asarray(w_mat, dtype=np.float32).reshape(w_mat.shape[0], -1)
    if not np.all(np.isfinite(w_f32)):
        raise ValueError(f"{op_name}: weight matrix contains non-finite values")
    b_f32 = None if b_mat is None else np.asarray(b_mat, dtype=np.float32).reshape(-1)
    if b_f32 is not None and not np.all(np.isfinite(b_f32)):
        raise ValueError(f"{op_name}: bias vector contains non-finite values")

    if tier is PrecisionTier.FP16:
        b_prop = None if b_f32 is None else b_f32.astype(np.float16).astype(np.float32)
        return w_f32.astype(np.float16).astype(np.float32), b_prop
    if tier is PrecisionTier.Q8_CHANNEL:
        b_prop = None if b_f32 is None else b_f32.astype(np.float16).astype(np.float32)
        return simulate_q8_per_channel(w_f32), b_prop

    if hess_acc is None:
        raise RuntimeError(f"{op_name}: missing StreamingHessian for {tier.value} op")
    w_solve_base = w_f32 if target_w_override is None else np.asarray(target_w_override, dtype=np.float32)
    if tier is PrecisionTier.W4_LINEAR:
        w_q_f32, q_i8, sc_f16, mse_gptq, mse_rtn, mu = _solve_w4_linear_matrix(
            ctx,
            op_name,
            w_solve_base,
            hess_acc,
            has_bias=(b_f32 is not None),
            precomputed_moments=precomputed_moments,
        )
        if not isinstance(ctx.override_linear_ops, PackedW4LinearWeights):
            raise RuntimeError(f"{op_name}: expected PackedW4LinearWeights for W4_LINEAR")
        ctx.override_linear_ops.set_packed(op_name, q_i8, sc_f16)
        b_prop = None if b_f32 is None else checked_f16(b_f32, f"{op_name}.bias").astype(np.float32)
        if b_f32 is not None and ctx.bias_correction:
            b_out = gptq_bias_correction(w_f32, w_q_f32, b_f32, mu, weight_scale=1.0)
            b_out_f16 = checked_f16(b_out, f"{op_name}: FP16-rounded bias overflowed to non-finite")
            ctx.override_biases[op_name] = np.ascontiguousarray(b_out, dtype=np.float32)
            b_prop = b_out_f16.astype(np.float32)
        h_diag_e = np.maximum(np.diag(hess_acc.covariance() + np.outer(mu, mu)), 0.0)
        y_energy = float(np.sum((w_f32.astype(np.float64) ** 2) * h_diag_e[None, :]) / float(w_f32.shape[0]))
        op_rep_l: dict[str, float | int] = {
            "mse_gptq": float(mse_gptq),
            "rel_act_err": float(math.sqrt(max(mse_gptq, 0.0) / max(y_energy, 1e-30))),
            "tokens": int(hess_acc.n_tokens),
            "kish_n_eff": round(float(hess_acc.kish_n_eff()), 2),
        }
        if ctx.compute_rtn_baseline:
            op_rep_l["mse_rtn"] = float(mse_rtn)
            op_rep_l["mse_ratio"] = float(mse_gptq / max(mse_rtn, 1e-30))
        ctx.op_reports[op_name] = op_rep_l
        return w_q_f32, b_prop
    r_f16: np.ndarray | None = None
    eff_group_rows = (
        ctx.w1_group_rows
        if tier is PrecisionTier.W1_LUT
        else (ctx.w2_group_rows if tier is PrecisionTier.W2_LUT else ctx.group_rows)
    )
    eff_row_weights = row_weights
    force_rw = False
    if ctx.per_tensor_row_scale:
        out_c = int(w_f32.shape[0])
        h_diag_src = precomputed_moments[0] if precomputed_moments is not None else hess_acc.covariance()
        h_diag = np.diag(h_diag_src)
        r_f16 = compute_w4_row_scales_als(
            w_f32,
            h_diag,
            bias=b_f32,
            row_weights=(row_weights if ctx.jlens_weighting else None),
            name=op_name,
        )
        r64 = r_f16.astype(np.float64)
        w_solve = (w_solve_base.astype(np.float64) / r64[:, None]).astype(np.float32)
        if not np.all(np.isfinite(w_solve)):
            raise ValueError(f"{op_name}: row-scaled target weight contains non-finite values")
        r2 = r64 * r64
        if ctx.jlens_weighting and row_weights is not None:
            eff_row_weights = np.asarray(row_weights, dtype=np.float64) * r2
        else:
            eff_row_weights = r2
        eff_group_rows = out_c
        force_rw = True
    else:
        w_solve = w_solve_base
    w_q, mse_gptq, mse_rtn, mu = _solve_w4_matrix(
        ctx,
        op_name,
        w_solve,
        hess_acc,
        has_bias=(b_f32 is not None),
        row_weights=eff_row_weights,
        group_rows_override=eff_group_rows,
        force_row_weights=force_rw,
        precomputed_moments=precomputed_moments,
    )
    w_q_f16 = np.ascontiguousarray(checked_f16(w_q, f"{op_name}.weight"))
    eff_centroids = (
        2
        if tier is PrecisionTier.W1_LUT
        else (4 if tier is PrecisionTier.W2_LUT else (8 if tier is PrecisionTier.W3_LUT else ctx.n_centroids))
    )
    ctx.override_linear_ops.set_packed(
        op_name,
        w_q_f16,
        group_size=eff_group_rows,
        n_centroids=eff_centroids,
        row_scale=r_f16,
    )
    if r_f16 is not None:
        w_q_f32 = checked_f16(
            w_q_f16.astype(np.float64) * r_f16.astype(np.float64)[:, None], f"{op_name}.eff_weight"
        ).astype(np.float32)
    else:
        w_q_f32 = w_q_f16.astype(np.float32)
    b_prop = None if b_f32 is None else checked_f16(b_f32, f"{op_name}.bias").astype(np.float32)
    if b_f32 is not None and ctx.bias_correction:
        b_out = gptq_bias_correction(w_f32, w_q_f32, b_f32, mu, weight_scale=1.0)
        if not np.all(np.isfinite(b_out)):
            raise ValueError(f"{op_name}: bias correction produced non-finite values")
        b_out_f16 = checked_f16(b_out, f"{op_name}: FP16-rounded bias overflowed to non-finite")
        ctx.override_biases[op_name] = np.ascontiguousarray(b_out, dtype=np.float32)
        b_prop = b_out_f16.astype(np.float32)
    op_rep: dict[str, float | int] = {
        "mse_gptq": float(mse_gptq),
        "tokens": int(hess_acc.n_tokens),
        "kish_n_eff": round(float(hess_acc.kish_n_eff()), 2),
    }
    if ctx.compute_rtn_baseline:
        op_rep["mse_rtn"] = float(mse_rtn)
        op_rep["mse_ratio"] = float(mse_gptq / max(mse_rtn, 1e-30))
    ctx.op_reports[op_name] = op_rep
    return w_q_f32, b_prop


def _compute_gptaq_shifted_target(
    w_base: np.ndarray,
    hess_acc: StreamingHessian | None,
    cross_rx: np.ndarray | None,
    cross_w_tot: float,
    *,
    alpha: float,
) -> tuple[np.ndarray | None, tuple[np.ndarray, np.ndarray, float, bool] | None]:
    """Computes PSD-projected moments and Wiener-regularized GPTAQ weight target when cross-covariance exists."""
    from ane_weights.gptq import project_psd_symmetric

    if hess_acc is None or cross_rx is None or cross_w_tot <= 0.0:
        return None, None
    cov_p = project_psd_symmetric(hess_acc.covariance(), copy=False)
    mu_p = hess_acc.mean()
    neff_p = hess_acc.kish_n_eff()
    moments = (cov_p, mu_p, neff_p, True)
    target = apply_gptaq_teacher_shift(
        w_base,
        cross_rx / max(cross_w_tot, 1e-30),
        hess_acc,
        alpha=alpha,
        cov_raw=cov_p,
        mu=mu_p,
        n_eff=neff_p,
        cov_is_psd=True,
    )
    return target, moments


def _compute_cross_rx(
    h_teacher_all: np.ndarray,
    h_student_all: np.ndarray,
    x_student_all: np.ndarray,
    w_base: np.ndarray,
    b_f16: np.ndarray,
    dy_teacher_all: np.ndarray,
    fw_all: np.ndarray,
) -> tuple[np.ndarray, float]:
    dy_s0_all = _linear(x_student_all, w_base, b_f16).astype(np.float64)
    res_err_all = (dy_teacher_all - dy_s0_all) + 0.20 * (
        h_teacher_all.astype(np.float64) - h_student_all.astype(np.float64)
    )
    cross_rx = (res_err_all * fw_all[:, None]).T @ x_student_all.astype(np.float64)
    return cross_rx, float(np.sum(fw_all))


def _attn_forward_ctx(
    ctx: _GptqLayerContext,
    na: np.ndarray,
    wqkv_mat: np.ndarray,
    q_norm_w: np.ndarray,
    k_norm_w: np.ndarray,
    tag: str,
) -> np.ndarray:
    cfg = ctx.cfg
    gctx = ctx.gctx
    t_len = na.shape[0]
    qkv = checked_f16(_linear(na, wqkv_mat, None), f"{tag}_qkv").astype(np.float32)
    q = qkv[:, : cfg.enc_hidden].reshape(t_len, cfg.enc_heads, cfg.enc_head_dim).transpose(1, 0, 2)
    k = qkv[:, cfg.enc_hidden : 2 * cfg.enc_hidden].reshape(t_len, cfg.enc_heads, cfg.enc_head_dim).transpose(1, 0, 2)
    v = qkv[:, 2 * cfg.enc_hidden :].reshape(t_len, cfg.enc_heads, cfg.enc_head_dim).transpose(1, 0, 2)
    qh = gctx.apply_rope_f16(cohere_ane_rmsnorm(q, q_norm_w, eps_f16=gctx.eps_f16, guarded=False), t_len)
    kh = gctx.apply_rope_f16(cohere_ane_rmsnorm(k, k_norm_w, eps_f16=gctx.eps_f16, guarded=False), t_len)
    scores = (qh.astype(np.float64) * gctx.inv_sqrt_d) @ kh.astype(np.float64).transpose(0, 2, 1)
    scores -= np.max(scores, axis=-1, keepdims=True)
    exp_s = np.exp(scores)
    probs = exp_s / np.sum(exp_s, axis=-1, keepdims=True)
    return checked_f16(
        (probs @ v.astype(np.float64)).transpose(1, 0, 2).reshape(t_len, cfg.enc_hidden), f"{tag}_ctx"
    ).astype(np.float32)


def _run_swiglu_subblock(
    ctx: _GptqLayerContext,
    l_idx: int,
    ff_tag: str,
    norm_key: str,
    ff_key: str,
) -> None:
    cfg = ctx.cfg
    gctx = ctx.gctx
    weights = ctx.weights
    p = f"encoder.layers.{l_idx}."
    op_gu = f"l{l_idx}_{ff_tag}_gu"
    op_down = f"l{l_idx}_{ff_tag}_down"
    norm_w = weights[p + norm_key]

    gu_w = np.concatenate([weights[p + f"{ff_key}.gate_proj.weight"], weights[p + f"{ff_key}.up_proj.weight"]], axis=0)
    gu_b = np.concatenate([weights[p + f"{ff_key}.gate_proj.bias"], weights[p + f"{ff_key}.up_proj.bias"]], axis=0)
    down_w = weights[p + f"{ff_key}.down_proj.weight"] * gctx.ff_down_weight_scale
    down_b = weights[p + f"{ff_key}.down_proj.bias"] * gctx.ff_res_scale
    gu_w_f16 = checked_f16(gu_w, f"{op_gu}.weight").astype(np.float32)
    gu_b_f16 = checked_f16(gu_b, f"{op_gu}.bias").astype(np.float32)
    down_w_f16 = checked_f16(down_w, f"{op_down}.weight").astype(np.float32)
    down_b_f16 = checked_f16(down_b, f"{op_down}.bias").astype(np.float32)

    h_all = np.concatenate(ctx.h_clips, axis=0)
    st_sc = cohere_ane_rmsnorm_static_scale(cfg, l_idx) if gctx.static_rmsnorm else None
    n_in_all = cohere_ane_rmsnorm(h_all, norm_w, eps_f16=gctx.eps_f16, guarded=gctx.guarded, static_scale=st_sc)
    n_in_clips = _slice_clips(n_in_all, ctx.clip_bounds)
    fw_clips = _frame_weights_for_clips(ctx)
    fw_all = np.concatenate(fw_clips, axis=0)

    hess_gu = StreamingHessian(cfg.enc_hidden) if ctx.op_tiers[op_gu] in _W4_QUANT_TIERS else None
    if hess_gu is not None and ctx.smooth_alpha > 0.0 and ctx.op_tiers[op_gu] is PrecisionTier.W4_LINEAR:
        norm_w, [gu_w_sm], n_in_all = _maybe_smooth_rmsnorm(ctx, p + norm_key, norm_w, [gu_w], n_in_all, fw_all)
        gu_w = gu_w_sm
        gu_w_f16 = checked_f16(gu_w, f"{op_gu}.weight").astype(np.float32)
        n_in_clips = _slice_clips(n_in_all, ctx.clip_bounds)
    rw_gu: np.ndarray | None = None
    if hess_gu is not None:
        down_col_e = np.sum((ctx.res_chan_w[:, None] ** 2) * (down_w.astype(np.float64) ** 2), axis=0)
        hess_gu.update_batch(n_in_clips, fw_clips)
        if ctx.jlens_weighting:
            w_tot = float(np.sum(fw_all))
            if w_tot > 0.0:
                gu_pre = _linear(n_in_all, gu_w_f16, gu_b_f16).astype(np.float64)
                g_pre = np.clip(gu_pre[:, : cfg.enc_ffn], -60.0, 60.0)
                u_pre = gu_pre[:, cfg.enc_ffn :] * float(gctx.inv_swiglu_gauge)
                sig_g = 1.0 / (1.0 + np.exp(-g_pre))
                silu_g = g_pre * sig_g
                dsilu_g = sig_g * (1.0 + g_pre * (1.0 - sig_g))
                gate_j_acc = fw_all @ ((dsilu_g * u_pre) ** 2)
                up_j_acc = fw_all @ ((silu_g * float(gctx.inv_swiglu_gauge)) ** 2)
                del gu_pre, g_pre, u_pre, sig_g, silu_g, dsilu_g
                rw_gate = normalize_bounded_row_weights(np.sqrt((gate_j_acc / w_tot) * down_col_e))
                rw_up = normalize_bounded_row_weights(np.sqrt((up_j_acc / w_tot) * down_col_e))
                rw_gu = np.concatenate([rw_gate, rw_up], axis=0)
    w_gu_q, b_gu_q = _solve_op(ctx, op_gu, gu_w, gu_b, hess_gu, row_weights=rw_gu)
    del hess_gu

    gu_all = checked_f16(_linear(n_in_all, w_gu_q, b_gu_q), f"{op_gu}_out").astype(np.float32)
    ug_all = checked_f16(gu_all[:, cfg.enc_ffn :] * gctx.inv_swiglu_gauge, f"{op_down}_ug").astype(np.float32)
    mid_all = checked_f16(silu_np(gu_all[:, : cfg.enc_ffn]) * ug_all, f"{op_down}_mid").astype(np.float32)
    del gu_all, ug_all
    mid_clips = _slice_clips(mid_all, ctx.clip_bounds)

    hess_down = StreamingHessian(cfg.enc_ffn) if ctx.op_tiers[op_down] in _W4_QUANT_TIERS else None
    cross_rx: np.ndarray | None = None
    cross_w_tot = 0.0
    if ctx.use_gptaq:
        ht_all = np.concatenate(ctx.h_teacher, axis=0)
        nt_in_all = cohere_ane_rmsnorm(ht_all, norm_w, eps_f16=gctx.eps_f16, guarded=gctx.guarded, static_scale=st_sc)
        gu_t_all = checked_f16(_linear(nt_in_all, gu_w_f16, gu_b_f16), f"{op_gu}_t").astype(np.float32)
        ug_t_all = checked_f16(gu_t_all[:, cfg.enc_ffn :] * gctx.inv_swiglu_gauge, f"{op_down}_ugt").astype(np.float32)
        mid_t_all = checked_f16(silu_np(gu_t_all[:, : cfg.enc_ffn]) * ug_t_all, f"{op_down}_midt").astype(np.float32)
        del nt_in_all, gu_t_all, ug_t_all
        dy_t_all = _linear(mid_t_all, down_w_f16, down_b_f16).astype(np.float64)
        del mid_t_all
        if hess_down is not None:
            cross_rx, cross_w_tot = _compute_cross_rx(ht_all, h_all, mid_all, down_w, down_b_f16, dy_t_all, fw_all)
        ht_next_all = checked_f16(ht_all.astype(np.float64) + dy_t_all, f"{op_down}_tres").astype(np.float32)
        del ht_all, dy_t_all
        for idx, (s, e) in enumerate(ctx.clip_bounds):
            ctx.h_teacher[idx] = ht_next_all[s:e]

    if hess_down is not None:
        hess_down.update_batch(mid_clips, fw_clips)
    down_target, down_moments = _compute_gptaq_shifted_target(
        down_w, hess_down, cross_rx, cross_w_tot, alpha=ctx.gptaq_alpha
    )
    w_down_q, b_down_q = _solve_op(
        ctx,
        op_down,
        down_w,
        down_b,
        hess_down,
        row_weights=ctx.res_chan_w,
        target_w_override=down_target,
        precomputed_moments=down_moments,
    )
    del hess_down, n_in_clips, down_moments

    h_next_all = checked_f16(
        h_all.astype(np.float64) + _linear(mid_all, w_down_q, b_down_q).astype(np.float64),
        f"l{l_idx}_{ff_tag}_res",
    ).astype(np.float32)
    del h_all, mid_all, mid_clips
    for idx, (s, e) in enumerate(ctx.clip_bounds):
        ctx.h_clips[idx] = h_next_all[s:e]


def _run_attention_subblock(ctx: _GptqLayerContext, l_idx: int) -> None:
    cfg = ctx.cfg
    gctx = ctx.gctx
    weights = ctx.weights
    p = f"encoder.layers.{l_idx}."
    op_qkv = f"l{l_idx}_qkv"
    op_ao = f"l{l_idx}_att_out"
    norm_att_w = weights[p + "norm_self_att.weight"]
    w_q = weights[p + "self_attn.linear_q.weight"]
    w_k = weights[p + "self_attn.linear_k.weight"]
    w_v = weights[p + "self_attn.linear_v.weight"]
    qk_lift = qk_subnormal_lift_scale(w_q, w_k)
    wq_lifted = (w_q * qk_lift).astype(np.float32)
    wk_lifted = (w_k * qk_lift).astype(np.float32)
    wv_f32 = w_v.astype(np.float32)
    qkv_w = np.concatenate([wq_lifted, wk_lifted, wv_f32], axis=0)
    qkv_w_f16 = checked_f16(qkv_w, f"{op_qkv}.weight").astype(np.float32)
    q_norm_w = weights[p + "self_attn.q_norm.weight"]
    k_norm_w = weights[p + "self_attn.k_norm.weight"]
    ao_w = weights[p + "self_attn.linear_out.weight"] * gctx.att_res_scale
    ao_b = weights[p + "self_attn.linear_out.bias"] * gctx.att_res_scale
    ao_w_f16 = checked_f16(ao_w, f"{op_ao}.weight").astype(np.float32)
    ao_b_f16 = checked_f16(ao_b, f"{op_ao}.bias").astype(np.float32)

    h_att_all = np.concatenate(ctx.h_clips, axis=0)
    st_sc = cohere_ane_rmsnorm_static_scale(cfg, l_idx) if gctx.static_rmsnorm else None
    na_all = cohere_ane_rmsnorm(h_att_all, norm_att_w, eps_f16=gctx.eps_f16, guarded=gctx.guarded, static_scale=st_sc)
    na_clips = _slice_clips(na_all, ctx.clip_bounds)
    fw_att_clips = _frame_weights_for_clips(ctx)

    _qkv_grp = (
        ctx.w1_group_rows
        if ctx.op_tiers[op_qkv] is PrecisionTier.W1_LUT
        else (ctx.w2_group_rows if ctx.op_tiers[op_qkv] is PrecisionTier.W2_LUT else ctx.group_rows)
    )
    if (
        ctx.op_tiers[op_qkv] in _W4_QUANT_TIERS
        and ctx.jlens_weighting
        and ctx.split_qkv_fisher
        and (
            ctx.op_tiers[op_qkv] is PrecisionTier.W4_LINEAR
            or ctx.per_tensor_row_scale
            or (cfg.enc_hidden % _qkv_grp == 0)
        )
    ):
        if ctx.op_tiers[op_qkv] is PrecisionTier.W4_LINEAR and ctx.smooth_alpha > 0.0:
            fw_att_sm = np.concatenate(fw_att_clips, axis=0)
            norm_att_w, [wq_lifted, wk_lifted, wv_f32], na_all = _maybe_smooth_rmsnorm(
                ctx, p + "norm_self_att.weight", norm_att_w, [wq_lifted, wk_lifted, wv_f32], na_all, fw_att_sm
            )
            qkv_w = np.concatenate([wq_lifted, wk_lifted, wv_f32], axis=0)
            qkv_w_f16 = checked_f16(qkv_w, f"{op_qkv}.weight").astype(np.float32)
            na_clips = _slice_clips(na_all, ctx.clip_bounds)
        need_hess_k = bool(
            ctx.op_tiers[op_qkv] is PrecisionTier.W4_LINEAR
            or ctx.wk_obc
            or ctx.wk_use_col_weights
            or ctx.compute_rtn_baseline
        )
        wq_list: list[np.ndarray] = []
        wk_list: list[np.ndarray] = []
        wv_list: list[np.ndarray] = []
        hess_q = StreamingHessian(cfg.enc_hidden)
        hess_k = StreamingHessian(cfg.enc_hidden) if need_hess_k else None
        hess_v = StreamingHessian(cfg.enc_hidden)
        q_head_curv = np.zeros(cfg.enc_heads, dtype=np.float64)
        k_head_curv = np.zeros(cfg.enc_heads, dtype=np.float64)
        w_q_tot = 0.0
        w_k_tot = 0.0
        wq64 = wq_lifted.astype(np.float64)
        wk64 = wk_lifted.astype(np.float64)
        for na, hc, cw in zip(na_clips, ctx.h_clips, ctx.c_priors, strict=True):
            t_len = na.shape[0]
            na64 = na.astype(np.float64)
            psi = inv_residual_frame_weights(hc, 1.0)
            q_pre = (na64 @ wq64.T).reshape(t_len, cfg.enc_heads, cfg.enc_head_dim)
            k_pre = (na64 @ wk64.T).reshape(t_len, cfg.enc_heads, cfg.enc_head_dim)
            ms_q = np.mean(q_pre * q_pre, axis=-1) + gctx.eps_f16  # [T, H]

            qh = gctx.apply_rope_f16(
                cohere_ane_rmsnorm(q_pre.transpose(1, 0, 2), q_norm_w, eps_f16=gctx.eps_f16, guarded=False), t_len
            ).astype(np.float64)
            kh = gctx.apply_rope_f16(
                cohere_ane_rmsnorm(k_pre.transpose(1, 0, 2), k_norm_w, eps_f16=gctx.eps_f16, guarded=False), t_len
            ).astype(np.float64)
            scores = (qh * gctx.inv_sqrt_d) @ kh.transpose(0, 2, 1)
            scores -= np.max(scores, axis=-1, keepdims=True)
            exp_s = np.exp(scores)
            probs = exp_s / np.sum(exp_s, axis=-1, keepdims=True)  # [H, T, T]

            kn2 = np.mean(kh * kh, axis=-1)  # [H, T]
            k_bar = probs @ kh  # [H, T, hd]
            tau_q = np.maximum(1e-4, np.sum(probs * kn2[:, None, :], axis=-1) - np.mean(k_bar * k_bar, axis=-1))
            fq_th = psi[:, None] * (tau_q.T / ms_q)  # [T, H]
            fq_raw = np.mean(fq_th, axis=-1)
            fq_med = max(float(np.median(fq_raw)), 1e-12)
            wq_list.append(float(cw) * np.clip(fq_raw / fq_med, 0.15, 6.0))
            q_head_curv += np.sum(fq_th, axis=0) * float(cw)
            w_q_tot += float(t_len) * float(cw)

            if hess_k is not None:
                ms_k = np.mean(k_pre * k_pre, axis=-1) + gctx.eps_f16  # [T, H]
                qn2 = np.mean(qh * qh, axis=-1)  # [H, T]
                p_var = probs * (1.0 - probs)  # [H, T, T]
                q_sens = qn2 * psi[None, :]  # [H, T]
                sk_hu = (q_sens[:, None, :] @ p_var)[:, 0, :]  # [H, T] BLAS GEMV instead of einsum
                fk_uh = np.maximum(sk_hu.T, 1e-6) / ms_k  # [T, H]
                fk_raw = np.mean(fk_uh, axis=-1)
                fk_med = max(float(np.median(fk_raw)), 1e-12)
                wk_list.append(float(cw) * np.clip(fk_raw / fk_med, 1e-4, 8.0))
                k_head_curv += np.sum(fk_uh, axis=0) * float(cw)
                w_k_tot += float(t_len) * float(cw)

            p_sq = probs * probs
            fv_hu = np.sum(psi[None, :, None] * p_sq, axis=1)  # [H, T]
            fv_raw = np.maximum(np.mean(fv_hu, axis=0), 1e-5)
            fv_med = max(float(np.median(fv_raw)), 1e-12)
            wv_list.append(float(cw) * np.clip(fv_raw / fv_med, 0.20, 8.0))

        hess_q.update_batch(na_clips, wq_list)
        if hess_k is not None:
            hess_k.update_batch(na_clips, wk_list)
        hess_v.update_batch(na_clips, wv_list)

        qn_abs = np.abs(q_norm_w.astype(np.float64))
        kn_abs = np.abs(k_norm_w.astype(np.float64))
        rw_q = normalize_bounded_row_weights(
            (np.sqrt(q_head_curv / max(w_q_tot, 1e-12))[:, None] * qn_abs[None, :]).reshape(cfg.enc_hidden)
        )
        rw_k = (
            normalize_bounded_row_weights(
                (np.sqrt(k_head_curv / max(w_k_tot, 1e-12))[:, None] * kn_abs[None, :]).reshape(cfg.enc_hidden)
            )
            if hess_k is not None
            else None
        )
        rw_v = normalize_bounded_row_weights(
            np.sqrt(np.sum((ctx.res_chan_w[:, None] ** 2) * (ao_w.astype(np.float64) ** 2), axis=0))
        )

        qkv_tier = ctx.op_tiers[op_qkv]
        eff_qkv_group_rows = (
            ctx.w1_group_rows
            if qkv_tier is PrecisionTier.W1_LUT
            else (ctx.w2_group_rows if qkv_tier is PrecisionTier.W2_LUT else ctx.group_rows)
        )
        eff_qkv_centroids = (
            2
            if qkv_tier is PrecisionTier.W1_LUT
            else (
                4 if qkv_tier is PrecisionTier.W2_LUT else (8 if qkv_tier is PrecisionTier.W3_LUT else ctx.n_centroids)
            )
        )
        r_qkv_f16: np.ndarray | None = None
        c_shared_f16: np.ndarray | None = None
        r_q: np.ndarray | None = None
        r_k: np.ndarray | None = None
        r_v: np.ndarray | None = None
        if ctx.per_tensor_row_scale:
            h_dim = cfg.enc_hidden
            rw_qkv_comb = np.concatenate(
                [rw_q, rw_k if rw_k is not None else np.ones(h_dim, dtype=np.float64), rw_v], axis=0
            )
            h_diag_qkv = 0.5 * (np.diag(hess_q.covariance()) + np.diag(hess_v.covariance()))
            r_qkv_f16, c_shared_f16 = compute_w4_row_scales_als(
                qkv_w,
                h_diag_qkv,
                row_weights=(rw_qkv_comb if ctx.jlens_weighting else None),
                n_centroids=eff_qkv_centroids,
                name=op_qkv,
                return_lut=True,
            )
            r64_qkv = r_qkv_f16.astype(np.float64)
            r_q = r64_qkv[:h_dim]
            r_k = r64_qkv[h_dim : 2 * h_dim]
            r_v = r64_qkv[2 * h_dim :]
            wq_solve = (wq_lifted.astype(np.float64) / r_q[:, None]).astype(np.float32)
            wk_solve = (wk_lifted.astype(np.float64) / r_k[:, None]).astype(np.float32)
            wv_solve = (wv_f32.astype(np.float64) / r_v[:, None]).astype(np.float32)
            eff_rw_q = (rw_q * r_q * r_q) if ctx.jlens_weighting else (r_q * r_q)
            eff_rw_k = ((rw_k * r_k * r_k) if (ctx.jlens_weighting and rw_k is not None) else (r_k * r_k))
            eff_rw_v = (rw_v * r_v * r_v) if ctx.jlens_weighting else (r_v * r_v)
            solve_grp_qkv = h_dim
            force_rw_qkv = True
        else:
            wq_solve = wq_lifted
            wk_solve = wk_lifted
            wv_solve = wv_f32
            eff_rw_q = rw_q
            eff_rw_k = rw_k
            eff_rw_v = rw_v
            solve_grp_qkv = eff_qkv_group_rows
            force_rw_qkv = False

        if qkv_tier is PrecisionTier.W4_LINEAR:
            if hess_k is None or not isinstance(ctx.override_linear_ops, PackedW4LinearWeights):
                raise RuntimeError(f"{op_qkv}: missing hess_k or PackedW4LinearWeights for W4_LINEAR")
            wq_q, qq_i8, sq_f16, mse_gq, mse_rq, mu_q = _solve_w4_linear_matrix(
                ctx, f"{op_qkv}.q", wq_lifted, hess_q, has_bias=False
            )
            wk_q, qk_i8, sk_f16, mse_gk, mse_rk, mu_k = _solve_w4_linear_matrix(
                ctx, f"{op_qkv}.k", wk_lifted, hess_k, has_bias=False
            )
            wv_q, qv_i8, sv_f16, mse_gv, mse_rv, mu_v = _solve_w4_linear_matrix(
                ctx, f"{op_qkv}.v", wv_f32, hess_v, has_bias=False
            )
            qkv_i8 = np.concatenate([qq_i8, qk_i8, qv_i8], axis=0)
            qkv_sc = np.concatenate([sq_f16, sk_f16, sv_f16], axis=0)
            ctx.override_linear_ops.set_packed(op_qkv, qkv_i8, qkv_sc)
            w_qkv_q = np.concatenate([wq_q, wk_q, wv_q], axis=0)
            mse_gptq_avg = float((mse_gq + mse_gk + mse_gv) / 3.0)
            h_dq = np.maximum(np.diag(hess_q.covariance() + np.outer(mu_q, mu_q)), 0.0)
            h_dk = np.maximum(np.diag(hess_k.covariance() + np.outer(mu_k, mu_k)), 0.0)
            h_dv = np.maximum(np.diag(hess_v.covariance() + np.outer(mu_v, mu_v)), 0.0)
            eq = float(np.sum((wq_lifted.astype(np.float64) ** 2) * h_dq[None, :]) / float(cfg.enc_hidden))
            ek = float(np.sum((wk_lifted.astype(np.float64) ** 2) * h_dk[None, :]) / float(cfg.enc_hidden))
            ev = float(np.sum((wv_f32.astype(np.float64) ** 2) * h_dv[None, :]) / float(cfg.enc_hidden))
            y_e_qkv = max((eq + ek + ev) / 3.0, 1e-30)
            op_rep_ql: dict[str, float | int] = {
                "mse_gptq": mse_gptq_avg,
                "rel_act_err": float(math.sqrt(max(mse_gptq_avg, 0.0) / y_e_qkv)),
                "tokens": int(hess_q.n_tokens),
                "kish_n_eff": round(float(min(hess_q.kish_n_eff(), hess_k.kish_n_eff(), hess_v.kish_n_eff())), 2),
            }
            if ctx.compute_rtn_baseline:
                mse_rtn_avg = float((mse_rq + mse_rk + mse_rv) / 3.0)
                op_rep_ql["mse_rtn"] = mse_rtn_avg
                op_rep_ql["mse_ratio"] = float(mse_gptq_avg / max(mse_rtn_avg, 1e-30))
            ctx.op_reports[op_qkv] = op_rep_ql
            del hess_q, hess_k, hess_v
        else:
            wq_q, mse_gq, mse_rq, _ = _solve_w4_matrix(
                ctx,
                f"{op_qkv}.q",
                wq_solve,
                hess_q,
                has_bias=False,
                row_weights=eff_rw_q,
                group_rows_override=solve_grp_qkv,
                force_row_weights=force_rw_qkv,
                fixed_lut=c_shared_f16,
            )
            if ctx.wk_obc:
                if hess_k is None:
                    raise RuntimeError(f"{op_qkv}.k: missing StreamingHessian for wk_obc=True")
                wk_q, mse_gk, mse_rk, _ = _solve_w4_matrix(
                    ctx,
                    f"{op_qkv}.k",
                    wk_solve,
                    hess_k,
                    has_bias=False,
                    row_weights=eff_rw_k,
                    group_rows_override=solve_grp_qkv,
                    force_row_weights=force_rw_qkv,
                    fixed_lut=c_shared_f16,
                )
            else:
                from ane_weights.gptq import batched_greedy_d2_kmeans_1d_fp16, quantize_groups_to_sorted_lut

                sm_k: np.ndarray | None = None
                if hess_k is not None:
                    sm_k, _ = hess_k.moments()
                    sm_k = 0.5 * (sm_k + sm_k.T)
                wk64_mat = wk_solve.astype(np.float64)
                if c_shared_f16 is not None:
                    wk_q64 = quantize_groups_to_sorted_lut(wk64_mat, c_shared_f16.astype(np.float64), cfg.enc_hidden)
                    wk_q = wk_q64.astype(np.float16).astype(np.float32)
                else:
                    n_grp_k = cfg.enc_hidden // eff_qkv_group_rows
                    if ctx.wk_use_col_weights:
                        if sm_k is None or rw_k is None:
                            raise RuntimeError(f"{op_qkv}.k: missing sm_k/rw_k for wk_use_col_weights=True")
                        dk_diag = np.maximum(np.diag(sm_k), 0.0)
                        dk_max = float(np.max(dk_diag)) if dk_diag.size else 0.0
                        cw_k = np.maximum(dk_diag / dk_max, 1e-12) if dk_max > 0.0 else np.ones(cfg.enc_hidden)
                        rw_k_2d = rw_k.reshape(n_grp_k, eff_qkv_group_rows) if ctx.jlens_weighting else None
                    else:
                        cw_k = np.ones(cfg.enc_hidden, dtype=np.float64)
                        rw_k_2d = None
                    c_wk = batched_greedy_d2_kmeans_1d_fp16(
                        wk64_mat.reshape(n_grp_k, eff_qkv_group_rows, cfg.enc_hidden),
                        cw_k,
                        row_weights=rw_k_2d,
                        n_centroids=eff_qkv_centroids,
                    )
                    wk_q64 = quantize_groups_to_sorted_lut(wk64_mat, c_wk, eff_qkv_group_rows)
                    wk_q = wk_q64.astype(np.float16).astype(np.float32)
                if sm_k is not None:
                    diff_gk = wk64_mat - wk_q.astype(np.float64)
                    mse_gk = float(max(0.0, np.sum((diff_gk @ sm_k) * diff_gk) / float(cfg.enc_hidden)))
                else:
                    mse_gk = float("nan")
                if ctx.compute_rtn_baseline:
                    if sm_k is None:
                        raise RuntimeError(f"{op_qkv}.k: missing sm_k for compute_rtn_baseline=True")
                    if c_shared_f16 is not None:
                        diff_rk = wk64_mat - quantize_groups_to_sorted_lut(
                            wk64_mat, c_shared_f16.astype(np.float64), cfg.enc_hidden
                        )
                    else:
                        n_grp_k = cfg.enc_hidden // eff_qkv_group_rows
                        c_rk = batched_greedy_d2_kmeans_1d_fp16(
                            wk64_mat.reshape(n_grp_k, eff_qkv_group_rows, cfg.enc_hidden),
                            np.ones(cfg.enc_hidden, dtype=np.float64),
                            n_centroids=eff_qkv_centroids,
                        )
                        diff_rk = wk64_mat - quantize_groups_to_sorted_lut(wk64_mat, c_rk, eff_qkv_group_rows)
                    mse_rk = float(max(0.0, np.sum((diff_rk @ sm_k) * diff_rk) / float(cfg.enc_hidden)))
                else:
                    mse_rk = float("nan")
            wv_q, mse_gv, mse_rv, _ = _solve_w4_matrix(
                ctx,
                f"{op_qkv}.v",
                wv_solve,
                hess_v,
                has_bias=False,
                row_weights=eff_rw_v,
                group_rows_override=solve_grp_qkv,
                force_row_weights=force_rw_qkv,
                fixed_lut=c_shared_f16,
            )
            w_qkv_raw = np.concatenate([wq_q, wk_q, wv_q], axis=0)
            w_qkv_f16 = np.ascontiguousarray(checked_f16(w_qkv_raw, f"{op_qkv}.weight"))
            if r_qkv_f16 is not None:
                uniq_qkv = int(np.unique(np.where(w_qkv_f16 == np.float16(0.0), np.float16(0.0), w_qkv_f16)).size)
                if uniq_qkv > eff_qkv_centroids:
                    raise ValueError(
                        f"{op_qkv}: per-tensor split QKV produced {uniq_qkv} unique FP16 values > {eff_qkv_centroids}"
                    )
                ctx.override_linear_ops.set_packed(
                    op_qkv,
                    w_qkv_f16,
                    group_size=3 * cfg.enc_hidden,
                    n_centroids=eff_qkv_centroids,
                    row_scale=r_qkv_f16,
                )
                w_qkv_q = checked_f16(
                    w_qkv_f16.astype(np.float64) * r_qkv_f16.astype(np.float64)[:, None], f"{op_qkv}.eff_weight"
                ).astype(np.float32)
            else:
                ctx.override_linear_ops.set_packed(
                    op_qkv, w_qkv_f16, group_size=eff_qkv_group_rows, n_centroids=eff_qkv_centroids
                )
                w_qkv_q = w_qkv_f16.astype(np.float32)
            if hess_k is not None:
                mse_gptq_avg = float((mse_gq + mse_gk + mse_gv) / 3.0)
                min_kish = float(min(hess_q.kish_n_eff(), hess_k.kish_n_eff(), hess_v.kish_n_eff()))
            else:
                mse_gptq_avg = float((mse_gq + mse_gv) / 2.0)
                min_kish = float(min(hess_q.kish_n_eff(), hess_v.kish_n_eff()))
            op_rep_qkv: dict[str, float | int] = {
                "mse_gptq": mse_gptq_avg,
                "tokens": int(hess_q.n_tokens),
                "kish_n_eff": round(min_kish, 2),
            }
            if hess_k is None:
                op_rep_qkv["wk_hessian_skipped"] = True
            if ctx.compute_rtn_baseline:
                mse_rtn_avg = float((mse_rq + mse_rk + mse_rv) / 3.0)
                op_rep_qkv["mse_rtn"] = mse_rtn_avg
                op_rep_qkv["mse_ratio"] = float(mse_gptq_avg / max(mse_rtn_avg, 1e-30))
            ctx.op_reports[op_qkv] = op_rep_qkv
            del hess_q, hess_k, hess_v
    else:
        hess_qkv = StreamingHessian(cfg.enc_hidden) if ctx.op_tiers[op_qkv] in _W4_QUANT_TIERS else None
        if hess_qkv is not None and ctx.smooth_alpha > 0.0 and ctx.op_tiers[op_qkv] is PrecisionTier.W4_LINEAR:
            fw_att_sm = np.concatenate(fw_att_clips, axis=0)
            norm_att_w, [qkv_w_sm], na_all = _maybe_smooth_rmsnorm(
                ctx, p + "norm_self_att.weight", norm_att_w, [qkv_w], na_all, fw_att_sm
            )
            qkv_w = qkv_w_sm
            qkv_w_f16 = checked_f16(qkv_w, f"{op_qkv}.weight").astype(np.float32)
            na_clips = _slice_clips(na_all, ctx.clip_bounds)
        rw_qkv: np.ndarray | None = None
        if hess_qkv is not None:
            hess_qkv.update_batch(na_clips, fw_att_clips)
            if ctx.jlens_weighting:
                fw_att_all_qkv = np.concatenate(fw_att_clips, axis=0)
                w_tot_qkv = float(np.sum(fw_att_all_qkv))
                if w_tot_qkv > 0.0:
                    na64_all = na_all.astype(np.float64)
                    qp = (na64_all @ wq_lifted.astype(np.float64).T).reshape(-1, cfg.enc_heads, cfg.enc_head_dim)
                    kp = (na64_all @ wk_lifted.astype(np.float64).T).reshape(-1, cfg.enc_heads, cfg.enc_head_dim)
                    inv_ms_q_acc = fw_att_all_qkv @ (1.0 / (np.mean(qp * qp, axis=-1) + gctx.eps_f16))
                    inv_ms_k_acc = fw_att_all_qkv @ (1.0 / (np.mean(kp * kp, axis=-1) + gctx.eps_f16))
                    del na64_all, qp, kp
                    qn_abs = np.abs(q_norm_w.astype(np.float64))
                    kn_abs = np.abs(k_norm_w.astype(np.float64))
                    rw_q = normalize_bounded_row_weights(
                        (np.sqrt(inv_ms_q_acc / w_tot_qkv)[:, None] * qn_abs[None, :]).reshape(cfg.enc_hidden)
                    )
                    rw_k = normalize_bounded_row_weights(
                        (np.sqrt(inv_ms_k_acc / w_tot_qkv)[:, None] * kn_abs[None, :]).reshape(cfg.enc_hidden)
                    )
                    rw_v = normalize_bounded_row_weights(
                        np.sqrt(np.sum((ctx.res_chan_w[:, None] ** 2) * (ao_w.astype(np.float64) ** 2), axis=0))
                    )
                    rw_qkv = np.concatenate([rw_q, rw_k, rw_v], axis=0)
        w_qkv_q, _ = _solve_op(ctx, op_qkv, qkv_w, None, hess_qkv, row_weights=rw_qkv)
        del hess_qkv

    ctx_clips = [_attn_forward_ctx(ctx, na, w_qkv_q, q_norm_w, k_norm_w, f"l{l_idx}") for na in na_clips]
    ctx_all = np.concatenate(ctx_clips, axis=0)
    hess_ao = StreamingHessian(cfg.enc_hidden) if ctx.op_tiers[op_ao] in _W4_QUANT_TIERS else None
    cross_ao: np.ndarray | None = None
    cross_ao_wtot = 0.0
    if ctx.use_gptaq:
        ht_att_all = np.concatenate(ctx.h_teacher, axis=0)
        na_t_all = cohere_ane_rmsnorm(
            ht_att_all, norm_att_w, eps_f16=gctx.eps_f16, guarded=gctx.guarded, static_scale=st_sc
        )
        ctx_t_all = np.concatenate(
            [
                _attn_forward_ctx(ctx, na_t_all[s:e], qkv_w_f16, q_norm_w, k_norm_w, f"l{l_idx}_t")
                for s, e in ctx.clip_bounds
            ],
            axis=0,
        )
        del na_t_all
        dy_t_att = _linear(ctx_t_all, ao_w_f16, ao_b_f16).astype(np.float64)
        del ctx_t_all
        if hess_ao is not None:
            fw_att_all = np.concatenate(fw_att_clips, axis=0)
            cross_ao, cross_ao_wtot = _compute_cross_rx(
                ht_att_all, h_att_all, ctx_all, ao_w, ao_b_f16, dy_t_att, fw_att_all
            )
            del fw_att_all
        ht_att_next = checked_f16(ht_att_all.astype(np.float64) + dy_t_att, f"l{l_idx}_att_tres").astype(np.float32)
        del ht_att_all, dy_t_att
        for idx, (s, e) in enumerate(ctx.clip_bounds):
            ctx.h_teacher[idx] = ht_att_next[s:e]

    if hess_ao is not None:
        hess_ao.update_batch(ctx_clips, fw_att_clips)
    ao_target, ao_moments = _compute_gptaq_shifted_target(ao_w, hess_ao, cross_ao, cross_ao_wtot, alpha=ctx.gptaq_alpha)
    w_ao_q, b_ao_q = _solve_op(
        ctx,
        op_ao,
        ao_w,
        ao_b,
        hess_ao,
        row_weights=ctx.res_chan_w,
        target_w_override=ao_target,
        precomputed_moments=ao_moments,
    )
    del hess_ao, na_clips, na_all, ao_moments
    h_after_att_all = checked_f16(
        h_att_all.astype(np.float64) + _linear(ctx_all, w_ao_q, b_ao_q).astype(np.float64),
        f"l{l_idx}_att_res",
    ).astype(np.float32)
    del h_att_all, ctx_all, ctx_clips
    for idx, (s, e) in enumerate(ctx.clip_bounds):
        ctx.h_clips[idx] = h_after_att_all[s:e]


def _run_conv_subblock(ctx: _GptqLayerContext, l_idx: int) -> None:
    cfg = ctx.cfg
    gctx = ctx.gctx
    weights = ctx.weights
    p = f"encoder.layers.{l_idx}."
    op_pw1 = f"l{l_idx}_pw1"
    op_pw2 = f"l{l_idx}_pw2"
    norm_conv_w = weights[p + "norm_conv.weight"]
    pw1_w = weights[p + "conv.pointwise_conv1.weight"].reshape(2 * cfg.enc_hidden, cfg.enc_hidden)
    pw1_b = weights[p + "conv.pointwise_conv1.bias"]
    pw1_w_f16 = checked_f16(pw1_w, f"{op_pw1}.weight").astype(np.float32)
    pw1_b_f16 = checked_f16(pw1_b, f"{op_pw1}.bias").astype(np.float32)
    dw_w, dw_b = fold_depthwise_bn(
        weights[p + "conv.depthwise_conv.weight"],
        weights.get(p + "conv.depthwise_conv.bias"),
        weights[p + "conv.batch_norm.weight"],
        weights[p + "conv.batch_norm.bias"],
        weights[p + "conv.batch_norm.running_mean"],
        weights[p + "conv.batch_norm.running_var"],
    )
    dw_w_f16 = dw_w.astype(np.float16)
    dw_b_f16 = dw_b.astype(np.float16)
    if not (np.all(np.isfinite(dw_w_f16)) and np.all(np.isfinite(dw_b_f16))):
        raise ValueError(f"l{l_idx}_dw weight/bias overflowed FP16")
    dw_w64 = dw_w_f16.astype(np.float64)
    dw_b64 = dw_b_f16.astype(np.float64)
    pw2_w = weights[p + "conv.pointwise_conv2.weight"].reshape(cfg.enc_hidden, cfg.enc_hidden) * gctx.pw2_weight_scale
    pw2_b = weights[p + "conv.pointwise_conv2.bias"] * gctx.conv_res_scale
    pw2_w_f16 = checked_f16(pw2_w, f"{op_pw2}.weight").astype(np.float32)
    pw2_b_f16 = checked_f16(pw2_b, f"{op_pw2}.bias").astype(np.float32)

    h_conv_all = np.concatenate(ctx.h_clips, axis=0)
    st_sc = cohere_ane_rmsnorm_static_scale(cfg, l_idx) if gctx.static_rmsnorm else None
    nc_all = cohere_ane_rmsnorm(h_conv_all, norm_conv_w, eps_f16=gctx.eps_f16, guarded=gctx.guarded, static_scale=st_sc)
    nc_clips = _slice_clips(nc_all, ctx.clip_bounds)
    fw_conv_clips = _frame_weights_for_clips(ctx)
    fw_conv_all = np.concatenate(fw_conv_clips, axis=0)

    hess_pw1 = StreamingHessian(cfg.enc_hidden) if ctx.op_tiers[op_pw1] in _W4_QUANT_TIERS else None
    if hess_pw1 is not None and ctx.smooth_alpha > 0.0 and ctx.op_tiers[op_pw1] is PrecisionTier.W4_LINEAR:
        norm_conv_w, [pw1_w_sm], nc_all = _maybe_smooth_rmsnorm(
            ctx, p + "norm_conv.weight", norm_conv_w, [pw1_w], nc_all, fw_conv_all
        )
        pw1_w = pw1_w_sm
        pw1_w_f16 = checked_f16(pw1_w, f"{op_pw1}.weight").astype(np.float32)
        nc_clips = _slice_clips(nc_all, ctx.clip_bounds)
    rw_pw1: np.ndarray | None = None
    if hess_pw1 is not None:
        dw_energy = np.sum(dw_w64[:, 0, :] ** 2, axis=-1)
        pw2_col_e = np.sum((ctx.res_chan_w[:, None] ** 2) * (pw2_w.astype(np.float64) ** 2), axis=0)
        chan_e = dw_energy * pw2_col_e
        hess_pw1.update_batch(nc_clips, fw_conv_clips)
        if ctx.jlens_weighting:
            w_tot_pw1 = float(np.sum(fw_conv_all))
            if w_tot_pw1 > 0.0:
                pw1_pre = _linear(nc_all, pw1_w_f16, pw1_b_f16).astype(np.float64)
                a_pre = pw1_pre[:, : cfg.enc_hidden]
                sig_b = 1.0 / (1.0 + np.exp(-np.clip(pw1_pre[:, cfg.enc_hidden :], -60.0, 60.0)))
                glu_a_acc = fw_conv_all @ (sig_b * sig_b)
                glu_b_acc = fw_conv_all @ ((a_pre * sig_b * (1.0 - sig_b)) ** 2)
                del pw1_pre, a_pre, sig_b
                rw_a = normalize_bounded_row_weights(np.sqrt((glu_a_acc / w_tot_pw1) * chan_e))
                rw_b = normalize_bounded_row_weights(np.sqrt((glu_b_acc / w_tot_pw1) * chan_e))
                rw_pw1 = np.concatenate([rw_a, rw_b], axis=0)
    w_pw1_q, b_pw1_q = _solve_op(ctx, op_pw1, pw1_w, pw1_b, hess_pw1, row_weights=rw_pw1)
    del hess_pw1

    k_sz = cfg.conv_kernel
    pw1_out_all = checked_f16(_linear(nc_all, w_pw1_q, b_pw1_q), f"l{l_idx}_pw1").astype(np.float32)
    glu_all = checked_f16(
        pw1_out_all[:, : cfg.enc_hidden].astype(np.float64) * sigmoid_np(pw1_out_all[:, cfg.enc_hidden :]),
        f"l{l_idx}_glu",
    ).astype(np.float64)
    del pw1_out_all, nc_all
    z_all = cohere_conv_dw_silu_gauged(glu_all, ctx.clip_bounds, dw_w64, dw_b64, k_sz, gctx.inv_pw2_gauge, f"l{l_idx}")
    del glu_all
    z_clips = _slice_clips(z_all, ctx.clip_bounds)

    hess_pw2 = StreamingHessian(cfg.enc_hidden) if ctx.op_tiers[op_pw2] in _W4_QUANT_TIERS else None
    cross_pw2: np.ndarray | None = None
    cross_pw2_wtot = 0.0
    if ctx.use_gptaq:
        ht_conv_all = np.concatenate(ctx.h_teacher, axis=0)
        nc_t_all = cohere_ane_rmsnorm(
            ht_conv_all, norm_conv_w, eps_f16=gctx.eps_f16, guarded=gctx.guarded, static_scale=st_sc
        )
        pw1_t_all = checked_f16(_linear(nc_t_all, pw1_w_f16, pw1_b_f16), f"l{l_idx}_t_pw1").astype(np.float32)
        del nc_t_all
        glu_t_all = checked_f16(
            pw1_t_all[:, : cfg.enc_hidden].astype(np.float64) * sigmoid_np(pw1_t_all[:, cfg.enc_hidden :]),
            f"l{l_idx}_t_glu",
        ).astype(np.float64)
        del pw1_t_all
        z_t_all = cohere_conv_dw_silu_gauged(
            glu_t_all, ctx.clip_bounds, dw_w64, dw_b64, k_sz, gctx.inv_pw2_gauge, f"l{l_idx}_t"
        )
        del glu_t_all
        dy_t_conv = _linear(z_t_all, pw2_w_f16, pw2_b_f16).astype(np.float64)
        del z_t_all
        if hess_pw2 is not None:
            cross_pw2, cross_pw2_wtot = _compute_cross_rx(
                ht_conv_all, h_conv_all, z_all, pw2_w, pw2_b_f16, dy_t_conv, fw_conv_all
            )
        ht_conv_next = checked_f16(ht_conv_all.astype(np.float64) + dy_t_conv, f"l{l_idx}_conv_tres").astype(np.float32)
        del ht_conv_all, dy_t_conv
        for idx, (s, e) in enumerate(ctx.clip_bounds):
            ctx.h_teacher[idx] = ht_conv_next[s:e]

    if hess_pw2 is not None:
        hess_pw2.update_batch(z_clips, fw_conv_clips)
    pw2_target, pw2_moments = _compute_gptaq_shifted_target(
        pw2_w, hess_pw2, cross_pw2, cross_pw2_wtot, alpha=ctx.gptaq_alpha
    )
    gauged_pw2_fp8 = float(np.max(np.abs(z_all)))
    raw_pw2_fp8 = float(gauged_pw2_fp8 * float(PW2_DOWN_GAUGE))
    if ctx.op_tiers[op_pw2] is PrecisionTier.Q8_CHANNEL and gauged_pw2_fp8 >= COHERE_Q8_MAX_SAFE_FP8_SCALE:
        raise ValueError(
            f"ANE Q8 MAC law VIOLATED on calibrated {op_pw2}: gauged_fp8_scale={gauged_pw2_fp8:.2f} "
            f">= {COHERE_Q8_MAX_SAFE_FP8_SCALE:g}"
        )
    pw2_q_codes = cohere_q8_sym_codes(pw2_w)
    max_pw2_q8_mac = float(np.max(np.abs(z_all @ pw2_q_codes.T)))
    del pw2_q_codes
    ctx.pw2_fp8_scales[f"{l_idx}.conv.pointwise_conv2"] = gauged_pw2_fp8

    w_pw2_q, b_pw2_q = _solve_op(
        ctx,
        op_pw2,
        pw2_w,
        pw2_b,
        hess_pw2,
        row_weights=ctx.res_chan_w,
        target_w_override=pw2_target,
        precomputed_moments=pw2_moments,
    )
    del hess_pw2, nc_clips, fw_conv_clips, fw_conv_all, pw2_moments
    dy_fp16_all = _linear(z_all, pw2_w_f16, pw2_b_f16).astype(np.float64)
    dy_q_all = _linear(z_all, w_pw2_q, b_pw2_q).astype(np.float64)
    diff_dy_all = dy_fp16_all - dy_q_all
    h_ref_all = h_conv_all.astype(np.float64) + dy_fp16_all
    pw2_rel_err = math.sqrt(float(np.sum(diff_dy_all * diff_dy_all)) / max(float(np.sum(h_ref_all * h_ref_all)), 1e-30))
    del dy_fp16_all, diff_dy_all, h_ref_all
    h_conv_next = checked_f16(h_conv_all.astype(np.float64) + dy_q_all, f"l{l_idx}_conv_res").astype(np.float32)
    del h_conv_all, dy_q_all, z_all, z_clips
    for idx, (s, e) in enumerate(ctx.clip_bounds):
        ctx.h_clips[idx] = h_conv_next[s:e]
    if ctx.op_tiers[op_pw2] in _W4_QUANT_TIERS:
        ctx.pw2_w4_rel_act_errors[op_pw2] = pw2_rel_err
    ctx.pw2_profile_ops[op_pw2] = {
        "tier": ctx.op_tiers[op_pw2].value,
        "gauged_fp8_scale": round(gauged_pw2_fp8, 4),
        "raw_fp8_scale": round(raw_pw2_fp8, 4),
        "max_q8_int8_mac": round(max_pw2_q8_mac, 2),
        "rel_residual_err": round(pw2_rel_err, 6),
    }


def run_sequential_cohere_gptq_w4(
    weights: Mapping[str, np.ndarray],
    cfg: CohereConfig,
    *,
    initial_hidden_states: Sequence[np.ndarray],
    q4_plan: Mapping[str, tuple[PrecisionTier, str]],
    fp8_scales: Mapping[str, float] | None = None,
    damp_rel: float = 1e-2,
    block_cols: int = 64,
    group_rows: int = 32,
    w2_group_rows: int = 32,
    w1_group_rows: int = 1,
    n_centroids: int = 16,
    actorder: bool = True,
    moment_mode: GptqMomentMode = GptqMomentMode.UNCENTERED,
    bias_correction: bool = False,
    compute_rtn_baseline: bool = True,
    use_peak_guard: bool | None = None,
    static_rmsnorm: bool = False,
    clip_weights: Sequence[float] | None = None,
    oas_shrink: bool = True,
    jlens_weighting: bool = True,
    residual_channel_weights: np.ndarray | None = None,
    balanced_lut: bool = False,
    per_tensor_row_scale: bool = False,
    split_qkv_fisher: bool = True,
    wk_obc: bool = False,
    wk_use_col_weights: bool = False,
    gptaq_alpha: float = 0.15,
    w4_linear_int4: bool = False,
    smooth_alpha: float = 0.0,
    layer_start: int = 0,
    layer_end: int | None = None,
    initial_teacher_states: Sequence[np.ndarray] | None = None,
    progress: bool = False,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, object]]:
    """Streaming per-layer J-Lens + Split Softmax-Fisher (H_Q,H_K,H_V) + Full-Hessian 16x16 LUT + GPTAQ W4 solver."""
    mode = GptqMomentMode(moment_mode)
    if mode is GptqMomentMode.CENTERED and not bias_correction:
        raise ValueError("moment_mode='centered' requires bias_correction=True to restore the removed mean direction")

    if not initial_hidden_states:
        raise ValueError("run_sequential_cohere_gptq_w4 requires non-empty initial_hidden_states")
    if clip_weights is not None and len(clip_weights) != len(initial_hidden_states):
        raise ValueError(
            f"clip_weights length {len(clip_weights)} != initial_hidden_states length {len(initial_hidden_states)}"
        )
    if not (math.isfinite(damp_rel) and damp_rel >= 0.0):
        raise ValueError(f"damp_rel must be finite and >= 0, got {damp_rel}")
    if not (math.isfinite(gptaq_alpha) and 0.0 <= gptaq_alpha <= 1.0):
        raise ValueError(f"gptaq_alpha must be in [0, 1], got {gptaq_alpha}")
    if block_cols < 1 or group_rows < 1 or w2_group_rows < 1 or w1_group_rows < 1 or n_centroids < 1:
        raise ValueError(
            f"Invalid GPTQ block/group/centroid config: "
            f"{block_cols}, {group_rows}, {w2_group_rows}, {w1_group_rows}, {n_centroids}"
        )

    l_hi = cfg.enc_layers if layer_end is None else int(layer_end)
    l_lo = int(layer_start)
    if not (0 <= l_lo <= l_hi <= cfg.enc_layers):
        raise ValueError(f"Invalid layer range [{l_lo}, {l_hi}) for enc_layers={cfg.enc_layers}")

    if residual_channel_weights is not None:
        res_chan_w = np.asarray(residual_channel_weights, dtype=np.float64).reshape(-1)
        if res_chan_w.shape != (cfg.enc_hidden,) or not np.all(np.isfinite(res_chan_w)) or np.any(res_chan_w <= 0.0):
            raise ValueError(
                f"residual_channel_weights must be finite > 0 shape {(cfg.enc_hidden,)}, got {res_chan_w.shape}"
            )
        res_chan_w = normalize_bounded_row_weights(res_chan_w, lo=0.5, hi=2.5)
    else:
        res_chan_w = np.ones(cfg.enc_hidden, dtype=np.float64)

    h_clips = validate_encoder_hidden_clips(initial_hidden_states, cfg.enc_hidden, require_finite=True)
    c_priors: list[float] = []
    total_frames = 0
    for idx, arr in enumerate(h_clips):
        pw = 1.0 if clip_weights is None else float(clip_weights[idx])
        if not (math.isfinite(pw) and pw > 0.0):
            raise ValueError(f"clip_weights[{idx}] must be finite and > 0, got {pw}")
        c_priors.append(pw)
        total_frames += int(arr.shape[0])

    use_gptaq = gptaq_alpha > 0.0 and mode is GptqMomentMode.UNCENTERED and not bias_correction
    if use_gptaq:
        if initial_teacher_states is not None:
            if len(initial_teacher_states) != len(h_clips):
                raise ValueError("initial_teacher_states length mismatch")
            h_teacher = [
                checked_f16(np.asarray(ht, dtype=np.float32), "teacher input").astype(np.float32)
                for ht in initial_teacher_states
            ]
        else:
            h_teacher = [hc.copy() for hc in h_clips]
    else:
        h_teacher = []

    if not (math.isfinite(smooth_alpha) and 0.0 <= smooth_alpha <= 1.0):
        raise ValueError(f"smooth_alpha must be in [0, 1], got {smooth_alpha}")
    default_tier = PrecisionTier.W4_LINEAR if w4_linear_int4 else PrecisionTier.W4_LUT
    op_tiers: dict[str, PrecisionTier] = {}
    for l_idx in range(l_lo, l_hi):
        for suffix in COHERE_ENCODER_MIL_LINEAR_SUFFIXES:
            op = f"l{l_idx}_{suffix}"
            op_tiers[op] = q4_plan[op][0] if op in q4_plan else default_tier
    if fp8_scales:
        resolved_fp8 = resolve_encoder_op_fp8_scales(
            cfg,
            fp8_scales,
            layer_start=l_lo,
            layer_end=l_hi,
            include_unprofiled=True,
        )
        validate_encoder_op_precision_tiers(op_tiers, resolved_fp8, precision="q4")

    max_t = max(int(hc.shape[0]) for hc in h_clips)
    gctx = build_ane_encoder_gauge_context(
        cfg, max_t, use_peak_guard=use_peak_guard, static_rmsnorm=static_rmsnorm
    )

    clip_bounds: list[tuple[int, int]] = []
    cur = 0
    for hc in h_clips:
        nxt = cur + int(hc.shape[0])
        clip_bounds.append((cur, nxt))
        cur = nxt

    ctx = _GptqLayerContext(
        weights=weights,
        cfg=cfg,
        mode=mode,
        op_tiers=op_tiers,
        group_rows=group_rows,
        w2_group_rows=w2_group_rows,
        w1_group_rows=w1_group_rows,
        n_centroids=n_centroids,
        damp_rel=damp_rel,
        block_cols=block_cols,
        actorder=actorder,
        bias_correction=bias_correction,
        compute_rtn_baseline=compute_rtn_baseline,
        oas_shrink=oas_shrink,
        jlens_weighting=jlens_weighting,
        split_qkv_fisher=split_qkv_fisher,
        wk_obc=wk_obc,
        wk_use_col_weights=wk_use_col_weights,
        balanced_lut=balanced_lut,
        per_tensor_row_scale=per_tensor_row_scale,
        gptaq_alpha=gptaq_alpha,
        use_gptaq=use_gptaq,
        res_chan_w=res_chan_w,
        c_priors=c_priors,
        gctx=gctx,
        h_clips=h_clips,
        h_teacher=h_teacher,
        clip_bounds=clip_bounds,
        override_linear_ops=PackedW4LinearWeights() if w4_linear_int4 else PackedQ4Weights(),
        override_biases={},
        op_reports={},
        pw2_fp8_scales={},
        pw2_w4_rel_act_errors={},
        pw2_profile_ops={},
        smooth_alpha=float(smooth_alpha),
        norm_overrides={} if smooth_alpha > 0.0 else None,
    )

    for l_idx in range(l_lo, l_hi):
        if progress:
            print(f"[cohere_coreml] GPTQ-W4 layer {l_idx:02d}/{l_hi - 1} ...", flush=True)
        _run_swiglu_subblock(ctx, l_idx, "ff1", "norm_feed_forward1.weight", "feed_forward1")
        _run_attention_subblock(ctx, l_idx)
        _run_conv_subblock(ctx, l_idx)
        _run_swiglu_subblock(ctx, l_idx, "ff2", "norm_feed_forward2.weight", "feed_forward2")

    mses_gptq = [float(v["mse_gptq"]) for v in ctx.op_reports.values()]
    mses_rtn = [float(v["mse_rtn"]) for v in ctx.op_reports.values() if "mse_rtn" in v]
    mean_mse_gptq = float(np.mean(mses_gptq)) if mses_gptq else 0.0
    mean_mse_rtn = float(np.mean(mses_rtn)) if mses_rtn else None
    summary: dict[str, object] = {
        "quantized_ops": len(ctx.override_linear_ops),
        "bias_corrected_ops": len(ctx.override_biases),
        "calib_chunks": len(ctx.h_clips),
        "calib_frames": total_frames,
        "damp_rel": float(damp_rel),
        "block_cols": int(block_cols),
        "group_rows": int(group_rows),
        "n_centroids": int(n_centroids),
        "actorder": bool(actorder),
        "moment_mode": mode.value,
        "bias_correction": bool(bias_correction),
        "oas_shrink": bool(oas_shrink),
        "jlens_weighting": bool(jlens_weighting),
        "gptaq_alpha": float(gptaq_alpha) if use_gptaq else 0.0,
        "balanced_lut": bool(balanced_lut),
        "per_tensor_row_scale": bool(per_tensor_row_scale),
        "used_peak_guard": gctx.guarded,
        "static_rmsnorm": gctx.static_rmsnorm,
        "res_scale": float(gctx.res_scale),
        "swiglu_down_gauge": float(SWIGLU_DOWN_GAUGE),
        "pw2_down_gauge": float(PW2_DOWN_GAUGE),
        "eps_f16": float(gctx.eps_f16),
        "mean_mse_gptq": mean_mse_gptq,
        "mean_mse_rtn": mean_mse_rtn,
        "mse_ratio": float(mean_mse_gptq / max(mean_mse_rtn, 1e-30)) if mean_mse_rtn is not None else None,
        "w4_linear_int4": bool(w4_linear_int4),
        "smooth_alpha": float(smooth_alpha),
        "norm_overrides_count": len(ctx.norm_overrides) if ctx.norm_overrides else 0,
        "norm_overrides": ctx.norm_overrides or {},
        "pw2_fp8_scales": ctx.pw2_fp8_scales,
        "pw2_w4_rel_act_errors": ctx.pw2_w4_rel_act_errors,
        "pw2_profile": {
            "profiled_ops": len(ctx.pw2_profile_ops),
            "max_gauged_fp8_scale": round(max(ctx.pw2_fp8_scales.values(), default=0.0), 4),
            "max_raw_fp8_scale": round(max(ctx.pw2_fp8_scales.values(), default=0.0) * float(PW2_DOWN_GAUGE), 4),
            "max_w4_rel_residual_err": round(max(ctx.pw2_w4_rel_act_errors.values(), default=0.0), 6),
            "ops": ctx.pw2_profile_ops,
        },
        "ops": ctx.op_reports,
    }
    return ctx.override_linear_ops, ctx.override_biases, summary
