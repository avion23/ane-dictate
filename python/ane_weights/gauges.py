"""Exact functional-invariant weight-space nullspace projections and bilinear/BN gauge symmetries."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from ane_weights.geometry import ane_q8_row_rel_l2, pre_ln_analytical_bound, pre_ln_row_bounds, quantize_row_sym_int8
from ane_weights.policy import (
    ANE_M2_ACC_LIMIT,
    DW_CONV_L1_PRESCALE_THRESHOLD,
    DW_CONV_TARGET_L1,
    FP16_MAX,
    FP16_MIN_NORMAL,
    LN_EPS_FP16,
    LN_MAX_EPS_OVER_MIN_VAR,
    LN_UNGUARDED_TARGET_SUM_X2,
    Q8_OUTLIER_REL_L2,
    RESIDUAL_BRANCH_WEIGHT_SUFFIXES,
    LnGuard,
    ane_linear_mul_scale,
    discover_encoder_layer_indices,
    encoder_layer_prefix,
)
from ane_weights.types import NORM_EPS, OUTPUTS, VOCAB, BalanceMode, TransformStepReport


def copy_weights(weights: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Returns a deep-copied dict of writable NumPy arrays so inputs are never mutated."""
    return {k: np.array(v, copy=True) for k, v in weights.items()}


def rel_l2_weight_delta(
    before: dict[str, np.ndarray],
    after: dict[str, np.ndarray],
    changed_keys: tuple[str, ...],
) -> float:
    """Computes ||W_after - W_before||_F / ||W_before||_F over all floating-point tensors."""
    if not changed_keys:
        return 0.0
    diff_sq = 0.0
    for key in changed_keys:
        a64 = after[key].astype(np.float64)
        b64 = before[key].astype(np.float64)
        with np.errstate(invalid="ignore"):  # an untouched +-Inf entry is no change, not Inf - Inf
            diff = np.where(a64 == b64, 0.0, a64 - b64)
        diff_sq += float(np.sum(diff * diff))
    base_sq = 0.0
    for arr in before.values():
        if np.issubdtype(arr.dtype, np.floating):
            arr64 = arr.astype(np.float64)
            base_sq += float(np.sum(arr64 * arr64))
    return math.sqrt(diff_sq / max(base_sq, 1e-24)) if diff_sq > 0.0 else 0.0


def collect_changed_keys(
    before: dict[str, np.ndarray],
    after: dict[str, np.ndarray],
    candidate_keys: list[str],
) -> tuple[str, ...]:
    """Returns sorted unique keys whose values actually changed."""
    changed: list[str] = []
    for key in sorted(set(candidate_keys)):
        if key in before and key in after and not np.array_equal(before[key], after[key]):
            changed.append(key)
    return tuple(changed)


def gauge_balanceable(norm_a: np.ndarray, norm_b: np.ndarray) -> np.ndarray:
    """Channels whose gauge is defined: both sides non-zero and finite (dead or corrupt channels keep g = 1)."""
    return np.isfinite(norm_a) & np.isfinite(norm_b) & (norm_a > 0.0) & (norm_b > 0.0)


def norm_imbalance_ratio(norm_a: np.ndarray, norm_b: np.ndarray) -> float:
    """Computes worst channelwise ratio max(a/b, b/a) over balanceable pairs."""
    valid = gauge_balanceable(norm_a, norm_b)
    if not np.any(valid):
        return 1.0
    ratios = norm_a[valid] / norm_b[valid]
    return float(np.max(np.maximum(ratios, 1.0 / ratios)))


def balancing_scale(norm_scaled_up: np.ndarray, norm_scaled_down: np.ndarray) -> np.ndarray:
    """g = sqrt(down / up) maps both sides of a bilinear gauge onto their geometric mean; 1 where undefined.

    The geometric mean lies between the two norms, so no scaled entry leaves the range its inputs were in.
    """
    valid = gauge_balanceable(norm_scaled_up, norm_scaled_down)
    g = np.ones_like(norm_scaled_up)
    g[valid] = np.sqrt(norm_scaled_down[valid] / norm_scaled_up[valid])
    return g


def vector_norm_along(arr64: np.ndarray, axis: int, mode: BalanceMode) -> np.ndarray:
    """Computes L2 or L-inf vector norm along `axis`."""
    match mode:
        case BalanceMode.L2:
            return np.linalg.norm(arr64, axis=axis)
        case BalanceMode.INF:
            return np.max(np.abs(arr64), axis=axis)


def augmented_rows(weight64: np.ndarray, *blocks: np.ndarray | None) -> np.ndarray:
    """[W | b_0 | b_1 ...]: every per-row quantity one gauge factor scales, concatenated along axis=1."""
    rows = weight64.shape[0]
    parts = [weight64.reshape(rows, -1)]
    for blk in blocks:
        if blk is None:
            continue
        if blk.size == rows:
            parts.append(blk.reshape(rows, 1))
        elif blk.shape[0] == rows:
            parts.append(blk.reshape(rows, -1))
        else:
            raise ValueError(f"Expected {rows} rows or elements in gauge block, got shape {blk.shape}")
    return np.concatenate(parts, axis=1)


def _center_channel_mean(arr: np.ndarray) -> tuple[np.ndarray, float, float, float]:
    """Projects out the channel-axis (axis=0) mean in float64 and casts back to original dtype."""
    arr64 = arr.astype(np.float64)
    if arr64.size == 0 or arr64.shape[0] == 0:
        return arr.copy(), 0.0, 0.0, 0.0
    col_finite = np.all(np.isfinite(arr64), axis=0, keepdims=True)
    with np.errstate(invalid="ignore"):
        raw_mean = np.mean(arr64, axis=0, keepdims=True)
    col_mean_before = np.where(col_finite, raw_mean, 0.0)
    centered64 = np.where(col_finite, arr64 - col_mean_before, arr64)
    centered = centered64.astype(arr.dtype)
    after64 = centered.astype(np.float64)
    with np.errstate(invalid="ignore"):
        raw_after = np.mean(after64, axis=0, keepdims=True)
        diff64 = np.where(col_finite, after64 - arr64, 0.0)
    col_mean_after = np.where(col_finite, raw_after, 0.0)
    energy_removed = float(np.sum(diff64 * diff64))
    return (
        centered,
        float(np.max(np.abs(col_mean_before))) if col_mean_before.size else 0.0,
        float(np.max(np.abs(col_mean_after))) if col_mean_after.size else 0.0,
        energy_removed,
    )


def _center_tensor_if_present(
    out: dict[str, np.ndarray],
    key: str,
    candidates: list[str],
) -> tuple[float, float, float] | None:
    """Centers `out[key]` along axis=0 if present, returning (max_before, max_after, energy_removed)."""
    if key not in out:
        return None
    centered, before_max, after_max, energy_removed = _center_channel_mean(out[key])
    out[key] = centered
    candidates.append(key)
    return before_max, after_max, energy_removed


def center_residual_nullspace(
    weights: dict[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], TransformStepReport]:
    """Projects out the LayerNorm constant-vector (1) nullspace across Parakeet's Pre-LN residual stream.

    Because LayerNorm(x + c*1) == LayerNorm(x) and every FastConformer block ends with
    x_{k+1} = norm_out(x_4) with zero bypass around norm_out, projecting out the channel-mean
    on pre_encode.out.{weight,bias}, every layer's four residual branch projections
    {ff1.linear2, self_attn.linear_out, conv.pointwise_conv2, ff2.linear2}.{weight,bias} (biases only
    where the checkpoint has them), and layers.{0..L-2}.norm_out.bias is algebraically invariant. For the
    final layer's norm_out.bias, its mean beta_bar * 1 is absorbed into
    joint.enc.bias += joint.enc.weight @ (beta_bar * 1); without joint.enc it is left alone.

    Assumptions: every reader of the residual stream is a mean-subtracting LayerNorm (true for the
    relative-position FastConformer here; an absolute positional add or a CTC head on h_23 would break it).
    The invariance is exact in real arithmetic and holds to rounding in FP32. The ANE graph normalizes
    x / max(0.25 * peak(x), 1) with a fixed eps = 2^-14 (MilFunc::layer_norm), and peak(x) does see the
    removed component, so on ANE the result moves by the eps term only. Centering also subtracts one vector
    from every row of a branch matrix, which changes per-row INT8 error; `ane-weights diff` reports it.
    """
    out = copy_weights(weights)
    layer_indices = discover_encoder_layer_indices(out)
    candidates: list[str] = []

    pre_w_before = 0.0
    pre_w_after = 0.0
    pre_b_before = 0.0
    pre_b_after = 0.0
    total_energy_removed = 0.0
    max_col_mean_before = 0.0
    max_col_mean_after = 0.0

    if (pre_w := _center_tensor_if_present(out, "encoder.pre_encode.out.weight", candidates)) is not None:
        pre_w_before, pre_w_after, e_rem = pre_w
        max_col_mean_before = max(max_col_mean_before, pre_w_before)
        max_col_mean_after = max(max_col_mean_after, pre_w_after)
        total_energy_removed += e_rem

    if (pre_b := _center_tensor_if_present(out, "encoder.pre_encode.out.bias", candidates)) is not None:
        pre_b_before, pre_b_after, e_rem = pre_b
        max_col_mean_before = max(max_col_mean_before, pre_b_before)
        max_col_mean_after = max(max_col_mean_after, pre_b_after)
        total_energy_removed += e_rem

    last_idx = layer_indices[-1] if layer_indices else -1
    last_norm_bias_mean_before = 0.0
    last_norm_bias_mean_after = 0.0
    joint_enc_bias_delta_l2 = 0.0
    per_layer: list[dict[str, Any]] = []

    for idx in layer_indices:
        prefix = encoder_layer_prefix(idx)
        layer_before_max = 0.0
        layer_after_max = 0.0
        layer_energy = 0.0
        branch_max_before: dict[str, float] = {}

        for weight_suffix in RESIDUAL_BRANCH_WEIGHT_SUFFIXES:
            for suffix in (weight_suffix, weight_suffix.removesuffix("weight") + "bias"):
                res = _center_tensor_if_present(out, prefix + suffix, candidates)
                if res is None:
                    continue
                b_m, a_m, e_rem = res
                branch_max_before[suffix] = b_m
                layer_before_max = max(layer_before_max, b_m)
                layer_after_max = max(layer_after_max, a_m)
                layer_energy += e_rem

        nb_key = prefix + "norm_out.bias"
        nb_mean_before = 0.0
        nb_mean_after = 0.0
        if nb_key in out:
            nb_arr = out[nb_key]
            nb64 = nb_arr.astype(np.float64)
            if nb64.size > 0 and np.all(np.isfinite(nb64)):
                nb_mean = float(np.mean(nb64))
                nb_mean_before = nb_mean
                is_last = idx == last_idx
                can_compensate_joint = (
                    "joint.enc.weight" in out
                    and "joint.enc.bias" in out
                    and out["joint.enc.weight"].ndim == 2
                    and out["joint.enc.weight"].shape[1] == nb64.shape[0]
                    and np.all(np.isfinite(out["joint.enc.weight"]))
                    and np.all(np.isfinite(out["joint.enc.bias"]))
                )
                if not is_last or can_compensate_joint:
                    nb_centered = (nb64 - nb_mean).astype(nb_arr.dtype)
                    out[nb_key] = nb_centered
                    candidates.append(nb_key)
                    nb_mean_after = float(np.mean(nb_centered.astype(np.float64)))
                    layer_before_max = max(layer_before_max, abs(nb_mean_before))
                    layer_after_max = max(layer_after_max, abs(nb_mean_after))
                    layer_energy += float(np.sum((nb_centered.astype(np.float64) - nb64) ** 2))
                    if is_last:
                        last_norm_bias_mean_before = nb_mean_before
                        last_norm_bias_mean_after = nb_mean_after
                        je_w = out["joint.enc.weight"].astype(np.float64)
                        je_b = out["joint.enc.bias"].astype(np.float64)
                        shift = je_w @ np.full(nb64.shape[0], nb_mean, dtype=np.float64)
                        out["joint.enc.bias"] = (je_b + shift).astype(out["joint.enc.bias"].dtype)
                        candidates.append("joint.enc.bias")
                        joint_enc_bias_delta_l2 = float(np.linalg.norm(shift))
                else:
                    nb_mean_after = nb_mean_before

        max_col_mean_before = max(max_col_mean_before, layer_before_max)
        max_col_mean_after = max(max_col_mean_after, layer_after_max)
        total_energy_removed += layer_energy
        per_layer.append(
            {
                "layer": idx,
                "col_mean_max_abs_before": layer_before_max,
                "col_mean_max_abs_after": layer_after_max,
                "nullspace_energy_removed": layer_energy,
                "norm_out_bias_mean_before": nb_mean_before,
                "norm_out_bias_mean_after": nb_mean_after,
                "branch_col_mean_max_abs_before": branch_max_before,
            }
        )

    changed = collect_changed_keys(weights, out, candidates)
    delta = rel_l2_weight_delta(weights, out, changed)
    report = TransformStepReport(
        name="center_residual_nullspace",
        changed_tensors=changed,
        rel_l2_weight_delta=delta,
        metrics={
            "layers_processed": len(layer_indices),
            "pre_encode_out_weight_col_mean_max_abs_before": pre_w_before,
            "pre_encode_out_weight_col_mean_max_abs_after": pre_w_after,
            "pre_encode_out_bias_mean_before": pre_b_before,
            "pre_encode_out_bias_mean_after": pre_b_after,
            "max_col_mean_abs_before": max_col_mean_before,
            "max_col_mean_abs_after": max_col_mean_after,
            "nullspace_energy_removed": total_energy_removed,
            "last_layer_norm_out_bias_mean_before": last_norm_bias_mean_before,
            "last_layer_norm_out_bias_mean_after": last_norm_bias_mean_after,
            "joint_enc_bias_compensation_l2": joint_enc_bias_delta_l2,
            "per_layer": per_layer,
        },
    )
    return out, report


def _rows_q8_rel_l2_max(mat64: np.ndarray) -> np.ndarray:
    """Worst per-row INT8 rel-L2 over the ANE blob quantizer (add_linear) and the CPU one (int8_gemv)."""
    mat32 = np.asarray(mat64).astype(np.float32)
    finite = np.all(np.isfinite(mat32), axis=1)
    safe = np.where(finite[:, None], mat32, np.float32(0.0))
    rel_ane = ane_q8_row_rel_l2(safe)
    q, scale, _, _ = quantize_row_sym_int8(safe)
    safe64 = safe.astype(np.float64)
    row_sq = np.sum(safe64 * safe64, axis=1)
    err_sq = np.sum((safe64 - q.astype(np.float64) * scale.astype(np.float64)[:, None]) ** 2, axis=1)
    rel_gemv = np.where(row_sq > 0.0, np.sqrt(err_sq / np.maximum(row_sq, 1e-300)), 0.0)
    return np.where(finite, np.maximum(rel_ane, rel_gemv), np.inf)


def _safe_pw1_channel_scale(
    row64: np.ndarray,
    bias_abs: float,
    desired_scale: float,
    max_pw1_rel_l2: float,
) -> float:
    """Finds the largest verified s in [1.0, desired_scale] preserving FP16 range and Q8 row accuracy.

    Row rel-L2 is scale invariant except for the FP16 rounding and 2^-14 floor of the row scale, so it is not
    monotone in s: the bisection only ever returns a scale whose quantized row was measured within the limit.
    """
    if desired_scale <= 1.0 or not math.isfinite(desired_scale):
        return 1.0
    peak = max(float(np.max(np.abs(row64))), bias_abs)
    if peak <= 0.0 or not math.isfinite(peak):
        return 1.0

    def within(scale: float) -> bool:
        return bool(_rows_q8_rel_l2_max((row64 * scale)[None, :])[0] <= max_pw1_rel_l2)

    if not within(1.0):
        return 1.0

    # Keep scaled weights (and the value-half bias) within half of FP16_MAX to prevent overflow on ANE.
    s_hi = min(desired_scale, (0.5 * FP16_MAX) / peak)
    if s_hi <= 1.0:
        return 1.0
    if within(s_hi):
        return float(s_hi)

    lo = 1.0
    hi = s_hi
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        if within(mid):
            lo = mid
        else:
            hi = mid
    return float(lo)


def balance_conv_bn_gauge(
    weights: dict[str, np.ndarray],
    max_pw1_rel_l2: float = Q8_OUTLIER_REL_L2,
    target_dw_l1: float = DW_CONV_TARGET_L1,
) -> tuple[dict[str, np.ndarray], TransformStepReport]:
    """Exact positive diagonal gauge scaling between pw1[:D] and dw_conv in Conformer conv blocks.

    The GLU is g = a * sigmoid(b) with the value half a = W_pw1[:D] @ h_c + b_pw1[:D] first and the gate
    half b = W_pw1[D:] @ h_c + b_pw1[D:] second (parakeet_ane.cpp slices them in that order). g is
    linear in a and nothing between pw1 and the depthwise taps is nonlinear in g, so for s_c > 0
      (W_pw1[c], b_pw1[c]) *= s_c  for c < D   and   W_dw[c] /= s_c
    leaves every product g_c * w_dw_c, hence the depthwise output, invariant. The gate half, the depthwise
    bias (added after the products) and all BatchNorm tensors are not touched, so there is no eps drift.
    The folded kernel norm ||bn_scale_c * w_dw_c||_1 drops by s_c to `target_dw_l1`.

    Exact up to FP32 rounding of the scaled tensors. What does change on ANE: the pw1 value output and g
    grow by s_c (see `pw1_cs_max_after` against the 32,768 accumulator limit), and channels brought under
    L1 = 128 lose load_ane's 1/8 accumulator pre-scale.
    """
    if max_pw1_rel_l2 <= 0.0 or not math.isfinite(max_pw1_rel_l2):
        raise ValueError(f"max_pw1_rel_l2 must be finite and > 0, got {max_pw1_rel_l2}")
    if target_dw_l1 <= 0.0 or not math.isfinite(target_dw_l1):
        raise ValueError(f"target_dw_l1 must be finite and > 0, got {target_dw_l1}")

    out = copy_weights(weights)
    layer_indices = discover_encoder_layer_indices(out)
    candidates: list[str] = []

    channels_scaled = 0
    layers_modified = 0
    max_scale_applied = 1.0
    max_l1_before = 0.0
    max_l1_after = 0.0
    above_target_before = 0
    above_target_after = 0
    above_128_before = 0
    above_128_after = 0
    pw1_q8_max_before = 0.0
    pw1_q8_max_after = 0.0
    per_layer: list[dict[str, Any]] = []

    for idx in layer_indices:
        p = encoder_layer_prefix(idx)
        pw1_key = p + "conv.pointwise_conv1.weight"
        dw_key = p + "conv.depthwise_conv.weight"
        bn_w_key = p + "conv.batch_norm.weight"
        bn_v_key = p + "conv.batch_norm.running_var"
        if not all(k in out for k in (pw1_key, dw_key, bn_w_key, bn_v_key)):
            continue

        pw1_arr = out[pw1_key]
        dw_arr = out[dw_key]
        if pw1_arr.ndim < 2 or dw_arr.ndim < 2:
            raise ValueError(f"{pw1_key} {pw1_arr.shape} / {dw_key} {dw_arr.shape} must have ndim >= 2")
        d_model = dw_arr.shape[0]
        kernel = dw_arr.shape[1]
        if pw1_arr.shape[0] != 2 * d_model or dw_arr.size != d_model * kernel:
            raise ValueError(f"{pw1_key} {pw1_arr.shape} is not a GLU over {dw_key} {dw_arr.shape}")
        pw1_b_key = p + "conv.pointwise_conv1.bias"
        pw1_b_arr = out.get(pw1_b_key)
        if pw1_b_arr is not None and pw1_b_arr.shape != (2 * d_model,):
            raise ValueError(f"{pw1_b_key} {pw1_b_arr.shape} does not match {pw1_key} {pw1_arr.shape}")
        if out[bn_w_key].shape != (d_model,) or out[bn_v_key].shape != (d_model,):
            raise ValueError(f"{bn_w_key} / {bn_v_key} shape must equal {(d_model,)}")

        pw1_64 = pw1_arr.reshape(2 * d_model, -1).astype(np.float64)
        in_dim = pw1_64.shape[1]
        dw_64 = dw_arr.reshape(d_model, kernel).astype(np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            bn_scale = out[bn_w_key].astype(np.float64) / np.sqrt(out[bn_v_key].astype(np.float64) + NORM_EPS)
            folded_before = dw_64 * bn_scale[:, None]
        l1_before = np.sum(np.abs(folded_before), axis=1)
        q8_before = _rows_q8_rel_l2_max(pw1_64[:d_model])
        value_bias_abs = (
            np.abs(pw1_b_arr[:d_model].astype(np.float64)) if pw1_b_arr is not None else np.zeros(d_model)
        )

        # A corrupt BatchNorm (non-finite or non-positive variance) gives a non-finite L1: never hot, never scaled.
        scales = np.ones(d_model, dtype=np.float64)
        hot_indices = np.flatnonzero(np.isfinite(l1_before) & (l1_before > target_dw_l1))
        for ch in hot_indices:
            desired_s = float(l1_before[ch] / target_dw_l1)
            scales[ch] = _safe_pw1_channel_scale(pw1_64[ch], float(value_bias_abs[ch]), desired_s, max_pw1_rel_l2)

        layer_scaled_count = int(np.sum(scales > 1.0))
        if layer_scaled_count > 0:
            # Value half only: rows [0, D) feed g linearly, rows [D, 2D) sit inside the sigmoid.
            pw1_64[:d_model] *= scales[:, None]
            dw_64 /= scales[:, None]
            out[pw1_key] = pw1_64.reshape(pw1_arr.shape).astype(pw1_arr.dtype)
            out[dw_key] = dw_64.reshape(dw_arr.shape).astype(dw_arr.dtype)
            candidates.extend([pw1_key, dw_key])
            if pw1_b_arr is not None:
                pw1_b64 = pw1_b_arr.astype(np.float64)
                pw1_b64[:d_model] *= scales
                out[pw1_b_key] = pw1_b64.astype(pw1_b_arr.dtype)
                candidates.append(pw1_b_key)
            channels_scaled += layer_scaled_count
            layers_modified += 1
            max_scale_applied = max(max_scale_applied, float(np.max(scales)))

        pw1_after_32 = out[pw1_key].reshape(2 * d_model, in_dim).astype(np.float64)
        dw_after_64 = out[dw_key].reshape(d_model, kernel).astype(np.float64)
        with np.errstate(invalid="ignore"):
            folded_after = dw_after_64 * bn_scale[:, None]
        l1_after = np.sum(np.abs(folded_after), axis=1)
        q8_after = _rows_q8_rel_l2_max(pw1_after_32[:d_model])

        layer_l1_before = float(np.max(l1_before))
        layer_l1_after = float(np.max(l1_after))
        layer_above_t_b = int(np.sum(l1_before > target_dw_l1))
        layer_above_t_a = int(np.sum(l1_after > target_dw_l1 * (1.0 + 1e-5)))
        layer_above_128_b = int(np.sum(l1_before > DW_CONV_L1_PRESCALE_THRESHOLD))
        layer_above_128_a = int(np.sum(l1_after > DW_CONV_L1_PRESCALE_THRESHOLD))
        layer_q8_b = float(np.max(q8_before))
        layer_q8_a = float(np.max(q8_after))

        max_l1_before = max(max_l1_before, layer_l1_before)
        max_l1_after = max(max_l1_after, layer_l1_after)
        above_target_before += layer_above_t_b
        above_target_after += layer_above_t_a
        above_128_before += layer_above_128_b
        above_128_after += layer_above_128_a
        pw1_q8_max_before = max(pw1_q8_max_before, layer_q8_b)
        pw1_q8_max_after = max(pw1_q8_max_after, layer_q8_a)

        layer_rec: dict[str, Any] = {
            "layer": idx,
            "channels_scaled": layer_scaled_count,
            "max_scale": float(np.max(scales)),
            "folded_l1_max_before": layer_l1_before,
            "folded_l1_max_after": layer_l1_after,
            "channels_above_target_before": layer_above_t_b,
            "channels_above_target_after": layer_above_t_a,
            "channels_above_128_before": layer_above_128_b,
            "channels_above_128_after": layer_above_128_a,
            "pw1_a_q8_max_before": layer_q8_b,
            "pw1_a_q8_max_after": layer_q8_a,
        }

        nw_key = p + "norm_conv.weight"
        nb_key = p + "norm_conv.bias"
        if nw_key in out and nb_key in out:
            nw64 = out[nw_key].astype(np.float64)
            nb64 = out[nb_key].astype(np.float64)
            cs_pw1_b = pre_ln_row_bounds(
                weights[pw1_key].reshape(2 * d_model, in_dim).astype(np.float64)[:d_model], nw64, nb64
            )
            cs_pw1_a = pre_ln_row_bounds(pw1_after_32[:d_model], nw64, nb64)
            cs_all_b = pre_ln_analytical_bound(weights[pw1_key].reshape(2 * d_model, in_dim), nw64, nb64)
            cs_all_a = pre_ln_analytical_bound(out[pw1_key].reshape(2 * d_model, in_dim), nw64, nb64)

            # Folded depthwise bias beta + (b_dw - mean) * bn_scale; the gauge leaves it as it is.
            bn_b_key = p + "conv.batch_norm.bias"
            bn_m_key = p + "conv.batch_norm.running_mean"
            dw_b_key = p + "conv.depthwise_conv.bias"
            dw_bias = out[dw_b_key].astype(np.float64) if dw_b_key in out else np.zeros(d_model, dtype=np.float64)
            with np.errstate(invalid="ignore"):  # 0 * inf on a corrupt BatchNorm channel reports NaN
                dw_b_abs = (
                    np.abs(out[bn_b_key].astype(np.float64) + (dw_bias - out[bn_m_key].astype(np.float64)) * bn_scale)
                    if (bn_b_key in out and bn_m_key in out)
                    else np.abs(dw_bias * bn_scale)
                )
                layer_rec.update(
                    {
                        "pw1_cs_max_before": float(cs_all_b["max_bound"]),
                        "pw1_cs_max_after": float(cs_all_a["max_bound"]),
                        "dw_cs_mac_max_before": float(np.max(cs_pw1_b * l1_before)),
                        "dw_cs_mac_max_after": float(np.max(cs_pw1_a * l1_after)),
                        "dw_cs_total_max_before": float(np.max(cs_pw1_b * l1_before + dw_b_abs)),
                        "dw_cs_total_max_after": float(np.max(cs_pw1_a * l1_after + dw_b_abs)),
                    }
                )
        per_layer.append(layer_rec)

    changed = collect_changed_keys(weights, out, candidates)
    delta = rel_l2_weight_delta(weights, out, changed)
    layer_by_id = {rec["layer"]: rec for rec in per_layer}
    report = TransformStepReport(
        name="balance_conv_bn_gauge",
        changed_tensors=changed,
        rel_l2_weight_delta=delta,
        metrics={
            "target_dw_l1": float(target_dw_l1),
            "max_pw1_rel_l2": float(max_pw1_rel_l2),
            "channels_scaled": channels_scaled,
            "layers_modified": layers_modified,
            "max_scale_applied": max_scale_applied,
            "max_folded_dw_l1_before": max_l1_before,
            "max_folded_dw_l1_after": max_l1_after,
            "channels_above_target_before": above_target_before,
            "channels_above_target_after": above_target_after,
            "channels_above_128_before": above_128_before,
            "channels_above_128_after": above_128_after,
            "pw1_a_q8_max_before": pw1_q8_max_before,
            "pw1_a_q8_max_after": pw1_q8_max_after,
            "layer_1": layer_by_id.get(1),
            "layer_22": layer_by_id.get(22),
            "per_layer": per_layer,
        },
    )
    return out, report


def _ane_q8_worst_row(mat: np.ndarray) -> float:
    """Worst row rel-L2 of the add_linear quantizer (> 0.04 promotes the whole matrix to FP16); inf if corrupt."""
    if not np.all(np.isfinite(mat)):
        return float("inf")
    return float(np.max(ane_q8_row_rel_l2(mat), initial=0.0))


def _scale_tensor(
    out: dict[str, np.ndarray],
    key: str,
    factor: np.ndarray,
    candidates: list[str],
) -> np.ndarray:
    """Writes `out[key] * factor` (broadcast) in the tensor's own dtype and returns it as float64."""
    arr = out[key]
    new = (arr.astype(np.float64) * factor).astype(arr.dtype)
    out[key] = new
    candidates.append(key)
    return new.astype(np.float64)


def _read_bias64(out: dict[str, np.ndarray], key: str, channels: int) -> np.ndarray | None:
    """Returns optional bias flattened to float64 after checking it matches `channels`."""
    if key not in out:
        return None
    if out[key].size != channels:
        raise ValueError(f"{key} has {out[key].size} entries, expected {channels}")
    return out[key].reshape(-1).astype(np.float64)


def _balance_vo_pair(
    weights: dict[str, np.ndarray],
    out: dict[str, np.ndarray],
    p: str,
    mode: BalanceMode,
    candidates: list[str],
) -> tuple[float, float, dict[str, Any]]:
    """Balances the V <-> linear_out gauge for one self-attention block."""
    v_key = p + "linear_v.weight"
    o_key = p + "linear_out.weight"
    v_b_key = p + "linear_v.bias"

    d_ch = out[v_key].shape[0]
    if out[o_key].ndim != 2 or out[o_key].shape[1] != d_ch:
        raise ValueError(f"{o_key} {out[o_key].shape} does not read the {d_ch} channels of {v_key}")
    wv = out[v_key].astype(np.float64)
    wo = out[o_key].astype(np.float64)
    v_norm_b = vector_norm_along(augmented_rows(wv, _read_bias64(out, v_b_key, d_ch)), axis=1, mode=mode)
    o_norm_b = vector_norm_along(wo, axis=0, mode=mode)
    r_vo_b = norm_imbalance_ratio(v_norm_b, o_norm_b)
    g_vo = balancing_scale(v_norm_b, o_norm_b)

    wv_new = _scale_tensor(out, v_key, g_vo[:, None], candidates)
    wo_new = _scale_tensor(out, o_key, 1.0 / g_vo[None, :], candidates)
    bv_new = _scale_tensor(out, v_b_key, g_vo.reshape(out[v_b_key].shape), candidates) if v_b_key in out else None

    v_norm_a = vector_norm_along(augmented_rows(wv_new, bv_new), axis=1, mode=mode)
    o_norm_a = vector_norm_along(wo_new, axis=0, mode=mode)
    r_vo_a = norm_imbalance_ratio(v_norm_a, o_norm_a)

    with np.errstate(invalid="ignore", over="ignore"):  # a corrupt matrix reports NaN, it does not warn
        o_q8_b = float(quantize_row_sym_int8(weights[o_key])[3])
        o_q8_a = float(quantize_row_sym_int8(out[o_key])[3])
        v_q8_b = float(quantize_row_sym_int8(weights[v_key])[3])
        v_q8_a = float(quantize_row_sym_int8(out[v_key])[3])
    metrics = {
        "vo_imbalance_before": r_vo_b,
        "vo_imbalance_after": r_vo_a,
        "vo_scale_min": float(np.min(g_vo)),
        "vo_scale_max": float(np.max(g_vo)),
        "att_out_q8_rel_l2_before": o_q8_b,
        "att_out_q8_rel_l2_after": o_q8_a,
        "v_q8_rel_l2_before": v_q8_b,
        "v_q8_rel_l2_after": v_q8_a,
    }
    return r_vo_b, r_vo_a, metrics


def _balance_qk_pair(
    out: dict[str, np.ndarray],
    p: str,
    mode: BalanceMode,
    candidates: list[str],
) -> tuple[float, float, dict[str, Any]]:
    """Balances the (Q, pos_bias_u, pos_bias_v) <-> (K, linear_pos) gauge for one attention block."""
    q_key, k_key, pos_key = p + "linear_q.weight", p + "linear_k.weight", p + "linear_pos.weight"
    u_key, pv_key = p + "pos_bias_u", p + "pos_bias_v"
    q_b_key, k_b_key, pos_b_key = p + "linear_q.bias", p + "linear_k.bias", p + "linear_pos.bias"

    d_ch = out[q_key].shape[0]
    for key in (k_key, pos_key):
        if out[key].shape[0] != d_ch:
            raise ValueError(f"{key} {out[key].shape} does not pair with the {d_ch} channels of {q_key}")
    wq = out[q_key].astype(np.float64)
    wk = out[k_key].astype(np.float64)
    wp = out[pos_key].astype(np.float64)
    pu = _read_bias64(out, u_key, d_ch)
    pv = _read_bias64(out, pv_key, d_ch)
    q_rows = augmented_rows(wq, _read_bias64(out, q_b_key, d_ch), pu, pv)
    k_rows = augmented_rows(
        np.concatenate([wk, wp], axis=1),
        _read_bias64(out, k_b_key, d_ch),
        _read_bias64(out, pos_b_key, d_ch),
    )
    qn_b = vector_norm_along(q_rows, axis=1, mode=mode)
    kn_b = vector_norm_along(k_rows, axis=1, mode=mode)
    r_qk_b = norm_imbalance_ratio(qn_b, kn_b)
    g_qk = balancing_scale(qn_b, kn_b)

    up = [
        _scale_tensor(out, key, g_qk.reshape(out[key].shape), candidates)
        for key in (u_key, pv_key, q_b_key)
        if key in out
    ]
    wq_new = _scale_tensor(out, q_key, g_qk[:, None], candidates)
    wk_new = _scale_tensor(out, k_key, 1.0 / g_qk[:, None], candidates)
    wp_new = _scale_tensor(out, pos_key, 1.0 / g_qk[:, None], candidates)
    down = [
        _scale_tensor(out, key, 1.0 / g_qk.reshape(out[key].shape), candidates)
        for key in (k_b_key, pos_b_key)
        if key in out
    ]

    qn_a = vector_norm_along(augmented_rows(wq_new, *up), axis=1, mode=mode)
    kn_a = vector_norm_along(augmented_rows(np.concatenate([wk_new, wp_new], axis=1), *down), axis=1, mode=mode)
    r_qk_a = norm_imbalance_ratio(qn_a, kn_a)
    metrics = {
        "qk_imbalance_before": r_qk_b,
        "qk_imbalance_after": r_qk_a,
        "qk_scale_min": float(np.min(g_qk)),
        "qk_scale_max": float(np.max(g_qk)),
    }
    return r_qk_b, r_qk_a, metrics


def balance_mha_gauges(
    weights: dict[str, np.ndarray],
    mode: BalanceMode = BalanceMode.L2,
) -> tuple[dict[str, np.ndarray], TransformStepReport]:
    """Equalizes bilinear MHA gauges (V <-> linear_out) and (Q,pos_bias <-> K,linear_pos).

    Channel i = head * head_dim + j of the D projection outputs enters attention only through
      ac = sum_i (q_i + u_i) * k_i,   bd = sum_i (q_i + v_i) * p_i,   out = W_out @ (probs @ v)
    with q = W_Q h + b_Q, k = W_K h + b_K, p = W_pos pos (+ b_pos), v = W_V h + b_V. So for g > 0 per channel:
      (a) (W_V[i, :], b_V[i]) *= g_v[i], W_out[:, i] /= g_v[i] leaves W_out @ (probs @ V) + b_out exact
          (probs mixes time steps, never channels; b_out is added after and stays).
      (b) (W_Q[i, :], b_Q[i], pos_u[i], pos_v[i]) *= g_q[i], (W_K[i, :], b_K[i], W_pos[i, :], b_pos[i]) /= g_q[i]
          leaves both score terms exact; one g_q serves both because q is shared by ac and bd.
    Biases are scaled where the checkpoint has them and count towards the balanced norms, so a channel with
    tiny weights and an ordinary bias cannot be scaled out of FP16 range. Dead or non-finite channels keep g = 1.

    Exact up to FP32 rounding. Row scalings leave per-row INT8 error unchanged except through the FP16 row
    scale; the column scaling of linear_out does change its rows, so the loader's worst-row rel-L2 for
    linear_out and for the concatenated qkv matrix is reported before and after.
    """
    resolved_mode = BalanceMode(mode)
    out = copy_weights(weights)
    layer_indices = discover_encoder_layer_indices(out)
    candidates: list[str] = []

    vo_ratio_before = 1.0
    vo_ratio_after = 1.0
    qk_ratio_before = 1.0
    qk_ratio_after = 1.0
    newly_promoted: list[str] = []
    l0_att_out_q8_before: float | None = None
    l0_att_out_q8_after: float | None = None
    l0_v_q8_before: float | None = None
    l0_v_q8_after: float | None = None
    per_layer: list[dict[str, Any]] = []

    for idx in layer_indices:
        p = encoder_layer_prefix(idx) + "self_attn."
        layer_rec: dict[str, Any] = {"layer": idx}
        q_key, k_key, v_key, o_key = (p + f"linear_{n}.weight" for n in ("q", "k", "v", "out"))
        pos_key, u_key, pv_key = p + "linear_pos.weight", p + "pos_bias_u", p + "pos_bias_v"
        has_vo = v_key in out and o_key in out
        has_qk = all(k in out for k in (q_key, k_key, pos_key, u_key, pv_key))
        has_qkv = all(k in out for k in (q_key, k_key, v_key))

        # The two blob matrices the gauge touches, as load_ane builds them (q, k, v are one 3D x D matrix).
        blob_mats: dict[str, tuple[tuple[str, ...], str]] = {}
        if has_qkv:
            blob_mats["qkv"] = ((q_key, k_key, v_key), p + "qkv")
        if has_vo:
            blob_mats["att_out"] = ((o_key,), o_key)
        blob_q8_before = {
            name: _ane_q8_worst_row(np.concatenate([out[k] for k in keys], axis=0))
            for name, (keys, _) in blob_mats.items()
        }

        if has_vo:
            r_vo_b, r_vo_a, vo_metrics = _balance_vo_pair(weights, out, p, resolved_mode, candidates)
            vo_ratio_before = max(vo_ratio_before, r_vo_b)
            vo_ratio_after = max(vo_ratio_after, r_vo_a)
            layer_rec.update(vo_metrics)
            if idx == 0:
                l0_att_out_q8_before = vo_metrics["att_out_q8_rel_l2_before"]
                l0_att_out_q8_after = vo_metrics["att_out_q8_rel_l2_after"]
                l0_v_q8_before = vo_metrics["v_q8_rel_l2_before"]
                l0_v_q8_after = vo_metrics["v_q8_rel_l2_after"]

        if has_qk:
            r_qk_b, r_qk_a, qk_metrics = _balance_qk_pair(out, p, resolved_mode, candidates)
            qk_ratio_before = max(qk_ratio_before, r_qk_b)
            qk_ratio_after = max(qk_ratio_after, r_qk_a)
            layer_rec.update(qk_metrics)

        # What the gauge can change downstream: the loader's FP16-promotion decision for the two blob matrices.
        for name, before in blob_q8_before.items():
            keys, label = blob_mats[name]
            after = _ane_q8_worst_row(np.concatenate([out[k] for k in keys], axis=0))
            layer_rec[f"{name}_ane_q8_worst_row_rel_l2_before"] = before
            layer_rec[f"{name}_ane_q8_worst_row_rel_l2_after"] = after
            if before <= Q8_OUTLIER_REL_L2 < after:
                newly_promoted.append(label)

        if len(layer_rec) > 1:
            per_layer.append(layer_rec)

    changed = collect_changed_keys(weights, out, candidates)
    delta = rel_l2_weight_delta(weights, out, changed)
    report = TransformStepReport(
        name="balance_mha_gauges",
        changed_tensors=changed,
        rel_l2_weight_delta=delta,
        metrics={
            "mode": resolved_mode.value,
            "layers_processed": len(per_layer),
            "vo_imbalance_ratio_before": vo_ratio_before,
            "vo_imbalance_ratio_after": vo_ratio_after,
            "qk_imbalance_ratio_before": qk_ratio_before,
            "qk_imbalance_ratio_after": qk_ratio_after,
            "ane_q8_newly_promoted_matrices": newly_promoted,
            "l0_att_out_q8_rel_l2_before": l0_att_out_q8_before,
            "l0_att_out_q8_rel_l2_after": l0_att_out_q8_after,
            "l0_v_q8_rel_l2_before": l0_v_q8_before,
            "l0_v_q8_rel_l2_after": l0_v_q8_after,
            "per_layer": per_layer,
        },
    )
    return out, report


def ln_variance_alpha_floor(min_var: float, max_ln_eps_ratio: float = LN_MAX_EPS_OVER_MIN_VAR) -> float:
    """Smallest alpha in (0, 1] that keeps LN_EPS_FP16 / (alpha^2 * min_var) <= max_ln_eps_ratio.

    alpha >= sqrt(LN_EPS_FP16 / (max_ln_eps_ratio * min_var)), capped at 1 because the gauge never scales a
    stream up: a layer whose variance is already below LN_EPS_FP16 / max_ln_eps_ratio (min_var = 0 included)
    gets 1.0, i.e. is not scaled at all. min_var = +inf (no frame measured) gives 0, no constraint.
    """
    if math.isnan(min_var) or min_var < 0.0:
        raise ValueError(f"min_var must be >= 0, got {min_var}")
    if math.isnan(max_ln_eps_ratio) or max_ln_eps_ratio <= 0.0:
        raise ValueError(f"max_ln_eps_ratio must be > 0, got {max_ln_eps_ratio}")
    bound = max_ln_eps_ratio * min_var  # in [0, inf]; inf * 0 cannot occur, both factors are checked above
    if bound <= LN_EPS_FP16:
        return 1.0
    return math.sqrt(LN_EPS_FP16 / bound)


def residual_stream_alphas(
    layer_sum_x2: Sequence[float],
    *,
    target_sum_x2: float = LN_UNGUARDED_TARGET_SUM_X2,
    min_alpha_l0: float | None = 0.05,
    layer_min_var: Sequence[float] | None = None,
    max_ln_eps_ratio: float = LN_MAX_EPS_OVER_MIN_VAR,
) -> list[float]:
    """alpha_l = min(1, sqrt(target / S_l)) for the measured worst-frame S_l = max sum(x^2) of layer l, floored.

    The gauge never scales a stream up (alpha <= 1) and leaves a layer with S_l <= target alone. Two floors
    keep the fixed LayerNorm epsilon negligible against the scaled variance alpha_l^2 * var:

      * Layer 0 reads the subsampling output, whose worst frame (0 dBFS impulses) is orders of magnitude above
        its typical frame and whose quietest frames have variance ~0, so no variance statistic is meaningful
        there: with `min_alpha_l0` set, alpha_0 is clamped from below by that constant. `min_alpha_l0=None`
        leaves layer 0 to the sum bound alone.
      * Layers 1.. read a LayerNorm output. With `layer_min_var` (smallest centered variance seen at the
        layer's LayerNorm inputs), alpha_l >= `ln_variance_alpha_floor(min_var_l, max_ln_eps_ratio)`, i.e.
        LN_EPS_FP16 / (alpha_l^2 * min_var_l) <= max_ln_eps_ratio wherever that is attainable with alpha <= 1.
        Without `layer_min_var` there is no variance floor and alpha_l follows the sum bound alone.

    A floored layer keeps S_l * alpha_l^2 > target and therefore still needs the LayerNorm peak guard: when
    the sum bound and the variance bound conflict, the variance bound wins and the guard pays for it.
    """
    if not (math.isfinite(target_sum_x2) and 0.0 < target_sum_x2 < ANE_M2_ACC_LIMIT):
        raise ValueError(f"target_sum_x2 must be in (0, {ANE_M2_ACC_LIMIT:g}), got {target_sum_x2}")
    if min_alpha_l0 is not None and not (math.isfinite(min_alpha_l0) and 0.0 < min_alpha_l0 <= 1.0):
        raise ValueError(f"min_alpha_l0 must be in (0, 1] or None, got {min_alpha_l0}")
    if layer_min_var is not None and len(layer_min_var) != len(layer_sum_x2):
        raise ValueError(f"layer_min_var has {len(layer_min_var)} entries, layer_sum_x2 has {len(layer_sum_x2)}")
    alphas: list[float] = []
    for l_idx, raw in enumerate(layer_sum_x2):
        sx2 = float(raw)
        if not math.isfinite(sx2) or sx2 < 0.0:
            raise ValueError(f"layer_sum_x2[{l_idx}] must be finite and >= 0, got {raw}")
        alpha = 1.0 if sx2 <= target_sum_x2 else math.sqrt(target_sum_x2 / sx2)
        if l_idx == 0:
            if min_alpha_l0 is not None:
                alpha = max(alpha, float(min_alpha_l0))
        elif layer_min_var is not None:
            alpha = max(alpha, ln_variance_alpha_floor(float(layer_min_var[l_idx]), max_ln_eps_ratio))
        alphas.append(alpha)
    return alphas


def _residual_gauge_keys(weights: dict[str, np.ndarray], layer_idx: int) -> tuple[list[str], list[str]]:
    """(tensors that write layer `layer_idx`'s stream base, tensors of its four residual branch outputs)."""
    if layer_idx == 0:
        base = ["encoder.pre_encode.out.weight", "encoder.pre_encode.out.bias"]
    else:
        prev = encoder_layer_prefix(layer_idx - 1)
        base = [prev + "norm_out.weight", prev + "norm_out.bias"]
    missing = [k for k in base if k not in weights]
    if missing:
        raise KeyError(f"residual gauge of layer {layer_idx}: missing {missing}")
    p = encoder_layer_prefix(layer_idx)
    branch: list[str] = []
    for suffix in RESIDUAL_BRANCH_WEIGHT_SUFFIXES:
        if p + suffix not in weights:
            raise KeyError(f"residual gauge of layer {layer_idx}: missing {p + suffix}")
        branch.append(p + suffix)
        bias_key = p + suffix.removesuffix("weight") + "bias"
        if bias_key in weights:
            branch.append(bias_key)
    return base, branch


def apply_residual_scale_gauge(weights: dict[str, np.ndarray], alphas: Sequence[float]) -> dict[str, np.ndarray]:
    """Applies the Pre-LN residual-stream scale gauge x_l -> alpha_l * x_l to every encoder layer.

    Layer l's stream is x = base + sum of four branch outputs, where base is pre_encode.out (l = 0) or
    norm_out of layer l - 1, and each branch is W_branch @ f(LayerNorm(stream)). Scaling the base's
    (weight, bias) and the four W_branch (and their biases where present) by alpha_l scales every stream
    value of layer l by alpha_l; all five readers are LayerNorms, and layer l's own norm_out re-normalizes
    the result, so nothing downstream of layer l sees alpha_l.
    """
    layer_indices = discover_encoder_layer_indices(weights)
    if len(alphas) != len(layer_indices):
        raise ValueError(f"Expected {len(layer_indices)} alphas, got {len(alphas)}")
    out = copy_weights(weights)
    for l_idx, alpha in zip(layer_indices, alphas, strict=True):
        a = float(alpha)
        if not (math.isfinite(a) and a > 0.0):
            raise ValueError(f"alpha[{l_idx}] must be finite and > 0, got {alpha}")
        if a == 1.0:
            continue
        base, branch = _residual_gauge_keys(out, l_idx)
        for key in base + branch:
            out[key] = (out[key].astype(np.float64) * a).astype(out[key].dtype)
    return out


def _fp16_subnormal_count(arr: np.ndarray) -> int:
    """Non-zero entries below the smallest normal FP16 (they lose mantissa bits or flush to zero on ANE)."""
    mag = np.abs(arr.astype(np.float64))
    return int(np.sum((mag > 0.0) & (mag < FP16_MIN_NORMAL)))


def balance_residual_stream_gauge(
    weights: dict[str, np.ndarray],
    *,
    layer_sum_x2: Sequence[float],
    target_sum_x2: float = LN_UNGUARDED_TARGET_SUM_X2,
    min_alpha_l0: float | None = 0.05,
    layer_min_var: Sequence[float] | None = None,
    max_ln_eps_ratio: float = LN_MAX_EPS_OVER_MIN_VAR,
) -> tuple[dict[str, np.ndarray], TransformStepReport]:
    """Residual-stream scale gauge that brings sum(x^2) at every LayerNorm input under `target_sum_x2`.

    `layer_sum_x2[l]` is the measured maximum over frames and over the five LayerNorm inputs of layer l of
    sum_c x_c^2 (`per_layer_max[l]["raw_ln_max_sum_x2"]` of `ane-weights audit-ane`, or
    `transforms.measure_residual_ln_stats`). With alpha_l from `residual_stream_alphas`, the gauge of
    `apply_residual_scale_gauge` multiplies each of those sums by alpha_l^2, so a layer that is not clamped
    ends at min(S_l, target) < 32,768 and its LayerNorms need no peak guard on the frames measured.

    What is and is not invariant:
      * LayerNorm(alpha * x; eps) == LayerNorm(x; eps / alpha^2). The function is unchanged only as far as
        eps / alpha^2 stays negligible against the per-frame variance. `layer_min_var` (the smallest centered
        variance seen at layer l's LayerNorm inputs, `per_layer_max[l]["raw_ln_min_var"]` of `audit-ane`)
        enforces that for L1..: alpha_l is floored so that `eps_over_min_var_after` <= `max_ln_eps_ratio`
        wherever alpha <= 1 allows it. A layer the floor holds above the target is reported in
        `variance_limited_layers` and in `layers_needing_ln_guard`.
      * The bound is empirical: it holds for the frames in `layer_sum_x2`, with a margin of
        32,768 / target (2.67x in sum(x^2), 1.63x in amplitude) for louder ones.
      * The guarded graph normalizes x / max(0.25 * peak, 1); a layer whose guard is dropped trades that
        per-frame rescale for the static alpha_l.
    Scaling a matrix by one scalar leaves per-row INT8 error unchanged except through the 2^-14 floor of the
    FP16 row scale; matrices pushed over the promotion threshold that way are listed in the report.
    """
    layer_indices = discover_encoder_layer_indices(weights)
    n_layers = len(layer_indices)
    if len(layer_sum_x2) != n_layers:
        raise ValueError(f"layer_sum_x2 has {len(layer_sum_x2)} entries, checkpoint has {n_layers} encoder layers")
    if layer_min_var is not None and len(layer_min_var) != n_layers:
        raise ValueError(f"layer_min_var has {len(layer_min_var)} entries, checkpoint has {n_layers} encoder layers")
    alphas = residual_stream_alphas(
        layer_sum_x2,
        target_sum_x2=target_sum_x2,
        min_alpha_l0=min_alpha_l0,
        layer_min_var=layer_min_var,
        max_ln_eps_ratio=max_ln_eps_ratio,
    )
    out = apply_residual_scale_gauge(weights, alphas)

    candidates: list[str] = []
    newly_promoted: list[str] = []
    guarded_layers: list[int] = []
    variance_limited: list[int] = []
    per_layer: list[dict[str, Any]] = []
    subnormal_before = 0
    subnormal_after = 0
    tol = 1.0 + 1e-9
    for pos, l_idx in enumerate(layer_indices):
        alpha = alphas[pos]
        sx2_before = float(layer_sum_x2[pos])
        sx2_after = sx2_before * alpha * alpha
        needs_guard = sx2_after > target_sum_x2 * tol
        if needs_guard:
            guarded_layers.append(l_idx)
        rec: dict[str, Any] = {
            "layer": l_idx,
            "alpha": alpha,
            "sum_x2_before": sx2_before,
            "sum_x2_after": sx2_after,
            "needs_ln_guard": needs_guard,
        }
        if layer_min_var is not None:
            var_after = float(layer_min_var[pos]) * alpha * alpha
            rec["min_var_before"] = float(layer_min_var[pos])
            rec["eps_over_min_var_after"] = LN_EPS_FP16 / var_after if var_after > 0.0 else math.inf
            # The variance floor, not the sum bound, decided alpha: the layer was over target and stays over it.
            rec["variance_limited"] = pos > 0 and needs_guard
            if rec["variance_limited"]:
                variance_limited.append(l_idx)
        base, branch = _residual_gauge_keys(out, l_idx)
        candidates.extend(base + branch)
        for key in base + branch:
            subnormal_before += _fp16_subnormal_count(weights[key])
            subnormal_after += _fp16_subnormal_count(out[key])
        for key in branch:
            if not key.endswith(".weight"):
                continue
            mul = ane_linear_mul_scale(key)
            before = _ane_q8_worst_row(weights[key].reshape(weights[key].shape[0], -1) * np.float32(mul))
            after = _ane_q8_worst_row(out[key].reshape(out[key].shape[0], -1) * np.float32(mul))
            if before <= Q8_OUTLIER_REL_L2 < after:
                newly_promoted.append(key)
        per_layer.append(rec)

    if not guarded_layers:
        recommended = LnGuard.NONE
    elif guarded_layers == [0]:
        recommended = LnGuard.L0_ONLY
    else:
        recommended = LnGuard.ALL
    changed = collect_changed_keys(weights, out, candidates)
    eps_ratios = [rec["eps_over_min_var_after"] for rec in per_layer if "eps_over_min_var_after" in rec]
    report = TransformStepReport(
        name="balance_residual_stream_gauge",
        changed_tensors=changed,
        rel_l2_weight_delta=rel_l2_weight_delta(weights, out, changed),
        metrics={
            "target_sum_x2": float(target_sum_x2),
            "min_alpha_l0": min_alpha_l0,
            "max_ln_eps_ratio": float(max_ln_eps_ratio) if layer_min_var is not None else None,
            "variance_limited_layers": variance_limited,
            "alphas": alphas,
            "alpha_min": min(alphas, default=1.0),
            "max_sum_x2_before": max((float(v) for v in layer_sum_x2), default=0.0),
            "max_sum_x2_after_unguarded_layers": max(
                (rec["sum_x2_after"] for rec in per_layer if not rec["needs_ln_guard"]), default=0.0
            ),
            "layers_needing_ln_guard": guarded_layers,
            "recommended_ln_guard": recommended.value,
            "max_eps_over_min_var_after": max(eps_ratios) if eps_ratios else None,
            "ane_q8_newly_promoted_matrices": newly_promoted,
            "fp16_subnormal_entries_before": subnormal_before,
            "fp16_subnormal_entries_after": subnormal_after,
            "per_layer": per_layer,
        },
    )
    return out, report


def center_joint_softmax_nullspace(
    weights: dict[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], TransformStepReport]:
    """Removes column means from joint.joint_net.2 token and duration output slices.

    Softmax depends only on pairwise logit differences (softmax(z - c*1) == softmax(z)), so
    subtracting the per-column mean across token+blank rows [0:VOCAB+1] and independently across
    duration rows [VOCAB+1:OUTPUTS], plus the slice bias means, preserves post-softmax
    probabilities and greedy tokens identically up to FP32 rounding while cutting systematic bias
    and dynamic range inside INT8 decoding. Raw logits do shift, so anything thresholding them
    unnormalised is not invariant. A missing or mis-shaped bias is left as is; the weight centring
    alone is still softmax invariant.

    Raises ValueError unless the head is 2D with exactly OUTPUTS (tokens + blank + durations) rows.
    """
    out = copy_weights(weights)
    w_key = "joint.joint_net.2.weight"
    b_key = "joint.joint_net.2.bias"
    if w_key not in out or out[w_key].ndim != 2:
        raise ValueError(f"Expected 2D {w_key} in checkpoint")
    if out[w_key].shape[0] != OUTPUTS:
        raise ValueError(f"Expected {OUTPUTS} output rows in {w_key}, got {out[w_key].shape}")

    tok_end = VOCAB + 1
    w64 = out[w_key].astype(np.float64, copy=True)
    tok_mean_before = float(np.mean(w64[:tok_end]))
    dur_mean_before = float(np.mean(w64[tok_end:]))
    q8_before = float(np.max(_rows_q8_rel_l2_max(w64)))

    w64[:tok_end] -= np.mean(w64[:tok_end], axis=0, keepdims=True)
    w64[tok_end:] -= np.mean(w64[tok_end:], axis=0, keepdims=True)
    out[w_key] = w64.astype(out[w_key].dtype)

    tok_b_mean_before = 0.0
    tok_b_mean_after = 0.0
    dur_b_mean_before = 0.0
    dur_b_mean_after = 0.0
    candidates = [w_key]
    if b_key in out and out[b_key].shape == (w64.shape[0],):
        b64 = out[b_key].astype(np.float64, copy=True)
        tok_b_mean_before = float(np.mean(b64[:tok_end]))
        dur_b_mean_before = float(np.mean(b64[tok_end:]))
        b64[:tok_end] -= tok_b_mean_before
        b64[tok_end:] -= dur_b_mean_before
        out[b_key] = b64.astype(out[b_key].dtype)
        tok_b_mean_after = float(np.mean(out[b_key][:tok_end].astype(np.float64)))
        dur_b_mean_after = float(np.mean(out[b_key][tok_end:].astype(np.float64)))
        candidates.append(b_key)

    q8_after = float(np.max(_rows_q8_rel_l2_max(out[w_key].astype(np.float64))))
    changed = collect_changed_keys(weights, out, candidates)
    return out, TransformStepReport(
        name="center_joint_softmax_nullspace",
        changed_tensors=changed,
        rel_l2_weight_delta=rel_l2_weight_delta(weights, out, changed),
        metrics={
            "tok_weight_mean_before": tok_mean_before,
            "tok_weight_mean_after": float(np.mean(out[w_key][:tok_end].astype(np.float64))),
            "dur_weight_mean_before": dur_mean_before,
            "dur_weight_mean_after": float(np.mean(out[w_key][tok_end:].astype(np.float64))),
            "tok_bias_mean_before": tok_b_mean_before,
            "tok_bias_mean_after": tok_b_mean_after,
            "dur_bias_mean_before": dur_b_mean_before,
            "dur_bias_mean_after": dur_b_mean_after,
            "joint_out_q8_max_rel_l2_before": q8_before,
            "joint_out_q8_max_rel_l2_after": q8_after,
        },
    )


def balance_pre_ln_columns(
    weights: dict[str, np.ndarray],
    max_scale: float = 4.0,
) -> tuple[dict[str, np.ndarray], TransformStepReport]:
    """Equilibrates LayerNorm affine scales (gamma, beta) with downstream input column norms.

    For each Pre-LN -> Linear block across all encoder layers and final norm_out -> joint.enc,
    dividing W[:, j] by d_j while multiplying (gamma_j, beta_j) by d_j preserves W @ LN(x)
    identically up to FP32 rounding. Note: linear_pos takes positional encodings, not norm_self_att,
    so it is left untouched.

    d_j is the column norm over the block's consumers relative to its median, clipped to
    [1/max_scale, max_scale]. A column keeps d_j = 1 when its norm is zero or non-finite, when
    |gamma_j| < 1e-3, or when the scaled |gamma_j| or |beta_j| would exceed 64. Blocks with a missing
    tensor are skipped; `blocks_balanced` reports how many were rewritten. LayerNorm outputs grow by
    up to max_scale, so re-run the ANE accumulator audit before exporting the result.
    """
    if max_scale < 1.0 or not math.isfinite(max_scale):
        raise ValueError(f"max_scale must be finite and >= 1.0, got {max_scale}")
    out = copy_weights(weights)
    layer_indices = discover_encoder_layer_indices(out)
    blocks: list[tuple[str, list[str]]] = []
    for idx in layer_indices:
        p = encoder_layer_prefix(idx)
        blocks.extend(
            [
                (p + "norm_feed_forward1", [p + "feed_forward1.linear1.weight"]),
                (
                    p + "norm_self_att",
                    [
                        p + "self_attn.linear_q.weight",
                        p + "self_attn.linear_k.weight",
                        p + "self_attn.linear_v.weight",
                    ],
                ),
                (p + "norm_conv", [p + "conv.pointwise_conv1.weight"]),
                (p + "norm_feed_forward2", [p + "feed_forward2.linear1.weight"]),
            ]
        )
    if layer_indices and "joint.enc.weight" in out:
        blocks.append((encoder_layer_prefix(layer_indices[-1]) + "norm_out", ["joint.enc.weight"]))

    candidates: list[str] = []
    blocks_balanced = 0
    col_cv_before = 0.0
    col_cv_after = 0.0
    max_applied = 1.0

    for ln_prefix, w_keys in blocks:
        g_key = ln_prefix + ".weight"
        b_key = ln_prefix + ".bias"
        if g_key not in out or b_key not in out or not all(k in out for k in w_keys):
            continue
        g = out[g_key].astype(np.float64)
        b = out[b_key].astype(np.float64)
        col_sq = np.zeros_like(g)
        for key in w_keys:
            mat = out[key].reshape(out[key].shape[0], -1).astype(np.float64)
            col_sq += np.sum(mat * mat, axis=0)
        col_n = np.sqrt(col_sq)
        pos_mask = np.isfinite(col_n) & (col_n > 0.0)
        if not np.any(pos_mask):
            continue
        col_cv_before = max(col_cv_before, float(np.std(col_n) / max(float(np.mean(col_n)), 1e-12)))
        med = float(np.median(col_n[pos_mask]))
        d = np.clip(col_n / max(med, 1e-12), 1.0 / max_scale, max_scale)
        safe = pos_mask & (np.abs(g) >= 1e-3) & (np.abs(g * d) <= 64.0) & (np.abs(b * d) <= 64.0)
        d = np.where(safe, d, 1.0)
        max_applied = max(max_applied, float(np.max(np.maximum(d, 1.0 / d))))
        out[g_key] = (g * d).astype(out[g_key].dtype)
        out[b_key] = (b * d).astype(out[b_key].dtype)
        candidates.extend((g_key, b_key))
        col_sq_after = np.zeros_like(g)
        for key in w_keys:
            mat = out[key].reshape(out[key].shape[0], -1).astype(np.float64)
            out[key] = (mat / d[None, :]).astype(out[key].dtype).reshape(out[key].shape)
            candidates.append(key)
            mat_a = out[key].reshape(out[key].shape[0], -1).astype(np.float64)
            col_sq_after += np.sum(mat_a * mat_a, axis=0)
        col_na = np.sqrt(col_sq_after)
        col_cv_after = max(col_cv_after, float(np.std(col_na) / max(float(np.mean(col_na)), 1e-12)))
        blocks_balanced += 1

    changed = collect_changed_keys(weights, out, candidates)
    return out, TransformStepReport(
        name="balance_pre_ln_columns",
        changed_tensors=changed,
        rel_l2_weight_delta=rel_l2_weight_delta(weights, out, changed),
        metrics={
            "max_scale": float(max_scale),
            "blocks_balanced": blocks_balanced,
            "col_norm_cv_max_before": col_cv_before,
            "col_norm_cv_max_after": col_cv_after,
            "max_applied_scale": max_applied,
        },
    )


__all__ = [
    "apply_residual_scale_gauge",
    "augmented_rows",
    "balance_conv_bn_gauge",
    "balance_mha_gauges",
    "balance_pre_ln_columns",
    "balance_residual_stream_gauge",
    "balancing_scale",
    "center_joint_softmax_nullspace",
    "center_residual_nullspace",
    "collect_changed_keys",
    "copy_weights",
    "gauge_balanceable",
    "ln_variance_alpha_floor",
    "norm_imbalance_ratio",
    "rel_l2_weight_delta",
    "residual_stream_alphas",
    "vector_norm_along",
]
