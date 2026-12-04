"""Exact M2 ANE fixed-point running-sum & sticky-Inf cliff auditor across all 24 Parakeet layers."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

from ane_weights.ane_oracle import (
    _audit_dw_conv_m2,
    _audit_layer_norm_m2,
    _audit_linear_op,
    _audit_mha_matmuls_m2,
    accurate_sigmoid_np,
    accurate_silu_np,
    parakeet_ane_q8_plan,
)
from ane_weights.audio import build_stress_audio_clips, compute_mel
from ane_weights.gauges import static_accumulator_certificate
from ane_weights.parakeet_ref import (
    ParakeetMLX,
    _dw_conv1d,
    _rel_shift,
    cap_mlx_cache,
    relative_positions_mlx,
)
from ane_weights.policy import (
    ANE_M2_ACC_LIMIT,
    ANE_M2_DENORM_EXP,
    ANE_M2_DROP_EXP_SUM,
    ANE_M2_TICK_SCALE,
    DW_CONV_L1_PRESCALE_THRESHOLD,
    DW_CONV_PRESCALE,
    LINEAR2_PRE_SCALE,
    LN_EPS_FP16,
    LN_PEAK_GUARD_FLOOR,
    LN_PEAK_GUARD_SCALE,
    LnGuard,
    conformer_bn_scale,
    fold_conformer_bn,
    is_ane_forced_fp16_linear,
    ln_is_guarded,
)
from ane_weights.safetensors_io import load_safetensors_numpy, resolve_safetensors_path
from ane_weights.types import (
    D_MODEL,
    HEAD_DIM,
    HEADS,
    KERNEL,
    LAYERS,
    MagMode,
)

_ENCODER_LINEAR_OPS: tuple[str, ...] = (
    "ff1_up",
    "ff1_down",
    "qkv",
    "att_out",
    "pw1",
    "pw2",
    "ff2_up",
    "ff2_down",
)
_LN_TAGS: tuple[str, ...] = ("ff1", "att", "conv", "ff2", "out")
_FORCED_FP16_OP_SUFFIXES: dict[str, str] = {
    "att_out": "self_attn.linear_out",
    "pw2": "conv.pointwise_conv2",
}


def _merge_stat(acc: dict[str, Any], key: str, val: float, mode: str = "max") -> None:
    if key not in acc:
        acc[key] = val
    elif mode == "max":
        acc[key] = max(acc[key], val)
    else:
        acc[key] = acc[key] + val


def _build_encoder_layer_plan(weights: dict[str, np.ndarray], l_idx: int) -> dict[str, Any]:
    """Builds FP16 + Q8 audit plans for one FastConformer layer matching parakeet_ane.cpp.

    Every linear gets the uniform-Q8 plan (outlier promotion only), so `q8_prescale` reports what an all-Q8
    encoder would accumulate; _record_linear_audit substitutes FP16 for the ops load_ane keeps in FP16.
    """
    p = f"encoder.layers.{l_idx}."
    qkv_w = np.concatenate(
        [
            weights[p + "self_attn.linear_q.weight"],
            weights[p + "self_attn.linear_k.weight"],
            weights[p + "self_attn.linear_v.weight"],
        ],
        axis=0,
    )
    # BatchNorm fold in FP32 with a sequential L1 sum, the arithmetic load_ane (parakeet_ane.cpp) runs before
    # rounding to FP16, so the audited kernels and the set of 1/8-scaled channels are the ones in the blob.
    gamma = weights[p + "conv.batch_norm.weight"]
    var = weights[p + "conv.batch_norm.running_var"]
    dw_w, dw_b = fold_conformer_bn(
        gamma,
        weights[p + "conv.batch_norm.bias"],
        weights[p + "conv.batch_norm.running_mean"],
        var,
        weights[p + "conv.depthwise_conv.weight"].reshape(D_MODEL, KERNEL, 1),
    )
    dw_l1 = np.cumsum(np.abs(dw_w[:, :, 0]), axis=1, dtype=np.float32)[:, -1]
    dw_ch_scale = np.where(
        dw_l1 > np.float32(DW_CONV_L1_PRESCALE_THRESHOLD),
        np.float32(DW_CONV_PRESCALE),
        np.float32(1.0),
    )
    dw_w_fixed = dw_w * dw_ch_scale[:, None, None]
    dw_b_fixed = dw_b * dw_ch_scale
    return {
        "ff1_up": parakeet_ane_q8_plan(weights[p + "feed_forward1.linear1.weight"], 1.0),
        "ff1_down": parakeet_ane_q8_plan(weights[p + "feed_forward1.linear2.weight"], LINEAR2_PRE_SCALE),
        "qkv": parakeet_ane_q8_plan(qkv_w, 1.0),
        "att_out": parakeet_ane_q8_plan(weights[p + "self_attn.linear_out.weight"], 1.0),
        "pw1": parakeet_ane_q8_plan(weights[p + "conv.pointwise_conv1.weight"].reshape(2 * D_MODEL, D_MODEL), 1.0),
        "pw2": parakeet_ane_q8_plan(weights[p + "conv.pointwise_conv2.weight"].reshape(D_MODEL, D_MODEL), 1.0),
        "ff2_up": parakeet_ane_q8_plan(weights[p + "feed_forward2.linear1.weight"], 1.0),
        "ff2_down": parakeet_ane_q8_plan(weights[p + "feed_forward2.linear2.weight"], LINEAR2_PRE_SCALE),
        "dw_w_f16": dw_w.astype(np.float16),
        "dw_b_f16": dw_b.astype(np.float16),
        "dw_w_fixed_f16": dw_w_fixed.astype(np.float16),
        "dw_b_fixed_f16": dw_b_fixed.astype(np.float16),
        "dw_scaled_channels": int(np.sum(dw_l1 > DW_CONV_L1_PRESCALE_THRESHOLD)),
        "bn_max_abs_scale": float(np.max(np.abs(conformer_bn_scale(gamma, var)))),
        "pos_w": weights[p + "self_attn.linear_pos.weight"].astype(np.float32),
        "pos_u": weights[p + "self_attn.pos_bias_u"].astype(np.float16),
        "pos_v": weights[p + "self_attn.pos_bias_v"].astype(np.float16),
        "norms": {
            "ff1": (weights[p + "norm_feed_forward1.weight"], weights[p + "norm_feed_forward1.bias"]),
            "att": (weights[p + "norm_self_att.weight"], weights[p + "norm_self_att.bias"]),
            "conv": (weights[p + "norm_conv.weight"], weights[p + "norm_conv.bias"]),
            "ff2": (weights[p + "norm_feed_forward2.weight"], weights[p + "norm_feed_forward2.bias"]),
            "out": (weights[p + "norm_out.weight"], weights[p + "norm_out.bias"]),
        },
    }


def _run_layer_norm_step(
    x_in_f16: np.ndarray,
    nw: np.ndarray,
    nb: np.ndarray,
    tag: str,
    l_rec: dict[str, Any],
    cat: dict[str, Any],
    guarded: bool = True,
) -> np.ndarray:
    """Audits LayerNorm M2 accumulators and returns the FP16 LayerNorm output of the emitted graph.

    `guarded` selects the graph: x / max(0.25 * peak, 1) before the LayerNorm, or the bare 1-op LayerNorm.
    """
    audit_ln = _audit_layer_norm_m2(x_in_f16)
    l_rec[f"ln_{tag}"] = audit_ln
    _merge_stat(cat, "raw_ln_max_sum_x2", audit_ln["raw_sum_x2_max_abs_running"])
    _merge_stat(cat, "raw_ln_max_abs_x", audit_ln["max_abs_x"])
    _merge_stat(cat, "raw_ln_max_rms", audit_ln["max_rms"])
    _merge_stat(cat, "raw_ln_sticky_inf_instances", audit_ln["raw_sum_x2_sticky_inf_frames"], "sum")
    _merge_stat(cat, "peak_norm_ln_max_sum_x2", audit_ln["peak_norm_sum_x2_max_abs_running"])
    _merge_stat(cat, "peak_norm_ln_sticky_inf_instances", audit_ln["peak_norm_sum_x2_sticky_inf_frames"], "sum")
    _merge_stat(cat, "peak_norm_025_ln_max_sum_x2", audit_ln["peak_norm_025_sum_x2_max_abs_running"])
    _merge_stat(cat, "peak_norm_025_ln_sticky_inf_instances", audit_ln["peak_norm_025_sum_x2_sticky_inf_frames"], "sum")

    om = cat["ops_max"].setdefault(
        f"ln_{tag}",
        {
            "max_sum_x2": 0.0,
            "max_abs_x": 0.0,
            "sticky_inf": 0,
            "peak_norm_max_sum_x2": 0.0,
            "peak_norm_025_max_sum_x2": 0.0,
        },
    )
    om["max_sum_x2"] = max(om["max_sum_x2"], audit_ln["raw_sum_x2_max_abs_running"])
    om["max_abs_x"] = max(om["max_abs_x"], audit_ln["max_abs_x"])
    om["sticky_inf"] += audit_ln["raw_sum_x2_sticky_inf_frames"]
    om["peak_norm_max_sum_x2"] = max(om["peak_norm_max_sum_x2"], audit_ln["peak_norm_sum_x2_max_abs_running"])
    om["peak_norm_025_max_sum_x2"] = max(
        om["peak_norm_025_max_sum_x2"], audit_ln["peak_norm_025_sum_x2_max_abs_running"]
    )

    # The guarded MilFunc::layer_norm normalizes x / max(0.25 * peak, 1), not x: with the fixed epsilon 2^-14 the
    # two differ by the factor sqrt(var + eps * scale^2) / sqrt(var + eps) whenever the frame peak exceeds 4.
    if guarded:
        peak = np.max(np.abs(x_in_f16), axis=-1, keepdims=True)
        safe_peak = np.maximum(
            (peak * np.float16(LN_PEAK_GUARD_SCALE)).astype(np.float16),
            np.float16(LN_PEAK_GUARD_FLOOR),
        )
        xf = (x_in_f16.astype(np.float32) / safe_peak.astype(np.float32)).astype(np.float16).astype(np.float32)
    else:
        xf = x_in_f16.astype(np.float32)
    mu = np.mean(xf, axis=-1, keepdims=True)
    diff = xf - mu
    var = np.mean(diff * diff, axis=-1, keepdims=True)
    out = diff / np.sqrt(var + np.float32(LN_EPS_FP16)) * nw[None, :] + nb[None, :]
    return out.astype(np.float16)


def _merge_linear_cat_stats(
    cat: dict[str, Any],
    fp: dict[str, Any],
    q8: dict[str, Any],
    after: dict[str, Any],
) -> None:
    """Aggregates FP16, Q8 pre-scale, and Q8 after-fix linear accumulator stats into a category summary."""
    _merge_stat(cat, "conv1x1_fp16_max_running_sum", fp["max_abs_running_sum"])
    _merge_stat(cat, "conv1x1_fp16_sticky_inf_elements", fp["sticky_inf_count"], "sum")
    _merge_stat(cat, "conv1x1_q8_prescale_max_running_sum", q8["max_abs_running_sum"])
    _merge_stat(cat, "conv1x1_q8_prescale_sticky_inf_elements", q8["sticky_inf_count"], "sum")
    _merge_stat(cat, "conv1x1_q8_after_fix_max_running_sum", after["max_abs_running_sum"])
    _merge_stat(cat, "conv1x1_q8_after_fix_sticky_inf_elements", after["sticky_inf_count"], "sum")


def _record_linear_audit(
    op_name: str,
    res_dict: dict[str, Any],
    l_idx: int,
    l_rec: dict[str, Any],
    cat: dict[str, Any],
) -> None:
    """Records FP16, Q8 pre-scale, and Q8 after-fix accumulator metrics for one linear op."""
    l_rec[op_name] = res_dict
    fp = res_dict["fp16"]
    q8 = res_dict["q8_prescale"]
    suffix = _FORCED_FP16_OP_SUFFIXES.get(op_name)
    kept_fp16 = suffix is not None and is_ane_forced_fp16_linear(f"encoder.layers.{l_idx}.{suffix}")
    after = fp if kept_fp16 else q8
    res_dict["q8_after_fix"] = after

    _merge_linear_cat_stats(cat, fp, q8, after)

    om = cat["ops_max"].setdefault(
        op_name,
        {
            "fp16_max_running": 0.0,
            "fp16_sticky_inf": 0,
            "q8_prescale_max_running": 0.0,
            "q8_prescale_sticky_inf": 0,
            "q8_promoted_layers": 0,
        },
    )
    om["fp16_max_running"] = max(om["fp16_max_running"], fp["max_abs_running_sum"])
    om["fp16_sticky_inf"] += fp["sticky_inf_count"]
    om["q8_prescale_max_running"] = max(om["q8_prescale_max_running"], q8["max_abs_running_sum"])
    om["q8_prescale_sticky_inf"] += q8["sticky_inf_count"]
    if res_dict["q8_promoted_to_fp16"]:
        om["q8_promoted_layers"] += 1


def _audit_ffn_block(
    x_in_f16: np.ndarray,
    pl: dict[str, Any],
    prefix: str,
    l_idx: int,
    l_rec: dict[str, Any],
    cat: dict[str, Any],
    guarded: bool = True,
) -> np.ndarray:
    """Audits one Macaron feed-forward block (LayerNorm -> up -> SiLU -> down + residual)."""
    h_norm = _run_layer_norm_step(x_in_f16, *pl["norms"][prefix], prefix, l_rec, cat, guarded)
    up_op = f"{prefix}_up"
    down_op = f"{prefix}_down"
    _record_linear_audit(up_op, _audit_linear_op(h_norm, pl[up_op]), l_idx, l_rec, cat)
    up_out = (h_norm.astype(np.float32) @ pl[up_op]["w_fp16"].astype(np.float32).T).astype(np.float16)
    act = accurate_silu_np(up_out)
    _record_linear_audit(down_op, _audit_linear_op(act, pl[down_op]), l_idx, l_rec, cat)
    down_out = (act.astype(np.float32) @ pl[down_op]["w_fp16"].astype(np.float32).T).astype(np.float16)
    return (x_in_f16.astype(np.float32) + down_out.astype(np.float32)).astype(np.float16)


def _init_category_acc() -> dict[str, Any]:
    return {
        "clips": 0,
        "frames": 0,
        "raw_ln_max_sum_x2": 0.0,
        "raw_ln_max_abs_x": 0.0,
        "raw_ln_max_rms": 0.0,
        "raw_ln_sticky_inf_instances": 0,
        "peak_norm_ln_max_sum_x2": 0.0,
        "peak_norm_ln_sticky_inf_instances": 0,
        "peak_norm_025_ln_max_sum_x2": 0.0,
        "peak_norm_025_ln_sticky_inf_instances": 0,
        "conv1x1_fp16_max_running_sum": 0.0,
        "conv1x1_fp16_sticky_inf_elements": 0,
        "conv1x1_q8_prescale_max_running_sum": 0.0,
        "conv1x1_q8_prescale_sticky_inf_elements": 0,
        "conv1x1_q8_after_fix_max_running_sum": 0.0,
        "conv1x1_q8_after_fix_sticky_inf_elements": 0,
        "dw_conv_max_running_sum": 0.0,
        "dw_conv_sticky_inf_elements": 0,
        "dw_conv_after_fix_max_running_sum": 0.0,
        "dw_conv_after_fix_sticky_inf_elements": 0,
        "matmul_max_running_sum": 0.0,
        "matmul_sticky_inf_elements": 0,
        "ops_max": {},
    }


def _update_per_layer_max(plm: dict[str, Any], l_rec: dict[str, Any], guarded: bool) -> None:
    # Sticky-Inf frames of the graph actually emitted for this layer: 0.25-peak guarded or bare LayerNorm.
    sticky_key = "peak_norm_025_sum_x2_sticky_inf_frames" if guarded else "raw_sum_x2_sticky_inf_frames"
    plm["emitted_ln_sticky_inf_instances"] += sum(l_rec[f"ln_{t}"][sticky_key] for t in _LN_TAGS)
    plm["raw_ln_max_sum_x2"] = max(
        plm["raw_ln_max_sum_x2"], *(l_rec[f"ln_{t}"]["raw_sum_x2_max_abs_running"] for t in _LN_TAGS)
    )
    plm["raw_ln_max_abs_x"] = max(plm["raw_ln_max_abs_x"], *(l_rec[f"ln_{t}"]["max_abs_x"] for t in _LN_TAGS))
    plm["raw_ln_max_rms"] = max(plm["raw_ln_max_rms"], *(l_rec[f"ln_{t}"]["max_rms"] for t in _LN_TAGS))
    plm["raw_ln_min_var"] = min(plm["raw_ln_min_var"], *(l_rec[f"ln_{t}"]["min_var"] for t in _LN_TAGS))
    plm["ln_eps_over_min_var"] = LN_EPS_FP16 / plm["raw_ln_min_var"] if plm["raw_ln_min_var"] > 0.0 else math.inf
    plm["raw_ln_sticky_inf_instances"] += sum(l_rec[f"ln_{t}"]["raw_sum_x2_sticky_inf_frames"] for t in _LN_TAGS)
    plm["peak_norm_ln_max_sum_x2"] = max(
        plm["peak_norm_ln_max_sum_x2"], *(l_rec[f"ln_{t}"]["peak_norm_sum_x2_max_abs_running"] for t in _LN_TAGS)
    )
    plm["peak_norm_025_ln_max_sum_x2"] = max(
        plm["peak_norm_025_ln_max_sum_x2"],
        *(l_rec[f"ln_{t}"]["peak_norm_025_sum_x2_max_abs_running"] for t in _LN_TAGS),
    )
    for op in _ENCODER_LINEAR_OPS:
        plm["conv1x1_fp16_max_running"] = max(plm["conv1x1_fp16_max_running"], l_rec[op]["fp16"]["max_abs_running_sum"])
        plm["conv1x1_fp16_sticky_inf"] += l_rec[op]["fp16"]["sticky_inf_count"]
        plm["conv1x1_q8_prescale_max_running"] = max(
            plm["conv1x1_q8_prescale_max_running"], l_rec[op]["q8_prescale"]["max_abs_running_sum"]
        )
        plm["conv1x1_q8_prescale_sticky_inf"] += l_rec[op]["q8_prescale"]["sticky_inf_count"]
        plm["conv1x1_q8_after_fix_max_running"] = max(
            plm["conv1x1_q8_after_fix_max_running"], l_rec[op]["q8_after_fix"]["max_abs_running_sum"]
        )
        plm["conv1x1_q8_after_fix_sticky_inf"] += l_rec[op]["q8_after_fix"]["sticky_inf_count"]
    plm["dw_conv_max_running"] = max(plm["dw_conv_max_running"], l_rec["dw_conv"]["max_abs_running_sum"])
    plm["dw_conv_sticky_inf"] += l_rec["dw_conv"]["sticky_inf_count"]
    plm["dw_conv_after_fix_max_running"] = max(
        plm["dw_conv_after_fix_max_running"], l_rec["dw_conv_after_fix"]["max_abs_running_sum"]
    )
    plm["dw_conv_after_fix_sticky_inf"] += l_rec["dw_conv_after_fix"]["sticky_inf_count"]
    for mvals in l_rec["mha_matmuls"].values():
        plm["matmul_max_running"] = max(plm["matmul_max_running"], mvals["max_abs_running_sum"])
        plm["matmul_sticky_inf"] += mvals["sticky_inf_count"]


def audit_ane_weights(
    weights: dict[str, np.ndarray],
    clips: Sequence[dict[str, Any]],
    *,
    per_layer_detail: bool = False,
    ln_guard: LnGuard = LnGuard.ALL,
) -> dict[str, Any]:
    """The M2 ANE accumulator audit of an in-memory checkpoint on `clips` ({"id", "category", "audio"} each).

    `ln_guard` is the LayerNorm guard policy of the graph being audited (`parakeet_coreml.py --unguarded-ln` /
    `--guard-l0-only`): it decides which LayerNorm arithmetic the activations are propagated with and which
    sticky-Inf count `emitted_ln_sticky_inf_instances` reports. The `raw_*` and `peak_norm_*` columns are
    recorded for every layer regardless.
    """
    if not clips:
        raise ValueError("audit_ane_weights needs at least one clip")
    guard = LnGuard(ln_guard)
    t0 = time.perf_counter()
    model = ParakeetMLX.from_weights(weights, [], dtype=mx.float32)

    plans = [_build_encoder_layer_plan(weights, i) for i in range(LAYERS)]
    joint_enc_plan = parakeet_ane_q8_plan(weights["joint.enc.weight"], 1.0)
    joint_enc_b_f16 = weights["joint.enc.bias"].astype(np.float16)

    cat_summary: dict[str, Any] = {}
    per_layer_max: list[dict[str, Any]] = [
        {
            "layer": i,
            "bn_max_abs_scale": plans[i]["bn_max_abs_scale"],
            "raw_ln_max_sum_x2": 0.0,
            "raw_ln_max_abs_x": 0.0,
            "raw_ln_max_rms": 0.0,
            "raw_ln_min_var": math.inf,
            "ln_eps_over_min_var": 0.0,
            "raw_ln_sticky_inf_instances": 0,
            "ln_guarded": ln_is_guarded(guard, i),
            "emitted_ln_sticky_inf_instances": 0,
            "peak_norm_ln_max_sum_x2": 0.0,
            "peak_norm_025_ln_max_sum_x2": 0.0,
            "conv1x1_fp16_max_running": 0.0,
            "conv1x1_fp16_sticky_inf": 0,
            "conv1x1_q8_prescale_max_running": 0.0,
            "conv1x1_q8_prescale_sticky_inf": 0,
            "conv1x1_q8_after_fix_max_running": 0.0,
            "conv1x1_q8_after_fix_sticky_inf": 0,
            "dw_conv_max_running": 0.0,
            "dw_conv_sticky_inf": 0,
            "dw_conv_after_fix_max_running": 0.0,
            "dw_conv_after_fix_sticky_inf": 0,
            "matmul_max_running": 0.0,
            "matmul_sticky_inf": 0,
        }
        for i in range(LAYERS)
    ]
    clip_reports: list[dict[str, Any]] = []
    inv_sqrt_d = np.float16(1.0 / math.sqrt(HEAD_DIM))

    for clip in clips:
        mel_np, _ = compute_mel(clip["audio"], mag_mode=MagMode.L2)
        x_mx = model.subsampling(mx.array(mel_np, dtype=mx.float32))
        mx.eval(x_mx)
        x_f16 = np.array(x_mx[0], dtype=np.float32).astype(np.float16)
        t_len = x_f16.shape[0]
        pos_np = np.array(relative_positions_mlx(t_len, mx.float32)[0], dtype=np.float32)

        layer_peaks: list[dict[str, Any]] = []
        cat = cat_summary.setdefault(clip["category"], _init_category_acc())
        cat["clips"] += 1
        cat["frames"] += int(t_len)

        for l_idx in range(LAYERS):
            pl = plans[l_idx]
            l_rec: dict[str, Any] = {"layer": l_idx}
            guarded = ln_is_guarded(guard, l_idx)

            # 1. FF1
            x1_f16 = _audit_ffn_block(x_f16, pl, "ff1", l_idx, l_rec, cat, guarded)

            # 2. MHA
            ha = _run_layer_norm_step(x1_f16, *pl["norms"]["att"], "att", l_rec, cat, guarded)
            _record_linear_audit("qkv", _audit_linear_op(ha, pl["qkv"]), l_idx, l_rec, cat)
            qkv = (ha.astype(np.float32) @ pl["qkv"]["w_fp16"].astype(np.float32).T).astype(np.float16)
            q_raw = qkv[:, :D_MODEL].reshape(t_len, HEADS, HEAD_DIM).transpose(1, 0, 2)
            k_h = qkv[:, D_MODEL : 2 * D_MODEL].reshape(t_len, HEADS, HEAD_DIM).transpose(1, 0, 2)
            v_h = qkv[:, 2 * D_MODEL :].reshape(t_len, HEADS, HEAD_DIM).transpose(1, 0, 2)
            q_u = (q_raw.astype(np.float32) + pl["pos_u"][:, None, :].astype(np.float32)).astype(np.float16)
            q_v = (q_raw.astype(np.float32) + pl["pos_v"][:, None, :].astype(np.float32)).astype(np.float16)
            pos_proj = (
                (pos_np @ pl["pos_w"].T).astype(np.float16).reshape(2 * t_len - 1, HEADS, HEAD_DIM).transpose(1, 0, 2)
            )
            ac_raw = np.matmul(q_u.astype(np.float32), np.swapaxes(k_h.astype(np.float32), -1, -2)).astype(np.float16)
            ac = (ac_raw.astype(np.float32) * float(inv_sqrt_d)).astype(np.float16)
            bd_full = np.matmul(q_v.astype(np.float32), np.swapaxes(pos_proj.astype(np.float32), -1, -2)).astype(
                np.float16
            )
            bd_mx = _rel_shift(mx.array(bd_full[None, ...]), t_len)
            mx.eval(bd_mx)
            bd = np.array(bd_mx[0], dtype=np.float16)
            scores = (ac.astype(np.float32) + bd.astype(np.float32)).astype(np.float16)
            s_max = np.max(scores.astype(np.float32), axis=-1, keepdims=True)
            exp_s = np.exp(scores.astype(np.float32) - s_max)
            probs = (exp_s / np.sum(exp_s, axis=-1, keepdims=True)).astype(np.float16)
            mm_res = _audit_mha_matmuls_m2(q_u, q_v, k_h, pos_proj, probs, v_h)
            l_rec["mha_matmuls"] = mm_res
            for mname, mvals in mm_res.items():
                _merge_stat(cat, "matmul_max_running_sum", mvals["max_abs_running_sum"])
                _merge_stat(cat, "matmul_sticky_inf_elements", mvals["sticky_inf_count"], "sum")
                om = cat["ops_max"].setdefault(mname, {"max_running": 0.0, "sticky_inf": 0})
                om["max_running"] = max(om["max_running"], mvals["max_abs_running_sum"])
                om["sticky_inf"] += mvals["sticky_inf_count"]

            o_h = np.matmul(probs.astype(np.float32), v_h.astype(np.float32)).astype(np.float16)
            o_flat = o_h.transpose(1, 0, 2).reshape(t_len, D_MODEL)
            _record_linear_audit("att_out", _audit_linear_op(o_flat, pl["att_out"]), l_idx, l_rec, cat)
            att_out = (o_flat.astype(np.float32) @ pl["att_out"]["w_fp16"].astype(np.float32).T).astype(np.float16)
            x2_f16 = (x1_f16.astype(np.float32) + att_out.astype(np.float32)).astype(np.float16)

            # 3. Conformer Conv
            hc = _run_layer_norm_step(x2_f16, *pl["norms"]["conv"], "conv", l_rec, cat, guarded)
            _record_linear_audit("pw1", _audit_linear_op(hc, pl["pw1"]), l_idx, l_rec, cat)
            pw1_out = (hc.astype(np.float32) @ pl["pw1"]["w_fp16"].astype(np.float32).T).astype(np.float16)
            g = (
                pw1_out[:, :D_MODEL].astype(np.float32) * accurate_sigmoid_np(pw1_out[:, D_MODEL:]).astype(np.float32)
            ).astype(np.float16)
            dw_res = _audit_dw_conv_m2(g, pl["dw_w_f16"], pl["dw_b_f16"])
            dw_fixed_res = (
                _audit_dw_conv_m2(g, pl["dw_w_fixed_f16"], pl["dw_b_fixed_f16"])
                if pl["dw_scaled_channels"]
                else dw_res
            )
            l_rec["dw_conv"] = dw_res
            l_rec["dw_conv_after_fix"] = dw_fixed_res
            _merge_stat(cat, "dw_conv_max_running_sum", dw_res["max_abs_running_sum"])
            _merge_stat(cat, "dw_conv_sticky_inf_elements", dw_res["sticky_inf_count"], "sum")
            _merge_stat(cat, "dw_conv_after_fix_max_running_sum", dw_fixed_res["max_abs_running_sum"])
            _merge_stat(cat, "dw_conv_after_fix_sticky_inf_elements", dw_fixed_res["sticky_inf_count"], "sum")
            om = cat["ops_max"].setdefault(
                "dw_conv", {"max_running": 0.0, "sticky_inf": 0, "worst_layer": -1, "worst_val": 0.0}
            )
            if dw_res["max_abs_running_sum"] > om["worst_val"]:
                om["worst_val"] = dw_res["max_abs_running_sum"]
                om["worst_layer"] = l_idx
            om["max_running"] = max(om["max_running"], dw_res["max_abs_running_sum"])
            om["sticky_inf"] += dw_res["sticky_inf_count"]

            z_mx = _dw_conv1d(
                mx.array(g[None, ...].astype(np.float32)),
                mx.array(pl["dw_w_f16"].astype(np.float32)),
                mx.array(pl["dw_b_f16"].astype(np.float32)),
            )
            mx.eval(z_mx)
            z_act = accurate_silu_np(np.array(z_mx[0], dtype=np.float16))
            _record_linear_audit("pw2", _audit_linear_op(z_act, pl["pw2"]), l_idx, l_rec, cat)
            pw2_out = (z_act.astype(np.float32) @ pl["pw2"]["w_fp16"].astype(np.float32).T).astype(np.float16)
            x3_f16 = (x2_f16.astype(np.float32) + pw2_out.astype(np.float32)).astype(np.float16)

            # 4. FF2 + 5. Out norm
            x4_f16 = _audit_ffn_block(x3_f16, pl, "ff2", l_idx, l_rec, cat, guarded)
            x_f16 = _run_layer_norm_step(x4_f16, *pl["norms"]["out"], "out", l_rec, cat, guarded)

            _update_per_layer_max(per_layer_max[l_idx], l_rec, guarded)
            layer_peaks.append(l_rec)

        je_res = _audit_linear_op(x_f16, joint_enc_plan, bias_f16=joint_enc_b_f16)
        _merge_linear_cat_stats(cat, je_res["fp16"], je_res["q8_prescale"], je_res["q8_prescale"])

        clip_max_ln = max(
            lp[f"ln_{t}"]["raw_sum_x2_max_abs_running"]
            for lp in layer_peaks
            for t in _LN_TAGS
        )
        clip_max_dw = max(lp["dw_conv"]["max_abs_running_sum"] for lp in layer_peaks)
        clip_max_conv_fp16 = max(
            lp[op]["fp16"]["max_abs_running_sum"]
            for lp in layer_peaks
            for op in _ENCODER_LINEAR_OPS
        )
        clip_max_conv_q8 = max(
            lp[op]["q8_prescale"]["max_abs_running_sum"]
            for lp in layer_peaks
            for op in _ENCODER_LINEAR_OPS
        )
        clip_reports.append(
            {
                "id": clip["id"],
                "category": clip["category"],
                "frames": int(t_len),
                "raw_ln_max_sum_x2": clip_max_ln,
                "dw_conv_max_running_sum": clip_max_dw,
                "conv1x1_fp16_max_running_sum": clip_max_conv_fp16,
                "conv1x1_q8_prescale_max_running_sum": clip_max_conv_q8,
                "joint_enc": je_res,
                "layer_22_dw_conv": layer_peaks[22]["dw_conv"],
                "layers": layer_peaks if per_layer_detail else None,
            }
        )

    q8_table = []
    for i, pl in enumerate(plans):
        for op_name in _ENCODER_LINEAR_OPS:
            if pl[op_name]["promoted_to_fp16"]:
                q8_table.append(f"L{i}.{op_name}")
    if joint_enc_plan["promoted_to_fp16"]:
        q8_table.append("joint_enc")

    del model
    cap_mlx_cache(clear=True)
    return {
        "m2_ane_rules": {
            "acc_sticky_inf_threshold": ANE_M2_ACC_LIMIT,
            "tick_lsb": 1.0 / ANE_M2_TICK_SCALE,
            "product_drop_exponent_sum_lt": ANE_M2_DROP_EXP_SUM,
            "denormal_exponent_override": ANE_M2_DENORM_EXP,
            "rounding": "nearest_ties_away_from_zero",
        },
        "ln_guard": guard.value,
        "emitted_ln_sticky_inf_instances": sum(p["emitted_ln_sticky_inf_instances"] for p in per_layer_max),
        "q8_promoted_to_fp16_matrices": q8_table,
        "layer_22_bn_max_abs_scale": plans[22]["bn_max_abs_scale"],
        "static_certificate": static_accumulator_certificate(weights),
        "per_layer_max": per_layer_max,
        "category_summaries": cat_summary,
        "clips": clip_reports,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def run_audit_ane(
    model_dir: str | Path,
    human_dir: str | Path | None = None,
    max_clips: int | None = None,
    per_layer_detail: bool = False,
    ln_guard: LnGuard = LnGuard.ALL,
) -> dict[str, Any]:
    """Simulates exact M2 ANE fixed-point running sums & sticky-Inf cliff across all 24 layers.

    Loads the checkpoint and the stress clips (plus the LibriSpeech clips of `human_dir`), then runs
    `audit_ane_weights`; `elapsed_s` covers both.
    """
    t0 = time.perf_counter()
    st_path = resolve_safetensors_path(Path(model_dir))
    weights = load_safetensors_numpy(st_path)
    clips = build_stress_audio_clips(Path(human_dir) if human_dir is not None else None)
    if max_clips is not None:
        clips = clips[:max_clips]
    report = audit_ane_weights(weights, clips, per_layer_detail=per_layer_detail, ln_guard=ln_guard)
    return {**report, "model_path": str(st_path), "elapsed_s": round(time.perf_counter() - t0, 3)}
