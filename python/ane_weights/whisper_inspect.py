"""Weight-space inspection for Whisper and Parakeet safetensors checkpoints."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from ane_weights.geometry import (
    cosine_sim,
    fp16_zero_flush_count,
    pre_ln_analytical_bound,
    spectral_stats,
    weight_precision_stats,
)
from ane_weights.safetensors_io import (
    detect_arch,
    find_filler_tokens,
    load_safetensors_numpy,
    load_vocab,
    read_safetensors_header,
    resolve_safetensors_path,
)
from ane_weights.types import (
    BLANK_ID,
    D_MODEL,
    FP16_MAX,
    FP16_MIN_NORMAL,
    HEADS,
    KERNEL,
    LAYERS,
    NORM_EPS,
    VOCAB,
    Arch,
)


def _summarize_tensor_health(weights: dict[str, np.ndarray], header: dict[str, Any]) -> dict[str, Any]:
    """Counts total params, dtypes, NaN/Inf entries, and FP16 subnormal/zero-flush totals."""
    meta_keys = {k: v for k, v in header.items() if k != "__metadata__"}
    total_params = 0
    nan_count = 0
    inf_count = 0
    dtypes: dict[str, int] = {}
    subnormal_total = 0
    zero_flush_total = 0

    for name in sorted(weights):
        arr = weights[name]
        f32 = arr.astype(np.float32, copy=False)
        total_params += int(arr.size)
        dt = meta_keys.get(name, {}).get("dtype", str(arr.dtype))
        dtypes[dt] = dtypes.get(dt, 0) + 1
        nan_count += int(np.isnan(f32).sum())
        inf_count += int(np.isinf(f32).sum())
        abs_a = np.abs(f32)
        subnormal_total += int(np.sum((abs_a > 0.0) & (abs_a < FP16_MIN_NORMAL)))
        zero_flush_total += fp16_zero_flush_count(f32)

    return {
        "total_params": total_params,
        "dtypes": dtypes,
        "nan_count": nan_count,
        "inf_count": inf_count,
        "fp16_subnormal_count": subnormal_total,
        "fp16_zero_flush_count": zero_flush_total,
    }


def inspect_whisper(model_dir: Path, st_path: Path, header: dict[str, Any]) -> dict[str, Any]:
    """Generic weight-space inspection for Whisper safetensors checkpoints."""
    weights = load_safetensors_numpy(st_path)
    health = _summarize_tensor_health(weights, header)
    total_params = health["total_params"]
    spectral_rows: list[dict[str, Any]] = []
    quant_rows: list[dict[str, Any]] = []

    for name in sorted(weights):
        arr = weights[name]
        if arr.ndim == 2 and min(arr.shape) >= 32:
            f32 = arr.astype(np.float32, copy=False)
            if any(tok in name for tok in ("proj.weight", "fc1.weight", "fc2.weight", "mlp", "attn")):
                sp = spectral_stats(f32)
                sp["name"] = name
                spectral_rows.append(sp)
            quant_rows.append({"name": name, **weight_precision_stats(f32)})

    return {
        "arch": "whisper",
        "model_path": str(st_path),
        "tensor_count": len(weights),
        "total_params": total_params,
        "dtypes": health["dtypes"],
        "nan_count": health["nan_count"],
        "inf_count": health["inf_count"],
        "fp16_subnormal_count": health["fp16_subnormal_count"],
        "fp16_subnormal_pct": 100.0 * health["fp16_subnormal_count"] / max(total_params, 1),
        "fp16_zero_flush_count": health["fp16_zero_flush_count"],
        "fp16_zero_flush_pct": 100.0 * health["fp16_zero_flush_count"] / max(total_params, 1),
        "spectral_samples": spectral_rows[:48],
        "quantization_samples": quant_rows[:48],
    }


def inspect_parakeet(model_dir: Path, st_path: Path, header: dict[str, Any]) -> dict[str, Any]:
    """Full structural, spectral, symmetry, Cauchy-Schwarz bound, quantization, and filler geometry audit."""
    t0 = time.perf_counter()
    weights = load_safetensors_numpy(st_path)
    pieces = load_vocab(model_dir)
    filler_ids = find_filler_tokens(pieces)
    health = _summarize_tensor_health(weights, header)
    total_params = health["total_params"]

    bn_vars = np.stack([weights[f"encoder.layers.{i}.conv.batch_norm.running_var"] for i in range(LAYERS)])
    embed_blank_max = float(np.max(np.abs(weights["decoder.prediction.embed.weight"][BLANK_ID])))

    layers_spectral: list[dict[str, Any]] = []
    symmetry_rows: list[dict[str, Any]] = []
    bounds_rows: list[dict[str, Any]] = []
    bn_folded_rows: list[dict[str, Any]] = []
    enc_row_dz: list[float] = []
    enc_row_err: list[float] = []
    enc_g64_dz: list[float] = []
    enc_g64_err: list[float] = []
    enc_mlx_err: list[float] = []

    for i in range(LAYERS):
        p = f"encoder.layers.{i}."
        qkv = np.concatenate(
            [
                weights[p + "self_attn.linear_q.weight"],
                weights[p + "self_attn.linear_k.weight"],
                weights[p + "self_attn.linear_v.weight"],
            ],
            axis=0,
        )
        ff1_w1 = weights[p + "feed_forward1.linear1.weight"]
        ff1_w2 = weights[p + "feed_forward1.linear2.weight"]
        ff2_w1 = weights[p + "feed_forward2.linear1.weight"]
        ff2_w2 = weights[p + "feed_forward2.linear2.weight"]
        att_out = weights[p + "self_attn.linear_out.weight"]
        att_pos = weights[p + "self_attn.linear_pos.weight"]
        pw1 = weights[p + "conv.pointwise_conv1.weight"].reshape(2 * D_MODEL, D_MODEL)
        pw2 = weights[p + "conv.pointwise_conv2.weight"].reshape(D_MODEL, D_MODEL)

        layers_spectral.append(
            {
                "layer": i,
                "ff1_linear1": spectral_stats(ff1_w1),
                "ff1_linear2": spectral_stats(ff1_w2),
                "mha_qkv": spectral_stats(qkv),
                "mha_out": spectral_stats(att_out),
                "mha_pos": spectral_stats(att_pos),
                "conv_pw1": spectral_stats(pw1),
                "conv_pw2": spectral_stats(pw2),
                "ff2_linear1": spectral_stats(ff2_w1),
                "ff2_linear2": spectral_stats(ff2_w2),
            }
        )

        u = weights[p + "self_attn.pos_bias_u"]
        v = weights[p + "self_attn.pos_bias_v"]
        symmetry_rows.append(
            {
                "layer": i,
                "ff_linear1_cos": cosine_sim(ff1_w1, ff2_w1),
                "ff_linear1_frob_ratio": float(np.linalg.norm(ff1_w1) / np.linalg.norm(ff2_w1)),
                "ff_linear2_cos": cosine_sim(ff1_w2, ff2_w2),
                "ff_linear2_frob_ratio": float(np.linalg.norm(ff1_w2) / np.linalg.norm(ff2_w2)),
                "pos_bias_u_head_norms": [float(np.linalg.norm(u[h])) for h in range(HEADS)],
                "pos_bias_v_head_norms": [float(np.linalg.norm(v[h])) for h in range(HEADS)],
                "pos_bias_uv_head_cos": [cosine_sim(u[h], v[h]) for h in range(HEADS)],
            }
        )

        bounds_rows.append(
            {
                "layer": i,
                "ff1_linear1": pre_ln_analytical_bound(
                    ff1_w1, weights[p + "norm_feed_forward1.weight"], weights[p + "norm_feed_forward1.bias"]
                ),
                "mha_qkv": pre_ln_analytical_bound(
                    qkv, weights[p + "norm_self_att.weight"], weights[p + "norm_self_att.bias"]
                ),
                "conv_pw1": pre_ln_analytical_bound(
                    pw1, weights[p + "norm_conv.weight"], weights[p + "norm_conv.bias"]
                ),
                "ff2_linear1": pre_ln_analytical_bound(
                    ff2_w1, weights[p + "norm_feed_forward2.weight"], weights[p + "norm_feed_forward2.bias"]
                ),
            }
        )

        gamma = weights[p + "conv.batch_norm.weight"].astype(np.float64)
        beta = weights[p + "conv.batch_norm.bias"].astype(np.float64)
        mean = weights[p + "conv.batch_norm.running_mean"].astype(np.float64)
        var = weights[p + "conv.batch_norm.running_var"].astype(np.float64)
        bn_scale = gamma / np.sqrt(var + NORM_EPS)
        dw = weights[p + "conv.depthwise_conv.weight"].reshape(D_MODEL, KERNEL).astype(np.float64)
        dw_folded = dw * bn_scale[:, None]
        db_folded = beta - mean * bn_scale
        bn_folded_rows.append(
            {
                "layer": i,
                "bn_running_var_min": float(np.min(var)),
                "bn_scale_abs_min": float(np.min(np.abs(bn_scale))),
                "bn_scale_abs_median": float(np.median(np.abs(bn_scale))),
                "bn_scale_abs_p99": float(np.percentile(np.abs(bn_scale), 99)),
                "bn_scale_abs_max": float(np.max(np.abs(bn_scale))),
                "bn_scale_gt_50": int(np.sum(np.abs(bn_scale) > 50.0)),
                "bn_scale_gt_100": int(np.sum(np.abs(bn_scale) > 100.0)),
                "dw_folded_max_abs": float(np.max(np.abs(dw_folded))),
                "dw_folded_l1_row_max": float(np.max(np.sum(np.abs(dw_folded), axis=1))),
                "db_folded_max_abs": float(np.max(np.abs(db_folded))),
            }
        )

        for mat in (ff1_w1, ff1_w2, qkv, att_out, pw1, pw2, ff2_w1, ff2_w2):
            mstats = weight_precision_stats(mat)
            enc_row_dz.append(mstats["int8_row_dead_zone_pct"])
            enc_row_err.append(mstats["int8_row_rel_l2"])
            enc_g64_dz.append(mstats["int8_g64_sym_dead_zone_pct"])
            enc_g64_err.append(mstats["int8_g64_sym_rel_l2"])
            enc_mlx_err.append(mstats["int8_g64_mlx_affine_rel_l2"])

    joint_spectral = {
        "joint.enc": spectral_stats(weights["joint.enc.weight"]),
        "joint.pred": spectral_stats(weights["joint.pred.weight"]),
        "joint.joint_net.2": spectral_stats(weights["joint.joint_net.2.weight"]),
    }

    quant_targets = {
        "encoder.pre_encode.out.weight": weights["encoder.pre_encode.out.weight"],
        "joint.enc.weight": weights["joint.enc.weight"],
        "joint.pred.weight": weights["joint.pred.weight"],
        "joint.joint_net.2.weight": weights["joint.joint_net.2.weight"],
        "decoder.lstm.0.Wx": weights["decoder.prediction.dec_rnn.lstm.0.Wx"],
        "decoder.lstm.0.Wh": weights["decoder.prediction.dec_rnn.lstm.0.Wh"],
        "decoder.lstm.1.Wx": weights["decoder.prediction.dec_rnn.lstm.1.Wx"],
        "decoder.lstm.1.Wh": weights["decoder.prediction.dec_rnn.lstm.1.Wh"],
    }
    for l_idx in (0, 11, 23):
        p = f"encoder.layers.{l_idx}."
        quant_targets[p + "feed_forward1.linear1"] = weights[p + "feed_forward1.linear1.weight"]
        quant_targets[p + "feed_forward1.linear2"] = weights[p + "feed_forward1.linear2.weight"]
        quant_targets[p + "self_attn.linear_q"] = weights[p + "self_attn.linear_q.weight"]
        quant_targets[p + "conv.pointwise_conv1"] = weights[p + "conv.pointwise_conv1.weight"].reshape(
            2 * D_MODEL, D_MODEL
        )
    quant_summary = {name: weight_precision_stats(arr) for name, arr in quant_targets.items()}

    out_w = weights["joint.joint_net.2.weight"]
    out_b = weights["joint.joint_net.2.bias"]
    row_norms = np.linalg.norm(out_w, axis=1)
    vocab_norms = row_norms[:VOCAB]
    blank_w = out_w[BLANK_ID]

    selected_keys = list(filler_ids.keys())
    filler_rows = {
        name: {
            "id": idx,
            "norm": float(row_norms[idx]),
            "bias": float(out_b[idx]),
            "cos_to_blank": cosine_sim(out_w[idx], blank_w),
            "norm_ratio_to_vocab_median": float(row_norms[idx] / np.median(vocab_norms)),
        }
        for name, idx in filler_ids.items()
    }
    pair_cos = {
        k1: {k2: cosine_sim(out_w[filler_ids[k1]], out_w[filler_ids[k2]]) for k2 in selected_keys}
        for k1 in selected_keys
    }

    max_bound_overall = max(
        b[sub]["max_bound"]
        for b in bounds_rows
        for sub in ("ff1_linear1", "mha_qkv", "conv_pw1", "ff2_linear1")
    )

    return {
        "arch": "parakeet-tdt-0.6b-v3",
        "model_path": str(st_path),
        "identity": {
            "tensor_count": len(weights),
            "total_params": total_params,
            "dtypes": health["dtypes"],
            "nan_count": health["nan_count"],
            "inf_count": health["inf_count"],
            "batch_norm_running_var_min": float(np.min(bn_vars)),
            "batch_norm_running_var_max": float(np.max(bn_vars)),
            "batch_norm_all_positive": bool(np.all(bn_vars > 0.0)),
            "embed_blank_max_abs": embed_blank_max,
            "blank_id": BLANK_ID,
            "blank_norm": float(row_norms[BLANK_ID]),
            "blank_bias": float(out_b[BLANK_ID]),
            "vocab_norm_median": float(np.median(vocab_norms)),
            "vocab_norm_p95": float(np.percentile(vocab_norms, 95)),
            "vocab_bias_median": float(np.median(out_b[:VOCAB])),
            "vocab_bias_max": float(np.max(out_b[:VOCAB])),
        },
        "spectral_layers": layers_spectral,
        "spectral_joint": joint_spectral,
        "macaron_symmetry": symmetry_rows,
        "pre_ln_bounds": bounds_rows,
        "pre_ln_max_bound_overall": max_bound_overall,
        "pre_ln_exceeds_fp16": max_bound_overall >= FP16_MAX,
        "bn_folded_conv": bn_folded_rows,
        "bn_max_scale_overall": max(r["bn_scale_abs_max"] for r in bn_folded_rows),
        "dw_folded_max_abs_overall": max(r["dw_folded_max_abs"] for r in bn_folded_rows),
        "precision_and_quantization": {
            "total_fp16_subnormal_count": health["fp16_subnormal_count"],
            "total_fp16_subnormal_pct": 100.0 * health["fp16_subnormal_count"] / max(total_params, 1),
            "total_fp16_zero_flush_count": health["fp16_zero_flush_count"],
            "total_fp16_zero_flush_pct": 100.0 * health["fp16_zero_flush_count"] / max(total_params, 1),
            "encoder_mean_int8_row_dead_zone_pct": float(np.mean(enc_row_dz)),
            "encoder_mean_int8_row_rel_l2": float(np.mean(enc_row_err)),
            "encoder_mean_int8_g64_sym_dead_zone_pct": float(np.mean(enc_g64_dz)),
            "encoder_mean_int8_g64_sym_rel_l2": float(np.mean(enc_g64_err)),
            "encoder_mean_int8_g64_mlx_affine_rel_l2": float(np.mean(enc_mlx_err)),
            "tensors": quant_summary,
        },
        "vocab_filler_geometry": {
            "tokens": filler_rows,
            "pairwise_cosine": pair_cos,
        },
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def run_inspect(model_path: str | Path, arch: Arch = Arch.AUTO) -> dict[str, Any]:
    """Inspects a Whisper or Parakeet safetensors checkpoint, auto-detecting architecture when Arch.AUTO."""
    path = Path(model_path)
    st_path = resolve_safetensors_path(path)
    header, _ = read_safetensors_header(st_path)
    tensor_names = {k for k in header if k != "__metadata__"}
    model_dir = path if path.is_dir() else st_path.parent
    requested = Arch(arch)
    resolved = Arch(detect_arch(tensor_names, Arch.AUTO)) if requested is Arch.AUTO else requested
    match resolved:
        case Arch.WHISPER:
            return inspect_whisper(model_dir, st_path, header)
        case Arch.PARAKEET:
            return inspect_parakeet(model_dir, st_path, header)
        case Arch.AUTO:
            raise ValueError(f"Failed to resolve architecture for {st_path}")
