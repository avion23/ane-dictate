#!/usr/bin/env -S uv run --python 3.12 --script
# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["coremltools>=9.0", "mlx>=0.30", "numpy>=2.0", "safetensors>=0.4", "scipy>=1.13"]
# ///
"""Export `CohereLabs/cohere-transcribe-2.0` (`2.0B` / `2.0-nano`) bundles to CoreML ANE + CPU safetensors.

For `2.0-nano` (24 layers, d=768), all 24 FastConformer layers compile into a single `encoder_t112.mlmodelc`
(plus optional `encoder_t32.mlmodelc` on macOS). For `2.0B` (48 layers, d=1280), `plan_cohere_ane_stages`
splits the encoder at `wb_layer` (`encoder_s0` + `encoder_s1`).

General body matrices (`L1..L_{N-3}`) are W4 group-32 LUT palettized, while boundary layers (`L0, L_{N-2}, L_{N-1}`)
are Q8 per-channel quantized and `RMSNorm` scales, BN-folded depthwise convs, and heads remain in FP16/FP32.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

_REPO_PYTHON = Path(__file__).resolve().parents[1] / "python"
if str(_REPO_PYTHON) not in sys.path:
    sys.path.insert(0, str(_REPO_PYTHON))

from ane_weights.cohere.model import fold_depthwise_bn  # noqa: E402
from ane_weights.cohere.spec import (  # noqa: E402
    COHERE_SPECIAL_EMBED_OVERRIDE_TOKENS,
    COHERE_SUPPORTED_LANGUAGES,
    CohereConfig,
    PrecisionTier,
    ane_rmsnorm_exponent_gauge,
    build_encoder_q4_protection_plan,
    classify_tensor_role,
    cohere_ane_residual_scale,
    estimate_bundle_footprint_bytes,
    expected_cpu_head_v2_keys,
    plan_runtime_ane_stages,
    qk_subnormal_lift_scale,
    validate_bundle_jetsam_budget,
    validate_control_token_vitality,
)
from ane_weights.safetensors_io import read_safetensors_header, resolve_stock_safetensors_path  # noqa: E402

BUCKETS: tuple[int, ...] = (32, 64, 112)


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


def plan_cohere_ane_stages(cfg: CohereConfig) -> list[dict[str, object]]:
    """Plans the CoreML `.mlmodelc` stage boundaries and tap outputs for `cfg`."""
    split = cfg.ane_stage_split_layer
    stages: list[dict[str, object]] = [
        {
            "name": "encoder_s0",
            "layer_start": 0,
            "layer_end": split,
            "outputs": ("h_ctc", "h_wb") if split < cfg.enc_layers else ("h_ctc", "h_wb", "enc_final"),
            "ctc_tap_layer": cfg.ctc_layer,
            "wb_tap_layer": cfg.wb_layer,
        }
    ]
    if split < cfg.enc_layers:
        stages.append(
            {
                "name": "encoder_s1",
                "layer_start": split,
                "layer_end": cfg.enc_layers,
                "outputs": ("enc_final",),
            }
        )
    return stages


def load_raw_safetensors_f32(st_path: Path) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Loads F16/BF16/F32 tensors from a safetensors file directly into FP32 numpy arrays without PyTorch."""
    header, data_offset = read_safetensors_header(st_path)
    raw_meta = header.get("__metadata__") if isinstance(header.get("__metadata__"), dict) else {}
    meta = {str(k): str(v) for k, v in raw_meta.items()}
    mm = np.memmap(st_path, dtype=np.uint8, mode="r")
    tensors: dict[str, np.ndarray] = {}
    for key, info in header.items():
        if key == "__metadata__":
            continue
        dtype = info["dtype"]
        shape = tuple(int(d) for d in info["shape"])
        s, e = int(info["data_offsets"][0]), int(info["data_offsets"][1])
        buf = mm[data_offset + s : data_offset + e]
        if dtype == "I64":
            continue
        if dtype == "BF16":
            u16 = np.frombuffer(buf, dtype="<u2")
            arr = (u16.astype(np.uint32) << 16).view(np.float32).reshape(shape).copy()
        elif dtype == "F16":
            arr = np.frombuffer(buf, dtype="<f2").astype(np.float32).reshape(shape)
        elif dtype == "F32":
            arr = np.frombuffer(buf, dtype="<f4").astype(np.float32).reshape(shape).copy()
        else:
            raise ValueError(f"Unsupported dtype {dtype} for tensor {key}")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite values in checkpoint tensor {key}")
        tensors[key] = arr
    return tensors, meta


def build_stage_mil_program(
    weights: dict[str, np.ndarray],
    cfg: CohereConfig,
    *,
    layer_start: int,
    layer_end: int,
    t_frames: int,
    include_final_norm: bool,
    include_attn_mask: bool = False,
    single_output: bool = False,
) -> object:
    """Builds a CoreML MIL FP16 program for `layers[layer_start:layer_end]` in 4D `[1, C, 1, T]` ANE layout.

    Applies `ane_rmsnorm_exponent_gauge` consistently across the residual stream: when `x` enters scaled by
    `res_scale = cfg.residual_stream_scale` (64.0), every residual-entering projection (`ff1_down`, `att_out`,
    `pw2`, `ff2_down`) is scaled by `res_scale`, lifting `RMSNorm` epsilon from `2^-32` to `2^-20` while
    `enc_final_norm` automatically normalizes `enc_final` back to the exact `O(1)` unscaled gauge.
    """
    import coremltools as ct
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types

    res_scale, lifted_eps = ane_rmsnorm_exponent_gauge(cfg.rms_norm_eps, cohere_ane_residual_scale(cfg))
    eps_f16 = np.float16(max(lifted_eps, 9.536743e-7))
    inv_sqrt_d = np.float16(1.0 / math.sqrt(cfg.enc_head_dim))
    ff_res_scale = float(cfg.ffn_residual_scale) * float(res_scale)
    att_res_scale = float(res_scale)
    conv_res_scale = float(res_scale)
    cos_tbl, sin_tbl = rope_cos_sin_tables(t_frames, cfg.enc_head_dim, cfg.rope_theta)
    half_d = cfg.enc_head_dim // 2

    use_peak_guard = cfg.enc_layers >= 48

    def mil_rmsnorm(x, gamma_1d: np.ndarray, prefix: str, *, guarded: bool = use_peak_guard):
        if guarded:
            # Peak-guarded scale-invariant RMSNorm: identity when peak <= 4.0, prevents x^2 > FP16_MAX (65,504)
            # on massive activation-sink frames (2.0B L5..L47 sink channels).
            peak = mb.reduce_max(x=mb.abs(x=x, name=f"{prefix}_abs"), axes=[1], keep_dims=True, name=f"{prefix}_peak")
            guard = mb.maximum(
                x=mb.mul(x=peak, y=np.float16(0.25), name=f"{prefix}_p4"), y=np.float16(1.0), name=f"{prefix}_guard"
            )
            xs = mb.real_div(x=x, y=guard, name=f"{prefix}_scaled")
        else:
            xs = x
        x2 = mb.mul(x=xs, y=xs, name=f"{prefix}_x2")
        ms = mb.reduce_mean(x=x2, axes=[1], keep_dims=True, name=f"{prefix}_ms")
        ms_eps = mb.add(x=ms, y=eps_f16, name=f"{prefix}_eps")
        inv = mb.rsqrt(x=ms_eps, name=f"{prefix}_rsqrt")
        g = gamma_1d.astype(np.float16).reshape(1, -1, 1, 1)
        normed = mb.mul(x=xs, y=inv, name=f"{prefix}_norm")
        return mb.mul(x=normed, y=g, name=f"{prefix}_out")

    def mil_head_rmsnorm(qh, gamma_hd: np.ndarray, prefix: str):
        q2 = mb.mul(x=qh, y=qh, name=f"{prefix}_q2")
        ms = mb.reduce_mean(x=q2, axes=[2], keep_dims=True, name=f"{prefix}_ms")
        inv = mb.rsqrt(x=mb.add(x=ms, y=eps_f16), name=f"{prefix}_rsqrt")
        g = gamma_hd.astype(np.float16).reshape(1, 1, cfg.enc_head_dim, 1)
        return mb.mul(x=mb.mul(x=qh, y=inv), y=g, name=f"{prefix}_out")

    def mil_rope(qh, prefix: str):
        q1 = mb.slice_by_index(x=qh, begin=[0, 0, 0, 0], end=[1, cfg.enc_heads, half_d, t_frames], name=f"{prefix}_1")
        q2 = mb.slice_by_index(
            x=qh, begin=[0, 0, half_d, 0], end=[1, cfg.enc_heads, cfg.enc_head_dim, t_frames], name=f"{prefix}_2"
        )
        r1 = mb.sub(x=mb.mul(x=q1, y=cos_tbl), y=mb.mul(x=q2, y=sin_tbl), name=f"{prefix}_r1")
        r2 = mb.add(x=mb.mul(x=q2, y=cos_tbl), y=mb.mul(x=q1, y=sin_tbl), name=f"{prefix}_r2")
        return mb.concat(values=[r1, r2], axis=2, name=f"{prefix}_rot")

    def build_body(x, attn_mask, valid_mask):
        h = x
        taps: dict[int, object] = {}
        for l_idx in range(layer_start, layer_end):
            p = f"encoder.layers.{l_idx}."
            # 1. Macaron SwiGLU FFN 1 (fused gate+up conv1x1)
            n1 = mil_rmsnorm(h, weights[p + "norm_feed_forward1.weight"], f"l{l_idx}_n1")
            gu1_w = np.concatenate(
                [weights[p + "feed_forward1.gate_proj.weight"], weights[p + "feed_forward1.up_proj.weight"]], axis=0
            ).astype(np.float16)[:, :, None, None]
            gu1_b = np.concatenate(
                [weights[p + "feed_forward1.gate_proj.bias"], weights[p + "feed_forward1.up_proj.bias"]], axis=0
            ).astype(np.float16)
            gu1 = mb.conv(x=n1, weight=gu1_w, bias=gu1_b, name=f"l{l_idx}_ff1_gu")
            g1 = mb.slice_by_index(x=gu1, begin=[0, 0, 0, 0], end=[1, cfg.enc_ffn, 1, t_frames])
            u1 = mb.slice_by_index(x=gu1, begin=[0, cfg.enc_ffn, 0, 0], end=[1, 2 * cfg.enc_ffn, 1, t_frames])
            d1 = mb.conv(
                x=mb.mul(x=mb.silu(x=g1), y=u1),
                weight=(weights[p + "feed_forward1.down_proj.weight"] * ff_res_scale).astype(np.float16)[
                    :, :, None, None
                ],
                bias=(weights[p + "feed_forward1.down_proj.bias"] * ff_res_scale).astype(np.float16),
                name=f"l{l_idx}_ff1_down",
            )
            h = mb.add(x=h, y=d1, name=f"l{l_idx}_res1")

            # 2. QK-RMSNorm + 1D RoPE Multi-Head Self-Attention (fused QKV conv1x1 + exact <=16x Q/K subnormal lift)
            na = mil_rmsnorm(h, weights[p + "norm_self_att.weight"], f"l{l_idx}_na")
            w_q = weights[p + "self_attn.linear_q.weight"]
            w_k = weights[p + "self_attn.linear_k.weight"]
            qk_lift = qk_subnormal_lift_scale(w_q, w_k)
            qkv_w = np.concatenate(
                [
                    w_q * qk_lift,
                    w_k * qk_lift,
                    weights[p + "self_attn.linear_v.weight"],
                ],
                axis=0,
            ).astype(np.float16)[:, :, None, None]
            qkv = mb.conv(x=na, weight=qkv_w, name=f"l{l_idx}_qkv")
            q = mb.slice_by_index(x=qkv, begin=[0, 0, 0, 0], end=[1, cfg.enc_hidden, 1, t_frames])
            k = mb.slice_by_index(x=qkv, begin=[0, cfg.enc_hidden, 0, 0], end=[1, 2 * cfg.enc_hidden, 1, t_frames])
            v = mb.slice_by_index(x=qkv, begin=[0, 2 * cfg.enc_hidden, 0, 0], end=[1, 3 * cfg.enc_hidden, 1, t_frames])
            qh = mil_rope(
                mil_head_rmsnorm(
                    mb.reshape(x=q, shape=[1, cfg.enc_heads, cfg.enc_head_dim, t_frames]),
                    weights[p + "self_attn.q_norm.weight"],
                    f"l{l_idx}_qn",
                ),
                f"l{l_idx}_qr",
            )
            kh = mil_rope(
                mil_head_rmsnorm(
                    mb.reshape(x=k, shape=[1, cfg.enc_heads, cfg.enc_head_dim, t_frames]),
                    weights[p + "self_attn.k_norm.weight"],
                    f"l{l_idx}_kn",
                ),
                f"l{l_idx}_kr",
            )
            vh = mb.reshape(x=v, shape=[1, cfg.enc_heads, cfg.enc_head_dim, t_frames])
            qt = mb.transpose(x=mb.mul(x=qh, y=inv_sqrt_d), perm=[0, 1, 3, 2])
            scores = mb.matmul(x=qt, y=kh, name=f"l{l_idx}_scores_raw")
            if attn_mask is not None:
                scores = mb.add(x=scores, y=attn_mask, name=f"l{l_idx}_scores")
            probs = mb.softmax(x=scores, axis=-1, name=f"l{l_idx}_probs")
            ctx = mb.matmul(x=vh, y=mb.transpose(x=probs, perm=[0, 1, 3, 2]), name=f"l{l_idx}_ctx")
            ctx_flat = mb.reshape(x=ctx, shape=[1, cfg.enc_hidden, 1, t_frames])
            ao = mb.conv(
                x=ctx_flat,
                weight=(weights[p + "self_attn.linear_out.weight"] * att_res_scale).astype(np.float16)[
                    :, :, None, None
                ],
                bias=(weights[p + "self_attn.linear_out.bias"] * att_res_scale).astype(np.float16),
                name=f"l{l_idx}_att_out",
            )
            h = mb.add(x=h, y=ao, name=f"l{l_idx}_res2")

            # 3. Conformer GLU + BN-Folded Depthwise Conv
            nc = mil_rmsnorm(h, weights[p + "norm_conv.weight"], f"l{l_idx}_nc")
            pw1 = mb.conv(
                x=nc,
                weight=weights[p + "conv.pointwise_conv1.weight"].astype(np.float16)[:, :, :, None],
                bias=weights[p + "conv.pointwise_conv1.bias"].astype(np.float16),
                name=f"l{l_idx}_pw1",
            )
            pw1_a = mb.slice_by_index(x=pw1, begin=[0, 0, 0, 0], end=[1, cfg.enc_hidden, 1, t_frames])
            pw1_b = mb.slice_by_index(
                x=pw1, begin=[0, cfg.enc_hidden, 0, 0], end=[1, 2 * cfg.enc_hidden, 1, t_frames]
            )
            glu = mb.mul(x=mb.mul(x=pw1_a, y=mb.sigmoid(x=pw1_b)), y=valid_mask)
            dw_w, dw_b = fold_depthwise_bn(
                weights[p + "conv.depthwise_conv.weight"],
                weights.get(p + "conv.depthwise_conv.bias"),
                weights[p + "conv.batch_norm.weight"],
                weights[p + "conv.batch_norm.bias"],
                weights[p + "conv.batch_norm.running_mean"],
                weights[p + "conv.batch_norm.running_var"],
            )
            pad = cfg.conv_kernel // 2
            dw = mb.conv(
                x=glu,
                weight=dw_w.astype(np.float16)[:, :, None, :],
                bias=dw_b.astype(np.float16),
                pad_type="custom",
                pad=[0, 0, pad, pad],
                groups=cfg.enc_hidden,
                name=f"l{l_idx}_dw",
            )
            pw2 = mb.conv(
                x=mb.silu(x=dw),
                weight=(weights[p + "conv.pointwise_conv2.weight"] * conv_res_scale).astype(np.float16)[:, :, :, None],
                bias=(weights[p + "conv.pointwise_conv2.bias"] * conv_res_scale).astype(np.float16),
                name=f"l{l_idx}_pw2",
            )
            h = mb.add(x=h, y=pw2, name=f"l{l_idx}_res3")

            # 4. Macaron SwiGLU FFN 2 (fused gate+up conv1x1)
            n2 = mil_rmsnorm(h, weights[p + "norm_feed_forward2.weight"], f"l{l_idx}_n2")
            gu2_w = np.concatenate(
                [weights[p + "feed_forward2.gate_proj.weight"], weights[p + "feed_forward2.up_proj.weight"]], axis=0
            ).astype(np.float16)[:, :, None, None]
            gu2_b = np.concatenate(
                [weights[p + "feed_forward2.gate_proj.bias"], weights[p + "feed_forward2.up_proj.bias"]], axis=0
            ).astype(np.float16)
            gu2 = mb.conv(x=n2, weight=gu2_w, bias=gu2_b, name=f"l{l_idx}_ff2_gu")
            g2 = mb.slice_by_index(x=gu2, begin=[0, 0, 0, 0], end=[1, cfg.enc_ffn, 1, t_frames])
            u2 = mb.slice_by_index(x=gu2, begin=[0, cfg.enc_ffn, 0, 0], end=[1, 2 * cfg.enc_ffn, 1, t_frames])
            d2 = mb.conv(
                x=mb.mul(x=mb.silu(x=g2), y=u2),
                weight=(weights[p + "feed_forward2.down_proj.weight"] * ff_res_scale).astype(np.float16)[
                    :, :, None, None
                ],
                bias=(weights[p + "feed_forward2.down_proj.bias"] * ff_res_scale).astype(np.float16),
                name=f"l{l_idx}_ff2_down",
            )
            h = mb.add(x=h, y=d2, name=f"l{l_idx}_out")
            taps[l_idx + 1] = h

        if include_final_norm:
            h = mil_rmsnorm(h, weights["encoder.final_norm.weight"], "enc_final_norm")
            h = mb.mul(x=h, y=valid_mask, name="enc_final_masked")
        if cfg.ctc_layer in taps and not include_final_norm and not single_output:
            return mb.identity(x=taps[cfg.ctc_layer], name="h_ctc"), mb.identity(x=h, name="h_wb")
        return mb.identity(x=h, name="enc_final")

    if include_attn_mask:
        @mb.program(
            input_specs=[
                mb.TensorSpec(shape=(1, cfg.enc_hidden, 1, t_frames), dtype=types.fp16),
                mb.TensorSpec(shape=(1, 1, 1, t_frames), dtype=types.fp16),
                mb.TensorSpec(shape=(1, 1, 1, t_frames), dtype=types.fp16),
            ],
            opset_version=ct.target.iOS18,
        )
        def prog_masked(x, attn_mask, valid_mask):
            return build_body(x, attn_mask, valid_mask)

        prog_obj = prog_masked
    else:
        @mb.program(
            input_specs=[
                mb.TensorSpec(shape=(1, cfg.enc_hidden, 1, t_frames), dtype=types.fp16),
                mb.TensorSpec(shape=(1, 1, 1, t_frames), dtype=types.fp16),
            ],
            opset_version=ct.target.iOS18,
        )
        def prog_unmasked(x, valid_mask):
            return build_body(x, None, valid_mask)

        prog_obj = prog_unmasked

    return ct.convert(
        prog_obj,
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.iOS18,
        skip_model_load=True,
    )


def compress_cohere_encoder(
    mlmodel,
    cfg: CohereConfig,
    precision: str,
    *,
    layer_start: int = 0,
    layer_end: int | None = None,
    q8_protected_ops: set[str] | None = None,
    fp16_protected_ops: set[str] | None = None,
):
    """Applies W4 group-32 palettization to general body ops, Q8 to low-activation protected ops, and FP16 to
    high-activation ops (`fp8_scale >= 150`) so ANE INT8 x127 MAC accumulators never saturate +-32,768.

    NOTE: `enable_per_channel_scale=False` is mandatory on CoreML iOS18/macOS15 because enabling it emits
    chained `constexpr_blockwise_shift_scale` ops that fall back 100% to CPU (7.9x slower, 3x larger).
    """
    import coremltools as ct

    hi = cfg.enc_layers if layer_end is None else layer_end
    stage_layers = set(range(layer_start, hi))
    dw_ops = {f"l{i}_dw": None for i in sorted(stage_layers)}
    fp16_ops = set(fp16_protected_ops) if fp16_protected_ops is not None else set()
    if precision == "q8":
        q8_exclusions: dict[str, object] = dict(dw_ops)
        for op_name in fp16_ops:
            q8_exclusions[op_name] = None
        q_cfg = ct.optimize.coreml.OptimizationConfig(
            global_config=ct.optimize.coreml.OpLinearQuantizerConfig(
                mode="linear_symmetric",
                dtype="int8",
                granularity="per_channel",
                weight_threshold=2048,
            ),
            op_name_configs=q8_exclusions,
        )
        return ct.optimize.coreml.linear_quantize_weights(mlmodel, config=q_cfg)

    if precision == "q4":
        q8_ops = (set(q8_protected_ops) if q8_protected_ops is not None else set()) - fp16_ops
        pal_exclusions: dict[str, object] = dict(dw_ops)
        for op_name in q8_ops | fp16_ops:
            pal_exclusions[op_name] = None
        pal_cfg = ct.optimize.coreml.OptimizationConfig(
            global_config=ct.optimize.coreml.OpPalettizerConfig(
                nbits=4,
                mode="kmeans",
                granularity="per_grouped_channel",
                group_size=32,
                enable_per_channel_scale=False,
                num_kmeans_workers=min(os.cpu_count() or 4, 8),
                weight_threshold=2048,
            ),
            op_name_configs=pal_exclusions,
        )
        try:
            from coremltools.optimize.coreml._quantization_passes import palettize_weights as _pw
            if getattr(_pw, "_compress_pool", None) is not None:
                _pw._compress_pool.close()
                _pw._compress_pool = None
        except Exception:
            pass
        palettized = ct.optimize.coreml.palettize_weights(mlmodel, config=pal_cfg)
        try:
            from coremltools.optimize.coreml._quantization_passes import palettize_weights as _pw
            if getattr(_pw, "_compress_pool", None) is not None:
                _pw._compress_pool.close()
                _pw._compress_pool = None
        except Exception:
            pass
        q8_promote = {
            op_name: ct.optimize.coreml.OpLinearQuantizerConfig(
                mode="linear_symmetric",
                dtype="int8",
                granularity="per_channel",
                weight_threshold=2048,
            )
            for op_name in q8_ops
        }
        if not q8_promote:
            return palettized
        q8_cfg = ct.optimize.coreml.OptimizationConfig(global_config=None, op_name_configs=q8_promote)
        return ct.optimize.coreml.linear_quantize_weights(palettized, config=q8_cfg)

    raise ValueError(f"Unsupported precision {precision!r}")


def inspect_compute_plan(mlmodelc_dir: Path) -> dict[str, object]:
    import coremltools as ct

    plan = ct.models.compute_plan.MLComputePlan.load_from_path(
        str(mlmodelc_dir),
        compute_units=ct.ComputeUnit.CPU_AND_NE,
    )
    program = plan.model_structure.program
    stats: dict[str, object] = {"total_ops": 0, "ane_ops": 0, "cpu_ops": 0, "gpu_ops": 0, "non_ane_ops": []}

    def walk(block) -> None:
        for op in block.operations:
            usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
            if usage is not None:
                stats["total_ops"] = int(stats["total_ops"]) + 1
                dev = type(usage.preferred_compute_device).__name__
                if dev == "MLNeuralEngineComputeDevice":
                    stats["ane_ops"] = int(stats["ane_ops"]) + 1
                elif dev == "MLCPUComputeDevice":
                    stats["cpu_ops"] = int(stats["cpu_ops"]) + 1
                    stats["non_ane_ops"].append({"op": op.operator_name, "device": "CPU"})
                elif dev == "MLGPUComputeDevice":
                    stats["gpu_ops"] = int(stats["gpu_ops"]) + 1
                    stats["non_ane_ops"].append({"op": op.operator_name, "device": "GPU"})
            for sub in getattr(op, "blocks", ()):
                walk(sub)

    walk(program.functions["main"].block)
    return stats


def quantize_matrix8_i8(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-row symmetric INT8 quantization matching `src/asr/int8_gemv.cpp::quantize_vec` (vcvtnq_s32_f32)."""
    arr = np.ascontiguousarray(w, dtype=np.float32)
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


def load_optional_fp8_scales(model_dir: Path) -> dict[str, float]:
    """Loads scalar activation scales from `fp8_scales.safetensors` if present in `model_dir`."""
    p = model_dir / "fp8_scales.safetensors"
    if not p.is_file():
        return {}
    tensors, _ = load_raw_safetensors_f32(p)
    return {k: float(np.asarray(v, dtype=np.float64).reshape(-1)[0]) for k, v in tensors.items() if v.size > 0}


def export_cpu_head_and_vocab(
    model_dir: Path,
    weights: dict[str, np.ndarray],
    cfg: CohereConfig,
    out_dir: Path,
) -> tuple[dict[str, object], dict[str, object]]:
    """Writes `cpu_head.safetensors` (v2 Matrix8 I8+F32 + FP32 special embeds) and `cohere_vocab.json`."""
    from safetensors.numpy import save_file

    # 1. Parse tokenizer.json -> cohere_vocab.json and verify control-token vitality BEFORE exporting.
    tok_raw = json.loads((model_dir / "tokenizer.json").read_text(encoding="utf-8"))
    id_to_piece: dict[int, str] = {}
    for tok_str, tok_id in tok_raw["model"]["vocab"].items():
        id_to_piece[int(tok_id)] = tok_str
    special_ids: set[int] = set()
    for added in tok_raw.get("added_tokens", []):
        tid = int(added["id"])
        id_to_piece[tid] = str(added["content"])
        if added.get("special", False):
            special_ids.add(tid)
    pieces = [id_to_piece[i] for i in range(cfg.dec_vocab)]
    piece_to_id = {p: i for i, p in enumerate(pieces)}

    required_tokens = [
        "\u2581",
        "<|startofcontext|>",
        "<|startoftranscript|>",
        "<|endoftext|>",
        "<|nospeech|>",
        "<|pnc|>",
        "<|nopnc|>",
        "<|clean|>",
        "<|verbatim|>",
        "<|unklang|>",
        *[f"<|{lang}|>" for lang in sorted(COHERE_SUPPORTED_LANGUAGES)],
    ]
    control_ids: dict[str, int] = {}
    for tok in required_tokens:
        if tok not in piece_to_id:
            raise KeyError(f"Missing required Cohere control token {tok!r} in tokenizer.json")
        control_ids[tok] = piece_to_id[tok]

    p_dec = "transf_decoder._decoder."
    emb_w = weights[p_dec + "embedding.token_embedding.weight"]
    vitality = validate_control_token_vitality(emb_w, control_ids, pieces=pieces)

    res_scale, _ = ane_rmsnorm_exponent_gauge(cfg.rms_norm_eps, cohere_ane_residual_scale(cfg))
    cpu_tensors: dict[str, np.ndarray] = {}

    def put_matrix8(base: str, mat: np.ndarray) -> None:
        q, sc = quantize_matrix8_i8(mat)
        cpu_tensors[base + ".q"] = q
        cpu_tensors[base + ".scale"] = sc

    # 2. Mel filterbank [128, 257] and Hann window [400] in FP32
    fb = weights["preprocessor.featurizer.fb"].reshape(cfg.mel_bins, -1).astype(np.float32)
    win = weights["preprocessor.featurizer.window"].reshape(-1).astype(np.float32)
    cpu_tensors["mel.filters"] = np.ascontiguousarray(fb)
    cpu_tensors["mel.window"] = np.ascontiguousarray(win)

    # 3. 8x Conv2D subsampler (sub.out pre-scaled by cohere_ane_residual_scale(cfg))
    p_sub = "encoder.pre_encode."
    cpu_tensors["sub.conv0.w"] = np.ascontiguousarray(weights[p_sub + "conv.0.weight"].astype(np.float32))
    cpu_tensors["sub.conv0.b"] = np.ascontiguousarray(weights[p_sub + "conv.0.bias"].astype(np.float32))
    cpu_tensors["sub.dw1.w"] = np.ascontiguousarray(weights[p_sub + "conv.2.weight"].astype(np.float32))
    cpu_tensors["sub.dw1.b"] = np.ascontiguousarray(weights[p_sub + "conv.2.bias"].astype(np.float32))
    cpu_tensors["sub.pw1.w"] = np.ascontiguousarray(
        weights[p_sub + "conv.3.weight"].reshape(256, 256).astype(np.float16)
    )
    cpu_tensors["sub.pw1.b"] = np.ascontiguousarray(weights[p_sub + "conv.3.bias"].astype(np.float32))
    cpu_tensors["sub.dw2.w"] = np.ascontiguousarray(weights[p_sub + "conv.5.weight"].astype(np.float32))
    cpu_tensors["sub.dw2.b"] = np.ascontiguousarray(weights[p_sub + "conv.5.bias"].astype(np.float32))
    cpu_tensors["sub.pw2.w"] = np.ascontiguousarray(
        weights[p_sub + "conv.6.weight"].reshape(256, 256).astype(np.float16)
    )
    cpu_tensors["sub.pw2.b"] = np.ascontiguousarray(weights[p_sub + "conv.6.bias"].astype(np.float32))
    cpu_tensors["sub.out.w"] = np.ascontiguousarray((weights[p_sub + "out.weight"] * res_scale).astype(np.float16))
    cpu_tensors["sub.out.b"] = np.ascontiguousarray((weights[p_sub + "out.bias"] * res_scale).astype(np.float32))

    # 4. Pre-quantized Matrix8 GQA + SwiGLU Decoder + exact FP32 special override table (~88 KiB)
    bridge = weights[p_dec + "encoder_bridge.weight"].astype(np.float64)
    put_matrix8("dec.lm_head", emb_w)
    override_ids = sorted({control_ids[tok] for tok in COHERE_SPECIAL_EMBED_OVERRIDE_TOKENS if tok in control_ids})
    cpu_tensors["dec.embed_special.ids"] = np.ascontiguousarray(np.array(override_ids, dtype=np.uint16))
    cpu_tensors["dec.embed_special.vecs"] = np.ascontiguousarray(emb_w[override_ids].astype(np.float32))
    cpu_tensors["dec.final_norm"] = np.ascontiguousarray(weights[p_dec + "final_norm.weight"].astype(np.float32))

    for i in range(cfg.dec_layers):
        lp = f"{p_dec}layers.{i}."
        op = f"dec.{i}."
        cpu_tensors[op + "self_norm"] = np.ascontiguousarray(weights[lp + "self_norm.weight"].astype(np.float32))
        qkv = np.concatenate(
            [
                weights[lp + "self_attention.q_proj.weight"],
                weights[lp + "self_attention.k_proj.weight"],
                weights[lp + "self_attention.v_proj.weight"],
            ],
            axis=0,
        )
        put_matrix8(op + "self.qkv", qkv)
        put_matrix8(op + "self.o", weights[lp + "self_attention.o_proj.weight"])
        cpu_tensors[op + "self.qn"] = np.ascontiguousarray(
            weights[lp + "self_attention.q_norm.weight"].astype(np.float32)
        )
        cpu_tensors[op + "self.kn"] = np.ascontiguousarray(
            weights[lp + "self_attention.k_norm.weight"].astype(np.float32)
        )

        cpu_tensors[op + "cross_norm"] = np.ascontiguousarray(weights[lp + "cross_norm.weight"].astype(np.float32))
        put_matrix8(op + "cross.q", weights[lp + "cross_attention.q_proj.weight"])
        ck = (weights[lp + "cross_attention.k_proj.weight"].astype(np.float64) @ bridge).astype(np.float32)
        cv = (weights[lp + "cross_attention.v_proj.weight"].astype(np.float64) @ bridge).astype(np.float32)
        put_matrix8(op + "cross.kv", np.concatenate([ck, cv], axis=0))
        put_matrix8(op + "cross.o", weights[lp + "cross_attention.o_proj.weight"])
        cpu_tensors[op + "cross.qn"] = np.ascontiguousarray(
            weights[lp + "cross_attention.q_norm.weight"].astype(np.float32)
        )
        cpu_tensors[op + "cross.kn"] = np.ascontiguousarray(
            weights[lp + "cross_attention.k_norm.weight"].astype(np.float32)
        )

        cpu_tensors[op + "ffn_norm"] = np.ascontiguousarray(weights[lp + "ffn_norm.weight"].astype(np.float32))
        gu = np.concatenate([weights[lp + "ffn.gate_proj.weight"], weights[lp + "ffn.up_proj.weight"]], axis=0)
        put_matrix8(op + "ffn.gu", gu)
        put_matrix8(op + "ffn.down", weights[lp + "ffn.down_proj.weight"])

    expected_keys = expected_cpu_head_v2_keys(cfg)
    actual_keys = frozenset(cpu_tensors.keys())
    if actual_keys != expected_keys:
        extra = sorted(actual_keys - expected_keys)
        missing = sorted(expected_keys - actual_keys)
        raise ValueError(
            f"cpu_head_v2 dead-tensor allowlist gate FAILED: extra={extra[:5]}, missing={missing[:5]}"
        )

    head_path = out_dir / "cpu_head.safetensors"
    save_file(
        cpu_tensors,
        str(head_path),
        metadata={
            "model_family": "cohere_asr_v2",
            "schema_version": "cohere_cpu_head_v2",
            "quant_format": "matrix8_i8_f32",
            "ane_residual_scale": str(res_scale),
        },
    )
    os.chmod(head_path, 0o644)

    vocab_payload = {
        "model_type": "cohere_asr_v2",
        "enc_hidden": cfg.enc_hidden,
        "enc_layers": cfg.enc_layers,
        "enc_heads": cfg.enc_heads,
        "dec_hidden": cfg.dec_hidden,
        "dec_layers": cfg.dec_layers,
        "dec_q_heads": cfg.dec_q_heads,
        "dec_kv_heads": cfg.dec_kv_heads,
        "dec_head_dim": cfg.dec_head_dim,
        "dec_ffn": cfg.dec_ffn,
        "dec_vocab": cfg.dec_vocab,
        "rms_norm_eps": cfg.rms_norm_eps,
        "rope_theta": cfg.rope_theta,
        "eos_id": control_ids["<|endoftext|>"],
        "nospeech_id": control_ids["<|nospeech|>"],
        "control_ids": control_ids,
        "special_ids": sorted(special_ids),
        "pieces": pieces,
    }
    vocab_path = out_dir / "cohere_vocab.json"
    vocab_path.write_text(json.dumps(vocab_payload, ensure_ascii=False), encoding="utf-8")
    return vocab_payload, vitality


def export_cohere_bundle(
    model_dir: Path,
    out_dir: Path,
    *,
    precision: str = "q4",
    buckets: tuple[int, ...] = (32, 112),
    max_layers_per_stage: int = 24,
) -> dict[str, object]:
    """Exports a complete Cohere Transcribe 2.0 (Nano 24L or Full 2.0B 48L) CoreML ANE bundle + CPU Matrix8 head."""
    st_path = resolve_stock_safetensors_path(model_dir)
    cfg_raw = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    weights, meta = load_raw_safetensors_f32(st_path)
    fp8_scales = load_optional_fp8_scales(model_dir)
    cfg = CohereConfig.from_hf_dict(cfg_raw, metadata=meta)
    stage_ranges = plan_runtime_ane_stages(cfg, max_layers_per_stage=max_layers_per_stage)

    out_dir.mkdir(parents=True, exist_ok=True)
    _, vitality = export_cpu_head_and_vocab(model_dir, weights, cfg, out_dir)
    cpu_head_bytes = (out_dir / "cpu_head.safetensors").stat().st_size

    q4_plan = build_encoder_q4_protection_plan(
        cfg, weights, fp8_scales, precision=precision, layer_start=0, layer_end=cfg.enc_layers
    )
    n_fp16_ops = sum(1 for tier, _ in q4_plan.values() if tier is PrecisionTier.FP16)
    n_q8_ops = sum(1 for tier, _ in q4_plan.values() if tier is PrecisionTier.Q8_CHANNEL)
    print(
        f"[cohere_coreml] cpu_head.safetensors (v2 Matrix8): {cpu_head_bytes / (1024 * 1024):.1f} MiB | "
        f"fp8_scales={len(fp8_scales)} | res_scale={cohere_ane_residual_scale(cfg)} | "
        f"protected ops: FP16={n_fp16_ops}, Q8={n_q8_ops}",
        flush=True,
    )

    report: dict[str, object] = {
        "model_type": "cohere_asr_v2",
        "cpu_head_schema": "cohere_cpu_head_v2",
        "cpu_head_bytes": cpu_head_bytes,
        "ane_residual_scale": cohere_ane_residual_scale(cfg),
        "fp8_scales_loaded": len(fp8_scales),
        "q4_protected_ops": {op: f"{tier.value}:{reason}" for op, (tier, reason) in q4_plan.items()},
        "control_token_vitality": vitality,
        "enc_layers": cfg.enc_layers,
        "stages": len(stage_ranges),
        "precision": precision,
        "buckets": {},
    }
    stage_bytes_by_bucket: dict[int, list[int]] = {}
    for t_cap in buckets:
        stage_bytes_by_bucket[t_cap] = []
        for s_idx, (l_lo, l_hi) in enumerate(stage_ranges):
            t0 = time.time()
            is_last = (s_idx + 1 == len(stage_ranges))
            stem = f"encoder_t{t_cap}" if len(stage_ranges) == 1 else f"encoder_s{s_idx}_t{t_cap}"
            stage_fp16_ops = {
                op
                for op, (tier, _) in q4_plan.items()
                if tier is PrecisionTier.FP16 and l_lo <= int(op.split("_", 1)[0][1:]) < l_hi
            }
            stage_q8_ops = {
                op
                for op, (tier, _) in q4_plan.items()
                if tier is PrecisionTier.Q8_CHANNEL and l_lo <= int(op.split("_", 1)[0][1:]) < l_hi
            }
            print(
                f"[cohere_coreml] Building {stem} L{l_lo}..L{l_hi - 1} "
                f"(T={t_cap}, FP16_ops={len(stage_fp16_ops)}, Q8_ops={len(stage_q8_ops)})...",
                flush=True,
            )
            fp16_model = build_stage_mil_program(
                weights,
                cfg,
                layer_start=l_lo,
                layer_end=l_hi,
                t_frames=t_cap,
                include_final_norm=is_last,
                include_attn_mask=True,
                single_output=True,
            )
            print(f"[cohere_coreml] Compressing {stem} (precision={precision}, T={t_cap})...", flush=True)
            compressed = compress_cohere_encoder(
                fp16_model,
                cfg,
                precision,
                layer_start=l_lo,
                layer_end=l_hi,
                q8_protected_ops=stage_q8_ops,
                fp16_protected_ops=stage_fp16_ops,
            )
            with tempfile.TemporaryDirectory(prefix=f"cohere_{stem}_") as tmp_s:
                pkg_path = Path(tmp_s) / f"{stem}.mlpackage"
                compressed.save(str(pkg_path))
                dst_mlmodelc = out_dir / f"{stem}.mlmodelc"
                if dst_mlmodelc.exists():
                    shutil.rmtree(dst_mlmodelc)
                t_comp = time.time()
                subprocess.run(
                    ["xcrun", "coremlcompiler", "compile", str(pkg_path), str(out_dir)],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                compile_s = time.time() - t_comp
                plan_stats = inspect_compute_plan(dst_mlmodelc)
                if int(plan_stats["cpu_ops"]) != 0 or int(plan_stats["gpu_ops"]) != 0:
                    raise RuntimeError(
                        f"ANE offload gate FAILED on {stem}: cpu_ops={plan_stats['cpu_ops']}, "
                        f"gpu_ops={plan_stats['gpu_ops']}, non_ane={plan_stats['non_ane_ops'][:5]}"
                    )
                size_b = sum(p.stat().st_size for p in dst_mlmodelc.rglob("*") if p.is_file())
                stage_bytes_by_bucket[t_cap].append(size_b)
                plan_stats["layer_start"] = l_lo
                plan_stats["layer_end"] = l_hi
                plan_stats["compile_s"] = round(compile_s, 3)
                plan_stats["export_s"] = round(time.time() - t0, 3)
                plan_stats["size_bytes"] = size_b
                report["buckets"][stem] = plan_stats
                print(
                    f"[cohere_coreml] {stem}.mlmodelc: {plan_stats['ane_ops']}/{plan_stats['total_ops']} ANE ops, "
                    f"{size_b / (1024 * 1024):.1f} MiB, compiled in {compile_s:.2f}s",
                    flush=True,
                )

    report["jetsam_budget"] = validate_bundle_jetsam_budget(
        cfg, precision=precision, cpu_head_bytes=cpu_head_bytes, stage_bytes_by_bucket=stage_bytes_by_bucket
    )
    (out_dir / "plan_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    manifest_files: dict[str, dict[str, object]] = {}
    for fpath in sorted(p for p in out_dir.rglob("*") if p.is_file() and p.name != "bundle_manifest.json"):
        rel = fpath.relative_to(out_dir).as_posix()
        h = hashlib.sha256()
        with fpath.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        manifest_files[rel] = {"bytes": fpath.stat().st_size, "sha256": h.hexdigest()}
    if len(stage_ranges) > 1:
        encoder_layout = "staged_chain"
    elif len(buckets) > 1:
        encoder_layout = "dual_bucket"
    else:
        encoder_layout = "single_bucket"
    bundle_manifest = {
        "schema_version": 1,
        "model_family": "cohere",
        "model_type": "cohere_asr_v2",
        "precision": precision,
        "encoder_layout": encoder_layout,
        "stages": len(stage_ranges),
        "buckets": list(buckets),
        "head_file": "cpu_head.safetensors",
        "vocab_file": "cohere_vocab.json",
        "files": manifest_files,
    }
    (out_dir / "bundle_manifest.json").write_text(json.dumps(bundle_manifest, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Plan or export Cohere Transcribe 2.0 CoreML ANE bundles")
    ap.add_argument("--variant", choices=("2b", "nano"), default="nano")
    ap.add_argument("--print-plan", action="store_true", help="Print exact stage topology & memory budget JSON")
    ap.add_argument(
        "--model",
        type=Path,
        default=None,
        help="Input directory with config.json & model.stock.safetensors",
    )
    ap.add_argument("--out", type=Path, default=None, help="Output coreml_<precision> bundle directory")
    ap.add_argument("--precision", choices=("q4", "q8"), default="q4")
    ap.add_argument("--buckets", default="112", help="Comma-separated frame capacities (e.g. '112' or '32,112')")
    args = ap.parse_args()
    cfg = CohereConfig.cohere_2b() if args.variant == "2b" else CohereConfig.cohere_nano()
    if args.print_plan:
        payload = {
            "variant": args.variant,
            "stages": plan_cohere_ane_stages(cfg),
            "footprint_bytes": estimate_bundle_footprint_bytes(cfg, decoder_tier=PrecisionTier.Q8_CHANNEL),
            "classify_sample": {
                k: [r.value, t.value]
                for k, (r, t) in (
                    ("encoder.pre_encode.out.weight", classify_tensor_role("encoder.pre_encode.out.weight", cfg)),
                    (
                        "encoder.layers.0.feed_forward1.gate_proj.weight",
                        classify_tensor_role("encoder.layers.0.feed_forward1.gate_proj.weight", cfg),
                    ),
                    (
                        "encoder.layers.5.feed_forward1.gate_proj.weight",
                        classify_tensor_role("encoder.layers.5.feed_forward1.gate_proj.weight", cfg),
                    ),
                    ("aux_ctc.boundary_head.out.weight", classify_tensor_role("aux_ctc.boundary_head.out.weight", cfg)),
                    (
                        "transf_decoder._decoder.embedding.token_embedding.weight",
                        classify_tensor_role("transf_decoder._decoder.embedding.token_embedding.weight", cfg),
                    ),
                )
            },
        }
        print(json.dumps(payload, indent=2))
        return

    if args.model is None:
        ap.error("--model is required unless --print-plan is set")
    out_dir = args.out or (args.model / f"coreml_{args.precision}")
    bucket_tuple = tuple(int(x.strip()) for x in args.buckets.split(",") if x.strip())
    export_cohere_bundle(args.model, out_dir, precision=args.precision, buckets=bucket_tuple)


if __name__ == "__main__":
    main()
