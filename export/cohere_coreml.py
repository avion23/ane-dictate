#!/usr/bin/env -S uv run --python 3.12 --script
# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["coremltools>=9.0", "mlx>=0.30", "numpy>=2.0", "safetensors>=0.4", "scipy>=1.13"]
# ///
"""Export `CohereLabs/cohere-transcribe-2.0` (`2.0B`) bundles to CoreML ANE + CPU safetensors.

For `2.0B` (48 layers, d=1280), `plan_runtime_ane_stages` splits the encoder into `3 × 16L` zero-copy stages
(`encoder_s0`, `encoder_s1`, `encoder_s2`) for `T=32` and `T=112` buckets.

General body matrices (`L1..L_{N-3}`) are W4 group-32 LUT palettized, while boundary layers (`L0, L_{N-2}, L_{N-1}`)
are Q8 per-channel quantized and `RMSNorm` scales, BN-folded depthwise convs, and heads remain in FP16/FP32.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import mmap
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import numpy as np

_REPO_PYTHON = Path(__file__).resolve().parents[1] / "python"
if str(_REPO_PYTHON) not in sys.path:
    sys.path.insert(0, str(_REPO_PYTHON))

from ane_weights.cohere.hf_bundle import (  # noqa: E402
    is_valid_sha256_hex,
    verify_cohere_bundle_manifest,
    write_cohere_bundle_manifest,
)
from ane_weights.cohere.spec import (  # noqa: E402
    COHERE_ENCODER_MIL_LINEAR_SUFFIXES,
    COHERE_Q8_MAX_SAFE_FP8_SCALE,
    COHERE_SPECIAL_EMBED_OVERRIDE_TOKENS,
    COHERE_SUPPORTED_LANGUAGES,
    COHERE_W4_REL_ACT_ERR_THRESHOLD,
    PW2_DOWN_GAUGE,
    SWIGLU_DOWN_GAUGE,
    CohereConfig,
    DecoderQ4Policy,
    PrecisionTier,
    ane_rmsnorm_exponent_gauge,
    build_encoder_q4_protection_plan,
    classify_tensor_role,
    cohere_ane_residual_scale,
    cpu_head_schema_for_policy,
    decoder_q4_policy_for_schema,
    estimate_bundle_footprint_bytes,
    expected_cpu_head_keys_for_policy,
    plan_runtime_ane_stages,
    qk_subnormal_lift_scale,
    resolve_decoder_q4_policy,
    resolve_encoder_op_fp8_scales,
    validate_bundle_jetsam_budget,
    validate_control_token_vitality,
    validate_encoder_op_precision_tiers,
)
from ane_weights.safetensors_io import (  # noqa: E402
    DERIVED_META_KEY,
    SOURCE_SHA_META_KEY,
    STAGE_META_KEY,
    LazySafetensorsF32,  # noqa: F401
    load_fp8_scales_safetensors,
    load_raw_safetensors_f32,  # noqa: F401
    open_lazy_safetensors_f32,
    read_safetensors_header,
    resolve_stock_safetensors_path,
    sha256_file,
)

BUCKETS: tuple[int, ...] = (32, 64, 112)


from ane_weights.cohere.encoder_gptq import (  # noqa: E402, F401
    _apply_gptaq_teacher_shift,
    _inv_residual_frame_weights,
    _normalize_bounded_row_weights,
    augment_gptq_calibration_clips,
    augment_gptq_calibration_clips_weighted,
    cohere_mel_spectrogram,
    cohere_subsampling_forward,
    extract_cohere_calibration_chunks,
    extract_cohere_calibration_hidden_states,
    fit_cohere_encoder_jlens_sensitivity,
    run_sequential_cohere_gptq_w4,
)
from ane_weights.cohere.model import _conv2d_3x3_s2_pad1, fold_depthwise_bn  # noqa: E402, F401
from ane_weights.cohere.quant_pack import (  # noqa: E402, F401
    GptqMomentMode,
    StreamingHessian,
    _checked_f16,
    _cohere_conv_dw_silu_gauged,
    _cohere_q8_sym_codes,
    _dequantize_matrix4_b64,
    _exact_q4_lut_fn,
    _expected_encoder_linear_ops,
    _is_pre_palettized_q4,
    _pack_q4_lut_tensor,
    _PackedQ4Weights,
    _sigmoid_np,
    _silu_np,
    _simulate_q8_per_channel,
    cohere_ane_rmsnorm,
    profile_cohere_pw2_fp8_scales,
    psd_gram_factor,
    quantize_matrix4_b64,
    quantize_matrix8_i8,
    rope_cos_sin_tables,
)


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

def build_stage_mil_program(
    weights: Mapping[str, np.ndarray],
    cfg: CohereConfig,
    *,
    layer_start: int,
    layer_end: int,
    t_frames: int,
    include_final_norm: bool,
    include_attn_mask: bool = False,
    single_output: bool = False,
    override_linear_ops: Mapping[str, np.ndarray] | None = None,
    override_biases: Mapping[str, np.ndarray] | None = None,
    fold_qnorm_scale: bool = False,
    use_rcp_guard: bool = False,
    use_split: bool = True,
    use_sdpa: bool = False,
) -> object:
    """Builds a CoreML MIL FP16 program for `layers[layer_start:layer_end]` in 4D `[1, C, 1, T]` ANE layout.

    Applies `ane_rmsnorm_exponent_gauge` consistently across the residual stream: when `x` enters scaled by
    `res_scale = cohere_ane_residual_scale(cfg)` (`2.0` on 48L 2.0B, `cfg.residual_stream_scale` on shallower
    configs), every residual-entering
    projection (`ff1_down`, `att_out`, `pw2`, `ff2_down`) is scaled by `res_scale`, lifting `RMSNorm` epsilon from
    `2^-32` into FP16 normal range while `enc_final_norm` automatically normalizes `enc_final` back to the exact
    `O(1)` unscaled gauge.

    Also applies the exact power-of-two `SWIGLU_DOWN_GAUGE` (`16.0`, `inv = 0.0625 = 2^-4`) to both SwiGLU
    subblocks (`ff1` and `ff2`): `u` is pre-scaled by `1 / 16` before `silu(g) * u` and `down_proj.weight` is
    multiplied by `ff_res_scale * 16` (leaving `down_proj.bias * ff_res_scale` unchanged). Because ANE's INT8
    `constexpr_blockwise_shift_scale` conv datapath applies a `2^4 = 16x` input pre-scale before the MAC
    (`4096 * 16 = 65,536 -> FP16 Inf`), any individual activation `|x_j| >= 4096.0` (`2^12`) poisons every
    output channel with `q[i, j] != 0` to `+-Inf` even when `fp8_scales` underestimates peak spikes; this gauge
    keeps `|mid| <= 4094` up to `|silu(g) * u| <= 65,504` (`FP16_MAX`) with zero FP16 mantissa rounding.
    Likewise applies `PW2_DOWN_GAUGE` (`4.0`, `inv = 0.25 = 2^-2`) to Conformer `conv.pointwise_conv2` (`pw2`):
    `silu(dw)` is scaled by `1 / 4` and `pointwise_conv2.weight` by `conv_res_scale * 4` (bias at
    `conv_res_scale`), lifting both ANE Q8 input pre-scale and running INT8 MAC headroom on unprofiled `pw2` by `4x`.
    """
    import coremltools as ct
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types

    if use_sdpa and fold_qnorm_scale:
        raise ValueError(
            "use_sdpa=True already applies 1/sqrt(head_dim) scaling and cannot be combined with fold_qnorm_scale=True"
        )

    res_scale, lifted_eps = ane_rmsnorm_exponent_gauge(cfg.rms_norm_eps, cohere_ane_residual_scale(cfg))
    eps_f16 = np.float16(max(lifted_eps, 9.536743e-7))
    inv_sqrt_d = np.float16(1.0 / math.sqrt(cfg.enc_head_dim))
    inv_swiglu_gauge = np.float16(1.0 / SWIGLU_DOWN_GAUGE)
    inv_pw2_gauge = np.float16(1.0 / PW2_DOWN_GAUGE)
    ff_res_scale = float(cfg.ffn_residual_scale) * float(res_scale)
    ff_down_weight_scale = ff_res_scale * float(SWIGLU_DOWN_GAUGE)
    att_res_scale = float(res_scale)
    conv_res_scale = float(res_scale)
    pw2_weight_scale = conv_res_scale * float(PW2_DOWN_GAUGE)
    cos_tbl, sin_tbl = rope_cos_sin_tables(t_frames, cfg.enc_head_dim, cfg.rope_theta)
    half_d = cfg.enc_head_dim // 2

    use_peak_guard = cfg.enc_layers >= 48
    valid_ops = _expected_encoder_linear_ops(cfg)
    if override_linear_ops is not None:
        unknown_ops = sorted(set(override_linear_ops) - valid_ops)
        if unknown_ops:
            raise ValueError(f"override_linear_ops contains unknown Cohere op(s): {unknown_ops[:5]}")
    if override_biases is not None:
        unknown_biases = sorted(set(override_biases) - valid_ops)
        if unknown_biases:
            raise ValueError(f"override_biases contains unknown Cohere op(s): {unknown_biases[:5]}")

    def resolve_weight_4d(op_name: str, default_w: np.ndarray) -> np.ndarray:
        expected_2d = np.asarray(default_w, dtype=np.float32).reshape(default_w.shape[0], -1)
        if override_linear_ops is not None and op_name in override_linear_ops:
            raw_cand = override_linear_ops[op_name]
            cand = raw_cand if raw_cand.dtype == np.float16 else np.asarray(raw_cand, dtype=np.float32)
            if cand.ndim < 2 or cand.shape[0] != expected_2d.shape[0] or cand.size != expected_2d.size:
                raise ValueError(
                    f"{op_name}: override weight shape {cand.shape} incompatible with expected {expected_2d.shape}"
                )
            if not np.all(np.isfinite(cand)):
                raise ValueError(f"{op_name}: override weight contains non-finite entries")
            w_f16 = (
                cand.reshape(expected_2d.shape)
                if cand.dtype == np.float16
                else cand.reshape(expected_2d.shape).astype(np.float16)
            )
        else:
            w_f16 = expected_2d.astype(np.float16)
        if not np.all(np.isfinite(w_f16)):
            raise ValueError(f"{op_name}: FP16 weight overflowed to non-finite")
        return w_f16[:, :, None, None]

    def resolve_bias_1d(op_name: str, default_b: np.ndarray) -> np.ndarray:
        expected_1d = np.asarray(default_b, dtype=np.float32).reshape(-1)
        if override_biases is not None and op_name in override_biases:
            cand = np.asarray(override_biases[op_name], dtype=np.float32).reshape(-1)
            if cand.shape != expected_1d.shape:
                raise ValueError(
                    f"{op_name}: override bias shape {cand.shape} incompatible with expected {expected_1d.shape}"
                )
            if not np.all(np.isfinite(cand)):
                raise ValueError(f"{op_name}: override bias contains non-finite entries")
            b_f16 = cand.astype(np.float16)
        else:
            b_f16 = expected_1d.astype(np.float16)
        if not np.all(np.isfinite(b_f16)):
            raise ValueError(f"{op_name}: FP16 bias overflowed to non-finite")
        return b_f16

    def mil_rmsnorm(x, gamma_1d: np.ndarray, prefix: str, *, guarded: bool = use_peak_guard):
        if guarded:
            # Peak-guarded scale-invariant RMSNorm: identity when peak <= 4.0, prevents x^2 > FP16_MAX (65,504)
            # on massive activation-sink frames (2.0B L5..L47 sink channels).
            peak = mb.reduce_max(x=mb.abs(x=x, name=f"{prefix}_abs"), axes=[1], keep_dims=True, name=f"{prefix}_peak")
            guard = mb.maximum(
                x=mb.mul(x=peak, y=np.float16(0.25), name=f"{prefix}_p4"), y=np.float16(1.0), name=f"{prefix}_guard"
            )
            if use_rcp_guard:
                inv_guard = mb.real_div(x=np.float16(1.0), y=guard, name=f"{prefix}_rcp_guard")
                xs = mb.mul(x=x, y=inv_guard, name=f"{prefix}_scaled")
            else:
                xs = mb.real_div(x=x, y=guard, name=f"{prefix}_scaled")
        else:
            xs = x
        x2 = mb.mul(x=xs, y=xs, name=f"{prefix}_x2")
        ms = mb.reduce_mean(x=x2, axes=[1], keep_dims=True, name=f"{prefix}_ms")
        ms_eps = mb.add(x=ms, y=eps_f16, name=f"{prefix}_eps")
        inv = mb.rsqrt(x=ms_eps, name=f"{prefix}_rsqrt")
        g = _checked_f16(gamma_1d, prefix).reshape(1, -1, 1, 1)
        normed = mb.mul(x=xs, y=inv, name=f"{prefix}_norm")
        return mb.mul(x=normed, y=g, name=f"{prefix}_out")

    def mil_head_rmsnorm(qh, gamma_hd: np.ndarray, prefix: str):
        q2 = mb.mul(x=qh, y=qh, name=f"{prefix}_q2")
        ms = mb.reduce_mean(x=q2, axes=[2], keep_dims=True, name=f"{prefix}_ms")
        inv = mb.rsqrt(x=mb.add(x=ms, y=eps_f16), name=f"{prefix}_rsqrt")
        g = _checked_f16(gamma_hd, prefix).reshape(1, 1, cfg.enc_head_dim, 1)
        return mb.mul(x=mb.mul(x=qh, y=inv), y=g, name=f"{prefix}_out")

    def mil_rope(qh, prefix: str):
        if use_split:
            q1, q2 = mb.split(x=qh, num_splits=2, axis=2, name=f"{prefix}_split")
        else:
            q1 = mb.slice_by_index(
                x=qh, begin=[0, 0, 0, 0], end=[1, cfg.enc_heads, half_d, t_frames], name=f"{prefix}_1"
            )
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
            gu1_w = resolve_weight_4d(
                f"l{l_idx}_ff1_gu",
                np.concatenate(
                    [weights[p + "feed_forward1.gate_proj.weight"], weights[p + "feed_forward1.up_proj.weight"]],
                    axis=0,
                ),
            )
            gu1_b = resolve_bias_1d(
                f"l{l_idx}_ff1_gu",
                np.concatenate(
                    [weights[p + "feed_forward1.gate_proj.bias"], weights[p + "feed_forward1.up_proj.bias"]], axis=0
                ),
            )
            gu1 = mb.conv(x=n1, weight=gu1_w, bias=gu1_b, name=f"l{l_idx}_ff1_gu")
            if use_split:
                g1, u1 = mb.split(x=gu1, num_splits=2, axis=1, name=f"l{l_idx}_ff1_split")
            else:
                g1 = mb.slice_by_index(x=gu1, begin=[0, 0, 0, 0], end=[1, cfg.enc_ffn, 1, t_frames])
                u1 = mb.slice_by_index(x=gu1, begin=[0, cfg.enc_ffn, 0, 0], end=[1, 2 * cfg.enc_ffn, 1, t_frames])
            mid1 = mb.mul(
                x=mb.silu(x=g1),
                y=mb.mul(x=u1, y=inv_swiglu_gauge, name=f"l{l_idx}_ff1_u_gauge"),
                name=f"l{l_idx}_ff1_mid",
            )
            d1 = mb.conv(
                x=mid1,
                weight=resolve_weight_4d(
                    f"l{l_idx}_ff1_down", weights[p + "feed_forward1.down_proj.weight"] * ff_down_weight_scale
                ),
                bias=resolve_bias_1d(f"l{l_idx}_ff1_down", weights[p + "feed_forward1.down_proj.bias"] * ff_res_scale),
                name=f"l{l_idx}_ff1_down",
            )
            h = mb.add(x=h, y=d1, name=f"l{l_idx}_res1")

            # 2. QK-RMSNorm + 1D RoPE Multi-Head Self-Attention (fused QKV conv1x1 + exact <=16x Q/K subnormal lift)
            na = mil_rmsnorm(h, weights[p + "norm_self_att.weight"], f"l{l_idx}_na")
            w_q = weights[p + "self_attn.linear_q.weight"]
            w_k = weights[p + "self_attn.linear_k.weight"]
            qk_lift = qk_subnormal_lift_scale(w_q, w_k)
            qkv_w = resolve_weight_4d(
                f"l{l_idx}_qkv",
                np.concatenate(
                    [
                        w_q * qk_lift,
                        w_k * qk_lift,
                        weights[p + "self_attn.linear_v.weight"],
                    ],
                    axis=0,
                ),
            )
            qkv = mb.conv(x=na, weight=qkv_w, name=f"l{l_idx}_qkv")
            if use_split:
                q, k, v = mb.split(x=qkv, num_splits=3, axis=1, name=f"l{l_idx}_qkv_split")
            else:
                q = mb.slice_by_index(x=qkv, begin=[0, 0, 0, 0], end=[1, cfg.enc_hidden, 1, t_frames])
                k = mb.slice_by_index(x=qkv, begin=[0, cfg.enc_hidden, 0, 0], end=[1, 2 * cfg.enc_hidden, 1, t_frames])
                v = mb.slice_by_index(
                    x=qkv, begin=[0, 2 * cfg.enc_hidden, 0, 0], end=[1, 3 * cfg.enc_hidden, 1, t_frames]
                )
            q_norm_w = weights[p + "self_attn.q_norm.weight"]
            if fold_qnorm_scale:
                q_norm_w = (np.asarray(q_norm_w, dtype=np.float64) * float(inv_sqrt_d)).astype(np.float32)
            qh = mil_rope(
                mil_head_rmsnorm(
                    mb.reshape(x=q, shape=[1, cfg.enc_heads, cfg.enc_head_dim, t_frames]),
                    q_norm_w,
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
            if use_sdpa:
                # Experimental opt-in only: on real 16L Cohere 2.0B masked inputs (t32_masked_24, sink ch=1276 ~11,312),
                # iOS 18 scaled_dot_product_attention diverges on ANE vs CPU (max=232.0, p99=0.2798 vs 0.0067 on CPU)
                # and adds zero net op reduction after the 4 layout transposes. Keep default False.
                q_sdpa = mb.transpose(x=qh, perm=[0, 1, 3, 2], name=f"l{l_idx}_q_sdpa")
                k_sdpa = mb.transpose(x=kh, perm=[0, 1, 3, 2], name=f"l{l_idx}_k_sdpa")
                v_sdpa = mb.transpose(x=vh, perm=[0, 1, 3, 2], name=f"l{l_idx}_v_sdpa")
                if attn_mask is not None:
                    ctx_sdpa = mb.scaled_dot_product_attention(
                        query=q_sdpa, key=k_sdpa, value=v_sdpa, attn_mask=attn_mask, name=f"l{l_idx}_sdpa"
                    )
                else:
                    ctx_sdpa = mb.scaled_dot_product_attention(
                        query=q_sdpa, key=k_sdpa, value=v_sdpa, name=f"l{l_idx}_sdpa"
                    )
                ctx = mb.transpose(x=ctx_sdpa, perm=[0, 1, 3, 2], name=f"l{l_idx}_ctx")
            else:
                qh_attn = qh if fold_qnorm_scale else mb.mul(x=qh, y=inv_sqrt_d)
                scores = mb.matmul(x=qh_attn, y=kh, transpose_x=True, name=f"l{l_idx}_scores_raw")
                if attn_mask is not None:
                    scores = mb.add(x=scores, y=attn_mask, name=f"l{l_idx}_scores")
                probs = mb.softmax(x=scores, axis=-1, name=f"l{l_idx}_probs")
                ctx = mb.matmul(x=vh, y=probs, transpose_y=True, name=f"l{l_idx}_ctx")
            ctx_flat = mb.reshape(x=ctx, shape=[1, cfg.enc_hidden, 1, t_frames])
            ao = mb.conv(
                x=ctx_flat,
                weight=resolve_weight_4d(
                    f"l{l_idx}_att_out", weights[p + "self_attn.linear_out.weight"] * att_res_scale
                ),
                bias=resolve_bias_1d(f"l{l_idx}_att_out", weights[p + "self_attn.linear_out.bias"] * att_res_scale),
                name=f"l{l_idx}_att_out",
            )
            h = mb.add(x=h, y=ao, name=f"l{l_idx}_res2")

            # 3. Conformer GLU + BN-Folded Depthwise Conv
            nc = mil_rmsnorm(h, weights[p + "norm_conv.weight"], f"l{l_idx}_nc")
            pw1 = mb.conv(
                x=nc,
                weight=resolve_weight_4d(f"l{l_idx}_pw1", weights[p + "conv.pointwise_conv1.weight"]),
                bias=resolve_bias_1d(f"l{l_idx}_pw1", weights[p + "conv.pointwise_conv1.bias"]),
                name=f"l{l_idx}_pw1",
            )
            if use_split:
                pw1_a, pw1_b = mb.split(x=pw1, num_splits=2, axis=1, name=f"l{l_idx}_pw1_split")
            else:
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
                weight=_checked_f16(dw_w, "depthwise weight")[:, :, None, :],
                bias=_checked_f16(dw_b, "depthwise bias"),
                pad_type="custom",
                pad=[0, 0, pad, pad],
                groups=cfg.enc_hidden,
                name=f"l{l_idx}_dw",
            )
            pw2_silu = mb.silu(x=dw, name=f"l{l_idx}_pw2_silu")
            pw2_in = mb.mul(x=pw2_silu, y=inv_pw2_gauge, name=f"l{l_idx}_pw2_gauge")
            pw2 = mb.conv(
                x=pw2_in,
                weight=resolve_weight_4d(
                    f"l{l_idx}_pw2", weights[p + "conv.pointwise_conv2.weight"] * pw2_weight_scale
                ),
                bias=resolve_bias_1d(f"l{l_idx}_pw2", weights[p + "conv.pointwise_conv2.bias"] * conv_res_scale),
                name=f"l{l_idx}_pw2",
            )
            h = mb.add(x=h, y=pw2, name=f"l{l_idx}_res3")

            # 4. Macaron SwiGLU FFN 2 (fused gate+up conv1x1)
            n2 = mil_rmsnorm(h, weights[p + "norm_feed_forward2.weight"], f"l{l_idx}_n2")
            gu2_w = resolve_weight_4d(
                f"l{l_idx}_ff2_gu",
                np.concatenate(
                    [weights[p + "feed_forward2.gate_proj.weight"], weights[p + "feed_forward2.up_proj.weight"]],
                    axis=0,
                ),
            )
            gu2_b = resolve_bias_1d(
                f"l{l_idx}_ff2_gu",
                np.concatenate(
                    [weights[p + "feed_forward2.gate_proj.bias"], weights[p + "feed_forward2.up_proj.bias"]], axis=0
                ),
            )
            gu2 = mb.conv(x=n2, weight=gu2_w, bias=gu2_b, name=f"l{l_idx}_ff2_gu")
            if use_split:
                g2, u2 = mb.split(x=gu2, num_splits=2, axis=1, name=f"l{l_idx}_ff2_split")
            else:
                g2 = mb.slice_by_index(x=gu2, begin=[0, 0, 0, 0], end=[1, cfg.enc_ffn, 1, t_frames])
                u2 = mb.slice_by_index(x=gu2, begin=[0, cfg.enc_ffn, 0, 0], end=[1, 2 * cfg.enc_ffn, 1, t_frames])
            mid2 = mb.mul(
                x=mb.silu(x=g2),
                y=mb.mul(x=u2, y=inv_swiglu_gauge, name=f"l{l_idx}_ff2_u_gauge"),
                name=f"l{l_idx}_ff2_mid",
            )
            d2 = mb.conv(
                x=mid2,
                weight=resolve_weight_4d(
                    f"l{l_idx}_ff2_down", weights[p + "feed_forward2.down_proj.weight"] * ff_down_weight_scale
                ),
                bias=resolve_bias_1d(f"l{l_idx}_ff2_down", weights[p + "feed_forward2.down_proj.bias"] * ff_res_scale),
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


def audit_compressed_encoder_mil(
    mlmodel,
    cfg: CohereConfig,
    *,
    layer_start: int = 0,
    layer_end: int | None = None,
) -> dict[str, object]:
    """Fail-closed audit asserting zero non-layer constants (`mul_*_y`, `cos_tbl`, `sin_tbl`, `l*_dw`) are quantized.

    Every `constexpr_*` weight producer in the compressed MIL program must exclusively feed the `weight` input
    of an allowlisted encoder linear conv op `l{i}_{suffix}` in `[layer_start, layer_end)`.
    """
    hi = cfg.enc_layers if layer_end is None else layer_end
    allowed_linear_ops = frozenset(
        f"l{i}_{suffix}"
        for i in range(layer_start, hi)
        for suffix in COHERE_ENCODER_MIL_LINEAR_SUFFIXES
    )
    ops = list(mlmodel._mil_program.functions["main"].operations)
    violations: list[str] = []
    quantized_linear_producers: dict[str, str] = {}

    for op in ops:
        if not op.op_type.startswith("constexpr_"):
            continue
        out_vars = list(op.outputs)
        names_to_check = [n for n in (op.name, *(v.name for v in out_vars)) if n]
        for nm in names_to_check:
            lower = nm.lower()
            if "cos_tbl" in lower or "sin_tbl" in lower or (lower.startswith("mul_") and "_y" in lower):
                violations.append(
                    f"non-layer constant {nm!r} quantized via {op.op_type}"
                )
        children_seen = 0
        for out_var in out_vars:
            for child in out_var.child_ops:
                children_seen += 1
                is_allowed_weight = (
                    child.op_type == "conv"
                    and child.name in allowed_linear_ops
                    and child.inputs.get("weight") is out_var
                )
                if not is_allowed_weight:
                    violations.append(
                        f"{op.op_type}({op.name or out_var.name}) feeds non-allowlisted consumer "
                        f"{child.op_type}({child.name!r})"
                    )
                else:
                    quantized_linear_producers[str(child.name)] = str(op.op_type)
        if children_seen == 0:
            violations.append(f"dangling {op.op_type}({op.name!r}) with zero consumers")

    for op in ops:
        if op.op_type == "conv" and op.name and op.name.endswith("_dw"):
            w_op = op.inputs["weight"].op
            if w_op is None or w_op.op_type != "const":
                violations.append(
                    f"depthwise conv {op.name} weight must remain FP16 const, got "
                    f"{w_op.op_type if w_op is not None else None!r}"
                )

    if violations:
        raise ValueError(
            "Compressed MIL non-layer quantization audit FAILED: " + "; ".join(violations[:8])
        )

    return {
        "layer_start": layer_start,
        "layer_end": hi,
        "quantized_linear_ops": len(quantized_linear_producers),
        "quantized_non_layer_ops": 0,
        "op_producers": quantized_linear_producers,
    }


def extract_compressed_q4_luts(mlmodel) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Extracts exact `(lut_mat [G, 16], idx_mat [G, R*C])` pairs from compressed Q4 ops for reuse across buckets."""
    luts: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for op in mlmodel._mil_program.functions["main"].operations:
        if op.op_type == "conv" and op.name:
            wp = op.inputs["weight"].op
            if wp is not None and wp.op_type == "constexpr_lut_to_dense":
                lut = wp.inputs["lut"].val
                idx = wp.inputs["indices"].val
                n_g = int(lut.shape[0])
                luts[str(op.name)] = (
                    np.ascontiguousarray(lut.reshape(n_g, 16)),
                    np.ascontiguousarray(idx.reshape(n_g, -1).astype(np.uint8)),
                )
    return luts


def _make_replay_q4_lut_fn(op_name: str, lut_mat: np.ndarray, idx_mat: np.ndarray):
    cursor = [0]
    n_groups = int(lut_mat.shape[0])

    def _replay(group_weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        g = cursor[0]
        if g >= n_groups:
            raise ValueError(f"Cached Q4 LUT replay exhausted for {op_name}: group {g} >= {n_groups}")
        if group_weight.size != idx_mat.shape[1]:
            raise ValueError(
                f"Cached Q4 LUT size mismatch for {op_name} group {g}: "
                f"got {group_weight.size}, expected {idx_mat.shape[1]}"
            )
        cursor[0] = g + 1
        return lut_mat[g], idx_mat[g]

    return _replay


def compress_cohere_encoder(
    mlmodel,
    cfg: CohereConfig,
    precision: str,
    *,
    layer_start: int = 0,
    layer_end: int | None = None,
    q8_protected_ops: set[str] | None = None,
    fp16_protected_ops: set[str] | None = None,
    pre_palettized_ops: set[str] | None = None,
    cached_q4_luts: Mapping[str, tuple[np.ndarray, np.ndarray]] | None = None,
):
    """Applies W4 group-32 palettization to general body ops, Q8 to low-activation protected ops, and FP16 to
    high-activation ops (`fp8_scale >= 150`) so ANE INT8 convs obey both the `|x_j| < 4096.0` (`2^12`, 16x
    pre-scale) per-element input ceiling and the `+-32,768` (`x127` pre-scale) MAC accumulator limit.

    Uses `global_config=None` with an explicit allowlist of stage linear conv ops (`l{i}_{suffix}`) so non-layer
    constants — including RoPE `cos_tbl`/`sin_tbl` (`mul_*_y_0`), depthwise convs (`l{i}_dw`), and RMSNorm gammas —
    always remain untouched FP16 `const` tensors, verified fail-closed by `audit_compressed_encoder_mil`.

    When `pre_palettized_ops` is provided (from `--gptq-w4`), those ops extract their exact zero-loss 16-entry
    FP16 LUTs directly via `_exact_q4_lut_fn` rather than re-running activation-blind k-means.

    NOTE: `enable_per_channel_scale=False` is mandatory on CoreML iOS18/macOS15 because enabling it emits
    chained `constexpr_blockwise_shift_scale` ops that fall back 100% to CPU (7.9x slower, 3x larger).
    """
    import coremltools as ct

    hi = cfg.enc_layers if layer_end is None else layer_end
    stage_linear_ops: tuple[str, ...] = tuple(
        f"l{i}_{suffix}"
        for i in range(layer_start, hi)
        for suffix in COHERE_ENCODER_MIL_LINEAR_SUFFIXES
    )
    dw_op_names = frozenset(f"l{i}_dw" for i in range(layer_start, hi))
    valid_all_linear_ops = _expected_encoder_linear_ops(cfg)
    fp16_ops = set(fp16_protected_ops) if fp16_protected_ops is not None else set()
    q8_ops_raw = set(q8_protected_ops) if q8_protected_ops is not None else set()
    pre_pal_ops = set(pre_palettized_ops) if pre_palettized_ops is not None else set()

    if precision == "q8":
        if pre_pal_ops:
            raise ValueError("pre_palettized_ops is only valid when precision='q4'")
        unknown_ops = sorted(fp16_ops - valid_all_linear_ops)
        if unknown_ops:
            raise ValueError(f"fp16_protected_ops contains unknown Cohere linear op(s): {unknown_ops[:5]}")
        q8_op_cfg = ct.optimize.coreml.OpLinearQuantizerConfig(
            mode="linear_symmetric",
            dtype="int8",
            granularity="per_channel",
            weight_threshold=2048,
        )
        q8_configs: dict[str, object] = {
            op_name: q8_op_cfg for op_name in stage_linear_ops if op_name not in fp16_ops
        }
        if q8_configs:
            q_cfg = ct.optimize.coreml.OptimizationConfig(
                global_config=None,
                op_name_configs=q8_configs,
            )
            compressed = ct.optimize.coreml.linear_quantize_weights(mlmodel, config=q_cfg)
        else:
            compressed = mlmodel
        audit_compressed_encoder_mil(compressed, cfg, layer_start=layer_start, layer_end=hi)
        return compressed

    if precision == "q4":
        q8_ops = q8_ops_raw - fp16_ops
        if pre_pal_ops:
            collision = sorted(pre_pal_ops & (fp16_ops | q8_ops | dw_op_names))
            if collision:
                raise ValueError(
                    f"pre_palettized_ops collides with protected/dw ops: {collision[:5]}"
                )
        unknown_ops = sorted((fp16_ops | q8_ops_raw | pre_pal_ops) - valid_all_linear_ops)
        if unknown_ops:
            raise ValueError(f"Protected/pre-palettized ops contain unknown Cohere linear op(s): {unknown_ops[:5]}")
        kmeans_cfg = ct.optimize.coreml.OpPalettizerConfig(
            nbits=4,
            mode="kmeans",
            granularity="per_grouped_channel",
            group_size=32,
            enable_per_channel_scale=False,
            num_kmeans_workers=min(os.cpu_count() or 4, 8),
            weight_threshold=2048,
        )
        custom_cfg = ct.optimize.coreml.OpPalettizerConfig(
            mode="custom",
            lut_function=_exact_q4_lut_fn,
            granularity="per_grouped_channel",
            group_size=32,
            enable_per_channel_scale=False,
            weight_threshold=2048,
        )
        pal_configs: dict[str, object] = {}
        for op_name in stage_linear_ops:
            if op_name in fp16_ops or op_name in q8_ops:
                continue
            if cached_q4_luts is not None and op_name in cached_q4_luts:
                lm, im = cached_q4_luts[op_name]
                pal_configs[op_name] = ct.optimize.coreml.OpPalettizerConfig(
                    mode="custom",
                    lut_function=_make_replay_q4_lut_fn(op_name, lm, im),
                    granularity="per_grouped_channel",
                    group_size=32,
                    enable_per_channel_scale=False,
                    weight_threshold=2048,
                )
            else:
                pal_configs[op_name] = custom_cfg if op_name in pre_pal_ops else kmeans_cfg
        if pal_configs:
            pal_cfg = ct.optimize.coreml.OptimizationConfig(
                global_config=None,
                op_name_configs=pal_configs,
            )
            # CoreMLTools' palettize_weights.__del__ closes its class-level `_compress_pool` without
            # clearing it, causing subsequent passes in the same process to fail with "Pool not running".
            # Reset only a non-running pool before invoking palettize_weights (never clear a live pool
            # afterwards, because CoreMLTools registers an atexit callback calling `_compress_pool.terminate()`).
            from multiprocessing import pool as _mp_pool

            from coremltools.optimize.coreml._quantization_passes import palettize_weights as _pw

            stale_pool = getattr(_pw, "_compress_pool", None)
            if stale_pool is not None and getattr(stale_pool, "_state", None) != _mp_pool.RUN:
                stale_pool.terminate()
                stale_pool.join()
                _pw._compress_pool = None
            palettized = ct.optimize.coreml.palettize_weights(mlmodel, config=pal_cfg)
        else:
            palettized = mlmodel
        q8_promote = {
            op_name: ct.optimize.coreml.OpLinearQuantizerConfig(
                mode="linear_symmetric",
                dtype="int8",
                granularity="per_channel",
                weight_threshold=2048,
            )
            for op_name in stage_linear_ops
            if op_name in q8_ops
        }
        if q8_promote:
            q8_cfg = ct.optimize.coreml.OptimizationConfig(global_config=None, op_name_configs=q8_promote)
            compressed = ct.optimize.coreml.linear_quantize_weights(palettized, config=q8_cfg)
        else:
            compressed = palettized
        audit_compressed_encoder_mil(compressed, cfg, layer_start=layer_start, layer_end=hi)
        return compressed

    raise ValueError(f"Unsupported precision {precision!r}")


def inspect_compute_plan(mlmodelc_dir: Path, *, function_name: str | None = None) -> dict[str, object]:
    # CoreML Python MLComputePlan exposes functions by name on multi-function models when loaded with default config,
    # and we verify exact function placement via Swift/CoreML MLModelConfiguration.functionName when specified.
    if function_name is not None:
        swift_src = (
            "import CoreML\nimport Foundation\n"
            f"let url = URL(fileURLWithPath: {json.dumps(str(mlmodelc_dir))})\n"
            "let cfg = MLModelConfiguration()\n"
            "cfg.computeUnits = .cpuAndNeuralEngine\n"
            f"cfg.functionName = {json.dumps(function_name)}\n"
            "let plan = try await MLComputePlan.load(contentsOf: url, configuration: cfg)\n"
            f"guard case let .program(prog) = plan.modelStructure,\n"
            f"      let fn = prog.functions[{json.dumps(function_name)}] else {{\n"
            '  fputs("Missing function in compiled model\\n", stderr)\n'
            "  exit(1)\n"
            "}\n"
            "var total = 0, ane = 0, cpu = 0, gpu = 0\n"
            "var nonAne: [(String, String)] = []\n"
            "func walk(_ block: MLModelStructure.Program.Block) {\n"
            "  for op in block.operations {\n"
            "    let name = op.operatorName\n"
            '    let kind = name.split(separator: ".").last.map(String.init) ?? name\n'
            "    let u = plan.deviceUsage(for: op)\n"
            '    if u == nil && kind != "const" && !kind.hasPrefix("constexpr_") {\n'
            '      fputs("Missing compute placement for \\(name)\\n", stderr)\n'
            "      exit(1)\n"
            "    }\n"
            "    if let u = u {\n"
            "      total += 1\n"
            "      switch u.preferred {\n"
            "      case .neuralEngine: ane += 1\n"
            "      case .cpu:\n"
            "        cpu += 1\n"
            '        nonAne.append(("CPU", name))\n'
            "      case .gpu:\n"
            "        gpu += 1\n"
            '        nonAne.append(("GPU", name))\n'
            "      @unknown default:\n"
            '        fputs("Unknown compute placement for \\(name)\\n", stderr)\n'
            "        exit(1)\n"
            "      }\n"
            "    }\n"
            "    for sub in op.blocks {\n"
            "      walk(sub)\n"
            "    }\n"
            "  }\n"
            "}\n"
            "walk(fn.block)\n"
            "for (dev, opName) in nonAne {\n"
            '  print("NON_ANE\\t\\(dev)\\t\\(opName)")\n'
            "}\n"
            'print("TOTAL\\t\\(total)\\t\\(ane)\\t\\(cpu)\\t\\(gpu)")\n'
        )
        with tempfile.TemporaryDirectory(prefix="cohere_mf_plan_") as td:
            sf = Path(td) / "plan.swift"
            sf.write_text(swift_src, encoding="utf-8")
            proc = subprocess.run(["swift", str(sf)], capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            detail = proc.stderr.strip() or proc.stdout.strip() or f"exit code {proc.returncode}"
            raise RuntimeError(f"MultiFunction compute placement failed for {function_name}: {detail}")
        total = ane = cpu = gpu = 0
        non_ane_ops: list[dict[str, str]] = []
        found_total = False
        for line in proc.stdout.strip().splitlines():
            cols = line.split("\t")
            if cols[0] == "NON_ANE" and len(cols) >= 3:
                non_ane_ops.append({"op": cols[2], "device": cols[1]})
            elif cols[0] == "TOTAL" and len(cols) == 5:
                total, ane, cpu, gpu = (int(x) for x in cols[1:5])
                found_total = True
        if not found_total or not total:
            raise RuntimeError(f"No compute placement evidence for compiled model function {function_name}")
        return {"total_ops": total, "ane_ops": ane, "cpu_ops": cpu, "gpu_ops": gpu, "non_ane_ops": non_ane_ops}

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
            kind = op.operator_name.rsplit(".", 1)[-1]
            if usage is None and kind != "const" and not kind.startswith("constexpr_"):
                raise RuntimeError(f"Missing compute placement for {op.operator_name}")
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
                else:
                    raise RuntimeError(f"Unknown compute placement for {op.operator_name}: {dev}")
            for sub in getattr(op, "blocks", ()):
                walk(sub)

    walk(program.functions["main"].block)
    if not stats["total_ops"]:
        raise RuntimeError("No compute placement evidence for compiled model")
    return stats


def inspect_compute_plans_batch(targets: Sequence[tuple[Path, str | None]]) -> list[dict[str, object]]:
    """Checks MLComputePlan placement for multiple targets, batching multifunction checks into one `swift` run."""
    if not targets:
        return []
    if len(targets) == 1 or all(fn_name is None for _, fn_name in targets):
        return [inspect_compute_plan(path, function_name=fn_name) for path, fn_name in targets]

    entries_swift = ",\n".join(
        f"  ({json.dumps(str(path))}, {json.dumps(fn_name) if fn_name is not None else 'nil'})"
        for path, fn_name in targets
    )
    swift_src = (
        "import CoreML\nimport Foundation\n"
        f"let targets: [(String, String?)] = [\n{entries_swift}\n]\n"
        "for (idx, item) in targets.enumerated() {\n"
        "  let url = URL(fileURLWithPath: item.0)\n"
        "  let cfg = MLModelConfiguration()\n"
        "  cfg.computeUnits = .cpuAndNeuralEngine\n"
        "  if let fnName = item.1 { cfg.functionName = fnName }\n"
        "  let plan = try await MLComputePlan.load(contentsOf: url, configuration: cfg)\n"
        '  let fnKey = item.1 ?? "main"\n'
        "  guard case let .program(prog) = plan.modelStructure,\n"
        "        let fn = prog.functions[fnKey] else {\n"
        '    fputs("Missing function \\(fnKey) in \\(item.0)\\n", stderr)\n'
        "    exit(1)\n"
        "  }\n"
        "  var total = 0, ane = 0, cpu = 0, gpu = 0\n"
        "  var nonAne: [(String, String)] = []\n"
        "  func walk(_ block: MLModelStructure.Program.Block) {\n"
        "    for op in block.operations {\n"
        "      let name = op.operatorName\n"
        '      let kind = name.split(separator: ".").last.map(String.init) ?? name\n'
        "      let u = plan.deviceUsage(for: op)\n"
        '      if u == nil && kind != "const" && !kind.hasPrefix("constexpr_") {\n'
        '        fputs("Missing compute placement for \\(name)\\n", stderr)\n'
        "        exit(1)\n"
        "      }\n"
        "      if let u = u {\n"
        "        total += 1\n"
        "        switch u.preferred {\n"
        "        case .neuralEngine: ane += 1\n"
        "        case .cpu:\n"
        "          cpu += 1\n"
        '          nonAne.append(("CPU", name))\n'
        "        case .gpu:\n"
        "          gpu += 1\n"
        '          nonAne.append(("GPU", name))\n'
        "        @unknown default:\n"
        '          fputs("Unknown compute placement for \\(name)\\n", stderr)\n'
        "          exit(1)\n"
        "        }\n"
        "      }\n"
        "      for sub in op.blocks { walk(sub) }\n"
        "    }\n"
        "  }\n"
        "  walk(fn.block)\n"
        "  for (dev, opName) in nonAne {\n"
        '    print("NON_ANE\\t\\(idx)\\t\\(dev)\\t\\(opName)")\n'
        "  }\n"
        '  print("TOTAL\\t\\(idx)\\t\\(total)\\t\\(ane)\\t\\(cpu)\\t\\(gpu)")\n'
        "}\n"
    )
    with tempfile.TemporaryDirectory(prefix="cohere_mf_plan_batch_") as td:
        sf = Path(td) / "plan_batch.swift"
        sf.write_text(swift_src, encoding="utf-8")
        proc = subprocess.run(["swift", str(sf)], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip() or f"exit code {proc.returncode}"
        raise RuntimeError(f"Batched MultiFunction compute placement failed: {detail}")

    results: list[dict[str, object] | None] = [None] * len(targets)
    non_ane_by_idx: list[list[dict[str, str]]] = [[] for _ in targets]
    for line in proc.stdout.strip().splitlines():
        cols = line.split("\t")
        if cols[0] == "NON_ANE" and len(cols) >= 4:
            non_ane_by_idx[int(cols[1])].append({"op": cols[3], "device": cols[2]})
        elif cols[0] == "TOTAL" and len(cols) == 6:
            idx = int(cols[1])
            total, ane, cpu, gpu = (int(x) for x in cols[2:6])
            if not total:
                raise RuntimeError(f"No compute placement evidence for {targets[idx]}")
            results[idx] = {
                "total_ops": total,
                "ane_ops": ane,
                "cpu_ops": cpu,
                "gpu_ops": gpu,
                "non_ane_ops": non_ane_by_idx[idx],
            }
    if any(r is None for r in results):
        missing = [i for i, r in enumerate(results) if r is None]
        raise RuntimeError(f"Missing batched MLComputePlan output for target indices {missing}")
    return [r for r in results if r is not None]

def export_cpu_head_and_vocab(
    model_dir: Path,
    weights: Mapping[str, np.ndarray],
    cfg: CohereConfig,
    out_dir: Path,
    source_meta: Mapping[str, str] | None = None,
    *,
    decoder_q4: bool = False,
    decoder_q4_policy: DecoderQ4Policy | str | None = None,
) -> tuple[dict[str, object], dict[str, object]]:
    """Writes `cpu_head.safetensors` (v2, v3, or v3_hybrid + Matrix8 lm_head + FP32 special embeds)
    and `cohere_vocab.json`."""
    from safetensors.numpy import save_file

    policy = resolve_decoder_q4_policy(decoder_q4=decoder_q4, decoder_q4_policy=decoder_q4_policy)
    if "dec.lm_head.q" in weights:
        raise ValueError("Refusing to export cpu_head from an already-quantized cpu_head mapping")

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

    def put_layer_linear(base: str, mat: np.ndarray) -> None:
        use_q4 = policy is DecoderQ4Policy.ALL or (
            policy is DecoderQ4Policy.KEEP_FFN_DOWN_I8 and not base.endswith(".ffn.down")
        )
        if use_q4:
            q4, s4 = quantize_matrix4_b64(mat)
            cpu_tensors[base + ".q4"] = q4
            cpu_tensors[base + ".s4"] = s4
        else:
            put_matrix8(base, mat)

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
        weights[p_sub + "conv.3.weight"].reshape(weights[p_sub + "conv.3.weight"].shape[0], -1).astype(np.float16)
    )
    cpu_tensors["sub.pw1.b"] = np.ascontiguousarray(weights[p_sub + "conv.3.bias"].astype(np.float32))
    cpu_tensors["sub.dw2.w"] = np.ascontiguousarray(weights[p_sub + "conv.5.weight"].astype(np.float32))
    cpu_tensors["sub.dw2.b"] = np.ascontiguousarray(weights[p_sub + "conv.5.bias"].astype(np.float32))
    cpu_tensors["sub.pw2.w"] = np.ascontiguousarray(
        weights[p_sub + "conv.6.weight"].reshape(weights[p_sub + "conv.6.weight"].shape[0], -1).astype(np.float16)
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
        put_layer_linear(op + "self.qkv", qkv)
        put_layer_linear(op + "self.o", weights[lp + "self_attention.o_proj.weight"])
        cpu_tensors[op + "self.qn"] = np.ascontiguousarray(
            weights[lp + "self_attention.q_norm.weight"].astype(np.float32)
        )
        cpu_tensors[op + "self.kn"] = np.ascontiguousarray(
            weights[lp + "self_attention.k_norm.weight"].astype(np.float32)
        )

        cpu_tensors[op + "cross_norm"] = np.ascontiguousarray(weights[lp + "cross_norm.weight"].astype(np.float32))
        put_layer_linear(op + "cross.q", weights[lp + "cross_attention.q_proj.weight"])
        ck = (weights[lp + "cross_attention.k_proj.weight"].astype(np.float64) @ bridge).astype(np.float32)
        cv = (weights[lp + "cross_attention.v_proj.weight"].astype(np.float64) @ bridge).astype(np.float32)
        put_layer_linear(op + "cross.kv", np.concatenate([ck, cv], axis=0))
        put_layer_linear(op + "cross.o", weights[lp + "cross_attention.o_proj.weight"])
        cpu_tensors[op + "cross.qn"] = np.ascontiguousarray(
            weights[lp + "cross_attention.q_norm.weight"].astype(np.float32)
        )
        cpu_tensors[op + "cross.kn"] = np.ascontiguousarray(
            weights[lp + "cross_attention.k_norm.weight"].astype(np.float32)
        )

        cpu_tensors[op + "ffn_norm"] = np.ascontiguousarray(weights[lp + "ffn_norm.weight"].astype(np.float32))
        gu = np.concatenate([weights[lp + "ffn.gate_proj.weight"], weights[lp + "ffn.up_proj.weight"]], axis=0)
        put_layer_linear(op + "ffn.gu", gu)
        put_layer_linear(op + "ffn.down", weights[lp + "ffn.down_proj.weight"])

    schema_version, quant_format = cpu_head_schema_for_policy(policy)
    expected_keys = expected_cpu_head_keys_for_policy(cfg, policy)
    actual_keys = frozenset(cpu_tensors.keys())
    if actual_keys != expected_keys:
        extra = sorted(actual_keys - expected_keys)
        missing = sorted(expected_keys - actual_keys)
        raise ValueError(
            f"{schema_version} dead-tensor allowlist gate FAILED: extra={extra[:5]}, missing={missing[:5]}"
        )

    for key, tensor in cpu_tensors.items():
        if np.issubdtype(tensor.dtype, np.floating) and not np.isfinite(tensor).all():
            raise ValueError(f"Non-finite exported CPU tensor {key}")
    head_path = out_dir / "cpu_head.safetensors"
    head_meta: dict[str, str] = {
        "model_family": "cohere_asr_v2",
        "schema_version": schema_version,
        "quant_format": quant_format,
        "ane_residual_scale": str(res_scale),
    }
    effective_meta = source_meta if source_meta is not None else getattr(weights, "metadata", None)
    if isinstance(effective_meta, Mapping) and DERIVED_META_KEY in effective_meta:
        head_meta[DERIVED_META_KEY] = str(effective_meta[DERIVED_META_KEY])
        if SOURCE_SHA_META_KEY in effective_meta:
            head_meta[SOURCE_SHA_META_KEY] = str(effective_meta[SOURCE_SHA_META_KEY])
        if STAGE_META_KEY in effective_meta:
            head_meta[STAGE_META_KEY] = str(effective_meta[STAGE_META_KEY])
    save_file(
        cpu_tensors,
        str(head_path),
        metadata=head_meta,
    )
    os.chmod(head_path, 0o644)

    vocab_payload = {
        "model_type": "cohere_asr_v2",
        "enc_hidden": cfg.enc_hidden,
        "enc_layers": cfg.enc_layers,
        "enc_heads": cfg.enc_heads,
        "enc_ffn": cfg.enc_ffn,
        "conv_kernel": cfg.conv_kernel,
        "subsampling_factor": cfg.subsampling_factor,
        "subsampling_channels": cfg.subsampling_channels,
        "mel_bins": cfg.mel_bins,
        "ffn_residual_scale": cfg.ffn_residual_scale,
        "residual_stream_scale": cfg.residual_stream_scale,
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

class _OverlayWeights(Mapping[str, np.ndarray]):
    """Lightweight read-only weight mapping applying in-memory FP32 deltas onto stock weights."""

    def __init__(self, base: Mapping[str, np.ndarray], overrides: Mapping[str, np.ndarray]) -> None:
        self._base = base
        self._overrides = overrides

    def __getitem__(self, key: str) -> np.ndarray:
        if key in self._overrides:
            return self._overrides[key]
        return self._base[key]

    def __iter__(self):
        return iter(self._base)

    def __len__(self) -> int:
        return len(self._base)

    def __contains__(self, key: object) -> bool:
        return key in self._overrides or key in self._base


def _map_hf_decoder_key_to_cpu_head_keys(
    hf_key: str,
    cfg: CohereConfig,
    *,
    is_v3: bool = False,
    policy: DecoderQ4Policy | None = None,
) -> tuple[str, ...]:
    prefix = "transf_decoder._decoder."
    if not hf_key.startswith(prefix):
        raise ValueError(
            f"weight_edit_manifest.json modifies non-decoder tensor {hf_key!r}; "
            "cannot reconcile against unedited stock encoder export"
        )
    eff_policy = policy if policy is not None else (DecoderQ4Policy.ALL if is_v3 else DecoderQ4Policy.NONE)
    use_q4 = eff_policy is not DecoderQ4Policy.NONE
    q_suf, s_suf = (".q4", ".s4") if use_q4 else (".q", ".scale")
    down_q_suf, down_s_suf = (".q4", ".s4") if eff_policy is DecoderQ4Policy.ALL else (".q", ".scale")
    sub = hf_key[len(prefix) :]
    if sub == "embedding.token_embedding.weight":
        return ("dec.lm_head.q", "dec.lm_head.scale", "dec.embed_special.vecs")
    if sub == "final_norm.weight":
        return ("dec.final_norm",)
    if sub == "encoder_bridge.weight":
        return tuple(
            k for i in range(cfg.dec_layers) for k in (f"dec.{i}.cross.kv{q_suf}", f"dec.{i}.cross.kv{s_suf}")
        )
    parts = sub.split(".")
    if len(parts) >= 4 and parts[0] == "layers" and parts[1].isdigit():
        li = int(parts[1])
        if not (0 <= li < cfg.dec_layers):
            raise ValueError(f"Decoder layer index {li} out of range [0, {cfg.dec_layers}) in {hf_key!r}")
        tail = ".".join(parts[2:])
        table: dict[str, tuple[str, ...]] = {
            "self_norm.weight": (f"dec.{li}.self_norm",),
            "self_attention.q_proj.weight": (f"dec.{li}.self.qkv{q_suf}", f"dec.{li}.self.qkv{s_suf}"),
            "self_attention.k_proj.weight": (f"dec.{li}.self.qkv{q_suf}", f"dec.{li}.self.qkv{s_suf}"),
            "self_attention.v_proj.weight": (f"dec.{li}.self.qkv{q_suf}", f"dec.{li}.self.qkv{s_suf}"),
            "self_attention.o_proj.weight": (f"dec.{li}.self.o{q_suf}", f"dec.{li}.self.o{s_suf}"),
            "self_attention.q_norm.weight": (f"dec.{li}.self.qn",),
            "self_attention.k_norm.weight": (f"dec.{li}.self.kn",),
            "cross_norm.weight": (f"dec.{li}.cross_norm",),
            "cross_attention.q_proj.weight": (f"dec.{li}.cross.q{q_suf}", f"dec.{li}.cross.q{s_suf}"),
            "cross_attention.k_proj.weight": (f"dec.{li}.cross.kv{q_suf}", f"dec.{li}.cross.kv{s_suf}"),
            "cross_attention.v_proj.weight": (f"dec.{li}.cross.kv{q_suf}", f"dec.{li}.cross.kv{s_suf}"),
            "cross_attention.o_proj.weight": (f"dec.{li}.cross.o{q_suf}", f"dec.{li}.cross.o{s_suf}"),
            "cross_attention.q_norm.weight": (f"dec.{li}.cross.qn",),
            "cross_attention.k_norm.weight": (f"dec.{li}.cross.kn",),
            "ffn_norm.weight": (f"dec.{li}.ffn_norm",),
            "ffn.gate_proj.weight": (f"dec.{li}.ffn.gu{q_suf}", f"dec.{li}.ffn.gu{s_suf}"),
            "ffn.up_proj.weight": (f"dec.{li}.ffn.gu{q_suf}", f"dec.{li}.ffn.gu{s_suf}"),
            "ffn.down_proj.weight": (f"dec.{li}.ffn.down{down_q_suf}", f"dec.{li}.ffn.down{down_s_suf}"),
        }
        if tail in table:
            return table[tail]
    raise ValueError(f"Unsupported decoder tensor {hf_key!r} in weight_edit_manifest.json")


def _verify_and_extract_derived_head_deltas(
    stock_head_path: Path,
    cand_head: bytes | Path,
    *,
    model_dir: Path,
    cfg: CohereConfig,
    vocab_payload: Mapping[str, object],
    stock_weights: Mapping[str, np.ndarray],
    stock_sha256: str,
    stage: str,
    edited_tensors: Mapping[str, object],
) -> tuple[dict[str, np.ndarray], str, dict[str, str]]:
    """Verifies candidate derived cpu_head.safetensors byte-for-byte against stock on all unedited keys."""
    from safetensors import safe_open

    from ane_weights.cohere.audit import _audit_cohere_cpu_head_v2

    owns_tmp_cand = not isinstance(cand_head, Path)
    if owns_tmp_cand:
        with tempfile.NamedTemporaryFile(suffix=".safetensors", delete=False) as tf:
            tf.write(cand_head)
            tmp_cand = Path(tf.name)
    else:
        tmp_cand = cand_head
    tmp_ref_dir: Path | None = None
    try:
        cand_hdr, cand_off = read_safetensors_header(tmp_cand)
        raw_meta = cand_hdr.get("__metadata__")
        c_meta = {str(k): str(v) for k, v in raw_meta.items()} if isinstance(raw_meta, dict) else {}
        if (
            c_meta.get(DERIVED_META_KEY) != "1"
            or c_meta.get(SOURCE_SHA_META_KEY) != stock_sha256
            or c_meta.get(STAGE_META_KEY) != stage
        ):
            raise ValueError(f"Candidate cpu_head provenance mismatch: {c_meta}")

        cand_schema = c_meta.get("schema_version", "cohere_cpu_head_v2")
        cand_policy = decoder_q4_policy_for_schema(cand_schema)
        control_ids = vocab_payload["control_ids"]
        pieces = vocab_payload["pieces"]
        assert isinstance(control_ids, Mapping) and isinstance(pieces, Sequence)
        _audit_cohere_cpu_head_v2(tmp_cand, cfg, control_ids, pieces)

        ref_head_path = stock_head_path
        stock_hdr, stock_off = read_safetensors_header(ref_head_path)
        stock_meta = stock_hdr.get("__metadata__") or {}
        if stock_meta.get("schema_version") != cand_schema:
            tmp_ref_dir = Path(tempfile.mkdtemp(prefix="cohere_stock_ref_"))
            export_cpu_head_and_vocab(
                model_dir, stock_weights, cfg, tmp_ref_dir, decoder_q4_policy=cand_policy
            )
            ref_head_path = tmp_ref_dir / "cpu_head.safetensors"
            stock_hdr, stock_off = read_safetensors_header(ref_head_path)

        allowed_diff_keys = frozenset(
            k
            for hf_key in edited_tensors
            for k in _map_hf_decoder_key_to_cpu_head_keys(str(hf_key), cfg, policy=cand_policy)
        )
        expected_keys = expected_cpu_head_keys_for_policy(cfg, cand_policy)
        with ref_head_path.open("rb") as sf, mmap.mmap(sf.fileno(), 0, access=mmap.ACCESS_READ) as stock_mm:
            stock_mv = memoryview(stock_mm)

            def _verify_unedited_slices(cand_mv: memoryview) -> None:
                for key in sorted(expected_keys):
                    s_info = stock_hdr[key]
                    c_info = cand_hdr[key]
                    if s_info["dtype"] != c_info["dtype"] or s_info["shape"] != c_info["shape"]:
                        raise ValueError(f"Derived cpu_head tensor {key!r} dtype/shape mismatch vs stock")
                    s_s, s_e = int(s_info["data_offsets"][0]), int(s_info["data_offsets"][1])
                    c_s, c_e = int(c_info["data_offsets"][0]), int(c_info["data_offsets"][1])
                    if (
                        key not in allowed_diff_keys
                        and stock_mv[stock_off + s_s : stock_off + s_e] != cand_mv[cand_off + c_s : cand_off + c_e]
                    ):
                        raise ValueError(
                            f"Derived cpu_head modified undeclared tensor {key!r} outside manifest {stage!r}"
                        )

            try:
                if owns_tmp_cand:
                    assert isinstance(cand_head, bytes)
                    with memoryview(cand_head) as cand_mv:
                        _verify_unedited_slices(cand_mv)
                else:
                    with (
                        tmp_cand.open("rb") as cf,
                        mmap.mmap(cf.fileno(), 0, access=mmap.ACCESS_READ) as cand_mm,
                        memoryview(cand_mm) as cand_mv,
                    ):
                        _verify_unedited_slices(cand_mv)
            finally:
                stock_mv.release()

        deltas: dict[str, np.ndarray] = {}
        with (
            safe_open(str(tmp_cand), framework="numpy") as c_sf,
            safe_open(str(ref_head_path), framework="numpy") as s_sf,
        ):
            for hf_key, t_stat in edited_tensors.items():
                mapped = _map_hf_decoder_key_to_cpu_head_keys(hf_key, cfg, policy=cand_policy)
                req_norm = (
                    float(t_stat.get("applied_delta_frob_norm", 0.0))
                    if isinstance(t_stat, Mapping)
                    else 0.0
                )
                if req_norm > 0.0:
                    if all(np.array_equal(c_sf.get_tensor(mk), s_sf.get_tensor(mk)) for mk in mapped):
                        raise ValueError(
                            f"Derived cpu_head carries stage {stage!r} metadata but tensor {hf_key!r} is unedited stock"
                        )
                if len(mapped) == 2 and mapped[0].endswith(".q") and mapped[1].endswith(".scale"):
                    base_name = mapped[0][:-2]
                    if base_name.endswith((".ffn.down", ".self.o", ".cross.o", ".cross.q")):
                        mq = c_sf.get_tensor(mapped[0]).astype(np.float32)
                        ms = c_sf.get_tensor(mapped[1]).astype(np.float32)
                        w_deq = mq * ms[:, None]
                        w_stk = np.asarray(stock_weights[hf_key], dtype=np.float32)
                        if w_deq.shape == w_stk.shape:
                            deltas[hf_key] = w_deq - w_stk
                elif len(mapped) == 2 and mapped[0].endswith(".q4") and mapped[1].endswith(".s4"):
                    base_name = mapped[0][:-3]
                    if base_name.endswith((".ffn.down", ".self.o", ".cross.o", ".cross.q")):
                        w_deq = _dequantize_matrix4_b64(c_sf.get_tensor(mapped[0]), c_sf.get_tensor(mapped[1]))
                        w_stk = np.asarray(stock_weights[hf_key], dtype=np.float32)
                        if w_deq.shape == w_stk.shape:
                            deltas[hf_key] = w_deq - w_stk
        return deltas, cand_schema, c_meta
    finally:
        if owns_tmp_cand and tmp_cand.exists():
            tmp_cand.unlink()
        if tmp_ref_dir is not None and tmp_ref_dir.exists():
            shutil.rmtree(tmp_ref_dir, ignore_errors=True)


def reconcile_derived_cpu_head(
    model_dir: Path,
    out_dir: Path,
    *,
    stock_path: Path,
    stock_weights: Mapping[str, np.ndarray],
    cfg: CohereConfig,
    vocab_payload: Mapping[str, object],
    pre_existing_heads: Sequence[tuple[str, bytes | Path]],
    decoder_q4: bool = False,
    decoder_q4_policy: DecoderQ4Policy | str | None = None,
    ignore_manifest: bool = False,
    stock_sha256: str | None = None,
) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    """Fail-closed authoritative reconciliation of cpu_head.safetensors against weight_edit_manifest.json."""
    policy = resolve_decoder_q4_policy(decoder_q4=decoder_q4, decoder_q4_policy=decoder_q4_policy)
    manifest_path = model_dir / "weight_edit_manifest.json"
    if ignore_manifest or not manifest_path.is_file():
        return {"reconciled": False, "source": "stock"}, {}

    raw_man = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(raw_man, dict):
        raise ValueError(f"{manifest_path}: expected JSON object")
    if stock_sha256 is not None:
        if not is_valid_sha256_hex(stock_sha256):
            raise ValueError(f"Invalid precomputed stock_sha256: {stock_sha256!r}")
        stock_sha = stock_sha256
    else:
        stock_sha = sha256_file(stock_path)
    man_src_sha = str(raw_man.get("source_sha256", "")).strip()
    if man_src_sha != stock_sha:
        raise ValueError(
            f"{manifest_path}: source_sha256 {man_src_sha!r} != stock checkpoint sha256 {stock_sha!r}"
        )
    stage = str(raw_man.get("stage", "")).strip()
    if not stage:
        raise ValueError(f"{manifest_path}: missing non-empty stage name")
    tensors = raw_man.get("tensors")
    if not isinstance(tensors, Mapping):
        raise ValueError(f"{manifest_path}: missing 'tensors' mapping")
    if not tensors:
        return {"reconciled": False, "source": "manifest_empty", "stage": stage}, {}

    for hf_key in tensors:
        _map_hf_decoder_key_to_cpu_head_keys(str(hf_key), cfg, policy=policy)

    ckpt_candidates: list[Path] = [model_dir / "model.safetensors"]
    out_ckpt_raw = raw_man.get("output_checkpoint")
    if isinstance(out_ckpt_raw, str) and out_ckpt_raw.strip():
        ckpt_candidates.append(Path(out_ckpt_raw))
    expected_out_sha = str(raw_man.get("output_sha256", "")).strip()
    for cand_ckpt in ckpt_candidates:
        if not cand_ckpt.is_file():
            continue
        c_hdr, _ = read_safetensors_header(cand_ckpt)
        raw_m = c_hdr.get("__metadata__")
        c_meta = {str(k): str(v) for k, v in raw_m.items()} if isinstance(raw_m, dict) else {}
        if (
            c_meta.get(DERIVED_META_KEY) == "1"
            and c_meta.get(SOURCE_SHA_META_KEY) == stock_sha
            and c_meta.get(STAGE_META_KEY) == stage
        ):
            if expected_out_sha and sha256_file(cand_ckpt) != expected_out_sha:
                raise ValueError(f"{cand_ckpt}: sha256 disagrees with {manifest_path} output_sha256")
            derived_w, derived_m = open_lazy_safetensors_f32(cand_ckpt)
            try:
                export_cpu_head_and_vocab(
                    model_dir, derived_w, cfg, out_dir, source_meta=derived_m, decoder_q4_policy=policy
                )
                deltas = {
                    str(k): np.asarray(derived_w[str(k)], dtype=np.float32)
                    - np.asarray(stock_weights[str(k)], dtype=np.float32)
                    for k in tensors
                }
            finally:
                derived_w.close()
            return {
                "reconciled": True,
                "source": str(cand_ckpt),
                "stage": stage,
                "edited_keys": sorted(str(k) for k in tensors),
            }, deltas

    target_schema, _ = cpu_head_schema_for_policy(policy)
    stock_head_path = out_dir / "cpu_head.safetensors"
    verified_payload: bytes | Path | None = None
    verified_label: str | None = None
    verified_schema: str | None = None
    verified_meta: dict[str, str] = {}
    verified_deltas: dict[str, np.ndarray] = {}
    errors: list[str] = []
    for label, head_src in pre_existing_heads:
        try:
            deltas, cand_schema, cand_meta = _verify_and_extract_derived_head_deltas(
                stock_head_path,
                head_src,
                model_dir=model_dir,
                cfg=cfg,
                vocab_payload=vocab_payload,
                stock_weights=stock_weights,
                stock_sha256=stock_sha,
                stage=stage,
                edited_tensors=tensors,
            )
        except ValueError as exc:
            errors.append(f"{label}: {exc}")
            continue
        if verified_payload is None:
            verified_payload = head_src
            verified_label = label
            verified_schema = cand_schema
            verified_meta = cand_meta
            verified_deltas = deltas

    if verified_payload is not None and verified_label is not None:
        if verified_schema == target_schema:
            tmp_out = out_dir / ".cpu_head.reconciled.tmp"
            if isinstance(verified_payload, Path):
                shutil.copyfile(verified_payload, tmp_out)
            else:
                tmp_out.write_bytes(verified_payload)
            os.chmod(tmp_out, 0o644)
            os.replace(tmp_out, stock_head_path)
        else:
            missing_deltas = sorted(str(k) for k in tensors if str(k) not in verified_deltas)
            if missing_deltas:
                raise ValueError(
                    f"Cannot re-quantize derived {verified_schema} -> {target_schema}: "
                    f"missing extracted deltas for {missing_deltas}"
                )
            overrides = {
                k: np.asarray(stock_weights[k], dtype=np.float32) + delta for k, delta in verified_deltas.items()
            }
            prov_meta = {
                k: verified_meta[k]
                for k in (DERIVED_META_KEY, SOURCE_SHA_META_KEY, STAGE_META_KEY)
                if k in verified_meta
            }
            export_cpu_head_and_vocab(
                model_dir,
                _OverlayWeights(stock_weights, overrides),
                cfg,
                out_dir,
                source_meta=prov_meta,
                decoder_q4_policy=policy,
            )
        return {
            "reconciled": True,
            "source": verified_label,
            "source_schema": verified_schema,
            "target_schema": target_schema,
            "stage": stage,
            "edited_keys": sorted(str(k) for k in tensors),
        }, verified_deltas

    detail = f" ({'; '.join(errors)})" if errors else ""
    raise ValueError(
        f"{manifest_path} declares active decoder edit stage {stage!r}, but no matching derived "
        f"model.safetensors or verified cpu_head.safetensors was found in {model_dir}{detail}"
    )


def export_cohere_bundle(
    model_dir: Path,
    out_dir: Path,
    *,
    precision: str = "q4",
    buckets: tuple[int, ...] = (32, 112),
    max_layers_per_stage: int = 24,
    gptq_w4: bool = False,
    calib_dir: Path | None = None,
    calib_clips: Sequence[Path] | None = None,
    gptq_damp_rel: float = 1e-2,
    gptq_block_cols: int = 64,
    gptq_max_frames_per_clip: int = 112,
    gptq_actorder: bool = True,
    gptq_moment_mode: GptqMomentMode = GptqMomentMode.UNCENTERED,
    gptq_bias_correction: bool = False,
    gptq_compute_rtn_baseline: bool = True,
    gptq_multi_condition: bool = True,
    gptq_calib_seed: int = 20261215,
    gptq_oas_shrink: bool = True,
    gptq_jlens: bool = True,
    gptq_split_qkv_fisher: bool = True,
    gptq_wk_obc: bool = False,
    gptq_wk_use_col_weights: bool = False,
    gptq_gptaq_alpha: float = 0.15,
    decoder_q4: bool = False,
    decoder_q4_policy: DecoderQ4Policy | str | None = None,
    multifunction: bool = False,
    ignore_weight_edit_manifest: bool = False,
    allow_missing_fp8_scales: bool = False,
    q4_plan: Mapping[str, tuple[PrecisionTier, str]] | None = None,
    stock_sha256: str | None = None,
    verify_manifest_sha256: bool = True,
) -> dict[str, object]:
    """Exports a complete Cohere Transcribe 2.0 (2.0B 48L) CoreML ANE bundle + CPU Matrix8 head."""
    buckets = tuple(int(b) for b in buckets)
    if not buckets or any(b <= 0 for b in buckets):
        raise ValueError(f"buckets must contain positive integers, got {buckets!r}")
    if len(buckets) != len(set(buckets)):
        raise ValueError(f"Duplicate bucket capacities are not allowed: {buckets!r}")
    if multifunction and len(buckets) < 2:
        raise ValueError(f"multifunction=True requires at least 2 distinct buckets, got {buckets!r}")

    clean_calib_audio: list[np.ndarray] | None = None
    loaded_calib_audio: list[np.ndarray] | None = None
    calib_clip_weights: list[float] | None = None
    raw_calib_count = 0
    if gptq_w4:
        if precision != "q4":
            raise ValueError(f"--gptq-w4 requires precision='q4', got {precision!r}")
        if calib_dir is None and not calib_clips:
            raise FileNotFoundError("Calibration corpus required for --gptq-w4 (pass --calib-dir or --calib-clips)")
        from ane_weights.gptq import load_calibration_clips

        clean_calib_audio = load_calibration_clips(
            calib_dir=calib_dir,
            calib_clips=calib_clips,
            allow_tts_synthesis=False,
        )
        raw_calib_count = len(clean_calib_audio)
        if gptq_multi_condition:
            loaded_calib_audio, calib_clip_weights = augment_gptq_calibration_clips_weighted(
                clean_calib_audio,
                seed=gptq_calib_seed,
                clean_weight=1.0,
                augmented_weight=0.20,
            )
        else:
            loaded_calib_audio = list(clean_calib_audio)
            calib_clip_weights = [1.0] * len(clean_calib_audio)

    st_path = resolve_stock_safetensors_path(model_dir)
    cfg_raw = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    weights, meta = open_lazy_safetensors_f32(st_path)
    try:
        fp8_file = model_dir / "fp8_scales.safetensors"
        if not fp8_file.is_file() and not allow_missing_fp8_scales:
            raise FileNotFoundError(
                f"fp8_scales.safetensors not found in {model_dir} "
                "(required to enforce the ANE Q8 fp8 < 150 MAC law; pass allow_missing_fp8_scales=True / "
                "--allow-missing-fp8-scales to opt out)"
            )
        fp8_scales = load_fp8_scales_safetensors(fp8_file) if fp8_file.is_file() else {}
        cfg = CohereConfig.from_hf_dict(cfg_raw, metadata=meta)
        stage_ranges = plan_runtime_ane_stages(cfg, max_layers_per_stage=max_layers_per_stage)

        pre_existing_heads: list[tuple[str, bytes | Path]] = []
        if (
            DERIVED_META_KEY not in meta
            and not ignore_weight_edit_manifest
            and (model_dir / "weight_edit_manifest.json").is_file()
        ):
            target_head_resolved = (out_dir / "cpu_head.safetensors").resolve()
            for sub_b in ("coreml_q8", "coreml_q4"):
                cand_h = model_dir / sub_b / "cpu_head.safetensors"
                if cand_h.is_file():
                    head_src: bytes | Path = (
                        cand_h.read_bytes() if cand_h.resolve() == target_head_resolved else cand_h
                    )
                    pre_existing_heads.append((f"{sub_b}/cpu_head.safetensors", head_src))

        policy = resolve_decoder_q4_policy(decoder_q4=decoder_q4, decoder_q4_policy=decoder_q4_policy)
        out_dir.mkdir(parents=True, exist_ok=True)
        vocab_payload, vitality = export_cpu_head_and_vocab(
            model_dir, weights, cfg, out_dir, source_meta=meta, decoder_q4_policy=policy
        )
        reconcile_report: dict[str, object] = {
            "reconciled": False,
            "source": "derived_checkpoint" if DERIVED_META_KEY in meta else "stock",
        }
        reconciled_deltas: dict[str, np.ndarray] = {}
        if DERIVED_META_KEY not in meta:
            reconcile_report, reconciled_deltas = reconcile_derived_cpu_head(
                model_dir,
                out_dir,
                stock_path=st_path,
                stock_weights=weights,
                cfg=cfg,
                vocab_payload=vocab_payload,
                pre_existing_heads=pre_existing_heads,
                decoder_q4_policy=policy,
                ignore_manifest=ignore_weight_edit_manifest,
                stock_sha256=stock_sha256,
            )
            if reconcile_report.get("reconciled"):
                print(
                    f"[cohere_coreml] Reconciled derived cpu_head.safetensors from {reconcile_report['source']} "
                    f"(stage={reconcile_report['stage']})",
                    flush=True,
                )
        del pre_existing_heads
        cpu_head_bytes = (out_dir / "cpu_head.safetensors").stat().st_size

        if q4_plan is None:
            q4_plan_use = build_encoder_q4_protection_plan(
                cfg,
                weights,
                fp8_scales,
                precision=precision,
                layer_start=0,
                layer_end=cfg.enc_layers,
                require_complete_fp8=bool(fp8_scales),
            )
        else:
            valid_ops = _expected_encoder_linear_ops(cfg)
            unknown_plan_ops = sorted(set(q4_plan) - valid_ops)
            if unknown_plan_ops:
                raise ValueError(f"Precomputed q4_plan contains unknown op(s): {unknown_plan_ops[:5]}")
            q4_plan_use = dict(q4_plan)
        unprofiled_fp8_ops: list[str] = []
        if fp8_scales:
            default_tier = PrecisionTier.W4_LUT if precision == "q4" else PrecisionTier.Q8_CHANNEL
            op_tiers = {
                f"l{l_idx}_{suffix}": (
                    q4_plan_use[f"l{l_idx}_{suffix}"][0] if f"l{l_idx}_{suffix}" in q4_plan_use else default_tier
                )
                for l_idx in range(cfg.enc_layers)
                for suffix in COHERE_ENCODER_MIL_LINEAR_SUFFIXES
            }
            resolved_fp8 = resolve_encoder_op_fp8_scales(
                cfg,
                fp8_scales,
                layer_start=0,
                layer_end=cfg.enc_layers,
                require_complete=True,
                include_unprofiled=True,
            )
            mac_audit = validate_encoder_op_precision_tiers(op_tiers, resolved_fp8, precision=precision)
            unprofiled_fp8_ops = list(mac_audit["unprofiled_fp8_ops"])

        override_linear_ops: Mapping[str, np.ndarray] | None = None
        override_biases: dict[str, np.ndarray] | None = None
        gptq_report: dict[str, object] | None = None
        if gptq_w4:
            assert loaded_calib_audio is not None and clean_calib_audio is not None
            jlens_chan_w: np.ndarray | None = None
            jlens_report: dict[str, object] | None = None
            if gptq_jlens:
                t_jl = time.time()
                jlens_chan_w, jlens_report = fit_cohere_encoder_jlens_sensitivity(
                    model_dir,
                    clean_calib_audio,
                    delta_weights=reconciled_deltas if reconciled_deltas else None,
                    seed=gptq_calib_seed,
                )
                print(
                    f"[cohere_coreml] Fitted decoder JacobianLens ({jlens_report['n_utterances']} utts, "
                    f"{jlens_report['n_positions']} pos, L0_eff_rank={jlens_report['dec_l0_effective_rank']}, "
                    f"enc_w=[{jlens_report['enc_channel_weight_min']}, {jlens_report['enc_channel_weight_max']}]) "
                    f"in {time.time() - t_jl:.2f}s",
                    flush=True,
                )
            del clean_calib_audio

            print(
                f"[cohere_coreml] Extracting Cohere calibration hidden states from {len(loaded_calib_audio)} clip(s) "
                f"(base={raw_calib_count}, multi_condition={gptq_multi_condition}, "
                f"max_frames={gptq_max_frames_per_clip}, damp_rel={gptq_damp_rel:g}, oas={gptq_oas_shrink})...",
                flush=True,
            )
            calib_h0, chunk_weights = extract_cohere_calibration_chunks(
                weights,
                cfg,
                loaded_calib_audio,
                max_frames_per_clip=gptq_max_frames_per_clip,
                clip_weights=calib_clip_weights,
            )
            del loaded_calib_audio
            gptq_common_kw: dict[str, object] = {
                "initial_hidden_states": calib_h0,
                "damp_rel": gptq_damp_rel,
                "block_cols": gptq_block_cols,
                "actorder": gptq_actorder,
                "moment_mode": gptq_moment_mode,
                "bias_correction": gptq_bias_correction,
                "compute_rtn_baseline": gptq_compute_rtn_baseline,
                "clip_weights": chunk_weights,
                "oas_shrink": gptq_oas_shrink,
                "jlens_weighting": gptq_jlens,
                "residual_channel_weights": jlens_chan_w,
                "split_qkv_fisher": gptq_split_qkv_fisher,
                "wk_obc": gptq_wk_obc,
                "wk_use_col_weights": gptq_wk_use_col_weights,
                "gptaq_alpha": gptq_gptaq_alpha,
                "progress": True,
            }

            def _attach_gptq_meta(rep: dict[str, object]) -> None:
                rep["raw_calib_clips"] = raw_calib_count
                rep["multi_condition"] = bool(gptq_multi_condition)
                if jlens_report is not None:
                    rep["jacobian_lens"] = jlens_report

            override_linear_ops, override_biases, gptq_report = run_sequential_cohere_gptq_w4(
                weights, cfg, q4_plan=q4_plan_use, fp8_scales=fp8_scales, **gptq_common_kw
            )
            _attach_gptq_meta(gptq_report)
            calib_pw2_fp8 = gptq_report.get("pw2_fp8_scales")
            calib_pw2_w4_err = gptq_report.get("pw2_w4_rel_act_errors")
            if isinstance(calib_pw2_fp8, Mapping) and calib_pw2_fp8:
                eff_fp8 = {**fp8_scales, **{str(k): float(v) for k, v in calib_pw2_fp8.items()}}
                if q4_plan is None and isinstance(calib_pw2_w4_err, Mapping):
                    pw2_breach = any(
                        float(v) >= COHERE_Q8_MAX_SAFE_FP8_SCALE for v in calib_pw2_fp8.values()
                    ) or any(float(v) >= COHERE_W4_REL_ACT_ERR_THRESHOLD for v in calib_pw2_w4_err.values())
                    if pw2_breach:
                        rechecked_plan = build_encoder_q4_protection_plan(
                            cfg,
                            weights,
                            eff_fp8,
                            precision=precision,
                            layer_start=0,
                            layer_end=cfg.enc_layers,
                            w4_rel_act_errors={str(k): float(v) for k, v in calib_pw2_w4_err.items()},
                            require_complete_fp8=bool(fp8_scales),
                        )
                        prev_tiers = {op: t for op, (t, _) in q4_plan_use.items()}
                        next_tiers = {op: t for op, (t, _) in rechecked_plan.items()}
                        q4_plan_use = rechecked_plan
                        if next_tiers != prev_tiers:
                            override_linear_ops, override_biases, gptq_report = run_sequential_cohere_gptq_w4(
                                weights, cfg, q4_plan=q4_plan_use, fp8_scales=eff_fp8, **gptq_common_kw
                            )
                            _attach_gptq_meta(gptq_report)
                    else:
                        q4_plan_use = {
                            op: (
                                tier,
                                ",".join(tok for tok in reason.split(",") if tok != "fp8=unprofiled"),
                            )
                            for op, (tier, reason) in q4_plan_use.items()
                        }
                op_tiers_cal = {
                    f"l{l_idx}_{suffix}": (
                        q4_plan_use[f"l{l_idx}_{suffix}"][0]
                        if f"l{l_idx}_{suffix}" in q4_plan_use
                        else PrecisionTier.W4_LUT
                    )
                    for l_idx in range(cfg.enc_layers)
                    for suffix in COHERE_ENCODER_MIL_LINEAR_SUFFIXES
                }
                resolved_cal_fp8 = resolve_encoder_op_fp8_scales(
                    cfg,
                    eff_fp8,
                    layer_start=0,
                    layer_end=cfg.enc_layers,
                    require_complete=bool(fp8_scales),
                    allow_unprofiled_suffixes=frozenset(),
                    include_unprofiled=True,
                )
                cal_mac_audit = validate_encoder_op_precision_tiers(
                    op_tiers_cal, resolved_cal_fp8, precision=precision
                )
                unprofiled_fp8_ops = list(cal_mac_audit["unprofiled_fp8_ops"])
            del calib_h0
            gc.collect()
            rtn_str = (
                f" vs rtn={float(gptq_report['mean_mse_rtn']):.4e}, ratio={float(gptq_report['mse_ratio']):.3f}"
                if gptq_report["mean_mse_rtn"] is not None
                else ""
            )
            print(
                f"[cohere_coreml] GPTQ-W4 quantized {gptq_report['quantized_ops']} ops "
                f"(moment={gptq_report['moment_mode']}, oas={gptq_oas_shrink}, jlens={gptq_jlens}, "
                f"bias_corrected={gptq_report['bias_corrected_ops']}, actorder={gptq_report['actorder']}, "
                f"mean_mse={float(gptq_report['mean_mse_gptq']):.4e}{rtn_str})",
                flush=True,
            )

        n_fp16_ops = sum(1 for tier, _ in q4_plan_use.values() if tier is PrecisionTier.FP16)
        n_q8_ops = sum(1 for tier, _ in q4_plan_use.values() if tier is PrecisionTier.Q8_CHANNEL)
        cpu_head_schema, _ = cpu_head_schema_for_policy(policy)
        cpu_head_label = (
            "v3_hybrid Matrix4+ffn.down/lm_head Matrix8"
            if policy is DecoderQ4Policy.KEEP_FFN_DOWN_I8
            else ("v3 Matrix4+Matrix8" if policy is DecoderQ4Policy.ALL else "v2 Matrix8")
        )
        print(
            f"[cohere_coreml] cpu_head.safetensors ({cpu_head_label}): {cpu_head_bytes / (1024 * 1024):.1f} MiB | "
            f"fp8_scales={len(fp8_scales)} | res_scale={cohere_ane_residual_scale(cfg)} | "
            f"protected ops: FP16={n_fp16_ops}, Q8={n_q8_ops}",
            flush=True,
        )

        report: dict[str, object] = {
            "model_type": "cohere_asr_v2",
            "cpu_head_schema": cpu_head_schema,
            "decoder_q4": policy is not DecoderQ4Policy.NONE,
            "decoder_q4_policy": policy.value,
            "multifunction": bool(multifunction),
            "cpu_head_bytes": cpu_head_bytes,
            "cpu_head_reconciliation": reconcile_report,
            "ane_residual_scale": cohere_ane_residual_scale(cfg),
            "swiglu_down_gauge": float(SWIGLU_DOWN_GAUGE),
            "pw2_down_gauge": float(PW2_DOWN_GAUGE),
            "fp8_scales_loaded": len(fp8_scales),
            "unprofiled_fp8_ops": unprofiled_fp8_ops,
            "q4_protected_ops": {op: f"{tier.value}:{reason}" for op, (tier, reason) in q4_plan_use.items()},
            "control_token_vitality": vitality,
            "enc_layers": cfg.enc_layers,
            "stages": len(stage_ranges),
            "precision": precision,
            "buckets": {},
        }
        if gptq_report is not None:
            report["gptq_w4"] = gptq_report
        stage_bytes_by_bucket: dict[int, list[int]] = {t_cap: [] for t_cap in buckets}
        if multifunction:
            import coremltools as ct

            sorted_buckets = tuple(sorted(buckets))
            stage_meta: list[tuple[str, int, int, float, Path]] = []
            with ExitStack() as tmp_stack:
                for s_idx, (l_lo, l_hi) in enumerate(stage_ranges):
                    t0 = time.time()
                    is_last = s_idx + 1 == len(stage_ranges)
                    stage_stem = "encoder" if len(stage_ranges) == 1 else f"encoder_s{s_idx}"
                    stage_fp16_ops = {
                        op
                        for op, (tier, _) in q4_plan_use.items()
                        if tier is PrecisionTier.FP16 and l_lo <= int(op.split("_", 1)[0][1:]) < l_hi
                    }
                    stage_q8_ops = {
                        op
                        for op, (tier, _) in q4_plan_use.items()
                        if tier is PrecisionTier.Q8_CHANNEL and l_lo <= int(op.split("_", 1)[0][1:]) < l_hi
                    }
                    stage_pre_pal_ops = (
                        {op for op in override_linear_ops if l_lo <= int(op.split("_", 1)[0][1:]) < l_hi}
                        if override_linear_ops is not None
                        else None
                    )
                    tmp_s = tmp_stack.enter_context(tempfile.TemporaryDirectory(prefix=f"cohere_{stage_stem}_mf_"))
                    desc = ct.utils.MultiFunctionDescriptor()
                    cached_luts: dict[str, tuple[np.ndarray, np.ndarray]] | None = None
                    for b_idx, t_cap in enumerate(sorted_buckets):
                        print(
                            f"[cohere_coreml] Building shared-weight {stage_stem}:t{t_cap} L{l_lo}..L{l_hi - 1}...",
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
                            override_linear_ops=override_linear_ops,
                            override_biases=override_biases,
                        )
                        compressed = compress_cohere_encoder(
                            fp16_model,
                            cfg,
                            precision,
                            layer_start=l_lo,
                            layer_end=l_hi,
                            q8_protected_ops=stage_q8_ops,
                            fp16_protected_ops=stage_fp16_ops,
                            pre_palettized_ops=stage_pre_pal_ops,
                            cached_q4_luts=cached_luts,
                        )
                        if b_idx == 0 and precision == "q4":
                            cached_luts = extract_compressed_q4_luts(compressed)
                        sub_pkg = Path(tmp_s) / f"{stage_stem}_t{t_cap}.mlpackage"
                        compressed.save(str(sub_pkg))
                        desc.add_function(str(sub_pkg), src_function_name="main", target_function_name=f"t{t_cap}")
                        del fp16_model, compressed
                        gc.collect()
                    del cached_luts
                    desc.default_function_name = f"t{sorted_buckets[-1]}"
                    merged_pkg = Path(tmp_s) / f"{stage_stem}.mlpackage"
                    ct.utils.save_multifunction(desc, str(merged_pkg))
                    dst_mlmodelc = out_dir / f"{stage_stem}.mlmodelc"
                    if dst_mlmodelc.exists():
                        shutil.rmtree(dst_mlmodelc)
                    stage_meta.append((stage_stem, l_lo, l_hi, t0, merged_pkg))

                def _compile_pkg(pkg_p: Path) -> float:
                    tc = time.time()
                    subprocess.run(
                        ["xcrun", "coremlcompiler", "compile", str(pkg_p), str(out_dir)],
                        check=True,
                        capture_output=True,
                        text=True,
                    )
                    return time.time() - tc

                max_workers = max(1, min(len(stage_meta), min((os.cpu_count() or 2) // 2, 3)))
                with ThreadPoolExecutor(max_workers=max_workers) as pool:
                    compile_times = list(pool.map(_compile_pkg, [m[4] for m in stage_meta]))

            plan_targets: list[tuple[Path, str | None]] = []
            plan_meta: list[tuple[str, int, int, int, float, float, int]] = []
            for (stage_stem, l_lo, l_hi, t0, _), compile_s in zip(stage_meta, compile_times, strict=True):
                dst_mlmodelc = out_dir / f"{stage_stem}.mlmodelc"
                size_b = sum(p.stat().st_size for p in dst_mlmodelc.rglob("*") if p.is_file())
                for t_cap in sorted_buckets:
                    plan_targets.append((dst_mlmodelc, f"t{t_cap}"))
                    plan_meta.append((stage_stem, l_lo, l_hi, t_cap, t0, compile_s, size_b))

            all_plans = inspect_compute_plans_batch(plan_targets)
            for (stage_stem, l_lo, l_hi, t_cap, t0, compile_s, size_b), plan_stats in zip(
                plan_meta, all_plans, strict=True
            ):
                fn_name = f"t{t_cap}"
                if not plan_stats["ane_ops"] or plan_stats["ane_ops"] != plan_stats["total_ops"]:
                    raise RuntimeError(
                        f"ANE offload gate FAILED on {stage_stem}:{fn_name}: "
                        f"cpu_ops={plan_stats['cpu_ops']}, gpu_ops={plan_stats['gpu_ops']}"
                    )
                stage_bytes_by_bucket[t_cap].append(size_b)
                plan_stats["layer_start"] = l_lo
                plan_stats["layer_end"] = l_hi
                plan_stats["compile_s"] = round(compile_s, 3)
                plan_stats["export_s"] = round(time.time() - t0, 3)
                plan_stats["size_bytes"] = size_b
                plan_stats["multifunction"] = True
                report["buckets"][f"{stage_stem}_{fn_name}"] = plan_stats
                print(
                    f"[cohere_coreml] {stage_stem}.mlmodelc[{fn_name}]: "
                    f"{plan_stats['ane_ops']}/{plan_stats['total_ops']} ANE ops, "
                    f"{size_b / (1024 * 1024):.1f} MiB shared, compiled in {compile_s:.2f}s",
                    flush=True,
                )
        else:
            job_meta: list[tuple[str, int, int, int, float, Path]] = []
            with ExitStack() as tmp_stack:
                for t_cap in buckets:
                    for s_idx, (l_lo, l_hi) in enumerate(stage_ranges):
                        t0 = time.time()
                        is_last = s_idx + 1 == len(stage_ranges)
                        stem = f"encoder_t{t_cap}" if len(stage_ranges) == 1 else f"encoder_s{s_idx}_t{t_cap}"
                        stage_fp16_ops = {
                            op
                            for op, (tier, _) in q4_plan_use.items()
                            if tier is PrecisionTier.FP16 and l_lo <= int(op.split("_", 1)[0][1:]) < l_hi
                        }
                        stage_q8_ops = {
                            op
                            for op, (tier, _) in q4_plan_use.items()
                            if tier is PrecisionTier.Q8_CHANNEL and l_lo <= int(op.split("_", 1)[0][1:]) < l_hi
                        }
                        stage_pre_pal_ops = (
                            {
                                op
                                for op in override_linear_ops
                                if l_lo <= int(op.split("_", 1)[0][1:]) < l_hi
                            }
                            if override_linear_ops is not None
                            else None
                        )
                        print(
                            f"[cohere_coreml] Building {stem} L{l_lo}..L{l_hi - 1} "
                            f"(T={t_cap}, FP16_ops={len(stage_fp16_ops)}, Q8_ops={len(stage_q8_ops)}, "
                            f"GPTQ_W4_ops={len(stage_pre_pal_ops) if stage_pre_pal_ops else 0})...",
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
                            override_linear_ops=override_linear_ops,
                            override_biases=override_biases,
                        )
                        print(
                            f"[cohere_coreml] Compressing {stem} (precision={precision}, T={t_cap})...",
                            flush=True,
                        )
                        compressed = compress_cohere_encoder(
                            fp16_model,
                            cfg,
                            precision,
                            layer_start=l_lo,
                            layer_end=l_hi,
                            q8_protected_ops=stage_q8_ops,
                            fp16_protected_ops=stage_fp16_ops,
                            pre_palettized_ops=stage_pre_pal_ops,
                        )
                        tmp_s = tmp_stack.enter_context(tempfile.TemporaryDirectory(prefix=f"cohere_{stem}_"))
                        pkg_path = Path(tmp_s) / f"{stem}.mlpackage"
                        compressed.save(str(pkg_path))
                        dst_mlmodelc = out_dir / f"{stem}.mlmodelc"
                        if dst_mlmodelc.exists():
                            shutil.rmtree(dst_mlmodelc)
                        del fp16_model, compressed
                        gc.collect()
                        job_meta.append((stem, l_lo, l_hi, t_cap, t0, pkg_path))

                def _compile_stage(pkg_p: Path) -> float:
                    tc = time.time()
                    subprocess.run(
                        ["xcrun", "coremlcompiler", "compile", str(pkg_p), str(out_dir)],
                        check=True,
                        capture_output=True,
                        text=True,
                    )
                    return time.time() - tc

                max_workers = max(1, min(len(job_meta), min((os.cpu_count() or 2) // 2, 3)))
                with ThreadPoolExecutor(max_workers=max_workers) as pool:
                    compile_times = list(pool.map(_compile_stage, [m[5] for m in job_meta]))

            for (stem, l_lo, l_hi, t_cap, t0, _), compile_s in zip(job_meta, compile_times, strict=True):
                dst_mlmodelc = out_dir / f"{stem}.mlmodelc"
                plan_stats = inspect_compute_plan(dst_mlmodelc)
                if not plan_stats["ane_ops"] or plan_stats["ane_ops"] != plan_stats["total_ops"]:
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
                    f"[cohere_coreml] {stem}.mlmodelc: {plan_stats['ane_ops']}/{plan_stats['total_ops']} "
                    f"ANE ops, {size_b / (1024 * 1024):.1f} MiB, compiled in {compile_s:.2f}s",
                    flush=True,
                )
    finally:
        weights.close()

    report["jetsam_budget"] = validate_bundle_jetsam_budget(
        cfg, precision=precision, cpu_head_bytes=cpu_head_bytes, stage_bytes_by_bucket=stage_bytes_by_bucket
    )
    (out_dir / "plan_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_cohere_bundle_manifest(out_dir, precision=precision)
    if verify_manifest_sha256:
        verify_cohere_bundle_manifest(out_dir, expected_precision=precision)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Plan or export Cohere Transcribe 2.0 CoreML ANE bundles")
    ap.add_argument("--variant", choices=("2b",), default="2b")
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
    ap.add_argument(
        "--multifunction",
        action="store_true",
        help=(
            "Merge multiple --buckets (e.g. '32,112') into shared-weight MultiFunction "
            ".mlmodelc files (macOS 15+/iOS 18+, 1x disk size)"
        ),
    )
    ap.add_argument(
        "--decoder-q4",
        action="store_true",
        help="Quantize decoder layer projections to block-64 Q4 (Matrix4, -39%% cpu_head size), keeping lm_head Q8",
    )
    ap.add_argument(
        "--decoder-q4-policy",
        choices=("none", "all", "keep_ffn_down_i8"),
        default=None,
        help="Decoder quantization policy: none (v2 I8), all (v3 Q4), or keep_ffn_down_i8 (v3_hybrid Q4 + ffn.down I8)",
    )
    ap.add_argument(
        "--gptq-w4",
        action="store_true",
        help="Opt-in Sigma_X-GPTQ W4 quantization for W4_LUT body ops using activation Hessian calibration",
    )
    ap.add_argument(
        "--calib-dir",
        type=Path,
        default=None,
        help="Directory or manifest.json of WAV calibration clips (required with --gptq-w4 unless --calib-clips)",
    )
    ap.add_argument(
        "--calib-clips",
        type=Path,
        nargs="+",
        default=None,
        help="Explicit WAV calibration clip path(s) for --gptq-w4",
    )
    ap.add_argument(
        "--gptq-damp-rel",
        type=float,
        default=1e-2,
        help="Relative diagonal damping for Cholesky Hessian inversion in --gptq-w4",
    )
    ap.add_argument(
        "--gptq-block-cols",
        type=int,
        default=64,
        help="Column block size for --gptq-w4 Cholesky error compensation",
    )
    ap.add_argument(
        "--no-gptq-oas-shrink",
        action="store_true",
        help="Disable Centered-OAS covariance shrinkage in --gptq-w4",
    )
    ap.add_argument(
        "--no-gptq-jlens",
        action="store_true",
        help="Disable J-Lens Fisher row/frame weighting in --gptq-w4",
    )
    ap.add_argument(
        "--gptq-wk-obc",
        action="store_true",
        help="Run full OBC Cholesky compensation on K projection in split QKV --gptq-w4",
    )
    ap.add_argument(
        "--gptq-wk-use-col-weights",
        action="store_true",
        help="Weight K-projection LUT clustering by Hessian diagonal in split QKV --gptq-w4",
    )
    ap.add_argument(
        "--no-gptq-split-qkv",
        action="store_true",
        help="Use unified QKV input moment instead of split Softmax-Fisher (H_Q, H_K, H_V) in --gptq-w4",
    )
    ap.add_argument(
        "--gptq-gptaq-alpha",
        type=float,
        default=0.15,
        help="Teacher-student GPTAQ residual error cancellation gain in [0, 1] for --gptq-w4",
    )
    ap.add_argument(
        "--gptq-max-frames-per-clip",
        type=int,
        default=112,
        help="Max encoder frames per calibration chunk (matches ANE bucket cap, bounds RAM)",
    )
    ap.add_argument(
        "--no-gptq-actorder",
        action="store_true",
        help="Disable descending-Hessian-diagonal column ordering (actorder) in --gptq-w4",
    )
    ap.add_argument(
        "--gptq-moment",
        choices=("uncentered", "centered"),
        default="uncentered",
        help="Activation second-moment matrix for --gptq-w4 (default: uncentered S=E[x x^T])",
    )
    ap.add_argument(
        "--gptq-bias-correction",
        action="store_true",
        help="Apply LS bias correction b_hat = b + (W - W_q) @ mu (required for --gptq-moment centered)",
    )
    ap.add_argument(
        "--gptq-skip-rtn-diag",
        action="store_true",
        help="Skip diagnostic RTN k-means baseline pass during --gptq-w4 to speed up export",
    )
    ap.add_argument(
        "--no-gptq-multi-condition",
        action="store_true",
        help="Disable multi-condition room/cafe/reverb/low-SNR acoustic augmentation on --gptq-w4 calibration clips",
    )
    ap.add_argument(
        "--allow-missing-fp8-scales",
        action="store_true",
        help="Explicitly allow exporting without fp8_scales.safetensors (skips fp8 MAC law checks).",
    )
    args = ap.parse_args()
    cfg = CohereConfig.cohere_2b()
    if args.print_plan:
        payload = {
            "variant": args.variant,
            "stages": [
                {"name": f"encoder_s{i}", "layer_start": lo, "layer_end": hi, "outputs": ["enc_final"]}
                for i, (lo, hi) in enumerate(plan_runtime_ane_stages(cfg))
            ],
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
    if args.gptq_w4:
        if args.precision != "q4":
            ap.error("--gptq-w4 requires --precision q4")
        if args.calib_dir is None and not args.calib_clips:
            ap.error("--gptq-w4 requires --calib-dir or --calib-clips")
    out_dir = args.out or (args.model / f"coreml_{args.precision}")
    bucket_tuple = tuple(int(x.strip()) for x in args.buckets.split(",") if x.strip())
    export_cohere_bundle(
        args.model,
        out_dir,
        precision=args.precision,
        buckets=bucket_tuple,
        gptq_w4=args.gptq_w4,
        calib_dir=args.calib_dir,
        calib_clips=args.calib_clips,
        gptq_damp_rel=args.gptq_damp_rel,
        gptq_block_cols=args.gptq_block_cols,
        gptq_max_frames_per_clip=args.gptq_max_frames_per_clip,
        gptq_actorder=not args.no_gptq_actorder,
        gptq_moment_mode=GptqMomentMode(args.gptq_moment),
        gptq_bias_correction=args.gptq_bias_correction,
        gptq_compute_rtn_baseline=not args.gptq_skip_rtn_diag,
        gptq_multi_condition=not args.no_gptq_multi_condition,
        gptq_oas_shrink=not args.no_gptq_oas_shrink,
        gptq_jlens=not args.no_gptq_jlens,
        gptq_split_qkv_fisher=not args.no_gptq_split_qkv,
        gptq_wk_obc=args.gptq_wk_obc,
        gptq_wk_use_col_weights=args.gptq_wk_use_col_weights,
        gptq_gptaq_alpha=args.gptq_gptaq_alpha,
        decoder_q4=args.decoder_q4,
        decoder_q4_policy=args.decoder_q4_policy,
        multifunction=args.multifunction,
        allow_missing_fp8_scales=args.allow_missing_fp8_scales,
    )


if __name__ == "__main__":
    main()
