#!/usr/bin/env -S uv run --python 3.12 --script
# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["coremltools>=9.0", "numpy>=2.0", "safetensors>=0.4", "scipy>=1.13"]
# ///
"""Export `CohereLabs/cohere-transcribe-2.0` (`2.0B` / `2.0-nano`) encoder stages to CoreML ANE.

Splits the 48-layer encoder at `wb_layer` (`encoder_s0`: L0..L23 emitting `(h_ctc, h_wb)` for the FP16/Q8
Layer-8 CTC and Layer-24 dilated word-boundary heads; `encoder_s1`: L24..L47 emitting `enc_final` for
`encoder_bridge`). General body matrices (`L1..L45`) are W4 group-32 LUT palettized (`Sigma_X`-GPTQ),
while boundary layers (`L0, L46, L47`), `RMSNorm` scales, depthwise convs, and heads remain in Q8/FP16.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

_REPO_PYTHON = Path(__file__).resolve().parents[1] / "python"
if str(_REPO_PYTHON) not in sys.path:
    sys.path.insert(0, str(_REPO_PYTHON))

from ane_weights.cohere.model import fold_depthwise_bn  # noqa: E402
from ane_weights.cohere.spec import (  # noqa: E402
    CohereConfig,
    PrecisionTier,
    ane_rmsnorm_exponent_gauge,
    classify_tensor_role,
    estimate_bundle_footprint_bytes,
)

BUCKETS: tuple[int, ...] = (32, 64, 112)


def rope_cos_sin_tables(t_max: int, head_dim: int, theta: float = 10000.0) -> tuple[np.ndarray, np.ndarray]:
    """Precomputed `[1, 1, half_dim, t_max]` FP16 RoPE `(cos, sin)` tables for 4D ANE `[B, H, D, T]` layout."""
    if head_dim % 2 != 0:
        raise ValueError(f"head_dim must be even, got {head_dim}")
    half = head_dim // 2
    inv_freq = theta ** (-np.arange(0, head_dim, 2, dtype=np.float64) / float(head_dim))
    positions = np.arange(t_max, dtype=np.float64)
    angles = inv_freq[:, None] * positions[None, :]  # [half, t_max]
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


def build_stage_mil_program(
    weights: dict[str, np.ndarray],
    cfg: CohereConfig,
    *,
    layer_start: int,
    layer_end: int,
    t_frames: int,
    include_final_norm: bool,
) -> object:
    """Builds a CoreML MIL FP16 program for `layers[layer_start:layer_end]` in 4D `[1, C, 1, T]` ANE layout."""
    import coremltools as ct
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types

    _, lifted_eps = ane_rmsnorm_exponent_gauge(cfg.rms_norm_eps, cfg.residual_stream_scale)
    eps_f16 = np.float16(max(lifted_eps, 9.54e-7))
    inv_sqrt_d = np.float16(1.0 / math.sqrt(cfg.enc_head_dim))
    ff_scale = np.float16(cfg.ffn_residual_scale)
    cos_tbl, sin_tbl = rope_cos_sin_tables(t_frames, cfg.enc_head_dim, cfg.rope_theta)
    half_d = cfg.enc_head_dim // 2

    def mil_rmsnorm(x, gamma_1d: np.ndarray, prefix: str):
        x2 = mb.mul(x=x, y=x, name=f"{prefix}_x2")
        ms = mb.reduce_mean(x=x2, axes=[1], keep_dims=True, name=f"{prefix}_ms")
        ms_eps = mb.add(x=ms, y=eps_f16, name=f"{prefix}_eps")
        inv = mb.rsqrt(x=ms_eps, name=f"{prefix}_rsqrt")
        g = gamma_1d.astype(np.float16).reshape(1, -1, 1, 1)
        normed = mb.mul(x=x, y=inv, name=f"{prefix}_norm")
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

    @mb.program(
        input_specs=[
            mb.TensorSpec(shape=(1, cfg.enc_hidden, 1, t_frames), dtype=types.fp16),
            mb.TensorSpec(shape=(1, 1, 1, t_frames), dtype=types.fp16),
        ],
        opset_version=ct.target.iOS18,
    )
    def prog(x, valid_mask):
        h = x
        taps: dict[int, object] = {}
        for l_idx in range(layer_start, layer_end):
            p = f"encoder.layers.{l_idx}."
            # 1. Macaron SwiGLU FFN 1
            n1 = mil_rmsnorm(h, weights[p + "norm_feed_forward1.weight"], f"l{l_idx}_n1")
            g1 = mb.conv(
                x=n1,
                weight=weights[p + "feed_forward1.gate_proj.weight"].astype(np.float16)[:, :, None, None],
                bias=weights[p + "feed_forward1.gate_proj.bias"].astype(np.float16),
                name=f"l{l_idx}_ff1_gate",
            )
            u1 = mb.conv(
                x=n1,
                weight=weights[p + "feed_forward1.up_proj.weight"].astype(np.float16)[:, :, None, None],
                bias=weights[p + "feed_forward1.up_proj.bias"].astype(np.float16),
                name=f"l{l_idx}_ff1_up",
            )
            d1 = mb.conv(
                x=mb.mul(x=mb.silu(x=g1), y=u1),
                weight=(weights[p + "feed_forward1.down_proj.weight"] * float(ff_scale)).astype(np.float16)[
                    :, :, None, None
                ],
                bias=(weights[p + "feed_forward1.down_proj.bias"] * float(ff_scale)).astype(np.float16),
                name=f"l{l_idx}_ff1_down",
            )
            h = mb.add(x=h, y=d1, name=f"l{l_idx}_res1")

            # 2. QK-RMSNorm + 1D RoPE Multi-Head Self-Attention
            na = mil_rmsnorm(h, weights[p + "norm_self_att.weight"], f"l{l_idx}_na")
            q = mb.conv(
                x=na,
                weight=weights[p + "self_attn.linear_q.weight"].astype(np.float16)[:, :, None, None],
                name=f"l{l_idx}_q",
            )
            k = mb.conv(
                x=na,
                weight=weights[p + "self_attn.linear_k.weight"].astype(np.float16)[:, :, None, None],
                name=f"l{l_idx}_k",
            )
            v = mb.conv(
                x=na,
                weight=weights[p + "self_attn.linear_v.weight"].astype(np.float16)[:, :, None, None],
                name=f"l{l_idx}_v",
            )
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
            scores = mb.matmul(x=qt, y=kh, name=f"l{l_idx}_scores")
            probs = mb.softmax(x=scores, axis=-1, name=f"l{l_idx}_probs")
            ctx = mb.matmul(x=vh, y=mb.transpose(x=probs, perm=[0, 1, 3, 2]), name=f"l{l_idx}_ctx")
            ctx_flat = mb.reshape(x=ctx, shape=[1, cfg.enc_hidden, 1, t_frames])
            ao = mb.conv(
                x=ctx_flat,
                weight=weights[p + "self_attn.linear_out.weight"].astype(np.float16)[:, :, None, None],
                bias=weights[p + "self_attn.linear_out.bias"].astype(np.float16),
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
                weight=weights[p + "conv.pointwise_conv2.weight"].astype(np.float16)[:, :, :, None],
                bias=weights[p + "conv.pointwise_conv2.bias"].astype(np.float16),
                name=f"l{l_idx}_pw2",
            )
            h = mb.add(x=h, y=pw2, name=f"l{l_idx}_res3")

            # 4. Macaron SwiGLU FFN 2
            n2 = mil_rmsnorm(h, weights[p + "norm_feed_forward2.weight"], f"l{l_idx}_n2")
            g2 = mb.conv(
                x=n2,
                weight=weights[p + "feed_forward2.gate_proj.weight"].astype(np.float16)[:, :, None, None],
                bias=weights[p + "feed_forward2.gate_proj.bias"].astype(np.float16),
                name=f"l{l_idx}_ff2_gate",
            )
            u2 = mb.conv(
                x=n2,
                weight=weights[p + "feed_forward2.up_proj.weight"].astype(np.float16)[:, :, None, None],
                bias=weights[p + "feed_forward2.up_proj.bias"].astype(np.float16),
                name=f"l{l_idx}_ff2_up",
            )
            d2 = mb.conv(
                x=mb.mul(x=mb.silu(x=g2), y=u2),
                weight=(weights[p + "feed_forward2.down_proj.weight"] * float(ff_scale)).astype(np.float16)[
                    :, :, None, None
                ],
                bias=(weights[p + "feed_forward2.down_proj.bias"] * float(ff_scale)).astype(np.float16),
                name=f"l{l_idx}_ff2_down",
            )
            h = mb.add(x=h, y=d2, name=f"l{l_idx}_out")
            taps[l_idx + 1] = h

        if include_final_norm:
            h = mil_rmsnorm(h, weights["encoder.final_norm.weight"], "enc_final_norm")
        if cfg.ctc_layer in taps and not include_final_norm:
            return mb.identity(x=taps[cfg.ctc_layer], name="h_ctc"), mb.identity(x=h, name="h_wb")
        return mb.identity(x=h, name="enc_final")

    return ct.convert(
        prog,
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.iOS18,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Plan or export Cohere Transcribe 2.0 CoreML ANE bundles")
    ap.add_argument("--variant", choices=("2b", "nano"), default="2b")
    ap.add_argument("--print-plan", action="store_true", help="Print exact stage topology & memory budget JSON")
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


if __name__ == "__main__":
    main()
