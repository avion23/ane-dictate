"""CoreML MIL encoder builder, compression, LUT extraction, and fail-closed MIL audit for Cohere 2.0."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping

import numpy as np

from ane_weights.cohere.model import fold_depthwise_bn
from ane_weights.cohere.quant_pack import (
    checked_f16,
    exact_q1_lut_fn,
    exact_q2_lut_fn,
    exact_q3_lut_fn,
    exact_q4_lut_fn,
    expected_encoder_linear_ops,
    rope_cos_sin_tables,
)
from ane_weights.cohere.spec import (
    COHERE_ENCODER_MIL_LINEAR_SUFFIXES,
    PW2_DOWN_GAUGE,
    SWIGLU_DOWN_GAUGE,
    CohereConfig,
    ane_rmsnorm_exponent_gauge,
    cohere_ane_residual_scale,
    cohere_ane_rmsnorm_static_scale,
    cohere_uses_rmsnorm_peak_guard,
    qk_subnormal_lift_scale,
)


def reset_stale_palettize_pool() -> None:
    """Clears coremltools 9.x dead class-level `_compress_pool` before `palettize_weights` runs.

    CoreMLTools' `palettize_weights.__del__` closes its class-level `_compress_pool` without
    clearing the attribute, causing subsequent passes in the same process to fail with
    "Pool not running". Never clear a live pool afterwards because CoreMLTools registers an
    atexit callback calling `_compress_pool.terminate()`. Fails loudly if the private API shifts.
    """
    from multiprocessing import pool as _mp_pool

    import coremltools as ct
    from coremltools.optimize.coreml import _quantization_passes

    ct_ver = getattr(ct, "__version__", "")
    if not isinstance(ct_ver, str) or not ct_ver.startswith("9."):
        raise RuntimeError(
            "coremltools private palettize_weights._compress_pool workaround is only verified for "
            f"coremltools 9.x, got {ct_ver!r}; re-verify coremltools.optimize.coreml._quantization_passes"
        )
    pw_cls = getattr(_quantization_passes, "palettize_weights", None)
    if pw_cls is None or not hasattr(pw_cls, "_compress_pool"):
        raise RuntimeError(
            f"coremltools {ct_ver!r} missing expected private attribute "
            "coremltools.optimize.coreml._quantization_passes.palettize_weights._compress_pool"
        )
    stale_pool = pw_cls._compress_pool
    if stale_pool is None:
        return
    if not hasattr(stale_pool, "_state"):
        raise RuntimeError(
            f"coremltools {ct_ver!r} palettize_weights._compress_pool ({type(stale_pool).__name__}) "
            "missing expected private attribute '_state'"
        )
    if stale_pool._state != _mp_pool.RUN:
        stale_pool.terminate()
        stale_pool.join()
        pw_cls._compress_pool = None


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
    w4_row_scales: Mapping[str, np.ndarray] | None = None,
    fold_qnorm_scale: bool = False,
    use_rcp_guard: bool = False,
    static_rmsnorm: bool = False,
    use_split: bool = True,
    use_sdpa: bool = False,
    fuse_qk_norm_rope: bool = False,
    rope_rot_half: bool = False,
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
    cos_c = None
    sin_c = None
    cos_full_c = None
    sin_full_c = None
    neg1_c = None

    use_peak_guard = cohere_uses_rmsnorm_peak_guard(cfg)
    valid_ops = expected_encoder_linear_ops(cfg)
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
            w_src = expected_2d
            if w4_row_scales is not None and op_name in w4_row_scales:
                r64 = np.asarray(w4_row_scales[op_name], dtype=np.float64).reshape(-1)
                if r64.shape != (expected_2d.shape[0],) or not np.all(np.isfinite(r64)) or np.any(r64 <= 0.0):
                    raise ValueError(f"{op_name}: invalid w4_row_scales entry shape={r64.shape}")
                w_src = expected_2d.astype(np.float64) / r64[:, None]
            w_f16 = w_src.astype(np.float16)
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
            b_src: np.ndarray = cand
        else:
            b_src = expected_1d
        if w4_row_scales is not None and op_name in w4_row_scales:
            r64 = np.asarray(w4_row_scales[op_name], dtype=np.float64).reshape(-1)
            if r64.shape != expected_1d.shape or not np.all(np.isfinite(r64)) or np.any(r64 <= 0.0):
                raise ValueError(f"{op_name}: invalid w4_row_scales entry for bias shape={r64.shape}")
            b_f16 = checked_f16(b_src.astype(np.float64) / r64, f"{op_name}: bias/r_rel")
        else:
            b_f16 = b_src.astype(np.float16)
        if not np.all(np.isfinite(b_f16)):
            raise ValueError(f"{op_name}: FP16 bias overflowed to non-finite")
        return b_f16

    def mil_rmsnorm(
        x,
        gamma_1d: np.ndarray,
        prefix: str,
        *,
        guarded: bool = use_peak_guard,
        static_scale: float | None = None,
    ):
        if static_scale is not None:
            # Hybrid power-of-two static pre-scale (e.g. 2^-7 = 1/128 on sink layers L6..L47 + final_norm):
            # replaces 5 dynamic guard ops with 1 exact FP16 mul, 2.36x headroom above measured 13,878 peak,
            # and 2x lower L2 error vs exact FP32 than dynamic peak-guard.
            xs = mb.mul(x=x, y=np.float16(static_scale), name=f"{prefix}_scaled")
        elif guarded and not static_rmsnorm:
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
        inv = mb.rsqrt(x=ms, epsilon=eps_f16, name=f"{prefix}_rsqrt")
        g = checked_f16(gamma_1d, prefix).reshape(1, -1, 1, 1)
        normed = mb.mul(x=xs, y=inv, name=f"{prefix}_norm")
        return mb.mul(x=normed, y=g, name=f"{prefix}_out")

    def mil_head_rmsnorm(qh, gamma_hd: np.ndarray, prefix: str):
        q2 = mb.mul(x=qh, y=qh, name=f"{prefix}_q2")
        ms = mb.reduce_mean(x=q2, axes=[2], keep_dims=True, name=f"{prefix}_ms")
        inv = mb.rsqrt(x=ms, epsilon=eps_f16, name=f"{prefix}_rsqrt")
        g = checked_f16(gamma_hd, prefix).reshape(1, 1, cfg.enc_head_dim, 1)
        return mb.mul(x=mb.mul(x=qh, y=inv), y=g, name=f"{prefix}_out")

    def mil_rope(qh, prefix: str, *, n_heads: int = cfg.enc_heads):
        if use_split:
            q1, q2 = mb.split(x=qh, num_splits=2, axis=2, name=f"{prefix}_split")
        else:
            q1 = mb.slice_by_index(
                x=qh, begin=[0, 0, 0, 0], end=[1, n_heads, half_d, t_frames], name=f"{prefix}_1"
            )
            q2 = mb.slice_by_index(
                x=qh, begin=[0, 0, half_d, 0], end=[1, n_heads, cfg.enc_head_dim, t_frames], name=f"{prefix}_2"
            )
        if rope_rot_half:
            nonlocal cos_full_c, sin_full_c, neg1_c
            if cos_full_c is None:
                cos_full_c = mb.const(val=np.concatenate([cos_tbl, cos_tbl], axis=2), name="rope_cos_full")
                sin_full_c = mb.const(val=np.concatenate([sin_tbl, sin_tbl], axis=2), name="rope_sin_full")
                neg1_c = mb.const(val=np.float16(-1.0), name="rope_neg1")
            neg_q2 = mb.mul(x=q2, y=neg1_c, name=f"{prefix}_neg")
            rot = mb.concat(values=[neg_q2, q1], axis=2, name=f"{prefix}_rh")
            return mb.add(
                x=mb.mul(x=qh, y=cos_full_c, name=f"{prefix}_mc"),
                y=mb.mul(x=rot, y=sin_full_c, name=f"{prefix}_ms"),
                name=f"{prefix}_rot",
            )
        nonlocal cos_c, sin_c
        if cos_c is None:
            cos_c = mb.const(val=cos_tbl, name="rope_cos")
            sin_c = mb.const(val=sin_tbl, name="rope_sin")
        r1 = mb.sub(x=mb.mul(x=q1, y=cos_c), y=mb.mul(x=q2, y=sin_c), name=f"{prefix}_r1")
        r2 = mb.add(x=mb.mul(x=q2, y=cos_c), y=mb.mul(x=q1, y=sin_c), name=f"{prefix}_r2")
        return mb.concat(values=[r1, r2], axis=2, name=f"{prefix}_rot")

    def build_swiglu_block(h, l_idx: int, ff_tag: str, norm_tag: str, norm_key: str, ff_key: str, out_name: str):
        p = f"encoder.layers.{l_idx}."
        st_sc = cohere_ane_rmsnorm_static_scale(cfg, l_idx) if static_rmsnorm else None
        normed = mil_rmsnorm(h, weights[p + norm_key], f"l{l_idx}_{norm_tag}", static_scale=st_sc)
        gu_w = resolve_weight_4d(
            f"l{l_idx}_{ff_tag}_gu",
            np.concatenate(
                [weights[p + f"{ff_key}.gate_proj.weight"], weights[p + f"{ff_key}.up_proj.weight"]],
                axis=0,
            ),
        )
        gu_b = resolve_bias_1d(
            f"l{l_idx}_{ff_tag}_gu",
            np.concatenate(
                [weights[p + f"{ff_key}.gate_proj.bias"], weights[p + f"{ff_key}.up_proj.bias"]], axis=0
            ),
        )
        gu = mb.conv(x=normed, weight=gu_w, bias=gu_b, name=f"l{l_idx}_{ff_tag}_gu")
        if use_split:
            g, u = mb.split(x=gu, num_splits=2, axis=1, name=f"l{l_idx}_{ff_tag}_split")
        else:
            g = mb.slice_by_index(x=gu, begin=[0, 0, 0, 0], end=[1, cfg.enc_ffn, 1, t_frames])
            u = mb.slice_by_index(x=gu, begin=[0, cfg.enc_ffn, 0, 0], end=[1, 2 * cfg.enc_ffn, 1, t_frames])
        mid = mb.mul(
            x=mb.silu(x=g),
            y=mb.mul(x=u, y=inv_swiglu_gauge, name=f"l{l_idx}_{ff_tag}_u_gauge"),
            name=f"l{l_idx}_{ff_tag}_mid",
        )
        down = mb.conv(
            x=mid,
            weight=resolve_weight_4d(
                f"l{l_idx}_{ff_tag}_down", weights[p + f"{ff_key}.down_proj.weight"] * ff_down_weight_scale
            ),
            bias=resolve_bias_1d(f"l{l_idx}_{ff_tag}_down", weights[p + f"{ff_key}.down_proj.bias"] * ff_res_scale),
            name=f"l{l_idx}_{ff_tag}_down",
        )
        return mb.add(x=h, y=down, name=out_name)

    def build_body(x, attn_mask, valid_mask):
        h = x
        taps: dict[int, object] = {}
        for l_idx in range(layer_start, layer_end):
            p = f"encoder.layers.{l_idx}."
            # 1. Macaron SwiGLU FFN 1 (fused gate+up conv1x1)
            h = build_swiglu_block(
                h, l_idx, "ff1", "n1", "norm_feed_forward1.weight", "feed_forward1", f"l{l_idx}_res1"
            )

            # 2. QK-RMSNorm + 1D RoPE Multi-Head Self-Attention (fused QKV conv1x1 + exact <=16x Q/K subnormal lift)
            st_sc = cohere_ane_rmsnorm_static_scale(cfg, l_idx) if static_rmsnorm else None
            na = mil_rmsnorm(h, weights[p + "norm_self_att.weight"], f"l{l_idx}_na", static_scale=st_sc)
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
            q_norm_w = weights[p + "self_attn.q_norm.weight"]
            k_norm_w = weights[p + "self_attn.k_norm.weight"]
            if fold_qnorm_scale or fuse_qk_norm_rope:
                q_norm_w = (np.asarray(q_norm_w, dtype=np.float64) * float(inv_sqrt_d)).astype(np.float32)
            if fuse_qk_norm_rope:
                qk_merged, v = mb.split(
                    x=qkv, split_sizes=[2 * cfg.enc_hidden, cfg.enc_hidden], axis=1, name=f"l{l_idx}_qkv_split"
                )
                qk_r = mb.reshape(x=qk_merged, shape=[1, 2 * cfg.enc_heads, cfg.enc_head_dim, t_frames])
                gq_rep = np.broadcast_to(
                    q_norm_w.reshape(1, 1, cfg.enc_head_dim, 1), (1, cfg.enc_heads, cfg.enc_head_dim, 1)
                )
                gk_rep = np.broadcast_to(
                    np.asarray(k_norm_w, dtype=np.float32).reshape(1, 1, cfg.enc_head_dim, 1),
                    (1, cfg.enc_heads, cfg.enc_head_dim, 1),
                )
                g_qk = checked_f16(np.concatenate([gq_rep, gk_rep], axis=1), f"l{l_idx}_qkn")
                q2 = mb.mul(x=qk_r, y=qk_r, name=f"l{l_idx}_qkn_q2")
                ms = mb.reduce_mean(x=q2, axes=[2], keep_dims=True, name=f"l{l_idx}_qkn_ms")
                inv = mb.rsqrt(x=ms, epsilon=eps_f16, name=f"l{l_idx}_qkn_rsqrt")
                qk_normed = mb.mul(x=mb.mul(x=qk_r, y=inv), y=g_qk, name=f"l{l_idx}_qkn_out")
                qk_rot = mil_rope(qk_normed, f"l{l_idx}_qkr", n_heads=2 * cfg.enc_heads)
                qh, kh = mb.split(x=qk_rot, num_splits=2, axis=1, name=f"l{l_idx}_qkh_split")
            else:
                if use_split:
                    q, k, v = mb.split(x=qkv, num_splits=3, axis=1, name=f"l{l_idx}_qkv_split")
                else:
                    q = mb.slice_by_index(x=qkv, begin=[0, 0, 0, 0], end=[1, cfg.enc_hidden, 1, t_frames])
                    k = mb.slice_by_index(
                        x=qkv, begin=[0, cfg.enc_hidden, 0, 0], end=[1, 2 * cfg.enc_hidden, 1, t_frames]
                    )
                    v = mb.slice_by_index(
                        x=qkv, begin=[0, 2 * cfg.enc_hidden, 0, 0], end=[1, 3 * cfg.enc_hidden, 1, t_frames]
                    )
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
                        k_norm_w,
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
                qh_attn = qh if (fold_qnorm_scale or fuse_qk_norm_rope) else mb.mul(x=qh, y=inv_sqrt_d)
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
            nc = mil_rmsnorm(h, weights[p + "norm_conv.weight"], f"l{l_idx}_nc", static_scale=st_sc)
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
                weight=checked_f16(dw_w, "depthwise weight")[:, :, None, :],
                bias=checked_f16(dw_b, "depthwise bias"),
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
            h = build_swiglu_block(
                h, l_idx, "ff2", "n2", "norm_feed_forward2.weight", "feed_forward2", f"l{l_idx}_out"
            )
            taps[l_idx + 1] = h

        if include_final_norm:
            final_st_sc = cohere_ane_rmsnorm_static_scale(cfg, cfg.enc_layers) if static_rmsnorm else None
            h = mil_rmsnorm(
                h, weights["encoder.final_norm.weight"], "enc_final_norm", static_scale=final_st_sc
            )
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
            if (
                "cos_tbl" in lower
                or "sin_tbl" in lower
                or "rope_cos" in lower
                or "rope_sin" in lower
                or "rope_neg1" in lower
                or (lower.startswith("mul_") and "_y" in lower)
            ):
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
    """Extracts exact `(lut_mat [G, K], idx_mat [G, R*C])` pairs (K=8 for W3, K=16 for W4) for reuse across buckets."""
    luts: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for op in mlmodel._mil_program.functions["main"].operations:
        if op.op_type == "conv" and op.name:
            wp = op.inputs["weight"].op
            if wp is not None and wp.op_type == "constexpr_lut_to_dense":
                lut = wp.inputs["lut"].val
                idx = wp.inputs["indices"].val
                n_g = int(lut.shape[0])
                n_c = int(lut.size // n_g)
                luts[str(op.name)] = (
                    np.ascontiguousarray(lut.reshape(n_g, n_c)),
                    np.ascontiguousarray(idx.reshape(n_g, -1).astype(np.uint8)),
                )
    return luts


def make_replay_q4_lut_fn(op_name: str, lut_mat: np.ndarray, idx_mat: np.ndarray):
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


def inject_post_conv_row_scales(mlmodel, row_scales: Mapping[str, np.ndarray]):
    """Inserts post-conv FP16 `mul(y, r_rel)` after palettization so coremltools cannot re-fuse it into conv.

    Must re-serialize through `ct.convert(..., pass_pipeline=ct.PassPipeline.EMPTY)` because `MLModel.save()`
    otherwise writes the stale pre-mutation protobuf `_spec` and silently drops inserted MIL ops.
    """
    import coremltools as ct
    from coremltools.converters.mil import Builder as mb

    if not row_scales:
        return mlmodel
    block = mlmodel._mil_program.functions["main"]
    ops_by_name = {op.name: op for op in block.operations if op.name}
    expected_sc_names: list[str] = []
    for op_name, rs_raw in row_scales.items():
        if op_name not in ops_by_name or ops_by_name[op_name].op_type != "conv":
            raise ValueError(f"inject_post_conv_row_scales: missing conv op {op_name!r}")
        conv_op = ops_by_name[op_name]
        old_var = conv_op.outputs[0]
        consumers = list(old_var.child_ops)
        if not consumers:
            raise ValueError(f"inject_post_conv_row_scales: conv op {op_name!r} has zero consumers")
        out_c = int(old_var.shape[1])
        rs_f16 = checked_f16(np.asarray(rs_raw, dtype=np.float32).reshape(-1), f"{op_name}.row_scale")
        if rs_f16.shape != (out_c,) or np.any(rs_f16 <= np.float16(0.0)):
            raise ValueError(f"inject_post_conv_row_scales: invalid scale for {op_name!r} shape={rs_f16.shape}")
        rs_4d = rs_f16.reshape(1, out_c, 1, 1)
        sc_name = f"{op_name}_sc"
        with block:
            sc_var = mb.mul(x=old_var, y=rs_4d, name=sc_name, before_op=consumers[0])
            block.replace_uses_of_var_after_op(anchor_op=sc_var.op, old_var=old_var, new_var=sc_var)
        expected_sc_names.append(sc_name)

    rebuilt = ct.convert(
        mlmodel._mil_program,
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.iOS18,
        skip_model_load=True,
        pass_pipeline=ct.PassPipeline.EMPTY,
    )
    rebuilt_ops = {op.name: op.op_type for op in rebuilt._mil_program.functions["main"].operations if op.name}
    missing = [nm for nm in expected_sc_names if rebuilt_ops.get(nm) != "mul"]
    if missing:
        raise RuntimeError(f"inject_post_conv_row_scales: missing mul op(s) after PassPipeline.EMPTY: {missing[:5]}")
    return rebuilt


def inject_cached_w4_linear_weights(
    mlmodel,
    cached_w4_linear: Mapping[str, tuple[np.ndarray, np.ndarray]],
):
    """Replaces listed `conv` op weights with exact symmetric per-channel `int4` `constexpr_blockwise_shift_scale`.

    Re-serializes via `ct.convert(..., pass_pipeline=ct.PassPipeline.EMPTY)` so coremltools persists the mutated
    MIL program without re-quantizing or dropping inserted `constexpr_blockwise_shift_scale` ops.
    """
    import coremltools as ct
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types

    if not cached_w4_linear:
        return mlmodel
    block = mlmodel._mil_program.functions["main"]
    ops_by_name = {op.name: op for op in block.operations if op.name}
    expected_q_names: list[str] = []
    for op_name, (q_i8_raw, sc_f16_raw) in cached_w4_linear.items():
        if op_name not in ops_by_name or ops_by_name[op_name].op_type != "conv":
            raise ValueError(f"inject_cached_w4_linear_weights: missing conv op {op_name!r}")
        conv_op = ops_by_name[op_name]
        old_w_var = conv_op.weight
        if len(old_w_var.shape) != 4 or old_w_var.shape[2] != 1 or old_w_var.shape[3] != 1:
            raise ValueError(
                f"inject_cached_w4_linear_weights: expected 1x1 conv for {op_name!r}, got {old_w_var.shape}"
            )
        if len(old_w_var.child_ops) != 1 or old_w_var.child_ops[0] is not conv_op:
            raise ValueError(f"inject_cached_w4_linear_weights: weight var for {op_name!r} is shared")
        out_c, in_c = int(old_w_var.shape[0]), int(old_w_var.shape[1])
        q_i8 = np.asarray(q_i8_raw, dtype=np.int8).reshape(out_c, in_c)
        if int(np.min(q_i8)) < -7 or int(np.max(q_i8)) > 7:
            raise ValueError(
                f"inject_cached_w4_linear_weights: {op_name!r} codes out of [-7, +7]: "
                f"[{int(np.min(q_i8))}, {int(np.max(q_i8))}]"
            )
        sc_f16 = np.asarray(sc_f16_raw, dtype=np.float16).reshape(out_c)
        if not np.all(np.isfinite(sc_f16)) or np.any(sc_f16 < np.float16(0.0)):
            raise ValueError(f"inject_cached_w4_linear_weights: invalid scale_f16 for {op_name!r}")
        if np.any(sc_f16 == np.float16(0.0)) and np.any(q_i8[sc_f16 == np.float16(0.0)] != 0):
            raise ValueError(f"inject_cached_w4_linear_weights: non-zero int4 codes under zero scale for {op_name!r}")
        q_i4_4d = np.ascontiguousarray(q_i8.reshape(out_c, in_c, 1, 1).astype(types.np_int4_dtype))
        sc_4d = np.ascontiguousarray(sc_f16.reshape(out_c, 1, 1, 1).astype(np.float16))
        q_name = f"{op_name}_weight_0_quantized"
        with block:
            wq_var = mb.constexpr_blockwise_shift_scale(
                data=q_i4_4d,
                scale=sc_4d,
                before_op=conv_op,
                name=q_name,
            )
            block.replace_uses_of_var_after_op(anchor_op=wq_var.op, old_var=old_w_var, new_var=wq_var)
            if old_w_var.op is not None and not old_w_var.child_ops:
                block.remove_ops([old_w_var.op])
        expected_q_names.append(q_name)

    rebuilt = ct.convert(
        mlmodel._mil_program,
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.iOS18,
        skip_model_load=True,
        pass_pipeline=ct.PassPipeline.EMPTY,
    )
    rebuilt_ops = {op.name: op.op_type for op in rebuilt._mil_program.functions["main"].operations if op.name}
    missing = [nm for nm in expected_q_names if rebuilt_ops.get(nm) != "constexpr_blockwise_shift_scale"]
    if missing:
        raise RuntimeError(
            f"inject_cached_w4_linear_weights: missing constexpr_blockwise_shift_scale op(s): {missing[:5]}"
        )
    return rebuilt


def compress_cohere_encoder(
    mlmodel,
    cfg: CohereConfig,
    precision: str,
    *,
    layer_start: int = 0,
    layer_end: int | None = None,
    q8_protected_ops: set[str] | None = None,
    fp16_protected_ops: set[str] | None = None,
    w3_ops: set[str] | None = None,
    w2_ops: set[str] | None = None,
    w2_group_size: int = 32,
    w1_ops: set[str] | None = None,
    w1_group_size: int = 1,
    pre_palettized_ops: set[str] | None = None,
    cached_q4_luts: Mapping[str, tuple[np.ndarray, np.ndarray]] | None = None,
    w4_row_scales: Mapping[str, np.ndarray] | None = None,
    w4_linear_int4: bool = False,
    cached_w4_linear: Mapping[str, tuple[np.ndarray, np.ndarray]] | None = None,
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
    valid_all_linear_ops = expected_encoder_linear_ops(cfg)
    if w2_group_size not in (1, 2, 4, 8, 16, 32):
        raise ValueError(f"w2_group_size must be in (1, 2, 4, 8, 16, 32), got {w2_group_size}")
    if w1_group_size not in (1, 2, 4, 8, 16, 32):
        raise ValueError(f"w1_group_size must be in (1, 2, 4, 8, 16, 32), got {w1_group_size}")
    fp16_ops = set(fp16_protected_ops) if fp16_protected_ops is not None else set()
    q8_ops_raw = set(q8_protected_ops) if q8_protected_ops is not None else set()
    w3_op_set = set(w3_ops) if w3_ops is not None else set()
    w2_op_set = set(w2_ops) if w2_ops is not None else set()
    w1_op_set = set(w1_ops) if w1_ops is not None else set()
    pre_pal_ops = set(pre_palettized_ops) if pre_palettized_ops is not None else set()

    if precision == "q8":
        if pre_pal_ops or w4_row_scales or w4_linear_int4:
            raise ValueError("pre_palettized_ops/w4_row_scales/w4_linear_int4 are only valid when precision='q4'")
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
        if w4_linear_int4:
            if pre_pal_ops or w4_row_scales or w3_op_set or w2_op_set or w1_op_set:
                raise ValueError(
                    "w4_linear_int4 cannot be combined with pre_palettized_ops, w4_row_scales, or w1/w2/w3 LUT ops"
                )
            unknown_ops = sorted((fp16_ops | q8_ops_raw) - valid_all_linear_ops)
            if unknown_ops:
                raise ValueError(f"Protected ops contain unknown Cohere linear op(s): {unknown_ops[:5]}")
            cached_w4_stage = (
                {
                    op_name: cached_w4_linear[op_name]
                    for op_name in stage_linear_ops
                    if op_name in cached_w4_linear and op_name not in fp16_ops and op_name not in q8_ops
                }
                if cached_w4_linear
                else {}
            )
            int4_cfg = ct.optimize.coreml.OpLinearQuantizerConfig(
                mode="linear_symmetric",
                dtype="int4",
                granularity="per_channel",
                weight_threshold=2048,
            )
            q4_configs: dict[str, object] = {
                op_name: int4_cfg
                for op_name in stage_linear_ops
                if op_name not in fp16_ops and op_name not in q8_ops and op_name not in cached_w4_stage
            }
            compressed = (
                ct.optimize.coreml.linear_quantize_weights(
                    mlmodel,
                    config=ct.optimize.coreml.OptimizationConfig(global_config=None, op_name_configs=q4_configs),
                )
                if q4_configs
                else mlmodel
            )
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
                compressed = ct.optimize.coreml.linear_quantize_weights(
                    compressed,
                    config=ct.optimize.coreml.OptimizationConfig(global_config=None, op_name_configs=q8_promote),
                )
            if cached_w4_stage:
                compressed = inject_cached_w4_linear_weights(compressed, cached_w4_stage)
            audit_compressed_encoder_mil(compressed, cfg, layer_start=layer_start, layer_end=hi)
            return compressed
        if pre_pal_ops:
            collision = sorted(pre_pal_ops & (fp16_ops | q8_ops | dw_op_names))
            if collision:
                raise ValueError(
                    f"pre_palettized_ops collides with protected/dw ops: {collision[:5]}"
                )
        unknown_ops = sorted(
            (fp16_ops | q8_ops_raw | w3_op_set | w2_op_set | w1_op_set | pre_pal_ops) - valid_all_linear_ops
        )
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
        kmeans_w3_cfg = ct.optimize.coreml.OpPalettizerConfig(
            nbits=3,
            mode="kmeans",
            granularity="per_grouped_channel",
            group_size=32,
            enable_per_channel_scale=False,
            num_kmeans_workers=min(os.cpu_count() or 4, 8),
            weight_threshold=2048,
        )
        kmeans_w2_cfg = ct.optimize.coreml.OpPalettizerConfig(
            nbits=2,
            mode="kmeans",
            granularity="per_grouped_channel",
            group_size=w2_group_size,
            enable_per_channel_scale=False,
            num_kmeans_workers=min(os.cpu_count() or 4, 8),
            weight_threshold=2048,
        )
        custom_cfg = ct.optimize.coreml.OpPalettizerConfig(
            mode="custom",
            lut_function=exact_q4_lut_fn,
            granularity="per_grouped_channel",
            group_size=32,
            enable_per_channel_scale=False,
            weight_threshold=2048,
        )
        custom_w3_cfg = ct.optimize.coreml.OpPalettizerConfig(
            mode="custom",
            lut_function=exact_q3_lut_fn,
            granularity="per_grouped_channel",
            group_size=32,
            enable_per_channel_scale=False,
            weight_threshold=2048,
        )
        kmeans_w1_cfg = ct.optimize.coreml.OpPalettizerConfig(
            nbits=1,
            mode="kmeans",
            granularity="per_grouped_channel",
            group_size=w1_group_size,
            enable_per_channel_scale=False,
            num_kmeans_workers=min(os.cpu_count() or 4, 8),
            weight_threshold=2048,
        )
        custom_w2_cfg = ct.optimize.coreml.OpPalettizerConfig(
            mode="custom",
            lut_function=exact_q2_lut_fn,
            granularity="per_grouped_channel",
            group_size=w2_group_size,
            enable_per_channel_scale=False,
            weight_threshold=2048,
        )
        custom_w1_cfg = ct.optimize.coreml.OpPalettizerConfig(
            mode="custom",
            lut_function=exact_q1_lut_fn,
            granularity="per_grouped_channel",
            group_size=w1_group_size,
            enable_per_channel_scale=False,
            weight_threshold=2048,
        )
        kmeans_pt_cfg = ct.optimize.coreml.OpPalettizerConfig(
            nbits=4,
            mode="kmeans",
            granularity="per_tensor",
            enable_per_channel_scale=False,
            num_kmeans_workers=min(os.cpu_count() or 4, 8),
            weight_threshold=2048,
        )
        custom_pt_cfg = ct.optimize.coreml.OpPalettizerConfig(
            mode="custom",
            lut_function=exact_q4_lut_fn,
            granularity="per_tensor",
            enable_per_channel_scale=False,
            weight_threshold=2048,
        )
        custom_w3_pt_cfg = ct.optimize.coreml.OpPalettizerConfig(
            mode="custom",
            lut_function=exact_q3_lut_fn,
            granularity="per_tensor",
            enable_per_channel_scale=False,
            weight_threshold=2048,
        )
        kmeans_w3_pt_cfg = ct.optimize.coreml.OpPalettizerConfig(
            nbits=3,
            mode="kmeans",
            granularity="per_tensor",
            enable_per_channel_scale=False,
            num_kmeans_workers=min(os.cpu_count() or 4, 8),
            weight_threshold=2048,
        )
        kmeans_w2_pt_cfg = ct.optimize.coreml.OpPalettizerConfig(
            nbits=2,
            mode="kmeans",
            granularity="per_tensor",
            enable_per_channel_scale=False,
            num_kmeans_workers=min(os.cpu_count() or 4, 8),
            weight_threshold=2048,
        )
        custom_w2_pt_cfg = ct.optimize.coreml.OpPalettizerConfig(
            mode="custom",
            lut_function=exact_q2_lut_fn,
            granularity="per_tensor",
            enable_per_channel_scale=False,
            weight_threshold=2048,
        )
        stage_row_scales: dict[str, np.ndarray] = {}
        pal_configs: dict[str, object] = {}
        for op_name in stage_linear_ops:
            if op_name in fp16_ops or op_name in q8_ops:
                continue
            is_w1 = op_name in w1_op_set
            is_w2 = (not is_w1) and (op_name in w2_op_set)
            is_w3 = (not is_w1) and (not is_w2) and (op_name in w3_op_set)
            use_pt = w4_row_scales is not None and op_name in w4_row_scales
            if use_pt:
                stage_row_scales[op_name] = w4_row_scales[op_name]
            if cached_q4_luts is not None and op_name in cached_q4_luts:
                lm, im = cached_q4_luts[op_name]
                eff_gs = w1_group_size if is_w1 else (w2_group_size if is_w2 else 32)
                pal_configs[op_name] = ct.optimize.coreml.OpPalettizerConfig(
                    mode="custom",
                    lut_function=make_replay_q4_lut_fn(op_name, lm, im),
                    granularity="per_tensor" if use_pt else "per_grouped_channel",
                    group_size=eff_gs,
                    enable_per_channel_scale=False,
                    weight_threshold=2048,
                )
            elif use_pt:
                if is_w1:
                    raise ValueError(f"{op_name}: w4_row_scales (per_tensor) is unsupported for W1_LUT")
                if op_name in pre_pal_ops:
                    pal_configs[op_name] = custom_w2_pt_cfg if is_w2 else (custom_w3_pt_cfg if is_w3 else custom_pt_cfg)
                else:
                    pal_configs[op_name] = kmeans_w2_pt_cfg if is_w2 else (kmeans_w3_pt_cfg if is_w3 else kmeans_pt_cfg)
            elif op_name in pre_pal_ops:
                pal_configs[op_name] = (
                    custom_w1_cfg
                    if is_w1
                    else (custom_w2_cfg if is_w2 else (custom_w3_cfg if is_w3 else custom_cfg))
                )
            else:
                pal_configs[op_name] = (
                    kmeans_w1_cfg
                    if is_w1
                    else (kmeans_w2_cfg if is_w2 else (kmeans_w3_cfg if is_w3 else kmeans_cfg))
                )
        if pal_configs:
            pal_cfg = ct.optimize.coreml.OptimizationConfig(
                global_config=None,
                op_name_configs=pal_configs,
            )
            reset_stale_palettize_pool()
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
        if stage_row_scales:
            compressed = inject_post_conv_row_scales(compressed, stage_row_scales)
        return compressed

    raise ValueError(f"Unsupported precision {precision!r}")
