"""Pure-NumPy exact reverse-mode VJP KL-gradient sensitivity scorer for Cohere Transcribe 2.0 encoder ops.

Computes the first-order Taylor estimate of KL divergence increase when downgrading each candidate encoder
linear op from W4 (16-centroid group-32 LUT) to W3 (8-centroid group-32 LUT):

    kl_gain[op] = -sum(grad_W[op] * (W4[op] - W3[op])) / total_tokens
    kl_per_mb[op] = kl_gain[op] / (op.numel / 8e6)

Zero `torch` or `coremltools` dependencies; runs directly on Apple Accelerate BLAS via `CohereReferenceModel`.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ane_weights.cohere.model import fold_depthwise_bn
from ane_weights.cohere.reference import (
    _DECODER_PREFIX,
    _ENC_LAYER_PREFIX,
    CohereReferenceModel,
    _apply_rope_1d_typed,
    _cohere_mel_spectrogram,
    _rmsnorm_with_inv,
    _sigmoid_f64,
    _softmax_last_f64,
    apply_rope_1d_vjp,
    rmsnorm_vjp,
    silu_f64,
)
from ane_weights.cohere.spec import (
    COHERE_ENCODER_MIL_LINEAR_SUFFIXES,
    CohereConfig,
    PrecisionTier,
    PromptSpec,
    TranscriptMode,
)
from ane_weights.gptq import batched_greedy_d2_kmeans_1d_fp16, quantize_groups_to_sorted_lut


def _log_softmax_f64(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    xm = x - np.max(x, axis=-1, keepdims=True)
    return xm - np.log(np.sum(np.exp(xm), axis=-1, keepdims=True))


def _dsilu_f64(x: np.ndarray) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    sig = _sigmoid_f64(x64)
    return sig * (1.0 + x64 * (1.0 - sig))


def fast_rtn_lut_quant(w: np.ndarray, *, group_rows: int = 32, n_centroids: int = 8) -> np.ndarray:
    """Fast vectorized per-group Lloyd-Max FP16 LUT quantizer using branchless binary search."""
    w2d = np.asarray(w, dtype=np.float32).reshape(w.shape[0], -1)
    out_c, in_c = w2d.shape
    if (out_c % group_rows) != 0:
        raise ValueError(f"out_c={out_c} must be divisible by group_rows={group_rows}")
    n_groups = out_c // group_rows
    w3d = w2d.reshape(n_groups, group_rows, in_c)
    c_mat = batched_greedy_d2_kmeans_1d_fp16(
        w3d, np.ones(in_c, dtype=np.float64), n_centroids=n_centroids, n_iter=16
    )
    q = quantize_groups_to_sorted_lut(w2d, c_mat.astype(np.float32), group_rows)
    return q.astype(np.float32)


@dataclass
class _EncoderLayerCache:
    h_in: np.ndarray
    n1: np.ndarray
    ff1_g: np.ndarray
    ff1_u: np.ndarray
    ff1_sg: np.ndarray
    h_after_ff1: np.ndarray
    na: np.ndarray
    q_raw: np.ndarray
    k_raw: np.ndarray
    v: np.ndarray
    q_n: np.ndarray
    k_n: np.ndarray
    probs: np.ndarray
    ctx: np.ndarray
    h_after_att: np.ndarray
    nc: np.ndarray
    pw1_a: np.ndarray
    pw1_b: np.ndarray
    sig_b: np.ndarray
    glu: np.ndarray
    dw_w: np.ndarray
    dw_b: np.ndarray
    dw_out: np.ndarray
    z_act: np.ndarray
    h_after_conv: np.ndarray
    n2: np.ndarray
    ff2_g: np.ndarray
    ff2_u: np.ndarray
    ff2_sg: np.ndarray


def _load_layer_mats(ref: CohereReferenceModel, l_idx: int) -> dict[str, np.ndarray]:
    lp = f"{_ENC_LAYER_PREFIX}{l_idx}."
    dw_b_raw = (
        ref.get_weight(lp + "conv.depthwise_conv.bias")
        if ref._has_weight(lp + "conv.depthwise_conv.bias")
        else None
    )
    dw_w, dw_b = fold_depthwise_bn(
        ref.get_weight(lp + "conv.depthwise_conv.weight"),
        dw_b_raw,
        ref.get_weight(lp + "conv.batch_norm.weight"),
        ref.get_weight(lp + "conv.batch_norm.bias"),
        ref.get_weight(lp + "conv.batch_norm.running_mean"),
        ref.get_weight(lp + "conv.batch_norm.running_var"),
    )
    ao_b = (
        ref.get_weight(lp + "self_attn.linear_out.bias").astype(np.float64)
        if ref._has_weight(lp + "self_attn.linear_out.bias")
        else None
    )
    h = ref.cfg.enc_hidden
    return {
        "n1_w": ref.get_weight(lp + "norm_feed_forward1.weight").astype(np.float64),
        "ff1_gu": np.concatenate(
            [
                ref.get_weight(lp + "feed_forward1.gate_proj.weight").astype(np.float64),
                ref.get_weight(lp + "feed_forward1.up_proj.weight").astype(np.float64),
            ],
            axis=0,
        ),
        "ff1_gu_b": np.concatenate(
            [
                ref.get_weight(lp + "feed_forward1.gate_proj.bias").astype(np.float64),
                ref.get_weight(lp + "feed_forward1.up_proj.bias").astype(np.float64),
            ],
            axis=0,
        ),
        "ff1_down": ref.get_weight(lp + "feed_forward1.down_proj.weight").astype(np.float64),
        "ff1_down_b": ref.get_weight(lp + "feed_forward1.down_proj.bias").astype(np.float64),
        "na_w": ref.get_weight(lp + "norm_self_att.weight").astype(np.float64),
        "qkv": np.concatenate(
            [
                ref.get_weight(lp + "self_attn.linear_q.weight").astype(np.float64),
                ref.get_weight(lp + "self_attn.linear_k.weight").astype(np.float64),
                ref.get_weight(lp + "self_attn.linear_v.weight").astype(np.float64),
            ],
            axis=0,
        ),
        "q_norm": ref.get_weight(lp + "self_attn.q_norm.weight").astype(np.float64),
        "k_norm": ref.get_weight(lp + "self_attn.k_norm.weight").astype(np.float64),
        "att_out": ref.get_weight(lp + "self_attn.linear_out.weight").astype(np.float64),
        "att_out_b": ao_b,
        "nc_w": ref.get_weight(lp + "norm_conv.weight").astype(np.float64),
        "pw1": ref.get_weight(lp + "conv.pointwise_conv1.weight").astype(np.float64).reshape(2 * h, h),
        "pw1_b": ref.get_weight(lp + "conv.pointwise_conv1.bias").astype(np.float64),
        "dw_w": dw_w.astype(np.float64),
        "dw_b": dw_b.astype(np.float64),
        "pw2": ref.get_weight(lp + "conv.pointwise_conv2.weight").astype(np.float64).reshape(h, h),
        "pw2_b": ref.get_weight(lp + "conv.pointwise_conv2.bias").astype(np.float64),
        "n2_w": ref.get_weight(lp + "norm_feed_forward2.weight").astype(np.float64),
        "ff2_gu": np.concatenate(
            [
                ref.get_weight(lp + "feed_forward2.gate_proj.weight").astype(np.float64),
                ref.get_weight(lp + "feed_forward2.up_proj.weight").astype(np.float64),
            ],
            axis=0,
        ),
        "ff2_gu_b": np.concatenate(
            [
                ref.get_weight(lp + "feed_forward2.gate_proj.bias").astype(np.float64),
                ref.get_weight(lp + "feed_forward2.up_proj.bias").astype(np.float64),
            ],
            axis=0,
        ),
        "ff2_down": ref.get_weight(lp + "feed_forward2.down_proj.weight").astype(np.float64),
        "ff2_down_b": ref.get_weight(lp + "feed_forward2.down_proj.bias").astype(np.float64),
    }


def encoder_layer_forward_cached(
    h_in: np.ndarray,
    mats: Mapping[str, np.ndarray],
    cfg: CohereConfig,
    *,
    work_dtype: type[np.floating[Any]] = np.float64,
) -> tuple[np.ndarray, _EncoderLayerCache]:
    """Forward pass of one FastConformer layer returning `(h_out, cache)` for exact reverse-mode VJP."""
    t_enc = h_in.shape[0]
    h_dim = cfg.enc_hidden
    f_dim = cfg.enc_ffn
    n_heads = cfg.enc_heads
    hd = cfg.enc_head_dim
    inv_sqrt_d = 1.0 / math.sqrt(hd)
    dt = work_dtype

    h0 = np.asarray(h_in, dtype=dt)
    n1, _ = _rmsnorm_with_inv(h0, mats["n1_w"], cfg.rms_norm_eps, out_dtype=dt)
    ff1_gu = n1 @ mats["ff1_gu"].astype(dt).T + mats["ff1_gu_b"].astype(dt)[None, :]
    ff1_g = ff1_gu[:, :f_dim]
    ff1_u = ff1_gu[:, f_dim:]
    ff1_sg = silu_f64(ff1_g).astype(dt)
    ff1_out = (ff1_sg * ff1_u) @ mats["ff1_down"].astype(dt).T + mats["ff1_down_b"].astype(dt)[None, :]
    h_after_ff1 = h0 + dt(cfg.ffn_residual_scale) * ff1_out

    na, _ = _rmsnorm_with_inv(h_after_ff1, mats["na_w"], cfg.rms_norm_eps, out_dtype=dt)
    qkv = na @ mats["qkv"].astype(dt).T
    q_raw = qkv[:, :h_dim].reshape(t_enc, n_heads, hd).transpose(1, 0, 2)
    k_raw = qkv[:, h_dim : 2 * h_dim].reshape(t_enc, n_heads, hd).transpose(1, 0, 2)
    v = qkv[:, 2 * h_dim :].reshape(t_enc, n_heads, hd).transpose(1, 0, 2)
    q_n, _ = _rmsnorm_with_inv(q_raw, mats["q_norm"], cfg.rms_norm_eps, out_dtype=dt)
    k_n, _ = _rmsnorm_with_inv(k_raw, mats["k_norm"], cfg.rms_norm_eps, out_dtype=dt)
    q_r = _apply_rope_1d_typed(q_n, theta=cfg.rope_theta, offset=0, out_dtype=dt)
    k_r = _apply_rope_1d_typed(k_n, theta=cfg.rope_theta, offset=0, out_dtype=dt)
    probs = _softmax_last_f64((q_r.astype(np.float64) * inv_sqrt_d) @ k_r.astype(np.float64).transpose(0, 2, 1)).astype(
        dt
    )
    ctx = (probs @ v).transpose(1, 0, 2).reshape(t_enc, h_dim)
    ao = ctx @ mats["att_out"].astype(dt).T
    if mats["att_out_b"] is not None:
        ao = ao + mats["att_out_b"].astype(dt)[None, :]
    h_after_att = h_after_ff1 + ao

    nc, _ = _rmsnorm_with_inv(h_after_att, mats["nc_w"], cfg.rms_norm_eps, out_dtype=dt)
    pw1 = nc @ mats["pw1"].astype(dt).T + mats["pw1_b"].astype(dt)[None, :]
    pw1_a = pw1[:, :h_dim]
    pw1_b = pw1[:, h_dim:]
    sig_b = _sigmoid_f64(pw1_b).astype(dt)
    glu = pw1_a * sig_b
    pad_c = cfg.conv_kernel // 2
    glu_pad = np.pad(glu, ((pad_c, pad_c), (0, 0)), mode="constant")
    dw_w = mats["dw_w"].astype(dt)
    dw_b = mats["dw_b"].astype(dt)
    dw_out = np.broadcast_to(dw_b[None, :], (t_enc, h_dim)).copy()
    for tap in range(cfg.conv_kernel):
        dw_out += glu_pad[tap : tap + t_enc] * dw_w[:, 0, tap][None, :]
    z_act = silu_f64(dw_out).astype(dt)
    pw2 = z_act @ mats["pw2"].astype(dt).T + mats["pw2_b"].astype(dt)[None, :]
    h_after_conv = h_after_att + pw2

    n2, _ = _rmsnorm_with_inv(h_after_conv, mats["n2_w"], cfg.rms_norm_eps, out_dtype=dt)
    ff2_gu = n2 @ mats["ff2_gu"].astype(dt).T + mats["ff2_gu_b"].astype(dt)[None, :]
    ff2_g = ff2_gu[:, :f_dim]
    ff2_u = ff2_gu[:, f_dim:]
    ff2_sg = silu_f64(ff2_g).astype(dt)
    ff2_out = (ff2_sg * ff2_u) @ mats["ff2_down"].astype(dt).T + mats["ff2_down_b"].astype(dt)[None, :]
    h_out = h_after_conv + dt(cfg.ffn_residual_scale) * ff2_out

    return h_out, _EncoderLayerCache(
        h_in=h0,
        n1=n1,
        ff1_g=ff1_g,
        ff1_u=ff1_u,
        ff1_sg=ff1_sg,
        h_after_ff1=h_after_ff1,
        na=na,
        q_raw=q_raw,
        k_raw=k_raw,
        v=v,
        q_n=q_n,
        k_n=k_n,
        probs=probs,
        ctx=ctx,
        h_after_att=h_after_att,
        nc=nc,
        pw1_a=pw1_a,
        pw1_b=pw1_b,
        sig_b=sig_b,
        glu=glu,
        dw_w=dw_w,
        dw_b=dw_b,
        dw_out=dw_out,
        z_act=z_act,
        h_after_conv=h_after_conv,
        n2=n2,
        ff2_g=ff2_g,
        ff2_u=ff2_u,
        ff2_sg=ff2_sg,
    )


def encoder_layer_vjp(
    grad_out: np.ndarray,
    cache: _EncoderLayerCache,
    mats: Mapping[str, np.ndarray],
    cfg: CohereConfig,
    *,
    want_weight_grads: bool = True,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Exact reverse-mode VJP for one FastConformer encoder layer (verified by finite differences)."""
    t_enc = cache.h_in.shape[0]
    h_dim = cfg.enc_hidden
    n_heads = cfg.enc_heads
    hd = cfg.enc_head_dim
    inv_sqrt_d = 1.0 / math.sqrt(hd)
    w_grads: dict[str, np.ndarray] = {}

    g_h = np.asarray(grad_out, dtype=np.float64)

    # 4. FF2 VJP
    g_ff2 = g_h * float(cfg.ffn_residual_scale)
    ff2_mid = (cache.ff2_sg * cache.ff2_u).astype(np.float64)
    if want_weight_grads:
        w_grads["ff2_down"] = g_ff2.T @ ff2_mid
    g_mid2 = g_ff2 @ mats["ff2_down"]
    g_u2 = g_mid2 * cache.ff2_sg.astype(np.float64)
    g_g2 = g_mid2 * cache.ff2_u.astype(np.float64) * _dsilu_f64(cache.ff2_g)
    g_gu2 = np.concatenate([g_g2, g_u2], axis=-1)
    if want_weight_grads:
        w_grads["ff2_gu"] = g_gu2.T @ cache.n2.astype(np.float64)
    g_n2 = g_gu2 @ mats["ff2_gu"]
    g_h = g_h + rmsnorm_vjp(cache.h_after_conv, mats["n2_w"], g_n2, cfg.rms_norm_eps)

    # 3. Conv VJP
    if want_weight_grads:
        w_grads["pw2"] = g_h.T @ cache.z_act.astype(np.float64)
    g_z = g_h @ mats["pw2"]
    g_dw = g_z * _dsilu_f64(cache.dw_out)
    pad_c = cfg.conv_kernel // 2
    g_glu = np.zeros_like(cache.glu, dtype=np.float64)
    for tap in range(cfg.conv_kernel):
        src_lo = max(0, pad_c - tap)
        src_hi = min(t_enc, t_enc + pad_c - tap)
        if src_lo < src_hi:
            dst_lo = src_lo + tap - pad_c
            g_glu[dst_lo : dst_lo + (src_hi - src_lo)] += (
                g_dw[src_lo:src_hi] * cache.dw_w[:, 0, tap][None, :]
            )
    sig_b64 = cache.sig_b.astype(np.float64)
    g_pw1_a = g_glu * sig_b64
    g_pw1_b = g_glu * cache.pw1_a.astype(np.float64) * sig_b64 * (1.0 - sig_b64)
    g_pw1 = np.concatenate([g_pw1_a, g_pw1_b], axis=-1)
    if want_weight_grads:
        w_grads["pw1"] = g_pw1.T @ cache.nc.astype(np.float64)
    g_nc = g_pw1 @ mats["pw1"]
    g_h = g_h + rmsnorm_vjp(cache.h_after_att, mats["nc_w"], g_nc, cfg.rms_norm_eps)

    # 2. MHSA VJP
    if want_weight_grads:
        w_grads["att_out"] = g_h.T @ cache.ctx.astype(np.float64)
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
    if want_weight_grads:
        w_grads["qkv"] = g_qkv.T @ cache.na.astype(np.float64)
    g_na = g_qkv @ mats["qkv"]
    g_h = g_h + rmsnorm_vjp(cache.h_after_ff1, mats["na_w"], g_na, cfg.rms_norm_eps)

    # 1. FF1 VJP
    g_ff1 = g_h * float(cfg.ffn_residual_scale)
    ff1_mid = (cache.ff1_sg * cache.ff1_u).astype(np.float64)
    if want_weight_grads:
        w_grads["ff1_down"] = g_ff1.T @ ff1_mid
    g_mid1 = g_ff1 @ mats["ff1_down"]
    g_u1 = g_mid1 * cache.ff1_sg.astype(np.float64)
    g_g1 = g_mid1 * cache.ff1_u.astype(np.float64) * _dsilu_f64(cache.ff1_g)
    g_gu1 = np.concatenate([g_g1, g_u1], axis=-1)
    if want_weight_grads:
        w_grads["ff1_gu"] = g_gu1.T @ cache.n1.astype(np.float64)
    g_n1 = g_gu1 @ mats["ff1_gu"]
    g_h_in = g_h + rmsnorm_vjp(cache.h_in, mats["n1_w"], g_n1, cfg.rms_norm_eps)

    return g_h_in, w_grads


def score_w4_to_w3_kl_sensitivity(
    ref: CohereReferenceModel,
    clips: Sequence[tuple[np.ndarray, str]],
    *,
    q4_plan: Mapping[str, tuple[PrecisionTier, str]] | None = None,
    skip_layers: frozenset[int] = frozenset(),
    group_rows: int = 32,
    max_new_tokens: int = 48,
    progress: bool = True,
) -> dict[str, Any]:
    """Scores every candidate W4_LUT encoder op by first-order `KL(P_full || P_w3)` sensitivity per MB."""
    cfg = ref.cfg
    kept_layers = [li for li in range(cfg.enc_layers) if li not in skip_layers]
    protected = set(q4_plan.keys()) if q4_plan is not None else set()

    fb = ref.get_weight("preprocessor.featurizer.fb").reshape(cfg.mel_bins, -1)
    win = ref.get_weight("preprocessor.featurizer.window").reshape(-1)
    final_norm_w = ref.get_weight("encoder.final_norm.weight").astype(np.float64)
    bridge_w = ref.get_weight(f"{_DECODER_PREFIX}encoder_bridge.weight").astype(np.float64)
    dec_final_norm_w = ref.get_weight(f"{_DECODER_PREFIX}final_norm.weight").astype(np.float64)
    unembed_w = ref.unembed_matrix().astype(np.float64)

    # Pass 1: run teacher forward + greedy decode per clip using float32 weights (bounded RAM).
    layer_mats = {src_l: _load_layer_mats(ref, src_l) for src_l in kept_layers}
    teacher_data: list[tuple[np.ndarray, str, np.ndarray, list[int], np.ndarray]] = []
    prompt_len = 6
    for c_idx, (pcm, lang) in enumerate(clips):
        mel = _cohere_mel_spectrogram(pcm, fb, win)
        h_t = ref._run_subsampling(mel, overlay=None).astype(np.float32)
        for src_l in kept_layers:
            h_t, _ = encoder_layer_forward_cached(h_t, layer_mats[src_l], cfg, work_dtype=np.float32)
        enc_t, _ = _rmsnorm_with_inv(h_t, final_norm_w, cfg.rms_norm_eps, out_dtype=np.float32)
        eb_t = (enc_t.astype(np.float64) @ bridge_w.T).astype(np.float32)
        if ref._has_weight(f"{_DECODER_PREFIX}encoder_bridge.bias"):
            eb_t = eb_t + ref.get_weight(f"{_DECODER_PREFIX}encoder_bridge.bias").astype(np.float32)[None, :]
        prompt = ref.tokenizer.build_prompt_ids(PromptSpec(language=lang, transcript_mode=TranscriptMode.CLEAN))
        gen_ids, _, ft_t = ref.decode_greedy(eb_t, prompt, max_new_tokens=max_new_tokens)
        n_gen = len(gen_ids)
        if n_gen == 0:
            continue
        sl = slice(prompt_len - 1, prompt_len - 1 + n_gen)
        lp_t = _log_softmax_f64(ft_t.logits[sl])
        teacher_data.append((mel, lang, lp_t, list(ft_t.token_ids), np.array([n_gen], dtype=np.int32)))
        if progress:
            print(f"[kl_sensitivity] teacher clip {c_idx + 1}/{len(clips)} ({lang}, gen={n_gen})", flush=True)
    if not teacher_data:
        raise ValueError("score_w4_to_w3_kl_sensitivity produced zero tokens across calibration clips")

    # Convert surviving mats in-place to W3 and store `(W4 - W3)` deltas in FP16 (~3 GB instead of 29 GB!).
    w_step: dict[str, np.ndarray] = {}
    op_sizes_mb: dict[str, float] = {}
    for new_l, src_l in enumerate(kept_layers):
        mats = layer_mats[src_l]
        for suffix in COHERE_ENCODER_MIL_LINEAR_SUFFIXES:
            op_name = f"l{new_l}_{suffix}"
            if op_name in protected:
                mats[suffix] = mats[suffix].astype(np.float32)
                continue
            w = mats[suffix]
            w4 = fast_rtn_lut_quant(w, group_rows=group_rows, n_centroids=16)
            w3 = fast_rtn_lut_quant(w, group_rows=group_rows, n_centroids=8)
            mats[suffix] = w3.astype(np.float32)
            w_step[op_name] = (w4 - w3).astype(np.float16)
            # Downgrading 4-bit -> 3-bit saves 1 bit per weight (numel / 8e6 MB).
            op_sizes_mb[op_name] = float(w.size) / 8e6
    if progress:
        print(
            f"[kl_sensitivity] precomputed W4/W3 LUT steps for {len(w_step)} ops across {len(kept_layers)} layers",
            flush=True,
        )

    # Pass 2: exact Bradley trellis_mix gradient at the all-W3 operating point vs cached teacher distributions.
    kl_scores: dict[str, float] = {op: 0.0 for op in w_step}
    kl_total = 0.0
    tok_count = 0
    for c_idx, (mel, lang, lp_t, token_ids, n_gen_arr) in enumerate(teacher_data):
        n_gen = int(n_gen_arr[0])
        h_s = ref._run_subsampling(mel, overlay=None).astype(np.float32)
        s_caches: list[_EncoderLayerCache] = []
        for src_l in kept_layers:
            h_s, sc = encoder_layer_forward_cached(h_s, layer_mats[src_l], cfg, work_dtype=np.float32)
            s_caches.append(sc)
        enc_s, _ = _rmsnorm_with_inv(h_s, final_norm_w, cfg.rms_norm_eps, out_dtype=np.float32)
        eb_s = (enc_s.astype(np.float64) @ bridge_w.T).astype(np.float32)
        if ref._has_weight(f"{_DECODER_PREFIX}encoder_bridge.bias"):
            eb_s = eb_s + ref.get_weight(f"{_DECODER_PREFIX}encoder_bridge.bias").astype(np.float32)[None, :]

        ft_s = ref.forward_decoder(token_ids, eb_s, prompt_len=prompt_len)
        sl = slice(prompt_len - 1, prompt_len - 1 + n_gen)
        lp_s = _log_softmax_f64(ft_s.logits[sl])
        p_t = np.exp(lp_t)
        p_s = np.exp(lp_s)
        kl_total += float(np.sum(p_t * (lp_t - lp_s)))
        tok_count += n_gen

        # Exact d(KL(p_t || p_s)) / d(logits_s) = p_s - p_t
        g_logits = np.zeros_like(ft_s.logits, dtype=np.float64)
        g_logits[sl] = p_s - p_t
        g_h_norm = g_logits @ unembed_w
        g_h_final = rmsnorm_vjp(ft_s.hidden_states[-1], dec_final_norm_w, g_h_norm, cfg.rms_norm_eps)
        _, g_eb = ref.decoder_vjp(ft_s, eb_s, g_h_final, compute_enc_grad=True)
        g_enc_out = g_eb @ bridge_w
        g_h = rmsnorm_vjp(h_s, final_norm_w, g_enc_out, cfg.rms_norm_eps)

        for rev_i in range(len(kept_layers) - 1, -1, -1):
            src_l = kept_layers[rev_i]
            g_h, wg = encoder_layer_vjp(g_h, s_caches[rev_i], layer_mats[src_l], cfg, want_weight_grads=True)
            for suffix, grad_w in wg.items():
                op_name = f"l{rev_i}_{suffix}"
                if op_name in w_step:
                    kl_scores[op_name] += -float(np.sum(grad_w * w_step[op_name].astype(np.float64)))
        if progress:
            print(
                f"[kl_sensitivity] grad clip {c_idx + 1}/{len(teacher_data)} ({lang}, gen={n_gen}) "
                f"mean_kl={kl_total / max(tok_count, 1):.4f}",
                flush=True,
            )

    ranked = []
    for op_name, raw_gain in kl_scores.items():
        gain = raw_gain / max(tok_count, 1)
        mb = op_sizes_mb[op_name]
        ranked.append(
            {
                "op": op_name,
                "kl_gain": gain,
                "delta_mb": mb,
                "kl_per_mb": gain / max(mb, 1e-9),
            }
        )
    # Sort ascending by kl_per_mb: index 0 is SAFEST to downgrade from W4 -> W3.
    ranked.sort(key=lambda r: (r["kl_per_mb"], r["op"]))
    return {
        "total_tokens": tok_count,
        "all_w3_mean_kl_nats_tok": kl_total / max(tok_count, 1),
        "candidate_ops": len(ranked),
        "skipped_layers": sorted(skip_layers),
        "ops_safe_to_sensitive": ranked,
    }
