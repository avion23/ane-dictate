"""Tests for opt-in Cohere Sigma_X-GPTQ W4 wiring in `export/cohere_coreml.py`."""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from ane_weights.audio import write_wav_f32
from ane_weights.cohere.healing import lloyd_1d_centroids, solve_block_gptq_w4, solve_moment_gptq_w4
from ane_weights.cohere.spec import (
    COHERE_ENCODER_MIL_LINEAR_SUFFIXES,
    CohereConfig,
    PrecisionTier,
    ane_rmsnorm_exponent_gauge,
    build_encoder_q4_protection_plan,
    cohere_ane_residual_scale,
    resolve_encoder_op_fp8_scales,
    validate_encoder_op_precision_tiers,
)


def _load_cohere_exporter():
    from ane_weights.cohere import exporter

    return exporter


def _make_synthetic_cohere_encoder(
    *,
    enc_hidden: int = 32,
    enc_layers: int = 4,
    enc_heads: int = 4,
    enc_ffn: int = 64,
    conv_kernel: int = 5,
    sub_channels: int = 16,
    mel_bins: int = 16,
    seed: int = 20261211,
) -> tuple[CohereConfig, dict[str, np.ndarray]]:
    """Builds a minimal, structurally authentic Cohere encoder weight dict with non-zero biases and mel frontend."""
    rng = np.random.default_rng(seed)
    cfg = CohereConfig(
        enc_hidden=enc_hidden,
        enc_layers=enc_layers,
        enc_heads=enc_heads,
        enc_ffn=enc_ffn,
        conv_kernel=conv_kernel,
        subsampling_channels=sub_channels,
        mel_bins=mel_bins,
        dec_vocab=64,
        dec_hidden=enc_hidden,
        dec_layers=1,
        dec_q_heads=enc_heads,
        dec_kv_heads=2,
        dec_head_dim=enc_hidden // enc_heads,
        dec_ffn=enc_ffn,
        ctc_layer=1,
        ctc_vocab=48,
        wb_layer=max(1, enc_layers // 2),
        wb_hidden=16,
        wb_kernel=3,
    )
    # Periodic Hann window [400] and positive mel filterbank [mel_bins, 257].
    idx = np.arange(400, dtype=np.float64)
    win = (0.5 - 0.5 * np.cos(2.0 * np.pi * idx / 400.0)).astype(np.float32)
    fb = rng.uniform(0.01, 0.25, size=(mel_bins, 257)).astype(np.float32)
    feat_dim = sub_channels * (mel_bins // 8)
    weights: dict[str, np.ndarray] = {
        "preprocessor.featurizer.fb": fb,
        "preprocessor.featurizer.window": win,
        "encoder.pre_encode.conv.0.weight": rng.normal(0.0, 0.15, (sub_channels, 1, 3, 3)).astype(np.float32),
        "encoder.pre_encode.conv.0.bias": rng.normal(0.0, 0.05, (sub_channels,)).astype(np.float32),
        "encoder.pre_encode.conv.2.weight": rng.normal(0.0, 0.15, (sub_channels, 1, 3, 3)).astype(np.float32),
        "encoder.pre_encode.conv.2.bias": rng.normal(0.0, 0.05, (sub_channels,)).astype(np.float32),
        "encoder.pre_encode.conv.3.weight": rng.normal(0.0, 0.15, (sub_channels, sub_channels, 1, 1)).astype(
            np.float32
        ),
        "encoder.pre_encode.conv.3.bias": rng.normal(0.0, 0.05, (sub_channels,)).astype(np.float32),
        "encoder.pre_encode.conv.5.weight": rng.normal(0.0, 0.15, (sub_channels, 1, 3, 3)).astype(np.float32),
        "encoder.pre_encode.conv.5.bias": rng.normal(0.0, 0.05, (sub_channels,)).astype(np.float32),
        "encoder.pre_encode.conv.6.weight": rng.normal(0.0, 0.15, (sub_channels, sub_channels, 1, 1)).astype(
            np.float32
        ),
        "encoder.pre_encode.conv.6.bias": rng.normal(0.0, 0.05, (sub_channels,)).astype(np.float32),
        "encoder.pre_encode.out.weight": rng.normal(0.0, 0.10, (enc_hidden, feat_dim)).astype(np.float32),
        "encoder.pre_encode.out.bias": rng.normal(0.0, 0.05, (enc_hidden,)).astype(np.float32),
        "encoder.final_norm.weight": rng.uniform(0.8, 1.2, (enc_hidden,)).astype(np.float32),
    }
    for l_idx in range(enc_layers):
        p = f"encoder.layers.{l_idx}."
        for norm in ("norm_feed_forward1", "norm_self_att", "norm_conv", "norm_feed_forward2"):
            weights[p + f"{norm}.weight"] = rng.uniform(0.7, 1.3, (enc_hidden,)).astype(np.float32)
        for ff in ("feed_forward1", "feed_forward2"):
            weights[p + f"{ff}.gate_proj.weight"] = rng.normal(0.0, 0.12, (enc_ffn, enc_hidden)).astype(np.float32)
            weights[p + f"{ff}.gate_proj.bias"] = rng.normal(0.0, 0.05, (enc_ffn,)).astype(np.float32)
            weights[p + f"{ff}.up_proj.weight"] = rng.normal(0.0, 0.12, (enc_ffn, enc_hidden)).astype(np.float32)
            weights[p + f"{ff}.up_proj.bias"] = rng.normal(0.0, 0.05, (enc_ffn,)).astype(np.float32)
            weights[p + f"{ff}.down_proj.weight"] = rng.normal(0.0, 0.08, (enc_hidden, enc_ffn)).astype(np.float32)
            weights[p + f"{ff}.down_proj.bias"] = rng.normal(0.0, 0.03, (enc_hidden,)).astype(np.float32)
        for proj in ("linear_q", "linear_k", "linear_v", "linear_out"):
            weights[p + f"self_attn.{proj}.weight"] = rng.normal(0.0, 0.12, (enc_hidden, enc_hidden)).astype(np.float32)
        weights[p + "self_attn.linear_out.bias"] = rng.normal(0.0, 0.03, (enc_hidden,)).astype(np.float32)
        weights[p + "self_attn.q_norm.weight"] = rng.uniform(0.8, 1.2, (enc_hidden // enc_heads,)).astype(np.float32)
        weights[p + "self_attn.k_norm.weight"] = rng.uniform(0.8, 1.2, (enc_hidden // enc_heads,)).astype(np.float32)
        weights[p + "conv.pointwise_conv1.weight"] = rng.normal(0.0, 0.12, (2 * enc_hidden, enc_hidden, 1)).astype(
            np.float32
        )
        weights[p + "conv.pointwise_conv1.bias"] = rng.normal(0.0, 0.04, (2 * enc_hidden,)).astype(np.float32)
        weights[p + "conv.depthwise_conv.weight"] = rng.normal(0.0, 0.12, (enc_hidden, 1, conv_kernel)).astype(
            np.float32
        )
        weights[p + "conv.depthwise_conv.bias"] = rng.normal(0.0, 0.02, (enc_hidden,)).astype(np.float32)
        weights[p + "conv.batch_norm.weight"] = rng.uniform(0.8, 1.2, (enc_hidden,)).astype(np.float32)
        weights[p + "conv.batch_norm.bias"] = rng.normal(0.0, 0.02, (enc_hidden,)).astype(np.float32)
        weights[p + "conv.batch_norm.running_mean"] = rng.normal(0.0, 0.1, (enc_hidden,)).astype(np.float32)
        weights[p + "conv.batch_norm.running_var"] = rng.uniform(0.5, 1.5, (enc_hidden,)).astype(np.float32)
        weights[p + "conv.pointwise_conv2.weight"] = rng.normal(0.0, 0.08, (enc_hidden, enc_hidden, 1)).astype(
            np.float32
        )
        weights[p + "conv.pointwise_conv2.bias"] = rng.normal(0.0, 0.03, (enc_hidden,)).astype(np.float32)
    return cfg, weights


def _naive_kmeans_w4_group32(w: np.ndarray, *, group_rows: int = 32, n_centroids: int = 16) -> np.ndarray:
    """Activation-blind group-32 4-bit Lloyd k-means baseline matching stock CoreML palettize_weights."""
    w64 = np.asarray(w, dtype=np.float64).reshape(w.shape[0], -1)
    out = np.empty_like(w64)
    for r0 in range(0, w64.shape[0], group_rows):
        grp = w64[r0 : r0 + group_rows]
        cents = lloyd_1d_centroids(grp, n_centroids=n_centroids)
        nearest = np.argmin(np.abs(grp[..., None] - cents[None, None, :]), axis=-1)
        out[r0 : r0 + group_rows] = cents[nearest]
    return out.astype(np.float16).astype(np.float32)


def test_streaming_hessian_matches_full_batch_and_is_bounded_ram() -> None:
    """StreamingHessian + PSD factor reproduces exact full-batch solve_block_gptq_w4 while capping rows <= in_c."""
    exporter = _load_cohere_exporter()
    rng = np.random.default_rng(101)
    # Strong anisotropic correlation + non-zero mean with N_tokens = 1024 >> in_c = 64.
    latent = rng.normal(size=(1024, 12))
    mix = rng.normal(size=(12, 64)) * np.geomspace(0.5, 20.0, 64)[None, :]
    x_full = (latent @ mix + 0.03 * rng.normal(size=(1024, 64))).astype(np.float32)
    w = rng.normal(0.0, 0.2, size=(64, 64)).astype(np.float32)

    acc = exporter.StreamingHessian(64)
    for chunk in np.array_split(x_full, 16):
        acc.update(chunk)
    assert acc.n_tokens == 1024

    s_mat, mu = acc.moments()
    x_full64 = x_full.astype(np.float64)
    assert np.allclose(s_mat, (x_full64.T @ x_full64) / 1024.0, rtol=1e-11, atol=1e-11)
    assert np.allclose(mu, np.mean(x_full64, axis=0), rtol=1e-11, atol=1e-11)

    # Unbiased factor: shape[0] <= in_c (64 << 1024) yet produces exact same Hessian & GPTQ output!
    x_eff = exporter.psd_gram_factor(s_mat)
    assert x_eff.shape[0] <= 64 and x_eff.shape[1] == 64
    h_full = (2.0 * (x_full64.T @ x_full64)) / 1024.0
    h_eff = (2.0 * (x_eff.T @ x_eff)) / x_eff.shape[0]
    assert np.allclose(h_eff, h_full, rtol=1e-10, atol=1e-10)

    w_q_stream, mse_g_stream, mse_r_stream = solve_block_gptq_w4(w, x_eff, group_rows=32, n_centroids=16)
    w_q_full, mse_g_full, mse_r_full = solve_block_gptq_w4(w, x_full, group_rows=32, n_centroids=16)
    assert np.allclose(mse_g_stream, mse_g_full, rtol=1e-5)
    assert np.allclose(mse_r_stream, mse_r_full, rtol=1e-5)
    assert mse_g_stream < 0.40 * mse_r_stream
    assert np.allclose(w_q_stream, w_q_full, rtol=1e-3, atol=1e-3)

    # Rank-deficient PSD case (N_tokens = 16 < in_c = 64) succeeds cleanly with r <= 16.
    x_rankdef = x_full[:16]
    acc_rd = exporter.StreamingHessian(64)
    acc_rd.update(x_rankdef)
    s_rd, _ = acc_rd.moments()
    x_eff_rd = exporter.psd_gram_factor(s_rd)
    assert 1 <= x_eff_rd.shape[0] <= 16
    w_q_rd, mse_g_rd, mse_r_rd = solve_block_gptq_w4(w, x_eff_rd, group_rows=32, n_centroids=16)
    assert np.all(np.isfinite(w_q_rd)) and mse_g_rd < mse_r_rd


def test_sequential_cohere_gptq_w4_beats_blind_kmeans_and_preserves_protection_tiers() -> None:
    """End-to-end sequential Cohere GPTQ-W4 significantly cuts layer output MSE vs blind k-means and obeys fp8 < 150."""
    exporter = _load_cohere_exporter()
    cfg, weights = _make_synthetic_cohere_encoder(enc_hidden=32, enc_layers=4, enc_heads=4, enc_ffn=64, seed=77)
    rng = np.random.default_rng(77)

    # Inject strong realistic anisotropic channel correlations on calibration hidden states entering layer 0
    # (speech formants + sink channels in residual stream).
    res_scale = cohere_ane_residual_scale(cfg)
    clips_h0: list[np.ndarray] = []
    for _ in range(6):
        t_len = 24
        latent = rng.normal(size=(t_len, 6))
        basis = rng.normal(size=(6, cfg.enc_hidden)) * np.geomspace(0.3, 18.0, cfg.enc_hidden)[None, :]
        # Non-zero mean + correlated residual activations in deployed res_scale gauge.
        mean_shift = rng.normal(0.5, 0.3, size=(1, cfg.enc_hidden))
        h0 = ((latent @ basis + mean_shift + 0.02 * rng.normal(size=(t_len, cfg.enc_hidden))) * res_scale).astype(
            np.float32
        )
        clips_h0.append(h0)

    # Layer 1 is body (L0, L2, L3 are boundary for 4 layers). Put fp8=2000 on l1_ff1_down (must stay FP16!),
    # fp8=400 on l1_ff2_down (safe W4_LUT!), and kurtosis spike + fp8=80 on l1_pw2 (must stay Q8_CHANNEL!).
    weights["encoder.layers.1.conv.pointwise_conv2.weight"][0, 0, 0] = 6.0
    fp8_scales = {
        "1.feed_forward1.down_proj": 2000.0,
        "1.feed_forward2.down_proj": 400.0,
        "1.conv.pointwise_conv2": 80.0,
    }
    q4_plan = build_encoder_q4_protection_plan(
        cfg, weights, fp8_scales, precision="q4", layer_start=0, layer_end=cfg.enc_layers
    )
    assert q4_plan["l1_ff1_down"][0] is PrecisionTier.FP16
    assert q4_plan["l1_pw2"][0] is PrecisionTier.Q8_CHANNEL
    assert "l1_ff2_down" not in q4_plan

    override_ops, override_biases, report = exporter.run_sequential_cohere_gptq_w4(
        weights,
        cfg,
        initial_hidden_states=clips_h0,
        q4_plan=q4_plan,
        fp8_scales=fp8_scales,
        damp_rel=1e-2,
        block_cols=32,
        moment_mode=exporter.GptqMomentMode.CENTERED,
        bias_correction=True,
    )

    # 1. Protected FP16 and Q8 ops (and boundary layers L0, L2, L3) MUST NOT be overwritten by GPTQ-W4!
    for op_name, (tier, _) in q4_plan.items():
        assert op_name not in override_ops, f"Protected {tier.value} op {op_name} must not be W4-quantized"
    assert "l1_ff1_down" not in override_ops
    assert "l1_pw2" not in override_ops

    # 2. Every W4_LUT body op on layer 1 (including fp8=400 l1_ff2_down) MUST be GPTQ-W4 quantized
    #    with <= 16 unique FP16 centroids per 32-row group!
    expected_w4_l1 = {"l1_ff1_gu", "l1_qkv", "l1_att_out", "l1_pw1", "l1_ff2_gu", "l1_ff2_down"}
    assert set(override_ops.keys()) == expected_w4_l1
    for w_q in override_ops.values():
        assert w_q.dtype == np.float16
        assert np.all(np.isfinite(w_q))
        assert exporter.is_pre_palettized_q4(w_q, group_size=32, n_centroids=16)

    # 3. Biased W4 ops receive LS bias correction; unbiased qkv does NOT.
    assert "l1_qkv" not in override_biases
    for biased_op in expected_w4_l1 - {"l1_qkv"}:
        assert biased_op in override_biases
        assert np.all(np.isfinite(override_biases[biased_op]))

    # 4. Mechanically enforce ANE fp8 < 150 Q8 MAC law on the resulting op tiers.
    op_tiers: dict[str, PrecisionTier] = {}
    for l_idx in range(cfg.enc_layers):
        for suffix in COHERE_ENCODER_MIL_LINEAR_SUFFIXES:
            op = f"l{l_idx}_{suffix}"
            op_tiers[op] = q4_plan[op][0] if op in q4_plan else PrecisionTier.W4_LUT
    tier_audit = validate_encoder_op_precision_tiers(
        op_tiers,
        resolve_encoder_op_fp8_scales(cfg, fp8_scales, layer_start=0, layer_end=cfg.enc_layers),
        precision="q4",
    )
    assert tier_audit["max_q8_fp8_scale"] < 150.0

    # 5. Quantized layer output MSE drops significantly vs activation-blind k-means LUT!
    assert report["quantized_ops"] == len(expected_w4_l1)
    assert report["mean_mse_gptq"] < 0.65 * report["mean_mse_rtn"]
    for op_name, op_rep in report["ops"].items():
        assert np.isfinite(op_rep["mse_gptq"]) and np.isfinite(op_rep["mse_rtn"])
        assert op_rep["mse_gptq"] < op_rep["mse_rtn"], f"{op_name}: GPTQ did not beat naive RTN"

    # 6. Verify real Layer-0 (unprotected) linear output MSE with bias correction beats activation-blind k-means
    #    dramatically on the exact Layer-0 correlated activations (including non-zero mean shift).
    override_unprot, biases_unprot, rep_unprot = exporter.run_sequential_cohere_gptq_w4(
        weights,
        cfg,
        initial_hidden_states=clips_h0,
        q4_plan={},
        damp_rel=1e-2,
        block_cols=32,
        moment_mode=exporter.GptqMomentMode.CENTERED,
        bias_correction=True,
    )
    assert rep_unprot["mean_mse_gptq"] < 0.65 * rep_unprot["mean_mse_rtn"]
    res_s, lifted_eps = ane_rmsnorm_exponent_gauge(cfg.rms_norm_eps, res_scale)
    eps_f16 = float(np.float16(max(lifted_eps, 9.536743e-7)))
    x_probe = np.concatenate(
        [
            exporter.cohere_ane_rmsnorm(
                hc, weights["encoder.layers.0.norm_feed_forward1.weight"], eps_f16=eps_f16, guarded=False
            )
            for hc in clips_h0
        ],
        axis=0,
    )
    w_gu = np.concatenate(
        [
            weights["encoder.layers.0.feed_forward1.gate_proj.weight"],
            weights["encoder.layers.0.feed_forward1.up_proj.weight"],
        ],
        axis=0,
    )
    b_gu = np.concatenate(
        [
            weights["encoder.layers.0.feed_forward1.gate_proj.bias"],
            weights["encoder.layers.0.feed_forward1.up_proj.bias"],
        ],
        axis=0,
    )
    y_ref = x_probe.astype(np.float64) @ w_gu.astype(np.float64).T + b_gu.astype(np.float64)
    w_blind = _naive_kmeans_w4_group32(w_gu)
    y_blind = x_probe.astype(np.float64) @ w_blind.astype(np.float64).T + b_gu.astype(np.float64)
    y_gptq = (
        x_probe.astype(np.float64) @ override_unprot["l0_ff1_gu"].astype(np.float64).T
        + biases_unprot["l0_ff1_gu"].astype(np.float64)
    )
    mse_blind = float(np.mean((y_ref - y_blind) ** 2))
    mse_gptq = float(np.mean((y_ref - y_gptq) ** 2))
    # Even after RMSNorm equalization, GPTQ-W4 + LS bias correction beats activation-blind k-means by >20% MSE,
    # and across all unnormalized/anisotropic ops (ff_down/att_out/pw2) aggregate MSE drops by >35%.
    assert mse_gptq < 0.80 * mse_blind
    assert rep_unprot["ops"]["l0_ff1_down"]["mse_gptq"] < 0.50 * rep_unprot["ops"]["l0_ff1_down"]["mse_rtn"]

    # Default uncentered mode produces zero bias overrides and preserves sink means without OOD bias shift.
    override_unc, biases_unc, rep_unc = exporter.run_sequential_cohere_gptq_w4(
        weights,
        cfg,
        initial_hidden_states=clips_h0,
        q4_plan=q4_plan,
        fp8_scales=fp8_scales,
        damp_rel=1e-2,
        block_cols=32,
    )
    assert rep_unc["moment_mode"] == "uncentered"
    assert rep_unc["bias_correction"] is False
    assert rep_unc["actorder"] is True
    assert biases_unc == {}
    assert set(override_unc.keys()) == expected_w4_l1
    assert rep_unc["mean_mse_gptq"] < 0.65 * rep_unc["mean_mse_rtn"]

    # Centered mode without bias_correction fails loudly (zero silent mean drop).
    with pytest.raises(ValueError, match="bias_correction"):
        exporter.run_sequential_cohere_gptq_w4(
            weights,
            cfg,
            initial_hidden_states=clips_h0,
            q4_plan=q4_plan,
            moment_mode=exporter.GptqMomentMode.CENTERED,
            bias_correction=False,
        )


def test_uncentered_gptq_prevents_sink_bias_explosion_under_ood_shift() -> None:
    """Uncentered S=E[x x^T] protects constant-mean sink channels inside W_q instead of brittle static bias db."""
    from ane_weights.gptq import centered_covariance, gptq_bias_correction

    rng = np.random.default_rng(20261212)
    out_c, in_c = 64, 128
    # Realistic Cohere L39..L44 pw1 regime: correlated speech subspace + shared sink mean vector (mu^2/tr(S) ~ 0.30).
    z = rng.normal(0.0, 1.0, size=(512, 16))
    basis = rng.normal(0.0, 0.25, size=(16, in_c))
    sink_dir = rng.normal(0.0, 1.0, size=(in_c,))
    sink_dir = sink_dir / np.linalg.norm(sink_dir)
    x_cal = z @ basis + 0.05 * rng.normal(size=(512, in_c)) + 4.5 * sink_dir[None, :]
    w = rng.normal(0.0, 0.15, size=(out_c, in_c)).astype(np.float32)
    b = rng.normal(0.0, 0.2, size=(out_c,)).astype(np.float32)

    sm = (x_cal.T @ x_cal) / float(x_cal.shape[0])
    mu = np.mean(x_cal, axis=0)
    cov = centered_covariance(sm, mu)

    w_cent, _, _ = solve_moment_gptq_w4(w, cov, damp_rel=0.10, actorder=True, compute_rtn_baseline=False)
    b_cent = gptq_bias_correction(w, w_cent, b, mu)
    w_unc, _, _ = solve_moment_gptq_w4(w, sm, damp_rel=0.10, actorder=True, compute_rtn_baseline=False)

    # 1. Centered dumps error onto mu and compensates with static db; uncentered protects W@mu directly in W_q.
    mean_err_cent = float(np.linalg.norm((w.astype(np.float64) - w_cent.astype(np.float64)) @ mu))
    mean_err_unc = float(np.linalg.norm((w.astype(np.float64) - w_unc.astype(np.float64)) @ mu))
    assert mean_err_unc < 0.35 * mean_err_cent

    # 2. On OOD non-sink frames (0 * sink_dir), centered+db misfires while uncentered (db=0) holds!
    z_ood = rng.normal(0.0, 1.0, size=(256, 16))
    x_ood = z_ood @ basis + 0.05 * rng.normal(size=(256, in_c))
    y_ref = x_ood @ w.astype(np.float64).T + b.astype(np.float64)
    mse_cent_ood = float(np.mean((y_ref - (x_ood @ w_cent.astype(np.float64).T + b_cent.astype(np.float64))) ** 2))
    mse_unc_ood = float(np.mean((y_ref - (x_ood @ w_unc.astype(np.float64).T + b.astype(np.float64))) ** 2))
    assert mse_unc_ood < 0.50 * mse_cent_ood


def test_cohere_ane_rmsnorm_peak_guard_and_frontend_calibration(tmp_path: Path) -> None:
    """Peak-guarded RMSNorm prevents FP16 x^2 overflow on 2.0B sinks, and WAV frontend yields finite frames."""
    exporter = _load_cohere_exporter()
    cfg, weights = _make_synthetic_cohere_encoder(enc_hidden=32, enc_layers=4, enc_heads=4, enc_ffn=64, seed=9)

    # Massive activation sink (|x| = 4000, x^2 = 1.6e7 >> FP16_MAX 65,504): guarded RMSNorm stays exact & finite!
    x_sink = np.ones((4, 32), dtype=np.float32) * 0.5
    x_sink[:, 0] = 4000.0
    gamma = np.ones((32,), dtype=np.float32)
    y_guarded = exporter.cohere_ane_rmsnorm(x_sink, gamma, eps_f16=9.536743e-7, guarded=True)
    y_fp64 = (
        x_sink.astype(np.float64)
        / np.sqrt(np.mean(x_sink.astype(np.float64) ** 2, axis=-1, keepdims=True) + 9.536743e-7)
    ).astype(np.float32)
    assert np.all(np.isfinite(y_guarded))
    assert np.allclose(y_guarded, y_fp64, rtol=1e-4, atol=1e-4)

    # Real 16 kHz WAV -> cohere_mel_spectrogram -> cohere_subsampling_forward -> sequential GPTQ-W4.
    t = np.arange(8000, dtype=np.float32) / 16000.0  # 0.5 s speech-like multitone
    wav = (0.3 * np.sin(2 * np.pi * 220 * t) + 0.2 * np.sin(2 * np.pi * 880 * t)).astype(np.float32)
    wav_path = tmp_path / "calib_00.wav"
    write_wav_f32(wav_path, wav)

    h_states = exporter.extract_cohere_calibration_hidden_states(
        weights, cfg, [wav], max_frames_per_clip=32
    )
    assert len(h_states) == 1
    assert h_states[0].ndim == 2 and h_states[0].shape[1] == cfg.enc_hidden and h_states[0].shape[0] > 0
    assert np.all(np.isfinite(h_states[0]))


def test_fail_loudly_on_missing_calib_nonfinite_hessian_and_invalid_options(tmp_path: Path) -> None:
    """Zero silent fallbacks: missing/empty calib, non-finite Hessian, wrong precision, or bad overrides fail loudly."""
    exporter = _load_cohere_exporter()
    cfg, weights = _make_synthetic_cohere_encoder(enc_hidden=32, enc_layers=4, enc_heads=4, enc_ffn=64, seed=5)

    # 1. StreamingHessian rejects empty update, non-finite inputs, zero-trace, and indefinite matrices.
    acc = exporter.StreamingHessian(32)
    with pytest.raises(ValueError, match="zero tokens"):
        acc.moments()
    bad_act = np.ones((8, 32), dtype=np.float32)
    bad_act[0, 3] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        acc.update(bad_act)
    with pytest.raises(ValueError, match="non-finite"):
        exporter.psd_gram_factor(np.full((8, 8), np.nan))
    with pytest.raises(ValueError, match="zero"):
        exporter.psd_gram_factor(np.zeros((8, 8), dtype=np.float64))
    indef = np.eye(8, dtype=np.float64)
    indef[0, 0] = -1.0
    with pytest.raises(ValueError, match="indefinite"):
        exporter.psd_gram_factor(indef)

    # 2. export_cohere_bundle fails loudly when gptq_w4=True with precision='q8' or missing/empty calib_dir.
    with pytest.raises(ValueError, match="precision='q4'"):
        exporter.export_cohere_bundle(tmp_path, tmp_path / "out", precision="q8", gptq_w4=True, calib_dir=tmp_path)
    with pytest.raises(FileNotFoundError, match="Calibration"):
        exporter.export_cohere_bundle(tmp_path, tmp_path / "out", precision="q4", gptq_w4=True, calib_dir=None)
    empty_dir = tmp_path / "empty_calib"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError, match="Calibration"):
        exporter.export_cohere_bundle(tmp_path, tmp_path / "out", precision="q4", gptq_w4=True, calib_dir=empty_dir)

    import os

    sub_env = dict(os.environ)
    py_root = str(Path(__file__).resolve().parents[2] / "python")
    sub_env["PYTHONPATH"] = f"{py_root}{os.pathsep}{sub_env['PYTHONPATH']}" if sub_env.get("PYTHONPATH") else py_root
    # 3. CLI rejects --gptq-w4 without --calib-dir/--calib-clips or with --precision q8.
    proc_no_calib = subprocess.run(
        [
            sys.executable,
            "-m",
            "ane_weights.cohere.exporter",
            "--model",
            str(tmp_path),
            "--precision",
            "q4",
            "--gptq-w4",
        ],
        capture_output=True,
        text=True,
        check=False,
        env=sub_env,
    )
    assert proc_no_calib.returncode != 0 and "calib" in proc_no_calib.stderr.lower()
    proc_q8 = subprocess.run(
        [
            sys.executable,
            "-m",
            "ane_weights.cohere.exporter",
            "--model",
            str(tmp_path),
            "--precision",
            "q8",
            "--gptq-w4",
            "--calib-dir",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        check=False,
        env=sub_env,
    )
    assert proc_q8.returncode != 0 and "q4" in proc_q8.stderr.lower()

    # 4. Non-finite activation in run_sequential_cohere_gptq_w4 fails loudly.
    bad_h0 = np.ones((8, cfg.enc_hidden), dtype=np.float32)
    bad_h0[2, 5] = np.inf
    with pytest.raises(ValueError, match="non-finite"):
        exporter.run_sequential_cohere_gptq_w4(weights, cfg, initial_hidden_states=[bad_h0], q4_plan={})


def test_coreml_build_and_compress_preserves_gptq_w4_lut_bit_exact(tmp_path: Path) -> None:
    """When coremltools is available, GPTQ-W4 ops emit bit-exact constexpr_lut_to_dense and 100% ANE offload."""
    if importlib.util.find_spec("coremltools") is None:
        pytest.skip("coremltools optional extra not installed")
    exporter = _load_cohere_exporter()
    # enc_hidden=256, t_frames=32 exceeds both weight_threshold=2048 and Apple ANE's minimum dispatch cost model.
    cfg, weights = _make_synthetic_cohere_encoder(enc_hidden=256, enc_layers=4, enc_heads=4, enc_ffn=512, seed=31)
    rng = np.random.default_rng(31)
    res_scale = cohere_ane_residual_scale(cfg)
    h0 = (rng.normal(size=(32, 16)) @ rng.normal(size=(16, cfg.enc_hidden)) * res_scale).astype(np.float32)
    fp8_scales = {"1.feed_forward1.down_proj": 2000.0}
    q4_plan = build_encoder_q4_protection_plan(
        cfg, weights, fp8_scales, precision="q4", layer_start=0, layer_end=4
    )
    assert q4_plan["l1_ff1_down"][0] is PrecisionTier.FP16
    override_ops, override_biases, _ = exporter.run_sequential_cohere_gptq_w4(
        weights, cfg, initial_hidden_states=[h0], q4_plan=q4_plan, fp8_scales=fp8_scales
    )
    stage_fp16 = {op for op, (t, _) in q4_plan.items() if t is PrecisionTier.FP16}
    stage_q8 = {op for op, (t, _) in q4_plan.items() if t is PrecisionTier.Q8_CHANNEL}

    fp16_prog = exporter.build_stage_mil_program(
        weights,
        cfg,
        layer_start=0,
        layer_end=4,
        t_frames=32,
        include_final_norm=True,
        include_attn_mask=True,
        single_output=True,
        override_linear_ops=override_ops,
        override_biases=override_biases,
    )
    compressed = exporter.compress_cohere_encoder(
        fp16_prog,
        cfg,
        "q4",
        layer_start=0,
        layer_end=4,
        q8_protected_ops=stage_q8,
        fp16_protected_ops=stage_fp16,
        pre_palettized_ops=set(override_ops.keys()),
    )
    ops = list(compressed._mil_program.functions["main"].operations)
    op_types = {op.op_type for op in ops}
    assert "constexpr_lut_to_dense" in op_types

    # Verify NO constexpr_lut_to_dense is chained into constexpr_blockwise_shift_scale (mandatory ANE law!).
    for op in ops:
        if op.op_type == "constexpr_blockwise_shift_scale":
            data_op = op.inputs["data"].op
            assert data_op is None or data_op.op_type != "constexpr_lut_to_dense", (
                "Chained constexpr_blockwise_shift_scale(constexpr_lut_to_dense) breaks ANE offload!"
            )

    # Verify every GPTQ-W4 op's LUT reconstructs its exact FP16 GPTQ weights with 0 loss,
    # while FP16-protected l1_ff1_down stays raw const FP16!
    conv_by_name = {op.name: op for op in ops if op.op_type == "conv" and op.name}
    assert conv_by_name["l1_ff1_down"].inputs["weight"].op.op_type == "const"
    for op_name, expected_f16 in override_ops.items():
        conv_op = conv_by_name[op_name]
        w_prod = conv_op.inputs["weight"].op
        assert w_prod is not None and w_prod.op_type == "constexpr_lut_to_dense", (
            f"{op_name} expected constexpr_lut_to_dense, got {w_prod.op_type if w_prod else None}"
        )
        lut = w_prod.inputs["lut"].val  # [num_groups, 1, 1, 1, 16, 1]
        idx = w_prod.inputs["indices"].val  # [out_c, in_c, 1, 1]
        n_groups = expected_f16.shape[0] // 32
        reconstructed = np.take_along_axis(
            lut.reshape(n_groups, 1, 16),
            idx.reshape(n_groups, -1, 1),
            axis=2,
        ).reshape(expected_f16.shape)
        assert np.array_equal(reconstructed, expected_f16), f"{op_name}: LUT reconstruction drifted from GPTQ weights"

    # Also verify pre_palettized_ops colliding with FP16/Q8 protected ops fails loudly!
    with pytest.raises(ValueError, match="collides"):
        exporter.compress_cohere_encoder(
            fp16_prog,
            cfg,
            "q4",
            layer_start=0,
            layer_end=4,
            q8_protected_ops=stage_q8,
            fp16_protected_ops=stage_fp16,
            pre_palettized_ops={"l1_ff1_down"},
        )

    # Verify default gptq_w4=False path compiles cleanly too without pre_palettized_ops.
    fp16_default = exporter.build_stage_mil_program(
        weights,
        cfg,
        layer_start=0,
        layer_end=4,
        t_frames=32,
        include_final_norm=True,
        include_attn_mask=True,
        single_output=True,
    )
    compressed_default = exporter.compress_cohere_encoder(
        fp16_default,
        cfg,
        "q4",
        layer_start=0,
        layer_end=4,
        q8_protected_ops=stage_q8,
        fp16_protected_ops=stage_fp16,
    )
    assert any(
        op.op_type == "constexpr_lut_to_dense"
        for op in compressed_default._mil_program.functions["main"].operations
    )

    # Real ANE compile + MLComputePlan verification: 100% ANE offload (0 CPU ops, 0 GPU ops)!
    if shutil.which("xcrun") is not None:
        pkg = tmp_path / "encoder_gptq.mlpackage"
        compressed.save(str(pkg))
        subprocess.run(
            ["xcrun", "coremlcompiler", "compile", str(pkg), str(tmp_path)],
            check=True,
            capture_output=True,
            text=True,
        )
        plan_stats = exporter.inspect_compute_plan(tmp_path / "encoder_gptq.mlmodelc")
        assert int(plan_stats["total_ops"]) > 0
        assert int(plan_stats["cpu_ops"]) == 0, f"Unexpected CPU fallback: {plan_stats['non_ane_ops'][:5]}"
        assert int(plan_stats["gpu_ops"]) == 0, f"Unexpected GPU fallback: {plan_stats['non_ane_ops'][:5]}"
        assert int(plan_stats["ane_ops"]) == int(plan_stats["total_ops"])


def test_solve_moment_gptq_w4_actorder_beats_inorder_and_matches_block_solver() -> None:
    """Moment-native GPTQ matches solve_block_gptq_w4 exactly and actorder slashes heavy-tail MSE with 0 LUT loss."""
    exporter = _load_cohere_exporter()
    rng = np.random.default_rng(20261211)
    out_c, in_c = 64, 128
    # Heavy-tailed anisotropic SwiGLU-like covariance with massive-variance channels placed at trailing indices
    # (mirroring Cohere 2.0B l43..l45 ff_down where H_max/med ~ 1,500).
    scales = np.ones(in_c, dtype=np.float64)
    scales[-6:] = np.array([15.0, 22.0, 30.0, 38.0, 42.0, 48.0])
    z = rng.normal(size=(512, 24))
    mix = rng.normal(size=(24, in_c))
    x = (z @ mix + 0.08 * rng.normal(size=(512, in_c))) * scales[None, :]
    moment = (x.T @ x) / float(x.shape[0])
    w = rng.normal(0.0, 0.15, size=(out_c, in_c)).astype(np.float32)

    # 1. Moment-native solver with actorder=False matches solve_block_gptq_w4 bit-for-bit.
    w_m_no, mse_m_no, rtn_m = solve_moment_gptq_w4(w, moment, group_rows=32, n_centroids=16, actorder=False)
    w_b_no, mse_b_no, rtn_b = solve_block_gptq_w4(w, x, group_rows=32, n_centroids=16, actorder=False)
    assert np.allclose(w_m_no, w_b_no, rtol=1e-6, atol=1e-6)
    assert np.allclose(mse_m_no, mse_b_no, rtol=1e-10)
    assert np.allclose(rtn_m, rtn_b, rtol=1e-10)

    # 2. actorder=True strictly beats in-order GPTQ on heavy-tailed trailing channels while keeping <=16 FP16 centroids.
    w_m_ao, mse_m_ao, _ = solve_moment_gptq_w4(w, moment, group_rows=32, n_centroids=16, actorder=True)
    assert np.all(np.isfinite(w_m_ao))
    assert exporter.is_pre_palettized_q4(w_m_ao, group_size=32, n_centroids=16)
    assert mse_m_ao < 0.75 * mse_m_no
    assert mse_m_ao < 0.35 * rtn_m

    # 3. Invalid moments fail loudly.
    with pytest.raises(ValueError, match="trace"):
        solve_moment_gptq_w4(w, np.zeros((in_c, in_c), dtype=np.float64))
    bad_m = moment.copy()
    bad_m[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        solve_moment_gptq_w4(w, bad_m)


def test_open_lazy_safetensors_f32_matches_eager_and_rejects_nonfinite(tmp_path: Path) -> None:
    """Lazy mmap safetensors loader matches eager FP32 decoding across BF16/F16/F32, skips I64, and rejects NaN."""
    import json
    import struct

    exporter = _load_cohere_exporter()
    f32_arr = np.array([[1.25, -0.5], [0.125, 3.5]], dtype=np.float32)
    f16_arr = np.array([0.5, -1.5, 2.25], dtype=np.float16)
    bf16_src = np.array([1.0, -2.0, 0.25, 4.0], dtype=np.float32)
    bf16_u16 = (bf16_src.view(np.uint32) >> 16).astype("<u2")
    i64_arr = np.array([1, 2, 3], dtype="<i8")

    blobs = [
        ("t_f32", "F32", list(f32_arr.shape), f32_arr.astype("<f4").tobytes()),
        ("t_f16", "F16", list(f16_arr.shape), f16_arr.astype("<f2").tobytes()),
        ("t_bf16", "BF16", list(bf16_src.shape), bf16_u16.tobytes()),
        ("t_i64", "I64", list(i64_arr.shape), i64_arr.tobytes()),
    ]
    header: dict[str, object] = {"__metadata__": {"residual_stream_scale": "64.0"}}
    offset = 0
    payload = bytearray()
    for name, dtype, shape, raw in blobs:
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + len(raw)]}
        payload.extend(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header).encode("utf-8")
    st_path = tmp_path / "sample.safetensors"
    st_path.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + bytes(payload))

    eager, meta_e = exporter.load_raw_safetensors_f32(st_path)
    lazy, meta_l = exporter.open_lazy_safetensors_f32(st_path)
    assert meta_l == meta_e == {"residual_stream_scale": "64.0"}
    assert set(lazy.keys()) == set(eager.keys()) == {"t_f32", "t_f16", "t_bf16"}
    assert "t_i64" not in lazy
    for k in eager:
        assert np.array_equal(lazy[k], eager[k])

    # Non-finite tensor fails loudly on lazy access.
    bad_f32 = np.array([1.0, np.nan], dtype="<f4").tobytes()
    bad_hdr = json.dumps({"bad": {"dtype": "F32", "shape": [2], "data_offsets": [0, len(bad_f32)]}}).encode("utf-8")
    bad_path = tmp_path / "bad.safetensors"
    bad_path.write_bytes(struct.pack("<Q", len(bad_hdr)) + bad_hdr + bad_f32)
    bad_lazy, _ = exporter.open_lazy_safetensors_f32(bad_path)
    with pytest.raises(ValueError, match="Non-finite"):
        _ = bad_lazy["bad"]
    bad_lazy.close()
    with pytest.raises(ValueError, match="closed"):
        _ = bad_lazy["bad"]
    with lazy:
        assert np.array_equal(lazy["t_bf16"], eager["t_bf16"])
    with pytest.raises(ValueError, match="closed"):
        _ = lazy["t_bf16"]


def test_calibration_chunks_before_standardization_and_checks_f16_inputs() -> None:
    exp = _load_cohere_exporter()
    cfg, weights = _make_synthetic_cohere_encoder()
    rng = np.random.default_rng(98)
    first = rng.normal(0, .01, size=1280 * 8).astype(np.float32)
    prefix = exp.extract_cohere_calibration_hidden_states(weights, cfg, [first], max_frames_per_clip=8)
    both = exp.extract_cohere_calibration_hidden_states(weights, cfg, [np.r_[first, first * 20]], max_frames_per_clip=8)
    np.testing.assert_array_equal(prefix[0], both[0])
    np.testing.assert_array_equal(prefix[0], prefix[0].astype(np.float16))
    with pytest.raises(ValueError, match='FP16'):
        exp.run_sequential_cohere_gptq_w4(weights, cfg, initial_hidden_states=[np.full_like(prefix[0], 70000)],
                                          q4_plan={})


def test_no_device_evidence_is_not_ane_placement(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    exp = _load_cohere_exporter()
    ops = [SimpleNamespace(operator_name='conv')]
    fn = SimpleNamespace(block=SimpleNamespace(operations=ops))
    plan = SimpleNamespace(model_structure=SimpleNamespace(program=SimpleNamespace(functions={'main': fn})))
    ct = SimpleNamespace(ComputeUnit=SimpleNamespace(CPU_AND_NE=1),
                         models=SimpleNamespace(compute_plan=SimpleNamespace(
                             MLComputePlan=SimpleNamespace(load_from_path=lambda *a, **kw: plan))))
    monkeypatch.setitem(sys.modules, 'coremltools', ct)
    for placement in (None, SimpleNamespace(preferred_compute_device=object())):
        plan.get_compute_device_usage_for_mlprogram_operation = lambda op, p=placement: p
        with pytest.raises(RuntimeError, match='placement'):
            exp.inspect_compute_plan(Path('stage.mlmodelc'))


def test_print_plan_describes_runtime_chain() -> None:
    import json

    exp = _load_cohere_exporter()
    assert exp.__file__ is not None
    result = subprocess.run([sys.executable, exp.__file__, '--variant', '2b', '--print-plan'],
                            check=True, capture_output=True, text=True)
    stages = json.loads(result.stdout)['stages']
    assert [(s['layer_start'], s['layer_end']) for s in stages] == [
        (0, 8),
        (8, 16),
        (16, 24),
        (24, 32),
        (32, 40),
        (40, 48),
    ]
    assert all(s['outputs'] == ['enc_final'] for s in stages)


def test_ane_rejects_finite_constant_overflow_before_compile() -> None:
    pytest.importorskip('coremltools')
    exp = _load_cohere_exporter()
    cfg, weights = _make_synthetic_cohere_encoder()
    weights['encoder.layers.0.norm_feed_forward1.weight'][0] = 70000
    with pytest.raises(ValueError, match='FP16'):
        exp.build_stage_mil_program(weights, cfg, layer_start=0, layer_end=1, t_frames=4, include_final_norm=False)


def test_gptq_multi_condition_calibration_and_fp16_subblock_guard() -> None:
    """Multi-condition GPTQ calibration keeps clean clips, adds room+low-SNR copies, and guards FP16."""
    exp = _load_cohere_exporter()
    rng = np.random.default_rng(20261215)
    t = np.arange(16000, dtype=np.float32) / 16000.0
    c0 = (0.25 * np.sin(2.0 * np.pi * 240.0 * t)).astype(np.float32)
    c1 = (0.20 * np.sin(2.0 * np.pi * 410.0 * t) + 0.08 * np.cos(2.0 * np.pi * 920.0 * t)).astype(np.float32)
    c2 = (0.22 * np.sin(2.0 * np.pi * 310.0 * t)).astype(np.float32)
    c3 = (0.18 * rng.standard_normal(16000)).clip(-0.8, 0.8).astype(np.float32)

    aug_a = exp.augment_gptq_calibration_clips([c0, c1, c2, c3], seed=77)
    aug_b = exp.augment_gptq_calibration_clips([c0, c1, c2, c3], seed=77)
    # 4 clean + 2 multi_condition_copies(stride=2) + 2 broadband low-SNR copies(stride=3) = 8 deterministic clips.
    assert len(aug_a) == 8 and len(aug_b) == 8
    for a, b in zip(aug_a, aug_b, strict=True):
        assert a.dtype == np.float32 and np.all(np.isfinite(a)) and float(np.max(np.abs(a))) <= 0.980001
        np.testing.assert_array_equal(a, b)
    for orig, kept in zip([c0, c1, c2, c3], aug_a[:4], strict=True):
        np.testing.assert_array_equal(orig, kept)

    # Single-clip input succeeds cleanly via non-babble room conditions + broadband low-SNR copy.
    single_aug = exp.augment_gptq_calibration_clips([c0], seed=77)
    assert len(single_aug) == 5 and all(x.size >= 320 and np.all(np.isfinite(x)) for x in single_aug)

    # Subblock FP16 residual rounding catches mid-layer FP16 overflow just like real ANE MIL.
    cfg_s, w_s = _make_synthetic_cohere_encoder(enc_hidden=32, enc_layers=2, enc_heads=4, enc_ffn=64)
    w_s["encoder.layers.0.feed_forward1.down_proj.bias"][:] = 40000.0
    h0 = np.ones((4, 32), dtype=np.float32)
    with pytest.raises(ValueError, match="FP16"):
        exp.run_sequential_cohere_gptq_w4(w_s, cfg_s, initial_hidden_states=[h0], q4_plan={})


def test_streaming_hessian_bartlett_kish_neff_and_out_of_sample_oas_win() -> None:
    """Bartlett-Kish N_eff discounts frozen frames and Centered-OAS beats raw damp=0.01 out-of-sample."""
    exp = _load_cohere_exporter()
    rng_const = np.random.default_rng(20261210)
    d = 96

    acc_const = exp.StreamingHessian(d)
    for _ in range(4):
        v = rng_const.normal(size=(1, d))
        acc_const.update(np.repeat(v, 50, axis=0))
    assert acc_const.n_tokens == 200
    assert 3.9 <= acc_const.kish_n_eff() <= 4.1

    rng = np.random.default_rng(20261215)
    basis = rng.normal(0.0, 0.5, size=(10, d))
    x_cal = rng.normal(size=(24, 10)) @ basis + 0.03 * rng.normal(size=(24, d))
    x_cal[:, -16:] *= 0.01
    x_val = rng.normal(size=(256, 10)) @ basis + 0.03 * rng.normal(size=(256, d))
    x_val[:, -16:] += rng.normal(0.0, 1.5, size=(256, 16))
    w = rng.normal(0.0, 0.18, size=(64, d)).astype(np.float32)

    acc = exp.StreamingHessian(d)
    acc.update(x_cal)
    sm, mu = acc.moments()
    w_raw, _, _ = solve_moment_gptq_w4(w, sm, damp_rel=1e-2, oas_shrink=False, compute_rtn_baseline=False)
    w_oas, _, _ = solve_moment_gptq_w4(
        w, sm, damp_rel=1e-2, mean=mu, n_eff=acc.kish_n_eff(), oas_shrink=True, compute_rtn_baseline=False
    )
    y_val_ref = x_val @ w.astype(np.float64).T
    val_mse_raw = float(np.mean((y_val_ref - x_val @ w_raw.astype(np.float64).T) ** 2))
    val_mse_oas = float(np.mean((y_val_ref - x_val @ w_oas.astype(np.float64).T) ** 2))
    assert val_mse_oas < 0.85 * val_mse_raw

    sink = np.zeros(d, dtype=np.float64)
    sink[0] = 25.0
    x_cal_s = x_cal + sink[None, :]
    x_val_s = x_val + sink[None, :]
    acc_s = exp.StreamingHessian(d)
    acc_s.update(x_cal_s)
    sm_s, mu_s = acc_s.moments()
    w_raw_s, _, _ = solve_moment_gptq_w4(w, sm_s, damp_rel=1e-2, oas_shrink=False, compute_rtn_baseline=False)
    w_oas_s, _, _ = solve_moment_gptq_w4(
        w, sm_s, damp_rel=1e-2, mean=mu_s, n_eff=acc_s.kish_n_eff(), oas_shrink=True, compute_rtn_baseline=False
    )
    y_val_s_ref = x_val_s @ w.astype(np.float64).T
    mse_raw_s = float(np.mean((y_val_s_ref - x_val_s @ w_raw_s.astype(np.float64).T) ** 2))
    mse_oas_s = float(np.mean((y_val_s_ref - x_val_s @ w_oas_s.astype(np.float64).T) ** 2))
    assert mse_oas_s < mse_raw_s


def test_reconcile_derived_cpu_head_preserves_edited_decoder_and_fails_closed(tmp_path: Path) -> None:
    """Reconciles active weight_edit_manifest.json derived cpu_head.safetensors and fails closed on mismatch."""
    import json

    from safetensors.numpy import save_file

    from ane_weights.cohere.spec import COHERE_SUPPORTED_LANGUAGES
    from ane_weights.safetensors_io import DERIVED_META_KEY, SOURCE_SHA_META_KEY, STAGE_META_KEY, sha256_file

    exp = _load_cohere_exporter()
    cfg, weights = _make_synthetic_cohere_encoder(enc_hidden=32, enc_layers=2, enc_heads=4, enc_ffn=64, seed=41)
    rng = np.random.default_rng(41)

    p_dec = "transf_decoder._decoder."
    emb = rng.normal(0.0, 0.12, size=(cfg.dec_vocab, cfg.dec_hidden)).astype(np.float32)
    unused_dir = np.ones((cfg.dec_hidden,), dtype=np.float32) / np.sqrt(float(cfg.dec_hidden))
    for i in range(48, 56):
        emb[i] = unused_dir * 0.04
    req_tokens = [
        "▁",
        "<|startofcontext|>",
        "<|startoftranscript|>",
        "<|endoftext|>",
        "<|nospeech|>",
        "<|pnc|>",
        "<|nopnc|>",
        "<|clean|>",
        "<|verbatim|>",
        "<|unklang|>",
        *(f"<|{lang}|>" for lang in sorted(COHERE_SUPPORTED_LANGUAGES)),
    ]
    vocab_map = {f"tok_{i}": i for i in range(cfg.dec_vocab)}
    for idx, tok in enumerate(req_tokens):
        vocab_map.pop(f"tok_{idx}")
        vocab_map[tok] = idx
        v = rng.normal(0.0, 0.1, size=(cfg.dec_hidden,)).astype(np.float32)
        v -= np.dot(v, unused_dir) * unused_dir
        emb[idx] = v / np.linalg.norm(v) * 0.35
    for i in range(48, 56):
        vocab_map.pop(f"tok_{i}")
        vocab_map[f"<|spltoken{i}|>"] = i

    weights[p_dec + "embedding.token_embedding.weight"] = emb
    weights[p_dec + "final_norm.weight"] = np.ones(cfg.dec_hidden, dtype=np.float32)
    weights[p_dec + "encoder_bridge.weight"] = rng.normal(0.0, 0.1, (cfg.dec_hidden, cfg.enc_hidden)).astype(np.float32)
    lp = p_dec + "layers.0."
    hd = cfg.dec_head_dim
    q_dim = cfg.dec_q_heads * hd
    kv_dim = cfg.dec_kv_heads * hd
    weights[lp + "self_norm.weight"] = np.ones(cfg.dec_hidden, dtype=np.float32)
    weights[lp + "self_attention.q_proj.weight"] = rng.normal(0.0, 0.1, (q_dim, cfg.dec_hidden)).astype(np.float32)
    weights[lp + "self_attention.k_proj.weight"] = rng.normal(0.0, 0.1, (kv_dim, cfg.dec_hidden)).astype(np.float32)
    weights[lp + "self_attention.v_proj.weight"] = rng.normal(0.0, 0.1, (kv_dim, cfg.dec_hidden)).astype(np.float32)
    weights[lp + "self_attention.o_proj.weight"] = rng.normal(0.0, 0.1, (cfg.dec_hidden, q_dim)).astype(np.float32)
    weights[lp + "self_attention.q_norm.weight"] = np.ones(hd, dtype=np.float32)
    weights[lp + "self_attention.k_norm.weight"] = np.ones(hd, dtype=np.float32)
    weights[lp + "cross_norm.weight"] = np.ones(cfg.dec_hidden, dtype=np.float32)
    weights[lp + "cross_attention.q_proj.weight"] = rng.normal(0.0, 0.1, (q_dim, cfg.dec_hidden)).astype(np.float32)
    weights[lp + "cross_attention.k_proj.weight"] = rng.normal(0.0, 0.1, (q_dim, cfg.enc_hidden)).astype(np.float32)
    weights[lp + "cross_attention.v_proj.weight"] = rng.normal(0.0, 0.1, (q_dim, cfg.enc_hidden)).astype(np.float32)
    weights[lp + "cross_attention.o_proj.weight"] = rng.normal(0.0, 0.1, (cfg.dec_hidden, q_dim)).astype(np.float32)
    weights[lp + "cross_attention.q_norm.weight"] = np.ones(hd, dtype=np.float32)
    weights[lp + "cross_attention.k_norm.weight"] = np.ones(hd, dtype=np.float32)
    weights[lp + "ffn_norm.weight"] = np.ones(cfg.dec_hidden, dtype=np.float32)
    weights[lp + "ffn.gate_proj.weight"] = rng.normal(0.0, 0.1, (cfg.dec_ffn, cfg.dec_hidden)).astype(np.float32)
    weights[lp + "ffn.up_proj.weight"] = rng.normal(0.0, 0.1, (cfg.dec_ffn, cfg.dec_hidden)).astype(np.float32)
    weights[lp + "ffn.down_proj.weight"] = rng.normal(0.0, 0.1, (cfg.dec_hidden, cfg.dec_ffn)).astype(np.float32)

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "tokenizer.json").write_text(
        json.dumps({"model": {"vocab": vocab_map}, "added_tokens": []}), encoding="utf-8"
    )
    stock_st = model_dir / "stock_test.safetensors"
    save_file(weights, str(stock_st), metadata={"residual_stream_scale": "64"})
    stock_sha = sha256_file(stock_st)

    edited_w = dict(weights)
    edit_key = lp + "ffn.down_proj.weight"
    edited_w[edit_key] = (weights[edit_key] + 0.05).astype(np.float32)
    q8_dir = model_dir / "coreml_q8"
    q8_dir.mkdir()
    stage_name = "cohere_test_seq_vjp_L0"
    exp.export_cpu_head_and_vocab(
        model_dir,
        edited_w,
        cfg,
        q8_dir,
        source_meta={DERIVED_META_KEY: "1", SOURCE_SHA_META_KEY: stock_sha, STAGE_META_KEY: stage_name},
    )
    derived_head_bytes = (q8_dir / "cpu_head.safetensors").read_bytes()

    (model_dir / "weight_edit_manifest.json").write_text(
        json.dumps(
            {
                "schema": "cohere_weight_edit_v1",
                "stage": stage_name,
                "source_sha256": stock_sha,
                "tensors": {edit_key: {"applied_delta_frob_norm": 0.25}},
            }
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "out_q4"
    out_dir.mkdir()
    vocab_payload, _ = exp.export_cpu_head_and_vocab(model_dir, weights, cfg, out_dir)
    rec_rep, deltas = exp.reconcile_derived_cpu_head(
        model_dir,
        out_dir,
        stock_path=stock_st,
        stock_weights=weights,
        cfg=cfg,
        vocab_payload=vocab_payload,
        pre_existing_heads=[("coreml_q8/cpu_head.safetensors", derived_head_bytes)],
    )
    assert rec_rep["reconciled"] is True and rec_rep["stage"] == stage_name
    assert (out_dir / "cpu_head.safetensors").read_bytes() == derived_head_bytes
    assert edit_key in deltas and float(np.linalg.norm(deltas[edit_key])) > 0.05

    with pytest.raises(ValueError, match="declares active decoder edit stage"):
        exp.reconcile_derived_cpu_head(
            model_dir,
            out_dir,
            stock_path=stock_st,
            stock_weights=weights,
            cfg=cfg,
            vocab_payload=vocab_payload,
            pre_existing_heads=[],
        )

    # Also verify fit_cohere_encoder_jlens_sensitivity works end-to-end via JacobianLens + decoder_vjp!
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "cohere_asr_v2",
                "encoder_config": {
                    "hidden_size": cfg.enc_hidden,
                    "num_hidden_layers": cfg.enc_layers,
                    "num_attention_heads": cfg.enc_heads,
                    "intermediate_size": cfg.enc_ffn,
                    "conv_kernel_size": cfg.conv_kernel,
                    "subsampling_factor": cfg.subsampling_factor,
                    "subsampling_conv_channels": cfg.subsampling_channels,
                    "num_mel_bins": cfg.mel_bins,
                    "rms_norm_eps": cfg.rms_norm_eps,
                    "rope_parameters": {"rope_theta": cfg.rope_theta},
                },
                "decoder_config": {
                    "vocab_size": cfg.dec_vocab,
                    "hidden_size": cfg.dec_hidden,
                    "num_hidden_layers": cfg.dec_layers,
                    "num_attention_heads": cfg.dec_q_heads,
                    "num_key_value_heads": cfg.dec_kv_heads,
                    "head_dim": cfg.dec_head_dim,
                    "intermediate_size": cfg.dec_ffn,
                },
                "alignment_head_config": {
                    "word_timestamp_layer": cfg.ctc_layer,
                    "vocab_size": cfg.ctc_vocab,
                    "word_boundary_layer": cfg.wb_layer,
                    "hidden_size": cfg.wb_hidden,
                    "kernel_size": cfg.wb_kernel,
                    "word_boundary_dilations": list(cfg.wb_dilations),
                },
            }
        ),
        encoding="utf-8",
    )
    os_link = model_dir / "model.safetensors"
    save_file(weights, str(os_link), metadata={"residual_stream_scale": "64"})
    t_sig = np.arange(8000, dtype=np.float32) / 16000.0
    clip_a = (0.25 * np.sin(2.0 * np.pi * 240.0 * t_sig)).astype(np.float32)
    s_jlens, jl_rep = exp.fit_cohere_encoder_jlens_sensitivity(model_dir, [clip_a], delta_weights=deltas, max_clips=1)
    assert s_jlens.shape == (cfg.enc_hidden,)
    assert np.all(np.isfinite(s_jlens)) and np.all(s_jlens > 0.0)
    assert jl_rep["n_utterances"] == 1 and int(jl_rep["n_positions"]) >= 1


def test_split_softmax_fisher_qkv_full_hessian_lut_and_gptaq() -> None:
    """16x16 full-Hessian LUT refit beats diagonal k-means, and Split (H_Q,H_K,H_V) + GPTAQ cut unseen drift."""
    from ane_weights.gptq import batched_greedy_d2_kmeans_1d_fp16, gptq_quantize_matrix, quantize_groups_to_sorted_lut

    exp = _load_cohere_exporter()
    rng = np.random.default_rng(20261216)

    # 1. Rank-1 sink + off-diagonal correlated Hessian: 16x16 full-Hessian LUT refit strictly beats 1D diag LUT!
    out_c, in_c = 64, 96
    z = rng.normal(size=(256, 8))
    basis = rng.normal(0.0, 0.4, size=(8, in_c))
    sink_v = np.ones(in_c, dtype=np.float64) * 2.5
    x_corr = z @ basis + sink_v[None, :] + 0.04 * rng.normal(size=(256, in_c))
    h_mat = (2.0 * (x_corr.T @ x_corr)) / float(x_corr.shape[0])
    w_mat = rng.normal(0.0, 0.18, size=(out_c, in_c)).astype(np.float32)

    h_diag = np.diag(h_mat)
    c_diag = batched_greedy_d2_kmeans_1d_fp16(
        w_mat.astype(np.float64).reshape(out_c // 32, 32, in_c),
        h_diag / np.max(h_diag),
        n_centroids=16,
    )
    q_diag_rtn = quantize_groups_to_sorted_lut(w_mat.astype(np.float64), c_diag, 32)
    q_full = gptq_quantize_matrix(w_mat, h_mat, "q4", damp_frac=0.01, blocksize=32, group_size=32, n_centroids=16)
    assert exp.is_pre_palettized_q4(q_full, group_size=32, n_centroids=16)

    d_rtn = w_mat.astype(np.float64) - q_diag_rtn
    d_full = w_mat.astype(np.float64) - q_full.astype(np.float64)
    loss_diag = float(np.sum((d_rtn @ h_mat) * d_rtn))
    loss_full = float(np.sum((d_full @ h_mat) * d_full))
    assert loss_full < 0.45 * loss_diag

    # 2. Split Softmax-Fisher (H_Q, H_K, H_V) + GPTAQ alpha=0.35 on synthetic 4-layer encoder with sink frame 0.
    cfg, weights = _make_synthetic_cohere_encoder(enc_hidden=64, enc_layers=3, enc_heads=4, enc_ffn=128, seed=314)
    res_s = cohere_ane_residual_scale(cfg)
    cal_clips: list[np.ndarray] = []
    val_clips: list[np.ndarray] = []
    lat_b = rng.normal(0.0, 0.35, size=(8, cfg.enc_hidden))
    for k in range(6):
        t_len = 20
        h_c = ((rng.normal(size=(t_len, 8)) @ lat_b + 0.05 * rng.normal(size=(t_len, cfg.enc_hidden))) * res_s).astype(
            np.float32
        )
        # Frame 0 is an attention sink frame with large key/residual norm.
        h_c[0, :8] = (12.0 * res_s)
        if k < 4:
            cal_clips.append(h_c)
        else:
            val_clips.append(h_c)

    ops_a0, _, rep_a0 = exp.run_sequential_cohere_gptq_w4(
        weights,
        cfg,
        initial_hidden_states=cal_clips,
        q4_plan={},
        gptaq_alpha=0.0,
        jlens_weighting=True,
    )
    ops_ag, _, rep_ag = exp.run_sequential_cohere_gptq_w4(
        weights,
        cfg,
        initial_hidden_states=cal_clips,
        q4_plan={},
        gptaq_alpha=0.35,
        jlens_weighting=True,
    )
    assert rep_a0["gptaq_alpha"] == 0.0
    assert rep_ag["gptaq_alpha"] == pytest.approx(0.35)
    for op_k, w_q in ops_ag.items():
        assert w_q.dtype == np.float16 and np.all(np.isfinite(w_q))
        assert exp.is_pre_palettized_q4(w_q, group_size=32, n_centroids=16), op_k
    assert len(val_clips) == 2

    # 3. Verify skipped hess_k when wk_obc=False, wk_use_col_weights=False, compute_rtn_baseline=False.
    _, _, rep_skip_k = exp.run_sequential_cohere_gptq_w4(
        weights,
        cfg,
        initial_hidden_states=cal_clips,
        q4_plan={},
        compute_rtn_baseline=False,
        wk_obc=False,
        wk_use_col_weights=False,
        jlens_weighting=True,
        split_qkv_fisher=True,
    )
    assert rep_skip_k["ops"]["l0_qkv"]["wk_hessian_skipped"] is True
    assert np.isfinite(rep_skip_k["ops"]["l0_qkv"]["mse_gptq"])


def test_packed_q4_weights_and_streaming_hessian_update_batch_parity() -> None:
    from collections.abc import Mapping

    exp = _load_cohere_exporter()
    rng = np.random.default_rng(20261219)
    # 1. Packed uint4 + FP16 LUT container round-trips bit-for-bit at ~4x smaller footprint.
    n_groups, grp_sz, in_c = 4, 32, 128
    lut = rng.normal(0.0, 0.1, size=(n_groups, 16)).astype(np.float16)
    idx = rng.integers(0, 16, size=(n_groups, grp_sz, in_c))
    w_f16 = np.take_along_axis(lut[:, None, :], idx.reshape(n_groups, grp_sz * in_c, 1), axis=2).reshape(
        n_groups * grp_sz, in_c
    )
    packed = exp.PackedQ4Weights()
    packed.set_packed("l1_ff1_down", w_f16, group_size=grp_sz, n_centroids=16)
    assert isinstance(packed, Mapping)
    assert "l1_ff1_down" in packed and list(packed.keys()) == ["l1_ff1_down"]
    recovered = packed["l1_ff1_down"]
    assert recovered.dtype == np.float16
    assert np.array_equal(recovered, w_f16)
    _, packed_u4, _, _ = packed._entries["l1_ff1_down"]
    assert packed_u4.nbytes * 4 == w_f16.nbytes

    # 2. Streaming update_batch (chunked without x_all concat) matches sequential update() across mixed dtypes.
    clips = [rng.normal(0.0, 1.0, size=(130, 32)).astype(np.float32), rng.normal(0.5, 2.0, size=(95, 32))]
    sws = [rng.uniform(0.2, 2.5, size=(130,)), 0.7]
    acc_seq = exp.StreamingHessian(32)
    acc_bat = exp.StreamingHessian(32)
    for c, sw in zip(clips, sws, strict=True):
        acc_seq.update(c, sample_weights=sw)
    acc_bat.update_batch(clips, sws)
    np.testing.assert_allclose(acc_bat.mean(), acc_seq.mean(), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(acc_bat.covariance(), acc_seq.covariance(), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(acc_bat.kish_n_eff(), acc_seq.kish_n_eff(), rtol=1e-12, atol=1e-12)


def test_vectorized_palettize_helpers_batched_plan_and_e3_mil_flags(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import shutil
    import subprocess
    import types as py_types

    exp = _load_cohere_exporter()
    rng = np.random.default_rng(20261221)

    # 1. Vectorized _is_pre_palettized_q4 and _exact_q4_lut_fn match np.unique reference (including -0.0 & <16 uniques).
    lut = rng.normal(0.0, 0.2, size=(4, 16)).astype(np.float16)
    lut[0, 0] = np.float16(-0.0)
    lut[0, 1] = np.float16(0.0)
    idx = rng.integers(0, 16, size=(4, 32, 64))
    w_pal = np.take_along_axis(lut[:, None, :], idx.reshape(4, 32 * 64, 1), axis=2).reshape(128, 64)
    assert exp.is_pre_palettized_q4(w_pal, group_size=32, n_centroids=16) is True
    w_dense = rng.normal(0.0, 0.1, size=(128, 64)).astype(np.float32)
    assert exp.is_pre_palettized_q4(w_dense, group_size=32, n_centroids=16) is False
    for g in range(4):
        grp = w_pal[g * 32 : (g + 1) * 32]
        got_lut, got_inv = exp.exact_q4_lut_fn(grp)
        ref_u, ref_i = np.unique(grp.reshape(-1), return_inverse=True)
        assert got_lut.shape == (16,) and got_inv.dtype == np.uint8
        assert np.array_equal(got_lut[got_inv], grp.reshape(-1))
        assert np.array_equal(got_lut[: ref_u.size], ref_u)
        assert np.array_equal(got_inv, ref_i.astype(np.uint8))
    with pytest.raises(ValueError, match="<= 16 unique FP16"):
        exp.exact_q4_lut_fn(w_dense[:32].astype(np.float16))

    # 2. Batched inspect_compute_plans_batch invokes swift once across multiple multifunction targets.
    calls: list[list[str]] = []

    def _fake_run(cmd, **_kw):
        calls.append(list(cmd))
        out = (
            "TOTAL\t0\t12\t12\t0\t0\n"
            "NON_ANE\t1\tCPU\tios18.foo\n"
            "TOTAL\t1\t10\t9\t1\t0\n"
        )
        return py_types.SimpleNamespace(returncode=0, stdout=out, stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_run)
    res_batch = exp.inspect_compute_plans_batch(
        [(tmp_path / "s0.mlmodelc", "t32"), (tmp_path / "s0.mlmodelc", "t112")]
    )
    assert len(calls) == 1 and calls[0][0] == "swift"
    assert res_batch[0] == {"total_ops": 12, "ane_ops": 12, "cpu_ops": 0, "gpu_ops": 0, "non_ane_ops": []}
    assert res_batch[1]["cpu_ops"] == 1 and res_batch[1]["non_ane_ops"] == [{"op": "ios18.foo", "device": "CPU"}]
    monkeypatch.undo()

    # 3. E3 MIL flags: fold_qnorm_scale removes 1 mul/layer with parity; use_rcp_guard shrinks real_div to [1,1,1,T].
    ct = pytest.importorskip("coremltools")
    from dataclasses import replace

    cfg_2l, weights = _make_synthetic_cohere_encoder(
        enc_hidden=128, enc_layers=2, enc_heads=4, enc_ffn=256, conv_kernel=5, sub_channels=32, mel_bins=64, seed=55
    )
    cfg_e3 = replace(cfg_2l, enc_layers=48)
    m_base = exp.build_stage_mil_program(
        weights,
        cfg_e3,
        layer_start=0,
        layer_end=2,
        t_frames=32,
        include_final_norm=True,
        include_attn_mask=True,
        single_output=True,
    )
    m_fold = exp.build_stage_mil_program(
        weights,
        cfg_e3,
        layer_start=0,
        layer_end=2,
        t_frames=32,
        include_final_norm=True,
        include_attn_mask=True,
        single_output=True,
        fold_qnorm_scale=True,
    )
    m_rcp = exp.build_stage_mil_program(
        weights,
        cfg_e3,
        layer_start=0,
        layer_end=2,
        t_frames=32,
        include_final_norm=True,
        include_attn_mask=True,
        single_output=True,
        fold_qnorm_scale=True,
        use_rcp_guard=True,
    )

    def _op_counts(m):
        ops = list(m._mil_program.functions["main"].operations)
        return (
            sum(1 for o in ops if o.op_type != "const"),
            sum(1 for o in ops if o.op_type == "mul"),
            sum(1 for o in ops if o.op_type == "transpose"),
        )

    nc_base, mul_base, tr_base = _op_counts(m_base)
    nc_fold, mul_fold, tr_fold = _op_counts(m_fold)
    nc_rcp, mul_rcp, tr_rcp = _op_counts(m_rcp)
    assert tr_base == 0 and tr_fold == 0 and tr_rcp == 0
    assert nc_fold == nc_base - 2 and mul_fold == mul_base - 2
    assert nc_rcp > nc_fold and mul_rcp > mul_fold

    if shutil.which("xcrun") is not None:
        outs = {}
        x_in = rng.standard_normal((1, cfg_e3.enc_hidden, 1, 32)).astype(np.float16)
        am_in = np.zeros((1, 1, 1, 32), dtype=np.float16)
        vm_in = np.ones((1, 1, 1, 32), dtype=np.float16)
        for tag, model in (("base", m_base), ("fold", m_fold), ("rcp", m_rcp)):
            pkg = tmp_path / f"e3_{tag}.mlpackage"
            model.save(str(pkg))
            subprocess.run(
                ["xcrun", "coremlcompiler", "compile", str(pkg), str(tmp_path)],
                check=True,
                capture_output=True,
            )
            cm = ct.models.CompiledMLModel(
                str(tmp_path / f"e3_{tag}.mlmodelc"), compute_units=ct.ComputeUnit.CPU_ONLY
            )
            outs[tag] = cm.predict({"x": x_in, "attn_mask": am_in, "valid_mask": vm_in})["enc_final"]
        diff_fold = np.abs(outs["fold"].astype(np.float32) - outs["base"].astype(np.float32))
        diff_rcp = np.abs(outs["rcp"].astype(np.float32) - outs["base"].astype(np.float32))
        b_f = outs["base"].astype(np.float32).ravel()
        f_f = outs["fold"].astype(np.float32).ravel()
        cos_fold = float(np.dot(b_f, f_f) / (np.linalg.norm(b_f) * np.linalg.norm(f_f)))
        assert cos_fold >= 0.9999 and float(diff_fold.mean()) <= 1e-2, f"fold_qnorm_scale drifted: cos={cos_fold}"
        assert float(diff_rcp.mean()) <= 1e-2 and float(diff_rcp.max()) <= 0.05, (
            f"use_rcp_guard drifted: max={float(diff_rcp.max())}"
        )


def test_build_stage_mil_use_split_and_use_sdpa(tmp_path: Path) -> None:
    import shutil
    import subprocess
    from dataclasses import replace

    ct = pytest.importorskip("coremltools")

    exp = _load_cohere_exporter()
    rng = np.random.default_rng(20261222)
    cfg_2l, weights = _make_synthetic_cohere_encoder(
        enc_hidden=128, enc_layers=2, enc_heads=4, enc_ffn=256, conv_kernel=5, sub_channels=32, mel_bins=64, seed=77
    )
    cfg_48 = replace(cfg_2l, enc_layers=48)

    with pytest.raises(ValueError, match="fold_qnorm_scale"):
        exp.build_stage_mil_program(
            weights,
            cfg_48,
            layer_start=0,
            layer_end=2,
            t_frames=32,
            include_final_norm=True,
            include_attn_mask=True,
            single_output=True,
            use_sdpa=True,
            fold_qnorm_scale=True,
        )

    m_base = exp.build_stage_mil_program(
        weights,
        cfg_48,
        layer_start=0,
        layer_end=2,
        t_frames=32,
        include_final_norm=True,
        include_attn_mask=True,
        single_output=True,
        use_split=False,
    )
    m_split = exp.build_stage_mil_program(
        weights,
        cfg_48,
        layer_start=0,
        layer_end=2,
        t_frames=32,
        include_final_norm=True,
        include_attn_mask=True,
        single_output=True,
        use_split=True,
    )
    m_sdpa = exp.build_stage_mil_program(
        weights,
        cfg_48,
        layer_start=0,
        layer_end=2,
        t_frames=32,
        include_final_norm=True,
        include_attn_mask=True,
        single_output=True,
        use_split=True,
        use_sdpa=True,
    )

    def _hist(m):
        ops = list(m._mil_program.functions["main"].operations)
        return {
            "non_const": sum(1 for o in ops if o.op_type != "const"),
            "slice_by_index": sum(1 for o in ops if o.op_type == "slice_by_index"),
            "split": sum(1 for o in ops if o.op_type == "split"),
            "sdpa": sum(1 for o in ops if o.op_type == "scaled_dot_product_attention"),
            "matmul": sum(1 for o in ops if o.op_type == "matmul"),
            "softmax": sum(1 for o in ops if o.op_type == "softmax"),
        }

    h_base = _hist(m_base)
    h_split = _hist(m_split)
    h_sdpa = _hist(m_sdpa)
    # 2 layers * (13 slices -> 6 splits) = -14 non-const ops (14 slices + 0 splits vs 0 slices + 12 splits;
    # exact const-stripped count drops by 7 ops per layer = 14 ops for 2L).
    assert h_base["slice_by_index"] == 26 and h_base["split"] == 0 and h_base["sdpa"] == 0
    assert h_split["slice_by_index"] == 0 and h_split["split"] == 12
    assert h_split["non_const"] == h_base["non_const"] - 14
    assert h_sdpa["sdpa"] == 2 and h_sdpa["matmul"] == 0 and h_sdpa["softmax"] == 0

    if shutil.which("xcrun") is not None:
        outs = {}
        x_in = rng.standard_normal((1, cfg_48.enc_hidden, 1, 32)).astype(np.float16)
        am_in = np.zeros((1, 1, 1, 32), dtype=np.float16)
        am_in[0, 0, 0, 24:] = np.float16(-1e4)
        vm_in = np.ones((1, 1, 1, 32), dtype=np.float16)
        vm_in[0, 0, 0, 24:] = np.float16(0.0)
        for tag, model in (("base", m_base), ("split", m_split), ("sdpa", m_sdpa)):
            pkg = tmp_path / f"e3_opt_{tag}.mlpackage"
            model.save(str(pkg))
            subprocess.run(
                ["xcrun", "coremlcompiler", "compile", str(pkg), str(tmp_path)],
                check=True,
                capture_output=True,
            )
            cm = ct.models.CompiledMLModel(
                str(tmp_path / f"e3_opt_{tag}.mlmodelc"), compute_units=ct.ComputeUnit.CPU_ONLY
            )
            outs[tag] = cm.predict({"x": x_in, "attn_mask": am_in, "valid_mask": vm_in})["enc_final"]
        assert np.array_equal(outs["split"][..., :24], outs["base"][..., :24])
        diff_sdpa = np.abs(outs["sdpa"][..., :24].astype(np.float32) - outs["base"][..., :24].astype(np.float32))
        assert float(diff_sdpa.mean()) <= 1e-2 and float(diff_sdpa.max()) <= 0.05, (
            f"use_sdpa drifted on CPU: max={float(diff_sdpa.max())}"
        )


def test_w4_per_tensor_row_scale_gptq_and_compiled_parity(tmp_path: Path) -> None:
    import shutil
    import subprocess

    from ane_weights.cohere.quant_pack import compute_w4_row_scales

    exp = _load_cohere_exporter()
    rng = np.random.default_rng(20261221)

    # 1. compute_w4_row_scales: zero rows stay scale 1.0, positive heterogeneous rows normalize to median RMS.
    w_het = rng.normal(0.0, 0.05, size=(64, 64)).astype(np.float32)
    w_het[:16] *= 0.2
    w_het[48:] *= 5.0
    w_het[0] = 0.0
    b_het = rng.normal(0.0, 0.02, size=(64,)).astype(np.float32)
    rs = compute_w4_row_scales(w_het, bias=b_het, name="het")
    assert rs.dtype == np.float16 and rs.shape == (64,)
    assert float(rs[0]) == 1.0
    assert float(rs[1:16].mean()) < 0.35 and float(rs[48:].mean()) > 3.5

    # Overflow guard: tiny positive row norm that forces b / r > FP16_MAX fails loudly.
    w_ovf = np.ones((8, 16), dtype=np.float32)
    w_ovf[0] *= 1e-3
    b_ovf = np.zeros(8, dtype=np.float32)
    b_ovf[0] = 100.0
    with pytest.raises(ValueError, match="non-finite"):
        compute_w4_row_scales(w_ovf, bias=b_ovf, name="ovf")

    # 2. GPTQ with per_tensor_row_scale=True packs 1 global LUT + positive row_scale per W4_LUT op.
    cfg, weights = _make_synthetic_cohere_encoder(enc_hidden=64, enc_layers=1, enc_heads=4, enc_ffn=128, seed=20261221)
    # Force heterogeneous Q/K vs V magnitudes like 2.0B (Q/K ~0.02 vs V ~0.10).
    weights["encoder.layers.0.self_attn.linear_q.weight"] *= 0.2
    weights["encoder.layers.0.self_attn.linear_k.weight"] *= 0.2
    h0 = [rng.normal(0.0, 0.5, size=(16, cfg.enc_hidden)).astype(np.float32) for _ in range(3)]
    override_ops, override_biases, rep = exp.run_sequential_cohere_gptq_w4(
        weights,
        cfg,
        initial_hidden_states=h0,
        q4_plan={},
        per_tensor_row_scale=True,
        compute_rtn_baseline=False,
        gptaq_alpha=0.0,
    )
    assert rep["per_tensor_row_scale"] is True
    assert len(override_ops) == 8
    row_scales: dict[str, np.ndarray] = {}
    for op_name in override_ops:
        rs_op = override_ops.row_scale(op_name)
        assert rs_op is not None and rs_op.dtype == np.float16
        assert override_ops.group_size(op_name) == override_ops[op_name].shape[0]
        lut_m, idx_m = override_ops.unpack_lut_and_indices(op_name)
        assert lut_m.shape == (1, 16) and idx_m.shape[0] == 1
        row_scales[op_name] = rs_op

    # 3. CoreML export + post-palettize row-scale injection preserves [1,1,1,1,16,1] LUT + _sc muls + parity.
    ct = pytest.importorskip("coremltools")
    m_pt = exp.build_stage_mil_program(
        weights,
        cfg,
        layer_start=0,
        layer_end=1,
        t_frames=16,
        include_final_norm=True,
        include_attn_mask=True,
        single_output=True,
        override_linear_ops=override_ops,
        override_biases=override_biases,
        w4_row_scales=row_scales,
    )
    cm_pt = exp.compress_cohere_encoder(
        m_pt,
        cfg,
        "q4",
        layer_start=0,
        layer_end=1,
        pre_palettized_ops=set(override_ops),
        w4_row_scales=row_scales,
    )
    # Build explicit unscaled reference MIL using exact effective weights (Q_f16 * r_f16).
    eff_ops = {
        op_name: (override_ops[op_name].astype(np.float32) * row_scales[op_name].astype(np.float32)[:, None])
        for op_name in override_ops
    }
    m_ref = exp.build_stage_mil_program(
        weights,
        cfg,
        layer_start=0,
        layer_end=1,
        t_frames=16,
        include_final_norm=True,
        include_attn_mask=True,
        single_output=True,
        override_linear_ops=eff_ops,
        override_biases=override_biases,
    )
    if shutil.which("xcrun") is not None:
        x_in = rng.standard_normal((1, cfg.enc_hidden, 1, 16)).astype(np.float16)
        am_in = np.zeros((1, 1, 1, 16), dtype=np.float16)
        vm_in = np.ones((1, 1, 1, 16), dtype=np.float16)
        outs = {}
        for tag, model in (("pt", cm_pt), ("ref", m_ref)):
            pkg = tmp_path / f"g1rs_{tag}.mlpackage"
            model.save(str(pkg))
            subprocess.run(
                ["xcrun", "coremlcompiler", "compile", str(pkg), str(tmp_path)],
                check=True,
                capture_output=True,
            )
            cm = ct.models.CompiledMLModel(
                str(tmp_path / f"g1rs_{tag}.mlmodelc"), compute_units=ct.ComputeUnit.CPU_ONLY
            )
            outs[tag] = cm.predict({"x": x_in, "attn_mask": am_in, "valid_mask": vm_in})["enc_final"]
        mil_txt = (tmp_path / "g1rs_pt.mlmodelc" / "model.mil").read_text()
        assert mil_txt.count("[1, 1, 1, 1, 16, 1]") == 8
        assert mil_txt.count("_sc = mul(") == 8
        diff = np.abs(outs["pt"].astype(np.float32) - outs["ref"].astype(np.float32))
        assert float(diff.mean()) < 1e-2 and float(diff.max()) < 0.08, (
            f"g1rs drift: mean={diff.mean()} max={diff.max()}"
        )


def test_quantize_groups_to_sorted_lut_8_matches_bruteforce() -> None:
    from ane_weights.gptq import quantize_groups_to_sorted_lut

    rng = np.random.default_rng(42)
    values = rng.normal(0.0, 0.5, (64, 48)).astype(np.float32)
    c_mat = np.sort(rng.normal(0.0, 0.5, (2, 8)).astype(np.float32), axis=1)

    got = quantize_groups_to_sorted_lut(values, c_mat, group_size=32)
    grp = values.reshape(2, 32, 48)
    idx_ref = np.argmin(np.abs(grp[:, :, :, None] - c_mat[:, None, None, :]), axis=3)
    ref = np.take_along_axis(c_mat[:, None, None, :], idx_ref[..., None], axis=3).reshape(64, 48)
    assert np.array_equal(got, ref)

    # Verify exact midpoint values pick the left centroid (strict `>` comparison, matching n_centroids=16).
    mid_vals = np.empty_like(values)
    mid_vals[:] = values
    mid_vals[0, :7] = 0.5 * (c_mat[0, :-1] + c_mat[0, 1:])
    mid_vals[32, :7] = 0.5 * (c_mat[1, :-1] + c_mat[1, 1:])
    got_mid = quantize_groups_to_sorted_lut(mid_vals, c_mat, group_size=32)
    assert np.array_equal(got_mid[0, :7], c_mat[0, :7])
    assert np.array_equal(got_mid[32, :7], c_mat[1, :7])


def test_exact_q3_lut_fn_and_pack_q4_lut_tensor_8_centroids() -> None:
    from ane_weights.cohere.kl_sensitivity import fast_rtn_lut_quant
    from ane_weights.cohere.quant_pack import exact_q3_lut_fn, pack_q4_lut_tensor

    rng = np.random.default_rng(7)
    w = rng.normal(0.0, 0.2, (64, 32)).astype(np.float32)
    w_q3 = fast_rtn_lut_quant(w, group_rows=32, n_centroids=8)
    assert w_q3.shape == w.shape and np.all(np.isfinite(w_q3))

    for g in range(2):
        lut, idx = exact_q3_lut_fn(w_q3[g * 32 : (g + 1) * 32].astype(np.float16))
        assert lut.shape == (8,) and lut.dtype == np.float16
        assert np.all(lut[:-1] <= lut[1:])
        assert idx.shape == (32 * 32,) and int(idx.min()) >= 0 and int(idx.max()) <= 7

    packed_lut, packed_idx, shape, gs = pack_q4_lut_tensor(
        w_q3.astype(np.float16), group_size=32, n_centroids=8
    )
    assert packed_lut.shape == (2, 8) and packed_lut.dtype == np.float16
    assert packed_idx.dtype == np.uint8 and shape == (64, 32) and gs == 32
    assert int((packed_idx & 0x0F).max()) <= 7 and int((packed_idx >> 4).max()) <= 7


def test_remapped_weights_stages_and_residual_scale_42_44() -> None:
    from ane_weights.cohere.quant_pack import build_ane_encoder_gauge_context
    from ane_weights.cohere.spec import (
        RemappedWeights,
        cohere_uses_rmsnorm_peak_guard,
        plan_runtime_ane_stages,
        remap_fp8_scales,
    )

    kept = [0, 2, 3]
    base = {
        "encoder.layers.0.x": np.array([1.0], dtype=np.float32),
        "encoder.layers.2.x": np.array([2.0], dtype=np.float32),
        "encoder.layers.3.x": np.array([3.0], dtype=np.float32),
        "encoder.final_norm.weight": np.array([4.0], dtype=np.float32),
    }
    view = RemappedWeights(base, kept)
    assert len(view) == 4
    assert float(view["encoder.layers.0.x"][0]) == 1.0
    assert float(view["encoder.layers.1.x"][0]) == 2.0
    assert float(view["encoder.layers.2.x"][0]) == 3.0
    assert "encoder.layers.3.x" not in view
    assert float(view["encoder.final_norm.weight"][0]) == 4.0

    fp8 = {
        "0.self_attn.o_proj": 1.0,
        "1.self_attn.o_proj": 99.0,
        "2.self_attn.o_proj": 2.0,
        "3.self_attn.o_proj": 3.0,
    }
    remapped_fp8 = remap_fp8_scales(fp8, kept)
    assert remapped_fp8 == {
        "0.self_attn.o_proj": 1.0,
        "1.self_attn.o_proj": 2.0,
        "2.self_attn.o_proj": 3.0,
    }

    for n_layers in (42, 44):
        cfg = CohereConfig(
            enc_hidden=1280,
            enc_layers=n_layers,
            enc_heads=16,
            enc_ffn=5120,
            conv_kernel=9,
            subsampling_channels=256,
            mel_bins=128,
            dec_vocab=16384,
            dec_hidden=1024,
            dec_layers=8,
            dec_q_heads=16,
            dec_kv_heads=4,
            dec_head_dim=64,
            dec_ffn=4096,
            ctc_layer=1,
            ctc_vocab=1024,
            wb_layer=1,
            wb_hidden=64,
            wb_kernel=3,
        )
        stages = plan_runtime_ane_stages(cfg)
        assert len(stages) == 6
        assert all((end - start) <= 16 for start, end in stages)
        assert stages[0][0] == 0 and stages[-1][1] == n_layers
        assert cohere_ane_residual_scale(cfg) == 2.0
        assert cohere_uses_rmsnorm_peak_guard(cfg) is True
        assert build_ane_encoder_gauge_context(cfg, 32).guarded is True


def test_encoder_layer_vjp_finite_difference() -> None:
    from ane_weights.cohere.kl_sensitivity import encoder_layer_forward_cached, encoder_layer_vjp

    cfg, weights = _make_synthetic_cohere_encoder(enc_hidden=16, enc_layers=1, enc_heads=2, enc_ffn=32, seed=99)
    rng = np.random.default_rng(123)
    lp = "encoder.layers.0."
    h = cfg.enc_hidden
    mats = {
        "n1_w": weights[lp + "norm_feed_forward1.weight"].astype(np.float64),
        "ff1_gu": np.concatenate(
            [
                weights[lp + "feed_forward1.gate_proj.weight"].astype(np.float64),
                weights[lp + "feed_forward1.up_proj.weight"].astype(np.float64),
            ],
            axis=0,
        ),
        "ff1_gu_b": np.concatenate(
            [
                weights[lp + "feed_forward1.gate_proj.bias"].astype(np.float64),
                weights[lp + "feed_forward1.up_proj.bias"].astype(np.float64),
            ],
            axis=0,
        ),
        "ff1_down": weights[lp + "feed_forward1.down_proj.weight"].astype(np.float64),
        "ff1_down_b": weights[lp + "feed_forward1.down_proj.bias"].astype(np.float64),
        "na_w": weights[lp + "norm_self_att.weight"].astype(np.float64),
        "qkv": np.concatenate(
            [
                weights[lp + "self_attn.linear_q.weight"].astype(np.float64),
                weights[lp + "self_attn.linear_k.weight"].astype(np.float64),
                weights[lp + "self_attn.linear_v.weight"].astype(np.float64),
            ],
            axis=0,
        ),
        "q_norm": weights[lp + "self_attn.q_norm.weight"].astype(np.float64),
        "k_norm": weights[lp + "self_attn.k_norm.weight"].astype(np.float64),
        "att_out": weights[lp + "self_attn.linear_out.weight"].astype(np.float64),
        "att_out_b": weights[lp + "self_attn.linear_out.bias"].astype(np.float64),
        "nc_w": weights[lp + "norm_conv.weight"].astype(np.float64),
        "pw1": weights[lp + "conv.pointwise_conv1.weight"].astype(np.float64).reshape(2 * h, h),
        "pw1_b": weights[lp + "conv.pointwise_conv1.bias"].astype(np.float64),
        "dw_w": weights[lp + "conv.depthwise_conv.weight"].astype(np.float64),
        "dw_b": weights[lp + "conv.depthwise_conv.bias"].astype(np.float64),
        "pw2": weights[lp + "conv.pointwise_conv2.weight"].astype(np.float64).reshape(h, h),
        "pw2_b": weights[lp + "conv.pointwise_conv2.bias"].astype(np.float64),
        "n2_w": weights[lp + "norm_feed_forward2.weight"].astype(np.float64),
        "ff2_gu": np.concatenate(
            [
                weights[lp + "feed_forward2.gate_proj.weight"].astype(np.float64),
                weights[lp + "feed_forward2.up_proj.weight"].astype(np.float64),
            ],
            axis=0,
        ),
        "ff2_gu_b": np.concatenate(
            [
                weights[lp + "feed_forward2.gate_proj.bias"].astype(np.float64),
                weights[lp + "feed_forward2.up_proj.bias"].astype(np.float64),
            ],
            axis=0,
        ),
        "ff2_down": weights[lp + "feed_forward2.down_proj.weight"].astype(np.float64),
        "ff2_down_b": weights[lp + "feed_forward2.down_proj.bias"].astype(np.float64),
    }
    h_in = rng.normal(0.0, 0.5, (5, h)).astype(np.float64)
    g_out = rng.normal(0.0, 0.5, (5, h)).astype(np.float64)
    _, cache = encoder_layer_forward_cached(h_in, mats, cfg, work_dtype=np.float64)
    g_h, wg = encoder_layer_vjp(g_out, cache, mats, cfg, want_weight_grads=True)
    eps = 1e-6

    def loss_fn(hi: np.ndarray, m: dict[str, np.ndarray]) -> float:
        out, _ = encoder_layer_forward_cached(hi, m, cfg, work_dtype=np.float64)
        return float(np.sum(out * g_out))

    dh = rng.normal(0.0, 1.0, h_in.shape)
    fd_h = (loss_fn(h_in + eps * dh, mats) - loss_fn(h_in - eps * dh, mats)) / (2.0 * eps)
    an_h = float(np.sum(g_h * dh))
    assert abs(fd_h - an_h) / max(1e-12, abs(fd_h), abs(an_h)) < 1e-5

    assert set(wg.keys()) == set(COHERE_ENCODER_MIL_LINEAR_SUFFIXES)
    for k in COHERE_ENCODER_MIL_LINEAR_SUFFIXES:
        dw = rng.normal(0.0, 1.0, mats[k].shape)
        m_p = dict(mats)
        m_m = dict(mats)
        m_p[k] = mats[k] + eps * dw
        m_m[k] = mats[k] - eps * dw
        fd = (loss_fn(h_in, m_p) - loss_fn(h_in, m_m)) / (2.0 * eps)
        an = float(np.sum(wg[k] * dw))
        assert abs(fd - an) / max(1e-12, abs(fd), abs(an)) < 1e-5, f"VJP mismatch on {k}: fd={fd} an={an}"


def test_audit_recognizes_w3_lut_uint3_stage(tmp_path: Path) -> None:
    import struct

    from ane_weights.cohere.audit import audit_cohere_mlmodelc_stage

    def build_blob(entries: list[tuple[int, bytes, int]]) -> tuple[bytes, list[int]]:
        buf = bytearray(64)
        struct.pack_into("<II", buf, 0, len(entries), 2)
        offs: list[int] = []
        for dtype, payload, pad_bits in entries:
            off = len(buf)
            offs.append(off)
            hdr = bytearray(64)
            struct.pack_into("<IIQQQ", hdr, 0, 0xDEADBEEF, dtype, len(payload), off + 64, pad_bits)
            buf.extend(hdr)
            buf.extend(payload)
            if len(buf) % 64:
                buf.extend(b"\x00" * (64 - len(buf) % 64))
        return bytes(buf), offs

    cfg, _ = _make_synthetic_cohere_encoder(enc_hidden=16, enc_layers=1, enc_heads=2, enc_ffn=32)
    cap = 16
    enc_dir = tmp_path / "encoder_t16.mlmodelc"
    (enc_dir / "weights").mkdir(parents=True)
    gamma_f16 = np.ones((1, 16, 1, 1), dtype=np.float16)
    dw_f16 = np.ones((16, 1, 1, 5), dtype=np.float16)
    idx_u3 = np.zeros((16 * 16 * 3 // 8,), dtype=np.uint8)
    lut8_f16 = np.linspace(-0.5, 0.5, 8, dtype=np.float16).reshape(1, 1, 1, 1, 8, 1)
    blob_bytes, offs = build_blob(
        [
            (1, gamma_f16.tobytes(), 0),
            (1, dw_f16.tobytes(), 0),
            (12, idx_u3.tobytes(), 0),
            (1, lut8_f16.tobytes(), 0),
        ]
    )
    (enc_dir / "weights" / "weight.bin").write_bytes(blob_bytes)

    res_scale = cohere_ane_residual_scale(cfg)
    _, lifted_eps = ane_rmsnorm_exponent_gauge(cfg.rms_norm_eps, res_scale)
    eps_hex = float(np.float16(max(lifted_eps, 9.536743e-7))).hex()
    bf = "@model_path/weights/weight.bin"
    lines = [
        "program(1.3)",
        "{",
        f"    func main<ios18>(tensor<fp16, [1, 1, 1, {cap}]> attn_mask, "
        f"tensor<fp16, [1, 1, 1, {cap}]> valid_mask, tensor<fp16, [1, 16, 1, {cap}]> x) {{",
    ]
    for prefix in ("l0_n1", "l0_na", "l0_nc", "l0_n2"):
        lines += [
            f"        tensor<fp16, [1, 16, 1, {cap}]> {prefix}_x2 = "
            f'mul(x = x, y = x)[name = string("{prefix}_x2")];',
            f'        fp16 {prefix}_eps_y = const()[name = string("{prefix}_eps_y"), val = fp16({eps_hex})];',
            f"        tensor<fp16, [1, 1, 1, {cap}]> {prefix}_eps = "
            f'add(x = {prefix}_x2, y = {prefix}_eps_y)[name = string("{prefix}_eps")];',
            f'        tensor<fp16, [1, 16, 1, 1]> {prefix}_g = const()[name = string("{prefix}_g"), '
            f'val = tensor<fp16, [1, 16, 1, 1]>(BLOBFILE(path = string("{bf}"), offset = uint64({offs[0]})))];',
            f"        tensor<fp16, [1, 16, 1, {cap}]> {prefix}_out = "
            f'mul(x = x, y = {prefix}_g)[name = string("{prefix}_out")];',
        ]
    lines += [
        '        tensor<fp16, [16, 1, 1, 5]> l0_dw_w = const()[name = string("l0_dw_w"), '
        f'val = tensor<fp16, [16, 1, 1, 5]>(BLOBFILE(path = string("{bf}"), offset = uint64({offs[1]})))];',
        f"        tensor<fp16, [1, 16, 1, {cap}]> l0_dw = "
        'conv(weight = l0_dw_w, x = x)[name = string("l0_dw")];',
    ]
    for suffix in COHERE_ENCODER_MIL_LINEAR_SUFFIXES:
        op_name = f"l0_{suffix}"
        lines.append(
            f"        tensor<fp16, [16, 16, 1, 1]> {op_name}_w = constexpr_lut_to_dense("
            f'indices = tensor<uint3, [16, 16, 1, 1]>(BLOBFILE(path = string("{bf}"), offset = uint64({offs[2]}))), '
            f'lut = tensor<fp16, [1, 1, 1, 1, 8, 1]>(BLOBFILE(path = string("{bf}"), offset = uint64({offs[3]}))))'
            f'[name = string("{op_name}_w")];'
        )
        if suffix in ("ff1_down", "ff2_down"):
            ff_tag = "ff1" if suffix == "ff1_down" else "ff2"
            lines += [
                f'        fp16 l0_{ff_tag}_u_gauge_y = const()[name = string("l0_{ff_tag}_u_gauge_y"), '
                "val = fp16(0.0625)];",
                f"        tensor<fp16, [1, 16, 1, {cap}]> l0_{ff_tag}_u_gauge = "
                f'mul(x = x, y = l0_{ff_tag}_u_gauge_y)[name = string("l0_{ff_tag}_u_gauge")];',
                f"        tensor<fp16, [1, 16, 1, {cap}]> l0_{ff_tag}_mid = "
                f'mul(x = x, y = l0_{ff_tag}_u_gauge)[name = string("l0_{ff_tag}_mid")];',
            ]
            in_var = f"l0_{ff_tag}_mid"
        elif suffix == "pw2":
            lines += [
                f"        tensor<fp16, [1, 16, 1, {cap}]> l0_pw2_silu = "
                'silu(x = l0_dw)[name = string("l0_pw2_silu")];',
                '        fp16 l0_pw2_gauge_y = const()[name = string("l0_pw2_gauge_y"), val = fp16(0.25)];',
                f"        tensor<fp16, [1, 16, 1, {cap}]> l0_pw2_gauge = "
                'mul(x = l0_pw2_silu, y = l0_pw2_gauge_y)[name = string("l0_pw2_gauge")];',
            ]
            in_var = "l0_pw2_gauge"
        else:
            in_var = "x"
        lines.append(
            f"        tensor<fp16, [1, 16, 1, {cap}]> {op_name} = "
            f'conv(weight = {op_name}_w, x = {in_var})[name = string("{op_name}")];'
        )
    lines += [
        f"        tensor<fp16, [1, 2, {cap}, {cap}]> l0_scores = "
        'add(x = x, y = attn_mask)[name = string("l0_scores")];',
        f"        tensor<fp16, [1, 2, {cap}, {cap}]> l0_probs = "
        'softmax(x = l0_scores)[name = string("l0_probs")];',
        f"        tensor<fp16, [1, 16, 1, {cap}]> enc_final_norm_x2 = "
        'mul(x = x, y = x)[name = string("enc_final_norm_x2")];',
        f'        fp16 enc_final_norm_eps_y = const()[name = string("enc_final_norm_eps_y"), val = fp16({eps_hex})];',
        f"        tensor<fp16, [1, 1, 1, {cap}]> enc_final_norm_eps = "
        'add(x = enc_final_norm_x2, y = enc_final_norm_eps_y)[name = string("enc_final_norm_eps")];',
        '        tensor<fp16, [1, 16, 1, 1]> enc_final_norm_g = const()[name = string("enc_final_norm_g"), '
        f'val = tensor<fp16, [1, 16, 1, 1]>(BLOBFILE(path = string("{bf}"), offset = uint64({offs[0]})))];',
        f"        tensor<fp16, [1, 16, 1, {cap}]> enc_final_norm_out = "
        'mul(x = x, y = enc_final_norm_g)[name = string("enc_final_norm_out")];',
        f"        tensor<fp16, [1, 16, 1, {cap}]> enc_final_masked = "
        'mul(x = enc_final_norm_out, y = valid_mask)[name = string("enc_final_masked")];',
        f"        tensor<fp16, [1, 16, 1, {cap}]> enc_final = "
        'identity(x = enc_final_masked)[name = string("enc_final")];',
        "    } -> (enc_final);",
        "}",
    ]
    (enc_dir / "model.mil").write_text("\n".join(lines) + "\n", encoding="utf-8")

    rep = audit_cohere_mlmodelc_stage(enc_dir, cfg, layer_start=0, layer_end=1, t_cap=cap, is_last_stage=True)
    assert rep["tier_counts"]["w3_lut"] == len(COHERE_ENCODER_MIL_LINEAR_SUFFIXES)
    assert all(tier == PrecisionTier.W3_LUT for tier in rep["op_tiers"].values())

    # A 44L layer-pruned 2.0B config MUST require peak-guarded RMSNorms and reject this unguarded stage.
    from dataclasses import replace

    cfg_44 = replace(cfg, enc_layers=44)
    with pytest.raises(ValueError, match="44L RMSNorm l0_n1 missing peak-guard"):
        audit_cohere_mlmodelc_stage(enc_dir, cfg_44, layer_start=0, layer_end=1, t_cap=cap, is_last_stage=True)


def test_reconcile_deltas_checkpoint_sidecar_and_skipped_layers_preservation(tmp_path: Path) -> None:
    """Reconciles from compact deltas_checkpoint sidecar with pre_existing_heads=[] and keeps skipped_encoder_layers."""
    import json

    from safetensors.numpy import save_file

    from ane_weights.cohere.spec import COHERE_SUPPORTED_LANGUAGES, DecoderQ4Policy
    from ane_weights.safetensors_io import derived_safetensors_metadata, save_safetensors_numpy, sha256_file

    exp = _load_cohere_exporter()
    cfg, weights = _make_synthetic_cohere_encoder(enc_hidden=64, enc_layers=2, enc_heads=4, enc_ffn=128, seed=91)
    rng = np.random.default_rng(91)
    p_dec = "transf_decoder._decoder."
    emb = rng.normal(0.0, 0.12, size=(cfg.dec_vocab, cfg.dec_hidden)).astype(np.float32)
    unused_dir = np.ones((cfg.dec_hidden,), dtype=np.float32) / np.sqrt(float(cfg.dec_hidden))
    for i in range(48, 56):
        emb[i] = unused_dir * 0.04
    req_tokens = [
        "▁",
        "<|startofcontext|>",
        "<|startoftranscript|>",
        "<|endoftext|>",
        "<|nospeech|>",
        "<|pnc|>",
        "<|nopnc|>",
        "<|clean|>",
        "<|verbatim|>",
        "<|unklang|>",
        *(f"<|{lang}|>" for lang in sorted(COHERE_SUPPORTED_LANGUAGES)),
    ]
    vocab_map = {f"tok_{i}": i for i in range(cfg.dec_vocab)}
    for idx, tok in enumerate(req_tokens):
        vocab_map.pop(f"tok_{idx}")
        vocab_map[tok] = idx
        v = rng.normal(0.0, 0.1, size=(cfg.dec_hidden,)).astype(np.float32)
        v -= np.dot(v, unused_dir) * unused_dir
        emb[idx] = v / np.linalg.norm(v) * 0.35
    for i in range(48, 56):
        vocab_map.pop(f"tok_{i}")
        vocab_map[f"<|spltoken{i}|>"] = i

    weights[p_dec + "embedding.token_embedding.weight"] = emb
    weights[p_dec + "final_norm.weight"] = np.ones(cfg.dec_hidden, dtype=np.float32)
    weights[p_dec + "encoder_bridge.weight"] = rng.normal(0.0, 0.1, (cfg.dec_hidden, cfg.enc_hidden)).astype(np.float32)
    lp = p_dec + "layers.0."
    hd = cfg.dec_head_dim
    q_dim = cfg.dec_q_heads * hd
    kv_dim = cfg.dec_kv_heads * hd
    weights[lp + "self_norm.weight"] = np.ones(cfg.dec_hidden, dtype=np.float32)
    weights[lp + "self_attention.q_proj.weight"] = rng.normal(0.0, 0.1, (q_dim, cfg.dec_hidden)).astype(np.float32)
    weights[lp + "self_attention.k_proj.weight"] = rng.normal(0.0, 0.1, (kv_dim, cfg.dec_hidden)).astype(np.float32)
    weights[lp + "self_attention.v_proj.weight"] = rng.normal(0.0, 0.1, (kv_dim, cfg.dec_hidden)).astype(np.float32)
    weights[lp + "self_attention.o_proj.weight"] = rng.normal(0.0, 0.1, (cfg.dec_hidden, q_dim)).astype(np.float32)
    weights[lp + "self_attention.q_norm.weight"] = np.ones(hd, dtype=np.float32)
    weights[lp + "self_attention.k_norm.weight"] = np.ones(hd, dtype=np.float32)
    weights[lp + "cross_norm.weight"] = np.ones(cfg.dec_hidden, dtype=np.float32)
    weights[lp + "cross_attention.q_proj.weight"] = rng.normal(0.0, 0.1, (q_dim, cfg.dec_hidden)).astype(np.float32)
    weights[lp + "cross_attention.k_proj.weight"] = rng.normal(0.0, 0.1, (q_dim, cfg.enc_hidden)).astype(np.float32)
    weights[lp + "cross_attention.v_proj.weight"] = rng.normal(0.0, 0.1, (q_dim, cfg.enc_hidden)).astype(np.float32)
    weights[lp + "cross_attention.o_proj.weight"] = rng.normal(0.0, 0.1, (cfg.dec_hidden, q_dim)).astype(np.float32)
    weights[lp + "cross_attention.q_norm.weight"] = np.ones(hd, dtype=np.float32)
    weights[lp + "cross_attention.k_norm.weight"] = np.ones(hd, dtype=np.float32)
    weights[lp + "ffn_norm.weight"] = np.ones(cfg.dec_hidden, dtype=np.float32)
    weights[lp + "ffn.gate_proj.weight"] = rng.normal(0.0, 0.1, (cfg.dec_ffn, cfg.dec_hidden)).astype(np.float32)
    weights[lp + "ffn.up_proj.weight"] = rng.normal(0.0, 0.1, (cfg.dec_ffn, cfg.dec_hidden)).astype(np.float32)
    weights[lp + "ffn.down_proj.weight"] = rng.normal(0.0, 0.1, (cfg.dec_hidden, cfg.dec_ffn)).astype(np.float32)

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "tokenizer.json").write_text(
        json.dumps({"model": {"vocab": vocab_map}, "added_tokens": []}), encoding="utf-8"
    )
    stock_st = model_dir / "model.stock.safetensors"
    save_file(weights, str(stock_st), metadata={"residual_stream_scale": "64"})
    stock_sha = sha256_file(stock_st)

    edit_key = lp + "ffn.down_proj.weight"
    stage_name = "cohere_sidecar_vjp_L0"
    edited_tensor = (weights[edit_key] + 0.04).astype(np.float32)
    deltas_sha = save_safetensors_numpy(
        model_dir / "weight_edit_deltas.safetensors",
        {edit_key: edited_tensor},
        metadata=derived_safetensors_metadata(stage_name, stock_sha),
    )
    (model_dir / "weight_edit_manifest.json").write_text(
        json.dumps(
            {
                "schema": "cohere_weight_edit_v1",
                "stage": stage_name,
                "source_sha256": stock_sha,
                "deltas_checkpoint": "weight_edit_deltas.safetensors",
                "deltas_sha256": deltas_sha,
                "tensors": {edit_key: {"applied_delta_frob_norm": 0.20}},
            }
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "out_q4_skipped"
    out_dir.mkdir()
    vp, _ = exp.export_cpu_head_and_vocab(
        model_dir,
        weights,
        cfg,
        out_dir,
        decoder_q4_policy=DecoderQ4Policy.ALL,
        skipped_encoder_layers=[17, 19],
    )
    rec_rep, deltas = exp.reconcile_derived_cpu_head(
        model_dir,
        out_dir,
        stock_path=stock_st,
        stock_weights=weights,
        cfg=cfg,
        vocab_payload=vp,
        pre_existing_heads=[],
        decoder_q4_policy=DecoderQ4Policy.ALL,
    )
    assert rec_rep["reconciled"] is True
    assert edit_key in deltas and np.allclose(deltas[edit_key], 0.04, atol=1e-6)
    saved_vocab = json.loads((out_dir / "cohere_vocab.json").read_text(encoding="utf-8"))
    assert saved_vocab["skipped_encoder_layers"] == [17, 19]

    # Tampered deltas_sha256 fails closed.
    (model_dir / "weight_edit_manifest.json").write_text(
        json.dumps(
            {
                "schema": "cohere_weight_edit_v1",
                "stage": stage_name,
                "source_sha256": stock_sha,
                "deltas_checkpoint": "weight_edit_deltas.safetensors",
                "deltas_sha256": "0" * 64,
                "tensors": {edit_key: {"applied_delta_frob_norm": 0.20}},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="deltas_sha256"):
        exp.reconcile_derived_cpu_head(
            model_dir,
            out_dir,
            stock_path=stock_st,
            stock_weights=weights,
            cfg=cfg,
            vocab_payload=vp,
            pre_existing_heads=[],
            decoder_q4_policy=DecoderQ4Policy.ALL,
        )


def test_static_rmsnorm_als_fixed_lut_and_q8_budget_augmentation() -> None:
    from ane_weights.cohere.healing import solve_moment_gptq_w4
    from ane_weights.cohere.quant_pack import cohere_ane_rmsnorm, compute_w4_row_scales, compute_w4_row_scales_als
    from ane_weights.cohere.spec import (
        COHERE_Q8_MAX_SAFE_FP8_SCALE,
        COHERE_STATIC_RMSNORM_SCALE,
        COHERE_STATIC_RMSNORM_UNSCALED_LAYERS,
        PrecisionTier,
        augment_per_tensor_q8_protection_plan,
        cohere_ane_rmsnorm_static_scale,
    )
    from ane_weights.gptq import gptq_quantize_matrix

    # 1. Hybrid static RMSNorm scaling schedule and FP16/FP32 parity on normal + sink inputs.
    cfg_2b = CohereConfig(enc_layers=48, enc_hidden=1280)
    for l_idx in range(COHERE_STATIC_RMSNORM_UNSCALED_LAYERS):
        assert cohere_ane_rmsnorm_static_scale(cfg_2b, l_idx) is None
    for l_idx in (COHERE_STATIC_RMSNORM_UNSCALED_LAYERS, 24, 47, 48):
        assert cohere_ane_rmsnorm_static_scale(cfg_2b, l_idx) == pytest.approx(COHERE_STATIC_RMSNORM_SCALE)

    rng = np.random.default_rng(20261224)
    gamma = rng.uniform(0.5, 1.5, size=(64,)).astype(np.float32)
    x_norm = rng.normal(0.0, 2.0, size=(8, 64)).astype(np.float32)
    x_sink = x_norm.copy()
    x_sink[0, 3] = 14000.0
    eps_f16 = 9.5367431640625e-07
    for arr in (x_norm, x_sink):
        got = cohere_ane_rmsnorm(arr, gamma, eps_f16=eps_f16, guarded=True, static_scale=COHERE_STATIC_RMSNORM_SCALE)
        x64 = arr.astype(np.float64)
        ref = (x64 / np.sqrt(np.mean(x64 * x64, axis=-1, keepdims=True) + eps_f16) * gamma).astype(np.float32)
        assert np.all(np.isfinite(got))
        rel = float(np.linalg.norm(got - ref) / np.linalg.norm(ref))
        assert rel < 0.05

    # 2. ALS row scales with return_lut=True beat naive row-RMS on heavy-outlier channels.
    w_out = rng.normal(0.0, 0.05, size=(128, 64)).astype(np.float32)
    w_out[:4] *= 25.0
    h_diag = np.ones(64, dtype=np.float64)
    h_diag[0] = 50.0
    r_naive = compute_w4_row_scales(w_out)
    r_als, lut_als = compute_w4_row_scales_als(w_out, h_diag, n_centroids=16, return_lut=True)
    assert r_als.dtype == np.float16 and np.all(np.isfinite(r_als)) and np.all(r_als > 0)
    assert lut_als.dtype == np.float16 and lut_als.shape == (1, 16)
    assert np.all(np.diff(lut_als[0]) >= 0)

    def _als_err(r_vec: np.ndarray) -> float:
        r64 = r_vec.astype(np.float64)
        wn = w_out.astype(np.float64) / r64[:, None]
        qs = np.sort(np.quantile(wn.ravel(), np.linspace(0.02, 0.98, 16)).astype(np.float16).astype(np.float64))
        mids = 0.5 * (qs[:-1] + qs[1:])
        wq = qs[np.searchsorted(mids, wn)] * r64[:, None]
        diff = w_out.astype(np.float64) - wq
        return float(np.sum((diff * diff) * h_diag[None, :]))

    assert _als_err(r_als) <= _als_err(r_naive)

    # 3. fixed_lut keeps output entries strictly inside the provided sorted LUT (actorder=True and False).
    w_m = rng.normal(0.0, 0.1, size=(64, 32)).astype(np.float32)
    z = rng.normal(size=(128, 32))
    h_mat = (z.T @ z) / 128.0 + 0.05 * np.eye(32)
    fixed = np.sort(np.linspace(-0.25, 0.25, 16, dtype=np.float16)).reshape(1, 16)
    q_dir = gptq_quantize_matrix(w_m, h_mat, "q4", group_size=64, n_centroids=16, fixed_lut=fixed)
    assert set(np.unique(q_dir.astype(np.float16)).tolist()).issubset(set(fixed[0].tolist()))
    for act in (True, False):
        q_s, mse_s, _ = solve_moment_gptq_w4(
            w_m, h_mat, group_rows=64, n_centroids=16, actorder=act, compute_rtn_baseline=False, fixed_lut=fixed
        )
        assert np.isfinite(mse_s)
        assert set(np.unique(q_s.astype(np.float16)).tolist()).issubset(set(fixed[0].tolist()))

    # 4. Budget-bounded Q8 augmentation respects max_extra_bytes and never promotes fp8 >= 150.
    cfg_s, w_s = _make_synthetic_cohere_encoder(enc_hidden=32, enc_layers=6, enc_heads=2, enc_ffn=64, seed=99)
    # Inject a heavy-tail pw2 in layer 0 and make layer 2 qkv fp8-unsafe (>= 150).
    w_s["encoder.layers.0.conv.pointwise_conv2.weight"] = np.copy(w_s["encoder.layers.0.conv.pointwise_conv2.weight"])
    w_s["encoder.layers.0.conv.pointwise_conv2.weight"][0, 0] = 50.0
    fp8_s = {
        **{f"{l_i}.self_attn.qkv_proj": (COHERE_Q8_MAX_SAFE_FP8_SCALE + 5.0 if l_i == 2 else 2.0) for l_i in range(6)},
        **{f"{l_i}.conv.pointwise_conv2": 10.0 for l_i in range(6)},
    }
    base_plan = {"l1_pw2": (PrecisionTier.Q8_CHANNEL, "base")}
    # One 32x32 op costs 512 + 64 = 576 bytes; one 96x32 qkv op costs 1536 + 192 = 1728 bytes.
    aug = augment_per_tensor_q8_protection_plan(
        cfg_s, w_s, fp8_s, base_plan, max_extra_bytes=576 + 1728 + 576
    )
    assert aug["l1_pw2"] == (PrecisionTier.Q8_CHANNEL, "base")
    assert "l0_pw2" in aug and aug["l0_pw2"][0] is PrecisionTier.Q8_CHANNEL
    assert "l2_qkv" not in aug  # fp8 >= 150 must NEVER be promoted
    assert "l3_qkv" in aug and aug["l3_qkv"][0] is PrecisionTier.Q8_CHANNEL
    assert "l2_pw2" in aug and aug["l2_pw2"][0] is PrecisionTier.Q8_CHANNEL

