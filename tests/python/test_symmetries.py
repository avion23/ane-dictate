"""Tests for weight nullspace centering, Conv-BN / MHA gauges, and Fourier reflection analysis."""

from __future__ import annotations

import json
import math
import warnings
from pathlib import Path

import numpy as np
import pytest

from ane_weights.cli import main
from ane_weights.distill_ane import MuonHybridOptimizer
from ane_weights.fourier import (
    analyze_and_regularize_fourier_symmetry,
    reflection_symmetry_decomposition,
    rfft2_power_spectrum,
    rfft_power_spectrum,
)
from ane_weights.gauges import (
    _rows_q8_rel_l2_max,
    apply_residual_scale_gauge,
    balance_conv_bn_gauge,
    balance_mha_gauges,
    balance_pre_ln_columns,
    balance_residual_stream_gauge,
    center_joint_softmax_nullspace,
    center_residual_nullspace,
    fold_attention_value_bias,
    ln_variance_alpha_floor,
    residual_stream_alphas,
    rotate_mha_head_gauge,
    sort_q4_group_permutations,
    static_accumulator_certificate,
    zero_attention_key_bias,
)
from ane_weights.geometry import ane_q8_row_rel_l2, cosine_sim
from ane_weights.policy import (
    ANE_M2_ACC_LIMIT,
    LN_EPS_FP16,
    LN_MAX_EPS_OVER_MIN_VAR,
    LN_UNGUARDED_TARGET_SUM_X2,
    default_cache_dir,
)
from ane_weights.safetensors_io import load_safetensors_numpy, save_safetensors_numpy, sha256_file
from ane_weights.transforms import apply_fix_pipeline
from ane_weights.types import NORM_EPS, BalanceMode

MODEL_DIR = Path.home() / "Library/Application Support/ane-dictate/parakeet"
_LS_00_CACHED = default_cache_dir() / "librispeech_human/ls_00.wav"
LS_00_WAV = _LS_00_CACHED if _LS_00_CACHED.is_file() else Path(__file__).resolve().parents[1] / "fixtures/sample_en.wav"


def _layer_norm_np(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = NORM_EPS) -> np.ndarray:
    x32 = x.astype(np.float32)
    mean = np.mean(x32, axis=-1, keepdims=True)
    diff = x32 - mean
    var = np.mean(diff * diff, axis=-1, keepdims=True)
    return (diff / np.sqrt(var + np.float32(eps))) * w + b


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(-np.clip(x, -50.0, 50.0)))).astype(np.float32)


def _silu_np(x: np.ndarray) -> np.ndarray:
    return (x * _sigmoid_np(x)).astype(np.float32)


def _rel_shift_np(bd_full: np.ndarray, t: int) -> np.ndarray:
    b, h, _, _ = bd_full.shape
    zero_col = np.zeros((b, h, t, 1), dtype=bd_full.dtype)
    bd_pad = np.concatenate([zero_col, bd_full], axis=-1)
    bd_r1 = bd_pad.reshape(b, h, 2 * t, t)
    bd_s1 = bd_r1[:, :, 1:, :]
    bd_r2 = bd_s1.reshape(b, h, t, 2 * t - 1)
    return bd_r2[:, :, :, :t]


def _make_synthetic_fastconformer(
    *,
    num_layers: int = 3,
    d_model: int = 32,
    heads: int = 4,
    ff_dim: int = 64,
    kernel: int = 9,
    joint_dim: int = 24,
    vocab: int = 40,
    seed: int = 17,
) -> dict[str, np.ndarray]:
    """Builds a small synthetic FastConformer + Joint checkpoint with deliberate nullspace/gauge skew."""
    rng = np.random.default_rng(seed)
    head_dim = d_model // heads
    w: dict[str, np.ndarray] = {}

    # Pre-encode 2D convs (3x3 and 1x1) + out projection with non-zero channel mean.
    w["encoder.pre_encode.conv.0.weight"] = rng.normal(0.0, 0.2, size=(16, 3, 3, 1)).astype(np.float32)
    w["encoder.pre_encode.conv.2.weight"] = rng.normal(0.0, 0.2, size=(16, 3, 3, 1)).astype(np.float32)
    w["encoder.pre_encode.conv.3.weight"] = rng.normal(0.0, 0.2, size=(16, 1, 1, 16)).astype(np.float32)
    w["encoder.pre_encode.out.weight"] = (rng.normal(0.0, 0.15, size=(d_model, 64)) + 0.35).astype(np.float32)
    w["encoder.pre_encode.out.bias"] = (rng.normal(0.0, 0.1, size=(d_model,)) - 0.8).astype(np.float32)

    for i in range(num_layers):
        p = f"encoder.layers.{i}."
        for norm_name in ("norm_feed_forward1", "norm_self_att", "norm_conv", "norm_feed_forward2", "norm_out"):
            w[p + f"{norm_name}.weight"] = rng.uniform(0.6, 1.4, size=(d_model,)).astype(np.float32)
            bias_shift = 0.7 if (norm_name == "norm_out" and i == num_layers - 1) else -0.25
            w[p + f"{norm_name}.bias"] = (rng.normal(0.0, 0.1, size=(d_model,)) + bias_shift).astype(np.float32)

        w[p + "feed_forward1.linear1.weight"] = rng.normal(0.0, 0.12, size=(ff_dim, d_model)).astype(np.float32)
        w[p + "feed_forward1.linear2.weight"] = (rng.normal(0.0, 0.1, size=(d_model, ff_dim)) + 0.2).astype(np.float32)
        w[p + "feed_forward2.linear1.weight"] = rng.normal(0.0, 0.12, size=(ff_dim, d_model)).astype(np.float32)
        w[p + "feed_forward2.linear2.weight"] = (rng.normal(0.0, 0.1, size=(d_model, ff_dim)) - 0.15).astype(np.float32)

        # Deliberate Q/pos <-> K/pos and V <-> out imbalance across channels.
        g_qk = np.linspace(0.2, 5.0, d_model, dtype=np.float32)
        g_vo = np.linspace(0.15, 6.0, d_model, dtype=np.float32)
        w[p + "self_attn.linear_q.weight"] = (
            rng.normal(0.0, 0.15, size=(d_model, d_model)) * g_qk[:, None]
        ).astype(np.float32)
        w[p + "self_attn.linear_k.weight"] = (
            rng.normal(0.0, 0.15, size=(d_model, d_model)) / g_qk[:, None]
        ).astype(np.float32)
        w[p + "self_attn.linear_pos.weight"] = (
            rng.normal(0.0, 0.15, size=(d_model, d_model)) / g_qk[:, None]
        ).astype(np.float32)
        pos_shape = (heads, head_dim)
        w[p + "self_attn.pos_bias_u"] = (
            rng.normal(0.0, 0.1, size=pos_shape) * g_qk.reshape(pos_shape)
        ).astype(np.float32)
        w[p + "self_attn.pos_bias_v"] = (
            rng.normal(0.0, 0.1, size=pos_shape) * g_qk.reshape(pos_shape)
        ).astype(np.float32)
        w[p + "self_attn.linear_v.weight"] = (
            rng.normal(0.0, 0.15, size=(d_model, d_model)) * g_vo[:, None]
        ).astype(np.float32)
        w[p + "self_attn.linear_out.weight"] = (
            (rng.normal(0.0, 0.15, size=(d_model, d_model)) / g_vo[None, :]) + 0.12
        ).astype(np.float32)

        # Conformer conv with hot BN scales + ultra-even & ultra-odd kernels.
        pw1 = rng.normal(0.0, 0.18, size=(2 * d_model, 1, d_model)).astype(np.float32)
        dw = rng.normal(0.0, 0.25, size=(d_model, kernel, 1)).astype(np.float32)
        # Inject one ultra-even and one ultra-odd kernel in each layer.
        ev_base = np.array([0.1, -0.3, 0.5, 0.8, 1.2, 0.8, 0.5, -0.3, 0.1], dtype=np.float32)
        od_base = np.array([-0.4, 0.2, 0.7, 0.3, 0.0, -0.3, -0.7, -0.2, 0.4], dtype=np.float32)
        dw[0, :, 0] = ev_base + 0.005 * rng.normal(size=kernel).astype(np.float32)
        dw[1, :, 0] = od_base + 0.005 * rng.normal(size=kernel).astype(np.float32)

        bn_w = rng.uniform(0.5, 2.0, size=(d_model,)).astype(np.float32)
        bn_v = rng.uniform(0.3, 1.5, size=(d_model,)).astype(np.float32)
        # Make channels 0 and 2 hot (folded L1 > 200).
        bn_w[0] = 60.0
        bn_v[0] = 0.04
        bn_w[2] = 90.0
        bn_v[2] = 0.05

        w[p + "conv.pointwise_conv1.weight"] = pw1
        w[p + "conv.depthwise_conv.weight"] = dw
        w[p + "conv.batch_norm.weight"] = bn_w
        w[p + "conv.batch_norm.bias"] = rng.normal(0.0, 0.1, size=(d_model,)).astype(np.float32)
        w[p + "conv.batch_norm.running_mean"] = rng.normal(0.0, 0.2, size=(d_model,)).astype(np.float32)
        w[p + "conv.batch_norm.running_var"] = bn_v
        w[p + "conv.pointwise_conv2.weight"] = (rng.normal(0.0, 0.12, size=(d_model, 1, d_model)) - 0.18).astype(
            np.float32
        )

    w["joint.enc.weight"] = rng.normal(0.0, 0.12, size=(joint_dim, d_model)).astype(np.float32)
    w["joint.enc.bias"] = rng.normal(0.0, 0.05, size=(joint_dim,)).astype(np.float32)
    w["joint.pred.weight"] = rng.normal(0.0, 0.12, size=(joint_dim, joint_dim)).astype(np.float32)
    w["joint.pred.bias"] = rng.normal(0.0, 0.05, size=(joint_dim,)).astype(np.float32)
    w["joint.joint_net.2.weight"] = rng.normal(0.0, 0.15, size=(vocab, joint_dim)).astype(np.float32)
    w["joint.joint_net.2.bias"] = rng.normal(0.0, 0.05, size=(vocab,)).astype(np.float32)
    return w


_BIAS_KEYS: tuple[tuple[str, int], ...] = (
    ("feed_forward1.linear2.bias", 1),
    ("feed_forward2.linear2.bias", 1),
    ("self_attn.linear_q.bias", 1),
    ("self_attn.linear_k.bias", 1),
    ("self_attn.linear_v.bias", 1),
    ("self_attn.linear_out.bias", 1),
    ("self_attn.linear_pos.bias", 1),
    ("conv.pointwise_conv1.bias", 2),
    ("conv.depthwise_conv.bias", 1),
    ("conv.pointwise_conv2.bias", 1),
)


def _add_biases(w: dict[str, np.ndarray], *, num_layers: int = 3, d_model: int = 32, seed: int = 5) -> None:
    """Adds every optional NeMo bias (absent from parakeet-tdt-0.6b-v3) with a non-zero mean, in place."""
    rng = np.random.default_rng(seed)
    for i in range(num_layers):
        for suffix, mult in _BIAS_KEYS:
            w[f"encoder.layers.{i}.{suffix}"] = (rng.normal(0.0, 0.3, size=(mult * d_model,)) + 0.2).astype(np.float32)


def _forward_synthetic_fastconformer(
    w: dict[str, np.ndarray],
    x_sub_in: np.ndarray,
    x_pred: np.ndarray,
    *,
    num_layers: int = 3,
    heads: int = 4,
) -> np.ndarray:
    """Exact NumPy FP32 forward matching ParakeetMLX's FastConformer + Joint architecture.

    Optional biases (see _BIAS_KEYS) are applied where NeMo's Conformer applies them when the key is present.
    """

    def bias(key: str) -> np.ndarray | np.float32:
        return w.get(key, np.float32(0.0))

    b, t, _ = x_sub_in.shape
    d_model = w["encoder.pre_encode.out.weight"].shape[0]
    head_dim = d_model // heads
    kernel = w["encoder.layers.0.conv.depthwise_conv.weight"].shape[1]
    pad = (kernel - 1) // 2

    x = (x_sub_in @ w["encoder.pre_encode.out.weight"].T + w["encoder.pre_encode.out.bias"]).astype(np.float32)
    rng = np.random.default_rng(101)
    pos = (rng.normal(0.0, 1.0, size=(1, 2 * t - 1, d_model)) / math.sqrt(head_dim)).astype(np.float32)

    for i in range(num_layers):
        p = f"encoder.layers.{i}."
        # 1. FF1
        h1 = _layer_norm_np(x, w[p + "norm_feed_forward1.weight"], w[p + "norm_feed_forward1.bias"])
        d_ff1 = _silu_np(h1 @ w[p + "feed_forward1.linear1.weight"].T) @ (
            w[p + "feed_forward1.linear2.weight"].T * np.float32(0.5)
        ) + np.float32(0.5) * bias(p + "feed_forward1.linear2.bias")
        x1 = (x + d_ff1).astype(np.float32)

        # 2. RelPos MHA
        ha = _layer_norm_np(x1, w[p + "norm_self_att.weight"], w[p + "norm_self_att.bias"])
        q_lin = ha @ w[p + "self_attn.linear_q.weight"].T + bias(p + "self_attn.linear_q.bias")
        k_lin = ha @ w[p + "self_attn.linear_k.weight"].T + bias(p + "self_attn.linear_k.bias")
        v_lin = ha @ w[p + "self_attn.linear_v.weight"].T + bias(p + "self_attn.linear_v.bias")
        q_r = q_lin.reshape(b, t, heads, head_dim)
        k = k_lin.reshape(b, t, heads, head_dim).transpose(0, 2, 1, 3)
        v = v_lin.reshape(b, t, heads, head_dim).transpose(0, 2, 1, 3)
        pos_p = (
            (pos @ w[p + "self_attn.linear_pos.weight"].T + bias(p + "self_attn.linear_pos.bias"))
            .reshape(1, 2 * t - 1, heads, head_dim)
            .transpose(0, 2, 1, 3)
        )
        q_u = (q_r + w[p + "self_attn.pos_bias_u"]).transpose(0, 2, 1, 3)
        q_v = (q_r + w[p + "self_attn.pos_bias_v"]).transpose(0, 2, 1, 3)
        ac = np.matmul(q_u, np.swapaxes(k, -2, -1)) * np.float32(1.0 / math.sqrt(head_dim))
        bd = _rel_shift_np(np.matmul(q_v, np.swapaxes(pos_p, -2, -1)), t)
        scores = ac + bd
        scores_max = np.max(scores, axis=-1, keepdims=True)
        exp_s = np.exp(scores - scores_max)
        probs = (exp_s / np.sum(exp_s, axis=-1, keepdims=True)).astype(np.float32)
        o = np.matmul(probs, v).transpose(0, 2, 1, 3).reshape(b, t, d_model)
        d_mha = o @ w[p + "self_attn.linear_out.weight"].T + bias(p + "self_attn.linear_out.bias")
        x2 = (x1 + d_mha).astype(np.float32)

        # 3. Conv module (exact BN formula, not pre-folded, to test true BN invariance)
        hc = _layer_norm_np(x2, w[p + "norm_conv.weight"], w[p + "norm_conv.bias"])
        pw1_w = w[p + "conv.pointwise_conv1.weight"].reshape(2 * d_model, d_model)
        pw1 = hc @ pw1_w.T + bias(p + "conv.pointwise_conv1.bias")
        g = pw1[..., :d_model] * _sigmoid_np(pw1[..., d_model:])
        gp = np.pad(g, ((0, 0), (pad, pad), (0, 0)), mode="constant")
        dw_w = w[p + "conv.depthwise_conv.weight"][:, :, 0]
        y_dw = sum(gp[:, k_i : k_i + t, :] * dw_w[:, k_i] for k_i in range(kernel))
        y_dw = y_dw + bias(p + "conv.depthwise_conv.bias")
        bn_scale = w[p + "conv.batch_norm.weight"] / np.sqrt(
            w[p + "conv.batch_norm.running_var"] + np.float32(NORM_EPS)
        )
        z = (y_dw - w[p + "conv.batch_norm.running_mean"]) * bn_scale + w[p + "conv.batch_norm.bias"]
        pw2_w = w[p + "conv.pointwise_conv2.weight"].reshape(d_model, d_model)
        x3 = (x2 + (_silu_np(z) @ pw2_w.T + bias(p + "conv.pointwise_conv2.bias"))).astype(np.float32)

        # 4. FF2 + 5. Out norm
        h2 = _layer_norm_np(x3, w[p + "norm_feed_forward2.weight"], w[p + "norm_feed_forward2.bias"])
        d_ff2 = _silu_np(h2 @ w[p + "feed_forward2.linear1.weight"].T) @ (
            w[p + "feed_forward2.linear2.weight"].T * np.float32(0.5)
        ) + np.float32(0.5) * bias(p + "feed_forward2.linear2.bias")
        x4 = (x3 + d_ff2).astype(np.float32)
        x = _layer_norm_np(x4, w[p + "norm_out.weight"], w[p + "norm_out.bias"])

    enc_proj = x @ w["joint.enc.weight"].T + w["joint.enc.bias"]
    pred_proj = x_pred @ w["joint.pred.weight"].T + w["joint.pred.bias"]
    joint_h = np.maximum(enc_proj + pred_proj[:, None, :], 0.0)
    return (joint_h @ w["joint.joint_net.2.weight"].T + w["joint.joint_net.2.bias"]).astype(np.float32)


def test_fourier_parseval_and_reflection_orthogonality() -> None:
    rng = np.random.default_rng(7)
    for shape in [(32, 9), (24, 8), (16, 15), (12, 16)]:
        k = rng.normal(0.0, 1.0, size=shape).astype(np.float64)
        freqs, power = rfft_power_spectrum(k, axis=-1)
        assert freqs.shape[0] == shape[-1] // 2 + 1
        assert np.allclose(np.sum(power, axis=-1), np.sum(k * k, axis=-1), rtol=1e-12, atol=1e-12)

        even, odd, rho = reflection_symmetry_decomposition(k, axis=-1)
        assert np.allclose(even + odd, k, atol=1e-13)
        inner = np.sum(even * odd, axis=-1)
        assert np.max(np.abs(inner)) < 1e-12
        assert np.allclose(
            np.sum(even * even, axis=-1) + np.sum(odd * odd, axis=-1),
            np.sum(k * k, axis=-1),
            rtol=1e-12,
            atol=1e-12,
        )
        assert np.all((rho >= -1.0 - 1e-12) & (rho <= 1.0 + 1e-12))

    # Pure even, pure odd, and zero kernels.
    ev_k = np.array([1.0, -2.0, 3.0, 4.0, 5.0, 4.0, 3.0, -2.0, 1.0])
    od_k = np.array([1.0, -2.0, 3.0, 4.0, 0.0, -4.0, -3.0, 2.0, -1.0])
    zr_k = np.zeros(9)
    _, _, rhos = reflection_symmetry_decomposition(np.stack([ev_k, od_k, zr_k]), axis=-1)
    assert rhos[0] == pytest.approx(1.0, abs=1e-13)
    assert rhos[1] == pytest.approx(-1.0, abs=1e-13)
    assert rhos[2] == pytest.approx(0.0, abs=1e-13)

    # 2D Parseval's theorem and 2D reflection symmetry (with norm_axis over both spatial dims).
    for h, w in [(3, 3), (3, 4), (4, 4)]:
        k2d = rng.normal(0.0, 1.0, size=(20, h, w))
        p2d = rfft2_power_spectrum(k2d, axes=(1, 2))
        assert np.allclose(np.sum(p2d, axis=(1, 2)), np.sum(k2d * k2d, axis=(1, 2)), rtol=1e-12, atol=1e-12)
        _, _, rho_h = reflection_symmetry_decomposition(k2d, axis=1, norm_axis=(1, 2))
        assert rho_h.shape == (20,)
        assert np.all((rho_h >= -1.0 - 1e-12) & (rho_h <= 1.0 + 1e-12))


def test_center_residual_nullspace_exact_invariance_and_cow() -> None:
    orig = _make_synthetic_fastconformer(seed=11)
    snap = {k: v.copy() for k, v in orig.items()}

    patched, report = center_residual_nullspace(orig)

    for k, v in snap.items():
        assert np.array_equal(orig[k], v)

    assert report.name == "center_residual_nullspace"
    assert report.metrics["max_col_mean_abs_before"] > 0.1
    assert report.metrics["max_col_mean_abs_after"] < 1e-6
    assert report.metrics["nullspace_energy_removed"] > 0.0
    assert report.metrics["joint_enc_bias_compensation_l2"] > 0.0

    # Verify channel means are projected out on pre_encode.out, all layers' residual branches, and norm_out.bias.
    assert np.max(np.abs(np.mean(patched["encoder.pre_encode.out.weight"], axis=0))) < 1e-6
    assert abs(float(np.mean(patched["encoder.pre_encode.out.bias"]))) < 1e-6
    for i in range(3):
        p = f"encoder.layers.{i}."
        for suffix in (
            "feed_forward1.linear2.weight",
            "self_attn.linear_out.weight",
            "conv.pointwise_conv2.weight",
            "feed_forward2.linear2.weight",
        ):
            assert np.max(np.abs(np.mean(patched[p + suffix], axis=0))) < 1e-6
        assert abs(float(np.mean(patched[p + "norm_out.bias"]))) < 1e-6

    rng = np.random.default_rng(202)
    x_in = rng.normal(0.0, 2.0, size=(2, 10, 64)).astype(np.float32)
    x_pred = rng.normal(0.0, 1.0, size=(2, 24)).astype(np.float32)
    logits_orig = _forward_synthetic_fastconformer(orig, x_in, x_pred)
    logits_patched = _forward_synthetic_fastconformer(patched, x_in, x_pred)
    assert float(np.max(np.abs(logits_orig - logits_patched))) < 1e-4


def test_balance_conv_bn_gauge_exact_invariance_and_q8_guard() -> None:
    orig = _make_synthetic_fastconformer(seed=29)
    snap = {k: v.copy() for k, v in orig.items()}

    patched, report = balance_conv_bn_gauge(orig, max_pw1_rel_l2=0.04, target_dw_l1=16.0)

    for k, v in snap.items():
        assert np.array_equal(orig[k], v)

    assert report.name == "balance_conv_bn_gauge"
    assert report.metrics["max_folded_dw_l1_before"] > 100.0
    assert report.metrics["max_folded_dw_l1_after"] <= 16.0 + 1e-3
    assert report.metrics["channels_above_target_after"] == 0
    assert report.metrics["channels_scaled"] >= 6
    assert report.metrics["pw1_a_q8_max_after"] <= 0.04 + 1e-7

    # BatchNorm tensors and sigmoid-gate half of pw1 remain untouched (zero eps drift).
    for i in range(3):
        p = f"encoder.layers.{i}."
        for bn_k in ("weight", "bias", "running_mean", "running_var"):
            assert np.array_equal(patched[p + f"conv.batch_norm.{bn_k}"], orig[p + f"conv.batch_norm.{bn_k}"])
        pw1_orig = orig[p + "conv.pointwise_conv1.weight"].reshape(64, 32)
        pw1_pat = patched[p + "conv.pointwise_conv1.weight"].reshape(64, 32)
        assert np.array_equal(pw1_pat[32:], pw1_orig[32:])

    rng = np.random.default_rng(303)
    x_in = rng.normal(0.0, 2.0, size=(2, 10, 64)).astype(np.float32)
    x_pred = rng.normal(0.0, 1.0, size=(2, 24)).astype(np.float32)
    logits_orig = _forward_synthetic_fastconformer(orig, x_in, x_pred)
    logits_patched = _forward_synthetic_fastconformer(patched, x_in, x_pred)
    assert float(np.max(np.abs(logits_orig - logits_patched))) < 1e-4

    # Verify Q8 guard refuses to scale a pw1 row that exceeds max_pw1_rel_l2.
    bad_row_weights = {k: v.copy() for k, v in orig.items()}
    pw1_l0 = bad_row_weights["encoder.layers.0.conv.pointwise_conv1.weight"].reshape(64, 32)
    pw1_l0[0, :] = 0.01
    pw1_l0[0, 0] = 5.0
    assert float(ane_q8_row_rel_l2(pw1_l0)[0]) > 0.01
    guarded, _ = balance_conv_bn_gauge(bad_row_weights, max_pw1_rel_l2=0.01, target_dw_l1=16.0)
    assert np.array_equal(
        guarded["encoder.layers.0.conv.pointwise_conv1.weight"].reshape(64, 32)[0],
        pw1_l0[0],
    )
    assert np.array_equal(
        guarded["encoder.layers.0.conv.depthwise_conv.weight"][0],
        bad_row_weights["encoder.layers.0.conv.depthwise_conv.weight"][0],
    )


@pytest.mark.parametrize("mode", [BalanceMode.L2, BalanceMode.INF])
def test_balance_mha_gauges_exact_invariance_and_equalization(mode: BalanceMode) -> None:
    orig = _make_synthetic_fastconformer(seed=41)
    snap = {k: v.copy() for k, v in orig.items()}

    patched, report = balance_mha_gauges(orig, mode=mode)

    for k, v in snap.items():
        assert np.array_equal(orig[k], v)

    assert report.name == "balance_mha_gauges"
    assert report.metrics["vo_imbalance_ratio_before"] > 10.0
    assert abs(report.metrics["vo_imbalance_ratio_after"] - 1.0) < 1e-5
    assert report.metrics["qk_imbalance_ratio_before"] > 10.0
    assert abs(report.metrics["qk_imbalance_ratio_after"] - 1.0) < 1e-5

    rng = np.random.default_rng(404)
    x_in = rng.normal(0.0, 2.0, size=(2, 10, 64)).astype(np.float32)
    x_pred = rng.normal(0.0, 1.0, size=(2, 24)).astype(np.float32)
    logits_orig = _forward_synthetic_fastconformer(orig, x_in, x_pred)
    logits_patched = _forward_synthetic_fastconformer(patched, x_in, x_pred)
    assert float(np.max(np.abs(logits_orig - logits_patched))) < 1e-4


def test_composed_exact_gauges_invariance() -> None:
    orig = _make_synthetic_fastconformer(seed=53)
    w1, _ = center_residual_nullspace(orig)
    w2, _ = balance_conv_bn_gauge(w1)
    w3, _ = balance_mha_gauges(w2)

    rng = np.random.default_rng(505)
    x_in = rng.normal(0.0, 2.0, size=(2, 10, 64)).astype(np.float32)
    x_pred = rng.normal(0.0, 1.0, size=(2, 24)).astype(np.float32)
    logits_orig = _forward_synthetic_fastconformer(orig, x_in, x_pred)
    logits_comp = _forward_synthetic_fastconformer(w3, x_in, x_pred)
    assert float(np.max(np.abs(logits_orig - logits_comp))) < 1e-4


def test_analyze_and_regularize_fourier_symmetry_cow_and_projection() -> None:
    orig = _make_synthetic_fastconformer(seed=67)
    snap = {k: v.copy() for k, v in orig.items()}

    unmodified, rep_read = analyze_and_regularize_fourier_symmetry(orig, sym_threshold=0.995, apply_symmetrize=False)
    for k, v in snap.items():
        assert np.array_equal(orig[k], v)
        assert np.array_equal(unmodified[k], v)
    assert rep_read.changed_tensors == ()
    assert rep_read.rel_l2_weight_delta == 0.0
    assert rep_read.metrics["dw_conv_global"]["parseval_max_rel_error"] < 1e-12
    assert len(rep_read.metrics["pre_encode_convs"]) == 3

    sym, rep_apply = analyze_and_regularize_fourier_symmetry(orig, sym_threshold=0.995, apply_symmetrize=True)
    for k, v in snap.items():
        assert np.array_equal(orig[k], v)
    assert rep_apply.metrics["symmetrized_even_kernels"] >= 3
    assert rep_apply.metrics["symmetrized_odd_kernels"] >= 3
    assert len(rep_apply.changed_tensors) == 3

    for i in range(3):
        key = f"encoder.layers.{i}.conv.depthwise_conv.weight"
        dw_orig = orig[key][:, :, 0]
        dw_sym = sym[key][:, :, 0]
        _, _, rho_before = reflection_symmetry_decomposition(dw_orig, axis=-1)
        _, _, rho_after = reflection_symmetry_decomposition(dw_sym, axis=-1)
        even_mask = rho_before >= 0.995
        odd_mask = rho_before <= -0.995
        kept_mask = ~(even_mask | odd_mask)
        assert np.allclose(rho_after[even_mask], 1.0, atol=1e-6)
        assert np.allclose(rho_after[odd_mask], -1.0, atol=1e-6)
        assert np.array_equal(dw_sym[kept_mask], dw_orig[kept_mask])
        # Signs on dominant taps are preserved (positive cosine similarity with original).
        for ch in np.flatnonzero(even_mask | odd_mask):
            assert cosine_sim(dw_orig[ch], dw_sym[ch]) > 0.99


@pytest.mark.skipif(
    not MODEL_DIR.exists() or not LS_00_WAV.is_file(),
    reason="Real Parakeet model or speech clip not present locally",
)
def test_real_parakeet_exact_gauges_and_fourier_on_parakeet_mlx() -> None:
    import mlx.core as mx

    from ane_weights.audio import read_wav_f32
    from ane_weights.parakeet_ref import ParakeetMLX
    from ane_weights.safetensors_io import load_safetensors_numpy, load_vocab

    stock_path = MODEL_DIR / "model.stock.safetensors"
    orig = load_safetensors_numpy(stock_path if stock_path.is_file() else MODEL_DIR / "model.safetensors")
    pieces = load_vocab(MODEL_DIR)
    samples = read_wav_f32(LS_00_WAV)

    m0 = ParakeetMLX.from_weights(orig, pieces, dtype=mx.float32)
    r0 = m0.transcribe(samples)

    w_center, rep_c = center_residual_nullspace(orig)
    assert rep_c.metrics["max_col_mean_abs_after"] < 1e-6
    r_c = ParakeetMLX.from_weights(w_center, pieces, dtype=mx.float32).transcribe(samples)
    assert r_c["text"] == r0["text"]
    assert float(np.max(np.abs(r_c["enc_proj"] - r0["enc_proj"]))) < 1e-5
    assert float(np.max(np.abs(r_c["init_logits"] - r0["init_logits"]))) < 2e-4

    if stock_path.is_file():
        active = load_safetensors_numpy(MODEL_DIR / "model.safetensors")
        r_active = ParakeetMLX.from_weights(active, pieces, dtype=mx.float32).transcribe(samples)
        w_active_c, rep_active_c = center_residual_nullspace(active)
        assert rep_active_c.metrics["max_col_mean_abs_after"] < 1e-6
        r_active_c = ParakeetMLX.from_weights(w_active_c, pieces, dtype=mx.float32).transcribe(samples)
        assert r_active_c["text"] == r_active["text"]
        # FP32 rounding across 24 residual blocks moves distilled/canonical enc_proj (max |x| ~ 8) by ~5e-5.
        assert float(np.max(np.abs(r_active_c["enc_proj"] - r_active["enc_proj"]))) < 1e-4
        assert float(np.max(np.abs(r_active_c["init_logits"] - r_active["init_logits"]))) < 4e-4  # |logit| <= 186

    w_cbn, rep_cbn = balance_conv_bn_gauge(orig, max_pw1_rel_l2=0.04, target_dw_l1=16.0)
    assert rep_cbn.metrics["layer_1"]["folded_l1_max_after"] == pytest.approx(16.0, abs=1e-3)
    assert rep_cbn.metrics["layer_22"]["folded_l1_max_after"] == pytest.approx(16.0, abs=1e-3)
    assert rep_cbn.metrics["channels_above_128_after"] == 0
    r_cbn = ParakeetMLX.from_weights(w_cbn, pieces, dtype=mx.float32).transcribe(samples)
    assert r_cbn["text"] == r0["text"]
    assert float(np.max(np.abs(r_cbn["enc_proj"] - r0["enc_proj"]))) < 1e-5
    assert float(np.max(np.abs(r_cbn["init_logits"] - r0["init_logits"]))) < 2e-4

    w_mha, rep_mha = balance_mha_gauges(orig, mode=BalanceMode.L2)
    assert abs(rep_mha.metrics["vo_imbalance_ratio_after"] - 1.0) < 1e-5
    assert abs(rep_mha.metrics["qk_imbalance_ratio_after"] - 1.0) < 1e-5
    r_mha = ParakeetMLX.from_weights(w_mha, pieces, dtype=mx.float32).transcribe(samples)
    assert r_mha["text"] == r0["text"]
    assert float(np.max(np.abs(r_mha["enc_proj"] - r0["enc_proj"]))) < 1e-5
    assert float(np.max(np.abs(r_mha["init_logits"] - r0["init_logits"]))) < 2e-4

    _, rep_f = analyze_and_regularize_fourier_symmetry(orig, sym_threshold=0.995, apply_symmetrize=False)
    assert rep_f.metrics["dw_conv_global"]["kernel_count"] == 24 * 1024
    assert rep_f.metrics["dw_conv_global"]["parseval_max_rel_error"] < 1e-12


def test_validation_and_fp16_cap_edge_cases() -> None:
    orig = _make_synthetic_fastconformer(seed=89)
    with pytest.raises(ValueError, match="max_pw1_rel_l2"):
        balance_conv_bn_gauge(orig, max_pw1_rel_l2=0.0)
    with pytest.raises(ValueError, match="target_dw_l1"):
        balance_conv_bn_gauge(orig, target_dw_l1=-1.0)
    with pytest.raises(ValueError, match="sym_threshold"):
        analyze_and_regularize_fourier_symmetry(orig, sym_threshold=1.5)

    # Without joint.enc, last layer norm_out.bias must stay untouched.
    no_joint = {k: v.copy() for k, v in orig.items() if not k.startswith("joint.")}
    centered_nj, _ = center_residual_nullspace(no_joint)
    assert np.array_equal(
        centered_nj["encoder.layers.2.norm_out.bias"],
        no_joint["encoder.layers.2.norm_out.bias"],
    )

    # Extreme BN scale triggers FP16 weight cap (0.5 * FP16_MAX) rather than overflowing FP16.
    extreme = {k: v.copy() for k, v in orig.items()}
    extreme["encoder.layers.0.conv.batch_norm.weight"][0] = 1e6
    capped, _ = balance_conv_bn_gauge(extreme, max_pw1_rel_l2=0.04, target_dw_l1=16.0)
    pw1_row0 = capped["encoder.layers.0.conv.pointwise_conv1.weight"].reshape(64, 32)[0]
    assert np.all(np.isfinite(pw1_row0.astype(np.float16)))
    assert float(np.max(np.abs(pw1_row0))) <= 32752.0 + 1.0


def _logits_pair(a: dict[str, np.ndarray], b: dict[str, np.ndarray], seed: int) -> float:
    rng = np.random.default_rng(seed)
    x_in = rng.normal(0.0, 2.0, size=(2, 10, 64)).astype(np.float32)
    x_pred = rng.normal(0.0, 1.0, size=(2, 24)).astype(np.float32)
    diff = _forward_synthetic_fastconformer(a, x_in, x_pred) - _forward_synthetic_fastconformer(b, x_in, x_pred)
    return float(np.max(np.abs(diff)))


def test_gauges_stay_exact_with_every_optional_bias() -> None:
    """pw1/dw_conv, Q/K/V/out/pos and branch biases: scaled with their rows, or provably left alone."""
    orig = _make_synthetic_fastconformer(seed=71)
    _add_biases(orig)
    d = 32

    centered, _ = center_residual_nullspace(orig)
    assert _logits_pair(orig, centered, 606) < 1e-4
    for i in range(3):
        for br in ("feed_forward1.linear2", "feed_forward2.linear2", "self_attn.linear_out", "conv.pointwise_conv2"):
            assert abs(float(np.mean(orig[f"encoder.layers.{i}.{br}.bias"]))) > 0.05
            assert abs(float(np.mean(centered[f"encoder.layers.{i}.{br}.bias"]))) < 1e-6

    cbn, rep_cbn = balance_conv_bn_gauge(orig)
    assert rep_cbn.metrics["channels_scaled"] >= 6
    assert _logits_pair(orig, cbn, 607) < 1e-4
    for i in range(3):
        p = f"encoder.layers.{i}.conv."
        row_scale = cbn[p + "pointwise_conv1.weight"].reshape(2 * d, d)[:, 0] / orig[
            p + "pointwise_conv1.weight"
        ].reshape(2 * d, d)[:, 0]
        bias_scale = cbn[p + "pointwise_conv1.bias"] / orig[p + "pointwise_conv1.bias"]
        assert np.max(row_scale[:d]) > 5.0
        # Value half: the bias carries the row's scale. Gate half and the depthwise bias: bit-identical.
        assert np.allclose(bias_scale[:d], row_scale[:d], rtol=1e-6)
        assert np.array_equal(cbn[p + "pointwise_conv1.bias"][d:], orig[p + "pointwise_conv1.bias"][d:])
        gate_rows = cbn[p + "pointwise_conv1.weight"].reshape(2 * d, d)[d:]
        assert np.array_equal(gate_rows, orig[p + "pointwise_conv1.weight"].reshape(2 * d, d)[d:])
        assert np.array_equal(cbn[p + "depthwise_conv.bias"], orig[p + "depthwise_conv.bias"])

    # Negative controls: the same scales on the gate half, or with the value bias left behind, change the function.
    wrong_half = {k: v.copy() for k, v in orig.items()}
    no_bias = {k: v.copy() for k, v in cbn.items()}
    p0 = "encoder.layers.0.conv."
    s0 = cbn[p0 + "depthwise_conv.weight"][:, 0, 0] / orig[p0 + "depthwise_conv.weight"][:, 0, 0]
    wrong_half[p0 + "pointwise_conv1.weight"].reshape(2 * d, d)[d:] /= s0[:, None]
    wrong_half[p0 + "pointwise_conv1.bias"][d:] /= s0
    wrong_half[p0 + "depthwise_conv.weight"] = cbn[p0 + "depthwise_conv.weight"]
    no_bias[p0 + "pointwise_conv1.bias"] = orig[p0 + "pointwise_conv1.bias"]
    assert _logits_pair(orig, wrong_half, 607) > 1e-2
    assert _logits_pair(orig, no_bias, 607) > 1e-2

    for mode in (BalanceMode.L2, BalanceMode.INF):
        mha, rep_mha = balance_mha_gauges(orig, mode=mode)
        assert _logits_pair(orig, mha, 608) < 1e-4
        assert abs(rep_mha.metrics["vo_imbalance_ratio_after"] - 1.0) < 1e-5
        assert abs(rep_mha.metrics["qk_imbalance_ratio_after"] - 1.0) < 1e-5
        assert rep_mha.metrics["ane_q8_newly_promoted_matrices"] == []
        p = "encoder.layers.1.self_attn."
        g_q = mha[p + "linear_q.weight"][:, 0] / orig[p + "linear_q.weight"][:, 0]
        g_v = mha[p + "linear_v.weight"][:, 0] / orig[p + "linear_v.weight"][:, 0]
        assert np.ptp(g_q) > 1.0 and np.ptp(g_v) > 1.0
        for key, expected in (
            ("linear_q.bias", g_q),
            ("pos_bias_u", g_q),
            ("pos_bias_v", g_q),
            ("linear_k.bias", 1.0 / g_q),
            ("linear_pos.bias", 1.0 / g_q),
            ("linear_v.bias", g_v),
        ):
            assert np.allclose(mha[p + key].reshape(-1) / orig[p + key].reshape(-1), expected, rtol=1e-5)
        for key in ("linear_k.weight", "linear_pos.weight"):
            assert np.allclose(mha[p + key][:, 0] / orig[p + key][:, 0], 1.0 / g_q, rtol=1e-5)
        out_ratio = mha[p + "linear_out.weight"][0, :] / orig[p + "linear_out.weight"][0, :]
        assert np.allclose(out_ratio, 1.0 / g_v, rtol=1e-5)
        assert np.array_equal(mha[p + "linear_out.bias"], orig[p + "linear_out.bias"])
        # Negative control: pos_bias_v left behind breaks the Q @ P^T term.
        broken = {k: v.copy() for k, v in mha.items()}
        broken[p + "pos_bias_v"] = orig[p + "pos_bias_v"]
        assert _logits_pair(orig, broken, 608) > 1e-3

    composed, _ = balance_mha_gauges(balance_conv_bn_gauge(centered)[0])
    assert _logits_pair(orig, composed, 609) < 1e-4


def test_mha_gauge_dead_nonfinite_and_bias_dominated_channels() -> None:
    orig = _make_synthetic_fastconformer(seed=73)
    p = "encoder.layers.0.self_attn."
    orig[p + "linear_v.weight"][3, :] = 0.0  # dead V channel
    orig[p + "linear_out.weight"][:, 5] = 0.0  # channel nobody reads
    orig[p + "linear_k.weight"][7, 2] = np.inf  # corrupt K channel
    # Channel 9: negligible Q weights, ordinary pos biases, large K/pos rows. Balancing on the weights alone
    # would multiply the biases by ~1e4; the biases are part of the balanced row.
    orig[p + "linear_q.weight"][9, :] = 1e-8
    orig[p + "pos_bias_u"].reshape(-1)[9] = 1.0
    orig[p + "pos_bias_v"].reshape(-1)[9] = -1.0
    orig[p + "linear_k.weight"][9, :] = 3.0
    orig[p + "linear_pos.weight"][9, :] = 3.0

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out, rep = balance_mha_gauges(orig, mode=BalanceMode.L2)
    for key in ("linear_v.weight", "linear_k.weight", "linear_q.weight", "linear_pos.weight"):
        row = {"linear_v.weight": 3, "linear_k.weight": 7, "linear_q.weight": 7, "linear_pos.weight": 7}[key]
        assert np.array_equal(out[p + key][row], orig[p + key][row])
    assert np.array_equal(out[p + "linear_out.weight"][:, [3, 5]], orig[p + "linear_out.weight"][:, [3, 5]])
    assert np.array_equal(out[p + "linear_v.weight"][5], orig[p + "linear_v.weight"][5])
    finite = {k: v for k, v in out.items() if k != p + "linear_k.weight"}
    assert all(np.all(np.isfinite(v)) for v in finite.values())
    assert np.isfinite(rep.metrics["qk_imbalance_ratio_after"]) and np.isfinite(rep.metrics["vo_imbalance_ratio_after"])

    u9 = abs(float(out[p + "pos_bias_u"].reshape(-1)[9]))
    k9 = float(np.linalg.norm(np.concatenate([out[p + "linear_k.weight"][9], out[p + "linear_pos.weight"][9]])))
    assert u9 < k9 * (1.0 + 1e-6) and u9 < 20.0

    bad = {k: v.copy() for k, v in orig.items()}
    bad[p + "pos_bias_u"] = bad[p + "pos_bias_u"].reshape(-1)[:-1]
    with pytest.raises(ValueError, match="pos_bias_u"):
        balance_mha_gauges(bad)


def test_conv_bn_gauge_ignores_corrupt_batch_norm_and_fourier_counts_once() -> None:
    orig = _make_synthetic_fastconformer(seed=79)
    corrupt = {k: v.copy() for k, v in orig.items()}
    corrupt["encoder.layers.0.conv.batch_norm.running_var"][0] = -1.0  # sqrt of a negative: NaN scale
    corrupt["encoder.layers.0.conv.batch_norm.weight"][2] = np.inf  # Inf scale
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out, rep = balance_conv_bn_gauge(corrupt)
    pw1_b = corrupt["encoder.layers.0.conv.pointwise_conv1.weight"].reshape(64, 32)
    pw1_a = out["encoder.layers.0.conv.pointwise_conv1.weight"].reshape(64, 32)
    assert np.array_equal(pw1_a[[0, 2]], pw1_b[[0, 2]])
    assert rep.metrics["channels_scaled"] >= 4  # the hot channels of layers 1 and 2 are still balanced

    bad = {k: v.copy() for k, v in orig.items()}
    bad["encoder.layers.0.conv.pointwise_conv1.weight"] = bad["encoder.layers.0.conv.pointwise_conv1.weight"][:32]
    with pytest.raises(ValueError, match="GLU"):
        balance_conv_bn_gauge(bad)

    # sym_threshold = 0 selects every kernel; one with rho == 0 (all-zero) must not be counted as even and odd.
    zeroed = {k: v.copy() for k, v in orig.items()}
    zeroed["encoder.layers.0.conv.depthwise_conv.weight"][5] = 0.0
    sym, rep_f = analyze_and_regularize_fourier_symmetry(zeroed, sym_threshold=0.0, apply_symmetrize=True)
    m = rep_f.metrics
    assert m["symmetrized_kernels"] == m["symmetrized_even_kernels"] + m["symmetrized_odd_kernels"] == 3 * 32

    # The reported worst relative kernel change is the measured one and obeys sqrt((1 - threshold) / 2).
    sym, rep_f = analyze_and_regularize_fourier_symmetry(orig, sym_threshold=0.995, apply_symmetrize=True)
    worst = 0.0
    for i in range(3):
        key = f"encoder.layers.{i}.conv.depthwise_conv.weight"
        num = np.linalg.norm((sym[key] - orig[key])[:, :, 0].astype(np.float64), axis=1)
        worst = max(worst, float(np.max(num / np.linalg.norm(orig[key][:, :, 0].astype(np.float64), axis=1))))
    assert 0.0 < worst <= math.sqrt(0.5 * (1.0 - 0.995))
    assert rep_f.metrics["symmetrized_max_kernel_rel_l2"] == pytest.approx(worst, rel=1e-5)


_CANONICAL_STEPS = [
    "center_residual_nullspace",
    "balance_conv_bn_gauge",
    "balance_mha_gauges",
    "balance_joint_relu_gauge",
    "optimize_q8_row_clipping",
]


def test_fix_pipeline_canonicalize_ane_preset_and_cli_flags(tmp_path: Path) -> None:
    """--canonicalize-ane runs the exact gauges then whole-matrix Q8 clipping, on a synthetic checkpoint only."""
    orig = _make_synthetic_fastconformer(seed=83)
    src = tmp_path / "src"
    src_sha = save_safetensors_numpy(src / "model.safetensors", orig)

    manifest = apply_fix_pipeline(src, tmp_path / "api", canonicalize_ane=True)
    assert [s["name"] for s in manifest["steps"]] == _CANONICAL_STEPS
    by_name = {s["name"]: s for s in manifest["steps"]}
    assert by_name["balance_mha_gauges"]["metrics"]["mode"] == "l2"
    assert by_name["balance_joint_relu_gauge"]["metrics"]["mode"] == "l2"  # the preset overrides the INF default
    assert by_name["optimize_q8_row_clipping"]["metrics"]["whole_matrix_only"] is True
    assert by_name["balance_conv_bn_gauge"]["metrics"]["channels_above_target_after"] == 0
    assert sha256_file(src / "model.safetensors") == src_sha  # the source checkpoint is read-only

    patched = load_safetensors_numpy(tmp_path / "api" / "model.safetensors")
    assert not by_name["optimize_q8_row_clipping"]["changed_tensors"]  # nothing to clip here: all steps exact
    assert _logits_pair(orig, patched, 707) < 1e-4
    assert manifest["source_sha256"] == src_sha != manifest["output_sha256"]

    assert main(["fix", "--model", str(src), "--out", str(tmp_path / "cli"), "--canonicalize-ane"]) == 0
    assert sha256_file(tmp_path / "cli" / "model.safetensors") == manifest["output_sha256"]
    # Regression guard: multi-key `__metadata__` header canonicalization stays deterministic across repeated saves.
    for run_idx in range(4):
        rep_out = tmp_path / f"cli_rep_{run_idx}"
        assert main(["fix", "--model", str(src), "--out", str(rep_out), "--canonicalize-ane"]) == 0
        assert sha256_file(rep_out / "model.safetensors") == manifest["output_sha256"]

    # Individual flags, in pipeline order whatever the argv order; the lossy Fourier step comes after the gauges.
    argv = ["fix", "--model", str(src), "--out", str(tmp_path / "flags"), "--json", str(tmp_path / "flags.json")]
    assert main([*argv, "--fourier-symmetrize", "--balance-mha", "inf", "--balance-conv-bn", "--center-residual"]) == 0
    flags = apply_fix_pipeline(
        src,
        tmp_path / "flags_api",
        center_residual=True,
        balance_conv_bn=True,
        balance_mha=BalanceMode.INF,
        fourier_symmetrize=True,
    )
    assert [s["name"] for s in flags["steps"]] == [
        "center_residual_nullspace",
        "balance_conv_bn_gauge",
        "balance_mha_gauges",
        "analyze_and_regularize_fourier_symmetry",
    ]
    assert flags["steps"][2]["metrics"]["mode"] == "inf"
    assert flags["steps"][3]["metrics"]["symmetrized_kernels"] >= 6
    assert sha256_file(tmp_path / "flags" / "model.safetensors") == flags["output_sha256"]

    assert not apply_fix_pipeline(src, tmp_path / "noop")["steps"]
    assert sha256_file(src / "model.safetensors") == src_sha


def test_extracted_modules_export_their_whole_public_surface() -> None:
    """`__all__` names every public definition, so `import *` cannot silently lose one."""
    from ane_weights import asr_metrics, fourier, gauges, policy

    for mod in (asr_metrics, fourier, gauges, policy):
        exported = mod.__all__
        assert sorted(set(exported)) == sorted(exported), mod.__name__
        assert all(hasattr(mod, name) for name in exported), mod.__name__
        defined = {
            name
            for name, obj in vars(mod).items()
            if not name.startswith("_") and getattr(obj, "__module__", None) == mod.__name__
        }
        assert defined <= set(exported), (mod.__name__, sorted(defined - set(exported)))
    # Cross-module helpers that fourier.py and transforms.py import from gauges.py.
    assert {"copy_weights", "collect_changed_keys", "rel_l2_weight_delta", "augmented_rows"} <= set(gauges.__all__)


def test_gauge_and_fourier_boundary_safety() -> None:
    """Exact even/odd kernels and non-finite inputs stay finite and contained."""
    from ane_weights import fourier, gauges

    # Exact even/odd kernels can yield |rho| = 1 + O(eps) in float64; projection must never warn or produce NaN.
    w = _make_synthetic_fastconformer(seed=91)
    ev_exact = np.array([1.0, -2.0, 3.0, 4.0, 5.0, 4.0, 3.0, -2.0, 1.0], dtype=np.float32) * np.float32(0.1)
    od_exact = np.array([1.0, -2.0, 3.0, 4.0, 0.0, -4.0, -3.0, 2.0, -1.0], dtype=np.float32) * np.float32(0.1)
    w["encoder.layers.0.conv.depthwise_conv.weight"][2, :, 0] = ev_exact
    w["encoder.layers.0.conv.depthwise_conv.weight"][3, :, 0] = od_exact
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _, rep_f = fourier.analyze_and_regularize_fourier_symmetry(w, sym_threshold=0.995, apply_symmetrize=True)
    assert math.isfinite(rep_f.metrics["symmetrized_max_kernel_rel_l2"])

    # A non-finite column in a residual projection or non-finite norm_out.bias must not poison finite columns/joint.
    corrupt = _make_synthetic_fastconformer(seed=93)
    corrupt["encoder.layers.0.feed_forward1.linear2.weight"][0, 1] = np.nan
    corrupt["encoder.layers.2.norm_out.bias"][0] = np.inf
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        centered, _ = gauges.center_residual_nullspace(corrupt)
    br = centered["encoder.layers.0.feed_forward1.linear2.weight"]
    assert np.all(np.isfinite(br[:, 0]))
    assert abs(float(np.mean(br[:, 0]))) < 1e-6
    assert np.isnan(br[0, 1]) and np.all(np.isfinite(br[1:, 1]))
    assert np.array_equal(centered["joint.enc.bias"], corrupt["joint.enc.bias"])


def test_layer_norm_scale_lemma_and_residual_alphas() -> None:
    """LayerNorm(a * x; eps) == LayerNorm(x; eps / a^2): the scale gauge is exact up to the epsilon it rescales."""
    rng = np.random.default_rng(301)
    x = rng.normal(0.3, 2.0, size=(5, 32))
    gamma = rng.normal(1.0, 0.2, size=32)
    beta = rng.normal(0.0, 0.2, size=32)

    def ln64(z: np.ndarray, eps: float) -> np.ndarray:
        diff = z - z.mean(axis=-1, keepdims=True)
        return diff / np.sqrt(np.mean(diff * diff, axis=-1, keepdims=True) + eps) * gamma + beta

    for a in (0.5, 0.03, 1e-3):
        assert np.allclose(ln64(a * x, 1e-5 * a * a), ln64(x, 1e-5), rtol=1e-12, atol=1e-12)
    # With the epsilon held fixed the deviation is first order in eps / (a^2 var): small here, not zero.
    drift = np.max(np.abs(ln64(0.03 * x, 1e-5) - ln64(x, 1e-5)))
    assert 1e-6 < drift < 1e-2

    target = LN_UNGUARDED_TARGET_SUM_X2
    sums = [8.8e8, 4.0 * target, target, 0.5 * target, 0.0]
    alphas = residual_stream_alphas(sums)
    assert alphas == [0.05, 0.5, 1.0, 1.0, 1.0]  # layer 0 clamped; nothing is ever scaled up
    unclamped = residual_stream_alphas(sums, min_alpha_l0=None)
    assert math.isclose(unclamped[0] ** 2 * sums[0], target, rel_tol=1e-12) and unclamped[1:] == alphas[1:]
    assert residual_stream_alphas([10.0 * target], min_alpha_l0=1.0) == [1.0]
    for bad in ([math.nan], [-1.0], [math.inf]):
        with pytest.raises(ValueError):
            residual_stream_alphas(bad)
    for bad_target in (0.0, ANE_M2_ACC_LIMIT, math.nan):
        with pytest.raises(ValueError):
            residual_stream_alphas([1.0], target_sum_x2=bad_target)
    for bad_min in (0.0, 1.5, math.nan):
        with pytest.raises(ValueError):
            residual_stream_alphas([1.0], min_alpha_l0=bad_min)


def test_residual_stream_alphas_variance_floor_keeps_ln_eps_ratio() -> None:
    target = LN_UNGUARDED_TARGET_SUM_X2
    ratio = LN_MAX_EPS_OVER_MIN_VAR
    assert ratio == 2e-3 and LN_EPS_FP16 == 2.0**-14

    # The floor is the alpha at which eps / (alpha^2 var) == ratio, never above 1, and monotone in the variance.
    for var in (0.04, 1.0, 19.0, 1e4):
        floor = ln_variance_alpha_floor(var)
        assert 0.0 < floor <= 1.0
        assert floor == 1.0 or math.isclose(LN_EPS_FP16 / (floor * floor * var), ratio, rel_tol=1e-12)
    assert ln_variance_alpha_floor(LN_EPS_FP16 / ratio) == 1.0  # exactly at the bound: alpha = 1 is the floor
    assert ln_variance_alpha_floor(0.0) == 1.0 and ln_variance_alpha_floor(1e-9) == 1.0  # below it: do not scale
    assert ln_variance_alpha_floor(math.inf) == 0.0  # nothing measured: no constraint
    assert ln_variance_alpha_floor(1.0, math.inf) == 0.0  # an infinite budget disables the floor
    assert ln_variance_alpha_floor(4.0) < ln_variance_alpha_floor(1.0) < ln_variance_alpha_floor(0.25)
    assert math.isclose(ln_variance_alpha_floor(1.0, 2.0 * ratio) * math.sqrt(2.0), ln_variance_alpha_floor(1.0))
    for bad in (math.nan, -1.0):
        with pytest.raises(ValueError):
            ln_variance_alpha_floor(bad)
    for bad_ratio in (0.0, -1.0, math.nan):
        with pytest.raises(ValueError):
            ln_variance_alpha_floor(1.0, bad_ratio)

    # The v2 regression: the sum bound alone shrinks layers 1 and 2 to 0.0087 / 0.0046, which leaves
    # eps / min_var at several percent. With the measured variances the floor holds them at 0.2 %.
    sums = [target, target / 0.0087**2, target / 0.0046**2, 4.0 * target, 0.5 * target]
    min_var = [1e-9, 19.0, 19.0, 19.0, 19.0]
    blind = residual_stream_alphas(sums, min_alpha_l0=None)
    assert np.allclose(blind[1:3], [0.0087, 0.0046]) and LN_EPS_FP16 / (blind[1] ** 2 * 19.0) > 0.04
    floored = residual_stream_alphas(sums, min_alpha_l0=None, layer_min_var=min_var)
    floor = math.sqrt(LN_EPS_FP16 / (ratio * 19.0))
    assert floored == [1.0, floor, floor, 0.5, 1.0]  # only the layers the sum bound pushes under the floor move
    for alpha, var, sx2 in zip(floored[1:], min_var[1:], sums[1:], strict=True):
        assert LN_EPS_FP16 / (alpha * alpha * var) <= ratio * (1.0 + 1e-12)
        assert alpha >= math.sqrt(target / sx2) * (1.0 - 1e-12) or sx2 <= target  # never below the sum-bound alpha
    assert floored[3] ** 2 * sums[3] == pytest.approx(target)  # variance allows it: the sum bound is met exactly
    assert all(a >= b for a, b in zip(floored, blind, strict=True)) and max(floored) <= 1.0

    # Layer 0 is governed by min_alpha_l0 alone: its near-zero variance neither pins nor releases it.
    hot0 = [1e4 * target, *sums[1:]]
    assert residual_stream_alphas(hot0, min_alpha_l0=None, layer_min_var=min_var)[0] == pytest.approx(0.01)
    assert residual_stream_alphas(hot0, min_alpha_l0=0.05, layer_min_var=min_var)[0] == 0.05
    # A layer whose variance is already under 500 eps cannot be helped by scaling down: it is left alone.
    assert residual_stream_alphas([target, 100.0 * target], layer_min_var=[1.0, 1e-3]) == [1.0, 1.0]
    # A looser budget moves the floor by its square root; an infinite one restores the sum bound.
    loose = residual_stream_alphas(sums, min_alpha_l0=None, layer_min_var=min_var, max_ln_eps_ratio=8e-3)
    assert loose[1] == pytest.approx(floor / 2.0)
    assert residual_stream_alphas(sums, min_alpha_l0=None, layer_min_var=min_var, max_ln_eps_ratio=math.inf) == blind
    with pytest.raises(ValueError):
        residual_stream_alphas(sums, layer_min_var=min_var[:-1])
    with pytest.raises(ValueError):
        residual_stream_alphas(sums, layer_min_var=[1.0, math.nan, 1.0, 1.0, 1.0])
    with pytest.raises(ValueError):
        residual_stream_alphas(sums, layer_min_var=min_var, max_ln_eps_ratio=0.0)


def test_balance_residual_variance_floor_report_and_audit_wiring(tmp_path: Path) -> None:
    orig = _make_synthetic_fastconformer(seed=45)
    _add_biases(orig)
    target = 1000.0
    sums = [target / 2.0, target / 0.0087**2, 4.0 * target]
    min_var = [1e-9, 19.0, 19.0]
    floor = math.sqrt(LN_EPS_FP16 / (LN_MAX_EPS_OVER_MIN_VAR * 19.0))

    _, blind = balance_residual_stream_gauge(orig, layer_sum_x2=sums, target_sum_x2=target, min_alpha_l0=None)
    assert blind.metrics["alphas"][1] == pytest.approx(0.0087) and blind.metrics["recommended_ln_guard"] == "none"
    assert blind.metrics["max_ln_eps_ratio"] is None and blind.metrics["variance_limited_layers"] == []

    patched, rep = balance_residual_stream_gauge(
        orig, layer_sum_x2=sums, target_sum_x2=target, min_alpha_l0=None, layer_min_var=min_var
    )
    m = rep.metrics
    assert m["alphas"] == [1.0, floor, 0.5] and m["max_ln_eps_ratio"] == LN_MAX_EPS_OVER_MIN_VAR
    # Layer 1 keeps eps / min_var at the budget and pays with the guard; layer 2 meets both bounds.
    assert m["variance_limited_layers"] == [1] and m["layers_needing_ln_guard"] == [1]
    assert m["recommended_ln_guard"] == "all"
    l0, l1, l2 = m["per_layer"]
    assert l1["variance_limited"] and not l2["variance_limited"] and not l0["variance_limited"]
    assert l1["eps_over_min_var_after"] == pytest.approx(LN_MAX_EPS_OVER_MIN_VAR)
    assert l2["eps_over_min_var_after"] < LN_MAX_EPS_OVER_MIN_VAR and l2["sum_x2_after"] == pytest.approx(target)
    assert l1["sum_x2_after"] > target
    # Fewer weights are pushed under the FP16 normal range than by the unfloored gauge.
    assert m["fp16_subnormal_entries_after"] <= blind.metrics["fp16_subnormal_entries_after"]
    assert np.allclose(
        patched["encoder.layers.0.norm_out.weight"], floor * orig["encoder.layers.0.norm_out.weight"]
    )
    assert _logits_pair(orig, patched, 815) < 2e-2

    # fix CLI: an audit report with raw_ln_min_var feeds the floor; one without it keeps the old alphas.
    src = tmp_path / "src"
    save_safetensors_numpy(src / "model.safetensors", orig)
    t12 = LN_UNGUARDED_TARGET_SUM_X2
    rows = [
        {"layer": 1, "raw_ln_max_sum_x2": t12 / 0.0087**2, "raw_ln_min_var": 19.0},
        {"layer": 0, "raw_ln_max_sum_x2": t12 / 2.0, "raw_ln_min_var": 1e-9},
        {"layer": 2, "raw_ln_max_sum_x2": 4.0 * t12, "raw_ln_min_var": 19.0},
    ]
    with_var = tmp_path / "audit_var.json"
    with_var.write_text(json.dumps({"per_layer_max": rows}), encoding="utf-8")
    without_var = tmp_path / "audit_plain.json"
    plain_rows = [{k: v for k, v in row.items() if k != "raw_ln_min_var"} for row in rows]
    without_var.write_text(json.dumps({"per_layer_max": plain_rows}), encoding="utf-8")

    def fix(tag: str, audit: Path, *extra: str) -> dict:
        out_json = tmp_path / f"{tag}.json"
        argv = ["fix", "--model", str(src), "--out", str(tmp_path / tag), "--balance-residual"]
        assert main([*argv, "--residual-audit-json", str(audit), "--json", str(out_json), *extra]) == 0
        return json.loads(out_json.read_text(encoding="utf-8"))["steps"][0]["metrics"]

    m_var = fix("var", with_var)
    assert m_var["alphas"] == pytest.approx([1.0, floor, 0.5]) and m_var["variance_limited_layers"] == [1]
    assert m_var["max_eps_over_min_var_after"] == pytest.approx(LN_EPS_FP16 / 1e-9)  # layer 0: unscaled, unfloored
    assert max(r["eps_over_min_var_after"] for r in m_var["per_layer"][1:]) <= LN_MAX_EPS_OVER_MIN_VAR * (1 + 1e-12)
    m_plain = fix("plain", without_var)
    assert m_plain["alphas"] == pytest.approx([1.0, 0.0087, 0.5]) and m_plain["max_ln_eps_ratio"] is None
    m_loose = fix("loose", with_var, "--residual-max-ln-eps-ratio", "8e-3")
    assert m_loose["alphas"][1] == pytest.approx(floor / 2.0) and m_loose["max_ln_eps_ratio"] == 8e-3


def test_balance_residual_stream_gauge_invariance_scaled_set_and_report() -> None:
    orig = _make_synthetic_fastconformer(seed=41)
    _add_biases(orig)
    snap = {k: v.copy() for k, v in orig.items()}
    target = 1000.0
    sums = [target * 400.0, target * 4.0, target / 2.0]  # alphas 0.05, 0.5, 1.0

    patched, report = balance_residual_stream_gauge(orig, layer_sum_x2=sums, target_sum_x2=target, min_alpha_l0=None)
    assert all(np.array_equal(orig[k], v) for k, v in snap.items())  # copy-on-write
    m = report.metrics
    assert np.allclose(m["alphas"], [0.05, 0.5, 1.0])
    assert m["layers_needing_ln_guard"] == [] and m["recommended_ln_guard"] == "none"
    assert math.isclose(m["max_sum_x2_after_unguarded_layers"], target, rel_tol=1e-9)

    # Exactly the stream writers of the scaled layers change: base (weight, bias) and four branches (+ biases).
    branches = ("feed_forward1.linear2", "self_attn.linear_out", "conv.pointwise_conv2", "feed_forward2.linear2")
    expected = {"encoder.pre_encode.out.weight", "encoder.pre_encode.out.bias"}
    expected |= {f"encoder.layers.0.norm_out.{part}" for part in ("weight", "bias")}
    expected |= {f"encoder.layers.{i}.{b}.{part}" for i in (0, 1) for b in branches for part in ("weight", "bias")}
    assert set(report.changed_tensors) == expected
    assert np.allclose(patched["encoder.pre_encode.out.bias"], 0.05 * orig["encoder.pre_encode.out.bias"])
    assert np.allclose(patched["encoder.layers.0.norm_out.weight"], 0.5 * orig["encoder.layers.0.norm_out.weight"])
    assert np.allclose(
        patched["encoder.layers.1.conv.pointwise_conv2.bias"], 0.5 * orig["encoder.layers.1.conv.pointwise_conv2.bias"]
    )
    assert np.array_equal(patched["encoder.layers.2.norm_out.weight"], orig["encoder.layers.2.norm_out.weight"])
    assert np.array_equal(patched["joint.enc.weight"], orig["joint.enc.weight"])

    # Function preserved up to the LayerNorm epsilon (1e-5 against O(1) variances scaled by alpha^2 >= 2.5e-3).
    assert _logits_pair(orig, patched, 811) < 2e-2
    # Composes with the exact gauges, in either order.
    canon, _ = center_residual_nullspace(orig)
    canon, _ = balance_mha_gauges(canon, mode=BalanceMode.L2)
    assert _logits_pair(orig, apply_residual_scale_gauge(canon, [0.25, 0.5, 0.75]), 812) < 2e-2

    # Layer-0 clamp: the stream stays above target there, so the report asks for the layer-0 guard.
    clamped, rep_c = balance_residual_stream_gauge(
        orig, layer_sum_x2=sums, target_sum_x2=target, min_alpha_l0=0.2, layer_min_var=[2.0, 1.0, 0.5]
    )
    mc = rep_c.metrics
    assert mc["alphas"][0] == 0.2 and mc["layers_needing_ln_guard"] == [0] and mc["recommended_ln_guard"] == "l0"
    assert mc["per_layer"][0]["sum_x2_after"] == pytest.approx(sums[0] * 0.04)
    assert mc["per_layer"][1]["eps_over_min_var_after"] == pytest.approx(2.0**-14 / 0.25)
    assert mc["max_eps_over_min_var_after"] == pytest.approx(2.0**-14 / (2.0 * 0.04))
    assert _logits_pair(orig, clamped, 813) < 2e-2
    # Two layers over target (a clamp that does not exist for layer 1 cannot happen; force it through alphas = 1).
    _, rep_all = balance_residual_stream_gauge(orig, layer_sum_x2=[0.0, 0.0, 0.0], target_sum_x2=target)
    assert rep_all.changed_tensors == () and rep_all.rel_l2_weight_delta == 0.0

    with pytest.raises(ValueError):
        balance_residual_stream_gauge(orig, layer_sum_x2=[1.0, 2.0])
    with pytest.raises(ValueError):
        balance_residual_stream_gauge(orig, layer_sum_x2=sums, layer_min_var=[1.0])
    with pytest.raises(ValueError):
        apply_residual_scale_gauge(orig, [1.0, 0.0, 1.0])
    broken = {k: v for k, v in orig.items() if k != "encoder.layers.1.self_attn.linear_out.weight"}
    with pytest.raises(KeyError):
        apply_residual_scale_gauge(broken, [0.5, 0.5, 0.5])


def test_residual_gauge_reports_q8_floor_promotion_and_fix_cli(tmp_path: Path) -> None:
    orig = _make_synthetic_fastconformer(seed=43)
    # Rows whose INT8 scale already sits near the 2^-14 FP16 floor: scaling the matrix down pushes them under it.
    key = "encoder.layers.1.feed_forward2.linear2.weight"
    orig[key] = (orig[key] / np.max(np.abs(orig[key])) * np.float32(0.02)).astype(np.float32)
    _, rep = balance_residual_stream_gauge(
        orig, layer_sum_x2=[1.0, 1e6, 1.0], target_sum_x2=100.0, min_alpha_l0=None
    )
    assert rep.metrics["ane_q8_newly_promoted_matrices"] == [key]
    assert rep.metrics["fp16_subnormal_entries_after"] > rep.metrics["fp16_subnormal_entries_before"]

    src = tmp_path / "src"
    plain = _make_synthetic_fastconformer(seed=44)
    src_sha = save_safetensors_numpy(src / "model.safetensors", plain)
    audit = tmp_path / "audit.json"
    target = LN_UNGUARDED_TARGET_SUM_X2
    rows = [{"layer": i, "raw_ln_max_sum_x2": s} for i, s in ((2, target), (0, 1e9), (1, 16.0 * target))]
    audit.write_text(__import__("json").dumps({"per_layer_max": rows}), encoding="utf-8")
    argv = ["fix", "--model", str(src), "--out", str(tmp_path / "out"), "--balance-residual"]
    assert main([*argv, "--residual-audit-json", str(audit), "--json", str(tmp_path / "fix.json")]) == 0
    manifest = __import__("json").loads((tmp_path / "fix.json").read_text(encoding="utf-8"))
    (step,) = manifest["steps"]
    assert step["name"] == "balance_residual_stream_gauge"
    assert step["metrics"]["alphas"] == [0.05, 0.25, 1.0]  # rows sorted by layer, layer 0 clamped at the default
    assert step["metrics"]["recommended_ln_guard"] == "l0"
    assert sha256_file(src / "model.safetensors") == src_sha
    patched = load_safetensors_numpy(tmp_path / "out" / "model.safetensors")
    assert _logits_pair(plain, patched, 814) < 2e-2

    assert main([*argv[:4], str(tmp_path / "all"), *argv[5:], "--residual-audit-json", str(audit),
                 "--residual-min-alpha-l0", "none", "--residual-target-sum-x2", "4096",
                 "--json", str(tmp_path / "all.json")]) == 0  # fmt: skip
    step_all = __import__("json").loads((tmp_path / "all.json").read_text(encoding="utf-8"))["steps"][0]
    assert step_all["metrics"]["recommended_ln_guard"] == "none"
    assert step_all["metrics"]["alphas"][0] == pytest.approx(math.sqrt(4096.0 / 1e9))


def test_pre_ln_balance_softmax_nullspace_stats_and_muon(tmp_path: Path) -> None:
    from functools import partial

    import mlx.core as mx
    import mlx.optimizers as optim

    orig = _make_synthetic_fastconformer(seed=101, d_model=32, ff_dim=64, joint_dim=24)
    # Build a full-vocab sized head so center_joint_softmax_nullspace & stats can check softmax slicing.
    from ane_weights.types import OUTPUTS, VOCAB

    rng = np.random.default_rng(102)
    orig["joint.joint_net.2.weight"] = (rng.normal(0.0, 0.1, size=(OUTPUTS, 24)) + 0.65).astype(np.float32)
    orig["joint.joint_net.2.bias"] = (rng.normal(0.0, 0.1, size=(OUTPUTS,)) - 0.35).astype(np.float32)

    pre_ln_bal, rep_ln = balance_pre_ln_columns(orig, max_scale=4.0)
    assert rep_ln.metrics["blocks_balanced"] == 3 * 4 + 1
    assert rep_ln.metrics["col_norm_cv_max_after"] <= rep_ln.metrics["col_norm_cv_max_before"]
    assert _logits_pair(orig, pre_ln_bal, 901) < 1e-4

    sm_centered, rep_sm = center_joint_softmax_nullspace(pre_ln_bal)
    assert abs(rep_sm.metrics["tok_weight_mean_after"]) < 1e-6
    assert abs(rep_sm.metrics["dur_weight_mean_after"]) < 1e-6
    assert abs(rep_sm.metrics["tok_bias_mean_after"]) < 1e-6
    # Post-softmax probabilities stay identical across the nullspace shift.
    x_h = rng.normal(0.0, 1.0, size=(8, 24)).astype(np.float64)
    w_tok0 = pre_ln_bal["joint.joint_net.2.weight"][: VOCAB + 1].T
    b_tok0 = pre_ln_bal["joint.joint_net.2.bias"][: VOCAB + 1]
    w_tok1 = sm_centered["joint.joint_net.2.weight"][: VOCAB + 1].T
    b_tok1 = sm_centered["joint.joint_net.2.bias"][: VOCAB + 1]
    z0 = x_h @ w_tok0 + b_tok0
    z1 = x_h @ w_tok1 + b_tok1
    p0 = np.exp(z0 - z0.max(axis=1, keepdims=True))
    p1 = np.exp(z1 - z1.max(axis=1, keepdims=True))
    assert np.max(np.abs(p0 / p0.sum(axis=1, keepdims=True) - p1 / p1.sum(axis=1, keepdims=True))) < 1e-5

    src_dir = tmp_path / "m"
    save_safetensors_numpy(src_dir / "model.safetensors", sm_centered)
    stats_out = tmp_path / "stats.json"
    assert main(["stats", "--model", str(src_dir), "--json", str(stats_out)]) == 0
    stats_data = json.loads(stats_out.read_text(encoding="utf-8"))
    assert len(stats_data["per_layer"]) == 3
    assert stats_data["softmax_health"]["tok_weight_mean"] == pytest.approx(0.0, abs=1e-5)
    assert 0.0 < stats_data["median_eff_rank_ratio"] <= 1.0

    # Without SVD the effective rank is absent (null), never a NaN token that strict JSON parsers reject.
    def _reject(token: str) -> None:
        raise AssertionError(f"non-strict JSON constant {token}")

    assert main(["stats", "--model", str(src_dir), "--no-svd", "--json", str(stats_out)]) == 0
    no_svd = json.loads(stats_out.read_text(encoding="utf-8"), parse_constant=_reject)
    assert no_svd["median_eff_rank_ratio"] is None
    assert no_svd["softmax_health"]["head_eff_rank_ratio"] is None

    # Verify MuonHybridOptimizer compiles cleanly with mx.compile and decreases loss on a quadratic target.
    p_tree = {"w": mx.zeros((16, 16), dtype=mx.float32), "b": mx.zeros((16,), dtype=mx.float32)}
    target_w = mx.eye(16, dtype=mx.float32) * 0.25
    target_b = mx.ones((16,), dtype=mx.float32) * 0.1
    sched = lambda step: mx.array(0.005, dtype=mx.float32)  # noqa: E731
    opt = MuonHybridOptimizer(sched, weight_decay=0.0)
    opt.init(p_tree)

    def _loss(tree):
        return mx.mean((tree["w"] - target_w) ** 2) + mx.mean((tree["b"] - target_b) ** 2)

    vg = mx.value_and_grad(_loss)

    @partial(mx.compile, inputs=[p_tree, opt.state], outputs=[p_tree, opt.state])
    def _step(grads):
        clipped, _ = optim.clip_grad_norm(grads, 1.0)
        opt.update(p_tree, clipped)

    loss0 = float(_loss(p_tree))
    for _ in range(25):
        _, g = vg(p_tree)
        _step(g)
        mx.eval(p_tree, opt.state)
    assert float(_loss(p_tree)) < 0.2 * loss0


def _mha_forward_np(
    w: dict[str, np.ndarray],
    x: np.ndarray,
    *,
    heads: int = 4,
    prefix: str = "",
) -> np.ndarray:
    """Standard multi-head self-attention forward pass for generic `*_proj` blocks."""
    b, t, d = x.shape
    hd = d // heads
    q = x @ w[prefix + "q_proj.weight"].T + w.get(prefix + "q_proj.bias", np.float32(0.0))
    k = x @ w[prefix + "k_proj.weight"].T + w.get(prefix + "k_proj.bias", np.float32(0.0))
    v = x @ w[prefix + "v_proj.weight"].T + w.get(prefix + "v_proj.bias", np.float32(0.0))
    qh = q.reshape(b, t, heads, hd).transpose(0, 2, 1, 3)
    kh = k.reshape(b, t, heads, hd).transpose(0, 2, 1, 3)
    vh = v.reshape(b, t, heads, hd).transpose(0, 2, 1, 3)
    scores = np.matmul(qh, np.swapaxes(kh, -2, -1)) * np.float32(1.0 / math.sqrt(hd))
    scores -= np.max(scores, axis=-1, keepdims=True)
    probs = np.exp(scores) / np.sum(np.exp(scores), axis=-1, keepdims=True)
    o = np.matmul(probs, vh).transpose(0, 2, 1, 3).reshape(b, t, d)
    return (o @ w[prefix + "out_proj.weight"].T + w.get(prefix + "out_proj.bias", np.float32(0.0))).astype(np.float32)


def test_universal_key_and_value_bias_gauges_exact_invariance() -> None:
    orig = _make_synthetic_fastconformer(seed=311)
    _add_biases(orig)
    snap = {k: v.copy() for k, v in orig.items()}

    zk, rep_k = zero_attention_key_bias(orig)
    assert all(np.array_equal(orig[k], v) for k, v in snap.items())
    assert rep_k.metrics["biases_zeroed"] == 6
    for i in range(3):
        p = f"encoder.layers.{i}.self_attn."
        assert not np.any(zk[p + "linear_k.bias"])
        assert not np.any(zk[p + "linear_pos.bias"])
    assert _logits_pair(orig, zk, 312) < 1e-5

    fv, rep_v = fold_attention_value_bias(zk)
    assert rep_v.metrics["layers_folded"] == 3
    for i in range(3):
        p = f"encoder.layers.{i}.self_attn."
        assert not np.any(fv[p + "linear_v.bias"])
    assert _logits_pair(orig, fv, 312) < 1e-5

    # Generic MHA block (v_proj / out_proj / k_proj) + RoPE skip for k_proj.bias + skip missing out_proj.bias.
    rng = np.random.default_rng(313)
    mha = {
        "attn.q_proj.weight": rng.normal(0.0, 0.15, (32, 32)).astype(np.float32),
        "attn.q_proj.bias": rng.normal(0.0, 0.2, (32,)).astype(np.float32),
        "attn.k_proj.weight": rng.normal(0.0, 0.15, (32, 32)).astype(np.float32),
        "attn.k_proj.bias": rng.normal(0.0, 0.5, (32,)).astype(np.float32),
        "attn.v_proj.weight": rng.normal(0.0, 0.15, (32, 32)).astype(np.float32),
        "attn.v_proj.bias": rng.normal(0.0, 0.4, (32,)).astype(np.float32),
        "attn.out_proj.weight": rng.normal(0.0, 0.15, (32, 32)).astype(np.float32),
        "attn.out_proj.bias": rng.normal(0.0, 0.2, (32,)).astype(np.float32),
    }
    x_mha = rng.normal(0.0, 1.5, (2, 8, 32)).astype(np.float32)
    y0 = _mha_forward_np(mha, x_mha, prefix="attn.")
    mha_k, _ = zero_attention_key_bias(mha)
    assert not np.any(mha_k["attn.k_proj.bias"])
    mha_kv, _ = fold_attention_value_bias(mha_k)
    assert not np.any(mha_kv["attn.v_proj.bias"])
    assert float(np.max(np.abs(_mha_forward_np(mha_kv, x_mha, prefix="attn.") - y0))) < 1e-5

    # RoPE checkpoint must leave k_proj.bias untouched; missing out_proj.bias skips fold safely.
    rope_mha = {**mha, "attn.rotary_emb.inv_freq": np.ones(4, dtype=np.float32)}
    rope_k, rep_rk = zero_attention_key_bias(rope_mha)
    assert rep_rk.metrics["skipped_rope_k_bias"] is True
    assert np.array_equal(rope_k["attn.k_proj.bias"], mha["attn.k_proj.bias"])
    no_ob = {k: v for k, v in mha.items() if k != "attn.out_proj.bias"}
    no_ob_out, rep_no_ob = fold_attention_value_bias(no_ob)
    assert rep_no_ob.metrics["layers_folded"] == 0
    assert np.array_equal(no_ob_out["attn.v_proj.bias"], no_ob["attn.v_proj.bias"])


def test_rotate_mha_head_gauge_exact_invariance_q8_gate_and_rope_safety() -> None:
    orig = _make_synthetic_fastconformer(seed=321, d_model=128, heads=4, ff_dim=128)
    _add_biases(orig, d_model=128)
    # Inject per-row Q8 outliers (> 0.04) in head 0 (rows 0..31) and column spikes in head 1 (cols 32..63) of W_O.
    p0 = "encoder.layers.0.self_attn."
    for key in (p0 + "linear_v.weight", p0 + "linear_q.weight", p0 + "linear_k.weight", p0 + "linear_pos.weight"):
        orig[key][0, :] = 0.0039
        orig[key][0, 0] = 1.0
    orig[p0 + "linear_out.weight"][:, :] = 0.0039
    orig[p0 + "linear_out.weight"][:, 32] = 1.0  # head 1 (cols 32..63) dominates row peaks of linear_out

    before_vo = max(
        float(np.max(_rows_q8_rel_l2_max(orig[p0 + "linear_v.weight"][:32]))),
        float(np.max(_rows_q8_rel_l2_max(orig[p0 + "linear_out.weight"]))),
    )
    before_qk = max(
        float(np.max(_rows_q8_rel_l2_max(orig[p0 + k][:32])))
        for k in ("linear_q.weight", "linear_k.weight", "linear_pos.weight")
    )
    assert before_vo > 0.04 and before_qk > 0.04

    rot, rep = rotate_mha_head_gauge(orig)
    assert rep.metrics["vo_heads_rotated"] >= 1
    assert rep.metrics["qk_heads_rotated"] >= 1
    assert rep.metrics["worst_q8_rel_l2_after"] <= rep.metrics["worst_q8_rel_l2_before"]
    assert _logits_pair(orig, rot, 322) < 1e-4

    after_vo = max(
        float(np.max(_rows_q8_rel_l2_max(rot[p0 + "linear_v.weight"][:32]))),
        float(np.max(_rows_q8_rel_l2_max(rot[p0 + "linear_out.weight"]))),
    )
    after_qk = max(
        float(np.max(_rows_q8_rel_l2_max(rot[p0 + k][:32])))
        for k in ("linear_q.weight", "linear_k.weight", "linear_pos.weight")
    )
    assert after_vo < before_vo and after_qk < before_qk

    # When RoPE keys are present, Q/K/pos are never rotated while V/O still rotates safely.
    rng = np.random.default_rng(323)
    mha = {
        "rotary_emb.inv_freq": np.ones(4, dtype=np.float32),
        "q_proj.weight": rng.normal(0.0, 0.02, (32, 32)).astype(np.float32),
        "k_proj.weight": rng.normal(0.0, 0.02, (32, 32)).astype(np.float32),
        "v_proj.weight": rng.normal(0.0, 0.02, (32, 32)).astype(np.float32),
        "out_proj.weight": rng.normal(0.0, 0.02, (32, 32)).astype(np.float32),
    }
    mha["q_proj.weight"][0, 0] = 3.0
    mha["v_proj.weight"][0, 0] = 3.0
    x_mha = rng.normal(0.0, 1.0, (2, 6, 32)).astype(np.float32)
    y0 = _mha_forward_np(mha, x_mha)
    mha_rot, rep_rope = rotate_mha_head_gauge(mha, head_dim=8)
    assert rep_rope.metrics["skipped_rope_qk"] is True
    assert rep_rope.metrics["qk_heads_rotated"] == 0 and rep_rope.metrics["vo_heads_rotated"] >= 1
    assert np.array_equal(mha_rot["q_proj.weight"], mha["q_proj.weight"])
    assert np.array_equal(mha_rot["k_proj.weight"], mha["k_proj.weight"])
    assert float(np.max(np.abs(_mha_forward_np(mha_rot, x_mha) - y0))) < 1e-5


def test_sort_q4_group_permutations_and_static_accumulator_certificate() -> None:
    orig = _make_synthetic_fastconformer(seed=331)
    # Mix large and small row scales inside FFN linear1 so 32-row Q4 groups have high norm variance.
    rng = np.random.default_rng(332)
    row_scales = rng.uniform(0.05, 1.0, size=(64, 1)).astype(np.float32)
    for i in range(3):
        p = f"encoder.layers.{i}."
        orig[p + "feed_forward1.linear1.weight"] *= row_scales
        orig[p + "feed_forward1.linear1.bias"] = rng.normal(0.0, 0.2, (64,)).astype(np.float32)
        orig[p + "feed_forward2.linear1.weight"] *= row_scales

    # Also test generic fc1/fc2 block.
    orig["mlp.fc1.weight"] = (rng.normal(0.0, 0.1, (64, 32)) * row_scales).astype(np.float32)
    orig["mlp.fc1.bias"] = rng.normal(0.0, 0.1, (64,)).astype(np.float32)
    orig["mlp.fc2.weight"] = rng.normal(0.0, 0.1, (32, 64)).astype(np.float32)

    perm_w, rep_p = sort_q4_group_permutations(orig, group_size=32)
    assert rep_p.metrics["pairs_permuted"] == 7
    assert rep_p.metrics["mean_group_norm_std_after"] < rep_p.metrics["mean_group_norm_std_before"]
    norms_sorted = np.linalg.norm(perm_w["encoder.layers.0.feed_forward1.linear1.weight"].astype(np.float64), axis=1)
    assert np.all(np.diff(norms_sorted) >= -1e-7)
    assert _logits_pair(orig, perm_w, 333) < 1e-5

    x_mlp = rng.normal(0.0, 1.0, (4, 32)).astype(np.float32)
    y_mlp0 = _silu_np(x_mlp @ orig["mlp.fc1.weight"].T + orig["mlp.fc1.bias"]) @ orig["mlp.fc2.weight"].T
    y_mlp1 = _silu_np(x_mlp @ perm_w["mlp.fc1.weight"].T + perm_w["mlp.fc1.bias"]) @ perm_w["mlp.fc2.weight"].T
    assert float(np.max(np.abs(y_mlp0 - y_mlp1))) < 1e-5

    # Static post-LN accumulator certificate against ANE_M2_ACC_LIMIT.
    cert_safe = static_accumulator_certificate(orig)
    assert cert_safe["acc_limit"] == ANE_M2_ACC_LIMIT
    assert len(cert_safe["certified_safe_ops"]) == 3 * 6 + 1
    assert cert_safe["audit_required_ops"] == []
    assert cert_safe["worst_bound"] < ANE_M2_ACC_LIMIT

    # Push one op above 32,768 analytically and verify it moves to audit_required_ops.
    hot = {k: v.copy() for k, v in orig.items()}
    hot_key = "encoder.layers.1.feed_forward1.linear1.weight"
    hot[hot_key][0, :] = 1000.0
    cert_hot = static_accumulator_certificate(hot)
    assert hot_key in cert_hot["audit_required_ops"]
    assert cert_hot["worst_bound"] >= ANE_M2_ACC_LIMIT
    assert cert_hot["details"][hot_key]["certified_safe"] is False


def test_rotate_mha_head_gauge_checks_pos_bias_finiteness() -> None:
    """rotate_mha_head_gauge must not commit a head rotation that overflows FP16 pos_bias_u/v."""
    rng = np.random.default_rng(701)
    wq = rng.normal(0.0, 0.25, size=(16, 128)).astype(np.float32)
    wk = rng.normal(0.0, 0.25, size=(16, 128)).astype(np.float32)
    # Worst-case Q8 outlier in row 0 so Hadamard rotation strictly improves head 0 when pos_bias stays finite.
    wq[0, :] = 0.0039
    wq[0, 0] = 1.0
    wk[0, :] = 0.0039
    wk[0, 0] = 1.0
    base = {
        "encoder.layers.0.self_attn.linear_q.weight": wq,
        "encoder.layers.0.self_attn.linear_k.weight": wk,
        "encoder.layers.0.self_attn.pos_bias_u": np.zeros((2, 8), dtype=np.float32),
        "encoder.layers.0.self_attn.pos_bias_v": np.zeros((2, 8), dtype=np.float32),
    }
    _, rep_ok = rotate_mha_head_gauge(base, head_dim=8)
    assert rep_ok.metrics["qk_heads_rotated"] >= 1

    # FP16 pos_bias_u where H_8 @ u[0] sums 8 entries of 30000 / sqrt(8) ~= 84853 > FP16_MAX (65504) -> inf!
    pos_u = np.zeros((2, 8), dtype=np.float16)
    pos_u[0, :] = np.float16(30000.0)
    pos_v = np.zeros((2, 8), dtype=np.float16)
    weights = {
        **base,
        "encoder.layers.0.self_attn.pos_bias_u": pos_u,
        "encoder.layers.0.self_attn.pos_bias_v": pos_v,
    }
    rot, rep = rotate_mha_head_gauge(weights, head_dim=8)
    assert np.all(np.isfinite(rot["encoder.layers.0.self_attn.pos_bias_u"]))
    assert rep.metrics["qk_heads_rotated"] == 0
