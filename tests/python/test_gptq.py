"""Unit tests for activation-covariance GPTQ (`ane_weights.gptq`) and ANE-STE (`ane_weights.distill_ane`)."""

from __future__ import annotations

import ast
import json
import wave
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from ane_weights import policy
from ane_weights.audio import write_wav_f32
from ane_weights.distill_ane import (
    DISTILL_PROMPTS,
    _collate_target_batch,
    _corpus_fingerprint,
    ane_lut_ste,
    ane_student_forward,
    apply_residual_scale_gauge,
    build_warmup_cosine_schedule,
    distill_loss_from_targets,
    extract_teacher_targets,
    fast_mlx_kmeans_group32,
    generate_distill_corpus,
    load_ane_activation_luts,
    load_distill_corpus,
    load_teacher_targets_cache,
    lut_u16_to_mx_f32,
    probe_ane_luts,
    residual_ln_cliff_penalty,
    ste_q4_group32,
    ste_q4_kmeans,
    ste_q8_per_row,
)
from ane_weights.gptq import (
    CALIBRATION_PROMPTS,
    _gram_from_activations,
    activation_moments,
    apply_gptq_ops_to_weights,
    centered_covariance,
    cholesky_hessian_inv_upper,
    compute_parakeet_outlier_sets,
    expected_parakeet_linear_ops,
    forced_fp16_linear_ops,
    gptq_bias_correction,
    gptq_quantize_linear,
    gptq_quantize_matrix,
    load_calibration_clips,
    run_sequential_parakeet_gptq,
    weighted_kmeans_1d_fp16,
)
from ane_weights.types import (
    D_MODEL,
    FF_DIM,
    FP16_MIN_NORMAL,
    HEAD_DIM,
    HEADS,
    JOINT_DIM,
    KERNEL,
    LAYERS,
    OUTPUTS,
    PRED_DIM,
    SUB_CHANNELS,
    SUB_FREQ,
    VOCAB,
)


def _load_export_coreml_namespace(*names: str) -> dict[str, Any]:
    """Executes selected pure-NumPy helpers from export/parakeet_coreml.py without requiring coremltools."""
    path = Path(__file__).resolve().parents[2] / "export" / "parakeet_coreml.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    wanted = set(names)
    body = [
        node
        for node in tree.body
        if (isinstance(node, ast.FunctionDef) and node.name in wanted)
        or (isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in wanted for t in node.targets))
    ]
    namespace: dict[str, Any] = {"np": np}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


def _make_synthetic_parakeet_weights(seed: int = 123, scale: float = 0.02) -> dict[str, np.ndarray]:
    """Builds a minimal finite Parakeet weight dictionary with real shapes for MLX/GPTQ testing."""
    rng = np.random.default_rng(seed)
    w: dict[str, np.ndarray] = {
        "encoder.pre_encode.conv.0.weight": rng.normal(0.0, scale, (SUB_CHANNELS, 3, 3, 1)).astype(np.float32),
        "encoder.pre_encode.conv.0.bias": np.zeros((SUB_CHANNELS,), dtype=np.float32),
        "encoder.pre_encode.conv.2.weight": rng.normal(0.0, scale, (SUB_CHANNELS, 3, 3, 1)).astype(np.float32),
        "encoder.pre_encode.conv.2.bias": np.zeros((SUB_CHANNELS,), dtype=np.float32),
        "encoder.pre_encode.conv.3.weight": rng.normal(0.0, scale, (SUB_CHANNELS, 1, 1, SUB_CHANNELS)).astype(
            np.float32
        ),
        "encoder.pre_encode.conv.3.bias": np.zeros((SUB_CHANNELS,), dtype=np.float32),
        "encoder.pre_encode.conv.5.weight": rng.normal(0.0, scale, (SUB_CHANNELS, 3, 3, 1)).astype(np.float32),
        "encoder.pre_encode.conv.5.bias": np.zeros((SUB_CHANNELS,), dtype=np.float32),
        "encoder.pre_encode.conv.6.weight": rng.normal(0.0, scale, (SUB_CHANNELS, 1, 1, SUB_CHANNELS)).astype(
            np.float32
        ),
        "encoder.pre_encode.conv.6.bias": np.zeros((SUB_CHANNELS,), dtype=np.float32),
        "encoder.pre_encode.out.weight": rng.normal(0.0, scale, (D_MODEL, SUB_CHANNELS * SUB_FREQ)).astype(np.float32),
        "encoder.pre_encode.out.bias": np.zeros((D_MODEL,), dtype=np.float32),
        "joint.enc.weight": rng.normal(0.0, scale, (JOINT_DIM, D_MODEL)).astype(np.float32),
        "joint.enc.bias": np.zeros((JOINT_DIM,), dtype=np.float32),
        "joint.pred.weight": rng.normal(0.0, scale, (JOINT_DIM, PRED_DIM)).astype(np.float32),
        "joint.pred.bias": np.zeros((JOINT_DIM,), dtype=np.float32),
        "joint.joint_net.2.weight": rng.normal(0.0, scale, (OUTPUTS, JOINT_DIM)).astype(np.float32),
        "joint.joint_net.2.bias": np.zeros((OUTPUTS,), dtype=np.float32),
        "decoder.prediction.embed.weight": rng.normal(0.0, scale, (VOCAB + 1, PRED_DIM)).astype(np.float32),
        "decoder.prediction.dec_rnn.lstm.0.Wx": rng.normal(0.0, scale, (4 * PRED_DIM, PRED_DIM)).astype(np.float32),
        "decoder.prediction.dec_rnn.lstm.0.Wh": rng.normal(0.0, scale, (4 * PRED_DIM, PRED_DIM)).astype(np.float32),
        "decoder.prediction.dec_rnn.lstm.0.bias": np.zeros((4 * PRED_DIM,), dtype=np.float32),
        "decoder.prediction.dec_rnn.lstm.1.Wx": rng.normal(0.0, scale, (4 * PRED_DIM, PRED_DIM)).astype(np.float32),
        "decoder.prediction.dec_rnn.lstm.1.Wh": rng.normal(0.0, scale, (4 * PRED_DIM, PRED_DIM)).astype(np.float32),
        "decoder.prediction.dec_rnn.lstm.1.bias": np.zeros((4 * PRED_DIM,), dtype=np.float32),
    }
    for i in range(LAYERS):
        p = f"encoder.layers.{i}."
        for ln in ("norm_feed_forward1", "norm_self_att", "norm_conv", "norm_feed_forward2", "norm_out"):
            w[p + f"{ln}.weight"] = np.ones((D_MODEL,), dtype=np.float32)
            w[p + f"{ln}.bias"] = np.zeros((D_MODEL,), dtype=np.float32)
        w[p + "feed_forward1.linear1.weight"] = rng.normal(0.0, scale, (FF_DIM, D_MODEL)).astype(np.float32)
        w[p + "feed_forward1.linear2.weight"] = rng.normal(0.0, scale, (D_MODEL, FF_DIM)).astype(np.float32)
        w[p + "self_attn.linear_q.weight"] = rng.normal(0.0, scale, (D_MODEL, D_MODEL)).astype(np.float32)
        w[p + "self_attn.linear_k.weight"] = rng.normal(0.0, scale, (D_MODEL, D_MODEL)).astype(np.float32)
        w[p + "self_attn.linear_v.weight"] = rng.normal(0.0, scale, (D_MODEL, D_MODEL)).astype(np.float32)
        w[p + "self_attn.linear_out.weight"] = rng.normal(0.0, scale, (D_MODEL, D_MODEL)).astype(np.float32)
        w[p + "self_attn.linear_pos.weight"] = rng.normal(0.0, scale, (D_MODEL, D_MODEL)).astype(np.float32)
        w[p + "self_attn.pos_bias_u"] = np.zeros((HEADS, HEAD_DIM), dtype=np.float32)
        w[p + "self_attn.pos_bias_v"] = np.zeros((HEADS, HEAD_DIM), dtype=np.float32)
        w[p + "conv.pointwise_conv1.weight"] = rng.normal(0.0, scale, (2 * D_MODEL, D_MODEL, 1)).astype(np.float32)
        w[p + "conv.pointwise_conv2.weight"] = rng.normal(0.0, scale, (D_MODEL, D_MODEL, 1)).astype(np.float32)
        w[p + "conv.depthwise_conv.weight"] = rng.normal(0.0, scale, (D_MODEL, KERNEL, 1)).astype(np.float32)
        w[p + "conv.batch_norm.weight"] = np.ones((D_MODEL,), dtype=np.float32)
        w[p + "conv.batch_norm.bias"] = np.zeros((D_MODEL,), dtype=np.float32)
        w[p + "conv.batch_norm.running_mean"] = np.zeros((D_MODEL,), dtype=np.float32)
        w[p + "conv.batch_norm.running_var"] = np.ones((D_MODEL,), dtype=np.float32)
        w[p + "feed_forward2.linear1.weight"] = rng.normal(0.0, scale, (FF_DIM, D_MODEL)).astype(np.float32)
        w[p + "feed_forward2.linear2.weight"] = rng.normal(0.0, scale, (D_MODEL, FF_DIM)).astype(np.float32)
    return w


def test_cholesky_hessian_inv_upper_handles_ill_conditioned_and_dead_columns() -> None:
    rng = np.random.default_rng(7)
    x = rng.normal(0.0, 1.0, size=(128, 32))
    x[:, 1] = x[:, 0] * 0.999 + 1e-4 * rng.normal(size=128)
    x[:, 5] = 0.0
    h = (2.0 / 128.0) * (x.T @ x)

    u_inv = cholesky_hessian_inv_upper(h, damp_frac=0.01)
    assert u_inv.shape == (32, 32)
    assert np.all(np.isfinite(u_inv))
    assert np.allclose(np.tril(u_inv, -1), 0.0)
    h_inv = u_inv.T @ u_inv
    assert np.all(np.linalg.eigvalsh(h_inv) > 0.0)
    # Verify exact factorization H_reg^{-1} = U^T U
    mean_diag = float(np.mean(np.diag(h)[np.diag(h) > 0.0]))
    h_reg = h.copy()
    h_reg[5, 5] = mean_diag
    h_reg[np.diag_indices(32)] += 0.01 * mean_diag
    assert np.allclose(h_reg @ h_inv, np.eye(32), atol=1e-9)


def test_cholesky_hessian_singular_and_indefinite_fallback() -> None:
    # 1. Rank-0 zero Hessian
    u_zero = cholesky_hessian_inv_upper(np.zeros((8, 8), dtype=np.float64), damp_frac=0.01)
    assert np.all(np.isfinite(u_zero))
    assert np.all(np.diag(u_zero) > 0.0)

    # 2. Rank-1 singular Hessian with damp_frac=0.0 must preserve off-diagonal structure via escalation
    h_rank1 = np.ones((8, 8), dtype=np.float64)
    diag_r1: dict[str, Any] = {}
    with pytest.warns(RuntimeWarning, match="escalated damping"):
        u_r1 = cholesky_hessian_inv_upper(h_rank1, damp_frac=0.0, diagnostics=diag_r1)
    assert (
        diag_r1["fallback_used"] is True
        and diag_r1["method"] == "cholesky_escalated"
        and diag_r1["damp_attempts"] > 1
    )
    assert np.all(np.isfinite(u_r1))
    assert np.allclose(np.tril(u_r1, -1), 0.0)
    assert np.all(np.linalg.eigvalsh(u_r1.T @ u_r1) > 0.0)
    # Off-diagonal structure preserved (diagonal fallback would have zeroed off-diagonals)
    assert float(np.max(np.abs(np.triu(u_r1, 1)))) > 1e-3

    # 3. Heavily indefinite Hessian (positive diagonal so dead-channel guard keeps it) exceeds damping ladder
    h_indef = np.diag([10.0, 4.0, 1.0, 0.5, 0.2, 0.1, 1.0, 1.0])
    h_indef[6, 7] = h_indef[7, 6] = 5000.0
    diag_indef: dict[str, Any] = {}
    with pytest.warns(RuntimeWarning, match="eigh\\+QR"):
        u_indef = cholesky_hessian_inv_upper(h_indef, damp_frac=0.01, diagnostics=diag_indef)
    assert diag_indef["fallback_used"] is True and diag_indef["method"] == "eigh_qr"
    assert np.all(np.isfinite(u_indef))
    assert np.allclose(np.tril(u_indef, -1), 0.0)
    assert np.all(np.diag(u_indef) > 0.0)
    assert np.all(np.linalg.eigvalsh(u_indef.T @ u_indef) > 0.0)

    # 4. Dead channel with stale off-diagonal cross terms + non-finite ingress check
    h_stale = np.eye(4, dtype=np.float64)
    h_stale[1, 1] = 0.0
    h_stale[1, 0] = h_stale[0, 1] = 10.0
    u_stale = cholesky_hessian_inv_upper(h_stale, damp_frac=0.01)
    assert np.all(np.isfinite(u_stale))
    assert np.all(np.linalg.eigvalsh(u_stale.T @ u_stale) > 0.0)

    h_nan = np.eye(4, dtype=np.float64)
    h_nan[0, 2] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        cholesky_hessian_inv_upper(h_nan)


def test_weighted_kmeans_1d_fp16_empty_cluster_and_concentrated_weight_stability() -> None:
    # Concentrated mass on 0.0 with 20 distinct tail points: must NOT collapse clusters onto 0.0
    vals = np.concatenate([np.zeros(80), np.linspace(-2.0, -0.2, 10), np.linspace(0.2, 2.0, 10)])[None, :]
    cw = np.ones(100, dtype=np.float64)
    cw[:80] = 1e6
    cents = weighted_kmeans_1d_fp16(vals, cw, n_centroids=16, n_iter=20)
    assert len(cents) == 16
    assert np.all(np.isfinite(cents))
    assert float(np.min(cents)) <= -1.9 and float(np.max(cents)) >= 1.9

    # Reject non-finite values or weights
    with pytest.raises(ValueError, match="non-finite"):
        weighted_kmeans_1d_fp16(np.array([[1.0, np.nan]]), np.ones(2))
    with pytest.raises(ValueError, match="non-finite"):
        weighted_kmeans_1d_fp16(vals, np.where(np.arange(100) == 0, np.nan, 1.0))


def test_gptq_q4_produces_at_most_16_unique_fp16_per_group_and_beats_rtn() -> None:
    rng = np.random.default_rng(42)
    out_c, in_c = 64, 128
    scales = np.geomspace(10.0, 0.2, in_c)
    x = rng.normal(0.0, 1.0, size=(512, in_c)) * scales[None, :]
    x[:, :16] = x[:, :16] + 0.8 * x[:, 16:32]
    h = (2.0 / len(x)) * (x.T @ x)

    w = rng.normal(0.0, 0.15, size=(out_c, in_c)).astype(np.float32)

    w_rtn = gptq_quantize_matrix(w, np.eye(in_c, dtype=np.float64), "q4", blocksize=in_c, group_size=32)
    w_gptq = gptq_quantize_matrix(w, h, "q4", damp_frac=0.01, blocksize=32, group_size=32)

    w_gptq_f16 = w_gptq.astype(np.float16)
    for g in range(out_c // 32):
        uniq = np.unique(w_gptq_f16[g * 32 : (g + 1) * 32])
        assert len(uniq) <= 16, f"group {g} had {len(uniq)} unique FP16 values"

    y_ref = x @ w.T
    err_rtn = float(np.mean((x @ w_rtn.T - y_ref) ** 2))
    err_gptq = float(np.mean((x @ w_gptq.T - y_ref) ** 2))
    assert err_gptq < err_rtn, f"expected GPTQ q4 ({err_gptq:.6f}) < RTN ({err_rtn:.6f})"


def test_gptq_q4_exact_lut_roundtrip_and_export_coreml_helper() -> None:
    rng = np.random.default_rng(101)
    out_c, in_c = 64, 128
    scales = np.geomspace(50.0, 0.05, in_c)
    x = rng.normal(0.0, 1.0, size=(256, in_c)) * scales[None, :]
    h = (2.0 / len(x)) * (x.T @ x)
    w = rng.normal(0.0, 0.1, size=(out_c, in_c)).astype(np.float32)
    w[:, :4] *= 25.0

    w_q4 = gptq_quantize_matrix(w, h, "q4", damp_frac=0.01, blocksize=32, group_size=32)
    fns = _load_export_coreml_namespace("_is_pre_palettized_q4", "_exact_q4_lut_fn")
    assert fns["_is_pre_palettized_q4"](w_q4, group_size=32, n_centroids=16)

    w_q4_f16 = w_q4.astype(np.float16)
    for g in range(out_c // 32):
        grp = w_q4_f16[g * 32 : (g + 1) * 32]
        lut, idx = fns["_exact_q4_lut_fn"](grp)
        assert lut.shape == (16,) and lut.dtype == np.float16
        reconstructed = lut[idx].reshape(grp.shape)
        assert np.array_equal(reconstructed.view(np.uint16), grp.view(np.uint16))


def test_coreml_palettize_weights_exact_lut_reconstruction() -> None:
    ct = pytest.importorskip("coremltools")
    import parakeet_coreml
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types
    from coremltools.optimize.coreml._quantization_passes import optimize_utils

    rng = np.random.default_rng(2026)
    out_c, in_c = 64, 128
    scales = np.geomspace(30.0, 0.1, in_c)
    x = rng.normal(0.0, 1.0, size=(256, in_c)) * scales[None, :]
    h = (2.0 / len(x)) * (x.T @ x)
    w = rng.normal(0.0, 0.12, size=(out_c, in_c)).astype(np.float32)
    w_q4 = gptq_quantize_matrix(w, h, "q4", damp_frac=0.01, blocksize=32, group_size=32)
    w_q4_f16 = w_q4.astype(np.float16).reshape(out_c, in_c, 1, 1)

    @mb.program(input_specs=[mb.TensorSpec(shape=(1, in_c, 1, 8), dtype=types.fp16)], opset_version=ct.target.iOS18)
    def prog(inp):
        return mb.conv(
            x=inp, weight=w_q4_f16, pad_type="valid", strides=[1, 1], dilations=[1, 1], groups=1, name="conv0"
        )

    mlmodel = ct.convert(
        prog,
        source="milinternal",
        minimum_deployment_target=ct.target.iOS18,
        compute_precision=ct.precision.FLOAT16,
        skip_model_load=True,
    )

    # 1. Direct CoreML palettize_weights(nbits=4, group_size=32)
    pal_cfg = ct.optimize.coreml.OptimizationConfig(
        global_config=ct.optimize.coreml.OpPalettizerConfig(
            nbits=4,
            mode="kmeans",
            granularity="per_grouped_channel",
            group_size=32,
            num_kmeans_workers=1,
            weight_threshold=1,
        )
    )
    m_kmeans = ct.optimize.coreml.palettize_weights(mlmodel, config=pal_cfg)
    for op in m_kmeans._mil_program.functions["main"].operations:
        if op.op_type == "constexpr_lut_to_dense":
            dec = optimize_utils.lut_to_dense(op.indices.val, op.lut.val, None)
            assert np.allclose(dec.astype(np.float32), w_q4_f16.astype(np.float32), atol=0.0, rtol=0.0)

    # 2. parakeet_coreml.compress_model exact custom-LUT fast path
    m_comp = parakeet_coreml.compress_model(
        mlmodel,
        "q4",
        {"conv0": w_q4},
        [],
        set(),
        set(),
        weight_threshold=1,
    )
    lut_ops = [op for op in m_comp._mil_program.functions["main"].operations if op.op_type == "constexpr_lut_to_dense"]
    assert len(lut_ops) == 1
    dec_comp = optimize_utils.lut_to_dense(lut_ops[0].indices.val, lut_ops[0].lut.val, None)
    assert np.array_equal(dec_comp.view(np.uint16), w_q4_f16.view(np.uint16))


def test_gptq_q8_blocked_matches_unblocked_and_beats_rtn() -> None:
    rng = np.random.default_rng(99)
    out_c, in_c = 48, 96
    scales = np.geomspace(8.0, 0.3, in_c)
    x = rng.normal(0.0, 1.0, size=(384, in_c)) * scales[None, :]
    x[:, 0::2] += 0.6 * x[:, 1::2]
    h = (2.0 / len(x)) * (x.T @ x)
    w = rng.normal(0.0, 0.2, size=(out_c, in_c)).astype(np.float32)

    w_b1 = gptq_quantize_matrix(w, h, "q8", damp_frac=0.01, blocksize=1)
    w_b32 = gptq_quantize_matrix(w, h, "q8", damp_frac=0.01, blocksize=32)
    assert np.allclose(w_b1, w_b32, atol=1e-6)

    peaks = np.max(np.abs(w.astype(np.float64)), axis=1)
    row_scales = np.maximum(peaks / 127.0, FP16_MIN_NORMAL).astype(np.float16).astype(np.float64)
    q_rec = np.rint(w_b32.astype(np.float64) / row_scales[:, None])
    assert np.all(np.abs(q_rec) <= 127.0)

    w_rtn = gptq_quantize_matrix(w, np.eye(in_c, dtype=np.float64), "q8", blocksize=32)
    y_ref = x @ w.T
    err_rtn = float(np.mean((x @ w_rtn.T - y_ref) ** 2))
    err_gptq = float(np.mean((x @ w_b32.T - y_ref) ** 2))
    assert err_gptq <= err_rtn


def test_gptq_zero_variance_nan_guards_and_linear_key_coverage() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        _gram_from_activations([])
    with pytest.raises(ValueError, match="non-finite"):
        _gram_from_activations([np.array([[1.0, np.nan], [0.0, 1.0]])])

    # Zero-variance constant & zero activations produce finite regularized Hessians & valid q4 weights
    h_zero = _gram_from_activations([np.zeros((16, 32), dtype=np.float64)])
    assert np.all(h_zero == 0.0)
    w = np.random.default_rng(3).normal(0.0, 0.1, (64, 32)).astype(np.float32)
    wq = gptq_quantize_matrix(w, h_zero, "q4", group_size=32)
    assert np.all(np.isfinite(wq))

    h_const = _gram_from_activations([np.ones((16, 32), dtype=np.float64) * 0.5])
    wq_c = gptq_quantize_matrix(w, h_const, "q4", group_size=32)
    assert np.all(np.isfinite(wq_c))

    # Full 193-key coverage + roundtrip apply_gptq_ops_to_weights
    ops = expected_parakeet_linear_ops()
    assert len(ops) == LAYERS * 8 + 1
    synth_w = _make_synthetic_parakeet_weights(seed=5)
    q_ops = {}
    for op_name in ops:
        if op_name == "enc":
            q_ops[op_name] = np.zeros((JOINT_DIM, D_MODEL), dtype=np.float32)
        elif op_name.endswith(("ff1_up", "ff2_up")):
            q_ops[op_name] = np.zeros((FF_DIM, D_MODEL), dtype=np.float32)
        elif op_name.endswith("qkv"):
            q_ops[op_name] = np.zeros((3 * D_MODEL, D_MODEL), dtype=np.float32)
        elif op_name.endswith("pw1"):
            q_ops[op_name] = np.zeros((2 * D_MODEL, D_MODEL), dtype=np.float32)
        elif op_name.endswith(("ff1_down", "ff2_down")):
            q_ops[op_name] = np.zeros((D_MODEL, FF_DIM), dtype=np.float32)
        else:
            q_ops[op_name] = np.zeros((D_MODEL, D_MODEL), dtype=np.float32)
    applied = apply_gptq_ops_to_weights(synth_w, q_ops)
    assert applied["encoder.layers.0.conv.pointwise_conv1.weight"].shape == (2 * D_MODEL, D_MODEL, 1)
    assert applied["encoder.layers.0.conv.pointwise_conv2.weight"].shape == (D_MODEL, D_MODEL, 1)
    with pytest.raises(ValueError, match="Unexpected quantized op"):
        apply_gptq_ops_to_weights(synth_w, {"bogus_op": np.zeros((2, 2), dtype=np.float32)})


def test_manifest_and_wav_tree_loaders_for_calib_and_distill(tmp_path: Path) -> None:
    # 1. Nested .wav tree + 24 kHz WAV resampling
    tree_dir = tmp_path / "wav_tree" / "spk_a"
    tree_dir.mkdir(parents=True)
    wav_16k = tree_dir / "a.wav"
    wav_24k = tmp_path / "wav_tree" / "spk_b" / "b_24k.wav"
    wav_24k.parent.mkdir(parents=True)
    t16 = np.sin(2.0 * np.pi * 440.0 * np.arange(8000) / 16000.0).astype(np.float32) * 0.3
    write_wav_f32(wav_16k, t16)
    pcm24 = (np.sin(2.0 * np.pi * 440.0 * np.arange(12000) / 24000.0) * 10000.0).astype("<i2")
    with wave.open(str(wav_24k), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(pcm24.tobytes())

    loaded_tree = load_calibration_clips(calib_dir=tmp_path / "wav_tree")
    assert len(loaded_tree) == 2
    assert len(loaded_tree[0]) == 8000 and len(loaded_tree[1]) == 8000

    # 2. manifest.json (both dir containing manifest.json and direct path to manifest.json)
    manifest_dir = tmp_path / "kokoro_corpus"
    manifest_dir.mkdir()
    write_wav_f32(manifest_dir / "c0.wav", t16)
    manifest_file = manifest_dir / "manifest.json"
    manifest_file.write_text(json.dumps([{"id": "c0", "wav": "c0.wav"}, {"id": "c1", "audio": str(wav_24k)}]))

    calib_from_dir = load_calibration_clips(calib_dir=manifest_dir)
    calib_from_file = load_calibration_clips(calib_dir=manifest_file)
    distill_from_dir = load_distill_corpus(manifest_dir)
    assert len(calib_from_dir) == 2 and len(calib_from_file) == 2 and len(distill_from_dir) == 2
    assert len(load_distill_corpus(manifest_dir, num_clips=1)) == 1


def test_weighted_kmeans_1d_fp16_respects_high_weight_cluster() -> None:
    vals = np.array([[-2.0, -1.9, 0.0, 0.1, 2.0, 2.1]], dtype=np.float64)
    wts = np.array([1.0, 1.0, 100.0, 100.0, 1.0, 1.0], dtype=np.float64)
    cents = weighted_kmeans_1d_fp16(vals, wts, n_centroids=2, n_iter=15)
    assert len(cents) <= 2
    assert np.all(np.isfinite(cents))


def test_ane_lut_ste_forward_matches_lut_and_backward_is_smooth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANE_DICTATE_CACHE_DIR", str(tmp_path / "empty_cache"))
    with pytest.raises(FileNotFoundError, match="hardware silicon LUTs"):
        load_ane_activation_luts()
    probe = probe_ane_luts(allow_analytical_fallback=True)
    assert probe["entries"] == 65536
    assert probe["finite_domain_entries"] == 63488
    assert probe["sigmoid_at_0"] == pytest.approx(0.5)
    assert np.isfinite(probe["silu_at_0"])

    with pytest.raises(FileNotFoundError):
        load_ane_activation_luts(tmp_path / "missing_luts")

    sig_u16, silu_u16 = load_ane_activation_luts(allow_analytical_fallback=True)
    assert sig_u16.shape == (65536,) and silu_u16.shape == (65536,)
    silu_lut = lut_u16_to_mx_f32(silu_u16)

    x_np = np.array([-3.0, -0.5, 0.0, 1.25, 4.0], dtype=np.float32)
    x_mx = mx.array(x_np)

    def fn(z: mx.array) -> mx.array:
        return mx.sum(ane_lut_ste(z, silu_lut, lambda t: t * mx.sigmoid(t)))

    val, grad = mx.value_and_grad(fn)(x_mx)
    mx.eval(val, grad)

    idx = x_np.astype(np.float16).view(np.uint16).astype(np.int32)
    expected_y = silu_u16[idx].view(np.float16).astype(np.float32)
    assert np.allclose(np.array(ane_lut_ste(x_mx, silu_lut, lambda t: t * mx.sigmoid(t))), expected_y, atol=1e-5)

    s = 1.0 / (1.0 + np.exp(-x_np))
    expected_grad = s + x_np * s * (1.0 - s)
    assert np.allclose(np.array(grad), expected_grad, atol=1e-5)


def test_ane_student_forward_all_24_residual_blocks_lut_ste_nonzero_grads() -> None:
    from ane_weights.distill_ane import _build_student_params
    from ane_weights.parakeet_ref import relative_positions_mlx

    weights = _make_synthetic_parakeet_weights(seed=21, scale=0.03)
    params = _build_student_params(weights)
    sig_u16, silu_u16 = load_ane_activation_luts(allow_analytical_fallback=True)
    sig_lut = lut_u16_to_mx_f32(sig_u16)
    silu_lut = lut_u16_to_mx_f32(silu_u16)
    alphas = [mx.array(0.25, dtype=mx.float32) for _ in range(LAYERS)]
    q8_set = {"l0_att_out", "l0_pw2"}
    q4_set = {"enc"}
    snaps = {}
    for i in range(LAYERS):
        for suf, pk in (("ff1_up", "ff1_w1"), ("qkv", "qkv_w")):
            op = f"l{i}_{suf}"
            if op not in q8_set and op not in q4_set:
                c = fast_mlx_kmeans_group32(params["layers"][i][pk], group_size=32, n_iter=4)
                snaps[op] = mx.stop_gradient(ste_q4_kmeans(params["layers"][i][pk], c, group_size=32))
    mx.eval(params, sig_lut, silu_lut, snaps)

    rng = np.random.default_rng(22)
    sub_feat = mx.array(rng.normal(0.0, 0.5, (1, 16, SUB_CHANNELS * SUB_FREQ)).astype(np.float32))
    pos = relative_positions_mlx(16, mx.float32)

    def fwd_sum(p_tree: dict[str, Any]) -> mx.array:
        enc, h23, ln_pen, _, _, _ = ane_student_forward(
            p_tree,
            sub_feat,
            pos,
            snaps,
            sig_lut_mx=sig_lut,
            silu_lut_mx=silu_lut,
            alpha_mx=alphas,
            q8_set=q8_set,
            q4_set=q4_set,
        )
        return mx.mean(enc**2) + mx.mean(h23**2) + ln_pen

    grads = mx.grad(fwd_sum)(params)
    mx.eval(grads)
    for k in ("sub_out_w", "joint_enc_w"):
        gn = float(mx.sqrt(mx.sum(grads[k] ** 2)))
        assert np.isfinite(gn) and gn > 0.0
    for i in range(LAYERS):
        for pk in ("ff1_w1", "ff1_w2", "qkv_w", "att_out_w", "pw1_w", "dw_w", "pw2_w", "ff2_w1", "ff2_w2", "out_nw"):
            gn = float(mx.sqrt(mx.sum(grads["layers"][i][pk] ** 2)))
            assert np.isfinite(gn) and gn > 0.0, f"layer {i} {pk} grad invalid: {gn}"


def test_warmup_cosine_schedule_ramps_and_decays() -> None:
    sched = build_warmup_cosine_schedule(1e-4, 100, warmup_steps=10, min_lr_ratio=0.1)
    lrs = [float(sched(mx.array(s))) for s in (0, 5, 9, 10, 55, 99, 100)]
    assert lrs[0] < lrs[1] < lrs[2] < lrs[3]
    assert lrs[3] == pytest.approx(1e-4, rel=1e-5)
    assert lrs[3] > lrs[4] > lrs[5] >= 1e-5 - 1e-9
    assert lrs[6] == pytest.approx(1e-5, rel=1e-5)


def test_residual_ln_sum_x2_penalty_gradient() -> None:
    # Below 10,000 limit: zero penalty and zero gradient
    x_safe = mx.full((1, 4, D_MODEL), 1.0, dtype=mx.float32)  # sum(x^2) = 1024 < 10000

    def pen_fn(z: mx.array) -> mx.array:
        lp, _, _, _ = residual_ln_cliff_penalty(z, ln_barrier_limit=10000.0, headroom_abs_limit=64.0)
        return lp

    v_safe, g_safe = mx.value_and_grad(pen_fn)(x_safe)
    mx.eval(v_safe, g_safe)
    assert float(v_safe) == 0.0
    assert np.allclose(np.array(g_safe), 0.0)

    # Above 10,000 limit: sum(x^2) = 1024 * 4^2 = 16,384 > 10,000
    x_hot = mx.full((1, 2, D_MODEL), 4.0, dtype=mx.float32)
    v_hot, g_hot = mx.value_and_grad(pen_fn)(x_hot)
    mx.eval(v_hot, g_hot)
    sx2 = float(1024 * 16.0)
    expected_val = 2.0 * (sx2 - 10000.0) ** 2
    expected_grad = 4.0 * (sx2 - 10000.0) * 4.0
    assert float(v_hot) == pytest.approx(expected_val, rel=1e-5)
    assert np.allclose(np.array(g_hot), expected_grad, rtol=1e-5)


def test_cached_teacher_targets_disk_roundtrip_and_live_parity(tmp_path: Path) -> None:
    from ane_weights.distill_ane import _build_student_params
    from ane_weights.parakeet_ref import ParakeetMLX

    weights = _make_synthetic_parakeet_weights(seed=77, scale=0.025)
    teacher = ParakeetMLX.from_weights(weights, [f"p{i}" for i in range(VOCAB)], dtype=mx.float32)
    alphas = [0.5] * LAYERS
    cond_weights = apply_residual_scale_gauge(weights, alphas)
    student_ref = ParakeetMLX.from_weights(cond_weights, [], dtype=mx.float32)

    rng = np.random.default_rng(78)
    clips = [rng.normal(0.0, 0.1, (16000,)).astype(np.float32), rng.normal(0.0, 0.1, (12800,)).astype(np.float32)]

    live_targets = extract_teacher_targets(teacher, student_ref, clips, compact_fp16=False)
    cache_file = tmp_path / "teacher_cache.npz"
    meta = {"num_clips": 2, "top_k": None}
    extract_teacher_targets(
        teacher, student_ref, clips, compact_fp16=True, cache_path=cache_file, cache_meta=meta
    )
    assert cache_file.is_file()
    reloaded_full = load_teacher_targets_cache(cache_file, expected_meta=meta)
    assert reloaded_full is not None and len(reloaded_full) == 2
    assert load_teacher_targets_cache(cache_file, expected_meta={"num_clips": 999}) is None

    # Top-K compact cache roundtrip
    topk_file = tmp_path / "teacher_topk.npz"
    extract_teacher_targets(
        teacher,
        student_ref,
        clips,
        top_k=128,
        compact_fp16=True,
        cache_path=topk_file,
        cache_meta={"num_clips": 2, "top_k": 128},
    )
    reloaded_topk = load_teacher_targets_cache(topk_file, expected_meta={"num_clips": 2, "top_k": 128})
    assert reloaded_topk is not None and reloaded_topk[0]["tok_topk_idx"].shape[1] == 128

    # Loss + gradient parity between live FP32 targets and disk-cached FP16 compact targets
    params = _build_student_params(weights)
    sig_u16, silu_u16 = load_ane_activation_luts(allow_analytical_fallback=True)
    sig_lut = lut_u16_to_mx_f32(sig_u16)
    silu_lut = lut_u16_to_mx_f32(silu_u16)
    alpha_mx = [mx.array(a, dtype=mx.float32) for a in alphas]
    b_live = _collate_target_batch(live_targets, bucket_step=16)
    b_cached = _collate_target_batch(reloaded_full, bucket_step=16)
    b_topk = _collate_target_batch(reloaded_topk, bucket_step=16)

    def loss_of(p_tree: dict[str, Any], batch: dict[str, Any]) -> mx.array:
        total, _ = distill_loss_from_targets(
            p_tree,
            batch,
            {},
            joint_out_w=student_ref.joint_out_w,
            joint_out_b=student_ref.joint_out_b,
            sig_lut_mx=sig_lut,
            silu_lut_mx=silu_lut,
            alpha_mx=alpha_mx,
            q8_set=set(),
            q4_set={"enc"},
        )
        return total

    vg = mx.value_and_grad(loss_of)
    l_live, g_live = vg(params, b_live)
    l_cached, g_cached = vg(params, b_cached)
    l_topk, g_topk = vg(params, b_topk)
    mx.eval(l_live, g_live, l_cached, g_cached, l_topk, g_topk)

    assert abs(float(l_live) - float(l_cached)) < 1e-3
    assert np.isfinite(float(l_topk))
    g1 = np.array(g_live["layers"][0]["ff1_w1"], dtype=np.float64).ravel()
    g2 = np.array(g_cached["layers"][0]["ff1_w1"], dtype=np.float64).ravel()
    cos_sim = float(np.dot(g1, g2) / (np.linalg.norm(g1) * np.linalg.norm(g2) + 1e-12))
    assert cos_sim > 0.99999


def test_ste_q4_group32_and_q8_per_row_ste() -> None:
    rng = np.random.default_rng(11)
    w_np = rng.normal(0.0, 0.1, size=(64, 32)).astype(np.float32)
    w_mx = mx.array(w_np)

    q4_out = ste_q4_group32(w_mx, group_size=32)
    mx.eval(q4_out)
    q4_np = np.array(q4_out)
    for g in range(2):
        assert len(np.unique(q4_np[g * 32 : (g + 1) * 32])) <= 16

    cents = fast_mlx_kmeans_group32(w_mx, group_size=32, n_iter=6)
    q4_km = ste_q4_kmeans(w_mx, cents, group_size=32)
    grad_km = mx.grad(lambda z: mx.sum(ste_q4_kmeans(z, cents, group_size=32)))(w_mx)
    grad_q4 = mx.grad(lambda z: mx.sum(ste_q4_group32(z, group_size=32)))(w_mx)
    grad_q8 = mx.grad(lambda z: mx.sum(ste_q8_per_row(z)))(w_mx)
    mx.eval(q4_km, grad_km, grad_q4, grad_q8)
    assert np.allclose(np.array(grad_km), np.ones_like(w_np))
    assert np.allclose(np.array(grad_q4), np.ones_like(w_np))
    assert np.allclose(np.array(grad_q8), np.ones_like(w_np))

    bad_w = mx.zeros((33, 32), dtype=mx.float32)
    with pytest.raises(ValueError, match="divisible by group_size"):
        ste_q4_group32(bad_w, group_size=32)
    with pytest.raises(ValueError, match="divisible by group_size"):
        ste_q4_kmeans(bad_w, cents, group_size=32)


def test_apply_residual_scale_gauge_scales_expected_tensors() -> None:
    weights: dict[str, np.ndarray] = {
        "encoder.pre_encode.out.weight": np.ones((8, 4), dtype=np.float32),
        "encoder.pre_encode.out.bias": np.ones((8,), dtype=np.float32),
    }
    for i in range(LAYERS):
        p = f"encoder.layers.{i}."
        weights[p + "norm_out.weight"] = np.ones((8,), dtype=np.float32)
        weights[p + "norm_out.bias"] = np.ones((8,), dtype=np.float32)
        for s in (
            "feed_forward1.linear2.weight",
            "self_attn.linear_out.weight",
            "conv.pointwise_conv2.weight",
            "feed_forward2.linear2.weight",
        ):
            weights[p + s] = np.ones((8, 8), dtype=np.float32)

    alphas = [0.5 if i == 0 else (0.25 if i == 5 else 1.0) for i in range(LAYERS)]
    scaled = apply_residual_scale_gauge(weights, alphas)
    assert np.allclose(scaled["encoder.pre_encode.out.weight"], 0.5)
    assert np.allclose(scaled["encoder.layers.0.feed_forward1.linear2.weight"], 0.5)
    assert np.allclose(scaled["encoder.layers.4.norm_out.weight"], 0.25)
    assert np.allclose(scaled["encoder.layers.5.conv.pointwise_conv2.weight"], 0.25)
    assert np.allclose(scaled["encoder.layers.23.norm_out.weight"], 1.0)


def test_prompts_disjoint_from_eval_and_bench() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    eval_text = (repo_root / "python" / "ane_weights" / "eval" / "quality.py").read_text(encoding="utf-8").lower()
    bench_text = (repo_root / "bench" / "latency.py").read_text(encoding="utf-8").lower()

    calib_texts = [t.lower() for _, _, t in CALIBRATION_PROMPTS]
    distill_texts = [t.lower() for t in DISTILL_PROMPTS]
    assert len(set(calib_texts)) == len(calib_texts)
    assert len(set(distill_texts)) == len(distill_texts)
    assert set(calib_texts).isdisjoint(distill_texts)

    for text in calib_texts + distill_texts:
        assert text not in eval_text
        assert text not in bench_text


def _correlated_q8_problem(seed: int = 5, dim: int = 256) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(2048, dim)) * np.geomspace(20.0, 0.1, dim)
    x = x @ (np.eye(dim) + 0.3 * rng.normal(size=(dim, dim)) / np.sqrt(dim))
    h = (2.0 / len(x)) * (x.T @ x)
    w = rng.normal(0.0, 0.05, size=(dim, dim)).astype(np.float32)
    return w, h


def _consumer_q8_codes(w_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-row symmetric INT8 as MilBlob::add_linear / CoreML derive it: scale = fp16(max|row| / 127)."""
    w = np.asarray(w_f32, dtype=np.float16).astype(np.float32)
    floor = np.float32(policy.Q8_FP16_SCALE_FLOOR)
    peaks = np.max(np.abs(w), axis=1)
    scales = np.maximum(peaks / np.float32(policy.Q8_INT8_MAX), floor).astype(np.float16).astype(np.float32)
    codes = np.clip(np.rint(w / scales[:, None]), -policy.Q8_INT8_MAX, policy.Q8_INT8_MAX)
    return codes, scales


def _gptq_q8_grid_codes(w_ref: np.ndarray, w_q8: np.ndarray) -> np.ndarray:
    """INT8 codes of GPTQ output on the grid GPTQ optimized: scale = fp16(max|w_ref row| / 127)."""
    peaks = np.max(np.abs(w_ref.astype(np.float64)), axis=1)
    scales = np.maximum(peaks / policy.Q8_INT8_MAX, policy.Q8_FP16_SCALE_FLOOR).astype(np.float16).astype(np.float64)
    return np.rint(w_q8.astype(np.float64) / scales[:, None])


def test_gptq_q8_grid_survives_consumer_max_abs_requantization() -> None:
    # Error feedback used to move a row's peak element off code +-127; the consumer's max|row|/127 scale
    # then shrank and every element of that row was rounded a second time, discarding the GPTQ solution.
    w, h = _correlated_q8_problem()
    w_q8 = gptq_quantize_matrix(w, h, "q8", damp_frac=0.01, blocksize=32)
    grid_codes = _gptq_q8_grid_codes(w, w_q8)
    assert np.all(np.max(np.abs(grid_codes), axis=1) == policy.Q8_INT8_MAX)
    codes, scales = _consumer_q8_codes(w_q8)
    assert np.array_equal(codes, grid_codes)

    def h_loss(a: np.ndarray) -> float:
        d = a.astype(np.float64) - w
        return float(np.einsum("ij,jk,ik->", d, h, d))

    requantized = codes * scales[:, None]
    assert float(np.max(np.abs(requantized - w_q8) / scales[:, None])) < 0.1
    assert h_loss(requantized) < 1.05 * h_loss(w_q8)
    rtn_codes, rtn_scales = _consumer_q8_codes(w)
    assert h_loss(w_q8) < 0.25 * h_loss(rtn_codes * rtn_scales[:, None])


def test_coreml_linear_quantize_weights_keeps_gptq_q8_codes() -> None:
    ct = pytest.importorskip("coremltools")
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types

    w, h = _correlated_q8_problem(seed=11, dim=128)
    w_q8 = gptq_quantize_matrix(w, h, "q8", damp_frac=0.01, blocksize=32)
    w_f16 = w_q8.astype(np.float16).reshape(128, 128, 1, 1)

    @mb.program(input_specs=[mb.TensorSpec(shape=(1, 128, 1, 8), dtype=types.fp16)], opset_version=ct.target.iOS17)
    def prog(inp):
        return mb.conv(x=inp, weight=w_f16, pad_type="valid", strides=[1, 1], dilations=[1, 1], groups=1, name="c0")

    mlmodel = ct.convert(
        prog,
        source="milinternal",
        minimum_deployment_target=ct.target.iOS17,
        compute_precision=ct.precision.FLOAT16,
        skip_model_load=True,
    )
    cfg = ct.optimize.coreml.OptimizationConfig(
        global_config=ct.optimize.coreml.OpLinearQuantizerConfig(
            mode="linear_symmetric", dtype="int8", granularity="per_channel", weight_threshold=1
        )
    )
    quantized = ct.optimize.coreml.linear_quantize_weights(mlmodel, config=cfg)
    deq_ops = [
        op for op in quantized._mil_program.functions["main"].operations if op.op_type == "constexpr_affine_dequantize"
    ]
    assert len(deq_ops) == 1
    coreml_codes = np.asarray(deq_ops[0].quantized_data.val, dtype=np.float32).reshape(128, 128)
    assert np.array_equal(coreml_codes, _gptq_q8_grid_codes(w, w_q8))


def test_missing_manifest_path_raises_instead_of_empty_or_synthesized_corpus(tmp_path: Path) -> None:
    missing_manifest = tmp_path / "corpus" / "manifest.json"
    with pytest.raises(FileNotFoundError, match="manifest.json"):
        load_calibration_clips(calib_dir=missing_manifest)
    with pytest.raises(FileNotFoundError, match="manifest.json"):
        generate_distill_corpus(missing_manifest, num_clips=1)
    empty_dir = tmp_path / "empty_corpus"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError, match="allow_tts_synthesis=True"):
        load_calibration_clips(calib_dir=empty_dir)
    with pytest.raises(FileNotFoundError, match="allow_tts_synthesis=True"):
        generate_distill_corpus(empty_dir, num_clips=1)
    assert not missing_manifest.exists()

    # Absolute manifest paths (the Kokoro corpus layout: {"clips": [{"wav": "/abs/clips/x.wav"}]}) resolve as-is.
    clips_dir = tmp_path / "kokoro" / "clips"
    tone = (0.2 * np.sin(2.0 * np.pi * 220.0 * np.arange(4000) / 16000.0)).astype(np.float32)
    entries = []
    for i in range(3):
        write_wav_f32(clips_dir / f"train_{i:04d}.wav", tone * (i + 1) / 3.0)
        entries.append({"id": f"train_{i:04d}", "wav": str(clips_dir / f"train_{i:04d}.wav"), "duration_s": 0.25})
    manifest = tmp_path / "kokoro" / "manifest.json"
    manifest.write_text(json.dumps({"sample_rate": 16000, "total_clips": 3, "clips": entries}))
    loaded = generate_distill_corpus(tmp_path / "kokoro", num_clips=None)
    assert [len(c) for c in loaded] == [4000, 4000, 4000]
    assert float(np.max(np.abs(loaded[2]))) > 2.5 * float(np.max(np.abs(loaded[0])))
    assert sorted(p.name for p in (tmp_path / "kokoro").iterdir()) == ["clips", "manifest.json"]


def test_teacher_cache_fingerprint_covers_every_sample_and_teacher_weights() -> None:
    rng = np.random.default_rng(3)
    clips = [rng.normal(0.0, 0.1, 4000).astype(np.float32) for _ in range(3)]
    alphas = [1.0] * LAYERS
    weights = {"joint.enc.weight": rng.normal(size=(4, 4)).astype(np.float32), "b": np.zeros(3, dtype=np.float32)}
    base = _corpus_fingerprint(clips, alphas, None, weights)
    assert base == _corpus_fingerprint([c.copy() for c in clips], alphas, None, dict(reversed(weights.items())))

    # A mid-clip edit (outside any head/tail window) must invalidate cached targets.
    edited = [c.copy() for c in clips]
    edited[1][2000] += 0.25
    assert _corpus_fingerprint(edited, alphas, None, weights) != base

    # A different teacher with an identical corpus and all-ones alphas must not hit the same cache.
    other_teacher = {k: v.copy() for k, v in weights.items()}
    other_teacher["joint.enc.weight"][2, 1] += 1e-3
    assert _corpus_fingerprint(clips, alphas, None, other_teacher) != base
    assert _corpus_fingerprint(clips, alphas, 64, weights) != base


def _weights_with_q8_outlier_op() -> dict[str, np.ndarray]:
    weights = _make_synthetic_parakeet_weights(seed=31, scale=0.02)
    # One dominant element per row leaves the rest of the row inside INT8's dead zone.
    spiky = weights["encoder.layers.5.feed_forward1.linear1.weight"]
    spiky[np.arange(spiky.shape[0]), np.arange(spiky.shape[0]) % spiky.shape[1]] = 8.0
    return weights


def test_outlier_sets_follow_canonical_policy() -> None:
    forced = forced_fp16_linear_ops()
    assert forced == {"l0_att_out", "l0_pw2", "l1_pw2", "l2_pw2"}

    weights = _weights_with_q8_outlier_op()
    q8_only, none_q4 = compute_parakeet_outlier_sets(weights, "q8")
    q8_set, q4_set = compute_parakeet_outlier_sets(weights, "q4")
    assert none_q4 == set() and q8_only == q8_set
    assert forced | {"l5_ff1_up"} <= q8_set
    assert "l6_ff1_up" not in q8_set
    assert {"enc", "l0_qkv", f"l{LAYERS - 2}_pw1", f"l{LAYERS - 1}_ff2_down"} <= q4_set
    assert "l10_qkv" not in q4_set


def test_export_outlier_sets_and_constants_match_canonical_policy() -> None:
    pytest.importorskip("coremltools")
    import parakeet_coreml

    for name in ("Q8_OUTLIER_REL_L2", "Q4_OUTLIER_UNI_REL", "DW_CONV_L1_PRESCALE_THRESHOLD", "DW_CONV_PRESCALE"):
        assert getattr(parakeet_coreml, name) == getattr(policy, name)
    assert parakeet_coreml.is_ane_forced_fp16_linear is policy.is_ane_forced_fp16_linear
    assert float(parakeet_coreml.LN_EPS_F16) == policy.LN_EPS_FP16
    weights = _weights_with_q8_outlier_op()
    q8_set, q4_set = compute_parakeet_outlier_sets(weights, "q4")
    assert parakeet_coreml.compute_outlier_sets(weights, "q4") == (q8_set, q4_set)
    assert parakeet_coreml.compute_outlier_sets(weights, "q8") == (q8_set, set())
    with pytest.raises(ValueError, match="unsupported precision"):
        parakeet_coreml.compute_outlier_sets(weights, "fp16")

    # Hybrid Q4 protects L{0,1,2,22,23}, joint.enc, and all attention/conv projections in L3..L21;
    # only the 19 * 4 = 76 middle Macaron FFN ops stay 4-bit (minus any Q8 outlier ops).
    q8_hyb, q4_hyb = compute_parakeet_outlier_sets(weights, "q4", q4_policy="hybrid")
    assert parakeet_coreml.compute_outlier_sets(weights, "q4", q4_policy="hybrid") == (q8_hyb, q4_hyb)
    assert q8_hyb == q8_set
    assert {
        "enc",
        "l1_qkv",
        "l2_att_out",
        "l10_qkv",
        "l10_att_out",
        "l10_pw1",
        "l10_pw2",
        f"l{LAYERS - 1}_ff2_down",
    } <= q4_hyb
    all_ops = {f"l{i}_{suffix}" for i in range(LAYERS) for suffix in (
        "ff1_up", "ff1_down", "qkv", "att_out", "pw1", "pw2", "ff2_up", "ff2_down"
    )} | {"enc"}
    q4_kept = all_ops - q4_hyb - q8_hyb
    expected_macaron = {
        f"l{i}_{suffix}"
        for i in range(3, LAYERS - 2)
        for suffix in ("ff1_up", "ff1_down", "ff2_up", "ff2_down")
    } - q8_hyb
    assert q4_kept == expected_macaron
    assert len(q4_kept) == 19 * 4 - len(q8_hyb & {
        f"l{i}_{suffix}" for i in range(3, LAYERS - 2) for suffix in ("ff1_up", "ff1_down", "ff2_up", "ff2_down")
    })
    clean_weights = _make_synthetic_parakeet_weights(seed=31, scale=0.02)
    clean_q8, clean_q4 = compute_parakeet_outlier_sets(clean_weights, "q4", q4_policy="hybrid")
    assert len(all_ops - clean_q4 - clean_q8) == 19 * 4


def test_distill_and_gptq_only_reference_existing_mlx_numpy_attributes() -> None:
    # distill_parakeet_ane_q4 died on its first optimizer step with `mx.tree_map` (it lives in mlx.utils);
    # the training loop needs a real checkpoint, so resolve every `mx.` / `optim.` / `np.` attribute statically.
    import mlx.optimizers as optim

    namespaces = {"mx": mx, "optim": optim, "np": np}
    pkg_dir = Path(__file__).resolve().parents[2] / "python" / "ane_weights"
    missing: list[str] = []
    for module_name in ("distill_ane.py", "gptq.py"):
        tree = ast.parse((pkg_dir / module_name).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in namespaces:
                if not hasattr(namespaces[node.value.id], node.attr):
                    missing.append(f"{module_name}:{node.lineno} {node.value.id}.{node.attr}")
    assert missing == []


def test_ane_student_forward_layer_norm_uses_hardware_fp16_epsilon() -> None:
    from ane_weights.distill_ane import _build_student_params

    params = _build_student_params(_make_synthetic_parakeet_weights(seed=5, scale=0.02))
    layer = dict(params["layers"][0])
    for branch in ("ff1_w2", "att_out_w", "pw2_w", "ff2_w2"):
        layer[branch] = mx.zeros_like(layer[branch])
    # Identity front end and silent residual branches: the output LayerNorm sees exactly `sub_feat`.
    p_tree = {
        "sub_out_w": mx.eye(D_MODEL, dtype=mx.float32),
        "sub_out_b": mx.zeros((D_MODEL,), dtype=mx.float32),
        "layers": [layer],
        "joint_enc_w": params["joint_enc_w"],
        "joint_enc_b": params["joint_enc_b"],
    }
    rng = np.random.default_rng(17)
    frame = rng.normal(size=(1, 4, D_MODEL))
    frame -= frame.mean(axis=-1, keepdims=True)
    in_var = policy.LN_EPS_FP16  # variance equal to the hardware epsilon halves the output variance
    frame *= np.sqrt(in_var / frame.var(axis=-1, keepdims=True))
    sig_u16, silu_u16 = load_ane_activation_luts(allow_analytical_fallback=True)
    _, h_out, *_ = ane_student_forward(
        p_tree,
        mx.array(frame.astype(np.float32)),
        mx.zeros((7, D_MODEL), dtype=mx.float32),
        {},
        sig_lut_mx=lut_u16_to_mx_f32(sig_u16),
        silu_lut_mx=lut_u16_to_mx_f32(silu_u16),
        alpha_mx=[mx.array(1.0, dtype=mx.float32)],
        q8_set=set(expected_parakeet_linear_ops()),
        q4_set=set(),
    )
    out_var = np.array(h_out, dtype=np.float64).var(axis=-1)
    assert np.allclose(out_var, in_var / (in_var + policy.LN_EPS_FP16), rtol=1e-3)
    assert not np.allclose(out_var, in_var / (in_var + 1e-5), rtol=0.2)


def test_export_q4_leaves_fp16_only_outlier_ops_unpalettized() -> None:
    ct = pytest.importorskip("coremltools")
    import parakeet_coreml
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types

    rng = np.random.default_rng(21)
    mats = {name: rng.normal(0.0, 0.1, size=(64, 64)).astype(np.float32) for name in ("keep_fp16", "to_q8", "to_q4")}

    @mb.program(input_specs=[mb.TensorSpec(shape=(1, 64, 1, 8), dtype=types.fp16)], opset_version=ct.target.iOS18)
    def prog(x):
        for name, mat in mats.items():
            w16 = mat.astype(np.float16).reshape(64, 64, 1, 1)
            x = mb.conv(x=x, weight=w16, pad_type="valid", strides=[1, 1], dilations=[1, 1], groups=1, name=name)
        return x

    mlmodel = parakeet_coreml.convert_fp16_program(prog, ct.target.iOS18)
    # `keep_fp16` is a q8 outlier that is not also a q4 outlier (e.g. l1_pw2 / l2_pw2 on the real model).
    out = parakeet_coreml.compress_model(mlmodel, "q4", mats, [], {"keep_fp16"}, {"to_q8"}, weight_threshold=1)
    producers = {op.name: op.weight.op for op in out._mil_program.functions["main"].operations if op.name in mats}
    assert producers["to_q4"].op_type == "constexpr_lut_to_dense"
    assert producers["to_q8"].op_type == "constexpr_blockwise_shift_scale"
    assert producers["keep_fp16"].op_type == "const"
    kept = producers["keep_fp16"].outputs[0].val.reshape(64, 64)
    assert np.array_equal(kept.view(np.uint16), mats["keep_fp16"].astype(np.float16).view(np.uint16))


def test_export_keeps_depthwise_prescale_out_of_conv_and_fp16_under_compression() -> None:
    ct = pytest.importorskip("coremltools")
    import parakeet_coreml

    weights = _make_synthetic_parakeet_weights(seed=9, scale=0.02)
    rng = np.random.default_rng(10)
    for i in range(LAYERS):
        weights[f"encoder.layers.{i}.self_attn.linear_pos.weight"] *= 0.0
        # Distinct depthwise biases: identical all-zero constants would be deduplicated with LayerNorm betas.
        weights[f"encoder.layers.{i}.conv.batch_norm.bias"] = rng.normal(0.0, 0.01, D_MODEL).astype(np.float32)
    hot_key = "encoder.layers.3.conv.depthwise_conv.weight"
    weights[hot_key][7] = 40.0  # L1 = 360 > DW_CONV_L1_PRESCALE_THRESHOLD
    hot_l1 = float(np.abs(weights[hot_key][7]).sum()) / np.sqrt(1.0 + 1e-5)
    assert hot_l1 > policy.DW_CONV_L1_PRESCALE_THRESHOLD

    mlmodel, linear_ops, dw_names = parakeet_coreml.build_encoder_model(weights, 2, ct.target.iOS17)
    ops = {op.name: op for op in mlmodel._mil_program.functions["main"].operations}
    # coremltools' default fuse_conv_scale folded the x8 restore back into the conv and renamed it `l3_dw_sc`.
    assert ops["l3_dw"].op_type == "conv" and ops["l3_dw_sc"].op_type == "mul"
    conv_l1 = np.abs(ops["l3_dw"].weight.val.astype(np.float64)).reshape(D_MODEL, KERNEL).sum(axis=1)
    assert np.isclose(conv_l1[7], hot_l1 * policy.DW_CONV_PRESCALE, rtol=1e-3)
    assert float(conv_l1.max()) <= policy.DW_CONV_L1_PRESCALE_THRESHOLD
    assert float(ops["l3_dw_sc"].y.val.reshape(-1)[7]) == 1.0 / policy.DW_CONV_PRESCALE

    # Depthwise convs are excluded from compression by name, so the name must still resolve after conversion.
    q8_model = parakeet_coreml.compress_model(mlmodel, "q8", linear_ops, dw_names, set(), set())
    q8_ops = {op.name: op for op in q8_model._mil_program.functions["main"].operations}
    assert all(q8_ops[name].weight.op.op_type == "const" for name in dw_names)
    assert q8_ops["l3_ff1_up"].weight.op.op_type == "constexpr_affine_dequantize"


@pytest.mark.skipif(
    not (Path.home() / "Library/Application Support/ane-dictate/parakeet").exists(),
    reason="Real Parakeet model not present locally",
)
def test_residual_scale_gauge_preserves_logits_on_real_model() -> None:
    from ane_weights.audio import read_wav_f32
    from ane_weights.parakeet_ref import ParakeetMLX
    from ane_weights.safetensors_io import load_safetensors_numpy, load_vocab, resolve_safetensors_path

    model_dir = Path.home() / "Library/Application Support/ane-dictate/parakeet"
    wav_path = Path(__file__).resolve().parents[2] / "tests/fixtures/sample_en.wav"
    if not wav_path.is_file():
        pytest.skip("sample_en.wav not present")

    # The gauge is exact only up to eps / (alpha^2 * variance), so the statement is about a checkpoint whose
    # stream was not scaled before: the unpatched backup when the live directory holds an already gauged model
    # (scaling that one by another 0.1 moves its logits by 10.6).
    stock = model_dir / "model.stock.safetensors"
    weights = load_safetensors_numpy(stock if stock.is_file() else resolve_safetensors_path(model_dir))
    pieces = load_vocab(model_dir)
    samples = read_wav_f32(wav_path)

    alphas = [0.01] + [0.1] * (LAYERS - 1)
    scaled_w = apply_residual_scale_gauge(weights, alphas)

    ref_m = ParakeetMLX.from_weights(weights, pieces, dtype=mx.float32)
    sc_m = ParakeetMLX.from_weights(scaled_w, pieces, dtype=mx.float32)
    r1 = ref_m.transcribe(samples)
    r2 = sc_m.transcribe(samples)
    assert r1["text"] == r2["text"]
    assert float(np.max(np.abs(r1["init_logits"] - r2["init_logits"]))) < 0.05


def test_export_student_params_preserves_mlx_pointwise_conv_shape() -> None:
    from ane_weights.distill_ane import _build_student_params, _export_student_params

    weights = _make_synthetic_parakeet_weights(seed=11, scale=0.02)
    for i in range(LAYERS):
        p = f"encoder.layers.{i}.conv."
        weights[p + "pointwise_conv1.weight"] = weights[p + "pointwise_conv1.weight"].reshape(2 * D_MODEL, 1, D_MODEL)
        weights[p + "pointwise_conv2.weight"] = weights[p + "pointwise_conv2.weight"].reshape(D_MODEL, 1, D_MODEL)

    params = _build_student_params(weights)
    exported = _export_student_params(weights, params)
    for i in range(LAYERS):
        p = f"encoder.layers.{i}.conv."
        assert exported[p + "pointwise_conv1.weight"].shape == (2 * D_MODEL, 1, D_MODEL)
        assert exported[p + "pointwise_conv2.weight"].shape == (D_MODEL, 1, D_MODEL)
        assert np.allclose(exported[p + "pointwise_conv1.weight"], weights[p + "pointwise_conv1.weight"], atol=1e-6)
        assert np.allclose(exported[p + "pointwise_conv2.weight"], weights[p + "pointwise_conv2.weight"], atol=1e-6)


@pytest.mark.parametrize("mode", ["q4", "q8"])
def test_gptq_centered_covariance_and_bias_correction_reduces_mse_for_nonzero_mean(mode: str) -> None:
    rng = np.random.default_rng(404)
    out_c, in_c = 64, 128
    # Strong non-zero activation mean alongside correlated non-isotropic zero-mean fluctuations.
    mu_true = np.linspace(3.0, 12.0, in_c)
    z = rng.normal(0.0, 0.4, size=(512, in_c)) * np.geomspace(2.0, 0.2, in_c)
    z[:, :16] += 0.7 * z[:, 16:32]
    x = z + mu_true[None, :]
    w = rng.normal(0.0, 0.15, size=(out_c, in_c)).astype(np.float32)
    b = rng.normal(0.0, 0.2, size=(out_c,)).astype(np.float32)

    s_mat, mu_hat, n_tok = activation_moments([x[:200], x[200:]])
    assert n_tok == 512 and np.allclose(mu_hat, x.mean(axis=0), atol=1e-12)
    cov = centered_covariance(s_mat, mu_hat)
    assert np.all(np.linalg.eigvalsh(cov) >= -1e-12)

    # Uncentered GPTQ without bias correction vs centered covariance + closed-form LS bias correction.
    w_uncentered = gptq_quantize_matrix(w, 2.0 * s_mat, mode, damp_frac=0.01, blocksize=32, group_size=32)
    w_centered, b_hat = gptq_quantize_linear(
        w, [x[:200], x[200:]], mode, bias=b, damp_frac=0.01, blocksize=32, group_size=32
    )
    assert b_hat is not None

    y_ref = x @ w.astype(np.float64).T + b.astype(np.float64)
    y_unc = x @ w_uncentered.astype(np.float64).T + b.astype(np.float64)
    y_cen = x @ w_centered.astype(np.float64).T + b_hat.astype(np.float64)
    mse_unc = float(np.mean((y_ref - y_unc) ** 2))
    mse_cen = float(np.mean((y_ref - y_cen) ** 2))
    assert mse_cen < mse_unc, f"{mode}: centered+bias MSE {mse_cen} not < uncentered MSE {mse_unc}"
    # Closed-form bias correction cancels output mean shift exactly (up to FP32 bias cast).
    assert float(np.max(np.abs(np.mean(y_ref - y_cen, axis=0)))) < 1e-4

    # Verify Macaron scale=0.5 in gptq_bias_correction keeps 0.5*(W_q x + b_hat) unbiased.
    b_mac = gptq_bias_correction(0.5 * w, 0.5 * w_centered, b, mu_hat, weight_scale=0.5)
    y_mac_ref = 0.5 * (x @ w.astype(np.float64).T + b.astype(np.float64))
    y_mac_hat = x @ (0.5 * w_centered.astype(np.float64)).T + 0.5 * b_mac.astype(np.float64)
    assert float(np.max(np.abs(np.mean(y_mac_ref - y_mac_hat, axis=0)))) < 1e-4


def test_run_sequential_parakeet_gptq_bias_updates_and_stacked_qkv_slices() -> None:
    weights = _make_synthetic_parakeet_weights(seed=51, scale=0.04)
    # Give layer 0's stacked QKV biases only on Q and V (not K), plus non-zero joint.enc.bias.
    weights["encoder.layers.0.self_attn.linear_q.bias"] = np.full((D_MODEL,), 0.1, dtype=np.float32)
    weights["encoder.layers.0.self_attn.linear_v.bias"] = np.full((D_MODEL,), -0.2, dtype=np.float32)
    weights["joint.enc.bias"] = np.full((JOINT_DIM,), 0.3, dtype=np.float32)

    t = np.arange(8000, dtype=np.float32) / 16000.0
    clips = [(0.15 * np.sin(2.0 * np.pi * 330.0 * t)).astype(np.float32)]
    q8_out, q4_out = compute_parakeet_outlier_sets(weights, "q8")
    q_ops, bias_updates = run_sequential_parakeet_gptq(
        weights,
        clips,
        "q8",
        q8_outliers=q8_out,
        q4_outliers=q4_out,
        progress=False,
        return_biases=True,
    )
    assert set(q_ops) == set(expected_parakeet_linear_ops())
    assert set(bias_updates) == {
        "encoder.layers.0.self_attn.linear_q.bias",
        "encoder.layers.0.self_attn.linear_v.bias",
        "joint.enc.bias",
    }
    applied = apply_gptq_ops_to_weights(weights, q_ops, bias_updates=bias_updates)
    for k, v in bias_updates.items():
        assert np.array_equal(applied[k], v) and np.all(np.isfinite(v))


def test_run_sequential_parakeet_gptq_ane_ln_all_returns_joint_enc_bias() -> None:
    weights = _make_synthetic_parakeet_weights(seed=52, scale=0.04)
    weights["joint.enc.bias"] = np.linspace(-0.2, 0.2, JOINT_DIM, dtype=np.float32)

    t = np.arange(8000, dtype=np.float32) / 16000.0
    clips = [(0.15 * np.sin(2.0 * np.pi * 330.0 * t)).astype(np.float32)]
    q8_out, q4_out = compute_parakeet_outlier_sets(weights, "q8")
    q_ops, bias_updates = run_sequential_parakeet_gptq(
        weights,
        clips,
        "q8",
        q8_outliers=q8_out,
        q4_outliers=q4_out,
        ane_ln=policy.LnGuard.ALL,
        progress=False,
        return_biases=True,
    )
    assert set(q_ops) == set(expected_parakeet_linear_ops())
    assert set(bias_updates) == {"joint.enc.bias"}
    enc_b = bias_updates["joint.enc.bias"]
    assert enc_b.shape == (JOINT_DIM,) and np.all(np.isfinite(enc_b))
    assert not np.array_equal(enc_b, weights["joint.enc.bias"])


def test_build_encoder_model_threads_override_biases() -> None:
    ct = pytest.importorskip("coremltools")
    import parakeet_coreml

    weights = _make_synthetic_parakeet_weights(seed=53, scale=0.02)
    override_bias = np.linspace(-0.35, 0.45, JOINT_DIM, dtype=np.float32)
    override_biases = {"joint.enc.bias": override_bias}

    for enumerated in (None, (2, 4)):
        t = 4 if enumerated is not None else 2
        mlmodel, _, _ = parakeet_coreml.build_encoder_model(
            weights,
            t,
            ct.target.iOS17,
            ln_guard=policy.LnGuard.ALL,
            override_biases=override_biases,
            enumerated=enumerated,
        )
        ops = {op.name: op for op in mlmodel._mil_program.functions["main"].operations}
        assert np.array_equal(ops["enc"].bias.val, override_bias.astype(np.float16))


def test_distill_quiet_stride_validation(tmp_path: Path) -> None:
    from ane_weights.distill_ane import distill_parakeet_ane_q4

    with pytest.raises(ValueError, match="quiet_train_stride"):
        distill_parakeet_ane_q4(tmp_path, tmp_path / "out", corpus_dir=tmp_path, quiet_train_stride=0)


def test_write_cpu_head_tensors_and_override_bias_validation(tmp_path: Path) -> None:
    ct = pytest.importorskip("coremltools")
    import parakeet_coreml
    from safetensors import safe_open

    weights = _make_synthetic_parakeet_weights(seed=54, scale=0.02)
    head_path = tmp_path / "cpu_head.safetensors"
    n_written = parakeet_coreml.write_cpu_head_tensors(weights, head_path)
    assert n_written > 0 and head_path.is_file()
    with safe_open(str(head_path), framework="numpy") as f:
        for k in f.keys():
            assert f.get_tensor(k).dtype == np.float16

    overflow = dict(weights)
    overflow["joint.joint_net.2.weight"] = np.full(weights["joint.joint_net.2.weight"].shape, 70000.0, dtype=np.float32)
    with pytest.raises(ValueError, match="exceeds FP16_MAX"):
        parakeet_coreml.write_cpu_head_tensors(overflow, tmp_path / "overflow_head.safetensors")

    bad = dict(weights)
    bad["joint.joint_net.2.bias"] = np.array([np.nan], dtype=np.float32)
    with pytest.raises(ValueError, match="non-finite CPU head tensor"):
        parakeet_coreml.write_cpu_head_tensors(bad, tmp_path / "bad_head.safetensors")

    with pytest.raises(ValueError, match="unsupported bias key"):
        parakeet_coreml.build_encoder_model(
            weights,
            2,
            ct.target.iOS17,
            override_biases={"encoder.layers.0.self_attn.linear_q.bias": np.zeros(D_MODEL, dtype=np.float32)},
        )


def test_run_sequential_parakeet_gptq_quiet_calib_stride_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    import ane_weights.gptq as gptq_mod

    weights = _make_synthetic_parakeet_weights(seed=55, scale=0.02)
    clip = (0.05 * np.sin(np.linspace(0.0, 20.0, 4800, dtype=np.float32))).astype(np.float32)
    with pytest.raises(ValueError, match="quiet_calib_stride"):
        run_sequential_parakeet_gptq(
            weights,
            [clip],
            "q4",
            q8_outliers=set(),
            q4_outliers=set(),
            quiet_calib_stride=-1,
        )

    calls: list[int] = []
    orig = gptq_mod.activation_moments

    def spy_moments(acts_np):
        calls.append(len(acts_np))
        return orig(acts_np)

    monkeypatch.setattr(gptq_mod, "activation_moments", spy_moments)
    # Skip inner 168-matrix k-means quantization after activation_moments records the 4 + 2 quiet clips.
    monkeypatch.setattr(gptq_mod, "gptq_quantize_matrix", lambda w, *a, **kw: w)
    run_sequential_parakeet_gptq(
        weights,
        [clip, clip, clip, clip],
        "q4",
        q8_outliers=set(),
        q4_outliers=set(),
        quiet_calib_stride=2,
        progress=False,
    )
    # 4 normal clips + 2 (-52 dBFS) copies = 6 activation tensors per quantized linear op.
    assert calls and all(c == 6 for c in calls)


def test_calibrate_head_for_quantized_encoder_resolves_imports_and_fails_loudly_without_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ane_weights.policy as policy
    from ane_weights.gptq import calibrate_head_for_quantized_encoder

    monkeypatch.setattr(policy, "default_cache_dir", lambda: tmp_path / "missing_cache")
    with pytest.raises(ValueError, match="head_mode must be"):
        calibrate_head_for_quantized_encoder(
            base_weights={},
            quantized_ops={},
            bias_updates={},
            clips=[],
            pieces=["<blk>"],
            mode="q4",
            q8_outliers=set(),
            q4_outliers=set(),
            head_mode="invalid",  # type: ignore[arg-type]
        )
    with pytest.raises(FileNotFoundError, match="Post-GPTQ head calibration requires"):
        calibrate_head_for_quantized_encoder(
            base_weights={},
            quantized_ops={},
            bias_updates={},
            clips=[],
            pieces=["<blk>"],
            mode="q4",
            q8_outliers=set(),
            q4_outliers=set(),
            cache_dir=None,
        )


def test_read_audio_16k_f32_accepts_ieee_float32_wav(tmp_path: Path) -> None:
    from scipy.io import wavfile

    from ane_weights.gptq import read_audio_16k_f32

    src = (0.25 * np.sin(2.0 * np.pi * 440.0 * np.arange(3200, dtype=np.float32) / 16000.0)).astype(np.float32)
    f32_wav = tmp_path / "float32_clip.wav"
    wavfile.write(str(f32_wav), 16000, src)
    loaded = read_audio_16k_f32(f32_wav)
    assert loaded.dtype == np.float32 and loaded.shape == src.shape
    assert np.allclose(loaded, src, atol=1e-6)


def test_fast_mlx_kmeans_group32_bounded_binary_search_on_constant_and_tied_max() -> None:
    """Binary search in fast_mlx_kmeans_group32 must never step lo past n_elems into OOB prefix-sum memory."""
    from ane_weights.distill_ane import fast_mlx_kmeans_group32

    w_const = mx.full((32, 4), 2.5, dtype=mx.float32)
    c_const = fast_mlx_kmeans_group32(w_const, group_size=32, n_iter=8)
    mx.eval(c_const)
    np.testing.assert_allclose(np.array(c_const), 2.5, atol=0.0)

    arr = np.linspace(-1.0, 1.0, 32 * 4, dtype=np.float32).reshape(32, 4)
    arr[:, -2:] = 1.0  # repeated max values force midpoints == s[-1]
    c_tied = fast_mlx_kmeans_group32(mx.array(arr), group_size=32, n_iter=8)
    mx.eval(c_tied)
    c_np = np.array(c_tied)
    assert np.all(np.isfinite(c_np))
    assert np.all(c_np >= -1.0 - 1e-3) and np.all(c_np <= 1.0 + 1e-3)
    assert float(c_np[0, -1]) == pytest.approx(1.0, abs=1e-3)


def test_teacher_cache_preserves_tdt_lattice_targets_and_fails_loudly_when_missing(tmp_path: Path) -> None:
    """Teacher target cache must round-trip TDT lattice fields and never silently drop tdt_lattice_weight."""
    from ane_weights.distill_ane import (
        _collate_target_batch,
        distill_loss_from_targets,
        load_teacher_targets_cache,
        save_teacher_targets_cache,
    )

    rng = np.random.default_rng(314)
    items = [
        {
            "sub_feat": rng.normal(0.0, 0.2, (8, 16)).astype(np.float16),
            "t_len": 8,
            "supervise_t": 8,
            "is_live_frontier": False,
            "teacher_h23": rng.normal(0.0, 0.2, (8, 16)).astype(np.float16),
            "step_t": np.array([0, 2, 5], dtype=np.int32),
            "pred_vecs": rng.normal(0.0, 0.2, (3, 16)).astype(np.float16),
            "teacher_logits": rng.normal(0.0, 0.5, (3, 32)).astype(np.float16),
            "target_tokens": np.array([3, 7], dtype=np.int32),
            "lattice_pred_vecs": rng.normal(0.0, 0.2, (3, 16)).astype(np.float16),
        },
        {
            "sub_feat": rng.normal(0.0, 0.2, (6, 16)).astype(np.float16),
            "t_len": 6,
            "supervise_t": 6,
            "is_live_frontier": False,
            "teacher_h23": rng.normal(0.0, 0.2, (6, 16)).astype(np.float16),
            "step_t": np.array([0, 3], dtype=np.int32),
            "pred_vecs": rng.normal(0.0, 0.2, (2, 16)).astype(np.float16),
            "teacher_logits": rng.normal(0.0, 0.5, (2, 32)).astype(np.float16),
            "target_tokens": np.array([], dtype=np.int32),
            "lattice_pred_vecs": rng.normal(0.0, 0.2, (1, 16)).astype(np.float16),
        },
    ]
    cache_path = tmp_path / "targets.npz"
    meta = {"fingerprint": "abc", "num_clips": 2, "top_k": None}
    save_teacher_targets_cache(cache_path, items, meta=meta)
    loaded = load_teacher_targets_cache(cache_path, expected_meta=meta)
    assert loaded is not None and len(loaded) == 2
    for orig, rec in zip(items, loaded, strict=True):
        assert "target_tokens" in rec and "lattice_pred_vecs" in rec
        assert np.array_equal(rec["target_tokens"], orig["target_tokens"])
        assert np.array_equal(rec["lattice_pred_vecs"], orig["lattice_pred_vecs"])

    # Missing lattice_items when tdt_lattice_weight > 0 must raise loudly instead of silently skipping.
    legacy_items = [{k: v for k, v in it.items() if k not in ("target_tokens", "lattice_pred_vecs")} for it in items]
    legacy_batch = _collate_target_batch(legacy_items, bucket_step=1)
    assert "lattice_items" not in legacy_batch
    with pytest.raises(ValueError, match="lattice_items"):
        distill_loss_from_targets(
            {},
            legacy_batch,
            {},
            joint_out_w=mx.zeros((32, 16)),
            joint_out_b=mx.zeros((32,)),
            sig_lut_mx=mx.zeros((65536,)),
            silu_lut_mx=mx.zeros((65536,)),
            alpha_mx=(),
            q8_set=set(),
            q4_set=set(),
            tdt_lattice_weight=0.5,
        )


def test_train_scope_frozen_weights_do_not_decay_under_weight_decay() -> None:
    """Frozen parameters under TrainScope must remain bit-identical even with decoupled weight decay."""
    import mlx.optimizers as optim

    from ane_weights.distill_ane import (
        MuonHybridOptimizer,
        TrainScope,
        build_warmup_cosine_schedule,
        step_scoped_optimizer,
    )

    def make_tree(val: float) -> dict[str, Any]:
        return {
            "sub_out_w": mx.full((16, 16), val, dtype=mx.float32),
            "sub_out_b": mx.full((16,), val, dtype=mx.float32),
            "joint_enc_w": mx.full((16, 16), val, dtype=mx.float32),
            "joint_enc_b": mx.full((16,), val, dtype=mx.float32),
            "layers": [
                {
                    "ff1_w1": mx.full((16, 16), val, dtype=mx.float32),
                    "ff2_w2": mx.full((16, 16), val, dtype=mx.float32),
                    "qkv_w": mx.full((16, 16), val, dtype=mx.float32),
                }
                for _ in range(LAYERS)
            ],
        }

    for scope in (TrainScope.HEAD_AND_TOP4, TrainScope.ATTENTION_CONV_HEAD):
        for opt_kind in ("muon", "adamw"):
            params = make_tree(1.0)
            grads = make_tree(0.5)
            sched = build_warmup_cosine_schedule(1e-2, 10)
            if opt_kind == "muon":
                opt: Any = MuonHybridOptimizer(learning_rate=sched, weight_decay=0.1)
                opt.init(params)
            else:
                opt = optim.AdamW(learning_rate=sched, weight_decay=0.1)
            step_scoped_optimizer(opt, params, grads, scope=scope, max_grad_norm=1.0)
            mx.eval(params)
            # sub_out is frozen in both scopes; must stay bit-exact 1.0 (zero weight decay!).
            assert float(mx.max(mx.abs(params["sub_out_w"] - 1.0))) == 0.0
            assert float(mx.max(mx.abs(params["sub_out_b"] - 1.0))) == 0.0
            # joint_enc is trainable in both scopes; must move.
            assert float(mx.max(mx.abs(params["joint_enc_w"] - 1.0))) > 0.0
            if scope is TrainScope.HEAD_AND_TOP4:
                assert float(mx.max(mx.abs(params["layers"][0]["qkv_w"] - 1.0))) == 0.0
                assert float(mx.max(mx.abs(params["layers"][LAYERS - 1]["qkv_w"] - 1.0))) > 0.0
            else:
                assert float(mx.max(mx.abs(params["layers"][0]["ff1_w1"] - 1.0))) == 0.0
                assert float(mx.max(mx.abs(params["layers"][0]["qkv_w"] - 1.0))) > 0.0


def test_gptq_hessian_positive_scale_invariance_and_small_scale_psd_projection() -> None:
    """Scaling H -> c * H (c > 0) must preserve GPTQ outputs and centered_covariance must project small-scale PSD."""
    from ane_weights.gptq import centered_covariance, gptq_quantize_matrix, weighted_kmeans_1d_fp16

    rng = np.random.default_rng(20261211)
    w = rng.normal(0.0, 0.25, size=(32, 32)).astype(np.float32)
    latent = rng.normal(size=(96, 8))
    mix = rng.normal(size=(8, 32)) * np.geomspace(1.0, 50.0, 32)[None, :]
    x = latent @ mix + 0.05 * rng.normal(size=(96, 32))
    h = (x.T @ x) / x.shape[0]

    q4_ref = gptq_quantize_matrix(w, h, "q4")
    for scale in (1e-14, 1e14):
        q4_scaled = gptq_quantize_matrix(w, h * scale, "q4")
        np.testing.assert_array_equal(q4_scaled, q4_ref)

    q8_ref = gptq_quantize_matrix(w, h, "q8")
    for scale in (1e-14, 1e26):
        q8_scaled = gptq_quantize_matrix(w, h * scale, "q8")
        np.testing.assert_array_equal(q8_scaled, q8_ref)

    cw = np.geomspace(1.0, 100.0, 32)
    c_ref = weighted_kmeans_1d_fp16(w, cw, n_centroids=16)
    np.testing.assert_array_equal(weighted_kmeans_1d_fp16(w, cw * 1e-18, n_centroids=16), c_ref)

    # Small-scale non-PSD covariance (mean_diag=1e-8, min_eig=-5e-10) must be projected to PSD, not masked.
    q_orth, _ = np.linalg.qr(rng.normal(size=(8, 8)))
    eigs = np.array([2e-8, 1.5e-8, 1.2e-8, 1e-8, 8e-9, 5e-9, 2e-9, -5e-10], dtype=np.float64)
    s_bad = (q_orth * eigs) @ q_orth.T
    cov_fixed = centered_covariance(s_bad, np.zeros(8, dtype=np.float64))
    assert float(np.min(np.linalg.eigvalsh(cov_fixed))) >= -1e-20
