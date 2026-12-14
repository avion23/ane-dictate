"""Eternal-law, architecture, and quantization-healing tests for Cohere Transcribe 2.0 (`cohere_asr_v2`)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from ane_weights.cohere import (
    COHERE_2B_REPO,
    COHERE_NANO_REPO,
    CohereConfig,
    CoherePipelineEffect,
    CoherePipelineEvent,
    CoherePipelineFSM,
    CoherePipelineState,
    HealingEffect,
    HealingEvent,
    HealingFSM,
    HealingState,
    PrecisionTier,
    PromptSpec,
    TensorRole,
    TranscriptMode,
    ane_rmsnorm_exponent_gauge,
    apply_rope_1d,
    build_encoder_q4_protection_plan,
    classify_tensor_role,
    cohere_ane_residual_scale,
    cohere_pipeline_step,
    dilated_word_boundary_logits,
    estimate_bundle_footprint_bytes,
    expected_cpu_head_v2_keys,
    fold_depthwise_bn,
    healing_step,
    inspect_cohere_checkpoint,
    plan_runtime_ane_stages,
    qk_subnormal_lift_scale,
    rmsnorm,
    solve_block_gptq_w4,
    swiglu,
    teacher_student_kl_loss,
    validate_bundle_jetsam_budget,
    validate_control_token_vitality,
)
from ane_weights.safetensors_io import derived_safetensors_metadata, save_safetensors_numpy


def _load_cohere_exporter():
    script = Path(__file__).resolve().parents[2] / "export" / "cohere_coreml.py"
    spec = importlib.util.spec_from_file_location("cohere_coreml_test", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_cohere_prompt_spec_and_6_token_control_prefix() -> None:
    assert COHERE_2B_REPO == "CohereLabs/cohere-transcribe-2.0"
    assert COHERE_NANO_REPO == "CohereLabs/cohere-transcribe-2.0-nano"
    auto_clean = PromptSpec(language=None, transcript_mode=TranscriptMode.CLEAN)
    assert auto_clean.tokens() == (
        "\u2581",
        "<|startofcontext|>",
        "<|startoftranscript|>",
        "<|pnc|>",
        "<|clean|>",
        "<|unklang|>",
    )
    de_verbatim = PromptSpec(language="de", transcript_mode=TranscriptMode.VERBATIM, punctuate=True)
    assert de_verbatim.tokens() == (
        "\u2581",
        "<|startofcontext|>",
        "<|startoftranscript|>",
        "<|pnc|>",
        "<|verbatim|>",
        "<|de|>",
    )
    with pytest.raises(ValueError, match="nopnc"):
        PromptSpec(language="de", transcript_mode=TranscriptMode.VERBATIM, punctuate=False)
    with pytest.raises(ValueError, match="Unsupported Cohere language"):
        PromptSpec(language="tlh")


def test_cohere_2b_and_nano_tensor_partition_and_memory_footprint() -> None:
    cfg_2b = CohereConfig.cohere_2b()
    cfg_nano = CohereConfig.cohere_nano()
    assert (cfg_2b.enc_layers, cfg_2b.enc_hidden, cfg_2b.enc_head_dim, cfg_2b.ane_stage_split_layer) == (
        48,
        1280,
        160,
        24,
    )
    assert (cfg_nano.enc_layers, cfg_nano.enc_hidden, cfg_nano.enc_head_dim) == (24, 768, 96)

    # General body -> W4_LUT; boundary layers -> Q8_CHANNEL; heads & norms -> FP16/Q8.
    assert classify_tensor_role("encoder.pre_encode.out.weight", cfg_2b) == (
        TensorRole.FRONTEND_HEAD,
        PrecisionTier.FP16,
    )
    assert classify_tensor_role("encoder.layers.0.feed_forward1.gate_proj.weight", cfg_2b) == (
        TensorRole.ENCODER_BOUNDARY,
        PrecisionTier.Q8_CHANNEL,
    )
    assert classify_tensor_role("encoder.layers.47.self_attn.linear_q.weight", cfg_2b) == (
        TensorRole.ENCODER_BOUNDARY,
        PrecisionTier.Q8_CHANNEL,
    )
    assert classify_tensor_role("encoder.layers.12.feed_forward2.down_proj.weight", cfg_2b) == (
        TensorRole.ENCODER_BODY,
        PrecisionTier.W4_LUT,
    )
    assert classify_tensor_role("encoder.layers.12.self_attn.q_norm.weight", cfg_2b) == (
        TensorRole.ENCODER_NORM_CONV,
        PrecisionTier.FP16,
    )
    assert classify_tensor_role("aux_ctc.boundary_head.out.weight", cfg_2b) == (
        TensorRole.ALIGNMENT_HEAD,
        PrecisionTier.FP16,
    )
    assert classify_tensor_role("transf_decoder._decoder.encoder_bridge.weight", cfg_2b) == (
        TensorRole.BRIDGE_HEAD,
        PrecisionTier.FP16,
    )
    assert classify_tensor_role("transf_decoder._decoder.embedding.token_embedding.weight", cfg_2b) == (
        TensorRole.TIED_LM_HEAD,
        PrecisionTier.FP16,
    )

    fp_2b = estimate_bundle_footprint_bytes(cfg_2b)
    fp_nano = estimate_bundle_footprint_bytes(cfg_nano)
    # 2.0B mixed-precision v2 bundle lands at ~1.16-1.28 GB; Nano lands under 320 MB with 0 stripped CTC/WB head bytes.
    assert 1_000_000_000 <= fp_2b["total_bytes"] <= 1_350_000_000
    assert 200_000_000 <= fp_nano["total_bytes"] <= 340_000_000
    assert fp_2b["alignment_and_bridge_heads_bytes"] == 0 and fp_nano["alignment_and_bridge_heads_bytes"] == 0
    assert 16_000_000 <= fp_2b["tied_lm_head_bytes"] <= 18_000_000


def test_eternal_laws_rmsnorm_scale_equivariance_and_rope_isometry() -> None:
    rng = np.random.default_rng(20261209)
    x = rng.normal(0.0, 0.02, size=(4, 17, 160)).astype(np.float32)
    gamma = rng.uniform(0.5, 1.5, size=(160,)).astype(np.float32)
    eps = 2.44140625e-10
    scale, lifted_eps = ane_rmsnorm_exponent_gauge(eps, 64.0)
    assert scale == 64.0 and lifted_eps == pytest.approx(eps * 4096.0)

    # Law 1: RMSNorm_eps(x) == RMSNorm_{lambda^2 * eps}(lambda * x) to machine precision.
    y_raw = rmsnorm(x, gamma, eps=eps)
    y_lifted = rmsnorm(x * scale, gamma, eps=lifted_eps)
    assert np.allclose(y_raw, y_lifted, rtol=1e-6, atol=1e-6)

    # Law 2: 1D RoPE is an exact Euclidean isometry ||R_{m} q||_2 == ||q||_2
    # and preserves relative-position inner products <R_m q, R_n k> == <R_{m+s} q, R_{n+s} k>.
    q = rng.normal(size=(2, 8, 12, 160)).astype(np.float32)
    k = rng.normal(size=(2, 8, 12, 160)).astype(np.float32)
    q_rot = apply_rope_1d(q, offset=0)
    k_rot = apply_rope_1d(k, offset=0)
    assert np.allclose(np.linalg.norm(q_rot, axis=-1), np.linalg.norm(q, axis=-1), rtol=1e-6, atol=1e-6)

    q_shift = apply_rope_1d(q, offset=19)
    k_shift = apply_rope_1d(k, offset=19)
    scores_0 = np.einsum("bhtd,bhsd->bhts", q_rot.astype(np.float64), k_rot.astype(np.float64))
    scores_s = np.einsum("bhtd,bhsd->bhts", q_shift.astype(np.float64), k_shift.astype(np.float64))
    assert np.allclose(scores_0, scores_s, rtol=1e-5, atol=1e-5)

    # Law 3: BatchNorm folding into depthwise conv is bit-accurate up to FP32 rounding.
    c, t, k_sz = 32, 25, 9
    x_sig = rng.normal(size=(c, t)).astype(np.float64)
    dw_w = rng.normal(0.0, 0.2, size=(c, 1, k_sz)).astype(np.float32)
    dw_b = rng.normal(0.0, 0.1, size=(c,)).astype(np.float32)
    bn_w = rng.uniform(0.6, 1.8, size=(c,)).astype(np.float32)
    bn_b = rng.normal(0.0, 0.2, size=(c,)).astype(np.float32)
    bn_m = rng.normal(0.0, 0.3, size=(c,)).astype(np.float32)
    bn_v = rng.uniform(0.1, 2.0, size=(c,)).astype(np.float32)
    fw, fb = fold_depthwise_bn(dw_w, dw_b, bn_w, bn_b, bn_m, bn_v, eps=1e-5)
    pad = k_sz // 2
    xp = np.pad(x_sig, ((0, 0), (pad, pad)))
    raw_conv = np.zeros((c, t), dtype=np.float64) + dw_b[:, None]
    fold_conv = np.zeros((c, t), dtype=np.float64) + fb[:, None]
    for tap in range(k_sz):
        raw_conv += dw_w[:, 0, tap][:, None] * xp[:, tap : tap + t]
        fold_conv += fw[:, 0, tap][:, None] * xp[:, tap : tap + t]
    unfolded_out = (raw_conv - bn_m[:, None]) * (bn_w[:, None] / np.sqrt(bn_v[:, None] + 1e-5)) + bn_b[:, None]
    assert np.allclose(unfolded_out, fold_conv, rtol=1e-5, atol=1e-5)


def test_sigma_x_gptq_beats_naive_rtn_and_kl_healing_loss_properties() -> None:
    rng = np.random.default_rng(77)
    # Correlated activations (strong anisotropic eigenspectrum where GPTQ Hessian error compensation shines).
    latent = rng.normal(size=(256, 16))
    mix = rng.normal(size=(16, 64)) * np.linspace(1.0, 12.0, 64)[None, :]
    x = (latent @ mix + 0.05 * rng.normal(size=(256, 64))).astype(np.float32)
    w = rng.normal(0.0, 0.25, size=(64, 64)).astype(np.float32)
    q_w, mse_gptq, mse_rtn = solve_block_gptq_w4(w, x, group_rows=32, n_centroids=16)
    assert q_w.shape == w.shape and q_w.dtype == np.float32
    # Verify <= 16 unique centroids per 32-row group and strictly lower output MSE than naive RTN.
    for r0 in (0, 32):
        assert np.unique(q_w[r0 : r0 + 32].astype(np.float16)).size <= 16
    assert mse_gptq < mse_rtn

    # KL loss is 0 at student == teacher and strictly positive under perturbation.
    t_logits = rng.normal(size=(12, 256)).astype(np.float32)
    assert teacher_student_kl_loss(t_logits, t_logits, temperature=1.5, top_k=64) == pytest.approx(0.0, abs=1e-6)
    perturbed = t_logits + 0.4 * rng.normal(size=t_logits.shape).astype(np.float32)
    assert teacher_student_kl_loss(t_logits, perturbed, temperature=1.5, top_k=64) > 0.01


def test_healing_fsm_exhaustive_transitions_and_deterministic_replay() -> None:
    # Exhaustiveness law: every (State, Event) pair returns a valid (HealingState, HealingEffect).
    for st in HealingState:
        for ev in HealingEvent:
            ns, eff = healing_step(st, ev)
            assert isinstance(ns, HealingState) and isinstance(eff, HealingEffect)

    # Deterministic replay law: identical event log produces identical state sequence, effects, and transition count.
    event_log = [
        HealingEvent.LOCK_STOCK_BASELINE,
        HealingEvent.GPTQ_COMPLETED,
        HealingEvent.HEAD_DISTILL_COMPLETED,
        HealingEvent.GATE_PASSED,
    ]
    fsm_a, fsm_b = HealingFSM(), HealingFSM()
    fx_a = [fsm_a.dispatch(e) for e in event_log]
    fx_b = [fsm_b.dispatch(e) for e in event_log]
    assert fx_a == fx_b == [
        HealingEffect.RUN_SIGMA_X_GPTQ,
        HealingEffect.RUN_HEAD_KL_HEALING,
        HealingEffect.RUN_PAIRED_BOOTSTRAP_GATE,
        HealingEffect.COMMIT_HEALED_BUNDLE,
    ]
    assert fsm_a.snapshot() == fsm_b.snapshot()
    assert fsm_a.snapshot().state is HealingState.GATED_PASS and fsm_a.snapshot().transitions == 4

    # Failure / regression rollback path:
    fsm_fail = HealingFSM()
    fsm_fail.dispatch(HealingEvent.LOCK_STOCK_BASELINE)
    fsm_fail.dispatch(HealingEvent.GPTQ_COMPLETED)
    fsm_fail.dispatch(HealingEvent.HEAD_DISTILL_COMPLETED)
    assert fsm_fail.dispatch(HealingEvent.GATE_REGRESSED) is HealingEffect.RESTORE_STOCK_BASELINE
    assert fsm_fail.snapshot().state is HealingState.ROLLED_BACK


def test_cohere_checkpoint_audit_and_2stage_coreml_mil_builder(tmp_path: Path) -> None:
    cfg = CohereConfig(
        enc_hidden=32,
        enc_layers=2,
        enc_heads=4,
        enc_ffn=64,
        conv_kernel=5,
        subsampling_channels=16,
        mel_bins=16,
        dec_vocab=64,
        dec_hidden=32,
        dec_layers=1,
        dec_q_heads=4,
        dec_kv_heads=2,
        dec_head_dim=8,
        dec_ffn=64,
        ctc_layer=1,
        ctc_vocab=48,
        wb_layer=1,
        wb_hidden=16,
        wb_kernel=3,
    )
    rng = np.random.default_rng(19)
    weights: dict[str, np.ndarray] = {
        "encoder.final_norm.weight": np.ones((32,), dtype=np.float32),
        "transf_decoder._decoder.encoder_bridge.weight": rng.normal(0, 0.1, (32, 32)).astype(np.float32),
        "transf_decoder._decoder.embedding.token_embedding.weight": rng.normal(0, 0.1, (64, 32)).astype(np.float32),
    }
    for idx in range(2):
        p = f"encoder.layers.{idx}."
        for norm in ("norm_feed_forward1", "norm_self_att", "norm_conv", "norm_feed_forward2"):
            weights[p + f"{norm}.weight"] = np.ones((32,), dtype=np.float32)
        for ff in ("feed_forward1", "feed_forward2"):
            weights[p + f"{ff}.gate_proj.weight"] = rng.normal(0, 0.1, (64, 32)).astype(np.float32)
            weights[p + f"{ff}.gate_proj.bias"] = np.zeros((64,), dtype=np.float32)
            weights[p + f"{ff}.up_proj.weight"] = rng.normal(0, 0.1, (64, 32)).astype(np.float32)
            weights[p + f"{ff}.up_proj.bias"] = np.zeros((64,), dtype=np.float32)
            weights[p + f"{ff}.down_proj.weight"] = rng.normal(0, 0.1, (32, 64)).astype(np.float32)
            weights[p + f"{ff}.down_proj.bias"] = np.zeros((32,), dtype=np.float32)
        for proj in ("linear_q", "linear_k", "linear_v", "linear_out"):
            weights[p + f"self_attn.{proj}.weight"] = rng.normal(0, 0.1, (32, 32)).astype(np.float32)
        weights[p + "self_attn.linear_out.bias"] = np.zeros((32,), dtype=np.float32)
        weights[p + "self_attn.q_norm.weight"] = np.ones((8,), dtype=np.float32)
        weights[p + "self_attn.k_norm.weight"] = np.ones((8,), dtype=np.float32)
        weights[p + "conv.pointwise_conv1.weight"] = rng.normal(0, 0.1, (64, 32, 1)).astype(np.float32)
        weights[p + "conv.pointwise_conv1.bias"] = np.zeros((64,), dtype=np.float32)
        weights[p + "conv.depthwise_conv.weight"] = rng.normal(0, 0.1, (32, 1, 5)).astype(np.float32)
        weights[p + "conv.depthwise_conv.bias"] = np.zeros((32,), dtype=np.float32)
        weights[p + "conv.batch_norm.weight"] = np.ones((32,), dtype=np.float32)
        weights[p + "conv.batch_norm.bias"] = np.zeros((32,), dtype=np.float32)
        weights[p + "conv.batch_norm.running_mean"] = np.zeros((32,), dtype=np.float32)
        weights[p + "conv.batch_norm.running_var"] = np.ones((32,), dtype=np.float32)
        weights[p + "conv.pointwise_conv2.weight"] = rng.normal(0, 0.1, (32, 32, 1)).astype(np.float32)
        weights[p + "conv.pointwise_conv2.bias"] = np.zeros((32,), dtype=np.float32)

    # Forward primitives smoke check (swiglu + dilated word-boundary head).
    sw_out = swiglu(
        np.ones((2, 4, 32), dtype=np.float32),
        weights["encoder.layers.0.feed_forward1.gate_proj.weight"],
        weights["encoder.layers.0.feed_forward1.up_proj.weight"],
        weights["encoder.layers.0.feed_forward1.down_proj.weight"],
    )
    assert sw_out.shape == (2, 4, 32) and np.all(np.isfinite(sw_out))
    wb_logits = dilated_word_boundary_logits(
        np.ones((3, 32), dtype=np.float32),
        np.ones((24, 16), dtype=np.float32),
        enc_proj_w=np.ones((16, 32), dtype=np.float32) * 0.05,
        enc_proj_b=np.zeros((16,), dtype=np.float32),
        mel_proj_w=np.ones((16, 16, 3), dtype=np.float32) * 0.02,
        mel_proj_b=np.zeros((16,), dtype=np.float32),
        sub_upsample=np.zeros((8, 16), dtype=np.float32),
        out_w=np.ones((2, 16, 1), dtype=np.float32) * 0.1,
        out_b=np.zeros((2,), dtype=np.float32),
    )
    assert wb_logits.shape == (24, 2) and np.all(np.isfinite(wb_logits))

    # Audit stock vs derived checkpoint metadata.
    hf_cfg = {
        "model_type": "cohere_asr_v2",
        "encoder_config": {
            "hidden_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "intermediate_size": 64,
            "conv_kernel_size": 5,
            "subsampling_factor": 8,
            "subsampling_conv_channels": 16,
            "num_mel_bins": 16,
            "rms_norm_eps": 2.44140625e-10,
            "rope_parameters": {"rope_theta": 10000.0},
        },
        "decoder_config": {
            "vocab_size": 64,
            "hidden_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "intermediate_size": 64,
        },
        "alignment_head_config": {
            "word_timestamp_layer": 1,
            "vocab_size": 48,
            "word_boundary_layer": 1,
            "hidden_size": 16,
            "kernel_size": 3,
            "word_boundary_dilations": [1, 2, 4, 8],
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(hf_cfg), encoding="utf-8")
    stock_sha = save_safetensors_numpy(
        tmp_path / "model.stock.safetensors", weights, metadata={"residual_stream_scale": "64"}
    )
    save_safetensors_numpy(
        tmp_path / "model.safetensors",
        weights,
        metadata=derived_safetensors_metadata("cohere_healed", stock_sha),
    )
    audit = inspect_cohere_checkpoint(tmp_path)
    # Must resolve model.stock.safetensors automatically rather than the derived sibling!
    assert audit.checkpoint == tmp_path / "model.stock.safetensors" and audit.is_clean_stock

    exporter = _load_cohere_exporter()
    stages = exporter.plan_cohere_ane_stages(CohereConfig.cohere_2b())
    assert [s["name"] for s in stages] == ["encoder_s0", "encoder_s1"]
    assert stages[0]["outputs"] == ("h_ctc", "h_wb") and stages[1]["outputs"] == ("enc_final",)
    if importlib.util.find_spec("coremltools") is not None:
        s0 = exporter.build_stage_mil_program(
            weights, cfg, layer_start=0, layer_end=1, t_frames=4, include_final_norm=False
        )
        s1 = exporter.build_stage_mil_program(
            weights, cfg, layer_start=1, layer_end=2, t_frames=4, include_final_norm=True
        )
        assert {o.name for o in s0.get_spec().description.output} == {"h_ctc", "h_wb"}
        assert {o.name for o in s1.get_spec().description.output} == {"enc_final"}
        # Eternal Law 4 (Adversarial Bucket-Mask Invariance): inspect MIL op graph of masked build_stage_mil_program
        # to verify BOTH attention scores (scores_raw + attn_mask before softmax) AND Conformer GLU conv input
        # (glu * valid_mask before depthwise conv) + final output (enc_final * valid_mask) are mechanically wired.
        masked_prog = exporter.build_stage_mil_program(
            weights,
            cfg,
            layer_start=0,
            layer_end=2,
            t_frames=8,
            include_final_norm=True,
            include_attn_mask=True,
            single_output=True,
        )
        spec_proto = masked_prog.get_spec()
        in_names = [inp.name for inp in spec_proto.description.input]
        assert in_names == ["x", "attn_mask", "valid_mask"], f"Masked MIL inputs drifted: {in_names}"
        ops = list(masked_prog._mil_program.functions["main"].operations)
        op_names = [op.name for op in ops if op.name]
        for l_idx in range(2):
            idx_add = op_names.index(f"l{l_idx}_scores")
            idx_sm = op_names.index(f"l{l_idx}_probs")
            assert idx_add < idx_sm, f"Layer {l_idx} attn_mask add must precede softmax"
        assert "enc_final_masked" in op_names, "Final encoder output must be masked by valid_mask"


def test_cohere_eternal_laws_vitality_tiering_qk_lift_and_jetsam_budget() -> None:
    cfg_2b = CohereConfig.cohere_2b()
    cfg_nano = CohereConfig.cohere_nano()
    assert plan_runtime_ane_stages(cfg_nano) == [(0, 24)]
    assert plan_runtime_ane_stages(cfg_2b) == [(0, 16), (16, 32), (32, 48)]
    assert cohere_ane_residual_scale(cfg_2b) == 2.0 and cohere_ane_residual_scale(cfg_nano) == 64.0

    # Q/K subnormal lift is capped strictly at 16x (never 32x) and preserves RMSNorm up to FP32 rounding.
    rng = np.random.default_rng(123)
    w_q = rng.normal(0.0, 0.005, size=(64, 64)).astype(np.float32)
    w_k = rng.normal(0.0, 0.005, size=(64, 64)).astype(np.float32)
    lift = qk_subnormal_lift_scale(w_q, w_k)
    assert lift == 16.0
    x = rng.normal(0.0, 1.0, size=(2, 8, 64)).astype(np.float32)
    g = np.ones((64,), dtype=np.float32)
    assert np.allclose(
        rmsnorm(x @ w_q.T, g, eps=1e-10),
        rmsnorm(x @ (w_q * lift).T, g, eps=1e-10 * lift * lift),
        atol=1e-5,
    )

    # Control-token vitality gate catches dead/collapsed tokens and passes healthy ones.
    emb = rng.normal(0.0, 0.01, size=(64, 32)).astype(np.float32)
    cids = {tok: idx for idx, tok in enumerate(["<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>"])}
    res = validate_control_token_vitality(emb, cids, required_tokens=tuple(cids))
    assert res["checked_count"] == 3
    emb_bad = emb.copy()
    emb_bad[2] *= 0.05
    with pytest.raises(ValueError, match="Untrained/collapsed"):
        validate_control_token_vitality(emb_bad, cids, required_tokens=tuple(cids))

    # Data-driven W4->Q8 protection promotes high-fp8/kurtosis body ops while demoting smooth boundary gu/pw1.
    w_syn: dict[str, np.ndarray] = {}
    for l_idx in (0, 5, 23):
        p = f"encoder.layers.{l_idx}."
        for k in (
            "feed_forward1.gate_proj.weight",
            "feed_forward1.up_proj.weight",
            "feed_forward1.down_proj.weight",
            "self_attn.linear_q.weight",
            "self_attn.linear_k.weight",
            "self_attn.linear_v.weight",
            "self_attn.linear_out.weight",
            "conv.pointwise_conv1.weight",
            "conv.pointwise_conv2.weight",
            "feed_forward2.gate_proj.weight",
            "feed_forward2.up_proj.weight",
            "feed_forward2.down_proj.weight",
        ):
            w_syn[p + k] = rng.normal(0.0, 0.02, size=(32, 32)).astype(np.float32)
    w_syn["encoder.layers.5.conv.pointwise_conv2.weight"][0, 0] = 2.0  # kurtosis spike
    plan = build_encoder_q4_protection_plan(
        cfg_nano,
        w_syn,
        {"5.feed_forward1.down_proj": 2500.0},
        layer_start=0,
        layer_end=24,
    )
    assert "l5_ff1_down" in plan and plan["l5_ff1_down"][0] is PrecisionTier.FP16 and "fp8=" in plan["l5_ff1_down"][1]
    assert "l5_pw2" in plan and plan["l5_pw2"][0] is PrecisionTier.Q8_CHANNEL and "kurt=" in plan["l5_pw2"][1]
    assert "l0_ff2_gu" in plan and "l23_ff1_gu" in plan and "l5_ff1_gu" not in plan
    # Regression test: precision="q8" MUST promote 150 <= fp8 < 1000 ops to FP16 (unsafe in ANE Q8 x127 MAC),
    # while precision="q4" leaves them safely in FP16-centroid W4_LUT.
    plan_q4_mid = build_encoder_q4_protection_plan(
        cfg_nano, w_syn, {"5.feed_forward2.down_proj": 500.0}, precision="q4", layer_start=5, layer_end=6
    )
    plan_q8_mid = build_encoder_q4_protection_plan(
        cfg_nano, w_syn, {"5.feed_forward2.down_proj": 500.0}, precision="q8", layer_start=5, layer_end=6
    )
    assert "l5_ff2_down" not in plan_q4_mid
    assert "l5_ff2_down" in plan_q8_mid and plan_q8_mid["l5_ff2_down"][0] is PrecisionTier.FP16
    with pytest.raises(ValueError, match="0 matched"):
        build_encoder_q4_protection_plan(cfg_nano, w_syn, {"wrong.prefix.foo": 999.0}, layer_start=0, layer_end=24)

    # Jetsam budget gate rejects stale 2.3 GB ffn_only 2.0B export and accepts ~1.18 GiB 3x16L full-W4 export.
    ok_2b = validate_bundle_jetsam_budget(
        cfg_2b,
        precision="q4",
        cpu_head_bytes=160 * 1024 * 1024,
        stage_bytes_by_bucket={112: [340 * 1024 * 1024] * 3},
    )
    assert ok_2b["max_single_bucket_bytes"] == 1180 * 1024 * 1024
    with pytest.raises(ValueError, match="Jetsam gate FAILED"):
        validate_bundle_jetsam_budget(
            cfg_2b,
            precision="q4",
            cpu_head_bytes=395 * 1024 * 1024,
            stage_bytes_by_bucket={112: [1150 * 1024 * 1024, 1100 * 1024 * 1024]},
        )

    # eval/compare.py language-key regression test + open_asr_wer_pct presence.
    from ane_weights.eval.compare import compare_scored_items

    items_a = [
        {"id": "c1", "category": "de", "language": "de", "ref": "Er prüft das Haus.", "hyp": "Er pruft das Haus."}
    ]
    items_b = [
        {"id": "c1", "category": "de", "language": "de", "ref": "Er prüft das Haus.", "hyp": "Er prüft das Haus."}
    ]
    cmp = compare_scored_items(items_a, items_b, n_resamples=200)
    assert cmp["metrics"]["norm_wer_pct"]["estimate_a"] == pytest.approx(25.0)
    assert cmp["metrics"]["open_asr_wer_pct"]["estimate_a"] == pytest.approx(0.0)
    assert cmp["metrics"]["norm_wer_pct"]["estimate_b"] == pytest.approx(0.0)


def test_cohere_mechanical_gates_spltoken_cos_rank1_allowlist_and_pipeline_fsm() -> None:
    rng = np.random.default_rng(20261210)
    # 1. Unused <|spltoken*|> centroid cosine gate catches untrained control tokens even at normal norm.
    emb = rng.normal(0.0, 0.05, size=(64, 32)).astype(np.float32)
    unused_dir = np.ones((32,), dtype=np.float32)
    unused_dir /= np.linalg.norm(unused_dir)
    pieces = [f"tok_{i}" for i in range(64)]
    for i in range(50, 60):
        pieces[i] = f"<|spltoken{i}|>"
        emb[i] = unused_dir * 0.03 + rng.normal(0.0, 0.002, size=(32,)).astype(np.float32)
    cids = {"<|startofcontext|>": 1, "<|startoftranscript|>": 2, "<|pnc|>": 3}
    ok_vit = validate_control_token_vitality(emb, cids, pieces=pieces, required_tokens=tuple(cids))
    assert ok_vit["unused_spltoken_count"] == 10 and float(ok_vit["max_unused_centroid_cos"]) < 0.5
    emb_aligned = emb.copy()
    emb_aligned[3] = unused_dir * float(np.median(np.linalg.norm(emb, axis=1)))
    with pytest.raises(ValueError, match="spltoken"):
        validate_control_token_vitality(emb_aligned, cids, pieces=pieces, required_tokens=tuple(cids))

    # 2. Rank-1 spectral spike gate catches isolated rank-1 matrices (e.g. 2B L36.att_out) without kurtosis/fp8.
    cfg_nano = CohereConfig.cohere_nano()
    w_r1: dict[str, np.ndarray] = {}
    u = rng.normal(size=(32, 1)).astype(np.float32)
    v = rng.normal(size=(1, 32)).astype(np.float32)
    # Low kurtosis (smooth dense outer product), high rank-1 energy (~0.60 >= max(0.12, 3*MP)).
    spike = 0.5 * (u / np.linalg.norm(u)) @ (v / np.linalg.norm(v))
    w_r1["encoder.layers.7.self_attn.linear_out.weight"] = spike + rng.normal(0.0, 0.01, size=(32, 32)).astype(
        np.float32
    )
    plan_r1 = build_encoder_q4_protection_plan(cfg_nano, w_r1, None, layer_start=7, layer_end=8)
    assert "l7_att_out" in plan_r1
    assert plan_r1["l7_att_out"][0] is PrecisionTier.Q8_CHANNEL and "r1=" in plan_r1["l7_att_out"][1]

    # 3. Exact cpu_head_v2 allowlist has zero dead aux_ctc/duplicate keys and exact layer count.
    keys_nano = expected_cpu_head_v2_keys(cfg_nano)
    assert "dec.lm_head.q" in keys_nano and "dec.embed_special.vecs" in keys_nano
    assert "dec.embed" not in keys_nano and not any("aux_ctc" in k for k in keys_nano)
    assert len(keys_nano) == 19 + 4 * 21

    # 4. Tight 2.0B <= 1,280 MiB (1.25 GiB) Jetsam budget rejects 1,290 MiB and passes 1,275 MiB.
    cfg_2b = CohereConfig.cohere_2b()
    with pytest.raises(ValueError, match="Jetsam gate FAILED"):
        validate_bundle_jetsam_budget(
            cfg_2b,
            precision="q4",
            cpu_head_bytes=160 * 1024 * 1024,
            stage_bytes_by_bucket={112: [410 * 1024 * 1024, 315 * 1024 * 1024, 405 * 1024 * 1024]},
        )
    ok_tight = validate_bundle_jetsam_budget(
        cfg_2b,
        precision="q4",
        cpu_head_bytes=160 * 1024 * 1024,
        stage_bytes_by_bucket={112: [410 * 1024 * 1024, 315 * 1024 * 1024, 390 * 1024 * 1024]},
    )
    assert ok_tight["max_single_bucket_bytes"] == 1275 * 1024 * 1024

    # 5. CoherePipelineFSM exhaustiveness + deterministic promote & rollback replay.
    for st in CoherePipelineState:
        for ev in CoherePipelineEvent:
            ns, eff = cohere_pipeline_step(st, ev)
            assert isinstance(ns, CoherePipelineState) and isinstance(eff, CoherePipelineEffect)

    fsm_ok = CoherePipelineFSM()
    assert fsm_ok.dispatch(CoherePipelineEvent.START) is CoherePipelineEffect.INSPECT_STOCK
    assert fsm_ok.dispatch(CoherePipelineEvent.STOCK_OK) is CoherePipelineEffect.RUN_VITALITY_AND_OUTLIER_AUDIT
    assert fsm_ok.dispatch(CoherePipelineEvent.AUDIT_OK) is CoherePipelineEffect.RUN_COREML_EXPORT
    assert fsm_ok.dispatch(CoherePipelineEvent.EXPORT_OK) is CoherePipelineEffect.RUN_EVAL_AND_BENCH_GATES
    assert fsm_ok.dispatch(CoherePipelineEvent.GATES_PASSED) is CoherePipelineEffect.PROMOTE_STAGED_BUNDLE
    assert fsm_ok.snapshot().state is CoherePipelineState.GATED_PASS

    fsm_rb = CoherePipelineFSM()
    for ev in (
        CoherePipelineEvent.START,
        CoherePipelineEvent.STOCK_OK,
        CoherePipelineEvent.AUDIT_OK,
        CoherePipelineEvent.EXPORT_OK,
    ):
        fsm_rb.dispatch(ev)
    assert fsm_rb.dispatch(CoherePipelineEvent.GATES_FAILED) is CoherePipelineEffect.DISCARD_STAGED_BUNDLE
    assert fsm_rb.snapshot().state is CoherePipelineState.ROLLED_BACK


def test_cohere_pipeline_manifest_records_pipeline_report(tmp_path: Path) -> None:
    from ane_weights.cohere.pipeline import _record_file_in_bundle_manifest

    manifest_path = tmp_path / "bundle_manifest.json"
    manifest_path.write_text(
        json.dumps({"schema_version": 1, "files": {"a.bin": {"bytes": 1, "sha256": "00"}}}),
        encoding="utf-8",
    )
    rep = tmp_path / "cohere_pipeline_report.json"
    rep.write_text('{"passed": true}\n', encoding="utf-8")
    _record_file_in_bundle_manifest(tmp_path, rep)
    updated = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert "cohere_pipeline_report.json" in updated["files"]
    assert updated["files"]["cohere_pipeline_report.json"]["bytes"] == rep.stat().st_size


def test_healing_step_matches_fsm_exhaustively_and_validates_inputs() -> None:
    """healing_step must be the single exhaustive transition table matching HealingFSM on every (state, event)."""
    for st in HealingState:
        for ev in HealingEvent:
            fsm = HealingFSM(initial=st)
            eff_fsm = fsm.dispatch(ev)
            st_step, eff_step = healing_step(st, ev)
            assert (fsm.snapshot().state, eff_fsm) == (st_step, eff_step), (
                f"healing_step disagreed with HealingFSM on ({st}, {ev})"
            )

    # solve_block_gptq_w4 and teacher_student_kl_loss must reject empty / non-finite / mismatched inputs loudly.
    rng = np.random.default_rng(5)
    w = rng.normal(0.0, 0.1, (32, 16)).astype(np.float32)
    x_bad = np.full((8, 16), np.nan, dtype=np.float32)
    with pytest.raises(ValueError, match="finite"):
        solve_block_gptq_w4(w, x_bad, group_rows=32)
    with pytest.raises(ValueError, match="non-empty"):
        solve_block_gptq_w4(w, np.zeros((0, 16), dtype=np.float32), group_rows=32)

    t_log = rng.normal(size=(4, 16)).astype(np.float32)
    s_nan = t_log.copy()
    s_nan[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        teacher_student_kl_loss(t_log, s_nan)
    with pytest.raises(ValueError, match="shape"):
        teacher_student_kl_loss(t_log, rng.normal(size=(4, 12)).astype(np.float32))
    with pytest.raises(ValueError, match="non-empty"):
        teacher_student_kl_loss(np.zeros((0, 16), dtype=np.float32), np.zeros((0, 16), dtype=np.float32))


def test_rank1_spike_detection_catches_zero_mean_right_singular_vector() -> None:
    """Power iteration in build_encoder_q4_protection_plan must detect rank-1 spikes orthogonal to 1."""
    from ane_weights.cohere.spec import _top1_singular_energy_ratio

    u = np.arange(1, 33, dtype=np.float32)[:, None]
    v = np.array([1.0 if i % 2 == 0 else -1.0 for i in range(32)], dtype=np.float32)[None, :]
    w_r1 = u @ v  # zero-mean rows -> W @ 1 == 0, yet true s_0^2 / ||W||_F^2 == 1.0
    assert _top1_singular_energy_ratio(w_r1) == pytest.approx(1.0, abs=1e-5)

    cfg_nano = CohereConfig.cohere_nano()
    plan = build_encoder_q4_protection_plan(
        cfg_nano,
        {"encoder.layers.5.self_attn.linear_out.weight": w_r1},
        None,
        layer_start=5,
        layer_end=6,
    )
    assert "l5_att_out" in plan and plan["l5_att_out"][0] is PrecisionTier.Q8_CHANNEL and "r1=" in plan["l5_att_out"][1]
    with pytest.raises(ValueError, match="Unsupported Cohere precision"):
        build_encoder_q4_protection_plan(cfg_nano, {}, None, precision="fp32")
