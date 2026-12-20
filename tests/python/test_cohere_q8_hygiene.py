"""Fast unit & MIL IR tests for Cohere Q8 RoPE FP16 hygiene and explicit unprofiled `fp8_scales` tracking."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from ane_weights.cohere.pipeline import verify_cohere_bundle
from ane_weights.cohere.spec import (
    COHERE_ENCODER_MIL_LINEAR_SUFFIXES,
    COHERE_ENCODER_OP_FP8_KEYS,
    COHERE_ENCODER_OPTIONAL_FP8_SUFFIXES,
    COHERE_ENCODER_REQUIRED_FP8_SUFFIXES,
    PW2_DOWN_GAUGE,
    CohereConfig,
    PrecisionTier,
    build_encoder_q4_protection_plan,
    resolve_encoder_op_fp8_scales,
    validate_encoder_op_precision_tiers,
)


def _load_cohere_exporter():
    script = Path(__file__).resolve().parents[2] / "export" / "cohere_coreml.py"
    spec = importlib.util.spec_from_file_location("cohere_coreml_q8_hygiene_test", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_pipeline_test_module():
    script = Path(__file__).resolve().parent / "test_cohere_pipeline.py"
    spec = importlib.util.spec_from_file_location("cohere_pipeline_test_helpers", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_1l_cohere_weights(
    *,
    enc_hidden: int = 256,
    enc_heads: int = 2,
    enc_ffn: int = 512,
    conv_kernel: int = 5,
    seed: int = 20261212,
) -> tuple[CohereConfig, dict[str, np.ndarray]]:
    """Tiny 1-layer Cohere encoder where `half_d = 64` so `t_frames = 40` gives 2,560 > 2,048 RoPE elements."""
    rng = np.random.default_rng(seed)
    cfg = CohereConfig(
        enc_hidden=enc_hidden,
        enc_layers=1,
        enc_heads=enc_heads,
        enc_ffn=enc_ffn,
        conv_kernel=conv_kernel,
        subsampling_channels=16,
        mel_bins=16,
        dec_vocab=64,
        dec_hidden=enc_hidden,
        dec_layers=1,
        dec_q_heads=enc_heads,
        dec_kv_heads=2,
        dec_head_dim=enc_hidden // enc_heads,
        dec_ffn=enc_ffn,
        ctc_layer=1,
        ctc_vocab=48,
        wb_layer=1,
        wb_hidden=16,
        wb_kernel=3,
    )
    p = "encoder.layers.0."
    weights: dict[str, np.ndarray] = {
        "encoder.final_norm.weight": rng.uniform(0.8, 1.2, (enc_hidden,)).astype(np.float32),
    }
    for norm in ("norm_feed_forward1", "norm_self_att", "norm_conv", "norm_feed_forward2"):
        weights[p + f"{norm}.weight"] = rng.uniform(0.8, 1.2, (enc_hidden,)).astype(np.float32)
    for ff in ("feed_forward1", "feed_forward2"):
        weights[p + f"{ff}.gate_proj.weight"] = rng.normal(0.0, 0.10, (enc_ffn, enc_hidden)).astype(np.float32)
        weights[p + f"{ff}.gate_proj.bias"] = rng.normal(0.0, 0.03, (enc_ffn,)).astype(np.float32)
        weights[p + f"{ff}.up_proj.weight"] = rng.normal(0.0, 0.10, (enc_ffn, enc_hidden)).astype(np.float32)
        weights[p + f"{ff}.up_proj.bias"] = rng.normal(0.0, 0.03, (enc_ffn,)).astype(np.float32)
        weights[p + f"{ff}.down_proj.weight"] = rng.normal(0.0, 0.08, (enc_hidden, enc_ffn)).astype(np.float32)
        weights[p + f"{ff}.down_proj.bias"] = rng.normal(0.0, 0.02, (enc_hidden,)).astype(np.float32)
    for proj in ("linear_q", "linear_k", "linear_v", "linear_out"):
        weights[p + f"self_attn.{proj}.weight"] = rng.normal(0.0, 0.10, (enc_hidden, enc_hidden)).astype(np.float32)
    weights[p + "self_attn.linear_out.bias"] = rng.normal(0.0, 0.02, (enc_hidden,)).astype(np.float32)
    weights[p + "self_attn.q_norm.weight"] = rng.uniform(0.8, 1.2, (enc_hidden // enc_heads,)).astype(np.float32)
    weights[p + "self_attn.k_norm.weight"] = rng.uniform(0.8, 1.2, (enc_hidden // enc_heads,)).astype(np.float32)
    weights[p + "conv.pointwise_conv1.weight"] = rng.normal(0.0, 0.10, (2 * enc_hidden, enc_hidden, 1)).astype(
        np.float32
    )
    weights[p + "conv.pointwise_conv1.bias"] = rng.normal(0.0, 0.02, (2 * enc_hidden,)).astype(np.float32)
    weights[p + "conv.depthwise_conv.weight"] = rng.normal(0.0, 0.10, (enc_hidden, 1, conv_kernel)).astype(np.float32)
    weights[p + "conv.depthwise_conv.bias"] = rng.normal(0.0, 0.02, (enc_hidden,)).astype(np.float32)
    weights[p + "conv.batch_norm.weight"] = rng.uniform(0.8, 1.2, (enc_hidden,)).astype(np.float32)
    weights[p + "conv.batch_norm.bias"] = rng.normal(0.0, 0.02, (enc_hidden,)).astype(np.float32)
    weights[p + "conv.batch_norm.running_mean"] = rng.normal(0.0, 0.1, (enc_hidden,)).astype(np.float32)
    weights[p + "conv.batch_norm.running_var"] = rng.uniform(0.5, 1.5, (enc_hidden,)).astype(np.float32)
    weights[p + "conv.pointwise_conv2.weight"] = rng.normal(0.0, 0.08, (enc_hidden, enc_hidden, 1)).astype(np.float32)
    weights[p + "conv.pointwise_conv2.bias"] = rng.normal(0.0, 0.02, (enc_hidden,)).astype(np.float32)
    return cfg, weights


def _make_upstream_fp8_scales(
    enc_layers: int,
    *,
    include_pw2: bool = False,
    overrides: dict[str, float] | None = None,
) -> dict[str, float]:
    """Builds an upstream-authentic Cohere `fp8_scales` dict (9 keys/layer without `pw2`, or 10 with `pw2`)."""
    scales: dict[str, float] = {}
    for l_idx in range(enc_layers):
        for suffix, bases in COHERE_ENCODER_OP_FP8_KEYS.items():
            if suffix == "pw2" and not include_pw2:
                continue
            for base in bases:
                k = f"{l_idx}.{base}"
                scales[k] = 15.0 if overrides is None else overrides.get(k, 15.0)
    return scales


def test_compress_cohere_encoder_keeps_rope_and_non_layer_constants_fp16() -> None:
    """RoPE `cos_tbl`/`sin_tbl` (`mul_*_y_0`, >2048 elems) and `l0_dw` stay exact FP16 `const` in Q8 and Q4."""
    if importlib.util.find_spec("coremltools") is None:
        pytest.skip("coremltools optional extra not installed")
    exporter = _load_cohere_exporter()
    cfg, weights = _make_1l_cohere_weights(enc_hidden=256, enc_heads=2, enc_ffn=512)
    t_frames = 40  # half_d=64 -> 64 * 40 = 2,560 > weight_threshold=2048
    cos_expected, sin_expected = exporter.rope_cos_sin_tables(t_frames, cfg.enc_head_dim, cfg.rope_theta)
    assert cos_expected.size == 2560 and sin_expected.size == 2560

    fp16_model = exporter.build_stage_mil_program(
        weights,
        cfg,
        layer_start=0,
        layer_end=1,
        t_frames=t_frames,
        include_final_norm=True,
        include_attn_mask=True,
        single_output=True,
    )

    # 1. Q8 compression: only non-FP16 stage linear convs use constexpr_blockwise_shift_scale; RoPE stays FP16 const.
    q8_model = exporter.compress_cohere_encoder(
        fp16_model,
        cfg,
        "q8",
        layer_start=0,
        layer_end=1,
        fp16_protected_ops={"l0_ff1_down"},
    )
    q8_audit = exporter.audit_compressed_encoder_mil(q8_model, cfg, layer_start=0, layer_end=1)
    assert q8_audit["quantized_non_layer_ops"] == 0
    assert q8_audit["quantized_linear_ops"] == 7
    assert "l0_ff1_down" not in q8_audit["op_producers"]
    assert all(p == "constexpr_blockwise_shift_scale" for p in q8_audit["op_producers"].values())

    q8_ops = list(q8_model._mil_program.functions["main"].operations)
    rope_cos_hits = 0
    rope_sin_hits = 0
    for op in q8_ops:
        if op.op_type == "mul":
            y_var = op.inputs["y"]
            y_op = y_var.op
            if y_op is not None and y_op.op_type == "const" and getattr(y_var, "shape", None) == (1, 1, 64, 40):
                val = y_var.val
                if np.array_equal(val, cos_expected):
                    rope_cos_hits += 1
                elif np.array_equal(val, sin_expected):
                    rope_sin_hits += 1
        assert not (
            op.op_type.startswith("constexpr_")
            and (op.name or "").startswith("mul_")
        ), f"RoPE constant unexpectedly quantized: {op.name}"
    assert rope_cos_hits == 4 and rope_sin_hits == 4  # q1*cos, q2*cos, k1*cos, k2*cos & same for sin

    # 2. Q4 compression with mixed FP16 + Q8 + W4_LUT tiers also keeps RoPE exact FP16 const.
    q4_model = exporter.compress_cohere_encoder(
        fp16_model,
        cfg,
        "q4",
        layer_start=0,
        layer_end=1,
        fp16_protected_ops={"l0_ff1_down"},
        q8_protected_ops={"l0_pw2"},
    )
    q4_audit = exporter.audit_compressed_encoder_mil(q4_model, cfg, layer_start=0, layer_end=1)
    assert q4_audit["quantized_non_layer_ops"] == 0
    assert q4_audit["quantized_linear_ops"] == 7
    assert q4_audit["op_producers"]["l0_pw2"] == "constexpr_blockwise_shift_scale"
    for suffix in COHERE_ENCODER_MIL_LINEAR_SUFFIXES:
        op_name = f"l0_{suffix}"
        if op_name in ("l0_ff1_down", "l0_pw2"):
            continue
        assert q4_audit["op_producers"][op_name] == "constexpr_lut_to_dense"

    # 3. Unknown op names in protected sets fail loudly.
    with pytest.raises(ValueError, match="unknown Cohere linear op"):
        exporter.compress_cohere_encoder(
            fp16_model, cfg, "q8", layer_start=0, layer_end=1, fp16_protected_ops={"mul_1_y_0"}
        )


def test_audit_compressed_encoder_mil_and_bundle_verify_reject_quantized_rope(tmp_path: Path) -> None:
    """Audit helper & `verify_cohere_bundle` fail loudly if a RoPE `mul_*_y_0` constant is INT8-quantized."""
    if importlib.util.find_spec("coremltools") is None:
        pytest.skip("coremltools optional extra not installed")
    import coremltools as ct

    exporter = _load_cohere_exporter()
    cfg, weights = _make_1l_cohere_weights(enc_hidden=256, enc_heads=2, enc_ffn=512)
    fp16_model = exporter.build_stage_mil_program(
        weights,
        cfg,
        layer_start=0,
        layer_end=1,
        t_frames=40,
        include_final_norm=True,
        include_attn_mask=True,
        single_output=True,
    )

    # Reproduce the exact legacy `global_config` defect directly and prove the audit catches it.
    buggy_cfg = ct.optimize.coreml.OptimizationConfig(
        global_config=ct.optimize.coreml.OpLinearQuantizerConfig(
            mode="linear_symmetric",
            dtype="int8",
            granularity="per_channel",
            weight_threshold=2048,
        ),
        op_name_configs={"l0_dw": None},
    )
    buggy_model = ct.optimize.coreml.linear_quantize_weights(fp16_model, config=buggy_cfg)
    with pytest.raises(ValueError, match="non-layer constant.*mul_"):
        exporter.audit_compressed_encoder_mil(buggy_model, cfg, layer_start=0, layer_end=1)

    # Also verify compiled `.mlmodelc` auditor catches quantized `mul_1_y_0_quantized` in `model.mil`.
    pipeline_tests = _load_pipeline_test_module()
    bundle = pipeline_tests._make_synthetic_cohere_bundle(tmp_path / "rope_q8_bundle", precision="q8", buckets=(16,))
    mil_path = bundle / "encoder_t16.mlmodelc" / "model.mil"
    mil_text = mil_path.read_text(encoding="utf-8")
    injected = (
        '        tensor<fp16, [1, 1, 8, 16]> mul_1_y_0_quantized = constexpr_blockwise_shift_scale('
        'data = tensor<int8, [16, 16, 1, 1]>(BLOBFILE(path = string("@model_path/weights/weight.bin"), '
        'offset = uint64(0))), scale = tensor<fp16, [16, 1, 1, 1]>'
        '(BLOBFILE(path = string("@model_path/weights/weight.bin"), offset = uint64(0))))'
        '[name = string("mul_1_y_0_quantized")];\n'
    )
    mil_path.write_text(mil_text.replace("    } -> (enc_final);", injected + "    } -> (enc_final);"), encoding="utf-8")
    with pytest.raises(ValueError, match="non-layer constant 'mul_1_y_0_quantized'"):
        verify_cohere_bundle(bundle, verify_sha256=False)


def test_resolve_encoder_op_fp8_scales_tracks_unprofiled_pw2_and_fails_on_missing_required() -> None:
    """Missing `pw2` resolves to explicit `None` (never `0.0`); missing required/fused ops fail loudly."""
    assert COHERE_ENCODER_OPTIONAL_FP8_SUFFIXES == frozenset({"pw2"})
    assert "pw2" not in COHERE_ENCODER_REQUIRED_FP8_SUFFIXES
    assert len(COHERE_ENCODER_REQUIRED_FP8_SUFFIXES) == 7

    cfg = CohereConfig(enc_hidden=32, enc_layers=4, enc_heads=4, enc_ffn=64)
    upstream = _make_upstream_fp8_scales(
        4,
        include_pw2=False,
        overrides={
            "1.feed_forward1.gate_proj": 20.0,
            "1.feed_forward1.up_proj": 45.0,
            "1.feed_forward1.down_proj": 1800.0,
            "2.feed_forward2.down_proj": 250.0,
        },
    )
    assert len(upstream) == 4 * 9

    resolved = resolve_encoder_op_fp8_scales(cfg, upstream, layer_start=0, layer_end=4, require_complete=True)
    assert len(resolved) == 4 * 8
    assert resolved["l1_ff1_gu"] == pytest.approx(45.0)
    assert resolved["l1_ff1_down"] == pytest.approx(1800.0)
    assert resolved["l2_ff2_down"] == pytest.approx(250.0)
    for l_idx in range(4):
        assert f"l{l_idx}_pw2" in resolved
        assert resolved[f"l{l_idx}_pw2"] is None, "Missing pw2 must be explicit None, never 0.0"

    # Missing an unexpected profiled op (e.g. l2_qkv) fails loudly under require_complete=True.
    dropped_qkv = dict(upstream)
    dropped_qkv.pop("2.self_attn.qkv_proj")
    with pytest.raises(ValueError, match="missing 1 required profiled encoder op.*l2_qkv"):
        resolve_encoder_op_fp8_scales(cfg, dropped_qkv, layer_start=0, layer_end=4, require_complete=True)

    # Partial fused op (gate_proj present without up_proj) fails loudly even without require_complete.
    partial_gu = dict(upstream)
    partial_gu.pop("1.feed_forward1.up_proj")
    with pytest.raises(ValueError, match="partially profiled fused.*l1_ff1_gu"):
        resolve_encoder_op_fp8_scales(cfg, partial_gu, layer_start=0, layer_end=4, require_complete=False)

    # Disallowing unprofiled suffixes rejects missing pw2 loudly.
    with pytest.raises(ValueError, match="missing 4 required profiled encoder op.*l0_pw2"):
        resolve_encoder_op_fp8_scales(
            cfg,
            upstream,
            layer_start=0,
            layer_end=4,
            require_complete=True,
            allow_unprofiled_suffixes=frozenset(),
        )

    # Empty fp8_scales fails loudly with require_complete=True, and emits explicit None with include_unprofiled=True.
    with pytest.raises(ValueError, match="empty"):
        resolve_encoder_op_fp8_scales(cfg, {}, layer_start=0, layer_end=4, require_complete=True)
    all_none = resolve_encoder_op_fp8_scales(cfg, {}, layer_start=0, layer_end=4, include_unprofiled=True)
    assert len(all_none) == 32 and all(v is None for v in all_none.values())


def test_protection_plan_validator_and_bundle_verify_handle_unprofiled_pw2_cleanly(tmp_path: Path) -> None:
    """Protection plan, tier validator, and `verify_cohere_bundle` track unprofiled `pw2` as explicit `None`."""
    rng = np.random.default_rng(20261212)
    cfg = CohereConfig(enc_hidden=32, enc_layers=4, enc_heads=4, enc_ffn=64)
    weights: dict[str, np.ndarray] = {}
    for l_idx in range(4):
        p = f"encoder.layers.{l_idx}."
        weights[p + "conv.pointwise_conv2.weight"] = rng.normal(0.0, 0.02, (32, 32, 1)).astype(np.float32)
    weights["encoder.layers.1.conv.pointwise_conv2.weight"][0, 0, 0] = 3.0  # kurtosis spike -> Q8 protected

    upstream = _make_upstream_fp8_scales(
        4,
        include_pw2=False,
        overrides={"1.feed_forward1.down_proj": 2000.0, "1.feed_forward2.down_proj": 300.0},
    )
    plan = build_encoder_q4_protection_plan(
        cfg, weights, upstream, precision="q4", layer_start=0, layer_end=4, require_complete_fp8=True
    )
    assert plan["l1_ff1_down"][0] is PrecisionTier.FP16
    assert plan["l1_pw2"][0] is PrecisionTier.Q8_CHANNEL
    assert "fp8=unprofiled" in plan["l1_pw2"][1]
    assert "fp8=0" not in plan["l1_pw2"][1]

    # Missing required op fails loudly inside build_encoder_q4_protection_plan when require_complete_fp8=True.
    incomplete = dict(upstream)
    incomplete.pop("3.self_attn.o_proj")
    with pytest.raises(ValueError, match="missing 1 required profiled encoder op.*l3_att_out"):
        build_encoder_q4_protection_plan(
            cfg, weights, incomplete, precision="q4", layer_start=0, layer_end=4, require_complete_fp8=True
        )

    # validate_encoder_op_precision_tiers accurately separates profiled vs unprofiled ops.
    op_tiers = {
        f"l{l_idx}_{suffix}": (plan[f"l{l_idx}_{suffix}"][0] if f"l{l_idx}_{suffix}" in plan else PrecisionTier.W4_LUT)
        for l_idx in range(4)
        for suffix in COHERE_ENCODER_MIL_LINEAR_SUFFIXES
    }
    resolved = resolve_encoder_op_fp8_scales(cfg, upstream, layer_start=0, layer_end=4, require_complete=True)
    audit = validate_encoder_op_precision_tiers(op_tiers, resolved, precision="q4")
    assert audit["fp8_checked_ops"] == 28
    assert audit["unprofiled_fp8_count"] == 4
    assert audit["unprofiled_fp8_ops"] == ["l0_pw2", "l1_pw2", "l2_pw2", "l3_pw2"]

    # End-to-end verify_cohere_bundle accepts upstream-style fp8_scales missing only pw2 and rejects missing required.
    from safetensors.numpy import save_file

    pipeline_tests = _load_pipeline_test_module()
    b_ok = pipeline_tests._make_synthetic_cohere_bundle(tmp_path / "pw2_unprofiled", precision="q4", buckets=(16,))
    fp8_path = b_ok.parent / "fp8_scales.safetensors"
    up_2l = {k: np.array([v], dtype=np.float32) for k, v in _make_upstream_fp8_scales(2, include_pw2=False).items()}
    save_file(up_2l, str(fp8_path))
    rep = verify_cohere_bundle(b_ok, verify_sha256=False)
    assert rep["passed"] is True
    assert rep["mac_law"]["fp8_checked_ops"] == 14
    assert rep["mac_law"]["unprofiled_fp8_ops"] == ["l0_pw2", "l1_pw2"]

    up_2l.pop("1.feed_forward1.down_proj")
    save_file(up_2l, str(fp8_path))
    with pytest.raises(ValueError, match="missing 1 required profiled encoder op.*l1_ff1_down"):
        verify_cohere_bundle(b_ok, verify_sha256=False)


def test_pw2_gauge_headroom_and_calibrated_pw2_fp8_profiling() -> None:
    """Smooth body pw2 ops (20 <= kurt < 80) stay W4_LUT via 4x PW2_DOWN_GAUGE; high w4_act_err/kurt promotes."""
    exp_test_path = Path(__file__).resolve().parent / "test_cohere_export_gptq.py"
    exp_test_spec = importlib.util.spec_from_file_location("cohere_export_gptq_helpers", exp_test_path)
    assert exp_test_spec is not None and exp_test_spec.loader is not None
    exp_test_mod = importlib.util.module_from_spec(exp_test_spec)
    exp_test_spec.loader.exec_module(exp_test_mod)
    _make_synthetic_cohere_encoder = exp_test_mod._make_synthetic_cohere_encoder

    exporter = _load_cohere_exporter()
    cfg, weights = _make_synthetic_cohere_encoder(enc_hidden=32, enc_layers=5, enc_heads=4, enc_ffn=64, seed=20261219)
    rng = np.random.default_rng(20261219)

    # Layer 1 (body): moderate kurtosis (~40, i.e. >= 20 but < 20 * PW2_DOWN_GAUGE = 80) -> stays W4_LUT!
    w_mod = rng.normal(0.0, 0.02, (32, 32, 1)).astype(np.float32)
    w_mod[0, :4, 0] = np.array([0.21, -0.21, 0.20, -0.20], dtype=np.float32)
    weights["encoder.layers.1.conv.pointwise_conv2.weight"] = w_mod

    # Layer 2 (body): extreme kurtosis (> 200 >= 80) -> stays Q8_CHANNEL!
    w_ext = rng.normal(0.0, 0.02, (32, 32, 1)).astype(np.float32)
    w_ext[0, 0, 0] = 2.5
    weights["encoder.layers.2.conv.pointwise_conv2.weight"] = w_ext

    upstream = _make_upstream_fp8_scales(5, include_pw2=False)
    plan = build_encoder_q4_protection_plan(
        cfg, weights, upstream, precision="q4", layer_start=0, layer_end=5, require_complete_fp8=True
    )
    assert PW2_DOWN_GAUGE == 4.0
    assert "l1_pw2" not in plan, "Smooth body pw2 with kurt < 80 must stay W4_LUT under 4x PW2_DOWN_GAUGE"
    assert plan["l2_pw2"][0] is PrecisionTier.Q8_CHANNEL and "kurt=" in plan["l2_pw2"][1]
    assert plan["l0_pw2"][0] is PrecisionTier.Q8_CHANNEL and "boundary" in plan["l0_pw2"][1]

    # Measured post-W4 relative activation error >= threshold promotes to Q8_CHANNEL (fp8 < 150) or FP16 (fp8 >= 150).
    plan_sens_q8 = build_encoder_q4_protection_plan(
        cfg,
        weights,
        {**upstream, "1.conv.pointwise_conv2": 48.0},
        precision="q4",
        layer_start=0,
        layer_end=5,
        w4_rel_act_errors={"l1_pw2": 0.08},
        w4_rel_act_err_threshold=0.05,
        require_complete_fp8=True,
    )
    assert plan_sens_q8["l1_pw2"][0] is PrecisionTier.Q8_CHANNEL
    assert "w4_act_err=0.0800" in plan_sens_q8["l1_pw2"][1]
    assert "fp8=unprofiled" not in plan_sens_q8["l1_pw2"][1]

    plan_sens_fp16 = build_encoder_q4_protection_plan(
        cfg,
        weights,
        {**upstream, "1.conv.pointwise_conv2": 180.0},
        precision="q4",
        layer_start=0,
        layer_end=5,
        w4_rel_act_errors={"l1_pw2": 0.08},
        w4_rel_act_err_threshold=0.05,
        require_complete_fp8=True,
    )
    assert plan_sens_fp16["l1_pw2"][0] is PrecisionTier.FP16

    # Standalone profile_cohere_pw2_fp8_scales & run_sequential_cohere_gptq_w4 profile all 5 layers cleanly.
    h0 = [rng.normal(0.0, 0.5, size=(16, cfg.enc_hidden)).astype(np.float32) for _ in range(2)]
    pw2_prof = exporter.profile_cohere_pw2_fp8_scales(weights, cfg, h0)
    assert len(pw2_prof["gauged_fp8_scales"]) == 5
    for l_idx in range(5):
        k = f"{l_idx}.conv.pointwise_conv2"
        assert pw2_prof["raw_fp8_scales"][k] == pytest.approx(pw2_prof["gauged_fp8_scales"][k] * 4.0)
        assert 0.0 < pw2_prof["gauged_fp8_scales"][k] < 150.0

    _, _, gptq_rep = exporter.run_sequential_cohere_gptq_w4(
        weights, cfg, initial_hidden_states=h0, q4_plan=plan, fp8_scales=upstream
    )
    assert len(gptq_rep["pw2_fp8_scales"]) == 5
    assert "l1_pw2" in gptq_rep["pw2_w4_rel_act_errors"]
    assert "l2_pw2" not in gptq_rep["pw2_w4_rel_act_errors"]
