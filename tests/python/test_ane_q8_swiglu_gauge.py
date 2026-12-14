"""Unit, MIL IR, and real Apple Neural Engine Q8 hardware regression tests for `SWIGLU_DOWN_GAUGE`."""

from __future__ import annotations

import importlib.util
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from ane_weights.cohere.spec import (
    PW2_DOWN_GAUGE,
    SWIGLU_DOWN_GAUGE,
    CohereConfig,
    cohere_ane_residual_scale,
)


def _load_cohere_exporter():
    script = Path(__file__).resolve().parents[2] / "export" / "cohere_coreml.py"
    spec = importlib.util.spec_from_file_location("cohere_coreml_swiglu_gauge_test", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_tiny_cohere_encoder(
    *,
    enc_hidden: int = 32,
    enc_layers: int = 2,
    enc_heads: int = 4,
    enc_ffn: int = 64,
    conv_kernel: int = 5,
    seed: int = 20261212,
) -> tuple[CohereConfig, dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    cfg = CohereConfig(
        enc_hidden=enc_hidden,
        enc_layers=enc_layers,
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
    weights: dict[str, np.ndarray] = {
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


def test_swiglu_down_gauge_exact_power_of_two_and_math_equivalence() -> None:
    """`SWIGLU_DOWN_GAUGE = 16.0` is an exact power-of-2 FP16 gauge preserving outputs while staying < 4096."""
    assert SWIGLU_DOWN_GAUGE == 16.0
    inv = 1.0 / SWIGLU_DOWN_GAUGE
    assert inv == 0.0625
    assert float(np.float16(inv)) == inv
    assert math.frexp(SWIGLU_DOWN_GAUGE) == (0.5, 5)  # exact 2^4, zero mantissa rounding

    rng = np.random.default_rng(42)
    g = rng.normal(0.0, 6.0, size=(16, 128)).astype(np.float32)
    u = rng.normal(0.0, 6.0, size=(16, 128)).astype(np.float32)
    w = rng.normal(0.0, 0.08, size=(64, 128)).astype(np.float32)
    b = rng.normal(0.0, 0.05, size=(64,)).astype(np.float32)

    silu_g = g / (1.0 + np.exp(-g))
    for ff_res_scale in (1.0, 32.0):  # 2.0B (ff_res_scale=1.0) and Nano (ff_res_scale=32.0)
        # FP32 exact algebraic identity
        y_raw_f32 = (silu_g * u) @ (w * ff_res_scale).T + (b * ff_res_scale)
        mid_g_f32 = silu_g * (u * np.float32(inv))
        y_gauge_f32 = mid_g_f32 @ (w * (ff_res_scale * SWIGLU_DOWN_GAUGE)).T + (b * ff_res_scale)
        assert np.allclose(y_gauge_f32, y_raw_f32, rtol=1e-6, atol=1e-6)

        # FP16 zero-mantissa-rounding equivalence (exponent shift only)
        silu_g_f16 = silu_g.astype(np.float16)
        u_f16 = u.astype(np.float16)
        mid_raw_f16 = (silu_g_f16 * u_f16).astype(np.float32)
        mid_g_f16 = (silu_g_f16 * (u_f16 * np.float16(inv))).astype(np.float32)
        w_raw_f16 = (w * ff_res_scale).astype(np.float16).astype(np.float32)
        w_g_f16 = (w * (ff_res_scale * SWIGLU_DOWN_GAUGE)).astype(np.float16).astype(np.float32)
        b_f16 = (b * ff_res_scale).astype(np.float16).astype(np.float32)
        y_raw_f16 = mid_raw_f16 @ w_raw_f16.T + b_f16
        y_gauge_f16 = mid_g_f16 @ w_g_f16.T + b_f16
        assert np.allclose(y_gauge_f16, y_raw_f16, rtol=1e-3, atol=1e-3)

    # Headroom on ANE's `|x_j| < 4096` cliff AND intermediate FP16 overflow:
    # Scaling `u` BEFORE `silu(g) * u` keeps `|mid| <= 4094` up to `|silu(g)*u| <= 65,504`
    # and keeps `mid` finite in FP16 all the way up to `|silu(g)*u| = 1,048,064`.
    for g_val, u_val in ((64.0, 96.8125), (256.0, 255.875)):  # products 6,196 and 65,504
        mid_f16 = np.float16(g_val) * (np.float16(u_val) * np.float16(inv))
        assert np.isfinite(mid_f16)
        assert float(abs(mid_f16)) <= 4094.0
    # Extreme 102,400 product overflows raw FP16 `silu(g)*u` to Inf, yet stays finite when `u` is pre-scaled!
    with np.errstate(over="ignore"):
        raw_overflow = np.float16(400.0) * np.float16(256.0)
    pre_scaled_ok = np.float16(400.0) * (np.float16(256.0) * np.float16(inv))
    assert np.isinf(raw_overflow)
    assert np.isfinite(pre_scaled_ok) and float(pre_scaled_ok) == 6400.0

    # Verify weight headroom for both 2.0B (`ff_res_scale=1.0`, max|W| ~ 0.84) and Nano (`ff_res_scale=32.0`, ~ 0.35).
    cfg_2b = CohereConfig.cohere_2b()
    cfg_nano = CohereConfig.cohere_nano()
    scale_2b = cfg_2b.ffn_residual_scale * cohere_ane_residual_scale(cfg_2b) * SWIGLU_DOWN_GAUGE
    scale_nano = cfg_nano.ffn_residual_scale * cohere_ane_residual_scale(cfg_nano) * SWIGLU_DOWN_GAUGE
    assert scale_2b == 16.0 and 0.84 * scale_2b < 20.0
    assert scale_nano == 512.0 and 0.35 * scale_nano < 256.0  # >250x headroom below FP16_MAX=65,504


def test_gptq_w4_calibration_threads_swiglu_down_gauge_identically() -> None:
    """`run_sequential_cohere_gptq_w4` quantizes `ff*_down` in the exact `ff_res_scale * SWIGLU_DOWN_GAUGE` gauge."""
    exporter = _load_cohere_exporter()
    cfg, weights = _make_tiny_cohere_encoder(enc_hidden=32, enc_layers=2, enc_heads=4, enc_ffn=64, seed=99)
    rng = np.random.default_rng(99)
    res_scale = cohere_ane_residual_scale(cfg)
    ff_res_scale = cfg.ffn_residual_scale * res_scale
    h0 = (rng.normal(size=(24, 8)) @ rng.normal(size=(8, cfg.enc_hidden)) * res_scale).astype(np.float32)

    override_ops, override_biases, report = exporter.run_sequential_cohere_gptq_w4(
        weights,
        cfg,
        initial_hidden_states=[h0],
        q4_plan={},
        damp_rel=1e-2,
        block_cols=32,
        moment_mode=exporter.GptqMomentMode.CENTERED,
        bias_correction=True,
    )
    assert report["swiglu_down_gauge"] == SWIGLU_DOWN_GAUGE
    for l_idx in range(cfg.enc_layers):
        for ff_tag, ff_key in (("ff1", "feed_forward1"), ("ff2", "feed_forward2")):
            op = f"l{l_idx}_{ff_tag}_down"
            w_orig = weights[f"encoder.layers.{l_idx}.{ff_key}.down_proj.weight"]
            w_expected_gauge = w_orig * (ff_res_scale * SWIGLU_DOWN_GAUGE)
            w_q = override_ops[op].astype(np.float32)
            # Quantized weight must match the `ff_res_scale * 16` gauge norm, NOT unscaled `ff_res_scale`!
            norm_ratio = float(np.linalg.norm(w_q) / np.linalg.norm(w_expected_gauge))
            assert 0.85 <= norm_ratio <= 1.15, f"{op}: norm ratio {norm_ratio:.3f} drifted from K=16 gauge"
            # Bias remains in `ff_res_scale` gauge (not multiplied by 16).
            b_orig = weights[f"encoder.layers.{l_idx}.{ff_key}.down_proj.bias"] * ff_res_scale
            assert op in override_biases
            assert np.all(np.isfinite(override_biases[op]))
            assert float(np.linalg.norm(override_biases[op])) < 4.0 * float(np.linalg.norm(b_orig) + 1.0)


def test_build_stage_mil_program_wires_swiglu_down_gauge_in_ir() -> None:
    """MIL IR pre-scales `u` by `1/16` before `silu(g)*u`, scales `down_proj.weight` by `16`, leaves bias unscaled."""
    if importlib.util.find_spec("coremltools") is None:
        pytest.skip("coremltools optional extra not installed")
    exporter = _load_cohere_exporter()
    cfg, weights = _make_tiny_cohere_encoder(enc_hidden=32, enc_layers=2, enc_heads=4, enc_ffn=64, seed=17)
    res_scale = cohere_ane_residual_scale(cfg)
    ff_res_scale = cfg.ffn_residual_scale * res_scale
    inv_gauge_f16 = np.float16(1.0 / SWIGLU_DOWN_GAUGE)

    mlmodel = exporter.build_stage_mil_program(
        weights,
        cfg,
        layer_start=0,
        layer_end=2,
        t_frames=8,
        include_final_norm=True,
        include_attn_mask=True,
        single_output=True,
    )
    ops_by_name = {op.name: op for op in mlmodel._mil_program.functions["main"].operations if op.name}

    for l_idx in range(2):
        for ff_tag, ff_key in (("ff1", "feed_forward1"), ("ff2", "feed_forward2")):
            u_gauge_op = ops_by_name[f"l{l_idx}_{ff_tag}_u_gauge"]
            mid_op = ops_by_name[f"l{l_idx}_{ff_tag}_mid"]
            down_op = ops_by_name[f"l{l_idx}_{ff_tag}_down"]

            assert u_gauge_op.op_type == "mul"
            assert u_gauge_op.inputs["y"].val == inv_gauge_f16
            assert mid_op.op_type == "mul"
            assert mid_op.inputs["x"].op.op_type == "silu"
            assert mid_op.inputs["y"].op is u_gauge_op
            assert down_op.op_type == "conv"
            assert down_op.inputs["x"].op is mid_op

            expected_w = (
                weights[f"encoder.layers.{l_idx}.{ff_key}.down_proj.weight"] * (ff_res_scale * SWIGLU_DOWN_GAUGE)
            ).astype(np.float16)[:, :, None, None]
            expected_b = (weights[f"encoder.layers.{l_idx}.{ff_key}.down_proj.bias"] * ff_res_scale).astype(np.float16)
            assert np.array_equal(down_op.inputs["weight"].val, expected_w)
            assert np.array_equal(down_op.inputs["bias"].val, expected_b)


def _compile_q8_swiglu_down_block(
    tmp_path: Path,
    stem: str,
    *,
    w_down: np.ndarray,
    b_down: np.ndarray,
    gauge: float,
    t_frames: int = 32,
) -> tuple[Path, dict[str, object]]:
    """Compiles a minimal 1-block Q8 INT8 SwiGLU `down_proj` MIL program with gauge `K` to `.mlmodelc`."""
    import coremltools as ct
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types

    c_out, c_in = w_down.shape
    w_4d = (w_down * gauge).astype(np.float16)[:, :, None, None]
    b_1d = b_down.astype(np.float16)
    inv_gauge = np.float16(1.0 / gauge)

    @mb.program(
        input_specs=[
            mb.TensorSpec(shape=(1, c_in, 1, t_frames), dtype=types.fp16),
            mb.TensorSpec(shape=(1, c_in, 1, t_frames), dtype=types.fp16),
        ],
        opset_version=ct.target.iOS18,
    )
    def prog(g, u):
        u_scaled = mb.mul(x=u, y=inv_gauge, name="u_gauge") if gauge != 1.0 else u
        mid = mb.mul(x=mb.silu(x=g), y=u_scaled, name="mid")
        return mb.conv(x=mid, weight=w_4d, bias=b_1d, name="down_proj")

    fp16_model = ct.convert(
        prog,
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.iOS18,
        skip_model_load=True,
    )
    q8_cfg = ct.optimize.coreml.OptimizationConfig(
        global_config=ct.optimize.coreml.OpLinearQuantizerConfig(
            mode="linear_symmetric",
            dtype="int8",
            granularity="per_channel",
            weight_threshold=2048,
        )
    )
    q8_model = ct.optimize.coreml.linear_quantize_weights(fp16_model, config=q8_cfg)
    pkg = tmp_path / f"{stem}.mlpackage"
    q8_model.save(str(pkg))
    subprocess.run(
        ["xcrun", "coremlcompiler", "compile", str(pkg), str(tmp_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    mlmodelc = tmp_path / f"{stem}.mlmodelc"
    exporter = _load_cohere_exporter()
    plan_stats = exporter.inspect_compute_plan(mlmodelc)
    return mlmodelc, plan_stats


def test_ane_q8_swiglu_down_proj_hardware_overflow_and_gauge_fix(tmp_path: Path) -> None:
    """Real ANE (`CPU_AND_NE`) hardware proof: K=1.0 hits `|x_j| >= 4096` -> Inf; K=16.0 gives 0 Inf up to 65,000."""
    if importlib.util.find_spec("coremltools") is None:
        pytest.skip("coremltools optional extra not installed")
    if shutil.which("xcrun") is None:
        pytest.skip("xcrun coremlcompiler unavailable")
    import coremltools as ct

    rng = np.random.default_rng(20261212)
    # Use Cohere 2.0B's exact `ff*_down` production geometry (`in=3840, out=1280, T=112`) so CoreML's cost planner
    # dispatches 100% of ops onto ANE silicon (smaller single-op T=32 graphs stay on CPU below the ANE dispatch floor).
    c_in, c_out, t_frames = 3840, 1280, 112
    # Construct weights with row peaks ~ 0.08 (s_c ~ 6.3e-4) and non-zero column-0 entries (~ 0.002 -> q[i,0] ~ +-3),
    # so even at `silu(g)*u = 65,000` the true dot product (~130) and post-gauge `q * mid` (~12,188) stay far below
    # ANE's +-32,768 MAC limit — isolating the `|x_j| >= 4096` (`2^12`) 16x input pre-scale cliff cleanly!
    w_down = rng.normal(0.0, 0.015, size=(c_out, c_in)).astype(np.float32)
    w_down[:, 0] = np.where(np.arange(c_out) % 2 == 0, 0.002, -0.002).astype(np.float32)
    b_down = rng.normal(0.0, 0.05, size=(c_out,)).astype(np.float32)

    mlmodelc_raw, plan_raw = _compile_q8_swiglu_down_block(
        tmp_path, "swiglu_k1", w_down=w_down, b_down=b_down, gauge=1.0, t_frames=t_frames
    )
    mlmodelc_fix, plan_fix = _compile_q8_swiglu_down_block(
        tmp_path, "swiglu_k16", w_down=w_down, b_down=b_down, gauge=SWIGLU_DOWN_GAUGE, t_frames=t_frames
    )
    # Prove both compiled blocks actually execute on ANE silicon (0 CPU, 0 GPU fallback).
    for label, plan in (("K=1.0", plan_raw), ("K=16.0", plan_fix)):
        assert int(plan["ane_ops"]) > 0, f"{label}: expected ANE ops, got {plan}"
        assert int(plan["cpu_ops"]) == 0 and int(plan["gpu_ops"]) == 0, f"{label}: fell back off ANE: {plan}"

    raw_ane = ct.models.CompiledMLModel(str(mlmodelc_raw), compute_units=ct.ComputeUnit.CPU_AND_NE)
    fix_ane = ct.models.CompiledMLModel(str(mlmodelc_fix), compute_units=ct.ComputeUnit.CPU_AND_NE)
    fix_cpu = ct.models.CompiledMLModel(str(mlmodelc_fix), compute_units=ct.ComputeUnit.CPU_ONLY)

    def make_inputs(g_spike: float, u_spike: float) -> tuple[np.ndarray, np.ndarray]:
        g = rng.uniform(-1.0, 1.0, size=(1, c_in, 1, t_frames)).astype(np.float16)
        u = rng.uniform(-1.0, 1.0, size=(1, c_in, 1, t_frames)).astype(np.float16)
        g[0, 0, 0, 0] = np.float16(g_spike)
        u[0, 0, 0, 0] = np.float16(u_spike)
        return g, u

    # 1. Cohere 2.0B realistic spike (`silu(64) * 96.8125 = 6,196.0 > 4096`):
    #    WITHOUT gauge (K=1.0), ANE INT8 16x input pre-scale poisons every output channel with q[i,0] != 0 to Inf!
    g_6k, u_6k = make_inputs(64.0, 96.8125)
    y_raw_6k = next(iter(raw_ane.predict({"g": g_6k, "u": u_6k}).values()))
    n_inf_raw_6k = int(np.sum(np.isinf(y_raw_6k)))
    assert n_inf_raw_6k == c_out, (
        f"Expected ANE Q8 |x_j| >= 4096 cliff to poison all {c_out} channels on spike frame without gauge at x=6196, "
        f"got {n_inf_raw_6k}"
    )

    #    WITH SWIGLU_DOWN_GAUGE=16.0, ANE produces 0 Inf, 0 NaN and matches CPU_ONLY tightly!
    y_fix_ane_6k = next(iter(fix_ane.predict({"g": g_6k, "u": u_6k}).values())).astype(np.float32)
    y_fix_cpu_6k = next(iter(fix_cpu.predict({"g": g_6k, "u": u_6k}).values())).astype(np.float32)
    assert int(np.sum(np.isinf(y_fix_ane_6k))) == 0
    assert int(np.sum(np.isnan(y_fix_ane_6k))) == 0
    cos_6k = float(
        np.dot(y_fix_ane_6k.ravel(), y_fix_cpu_6k.ravel())
        / (np.linalg.norm(y_fix_ane_6k) * np.linalg.norm(y_fix_cpu_6k))
    )
    rel_l2_6k = float(np.linalg.norm(y_fix_ane_6k - y_fix_cpu_6k) / np.linalg.norm(y_fix_cpu_6k))
    assert cos_6k > 0.9999 and rel_l2_6k < 0.015
    assert float(np.quantile(np.abs(y_fix_ane_6k - y_fix_cpu_6k), 0.99)) < 0.02

    # 2. Near-FP16_MAX spike (`silu(250) * 260 = 65,000.0`, `mid = 4,062.5 < 4096`):
    #    WITHOUT gauge (K=1.0), overflows all channels; WITH SWIGLU_DOWN_GAUGE=16.0, 0 Inf, 0 NaN & cos > 0.99999!
    g_65k, u_65k = make_inputs(250.0, 260.0)
    y_raw_65k = next(iter(raw_ane.predict({"g": g_65k, "u": u_65k}).values()))
    assert int(np.sum(np.isinf(y_raw_65k))) == c_out
    y_fix_ane_65k = next(iter(fix_ane.predict({"g": g_65k, "u": u_65k}).values())).astype(np.float32)
    y_fix_cpu_65k = next(iter(fix_cpu.predict({"g": g_65k, "u": u_65k}).values())).astype(np.float32)
    assert int(np.sum(np.isinf(y_fix_ane_65k))) == 0
    assert int(np.sum(np.isnan(y_fix_ane_65k))) == 0
    cos_65k = float(
        np.dot(y_fix_ane_65k.ravel(), y_fix_cpu_65k.ravel())
        / (np.linalg.norm(y_fix_ane_65k) * np.linalg.norm(y_fix_cpu_65k))
    )
    rel_l2_65k = float(np.linalg.norm(y_fix_ane_65k - y_fix_cpu_65k) / np.linalg.norm(y_fix_cpu_65k))
    assert cos_65k > 0.99999 and rel_l2_65k < 0.005
    assert float(np.quantile(np.abs(y_fix_ane_65k - y_fix_cpu_65k), 0.99)) < 0.02
def test_pw2_down_gauge_exact_power_of_two_q8_code_invariance_and_headroom() -> None:
    """PW2_DOWN_GAUGE = 4.0 is an exact power-of-2 FP16 gauge preserving INT8 q codes and FP16 outputs."""
    assert PW2_DOWN_GAUGE == 4.0
    inv = 1.0 / PW2_DOWN_GAUGE
    assert inv == 0.25
    assert float(np.float16(inv)) == inv
    assert math.frexp(PW2_DOWN_GAUGE) == (0.5, 3)

    rng = np.random.default_rng(20261214)
    dw = rng.normal(0.0, 12.0, size=(24, 128)).astype(np.float32)
    w = rng.normal(0.0, 0.05, size=(64, 128)).astype(np.float32)
    b = rng.normal(0.0, 0.03, size=(64,)).astype(np.float32)
    z = dw / (1.0 + np.exp(-dw))

    for conv_res_scale in (2.0, 64.0):
        y_raw_f32 = z @ (w * conv_res_scale).T + (b * conv_res_scale)
        y_gauge_f32 = (z * np.float32(inv)) @ (w * (conv_res_scale * PW2_DOWN_GAUGE)).T + (b * conv_res_scale)
        assert np.allclose(y_gauge_f32, y_raw_f32, rtol=1e-6, atol=1e-6)

        # 1. Exact 0-ULP exponent shift & bit-identical INT8 codes on all normal FP16 tensors (|x| >= 2^-12).
        w_norm_f16 = np.where(
            np.abs(w * conv_res_scale) < 2.0**-12, np.float32(2.0**-11), w * conv_res_scale
        ).astype(np.float16)
        w_norm_g_f16 = (w_norm_f16 * np.float16(PW2_DOWN_GAUGE)).astype(np.float16)
        assert np.array_equal(w_norm_g_f16.astype(np.float32), w_norm_f16.astype(np.float32) * PW2_DOWN_GAUGE)
        peaks_raw = np.max(np.abs(w_norm_f16.astype(np.float32)), axis=1)
        peaks_g = np.max(np.abs(w_norm_g_f16.astype(np.float32)), axis=1)
        assert np.array_equal(peaks_g, peaks_raw * PW2_DOWN_GAUGE)
        q_raw = np.clip(
            np.rint(w_norm_f16.astype(np.float32) * (127.0 / peaks_raw[:, None])), -127, 127
        ).astype(np.int8)
        q_g = np.clip(
            np.rint(w_norm_g_f16.astype(np.float32) * (127.0 / peaks_g[:, None])), -127, 127
        ).astype(np.int8)
        assert np.array_equal(q_g, q_raw)

        # 2. Direct FP32 -> FP16 export equivalence (lifts tiny subnormal weights by 2 exponent bits).
        z_f16 = z.astype(np.float16)
        z_g_f16 = (z_f16 * np.float16(inv)).astype(np.float32)
        w_raw_f16 = (w * conv_res_scale).astype(np.float16).astype(np.float32)
        w_g_f16 = (w * (conv_res_scale * PW2_DOWN_GAUGE)).astype(np.float16).astype(np.float32)
        b_f16 = (b * conv_res_scale).astype(np.float16).astype(np.float32)
        assert np.allclose(
            z_g_f16 @ w_g_f16.T + b_f16, z_f16.astype(np.float32) @ w_raw_f16.T + b_f16, rtol=1e-3, atol=1e-3
        )

    cfg_2b = CohereConfig.cohere_2b()
    cfg_nano = CohereConfig.cohere_nano()
    assert 0.27 * cohere_ane_residual_scale(cfg_2b) * PW2_DOWN_GAUGE < 4.0
    assert 0.18 * cohere_ane_residual_scale(cfg_nano) * PW2_DOWN_GAUGE < 64.0


def test_gptq_w4_calibration_threads_pw2_down_gauge_identically() -> None:
    """run_sequential_cohere_gptq_w4 quantizes l*_pw2 in conv_res_scale * PW2_DOWN_GAUGE while bias stays unscaled."""
    exporter = _load_cohere_exporter()
    cfg, weights = _make_tiny_cohere_encoder(enc_hidden=32, enc_layers=2, enc_heads=4, enc_ffn=64, seed=123)
    rng = np.random.default_rng(123)
    conv_res_scale = cohere_ane_residual_scale(cfg)
    h0 = (rng.normal(size=(24, 8)) @ rng.normal(size=(8, cfg.enc_hidden)) * conv_res_scale).astype(np.float32)

    override_ops, override_biases, report = exporter.run_sequential_cohere_gptq_w4(
        weights,
        cfg,
        initial_hidden_states=[h0],
        q4_plan={},
        damp_rel=1e-2,
        block_cols=32,
        moment_mode=exporter.GptqMomentMode.CENTERED,
        bias_correction=True,
    )
    assert report["pw2_down_gauge"] == PW2_DOWN_GAUGE
    for l_idx in range(cfg.enc_layers):
        op = f"l{l_idx}_pw2"
        w_orig = weights[f"encoder.layers.{l_idx}.conv.pointwise_conv2.weight"].reshape(cfg.enc_hidden, cfg.enc_hidden)
        w_expected_gauge = w_orig * (conv_res_scale * PW2_DOWN_GAUGE)
        w_q = override_ops[op].astype(np.float32)
        norm_ratio = float(np.linalg.norm(w_q) / np.linalg.norm(w_expected_gauge))
        assert 0.85 <= norm_ratio <= 1.15, f"{op}: norm ratio {norm_ratio:.3f} drifted from K=4 gauge"
        b_orig = weights[f"encoder.layers.{l_idx}.conv.pointwise_conv2.bias"] * conv_res_scale
        assert op in override_biases
        assert np.all(np.isfinite(override_biases[op]))
        assert float(np.linalg.norm(override_biases[op])) < 4.0 * float(np.linalg.norm(b_orig) + 1.0)


def test_build_stage_mil_program_wires_pw2_down_gauge_in_ir() -> None:
    """MIL IR wires dw -> silu -> mul(1/4) -> pw2, scales pw2.weight by 4, and leaves pw2.bias unscaled."""
    if importlib.util.find_spec("coremltools") is None:
        pytest.skip("coremltools optional extra not installed")
    exporter = _load_cohere_exporter()
    cfg, weights = _make_tiny_cohere_encoder(enc_hidden=32, enc_layers=2, enc_heads=4, enc_ffn=64, seed=23)
    conv_res_scale = cohere_ane_residual_scale(cfg)
    inv_pw2_f16 = np.float16(1.0 / PW2_DOWN_GAUGE)

    mlmodel = exporter.build_stage_mil_program(
        weights,
        cfg,
        layer_start=0,
        layer_end=2,
        t_frames=8,
        include_final_norm=True,
        include_attn_mask=True,
        single_output=True,
    )
    ops_by_name = {op.name: op for op in mlmodel._mil_program.functions["main"].operations if op.name}

    for l_idx in range(2):
        dw_op = ops_by_name[f"l{l_idx}_dw"]
        silu_op = ops_by_name[f"l{l_idx}_pw2_silu"]
        gauge_op = ops_by_name[f"l{l_idx}_pw2_gauge"]
        pw2_op = ops_by_name[f"l{l_idx}_pw2"]

        assert silu_op.op_type == "silu"
        assert silu_op.inputs["x"].op is dw_op
        assert gauge_op.op_type == "mul"
        assert gauge_op.inputs["x"].op is silu_op
        assert gauge_op.inputs["y"].val == inv_pw2_f16
        assert pw2_op.op_type == "conv"
        assert pw2_op.inputs["x"].op is gauge_op

        expected_w = (
            weights[f"encoder.layers.{l_idx}.conv.pointwise_conv2.weight"].reshape(cfg.enc_hidden, cfg.enc_hidden)
            * (conv_res_scale * PW2_DOWN_GAUGE)
        ).astype(np.float16)[:, :, None, None]
        expected_b = (weights[f"encoder.layers.{l_idx}.conv.pointwise_conv2.bias"] * conv_res_scale).astype(np.float16)
        assert np.array_equal(pw2_op.inputs["weight"].val, expected_w)
        assert np.array_equal(pw2_op.inputs["bias"].val, expected_b)


def _compile_q8_conformer_pw2_block(
    tmp_path: Path,
    stem: str,
    *,
    dw_w: np.ndarray,
    dw_b: np.ndarray,
    w_pw2: np.ndarray,
    b_pw2: np.ndarray,
    gauge: float,
    t_frames: int = 112,
) -> tuple[Path, dict[str, object]]:
    """Compiles a 1-block Conformer dw -> silu -> [mul(1/K)] -> Q8 pw2 MIL program to .mlmodelc."""
    import coremltools as ct
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types

    c_dim = w_pw2.shape[0]
    pad = dw_w.shape[-1] // 2
    w_4d = (w_pw2 * gauge).astype(np.float16)[:, :, None, None]
    b_1d = b_pw2.astype(np.float16)
    inv_gauge = np.float16(1.0 / gauge)

    @mb.program(
        input_specs=[mb.TensorSpec(shape=(1, c_dim, 1, t_frames), dtype=types.fp16)],
        opset_version=ct.target.iOS18,
    )
    def prog(glu):
        dw = mb.conv(
            x=glu,
            weight=dw_w,
            bias=dw_b,
            pad_type="custom",
            pad=[0, 0, pad, pad],
            groups=c_dim,
            name="l0_dw",
        )
        s = mb.silu(x=dw, name="l0_pw2_silu")
        s_in = mb.mul(x=s, y=inv_gauge, name="l0_pw2_gauge") if gauge != 1.0 else s
        return mb.conv(x=s_in, weight=w_4d, bias=b_1d, name="l0_pw2")

    fp16_model = ct.convert(
        prog,
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.iOS18,
        skip_model_load=True,
    )
    q8_cfg = ct.optimize.coreml.OptimizationConfig(
        global_config=None,
        op_name_configs={
            "l0_pw2": ct.optimize.coreml.OpLinearQuantizerConfig(
                mode="linear_symmetric",
                dtype="int8",
                granularity="per_channel",
                weight_threshold=2048,
            )
        },
    )
    q8_model = ct.optimize.coreml.linear_quantize_weights(fp16_model, config=q8_cfg)
    pkg = tmp_path / f"{stem}.mlpackage"
    q8_model.save(str(pkg))
    subprocess.run(
        ["xcrun", "coremlcompiler", "compile", str(pkg), str(tmp_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    mlmodelc = tmp_path / f"{stem}.mlmodelc"
    exporter = _load_cohere_exporter()
    plan_stats = exporter.inspect_compute_plan(mlmodelc)
    return mlmodelc, plan_stats


def test_ane_q8_pw2_hardware_dual_cliff_overflow_and_gauge_fix(tmp_path: Path) -> None:
    """Real ANE (CPU_AND_NE) hardware proof for PW2_DOWN_GAUGE = 4.0 across both ANE Q8 cliffs."""
    if importlib.util.find_spec("coremltools") is None:
        pytest.skip("coremltools optional extra not installed")
    if shutil.which("xcrun") is None:
        pytest.skip("xcrun coremlcompiler unavailable")
    import coremltools as ct

    rng = np.random.default_rng(20261214)
    c_dim, t_frames = 1280, 112
    dw_w = np.zeros((c_dim, 1, 1, 9), dtype=np.float16)
    dw_w[:, 0, 0, 4] = np.float16(1.0)
    dw_b = np.zeros((c_dim,), dtype=np.float16)

    w_pw2 = rng.normal(0.0, 0.015, size=(c_dim, c_dim)).astype(np.float32)
    w_pw2[:64, :] = rng.uniform(0.012, 0.020, size=(64, c_dim)).astype(np.float32)
    w_pw2[64:, 0] = np.where(np.arange(c_dim - 64) % 2 == 0, 0.003, -0.003).astype(np.float32)
    b_pw2 = rng.normal(0.0, 0.02, size=(c_dim,)).astype(np.float32)

    mlmodelc_k1, plan_k1 = _compile_q8_conformer_pw2_block(
        tmp_path, "pw2_k1", dw_w=dw_w, dw_b=dw_b, w_pw2=w_pw2, b_pw2=b_pw2, gauge=1.0, t_frames=t_frames
    )
    mlmodelc_k4, plan_k4 = _compile_q8_conformer_pw2_block(
        tmp_path, "pw2_k4", dw_w=dw_w, dw_b=dw_b, w_pw2=w_pw2, b_pw2=b_pw2, gauge=PW2_DOWN_GAUGE, t_frames=t_frames
    )
    for label, plan in (("K=1.0", plan_k1), ("K=4.0", plan_k4)):
        assert int(plan["ane_ops"]) > 0, f"{label}: expected ANE ops, got {plan}"
        assert int(plan["cpu_ops"]) == 0 and int(plan["gpu_ops"]) == 0, f"{label}: fell back off ANE: {plan}"

    ane_k1 = ct.models.CompiledMLModel(str(mlmodelc_k1), compute_units=ct.ComputeUnit.CPU_AND_NE)
    ane_k4 = ct.models.CompiledMLModel(str(mlmodelc_k4), compute_units=ct.ComputeUnit.CPU_AND_NE)
    cpu_k4 = ct.models.CompiledMLModel(str(mlmodelc_k4), compute_units=ct.ComputeUnit.CPU_ONLY)

    # Cliff 1: Single-element |z_0| = 6,144 (> 4,096 input pre-scale cliff, < 16,384 post-gauge ceiling).
    x_single = rng.uniform(-0.5, 0.5, size=(1, c_dim, 1, t_frames)).astype(np.float16)
    x_single[0, 0, 0, 0] = np.float16(6144.0)
    y_k1_single = next(iter(ane_k1.predict({"glu": x_single}).values()))
    assert int(np.sum(np.isinf(y_k1_single))) == c_dim
    y_k4_single = next(iter(ane_k4.predict({"glu": x_single}).values())).astype(np.float32)
    y_cpu_single = next(iter(cpu_k4.predict({"glu": x_single}).values())).astype(np.float32)
    assert int(np.sum(np.isinf(y_k4_single))) == 0 and int(np.sum(np.isnan(y_k4_single))) == 0
    cos_single = float(
        np.dot(y_k4_single.ravel(), y_cpu_single.ravel())
        / (np.linalg.norm(y_k4_single) * np.linalg.norm(y_cpu_single))
    )
    assert cos_single > 0.9999

    # Cliff 2: Coherent multi-channel z_j = 24.0 << 4,096 (running INT8 MAC sum = 3,901,440 > 2,096,128).
    x_mac = rng.uniform(-0.5, 0.5, size=(1, c_dim, 1, t_frames)).astype(np.float16)
    x_mac[0, :, 0, 0] = np.float16(24.0)
    y_k1_mac = next(iter(ane_k1.predict({"glu": x_mac}).values()))
    assert int(np.sum(np.isinf(y_k1_mac))) >= 64
    y_k4_mac = next(iter(ane_k4.predict({"glu": x_mac}).values())).astype(np.float32)
    y_cpu_mac = next(iter(cpu_k4.predict({"glu": x_mac}).values())).astype(np.float32)
    assert int(np.sum(np.isinf(y_k4_mac))) == 0 and int(np.sum(np.isnan(y_k4_mac))) == 0
    cos_mac = float(
        np.dot(y_k4_mac.ravel(), y_cpu_mac.ravel()) / (np.linalg.norm(y_k4_mac) * np.linalg.norm(y_cpu_mac))
    )
    rel_l2_mac = float(np.linalg.norm(y_k4_mac - y_cpu_mac) / np.linalg.norm(y_cpu_mac))
    assert cos_mac > 0.9999 and rel_l2_mac < 0.015
