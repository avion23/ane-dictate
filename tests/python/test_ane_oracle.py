"""Tests for M2 ANE fixed-point oracle, Q8 planning, and core weight-space utilities."""

from __future__ import annotations

import math
import warnings
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from ane_weights import (
    ANE_M2_ACC_LIMIT,
    BLANK_ID,
    D_MODEL,
    FP16_MIN_NORMAL,
    FP16_MIN_SUBNORMAL,
    KERNEL,
    RATE,
    VOCAB,
    Arch,
    Command,
    MagMode,
    PatchManifest,
    TensorDiff,
    TransformStepReport,
    VerificationReport,
    __version__,
    ane_oracle,
    audit_ane,
)
from ane_weights.ane_oracle import (
    _audit_dw_conv_m2,
    _audit_layer_norm_m2,
    _audit_linear_op,
    _m2_fp16_exp_and_zero,
    _m2_round_ticks_np,
    accurate_sigmoid_np,
    accurate_silu_np,
    m2_ane_dot_exact,
    m2_audit_matmul_candidates,
    parakeet_ane_q8_plan,
    round_f64_to_f16_ties_away,
)
from ane_weights.audio import (
    _slaney_edges_hz,
    build_acoustic_trigger_bank,
    compute_mel,
    embed_in_cold_window,
    read_wav_f32,
    slaney_filterbank,
    write_wav_f32,
)
from ane_weights.geometry import (
    ane_q8_quantize_rows,
    cosine_sim,
    effective_rank,
    pre_ln_analytical_bound,
    quantize_group64_mlx_affine_int8,
    quantize_group64_sym_int8,
    quantize_row_sym_int8,
    spectral_stats,
    weight_precision_stats,
)
from ane_weights.parakeet_ref import relative_positions_mlx
from ane_weights.safetensors_io import (
    detect_arch,
    detokenize_words,
    find_filler_tokens,
    join_words,
    link_companion_files,
    load_safetensors_numpy,
    load_vocab,
    read_safetensors_header,
    resolve_safetensors_path,
    save_safetensors_numpy,
    sha256_file,
    token_label,
)


def test_m2_preserves_small_terms_after_large_cancellation() -> None:
    """Rule 1: [B, -B, 1.0] * 16 at B=4096 accumulates exactly to 16.0 on M2 (unlike M1's 4.0)."""
    x = np.array([4096.0, -4096.0, 1.0] * 16, dtype=np.float16)
    w = np.ones_like(x, dtype=np.float16)
    res = m2_ane_dot_exact(x, w)
    assert float(res["out"]) == 16.0
    assert res["max_abs_running_sum"] == 4111.0
    assert res["max_abs_final_sum"] == 16.0
    assert res["sticky_inf_count"] == 0
    assert res["nonfinite_input_count"] == 0


def test_m2_ties_away_from_zero_fp16_and_ticks_rounding() -> None:
    """Rule 2: Ties-away-from-zero FP16 output rounding (2048 + 1 -> 2050) and 2^-16 tick rounding."""
    # 2048.0 + 1.0 = 2049.0 sits halfway between FP16 2048 (even) and 2050 (odd).
    x_pos = np.array([2048.0, 1.0], dtype=np.float16)
    w_ones = np.array([1.0, 1.0], dtype=np.float16)
    res_pos = m2_ane_dot_exact(x_pos, w_ones)
    assert float(res_pos["out"]) == 2050.0

    res_neg = m2_ane_dot_exact(-x_pos, w_ones)
    assert float(res_neg["out"]) == -2050.0

    # Verify tick rounding at exact half-LSB (2^-17 = 0.5 * 2^-16) ties away from zero.
    half_tick = 2.0**-17
    ticks = _m2_round_ticks_np(np.array([half_tick, -half_tick, 0.0, 1.5 * 2.0**-16]))
    assert ticks.tolist() == [1, -1, 0, 2]

    # Exhaustively verify all 31,744 finite non-negative IEEE FP16 tie midpoints with zero warnings.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        bits = np.arange(0, 0x7C00, dtype=np.uint16)
        vals_f16 = bits.view(np.float16)
        vals_f64 = vals_f16.astype(np.float64)
        next_f64 = np.append(vals_f64[1:], 65536.0)
        mids = 0.5 * (vals_f64 + next_f64)
        expected_up = np.append(vals_f16[1:], np.float16(np.inf))
        assert np.array_equal(round_f64_to_f16_ties_away(mids), expected_up)
        assert np.array_equal(round_f64_to_f16_ties_away(-mids), -expected_up)
        assert np.isnan(round_f64_to_f16_ties_away(np.array([np.nan]))[0])
        assert not caught


def test_m2_sticky_32768_accumulator_cliff() -> None:
    """Rule 3: Running sum hitting |sum| >= 32,768 sticks permanently at +-inf regardless of later cancellation."""
    w = np.array([1.0, 1.0, 1.0], dtype=np.float16)

    pos = m2_ane_dot_exact(np.array([20000.0, 20000.0, -30000.0], dtype=np.float16), w)
    assert np.isposinf(pos["out"])
    assert pos["sticky_inf_count"] == 1
    assert pos["max_abs_running_sum"] == 40000.0
    assert pos["max_abs_final_sum"] == 10000.0

    neg = m2_ane_dot_exact(np.array([-20000.0, -20000.0, 30000.0], dtype=np.float16), w)
    assert np.isneginf(neg["out"])
    assert neg["sticky_inf_count"] == 1
    assert neg["max_abs_running_sum"] == 40000.0

    # Exact boundary |sum| == 32768.0 triggers cliff, while 32767.0 (< 32768.0) remains finite.
    at_limit = m2_ane_dot_exact(np.array([32768.0, -32768.0], dtype=np.float16), np.array([1.0, 1.0], dtype=np.float16))
    assert np.isposinf(at_limit["out"])
    below_limit = m2_ane_dot_exact(
        np.array([32752.0, 15.0, -15.0], dtype=np.float16),
        np.array([1.0, 1.0, 1.0], dtype=np.float16),
    )
    assert float(below_limit["out"]) == 32752.0
    assert below_limit["max_abs_running_sum"] == 32767.0
    assert below_limit["sticky_inf_count"] == 0

    # Bias >= 32768 also triggers sticky cliff before channel 0.
    bias_cliff = m2_ane_dot_exact(
        np.array([-32768.0], dtype=np.float16),
        np.array([1.0], dtype=np.float16),
        bias_f16=np.array(ANE_M2_ACC_LIMIT, dtype=np.float16),
    )
    assert np.isposinf(bias_cliff["out"])
    assert bias_cliff["sticky_inf_count"] == 1


def test_m2_product_drop_vs_kept_denormal_exponent_override() -> None:
    """Rule 4: Drop product when Ea + Eb < -16, while denormal inputs use Ea = -14 so Ea + Eb >= -16 is kept."""
    # Normal minimum 2^-14 (Ea = -14) * 1.75 * 2^-3 (Eb = -3): Ea + Eb = -17 < -16.
    # True product is 0.875 * 2^-16 (would round to 2^-16 without drop rule), but M2 drops it to 0.
    a_norm = np.array([FP16_MIN_NORMAL], dtype=np.float16)
    b_drop = np.array([1.75 * (2.0**-3)], dtype=np.float16)
    ea, _, _ = _m2_fp16_exp_and_zero(a_norm)
    eb, _, _ = _m2_fp16_exp_and_zero(b_drop)
    assert int(ea[0]) == -14 and int(eb[0]) == -3
    res_drop = m2_ane_dot_exact(a_norm, b_drop)
    assert float(res_drop["out"]) == 0.0

    # Denormal 2^-15 counts as Ea = -14 (NOT -15). Paired with 2^-2 (Eb = -2), Ea + Eb = -16 >= -16.
    # Product is 2^-17 (0.5 ticks), kept and rounded ties-away-from-zero to 2^-16.
    a_denorm = np.array([2.0**-15], dtype=np.float16)
    b_keep = np.array([2.0**-2], dtype=np.float16)
    ed, zd, fd = _m2_fp16_exp_and_zero(a_denorm)
    ek, _, _ = _m2_fp16_exp_and_zero(b_keep)
    assert int(ed[0]) == -14 and not zd[0] and fd[0]
    assert int(ed[0]) + int(ek[0]) == -16
    res_keep = m2_ane_dot_exact(a_denorm, b_keep)
    assert float(res_keep["out"]) == pytest.approx(2.0**-16, rel=0.0, abs=0.0)

    # Smallest FP16 subnormal 2^-24 (Ea = -14) * 256.0 (Eb = 8): Ea + Eb = -6 >= -16 -> 2^-16 kept.
    res_tiny = m2_ane_dot_exact(
        np.array([FP16_MIN_SUBNORMAL], dtype=np.float16),
        np.array([256.0], dtype=np.float16),
    )
    assert float(res_tiny["out"]) == pytest.approx(2.0**-16, rel=0.0, abs=0.0)


def test_m2_q8_prescale_cliff_vs_fp16_and_force_fp16() -> None:
    """Rule 5: Q8 q*x hits sticky +inf before *s at K=1024, s=0.01, x=100 while FP16 dot equals 0.0."""
    # Construct [1, 1024] weight row with peak=1.27 (s = 1.27 / 127 = 0.01) and net zero dot with x=100.
    w_row = np.empty((1, D_MODEL), dtype=np.float32)
    w_row[0, 0] = 1.27
    w_row[0, 1] = -1.27
    w_row[0, 2:513] = 0.50
    w_row[0, 513:1024] = -0.50
    x_mat = np.full((1, D_MODEL), 100.0, dtype=np.float16)

    plan = parakeet_ane_q8_plan(w_row, mul_scale=1.0, force_fp16=False)
    assert plan["quantized"] is True
    assert plan["promoted_to_fp16"] is False
    assert float(plan["scales"][0]) == pytest.approx(0.01, rel=1e-3)

    # Exact dot check: Q8 q*x hits sticky +inf (511 * 50 * 100 = 2,555,000 >= 32,768), FP16 gives 0.0.
    q8_dot = m2_ane_dot_exact(x_mat[0], plan["q_fp16"][0])
    fp16_dot = m2_ane_dot_exact(x_mat[0], plan["w_fp16"][0])
    assert np.isposinf(q8_dot["out"])
    assert q8_dot["sticky_inf_count"] == 1
    assert float(fp16_dot["out"]) == 0.0
    assert fp16_dot["sticky_inf_count"] == 0
    assert fp16_dot["max_abs_running_sum"] == pytest.approx(25550.0, rel=1e-2)

    # Matmul candidate auditor catches the same Q8 cliff vs clean FP16.
    audit = _audit_linear_op(x_mat, plan)
    assert audit["q8_prescale"]["sticky_inf_count"] == 1
    assert audit["fp16"]["sticky_inf_count"] == 0

    # Landed M2 fix: force_fp16=True (used for L0.att_out and L0..L2.pw2) avoids Q8 pre-scale entirely.
    forced_plan = parakeet_ane_q8_plan(w_row, mul_scale=1.0, force_fp16=True)
    assert forced_plan["quantized"] is False
    assert forced_plan["forced_fp16"] is True
    assert "q_fp16" not in forced_plan
    forced_audit = _audit_linear_op(x_mat, forced_plan)
    assert forced_audit["q8_prescale"]["sticky_inf_count"] == 0
    assert forced_audit["q8_forced_fp16"] is True

    # Outlier row (> 4% row rel-L2) auto-promotes to FP16: scale=10/127~0.0787, so 0.038 quantizes to 0 (~12% rel-L2).
    outlier = np.zeros((1, D_MODEL), dtype=np.float32)
    outlier[0, 0] = 10.0
    outlier[0, 1:] = 0.038
    promoted = parakeet_ane_q8_plan(outlier, mul_scale=1.0)
    assert promoted["promoted_to_fp16"] is True
    assert promoted["quantized"] is False


def test_oracle_auxiliary_audits_and_mil_activations() -> None:
    """Verifies LayerNorm audit, DW conv audit, matmul auditor, and MIL accurate_sigmoid/silu."""
    x = np.full((2, 16), 64.0, dtype=np.float16)  # sum(x^2) = 16 * 4096 = 65536 >= 32768
    ln = _audit_layer_norm_m2(x)
    assert ln["raw_sum_x2_sticky_inf_frames"] == 2
    assert ln["peak_norm_sum_x2_sticky_inf_frames"] == 0
    assert ln["total_frames"] == 2
    assert ln["min_var"] == 0.0  # constant frames
    # min_var is the smallest centered variance over frames; a non-finite frame is skipped, not propagated.
    frames = np.stack([np.tile([1.0, -1.0], 8), np.tile([3.0, 1.0], 8), np.full(16, np.inf)]).astype(np.float16)
    with np.errstate(invalid="ignore", over="ignore"):
        assert _audit_layer_norm_m2(frames)["min_var"] == 1.0
        assert _audit_layer_norm_m2(frames[2:])["min_var"] == math.inf

    g = np.ones((10, 8), dtype=np.float16)
    dw_w = np.ones((8, KERNEL, 1), dtype=np.float16)
    dw_b = np.zeros((8,), dtype=np.float16)
    dw = _audit_dw_conv_m2(g, dw_w, dw_b)
    assert dw["sticky_inf_count"] == 0
    assert dw["max_abs_final_sum"] == 9.0

    mm = m2_audit_matmul_candidates(
        np.array([[20000.0, 20000.0, -30000.0]], dtype=np.float16),
        np.array([[1.0, 1.0, 1.0]], dtype=np.float16),
    )
    assert mm["sticky_inf_count"] == 1
    assert mm["max_abs_running_sum"] == 40000.0

    sig = accurate_sigmoid_np(np.array([-10.0, 0.0, 10.0], dtype=np.float16))
    assert float(sig[1]) == pytest.approx(0.5, abs=1e-3)
    silu = accurate_silu_np(np.array([0.0, 2.0], dtype=np.float16))
    assert float(silu[0]) == 0.0
    assert float(silu[1]) > 1.7


def test_core_types_io_audio_and_geometry_roundtrip(tmp_path: Path) -> None:
    """Smoke-tests package version, dataclasses, safetensors IO, audio mel, and geometry metrics."""
    assert __version__ == "0.8.1"
    assert Arch("auto") is Arch.AUTO
    assert Command.AUDIT_ANE == "audit-ane"

    step = TransformStepReport(
        name="balance-joint",
        changed_tensors=("joint.enc.weight",),
        rel_l2_weight_delta=0.1,
        metrics={"alpha_min": 0.5},
    )
    manifest = PatchManifest(
        source_dir="/src",
        source_sha256="abc",
        output_dir="/out",
        output_sha256="def",
        created_utc="2026-12-03T00:00:00Z",
        steps=(step,),
    )
    assert manifest.to_dict()["steps"][0]["name"] == "balance-joint"
    assert TensorDiff(name="w", shape=(2, 2), max_abs_diff=0.1, rel_l2_diff=0.01).to_dict()["shape"] == (2, 2)
    assert VerificationReport(True, 1.0, 0.99, 0.0, 5, 0, 1.0, ()).to_dict()["passed"] is True

    # Pure-NumPy safetensors save/load + SHA-256 + header + detect_arch + companion linking.
    src_dir = tmp_path / "src_model"
    out_dir = tmp_path / "out_model"
    tensors = {"joint.joint_net.2.weight": np.arange(8, dtype=np.float32).reshape(2, 4)}
    st_path = src_dir / "model.safetensors"
    digest = save_safetensors_numpy(st_path, tensors, metadata={"format": "test"})
    assert digest == sha256_file(st_path)
    assert resolve_safetensors_path(src_dir) == st_path
    hdr, offset = read_safetensors_header(st_path)
    assert offset > 8 and "joint.joint_net.2.weight" in hdr
    loaded = load_safetensors_numpy(st_path)
    assert np.array_equal(loaded["joint.joint_net.2.weight"], tensors["joint.joint_net.2.weight"])
    assert detect_arch(set(loaded.keys()), "auto") is Arch.PARAKEET
    assert detect_arch({"model.encoder.layers.0.self_attn.q_proj.weight"}, Arch.AUTO) is Arch.WHISPER

    (src_dir / "config.json").write_text('{"ok": true}\n', encoding="utf-8")
    vocab_lines = [f"tok{i}\t-1.0" for i in range(VOCAB)]
    vocab_lines[0] = "\u2581hello\t-1.0"
    vocab_lines[1] = "\u2581Okay\t-1.0"
    (src_dir / "tokenizer.vocab").write_text("\n".join(vocab_lines) + "\n", encoding="utf-8")
    linked = link_companion_files(src_dir, out_dir)
    assert linked == ["config.json", "tokenizer.vocab"]
    assert (out_dir / "config.json").is_symlink()
    assert not (out_dir / "tokenizer.vocab").is_symlink()
    pieces = load_vocab(out_dir)
    assert token_label(pieces, BLANK_ID) == "<blank>"
    assert "\u2581Okay" in find_filler_tokens(pieces)
    words = detokenize_words(pieces, [{"id": 0, "end_frame": 1, "prob": 0.9}])
    assert join_words(words) == "hello"

    # Audio roundtrip + mel + trigger bank.
    wav_path = tmp_path / "tone.wav"
    t = np.arange(RATE // 2, dtype=np.float32) / RATE
    samples = 0.25 * np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)
    write_wav_f32(wav_path, samples)
    read_back = read_wav_f32(wav_path)
    assert np.max(np.abs(read_back - samples)) < 1e-4
    mel_l2, _ = compute_mel(read_back, mag_mode=MagMode.L2)
    mel_l1, _ = compute_mel(read_back, mag_mode="l1")
    assert mel_l2.shape[0] == 1 and mel_l2.shape[2] == 128
    assert mel_l1.shape == mel_l2.shape

    bank = build_acoustic_trigger_bank(seed=42)
    assert len(bank) == 30
    cold, start, win_n = embed_in_cold_window(bank[0]["audio"], np.random.default_rng(123))
    assert len(cold) == win_n and 0 <= start < win_n

    # Geometry checks.
    w = np.random.default_rng(0).standard_normal((16, 64)).astype(np.float32)
    assert spectral_stats(w)["shape"] == [16, 64]
    assert effective_rank(np.array([1.0, 1.0, 0.0])) == pytest.approx(2.0, rel=1e-6)
    assert cosine_sim(np.array([1.0, 0.0]), np.array([1.0, 0.0])) == pytest.approx(1.0)
    bnd = pre_ln_analytical_bound(w, np.ones(64), np.zeros(64))
    assert bnd["exceeds_fp16"] is False
    _, _, dz_r, rel_r = quantize_row_sym_int8(w)
    dz_g, rel_g = quantize_group64_sym_int8(w)
    rel_mlx = quantize_group64_mlx_affine_int8(w)
    pstats = weight_precision_stats(w)
    assert 0.0 <= dz_r <= 100.0 and rel_r >= 0.0
    assert 0.0 <= dz_g <= 100.0 and rel_g >= 0.0 and rel_mlx >= 0.0
    assert pstats["numel"] == 16 * 64


def _f16_bits(*bits: int) -> np.ndarray:
    return np.array(bits, dtype=np.uint16).view(np.float16)


def test_m2_nan_and_inf_operands_act_as_signed_infinities() -> None:
    """NaN/Inf carry their sign bit as an infinity: +NaN -> +Inf, -NaN -> -Inf, -NaN + Inf -> +0, 0 * Inf -> 0."""
    pos_nan, neg_nan = 0x7E00, 0xFE00
    one = np.float16(1.0)
    ones2 = np.array([1.0, 1.0], dtype=np.float16)

    pos = m2_ane_dot_exact(_f16_bits(pos_nan, one.view(np.uint16)), ones2)
    assert np.isposinf(pos["out"]) and pos["nonfinite_input_count"] == 1 and pos["sticky_inf_count"] == 0
    assert np.isneginf(m2_ane_dot_exact(_f16_bits(neg_nan, one.view(np.uint16)), ones2)["out"])
    # A negative weight flips the infinity's sign.
    assert np.isneginf(m2_ane_dot_exact(_f16_bits(pos_nan), np.array([-2.0], dtype=np.float16))["out"])

    # Opposite-signed infinities cancel to +0 rather than NaN.
    mixed = m2_ane_dot_exact(_f16_bits(neg_nan, 0x7C00), ones2)
    assert mixed["out"].view(np.uint16) == 0x0000

    # Inf (or NaN) times a finite zero is an ordinary zero product; accumulation continues.
    zeroed = m2_ane_dot_exact(np.array([np.inf, 2.0], dtype=np.float16), np.array([0.0, 3.0], dtype=np.float16))
    assert float(zeroed["out"]) == 6.0 and zeroed["nonfinite_input_count"] == 0

    w3 = np.ones(3, dtype=np.float16)
    # An infinity product stops finite accumulation, so the later -60000 prefix never latches -Inf.
    stopped = m2_ane_dot_exact(np.array([np.inf, -30000.0, -30000.0], dtype=np.float16), w3)
    assert np.isposinf(stopped["out"]) and stopped["sticky_inf_count"] == 0
    # A latch that already happened still meets a later opposite infinity: +Inf latch, then -Inf -> +0.
    latched = m2_ane_dot_exact(np.array([30000.0, 30000.0, -np.inf], dtype=np.float16), w3)
    assert latched["out"].view(np.uint16) == 0x0000 and latched["sticky_inf_count"] == 1

    # A non-finite bias is the same kind of product in lane -1.
    lane = np.array([5.0], dtype=np.float16), np.array([1.0], dtype=np.float16)
    biased = m2_ane_dot_exact(*lane, bias_f16=_f16_bits(neg_nan)[0])
    assert np.isneginf(biased["out"])

    # Zero-size batches reduce to empty outputs instead of raising inside np.max.
    empty = m2_ane_dot_exact(np.zeros((0, 4), dtype=np.float16), np.zeros((0, 4), dtype=np.float16))
    assert empty["out"].shape == (0,) and empty["max_abs_running_sum"] == 0.0 and empty["sticky_inf_count"] == 0


def test_m2_silicon_ground_truth_finite_2_15_and_sticky_latch() -> None:
    """Live M4 Max replay: only a prefix sum with |acc| >= 32768 latches Inf; [32760, 32768) rounds to finite 2^15."""
    w2 = np.array([1.0, 1.0], dtype=np.float16)
    silicon = (
        ((32752.0, 8.0), 0x7800, 32760.0, 0),  # FP16 tie rounds away from zero to finite +2^15
        ((32752.0, 7.98828125), 0x77FF, 32759.98828125, 0),  # one FP16 ulp of the addend below the tie
        ((-32752.0, -8.0), 0xF800, 32760.0, 0),  # finite -2^15
        ((32752.0, 16.0), 0x7C00, 32768.0, 1),  # |acc_ticks| == 2^31 latches sticky +Inf
    )
    for xs, bits, peak, sticky in silicon:
        x = np.array(xs, dtype=np.float16)
        assert tuple(float(v) for v in x) == xs  # every operand is exactly representable in FP16
        res = m2_ane_dot_exact(x, w2)
        assert int(res["out"].view(np.uint16)) == bits
        assert res["max_abs_running_sum"] == peak and res["sticky_inf_count"] == sticky
    assert float(_f16_bits(0x7800)[0]) == 32768.0 and float(_f16_bits(0xF800)[0]) == -32768.0
    assert not hasattr(ane_oracle, "_ANE_M2_ROUND_INF_TICKS") and not hasattr(ane_oracle, "_ANE_M2_ROUND_INF")

    # Everything in [32760, 32768) is finite +-2^15, up to the last tick below the latch; the bias lane too.
    last = m2_ane_dot_exact(np.array([32752.0, 15.0, 2.0**-1, 2.0**-2], dtype=np.float16), np.ones(4, dtype=np.float16))
    assert int(last["out"].view(np.uint16)) == 0x7800 and last["sticky_inf_count"] == 0
    biased = m2_ane_dot_exact(np.array([8.0], dtype=np.float16), w2[:1], bias_f16=np.float16(32752.0))
    assert int(biased["out"].view(np.uint16)) == 0x7800 and biased["sticky_inf_count"] == 0
    neg_latch = m2_ane_dot_exact(np.array([-32752.0, -16.0], dtype=np.float16), w2)
    assert int(neg_latch["out"].view(np.uint16)) == 0xFC00 and neg_latch["sticky_inf_count"] == 1

    # A prefix in [32760, 32768) that comes back down stays finite; one that touches 32768 never recovers.
    transient = m2_ane_dot_exact(np.array([32752.0, 8.0, -8.0], dtype=np.float16), np.ones(3, dtype=np.float16))
    assert float(transient["out"]) == 32752.0 and transient["sticky_inf_count"] == 0
    stuck = m2_ane_dot_exact(np.array([32752.0, 16.0, -16.0], dtype=np.float16), np.ones(3, dtype=np.float16))
    assert np.isposinf(stuck["out"]) and stuck["sticky_inf_count"] == 1

    # The MLX branch-and-bound auditor counts exactly the latched outputs, through both of its scan paths.
    x = np.array([list(v[0]) for v in silicon] + [[1.0, 1.0]], dtype=np.float16)
    mm = m2_audit_matmul_candidates(x, w2[None, :])
    assert mm["sticky_inf_count"] == 1 and mm["max_abs_running_sum"] == 32768.0
    below = m2_audit_matmul_candidates(x[:3], w2[None, :])
    assert below["sticky_inf_count"] == 0 and below["max_abs_running_sum"] == 32760.0
    pre = ane_oracle._prep_mx_weight(w2[None, :])
    xm = mx.array(x)
    xb = xm.view(mx.uint16).astype(mx.int32)
    xe, xz = mx.maximum(((xb >> 10) & 0x1F) - 15, -14), (xb & 0x7FFF) == 0
    tiled = ane_oracle._m2_scan_tiled_mx(xe, pre["we"], xz, pre["wz"], xm.astype(mx.float32), pre["wf"])
    assert tiled == (32768.0, 1)


def test_blocked_running_bound_covers_dropped_products() -> None:
    """Regression: a dropped product is off by up to 2 ticks; budgeting 1 tick let the 'strict' bound undershoot."""
    k_dim = 4095
    x = np.empty(k_dim, dtype=np.float16)
    w = np.empty(k_dim, dtype=np.float16)
    # Kept lane: 2^-7 * 2^-7 = +4 ticks (Ea + Eb = -14). Dropped lanes: (1.99 * 2^-9) * (-1.99 * 2^-8) ~ -1.98
    # ticks each, but Ea + Eb = -17 < -16, so the MAC accumulates 0 for them while the real dot product cancels.
    x[0::3], w[0::3] = 2.0**-7, 2.0**-7
    x[1::3], w[1::3] = 1.99 * 2.0**-9, -1.99 * 2.0**-8
    x[2::3], w[2::3] = 1.99 * 2.0**-9, -1.99 * 2.0**-8
    exact = m2_ane_dot_exact(x, w)["max_abs_running_sum"]
    assert exact == (k_dim // 3) * 4 / 65536.0  # only the kept products accumulate
    assert abs(float(np.sum(x.astype(np.float64) * w.astype(np.float64)))) < 0.05 * exact  # the real dot cancels

    xf = mx.array(x[None, :]).astype(mx.float32)
    wf = mx.array(w[None, :]).astype(mx.float32)
    bound = ane_oracle._blocked_running_bound_mx(xf, wf, block_k=256)
    assert float(bound[0, 0]) >= exact

    # The pruned search, which relies on that bound, reports the exact maximum over rows.
    decoy = np.full((1, k_dim), 2.0**-9, dtype=np.float16)
    res = m2_audit_matmul_candidates(np.concatenate([decoy, x[None, :]]), w[None, :])
    assert res["max_abs_running_sum"] == exact


def _add_linear_reference(w: np.ndarray, mul_scale: float) -> tuple[np.ndarray, np.ndarray, bool]:
    """Scalar transcription of MilBlob::add_linear (parakeet_ane.cpp), FP32 arithmetic step for step."""
    f32 = np.float32
    mul = f32(mul_scale)
    q = np.zeros(w.shape, dtype=np.int8)
    scales = np.zeros(w.shape[0], dtype=np.float16)
    promoted = False
    for o in range(w.shape[0]):
        peak = f32(np.max(np.abs(w[o])))
        s = f32(np.float16(max(f32(f32(peak * abs(mul)) / f32(127.0)), f32(2.0**-14))))
        scales[o] = s
        inv = f32(mul / s)
        row_sq = 0.0
        err_sq = 0.0
        for i in range(w.shape[1]):
            target = f32(w[o, i] * mul)
            qi = int(min(max(np.rint(f32(w[o, i] * inv)), f32(-127.0)), f32(127.0)))
            q[o, i] = qi
            diff = float(target) - float(qi) * float(s)
            row_sq += float(target) * float(target)
            err_sq += diff * diff
        promoted = promoted or (row_sq > 1e-12 and err_sq > 0.04 * 0.04 * row_sq)
    return q, scales, promoted


@pytest.mark.parametrize("mul_scale", [1.0, 0.5, -0.5, 0.3])
def test_q8_plan_is_bit_exact_with_add_linear(mul_scale: float) -> None:
    """INT8 codes, FP16 scales, and the promotion decision equal the C++ loader's, including floored rows."""
    rng = np.random.default_rng(77)
    w = rng.standard_normal((6, 96)).astype(np.float32)
    w[1] *= 3e-4  # peak / 127 below the 2^-14 scale floor
    w[2] = 0.0  # all-zero row
    w[3, 0] = 9.0  # mild outlier
    q_ref, s_ref, promoted_ref = _add_linear_reference(w, mul_scale)

    q, scales, _, _ = ane_q8_quantize_rows(w, mul_scale)
    assert np.array_equal(q, q_ref)
    assert np.array_equal(scales.view(np.uint16), s_ref.view(np.uint16))
    assert float(scales[2]) == 2.0**-14 and not np.any(q[2])

    plan = parakeet_ane_q8_plan(w, mul_scale=mul_scale)
    assert plan["promoted_to_fp16"] is promoted_ref
    if not promoted_ref:
        assert np.array_equal(plan["q_fp16"], q_ref.astype(np.float16))

    # Rows that alone decide promotion: only the floored row is coarse enough to exceed 4%.
    assert parakeet_ane_q8_plan(w[1:2], mul_scale=mul_scale)["promoted_to_fp16"] is True
    assert parakeet_ane_q8_plan(w[0:1], mul_scale=mul_scale)["promoted_to_fp16"] is False


def test_int8_gemv_quantizer_multiplies_by_reciprocal_like_quantize_vec() -> None:
    """simd::quantize_vec rounds x * (127 / peak); dividing by peak / 127 flips a few codes per million."""
    m = np.random.default_rng(0).standard_normal((2000, 1024)).astype(np.float32)
    peak = np.max(np.abs(m), axis=1, keepdims=True)
    expected = np.rint(m * (np.float32(127.0) / peak)).astype(np.int8)
    divided = np.rint(m / (peak / np.float32(127.0))).astype(np.int8)
    assert np.any(expected != divided)  # the two formulas really are different quantizers
    q, scale, _, _ = quantize_row_sym_int8(m)
    assert np.array_equal(q, expected)
    assert np.array_equal(scale, (peak / np.float32(127.0))[:, 0])

    q0, s0, dead, rel = quantize_row_sym_int8(np.zeros((2, 8), dtype=np.float32))
    assert not np.any(q0) and not np.any(s0) and dead == 100.0 and rel == 0.0


def test_fp16_zero_flush_count_uses_the_rounding_boundary() -> None:
    """Only 0 < |x| <= 2^-25 rounds to FP16 zero; (2^-25, 2^-24) rounds up to the smallest subnormal."""
    vals = np.array([[0.75 * 2.0**-24, 2.0**-25, 2.0**-26, 1.0001 * 2.0**-25, 0.0, 1.0]], dtype=np.float32)
    truly_flushed = int(np.sum((vals != 0.0) & (vals.astype(np.float16) == 0.0)))
    assert truly_flushed == 2
    stats = weight_precision_stats(vals)
    assert stats["fp16_zero_flush_count"] == truly_flushed
    assert weight_precision_stats(np.zeros((0, 4), dtype=np.float32))["numel"] == 0


def _synthetic_layer_weights(rng: np.random.Generator) -> dict[str, np.ndarray]:
    p = "encoder.layers.0."

    def mat(*shape: int) -> np.ndarray:
        return rng.standard_normal(shape, dtype=np.float32) * np.float32(0.02)

    w = {
        p + "feed_forward1.linear1.weight": mat(4096, 1024),
        p + "feed_forward1.linear2.weight": mat(1024, 4096),
        p + "feed_forward2.linear1.weight": mat(4096, 1024),
        p + "feed_forward2.linear2.weight": mat(1024, 4096),
        p + "self_attn.linear_q.weight": mat(1024, 1024),
        p + "self_attn.linear_k.weight": mat(1024, 1024),
        p + "self_attn.linear_v.weight": mat(1024, 1024),
        p + "self_attn.linear_out.weight": mat(1024, 1024),
        p + "self_attn.linear_pos.weight": mat(1024, 1024),
        p + "self_attn.pos_bias_u": mat(8, 128),
        p + "self_attn.pos_bias_v": mat(8, 128),
        p + "conv.pointwise_conv1.weight": mat(2048, 1, 1024),
        p + "conv.pointwise_conv2.weight": mat(1024, 1, 1024),
        p + "conv.depthwise_conv.weight": rng.standard_normal((1024, KERNEL, 1), dtype=np.float32),
        p + "conv.batch_norm.weight": rng.standard_normal(1024, dtype=np.float32),
        p + "conv.batch_norm.bias": rng.standard_normal(1024, dtype=np.float32),
        p + "conv.batch_norm.running_mean": rng.standard_normal(1024, dtype=np.float32),
        # Log-uniform variances: small ones give the large BN gains that trigger the 1/8 pre-scale.
        p + "conv.batch_norm.running_var": np.exp(rng.uniform(-9.0, 2.0, 1024)).astype(np.float32),
    }
    for norm in ("norm_feed_forward1", "norm_self_att", "norm_conv", "norm_feed_forward2", "norm_out"):
        w[p + norm + ".weight"] = np.ones(1024, dtype=np.float32)
        w[p + norm + ".bias"] = np.zeros(1024, dtype=np.float32)
    return w


def test_audit_plan_matches_loader_arithmetic_and_reports_uniform_q8() -> None:
    """audit_ane shares the oracle's simulators, folds BatchNorm like load_ane, and keeps Q8 hazards visible."""
    # One simulator: the auditor's private copies (FP16 output rounded half-to-even) are gone.
    assert not hasattr(audit_ane, "_m2_ane_dot_exact")
    assert audit_ane._audit_layer_norm_m2 is ane_oracle._audit_layer_norm_m2
    assert audit_ane._audit_linear_op is ane_oracle._audit_linear_op

    weights = _synthetic_layer_weights(np.random.default_rng(404))
    plan = audit_ane._build_encoder_layer_plan(weights, 0)

    # BatchNorm fold, scalar FP32 exactly as load_ane (parakeet_ane.cpp) computes it before the FP16 cast.
    f32 = np.float32
    p = "encoder.layers.0.conv."
    gamma, beta = weights[p + "batch_norm.weight"], weights[p + "batch_norm.bias"]
    mean, var = weights[p + "batch_norm.running_mean"], weights[p + "batch_norm.running_var"]
    dw = weights[p + "depthwise_conv.weight"].reshape(1024, KERNEL)
    ref_w = np.zeros((1024, KERNEL), dtype=np.float32)
    ref_b = np.zeros(1024, dtype=np.float32)
    scaled = 0
    for c in range(1024):
        s = f32(gamma[c] / np.sqrt(f32(var[c] + f32(1e-5))))
        ref_b[c] = f32(beta[c] - f32(mean[c] * s))
        l1 = f32(0.0)
        for k in range(KERNEL):
            ref_w[c, k] = f32(dw[c, k] * s)
            l1 = f32(l1 + abs(ref_w[c, k]))
        if l1 > f32(128.0):
            ref_b[c] = f32(ref_b[c] * f32(0.125))
            ref_w[c] = ref_w[c] * f32(0.125)
            scaled += 1
    assert 0 < scaled < 1024
    assert plan["dw_scaled_channels"] == scaled
    with np.errstate(over="ignore"):
        assert np.array_equal(plan["dw_w_fixed_f16"][:, :, 0], ref_w.astype(np.float16))
        assert np.array_equal(plan["dw_b_fixed_f16"], ref_b.astype(np.float16))

    # The plan is the uniform-Q8 one even for ops the loader forces to FP16 (L0.att_out, L0..L2.pw2) ...
    for op in ("att_out", "pw2"):
        assert plan[op]["forced_fp16"] is False and plan[op]["quantized"] is True
    # ... so `q8_prescale` exposes the q * x cliff those ops would hit, and `q8_after_fix` shows the FP16 remedy.
    x = np.full((1, 1024), 100.0, dtype=np.float16)
    cat = audit_ane._init_category_acc()
    forced = _audit_linear_op(x, plan["att_out"])
    audit_ane._record_linear_audit("att_out", forced, 0, {}, cat)
    assert forced["q8_prescale"]["sticky_inf_count"] > 0
    assert forced["fp16"]["sticky_inf_count"] == 0
    assert forced["q8_after_fix"] is forced["fp16"]
    assert cat["conv1x1_q8_prescale_sticky_inf_elements"] > 0
    assert cat["conv1x1_q8_after_fix_sticky_inf_elements"] == 0
    unforced = _audit_linear_op(x, plan["att_out"])
    audit_ane._record_linear_audit("att_out", unforced, 5, {}, audit_ane._init_category_acc())
    assert unforced["q8_after_fix"] is unforced["q8_prescale"]


def test_audit_layer_norm_step_applies_the_peak_guard() -> None:
    """MilFunc::layer_norm normalizes x / max(0.25 * peak, 1); with eps = 2^-14 that is not LayerNorm(x)."""
    x = np.full((1, 1024), 400.0, dtype=np.float16)
    x[0, 0::2] += np.float16(0.5)
    x[0, 1::2] -= np.float16(0.5)
    gamma = np.ones(1024, dtype=np.float32)
    beta = np.zeros(1024, dtype=np.float32)
    out = audit_ane._run_layer_norm_step(x, gamma, beta, "ff1", {}, audit_ane._init_category_acc())

    scale = np.float16(100.125)  # 0.25 * 400.5 in FP16
    x_safe = (x.astype(np.float32) / np.float32(scale)).astype(np.float16).astype(np.float32)
    dev = x_safe - np.mean(x_safe, axis=-1, keepdims=True)
    expected = (dev / np.sqrt(np.mean(dev * dev, axis=-1, keepdims=True) + np.float32(2.0**-14))).astype(np.float16)
    assert np.array_equal(out, expected)
    # Unguarded LayerNorm(x) would give |out| ~ 0.5 / sqrt(0.25 + 2^-14) ~ 1.0; the hardware graph gives ~0.53.
    assert 0.45 < float(np.max(np.abs(out))) < 0.60


def test_python_frontend_matches_cpp_float32_arithmetic(tmp_path: Path) -> None:
    """Filterbank, relative positions, vocab splitting, and detokenization follow common.cpp exactly."""
    # slaney_filterbank(): triangle weight rounded to FP32 before the area normalization.
    edges = _slaney_edges_hz()
    freqs = np.arange(257, dtype=np.float64) * (16000.0 / 512)
    ref = np.zeros((128, 257), dtype=np.float32)
    for m in range(128):
        lo, mid, hi = edges[m], edges[m + 1], edges[m + 2]
        tri = np.maximum(0.0, np.minimum((freqs - lo) / (mid - lo), (hi - freqs) / (hi - mid)))
        ref[m] = (tri.astype(np.float32).astype(np.float64) * (2.0 / (hi - lo))).astype(np.float32)
    assert np.array_equal(slaney_filterbank(), ref)

    # relative_positions(): FP32 inverse frequencies and FP32 angles.
    t = 112
    inv_freq = np.exp(2.0 * np.arange(512, dtype=np.float64) * (-math.log(10000.0) / 1024)).astype(np.float32)
    ang = (np.float32(t - 1) - np.arange(2 * t - 1, dtype=np.float32))[:, None] * inv_freq[None, :]
    ref_pos = np.empty((2 * t - 1, 1024), dtype=np.float32)
    ref_pos[:, 0::2] = np.sin(ang) * np.float32(1.0 / math.sqrt(128))
    ref_pos[:, 1::2] = np.cos(ang) * np.float32(1.0 / math.sqrt(128))
    assert np.array_equal(np.array(relative_positions_mlx(t))[0], ref_pos)

    # compute_mel(): non-finite or non-mono input is rejected at ingress instead of producing a NaN mel.
    tone = (0.1 * np.sin(np.arange(4000) * 0.3)).astype(np.float32)
    mel, diag = compute_mel(tone)
    assert np.all(np.isfinite(mel)) and diag["std"].dtype == np.float32
    assert np.max(np.abs(np.mean(mel[0], axis=0))) < 1e-4
    bad = tone.copy()
    bad[100] = np.nan
    with pytest.raises(ValueError, match="finite"):
        compute_mel(bad)
    with pytest.raises(ValueError, match="mono"):
        compute_mel(np.stack([tone, tone]))

    # read_pieces(): lines end at "\n" only; U+2028 and \x1d are legal piece content, not line breaks.
    lines = [f"tok{i}\t-1.0" for i in range(VOCAB)]
    lines[5] = "\u2028\t-1.0"
    lines[6] = "a\x1db\t-1.0"
    (tmp_path / "tokenizer.vocab").write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    pieces = load_vocab(tmp_path)
    assert len(pieces) == VOCAB and pieces[5] == "\u2028" and pieces[6] == "a\x1db" and pieces[7] == "tok7"

    # detokenize_words(): control pieces are dropped and <0xNN> byte pieces assemble UTF-8 across tokens.
    pieces[0], pieces[1], pieces[2] = "\u2581caf", "<unk>", "<|nospeech|>"
    pieces[3], pieces[4], pieces[8], pieces[9] = "<0xC3>", "<0xA9>", "<pad>", "\u2581ok\u2581."
    toks = [{"id": i, "end_frame": i + 1, "prob": 0.9} for i in (0, 1, 2, 8, 3, 4, 9)]
    words = detokenize_words(pieces, toks)
    assert [w["text"] for w in words] == ["caf\u00e9", "ok."]
    assert words[0]["end_sample"] == 5 * 1280
    assert words[0]["confidence"] == pytest.approx(0.9)  # 3 counted tokens: caf + two byte pieces

    # read_safetensors_header(): a truncated or garbage length prefix is a ValueError, not a struct/memory error.
    (tmp_path / "short.safetensors").write_bytes(b"\x01\x02")
    with pytest.raises(ValueError, match="truncated"):
        read_safetensors_header(tmp_path / "short.safetensors")
    (tmp_path / "huge.safetensors").write_bytes((1 << 40).to_bytes(8, "little") + b"{}")
    with pytest.raises(ValueError, match="exceeds file size"):
        read_safetensors_header(tmp_path / "huge.safetensors")


def test_policy_canonical_invariants_and_forced_fp16_predicate() -> None:
    """policy.py is the single source of truth across ane_weights, types, geometry, and audit_ane."""
    import ane_weights
    from ane_weights import policy, types
    from ane_weights.geometry import pre_ln_row_bounds

    expected_constants = {
        "ANE_M2_TICK_SCALE": 65536.0,
        "ANE_M2_LIMIT_TICKS": 1 << 31,
        "ANE_M2_ACC_LIMIT": 32768.0,
        "Q8_OUTLIER_REL_L2": 0.04,
        "Q8_FP16_SCALE_FLOOR": 2.0**-14,
        "Q4_OUTLIER_UNI_REL": 2.0,
        "LINEAR2_PRE_SCALE": 0.5,
        "LN_PEAK_GUARD_SCALE": 0.25,
        "LN_PEAK_GUARD_FLOOR": 1.0,
        "LN_EPS_FP16": 2.0**-14,
        "DW_CONV_L1_PRESCALE_THRESHOLD": 128.0,
        "DW_CONV_PRESCALE": 0.125,
        "FP16_MAX": 65504.0,
        "FP16_MIN_NORMAL": 2.0**-14,
        "FP16_MIN_SUBNORMAL": 2.0**-24,
    }
    for name, val in expected_constants.items():
        assert getattr(policy, name) == val
        assert getattr(types, name) == val
        assert getattr(ane_weights, name) == val

    assert ane_weights.is_ane_forced_fp16_linear is policy.is_ane_forced_fp16_linear

    assert policy.is_ane_forced_fp16_linear("encoder.layers.0.self_attn.linear_out") is True
    assert policy.is_ane_forced_fp16_linear("encoder.layers.0.self_attn.linear_out.weight") is True
    assert policy.is_ane_forced_fp16_linear("encoder.layers.0.self_attn.linear_out.bias") is False
    assert policy.is_ane_forced_fp16_linear("encoder.layers.1.self_attn.linear_out.weight") is False
    for layer_idx in (0, 1, 2):
        assert policy.is_ane_forced_fp16_linear(f"encoder.layers.{layer_idx}.conv.pointwise_conv2") is True
        assert policy.is_ane_forced_fp16_linear(f"encoder.layers.{layer_idx}.conv.pointwise_conv2.weight") is True
    assert policy.is_ane_forced_fp16_linear("encoder.layers.3.conv.pointwise_conv2.weight") is False
    assert policy.is_ane_forced_fp16_linear("encoder.layers.0.conv.pointwise_conv1.weight") is False
    assert policy.is_ane_forced_fp16_linear("joint.enc.weight") is False
    assert policy.is_ane_forced_fp16_linear("") is False

    assert policy.parse_encoder_layer_index("encoder.layers.12.norm_out.bias") == 12
    assert policy.parse_encoder_layer_index("joint.enc.weight") is None
    assert policy.encoder_layer_prefix(7) == "encoder.layers.7."
    with pytest.raises(ValueError, match="layer_idx"):
        policy.encoder_layer_prefix(-1)
    assert policy.discover_encoder_layer_indices(
        ["joint.enc.weight", "encoder.layers.11.foo", "encoder.layers.2.bar", "encoder.layers.11.baz"]
    ) == [2, 11]

    # audit_ane forced-FP16 selection matches policy across every encoder layer.
    x = np.full((1, 8), 4.0, dtype=np.float16)
    plan = parakeet_ane_q8_plan(np.ones((8, 8), dtype=np.float32))
    for layer_idx in range(24):
        for op_name, suffix in (
            ("att_out", "self_attn.linear_out.weight"),
            ("pw2", "conv.pointwise_conv2.weight"),
            ("pw1", "conv.pointwise_conv1.weight"),
        ):
            res = _audit_linear_op(x, plan)
            audit_ane._record_linear_audit(op_name, res, layer_idx, {}, audit_ane._init_category_acc())
            kept_fp16 = res["q8_after_fix"] is res["fp16"]
            assert kept_fp16 is policy.is_ane_forced_fp16_linear(f"encoder.layers.{layer_idx}.{suffix}")

    # pre_ln_row_bounds matches pre_ln_analytical_bound.
    rng = np.random.default_rng(19)
    w = rng.standard_normal((10, 16)).astype(np.float32)
    g = rng.uniform(0.5, 2.0, 16).astype(np.float32)
    b = rng.normal(0.0, 0.3, 16).astype(np.float32)
    assert float(np.max(pre_ln_row_bounds(w, g, b))) == pytest.approx(pre_ln_analytical_bound(w, g, b)["max_bound"])

    # m2_audit_matmul_candidates rejects mismatched reduction dim and bias shape cleanly.
    with pytest.raises(ValueError, match="Incompatible"):
        m2_audit_matmul_candidates(np.ones((2, 4), dtype=np.float16), np.ones((3, 5), dtype=np.float16))
    with pytest.raises(ValueError, match="bias shape"):
        m2_audit_matmul_candidates(
            np.ones((2, 4), dtype=np.float16),
            np.ones((3, 4), dtype=np.float16),
            bias_f16=np.ones((2,), dtype=np.float16),
        )
