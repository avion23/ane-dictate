"""Pure unit tests for weight transforms, checkpoint diffing, and CLI argument parsing."""

from __future__ import annotations

import ast
import math
import warnings
from pathlib import Path

import numpy as np
import pytest

from ane_weights.ane_oracle import parakeet_ane_q8_plan
from ane_weights.cli import build_parser
from ane_weights.geometry import ane_q8_quantize_rows, ane_q8_row_rel_l2
from ane_weights.safetensors_io import save_safetensors_numpy
from ane_weights.transforms import (
    _CLIP_ALPHAS,
    ane_linear_mul_scale,
    ane_q8_blob_matrix,
    balance_joint_relu_gauge,
    calibrate_filler_margins,
    is_ane_forced_fp16_weight,
    optimize_q8_row_clipping,
    suppress_breath_subspace,
)
from ane_weights.types import BLANK_ID, VOCAB, BalanceMode, Command
from ane_weights.verify import _max_abs_diff, diff_checkpoints


def _make_imbalanced_joint_weights(seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    scales = np.concatenate([np.full(320, 0.04), np.full(320, 25.0)])
    enc_w = (rng.normal(0.0, 0.1, size=(640, 1024)) * scales[:, None]).astype(np.float32)
    enc_b = (rng.normal(0.0, 0.05, size=(640,)) * scales).astype(np.float32)
    pred_w = (rng.normal(0.0, 0.1, size=(640, 640)) * scales[:, None]).astype(np.float32)
    pred_b = (rng.normal(0.0, 0.05, size=(640,)) * scales).astype(np.float32)
    out_w = (rng.normal(0.0, 0.1, size=(8198, 640)) / scales[None, :]).astype(np.float32)
    out_b = rng.normal(0.0, 0.05, size=(8198,)).astype(np.float32)
    return {
        "joint.enc.weight": enc_w,
        "joint.enc.bias": enc_b,
        "joint.pred.weight": pred_w,
        "joint.pred.bias": pred_b,
        "joint.joint_net.2.weight": out_w,
        "joint.joint_net.2.bias": out_b,
    }


def _joint_forward(w: dict[str, np.ndarray], x_enc: np.ndarray, x_pred: np.ndarray) -> np.ndarray:
    e = x_enc @ w["joint.enc.weight"].T + w["joint.enc.bias"]
    p = x_pred @ w["joint.pred.weight"].T + w["joint.pred.bias"]
    h = np.maximum(e + p, 0.0)
    return h @ w["joint.joint_net.2.weight"].T + w["joint.joint_net.2.bias"]


def _augmented_gauge_norms(w: dict[str, np.ndarray], mode: BalanceMode) -> tuple[np.ndarray, np.ndarray]:
    """Norms of [W_enc | b_enc | W_pred | b_pred] rows (everything the gauge divides) and of W_out columns."""
    rows = np.concatenate(
        [
            w["joint.enc.weight"],
            w["joint.enc.bias"][:, None],
            w["joint.pred.weight"],
            w["joint.pred.bias"][:, None],
        ],
        axis=1,
    ).astype(np.float64)
    out_w = w["joint.joint_net.2.weight"].astype(np.float64)
    if mode is BalanceMode.INF:
        return np.max(np.abs(rows), axis=1), np.max(np.abs(out_w), axis=0)
    return np.sqrt(np.sum(rows**2, axis=1)), np.sqrt(np.sum(out_w**2, axis=0))


@pytest.mark.parametrize("mode", [BalanceMode.INF, BalanceMode.L2])
def test_balance_joint_relu_gauge_functional_invariance(mode: BalanceMode) -> None:
    orig = _make_imbalanced_joint_weights(seed=7)
    orig_snapshot = {k: v.copy() for k, v in orig.items()}

    balanced, report = balance_joint_relu_gauge(orig, mode=mode)

    # Input dict must never be mutated in place.
    for k, v in orig_snapshot.items():
        assert np.array_equal(orig[k], v)

    rng = np.random.default_rng(99)
    x_enc = rng.normal(0.0, 1.0, size=(12, 1024)).astype(np.float32)
    x_pred = rng.normal(0.0, 1.0, size=(12, 640)).astype(np.float32)
    orig_logits = _joint_forward(orig, x_enc, x_pred)
    bal_logits = _joint_forward(balanced, x_enc, x_pred)

    assert np.max(np.abs(orig_logits - bal_logits)) < 1e-4
    assert report.name == "balance_joint_relu_gauge"
    assert report.metrics["in_out_norm_ratio_before"] > 50.0
    assert abs(report.metrics["in_out_norm_ratio_after"] - 1.0) < 1e-5

    in_norm, out_norm = _augmented_gauge_norms(balanced, mode)
    assert np.allclose(in_norm, out_norm, rtol=1e-5, atol=1e-6)


def test_suppress_breath_subspace_orthogonality_and_speech_preservation() -> None:
    rng = np.random.default_rng(11)
    d_enc = 64
    w_enc = rng.normal(0.0, 0.5, size=(32, d_enc)).astype(np.float32)
    weights = {"joint.enc.weight": w_enc.copy()}

    # Speech occupies dims [0..8); noise shares dims [0..4) plus strong orthogonal breath on [8..10).
    h_speech = np.zeros((40, d_enc), dtype=np.float32)
    h_speech[:, :8] = rng.normal(0.0, 2.0, size=(40, 8)).astype(np.float32)

    h_noise = np.zeros((30, d_enc), dtype=np.float32)
    h_noise[:, :4] = rng.normal(0.0, 1.0, size=(30, 4)).astype(np.float32)
    h_noise[:, 8:10] = rng.normal(0.0, 5.0, size=(30, 2)).astype(np.float32)

    patched, report = suppress_breath_subspace(weights, h_noise, h_speech, rank=2, attenuate=0.0)

    assert np.array_equal(weights["joint.enc.weight"], w_enc)
    assert report.metrics["orthogonality_max_abs"] < 1e-6
    assert report.metrics["speech_variance_captured"] >= 0.98
    assert report.metrics["directions_suppressed"] == 2

    # Speech outputs are preserved while pure orthogonal breath outputs are annihilated.
    w_new = patched["joint.enc.weight"]
    speech_orig = h_speech @ w_enc.T
    speech_new = h_speech @ w_new.T
    assert np.max(np.abs(speech_new - speech_orig)) < 1e-4

    pure_breath = np.zeros((10, d_enc), dtype=np.float32)
    pure_breath[:, 8:10] = rng.normal(0.0, 3.0, size=(10, 2)).astype(np.float32)
    assert np.max(np.abs(pure_breath @ w_new.T)) < 1e-4

    # Partial attenuation scales orthogonal projection cleanly by `attenuate`.
    partial, _ = suppress_breath_subspace(weights, h_noise, h_speech, rank=2, attenuate=0.25)
    breath_orig = pure_breath @ w_enc.T
    breath_partial = pure_breath @ partial["joint.enc.weight"].T
    assert np.allclose(breath_partial, 0.25 * breath_orig, atol=1e-4)


def test_optimize_q8_row_clipping_reduces_outlier_rel_l2() -> None:
    rng = np.random.default_rng(23)
    mat = rng.normal(0.0, 0.18, size=(16, 4096)).astype(np.float32)
    # Inject a heavy-tailed outlier row whose naive INT8 rel-L2 exceeds 4%.
    outlier_row = rng.normal(0.0, 0.18, size=4096).astype(np.float32)
    outlier_row[0] = 3.4
    mat[5] = outlier_row

    naive_rels = ane_q8_row_rel_l2(mat)
    assert naive_rels[5] > 0.04
    assert np.all(naive_rels[:5] < 0.03)

    weights = {"encoder.layers.0.feed_forward1.linear2.weight": mat.copy()}
    patched, report = optimize_q8_row_clipping(weights, target_rel_l2=0.04, max_clip_frac=0.005)

    assert np.array_equal(weights["encoder.layers.0.feed_forward1.linear2.weight"], mat)
    out_mat = patched["encoder.layers.0.feed_forward1.linear2.weight"]
    after_rels = ane_q8_row_rel_l2(out_mat)

    assert report.metrics["outlier_rows_before"] == 1
    assert report.metrics["outlier_rows_after"] == 0
    assert report.metrics["outlier_matrices_before"] == 1
    assert report.metrics["outlier_matrices_after"] == 0
    assert report.metrics["modified_rows"] == 1
    assert report.metrics["rel_l2_weight_delta"] > 0.0
    assert after_rels[5] < naive_rels[5]
    assert np.array_equal(out_mat[:5], mat[:5])
    assert np.array_equal(out_mat[6:], mat[6:])
    assert np.sum(out_mat[5] != mat[5]) <= int(0.005 * 4096)


def test_calibrate_filler_margins_adjusts_only_blank_and_fillers() -> None:
    pieces = [f"tok_{i}" for i in range(VOCAB)]
    pieces[10] = "\u2581uh"
    pieces[20] = "\u2581Oh"
    pieces[30] = "\u2581um"  # first piece of "umbrella": not a filler candidate, must not move
    pieces[40] = "\u2581ye"  # first piece of "year"
    bias = np.zeros(VOCAB + 6, dtype=np.float32)
    weights = {"joint.joint_net.2.bias": bias.copy()}

    patched, report = calibrate_filler_margins(weights, pieces, blank_delta=1.25, filler_delta=-0.5)

    assert np.array_equal(weights["joint.joint_net.2.bias"], bias)
    out_b = patched["joint.joint_net.2.bias"]
    assert out_b[BLANK_ID] == pytest.approx(1.25)
    assert out_b[10] == pytest.approx(-0.5)
    assert out_b[20] == pytest.approx(-0.5)
    assert out_b[30] == 0.0 and out_b[40] == 0.0 and out_b[50] == 0.0
    assert out_b[BLANK_ID + 1] == pytest.approx(0.0)
    assert set(report.metrics["filler_tokens_adjusted"]) == {"\u2581uh", "\u2581Oh"}


def test_diff_checkpoints_synthetic_safetensors(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    mat_a = rng.normal(0.0, 0.05, size=(8, 1024)).astype(np.float32)
    mat_a[0, 0] = 3.2
    mat_a[0, 1] = -3.05
    w_a = {
        "encoder.layers.0.feed_forward1.linear1.weight": mat_a,
        "joint.joint_net.2.bias": np.zeros(64, dtype=np.float32),
    }
    # Row 0 improves but stays above 4%, so only the per-row mode persists it (see the whole-matrix guard test).
    w_b, _ = optimize_q8_row_clipping(w_a, target_rel_l2=0.04, max_clip_frac=0.005, whole_matrix_only=False)

    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    save_safetensors_numpy(dir_a / "model.safetensors", w_a)
    save_safetensors_numpy(dir_b / "model.safetensors", w_b)

    diff = diff_checkpoints(dir_a, dir_b)
    assert diff["sha256_a"] != diff["sha256_b"]
    assert diff["total_tensors"] == 2
    assert diff["changed_count"] == 1
    assert diff["unchanged_count"] == 1
    assert diff["max_abs_diff"] > 0.0
    assert diff["rel_l2_diff"] > 0.0
    assert diff["q8_outlier_matrices_before"] == 1
    assert diff["q8_outlier_rows_after"] <= diff["q8_outlier_rows_before"]


def test_cli_parser_subcommands() -> None:
    parser = build_parser()
    args_fix = parser.parse_args(
        ["fix", "--model", "/m", "--out", "/o", "--balance-joint", "--optimize-q8-clip", "--verify"]
    )
    assert Command(args_fix.command) is Command.FIX
    assert args_fix.balance_joint and args_fix.optimize_q8_clip and args_fix.verify

    assert not args_fix.canonicalize_ane and not args_fix.center_residual and not args_fix.balance_conv_bn
    assert args_fix.balance_mha is None and not args_fix.fourier_symmetrize

    args_canon = parser.parse_args(["fix", "--model", "/m", "--out", "/o", "--canonicalize-ane"])
    assert args_canon.canonicalize_ane
    args_sym = parser.parse_args(
        ["edit", "--model", "/m", "--out", "/o", "--center-residual", "--balance-conv-bn", "--balance-mha", "l2"]
    )
    assert args_sym.center_residual and args_sym.balance_conv_bn and BalanceMode(args_sym.balance_mha) is BalanceMode.L2
    with pytest.raises(SystemExit):
        parser.parse_args(["fix", "--model", "/m", "--out", "/o", "--balance-mha", "l1"])

    args_edit = parser.parse_args(["edit", "--model", "/m", "--out", "/o", "--blank-margin", "1.0"])
    assert Command(args_edit.command) is Command.EDIT
    assert args_edit.blank_margin == pytest.approx(1.0)

    args_ver = parser.parse_args(["verify", "--src", "/a", "--cand", "/b", "--strict", "--max-logit-tol", "1e-3"])
    assert Command(args_ver.command) is Command.VERIFY
    assert args_ver.strict and args_ver.max_logit_tol == pytest.approx(1e-3)


def test_cli_module_subcommands_share_one_argument_definition(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`ane-weights <cmd>` parses argv with the module's own argument definition and runs its one run function."""
    import argparse

    from ane_weights import cli, cma_es, distill_ane, raw_weights

    cases = (
        (Command.DISTILL_ANE, distill_ane, distill_ane.add_distill_arguments, "run_distill_args",
         ["--src", "/s", "--out", "/o", "--corpus-dir", "/c", "--precision", "q8", "--min-alpha-l0", "0.05"]),
        (Command.RAW_WEIGHTS, raw_weights, raw_weights.add_raw_weights_arguments, "run_raw_weights_args",
         ["--model", "/m", "--manifest", "/x.json", "--prompt-only", "--n-fit", "8", "--ane-ln", "l0"]),
        (Command.CMA_ES, cma_es, cma_es.add_cma_es_arguments, "run_cma_es_args",
         ["--model", "/m", "--out", "/o", "--manifest", "/x.json", "--max-abs-blank", "0.2", "--interleave"]),
    )  # fmt: skip
    assert {c.value for c, *_ in cases} == {"distill-ane", "raw-weights", "cma-es"}
    usage = build_parser().format_help()
    for cmd, module, add_arguments, run_name, argv in cases:
        assert cmd.value in usage
        standalone = argparse.ArgumentParser()
        add_arguments(standalone)
        expected = vars(standalone.parse_args(argv))
        via_cli = vars(build_parser().parse_args([cmd.value, *argv]))
        assert via_cli.pop("command") == cmd.value and via_cli == expected

        # The CLI hands the parsed namespace to the module's one run function and returns its exit code.
        seen: list[dict] = []

        def fake_run(args: argparse.Namespace, _seen: list[dict] = seen) -> int:
            _seen.append({k: v for k, v in vars(args).items() if k != "command"})
            return 7

        monkeypatch.setattr(module, run_name, fake_run)
        assert cli.main([cmd.value, *argv]) == 7
        assert seen == [expected]
        with pytest.raises(SystemExit):
            build_parser().parse_args([cmd.value])  # required arguments stay required through the CLI

    args_cma = build_parser().parse_args(["cma-es", "--model", "/m", "--out", "/o", "--manifest", "/x.json"])
    assert (args_cma.max_abs_blank, args_cma.max_abs_duration, args_cma.max_abs_token) == (0.15, 0.35, 0.75)
    monkeypatch.undo()
    # A patch-applying raw-weights run without --out is a usage error before any file is read.
    argv = ["raw-weights", "--model", "/nonexistent", "--manifest", "/x.json", "--patch-json", "/p.json"]
    assert cli.main(argv) == 2
    assert "--out is required" in capsys.readouterr().err


def _tiny_joint(enc: float, enc_b: float, out: float) -> dict[str, np.ndarray]:
    return {
        "joint.enc.weight": np.full((2, 4), enc, dtype=np.float32),
        "joint.enc.bias": np.full(2, enc_b, dtype=np.float32),
        "joint.pred.weight": np.full((2, 3), enc, dtype=np.float32),
        "joint.pred.bias": np.zeros(2, dtype=np.float32),
        "joint.joint_net.2.weight": np.full((5, 2), out, dtype=np.float32),
        "joint.joint_net.2.bias": np.zeros(5, dtype=np.float32),
    }


@pytest.mark.parametrize("mode", [BalanceMode.INF, BalanceMode.L2])
def test_balance_joint_gauge_counts_biases_in_the_input_norm(mode: BalanceMode) -> None:
    """Regression: weights 1e-8 with bias 1.0 against out 1e3 used to scale the bias to 3.2e5 (FP16 Inf)."""
    weights = _tiny_joint(enc=1e-8, enc_b=1.0, out=1e3)
    balanced, report = balance_joint_relu_gauge(weights, mode=mode)

    in_norm, out_norm = _augmented_gauge_norms(balanced, mode)
    assert np.allclose(in_norm, out_norm, rtol=1e-5)
    assert report.metrics["in_out_norm_ratio_after"] == pytest.approx(1.0, abs=1e-5)
    # The bias is part of the balanced row, so it is bounded by the balanced norm and survives FP16.
    assert np.all(np.abs(balanced["joint.enc.bias"]) <= in_norm * (1.0 + 1e-6))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert np.all(np.isfinite(balanced["joint.enc.bias"].astype(np.float16)))

    rng = np.random.default_rng(5)
    x_enc = rng.normal(0.0, 1.0, size=(6, 4)).astype(np.float32)
    x_pred = rng.normal(0.0, 1.0, size=(6, 3)).astype(np.float32)
    ref = _joint_forward(weights, x_enc, x_pred)
    assert np.allclose(_joint_forward(balanced, x_enc, x_pred), ref, rtol=1e-5)


def test_balance_joint_gauge_tiny_zero_and_nonfinite_norms() -> None:
    """Tiny norms balance exactly (no 1e-12 clamp); dead and non-finite units keep alpha = 1 untouched."""
    weights = _tiny_joint(enc=1.0, enc_b=0.0, out=1e-20)
    balanced, report = balance_joint_relu_gauge(weights)
    assert report.metrics["in_out_norm_ratio_before"] == pytest.approx(1e20, rel=1e-5)
    assert report.metrics["in_out_norm_ratio_after"] == pytest.approx(1.0, abs=1e-5)
    assert np.allclose(balanced["joint.enc.weight"], 1e-10, rtol=1e-5)
    assert np.allclose(balanced["joint.joint_net.2.weight"], 1e-10, rtol=1e-5)

    dead = _tiny_joint(enc=2.0, enc_b=0.5, out=3.0)
    dead["joint.joint_net.2.weight"][:, 0] = 0.0  # unit 0 has no readout
    dead["joint.enc.weight"][1, 0] = np.inf  # unit 1 is corrupt
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out, rep = balance_joint_relu_gauge(dead)
    assert rep.metrics["unbalanceable_units"] == 2
    assert rep.metrics["alpha_min"] == rep.metrics["alpha_max"] == 1.0
    for key, arr in dead.items():
        assert np.array_equal(out[key], arr)


def test_ane_q8_row_rel_l2_is_the_add_linear_promotion_metric() -> None:
    """ane_q8_row_rel_l2 > 4% must be exactly the FP16-promotion decision of MilBlob::add_linear."""
    rng = np.random.default_rng(31)
    # A row whose peak / 127 is far below the 2^-14 FP16 scale floor quantizes to a handful of levels on ANE.
    tiny = (rng.standard_normal((1, 1024)) * 2e-4).astype(np.float32)
    normal = rng.standard_normal((1, 1024)).astype(np.float32)
    for mat, mul in ((tiny, 1.0), (tiny, 0.5), (normal, 1.0), (normal, 0.5)):
        rel = ane_q8_row_rel_l2(mat, mul)
        plan = parakeet_ane_q8_plan(mat, mul_scale=mul)
        assert bool(rel[0] > 0.04) is plan["promoted_to_fp16"]
    assert ane_q8_row_rel_l2(tiny)[0] > 0.04  # the unfloored peak/127 quantizer reported ~0.7% here
    assert ane_q8_row_rel_l2(normal)[0] < 0.04

    assert ane_linear_mul_scale("encoder.layers.3.feed_forward1.linear2.weight") == 0.5
    assert ane_linear_mul_scale("encoder.layers.3.feed_forward2.linear2.weight") == 0.5
    assert ane_linear_mul_scale("encoder.layers.3.feed_forward1.linear1.weight") == 1.0
    assert ane_linear_mul_scale("joint.enc.weight") == 1.0


def test_optimize_q8_row_clipping_picks_least_distortion_rescue() -> None:
    """Among clips that bring the row under target, the one closest to the original weights is chosen."""
    rng = np.random.default_rng(23)
    key = "encoder.layers.0.feed_forward1.linear2.weight"
    mul = ane_linear_mul_scale(key)
    row = rng.normal(0.0, 0.18, size=4096).astype(np.float32)
    row[0] = 3.4
    target = 0.04

    patched, _ = optimize_q8_row_clipping({key: row[None, :].copy()}, target_rel_l2=target, max_clip_frac=0.005)
    chosen = patched[key][0]
    assert ane_q8_row_rel_l2(chosen[None, :], mul)[0] <= target

    # Brute force over the same threshold grid with the exact loader quantizer.
    ref = (row * np.float32(mul)).astype(np.float64)
    naive_err = float(ane_q8_quantize_rows(row[None, :], mul)[3][0])
    naive_rel = float(ane_q8_row_rel_l2(row[None, :], mul)[0])
    feasible: list[tuple[float, float, float]] = []  # (err vs original, rel-L2 the loader measures, clip peak)
    for alpha in _CLIP_ALPHAS:
        cand = np.clip(row.astype(np.float64), -alpha * 3.4, alpha * 3.4).astype(np.float32)
        q, s, row_sq, err_sq = ane_q8_quantize_rows(cand[None, :], mul)
        rel = math.sqrt(err_sq[0] / row_sq[0])
        err = float(np.sum((ref - q[0].astype(np.float64) * float(s[0])) ** 2))
        if err < naive_err and rel < naive_rel and rel <= target:
            feasible.append((err, rel, float(np.max(np.abs(cand)))))
    least_distortion = min(feasible, key=lambda c: c[0])
    hardest_clip = min(feasible, key=lambda c: c[1])  # what minimizing rel-L2 alone used to select
    assert hardest_clip[0] > least_distortion[0] and hardest_clip[2] < least_distortion[2]
    assert float(np.max(np.abs(chosen))) == least_distortion[2]


def test_suppress_breath_ignores_noise_inside_speech_span() -> None:
    """Regression: rounding residue of noise lying in the speech subspace was suppressed as 'breath'."""
    rng = np.random.default_rng(3)
    d_enc = 64
    rot, _ = np.linalg.qr(rng.standard_normal((d_enc, d_enc)))
    h_speech = np.zeros((40, d_enc))
    h_speech[:, :8] = rng.normal(0.0, 2e3, size=(40, 8))
    h_speech = h_speech @ rot
    h_noise = rng.normal(0.0, 1.0, size=(30, 40)) @ h_speech  # exactly inside span(h_speech)
    w_enc = rng.normal(0.0, 0.5, size=(32, d_enc)).astype(np.float32)

    patched, report = suppress_breath_subspace({"joint.enc.weight": w_enc.copy()}, h_noise, h_speech, rank=2)
    assert report.metrics["speech_rank"] == 8
    assert report.metrics["directions_suppressed"] == 0
    assert report.changed_tensors == ()
    assert np.array_equal(patched["joint.enc.weight"], w_enc)

    # Same data at FP32 precision: the residue is ~1e-7 relative and must still be below the rank tolerance.
    _, report32 = suppress_breath_subspace(
        {"joint.enc.weight": w_enc.copy()}, h_noise.astype(np.float32), h_speech.astype(np.float32), rank=2
    )
    assert report32.metrics["directions_suppressed"] == 0

    # A genuine orthogonal component far above the tolerance is still found.
    extra = np.zeros((30, d_enc))
    extra[:, 20] = rng.normal(0.0, 50.0, size=30)
    _, report_real = suppress_breath_subspace(
        {"joint.enc.weight": w_enc.copy()}, h_noise + extra @ rot, h_speech, rank=2
    )
    assert report_real.metrics["directions_suppressed"] == 1

    with pytest.raises(ValueError, match="attenuate"):
        suppress_breath_subspace({"joint.enc.weight": w_enc}, h_noise, h_speech, attenuate=1.5)
    bad = h_noise.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        suppress_breath_subspace({"joint.enc.weight": w_enc}, bad, h_speech)


def test_diff_checkpoints_reports_nan_as_unbounded_change(tmp_path: Path) -> None:
    """Regression: a NaN in the candidate compared false everywhere and diffed as 'unchanged, max_abs 0'."""
    clean = np.ones((4, 4), dtype=np.float32)
    corrupt = clean.copy()
    corrupt[0, 0] = np.nan
    save_safetensors_numpy(tmp_path / "a" / "model.safetensors", {"w": clean, "v": clean})
    save_safetensors_numpy(tmp_path / "b" / "model.safetensors", {"w": corrupt, "v": clean})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        diff = diff_checkpoints(tmp_path / "a", tmp_path / "b")
    assert diff["changed_count"] == 1
    assert diff["changed_tensors"][0]["name"] == "w"
    assert math.isinf(diff["max_abs_diff"]) and math.isinf(diff["rel_l2_diff"])

    nan_both = np.array([1.0, np.nan, np.inf], dtype=np.float32)
    assert _max_abs_diff(nan_both, nan_both.copy()) == 0.0
    assert _max_abs_diff(nan_both, np.array([1.5, np.nan, np.inf], dtype=np.float32)) == 0.5
    assert math.isinf(_max_abs_diff(nan_both, np.array([1.0, 2.0, np.inf], dtype=np.float32)))
    assert math.isinf(_max_abs_diff(nan_both, np.array([1.0, np.nan, -np.inf], dtype=np.float32)))


def _q8_guard_fixture() -> dict[str, np.ndarray]:
    """Linear weights whose rows are clean, rescuable by clipping (one spike), or not (two wide spikes).

    A clip must lower the total error against the original weights, which limits it to ~4% of the peak, so a
    rescuable row sits just above the target (spike sized for ~4.06% from rel = (peak / 127) / sqrt(12) / rms)
    and whether it gets under it depends on its quantization noise: rows are drawn until the single-row
    optimizer confirms the kind. Every key used below has mul_scale 1.
    """
    rng = np.random.default_rng(23)
    k = 0.0406 * 127.0 * math.sqrt(12.0)
    probe_key = "encoder.layers.9.feed_forward1.linear1.weight"

    def rescuable_row() -> np.ndarray:
        while True:
            row = rng.normal(0.0, 0.18, size=4096).astype(np.float32)
            row[0] = k * math.sqrt(float(np.sum(row[1:].astype(np.float64) ** 2)) / (row.size - k * k))
            clipped, _ = optimize_q8_row_clipping({probe_key: row[None, :]}, whole_matrix_only=False)
            if ane_q8_row_rel_l2(row[None, :])[0] > 0.04 >= ane_q8_row_rel_l2(clipped[probe_key])[0]:
                return row

    def mat(*row_kinds: str) -> np.ndarray:
        rows = []
        for kind in row_kinds:
            if kind == "rescuable":
                rows.append(rescuable_row())
                continue
            row = rng.normal(0.0, 0.05 if kind == "stuck" else 0.18, size=4096).astype(np.float32)
            if kind == "stuck":
                row[0], row[1] = 3.2, -3.05
            rows.append(row)
        return np.stack(rows)

    att = "self_attn.linear_"
    return {
        "encoder.layers.3.feed_forward1.linear1.weight": mat("clean", "rescuable", "clean", "rescuable"),
        "encoder.layers.3.feed_forward2.linear1.weight": mat("rescuable", "stuck", "clean"),
        # Layer 4: q can be rescued, but k shares its blob matrix and cannot.
        f"encoder.layers.4.{att}q.weight": mat("rescuable", "clean"),
        f"encoder.layers.4.{att}k.weight": mat("clean", "stuck"),
        f"encoder.layers.4.{att}v.weight": mat("clean", "clean"),
        # Layer 5: the whole qkv blob matrix can be rescued.
        f"encoder.layers.5.{att}q.weight": mat("clean", "rescuable"),
        f"encoder.layers.5.{att}k.weight": mat("clean", "clean"),
        f"encoder.layers.5.{att}v.weight": mat("rescuable", "clean"),
        # The loaders keep L0.att_out and L0..L2.pw2 in FP16 whatever their rows are.
        f"encoder.layers.0.{att}out.weight": mat("rescuable", "clean"),
        "encoder.layers.2.conv.pointwise_conv2.weight": mat("rescuable", "clean")[:, None, :],
        "encoder.layers.3.conv.pointwise_conv2.weight": mat("rescuable", "clean")[:, None, :],
        "decoder.unscanned.weight": mat("stuck"),
    }


def test_optimize_q8_row_clipping_whole_matrix_guard() -> None:
    """Rows are clipped only in blob matrices that end up INT8-eligible as a whole; the rest stay bit-identical."""
    weights = _q8_guard_fixture()
    snapshot = {k: v.copy() for k, v in weights.items()}
    target = 0.04

    def outliers(w: dict[str, np.ndarray], key: str) -> int:
        return int(np.sum(ane_q8_row_rel_l2(w[key], ane_linear_mul_scale(key)) > target))

    assert ane_q8_blob_matrix("encoder.layers.4.self_attn.linear_k.weight") == "encoder.layers.4.self_attn.qkv"
    assert ane_q8_blob_matrix("encoder.layers.4.self_attn.linear_out.weight").endswith("linear_out.weight")
    assert is_ane_forced_fp16_weight("encoder.layers.0.self_attn.linear_out.weight")
    assert is_ane_forced_fp16_weight("encoder.layers.2.conv.pointwise_conv2.weight")
    assert not is_ane_forced_fp16_weight("encoder.layers.3.conv.pointwise_conv2.weight")
    assert not is_ane_forced_fp16_weight("encoder.layers.10.self_attn.linear_out.weight")

    guarded, rep = optimize_q8_row_clipping(weights, target_rel_l2=target)
    loose, rep_loose = optimize_q8_row_clipping(weights, target_rel_l2=target, whole_matrix_only=False)
    for k, v in snapshot.items():
        assert np.array_equal(weights[k], v)

    rescued = {
        "encoder.layers.3.feed_forward1.linear1.weight": 2,
        "encoder.layers.5.self_attn.linear_q.weight": 1,
        "encoder.layers.5.self_attn.linear_v.weight": 1,
        "encoder.layers.3.conv.pointwise_conv2.weight": 1,
    }
    unrescuable = [
        "encoder.layers.3.feed_forward2.linear1.weight",
        "encoder.layers.4.self_attn.linear_k.weight",
        "encoder.layers.4.self_attn.linear_q.weight",
    ]
    forced = ["encoder.layers.0.self_attn.linear_out.weight", "encoder.layers.2.conv.pointwise_conv2.weight"]

    # Rescued blob matrices: exactly the outlier rows change and every row is now within the target.
    assert set(rep.changed_tensors) == set(rescued)
    for key, rows in rescued.items():
        assert outliers(weights, key) == rows and outliers(guarded, key) == 0
        changed_rows = np.any((guarded[key] != weights[key]).reshape(weights[key].shape[0], -1), axis=1)
        assert int(np.sum(changed_rows)) == rows
        assert np.array_equal(guarded[key], loose[key])

    # Everything else is bit-identical: partially rescuable matrices, forced-FP16 matrices, unscanned tensors.
    for key in weights:
        if key not in rescued:
            assert np.array_equal(guarded[key], weights[key]), key
    m = rep.metrics
    assert m["whole_matrix_only"] is True
    assert m["skipped_unrescuable_matrices"] == unrescuable
    assert m["skipped_forced_fp16_matrices"] == forced
    assert m["modified_rows"] == sum(rescued.values()) == 5
    assert m["outlier_matrices_before"] == 9 and m["outlier_rows_before"] == 11
    # Still promoted: ff2.linear1 (2 rows), L4 q + k (1 + 1) and the two forced matrices (1 + 1).
    assert m["outlier_matrices_after"] == 5 and m["outlier_rows_after"] == 6
    assert m["outlier_matrices_after"] == sum(outliers(guarded, k) > 0 for k in guarded if k.startswith("encoder."))

    # The unguarded mode clips every improvable row, which is distortion without an INT8 matrix to show for it:
    # those blob matrices keep an over-target row and are promoted to FP16 anyway.
    lm = rep_loose.metrics
    assert lm["whole_matrix_only"] is False and lm["skipped_unrescuable_matrices"] == []
    assert lm["skipped_forced_fp16_matrices"] == []
    assert set(rep_loose.changed_tensors) == set(rescued) | set(unrescuable) | set(forced)
    assert rep_loose.rel_l2_weight_delta > rep.rel_l2_weight_delta > 0.0
    for key in unrescuable:
        assert not np.array_equal(loose[key], weights[key])
    assert outliers(loose, "encoder.layers.3.feed_forward2.linear1.weight") == 1
    assert outliers(loose, "encoder.layers.4.self_attn.linear_q.weight") == 0
    assert outliers(loose, "encoder.layers.4.self_attn.linear_k.weight") == 1  # qkv is promoted regardless

    # Idempotent: a second guarded pass finds nothing left to do in the rescued matrices.
    again, rep_again = optimize_q8_row_clipping(guarded, target_rel_l2=target)
    assert rep_again.changed_tensors == () and rep_again.metrics["modified_rows"] == 0
    assert all(np.array_equal(again[k], guarded[k]) for k in guarded)


def _load_export_coreml_functions(*names: str) -> dict[str, object]:
    """Executes selected pure-NumPy definitions of export/parakeet_coreml.py (the script itself needs coremltools)."""
    from ane_weights import policy

    path = Path(__file__).resolve().parents[2] / "export" / "parakeet_coreml.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    wanted = set(names)
    body = [
        node
        for node in tree.body
        if (isinstance(node, ast.FunctionDef) and node.name in wanted)
        or (isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in wanted for t in node.targets))
    ]
    namespace: dict[str, object] = {"np": np}
    for attr in dir(policy):
        if attr.isupper():
            namespace[attr] = getattr(policy, attr)
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


def test_export_coreml_q8_guard_matches_loader_and_rejects_nonfinite() -> None:
    """The CoreML exporter's Q8 outlier metric equals add_linear's, and FP16 casts refuse NaN/overflow."""
    fns = _load_export_coreml_functions("q8_worst_row_rel_l2", "to_fp16_checked")
    q8_worst = fns["q8_worst_row_rel_l2"]
    to_fp16_checked = fns["to_fp16_checked"]

    rng = np.random.default_rng(17)
    mat = rng.standard_normal((48, 1024)).astype(np.float32)
    mat[5] *= 1e-4  # below the FP16 scale floor
    mat[9, 3] = 40.0  # heavy outlier row
    for mul in (1.0, 0.5):
        _, _, row_sq, err_sq = ane_q8_quantize_rows(mat, mul)
        expected = float(np.max(np.sqrt(err_sq / row_sq)))
        # The exporter receives the already-scaled weights, exactly as conv1x1() records them.
        assert q8_worst(mat * np.float32(mul)) == expected

    assert to_fp16_checked(np.array([1.5, -2.0], dtype=np.float32), "ok").dtype == np.float16
    with pytest.raises(ValueError, match="non-finite"):
        to_fp16_checked(np.array([1.0, np.nan], dtype=np.float32), "w")
    with pytest.raises(ValueError, match="overflows FP16"):
        to_fp16_checked(np.array([70000.0], dtype=np.float32), "w")


def test_transforms_policy_facade_parity_and_validation() -> None:
    """transforms.py delegates policy predicates canonically to policy.py and validates edge arguments."""
    from ane_weights import policy, transforms

    for name in (
        "ane_linear_mul_scale",
        "ane_q8_blob_matrix",
        "is_ane_forced_fp16_weight",
        "is_fastconformer_linear_weight",
    ):
        assert getattr(transforms, name) is getattr(policy, name)

    assert transforms.is_ane_forced_fp16_weight("encoder.layers.0.self_attn.linear_out") is False
    assert policy.is_ane_forced_fp16_linear("encoder.layers.0.self_attn.linear_out") is True

    with pytest.raises(ValueError, match="target_rel_l2"):
        optimize_q8_row_clipping({}, target_rel_l2=0.0)
    with pytest.raises(ValueError, match="max_clip_frac"):
        optimize_q8_row_clipping({}, max_clip_frac=1.5)
    with pytest.raises(ValueError, match="finite"):
        calibrate_filler_margins({"joint.joint_net.2.bias": np.zeros(8, dtype=np.float32)}, [], blank_delta=math.nan)


def test_verify_checkpoints_fails_on_nonfinite_trigger_logits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """verify_checkpoints must fail when candidate emits NaN/Inf logits on non-speech trigger clips."""
    from ane_weights import verify as verify_mod

    class _FakeModel:
        def __init__(self, poison_triggers: bool) -> None:
            self.poison_triggers = poison_triggers

    def _fake_from_dir(path: Path, **_kw: object) -> _FakeModel:
        return _FakeModel(poison_triggers=(path.name == "cand"))

    def _fake_eval(model: _FakeModel, samples: np.ndarray) -> dict[str, object]:
        # Speech clips are longer than the 0.80 s trigger windows in this test.
        is_trigger = samples.size <= int(0.85 * 16000)
        logits = np.zeros((4, 8), dtype=np.float32)
        if model.poison_triggers and is_trigger:
            logits[0, 0] = np.nan
        return {
            "text": "hello world" if not is_trigger else "",
            "tokens": [] if is_trigger else [{"id": 1}],
            "h23": np.ones((4, 8), dtype=np.float32),
            "enc_proj": np.ones((4, 8), dtype=np.float32),
            "init_logits": logits,
            "min_blank_margin": float("nan") if (model.poison_triggers and is_trigger) else 1.0,
        }

    monkeypatch.setattr(verify_mod.ParakeetMLX, "from_dir", staticmethod(_fake_from_dir))
    monkeypatch.setattr(verify_mod, "_eval_model_clip", _fake_eval)
    monkeypatch.setattr(
        verify_mod,
        "_load_speech_clips",
        lambda _w: [("speech_0", np.zeros(32000, dtype=np.float32))],
    )
    rep = verify_mod.verify_checkpoints(tmp_path / "src", tmp_path / "cand")
    assert rep.passed is False


def test_cma_es_minimize_rejects_nan_bounds() -> None:
    from ane_weights.cma_es import minimize

    with pytest.raises(ValueError, match="lower/upper"):
        minimize(lambda xs: np.sum(xs * xs, axis=1), [0.0, 0.0], 0.5, max_evals=20, lower=[np.nan, -1.0])
    with pytest.raises(ValueError, match="lower/upper"):
        minimize(lambda xs: np.sum(xs * xs, axis=1), [0.0, 0.0], 0.5, max_evals=20, upper=[1.0, np.nan])
