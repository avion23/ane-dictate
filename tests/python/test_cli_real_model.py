"""Guarded real-model integration tests for CLI, fix pipeline, diff, and verification."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from ane_weights.cli import build_parser, main
from ane_weights.safetensors_io import sha256_file
from ane_weights.transforms import apply_fix_pipeline

MODEL_DIR = Path.home() / "Library/Application Support/ane-dictate/parakeet"
REPO_ROOT = Path(__file__).resolve().parents[2]
LS_WAV = Path(os.environ.get("ANE_DICTATE_TEST_WAV", str(REPO_ROOT / "tests/fixtures/sample_en.wav")))


@pytest.mark.skipif(not MODEL_DIR.exists(), reason="Real Parakeet model directory not present locally")
def test_cli_inspect_real_model(tmp_path: Path) -> None:
    out_json = tmp_path / "inspect.json"
    rc = main(["inspect", "--model", str(MODEL_DIR), "--json", str(out_json)])
    assert rc == 0
    report = json.loads(out_json.read_text("utf-8"))
    assert report["arch"] == "parakeet-tdt-0.6b-v3"
    assert report["identity"]["nan_count"] == 0
    assert report["identity"]["inf_count"] == 0


def _unpatched_model_dir(tmp_path: Path) -> Path:
    """Uses the unpatched `model.stock.safetensors` backup when the live directory already holds patched weights."""
    stock = MODEL_DIR / "model.stock.safetensors"
    if not stock.is_file():
        return MODEL_DIR
    staged = tmp_path / "stock_parakeet"
    staged.mkdir()
    (staged / "model.safetensors").symlink_to(stock)
    for name in ("config.json", "tokenizer.model", "tokenizer.vocab", "vocab.txt"):
        src = MODEL_DIR / name
        if src.exists():
            (staged / name).symlink_to(src)
    return staged


@pytest.mark.skipif(not MODEL_DIR.exists(), reason="Real Parakeet model directory not present locally")
def test_cli_fix_and_diff_real_model(tmp_path: Path) -> None:
    src_dir = _unpatched_model_dir(tmp_path)
    out_dir = tmp_path / "patched_parakeet"
    fix_json = tmp_path / "fix.json"
    rc_fix = main(
        [
            "fix",
            "--model",
            str(src_dir),
            "--out",
            str(out_dir),
            "--balance-joint",
            "--optimize-q8-clip",
            "--json",
            str(fix_json),
        ]
    )
    assert rc_fix == 0
    assert (out_dir / "model.safetensors").is_file()
    manifest_path = out_dir / "patch_manifest.json"
    assert manifest_path.is_file()

    manifest = json.loads(manifest_path.read_text("utf-8"))
    assert manifest["source_sha256"] == sha256_file(src_dir / "model.safetensors")
    assert manifest["output_sha256"] == sha256_file(out_dir / "model.safetensors")
    assert manifest["source_sha256"] != manifest["output_sha256"]
    # Clipping runs last: its whole-matrix decision is taken on the rows the loader will quantize.
    assert [s["name"] for s in manifest["steps"]] == ["balance_joint_relu_gauge", "optimize_q8_row_clipping"]
    q8_metrics = manifest["steps"][1]["metrics"]
    assert q8_metrics["whole_matrix_only"] is True
    assert q8_metrics["outlier_matrices_after"] < q8_metrics["outlier_matrices_before"]
    # Every clipped row belongs to a matrix that became INT8-eligible; unrescuable matrices were left alone.
    rescued = q8_metrics["outlier_matrices_before"] - q8_metrics["outlier_matrices_after"]
    assert len(manifest["steps"][1]["changed_tensors"]) == rescued
    assert q8_metrics["skipped_unrescuable_matrices"]
    assert set(q8_metrics["skipped_unrescuable_matrices"]).isdisjoint(manifest["steps"][1]["changed_tensors"])

    diff_json = tmp_path / "diff.json"
    rc_diff = main(["diff", "--a", str(src_dir), "--b", str(out_dir), "--json", str(diff_json)])
    assert rc_diff == 0
    diff = json.loads(diff_json.read_text("utf-8"))
    # The joint gauge runs first and may move joint.enc rows across the threshold, so only the end state is shared.
    assert diff["q8_outlier_matrices_after"] == q8_metrics["outlier_matrices_after"]
    assert diff["changed_count"] >= 5


@pytest.mark.skipif(not MODEL_DIR.exists(), reason="Real Parakeet model directory not present locally")
def test_balance_joint_exact_logit_equivalence_real_model(tmp_path: Path) -> None:
    src_dir = _unpatched_model_dir(tmp_path)
    bal_dir = tmp_path / "balanced_only"
    apply_fix_pipeline(src_dir, bal_dir, balance_joint=True)
    ver_json = tmp_path / "verify.json"
    argv = [
        "verify",
        "--src",
        str(src_dir),
        "--cand",
        str(bal_dir),
        "--max-logit-tol",
        "1e-3",
        "--strict",
        "--json",
        str(ver_json),
    ]
    if LS_WAV.is_file():
        argv.extend(["--wav", str(LS_WAV)])
    rc = main(argv)
    assert rc == 0
    report = json.loads(ver_json.read_text("utf-8"))
    assert report["passed"] is True
    assert report["speech_exact_match_rate"] == 1.0
    assert report["max_abs_logit_diff"] < 1e-3
    assert report["encoder_mean_cos_sim"] > 0.99999


@pytest.mark.skipif(
    not MODEL_DIR.exists() or not LS_WAV.is_file(), reason="Real Parakeet model or sample WAV not present locally"
)
def test_cli_canonicalize_ane_real_model(tmp_path: Path) -> None:
    """--canonicalize-ane writes only to --out, keeps the transcript, and its gauge part is logit-exact."""
    import numpy as np

    from ane_weights.audio import read_wav_f32
    from ane_weights.parakeet_ref import ParakeetMLX

    src_dir = _unpatched_model_dir(tmp_path)
    src_sha = sha256_file(src_dir / "model.safetensors")
    canon_dir = tmp_path / "canonical"
    fix_json = tmp_path / "fix.json"
    argv = ["fix", "--model", str(src_dir), "--out", str(canon_dir), "--canonicalize-ane", "--json", str(fix_json)]
    assert main(argv) == 0
    manifest = json.loads(fix_json.read_text("utf-8"))
    assert [s["name"] for s in manifest["steps"]] == [
        "center_residual_nullspace",
        "balance_conv_bn_gauge",
        "balance_mha_gauges",
        "balance_joint_relu_gauge",
        "optimize_q8_row_clipping",
    ]
    steps = {s["name"]: s["metrics"] for s in manifest["steps"]}
    assert steps["balance_mha_gauges"]["mode"] == steps["balance_joint_relu_gauge"]["mode"] == "l2"
    assert steps["balance_mha_gauges"]["ane_q8_newly_promoted_matrices"] == []
    assert steps["balance_conv_bn_gauge"]["channels_above_128_after"] == 0
    assert steps["optimize_q8_row_clipping"]["outlier_matrices_after"] <= (
        steps["optimize_q8_row_clipping"]["outlier_matrices_before"]
    )

    exact_dir = tmp_path / "gauges_only"
    apply_fix_pipeline(
        src_dir,
        exact_dir,
        center_residual=True,
        balance_conv_bn=True,
        balance_mha="l2",
        balance_joint=True,
        balance_mode="l2",
    )
    assert sha256_file(src_dir / "model.safetensors") == src_sha  # the cached model is never written

    samples = read_wav_f32(LS_WAV)
    ref = ParakeetMLX.from_dir(src_dir).transcribe(samples)
    exact = ParakeetMLX.from_dir(exact_dir).transcribe(samples)
    canon = ParakeetMLX.from_dir(canon_dir).transcribe(samples)
    assert ref["text"] and exact["text"] == ref["text"] and canon["text"] == ref["text"]
    assert float(np.max(np.abs(exact["init_logits"] - ref["init_logits"]))) < 1e-3
    # Q8 clipping is the one lossy step of the preset (2 rows on parakeet-tdt-0.6b-v3).
    assert float(np.max(np.abs(canon["init_logits"] - ref["init_logits"]))) < 0.1


def test_apply_fix_pipeline_refuses_writing_inside_live_dir() -> None:
    live_dir = Path.home() / "Library/Application Support/ane-dictate/parakeet"
    with pytest.raises(ValueError, match="Refusing to write"):
        apply_fix_pipeline(live_dir, live_dir)


def test_cli_help_lists_every_command(capsys: pytest.CaptureFixture[str]) -> None:
    from ane_weights.types import Command, EvalCommand

    for argv, names in (
        (["--help"], [c.value for c in Command]),
        (["eval", "--help"], [c.value for c in EvalCommand]),
        (["vocab", "--help"], ["learn"]),
        (["bench", "--help"], ["--json", "--baseline", "--max-regression-pct"]),
        (["tts-corpus", "--help"], ["--tts-backend", "--num-clips"]),
        (["prior-audit", "--help"], ["--skip-interventions"]),
    ):
        with pytest.raises(SystemExit) as exit_info:
            main(argv)
        assert exit_info.value.code == 0
        out = capsys.readouterr().out
        assert all(name in out for name in names), (argv, out)
    with pytest.raises(SystemExit):
        build_parser().parse_args(["eval"])  # a suite is required
