"""Tests for the cache-directory policy and the canonical Conformer BatchNorm fold."""

from __future__ import annotations

import ast
import getpass
import math
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

from ane_weights import policy, types
from ane_weights.policy import NORM_EPS, conformer_bn_scale, default_cache_dir, fold_conformer_bn

REPO = Path(__file__).resolve().parents[2]


def test_default_cache_dir_honors_env_override(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("ANE_DICTATE_CACHE_DIR", raising=False)
    assert default_cache_dir() == Path.home() / ".cache/ane-dictate"
    monkeypatch.setenv("ANE_DICTATE_CACHE_DIR", str(tmp_path / "elsewhere"))
    assert default_cache_dir() == tmp_path / "elsewhere"  # read at call time, the directory need not exist
    assert isinstance(default_cache_dir(), Path)
    monkeypatch.setenv("ANE_DICTATE_CACHE_DIR", "relative/cache")
    assert default_cache_dir() == Path("relative/cache")
    monkeypatch.delenv("ANE_DICTATE_CACHE_DIR")
    assert default_cache_dir() == Path.home() / ".cache/ane-dictate"


def test_cli_help_lists_every_command_and_cache_dir(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from ane_weights.cli import build_parser, main
    from ane_weights.types import Command, EvalCommand

    monkeypatch.setenv("ANE_DICTATE_CACHE_DIR", str(tmp_path))
    args = build_parser().parse_args(["eval", "multilingual"])
    assert Path(args.out_dir) == tmp_path / "multilingual_eval"

    for argv, names in (
        (["--help"], [c.value for c in Command]),
        (["eval", "--help"], [c.value for c in EvalCommand]),
        (["cohere-pipeline", "--help"], ["--model", "--out"]),
        (["vocab", "--help"], ["learn"]),
        (["bench", "--help"], ["--json", "--baseline", "--max-regression-pct"]),
        (["tts-corpus", "--help"], ["--tts-backend", "--num-clips"]),
        (["corpus-audit", "--help"], ["--strict"]),
    ):
        with pytest.raises(SystemExit) as exit_info:
            main(argv)
        assert exit_info.value.code == 0
        out = capsys.readouterr().out
        assert all(name in out for name in names), (argv, out)
    with pytest.raises(SystemExit):
        build_parser().parse_args(["eval"])  # a suite is required


def test_no_user_home_paths_in_tracked_files() -> None:
    """No tracked file names a concrete user's home; defaults derive from Path.home() / default_cache_dir()."""
    users = "/" + "Users" + "/"  # assembled so that this file does not contain what it searches for
    home_needles = {users + getpass.getuser(), str(Path.home())}
    for needle in sorted(home_needles):
        hits = subprocess.run(["git", "grep", "-nF", needle], cwd=REPO, capture_output=True, text=True, check=False)
        if hits.returncode not in (0, 1):
            pytest.skip(f"git grep unavailable: {hits.stderr.strip()}")
        assert hits.stdout == ""

    # No tracked file outside explicit synthetic config fixtures may embed any /Users/<name> path.
    user_path_re = re.compile(re.escape(users) + r"([A-Za-z0-9][A-Za-z0-9._-]*)")
    allowed_fixture_paths = {"tests/unit/config_test.cpp": frozenset({"alice", "bob"})}
    tracked_hits = subprocess.run(
        ["git", "grep", "-nE", users + r"[A-Za-z0-9][A-Za-z0-9._-]*"],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
    )
    if tracked_hits.returncode not in (0, 1):
        pytest.skip(f"git grep unavailable: {tracked_hits.stderr.strip()}")
    unexpected: list[str] = []
    for line in tracked_hits.stdout.splitlines():
        rel_path, _, rest = line.partition(":")
        allowed_users = allowed_fixture_paths.get(rel_path, frozenset())
        matched_users = {m.group(1) for m in user_path_re.finditer(rest)}
        if not matched_users <= allowed_users:
            unexpected.append(line)
    assert unexpected == []

    # The Python sources carry no absolute /Users/... string literal at all.
    offenders: list[str] = []
    for root in ("python", "export", "scripts", "bench", "tests"):
        py_files = sorted((REPO / root).rglob("*.py"))
        assert py_files, f"expected Python sources under {root}/"
        for path in py_files:
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.startswith(users):
                    offenders.append(f"{path.relative_to(REPO)}:{node.lineno}")
    assert offenders == []


def test_fold_conformer_bn_matches_batchnorm_of_the_conv_output() -> None:
    assert NORM_EPS == 1e-5 and types.NORM_EPS is policy.NORM_EPS
    rng = np.random.default_rng(71)
    c, k, t = 12, 9, 40
    gamma = rng.normal(1.0, 0.5, c).astype(np.float32)
    beta = rng.normal(0.0, 0.5, c).astype(np.float32)
    mean = rng.normal(0.0, 0.5, c).astype(np.float32)
    var = rng.uniform(1e-4, 4.0, c).astype(np.float32)
    dw = rng.normal(0.0, 0.3, (c, k, 1)).astype(np.float32)

    folded_w, folded_b = fold_conformer_bn(gamma, beta, mean, var, dw)
    assert folded_w.dtype == folded_b.dtype == np.float32 and folded_w.shape == dw.shape and folded_b.shape == (c,)
    scale = conformer_bn_scale(gamma, var)
    assert scale.dtype == np.float32 and np.array_equal(scale, gamma / np.sqrt(var + np.float32(1e-5)))
    assert np.array_equal(folded_w, dw * scale[:, None, None]) and np.array_equal(folded_b, beta - mean * scale)

    # BN(dwconv(x)) == dwconv_folded(x) + folded_b, evaluated in float64.
    x = rng.normal(0.0, 1.0, (c, t + k - 1))
    windows = np.lib.stride_tricks.sliding_window_view(x, k, axis=1)  # [c, t, k]
    conv = np.einsum("ctk,ck->ct", windows, dw[:, :, 0].astype(np.float64))
    bn = (conv - mean[:, None]) / np.sqrt(var.astype(np.float64)[:, None] + 1e-5) * gamma[:, None] + beta[:, None]
    conv_folded = np.einsum("ctk,ck->ct", windows, folded_w[:, :, 0].astype(np.float64)) + folded_b[:, None]
    assert np.max(np.abs(bn - conv_folded)) < 1e-4

    # Any kernel layout with channels leading keeps its shape; float64 and list inputs are converted.
    w2, b2 = fold_conformer_bn(gamma.astype(np.float64), beta.tolist(), mean, var, dw.reshape(c, k))
    assert w2.shape == (c, k) and np.array_equal(w2, folded_w.reshape(c, k)) and np.array_equal(b2, folded_b)
    # Identity BatchNorm (gamma = sqrt(var + eps), zero mean and beta) leaves the kernel within one ulp.
    w_id, b_id = fold_conformer_bn(np.sqrt(var + np.float32(1e-5)), np.zeros(c), np.zeros(c), var, dw)
    assert np.allclose(w_id, dw, rtol=1e-6, atol=0.0) and not np.any(b_id)
    # eps is a parameter: var = 0 is fine with it, and exactly singular without.
    w0, _ = fold_conformer_bn(np.ones(c), beta, mean, np.zeros(c), dw)
    assert np.allclose(w0, dw / math.sqrt(1e-5), rtol=1e-6)
    with pytest.raises(ValueError, match="> 0"):
        fold_conformer_bn(gamma, beta, mean, np.zeros(c), dw, eps=0.0)


def test_fold_conformer_bn_rejects_singular_nonfinite_and_misshaped_inputs() -> None:
    c = 4
    ones = np.ones(c, dtype=np.float32)
    zeros = np.zeros(c, dtype=np.float32)
    dw = np.ones((c, 9, 1), dtype=np.float32)
    bad_var = ones.copy()
    bad_var[2] = -1e-5  # var + eps == 0
    with pytest.raises(ValueError, match="> 0"):
        fold_conformer_bn(ones, zeros, zeros, bad_var, dw)
    with pytest.raises(ValueError, match="> 0"):
        conformer_bn_scale(ones, -ones)
    for poison in (math.nan, math.inf):
        for slot in range(5):
            args = [ones.copy(), zeros.copy(), zeros.copy(), ones.copy(), dw.copy()]
            args[slot].flat[0] = poison
            with pytest.raises(ValueError):
                fold_conformer_bn(*args)
    # Finite inputs whose product overflows FP32 are caught at the output.
    with pytest.raises(ValueError, match="non-finite"):
        fold_conformer_bn(np.full(c, 1e30, dtype=np.float32), zeros, zeros, ones, np.full((c, 9, 1), 1e30))
    with pytest.raises(ValueError, match="overflows"):
        conformer_bn_scale(np.full(c, 3e38, dtype=np.float32), np.full(c, 1e-30, dtype=np.float32), eps=0.0)
    with pytest.raises(ValueError):
        fold_conformer_bn(ones, zeros, zeros, ones, np.ones((c + 1, 9, 1), dtype=np.float32))
    with pytest.raises(ValueError):
        fold_conformer_bn(ones, zeros[:-1], zeros, ones, dw)
    with pytest.raises(ValueError):
        fold_conformer_bn(ones, zeros, zeros, ones[:-1], dw)
    with pytest.raises(ValueError):
        conformer_bn_scale(np.ones((2, 2)), np.ones((2, 2)))
