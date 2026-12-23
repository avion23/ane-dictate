"""Tests for the cache-directory policy and path hygiene."""

from __future__ import annotations

import ast
import getpass
import re
import subprocess
from pathlib import Path

import pytest

from ane_weights.policy import default_cache_dir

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
