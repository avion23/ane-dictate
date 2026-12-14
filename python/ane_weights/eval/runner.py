"""Canonical subprocess runner for `eval-stream` JSONL invocations shared across all evaluation suites."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ane_weights import asr_metrics


def invoke_eval_stream(
    binary: str | Path,
    model: str | Path,
    backend: str,
    precision: str,
    modes: Sequence[str],
    wavs: Sequence[str | Path],
    *,
    lang: str | None = None,
    vocab_path: str | Path | None = None,
    verbatim: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    """Executes `eval-stream` once across `modes` and `wavs`, returning paired raw JSONL rows per mode."""
    wav_strs = [str(w) for w in wavs]
    if not wav_strs:
        return {m: [] for m in modes}
    mode_arg = asr_metrics.mode_argument(modes)
    cmd = [
        str(binary),
        "--backend",
        backend,
        "--precision",
        precision,
        "--model",
        str(model),
        "--mode",
        mode_arg,
    ]
    if lang:
        cmd.extend(["--lang", lang])
    if vocab_path is not None:
        cmd.extend(["--vocab", str(vocab_path)])
    if verbatim:
        cmd.append("--verbatim")
    cmd.extend(wav_strs)

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed ({proc.returncode}): {proc.stderr.strip()}")
    parsed = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    by_mode = asr_metrics.split_rows_by_mode(parsed, modes)
    items = [{"wav": w} for w in wav_strs]
    for mode in modes:
        asr_metrics.pair_rows(items, by_mode[mode])
    return by_mode


__all__ = ["invoke_eval_stream"]
