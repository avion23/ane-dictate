#!/usr/bin/env python3
"""End-to-end UI + AppKit HUD integration test for ane-dictate.

Runs e2e-ui-harness on tests/fixtures/sample_en.wav against the local Parakeet
ANE model, verifies the real AppKit AneHudPanel (300.0 x 38.0 pt) and transcript,
and runs --accessibility (returning 77 if Accessibility permission is not granted).

Exits 77 (skipped) when the Parakeet ANE model or Accessibility permission is absent. Standard library only.
"""

import argparse
import json
import pathlib
import subprocess
import sys

SKIPPED = 77
DEFAULT_MODEL = pathlib.Path.home() / "Library/Application Support/ane-dictate/parakeet"
DEFAULT_WAV = pathlib.Path(__file__).resolve().parents[2] / "tests/fixtures/sample_en.wav"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--harness", required=True, help="Path to e2e-ui-harness executable")
    ap.add_argument("--model", default=str(DEFAULT_MODEL), help="Path to Parakeet model directory")
    ap.add_argument("--wav", default=str(DEFAULT_WAV), help="Path to 16 kHz mono WAV clip")
    ap.add_argument("--vocab", default=None, help="Optional custom vocabulary file")
    args = ap.parse_args()

    harness = pathlib.Path(args.harness)
    if not harness.is_file():
        print(f"failed: no e2e-ui-harness at {harness}", file=sys.stderr)
        return 1

    model = pathlib.Path(args.model)
    has_coreml = any(
        (model / sub / name).is_dir()
        for sub in ("coreml_q4", "coreml_q8")
        for name in ("encoder.mlmodelc", "encoder_t112.mlmodelc")
    )
    if not (has_coreml or (model / "model.safetensors").is_file()):
        print(f"skipped: no Parakeet ANE/CoreML model in {model}")
        return SKIPPED

    wav = pathlib.Path(args.wav)
    if not wav.is_file():
        print(f"failed: missing WAV fixture at {wav}", file=sys.stderr)
        return 1

    cmd = [str(harness), "--model", str(model), "--wav", str(wav)]
    if args.vocab:
        cmd.extend(["--vocab", args.vocab])

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        print(f"failed: e2e-ui-harness exited {proc.returncode}:\n{proc.stderr}", file=sys.stderr)
        return 1

    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    if len(lines) != 1:
        print(f"failed: expected 1 JSON line from e2e-ui-harness, got {len(lines)}:\n{proc.stdout}", file=sys.stderr)
        return 1

    try:
        summary = json.loads(lines[0])
    except json.JSONDecodeError as exc:
        print(f"failed: invalid JSON from e2e-ui-harness: {exc}\n{lines[0]}", file=sys.stderr)
        return 1

    if summary.get("ok") is not True:
        print(f"failed: ok != True in {summary}", file=sys.stderr)
        return 1
    if summary.get("hud_width") != 300.0 or summary.get("hud_height") != 38.0:
        print(f"failed: expected 300.0 x 38.0 HUD, got {summary.get('hud_width')} x {summary.get('hud_height')}",
              file=sys.stderr)
        return 1
    if not isinstance(summary.get("ticks"), int) or summary["ticks"] <= 0:
        print(f"failed: expected positive ticks count, got {summary.get('ticks')}", file=sys.stderr)
        return 1
    if not isinstance(summary.get("word_commits"), int) or summary["word_commits"] <= 0:
        print(f"failed: expected positive word_commits count, got {summary.get('word_commits')}", file=sys.stderr)
        return 1

    transcript = summary.get("text", "")
    if "quilter" not in transcript.lower():
        print(f"failed: 'quilter' not found in lowercase transcript: {transcript!r}", file=sys.stderr)
        return 1

    print(
        f"hud: ok (300.0 x 38.0, ticks={summary['ticks']}, word_commits={summary['word_commits']}, "
        f"text={transcript!r})"
    )

    ax_proc = subprocess.run([str(harness), "--accessibility"], capture_output=True, text=True)
    if ax_proc.returncode == SKIPPED:
        msg = ax_proc.stdout.strip() or ax_proc.stderr.strip() or "skipped: Accessibility permission not granted"
        print(f"accessibility: {msg}")
        return SKIPPED
    elif ax_proc.returncode != 0:
        print(f"failed: e2e-ui-harness --accessibility exited {ax_proc.returncode}:\n{ax_proc.stdout}{ax_proc.stderr}",
              file=sys.stderr)
        return 1
    else:
        print(f"accessibility: {ax_proc.stdout.strip()}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
