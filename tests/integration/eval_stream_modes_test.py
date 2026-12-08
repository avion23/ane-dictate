#!/usr/bin/env python3
"""eval-stream --mode contract: the option parser, and (given a model) that one load serves every mode.

usage: eval_stream_modes_test.py cli EVAL_STREAM
       eval_stream_modes_test.py modes EVAL_STREAM SPEECH_WAV [MODEL_DIR]

``modes`` exits 77 (skipped) when MODEL_DIR holds no Parakeet model. It needs only the standard library.
"""

import json
import pathlib
import random
import struct
import subprocess
import sys
import tempfile
import wave

SKIPPED = 77
DEFAULT_MODEL = pathlib.Path.home() / "Library/Application Support/ane-dictate/parakeet"


def run(binary: str, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run([binary, *args], capture_output=True, text=True)


def check(ok: bool, what: str) -> None:
    if not ok:
        raise SystemExit(f"failed: {what}")


def test_cli(binary: str) -> None:
    for mode, message in (
        ("stream", "mode must be batch, live, both"),
        ("", "mode must be batch, live, both"),
        ("batch,", "mode must be batch, live, both"),
        ("batch,batch", "mode listed twice: batch"),
        ("both,live", "mode must be batch, live, both"),
    ):
        proc = run(binary, "--model", "/nonexistent", "--mode", mode, "clip.wav")
        check(proc.returncode == 1 and message in proc.stderr, f"--mode {mode!r} is rejected: {proc.stderr!r}")
    # A valid mode list gets past the parser: without a WAV the usage is printed, with one the model is missing.
    for mode in ("batch", "live", "both", "batch,live", "live,batch"):
        proc = run(binary, "--model", "/nonexistent", "--mode", mode)
        check(proc.returncode == 2 and "batch|live|both|batch,live" in proc.stderr, f"--mode {mode} parses")
    proc = run(binary, "--model", "/nonexistent", "--mode", "both", "clip.wav")
    check(proc.returncode == 1 and "mode must" not in proc.stderr, f"--mode both reaches the model: {proc.stderr!r}")


def write_noise(path: pathlib.Path, seconds: float, rms: float) -> None:
    rng = random.Random(7)
    pcm = [max(-32768, min(32767, int(rng.gauss(0.0, rms) * 32767))) for _ in range(int(16000 * seconds))]
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(struct.pack(f"<{len(pcm)}h", *pcm))


def rows_of(proc: subprocess.CompletedProcess) -> list[dict]:
    check(proc.returncode == 0, f"eval-stream exits 0: {proc.stderr}")
    return [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]


def stable(row: dict) -> dict:
    """What two runs of the same clip and mode must agree on; confidences are compared separately."""
    keys = ("wav", "mode", "audio_s", "eval_count", "tick_count", "text", "word_lags_ms")
    return {key: row[key] for key in keys}


def check_schema(row: dict) -> None:
    words = row["text"].split()
    check(len(row["word_confs"]) == len(words) == len(row["word_lags_ms"]), "one confidence and lag per word")
    check(all(c is None or 0.0 <= c <= 1.0 for c in row["word_confs"]), "confidences lie in [0, 1]")
    check(row["wall_ms"] >= row["total_ms"] >= 0.0, "wall time covers the model time")
    lags = [lag for lag in row["word_lags_ms"] if lag is not None]
    check(all(lag >= 0.0 for lag in lags), "commit lags are not negative")
    if row["mode"] == "batch" or not lags:
        check(not lags or row["mode"] == "live", "batch rows carry no commit lag")
        check(row["mean_commit_lag_ms"] is None and row["p90_commit_lag_ms"] is None, "no lag statistics without lags")
    else:
        check(abs(row["mean_commit_lag_ms"] - sum(lags) / len(lags)) <= 0.06, "mean commit lag")
        check(row["p90_commit_lag_ms"] == sorted(lags)[(9 * len(lags) + 9) // 10 - 1], "nearest-rank p90 commit lag")


def test_modes(binary: str, speech_wav: str, model_dir: pathlib.Path) -> int:
    if any((model_dir / "coreml_q4" / name).is_dir() for name in ("encoder.mlmodelc", "encoder_t112.mlmodelc")):
        backend, precision = "parakeet-coreml", "q4"
    elif any((model_dir / "coreml_q8" / name).is_dir() for name in ("encoder.mlmodelc", "encoder_t112.mlmodelc")):
        backend, precision = "parakeet-coreml", "q8"
    elif (model_dir / "model.safetensors").is_file():
        backend, precision = "parakeet-ane", "q8"
    else:
        print(f"skipped: no Parakeet model in {model_dir}")
        return SKIPPED
    with tempfile.TemporaryDirectory() as tmp:
        noise = pathlib.Path(tmp) / "noise.wav"
        write_noise(noise, 2.0, 0.002)
        wavs = [speech_wav, str(noise)]
        base = [binary, "--backend", backend, "--precision", precision, "--model", str(model_dir)]
        by_mode = {mode: rows_of(run(*base, "--mode", mode, *wavs)) for mode in ("batch", "live")}
        both = rows_of(run(*base, "--mode", "both", *wavs))
        swapped = rows_of(run(*base, "--mode", "live,batch", *wavs))
        default = rows_of(run(*base, *wavs))

    for mode, rows in by_mode.items():
        check([(r["wav"], r["mode"]) for r in rows] == [(w, mode) for w in wavs], f"--mode {mode}: one row per clip")
    check([stable(r) for r in default] == [stable(r) for r in by_mode["live"]], "the default mode is live")
    expected = [by_mode[mode][i] for i in range(len(wavs)) for mode in ("batch", "live")]
    check([stable(r) for r in both] == [stable(r) for r in expected], "--mode both: batch then live row of each clip")
    expected_swapped = [by_mode[mode][i] for i in range(len(wavs)) for mode in ("live", "batch")]
    check([stable(r) for r in swapped] == [stable(r) for r in expected_swapped], "--mode live,batch keeps its order")
    for got, want in zip(both, expected, strict=True):
        check_schema(got)
        check(
            all((a is None) == (b is None) and (a is None or abs(a - b) <= 2e-3)
                for a, b in zip(got["word_confs"], want["word_confs"], strict=True)),
            "--mode both: the confidences of a single-mode run",
        )
    speech_batch, speech_live = both[0], both[1]
    check(len(speech_batch["text"].split()) >= 5, f"the speech clip is transcribed: {speech_batch['text']!r}")
    check(any(c is not None for c in speech_batch["word_confs"]), "batch words carry confidences")
    check(speech_live["mean_commit_lag_ms"] is not None, "live words carry commit lags")
    check(both[2]["text"] == "" and both[3]["text"] == "", "the noise clip stays empty")
    return 0


def main() -> int:
    if len(sys.argv) == 3 and sys.argv[1] == "cli":
        test_cli(sys.argv[2])
        return 0
    if len(sys.argv) in (4, 5) and sys.argv[1] == "modes":
        return test_modes(sys.argv[2], sys.argv[3], pathlib.Path(sys.argv[4]) if len(sys.argv) == 5 else DEFAULT_MODEL)
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
