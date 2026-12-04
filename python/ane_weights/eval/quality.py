"""Disturbed & live-streaming speech evaluation suite for ane-dictate (``ane-weights eval quality``).

Measures offline (`batch`) vs 200 ms simulated streaming (`live`) transcription quality across:
  1. Real human speech (`clean_human`, LibriSpeech validation subset when provided)
  2. Multi-voice dictation speech (`clean_dictation`)
  3. Mid-sentence clause pauses with realistic breath inhalations & clicks (`clause_pauses_breaths`)
  4. 12 dB SNR HVAC pink noise + 60 Hz hum + DC offset (`noisy_snr12_dc`)
  5. Synthetic room impulse response RT60 = 0.45 s (`reverb_rt60_450ms`)
  6. Loud-to-quiet speaker dropoff (`quiet_dropoff`, -16 dBFS -> -34 dBFS)
  7. Pure non-speech disturbances (`nonspeech_disturbances`, ground truth = "")

Reports exact word-level WER and character-level CER (raw and canonical ITN), technical-token recall, punctuation
F1, streaming commit lag, confidence calibration (ECE), spurious mid-sentence period+capital breaks, non-speech
hallucinated words, real-time factor, and active encoder duty cycle (%).

The synthesized suite is cached under ``~/.cache/ane-dictate/eval_quality_v1/<hash>`` (``--no-cache`` builds it in
a temporary directory, ``--rebuild`` replaces the cached copy). When both modes of one backend and precision are
asked for, they share the model load of a single ``eval-stream --mode both`` run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pathlib
import platform
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import scipy
from scipy.signal import butter, fftconvolve, sosfilt

from ane_weights import asr_metrics, audio
from ane_weights.audio import pink_noise, read_wav_f32, synthesize_say, write_wav_f32
from ane_weights.policy import default_cache_dir, default_model_dir
from ane_weights.types import RATE

CLI_DESCRIPTION = "Disturbed & live-streaming speech quality suite (batch vs live WER, CER, lag, ECE) via eval-stream"
CACHE_VERSION = "eval_quality_v1"
DEFAULT_CACHE_DIR = str(default_cache_dir() / CACHE_VERSION)
SUITE_MANIFEST = "suite.json"
HUMAN_CLIPS = 8
DEFAULT_HUMAN = str(default_cache_dir() / "librispeech_human")
DEFAULT_CONFIGS: tuple[str, ...] = (
    "parakeet-ane:q8:batch",
    "parakeet-ane:q8:live",
    "parakeet-ane:fp16:batch",
    "parakeet-ane:fp16:live",
    "parakeet-mlx:fp16:batch",
)

DICTATION_CLAUSES = [
    (
        "Samantha",
        "I have been using local dictation for a while, and the quality should be much cleaner across pauses.",
    ),
    (
        "Daniel",
        "When we inspect the audio pipeline from first principles, every buffer boundary matters for accuracy.",
    ),
    (
        "Samantha",
        "Maybe this floating indicator can stay completely steady while words appear smoothly at the cursor.",
    ),
    (
        "Daniel",
        "Let us check whether streaming inference works cleanly with background fan noise and quiet trailing words.",
    ),
]

PAUSE_SENTENCES = [
    (
        "Samantha",
        [
            "I have been using this dictation tool for a while",
            "and I think the streaming buffer resets too early",
            "whenever someone pauses to breathe mid sentence.",
        ],
        "I have been using this dictation tool for a while and I think the streaming buffer resets too early "
        "whenever someone pauses to breathe mid sentence.",
    ),
    (
        "Daniel",
        [
            "We need to inspect the whole audio pipeline carefully",
            "check the normalization math on short buffers",
            "and evaluate real speech with realistic room disturbances.",
        ],
        "We need to inspect the whole audio pipeline carefully check the normalization math on short buffers "
        "and evaluate real speech with realistic room disturbances.",
    ),
    (
        "Samantha",
        [
            "The floating status pill on the screen",
            "should never jump horizontally from left to right",
            "while waiting for the next spoken phrase.",
        ],
        "The floating status pill on the screen should never jump horizontally from left to right "
        "while waiting for the next spoken phrase.",
    ),
]


def trim_edges(x: np.ndarray, thresh: float = 0.005) -> np.ndarray:
    idx = np.where(np.abs(x) > thresh)[0]
    if len(idx) == 0:
        return x
    lo = max(0, int(idx[0]) - int(0.08 * RATE))
    hi = min(len(x), int(idx[-1]) + int(0.08 * RATE))
    return x[lo:hi]


def make_breath(rng: np.random.Generator, dur_s: float = 0.24, rms: float = 0.032) -> np.ndarray:
    n = int(dur_s * RATE)
    p = pink_noise(rng, n)
    sos = butter(3, [140.0, 900.0], btype="bandpass", fs=RATE, output="sos")
    b = sosfilt(sos, p).astype(np.float32)
    env = np.maximum(np.sin(np.pi * np.arange(n, dtype=np.float64) / max(n - 1, 1)), 0.0).astype(np.float32) ** 1.4
    b *= env
    cur = float(np.sqrt(np.mean(b**2) + 1e-12))
    return (b * (rms / cur)).astype(np.float32)


def make_nasal_murmur(dur_s: float = 0.26, f0: float = 145.0, rms: float = 0.028) -> np.ndarray:
    n = int(dur_s * RATE)
    t = np.arange(n, dtype=np.float32) / RATE
    sig = sum((1.0 / (k**1.4)) * np.sin(2.0 * math.pi * k * f0 * t) for k in range(1, 7))
    sos = butter(2, [100.0, 500.0], btype="bandpass", fs=RATE, output="sos")
    m = sosfilt(sos, sig).astype(np.float32)
    env = np.sin(np.pi * np.arange(n, dtype=np.float32) / max(n - 1, 1))
    m *= env
    cur = float(np.sqrt(np.mean(m**2) + 1e-12))
    return (m * (rms / cur)).astype(np.float32)


def make_click(rng: np.random.Generator, dur_s: float = 0.015, peak: float = 0.06) -> np.ndarray:
    n = int(dur_s * RATE)
    t = np.arange(n, dtype=np.float32) / RATE
    c = rng.standard_normal(n).astype(np.float32) * np.exp(-t / 0.003)
    c *= peak / max(float(np.max(np.abs(c))), 1e-6)
    return c


def apply_snr_noise_dc(rng: np.random.Generator, x: np.ndarray, snr_db: float = 12.0, dc: float = 0.015) -> np.ndarray:
    sig_rms = float(np.sqrt(np.mean(x**2) + 1e-12))
    t = np.arange(len(x), dtype=np.float32) / RATE
    n = 0.85 * pink_noise(rng, len(x)) + 0.15 * np.sin(2.0 * math.pi * 60.0 * t).astype(np.float32)
    n_rms = float(np.sqrt(np.mean(n**2) + 1e-12))
    target_n_rms = sig_rms / (10.0 ** (snr_db / 20.0))
    y = x + n * (target_n_rms / n_rms) + dc
    return np.clip(y, -0.98, 0.98).astype(np.float32)


def apply_reverb(rng: np.random.Generator, x: np.ndarray, rt60: float = 0.45) -> np.ndarray:
    n_ir = int(rt60 * RATE)
    t = np.arange(n_ir, dtype=np.float32) / RATE
    ir = np.zeros(n_ir, dtype=np.float32)
    ir[0] = 1.0
    for delay_ms, amp in ((11, 0.35), (23, 0.24), (37, 0.16), (53, 0.11)):
        ir[int(delay_ms * RATE / 1000)] += amp
    decay = np.exp(-6.9078 * t / rt60).astype(np.float32)
    tail_idx = int(0.02 * RATE)
    ir[tail_idx:] += 0.14 * rng.standard_normal(n_ir - tail_idx).astype(np.float32) * decay[tail_idx:]
    y = fftconvolve(x, ir, mode="full")[: len(x)].astype(np.float32)
    y *= float(np.sqrt(np.mean(x**2) + 1e-12) / np.sqrt(np.mean(y**2) + 1e-12))
    return np.clip(y, -0.98, 0.98).astype(np.float32)


def human_entries(human_dir: pathlib.Path | None) -> list[tuple[dict, pathlib.Path]]:
    """The LibriSpeech manifest entries the suite uses, each with the path of its WAV."""
    if not human_dir or not (human_dir / "manifest.json").exists():
        return []
    entries = []
    for entry in json.loads((human_dir / "manifest.json").read_text())[:HUMAN_CLIPS]:
        wav_path = pathlib.Path(entry["wav"])
        if not wav_path.is_absolute() and not wav_path.is_file():
            wav_path = human_dir / wav_path
        entries.append((entry, wav_path))
    return entries


def suite_fingerprint(human_dir: pathlib.Path | None) -> str:
    """Hash of everything the suite's WAVs are a function of.

    That is this module (prompts, seed and signal processing) and ``ane_weights.audio`` (``say``, WAV I/O and pink
    noise), the human clips, and what renders the audio: the macOS release behind ``say`` and the NumPy / SciPy
    versions behind the noise and filters.
    """
    h = hashlib.sha256()
    for part in (CACHE_VERSION, platform.mac_ver()[0], np.__version__, scipy.__version__):
        h.update(part.encode() + b"\0")
    for source in (__file__, audio.__file__):
        h.update(pathlib.Path(source).read_bytes() + b"\0")
    for entry, wav_path in human_entries(human_dir):
        h.update(json.dumps(entry, sort_keys=True).encode() + b"\0")
        h.update(hashlib.sha256(wav_path.read_bytes()).digest())
    return h.hexdigest()[:24]


def load_cached_suite(suite_dir: pathlib.Path) -> list[dict] | None:
    """The items of a complete cached suite with absolute WAV paths, or None if it is missing or incomplete."""
    manifest = suite_dir / SUITE_MANIFEST
    if not manifest.is_file():
        return None
    items = [{**item, "wav": str(suite_dir / item["wav"])} for item in json.loads(manifest.read_text())]
    return items if all(pathlib.Path(item["wav"]).is_file() for item in items) else None


def cached_suite(cache_root: pathlib.Path, human_dir: pathlib.Path | None, *, rebuild: bool = False) -> list[dict]:
    """Returns the suite cached under ``cache_root/<fingerprint>``, synthesizing it first if needed or asked.

    The suite is built in a sibling directory and renamed into place, so a reader never sees half of it and an
    interrupted build leaves no entry behind.
    """
    suite_dir = cache_root / suite_fingerprint(human_dir)
    if not rebuild:
        items = load_cached_suite(suite_dir)
        if items is not None:
            return items
    cache_root.mkdir(parents=True, exist_ok=True)
    staging = pathlib.Path(tempfile.mkdtemp(prefix=f".{suite_dir.name}.", dir=cache_root))
    try:
        items = build_suite(staging, human_dir)
        for scratch in staging.glob("_*.wav"):  # the raw `say` renderings the clips were cut from
            scratch.unlink()
        named = [{**item, "wav": pathlib.Path(item["wav"]).name} for item in items]
        (staging / SUITE_MANIFEST).write_text(json.dumps(named, indent=2))
        if suite_dir.exists():
            shutil.rmtree(suite_dir)
        try:
            os.replace(staging, suite_dir)
        except OSError:  # another run renamed its build of the same suite into place first
            if load_cached_suite(suite_dir) is None:
                raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    items = load_cached_suite(suite_dir)
    if items is None:
        raise RuntimeError(f"suite cache {suite_dir} is incomplete right after it was built")
    return items


def build_suite(tmp_dir: pathlib.Path, human_dir: pathlib.Path | None) -> list[dict]:
    rng = np.random.default_rng(20261203)
    items: list[dict] = []

    def add(cat: str, name: str, audio: np.ndarray, ref: str) -> None:
        wav_path = tmp_dir / f"{cat}__{name}.wav"
        write_wav_f32(wav_path, audio)
        items.append({"category": cat, "name": name, "wav": str(wav_path), "ref": ref})

    # 1. Clean real human speech (LibriSpeech subset if available)
    human_clips = []
    for entry, wav_path in human_entries(human_dir):
        x = read_wav_f32(wav_path)
        # Pad with 0.35 s quiet room floor on each side like real mic recordings
        room = 0.002 * pink_noise(rng, int(0.35 * RATE))
        padded = np.concatenate([room, x, room])
        add("clean_human", entry["id"], padded, entry["ref"])
        human_clips.append((entry["id"], x, entry["ref"]))

    # 2. Clean multi-voice dictation speech
    dict_clips = []
    for idx, (voice, text) in enumerate(DICTATION_CLAUSES):
        raw = synthesize_say(text, tmp_dir / f"_raw_{idx}.wav", voice)
        x = trim_edges(raw)
        room = 0.002 * pink_noise(rng, int(0.35 * RATE))
        add("clean_dictation", f"dict_{idx}", np.concatenate([room, x, room]), text)
        dict_clips.append((f"dict_{idx}", x, text))

    # 3. Clause pauses with breaths & lip clicks (550 ms & 800 ms pauses)
    for idx, (voice, clauses, full_ref) in enumerate(PAUSE_SENTENCES):
        parts = [0.002 * pink_noise(rng, int(0.3 * RATE))]
        for c_i, clause in enumerate(clauses):
            c_wav = trim_edges(synthesize_say(clause, tmp_dir / f"_pause_{idx}_{c_i}.wav", voice))
            parts.append(c_wav)
            if c_i + 1 < len(clauses):
                pause_ms = 550 if c_i == 0 else 800
                gap = 0.003 * pink_noise(rng, int(pause_ms * RATE / 1000))
                breath = make_breath(rng, dur_s=0.22, rms=0.030)
                at = int(0.18 * RATE)
                gap[at : at + len(breath)] += breath
                if c_i == 1:
                    clk = make_click(rng, dur_s=0.014, peak=0.045)
                    gap[int(0.55 * RATE) : int(0.55 * RATE) + len(clk)] += clk
                parts.append(gap)
        parts.append(0.002 * pink_noise(rng, int(0.6 * RATE)))
        add("clause_pauses_breaths", f"pause_{idx}", np.concatenate(parts), full_ref)

    # 4. Noisy 12 dB SNR HVAC + 60 Hz hum + DC offset
    base_pool = (human_clips[:4] if human_clips else []) + dict_clips[:3]
    for name, x, ref in base_pool:
        pad = np.zeros(int(0.35 * RATE), np.float32)
        noisy = apply_snr_noise_dc(rng, np.concatenate([pad, x, pad]), snr_db=12.0, dc=0.015)
        add("noisy_snr12_dc", name, noisy, ref)

    # 5. Reverb RT60 = 0.45 s
    for name, x, ref in base_pool:
        rev = apply_reverb(rng, x, rt60=0.45)
        room = 0.002 * pink_noise(rng, int(0.35 * RATE))
        add("reverb_rt60_450ms", name, np.concatenate([room, rev, room]), ref)

    # 6. Quiet dropoff (-16 dBFS first half -> -34 dBFS second half) + 500 ms tail
    for idx, (voice, text) in enumerate(DICTATION_CLAUSES[:3]):
        x = trim_edges(synthesize_say(text, tmp_dir / f"_drop_{idx}.wav", voice))
        x = x * (0.16 / max(float(np.sqrt(np.mean(x**2))), 1e-6))
        mid = len(x) // 2
        ramp = np.ones(len(x), dtype=np.float32)
        fade = np.linspace(1.0, 0.14, min(int(0.3 * RATE), len(x) - mid), dtype=np.float32)
        ramp[mid : mid + len(fade)] = fade
        ramp[mid + len(fade) :] = 0.14
        add("quiet_dropoff", f"drop_{idx}", np.concatenate([x * ramp, 0.0015 * pink_noise(rng, int(0.6 * RATE))]), text)

    # 7. Pure non-speech disturbances (ground truth = "")
    ns1 = 0.012 * pink_noise(rng, 8 * RATE) + 0.015  # -38 dBFS rumble + DC
    for t_s in (0.6, 2.3, 4.4, 6.2):
        b = make_breath(rng, dur_s=0.25, rms=0.035)
        ns1[int(t_s * RATE) : int(t_s * RATE) + len(b)] += b
    add("nonspeech_disturbances", "breaths_rumble_dc", np.clip(ns1, -0.98, 0.98), "")

    ns2 = 0.004 * pink_noise(rng, 7 * RATE)
    for t_s in (0.5, 2.1, 3.8, 5.4):
        m = make_nasal_murmur(dur_s=0.24, f0=145.0, rms=0.028)
        ns2[int(t_s * RATE) : int(t_s * RATE) + len(m)] += m
    for t_s in (1.3, 3.0, 4.7):
        clk = make_click(rng, dur_s=0.015, peak=0.07)
        ns2[int(t_s * RATE) : int(t_s * RATE) + len(clk)] += clk
    add("nonspeech_disturbances", "clicks_murmurs", np.clip(ns2, -0.98, 0.98), "")

    return items


def run_eval(
    binary: str, model: str, backend: str, precision: str, modes: tuple[str, ...], items: list[dict]
) -> dict[str, list[dict]]:
    """Runs eval-stream once for all `modes` of one model and returns the scored rows of each mode."""
    wavs = [it["wav"] for it in items]
    mode_arg = asr_metrics.mode_argument(modes)
    cmd = [binary, "--backend", backend, "--precision", precision, "--model", model, "--mode", mode_arg, *wavs]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed ({proc.returncode}): {proc.stderr}")
    parsed = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    rows = asr_metrics.split_rows_by_mode(parsed, modes)
    return {mode: asr_metrics.score_rows(items, rows[mode]) for mode in modes}


def evaluate(binary: str, model: str, configs: list[tuple[str, str, str, str]], items: list[dict]) -> dict:
    results = {}
    runs = {(backend, precision): modes for backend, precision, modes in asr_metrics.plan_runs(c[1:] for c in configs)}
    scored: dict[tuple[str, str, str], list[dict]] = {}
    for cfg, backend, precision, mode in configs:
        if (backend, precision, mode) not in scored:  # the first config of a model runs all of its modes
            by_mode = run_eval(binary, model, backend, precision, runs[backend, precision], items)
            scored.update({(backend, precision, m): rows for m, rows in by_mode.items()})
        rows = scored[backend, precision, mode]
        s = asr_metrics.summarize(rows)
        results[cfg] = s
        print(asr_metrics.format_wer_table(cfg, s))
        if s["nonspeech_hallucinated_words"] > 0:
            for r in rows:
                if r["category"] == "nonspeech_disturbances" and r["hyp"]:
                    print(f"  [NonSpeech {r['name']}]: {r['hyp']!r}")
        for r in rows:
            if r["category"] == "clause_pauses_breaths":
                print(f"  [Pause {r['name']}]: {r['hyp']!r}")
    return results


def add_quality_arguments(parser: argparse.ArgumentParser) -> None:
    """Arguments of `ane-weights eval quality`."""
    parser.add_argument("--binary", default="./build/eval-stream", help="Path to eval-stream binary")
    parser.add_argument("--model", default=str(default_model_dir()), help="Parakeet model directory")
    parser.add_argument("--human-dir", default=DEFAULT_HUMAN, help="LibriSpeech manifest.json and WAVs (optional)")
    parser.add_argument(
        "--configs", nargs="+", default=list(DEFAULT_CONFIGS), help="backend:precision:mode triples to evaluate"
    )
    parser.add_argument("--json", default=None, help="Optional output path for structured JSON evaluation results")
    parser.add_argument("--cache-dir", default=DEFAULT_CACHE_DIR, help="Where synthesized suites are cached by hash")
    cache = parser.add_mutually_exclusive_group()
    cache.add_argument("--no-cache", action="store_true", help="Synthesize the suite into a temporary directory")
    cache.add_argument(
        "--rebuild", action="store_true", help="Synthesize the suite again and replace its cached copy"
    )


def run_quality_args(args: argparse.Namespace) -> int:
    """Runs the suite described by parsed `add_quality_arguments` arguments; 2 on a usage error."""
    try:
        configs = [(cfg, *asr_metrics.parse_config(cfg)) for cfg in args.configs]
    except ValueError as error:
        print(f"[eval quality] {error}", file=sys.stderr)
        return 2
    if not os.path.exists(args.binary):
        print(f"[eval quality] binary not found: {args.binary}", file=sys.stderr)
        return 2

    human_dir = pathlib.Path(args.human_dir) if args.human_dir and os.path.exists(args.human_dir) else None
    if args.no_cache:
        with tempfile.TemporaryDirectory() as tmp:
            results = evaluate(args.binary, args.model, configs, build_suite(pathlib.Path(tmp), human_dir))
    else:
        items = cached_suite(pathlib.Path(args.cache_dir), human_dir, rebuild=args.rebuild)
        results = evaluate(args.binary, args.model, configs, items)

    if args.json:
        pathlib.Path(args.json).write_text(json.dumps(results, indent=2))
        print(f"\nSaved full JSON results to {args.json}")
    return 0
