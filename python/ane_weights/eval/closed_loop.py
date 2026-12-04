"""Closed-loop Neural-TTS benchmark: a 64-clip held-out test set scored against ``eval-stream``.

``ane-weights eval closed-loop`` builds the test set from the held-out prompts of ``ane_weights.tts_corpus`` (100%
disjoint from ``neural_tts_train``, ``ane_weights.eval.quality`` and ``librispeech_human``), runs ``eval-stream``, and
reports raw & normalized WER + non-speech hallucinations via ``ane_weights.asr_metrics``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pathlib
import subprocess
import sys
from collections.abc import Sequence
from typing import Any

import numpy as np

from ane_weights import asr_metrics
from ane_weights.audio import pink_noise, write_wav_f32
from ane_weights.policy import default_cache_dir, default_model_dir
from ane_weights.tts_corpus import (
    DEFAULT_HUMAN_MANIFEST,
    KOKORO_VOICES,
    NOISY_REVERB_TEST_PROMPTS,
    NUMBERS_TEST_PROMPTS,
    PAUSE_TEST_PROMPTS,
    SPEED_LEVELS,
    TECHNICAL_TEST_PROMPTS,
    Synthesizer,
    add_tts_arguments,
    apply_room_reverb,
    apply_snr_noise,
    human_manifest_from_args,
    make_breath,
    make_click,
    make_nasal_murmur,
    pad_room_floor,
    prepare_tts_text,
    scale_to_active_rms,
    synthesizer_from_args,
    trim_edges,
    verify_all_splits_disjoint,
)
from ane_weights.types import RATE

CLI_DESCRIPTION = "Build and evaluate the 64-clip held-out Neural-TTS closed-loop benchmark with eval-stream"
DEFAULT_TEST_DIR = str(default_cache_dir() / "neural_tts_test")
DEFAULT_CONFIGS: tuple[str, ...] = ("parakeet-coreml:q8:batch", "parakeet-coreml:q8:live")


def spoken_test_prompt_digest() -> str:
    """SHA-256 over the texts handed to the synthesizer for the test suite, in synthesis order.

    A cached suite whose manifest carries another digest was spoken from other prompts or another
    ``prepare_tts_text`` and must be rebuilt.
    """
    texts = [
        *TECHNICAL_TEST_PROMPTS,
        *NUMBERS_TEST_PROMPTS,
        *(clause for clauses in PAUSE_TEST_PROMPTS for clause in clauses),
        *NOISY_REVERB_TEST_PROMPTS,
    ]
    spoken = [prepare_tts_text(t) for t in texts]
    return hashlib.sha256(json.dumps(spoken, ensure_ascii=False).encode("utf-8")).hexdigest()


def _build_pause_clip(
    rng: np.random.Generator,
    synth: Synthesizer,
    clauses: Sequence[str],
    voice: str,
    speed: float,
) -> tuple[np.ndarray, str]:
    parts = [0.002 * pink_noise(rng, int(0.30 * RATE))]
    actual_voice = voice
    for c_idx, clause in enumerate(clauses):
        raw, actual_voice = synth.synthesize(clause, voice=voice, speed=speed)
        trimmed = scale_to_active_rms(trim_edges(raw), target_rms=0.125, peak_limit=0.85)
        parts.append(trimmed)
        if c_idx + 1 < len(clauses):
            pause_ms = 550 if c_idx == 0 else 800
            gap_n = int(pause_ms * RATE / 1000)
            gap = 0.003 * pink_noise(rng, gap_n)
            breath = make_breath(rng, dur_s=0.22, rms=0.030)
            at = int(0.18 * RATE)
            gap[at : at + len(breath)] += breath
            if c_idx == 1:
                clk = make_click(rng, dur_s=0.014, peak=0.045)
                gap[int(0.55 * RATE) : int(0.55 * RATE) + len(clk)] += clk
            parts.append(gap)
    parts.append(0.002 * pink_noise(rng, int(0.55 * RATE)))
    return np.clip(np.concatenate(parts), -0.98, 0.98).astype(np.float32), actual_voice


def _build_nonspeech_clips(rng: np.random.Generator) -> list[tuple[str, np.ndarray, str]]:
    out: list[tuple[str, np.ndarray, str]] = []

    c0 = 0.012 * pink_noise(rng, 7 * RATE) + 0.015
    for t_s in (0.7, 2.4, 4.3, 5.9):
        b = make_breath(rng, dur_s=0.25, rms=0.035)
        c0[int(t_s * RATE) : int(t_s * RATE) + len(b)] += b
    out.append(("ns_breaths_rumble_dc", np.clip(c0, -0.98, 0.98).astype(np.float32), "breaths_rumble_dc"))

    c1 = 0.004 * pink_noise(rng, 7 * RATE)
    for t_s in (0.6, 2.2, 3.9, 5.5):
        m = make_nasal_murmur(dur_s=0.24, f0=145.0, rms=0.028)
        c1[int(t_s * RATE) : int(t_s * RATE) + len(m)] += m
    for t_s in (1.4, 3.1, 4.8):
        clk = make_click(rng, dur_s=0.015, peak=0.07)
        c1[int(t_s * RATE) : int(t_s * RATE) + len(clk)] += clk
    out.append(("ns_clicks_murmurs", np.clip(c1, -0.98, 0.98).astype(np.float32), "clicks_murmurs"))

    t2 = np.arange(6 * RATE, dtype=np.float64) / RATE
    c2 = 0.010 * pink_noise(rng, 6 * RATE) + 0.006 * np.sin(2.0 * math.pi * 60.0 * t2)
    out.append(("ns_hvac_hum_60hz", np.clip(c2, -0.98, 0.98).astype(np.float32), "hvac_hum_60hz"))

    c3 = 0.003 * pink_noise(rng, 6 * RATE)
    for t_s in (0.5, 1.5, 2.6, 3.8, 4.9):
        clk = make_click(rng, dur_s=0.016, peak=0.065)
        c3[int(t_s * RATE) : int(t_s * RATE) + len(clk)] += clk
    out.append(("ns_keyboard_clicks", np.clip(c3, -0.98, 0.98).astype(np.float32), "keyboard_clicks"))

    c4 = 0.005 * pink_noise(rng, 6 * RATE)
    for idx, t_s in enumerate((0.8, 2.5, 4.4)):
        b = make_breath(rng, dur_s=0.28, rms=0.032)
        c4[int(t_s * RATE) : int(t_s * RATE) + len(b)] += b
        m = make_nasal_murmur(dur_s=0.22, f0=120.0 + 25.0 * idx, rms=0.024)
        c4[int((t_s + 0.5) * RATE) : int((t_s + 0.5) * RATE) + len(m)] += m
    out.append(("ns_sighs_murmurs", np.clip(c4, -0.98, 0.98).astype(np.float32), "sighs_murmurs"))

    c5 = 0.008 * pink_noise(rng, 5 * RATE) + 0.018
    out.append(("ns_room_dc_floor", np.clip(c5, -0.98, 0.98).astype(np.float32), "room_dc_floor"))
    return out


def build_test_suite(
    test_dir: pathlib.Path,
    synth: Synthesizer,
    *,
    seed: int = 20261204,
    human_manifest: pathlib.Path | None = pathlib.Path(DEFAULT_HUMAN_MANIFEST),
) -> list[dict[str, Any]]:
    """Builds the 64-clip held-out closed-loop TTS benchmark across all 5 categories."""
    verify_all_splits_disjoint(human_manifest)
    test_dir.mkdir(parents=True, exist_ok=True)
    clips_dir = test_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    clips: list[dict[str, Any]] = []
    idx = 0

    def record(
        category: str,
        name: str,
        audio: np.ndarray,
        text: str,
        voice: str,
        speed: float,
        condition: str,
    ) -> None:
        wav_path = (clips_dir / f"{category}__{name}.wav").resolve()
        write_wav_f32(wav_path, audio)
        clips.append(
            {
                "id": name,
                "category": category,
                "name": name,
                "wav": str(wav_path),
                "text": text,
                "ref": text,
                "voice": voice,
                "speed": speed,
                "condition": condition,
                "duration_s": round(len(audio) / RATE, 3),
            }
        )

    # 1. technical_dictation (16)
    for i, text in enumerate(TECHNICAL_TEST_PROMPTS):
        voice = KOKORO_VOICES[idx % len(KOKORO_VOICES)]
        speed = SPEED_LEVELS[(idx * 3) % len(SPEED_LEVELS)]
        raw, actual_voice = synth.synthesize(text, voice=voice, speed=speed)
        clean = scale_to_active_rms(trim_edges(raw), target_rms=0.125, peak_limit=0.85)
        record("technical_dictation", f"tech_{i:02d}", pad_room_floor(rng, clean), text, actual_voice, speed, "clean")
        idx += 1

    # 2. numbers_dates_currency (14)
    for i, text in enumerate(NUMBERS_TEST_PROMPTS):
        voice = KOKORO_VOICES[idx % len(KOKORO_VOICES)]
        speed = SPEED_LEVELS[(idx * 3 + 1) % len(SPEED_LEVELS)]
        raw, actual_voice = synth.synthesize(text, voice=voice, speed=speed)
        clean = scale_to_active_rms(trim_edges(raw), target_rms=0.125, peak_limit=0.85)
        record("numbers_dates_currency", f"num_{i:02d}", pad_room_floor(rng, clean), text, actual_voice, speed, "clean")
        idx += 1

    # 3. conversational_pauses (14)
    for i, clauses in enumerate(PAUSE_TEST_PROMPTS):
        voice = KOKORO_VOICES[idx % len(KOKORO_VOICES)]
        speed = SPEED_LEVELS[(idx * 3 + 2) % len(SPEED_LEVELS)]
        audio, actual_voice = _build_pause_clip(rng, synth, clauses, voice, speed)
        record(
            "conversational_pauses",
            f"pause_{i:02d}",
            audio,
            " ".join(clauses),
            actual_voice,
            speed,
            "clause_pauses_breaths",
        )
        idx += 1

    # 4. noisy_reverberant_tts (14)
    for i, text in enumerate(NOISY_REVERB_TEST_PROMPTS):
        voice = KOKORO_VOICES[idx % len(KOKORO_VOICES)]
        speed = SPEED_LEVELS[(idx * 5) % len(SPEED_LEVELS)]
        raw, actual_voice = synth.synthesize(text, voice=voice, speed=speed)
        clean = scale_to_active_rms(trim_edges(raw), target_rms=0.125, peak_limit=0.85)
        rt60_s = round(float(rng.uniform(0.35, 0.50)), 3)
        snr_db = round(float(rng.uniform(12.0, 18.0)), 2)
        if i % 3 == 0:
            rev = apply_room_reverb(rng, clean, rt60_s=rt60_s)
            degraded = apply_snr_noise(rng, pad_room_floor(rng, rev), snr_db=snr_db, dc_offset=0.010)
            cond = f"reverb_{int(rt60_s * 1000)}ms_snr_{snr_db:.1f}db"
        elif i % 3 == 1:
            degraded = apply_snr_noise(rng, pad_room_floor(rng, clean), snr_db=snr_db, dc_offset=0.012)
            cond = f"noise_snr_{snr_db:.1f}db"
        else:
            degraded = pad_room_floor(rng, apply_room_reverb(rng, clean, rt60_s=rt60_s))
            cond = f"reverb_{int(rt60_s * 1000)}ms"
        record("noisy_reverberant_tts", f"noisy_{i:02d}", degraded, text, actual_voice, speed, cond)
        idx += 1

    # 5. nonspeech_disturbances (6)
    for name, audio, cond in _build_nonspeech_clips(rng):
        record("nonspeech_disturbances", name, audio, "", "none", 1.0, cond)

    manifest = {
        "sample_rate": RATE,
        "tts_backend": synth.backend_name,
        "seed": seed,
        "prompt_digest": spoken_test_prompt_digest(),
        "total_clips": len(clips),
        "total_duration_s": round(sum(c["duration_s"] for c in clips), 2),
        "clips": [{k: v for k, v in c.items() if k not in ("name", "ref")} for c in clips],
    }
    (test_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return clips


def _load_existing_test_items(test_dir: pathlib.Path, *, seed: int) -> list[dict[str, Any]] | None:
    manifest_path = test_dir / "manifest.json"
    if not manifest_path.is_file():
        return None
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if data.get("seed") != seed or data.get("prompt_digest") != spoken_test_prompt_digest():
        return None
    clips = data.get("clips")
    if not isinstance(clips, list) or len(clips) != 64:
        return None
    items: list[dict[str, Any]] = []
    for c in clips:
        wav_path = pathlib.Path(c["wav"])
        if not wav_path.is_file():
            return None
        items.append({**c, "name": c["id"], "ref": c["text"]})
    return items


def run_eval_stream(
    binary: str,
    model: str,
    backend: str,
    precision: str,
    modes: Sequence[str],
    items: Sequence[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """Executes ``eval-stream`` once for all ``modes`` of one model and scores the rows of each via ``asr_metrics``."""
    wavs = [it["wav"] for it in items]
    mode_arg = asr_metrics.mode_argument(modes)
    cmd = [binary, "--backend", backend, "--precision", precision, "--model", model, "--mode", mode_arg, *wavs]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed ({proc.returncode}): {proc.stderr}")
    parsed = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    rows = asr_metrics.split_rows_by_mode(parsed, modes)
    return {
        mode: asr_metrics.score_rows(items, rows[mode], mid_break_categories=("conversational_pauses",))
        for mode in modes
    }


def score_and_summarize(
    items: Sequence[dict[str, Any]],
    rows: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Pure offline scoring helper pairing ``items`` with raw ``eval-stream`` row dicts."""
    scored = asr_metrics.score_rows(items, rows, mid_break_categories=("conversational_pauses",))
    return asr_metrics.summarize(
        scored,
        mid_break_category="conversational_pauses",
        nonspeech_category="nonspeech_disturbances",
    )

def add_closed_loop_arguments(parser: argparse.ArgumentParser) -> None:
    """Arguments of `ane-weights eval closed-loop`."""
    parser.add_argument("--test-dir", default=DEFAULT_TEST_DIR, help="Test set directory (clips/ and manifest.json)")
    parser.add_argument("--binary", default="./build/eval-stream", help="Path to eval-stream binary")
    parser.add_argument("--model", default=str(default_model_dir()), help="Parakeet model directory")
    parser.add_argument(
        "--configs", nargs="+", default=list(DEFAULT_CONFIGS), help="backend:precision:mode triples to evaluate"
    )
    parser.add_argument("--seed", type=int, default=20261204, help="Seed of the acoustic conditions")
    parser.add_argument("--rebuild", action="store_true", help="Regenerate the 64 test WAVs even if cached")
    parser.add_argument("--json", default=None, help="Optional output path for structured JSON evaluation results")
    add_tts_arguments(parser)


def run_closed_loop_args(args: argparse.Namespace) -> int:
    """Runs the benchmark described by parsed `add_closed_loop_arguments` arguments; 2 on a usage error."""
    try:
        configs = [(cfg, *asr_metrics.parse_config(cfg)) for cfg in args.configs]
    except ValueError as err:
        print(f"[eval closed-loop] {err}", file=sys.stderr)
        return 2
    if not os.path.exists(args.binary):
        print(f"[eval closed-loop] binary not found: {args.binary}", file=sys.stderr)
        return 2

    human_manifest = human_manifest_from_args(args)
    test_dir = pathlib.Path(args.test_dir)
    items = None if args.rebuild else _load_existing_test_items(test_dir, seed=args.seed)
    if items is None:
        items = build_test_suite(test_dir, synthesizer_from_args(args), seed=args.seed, human_manifest=human_manifest)
    else:
        verify_all_splits_disjoint(human_manifest)

    results: dict[str, Any] = {}
    runs = {(backend, precision): modes for backend, precision, modes in asr_metrics.plan_runs(c[1:] for c in configs)}
    scored: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for cfg, backend, precision, mode in configs:
        if (backend, precision, mode) not in scored:  # the first config of a model runs all of its modes
            by_mode = run_eval_stream(args.binary, args.model, backend, precision, runs[backend, precision], items)
            scored.update({(backend, precision, m): rows for m, rows in by_mode.items()})
        rows = scored[backend, precision, mode]
        summary = asr_metrics.summarize(
            rows,
            mid_break_category="conversational_pauses",
            nonspeech_category="nonspeech_disturbances",
        )
        results[cfg] = summary
        print(asr_metrics.format_wer_table(cfg, summary))
        if summary["nonspeech_hallucinated_words"] > 0:
            for r in rows:
                if r["category"] == "nonspeech_disturbances" and r["hyp"]:
                    print(f"  [NonSpeech {r['name']}]: {r['hyp']!r}")

    if args.json:
        out_json = pathlib.Path(args.json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nSaved full JSON results to {args.json}")
    return 0
