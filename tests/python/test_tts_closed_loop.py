"""Offline unit tests for Kokoro closed-loop TTS corpus generation, DSP math, and ASR scoring."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import wave
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from ane_weights import asr_metrics as am
from ane_weights.distill_ane import DISTILL_PROMPTS
from ane_weights.gptq import CALIBRATION_PROMPTS

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_script(relative: str) -> ModuleType:
    path = REPO_ROOT / relative
    spec = importlib.util.spec_from_file_location(f"_script_{path.stem}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


tcl = _load_script("benchmarks/tts_closed_loop.py")
eq = _load_script("benchmarks/eval_quality.py")
bench = _load_script("benchmarks/bench.py")


class _DummySynthesizer:
    """Deterministic offline synthesizer producing voiced 24 kHz -> 16 kHz waveforms."""

    backend_name = "dummy-tts"

    def synthesize(self, text: str, voice: str, speed: float) -> tuple[np.ndarray, str]:
        dur_s = max(0.8, min(2.4, 0.12 * max(len(text.split()), 4) / max(speed, 0.5)))
        n24 = int(round(dur_s * 24000))
        t = np.arange(n24, dtype=np.float64) / 24000.0
        f0 = 140.0 + (sum(ord(c) for c in voice) % 70)
        wav24 = (0.18 * np.sin(2.0 * math.pi * f0 * t) + 0.08 * np.sin(2.0 * math.pi * 2.0 * f0 * t)).astype(
            np.float32
        )
        return tcl.resample_to_16k(wav24, 24000), voice


def test_prompts_strictly_disjoint_across_all_splits() -> None:
    train_texts = [t for _, t in tcl.TRAIN_PROMPTS]
    pause_texts = [" ".join(clauses) for clauses in tcl.PAUSE_TEST_PROMPTS]
    pause_clauses = [c for clauses in tcl.PAUSE_TEST_PROMPTS for c in clauses]
    test_texts = [
        *tcl.TECHNICAL_TEST_PROMPTS,
        *tcl.NUMBERS_TEST_PROMPTS,
        *pause_texts,
        *pause_clauses,
        *tcl.NOISY_REVERB_TEST_PROMPTS,
    ]
    assert len(train_texts) >= 320
    assert len(tcl.TECHNICAL_TEST_PROMPTS) == 16
    assert len(tcl.NUMBERS_TEST_PROMPTS) == 14
    assert len(tcl.PAUSE_TEST_PROMPTS) == 14
    assert len(tcl.NOISY_REVERB_TEST_PROMPTS) == 14
    assert len(set(train_texts)) == len(train_texts)
    assert len(set(test_texts)) == len(test_texts)

    eq_texts = [t for _, t in eq.DICTATION_CLAUSES]
    for _, clauses, full_ref in eq.PAUSE_SENTENCES:
        eq_texts.append(full_ref)
        eq_texts.extend(clauses)

    human_manifest = Path(tcl.DEFAULT_HUMAN_MANIFEST)
    human_texts = tcl._load_human_texts(human_manifest if human_manifest.is_file() else None)
    assert tcl.collect_disjointness_violations(train_texts, test_texts, eq_texts, human_texts) == []

    # Also verify zero overlap with bench.py, gptq.CALIBRATION_PROMPTS, and distill_ane.DISTILL_PROMPTS.
    other_norm = {
        tuple(am.normalize_asr_words(t))
        for t in (
            [p for _, p in bench.CLIPS]
            + [t for _, _, t in CALIBRATION_PROMPTS]
            + list(DISTILL_PROMPTS)
        )
    }
    train_norm = {tuple(am.normalize_asr_words(t)) for t in train_texts}
    test_norm = {tuple(am.normalize_asr_words(t)) for t in test_texts}
    assert train_norm.isdisjoint(other_norm)
    assert test_norm.isdisjoint(other_norm)


def test_resample_to_16k_and_wav_pcm16_roundtrip(tmp_path: Path) -> None:
    # 1. Exact 24 kHz -> 16 kHz length ratio (2/3) and tone preservation at 440 Hz
    t24 = np.arange(24000, dtype=np.float64) / 24000.0
    sig_440 = (0.5 * np.sin(2.0 * math.pi * 440.0 * t24)).astype(np.float32)
    out16 = tcl.resample_to_16k(sig_440, 24000)
    assert out16.dtype == np.float32
    assert len(out16) == 16000
    assert float(np.sqrt(np.mean(out16[400:-400] ** 2))) == pytest.approx(0.5 / math.sqrt(2.0), rel=1e-3)

    # 2. Anti-aliasing filter attenuates 10 kHz tone above 8 kHz Nyquist when decimating 24 kHz -> 16 kHz
    sig_10k = (0.5 * np.sin(2.0 * math.pi * 10000.0 * t24)).astype(np.float32)
    aliased = tcl.resample_to_16k(sig_10k, 24000)
    assert float(np.sqrt(np.mean(aliased[400:-400] ** 2))) < 1e-3

    # 3. 22050 Hz -> 16 kHz rational resampling & PCM16 WAV write/read verification
    sig_22k = np.sin(2.0 * math.pi * 300.0 * np.arange(22050) / 22050.0).astype(np.float32)
    out22 = tcl.resample_to_16k(sig_22k, 22050)
    assert abs(len(out22) - 16000) <= 2

    wav_p = tmp_path / "test_16k.wav"
    tcl.write_wav_pcm16(wav_p, out16, sr=16000)
    with wave.open(str(wav_p), "rb") as w:
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()) == (1, 2, 16000, 16000)
    loaded, sr = tcl.read_wav_pcm16(wav_p)
    assert sr == 16000
    np.testing.assert_allclose(loaded, out16, atol=1.0 / 32768.0 + 1e-6)

    # 4. Guardrails on invalid inputs
    with pytest.raises(ValueError, match="non-finite"):
        tcl.resample_to_16k(np.array([0.0, np.nan], dtype=np.float32), 24000)
    with pytest.raises(ValueError, match="positive"):
        tcl.resample_to_16k(sig_440, 0)
    with pytest.raises(ValueError, match="non-finite"):
        tcl.write_wav_pcm16(wav_p, np.array([0.0, np.inf], dtype=np.float32))


def test_noise_snr_and_reverb_math() -> None:
    rng = np.random.default_rng(123)
    t = np.arange(2 * tcl.SR, dtype=np.float64) / tcl.SR
    tone = (0.18 * np.sin(2.0 * math.pi * 320.0 * t)).astype(np.float32)

    # Active RMS matches true RMS on unpadded signal and ignores silent padding on padded signal
    assert tcl.measure_active_rms(tone) == pytest.approx(0.18 / math.sqrt(2.0), rel=1e-4)
    padded = np.concatenate([np.zeros(tcl.SR, dtype=np.float32), tone, np.zeros(tcl.SR, dtype=np.float32)])
    assert tcl.measure_active_rms(padded) == pytest.approx(tcl.measure_active_rms(tone), rel=1e-4)

    # SNR calibration check at 12 dB and 18 dB (zero DC, no clipping)
    for target_snr in (12.0, 18.0):
        noisy = tcl.apply_snr_noise(rng, tone, snr_db=target_snr, dc_offset=0.0)
        noise_only = noisy.astype(np.float64) - tone.astype(np.float64)
        measured_snr = 20.0 * math.log10(
            tcl.measure_active_rms(tone) / float(np.sqrt(np.mean(noise_only**2)))
        )
        assert measured_snr == pytest.approx(target_snr, abs=0.05)

    # Room reverb preserves signal RMS energy and enforces RT60 bounds
    rev = tcl.apply_room_reverb(rng, tone, rt60_s=0.45)
    assert rev.shape == tone.shape and rev.dtype == np.float32
    assert float(np.sqrt(np.mean(rev**2))) == pytest.approx(float(np.sqrt(np.mean(tone**2))), rel=1e-3)
    with pytest.raises(ValueError, match="rt60_s"):
        tcl.apply_room_reverb(rng, tone, rt60_s=0.01)
    with pytest.raises(ValueError, match="silent"):
        tcl.apply_snr_noise(rng, np.zeros(tcl.SR, dtype=np.float32), snr_db=12.0)

    # Tail perturbation appends expected room + breath duration without NaNs/clipping
    tailed = tcl.add_tail_silence_and_breath(rng, tone, lead_s=0.25, tail_s=0.80, include_click=True)
    assert len(tailed) == len(tone) + int(round(0.25 * tcl.SR)) + int(round(0.80 * tcl.SR))
    assert np.isfinite(tailed).all() and float(np.max(np.abs(tailed))) <= 0.98


def test_prepare_tts_text_currency_rewriting() -> None:
    assert tcl.prepare_tts_text("It cost $42.50.") == "It cost 42 dollars 50 cents."
    assert tcl.prepare_tts_text("$1 or $5") == "1 dollar or 5 dollars"
    assert tcl.prepare_tts_text("$1.25 million") == "1.25 million dollars"
    assert tcl.prepare_tts_text("Total $1,250.00") == "Total 1,250 dollars"
    assert tcl.prepare_tts_text("Only $1.01 left") == "Only 1 dollar 1 cent left"


def test_prepare_tts_text_speaks_what_the_reference_normalizes_to() -> None:
    """espeak reads ``I/O`` as "I slash O" and ``019`` as "zero nineteen"; the reference says neither."""
    assert tcl.prepare_tts_text("file I/O to edges") == "file I O to edges"
    assert tcl.prepare_tts_text("Test case 019 verifies") == "Test case 0 1 9 verifies"
    assert tcl.prepare_tts_text("number 0482.") == "number 0 4 8 2."
    untouched = "At 8:05 pay 3.05 or 1,005 for 50/50 odds on 100 of 2019."
    assert tcl.prepare_tts_text(untouched) == untouched

    prompts = [
        *(t for _, t in tcl.TRAIN_PROMPTS),
        *tcl.TECHNICAL_TEST_PROMPTS,
        *tcl.NUMBERS_TEST_PROMPTS,
        *(c for clauses in tcl.PAUSE_TEST_PROMPTS for c in clauses),
        *tcl.NOISY_REVERB_TEST_PROMPTS,
        "$0.05, $1.00, $19.00, $1,250.00, $3.5 million and $1 million for item 007.",
    ]
    for text in prompts:
        assert am.normalize_asr_words(tcl.prepare_tts_text(text)) == am.normalize_asr_words(text), text


def test_cached_test_suite_is_rebuilt_when_spoken_prompts_change(tmp_path: Path) -> None:
    items = tcl.build_test_suite(tmp_path, _DummySynthesizer(), seed=5, human_manifest=None)
    cached = tcl._load_existing_test_items(tmp_path, seed=5)
    assert cached is not None and [c["wav"] for c in cached] == [i["wav"] for i in items]
    assert [c["ref"] for c in cached] == [i["ref"] for i in items]
    assert tcl._load_existing_test_items(tmp_path, seed=6) is None

    manifest_path = tmp_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["prompt_digest"] == tcl.spoken_test_prompt_digest()
    for stale in ({**manifest, "prompt_digest": "0" * 64}, {k: v for k, v in manifest.items() if k != "prompt_digest"}):
        manifest_path.write_text(json.dumps(stale), encoding="utf-8")
        assert tcl._load_existing_test_items(tmp_path, seed=5) is None


def test_offline_corpus_generation_and_closed_loop_scoring(tmp_path: Path) -> None:
    dummy = _DummySynthesizer()
    train_dir = tmp_path / "train_corpus"
    manifest = tcl.generate_corpus(train_dir, dummy, num_clips=16, seed=77, human_manifest=None)
    assert manifest["sample_rate"] == 16000
    assert manifest["total_clips"] == 16
    assert len(manifest["clips"]) == 16
    assert set(manifest["voices"]) == set(tcl.KOKORO_VOICES)
    assert set(manifest["conditions"]) == {"clean", "noise_hvac", "reverb", "tail_breath"}
    for clip in manifest["clips"]:
        assert set(clip) >= {"wav", "text", "voice", "speed", "condition", "duration_s"}
        assert tcl.SPEED_MIN <= clip["speed"] <= tcl.SPEED_MAX
        assert Path(clip["wav"]).is_file()
        samples, sr = tcl.read_wav_pcm16(clip["wav"])
        assert sr == 16000 and abs(len(samples) / sr - clip["duration_s"]) <= 0.002

    # Closed-loop 64-clip test suite construction & offline scoring
    test_dir = tmp_path / "test_suite"
    items = tcl.build_test_suite(test_dir, dummy, seed=88, human_manifest=None)
    assert len(items) == 64
    counts: dict[str, int] = {}
    for it in items:
        counts[it["category"]] = counts.get(it["category"], 0) + 1
        samples, sr = tcl.read_wav_pcm16(it["wav"])
        assert sr == 16000 and len(samples) > 0
    assert counts == {
        "technical_dictation": 16,
        "numbers_dates_currency": 14,
        "conversational_pauses": 14,
        "noisy_reverberant_tts": 14,
        "nonspeech_disturbances": 6,
    }

    # Simulated eval-stream rows exercising ITN normalization, pause mid-breaks, and nonspeech hallucinations
    fake_rows = []
    for it in items:
        if it["category"] == "nonspeech_disturbances":
            hyp = "yeah" if it["name"] == "ns_breaths_rumble_dc" else ""
        elif it["category"] == "conversational_pauses" and it["name"] == "pause_00":
            hyp = "When I dictate technical notes slowly. The recognizer should wait patiently."
        elif it["category"] == "numbers_dates_currency" and it["name"] == "num_00":
            hyp = (
                "The quarterly audit covered four thousand two hundred fifty dollars "
                "in studio microphones across eighteen regional desks."
            )
        else:
            hyp = it["ref"]
        fake_rows.append(
            {
                "wav": it["wav"],
                "text": hyp,
                "eval_count": 2,
                "encoder_ms": 12.0,
                "total_ms": 18.0,
                "audio_s": it["duration_s"],
                "duty_pct": 1.5,
                "wall_ms": 20.0,
                "word_confs": [0.9] * len(hyp.split()),
                "word_lags_ms": [500.0] * len(hyp.split()),
            }
        )

    summary = tcl.score_and_summarize(items, fake_rows)
    # Richer metrics: the spelled-out amount misses the written "$4,250" and "18"; the pause clip gained a period.
    numbers = summary["categories"]["numbers_dates_currency"]
    assert 0.0 < numbers["tech_recall_pct"] < 100.0 and numbers["cer_pct"] > numbers["norm_cer_pct"] == 0.0
    assert summary["categories"]["technical_dictation"]["tech_recall_pct"] == 100.0
    assert summary["categories"]["technical_dictation"]["punct_f1_pct"] == 100.0
    assert summary["categories"]["conversational_pauses"]["punct_f1_pct"] < 100.0
    assert summary["mean_commit_lag_ms"] == summary["p90_commit_lag_ms"] == 500.0
    assert 0.0 < summary["ece"] < 0.2  # 0.9 confident on words that are nearly all right
    assert summary["wall_ms"] == 20.0 * len(items)
    assert summary["rtfx"] == round(sum(it["duration_s"] for it in items) / (0.02 * len(items)), 2)
    assert summary["nonspeech_hallucinated_words"] == 1
    assert summary["clause_mid_breaks"] == 1
    assert summary["categories"]["numbers_dates_currency"]["wer_pct"] > 0.0
    assert summary["categories"]["numbers_dates_currency"]["norm_wer_pct"] == 0.0
    assert summary["categories"]["nonspeech_disturbances"]["wer_pct"] is None
    assert "Overall WER:" in am.format_wer_table("parakeet-coreml:q8:live", summary)
    json.dumps(summary, allow_nan=False)

    # `eval` asks eval-stream for both modes of a model at once and scores each mode's rows against all clips.
    binary = tmp_path / "eval-stream"
    binary.write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        "args = sys.argv[1:]\n"
        "mode = args[args.index('--mode') + 1]\n"
        "open(__file__ + '.calls', 'a').write(mode + '\\n')\n"
        "for wav in (a for a in args if a.endswith('.wav')):\n"
        "    for m in (['batch', 'live'] if mode == 'both' else [mode]):\n"
        "        print(json.dumps({'wav': wav, 'mode': m, 'text': 'hello' if m == 'live' else '', 'eval_count': 1,\n"
        "                          'encoder_ms': 1.0, 'total_ms': 2.0, 'audio_s': 1.0, 'duty_pct': 0.1}))\n"
    )
    binary.chmod(0o755)
    by_mode = tcl.run_eval_stream(str(binary), "/model", "parakeet-coreml", "q8", ("batch", "live"), items)
    assert Path(f"{binary}.calls").read_text() == "both\n"
    assert list(by_mode) == ["batch", "live"] and all(len(rows) == len(items) for rows in by_mode.values())
    assert {r["hyp"] for r in by_mode["batch"]} == {""} and {r["hyp"] for r in by_mode["live"]} == {"hello"}
    assert list(tcl.run_eval_stream(str(binary), "/model", "parakeet-coreml", "q8", ("live",), items)) == ["live"]
    assert Path(f"{binary}.calls").read_text() == "both\nlive\n"
