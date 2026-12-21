"""Offline unit tests for Kokoro closed-loop TTS corpus generation, DSP math, ASR scoring, and the bench gate."""

from __future__ import annotations

import argparse
import json
import math
import wave
from pathlib import Path

import numpy as np
import pytest

from ane_weights import asr_metrics as am
from ane_weights import cli
from ane_weights import tts_corpus as tc
from ane_weights.audio import read_wav_pcm16, write_wav_f32
from ane_weights.eval import closed_loop as cl
from ane_weights.eval import quality as eq
from ane_weights.gptq import CALIBRATION_PROMPTS
from ane_weights.types import RATE

# bench/latency.py is a standard-library script outside the package; the CLI loads it by path and so does this test.
bench = cli._bench_latency()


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
        return tc.resample_to_16k(wav24, 24000), voice


def test_prompts_strictly_disjoint_across_all_splits() -> None:
    train_texts = [t for _, t in tc.TRAIN_PROMPTS]
    pause_texts = [" ".join(clauses) for clauses in tc.PAUSE_TEST_PROMPTS]
    pause_clauses = [c for clauses in tc.PAUSE_TEST_PROMPTS for c in clauses]
    test_texts = [
        *tc.TECHNICAL_TEST_PROMPTS,
        *tc.NUMBERS_TEST_PROMPTS,
        *pause_texts,
        *pause_clauses,
        *tc.NOISY_REVERB_TEST_PROMPTS,
    ]
    assert len(train_texts) >= 320
    assert len(tc.TECHNICAL_TEST_PROMPTS) == 16
    assert len(tc.NUMBERS_TEST_PROMPTS) == 14
    assert len(tc.PAUSE_TEST_PROMPTS) == 14
    assert len(tc.NOISY_REVERB_TEST_PROMPTS) == 14
    assert len(set(train_texts)) == len(train_texts)
    assert len(set(test_texts)) == len(test_texts)

    eq_texts = [t for _, t in eq.DICTATION_CLAUSES]
    for _, clauses, full_ref in eq.PAUSE_SENTENCES:
        eq_texts.append(full_ref)
        eq_texts.extend(clauses)

    human_manifest = Path(tc.DEFAULT_HUMAN_MANIFEST)
    human_texts = tc._load_human_texts(human_manifest if human_manifest.is_file() else None)
    assert tc.collect_disjointness_violations(train_texts, test_texts, eq_texts, human_texts) == []

    # Also verify zero overlap with bench/latency.py and gptq.CALIBRATION_PROMPTS.
    other_norm = {
        tuple(am.normalize_asr_words(t))
        for t in (
            [p for _, p in bench.CLIPS]
            + [t for _, _, t in CALIBRATION_PROMPTS]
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
    out16 = tc.resample_to_16k(sig_440, 24000)
    assert out16.dtype == np.float32
    assert len(out16) == 16000
    assert float(np.sqrt(np.mean(out16[400:-400] ** 2))) == pytest.approx(0.5 / math.sqrt(2.0), rel=1e-3)

    # 2. Anti-aliasing filter attenuates 10 kHz tone above 8 kHz Nyquist when decimating 24 kHz -> 16 kHz
    sig_10k = (0.5 * np.sin(2.0 * math.pi * 10000.0 * t24)).astype(np.float32)
    aliased = tc.resample_to_16k(sig_10k, 24000)
    assert float(np.sqrt(np.mean(aliased[400:-400] ** 2))) < 1e-3

    # 3. 22050 Hz -> 16 kHz rational resampling & PCM16 WAV write/read verification
    sig_22k = np.sin(2.0 * math.pi * 300.0 * np.arange(22050) / 22050.0).astype(np.float32)
    out22 = tc.resample_to_16k(sig_22k, 22050)
    assert abs(len(out22) - 16000) <= 2

    wav_p = tmp_path / "test_16k.wav"
    write_wav_f32(wav_p, out16)
    with wave.open(str(wav_p), "rb") as w:
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()) == (1, 2, 16000, 16000)
    loaded, sr = read_wav_pcm16(wav_p)
    assert sr == 16000
    np.testing.assert_allclose(loaded, out16, atol=1.0 / 32768.0 + 1e-6)

    # 4. Guardrails on invalid inputs
    with pytest.raises(ValueError, match="non-finite"):
        tc.resample_to_16k(np.array([0.0, np.nan], dtype=np.float32), 24000)
    with pytest.raises(ValueError, match="positive"):
        tc.resample_to_16k(sig_440, 0)
    with pytest.raises(ValueError, match="non-finite"):
        write_wav_f32(wav_p, np.array([0.0, np.inf], dtype=np.float32))


def test_noise_snr_and_reverb_math() -> None:
    rng = np.random.default_rng(123)
    t = np.arange(2 * RATE, dtype=np.float64) / RATE
    tone = (0.18 * np.sin(2.0 * math.pi * 320.0 * t)).astype(np.float32)

    # Active RMS matches true RMS on unpadded signal and ignores silent padding on padded signal
    assert tc.measure_active_rms(tone) == pytest.approx(0.18 / math.sqrt(2.0), rel=1e-4)
    padded = np.concatenate([np.zeros(RATE, dtype=np.float32), tone, np.zeros(RATE, dtype=np.float32)])
    assert tc.measure_active_rms(padded) == pytest.approx(tc.measure_active_rms(tone), rel=1e-4)

    # SNR calibration check at 12 dB and 18 dB (zero DC, no clipping)
    for target_snr in (12.0, 18.0):
        noisy = tc.apply_snr_noise(rng, tone, snr_db=target_snr, dc_offset=0.0)
        noise_only = noisy.astype(np.float64) - tone.astype(np.float64)
        measured_snr = 20.0 * math.log10(
            tc.measure_active_rms(tone) / float(np.sqrt(np.mean(noise_only**2)))
        )
        assert measured_snr == pytest.approx(target_snr, abs=0.05)

    # Room reverb preserves signal RMS energy and enforces RT60 bounds
    rev = tc.apply_room_reverb(rng, tone, rt60_s=0.45)
    assert rev.shape == tone.shape and rev.dtype == np.float32
    assert float(np.sqrt(np.mean(rev**2))) == pytest.approx(float(np.sqrt(np.mean(tone**2))), rel=1e-3)
    with pytest.raises(ValueError, match="rt60_s"):
        tc.apply_room_reverb(rng, tone, rt60_s=0.01)
    with pytest.raises(ValueError, match="silent"):
        tc.apply_snr_noise(rng, np.zeros(RATE, dtype=np.float32), snr_db=12.0)

    # Tail perturbation appends expected room + breath duration without NaNs/clipping
    tailed = tc.add_tail_silence_and_breath(rng, tone, lead_s=0.25, tail_s=0.80, include_click=True)
    assert len(tailed) == len(tone) + int(round(0.25 * RATE)) + int(round(0.80 * RATE))
    assert np.isfinite(tailed).all() and float(np.max(np.abs(tailed))) <= 0.98


def test_prepare_tts_text_currency_rewriting() -> None:
    assert tc.prepare_tts_text("It cost $42.50.") == "It cost 42 dollars 50 cents."
    assert tc.prepare_tts_text("$1 or $5") == "1 dollar or 5 dollars"
    assert tc.prepare_tts_text("$1.25 million") == "1.25 million dollars"
    assert tc.prepare_tts_text("Total $1,250.00") == "Total 1,250 dollars"
    assert tc.prepare_tts_text("Only $1.01 left") == "Only 1 dollar 1 cent left"


def test_prepare_tts_text_speaks_what_the_reference_normalizes_to() -> None:
    """espeak reads ``I/O`` as "I slash O" and ``019`` as "zero nineteen"; the reference says neither."""
    assert tc.prepare_tts_text("file I/O to edges") == "file I O to edges"
    assert tc.prepare_tts_text("Test case 019 verifies") == "Test case 0 1 9 verifies"
    assert tc.prepare_tts_text("number 0482.") == "number 0 4 8 2."
    untouched = "At 8:05 pay 3.05 or 1,005 for 50/50 odds on 100 of 2019."
    assert tc.prepare_tts_text(untouched) == untouched

    prompts = [
        *(t for _, t in tc.TRAIN_PROMPTS),
        *tc.TECHNICAL_TEST_PROMPTS,
        *tc.NUMBERS_TEST_PROMPTS,
        *(c for clauses in tc.PAUSE_TEST_PROMPTS for c in clauses),
        *tc.NOISY_REVERB_TEST_PROMPTS,
        "$0.05, $1.00, $19.00, $1,250.00, $3.5 million and $1 million for item 007.",
    ]
    for text in prompts:
        assert am.normalize_asr_words(tc.prepare_tts_text(text)) == am.normalize_asr_words(text), text


def test_cached_test_suite_is_rebuilt_when_spoken_prompts_change(tmp_path: Path) -> None:
    items = cl.build_test_suite(tmp_path, _DummySynthesizer(), seed=5, human_manifest=None)
    cached = cl._load_existing_test_items(tmp_path, seed=5)
    assert cached is not None and [c["wav"] for c in cached] == [i["wav"] for i in items]
    assert [c["ref"] for c in cached] == [i["ref"] for i in items]
    assert cl._load_existing_test_items(tmp_path, seed=6) is None

    manifest_path = tmp_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["prompt_digest"] == cl.spoken_test_prompt_digest()
    for stale in ({**manifest, "prompt_digest": "0" * 64}, {k: v for k, v in manifest.items() if k != "prompt_digest"}):
        manifest_path.write_text(json.dumps(stale), encoding="utf-8")
        assert cl._load_existing_test_items(tmp_path, seed=5) is None


def test_offline_corpus_generation_and_closed_loop_scoring(tmp_path: Path) -> None:
    dummy = _DummySynthesizer()
    train_dir = tmp_path / "train_corpus"
    manifest = tc.generate_corpus(train_dir, dummy, num_clips=16, seed=77, human_manifest=None)
    assert manifest["sample_rate"] == 16000
    assert manifest["total_clips"] == 16
    assert len(manifest["clips"]) == 16
    assert set(manifest["voices"]) == set(tc.KOKORO_VOICES)
    assert set(manifest["conditions"]) == {"clean", "noise_hvac", "reverb", "tail_breath"}
    for clip in manifest["clips"]:
        assert set(clip) >= {"wav", "text", "voice", "speed", "condition", "duration_s"}
        assert tc.SPEED_MIN <= clip["speed"] <= tc.SPEED_MAX
        assert Path(clip["wav"]).is_file()
        samples, sr = read_wav_pcm16(clip["wav"])
        assert sr == 16000 and abs(len(samples) / sr - clip["duration_s"]) <= 0.002

    # Closed-loop 64-clip test suite construction & offline scoring
    test_dir = tmp_path / "test_suite"
    items = cl.build_test_suite(test_dir, dummy, seed=88, human_manifest=None)
    assert len(items) == 64
    counts: dict[str, int] = {}
    for it in items:
        counts[it["category"]] = counts.get(it["category"], 0) + 1
        samples, sr = read_wav_pcm16(it["wav"])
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

    summary = cl.score_and_summarize(items, fake_rows)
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
    by_mode = cl.run_eval_stream(str(binary), "/model", "parakeet-coreml", "q8", ("batch", "live"), items)
    assert Path(f"{binary}.calls").read_text() == "both\n"
    assert list(by_mode) == ["batch", "live"] and all(len(rows) == len(items) for rows in by_mode.values())
    assert {r["hyp"] for r in by_mode["batch"]} == {""} and {r["hyp"] for r in by_mode["live"]} == {"hello"}
    assert list(cl.run_eval_stream(str(binary), "/model", "parakeet-coreml", "q8", ("live",), items)) == ["live"]
    assert Path(f"{binary}.calls").read_text() == "both\nlive\n"


def test_closed_loop_and_quality_reject_bad_usage_before_any_work(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    missing = str(tmp_path / "no-eval-stream")
    for argv, tag in (
        (["eval", "closed-loop", "--binary", missing], "[eval closed-loop] binary not found"),
        (["eval", "quality", "--binary", missing], "[eval quality] binary not found"),
        (["eval", "closed-loop", "--configs", "parakeet-ane:q8"], "expected backend:precision:mode"),
        (["eval", "quality", "--configs", "parakeet-ane:q8:stream"], "expected backend:precision:mode"),
    ):
        assert cli.main(argv) == 2
        assert tag in capsys.readouterr().err
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["eval", "quality", "--no-cache", "--rebuild"])
    assert not list(tmp_path.iterdir())


def test_tts_corpus_cli_generates_the_manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tc, "build_synthesizer", lambda backend, cache_dir, piper_model=None: _DummySynthesizer())
    out_dir = tmp_path / "corpus"
    argv = ["tts-corpus", "--out-dir", str(out_dir), "--num-clips", "4", "--seed", "3", "--human-manifest", ""]
    assert cli.main(argv) == 0
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["total_clips"] == 4 and manifest["tts_backend"] == "dummy-tts" and manifest["seed"] == 3
    assert all(Path(c["wav"]).is_file() for c in manifest["clips"])


def _bench_report(short_ms: float, long_ms: float, **overrides: object) -> dict:
    clips = {"short_en": {"total_ms": short_ms}, "long_en": {"total_ms": long_ms}}
    return {"backend": "parakeet-ane", "precision": "q8", "clips": clips, **overrides}


def test_bench_regression_gate() -> None:
    base = _bench_report(20.0, 60.0)
    assert bench.find_regressions(_bench_report(20.0, 60.0), base, 10.0) == []
    assert bench.find_regressions(_bench_report(22.0, 50.0), base, 10.0) == []  # exactly +10% is within the limit
    assert bench.find_regressions(_bench_report(15.0, 30.0), base, 0.0) == []  # faster never fails
    slow = bench.find_regressions(_bench_report(22.1, 60.0), base, 10.0)
    assert len(slow) == 1 and slow[0].startswith("short_en: 22.10 ms is +10.5%")
    assert len(bench.find_regressions(_bench_report(30.0, 90.0), base, 10.0)) == 2
    assert bench.find_regressions(_bench_report(20.1, 60.0), base, 0.0) != []

    # Another backend or precision is not comparable, a clip the baseline lacks cannot be judged, and a baseline
    # without a positive latency gives no percentage: each fails the gate.
    other = bench.find_regressions(_bench_report(1.0, 1.0, precision="q4"), base, 10.0)
    assert other == ["baseline precision is 'q8', this run is 'q4'"]
    assert bench.find_regressions(_bench_report(1.0, 1.0, backend="whistle", precision=None), base, 10.0) != []
    partial = {**base, "clips": {"short_en": {"total_ms": 20.0}}}
    assert bench.find_regressions(_bench_report(20.0, 60.0), partial, 10.0) == ["long_en: not in the baseline"]
    assert "not positive" in bench.find_regressions(_bench_report(20.0, 60.0), _bench_report(0.0, 60.0), 10.0)[0]
    assert "not finite" in bench.find_regressions(_bench_report(float("nan"), 60.0), base, 10.0)[0]
    assert "not finite" in bench.find_regressions(_bench_report(20.0, float("inf")), base, 10.0)[0]
    assert "not finite" in bench.find_regressions(_bench_report(20.0, 60.0), _bench_report(float("nan"), 60.0), 10.0)[0]


def test_bench_rejects_nan_timings_standalone(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    fake_bin = tmp_path / "ane-dictate"
    fake_bin.write_text("#!/bin/sh\nexit 0\n")
    fake_bin.chmod(0o755)
    monkeypatch.setattr(bench, "synth_wav", lambda path, text, voice=None: Path(path).write_bytes(b""))
    monkeypatch.setattr(
        bench,
        "bench_one",
        lambda *a, **kw: {
            "audio_s": 1.0,
            "device": "ANE",
            "frontend": 1.0,
            "encoder": float("nan"),
            "decoder": 1.0,
            "total": float("nan"),
            "load_ms": 10.0,
            "peak_mb": 100.0,
            "rss_mb": 100.0,
            "text": "OK The quick brown fox jumps over the lazy dog. Speech recognition on Apple silicon is fast.",
        },
    )
    with pytest.raises(SystemExit, match="non-finite"):
        bench.main(["--mode", "daemon", "--binary", str(fake_bin)])

    # parse_timings -> bench_one also rejects nan/inf directly from daemon log output.
    monkeypatch.undo()
    nan_log = (
        "loaded in 50 ms\n"
        "file 1.00 s in 1 chunk(s): nan ms (frontend 1.0, ANE nan, decoder 1.0)\n"
        "1048576 peak memory footprint\n"
        "1048576 maximum resident set size\n"
    )
    class _FakeProc:
        pid = 999999
        returncode = 0
        def poll(self): return None
        def wait(self, timeout=None): return 0
    captured_env: dict[str, str] = {}
    def _fake_popen(*a, **kw):
        captured_env.update(kw.get("env") or {})
        return _FakeProc()
    monkeypatch.setenv("ANE_DICTATE_CONFIG", "/tmp/stale.conf")
    monkeypatch.setenv("ANE_DICTATE_PRECISION", "q8")
    monkeypatch.setattr(bench.subprocess, "Popen", _fake_popen)
    monkeypatch.setattr(bench.os.path, "exists", lambda p: True)
    monkeypatch.setattr(bench, "ask", lambda sock, line: "OK hello")
    monkeypatch.setattr(bench, "stop_daemon", lambda proc: None)
    orig_open = open
    def _fake_open(path, mode="r", *a, **kw):
        if str(path).endswith("log") and "r" in mode and "w" not in mode:
            import io
            return io.StringIO(nan_log)
        return orig_open(path, mode, *a, **kw)
    monkeypatch.setattr("builtins.open", _fake_open)
    with pytest.raises(RuntimeError, match="non-finite"):
        bench.bench_one(str(fake_bin), "parakeet-ane", "q8", None, "/tmp/x.wav", 0, 1)
    assert "ANE_DICTATE_CONFIG" not in captured_env
    assert "ANE_DICTATE_PRECISION" not in captured_env
    assert captured_env.get("XDG_CONFIG_HOME", "").endswith("/xdg")


def test_bench_arguments_and_usage_errors(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ap = argparse.ArgumentParser()
    bench.add_bench_arguments(ap)
    args = ap.parse_args(["--json", "out.json", "--baseline", "base.json", "--max-regression-pct", "5"])
    assert (args.json, args.baseline, args.max_regression_pct) == ("out.json", "base.json", 5.0)
    assert ap.parse_args([]).max_regression_pct is None and bench.DEFAULT_MAX_REGRESSION_PCT == 10.0
    via_cli = vars(cli.build_parser().parse_args(["bench", "--json", "out.json", "--baseline", "base.json"]))
    assert via_cli.pop("command") == "bench"
    assert via_cli == vars(ap.parse_args(["--json", "out.json", "--baseline", "base.json"]))

    # Misuse is reported before the daemon is started or any clip is synthesized.
    binary = str(tmp_path / "no-ane-dictate")
    for argv, message in (
        (["--max-regression-pct", "5"], "--max-regression-pct needs --baseline"),
        (["--baseline", "b.json", "--max-regression-pct", "-1"], "expects at least 0"),
        (["--runs", "0"], "--runs expects at least 1"),
        (["--binary", binary], "binary not found"),
    ):
        assert cli.main(["bench", *argv]) == 2
        assert message in capsys.readouterr().err
    with pytest.raises(FileNotFoundError):
        bench.main(["--binary", "/bin/sh", "--baseline", str(tmp_path / "missing.json")])


def test_bench_wer_and_multilingual_voice_check(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert bench.normalize_words("Hello, Apple-Silicon! 2026.") == ["hello", "apple", "silicon", "2026"]
    assert bench.word_error_rate("The quick brown fox.", "the quick brown fox") == 0.0
    assert bench.word_error_rate("one two three four", "one two X four") == pytest.approx(0.25)

    ap = argparse.ArgumentParser()
    bench.add_bench_arguments(ap)
    assert ap.parse_args(["--multilingual"]).multilingual is True

    fake_bin = tmp_path / "ane-dictate"
    fake_bin.write_text("#!/bin/sh\nexit 0\n")
    fake_bin.chmod(0o755)
    monkeypatch.setattr(bench, "find_say_voices", lambda: {"en": "Samantha", "fr": "Thomas"})
    assert bench.main(["--binary", str(fake_bin), "--multilingual"]) == 2
    assert "missing macOS 'say' voice(s) for language(s): de" in capsys.readouterr().err
