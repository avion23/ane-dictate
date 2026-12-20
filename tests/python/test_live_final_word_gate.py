"""Real-audio end-to-end macOS live-dictation final-word flush gate (Cohere 2.0 CoreML).

Runs the compiled ``build/eval-stream --backend cohere-coreml --mode live`` binary against
``tests/fixtures/sample_en.wav`` plus trailing-pause variants generated in ``tmp_path`` via stdlib ``wave``:
  1. Unmodified ``sample_en.wav``: final word (``"gospel"``) emitted, 0 adjacent duplicate words (seam stutters),
     finite bounded ``last_word_lag_ms``, and ``open_asr_wer_pct <= 5.0%`` (``N=17``).
  2. Trailing-silence-padded copy (``+2.0 s``): final word commits during the post-speech pause strictly BEFORE
     hard stop (``finish_with``).
  3. CoreAudio warmup (``80 ms ±2 LSB``) + ``-40 dBFS`` room-noise pause copy (``+2.0 s``): catches the macOS
     ambient-floor pinning defect where the last word stays trapped in the live buffer until Stop.
  4. Short 2-word utterance (``"Okay, done."``) + ``-38 dBFS`` room-noise pause (``+4.0 s``): catches full frame-0
     attention-sink collapse stretching ``end_sample`` across trailing room noise and trapping the last word until Stop.

Skips cleanly with an explicit reason only when ``build/eval-stream`` or the local Cohere CoreML bundle is absent
in bare CI; never fake-passes or masks subprocess errors.
"""

from __future__ import annotations

import array
import json
import math
import os
import random
import subprocess
import wave
from pathlib import Path
from typing import Any

import pytest

from ane_weights import asr_metrics

REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_WAV = REPO_ROOT / "tests" / "fixtures" / "sample_en.wav"
SAMPLE_REF = "Mister Quilter is the apostle of the middle classes and we are glad to welcome his gospel."
SAMPLE_REF_WORDS = 17
SAMPLE_FINAL_WORD = "gospel"

DEFAULT_EVAL_STREAM = REPO_ROOT / "build" / "eval-stream"
DEFAULT_COHERE_MODEL_DIR = Path.home() / "Library" / "Application Support" / "ane-dictate" / "cohere"

TRAILING_PAUSE_S = 2.0
MAX_OPEN_ASR_WER_PCT = 5.0
MAX_LAST_WORD_LAG_MS = 800.0
MIN_PRE_STOP_MARGIN_MS = 1000.0


def adjacent_duplicate_words(text: str) -> list[str]:
    """Returns any normalized words that repeat consecutively (streaming seam stutters)."""
    words = asr_metrics.normalize_words(text)
    return [curr for prev, curr in zip(words, words[1:], strict=False) if prev == curr]


def write_trailing_silence_wav(src: Path, dst: Path, *, trailing_silence_s: float) -> float:
    """Writes a copy of ``src`` with ``trailing_silence_s`` of zero PCM appended; returns original duration in ms."""
    with wave.open(str(src), "rb") as reader:
        params = reader.getparams()
        frames = reader.readframes(reader.getnframes())
    if params.nchannels != 1 or params.sampwidth != 2:
        raise ValueError(f"{src}: expected 16-bit mono PCM WAV, got {params}")
    pad_samples = int(round(params.framerate * trailing_silence_s))
    pad_bytes = b"\x00" * (pad_samples * params.nchannels * params.sampwidth)
    with wave.open(str(dst), "wb") as writer:
        writer.setparams(params)
        writer.writeframes(frames + pad_bytes)
    return 1000.0 * params.nframes / params.framerate


def write_warmup_room_noise_wav(
    src: Path,
    dst: Path,
    *,
    trailing_pause_s: float,
    warmup_ms: float = 80.0,
    noise_dbfs: float = -40.0,
    seed: int = 2026,
) -> float:
    """Prepends CoreAudio +-2 LSB warmup dither and mixes steady room noise over speech + trailing pause."""
    with wave.open(str(src), "rb") as reader:
        params = reader.getparams()
        pcm = array.array("h", reader.readframes(reader.getnframes()))
    if params.nchannels != 1 or params.sampwidth != 2:
        raise ValueError(f"{src}: expected 16-bit mono PCM WAV, got {params}")
    sr = params.framerate
    rng = random.Random(seed)
    warmup_n = int(round(sr * warmup_ms / 1000.0))
    tail_n = int(round(sr * trailing_pause_s))
    noise_rms = 10.0 ** (noise_dbfs / 20.0)

    out = array.array("h")
    for _ in range(warmup_n):
        out.append(rng.choice((-2, -1, 0, 1, 2)))
    for i in range(len(pcm) + tail_n):
        speech = (pcm[i] / 32768.0) if i < len(pcm) else 0.0
        sample = speech + rng.gauss(0.0, noise_rms)
        out.append(max(-32768, min(32767, round(sample * 32768.0))))
    with wave.open(str(dst), "wb") as writer:
        writer.setparams(params)
        writer.writeframes(out.tobytes())
    return 1000.0 * (warmup_n + len(pcm)) / sr


def write_short_say_room_noise_wav(
    dst: Path,
    *,
    phrase: str = "Okay, done.",
    voice: str = "Daniel",
    lead_s: float = 0.4,
    trailing_pause_s: float = 4.0,
    warmup_ms: float = 80.0,
    noise_dbfs: float = -38.0,
    seed: int = 2026,
) -> float | None:
    """Synthesizes a short phrase via macOS ``say`` + ``afconvert`` with warmup dither and -38 dBFS room noise."""
    if not (Path("/usr/bin/say").is_file() and Path("/usr/bin/afconvert").is_file()):
        return None
    aiff = dst.with_suffix(".aiff")
    raw_wav = dst.with_suffix(".raw.wav")
    safe_phrase = f" {phrase}" if phrase.startswith("-") else phrase
    subprocess.run(["/usr/bin/say", "-v", voice, "-o", str(aiff), safe_phrase], check=True)
    subprocess.run(
        ["/usr/bin/afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", str(aiff), str(raw_wav)],
        check=True,
    )
    with wave.open(str(raw_wav), "rb") as reader:
        params = reader.getparams()
        pcm = array.array("h", reader.readframes(reader.getnframes()))
    aiff.unlink(missing_ok=True)
    raw_wav.unlink(missing_ok=True)
    sr = params.framerate
    samples = [s / 32768.0 for s in pcm]
    loud = [i for i, s in enumerate(samples) if abs(s) > 0.005]
    if not loud:
        raise RuntimeError(f"say produced no audible samples for {phrase!r}")
    margin = sr // 50
    speech = samples[max(0, loud[0] - margin) : loud[-1] + 1 + margin]

    rng = random.Random(seed)
    warmup_n = int(round(sr * warmup_ms / 1000.0))
    lead_n = int(round(sr * lead_s))
    tail_n = int(round(sr * trailing_pause_s))
    noise_rms = 10.0 ** (noise_dbfs / 20.0)
    total_body = lead_n + len(speech) + tail_n
    # One-pole 1.5 kHz low-pass room/fan noise matching real laptop-mic ambient spectra.
    alpha = math.exp(-2.0 * math.pi * 1500.0 / sr)
    y = 0.0
    noise: list[float] = []
    for _ in range(total_body):
        y = alpha * y + (1.0 - alpha) * rng.gauss(0.0, 1.0)
        noise.append(y)
    rms = math.sqrt(sum(v * v for v in noise) / total_body)
    scale = noise_rms / rms if rms > 0.0 else 0.0

    out = array.array("h")
    for _ in range(warmup_n):
        out.append(rng.choice((-2, -1, 0, 1, 2)))
    for i in range(total_body):
        sp = speech[i - lead_n] if lead_n <= i < lead_n + len(speech) else 0.0
        sample = sp + noise[i] * scale
        out.append(max(-32768, min(32767, round(sample * 32768.0))))
    with wave.open(str(dst), "wb") as writer:
        writer.setparams(params)
        writer.writeframes(out.tobytes())
    return 1000.0 * (warmup_n + lead_n + len(speech) - margin) / sr


def assert_live_row_contract(
    row: dict[str, Any],
    *,
    ref: str = SAMPLE_REF,
    expected_ref_words: int = SAMPLE_REF_WORDS,
    expected_final_word: str = SAMPLE_FINAL_WORD,
    require_pre_stop_margin_ms: float | None = None,
) -> dict[str, Any]:
    """Enforces final-word emission, zero seam stutters, bounded lag, pause commit, and OpenASR WER."""
    assert row.get("mode") == "live", f"expected live row, got {row.get('mode')!r}"
    text = str(row.get("text", "")).strip()
    assert text, "live transcript is empty"

    audio_s = float(row["audio_s"])
    assert math.isfinite(audio_s) and audio_s > 0.0, f"non-positive/non-finite audio_s: {audio_s!r}"
    audio_ms = audio_s * 1000.0

    raw_words = text.split()
    word_lags = row["word_lags_ms"]
    word_commits = row["word_commit_ms"]
    word_confs = row["word_confs"]
    assert len(raw_words) == len(word_lags) == len(word_commits) == len(word_confs), (
        f"per-word array length mismatch: words={len(raw_words)} lags={len(word_lags)} "
        f"commits={len(word_commits)} confs={len(word_confs)}"
    )

    commits = [float(c) for c in word_commits]
    assert all(math.isfinite(c) and 0.0 <= c <= audio_ms + 1.0 for c in commits), (
        f"invalid word_commit_ms for audio_ms={audio_ms:.1f}: {commits}"
    )
    assert all(a <= b for a, b in zip(commits, commits[1:], strict=False)), (
        f"non-monotonic word_commit_ms: {commits}"
    )

    last_lag = row.get("last_word_lag_ms")
    assert last_lag is not None and math.isfinite(float(last_lag)), f"missing/non-finite last_word_lag_ms: {last_lag!r}"
    last_lag_f = float(last_lag)
    assert word_lags[-1] is not None and math.isclose(last_lag_f, float(word_lags[-1]), abs_tol=1e-6), (
        f"last_word_lag_ms ({last_lag_f}) != word_lags_ms[-1] ({word_lags[-1]})"
    )

    norm_words = asr_metrics.normalize_words(text)
    assert norm_words and norm_words[-1] == expected_final_word, (
        f"final reference word {expected_final_word!r} missing from tail of live output: {text!r}"
    )

    dups = adjacent_duplicate_words(text)
    assert not dups, f"duplicate adjacent words (seam stutters) {dups!r} in live output: {text!r}"

    if require_pre_stop_margin_ms is not None:
        last_commit_ms = commits[-1]
        deadline_ms = audio_ms - require_pre_stop_margin_ms
        assert last_commit_ms <= deadline_ms, (
            f"final word {expected_final_word!r} stayed in buffer until hard stop: "
            f"committed at {last_commit_ms:.1f} ms (must commit <= {deadline_ms:.1f} ms for "
            f"audio_ms={audio_ms:.1f} ms, last_word_lag_ms={last_lag_f:.1f} ms)"
        )

    assert 0.0 <= last_lag_f <= MAX_LAST_WORD_LAG_MS, (
        f"last_word_lag_ms {last_lag_f:.1f} ms exceeds bound {MAX_LAST_WORD_LAG_MS:.1f} ms"
    )

    scored = asr_metrics.score_row(
        {"wav": row["wav"], "ref": ref, "language": "en", "category": "live_final_word_gate"},
        row,
        language="en",
    )
    assert scored["open_asr_ref_words"] == expected_ref_words, (
        f"unexpected OpenASR ref word count N={scored['open_asr_ref_words']} (expected {expected_ref_words})"
    )
    wer = float(scored["open_asr_wer_pct"])
    assert math.isfinite(wer) and wer <= MAX_OPEN_ASR_WER_PCT, (
        f"open_asr_wer_pct={wer:.2f}% (N={expected_ref_words}) exceeds {MAX_OPEN_ASR_WER_PCT:.1f}%: {text!r}"
    )
    return scored


def _resolve_eval_stream_and_model() -> tuple[Path, Path, str]:
    """Resolves compiled eval-stream and local Cohere CoreML bundle; skips only when default CI artifacts are absent."""
    assert SAMPLE_WAV.is_file(), f"tracked fixture missing: {SAMPLE_WAV}"

    env_bin = os.environ.get("ANE_DICTATE_EVAL_STREAM")
    if env_bin:
        binary = Path(env_bin)
        assert binary.is_file(), f"ANE_DICTATE_EVAL_STREAM does not exist: {binary}"
    else:
        binary = DEFAULT_EVAL_STREAM
        if not binary.is_file():
            pytest.skip(f"compiled eval-stream binary absent at {binary} (bare CI)")

    env_model = os.environ.get("ANE_DICTATE_COHERE_MODEL")
    if env_model:
        model_dir = Path(env_model)
        assert model_dir.is_dir(), f"ANE_DICTATE_COHERE_MODEL does not exist: {model_dir}"
    else:
        model_dir = DEFAULT_COHERE_MODEL_DIR
        if not model_dir.is_dir():
            pytest.skip(f"Cohere model directory absent at {model_dir} (bare CI)")

    if (model_dir / "coreml_q4" / "bundle_manifest.json").is_file():
        return binary, model_dir, "q4"
    pytest.skip(f"Cohere CoreML Q4 bundle (coreml_q4) absent under {model_dir}")


def _run_cohere_live(binary: Path, model_dir: Path, precision: str, wavs: list[Path]) -> list[dict[str, Any]]:
    cmd = [
        str(binary),
        "--backend",
        "cohere-coreml",
        "--precision",
        precision,
        "--mode",
        "live",
        "--model",
        str(model_dir),
        *[str(w) for w in wavs],
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"eval-stream failed (rc={proc.returncode}):\n{proc.stderr}"
    rows = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    assert [r["wav"] for r in rows] == [str(w) for w in wavs], (
        f"eval-stream row/WAV mismatch: got {[r['wav'] for r in rows]}, expected {[str(w) for w in wavs]}"
    )
    return rows


@pytest.fixture(scope="module")
def _cohere_live_rows(tmp_path_factory: pytest.TempPathFactory) -> dict[str, dict[str, Any]]:
    binary, model_dir, precision = _resolve_eval_stream_and_model()
    work = tmp_path_factory.mktemp("live_final_word_gate")
    sil_wav = work / "sample_en_trailing_silence.wav"
    noise_wav = work / "sample_en_warmup_room_noise.wav"
    short_wav = work / "short_okay_done_room_noise.wav"
    write_trailing_silence_wav(SAMPLE_WAV, sil_wav, trailing_silence_s=TRAILING_PAUSE_S)
    write_warmup_room_noise_wav(SAMPLE_WAV, noise_wav, trailing_pause_s=TRAILING_PAUSE_S)
    short_speech_end_ms = write_short_say_room_noise_wav(short_wav)
    wavs = [SAMPLE_WAV, sil_wav, noise_wav]
    if short_speech_end_ms is not None:
        wavs.append(short_wav)
    rows = _run_cohere_live(binary, model_dir, precision, wavs)
    result: dict[str, dict[str, Any]] = {
        "orig": rows[0],
        "trailing_silence": rows[1],
        "warmup_room_noise": rows[2],
    }
    if short_speech_end_ms is not None:
        short_row = dict(rows[3])
        short_row["_speech_end_ms"] = short_speech_end_ms
        result["short_room_noise"] = short_row
    return result


def _synthetic_row(text: str, *, audio_s: float, last_commit_ms: float, last_lag_ms: float) -> dict[str, Any]:
    n = len(text.split())
    commits = [round(500.0 + i * 250.0, 1) for i in range(max(0, n - 1))] + ([last_commit_ms] if n else [])
    lags = [160.0] * max(0, n - 1) + ([last_lag_ms] if n else [])
    return {
        "wav": "synthetic.wav",
        "mode": "live",
        "audio_s": audio_s,
        "eval_count": 10,
        "encoder_ms": 100.0,
        "total_ms": 120.0,
        "duty_pct": 2.0,
        "text": text,
        "word_confs": [0.99] * n,
        "word_lags_ms": lags,
        "last_word_lag_ms": last_lag_ms if n else None,
        "word_commit_ms": commits,
    }


def test_live_gate_contract_rejects_defects_and_preserves_wav_padding(tmp_path: Path) -> None:
    """Adversarial controls: verifies the gate catches held final words, stutters, lag spikes, and hard-stop flushes."""
    good = _synthetic_row(SAMPLE_REF, audio_s=7.855, last_commit_ms=5760.0, last_lag_ms=160.0)
    scored = assert_live_row_contract(good, require_pre_stop_margin_ms=MIN_PRE_STOP_MARGIN_MS)
    assert scored["open_asr_wer_pct"] == 0.0 and scored["open_asr_ref_words"] == SAMPLE_REF_WORDS

    with pytest.raises(AssertionError, match="final reference word"):
        assert_live_row_contract(
            _synthetic_row(
                "Mister Quilter is the apostle of the middle classes and we are glad to welcome his",
                audio_s=5.855,
                last_commit_ms=5200.0,
                last_lag_ms=160.0,
            )
        )

    with pytest.raises(AssertionError, match="duplicate adjacent words"):
        assert_live_row_contract(
            _synthetic_row(
                "Mister Quilter is the apostle of the middle classes and we are glad to welcome his his gospel.",
                audio_s=5.855,
                last_commit_ms=5760.0,
                last_lag_ms=160.0,
            )
        )

    with pytest.raises(AssertionError, match="stayed in buffer until hard stop"):
        assert_live_row_contract(
            _synthetic_row(SAMPLE_REF, audio_s=7.855, last_commit_ms=7855.0, last_lag_ms=160.0),
            require_pre_stop_margin_ms=MIN_PRE_STOP_MARGIN_MS,
        )

    with pytest.raises(AssertionError, match="last_word_lag_ms"):
        assert_live_row_contract(_synthetic_row(SAMPLE_REF, audio_s=5.855, last_commit_ms=5760.0, last_lag_ms=950.0))

    with pytest.raises(AssertionError, match="open_asr_wer_pct"):
        assert_live_row_contract(
            _synthetic_row(
                "Mister Quilter is the apostle of the middle classes and we are sorry to reject his gospel.",
                audio_s=5.855,
                last_commit_ms=5760.0,
                last_lag_ms=160.0,
            )
        )

    sil_wav = tmp_path / "padded.wav"
    orig_ms = write_trailing_silence_wav(SAMPLE_WAV, sil_wav, trailing_silence_s=TRAILING_PAUSE_S)
    with wave.open(str(sil_wav), "rb") as w:
        padded_ms = 1000.0 * w.getnframes() / w.getframerate()
    assert math.isclose(padded_ms - orig_ms, TRAILING_PAUSE_S * 1000.0, abs_tol=0.1)


def test_cohere_live_emits_final_word_without_stutters(_cohere_live_rows: dict[str, dict[str, Any]]) -> None:
    assert_live_row_contract(_cohere_live_rows["orig"])


def test_cohere_live_commits_final_word_during_trailing_silence_pause(
    _cohere_live_rows: dict[str, dict[str, Any]],
) -> None:
    assert_live_row_contract(_cohere_live_rows["trailing_silence"], require_pre_stop_margin_ms=MIN_PRE_STOP_MARGIN_MS)


def test_cohere_live_commits_final_word_during_warmup_room_noise_pause(
    _cohere_live_rows: dict[str, dict[str, Any]],
) -> None:
    assert_live_row_contract(_cohere_live_rows["warmup_room_noise"], require_pre_stop_margin_ms=MIN_PRE_STOP_MARGIN_MS)


def test_cohere_live_commits_short_2word_full_collapse_during_room_noise_pause(
    _cohere_live_rows: dict[str, dict[str, Any]],
) -> None:
    row = _cohere_live_rows.get("short_room_noise")
    if row is None:
        pytest.skip("/usr/bin/say and /usr/bin/afconvert absent")
    assert_live_row_contract(
        row,
        ref="Okay, done.",
        expected_ref_words=2,
        expected_final_word="done",
        require_pre_stop_margin_ms=2500.0,
    )
    speech_end_ms = float(row["_speech_end_ms"])
    last_commit_ms = float(row["word_commit_ms"][-1])
    true_lag_ms = last_commit_ms - speech_end_ms
    assert true_lag_ms <= MAX_LAST_WORD_LAG_MS, (
        f"short 2-word final commit lag {true_lag_ms:.1f} ms past acoustic speech end "
        f"({speech_end_ms:.1f} ms -> {last_commit_ms:.1f} ms) exceeds {MAX_LAST_WORD_LAG_MS:.1f} ms"
    )
