"""Unit tests for multilingual, code-switching, and jargon evaluation (ane_weights.eval.multilingual)."""

from __future__ import annotations

import argparse
import json
import math
import wave
from pathlib import Path

import numpy as np
import pytest

from ane_weights.eval import multilingual as ml

_SAMPLE_SAY_TABLE = """
Albert              en_US    # Hello! My name is Albert.
Alice               it_IT    # Ciao! Mi chiamo Alice.
Anna (German (Germany)) de_DE    # Hallo! Ich heiße Anna.
Bad News            en_US    # Hello! My name is Bad News.
Daniel (English (UK)) en_GB    # Hello! My name is Daniel.
Eddy (German (Germany)) de_DE    # Hallo! Ich heiße Eddy.
Eddy (Spanish (Spain)) es_ES     # ¡Hola! Me llamo Eddy.
Samantha            en_US    # Hello! My name is Samantha.
"""


def _dummy_synth(text: str, voice: str) -> np.ndarray:
    dur_s = max(0.3, 0.08 * max(len(text.split()), 2))
    n = int(round(dur_s * 16000))
    t = np.arange(n, dtype=np.float64) / 16000.0
    f0 = 150.0 + (sum(ord(c) for c in voice) % 50)
    return (0.15 * np.sin(2.0 * math.pi * f0 * t)).astype(np.float32)


def test_parse_say_voice_table_and_language_selection() -> None:
    voices = ml.parse_say_voice_table(_SAMPLE_SAY_TABLE)
    names = {(v.name, v.locale, v.lang) for v in voices}
    assert ("Anna (German (Germany))", "de_DE", "de") in names
    assert ("Eddy (Spanish (Spain))", "es_ES", "es") in names
    assert ("Samantha", "en_US", "en") in names

    picked = ml.select_voices_by_language(voices)
    assert picked["en"] == "Samantha"
    assert picked["de"] == "Anna (German (Germany))"
    assert picked["es"] == "Eddy (Spanish (Spain))"
    assert picked["it"] == "Alice"
    assert picked["fr"] is None
    assert picked["nl"] is None


def test_jargon_recall_and_german_retention_and_silence_guard() -> None:
    refs = [
        "Parakeet uses FastConformer with LayerNorm and GPTQ on CoreML.",
        "Configure ane-dictate for Walduk.",
    ]
    hyps_before = [
        "paracade uses fast conformer with layer norm and gpt q on core ml.",
        "Configure ane dictate for well duck.",
    ]
    hyps_after = [
        "Parakeet uses FastConformer with LayerNorm and GPTQ on CoreML.",
        "Configure ane-dictate for Walduk.",
    ]

    before = ml.compute_jargon_recall(refs, hyps_before)
    after = ml.compute_jargon_recall(refs, hyps_after)
    assert before["expected"] == 7
    assert before["matched"] == 0
    assert before["recall_pct"] == 0.0
    assert after["matched"] == 7
    assert after["exact_matched"] == 7
    assert after["recall_pct"] == 100.0
    assert after["exact_recall_pct"] == 100.0

    # German um / er retention
    de_ret = ml.compute_token_retention(
        ["Er sagte, wir treffen uns um acht Uhr.", "Wir bitten um Antwort, bevor er geht."],
        ["Er sagte, wir treffen uns um acht Uhr.", "Wir bitten Antwort, bevor geht."],
    )
    assert de_ret["expected"] == 4
    assert de_ret["retained"] == 2
    assert de_ret["retention_pct"] == 50.0
    assert de_ret["per_token"]["um"] == {"expected": 2, "retained": 1, "retention_pct": 50.0}
    assert de_ret["per_token"]["er"] == {"expected": 2, "retained": 1, "retention_pct": 50.0}

    # Silence and clean-control false-insertion guards
    assert ml.count_false_insertions_on_silence([{"text": ""}, {"text": "   "}]) == 0
    assert ml.count_false_insertions_on_silence([{"text": "uh yeah"}]) == 2
    assert ml.count_clean_jargon_false_insertions(["The meeting moved upstairs."]) == 0
    assert ml.count_clean_jargon_false_insertions(["The Parakeet meeting moved to CoreML."]) == 2


def test_manifest_generation_missing_voices_and_silence_wav(tmp_path: Path) -> None:
    voices = {"en": "Samantha", "de": "Anna", "fr": None, "es": "Mónica", "it": None, "nl": None}
    manifest = ml.build_multilingual_manifest(tmp_path, voices_by_lang=voices, synthesizer=_dummy_synth)

    assert manifest["languages"]["en"]["status"] == "ready"
    assert manifest["languages"]["de"]["status"] == "ready"
    assert manifest["languages"]["es"]["status"] == "ready"
    assert manifest["languages"]["fr"]["status"] == "skipped_no_voice"
    assert manifest["languages"]["it"]["status"] == "skipped_no_voice"
    assert manifest["languages"]["nl"]["status"] == "skipped_no_voice"
    assert manifest["languages"]["de_en_codeswitch"]["status"] == "ready"

    silence_clip = next(c for c in manifest["clips"] if c["category"] == "silence_control")
    assert silence_clip["duration_s"] == 2.0
    with wave.open(silence_clip["wav"], "rb") as w:
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()) == (1, 2, 16000, 32000)
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
        assert int(np.max(np.abs(pcm))) == 0


def test_evaluate_multilingual_and_cli_with_dummy_eval_stream(tmp_path: Path) -> None:
    voices = {"en": "Samantha", "de": "Anna", "fr": None, "es": None, "it": None, "nl": None}
    suite_dir = tmp_path / "suite"
    manifest = ml.build_multilingual_manifest(suite_dir, voices_by_lang=voices, synthesizer=_dummy_synth)

    vocab_path = suite_dir / "jargon_vocab.json"
    vocab_path.write_text(json.dumps(ml.build_default_jargon_vocab()), encoding="utf-8")

    # Executable dummy eval-stream binary responding differently with and without --vocab.
    binary = tmp_path / "eval-stream"
    binary.write_text(
        "#!/usr/bin/env python3\n"
        "import json, pathlib, sys\n"
        "args = sys.argv[1:]\n"
        "mode = args[args.index('--mode') + 1]\n"
        "has_vocab = '--vocab' in args\n"
        "modes = ['batch', 'live'] if mode == 'both' else [mode]\n"
        "for wav in (a for a in args if a.endswith('.wav')):\n"
        "    stem = pathlib.Path(wav).stem\n"
        "    if stem.startswith('silence_'):\n"
        "        text = ''\n"
        "    elif stem.startswith('jargon_'):\n"
        "        text = (\n"
        "            'Parakeet uses FastConformer with LayerNorm and GPTQ on CoreML'\n"
        "            if has_vocab else 'paracade uses fast conformer'\n"
        "        )\n"
        "    elif stem == 'clean_00':\n"
        "        text = 'Hello world' if has_vocab else 'hello world'\n"
        "    elif stem.startswith('lang_de_'):\n"
        "        text = 'Er sagte wir treffen uns um acht Uhr am Bahnhof'\n"
        "    else:\n"
        "        text = 'hello world'\n"
        "    for m in modes:\n"
        "        row = {'wav': wav, 'mode': m, 'text': text, 'eval_count': 1,\n"
        "               'encoder_ms': 1.0, 'total_ms': 2.0, 'audio_s': 1.0, 'duty_pct': 0.5}\n"
        "        print(json.dumps(row))\n",
        encoding="utf-8",
    )
    binary.chmod(0o755)

    report = ml.evaluate_multilingual(
        manifest,
        binary=binary,
        model=tmp_path / "fake_model",
        backend="parakeet-coreml",
        precision="q8",
        mode="live",
        vocab_path=vocab_path,
    )
    assert report["silence_guard_passed"] is True
    live = report["results"]["live"]
    assert live["languages"]["fr"]["status"] == "skipped_no_voice"
    assert live["languages"]["de"]["german_um_er_retention"]["retained"] >= 1
    assert live["jargon_comparison"]["baseline"]["jargon_recall"]["recall_pct"] == 0.0
    assert live["jargon_comparison"]["with_vocab"]["jargon_recall"]["recall_pct"] > 0.0
    assert live["jargon_comparison"]["with_vocab"]["silence_false_insertions"] == 0
    # The vocabulary re-cased one clean transcript: no jargon insertion, the same WER, but a changed transcript.
    with_vocab, baseline = live["jargon_comparison"]["with_vocab"], live["jargon_comparison"]["baseline"]
    assert with_vocab["clean_false_jargon_insertions"] == 0 and with_vocab["clean_wer_pct"] == baseline["clean_wer_pct"]
    assert with_vocab["clean_transcripts_changed"] == 1 and "clean_transcripts_changed" not in baseline

    # Verify silence hallucination fails the silence guard and returns exit code 1 via CLI.
    bad_binary = tmp_path / "eval-stream-halluc"
    bad_binary.write_text(
        "#!/usr/bin/env python3\n"
        "import json, pathlib, sys\n"
        "args = sys.argv[1:]\n"
        "for wav in (a for a in args if a.endswith('.wav')):\n"
        "    text = 'yeah' if pathlib.Path(wav).stem.startswith('silence_') else 'ok'\n"
        "    row = {'wav': wav, 'mode': 'live', 'text': text, 'eval_count': 1,\n"
        "           'encoder_ms': 1.0, 'total_ms': 2.0, 'audio_s': 1.0, 'duty_pct': 0.5}\n"
        "    print(json.dumps(row))\n",
        encoding="utf-8",
    )
    bad_binary.chmod(0o755)

    ap = argparse.ArgumentParser()
    ml.add_multilingual_arguments(ap)
    report_json = tmp_path / "report.json"
    args = ap.parse_args(
        [
            "--binary",
            str(bad_binary),
            "--model",
            str(tmp_path / "fake_model"),
            "--mode",
            "live",
            "--out-dir",
            str(suite_dir),
            "--vocab",
            str(vocab_path),
            "--json",
            str(report_json),
        ]
    )
    assert args.mode == "live"
    assert ml.evaluate_multilingual(
        manifest,
        binary=bad_binary,
        model=tmp_path / "fake_model",
        mode="live",
        vocab_path=vocab_path,
    )["silence_guard_passed"] is False


def test_cli_dry_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    voices = {"en": "Samantha", "de": None, "fr": None, "es": None, "it": None, "nl": None}
    monkeypatch.setattr(ml, "probe_say_voices", lambda: voices)
    monkeypatch.setattr(ml, "synthesize_say_16k", _dummy_synth)

    ap = argparse.ArgumentParser()
    ml.add_multilingual_arguments(ap)
    args = ap.parse_args(["--out-dir", str(tmp_path / "eval_out"), "--dry-run", "--json"])
    assert ml.run_multilingual(args) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["dry_run"] is True
    assert payload["languages"]["de"]["status"] == "skipped_no_voice"
    assert Path(payload["vocab_path"]).is_file()
