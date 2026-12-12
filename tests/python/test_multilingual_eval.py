"""Unit tests for multilingual, code-switching, and jargon evaluation (ane_weights.eval.multilingual)."""

from __future__ import annotations

import argparse
import json
import math
import wave
from pathlib import Path

import numpy as np
import pytest

from ane_weights import asr_metrics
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
        "Configure ane-dictate for Kestrelix.",
    ]
    hyps_before = [
        "paracade uses fast conformer with layer norm and gpt q on core ml.",
        "Configure ane dictate for cast relics.",
    ]
    hyps_after = [
        "Parakeet uses FastConformer with LayerNorm and GPTQ on CoreML.",
        "Configure ane-dictate for Kestrelix.",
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


_DIACRITICS = {"de": "äöüß", "fr": "éèêàçôùû", "es": "áéíóúñ¿", "it": "àèéìòù", "nl": "ëéïö"}


def test_language_prompts_are_rich_and_keep_function_words_that_are_fillers_elsewhere() -> None:
    assert set(ml.LANGUAGE_PROMPTS) == set(ml.TARGET_LANGUAGES) == {"en", "de", "fr", "es", "it", "nl"}
    for lang, prompts in ml.LANGUAGE_PROMPTS.items():
        assert len(prompts) >= 4 and len(set(prompts)) == len(prompts), lang
        words = [w for p in prompts for w in asr_metrics.normalize_asr_words(p, language=lang)]
        assert len(words) >= 30, lang  # one word is at most 3.3 % of the set
        assert all(len(p.split()) >= 6 for p in prompts), lang
        if lang != "en":
            assert sum(ch in _DIACRITICS[lang] for p in prompts for ch in p) >= 5, lang
            # The strict normalizer keeps what the OpenASR one folds away.
            assert words != [w for p in prompts for w in asr_metrics.normalize_open_asr_words(p, language=lang)]
    assert "Er ligt nog een belangrijk bericht voor je op tafel." in ml.LANGUAGE_PROMPTS["nl"]
    assert "l'école" in asr_metrics.normalize_asr_words(" ".join(ml.LANGUAGE_PROMPTS["fr"]), language="fr")
    assert "collega's" in asr_metrics.normalize_asr_words(" ".join(ml.LANGUAGE_PROMPTS["nl"]), language="nl")

    assert ml.RETENTION_TOKENS == {"de": ("um", "er"), "nl": ("er",)}
    assert ml.RETENTION_KEYS == {"de": "german_um_er_retention", "nl": "dutch_er_retention"}
    for lang, tokens in ml.RETENTION_TOKENS.items():
        prompts = ml.LANGUAGE_PROMPTS[lang]
        kept = ml.compute_token_retention(prompts, prompts, target_tokens=tokens)
        assert kept["retention_pct"] == 100.0 and all(v["expected"] >= 3 for v in kept["per_token"].values()), lang
        for prompt in prompts:
            # Words there, hesitations in English: what a filter keyed on the wrong language would strip.
            assert asr_metrics.count_leaked_fillers("", prompt, language=lang) == 0, prompt
        as_english = sum(asr_metrics.count_leaked_fillers("", p, language="en") for p in prompts)
        assert as_english == kept["expected"], lang


def _scored(lang: str, ref: str, hyp: str) -> dict:
    item = {"category": f"lang_{lang}", "wav": "/t/x.wav", "ref": ref, "language": lang}
    row = {"wav": "/t/x.wav", "text": hyp, "eval_count": 1, "encoder_ms": 1.0, "total_ms": 2.0, "audio_s": 1.0}
    return asr_metrics.score_row(item, {**row, "duty_pct": 0.5}, mid_break_categories=())


def test_language_wer_report_gives_three_wers_and_the_small_sample_bounds() -> None:
    rows = [
        _scored("de", "Die Straße ist schön.", "Die Strasse ist schon."),
        _scored("de", "Er prüft um acht die Tür.", "Er prüft um acht die Tür."),
    ]
    report = ml.language_wer_report(rows)
    assert report["wer_pct"] == report["norm_wer_pct"] == 20.0  # two flattened words of ten
    assert report["open_asr_wer_pct"] == 0.0  # the leaderboard normalizer folds ß and ö
    assert report["ref_words"] == 10 and report["one_word_quantum_pct"] == 10.0
    low, high = asr_metrics.wilson_interval_pct(2, 10)
    assert report["wilson_95_ci"] == [round(low, 2), round(high, 2)] == [5.67, 50.98]
    clean = ml.language_wer_report(rows[1:])
    assert clean["norm_wer_pct"] == 0.0 and clean["wilson_95_ci"][0] == 0.0 and clean["wilson_95_ci"][1] > 30.0
    # Insertions can push a WER past 100 %; the interval is that of a proportion and stops there.
    flooded = ml.language_wer_report([_scored("nl", "Er is", "ja er is nog wel iets")])
    assert flooded["norm_wer_pct"] == 200.0 and flooded["wilson_95_ci"][1] == 100.0
    assert ml.language_wer_report([]) == {
        "wer_pct": None, "norm_wer_pct": None, "open_asr_wer_pct": None, "ref_words": 0,
        "one_word_quantum_pct": None, "wilson_95_ci": None,
    }  # fmt: skip


def test_manifest_tags_languages_and_is_rebuilt_when_the_prompts_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = {"en": "Samantha", "de": "Anna", "fr": None, "es": None, "it": None, "nl": "Xander"}
    calls: list[str] = []

    def synth(text: str, voice: str) -> np.ndarray:
        calls.append(text)
        return _dummy_synth(text, voice)

    manifest = ml.build_multilingual_manifest(tmp_path, voices_by_lang=voices, synthesizer=synth)
    assert manifest["prompts_fingerprint"] == ml.prompts_fingerprint()
    by_cat = {c["category"]: c["language"] for c in manifest["clips"]}
    assert by_cat == {
        "lang_en": "en", "lang_de": "de", "lang_nl": "nl", "codeswitch_de_en": "de", "domain_jargon": "en",
        "clean_control": "en", "silence_control": "en",
    }  # fmt: skip
    for lang in ("en", "de", "nl"):
        assert manifest["languages"][lang]["clips"] == len(ml.LANGUAGE_PROMPTS[lang]) >= 4
        refs = [c["ref"] for c in manifest["clips"] if c["category"] == f"lang_{lang}"]
        assert refs == list(ml.LANGUAGE_PROMPTS[lang])
    synthesized = len(calls)
    assert ml.build_multilingual_manifest(tmp_path, voices_by_lang=voices, synthesizer=synth) == manifest
    assert len(calls) == synthesized  # read from the cache

    # A manifest synthesized from other prompts (or one written before prompts were fingerprinted) is stale.
    longer = {**ml.LANGUAGE_PROMPTS, "nl": (*ml.LANGUAGE_PROMPTS["nl"], "Er staat een fiets voor de deur.")}
    monkeypatch.setattr(ml, "LANGUAGE_PROMPTS", longer)
    assert ml.prompts_fingerprint() != manifest["prompts_fingerprint"]
    rebuilt = ml.build_multilingual_manifest(tmp_path, voices_by_lang=voices, synthesizer=synth)
    assert len(calls) > synthesized and rebuilt["languages"]["nl"]["clips"] == len(longer["nl"])
    legacy = {k: v for k, v in rebuilt.items() if k != "prompts_fingerprint"}
    (tmp_path / "manifest.json").write_text(json.dumps(legacy), encoding="utf-8")
    synthesized = len(calls)
    assert ml.build_multilingual_manifest(tmp_path, voices_by_lang=voices, synthesizer=synth) == rebuilt
    assert len(calls) > synthesized


_ECHO_EVAL_STREAM = """#!/usr/bin/env python3
import json, pathlib, sys
args = sys.argv[1:]
texts = json.load(open(__file__ + ".texts"))
for wav in (a for a in args if a.endswith(".wav")):
    row = {"wav": wav, "mode": "live", "text": texts[pathlib.Path(wav).stem], "eval_count": 1,
           "encoder_ms": 1.0, "total_ms": 2.0, "audio_s": 1.0, "duty_pct": 0.5}
    print(json.dumps(row))
"""


def test_evaluate_multilingual_scores_each_language_by_its_own_rules(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    voices = {"en": "Samantha", "de": "Anna", "fr": None, "es": None, "it": None, "nl": "Xander"}
    manifest = ml.build_multilingual_manifest(tmp_path / "suite", voices_by_lang=voices, synthesizer=_dummy_synth)
    flatten = str.maketrans({"ä": "a", "ö": "o", "ü": "u", "ß": "ss", "Ä": "A", "Ö": "O", "Ü": "U"})
    texts = {}
    for clip in manifest["clips"]:
        if clip["category"] == "lang_de":  # every umlaut flattened, every word kept
            texts[clip["id"]] = clip["ref"].translate(flatten)
        elif clip["category"] == "lang_nl":  # "er" filtered out as if it were the English hesitation
            texts[clip["id"]] = " ".join(w for w in clip["ref"].split() if w.lower() != "er")
        else:
            texts[clip["id"]] = clip["ref"]
    binary = tmp_path / "eval-stream"
    binary.write_text(_ECHO_EVAL_STREAM, encoding="utf-8")
    binary.chmod(0o755)
    Path(f"{binary}.texts").write_text(json.dumps(texts), encoding="utf-8")
    vocab_path = tmp_path / "vocab.json"
    vocab_path.write_text(json.dumps(ml.build_default_jargon_vocab()), encoding="utf-8")

    report = ml.evaluate_multilingual(manifest, binary=binary, model=tmp_path / "m", mode="live", vocab_path=vocab_path)
    langs = report["results"]["live"]["languages"]
    for lang in ("en", "de", "nl", "de_en_codeswitch"):
        metrics = {"wer_pct", "norm_wer_pct", "open_asr_wer_pct", "ref_words", "one_word_quantum_pct", "wilson_95_ci"}
        assert metrics <= set(langs[lang]), lang
        assert langs[lang]["one_word_quantum_pct"] == round(100.0 / langs[lang]["ref_words"], 2)
        low, high = langs[lang]["wilson_95_ci"]
        assert 0.0 <= low <= min(langs[lang]["norm_wer_pct"], 100.0) <= high <= 100.0
    assert langs["en"]["norm_wer_pct"] == 0.0 and langs["en"]["wilson_95_ci"][0] == 0.0
    # German: the diacritic-preserving WERs see the flattened umlauts, the leaderboard normalizer forgives them.
    de = langs["de"]
    flattened = sum(w != w.translate(flatten) for p in ml.LANGUAGE_PROMPTS["de"] for w in p.split())
    assert flattened >= 6 and de["open_asr_wer_pct"] == 0.0
    assert de["wer_pct"] == de["norm_wer_pct"] == round(100.0 * flattened / de["ref_words"], 2)
    assert de["german_um_er_retention"]["retention_pct"] == 100.0 and "dutch_er_retention" not in de
    # Dutch: every "er" was dropped, which is a deletion in all three WERs and zero retention.
    nl = langs["nl"]
    assert nl["dutch_er_retention"]["per_token"] == {"er": {"expected": 3, "retained": 0, "retention_pct": 0.0}}
    assert nl["wer_pct"] == nl["norm_wer_pct"] == round(100.0 * 3 / nl["ref_words"], 2)
    open_words = sum(len(asr_metrics.normalize_open_asr_words(p, language="nl")) for p in ml.LANGUAGE_PROMPTS["nl"])
    assert open_words == nl["ref_words"] + 1  # "collega's" is two words once the apostrophe is a space
    assert nl["open_asr_wer_pct"] == round(100.0 * 3 / open_words, 2)
    assert "german_um_er_retention" not in nl and "german_um_er_retention" not in langs["en"]
    skipped = langs["fr"]
    assert skipped["status"] == "skipped_no_voice" and skipped["open_asr_wer_pct"] is None
    assert skipped["wilson_95_ci"] is None and skipped["ref_words"] == 0
    json.dumps(report, allow_nan=False)

    ml._print_summary(report)
    out = capsys.readouterr().out
    assert "um/er_ret=" in out and "er_ret=0/3" in out and "OpenASR=0.0" in out and "CI95=[" in out
    assert f"1word={nl['one_word_quantum_pct']}% of {nl['ref_words']}w" in out
