"""Tests for WER alignment, canonical ITN normalization, prior-audit and probing statistics, and export tooling.

The Whistle exporter modules (``export/whistle/``) and ``scripts/keymap.py`` are standalone scripts, so they are
loaded by path.
"""

from __future__ import annotations

import argparse
import importlib.util
import itertools
import json
import shutil
import struct
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from scipy.stats import spearmanr

from ane_weights import asr_metrics as am
from ane_weights import prior_audit as pa
from ane_weights import probing
from ane_weights.audio import read_wav_f32, write_wav_f32
from ane_weights.eval import quality as eq
from ane_weights.types import BLANK_ID, JOINT_DIM, MELS, OUTPUTS, PRED_DIM, RATE, VOCAB

REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = Path.home() / "Library/Application Support/ane-dictate/parakeet"


def _load_script(relative: str) -> ModuleType:
    path = REPO_ROOT / relative
    spec = importlib.util.spec_from_file_location(f"_script_{path.stem}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


ir = _load_script("export/whistle/ir.py")
keymap = _load_script("scripts/keymap.py")
reference = _load_script("export/whistle/reference.py")


def _levenshtein(ref: list[str], hyp: list[str]) -> int:
    """Textbook full-matrix reference implementation, independent of both implementations under test."""
    d = [[max(i, j) if 0 in (i, j) else 0 for j in range(len(hyp) + 1)] for i in range(len(ref) + 1)]
    for i, j in itertools.product(range(1, len(ref) + 1), range(1, len(hyp) + 1)):
        d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]))
    return d[len(ref)][len(hyp)]


# --- WER alignment -----------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("ref", "hyp", "expected"),
    [
        ("a b c", "a b c", (0, 0, 0)),
        ("a b c", "a x c", (1, 0, 0)),
        ("a b c", "a c", (0, 1, 0)),
        ("a c", "a b c", (0, 0, 1)),
        ("a b c d", "x b d e", (1, 1, 1)),  # not the equally cheap 3 substitutions: keeps "d" matched
        ("the cat sat", "", (0, 3, 0)),
        ("", "two words", (0, 0, 2)),
        ("", "", (0, 0, 0)),
    ],
)
def test_edit_ops_known_alignments(ref: str, hyp: str, expected: tuple[int, int, int]) -> None:
    assert am.edit_ops(ref.split(), hyp.split()) == expected


def test_edit_ops_is_optimal_and_conserves_lengths() -> None:
    rng = np.random.default_rng(0)
    for _ in range(300):
        ref = [str(t) for t in rng.integers(0, 4, rng.integers(0, 9))]
        hyp = [str(t) for t in rng.integers(0, 4, rng.integers(0, 9))]
        s, d, i = am.edit_ops(ref, hyp)
        distance = _levenshtein(ref, hyp)
        assert s + d + i == distance
        assert i - d == len(hyp) - len(ref)
        assert min(s, d, i) >= 0 and s + d <= len(ref) and s + i <= len(hyp)
        assert s == _min_substitutions(ref, hyp, distance)


def _min_substitutions(ref: list[str], hyp: list[str], distance: int) -> int:
    """Fewest substitutions over every alignment of the given total cost, by exhaustive search."""
    best = [len(ref) + len(hyp) + 1]

    def walk(i: int, j: int, cost: int, subs: int) -> None:
        if cost > distance or subs >= best[0]:
            return
        if i == len(ref) and j == len(hyp):
            best[0] = subs
            return
        if i < len(ref) and j < len(hyp):
            mismatch = ref[i] != hyp[j]
            walk(i + 1, j + 1, cost + mismatch, subs + mismatch)
        if i < len(ref):
            walk(i + 1, j, cost + 1, subs)
        if j < len(hyp):
            walk(i, j + 1, cost + 1, subs)

    walk(0, 0, 0, 0)
    return best[0]


def _row(category: str, ref: str, hyp: str, **stream: object) -> dict:
    """A clip scored as eval-stream would report it; `stream` adds the optional streaming metadata of its row."""
    row = {"wav": "/t/clip.wav", "text": hyp, "eval_count": 1, "encoder_ms": 20.0, "total_ms": 25.0, "audio_s": 2.0}
    return am.score_row({"category": category, "wav": "/t/clip.wav", "ref": ref}, {**row, "duty_pct": 1.0, **stream})


def test_summarize_empty_reference_is_undefined_not_zero() -> None:
    rows = [
        _row("speech", "Mr. Smith isn't here", "mister smith is not there"),
        _row("nonspeech_disturbances", "", "yeah okay"),
    ]
    summary = am.summarize(rows)
    assert summary["overall_speech_wer_pct"] == 100.0  # raw: mr/mister, isn't/is, +not, here/there over 4 words
    assert summary["normalized_speech_wer_pct"] == 20.0  # canonical: only here/there over 5 words
    assert summary["nonspeech_hallucinated_words"] == 2
    assert summary["categories"]["nonspeech_disturbances"]["wer_pct"] is None
    assert summary["categories"]["nonspeech_disturbances"]["norm_wer_pct"] is None
    assert summary["categories"]["speech"]["duty_pct"] == 1.0
    json.dumps(summary, allow_nan=False)

    only_empty = am.summarize([_row("nonspeech_disturbances", "", "yeah")])
    assert only_empty["overall_speech_wer_pct"] is None
    assert only_empty["normalized_speech_wer_pct"] is None
    assert am.format_pct(None) == "n/a" and am.format_pct(12.345) == "12.35%"
    assert "Overall WER: 100.00%" in am.format_wer_table("cfg", summary)
    # Hallucinated characters, like hallucinated words, are no error rate without a reference.
    assert summary["categories"]["nonspeech_disturbances"]["cer_pct"] is None
    assert summary["overall_speech_cer_pct"] == summary["categories"]["speech"]["cer_pct"]
    assert only_empty["overall_speech_cer_pct"] is None and only_empty["normalized_speech_cer_pct"] is None
    # Rows without eval-stream streaming metadata have no latency, calibration or real-time factor.
    for key in ("mean_commit_lag_ms", "p90_commit_lag_ms", "ece", "wall_ms", "rtfx"):
        assert summary[key] is None, key
    assert summary["audio_s"] == 4.0


# --- CER, technical recall, punctuation, calibration, commit lag -------------------------------------------


def _char_levenshtein(a: str, b: str) -> int:
    return _levenshtein(list(a), list(b))


def test_char_distance_matches_textbook_levenshtein() -> None:
    assert am.char_distance("kitten", "sitting") == 3
    assert am.char_distance("", "") == 0 and am.char_distance("abc", "") == 3 and am.char_distance("", "ab") == 2
    assert am.char_distance("flaw", "lawn") == 2 and am.char_distance("a", "a") == 0
    rng = np.random.default_rng(3)
    alphabet = list("ab c\u00e9\u4e2d")
    for _ in range(400):
        a = "".join(rng.choice(alphabet, rng.integers(0, 14)))
        b = "".join(rng.choice(alphabet, rng.integers(0, 14)))
        assert am.char_distance(a, b) == _char_levenshtein(a, b), (a, b)
    # Longer than a machine word, where the bit-vector spans several limbs.
    for _ in range(20):
        a = "".join(rng.choice(alphabet, rng.integers(60, 200)))
        b = "".join(rng.choice(alphabet, rng.integers(60, 200)))
        assert am.char_distance(a, b) == _char_levenshtein(a, b)


def test_cer_separates_spelling_slips_from_wrong_words() -> None:
    slip = _row("speech", "the ANE runs the encoder", "the an and runs the encoder")
    wrong = _row("speech", "the ANE runs the encoder", "the cat dog runs the encoder")
    assert (slip["sub"], slip["ins"]) == (wrong["sub"], wrong["ins"]) == (1, 1)  # the same WER
    assert slip["ref_chars"] == wrong["ref_chars"] == len("the ane runs the encoder")
    assert slip["char_errors"] == 4 and wrong["char_errors"] == 6  # "ane" -> "an and" keeps "an"; "cat dog" only "a"
    assert slip["cer_pct"] == round(400 / 24, 2) and wrong["cer_pct"] == 25.0
    assert slip["cer_pct"] < wrong["cer_pct"]

    itn = _row("speech", "It costs $5 at 8:45 a.m.", "it costs five dollars at 8:45 AM")
    assert itn["cer_pct"] > 0.0 and itn["norm_cer_pct"] == 0.0 and itn["norm_char_errors"] == 0
    summary = am.summarize([slip, wrong, _row("nonspeech_disturbances", "", "uh")])
    assert summary["overall_speech_cer_pct"] == round(100 * 10 / 48, 2)
    assert summary["categories"]["speech"]["cer_pct"] == summary["overall_speech_cer_pct"]
    assert summary["categories"]["speech"]["norm_cer_pct"] == summary["normalized_speech_cer_pct"]


def test_technical_tokens_and_recall() -> None:
    ref = "Export FP16 weights to model_v2.bin via I/O on the ANE, real-time, at 16 kHz; the tokenizer waits."
    assert am.technical_tokens(ref) == ["fp16", "model_v2.bin", "i/o", "ane", "real-time", "16", "tokenizer"]
    assert am.technical_tokens("Mr. Smith went home - quietly. I agree.") == []
    # An all-capitals transcript has no acronyms to tell apart; its numbers and terms still count.
    assert am.technical_tokens("MISTER QUILTER READ THE NEURAL CODEC PAPER IN 1987") == ["neural", "codec", "1987"]
    assert "quantization" in am.TECHNICAL_TERMS and all(t == t.casefold() for t in am.TECHNICAL_TERMS)

    assert am.tech_recall_counts(ref, ref.lower()) == (7, 7)  # case-insensitive
    garbled = "export fp sixteen weights to model v2 bin via IO on the an and real time"
    assert am.tech_recall_counts(ref, garbled) == (0, 7)
    assert am.tech_recall_counts(ref, '"FP16" (ANE) tokenizer.') == (3, 7)  # punctuation around a token is ignored
    assert am.tech_recall_counts("the ANE and the ANE", "the ANE and the an and") == (1, 2)  # one hit per token
    assert am.tech_recall_counts("no jargon here", "none") == (0, 0)

    hit = _row("speech", "the ANE uses FP16", "the ANE uses FP16")
    miss = _row("speech", "the ANE uses FP16", "the an and uses FP 16")
    plain = _row("plain", "nothing special", "nothing special")
    assert (hit["tech_recall_pct"], miss["tech_recall_pct"], plain["tech_recall_pct"]) == (100.0, 0.0, None)
    summary = am.summarize([hit, miss, plain])
    assert summary["tech_recall_pct"] == summary["categories"]["speech"]["tech_recall_pct"] == 50.0
    assert summary["categories"]["plain"]["tech_recall_pct"] is None


def test_punct_marks_and_f1() -> None:
    assert am.punct_marks("Well, Mr. Smith paid $3.50, 1,987 times. Really? Yes.") == {",": 2, ".": 2, "?": 1}
    assert am.punct_marks("At 8:45 a.m. we left") == {} and am.punct_marks('He said "go." (Now.)') == {".": 2}
    assert am.punct_f1_counts("One, two. Three?", "One, two. Three?") == (3, 3, 3)
    assert am.punct_f1_counts("One, two. Three?", "One two three") == (0, 3, 0)
    assert am.punct_f1_counts("One, two, three.", "One. Two. Three.") == (1, 3, 3)  # commas turned into periods

    same = _row("speech", "One, two. Three?", "one, two. three?")
    none = _row("speech", "One, two. Three?", "one two three")
    extra = _row("speech", "one two", "One. Two.")
    bare = _row("speech", "one two", "one two")
    assert [r["punct_f1_pct"] for r in (same, none, extra, bare)] == [100.0, 0.0, 0.0, None]
    # Micro-averaged: 3 matched of 6 reference and 5 hypothesis marks.
    assert am.summarize([same, none, extra, bare])["punct_f1_pct"] == round(100 * 2 * 3 / 11, 2)


def test_hyp_word_hits_agree_with_edit_ops() -> None:
    assert am.hyp_word_hits("a b c d".split(), "x b d e".split()) == [False, True, True, False]
    assert am.hyp_word_hits([], ["a"]) == [False] and am.hyp_word_hits(["a"], []) == []
    rng = np.random.default_rng(5)
    for _ in range(300):
        ref = [str(t) for t in rng.integers(0, 4, rng.integers(0, 9))]
        hyp = [str(t) for t in rng.integers(0, 4, rng.integers(0, 9))]
        hits = am.hyp_word_hits(ref, hyp)
        s, d, _ = am.edit_ops(ref, hyp)
        assert len(hits) == len(hyp) and sum(hits) == len(ref) - s - d
        # The matched words are a common subsequence of both texts.
        matched, at = [w for w, hit in zip(hyp, hits, strict=True) if hit], 0
        for word in matched:
            at = ref.index(word, at) + 1

    # A word of several tokens is right only if all of them are; one without a token is not scored.
    assert am.word_correctness("it costs 28 75 now", "It costs $28.75 - now!") == [True, True, True, None, True]
    assert am.word_correctness("it costs 28 80 now", "It costs $28.75 now") == [True, True, False, True]
    assert am.word_correctness("", "uh huh") == [False, False]
    # Words are split as eval-stream splits them (space, tab, CR, LF), so its confidences stay aligned.
    assert am.word_correctness("a b c", "a\u00a0b\tc\n") == [True, True]


def test_calibration_bins_and_ece() -> None:
    bins = am.calibration_bins([0.95, 0.95, 0.55, 0.15, None, 1.0, 0.0], [True, False, True, False, True, True, False])
    assert [cell[0] for cell in bins] == [1, 1, 0, 0, 0, 1, 0, 0, 0, 3]  # 1.0 falls in the last bin, 0.0 in the first
    assert bins[9][2] == 2 and bins[9][1] == pytest.approx(2.9)
    # |0 - 0| + |0 - 0.15| + |1 - 0.55| + |2 - 2.9| over 6 words
    assert am.expected_calibration_error(bins) == pytest.approx(1.5 / 6)
    assert am.expected_calibration_error(am.calibration_bins([1.0, 0.0], [True, False])) == 0.0
    assert am.expected_calibration_error(am.calibration_bins([1.0, 1.0], [False, False])) == 1.0
    assert am.expected_calibration_error(am.calibration_bins([None], [True])) is None
    for bad in (1.5, -0.1, float("nan")):
        with pytest.raises(ValueError, match="confidence outside"):
            am.calibration_bins([bad], [True])
    with pytest.raises(ValueError, match="2 confidences for 1 words"):
        am.calibration_bins([0.5, 0.5], [True])


def test_streaming_metadata_gives_lag_ece_and_rtfx() -> None:
    first = _row(
        "speech",
        "the quick brown fox",
        "the quick brown box",
        word_confs=[0.95, 0.95, 0.95, 0.55],
        word_lags_ms=[400.0, 600.0, None, 1000.0],
        wall_ms=40.0,
    )
    assert first["commit_lags_ms"] == [400.0, 600.0, 1000.0]
    assert (first["mean_commit_lag_ms"], first["p90_commit_lag_ms"]) == (666.7, 1000.0)
    assert first["ece"] == pytest.approx((abs(3 - 2.85) + 0.55) / 4)
    second = _row(
        "speech",
        "jumps over",
        "jumps - over",
        word_confs=[0.85, 0.99, None],  # the dash is no word, and "over" has no confidence
        word_lags_ms=[200.0] * 3,
        wall_ms=60.0,
    )
    assert second["calibration_bins"][8] == [1, 0.85, 1] and sum(c[0] for c in second["calibration_bins"]) == 1
    noise = _row("nonspeech_disturbances", "", "yeah", word_confs=[0.35], word_lags_ms=[800.0], wall_ms=100.0)

    summary = am.summarize([first, second, noise])
    lags = [400.0, 600.0, 1000.0, 200.0, 200.0, 200.0, 800.0]
    assert summary["mean_commit_lag_ms"] == round(sum(lags) / 7, 1) and summary["p90_commit_lag_ms"] == 1000.0
    assert summary["categories"]["speech"]["mean_commit_lag_ms"] == round(2600 / 6, 1)
    assert summary["categories"]["speech"]["p90_commit_lag_ms"] == 1000.0
    assert am.nearest_rank(lags, 50) == 400.0 and am.nearest_rank([7.0], 90) == 7.0
    # Pooled over all words with a confidence: bins 9 (3 words), 8, 5 and the hallucinated word in bin 3.
    assert summary["ece"] == pytest.approx((0.15 + 0.15 + 0.55 + 0.35) / 6, abs=1e-4)
    assert summary["categories"]["nonspeech_disturbances"]["ece"] == 0.35
    assert summary["wall_ms"] == 200.0 and summary["audio_s"] == 6.0 and summary["rtfx"] == 30.0
    json.dumps(summary, allow_nan=False)

    table = am.format_wer_table("cfg", summary)
    assert "| WER % | Norm WER % | CER % | TechRec % | PunctF1 | Lag ms | ECE | Enc Duty % |" in table
    assert "Lag ms: 486 (p90 1000)" in table and "RTFx: 30.0" in table and "ECE: 0.200" in table
    assert "| `nonspeech_disturbances` | 0 | (1 words) | (1 words) | n/a | n/a | n/a | 800 | 0.350 | 1.00% |" in table

    # Per-clip statistics without word lags (another producer of rows) aggregate over clips.
    clip_a = _row("speech", "a b", "a b", mean_commit_lag_ms=500.0, p90_commit_lag_ms=900.0)
    clip_b = _row("speech", "a b", "a b", mean_commit_lag_ms=700.0, p90_commit_lag_ms=1100.0)
    batch = _row("speech", "a b", "a b", word_lags_ms=[None, None], mean_commit_lag_ms=None)
    by_clip = am.summarize([clip_a, clip_b, batch, first])
    assert by_clip["mean_commit_lag_ms"] == round((500 + 700 + 666.7) / 3, 1) and by_clip["p90_commit_lag_ms"] == 1100.0
    assert by_clip["wall_ms"] is None and by_clip["rtfx"] is None  # not every clip was timed
    assert am.summarize([batch])["mean_commit_lag_ms"] is None

    with pytest.raises(ValueError, match="1 word_confs for 2 words"):
        _row("speech", "a b", "a b", word_confs=[0.5])


def test_plan_runs_shares_one_load_per_model() -> None:
    configs = [
        ("parakeet-ane", "q8", "live"),
        ("parakeet-coreml", "q4", "batch"),
        ("parakeet-ane", "q8", "batch"),
        ("parakeet-mlx", "q4", "batch"),
        ("parakeet-ane", "q8", "live"),
    ]
    assert am.plan_runs(configs) == [
        ("parakeet-ane", "q8", ("batch", "live")),
        ("parakeet-coreml", "q4", ("batch",)),
        ("parakeet-mlx", "q4", ("batch",)),
    ]
    assert am.plan_runs([]) == []
    with pytest.raises(ValueError, match="unknown mode"):
        am.plan_runs([("parakeet-ane", "q8", "stream")])
    assert [am.mode_argument(m) for m in (("batch",), ("live",), ("batch", "live"))] == ["batch", "live", "both"]
    for bad in ((), ("live", "batch"), ("stream",), ("batch", "batch")):
        with pytest.raises(ValueError, match="expected one of"):
            am.mode_argument(bad)

    rows = [{"wav": w, "mode": m} for w in ("a", "b") for m in ("batch", "live")]
    split = am.split_rows_by_mode(rows, ("batch", "live"))
    assert [r["wav"] for r in split["batch"]] == ["a", "b"] == [r["wav"] for r in split["live"]]
    assert am.split_rows_by_mode([], ("live",)) == {"live": []}
    with pytest.raises(RuntimeError, match="mode 'live' in a run of"):
        am.split_rows_by_mode(rows, ("batch",))
    with pytest.raises(RuntimeError, match="mode None"):
        am.split_rows_by_mode([{"wav": "a"}], ("batch",))


# --- eval_quality harness: suite cache and single-load runs ------------------------------------------------

_FAKE_EVAL_STREAM = """#!/usr/bin/env python3
import json, sys
args = sys.argv[1:]
mode = args[args.index("--mode") + 1]
wavs = [a for i, a in enumerate(args) if a.endswith(".wav") and args[i - 1] != "--mode"]
with open(__file__ + ".calls", "a") as log:
    log.write(json.dumps({"mode": mode, "backend": args[args.index("--backend") + 1], "wavs": len(wavs)}) + "\\n")
for wav in wavs:
    for m in (["batch", "live"] if mode == "both" else [mode]):
        text = "" if "nonspeech" in wav else "hello there world"
        words = text.split()
        print(json.dumps({"wav": wav, "mode": m, "audio_s": 2.0, "eval_count": 1, "tick_count": 10,
                          "frontend_ms": 1.0, "encoder_ms": 20.0, "decoder_ms": 4.0, "total_ms": 25.0, "wall_ms": 50.0,
                          "duty_pct": 1.0, "word_confs": [0.9] * len(words),
                          "word_lags_ms": [600.0 if m == "live" else None] * len(words), "text": text}))
"""


def _fake_synth(calls: list[str]):
    def synth(text: str, out_wav: Path, voice: str) -> np.ndarray:
        calls.append(text)
        n = 400 * len(text)
        audio = (0.2 * np.sin(2 * np.pi * 180.0 * np.arange(n) / RATE)).astype(np.float32)
        write_wav_f32(out_wav, audio)  # as `say` does: the raw rendering lands next to the clips
        return audio

    return synth


def test_eval_quality_suite_is_cached_by_fingerprint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    monkeypatch.setattr(eq, "synthesize_say", _fake_synth(calls))
    cache = tmp_path / "cache"

    items = eq.cached_suite(cache, None)
    synthesized = len(calls)
    assert synthesized == len(eq.DICTATION_CLAUSES) + sum(len(c) for _, c, _ in eq.PAUSE_SENTENCES) + 3
    suite_dir = cache / eq.suite_fingerprint(None)
    assert [p.name for p in cache.iterdir()] == [suite_dir.name]  # no staging directory is left behind
    assert all(Path(it["wav"]).parent == suite_dir and Path(it["wav"]).is_file() for it in items)
    wav_names = [Path(it["wav"]).name for it in items]
    assert sorted(p.name for p in suite_dir.iterdir()) == sorted([eq.SUITE_MANIFEST, *wav_names])
    assert {it["category"] for it in items} >= {"clean_dictation", "clause_pauses_breaths", "nonspeech_disturbances"}

    # A second benchmark run reads the cache: nothing is synthesized, and the clips are the same bytes.
    audio = {it["wav"]: Path(it["wav"]).read_bytes() for it in items}
    assert eq.cached_suite(cache, None) == items and len(calls) == synthesized
    # --rebuild synthesizes again; the deterministic suite comes out identical.
    assert eq.cached_suite(cache, None, rebuild=True) == items and len(calls) == 2 * synthesized
    assert {it["wav"]: Path(it["wav"]).read_bytes() for it in items} == audio
    # An incomplete entry is not trusted.
    Path(items[0]["wav"]).unlink()
    assert eq.load_cached_suite(suite_dir) is None
    assert eq.cached_suite(cache, None) == items and len(calls) == 3 * synthesized

    # The human clips are part of the key: a suite with them does not reuse the one without.
    human = tmp_path / "human"
    human.mkdir()
    write_wav_f32(human / "h0.wav", (0.1 * np.sin(np.arange(RATE) / 9.0)).astype(np.float32))
    (human / "manifest.json").write_text(json.dumps([{"id": "h0", "wav": "h0.wav", "ref": "hello there world"}]))
    assert eq.suite_fingerprint(human) != eq.suite_fingerprint(None)
    with_human = eq.cached_suite(cache, human)
    assert len(with_human) > len(items) and with_human[0]["category"] == "clean_human"
    write_wav_f32(human / "h0.wav", (0.1 * np.sin(np.arange(RATE) / 7.0)).astype(np.float32))
    assert eq.suite_fingerprint(human) not in {p.name for p in cache.iterdir()}  # other audio, other suite


def test_eval_quality_runs_both_modes_in_one_eval_stream_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(eq, "synthesize_say", _fake_synth([]))
    items = eq.cached_suite(tmp_path / "cache", None)
    binary = tmp_path / "eval-stream"
    binary.write_text(_FAKE_EVAL_STREAM)
    binary.chmod(0o755)

    names = ["parakeet-ane:q8:batch", "parakeet-ane:q8:live", "parakeet-mlx:q4:batch", "parakeet-coreml:q4:live"]
    configs = [(cfg, *am.parse_config(cfg)) for cfg in names]
    results = eq.evaluate(str(binary), "/model", configs, items)
    calls = [json.loads(line) for line in Path(f"{binary}.calls").read_text().splitlines()]
    assert calls == [
        {"mode": "both", "backend": "parakeet-ane", "wavs": len(items)},  # q8 batch + live: one model load
        {"mode": "batch", "backend": "parakeet-mlx", "wavs": len(items)},
        {"mode": "live", "backend": "parakeet-coreml", "wavs": len(items)},
    ]
    assert list(results) == names
    assert results["parakeet-ane:q8:live"]["mean_commit_lag_ms"] == 600.0
    assert results["parakeet-ane:q8:batch"]["mean_commit_lag_ms"] is None
    assert results["parakeet-ane:q8:batch"]["rtfx"] == 40.0 and results["parakeet-ane:q8:batch"]["ece"] is not None
    out = capsys.readouterr().out
    assert [line.split(" | ")[0] for line in out.splitlines() if line.startswith("===")] == [f"=== {n}" for n in names]
    json.dumps(results, allow_nan=False)

    failing = tmp_path / "failing"
    failing.write_text("#!/bin/sh\necho boom >&2\nexit 3\n")
    failing.chmod(0o755)
    with pytest.raises(RuntimeError, match=r"failed \(3\): boom"):
        eq.run_eval(str(failing), "/model", "parakeet-ane", "q8", ("batch",), items)


def test_pair_rows_rejects_missing_or_reordered_results() -> None:
    items = [{"wav": "/t/a.wav"}, {"wav": "/t/b.wav"}]
    am.pair_rows(items, [{"wav": "/t/a.wav"}, {"wav": "/t/b.wav"}])
    with pytest.raises(RuntimeError, match="expected 2 result rows, got 1"):
        am.pair_rows(items, [{"wav": "/t/a.wav"}])
    with pytest.raises(RuntimeError, match="was expected"):
        am.pair_rows(items, [{"wav": "/t/b.wav"}, {"wav": "/t/a.wav"}])


def test_parse_config() -> None:
    assert am.parse_config("parakeet-ane:q8:live") == ("parakeet-ane", "q8", "live")
    for bad in ("parakeet-ane:q8", "parakeet-ane:q8:stream", "a:b:batch:c", ":q8:batch"):
        with pytest.raises(ValueError, match="expected backend:precision:mode"):
            am.parse_config(bad)


# --- canonical ASR / ITN normalization ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        ("Mr. Smith met Mrs. Jones.", "mister smith met missus jones"),
        ("Dr Who and Prof. X", "doctor who and professor x"),
        ("Mr. Smith's hat", "mister smith's hat"),
        ("Mr.'s", "mister's"),
        ("St. Louis", "saint louis"),
        ("Capt. Kirk, Jr.", "captain kirk junior"),
        ("He can't, won't and doesn't.", "he can not will not and does not"),
        ("I cannot", "i can not"),
        ("don’t ‘quote’ “me”", "do not quote me"),
        ("the boys' 'tis", "the boys tis"),
        ("Hello, world! (Really?) Yes; well: no...", "hello world really yes well no"),
        ("state-of-the-art — twenty-one", "state of the art twenty one"),
        ("snake_case", "snake case"),
        ("the colour of the theatre", "the color of the theater"),
        ("OK", "okay"),
        ("café ＡＢ", "café ab"),
        ("21 apples", "twenty one apples"),
        ("1,250 items", "twelve fifty items"),
        ("12,500 items", "twelve thousand five hundred items"),
        ("1,000,000", "one million"),
        ("pi is 3.14", "pi is three point one four"),
        ("0.5", "zero point five"),
        ("the 1st, 2nd, 3rd, 12th, 20th and 21st", "the first second third twelfth twentieth and twenty first"),
        ("50% off", "fifty percent off"),
        ("$5 or $1", "five dollars or one dollar"),
        ("$3.50", "three dollars fifty cents"),
        ("in 1984.", "in nineteen eighty four"),
        ("in 1900 and 1905", "in nineteen hundred and nineteen oh five"),
        ("2,024 and 2024", "two thousand twenty four and two thousand twenty four"),
        ("agent 007", "agent zero zero seven"),
        ("at 12:30", "at twelve thirty"),
        ("1,2,3", "one two three"),
        ("5kg in the 1990s", "5kg in the 1990s"),
        ("", ""),
        ("' -- ...", ""),
    ],
)
def test_normalize_asr_words_canonical_forms(written: str, spoken: str) -> None:
    assert am.normalize_asr_words(written) == spoken.split()
    assert am.normalize_asr_words(spoken) == spoken.split()  # canonical text is a fixed point


@pytest.mark.parametrize(
    "readings",
    [
        # One value, every way it is written or read: the canonical form is a function of the value.
        ("1987", "1,987", "nineteen eighty seven", "nineteen hundred eighty seven", "19 87",
         "nineteen hundred and eighty-seven", "one thousand nine hundred and eighty seven"),
        ("1400", "1,400", "fourteen hundred", "one thousand four hundred"),
        ("1905", "nineteen oh five", "nineteen hundred five", "nineteen hundred and five"),
        ("2023", "twenty twenty three", "two thousand twenty-three", "two thousand and twenty three"),
        ("2004", "two thousand four", "two thousand and four", "twenty oh four"),
        ("250", "two hundred fifty", "two hundred and fifty"),
        ("4,250", "4250", "four thousand two hundred and fifty", "forty two fifty", "forty two hundred fifty"),
        ("101,000", "one hundred and one thousand"),
        ("1,002,003", "one million two thousand and three"),
        ("121st", "one hundred and twenty first"),
        ("10:05", "ten oh five", "ten zero five"),
        ("10:30", "ten thirty", "10 30"),
        ("8:45 AM", "8:45 a.m.", "8, 45 a.m.", "8:45am", "eight forty five A.M."),
        ("200 Hz", "200Hz", "two hundred hertz"),
        ("16 kHz", "16kHz", "sixteen kilohertz"),
        ("$19.00", "$19", "nineteen dollars"),
        ("$1.00", "$1", "one dollar"),
        ("$2 million", "two million dollars", "$2,000,000"),
        ("$3.5 million", "three point five million dollars"),
        ("$28.75", "twenty eight dollars seventy five cents"),
    ],
)
def test_normalize_asr_words_readings_of_one_value_agree(readings: tuple[str, ...]) -> None:
    canonical = am.normalize_asr_words(readings[0])
    for reading in readings[1:]:
        assert am.normalize_asr_words(reading) == canonical, reading
    assert am.normalize_asr_words(" ".join(canonical)) == canonical


def test_normalize_asr_words_spoken_cardinals_match_digits() -> None:
    """Digits, grouped digits, the US cardinal and the British one with "and" normalize alike for every value."""
    rng = np.random.default_rng(7)
    values = [*range(0, 2200), *(int(v) for v in rng.integers(0, 10**12, size=1500))]
    for n in values:
        words = am.cardinal_words(n)
        british: list[str] = []
        for i, word in enumerate(words):
            british.append(word)
            if word == "hundred" and i + 1 < len(words) and words[i + 1] not in ("thousand", "million", "billion"):
                british.append("and")
        canonical = am.normalize_asr_words(str(n))
        for form in (f"{n:,}", " ".join(words), " ".join(british)):
            assert am.normalize_asr_words(form) == canonical, (n, form)
        assert am.normalize_asr_words(" ".join(canonical)) == canonical, n


def test_normalize_asr_words_keeps_distinct_numbers_apart() -> None:
    norm = am.normalize_asr_words
    assert norm("1900 and 1905") == "nineteen hundred and nineteen oh five".split()  # "and" between two numbers
    assert norm("one thousand two thousand") == "one thousand two thousand".split()
    assert norm("two thousand and four hundred") == "two thousand and four hundred".split()
    assert norm("seven thirty") == ["seven", "thirty"] != norm("730")
    assert norm("one two three") == ["one", "two", "three"] != norm("123")
    assert norm("agent 007") == ["agent", "zero", "zero", "seven"] != norm("agent 7")
    assert norm("black and one white") == ["black", "and", "one", "white"]
    assert norm("3.14") == "three point one four".split() != norm("3.41")
    assert norm("$19.05") != norm("$19.50") != norm("$19")
    assert norm("8 AM") != norm("8 PM")
    assert norm("1987") != norm("1978") and norm("2 million") != norm("2 billion")
    assert norm("I am a.") == ["i", "am", "a"]  # not a meridiem


# --- language-aware normalization, the OpenASR dual normalizer and hesitations -----------------------------


def test_normalize_asr_words_default_is_the_english_normalizer() -> None:
    text = "Mr. Smith isn't here; St. Mary's colour cost $5 in 1987."
    assert am.normalize_asr_words(text) == am.normalize_asr_words(text, language="en")
    assert am.normalize_asr_words(text, language=None) == am.normalize_asr_words(text, language="en")
    assert am.normalize_asr_words(text, language="en_GB") == am.normalize_asr_words(text)
    assert am.normalize_asr_words(text)[:5] == ["mister", "smith", "is", "not", "here"]
    assert am.is_english_language(None) and am.is_english_language("en-US")
    assert not am.is_english_language("auto") and not am.is_english_language("de") and not am.is_english_language("tr")
    with pytest.raises(ValueError, match="empty language code"):
        am.normalize_asr_words("a", language=" ")


def test_auto_language_never_runs_english_itn() -> None:
    # Clips tagged language="auto" may be non-English and must NEVER pass through English ITN.
    assert not am.is_english_language("auto")
    assert not am.is_english_language("AUTO")
    assert am.normalize_asr_words("St. Gallen isn't colour $5 1987", language="auto") == [
        "st", "gallen", "isn't", "colour", "5", "1987"
    ]
    assert am.normalize_asr_words("Die Straße ist schön – über Köln!", language="auto") == [
        "die", "straße", "ist", "schön", "über", "köln"
    ]
    assert am.normalize_open_asr_words("Die Straße ist schön!", language="auto") == [
        "die", "strasse", "ist", "schon"
    ]
    assert am.normalize_open_asr_words("Mr. Smith isn't 1987", language="auto") == [
        "mr", "smith", "isn", "t", "1987"
    ]
    # words_with_terminal_punct must not expand "$5.50" or "3.5" via English ITN for lang="auto".
    assert [w for w, _ in am.words_with_terminal_punct("3.5 €", lang="auto")] == ["3", "5"]
    meta = {"eval_count": 1, "encoder_ms": 10.0, "total_ms": 12.0, "audio_s": 1.0, "duty_pct": 1.0}
    row = am.score_row(
        {"category": "auto_de", "wav": "/t/a.wav", "ref": "Die Straße kostet 5 €.", "language": "auto"},
        {"wav": "/t/a.wav", "text": "Die Strasse kostet 5 €.", **meta},
    )
    assert (row["wer_pct"], row["norm_wer_pct"], row["open_asr_wer_pct"]) == (25.0, 25.0, 0.0)
    assert (row["ref_words"], row["norm_ref_words"], row["open_asr_ref_words"]) == (4, 4, 4)


@pytest.mark.parametrize("language", ["de", "fr", "es", "it", "nl", "pl", "tr", "de_DE", "fr-CA"])
def test_normalize_asr_words_applies_no_english_rule_to_other_languages(language: str) -> None:
    norm = am.normalize_asr_words
    # No title ("St. Gallen"), contraction, UK->US spelling or number rule of English.
    assert norm("St. Gallen isn't colour", language=language) == ["st", "gallen", "isn't", "colour"]
    assert norm("Um 5 Uhr, der 21st, 50%", language=language) == ["um", "5", "uhr", "der", "21st", "50"]
    assert norm("die nineteen eighty seven", language=language) == ["die", "nineteen", "eighty", "seven"]
    assert norm("Dr. Mr ok", language=language) == ["dr", "mr", "ok"]


def test_normalize_asr_words_keeps_diacritics_and_inner_apostrophes() -> None:
    norm = am.normalize_asr_words
    assert norm("Die Straße ist schön – über Köln!", language="de") == ["die", "straße", "ist", "schön", "über", "köln"]
    assert norm("L’école, d'accord ! Ça va ?", language="fr") == ["l'école", "d'accord", "ça", "va"]
    assert norm("«Où est-ce ?» 'été'", language="fr") == ["où", "est", "ce", "été"]  # edge quotes are not letters
    assert norm("¿Dónde está el niño?", language="es") == ["dónde", "está", "el", "niño"]
    assert norm("Perché è così", language="it") == ["perché", "è", "così"]
    assert norm("Eén collega's", language="nl") == ["eén", "collega's"]
    # A dropped accent is a different word; composed and decomposed forms of one letter are the same word.
    assert norm("prüft", language="de") != norm("pruft", language="de")
    assert norm("école", language="fr") == norm("école", language="fr") == ["école"]
    # Turkish pairs I/ı and İ/i; str.lower() alone would write "i" and "i" + U+0307.
    assert norm("IŞIK İstanbul ağaç", language="tr") == ["ışık", "istanbul", "ağaç"]
    assert norm("ILIK", language="tr") != norm("ILIK", language="de")


def test_normalize_open_asr_words_folds_diacritics_outside_english() -> None:
    open_asr = am.normalize_open_asr_words
    english = "Mr. Smith isn't here in 1987."
    for language in (None, "en"):
        assert open_asr(english, language=language) == am.normalize_asr_words(english, language="en")
    assert open_asr(english) == am.normalize_asr_words(english)
    german = "Die Straße ist schön – über Köln!"
    assert open_asr(german, language="de") == ["die", "strasse", "ist", "schon", "uber", "koln"]
    ligatures = "Œuvre CÆSAR Søren Łódź Đak ısı"
    assert open_asr(ligatures, language="pl") == ["oeuvre", "caesar", "soren", "lodz", "dak", "isi"]
    french = "L’école, d'accord – est-ce prêt ?"
    assert open_asr(french, language="fr") == ["l", "ecole", "d", "accord", "est", "ce", "pret"]
    assert open_asr("niño façade 50 % €", language="es") == ["nino", "facade", "50"]
    assert open_asr("IŞIK İstanbul", language="tr") == ["isik", "istanbul"]
    assert open_asr("école", language="fr") == open_asr("école", language="fr") == ["ecole"]
    # English rules stay out of it here too.
    assert open_asr("St. Gallen isn't", language="de") == ["st", "gallen", "isn", "t"]
    # The two normalizers disagree exactly on diacritics: the strict one catches a flattened umlaut.
    ref, hyp = "Er prüft die Tür.", "Er pruft die Tur."
    assert open_asr(ref, language="de") == open_asr(hyp, language="de")
    assert am.normalize_asr_words(ref, language="de") != am.normalize_asr_words(hyp, language="de")


def test_score_row_reports_three_wers_in_the_clips_language() -> None:
    meta = {"eval_count": 1, "encoder_ms": 20.0, "total_ms": 25.0, "audio_s": 2.0, "duty_pct": 1.0}
    item = {"category": "lang_de", "wav": "/t/de.wav", "ref": "Er prüft die Tür um acht.", "language": "de"}
    row = am.score_row(item, {"wav": "/t/de.wav", "text": "Er pruft die Tur um acht.", **meta})
    assert row["language"] == "de"
    assert (row["sub"], row["ref_words"]) == (2, 6) and (row["norm_sub"], row["norm_ref_words"]) == (2, 6)
    assert (row["open_asr_sub"], row["open_asr_del"], row["open_asr_ins"]) == (0, 0, 0)
    assert (row["open_asr_ref_words"], row["open_asr_hyp_words"], row["open_asr_wer_pct"]) == (6, 6, 0.0)
    assert row["leaked_fillers"] == 0  # "um" and "er" are German words
    assert row["valid_frames"] is None and row["bucket_frames"] is None
    # The same texts scored as English: "um" and "er" are in the reference too, so nothing leaked either way.
    assert am.score_row(item, {"wav": "/t/de.wav", "text": "Er prüft die Tür um acht.", **meta}, language="en")[
        "language"
    ] == "en"
    # Without a language the clip is English, and its OpenASR counts are the canonical ones.
    english = _row("speech", "Mr. Smith isn't here", "mister smith is not there uh")
    assert english["language"] == "en" and english["leaked_fillers"] == 1
    for key in ("ref_words", "hyp_words", "sub", "del", "ins"):
        assert english[f"open_asr_{key}"] == english[f"norm_{key}"], key
    assert english["open_asr_wer_pct"] == 40.0  # here/there and the kept "uh": hypotheses are scored as written
    assert am.wer_counts("Mr. Smith isn't here", "mister smith is not there uh") == {
        key: english[key] for key in am.wer_counts("", "")
    }

    summary = am.summarize([row, english, _row("nonspeech_disturbances", "", "yeah")])
    assert summary["categories"]["lang_de"]["open_asr_wer_pct"] == 0.0
    assert summary["categories"]["lang_de"]["norm_wer_pct"] == pytest.approx(33.33)
    assert summary["categories"]["lang_de"]["one_word_quantum_pct"] == pytest.approx(100 / 6, abs=1e-4)
    assert summary["categories"]["nonspeech_disturbances"]["open_asr_wer_pct"] is None
    assert summary["categories"]["nonspeech_disturbances"]["one_word_quantum_pct"] is None
    assert summary["open_asr_speech_wer_pct"] == pytest.approx(100.0 * 2 / 11, abs=0.01)
    assert summary["normalized_speech_wer_pct"] == pytest.approx(100.0 * 4 / 11, abs=0.01)
    assert summary["speech_norm_ref_words"] == 11
    assert summary["one_word_quantum_pct"] == pytest.approx(100 / 11, abs=1e-4)
    mde = am.min_detectable_wer_delta_pct(11)["mde95_at_3pct_wer"]
    assert summary["mde95_at_3pct_wer"] == pytest.approx(mde, abs=1e-4)
    assert summary["leaked_fillers"] == 1
    assert "padding_waste_pct" not in summary and "bucket_frames" not in summary["categories"]["lang_de"]
    table = am.format_wer_table("cfg", summary)
    assert "OpenASR WER: 18.18%" in table and "1-word quantum: 9.09%" in table and "Pad waste" not in table
    json.dumps(summary, allow_nan=False)
    empty = am.summarize([_row("nonspeech_disturbances", "", "")])
    assert empty["one_word_quantum_pct"] is None and empty["mde95_at_3pct_wer"] is None


def test_summarize_aggregates_bucket_padding_when_reported() -> None:
    short = _row("speech", "a b", "a b", valid_frames=24, bucket_frames=32)
    longer = _row("speech", "c d", "c d", valid_frames=50, bucket_frames=64)
    untimed = _row("other", "e f", "e f")
    assert (short["valid_frames"], short["bucket_frames"]) == (24, 32)
    summary = am.summarize([short, longer, untimed])
    assert (summary["valid_frames"], summary["bucket_frames"]) == (74, 96)
    assert summary["padding_waste_pct"] == pytest.approx(100.0 * (1 - 74 / 96), abs=0.01)
    speech = summary["categories"]["speech"]
    assert (speech["valid_frames"], speech["bucket_frames"], speech["padding_waste_pct"]) == (74, 96, 22.92)
    assert "padding_waste_pct" not in summary["categories"]["other"]
    assert "Pad waste: 22.92%" in am.format_wer_table("cfg", summary)
    assert am.padding_waste([untimed]) == {}
    assert am.padding_waste([_row("speech", "a", "a", valid_frames=32, bucket_frames=32)])["padding_waste_pct"] == 0.0
    for valid, bucket in ((None, 32), (40, 32), (-1, 32), (0, 0)):
        with pytest.raises(ValueError, match="bucket_frames"):
            am.summarize([_row("speech", "a", "a", valid_frames=valid, bucket_frames=bucket)])


def test_is_hesitation_token_mirrors_the_decoder_rules() -> None:
    hes = am.is_hesitation_token
    universal = ("uh", "uhh", "uhm", "umm", "hm", "hmm", "mm", "mm-hmm", "erm", "äh", "ähm", "öhm", "euh", "ehm")
    for language in ("en", "de", "fr", "es", "it", "nl", "pl", "tr", None, "auto"):
        for word in universal:
            assert hes(word, language=language), (word, language)
            assert hes(word.capitalize() + ",", language=language), (word, language)
        for word in ("yeah", "the", "umbrella", "error", "ohm", "", "...", "hmmmmmmmm"):
            assert not hes(word, language=language), (word, language)
    # "um" and "er" are words in German, Dutch, Portuguese, Danish, and Swedish, fillers everywhere else.
    for word in ("um", "er", "Um", "Er.", "um,"):
        for keep_lang in ("de", "nl", "pt", "da", "sv", "de_AT", "pt-BR"):
            assert not hes(word, language=keep_lang), (word, keep_lang)
        for language in ("en", "fr", "es", "it", "pl", "tr", None, "auto"):
            assert hes(word, language=language), (word, language)
    # Fillers of one language only.
    assert hes("öh", language="de") and not hes("öh", language="en") and not hes("öh", language="nl")
    assert hes("Heu,", language="fr") and not hes("heu", language="de") and not hes("heu", language="en")
    # "mm" after a number is the unit.
    assert hes("mm") and not hes("mm", after_digit=True) and not hes("mm.", after_digit=True)
    assert hes("hmm", after_digit=True)
    # Two or more capitals are an abbreviation, unless the whole text is capitals.
    for word in ("ER", "MM", "UH", "HM"):
        assert not hes(word) and hes(word, cased_text=False)
    assert hes("Er") and hes("Mm") and hes("ÄH")  # not ASCII capitals throughout: the decoder lowers it
    assert hes("’uh’".strip("’")) and hes("uh?!") and hes("...uh...")


def test_count_leaked_fillers_is_asymmetric_and_language_aware() -> None:
    leaked = am.count_leaked_fillers
    assert leaked("the year", "Uh, the year, um... hmm.") == 3
    assert leaked("the year", "Uh, the year, um... hmm.", language="de") == 2  # "um" is a German word
    assert leaked("Er kommt um acht", "Er kommt um acht", language="en") == 0  # the reference says them too
    assert leaked("kommt acht", "Er kommt um acht", language="nl") == 0
    assert leaked("dia bom", "um dia bom", language="pt") == 0
    assert leaked("det godt", "det er godt", language="da") == 0
    assert leaked("det bra", "det er bra", language="sv") == 0
    assert leaked("kommt acht", "Er kommt um acht", language="fr") == 2
    assert leaked("Uh, I see. Uh.", "Uh uh uh, I see.") == 1  # beyond the reference's own two
    assert leaked("a gap", "a 5 mm gap") == 0 and leaked("a gap", "a mm gap") == 1
    assert leaked("a gap", "a 5 uh mm gap") == 1  # the dropped "uh" does not separate the unit from its number
    assert leaked("The ER was full", "The ER was full, er, MM.") == 1  # capitals are abbreviations in cased text
    assert leaked("THE WARD", "UH THE ER WARD") == 2  # an all-capitals transcript: case says nothing
    assert leaked("la réunion", "Euh, la réunion, heu.", language="fr") == 2
    assert leaked("la réunion", "Euh, la réunion, heu.", language="es") == 1
    # Asymmetric: a filler the hypothesis lacks is not credited here, and it remains a deletion in the WER,
    # because hypotheses are never stripped of fillers before scoring.
    assert leaked("uh I see", "I see") == 0
    counts = am.wer_counts("uh I see", "I see")
    assert (counts["del"], counts["norm_del"], counts["open_asr_del"]) == (1, 1, 1)
    kept = am.wer_counts("I see", "uh I see")
    assert (kept["ins"], kept["norm_ins"], kept["open_asr_ins"]) == (1, 1, 1)


# --- statistical inference: Wilson interval, one-word quantum, paired bootstrap ----------------------------


def test_wilson_interval_pct_known_values_and_bounds() -> None:
    z = am.WILSON_Z95
    assert z == 1.959963984540054
    assert am.wilson_interval_pct(0, 0) is None and am.wilson_interval_pct(0, -3) is None
    low, high = am.wilson_interval_pct(5, 10)
    assert (low, high) == (pytest.approx(23.659, abs=1e-3), pytest.approx(76.341, abs=1e-3))
    # No error in 17 words still allows 18 %: the upper bound at k = 0 is z^2 / (n + z^2).
    low, high = am.wilson_interval_pct(0, 17)
    assert low == 0.0 and high == pytest.approx(100.0 * z * z / (17 + z * z))
    low, high = am.wilson_interval_pct(17, 17)
    assert high == 100.0 and low == pytest.approx(100.0 * 17 / (17 + z * z))
    for n in (1, 7, 16, 143, 646):
        for k in range(n + 1):
            low, high = am.wilson_interval_pct(k, n)
            assert 0.0 <= low <= 100.0 * k / n <= high <= 100.0 and high - low > 0.0
            mirrored = am.wilson_interval_pct(n - k, n)
            assert mirrored == (pytest.approx(100.0 - high, abs=1e-9), pytest.approx(100.0 - low, abs=1e-9))
    assert am.wilson_interval_pct(3, 100)[1] - am.wilson_interval_pct(3, 100)[0] > (
        am.wilson_interval_pct(30, 1000)[1] - am.wilson_interval_pct(30, 1000)[0]
    )
    narrow = am.wilson_interval_pct(5, 10, z=1.0)
    assert narrow[0] > 23.659 and narrow[1] < 76.341
    for k, n in ((-1, 10), (11, 10)):
        with pytest.raises(ValueError, match="0 <= k <= n"):
            am.wilson_interval_pct(k, n)
    for bad_z in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="finite z"):
            am.wilson_interval_pct(1, 10, z=bad_z)


def test_min_detectable_wer_delta_pct() -> None:
    assert am.min_detectable_wer_delta_pct(0) is None and am.min_detectable_wer_delta_pct(-5) is None
    small = am.min_detectable_wer_delta_pct(16)
    assert set(small) == {"one_word_quantum_pct", "mde95_at_3pct_wer"}
    assert small["one_word_quantum_pct"] == 6.25  # one Dutch word of sixteen
    expected = 100.0 * am.WILSON_Z95 * (2 * 0.03 * 0.97 / 16) ** 0.5
    assert small["mde95_at_3pct_wer"] == pytest.approx(expected) == pytest.approx(11.82, abs=0.01)
    large = am.min_detectable_wer_delta_pct(646)
    assert large["one_word_quantum_pct"] == pytest.approx(0.1548, abs=1e-4)
    assert large["mde95_at_3pct_wer"] == pytest.approx(1.86, abs=0.01)
    # Four times the words halve the detectable difference and quarter the quantum.
    assert am.min_detectable_wer_delta_pct(64)["mde95_at_3pct_wer"] == pytest.approx(small["mde95_at_3pct_wer"] / 2)
    assert am.min_detectable_wer_delta_pct(64)["one_word_quantum_pct"] == small["one_word_quantum_pct"] / 4


def _paired(errors: list[int], *, words: int = 10, prefix: str = "u") -> list[dict]:
    """Scored rows of utterances with words reference words, of which the first errors[i] are wrong."""
    rows = []
    for i, n_err in enumerate(errors):
        ref = [f"w{j}" for j in range(words)]
        hyp = ["x"] * n_err + ref[n_err:]
        rows.append({"category": "speech", "name": f"{prefix}{i}", **am.wer_counts(" ".join(ref), " ".join(hyp))})
    return rows


def test_sign_test_p_value_is_the_exact_binomial() -> None:
    assert am.sign_test_p_value(0, 0) == 1.0 and am.sign_test_p_value(3, 3) == 1.0
    assert am.sign_test_p_value(8, 2) == am.sign_test_p_value(2, 8) == 2 * (1 + 10 + 45) / 1024
    assert am.sign_test_p_value(5, 0) == 2 / 32 and am.sign_test_p_value(6, 0) == 2 / 64
    assert am.sign_test_p_value(40, 0) == 2.0**-39
    for n in range(1, 12):
        for wins in range(n + 1):
            tail = sum(itertools.islice((_binomial(n, i) for i in range(n + 1)), min(wins, n - wins) + 1))
            assert am.sign_test_p_value(wins, n - wins) == min(1.0, 2 * tail / 2**n)
    with pytest.raises(ValueError, match="non-negative"):
        am.sign_test_p_value(-1, 2)


def _binomial(n: int, k: int) -> int:
    out = 1
    for i in range(k):
        out = out * (n - i) // (i + 1)
    return out


def test_paired_wer_bootstrap_pooled_delta_interval_and_sign_test() -> None:
    # Every utterance improves by one word in ten: the delta is -10 points in every resample.
    base, cand = _paired([1] * 40), _paired([0] * 40)
    out = am.paired_wer_bootstrap(base, cand)
    assert (out["metric"], out["utterances"], out["ref_words"], out["excluded_empty_reference"]) == ("norm", 40, 400, 0)
    assert (out["baseline_wer_pct"], out["candidate_wer_pct"], out["delta_wer_pct"]) == (10.0, 0.0, -10.0)
    assert out["ci95_low_pct"] == pytest.approx(-10.0) and out["ci95_high_pct"] == pytest.approx(-10.0)
    assert out["prob_improved"] == 1.0 and out["statistically_significant_95"] is True
    assert (out["wins"], out["losses"], out["ties"]) == (40, 0, 0) and out["sign_test_p_value"] == 2.0**-39
    assert out["one_word_quantum_pct"] == 0.25 and (out["n_boot"], out["seed"]) == (2000, 20261208)
    json.dumps(out, allow_nan=False)
    # The mirror image is a regression of the same size.
    worse = am.paired_wer_bootstrap(cand, base)
    assert worse["delta_wer_pct"] == 10.0 and worse["prob_improved"] == 0.0 and worse["statistically_significant_95"]
    assert (worse["wins"], worse["losses"]) == (0, 40)
    # Identical runs: nothing to detect.
    same = am.paired_wer_bootstrap(base, _paired([1] * 40))
    assert same["delta_wer_pct"] == 0.0 and (same["ci95_low_pct"], same["ci95_high_pct"]) == (0.0, 0.0)
    assert same["ties"] == 40 and same["sign_test_p_value"] == 1.0 and same["statistically_significant_95"] is False
    assert same["prob_improved"] == 0.0

    # A mixed outcome: the pooled delta is exact, the interval brackets it and is reproducible in the seed.
    base_err = [0, 1, 2, 0, 3, 1, 0, 2, 1, 0, 4, 1]
    cand_err = [0, 0, 2, 1, 1, 1, 0, 3, 0, 0, 2, 1]
    base, cand = _paired(base_err), _paired(cand_err)
    out = am.paired_wer_bootstrap(base, cand, n_boot=1000, seed=7)
    assert out["baseline_wer_pct"] == pytest.approx(100.0 * 15 / 120)
    assert out["candidate_wer_pct"] == pytest.approx(100.0 * 11 / 120)
    assert out["delta_wer_pct"] == pytest.approx(100.0 * -4 / 120)
    assert (out["wins"], out["losses"], out["ties"]) == (4, 2, 6)
    assert out["sign_test_p_value"] == am.sign_test_p_value(4, 2) == 2 * (1 + 6 + 15) / 64
    assert out["ci95_low_pct"] < out["delta_wer_pct"] < out["ci95_high_pct"]
    assert out["ci95_low_pct"] < 0.0 < out["ci95_high_pct"] and out["statistically_significant_95"] is False
    assert 0.5 < out["prob_improved"] < 1.0
    assert am.paired_wer_bootstrap(base, cand, n_boot=1000, seed=7) == out
    # Pairing is by utterance, not by position.
    assert am.paired_wer_bootstrap(base, cand[::-1], n_boot=1000, seed=7) == out
    reseeded = am.paired_wer_bootstrap(base, cand, n_boot=1000, seed=8)
    assert reseeded["delta_wer_pct"] == out["delta_wer_pct"] and reseeded["ci95_low_pct"] != out["ci95_low_pct"]
    # The percentile interval is the one of the resampled deltas (same generator, same draws).
    rng = np.random.default_rng(7)
    diff = np.array(cand_err) - np.array(base_err)
    deltas = []
    for start in range(0, 1000, 256):
        draw = rng.integers(0, 12, size=(min(256, 1000 - start), 12))
        deltas.extend(100.0 * diff[draw].sum(axis=1) / (10 * 12))
    expected_low, expected_high = np.percentile(deltas, [2.5, 97.5])
    assert (out["ci95_low_pct"], out["ci95_high_pct"]) == (pytest.approx(expected_low), pytest.approx(expected_high))
    # More resamples than one chunk, fewer than one chunk, exactly one: all run.
    for n_boot in (1, 256, 257):
        assert am.paired_wer_bootstrap(base, cand, n_boot=n_boot)["n_boot"] == n_boot

    # The metric selects the normalizer: a flattened umlaut is an error for raw and norm, none for open_asr.
    refs = {"de0": "Er prüft die Tür", "de1": "Wir bitten um Antwort"}
    flat = {"de0": "Er pruft die Tur", "de1": "Wir bitten um Antwort"}
    german = [
        [{"name": name, **am.wer_counts(ref, hyps[name], language="de")} for name, ref in refs.items()]
        for hyps in (refs, flat)
    ]
    assert am.paired_wer_bootstrap(*german, metric="norm")["delta_wer_pct"] == 25.0
    assert am.paired_wer_bootstrap(*german, metric="raw")["delta_wer_pct"] == 25.0
    assert am.paired_wer_bootstrap(*german, metric="open_asr")["delta_wer_pct"] == 0.0


def test_paired_wer_bootstrap_rejects_unpairable_runs() -> None:
    base, cand = _paired([1, 0, 2]), _paired([0, 0, 1])
    with pytest.raises(ValueError, match="unknown metric"):
        am.paired_wer_bootstrap(base, cand, metric="cer")
    with pytest.raises(ValueError, match="n_boot"):
        am.paired_wer_bootstrap(base, cand, n_boot=0)
    with pytest.raises(ValueError, match="different utterances"):
        am.paired_wer_bootstrap(base, cand[:2])
    with pytest.raises(ValueError, match="different utterances"):
        am.paired_wer_bootstrap(base, _paired([0, 0, 1], prefix="v"))
    with pytest.raises(ValueError, match="twice"):
        am.paired_wer_bootstrap([*base, base[0]], cand)
    with pytest.raises(ValueError, match="reference words in the baseline"):
        am.paired_wer_bootstrap(base, _paired([0, 0, 1], words=9))
    with pytest.raises(ValueError, match="'name' or a 'wav'"):
        am.paired_wer_bootstrap([{"category": "speech", **am.wer_counts("a", "a")}], cand)
    # Clips without a reference have no WER: they are left out and counted; nothing but them is an error.
    silent = {"category": "nonspeech", "name": "s", **am.wer_counts("", "yeah")}
    out = am.paired_wer_bootstrap([*base, silent], [*cand, {**silent}])
    assert out["excluded_empty_reference"] == 1 and out["utterances"] == 3
    with pytest.raises(ValueError, match="no paired utterance has reference words"):
        am.paired_wer_bootstrap([silent], [{**silent}])
    # Rows without a name pair by WAV path; the same name in two categories is two utterances.
    by_wav = [[{"wav": f"/s/{i}.wav", **am.wer_counts("a b", hyp)} for i, hyp in enumerate(hyps)]
              for hyps in (("a x", "a b"), ("a b", "a b"))]  # fmt: skip
    assert am.paired_wer_bootstrap(*by_wav)["wins"] == 1
    twice = [[{"category": cat, "name": "dict_0", **am.wer_counts("a b", hyp)} for cat in ("clean", "noisy")]
             for hyp in ("a x", "a b")]  # fmt: skip
    assert am.paired_wer_bootstrap(*twice)["utterances"] == 2


# --- eval quality: SNR sweep and --compare -----------------------------------------------------------------


def test_snr_sweep_levels_and_exact_mixing() -> None:
    assert eq.SNRS_TABLE6 == (25.0, 10.0, 5.0, 0.0, -5.0)
    assert [eq.snr_category(s) for s in eq.SNRS_TABLE6] == ["snr_25db", "snr_10db", "snr_5db", "snr_0db", "snr_m5db"]
    for bad in (2.5, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="whole decibels"):
            eq.snr_category(bad)
    speech = (0.05 * np.sin(2 * np.pi * 220.0 * np.arange(RATE) / RATE)).astype(np.float32)
    pad = int(eq.SNR_PAD_S * RATE)
    for snr_db in eq.SNRS_TABLE6:
        mixed = eq.mix_at_snr(np.random.default_rng(3), speech, snr_db)
        assert mixed.dtype == np.float32 and len(mixed) == len(speech) + 2 * pad
        assert float(np.max(np.abs(mixed))) < 0.98  # this level needs no rescaling, so the noise is mixed - speech
        noise = mixed.astype(np.float64)
        noise[pad : pad + len(speech)] -= speech
        measured = 20 * np.log10(np.sqrt(np.mean(speech.astype(np.float64) ** 2)) / np.sqrt(np.mean(noise**2)))
        assert measured == pytest.approx(snr_db, abs=1e-3)
    # A mix that would clip is scaled as a whole: the peak is 0.98 and the ratio is kept.
    loud = (0.7 * np.sin(2 * np.pi * 220.0 * np.arange(RATE) / RATE)).astype(np.float32)
    clipped = eq.mix_at_snr(np.random.default_rng(3), loud, -5.0)
    quiet_twin = eq.mix_at_snr(np.random.default_rng(3), (loud / 14).astype(np.float32), -5.0)
    assert float(np.max(np.abs(clipped))) == pytest.approx(0.98, abs=1e-6)
    assert np.allclose(clipped / np.max(np.abs(clipped)), quiet_twin / np.max(np.abs(quiet_twin)), atol=1e-5)
    with pytest.raises(ValueError, match="positive finite RMS"):
        eq.mix_at_snr(np.random.default_rng(3), np.zeros(100, dtype=np.float32), 0.0)
    with pytest.raises(ValueError, match="positive finite RMS"):
        eq.mix_at_snr(np.random.default_rng(3), np.zeros(0, dtype=np.float32), 0.0)

    clips = eq.build_snr_sweep_clips(np.random.default_rng(1), [("a", speech, "ref a"), ("b", speech, "ref b")])
    assert [(cat, name, ref) for cat, name, _, ref in clips] == [
        (eq.snr_category(s), name, f"ref {name}") for s in eq.SNRS_TABLE6 for name in ("a", "b")
    ]
    rms = [float(np.sqrt(np.mean(audio[:pad].astype(np.float64) ** 2))) for _, name, audio, _ in clips if name == "a"]
    assert rms == sorted(rms)  # the noise floor rises as the SNR falls


def test_eval_quality_snr_sweep_suite_and_severe_noise(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(eq, "synthesize_say", _fake_synth([]))
    cache = tmp_path / "cache"
    plain = eq.cached_suite(cache, None)
    swept = eq.cached_suite(cache, None, snr_sweep=True)
    assert eq.suite_fingerprint(None, snr_sweep=True) != eq.suite_fingerprint(None)
    assert len({p.name for p in cache.iterdir()}) == 2  # the sweep is its own cache entry
    sweep_cats = [eq.snr_category(s) for s in eq.SNRS_TABLE6]
    extra = [it for it in swept if it["category"] in sweep_cats]
    assert len(swept) == len(plain) + len(extra) and len(extra) == 5 * 3
    assert not any(it["category"] in sweep_cats for it in plain)
    assert [it["category"] for it in extra] == [cat for cat in sweep_cats for _ in range(3)]
    noisy_refs = {it["name"]: it["ref"] for it in plain if it["category"] == "noisy_snr12_dc"}
    assert {it["name"]: it["ref"] for it in extra[:3]} == noisy_refs
    # The seven standing categories are the same audio with and without the sweep.
    for a, b in zip(plain, swept, strict=False):
        assert (a["category"], a["name"]) == (b["category"], b["name"])
        assert Path(a["wav"]).read_bytes() == Path(b["wav"]).read_bytes()

    binary = tmp_path / "eval-stream"
    binary.write_text(_FAKE_EVAL_STREAM)
    binary.chmod(0o755)
    cfg = "parakeet-coreml:q4:batch"
    results = eq.evaluate(str(binary), "/model", [(cfg, *am.parse_config(cfg))], swept)
    summary = results[cfg]
    assert set(sweep_cats) <= set(summary["categories"])
    severe = [summary["categories"][c] for c in ("snr_0db", "snr_m5db")]
    pooled = 100.0 * sum(c["norm_sub"] + c["norm_del"] + c["norm_ins"] for c in severe)
    assert summary["severe_noise_norm_wer_pct"] == round(pooled / sum(c["norm_ref_words"] for c in severe), 2)
    assert eq.severe_noise_norm_wer_pct(summary) == summary["severe_noise_norm_wer_pct"]
    plain_results = eq.evaluate(str(binary), "/model", [(cfg, *am.parse_config(cfg))], plain)
    assert "severe_noise_norm_wer_pct" not in plain_results[cfg]
    assert eq.severe_noise_norm_wer_pct(plain_results[cfg]) is None


def test_eval_quality_compare_runs_the_paired_bootstrap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(eq, "synthesize_say", _fake_synth([]))
    binary = tmp_path / "eval-stream"
    binary.write_text(_FAKE_EVAL_STREAM)
    binary.chmod(0o755)
    parser = argparse.ArgumentParser()
    eq.add_quality_arguments(parser)
    cfgs = ["parakeet-coreml:q4:batch", "parakeet-coreml:q4:live"]
    common = ["--binary", str(binary), "--model", "/model", "--human-dir", str(tmp_path / "none"),
              "--cache-dir", str(tmp_path / "cache"), "--configs", *cfgs]  # fmt: skip
    defaults = parser.parse_args(common)
    assert defaults.compare is None and defaults.snr_sweep is False
    baseline_json = tmp_path / "baseline.json"
    assert eq.run_quality_args(parser.parse_args([*common, "--json", str(baseline_json)])) == 0
    saved = json.loads(baseline_json.read_text())
    assert list(saved) == cfgs
    capsys.readouterr()

    # The same model against itself: every utterance ties.
    report_json = tmp_path / "report.json"
    args = parser.parse_args([*common, "--compare", str(baseline_json), "--json", str(report_json)])
    assert eq.run_quality_args(args) == 0
    out = capsys.readouterr().out
    assert "=== Paired bootstrap vs baseline.json (delta = this run - baseline; negative is better) ===" in out
    assert "| Config | Metric | Utts | RefW | Base % | This % | Delta (95% CI) | P(better) | W/L/T | Sign p |" in out
    report = json.loads(report_json.read_text())
    assert report[eq.COMPARE_KEY]["baseline"] == str(baseline_json)
    compared = report[eq.COMPARE_KEY]["configs"]
    assert list(compared) == cfgs and list(compared[cfgs[0]]) == list(eq.COMPARE_METRICS) == ["raw", "norm", "open_asr"]
    speech_clips = sum(1 for it in saved[cfgs[0]]["items"] if it["ref"])
    for cfg in cfgs:
        for metric in eq.COMPARE_METRICS:
            c = compared[cfg][metric]
            assert (c["delta_wer_pct"], c["wins"], c["losses"], c["ties"]) == (0.0, 0, 0, speech_clips)
            assert c["sign_test_p_value"] == 1.0 and c["statistically_significant_95"] is False
            assert c["excluded_empty_reference"] == 2  # the two non-speech clips
        assert f"| {chr(96)}{cfg}{chr(96)} | norm | {speech_clips} |" in out
    assert out.count("+0.00 [+0.00, +0.00]") == 6 and out.count("| no |") == 6
    # A report that already holds a comparison is itself a valid baseline.
    assert set(eq.load_baseline(report_json, cfgs)) == set(cfgs)

    # A baseline that transcribed every clip perfectly: this run loses on every utterance, significantly.
    perfect = json.loads(baseline_json.read_text())
    for cfg in cfgs:
        for item in perfect[cfg]["items"]:
            item["hyp"] = item["ref"]
            item["norm_sub"] = 99  # stale counts are ignored: both runs are rescored from their texts
    perfect_json = tmp_path / "perfect.json"
    perfect_json.write_text(json.dumps(perfect))
    assert eq.run_quality_args(parser.parse_args([*common, "--compare", str(perfect_json)])) == 0
    out = capsys.readouterr().out
    assert out.count("| yes |") == 6 and f"| 0/{speech_clips}/0 |" in out
    comparison = eq.compare_to_baseline(eq.load_baseline(perfect_json, cfgs[:1]), saved)
    worse = comparison[cfgs[0]]["norm"]
    assert worse["baseline_wer_pct"] == 0.0 and worse["delta_wer_pct"] == worse["candidate_wer_pct"] > 0.0
    assert worse["ci95_low_pct"] > 0.0 and worse["prob_improved"] == 0.0
    assert worse["sign_test_p_value"] == am.sign_test_p_value(0, speech_clips)
    table = eq.format_compare_table(comparison, "perfect.json")
    assert table.splitlines()[1].startswith("=== Paired bootstrap vs perfect.json") and len(table.splitlines()) == 4 + 3

    # Usage errors are reported before any model is loaded: exit 2 and no eval-stream call.
    calls = Path(f"{binary}.calls")
    n_calls = len(calls.read_text().splitlines())
    assert eq.run_quality_args(parser.parse_args([*common, "--compare", str(tmp_path / "missing.json")])) == 2
    other = parser.parse_args([*common[:-2], "parakeet-ane:q8:batch", "--compare", str(baseline_json)])
    assert eq.run_quality_args(other) == 2
    err = capsys.readouterr().err
    assert "--compare" in err and "has no results for parakeet-ane:q8:batch" in err
    assert len(calls.read_text().splitlines()) == n_calls
    # A baseline of another suite cannot be paired.
    sweep = parser.parse_args([*common, "--snr-sweep", "--compare", str(baseline_json)])
    assert eq.run_quality_args(sweep) == 2
    assert "different utterances" in capsys.readouterr().err


def test_eval_quality_unifies_lang_and_language_onto_diacritic_preserving_score_row(tmp_path: Path) -> None:
    # Both `run_eval` and `_rescored` must route legacy `lang=` and canonical `language=` items through
    # diacritic-preserving `asr_metrics.score_row(..., language=)` with all three WERs and reference count N.
    de_wav = tmp_path / "de.wav"
    de_wav.write_bytes(b"RIFF")
    binary = tmp_path / "eval-stream"
    binary.write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        "for a in sys.argv[1:]:\n"
        "    if a.endswith('.wav'):\n"
        "        print(json.dumps({'wav': a, 'mode': 'batch', 'text': 'Die Strasse kostet 5 €.', "
        "'eval_count': 1, 'encoder_ms': 1.0, 'total_ms': 2.0, 'audio_s': 1.0, 'duty_pct': 0.5}))\n",
        encoding="utf-8",
    )
    binary.chmod(0o755)
    items_legacy_lang = [
        {"category": "lang_de", "name": "de0", "wav": str(de_wav), "ref": "Die Straße kostet 5 €.", "lang": "de"}
    ]
    rows = eq.run_eval(str(binary), "/model", "parakeet-coreml", "q8", ("batch",), items_legacy_lang)["batch"]
    assert len(rows) == 1
    row = rows[0]
    assert row["language"] == "de"
    # Diacritic-preserving norm_wer_pct catches Straße -> Strasse (1/4 = 25%); open_asr_wer_pct folds ß -> ss (0%).
    assert (row["wer_pct"], row["norm_wer_pct"], row["open_asr_wer_pct"]) == (25.0, 25.0, 0.0)
    assert (row["ref_words"], row["norm_ref_words"], row["open_asr_ref_words"]) == (4, 4, 4)

    # _rescored must ALSO respect legacy `lang` instead of silently falling back to English ITN.
    rescored = eq._rescored(
        [{"category": "lang_de", "name": "de0", "wav": str(de_wav), "lang": "de", "ref": "Mr. 5", "hyp": "mister five"}]
    )
    assert (rescored[0]["norm_sub"], rescored[0]["norm_ref_words"]) == (2, 2)
    assert rescored[0]["open_asr_sub"] == 2

    # format_wer_table quotes reference-word count N in the overall summary header.
    summary = am.summarize(rows)
    table = am.format_wer_table("cfg", summary)
    assert "RefW: 4" in table and "OpenASR WER: 0.00%" in table


def test_real_kokoro_closed_loop_transcripts_score_clean() -> None:
    """Recorded parakeet-coreml q8 transcripts of Kokoro clips that are right but were scored as errors.

    Kokoro's espeak front end reads 1987 as "nineteen hundred eighty seven" and the recognizer writes
    ``a.m.`` and ``Hz`` for the spoken "AM" and "hertz".
    """
    pairs = [
        (
            "Flight 612 departs on November 9th at 8:45 AM from terminal 3.",
            "Flight 612 departs on November 9th at 8, 45 a.m. from Terminal 3.",
        ),
        (
            "From 1987 to 2004, coastal observatories logged 1,640 clear viewing nights.",
            "from nineteen hundred eighty seven to two thousand four, COASTAL Observatories, logged one thousand "
            "six hundred forty. Clear viewing nights.",
        ),
        (
            "Between 1964 and 1979, transit ridership climbed 38% across 14 downtown routes.",
            "between nineteen hundred sixty four and nineteen hundred seventy nine. Transit ridership climbed "
            "thirty eight percent across fourteen downtown routes.",
        ),
        (
            "Test case 019 verifies exact rational decimation from 24,000 down to 16,000 hertz.",
            "Test case 019 verifies exact rational decimation from 24,000 down to 16,000 Hz.",
        ),
        (
            "Distant street traffic blends with air conditioning rumble below two hundred hertz.",
            "Distant street traffic blends with air conditioning rumble below two hundred Hz.",
        ),
    ]
    for ref, hyp in pairs:
        assert am.edit_ops(am.normalize_asr_words(ref), am.normalize_asr_words(hyp)) == (0, 0, 0), hyp
    # A real recognition error in a number still counts: "$960 for" heard as "nine hundred".
    ref = am.normalize_asr_words("The contractor quoted $960 for rewiring 24 shielded audio jacks.")
    hyp = am.normalize_asr_words("The contractor quoted nine hundred rewiring 24 shielded audio jacks.")
    assert sum(am.edit_ops(ref, hyp)) == 3


def test_normalize_asr_words_keeps_real_lexical_differences() -> None:
    assert am.normalize_asr_words("Foster's") != am.normalize_asr_words("fosters")
    assert am.normalize_asr_words("it's") == ["it's"]  # ambiguous: "it is" or "it has"
    assert am.normalize_asr_words("the rev counter") == ["the", "rev", "counter"]  # no dot, not a title
    assert am.normalize_asr_words("15") != am.normalize_asr_words("50")


def test_normalize_words_is_raw_but_folds_typography() -> None:
    assert am.normalize_words("Don’t stop, Mr. Smith!") == ["don't", "stop", "mr", "smith"]
    assert am.normalize_words("21") == ["21"]
    assert am.normalize_words("  ") == []


def test_cardinal_words_bounds() -> None:
    assert am.cardinal_words(0) == ["zero"]
    assert am.cardinal_words(19) == ["nineteen"]
    assert am.cardinal_words(40) == ["forty"]
    assert am.cardinal_words(101) == ["one", "hundred", "one"]
    assert am.cardinal_words(10**12 - 1)[:4] == ["nine", "hundred", "ninety", "nine"]
    assert am.cardinal_words(2_000_003) == ["two", "million", "three"]
    for bad in (-1, 10**12):
        with pytest.raises(ValueError, match="out of range"):
            am.cardinal_words(bad)
    assert am.normalize_asr_words(str(10**12)) == ["one"] + ["zero"] * 12


def test_count_mid_breaks_ignores_title_periods() -> None:
    assert am.count_mid_breaks("One sentence only.") == 0
    assert am.count_mid_breaks("First part. Second part? Third.") == 2
    assert am.count_mid_breaks("I saw Mr. Smith and Dr. Jones today.") == 0
    assert am.count_mid_breaks("I saw Mr. Smith. He left.") == 1


def test_wav_io_validates_format_and_finiteness(tmp_path: Path) -> None:
    path = str(tmp_path / "x.wav")
    samples = np.array([0.0, 0.5, -1.0, 2.0], dtype=np.float32)
    write_wav_f32(path, samples)
    np.testing.assert_allclose(read_wav_f32(path), [0.0, 0.5, -1.0, 32767 / 32768])
    with pytest.raises(ValueError, match="non-finite"):
        write_wav_f32(path, np.array([0.0, np.nan], dtype=np.float32))
    stereo = tmp_path / "stereo.wav"
    import wave

    with wave.open(str(stereo), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(b"\0" * 8)
    with pytest.raises(ValueError, match="expected mono"):
        read_wav_f32(stereo)
    with pytest.raises(ValueError, match="expected mono"):
        reference.read_wav(stereo)
    garbage = tmp_path / "garbage.wav"
    garbage.write_bytes(b"not a wav file")
    with pytest.raises(ValueError, match="not a readable WAV"):
        reference.read_wav(garbage)


# --- prior_audit helpers -----------------------------------------------------------------------------------


def test_spearman_matches_scipy_with_ties() -> None:
    rng = np.random.default_rng(1)
    for _ in range(20):
        a = rng.integers(0, 5, 64).astype(np.float64)  # heavy ties
        b = a + rng.normal(0.0, 2.0, 64).round()
        assert pa._spearman_corr(a, b) == pytest.approx(spearmanr(a, b).statistic, abs=1e-12)
    x = np.arange(10.0)
    assert pa._spearman_corr(x, x**3) == pytest.approx(1.0)
    assert pa._spearman_corr(x, -x) == pytest.approx(-1.0)


def test_spearman_ties_do_not_correlate_through_index_order() -> None:
    # Two constant vectors carry no rank information; ordinal tie-breaking would report rho = 1.
    assert pa._spearman_corr(np.zeros(100), np.ones(100)) == 0.0
    # Tied runs with one distinct element each, placed symmetrically: average ranks give exactly -1/(n-1).
    a = np.array([0.0, 0.0, 0.0, 0.0, 1.0])
    b = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
    assert pa._spearman_corr(a, b) == pytest.approx(-0.25)
    assert pa._spearman_corr(np.array([1.0]), np.array([2.0])) == 0.0


def test_spearman_rejects_malformed_input() -> None:
    with pytest.raises(ValueError, match="equal-length"):
        pa._spearman_corr(np.zeros(3), np.zeros(4))
    with pytest.raises(ValueError, match="non-finite"):
        pa._spearman_corr(np.array([0.0, np.nan]), np.array([0.0, 1.0]))


def test_quantiles_and_rank_scores() -> None:
    q = pa._quantiles(np.arange(101.0))
    assert q == {"min": 0.0, "p5": 5.0, "median": 50.0, "mean": 50.0, "p95": 95.0, "max": 100.0}
    with pytest.raises(ValueError, match="non-empty"):
        pa._quantiles(np.empty(0))
    order, ranks = pa._rank_scores(np.array([0.5, 2.0, 0.5, -1.0]))
    assert order.tolist() == [1, 0, 2, 3]  # stable: ties keep id order
    assert ranks.tolist() == [2, 1, 3, 4]


def test_softmax_vocab_plus_blank_is_stable() -> None:
    logits = np.zeros((2, OUTPUTS))
    logits[0, BLANK_ID] = 1e4  # exp() would overflow without the max shift
    logits[1, :] = -1e4
    logits[:, BLANK_ID + 1 :] = 1e6  # duration logits must not enter the token distribution
    probs = pa._softmax_vocab_plus_blank(logits)
    assert probs.shape == (2, VOCAB + 1)
    assert np.isfinite(probs).all()
    np.testing.assert_allclose(probs.sum(axis=-1), 1.0, rtol=0, atol=1e-12)
    assert probs[0, BLANK_ID] == 1.0
    np.testing.assert_allclose(probs[1], 1.0 / (VOCAB + 1))


def test_margin_median_and_wer_guards() -> None:
    assert pa._peak_nonblank_margin(np.empty((0, OUTPUTS))) is None
    logits = np.zeros((3, OUTPUTS))
    logits[:, BLANK_ID] = 5.0
    logits[1, 7] = 6.5
    logits[2, BLANK_ID + 1] = 99.0  # a duration logit is not a vocabulary token
    assert pa._peak_nonblank_margin(logits) == 1.5
    assert pa._finite_median([None, float("-inf"), 1.0, 3.0, float("nan")]) == 2.0
    assert pa._finite_median([]) is None
    assert pa._finite_median([None, float("-inf")]) is None
    assert pa._wer_pct(1, 4) == 25.0
    assert pa._wer_pct(3, 2) == 150.0
    assert pa._wer_pct(3, 0) is None
    assert pa._wer_pct(0, 0) is None


def _synthetic_joint_weights(seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    weights = {
        "joint.joint_net.2.weight": rng.normal(0.0, 0.1, (OUTPUTS, JOINT_DIM)).astype(np.float32),
        "joint.joint_net.2.bias": rng.normal(0.0, 1.0, OUTPUTS).astype(np.float32),
        "joint.enc.bias": rng.normal(0.0, 0.1, JOINT_DIM).astype(np.float32),
        "joint.pred.weight": rng.normal(0.0, 0.05, (JOINT_DIM, PRED_DIM)).astype(np.float32),
        "joint.pred.bias": rng.normal(0.0, 0.1, JOINT_DIM).astype(np.float32),
        "decoder.prediction.embed.weight": rng.normal(0.0, 1.0, (VOCAB + 1, PRED_DIM)).astype(np.float32),
    }
    for i in range(2):
        prefix = f"decoder.prediction.dec_rnn.lstm.{i}"
        weights[f"{prefix}.Wx"] = rng.normal(0.0, 0.05, (4 * PRED_DIM, PRED_DIM)).astype(np.float32)
        weights[f"{prefix}.Wh"] = rng.normal(0.0, 0.05, (4 * PRED_DIM, PRED_DIM)).astype(np.float32)
        weights[f"{prefix}.bias"] = rng.normal(0.0, 0.1, 4 * PRED_DIM).astype(np.float32)
    return weights


def test_weight_space_priors_on_synthetic_checkpoint() -> None:
    weights = _synthetic_joint_weights()
    weights["joint.joint_net.2.weight"][3] = 0.0  # zero row: cosine to <blank> must stay finite
    pieces = [f"p{i}" for i in range(VOCAB)]
    pieces[11], pieces[12] = "▁uh", "▁Oh"

    priors = pa.inspect_joint_and_embed_priors(weights, pieces, top_k=5, bottom_k=3)
    json.dumps(priors, allow_nan=False)
    bias = weights["joint.joint_net.2.bias"].astype(np.float64)
    top = priors["unconditional_bias_ranking"]["top"]
    assert [r["rank"] for r in top] == [1, 2, 3, 4, 5]
    assert top[0]["id"] == int(np.argmax(bias[:VOCAB])) and top[0]["b_v"] == bias[:VOCAB].max()
    assert priors["unconditional_bias_ranking"]["bottom"][0]["id"] == int(np.argmin(bias[:VOCAB]))
    assert {r["piece"] for r in priors["filler_candidates"]} == {"▁uh", "▁Oh"}
    assert [d["id"] for d in priors["duration_outputs"]] == list(range(BLANK_ID + 1, OUTPUTS))
    cos = pa._cos_to_blank(weights["joint.joint_net.2.weight"].astype(np.float64))[0]
    assert cos[3] == 0.0 and np.all(np.abs(cos) <= 1.0 + 1e-12)

    zero_state = pa.evaluate_zero_encoder_blank_state(weights, pieces, top_k=5)
    json.dumps(zero_state, allow_nan=False)
    for state in zero_state.values():
        assert 0.0 < state["blank_prob"] < 1.0
        assert state["max_nonblank_margin"] == pytest.approx(state["top_vocab"][0]["margin_vs_blank"])
        assert len(state["duration_logits"]) == OUTPUTS - VOCAB - 1


def test_joint_output_rejects_wrong_layout_and_non_finite() -> None:
    weights = _synthetic_joint_weights()
    pieces = [f"p{i}" for i in range(VOCAB)]
    truncated = {**weights, "joint.joint_net.2.bias": weights["joint.joint_net.2.bias"][:-1]}
    with pytest.raises(ValueError, match="joint output: expected"):
        pa.inspect_joint_and_embed_priors(truncated, pieces)
    poisoned = {**weights, "joint.joint_net.2.bias": weights["joint.joint_net.2.bias"].copy()}
    poisoned["joint.joint_net.2.bias"][5] = np.inf
    with pytest.raises(ValueError, match="non-finite"):
        pa.evaluate_zero_encoder_blank_state(poisoned, pieces)
    with pytest.raises(ValueError, match="vocab pieces"):
        pa.inspect_joint_and_embed_priors(weights, pieces[:-1])


# --- probing helpers ---------------------------------------------------------------------------------------


def test_slaney_center_freqs() -> None:
    centers = probing._slaney_center_freqs()
    assert centers.shape == (MELS,)
    assert np.all(np.diff(centers) > 0.0) and centers[0] > 0.0 and centers[-1] < 8000.0
    step = centers[0]
    linear = centers[centers < 1000.0]
    np.testing.assert_allclose(np.diff(linear), step, rtol=1e-12)  # Slaney scale is linear below 1 kHz
    log_part = centers[centers > 1000.0]
    ratios = log_part[1:] / log_part[:-1]
    np.testing.assert_allclose(ratios, ratios[0], rtol=1e-12)  # and geometric above
    # MELS + 1 equal mel steps reach exactly the 8 kHz Nyquist edge.
    assert centers[-1] * ratios[0] == pytest.approx(8000.0, rel=1e-12)


def test_mel_z_stats_and_ratios_handle_empty_slices() -> None:
    stats = probing._mel_z_stats(np.array([[3.0, -4.0], [0.0, 0.0]]))
    assert stats == {"mel_rms_z": 2.5, "mel_max_abs_z": 4.0, "mel_pos_peak_z": 3.0, "mel_mean_z": -0.25}
    empty = probing._mel_z_stats(np.empty((0, MELS)))
    assert empty == dict.fromkeys(probing._MEL_Z_KEYS)
    assert probing._ratio(2.0, 4.0) == 0.5
    assert probing._ratio(2.0, 0.0) == 2.0e6  # floored denominator, never a division by zero
    assert probing._ratio(2.0, None) is None and probing._ratio(None, 1.0) is None
    assert probing._diff(2.0, 0.5) == 1.5 and probing._diff(None, 0.5) is None
    json.dumps({"stats": empty, "ratio": probing._ratio(1.0, None)}, allow_nan=False)


def test_tail_peak() -> None:
    pieces = [f"p{i}" for i in range(VOCAB)]
    assert probing._tail_peak(np.empty((0, OUTPUTS)), pieces) == (None, "")
    logits = np.zeros((4, OUTPUTS))
    logits[:, BLANK_ID] = 2.0
    logits[2, 42] = 5.0
    logits[3, 7] = 4.0
    assert probing._tail_peak(logits, pieces) == (3.0, "p42")
    assert probing._tail_peak(logits, pieces)[0] == pa._peak_nonblank_margin(logits)


def test_resolve_piece_prefers_first_present_candidate() -> None:
    index = {"▁Yeah": 5, "▁M": 9}
    assert probing._resolve_piece(index, "▁Yeah", "▁Ye") == 5  # absent fallback must not be required
    assert probing._resolve_piece(index, "▁Mm", "▁M") == 9
    with pytest.raises(KeyError, match="none of the pieces"):
        probing._resolve_piece(index, "▁Okay")


def test_optimize_mel_trigger_validates_arguments() -> None:
    for target in (-1, BLANK_ID, OUTPUTS):
        with pytest.raises(ValueError, match="not a vocabulary id"):
            probing.optimize_mel_trigger(None, target, "bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="steps"):
        probing.optimize_mel_trigger(None, 0, "bad", steps=0)  # type: ignore[arg-type]


@pytest.mark.skipif(not MODEL_DIR.exists(), reason="Real Parakeet model directory not present locally")
def test_optimize_mel_trigger_reports_margin_of_returned_delta() -> None:
    import mlx.core as mx

    from ane_weights.parakeet_ref import ParakeetMLX

    model = ParakeetMLX(MODEL_DIR, dtype=mx.float32)
    target = probing._resolve_piece({p: i for i, p in enumerate(model.pieces)}, "▁Okay")
    one = probing.optimize_mel_trigger(model, target, "okay", steps=1)
    # A single step measures the margin only at delta = 0, so that is the delta the margin belongs to.
    assert one["delta_l2"] == 0.0
    three = probing.optimize_mel_trigger(model, target, "okay", steps=3)
    assert three["best_margin_logit_minus_blank"] > one["best_margin_logit_minus_blank"]
    assert three["delta_l2"] > 0.0
    assert sum(three["band_energy_shares"].values()) == pytest.approx(1.0, abs=1e-6)


# --- export tooling ----------------------------------------------------------------------------------------


def test_ir_shared_blob_keeps_each_constants_shape() -> None:
    weights = ir.Weights()
    g = ir.Graph("main", weights)
    x = g.input("x", (1, 4, 1, 1))
    row = g.const(np.arange(4.0).reshape(1, 4, 1, 1), "row")
    col = g.const(np.arange(4.0).reshape(1, 1, 4, 1), "col")  # same bytes, other shape
    g.output(g.mul(g.add(x, row), col, name="y"))
    assert len(weights.blobs) == 1
    out = g.run({"x": np.ones(4, np.float32)})["y"]
    np.testing.assert_array_equal(out, (1.0 + np.arange(4.0)).reshape(1, 4, 1, 1) * np.arange(4.0).reshape(1, 1, 4, 1))
    assert "tensor<fp16, [1,1,4,1]> col" in g.function()


def test_ir_conv_matches_direct_sum_and_fp16_rounding() -> None:
    rng = np.random.default_rng(3)
    g = ir.Graph()
    x = g.input("x", (1, 2, 5, 6))
    w = rng.normal(size=(3, 2, 3, 3)).astype(np.float32)
    b = rng.normal(size=3).astype(np.float32)
    g.output(g.conv(x, w, b, stride=(2, 1), pad=(1, 1, 0, 0), name="y"))
    feed = rng.normal(size=(1, 2, 5, 6)).astype(np.float32)
    out = g.run({"x": feed})["y"]
    padded = np.pad(feed[0], ((0, 0), (1, 1), (0, 0)))
    want = np.zeros((3, 3, 4), np.float64)
    for o, i, j in itertools.product(range(3), range(3), range(4)):
        want[o, i, j] = (w[o] * padded[:, 2 * i : 2 * i + 3, j : j + 3]).sum() + b[o]
    assert out.shape == (1, 3, 3, 4)
    np.testing.assert_allclose(out[0], want, rtol=1e-5, atol=1e-5)
    out16 = g.run({"x": feed}, fp16=True)["y"]
    np.testing.assert_array_equal(out16, out16.astype(np.float16).astype(np.float32))
    np.testing.assert_allclose(out16, out, atol=0.05)


def test_ir_rejects_invalid_graphs() -> None:
    g = ir.Graph()
    x = g.input("x", (1, 4, 2, 8))
    with pytest.raises(ValueError, match="overflows float16"):
        g.const(np.array([1.0, 7e4]))
    with pytest.raises(ValueError, match="non-finite"):
        g.const(np.array([np.nan]))
    with pytest.raises(ValueError, match="scalar"):
        g.mul(x, 1e5)
    for begin, end in ((0, 9), (-1, 4), (4, 4)):
        with pytest.raises(ValueError, match="slice"):
            g.slice(x, 3, begin, end)
    with pytest.raises(ValueError, match="reshape"):
        g.reshape(x, (1, 4, 2, 7))
    with pytest.raises(ValueError, match="concat"):
        g.concat([x, g.slice(x, 2, 0, 1)], 1)
    with pytest.raises(ValueError, match="matmul"):
        g.matmul(x, x)
    with pytest.raises(ValueError, match="conv"):
        g.conv(x, np.zeros((3, 5, 1, 1)))
    assert g.slice(x, 3, 0, 8, 2).shape == (1, 4, 2, 4)
    assert g.matmul(x, x, transpose_x=True).shape == (1, 4, 8, 8)


def test_milblob_layout() -> None:
    blobs = [np.arange(3, dtype=np.float32), np.arange(40, dtype=np.float32)]
    offsets = ir.blob_offsets(blobs)
    data = ir.milblob(blobs)
    assert struct.unpack_from("<II", data) == (2, 2)
    assert all(m % 64 == 0 for m in offsets) and offsets[0] == 64
    for blob, m in zip(blobs, offsets, strict=True):
        sentinel, dtype, size, start = struct.unpack_from("<IIQQ", data, m)
        assert (sentinel, dtype, size, start) == (0xDEADBEEF, 1, blob.size * 2, m + 64)
        np.testing.assert_array_equal(np.frombuffer(data, "<f2", blob.size, start), blob)
    assert len(data) == offsets[-1] + 64 + 80


def test_reference_load_rejects_malformed_checkpoints(tmp_path: Path) -> None:
    def write(name: str, header: bytes, payload: bytes = b"", length: int | None = None) -> Path:
        path = tmp_path / name
        path.write_bytes(struct.pack("<Q", len(header) if length is None else length) + header + payload)
        return path

    with pytest.raises(ValueError, match="not a safetensors file"):
        reference.load(write("huge.st", b"{}", length=1 << 40))
    with pytest.raises(ValueError, match="not a safetensors file"):
        reference.load(write("garbage.st", b"\xff\xfe not json"))
    (tmp_path / "short.st").write_bytes(b"abc")
    with pytest.raises(ValueError, match="not a safetensors file"):
        reference.load(tmp_path / "short.st")
    with pytest.raises(ValueError, match="missing or unexpected tensor stem/w"):
        reference.load(write("empty.st", b"{}"))
    shape = list(reference.SHAPES["stem/w"])
    nbytes = 4 * int(np.prod(shape))
    for offsets, payload, message in (
        ([0, nbytes], b"\0" * (nbytes - 4), "byte range"),  # runs past the end of the file
        ([0, nbytes - 4], b"\0" * nbytes, "byte range"),  # too short for the shape
        ([-4, nbytes - 4], b"\0" * nbytes, "byte range"),
        ("0:4", b"\0" * nbytes, "no byte range"),
        ([0, nbytes], struct.pack("<f", np.nan) * (nbytes // 4), "non-finite"),
    ):
        header = json.dumps({"stem/w": {"dtype": "F32", "shape": shape, "data_offsets": offsets}}).encode()
        with pytest.raises(ValueError, match=message):
            reference.load(write("tensor.st", header, payload))


@pytest.mark.skipif(shutil.which("plutil") is None, reason="plutil (macOS) is needed to parse hidutil output")
def test_keymap_parses_hidutil_output_or_refuses() -> None:
    def value(src: int, dst: int) -> str:
        return f"(\n    {{\n    {keymap.DST} = {dst};\n    {keymap.SRC} = {src};\n}}\n)\n"

    mic = {keymap.SRC: keymap.MIC_DICTATION_KEY, keymap.DST: keymap.F18_KEY}
    other = {keymap.SRC: 0x700000039, keymap.DST: 0x700000029}
    assert keymap.parse_hidutil_mappings("") == []
    assert keymap.parse_hidutil_mappings("(null)\n") == []
    assert keymap.parse_hidutil_mappings(value(mic[keymap.SRC], mic[keymap.DST])) == [mic]
    table = (
        "RegistryID  Key                   Value\n"
        "100000858   UserKeyMapping   " + value(mic[keymap.SRC], mic[keymap.DST]) + ""
        "1000009e6   UserKeyMapping   (null)\n"
        "100000a23   UserKeyMapping   " + value(other[keymap.SRC], other[keymap.DST])
    )
    assert keymap.parse_hidutil_mappings(table) == [mic, other]
    conflict = table + "100000a24   UserKeyMapping   " + value(other[keymap.SRC], 0x70000002A)
    for unreadable in ("not a plist {", "{a = 1;}", f"({{{keymap.SRC} = 1;}})", conflict, "RegistryID Key Value\nx\n"):
        # Reading the current mapping as "empty" would make apply/reset erase the user's other remaps.
        with pytest.raises(keymap.KeymapError):
            keymap.parse_hidutil_mappings(unreadable)
