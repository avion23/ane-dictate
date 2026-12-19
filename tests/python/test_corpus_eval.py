"""``ane-weights eval corpus``: presets, schema detection, Parquet -> WAV cache, scoring and --compare; no network."""

from __future__ import annotations

import io
import json
import urllib.request
import wave
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ane_weights import asr_metrics
from ane_weights.cli import main
from ane_weights.eval import corpus
from ane_weights.types import RATE, EvalCommand

REFS = [
    "guten morgen zusammen",
    "wir treffen uns um acht uhr",
    "er sagte das ist schön",
    "die straße ist lang",
    "vielen dank für alles",
]


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError(f"unit tests must not open a URL: {args[0]!r}")

    monkeypatch.setattr(urllib.request, "urlopen", refuse)


def _wav_bytes(seconds: float, rate: int = RATE, channels: int = 1, width: int = 2) -> bytes:
    t = np.arange(int(seconds * rate)) / rate
    tone = 0.25 * np.sin(2.0 * np.pi * 220.0 * t)
    if width == 2:
        pcm = np.repeat((tone * 32767.0).astype("<i2")[:, None], channels, axis=1).tobytes()
    else:
        pcm = np.repeat((tone * 127.0 + 128.0).astype("u1")[:, None], channels, axis=1).tobytes()
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(width)
        w.setframerate(rate)
        w.writeframes(pcm)
    return out.getvalue()


def _write_shards(tmp_path: Path, text_column: str = "transcript") -> list[Path]:
    """Five clips in two shards (3 + 2); the first shard has two row groups, the second clip is 8 kHz stereo."""
    rows = [
        {
            "audio": {"bytes": _wav_bytes(0.5 + 0.1 * k, *((8000, 2) if k == 1 else (RATE, 1))), "path": f"{k}.wav"},
            text_column: ref,
            "id": f"spk/{k:02d}",
        }
        for k, ref in enumerate(REFS)
    ]
    paths = [tmp_path / "shard0.parquet", tmp_path / "shard1.parquet"]
    pq.write_table(pa.Table.from_pylist(rows[:3]), paths[0], row_group_size=2)
    pq.write_table(pa.Table.from_pylist(rows[3:]), paths[1])
    return paths


def _spec() -> corpus.CorpusSpec:
    return corpus.CorpusSpec("unit-de", "unit/corpus", "default", "test", "de")


def _dummy_eval_stream(tmp_path: Path, hyps: dict[str, str]) -> Path:
    """An eval-stream that answers each clip (by the six-digit index its file name starts with) from hyps.json."""
    (tmp_path / "hyps.json").write_text(json.dumps(hyps), encoding="utf-8")
    binary = tmp_path / "eval-stream"
    binary.write_text(
        "#!/usr/bin/env python3\n"
        "import json, pathlib, sys\n"
        "args = sys.argv[1:]\n"
        "assert '--lang' not in args\n"
        "mode = args[args.index('--mode') + 1]\n"
        "hyps = json.loads((pathlib.Path(__file__).parent / 'hyps.json').read_text())\n"
        "for wav in (a for a in args if a.endswith('.wav')):\n"
        "    text = hyps[pathlib.Path(wav).stem[:6]]\n"
        "    n = len(text.split())\n"
        "    for m in (['batch', 'live'] if mode == 'both' else [mode]):\n"
        "        row = {'wav': wav, 'mode': m, 'text': text, 'eval_count': 1, 'encoder_ms': 10.0, 'total_ms': 12.0,\n"
        "               'wall_ms': 20.0, 'audio_s': 1.0, 'duty_pct': 1.0, 'word_confs': [0.9] * n,\n"
        "               'valid_frames': 24, 'bucket_frames': 32}\n"
        "        if m == 'live':\n"
        "            row['word_lags_ms'] = [400.0 + 100.0 * k for k in range(n)]\n"
        "        print(json.dumps(row))\n",
        encoding="utf-8",
    )
    binary.chmod(0o755)
    return binary


def _hyps(**changed: str) -> dict[str, str]:
    return {f"{k:06d}": changed.get(f"c{k}", ref) for k, ref in enumerate(REFS)}


def test_preset_registry_covers_the_public_benchmarks() -> None:
    presets = corpus.CORPUS_PRESETS
    expected = (
        ["librispeech-clean", "librispeech-other", "earnings22-chunked", "earnings22-full", "ami-ihm", "ami-sdm"]
        + [f"mls-{lang}" for lang in ("de", "fr", "es", "it", "nl", "pl", "pt")]
        + [f"fleurs-{lang}" for lang in ("en", "de", "fr", "es", "it", "nl", "pl", "tr")]
        + [f"voxpopuli-{lang}" for lang in ("en", "de", "fr", "es", "it", "nl", "pl")]
    )
    assert sorted(presets) == sorted(expected)
    assert presets["librispeech-other"] == corpus.CorpusPreset(
        "openslr/librispeech_asr", "other", "test", "en", "Table 5 (2,939 utts)"
    )
    assert (presets["mls-nl"].repo, presets["mls-nl"].config) == ("facebook/multilingual_librispeech", "dutch")
    assert (presets["fleurs-es"].repo, presets["fleurs-es"].config) == ("google/fleurs", "es_419")
    assert (presets["voxpopuli-pl"].repo, presets["voxpopuli-pl"].config) == ("facebook/voxpopuli", "pl")
    assert (presets["earnings22-full"].repo, presets["earnings22-full"].config) == ("distil-whisper/earnings22", "full")
    assert (presets["ami-sdm"].repo, presets["ami-sdm"].config) == ("edinburghcstr/ami", "sdm")
    for name, preset in presets.items():
        assert preset.split == "test"
        assert preset.language == ("en" if "-" not in name or name.split("-")[1] not in presets_langs() else name[-2:])
        asr_metrics.normalize_open_asr_words("a b", language=preset.language)  # a code the scorer accepts
    table = corpus.format_presets()
    assert all(f"`{name}`" in table for name in presets)
    assert EvalCommand.CORPUS.value == "corpus"


def presets_langs() -> set[str]:
    return {"en", "de", "fr", "es", "it", "nl", "pl", "pt", "tr"}


def test_corpus_slug_is_a_single_safe_path_segment() -> None:
    assert corpus.corpus_slug("org/data set", "de_de", "test") == "org__data-set__de_de__test"


@pytest.mark.parametrize("column", ["text", "transcript", "transcription", "raw_transcription"])
def test_detect_schema_finds_each_reference_column(column: str) -> None:
    audio = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
    schema = pa.schema([("audio", audio), (column, pa.string()), ("speaker_id", pa.int64())])
    assert corpus.detect_schema(schema) == corpus.CorpusSchema("audio", column, ())


def test_detect_schema_preferences_overrides_and_errors() -> None:
    audio = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
    fleurs = pa.schema(
        [("id", pa.int32()), ("audio", audio), ("transcription", pa.string()), ("raw_transcription", pa.string())]
    )
    assert corpus.detect_schema(fleurs) == corpus.CorpusSchema("audio", "transcription", ("id",))
    assert corpus.detect_schema(fleurs, "raw_transcription").text == "raw_transcription"
    voxpopuli = pa.schema([("audio_id", pa.string()), ("audio", audio), ("raw_text", pa.string())])
    voxpopuli = voxpopuli.append(pa.field("normalized_text", pa.string()))
    assert corpus.detect_schema(voxpopuli) == corpus.CorpusSchema("audio", "normalized_text", ("audio_id",))
    earnings = pa.schema([("file_id", pa.string()), ("clip", audio), ("segment_id", pa.string())])
    earnings = earnings.append(pa.field("transcription", pa.string()))
    assert corpus.detect_schema(earnings) == corpus.CorpusSchema("clip", "transcription", ("file_id", "segment_id"))

    with pytest.raises(ValueError, match="no text column 'words'"):
        corpus.detect_schema(fleurs, "words")
    with pytest.raises(ValueError, match="no reference column"):
        corpus.detect_schema(pa.schema([("audio", audio), ("label", pa.string())]))
    with pytest.raises(ValueError, match="expected one audio column"):
        corpus.detect_schema(pa.schema([("audio", pa.string()), ("text", pa.string())]))
    with pytest.raises(ValueError, match="expected one audio column"):
        corpus.detect_schema(pa.schema([("left", audio), ("right", audio), ("text", pa.string())]))


def test_audio_sniffing_decoding_and_decoder_choice() -> None:
    assert corpus.sniff_container(_wav_bytes(0.1)) is corpus.AudioContainer.WAV
    assert corpus.sniff_container(b"fLaC\0\0\0\x22") is corpus.AudioContainer.FLAC
    assert corpus.sniff_container(b"OggS\0\x02") is corpus.AudioContainer.OGG
    assert corpus.sniff_container(b"ID3\x04") is corpus.AudioContainer.OTHER

    samples, decoder = corpus.decode_audio(_wav_bytes(0.5, 8000, 2), has_tool=lambda tool: False)
    assert decoder is corpus.Decoder.WAVE and samples.dtype == np.float32 and len(samples) == RATE // 2
    assert 0.2 < float(np.max(np.abs(samples))) <= 0.26  # the 220 Hz tone survives the downmix and the resampling
    same, _ = corpus.decode_audio(_wav_bytes(0.5), has_tool=lambda tool: False)
    assert len(same) == RATE // 2
    assert corpus.read_pcm16_wav(_wav_bytes(0.1, width=1)) is None  # 8-bit: for an external decoder
    with pytest.raises(ValueError, match="sample rate"):
        corpus.to_16k_mono(np.zeros(4, np.float32), 0)

    only = lambda *tools: lambda tool: tool in tools  # noqa: E731
    assert corpus.choose_decoder(corpus.AudioContainer.FLAC, only("flac", "ffmpeg")) is corpus.Decoder.FLAC
    assert corpus.choose_decoder(corpus.AudioContainer.FLAC, only("afconvert")) is corpus.Decoder.AFCONVERT
    assert corpus.choose_decoder(corpus.AudioContainer.OTHER, only("flac", "afconvert")) is corpus.Decoder.AFCONVERT
    assert corpus.choose_decoder(corpus.AudioContainer.OGG, only("ffmpeg", "afconvert")) is corpus.Decoder.FFMPEG
    with pytest.raises(RuntimeError, match="no decoder for OGG audio on PATH: install ffmpeg"):
        corpus.choose_decoder(corpus.AudioContainer.OGG, only("flac", "afconvert"))
    # A WAV the standard library does not read and no tool on PATH: a loud failure, not a silent clip.
    with pytest.raises(RuntimeError, match="no decoder for WAV audio"):
        corpus.decode_audio(_wav_bytes(0.1, width=1), has_tool=lambda tool: False)


def test_http_range_file_serves_parquet_through_range_reads(tmp_path: Path) -> None:
    # Three clips of incompressible noise, two per row group: the shard is larger than the footer read.
    rng = np.random.default_rng(7)
    rows = []
    for k in range(3):
        out = io.BytesIO()
        with wave.open(out, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(RATE)
            w.writeframes(rng.integers(-3000, 3000, size=4 * RATE, dtype="<i2").tobytes())
        rows.append({"audio": {"bytes": out.getvalue(), "path": f"{k}.wav"}, "transcript": REFS[k], "id": f"spk/{k}"})
    shard = tmp_path / "noise.parquet"
    pq.write_table(pa.Table.from_pylist(rows), shard, row_group_size=2, compression="none")
    blob = shard.read_bytes()
    calls: list[tuple[int, int]] = []

    def fetch(url: str, start: int, end: int) -> tuple[bytes, int]:
        assert url == "https://hub.invalid/0.parquet" and 0 <= start < end <= len(blob)
        calls.append((start, end))
        return blob[start:end], len(blob)

    remote = corpus.HttpRangeFile("https://hub.invalid/0.parquet", fetch)
    assert calls == [(0, 1)]  # the size probe
    rows_read = list(
        corpus.iter_corpus_rows(["https://hub.invalid/0.parquet"], start=2, open_shard=lambda _: pq.ParquetFile(remote))
    )
    assert [(r.index, r.clip_id, r.text, r.text_column) for r in rows_read] == [(2, "spk/2", REFS[2], "transcript")]
    assert rows_read[0].audio == rows[2]["audio"]["bytes"]
    assert remote.requests == len(calls) and remote.bytes_fetched == sum(end - start for start, end in calls)
    # Row 2 is the only row of the second row group: the 256 kB of audio in the first group are never requested.
    first_group_audio = pq.ParquetFile(shard).metadata.row_group(0).column(0).total_compressed_size
    assert first_group_audio > 250_000 and all(start >= first_group_audio for start, _ in calls[1:])
    assert remote.bytes_fetched < len(blob)
    assert remote.seek(0, 2) == len(blob) and remote.read() == b""
    with pytest.raises(ValueError, match="seek before the start"):
        remote.seek(-1)


def test_prepare_corpus_extracts_resumes_and_then_needs_no_source(tmp_path: Path) -> None:
    shards = _write_shards(tmp_path)
    cache = tmp_path / "cache"
    logs: list[str] = []
    items, manifest = corpus.prepare_corpus(_spec(), cache_root=cache, max_clips=2, parquet=shards, log=logs.append)
    assert [item["name"] for item in items] == ["000000_spk-00", "000001_spk-01"]
    assert [item["ref"] for item in items] == REFS[:2] and {item["language"] for item in items} == {"de"}
    assert {item["category"] for item in items} == {"unit-de"}
    assert manifest["complete"] is False and manifest["text_column"] == "transcript"
    for item, seconds in zip(items, (0.5, 0.6), strict=True):
        with wave.open(item["wav"], "rb") as w:  # 16 kHz mono PCM16 whatever the source was (clip 1: 8 kHz stereo)
            assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (RATE, 1, 2)
            assert w.getnframes() == int(seconds * RATE)
    assert not list((cache / "unit-de" / "wav").glob("*.part"))

    # The same request again: served from the manifest alone, the shards are not even opened.
    gone = [tmp_path / "missing.parquet"]
    again, _ = corpus.prepare_corpus(_spec(), cache_root=cache, max_clips=2, parquet=gone, log=logs.append)
    assert again == items
    fewer, _ = corpus.prepare_corpus(_spec(), cache_root=cache, max_clips=1, parquet=gone, log=logs.append)
    assert fewer == items[:1]

    # More clips: resumed after the last cached one, across the row-group and shard boundaries, to the end.
    before = {p.name: p.stat().st_mtime_ns for p in (cache / "unit-de" / "wav").iterdir()}
    everything, manifest = corpus.prepare_corpus(
        _spec(), cache_root=cache, max_clips=0, parquet=shards, log=logs.append
    )
    assert [item["ref"] for item in everything] == REFS and manifest["complete"] is True
    assert {p.name: p.stat().st_mtime_ns for p in (cache / "unit-de" / "wav").iterdir() if p.name in before} == before
    assert json.loads((cache / "unit-de" / "manifest.json").read_text(encoding="utf-8")) == manifest
    # A complete split needs no source for any request, including one larger than the split.
    full, _ = corpus.prepare_corpus(_spec(), cache_root=cache, max_clips=99, parquet=gone, log=logs.append)
    assert full == everything

    # One cache directory holds one dataset and one reference column.
    other = corpus.CorpusSpec("unit-de", "unit/other", "default", "test", "de")
    with pytest.raises(ValueError, match="use another --cache-dir"):
        corpus.prepare_corpus(other, cache_root=cache, parquet=shards, log=logs.append)
    with pytest.raises(ValueError, match="--max-clips must be >= 0"):
        corpus.prepare_corpus(_spec(), cache_root=cache, max_clips=-1, parquet=shards, log=logs.append)
    Path(everything[4]["wav"]).unlink()
    with pytest.raises(RuntimeError, match="1 cached WAVs are gone"):
        corpus.prepare_corpus(_spec(), cache_root=cache, parquet=gone, log=logs.append)


def test_rows_without_audio_or_reference_fail_loudly(tmp_path: Path) -> None:
    audio = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
    schema = pa.schema([("audio", audio), ("text", pa.string())])
    for name, row, message in (
        ("no_bytes", {"audio": {"bytes": None, "path": "a.wav"}, "text": "a"}, "row 0 has no embedded audio bytes"),
        ("no_text", {"audio": {"bytes": _wav_bytes(0.1), "path": "a.wav"}, "text": None}, "row 0 has no 'text'"),
    ):
        path = tmp_path / f"{name}.parquet"
        pq.write_table(pa.Table.from_pylist([row], schema=schema), path)
        with pytest.raises(ValueError, match=message):
            list(corpus.iter_corpus_rows([str(path)]))


def test_evaluate_corpus_scores_in_the_corpus_language_with_all_report_fields(tmp_path: Path) -> None:
    items, _ = corpus.prepare_corpus(
        _spec(), cache_root=tmp_path / "cache", parquet=_write_shards(tmp_path), log=lambda _: None
    )
    # One substitution (um -> im: "um" is a word in German, not a filler), one folded sharp s, one leaked filler.
    hyps = _hyps(c1="wir treffen uns im acht uhr", c3="die strasse ist lang", c4="vielen dank ähm für alles")
    binary = _dummy_eval_stream(tmp_path, hyps)
    results = corpus.evaluate_corpus(
        items,
        binary=str(binary),
        model="unused",
        backend="parakeet-coreml",
        precision="q4",
        modes=("batch", "live"),
        log=lambda _: None,
    )
    assert list(results) == ["parakeet-coreml:q4:batch", "parakeet-coreml:q4:live"]
    batch, live = results.values()
    words = sum(len(ref.split()) for ref in REFS)
    assert (batch["clips"], batch["ref_words"], batch["open_asr_ref_words"]) == (5, words, words)
    assert batch["audio_s"] == 5.0
    # raw and canonical German: im, strasse and the inserted ähm are 3 errors; OpenASR folds ß and ss together.
    assert (batch["errors"], batch["norm_errors"], batch["open_asr_errors"]) == (3, 3, 2)
    assert batch["wer_pct"] == batch["norm_wer_pct"] == round(100 * 3 / words, 2)
    assert batch["open_asr_wer_pct"] == round(100 * 2 / words, 2)
    assert batch["one_word_quantum_pct"] == round(100 / words, 4)
    low, high = asr_metrics.wilson_interval_pct(2, words)
    assert batch["wilson_interval_pct"] == [round(low, 2), round(high, 2)]
    low, high = asr_metrics.wilson_interval_pct(3, words)
    assert batch["norm_wilson_interval_pct"] == [round(low, 2), round(high, 2)]
    assert batch["leaked_fillers"] == 1
    assert batch["padding_waste_pct"] == 25.0 and batch["rtfx"] == 50.0
    assert batch["ece"] is not None and 0.0 <= batch["ece"] <= 1.0
    assert batch["mean_commit_lag_ms"] is None and batch["p90_commit_lag_ms"] is None  # batch has no commit lag
    assert live["mean_commit_lag_ms"] is not None and live["p90_commit_lag_ms"] >= live["mean_commit_lag_ms"]
    assert [row["language"] for row in batch["items"]] == ["de"] * 5
    assert [row["name"] for row in batch["items"]] == [item["name"] for item in items]
    table = corpus.format_corpus_table("unit-de", results)
    assert "`parakeet-coreml:q4:live`" in table and "OpenASR WER % [Wilson 95%]" in table

    # eval-stream runs in chunks; every clip is still paired with its own reference.
    chunked = corpus.run_eval_stream(
        str(binary), "unused", "parakeet-coreml", "q4", ("batch",), items, chunk_clips=2, log=lambda _: None
    )
    assert [row["hyp"] for row in chunked["batch"]] == [hyps[f"{k:06d}"] for k in range(5)]


def test_long_references_are_scored_without_the_quadratic_calibration_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    item = {"category": "c", "name": "n", "wav": "a.wav", "ref": "eins zwei drei vier", "language": "de"}
    row = {"wav": "a.wav", "text": "eins zwei drei", "eval_count": 3, "encoder_ms": 1.0, "total_ms": 1.0}
    row |= {"audio_s": 2.0, "duty_pct": 0.1, "word_confs": [0.9, 0.9, 0.9]}
    assert corpus.score_clip(item, row)["calibration_bins"] is not None
    monkeypatch.setattr(corpus, "CALIBRATION_MAX_REF_WORDS", 3)
    scored = corpus.score_clip(item, row)
    assert scored["calibration_bins"] is None and scored["ece"] is None
    assert (scored["norm_del"], scored["norm_ref_words"]) == (1, 4)


def _cli(tmp_path: Path, *extra: str) -> list[str]:
    shards = [str(tmp_path / "shard0.parquet"), str(tmp_path / "shard1.parquet")]
    args = ["eval", "corpus", "--hf-dataset", "unit/corpus", "--lang", "de", "--parquet", *shards]
    args += ["--cache-dir", str(tmp_path / "cache"), "--binary", str(tmp_path / "eval-stream"), "--model", "unused"]
    return [*args, *extra]


def test_cli_list_presets_and_usage_errors(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["eval", "corpus", "--list-presets"]) == 0
    listed = capsys.readouterr().out
    assert all(name in listed for name in corpus.CORPUS_PRESETS) and "openslr/librispeech_asr" in listed

    _write_shards(tmp_path)
    _dummy_eval_stream(tmp_path, _hyps())
    for argv, message in (
        (["eval", "corpus"], "exactly one of --preset"),
        (["eval", "corpus", "--preset", "mls-de", "--hf-dataset", "a/b", "--lang", "de"], "exactly one of --preset"),
        (["eval", "corpus", "--preset", "mls-de", "--lang", "de"], "--lang belongs to --hf-dataset"),
        (["eval", "corpus", "--hf-dataset", "a/b"], "--hf-dataset needs --lang"),
        (_cli(tmp_path, "--mode", "none"), "--mode none transcribes nothing"),
        (_cli(tmp_path, "--binary", str(tmp_path / "absent")), "binary not found"),
        (_cli(tmp_path, "--long-form", "--cli-binary", str(tmp_path / "absent")), "--cli-binary not found"),
        (_cli(tmp_path, "--parquet", str(tmp_path / "absent.parquet")), "--parquet: no such file"),
        (_cli(tmp_path, "--compare", str(tmp_path / "absent.json")), "No such file"),
        (_cli(tmp_path, "--text-column", "words"), "no text column 'words'"),
    ):
        assert main(argv) == 2, argv
        assert message in capsys.readouterr().err
    assert not (tmp_path / "cache" / "unit__corpus__default__test" / "wav").exists() or not list(
        (tmp_path / "cache" / "unit__corpus__default__test" / "wav").iterdir()
    )


def test_cli_end_to_end_json_report_and_compare(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _write_shards(tmp_path)
    _dummy_eval_stream(tmp_path, _hyps(c1="wir treffen uns im acht uhr", c2="er sagte das ist"))
    baseline = tmp_path / "baseline.json"
    assert main(_cli(tmp_path, "--mode", "both", "--max-clips", "4", "--json", str(baseline))) == 0
    out = capsys.readouterr().out
    assert "=== unit__corpus__default__test (unit/corpus default/test, de) ===" in out
    report = json.loads(baseline.read_text(encoding="utf-8"))
    assert report["corpus"] == {
        "name": "unit__corpus__default__test",
        "repo": "unit/corpus",
        "config": "default",
        "split": "test",
        "language": "de",
        "text_column": "transcript",
        "clips": 4,
        "split_complete": False,
        "max_clips": 4,
        "cache_dir": str(tmp_path / "cache" / "unit__corpus__default__test"),
    }
    batch = report["cohere-coreml:q4:batch"]
    for key in (
        "wer_pct",
        "norm_wer_pct",
        "open_asr_wer_pct",
        "wilson_interval_pct",
        "one_word_quantum_pct",
        "ece",
        "mean_commit_lag_ms",
        "p90_commit_lag_ms",
        "padding_waste_pct",
        "leaked_fillers",
        "rtfx",
    ):
        assert key in batch and key in report["cohere-coreml:q4:live"]
    assert (batch["clips"], batch["open_asr_errors"]) == (4, 2) and len(batch["items"]) == 4

    # A second run with one error fixed, compared with the first: paired by clip, the delta is that one word.
    _dummy_eval_stream(tmp_path, _hyps(c2="er sagte das ist"))
    candidate = tmp_path / "candidate.json"
    argv = _cli(tmp_path, "--mode", "both", "--max-clips", "4", "--compare", str(baseline), "--json", str(candidate))
    assert main(argv) == 0
    out = capsys.readouterr().out
    assert "Paired bootstrap vs baseline.json" in out
    compared = json.loads(candidate.read_text(encoding="utf-8"))["compare"]
    assert compared["baseline"] == str(baseline)
    open_asr = compared["configs"]["cohere-coreml:q4:batch"]["open_asr"]
    words = sum(len(ref.split()) for ref in REFS[:4])
    assert (open_asr["utterances"], open_asr["ref_words"]) == (4, words)
    assert (open_asr["wins"], open_asr["losses"], open_asr["ties"]) == (1, 0, 3)
    assert open_asr["delta_wer_pct"] == pytest.approx(-100.0 / words)
    assert set(compared["configs"]) == {"cohere-coreml:q4:batch", "cohere-coreml:q4:live"}

    # A baseline over other clips or other configs cannot be paired: a usage error, not a number.
    assert main(_cli(tmp_path, "--mode", "both", "--max-clips", "3", "--compare", str(baseline))) == 2
    assert "different utterances" in capsys.readouterr().err
    assert main(_cli(tmp_path, "--precision", "q8", "--max-clips", "4", "--compare", str(baseline))) == 2
    assert "has no results for cohere-coreml:q8:batch" in capsys.readouterr().err


def test_http_get_retries_429_honoring_retry_after(monkeypatch: pytest.MonkeyPatch) -> None:
    import email.message
    import urllib.error

    attempts: list[int] = []
    sleeps: list[float] = []

    class _FakeResp:
        def __init__(self, body: bytes) -> None:
            self._body = body
            self.headers = {"Content-Type": "application/json"}

        def read(self) -> bytes:
            return self._body

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *_: object) -> None:
            return None

    def fake_urlopen(req: object, timeout: float = 0.0) -> _FakeResp:
        attempts.append(1)
        if len(attempts) < 3:
            hdrs = email.message.Message()
            hdrs["Retry-After"] = "1.5"
            raise urllib.error.HTTPError("https://hub.invalid/api", 429, "Too Many Requests", hdrs, None)
        return _FakeResp(b'["https://hub.invalid/0.parquet"]')

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(corpus.time, "sleep", sleeps.append)
    body, _ = corpus._http_get("https://hub.invalid/api")
    assert body == b'["https://hub.invalid/0.parquet"]'
    assert len(attempts) == 3 and sleeps == [1.5, 1.5]


def test_locked_manifest_sha256_verification_and_multilingual_slices(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import hashlib

    wav_dir = tmp_path / "bench" / "wav"
    wav_dir.mkdir(parents=True)
    clips_meta = []
    hyps: dict[str, str] = {}
    samples_spec = [
        (
            "000000_en_q",
            "en",
            "You already pushed the hotfix?",
            True,
            "rising_declarative",
            "You already pushed the hotfix?",
        ),
        ("000001_it_q", "it", "Dove hai messo le chiavi?", True, "wh_or_inverted", "Dove hai messo le chiavi."),
        (
            "000002_cs",
            "de+en",
            "Das Software Update läuft auf dem Server.",
            False,
            "none",
            "Das Software Update läuft auf dem Server.",
        ),
    ]
    for stem, lang, ref, is_q, subtype, hyp in samples_spec:
        raw_wav = _wav_bytes(1.0)
        p = wav_dir / f"{stem}.wav"
        p.write_bytes(raw_wav)
        clips_meta.append(
            {
                "id": stem,
                "name": stem,
                "wav": f"wav/{stem}.wav",
                "wav_sha256": hashlib.sha256(raw_wav).hexdigest(),
                "ref": ref,
                "lang": lang,
                "category": f"bench_{lang}",
                "is_interrogative": is_q,
                "question_subtype": subtype,
                "source_dataset": "unit_human",
            }
        )
        hyps[stem[:6]] = hyp

    manifest_path = tmp_path / "bench" / "manifest.json"
    manifest_path.write_text(
        json.dumps({"name": "locked_unit", "split": "test", "complete": True, "clips": clips_meta}),
        encoding="utf-8",
    )
    binary = _dummy_eval_stream(tmp_path, hyps)
    out_json = tmp_path / "locked_out.json"
    rc = main(
        [
            "eval",
            "corpus",
            "--manifest",
            str(manifest_path),
            "--mode",
            "both",
            "--binary",
            str(binary),
            "--model",
            "unused",
            "--json",
            str(out_json),
        ]
    )
    assert rc == 0
    capsys.readouterr()
    report = json.loads(out_json.read_text(encoding="utf-8"))
    live = report["cohere-coreml:q4:live"]
    slices = live["slices"]
    assert set(slices["by_language"]) == {"en", "it", "de+en"}
    assert slices["overall_questions"]["question_ref"] == 2
    assert slices["overall_questions"]["question_tp"] == 1
    assert slices["overall_questions"]["question_recall_pct"] == 50.0
    assert slices["rising_declarative_questions"]["question_recall_pct"] == 100.0
    assert slices["wh_or_inverted_questions"]["question_recall_pct"] == 0.0
    assert slices["codeswitch_de_en"]["norm_wer_pct"] == 0.0

    # Tampering with a single WAV byte fails SHA-256 verification loudly unless --no-verify-sha256 is set.
    tampered = wav_dir / "000000_en_q.wav"
    tampered.write_bytes(_wav_bytes(0.9))
    assert (
        main(["eval", "corpus", "--manifest", str(manifest_path), "--binary", str(binary), "--model", "unused"]) == 2
    )
    assert "SHA-256 mismatch" in capsys.readouterr().err


def test_cli_long_form_scores_ane_dictate_transcribe(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _write_shards(tmp_path)
    cli_binary = tmp_path / "ane-dictate"
    cli_binary.write_text(
        "#!/usr/bin/env python3\n"
        "import json, pathlib, sys\n"
        "args = sys.argv[1:]\n"
        "assert args[0] == 'transcribe' and args[args.index('--format') + 1] == 'json' and '--quiet' in args\n"
        "assert args[args.index('--backend') + 1] == 'cohere-coreml'\n"
        "assert args[args.index('--precision') + 1] == 'q4'\n"
        "out = pathlib.Path(args[args.index('--output-dir') + 1])\n"
        "for wav in (a for a in args if a.endswith('.wav')):\n"
        "    stem = pathlib.Path(wav).stem\n"
        "    text = 'Guten Morgen zusammen.' if stem.startswith('000000') else 'falsch'\n"
        "    (out / (stem + '.json')).write_text(json.dumps({'file': stem, 'segments': [], 'text': text}))\n",
        encoding="utf-8",
    )
    cli_binary.chmod(0o755)
    report_path = tmp_path / "long.json"
    argv = _cli(tmp_path, "--mode", "none", "--long-form", "--cli-binary", str(cli_binary), "--max-clips", "2")
    assert main([*argv, "--json", str(report_path)]) == 0
    assert "`cohere-coreml:q4:transcribe`" in capsys.readouterr().out
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert [key for key in report if key != "corpus"] == ["cohere-coreml:q4:transcribe"]
    result = report["cohere-coreml:q4:transcribe"]
    assert [row["open_asr_sub"] + row["open_asr_del"] + row["open_asr_ins"] for row in result["items"]] == [0, 6]
    assert result["open_asr_wer_pct"] == round(100 * 6 / 9, 2) and result["audio_s"] == pytest.approx(1.1)
    # What transcribe does not measure is absent, not zero; its real-time factor is over the whole process.
    assert result["ece"] is None and result["mean_commit_lag_ms"] is None and result["padding_waste_pct"] is None
    assert result["rtfx"] > 0.0 and result["wall_ms"] > 0.0
    assert result["items"][0]["encoder_ms"] is None and result["items"][0]["eval_count"] is None


def test_load_corpus_manifest_preserves_non_eu_language_codes(tmp_path: Path) -> None:
    wav_dir = tmp_path / "wav"
    wav_dir.mkdir()
    non_eu_langs = ("pt", "pl", "tr", "ar", "ja", "zh")
    clips = []
    for lang in non_eu_langs:
        wp = wav_dir / f"{lang}.wav"
        wp.write_bytes(_wav_bytes(0.2))
        clips.append({"id": f"c_{lang}", "wav": f"wav/{lang}.wav", "ref": "test", "lang": lang})
    man_path = tmp_path / "manifest.json"
    man_path.write_text(json.dumps({"clips": clips}), encoding="utf-8")

    items, _ = corpus.load_locked_manifest_items(man_path, verify_sha256=False)
    assert [it["language"] for it in items] == list(non_eu_langs)
    assert [it["lang"] for it in items] == list(non_eu_langs)


def test_download_shard_retry_streaming_sha_and_unique_transcribe_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hashlib
    import io
    import urllib.error
    import wave

    # 1. download_shard retries transient 503 and short reads, removing .part cleanly.
    payload = b"PAR1hello-shard"
    attempts = {"n": 0}

    class _Resp(io.BytesIO):
        def __init__(self, body: bytes, expected_len: int) -> None:
            super().__init__(body)
            self.headers = {"Content-Length": str(expected_len)}

        def __enter__(self) -> _Resp:
            return self

        def __exit__(self, *_exc: object) -> None:
            return None

    def _fake_urlopen(_url: str, timeout: float = 0.0) -> _Resp:
        assert timeout > 0.0
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise urllib.error.HTTPError(_url, 503, "busy", hdrs=None, fp=None)  # type: ignore[arg-type]
        if attempts["n"] == 2:
            return _Resp(payload[:4], len(payload))
        return _Resp(payload, len(payload))

    monkeypatch.setattr(corpus.urllib.request, "urlopen", _fake_urlopen)
    monkeypatch.setattr(corpus.time, "sleep", lambda _s: None)
    dst = tmp_path / "shard.parquet"
    corpus.download_shard("https://example.invalid/shard.parquet", dst)
    assert attempts["n"] == 3
    assert dst.read_bytes() == payload
    assert not dst.with_name(dst.name + ".part").exists()

    # 2. load_locked_manifest_items streams SHA-256 verification via file_digest.
    wav_a = tmp_path / "dir_a" / "same.wav"
    wav_b = tmp_path / "dir_b" / "same.wav"
    for p, val in ((wav_a, b"\x01\x00" * 16), (wav_b, b"\x02\x00" * 16)):
        p.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(p), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(val)
    man = tmp_path / "manifest.json"
    sha_a = hashlib.sha256(wav_a.read_bytes()).hexdigest()
    sha_b = hashlib.sha256(wav_b.read_bytes()).hexdigest()
    man.write_text(
        json.dumps(
            {
                "clips": [
                    {"id": "a", "wav": str(wav_a), "ref": "alpha", "wav_sha256": sha_a},
                    {"id": "b", "wav": str(wav_b), "ref": "beta", "wav_sha256": sha_b},
                ]
            }
        ),
        encoding="utf-8",
    )
    items, _ = corpus.load_locked_manifest_items(man, verify_sha256=True)
    assert len(items) == 2

    # 3. run_transcribe_cli stages unique index-keyed names so identical basenames never collide.
    fake_cli = tmp_path / "fake_cli.py"
    fake_cli.write_text(
        "#!/opt/homebrew/bin/python3.13\n"
        "import json, pathlib, sys\n"
        "out_dir = pathlib.Path(sys.argv[sys.argv.index('--output-dir') + 1])\n"
        "wavs = [a for a in sys.argv if a.endswith('.wav')]\n"
        "for w in wavs:\n"
        "    p = pathlib.Path(w)\n"
        "    txt = 'alpha' if p.stem == '000000' else 'beta'\n"
        "    (out_dir / f'{p.stem}.json').write_text(json.dumps({'text': txt}))\n",
        encoding="utf-8",
    )
    fake_cli.chmod(0o755)
    rows, wall_ms = corpus.run_transcribe_cli(str(fake_cli), "m", "cohere-coreml", "q4", items)
    assert wall_ms >= 0.0
    assert [r["hyp"] for r in rows] == ["alpha", "beta"]
