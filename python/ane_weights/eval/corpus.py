"""Public large-scale corpus evaluator for ane-dictate (``ane-weights eval corpus``).

Scores real human speech from the public, un-gated Hugging Face Parquet exports of the benchmarks of
arXiv:2509.14128v2 (LibriSpeech, MLS, FLEURS, VoxPopuli, Earnings22, AMI) or of any dataset with an audio and a
transcript column. Nothing but the standard library talks to the network, and no account or token is used:

  1. ``https://huggingface.co/api/datasets/{repo}/parquet/{config}/{split}`` lists the shards of a split.
  2. Each shard is read through HTTP Range requests (`HttpRangeFile`): its footer, then one row group at a time, so
     ``--max-clips N`` fetches the row groups that hold the first N clips and not the split. Most Hub exports
     write 100 utterances per group; FLEURS, VoxPopuli and ``earnings22-full`` write a whole shard as one group
     (300 to 900 MB, held in memory while it is decoded). ``--keep-parquet`` downloads the shards into the cache
     instead.
  3. The embedded ``audio['bytes']`` (FLAC, Opus, MP3, WAV) is transcoded to 16 kHz mono PCM16 with the standard
     library, ``flac``, ``ffmpeg`` or ``afconvert`` and written, one file at a time and renamed into place, under
     ``~/.cache/ane-dictate/corpora/<name>/wav`` next to a ``manifest.json``. A later run that asks for no more
     clips than the manifest holds does no network I/O at all; one that asks for more resumes after the last clip.

The clips run through ``eval-stream`` (``--mode batch``, ``live`` or ``both``; batch is ``Transcriber::words``, which
cuts long audio into overlapping pieces and merges them on words) and, with ``--long-form``, through
``ane-dictate transcribe`` (``transcribe_long``, the streaming reader that holds seconds of an hour-long file).
Every clip is scored in the language of its corpus by `asr_metrics.score_row`: the hypothesis as written, under
the raw, canonical and Hugging Face OpenASR normalizers. Only ``open_asr_wer_pct`` is comparable to the paper.

``--compare BASELINE.json`` pairs this run with a report saved by ``--json`` clip by clip
(`asr_metrics.paired_wer_bootstrap`), exactly as ``ane-weights eval quality --compare`` does.
"""

from __future__ import annotations

import argparse
import enum
import hashlib
import http.client
import io
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import wave
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from math import gcd
from typing import Any

import numpy as np
from scipy.signal import resample_poly

from ane_weights import asr_metrics
from ane_weights.audio import write_wav_f32
from ane_weights.eval import quality
from ane_weights.eval.runner import invoke_eval_stream
from ane_weights.policy import default_cache_dir
from ane_weights.types import RATE

CLI_DESCRIPTION = (
    "Public human-speech corpora (LibriSpeech, MLS, FLEURS, VoxPopuli, Earnings22, AMI) from Hugging Face Parquet "
    "via eval-stream / ane-dictate transcribe: three WERs, Wilson 95%% CI, lag, ECE, RTFx"
)
HF_PARQUET_API = "https://huggingface.co/api/datasets/{repo}/parquet/{config}/{split}"
DEFAULT_CACHE_DIR = str(default_cache_dir() / "corpora")
MANIFEST_NAME = "manifest.json"
MANIFEST_VERSION = 1
# Reference columns in order of preference: the column a corpus publishes as its scoring reference comes first.
TEXT_COLUMNS: tuple[str, ...] = (
    "text",
    "transcript",
    "transcription",
    "normalized_text",
    "raw_transcription",
    "raw_text",
    "sentence",
)
# Columns that name an utterance; the first group a shard has all of is used (Earnings22 chunks need two).
ID_COLUMNS: tuple[tuple[str, ...], ...] = (("id",), ("audio_id",), ("file_id", "segment_id"), ("file_id",))
BATCH_ROWS = 8  # rows of a fetched row group converted to Python objects at once
HTTP_MAX_REQUEST_BYTES = 32 << 20
HTTP_TIMEOUT_S = 120.0
HTTP_ATTEMPTS = 5
MANIFEST_SAVE_EVERY = 25
EVAL_CHUNK_CLIPS = 256  # clips per eval-stream process: bounds argv and gives a progress line per chunk
# The alignment table behind per-word correctness is quadratic in memory; a reference longer than this (a whole
# earnings call) is scored for WER only and carries no calibration bins.
CALIBRATION_MAX_REF_WORDS = 2000
EVAL_MODES: tuple[str, ...] = ("batch", "live", "both", "none")
TRANSCRIBE_MODE = "transcribe"
STREAM_KEYS: tuple[str, ...] = ("ece", "mean_commit_lag_ms", "p90_commit_lag_ms", "padding_waste_pct", "rtfx")
CORPUS_KEY = "corpus"


@dataclass(frozen=True)
class CorpusPreset:
    """One split of a public Hugging Face dataset, the language it is scored in and where the paper reports it."""

    repo: str
    config: str
    split: str
    language: str
    paper: str  # the table of arXiv:2509.14128v2 that reports this benchmark


def _build_presets() -> dict[str, CorpusPreset]:
    presets = {
        "librispeech-clean": CorpusPreset("openslr/librispeech_asr", "clean", "test", "en", "Table 5 (2,620 utts)"),
        "librispeech-other": CorpusPreset("openslr/librispeech_asr", "other", "test", "en", "Table 5 (2,939 utts)"),
    }
    mls = {"de": "german", "fr": "french", "es": "spanish", "it": "italian", "nl": "dutch", "pl": "polish"}
    for lang, config in {**mls, "pt": "portuguese"}.items():
        paper = "not reported (Table 12 has es, fr, it, nl, pl, pt)" if lang == "de" else "Table 12"
        presets[f"mls-{lang}"] = CorpusPreset("facebook/multilingual_librispeech", config, "test", lang, paper)
    fleurs = {"en": "en_us", "de": "de_de", "fr": "fr_fr", "es": "es_419", "it": "it_it", "nl": "nl_nl"}
    for lang, config in {**fleurs, "pl": "pl_pl", "tr": "tr_tr"}.items():
        paper = "not reported (Turkish is not a model language)" if lang == "tr" else "Table 11"
        presets[f"fleurs-{lang}"] = CorpusPreset("google/fleurs", config, "test", lang, paper)
    for lang in ("en", "de", "fr", "es", "it", "nl", "pl"):
        paper = "Table 5" if lang == "en" else "not in Tables 5, 11-13"
        presets[f"voxpopuli-{lang}"] = CorpusPreset("facebook/voxpopuli", lang, "test", lang, paper)
    earnings = {"chunked": "Table 5", "full": "Table 8 (long-form chunking, Canary-1B-v2)"}
    for config, paper in earnings.items():
        presets[f"earnings22-{config}"] = CorpusPreset("distil-whisper/earnings22", config, "test", "en", paper)
    for config, paper in {"ihm": "Table 5", "sdm": "not in Table 5"}.items():
        presets[f"ami-{config}"] = CorpusPreset("edinburghcstr/ami", config, "test", "en", paper)
    return presets


CORPUS_PRESETS: dict[str, CorpusPreset] = _build_presets()


@dataclass(frozen=True)
class CorpusSpec:
    """What is evaluated: the cache name of a corpus, its dataset split and the language it is scored in."""

    name: str
    repo: str
    config: str
    split: str
    language: str


def _sanitize_slug(raw: str) -> str:
    """Replaces runs outside ``[A-Za-z0-9._-]`` with a single ``-``."""
    out: list[str] = []
    in_sep = False
    for ch in raw:
        if (ch.isascii() and ch.isalnum()) or ch in "._-":
            out.append(ch)
            in_sep = False
        elif not in_sep:
            out.append("-")
            in_sep = True
    return "".join(out)


def corpus_slug(repo: str, config: str, split: str) -> str:
    """Cache directory name of a dataset split that is no preset: ``org__dataset__config__split``."""
    return _sanitize_slug("__".join((repo.replace("/", "__"), config, split)))


def format_presets() -> str:
    """Markdown table of `CORPUS_PRESETS`."""
    lines = ["| Preset | Dataset | Config | Split | Lang | arXiv:2509.14128v2 |", "|---|---|---|---|---|---|"]
    lines += [
        f"| `{name}` | `{p.repo}` | `{p.config}` | `{p.split}` | `{p.language}` | {p.paper} |"
        for name, p in CORPUS_PRESETS.items()
    ]
    return "\n".join(lines)


def _pyarrow_parquet() -> Any:
    try:
        import pyarrow.parquet as pq
    except ImportError as error:
        raise RuntimeError(
            "ane-weights eval corpus reads Parquet with pyarrow: install it with "
            "`pip install 'ane-weights[corpus]'`"
        ) from error
    return pq


# --- HTTP --------------------------------------------------------------------------------------------------------


def _retry_delay_seconds(attempt: int, retry_after: str | None = None) -> float:
    if retry_after:
        try:
            parsed = float(retry_after.strip())
            if parsed > 0.0:
                return min(max(parsed, 0.5), 30.0)
        except ValueError:
            pass
    return min(float(2 ** (attempt - 1)), 16.0)


def http_get(url: str, headers: dict[str, str] | None = None) -> tuple[bytes, Any]:
    """Body and response headers of a GET. Retries transient network errors, 5xx, 408 and 429 (Retry-After)."""
    request = urllib.request.Request(url, headers=headers or {})
    for attempt in range(1, HTTP_ATTEMPTS + 1):
        retry_after: str | None = None
        try:
            with urllib.request.urlopen(request, timeout=HTTP_TIMEOUT_S) as response:
                return response.read(), response.headers
        except urllib.error.HTTPError as error:
            retryable = error.code >= 500 or error.code in (408, 429)
            if not retryable or attempt == HTTP_ATTEMPTS:
                hint = (
                    " (a gated or private dataset: only un-gated ones are supported)"
                    if error.code in (401, 403)
                    else ""
                )
                raise RuntimeError(f"GET {url}: HTTP {error.code} {error.reason}{hint}") from error
            retry_after = error.headers.get("Retry-After") if error.headers is not None else None
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, ConnectionError) as error:
            if attempt == HTTP_ATTEMPTS:
                raise RuntimeError(f"GET {url}: {error}") from error
        time.sleep(_retry_delay_seconds(attempt, retry_after))
    raise AssertionError("unreachable: the last attempt returns or raises")


def fetch_range(url: str, start: int, end: int) -> tuple[bytes, int]:
    """Bytes ``[start, end)`` of `url` and the size of the whole resource, from one Range request.

    The Hub answers a shard URL with a redirect to a signed, expiring CDN link; asking the stable URL every time
    means a run of any length never holds an expired one.
    """
    body, headers = http_get(url, {"Range": f"bytes={start}-{end - 1}"})
    cr = headers.get("Content-Range", "")
    valid_cr = False
    cr_end = cr_total = 0
    if cr.startswith("bytes "):
        rng_part, slash, total_str = cr[6:].partition("/")
        s_str, dash, e_str = rng_part.partition("-")
        if (
            slash
            and dash
            and s_str.isascii()
            and s_str.isdigit()
            and e_str.isascii()
            and e_str.isdigit()
            and total_str.isascii()
            and total_str.isdigit()
        ):
            cr_start, cr_end, cr_total = int(s_str), int(e_str), int(total_str)
            valid_cr = cr_start == start and len(body) == cr_end - start + 1
    if not valid_cr:
        raise RuntimeError(f"GET {url}: no usable Content-Range for bytes {start}-{end - 1}")
    return body, cr_total


class HttpRangeFile(io.RawIOBase):
    """Read-only seekable file over an HTTP resource: what a Parquet reader needs to fetch a footer and pages.

    `fetch(url, start, end)` returns the bytes and the total size; ``requests`` and ``bytes_fetched`` count the I/O.
    """

    def __init__(self, url: str, fetch: Callable[[str, int, int], tuple[bytes, int]] = fetch_range) -> None:
        super().__init__()
        self._url = url
        self._fetch = fetch
        self._pos = 0
        self.requests = 0
        self.bytes_fetched = 0
        _, self._size = self._get(0, 1)

    def _get(self, start: int, end: int) -> tuple[bytes, int]:
        data, size = self._fetch(self._url, start, end)
        self.requests += 1
        self.bytes_fetched += len(data)
        return data, size

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        base = {os.SEEK_SET: 0, os.SEEK_CUR: self._pos, os.SEEK_END: self._size}[whence]
        if base + offset < 0:
            raise ValueError(f"seek before the start of {self._url}")
        self._pos = base + offset
        return self._pos

    def read(self, size: int = -1) -> bytes:
        end = self._size if size < 0 else min(self._size, self._pos + size)
        parts: list[bytes] = []
        while self._pos < end:
            data, _ = self._get(self._pos, min(end, self._pos + HTTP_MAX_REQUEST_BYTES))
            parts.append(data)
            self._pos += len(data)
        return b"".join(parts)

    def readinto(self, buffer: Any) -> int:
        data = self.read(len(buffer))
        buffer[: len(data)] = data
        return len(data)


def resolve_parquet_urls(repo: str, config: str, split: str) -> list[str]:
    """The Parquet shard URLs of a dataset split, in order, from the Hub's un-gated listing."""
    quoted = {key: urllib.parse.quote(value, safe="/") for key, value in (("repo", repo), ("config", config))}
    url = HF_PARQUET_API.format(**quoted, split=urllib.parse.quote(split, safe=""))
    body, _ = http_get(url)
    urls = json.loads(body)
    if not isinstance(urls, list) or not urls or not all(isinstance(u, str) for u in urls):
        raise RuntimeError(f"{url}: expected a list of Parquet shard URLs, got {body[:200]!r}")
    return urls


def download_shard(url: str, dst: pathlib.Path) -> None:
    """Downloads one shard to `dst` through a ``.part`` file renamed into place, with retry/backoff."""
    if dst.is_file():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(dst.name + ".part")
    for attempt in range(1, HTTP_ATTEMPTS + 1):
        retry_after: str | None = None
        try:
            with urllib.request.urlopen(url, timeout=HTTP_TIMEOUT_S) as response, part.open("wb") as out:
                shutil.copyfileobj(response, out, length=1 << 20)
                expected = response.headers.get("Content-Length")
            if expected is not None and part.stat().st_size != int(expected):
                actual = part.stat().st_size
                raise ConnectionError(f"{actual} of {expected} bytes arrived")
            os.replace(part, dst)
            return
        except urllib.error.HTTPError as error:
            part.unlink(missing_ok=True)
            retryable = error.code >= 500 or error.code in (408, 429)
            if not retryable or attempt == HTTP_ATTEMPTS:
                raise RuntimeError(f"GET {url}: HTTP {error.code} {error.reason}") from error
            retry_after = error.headers.get("Retry-After") if error.headers is not None else None
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, ConnectionError) as error:
            part.unlink(missing_ok=True)
            if attempt == HTTP_ATTEMPTS:
                raise RuntimeError(f"GET {url}: {error}") from error
        finally:
            if part.exists():
                part.unlink(missing_ok=True)
        time.sleep(_retry_delay_seconds(attempt, retry_after))
    raise AssertionError("unreachable: the last attempt returns or raises")


# --- Parquet -----------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class CorpusSchema:
    """The columns of a shard that hold the audio, the reference text and the utterance id (possibly none)."""

    audio: str
    text: str
    ids: tuple[str, ...]


def detect_schema(schema: Any, text_column: str | None = None) -> CorpusSchema:
    """Finds the audio, reference and id columns of a `pyarrow.Schema`; ValueError names what is missing.

    The audio column is ``audio``, else the only struct column with a ``bytes`` field (the Hub's Audio feature).
    The reference is `text_column` when given, else the first of `TEXT_COLUMNS` the shard has.
    """
    import pyarrow as pa

    names = list(schema.names)

    def embeds_bytes(name: str) -> bool:
        kind = schema.field(name).type
        return pa.types.is_struct(kind) and any(field.name == "bytes" for field in kind)

    audio = [name for name in names if embeds_bytes(name)]
    if "audio" in audio:
        audio = ["audio"]
    if len(audio) != 1:
        raise ValueError(f"expected one audio column (a struct with 'bytes'), found {audio or 'none'} in {names}")
    if text_column is not None:
        if text_column not in names:
            raise ValueError(f"no text column {text_column!r} in {names}")
        text = text_column
    else:
        found = [name for name in TEXT_COLUMNS if name in names]
        if not found:
            raise ValueError(f"no reference column (one of {TEXT_COLUMNS}) in {names}: pass --text-column")
        text = found[0]
    ids = next((group for group in ID_COLUMNS if all(name in names for name in group)), ())
    return CorpusSchema(audio[0], text, ids)


@dataclass(frozen=True)
class RawClip:
    """One row of a corpus: its position in the split, its id (empty without an id column), text and audio file."""

    index: int
    clip_id: str
    text: str
    audio: bytes
    text_column: str


def _open_shard(shard: str) -> Any:
    """`pyarrow.parquet.ParquetFile` of a local path or, for an ``http(s)://`` URL, of an `HttpRangeFile`."""
    pq = _pyarrow_parquet()
    source = HttpRangeFile(shard) if shard.startswith(("http://", "https://")) else shard
    return pq.ParquetFile(source)


def iter_corpus_rows(
    shards: Sequence[str],
    *,
    start: int = 0,
    text_column: str | None = None,
    open_shard: Callable[[str], Any] = _open_shard,
) -> Iterator[RawClip]:
    """The rows of a split from row `start` on, shard by shard and `BATCH_ROWS` at a time.

    Shards and row groups that lie before `start` are skipped from their footers alone. A row without embedded
    audio bytes or with a null reference raises: it cannot be scored, and dropping it would shift every later index.
    """
    index = start
    skip = start
    for shard in shards:
        with open_shard(shard) as parquet:
            meta = parquet.metadata
            if skip >= meta.num_rows:
                skip -= meta.num_rows
                continue
            schema = detect_schema(parquet.schema_arrow, text_column)
            group = 0
            while skip >= meta.row_group(group).num_rows:
                skip -= meta.row_group(group).num_rows
                group += 1
            columns = [schema.audio, schema.text, *schema.ids]
            for batch in parquet.iter_batches(
                batch_size=BATCH_ROWS, row_groups=range(group, meta.num_row_groups), columns=columns
            ):
                rows = batch.to_pylist()
                if skip >= len(rows):
                    skip -= len(rows)
                    continue
                for row in rows[skip:]:
                    audio = row[schema.audio]
                    if not audio or not audio.get("bytes"):
                        raise ValueError(f"{shard}: row {index} has no embedded audio bytes")
                    if row[schema.text] is None:
                        raise ValueError(f"{shard}: row {index} has no {schema.text!r}")
                    clip_id = "_".join(str(row[name]) for name in schema.ids)
                    yield RawClip(index, clip_id, str(row[schema.text]), audio["bytes"], schema.text)
                    index += 1
                skip = 0


# --- Audio -------------------------------------------------------------------------------------------------------


class AudioContainer(enum.Enum):
    """What the first bytes of an embedded audio file say it is."""

    WAV = "wav"
    FLAC = "flac"
    OGG = "ogg"
    OTHER = "bin"  # MP3, M4A, ...: left to a general decoder


class Decoder(enum.Enum):
    """What turns an embedded audio file into 16 kHz mono PCM16."""

    WAVE = "wave"  # the standard library, for PCM16 WAV
    FLAC = "flac"
    FFMPEG = "ffmpeg"
    AFCONVERT = "afconvert"


def sniff_container(data: bytes) -> AudioContainer:
    if data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        return AudioContainer.WAV
    if data[:4] == b"fLaC":
        return AudioContainer.FLAC
    if data[:4] == b"OggS":
        return AudioContainer.OGG
    return AudioContainer.OTHER


def read_pcm16_wav(data: bytes) -> tuple[np.ndarray, int] | None:
    """Mono float32 samples in [-1, 1] and the sample rate of a PCM16 WAV; None for any other WAV encoding.

    Channels are averaged. 24-bit, float and compressed WAVs are for the external decoders.
    """
    try:
        with wave.open(io.BytesIO(data), "rb") as w:
            if w.getsampwidth() != 2:
                return None
            channels, rate = w.getnchannels(), w.getframerate()
            pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    except wave.Error:
        return None
    samples = pcm.astype(np.float32) / 32768.0
    if channels > 1:
        samples = samples[: len(samples) // channels * channels].reshape(-1, channels).mean(axis=1, dtype=np.float32)
    return samples, rate


def to_16k_mono(samples: np.ndarray, rate: int) -> np.ndarray:
    """`samples` at `RATE`: unchanged at 16 kHz, else polyphase-resampled (Kaiser-windowed low-pass) and clipped."""
    if rate <= 0:
        raise ValueError(f"sample rate must be positive, got {rate}")
    if rate == RATE:
        return samples.astype(np.float32, copy=False)
    g = gcd(RATE, rate)
    return np.clip(resample_poly(samples, RATE // g, rate // g), -1.0, 1.0).astype(np.float32)


def choose_decoder(container: AudioContainer, has_tool: Callable[[str], bool]) -> Decoder:
    """The decoder for a file no PCM16 WAV reader takes; RuntimeError naming what to install when none can.

    ``flac`` decodes FLAC bit-exactly, ``ffmpeg`` decodes everything, ``afconvert`` (Core Audio) everything but Ogg.
    """
    match container:
        case AudioContainer.FLAC:
            order = (Decoder.FLAC, Decoder.FFMPEG, Decoder.AFCONVERT)
        case AudioContainer.OGG:
            order = (Decoder.FFMPEG,)
        case AudioContainer.WAV | AudioContainer.OTHER:
            order = (Decoder.FFMPEG, Decoder.AFCONVERT)
    for decoder in order:
        if has_tool(decoder.value):
            return decoder
    wanted = " or ".join(decoder.value for decoder in order)
    raise RuntimeError(f"no decoder for {container.name} audio on PATH: install {wanted}")


def _tool_command(decoder: Decoder, src: pathlib.Path, dst: pathlib.Path) -> list[str]:
    match decoder:
        case Decoder.FLAC:
            return ["flac", "--decode", "--silent", "--force", "-o", str(dst), str(src)]
        case Decoder.FFMPEG:
            rate = ["-ac", "1", "-ar", str(RATE), "-c:a", "pcm_s16le"]
            return ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(src), *rate, str(dst)]
        case Decoder.AFCONVERT:
            return ["afconvert", "-f", "WAVE", "-d", f"LEI16@{RATE}", "-c", "1", str(src), str(dst)]
        case Decoder.WAVE:
            raise ValueError("the standard-library WAV reader is no external tool")


def decode_audio(data: bytes, has_tool: Callable[[str], bool] | None = None) -> tuple[np.ndarray, Decoder]:
    """16 kHz mono float32 samples of an embedded audio file, and what decoded it.

    A PCM16 WAV is read in process; anything else goes through the tool `choose_decoder` picks, whose PCM16
    output (at the source rate for ``flac``) is resampled here if needed. A tool failure raises with its stderr.
    """
    container = sniff_container(data)
    direct = read_pcm16_wav(data) if container is AudioContainer.WAV else None
    if direct is not None:
        return to_16k_mono(*direct), Decoder.WAVE
    decoder = choose_decoder(container, has_tool or (lambda tool: shutil.which(tool) is not None))
    with tempfile.TemporaryDirectory(prefix="ane-corpus-") as tmp:
        src = pathlib.Path(tmp) / f"in.{container.value}"
        dst = pathlib.Path(tmp) / "out.wav"
        src.write_bytes(data)
        proc = subprocess.run(_tool_command(decoder, src, dst), capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not dst.is_file():
            raise RuntimeError(
                f"{decoder.value} failed ({proc.returncode}) on {container.name} audio: {proc.stderr.strip()}"
            )
        decoded = read_pcm16_wav(dst.read_bytes())
    if decoded is None:
        raise RuntimeError(f"{decoder.value} did not write a PCM16 WAV for {container.name} audio")
    return to_16k_mono(*decoded), decoder


# --- Cache -------------------------------------------------------------------------------------------------------


def clip_name(index: int, clip_id: str) -> str:
    """File stem of a clip: its position in the split (which alone makes it unique) and its sanitized id."""
    safe = _sanitize_slug(clip_id).strip("-.")[:80]
    return f"{index:06d}_{safe}" if safe else f"{index:06d}"


def _write_json_atomic(path: pathlib.Path, payload: Any) -> None:
    part = path.with_name(path.name + ".part")
    part.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(part, path)


def load_manifest(corpus_dir: pathlib.Path) -> dict[str, Any] | None:
    """The manifest of a cached corpus, None when there is none; ValueError for one of another version."""
    path = corpus_dir / MANIFEST_NAME
    if not path.is_file():
        return None
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("version") != MANIFEST_VERSION:
        raise ValueError(f"{path}: manifest version {manifest.get('version')!r}, expected {MANIFEST_VERSION}")
    return manifest


def extend_manifest(
    corpus_dir: pathlib.Path,
    manifest: dict[str, Any],
    rows: Iterator[RawClip],
    want: int | None,
    *,
    decode: Callable[[bytes], tuple[np.ndarray, Decoder]] = decode_audio,
    log: Callable[[str], None] = print,
) -> None:
    """Appends clips from `rows` to `manifest` until it holds `want` (None: until the split ends), saving as it goes.

    Each WAV is written under a ``.part`` name and renamed, and the manifest is rewritten the same way every
    `MANIFEST_SAVE_EVERY` clips, so an interrupted run leaves a shorter, valid corpus that the next one resumes.
    ``complete`` is set once the split has been read to its end.
    """
    clips: list[dict[str, Any]] = manifest["clips"]
    wav_dir = corpus_dir / "wav"
    wav_dir.mkdir(parents=True, exist_ok=True)
    exhausted = True
    try:
        if want is not None and len(clips) >= want:
            return
        for raw in rows:
            if raw.index != len(clips):
                raise RuntimeError(f"row {raw.index} arrived where clip {len(clips)} was expected")
            if manifest["text_column"] not in (None, raw.text_column):
                raise ValueError(f"reference column changed from {manifest['text_column']!r} to {raw.text_column!r}")
            manifest["text_column"] = raw.text_column
            samples, decoder = decode(raw.audio)
            name = clip_name(raw.index, raw.clip_id)
            part = wav_dir / f"{name}.wav.part"
            write_wav_f32(part, samples)
            os.replace(part, wav_dir / f"{name}.wav")
            clips.append(
                {
                    "name": name,
                    "id": raw.clip_id,
                    "wav": f"wav/{name}.wav",
                    "ref": raw.text,
                    "audio_s": round(len(samples) / RATE, 3),
                    "decoder": decoder.value,
                }
            )
            if len(clips) % MANIFEST_SAVE_EVERY == 0:
                _write_json_atomic(corpus_dir / MANIFEST_NAME, manifest)
                log(f"[eval corpus] {corpus_dir.name}: {len(clips)} clips cached")
            if want is not None and len(clips) >= want:
                exhausted = False
                break
        manifest["complete"] = exhausted
    finally:
        _write_json_atomic(corpus_dir / MANIFEST_NAME, manifest)


def prepare_corpus(
    spec: CorpusSpec,
    *,
    cache_root: pathlib.Path,
    max_clips: int | None = None,
    keep_parquet: bool = False,
    parquet: Sequence[pathlib.Path] = (),
    text_column: str | None = None,
    log: Callable[[str], None] = print,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The first `max_clips` clips of a corpus (0 or None: the whole split) as scoring items, and its manifest.

    Clips the cache already holds are used as they are, without network I/O; missing ones are extracted from
    `parquet` (local shards) or from the Hub: streamed by Range requests, or downloaded into ``<cache>/parquet``
    first when `keep_parquet`. A cache built from another dataset or reference column raises instead of mixing.
    """
    if max_clips is not None and max_clips < 0:
        raise ValueError(f"--max-clips must be >= 0, got {max_clips}")
    want = max_clips or None
    corpus_dir = cache_root / spec.name
    source = {"repo": spec.repo, "config": spec.config, "split": spec.split, "requested_text_column": text_column}
    manifest = load_manifest(corpus_dir)
    if manifest is None:
        manifest = {
            "version": MANIFEST_VERSION,
            "source": source,
            "language": spec.language,
            "text_column": None,
            "complete": False,
            "clips": [],
        }
    elif manifest["source"] != source:
        raise ValueError(
            f"{corpus_dir} caches {manifest['source']}, not {source}: use another --cache-dir or delete it"
        )
    have = len(manifest["clips"])
    if not manifest["complete"] and (want is None or have < want):
        corpus_dir.mkdir(parents=True, exist_ok=True)
        if parquet:
            shards = [str(path) for path in parquet]
        else:
            shards = resolve_parquet_urls(spec.repo, spec.config, spec.split)
            if keep_parquet:
                local = [corpus_dir / "parquet" / f"{k:04d}.parquet" for k in range(len(shards))]
                for url, dst in zip(shards, local, strict=True):
                    log(f"[eval corpus] {spec.name}: downloading {url}")
                    download_shard(url, dst)
                shards = [str(path) for path in local]
        log(f"[eval corpus] {spec.name}: extracting clips from {have} on ({len(shards)} shard(s))")
        extend_manifest(
            corpus_dir, manifest, iter_corpus_rows(shards, start=have, text_column=text_column), want, log=log
        )
    items = [
        {
            "category": spec.name,
            "name": clip["name"],
            "wav": str(corpus_dir / clip["wav"]),
            "ref": clip["ref"],
            "language": spec.language,
        }
        for clip in manifest["clips"][:want]
    ]
    if not items:
        raise RuntimeError(f"{spec.name}: the split holds no clips")
    missing = [item["wav"] for item in items if not pathlib.Path(item["wav"]).is_file()]
    if missing:
        raise RuntimeError(
            f"{corpus_dir}: {len(missing)} cached WAVs are gone (e.g. {missing[0]}): delete the directory"
        )
    return items, manifest


# --- Transcription & scoring -------------------------------------------------------------------------------------


def load_locked_manifest_items(
    manifest_or_dir: pathlib.Path,
    *,
    max_clips: int | None = None,
    verify_sha256: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Loads a locked multi-language human benchmark manifest.json and optionally verifies every WAV SHA-256."""
    if max_clips is not None and max_clips < 0:
        raise ValueError(f"--max-clips must be >= 0, got {max_clips}")
    target = pathlib.Path(manifest_or_dir).expanduser().resolve()
    if target.is_dir():
        target = target / MANIFEST_NAME
    if not target.is_file():
        raise FileNotFoundError(f"manifest not found: {target}")
    base_dir = target.parent
    manifest = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or not isinstance(manifest.get("clips"), list):
        raise ValueError(f"{target}: expected a JSON object with a 'clips' list")
    want = max_clips or None
    selected = manifest["clips"][:want]
    if not selected:
        raise RuntimeError(f"{target}: manifest holds no clips")

    items: list[dict[str, Any]] = []
    for idx, clip in enumerate(selected):
        if not isinstance(clip, dict):
            raise ValueError(f"{target}: clip {idx} is not a JSON object")
        wav_rel = clip.get("wav")
        if not wav_rel:
            raise ValueError(f"{target}: clip {idx} is missing 'wav'")
        wav_path = pathlib.Path(str(wav_rel))
        if not wav_path.is_absolute():
            wav_path = (base_dir / wav_path).resolve()
        if not wav_path.is_file():
            raise FileNotFoundError(f"{target}: missing WAV {wav_path}")
        expected_sha = clip.get("wav_sha256") or clip.get("sha256")
        if verify_sha256 and expected_sha:
            with wav_path.open("rb") as fh:
                actual_sha = hashlib.file_digest(fh, "sha256").hexdigest()
            if actual_sha != str(expected_sha).lower():
                raise ValueError(
                    f"{target}: SHA-256 mismatch for {wav_path.name}: expected {expected_sha}, got {actual_sha}"
                )
        raw_lang = str(clip.get("lang") or clip.get("language") or manifest.get("language") or "en").strip() or "en"
        scorer_lang = raw_lang
        clip_id = str(clip.get("id") or clip.get("name") or f"clip_{idx:06d}")
        name = str(clip.get("name") or clip_id)
        ref = str(clip.get("ref") if clip.get("ref") is not None else clip.get("text", ""))
        is_q = bool(clip.get("is_interrogative", ref.strip().rstrip("\"')»”]").endswith("?")))
        q_sub = str(clip.get("question_subtype") or ("interrogative" if is_q else "none"))
        cat = str(clip.get("category") or f"lang_{raw_lang}")
        items.append(
            {
                "id": clip_id,
                "category": cat,
                "name": name,
                "wav": str(wav_path),
                "ref": ref,
                "language": scorer_lang,
                "lang": raw_lang,
                "is_interrogative": is_q,
                "question_subtype": q_sub,
                "source_dataset": str(clip.get("source_dataset", "")),
            }
        )
    return items, manifest


def score_clip(item: dict[str, Any], row: dict[str, Any]) -> dict[str, Any]:
    """`asr_metrics.score_row` of one clip in its corpus language; see `CALIBRATION_MAX_REF_WORDS` for long ones."""
    if len(item["ref"].split()) > CALIBRATION_MAX_REF_WORDS:
        row = {key: value for key, value in row.items() if key != "word_confs"}
    scored = asr_metrics.score_row(item, row, mid_break_categories=(), language=item["language"])
    for extra_key in ("id", "lang", "is_interrogative", "question_subtype", "source_dataset"):
        if extra_key in item:
            scored[extra_key] = item[extra_key]
    return scored


def _eval_stream_lang_arg(raw_lang: str | None) -> str:
    """Maps a clip's corpus language tag to an `eval-stream --lang` mask ('auto' when multilingual/detect)."""
    if not raw_lang:
        return "auto"
    norm = raw_lang.strip().lower().replace("+", ",")
    if norm in ("", "auto", "detect", "multi", "none", "unknown"):
        return "auto"
    return norm


def run_eval_stream(
    binary: str,
    model: str,
    backend: str,
    precision: str,
    modes: tuple[str, ...],
    items: Sequence[dict[str, Any]],
    *,
    chunk_clips: int = EVAL_CHUNK_CLIPS,
    jobs: int = 1,
    lang_mode: str = "auto",
    verbatim: bool = False,
    log: Callable[[str], None] = print,
) -> dict[str, list[dict[str, Any]]]:
    """Runs eval-stream over `items` in chunks of `chunk_clips` and returns the scored rows of each mode."""
    if jobs < 1:
        raise ValueError(f"jobs must be >= 1, got {jobs}")
    if lang_mode not in ("auto", "corpus"):
        raise ValueError(f"lang_mode must be 'auto' or 'corpus', got {lang_mode!r}")
    scored: dict[str, list[dict[str, Any]]] = {mode: [] for mode in modes}

    # Build (lang_arg | None, [(orig_idx, item), ...]) chunks so original item ordering is preserved exactly.
    indexed_chunks: list[tuple[str | None, list[tuple[int, dict[str, Any]]]]] = []
    if lang_mode == "corpus":
        by_lang: dict[str, list[tuple[int, dict[str, Any]]]] = {}
        for idx, it in enumerate(items):
            l_arg = _eval_stream_lang_arg(str(it.get("lang") or it.get("language") or ""))
            by_lang.setdefault(l_arg, []).append((idx, it))
        for l_arg, group in by_lang.items():
            for at in range(0, len(group), chunk_clips):
                indexed_chunks.append((l_arg, group[at : at + chunk_clips]))
    else:
        all_indexed = list(enumerate(items))
        for at in range(0, len(all_indexed), chunk_clips):
            indexed_chunks.append((None, all_indexed[at : at + chunk_clips]))

    def _run_chunk(
        entry: tuple[str | None, list[tuple[int, dict[str, Any]]]],
    ) -> list[tuple[int, dict[str, dict[str, Any]]]]:
        l_arg, pair_chunk = entry
        chunk = [it for _, it in pair_chunk]
        by_mode = invoke_eval_stream(
            binary, model, backend, precision, modes, [it["wav"] for it in chunk], lang=l_arg, verbatim=verbatim
        )
        per_mode_scored = {
            mode: [score_clip(item, row) for item, row in zip(chunk, by_mode[mode], strict=True)] for mode in modes
        }
        return [
            (orig_idx, {mode: per_mode_scored[mode][pos] for mode in modes})
            for pos, (orig_idx, _) in enumerate(pair_chunk)
        ]

    ordered: dict[str, list[dict[str, Any] | None]] = {mode: [None] * len(items) for mode in modes}
    done_clips = 0
    if jobs == 1 or len(indexed_chunks) <= 1:
        for entry in indexed_chunks:
            for orig_idx, row_by_mode in _run_chunk(entry):
                for mode in modes:
                    ordered[mode][orig_idx] = row_by_mode[mode]
            done_clips += len(entry[1])
            log(f"[eval corpus] eval-stream {backend}:{precision} {'+'.join(modes)}: {done_clips}/{len(items)} clips")
    else:
        with ThreadPoolExecutor(max_workers=min(jobs, len(indexed_chunks))) as pool:
            for entry, part in zip(indexed_chunks, pool.map(_run_chunk, indexed_chunks), strict=True):
                for orig_idx, row_by_mode in part:
                    for mode in modes:
                        ordered[mode][orig_idx] = row_by_mode[mode]
                done_clips += len(entry[1])
                log(
                    f"[eval corpus] eval-stream {backend}:{precision} {'+'.join(modes)} (jobs={jobs}): "
                    f"{done_clips}/{len(items)} clips"
                )
    for mode in modes:
        scored[mode] = [row for row in ordered[mode] if row is not None]
    return scored


def run_transcribe_cli(
    cli_binary: str, model: str, backend: str, precision: str, items: Sequence[dict[str, Any]]
) -> tuple[list[dict[str, Any]], float]:
    """Scored rows of ``ane-dictate transcribe --format json`` over `items`, and the wall time of the process in ms.

    This is the path a user's recording takes (``transcribe_long``): the audio is streamed from disk, so an hour of
    it takes the memory of seconds. The rows carry the text only; the encoder timings, confidences and commit lags
    of eval-stream do not exist here and stay None.
    """
    with tempfile.TemporaryDirectory(prefix="ane-corpus-cli-") as tmp:
        tmp_root = pathlib.Path(tmp)
        in_dir = tmp_root / "in"
        out_dir = tmp_root / "out"
        in_dir.mkdir()
        out_dir.mkdir()
        staged_inputs: list[str] = []
        for idx, item in enumerate(items):
            src_wav = pathlib.Path(item["wav"]).resolve()
            suffix = src_wav.suffix or ".wav"
            link = in_dir / f"{idx:06d}{suffix}"
            os.symlink(src_wav, link)
            staged_inputs.append(str(link))
        cmd = [cli_binary, "transcribe", "--format", "json", "--output-dir", str(out_dir), "--quiet"]
        cmd += ["--backend", backend, "--precision", precision, "--model", model, *staged_inputs]
        start = time.monotonic()
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        wall_ms = 1000.0 * (time.monotonic() - start)
        if proc.returncode != 0:
            raise RuntimeError(f"{cli_binary} transcribe failed ({proc.returncode}): {proc.stderr.strip()}")
        rows = []
        for idx, item in enumerate(items):
            out = out_dir / f"{idx:06d}.json"
            if not out.is_file():
                raise RuntimeError(f"{cli_binary} transcribe wrote no transcript for {item['wav']}")
            document = json.loads(out.read_text(encoding="utf-8"))
            with wave.open(item["wav"], "rb") as w:
                audio_s = w.getnframes() / w.getframerate()
            unmeasured = dict.fromkeys(("eval_count", "encoder_ms", "total_ms", "duty_pct"))
            rows.append(
                score_clip(item, {"wav": item["wav"], "text": document["text"], "audio_s": audio_s, **unmeasured})
            )
    return rows, wall_ms


def wer_report(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Pooled error rates of scored rows with the resolution and uncertainty of their denominator.

    ``wer_pct``, ``norm_wer_pct`` and ``open_asr_wer_pct`` are errors summed over reference words summed, under the
    raw, canonical and OpenASR normalizers (None without reference words). ``one_word_quantum_pct`` and
    ``wilson_interval_pct`` (95 %) belong to ``open_asr_wer_pct``, the rate comparable to arXiv:2509.14128v2;
    ``norm_wilson_interval_pct`` to ``norm_wer_pct``. The interval reads the WER as a proportion of reference words
    (errors capped at the word count) and treats words as independent; errors cluster within utterances, so it is a
    lower bound on the uncertainty, and ``--compare`` (a bootstrap over utterances) is what decides between two runs.
    """
    out: dict[str, Any] = {"clips": len(rows), "audio_s": round(sum(r["audio_s"] for r in rows), 3)}
    for prefix, key in (("", "wer_pct"), ("norm_", "norm_wer_pct"), ("open_asr_", "open_asr_wer_pct")):
        ref_words = sum(r[f"{prefix}ref_words"] for r in rows)
        errors = sum(r[f"{prefix}sub"] + r[f"{prefix}del"] + r[f"{prefix}ins"] for r in rows)
        out[f"{prefix}ref_words"] = ref_words
        out[f"{prefix}errors"] = errors
        out[key] = round(100.0 * errors / ref_words, 2) if ref_words else None
    for prefix, key in (("open_asr_", "wilson_interval_pct"), ("norm_", "norm_wilson_interval_pct")):
        ref_words = out[f"{prefix}ref_words"]
        interval = asr_metrics.wilson_interval_pct(min(out[f"{prefix}errors"], ref_words), ref_words)
        out[key] = None if interval is None else [round(interval[0], 2), round(interval[1], 2)]
    quantum = asr_metrics.min_detectable_wer_delta_pct(out["open_asr_ref_words"])
    out["one_word_quantum_pct"] = None if quantum is None else round(quantum["one_word_quantum_pct"], 4)
    out["leaked_fillers"] = sum(r["leaked_fillers"] for r in rows)
    out["adjacent_duplicates"] = sum(r["adjacent_duplicates"] for r in rows)
    return out


def stream_report(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Calibration, commit lag, bucket padding and real-time factor of eval-stream rows (`asr_metrics.summarize`)."""
    summary = asr_metrics.summarize(rows)
    return {key: summary.get(key) for key in STREAM_KEYS}


def _slice_summary(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    base = wer_report(rows)
    st_rep = stream_report(rows)
    q_ref = sum(int(r.get("question_ref", 0)) for r in rows)
    q_hyp = sum(int(r.get("question_hyp", 0)) for r in rows)
    q_tp = sum(int(r.get("question_tp", 0)) for r in rows)
    q_rec = round(100.0 * q_tp / q_ref, 2) if q_ref else None
    q_prec = round(100.0 * q_tp / q_hyp, 2) if q_hyp else None
    q_f1 = round(200.0 * q_tp / (q_ref + q_hyp), 2) if (q_ref + q_hyp) else None
    return {
        **base,
        "mean_commit_lag_ms": st_rep.get("mean_commit_lag_ms"),
        "p90_commit_lag_ms": st_rep.get("p90_commit_lag_ms"),
        "ece": st_rep.get("ece"),
        "question_ref": q_ref,
        "question_hyp": q_hyp,
        "question_tp": q_tp,
        "question_recall_pct": q_rec,
        "question_precision_pct": q_prec,
        "question_f1_pct": q_f1,
    }


def manifest_slices_report(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Stratified slice summaries across languages, interrogative subtypes, and code-switching."""
    langs = sorted({str(r.get("lang") or r.get("language") or "unknown") for r in rows})
    by_lang = {
        lg: _slice_summary([r for r in rows if str(r.get("lang") or r.get("language")) == lg])
        for lg in langs
    }
    q_all = [r for r in rows if bool(r.get("is_interrogative")) or int(r.get("question_ref", 0)) > 0]
    q_decl = [r for r in rows if r.get("question_subtype") == "rising_declarative"]
    q_wh = [r for r in rows if r.get("question_subtype") == "wh_or_inverted"]
    cs_rows = [r for r in rows if str(r.get("lang", "")) == "de+en"]
    return {
        "overall_questions": _slice_summary(q_all) if q_all else None,
        "rising_declarative_questions": _slice_summary(q_decl) if q_decl else None,
        "wh_or_inverted_questions": _slice_summary(q_wh) if q_wh else None,
        "codeswitch_de_en": _slice_summary(cs_rows) if cs_rows else None,
        "by_language": by_lang,
    }


def _cell(value: float | None, digits: int = 2) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def format_corpus_table(name: str, results: dict[str, dict[str, Any]]) -> str:
    """Markdown table of the per-config summaries of one corpus."""
    lines = [
        f"\n=== {name} ===",
        "| Config | Clips | Audio s | RefW | WER % | Norm WER % | OpenASR WER % [Wilson 95%] | 1-word % | ECE | "
        "Lag ms (p90) | Pad waste % | Fillers | RTFx |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cfg, s in results.items():
        low, high = s["wilson_interval_pct"] or (None, None)
        lines.append(
            f"| `{cfg}` | {s['clips']} | {s['audio_s']:.1f} | {s['open_asr_ref_words']} | {_cell(s['wer_pct'])} | "
            f"{_cell(s['norm_wer_pct'])} | {_cell(s['open_asr_wer_pct'])} [{_cell(low)}, {_cell(high)}] | "
            f"{_cell(s['one_word_quantum_pct'], 4)} | {_cell(s['ece'], 3)} | {_cell(s['mean_commit_lag_ms'], 0)} "
            f"({_cell(s['p90_commit_lag_ms'], 0)}) | {_cell(s['padding_waste_pct'])} | {s['leaked_fillers']} | "
            f"{_cell(s['rtfx'], 1)} |"
        )
    return "\n".join(lines)


def evaluate_corpus(
    items: Sequence[dict[str, Any]],
    *,
    binary: str,
    model: str,
    backend: str,
    precision: str,
    modes: tuple[str, ...],
    cli_binary: str | None = None,
    jobs: int = 1,
    chunk_clips: int = EVAL_CHUNK_CLIPS,
    lang_mode: str = "auto",
    verbatim: bool = False,
    log: Callable[[str], None] = print,
) -> dict[str, dict[str, Any]]:
    """Summaries keyed ``backend:precision:mode``: the eval-stream `modes`, then ``transcribe`` if `cli_binary` is set.

    Each holds `wer_report`, the `STREAM_KEYS` and the scored ``items``. For ``transcribe`` the stream keys are None
    except ``rtfx``, which there is audio over the wall time of the whole process, model load included.
    """
    results: dict[str, dict[str, Any]] = {}
    if modes:
        scored = run_eval_stream(
            binary,
            model,
            backend,
            precision,
            modes,
            items,
            chunk_clips=chunk_clips,
            jobs=jobs,
            lang_mode=lang_mode,
            verbatim=verbatim,
            log=log,
        )
        has_multi_slices = len({str(it.get("lang") or it.get("language")) for it in items}) > 1 or any(
            it.get("is_interrogative") for it in items
        )
        for mode in modes:
            rows = scored[mode]
            entry: dict[str, Any] = {**wer_report(rows), **stream_report(rows)}
            if has_multi_slices:
                entry["slices"] = manifest_slices_report(rows)
            entry["items"] = rows
            results[f"{backend}:{precision}:{mode}"] = entry
    if cli_binary is not None:
        rows, wall_ms = run_transcribe_cli(cli_binary, model, backend, precision, items)
        report = wer_report(rows)
        rtfx = round(report["audio_s"] * 1000.0 / wall_ms, 2) if wall_ms > 0.0 else None
        results[f"{backend}:{precision}:{TRANSCRIBE_MODE}"] = {
            **report,
            **dict.fromkeys(STREAM_KEYS),
            "rtfx": rtfx,
            "wall_ms": round(wall_ms, 2),
            "items": rows,
        }
    return results


# --- CLI ---------------------------------------------------------------------------------------------------------


def add_corpus_arguments(parser: argparse.ArgumentParser) -> None:
    """Arguments of `ane-weights eval corpus`."""
    parser.add_argument("--preset", choices=tuple(CORPUS_PRESETS), help="Built-in public benchmark (--list-presets)")
    parser.add_argument("--list-presets", action="store_true", help="Print the built-in presets and exit")
    parser.add_argument("--hf-dataset", metavar="REPO", help="Custom un-gated Hugging Face dataset, e.g. org/name")
    parser.add_argument(
        "--manifest",
        default=None,
        metavar="PATH",
        help="Locked local benchmark manifest.json (or directory) with SHA-256-verified WAVs and per-clip languages",
    )
    parser.add_argument(
        "--no-verify-sha256",
        action="store_true",
        help="Skip per-WAV SHA-256 digest verification when loading --manifest",
    )
    parser.add_argument("--hf-config", metavar="CFG", default="default", help="Its config (default: default)")
    parser.add_argument("--hf-split", metavar="SPLIT", default="test", help="Its split (default: test)")
    parser.add_argument("--lang", help="Language the custom dataset is scored in (en, de, fr, ...)")
    parser.add_argument(
        "--text-column", default=None, help=f"Reference column (default: the first of {', '.join(TEXT_COLUMNS)})"
    )
    parser.add_argument(
        "--parquet", nargs="+", default=[], metavar="FILE", help="Local Parquet shards of the split, instead of the Hub"
    )
    parser.add_argument("--cache-dir", default=DEFAULT_CACHE_DIR, help="Root of the WAV and manifest cache")
    parser.add_argument("--max-clips", type=int, default=0, help="First N clips of the split; 0 (default) is all of it")
    parser.add_argument(
        "--keep-parquet",
        action="store_true",
        help="Download whole shards into the cache instead of streaming row batches by HTTP Range requests",
    )
    parser.add_argument("--binary", default="./build/eval-stream", help="Path to eval-stream binary")
    parser.add_argument(
        "--model",
        default=None,
        help="Model directory (default: cohere)",
    )
    parser.add_argument("--backend", default="cohere-coreml", help="eval-stream / ane-dictate backend")
    parser.add_argument("--precision", default="q4", help="Encoder precision (q4 or q8)")
    parser.add_argument(
        "--lang-mode",
        choices=("auto", "corpus"),
        default="auto",
        help="Language passed to eval-stream: auto (default, tests live LID) or corpus (passes clip/corpus --lang)",
    )
    parser.add_argument("--verbatim", action="store_true", help="Pass --verbatim to eval-stream (Cohere backends)")
    parser.add_argument(
        "--mode", default="batch", choices=EVAL_MODES, help="eval-stream modes; none needs --long-form (default: batch)"
    )
    parser.add_argument(
        "--jobs", type=int, default=1, help="Parallel eval-stream chunk workers for deterministic scoring (default: 1)"
    )
    parser.add_argument(
        "--long-form",
        action="store_true",
        help="Also transcribe every clip with `ane-dictate transcribe` (--cli-binary): the streaming long-audio path",
    )
    parser.add_argument("--cli-binary", default="./build/ane-dictate", help="Path to ane-dictate, for --long-form")
    parser.add_argument("--json", default=None, help="Optional output path for structured JSON evaluation results")
    parser.add_argument(
        "--compare",
        default=None,
        metavar="BASELINE.json",
        help="Report saved by --json to compare with: paired-bootstrap 95%% CI and sign test of the WER difference",
    )


def spec_from_args(args: argparse.Namespace) -> CorpusSpec:
    """The corpus the arguments name; ValueError unless it is exactly one preset or one custom dataset with --lang."""
    manifest_arg = getattr(args, "manifest", None)
    chosen_sources = int(args.preset is not None) + int(args.hf_dataset is not None) + int(manifest_arg is not None)
    if chosen_sources != 1:
        raise ValueError(
            "pass exactly one of --preset NAME (see --list-presets), --hf-dataset REPO, and --manifest PATH"
        )
    if args.preset is not None:
        if args.lang is not None:
            raise ValueError(f"--lang belongs to --hf-dataset; preset {args.preset} is scored in its own language")
        preset = CORPUS_PRESETS[args.preset]
        return CorpusSpec(args.preset, preset.repo, preset.config, preset.split, preset.language)
    if not args.lang:
        raise ValueError("--hf-dataset needs --lang: every clip is scored by the rules of its language")
    slug = corpus_slug(args.hf_dataset, args.hf_config, args.hf_split)
    return CorpusSpec(slug, args.hf_dataset, args.hf_config, args.hf_split, args.lang)


def _eval_modes(mode: str) -> tuple[str, ...]:
    match mode:
        case "batch" | "live":
            return (mode,)
        case "both":
            return asr_metrics.MODES
        case "none":
            return ()
    raise ValueError(f"unknown mode {mode!r}: expected one of {EVAL_MODES}")


def run_corpus_args(args: argparse.Namespace) -> int:
    """Runs the evaluation described by parsed `add_corpus_arguments` arguments; 2 on a usage error."""
    if args.list_presets:
        print(format_presets())
        return 0
    manifest_arg = getattr(args, "manifest", None)
    spec: CorpusSpec | None = None
    try:
        is_local_manifest = manifest_arg is not None and args.preset is None and args.hf_dataset is None
        if is_local_manifest:
            if args.lang is not None:
                raise ValueError("--lang belongs to --hf-dataset; --manifest carries per-clip languages")
        else:
            spec = spec_from_args(args)
        modes = _eval_modes(args.mode)
        if not modes and not args.long_form:
            raise ValueError("--mode none transcribes nothing without --long-form")
        if modes and not os.path.exists(args.binary):
            raise ValueError(f"binary not found: {args.binary}")
        if args.long_form and not os.path.exists(args.cli_binary):
            raise ValueError(f"--cli-binary not found: {args.cli_binary}")
        missing = [path for path in args.parquet if not os.path.isfile(path)]
        if missing:
            raise ValueError(f"--parquet: no such file: {', '.join(missing)}")
        cfgs = [f"{args.backend}:{args.precision}:{mode}" for mode in modes]
        cfgs += [f"{args.backend}:{args.precision}:{TRANSCRIBE_MODE}"] if args.long_form else []
        baseline = quality.load_baseline(pathlib.Path(args.compare), cfgs) if args.compare else None
        if is_local_manifest:
            manifest_path = pathlib.Path(manifest_arg).expanduser().resolve()
            items, manifest = load_locked_manifest_items(
                manifest_path,
                max_clips=args.max_clips,
                verify_sha256=not getattr(args, "no_verify_sha256", False),
            )
            fallback_name = manifest_path.parent.name if manifest_path.is_file() else manifest_path.name
            m_name = str(manifest.get("name") or fallback_name)
            spec = CorpusSpec(m_name, "local/manifest", "locked", str(manifest.get("split", "test")), "multi")
        else:
            if spec is None:
                raise RuntimeError("Corpus spec must be set when not loading a local manifest")
            items, manifest = prepare_corpus(
                spec,
                cache_root=pathlib.Path(args.cache_dir),
                max_clips=args.max_clips,
                keep_parquet=args.keep_parquet,
                parquet=[pathlib.Path(path) for path in args.parquet],
                text_column=args.text_column,
            )
    except (OSError, ValueError) as error:
        print(f"[eval corpus] {error}", file=sys.stderr)
        return 2

    jobs = int(getattr(args, "jobs", 1))
    resolved_model = args.model if args.model else str(quality.default_model_dir_for_backend(args.backend))
    chunk_sz = max(32, min(EVAL_CHUNK_CLIPS, -(-len(items) // max(jobs * 2, 1)))) if jobs > 1 else EVAL_CHUNK_CLIPS
    results: dict[str, Any] = evaluate_corpus(
        items,
        binary=args.binary,
        model=resolved_model,
        backend=args.backend,
        precision=args.precision,
        modes=modes,
        cli_binary=args.cli_binary if args.long_form else None,
        jobs=jobs,
        chunk_clips=chunk_sz,
        lang_mode=str(getattr(args, "lang_mode", "auto")),
        verbatim=bool(getattr(args, "verbatim", False)),
    )
    print(format_corpus_table(f"{spec.name} ({spec.repo} {spec.config}/{spec.split}, {spec.language})", results))

    comparison = None
    if baseline is not None:
        try:
            comparison = quality.compare_to_baseline(baseline, results)
        except ValueError as error:
            print(f"[eval corpus] --compare: {error}", file=sys.stderr)
            return 2
        print(quality.format_compare_table(comparison, pathlib.Path(args.compare).name))

    results[CORPUS_KEY] = {
        "name": spec.name,
        "repo": spec.repo,
        "config": spec.config,
        "split": spec.split,
        "language": spec.language,
        "text_column": manifest.get("text_column"),
        "clips": len(items),
        "split_complete": bool(manifest.get("complete", True)) and len(items) == len(manifest["clips"]),
        "max_clips": args.max_clips,
        "cache_dir": (
            str(pathlib.Path(manifest_arg).expanduser().resolve())
            if manifest_arg is not None
            else str(pathlib.Path(args.cache_dir) / spec.name)
        ),
        "manifest_sha256": manifest.get("manifest_sha256"),
    }
    if manifest_arg is None:
        del results[CORPUS_KEY]["manifest_sha256"]
    if comparison is not None:
        results[quality.COMPARE_KEY] = {"baseline": str(args.compare), "configs": comparison}
    if args.json:
        out = pathlib.Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\nSaved full JSON results to {args.json}")
    return 0


__all__ = [
    "CORPUS_PRESETS",
    "TEXT_COLUMNS",
    "AudioContainer",
    "CorpusPreset",
    "CorpusSchema",
    "CorpusSpec",
    "Decoder",
    "HttpRangeFile",
    "add_corpus_arguments",
    "choose_decoder",
    "corpus_slug",
    "decode_audio",
    "detect_schema",
    "evaluate_corpus",
    "format_presets",
    "iter_corpus_rows",
    "prepare_corpus",
    "read_pcm16_wav",
    "resolve_parquet_urls",
    "run_corpus_args",
    "sniff_container",
    "spec_from_args",
    "to_16k_mono",
    "wer_report",
]
