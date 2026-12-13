#!/usr/bin/env python3
"""Personal voice capture & Gemini multimodal ground-truth cross-check CLI for ane-dictate.

Records your voice on macOS (or ingests existing WAV/M4A/CAF/MP3 clips, e.g. AirDropped from
iPhone), runs ``eval-stream`` (Cohere 2.0 ``batch`` + ``live``), obtains a strict verbatim
multilingual unverified transcript from Gemini (or an explicit offline ``--ref-text``), scores
both modes with ``ane_weights.asr_metrics.score_row``, prints concise word-level diffs, and writes
JSON + Markdown reports under ``data/personal_voice/runs/YYYY-MM-DD_HHMMSS/`` (gitignored).

Zero extra pip dependencies: uses Python stdlib + ``ane_weights.asr_metrics``.
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import hashlib
import json
import math
import os
import re
import shutil
import signal
import ssl
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import wave
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
_PYTHON_SRC = REPO_ROOT / "python"
if str(_PYTHON_SRC) not in sys.path:
    sys.path.insert(0, str(_PYTHON_SRC))

from ane_weights import asr_metrics  # noqa: E402

DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "personal_voice"
DEFAULT_EVAL_STREAM = REPO_ROOT / "build" / "eval-stream"
DEFAULT_MODEL_DIR = Path.home() / "Library" / "Application Support" / "ane-dictate" / "cohere"
DEFAULT_BACKEND = "cohere-coreml"
DEFAULT_GEMINI_MODEL = "gemini-4-hydrogen"
GEMINI_API_KEY_ENV_VARS: tuple[str, ...] = ("GEMINI_API_KEY", "GEMINI_AI_ULTRA_API_KEY")
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"

TARGET_SAMPLE_RATE = 16000
TARGET_CHANNELS = 1
TARGET_SAMPLE_WIDTH = 2
GEMINI_MAX_INLINE_BYTES = 20 * 1024 * 1024
SUPPORTED_AUDIO_SUFFIXES: frozenset[str] = frozenset(
    {".wav", ".m4a", ".caf", ".mp3", ".aac", ".aif", ".aiff", ".flac"}
)
_GEMINI_MODEL_RE = re.compile(r"^[A-Za-z0-9._-]+$")

GEMINI_TRANSCRIPTION_PROMPT = (
    "Transcribe the audio strictly verbatim in the exact language(s) spoken. "
    "Preserve code-switching across languages, original scripts, diacritics, numbers as spoken or standardly "
    "written in the spoken language, and natural punctuation. "
    "Do NOT translate, paraphrase, summarize, add commentary, add speaker labels, add timestamps, or wrap "
    "the output in markdown code fences. Return ONLY the verbatim transcript text (or an empty response if "
    "there is no intelligible speech)."
)

SWIFT_RECORDER_SOURCE = r"""import AVFoundation
import Foundation

guard CommandLine.arguments.count >= 2 else {
    fputs("swift-rec: missing output WAV path\n", stderr)
    exit(2)
}

let outURL = URL(fileURLWithPath: CommandLine.arguments[1])
let settings: [String: Any] = [
    AVFormatIDKey: Int(kAudioFormatLinearPCM),
    AVSampleRateKey: 16000.0,
    AVNumberOfChannelsKey: 1,
    AVLinearPCMBitDepthKey: 16,
    AVLinearPCMIsBigEndianKey: false,
    AVLinearPCMIsFloatKey: false,
]

do {
    let recorder = try AVAudioRecorder(url: outURL, settings: settings)
    guard recorder.prepareToRecord(), recorder.record() else {
        fputs("swift-rec: failed to start AVAudioRecorder (check macOS Microphone permission)\n", stderr)
        exit(1)
    }
    print("READY")
    fflush(stdout)
    _ = readLine()
    recorder.stop()
} catch {
    fputs("swift-rec error: \(error.localizedDescription)\n", stderr)
    exit(1)
}
"""


class VoiceCrosscheckError(RuntimeError):
    """Base error raised loudly on any unrecoverable cross-check failure."""


class AudioPreparationError(VoiceCrosscheckError):
    """Invalid, unreadable, unsupported, or unconvertible audio input."""


class RecorderError(VoiceCrosscheckError):
    """Microphone recording failed or produced invalid audio."""


class EvalStreamError(VoiceCrosscheckError):
    """eval-stream binary, model bundle, execution, or output validation failed."""


class GeminiError(VoiceCrosscheckError):
    """Gemini configuration, network/TLS, HTTP, or response-parsing failure."""


class RecorderBackend(StrEnum):
    REC = "rec"
    FFMPEG = "ffmpeg"
    SWIFT = "swift"


@dataclass(frozen=True)
class WavMetadata:
    path: Path
    sample_rate: int
    channels: int
    sample_width: int
    n_frames: int
    duration_s: float


@dataclass(frozen=True)
class PreparedClip:
    source_path: Path
    wav_path: Path
    converted: bool
    metadata: WavMetadata


@dataclass(frozen=True)
class DiffOp:
    kind: str  # "eq" | "sub" | "del" | "ins"
    ref_word: str | None
    hyp_word: str | None


@dataclass(frozen=True)
class GeminiResult:
    model: str
    text: str
    latency_ms: float
    finish_reason: str | None
    usage_metadata: dict[str, Any] | None
    model_version: str | None = None
    response_id: str | None = None


def redact_secret(text: str, secret: str | None) -> str:
    """Replaces raw and URL-encoded forms of `secret` with `[REDACTED]`."""
    if not secret:
        return text
    sanitized = text.replace(secret, "[REDACTED]")
    quoted = urllib.parse.quote(secret, safe="")
    if quoted and quoted != secret:
        sanitized = sanitized.replace(quoted, "[REDACTED]")
    return sanitized


def read_gemini_api_key(env: Mapping[str, str] | None = None) -> str:
    """Reads `GEMINI_API_KEY` (or `GEMINI_AI_ULTRA_API_KEY`) strictly from environment; fails loudly if unset."""
    source = os.environ if env is None else env
    for var_name in GEMINI_API_KEY_ENV_VARS:
        raw = source.get(var_name, "").strip()
        if raw:
            return raw
    raise GeminiError(
        "GEMINI_API_KEY (or GEMINI_AI_ULTRA_API_KEY) environment variable is not set. "
        "Export an API key or pass --no-gemini --ref-text."
    )


def inspect_wav(path: Path) -> WavMetadata:
    """Reads and validates basic PCM WAV header metadata."""
    if not path.is_file():
        raise AudioPreparationError(f"WAV file does not exist: {path}")
    try:
        with wave.open(str(path), "rb") as reader:
            params = reader.getparams()
    except (wave.Error, EOFError, OSError) as exc:
        raise AudioPreparationError(f"cannot read WAV {path}: {exc}") from exc

    if params.comptype != "NONE":
        raise AudioPreparationError(f"{path}: expected uncompressed PCM WAV, got compression {params.comptype!r}")
    if params.framerate <= 0 or params.nchannels <= 0 or params.sampwidth <= 0:
        raise AudioPreparationError(f"{path}: invalid WAV parameters {params}")
    if params.nframes <= 0:
        raise AudioPreparationError(f"{path}: WAV contains 0 audio frames")

    return WavMetadata(
        path=path,
        sample_rate=params.framerate,
        channels=params.nchannels,
        sample_width=params.sampwidth,
        n_frames=params.nframes,
        duration_s=params.nframes / float(params.framerate),
    )


def is_target_pcm16_wav(meta: WavMetadata) -> bool:
    """Returns True when a WAV matches ane-dictate's 16 kHz mono 16-bit PCM requirement."""
    return (
        meta.sample_rate == TARGET_SAMPLE_RATE
        and meta.channels == TARGET_CHANNELS
        and meta.sample_width == TARGET_SAMPLE_WIDTH
    )


def convert_to_pcm16_wav(
    src: Path,
    dst: Path,
    *,
    afconvert_bin: str | None = None,
) -> WavMetadata:
    """Converts any macOS-supported audio file (M4A/CAF/MP3/non-16k WAV) to 16 kHz mono PCM16 WAV via `afconvert`."""
    if not src.is_file():
        raise AudioPreparationError(f"input audio file does not exist: {src}")
    binary = afconvert_bin or shutil.which("afconvert")
    if not binary:
        raise AudioPreparationError(
            f"cannot convert {src.name}: macOS 'afconvert' tool was not found in PATH"
        )
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [binary, "-f", "WAVE", "-d", f"LEI16@{TARGET_SAMPLE_RATE}", "-c", str(TARGET_CHANNELS), str(src), str(dst)]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip() or f"exit status {proc.returncode}"
        raise AudioPreparationError(f"afconvert failed for {src}: {detail}")
    meta = inspect_wav(dst)
    if not is_target_pcm16_wav(meta):
        raise AudioPreparationError(
            f"afconvert output {dst} has unexpected format: {meta.sample_rate} Hz, "
            f"{meta.channels} ch, {meta.sample_width * 8}-bit"
        )
    return meta


def collect_input_audio_paths(raw_inputs: Sequence[Path]) -> list[Path]:
    """Expands files and directories into an ordered list of supported audio files."""
    if not raw_inputs:
        raise AudioPreparationError("no audio inputs provided")
    collected: list[Path] = []
    for raw in raw_inputs:
        path = raw.expanduser()
        if path.is_dir():
            matches = sorted(
                p for p in path.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_AUDIO_SUFFIXES
            )
            if not matches:
                raise AudioPreparationError(
                    f"no supported audio files ({', '.join(sorted(SUPPORTED_AUDIO_SUFFIXES))}) found in {path}"
                )
            collected.extend(matches)
        elif path.is_file():
            if path.suffix.lower() not in SUPPORTED_AUDIO_SUFFIXES:
                raise AudioPreparationError(
                    f"unsupported audio format {path.suffix!r} for {path} "
                    f"(supported: {', '.join(sorted(SUPPORTED_AUDIO_SUFFIXES))})"
                )
            collected.append(path)
        else:
            raise AudioPreparationError(f"audio path does not exist: {path}")
    return collected


def prepare_audio_clips(
    input_paths: Sequence[Path],
    work_dir: Path,
    *,
    afconvert_bin: str | None = None,
) -> list[PreparedClip]:
    """Validates WAV inputs and auto-converts non-16kHz-mono-PCM16 or compressed clips via `afconvert`."""
    clips: list[PreparedClip] = []
    for idx, src in enumerate(input_paths):
        resolved = src.resolve()
        if resolved.suffix.lower() == ".wav":
            meta = inspect_wav(resolved)
            if is_target_pcm16_wav(meta):
                clips.append(PreparedClip(source_path=resolved, wav_path=resolved, converted=False, metadata=meta))
                continue
        dst = work_dir / f"{idx:03d}_{resolved.stem}.wav"
        converted_meta = convert_to_pcm16_wav(resolved, dst, afconvert_bin=afconvert_bin)
        clips.append(PreparedClip(source_path=resolved, wav_path=dst, converted=True, metadata=converted_meta))
    return clips


def detect_recorder_backend(
    preferred: str = "auto",
    *,
    which: Callable[[str], str | None] = shutil.which,
) -> tuple[RecorderBackend, str]:
    """Selects an available macOS audio recording backend (`rec`, `ffmpeg`, or built-in `swift`)."""
    pref = preferred.strip().lower()
    if pref == "auto":
        for backend in (RecorderBackend.REC, RecorderBackend.FFMPEG, RecorderBackend.SWIFT):
            found = which(backend.value)
            if found:
                return backend, found
        raise RecorderError(
            "no macOS audio recorder found (checked 'rec', 'ffmpeg', and 'swift' in PATH)"
        )
    try:
        backend = RecorderBackend(pref)
    except ValueError as exc:
        raise RecorderError(f"unknown recorder backend {preferred!r}; expected auto, rec, ffmpeg, or swift") from exc
    found = which(backend.value)
    if not found:
        raise RecorderError(f"requested recorder backend {backend.value!r} was not found in PATH")
    return backend, found


def build_recorder_command(
    backend: RecorderBackend,
    binary: str,
    dst: Path,
    *,
    swift_script_path: Path | None = None,
) -> list[str]:
    """Builds the exact CLI invocation for the chosen macOS microphone recorder."""
    if backend is RecorderBackend.REC:
        return [
            binary,
            "-q",
            "-r",
            str(TARGET_SAMPLE_RATE),
            "-c",
            str(TARGET_CHANNELS),
            "-b",
            str(TARGET_SAMPLE_WIDTH * 8),
            "-e",
            "signed-integer",
            str(dst),
        ]
    if backend is RecorderBackend.FFMPEG:
        return [
            binary,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "avfoundation",
            "-i",
            ":default",
            "-ac",
            str(TARGET_CHANNELS),
            "-ar",
            str(TARGET_SAMPLE_RATE),
            "-sample_fmt",
            "s16",
            "-y",
            str(dst),
        ]
    if backend is RecorderBackend.SWIFT:
        if swift_script_path is None:
            raise RecorderError("swift recorder backend requires swift_script_path")
        return [binary, str(swift_script_path), str(dst)]
    raise RecorderError(f"unhandled recorder backend: {backend!r}")


def record_voice_clip(
    dst: Path,
    *,
    preferred_backend: str = "auto",
    wait_for_stop: Callable[[], None] | None = None,
    which: Callable[[str], str | None] = shutil.which,
) -> tuple[WavMetadata, RecorderBackend]:
    """Records 16 kHz mono PCM16 audio from the macOS default microphone until Enter is pressed."""
    backend, binary = detect_recorder_backend(preferred_backend, which=which)
    dst.parent.mkdir(parents=True, exist_ok=True)
    stop_wait = wait_for_stop or (lambda: _prompt_stop_recording(backend, dst))

    with tempfile.TemporaryDirectory(prefix="voice_crosscheck_rec_") as tmp_dir:
        swift_script: Path | None = None
        if backend is RecorderBackend.SWIFT:
            swift_script = Path(tmp_dir) / "record_mic.swift"
            swift_script.write_text(SWIFT_RECORDER_SOURCE, encoding="utf-8")

        cmd = build_recorder_command(backend, binary, dst, swift_script_path=swift_script)
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE if backend is RecorderBackend.SWIFT else subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            if backend is RecorderBackend.SWIFT:
                assert proc.stdout is not None and proc.stdin is not None
                ready_line = proc.stdout.readline().strip()
                if ready_line != "READY":
                    _, stderr_text = proc.communicate(timeout=5)
                    detail = stderr_text.strip() or f"unexpected swift recorder startup output {ready_line!r}"
                    raise RecorderError(f"swift microphone capture failed to start: {detail}")
                stop_wait()
                try:
                    proc.stdin.write("\n")
                    proc.stdin.flush()
                    proc.stdin.close()
                except BrokenPipeError:
                    pass
                _, stderr_text = proc.communicate(timeout=15)
                if proc.returncode != 0:
                    raise RecorderError(f"swift microphone capture failed: {stderr_text.strip() or proc.returncode}")
            else:
                time.sleep(0.15)
                if proc.poll() is not None:
                    _, stderr_text = proc.communicate(timeout=5)
                    detail = stderr_text.strip() or f"exit status {proc.returncode}"
                    raise RecorderError(f"{backend.value} exited immediately before recording: {detail}")
                stop_wait()
                proc.send_signal(signal.SIGINT)
                try:
                    _, stderr_text = proc.communicate(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    _, stderr_text = proc.communicate(timeout=5)
                # rec exits 0 on SIGINT; ffmpeg exits 0 or 255 on SIGINT after finalizing WAV header.
                allowed_codes = {0} if backend is RecorderBackend.REC else {0, 255, -signal.SIGINT}
                if proc.returncode not in allowed_codes and not dst.is_file():
                    raise RecorderError(
                        f"{backend.value} failed (rc={proc.returncode}): {stderr_text.strip()}"
                    )
        except Exception:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
            raise

    try:
        meta = inspect_wav(dst)
    except AudioPreparationError as exc:
        raise RecorderError(f"recorded clip is invalid ({dst}): {exc}") from exc
    if not is_target_pcm16_wav(meta):
        raise RecorderError(
            f"recorded clip has unexpected format: {meta.sample_rate} Hz, {meta.channels} ch, "
            f"{meta.sample_width * 8}-bit"
        )
    return meta, backend


def _prompt_stop_recording(backend: RecorderBackend, dst: Path) -> None:
    print(f"[record:{backend.value}] Recording to {dst} ... Press Enter to stop.", file=sys.stderr, flush=True)
    input()


def gemini_endpoint_url(model: str) -> str:
    """Returns the Gemini REST generateContent URL for `model` (never containing an API key)."""
    normalized = model.strip()
    if normalized.startswith("models/"):
        normalized = normalized[len("models/") :]
    if not normalized or not _GEMINI_MODEL_RE.match(normalized):
        raise GeminiError(f"invalid Gemini model name: {model!r}")
    return f"{GEMINI_API_BASE}/{normalized}:generateContent"


def build_gemini_request_payload(
    wav_bytes: bytes,
    *,
    prompt: str = GEMINI_TRANSCRIPTION_PROMPT,
) -> dict[str, Any]:
    """Builds the Gemini REST `generateContent` JSON body with base64 inline `audio/wav`."""
    if not wav_bytes:
        raise GeminiError("cannot send empty WAV bytes to Gemini")
    if len(wav_bytes) > GEMINI_MAX_INLINE_BYTES:
        raise GeminiError(
            f"WAV payload is {len(wav_bytes)} bytes, exceeding the {GEMINI_MAX_INLINE_BYTES}-byte inline limit"
        )
    return {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"text": prompt},
                    {
                        "inline_data": {
                            "mime_type": "audio/wav",
                            "data": base64.b64encode(wav_bytes).decode("ascii"),
                        }
                    },
                ],
            }
        ],
        "generationConfig": {
            "temperature": 0.0,
        },
    }


def build_gemini_http_request(
    model: str,
    api_key: str,
    payload: Mapping[str, Any],
) -> urllib.request.Request:
    """Constructs the HTTPS POST request with `x-goog-api-key` header (never in the URL)."""
    if not api_key or not api_key.strip():
        raise GeminiError("Gemini API key is empty")
    url = gemini_endpoint_url(model)
    body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    return urllib.request.Request(
        url=url,
        data=body_bytes,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key.strip(),
        },
    )


def parse_gemini_response(data: Mapping[str, Any]) -> tuple[str, str | None, dict[str, Any] | None]:
    """Strictly extracts the transcript text from a Gemini `generateContent` JSON response."""
    if "error" in data:
        err = data["error"]
        msg = err.get("message", str(err)) if isinstance(err, Mapping) else str(err)
        raise GeminiError(f"Gemini API returned error payload: {msg}")

    prompt_feedback = data.get("promptFeedback")
    if isinstance(prompt_feedback, Mapping) and prompt_feedback.get("blockReason"):
        raise GeminiError(f"Gemini blocked the request: blockReason={prompt_feedback['blockReason']!r}")

    candidates = data.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise GeminiError("Gemini response contained no candidates")

    first = candidates[0]
    if not isinstance(first, Mapping):
        raise GeminiError("Gemini candidate[0] is not a JSON object")

    finish_reason = first.get("finishReason")
    if finish_reason != "STOP":
        raise GeminiError(f"Gemini finished abnormally with finishReason={finish_reason!r}")

    content = first.get("content")
    if not isinstance(content, Mapping):
        raise GeminiError("Gemini candidate[0] is missing 'content'")

    parts = content.get("parts")
    if not isinstance(parts, list):
        raise GeminiError("Gemini candidate[0].content is missing 'parts'")

    text_chunks: list[str] = []
    for part in parts:
        if isinstance(part, Mapping) and part.get("thought") is True:
            continue
        if not isinstance(part, Mapping) or not isinstance(part.get("text"), str):
            raise GeminiError("Gemini returned an invalid transcript part")
        text_chunks.append(part["text"])
    if not text_chunks:
        raise GeminiError("Gemini returned no transcript part")

    usage = data.get("usageMetadata")
    usage_dict = dict(usage) if isinstance(usage, Mapping) else None
    return "".join(text_chunks).strip(), finish_reason, usage_dict


def transcribe_with_gemini(
    wav_path: Path,
    *,
    model: str = DEFAULT_GEMINI_MODEL,
    api_key: str,
    prompt: str = GEMINI_TRANSCRIPTION_PROMPT,
    timeout_s: float = 120.0,
    urlopen: Callable[..., Any] = urllib.request.urlopen,
) -> GeminiResult:
    """Sends a WAV clip to Gemini REST `generateContent` and returns the verbatim transcript.

    Fails loudly on offline, TLS/MITM, HTTP, timeout, or malformed responses. Never leaks `api_key`.
    """
    wav_bytes = wav_path.read_bytes()
    payload = build_gemini_request_payload(wav_bytes, prompt=prompt)
    request = build_gemini_http_request(model, api_key, payload)

    started = time.perf_counter()
    try:
        with urlopen(request, timeout=timeout_s) as resp:
            raw_body = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        err_body = ""
        try:
            err_body = exc.read().decode("utf-8", errors="replace").strip()
        except Exception:
            err_body = ""
        detail = redact_secret(err_body[:400] if err_body else str(exc.reason), api_key)
        raise GeminiError(f"Gemini HTTP {exc.code} for model {model!r}: {detail}") from None
    except urllib.error.URLError as exc:
        reason = exc.reason
        if isinstance(reason, ssl.SSLError):
            detail = redact_secret(str(reason), api_key)
            raise GeminiError(
                f"Gemini TLS/certificate error (possible MITM proxy or system cert issue): {detail}"
            ) from None
        detail = redact_secret(str(reason), api_key)
        raise GeminiError(f"Gemini network error (offline or unreachable): {detail}") from None
    except ssl.SSLError as exc:
        detail = redact_secret(str(exc), api_key)
        raise GeminiError(
            f"Gemini TLS/certificate error (possible MITM proxy or system cert issue): {detail}"
        ) from None
    except (TimeoutError, OSError) as exc:
        detail = redact_secret(str(exc), api_key)
        raise GeminiError(f"Gemini request failed: {detail}") from None

    latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
    try:
        parsed = json.loads(raw_body)
    except json.JSONDecodeError as exc:
        snippet = redact_secret(raw_body[:200], api_key)
        raise GeminiError(f"Gemini returned invalid JSON ({exc}): {snippet!r}") from None
    if not isinstance(parsed, Mapping):
        raise GeminiError("Gemini response root is not a JSON object")

    try:
        text, finish_reason, usage = parse_gemini_response(parsed)
    except GeminiError as exc:
        raise GeminiError(redact_secret(str(exc), api_key)) from None

    return GeminiResult(
        model=model,
        text=text,
        latency_ms=latency_ms,
        finish_reason=finish_reason,
        usage_metadata=usage,
        model_version=parsed.get("modelVersion"),
        response_id=parsed.get("responseId"),
    )


def resolve_precision(model_dir: Path, backend: str, requested_precision: str | None) -> str:
    """Resolves encoder precision (`q8` or `q4`) and verifies CoreML bundle presence loudly."""
    is_coreml = backend.endswith("-coreml")
    if requested_precision is not None:
        prec = requested_precision.strip().lower()
        if prec not in ("q8", "q4"):
            raise EvalStreamError(f"unsupported precision {requested_precision!r}; expected 'q8' or 'q4'")
        if is_coreml:
            manifest = model_dir / f"coreml_{prec}" / "bundle_manifest.json"
            if not manifest.is_file():
                raise EvalStreamError(f"CoreML bundle manifest not found for {prec}: {manifest}")
        return prec

    if is_coreml:
        for cand in ("q8", "q4"):
            if (model_dir / f"coreml_{cand}" / "bundle_manifest.json").is_file():
                return cand
        raise EvalStreamError(f"no CoreML bundle (coreml_q8 or coreml_q4) found under {model_dir}")
    return "q8"


def resolve_modes(mode: str) -> tuple[str, ...]:
    """Maps CLI `--mode` to the ordered tuple of `eval-stream` row modes."""
    cleaned = mode.strip().lower()
    if cleaned == "both":
        return ("batch", "live")
    if cleaned in ("batch", "live"):
        return (cleaned,)
    raise EvalStreamError(f"unsupported --mode {mode!r}; expected 'both', 'batch', or 'live'")


def build_eval_stream_command(
    *,
    binary: Path,
    model_dir: Path,
    backend: str,
    precision: str,
    mode: str,
    wav_paths: Sequence[Path],
    lang: str | None = None,
    clean_mode: bool | None = None,
    vocab_path: Path | None = None,
) -> list[str]:
    """Builds the exact `eval-stream` invocation."""
    cmd = [
        str(binary),
        "--backend",
        backend,
        "--precision",
        precision,
        "--mode",
        mode,
        "--model",
        str(model_dir),
    ]
    if lang and lang.strip().lower() not in ("auto", "detect"):
        cmd.extend(["--lang", lang.strip()])
    if clean_mode is True:
        cmd.append("--clean")
    elif clean_mode is False:
        cmd.append("--verbatim")
    if vocab_path is not None:
        cmd.extend(["--vocab", str(vocab_path)])
    cmd.extend(str(p) for p in wav_paths)
    return cmd


def parse_eval_stream_rows(
    stdout: str,
    expected_wavs: Sequence[Path],
    expected_modes: Sequence[str],
) -> dict[str, dict[str, dict[str, Any]]]:
    """Parses JSONL output from `eval-stream` and verifies exact clip/mode coverage."""
    rows: list[dict[str, Any]] = []
    for lineno, line in enumerate(stdout.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise EvalStreamError(f"eval-stream emitted invalid JSON on line {lineno}: {exc}") from exc
        if not isinstance(obj, dict):
            raise EvalStreamError(f"eval-stream emitted non-object JSON on line {lineno}")
        rows.append(obj)

    by_wav: dict[str, dict[str, dict[str, Any]]] = {str(w): {} for w in expected_wavs}
    for row in rows:
        wav_key = str(row.get("wav", ""))
        mode_key = str(row.get("mode", ""))
        if wav_key not in by_wav:
            raise EvalStreamError(f"eval-stream returned unexpected wav {wav_key!r}")
        if mode_key not in expected_modes:
            raise EvalStreamError(f"eval-stream returned unexpected mode {mode_key!r} (expected {expected_modes})")
        if mode_key in by_wav[wav_key]:
            raise EvalStreamError(f"eval-stream returned duplicate ({wav_key!r}, {mode_key!r}) row")
        if not isinstance(row.get("text"), str):
            raise EvalStreamError(f"eval-stream missing transcript for {wav_key!r} ({mode_key})")
        by_wav[wav_key][mode_key] = row

    for wav_key, mode_map in by_wav.items():
        missing = [m for m in expected_modes if m not in mode_map]
        if missing:
            raise EvalStreamError(f"eval-stream missing mode(s) {missing} for {wav_key}")
    return by_wav


def run_eval_stream(
    *,
    binary: Path,
    model_dir: Path,
    backend: str,
    precision: str,
    mode: str,
    wav_paths: Sequence[Path],
    lang: str | None = None,
    clean_mode: bool | None = None,
    vocab_path: Path | None = None,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Executes `eval-stream` once over all clips and returns `{wav_path: {mode: row}}`."""
    if not binary.is_file():
        raise EvalStreamError(f"eval-stream binary not found: {binary}")
    if not model_dir.is_dir():
        raise EvalStreamError(f"model directory not found: {model_dir}")
    modes = resolve_modes(mode)
    cmd = build_eval_stream_command(
        binary=binary,
        model_dir=model_dir,
        backend=backend,
        precision=precision,
        mode=mode,
        wav_paths=wav_paths,
        lang=lang,
        clean_mode=clean_mode,
        vocab_path=vocab_path,
    )
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip() or f"exit status {proc.returncode}"
        raise EvalStreamError(f"eval-stream failed (rc={proc.returncode}): {detail}")
    return parse_eval_stream_rows(proc.stdout, wav_paths, modes)


def align_words(ref_words: Sequence[str], hyp_words: Sequence[str]) -> list[DiffOp]:
    """Optimal Levenshtein word alignment matching `asr_metrics.edit_ops` (min edits, fewest substitutions)."""
    n_ref, n_hyp = len(ref_words), len(hyp_words)
    # table[i][j] = (cost, subs, dels, ins)
    table: list[list[tuple[int, int, int, int]]] = [[(j, 0, 0, j) for j in range(n_hyp + 1)]]
    for i, rw in enumerate(ref_words, start=1):
        prev = table[-1]
        curr: list[tuple[int, int, int, int]] = [(i, 0, i, 0)]
        for j, hw in enumerate(hyp_words, start=1):
            c, s, d, ins = prev[j - 1]
            diag = (c, s, d, ins) if rw == hw else (c + 1, s + 1, d, ins)
            c, s, d, ins = prev[j]
            delete = (c + 1, s, d + 1, ins)
            c, s, d, ins = curr[j - 1]
            insert = (c + 1, s, d, ins + 1)
            curr.append(min(diag, delete, insert))
        table.append(curr)

    ops: list[DiffOp] = []
    i, j = n_ref, n_hyp
    while i > 0 or j > 0:
        c, s, d, ins = table[i][j]
        if i > 0 and j > 0:
            same = ref_words[i - 1] == hyp_words[j - 1]
            if table[i - 1][j - 1] == (c - (not same), s - (not same), d, ins):
                ops.append(DiffOp("eq" if same else "sub", ref_words[i - 1], hyp_words[j - 1]))
                i -= 1
                j -= 1
                continue
        if i > 0 and table[i - 1][j] == (c - 1, s, d - 1, ins):
            ops.append(DiffOp("del", ref_words[i - 1], None))
            i -= 1
        else:
            ops.append(DiffOp("ins", None, hyp_words[j - 1]))
            j -= 1
    ops.reverse()
    return ops


def format_word_diff(
    ref_words: Sequence[str],
    hyp_words: Sequence[str],
    *,
    context_words: int = 3,
) -> tuple[str, list[dict[str, str | None]]]:
    """Formats a concise inline word-level diff and structured mismatch list."""
    ops = align_words(ref_words, hyp_words)
    mismatches = [
        {"op": op.kind, "ref": op.ref_word, "hyp": op.hyp_word}
        for op in ops
        if op.kind != "eq"
    ]
    if not mismatches:
        return "(exact match)", []

    tokens: list[str] = []
    idx = 0
    total = len(ops)
    while idx < total:
        op = ops[idx]
        if op.kind == "eq":
            start = idx
            while idx < total and ops[idx].kind == "eq":
                idx += 1
            eq_words = [ops[k].ref_word or "" for k in range(start, idx)]
            at_start = start == 0
            at_end = idx == total
            if len(eq_words) > 2 * context_words + 1:
                if at_start:
                    tokens.append("...")
                    tokens.extend(eq_words[-context_words:])
                elif at_end:
                    tokens.extend(eq_words[:context_words])
                    tokens.append("...")
                else:
                    tokens.extend(eq_words[:context_words])
                    tokens.append("...")
                    tokens.extend(eq_words[-context_words:])
            else:
                tokens.extend(eq_words)
        elif op.kind == "sub":
            tokens.append(f"[-{op.ref_word}/+{op.hyp_word}]")
            idx += 1
        elif op.kind == "del":
            tokens.append(f"[-{op.ref_word}]")
            idx += 1
        elif op.kind == "ins":
            tokens.append(f"[+{op.hyp_word}]")
            idx += 1
        else:
            raise VoiceCrosscheckError(f"unknown diff op kind: {op.kind!r}")
    return " ".join(tokens), mismatches


def choose_score_language(ref_text: str, explicit_lang: str | None) -> str:
    """Resolves the scoring language for `asr_metrics.score_row` (never forcing English ITN on non-English)."""
    if explicit_lang is not None:
        cleaned = explicit_lang.strip().lower()
        if cleaned and "," not in cleaned and cleaned not in ("auto", "detect", "multi"):
            return cleaned
    return asr_metrics.detect_norm_language(ref_text)


def _finite_or_none(value: Any, digits: int = 2) -> float | None:
    if value is None:
        return None
    fval = float(value)
    if not math.isfinite(fval):
        raise EvalStreamError(f"non-finite numeric metric from eval-stream: {value!r}")
    return round(fval, digits)


def score_mode_row(
    *,
    wav_path: Path,
    ref_text: str,
    row: Mapping[str, Any],
    language: str,
) -> dict[str, Any]:
    """Scores one `eval-stream` mode row against `ref_text` via `asr_metrics.score_row`."""
    item = {
        "wav": str(wav_path),
        "ref": ref_text,
        "language": language,
        "category": "personal_voice",
    }
    try:
        scored = asr_metrics.score_row(item, dict(row), language=language)
    except (KeyError, TypeError, ValueError) as exc:
        raise EvalStreamError(f"Invalid eval-stream row: {exc}") from exc

    ref_words = asr_metrics.normalize_words(ref_text)
    hyp_words = asr_metrics.normalize_words(str(row.get("text", "")))
    diff_str, diff_ops = format_word_diff(ref_words, hyp_words)

    wall_ms = _finite_or_none(row.get("wall_ms"), 2)
    audio_s = _finite_or_none(row.get("audio_s"), 3)
    rtfx = round(audio_s * 1000.0 / wall_ms, 2) if (audio_s and wall_ms and wall_ms > 0.0) else None

    return {
        "mode": str(row.get("mode", "")),
        "text": str(row.get("text", "")),
        "language": language,
        "ref_words": int(scored["ref_words"]),
        "norm_ref_words": int(scored["norm_ref_words"]),
        "open_asr_ref_words": int(scored["open_asr_ref_words"]),
        "hyp_words": int(scored["hyp_words"]),
        "sub": int(scored["sub"]),
        "del": int(scored["del"]),
        "ins": int(scored["ins"]),
        "wer_pct": scored["wer_pct"],
        "norm_wer_pct": scored["norm_wer_pct"],
        "open_asr_wer_pct": scored["open_asr_wer_pct"],
        "cer_pct": scored["cer_pct"],
        "norm_cer_pct": scored["norm_cer_pct"],
        "leaked_fillers": int(scored["leaked_fillers"]),
        "audio_s": audio_s,
        "wall_ms": wall_ms,
        "total_ms": _finite_or_none(row.get("total_ms"), 2),
        "encoder_ms": _finite_or_none(row.get("encoder_ms"), 2),
        "decoder_ms": _finite_or_none(row.get("decoder_ms"), 2),
        "frontend_ms": _finite_or_none(row.get("frontend_ms"), 2),
        "duty_pct": _finite_or_none(row.get("duty_pct"), 2),
        "rtfx": rtfx,
        "last_word_lag_ms": _finite_or_none(row.get("last_word_lag_ms"), 1),
        "mean_commit_lag_ms": _finite_or_none(scored.get("mean_commit_lag_ms"), 1),
        "p90_commit_lag_ms": _finite_or_none(scored.get("p90_commit_lag_ms"), 1),
        "eval_count": int(row.get("eval_count", 0)),
        "word_diff": diff_str if diff_ops or ref_text == row["text"] else "(lexical match only)",
        "question_f1_pct": scored["question_f1_pct"],
        "aligned_punct_f1_pct": scored["aligned_punct_f1_pct"],
        "diff_ops": diff_ops,
    }


def _fmt_opt(value: float | None, suffix: str = "", digits: int = 1) -> str:
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}{suffix}"


def render_markdown_report(report: Mapping[str, Any]) -> str:
    """Renders a concise Markdown summary report for saved runs and stdout preview."""
    meta = report["metadata"]
    lines = [
        f"# Personal Voice Cross-Check ({meta['timestamp']})",
        "",
        f"- **Backend:** `{meta['backend']}` (`{meta['precision']}`)",
        f"- **Modes:** `{', '.join(meta['modes'])}`",
        f"- **Reference source:** `{meta['reference_source']}`"
        + (f" (`{meta['gemini_model']}`, unverified; agreement only)" if meta.get("gemini_model") else ""),
        f"- **Clips:** {len(report['clips'])}",
        "",
        "| Clip | Mode | Lang | N raw/norm/open | Raw WER | Norm WER | OpenASR WER | Wall | Total | Last-Word Lag |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for clip in report["clips"]:
        name = Path(clip["source_path"]).name
        for mode_name, m in clip["modes"].items():
            lines.append(
                f"| `{name}` | `{mode_name}` | `{m['language']}` | "
                f"{m['ref_words']}/{m.get('norm_ref_words', '?')}/{m.get('open_asr_ref_words', '?')} | "
                f"{asr_metrics.format_pct(m['wer_pct'])} | {asr_metrics.format_pct(m['norm_wer_pct'])} | "
                f"{asr_metrics.format_pct(m['open_asr_wer_pct'])} | {_fmt_opt(m['wall_ms'], ' ms', 1)} | "
                f"{_fmt_opt(m['total_ms'], ' ms', 1)} | {_fmt_opt(m['last_word_lag_ms'], ' ms', 1)} |"
            )

    for clip in report["clips"]:
        name = Path(clip["source_path"]).name
        lines.extend(
            [
                "",
                f"## `{name}` ({clip['duration_s']:.2f}s, {clip['sample_rate']} Hz mono)",
                "",
                f"- **Reference ({meta['reference_source']}):** {clip['reference_text'] or '*(empty)*'}",
            ]
        )
        if clip.get("gemini_latency_ms") is not None:
            lines.append(f"- **Gemini latency:** {clip['gemini_latency_ms']:.1f} ms")
        for mode_name, m in clip["modes"].items():
            lines.append(f"- **{mode_name}:** {m['text'] or '*(empty)*'}")
            lines.append(
                f"  - WER (N={m['ref_words']}): raw={asr_metrics.format_pct(m['wer_pct'])} "
                f"(S={m['sub']}, D={m['del']}, I={m['ins']}), "
                f"norm (N={m.get('norm_ref_words', '?')})={asr_metrics.format_pct(m['norm_wer_pct'])}, "
                f"open_asr (N={m.get('open_asr_ref_words', '?')})={asr_metrics.format_pct(m['open_asr_wer_pct'])}, "
                f"question F1={asr_metrics.format_pct(m.get('question_f1_pct'))}"
            )
            lines.append(f"  - Diff vs ref: `{m['word_diff']}`")
        if clip.get("batch_vs_live_diff"):
            lines.append(f"- **Live vs Batch diff:** `{clip['batch_vs_live_diff']}`")
    lines.append("")
    return "\n".join(lines)


def save_run_report(
    report: Mapping[str, Any],
    runs_root: Path,
    *,
    timestamp: str | None = None,
    secret_guard: str | None = None,
) -> tuple[Path, Path, Path]:
    """Saves `report.json` and `report.md` under `runs_root/YYYY-MM-DD_HHMMSS/`."""
    stamp = timestamp or dt.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    run_dir = runs_root / stamp
    suffix = 1
    while run_dir.exists():
        run_dir = runs_root / f"{stamp}_{suffix:02d}"
        suffix += 1
    run_dir.mkdir(parents=True, exist_ok=False)

    json_text = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    md_text = render_markdown_report(report)
    if secret_guard:
        json_text = redact_secret(json_text, secret_guard)
        md_text = redact_secret(md_text, secret_guard)

    json_path = run_dir / "report.json"
    md_path = run_dir / "report.md"
    json_path.write_text(json_text, encoding="utf-8")
    md_path.write_text(md_text, encoding="utf-8")
    return run_dir, json_path, md_path


def _resolve_offline_reference(args: argparse.Namespace, clip_count: int) -> str:
    if args.ref_text is not None and args.ref_file is not None:
        raise VoiceCrosscheckError("pass only one of --ref-text or --ref-file")
    if args.ref_file is not None:
        ref_path = Path(args.ref_file).expanduser()
        if not ref_path.is_file():
            raise VoiceCrosscheckError(f"--ref-file does not exist: {ref_path}")
        ref_text = ref_path.read_text(encoding="utf-8").strip()
    elif args.ref_text is not None:
        ref_text = args.ref_text.strip()
    else:
        raise VoiceCrosscheckError("--no-gemini requires --ref-text or --ref-file")
    if clip_count > 1:
        raise VoiceCrosscheckError(
            "--ref-text / --ref-file applies to a single clip; pass one clip or use Gemini for batch directories"
        )
    return ref_text


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Record personal voice on macOS (or pass WAV/M4A/CAF/MP3 clips) and cross-check ane-dictate "
            "(Cohere 2.0 batch + live) against Gemini multimodal ground-truth transcription."
        )
    )
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--wav",
        nargs="+",
        type=Path,
        help="Input audio file(s) or directory (.wav, .m4a, .caf, .mp3, .aac, .aiff, .flac).",
    )
    input_group.add_argument(
        "--record",
        action="store_true",
        help="Record a fresh clip from the macOS microphone (press Enter to stop).",
    )

    parser.add_argument(
        "--recorder",
        default="auto",
        choices=("auto", "rec", "ffmpeg", "swift"),
        help="Microphone recorder backend for --record (default: auto).",
    )
    parser.add_argument(
        "--eval-stream",
        type=Path,
        default=DEFAULT_EVAL_STREAM,
        help=f"Path to eval-stream binary (default: {DEFAULT_EVAL_STREAM}).",
    )
    parser.add_argument(
        "--backend",
        default=DEFAULT_BACKEND,
        help=f"eval-stream backend (default: {DEFAULT_BACKEND}).",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=DEFAULT_MODEL_DIR,
        help=f"Path to model directory (default: {DEFAULT_MODEL_DIR}).",
    )
    parser.add_argument(
        "--precision",
        default=None,
        choices=("q8", "q4"),
        help="Encoder precision (default: auto-detect q8 then q4 for CoreML).",
    )
    parser.add_argument(
        "--mode",
        default="both",
        choices=("both", "batch", "live"),
        help="eval-stream mode (default: both).",
    )
    parser.add_argument(
        "--lang",
        default="auto",
        help="Language mask passed to eval-stream and scoring (default: auto for multilingual/code-switching).",
    )
    clean_group = parser.add_mutually_exclusive_group()
    clean_group.add_argument("--clean", action="store_true", help="Pass --clean to eval-stream.")
    clean_group.add_argument("--verbatim", action="store_true", help="Pass --verbatim to eval-stream.")
    parser.add_argument("--vocab", type=Path, default=None, help="Optional custom vocabulary file for eval-stream.")

    parser.add_argument(
        "--gemini-model",
        default=DEFAULT_GEMINI_MODEL,
        help=(
            f"Gemini model ID for ground-truth transcription (default: {DEFAULT_GEMINI_MODEL}; "
            "other verified audio models: gemini-4-neon, gemini-3.8-flash, gemini-3.5-transcribe)."
        ),
    )
    parser.add_argument(
        "--gemini-timeout",
        type=float,
        default=120.0,
        help="Timeout in seconds per Gemini API request (default: 120).",
    )
    parser.add_argument(
        "--no-gemini",
        action="store_true",
        help="Offline mode: skip Gemini API and score against --ref-text or --ref-file.",
    )
    parser.add_argument(
        "--ref-text",
        default=None,
        help="Explicit ground-truth reference transcript for offline mode (--no-gemini).",
    )
    parser.add_argument(
        "--ref-file",
        type=Path,
        default=None,
        help="Path to a UTF-8 text file containing the ground-truth transcript for offline mode.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Base directory for personal clips and run reports (default: {DEFAULT_OUTPUT_DIR}).",
    )
    return parser


def run_crosscheck(args: argparse.Namespace) -> dict[str, Any]:
    """Orchestrates capture/preparation, eval-stream, Gemini/offline reference, scoring, and saving."""
    timestamp = dt.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    output_dir = Path(args.output_dir).expanduser()
    clips_dir = output_dir / "clips"
    runs_dir = output_dir / "runs"

    use_gemini = not args.no_gemini and args.ref_text is None and args.ref_file is None
    if args.no_gemini:
        use_gemini = False

    api_key: str | None = None
    if use_gemini:
        api_key = read_gemini_api_key()

    recorded_backend: str | None = None
    if args.record:
        clip_dst = clips_dir / f"{timestamp}.wav"
        _, used_backend = record_voice_clip(clip_dst, preferred_backend=args.recorder)
        recorded_backend = used_backend.value
        raw_paths = [clip_dst]
    else:
        raw_paths = collect_input_audio_paths(args.wav)

    offline_ref: str | None = None
    if not use_gemini:
        offline_ref = _resolve_offline_reference(args, len(raw_paths))

    model_dir = Path(args.model_dir).expanduser()
    precision = resolve_precision(model_dir, args.backend, args.precision)
    modes = resolve_modes(args.mode)
    clean_mode: bool | None = True if args.clean else (False if args.verbatim else None)

    with tempfile.TemporaryDirectory(prefix="voice_crosscheck_wav_") as tmp_dir:
        prepared = prepare_audio_clips(raw_paths, Path(tmp_dir))
        for i, clip in enumerate(prepared):
            if not clip.converted:
                snapshot = Path(tmp_dir) / f"{i:03d}.wav"
                shutil.copyfile(clip.wav_path, snapshot)
                prepared[i] = PreparedClip(clip.source_path, snapshot, False, inspect_wav(snapshot))
        eval_rows = run_eval_stream(
            binary=Path(args.eval_stream).expanduser(),
            model_dir=model_dir,
            backend=args.backend,
            precision=precision,
            mode=args.mode,
            wav_paths=[c.wav_path for c in prepared],
            lang=args.lang,
            clean_mode=clean_mode,
            vocab_path=Path(args.vocab).expanduser() if args.vocab else None,
        )

        clip_reports: list[dict[str, Any]] = []
        for clip in prepared:
            gemini_res: GeminiResult | None = None
            if use_gemini:
                assert api_key is not None
                gemini_res = transcribe_with_gemini(
                    clip.wav_path,
                    model=args.gemini_model,
                    api_key=api_key,
                    timeout_s=args.gemini_timeout,
                )
                ref_text = gemini_res.text
            else:
                assert offline_ref is not None
                ref_text = offline_ref

            score_lang = choose_score_language(ref_text, args.lang)
            mode_rows = eval_rows[str(clip.wav_path)]
            scored_modes = {
                mode_name: score_mode_row(
                    wav_path=clip.wav_path,
                    ref_text=ref_text,
                    row=mode_rows[mode_name],
                    language=score_lang,
                )
                for mode_name in modes
            }

            batch_vs_live_diff: str | None = None
            if "batch" in scored_modes and "live" in scored_modes:
                b_words = asr_metrics.normalize_words(scored_modes["batch"]["text"])
                l_words = asr_metrics.normalize_words(scored_modes["live"]["text"])
                batch_vs_live_diff, _ = format_word_diff(b_words, l_words)

            with clip.wav_path.open("rb") as audio:
                digest = hashlib.file_digest(audio, "sha256").hexdigest()
            clip_reports.append(
                {
                    "source_path": str(clip.source_path),
                    "wav_sha256": digest,
                    "gemini_model_version": gemini_res.model_version if gemini_res else None,
                    "gemini_response_id": gemini_res.response_id if gemini_res else None,
                    "converted_for_eval": clip.converted,
                    "sample_rate": clip.metadata.sample_rate,
                    "channels": clip.metadata.channels,
                    "sample_width": clip.metadata.sample_width,
                    "duration_s": round(clip.metadata.duration_s, 3),
                    "reference_text": ref_text,
                    "score_language": score_lang,
                    "gemini_latency_ms": gemini_res.latency_ms if gemini_res else None,
                    "gemini_finish_reason": gemini_res.finish_reason if gemini_res else None,
                    "gemini_usage": gemini_res.usage_metadata if gemini_res else None,
                    "modes": scored_modes,
                    "batch_vs_live_diff": batch_vs_live_diff,
                }
            )

    report: dict[str, Any] = {
        "metadata": {
            "timestamp": timestamp,
            "backend": args.backend,
            "precision": precision,
            "modes": list(modes),
            "lang_arg": args.lang,
            "clean_mode": clean_mode,
            "recorder_backend": recorded_backend,
            "reference_source": "gemini" if use_gemini else "offline_ref",
            "gemini_model": args.gemini_model if use_gemini else None,
        },
        "clips": clip_reports,
    }
    run_dir, json_path, md_path = save_run_report(
        report,
        runs_dir,
        timestamp=timestamp,
        secret_guard=api_key,
    )
    report["saved_paths"] = {
        "run_dir": str(run_dir),
        "json": str(json_path),
        "markdown": str(md_path),
    }
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        report = run_crosscheck(args)
    except VoiceCrosscheckError as exc:
        print(f"voice_crosscheck error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nvoice_crosscheck interrupted.", file=sys.stderr)
        return 130

    print(render_markdown_report(report))
    saved = report["saved_paths"]
    print(f"Saved JSON:     {saved['json']}")
    print(f"Saved Markdown: {saved['markdown']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
