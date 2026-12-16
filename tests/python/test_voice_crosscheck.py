"""Tests for scripts/voice_crosscheck.py (personal voice capture & Gemini ground-truth cross-check)."""

from __future__ import annotations

import base64
import io
import json
import math
import os
import shutil
import ssl
import struct
import subprocess
import sys
import urllib.error
import urllib.parse
import wave
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import voice_crosscheck as vc  # noqa: E402

from ane_weights import asr_metrics  # noqa: E402

SAMPLE_WAV = REPO_ROOT / "tests" / "fixtures" / "sample_en.wav"
SAMPLE_REF = "Mister Quilter is the apostle of the middle classes and we are glad to welcome his gospel."
DEFAULT_MODEL_DIR = Path.home() / "Library" / "Application Support" / "ane-dictate" / "cohere"


def _write_pcm_wav(path: Path, *, sample_rate: int = 16000, channels: int = 1, duration_s: float = 0.25) -> None:
    n_frames = int(round(sample_rate * duration_s))
    frames = struct.pack(f"<{n_frames * channels}h", *([0] * (n_frames * channels)))
    with wave.open(str(path), "wb") as writer:
        writer.setnchannels(channels)
        writer.setsampwidth(2)
        writer.setframerate(sample_rate)
        writer.writeframes(frames)


def test_gitignore_excludes_personal_voice_directory() -> None:
    gitignore = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert "data/personal_voice/" in [line.strip() for line in gitignore]


def test_gemini_payload_and_request_headers_never_embed_key_in_url() -> None:
    wav_bytes = b"RIFF\x24\x00\x00\x00WAVEfmt "
    payload = vc.build_gemini_request_payload(wav_bytes)
    parts = payload["contents"][0]["parts"]
    assert parts[0]["text"] == vc.GEMINI_TRANSCRIPTION_PROMPT
    assert parts[1]["inline_data"]["mime_type"] == "audio/wav"
    assert base64.b64decode(parts[1]["inline_data"]["data"]) == wav_bytes
    assert payload["generationConfig"]["temperature"] == 0.0

    fake_secret = "TEST-FAKE-GEMINI-KEY-987654321"
    req = vc.build_gemini_http_request("models/gemini-4-hydrogen", fake_secret, payload)
    assert req.full_url == "https://generativelanguage.googleapis.com/v1beta/models/gemini-4-hydrogen:generateContent"
    assert fake_secret not in req.full_url
    assert req.data is not None and fake_secret.encode("utf-8") not in req.data
    assert req.get_header("X-goog-api-key") == fake_secret
    assert req.get_header("Content-type") == "application/json"

    with pytest.raises(vc.GeminiError, match="empty WAV"):
        vc.build_gemini_request_payload(b"")
    with pytest.raises(vc.GeminiError, match="invalid Gemini model"):
        vc.gemini_endpoint_url("gemini-4-hydrogen?key=leak")
    with pytest.raises(vc.GeminiError, match="inline limit"):
        vc.build_gemini_request_payload(b"x" * (vc.GEMINI_MAX_INLINE_BYTES + 1))


def test_api_key_never_leaked_in_http_tls_network_errors_or_saved_reports(tmp_path: Path) -> None:
    wav_path = tmp_path / "clip.wav"
    _write_pcm_wav(wav_path)
    secret = "TEST-SUPER+SECRET/KEY=42"
    encoded_secret = urllib.parse.quote(secret, safe="")

    with pytest.raises(vc.GeminiError, match="GEMINI_API_KEY"):
        vc.read_gemini_api_key(env={})
    assert vc.read_gemini_api_key(env={"GEMINI_API_KEY": f"  {secret}  "}) == secret
    assert vc.read_gemini_api_key(env={"GEMINI_AI_ULTRA_API_KEY": f"  {secret}  "}) == secret
    assert vc.read_gemini_api_key(env={"GEMINI_API_KEY": "primary", "GEMINI_AI_ULTRA_API_KEY": "ultra"}) == "primary"

    # 1. HTTP error echoing both raw and URL-encoded API key in response body
    def _http_err_urlopen(_req: Any, timeout: float = 120.0) -> Any:
        body = f'{{"error": {{"message": "API key {secret} ({encoded_secret}) rejected"}}}}'.encode()
        raise urllib.error.HTTPError(
            url="https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:generateContent",
            code=403,
            msg="Forbidden",
            hdrs=None,  # type: ignore[arg-type]
            fp=io.BytesIO(body),
        )

    with pytest.raises(vc.GeminiError) as http_exc:
        vc.transcribe_with_gemini(wav_path, api_key=secret, urlopen=_http_err_urlopen)
    http_msg = str(http_exc.value)
    assert "HTTP 403" in http_msg
    assert "[REDACTED]" in http_msg
    assert secret not in http_msg
    assert encoded_secret not in http_msg

    # 2. TLS / MITM proxy certificate error
    def _tls_err_urlopen(_req: Any, timeout: float = 120.0) -> Any:
        raise urllib.error.URLError(ssl.SSLError(f"CERTIFICATE_VERIFY_FAILED key={secret}"))

    with pytest.raises(vc.GeminiError) as tls_exc:
        vc.transcribe_with_gemini(wav_path, api_key=secret, urlopen=_tls_err_urlopen)
    tls_msg = str(tls_exc.value)
    assert "TLS/certificate" in tls_msg and "MITM" in tls_msg
    assert secret not in tls_msg

    # 3. Offline / DNS network error
    def _offline_urlopen(_req: Any, timeout: float = 120.0) -> Any:
        raise urllib.error.URLError(OSError(f"nodename nor servname provided ({secret})"))

    with pytest.raises(vc.GeminiError) as net_exc:
        vc.transcribe_with_gemini(wav_path, api_key=secret, urlopen=_offline_urlopen)
    net_msg = str(net_exc.value)
    assert "network error" in net_msg
    assert secret not in net_msg

    # 4. Saved JSON + Markdown report redacts secret if ever present
    fake_report = {
        "metadata": {
            "timestamp": "2026-12-11_235959",
            "backend": "cohere-coreml",
            "precision": "q4",
            "modes": ["batch"],
            "reference_source": "gemini",
            "gemini_model": "gemini-2.5-pro",
        },
        "clips": [
            {
                "source_path": str(wav_path),
                "duration_s": 0.25,
                "sample_rate": 16000,
                "reference_text": f"echoed {secret}",
                "gemini_latency_ms": 123.4,
                "modes": {
                    "batch": {
                        "language": "en",
                        "ref_words": 2,
                        "wer_pct": 0.0,
                        "norm_wer_pct": 0.0,
                        "open_asr_wer_pct": 0.0,
                        "sub": 0,
                        "del": 0,
                        "ins": 0,
                        "wall_ms": 40.0,
                        "total_ms": 38.0,
                        "last_word_lag_ms": None,
                        "text": "hello world",
                        "word_diff": "(exact match)",
                    }
                },
            }
        ],
    }
    _, json_path, md_path = vc.save_run_report(
        fake_report, tmp_path / "runs", timestamp="2026-12-11_235959", secret_guard=secret
    )
    assert secret not in json_path.read_text(encoding="utf-8")
    assert secret not in md_path.read_text(encoding="utf-8")


def test_gemini_response_parsing_strict_and_fails_loudly() -> None:
    ok_body = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {"thought": True, "text": "Internal reasoning should not appear in transcript."},
                        {"text": "Hallo, let's test "},
                        {"text": "code-switching!"},
                    ]
                },
                "finishReason": "STOP",
            }
        ],
        "usageMetadata": {"promptTokenCount": 120, "candidatesTokenCount": 9},
    }
    text, reason, usage = vc.parse_gemini_response(ok_body)
    assert text == "Hallo, let's test code-switching!"
    assert vc.DEFAULT_GEMINI_MODEL == "gemini-4-hydrogen"
    assert reason == "STOP"
    assert usage == {"promptTokenCount": 120, "candidatesTokenCount": 9}

    with pytest.raises(vc.GeminiError, match="blockReason"):
        vc.parse_gemini_response({"promptFeedback": {"blockReason": "SAFETY"}})
    with pytest.raises(vc.GeminiError, match="no candidates"):
        vc.parse_gemini_response({"candidates": []})
    with pytest.raises(vc.GeminiError, match="finishReason"):
        vc.parse_gemini_response({"candidates": [{"finishReason": "SAFETY", "content": {"parts": []}}]})
    with pytest.raises(vc.GeminiError, match="error payload"):
        vc.parse_gemini_response({"error": {"message": "quota exceeded"}})


def test_wav_validation_and_afconvert_m4a_caf_stereo(tmp_path: Path) -> None:
    # Valid 16 kHz mono PCM16 WAV passes through untouched
    assert SAMPLE_WAV.is_file()
    meta = vc.inspect_wav(SAMPLE_WAV)
    assert vc.is_target_pcm16_wav(meta)
    assert meta.duration_s > 5.0

    # Corrupt and zero-frame WAVs fail loudly
    corrupt = tmp_path / "corrupt.wav"
    corrupt.write_bytes(b"not a wav file")
    with pytest.raises(vc.AudioPreparationError, match="cannot read WAV"):
        vc.inspect_wav(corrupt)

    empty_wav = tmp_path / "empty.wav"
    _write_pcm_wav(empty_wav, duration_s=0.0)
    with pytest.raises(vc.AudioPreparationError, match="0 audio frames"):
        vc.inspect_wav(empty_wav)

    # Unsupported extension & empty dir fail loudly
    bad_ext = tmp_path / "notes.txt"
    bad_ext.write_text("hi", encoding="utf-8")
    with pytest.raises(vc.AudioPreparationError, match="unsupported audio format"):
        vc.collect_input_audio_paths([bad_ext])

    empty_dir = tmp_path / "empty_dir"
    empty_dir.mkdir()
    with pytest.raises(vc.AudioPreparationError, match="no supported audio files"):
        vc.collect_input_audio_paths([empty_dir])

    # Real macOS afconvert: 44.1 kHz stereo WAV, .m4a (AAC), and .caf -> 16 kHz mono PCM16 WAV
    if shutil.which("afconvert") is None:
        pytest.skip("macOS afconvert not available on this host")

    stereo_wav = tmp_path / "stereo_44k.wav"
    _write_pcm_wav(stereo_wav, sample_rate=44100, channels=2, duration_s=0.5)

    m4a_path = tmp_path / "iphone_memo.m4a"
    caf_path = tmp_path / "voice_note.caf"
    r1 = subprocess.run(["afconvert", "-f", "m4af", "-d", "aac", str(SAMPLE_WAV), str(m4a_path)], check=False)
    r2 = subprocess.run(["afconvert", "-f", "caff", "-d", "LEI16@16000", str(SAMPLE_WAV), str(caf_path)], check=False)
    assert r1.returncode == 0 and m4a_path.is_file()
    assert r2.returncode == 0 and caf_path.is_file()

    work_dir = tmp_path / "converted"
    clips = vc.prepare_audio_clips([SAMPLE_WAV, stereo_wav, m4a_path, caf_path], work_dir)
    assert len(clips) == 4
    assert clips[0].converted is False and clips[0].wav_path == SAMPLE_WAV.resolve()
    for clip in clips[1:]:
        assert clip.converted is True
        assert vc.is_target_pcm16_wav(clip.metadata)
        assert clip.metadata.duration_s > 0.4


def test_recorder_backend_detection_commands_and_swift_typecheck(tmp_path: Path) -> None:
    def fake_which_all(name: str) -> str | None:
        return f"/usr/bin/{name}" if name in {"rec", "ffmpeg", "swift"} else None

    def fake_which_swift_only(name: str) -> str | None:
        return "/usr/bin/swift" if name == "swift" else None

    def fake_which_none(_name: str) -> str | None:
        return None

    assert vc.detect_recorder_backend("auto", which=fake_which_all)[0] is vc.RecorderBackend.REC
    assert vc.detect_recorder_backend("auto", which=fake_which_swift_only)[0] is vc.RecorderBackend.SWIFT
    assert vc.detect_recorder_backend("ffmpeg", which=fake_which_all)[0] is vc.RecorderBackend.FFMPEG
    with pytest.raises(vc.RecorderError, match="no macOS audio recorder"):
        vc.detect_recorder_backend("auto", which=fake_which_none)

    dst = tmp_path / "rec.wav"
    rec_cmd = vc.build_recorder_command(vc.RecorderBackend.REC, "/opt/homebrew/bin/rec", dst)
    assert "-r" in rec_cmd and "16000" in rec_cmd and str(dst) == rec_cmd[-1]
    ff_cmd = vc.build_recorder_command(vc.RecorderBackend.FFMPEG, "/opt/homebrew/bin/ffmpeg", dst)
    assert "avfoundation" in ff_cmd and ":default" in ff_cmd and str(dst) == ff_cmd[-1]
    sw_cmd = vc.build_recorder_command(
        vc.RecorderBackend.SWIFT, "/usr/bin/swift", dst, swift_script_path=tmp_path / "rec.swift"
    )
    assert sw_cmd == ["/usr/bin/swift", str(tmp_path / "rec.swift"), str(dst)]

    swiftc = shutil.which("swiftc")
    if swiftc:
        swift_file = tmp_path / "record_mic.swift"
        swift_file.write_text(vc.SWIFT_RECORDER_SOURCE, encoding="utf-8")
        proc = subprocess.run([swiftc, "-typecheck", str(swift_file)], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"embedded Swift recorder failed typecheck:\n{proc.stderr}"


def test_word_diff_alignment_matches_asr_metrics_and_scoring() -> None:
    cases = [
        ("hello world", "hello world"),
        ("one two three four five six seven eight nine ten", "one two X four five six seven eight nine Y"),
        ("wir treffen uns morgen um acht uhr", "wir treffen morgen um acht uhr genau"),
        ("", "extra words"),
        ("deleted words", ""),
    ]
    for ref, hyp in cases:
        rw, hw = asr_metrics.normalize_words(ref), asr_metrics.normalize_words(hyp)
        ops = vc.align_words(rw, hw)
        subs = sum(op.kind == "sub" for op in ops)
        dels = sum(op.kind == "del" for op in ops)
        ins = sum(op.kind == "ins" for op in ops)
        assert (subs, dels, ins) == asr_metrics.edit_ops(rw, hw)

    exact_str, exact_ops = vc.format_word_diff(["a", "b"], ["a", "b"])
    assert exact_str == "(exact match)" and exact_ops == []

    diff_str, diff_ops = vc.format_word_diff(
        ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven"],
        ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "TENX", "eleven", "twelve"],
        context_words=2,
    )
    assert "..." in diff_str
    assert "[-ten/+TENX]" in diff_str
    assert "[+twelve]" in diff_str
    assert diff_ops == [{"op": "sub", "ref": "ten", "hyp": "TENX"}, {"op": "ins", "ref": None, "hyp": "twelve"}]

    # Non-English auto-detection never forces German through English ITN
    assert vc.choose_score_language("Wir treffen uns für das Meeting", "auto") == "de"
    assert vc.choose_score_language("Hello world today", "auto") == "en"
    assert vc.choose_score_language("Hello world today", "fr") == "fr"

    row = {
        "wav": "/tmp/sample.wav",
        "mode": "live",
        "audio_s": 5.855,
        "eval_count": 12,
        "frontend_ms": 2.1,
        "encoder_ms": 110.5,
        "decoder_ms": 45.2,
        "total_ms": 157.8,
        "wall_ms": 180.0,
        "duty_pct": 1.89,
        "mean_commit_lag_ms": 210.0,
        "p90_commit_lag_ms": 340.0,
        "last_word_lag_ms": 175.5,
        "word_confs": [0.99] * 17,
        "word_lags_ms": [200.0] * 16 + [175.5],
        "text": "Mister Quilter is the apostle of the middle classes and we are glad to welcome his gospels.",
    }
    scored = vc.score_mode_row(wav_path=Path("/tmp/sample.wav"), ref_text=SAMPLE_REF, row=row, language="en")
    assert scored["ref_words"] == 17
    assert scored["sub"] == 1 and scored["del"] == 0 and scored["ins"] == 0
    assert math.isclose(scored["wer_pct"], round(100.0 / 17.0, 2))
    assert scored["last_word_lag_ms"] == 175.5
    assert "[-gospel/+gospels]" in scored["word_diff"]

    # Non-finite metric fails loudly
    bad_row = dict(row, last_word_lag_ms=float("nan"))
    with pytest.raises(vc.EvalStreamError, match="non-finite"):
        vc.score_mode_row(wav_path=Path("/tmp/sample.wav"), ref_text=SAMPLE_REF, row=bad_row, language="en")


def test_parse_eval_stream_rows_strict_validation() -> None:
    wav = Path("/tmp/a.wav")
    good = "\n".join(
        [
            json.dumps({"wav": str(wav), "mode": "batch", "text": "hi"}),
            json.dumps({"wav": str(wav), "mode": "live", "text": "hi"}),
        ]
    )
    parsed = vc.parse_eval_stream_rows(good, [wav], ("batch", "live"))
    assert set(parsed[str(wav)]) == {"batch", "live"}

    with pytest.raises(vc.EvalStreamError, match="missing mode"):
        vc.parse_eval_stream_rows(
            json.dumps({"wav": str(wav), "mode": "batch", "text": "hi"}), [wav], ("batch", "live")
        )

    with pytest.raises(vc.EvalStreamError, match="invalid JSON"):
        vc.parse_eval_stream_rows("{not json", [wav], ("batch",))


def _find_eval_stream_binary() -> Path | None:
    env_bin = os.environ.get("ANE_DICTATE_EVAL_STREAM")
    if env_bin:
        return Path(env_bin)
    local_bin = REPO_ROOT / "build" / "eval-stream"
    if local_bin.is_file():
        return local_bin
    # Inside a git worktree, check the main worktree's build/eval-stream if present.
    proc = subprocess.run(
        ["git", "rev-parse", "--git-common-dir"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0:
        common_git = Path(proc.stdout.strip())
        if not common_git.is_absolute():
            common_git = (REPO_ROOT / common_git).resolve()
        main_bin = common_git.parent / "build" / "eval-stream"
        if main_bin.is_file():
            return main_bin
    return None


def test_offline_end_to_end_cli_on_sample_en_wav(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    binary = _find_eval_stream_binary()
    if binary is None or not binary.is_file():
        pytest.skip("compiled eval-stream binary absent (bare CI)")
    model_dir = Path(os.environ.get("ANE_DICTATE_COHERE_MODEL", str(DEFAULT_MODEL_DIR)))
    if not model_dir.is_dir():
        pytest.skip(f"Cohere model directory absent at {model_dir} (bare CI)")
    if not (model_dir / "coreml_q4" / "bundle_manifest.json").is_file():
        pytest.skip(f"Cohere CoreML Q4 bundle absent under {model_dir} (bare CI)")

    rc = vc.main(
        [
            "--wav",
            str(SAMPLE_WAV),
            "--no-gemini",
            "--ref-text",
            SAMPLE_REF,
            "--eval-stream",
            str(binary),
            "--model-dir",
            str(model_dir),
            "--output-dir",
            str(tmp_path),
        ]
    )
    out = capsys.readouterr().out
    assert rc == 0
    assert "Personal Voice Cross-Check" in out
    assert "`batch`" in out and "`live`" in out

    run_dirs = list((tmp_path / "runs").iterdir())
    assert len(run_dirs) == 1
    json_path = run_dirs[0] / "report.json"
    md_path = run_dirs[0] / "report.md"
    assert json_path.is_file() and md_path.is_file()

    report = json.loads(json_path.read_text(encoding="utf-8"))
    assert report["metadata"]["reference_source"] == "offline_ref"
    assert report["metadata"]["backend"] == "cohere-coreml"
    assert len(report["clips"]) == 1
    clip = report["clips"][0]
    assert clip["reference_text"] == SAMPLE_REF
    for mode_name in ("batch", "live"):
        m = clip["modes"][mode_name]
        assert m["ref_words"] == 17
        assert m["open_asr_wer_pct"] is not None and m["open_asr_wer_pct"] <= 10.0
        assert m["wall_ms"] is not None and m["wall_ms"] > 0.0
    assert clip["modes"]["live"]["last_word_lag_ms"] is not None
    assert math.isfinite(clip["modes"]["live"]["last_word_lag_ms"])


@pytest.mark.parametrize('parts', [[], [{'thought': True, 'text': 'draft'}], [{'text': 7}]])
def test_incomplete_gemini_output_is_not_silence(parts: list) -> None:
    candidate = {'finishReason': 'STOP', 'content': {'parts': parts}}
    with pytest.raises(vc.GeminiError):
        vc.parse_gemini_response({'candidates': [candidate]})
    candidate['content'] = {'parts': [{'text': ''}]}
    assert vc.parse_gemini_response({'candidates': [candidate]})[0] == ''
    del candidate['finishReason']
    with pytest.raises(vc.GeminiError):
        vc.parse_gemini_response({'candidates': [candidate]})


def test_voice_score_language_is_not_a_decoder_mask_or_english_by_default() -> None:
    assert vc.choose_score_language('Wir treffen uns um 5', 'en-US,de') == 'de'
    assert vc.choose_score_language('Hello world today', 'en,de') == 'en'
    assert vc.choose_score_language('Hola 5', 'auto') != 'en'
    assert vc.choose_score_language('未知 5', 'auto') != 'en'


def test_voice_score_uses_word_evidence_and_separates_lexical_agreement() -> None:
    row: dict[str, Any] = dict(wav='a.wav', mode='live', text='Call 25.', audio_s=1, eval_count=1, encoder_ms=1,
               total_ms=2, duty_pct=1, word_lags_ms=[10, 90], mean_commit_lag_ms=100)
    def score():
        return vc.score_mode_row(wav_path=Path('a.wav'), ref_text='Call 25?', row=row, language='en')
    result = score()
    assert (result['mean_commit_lag_ms'], result['p90_commit_lag_ms']) == (50, 90)
    assert result['question_f1_pct'] == 0 and 'exact match' not in result['word_diff']
    row['word_lags_ms'] = [math.nan, 100]
    with pytest.raises(vc.EvalStreamError):
        score()
    with pytest.raises(vc.EvalStreamError):
        vc.parse_eval_stream_rows(json.dumps({'wav': 'a.wav', 'mode': 'live'}), [Path('a.wav')], ['live'])


def test_gemini_and_local_use_one_audio_snapshot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import hashlib

    src = tmp_path / 'clip.wav'
    _write_pcm_wav(src)
    original = src.read_bytes()
    def evaluate(**kwargs):
        path, = kwargs['wav_paths']
        assert path.read_bytes() == original
        _write_pcm_wav(src, duration_s=0.5)
        return {str(path): {'batch': dict(mode='batch', text='Call 25.', audio_s=1, eval_count=1,
                                          encoder_ms=1, total_ms=2, duty_pct=1)}}
    def transcribe(path, **kwargs):
        assert path.read_bytes() == original
        return vc.GeminiResult('requested', 'Call 25?', 1, 'STOP', None, 'served', 'response')
    monkeypatch.setattr(vc, 'run_eval_stream', evaluate)
    monkeypatch.setattr(vc, 'read_gemini_api_key', lambda: 'offline-placeholder')
    monkeypatch.setattr(vc, 'transcribe_with_gemini', transcribe)
    args = vc.build_arg_parser().parse_args(['--wav', str(src), '--backend', 'cohere-cpu', '--mode', 'batch',
                                            '--lang', 'en', '--verbatim', '--output-dir', str(tmp_path)])
    report = vc.run_crosscheck(args)
    clip, = report['clips']
    assert clip['wav_sha256'] == hashlib.sha256(original).hexdigest()
    assert clip['gemini_model_version'] == 'served' and clip['gemini_response_id'] == 'response'
    assert report['metadata']['clean_mode'] is False
    rendered = vc.render_markdown_report(report)
    assert '2/3/3' in rendered and 'unverified' in rendered


def test_resolve_precision_rejects_retired_q8(tmp_path: Path) -> None:
    (tmp_path / "coreml_q4").mkdir()
    (tmp_path / "coreml_q4" / "bundle_manifest.json").write_text("{}", encoding="utf-8")
    assert vc.resolve_precision(tmp_path, "cohere-coreml", None) == "q4"
    assert vc.resolve_precision(tmp_path, "cohere-coreml", "q4") == "q4"
    with pytest.raises(vc.EvalStreamError, match="retired"):
        vc.resolve_precision(tmp_path, "cohere-coreml", "q8")

