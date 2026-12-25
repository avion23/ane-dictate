#!/usr/bin/env python3
"""Reproducible end-to-end benchmark & verification suite for ane-dictate.

Generates deterministic 16 kHz mono WAVs using macOS `say` + `afconvert` (zero binary assets needed in git),
launches a headless `ane-dictate serve --no-hotkey` daemon, verifies transcript sanity and silence rejection,
and prints a Markdown table of load time, warm median latency, RTF, peak memory footprint, and max RSS.
--json FILE records the run; --baseline FILE fails it (exit 1) when a clip's median total latency is more than
--max-regression-pct percent slower than in that recorded run.

Standard library only, so it runs without the ane_weights package; `ane-weights bench` takes the same arguments.

Usage:
  python3 bench/latency.py [--binary PATH] [--backend cohere-coreml]
                           [--precision q4] [--runs 10] [--multilingual] [--json FILE]
                           [--baseline FILE [--max-regression-pct PCT]]
"""
import argparse
import json
import math
import os
import random
import shutil
import signal
import socket
import statistics
import struct
import subprocess
import sys
import tempfile
import time
import unicodedata
import wave

CLIPS = [
    ("short_en", "The quick brown fox jumps over the lazy dog. Speech recognition on Apple silicon is fast."),
    ("long_en",
     "The quick brown fox jumped over the lazy dog. Speech recognition on Apple silicon is fast and efficient. "
     "Today we are testing a longer recording to measure how the encoder and transducer decoder scale across "
     "continuous speech. The weather is nice, the coffee is warm, and the train leaves at half past nine."),
]
MULTILINGUAL_CLIPS = [
    ("say_en", "en", "The quick brown fox jumps over the lazy dog. Speech recognition on Apple silicon is fast."),
    (
        "say_de",
        "de",
        "Heute testen wir die Spracherkennung auf Apple Silicon. "
        "Der Kaffee ist warm und der Zug fährt pünktlich um neun Uhr ab.",
    ),
    (
        "say_fr",
        "fr",
        "Aujourd'hui nous testons la reconnaissance vocale sur Apple Silicon. "
        "Le temps est agréable et le train part à neuf heures.",
    ),
]
MAX_BENCH_WER = 0.15
_PREFERRED_VOICES = {
    "en": ("Samantha", "Eddy (English (US))", "Daniel"),
    "de": ("Anna", "Anna (German (Germany))", "Eddy (German (Germany))"),
    "fr": ("Thomas", "Amélie", "Eddy (French (France))"),
}
STARTUP_TIMEOUT_S = 60.0
REPLY_TIMEOUT_S = 600.0
SHUTDOWN_TIMEOUT_S = 30.0
DEFAULT_MAX_REGRESSION_PCT = 10.0


def chip_name():
    out = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True)
    return out.stdout.strip() or "Apple silicon"


def normalize_words(text):
    """Lowercases text, strips punctuation, and splits into normalized word tokens."""
    cleaned = []
    for ch in unicodedata.normalize("NFKC", text).lower():
        cat = unicodedata.category(ch)
        if cat[0] in ("L", "N"):
            cleaned.append(ch)
        else:
            cleaned.append(" ")
    return "".join(cleaned).split()


def word_error_rate(ref, hyp):
    """Normalized word error rate between reference and hypothesis strings."""
    r = normalize_words(ref)
    h = normalize_words(hyp)
    if not r:
        return 0.0 if not h else 1.0
    prev = list(range(len(h) + 1))
    for i, rw in enumerate(r, start=1):
        cur = [i]
        for j, hw in enumerate(h, start=1):
            cost = 0 if rw == hw else 1
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost))
        prev = cur
    return prev[-1] / len(r)


def find_say_voices():
    """Returns installed macOS `say` voices keyed by two-letter language code."""
    proc = subprocess.run(["/usr/bin/say", "-v", "?"], capture_output=True, text=True, check=True)
    by_lang = {}
    for line in proc.stdout.splitlines():
        head, sep, _ = line.partition("#")
        if not sep:
            continue
        parts = head.rstrip().rsplit(None, 1)
        if len(parts) != 2:
            continue
        voice, locale = parts[0].strip(), parts[1].strip()
        if (
            not voice
            or len(locale) != 5
            or locale[2] != "_"
            or not (locale[:2].isascii() and locale[:2].isalpha() and locale[:2].islower())
            or not (locale[3:].isascii() and locale[3:].isalpha() and locale[3:].isupper())
        ):
            continue
        lang = locale[:2]
        by_lang.setdefault(lang, []).append(voice)
    chosen = {}
    for lang, voices in by_lang.items():
        preferred = _PREFERRED_VOICES.get(lang, ())
        pick = next((v for p in preferred for v in voices if v == p), voices[0])
        chosen[lang] = pick
    return chosen


def synth_wav(path, text, voice=None):
    if not path:
        raise ValueError("synth_wav requires a non-empty output path (audible speaker output is forbidden)")
    safe_text = f" {text}" if text.startswith("-") else text
    cmd = ["/usr/bin/say", "-o", path, "--data-format=LEI16@16000"]
    if voice:
        cmd += ["-v", voice]
    cmd.append(safe_text)
    if "-o" not in cmd:
        raise RuntimeError("audible /usr/bin/say invocation without -o is forbidden")
    subprocess.run(cmd, check=True)


def write_noise_wav(path, seconds=2.0, rms=0.005):
    rng = random.Random(42)
    pcm = [max(-32768, min(32767, int(rng.gauss(0.0, rms) * 32767))) for _ in range(int(16000 * seconds))]
    data = struct.pack(f"<{len(pcm)}h", *pcm)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(data)


def ask(sock, line):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(REPLY_TIMEOUT_S)
        s.connect(sock)
        s.sendall(line.encode() + b"\n")
        reply = b""
        while not reply.endswith(b"\n"):
            chunk = s.recv(65536)
            if not chunk:
                break
            reply += chunk
    if not reply.endswith(b"\n"):
        raise RuntimeError(f"daemon closed the connection mid-reply to {line.split()[0]}: {reply!r}")
    return reply.decode().rstrip("\n")


def _is_metric_token(s: str) -> bool:
    if s in ("nan", "inf"):
        return True
    return bool(s) and all((ch.isascii() and ch.isdigit()) or ch == "." for ch in s)


def _is_device_label(s: str) -> bool:
    return bool(s) and all(ch.isalnum() or ch in "_ ()-" for ch in s)


def _parse_timing_line(line: str):
    """Parses `file X s in N chunk(s): T ms (frontend F, DEV E, decoder D[, exact_window_hits H])`."""
    idx = line.find("file ")
    if idx < 0:
        return None
    rest = line[idx + 5 :]
    audio_s, sep, rest = rest.partition(" s in ")
    if not sep or not audio_s or not all((c.isascii() and c.isdigit()) or c == "." for c in audio_s):
        return None
    chunks, sep, rest = rest.partition(" chunk(s): ")
    if not sep or not chunks or not (chunks.isascii() and chunks.isdigit()):
        return None
    total_ms, sep, rest = rest.partition(" ms (frontend ")
    if not sep or not _is_metric_token(total_ms):
        return None
    frontend_ms, sep, rest = rest.partition(", ")
    if not sep or not _is_metric_token(frontend_ms):
        return None
    dec_idx = rest.find(", decoder ")
    if dec_idx < 0:
        return None
    dev_and_enc = rest[:dec_idx]
    dev_part, sep, enc_ms = dev_and_enc.rpartition(" ")
    if not sep or not _is_device_label(dev_part) or not _is_metric_token(enc_ms):
        return None
    tail = rest[dec_idx + len(", decoder ") :]
    close_idx = tail.find(")")
    if close_idx < 0:
        return None
    dec_tail = tail[:close_idx]
    exact_hits = None
    if ", exact_window_hits " in dec_tail:
        dec_ms, _, hits_str = dec_tail.partition(", exact_window_hits ")
        if not (hits_str.isascii() and hits_str.isdigit()):
            return None
        exact_hits = hits_str
    else:
        dec_ms = dec_tail
    if not _is_metric_token(dec_ms):
        return None
    return (audio_s, total_ms, frontend_ms, dev_part, enc_ms, dec_ms, exact_hits)


def parse_timings(log, warmups, runs):
    """Per-run (audio_s, total, frontend, device, encoder, decoder) of the measured runs in a daemon log."""
    matches = [parsed for line in log.splitlines() if (parsed := _parse_timing_line(line)) is not None]
    if len(matches) != warmups + runs:
        raise RuntimeError(f"expected {warmups + runs} timing lines, found {len(matches)}:\n{log}")
    return matches[warmups:]


def _trailing_int_before(marker: str, log: str) -> float:
    for line in log.splitlines():
        idx = line.find(marker)
        if idx < 0:
            continue
        prefix = line[:idx].rstrip()
        end = len(prefix)
        start = end
        while start > 0 and prefix[start - 1].isascii() and prefix[start - 1].isdigit():
            start -= 1
        if start < end:
            return float(prefix[start:end])
    raise RuntimeError(f"daemon log has no integer before {marker!r}:\n{log}")


def _int_after(prefix_marker: str, suffix_marker: str, log: str) -> float:
    for line in log.splitlines():
        idx = line.find(prefix_marker)
        if idx < 0:
            continue
        rest = line[idx + len(prefix_marker) :]
        val, sep, _ = rest.partition(suffix_marker)
        if sep and val and val.isascii() and val.isdigit():
            return float(val)
    raise RuntimeError(f"daemon log has no integer between {prefix_marker!r} and {suffix_marker!r}:\n{log}")


def stop_daemon(proc):
    """Terminates the daemon under /usr/bin/time (which then prints the rusage) and reaps both."""
    children = subprocess.run(["pgrep", "-P", str(proc.pid)], capture_output=True, text=True).stdout.split()
    for pid in children:
        try:
            os.kill(int(pid), signal.SIGTERM)
        except ProcessLookupError:
            pass  # exited between pgrep and kill
    try:
        proc.wait(timeout=SHUTDOWN_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        for pid in children:
            try:
                os.kill(int(pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
        proc.kill()
        proc.wait()


def _is_finite_number(value):
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(float(value))


def _load_strict_json_object(raw_text, *, label="JSON"):
    if not raw_text or not raw_text.strip():
        raise ValueError(f"{label}: empty output")

    def _reject_constant(token):
        raise ValueError(f"{label}: non-finite JSON constant {token!r}")

    def _reject_duplicate_keys(pairs):
        obj = {}
        for k, v in pairs:
            if k in obj:
                raise ValueError(f"{label}: duplicate JSON key {k!r}")
            obj[k] = v
        return obj

    payload = json.loads(raw_text, parse_constant=_reject_constant, object_pairs_hook=_reject_duplicate_keys)
    if not isinstance(payload, dict):
        raise ValueError(f"{label}: expected JSON object, got {type(payload).__name__}")
    return payload


def parse_serial_bench_json(raw_stdout, *, runs=1, voiced=True, require_uncached=True):
    """Parses and validates stdout JSON emitted by `ane-dictate bench --mode serial`."""
    payload = _load_strict_json_object(raw_stdout, label="serial bench JSON")
    mode = payload.get("mode")
    if mode != "serial":
        raise ValueError(f"serial bench JSON: expected mode='serial', got {mode!r}")

    for field in (
        "total_audio_sec",
        "wall_sec",
        "steady_state_rtfx",
        "words_per_sec",
        "frontend_ms",
        "encoder_ms",
        "decoder_ms",
        "p50_ms",
        "p99_ms",
        "min_ms",
        "max_ms",
    ):
        val = payload.get(field)
        if not _is_finite_number(val):
            raise ValueError(f"serial bench JSON: missing or non-finite {field}={val!r}")

    total_audio_sec = float(payload["total_audio_sec"])
    wall_sec = float(payload["wall_sec"])
    p50_ms = float(payload["p50_ms"])
    frontend_ms = float(payload["frontend_ms"])
    encoder_ms = float(payload["encoder_ms"])
    decoder_ms = float(payload["decoder_ms"])
    if not (total_audio_sec > 0.0):
        raise ValueError(f"serial bench JSON: total_audio_sec must be > 0, got {total_audio_sec!r}")
    if not (wall_sec > 0.0):
        raise ValueError(f"serial bench JSON: wall_sec must be > 0, got {wall_sec!r}")
    if not (p50_ms > 0.0):
        raise ValueError(f"serial bench JSON: p50_ms must be > 0, got {p50_ms!r}")

    raw_hits = payload.get("exact_window_hits", 0)
    if isinstance(raw_hits, bool) or not isinstance(raw_hits, int) or raw_hits < 0:
        raise ValueError(f"serial bench JSON: invalid exact_window_hits={raw_hits!r}")
    if require_uncached and raw_hits > 0:
        raise ValueError(f"uncached serial bench violation: exact_window_hits={raw_hits} > 0")
    if voiced and not (encoder_ms > 0.0):
        raise ValueError(f"uncached serial bench violation: voiced clip reported encoder_ms={encoder_ms!r} <= 0")

    raw_words = payload.get("total_words", 0)
    if isinstance(raw_words, bool) or not isinstance(raw_words, int) or raw_words < 0:
        raise ValueError(f"serial bench JSON: invalid total_words={raw_words!r}")

    divisor = float(max(1, runs))
    audio_s = total_audio_sec / divisor
    return {
        "audio_s": audio_s,
        "device": "ANE",
        "frontend": frontend_ms / divisor,
        "encoder": encoder_ms / divisor,
        "decoder": decoder_ms / divisor,
        "total": p50_ms,
        "p99_ms": float(payload["p99_ms"]),
        "min_ms": float(payload["min_ms"]),
        "max_ms": float(payload["max_ms"]),
        "steady_state_rtfx": float(payload["steady_state_rtfx"]),
        "words_per_sec": float(payload["words_per_sec"]),
        "total_words": raw_words,
        "exact_window_hits": raw_hits,
    }


def validate_daemon_metrics(result, *, voiced=True, require_uncached=False):
    """Validates finite timing metrics and optional uncached invariants for daemon-mode runs."""
    audio_s = result["audio_s"]
    if not (math.isfinite(audio_s) and audio_s > 0.0):
        raise RuntimeError(f"daemon reported non-finite or non-positive audio duration {audio_s!r}")
    for metric_name in ("frontend", "encoder", "decoder", "total", "load_ms", "peak_mb", "rss_mb"):
        val = result[metric_name]
        if not math.isfinite(val):
            raise RuntimeError(f"daemon reported non-finite {metric_name} timing: {val!r}")
    exact_hits = result.get("exact_window_hits", 0)
    if isinstance(exact_hits, bool) or not isinstance(exact_hits, int) or exact_hits < 0:
        raise RuntimeError(f"daemon reported invalid exact_window_hits: {exact_hits!r}")
    if require_uncached and exact_hits > 0:
        raise ValueError(f"uncached gate violation: daemon reported exact_window_hits={exact_hits} > 0")
    if require_uncached and voiced and not (result["encoder"] > 0.0):
        raise ValueError(f"uncached gate violation: voiced clip reported encoder_ms={result['encoder']!r} <= 0")


def bench_one_serial(binary, backend, precision, model, wav, warmups, runs, lang="auto", voiced=True):
    with tempfile.TemporaryDirectory() as tmp:
        run_env = {k: v for k, v in os.environ.items() if not k.startswith("ANE_DICTATE_")}
        run_env["XDG_CONFIG_HOME"] = os.path.join(tmp, "xdg")
        cmd = [
            "/usr/bin/time",
            "-l",
            binary,
            "bench",
            "--mode",
            "serial",
            "--backend",
            backend,
            "--precision",
            precision,
            "--lang",
            lang,
            "--warmup",
            str(warmups),
            "--repeat",
            str(runs),
        ]
        if model:
            cmd += ["--model", model]
        cmd.append(wav)
        proc = subprocess.run(cmd, capture_output=True, text=True, env=run_env, timeout=REPLY_TIMEOUT_S)
        if proc.returncode != 0:
            raise RuntimeError(f"serial bench exited with {proc.returncode}:\n{proc.stderr}")
    metrics = parse_serial_bench_json(proc.stdout, runs=runs, voiced=voiced, require_uncached=True)
    peak_mb = _trailing_int_before("peak memory footprint", proc.stderr) / 2**20
    rss_mb = _trailing_int_before("maximum resident set size", proc.stderr) / 2**20
    for metric_name, val in (("peak_mb", peak_mb), ("rss_mb", rss_mb)):
        if not math.isfinite(val):
            raise RuntimeError(f"serial bench reported non-finite {metric_name}: {val!r}")
    metrics["load_ms"] = 0.0
    metrics["peak_mb"] = peak_mb
    metrics["rss_mb"] = rss_mb
    metrics["text"] = ""
    return metrics


def bench_one(binary, backend, precision, model, wav, warmups, runs, lang="auto", voiced=True, require_uncached=False):
    with tempfile.TemporaryDirectory() as tmp:
        sock, log_path = os.path.join(tmp, "s.sock"), os.path.join(tmp, "log")
        run_env = {k: v for k, v in os.environ.items() if not k.startswith("ANE_DICTATE_")}
        run_env["XDG_CONFIG_HOME"] = os.path.join(tmp, "xdg")
        cmd = [
            "/usr/bin/time",
            "-l",
            binary,
            "serve",
            "--no-hotkey",
            "--backend",
            backend,
            "--precision",
            precision,
            "--socket",
            sock,
        ]
        if model:
            cmd += ["--model", model]
        with open(log_path, "w") as log:
            proc = subprocess.Popen(cmd, stderr=log, stdout=subprocess.DEVNULL, env=run_env)
        try:
            deadline = time.monotonic() + STARTUP_TIMEOUT_S
            while not os.path.exists(sock):
                if proc.poll() is not None:
                    with open(log_path) as f:
                        raise RuntimeError(f"daemon exited with {proc.returncode} before serving:\n{f.read()}")
                if time.monotonic() > deadline:
                    raise RuntimeError(f"daemon did not create its socket within {STARTUP_TIMEOUT_S:.0f} s")
                time.sleep(0.05)
            outputs = [ask(sock, f"TRANSCRIBE {wav} {lang}") for _ in range(warmups + runs)]
        finally:
            stop_daemon(proc)
        with open(log_path) as f:
            log = f.read()
    matches = parse_timings(log, warmups, runs)
    audio_s = float(matches[0][0])
    device = matches[0][3]
    totals = [float(m[1]) for m in matches]
    fronts = [float(m[2]) for m in matches]
    encs = [float(m[4]) for m in matches]
    decs = [float(m[5]) for m in matches]
    exact_hits = sum(int(m[6]) for m in matches if m[6] is not None)
    load_ms = _int_after("loaded in ", " ms", log)
    peak_mb = _trailing_int_before("peak memory footprint", log) / 2**20
    rss_mb = _trailing_int_before("maximum resident set size", log) / 2**20
    if not (math.isfinite(audio_s) and audio_s > 0.0):
        raise RuntimeError(f"daemon reported non-finite or non-positive audio duration {audio_s!r}")
    for metric_name, values in (
        ("total", totals),
        ("frontend", fronts),
        ("encoder", encs),
        ("decoder", decs),
        ("load_ms", [load_ms]),
        ("peak_mb", [peak_mb]),
        ("rss_mb", [rss_mb]),
    ):
        if not all(math.isfinite(v) for v in values):
            raise RuntimeError(f"daemon reported non-finite {metric_name} timing: {values!r}")
    result = {
        "audio_s": audio_s,
        "device": device,
        "frontend": statistics.median(fronts),
        "encoder": statistics.median(encs),
        "decoder": statistics.median(decs),
        "total": statistics.median(totals),
        "load_ms": load_ms,
        "peak_mb": peak_mb,
        "rss_mb": rss_mb,
        "exact_window_hits": exact_hits,
        "text": outputs[-1],
    }
    validate_daemon_metrics(result, voiced=voiced, require_uncached=require_uncached)
    return result


def find_regressions(current, baseline, max_regression_pct):
    """Why `current` fails the gate against `baseline` (two --json reports): one line per reason, none if it passes.

    A clip regresses when its median total latency exceeds the baseline's by more than `max_regression_pct` percent.
    Reports of another backend or precision are not comparable, and a clip the baseline lacks cannot be judged:
    both fail the gate instead of passing unmeasured.
    """
    reasons = []
    for key in ("backend", "precision"):
        if current[key] != baseline[key]:
            reasons.append(f"baseline {key} is {baseline[key]!r}, this run is {current[key]!r}")
    cur_mode = current.get("mode", "daemon")
    base_mode = baseline.get("mode", "daemon")
    if cur_mode != base_mode:
        reasons.append(f"baseline mode is {base_mode!r}, this run is {cur_mode!r} (not comparable)")
    if reasons:
        return reasons
    for name, clip in current["clips"].items():
        base = baseline["clips"].get(name)
        if base is None:
            reasons.append(f"{name}: not in the baseline")
            continue
        base_total = base["total_ms"]
        if not math.isfinite(base_total):
            reasons.append(f"{name}: baseline total of {base_total} ms is not finite")
            continue
        if not base_total > 0.0:
            reasons.append(f"{name}: baseline total of {base_total} ms is not positive")
            continue
        cur_total = clip["total_ms"]
        if not (math.isfinite(cur_total) and cur_total > 0.0):
            reasons.append(f"{name}: current total of {cur_total} ms is not finite/positive")
            continue
        change_pct = 100.0 * (cur_total - base_total) / base_total
        if change_pct > max_regression_pct:
            reasons.append(
                f"{name}: {cur_total:.2f} ms is {change_pct:+.1f}% against the baseline's "
                f"{base_total:.2f} ms (limit +{max_regression_pct:g}%)"
            )
    return reasons


def add_bench_arguments(ap):
    ap.add_argument("--binary", default=shutil.which("ane-dictate") or "./build/ane-dictate")
    ap.add_argument(
        "--backend",
        choices=["cohere-coreml"],
        default="cohere-coreml",
    )
    ap.add_argument("--precision", choices=["q4"], default="q4")
    ap.add_argument(
        "--mode",
        choices=["serial", "daemon"],
        default="serial",
        help="serial: uncached CLI bench (default); daemon: end-to-end serve+TRANSCRIBE (warm cache)",
    )
    ap.add_argument(
        "--require-uncached",
        action="store_true",
        help="Fail loudly if exact_window_hits > 0 or voiced encoder_ms <= 0 (always enforced in serial mode)",
    )
    ap.add_argument("--model", default=None)
    ap.add_argument("--warmups", type=int, default=2)
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--multilingual", action="store_true", help="Also benchmark EN/DE/FR phrases and check WER")
    ap.add_argument("--json", metavar="FILE", default=None, help="Write the measurements to FILE as JSON")
    ap.add_argument("--baseline", metavar="FILE", default=None, help="A --json report of an earlier run to gate on")
    ap.add_argument(
        "--max-regression-pct",
        metavar="PCT",
        type=float,
        default=None,
        help=f"Largest tolerated slowdown of a clip's median total, percent (default: {DEFAULT_MAX_REGRESSION_PCT:g})",
    )


def run_bench_args(args):
    """Runs the benchmark described by parsed `add_bench_arguments` arguments: 0, 1 on a regression, 2 on misuse."""
    if args.runs < 1 or args.warmups < 0:
        print("--runs expects at least 1 and --warmups at least 0", file=sys.stderr)
        return 2
    if args.max_regression_pct is not None and args.baseline is None:
        print("--max-regression-pct needs --baseline", file=sys.stderr)
        return 2
    max_regression_pct = DEFAULT_MAX_REGRESSION_PCT if args.max_regression_pct is None else args.max_regression_pct
    if not (math.isfinite(max_regression_pct) and max_regression_pct >= 0.0):
        print(f"--max-regression-pct expects at least 0 (finite), got {args.max_regression_pct}", file=sys.stderr)
        return 2
    if not os.path.exists(args.binary):
        print(f"binary not found: {args.binary}", file=sys.stderr)
        return 2
    baseline = None
    if args.baseline is not None:  # read before measuring: a mistyped path fails in a second, not after the run
        with open(args.baseline, encoding="utf-8") as f:
            baseline = json.load(f)

    precision = args.precision
    label = f"{args.backend} ({precision})"
    hardware = chip_name()

    bench_items = [(name, "auto", None, phrase) for name, phrase in CLIPS]
    if args.multilingual:
        voices = find_say_voices()
        missing = [lang for _, lang, _ in MULTILINGUAL_CLIPS if lang not in voices]
        if missing:
            print(
                f"--multilingual: missing macOS 'say' voice(s) for language(s): {', '.join(missing)}",
                file=sys.stderr,
            )
            return 2
        bench_items += [(name, lang, voices[lang], phrase) for name, lang, phrase in MULTILINGUAL_CLIPS]

    mode_label = (
        "serial (uncached)"
        if args.mode == "serial"
        else ("daemon (end-to-end, uncached enforced)" if args.require_uncached else "daemon (end-to-end, warm cache)")
    )
    print(f"Hardware: {hardware} | Backend: {label} | Mode: {mode_label} | Median of {args.runs} runs\n")
    print("| Clip | Audio | Frontend | Encoder | Decoder | Total | RTF | WER | Load | Hits | Peak MB | RSS MB |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    clips = {}
    with tempfile.TemporaryDirectory() as tmp:
        for name, lang, voice, phrase in bench_items:
            wav = os.path.join(tmp, f"{name}.wav")
            synth_wav(wav, phrase, voice=voice)
            if args.mode == "serial":
                r = bench_one_serial(
                    args.binary,
                    args.backend,
                    args.precision,
                    args.model,
                    wav,
                    args.warmups,
                    args.runs,
                    lang=lang,
                    voiced=True,
                )
                wer = None
                wer_str = "n/a"
            else:
                r = bench_one(
                    args.binary,
                    args.backend,
                    args.precision,
                    args.model,
                    wav,
                    args.warmups,
                    args.runs,
                    lang=lang,
                    voiced=True,
                    require_uncached=args.require_uncached,
                )
                if not (r["text"] == "OK" or r["text"].startswith("OK ")):
                    sys.exit(f"{name}: bad output: {r['text']!r}")
                hyp = r["text"][3:].strip() if r["text"].startswith("OK ") else ""
                wer = word_error_rate(phrase, hyp)
                if wer > MAX_BENCH_WER:
                    sys.exit(f"{name}: WER {wer:.3f} exceeds {MAX_BENCH_WER:.2f} (ref={phrase!r}, hyp={hyp!r})")
                wer_str = f"{100.0 * wer:.1f}%"
            if not (math.isfinite(r["audio_s"]) and r["audio_s"] > 0.0):
                sys.exit(f"{name}: reported a {r['audio_s']} s clip")
            for metric_name in ("frontend", "encoder", "decoder", "total", "load_ms", "peak_mb", "rss_mb"):
                if not math.isfinite(r[metric_name]):
                    sys.exit(f"{name}: non-finite {metric_name}: {r[metric_name]}")
            rtf = (r["total"] / 1000.0) / r["audio_s"]
            exact_hits = int(r.get("exact_window_hits", 0))
            print(
                f"| `{name}` | {r['audio_s']:.2f} s | {r['frontend']:.2f} ms | "
                f"{r['encoder']:.2f} ms ({r['device']}) | {r['decoder']:.2f} ms | "
                f"**{r['total']:.2f} ms** | {rtf:.4f}× | {wer_str} | {r['load_ms']:.0f} ms | "
                f"{exact_hits} | {r['peak_mb']:.0f} | {r['rss_mb']:.0f} |",
                flush=True,
            )
            clips[name] = {
                "audio_s": r["audio_s"],
                "device": r["device"],
                "frontend_ms": r["frontend"],
                "encoder_ms": r["encoder"],
                "decoder_ms": r["decoder"],
                "total_ms": r["total"],
                "rtf": rtf,
                "wer": round(wer, 4) if wer is not None else None,
                "load_ms": r["load_ms"],
                "exact_window_hits": exact_hits,
                "peak_mb": r["peak_mb"],
                "rss_mb": r["rss_mb"],
            }

        noise = os.path.join(tmp, "room_noise.wav")
        write_noise_wav(noise, seconds=2.0, rms=0.005)
        if args.mode == "serial":
            r = bench_one_serial(
                args.binary, args.backend, args.precision, args.model, noise, 1, 1, voiced=False
            )
            if r["total_words"] != 0:
                sys.exit(f"room noise hallucinated: {r['total_words']} word(s)")
        else:
            r = bench_one(
                args.binary,
                args.backend,
                args.precision,
                args.model,
                noise,
                1,
                1,
                voiced=False,
                require_uncached=args.require_uncached,
            )
            if r["text"].strip() != "OK":
                sys.exit(f"room noise hallucinated: {r['text']!r}")
        print("\nRoom-noise check (-46 dBFS): PASS (empty output, zero hallucinations)")

    report = {
        "hardware": hardware,
        "backend": args.backend,
        "precision": precision,
        "mode": args.mode,
        "uncached": bool(args.mode == "serial" or args.require_uncached),
        "warmups": args.warmups,
        "runs": args.runs,
        "clips": clips,
    }
    if args.json is not None:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, allow_nan=False)
            f.write("\n")
        print(f"Wrote JSON -> {args.json}")
    if baseline is None:
        return 0
    reasons = find_regressions(report, baseline, max_regression_pct)
    if reasons:
        print(f"\nRegression gate against {args.baseline}: FAIL", file=sys.stderr)
        for reason in reasons:
            print(f"  {reason}", file=sys.stderr)
        return 1
    print(f"\nRegression gate against {args.baseline}: PASS (no clip more than {max_regression_pct:g}% slower)")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="End-to-end benchmark for ane-dictate")
    add_bench_arguments(ap)
    return run_bench_args(ap.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
