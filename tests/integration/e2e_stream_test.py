#!/usr/bin/env python3
"""Real-audio end-to-end test of live dictation across pauses and abrupt stops.

Synthesizes speech with /usr/bin/say, builds clips of three phrases separated by 2 s, 4 s and 8 s pauses (in digital
silence and in -50 dBFS stationary room noise) and clips that end right after their last word, runs them through
eval-stream with the real Parakeet model, and checks that

  * no phrase after a pause is lost and none is typed twice (no pause-resume stall),
  * the last word of a clip that stops abruptly is typed (no swallowed final word),
  * the last word before every pause is typed within --max-last-word-lag-ms of the end of its audio (the model's
    own end timestamp of a last word runs into the pause, so the lag eval-stream derives from it is too kind).

usage: e2e_stream_test.py --eval-stream PATH [--model DIR] [--max-last-word-lag-ms N] [--keep DIR]

Exits 77 (skipped) without a Parakeet model in --model, or without say/afconvert. Standard library only.
"""

import argparse
import array
import json
import math
import pathlib
import random
import re
import shutil
import subprocess
import tempfile
import wave

SKIPPED = 77
SR = 16000
DEFAULT_MODEL = pathlib.Path.home() / "Library/Application Support/ane-dictate/parakeet"
VOICES = ("Samantha", "Daniel")
# Short first phrases (2-4 words): too few words for the timestamp trim, so the window survives only by compaction.
PHRASE_SETS = (
    ("Open the window", "Then we walked along the river", "Call me after lunch"),
    ("Good morning everyone", "The meeting starts at noon", "Please bring your notes"),
)
ABRUPT_PHRASES = (
    "Please remember to water the garden",
    "We should leave before the traffic gets worse",
    "Open the window",
)
PAUSES_S = (2.0, 4.0, 8.0)
ABRUPT_MARGINS_S = (0.02, 0.1, 0.3)
NOISE_RMS = 10.0 ** (-50.0 / 20.0)  # -50 dBFS
SPEECH_THRESHOLD = 0.005


def say(tmp: pathlib.Path, voice: str, text: str) -> list[float]:
    """The speech of 'text' at 16 kHz, cut to 20 ms around its first and last audible sample."""
    aiff, wav = tmp / "_say.aiff", tmp / "_say.wav"
    subprocess.run(["/usr/bin/say", "-v", voice, "-o", str(aiff), text], check=True)
    subprocess.run(
        ["/usr/bin/afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", str(aiff), str(wav)], check=True
    )
    with wave.open(str(wav), "rb") as w:
        pcm = array.array("h", w.readframes(w.getnframes()))
    x = [s / 32768.0 for s in pcm]
    loud = [i for i, s in enumerate(x) if abs(s) > SPEECH_THRESHOLD]
    if not loud:
        raise RuntimeError(f"say produced no audio for {text!r}")
    margin = SR // 50
    return x[max(0, loud[0] - margin) : loud[-1] + 1 + margin]


def fan_noise(n: int, seed: int) -> list[float]:
    """Stationary broadband noise of NOISE_RMS: white noise through a one-pole 1.5 kHz low-pass, like a fan."""
    rng = random.Random(seed)
    a = math.exp(-2.0 * math.pi * 1500.0 / SR)
    y, out = 0.0, []
    for _ in range(n):
        y = a * y + (1.0 - a) * rng.gauss(0.0, 1.0)
        out.append(y)
    rms = math.sqrt(sum(s * s for s in out) / n)
    return [s * (NOISE_RMS / rms) for s in out]


def write_wav(path: pathlib.Path, samples: list[float]) -> None:
    pcm = array.array("h", (max(-32768, min(32767, round(s * 32768.0))) for s in samples))
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


def norm(text: str) -> list[str]:
    return [w for w in (re.sub(r"[^a-z0-9']", "", t.lower()) for t in text.split()) if w]


def build_clips(tmp: pathlib.Path) -> list[dict]:
    """The clips, each with its WAV, its phrases, and what is asked of it ('pause' or 'abrupt')."""
    speech: dict[tuple[str, str], list[float]] = {}

    def spoken(voice: str, text: str) -> list[float]:
        if (voice, text) not in speech:
            speech[voice, text] = say(tmp, voice, text)
        return speech[voice, text]

    noise = fan_noise(30 * SR, 20261204)
    clips: list[dict] = []

    def add(kind: str, name: str, parts: list[list[float]], phrases: tuple[str, ...], room: str) -> None:
        samples = [s for part in parts for s in part]
        # Where each phrase's audio ends in the clip, in ms: parts are a lead-in, then a phrase and a gap in turn, and
        # say() leaves 20 ms behind the last audible sample.
        ends_ms, at = [], 0
        for i, part in enumerate(parts):
            at += len(part)
            if i % 2 == 1:
                ends_ms.append(1000.0 * (at - SR // 50) / SR)
        if room == "noise":
            if len(samples) > len(noise):
                raise RuntimeError(f"{name}: longer than the noise buffer")
            samples = [s + n for s, n in zip(samples, noise, strict=False)]
        path = tmp / f"{kind}__{name}.wav"
        write_wav(path, samples)
        clips.append(
            {"kind": kind, "name": name, "wav": str(path), "phrases": phrases, "room": room, "ends_ms": ends_ms}
        )

    def gap(seconds: float) -> list[float]:
        return [0.0] * int(seconds * SR)

    for room in ("silence", "noise"):
        for i, pause in enumerate(PAUSES_S):
            voice, phrases = VOICES[i % len(VOICES)], PHRASE_SETS[i % len(PHRASE_SETS)]
            parts = [gap(0.4)]
            for phrase in phrases:
                parts += [spoken(voice, phrase), gap(pause)]
            add("pause", f"{room}_{pause:g}s", parts, phrases, room)
        for i, phrase in enumerate(ABRUPT_PHRASES):
            for margin in ABRUPT_MARGINS_S:
                voice = VOICES[i % len(VOICES)]
                add("abrupt", f"{room}_{i}_{int(margin * 1000)}ms", [gap(0.4), spoken(voice, phrase), gap(margin)],
                    (phrase,), room)
    return clips


def phrase_ends(live: list[str], phrases: tuple[str, ...]) -> list[int | None]:
    """The index in 'live' of the last word of each phrase, None for a phrase whose words are not all there in order."""
    ends: list[int | None] = []
    at = 0
    for phrase in phrases:
        last = None
        for word in norm(phrase):
            try:
                last = live.index(word, at)
            except ValueError:
                last = None
                break
            at = last + 1
        ends.append(last)
    return ends


def pause_lags(clip: dict, live: dict) -> list[float | None]:
    """How long after the end of each phrase's audio its last word was typed, in ms; None for a phrase not recovered."""
    commits = live.get("word_commit_ms") or []
    lags: list[float | None] = []
    for end, end_ms in zip(phrase_ends(norm(live["text"]), clip["phrases"]), clip["ends_ms"], strict=True):
        known = end is not None and len(commits) == len(live["text"].split()) and commits[end] is not None
        lags.append(commits[end] - end_ms if known else None)
    return lags


def check_clip(clip: dict, batch: dict, live: dict, max_lag_ms: float) -> list[str]:
    failures: list[str] = []
    words = norm(live["text"])
    expected = [w for phrase in clip["phrases"] for w in norm(phrase)]
    lags = live["word_lags_ms"]
    if "last_word_lag_ms" not in live:
        failures.append("no last_word_lag_ms in the live row")
    elif live["last_word_lag_ms"] != (lags[-1] if lags else None):
        failures.append(f"last_word_lag_ms {live['last_word_lag_ms']} is not the lag of the last word {lags[-1:]}")
    if clip["kind"] == "abrupt":
        if not words or words[-1] != expected[-1]:
            failures.append(f"swallowed final word {expected[-1]!r}: {live['text']!r}")
        if words != expected and words != norm(batch["text"]):
            failures.append(
                f"abrupt stop transcript {live['text']!r} is neither the phrase nor batch {batch['text']!r}"
            )
        return failures
    ends = phrase_ends(words, clip["phrases"])
    for phrase, end, lag in zip(clip["phrases"], ends, pause_lags(clip, live), strict=True):
        if end is None:
            failures.append(f"stall: phrase {phrase!r} not recovered: {live['text']!r}")
        elif lag is None:
            failures.append(f"no commit time for the last word of {phrase!r}")
        elif lag > max_lag_ms:
            failures.append(f"last word of {phrase!r} typed {lag:.0f} ms after its end (limit {max_lag_ms:.0f})")
    if words != expected and words != norm(batch["text"]):
        failures.append(f"transcript {live['text']!r} is neither the phrases nor batch {batch['text']!r}")
    return failures


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--eval-stream", required=True)
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--max-last-word-lag-ms", type=float, default=800.0)
    ap.add_argument("--keep", default=None, help="write the clips here and keep them")
    args = ap.parse_args()

    model = pathlib.Path(args.model)
    if any((model / "coreml_q4" / name).is_dir() for name in ("encoder.mlmodelc", "encoder_t112.mlmodelc")):
        backend, precision = "parakeet-coreml", "q4"
    elif any((model / "coreml_q8" / name).is_dir() for name in ("encoder.mlmodelc", "encoder_t112.mlmodelc")):
        backend, precision = "parakeet-coreml", "q8"
    elif (model / "model.safetensors").is_file():
        backend, precision = "parakeet-ane", "q8"
    else:
        print(f"skipped: no Parakeet model in {model}")
        return SKIPPED
    if not all(pathlib.Path(tool).is_file() for tool in ("/usr/bin/say", "/usr/bin/afconvert")):
        print("skipped: /usr/bin/say and /usr/bin/afconvert are needed to synthesize speech")
        return SKIPPED
    if not pathlib.Path(args.eval_stream).is_file():
        print(f"failed: no eval-stream at {args.eval_stream}")
        return 1

    tmp = pathlib.Path(args.keep) if args.keep else pathlib.Path(tempfile.mkdtemp(prefix="e2e_stream_"))
    tmp.mkdir(parents=True, exist_ok=True)
    try:
        clips = build_clips(tmp)
        cmd = [
            args.eval_stream, "--backend", backend, "--precision", precision, "--model", str(model), "--mode", "both",
        ]
        proc = subprocess.run(cmd + [c["wav"] for c in clips], capture_output=True, text=True)
        if proc.returncode != 0:
            print(f"failed: eval-stream exited {proc.returncode}: {proc.stderr}")
            return 1
        rows = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
        if [(r["wav"], r["mode"]) for r in rows] != [(c["wav"], m) for c in clips for m in ("batch", "live")]:
            print("failed: eval-stream did not print a batch and a live row per clip")
            return 1
        failed = stalls = swallowed = 0
        all_lags: list[float] = []
        for i, clip in enumerate(clips):
            batch, live = rows[2 * i], rows[2 * i + 1]
            failures = check_clip(clip, batch, live, args.max_last_word_lag_ms)
            stalls += sum(f.startswith("stall") for f in failures)
            swallowed += sum(f.startswith("swallowed") for f in failures)
            lags = pause_lags(clip, live) if clip["kind"] == "pause" else []
            all_lags += [lag for lag in lags if lag is not None]
            shown = " ".join("?" if lag is None else f"{lag:.0f}" for lag in lags)
            print(f"{'FAIL' if failures else 'ok  '} {clip['kind']:6} {clip['name']:18} evals={live['eval_count']:<4} "
                  f"{'last-word lags ms: ' + shown + '  ' if lags else ''}{live['text']!r}")
            for failure in failures:
                print(f"       {failure}")
            failed += bool(failures)
        worst = f"{max(all_lags):.0f}" if all_lags else "n/a"
        mean = f"{sum(all_lags) / len(all_lags):.0f}" if all_lags else "n/a"
        print(f"{len(clips) - failed}/{len(clips)} clips passed: {stalls} pause-resume stall(s), {swallowed} swallowed "
              f"final word(s), last-word lag before a pause mean {mean} ms, max {worst} ms "
              f"(limit {args.max_last_word_lag_ms:.0f} ms)")
        return 1 if failed else 0
    finally:
        if not args.keep:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
