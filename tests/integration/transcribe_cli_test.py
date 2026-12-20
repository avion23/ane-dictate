#!/usr/bin/env python3
"""End-to-end test of 'ane-dictate transcribe' on real audio with the real Cohere CoreML model.

Synthesizes speech with /usr/bin/say, stores it as WAV (mono 16 kHz and stereo 44.1 kHz), M4A, FLAC, CAF, AIFF and,
when lame or ffmpeg is installed, MP3, and checks that

  * every container decodes to the same words, with no ffmpeg in the loop,
  * txt, srt, vtt, json and md are well-formed documents whose timestamps are ordered and lie inside the recording,
  * directories are searched (below them only with --recursive) and --output-dir mirrors them,
  * standard output holds the transcript alone (progress goes to standard error, --quiet silences it),
  * a 45-minute recording is transcribed in pieces without losing a sentence where they meet, in the memory a
    3-minute recording takes.

usage: transcribe_cli_test.py --ane-dictate PATH [--model DIR] [--keep DIR]

Exits 77 (skipped) without a Cohere CoreML model in --model, or without say/afconvert. Standard library only.
"""

import argparse
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import wave

SKIPPED = 77
SR = 16000
DEFAULT_MODEL = pathlib.Path.home() / "Library/Application Support/ane-dictate/cohere"
SENTENCES = (
    "The quick brown fox jumps over the lazy dog.",
    "Speech recognition on Apple silicon is fast.",
    "Please remember to water the garden tomorrow.",
    "We walked along the river before lunch.",
    "The meeting starts at noon in the large room.",
    "Seven yellow boats crossed the quiet harbor.",
)
KEYWORDS = ("fox", "silicon", "garden", "river", "meeting", "harbor")
_UK_US = {"harbour": "harbor"}
CUE_TIME = r"(\d{2,}):(\d{2}):(\d{2})[,.](\d{3})"


def norm(text: str) -> list[str]:
    return [_UK_US.get(w, w) for w in (re.sub(r"[^a-z0-9']", "", t.lower()) for t in text.split()) if w]


def say_pcm(tmp: pathlib.Path, text: str) -> bytes:
    """The speech of 'text' as mono 16 kHz PCM16."""
    aiff, wav = tmp / "_say.aiff", tmp / "_say.wav"
    safe_text = f" {text}" if text.startswith("-") else text
    subprocess.run(["/usr/bin/say", "-v", "Samantha", "-o", str(aiff), safe_text], check=True)
    subprocess.run(
        ["/usr/bin/afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", str(aiff), str(wav)], check=True
    )
    with wave.open(str(wav), "rb") as w:
        return w.readframes(w.getnframes())


def write_wav(path: pathlib.Path, pcm_parts: list[bytes]) -> float:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        for part in pcm_parts:
            w.writeframes(part)
    return sum(len(p) for p in pcm_parts) / 2 / SR


def afconvert(src: pathlib.Path, dst: pathlib.Path, *fmt: str) -> None:
    subprocess.run(["/usr/bin/afconvert", *fmt, str(src), str(dst)], check=True)


def parse_cues(text: str, sep: str) -> list[tuple[float, float, str]]:
    """(start s, end s, text) of every cue of an SRT (sep ',') or WebVTT (sep '.') document."""
    cues = []
    pattern = re.compile(CUE_TIME + " --> " + CUE_TIME + r"\n((?:.+\n)+)\n")
    for m in pattern.finditer(text):
        if text[m.start(4) - 1] != sep:
            raise AssertionError(f"millisecond separator is not {sep!r}")
        g = [int(x) for x in m.groups()[:8]]
        cues.append(
            (g[0] * 3600 + g[1] * 60 + g[2] + g[3] / 1000, g[4] * 3600 + g[5] * 60 + g[6] + g[7] / 1000, m.group(9))
        )
    return cues


class Checks:
    def __init__(self) -> None:
        self.failed = 0
        self.passed = 0

    def __call__(self, ok: bool, what: str, detail: object = "") -> None:
        if ok:
            self.passed += 1
            return
        self.failed += 1
        print(f"FAIL {what}" + (f": {str(detail)[:600]}" if detail != "" else ""))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ane-dictate", required=True)
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--keep", default=None, help="Keep the audio and the transcripts in this directory")
    args = ap.parse_args()
    model = pathlib.Path(args.model)
    enc_names = ("encoder_s0.mlmodelc", "encoder.mlmodelc", "encoder_t112.mlmodelc", "encoder_s0_t112.mlmodelc")
    coreml_q4 = any((model / "coreml_q4" / n).is_dir() for n in enc_names)
    if not coreml_q4:
        print(f"skipped: no Cohere CoreML Q4 model in {model}")
        return SKIPPED
    if not all(pathlib.Path(p).exists() for p in ("/usr/bin/say", "/usr/bin/afconvert")):
        print("skipped: needs /usr/bin/say and /usr/bin/afconvert")
        return SKIPPED
    backend = "cohere-coreml"
    precision = "q4"
    base = [args.ane_dictate, "transcribe", "--backend", backend, "--precision", precision, "--model", str(model)]

    check = Checks()
    tmp = pathlib.Path(args.keep) if args.keep else pathlib.Path(tempfile.mkdtemp(prefix="ane-transcribe-test-"))
    tmp.mkdir(parents=True, exist_ok=True)
    # Isolate subprocess from host user config/env (~/.config/ane-dictate/config, ANE_DICTATE_*).
    run_env = {k: v for k, v in os.environ.items() if not k.startswith("ANE_DICTATE_")}
    run_env["XDG_CONFIG_HOME"] = str(tmp / "xdg")

    def run(*extra: str, time_it: bool = False) -> subprocess.CompletedProcess:
        cmd = (["/usr/bin/time", "-l"] if time_it else []) + base + [str(e) for e in extra]
        return subprocess.run(cmd, capture_output=True, text=True, env=run_env)
    try:
        speech = [say_pcm(tmp, s) for s in SENTENCES]
        gap = b"\0\0" * int(0.6 * SR)
        clip = tmp / "in"
        (clip / "nested" / "deep").mkdir(parents=True, exist_ok=True)
        mono = clip / "mono.wav"
        seconds = write_wav(mono, [p for s in speech[:3] for p in (s, gap)])
        afconvert(mono, clip / "stereo.wav", "-f", "WAVE", "-d", "LEI16@44100", "-c", "2")
        afconvert(mono, clip / "talk.m4a", "-f", "m4af", "-d", "aac")
        afconvert(mono, clip / "nested" / "lossless.flac", "-f", "flac", "-d", "flac")
        afconvert(mono, clip / "nested" / "deep" / "core.caf", "-f", "caff", "-d", "LEI16@16000")
        afconvert(mono, clip / "nested" / "old.aiff", "-f", "AIFF", "-d", "BEI16@22050")
        files = [
            mono,
            clip / "stereo.wav",
            clip / "talk.m4a",
            clip / "nested" / "lossless.flac",
            clip / "nested" / "deep" / "core.caf",
            clip / "nested" / "old.aiff",
        ]
        mp3 = clip / "nested" / "lossy.mp3"
        if shutil.which("lame"):
            subprocess.run(["lame", "--quiet", str(mono), str(mp3)], check=True)
        elif shutil.which("ffmpeg"):
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(mono), str(mp3)], check=True)
        if mp3.exists():
            files.append(mp3)
        else:
            print("note: neither lame nor ffmpeg is installed, so no MP3 is made to decode")
        (clip / "notes.txt").write_text("not audio\n")

        # Continuous >9.5 s multi-piece utterance with tight 40 ms inter-clause joins (no 0.6 s gaps), verifying
        # interior ANE 8.8 s piece splits never drop the trailing piece when speech begins immediately after the cut.
        tight_gap = b"\0\0" * int(0.04 * SR)
        continuous = tmp / "continuous_multipiece.wav"
        cont_s = write_wav(continuous, [p for s in speech for p in (s, tight_gap)])
        cont_r = run("--format", "txt", "--quiet", continuous)
        cont_words = norm(cont_r.stdout)
        check(
            cont_r.returncode == 0 and cont_s > 9.5 and all(k in cont_words for k in KEYWORDS),
            "continuous >9.5s multi-piece: every clause including the final piece survives tight cuts",
            (cont_s, cont_r.stdout, cont_r.stderr),
        )

        # One file and nothing else: its text on one line, as the command has always printed it.
        plain = run(mono)
        check(
            plain.returncode == 0 and plain.stdout.count("\n") == 1,
            "plain: one line of text",
            plain.stdout + plain.stderr,
        )
        reference = norm(plain.stdout)
        check(all(k in reference for k in KEYWORDS[:3]), "plain: the three sentences", plain.stdout)

        # Every container decodes to the same words (lossy codecs may cost one).
        for f in files:
            r = run("--format", "txt", "--quiet", f)
            words = norm(r.stdout)
            same = sum(a == b for a, b in zip(words, reference, strict=False))
            check(
                r.returncode == 0
                and r.stderr == ""
                and abs(len(words) - len(reference)) <= 1
                and same >= len(reference) - 2,
                f"decode {f.name}: the words of the WAV",
                r.stdout + r.stderr,
            )

        for fmt, sep in (("srt", ","), ("vtt", ".")):
            r = run("--format", fmt, clip / "talk.m4a")
            cues = parse_cues(r.stdout, sep)
            check(r.returncode == 0 and len(cues) >= 3, f"{fmt}: cues", r.stdout + r.stderr)
            ordered = all(a < b for a, b, _ in cues) and all(cues[i][1] <= cues[i + 1][0] for i in range(len(cues) - 1))
            check(
                ordered and cues and cues[-1][1] <= seconds + 0.5,
                f"{fmt}: ordered timestamps inside the recording",
                cues,
            )
            check(all(t.count("\n") <= 2 for _, _, t in cues), f"{fmt}: at most two lines a cue", cues)
            check(
                norm(" ".join(t for _, _, t in cues)) == norm(run("--format", "txt", "-q", clip / "talk.m4a").stdout),
                f"{fmt}: the cues hold the transcript",
            )
            check(
                (r.stdout.startswith("WEBVTT\n\n")) == (fmt == "vtt")
                and (r.stdout.startswith("1\n")) == (fmt == "srt"),
                f"{fmt}: document start",
                r.stdout[:80],
            )
            check(
                "talk.m4a" in r.stderr and "realtime" in r.stderr,
                f"{fmt}: the status line is on standard error",
                r.stderr,
            )

        r = run("--format", "json", clip / "talk.m4a")
        try:
            doc = json.loads(r.stdout)
        except json.JSONDecodeError as error:
            doc = None
            check(False, "json: standard output is one JSON document", f"{error}: {r.stdout[:300]}")
        if doc is not None:
            words = [w for s in doc["segments"] for w in s["words"]]
            check(
                doc["file"] == "talk.m4a" and abs(doc["duration"] - seconds) < 0.2,
                "json: file and duration",
                doc["duration"],
            )
            check(
                doc["text"] == " ".join(s["text"] for s in doc["segments"]) and norm(doc["text"])[:5] == reference[:5],
                "json: text is the segments' text",
            )
            check(
                all(s["text"] == " ".join(w["word"] for w in s["words"]) for s in doc["segments"]),
                "json: segment words",
            )
            times = [t for w in words for t in (w["start"], w["end"])]
            check(
                times == sorted(times) and 0 <= times[0] and times[-1] <= doc["duration"] + 0.5,
                "json: word timestamps in order inside the recording",
                times[:12],
            )
            check(
                all(
                    s["start"] <= s["words"][0]["start"] and s["words"][-1]["end"] <= s["end"] for s in doc["segments"]
                ),
                "json: words lie inside their segment",
            )
            check(
                all(0.0 <= w["confidence"] <= 1.0 for w in words)
                and [s["id"] for s in doc["segments"]] == list(range(len(doc["segments"]))),
                "json: confidences and ids",
            )
            # The second sentence starts where its audio does: behind the first one and its 0.6 s gap.
            first_len = len(speech[0]) / 2 / SR
            second = next((w for w in words if norm(w["word"]) == ["speech"]), None)
            check(
                second is not None and abs(second["start"] - (first_len + 0.6)) < 0.5,
                "json: a word is where it was said",
                (second, first_len + 0.6),
            )

        md = run("--format", "md", "-o", tmp / "talk.md", clip / "talk.m4a")
        text = (tmp / "talk.md").read_text() if (tmp / "talk.md").exists() else ""
        check(
            md.returncode == 0 and md.stdout == "" and text.startswith("# talk.m4a\n\n**[00:00:00]** "),
            "md: --output",
            text[:120] + md.stderr,
        )
        check(not (tmp / "talk.md.part").exists(), "md: no partial file is left")

        # A directory: its own audio files, or with --recursive everything below, mirrored under --output-dir.
        flat = run("--format", "srt", "--output-dir", tmp / "flat", clip)
        got = sorted(p.relative_to(tmp / "flat").as_posix() for p in (tmp / "flat").rglob("*") if p.is_file())
        check(
            flat.returncode == 0 and got == ["mono.srt", "stereo.srt", "talk.srt"],
            "directory: its own audio files",
            got,
        )
        deep = run("--format", "json", "-r", "-q", "--output-dir", tmp / "deep", clip)
        got = sorted(p.relative_to(tmp / "deep").as_posix() for p in (tmp / "deep").rglob("*") if p.is_file())
        want = sorted(f.relative_to(clip).with_suffix(".json").as_posix() for f in files)
        check(
            deep.returncode == 0 and deep.stdout == "" and deep.stderr == "" and got == want,
            "directory: --recursive",
            (got, deep.stderr),
        )
        check(
            all(json.loads((tmp / "deep" / g).read_text())["segments"] for g in got),
            "directory: every transcript is whole",
        )
        several = run("--format", "txt", mono, clip / "talk.m4a")
        check(
            several.returncode == 0 and several.stdout.count("==> ") == 2,
            "several files on standard output: a header each",
            several.stdout,
        )

        # Mistakes: reported before the model is loaded, or without stopping the other recordings.
        (tmp / "broken.mp3").write_text("this is not audio\n")
        for what, r, code in (
            ("a missing file", run(tmp / "nope.wav"), 1),
            ("several subtitle documents on standard output", run("--format", "srt", clip), 1),
            ("--output with several recordings", run("-o", tmp / "x.txt", mono, clip / "talk.m4a"), 1),
            ("an unknown format", run("--format", "docx", mono), 2),
            ("a transcript over a recording", run("--format", "txt", "-o", mono, mono), 1),
            ("no audio in a directory", run(clip / "nested" / "deep" / ".." / ".." / ".." / "flat"), 1),
        ):
            check(
                r.returncode == code and r.stdout == "" and r.stderr.startswith(("ane-dictate: ", "--", "usage")),
                f"error: {what}",
                (r.returncode, r.stdout, r.stderr),
            )
        mixed = run("--format", "txt", "--output-dir", tmp / "mixed", tmp / "broken.mp3", mono)
        check(
            mixed.returncode == 1
            and "broken.mp3" in mixed.stderr
            and (tmp / "mixed" / "mono.txt").is_file()
            and not list((tmp / "mixed").glob("broken*")),
            "error: a broken file fails alone",
            mixed.stderr,
        )

        # Long audio: 45 minutes of the six sentences, each followed by 1.2 s of silence.
        pause = b"\0\0" * int(1.2 * SR)
        rounds = int(45 * 60 / (sum(len(s) for s in speech) / 2 / SR + 6 * 1.2)) + 1
        long_wav, short_wav = tmp / "long.wav", tmp / "short.wav"
        long_s = write_wav(long_wav, [p for _ in range(rounds) for s in speech for p in (s, pause)])
        short_rounds = max(1, round(rounds * 3 / 45))
        write_wav(short_wav, [p for _ in range(short_rounds) for s in speech for p in (s, pause)])
        afconvert(long_wav, tmp / "long.m4a", "-f", "m4af", "-d", "aac")
        afconvert(short_wav, tmp / "short.m4a", "-f", "m4af", "-d", "aac")
        long_wav.unlink()
        short_wav.unlink()
        rss = {}
        for name in ("short", "long"):
            r = run("--format", "json", "-q", "-o", tmp / f"{name}.json", tmp / f"{name}.m4a", time_it=True)
            m = re.search(r"(\d+)\s+maximum resident set size", r.stderr)
            check(r.returncode == 0 and m is not None, f"long audio: {name} run", r.stderr[-400:])
            rss[name] = int(m.group(1)) if m else 0
        doc = json.loads((tmp / "long.json").read_text())
        words = [w for s in doc["segments"] for w in s["words"]]
        times = [t for w in words for t in (w["start"], w["end"])]
        check(
            abs(doc["duration"] - long_s) < 1.0 and long_s > 44 * 60,
            "long audio: the whole recording was read",
            doc["duration"],
        )
        check(
            times == sorted(times) and times[-1] > long_s - 10.0 and times[-1] <= long_s + 0.5,
            "long audio: timestamps rise to the end of the recording",
            times[-4:],
        )
        heard = norm(doc["text"])
        counts = {k: heard.count(k) for k in KEYWORDS}
        # The model mishears a word now and then ("AffleSilicon"); a piece cut in the wrong place loses or doubles more.
        said = rounds * sum(len(norm(s)) for s in SENTENCES)
        check(
            abs(len(heard) - said) <= said // 200 and all(rounds - 6 <= c <= rounds for c in counts.values()),
            f"long audio: the six sentences {rounds} times, none lost or doubled where pieces meet",
            (len(heard), said, counts),
        )
        # The same sentence a period (its audio and 1.2 s) apart, round after round: offsets do not drift.
        period = sum(len(s) for s in speech) / 2 / SR + 6 * 1.2
        foxes = [w["start"] for w in words if norm(w["word"]) == ["fox"]]
        drift = max((abs((b - a) - period) for a, b in zip(foxes, foxes[1:], strict=False)), default=99.0)
        check(
            len(foxes) >= rounds - 2 and drift < 0.5,
            "long audio: timestamps keep step with the audio",
            (len(foxes), drift),
        )
        ratio = rss["long"] / max(rss["short"], 1)
        print(
            f"long audio: {long_s / 60:.1f} min peaks at {rss['long'] / 1e6:.0f} MB resident, "
            f"{short_rounds * period / 60:.1f} min at {rss['short'] / 1e6:.0f} MB ({ratio:.2f}x)"
        )
        check(ratio < 1.25, "long audio: 15 times the audio in the same memory", rss)
    finally:
        if not args.keep:
            shutil.rmtree(tmp, ignore_errors=True)
    print(f"transcribe-cli-test: {check.passed} checks passed, {check.failed} failed ({backend})")
    return 1 if check.failed else 0


if __name__ == "__main__":
    sys.exit(main())
