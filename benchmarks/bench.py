#!/usr/bin/env python3
"""Reproducible end-to-end benchmark & verification suite for ane-dictate.

Generates deterministic 16 kHz mono WAVs using macOS `say` + `afconvert` (zero binary assets needed in git),
launches a headless `ane-dictate serve --no-hotkey` daemon, verifies transcript sanity and silence rejection,
and prints a Markdown table of load time, warm median latency, RTF, peak memory footprint, and max RSS.

Usage:
  python3 benchmarks/bench.py [--binary PATH] [--backend parakeet-ane|parakeet-mlx|whistle] [--precision q8|fp16|q4] [--runs 10]
"""
import argparse
import os
import random
import re
import shutil
import signal
import socket
import statistics
import struct
import subprocess
import sys
import tempfile
import time

CLIPS = [
    ("short_en", "The quick brown fox jumps over the lazy dog. Speech recognition on Apple silicon is fast."),
    ("long_en",
     "The quick brown fox jumped over the lazy dog. Speech recognition on Apple silicon is fast and efficient. "
     "Today we are testing a longer recording to measure how the encoder and transducer decoder scale across "
     "continuous speech. The weather is nice, the coffee is warm, and the train leaves at half past nine."),
]
TIMING = re.compile(r"file ([\d.]+) s in \d+ chunk\(s\): ([\d.]+) ms \(frontend ([\d.]+), (\w+) ([\d.]+), decoder ([\d.]+)\)")


def chip_name():
    out = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True)
    return out.stdout.strip() or "Apple silicon"


def synth_wav(path, text):
    aiff = path + ".aiff"
    subprocess.run(["/usr/bin/say", "-o", aiff, text], check=True)
    subprocess.run(["/usr/bin/afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", aiff, path], check=True)
    os.remove(aiff)


def write_noise_wav(path, seconds=2.0, rms=0.005):
    rng = random.Random(42)
    pcm = [max(-32768, min(32767, int(rng.gauss(0.0, rms) * 32767))) for _ in range(int(16000 * seconds))]
    data = struct.pack(f"<{len(pcm)}h", *pcm)
    fmt = struct.pack("<HHIIHH", 1, 1, 16000, 32000, 2, 16)
    with open(path, "wb") as f:
        f.write(b"RIFF" + struct.pack("<I", 4 + 8 + len(fmt) + 8 + len(data)) + b"WAVE")
        f.write(b"fmt " + struct.pack("<I", len(fmt)) + fmt)
        f.write(b"data" + struct.pack("<I", len(data)) + data)


def ask(sock, line):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.connect(sock)
        s.sendall(line.encode() + b"\n")
        reply = b""
        while not reply.endswith(b"\n"):
            chunk = s.recv(65536)
            if not chunk:
                break
            reply += chunk
    return reply.decode().rstrip("\n")


def bench_one(binary, backend, precision, model, wav, warmups, runs):
    with tempfile.TemporaryDirectory() as tmp:
        sock, log_path = os.path.join(tmp, "s.sock"), os.path.join(tmp, "log")
        cmd = ["/usr/bin/time", "-l", binary, "serve", "--no-hotkey", "--backend", backend, "--socket", sock]
        if backend != "whistle":
            cmd += ["--precision", precision]
        if model:
            cmd += ["--model", model]
        with open(log_path, "w") as log:
            proc = subprocess.Popen(cmd, stderr=log, stdout=subprocess.DEVNULL)
        try:
            for _ in range(1200):
                if os.path.exists(sock):
                    break
                if proc.poll() is not None:
                    raise RuntimeError(open(log_path).read())
                time.sleep(0.05)
            outputs = [ask(sock, f"TRANSCRIBE {wav} auto") for _ in range(warmups + runs)]
        finally:
            children = subprocess.run(["pgrep", "-P", str(proc.pid)], capture_output=True, text=True).stdout.split()
            for pid in children:
                os.kill(int(pid), signal.SIGTERM)
            proc.wait()
        log = open(log_path).read()
    matches = [m.groups() for m in TIMING.finditer(log)][warmups:]
    assert len(matches) == runs, log
    audio_s = float(matches[0][0])
    device = matches[0][3]
    totals = [float(m[1]) for m in matches]
    fronts = [float(m[2]) for m in matches]
    encs = [float(m[4]) for m in matches]
    decs = [float(m[5]) for m in matches]
    return {
        "audio_s": audio_s,
        "device": device,
        "frontend": statistics.median(fronts),
        "encoder": statistics.median(encs),
        "decoder": statistics.median(decs),
        "total": statistics.median(totals),
        "load_ms": float(re.search(r"loaded in (\d+) ms", log).group(1)),
        "peak_mb": int(re.search(r"(\d+)\s+peak memory footprint", log).group(1)) / 2**20,
        "rss_mb": int(re.search(r"(\d+)\s+maximum resident set size", log).group(1)) / 2**20,
        "text": outputs[-1],
    }


def main():
    ap = argparse.ArgumentParser(description="End-to-end benchmark for ane-dictate")
    ap.add_argument("--binary", default=shutil.which("ane-dictate") or "./build/ane-dictate")
    ap.add_argument("--backend", choices=["parakeet-ane", "parakeet-mlx", "whistle"], default="parakeet-ane")
    ap.add_argument("--precision", choices=["q8", "fp16", "q4"], default="q8")
    ap.add_argument("--model", default=None)
    ap.add_argument("--warmups", type=int, default=2)
    ap.add_argument("--runs", type=int, default=10)
    args = ap.parse_args()

    if not os.path.exists(args.binary):
        sys.exit(f"binary not found: {args.binary}")

    label = f"{args.backend} ({args.precision})" if args.backend != "whistle" else args.backend
    print(f"Hardware: {chip_name()} | Backend: {label} | Median of {args.runs} warm runs\n")
    print("| Clip | Audio | Frontend | Encoder | Decoder | Total | RTF | Load | Peak MB | RSS MB |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    with tempfile.TemporaryDirectory() as tmp:
        for name, phrase in CLIPS:
            wav = os.path.join(tmp, f"{name}.wav")
            synth_wav(wav, phrase)
            r = bench_one(args.binary, args.backend, args.precision, args.model, wav, args.warmups, args.runs)
            assert r["text"].startswith("OK ") and len(r["text"]) > 20, f"{name}: bad output: {r['text']}"
            rtf = (r["total"] / 1000.0) / r["audio_s"]
            print(f"| `{name}` | {r['audio_s']:.2f} s | {r['frontend']:.2f} ms | "
                  f"{r['encoder']:.2f} ms ({r['device']}) | {r['decoder']:.2f} ms | "
                  f"**{r['total']:.2f} ms** | {rtf:.4f}× | {r['load_ms']:.0f} ms | "
                  f"{r['peak_mb']:.0f} | {r['rss_mb']:.0f} |", flush=True)

        noise = os.path.join(tmp, "room_noise.wav")
        write_noise_wav(noise, seconds=2.0, rms=0.005)
        r = bench_one(args.binary, args.backend, args.precision, args.model, noise, 1, 1)
        assert r["text"].strip() == "OK", f"room noise hallucinated: {r['text']!r}"
        print("\nRoom-noise check (-46 dBFS): PASS (empty output, zero hallucinations)")


if __name__ == "__main__":
    main()
