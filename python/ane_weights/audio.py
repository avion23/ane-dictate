"""Audio I/O, macOS `say` synthesis, and acoustic trigger bank."""

from __future__ import annotations

import math
import subprocess
import wave
from pathlib import Path
from typing import Any

import numpy as np
from scipy import signal

from ane_weights.types import RATE


def read_wav_pcm16(path: str | Path) -> tuple[np.ndarray, int]:
    """Reads a mono PCM16 WAV of any sample rate into float32 [-1, 1]; returns (samples, sample_rate)."""
    p = Path(path)
    with wave.open(str(p), "rb") as w:
        if w.getnchannels() != 1 or w.getsampwidth() != 2:
            raise ValueError(f"{p}: expected mono PCM16 WAV (got ch={w.getnchannels()}, width={w.getsampwidth()})")
        rate = w.getframerate()
        frames = w.readframes(w.getnframes())
        if len(frames) != w.getnframes() * 2:
            raise OSError(f"{p}: truncated PCM16 audio")
        pcm = np.frombuffer(frames, dtype="<i2")
    return pcm.astype(np.float32) / 32768.0, rate


def read_wav_f32(path: str | Path) -> np.ndarray:
    """Reads a 16 kHz mono PCM16 WAV into float32 [-1, 1]."""
    samples, rate = read_wav_pcm16(path)
    if rate != RATE:
        raise ValueError(f"{Path(path)}: expected mono 16 kHz PCM16 WAV (got {rate} Hz)")
    return samples


def write_wav_f32(path: str | Path, samples: np.ndarray) -> None:
    """Writes finite 1D float32 samples [-1, 1] as a mono 16 kHz PCM16 WAV."""
    p = Path(path)
    x = np.asarray(samples, dtype=np.float32)
    if x.ndim != 1:
        raise ValueError(f"{p}: expected 1D mono audio, got shape {x.shape}")
    if not np.isfinite(x).all():
        raise ValueError(f"{p}: refusing to write non-finite samples")
    p.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(np.round(x * 32768.0), -32768, 32767).astype("<i2")
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm.tobytes())


SAY_BIN = "/usr/bin/say"


def installed_say_voices() -> set[str]:
    """Names of the installed macOS `say` voices (first word and full name); empty without `say`."""
    if not Path(SAY_BIN).is_file():
        return set()
    proc = subprocess.run([SAY_BIN, "-v", "?"], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return set()
    voices: set[str] = set()
    for line in proc.stdout.splitlines():
        # Voice names may include the locale in parentheses, e.g. "Daniel (English (UK))".
        head = line.split("#", 1)[0].strip()
        if not head:
            continue
        voices.add(head.split()[0])
        if "(" in head:
            voices.add(head.split("(", 1)[0].strip())
    return voices


def synthesize_say(
    text: str, out_wav: str | Path, voice: str | None = None, rate_wpm: int | None = None
) -> np.ndarray:
    """Uses macOS `say` to generate a 16 kHz mono PCM16 WAV at `out_wav` and returns its float32 samples.

    `voice` and `rate_wpm` (words per minute) default to the system voice and its own rate.
    """
    out_path = Path(out_wav)
    if not str(out_path):
        raise ValueError("synthesize_say requires a non-empty out_wav file path (audible speaker output is forbidden)")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    safe_text = f" {text}" if text.startswith("-") else text
    cmd = [SAY_BIN, "-o", str(out_path), f"--data-format=LEI16@{RATE}"]
    if voice:
        cmd.extend(["-v", voice])
    if rate_wpm is not None:
        cmd.extend(["-r", str(rate_wpm)])
    cmd.append(safe_text)
    if "-o" not in cmd:
        raise RuntimeError("audible /usr/bin/say invocation without -o is forbidden")
    subprocess.run(cmd, check=True)
    return read_wav_f32(out_path)


def pink_noise(rng: np.random.Generator, n: int) -> np.ndarray:
    """Unit-RMS 1/sqrt(f) pink noise of `n` samples at 16 kHz, flat below 20 Hz, as float32 (empty for n <= 0)."""
    if n <= 0:
        return np.empty(0, dtype=np.float32)
    white = rng.standard_normal(n)
    freqs = np.fft.rfftfreq(n, 1.0 / RATE)
    scale = 1.0 / np.maximum(freqs, 20.0) ** 0.5
    pink = np.fft.irfft(np.fft.rfft(white) * scale, n=n)
    pink /= np.sqrt(np.mean(pink**2) + 1e-12)
    return pink.astype(np.float32)


def _taper_edges(y: np.ndarray, taper_s: float) -> np.ndarray:
    """Applies symmetric Hann edge tapering over `taper_s` seconds."""
    n = len(y)
    taper = min(int(taper_s * RATE), n // 4)
    if taper > 1:
        win = np.hanning(2 * taper)
        y[:taper] *= win[:taper]
        y[-taper:] *= win[taper:]
    return y


def _scale_to_rms_dbfs(y: np.ndarray, rms_dbfs: float) -> np.ndarray:
    """Scales waveform `y` to the requested RMS dBFS and returns float32."""
    cur_rms = float(np.sqrt(np.mean(y**2)) + 1e-12)
    target_rms = 10.0 ** (rms_dbfs / 20.0)
    return (y * (target_rms / cur_rms)).astype(np.float32)


def _bandpass_noise(rng: np.random.Generator, n: int, lo_hz: float, hi_hz: float, rms_dbfs: float) -> np.ndarray:
    noise = rng.standard_normal(n).astype(np.float64)
    sos = signal.butter(4, [lo_hz, hi_hz], btype="bandpass", fs=RATE, output="sos")
    y = _taper_edges(signal.sosfiltfilt(sos, noise), 0.02)
    return _scale_to_rms_dbfs(y, rms_dbfs)


def _formant_resonator(x: np.ndarray, freq_hz: float, bw_hz: float) -> np.ndarray:
    r = math.exp(-math.pi * bw_hz / RATE)
    w0 = 2.0 * math.pi * freq_hz / RATE
    b = np.array([1.0 - r], dtype=np.float64)
    a = np.array([1.0, -2.0 * r * math.cos(w0), r * r], dtype=np.float64)
    return signal.lfilter(b, a, x)


def _nasal_hum(f0: float, dur_s: float, rms_dbfs: float) -> np.ndarray:
    n = int(round(dur_s * RATE))
    t = np.arange(n, dtype=np.float64) / RATE
    src = np.zeros(n, dtype=np.float64)
    k = 1
    while k * f0 < 2400.0:
        src += (1.0 / (k**1.1)) * np.sin(2.0 * math.pi * k * f0 * t)
        k += 1
    y = _taper_edges(0.7 * _formant_resonator(src, 280.0, 80.0) + 0.3 * _formant_resonator(src, 950.0, 120.0), 0.03)
    return _scale_to_rms_dbfs(y, rms_dbfs)


def _sigh(rng: np.random.Generator, f_start: float, f_end: float, dur_s: float, rms_dbfs: float) -> np.ndarray:
    n = int(round(dur_s * RATE))
    t = np.arange(n, dtype=np.float64) / RATE
    f_t = np.linspace(f_start, f_end, n)
    phase = 2.0 * math.pi * np.cumsum(f_t) / RATE
    voiced = 0.6 * np.sin(phase) + 0.3 * np.sin(2.0 * phase)
    turbulent = _bandpass_noise(rng, n, 200.0, 1600.0, 0.0).astype(np.float64)
    turbulent /= np.sqrt(np.mean(turbulent**2)) + 1e-12
    env = np.sin(math.pi * t / dur_s) ** 0.8 * np.exp(-1.4 * t / dur_s)
    y = (0.45 * voiced + 0.55 * turbulent) * env
    return _scale_to_rms_dbfs(y, rms_dbfs)


def _glottal_click(dur_ms: float, freq_hz: float, peak_dbfs: float, double_click: bool = False) -> np.ndarray:
    n = int(round(0.35 * RATE))
    y = np.zeros(n, dtype=np.float64)
    burst_len = max(int(round(dur_ms * 1e-3 * RATE)), 32)
    t = np.arange(burst_len, dtype=np.float64) / RATE
    burst = np.sin(2.0 * math.pi * freq_hz * t) * np.exp(-t / (dur_ms * 0.25e-3))
    burst *= np.hanning(burst_len)
    start = int(0.10 * RATE)
    y[start : start + burst_len] += burst
    if double_click:
        start2 = int(0.20 * RATE)
        y[start2 : start2 + burst_len] += 0.8 * burst
    peak = 10.0 ** (peak_dbfs / 20.0)
    return (y * (peak / (np.max(np.abs(y)) + 1e-12))).astype(np.float32)


def _vocal_fry(f0: float, dur_s: float, rms_dbfs: float) -> np.ndarray:
    n = int(round(dur_s * RATE))
    period = max(int(round(RATE / f0)), 4)
    impulses = np.zeros(n, dtype=np.float64)
    impulses[::period] = 1.0
    y = _taper_edges(
        0.65 * _formant_resonator(impulses, 350.0, 110.0) + 0.35 * _formant_resonator(impulses, 1100.0, 160.0),
        0.02,
    )
    return _scale_to_rms_dbfs(y, rms_dbfs)


def _hvac_pink(rng: np.random.Generator, dur_s: float, rms_dbfs: float) -> np.ndarray:
    n = int(round(dur_s * RATE))
    t = np.arange(n, dtype=np.float64) / RATE
    hum = (
        0.55 * np.sin(2.0 * math.pi * 60.0 * t)
        + 0.25 * np.sin(2.0 * math.pi * 120.0 * t)
        + 0.1 * np.sin(2.0 * math.pi * 180.0 * t)
    )
    y = 0.5 * hum + 0.5 * pink_noise(rng, n)
    return _scale_to_rms_dbfs(y, rms_dbfs)


def build_acoustic_trigger_bank(seed: int = 42) -> list[dict[str, Any]]:
    """Builds 30 controlled non-speech acoustic triggers at 16 kHz."""
    rng = np.random.default_rng(seed)
    bank: list[dict[str, Any]] = []

    def add(name: str, category: str, audio: np.ndarray, meta: dict[str, Any]) -> None:
        bank.append({"name": name, "category": category, "audio": audio, "meta": meta})

    breath_specs = (
        (120, 900, -35, 0.30),
        (120, 900, -28, 0.50),
        (120, 900, -22, 0.80),
        (120, 900, -18, 0.50),
        (150, 1500, -35, 0.40),
        (150, 1500, -26, 0.60),
        (150, 1500, -18, 0.80),
        (200, 2200, -22, 0.50),
    )
    for lo, hi, db, dur in breath_specs:
        add(
            f"breath_{lo}_{hi}hz_{db}db_{int(dur * 1000)}ms",
            "breath_inhalation",
            _bandpass_noise(rng, int(round(dur * RATE)), lo, hi, db),
            {"band_hz": [lo, hi], "dbfs": db, "dur_s": dur},
        )

    for f0 in (110, 140, 180):
        for db, dur in ((-26, 0.50), (-18, 0.70)):
            add(
                f"nasal_hum_{f0}hz_{db}db_{int(dur * 1000)}ms",
                "nasal_hum",
                _nasal_hum(f0, dur, db),
                {"f0_hz": f0, "formants_hz": [280, 950], "dbfs": db, "dur_s": dur},
            )

    for idx, (f0, f1, db, dur) in enumerate(
        ((220, 110, -28, 0.65), (220, 110, -20, 0.80), (180, 90, -26, 0.60), (160, 85, -18, 0.75))
    ):
        add(
            f"sigh_{idx}_{f0}to{f1}hz_{db}db",
            "sigh",
            _sigh(rng, f0, f1, dur, db),
            {"pitch_sweep_hz": [f0, f1], "dbfs": db, "dur_s": dur},
        )

    click_specs = (
        (12, 1200, -24, False),
        (25, 1800, -16, False),
        (18, 1500, -18, True),
        (30, 950, -20, True),
    )
    for dur_ms, f_hz, db, dbl in click_specs:
        add(
            f"click_{int(dur_ms)}ms_{f_hz}hz_{db}db{'_dbl' if dbl else ''}",
            "glottal_click",
            _glottal_click(dur_ms, f_hz, db, dbl),
            {"burst_ms": dur_ms, "freq_hz": f_hz, "peak_dbfs": db, "double": dbl},
        )

    for f0, db, dur in ((45, -28, 0.55), (55, -20, 0.60), (65, -24, 0.50), (75, -18, 0.70)):
        add(
            f"vocal_fry_{f0}hz_{db}db",
            "vocal_fry",
            _vocal_fry(f0, dur, db),
            {"f0_hz": f0, "dbfs": db, "dur_s": dur},
        )

    for db in (-45, -35, -25, -18):
        add(
            f"hvac_60hz_pink_{db}db",
            "hvac_pink",
            _hvac_pink(rng, 0.80, db),
            {"dbfs": db, "dur_s": 0.80},
        )

    return bank


__all__ = [
    "SAY_BIN",
    "_bandpass_noise",
    "_formant_resonator",
    "_glottal_click",
    "_hvac_pink",
    "_nasal_hum",
    "_sigh",
    "_vocal_fry",
    "build_acoustic_trigger_bank",
    "installed_say_voices",
    "pink_noise",
    "read_wav_f32",
    "read_wav_pcm16",
    "synthesize_say",
    "write_wav_f32",
]
