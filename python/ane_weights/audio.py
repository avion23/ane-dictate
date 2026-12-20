"""Audio I/O, Slaney log-mel preprocessor, acoustic trigger bank, and M2 stress clips."""

from __future__ import annotations

import json
import math
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Any

import numpy as np
from scipy import signal

from ane_weights.types import (
    BINS,
    HOP,
    LOG_GUARD,
    MELS,
    N_FFT,
    NORM_EPS,
    PREEMPHASIS,
    RATE,
    WINDOW,
    MagMode,
)


def _slaney_edges_hz() -> np.ndarray:
    """Computes the MELS + 2 Slaney mel filter edge frequencies in Hz."""
    sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / sp
    log_step = math.log(6.4) / 27.0

    def to_mel(hz: float) -> float:
        return min_log_mel + math.log(hz / min_log_hz) / log_step if hz >= min_log_hz else hz / sp

    def to_hz(m: float) -> float:
        return min_log_hz * math.exp(log_step * (m - min_log_mel)) if m >= min_log_mel else sp * m

    top = to_mel(8000.0)
    step = top / (MELS + 1)
    return np.array([to_hz(top if i == MELS + 1 else i * step) for i in range(MELS + 2)], dtype=np.float64)


def slaney_filterbank() -> np.ndarray:
    """Librosa Slaney mel filterbank [128, 257] matching src/asr/parakeet/common.cpp."""
    edges = _slaney_edges_hz()
    freqs = np.arange(BINS, dtype=np.float64) * (16000.0 / N_FFT)
    bank = np.zeros((MELS, BINS), dtype=np.float32)
    for m in range(MELS):
        lo, mid, hi = edges[m], edges[m + 1], edges[m + 2]
        rising = (freqs - lo) / (mid - lo)
        falling = (hi - freqs) / (hi - mid)
        # common.cpp rounds the triangle weight to FP32 before applying the Slaney area normalization.
        w = np.maximum(0.0, np.minimum(rising, falling)).astype(np.float32).astype(np.float64)
        bank[m] = (w * (2.0 / (hi - lo))).astype(np.float32)
    return bank


def slaney_center_freqs() -> np.ndarray:
    """Center frequency (Hz) for each of the 128 Slaney mel bins."""
    return _slaney_edges_hz()[1:-1].copy()


def hann_window() -> np.ndarray:
    """Periodic Hann window of 400 samples zero-padded to 512."""
    w = np.zeros(N_FFT, dtype=np.float32)
    idx = np.arange(WINDOW, dtype=np.float64)
    w[:WINDOW] = (0.5 - 0.5 * np.cos(2.0 * math.pi * idx / WINDOW)).astype(np.float32)
    return w


def compute_mel(
    samples: np.ndarray,
    filterbank: np.ndarray | None = None,
    win: np.ndarray | None = None,
    mag_mode: MagMode | str = MagMode.L2,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Normalized log-mel [1, frames, 128] float32 plus raw log-mel diagnostics.

    mag_mode='l2' uses re^2 + im^2 (NeMo standard); 'l1' uses (|re| + |im|)^2 (parakeet_mlx.cpp).
    """
    mode = mag_mode if isinstance(mag_mode, MagMode) else MagMode(mag_mode)
    x = np.asarray(samples, dtype=np.float32)
    if x.ndim != 1:
        raise ValueError(f"Expected mono samples [n], got shape {x.shape}")
    n = len(x)
    pad = N_FFT // 2
    if n <= pad:
        raise ValueError(f"Audio clip length {n} <= pad {pad}")
    if not np.all(np.isfinite(x)):
        raise ValueError("Audio samples must be finite")
    if filterbank is None:
        filterbank = slaney_filterbank()
    if win is None:
        win = hann_window()

    frames = (n + 2 * pad - WINDOW + HOP) // HOP
    total = max(n + 2 * pad, (frames - 1) * HOP + N_FFT)
    padded = np.zeros(total, dtype=np.float32)
    pre = np.empty(n, dtype=np.float32)
    pre[0] = x[0]
    pre[1:] = x[1:] - PREEMPHASIS * x[:-1]
    padded[: n + 2 * pad] = np.pad(pre, (pad, pad), mode="reflect")

    idx = np.arange(frames)[:, None] * HOP + np.arange(N_FFT)[None, :]
    framed = padded[idx] * win[None, :]
    spec = np.fft.rfft(framed, n=N_FFT, axis=-1)
    if mode is MagMode.L2:
        mag = (spec.real**2 + spec.imag**2).astype(np.float32)
    elif mode is MagMode.L1:
        mag = ((np.abs(spec.real) + np.abs(spec.imag)) ** 2).astype(np.float32)
    else:
        raise ValueError(f"Unknown mag_mode: {mode}")

    mel_raw = filterbank @ mag.T  # [128, frames]
    log_mel = np.log(mel_raw + LOG_GUARD)
    # common.cpp: FP32 mean, variance accumulated in double around that mean, std rounded back to FP32.
    mean = np.mean(log_mel, axis=1, keepdims=True, dtype=np.float32)
    dev = log_mel.astype(np.float64) - mean.astype(np.float64)
    std = np.sqrt(np.mean(dev * dev, axis=1, keepdims=True).astype(np.float32))
    inv_std = np.float32(1.0) / (std + np.float32(NORM_EPS))
    norm_mel = ((log_mel - mean) * inv_std).T[None, ...].astype(np.float32)
    diag = {
        "log_mel": log_mel,
        "mean": mean[:, 0],
        "std": std[:, 0],
    }
    return norm_mel, diag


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


# RMS level of the quiet-speech copies used for training augmentation and evaluation: 0.0025 full scale, a
# soft-spoken talker on a laptop microphone.
QUIET_SPEECH_RMS_DBFS: float = -52.0


def quiet_speech_copy(audio: np.ndarray, rms_dbfs: float = QUIET_SPEECH_RMS_DBFS) -> np.ndarray:
    """A copy of `audio` scaled to `rms_dbfs` RMS (float32); digital silence stays silence."""
    return _scale_to_rms_dbfs(np.asarray(audio, dtype=np.float32), rms_dbfs)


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


def embed_in_cold_window(
    trigger: np.ndarray,
    rng: np.random.Generator,
    window_s: float = 0.8,
) -> tuple[np.ndarray, int, int]:
    """Places trigger inside an isolated 0.8 s cold-start window with -72 dBFS mic floor."""
    win_n = int(round(window_s * RATE))
    floor = (rng.standard_normal(win_n) * (10.0 ** (-72.0 / 20.0))).astype(np.float32)
    if len(trigger) >= win_n:
        return trigger[:win_n].copy(), 0, win_n
    start = win_n - len(trigger)
    buf = floor.copy()
    buf[start:] += trigger
    return buf, start, win_n


def build_stress_audio_clips(human_dir: str | Path | None = None) -> list[dict[str, Any]]:
    """Loads real LibriSpeech clips (if present) plus 0 dBFS speech and hard-clipped / impulsive stress audio."""
    clips: list[dict[str, Any]] = []
    if human_dir is not None:
        base_dir = Path(human_dir)
        manifest_path = base_dir / "manifest.json"
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text("utf-8"))
            for entry in manifest:
                wav_path = Path(entry["wav"])
                if not wav_path.is_absolute() and not wav_path.is_file():
                    wav_path = base_dir / wav_path
                clips.append(
                    {
                        "id": entry["id"],
                        "category": "librispeech_human",
                        "audio": read_wav_f32(wav_path),
                    }
                )

    with tempfile.TemporaryDirectory() as tmpdir:
        base_speech = synthesize_say(
            "Testing zero decibel full scale speech and hard clipped digital impulses across all layers.",
            Path(tmpdir) / "fullscale.wav",
        )
    peak = max(float(np.max(np.abs(base_speech))), 1e-9)
    full_0db = (base_speech / peak).astype(np.float32)
    clips.append({"id": "stress_0dbfs_speech", "category": "stress_0dbfs_speech", "audio": full_0db})

    clipped = np.clip(full_0db * 16.0, -1.0, 1.0).astype(np.float32)
    if len(clipped) > 1200:
        clipped[800:1000] = np.where(np.arange(200) % 2 == 0, 1.0, -1.0).astype(np.float32)
    for pos in (1600, 3200, 4800, 8000):
        if pos + 2 < len(clipped):
            clipped[pos] = 1.0
            clipped[pos + 1] = -1.0
    clips.append({"id": "stress_0dbfs_clipped_impulse", "category": "stress_0dbfs_clipped_impulse", "audio": clipped})

    spike = np.zeros(32000, dtype=np.float32)
    spike[8000] = 1.0
    spike[8001] = -1.0
    spike[16000:16010] = 1.0
    clips.append({"id": "stress_0dbfs_spike_silence", "category": "stress_0dbfs_clipped_impulse", "audio": spike})
    return clips


__all__ = [
    "QUIET_SPEECH_RMS_DBFS",
    "SAY_BIN",
    "_bandpass_noise",
    "_formant_resonator",
    "_glottal_click",
    "_hvac_pink",
    "_nasal_hum",
    "_sigh",
    "_vocal_fry",
    "build_acoustic_trigger_bank",
    "build_stress_audio_clips",
    "compute_mel",
    "embed_in_cold_window",
    "hann_window",
    "installed_say_voices",
    "pink_noise",
    "quiet_speech_copy",
    "read_wav_f32",
    "read_wav_pcm16",
    "slaney_center_freqs",
    "slaney_filterbank",
    "synthesize_say",
    "write_wav_f32",
]
