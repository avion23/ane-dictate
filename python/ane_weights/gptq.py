"""Activation-covariance (Sigma_X) GPTQ quantization for Parakeet CoreML q4 (4-bit LUT) & q8 (INT8)."""

from __future__ import annotations

import json
import math
import subprocess
import tempfile
from collections.abc import Sequence
from functools import partial
from pathlib import Path
from typing import Literal

import mlx.core as mx
import numpy as np
from scipy.io import wavfile as scipy_wavfile
from scipy.linalg import solve_triangular
from scipy.signal import butter, fftconvolve, resample_poly, sosfilt

from ane_weights.audio import compute_mel, read_wav_f32
from ane_weights.geometry import ane_q8_row_rel_l2
from ane_weights.parakeet_ref import (
    ParakeetMLX,
    _dw_conv1d,
    _guarded_layer_norm,
    _layer_norm,
    _rel_shift,
    _silu,
    relative_positions_mlx,
)
from ane_weights.policy import (
    FP16_MAX,
    LINEAR2_PRE_SCALE,
    LN_EPS_FP16,
    Q4_OUTLIER_UNI_REL,
    Q8_FP16_SCALE_FLOOR,
    Q8_INT8_MAX,
    Q8_OUTLIER_REL_L2,
    LnGuard,
    ane_linear_mul_scale,
    encoder_layer_prefix,
    is_ane_forced_fp16_linear,
    ln_is_guarded,
)
from ane_weights.types import D_MODEL, HEAD_DIM, HEADS, LAYERS, RATE, MagMode

_MANIFEST_SUFFIXES = (".json", ".jsonl")

# CoreML linear op suffix -> FastConformer module(s) stacked row-wise into that op's weight matrix.
_LINEAR_OP_MODULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("ff1_up", ("feed_forward1.linear1",)),
    ("ff1_down", ("feed_forward1.linear2",)),
    ("qkv", ("self_attn.linear_q", "self_attn.linear_k", "self_attn.linear_v")),
    ("att_out", ("self_attn.linear_out",)),
    ("pw1", ("conv.pointwise_conv1",)),
    ("pw2", ("conv.pointwise_conv2",)),
    ("ff2_up", ("feed_forward2.linear1",)),
    ("ff2_down", ("feed_forward2.linear2",)),
)
# Layers whose linears never go below Q8 in q4 mode: the first block and the last two before joint.enc.
_Q4_PROTECTED_LAYERS = frozenset({0, LAYERS - 2, LAYERS - 1})

# Disjoint calibration prompts (zero overlap with benchmarks/eval_quality.py, benchmarks/bench.py, or LibriSpeech).
CALIBRATION_PROMPTS: tuple[tuple[str, int, str], ...] = (
    (
        "Samantha",
        175,
        "Astronomers cataloged forty two distant galaxies using the new infrared spectrograph last Tuesday.",
    ),
    (
        "Daniel",
        165,
        "Please verify that the copper manifold pressure remains steady between eighteen and twenty four kilopascals.",
    ),
    (
        "Karen",
        185,
        "Fresh sourdough starter requires equal weights of warm water and stone ground rye flour.",
    ),
    (
        "Moira",
        170,
        "During winter storms, coastal ferries depart forty minutes earlier than the posted timetable.",
    ),
    (
        "Rishi",
        180,
        "The compiler rejected three nested templates because an explicit specialization was missing.",
    ),
    (
        "Tessa",
        160,
        "Orchestra rehearsals move to auditorium four while technicians calibrate the overhead microphones.",
    ),
    (
        "Samantha",
        195,
        "Quarterly inventory audits showed nineteen percent fewer damaged cartons across all regional warehouses.",
    ),
    (
        "Daniel",
        155,
        "Botanists collected alpine moss samples near timberline before the autumn frost arrived.",
    ),
    (
        "Karen",
        170,
        "Remember to export the calibration manifest after checking every sensor offset against reference.",
    ),
    (
        "Moira",
        190,
        "Submarine fiber optic cables carry ninety eight percent of intercontinental internet traffic.",
    ),
    (
        "Rishi",
        165,
        "Adding a pinch of toasted coriander seeds transforms simple lentil soup into something memorable.",
    ),
    (
        "Tessa",
        180,
        "Architects reinforced the timber bridge trusses using laminated oak beams and bronze bolts.",
    ),
    (
        "Samantha",
        160,
        "Could you schedule maintenance for the backup generator on Thursday afternoon around three fifteen?",
    ),
    (
        "Daniel",
        195,
        "Hydrologists tracked snowmelt runoff across seven mountain watersheds from April through July.",
    ),
    (
        "Karen",
        175,
        "Every battery cell passed thermal cycling at minus ten degrees without measurable capacity fade.",
    ),
    (
        "Moira",
        155,
        "Jazz saxophonists often practice arpeggios slowly before attempting rapid harmonic substitutions.",
    ),
    (
        "Rishi",
        185,
        "Please archive the raw telemetry logs separately from the summary spreadsheets on the server.",
    ),
    (
        "Tessa",
        170,
        "Migratory sandhill cranes gather along shallow riverbanks every spring for nearly three weeks.",
    ),
    (
        "Samantha",
        180,
        "Careful Cholesky factorization avoids inverting ill conditioned covariance matrices directly.",
    ),
    (
        "Daniel",
        175,
        "Train conductors announced a brief platform change for commuters traveling toward Edinburgh.",
    ),
)


def _installed_say_voices() -> set[str]:
    proc = subprocess.run(["/usr/bin/say", "-v", "?"], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return set()
    voices: set[str] = set()
    for line in proc.stdout.splitlines():
        if not line.strip():
            continue
        # Voice names may include locale in parens, e.g. "Daniel (English (UK))".
        head = line.split("#", 1)[0].strip()
        if not head:
            continue
        tokens = head.split()
        if tokens:
            voices.add(tokens[0])
            if "(" in head:
                voices.add(head.split("(", 1)[0].strip())
    return voices


def _synth_say_wav(path: Path, text: str, voice: str | None, rate: int) -> np.ndarray:
    aiff = path.with_suffix(".aiff")
    cmd = ["/usr/bin/say", "-r", str(rate), "-o", str(aiff)]
    if voice:
        cmd.extend(["-v", voice])
    cmd.append(text)
    subprocess.run(cmd, check=True)
    subprocess.run(
        ["/usr/bin/afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", str(aiff), str(path)],
        check=True,
    )
    aiff.unlink(missing_ok=True)
    return read_wav_f32(path)


def _pink_noise(rng: np.random.Generator, n: int) -> np.ndarray:
    white = rng.standard_normal(n)
    freqs = np.fft.rfftfreq(n, 1.0 / RATE)
    scale = 1.0 / np.maximum(freqs, 20.0) ** 0.5
    pink = np.fft.irfft(np.fft.rfft(white) * scale, n=n)
    pink /= np.sqrt(np.mean(pink**2) + 1e-12)
    return pink.astype(np.float32)


def _disturb_clip(rng: np.random.Generator, x: np.ndarray, idx: int) -> np.ndarray:
    """Applies diverse acoustic conditions (clean, SNR 14dB noise, light reverb, quiet scaling)."""
    mode = idx % 4
    if mode == 0:
        pad = 0.002 * _pink_noise(rng, int(0.25 * RATE))
        return np.concatenate([pad, x, pad]).astype(np.float32)
    if mode == 1:
        sig_rms = float(np.sqrt(np.mean(x**2) + 1e-12))
        t = np.arange(len(x), dtype=np.float32) / RATE
        noise = 0.85 * _pink_noise(rng, len(x)) + 0.15 * np.sin(2.0 * math.pi * 60.0 * t).astype(np.float32)
        n_rms = float(np.sqrt(np.mean(noise**2) + 1e-12))
        target_n_rms = sig_rms / (10.0 ** (14.0 / 20.0))
        return np.clip(x + noise * (target_n_rms / n_rms), -0.98, 0.98).astype(np.float32)
    if mode == 2:
        n_ir = int(0.35 * RATE)
        t = np.arange(n_ir, dtype=np.float32) / RATE
        ir = np.zeros(n_ir, dtype=np.float32)
        ir[0] = 1.0
        for d_ms, amp in ((13, 0.30), (27, 0.20), (41, 0.12)):
            ir[int(d_ms * RATE / 1000)] += amp
        ir[int(0.02 * RATE) :] += 0.10 * rng.standard_normal(n_ir - int(0.02 * RATE)).astype(np.float32) * np.exp(
            -6.9078 * t[int(0.02 * RATE) :] / 0.35
        )
        y = fftconvolve(x, ir, mode="full")[: len(x)].astype(np.float32)
        y *= float(np.sqrt(np.mean(x**2) + 1e-12) / np.sqrt(np.mean(y**2) + 1e-12))
        return np.clip(y, -0.98, 0.98).astype(np.float32)
    # Quiet / bandlimited phone-like speaker
    sos = butter(2, [180.0, 5500.0], btype="bandpass", fs=RATE, output="sos")
    y = sosfilt(sos, x).astype(np.float32)
    return (y * 0.35).astype(np.float32)


def generate_calibration_clips(
    calib_dir: Path | None = None,
    *,
    num_clips: int = 20,
    seed: int = 20261204,
) -> list[np.ndarray]:
    """Synthesizes disjoint 16 kHz mono speech + disturbed calibration clips via macOS `say` + `afconvert`."""
    rng = np.random.default_rng(seed)
    installed = _installed_say_voices()
    clips: list[np.ndarray] = []

    def _run(work_dir: Path) -> None:
        prompts = CALIBRATION_PROMPTS[:num_clips]
        for idx, (voice, rate, text) in enumerate(prompts):
            wav_path = work_dir / f"calib_{idx:02d}.wav"
            chosen_voice = voice if (not installed or voice in installed) else None
            raw = _synth_say_wav(wav_path, text, chosen_voice, rate)
            clips.append(_disturb_clip(rng, raw, idx))

    if calib_dir is not None:
        calib_dir.mkdir(parents=True, exist_ok=True)
        _run(calib_dir)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            _run(Path(tmp))
    return clips


def read_audio_16k_f32(path: str | Path) -> np.ndarray:
    """Reads a WAV file into finite 16 kHz mono float32 samples, resampling/downmixing if needed."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Missing audio file: {p}")
    try:
        samples = read_wav_f32(p)
    except (ValueError, EOFError):
        sr, data = scipy_wavfile.read(str(p))
        arr = np.asarray(data)
        if np.issubdtype(arr.dtype, np.integer):
            info = np.iinfo(arr.dtype)
            scale = float(max(abs(info.min), abs(info.max)))
            if arr.dtype == np.uint8:
                arr = (arr.astype(np.float32) - 128.0) / 128.0
            else:
                arr = arr.astype(np.float32) / scale
        else:
            arr = arr.astype(np.float32)
        if arr.ndim == 2:
            arr = np.mean(arr, axis=1, dtype=np.float32)
        elif arr.ndim != 1:
            raise ValueError(f"{p}: expected 1D mono or 2D multi-channel WAV, got shape {arr.shape}") from None
        if sr <= 0:
            raise ValueError(f"{p}: invalid sample rate {sr}") from None
        if sr != RATE:
            g = math.gcd(int(sr), RATE)
            arr = resample_poly(arr.astype(np.float64), RATE // g, int(sr) // g).astype(np.float32)
        samples = arr
    if samples.size == 0 or not np.all(np.isfinite(samples)):
        raise ValueError(f"{p}: audio samples are empty or non-finite")
    return np.ascontiguousarray(samples, dtype=np.float32)


def resolve_manifest_wav_paths(manifest_path: Path) -> list[Path]:
    """Parses a JSON or JSONL corpus manifest and resolves audio WAV paths."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest file: {manifest_path}")
    text = manifest_path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"{manifest_path}: empty manifest")
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        entries = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        if isinstance(parsed, dict):
            for key in ("clips", "items", "entries", "samples", "data", "utterances"):
                if isinstance(parsed.get(key), list):
                    entries = parsed[key]
                    break
            else:
                raise ValueError(f"{manifest_path}: unsupported dict manifest keys {sorted(parsed)}")
        elif isinstance(parsed, list):
            entries = parsed
        else:
            raise ValueError(f"{manifest_path}: expected JSON list or dict wrapper")

    base_dir = manifest_path.parent
    wav_paths: list[Path] = []
    for idx, entry in enumerate(entries):
        if isinstance(entry, str):
            raw_wav = entry
        elif isinstance(entry, dict):
            raw_wav = None
            for k in ("wav", "audio", "path", "file", "wav_path", "audio_path"):
                if entry.get(k):
                    raw_wav = str(entry[k])
                    break
            if raw_wav is None:
                raise ValueError(f"{manifest_path}: entry {idx} missing audio path key")
        else:
            raise ValueError(f"{manifest_path}: entry {idx} has unsupported type {type(entry).__name__}")
        p = Path(raw_wav)
        if not p.is_absolute():
            rel = base_dir / p
            p = rel if rel.exists() else p
        if not p.is_file():
            raise FileNotFoundError(f"{manifest_path}: missing referenced WAV {p}")
        wav_paths.append(p)
    if not wav_paths:
        raise ValueError(f"{manifest_path}: manifest contains no WAV entries")
    return wav_paths


def discover_wav_paths(source: Path) -> list[Path]:
    """Discovers WAV paths from a manifest.json file, directory with manifest.json, or .wav tree."""
    suffix = source.suffix.lower()
    if source.is_file():
        if suffix in _MANIFEST_SUFFIXES:
            return resolve_manifest_wav_paths(source)
        if suffix == ".wav":
            return [source]
        raise ValueError(f"{source}: expected .wav or manifest .json/.jsonl file")
    if not source.is_dir():
        # A path that names a manifest or clip must exist; only a missing directory means "no corpus yet".
        if suffix in _MANIFEST_SUFFIXES or suffix == ".wav":
            raise FileNotFoundError(f"Missing corpus file: {source}")
        return []
    manifest_path = source / "manifest.json"
    if manifest_path.is_file():
        return resolve_manifest_wav_paths(manifest_path)
    wavs = sorted(source.glob("*.wav"))
    if wavs:
        return wavs
    return sorted(source.rglob("*.wav"))


def load_calibration_clips(
    calib_dir: Path | None = None,
    calib_clips: Sequence[Path] | None = None,
    *,
    num_clips: int = 20,
) -> list[np.ndarray]:
    """Loads WAV calibration clips from explicit paths, manifest.json, or a .wav tree, synthesizing if empty."""
    if calib_clips:
        return [read_audio_16k_f32(p) for p in calib_clips]
    if calib_dir is not None:
        wavs = discover_wav_paths(calib_dir)
        if wavs:
            return [read_audio_16k_f32(p) for p in wavs]
    return generate_calibration_clips(calib_dir=calib_dir, num_clips=num_clips)


def cholesky_hessian_inv_upper(hessian: np.ndarray, damp_frac: float = 0.01) -> np.ndarray:
    """Computes upper Cholesky factor U of regularized H^{-1} (so H^{-1} = U.T @ U).

    Uses reversed-permutation Cholesky (H_rev = L_rev @ L_rev.T -> U = J @ L_rev^{-1} @ J) to obtain
    U directly in sqrt(cond(H)) conditioning without squaring through explicit H^{-1} formation.
    """
    h = np.array(hessian, dtype=np.float64, copy=True)
    if h.ndim != 2 or h.shape[0] != h.shape[1]:
        raise ValueError(f"Expected square Hessian, got {h.shape}")
    if not math.isfinite(damp_frac) or damp_frac < 0.0:
        raise ValueError(f"damp_frac must be finite and >= 0, got {damp_frac}")
    dim = h.shape[0]
    if dim == 0:
        return np.zeros((0, 0), dtype=np.float64)
    if not np.all(np.isfinite(h)):
        raise ValueError("Hessian contains non-finite entries")

    h = 0.5 * (h + h.T)
    diag = np.diag(h)
    live = diag > 0.0
    mean_diag = float(np.mean(diag[live])) if np.any(live) else 1.0
    if not math.isfinite(mean_diag) or mean_diag <= 0.0:
        mean_diag = 1.0
    dead = diag <= 0.0
    if np.any(dead):
        # Decouple dead/corrupted channels from live off-diagonals so Cholesky cannot hit negative Schur complements.
        h[dead, :] = 0.0
        h[:, dead] = 0.0
        h[dead, dead] = mean_diag

    eye = np.eye(dim, dtype=np.float64)
    diag_idx = np.diag_indices(dim)
    if damp_frac > 0.0:
        damps = [damp_frac * m * mean_diag for m in (1.0, 2.0, 5.0, 10.0, 50.0, 200.0, 1000.0, 1e4, 1e5)]
    else:
        damps = [0.0] + [1e-6 * m * mean_diag for m in (1.0, 10.0, 100.0, 1000.0, 1e4, 1e5)]

    for damp in damps:
        try:
            h_reg = h.copy()
            h_reg[diag_idx] += damp
            # Reverse order so lower Cholesky inverse reverses back into exact upper Cholesky of H_reg^{-1}.
            l_rev = np.linalg.cholesky(h_reg[::-1, ::-1])
            l_rev_inv = solve_triangular(l_rev, eye, lower=True, check_finite=False)
            u_inv = np.triu(l_rev_inv[::-1, ::-1])
            if np.all(np.isfinite(u_inv)) and np.all(np.diag(u_inv) > 0.0):
                return u_inv
        except np.linalg.LinAlgError:
            continue

    # Indefinite/severely corrupted fallback: spectral PSD projection + QR preserves off-diagonal structure.
    floor = max(damp_frac, 1e-6) * mean_diag
    try:
        eigvals, eigvecs = np.linalg.eigh(h)
        eigvals_psd = np.maximum(eigvals, floor)
        inv_sqrt = 1.0 / np.sqrt(eigvals_psd)
        factor = inv_sqrt[:, None] * eigvecs.T
        _, r = np.linalg.qr(factor, mode="reduced")
        signs = np.where(np.diag(r) < 0.0, -1.0, 1.0)
        u_inv = np.triu(signs[:, None] * r)
        if np.all(np.isfinite(u_inv)) and np.all(np.diag(u_inv) > 0.0):
            return u_inv
    except np.linalg.LinAlgError:
        pass

    inv_diag = 1.0 / np.maximum(np.diag(h) + floor, 1e-12)
    return np.diag(np.sqrt(inv_diag))


def _fill_distinct_weighted_centroids(
    u_vals: np.ndarray,
    u_wts: np.ndarray,
    init_unique: np.ndarray,
    k_eff: int,
) -> np.ndarray:
    """Deterministically expands initial centroids to `k_eff` strictly distinct data values."""
    selected = list(init_unique.tolist())
    chosen_mask = np.isin(u_vals, init_unique)
    min_dist2 = np.min((u_vals[:, None] - init_unique[None, :]) ** 2, axis=1)
    while len(selected) < k_eff:
        score = np.where(chosen_mask, -1.0, u_wts * min_dist2)
        best_i = int(np.argmax(score))
        if chosen_mask[best_i]:
            break
        val = float(u_vals[best_i])
        selected.append(val)
        chosen_mask[best_i] = True
        min_dist2 = np.minimum(min_dist2, (u_vals - val) ** 2)
    return np.sort(np.asarray(selected, dtype=np.float64))


def weighted_kmeans_1d_fp16(
    values_2d: np.ndarray,
    col_weights: np.ndarray,
    *,
    n_centroids: int = 16,
    n_iter: int = 20,
) -> np.ndarray:
    """Computes Hessian-weighted 1D optimal k-means centroids quantized to unique FP16 values."""
    if n_centroids < 1:
        raise ValueError(f"n_centroids must be >= 1, got {n_centroids}")
    if n_iter < 0:
        raise ValueError(f"n_iter must be >= 0, got {n_iter}")

    vals_arr = np.asarray(values_2d, dtype=np.float64)
    vals = vals_arr.ravel()
    if vals.size == 0:
        return np.zeros(1, dtype=np.float64)
    if not np.all(np.isfinite(vals)):
        raise ValueError("values_2d contains non-finite entries")

    cw_raw = np.asarray(col_weights, dtype=np.float64)
    if not np.all(np.isfinite(cw_raw)):
        raise ValueError("col_weights contains non-finite entries")
    cw = np.maximum(cw_raw, 1e-12)
    wts = np.broadcast_to(cw[None, :], vals_arr.shape).ravel()

    vals_fp16_safe = np.clip(vals, -FP16_MAX, FP16_MAX)
    unique_fp16 = np.unique(vals_fp16_safe.astype(np.float16)).astype(np.float64)
    if unique_fp16.size <= n_centroids:
        return np.sort(unique_fp16)

    # Deduplicate identical scalar values so repeated zeros/constants are O(unique) and cannot cause empty slots.
    u_vals, inv = np.unique(vals, return_inverse=True)
    u_wts = np.maximum(np.bincount(inv, weights=wts, minlength=u_vals.size), 1e-12)
    k_eff = min(n_centroids, u_vals.size)

    cdf = np.cumsum(u_wts)
    total_w = float(cdf[-1])
    if total_w <= 0.0 or not math.isfinite(total_w):
        idx = np.linspace(0, u_vals.size - 1, k_eff, dtype=np.int64)
        centroids = u_vals[idx].copy()
    else:
        targets = ((0.5 + np.arange(k_eff, dtype=np.float64)) / float(k_eff)) * total_w
        idx = np.clip(np.searchsorted(cdf, targets, side="left"), 0, u_vals.size - 1)
        init_unique = np.unique(u_vals[idx])
        if init_unique.size < k_eff:
            centroids = _fill_distinct_weighted_centroids(u_vals, u_wts, init_unique, k_eff)
        else:
            centroids = np.sort(init_unique)

    for _ in range(n_iter):
        if k_eff == 1:
            assign = np.zeros(u_vals.size, dtype=np.int64)
        else:
            mids = 0.5 * (centroids[:-1] + centroids[1:])
            assign = np.searchsorted(mids, u_vals, side="left")
        w_sum = np.bincount(assign, weights=u_wts, minlength=k_eff)
        vw_sum = np.bincount(assign, weights=u_wts * u_vals, minlength=k_eff)
        active = w_sum > 0.0
        new_c = centroids.copy()
        new_c[active] = vw_sum[active] / w_sum[active]

        empty_ids = np.flatnonzero(~active)
        if empty_ids.size > 0:
            # Split the highest weighted-SSE points onto unused distinct values so no centroid capacity is wasted.
            sq_err = u_wts * (u_vals - new_c[assign]) ** 2
            taken = np.isin(u_vals, new_c[active])
            for e_id in empty_ids:
                cand_score = np.where(taken, -1.0, sq_err)
                pick = int(np.argmax(cand_score))
                if taken[pick]:
                    break
                new_c[e_id] = u_vals[pick]
                taken[pick] = True
                sq_err = np.minimum(sq_err, u_wts * (u_vals - new_c[e_id]) ** 2)

        new_c = np.sort(new_c)
        if np.allclose(new_c, centroids, rtol=1e-6, atol=1e-8):
            centroids = new_c
            break
        centroids = new_c

    c_fp16 = np.clip(centroids, -FP16_MAX, FP16_MAX).astype(np.float16)
    return np.sort(np.unique(c_fp16).astype(np.float64))


def gptq_quantize_matrix(
    w_f32: np.ndarray,
    hessian: np.ndarray,
    mode: Literal["q4", "q8"],
    *,
    damp_frac: float = 0.01,
    blocksize: int = 32,
    group_size: int = 32,
    n_centroids: int = 16,
) -> np.ndarray:
    """Applies blocked Cholesky-H^{-1} GPTQ quantization to W [out_c, in_c], returning FP32 quantized weights.

    For `q4`: each `group_size`-row block shares <= `n_centroids` exact FP16 centroids so `coremltools`
    `palettize_weights(nbits=4, group_size=32)` maps directly into ANE `constexpr_lut_to_dense` with 0 loss.
    For `q8`: per-row symmetric INT8 scales match `MilBlob::add_linear` / `linear_quantize_weights`.
    Both consumers re-derive the scale as max|row| / 127, so each row's peak element is pinned to its
    round-to-nearest code: the row then still spans the grid it was optimized on and re-quantization
    returns the same INT8 codes instead of rounding every element a second time on a finer grid.
    """
    if blocksize < 1:
        raise ValueError(f"blocksize must be >= 1, got {blocksize}")
    if group_size < 1:
        raise ValueError(f"group_size must be >= 1, got {group_size}")
    if n_centroids < 1:
        raise ValueError(f"n_centroids must be >= 1, got {n_centroids}")

    orig_shape = w_f32.shape
    w_raw = np.asarray(w_f32, dtype=np.float64)
    if not np.all(np.isfinite(w_raw)):
        raise ValueError("Weight matrix contains non-finite entries")
    if w_raw.ndim == 0:
        raise ValueError("Expected weight matrix with ndim >= 1")
    w = np.array(w_raw, dtype=np.float64, copy=True).reshape(orig_shape[0], -1)
    out_c, in_c = w.shape
    if out_c == 0 or in_c == 0:
        return np.asarray(w_f32, dtype=np.float32).copy()
    if hessian.shape != (in_c, in_c):
        raise ValueError(f"Expected Hessian shape {(in_c, in_c)}, got {hessian.shape}")

    u_inv = cholesky_hessian_inv_upper(hessian, damp_frac=damp_frac)
    q_out = np.empty_like(w)

    if mode == "q8":
        peak_cols = np.argmax(np.abs(w), axis=1)
        peak_vals = w[np.arange(out_c), peak_cols]
        scales = np.maximum(np.abs(peak_vals) / Q8_INT8_MAX, Q8_FP16_SCALE_FLOOR).astype(np.float16).astype(np.float64)
        inv_scales = 1.0 / scales
        peak_q = np.clip(np.rint(peak_vals * inv_scales), -Q8_INT8_MAX, Q8_INT8_MAX) * scales
        # Rows grouped by peak column (CSR layout) so each column pins its rows without scanning out_c.
        pin_rows = np.argsort(peak_cols, kind="stable")
        pin_starts = np.searchsorted(peak_cols[pin_rows], np.arange(in_c + 1))
    elif mode == "q4":
        col_importance = np.maximum(np.diag(hessian).astype(np.float64), 1e-12)
        groups: list[tuple[int, int, np.ndarray]] = []
        even_groups = (out_c % group_size) == 0
        c_mat = np.empty((out_c // group_size, n_centroids), dtype=np.float64) if even_groups else None
        for g_idx, r0 in enumerate(range(0, out_c, group_size)):
            r1 = min(r0 + group_size, out_c)
            cents = weighted_kmeans_1d_fp16(
                w[r0:r1, :],
                col_importance,
                n_centroids=n_centroids,
            )
            if even_groups and c_mat is not None:
                if cents.size < n_centroids:
                    pad_val = cents[-1] if cents.size > 0 else 0.0
                    c_mat[g_idx] = np.pad(cents, (0, n_centroids - cents.size), constant_values=pad_val)
                else:
                    c_mat[g_idx] = cents[:n_centroids]
            else:
                groups.append((r0, r1, cents))
    else:
        raise ValueError(f"unsupported GPTQ mode: {mode}")

    for i1 in range(0, in_c, blocksize):
        i2 = min(i1 + blocksize, in_c)
        count = i2 - i1
        w1 = w[:, i1:i2].copy()
        q1 = np.empty_like(w1)
        err1 = np.empty_like(w1)
        u1 = u_inv[i1:i2, i1:i2]

        for k in range(count):
            col = w1[:, k]
            d = max(float(u1[k, k]), 1e-12)
            if mode == "q8":
                q_col = np.clip(np.rint(col * inv_scales), -Q8_INT8_MAX, Q8_INT8_MAX) * scales
                pinned = pin_rows[pin_starts[i1 + k] : pin_starts[i1 + k + 1]]
                q_col[pinned] = peak_q[pinned]
            elif even_groups and c_mat is not None:
                col_g = col.reshape(-1, group_size)
                c_idx = np.argmin(np.abs(col_g[:, :, None] - c_mat[:, None, :]), axis=2)
                q_col = np.take_along_axis(c_mat, c_idx, axis=1).reshape(out_c)
            else:
                q_col = np.empty_like(col)
                for r0, r1, cents in groups:
                    sub = col[r0:r1]
                    c_idx = np.argmin(np.abs(sub[:, None] - cents[None, :]), axis=1)
                    q_col[r0:r1] = cents[c_idx]
            q1[:, k] = q_col
            err_k = (col - q_col) / d
            err1[:, k] = err_k
            if k + 1 < count:
                w1[:, k + 1 :] -= np.outer(err_k, u1[k, k + 1 :])

        q_out[:, i1:i2] = q1
        if i2 < in_c:
            w[:, i2:] -= err1 @ u_inv[i1:i2, i2:]

    out_f16 = np.clip(q_out, -FP16_MAX, FP16_MAX).astype(np.float16)
    return out_f16.astype(np.float32).reshape(orig_shape)


def _gram_from_activations(acts: list[np.ndarray]) -> np.ndarray:
    """Computes H = (2 / N) * sum_c X_c^T X_c in float64 from [T_c, in_c] activation matrices."""
    if not acts:
        raise ValueError("Expected non-empty calibration activation list")
    first = np.asarray(acts[0])
    if first.ndim < 1 or first.shape[-1] == 0:
        raise ValueError(f"Expected non-empty feature dimension, got shape {first.shape}")
    in_c = int(first.shape[-1])
    gram = np.zeros((in_c, in_c), dtype=np.float64)
    total_tokens = 0
    for idx, a in enumerate(acts):
        raw = np.asarray(a, dtype=np.float64)
        if raw.shape[-1] != in_c:
            raise ValueError(f"Activation {idx} trailing dim {raw.shape[-1]} != expected {in_c}")
        a2d = raw.reshape(-1, in_c)
        if not np.all(np.isfinite(a2d)):
            raise ValueError(f"Calibration activation {idx} contains non-finite values")
        total_tokens += a2d.shape[0]
        gram += a2d.T @ a2d
    if total_tokens == 0:
        raise ValueError("Calibration activations contain zero tokens")
    scale = 2.0 / float(total_tokens)
    return gram * scale


def expected_parakeet_linear_ops() -> tuple[str, ...]:
    """Returns the canonical 193 CoreML linear/conv1x1 op names across 24 FastConformer layers + joint.enc."""
    ops = [f"l{i}_{suffix}" for i in range(LAYERS) for suffix, _ in _LINEAR_OP_MODULES]
    ops.append("enc")
    return tuple(ops)


def parakeet_linear_ops_f32(weights: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Maps each CoreML linear op name to the FP32 [out_c, in_c] matrix ANE quantizes (Macaron 0.5 folded in)."""
    ops: dict[str, np.ndarray] = {}
    for i in range(LAYERS):
        prefix = encoder_layer_prefix(i)
        for suffix, modules in _LINEAR_OP_MODULES:
            keys = [f"{prefix}{module}.weight" for module in modules]
            rows = [np.asarray(weights[key], dtype=np.float32) for key in keys]
            rows = [r.reshape(r.shape[0], -1) for r in rows]
            mat = rows[0] if len(rows) == 1 else np.concatenate(rows, axis=0)
            scale = ane_linear_mul_scale(keys[0])
            ops[f"l{i}_{suffix}"] = mat if scale == 1.0 else mat * np.float32(scale)
    enc = np.asarray(weights["joint.enc.weight"], dtype=np.float32)
    ops["enc"] = enc.reshape(enc.shape[0], -1)
    return ops


def forced_fp16_linear_ops() -> set[str]:
    """CoreML op names the canonical ANE policy keeps in FP16 regardless of their quantization error."""
    return {
        f"l{i}_{suffix}"
        for i in range(LAYERS)
        for suffix, modules in _LINEAR_OP_MODULES
        if any(is_ane_forced_fp16_linear(f"{encoder_layer_prefix(i)}{module}") for module in modules)
    }


def q4_group_uni_rel(w_f32: np.ndarray, group_size: int = 32) -> float:
    """Fast proxy for grouped-channel 4-bit quantization degradation: worst row uniform-step relative error."""
    w = np.asarray(w_f32, dtype=np.float32).reshape(w_f32.shape[0], -1)
    out_c, in_c = w.shape
    ng = out_c // group_size
    if ng == 0:
        return 0.0
    g = w[: ng * group_size].reshape(ng, group_size, in_c)
    row_rms = np.sqrt(np.mean(g * g, axis=2))
    lo = np.min(g, axis=(1, 2), keepdims=True)
    hi = np.max(g, axis=(1, 2), keepdims=True)
    step = np.maximum((hi - lo) / 15.0, 1e-8)
    valid = row_rms > 1e-6
    if not np.any(valid):
        return 0.0
    return float(np.max(np.where(valid, (step[:, 0, 0:1] / 3.464) / np.maximum(row_rms, 1e-6), 0.0)))


def compute_parakeet_outlier_sets(
    weights: dict[str, np.ndarray],
    mode: Literal["q4", "q8"],
) -> tuple[set[str], set[str]]:
    """Returns (ops kept in FP16, ops promoted from q4 to Q8) under the canonical ANE policy thresholds."""
    ops = parakeet_linear_ops_f32(weights)
    q8_outliers = forced_fp16_linear_ops()
    q8_outliers.update(name for name, w in ops.items() if float(np.max(ane_q8_row_rel_l2(w))) > Q8_OUTLIER_REL_L2)
    if mode == "q8":
        return q8_outliers, set()
    if mode != "q4":
        raise ValueError(f"unsupported GPTQ mode: {mode}")
    protected = {f"l{i}_{suffix}" for i in _Q4_PROTECTED_LAYERS for suffix, _ in _LINEAR_OP_MODULES} | {"enc"}
    q4_outliers = protected | {name for name, w in ops.items() if q4_group_uni_rel(w) > Q4_OUTLIER_UNI_REL}
    return q8_outliers, q4_outliers


def _layer_precisions(
    op_name: str,
    mode: Literal["q4", "q8"],
    q8_outliers: set[str],
    q4_outliers: set[str],
) -> Literal["fp16", "q8", "q4"]:
    if op_name in q8_outliers:
        return "fp16"
    if mode == "q8":
        return "q8"
    if op_name in q4_outliers:
        return "q8"
    return "q4"


def run_sequential_parakeet_gptq(
    weights: dict[str, np.ndarray],
    clips: Sequence[np.ndarray],
    mode: Literal["q4", "q8"],
    *,
    q8_outliers: set[str],
    q4_outliers: set[str],
    damp_frac: float = 0.01,
    blocksize: int = 32,
    group_size: int = 32,
    progress: bool = True,
    ane_ln: LnGuard | None = None,
) -> dict[str, np.ndarray]:
    """Runs sequential layer-by-layer GPTQ over Parakeet's 24 FastConformer layers + joint.enc.

    Returns a mapping from CoreML linear op name (`l0_ff1_up`, ..., `enc`) to quantized FP32 weights
    ready for `export_coreml.build_encoder_model` + `compress_model`.

    Calibration activations use the FP32 reference LayerNorm, or with `ane_ln` the exported graph's (FP16
    epsilon, peak guard per that policy), which is the one that matters for residual-gauged checkpoints.
    """
    if not clips:
        raise ValueError("run_sequential_parakeet_gptq requires at least one calibration clip")

    ref = ParakeetMLX.from_weights(weights, [], dtype=mx.float32)
    hidden_states: list[mx.array] = []
    pos_tables: list[mx.array] = []
    for c_idx, clip in enumerate(clips):
        clip_arr = np.asarray(clip, dtype=np.float32)
        if clip_arr.ndim != 1 or clip_arr.size == 0 or not np.all(np.isfinite(clip_arr)):
            raise ValueError(f"Calibration clip {c_idx} must be finite non-empty 1D audio")
        mel_np, _ = compute_mel(clip_arr, mag_mode=MagMode.L2)
        h0 = ref.subsampling(mx.array(mel_np, dtype=mx.float32))
        mx.eval(h0)
        if int(h0.shape[1]) < 1:
            raise ValueError(f"Calibration clip {c_idx} too short: produced 0 encoder frames")
        hidden_states.append(h0)
        pos_tables.append(relative_positions_mlx(int(h0.shape[1]), mx.float32))

    quantized_ops: dict[str, np.ndarray] = {}

    def quantize_op(op_name: str, w_f32: np.ndarray, act_list: list[mx.array]) -> mx.array:
        prec = _layer_precisions(op_name, mode, q8_outliers, q4_outliers)
        w_mat = np.asarray(w_f32, dtype=np.float32).reshape(w_f32.shape[0], -1)
        if not np.all(np.isfinite(w_mat)):
            raise ValueError(f"{op_name}: weight matrix contains non-finite entries")
        if prec == "fp16":
            w_q = np.clip(w_mat, -FP16_MAX, FP16_MAX).astype(np.float16).astype(np.float32)
        else:
            acts_np = [np.array(a, dtype=np.float64).reshape(-1, a.shape[-1]) for a in act_list]
            hess = _gram_from_activations(acts_np)
            w_q = gptq_quantize_matrix(
                w_mat,
                hess,
                prec,
                damp_frac=damp_frac,
                blocksize=blocksize,
                group_size=group_size,
            )
        quantized_ops[op_name] = w_q
        return mx.array(w_q, dtype=mx.float32)

    for i in range(LAYERS):
        layer = ref.layers[i]
        if ane_ln is None:
            norm = _layer_norm
        else:
            norm = partial(_guarded_layer_norm if ln_is_guarded(ane_ln, i) else _layer_norm, eps=LN_EPS_FP16)
        if progress:
            print(f"GPTQ [{mode}] layer {i:02d}/{LAYERS - 1} ...", flush=True)

        # 1. FF1
        h1_list = [norm(x, layer["ff1_nw"], layer["ff1_nb"]) for x in hidden_states]
        mx.eval(h1_list)
        w_ff1_up = quantize_op(f"l{i}_ff1_up", np.array(layer["ff1_w1"], dtype=np.float32), h1_list)
        ff1_mid = [_silu(mx.matmul(h1, w_ff1_up.T)) for h1 in h1_list]
        mx.eval(ff1_mid)
        w_ff1_down = quantize_op(f"l{i}_ff1_down", np.array(layer["ff1_w2"], dtype=np.float32), ff1_mid)
        x1_list = [x + mx.matmul(m, w_ff1_down.T) for x, m in zip(hidden_states, ff1_mid, strict=True)]
        mx.eval(x1_list)

        # 2. RelPos MHA
        ha_list = [norm(x1, layer["att_nw"], layer["att_nb"]) for x1 in x1_list]
        mx.eval(ha_list)
        w_qkv = quantize_op(f"l{i}_qkv", np.array(layer["qkv_w"], dtype=np.float32), ha_list)
        o_list: list[mx.array] = []
        for ha, pos in zip(ha_list, pos_tables, strict=True):
            b_sz, t_len, _ = ha.shape
            qkv = mx.matmul(ha, w_qkv.T)
            q_raw, k_raw, v_raw = mx.split(qkv, 3, axis=-1)
            q_r = q_raw.reshape(b_sz, t_len, HEADS, HEAD_DIM)
            k = k_raw.reshape(b_sz, t_len, HEADS, HEAD_DIM).transpose(0, 2, 1, 3)
            v = v_raw.reshape(b_sz, t_len, HEADS, HEAD_DIM).transpose(0, 2, 1, 3)
            p = mx.matmul(pos, layer["pos_w"].T).reshape(1, 2 * t_len - 1, HEADS, HEAD_DIM).transpose(0, 2, 1, 3)
            q_u = (q_r + layer["pos_u"]).transpose(0, 2, 1, 3)
            q_v = (q_r + layer["pos_v"]).transpose(0, 2, 1, 3)
            ac = mx.matmul(q_u, k.swapaxes(-2, -1)) * (1.0 / math.sqrt(HEAD_DIM))
            bd = _rel_shift(mx.matmul(q_v, p.swapaxes(-2, -1)), t_len)
            probs = mx.softmax(ac + bd, axis=-1)
            o_list.append(mx.matmul(probs, v).transpose(0, 2, 1, 3).reshape(b_sz, t_len, D_MODEL))
        mx.eval(o_list)
        w_att_out = quantize_op(f"l{i}_att_out", np.array(layer["att_out_w"], dtype=np.float32), o_list)
        x2_list = [x1 + mx.matmul(o, w_att_out.T) for x1, o in zip(x1_list, o_list, strict=True)]
        mx.eval(x2_list)

        # 3. Conformer Conv
        hc_list = [norm(x2, layer["conv_nw"], layer["conv_nb"]) for x2 in x2_list]
        mx.eval(hc_list)
        w_pw1 = quantize_op(f"l{i}_pw1", np.array(layer["pw1_w"], dtype=np.float32), hc_list)
        z_act_list: list[mx.array] = []
        for hc in hc_list:
            pw1_a, pw1_b = mx.split(mx.matmul(hc, w_pw1.T), 2, axis=-1)
            g = pw1_a * mx.sigmoid(pw1_b)
            z = _dw_conv1d(g, layer["dw_w"], layer["dw_b"])
            z_act_list.append(_silu(z))
        mx.eval(z_act_list)
        w_pw2 = quantize_op(f"l{i}_pw2", np.array(layer["pw2_w"], dtype=np.float32), z_act_list)
        x3_list = [x2 + mx.matmul(za, w_pw2.T) for x2, za in zip(x2_list, z_act_list, strict=True)]
        mx.eval(x3_list)

        # 4. FF2 + 5. Out norm
        h2_list = [norm(x3, layer["ff2_nw"], layer["ff2_nb"]) for x3 in x3_list]
        mx.eval(h2_list)
        w_ff2_up = quantize_op(f"l{i}_ff2_up", np.array(layer["ff2_w1"], dtype=np.float32), h2_list)
        ff2_mid = [_silu(mx.matmul(h2, w_ff2_up.T)) for h2 in h2_list]
        mx.eval(ff2_mid)
        w_ff2_down = quantize_op(f"l{i}_ff2_down", np.array(layer["ff2_w2"], dtype=np.float32), ff2_mid)
        hidden_states = [
            norm(x3 + mx.matmul(m, w_ff2_down.T), layer["out_nw"], layer["out_nb"])
            for x3, m in zip(x3_list, ff2_mid, strict=True)
        ]
        mx.eval(hidden_states)

    # Final joint.enc projection
    if progress:
        print("GPTQ finalizing joint.enc ...", flush=True)
    quantize_op("enc", np.array(ref.joint_enc_w, dtype=np.float32), hidden_states)

    expected = set(expected_parakeet_linear_ops())
    if set(quantized_ops) != expected:
        missing = sorted(expected - set(quantized_ops))
        extra = sorted(set(quantized_ops) - expected)
        raise RuntimeError(f"GPTQ key coverage mismatch: missing={missing}, extra={extra}")
    return quantized_ops


def apply_gptq_ops_to_weights(
    weights: dict[str, np.ndarray],
    quantized_ops: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Maps CoreML-named quantized_ops back into a safetensors-compatible weight dictionary."""
    out = {k: np.array(v, copy=True) for k, v in weights.items()}
    unfold_macaron = np.float32(1.0 / LINEAR2_PRE_SCALE)
    expected = set(expected_parakeet_linear_ops())
    unknown = sorted(set(quantized_ops) - expected)
    if unknown:
        raise ValueError(f"Unexpected quantized op key(s): {unknown}")

    def _assign_checked(dst_key: str, arr: np.ndarray) -> None:
        if dst_key in out and arr.shape != out[dst_key].shape:
            raise ValueError(f"{dst_key}: shape {arr.shape} != expected {out[dst_key].shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{dst_key}: non-finite quantized weights")
        out[dst_key] = np.ascontiguousarray(arr, dtype=np.float32)

    for i in range(LAYERS):
        p = encoder_layer_prefix(i)
        if f"l{i}_ff1_up" in quantized_ops:
            _assign_checked(p + "feed_forward1.linear1.weight", quantized_ops[f"l{i}_ff1_up"])
        if f"l{i}_ff1_down" in quantized_ops:
            _assign_checked(p + "feed_forward1.linear2.weight", quantized_ops[f"l{i}_ff1_down"] * unfold_macaron)
        if f"l{i}_qkv" in quantized_ops:
            qkv = quantized_ops[f"l{i}_qkv"]
            if qkv.shape[0] != 3 * D_MODEL:
                raise ValueError(f"l{i}_qkv: expected {3 * D_MODEL} rows, got {qkv.shape}")
            _assign_checked(p + "self_attn.linear_q.weight", qkv[0:D_MODEL])
            _assign_checked(p + "self_attn.linear_k.weight", qkv[D_MODEL : 2 * D_MODEL])
            _assign_checked(p + "self_attn.linear_v.weight", qkv[2 * D_MODEL : 3 * D_MODEL])
        if f"l{i}_att_out" in quantized_ops:
            _assign_checked(p + "self_attn.linear_out.weight", quantized_ops[f"l{i}_att_out"])
        if f"l{i}_pw1" in quantized_ops:
            default_pw1_shape = (2 * D_MODEL, 1, D_MODEL)
            pw1_key = p + "conv.pointwise_conv1.weight"
            pw1_shape = out[pw1_key].shape if pw1_key in out else default_pw1_shape
            _assign_checked(pw1_key, quantized_ops[f"l{i}_pw1"].reshape(pw1_shape))
        if f"l{i}_pw2" in quantized_ops:
            default_pw2_shape = (D_MODEL, 1, D_MODEL)
            pw2_key = p + "conv.pointwise_conv2.weight"
            pw2_shape = out[pw2_key].shape if pw2_key in out else default_pw2_shape
            _assign_checked(pw2_key, quantized_ops[f"l{i}_pw2"].reshape(pw2_shape))
        if f"l{i}_ff2_up" in quantized_ops:
            _assign_checked(p + "feed_forward2.linear1.weight", quantized_ops[f"l{i}_ff2_up"])
        if f"l{i}_ff2_down" in quantized_ops:
            _assign_checked(p + "feed_forward2.linear2.weight", quantized_ops[f"l{i}_ff2_down"] * unfold_macaron)
    if "enc" in quantized_ops:
        _assign_checked("joint.enc.weight", quantized_ops["enc"])
    return out


__all__ = [
    "CALIBRATION_PROMPTS",
    "apply_gptq_ops_to_weights",
    "cholesky_hessian_inv_upper",
    "compute_parakeet_outlier_sets",
    "discover_wav_paths",
    "expected_parakeet_linear_ops",
    "forced_fp16_linear_ops",
    "generate_calibration_clips",
    "gptq_quantize_matrix",
    "load_calibration_clips",
    "parakeet_linear_ops_f32",
    "q4_group_uni_rel",
    "read_audio_16k_f32",
    "resolve_manifest_wav_paths",
    "run_sequential_parakeet_gptq",
    "weighted_kmeans_1d_fp16",
]
