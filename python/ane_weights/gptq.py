"""Activation-covariance (Sigma_X) GPTQ quantization for Parakeet CoreML q4 (4-bit LUT) & q8 (INT8)."""

from __future__ import annotations

import json
import math
import tempfile
import warnings
import wave
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path
from typing import Any, Literal

import mlx.core as mx
import numpy as np
from scipy.io import wavfile as scipy_wavfile
from scipy.linalg import solve_triangular
from scipy.signal import resample_poly

from ane_weights.acoustics import AcousticCondition, apply_condition, condition_for_index
from ane_weights.audio import compute_mel, installed_say_voices, read_wav_f32, synthesize_say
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
    Q4_HYBRID_MACARON_SUFFIXES,
    Q4_HYBRID_PROTECTED_LAYERS,
    Q4_OUTLIER_UNI_REL,
    Q8_FP16_SCALE_FLOOR,
    Q8_INT8_MAX,
    Q8_OUTLIER_REL_L2,
    LnGuard,
    Q4Policy,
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

# Disjoint calibration prompts (zero overlap with eval/quality.py, bench/latency.py, or LibriSpeech).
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


# Calibration prompts in the six languages the health gates hold a WER ceiling for, three each. Disjoint from
# CALIBRATION_PROMPTS, distill_ane.DISTILL_PROMPTS, tts_corpus, bench/latency.py and every evaluation set
# (eval/quality.py, eval/multilingual.py, eval/health_gates.py): (language, words per minute, text).
MULTILINGUAL_CALIBRATION_PROMPTS: tuple[tuple[str, int, str], ...] = (
    ("en", 175, "The lighthouse keeper logged seventeen passing freighters before the fog rolled in."),
    ("de", 170, "Die Fähre nach Helgoland legt bei starkem Wind eine halbe Stunde später ab."),
    ("fr", 175, "Le boulanger prépare chaque matin des croissants dorés pour tout le quartier."),
    ("es", 175, "El panadero del barrio hornea pan de centeno todas las madrugadas."),
    ("it", 170, "Il fornaio del paese prepara focacce calde ogni mattina all'alba."),
    ("nl", 170, "De bakker op de hoek bakt elke ochtend vers roggebrood voor de hele buurt."),
    ("en", 190, "Could you forward the revised blueprint to the surveyor by Wednesday evening?"),
    ("de", 185, "Bitte überprüfen Sie die Messwerte, bevor Sie den Bericht an die Werkstatt schicken."),
    ("fr", 160, "Pourriez-vous envoyer le dossier complet au notaire avant jeudi soir ?"),
    ("es", 190, "¿Podrías enviar la factura corregida al contable antes del viernes?"),
    ("it", 185, "Potresti spedire il contratto firmato al notaio entro giovedì sera?"),
    ("nl", 185, "Kun je het ondertekende contract voor donderdagavond naar de notaris sturen?"),
    ("en", 160, "Glaciologists drilled ice cores nearly two kilometers deep last summer."),
    ("de", 160, "Im Herbst sammeln die Kinder Kastanien und bunte Blätter im Stadtpark."),
    ("fr", 185, "Les vignerons récoltent le raisin à la main sur les coteaux ensoleillés."),
    ("es", 165, "Los pescadores regresan al puerto cuando empieza a soplar el viento del norte."),
    ("it", 160, "I pescatori rientrano in porto quando il vento comincia a soffiare da nord."),
    ("nl", 160, "De vissers keren terug naar de haven zodra de wind uit het noorden opsteekt."),
)
CALIBRATION_LANGUAGES: tuple[str, ...] = ("en", "de", "fr", "es", "it", "nl")

# macOS `say` voices of each language by the name `installed_say_voices` lists them under, best first. Names shared
# by several locales (Eddy, Flo, Reed, ...) are left out: `say -v Eddy` picks a locale of its own choosing.
CALIBRATION_LOCALE_VOICES: dict[str, tuple[str, ...]] = {
    "en": ("Samantha", "Daniel", "Karen", "Moira", "Rishi", "Tessa"),
    "de": ("Anna", "Petra", "Markus", "Viktor", "Helena"),
    "fr": ("Thomas", "Jacques", "Amélie", "Audrey"),
    "es": ("Mónica", "Paulina", "Jorge", "Marisol"),
    "it": ("Alice", "Luca", "Federica", "Paola"),
    "nl": ("Xander", "Ellen", "Claire"),
}


def calibration_locale_voice(lang: str, installed: set[str], pick: int = 0) -> str | None:
    """The `pick`-th installed `say` voice of `lang` (cycling), or None when none of that language is installed.

    None makes `say` use the system default voice. That voice reads the prompt with the phonemes of its own
    language, so the caller warns: the clip still calibrates, but not the formants of `lang`.
    """
    if lang not in CALIBRATION_LOCALE_VOICES:
        raise ValueError(f"no calibration voices listed for language {lang!r}")
    voices = [v for v in CALIBRATION_LOCALE_VOICES[lang] if v in installed]
    return voices[pick % len(voices)] if voices else None


def calibration_prompt_schedule(num_clips: int | None = None) -> list[tuple[str, str | None, int, str]]:
    """The first `num_clips` calibration prompts (all 38 for None) as (language, voice or None, rate, text).

    CALIBRATION_PROMPTS (English, each with its own voice) and MULTILINGUAL_CALIBRATION_PROMPTS (voice chosen
    per language at synthesis) alternate, so any 12 clips or more cover all six languages; what is left of the
    longer list follows.
    """
    if num_clips is not None and num_clips < 1:
        raise ValueError(f"num_clips must be >= 1, got {num_clips}")
    english = [("en", voice, rate, text) for voice, rate, text in CALIBRATION_PROMPTS]
    multilingual = [(lang, None, rate, text) for lang, rate, text in MULTILINGUAL_CALIBRATION_PROMPTS]
    schedule: list[tuple[str, str | None, int, str]] = []
    for i in range(max(len(english), len(multilingual))):
        schedule.extend(group[i] for group in (english, multilingual) if i < len(group))
    return schedule if num_clips is None else schedule[:num_clips]


def _disturb_clip(
    rng: np.random.Generator,
    x: np.ndarray,
    idx: int,
    babble_pool: Sequence[np.ndarray] = (),
) -> np.ndarray:
    """Puts clip `idx` under its acoustic condition: `acoustics.condition_for_index(idx)`.

    Clean, +5..+14 dB 8-talker cafe babble with dish clinks in a shoebox room, shoebox reverberation alone,
    quiet band-limited speech, and tight boundary crops (half of them in the cafe), in turn. The Hessians of
    Sigma_X-GPTQ are sums over these clips, so the directions a noisy room and a cut-off syllable excite in the
    residual stream are among those the quantizer preserves. `babble_pool` holds the other voices of the cafe; a
    condition that needs them raises without.
    """
    condition = condition_for_index(idx)
    if condition is AcousticCondition.CAFE_BABBLE and len(babble_pool) == 0:
        raise ValueError(f"calibration clip {idx} is a cafe clip and needs a babble pool of other clips")
    return apply_condition(rng, x, condition, babble_pool)


def generate_calibration_clips(
    calib_dir: Path | None = None,
    *,
    num_clips: int | None = None,
    seed: int = 20261204,
    synthesizer: Callable[[str, Path, str | None, int], np.ndarray] | None = None,
) -> list[np.ndarray]:
    """Synthesizes disjoint multilingual, multi-condition 16 kHz mono calibration clips via macOS `say`.

    The prompts are `calibration_prompt_schedule(num_clips)` (all 38 by default): English and EN/DE/FR/ES/IT/NL
    prompts in turn, each multilingual one in an installed voice of its language. A language with no installed voice is
    spoken by the system default voice, with a RuntimeWarning that names it. Every clip is then put under its
    condition by `_disturb_clip`, the dry clips of the other prompts being the voices of its cafe.

    `synthesizer(text, wav_path, voice, rate_wpm)` replaces `say` (tests, other TTS engines).
    """
    rng = np.random.default_rng(seed)
    schedule = calibration_prompt_schedule(num_clips)
    synth = synthesizer if synthesizer is not None else synthesize_say
    installed = installed_say_voices() if synthesizer is None else set()
    raw: list[np.ndarray] = []

    def _run(work_dir: Path) -> None:
        picks: dict[str, int] = {}
        for idx, (lang, voice, rate, text) in enumerate(schedule):
            wav_path = work_dir / f"calib_{idx:02d}.wav"
            if synthesizer is None:
                wanted = (voice,) if voice is not None else CALIBRATION_LOCALE_VOICES[lang]
                if voice is None:
                    voice = calibration_locale_voice(lang, installed, picks.get(lang, 0))
                    picks[lang] = picks.get(lang, 0) + 1
                elif voice not in installed:
                    voice = None
                if voice is None:
                    warnings.warn(
                        f"no macOS say voice for {lang!r} is installed (wanted one of {', '.join(wanted)}): "
                        f"calibration clip {idx} is spoken by the system default voice",
                        RuntimeWarning,
                        stacklevel=3,
                    )
            raw.append(np.asarray(synth(text, wav_path, voice, rate), dtype=np.float32))

    if calib_dir is not None:
        calib_dir.mkdir(parents=True, exist_ok=True)
        _run(calib_dir)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            _run(Path(tmp))
    return [
        _disturb_clip(rng, clip, idx, [other for j, other in enumerate(raw) if j != idx])
        for idx, clip in enumerate(raw)
    ]


def read_audio_16k_f32(path: str | Path) -> np.ndarray:
    """Reads a WAV file into finite 16 kHz mono float32 samples, resampling/downmixing if needed."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Missing audio file: {p}")
    try:
        samples = read_wav_f32(p)
    except (ValueError, EOFError, wave.Error):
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
    num_clips: int | None = None,
    allow_tts_synthesis: bool = False,
) -> list[np.ndarray]:
    """Loads WAV calibration clips from explicit paths, manifest.json, or a .wav tree.

    With `allow_tts_synthesis` and no corpus, `generate_calibration_clips` synthesizes `num_clips` multilingual
    multi-condition clips (all 38 for None).

    Raises FileNotFoundError if the directory/manifest is missing or empty unless `allow_tts_synthesis=True`.
    """
    if calib_clips:
        return [read_audio_16k_f32(p) for p in calib_clips]
    if calib_dir is not None:
        wavs = discover_wav_paths(calib_dir)
        if wavs:
            return [read_audio_16k_f32(p) for p in wavs]
        if not allow_tts_synthesis:
            raise FileNotFoundError(
                f"Calibration corpus missing or empty at {calib_dir} "
                "(pass allow_tts_synthesis=True to synthesize via macOS say)"
            )
    elif not allow_tts_synthesis:
        raise FileNotFoundError(
            "No calibration clips or directory provided (pass allow_tts_synthesis=True to synthesize via macOS say)"
        )
    return generate_calibration_clips(calib_dir=calib_dir, num_clips=num_clips)


def cholesky_hessian_inv_upper(
    hessian: np.ndarray,
    damp_frac: float = 0.01,
    *,
    diagnostics: dict[str, Any] | None = None,
) -> np.ndarray:
    """Computes upper Cholesky factor U of regularized H^{-1} (so H^{-1} = U.T @ U).

    Uses reversed-permutation Cholesky (H_rev = L_rev @ L_rev.T -> U = J @ L_rev^{-1} @ J) to obtain
    U directly in sqrt(cond(H)) conditioning without squaring through explicit H^{-1} formation.
    Warns and populates `diagnostics` whenever damping escalation, eigendecomposition, or diagonal fallback occurs.
    """
    h = np.array(hessian, dtype=np.float64, copy=True)
    if h.ndim != 2 or h.shape[0] != h.shape[1]:
        raise ValueError(f"Expected square Hessian, got {h.shape}")
    if not math.isfinite(damp_frac) or damp_frac < 0.0:
        raise ValueError(f"damp_frac must be finite and >= 0, got {damp_frac}")
    dim = h.shape[0]
    if dim == 0:
        if diagnostics is not None:
            diagnostics.update(
                {
                    "method": "cholesky",
                    "damp_attempts": 0,
                    "damp_used": 0.0,
                    "dead_diagonal_count": 0,
                    "fallback_used": False,
                }
            )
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
    dead_count = int(np.sum(dead))
    if dead_count > 0:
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

    for attempt, damp in enumerate(damps):
        try:
            h_reg = h.copy()
            h_reg[diag_idx] += damp
            # Reverse order so lower Cholesky inverse reverses back into exact upper Cholesky of H_reg^{-1}.
            l_rev = np.linalg.cholesky(h_reg[::-1, ::-1])
            l_rev_inv = solve_triangular(l_rev, eye, lower=True, check_finite=False)
            u_inv = np.triu(l_rev_inv[::-1, ::-1])
            if np.all(np.isfinite(u_inv)) and np.all(np.diag(u_inv) > 0.0):
                escalated = attempt > 0
                if escalated:
                    warnings.warn(
                        f"cholesky_hessian_inv_upper escalated damping to {damp:.3e} "
                        f"(attempt {attempt + 1}/{len(damps)})",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                if diagnostics is not None:
                    diagnostics.update(
                        {
                            "method": "cholesky_escalated" if escalated else "cholesky",
                            "damp_attempts": attempt + 1,
                            "damp_used": float(damp),
                            "dead_diagonal_count": dead_count,
                            "fallback_used": escalated,
                        }
                    )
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
            warnings.warn(
                f"cholesky_hessian_inv_upper fell back to eigh+QR PSD projection (floor={floor:.3e})",
                RuntimeWarning,
                stacklevel=2,
            )
            if diagnostics is not None:
                diagnostics.update(
                    {
                        "method": "eigh_qr",
                        "damp_attempts": len(damps),
                        "damp_used": float(floor),
                        "dead_diagonal_count": dead_count,
                        "fallback_used": True,
                    }
                )
            return u_inv
    except np.linalg.LinAlgError:
        pass

    warnings.warn(
        f"cholesky_hessian_inv_upper fell back to diagonal inverse (floor={floor:.3e})",
        RuntimeWarning,
        stacklevel=2,
    )
    if diagnostics is not None:
        diagnostics.update(
            {
                "method": "diagonal",
                "damp_attempts": len(damps),
                "damp_used": float(floor),
                "dead_diagonal_count": dead_count,
                "fallback_used": True,
            }
        )
    inv_diag = 1.0 / np.maximum(np.diag(h) + floor, max(floor, 1e-300))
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
    cw_max = float(np.max(cw_raw)) if cw_raw.size else 0.0
    if cw_max > 0.0:
        cw = np.maximum(cw_raw / cw_max, 1e-12)
    else:
        cw = np.ones_like(cw_raw, dtype=np.float64)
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
    w_orig = np.array(w_raw, dtype=np.float64, copy=True).reshape(orig_shape[0], -1)
    w = w_orig.copy()
    out_c, in_c = w.shape
    if out_c == 0 or in_c == 0:
        return np.asarray(w_f32, dtype=np.float32).copy()
    if hessian.shape != (in_c, in_c):
        raise ValueError(f"Expected Hessian shape {(in_c, in_c)}, got {hessian.shape}")

    u_inv = cholesky_hessian_inv_upper(hessian, damp_frac=damp_frac)
    u_diag = np.diag(u_inv)
    u_diag_max = float(np.max(u_diag)) if u_diag.size else 0.0
    dk_floor = max(u_diag_max * 1e-12, 1e-300)
    q_out = np.empty_like(w)

    def _run_q4_even_pass(w_in: np.ndarray, c_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        w_work = w_in.copy()
        q_res = np.empty_like(w_work)
        u_targs = np.empty_like(w_work)
        for b1 in range(0, in_c, blocksize):
            b2 = min(b1 + blocksize, in_c)
            cnt = b2 - b1
            wb = w_work[:, b1:b2].copy()
            qb = np.empty_like(wb)
            eb = np.empty_like(wb)
            ub = u_inv[b1:b2, b1:b2]
            for kk in range(cnt):
                col_v = wb[:, kk]
                u_targs[:, b1 + kk] = col_v
                dk = max(float(ub[kk, kk]), dk_floor)
                col_grp = col_v.reshape(-1, group_size)
                idx_c = np.argmin(np.abs(col_grp[:, :, None] - c_matrix[:, None, :]), axis=2)
                qc = np.take_along_axis(c_matrix, idx_c, axis=1).reshape(out_c)
                qb[:, kk] = qc
                ek = (col_v - qc) / dk
                eb[:, kk] = ek
                if kk + 1 < cnt:
                    wb[:, kk + 1 :] -= np.outer(ek, ub[kk, kk + 1 :])
            q_res[:, b1:b2] = qb
            if b2 < in_c:
                w_work[:, b2:] -= eb @ u_inv[b1:b2, b2:]
        return q_res, u_targs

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
        h_diag = np.diag(hessian).astype(np.float64)
        h_diag_max = float(np.max(h_diag)) if h_diag.size else 0.0
        col_importance = np.maximum(h_diag / h_diag_max, 1e-12) if h_diag_max > 0.0 else np.ones(in_c, dtype=np.float64)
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
        if even_groups and c_mat is not None:
            q_pass1, u_targets = _run_q4_even_pass(w_orig, c_mat)
            # Pass 2: alternating Lloyd-Max refit on Cholesky-compensated targets weighted by 1 / d_k^2,
            # accepted per 32-row group strictly when exact Hessian distortion tr((W - Q) H (W - Q)^T) drops.
            u_norm = u_diag / max(u_diag_max, 1e-300)
            inv_d2 = 1.0 / (np.maximum(u_norm, 1e-6) ** 2)
            inv_d2 = inv_d2 / max(float(np.mean(inv_d2)), 1e-12)
            c_mat2 = np.empty_like(c_mat)
            for g_idx, r0 in enumerate(range(0, out_c, group_size)):
                r1 = r0 + group_size
                cents2 = weighted_kmeans_1d_fp16(u_targets[r0:r1, :], inv_d2, n_centroids=n_centroids)
                if cents2.size < n_centroids:
                    pad_val = cents2[-1] if cents2.size > 0 else 0.0
                    c_mat2[g_idx] = np.pad(cents2, (0, n_centroids - cents2.size), constant_values=pad_val)
                else:
                    c_mat2[g_idx] = cents2[:n_centroids]
            q_pass2, _ = _run_q4_even_pass(w_orig, c_mat2)
            diff1 = w_orig - np.clip(q_pass1, -FP16_MAX, FP16_MAX).astype(np.float16).astype(np.float64)
            diff2 = w_orig - np.clip(q_pass2, -FP16_MAX, FP16_MAX).astype(np.float16).astype(np.float64)
            loss1 = np.sum((diff1 @ hessian) * diff1, axis=1).reshape(-1, group_size).sum(axis=1)
            loss2 = np.sum((diff2 @ hessian) * diff2, axis=1).reshape(-1, group_size).sum(axis=1)
            use2 = (loss2 < loss1)[:, None, None]
            q_best = np.where(use2, q_pass2.reshape(-1, group_size, in_c), q_pass1.reshape(-1, group_size, in_c))
            out_f16 = np.clip(q_best.reshape(out_c, in_c), -FP16_MAX, FP16_MAX).astype(np.float16)
            return out_f16.astype(np.float32).reshape(orig_shape)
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
            d = max(float(u1[k, k]), dk_floor)
            if mode == "q8":
                q_col = np.clip(np.rint(col * inv_scales), -Q8_INT8_MAX, Q8_INT8_MAX) * scales
                pinned = pin_rows[pin_starts[i1 + k] : pin_starts[i1 + k + 1]]
                q_col[pinned] = peak_q[pinned]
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


def activation_moments(acts: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray, int]:
    """Accumulates uncentered S = (1 / N) sum x^T x, mean mu = (1 / N) sum x, and token count N."""
    if not acts:
        raise ValueError("Expected non-empty calibration activation list")
    first = np.asarray(acts[0])
    if first.ndim < 1 or first.shape[-1] == 0:
        raise ValueError(f"Expected non-empty feature dimension, got shape {first.shape}")
    in_c = int(first.shape[-1])
    sum_xtx = np.zeros((in_c, in_c), dtype=np.float64)
    sum_x = np.zeros(in_c, dtype=np.float64)
    total_tokens = 0
    for idx, a in enumerate(acts):
        raw = np.asarray(a, dtype=np.float64)
        if raw.shape[-1] != in_c:
            raise ValueError(f"Activation {idx} trailing dim {raw.shape[-1]} != expected {in_c}")
        a2d = raw.reshape(-1, in_c)
        if not np.all(np.isfinite(a2d)):
            raise ValueError(f"Calibration activation {idx} contains non-finite values")
        total_tokens += a2d.shape[0]
        sum_x += np.sum(a2d, axis=0)
        sum_xtx += a2d.T @ a2d
    if total_tokens == 0:
        raise ValueError("Calibration activations contain zero tokens")
    inv_n = 1.0 / float(total_tokens)
    return sum_xtx * inv_n, sum_x * inv_n, total_tokens


def centered_covariance(second_moment: np.ndarray, mean: np.ndarray) -> np.ndarray:
    """Forms Sigma_X = S - mu^T mu, symmetrized and clamped positive semidefinite."""
    s = np.asarray(second_moment, dtype=np.float64)
    mu = np.asarray(mean, dtype=np.float64).reshape(-1)
    if s.ndim != 2 or s.shape[0] != s.shape[1] or s.shape[0] != mu.shape[0]:
        raise ValueError(f"Incompatible second_moment {s.shape} and mean {mu.shape}")
    if not (np.all(np.isfinite(s)) and np.all(np.isfinite(mu))):
        raise ValueError("Non-finite entries in second_moment or mean")
    if s.shape[0] == 0:
        return s.copy()

    cov = s - np.outer(mu, mu)
    cov = 0.5 * (cov + cov.T)
    diag = np.diag(cov)
    if np.any(diag < 0.0):
        np.fill_diagonal(cov, np.maximum(diag, 0.0))

    mean_diag = float(np.mean(np.diag(cov)))
    jitter = (mean_diag * 1e-12) if mean_diag > 0.0 else 1e-12
    try:
        np.linalg.cholesky(cov + jitter * np.eye(cov.shape[0], dtype=np.float64))
    except np.linalg.LinAlgError:
        eigvals, eigvecs = np.linalg.eigh(cov)
        eigvals = np.maximum(eigvals, 0.0)
        cov = (eigvecs * eigvals) @ eigvecs.T
        cov = 0.5 * (cov + cov.T)
        np.fill_diagonal(cov, np.maximum(np.diag(cov), 0.0))
    return cov


def gptq_bias_correction(
    w_orig: np.ndarray,
    w_quant: np.ndarray,
    bias: np.ndarray,
    input_mean: np.ndarray,
    *,
    weight_scale: float = 1.0,
) -> np.ndarray:
    """Closed-form LS bias update b_hat = b + ((W - W_hat) / weight_scale) @ mu minimizing E[||y - y_hat||^2]."""
    w0 = np.asarray(w_orig, dtype=np.float64).reshape(w_orig.shape[0], -1)
    wq = np.asarray(w_quant, dtype=np.float64).reshape(w_quant.shape[0], -1)
    b = np.asarray(bias, dtype=np.float64).reshape(-1)
    mu = np.asarray(input_mean, dtype=np.float64).reshape(-1)
    if w0.shape != wq.shape:
        raise ValueError(f"Weight shapes disagree: {w0.shape} vs {wq.shape}")
    if b.shape != (w0.shape[0],):
        raise ValueError(f"Bias shape {b.shape} != expected {(w0.shape[0],)}")
    if mu.shape != (w0.shape[1],):
        raise ValueError(f"Input mean shape {mu.shape} != expected {(w0.shape[1],)}")
    if not (math.isfinite(weight_scale) and weight_scale != 0.0):
        raise ValueError(f"weight_scale must be finite and non-zero, got {weight_scale}")
    if not (np.all(np.isfinite(w0)) and np.all(np.isfinite(wq)) and np.all(np.isfinite(b)) and np.all(np.isfinite(mu))):
        raise ValueError("Non-finite inputs to gptq_bias_correction")
    b_hat = b + ((w0 - wq) / float(weight_scale)) @ mu
    if not np.all(np.isfinite(b_hat)):
        raise ValueError("gptq_bias_correction produced non-finite bias")
    return b_hat.astype(np.float32)


def gptq_quantize_linear(
    w_f32: np.ndarray,
    acts: Sequence[np.ndarray],
    mode: Literal["q4", "q8"],
    *,
    bias: np.ndarray | None = None,
    damp_frac: float = 0.01,
    blocksize: int = 32,
    group_size: int = 32,
    n_centroids: int = 16,
) -> tuple[np.ndarray, np.ndarray | None]:
    """GPTQ quantizes a linear layer using centered covariance + LS bias correction when `bias` is present."""
    second_moment, mu, _ = activation_moments(acts)
    if bias is not None:
        cov = centered_covariance(second_moment, mu)
        w_q = gptq_quantize_matrix(
            w_f32,
            2.0 * cov,
            mode,
            damp_frac=damp_frac,
            blocksize=blocksize,
            group_size=group_size,
            n_centroids=n_centroids,
        )
        b_hat = gptq_bias_correction(w_f32, w_q, bias, mu)
        return w_q, b_hat
    w_q = gptq_quantize_matrix(
        w_f32,
        2.0 * second_moment,
        mode,
        damp_frac=damp_frac,
        blocksize=blocksize,
        group_size=group_size,
        n_centroids=n_centroids,
    )
    return w_q, None


def _gram_from_activations(acts: list[np.ndarray]) -> np.ndarray:
    """Computes H = (2 / N) * sum_c X_c^T X_c in float64 from [T_c, in_c] activation matrices."""
    second_moment, _, _ = activation_moments(acts)
    return second_moment * 2.0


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
    *,
    q4_policy: str | Q4Policy = Q4Policy.LEGACY,
) -> tuple[set[str], set[str]]:
    """Returns (ops kept in FP16, ops promoted from q4 to Q8) under the canonical ANE policy thresholds."""
    ops = parakeet_linear_ops_f32(weights)
    q8_outliers = forced_fp16_linear_ops()
    q8_outliers.update(name for name, w in ops.items() if float(np.max(ane_q8_row_rel_l2(w))) > Q8_OUTLIER_REL_L2)
    if mode == "q8":
        return q8_outliers, set()
    if mode != "q4":
        raise ValueError(f"unsupported GPTQ mode: {mode}")
    policy = Q4Policy(q4_policy)
    if policy == Q4Policy.LEGACY:
        protected = {f"l{i}_{suffix}" for i in _Q4_PROTECTED_LAYERS for suffix, _ in _LINEAR_OP_MODULES} | {"enc"}
    else:
        protected = {
            f"l{i}_{suffix}"
            for i in range(LAYERS)
            for suffix, _ in _LINEAR_OP_MODULES
            if i in Q4_HYBRID_PROTECTED_LAYERS or suffix not in Q4_HYBRID_MACARON_SUFFIXES
        } | {"enc"}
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
    return_biases: bool = False,
    quiet_calib_stride: int = 0,
) -> dict[str, np.ndarray] | tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Runs sequential layer-by-layer GPTQ over Parakeet's 24 FastConformer layers + joint.enc.

    Returns a mapping from CoreML linear op name (`l0_ff1_up`, ..., `enc`) to quantized FP32 weights
    ready for `parakeet_coreml.build_encoder_model` + `compress_model`. When `return_biases=True`, also
    returns a mapping of bias tensor keys (`joint.enc.bias` and any present encoder linear biases) to
    their closed-form LS-corrected FP32 biases.

    Calibration activations use the FP32 reference LayerNorm, or with `ane_ln` the exported graph's (FP16
    epsilon, peak guard per that policy), which is the one that matters for residual-gauged checkpoints.
    """
    if not clips:
        raise ValueError("run_sequential_parakeet_gptq requires at least one calibration clip")
    if quiet_calib_stride < 0:
        raise ValueError(f"quiet_calib_stride must be >= 0, got {quiet_calib_stride}")

    eff_clips: list[np.ndarray] = [np.asarray(c, dtype=np.float32) for c in clips]
    if quiet_calib_stride > 0:
        from ane_weights.audio import QUIET_SPEECH_RMS_DBFS, quiet_speech_copy

        eff_clips.extend(quiet_speech_copy(c, rms_dbfs=QUIET_SPEECH_RMS_DBFS) for c in eff_clips[::quiet_calib_stride])

    ref = ParakeetMLX.from_weights(weights, [], dtype=mx.float32)
    hidden_states: list[mx.array] = []
    pos_tables: list[mx.array] = []
    for c_idx, clip_arr in enumerate(eff_clips):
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
    bias_updates: dict[str, np.ndarray] = {}

    op_modules: dict[str, tuple[str, ...]] = {}
    for i in range(LAYERS):
        p = encoder_layer_prefix(i)
        for suffix, modules in _LINEAR_OP_MODULES:
            op_modules[f"l{i}_{suffix}"] = tuple(f"{p}{m}" for m in modules)
    op_modules["enc"] = ("joint.enc",)

    def _quantize_slice(
        w_slice: np.ndarray, prec: Literal["fp16", "q8", "q4"], hess: np.ndarray
    ) -> np.ndarray:
        if prec == "fp16":
            return np.clip(w_slice, -FP16_MAX, FP16_MAX).astype(np.float16).astype(np.float32)
        return gptq_quantize_matrix(
            w_slice,
            hess,
            prec,
            damp_frac=damp_frac,
            blocksize=blocksize,
            group_size=group_size,
        )

    def _op_bias_mx(op_name: str, out_c: int) -> mx.array | None:
        mods = op_modules[op_name]
        parts: list[np.ndarray] = []
        any_present = False
        for mod in mods:
            w_key = f"{mod}.weight"
            b_key = f"{mod}.bias"
            n_rows = int(weights[w_key].shape[0])
            if b_key in bias_updates:
                parts.append(bias_updates[b_key] * np.float32(ane_linear_mul_scale(w_key)))
                any_present = True
            elif b_key in weights:
                parts.append(np.asarray(weights[b_key], dtype=np.float32) * np.float32(ane_linear_mul_scale(w_key)))
                any_present = True
            else:
                parts.append(np.zeros((n_rows,), dtype=np.float32))
        if not any_present:
            return None
        cat = parts[0] if len(parts) == 1 else np.concatenate(parts, axis=0)
        assert cat.shape == (out_c,)
        return mx.array(cat, dtype=mx.float32)

    def quantize_op(op_name: str, w_f32: np.ndarray, act_list: list[mx.array]) -> mx.array:
        prec = _layer_precisions(op_name, mode, q8_outliers, q4_outliers)
        w_mat = np.asarray(w_f32, dtype=np.float32).reshape(w_f32.shape[0], -1)
        if not np.all(np.isfinite(w_mat)):
            raise ValueError(f"{op_name}: weight matrix contains non-finite entries")

        mods = op_modules[op_name]
        slices: list[tuple[str, int, int, str | None]] = []
        row_cursor = 0
        for mod in mods:
            n_rows = int(weights[f"{mod}.weight"].shape[0])
            b_key = f"{mod}.bias"
            slices.append((mod, row_cursor, row_cursor + n_rows, b_key if b_key in weights else None))
            row_cursor += n_rows
        has_any_bias = any(b_key is not None for *_, b_key in slices)

        if not has_any_bias:
            if prec == "fp16":
                w_q = np.clip(w_mat, -FP16_MAX, FP16_MAX).astype(np.float16).astype(np.float32)
            else:
                acts_np = [np.array(a, dtype=np.float64).reshape(-1, a.shape[-1]) for a in act_list]
                second_moment, _, _ = activation_moments(acts_np)
                w_q = gptq_quantize_matrix(
                    w_mat,
                    2.0 * second_moment,
                    prec,
                    damp_frac=damp_frac,
                    blocksize=blocksize,
                    group_size=group_size,
                )
        else:
            acts_np = [np.array(a, dtype=np.float64).reshape(-1, a.shape[-1]) for a in act_list]
            second_moment, mu, _ = activation_moments(acts_np)
            cov = centered_covariance(second_moment, mu)
            h_uncentered = 2.0 * second_moment
            h_centered = 2.0 * cov
            q_parts: list[np.ndarray] = []
            for mod, r0, r1, b_key in slices:
                w_sub = w_mat[r0:r1]
                if b_key is not None:
                    w_sub_q = _quantize_slice(w_sub, prec, h_centered)
                    scale = ane_linear_mul_scale(f"{mod}.weight")
                    bias_updates[b_key] = gptq_bias_correction(
                        w_sub, w_sub_q, weights[b_key], mu, weight_scale=scale
                    )
                else:
                    w_sub_q = _quantize_slice(w_sub, prec, h_uncentered)
                q_parts.append(w_sub_q)
            w_q = q_parts[0] if len(q_parts) == 1 else np.concatenate(q_parts, axis=0)

        quantized_ops[op_name] = w_q
        return mx.array(w_q, dtype=mx.float32)

    def _linear_mx(x: mx.array, w_q: mx.array, b_mx: mx.array | None) -> mx.array:
        y = mx.matmul(x, w_q.T)
        return y if b_mx is None else (y + b_mx)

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
        b_ff1_up = _op_bias_mx(f"l{i}_ff1_up", int(w_ff1_up.shape[0]))
        ff1_mid = [_silu(_linear_mx(h1, w_ff1_up, b_ff1_up)) for h1 in h1_list]
        mx.eval(ff1_mid)
        w_ff1_down = quantize_op(f"l{i}_ff1_down", np.array(layer["ff1_w2"], dtype=np.float32), ff1_mid)
        b_ff1_down = _op_bias_mx(f"l{i}_ff1_down", int(w_ff1_down.shape[0]))
        x1_list = [x + _linear_mx(m, w_ff1_down, b_ff1_down) for x, m in zip(hidden_states, ff1_mid, strict=True)]
        mx.eval(x1_list)

        # 2. RelPos MHA
        ha_list = [norm(x1, layer["att_nw"], layer["att_nb"]) for x1 in x1_list]
        mx.eval(ha_list)
        w_qkv = quantize_op(f"l{i}_qkv", np.array(layer["qkv_w"], dtype=np.float32), ha_list)
        b_qkv = _op_bias_mx(f"l{i}_qkv", int(w_qkv.shape[0]))
        p_key = encoder_layer_prefix(i) + "self_attn.linear_pos.bias"
        b_pos = mx.array(np.asarray(weights[p_key], dtype=np.float32)) if p_key in weights else None
        o_list: list[mx.array] = []
        for ha, pos in zip(ha_list, pos_tables, strict=True):
            b_sz, t_len, _ = ha.shape
            qkv = _linear_mx(ha, w_qkv, b_qkv)
            q_raw, k_raw, v_raw = mx.split(qkv, 3, axis=-1)
            q_r = q_raw.reshape(b_sz, t_len, HEADS, HEAD_DIM)
            k = k_raw.reshape(b_sz, t_len, HEADS, HEAD_DIM).transpose(0, 2, 1, 3)
            v = v_raw.reshape(b_sz, t_len, HEADS, HEAD_DIM).transpose(0, 2, 1, 3)
            p_proj = _linear_mx(pos, layer["pos_w"], b_pos)
            p = p_proj.reshape(1, 2 * t_len - 1, HEADS, HEAD_DIM).transpose(0, 2, 1, 3)
            q_u = (q_r + layer["pos_u"]).transpose(0, 2, 1, 3)
            q_v = (q_r + layer["pos_v"]).transpose(0, 2, 1, 3)
            ac = mx.matmul(q_u, k.swapaxes(-2, -1)) * (1.0 / math.sqrt(HEAD_DIM))
            bd = _rel_shift(mx.matmul(q_v, p.swapaxes(-2, -1)), t_len)
            probs = mx.softmax(ac + bd, axis=-1)
            o_list.append(mx.matmul(probs, v).transpose(0, 2, 1, 3).reshape(b_sz, t_len, D_MODEL))
        mx.eval(o_list)
        w_att_out = quantize_op(f"l{i}_att_out", np.array(layer["att_out_w"], dtype=np.float32), o_list)
        b_att_out = _op_bias_mx(f"l{i}_att_out", int(w_att_out.shape[0]))
        x2_list = [x1 + _linear_mx(o, w_att_out, b_att_out) for x1, o in zip(x1_list, o_list, strict=True)]
        mx.eval(x2_list)

        # 3. Conformer Conv
        hc_list = [norm(x2, layer["conv_nw"], layer["conv_nb"]) for x2 in x2_list]
        mx.eval(hc_list)
        w_pw1 = quantize_op(f"l{i}_pw1", np.array(layer["pw1_w"], dtype=np.float32), hc_list)
        b_pw1 = _op_bias_mx(f"l{i}_pw1", int(w_pw1.shape[0]))
        z_act_list: list[mx.array] = []
        for hc in hc_list:
            pw1_a, pw1_b = mx.split(_linear_mx(hc, w_pw1, b_pw1), 2, axis=-1)
            g = pw1_a * mx.sigmoid(pw1_b)
            z = _dw_conv1d(g, layer["dw_w"], layer["dw_b"])
            z_act_list.append(_silu(z))
        mx.eval(z_act_list)
        w_pw2 = quantize_op(f"l{i}_pw2", np.array(layer["pw2_w"], dtype=np.float32), z_act_list)
        b_pw2 = _op_bias_mx(f"l{i}_pw2", int(w_pw2.shape[0]))
        x3_list = [x2 + _linear_mx(za, w_pw2, b_pw2) for x2, za in zip(x2_list, z_act_list, strict=True)]
        mx.eval(x3_list)

        # 4. FF2 + 5. Out norm
        h2_list = [norm(x3, layer["ff2_nw"], layer["ff2_nb"]) for x3 in x3_list]
        mx.eval(h2_list)
        w_ff2_up = quantize_op(f"l{i}_ff2_up", np.array(layer["ff2_w1"], dtype=np.float32), h2_list)
        b_ff2_up = _op_bias_mx(f"l{i}_ff2_up", int(w_ff2_up.shape[0]))
        ff2_mid = [_silu(_linear_mx(h2, w_ff2_up, b_ff2_up)) for h2 in h2_list]
        mx.eval(ff2_mid)
        w_ff2_down = quantize_op(f"l{i}_ff2_down", np.array(layer["ff2_w2"], dtype=np.float32), ff2_mid)
        b_ff2_down = _op_bias_mx(f"l{i}_ff2_down", int(w_ff2_down.shape[0]))
        hidden_states = [
            norm(x3 + _linear_mx(m, w_ff2_down, b_ff2_down), layer["out_nw"], layer["out_nb"])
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
    if return_biases:
        return quantized_ops, bias_updates
    return quantized_ops


def apply_gptq_ops_to_weights(
    weights: dict[str, np.ndarray],
    quantized_ops: dict[str, np.ndarray],
    *,
    bias_updates: dict[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    """Maps CoreML-named quantized_ops (and optional bias updates) back into a safetensors weight dict."""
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
    if bias_updates:
        for b_key, b_arr in bias_updates.items():
            if b_key not in out:
                raise ValueError(f"Unexpected bias update key: {b_key}")
            _assign_checked(b_key, b_arr)
    return out


def calibrate_head_for_quantized_encoder(
    base_weights: dict[str, np.ndarray],
    quantized_ops: dict[str, np.ndarray],
    bias_updates: dict[str, np.ndarray],
    clips: Sequence[np.ndarray],
    pieces: list[str],
    mode: Literal["q4", "q8"],
    *,
    q8_outliers: set[str],
    q4_outliers: set[str],
    cache_dir: Path | None = None,
    ane_ln: LnGuard = LnGuard.ALL,
    head_mode: Literal["global", "full"] = "global",
    cma_clips: int = 64,
    quiet_stride: int = 4,
    max_evals: int = 600,
    max_abs_blank: float = 0.15,
    seed: int = 20261205,
    damp_frac: float = 0.01,
    blocksize: int = 32,
    group_size: int = 32,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    """Recalibrates the TDT joint head (joint.enc, joint.pred, joint_net.2) against quantized encoder outputs.

    Stages 4a/4b in `pipeline.py` calibrate on FP32 encoder activations before GPTQ introduces ~17.8% Q4
    encoder projection error. Running breath-subspace suppression + strictly-gated CMA-ES head refinement on the
    post-GPTQ encoder activations adapts the TDT head specifically to that quantized representation, then
    re-quantizes only `joint.enc` in its deployed precision (`q8`/`fp16`) against the quantized encoder states.
    """
    from ane_weights.audio import QUIET_SPEECH_RMS_DBFS, quiet_speech_copy
    from ane_weights.calibration import (
        TdtHead,
        build_calibration_set,
        default_nonspeech_clips,
        load_manifest_clips,
        score_head_variants,
        strictly_better,
    )
    from ane_weights.cma_es import MAX_HEAD_DIM, HeadParamSpace, refine_head
    from ane_weights.policy import default_cache_dir
    from ane_weights.raw_weights import DEFAULT_CONTROL_PIECES, resolve_piece_ids
    from ane_weights.transforms import (
        _collect_h23_activations,
        cached_speech_wavs,
        suppress_breath_subspace,
    )

    if head_mode not in ("global", "full"):
        raise ValueError(f"head_mode must be 'global' or 'full', got {head_mode!r}")

    root = Path(cache_dir) if cache_dir is not None else default_cache_dir()
    manifest = root / "neural_tts_train" / "manifest.json"
    if not manifest.is_file():
        raise FileNotFoundError(f"Post-GPTQ head calibration requires {manifest}")

    q_weights = apply_gptq_ops_to_weights(base_weights, quantized_ops, bias_updates=bias_updates)
    ops_out = dict(quantized_ops)
    biases_out = dict(bias_updates)

    nonspeech = default_nonspeech_clips()
    wide = root / "calib_nonspeech_wide" / "manifest.json"
    if wide.is_file():
        nonspeech += [c["audio"] for c in load_manifest_clips(wide, count=16, step=6)]

    def _with_quiet_copies(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if quiet_stride <= 0:
            return items
        quiet = [
            {**item, "audio": quiet_speech_copy(item["audio"], rms_dbfs=QUIET_SPEECH_RMS_DBFS)}
            for idx, item in enumerate(items)
            if idx % quiet_stride == 0
        ]
        return items + quiet

    fit_clips = _with_quiet_copies(load_manifest_clips(manifest, start=0, count=cma_clips, step=2))
    val_clips = _with_quiet_copies(load_manifest_clips(manifest, start=1, count=cma_clips, step=2))
    fit_set = build_calibration_set(q_weights, fit_clips, nonspeech, ane_ln=ane_ln)
    val_set = build_calibration_set(q_weights, val_clips, nonspeech, ane_ln=ane_ln)

    # 1. Optional breath-subspace projection on Q4-quantized h_23, accepted only if val doesn't regress.
    breath_committed = False
    breath_metrics: dict[str, Any] = {}
    speech_wavs = cached_speech_wavs(root)
    noise_h23, speech_h23 = _collect_h23_activations(q_weights, pieces, speech_wavs or None, ane_ln=ane_ln)
    cand_breath, breath_rep = suppress_breath_subspace(q_weights, noise_h23, speech_h23)
    breath_metrics = dict(breath_rep.metrics)
    if breath_rep.changed_tensors:
        # joint.enc changed: re-encode against cand_breath? No — fit/val enc_proj is enc(h_23), so encode once more.
        cand_fit = build_calibration_set(cand_breath, fit_clips, nonspeech, ane_ln=ane_ln)
        cand_val = build_calibration_set(cand_breath, val_clips, nonspeech, ane_ln=ane_ln)
        head_before = TdtHead.from_weights(q_weights)
        head_after = TdtHead.from_weights(cand_breath)
        v_before = score_head_variants(head_before, pieces, val_set)[0]
        v_after = score_head_variants(head_after, pieces, cand_val)[0]
        if (
            strictly_better(v_after, v_before)
            and v_after.nonspeech_tokens <= v_before.nonspeech_tokens
            and v_after.norm_wer_pct <= v_before.norm_wer_pct
        ):
            q_weights = cand_breath
            fit_set = cand_fit
            val_set = cand_val
            breath_committed = True

    # 2. Bounded CMA-ES head refinement strictly gated on fit + val.
    token_ids = (
        ()
        if head_mode == "global"
        else tuple(resolve_piece_ids(pieces, DEFAULT_CONTROL_PIECES).values())[: MAX_HEAD_DIM - 8]
    )
    space = HeadParamSpace(token_ids=token_ids, max_abs_blank=max_abs_blank)
    outcome = refine_head(
        space,
        TdtHead.from_weights(q_weights),
        pieces,
        fit_set,
        val_set,
        max_evals=max_evals,
        seed=seed,
    )
    if outcome.committed:
        q_weights = space.apply(q_weights, outcome.x)

    # 3. Re-quantize only joint.enc against the quantized encoder layers 0..23 hidden states.
    if breath_committed or outcome.committed:
        ref = ParakeetMLX.from_weights(q_weights, [], dtype=mx.float32)
        ref.use_ane_layer_norm(ane_ln)
        h23_list: list[np.ndarray] = []
        for clip in clips:
            mel_np, _ = compute_mel(np.asarray(clip, dtype=np.float32), mag_mode=MagMode.L2)
            _, states = ref.encode_all(mx.array(mel_np, dtype=mx.float32), return_hidden=True)
            assert states is not None
            mx.eval(states[-1])
            h23_list.append(np.array(states[-1][0], dtype=np.float32))
        second_moment, mu, _ = activation_moments([h.reshape(-1, h.shape[-1]).astype(np.float64) for h in h23_list])
        cov = centered_covariance(second_moment, mu)
        w_enc = np.asarray(q_weights["joint.enc.weight"], dtype=np.float32)
        b_enc = np.asarray(q_weights["joint.enc.bias"], dtype=np.float32)
        enc_prec = _layer_precisions("enc", mode, q8_outliers, q4_outliers)
        if enc_prec == "fp16":
            w_enc_q = np.clip(w_enc, -FP16_MAX, FP16_MAX).astype(np.float16).astype(np.float32)
        else:
            w_enc_q = gptq_quantize_matrix(
                w_enc, 2.0 * cov, enc_prec, damp_frac=damp_frac, blocksize=blocksize, group_size=group_size
            )
        b_enc_q = gptq_bias_correction(w_enc, w_enc_q, b_enc, mu, weight_scale=1.0)
        q_weights["joint.enc.weight"] = w_enc_q
        q_weights["joint.enc.bias"] = b_enc_q
        ops_out["enc"] = w_enc_q
        biases_out["joint.enc.bias"] = b_enc_q

    report = {
        "breath_committed": breath_committed,
        "breath_metrics": breath_metrics,
        "head_cma_committed": bool(outcome.committed),
        "head_cma": outcome.to_dict(space, pieces),
    }
    return q_weights, ops_out, biases_out, report


__all__ = [
    "CALIBRATION_LANGUAGES",
    "CALIBRATION_LOCALE_VOICES",
    "CALIBRATION_PROMPTS",
    "MULTILINGUAL_CALIBRATION_PROMPTS",
    "activation_moments",
    "apply_gptq_ops_to_weights",
    "calibrate_head_for_quantized_encoder",
    "calibration_locale_voice",
    "calibration_prompt_schedule",
    "centered_covariance",
    "cholesky_hessian_inv_upper",
    "compute_parakeet_outlier_sets",
    "discover_wav_paths",
    "expected_parakeet_linear_ops",
    "forced_fp16_linear_ops",
    "generate_calibration_clips",
    "gptq_bias_correction",
    "gptq_quantize_linear",
    "gptq_quantize_matrix",
    "load_calibration_clips",
    "parakeet_linear_ops_f32",
    "q4_group_uni_rel",
    "read_audio_16k_f32",
    "resolve_manifest_wav_paths",
    "run_sequential_parakeet_gptq",
    "weighted_kmeans_1d_fp16",
]
