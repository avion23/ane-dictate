"""Activation-covariance (Sigma_X) GPTQ math and calibration clip loaders for CoreML q4 (4-bit LUT) & q8 (INT8)."""

from __future__ import annotations

import json
import math
import tempfile
import warnings
import wave
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy.io import wavfile as scipy_wavfile
from scipy.linalg import solve_triangular
from scipy.signal import resample_poly

from ane_weights.acoustics import AcousticCondition, apply_condition, condition_for_index
from ane_weights.audio import installed_say_voices, read_wav_f32, synthesize_say, write_wav_f32
from ane_weights.policy import FP16_MAX, Q8_FP16_SCALE_FLOOR, Q8_INT8_MAX
from ane_weights.types import RATE

_MANIFEST_SUFFIXES = (".json", ".jsonl")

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

    with tempfile.TemporaryDirectory() as tmp:
        _run(Path(tmp))
    clips = [
        _disturb_clip(rng, clip, idx, [other for j, other in enumerate(raw) if j != idx])
        for idx, clip in enumerate(raw)
    ]
    if calib_dir is not None:
        for idx, clip in enumerate(clips):
            path = calib_dir / f"calib_{idx:02d}.wav"
            write_wav_f32(path, clip)
            clips[idx] = read_wav_f32(path)
    return clips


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


def manifest_rows(manifest_path: Path) -> list[dict[str, Any]]:
    """Canonical JSON/JSONL rows shared by calibration and split auditing."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest file: {manifest_path}")
    text = manifest_path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"{manifest_path}: empty manifest")
    split = None
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        entries = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        if isinstance(parsed, dict) and manifest_path.suffix == ".jsonl":
            entries = [parsed]
        elif isinstance(parsed, dict):
            split = parsed.get("split")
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

    rows = []
    for idx, entry in enumerate(entries):
        if isinstance(entry, str):
            entry = {"wav": entry}
        if not isinstance(entry, dict):
            raise ValueError(f"{manifest_path}: entry {idx} must be an object or WAV path")
        row: dict[str, Any] = dict(entry)
        if split is not None:
            if row.setdefault("split", split) != split:
                raise ValueError(f"{manifest_path}: conflicting split for entry {idx}")
        for key in ("wav", "audio", "path", "file", "wav_path", "audio_path"):
            if entry.get(key):
                row["wav"] = manifest_path.parent / entry[key]
                break
        rows.append(row)
    return rows


def resolve_manifest_wav_paths(manifest_path: Path) -> list[Path]:
    """Resolve WAVs only against the manifest, never the caller's working directory."""
    wav_paths: list[Path] = []
    for idx, entry in enumerate(manifest_rows(manifest_path)):
        split = str(entry.get("split", "")).lower().strip()
        if split.startswith(("eval", "test", "dev", "valid", "heldout", "held-out")):
            raise ValueError(f"{manifest_path}: refusing calibration on held-out split {split!r}")
        p = entry.get("wav")
        if not p:
            raise ValueError(f"{manifest_path}: entry {idx} missing audio path key")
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
    diag_abs_max = float(np.max(np.abs(diag))) if diag.size else 1.0
    if float(np.min(diag)) < -1e-12 * max(diag_abs_max, 1.0):
        raise ValueError(f"Hessian has materially negative diagonal entries (min={float(np.min(diag)):.3e})")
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
    """Computes Hessian-weighted 1D Lloyd k-means centroids quantized to unique FP16 values."""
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
    if vals_arr.ndim != 2 or cw_raw.shape != (vals_arr.shape[1],):
        raise ValueError(f"Expected one col_weights entry per column, got {cw_raw.shape} for {vals_arr.shape}")
    if not np.all(np.isfinite(cw_raw)):
        raise ValueError("col_weights contains non-finite entries")
    if np.any(cw_raw < 0.0):
        raise ValueError(f"col_weights must be non-negative (min={float(np.min(cw_raw)):.3e})")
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
    if np.any(np.abs(w_raw) > FP16_MAX):
        raise ValueError("Weight matrix exceeds FP16 range")
    if w_raw.ndim == 0:
        raise ValueError("Expected weight matrix with ndim >= 1")
    w_orig = np.array(w_raw, dtype=np.float64, copy=True).reshape(orig_shape[0], -1)
    w = w_orig.copy()
    out_c, in_c = w.shape
    if out_c == 0 or in_c == 0:
        return np.asarray(w_f32, dtype=np.float32).copy()
    if mode == "q4" and out_c % group_size:
        raise ValueError(f"out_c={out_c} must be divisible by group_size={group_size}")
    if mode == "q4" and n_centroids > 16:
        raise ValueError("Q4 LUTs support at most 16 centroids")
    if hessian.shape != (in_c, in_c):
        raise ValueError(f"Expected Hessian shape {(in_c, in_c)}, got {hessian.shape}")

    u_inv = cholesky_hessian_inv_upper(hessian, damp_frac=damp_frac)
    u_diag = np.diag(u_inv)
    u_diag_max = float(np.max(u_diag)) if u_diag.size else 0.0
    dk_floor = max(u_diag_max * 1e-12, 1e-300)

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
        c_mat = np.empty((out_c // group_size, n_centroids), dtype=np.float64)
        for g_idx, r0 in enumerate(range(0, out_c, group_size)):
            cents = weighted_kmeans_1d_fp16(w[r0:r0 + group_size], col_importance, n_centroids=n_centroids)
            c_mat[g_idx] = np.pad(cents, (0, n_centroids - cents.size), mode="edge")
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

    q_out = np.empty_like(w)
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
            q_col = np.clip(np.rint(col * inv_scales), -Q8_INT8_MAX, Q8_INT8_MAX) * scales
            pinned = pin_rows[pin_starts[i1 + k] : pin_starts[i1 + k + 1]]
            q_col[pinned] = peak_q[pinned]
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

    try:
        np.linalg.cholesky(cov)
        return cov
    except np.linalg.LinAlgError:
        pass

    mean_diag = float(np.mean(np.diag(cov)))
    jitter = (mean_diag * 1e-12) if mean_diag > 0.0 else 1e-12
    cov_j = cov + jitter * np.eye(cov.shape[0], dtype=np.float64)
    cov_j = 0.5 * (cov_j + cov_j.T)
    try:
        np.linalg.cholesky(cov_j)
        return cov_j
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
    if not np.all(np.isfinite(b_hat)) or np.any(np.abs(b_hat) > np.finfo(np.float32).max):
        raise ValueError("gptq_bias_correction produced non-finite bias")
    return b_hat.astype(np.float32)


__all__ = [
    "CALIBRATION_LANGUAGES",
    "CALIBRATION_LOCALE_VOICES",
    "CALIBRATION_PROMPTS",
    "MULTILINGUAL_CALIBRATION_PROMPTS",
    "calibration_locale_voice",
    "calibration_prompt_schedule",
    "centered_covariance",
    "cholesky_hessian_inv_upper",
    "discover_wav_paths",
    "generate_calibration_clips",
    "gptq_bias_correction",
    "gptq_quantize_matrix",
    "load_calibration_clips",
    "manifest_rows",
    "read_audio_16k_f32",
    "resolve_manifest_wav_paths",
    "weighted_kmeans_1d_fp16",
]
