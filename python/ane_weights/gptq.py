"""Activation-covariance (Sigma_X) GPTQ math and calibration clip loaders for CoreML q4 (4-bit LUT) & q8 (INT8)."""

from __future__ import annotations

import hashlib
import json
import math
import tempfile
import warnings
import wave
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy.io import wavfile as scipy_wavfile
from scipy.linalg import lapack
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


# Calibration prompts in all 14 Cohere-supported languages, three each (42 total; 62 with CALIBRATION_PROMPTS).
# First six stay EN/DE/FR/ES/IT/NL so calibration_prompt_schedule(12) still covers the six EU gate languages.
# Disjoint from CALIBRATION_PROMPTS, tts_corpus, bench/latency.py and every evaluation set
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
    # Additional 8 Cohere languages (ar, el, ja, ko, pl, pt, vi, zh), 3 disjoint prompts each.
    ("ar", 170, "سجل مراقب المنارة سبع سفن شحن قبل نزول الضباب الكثيف على الميناء."),
    ("ar", 180, "يرجى إرسال التقرير المحدث إلى المهندس قبل مساء يوم الخميس."),
    ("ar", 165, "يجمع الباحثون عينات المياه من النهر الجبلي كل صباح مبكر."),
    ("el", 170, "Ο φάρος στο λιμάνι φωτίζει τα καράβια όταν πέφτει πυκνή ομίχλη."),
    ("el", 180, "Παρακαλώ στείλτε τα διορθωμένα σχέδια στον αρχιτέκτονα πριν την Παρασκευή."),
    ("el", 165, "Οι ψαράδες επιστρέφουν στο λιμάνι μόλις αρχίζει να φυσάει βοριάς."),
    ("ja", 170, "港の灯台守は霧が降りる前に七隻の貨物船を記録しました。"),
    ("ja", 180, "木曜日の夕方までに修正された図面を担当者へ送ってください。"),
    ("ja", 165, "研究員は早朝に山の川から水質の標本を採取します。"),
    ("ko", 170, "등대지기는 안개가 끼기 전에 화물선 일곱 척을 기록했습니다."),
    ("ko", 180, "목요일 저녁까지 수정된 설계 도면을 담당자에게 보내 주세요."),
    ("ko", 165, "연구원들은 이른 아침마다 산골 계곡에서 수질 시료를 채취합니다."),
    ("pl", 170, "Latarnik zanotował siedem statków towarowych zanim nad portem opadła gęsta mgła."),
    ("pl", 180, "Proszę wysłać poprawiony projekt do inspektora przed czwartkowym wieczorem."),
    ("pl", 165, "Rybacy wracają do portu gdy tylko zaczyna wiać silny wiatr z północy."),
    ("pt", 170, "O faroleiro registou sete navios cargueiros antes de o nevoeiro cobrir o porto."),
    ("pt", 180, "Poderia enviar a planta revista ao engenheiro até quinta-feira à noite?"),
    ("pt", 165, "Os pescadores regressam à doca quando o vento do norte começa a soprar."),
    ("vi", 170, "Người gác hải đăng ghi lại bảy tàu chở hàng trước khi sương mù phủ kín cảng."),
    ("vi", 180, "Vui lòng gửi bản vẽ đã chỉnh sửa cho kỹ sư trước tối thứ Năm."),
    ("vi", 165, "Các nhà nghiên cứu lấy mẫu nước suối vào mỗi buổi sáng sớm trên núi."),
    ("zh", 170, "灯塔守望员在浓雾笼罩港口前记录了七艘货轮的航行时间。"),
    ("zh", 180, "请在周四傍晚之前将修改后的图纸发送给负责工程师。"),
    ("zh", 165, "研究人员每天清晨都在高山溪流旁采集水质样本。"),
)
CALIBRATION_LANGUAGES: tuple[str, ...] = (
    "en",
    "de",
    "fr",
    "es",
    "it",
    "nl",
    "ar",
    "el",
    "ja",
    "ko",
    "pl",
    "pt",
    "vi",
    "zh",
)

# macOS `say` voices of each language by the name `installed_say_voices` lists them under, best first. Names shared
# by several locales (Eddy, Flo, Reed, ...) are left out: `say -v Eddy` picks a locale of its own choosing.
CALIBRATION_LOCALE_VOICES: dict[str, tuple[str, ...]] = {
    "en": ("Samantha", "Daniel", "Karen", "Moira", "Rishi", "Tessa"),
    "de": ("Anna", "Petra", "Markus", "Viktor", "Helena"),
    "fr": ("Thomas", "Jacques", "Amélie", "Audrey"),
    "es": ("Mónica", "Paulina", "Jorge", "Marisol"),
    "it": ("Alice", "Luca", "Federica", "Paola"),
    "nl": ("Xander", "Ellen", "Claire"),
    "ar": ("Majed",),
    "el": ("Melina",),
    "ja": ("Kyoko",),
    "ko": ("Yuna",),
    "pl": ("Zosia",),
    "pt": ("Joana", "Luciana"),
    "vi": ("Linh",),
    "zh": ("Tingting", "Meijia", "Sinji"),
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
    """The first `num_clips` calibration prompts (all 62 for None) as (language, voice or None, rate, text).

    CALIBRATION_PROMPTS (20 English, each with its own voice) and MULTILINGUAL_CALIBRATION_PROMPTS (42 across all
    14 Cohere languages, voice chosen per language at synthesis) alternate 1:1, so >= 28 clips cover all 14 languages;
    what is left of the longer list follows.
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
    chosen_voices: list[str | None] = []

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
            chosen_voices.append(voice)
            raw.append(np.asarray(synth(text, wav_path, voice, rate), dtype=np.float32))

    with tempfile.TemporaryDirectory() as tmp:
        _run(Path(tmp))
    clips = [
        _disturb_clip(rng, clip, idx, [other for j, other in enumerate(raw) if j != idx])
        for idx, clip in enumerate(raw)
    ]
    if calib_dir is not None:
        manifest_entries: list[dict[str, Any]] = []
        calib_dir = Path(calib_dir)
        calib_dir.mkdir(parents=True, exist_ok=True)
        for idx, clip in enumerate(clips):
            wav_name = f"calib_{idx:02d}.wav"
            path = calib_dir / wav_name
            write_wav_f32(path, clip)
            clips[idx] = read_wav_f32(path)
            lang, _, rate, text = schedule[idx]
            manifest_entries.append(
                {
                    "id": f"calib_{idx:02d}",
                    "wav": wav_name,
                    "lang": lang,
                    "voice": chosen_voices[idx],
                    "rate": rate,
                    "text": text,
                    "split": "calib",
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
            )
        (calib_dir / "manifest.json").write_text(
            json.dumps(manifest_entries, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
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


def _cholesky_hessian_inv_and_factor(
    hessian: np.ndarray,
    damp_frac: float = 0.01,
    *,
    diagnostics: dict[str, Any] | None = None,
    need_factor: bool = False,
) -> tuple[np.ndarray, np.ndarray | None, dict[str, Any]]:
    """Computes upper Cholesky U of H_reg^{-1} (H_reg^{-1} = U.T @ U) and optional factor F (H_reg = F @ F.T)."""
    h = np.array(hessian, dtype=np.float64, copy=True)
    if h.ndim != 2 or h.shape[0] != h.shape[1]:
        raise ValueError(f"Expected square Hessian, got {h.shape}")
    if not math.isfinite(damp_frac) or damp_frac < 0.0:
        raise ValueError(f"damp_frac must be finite and >= 0, got {damp_frac}")
    dim = h.shape[0]
    if dim == 0:
        info: dict[str, Any] = {
            "method": "cholesky",
            "damp_attempts": 0,
            "damp_used": 0.0,
            "dead_diagonal_count": 0,
            "fallback_used": False,
        }
        if diagnostics is not None:
            diagnostics.update(info)
        z = np.zeros((0, 0), dtype=np.float64)
        return z, (z.copy() if need_factor else None), info
    if not np.all(np.isfinite(h)):
        raise ValueError("Hessian contains non-finite entries")

    h += h.T
    h *= 0.5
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

    diag_idx = np.diag_indices(dim)
    if damp_frac > 0.0:
        damps = [damp_frac * m * mean_diag for m in (1.0, 2.0, 5.0, 10.0, 50.0, 200.0, 1000.0, 1e4, 1e5)]
    else:
        damps = [0.0] + [1e-6 * m * mean_diag for m in (1.0, 10.0, 100.0, 1000.0, 1e4, 1e5)]

    prev_damp = 0.0
    h_reg = h
    for attempt, damp in enumerate(damps):
        try:
            delta_damp = damp - prev_damp
            if delta_damp != 0.0:
                h_reg[diag_idx] += delta_damp
                prev_damp = damp
            # Reverse order so lower Cholesky inverse reverses back into exact upper Cholesky of H_reg^{-1},
            # and reversing l_rev directly yields upper R with R @ R.T == H_reg without a second Cholesky.
            # LAPACK dtrtri inverts triangular L in N^3/3 FLOPs without allocating an N x N identity matrix.
            l_rev = np.linalg.cholesky(h_reg[::-1, ::-1])
            l_rev_inv, tri_info = lapack.dtrtri(l_rev, lower=1, unitdiag=0, overwrite_c=0)
            if tri_info != 0:
                continue
            u_inv = np.triu(l_rev_inv[::-1, ::-1])
            del l_rev_inv
            if np.all(np.isfinite(u_inv)) and np.all(np.diag(u_inv) > 0.0):
                escalated = attempt > 0
                if escalated:
                    warnings.warn(
                        f"cholesky_hessian_inv_upper escalated damping to {damp:.3e} "
                        f"(attempt {attempt + 1}/{len(damps)})",
                        RuntimeWarning,
                        stacklevel=3,
                    )
                info = {
                    "method": "cholesky_escalated" if escalated else "cholesky",
                    "damp_attempts": attempt + 1,
                    "damp_used": float(damp),
                    "dead_diagonal_count": dead_count,
                    "fallback_used": escalated,
                }
                if diagnostics is not None:
                    diagnostics.update(info)
                f_reg = np.ascontiguousarray(np.triu(l_rev[::-1, ::-1])) if need_factor else None
                return u_inv, f_reg, info
        except np.linalg.LinAlgError:
            continue

    if prev_damp != 0.0:
        h[diag_idx] -= prev_damp

    # Indefinite/severely corrupted fallback: spectral PSD projection + QR preserves off-diagonal structure.
    floor = max(damp_frac, 1e-6) * mean_diag
    try:
        eigvals, eigvecs = np.linalg.eigh(h)
        eigvals_psd = np.maximum(eigvals, floor)
        sqrt_e = np.sqrt(eigvals_psd)
        inv_sqrt = 1.0 / sqrt_e
        factor = inv_sqrt[:, None] * eigvecs.T
        _, r = np.linalg.qr(factor, mode="reduced")
        signs = np.where(np.diag(r) < 0.0, -1.0, 1.0)
        u_inv = np.triu(signs[:, None] * r)
        if np.all(np.isfinite(u_inv)) and np.all(np.diag(u_inv) > 0.0):
            warnings.warn(
                f"cholesky_hessian_inv_upper fell back to eigh+QR PSD projection (floor={floor:.3e})",
                RuntimeWarning,
                stacklevel=3,
            )
            info = {
                "method": "eigh_qr",
                "damp_attempts": len(damps),
                "damp_used": float(floor),
                "dead_diagonal_count": dead_count,
                "fallback_used": True,
            }
            if diagnostics is not None:
                diagnostics.update(info)
            f_reg = None
            if need_factor:
                _, r_fwd = np.linalg.qr(sqrt_e[:, None] * eigvecs.T, mode="reduced")
                f_reg = np.ascontiguousarray(r_fwd.T)
            return u_inv, f_reg, info
    except np.linalg.LinAlgError:
        pass

    warnings.warn(
        f"cholesky_hessian_inv_upper fell back to diagonal inverse (floor={floor:.3e})",
        RuntimeWarning,
        stacklevel=3,
    )
    info = {
        "method": "diagonal",
        "damp_attempts": len(damps),
        "damp_used": float(floor),
        "dead_diagonal_count": dead_count,
        "fallback_used": True,
    }
    if diagnostics is not None:
        diagnostics.update(info)
    diag_psd = np.maximum(np.diag(h) + floor, max(floor, 1e-300))
    f_reg = np.diag(np.sqrt(diag_psd)) if need_factor else None
    return np.diag(1.0 / np.sqrt(diag_psd)), f_reg, info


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
    u_inv, _, _ = _cholesky_hessian_inv_and_factor(
        hessian, damp_frac=damp_frac, diagnostics=diagnostics, need_factor=False
    )
    return u_inv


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


def searchsorted_2d_left(b_v: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Vectorized branchless flat-indexed 2D lower-bound searchsorted (side='left') across G sorted rows."""
    n_g, b_len = b_v.shape
    if b_len == 0 or q.size == 0:
        return np.zeros(q.shape, dtype=np.intp)
    b_flat = np.ascontiguousarray(b_v).ravel()
    offsets_m1 = (np.arange(n_g, dtype=np.intp) * b_len - 1)[:, None]
    idx = np.zeros(q.shape, dtype=np.intp)
    cand = np.empty(q.shape, dtype=np.intp)
    probe = np.empty(q.shape, dtype=np.intp)
    cmp = np.empty(q.shape, dtype=np.bool_)
    step = 1 << (int(b_len).bit_length() - 1)
    while step > 0:
        np.add(idx, step, out=cand)
        np.minimum(cand, b_len, out=cand)
        np.add(offsets_m1, cand, out=probe)
        np.less(b_flat[probe], q, out=cmp)
        np.copyto(idx, cand, where=cmp)
        step >>= 1
    return idx


def batched_greedy_d2_kmeans_1d_fp16(
    values_3d: np.ndarray,
    col_weights: np.ndarray,
    *,
    row_weights: np.ndarray | None = None,
    n_centroids: int = 16,
    n_iter: int = 64,
) -> np.ndarray:
    """Exact 1D Voronoi-interval prefix-sum Greedy-D2 + Lloyd-Max FP16 solver across G row groups."""
    if n_centroids < 1:
        raise ValueError(f"n_centroids must be >= 1, got {n_centroids}")
    if n_iter < 0:
        raise ValueError(f"n_iter must be >= 0, got {n_iter}")

    raw_arr = np.asarray(values_3d)
    if raw_arr.ndim != 3:
        raise ValueError(f"Expected 3D values_3d [G, R, C], got shape {raw_arr.shape}")
    n_groups, n_rows, n_cols = raw_arr.shape
    if n_groups == 0 or n_rows == 0 or n_cols == 0:
        return np.zeros((n_groups, n_centroids), dtype=np.float64)
    if not np.all(np.isfinite(raw_arr)):
        raise ValueError("values_3d contains non-finite entries")

    cw_raw = np.asarray(col_weights, dtype=np.float64)
    if cw_raw.shape != (n_cols,):
        raise ValueError(f"Expected one col_weights entry per column, got {cw_raw.shape} for {(n_rows, n_cols)}")
    if not np.all(np.isfinite(cw_raw)):
        raise ValueError("col_weights contains non-finite entries")
    if np.any(cw_raw < 0.0):
        raise ValueError(f"col_weights must be non-negative (min={float(np.min(cw_raw)):.3e})")
    cw_max = float(np.max(cw_raw)) if cw_raw.size else 0.0
    cw = np.maximum(cw_raw / cw_max, 1e-12) if cw_max > 0.0 else np.ones(n_cols, dtype=np.float64)

    if row_weights is not None:
        rw_raw = np.asarray(row_weights, dtype=np.float64)
        if rw_raw.shape != (n_groups, n_rows):
            raise ValueError(f"Expected row_weights shape {(n_groups, n_rows)}, got {rw_raw.shape}")
        if not np.all(np.isfinite(rw_raw)) or np.any(rw_raw < 0.0):
            raise ValueError("row_weights must be finite and non-negative")
        rw_max = np.max(rw_raw, axis=1, keepdims=True)
        rw = np.where(rw_max > 0.0, np.maximum(rw_raw / np.where(rw_max > 0.0, rw_max, 1.0), 1e-12), 1.0)
    else:
        rw = None

    m_elems = n_rows * n_cols
    tail_k = 32
    mid_bins = 256
    max_bins = 2 * tail_k + mid_bins  # 320 <= 512
    b_len = m_elems if m_elems <= max_bins else max_bins
    b_v = np.empty((n_groups, b_len), dtype=np.float64)
    b_w = np.empty((n_groups, b_len), dtype=np.float64)
    b_wv = np.empty((n_groups, b_len), dtype=np.float64)

    uniform_weights = rw is None and float(np.min(cw)) == float(np.max(cw))
    edges = np.linspace(0, m_elems - 2 * tail_k, mid_bins + 1, dtype=np.int64) if m_elems > max_bins else None
    unif_w_val = max(float(cw[0]), 1e-30) if uniform_weights else 1.0
    unif_w_red = (
        (np.diff(edges).astype(np.float64) * unif_w_val)[None, :]
        if (uniform_weights and edges is not None)
        else None
    )
    use_hist_f16 = (not uniform_weights) and m_elems >= 32768 and n_groups <= 4
    use_u64_key_sort = (not uniform_weights) and (not use_hist_f16) and m_elems <= np.iinfo(np.uint32).max
    idx_u64 = np.arange(m_elems, dtype=np.uint64)[None, :] if use_u64_key_sort else None
    pow2_cols = (n_cols & (n_cols - 1)) == 0
    tile_g = max(1, min(n_groups, max(1, (4 * 1024 * 1024) // max(1, m_elems * 8)) * 8))
    if use_hist_f16:
        b_len_h = 1024
        b_v = np.empty((n_groups, b_len_h), dtype=np.float64)
        b_w = np.empty((n_groups, b_len_h), dtype=np.float64)
        b_wv = np.empty((n_groups, b_len_h), dtype=np.float64)
        cw_pos = np.maximum(cw, 1e-30)
        for gg in range(n_groups):
            vf_g = np.clip(raw_arr[gg], -FP16_MAX, FP16_MAX).astype(np.float32, copy=False)
            f16_g = vf_g.astype(np.float16)
            u16 = f16_g.view(np.uint16).ravel()
            # Strict ascending order over finite FP16 domain [-65504, +65504], merging -0.0 into +0.0 at 32768.
            key = np.where(u16 >= np.uint16(0x8000), np.uint16(0xFFFF) - u16, u16 + np.uint16(0x8000))
            key[u16 == np.uint16(0x8000)] = np.uint16(0x8000)
            if rw is None:
                wf_g = np.broadcast_to(cw_pos[None, :], (n_rows, n_cols)).ravel()
            else:
                wf_g = (np.maximum(rw[gg], 1e-30)[:, None] * cw_pos[None, :]).ravel()
            cnt_h = np.bincount(key, minlength=65536)
            nz = np.flatnonzero(cnt_h)
            if nz.size == 0:
                b_v[gg] = 0.0
                b_w[gg] = 1e-30
                b_wv[gg] = 0.0
                continue
            w_h_all = np.bincount(key, weights=wf_g, minlength=65536)
            wv_h_all = np.bincount(key, weights=wf_g * vf_g.ravel().astype(np.float64), minlength=65536)
            u_cnt = cnt_h[nz].astype(np.int64)
            u_w = w_h_all[nz]
            u_wv = wv_h_all[nz]
            u_v = u_wv / np.maximum(u_w, 1e-300)
            n_nz = int(nz.size)
            if n_nz <= b_len_h:
                b_v[gg, :n_nz] = u_v
                b_w[gg, :n_nz] = u_w
                b_wv[gg, :n_nz] = u_wv
                if n_nz < b_len_h:
                    b_v[gg, n_nz:] = u_v[-1]
                    b_w[gg, n_nz:] = 0.0
                    b_wv[gg, n_nz:] = 0.0
                continue
            # Preserve exact extreme tail elements (by cumulative count, not unique FP16 value count).
            cum_all = np.cumsum(u_cnt)
            tot_all = int(cum_all[-1])
            k_lo = min(n_nz // 4, int(np.searchsorted(cum_all, tail_k, side="right")) + 1)
            k_hi_pos = int(np.searchsorted(cum_all, max(tot_all - tail_k, 0), side="left"))
            k_hi = min(n_nz // 4, max(1, n_nz - k_hi_pos))
            mid_n = b_len_h - k_lo - k_hi
            mid_cnt = u_cnt[k_lo : n_nz - k_hi]
            mid_w = u_w[k_lo : n_nz - k_hi]
            mid_wv = u_wv[k_lo : n_nz - k_hi]
            mid_v = u_v[k_lo : n_nz - k_hi]
            if mid_cnt.size <= mid_n:
                b_v[gg, :n_nz] = u_v
                b_w[gg, :n_nz] = u_w
                b_wv[gg, :n_nz] = u_wv
                if n_nz < b_len_h:
                    b_v[gg, n_nz:] = u_v[-1]
                    b_w[gg, n_nz:] = 0.0
                    b_wv[gg, n_nz:] = 0.0
                continue
            cum_c = np.cumsum(mid_cnt)
            tot_c = int(cum_c[-1])
            bin_id = np.clip((cum_c * mid_n - 1) // max(tot_c, 1), 0, mid_n - 1)
            m_w = np.bincount(bin_id, weights=mid_w, minlength=mid_n)
            m_wv = np.bincount(bin_id, weights=mid_wv, minlength=mid_n)
            m_active = m_w > 0.0
            m_v = np.empty(mid_n, dtype=np.float64)
            m_v[m_active] = m_wv[m_active] / np.maximum(m_w[m_active], 1e-300)
            if not bool(np.all(m_active)):
                last_v = float(mid_v[0])
                for bi in range(mid_n):
                    if m_active[bi]:
                        last_v = float(m_v[bi])
                    else:
                        m_v[bi] = last_v
            b_v[gg, :k_lo] = u_v[:k_lo]
            b_v[gg, k_lo : k_lo + mid_n] = m_v
            b_v[gg, k_lo + mid_n :] = u_v[n_nz - k_hi :]
            b_w[gg, :k_lo] = u_w[:k_lo]
            b_w[gg, k_lo : k_lo + mid_n] = m_w
            b_w[gg, k_lo + mid_n :] = u_w[n_nz - k_hi :]
            b_wv[gg, :k_lo] = u_wv[:k_lo]
            b_wv[gg, k_lo : k_lo + mid_n] = m_wv
            b_wv[gg, k_lo + mid_n :] = u_wv[n_nz - k_hi :]
        b_len = b_len_h
        g_loop_skip = True
    else:
        g_loop_skip = False

    for g0 in ([] if g_loop_skip else range(0, n_groups, tile_g)):
        g1 = min(n_groups, g0 + tile_g)
        tg = g1 - g0
        if uniform_weights:
            vs_t = np.clip(raw_arr[g0:g1], -FP16_MAX, FP16_MAX).astype(np.float32, copy=True).reshape(tg, m_elems)
            vs_t.sort(axis=1)
            if m_elems <= max_bins:
                v64 = vs_t.astype(np.float64)
                b_v[g0:g1] = v64
                b_w[g0:g1] = unif_w_val
                b_wv[g0:g1] = v64 * unif_w_val
            else:
                if edges is None or unif_w_red is None:
                    raise RuntimeError("Compressed bin reduction requires initialized edges and uniform weights")
                v_mid = vs_t[:, tail_k:-tail_k].astype(np.float64)
                wv_red = np.add.reduceat(v_mid, edges[:-1], axis=1) * unif_w_val
                v_red = np.clip(
                    wv_red / np.maximum(unif_w_red, 1e-300), v_mid[:, edges[:-1]], v_mid[:, edges[1:] - 1]
                )
                v_lo = vs_t[:, :tail_k].astype(np.float64)
                v_hi = vs_t[:, -tail_k:].astype(np.float64)
                b_v[g0:g1, :tail_k] = v_lo
                b_v[g0:g1, tail_k:-tail_k] = v_red
                b_v[g0:g1, -tail_k:] = v_hi
                b_w[g0:g1, :tail_k] = unif_w_val
                b_w[g0:g1, tail_k:-tail_k] = unif_w_red
                b_w[g0:g1, -tail_k:] = unif_w_val
                b_wv[g0:g1, :tail_k] = v_lo * unif_w_val
                b_wv[g0:g1, tail_k:-tail_k] = wv_red
                b_wv[g0:g1, -tail_k:] = v_hi * unif_w_val
            continue

        if use_u64_key_sort:
            if idx_u64 is None:
                raise RuntimeError("u64 key sort requires initialized idx_u64")
            vt = np.clip(raw_arr[g0:g1], -FP16_MAX, FP16_MAX).astype(np.float32, copy=True).reshape(tg, m_elems)
            u32 = vt.view(np.uint32)
            u32[u32 == np.uint32(0x80000000)] = np.uint32(0)
            sgn = u32 >> np.uint32(31)
            u32 ^= (-sgn.astype(np.int32)).view(np.uint32) | np.uint32(0x80000000)
            pk = (u32.astype(np.uint64) << np.uint64(32)) | idx_u64
            del vt, u32, sgn
            pk.sort(axis=1)
            ks = (pk >> np.uint64(32)).astype(np.uint32)
            isgn = (ks >> np.uint32(31)) ^ np.uint32(1)
            ks ^= (-isgn.astype(np.int32)).view(np.uint32) | np.uint32(0x80000000)
            vs_f = ks.view(np.float32)
            ord_i = (pk & np.uint64(0xFFFFFFFF)).astype(np.intp)
            del pk, isgn
        else:
            vf = np.clip(raw_arr[g0:g1].astype(np.float64, copy=False), -FP16_MAX, FP16_MAX).reshape(tg, m_elems)
            ord_i = np.argsort(vf, axis=1, kind="quicksort")
            vs_f = np.take_along_axis(vf, ord_i, axis=1)

        if rw is None:
            col_idx = (ord_i & (n_cols - 1)) if pow2_cols else (ord_i % n_cols)
            ws_t = np.maximum(cw[col_idx], 1e-30)
            del col_idx
        else:
            wf_1d = (rw[g0:g1, :, None] * cw[None, None, :]).ravel()
            roff = (np.arange(tg, dtype=np.intp) * m_elems)[:, None]
            ws_t = np.maximum(wf_1d[roff + ord_i], 1e-30)
            del wf_1d
        del ord_i

        if m_elems <= max_bins:
            v64 = vs_f.astype(np.float64, copy=False)
            b_v[g0:g1] = v64
            b_w[g0:g1] = ws_t
            b_wv[g0:g1] = ws_t * v64
        else:
            if edges is None:
                raise RuntimeError("Compressed bin reduction requires initialized edges")
            v_mid = vs_f[:, tail_k:-tail_k].astype(np.float64, copy=False)
            w_mid = ws_t[:, tail_k:-tail_k]
            w_red = np.add.reduceat(w_mid, edges[:-1], axis=1)
            wv_red = np.add.reduceat(w_mid * v_mid, edges[:-1], axis=1)
            # Clamp each reduced bin mean to its exact sorted bin interval [lo, hi] so float64 rounding never creates
            # -1 ULP inversions in b_v across constant plateaus (required for exact np.searchsorted).
            v_red = np.clip(wv_red / np.maximum(w_red, 1e-300), v_mid[:, edges[:-1]], v_mid[:, edges[1:] - 1])
            v_lo = vs_f[:, :tail_k].astype(np.float64, copy=False)
            v_hi = vs_f[:, -tail_k:].astype(np.float64, copy=False)
            b_v[g0:g1, :tail_k] = v_lo
            b_v[g0:g1, tail_k:-tail_k] = v_red
            b_v[g0:g1, -tail_k:] = v_hi
            b_w[g0:g1, :tail_k] = ws_t[:, :tail_k]
            b_w[g0:g1, tail_k:-tail_k] = w_red
            b_w[g0:g1, -tail_k:] = ws_t[:, -tail_k:]
            b_wv[g0:g1, :tail_k] = ws_t[:, :tail_k] * v_lo
            b_wv[g0:g1, tail_k:-tail_k] = wv_red
            b_wv[g0:g1, -tail_k:] = ws_t[:, -tail_k:] * v_hi

    p0 = np.concatenate([np.zeros((n_groups, 1), dtype=np.float64), np.cumsum(b_w, axis=1)], axis=1)
    p1 = np.concatenate([np.zeros((n_groups, 1), dtype=np.float64), np.cumsum(b_wv, axis=1)], axis=1)
    g_idx = np.arange(n_groups)[:, None]
    rows_g = np.arange(n_groups)

    # 1. Exact O(G * K * B log B) 1D Voronoi-interval prefix-sum Greedy-D2 facility-location seeding
    cents = p1[:, -1:] / np.maximum(p0[:, -1:], 1e-300)
    j = (b_v >= cents).astype(np.intp)  # [G, B] in 0..r; updated incrementally in O(G * B) per centroid
    c_pad_buf = np.empty((n_groups, n_centroids + 2), dtype=np.float64)
    c_pad_buf[:, 0] = -np.inf
    zeros_col = np.zeros((n_groups, 1), dtype=np.intp)
    full_col = np.full((n_groups, 1), b_len, dtype=np.intp)
    for r in range(1, n_centroids):
        c_pad_buf[:, 1 : r + 1] = cents
        c_pad_buf[:, r + 1] = np.inf
        c_pad = c_pad_buf[:, : r + 2]
        has_l = j > 0
        has_r = j < r
        safe_cl = np.where(has_l, c_pad[g_idx, j], b_v)
        safe_cr = np.where(has_r, c_pad[g_idx, j + 1], b_v)

        if r == 1:
            idx_mid = np.where(has_l, b_len, 0)
        else:
            c_mids = 0.5 * (cents[:, :-1] + cents[:, 1:])  # [G, r - 1]
            mid_pad = np.concatenate([zeros_col, searchsorted_2d_left(b_v, c_mids), full_col], axis=1)
            idx_mid = mid_pad[g_idx, j]

        x_l = np.where(has_l, 0.5 * (safe_cl + b_v), 0.0)
        idx_l = np.where(has_l, np.minimum(searchsorted_2d_left(b_v, x_l), idx_mid), 0)

        x_r = np.where(has_r, 0.5 * (b_v + safe_cr), 0.0)
        idx_r = np.where(has_r, np.maximum(searchsorted_2d_left(b_v, x_r), idx_mid), b_len)

        w_l = p0[g_idx, idx_mid] - p0[g_idx, idx_l]
        wv_l = p1[g_idx, idx_mid] - p1[g_idx, idx_l]
        gain_l = np.where(has_l, (b_v - safe_cl) * (2.0 * wv_l - (safe_cl + b_v) * w_l), 0.0)

        w_r = p0[g_idx, idx_r] - p0[g_idx, idx_mid]
        wv_r = p1[g_idx, idx_r] - p1[g_idx, idx_mid]
        gain_r = np.where(has_r, (safe_cr - b_v) * ((safe_cr + b_v) * w_r - 2.0 * wv_r), 0.0)

        gains = np.maximum(0.0, gain_l) + np.maximum(0.0, gain_r)
        pick_m = np.argmax(gains, axis=1)
        picked_v = np.where(gains[rows_g, pick_m] > 0.0, b_v[rows_g, pick_m], b_v[:, -1])
        j += b_v >= picked_v[:, None]
        cents = np.sort(np.concatenate([cents, picked_v[:, None]], axis=1), axis=1)

    # 2. Vectorized prefix-sum 1D Lloyd-Max refinement (O(G * K log B) per iteration!)
    if n_centroids > 1 and n_iter > 0:
        splits_pad = np.empty((n_groups, n_centroids + 1), dtype=np.intp)
        splits_pad[:, 0] = 0
        splits_pad[:, -1] = b_len
        prev_splits: np.ndarray | None = None
        for _ in range(n_iter):
            mids = 0.5 * (cents[:, :-1] + cents[:, 1:])
            splits = searchsorted_2d_left(b_v, mids)
            if prev_splits is not None and np.array_equal(splits, prev_splits):
                break
            splits_pad[:, 1:-1] = splits
            s_lo = splits_pad[:, :-1]
            s_hi = splits_pad[:, 1:]
            w_sum = p0[g_idx, s_hi] - p0[g_idx, s_lo]
            vw_sum = p1[g_idx, s_hi] - p1[g_idx, s_lo]
            active = w_sum > 0.0
            all_active = bool(np.all(active))
            new_c = np.where(active, vw_sum / np.where(active, w_sum, 1.0), cents)
            if not all_active:
                for gg in np.flatnonzero(~np.all(active, axis=1)):
                    act_g = active[gg]
                    empty_ids = np.flatnonzero(~act_g)
                    assign_g = np.searchsorted(mids[gg], b_v[gg], side="left")
                    sq_err = b_w[gg] * (b_v[gg] - new_c[gg, assign_g]) ** 2
                    taken = np.isin(b_v[gg], new_c[gg, act_g])
                    for e_id in empty_ids:
                        cand_sc = np.where(taken, -1.0, sq_err)
                        pk = int(np.argmax(cand_sc))
                        if taken[pk] or cand_sc[pk] <= 0.0:
                            new_c[gg, e_id] = b_v[gg, -1]
                            continue
                        new_c[gg, e_id] = b_v[gg, pk]
                        taken[pk] = True
                        sq_err = np.minimum(sq_err, b_w[gg] * (b_v[gg] - new_c[gg, e_id]) ** 2)
            new_c = np.sort(new_c, axis=1)
            if np.allclose(new_c, cents, rtol=1e-7, atol=1e-9):
                cents = new_c
                break
            cents = new_c
            prev_splits = splits if all_active else None

    c_fp16 = np.sort(np.clip(cents, -FP16_MAX, FP16_MAX).astype(np.float16).astype(np.float64), axis=1)
    if n_centroids > 1 and bool(np.any(c_fp16[:, 1:] == c_fp16[:, :-1])):
        base_cw = np.broadcast_to(cw[None, :], (n_rows, n_cols)).ravel() if rw is None else None
        for gg in np.flatnonzero(np.any(c_fp16[:, 1:] == c_fp16[:, :-1], axis=1)):
            g_vals_q16 = (
                np.clip(raw_arr[gg].astype(np.float64, copy=False), -FP16_MAX, FP16_MAX)
                .astype(np.float16)
                .astype(np.float64)
                .ravel()
            )
            g_wts = base_cw if base_cw is not None else (rw[gg, :, None] * cw[None, :]).ravel()
            u_vals, inv = np.unique(g_vals_q16, return_inverse=True)
            k_eff = min(n_centroids, int(u_vals.size))
            u_c = np.unique(c_fp16[gg].astype(np.float16)).astype(np.float64)
            if u_c.size < k_eff:
                u_wts = np.maximum(np.bincount(inv, weights=g_wts, minlength=u_vals.size), 1e-12)
                filled = _fill_distinct_weighted_centroids(u_vals, u_wts, u_c, k_eff)
                filled_q16 = np.sort(
                    np.unique(np.clip(filled, -FP16_MAX, FP16_MAX).astype(np.float16)).astype(np.float64)
                )
                if filled_q16.size == n_centroids:
                    c_fp16[gg] = filled_q16
                elif filled_q16.size > 0:
                    c_fp16[gg, : filled_q16.size] = filled_q16
                    c_fp16[gg, filled_q16.size :] = filled_q16[-1]
    return c_fp16


def weighted_kmeans_1d_fp16(
    values_2d: np.ndarray,
    col_weights: np.ndarray,
    *,
    n_centroids: int = 16,
    n_iter: int = 64,
) -> np.ndarray:
    """Computes Hessian-weighted Greedy-D2 + 1D Lloyd-Max centroids quantized to unique FP16 values."""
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

    vals_fp16_safe = np.clip(vals, -FP16_MAX, FP16_MAX)
    unique_fp16 = np.unique(vals_fp16_safe.astype(np.float16)).astype(np.float64)
    if unique_fp16.size <= n_centroids:
        return np.sort(unique_fp16)

    c_row = batched_greedy_d2_kmeans_1d_fp16(
        vals_arr[None, :, :],
        cw_raw,
        n_centroids=n_centroids,
        n_iter=n_iter,
    )[0]
    u_c = np.sort(np.unique(c_row.astype(np.float16)).astype(np.float64))
    k_eff = min(n_centroids, unique_fp16.size)
    if u_c.size < k_eff:
        cw_max = float(np.max(cw_raw)) if cw_raw.size else 0.0
        cw = np.maximum(cw_raw / cw_max, 1e-12) if cw_max > 0.0 else np.ones_like(cw_raw, dtype=np.float64)
        wts = np.broadcast_to(cw[None, :], vals_arr.shape).ravel()
        vals_q16 = vals_fp16_safe.astype(np.float16).astype(np.float64)
        u_vals, inv = np.unique(vals_q16, return_inverse=True)
        u_wts = np.maximum(np.bincount(inv, weights=wts, minlength=u_vals.size), 1e-12)
        u_c = _fill_distinct_weighted_centroids(u_vals, u_wts, u_c, min(k_eff, u_vals.size))
        u_c = np.sort(np.unique(np.clip(u_c, -FP16_MAX, FP16_MAX).astype(np.float16)).astype(np.float64))
    return u_c


def quantize_groups_to_sorted_lut(values_2d: np.ndarray, c_matrix: np.ndarray, group_size: int) -> np.ndarray:
    """L2-tiled nearest-centroid LUT projection using branchless binary search for 2-, 4-, 8-, or 16-entry LUTs."""
    out_c, in_c = values_2d.shape
    n_groups, n_centroids = c_matrix.shape
    if n_centroids in (2, 4, 8, 16) and out_c > 0 and in_c > 0:
        k_bits = {2: 1, 4: 2, 8: 3, 16: 4}[n_centroids]
        grp_elems = group_size * in_c
        mids = np.empty((n_groups, n_centroids), dtype=np.result_type(values_2d.dtype, c_matrix.dtype))
        mids[:, : n_centroids - 1] = 0.5 * (c_matrix[:, :-1] + c_matrix[:, 1:])
        mids[:, n_centroids - 1] = np.inf
        init_mid = (1 << (k_bits - 1)) - 1
        m_init = np.ascontiguousarray(mids[:, init_mid : init_mid + 1])
        m_flat = mids.ravel()
        c_flat = np.ascontiguousarray(c_matrix).ravel()
        out = np.empty((n_groups, grp_elems), dtype=c_matrix.dtype)
        tile_g = max(1, min(n_groups, (2 * 1024 * 1024) // max(1, grp_elems * 4)))
        idx_buf = np.empty((tile_g, grp_elems), dtype=np.int32)
        tmp_i32 = np.empty((tile_g, grp_elems), dtype=np.int32)
        cmp_buf = np.empty((tile_g, grp_elems), dtype=np.bool_)
        grp2d = values_2d.reshape(n_groups, grp_elems)
        steps_by_k: dict[int, tuple[tuple[int, int], ...]] = {
            2: (),
            4: ((0, 0),),
            8: ((1, 1), (0, 0)),
            16: ((2, 3), (1, 1), (0, 0)),
        }
        steps = steps_by_k[n_centroids]
        for g0 in range(0, n_groups, tile_g):
            g1 = min(n_groups, g0 + tile_g)
            tg = g1 - g0
            v_t = grp2d[g0:g1]
            ib = idx_buf[:tg]
            tb = tmp_i32[:tg]
            cb = cmp_buf[:tg]
            base = (np.arange(g0, g1, dtype=np.int32) << np.int32(k_bits))[:, None]
            np.greater(v_t, m_init[g0:g1], out=cb)
            np.copyto(ib, cb, casting="unsafe")
            ib <<= np.int32(k_bits - 1)
            ib += base
            for shift, add_off in steps:
                if add_off:
                    np.add(ib, np.int32(add_off), out=tb)
                    np.greater(v_t, m_flat[tb], out=cb)
                else:
                    np.greater(v_t, m_flat[ib], out=cb)
                if shift:
                    np.copyto(tb, cb, casting="unsafe")
                    tb <<= np.int32(shift)
                    ib += tb
                else:
                    ib += cb
            out[g0:g1] = c_flat[ib]
        return out.reshape(out_c, in_c)
    grp = values_2d.reshape(n_groups, group_size, in_c)
    idx_any = np.argmin(np.abs(grp[:, :, :, None] - c_matrix[:, None, None, :]), axis=3)
    return np.take_along_axis(c_matrix[:, None, None, :], idx_any[..., None], axis=3).reshape(out_c, in_c)


def _array_content_key(arr: np.ndarray | None) -> tuple[tuple[int, ...], str, bytes] | None:
    """128-bit BLAKE2b content key preventing stale-pointer collisions on mutated numpy buffers."""
    if arr is None:
        return None
    contig = np.ascontiguousarray(arr)
    digest = hashlib.blake2b(contig.view(np.uint8).data, digest_size=16).digest()
    return (contig.shape, contig.dtype.str, digest)


@dataclass(frozen=True)
class _CachedLutEntry:
    c_mat: np.ndarray
    q_rtn0: np.ndarray


@dataclass(frozen=True)
class _CachedCholEntry:
    u_inv: np.ndarray | None
    u_f32: np.ndarray | None
    u_f32_t: np.ndarray | None
    u_diag: np.ndarray
    u_diag_max: float
    dk_floor: float
    h_scale: float
    use_r_eval: bool
    r_scaled: np.ndarray | None
    r_scaled_f32: np.ndarray | None
    damp_scaled: float
    h_eval: np.ndarray | None
    chol_info: dict[str, Any]


@dataclass(frozen=True)
class _CachedEvalEntry:
    w_h: np.ndarray
    loss0: np.ndarray


class GptqSweepCache:
    """Explicit single-owner cache reusing `c_mat`, `r_scaled`, and Cholesky factors across GPTQ sweeps.

    Decouples three invariant levels keyed by exact 128-bit BLAKE2b array digests:
      1. `lut` (`c_mat`, `q_rtn0`): invariant across both `blocksize` and `damp_frac`.
      2. `chol` (`u_f32`, `u_f32_t`, `r_scaled`, `r_scaled_f32`, `damp_scaled`, `h_eval`): invariant across
         `blocksize`, `row_weights`, `balanced_lut`, and distinct weights sharing `(hessian, damp_frac)`.
      3. `eval` (`w_h`, `loss0`): invariant across `blocksize`.
    """

    def __init__(self, *, max_entries: int = 8) -> None:
        if max_entries < 1:
            raise ValueError(f"max_entries must be >= 1, got {max_entries}")
        self._max_entries = int(max_entries)
        self._lut_cache: dict[tuple[Any, ...], _CachedLutEntry] = {}
        self._chol_cache: dict[tuple[Any, ...], _CachedCholEntry] = {}
        self._eval_cache: dict[tuple[Any, ...], _CachedEvalEntry] = {}
        self.lut_hits = 0
        self.lut_misses = 0
        self.chol_hits = 0
        self.chol_misses = 0
        self.eval_hits = 0
        self.eval_misses = 0

    def _put_bounded(self, table: dict[tuple[Any, ...], Any], key: tuple[Any, ...], value: Any) -> None:
        if key not in table and len(table) >= self._max_entries:
            table.pop(next(iter(table)))
        table[key] = value

    def clear(self) -> None:
        self._lut_cache.clear()
        self._chol_cache.clear()
        self._eval_cache.clear()
        self.lut_hits = 0
        self.lut_misses = 0
        self.chol_hits = 0
        self.chol_misses = 0
        self.eval_hits = 0
        self.eval_misses = 0

    def stats(self) -> dict[str, int]:
        return {
            "lut_hits": self.lut_hits,
            "lut_misses": self.lut_misses,
            "chol_hits": self.chol_hits,
            "chol_misses": self.chol_misses,
            "eval_hits": self.eval_hits,
            "eval_misses": self.eval_misses,
        }


def gptq_quantize_matrix(
    w_f32: np.ndarray,
    hessian: np.ndarray,
    mode: Literal["q4", "q8"],
    *,
    damp_frac: float = 0.01,
    blocksize: int = 64,
    group_size: int = 32,
    n_centroids: int = 16,
    row_weights: np.ndarray | None = None,
    balanced_lut: bool = False,
    fixed_lut: np.ndarray | None = None,
    sweep_cache: GptqSweepCache | None = None,
) -> np.ndarray:
    """Applies blocked Cholesky-H^{-1} GPTQ quantization to W [out_c, in_c], returning FP32 quantized weights.

    For q4: seeds 16 FP16 LUT centroids via exact 1D Voronoi-interval prefix-sum Greedy-D2 + Lloyd-Max,
    runs transposed contiguous blocked Cholesky OBC with 4-step midpoint binary search, refits the winning
    pass's LUT centroids per group via exact KxK full-Hessian closed-form solve (G_g + lambda I) c = b_g
    (capturing all off-diagonal correlations), and enforces per-group monotonic argmin over
    {rtn0, pass1, pass2, refit}. Pass an explicit `GptqSweepCache` to reuse `c_mat` and `r_scaled` across
    `(blocksize, damp_frac)` calibration sweeps.
    For q8: per-row symmetric INT8 scales match MilBlob::add_linear / linear_quantize_weights.
    """
    if blocksize < 1:
        raise ValueError(f"blocksize must be >= 1, got {blocksize}")
    if group_size < 1:
        raise ValueError(f"group_size must be >= 1, got {group_size}")
    if n_centroids < 1:
        raise ValueError(f"n_centroids must be >= 1, got {n_centroids}")

    orig_shape = w_f32.shape
    w_in = np.asarray(w_f32)
    if w_in.ndim == 0:
        raise ValueError("Expected weight matrix with ndim >= 1")
    w_orig = np.asarray(w_in, dtype=np.float64).reshape(orig_shape[0], -1)
    if not np.all(np.isfinite(w_orig)):
        raise ValueError("Weight matrix contains non-finite entries")
    if np.any(np.abs(w_orig) > FP16_MAX):
        raise ValueError("Weight matrix exceeds FP16 range")
    out_c, in_c = w_orig.shape
    if out_c == 0 or in_c == 0:
        return np.asarray(w_f32, dtype=np.float32).copy()
    if mode == "q4" and out_c % group_size:
        raise ValueError(f"out_c={out_c} must be divisible by group_size={group_size}")
    if mode == "q4" and n_centroids > 16:
        raise ValueError("Q4 LUTs support at most 16 centroids")
    if mode not in ("q4", "q8"):
        raise ValueError(f"unsupported GPTQ mode: {mode}")
    fixed_lut_f64: np.ndarray | None = None
    if fixed_lut is not None:
        if mode != "q4":
            raise ValueError("fixed_lut is only supported when mode='q4'")
        fl_raw = np.asarray(fixed_lut, dtype=np.float64)
        expected_fl_shape = (out_c // group_size, n_centroids)
        if fl_raw.shape != expected_fl_shape or not np.all(np.isfinite(fl_raw)):
            raise ValueError(
                f"fixed_lut must be finite with shape {expected_fl_shape}, got {fl_raw.shape}"
            )
        if n_centroids > 1 and not np.all(np.diff(fl_raw, axis=1) >= 0.0):
            raise ValueError("fixed_lut must be sorted ascending per group")
        fixed_lut_f64 = np.ascontiguousarray(fl_raw, dtype=np.float16).astype(np.float64)
    if hessian.shape != (in_c, in_c):
        raise ValueError(f"Expected Hessian shape {(in_c, in_c)}, got {hessian.shape}")

    rw_1d: np.ndarray | None = None
    if row_weights is not None:
        rw_arr = np.asarray(row_weights, dtype=np.float64)
        if rw_arr.shape != (out_c,) or not np.all(np.isfinite(rw_arr)) or np.any(rw_arr < 0.0):
            raise ValueError(f"row_weights must be finite non-negative shape {(out_c,)}, got {rw_arr.shape}")
        rw_max = float(np.max(rw_arr)) if rw_arr.size else 0.0
        rw_1d = np.maximum(rw_arr / rw_max, 1e-12) if rw_max > 0.0 else np.ones(out_c, dtype=np.float64)

    h_diag = np.diag(hessian).astype(np.float64)
    h_key = _array_content_key(hessian) if sweep_cache is not None else None
    chol_key = (mode, h_key, float(damp_frac)) if sweep_cache is not None else None
    chol_entry = sweep_cache._chol_cache.get(chol_key) if (sweep_cache is not None and chol_key is not None) else None
    if chol_entry is not None:
        if sweep_cache is None:
            raise RuntimeError("chol_entry hit requires active sweep_cache")
        sweep_cache.chol_hits += 1
    else:
        if sweep_cache is not None:
            sweep_cache.chol_misses += 1
        chol_info: dict[str, Any] = {}
        u_inv_raw, r_reg, chol_info = _cholesky_hessian_inv_and_factor(
            hessian, damp_frac=damp_frac, diagnostics=chol_info, need_factor=(mode == "q4")
        )
        u_diag_arr = np.diag(u_inv_raw).copy()
        u_diag_max_v = float(np.max(u_diag_arr)) if u_diag_arr.size else 0.0
        dk_floor_v = max(u_diag_max_v * 1e-12, 1e-300)
        h_scale_v = max(float(np.max(np.abs(h_diag))), 1e-300)
        if mode == "q4":
            u_f32_arr = np.ascontiguousarray(u_inv_raw, dtype=np.float32)
            u_f32_t_arr = np.ascontiguousarray(u_f32_arr.T)
            del u_inv_raw
            use_r = (
                r_reg is not None
                and chol_info["dead_diagonal_count"] == 0
                and chol_info["method"] in ("cholesky", "cholesky_escalated")
            )
            if use_r:
                if r_reg is None:
                    raise RuntimeError("use_r requires non-null Cholesky factor r_reg")
                r_sc = r_reg
                r_sc *= 1.0 / math.sqrt(h_scale_v)
                r_sc_f32 = np.ascontiguousarray(r_sc, dtype=np.float32)
                d_sc = float(chol_info["damp_used"]) / h_scale_v
                h_ev: np.ndarray | None = None
            else:
                del r_reg
                r_sc = None
                r_sc_f32 = None
                d_sc = 0.0
                h_ev = (0.5 * (hessian + hessian.T)) / h_scale_v
            chol_entry = _CachedCholEntry(
                u_inv=None,
                u_f32=u_f32_arr,
                u_f32_t=u_f32_t_arr,
                u_diag=u_diag_arr,
                u_diag_max=u_diag_max_v,
                dk_floor=dk_floor_v,
                h_scale=h_scale_v,
                use_r_eval=use_r,
                r_scaled=r_sc,
                r_scaled_f32=r_sc_f32,
                damp_scaled=d_sc,
                h_eval=h_ev,
                chol_info=chol_info,
            )
        else:
            chol_entry = _CachedCholEntry(
                u_inv=u_inv_raw,
                u_f32=None,
                u_f32_t=None,
                u_diag=u_diag_arr,
                u_diag_max=u_diag_max_v,
                dk_floor=dk_floor_v,
                h_scale=h_scale_v,
                use_r_eval=False,
                r_scaled=None,
                r_scaled_f32=None,
                damp_scaled=0.0,
                h_eval=None,
                chol_info=chol_info,
            )
        if sweep_cache is not None and chol_key is not None:
            sweep_cache._put_bounded(sweep_cache._chol_cache, chol_key, chol_entry)

    u_diag = chol_entry.u_diag
    u_diag_max = chol_entry.u_diag_max
    dk_floor = chol_entry.dk_floor

    def _run_q4_even_pass(
        w_sort_t_in: np.ndarray,
        c_matrix: np.ndarray,
        u_f32_mat: np.ndarray,
        u_f32_t_mat: np.ndarray,
        *,
        need_targets: bool = True,
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
        w_t = w_sort_t_in.copy()
        c_f32 = np.ascontiguousarray(c_matrix, dtype=np.float32)
        dk_f32 = float(max(dk_floor, 1e-30))
        q_res_t_f16 = np.empty_like(w_t, dtype=np.float16)
        idx_res_t_u8 = np.empty_like(w_t, dtype=np.uint8)
        n_groups = out_c // group_size
        use_bsearch_pow2 = n_centroids in (2, 4, 8, 16)
        c_flat = c_f32.ravel()
        g_c_off = (np.arange(n_groups, dtype=np.int32) * c_f32.shape[1])[:, None]
        if use_bsearch_pow2:
            mids_flat = np.ascontiguousarray(0.5 * (c_f32[:, :-1] + c_f32[:, 1:])).ravel()
            half_k = n_centroids >> 1
            m_root = np.ascontiguousarray(0.5 * (c_f32[:, half_k - 1 : half_k] + c_f32[:, half_k : half_k + 1]))
            g_m_off = (np.arange(n_groups, dtype=np.int32) * (n_centroids - 1))[:, None]
        else:
            mids_flat = None
            m_root = None
            g_m_off = None
        qb_buf = np.empty((blocksize, out_c), dtype=np.float32)
        eb_buf = np.empty((blocksize, out_c), dtype=np.float32)
        ib_buf = np.empty((blocksize, out_c), dtype=np.uint8)
        upd_t = np.empty((blocksize, out_c), dtype=np.float32)
        from ane_weights._gptq_native import native_q4_even_pass_block_f32

        for b1 in range(0, in_c, blocksize):
            b2 = min(b1 + blocksize, in_c)
            cnt = b2 - b1
            # Mutate w_t[b1:b2] in place: step kk only updates rows > kk, leaving w_t[b1 + kk] == u_targets_t[b1 + kk].
            wb_t = w_t[b1:b2]
            qb_t = qb_buf[:cnt]
            eb_t = eb_buf[:cnt]
            ib_t = ib_buf[:cnt]
            ub = u_f32_mat[b1:b2, b1:b2]
            ran_native = False
            if use_bsearch_pow2 and mids_flat is not None and m_root is not None:
                ran_native = native_q4_even_pass_block_f32(
                    wb_t,
                    ub,
                    n_groups,
                    group_size,
                    c_flat,
                    mids_flat,
                    m_root.ravel(),
                    n_centroids,
                    dk_f32,
                    qb_t,
                    eb_t,
                    ib_t,
                )
            if not ran_native:
                for kk in range(cnt):
                    col_v = wb_t[kk]
                    dk = max(float(ub[kk, kk]), dk_f32)
                    col_grp = col_v.reshape(n_groups, group_size)
                    if use_bsearch_pow2:
                        if mids_flat is None or m_root is None or g_m_off is None:
                            raise RuntimeError("use_bsearch_pow2 requires initialized midpoint tables")
                        if n_centroids == 16:
                            idx_c = (col_grp > m_root).astype(np.int32) << 3
                            idx_c += (col_grp > mids_flat[g_m_off + (idx_c + 3)]).astype(np.int32) << 2
                            idx_c += (col_grp > mids_flat[g_m_off + (idx_c + 1)]).astype(np.int32) << 1
                            idx_c += (col_grp > mids_flat[g_m_off + idx_c]).astype(np.int32)
                        elif n_centroids == 8:
                            idx_c = (col_grp > m_root).astype(np.int32) << 2
                            idx_c += (col_grp > mids_flat[g_m_off + (idx_c + 1)]).astype(np.int32) << 1
                            idx_c += (col_grp > mids_flat[g_m_off + idx_c]).astype(np.int32)
                        elif n_centroids == 4:
                            idx_c = (col_grp > m_root).astype(np.int32) << 1
                            idx_c += (col_grp > mids_flat[g_m_off + idx_c]).astype(np.int32)
                        else:
                            idx_c = (col_grp > m_root).astype(np.int32)
                    else:
                        idx_c = np.argmin(np.abs(col_grp[:, :, None] - c_f32[:, None, :]), axis=2).astype(np.int32)
                    ib_t[kk] = idx_c.astype(np.uint8).ravel()
                    qc = c_flat[g_c_off + idx_c].ravel()
                    qb_t[kk] = qc
                    ek = (col_v - qc) * np.float32(1.0 / dk)
                    eb_t[kk] = ek
                    if kk + 1 < cnt:
                        tail_upd = upd_t[: cnt - (kk + 1)]
                        np.multiply(ub[kk, kk + 1 :][:, None], ek[None, :], out=tail_upd)
                        wb_t[kk + 1 :] -= tail_upd
            q_res_t_f16[b1:b2] = qb_t.astype(np.float16)
            idx_res_t_u8[b1:b2] = ib_t
            if b2 < in_c:
                w_t[b2:] -= u_f32_t_mat[b2:, b1:b2] @ eb_t
        u_targets_out = np.ascontiguousarray(w_t.T) if need_targets else None
        return (
            np.ascontiguousarray(q_res_t_f16.T),
            u_targets_out,
            np.ascontiguousarray(idx_res_t_u8.T),
        )

    if mode == "q8":
        if chol_entry.u_inv is None:
            raise RuntimeError("q8 GPTQ requires cached u_inv")
        u_inv = chol_entry.u_inv
        w = w_orig.copy()
        peak_cols = np.argmax(np.abs(w), axis=1)
        peak_vals = w[np.arange(out_c), peak_cols]
        scales = np.maximum(np.abs(peak_vals) / Q8_INT8_MAX, Q8_FP16_SCALE_FLOOR).astype(np.float16).astype(np.float64)
        inv_scales = 1.0 / scales
        peak_q = np.clip(np.rint(peak_vals * inv_scales), -Q8_INT8_MAX, Q8_INT8_MAX) * scales
        pin_rows = np.argsort(peak_cols, kind="stable")
        pin_starts = np.searchsorted(peak_cols[pin_rows], np.arange(in_c + 1))
    else:
        if chol_entry.u_f32 is None or chol_entry.u_f32_t is None:
            raise RuntimeError("q4 GPTQ requires cached u_f32 and u_f32_t")
        u_f32 = chol_entry.u_f32
        u_f32_t = chol_entry.u_f32_t
        n_groups = out_c // group_size
        h_diag_max = float(np.max(h_diag)) if h_diag.size else 0.0
        col_importance = np.maximum(h_diag / h_diag_max, 1e-12) if h_diag_max > 0.0 else np.ones(in_c, dtype=np.float64)

        lut_rw: np.ndarray | None = None
        if rw_1d is not None or balanced_lut:
            base_rw = (
                np.ones((n_groups, group_size), dtype=np.float64)
                if rw_1d is None
                else rw_1d.reshape(n_groups, group_size)
            )
            if balanced_lut:
                row_rms = np.sqrt(np.mean(w_orig.reshape(n_groups, group_size, in_c) ** 2, axis=2))
                grp_med = np.maximum(np.median(row_rms, axis=1, keepdims=True), 1e-12)
                bal = np.clip(grp_med / np.maximum(row_rms, 0.25 * grp_med), 0.5, 2.0)
                lut_rw = base_rw * bal
            else:
                lut_rw = base_rw

        w_sort = w_in.reshape(out_c, in_c) if w_in.dtype in (np.float16, np.float32) else w_orig
        if fixed_lut_f64 is not None:
            c_mat = fixed_lut_f64
            q_rtn0 = quantize_groups_to_sorted_lut(w_orig, c_mat, group_size).astype(np.float16)
            w_sort_t = np.ascontiguousarray(w_sort.T, dtype=np.float32)
            q_pass1, _, _ = _run_q4_even_pass(w_sort_t, c_mat, u_f32, u_f32_t, need_targets=False)
            del w_sort_t
            eval_rw = np.ones(out_c, dtype=np.float64) if rw_1d is None else rw_1d
            use_r_eval = chol_entry.use_r_eval
            r_scaled = chol_entry.r_scaled
            damp_scaled = chol_entry.damp_scaled
            h_eval = chol_entry.h_eval

            def _group_loss_fixed(q_cands: Sequence[np.ndarray]) -> list[np.ndarray]:
                k_c = len(q_cands)
                diff_cat = np.empty((k_c * out_c, in_c), dtype=np.float64)
                for ci, qc_f16 in enumerate(q_cands):
                    np.subtract(w_orig, qc_f16, out=diff_cat[ci * out_c : (ci + 1) * out_c], casting="unsafe")
                if use_r_eval:
                    if r_scaled is None:
                        raise RuntimeError("use_r_eval requires non-null r_scaled")
                    dr_cat = diff_cat @ r_scaled
                    quad = np.einsum("ij,ij->i", dr_cat, dr_cat).reshape(k_c, out_c)
                    if damp_scaled != 0.0:
                        quad -= damp_scaled * np.einsum("ij,ij->i", diff_cat, diff_cat).reshape(k_c, out_c)
                else:
                    if h_eval is None:
                        raise RuntimeError("non-Cholesky eval requires non-null h_eval")
                    dh_cat = diff_cat @ h_eval
                    quad = np.einsum("ij,ij->i", dh_cat, diff_cat).reshape(k_c, out_c)
                weighted = (quad * eval_rw[None, :]).reshape(k_c, n_groups, group_size).sum(axis=2)
                return [weighted[ci] for ci in range(k_c)]

            loss0_f, loss1_f = _group_loss_fixed((q_rtn0, q_pass1))
            take_p1 = loss1_f < loss0_f
            q_fixed_f16 = np.where(
                take_p1[:, None, None],
                q_pass1.reshape(n_groups, group_size, in_c),
                q_rtn0.reshape(n_groups, group_size, in_c),
            )
            return q_fixed_f16.astype(np.float32).reshape(orig_shape)

        w_key = _array_content_key(w_sort) if sweep_cache is not None else None
        lut_rw_key = _array_content_key(lut_rw) if sweep_cache is not None else None
        lut_key = (
            (w_key, _array_content_key(col_importance), lut_rw_key, int(group_size), int(n_centroids))
            if sweep_cache is not None
            else None
        )
        lut_entry = sweep_cache._lut_cache.get(lut_key) if (sweep_cache is not None and lut_key is not None) else None
        if lut_entry is not None:
            if sweep_cache is None:
                raise RuntimeError("lut_entry hit requires active sweep_cache")
            sweep_cache.lut_hits += 1
            c_mat = lut_entry.c_mat
            q_rtn0 = lut_entry.q_rtn0
        else:
            if sweep_cache is not None:
                sweep_cache.lut_misses += 1
            c_mat = batched_greedy_d2_kmeans_1d_fp16(
                w_sort.reshape(n_groups, group_size, in_c),
                col_importance,
                row_weights=lut_rw,
                n_centroids=n_centroids,
            )
            q_rtn0 = quantize_groups_to_sorted_lut(w_orig, c_mat, group_size).astype(np.float16)
            if sweep_cache is not None and lut_key is not None:
                sweep_cache._put_bounded(sweep_cache._lut_cache, lut_key, _CachedLutEntry(c_mat=c_mat, q_rtn0=q_rtn0))

        w_sort_t = np.ascontiguousarray(w_sort.T, dtype=np.float32)
        q_pass1, u_targets_f32, idx_pass1 = _run_q4_even_pass(w_sort_t, c_mat, u_f32, u_f32_t, need_targets=True)
        if u_targets_f32 is None:
            raise RuntimeError("_run_q4_even_pass(need_targets=True) returned None targets")

        u_norm = u_diag / max(u_diag_max, 1e-300)
        inv_d2 = 1.0 / (np.maximum(u_norm, 1e-6) ** 2)
        inv_d2 = inv_d2 / max(float(np.mean(inv_d2)), 1e-12)
        c_mat2 = batched_greedy_d2_kmeans_1d_fp16(
            u_targets_f32.reshape(n_groups, group_size, in_c),
            inv_d2,
            row_weights=lut_rw,
            n_centroids=n_centroids,
        )
        del u_targets_f32
        q_pass2, _, idx_pass2 = _run_q4_even_pass(w_sort_t, c_mat2, u_f32, u_f32_t, need_targets=False)
        del w_sort_t

        eval_rw = np.ones(out_c, dtype=np.float64) if rw_1d is None else rw_1d
        use_r_eval = chol_entry.use_r_eval
        r_scaled = chol_entry.r_scaled
        r_scaled_f32 = chol_entry.r_scaled_f32
        damp_scaled = chol_entry.damp_scaled
        h_eval = chol_entry.h_eval

        def _group_loss_many(q_cands: Sequence[np.ndarray]) -> list[np.ndarray]:
            k_c = len(q_cands)
            if use_r_eval:
                if r_scaled_f32 is None:
                    raise RuntimeError("use_r_eval requires non-null r_scaled_f32")
                diff_cat_f32 = np.empty((k_c * out_c, in_c), dtype=np.float32)
                w_f32_mat = np.asarray(w_sort, dtype=np.float32)
                for ci, qc_f16 in enumerate(q_cands):
                    np.subtract(w_f32_mat, qc_f16, out=diff_cat_f32[ci * out_c : (ci + 1) * out_c], casting="unsafe")
                dr_cat = diff_cat_f32 @ r_scaled_f32
                quad = np.einsum("ij,ij->i", dr_cat, dr_cat, dtype=np.float64).reshape(k_c, out_c)
                if damp_scaled != 0.0:
                    quad -= damp_scaled * np.einsum("ij,ij->i", diff_cat_f32, diff_cat_f32, dtype=np.float64).reshape(
                        k_c, out_c
                    )
            else:
                if h_eval is None:
                    raise RuntimeError("non-Cholesky eval requires non-null h_eval")
                diff_cat = np.empty((k_c * out_c, in_c), dtype=np.float64)
                for ci, qc_f16 in enumerate(q_cands):
                    np.subtract(w_orig, qc_f16, out=diff_cat[ci * out_c : (ci + 1) * out_c], casting="unsafe")
                dh_cat = diff_cat @ h_eval
                quad = np.einsum("ij,ij->i", dh_cat, diff_cat).reshape(k_c, out_c)
            weighted = (quad * eval_rw[None, :]).reshape(k_c, n_groups, group_size).sum(axis=2)
            return [weighted[ci] for ci in range(k_c)]

        def _group_loss(q_cand_f16: np.ndarray) -> np.ndarray:
            return _group_loss_many((q_cand_f16,))[0]

        eval_key = (
            (
                w_key,
                h_key,
                float(damp_frac),
                _array_content_key(rw_1d),
                bool(balanced_lut),
                int(group_size),
                int(n_centroids),
            )
            if sweep_cache is not None
            else None
        )
        eval_entry = (
            sweep_cache._eval_cache.get(eval_key) if (sweep_cache is not None and eval_key is not None) else None
        )
        if eval_entry is not None:
            if sweep_cache is None:
                raise RuntimeError("eval_entry hit requires active sweep_cache")
            sweep_cache.eval_hits += 1
            w_h = eval_entry.w_h
            loss0 = eval_entry.loss0
            loss1, loss2 = _group_loss_many((q_pass1, q_pass2))
        else:
            if sweep_cache is not None:
                sweep_cache.eval_misses += 1
            if use_r_eval:
                if r_scaled is None:
                    raise RuntimeError("use_r_eval requires non-null r_scaled")
                w_r = w_orig @ r_scaled
                w_h = w_r @ r_scaled.T
                if damp_scaled != 0.0:
                    w_h -= damp_scaled * w_orig
                del w_r
            else:
                if h_eval is None:
                    raise RuntimeError("non-Cholesky eval requires non-null h_eval")
                w_h = w_orig @ h_eval
            loss0, loss1, loss2 = _group_loss_many((q_rtn0, q_pass1, q_pass2))
            if sweep_cache is not None and eval_key is not None:
                sweep_cache._put_bounded(sweep_cache._eval_cache, eval_key, _CachedEvalEntry(w_h=w_h, loss0=loss0))

        # Pick best GPTQ pass per group, then apply exact KxK full-Hessian closed-form LUT refit (G_g + λI) c = b_g.
        take_p2 = loss2 < loss1
        q_pass_f16 = np.where(
            take_p2[:, None, None],
            q_pass2.reshape(n_groups, group_size, in_c),
            q_pass1.reshape(n_groups, group_size, in_c),
        ).reshape(out_c, in_c)
        idx_pass_best = np.where(
            take_p2[:, None, None],
            idx_pass2.reshape(n_groups, group_size, in_c),
            idx_pass1.reshape(n_groups, group_size, in_c),
        ).reshape(out_c, in_c)
        del idx_pass1, idx_pass2
        c_pass_best = np.where(take_p2[:, None], c_mat2, c_mat).astype(np.float16)

        # Vectorized active-centroid compaction across all G groups + zero-transpose [bg, K, R, C] AMX refit.
        c_norm = np.where(c_pass_best == np.float16(0.0), np.float16(0.0), c_pass_best)
        is_new = np.ones((n_groups, n_centroids), dtype=bool)
        if n_centroids > 1:
            is_new[:, 1:] = c_norm[:, 1:] != c_norm[:, :-1]
        remap_gk = np.cumsum(is_new, axis=1, dtype=np.int32) - np.int32(1)
        grp_elems = group_size * in_c
        g_off_k = (np.arange(n_groups, dtype=np.int32) * n_centroids)[:, None]
        mapped_2d = remap_gk.ravel()[g_off_k + idx_pass_best.reshape(n_groups, grp_elems)]
        del idx_pass_best
        used_gk = (
            np.bincount((g_off_k + mapped_2d).ravel(), minlength=n_groups * n_centroids).reshape(n_groups, n_centroids)
            > 0
        )
        keff_all = np.sum(used_gk, axis=1, dtype=np.int32)
        compact_gk = np.cumsum(used_gk, axis=1, dtype=np.int32) - np.int32(1)
        inv_2d = compact_gk.ravel()[g_off_k + mapped_2d]
        del mapped_2d
        flat_bins = (g_off_k + inv_2d).ravel()
        b_all = np.bincount(
            flat_bins, weights=(w_h * eval_rw[:, None]).ravel(), minlength=n_groups * n_centroids
        ).reshape(n_groups, n_centroids)
        wcnt_all = (
            np.bincount(
                flat_bins,
                weights=np.broadcast_to(eval_rw[:, None], (out_c, in_c)).ravel(),
                minlength=n_groups * n_centroids,
            ).reshape(n_groups, n_centroids)
            if (use_r_eval and damp_scaled != 0.0)
            else None
        )
        del flat_bins

        q_refit_f16 = np.empty_like(q_pass_f16)
        max_r_f32 = max(1, (16 * 1024 * 1024) // max(1, n_centroids * in_c * 4))
        if use_r_eval and group_size <= max_r_f32:
            if r_scaled_f32 is None:
                raise RuntimeError("use_r_eval requires non-null r_scaled_f32")
            batch_g = max(1, min(n_groups, (32 * 1024 * 1024) // max(1, n_centroids * grp_elems * 4)))
            m_batch = np.empty((batch_g, n_centroids, group_size, in_c), dtype=np.float32)
            rc_idx = np.arange(grp_elems, dtype=np.int64)[None, :]
            sqrt_eval_rw = np.sqrt(eval_rw).astype(np.float32)
            for g0 in range(0, n_groups, batch_g):
                g1 = min(n_groups, g0 + batch_g)
                bg = g1 - g0
                mb = m_batch[:bg]
                mb.fill(0.0)
                gi_off = (np.arange(bg, dtype=np.int64) * n_centroids)[:, None]
                flat_pos = (gi_off + inv_2d[g0:g1].astype(np.int64)) * grp_elems + rc_idx
                mb.ravel()[flat_pos.ravel()] = np.repeat(sqrt_eval_rw[g0 * group_size : g1 * group_size], in_c)
                s_all = (mb.reshape(bg * n_centroids * group_size, in_c) @ r_scaled_f32).reshape(
                    bg, n_centroids, grp_elems
                )
                g_batch = np.einsum("bki,bji->bkj", s_all, s_all, dtype=np.float64)
                diag_k = np.arange(n_centroids)
                if wcnt_all is not None:
                    g_batch[:, diag_k, diag_k] -= damp_scaled * wcnt_all[g0:g1]
                g_batch = 0.5 * (g_batch + g_batch.transpose(0, 2, 1))
                keff_sub = keff_all[g0:g1]
                fallback_gis: list[int] = []
                if bool(np.all(keff_sub == n_centroids)):
                    gf = g_batch.copy()
                    ridge_f = 1e-8 * np.maximum(np.mean(gf[:, diag_k, diag_k], axis=1), 1e-30)
                    gf[:, diag_k, diag_k] += ridge_f[:, None]
                    try:
                        cf = np.linalg.solve(gf, b_all[g0:g1, :, None])[..., 0]
                        if bool(np.all(np.isfinite(cf))):
                            cf_f16 = np.clip(cf, -FP16_MAX, FP16_MAX).astype(np.float16)
                            q_sub = np.take_along_axis(cf_f16, inv_2d[g0:g1], axis=1)
                            q_refit_f16[g0 * group_size : g1 * group_size] = q_sub.reshape(bg * group_size, in_c)
                        else:
                            fallback_gis = list(range(bg))
                    except np.linalg.LinAlgError:
                        fallback_gis = list(range(bg))
                else:
                    fallback_gis = list(range(bg))
                for gi in fallback_gis:
                    g = g0 + gi
                    r0, r1 = g * group_size, (g + 1) * group_size
                    k_eff = int(keff_all[g])
                    g_mat = g_batch[gi, :k_eff, :k_eff].copy()
                    g_mat[np.diag_indices(k_eff)] += 1e-8 * max(float(np.mean(np.diag(g_mat))), 1e-30)
                    try:
                        c_refit = np.linalg.solve(g_mat, b_all[g, :k_eff])
                    except np.linalg.LinAlgError:
                        q_refit_f16[r0:r1] = q_pass_f16[r0:r1]
                        continue
                    if not np.all(np.isfinite(c_refit)):
                        q_refit_f16[r0:r1] = q_pass_f16[r0:r1]
                        continue
                    c_refit_f16 = np.clip(c_refit, -FP16_MAX, FP16_MAX).astype(np.float16)
                    q_refit_f16[r0:r1] = c_refit_f16[inv_2d[g].reshape(group_size, in_c)]
            del m_batch
        else:
            from ane_weights._gptq_native import native_q4_refit_gram_f32

            elem_bytes = 4 if use_r_eval else 8
            chunk_rows_max = max(1, (16 * 1024 * 1024) // max(1, n_centroids * in_c * elem_bytes))
            for g in range(n_groups):
                r0, r1 = g * group_size, (g + 1) * group_size
                k_eff = int(keff_all[g])
                inv_g = inv_2d[g].reshape(group_size, in_c)
                rw_g = eval_rw[r0:r1]
                g_native: np.ndarray | None = None
                if use_r_eval and r_scaled_f32 is not None:
                    g_native = native_q4_refit_gram_f32(inv_g, rw_g.astype(np.float32), r_scaled_f32, k_eff)
                if g_native is not None:
                    g_mat = g_native
                else:
                    g_mat = np.zeros((k_eff, k_eff), dtype=np.float64)
                    for c0 in range(0, group_size, chunk_rows_max):
                        c1 = min(group_size, c0 + chunk_rows_max)
                        cnt_r = c1 - c0
                        inv_c = inv_g[c0:c1]
                        rw_c = rw_g[c0:c1]
                        rc_c = np.arange(cnt_r * in_c, dtype=np.int64)
                        if use_r_eval:
                            if r_scaled_f32 is None:
                                raise RuntimeError("use_r_eval requires non-null r_scaled_f32")
                            m_c32 = np.zeros((k_eff, cnt_r * in_c), dtype=np.float32)
                            m_c32.ravel()[inv_c.ravel().astype(np.int64) * (cnt_r * in_c) + rc_c] = np.repeat(
                                np.sqrt(rw_c).astype(np.float32), in_c
                            )
                            s_f = (m_c32.reshape(k_eff * cnt_r, in_c) @ r_scaled_f32).reshape(k_eff, cnt_r * in_c)
                            g_mat += (s_f @ s_f.T).astype(np.float64)
                        else:
                            if h_eval is None:
                                raise RuntimeError("non-Cholesky eval requires non-null h_eval")
                            m_c = np.zeros((k_eff, cnt_r * in_c), dtype=np.float64)
                            m_c.ravel()[inv_c.ravel().astype(np.int64) * (cnt_r * in_c) + rc_c] = 1.0
                            t_c = (m_c.reshape(k_eff * cnt_r, in_c) @ h_eval).reshape(k_eff, cnt_r, in_c)
                            g_mat += (t_c * rw_c[None, :, None]).reshape(k_eff, cnt_r * in_c) @ m_c.T
                if wcnt_all is not None:
                    g_mat[np.diag_indices(k_eff)] -= damp_scaled * wcnt_all[g, :k_eff]
                g_mat = 0.5 * (g_mat + g_mat.T)
                g_mat[np.diag_indices(k_eff)] += 1e-8 * max(float(np.mean(np.diag(g_mat))), 1e-30)
                try:
                    c_refit = np.linalg.solve(g_mat, b_all[g, :k_eff])
                except np.linalg.LinAlgError:
                    q_refit_f16[r0:r1] = q_pass_f16[r0:r1]
                    continue
                if not np.all(np.isfinite(c_refit)):
                    q_refit_f16[r0:r1] = q_pass_f16[r0:r1]
                    continue
                q_refit_f16[r0:r1] = np.clip(c_refit, -FP16_MAX, FP16_MAX).astype(np.float16)[inv_g]
        del inv_2d

        loss_refit = _group_loss(q_refit_f16)
        q_best_f16 = q_rtn0.reshape(n_groups, group_size, in_c).copy()
        best_loss = loss0.copy()
        for q_c, l_c in ((q_pass1, loss1), (q_pass2, loss2), (q_refit_f16, loss_refit)):
            take = l_c < best_loss
            q_best_f16 = np.where(take[:, None, None], q_c.reshape(n_groups, group_size, in_c), q_best_f16)
            best_loss = np.where(take, l_c, best_loss)

        # Reclaim any unused LUT centroid slots (preventing duplicate_lut_centroids advisories) by splitting the
        # highest-SSE active cluster in groups where < n_centroids unique FP16 levels survived OBC/refit.
        if n_centroids > 1:
            q_grp = q_best_f16.reshape(n_groups, group_size * in_c)
            u16_grp = np.ascontiguousarray(q_grp).view(np.uint16)
            u_clean = np.where(u16_grp == np.uint16(0x8000), np.uint16(0), u16_grp)
            u_sorted = np.sort(u_clean, axis=1)
            k_cnt_all = 1 + np.sum(u_sorted[:, 1:] != u_sorted[:, :-1], axis=1)
            deficient_groups = np.flatnonzero(k_cnt_all < n_centroids).tolist()
            q_split_cand: np.ndarray | None = None
            if deficient_groups:
                w_grp = w_orig.reshape(n_groups, group_size * in_c)
                q_norm_z = np.where(q_grp == np.float16(0.0), np.float16(0.0), q_grp)
                h_w_col = np.tile(np.maximum(h_diag, 1e-12), group_size)
            for g in deficient_groups:
                u_q = np.unique(q_norm_z[g])
                w_g_f16 = np.clip(w_grp[g], -FP16_MAX, FP16_MAX).astype(np.float16)
                w_g_f16 = np.where(w_g_f16 == np.float16(0.0), np.float16(0.0), w_g_f16)
                if np.unique(w_g_f16).size <= u_q.size:
                    continue
                if q_split_cand is None:
                    q_split_cand = q_norm_z.copy()
                cur_q = q_split_cand[g]
                for _ in range(n_centroids - int(u_q.size)):
                    u_cur, inv_cur = np.unique(cur_q, return_inverse=True)
                    if u_cur.size >= n_centroids:
                        break
                    err2 = h_w_col * ((w_grp[g] - cur_q.astype(np.float64)) ** 2)
                    c_sse = np.bincount(inv_cur, weights=err2, minlength=u_cur.size)
                    order = np.argsort(-c_sse)
                    did_split = False
                    for cid in order:
                        mask = inv_cur == int(cid)
                        vals_m = w_grp[g, mask]
                        wts_m = h_w_col[mask]
                        if vals_m.size < 2:
                            continue
                        mu_c = float(np.sum(vals_m * wts_m) / max(float(np.sum(wts_m)), 1e-30))
                        lo_m = vals_m <= mu_c
                        hi_m = ~lo_m
                        if not (np.any(lo_m) and np.any(hi_m)):
                            continue
                        w_lo = max(float(np.sum(wts_m[lo_m])), 1e-30)
                        w_hi = max(float(np.sum(wts_m[hi_m])), 1e-30)
                        c_lo = np.float16(np.clip(np.sum(vals_m[lo_m] * wts_m[lo_m]) / w_lo, -FP16_MAX, FP16_MAX))
                        c_hi = np.float16(np.clip(np.sum(vals_m[hi_m] * wts_m[hi_m]) / w_hi, -FP16_MAX, FP16_MAX))
                        if c_lo == np.float16(0.0):
                            c_lo = np.float16(0.0)
                        if c_hi == np.float16(0.0):
                            c_hi = np.float16(0.0)
                        if c_lo == c_hi or (c_lo in u_cur and c_hi in u_cur):
                            continue
                        idx_m = np.flatnonzero(mask)
                        cur_q[idx_m[lo_m]] = c_lo
                        cur_q[idx_m[hi_m]] = c_hi
                        did_split = True
                        break
                    if not did_split:
                        break
            if q_split_cand is not None:
                cand_3d = q_split_cand.reshape(n_groups, group_size, in_c)
                loss_split = _group_loss(cand_3d.reshape(out_c, in_c))
                # Accept whenever loss improves or ties within FP64 numerical noise so unused slots are reclaimed.
                take_sp = loss_split <= best_loss * (1.0 + 1e-6)
                q_best_f16 = np.where(take_sp[:, None, None], cand_3d, q_best_f16)
        return q_best_f16.astype(np.float32).reshape(orig_shape)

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
                w1[:, k + 1 :] -= err_k[:, None] * u1[k, k + 1 :][None, :]

        q_out[:, i1:i2] = q1
        if i2 < in_c:
            w[:, i2:] -= err1 @ u_inv[i1:i2, i2:]

    out_f16 = np.clip(q_out, -FP16_MAX, FP16_MAX).astype(np.float16)
    return out_f16.astype(np.float32).reshape(orig_shape)


def project_psd_symmetric(mat: np.ndarray, *, copy: bool = True) -> np.ndarray:
    """Symmetrizes a finite square matrix, clamps negative diagonal entries to zero, and projects PSD if needed."""
    cov = mat + mat.T
    cov *= 0.5
    if not copy:
        del mat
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

    return project_psd_symmetric(s - np.outer(mu, mu), copy=False)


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



def oas_uncentered_moment(
    second_moment: np.ndarray,
    mean: np.ndarray,
    n_eff: float,
    *,
    covariance: np.ndarray | None = None,
    assume_psd: bool = False,
    iso_mix: float = 1.0,
    min_shrink: float = 0.04,
    max_shrink: float = 0.12,
    base_ridge: float = 0.01,
) -> np.ndarray:
    """Rank-1 sink-preserving Centered-OAS Wiener second-moment estimator.

    Computes S_hat = mu mu^T + Sigma_X + delta_oas * ((1 - iso_mix) * diag(Sigma_X) + iso_mix * mu_iso * I),
    where delta_oas = alpha_oas / (1 - alpha_oas) + base_ridge and alpha_oas is Chen et al. (2010) OAS
    intensity on centered Sigma_X (passed directly via `covariance=` to avoid catastrophic cancellation on
    sink channels, or derived as S - mu mu^T otherwise) clamped to [min_shrink, max_shrink]. Homogeneous of degree 2.
    Set `assume_psd=True` only when `covariance` was already symmetrized and PSD-projected by the caller.
    """
    mu = np.asarray(mean, dtype=np.float64).reshape(-1)
    d = mu.shape[0]
    if covariance is not None:
        cov_in = np.asarray(covariance, dtype=np.float64)
        if cov_in.ndim != 2 or cov_in.shape != (d, d):
            raise ValueError(f"Incompatible covariance {cov_in.shape} and mean {mu.shape}")
        if not (np.all(np.isfinite(cov_in)) and np.all(np.isfinite(mu))):
            raise ValueError("Non-finite entries in covariance or mean")
        if d == 0:
            return cov_in.copy()
    else:
        s = np.asarray(second_moment, dtype=np.float64)
        if s.ndim != 2 or s.shape != (d, d):
            raise ValueError(f"Incompatible second_moment {s.shape} and mean {mu.shape}")
        if not (np.all(np.isfinite(s)) and np.all(np.isfinite(mu))):
            raise ValueError("Non-finite entries in second_moment or mean")
        if d == 0:
            return s.copy()
    if not (math.isfinite(n_eff) and n_eff > 0.0):
        raise ValueError(f"n_eff must be finite and > 0, got {n_eff}")
    if not (math.isfinite(iso_mix) and 0.0 <= iso_mix <= 1.0):
        raise ValueError(f"iso_mix must be in [0, 1], got {iso_mix}")
    if not (math.isfinite(min_shrink) and 0.0 <= min_shrink < 1.0):
        raise ValueError(f"min_shrink must be in [0, 1), got {min_shrink}")
    if not (math.isfinite(max_shrink) and min_shrink <= max_shrink < 1.0):
        raise ValueError(f"max_shrink must be in [min_shrink, 1), got {max_shrink}")
    if not (math.isfinite(base_ridge) and base_ridge >= 0.0):
        raise ValueError(f"base_ridge must be finite and >= 0, got {base_ridge}")

    if covariance is not None:
        cov = cov_in if assume_psd else project_psd_symmetric(cov_in)
    else:
        cov = centered_covariance(s, mu)
    mu_outer = np.outer(mu, mu)
    tr_c = float(np.trace(cov))
    diag_idx = np.diag_indices(d)
    if tr_c <= 0.0:
        mu_tr = float(np.trace(mu_outer))
        floor = max(base_ridge, 1e-6) * (mu_tr / float(d) if mu_tr > 0.0 else 1.0)
        s_zero = mu_outer.copy()
        s_zero[diag_idx] += floor
        return 0.5 * (s_zero + s_zero.T)

    n = max(float(n_eff), 1.0 + 1e-6)
    cov_flat = cov.ravel()
    tr_c2 = float(cov_flat @ cov_flat)
    tr2 = tr_c * tr_c
    if d == 1:
        alpha = float(min_shrink)
    else:
        num = (1.0 - 2.0 / float(d)) * tr_c2 + tr2
        den = (n + 1.0 - 2.0 / float(d)) * (tr_c2 - tr2 / float(d))
        raw_alpha = max_shrink if den <= 1e-30 * max(tr2, 1e-300) else (num / den)
        alpha = float(min(max_shrink, max(min_shrink, raw_alpha)))

    delta = (alpha / max(1.0 - alpha, 1e-6)) + float(base_ridge)
    diag_c = np.maximum(np.diag(cov), 0.0)
    p99 = float(np.quantile(diag_c, 0.99)) if d > 4 else float(np.max(diag_c))
    clipped = np.minimum(diag_c, max(p99, 0.0))
    mu_iso = float(np.mean(clipped))
    if not math.isfinite(mu_iso) or mu_iso <= 0.0:
        mu_iso = tr_c / float(d)

    s_out = mu_outer + cov
    s_out[diag_idx] += delta * ((1.0 - iso_mix) * diag_c + iso_mix * mu_iso)
    return 0.5 * (s_out + s_out.T)


def _safe_w4_linear_scale_f16(scale_f64: np.ndarray, active_mask: np.ndarray) -> np.ndarray:
    """Casts candidate per-row W4 linear scales to finite non-negative FP16 (0.0 for inactive zero rows)."""
    s_clean = np.where(active_mask & np.isfinite(scale_f64) & (scale_f64 > 0.0), scale_f64, 0.0)
    s_clamped = np.where(active_mask, np.clip(s_clean, 6e-8, FP16_MAX), 0.0)
    return np.ascontiguousarray(s_clamped.astype(np.float16), dtype=np.float16)


def _eval_w4_linear_hess_row_loss(
    w_orig: np.ndarray,
    w_cand: np.ndarray,
    *,
    use_r_eval: bool,
    r_scaled_f32: np.ndarray | None,
    damp_scaled: float,
    h_eval: np.ndarray | None,
) -> np.ndarray:
    """Exact per-row quadratic Hessian loss `(w_i - q_i) H (w_i - q_i)^T` scaled by 1/h_scale."""
    diff = (w_orig - w_cand).astype(np.float32 if use_r_eval else np.float64, copy=False)
    if use_r_eval:
        if r_scaled_f32 is None:
            raise RuntimeError("use_r_eval requires non-null r_scaled_f32")
        dr = diff @ r_scaled_f32
        loss = np.einsum("ij,ij->i", dr, dr, dtype=np.float64)
        if damp_scaled != 0.0:
            loss -= damp_scaled * np.einsum("ij,ij->i", diff, diff, dtype=np.float64)
        return loss
    if h_eval is None:
        raise RuntimeError("non-Cholesky eval requires non-null h_eval")
    dh = diff @ h_eval
    return np.einsum("ij,ij->i", dh, diff, dtype=np.float64)


def _refit_w4_linear_scales(
    w_orig: np.ndarray,
    q_i8: np.ndarray,
    fallback_scale_f16: np.ndarray,
    active_mask: np.ndarray,
    *,
    use_r_eval: bool,
    r_scaled_f32: np.ndarray | None,
    damp_scaled: float,
    h_eval: np.ndarray | None,
) -> np.ndarray:
    """Closed-form full-Hessian optimal per-row scale `s_i* = (q_i H . w_i) / (q_i H . q_i)` cast to FP16."""
    if use_r_eval:
        if r_scaled_f32 is None:
            raise RuntimeError("use_r_eval requires non-null r_scaled_f32")
        qf = q_i8.astype(np.float32, copy=False)
        wf = w_orig.astype(np.float32, copy=False)
        qr = qf @ r_scaled_f32
        wr = wf @ r_scaled_f32
        num = np.einsum("ij,ij->i", qr, wr, dtype=np.float64)
        den = np.einsum("ij,ij->i", qr, qr, dtype=np.float64)
        if damp_scaled != 0.0:
            num -= damp_scaled * np.einsum("ij,ij->i", qf, wf, dtype=np.float64)
            den -= damp_scaled * np.einsum("ij,ij->i", qf, qf, dtype=np.float64)
    else:
        if h_eval is None:
            raise RuntimeError("non-Cholesky eval requires non-null h_eval")
        q64 = q_i8.astype(np.float64, copy=False)
        qh = q64 @ h_eval
        num = np.einsum("ij,ij->i", qh, w_orig, dtype=np.float64)
        den = np.einsum("ij,ij->i", qh, q64, dtype=np.float64)
    valid = active_mask & (den > 1e-30) & (num > 0.0) & np.isfinite(num) & np.isfinite(den)
    raw = np.where(valid, num / np.maximum(den, 1e-30), fallback_scale_f16.astype(np.float64))
    return _safe_w4_linear_scale_f16(raw, active_mask)


def solve_w4_linear_gptq_matrix(
    w_f32: np.ndarray,
    hessian: np.ndarray,
    *,
    damp_frac: float = 0.01,
    blocksize: int = 64,
    clip_grid_steps: int = 19,
    min_clip_frac: float = 0.55,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hessian-optimal symmetric per-channel signed INT4 (`[-7, +7]`) GPTQ solver matching CoreML `int4`.

    Evaluates `{absmax_rtn, clipped_rtn, gptq_pass1, refit1, gptq_pass2, refit2}` under exact quadratic
    Hessian loss and selects the per-row argmin `(q_best_i8, scale_best_f16)` so every single row is
    guaranteed `MSE <= absmax RTN`. Returns `(w_q_f32, q_int8, scale_f16)` with exact reconstruction
    `w_q_f32 == q_int8.astype(float32) * scale_f16.astype(float32)[:, None]`.
    """
    if blocksize < 1:
        raise ValueError(f"blocksize must be >= 1, got {blocksize}")
    if clip_grid_steps < 2:
        raise ValueError(f"clip_grid_steps must be >= 2, got {clip_grid_steps}")
    if not (math.isfinite(min_clip_frac) and 0.1 <= min_clip_frac <= 1.0):
        raise ValueError(f"min_clip_frac must be in [0.1, 1.0], got {min_clip_frac}")

    orig_shape = w_f32.shape
    w_in = np.asarray(w_f32)
    if w_in.ndim < 2:
        raise ValueError(f"Expected >=2D weight matrix, got shape {orig_shape}")
    w_orig = np.asarray(w_in, dtype=np.float64).reshape(orig_shape[0], -1)
    if not np.all(np.isfinite(w_orig)):
        raise ValueError("Weight matrix contains non-finite entries")
    out_c, in_c = w_orig.shape
    if out_c == 0 or in_c == 0:
        return (
            np.zeros(orig_shape, dtype=np.float32),
            np.zeros((out_c, in_c), dtype=np.int8),
            np.zeros((out_c,), dtype=np.float16),
        )
    if hessian.shape != (in_c, in_c):
        raise ValueError(f"Expected Hessian shape {(in_c, in_c)}, got {hessian.shape}")

    chol_info: dict[str, Any] = {}
    u_inv_raw, r_reg, chol_info = _cholesky_hessian_inv_and_factor(
        hessian, damp_frac=damp_frac, diagnostics=chol_info, need_factor=True
    )
    h_diag = np.maximum(np.diag(hessian).astype(np.float64), 0.0)
    h_scale = max(float(np.max(np.abs(h_diag))), 1e-300)
    use_r_eval = (
        r_reg is not None
        and chol_info["dead_diagonal_count"] == 0
        and chol_info["method"] in ("cholesky", "cholesky_escalated")
    )
    if use_r_eval and r_reg is not None:
        r_sc = r_reg * (1.0 / math.sqrt(h_scale))
        r_scaled_f32: np.ndarray | None = np.ascontiguousarray(r_sc, dtype=np.float32)
        damp_scaled = float(chol_info["damp_used"]) / h_scale
        h_eval: np.ndarray | None = None
    else:
        r_scaled_f32 = None
        damp_scaled = 0.0
        h_eval = (0.5 * (hessian + hessian.T)) / h_scale

    u_diag = np.diag(u_inv_raw)
    dk_floor = max(float(np.max(u_diag)) * 1e-12 if u_diag.size else 0.0, 1e-300)

    # Candidate 0: exact CoreML symmetric absmax / 7 RTN baseline.
    absmax = np.max(np.abs(w_orig), axis=1)
    active = absmax > 0.0
    s0_f16 = _safe_w4_linear_scale_f16(absmax / 7.0, active)

    def _quant_rtn_i8(scale_f16: np.ndarray) -> np.ndarray:
        s64 = scale_f16.astype(np.float64)
        inv_s = np.where(active & (s64 > 0.0), 1.0 / np.maximum(s64, 1e-30), 0.0)
        q = np.clip(np.rint(w_orig * inv_s[:, None]), -7.0, 7.0).astype(np.int8)
        q[~active] = 0
        return q

    q0_i8 = _quant_rtn_i8(s0_f16)

    # Candidate 1: vectorized diagonal-Hessian optimal clipping grid search (row-chunked for bounded RAM).
    h_w = h_diag / h_scale
    s1_f16 = s0_f16.copy()
    q1_i8 = q0_i8.copy()
    alphas = np.linspace(min_clip_frac, 1.0, clip_grid_steps, dtype=np.float64)
    chunk_r = max(32, min(out_c, (4 * 1024 * 1024) // max(1, in_c * 8)))
    for r0 in range(0, out_c, chunk_r):
        r1 = min(out_c, r0 + chunk_r)
        wc = w_orig[r0:r1]
        ac = active[r0:r1]
        amc = absmax[r0:r1]
        best_err = np.full(r1 - r0, np.inf, dtype=np.float64)
        best_s = s0_f16[r0:r1].copy()
        for alpha in alphas:
            sa_f16 = _safe_w4_linear_scale_f16((alpha * amc) / 7.0, ac)
            sa = sa_f16.astype(np.float64)
            inv_sa = np.where(ac & (sa > 0.0), 1.0 / np.maximum(sa, 1e-30), 0.0)
            qa = np.clip(np.rint(wc * inv_sa[:, None]), -7.0, 7.0)
            diff = wc - qa * sa[:, None]
            err = (diff * diff) @ h_w
            better = ac & (err < best_err)
            best_err = np.where(better, err, best_err)
            best_s = np.where(better, sa_f16, best_s)
        s1_f16[r0:r1] = best_s
        s1_64 = best_s.astype(np.float64)
        inv_s1 = np.where(ac & (s1_64 > 0.0), 1.0 / np.maximum(s1_64, 1e-30), 0.0)
        q_chunk = np.clip(np.rint(wc * inv_s1[:, None]), -7.0, 7.0).astype(np.int8)
        q_chunk[~ac] = 0
        q1_i8[r0:r1] = q_chunk

    def _run_gptq_int4_pass(scale_f16: np.ndarray) -> np.ndarray:
        w_work = w_orig.copy()
        s64 = scale_f16.astype(np.float64)
        inv_s = np.where(active & (s64 > 0.0), 1.0 / np.maximum(s64, 1e-30), 0.0)
        q_codes = np.zeros((out_c, in_c), dtype=np.int8)
        for i1 in range(0, in_c, blocksize):
            i2 = min(i1 + blocksize, in_c)
            cnt = i2 - i1
            w1 = w_work[:, i1:i2].copy()
            err1 = np.empty_like(w1)
            u1 = u_inv_raw[i1:i2, i1:i2]
            for k in range(cnt):
                col = w1[:, k]
                d = max(float(u1[k, k]), dk_floor)
                qk = np.clip(np.rint(col * inv_s), -7.0, 7.0)
                qk[~active] = 0.0
                q_codes[:, i1 + k] = qk.astype(np.int8)
                q_col = qk * s64
                err_k = (col - q_col) / d
                err1[:, k] = err_k
                if k + 1 < cnt:
                    w1[:, k + 1 :] -= err_k[:, None] * u1[k, k + 1 :][None, :]
            if i2 < in_c:
                w_work[:, i2:] -= err1 @ u_inv_raw[i1:i2, i2:]
        q_codes[~active] = 0
        return q_codes

    q_p1_i8 = _run_gptq_int4_pass(s1_f16)
    s_ref1_f16 = _refit_w4_linear_scales(
        w_orig, q_p1_i8, s1_f16, active,
        use_r_eval=use_r_eval, r_scaled_f32=r_scaled_f32, damp_scaled=damp_scaled, h_eval=h_eval,
    )
    q_p2_i8 = _run_gptq_int4_pass(s_ref1_f16)
    s_ref2_f16 = _refit_w4_linear_scales(
        w_orig, q_p2_i8, s_ref1_f16, active,
        use_r_eval=use_r_eval, r_scaled_f32=r_scaled_f32, damp_scaled=damp_scaled, h_eval=h_eval,
    )

    candidates = (
        (q0_i8, s0_f16),
        (q1_i8, s1_f16),
        (q_p1_i8, s1_f16),
        (q_p1_i8, s_ref1_f16),
        (q_p2_i8, s_ref1_f16),
        (q_p2_i8, s_ref2_f16),
    )
    best_q = q0_i8.copy()
    best_s = s0_f16.copy()
    best_loss = _eval_w4_linear_hess_row_loss(
        w_orig,
        q0_i8.astype(np.float64) * s0_f16.astype(np.float64)[:, None],
        use_r_eval=use_r_eval, r_scaled_f32=r_scaled_f32, damp_scaled=damp_scaled, h_eval=h_eval,
    )
    for qc, sc in candidates[1:]:
        wc = qc.astype(np.float64) * sc.astype(np.float64)[:, None]
        lc = _eval_w4_linear_hess_row_loss(
            w_orig, wc,
            use_r_eval=use_r_eval, r_scaled_f32=r_scaled_f32, damp_scaled=damp_scaled, h_eval=h_eval,
        )
        take = lc < best_loss
        if np.any(take):
            best_q[take] = qc[take]
            best_s[take] = sc[take]
            best_loss[take] = lc[take]

    best_q[~active] = 0
    best_s[~active] = np.float16(0.0)
    w_q_f32 = (best_q.astype(np.float32) * best_s.astype(np.float32)[:, None]).reshape(orig_shape)
    return (
        np.ascontiguousarray(w_q_f32, dtype=np.float32),
        np.ascontiguousarray(best_q, dtype=np.int8),
        np.ascontiguousarray(best_s, dtype=np.float16),
    )


def quantize_w4_linear_clipped_rtn(
    w_f32: np.ndarray,
    *,
    clip_grid_steps: int = 19,
    min_clip_frac: float = 0.60,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Data-free L2-optimal per-row symmetric signed INT4 (`[-7, +7]`) clipping RTN (zero calibration)."""
    if clip_grid_steps < 2:
        raise ValueError(f"clip_grid_steps must be >= 2, got {clip_grid_steps}")
    if not (math.isfinite(min_clip_frac) and 0.1 <= min_clip_frac <= 1.0):
        raise ValueError(f"min_clip_frac must be in [0.1, 1.0], got {min_clip_frac}")

    orig_shape = w_f32.shape
    w_in = np.asarray(w_f32)
    if w_in.ndim < 2:
        raise ValueError(f"Expected >=2D weight matrix, got shape {orig_shape}")
    w_orig = np.asarray(w_in, dtype=np.float32).reshape(orig_shape[0], -1)
    if not np.all(np.isfinite(w_orig)):
        raise ValueError("Weight matrix contains non-finite entries")
    out_c, in_c = w_orig.shape
    if out_c == 0 or in_c == 0:
        return (
            np.zeros(orig_shape, dtype=np.float32),
            np.zeros((out_c, in_c), dtype=np.int8),
            np.zeros((out_c,), dtype=np.float16),
        )

    absmax = np.max(np.abs(w_orig), axis=1).astype(np.float64)
    active = absmax > 0.0
    s0_f16 = _safe_w4_linear_scale_f16(absmax / 7.0, active)
    best_s = s0_f16.copy()
    alphas = np.linspace(min_clip_frac, 1.0, clip_grid_steps, dtype=np.float64)
    chunk_r = max(32, min(out_c, (4 * 1024 * 1024) // max(1, in_c * 4)))
    q_out = np.zeros((out_c, in_c), dtype=np.int8)
    for r0 in range(0, out_c, chunk_r):
        r1 = min(out_c, r0 + chunk_r)
        wc = w_orig[r0:r1]
        ac = active[r0:r1]
        amc = absmax[r0:r1]
        best_err = np.full(r1 - r0, np.inf, dtype=np.float64)
        bs = s0_f16[r0:r1].copy()
        for alpha in alphas:
            sa_f16 = _safe_w4_linear_scale_f16((alpha * amc) / 7.0, ac)
            sa = sa_f16.astype(np.float32)
            inv_sa = np.where(ac & (sa > 0.0), 1.0 / np.maximum(sa, 1e-30), 0.0).astype(np.float32)
            qa = np.clip(np.rint(wc * inv_sa[:, None]), -7.0, 7.0)
            diff = wc - qa * sa[:, None]
            err = np.einsum("ij,ij->i", diff, diff, dtype=np.float64)
            better = ac & (err < best_err)
            best_err = np.where(better, err, best_err)
            bs = np.where(better, sa_f16, bs)
        best_s[r0:r1] = bs
        s32 = bs.astype(np.float32)
        inv_s = np.where(ac & (s32 > 0.0), 1.0 / np.maximum(s32, 1e-30), 0.0).astype(np.float32)
        qc = np.clip(np.rint(wc * inv_s[:, None]), -7.0, 7.0).astype(np.int8)
        qc[~ac] = 0
        q_out[r0:r1] = qc

    best_s[~active] = np.float16(0.0)
    w_q_f32 = (q_out.astype(np.float32) * best_s.astype(np.float32)[:, None]).reshape(orig_shape)
    return (
        np.ascontiguousarray(w_q_f32, dtype=np.float32),
        np.ascontiguousarray(q_out, dtype=np.int8),
        np.ascontiguousarray(best_s, dtype=np.float16),
    )


__all__ = [
    "CALIBRATION_LANGUAGES",
    "CALIBRATION_LOCALE_VOICES",
    "CALIBRATION_PROMPTS",
    "GptqSweepCache",
    "MULTILINGUAL_CALIBRATION_PROMPTS",
    "batched_greedy_d2_kmeans_1d_fp16",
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
    "oas_uncentered_moment",
    "quantize_w4_linear_clipped_rtn",
    "read_audio_16k_f32",
    "resolve_manifest_wav_paths",
    "solve_w4_linear_gptq_matrix",
    "weighted_kmeans_1d_fp16",
]
