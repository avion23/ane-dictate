"""Multilingual, DE/EN code-switching, and custom-vocabulary jargon evaluation harness.

Probes macOS ``say -v '?'`` for European language voices (``en``, ``de``, ``fr``, ``es``, ``it``, ``nl``),
synthesizes 16 kHz mono PCM16 WAVs alongside a 2.0 s silence control clip, and evaluates ``eval-stream``
across European languages (tracking German ``um``/``er`` retention) and domain jargon baseline vs ``--vocab``.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import tempfile
import wave
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ane_weights import asr_metrics
from ane_weights.policy import default_cache_dir, default_model_dir
from ane_weights.types import RATE
from ane_weights.vocab_learn import atomic_write_vocab_json, heuristic_extract_vocab

TARGET_LANGUAGES: tuple[str, ...] = ("en", "de", "fr", "es", "it", "nl")
SILENCE_DURATION_S: float = 2.0

_LOCALE_RE = re.compile(r"^[a-z]{2,3}(?:[_-][A-Za-z0-9]+)*$")
_EDGE_PUNCT: str = ".,;:!?\"'()[]{}"

_NOVELTY_SAY_VOICES: frozenset[str] = frozenset(
    {
        "Albert",
        "Bad News",
        "Bahh",
        "Bells",
        "Boing",
        "Bubbles",
        "Cellos",
        "Fred",
        "Good News",
        "Jester",
        "Junior",
        "Kathy",
        "Organ",
        "Ralph",
        "Superstar",
        "Trinoids",
        "Whisper",
        "Wobble",
        "Zarvox",
    }
)

_PREFERRED_VOICES: dict[str, tuple[str, ...]] = {
    "en": ("Samantha", "Daniel", "Daniel (English (UK))", "Alex", "Karen", "Moira", "Eddy (English (US))"),
    "de": ("Anna", "Anna (German (Germany))", "Helena", "Petra", "Viktor", "Eddy (German (Germany))"),
    "fr": ("Thomas", "Amélie", "Audrey", "Jacques", "Eddy (French (France))"),
    "es": ("Mónica", "Jorge", "Paulina", "Marisol", "Eddy (Spanish (Spain))"),
    "it": ("Alice", "Luca", "Federica", "Eddy (Italian (Italy))"),
    "nl": ("Xander", "Claire", "Ellen", "Eddy (Dutch (Netherlands))"),
}

_PREFERRED_LOCALES: dict[str, tuple[str, ...]] = {
    "en": ("en_US", "en_GB", "en_AU", "en_IE"),
    "de": ("de_DE", "de_AT", "de_CH"),
    "fr": ("fr_FR", "fr_CA"),
    "es": ("es_ES", "es_MX"),
    "it": ("it_IT",),
    "nl": ("nl_NL", "nl_BE"),
}

LANGUAGE_PROMPTS: dict[str, tuple[str, ...]] = {
    "en": (
        "The morning train arrived on time at the central station.",
        "Please verify the audio buffer before starting the recording.",
    ),
    "de": (
        "Er sagte, wir treffen uns um acht Uhr am Bahnhof.",
        "Wir bitten um kurze Rückmeldung, bevor er morgen abreist.",
        "Um neun Uhr erklärt er das neue Protokoll im Büro.",
    ),
    "fr": (
        "Bonjour, la réunion commence à dix heures dans la grande salle.",
        "Merci de vérifier le rapport avant demain matin.",
    ),
    "es": (
        "Buenos días, la reunión comienza a las diez en la oficina.",
        "Por favor revisa el documento antes de enviarlo.",
    ),
    "it": (
        "Buongiorno, la riunione inizia alle dieci nel nostro ufficio.",
        "Per favore controlla il documento prima di partire.",
    ),
    "nl": (
        "Goedemorgen, de vergadering begint om tien uur op kantoor.",
        "Controleer het rapport voordat je het verstuurt.",
    ),
}

CODESWITCH_PROMPTS: tuple[tuple[tuple[str, str], ...], ...] = (
    (("de", "Wir starten das"), ("en", "CoreML deployment"), ("de", "morgen um zehn Uhr.")),
    (("de", "Er prüft heute die"), ("en", "FastConformer pipeline"), ("de", "vor dem"), ("en", "release.")),
)

JARGON_TERMS: tuple[str, ...] = (
    "Parakeet",
    "Walduk",
    "CoreML",
    "ane-dictate",
    "FastConformer",
    "GPTQ",
    "LayerNorm",
)

JARGON_PROMPTS: tuple[str, ...] = (
    "Parakeet uses FastConformer with LayerNorm and GPTQ quantization on CoreML.",
    "Configure ane-dictate for Walduk with CoreML and Parakeet.",
    "Compare Walduk against Parakeet after LayerNorm and GPTQ tuning.",
    "Run FastConformer diagnostics in ane-dictate before exporting CoreML for $250.",
)

CLEAN_CONTROL_PROMPTS: tuple[str, ...] = (
    "The afternoon meeting moved to the second floor conference room.",
    "Please close the window before leaving the office tonight.",
)

DEFAULT_JARGON_CORRECTIONS: tuple[dict[str, str], ...] = (
    {"raw": "paracade uses fast conformer", "corrected": "Parakeet uses FastConformer"},
    {"raw": "well duck with core ml", "corrected": "Walduk with CoreML"},
    {"raw": "ane dictate uses layer norm and gpt q", "corrected": "ane-dictate uses LayerNorm and GPTQ"},
)


@dataclass(frozen=True)
class SayVoice:
    """One voice entry parsed from ``say -v '?'``."""

    name: str
    locale: str
    lang: str


def parse_say_voice_table(output: str) -> list[SayVoice]:
    """Parses macOS ``say -v '?'`` output into unique ``SayVoice`` records."""
    voices: list[SayVoice] = []
    seen: set[tuple[str, str]] = set()
    for line in output.splitlines():
        head = line.split("#", 1)[0].strip()
        if not head:
            continue
        parts = head.rsplit(None, 1)
        if len(parts) != 2:
            continue
        name, locale = parts[0].strip(), parts[1].strip()
        if not name or not _LOCALE_RE.match(locale):
            continue
        lang = locale.split("_", 1)[0].split("-", 1)[0].lower()
        key = (name, locale)
        if key not in seen:
            seen.add(key)
            voices.append(SayVoice(name=name, locale=locale, lang=lang))
    return voices


def select_voices_by_language(
    voices: Sequence[SayVoice],
    languages: Sequence[str] = TARGET_LANGUAGES,
) -> dict[str, str | None]:
    """Selects one best available voice per language, or ``None`` if absent."""
    by_lang: dict[str, list[SayVoice]] = {}
    for v in voices:
        by_lang.setdefault(v.lang, []).append(v)

    selected: dict[str, str | None] = {}
    for lang in languages:
        candidates = by_lang.get(lang, [])
        if not candidates:
            selected[lang] = None
            continue
        non_novelty = [v for v in candidates if v.name not in _NOVELTY_SAY_VOICES]
        pool = non_novelty or candidates
        by_name = {v.name: v for v in pool}

        picked: str | None = None
        for pref in _PREFERRED_VOICES.get(lang, ()):
            if pref in by_name:
                picked = pref
                break

        if picked is None:
            pref_locales = _PREFERRED_LOCALES.get(lang, ())
            for loc in pref_locales:
                loc_matches = sorted(v.name for v in pool if v.locale == loc)
                if loc_matches:
                    picked = loc_matches[0]
                    break

        if picked is None:
            picked = sorted(v.name for v in pool)[0]

        selected[lang] = picked
    return selected


def probe_say_voices(languages: Sequence[str] = TARGET_LANGUAGES) -> dict[str, str | None]:
    """Probes ``/usr/bin/say -v '?'`` and returns ``{lang: voice_or_None}``."""
    say_bin = Path("/usr/bin/say")
    if not say_bin.is_file():
        return {lang: None for lang in languages}
    proc = subprocess.run([str(say_bin), "-v", "?"], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return {lang: None for lang in languages}
    return select_voices_by_language(parse_say_voice_table(proc.stdout), languages=languages)


def _read_wav_pcm16(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as w:
        if w.getnchannels() != 1 or w.getsampwidth() != 2:
            raise ValueError(f"{path}: expected mono PCM16 WAV")
        sr = w.getframerate()
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
        return pcm.astype(np.float32) / 32768.0, sr


def _write_wav_pcm16(path: Path, samples: np.ndarray, *, sr: int = RATE) -> None:
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim != 1 or not np.all(np.isfinite(arr)):
        raise ValueError("WAV samples must be a finite 1D array")
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(np.round(arr * 32768.0), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def synthesize_say_16k(text: str, voice: str) -> np.ndarray:
    """Synthesizes ``text`` with macOS ``say`` + ``afconvert`` into mono 16 kHz float32 samples."""
    with tempfile.TemporaryDirectory() as tmp:
        aiff = Path(tmp) / "clip.aiff"
        wav_p = Path(tmp) / "clip.wav"
        subprocess.run(["/usr/bin/say", "-v", voice, "-o", str(aiff), text], check=True)
        subprocess.run(
            ["/usr/bin/afconvert", "-f", "WAVE", "-d", f"LEI16@{RATE}", "-c", "1", str(aiff), str(wav_p)],
            check=True,
        )
        samples, sr = _read_wav_pcm16(wav_p)
    if sr != RATE:
        raise RuntimeError(f"Expected {RATE} Hz from afconvert, got {sr}")
    return samples


def build_default_jargon_vocab(*, default_boost: float = 2.5) -> dict[str, Any]:
    """Generates a deterministic ``vocab.json`` covering ``JARGON_TERMS`` via ``vocab_learn``."""
    learned = heuristic_extract_vocab(DEFAULT_JARGON_CORRECTIONS, min_count=1, default_boost=default_boost)
    seen = {h.casefold() for h in learned["hotwords"]}
    for term in JARGON_TERMS:
        if term.casefold() not in seen:
            seen.add(term.casefold())
            learned["hotwords"].append(term)
    return learned


def _surface_tokens(text: str) -> list[str]:
    return [tok for raw in text.split() if (tok := raw.strip(_EDGE_PUNCT))]


def compute_jargon_recall(
    ref_texts: Sequence[str],
    hyp_texts: Sequence[str],
    terms: Sequence[str] = JARGON_TERMS,
) -> dict[str, Any]:
    """Computes multiset recall of ``terms`` present in ``ref_texts`` and reproduced in ``hyp_texts``."""
    if len(ref_texts) != len(hyp_texts):
        raise ValueError(f"{len(ref_texts)} references for {len(hyp_texts)} hypotheses")

    term_fold = {t.casefold(): t for t in terms}
    expected_total = 0
    matched_ci = 0
    matched_exact = 0
    per_term: dict[str, dict[str, int]] = {t: {"expected": 0, "matched": 0, "exact": 0} for t in terms}

    for ref, hyp in zip(ref_texts, hyp_texts, strict=True):
        ref_tokens = _surface_tokens(ref)
        hyp_tokens = _surface_tokens(hyp)
        ref_ci = Counter(tok.casefold() for tok in ref_tokens if tok.casefold() in term_fold)
        hyp_ci = Counter(tok.casefold() for tok in hyp_tokens)
        hyp_exact = Counter(hyp_tokens)

        for key, want_n in ref_ci.items():
            canon = term_fold[key]
            hit_ci = min(want_n, hyp_ci[key])
            hit_ex = min(want_n, hyp_exact[canon])
            expected_total += want_n
            matched_ci += hit_ci
            matched_exact += hit_ex
            per_term[canon]["expected"] += want_n
            per_term[canon]["matched"] += hit_ci
            per_term[canon]["exact"] += hit_ex

    return {
        "expected": expected_total,
        "matched": matched_ci,
        "recall_pct": round(100.0 * matched_ci / expected_total, 2) if expected_total else None,
        "exact_matched": matched_exact,
        "exact_recall_pct": round(100.0 * matched_exact / expected_total, 2) if expected_total else None,
        "per_term": per_term,
    }


def compute_token_retention(
    ref_texts: Sequence[str],
    hyp_texts: Sequence[str],
    target_tokens: Sequence[str] = ("um", "er"),
) -> dict[str, Any]:
    """Computes retention of specific tokens (e.g. German ``um`` and ``er``) across paired transcripts."""
    if len(ref_texts) != len(hyp_texts):
        raise ValueError(f"{len(ref_texts)} references for {len(hyp_texts)} hypotheses")

    targets = tuple(t.lower() for t in target_tokens)
    per_tok: dict[str, dict[str, Any]] = {t: {"expected": 0, "retained": 0} for t in targets}

    for ref, hyp in zip(ref_texts, hyp_texts, strict=True):
        ref_counts = Counter(asr_metrics.normalize_words(ref))
        hyp_counts = Counter(asr_metrics.normalize_words(hyp))
        for tok in targets:
            want = ref_counts[tok]
            got = min(want, hyp_counts[tok])
            per_tok[tok]["expected"] += want
            per_tok[tok]["retained"] += got

    expected = sum(v["expected"] for v in per_tok.values())
    retained = sum(v["retained"] for v in per_tok.values())
    for stats in per_tok.values():
        stats["retention_pct"] = round(100.0 * stats["retained"] / stats["expected"], 2) if stats["expected"] else None

    return {
        "expected": expected,
        "retained": retained,
        "retention_pct": round(100.0 * retained / expected, 2) if expected else None,
        "per_token": per_tok,
    }


def count_false_insertions_on_silence(rows: Sequence[dict[str, Any]]) -> int:
    """Counts hallucinated words across silence control clips (must be 0)."""
    return sum(len(asr_metrics.normalize_words(str(row.get("text", "")))) for row in rows)


def count_clean_jargon_false_insertions(
    hyp_texts: Sequence[str],
    terms: Sequence[str] = JARGON_TERMS,
) -> int:
    """Counts occurrences of jargon terms falsely inserted into clean non-jargon control transcripts."""
    wanted = {t.casefold() for t in terms}
    return sum(1 for hyp in hyp_texts for tok in _surface_tokens(hyp) if tok.casefold() in wanted)


def build_multilingual_manifest(
    out_dir: Path | str,
    *,
    voices_by_lang: dict[str, str | None] | None = None,
    synthesizer: Callable[[str, str], np.ndarray] | None = None,
    rebuild: bool = False,
) -> dict[str, Any]:
    """Builds (or loads cached) multilingual + jargon + control WAV suite and manifest in ``out_dir``."""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "manifest.json"
    voices = dict(voices_by_lang) if voices_by_lang is not None else probe_say_voices()

    if not rebuild and manifest_path.is_file():
        cached = json.loads(manifest_path.read_text(encoding="utf-8"))
        clips_ok = all(Path(c["wav"]).is_file() for c in cached.get("clips", ()))
        if cached.get("voices") == voices and clips_ok:
            return cached

    synth_fn = synthesizer or synthesize_say_16k
    clips_dir = root / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    clips: list[dict[str, Any]] = []
    languages_status: dict[str, dict[str, Any]] = {}

    # 1. European languages
    for lang in TARGET_LANGUAGES:
        voice = voices.get(lang)
        if not voice:
            languages_status[lang] = {"voice": None, "status": "skipped_no_voice", "clips": 0}
            continue
        prompts = LANGUAGE_PROMPTS[lang]
        for idx, text in enumerate(prompts):
            wav_p = (clips_dir / f"lang_{lang}_{idx:02d}.wav").resolve()
            samples = synth_fn(text, voice)
            _write_wav_pcm16(wav_p, samples, sr=RATE)
            clips.append(
                {
                    "id": f"lang_{lang}_{idx:02d}",
                    "suite": "multilingual",
                    "category": f"lang_{lang}",
                    "lang": lang,
                    "voice": voice,
                    "wav": str(wav_p),
                    "text": text,
                    "ref": text,
                    "duration_s": round(len(samples) / RATE, 3),
                }
            )
        languages_status[lang] = {"voice": voice, "status": "ready", "clips": len(prompts)}

    # 2. Bilingual DE/EN code-switching when both voices exist
    de_voice = voices.get("de")
    en_voice = voices.get("en")
    if de_voice and en_voice:
        gap = np.zeros(int(0.06 * RATE), dtype=np.float32)
        for idx, segments in enumerate(CODESWITCH_PROMPTS):
            parts: list[np.ndarray] = []
            for seg_i, (seg_lang, seg_text) in enumerate(segments):
                if seg_i > 0:
                    parts.append(gap)
                seg_voice = de_voice if seg_lang == "de" else en_voice
                parts.append(synth_fn(seg_text, seg_voice))
            combined = np.concatenate(parts).astype(np.float32)
            full_ref = " ".join(seg_text for _, seg_text in segments)
            wav_p = (clips_dir / f"codeswitch_de_en_{idx:02d}.wav").resolve()
            _write_wav_pcm16(wav_p, combined, sr=RATE)
            clips.append(
                {
                    "id": f"codeswitch_de_en_{idx:02d}",
                    "suite": "multilingual",
                    "category": "codeswitch_de_en",
                    "lang": "de+en",
                    "voice": f"{de_voice}+{en_voice}",
                    "wav": str(wav_p),
                    "text": full_ref,
                    "ref": full_ref,
                    "duration_s": round(len(combined) / RATE, 3),
                }
            )
        languages_status["de_en_codeswitch"] = {
            "voice": f"{de_voice}+{en_voice}",
            "status": "ready",
            "clips": len(CODESWITCH_PROMPTS),
        }
    else:
        languages_status["de_en_codeswitch"] = {
            "voice": None,
            "status": "skipped_no_voice",
            "clips": 0,
        }

    # 3. Domain jargon English phrases + clean non-jargon + 2 s silence control clips
    if en_voice:
        for idx, text in enumerate(JARGON_PROMPTS):
            wav_p = (clips_dir / f"jargon_{idx:02d}.wav").resolve()
            samples = synth_fn(text, en_voice)
            _write_wav_pcm16(wav_p, samples, sr=RATE)
            clips.append(
                {
                    "id": f"jargon_{idx:02d}",
                    "suite": "jargon_eval",
                    "category": "domain_jargon",
                    "lang": "en",
                    "voice": en_voice,
                    "wav": str(wav_p),
                    "text": text,
                    "ref": text,
                    "duration_s": round(len(samples) / RATE, 3),
                }
            )
        for idx, text in enumerate(CLEAN_CONTROL_PROMPTS):
            wav_p = (clips_dir / f"clean_{idx:02d}.wav").resolve()
            samples = synth_fn(text, en_voice)
            _write_wav_pcm16(wav_p, samples, sr=RATE)
            clips.append(
                {
                    "id": f"clean_{idx:02d}",
                    "suite": "jargon_eval",
                    "category": "clean_control",
                    "lang": "en",
                    "voice": en_voice,
                    "wav": str(wav_p),
                    "text": text,
                    "ref": text,
                    "duration_s": round(len(samples) / RATE, 3),
                }
            )

    silence_samples = np.zeros(int(round(SILENCE_DURATION_S * RATE)), dtype=np.float32)
    silence_wav = (clips_dir / "silence_2s.wav").resolve()
    _write_wav_pcm16(silence_wav, silence_samples, sr=RATE)
    clips.append(
        {
            "id": "silence_2s",
            "suite": "jargon_eval",
            "category": "silence_control",
            "lang": "none",
            "voice": "none",
            "wav": str(silence_wav),
            "text": "",
            "ref": "",
            "duration_s": SILENCE_DURATION_S,
        }
    )

    manifest = {
        "sample_rate": RATE,
        "voices": voices,
        "languages": languages_status,
        "clips": clips,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def run_eval_stream(
    binary: str | Path,
    model: str | Path,
    backend: str,
    precision: str,
    modes: Sequence[str],
    items: Sequence[dict[str, Any]],
    *,
    vocab_path: str | Path | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Runs ``eval-stream`` for ``items`` and returns mode-keyed scored rows."""
    if not items:
        return {m: [] for m in modes}
    mode_arg = asr_metrics.mode_argument(modes)
    cmd = [
        str(binary),
        "--backend",
        backend,
        "--precision",
        precision,
        "--model",
        str(model),
        "--mode",
        mode_arg,
    ]
    if vocab_path is not None:
        cmd.extend(["--vocab", str(vocab_path)])
    cmd.extend(it["wav"] for it in items)

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed ({proc.returncode}): {proc.stderr.strip()}")
    parsed = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    by_mode = asr_metrics.split_rows_by_mode(parsed, modes)
    return {
        mode: asr_metrics.score_rows(items, by_mode[mode], mid_break_categories=())
        for mode in modes
    }


def _modes_from_arg(mode: str) -> tuple[str, ...]:
    if mode == "both":
        return ("batch", "live")
    if mode in asr_metrics.MODES:
        return (mode,)
    raise ValueError(f"Unsupported mode {mode!r}: expected 'live', 'batch', or 'both'")


def _wer_pct_from_rows(rows: Sequence[dict[str, Any]], *, normalized: bool = False) -> float | None:
    if not rows:
        return None
    if normalized:
        ref_w = sum(r["norm_ref_words"] for r in rows)
        err = sum(r["norm_sub"] + r["norm_del"] + r["norm_ins"] for r in rows)
    else:
        ref_w = sum(r["ref_words"] for r in rows)
        err = sum(r["sub"] + r["del"] + r["ins"] for r in rows)
    return round(100.0 * err / ref_w, 2) if ref_w else None


def evaluate_multilingual(
    manifest: dict[str, Any],
    *,
    binary: str | Path,
    model: str | Path,
    backend: str = "parakeet-coreml",
    precision: str = "q8",
    mode: str = "both",
    vocab_path: str | Path,
) -> dict[str, Any]:
    """Runs multilingual + jargon baseline-vs-vocab evaluation and aggregates structured metrics."""
    modes = _modes_from_arg(mode)
    clips: list[dict[str, Any]] = list(manifest["clips"])
    multi_items = [c for c in clips if c["suite"] == "multilingual"]
    jargon_suite_items = [c for c in clips if c["suite"] == "jargon_eval"]

    multi_scored = run_eval_stream(binary, model, backend, precision, modes, multi_items)
    base_scored = run_eval_stream(binary, model, backend, precision, modes, jargon_suite_items)
    vocab_scored = run_eval_stream(
        binary,
        model,
        backend,
        precision,
        modes,
        jargon_suite_items,
        vocab_path=vocab_path,
    )

    per_mode_report: dict[str, Any] = {}
    silence_guard_passed = True

    for m in modes:
        m_rows = multi_scored[m]
        lang_results: dict[str, Any] = {}
        for lang, meta in manifest["languages"].items():
            if meta["status"] == "skipped_no_voice":
                lang_results[lang] = {**meta, "wer_pct": None, "norm_wer_pct": None}
                continue
            cat = "codeswitch_de_en" if lang == "de_en_codeswitch" else f"lang_{lang}"
            rows = [r for r in m_rows if r["category"] == cat]
            entry: dict[str, Any] = {
                "voice": meta["voice"],
                "status": "evaluated",
                "clips": len(rows),
                "wer_pct": _wer_pct_from_rows(rows, normalized=False),
                "norm_wer_pct": _wer_pct_from_rows(rows, normalized=True),
            }
            if lang == "de":
                entry["german_um_er_retention"] = compute_token_retention(
                    [r["ref"] for r in rows],
                    [r["hyp"] for r in rows],
                    target_tokens=("um", "er"),
                )
            lang_results[lang] = entry

        b_rows = base_scored[m]
        v_rows = vocab_scored[m]

        b_jargon = [r for r in b_rows if r["category"] == "domain_jargon"]
        v_jargon = [r for r in v_rows if r["category"] == "domain_jargon"]
        b_clean = [r for r in b_rows if r["category"] == "clean_control"]
        v_clean = [r for r in v_rows if r["category"] == "clean_control"]
        b_sil = [r for r in b_rows if r["category"] == "silence_control"]
        v_sil = [r for r in v_rows if r["category"] == "silence_control"]

        sil_ins_base = count_false_insertions_on_silence([{"text": r["hyp"]} for r in b_sil])
        sil_ins_vocab = count_false_insertions_on_silence([{"text": r["hyp"]} for r in v_sil])
        if sil_ins_base > 0 or sil_ins_vocab > 0:
            silence_guard_passed = False

        jargon_recall_before = compute_jargon_recall([r["ref"] for r in b_jargon], [r["hyp"] for r in b_jargon])
        jargon_recall_after = compute_jargon_recall([r["ref"] for r in v_jargon], [r["hyp"] for r in v_jargon])

        per_mode_report[m] = {
            "languages": lang_results,
            "jargon_comparison": {
                "baseline": {
                    "wer_pct": _wer_pct_from_rows(b_jargon, normalized=False),
                    "norm_wer_pct": _wer_pct_from_rows(b_jargon, normalized=True),
                    "jargon_recall": jargon_recall_before,
                    "clean_wer_pct": _wer_pct_from_rows(b_clean, normalized=False),
                    "clean_false_jargon_insertions": count_clean_jargon_false_insertions([r["hyp"] for r in b_clean]),
                    "silence_false_insertions": sil_ins_base,
                },
                "with_vocab": {
                    "wer_pct": _wer_pct_from_rows(v_jargon, normalized=False),
                    "norm_wer_pct": _wer_pct_from_rows(v_jargon, normalized=True),
                    "jargon_recall": jargon_recall_after,
                    "clean_wer_pct": _wer_pct_from_rows(v_clean, normalized=False),
                    "clean_false_jargon_insertions": count_clean_jargon_false_insertions([r["hyp"] for r in v_clean]),
                    "silence_false_insertions": sil_ins_vocab,
                },
            },
        }

    return {
        "backend": backend,
        "precision": precision,
        "modes": list(modes),
        "vocab_path": str(vocab_path),
        "voices": manifest["voices"],
        "silence_guard_passed": silence_guard_passed,
        "results": per_mode_report,
    }


def add_multilingual_arguments(parser: argparse.ArgumentParser) -> None:
    """Registers CLI arguments for ``eval-multilingual``."""
    parser.add_argument("--binary", default="./build/eval-stream", help="Path to eval-stream binary.")
    parser.add_argument("--model", default=str(default_model_dir()), help="Parakeet model directory.")
    parser.add_argument(
        "--backend",
        default="parakeet-coreml",
        choices=("parakeet-ane", "parakeet-coreml", "parakeet-mlx", "whistle"),
        help="ASR backend passed to eval-stream.",
    )
    parser.add_argument("--precision", default="q8", choices=("fp16", "q8", "q4"), help="Quantization precision.")
    parser.add_argument(
        "--mode",
        default="both",
        choices=("both", "live", "batch"),
        help="Evaluation mode passed to eval-stream (default: both).",
    )
    parser.add_argument(
        "--out-dir",
        default=str(default_cache_dir() / "multilingual_eval"),
        help="Directory for synthesized WAVs, manifest.json, and generated jargon_vocab.json.",
    )
    parser.add_argument(
        "--vocab",
        default=None,
        help="Optional vocab.json path (if omitted, generates <out-dir>/jargon_vocab.json).",
    )
    parser.add_argument("--rebuild", action="store_true", help="Re-synthesize WAVs even if cached.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Probe voices and build manifest/vocab without running eval-stream.",
    )
    parser.add_argument(
        "--json",
        nargs="?",
        const="-",
        default=None,
        help="Emit JSON output (to stdout with bare --json, or to PATH when provided).",
    )


def _print_summary(report: dict[str, Any]) -> None:
    print(
        f"[eval-multilingual] backend={report['backend']} precision={report['precision']} "
        f"silence_guard_passed={report['silence_guard_passed']}"
    )
    for mode, data in report["results"].items():
        print(f"  [{mode}] Languages:")
        for lang, st in data["languages"].items():
            if st["status"] == "skipped_no_voice":
                print(f"    {lang}: skipped_no_voice")
            else:
                extra = ""
                if "german_um_er_retention" in st:
                    ret = st["german_um_er_retention"]
                    extra = f" um/er_ret={ret['retained']}/{ret['expected']}"
                print(f"    {lang} ({st['voice']}): WER={st['wer_pct']} NormWER={st['norm_wer_pct']}{extra}")
        jc = data["jargon_comparison"]
        b, v = jc["baseline"], jc["with_vocab"]
        print(
            f"  [{mode}] Jargon baseline -> vocab: "
            f"WER {b['wer_pct']} -> {v['wer_pct']} | "
            f"NormWER {b['norm_wer_pct']} -> {v['norm_wer_pct']} | "
            f"JargonRecall {b['jargon_recall']['recall_pct']}% -> {v['jargon_recall']['recall_pct']}% | "
            f"SilenceIns {b['silence_false_insertions']} / {v['silence_false_insertions']}"
        )


def run_multilingual(args: argparse.Namespace) -> int:
    """Executes ``eval-multilingual`` CLI workflow."""
    out_dir = Path(args.out_dir)
    manifest = build_multilingual_manifest(out_dir, rebuild=bool(getattr(args, "rebuild", False)))

    if getattr(args, "vocab", None):
        vocab_path = Path(args.vocab)
    else:
        vocab_path = out_dir / "jargon_vocab.json"
        atomic_write_vocab_json(vocab_path, build_default_jargon_vocab())

    if getattr(args, "dry_run", False):
        payload: dict[str, Any] = {
            "dry_run": True,
            "out_dir": str(out_dir),
            "vocab_path": str(vocab_path),
            "voices": manifest["voices"],
            "languages": manifest["languages"],
            "clips_count": len(manifest["clips"]),
        }
        exit_code = 0
    else:
        binary = Path(args.binary)
        if not binary.is_file():
            raise FileNotFoundError(f"eval-stream binary not found: {binary}")
        payload = evaluate_multilingual(
            manifest,
            binary=binary,
            model=args.model,
            backend=args.backend,
            precision=args.precision,
            mode=args.mode,
            vocab_path=vocab_path,
        )
        exit_code = 0 if payload["silence_guard_passed"] else 1

    json_arg = getattr(args, "json", None)
    if json_arg == "-":
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    elif json_arg:
        out_p = Path(json_arg)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[eval-multilingual] Wrote JSON -> {out_p}")
    elif payload.get("dry_run"):
        print(f"[eval-multilingual] dry-run: {payload['clips_count']} clips prepared in {out_dir}")
        for lang, meta in payload["languages"].items():
            print(f"  {lang}: {meta['status']} (voice={meta['voice']})")
    else:
        _print_summary(payload)

    return exit_code


__all__ = [
    "CLEAN_CONTROL_PROMPTS",
    "CODESWITCH_PROMPTS",
    "DEFAULT_JARGON_CORRECTIONS",
    "JARGON_PROMPTS",
    "JARGON_TERMS",
    "LANGUAGE_PROMPTS",
    "SILENCE_DURATION_S",
    "TARGET_LANGUAGES",
    "SayVoice",
    "add_multilingual_arguments",
    "build_default_jargon_vocab",
    "build_multilingual_manifest",
    "compute_jargon_recall",
    "compute_token_retention",
    "count_clean_jargon_false_insertions",
    "count_false_insertions_on_silence",
    "evaluate_multilingual",
    "parse_say_voice_table",
    "probe_say_voices",
    "run_eval_stream",
    "run_multilingual",
    "select_voices_by_language",
    "synthesize_say_16k",
]
