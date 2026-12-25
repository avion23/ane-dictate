"""Multilingual, DE/EN code-switching, and custom-vocabulary jargon evaluation harness.

Probes macOS ``say -v '?'`` for European language voices (``en``, ``de``, ``fr``, ``es``, ``it``, ``nl``),
synthesizes 16 kHz mono PCM16 WAVs alongside a 2.0 s silence control clip, and evaluates ``eval-stream``
across European languages and domain jargon baseline vs ``--vocab``.

Every language is scored by its own rules and reported under three normalizers: raw words (``wer_pct``), the
diacritic-preserving canonical words (``norm_wer_pct``) and the Hugging Face OpenASR leaderboard words
(``open_asr_wer_pct``, comparable to Tables 11-13 of arXiv:2509.14128v2). A language set is a few dozen words,
so each result carries its ``one_word_quantum_pct`` and the Wilson 95 % interval of its normalized WER. German
``um``/``er`` and Dutch ``er`` are words the hesitation filter must keep; their retention is tracked.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import tempfile
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ane_weights import asr_metrics
from ane_weights.audio import SAY_BIN, synthesize_say, write_wav_f32
from ane_weights.eval.runner import invoke_eval_stream
from ane_weights.policy import default_cache_dir, default_model_dir
from ane_weights.types import RATE
from ane_weights.vocab_learn import atomic_write_vocab_json, heuristic_extract_vocab

TARGET_LANGUAGES: tuple[str, ...] = ("en", "de", "fr", "es", "it", "nl")
SILENCE_DURATION_S: float = 2.0

def _is_valid_locale(locale: str) -> bool:
    """Matches ``^[a-z]{2,3}(?:[_-][A-Za-z0-9]+)*$`` in linear time."""
    parts = locale.replace("-", "_").split("_")
    if not parts:
        return False
    lead = parts[0]
    if not (2 <= len(lead) <= 3 and lead.isascii() and lead.isalpha() and lead.islower()):
        return False
    return all(bool(p) and p.isascii() and p.isalnum() for p in parts[1:])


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

# Everyday sentences, at least four per language, with the diacritics and elisions of each orthography. The
# German set says "um" and "er" and the Dutch set "er" as words: a hesitation filter that drops them fails here.
LANGUAGE_PROMPTS: dict[str, tuple[str, ...]] = {
    "en": (
        "The morning train arrived on time at the central station.",
        "Please verify the audio buffer before starting the recording.",
        "She asked whether the delivery could arrive before noon on Thursday.",
        "We walked along the river and talked about the long weekend ahead.",
    ),
    "de": (
        "Er sagte, wir treffen uns um acht Uhr am Bahnhof.",
        "Wir bitten um kurze Rückmeldung, bevor er morgen abreist.",
        "Um neun Uhr erklärt er das neue Protokoll im Büro.",
        "Könnten Sie mir später die geänderten Unterlagen für die Prüfung schicken?",
        "Die Straße vor unserem Haus wird nächste Woche wegen Bauarbeiten gesperrt.",
    ),
    "fr": (
        "Bonjour, la réunion commence à dix heures dans la grande salle.",
        "Merci de vérifier le rapport avant demain matin.",
        "L'école du quartier sera fermée pendant les vacances d'été.",
        "Où est-ce que tu as garé la voiture hier soir après le dîner ?",
        "Ça m'étonnerait qu'il reçoive le colis avant la fin du mois.",
    ),
    "es": (
        "Buenos días, la reunión comienza a las diez en la oficina.",
        "Por favor revisa el documento antes de enviarlo.",
        "¿Dónde está la estación de tren más cercana?",
        "Mañana por la mañana el niño irá al colegio con su compañero.",
        "Me gustaría reservar una habitación tranquila para el próximo miércoles.",
    ),
    "it": (
        "Buongiorno, la riunione inizia alle dieci nel nostro ufficio.",
        "Per favore controlla il documento prima di partire.",
        "Perché non andiamo al mercato più tardi, così compriamo la frutta?",
        "La città è bellissima di sera, soprattutto vicino al fiume.",
        "Ho già prenotato un tavolo per giovedì, però arriverò un po' più tardi.",
    ),
    "nl": (
        "Goedemorgen, de vergadering begint om tien uur op kantoor.",
        "Controleer het rapport voordat je het verstuurt.",
        "Er ligt nog een belangrijk bericht voor je op tafel.",
        "Ik denk dat er morgen geen trein naar België rijdt.",
        "Zij heeft er vorige week met haar collega's over gesproken.",
        "De coördinator is geïnteresseerd in onze financiële ideeën.",
    ),
}
# Words of a language that are hesitations in others: the tokens whose retention is reported for it.
RETENTION_TOKENS: dict[str, tuple[str, ...]] = {"de": ("um", "er"), "nl": ("er",)}
RETENTION_KEYS: dict[str, str] = {"de": "german_um_er_retention", "nl": "dutch_er_retention"}

CODESWITCH_PROMPTS: tuple[tuple[tuple[str, str], ...], ...] = (
    (("de", "Wir starten das"), ("en", "CoreML deployment"), ("de", "morgen um zehn Uhr.")),
    (("de", "Er prüft heute die"), ("en", "FastConformer pipeline"), ("de", "vor dem"), ("en", "release.")),
)

JARGON_TERMS: tuple[str, ...] = (
    "Parakeet",
    "Kestrelix",
    "CoreML",
    "ane-dictate",
    "FastConformer",
    "GPTQ",
    "LayerNorm",
)

JARGON_PROMPTS: tuple[str, ...] = (
    "Parakeet uses FastConformer with LayerNorm and GPTQ quantization on CoreML.",
    "Configure ane-dictate for Kestrelix with CoreML and Parakeet.",
    "Compare Kestrelix against Parakeet after LayerNorm and GPTQ tuning.",
    "Run FastConformer diagnostics in ane-dictate before exporting CoreML for $250.",
)

CLEAN_CONTROL_PROMPTS: tuple[str, ...] = (
    "The afternoon meeting moved to the second floor conference room.",
    "Please close the window before leaving the office tonight.",
)

DEFAULT_JARGON_CORRECTIONS: tuple[dict[str, str], ...] = (
    {"raw": "paracade uses fast conformer", "corrected": "Parakeet uses FastConformer"},
    {"raw": "cast relics with core ml", "corrected": "Kestrelix with CoreML"},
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
        if not name or not _is_valid_locale(locale):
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
    *,
    allow_unpreferred_fallback: bool = True,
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
            if not allow_unpreferred_fallback:
                raise RuntimeError(
                    f"No preferred voice or locale matched for language '{lang}'; "
                    f"available: {sorted(v.name for v in pool)}"
                )
            picked = sorted(v.name for v in pool)[0]

        selected[lang] = picked
    return selected


def probe_say_voices(
    languages: Sequence[str] = TARGET_LANGUAGES,
    *,
    allow_unpreferred_fallback: bool = True,
) -> dict[str, str | None]:
    """Probes ``/usr/bin/say -v '?'`` and returns ``{lang: voice_or_None}``."""
    if not Path(SAY_BIN).is_file():
        return {lang: None for lang in languages}
    proc = subprocess.run([SAY_BIN, "-v", "?"], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return {lang: None for lang in languages}
    return select_voices_by_language(
        parse_say_voice_table(proc.stdout),
        languages=languages,
        allow_unpreferred_fallback=allow_unpreferred_fallback,
    )


def synthesize_say_16k(text: str, voice: str) -> np.ndarray:
    """Synthesizes ``text`` with macOS ``say`` into mono 16 kHz float32 samples, keeping no file."""
    with tempfile.TemporaryDirectory() as tmp:
        return synthesize_say(text, Path(tmp) / "clip.wav", voice)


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


def prompts_fingerprint() -> str:
    """Hash of every text the suite synthesizes: a cached manifest built from other prompts is stale."""
    payload = [LANGUAGE_PROMPTS, CODESWITCH_PROMPTS, JARGON_PROMPTS, CLEAN_CONTROL_PROMPTS, SILENCE_DURATION_S]
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]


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
        if cached.get("voices") == voices and cached.get("prompts_fingerprint") == prompts_fingerprint() and clips_ok:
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
            write_wav_f32(wav_p, samples)
            clips.append(
                {
                    "id": f"lang_{lang}_{idx:02d}",
                    "suite": "multilingual",
                    "category": f"lang_{lang}",
                    "lang": lang,
                    "language": lang,
                    "voice": voice,
                    "speaker_id": voice,
                    "cluster_id": f"{lang}:{voice}",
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
            write_wav_f32(wav_p, combined)
            clips.append(
                {
                    "id": f"codeswitch_de_en_{idx:02d}",
                    "suite": "multilingual",
                    "category": "codeswitch_de_en",
                    "lang": "de+en",
                    "language": "de",  # the matrix language: German rules keep "um" and the umlauts
                    "voice": f"{de_voice}+{en_voice}",
                    "speaker_id": f"{de_voice}+{en_voice}",
                    "cluster_id": f"de+en:{de_voice}+{en_voice}",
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
            write_wav_f32(wav_p, samples)
            clips.append(
                {
                    "id": f"jargon_{idx:02d}",
                    "suite": "jargon_eval",
                    "category": "domain_jargon",
                    "lang": "en",
                    "language": "en",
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
            write_wav_f32(wav_p, samples)
            clips.append(
                {
                    "id": f"clean_{idx:02d}",
                    "suite": "jargon_eval",
                    "category": "clean_control",
                    "lang": "en",
                    "language": "en",
                    "voice": en_voice,
                    "wav": str(wav_p),
                    "text": text,
                    "ref": text,
                    "duration_s": round(len(samples) / RATE, 3),
                }
            )

    silence_samples = np.zeros(int(round(SILENCE_DURATION_S * RATE)), dtype=np.float32)
    silence_wav = (clips_dir / "silence_2s.wav").resolve()
    write_wav_f32(silence_wav, silence_samples)
    clips.append(
        {
            "id": "silence_2s",
            "suite": "jargon_eval",
            "category": "silence_control",
            "lang": "none",
            "language": "en",
            "voice": "none",
            "wav": str(silence_wav),
            "text": "",
            "ref": "",
            "duration_s": SILENCE_DURATION_S,
        }
    )

    manifest = {
        "sample_rate": RATE,
        "prompts_fingerprint": prompts_fingerprint(),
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
    """Runs ``eval-stream`` for ``items`` and returns mode-keyed scored rows, each scored in its ``language``."""
    by_mode = invoke_eval_stream(
        binary, model, backend, precision, modes, [it["wav"] for it in items], vocab_path=vocab_path
    )
    return {
        mode: [
            asr_metrics.score_row(item, row, mid_break_categories=(), language=item["language"])
            for item, row in zip(items, by_mode[mode], strict=True)
        ]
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


def language_wer_report(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """The three WERs of one language's scored rows with the uncertainty of its small denominator.

    ``wilson_95_ci`` is the Wilson interval of the normalized WER read as a proportion of reference words (errors
    capped at the word count: insertions can push a WER, but not a proportion, past 100 %). With
    ``one_word_quantum_pct`` it says how far two runs must differ on this set before the difference means anything.
    """
    ref_words = sum(r["norm_ref_words"] for r in rows)
    errors = sum(r["norm_sub"] + r["norm_del"] + r["norm_ins"] for r in rows)
    open_ref = sum(r["open_asr_ref_words"] for r in rows)
    open_err = sum(r["open_asr_sub"] + r["open_asr_del"] + r["open_asr_ins"] for r in rows)
    interval = asr_metrics.wilson_interval_pct(min(errors, ref_words), ref_words)
    quantum = asr_metrics.min_detectable_wer_delta_pct(ref_words)
    return {
        "wer_pct": _wer_pct_from_rows(rows, normalized=False),
        "norm_wer_pct": _wer_pct_from_rows(rows, normalized=True),
        "open_asr_wer_pct": round(100.0 * open_err / open_ref, 2) if open_ref else None,
        "ref_words": ref_words,
        "one_word_quantum_pct": None if quantum is None else round(quantum["one_word_quantum_pct"], 2),
        "wilson_95_ci": None if interval is None else [round(interval[0], 2), round(interval[1], 2)],
    }


def evaluate_multilingual(
    manifest: dict[str, Any],
    *,
    binary: str | Path,
    model: str | Path,
    backend: str = "cohere-coreml",
    precision: str = "q4",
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
                lang_results[lang] = {**meta, **language_wer_report([])}
                continue
            cat = "codeswitch_de_en" if lang == "de_en_codeswitch" else f"lang_{lang}"
            rows = [r for r in m_rows if r["category"] == cat]
            entry: dict[str, Any] = {
                "voice": meta["voice"],
                "status": "evaluated",
                "clips": len(rows),
                **language_wer_report(rows),
            }
            if lang in RETENTION_TOKENS:
                entry[RETENTION_KEYS[lang]] = compute_token_retention(
                    [r["ref"] for r in rows],
                    [r["hyp"] for r in rows],
                    target_tokens=RETENTION_TOKENS[lang],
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

        # A boost that only re-cases a word ("the Apostle") or swaps it for a homophone inserts no jargon term and
        # may not move the normalized WER; any difference from the transcript without the vocabulary shows it.
        clean_changed = sum(1 for b, v in zip(b_clean, v_clean, strict=True) if b["hyp"] != v["hyp"])

        jargon_recall_before = compute_jargon_recall([r["ref"] for r in b_jargon], [r["hyp"] for r in b_jargon])
        jargon_recall_after = compute_jargon_recall([r["ref"] for r in v_jargon], [r["hyp"] for r in v_jargon])

        per_mode_report[m] = {
            "languages": lang_results,
            "items": m_rows,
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
                    "clean_transcripts_changed": clean_changed,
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
    parser.add_argument(
        "--model",
        default=None,
        help="Model directory (default: cohere).",
    )
    parser.add_argument(
        "--backend",
        default="cohere-coreml",
        choices=("cohere-coreml", "cohere-cpu"),
        help="ASR backend passed to eval-stream (default: cohere-coreml).",
    )
    parser.add_argument("--precision", default="q4", choices=("q4",), help="Quantization precision (unified q4).")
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
                for key in RETENTION_KEYS.values():
                    if key in st:
                        tokens = "/".join(st[key]["per_token"])
                        extra += f" {tokens}_ret={st[key]['retained']}/{st[key]['expected']}"
                print(
                    f"    {lang} ({st['voice']}): WER={st['wer_pct']} NormWER={st['norm_wer_pct']} "
                    f"OpenASR={st['open_asr_wer_pct']} CI95={st['wilson_95_ci']} "
                    f"1word={st['one_word_quantum_pct']}% of {st['ref_words']}w{extra}"
                )
        jc = data["jargon_comparison"]
        b, v = jc["baseline"], jc["with_vocab"]
        print(
            f"  [{mode}] Jargon baseline -> vocab: "
            f"WER {b['wer_pct']} -> {v['wer_pct']} | "
            f"NormWER {b['norm_wer_pct']} -> {v['norm_wer_pct']} | "
            f"JargonRecall {b['jargon_recall']['recall_pct']}% -> {v['jargon_recall']['recall_pct']}% | "
            f"CleanChanged {v['clean_transcripts_changed']} | "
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
        resolved_model = (
            args.model
            if args.model
            else str(default_model_dir("cohere"))
        )
        payload = evaluate_multilingual(
            manifest,
            binary=binary,
            model=resolved_model,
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
    "RETENTION_KEYS",
    "RETENTION_TOKENS",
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
    "language_wer_report",
    "parse_say_voice_table",
    "probe_say_voices",
    "prompts_fingerprint",
    "run_eval_stream",
    "run_multilingual",
    "select_voices_by_language",
    "synthesize_say_16k",
]
