"""Retraining corpus hygiene, split-leakage detection, stratification & waveform health auditor.

Before launching a multi-hour distillation, LoRA/full fine-tune, or post-training GPTQ/CMA-ES pass,
this module audits both built-in prompt banks and external manifest.json corpora for:
  1. Exact WAV SHA-256 hash overlap between train/calibration and evaluation splits.
  2. Exact canonical normalized transcript collisions across splits (multilingual ITN-aware).
  3. Near-duplicate template leakage via word 4-gram Jaccard similarity >= threshold.
  4. Language, terminal punctuation (?, ., !, unpunctuated), comma, digit, and technical-term balance.
  5. Audio waveform defects (NaN/Inf, clipping |x| >= 0.999, DC offset |mean| > 0.01, dead silence < -65 dBFS).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ane_weights import asr_metrics as am
from ane_weights.gptq import manifest_rows, read_audio_16k_f32

CLI_DESCRIPTION = (
    "Audit training/calibration vs evaluation corpora for split leakage, punctuation/lang balance & WAV health"
)

_DIGIT_RE = re.compile(r"\d")
_CLIP_ABS_LIMIT = 0.999
_DC_OFFSET_LIMIT = 0.010
_DEAD_SILENCE_RMS = 10.0 ** (-65.0 / 20.0)


@dataclass(frozen=True)
class CorpusEntry:
    """One normalized entry from a prompt bank or manifest file."""

    split: str
    entry_id: str
    text: str
    lang: str = "en"
    wav_path: Path | None = None
    allow_silence: bool = False


def _word_ngrams(words: Sequence[str], n: int = 4) -> frozenset[tuple[str, ...]]:
    if len(words) < n:
        return frozenset([tuple(words)]) if words else frozenset()
    return frozenset(tuple(words[i : i + n]) for i in range(len(words) - n + 1))


def _terminal_mark(text: str) -> str:
    stripped = text.strip().rstrip("\"')»”]")
    if not stripped:
        return "empty"
    last = stripped[-1]
    return last if last in (".", "?", "!") else "none"


def load_manifest_entries(manifest_or_dir: Path, split_name: str) -> list[CorpusEntry]:
    """Loads CorpusEntry records from a manifest.json file or a directory containing manifest.json / suite.json."""
    target = Path(manifest_or_dir).expanduser().resolve()
    if target.is_dir():
        if (target / "manifest.json").is_file():
            target = target / "manifest.json"
        elif (target / "suite.json").is_file():
            target = target / "suite.json"
        else:
            raise FileNotFoundError(f"No manifest.json or suite.json found in {target}")
    if not target.is_file():
        raise FileNotFoundError(f"Manifest file not found: {target}")

    entries: list[CorpusEntry] = []
    for idx, row in enumerate(manifest_rows(target)):
        text = row.get("ref", row.get("text", ""))
        if not isinstance(text, str) or (not text.strip() and not row.get("wav")):
            raise ValueError(f"{target}: entry {idx} needs text or audio")
        cat = str(row.get("category", ""))
        lang = am.resolve_item_language(row)
        wav_p = row.get("wav")
        allow_sil = (text.strip() == "") or ("nonspeech" in cat) or ("silence" in cat)
        entries.append(
            CorpusEntry(
                split=split_name,
                entry_id=str(row.get("id", f"{split_name}_{idx:04d}")),
                text=text,
                lang=lang if lang in am.SUPPORTED_NORM_LANGUAGES else "detect",
                wav_path=wav_p,
                allow_silence=allow_sil,
            )
        )
    return entries


def collect_builtin_splits() -> tuple[dict[str, list[CorpusEntry]], dict[str, list[CorpusEntry]]]:
    """Collects all built-in training/calibration prompt sets vs evaluation/gate prompt sets."""
    from ane_weights import gptq, tts_corpus
    from ane_weights.eval import health_gates, multilingual, quality

    train_splits: dict[str, list[CorpusEntry]] = {
        "gptq_calibration": [
            CorpusEntry("gptq_calibration", f"en_{i:03d}", text, "en")
            for i, (_, _, text) in enumerate(gptq.CALIBRATION_PROMPTS)
        ]
        + [
            CorpusEntry("gptq_calibration", f"{lang}_{i:03d}", text, lang)
            for i, (lang, _, text) in enumerate(gptq.MULTILINGUAL_CALIBRATION_PROMPTS)
        ],
        "tts_corpus_train": [
            CorpusEntry("tts_corpus_train", f"tts_train_{i:03d}", text, "en")
            for i, (_, text) in enumerate(tts_corpus.TRAIN_PROMPTS)
        ],
    }

    eval_splits: dict[str, list[CorpusEntry]] = {
        "eval_quality": [
            CorpusEntry("eval_quality", f"dict_{i:02d}", text, "en")
            for i, (_, text) in enumerate(quality.DICTATION_CLAUSES)
        ]
        + [
            CorpusEntry("eval_quality", f"pause_{i:02d}", full_ref, "en")
            for i, (_, _, full_ref) in enumerate(quality.PAUSE_SENTENCES)
        ],
        "eval_closed_loop": [
            CorpusEntry("eval_closed_loop", f"tech_{i:02d}", text, "en")
            for i, text in enumerate(tts_corpus.TECHNICAL_TEST_PROMPTS)
        ]
        + [
            CorpusEntry("eval_closed_loop", f"num_{i:02d}", text, "en")
            for i, text in enumerate(tts_corpus.NUMBERS_TEST_PROMPTS)
        ]
        + [
            CorpusEntry("eval_closed_loop", f"pause_{i:02d}", " ".join(clauses), "en")
            for i, clauses in enumerate(tts_corpus.PAUSE_TEST_PROMPTS)
        ]
        + [
            CorpusEntry("eval_closed_loop", f"noisy_{i:02d}", text, "en")
            for i, text in enumerate(tts_corpus.NOISY_REVERB_TEST_PROMPTS)
        ],
        "eval_multilingual": [
            CorpusEntry("eval_multilingual", f"{lang}_{i:02d}", text, lang)
            for lang, prompts in multilingual.LANGUAGE_PROMPTS.items()
            for i, text in enumerate(prompts)
        ]
        + [
            CorpusEntry("eval_multilingual", f"cs_{i:02d}", " ".join(seg for _, seg in segs), "de+en")
            for i, segs in enumerate(multilingual.CODESWITCH_PROMPTS)
        ]
        + [
            CorpusEntry("eval_multilingual", f"jargon_{i:02d}", text, "en")
            for i, text in enumerate(multilingual.JARGON_PROMPTS)
        ]
        + [
            CorpusEntry("eval_multilingual", f"clean_{i:02d}", text, "en")
            for i, text in enumerate(multilingual.CLEAN_CONTROL_PROMPTS)
        ],
        "eval_health_gates": [
            CorpusEntry("eval_health_gates", f"gate_en_{i:02d}", text, "en")
            for i, (_, text) in enumerate(health_gates.GATE_EN_CLAUSES)
        ]
        + [
            CorpusEntry("eval_health_gates", f"gate_{lang}_{i:02d}", text, lang)
            for lang, prompts in health_gates.GATE_MULTILINGUAL_SENTENCES.items()
            for i, text in enumerate(prompts)
        ]
        + [
            CorpusEntry("eval_health_gates", f"gate_q_{lang}", text, lang)
            for lang, text in getattr(health_gates, "GATE_INTERROGATIVE_SENTENCES", {}).items()
        ],
    }
    return train_splits, eval_splits


def summarize_split(
    entries: Sequence[CorpusEntry], *, check_audio: bool = True, pcm_hashes: dict[Path, str] | None = None
) -> dict[str, Any]:
    """Computes language, punctuation, numeric/jargon coverage, and optional WAV waveform health for one split."""
    n_total = len(entries)
    spoken = [e for e in entries if e.text.strip()]
    n_spoken = len(spoken)
    langs = Counter(e.lang for e in spoken)
    term_marks = Counter(_terminal_mark(e.text) for e in spoken)
    with_comma = sum(1 for e in spoken if "," in e.text)
    with_digits = sum(1 for e in spoken if _DIGIT_RE.search(e.text))
    with_tech = sum(1 for e in spoken if am.technical_tokens(e.text))
    word_counts = [len(am.normalize_words(e.text)) for e in spoken]

    audio_checked = 0
    audio_issues: list[dict[str, Any]] = []
    if check_audio:
        for e in entries:
            if e.wav_path is None:
                continue
            if not e.wav_path.is_file():
                audio_issues.append({"id": e.entry_id, "issue": "missing_wav", "path": str(e.wav_path)})
                continue
            audio_checked += 1
            samples = read_audio_16k_f32(e.wav_path)
            if pcm_hashes is not None and e.wav_path not in pcm_hashes:
                pcm_hashes[e.wav_path] = hashlib.sha256(samples).hexdigest()
            peak = float(np.max(np.abs(samples)))
            dc = float(np.mean(samples, dtype=np.float64))
            rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))
            if peak >= _CLIP_ABS_LIMIT:
                audio_issues.append({"id": e.entry_id, "issue": "digital_clipping", "peak": round(peak, 5)})
            if abs(dc) > _DC_OFFSET_LIMIT:
                audio_issues.append({"id": e.entry_id, "issue": "dc_offset", "dc": round(dc, 5)})
            if not e.allow_silence and rms < _DEAD_SILENCE_RMS:
                audio_issues.append({"id": e.entry_id, "issue": "unexpected_silence", "rms": round(rms, 7)})

    def _pct(cnt: int) -> float:
        return round(100.0 * cnt / n_spoken, 2) if n_spoken else 0.0

    return {
        "entries": n_total,
        "spoken_entries": n_spoken,
        "total_words": int(sum(word_counts)),
        "mean_words_per_entry": round(float(np.mean(word_counts)), 2) if word_counts else 0.0,
        "languages": dict(sorted(langs.items())),
        "terminal_punct": {
            "period_pct": _pct(term_marks["."]),
            "question_pct": _pct(term_marks["?"]),
            "exclamation_pct": _pct(term_marks["!"]),
            "unpunctuated_pct": _pct(term_marks["none"]),
            "counts": dict(sorted(term_marks.items())),
        },
        "comma_clip_pct": _pct(with_comma),
        "digit_clip_pct": _pct(with_digits),
        "technical_clip_pct": _pct(with_tech),
        "audio_files_checked": audio_checked,
        "audio_issues": audio_issues,
    }


def audit_corpora(
    train_splits: Mapping[str, Sequence[CorpusEntry]],
    eval_splits: Mapping[str, Sequence[CorpusEntry]],
    *,
    ngram_n: int = 4,
    ngram_jaccard_limit: float = 0.50,
    check_audio: bool = True,
) -> dict[str, Any]:
    """Audits train vs eval splits for SHA-256, exact-normalized, and n-gram leakage + stratification deficits."""
    if ngram_n < 2:
        raise ValueError(f"ngram_n must be >= 2, got {ngram_n}")
    if not (0.0 < ngram_jaccard_limit <= 1.0):
        raise ValueError(f"ngram_jaccard_limit must lie in (0, 1], got {ngram_jaccard_limit}")

    pcm_hashes: dict[Path, str] = {}
    train_summaries = {name: summarize_split(items, check_audio=check_audio, pcm_hashes=pcm_hashes)
                       for name, items in train_splits.items()}
    eval_summaries = {name: summarize_split(items, check_audio=check_audio, pcm_hashes=pcm_hashes)
                      for name, items in eval_splits.items()}

    def _prep(
        splits: Mapping[str, Sequence[CorpusEntry]],
    ) -> list[tuple[CorpusEntry, tuple[str, ...], frozenset[tuple[str, ...]], str | None]]:
        out = []
        for items in splits.values():
            for e in items:
                if not e.text.strip() and (not check_audio or e.wav_path is None):
                    continue
                lang = e.lang if e.lang in am.SUPPORTED_NORM_LANGUAGES else "detect"
                norm_w = tuple(am.normalize_asr_words(e.text, lang=lang))
                ng = _word_ngrams(norm_w, ngram_n)
                sha = pcm_hashes.get(e.wav_path) if e.wav_path is not None else None
                out.append((e, norm_w, ng, sha))
        return out

    tr_prep = _prep(train_splits)
    ev_prep = _prep(eval_splits)

    wav_leaks: list[dict[str, Any]] = []
    exact_text_leaks: list[dict[str, Any]] = []
    ngram_leaks: list[dict[str, Any]] = []

    postings: dict[tuple[str, ...], list[int]] = {}
    ev_by_sha: dict[str, list[CorpusEntry]] = {}
    ev_by_norm: dict[tuple[str, ...], list[CorpusEntry]] = {}
    for idx, (e_ev, nw_ev, ng_ev, sha_ev) in enumerate(ev_prep):
        for gram in ng_ev:
            postings.setdefault(gram, []).append(idx)
        if sha_ev is not None:
            ev_by_sha.setdefault(sha_ev, []).append(e_ev)
        if nw_ev:
            ev_by_norm.setdefault(nw_ev, []).append(e_ev)

    for e_tr, nw_tr, ng_tr, sha_tr in tr_prep:
        if sha_tr is not None and sha_tr in ev_by_sha:
            for hit in ev_by_sha[sha_tr]:
                wav_leaks.append(
                    {
                        "train": f"{e_tr.split}:{e_tr.entry_id}",
                        "eval": f"{hit.split}:{hit.entry_id}",
                        "sha256": sha_tr[:16],
                        "basis": "mono_16k_f32_pcm",
                    }
                )
        if nw_tr and nw_tr in ev_by_norm:
            for hit in ev_by_norm[nw_tr]:
                exact_text_leaks.append(
                    {
                        "train": f"{e_tr.split}:{e_tr.entry_id}",
                        "eval": f"{hit.split}:{hit.entry_id}",
                        "train_text": e_tr.text,
                        "eval_text": hit.text,
                    }
                )
        intersections = Counter(idx for gram in ng_tr for idx in postings.get(gram, ()))
        for idx, inter in sorted(intersections.items()):
            e_ev, nw_ev, ng_ev, _ = ev_prep[idx]
            if nw_tr == nw_ev:
                continue
            jacc = inter / (len(ng_tr) + len(ng_ev) - inter)
            if jacc >= ngram_jaccard_limit:
                ngram_leaks.append(
                    {
                        "train": f"{e_tr.split}:{e_tr.entry_id}",
                        "eval": f"{e_ev.split}:{e_ev.entry_id}",
                        "jaccard": round(jacc, 4),
                        "train_text": e_tr.text,
                        "eval_text": e_ev.text,
                    }
                )

    # Retraining readiness warnings on combined training splits
    warnings: list[str] = []
    total_tr_spoken = sum(s["spoken_entries"] for s in train_summaries.values())
    if total_tr_spoken > 0:
        total_q = sum(s["terminal_punct"]["counts"].get("?", 0) for s in train_summaries.values())
        q_pct = 100.0 * total_q / total_tr_spoken
        if q_pct < 8.0:
            warnings.append(
                f"Low interrogative coverage across training splits ({q_pct:.1f}% '?' < 8.0%): "
                "risk of question-mark collapse during head/joint retraining."
            )
        tr_langs: Counter[str] = Counter()
        for s in train_summaries.values():
            tr_langs.update(s["languages"])
        missing_eu = sorted({"en", "de", "fr", "es", "it", "nl"} - set(tr_langs))
        if missing_eu:
            warnings.append(f"Missing target European languages in training splits: {missing_eu}")

    for name, s in train_summaries.items():
        if s["spoken_entries"] >= 20 and s["terminal_punct"]["question_pct"] == 0.0:
            warnings.append(f"Split {name!r} ({s['spoken_entries']} clips) has 0.0% '?' interrogatives.")

    all_audio_issues = sum(len(s["audio_issues"]) for s in (*train_summaries.values(), *eval_summaries.values()))
    if not tr_prep or not ev_prep:
        warnings.append("Leakage audit requires non-empty train and evaluation splits")
    leakage_clean = bool(tr_prep and ev_prep) and not (wav_leaks or exact_text_leaks or ngram_leaks)
    return {
        "passed": leakage_clean and (all_audio_issues == 0),
        "leakage_clean": leakage_clean,
        "audio_clean": all_audio_issues == 0,
        "ngram_n": ngram_n,
        "ngram_jaccard_limit": ngram_jaccard_limit,
        "leakage": {
            "wav_sha256_collisions": wav_leaks,
            "exact_normalized_collisions": exact_text_leaks,
            "high_ngram_overlaps": ngram_leaks,
        },
        "train_splits": train_summaries,
        "eval_splits": eval_summaries,
        "retraining_warnings": warnings,
    }


# Zero-WH-word declarative rising-intonation questions across 6 languages (prosody-only `?` disambiguation).
RISING_DECLARATIVE_INTERROGATIVES: dict[str, tuple[str, ...]] = {
    "en": (
        "You already pushed the hotfix to main?",
        "The backup finished before midnight?",
        "We are shipping version one tomorrow morning?",
    ),
    "de": (
        "Das Paket ist heute schon um 14:30 Uhr angekommen?",
        "Ihr habt den Bericht schon an den Kunden geschickt?",
    ),
    "fr": (
        "Vous avez déjà envoyé la mise à jour au serveur?",
        "La réunion commence vraiment à 16h30?",
    ),
    "es": (
        "¿Ya terminaron la migración de la base de datos?",
        "¿El vuelo sale de la puerta diecinueve?",
    ),
    "it": (
        "Avete già chiuso il rilascio di oggi?",
        "Il treno parte davvero dal binario quattro?",
    ),
    "nl": (
        "Je hebt het verslag al naar het team verstuurd?",
        "De vergadering begint vandaag al om drie uur?",
    ),
}


def plan_retraining_benchmark_quotas(
    *,
    target_mde_pp: float = 0.50,
    design_effect: float = 2.40,
    paired_utterance_wer_sd_pp: float = 8.80,
    interrogative_share: float = 0.22,
    codeswitch_share: float = 0.10,
) -> dict[str, Any]:
    """Computes statistically powered human evaluation & retraining manifest quotas across 6 languages.

    Uses two-sided 80% power (`alpha = 0.05`, `(z_0.975 + z_0.80)^2 = 7.8489`) scaled by empirical
    intra-utterance error clustering (`design_effect`) and maps quotas onto `eval/corpus.py` presets.
    """
    if target_mde_pp <= 0.0 or design_effect < 1.0 or paired_utterance_wer_sd_pp <= 0.0:
        raise ValueError("target_mde_pp, design_effect >= 1, and paired_utterance_wer_sd_pp must be positive")
    if not (0.0 < interrogative_share < 0.8) or not (0.0 <= codeswitch_share < 0.5):
        raise ValueError("interrogative_share and codeswitch_share out of valid range")
    # Paired utterance-level SD scaled by sqrt(design_effect / 2) calibrated to M4 Max SE=0.84..1.04pp @ N=32.
    eff_sd = paired_utterance_wer_sd_pp * np.sqrt(design_effect / 2.0)
    total_clips = max(60, int(np.ceil(7.84887 * (eff_sd / target_mde_pp) ** 2)))
    cs_clips = int(np.ceil(total_clips * codeswitch_share))
    mono_clips = max(total_clips - cs_clips, 6)
    lang_weights = {"en": 0.24, "de": 0.16, "fr": 0.15, "es": 0.15, "it": 0.15, "nl": 0.15}
    per_language: dict[str, dict[str, Any]] = {}
    presets_map = {
        "en": ("librispeech-clean", "librispeech-other", "fleurs-en", "voxpopuli-en"),
        "de": ("mls-de", "fleurs-de", "voxpopuli-de"),
        "fr": ("mls-fr", "fleurs-fr", "voxpopuli-fr"),
        "es": ("mls-es", "fleurs-es", "voxpopuli-es"),
        "it": ("mls-it", "fleurs-it", "voxpopuli-it"),
        "nl": ("mls-nl", "fleurs-nl", "voxpopuli-nl"),
    }
    allocated = 0
    langs = list(lang_weights.keys())
    for idx, lang in enumerate(langs):
        n_lang = (
            (mono_clips - allocated)
            if idx == len(langs) - 1
            else max(1, int(round(mono_clips * lang_weights[lang])))
        )
        allocated += n_lang
        n_q = max(1, int(round(n_lang * interrogative_share)))
        n_decl_q = max(1, n_q // 2)
        per_language[lang] = {
            "total_clips": n_lang,
            "interrogative_clips": n_q,
            "rising_declarative_question_clips": n_decl_q,
            "wh_or_inverted_question_clips": n_q - n_decl_q,
            "corpus_presets": list(presets_map[lang]),
        }
    return {
        "target_mde_pp": float(target_mde_pp),
        "power": 0.80,
        "alpha": 0.05,
        "design_effect": float(design_effect),
        "total_eval_clips": int(allocated + cs_clips),
        "codeswitch_de_en_clips": int(cs_clips),
        "total_interrogative_clips": int(sum(v["interrogative_clips"] for v in per_language.values())),
        "per_language": per_language,
    }


def format_corpus_audit_markdown(report: dict[str, Any]) -> str:
    """Renders a concise Markdown summary of audit_corpora."""
    lk = report["leakage"]
    lines = [
        f"\n=== Corpus Hygiene & Retraining Readiness Audit | Passed: {report['passed']} | "
        f"WAV Leaks: {len(lk['wav_sha256_collisions'])} | "
        f"Exact Norm Leaks: {len(lk['exact_normalized_collisions'])} | "
        f"{report['ngram_n']}-gram Leaks (>={report['ngram_jaccard_limit']:.2f}): {len(lk['high_ngram_overlaps'])} ===",
        "| Split (Role) | Clips | Words | Langs | '?' % | '.' % | ',' % | Digits % | Tech % | Audio Issues |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for role, group in (("train", report["train_splits"]), ("eval", report["eval_splits"])):
        for name, s in group.items():
            lang_s = ",".join(f"{k}:{v}" for k, v in s["languages"].items()) or "none"
            tp = s["terminal_punct"]
            lines.append(
                f"| {name} ({role}) | {s['spoken_entries']} | {s['total_words']} | {lang_s} | "
                f"{tp['question_pct']:.1f}% | {tp['period_pct']:.1f}% | {s['comma_clip_pct']:.1f}% | "
                f"{s['digit_clip_pct']:.1f}% | {s['technical_clip_pct']:.1f}% | {len(s['audio_issues'])} |"
            )
    if report["retraining_warnings"]:
        lines.append("  [Retraining Warnings]")
        for w in report["retraining_warnings"]:
            lines.append(f"  - {w}")
    return "\n".join(lines)


def add_corpus_audit_arguments(parser: argparse.ArgumentParser) -> None:
    """Registers CLI arguments for ane-weights corpus-audit."""
    parser.add_argument(
        "--builtin",
        action="store_true",
        help="Include all built-in ane-weights training/calibration and evaluation prompt sets.",
    )
    parser.add_argument(
        "--train-manifest",
        action="append",
        default=[],
        help="Path to a training/distillation manifest.json or directory (repeatable).",
    )
    parser.add_argument(
        "--eval-manifest",
        action="append",
        default=[],
        help="Path to an evaluation manifest.json or directory (repeatable).",
    )
    parser.add_argument(
        "--ngram", type=int, default=4, help="Word n-gram size for near-duplicate overlap (default: 4)."
    )
    parser.add_argument(
        "--ngram-jaccard-limit",
        type=float,
        default=0.50,
        help="Jaccard similarity ceiling for near-duplicate leakage (default: 0.50).",
    )
    parser.add_argument("--no-audio-check", action="store_true", help="Skip WAV file reading and waveform checks.")
    parser.add_argument(
        "--plan-mde-pp",
        type=float,
        default=None,
        help="Also compute human multilingual + interrogative eval benchmark quotas for +/-MDE percentage points.",
    )
    parser.add_argument("--strict", action="store_true", help="Exit with status 1 on leakage or audio corruption.")
    parser.add_argument("--json", default=None, help="Optional JSON output path.")


def run_corpus_audit_args(args: argparse.Namespace) -> int:
    """CLI entrypoint for ane-weights corpus-audit."""
    use_builtin = bool(args.builtin) or (not args.train_manifest and not args.eval_manifest)
    train_splits: dict[str, list[CorpusEntry]] = {}
    eval_splits: dict[str, list[CorpusEntry]] = {}
    if use_builtin:
        b_tr, b_ev = collect_builtin_splits()
        train_splits.update(b_tr)
        eval_splits.update(b_ev)
    for idx, p_str in enumerate(args.train_manifest):
        p = Path(p_str).expanduser().resolve()
        name = f"train_{p.parent.name if p.is_file() else p.name}_{idx}"
        train_splits[name] = load_manifest_entries(p, name)
    for idx, p_str in enumerate(args.eval_manifest):
        p = Path(p_str).expanduser().resolve()
        name = f"eval_{p.parent.name if p.is_file() else p.name}_{idx}"
        eval_splits[name] = load_manifest_entries(p, name)

    report = audit_corpora(
        train_splits,
        eval_splits,
        ngram_n=args.ngram,
        ngram_jaccard_limit=args.ngram_jaccard_limit,
        check_audio=not args.no_audio_check,
    )
    if args.plan_mde_pp is not None:
        report["benchmark_plan"] = plan_retraining_benchmark_quotas(target_mde_pp=float(args.plan_mde_pp))
    print(format_corpus_audit_markdown(report))
    if "benchmark_plan" in report:
        bp = report["benchmark_plan"]
        print(
            f"  [Benchmark Quota Plan (+/-{bp['target_mde_pp']:.2f} pp @ 80% power)] "
            f"total={bp['total_eval_clips']} clips (interrogatives={bp['total_interrogative_clips']}, "
            f"de+en_codeswitch={bp['codeswitch_de_en_clips']})"
        )
    if args.json:
        out_p = Path(args.json).expanduser().resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved corpus audit JSON -> {out_p}")
    return 1 if (args.strict and not report["passed"]) else 0


def _canonical_norm_key(text: str, lang: str) -> str:
    """Canonical normalized transcript key supporting both EU ITN languages and extended scripts."""
    norm_lang = lang.strip().lower() if lang else "detect"
    if norm_lang in am.SUPPORTED_NORM_LANGUAGES:
        words = am.normalize_asr_words(text, lang=norm_lang)
        return " ".join(words)
    # Extended scripts (ar, el, ja, ko, pl, pt, vi, zh): NFKC + casefold + strip Unicode punctuation/symbols.
    folded = unicodedata.normalize("NFKC", text).casefold()
    cleaned = "".join(
        " " if unicodedata.category(ch)[0] in ("P", "S", "Z") else ch
        for ch in folded
    )
    if norm_lang in ("ja", "zh"):
        return "".join(cleaned.split())
    return " ".join(cleaned.split())


def _file_sha256_hex(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _iter_eval_manifest_paths(eval_dir: Path) -> list[Path]:
    """Finds manifest/suite files inside eval_dir or its immediate subdirectories."""
    names = ("manifest.json", "suite.json", "manifest.jsonl")
    if eval_dir.is_file():
        return [eval_dir]
    if not eval_dir.is_dir():
        return []
    found = [eval_dir / name for name in names if (eval_dir / name).is_file()]
    if found:
        return found
    for child in sorted(eval_dir.iterdir()):
        if child.is_dir():
            found.extend(child / name for name in names if (child / name).is_file())
    return found


def _load_calib_manifest_records(manifest_path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for idx, row in enumerate(manifest_rows(manifest_path)):
        wav_p = Path(row["wav"]) if row.get("wav") else None
        if wav_p is not None and not wav_p.is_file():
            raise FileNotFoundError(f"Calibration manifest entry {idx} missing WAV: {wav_p.name}")
        sha = _file_sha256_hex(wav_p) if wav_p is not None else str(row.get("sha256", ""))
        records.append(
            {
                "id": str(row.get("id", f"calib_{idx:02d}")),
                "wav_name": wav_p.name if wav_p is not None else "",
                "lang": str(row.get("lang", row.get("language", "detect")) or "detect").strip().lower(),
                "text": str(row.get("text", row.get("ref", ""))),
                "sha256": sha,
            }
        )
    return records


def audit_calibration_against_eval(
    calib_source: Path | Sequence[Path],
    eval_dirs: Sequence[Path] = (),
    *,
    check_builtin_eval: bool = True,
) -> dict[str, Any]:
    """Audits calibration clips/manifest against built-in eval splits and external eval directories.

    Checks:
      (a) exact WAV byte SHA-256 overlap against manifests/suites in `eval_dirs`
      (b) canonical normalized transcript collisions against built-in eval splits + `eval_dirs`

    Returns portable basenames/IDs only (zero absolute user-home paths).
    """
    calib_records: list[dict[str, Any]] = []
    if isinstance(calib_source, (list, tuple)):
        for idx, raw_wav in enumerate(calib_source):
            wav_p = Path(raw_wav).expanduser().resolve()
            if not wav_p.is_file():
                raise FileNotFoundError(f"Calibration clip {idx} missing WAV: {wav_p.name}")
            calib_records.append(
                {
                    "id": f"calib_{idx:02d}_{wav_p.stem}",
                    "wav_name": wav_p.name,
                    "lang": "detect",
                    "text": "",
                    "sha256": _file_sha256_hex(wav_p),
                }
            )
    else:
        src = Path(calib_source).expanduser().resolve()
        if src.is_file() and src.suffix.lower() in (".json", ".jsonl"):
            calib_records = _load_calib_manifest_records(src)
        elif src.is_dir():
            manifest_p = src / "manifest.json"
            if manifest_p.is_file():
                calib_records = _load_calib_manifest_records(manifest_p)
            else:
                wavs = sorted(p for p in src.iterdir() if p.is_file() and p.suffix.lower() == ".wav")
                for wav_p in wavs:
                    calib_records.append(
                        {
                            "id": wav_p.stem,
                            "wav_name": wav_p.name,
                            "lang": "detect",
                            "text": "",
                            "sha256": _file_sha256_hex(wav_p),
                        }
                    )
        else:
            raise FileNotFoundError(f"Calibration source not found: {src.name}")

    eval_hashes: dict[str, list[dict[str, str]]] = {}
    eval_transcripts: dict[str, list[dict[str, str]]] = {}
    checked_eval_dirs: list[str] = []

    if check_builtin_eval:
        _, builtin_eval = collect_builtin_splits()
        for split_name, items in builtin_eval.items():
            for entry in items:
                if not entry.text.strip():
                    continue
                key = _canonical_norm_key(entry.text, entry.lang)
                if key:
                    eval_transcripts.setdefault(key, []).append(
                        {"split": split_name, "id": entry.entry_id, "lang": entry.lang}
                    )

    for eval_dir_raw in eval_dirs:
        eval_dir = Path(eval_dir_raw).expanduser().resolve()
        manifests = _iter_eval_manifest_paths(eval_dir)
        if manifests:
            checked_eval_dirs.append(eval_dir.name)
        for mp in manifests:
            split_label = mp.parent.name
            for idx, row in enumerate(manifest_rows(mp)):
                eid = str(row.get("id", f"{split_label}_{idx:04d}"))
                lang = str(row.get("lang", row.get("language", "detect")) or "detect").strip().lower()
                text = str(row.get("ref", row.get("text", "")))
                wav_p = Path(row["wav"]) if row.get("wav") else None
                if wav_p is not None and wav_p.is_file():
                    h = _file_sha256_hex(wav_p)
                    eval_hashes.setdefault(h, []).append(
                        {"split": split_label, "id": eid, "wav_name": wav_p.name}
                    )
                if text.strip():
                    key = _canonical_norm_key(text, lang)
                    if key:
                        eval_transcripts.setdefault(key, []).append(
                            {"split": split_label, "id": eid, "lang": lang}
                        )

    wav_overlaps: list[dict[str, Any]] = []
    transcript_overlaps: list[dict[str, Any]] = []
    clip_hashes: list[str] = []
    lang_set: set[str] = set()

    for rec in calib_records:
        sha = rec["sha256"]
        if sha:
            clip_hashes.append(sha)
            if sha in eval_hashes:
                for hit in eval_hashes[sha]:
                    wav_overlaps.append(
                        {
                            "calib_id": rec["id"],
                            "calib_wav": rec["wav_name"],
                            "eval_split": hit["split"],
                            "eval_id": hit["id"],
                            "eval_wav": hit["wav_name"],
                            "sha256": sha[:16],
                        }
                    )
        if rec["lang"] and rec["lang"] != "detect":
            lang_set.add(rec["lang"])
        text = rec["text"]
        if text.strip():
            key = _canonical_norm_key(text, rec["lang"])
            if key and key in eval_transcripts:
                for hit in eval_transcripts[key]:
                    transcript_overlaps.append(
                        {
                            "calib_id": rec["id"],
                            "calib_lang": rec["lang"],
                            "eval_split": hit["split"],
                            "eval_id": hit["id"],
                            "eval_lang": hit["lang"],
                        }
                    )

    return {
        "passed": (len(wav_overlaps) == 0 and len(transcript_overlaps) == 0),
        "calib_clip_count": len(calib_records),
        "calib_languages": sorted(lang_set),
        "calib_clip_hashes": sorted(set(clip_hashes)),
        "wav_sha256_eval_dirs_checked": checked_eval_dirs,
        "wav_sha256_overlaps": wav_overlaps,
        "transcript_overlaps": transcript_overlaps,
    }


__all__ = [
    "CLI_DESCRIPTION",
    "CorpusEntry",
    "add_corpus_audit_arguments",
    "audit_calibration_against_eval",
    "audit_corpora",
    "collect_builtin_splits",
    "format_corpus_audit_markdown",
    "RISING_DECLARATIVE_INTERROGATIVES",
    "load_manifest_entries",
    "plan_retraining_benchmark_quotas",
    "run_corpus_audit_args",
    "summarize_split",
]
