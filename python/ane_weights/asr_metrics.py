"""ASR scoring, aggregation, table formatting, and re-export barrel.

Re-exports pure-stdlib text normalization (`asr_text_norm`), optimal Levenshtein alignment (`asr_align`), and
uncertainty statistics (`asr_stats`, isolating `numpy`/`scipy`) so all existing callers import a single surface.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import Any

from ane_weights.asr_align import (  # noqa: F401
    _alignment_rows,
    _alignment_rows_packed,
    aligned_punct_counts,
    char_distance,
    edit_ops,
    hyp_word_hits,
    word_correctness,
)
from ane_weights.asr_stats import (  # noqa: F401
    AUDIO_HASH_FIELDS,
    CLUSTER_FIELDS,
    MDE_REFERENCE_WER,
    WILSON_Z95,
    min_detectable_wer_delta_pct,
    paired_cluster_id,
    paired_wer_bootstrap,
    sign_test_p_value,
    wilson_interval_pct,
)
from ane_weights.asr_text_norm import (  # noqa: F401
    _ENGLISH_LANGUAGES,
    ALL_PUNCT_MARKS,
    SUPPORTED_NORM_LANGUAGES,
    TECHNICAL_TERMS,
    _language_code,
    cardinal_words,
    cardinal_words_lang,
    count_adjacent_duplicates,
    count_leaked_fillers,
    count_mid_breaks,
    detect_norm_language,
    is_english_language,
    is_hesitation_token,
    normalize_asr_words,
    normalize_open_asr_words,
    normalize_words,
    punct_f1_counts,
    punct_marks,
    resolve_item_language,
    spoken_currency_scale,
    tech_recall_counts,
    technical_tokens,
    words_with_terminal_punct,
)

MODES: tuple[str, ...] = ("batch", "live")
CALIBRATION_BINS = 10


def wer_counts(
    ref_text: str,
    hyp_text: str,
    *,
    language: str | None = "en",
    ref_words: Sequence[str] | None = None,
    hyp_words: Sequence[str] | None = None,
    norm_ref_words: Sequence[str] | None = None,
    norm_hyp_words: Sequence[str] | None = None,
) -> dict[str, int]:
    """Word error counts of one utterance under the three normalizers, keyed as `score_row` keys them.

    ``ref_words``, ``hyp_words``, ``sub``, ``del``, ``ins`` on raw words; the same with the prefix ``norm_`` on the
    canonical words of `language` and with ``open_asr_`` on the OpenASR leaderboard words. A function of the two
    texts alone, so two saved reports can be rescored with one normalizer version before they are compared.
    """
    raw_ref = normalize_words(ref_text) if ref_words is None else ref_words
    raw_hyp = normalize_words(hyp_text) if hyp_words is None else hyp_words
    raw_sub, raw_del, raw_ins = edit_ops(raw_ref, raw_hyp)

    norm_ref = normalize_asr_words(ref_text, language=language) if norm_ref_words is None else norm_ref_words
    norm_hyp = normalize_asr_words(hyp_text, language=language) if norm_hyp_words is None else norm_hyp_words
    norm_sub, norm_del, norm_ins = edit_ops(norm_ref, norm_hyp)

    if _language_code(language) in _ENGLISH_LANGUAGES:
        open_ref, open_hyp = norm_ref, norm_hyp
        open_sub, open_del, open_ins = norm_sub, norm_del, norm_ins
    else:
        open_ref = normalize_open_asr_words(ref_text, language=language)
        open_hyp = normalize_open_asr_words(hyp_text, language=language)
        open_sub, open_del, open_ins = edit_ops(open_ref, open_hyp)

    return {
        "ref_words": len(raw_ref),
        "hyp_words": len(raw_hyp),
        "sub": raw_sub,
        "del": raw_del,
        "ins": raw_ins,
        "norm_ref_words": len(norm_ref),
        "norm_hyp_words": len(norm_hyp),
        "norm_sub": norm_sub,
        "norm_del": norm_del,
        "norm_ins": norm_ins,
        "open_asr_ref_words": len(open_ref),
        "open_asr_hyp_words": len(open_hyp),
        "open_asr_sub": open_sub,
        "open_asr_del": open_del,
        "open_asr_ins": open_ins,
    }


def nearest_rank(values: Sequence[float], percent: int) -> float:
    """The smallest value with at least `percent` % of `values` at or below it (1 <= percent <= 100)."""
    if not values or not 1 <= percent <= 100:
        raise ValueError("nearest_rank needs values and a percentage in [1, 100]")
    return sorted(values)[(percent * len(values) + 99) // 100 - 1]


def calibration_bins(confidences: Sequence[float | None], correct: Sequence[bool]) -> list[list[float]]:
    """Per equal-width confidence bin: [words, sum of confidences, correct words]; ``None`` confidences are skipped.

    The bins are the sufficient statistic of the expected calibration error and add up across clips.
    """
    if len(confidences) != len(correct):
        raise ValueError(f"{len(confidences)} confidences for {len(correct)} words")
    bins = [[0, 0.0, 0] for _ in range(CALIBRATION_BINS)]
    for conf, ok in zip(confidences, correct, strict=True):
        if conf is None:
            continue
        if not (math.isfinite(conf) and 0.0 <= conf <= 1.0):
            raise ValueError(f"confidence outside [0, 1]: {conf!r}")
        cell = bins[min(int(conf * CALIBRATION_BINS), CALIBRATION_BINS - 1)]
        cell[0] += 1
        cell[1] += conf
        cell[2] += bool(ok)
    return bins


def expected_calibration_error(bins: Sequence[Sequence[float]]) -> float | None:
    """ECE = sum over bins of (n_bin / n) * |accuracy_bin - mean confidence_bin|; None without any word."""
    total = sum(cell[0] for cell in bins)
    if not total:
        return None
    return sum(abs(cell[2] - cell[1]) for cell in bins) / total


def parse_config(cfg: str) -> tuple[str, str, str]:
    """Splits ``backend:precision:mode``; the mode must be one eval-stream implements."""
    parts = cfg.split(":")
    if len(parts) != 3 or not all(parts) or parts[2] not in MODES:
        raise ValueError(f"config {cfg!r}: expected backend:precision:mode with mode in {MODES}")
    return parts[0], parts[1], parts[2]


def plan_runs(configs: Iterable[tuple[str, str, str]]) -> list[tuple[str, str, tuple[str, ...]]]:
    """Groups (backend, precision, mode) configs into one eval-stream run per model.

    Loading the model dominates a short run, so every mode asked of one (backend, precision) shares a single
    load. Runs come in order of first appearance, their modes in the order of `MODES`.
    """
    modes: dict[tuple[str, str], set[str]] = {}
    for backend, precision, mode in configs:
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}: expected one of {MODES}")
        modes.setdefault((backend, precision), set()).add(mode)
    return [(*model, tuple(m for m in MODES if m in asked)) for model, asked in modes.items()]


def mode_argument(modes: Sequence[str]) -> str:
    """The eval-stream ``--mode`` value for a run of `modes`: the mode itself, or ``both`` for batch and live."""
    if len(modes) == 1 and modes[0] in MODES:
        return modes[0]
    if tuple(modes) == MODES:
        return "both"
    raise ValueError(f"modes {tuple(modes)!r}: expected one of {MODES} or both in that order")


def split_rows_by_mode(rows: Iterable[dict[str, Any]], modes: Sequence[str]) -> dict[str, list[dict[str, Any]]]:
    """Separates the rows of one eval-stream run by their ``mode``, keeping clip order within each mode."""
    by_mode: dict[str, list[dict[str, Any]]] = {mode: [] for mode in modes}
    for row in rows:
        if row.get("mode") not in by_mode:
            raise RuntimeError(f"result row with mode {row.get('mode')!r} in a run of {tuple(modes)}")
        by_mode[row["mode"]].append(row)
    return by_mode


def pair_rows(items: Sequence[dict[str, Any]], rows: Sequence[dict[str, Any]]) -> None:
    """Checks that eval-stream answered every clip, in order.

    Scoring a row against another clip's reference would produce a plausible but meaningless WER.
    """
    if len(rows) != len(items):
        raise RuntimeError(f"expected {len(items)} result rows, got {len(rows)}")
    for item, row in zip(items, rows, strict=True):
        if row["wav"] != item["wav"]:
            raise RuntimeError(f"result row for {row['wav']!r} where {item['wav']!r} was expected")


def _commit_lags(row: dict[str, Any]) -> tuple[list[float] | None, float | None, float | None]:
    """(word lags, mean, 90th percentile) of the commit lag eval-stream reports for a live clip, None when absent.

    Word-level lags (``word_lags_ms``, null for a word without a timestamp) give the statistics themselves; a row
    with only ``mean_commit_lag_ms`` / ``p90_commit_lag_ms`` keeps those.
    """
    if row.get("word_lags_ms") is not None:
        lags = [float(lag) for lag in row["word_lags_ms"] if lag is not None]
        if not all(math.isfinite(lag) for lag in lags):
            raise ValueError("non-finite word lag")
        if not lags:
            return [], None, None
        return lags, round(sum(lags) / len(lags), 1), nearest_rank(lags, 90)
    return None, row.get("mean_commit_lag_ms"), row.get("p90_commit_lag_ms")


def score_row(
    item: dict[str, Any],
    row: dict[str, Any],
    *,
    mid_break_categories: Iterable[str] = ("clause_pauses_breaths",),
    language: str | None = None,
) -> dict[str, Any]:
    """Scores one transcribed clip against its ground-truth item.

    Word and character error counts on raw and canonical ITN text, technical-token recall and punctuation counts
    come from the two texts alone. Three word error counts are kept side by side: raw (``sub`` ...), canonical in
    the clip's language (``norm_*``, diacritics kept outside English) and the HF OpenASR leaderboard form
    (``open_asr_*``, diacritics folded). The language is `language`, else the item's ``language``, else English.
    ``leaked_fillers`` counts hesitations the hypothesis has beyond the reference; the hypothesis is scored as
    written, fillers included. ``valid_frames`` / ``bucket_frames`` (encoder frames of the clip and of the bucket
    it ran in) are passed through when eval-stream reports them. Streaming metadata of the row is optional:
    ``word_confs`` (one confidence or null per whitespace-separated word of the text) yields the calibration bins,
    ``word_lags_ms`` or the per-clip ``mean_commit_lag_ms`` / ``p90_commit_lag_ms`` the commit lag, and ``wall_ms``
    the real-time factor.
    """
    ref_text = item["ref"]
    hyp_text = row["text"]
    lang = resolve_item_language(item, language=language)
    ref_w = normalize_words(ref_text)
    hyp_w = normalize_words(hyp_text)
    norm_ref_w = normalize_asr_words(ref_text, language=lang)
    norm_hyp_w = normalize_asr_words(hyp_text, language=lang)
    counts = wer_counts(
        ref_text,
        hyp_text,
        language=lang,
        ref_words=ref_w,
        hyp_words=hyp_w,
        norm_ref_words=norm_ref_w,
        norm_hyp_words=norm_hyp_w,
    )
    ref_chars, norm_ref_chars = " ".join(ref_w), " ".join(norm_ref_w)
    char_errors = char_distance(ref_chars, " ".join(hyp_w))
    norm_char_errors = char_distance(norm_ref_chars, " ".join(norm_hyp_w))
    tech_hit, tech_ref = tech_recall_counts(ref_text, hyp_text)
    punct_tp, punct_ref, punct_hyp = punct_f1_counts(ref_text, hyp_text)
    aligned_punct = aligned_punct_counts(ref_text, hyp_text, lang=lang)
    ap_tp, ap_ref, ap_hyp = aligned_punct["all"]
    q_tp, q_ref, q_hyp = aligned_punct["?"]
    bins = None
    scored_confs: list[float] | None = None
    scored_hits: list[bool] | None = None
    if row.get("word_confs") is not None:
        correct = word_correctness(ref_text, hyp_text)
        if len(row["word_confs"]) != len(correct):
            raise ValueError(f"{row.get('wav')!r}: {len(row['word_confs'])} word_confs for {len(correct)} words")
        scored = [(conf, ok) for conf, ok in zip(row["word_confs"], correct, strict=True) if ok is not None]
        bins = calibration_bins([conf for conf, _ in scored], [bool(ok) for _, ok in scored])
        paired_cw = [(float(c), bool(ok)) for c, ok in scored if c is not None]
        scored_confs = [c for c, _ in paired_cw]
        scored_hits = [ok for _, ok in paired_cw]
    lags, lag_mean, lag_p90 = _commit_lags(row)
    break_cats = set(mid_break_categories)
    return {
        **item,
        "language": lang,
        "hyp": hyp_text,
        **counts,
        "wer_pct": _ratio_pct(counts["sub"] + counts["del"] + counts["ins"], counts["ref_words"]),
        "norm_wer_pct": _ratio_pct(
            counts["norm_sub"] + counts["norm_del"] + counts["norm_ins"], counts["norm_ref_words"]
        ),
        "open_asr_wer_pct": _ratio_pct(
            counts["open_asr_sub"] + counts["open_asr_del"] + counts["open_asr_ins"], counts["open_asr_ref_words"]
        ),
        "leaked_fillers": count_leaked_fillers(ref_text, hyp_text, language=lang),
        "adjacent_duplicates": count_adjacent_duplicates(ref_text, hyp_text),
        "valid_frames": row.get("valid_frames"),
        "bucket_frames": row.get("bucket_frames"),
        "ref_chars": len(ref_chars),
        "char_errors": char_errors,
        "cer_pct": _ratio_pct(char_errors, len(ref_chars)),
        "norm_ref_chars": len(norm_ref_chars),
        "norm_char_errors": norm_char_errors,
        "norm_cer_pct": _ratio_pct(norm_char_errors, len(norm_ref_chars)),
        "tech_ref": tech_ref,
        "tech_hit": tech_hit,
        "tech_recall_pct": _ratio_pct(tech_hit, tech_ref),
        "punct_ref": punct_ref,
        "punct_hyp": punct_hyp,
        "punct_tp": punct_tp,
        "punct_f1_pct": _ratio_pct(2 * punct_tp, punct_ref + punct_hyp),
        "aligned_punct_ref": ap_ref,
        "aligned_punct_hyp": ap_hyp,
        "aligned_punct_tp": ap_tp,
        "aligned_punct_f1_pct": _ratio_pct(2 * ap_tp, ap_ref + ap_hyp),
        "question_ref": q_ref,
        "question_hyp": q_hyp,
        "question_tp": q_tp,
        "question_f1_pct": _ratio_pct(2 * q_tp, q_ref + q_hyp),
        "punct_by_mark": {
            m: {"tp": tp_m, "ref": r_m, "hyp": h_m, "f1_pct": _ratio_pct(2 * tp_m, r_m + h_m)}
            for m, (tp_m, r_m, h_m) in aligned_punct.items()
            if m != "all"
        },
        "calibration_bins": bins,
        "scored_word_confs": scored_confs,
        "scored_word_hits": scored_hits,
        "ece": _rounded(expected_calibration_error(bins) if bins is not None else None, 4),
        "commit_lags_ms": lags,
        "mean_commit_lag_ms": lag_mean,
        "p90_commit_lag_ms": lag_p90,
        "mid_breaks": count_mid_breaks(hyp_text) if item["category"] in break_cats else 0,
        "eval_count": row["eval_count"],
        "encoder_ms": row["encoder_ms"],
        "total_ms": row["total_ms"],
        "wall_ms": row.get("wall_ms"),
        "audio_s": row["audio_s"],
        "duty_pct": row["duty_pct"],
    }


def score_rows(
    items: Sequence[dict[str, Any]],
    rows: Sequence[dict[str, Any]],
    *,
    mid_break_categories: Iterable[str] = ("clause_pauses_breaths",),
) -> list[dict[str, Any]]:
    """Pairs and scores all clips of one mode from one eval-stream invocation."""
    pair_rows(items, rows)
    break_cats = frozenset(mid_break_categories)
    return [score_row(item, row, mid_break_categories=break_cats) for item, row in zip(items, rows, strict=True)]


def _ratio_pct(numerator: float, denominator: float) -> float | None:
    """100 * numerator / denominator, or None (undefined, never 0 %) without a denominator."""
    return round(100.0 * numerator / denominator, 2) if denominator else None


def _rounded(value: float | None, digits: int) -> float | None:
    return None if value is None else round(value, digits)


# Counts that add up across clips; every rate of a category or of the suite is a ratio of these sums.
_COUNT_KEYS: tuple[str, ...] = (
    "ref_words",
    "hyp_words",
    "sub",
    "del",
    "ins",
    "norm_ref_words",
    "norm_hyp_words",
    "norm_sub",
    "norm_del",
    "norm_ins",
    "open_asr_ref_words",
    "open_asr_hyp_words",
    "open_asr_sub",
    "open_asr_del",
    "open_asr_ins",
    "leaked_fillers",
    "adjacent_duplicates",
    "ref_chars",
    "char_errors",
    "norm_ref_chars",
    "norm_char_errors",
    "tech_ref",
    "tech_hit",
    "punct_ref",
    "punct_hyp",
    "punct_tp",
    "aligned_punct_ref",
    "aligned_punct_hyp",
    "aligned_punct_tp",
    "question_ref",
    "question_hyp",
    "question_tp",
    "mid_breaks",
    "audio_s",
    "encoder_ms",
    "eval_count",
)


def _pooled_ece(rows: Iterable[dict[str, Any]]) -> float | None:
    """ECE over the words of all rows that carry confidences; None when none does."""
    pooled = [[0, 0.0, 0] for _ in range(CALIBRATION_BINS)]
    for r in rows:
        for cell, add in zip(pooled, r.get("calibration_bins") or (), strict=False):
            for k in range(3):
                cell[k] += add[k]
    return _rounded(expected_calibration_error(pooled), 4)


def _pooled_lag(rows: Sequence[dict[str, Any]]) -> tuple[float | None, float | None]:
    """(mean, 90th percentile) commit lag in ms over the rows that report one.

    Over all their words when every such row carries word-level lags; otherwise over clips (the mean of the clip
    means and the nearest-rank 90th percentile of the clip percentiles), which is all per-clip statistics allow.
    """
    timed = [r for r in rows if r.get("mean_commit_lag_ms") is not None]
    if not timed:
        return None, None
    if all(r.get("commit_lags_ms") for r in timed):
        lags = [lag for r in timed for lag in r["commit_lags_ms"]]
        return round(sum(lags) / len(lags), 1), nearest_rank(lags, 90)
    p90s = [r["p90_commit_lag_ms"] for r in timed if r.get("p90_commit_lag_ms") is not None]
    mean = round(sum(r["mean_commit_lag_ms"] for r in timed) / len(timed), 1)
    return mean, nearest_rank(p90s, 90) if p90s else None


def padding_waste(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Encoder frames spent on padding by the rows that report their bucket; empty when none does.

    ``padding_waste_pct`` = 100 * (1 - valid_frames / bucket_frames) over the summed frames: the share of the
    fixed-shape ANE bucket (T = 32, 64 or 112) that held zero padding instead of audio.
    """
    valid = bucket = 0
    for r in rows:
        if r.get("bucket_frames") is None:
            continue
        v, b = r.get("valid_frames"), r["bucket_frames"]
        if v is None or not 0 <= v <= b or b <= 0:
            raise ValueError(f"{r.get('wav')!r}: valid_frames={v!r} with bucket_frames={b!r}")
        valid, bucket = valid + v, bucket + b
    if not bucket:
        return {}
    return {"valid_frames": valid, "bucket_frames": bucket, "padding_waste_pct": round(100.0 * (1 - valid / bucket), 2)}


def _one_word_quantum_pct(ref_words: int) -> float | None:
    quantum = min_detectable_wer_delta_pct(ref_words)
    return None if quantum is None else round(quantum["one_word_quantum_pct"], 4)


def _rates(counts: dict[str, Any], rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """The rates of a set of rows with the summed `counts`."""
    lag_mean, lag_p90 = _pooled_lag(rows)
    return {
        "cer_pct": _ratio_pct(counts["char_errors"], counts["ref_chars"]),
        "norm_cer_pct": _ratio_pct(counts["norm_char_errors"], counts["norm_ref_chars"]),
        "tech_recall_pct": _ratio_pct(counts["tech_hit"], counts["tech_ref"]),
        "punct_f1_pct": _ratio_pct(2 * counts["punct_tp"], counts["punct_ref"] + counts["punct_hyp"]),
        "aligned_punct_f1_pct": _ratio_pct(
            2 * counts["aligned_punct_tp"], counts["aligned_punct_ref"] + counts["aligned_punct_hyp"]
        ),
        "question_f1_pct": _ratio_pct(2 * counts["question_tp"], counts["question_ref"] + counts["question_hyp"]),
        "mean_commit_lag_ms": lag_mean,
        "p90_commit_lag_ms": lag_p90,
        "ece": _pooled_ece(rows),
    }


def summarize(
    rows: Sequence[dict[str, Any]],
    *,
    mid_break_category: str = "clause_pauses_breaths",
    nonspeech_category: str = "nonspeech_disturbances",
) -> dict[str, Any]:
    """Aggregates scored rows per category and overall speech/non-speech summary metrics.

    Error rates are sums of errors over sums of reference units, so a category without reference words has no WER
    or CER (None, never 0 %). Calibration, commit lag and the real-time factor ``rtfx`` (audio seconds per
    wall-clock second) are None unless the rows carry the eval-stream metadata they are computed from.
    ``one_word_quantum_pct`` (100 / normalized reference words, per category and over the speech categories) is the
    smallest WER change the denominator can show; ``valid_frames``, ``bucket_frames`` and ``padding_waste_pct``
    appear, per category and overall, where rows carry ``bucket_frames``.
    """
    _ = nonspeech_category
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_cat.setdefault(r["category"], []).append(r)
    cats: dict[str, dict[str, Any]] = {}
    for name, members in by_cat.items():
        c: dict[str, Any] = {"clips": len(members), **{key: sum(r[key] for r in members) for key in _COUNT_KEYS}}
        raw_spoken = [r for r in members if r["ref_words"] > 0]
        norm_spoken = [r for r in members if r["norm_ref_words"] > 0]
        oasr_spoken = [r for r in members if r["open_asr_ref_words"] > 0]
        raw_char_spoken = [r for r in members if r["ref_chars"] > 0]
        norm_char_spoken = [r for r in members if r["norm_ref_chars"] > 0]
        c["wer_pct"] = _ratio_pct(
            sum(r["sub"] + r["del"] + r["ins"] for r in raw_spoken), sum(r["ref_words"] for r in raw_spoken)
        )
        c["norm_wer_pct"] = _ratio_pct(
            sum(r["norm_sub"] + r["norm_del"] + r["norm_ins"] for r in norm_spoken),
            sum(r["norm_ref_words"] for r in norm_spoken),
        )
        open_errors = sum(r["open_asr_sub"] + r["open_asr_del"] + r["open_asr_ins"] for r in oasr_spoken)
        c["open_asr_wer_pct"] = _ratio_pct(open_errors, sum(r["open_asr_ref_words"] for r in oasr_spoken))
        c["one_word_quantum_pct"] = _one_word_quantum_pct(sum(r["norm_ref_words"] for r in norm_spoken))
        c.update(padding_waste(members))
        c.update(_rates(c, members))
        c["cer_pct"] = _ratio_pct(
            sum(r["char_errors"] for r in raw_char_spoken), sum(r["ref_chars"] for r in raw_char_spoken)
        )
        c["norm_cer_pct"] = _ratio_pct(
            sum(r["norm_char_errors"] for r in norm_char_spoken), sum(r["norm_ref_chars"] for r in norm_char_spoken)
        )
        c["duty_pct"] = round(100.0 * c["encoder_ms"] / (c["audio_s"] * 1000.0), 2) if c["audio_s"] else 0.0
        cats[name] = c

    total = {key: sum(c[key] for c in cats.values()) for key in _COUNT_KEYS}

    def speech(errors: Sequence[str], reference: str) -> float | None:
        """The error rate over utterances that have a reference; empty-reference utterances never leak into WER."""
        spoken = [r for r in rows if r[reference] > 0]
        return _ratio_pct(sum(r[key] for r in spoken for key in errors), sum(r[reference] for r in spoken))

    speech_norm_ref_words = sum(r["norm_ref_words"] for r in rows if r["norm_ref_words"] > 0)
    nonspeech_rows = [r for r in rows if r["ref_words"] == 0 and r["norm_ref_words"] == 0]
    mde = min_detectable_wer_delta_pct(speech_norm_ref_words)
    walls = [r.get("wall_ms") for r in rows]
    wall_ms = round(sum(walls), 2) if walls and all(w is not None for w in walls) else None
    return {
        "overall_speech_wer_pct": speech(("sub", "del", "ins"), "ref_words"),
        "normalized_speech_wer_pct": speech(("norm_sub", "norm_del", "norm_ins"), "norm_ref_words"),
        "open_asr_speech_wer_pct": speech(("open_asr_sub", "open_asr_del", "open_asr_ins"), "open_asr_ref_words"),
        "speech_norm_ref_words": speech_norm_ref_words,
        "one_word_quantum_pct": _one_word_quantum_pct(speech_norm_ref_words),
        "mde95_at_3pct_wer": None if mde is None else round(mde["mde95_at_3pct_wer"], 4),
        "leaked_fillers": total["leaked_fillers"],
        "adjacent_duplicates": total["adjacent_duplicates"],
        **padding_waste(rows),
        "overall_speech_cer_pct": speech(("char_errors",), "ref_chars"),
        "normalized_speech_cer_pct": speech(("norm_char_errors",), "norm_ref_chars"),
        **{k: v for k, v in _rates(total, rows).items() if k not in ("cer_pct", "norm_cer_pct")},
        "audio_s": round(total["audio_s"], 3),
        "wall_ms": wall_ms,
        "rtfx": round(total["audio_s"] * 1000.0 / wall_ms, 2) if wall_ms else None,
        "nonspeech_hallucinated_words": sum(int(r["hyp_words"]) for r in nonspeech_rows),
        "clause_mid_breaks": cats.get(mid_break_category, {}).get("mid_breaks", 0),
        "categories": cats,
        "items": list(rows),
    }


def format_pct(value: float | None, undefined: str = "n/a") -> str:
    """Formats a percentage or returns ``undefined`` when the denominator is zero."""
    return undefined if value is None else f"{value:.2f}%"


def _format_number(value: float | None, digits: int, undefined: str = "n/a") -> str:
    return undefined if value is None else f"{value:.{digits}f}"


def format_wer_table(cfg: str, summary: dict[str, Any]) -> str:
    """Renders a compact Markdown table of the per-category and overall quality, latency and calibration metrics."""
    lines = [
        f"\n=== {cfg} | Overall WER: {format_pct(summary['overall_speech_wer_pct'])} | "
        f"Norm WER: {format_pct(summary['normalized_speech_wer_pct'])} | "
        f"CER: {format_pct(summary['overall_speech_cer_pct'])} | "
        f"TechRec: {format_pct(summary['tech_recall_pct'])} | "
        f"PunctF1: {_format_number(summary['punct_f1_pct'], 1)} | "
        f"Lag ms: {_format_number(summary['mean_commit_lag_ms'], 0)} "
        f"(p90 {_format_number(summary['p90_commit_lag_ms'], 0)}) | "
        f"ECE: {_format_number(summary['ece'], 3)} | "
        f"RTFx: {_format_number(summary['rtfx'], 1)} | "
        f"NonSpeech Words: {summary['nonspeech_hallucinated_words']} | "
        f"Clause Breaks: {summary['clause_mid_breaks']} | "
        f"Stutters: {summary.get('adjacent_duplicates', 0)} | "
        f"OpenASR WER: {format_pct(summary['open_asr_speech_wer_pct'])} | "
        f"RefW: {summary['speech_norm_ref_words']} | "
        f"1-word quantum: {format_pct(summary['one_word_quantum_pct'])}"
        + (f" | Pad waste: {format_pct(summary['padding_waste_pct'])}" if "padding_waste_pct" in summary else "")
        + " ===",
        "| Category | RefW | WER % | Norm WER % | CER % | TechRec % | PunctF1 | Lag ms | ECE | Enc Duty % |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cat, v in summary["categories"].items():
        wer_s = format_pct(v["wer_pct"], f"({v['hyp_words']} words)")
        nwer_s = format_pct(v["norm_wer_pct"], f"({v['norm_hyp_words']} words)")
        lines.append(
            f"| `{cat}` | {v['ref_words']} | {wer_s} | {nwer_s} | {format_pct(v['cer_pct'])} | "
            f"{format_pct(v['tech_recall_pct'])} | {_format_number(v['punct_f1_pct'], 1)} | "
            f"{_format_number(v['mean_commit_lag_ms'], 0)} | {_format_number(v['ece'], 3)} | {v['duty_pct']:.2f}% |"
        )
    return "\n".join(lines)


__all__ = [
    "ALL_PUNCT_MARKS",
    "CALIBRATION_BINS",
    "MODES",
    "SUPPORTED_NORM_LANGUAGES",
    "TECHNICAL_TERMS",
    "WILSON_Z95",
    "aligned_punct_counts",
    "calibration_bins",
    "cardinal_words",
    "cardinal_words_lang",
    "char_distance",
    "count_adjacent_duplicates",
    "count_leaked_fillers",
    "count_mid_breaks",
    "detect_norm_language",
    "edit_ops",
    "expected_calibration_error",
    "format_pct",
    "format_wer_table",
    "hyp_word_hits",
    "is_english_language",
    "is_hesitation_token",
    "min_detectable_wer_delta_pct",
    "mode_argument",
    "nearest_rank",
    "normalize_asr_words",
    "normalize_open_asr_words",
    "normalize_words",
    "padding_waste",
    "pair_rows",
    "paired_wer_bootstrap",
    "parse_config",
    "plan_runs",
    "punct_f1_counts",
    "punct_marks",
    "resolve_item_language",
    "score_row",
    "score_rows",
    "sign_test_p_value",
    "split_rows_by_mode",
    "spoken_currency_scale",
    "summarize",
    "tech_recall_counts",
    "technical_tokens",
    "wer_counts",
    "wilson_interval_pct",
    "word_correctness",
    "words_with_terminal_punct",
]
