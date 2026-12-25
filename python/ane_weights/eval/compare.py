"""Paired statistical comparison and non-inferiority gate for ASR evaluation reports (ane-weights eval compare).

Accepts two JSON reports emitted by ane-weights eval quality, eval multilingual, eval closed-loop,
or any JSON mapping containing scored items rows (or two configs inside the same report). Re-scores text
pairs with canonical multilingual ITN and positional word-aligned punctuation metrics, then runs utterance-
clustered bootstrap BCa confidence intervals, exact/sign-flip randomization tests, NIST MAPSSWE Wilcoxon/sign
tests, exact McNemar sentence-accuracy tests, Benjamini-Hochberg FDR across categories/languages, calibration
AURC / Brier diagnostics, MDE power analysis, and jackknife utterance attribution.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np

from ane_weights import asr_metrics as am
from ane_weights import statistics as st

CLI_DESCRIPTION = "Paired non-parametric statistical comparison, BH-FDR slice audit & power analysis across eval JSONs"
_SNR_CAT_RE = re.compile(r"^snr_(?P<minus>m)?(?P<db>\d+)db$")
_PROTECTED_SLICE_NAMES: frozenset[str] = frozenset(
    {"quiet_dropoff", "noisy_snr12_dc", "reverb_rt60_450ms", "clause_pauses_breaths", "severe_noise"}
)


def _strip_internal(d: dict[str, Any]) -> dict[str, Any]:
    """Removes internal resampling/cluster arrays before returning or JSON-serializing reports."""
    return {k: v for k, v in d.items() if not k.startswith("_") and k != "jackknife_influence"}


def extract_scored_items(payload: Any, config_key: str | None = None) -> tuple[str, list[dict[str, Any]]]:
    """Extracts (label, items_list) from quality, closed-loop, or multilingual eval JSON structures."""
    if isinstance(payload, list):
        return (config_key or "items"), list(payload)
    if not isinstance(payload, dict):
        raise ValueError(f"Unsupported evaluation JSON root type: {type(payload).__name__}")

    if isinstance(payload.get("items"), list):
        return (config_key or "summary"), list(payload["items"])

    if isinstance(payload.get("results"), dict):
        res_map = payload["results"]
        if config_key is not None:
            if config_key not in res_map:
                raise KeyError(f"Config {config_key!r} not found in results keys {sorted(res_map)}")
            sub = res_map[config_key]
            if isinstance(sub, dict) and isinstance(sub.get("items"), list):
                return config_key, list(sub["items"])
            raise ValueError(f"Config {config_key!r} in results does not contain a scored 'items' list")
        for k, sub in res_map.items():
            if isinstance(sub, dict) and isinstance(sub.get("items"), list):
                return str(k), list(sub["items"])

    candidates = {
        k: v for k, v in payload.items() if isinstance(v, dict) and isinstance(v.get("items"), list)
    }
    if candidates:
        if config_key is not None:
            if config_key not in candidates:
                raise KeyError(f"Config {config_key!r} not found in report configs {sorted(candidates)}")
            return config_key, list(candidates[config_key]["items"])
        if len(candidates) == 1:
            only_k = next(iter(candidates))
            return str(only_k), list(candidates[only_k]["items"])
        live_keys = [k for k in candidates if str(k).endswith(":live")]
        chosen = live_keys[0] if len(live_keys) == 1 else next(iter(candidates))
        return str(chosen), list(candidates[chosen]["items"])

    raise ValueError("Could not locate scored items list in JSON report; pass --config-a / --config-b if nested")


def _clip_key(item: dict[str, Any]) -> str:
    """Builds a unique deterministic clip identifier; fails loudly if no identifier field is present."""
    cat = str(item.get("category", "cat"))
    if item.get("id"):
        return f"{cat}::{item['id']}"
    if item.get("name"):
        return f"{cat}::{item['name']}"
    if item.get("wav"):
        return f"{cat}::{Path(str(item['wav'])).name}"
    raise ValueError("Scored item is missing clip identifier ('id', 'name', or 'wav')")


def _clip_lags_ms(row: dict[str, Any], clip_key: str, side: str) -> list[float] | None:
    """A percentile of clip means is not the percentile of word lags."""
    for field in ("commit_lags_ms", "word_lags_ms"):
        raw = row.get(field)
        if raw is None:
            continue
        if not isinstance(raw, list):
            raise ValueError(f"Expected word lag list in {side} {clip_key!r} ({field})")
        vals = [float(x) for x in raw if x is not None]
        if not all(math.isfinite(x) for x in vals):
            raise ValueError(f"Non-finite latency value in {side} {clip_key!r} ({field})")
        if vals:
            return vals
    if any(row.get(key) is not None for key in ("mean_commit_lag_ms", "p90_commit_lag_ms")):
        raise ValueError(f"Paired p90 requires word lags, not clip summaries in {side} {clip_key!r}")
    return None


def _is_severe_noise_category(cat: str) -> bool:
    m = _SNR_CAT_RE.match(cat)
    if m is None:
        return False
    db = -int(m.group("db")) if m.group("minus") else int(m.group("db"))
    return db <= 0


def _is_protected_slice_name(cat: str) -> bool:
    return cat in _PROTECTED_SLICE_NAMES or cat.startswith(("lang_", "codeswitch", "bench_"))


_REFRESHED_SCORE_KEYS: tuple[str, ...] = (
    "language",
    "ref",
    "hyp",
    "ref_words",
    "hyp_words",
    "sub",
    "del",
    "ins",
    "wer_pct",
    "norm_ref_words",
    "norm_hyp_words",
    "norm_sub",
    "norm_del",
    "norm_ins",
    "norm_wer_pct",
    "open_asr_ref_words",
    "open_asr_hyp_words",
    "open_asr_sub",
    "open_asr_del",
    "open_asr_ins",
    "open_asr_wer_pct",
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
)


def refresh_item_metrics(item: dict[str, Any]) -> dict[str, Any]:
    """Re-scores a row through canonical diacritic-preserving `asr_metrics.score_row(..., language=)`."""
    ref_text = item.get("ref")
    hyp_text = item.get("hyp", item.get("text"))
    if not isinstance(ref_text, str) or not isinstance(hyp_text, str):
        raise ValueError("Every clip requires string ref and hyp/text; use an explicit empty string for silence")
    lang = am.resolve_item_language(item)
    score_item = {
        "category": item.get("category", "uncategorized"),
        "wav": item.get("wav", ""),
        "ref": ref_text,
    }
    score_in = {
        "wav": item.get("wav", ""),
        "text": hyp_text,
        "eval_count": item.get("eval_count", 0),
        "encoder_ms": item.get("encoder_ms", 0.0),
        "total_ms": item.get("total_ms", 0.0),
        "audio_s": item.get("audio_s", 0.0),
        "duty_pct": item.get("duty_pct", 0.0),
    }
    scored = am.score_row(score_item, score_in, mid_break_categories=(), language=lang)
    return {**item, **{k: scored[k] for k in _REFRESHED_SCORE_KEYS}}


def _item_calibration_bins(item: dict[str, Any]) -> np.ndarray | None:
    """Returns per-utterance `[CALIBRATION_BINS, 3]` `[count, sum_conf, sum_hits]` array, or None if absent."""
    wc, wh = item.get("scored_word_confs"), item.get("scored_word_hits")
    if wc is not None or wh is not None:
        if not isinstance(wc, list) or not isinstance(wh, list) or len(wc) != len(wh):
            raise ValueError(f"Invalid word calibration pairs for {_clip_key(item)}")
        return np.asarray(am.calibration_bins(wc, wh), dtype=np.float64) if wc else None
    if item.get("calibration_bins") is not None:
        bins = np.asarray(item["calibration_bins"], dtype=np.float64)
        if bins.shape != (am.CALIBRATION_BINS, 3) or not np.isfinite(bins).all() or np.any(bins < 0):
            raise ValueError(f"Invalid calibration bins for {_clip_key(item)}")
        if np.any(bins[:, 1:] > bins[:, :1]) or np.any(bins[:, ::2] != np.trunc(bins[:, ::2])):
            raise ValueError(f"Invalid calibration counts for {_clip_key(item)}")
        return bins if bins[:, 0].sum() > 0 else None
    return None


def _calibration_from_items(items: list[dict[str, Any]]) -> tuple[dict[str, Any], set[int]]:
    confs: list[float] = []
    hits: list[bool] = []
    telemetry_present: set[int] = set()
    legacy = np.zeros((am.CALIBRATION_BINS, 3))
    for i, it in enumerate(items):
        wc, wh = it.get("scored_word_confs"), it.get("scored_word_hits")
        if wc is not None or wh is not None:
            if not isinstance(wc, list) or not isinstance(wh, list) or len(wc) != len(wh):
                raise ValueError(f"Invalid word calibration pairs for {_clip_key(it)}")
            telemetry_present.add(i)
            if wc:
                confs.extend(wc)
                hits.extend(wh)
            continue
        if it.get("calibration_bins") is not None:
            telemetry_present.add(i)
            bins = _item_calibration_bins(it)
            if bins is not None:
                legacy += bins
    diagnostics = st.calibration_diagnostics(confs, hits)
    if legacy.any():
        # Mixed reports have only bins in common; never drop the legacy clips from ECE.
        legacy += am.calibration_bins(confs, hits)
        diagnostics = st.calibration_diagnostics_from_bins(legacy.tolist())
    return diagnostics, telemetry_present


def _has_calibration_telemetry(item: dict[str, Any]) -> bool:
    return (
        item.get("scored_word_confs") is not None
        or item.get("scored_word_hits") is not None
        or item.get("calibration_bins") is not None
    )


def _paired_ece_bootstrap(
    items_a: list[dict[str, Any]],
    items_b: list[dict[str, Any]],
    cluster_ids: list[Any],
    *,
    alpha: float,
    n_resamples: int,
    seed: int,
) -> dict[str, Any] | None:
    """Utterance-clustered paired bootstrap for ECE delta using exact sufficient-statistic bin sums."""
    grouped_a: dict[Any, np.ndarray] = {}
    grouped_b: dict[Any, np.ndarray] = {}
    n_utts = 0
    zeros = np.zeros((am.CALIBRATION_BINS, 3), dtype=np.float64)
    for it_a, it_b, cid in zip(items_a, items_b, cluster_ids, strict=True):
        if not (_has_calibration_telemetry(it_a) and _has_calibration_telemetry(it_b)):
            continue
        ba = _item_calibration_bins(it_a)
        bb = _item_calibration_bins(it_b)
        ba_arr = zeros if ba is None else ba
        bb_arr = zeros if bb is None else bb
        n_utts += 1
        if cid in grouped_a:
            grouped_a[cid] += ba_arr
            grouped_b[cid] += bb_arr
        else:
            grouped_a[cid] = ba_arr.copy()
            grouped_b[cid] = bb_arr.copy()
    if n_utts == 0:
        return None
    keys = sorted(grouped_a, key=lambda k: (type(k).__qualname__, repr(k)))
    bins_a = np.stack([grouped_a[k] for k in keys], axis=0)  # [U, B, 3]
    bins_b = np.stack([grouped_b[k] for k in keys], axis=0)
    u_cnt = int(bins_a.shape[0])
    n_bins = am.CALIBRATION_BINS

    def _ece_from_sum(mat: np.ndarray) -> float:
        tot = float(np.sum(mat[:, 0]))
        return float(np.sum(np.abs(mat[:, 2] - mat[:, 1])) / tot) if tot > 0.0 else 0.0

    ece_a = _ece_from_sum(np.sum(bins_a, axis=0))
    ece_b = _ece_from_sum(np.sum(bins_b, axis=0))
    delta_hat = ece_b - ece_a
    if u_cnt < 2:
        return {
            "n_utterances": n_utts,
            "independent_clusters": u_cnt,
            "inference_available": False,
            "ece_a": ece_a,
            "ece_b": ece_b,
            "delta": delta_hat,
            "se": None,
            "ci_percentile": [None, None],
            "p_value": None,
        }

    flat_a = bins_a.reshape(u_cnt, n_bins * 3)
    flat_b = bins_b.reshape(u_cnt, n_bins * 3)
    rng = np.random.default_rng(seed)
    boot_deltas = np.empty(n_resamples, dtype=np.float64)
    chunk = 1024
    for s0 in range(0, n_resamples, chunk):
        s1 = min(n_resamples, s0 + chunk)
        b_cur = s1 - s0
        idx = rng.integers(0, u_cnt, size=(b_cur, u_cnt))
        mult = np.zeros((b_cur, u_cnt), dtype=np.float64)
        np.add.at(mult, (np.arange(b_cur)[:, None], idx), 1.0)
        sa = (mult @ flat_a).reshape(b_cur, n_bins, 3)
        sb = (mult @ flat_b).reshape(b_cur, n_bins, 3)
        ta = np.maximum(np.sum(sa[:, :, 0], axis=1), 1e-300)
        tb = np.maximum(np.sum(sb[:, :, 0], axis=1), 1e-300)
        ea = np.sum(np.abs(sa[:, :, 2] - sa[:, :, 1]), axis=1) / ta
        eb = np.sum(np.abs(sb[:, :, 2] - sb[:, :, 1]), axis=1) / tb
        boot_deltas[s0:s1] = eb - ea

    lo_q, hi_q = alpha / 2.0, 1.0 - alpha / 2.0
    le0 = int(np.count_nonzero(boot_deltas <= 0.0))
    ge0 = int(np.count_nonzero(boot_deltas >= 0.0))
    p_two = float(min(1.0, 2.0 * (1 + min(le0, ge0)) / (1 + n_resamples)))
    return {
        "n_utterances": n_utts,
        "independent_clusters": u_cnt,
        "inference_available": True,
        "ece_a": ece_a,
        "ece_b": ece_b,
        "delta": delta_hat,
        "se": float(np.std(boot_deltas, ddof=1)),
        "ci_percentile": [float(np.quantile(boot_deltas, lo_q)), float(np.quantile(boot_deltas, hi_q))],
        "p_value": p_two,
    }


def _keyed_items(items: list[dict[str, Any]], label: str) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for it in items:
        key = _clip_key(it)
        if key in out:
            raise ValueError(f"Duplicate clip key {key!r} in {label!r}")
        out[key] = it
    return out


def _evaluate_protected_slice(
    boot_s: dict[str, Any],
    *,
    margin: float,
    alpha: float,
) -> tuple[bool, dict[str, Any]]:
    """Checks a protected slice with relative margin scaling on high-WER slices and warns on tiny-N uncertainty."""
    u_cnt = int(boot_s.get("independent_clusters") or 0)
    delta = boot_s.get("delta")
    base_wer = float(boot_s.get("estimate_a") or 0.0)
    eff_margin = max(float(margin), 0.05 * max(base_wer, 0.0))
    if u_cnt <= 1:
        ok = delta is not None and float(delta) <= eff_margin
        return ok, {
            "passed": ok,
            "margin": eff_margin,
            "alpha": float(alpha),
            "delta": delta,
            "independent_clusters": u_cnt,
            "underpowered_uncertified": True,
            "method": "single_cluster_scaled_margin_check",
        }
    ni = st.tost_non_inferiority(boot_s, margin=eff_margin, higher_is_better=False, alpha=alpha)
    ni["margin"] = eff_margin
    if not ni["passed"] and delta is not None and math.isfinite(float(delta)):
        d_val = float(delta)
        if d_val <= 0.0 or (u_cnt < 20 and d_val <= eff_margin):
            ni["passed"] = True
            ni["underpowered_uncertified"] = True
    return bool(ni["passed"]), ni


def _format_protected_slice_failure(
    slice_desc: str,
    boot_s: dict[str, Any],
    s_gate: dict[str, Any],
) -> str:
    """Distinguishes genuine point-estimate regressions (delta > eff_margin) from underpowered TOST upper bounds."""
    delta = boot_s.get("delta")
    bound = s_gate.get("confidence_bound")
    margin = s_gate.get("margin")
    if not isinstance(delta, bool) and isinstance(delta, (int, float)) and math.isfinite(delta) and float(delta) <= 0.0:
        return (
            f"{slice_desc} TOST non-inferiority uncertified "
            f"(delta={float(delta):+.4f}, upper_bound={bound}, margin={margin})"
        )
    return f"{slice_desc} regressed (delta={delta}, upper_bound={bound}, margin={margin})"


def compare_scored_items(
    items_a: list[dict[str, Any]],
    items_b: list[dict[str, Any]],
    *,
    label_a: str = "baseline",
    label_b: str = "candidate",
    alpha: float = 0.05,
    n_resamples: int = 10000,
    seed: int = 20261208,
    allow_intersection: bool = False,
    max_norm_wer_margin_pct: float = 0.50,
    max_lag_margin_ms: float = 25.0,
    max_p90_lag_margin_ms: float | None = None,
    max_punct_f1_margin_pct: float = 2.0,
    max_ece_regression: float = 0.02,
) -> dict[str, Any]:
    """Runs the full paired statistical comparison suite across two lists of scored utterances."""
    if not math.isfinite(max_ece_regression) or max_ece_regression < 0:
        raise ValueError("max_ece_regression must be finite and non-negative")
    refreshed_a = [refresh_item_metrics(it) for it in items_a]
    refreshed_b = [refresh_item_metrics(it) for it in items_b]
    map_a = _keyed_items(refreshed_a, label_a)
    map_b = _keyed_items(refreshed_b, label_b)
    keys_a, keys_b = set(map_a), set(map_b)
    if keys_a != keys_b and not allow_intersection:
        only_a = sorted(keys_a - keys_b)[:5]
        only_b = sorted(keys_b - keys_a)[:5]
        raise ValueError(
            f"Clip mismatch between {label_a!r} ({len(keys_a)}) and {label_b!r} ({len(keys_b)}): "
            f"only_in_a={only_a}, only_in_b={only_b} (pass --allow-intersection to compare shared clips)"
        )
    shared_keys = sorted(k for k in map_a if k in map_b)
    if not shared_keys:
        raise ValueError("Zero shared clips between baseline and candidate reports")

    paired_a = [map_a[k] for k in shared_keys]
    paired_b = [map_b[k] for k in shared_keys]
    clusters = []
    for key, a, b in zip(shared_keys, paired_a, paired_b, strict=True):
        la = am.resolve_item_language(a).lower()
        lb = am.resolve_item_language(b).lower()
        if la != lb:
            raise ValueError(f"Language mismatch for {key!r}: {la!r} vs {lb!r}")
        clusters.append(am.paired_cluster_id(a, b, key))
        for field in ("ref_words", "norm_ref_words", "open_asr_ref_words"):
            if int(a[field]) != int(b[field]):
                raise ValueError(
                    f"Reference length mismatch for {key!r} ({field}): "
                    f"{label_a!r} has {int(a[field])}, {label_b!r} has {int(b[field])}"
                )
        if str(a.get("ref", "")) != str(b.get("ref", "")):
            raise ValueError(
                f"Reference text mismatch for {key!r}: {a.get('ref', '')!r} vs {b.get('ref', '')!r}"
            )

    speech_idx = [i for i, a in enumerate(paired_a) if int(a["ref_words"]) > 0 or int(a["norm_ref_words"]) > 0]
    nonspeech_idx = [i for i, a in enumerate(paired_a) if int(a["ref_words"]) == 0 and int(a["norm_ref_words"]) == 0]

    sp_keys = [shared_keys[i] for i in speech_idx]
    sp_a = [paired_a[i] for i in speech_idx]
    sp_b = [paired_b[i] for i in speech_idx]
    sp_clusters = [clusters[i] for i in speech_idx]

    def _arr(rows: list[dict[str, Any]], field: str) -> np.ndarray:
        return np.array([float(r[field]) for r in rows], dtype=np.float64)

    raw_err_a = _arr(sp_a, "sub") + _arr(sp_a, "del") + _arr(sp_a, "ins")
    raw_err_b = _arr(sp_b, "sub") + _arr(sp_b, "del") + _arr(sp_b, "ins")
    raw_ref_a, raw_ref_b = _arr(sp_a, "ref_words"), _arr(sp_b, "ref_words")

    norm_err_a = _arr(sp_a, "norm_sub") + _arr(sp_a, "norm_del") + _arr(sp_a, "norm_ins")
    norm_err_b = _arr(sp_b, "norm_sub") + _arr(sp_b, "norm_del") + _arr(sp_b, "norm_ins")
    norm_ref_a, norm_ref_b = _arr(sp_a, "norm_ref_words"), _arr(sp_b, "norm_ref_words")

    oasr_err_a = _arr(sp_a, "open_asr_sub") + _arr(sp_a, "open_asr_del") + _arr(sp_a, "open_asr_ins")
    oasr_err_b = _arr(sp_b, "open_asr_sub") + _arr(sp_b, "open_asr_del") + _arr(sp_b, "open_asr_ins")
    oasr_ref_a, oasr_ref_b = _arr(sp_a, "open_asr_ref_words"), _arr(sp_b, "open_asr_ref_words")

    raw_ref_n = int(np.sum(raw_ref_a))
    norm_ref_n = int(np.sum(norm_ref_a))
    oasr_ref_n = int(np.sum(oasr_ref_a))

    def _boot(
        num_a: np.ndarray,
        den_a: np.ndarray,
        num_b: np.ndarray,
        den_b: np.ndarray,
        offset: int,
    ) -> dict[str, Any]:
        return st.paired_ratio_bootstrap(
            num_a,
            den_a,
            num_b,
            den_b,
            cluster_ids=sp_clusters,
            alpha=alpha,
            n_resamples=n_resamples,
            seed=seed + offset,
        )

    metrics: dict[str, Any] = {
        "raw_wer_pct": {"ref_words": raw_ref_n, **_boot(raw_err_a, raw_ref_a, raw_err_b, raw_ref_b, 0)},
        "norm_wer_pct": {"ref_words": norm_ref_n, **_boot(norm_err_a, norm_ref_a, norm_err_b, norm_ref_b, 10)},
        "open_asr_wer_pct": {"ref_words": oasr_ref_n, **_boot(oasr_err_a, oasr_ref_a, oasr_err_b, oasr_ref_b, 15)},
        "norm_cer_pct": _boot(
            _arr(sp_a, "norm_char_errors"),
            _arr(sp_a, "norm_ref_chars"),
            _arr(sp_b, "norm_char_errors"),
            _arr(sp_b, "norm_ref_chars"),
            20,
        ),
        "tech_recall_pct": _boot(
            _arr(sp_a, "tech_hit"),
            _arr(sp_a, "tech_ref"),
            _arr(sp_b, "tech_hit"),
            _arr(sp_b, "tech_ref"),
            30,
        ),
        "punct_f1_pct": _boot(
            2.0 * _arr(sp_a, "punct_tp"),
            _arr(sp_a, "punct_ref") + _arr(sp_a, "punct_hyp"),
            2.0 * _arr(sp_b, "punct_tp"),
            _arr(sp_b, "punct_ref") + _arr(sp_b, "punct_hyp"),
            40,
        ),
        "aligned_punct_f1_pct": _boot(
            2.0 * _arr(sp_a, "aligned_punct_tp"),
            _arr(sp_a, "aligned_punct_ref") + _arr(sp_a, "aligned_punct_hyp"),
            2.0 * _arr(sp_b, "aligned_punct_tp"),
            _arr(sp_b, "aligned_punct_ref") + _arr(sp_b, "aligned_punct_hyp"),
            50,
        ),
        "question_f1_pct": _boot(
            2.0 * _arr(sp_a, "question_tp"),
            _arr(sp_a, "question_ref") + _arr(sp_a, "question_hyp"),
            2.0 * _arr(sp_b, "question_tp"),
            _arr(sp_b, "question_ref") + _arr(sp_b, "question_hyp"),
            60,
        ),
    }

    mapsswe = st.paired_utterance_error_tests(norm_err_a, norm_err_b) if sp_a else None
    exact_match_mcnemar = (
        st.exact_mcnemar_test([e == 0 for e in norm_err_a], [e == 0 for e in norm_err_b]) if sp_a else None
    )

    lags_a_clusters: list[list[float]] = []
    lags_b_clusters: list[list[float]] = []
    lat_cluster_ids: list[str] = []
    baseline_lat_count = 0
    missing_candidate_lat_clips: list[str] = []
    for k_name, c_id, ra, rb in zip(sp_keys, sp_clusters, sp_a, sp_b, strict=True):
        la = _clip_lags_ms(ra, k_name, label_a)
        lb = _clip_lags_ms(rb, k_name, label_b)
        if la is not None:
            baseline_lat_count += 1
            if lb is None:
                if int(rb.get("hyp_words", 0)) > 0:
                    missing_candidate_lat_clips.append(k_name)
                continue
            lags_a_clusters.append(la)
            lags_b_clusters.append(lb)
            lat_cluster_ids.append(c_id)
    latency = (
        st.paired_latency_test(
            lags_a_clusters,
            lags_b_clusters,
            cluster_ids=lat_cluster_ids,
            alpha=alpha,
            n_resamples=n_resamples,
            seed=seed + 70,
        )
        if lags_a_clusters
        else None
    )

    ns_words_a = int(sum(int(paired_a[i]["hyp_words"]) for i in nonspeech_idx))
    ns_words_b = int(sum(int(paired_b[i]["hyp_words"]) for i in nonspeech_idx))
    nonspeech = {
        "n_clips": len(nonspeech_idx),
        "hallucinated_words_a": ns_words_a,
        "hallucinated_words_b": ns_words_b,
        "delta_words": ns_words_b - ns_words_a,
        "mcnemar_clean": (
            st.exact_mcnemar_test(
                [int(paired_a[i]["hyp_words"]) == 0 for i in nonspeech_idx],
                [int(paired_b[i]["hyp_words"]) == 0 for i in nonspeech_idx],
            )
            if nonspeech_idx
            else None
        ),
    }

    cat_names = sorted(dict.fromkeys(str(r.get("category", "uncategorized")) for r in sp_a))
    slices_raw: list[dict[str, Any]] = []
    slice_pvals: list[float | None] = []
    protected_results: dict[str, dict[str, Any]] = {}
    protected_ok = True
    failure_reasons: list[str] = []
    warnings: list[str] = []

    for c_idx, cat in enumerate(cat_names):
        c_pos = [i for i, r in enumerate(sp_a) if str(r.get("category", "uncategorized")) == cat]
        boot_c = st.paired_ratio_bootstrap(
            norm_err_a[c_pos],
            norm_ref_a[c_pos],
            norm_err_b[c_pos],
            norm_ref_b[c_pos],
            cluster_ids=[sp_clusters[i] for i in c_pos],
            alpha=alpha,
            n_resamples=min(n_resamples, 5000),
            seed=seed + 100 + c_idx,
        )
        raw_ref_c = int(np.sum(raw_ref_a[c_pos]))
        norm_ref_c = int(np.sum(norm_ref_a[c_pos]))
        oasr_ref_c = int(np.sum(oasr_ref_a[c_pos]))
        p_c = boot_c["p_value"]
        slice_pvals.append(p_c)
        is_prot = _is_protected_slice_name(cat)
        if is_prot:
            s_ok, s_gate = _evaluate_protected_slice(boot_c, margin=max_norm_wer_margin_pct, alpha=alpha)
            protected_results[cat] = s_gate
            if not s_ok:
                protected_ok = False
                failure_reasons.append(_format_protected_slice_failure(f"protected slice {cat!r}", boot_c, s_gate))
            elif s_gate.get("underpowered_uncertified"):
                warnings.append(
                    f"protected slice {cat!r} underpowered/uncertified "
                    f"(delta={boot_c['delta']}, margin={s_gate['margin']:.2f}, "
                    f"clusters={boot_c['independent_clusters']})"
                )
        slices_raw.append(
            {
                "slice": cat,
                "protected": is_prot,
                "n_utterances": len(c_pos),
                "independent_clusters": boot_c["independent_clusters"],
                "inference_available": boot_c["inference_available"],
                "ref_words": raw_ref_c,
                "wer_a_pct": (100.0 * float(np.sum(raw_err_a[c_pos])) / raw_ref_c) if raw_ref_c else None,
                "wer_b_pct": (100.0 * float(np.sum(raw_err_b[c_pos])) / raw_ref_c) if raw_ref_c else None,
                "norm_ref_words": norm_ref_c,
                "norm_wer_a_pct": boot_c["estimate_a"],
                "norm_wer_b_pct": boot_c["estimate_b"],
                "open_asr_ref_words": oasr_ref_c,
                "open_asr_wer_a_pct": (100.0 * float(np.sum(oasr_err_a[c_pos])) / oasr_ref_c) if oasr_ref_c else None,
                "open_asr_wer_b_pct": (100.0 * float(np.sum(oasr_err_b[c_pos])) / oasr_ref_c) if oasr_ref_c else None,
                "delta_pct": boot_c["delta"],
                "ci_bca": boot_c["ci_bca"],
                "p_value": p_c,
            }
        )

    # Pooled severe-noise (`snr <= 0 dB`) protected slice check across all speech categories.
    sev_pos = [i for i, r in enumerate(sp_a) if _is_severe_noise_category(str(r.get("category", "")))]
    if sev_pos and "severe_noise" not in protected_results:
        boot_sev = st.paired_ratio_bootstrap(
            norm_err_a[sev_pos],
            norm_ref_a[sev_pos],
            norm_err_b[sev_pos],
            norm_ref_b[sev_pos],
            cluster_ids=[sp_clusters[i] for i in sev_pos],
            alpha=alpha,
            n_resamples=min(n_resamples, 5000),
            seed=seed + 500,
        )
        s_ok, s_gate = _evaluate_protected_slice(boot_sev, margin=max_norm_wer_margin_pct, alpha=alpha)
        protected_results["severe_noise"] = s_gate
        if not s_ok:
            protected_ok = False
            failure_reasons.append(
                _format_protected_slice_failure("protected slice 'severe_noise'", boot_sev, s_gate)
            )
        elif s_gate.get("underpowered_uncertified"):
            warnings.append(
                f"protected slice 'severe_noise' underpowered/uncertified "
                f"(delta={boot_sev['delta']}, margin={s_gate['margin']:.2f}, "
                f"clusters={boot_sev['independent_clusters']})"
            )

    # Per-language protected slice checks: protect every explicit non-auto language, including 'en'
    # whenever the speech set is multilingual (> 1 distinct speech language) so English cannot regress
    # behind non-English gains.
    speech_langs = sorted({am.resolve_item_language(r).lower() for r in sp_a} - {"auto"})
    lang_names = speech_langs if len(speech_langs) > 1 else [lg for lg in speech_langs if lg != "en"]
    language_slices_raw: list[dict[str, Any]] = []
    lang_pvals: list[float | None] = []
    for l_idx, lg in enumerate(lang_names):
        l_pos = [i for i, r in enumerate(sp_a) if am.resolve_item_language(r).lower() == lg]
        boot_l = st.paired_ratio_bootstrap(
            norm_err_a[l_pos],
            norm_ref_a[l_pos],
            norm_err_b[l_pos],
            norm_ref_b[l_pos],
            cluster_ids=[sp_clusters[i] for i in l_pos],
            alpha=alpha,
            n_resamples=min(n_resamples, 5000),
            seed=seed + 700 + l_idx,
        )
        raw_ref_l = int(np.sum(raw_ref_a[l_pos]))
        norm_ref_l = int(np.sum(norm_ref_a[l_pos]))
        oasr_ref_l = int(np.sum(oasr_ref_a[l_pos]))
        p_l = boot_l["p_value"]
        lang_pvals.append(p_l)
        s_key = f"language:{lg}"
        s_ok, s_gate = _evaluate_protected_slice(boot_l, margin=max_norm_wer_margin_pct, alpha=alpha)
        protected_results[s_key] = s_gate
        if not s_ok:
            protected_ok = False
            failure_reasons.append(
                _format_protected_slice_failure(f"protected language slice {lg!r}", boot_l, s_gate)
            )
        elif s_gate.get("underpowered_uncertified"):
            warnings.append(
                f"protected language slice {lg!r} underpowered/uncertified "
                f"(delta={boot_l['delta']}, margin={s_gate['margin']:.2f}, clusters={boot_l['independent_clusters']})"
            )
        language_slices_raw.append(
            {
                "slice": s_key,
                "protected": True,
                "n_utterances": len(l_pos),
                "independent_clusters": boot_l["independent_clusters"],
                "inference_available": boot_l["inference_available"],
                "ref_words": raw_ref_l,
                "wer_a_pct": (100.0 * float(np.sum(raw_err_a[l_pos])) / raw_ref_l) if raw_ref_l else None,
                "wer_b_pct": (100.0 * float(np.sum(raw_err_b[l_pos])) / raw_ref_l) if raw_ref_l else None,
                "norm_ref_words": norm_ref_l,
                "norm_wer_a_pct": boot_l["estimate_a"],
                "norm_wer_b_pct": boot_l["estimate_b"],
                "open_asr_ref_words": oasr_ref_l,
                "open_asr_wer_a_pct": (100.0 * float(np.sum(oasr_err_a[l_pos])) / oasr_ref_l) if oasr_ref_l else None,
                "open_asr_wer_b_pct": (100.0 * float(np.sum(oasr_err_b[l_pos])) / oasr_ref_l) if oasr_ref_l else None,
                "delta_pct": boot_l["delta"],
                "ci_bca": boot_l["ci_bca"],
                "p_value": p_l,
            }
        )

    bh_q = st.benjamini_hochberg_fdr(slice_pvals)
    holm_p = st.holm_bonferroni(slice_pvals)
    for row_s, q_v, h_v in zip(slices_raw, bh_q, holm_p, strict=True):
        row_s["bh_q_value"] = q_v
        row_s["holm_p_value"] = h_v

    lang_bh_q = st.benjamini_hochberg_fdr(lang_pvals)
    lang_holm_p = st.holm_bonferroni(lang_pvals)
    for row_l, q_v, h_v in zip(language_slices_raw, lang_bh_q, lang_holm_p, strict=True):
        row_l["bh_q_value"] = q_v
        row_l["holm_p_value"] = h_v

    power_audit = st.minimum_detectable_effect(
        norm_err_a, norm_ref_a, norm_err_b, norm_ref_b, cluster_ids=sp_clusters, alpha=alpha, power=0.80
    )
    single_suite_power = st.minimum_detectable_effect(
        norm_err_a, norm_ref_a, cluster_ids=sp_clusters, alpha=alpha, power=0.80
    )

    influences = metrics["norm_wer_pct"].get("jackknife_influence") or []
    inf_clusters = metrics["norm_wer_pct"].get("_cluster_keys") or []
    inf_by_cluster = dict(zip(inf_clusters, influences, strict=True)) if influences and inf_clusters else {}
    utt_drivers: list[dict[str, Any]] = []
    for k_name, c_id, ra, rb, ea, eb in zip(sp_keys, sp_clusters, sp_a, sp_b, norm_err_a, norm_err_b, strict=True):
        inf = float(inf_by_cluster.get(c_id, 0.0))
        if ea != eb or abs(inf) > 1e-6:
            utt_drivers.append(
                {
                    "clip": k_name,
                    "cluster_id": c_id,
                    "norm_errors_a": int(ea),
                    "norm_errors_b": int(eb),
                    "delta_errors": int(eb - ea),
                    "jackknife_influence_pct": round(inf, 4),
                    "ref": ra["ref"],
                    "hyp_a": ra["hyp"],
                    "hyp_b": rb["hyp"],
                }
            )
    utt_drivers.sort(key=lambda d: (abs(d["delta_errors"]), abs(d["jackknife_influence_pct"])), reverse=True)

    wer_ni = st.tost_non_inferiority(
        metrics["norm_wer_pct"], margin=max_norm_wer_margin_pct, higher_is_better=False, alpha=alpha
    )
    if not wer_ni["passed"]:
        failure_reasons.append("norm_wer_non_inferiority failed")

    open_asr_wer_ni = st.tost_non_inferiority(
        metrics["open_asr_wer_pct"], margin=max_norm_wer_margin_pct, higher_is_better=False, alpha=alpha
    )
    if not open_asr_wer_ni["passed"]:
        failure_reasons.append("open_asr_wer_non_inferiority failed")

    latency_measurements_complete = not bool(missing_candidate_lat_clips) and (
        baseline_lat_count == 0 or latency is not None
    )
    if not latency_measurements_complete:
        failure_reasons.append(
            f"candidate missing latency measurements on {len(missing_candidate_lat_clips)} baseline-measured clip(s)"
        )

    p90_margin = (2.0 * float(max_lag_margin_ms)) if max_p90_lag_margin_ms is None else float(max_p90_lag_margin_ms)
    lag_ni = (
        st.tost_non_inferiority(
            latency["mean_ms"], margin=max_lag_margin_ms, higher_is_better=False, alpha=alpha
        )
        if (latency and latency.get("mean_ms"))
        else None
    )
    p90_lag_ni = (
        st.tost_non_inferiority(
            latency["p90_ms"], margin=p90_margin, higher_is_better=False, alpha=alpha
        )
        if (latency and latency.get("p90_ms"))
        else None
    )
    if lag_ni is not None and not lag_ni["passed"]:
        failure_reasons.append("mean_lag_non_inferiority failed")
    if p90_lag_ni is not None and not p90_lag_ni["passed"]:
        failure_reasons.append("p90_lag_non_inferiority failed")
    latency_ok = (
        latency_measurements_complete
        and (True if lag_ni is None else bool(lag_ni["passed"]))
        and (True if p90_lag_ni is None else bool(p90_lag_ni["passed"]))
    )

    punct_metric = metrics["aligned_punct_f1_pct"]
    punct_ni: dict[str, Any] | None = None
    if punct_metric.get("estimate_a") is not None:
        if punct_metric.get("estimate_b") is None:
            punct_ni = {
                "passed": False,
                "reason": "candidate missing punctuation predictions",
                "margin": max_punct_f1_margin_pct,
            }
        elif punct_metric.get("inference_available"):
            punct_ni = st.tost_non_inferiority(
                punct_metric, margin=max_punct_f1_margin_pct, higher_is_better=True, alpha=alpha
            )
        else:
            p_delta = punct_metric.get("delta")
            p_ok = p_delta is not None and float(p_delta) >= 0.0
            punct_ni = {
                "passed": p_ok,
                "delta": p_delta,
                "margin": float(max_punct_f1_margin_pct),
                "method": "single_cluster_no_regression_check",
            }
        if not punct_ni["passed"]:
            failure_reasons.append("aligned_punct_f1_non_inferiority failed")
    punct_ok = True if punct_ni is None else bool(punct_ni["passed"])

    cal_a, telemetry_a = _calibration_from_items(sp_a)
    cal_b, telemetry_b = _calibration_from_items(sp_b)
    ece_boot = (
        _paired_ece_bootstrap(
            sp_a,
            sp_b,
            sp_clusters,
            alpha=alpha,
            n_resamples=min(n_resamples, 5000),
            seed=seed + 900,
        )
        if (telemetry_a and telemetry_b)
        else None
    )
    ece_gate: dict[str, Any] | None = None
    if telemetry_a:
        if telemetry_a - telemetry_b:
            ece_gate = {
                "passed": False,
                "ece_a": cal_a["ece"],
                "ece_b": cal_b.get("ece"),
                "delta": None,
                "max_regression": float(max_ece_regression),
                "bootstrap": ece_boot,
                "reason": "candidate missing calibration diagnostics present in baseline",
            }
        elif cal_a.get("ece") is not None and cal_b.get("ece") is not None:
            ece_delta = float(cal_b["ece"]) - float(cal_a["ece"])
            ece_ok_flag = ece_delta <= float(max_ece_regression)
            ece_gate = {
                "passed": ece_ok_flag,
                "ece_a": cal_a["ece"],
                "ece_b": cal_b["ece"],
                "delta": ece_delta,
                "max_regression": float(max_ece_regression),
                "bootstrap": ece_boot,
            }
        else:
            ece_gate = {
                "passed": True,
                "ece_a": cal_a.get("ece"),
                "ece_b": cal_b.get("ece"),
                "delta": None,
                "max_regression": float(max_ece_regression),
                "bootstrap": ece_boot,
                "reason": "telemetry present with zero scorable words on at least one side",
            }
        if not ece_gate["passed"]:
            failure_reasons.append("calibration ECE regression failed")
    ece_ok = True if ece_gate is None else bool(ece_gate["passed"])

    nonspeech_ok = (ns_words_b <= ns_words_a and ns_words_b == 0) if nonspeech_idx else True
    if not nonspeech_ok:
        failure_reasons.append("nonspeech hallucinations present")

    adj_dup_a = int(sum(int(r["adjacent_duplicates"]) for r in sp_a))
    adj_dup_b = int(sum(int(r["adjacent_duplicates"]) for r in sp_b))
    adj_dup_delta = adj_dup_b - adj_dup_a
    adj_dup_count_tol = max(2, math.ceil(2.5 * math.sqrt(max(adj_dup_a, 1))))
    adj_dup_rate_b = (adj_dup_b / norm_ref_n) if norm_ref_n > 0 else 0.0
    adjacent_duplicates_ok = not (adj_dup_delta > adj_dup_count_tol and adj_dup_rate_b > 0.0025)
    adjacent_duplicates_gate = {
        "passed": adjacent_duplicates_ok,
        "baseline": adj_dup_a,
        "candidate": adj_dup_b,
        "delta": adj_dup_delta,
        "count_tolerance": adj_dup_count_tol,
        "candidate_rate": adj_dup_rate_b,
    }
    if not adjacent_duplicates_ok:
        failure_reasons.append(f"adjacent_duplicates regressed ({adj_dup_a} -> {adj_dup_b})")
    elif adj_dup_delta > 0:
        warnings.append(f"adjacent_duplicates +{adj_dup_delta} ({adj_dup_a} -> {adj_dup_b}) within tolerance")

    fillers_a = int(sum(int(r["leaked_fillers"]) for r in sp_a))
    fillers_b = int(sum(int(r["leaked_fillers"]) for r in sp_b))
    fillers_delta = fillers_b - fillers_a
    fillers_count_tol = max(2, math.ceil(2.5 * math.sqrt(max(fillers_a, 1))))
    fillers_rate_b = (fillers_b / norm_ref_n) if norm_ref_n > 0 else 0.0
    leaked_fillers_ok = not (fillers_delta > fillers_count_tol and fillers_rate_b > 0.0025)
    leaked_fillers_gate = {
        "passed": leaked_fillers_ok,
        "baseline": fillers_a,
        "candidate": fillers_b,
        "delta": fillers_delta,
        "count_tolerance": fillers_count_tol,
        "candidate_rate": fillers_rate_b,
    }
    if not leaked_fillers_ok:
        failure_reasons.append(f"leaked_fillers regressed ({fillers_a} -> {fillers_b})")
    elif fillers_delta > 0:
        warnings.append(f"leaked_fillers +{fillers_delta} ({fillers_a} -> {fillers_b}) within tolerance")

    gate_passed = (
        bool(wer_ni["passed"])
        and bool(open_asr_wer_ni["passed"])
        and latency_ok
        and protected_ok
        and punct_ok
        and ece_ok
        and nonspeech_ok
        and adjacent_duplicates_ok
        and leaked_fillers_ok
    )

    compact_metrics = {m_name: _strip_internal(m_val) for m_name, m_val in metrics.items()}
    compact_latency: dict[str, Any] | None = None
    if latency is not None:
        compact_latency = dict(latency)
        for sub_k in ("mean_ms", "p90_ms"):
            if isinstance(compact_latency.get(sub_k), dict):
                compact_latency[sub_k] = _strip_internal(compact_latency[sub_k])

    return {
        "label_a": label_a,
        "label_b": label_b,
        "alpha": alpha,
        "n_resamples": n_resamples,
        "shared_clips": len(shared_keys),
        "speech_clips": len(sp_a),
        "independent_clusters": metrics["norm_wer_pct"]["independent_clusters"],
        "nonspeech_clips": len(nonspeech_idx),
        "ref_words": {"raw": raw_ref_n, "norm": norm_ref_n, "open_asr": oasr_ref_n},
        "metrics": compact_metrics,
        "utterance_tests": {
            "mapsswe_norm_errors": mapsswe,
            "sentence_exact_match_mcnemar": exact_match_mcnemar,
        },
        "latency": compact_latency,
        "nonspeech": nonspeech,
        "fluency": {
            "adjacent_duplicates": {"baseline": adj_dup_a, "candidate": adj_dup_b, "delta": adj_dup_b - adj_dup_a},
            "leaked_fillers": {"baseline": fillers_a, "candidate": fillers_b, "delta": fillers_b - fillers_a},
        },
        "calibration": {
            "baseline": cal_a,
            "candidate": cal_b,
            "paired_ece_delta": ece_boot,
        },
        "slices": slices_raw,
        "language_slices": language_slices_raw,
        "power_analysis": {
            "paired_norm_wer": power_audit,
            "single_checkpoint_design_effect": single_suite_power,
        },
        "gate": {
            "passed": gate_passed,
            "norm_wer_non_inferiority": wer_ni,
            "open_asr_wer_non_inferiority": open_asr_wer_ni,
            "mean_lag_non_inferiority": lag_ni,
            "p90_lag_non_inferiority": p90_lag_ni,
            "latency_measurements_complete": latency_measurements_complete,
            "missing_candidate_latency_clips": missing_candidate_lat_clips[:10],
            "protected_slices_ok": protected_ok,
            "protected_slices": protected_results,
            "aligned_punct_f1_non_inferiority": punct_ni,
            "ece_gate": ece_gate,
            "nonspeech_zero_hallucinations": nonspeech_ok,
            "adjacent_duplicates_no_regression": adjacent_duplicates_gate,
            "leaked_fillers_no_regression": leaked_fillers_gate,
            "failure_reasons": failure_reasons,
            "warnings": warnings,
        },
        "top_utterance_drivers": utt_drivers[:10],
    }


def format_comparison_markdown(report: dict[str, Any]) -> str:
    """Formats a human-readable statistical comparison table from compare_scored_items."""
    def _f(v: float | None, d: int = 2, suffix: str = "") -> str:
        return "n/a" if v is None else f"{v:.{d}f}{suffix}"

    def _sd(v: float | None, d: int = 2, suffix: str = "") -> str:
        return "n/a" if v is None else f"{v:+.{d}f}{suffix}"

    def _ci(ci: list[float | None], d: int = 2, suffix: str = "") -> str:
        if not ci or ci[0] is None or ci[1] is None:
            return "n/a"
        return f"[{ci[0]:+.{d}f}{suffix}, {ci[1]:+.{d}f}{suffix}]"

    lines = [
        f"\n=== Paired Statistical Comparison: {report['label_a']} (A) vs {report['label_b']} (B) "
        f"| Speech Clips: {report['speech_clips']} | NonSpeech: {report['nonspeech_clips']} "
        f"| Gate: {'PASS' if report['gate']['passed'] else 'FAIL'} ===",
        f"| Metric | N | A | B | Delta (B - A) | {100 * (1 - report['alpha']):g}% BCa CI (p90: percentile) | p |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    metric_labels = (
        ("raw_wer_pct", "Raw WER %", "%"),
        ("norm_wer_pct", "Norm WER %", "%"),
        ("open_asr_wer_pct", "OpenASR WER %", "%"),
        ("norm_cer_pct", "Norm CER %", "%"),
        ("tech_recall_pct", "Tech Recall %", "%"),
        ("punct_f1_pct", "Bag PunctF1 (diag)", ""),
        ("aligned_punct_f1_pct", "Aligned PunctF1", ""),
        ("question_f1_pct", "Question '?' F1", ""),
    )
    visible_metrics = [
        (k, title, suf, report["metrics"][k])
        for k, title, suf in metric_labels
        if report["metrics"][k]["estimate_a"] is not None
    ]
    holm_pvals = st.holm_bonferroni([m["p_value"] for _, _, _, m in visible_metrics])
    for (_, title, suf, m), holm_p in zip(visible_metrics, holm_pvals, strict=True):
        n_cell = str(m["ref_words"]) if m.get("ref_words") is not None else "-"
        sig = holm_p is not None and holm_p < report["alpha"]
        p_tag = f"{m['p_value']:.4f}{'*' if sig else ''}" if m["p_value"] is not None else "n/a"
        lines.append(
            f"| {title} | {n_cell} | {_f(m['estimate_a'], 2, suf)} | {_f(m['estimate_b'], 2, suf)} | "
            f"{_sd(m['delta'], 2, suf)} | {_ci(m['ci_bca'], 2, suf)} | {p_tag} |"
        )

    lat = report.get("latency")
    if lat and lat.get("mean_ms") and lat["mean_ms"]["estimate_a"] is not None:
        mm = lat["mean_ms"]
        pm = lat["p90_ms"]
        lines.append(
            f"| Live Mean Lag | - | {_f(mm['estimate_a'], 1, ' ms')} | {_f(mm['estimate_b'], 1, ' ms')} | "
            f"{_sd(mm['delta'], 1, ' ms')} | {_ci(mm['ci_bca'], 1, ' ms')} | {_f(mm['p_value'], 4)} |"
        )
        lines.append(
            f"| Live p90 Lag | - | {_f(pm['estimate_a'], 1, ' ms')} | {_f(pm['estimate_b'], 1, ' ms')} | "
            f"{_sd(pm['delta'], 1, ' ms')} | {_ci(pm['ci_percentile'], 1, ' ms')} | {_f(pm['p_value'], 4)} |"
        )

    ut = report["utterance_tests"]["mapsswe_norm_errors"]
    mc = report["utterance_tests"]["sentence_exact_match_mcnemar"]
    if ut and mc:
        lines.append(
            f"  [Utterance Tests] MAPSSWE: B_better={ut['candidate_better']}, B_worse={ut['candidate_worse']}, "
            f"ties={ut['ties']} (Wilcoxon p={_f(ut['wilcoxon_p_value'], 4)}, "
            f"Sign p={_f(ut['sign_test_p_value'], 4)}) | "
            f"Exact-Sentence McNemar: {_f(mc['rate_a_pct'])}% -> {_f(mc['rate_b_pct'])}% "
            f"(mid-p={_f(mc['mid_p_value'], 4)})"
        )

    pa = report["power_analysis"]["paired_norm_wer"]
    de = report["power_analysis"]["single_checkpoint_design_effect"]
    if pa.get("mde") is not None:
        req = pa["required_utterances"]
        lines.append(
            f"  [Power & MDE (80% @ alpha={report['alpha']})] Paired Norm-WER MDE = +/-{pa['mde']:.2f} pp "
            f"(SE={pa['se']:.2f} pp, intra-clip design_effect={de.get('design_effect')}x); "
            f"clusters needed for +/-0.25/0.50/1.00 pp: {req.get('0.25')}/{req.get('0.50')}/{req.get('1.00')}"
        )

    cal_a, cal_b = report["calibration"]["baseline"], report["calibration"]["candidate"]
    ece_boot = report["calibration"].get("paired_ece_delta")
    if cal_a.get("ece") is not None or cal_b.get("ece") is not None:
        ece_ci_note = ""
        if isinstance(ece_boot, dict) and ece_boot.get("inference_available"):
            ece_ci_note = (
                f" (delta={_sd(ece_boot.get('delta'), 4)}, "
                f"CI={_ci(ece_boot.get('ci_percentile') or [None, None], 4)}, "
                f"p={_f(ece_boot.get('p_value'), 4)})"
            )
        lines.append(
            f"  [Calibration] ECE: {_f(cal_a.get('ece'), 4)} -> {_f(cal_b.get('ece'), 4)}{ece_ci_note} | "
            f"Brier: {_f(cal_a.get('brier'), 5)} -> {_f(cal_b.get('brier'), 5)} | "
            f"AURC: {_f(cal_a.get('aurc'), 5)} -> {_f(cal_b.get('aurc'), 5)} | "
            f"tau*(empirical risk <=2%, pointwise upper bound <=5%): {cal_b.get('recommended_fast_confidence')} "
            f"({cal_b.get('fast_commit_coverage_pct')}% cov)"
        )

    for heading, slice_rows in (
        ("Slices with Benjamini-Hochberg FDR", report["slices"]),
        ("Language Slices with Benjamini-Hochberg FDR", report.get("language_slices") or []),
    ):
        if slice_rows:
            lines.append(f"  [{heading}]")
            lines.append(
                "  | Slice | Clips | RefW raw/norm/open | RawWER A/B | NormWER A | NormWER B | OpenASR A/B | "
                "Delta | raw p | BH q | Holm p |"
            )
            lines.append("  |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for s in slice_rows:
                if s["norm_wer_a_pct"] is None:
                    continue
                raw_pair = f"{_f(s.get('wer_a_pct'), 2, '%')}/{_f(s.get('wer_b_pct'), 2, '%')}"
                oasr_pair = f"{_f(s.get('open_asr_wer_a_pct'), 2, '%')}/{_f(s.get('open_asr_wer_b_pct'), 2, '%')}"
                lines.append(
                    f"  | {s['slice']} | {s['n_utterances']} | "
                    f"{s['ref_words']}/{s['norm_ref_words']}/{s['open_asr_ref_words']} | {raw_pair} | "
                    f"{_f(s['norm_wer_a_pct'], 2, '%')} | {_f(s['norm_wer_b_pct'], 2, '%')} | {oasr_pair} | "
                    f"{_sd(s['delta_pct'], 2, '%')} | "
                    f"{_f(s['p_value'], 4)} | {_f(s['bh_q_value'], 4)} | {_f(s['holm_p_value'], 4)} |"
                )

    fluency = report.get("fluency")
    if isinstance(fluency, dict):
        ad = fluency.get("adjacent_duplicates") or {}
        lf = fluency.get("leaked_fillers") or {}
        lines.append(
            f"  [Fluency] Adjacent duplicates: {ad.get('baseline', 0)} -> {ad.get('candidate', 0)} | "
            f"Leaked fillers: {lf.get('baseline', 0)} -> {lf.get('candidate', 0)}"
        )

    gate_warnings = report["gate"].get("warnings") or []
    if gate_warnings:
        lines.append(f"  [Gate Warnings] {'; '.join(gate_warnings)}")
    failures = report["gate"].get("failure_reasons") or []
    if failures:
        lines.append(f"  [Gate Failures] {'; '.join(failures)}")

    return "\n".join(lines)


def add_compare_arguments(parser: argparse.ArgumentParser) -> None:
    """Registers CLI arguments for ane-weights eval compare."""
    parser.add_argument("--a", required=True, help="Baseline eval JSON path.")
    parser.add_argument(
        "--b", required=True, help="Candidate eval JSON path (may equal --a with different --config-*)."
    )
    parser.add_argument("--config-a", default=None, help="Config key in --a (e.g. cohere-coreml:q4:live).")
    parser.add_argument("--config-b", default=None, help="Config key in --b (e.g. cohere-coreml:q4:live).")
    parser.add_argument("--alpha", type=float, default=0.05, help="Two-sided significance level (default: 0.05).")
    parser.add_argument("--resamples", type=int, default=10000, help="Bootstrap resamples (default: 10000).")
    parser.add_argument("--seed", type=int, default=20261208, help="Deterministic RNG seed.")
    parser.add_argument(
        "--allow-intersection",
        action="store_true",
        help="Compare shared clip intersection when reports differ in clip lists.",
    )
    parser.add_argument(
        "--max-norm-wer-margin",
        type=float,
        default=0.50,
        help="Non-inferiority upper margin on Norm WER delta in percentage points (default: 0.50).",
    )
    parser.add_argument(
        "--max-lag-margin-ms",
        type=float,
        default=25.0,
        help="Non-inferiority upper margin on mean live lag delta in ms (default: 25.0).",
    )
    parser.add_argument(
        "--gate",
        action="store_true",
        help="Exit with code 1 if candidate fails non-inferiority or non-speech zero-hallucination gate.",
    )
    parser.add_argument("--json", default=None, help="Optional output JSON path for full statistical report.")


def run_compare_args(args: argparse.Namespace) -> int:
    """CLI entrypoint for ane-weights eval compare."""
    path_a = Path(args.a).expanduser().resolve()
    path_b = Path(args.b).expanduser().resolve()
    raw_a = json.loads(path_a.read_text(encoding="utf-8"))
    raw_b = json.loads(path_b.read_text(encoding="utf-8"))
    key_a, items_a = extract_scored_items(raw_a, args.config_a)
    key_b, items_b = extract_scored_items(raw_b, args.config_b)
    label_a = f"{path_a.stem}:{key_a}"
    label_b = f"{path_b.stem}:{key_b}"

    report = compare_scored_items(
        items_a,
        items_b,
        label_a=label_a,
        label_b=label_b,
        alpha=args.alpha,
        n_resamples=args.resamples,
        seed=args.seed,
        allow_intersection=args.allow_intersection,
        max_norm_wer_margin_pct=args.max_norm_wer_margin,
        max_lag_margin_ms=args.max_lag_margin_ms,
    )
    print(format_comparison_markdown(report))
    if args.json:
        out_p = Path(args.json).expanduser().resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved statistical comparison JSON -> {out_p}")
    return 0 if (not args.gate or report["gate"]["passed"]) else 1


__all__ = [
    "CLI_DESCRIPTION",
    "add_compare_arguments",
    "compare_scored_items",
    "format_comparison_markdown",
    "run_compare_args",
]
