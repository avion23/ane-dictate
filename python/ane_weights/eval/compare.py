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
from pathlib import Path
from typing import Any

import numpy as np

from ane_weights import asr_metrics as am
from ane_weights import statistics as st

CLI_DESCRIPTION = "Paired non-parametric statistical comparison, BH-FDR slice audit & power analysis across eval JSONs"


def _extract_scored_items(payload: Any, config_key: str | None = None) -> tuple[str, list[dict[str, Any]]]:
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


def _clip_key(item: dict[str, Any], index: int) -> str:
    if item.get("id"):
        return f"{item.get('category', 'cat')}::{item['id']}"
    if item.get("wav"):
        return f"{item.get('category', 'cat')}::{Path(str(item['wav'])).name}"
    return f"{item.get('category', 'cat')}::idx_{index:04d}"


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


def _refresh_item_metrics(item: dict[str, Any]) -> dict[str, Any]:
    """Re-scores a row through canonical diacritic-preserving `asr_metrics.score_row(..., language=)`."""
    ref_text = str(item.get("ref", ""))
    hyp_text = str(item.get("hyp", item.get("text", "")))
    lang = str(item.get("language") or item.get("lang") or "en").strip() or "en"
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


def _calibration_from_items(items: list[dict[str, Any]]) -> dict[str, Any]:
    confs: list[float] = []
    hits: list[bool] = []
    has_word_level = False
    for it in items:
        wc = it.get("scored_word_confs")
        wh = it.get("scored_word_hits")
        if isinstance(wc, list) and isinstance(wh, list) and len(wc) == len(wh) and wc:
            has_word_level = True
            confs.extend(float(c) for c in wc)
            hits.extend(bool(h) for h in wh)
    if has_word_level:
        return st.calibration_diagnostics(confs, hits)

    pooled = [[0.0, 0.0, 0.0] for _ in range(am.CALIBRATION_BINS)]
    any_bins = False
    for it in items:
        for cell, add in zip(pooled, it.get("calibration_bins") or (), strict=False):
            any_bins = True
            cell[0] += float(add[0])
            cell[1] += float(add[1])
            cell[2] += float(add[2])
    return st.calibration_diagnostics_from_bins(pooled) if any_bins else {"n_words": 0, "ece": None}


def _keyed_items(items: list[dict[str, Any]], label: str) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for i, it in enumerate(items):
        key = _clip_key(it, i)
        if key in out:
            raise ValueError(f"Duplicate clip key {key!r} in {label!r}")
        out[key] = it
    return out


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
) -> dict[str, Any]:
    """Runs the full paired statistical comparison suite across two lists of scored utterances."""
    refreshed_a = [_refresh_item_metrics(it) for it in items_a]
    refreshed_b = [_refresh_item_metrics(it) for it in items_b]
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
    shared_keys = [k for k in map_a if k in map_b]
    if not shared_keys:
        raise ValueError("Zero shared clips between baseline and candidate reports")

    paired_a = [map_a[k] for k in shared_keys]
    paired_b = [map_b[k] for k in shared_keys]
    for key, a, b in zip(shared_keys, paired_a, paired_b, strict=True):
        for field in ("ref_words", "norm_ref_words", "open_asr_ref_words"):
            if int(a[field]) != int(b[field]):
                raise ValueError(
                    f"Reference length mismatch for {key!r} ({field}): "
                    f"{label_a!r} has {int(a[field])}, {label_b!r} has {int(b[field])}"
                )

    speech_idx = [i for i, a in enumerate(paired_a) if int(a["ref_words"]) > 0 or int(a["norm_ref_words"]) > 0]
    nonspeech_idx = [i for i, a in enumerate(paired_a) if int(a["ref_words"]) == 0 and int(a["norm_ref_words"]) == 0]

    sp_keys = [shared_keys[i] for i in speech_idx]
    sp_a = [paired_a[i] for i in speech_idx]
    sp_b = [paired_b[i] for i in speech_idx]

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

    metrics: dict[str, Any] = {
        "raw_wer_pct": {
            "ref_words": raw_ref_n,
            **st.paired_ratio_bootstrap(
                raw_err_a, raw_ref_a, raw_err_b, raw_ref_b, alpha=alpha, n_resamples=n_resamples, seed=seed
            ),
        },
        "norm_wer_pct": {
            "ref_words": norm_ref_n,
            **st.paired_ratio_bootstrap(
                norm_err_a, norm_ref_a, norm_err_b, norm_ref_b, alpha=alpha, n_resamples=n_resamples, seed=seed + 10
            ),
        },
        "open_asr_wer_pct": {
            "ref_words": oasr_ref_n,
            **st.paired_ratio_bootstrap(
                oasr_err_a, oasr_ref_a, oasr_err_b, oasr_ref_b, alpha=alpha, n_resamples=n_resamples, seed=seed + 15
            ),
        },
        "norm_cer_pct": st.paired_ratio_bootstrap(
            _arr(sp_a, "norm_char_errors"),
            _arr(sp_a, "norm_ref_chars"),
            _arr(sp_b, "norm_char_errors"),
            _arr(sp_b, "norm_ref_chars"),
            alpha=alpha,
            n_resamples=n_resamples,
            seed=seed + 20,
        ),
        "tech_recall_pct": st.paired_ratio_bootstrap(
            _arr(sp_a, "tech_hit"),
            _arr(sp_a, "tech_ref"),
            _arr(sp_b, "tech_hit"),
            _arr(sp_b, "tech_ref"),
            alpha=alpha,
            n_resamples=n_resamples,
            seed=seed + 30,
        ),
        "punct_f1_pct": st.paired_ratio_bootstrap(
            2.0 * _arr(sp_a, "punct_tp"),
            _arr(sp_a, "punct_ref") + _arr(sp_a, "punct_hyp"),
            2.0 * _arr(sp_b, "punct_tp"),
            _arr(sp_b, "punct_ref") + _arr(sp_b, "punct_hyp"),
            alpha=alpha,
            n_resamples=n_resamples,
            seed=seed + 40,
        ),
        "aligned_punct_f1_pct": st.paired_ratio_bootstrap(
            2.0 * _arr(sp_a, "aligned_punct_tp"),
            _arr(sp_a, "aligned_punct_ref") + _arr(sp_a, "aligned_punct_hyp"),
            2.0 * _arr(sp_b, "aligned_punct_tp"),
            _arr(sp_b, "aligned_punct_ref") + _arr(sp_b, "aligned_punct_hyp"),
            alpha=alpha,
            n_resamples=n_resamples,
            seed=seed + 50,
        ),
        "question_f1_pct": st.paired_ratio_bootstrap(
            2.0 * _arr(sp_a, "question_tp"),
            _arr(sp_a, "question_ref") + _arr(sp_a, "question_hyp"),
            2.0 * _arr(sp_b, "question_tp"),
            _arr(sp_b, "question_ref") + _arr(sp_b, "question_hyp"),
            alpha=alpha,
            n_resamples=n_resamples,
            seed=seed + 60,
        ),
    }

    mapsswe = st.paired_utterance_error_tests(norm_err_a, norm_err_b) if sp_a else None
    exact_match_mcnemar = (
        st.exact_mcnemar_test([e == 0 for e in norm_err_a], [e == 0 for e in norm_err_b]) if sp_a else None
    )

    lags_a_clusters: list[list[float]] = []
    lags_b_clusters: list[list[float]] = []
    for ra, rb in zip(sp_a, sp_b, strict=True):
        la = ra.get("commit_lags_ms")
        lb = rb.get("commit_lags_ms")
        if isinstance(la, list) and isinstance(lb, list) and la and lb:
            lags_a_clusters.append([float(x) for x in la if x is not None])
            lags_b_clusters.append([float(x) for x in lb if x is not None])
        elif ra.get("mean_commit_lag_ms") is not None and rb.get("mean_commit_lag_ms") is not None:
            lags_a_clusters.append([float(ra["mean_commit_lag_ms"])])
            lags_b_clusters.append([float(rb["mean_commit_lag_ms"])])
    latency = (
        st.paired_latency_test(lags_a_clusters, lags_b_clusters, alpha=alpha, n_resamples=n_resamples, seed=seed + 70)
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

    cat_names = list(dict.fromkeys(str(r.get("category", "uncategorized")) for r in sp_a))
    slices_raw: list[dict[str, Any]] = []
    slice_pvals: list[float | None] = []
    for c_idx, cat in enumerate(cat_names):
        c_pos = [i for i, r in enumerate(sp_a) if str(r.get("category", "uncategorized")) == cat]
        boot_c = st.paired_ratio_bootstrap(
            norm_err_a[c_pos],
            norm_ref_a[c_pos],
            norm_err_b[c_pos],
            norm_ref_b[c_pos],
            alpha=alpha,
            n_resamples=min(n_resamples, 5000),
            seed=seed + 100 + c_idx,
        )
        raw_ref_c = int(np.sum(raw_ref_a[c_pos]))
        norm_ref_c = int(np.sum(norm_ref_a[c_pos]))
        oasr_ref_c = int(np.sum(oasr_ref_a[c_pos]))
        p_c = boot_c["p_value"]
        slice_pvals.append(p_c)
        slices_raw.append(
            {
                "slice": cat,
                "n_utterances": len(c_pos),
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

    bh_q = st.benjamini_hochberg_fdr(slice_pvals)
    holm_p = st.holm_bonferroni(slice_pvals)
    for row_s, q_v, h_v in zip(slices_raw, bh_q, holm_p, strict=True):
        row_s["bh_q_value"] = q_v
        row_s["holm_p_value"] = h_v

    power_audit = st.minimum_detectable_effect(
        norm_err_a, norm_ref_a, norm_err_b, norm_ref_b, alpha=alpha, power=0.80
    )
    single_suite_power = st.minimum_detectable_effect(norm_err_a, norm_ref_a, alpha=alpha, power=0.80)

    influences = metrics["norm_wer_pct"].get("jackknife_influence") or []
    utt_drivers: list[dict[str, Any]] = []
    for k_name, ra, rb, ea, eb, inf in zip(sp_keys, sp_a, sp_b, norm_err_a, norm_err_b, influences, strict=False):
        if ea != eb or abs(float(inf)) > 1e-6:
            utt_drivers.append(
                {
                    "clip": k_name,
                    "norm_errors_a": int(ea),
                    "norm_errors_b": int(eb),
                    "delta_errors": int(eb - ea),
                    "jackknife_influence_pct": round(float(inf), 4),
                    "ref": ra["ref"],
                    "hyp_a": ra["hyp"],
                    "hyp_b": rb["hyp"],
                }
            )
    utt_drivers.sort(key=lambda d: (abs(d["delta_errors"]), abs(d["jackknife_influence_pct"])), reverse=True)

    wer_ni = st.tost_non_inferiority(
        metrics["norm_wer_pct"], margin=max_norm_wer_margin_pct, higher_is_better=False, alpha=alpha
    )
    lag_ni = (
        st.tost_non_inferiority(
            latency["mean_ms"], margin=max_lag_margin_ms, higher_is_better=False, alpha=alpha
        )
        if (latency and latency.get("mean_ms"))
        else None
    )
    nonspeech_ok = (ns_words_b <= ns_words_a and ns_words_b == 0) if nonspeech_idx else True
    gate_passed = bool(wer_ni["passed"]) and (True if lag_ni is None else bool(lag_ni["passed"])) and nonspeech_ok

    compact_metrics = {
        m_name: {k: v for k, v in m_val.items() if k != "jackknife_influence"}
        for m_name, m_val in metrics.items()
    }
    if latency and isinstance(latency.get("mean_ms"), dict):
        latency["mean_ms"] = {k: v for k, v in latency["mean_ms"].items() if k != "jackknife_influence"}

    return {
        "label_a": label_a,
        "label_b": label_b,
        "alpha": alpha,
        "n_resamples": n_resamples,
        "shared_clips": len(shared_keys),
        "speech_clips": len(sp_a),
        "nonspeech_clips": len(nonspeech_idx),
        "ref_words": {"raw": raw_ref_n, "norm": norm_ref_n, "open_asr": oasr_ref_n},
        "metrics": compact_metrics,
        "utterance_tests": {
            "mapsswe_norm_errors": mapsswe,
            "sentence_exact_match_mcnemar": exact_match_mcnemar,
        },
        "latency": latency,
        "nonspeech": nonspeech,
        "calibration": {
            "baseline": _calibration_from_items(sp_a),
            "candidate": _calibration_from_items(sp_b),
        },
        "slices": slices_raw,
        "power_analysis": {
            "paired_norm_wer": power_audit,
            "single_checkpoint_design_effect": single_suite_power,
        },
        "gate": {
            "passed": gate_passed,
            "norm_wer_non_inferiority": wer_ni,
            "mean_lag_non_inferiority": lag_ni,
            "nonspeech_zero_hallucinations": nonspeech_ok,
        },
        "top_utterance_drivers": utt_drivers[:10],
    }


def format_comparison_markdown(report: dict[str, Any]) -> str:
    """Formats a human-readable statistical comparison table from compare_scored_items."""
    def _f(v: float | None, d: int = 2, suffix: str = "") -> str:
        return "n/a" if v is None else f"{v:.{d}f}{suffix}"

    def _ci(ci: list[float | None], d: int = 2, suffix: str = "") -> str:
        if not ci or ci[0] is None or ci[1] is None:
            return "n/a"
        return f"[{ci[0]:+.{d}f}{suffix}, {ci[1]:+.{d}f}{suffix}]"

    lines = [
        f"\n=== Paired Statistical Comparison: {report['label_a']} (A) vs {report['label_b']} (B) "
        f"| Speech Clips: {report['speech_clips']} | NonSpeech: {report['nonspeech_clips']} "
        f"| Gate: {'PASS' if report['gate']['passed'] else 'FAIL'} ===",
        "| Metric | N | A | B | Delta (B - A) | 95% BCa CI | Sign-Flip p |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    metric_labels = (
        ("raw_wer_pct", "Raw WER %", "%"),
        ("norm_wer_pct", "Norm WER %", "%"),
        ("open_asr_wer_pct", "OpenASR WER %", "%"),
        ("norm_cer_pct", "Norm CER %", "%"),
        ("tech_recall_pct", "Tech Recall %", "%"),
        ("punct_f1_pct", "Bag PunctF1", ""),
        ("aligned_punct_f1_pct", "Aligned PunctF1", ""),
        ("question_f1_pct", "Question '?' F1", ""),
    )
    for key, title, suf in metric_labels:
        m = report["metrics"][key]
        if m["estimate_a"] is None:
            continue
        n_cell = str(m["ref_words"]) if m.get("ref_words") is not None else "-"
        p_tag = (
            f"{m['p_value']:.4f}{'*' if m['p_value'] < report['alpha'] else ''}"
            if m["p_value"] is not None
            else "n/a"
        )
        lines.append(
            f"| {title} | {n_cell} | {_f(m['estimate_a'], 2, suf)} | {_f(m['estimate_b'], 2, suf)} | "
            f"{m['delta']:+.2f}{suf} | {_ci(m['ci_bca'], 2, suf)} | {p_tag} |"
        )

    lat = report.get("latency")
    if lat and lat.get("mean_ms") and lat["mean_ms"]["estimate_a"] is not None:
        mm = lat["mean_ms"]
        pm = lat["p90_ms"]
        lines.append(
            f"| Live Mean Lag | - | {_f(mm['estimate_a'], 1, ' ms')} | {_f(mm['estimate_b'], 1, ' ms')} | "
            f"{mm['delta']:+.1f} ms | {_ci(mm['ci_bca'], 1, ' ms')} | {mm['p_value']:.4f} |"
        )
        lines.append(
            f"| Live p90 Lag | - | {_f(pm['estimate_a'], 1, ' ms')} | {_f(pm['estimate_b'], 1, ' ms')} | "
            f"{pm['delta']:+.1f} ms | {_ci(pm['ci_percentile'], 1, ' ms')} | {pm['p_value']:.4f} |"
        )

    ut = report["utterance_tests"]["mapsswe_norm_errors"]
    mc = report["utterance_tests"]["sentence_exact_match_mcnemar"]
    if ut and mc:
        lines.append(
            f"  [Utterance Tests] MAPSSWE: B_better={ut['candidate_better']}, B_worse={ut['candidate_worse']}, "
            f"ties={ut['ties']} (Wilcoxon p={ut['wilcoxon_p_value']:.4f}, Sign p={ut['sign_test_p_value']:.4f}) | "
            f"Exact-Sentence McNemar: {_f(mc['rate_a_pct'])}% -> {_f(mc['rate_b_pct'])}% "
            f"(mid-p={mc['mid_p_value']:.4f})"
        )

    pa = report["power_analysis"]["paired_norm_wer"]
    de = report["power_analysis"]["single_checkpoint_design_effect"]
    if pa.get("mde") is not None:
        req = pa["required_utterances"]
        lines.append(
            f"  [Power & MDE (80% @ alpha={report['alpha']})] Paired Norm-WER MDE = +/-{pa['mde']:.2f} pp "
            f"(SE={pa['se']:.2f} pp, intra-clip design_effect={de.get('design_effect')}x); "
            f"clips needed for +/-0.25/0.50/1.00 pp: {req.get('0.25')}/{req.get('0.50')}/{req.get('1.00')}"
        )

    cal_a, cal_b = report["calibration"]["baseline"], report["calibration"]["candidate"]
    if cal_a.get("ece") is not None or cal_b.get("ece") is not None:
        lines.append(
            f"  [Calibration] ECE: {_f(cal_a.get('ece'), 4)} -> {_f(cal_b.get('ece'), 4)} | "
            f"Brier: {_f(cal_a.get('brier'), 5)} -> {_f(cal_b.get('brier'), 5)} | "
            f"AURC: {_f(cal_a.get('aurc'), 5)} -> {_f(cal_b.get('aurc'), 5)} | "
            f"tau*(<=2% risk): {cal_b.get('recommended_fast_confidence')} "
            f"({cal_b.get('fast_commit_coverage_pct')}% cov)"
        )

    if report["slices"]:
        lines.append("  [Slices with Benjamini-Hochberg FDR]")
        lines.append(
            "  | Slice | Clips | RefW | RawWER A/B | NormWER A | NormWER B | OpenASR A/B | "
            "Delta | raw p | BH q | Holm p |"
        )
        lines.append("  |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for s in report["slices"]:
            if s["norm_wer_a_pct"] is None:
                continue
            raw_pair = f"{_f(s.get('wer_a_pct'), 2, '%')}/{_f(s.get('wer_b_pct'), 2, '%')}"
            oasr_pair = f"{_f(s.get('open_asr_wer_a_pct'), 2, '%')}/{_f(s.get('open_asr_wer_b_pct'), 2, '%')}"
            lines.append(
                f"  | {s['slice']} | {s['n_utterances']} | {s['norm_ref_words']} | {raw_pair} | "
                f"{s['norm_wer_a_pct']:.2f}% | {s['norm_wer_b_pct']:.2f}% | {oasr_pair} | {s['delta_pct']:+.2f}% | "
                f"{_f(s['p_value'], 4)} | {_f(s['bh_q_value'], 4)} | {_f(s['holm_p_value'], 4)} |"
            )

    return "\n".join(lines)


def add_compare_arguments(parser: argparse.ArgumentParser) -> None:
    """Registers CLI arguments for ane-weights eval compare."""
    parser.add_argument("--a", required=True, help="Baseline eval JSON path.")
    parser.add_argument(
        "--b", required=True, help="Candidate eval JSON path (may equal --a with different --config-*)."
    )
    parser.add_argument("--config-a", default=None, help="Config key in --a (e.g. parakeet-coreml:q4:live).")
    parser.add_argument("--config-b", default=None, help="Config key in --b (e.g. parakeet-coreml:q4:live).")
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
    key_a, items_a = _extract_scored_items(raw_a, args.config_a)
    key_b, items_b = _extract_scored_items(raw_b, args.config_b)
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
