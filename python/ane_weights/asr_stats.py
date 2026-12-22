"""ASR statistical uncertainty helpers (Wilson intervals, MDE, paired cluster bootstrap, exact sign test)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.stats import binomtest

from ane_weights.asr_text_norm import resolve_item_language

WILSON_Z95 = 1.959963984540054  # the 97.5 % quantile of the standard normal distribution
MDE_REFERENCE_WER = 0.03
_BOOTSTRAP_CHUNK = 256  # replicates drawn at once: bounds the index matrix at 256 x utterances
# metric of `paired_wer_bootstrap` -> (substitutions, deletions, insertions, reference words) keys of a scored row
_WER_METRIC_KEYS: dict[str, tuple[str, str, str, str]] = {
    "raw": ("sub", "del", "ins", "ref_words"),
    "norm": ("norm_sub", "norm_del", "norm_ins", "norm_ref_words"),
    "open_asr": ("open_asr_sub", "open_asr_del", "open_asr_ins", "open_asr_ref_words"),
}
CLUSTER_FIELDS: tuple[str, ...] = ("cluster_id", "source_id", "speaker_id", "speaker")
AUDIO_HASH_FIELDS: tuple[str, ...] = ("wav_sha256", "audio_sha256", "audio_hash")


def wilson_interval_pct(k: int, n: int, *, z: float = WILSON_Z95) -> tuple[float, float] | None:
    """Wilson score interval, in percent, of a proportion with `k` events in `n` trials; None without trials.

    (p + z^2/2n -+ z sqrt(p(1-p)/n + z^2/4n^2)) / (1 + z^2/n) with p = k/n: unlike the normal approximation
    it stays inside [0, 100] and has a positive width at k = 0, where "0 errors in 17 words" still allows 18 %.
    The default z gives the 95 % interval.
    """
    if n <= 0:
        return None
    if not 0 <= k <= n:
        raise ValueError(f"wilson_interval_pct needs 0 <= k <= n, got k={k}, n={n}")
    if not (math.isfinite(z) and z > 0.0):
        raise ValueError(f"wilson_interval_pct needs a finite z > 0, got {z}")
    p = k / n
    z2n = z * z / n
    centre = p + z2n / 2.0
    half = z * math.sqrt(p * (1.0 - p) / n + z2n / (4.0 * n))
    scale = 100.0 / (1.0 + z2n)
    # At k = 0 and k = n the bounds are 0 and 100 exactly; the closed form only reaches them up to rounding.
    low = 0.0 if k == 0 else max(0.0, scale * (centre - half))
    high = 100.0 if k == n else min(100.0, scale * (centre + half))
    return low, high


def min_detectable_wer_delta_pct(ref_words: int) -> dict[str, float] | None:
    """How small a WER change `ref_words` reference words can show at all; None without words.

    ``one_word_quantum_pct`` is the step of the WER itself: one word error more or less moves it by 100 / N, so no
    smaller difference exists on this denominator. ``mde95_at_3pct_wer`` is the 95 % half-width of the difference
    of two WERs near 3 % if words erred independently, z sqrt(2 p (1 - p) / N) in points: differences below it are
    within sampling noise of two unpaired runs. `paired_wer_bootstrap` gives the sharper, paired answer.
    """
    if ref_words <= 0:
        return None
    p = MDE_REFERENCE_WER
    return {
        "one_word_quantum_pct": 100.0 / ref_words,
        "mde95_at_3pct_wer": 100.0 * WILSON_Z95 * math.sqrt(2.0 * p * (1.0 - p) / ref_words),
    }


def paired_cluster_id(a: dict[str, Any], b: dict[str, Any], clip_key: str) -> str:
    """Resolves shared speaker/source/cluster identifier for correlated utterance aggregation."""
    hashes = {row[hk] for row in (a, b) for hk in AUDIO_HASH_FIELDS if row.get(hk)}
    if len(hashes) > 1:
        raise ValueError(f"Audio hash mismatch for {clip_key!r}")
    for field in CLUSTER_FIELDS:
        va = a.get(field)
        vb = b.get(field)
        sa = str(va).strip() if va is not None and str(va).strip() else None
        sb = str(vb).strip() if vb is not None and str(vb).strip() else None
        if sa is not None and sb is not None and sa != sb:
            raise ValueError(f"Cluster identifier mismatch for {clip_key!r} ({field}): {sa!r} vs {sb!r}")
        if sa is not None or sb is not None:
            return f"{field}:{sa or sb}"
    return clip_key


def _pair_key(row: dict[str, Any]) -> str:
    """What identifies the utterance of a scored row across two runs: category and name, else the WAV path."""
    if row.get("name") is not None:
        return f"{row.get('category', '')}/{row['name']}"
    if row.get("wav") is None:
        raise ValueError("a row to pair needs a 'name' or a 'wav'")
    return str(row["wav"])


def _keyed(rows: Sequence[dict[str, Any]], what: str) -> dict[str, dict[str, Any]]:
    keyed: dict[str, dict[str, Any]] = {}
    for row in rows:
        key = _pair_key(row)
        if key in keyed:
            raise ValueError(f"{what} rows contain {key!r} twice")
        keyed[key] = row
    return keyed


def sign_test_p_value(wins: int, losses: int) -> float:
    """Exact two-sided binomial sign test of wins against losses under p = 1/2 (ties left out); 1.0 without either."""
    if wins < 0 or losses < 0:
        raise ValueError(f"sign test needs non-negative counts, got {wins} and {losses}")
    n = wins + losses
    if n == 0:
        return 1.0
    return float(binomtest(min(wins, losses), n, p=0.5).pvalue)


def paired_wer_bootstrap(
    baseline_rows: Sequence[dict[str, Any]],
    candidate_rows: Sequence[dict[str, Any]],
    *,
    metric: str = "norm",
    n_boot: int = 2000,
    seed: int = 20261208,
) -> dict[str, Any]:
    """Whether the candidate's WER differs from the baseline's on the same utterances, with its uncertainty.

    Rows (of `score_row`) are paired by category and name, else by WAV path; both runs must hold the same
    utterances with the same reference length. Utterances without reference words are left out (no WER is
    defined on them) and counted in ``excluded_empty_reference``. ``delta_wer_pct`` = candidate - baseline of the
    pooled WER (errors summed over reference words summed), so negative is an improvement.

    The interval is the percentile bootstrap over utterances (Bisani & Ney 2004): `n_boot` resamples of the
    utterance set with replacement, each giving the pooled delta of its draw; words within an utterance err
    together, so resampling words would understate the variance. It is deterministic in `seed`.
    ``prob_improved`` is the share of resamples with a negative delta, ``statistically_significant_95`` whether the
    95 % interval excludes zero. ``wins`` / ``losses`` / ``ties`` count utterances with fewer / more / as many
    errors, and ``sign_test_p_value`` is the exact two-sided binomial test of wins against losses.
    O(n_boot * utterances) time, at most 64 resamples in memory at once.
    """
    if metric not in _WER_METRIC_KEYS:
        raise ValueError(f"unknown metric {metric!r}: expected one of {tuple(_WER_METRIC_KEYS)}")
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}")
    sub_key, del_key, ins_key, ref_key = _WER_METRIC_KEYS[metric]
    base, cand = _keyed(baseline_rows, "baseline"), _keyed(candidate_rows, "candidate")
    if base.keys() != cand.keys():
        only = sorted(base.keys() ^ cand.keys())
        raise ValueError(f"baseline and candidate hold different utterances ({len(only)} unpaired, e.g. {only[:3]})")
    base_err: list[int] = []
    cand_err: list[int] = []
    refs: list[int] = []
    excluded = 0
    clusters: dict[str, list[int]] = {}
    def _nonneg_int(row_d: dict[str, Any], field: str, clip_k: str) -> int:
        val = row_d[field]
        if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
            raise ValueError(f"{clip_k!r}: {field} must be a non-boolean integer, got {val!r}")
        iv = int(val)
        if iv < 0:
            raise ValueError(f"{clip_k!r}: {field} must be non-negative, got {iv}")
        return iv

    for key, b in base.items():
        c = cand[key]
        b_ref = _nonneg_int(b, ref_key, key)
        c_ref = _nonneg_int(c, ref_key, key)
        if b_ref != c_ref:
            raise ValueError(f"{key!r}: {b_ref} reference words in the baseline, {c_ref} in the candidate")
        if b.get("ref") != c.get("ref") or resolve_item_language(b) != resolve_item_language(c):
            raise ValueError(f"{key!r}: reference text or language mismatch")
        b_e = _nonneg_int(b, sub_key, key) + _nonneg_int(b, del_key, key) + _nonneg_int(b, ins_key, key)
        c_e = _nonneg_int(c, sub_key, key) + _nonneg_int(c, del_key, key) + _nonneg_int(c, ins_key, key)
        cluster = paired_cluster_id(b, c, key)
        if b_ref == 0:
            excluded += 1
            continue
        clusters.setdefault(cluster, []).append(len(refs))
        refs.append(b_ref)
        base_err.append(b_e)
        cand_err.append(c_e)
    if not refs:
        raise ValueError("no paired utterance has reference words: the WER is undefined")
    ref_arr = np.asarray(refs, dtype=np.int64)
    diff_arr = np.asarray(cand_err, dtype=np.int64) - np.asarray(base_err, dtype=np.int64)
    total_ref = int(ref_arr.sum())
    rng = np.random.default_rng(seed)
    deltas = np.empty(n_boot, dtype=np.float64)
    n = len(clusters)
    utt_wins = int(np.sum(diff_arr < 0))
    utt_losses = int(np.sum(diff_arr > 0))
    if n < len(refs):
        ordered_clusters = sorted(clusters)
        ref_arr = np.array([ref_arr[clusters[ck]].sum() for ck in ordered_clusters])
        diff_arr = np.array([diff_arr[clusters[ck]].sum() for ck in ordered_clusters])
    cluster_wins = int(np.sum(diff_arr < 0))
    cluster_losses = int(np.sum(diff_arr > 0))
    boot_chunk = min(_BOOTSTRAP_CHUNK, 64)
    for start in range(0, n_boot, boot_chunk):
        draw = rng.integers(0, n, size=(min(boot_chunk, n_boot - start), n))
        deltas[start : start + len(draw)] = 100.0 * diff_arr[draw].sum(axis=1) / ref_arr[draw].sum(axis=1)
    low, high = (float(q) for q in np.percentile(deltas, [2.5, 97.5]))
    return {
        "metric": metric,
        "utterances": len(refs),
        "independent_clusters": n,
        "excluded_empty_reference": excluded,
        "ref_words": total_ref,
        "baseline_wer_pct": 100.0 * sum(base_err) / total_ref,
        "candidate_wer_pct": 100.0 * sum(cand_err) / total_ref,
        "delta_wer_pct": 100.0 * int(diff_arr.sum()) / total_ref,
        "ci95_low_pct": low,
        "ci95_high_pct": high,
        "prob_improved": float(np.mean(deltas < 0.0)),
        "statistically_significant_95": n >= 2 and bool(high < 0.0 or low > 0.0),
        "wins": utt_wins,
        "losses": utt_losses,
        "ties": len(refs) - utt_wins - utt_losses,
        "cluster_wins": cluster_wins,
        "cluster_losses": cluster_losses,
        "cluster_ties": n - cluster_wins - cluster_losses,
        "sign_test_p_value": sign_test_p_value(cluster_wins, cluster_losses),
        "one_word_quantum_pct": 100.0 / total_ref,
        "n_boot": n_boot,
        "seed": seed,
    }
