"""Non-parametric paired statistical hypothesis testing, calibration scoring, and power analysis for ASR.

Words inside an utterance share speaker tract, room acoustics, SNR, and autoregressive TDT predictor state, so
treating N words as independent Bernoulli trials underestimates variance by the intra-utterance design effect
(typically 2x-5x). Every test in this module operates at the utterance cluster level:

  1. Utterance-clustered ratio-of-sums bootstrap with Percentile and Efron BCa confidence intervals + jackknife
     utterance influence scores (for WER, Norm WER, CER, TechRecall, PunctF1, Aligned PunctF1, Question '?' F1).
  2. Exact meet-in-the-middle sign-flip permutation test up to 2^24 = 16,777,216 states (and deterministic
     Phipson-Smyth Monte Carlo randomization above 24 non-tied utterances).
  3. NIST MAPSSWE / Wilcoxon signed-rank, exact binomial sign test, and exact + Lancaster mid-p McNemar test.
  4. Utterance-clustered paired streaming latency mean and quantile (p90) bootstrap tests.
  5. Proper confidence calibration scoring (ECE, MCE, Brier score, NLL, selective Risk-Coverage AURC / E-AURC,
     and Clopper-Pearson upper-confidence optimal fast-commit threshold tau*).
  6. Benjamini-Hochberg FDR (q-values), Holm-Bonferroni FWER, TOST non-inferiority gates, and delta-method
     Minimum Detectable Effect (MDE) / sample-size power estimation.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.stats import beta as beta_dist
from scipy.stats import binomtest, norm, wilcoxon
from scipy.stats import t as student_t

from ane_weights.asr_metrics import calibration_bins, expected_calibration_error, nearest_rank

EXACT_SIGN_FLIP_MAX_NONZERO = 24
_BOOTSTRAP_CHUNK = 2048
_NLL_EPS = 1e-6


def _finite_1d(values: Sequence[float] | np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name}: expected 1D sequence, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name}: contains non-finite (NaN/Inf) entries")
    return arr


def _check_alpha(alpha: float) -> float:
    if not (math.isfinite(alpha) and 0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha!r}")
    return float(alpha)


def _subset_sums(arr: np.ndarray) -> np.ndarray:
    """All 2^k signed sums sum_i s_i * arr[i] with s_i in {-1, +1}, in O(2^k) vectorized operations."""
    sums = np.array([0.0], dtype=np.float64)
    for val in arr:
        v = float(val)
        sums = np.concatenate([sums - v, sums + v])
    return sums


def paired_sign_flip_test(
    diffs: Sequence[float] | np.ndarray,
    *,
    n_resamples: int = 20000,
    seed: int = 20261208,
) -> dict[str, Any]:
    """Two-sided paired randomization test of H0: diffs_u are symmetric around 0.

    Uses exact O(2^(m/2) log 2^(m/2)) meet-in-the-middle enumeration for m <= 24 non-zero utterances
    (up to 16,777,216 states) and Phipson-Smyth unbiased Monte Carlo sign flips for m > 24.
    """
    d = _finite_1d(diffs, "diffs")
    if n_resamples < 100:
        raise ValueError(f"n_resamples must be >= 100, got {n_resamples}")
    n_total = int(d.size)
    if n_total == 0:
        return {"n_utterances": 0, "n_nonzero": 0, "mean_diff": 0.0, "p_value": 1.0, "exact": True}

    obs_sum = float(np.sum(d))
    obs_abs = abs(obs_sum)
    nz = d[np.abs(d) > 1e-12]
    m = int(nz.size)
    if m == 0 or obs_abs <= 1e-12:
        return {
            "n_utterances": n_total,
            "n_nonzero": m,
            "mean_diff": float(obs_sum / n_total),
            "p_value": 1.0,
            "exact": True,
        }

    tol = max(1e-12, 1e-11 * float(np.sum(np.abs(nz))))
    thresh = obs_abs - tol

    if m <= EXACT_SIGN_FLIP_MAX_NONZERO:
        mid = m // 2
        left = _subset_sums(nz[:mid])
        right = np.sort(_subset_sums(nz[mid:]))
        r_len = int(right.size)
        idx_hi = np.searchsorted(right, thresh - left, side="left")
        ge_pos = int(np.sum(r_len - idx_hi))
        idx_lo = np.searchsorted(right, -thresh - left, side="right")
        le_neg = int(np.sum(idx_lo))
        extreme = min(1 << m, ge_pos + le_neg)
        return {
            "n_utterances": n_total,
            "n_nonzero": m,
            "mean_diff": float(obs_sum / n_total),
            "p_value": float(extreme / float(1 << m)),
            "exact": True,
        }

    rng = np.random.default_rng(seed)
    extreme = 0
    done = 0
    while done < n_resamples:
        b_cur = min(_BOOTSTRAP_CHUNK, n_resamples - done)
        signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=(b_cur, m))
        sim_abs = np.abs(signs @ nz)
        extreme += int(np.sum(sim_abs >= thresh))
        done += b_cur
    return {
        "n_utterances": n_total,
        "n_nonzero": m,
        "mean_diff": float(obs_sum / n_total),
        "p_value": float((1 + extreme) / (1 + n_resamples)),
        "exact": False,
    }


def _bca_quantile_probs(z0: float, acc: float, alpha: float, n_boot: int) -> tuple[float, float]:
    """Monotone Efron BCa quantile probabilities ``(p_lo, p_hi)`` with exact pole saturation.

    Efron's map ``g(z) = z0 + (z0 + z) / (1 - a * (z0 + z))`` has derivative ``1 / (1 - a * (z0 + z))^2 > 0``
    everywhere except its vertical asymptote ``1 - a * (z0 + z) = 0``. Extending ``g(z)`` by its one-sided limit
    (``+inf`` when ``a > 0`` and ``1 - a * (z0 + z) <= 0``, ``-inf`` when ``a < 0`` and ``1 - a * (z0 + z) <= 0``)
    makes ``Phi(g(z))`` globally continuous and non-decreasing in ``z``, guaranteeing ``p_min <= p_lo <= p_hi <= p_max``
    and eliminating CI inversion (``lo > hi``) for every finite ``(z0, acc)`` and ``alpha in (0, 1)``.
    """
    _check_alpha(alpha)
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}")
    p_min = 0.5 / float(n_boot)
    p_max = 1.0 - p_min

    def _prob(q: float) -> float:
        zq = float(norm.ppf(q))
        num_z = z0 + zq
        den_z = 1.0 - acc * num_z
        if den_z <= 1e-9:
            return p_max if acc > 0.0 else p_min
        return float(np.clip(norm.cdf(z0 + num_z / den_z), p_min, p_max))

    return _prob(alpha / 2.0), _prob(1.0 - alpha / 2.0)


def paired_ratio_bootstrap(
    num_a: Sequence[float] | np.ndarray,
    den_a: Sequence[float] | np.ndarray,
    num_b: Sequence[float] | np.ndarray,
    den_b: Sequence[float] | np.ndarray,
    *,
    scale: float = 100.0,
    alpha: float = 0.05,
    n_resamples: int = 10000,
    seed: int = 20261208,
) -> dict[str, Any]:
    """Utterance-clustered paired bootstrap for ratio metrics theta = scale * sum(num) / sum(den).

    Computes theta_A, theta_B, delta = theta_B - theta_A, relative delta %, cluster-bootstrap SE,
    Percentile and Efron BCa confidence intervals, exact/sign-flip p-value on linearized residuals,
    and per-utterance leave-one-out jackknife leverage.
    """
    _check_alpha(alpha)
    if n_resamples < 200:
        raise ValueError(f"n_resamples must be >= 200, got {n_resamples}")
    na = _finite_1d(num_a, "num_a")
    da = _finite_1d(den_a, "den_a")
    nb = _finite_1d(num_b, "num_b")
    db = _finite_1d(den_b, "den_b")
    if not (na.size == da.size == nb.size == db.size):
        raise ValueError("paired_ratio_bootstrap requires equal-length utterance arrays")
    if np.any(da < 0.0) or np.any(db < 0.0):
        raise ValueError("denominators must be non-negative")

    keep = (da > 0.0) | (db > 0.0)
    na, da, nb, db = na[keep], da[keep], nb[keep], db[keep]
    u_cnt = int(na.size)
    tot_da, tot_db = float(np.sum(da)), float(np.sum(db))
    if u_cnt == 0 or tot_da <= 0.0 or tot_db <= 0.0:
        return {
            "n_utterances": u_cnt,
            "estimate_a": None,
            "estimate_b": None,
            "delta": None,
            "rel_delta_pct": None,
            "se": None,
            "ci_percentile": [None, None],
            "ci_bca": [None, None],
            "p_value": None,
            "sign_flip_exact": None,
            "jackknife_influence": [],
        }

    tot_na, tot_nb = float(np.sum(na)), float(np.sum(nb))
    est_a = scale * tot_na / tot_da
    est_b = scale * tot_nb / tot_db
    delta_hat = est_b - est_a
    rel_pct = (100.0 * delta_hat / est_a) if abs(est_a) > 1e-12 else None

    r_pool = (tot_na + tot_nb) / (tot_da + tot_db)
    z_res = (nb - r_pool * db) - (na - r_pool * da)
    perm = paired_sign_flip_test(z_res, n_resamples=max(n_resamples, 10000), seed=seed + 1)

    if u_cnt == 1:
        return {
            "n_utterances": 1,
            "estimate_a": float(est_a),
            "estimate_b": float(est_b),
            "delta": float(delta_hat),
            "rel_delta_pct": float(rel_pct) if rel_pct is not None else None,
            "se": 0.0,
            "ci_percentile": [float(delta_hat), float(delta_hat)],
            "ci_bca": [float(delta_hat), float(delta_hat)],
            "p_value": float(perm["p_value"]),
            "sign_flip_exact": bool(perm["exact"]),
            "jackknife_influence": [0.0],
        }

    rng = np.random.default_rng(seed)
    deltas_list: list[np.ndarray] = []
    done = 0
    while done < n_resamples:
        b_cur = min(_BOOTSTRAP_CHUNK, n_resamples - done)
        idx = rng.integers(0, u_cnt, size=(b_cur, u_cnt))
        s_da = np.sum(da[idx], axis=1)
        s_db = np.sum(db[idx], axis=1)
        valid = (s_da > 0.0) & (s_db > 0.0)
        if np.any(valid):
            s_na = np.sum(na[idx[valid]], axis=1)
            s_nb = np.sum(nb[idx[valid]], axis=1)
            deltas_list.append(scale * (s_nb / s_db[valid] - s_na / s_da[valid]))
        done += b_cur

    boot_deltas = np.concatenate(deltas_list) if deltas_list else np.array([delta_hat], dtype=np.float64)
    boot_sorted = np.sort(boot_deltas)
    se = float(np.std(boot_sorted, ddof=1)) if boot_sorted.size > 1 else 0.0

    lo_q, hi_q = alpha / 2.0, 1.0 - alpha / 2.0
    ci_pct = [float(np.quantile(boot_sorted, lo_q)), float(np.quantile(boot_sorted, hi_q))]

    loo_da = tot_da - da
    loo_db = tot_db - db
    loo_ok = (loo_da > 0.0) & (loo_db > 0.0)
    loo_deltas = np.full(u_cnt, delta_hat, dtype=np.float64)
    loo_deltas[loo_ok] = scale * ((tot_nb - nb[loo_ok]) / loo_db[loo_ok] - (tot_na - na[loo_ok]) / loo_da[loo_ok])
    influence = (u_cnt - 1) * (delta_hat - loo_deltas)

    spread = float(boot_sorted[-1] - boot_sorted[0])
    if spread <= 1e-12:
        ci_bca = [float(delta_hat), float(delta_hat)]
    else:
        less = float(np.sum(boot_sorted < delta_hat))
        eq = float(np.sum(boot_sorted == delta_hat))
        prop = np.clip((less + 0.5 * eq) / boot_sorted.size, 0.5 / boot_sorted.size, 1.0 - 0.5 / boot_sorted.size)
        z0 = float(norm.ppf(prop))
        j_diff = float(np.mean(loo_deltas)) - loo_deltas
        max_j = float(np.max(np.abs(j_diff)))
        if max_j <= 1e-15 * max(1.0, abs(delta_hat)):
            acc = 0.0
        else:
            u = j_diff / max_j
            acc = float(np.sum(u**3) / (6.0 * (float(np.sum(u**2)) ** 1.5)))

        p_lo, p_hi = _bca_quantile_probs(z0, acc, alpha, int(boot_sorted.size))
        ci_bca = [
            float(np.quantile(boot_sorted, p_lo)),
            float(np.quantile(boot_sorted, p_hi)),
        ]

    return {
        "n_utterances": u_cnt,
        "estimate_a": float(est_a),
        "estimate_b": float(est_b),
        "delta": float(delta_hat),
        "rel_delta_pct": float(rel_pct) if rel_pct is not None else None,
        "se": se,
        "ci_percentile": ci_pct,
        "ci_bca": ci_bca,
        "p_value": float(perm["p_value"]),
        "sign_flip_exact": bool(perm["exact"]),
        "jackknife_influence": [float(x) for x in influence],
    }


def paired_utterance_error_tests(
    err_a: Sequence[float] | np.ndarray,
    err_b: Sequence[float] | np.ndarray,
) -> dict[str, Any]:
    """NIST MAPSSWE-style paired utterance error tests: Wilcoxon signed-rank + exact binomial sign test."""
    ea = _finite_1d(err_a, "err_a")
    eb = _finite_1d(err_b, "err_b")
    if ea.size != eb.size:
        raise ValueError(f"err_a ({ea.size}) and err_b ({eb.size}) must have equal length")
    diffs = eb - ea
    better_b = int(np.sum(diffs < -1e-12))
    worse_b = int(np.sum(diffs > 1e-12))
    ties = int(ea.size - better_b - worse_b)
    n_discord = better_b + worse_b
    sign_p = float(binomtest(better_b, n_discord, p=0.5).pvalue) if n_discord > 0 else 1.0
    if n_discord == 0:
        wilcoxon_p = 1.0
        wilcoxon_stat = 0.0
    else:
        res = wilcoxon(diffs, zero_method="wilcox", alternative="two-sided", method="auto")
        wilcoxon_p = float(res.pvalue)
        wilcoxon_stat = float(res.statistic)
    return {
        "n_utterances": int(ea.size),
        "candidate_better": better_b,
        "candidate_worse": worse_b,
        "ties": ties,
        "sign_test_p_value": sign_p,
        "wilcoxon_statistic": wilcoxon_stat,
        "wilcoxon_p_value": wilcoxon_p,
    }


def exact_mcnemar_test(
    pass_a: Sequence[bool],
    pass_b: Sequence[bool],
) -> dict[str, Any]:
    """Exact binomial and Lancaster mid-p McNemar test on paired binary utterance outcomes."""
    pa = np.asarray(pass_a, dtype=bool)
    pb = np.asarray(pass_b, dtype=bool)
    if pa.ndim != 1 or pb.ndim != 1 or pa.size != pb.size:
        raise ValueError("pass_a and pass_b must be equal-length 1D boolean sequences")
    n11 = int(np.sum(pa & pb))
    n10 = int(np.sum(pa & ~pb))
    n01 = int(np.sum(~pa & pb))
    n00 = int(np.sum(~pa & ~pb))
    discord = n10 + n01
    if discord == 0:
        exact_p = 1.0
        mid_p = 1.0
    else:
        exact_p = float(binomtest(n01, discord, p=0.5).pvalue)
        k_min = min(n01, n10)
        pmf_edge = math.comb(discord, k_min) * (0.5**discord)
        boundary_mass = pmf_edge if (2 * k_min == discord) else (2.0 * pmf_edge)
        mid_p = float(max(0.0, min(1.0, exact_p - 0.5 * boundary_mass)))
    n_tot = int(pa.size)
    return {
        "n_utterances": n_tot,
        "both_pass": n11,
        "baseline_only_pass": n10,
        "candidate_only_pass": n01,
        "both_fail": n00,
        "rate_a_pct": float(100.0 * np.mean(pa)) if n_tot else None,
        "rate_b_pct": float(100.0 * np.mean(pb)) if n_tot else None,
        "delta_pct": float(100.0 * (np.mean(pb) - np.mean(pa))) if n_tot else None,
        "exact_p_value": exact_p,
        "mid_p_value": mid_p,
    }


def paired_latency_test(
    lags_a_by_utt: Sequence[Sequence[float]],
    lags_b_by_utt: Sequence[Sequence[float]],
    *,
    alpha: float = 0.05,
    n_resamples: int = 10000,
    seed: int = 20261208,
) -> dict[str, Any]:
    """Utterance-clustered paired bootstrap & sign-flip test for streaming mean and p90 word commit lag."""
    _check_alpha(alpha)
    if len(lags_a_by_utt) != len(lags_b_by_utt):
        raise ValueError("lags_a_by_utt and lags_b_by_utt must have identical utterance count")

    clusters_a: list[np.ndarray] = []
    clusters_b: list[np.ndarray] = []
    for la, lb in zip(lags_a_by_utt, lags_b_by_utt, strict=True):
        aa = _finite_1d(la, "lags_a")
        bb = _finite_1d(lb, "lags_b")
        if aa.size > 0 and bb.size > 0:
            clusters_a.append(aa)
            clusters_b.append(bb)

    u_cnt = len(clusters_a)
    if u_cnt == 0:
        return {"n_utterances": 0, "mean_ms": None, "p90_ms": None}

    sum_a = np.array([float(np.sum(c)) for c in clusters_a], dtype=np.float64)
    cnt_a = np.array([float(c.size) for c in clusters_a], dtype=np.float64)
    sum_b = np.array([float(np.sum(c)) for c in clusters_b], dtype=np.float64)
    cnt_b = np.array([float(c.size) for c in clusters_b], dtype=np.float64)
    mean_res = paired_ratio_bootstrap(
        sum_a, cnt_a, sum_b, cnt_b, scale=1.0, alpha=alpha, n_resamples=n_resamples, seed=seed
    )

    pool_a = np.concatenate(clusters_a)
    pool_b = np.concatenate(clusters_b)
    p90_a = float(nearest_rank(pool_a.tolist(), 90))
    p90_b = float(nearest_rank(pool_b.tolist(), 90))
    p90_delta = p90_b - p90_a

    q_reps = min(n_resamples, 4000)
    rng = np.random.default_rng(seed + 7)
    p90_deltas = np.empty(q_reps, dtype=np.float64)
    for r_i in range(q_reps):
        pick = rng.integers(0, u_cnt, size=u_cnt)
        sa = np.concatenate([clusters_a[int(k)] for k in pick])
        sb = np.concatenate([clusters_b[int(k)] for k in pick])
        qa = float(np.quantile(sa, 0.90, method="higher"))
        qb = float(np.quantile(sb, 0.90, method="higher"))
        p90_deltas[r_i] = qb - qa

    lo_q, hi_q = alpha / 2.0, 1.0 - alpha / 2.0
    p90_ci = [float(np.quantile(p90_deltas, lo_q)), float(np.quantile(p90_deltas, hi_q))]
    utt_p90_diffs = np.array(
        [
            float(nearest_rank(cb.tolist(), 90)) - float(nearest_rank(ca.tolist(), 90))
            for ca, cb in zip(clusters_a, clusters_b, strict=True)
        ],
        dtype=np.float64,
    )
    p90_perm = paired_sign_flip_test(utt_p90_diffs, n_resamples=max(n_resamples, 10000), seed=seed + 13)

    return {
        "n_utterances": u_cnt,
        "mean_ms": mean_res,
        "p90_ms": {
            "estimate_a": p90_a,
            "estimate_b": p90_b,
            "delta": p90_delta,
            "se": float(np.std(p90_deltas, ddof=1)) if q_reps > 1 else 0.0,
            "ci_percentile": p90_ci,
            "p_value": float(p90_perm["p_value"]),
            "sign_flip_exact": bool(p90_perm["exact"]),
        },
    }


def tost_non_inferiority(
    boot_result: dict[str, Any],
    *,
    margin: float,
    higher_is_better: bool = False,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """One-sided non-inferiority gate against a pre-specified tolerance margin (> 0)."""
    _check_alpha(alpha)
    if not (math.isfinite(margin) and margin > 0.0):
        raise ValueError(f"margin must be finite and > 0, got {margin!r}")
    delta = boot_result.get("delta")
    se = boot_result.get("se")
    ci = boot_result.get("ci_bca") or boot_result.get("ci_percentile") or [None, None]
    if delta is None or ci[0] is None or ci[1] is None:
        return {"passed": False, "margin": margin, "confidence_bound": None, "p_non_inferior": None}

    if not higher_is_better:
        bound = float(ci[1])
        passed = bound < margin
        z_stat = (
            (float(delta) - margin) / max(float(se or 0.0), 1e-12)
            if (se and se > 0.0)
            else (-math.inf if delta < margin else math.inf)
        )
        p_ni = float(norm.cdf(z_stat))
    else:
        bound = float(ci[0])
        passed = bound > -margin
        z_stat = (
            (float(delta) + margin) / max(float(se or 0.0), 1e-12)
            if (se and se > 0.0)
            else (math.inf if delta > -margin else -math.inf)
        )
        p_ni = float(1.0 - norm.cdf(z_stat))
    return {
        "passed": bool(passed),
        "margin": float(margin),
        "higher_is_better": higher_is_better,
        "confidence_bound": bound,
        "p_non_inferior": p_ni,
    }


def minimum_detectable_effect(
    num_a: Sequence[float] | np.ndarray,
    den_a: Sequence[float] | np.ndarray,
    num_b: Sequence[float] | np.ndarray | None = None,
    den_b: Sequence[float] | np.ndarray | None = None,
    *,
    scale: float = 100.0,
    alpha: float = 0.05,
    power: float = 0.80,
    target_deltas: Sequence[float] = (0.25, 0.50, 1.00),
) -> dict[str, Any]:
    """Delta-method utterance-clustered MDE, intra-utterance design effect, and required sample sizes."""
    _check_alpha(alpha)
    if not (math.isfinite(power) and 0.0 < power < 1.0):
        raise ValueError(f"power must lie in (0, 1), got {power!r}")
    na_full = _finite_1d(num_a, "num_a")
    da_full = _finite_1d(den_a, "den_a")
    keep = da_full > 0.0
    na, da = na_full[keep], da_full[keep]
    u_cnt = int(na.size)
    tot_w = float(np.sum(da))
    if u_cnt < 2 or tot_w <= 0.0:
        return {
            "n_utterances": u_cnt,
            "total_units": tot_w,
            "mde": None,
            "design_effect": None,
            "required_utterances": {},
        }

    p_a = float(np.sum(na)) / tot_w
    res_a = na - p_a * da
    var_cluster_a = (u_cnt / (u_cnt - 1)) * float(np.sum((res_a - np.mean(res_a)) ** 2)) / (tot_w**2)
    p_clip = min(max(p_a, 1e-6), 1.0 - 1e-6)
    var_iid_a = p_clip * (1.0 - p_clip) / tot_w
    design_effect = float(var_cluster_a / var_iid_a) if var_iid_a > 0.0 else 1.0

    if num_b is not None and den_b is not None:
        nb = _finite_1d(num_b, "num_b")[keep]
        db = _finite_1d(den_b, "den_b")[keep]
        tot_wb = float(np.sum(db))
        p_b = float(np.sum(nb)) / max(tot_wb, 1.0)
        z_diff = (nb - p_b * db) / max(tot_wb, 1.0) - (na - p_a * da) / tot_w
        se = scale * math.sqrt((u_cnt / (u_cnt - 1)) * float(np.sum((z_diff - np.mean(z_diff)) ** 2)))
    else:
        se = scale * math.sqrt(var_cluster_a)

    df = max(u_cnt - 1, 1)
    t_crit = float(student_t.ppf(1.0 - alpha / 2.0, df) + student_t.ppf(power, df))
    mde = t_crit * se
    req: dict[str, int] = {}
    for td in target_deltas:
        if td <= 0.0:
            continue
        req[f"{td:.2f}"] = max(2, int(math.ceil(u_cnt * ((mde / td) ** 2)))) if mde > 0.0 else 2
    return {
        "n_utterances": u_cnt,
        "total_units": tot_w,
        "se": se,
        "mde": mde,
        "alpha": alpha,
        "power": power,
        "design_effect": round(design_effect, 3),
        "required_utterances": req,
    }


def calibration_diagnostics(
    confidences: Sequence[float | None],
    correct: Sequence[bool],
    *,
    target_risk: float = 0.02,
    confidence_level: float = 0.95,
) -> dict[str, Any]:
    """Proper scoring rules (ECE, MCE, Brier, NLL) + Selective Risk-Coverage AURC and optimal fast_confidence tau*."""
    if len(confidences) != len(correct):
        raise ValueError(f"{len(confidences)} confidences for {len(correct)} correctness flags")
    pairs = [(float(c), bool(ok)) for c, ok in zip(confidences, correct, strict=True) if c is not None]
    if not pairs:
        return {
            "n_words": 0,
            "ece": None,
            "mce": None,
            "brier": None,
            "nll": None,
            "aurc": None,
            "oracle_aurc": None,
            "e_aurc": None,
            "recommended_fast_confidence": None,
            "fast_commit_coverage_pct": None,
        }

    confs = np.array([c for c, _ in pairs], dtype=np.float64)
    if not np.all(np.isfinite(confs)) or np.any((confs < 0.0) | (confs > 1.0)):
        raise ValueError("confidences must be finite and within [0, 1]")
    hits = np.array([1.0 if ok else 0.0 for _, ok in pairs], dtype=np.float64)
    n_words = int(confs.size)

    bins = calibration_bins(confs.tolist(), [bool(h) for h in hits])
    ece = expected_calibration_error(bins)
    mce = max((abs(cell[2] - cell[1]) / cell[0] for cell in bins if cell[0] > 0), default=0.0)
    brier = float(np.mean((confs - hits) ** 2))
    clipped = np.clip(confs, _NLL_EPS, 1.0 - _NLL_EPS)
    nll = float(-np.mean(hits * np.log(clipped) + (1.0 - hits) * np.log(1.0 - clipped)))

    order = np.lexsort((hits, -confs))
    sorted_confs = confs[order]
    sorted_errors = 1.0 - hits[order]
    cum_errors = np.cumsum(sorted_errors)
    ks = np.arange(1, n_words + 1, dtype=np.float64)
    risks = cum_errors / ks
    aurc = float(np.mean(risks))

    n_correct = int(np.sum(hits))
    oracle_errors = np.concatenate(
        [np.zeros(n_correct, dtype=np.float64), np.ones(n_words - n_correct, dtype=np.float64)]
    )
    oracle_aurc = float(np.mean(np.cumsum(oracle_errors) / ks))
    e_aurc = float(max(0.0, aurc - oracle_aurc))

    ucb_cap = max(2.0 * target_risk, 0.05)
    alpha_cp = 1.0 - confidence_level
    best_tau: float | None = None
    best_cov = 0.0
    best_emp_risk: float | None = None
    for k in range(n_words, 0, -1):
        if k < n_words and sorted_confs[k] == sorted_confs[k - 1]:
            continue
        err_k = int(cum_errors[k - 1])
        emp_r = err_k / float(k)
        if emp_r > target_risk:
            continue
        if err_k == 0:
            ucb = float(1.0 - (alpha_cp ** (1.0 / k)))
        elif err_k >= k:
            ucb = 1.0
        else:
            ucb = float(beta_dist.ppf(1.0 - alpha_cp, err_k + 1, k - err_k))
        if ucb <= ucb_cap:
            best_tau = float(sorted_confs[k - 1])
            best_cov = 100.0 * k / float(n_words)
            best_emp_risk = emp_r
            break

    return {
        "n_words": n_words,
        "accuracy_pct": round(100.0 * float(np.mean(hits)), 2),
        "mean_confidence_pct": round(100.0 * float(np.mean(confs)), 2),
        "ece": round(float(ece), 4) if ece is not None else None,
        "mce": round(float(mce), 4),
        "brier": round(brier, 5),
        "nll": round(nll, 5),
        "aurc": round(aurc, 5),
        "oracle_aurc": round(oracle_aurc, 5),
        "e_aurc": round(e_aurc, 5),
        "target_risk": target_risk,
        "recommended_fast_confidence": round(best_tau, 4) if best_tau is not None else None,
        "fast_commit_coverage_pct": round(best_cov, 2) if best_tau is not None else 0.0,
        "fast_commit_empirical_risk": round(best_emp_risk, 5) if best_emp_risk is not None else None,
    }


def calibration_diagnostics_from_bins(bins: Sequence[Sequence[float]]) -> dict[str, Any]:
    """Fallback calibration summary (ECE, MCE, bin-approximated Brier) for legacy reports storing only 10 bins."""
    total = sum(float(cell[0]) for cell in bins)
    if total <= 0:
        return {"n_words": 0, "ece": None, "mce": None, "brier": None}
    ece = expected_calibration_error(bins)
    mce = max((abs(float(c[2]) - float(c[1])) / float(c[0]) for c in bins if c[0] > 0), default=0.0)
    brier_num = 0.0
    for n_b, sum_c, hits_b in bins:
        if n_b <= 0:
            continue
        c_bar = float(sum_c) / float(n_b)
        brier_num += float(hits_b) * ((1.0 - c_bar) ** 2) + float(n_b - hits_b) * (c_bar**2)
    return {
        "n_words": int(total),
        "ece": round(float(ece), 4) if ece is not None else None,
        "mce": round(float(mce), 4),
        "brier": round(brier_num / total, 5),
    }


def benjamini_hochberg_fdr(p_values: Sequence[float | None]) -> list[float | None]:
    """Monotone step-up Benjamini-Hochberg FDR q-values, preserving None positions."""
    indexed = [(idx, float(p)) for idx, p in enumerate(p_values) if p is not None]
    m = len(indexed)
    out: list[float | None] = [None] * len(p_values)
    if m == 0:
        return out
    for _, p in indexed:
        if not (math.isfinite(p) and 0.0 <= p <= 1.0):
            raise ValueError(f"invalid p-value {p!r}: expected finite in [0, 1]")
    ranked = sorted(indexed, key=lambda pair: pair[1])
    q_running = 1.0
    for rank_minus_1 in range(m - 1, -1, -1):
        orig_idx, p_val = ranked[rank_minus_1]
        q_running = min(q_running, p_val * m / float(rank_minus_1 + 1))
        out[orig_idx] = float(min(1.0, q_running))
    return out


def holm_bonferroni(p_values: Sequence[float | None]) -> list[float | None]:
    """Monotone step-down Holm-Bonferroni FWER-adjusted p-values, preserving None positions."""
    indexed = [(idx, float(p)) for idx, p in enumerate(p_values) if p is not None]
    m = len(indexed)
    out: list[float | None] = [None] * len(p_values)
    if m == 0:
        return out
    for _, p in indexed:
        if not (math.isfinite(p) and 0.0 <= p <= 1.0):
            raise ValueError(f"invalid p-value {p!r}: expected finite in [0, 1]")
    ranked = sorted(indexed, key=lambda pair: pair[1])
    adj_running = 0.0
    for k, (orig_idx, p_val) in enumerate(ranked):
        adj_running = max(adj_running, p_val * float(m - k))
        out[orig_idx] = float(min(1.0, adj_running))
    return out


__all__ = [
    "EXACT_SIGN_FLIP_MAX_NONZERO",
    "benjamini_hochberg_fdr",
    "calibration_diagnostics",
    "calibration_diagnostics_from_bins",
    "exact_mcnemar_test",
    "holm_bonferroni",
    "minimum_detectable_effect",
    "paired_latency_test",
    "paired_ratio_bootstrap",
    "paired_sign_flip_test",
    "paired_utterance_error_tests",
    "tost_non_inferiority",
]
