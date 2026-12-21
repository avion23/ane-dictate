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
from scipy.stats import binom, binomtest, norm, wilcoxon
from scipy.stats import t as student_t

from ane_weights.asr_metrics import calibration_bins, expected_calibration_error

EXACT_SIGN_FLIP_MAX_NONZERO = 24
_BOOTSTRAP_CHUNK = 2048
_NLL_EPS = 1e-6
_MAX_EXACT_F64_INT = 9007199254740992.0  # 2**53


def _finite_1d(values: Sequence[float] | np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name}: expected 1D sequence, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name}: contains non-finite (NaN/Inf) entries")
    return arr


def _binary_flags(values: Sequence[bool], name: str) -> np.ndarray:
    flags = np.asarray(values)
    if flags.ndim != 1 or flags.dtype.kind not in "biuf" or not np.all((flags == 0) | (flags == 1)):
        raise ValueError(f"{name}: expected binary outcomes")
    return flags.astype(bool, copy=False)


def _check_alpha(alpha: float) -> float:
    if not (math.isfinite(alpha) and 0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha!r}")
    return float(alpha)


def _canonical_sorted_clusters(cluster_ids: Sequence[Any]) -> tuple[list[Any], list[list[int]]]:
    """Groups indices by hashable cluster ID in canonical sorted cluster order."""
    grouped: dict[Any, list[int]] = {}
    for idx, cid in enumerate(cluster_ids):
        if cid is None:
            raise ValueError("cluster_ids must not contain None entries")
        try:
            grouped.setdefault(cid, []).append(idx)
        except TypeError as exc:
            raise ValueError(f"cluster_ids entries must be hashable, got {type(cid).__name__}") from exc
    try:
        ordered_keys = sorted(grouped)
    except TypeError:
        ordered_keys = sorted(grouped, key=lambda k: (type(k).__qualname__, repr(k)))
    return ordered_keys, [grouped[k] for k in ordered_keys]


def _is_exact_int_array(arr: np.ndarray) -> bool:
    if arr.size == 0:
        return True
    return bool(np.all((arr == np.trunc(arr)) & (np.abs(arr) <= _MAX_EXACT_F64_INT)))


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
    cluster_ids: Sequence[Any] | None = None,
) -> dict[str, Any]:
    """Two-sided paired randomization test of H0: diffs_c are symmetric around 0 (aggregated by cluster if given).

    Uses exact O(2^(m/2) log 2^(m/2)) meet-in-the-middle enumeration for m <= 24 non-zero clusters/utterances
    (up to 16,777,216 states) and Phipson-Smyth unbiased Monte Carlo sign flips for m > 24.
    """
    d = _finite_1d(diffs, "diffs")
    if n_resamples < 100:
        raise ValueError(f"n_resamples must be >= 100, got {n_resamples}")
    n_total = int(d.size)
    if cluster_ids is not None:
        if len(cluster_ids) != n_total:
            raise ValueError(f"cluster_ids ({len(cluster_ids)}) must match diffs length ({n_total})")
        if n_total > 0:
            _, groups = _canonical_sorted_clusters(cluster_ids)
            cluster_d = np.array([float(np.sum(d[pos])) for pos in groups], dtype=np.float64)
        else:
            cluster_d = d
    else:
        cluster_d = d

    n_clusters = int(cluster_d.size)
    if n_clusters == 0:
        return {
            "n_utterances": n_total,
            "independent_clusters": 0,
            "n_nonzero": 0,
            "mean_diff": 0.0,
            "p_value": 1.0,
            "exact": True,
        }

    obs_sum = float(np.sum(cluster_d))
    obs_abs = abs(obs_sum)
    nz = cluster_d[cluster_d != 0.0]
    m = int(nz.size)
    if m == 0 or obs_abs == 0.0:
        return {
            "n_utterances": n_total,
            "independent_clusters": n_clusters,
            "n_nonzero": m,
            "mean_diff": float(obs_sum / n_clusters),
            "p_value": 1.0,
            "exact": True,
        }

    tol = 16 * np.finfo(float).eps * float(np.sum(np.abs(nz)))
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
            "independent_clusters": n_clusters,
            "n_nonzero": m,
            "mean_diff": float(obs_sum / n_clusters),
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
        "independent_clusters": n_clusters,
        "n_nonzero": m,
        "mean_diff": float(obs_sum / n_clusters),
        "p_value": float((1 + extreme) / (1 + n_resamples)),
        "exact": False,
    }


def _bca_prob_for_quantile(z0: float, acc: float, q: float, p_min: float, p_max: float) -> float:
    zq = float(norm.ppf(q))
    num_z = z0 + zq
    den_z = 1.0 - acc * num_z
    if den_z <= 1e-9:
        return p_max if acc > 0.0 else p_min
    return float(np.clip(norm.cdf(z0 + num_z / den_z), p_min, p_max))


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
    return (
        _bca_prob_for_quantile(z0, acc, alpha / 2.0, p_min, p_max),
        _bca_prob_for_quantile(z0, acc, 1.0 - alpha / 2.0, p_min, p_max),
    )


def _row_sums_exact(arr_i: np.ndarray, v_idx: np.ndarray, *, safe_int64: bool) -> np.ndarray:
    """Computes row sums over `arr_i[v_idx]` without int64 wraparound when `u_cnt * max|arr_i|` exceeds 2^62."""
    if safe_int64:
        return np.sum(arr_i[v_idx], axis=1)
    py_vals = arr_i.tolist()
    return np.array([sum(py_vals[k] for k in row) for row in v_idx.tolist()], dtype=object)


def _exact_int_tie_counts_same_den(
    s_diff: np.ndarray,
    s_den: np.ndarray,
    obs_diff: int,
    obs_den: int,
    scale: float,
) -> tuple[int, int]:
    """Counts exact `<` and `==` bootstrap draws against observed `scale * obs_diff / obs_den` via cross-products."""
    if scale == 0.0:
        return 0, int(s_diff.size)
    if s_diff.dtype != object and s_den.dtype != object:
        max_d = int(np.max(np.abs(s_diff))) if s_diff.size else 0
        max_n = int(np.max(s_den)) if s_den.size else 0
        if max(max_d, 1) * max(obs_den, 1) < (1 << 61) and max(abs(obs_diff), 1) * max(max_n, 1) < (1 << 61):
            lhs = s_diff.astype(np.int64) * np.int64(obs_den)
            rhs = np.int64(obs_diff) * s_den.astype(np.int64)
            eq = int(np.sum(lhs == rhs))
            lt = int(np.sum(lhs < rhs if scale > 0.0 else lhs > rhs))
            return lt, eq
    lt = 0
    eq = 0
    pos_scale = scale > 0.0
    for sd, sn in zip(s_diff.tolist(), s_den.tolist(), strict=True):
        lhs_v = int(sd) * obs_den
        rhs_v = obs_diff * int(sn)
        if lhs_v == rhs_v:
            eq += 1
        elif (lhs_v < rhs_v) if pos_scale else (lhs_v > rhs_v):
            lt += 1
    return lt, eq


def _exact_int_tie_counts_diff_den(
    s_na: np.ndarray,
    s_da: np.ndarray,
    s_nb: np.ndarray,
    s_db: np.ndarray,
    obs_na: int,
    obs_da: int,
    obs_nb: int,
    obs_db: int,
    scale: float,
) -> tuple[int, int]:
    """Counts exact `<` and `==` draws against observed `scale * (nb/db - na/da)` via Python integer cross-products."""
    if scale == 0.0:
        return 0, int(s_na.size)
    obs_num = obs_nb * obs_da - obs_na * obs_db
    obs_den_prod = obs_da * obs_db
    lt = 0
    eq = 0
    pos_scale = scale > 0.0
    for a_n, a_d, b_n, b_d in zip(s_na.tolist(), s_da.tolist(), s_nb.tolist(), s_db.tolist(), strict=True):
        ia_d, ib_d = int(a_d), int(b_d)
        lhs_v = (int(b_n) * ia_d - int(a_n) * ib_d) * obs_den_prod
        rhs_v = obs_num * (ia_d * ib_d)
        if lhs_v == rhs_v:
            eq += 1
        elif (lhs_v < rhs_v) if pos_scale else (lhs_v > rhs_v):
            lt += 1
    return lt, eq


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
    cluster_ids: Sequence[Any] | None = None,
) -> dict[str, Any]:
    """Cluster-aggregated paired bootstrap for ratio metrics theta = scale * sum(num) / sum(den).

    Uses identical algebraic evaluation across observed, bootstrap, and leave-one-out statistics, exact
    integer cross-products for bootstrap tie classification (preventing IEEE-754 tie splitting), and fails
    closed (`inference_available=False`, `ci_bca=[None, None]`) whenever `< 2` independent clusters exist or
    any leave-one-out denominator becomes non-positive.
    """
    _check_alpha(alpha)
    if not math.isfinite(scale) or scale == 0.0:
        raise ValueError("scale must be finite and non-zero")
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
    if cluster_ids is not None and len(cluster_ids) != na.size:
        raise ValueError(f"cluster_ids ({len(cluster_ids)}) must match input length ({na.size})")

    keep = (da > 0.0) | (db > 0.0)
    na, da, nb, db = na[keep], da[keep], nb[keep], db[keep]
    n_utterances = int(na.size)

    cluster_keys: list[Any] = []
    if cluster_ids is not None:
        kept_cids = [cid for cid, k in zip(cluster_ids, keep.tolist(), strict=True) if k]
        if n_utterances > 0:
            cluster_keys, groups = _canonical_sorted_clusters(kept_cids)
            na = np.array([float(np.sum(na[g])) for g in groups], dtype=np.float64)
            da = np.array([float(np.sum(da[g])) for g in groups], dtype=np.float64)
            nb = np.array([float(np.sum(nb[g])) for g in groups], dtype=np.float64)
            db = np.array([float(np.sum(db[g])) for g in groups], dtype=np.float64)
    else:
        cluster_keys = list(range(n_utterances))

    u_cnt = int(na.size)
    tot_da, tot_db = float(np.sum(da)), float(np.sum(db))
    if u_cnt == 0 or tot_da <= 0.0 or tot_db <= 0.0:
        return {
            "n_utterances": n_utterances,
            "independent_clusters": u_cnt,
            "n_effective_resamples": 0,
            "inference_available": False,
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

    same_den = bool(np.array_equal(da, db))
    tot_na, tot_nb = float(np.sum(na)), float(np.sum(nb))
    est_a = float(scale * tot_na / tot_da)
    est_b = float(scale * tot_nb / tot_db)
    if same_den:
        diff = nb - na
        delta_hat = float(scale * float(np.sum(diff)) / tot_da)
    else:
        diff = None
        delta_hat = float(scale * (tot_nb / tot_db - tot_na / tot_da))
    rel_pct = (100.0 * delta_hat / est_a) if est_a != 0.0 else None

    r_pool = (tot_na + tot_nb) / (tot_da + tot_db)
    z_res = diff if diff is not None else (nb - r_pool * db) - (na - r_pool * da)
    perm = paired_sign_flip_test(z_res, n_resamples=max(n_resamples, 10000), seed=seed + 1)

    if u_cnt < 2:
        return {
            "n_utterances": n_utterances,
            "independent_clusters": u_cnt,
            "n_effective_resamples": 0,
            "inference_available": False,
            "estimate_a": est_a,
            "estimate_b": est_b,
            "delta": delta_hat,
            "rel_delta_pct": float(rel_pct) if rel_pct is not None else None,
            "se": None,
            "ci_percentile": [None, None],
            "ci_bca": [None, None],
            "p_value": None,
            "sign_flip_exact": None,
            "jackknife_influence": [],
        }

    exact_int = (
        _is_exact_int_array(na)
        and _is_exact_int_array(nb)
        and _is_exact_int_array(da)
        and (same_den or _is_exact_int_array(db))
    )
    int_counts = None
    if exact_int:
        na_i = np.rint(na).astype(np.int64)
        da_i = np.rint(da).astype(np.int64)
        nb_i = np.rint(nb).astype(np.int64)
        db_i = np.rint(db).astype(np.int64)
        obs_na_i = int(sum(int(v) for v in na_i))
        obs_da_i = int(sum(int(v) for v in da_i))
        obs_nb_i = int(sum(int(v) for v in nb_i))
        obs_db_i = int(sum(int(v) for v in db_i))
        # Guard int64 addition/summation BEFORE `nb_i - na_i` and `np.sum(arr[v_idx], axis=1)`.
        max_na = int(np.max(np.abs(na_i))) if na_i.size else 0
        max_da = int(np.max(np.abs(da_i))) if da_i.size else 0
        max_nb = int(np.max(np.abs(nb_i))) if nb_i.size else 0
        max_db = int(np.max(np.abs(db_i))) if db_i.size else 0
        safe_diff_sub = (max_na + max_nb) < (1 << 62)
        diff_i = (nb_i - na_i) if safe_diff_sub else np.array(
            [int(b) - int(a) for a, b in zip(na_i.tolist(), nb_i.tolist(), strict=True)],
            dtype=object,
        )
        max_diff = (
            int(np.max(np.abs(diff_i)))
            if (safe_diff_sub and diff_i.size)
            else max((abs(int(v)) for v in diff_i.tolist()), default=0)
        )
        safe_sums = {
            "diff": safe_diff_sub and (u_cnt * max_diff < (1 << 62)),
            "na": u_cnt * max_na < (1 << 62),
            "da": u_cnt * max_da < (1 << 62),
            "nb": u_cnt * max_nb < (1 << 62),
            "db": u_cnt * max_db < (1 << 62),
        }
        int_counts = (na_i, da_i, nb_i, db_i, obs_na_i, obs_da_i, obs_nb_i, obs_db_i, diff_i, safe_sums)

    sym_tol = 1e-12 * max(abs(est_a) + abs(est_b), abs(delta_hat), 0.0)
    rng = np.random.default_rng(seed)
    deltas_list: list[np.ndarray] = []
    less_count = 0
    eq_count = 0
    done = 0
    while done < n_resamples:
        b_cur = min(_BOOTSTRAP_CHUNK, n_resamples - done)
        idx = rng.integers(0, u_cnt, size=(b_cur, u_cnt))
        s_da = np.sum(da[idx], axis=1)
        if same_den:
            valid = s_da > 0.0
            if np.any(valid):
                v_idx = idx[valid]
                if diff is None:
                    raise RuntimeError("same_den bootstrap requires non-null diff array")
                s_diff = np.sum(diff[v_idx], axis=1)
                s_dv = s_da[valid]
                chunk_d = scale * (s_diff / s_dv)
                deltas_list.append(chunk_d)
                if int_counts is not None:
                    _, da_i, _, _, obs_na_i, obs_da_i, obs_nb_i, _, diff_i, safe_sums = int_counts
                    obs_diff_i = obs_nb_i - obs_na_i
                    s_d_i = _row_sums_exact(diff_i, v_idx, safe_int64=safe_sums["diff"])
                    s_n_i = _row_sums_exact(da_i, v_idx, safe_int64=safe_sums["da"])
                    lt_c, eq_c = _exact_int_tie_counts_same_den(s_d_i, s_n_i, obs_diff_i, obs_da_i, scale)
                elif sym_tol == 0.0:
                    lt_c = int(np.sum(chunk_d < delta_hat))
                    eq_c = int(np.sum(chunk_d == delta_hat))
                else:
                    lt_c = int(np.sum(chunk_d < (delta_hat - sym_tol)))
                    eq_c = int(np.sum(np.abs(chunk_d - delta_hat) <= sym_tol))
                less_count += lt_c
                eq_count += eq_c
        else:
            s_db = np.sum(db[idx], axis=1)
            valid = (s_da > 0.0) & (s_db > 0.0)
            if np.any(valid):
                v_idx = idx[valid]
                s_na = np.sum(na[v_idx], axis=1)
                s_nb = np.sum(nb[v_idx], axis=1)
                s_dav, s_dbv = s_da[valid], s_db[valid]
                chunk_d = scale * (s_nb / s_dbv - s_na / s_dav)
                deltas_list.append(chunk_d)
                if int_counts is not None:
                    na_i, da_i, nb_i, db_i, obs_na_i, obs_da_i, obs_nb_i, obs_db_i, _, safe_sums = int_counts
                    lt_c, eq_c = _exact_int_tie_counts_diff_den(
                        _row_sums_exact(na_i, v_idx, safe_int64=safe_sums["na"]),
                        _row_sums_exact(da_i, v_idx, safe_int64=safe_sums["da"]),
                        _row_sums_exact(nb_i, v_idx, safe_int64=safe_sums["nb"]),
                        _row_sums_exact(db_i, v_idx, safe_int64=safe_sums["db"]),
                        obs_na_i,
                        obs_da_i,
                        obs_nb_i,
                        obs_db_i,
                        scale,
                    )
                elif sym_tol == 0.0:
                    lt_c = int(np.sum(chunk_d < delta_hat))
                    eq_c = int(np.sum(chunk_d == delta_hat))
                else:
                    lt_c = int(np.sum(chunk_d < (delta_hat - sym_tol)))
                    eq_c = int(np.sum(np.abs(chunk_d - delta_hat) <= sym_tol))
                less_count += lt_c
                eq_count += eq_c
        done += b_cur

    boot_deltas = np.concatenate(deltas_list) if deltas_list else np.empty(0, dtype=np.float64)
    n_eff = int(boot_deltas.size)

    loo_da = tot_da - da
    loo_db = tot_db - db
    loo_ok = (loo_da > 0.0) & (loo_db > 0.0)
    if n_eff < 2 or not bool(np.all(loo_ok)):
        return {
            "n_utterances": n_utterances,
            "independent_clusters": u_cnt,
            "n_effective_resamples": n_eff,
            "inference_available": False,
            "estimate_a": est_a,
            "estimate_b": est_b,
            "delta": delta_hat,
            "rel_delta_pct": float(rel_pct) if rel_pct is not None else None,
            "se": None,
            "ci_percentile": [None, None],
            "ci_bca": [None, None],
            "p_value": float(perm["p_value"]),
            "sign_flip_exact": bool(perm["exact"]),
            "jackknife_influence": [],
        }

    boot_sorted = np.sort(boot_deltas)
    se = float(np.std(boot_sorted, ddof=1))
    lo_q, hi_q = alpha / 2.0, 1.0 - alpha / 2.0
    ci_pct = [float(np.quantile(boot_sorted, lo_q)), float(np.quantile(boot_sorted, hi_q))]

    if same_den:
        if diff is None:
            raise RuntimeError("same_den jackknife requires non-null diff array")
        loo_deltas = scale * ((float(np.sum(diff)) - diff) / loo_da)
    else:
        loo_deltas = scale * ((tot_nb - nb) / loo_db - (tot_na - na) / loo_da)
    influence = (u_cnt - 1) * (delta_hat - loo_deltas)

    spread = float(boot_sorted[-1] - boot_sorted[0])
    if spread == 0.0:
        z0 = 0.0
        acc = 0.0
        ci_bca = [float(delta_hat), float(delta_hat)]
    else:
        prop = float(np.clip((less_count + 0.5 * eq_count) / n_eff, 0.5 / n_eff, 1.0 - 0.5 / n_eff))
        z0 = float(norm.ppf(prop))
        j_diff = float(np.mean(loo_deltas)) - loo_deltas
        max_j = float(np.max(np.abs(j_diff)))
        if max_j <= 1e-15 * abs(delta_hat):
            acc = 0.0
        else:
            u = j_diff / max_j
            acc = float(np.sum(u**3) / (6.0 * (float(np.sum(u**2)) ** 1.5)))

        p_lo, p_hi = _bca_quantile_probs(z0, acc, alpha, n_eff)
        ci_bca = [
            float(np.quantile(boot_sorted, p_lo)),
            float(np.quantile(boot_sorted, p_hi)),
        ]

    return {
        "n_utterances": n_utterances,
        "independent_clusters": u_cnt,
        "n_effective_resamples": n_eff,
        "inference_available": True,
        "estimate_a": est_a,
        "estimate_b": est_b,
        "delta": delta_hat,
        "rel_delta_pct": float(rel_pct) if rel_pct is not None else None,
        "se": se,
        "ci_percentile": ci_pct,
        "ci_bca": ci_bca,
        "p_value": float(perm["p_value"]),
        "sign_flip_exact": bool(perm["exact"]),
        "jackknife_influence": [float(x) for x in influence],
        "_cluster_keys": cluster_keys,
        "_boot_sorted": boot_sorted.tolist(),
        "_bca_params": {"z0": z0, "acc": acc},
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
        stat, p = wilcoxon(diffs, zero_method="wilcox", alternative="two-sided", method="auto")
        wilcoxon_p = float(p)
        wilcoxon_stat = float(stat)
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
    pa = _binary_flags(pass_a, "pass_a")
    pb = _binary_flags(pass_b, "pass_b")
    if pa.size != pb.size:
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
        pmf_edge = float(binom.pmf(k_min, discord, 0.5))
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
    cluster_ids: Sequence[Any] | None = None,
) -> dict[str, Any]:
    """Cluster-aggregated paired bootstrap & permutation test for streaming mean and p90 word commit lag."""
    _check_alpha(alpha)
    if len(lags_a_by_utt) != len(lags_b_by_utt):
        raise ValueError("lags_a_by_utt and lags_b_by_utt must have identical utterance count")
    if cluster_ids is not None and len(cluster_ids) != len(lags_a_by_utt):
        raise ValueError(f"cluster_ids ({len(cluster_ids)}) must match utterance count ({len(lags_a_by_utt)})")

    kept_a: list[np.ndarray] = []
    kept_b: list[np.ndarray] = []
    kept_cids: list[Any] = []
    for idx, (la, lb) in enumerate(zip(lags_a_by_utt, lags_b_by_utt, strict=True)):
        aa = _finite_1d(la, "lags_a")
        bb = _finite_1d(lb, "lags_b")
        if aa.size > 0 and bb.size > 0:
            kept_a.append(aa)
            kept_b.append(bb)
            if cluster_ids is not None:
                kept_cids.append(cluster_ids[idx])

    n_utts = len(kept_a)
    if n_utts == 0:
        return {"n_utterances": 0, "independent_clusters": 0, "mean_ms": None, "p90_ms": None}

    if cluster_ids is not None:
        _, groups = _canonical_sorted_clusters(kept_cids)
        clusters_a = [np.concatenate([kept_a[i] for i in pos]) for pos in groups]
        clusters_b = [np.concatenate([kept_b[i] for i in pos]) for pos in groups]
    else:
        clusters_a = kept_a
        clusters_b = kept_b

    u_cnt = len(clusters_a)
    sum_a = np.array([float(np.sum(c)) for c in clusters_a], dtype=np.float64)
    cnt_a = np.array([float(c.size) for c in clusters_a], dtype=np.float64)
    sum_b = np.array([float(np.sum(c)) for c in clusters_b], dtype=np.float64)
    cnt_b = np.array([float(c.size) for c in clusters_b], dtype=np.float64)
    mean_res = paired_ratio_bootstrap(
        sum_a, cnt_a, sum_b, cnt_b, scale=1.0, alpha=alpha, n_resamples=n_resamples, seed=seed
    )
    mean_res["n_utterances"] = n_utts
    mean_res["independent_clusters"] = u_cnt

    pool_a = np.concatenate(clusters_a)
    pool_b = np.concatenate(clusters_b)

    def _p90_inverted_cdf_idx(n_elems: int) -> int:
        return max(0, int(math.ceil(0.90 * n_elems)) - 1)

    def _p90_1d(arr: np.ndarray) -> float:
        k = _p90_inverted_cdf_idx(int(arr.size))
        return float(np.partition(arr, k)[k])

    p90_a = _p90_1d(pool_a)
    p90_b = _p90_1d(pool_b)
    p90_delta = p90_b - p90_a

    lens_a = np.array([c.size for c in clusters_a], dtype=np.intp)
    lens_b = np.array([c.size for c in clusters_b], dtype=np.intp)
    same_len_a = bool(np.all(lens_a == lens_a[0]))
    same_len_b = bool(np.all(lens_b == lens_b[0]))

    def _csr_p90_rows(
        flat: np.ndarray,
        offs: np.ndarray,
        lens: np.ndarray,
        idx_mat: np.ndarray,
    ) -> np.ndarray:
        n_rows = int(idx_mat.shape[0])
        out = np.empty(n_rows, dtype=np.float64)
        for r_i in range(n_rows):
            pick = idx_mat[r_i]
            ls = lens[pick]
            total = int(np.sum(ls))
            cum = np.cumsum(ls)
            starts = cum - ls
            gather = np.arange(total, dtype=np.intp) - np.repeat(starts, ls) + np.repeat(offs[pick], ls)
            buf = flat[gather]
            k = _p90_inverted_cdf_idx(total)
            buf.partition(k)
            out[r_i] = float(buf[k])
        return out

    offs_a = np.zeros(u_cnt, dtype=np.intp)
    offs_a[1:] = np.cumsum(lens_a[:-1])
    offs_b = np.zeros(u_cnt, dtype=np.intp)
    offs_b[1:] = np.cumsum(lens_b[:-1])

    q_reps = min(n_resamples, 4000)
    rng = np.random.default_rng(seed + 7)
    picks = rng.integers(0, u_cnt, size=(q_reps, u_cnt))
    p90_deltas = np.empty(q_reps, dtype=np.float64)
    chunk_sz = 512

    if same_len_a and same_len_b:
        mat_a = np.stack(clusters_a, axis=0)
        mat_b = np.stack(clusters_b, axis=0)
        tot_a = u_cnt * int(lens_a[0])
        tot_b = u_cnt * int(lens_b[0])
        k_a = _p90_inverted_cdf_idx(tot_a)
        k_b = _p90_inverted_cdf_idx(tot_b)
        for s0 in range(0, q_reps, chunk_sz):
            s1 = min(q_reps, s0 + chunk_sz)
            pk = picks[s0:s1]
            sa = mat_a[pk].reshape(s1 - s0, tot_a)
            sb = mat_b[pk].reshape(s1 - s0, tot_b)
            sa.partition(k_a, axis=1)
            sb.partition(k_b, axis=1)
            p90_deltas[s0:s1] = sb[:, k_b] - sa[:, k_a]
    else:
        qa_arr = _csr_p90_rows(pool_a, offs_a, lens_a, picks)
        qb_arr = _csr_p90_rows(pool_b, offs_b, lens_b, picks)
        p90_deltas[:] = qb_arr - qa_arr

    lo_q, hi_q = alpha / 2.0, 1.0 - alpha / 2.0
    p90_ci = [float(np.quantile(p90_deltas, lo_q)), float(np.quantile(p90_deltas, hi_q))]

    obs_abs = abs(p90_delta)
    tol = max(1e-12, 1e-11 * max(abs(p90_a), abs(p90_b), obs_abs))
    thresh = obs_abs - tol

    def _eval_swap_matrix(swaps: np.ndarray, *, weight: int) -> int:
        n_rows = int(swaps.shape[0])
        if same_len_a and same_len_b and int(lens_a[0]) == int(lens_b[0]):
            mat_ab = np.stack([np.stack(clusters_a, axis=0), np.stack(clusters_b, axis=0)], axis=0)
            tot = u_cnt * int(lens_a[0])
            k_ab = _p90_inverted_cdf_idx(tot)
            col_idx = np.arange(u_cnt, dtype=np.intp)[None, :]
            ext = 0
            for s0 in range(0, n_rows, chunk_sz):
                s1 = min(n_rows, s0 + chunk_sz)
                sw = swaps[s0:s1]
                pa = mat_ab[sw, col_idx].reshape(s1 - s0, tot)
                pb = mat_ab[1 - sw, col_idx].reshape(s1 - s0, tot)
                pa.partition(k_ab, axis=1)
                pb.partition(k_ab, axis=1)
                ext += int(np.count_nonzero(np.abs(pb[:, k_ab] - pa[:, k_ab]) >= thresh))
            return ext * weight

        pool_ab = np.concatenate([pool_a, pool_b])
        offs_ab = np.stack([offs_a, offs_b + pool_a.size], axis=0)
        lens_ab = np.stack([lens_a, lens_b], axis=0)
        ext = 0
        for r_i in range(n_rows):
            sw = swaps[r_i]
            cols = np.arange(u_cnt, dtype=np.intp)
            la = lens_ab[sw, cols]
            lb = lens_ab[1 - sw, cols]
            oa = offs_ab[sw, cols]
            ob = offs_ab[1 - sw, cols]
            ta = int(np.sum(la))
            tb = int(np.sum(lb))
            ca = np.cumsum(la)
            cb = np.cumsum(lb)
            ga = np.arange(ta, dtype=np.intp) - np.repeat(ca - la, la) + np.repeat(oa, la)
            gb = np.arange(tb, dtype=np.intp) - np.repeat(cb - lb, lb) + np.repeat(ob, lb)
            ba = pool_ab[ga]
            bb = pool_ab[gb]
            ka = _p90_inverted_cdf_idx(ta)
            kb = _p90_inverted_cdf_idx(tb)
            ba.partition(ka)
            bb.partition(kb)
            if abs(float(bb[kb]) - float(ba[ka])) >= thresh:
                ext += weight
        return ext

    if obs_abs <= 1e-12:
        p90_p_value = 1.0
        p90_exact = True
    elif u_cnt <= 12:
        half_states = 1 << (u_cnt - 1)
        swaps = np.zeros((half_states, u_cnt), dtype=np.intp)
        if u_cnt > 1:
            masks = np.arange(half_states, dtype=np.int64)[:, None]
            swaps[:, 1:] = (masks >> np.arange(u_cnt - 1, dtype=np.int64)) & 1
        extreme = _eval_swap_matrix(swaps, weight=2)
        p90_p_value = float(extreme / float(1 << u_cnt))
        p90_exact = True
    else:
        q_perm = max(2000, min(n_resamples, 10000))
        rng_p = np.random.default_rng(seed + 13)
        swaps = rng_p.integers(0, 2, size=(q_perm, u_cnt))
        extreme = _eval_swap_matrix(swaps, weight=1)
        p90_p_value = float((1 + extreme) / (1 + q_perm))
        p90_exact = False

    infer_ok = u_cnt >= 2
    p90_boot_sorted = np.sort(p90_deltas).tolist() if infer_ok else []
    return {
        "n_utterances": n_utts,
        "independent_clusters": u_cnt,
        "mean_ms": mean_res,
        "p90_ms": {
            "n_utterances": n_utts,
            "independent_clusters": u_cnt,
            "inference_available": infer_ok,
            "alpha": alpha,
            "estimate_a": p90_a,
            "estimate_b": p90_b,
            "delta": p90_delta,
            "se": float(np.std(p90_deltas, ddof=1)) if (infer_ok and q_reps > 1) else None,
            "ci_percentile": p90_ci,
            "p_value": p90_p_value if infer_ok else None,
            "sign_flip_exact": p90_exact if infer_ok else None,
            "_boot_sorted": p90_boot_sorted,
        },
    }


def _bca_ni_upper_bound_and_p(
    boot_sorted: np.ndarray,
    z0: float,
    acc: float,
    margin: float,
    alpha: float,
) -> tuple[float, bool, float]:
    """One-sided `(1 - alpha)` BCa upper bound `U_{1-alpha} < margin` and its exact dual p-value."""
    n = int(boot_sorted.size)
    p_min = 0.5 / float(n)
    p_max = 1.0 - p_min
    p_hi = _bca_prob_for_quantile(z0, acc, 1.0 - alpha, p_min, p_max)
    bound = float(np.quantile(boot_sorted, p_hi))
    passed = bound < margin

    if float(np.quantile(boot_sorted, p_min)) >= margin:
        p_ni = 1.0
    elif float(np.quantile(boot_sorted, p_max)) < margin:
        p_ni = 0.0 if boot_sorted[-1] == boot_sorted[0] else (1.0 / float(n + 1))
    else:
        i_ge = int(np.searchsorted(boot_sorted, margin, side="left"))
        if i_ge == 0:
            p_ni = 1.0
        else:
            lo_v, hi_v = float(boot_sorted[i_ge - 1]), float(boot_sorted[i_ge])
            t = (margin - lo_v) / (hi_v - lo_v) if hi_v > lo_v else 0.0
            p_star = ((i_ge - 1) + t) / float(max(n - 1, 1))
            if p_star <= p_min:
                p_ni = 1.0
            elif p_star >= p_max:
                p_ni = 1.0 / float(n + 1)
            else:
                w = float(norm.ppf(p_star))
                dz = w - z0
                denom = 1.0 + acc * dz
                if denom <= 1e-12:
                    p_ni = 1.0 if acc > 0.0 else (1.0 / float(n + 1))
                else:
                    z_q = (dz / denom) - z0
                    p_ni = float(np.clip(norm.cdf(-z_q), 1.0 / float(n + 1), 1.0))
    return bound, bool(passed), p_ni


def tost_non_inferiority(
    boot_result: dict[str, Any],
    *,
    margin: float,
    higher_is_better: bool = False,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """One-sided non-inferiority gate H0: adverse delta >= margin, aligned cleanly across bound and p-value."""
    _check_alpha(alpha)
    if not (math.isfinite(margin) and margin > 0.0):
        raise ValueError(f"margin must be finite and > 0, got {margin!r}")

    delta = boot_result.get("delta")
    clusters = boot_result.get("independent_clusters")
    n_utts = boot_result.get("n_utterances")
    eff_n = clusters if clusters is not None else n_utts
    has_ci_bca = "ci_bca" in boot_result
    has_ci_pct = "ci_percentile" in boot_result
    ci_bca = boot_result.get("ci_bca") or [None, None]
    ci_pct = boot_result.get("ci_percentile") or [None, None]
    ci_avail = (ci_bca[0] is not None and ci_bca[1] is not None) if has_ci_bca else (
        ci_pct[0] is not None and ci_pct[1] is not None if has_ci_pct else True
    )
    for ci in (ci_bca, ci_pct):
        if any(v is not None and not math.isfinite(v) for v in ci):
            raise ValueError("non-finite confidence interval")
    raw_boot = boot_result.get("_boot_sorted")
    se_val = boot_result.get("se")
    if se_val is not None and (not math.isfinite(se_val) or se_val < 0):
        raise ValueError("se must be finite and non-negative")
    boot_arr = _finite_1d(raw_boot, "_boot_sorted") if raw_boot is not None else None
    if boot_arr is not None and np.any(boot_arr[1:] < boot_arr[:-1]):
        raise ValueError("_boot_sorted must be sorted")
    if (
        boot_result.get("inference_available") is False
        or (raw_boot is None and se_val is None)
        or (raw_boot is not None and len(raw_boot) < 2)
        or (raw_boot is not None and raw_boot[0] != raw_boot[-1] and alpha <= 1 / (len(raw_boot) + 1))
        or (eff_n is not None and int(eff_n) < 2)
        or delta is None
        or not math.isfinite(float(delta))
        or not ci_avail
    ):
        return {
            "passed": False,
            "margin": float(margin),
            "higher_is_better": higher_is_better,
            "alpha": alpha,
            "method": "unavailable",
            "inference_available": False,
            "confidence_bound": None,
            "p_non_inferior": None,
        }

    if boot_arr is not None:
        bca_params = boot_result.get("_bca_params")
        if bca_params is not None:
            if not all(math.isfinite(bca_params.get(k, math.nan)) for k in ("z0", "acc")):
                raise ValueError("invalid BCa parameters")
            z0 = float(bca_params["z0"])
            acc = float(bca_params["acc"])
            method = "bca"
        else:
            z0 = 0.0
            acc = 0.0
            method = "percentile"

        if not higher_is_better:
            bound, passed, p_ni = _bca_ni_upper_bound_and_p(boot_arr, z0, acc, float(margin), alpha)
        else:
            neg_bound, passed, p_ni = _bca_ni_upper_bound_and_p(-boot_arr[::-1], -z0, -acc, float(margin), alpha)
            bound = -neg_bound
        return {
            "passed": bool(passed),
            "margin": float(margin),
            "higher_is_better": higher_is_better,
            "alpha": alpha,
            "method": method,
            "inference_available": True,
            "confidence_bound": float(bound),
            "p_non_inferior": float(p_ni),
        }

    # Summary-only dict fallback: use normal approximation consistently for BOTH bound and p-value.
    if se_val is not None and se_val > 0.0:
        se_f = float(se_val)
        z_crit = float(norm.ppf(1.0 - alpha))
        if not higher_is_better:
            bound = float(delta) + z_crit * se_f
            passed = bound < margin
            p_ni = float(norm.cdf((float(delta) - margin) / se_f))
        else:
            bound = float(delta) - z_crit * se_f
            passed = bound > -margin
            p_ni = float(norm.sf((float(delta) + margin) / se_f))
    else:
        bound = float(delta)
        passed = (bound < margin) if not higher_is_better else (bound > -margin)
        p_ni = 0.0 if passed else 1.0
    return {
        "passed": bool(passed),
        "margin": float(margin),
        "higher_is_better": higher_is_better,
        "alpha": alpha,
        "method": "normal",
        "inference_available": True,
        "confidence_bound": float(bound),
        "p_non_inferior": float(p_ni),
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
    cluster_ids: Sequence[Any] | None = None,
) -> dict[str, Any]:
    """Delta-method cluster MDE, intra-cluster design effect, and required cluster counts."""
    _check_alpha(alpha)
    if not (math.isfinite(power) and 0.0 < power < 1.0):
        raise ValueError(f"power must lie in (0, 1), got {power!r}")
    na_full = _finite_1d(num_a, "num_a")
    da_full = _finite_1d(den_a, "den_a")
    if na_full.size != da_full.size:
        raise ValueError("num_a and den_a must have equal length")
    if cluster_ids is not None and len(cluster_ids) != na_full.size:
        raise ValueError(f"cluster_ids ({len(cluster_ids)}) must match input length ({na_full.size})")
    if (num_b is None) != (den_b is None):
        raise ValueError("num_b and den_b must be supplied together")
    if not math.isfinite(scale) or scale <= 0.0 or np.any(da_full < 0):
        raise ValueError("expected positive finite scale and non-negative denominators")
    keep = da_full > 0.0
    nb = db = None
    if num_b is not None and den_b is not None:
        nb_full = _finite_1d(num_b, "num_b")
        db_full = _finite_1d(den_b, "den_b")
        if nb_full.size != na_full.size or db_full.size != na_full.size:
            raise ValueError("num_b and den_b must match num_a length")

        if np.any(db_full < 0):
            raise ValueError("denominators must be non-negative")
        keep |= db_full > 0.0
        nb, db = nb_full[keep], db_full[keep]
    na, da = na_full[keep], da_full[keep]
    n_rows = int(na.size)

    if cluster_ids is not None and n_rows > 0:
        kept_cids = [cid for cid, k in zip(cluster_ids, keep.tolist(), strict=True) if k]
        _, groups = _canonical_sorted_clusters(kept_cids)
        na = np.array([float(np.sum(na[g])) for g in groups], dtype=np.float64)
        da = np.array([float(np.sum(da[g])) for g in groups], dtype=np.float64)
        if nb is not None and db is not None:
            nb = np.array([float(np.sum(nb[g])) for g in groups], dtype=np.float64)
            db = np.array([float(np.sum(db[g])) for g in groups], dtype=np.float64)

    u_cnt = int(na.size)
    tot_w = float(np.sum(da))
    if u_cnt < 2 or tot_w <= 0.0 or (db is not None and not np.any(db > 0)):
        return {
            "n_utterances": n_rows,
            "independent_clusters": u_cnt,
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

    if nb is not None and db is not None:
        tot_wb = float(np.sum(db))
        p_b = float(np.sum(nb)) / tot_wb
        z_diff = (nb - p_b * db) / tot_wb - (na - p_a * da) / tot_w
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
        "n_utterances": n_rows,
        "independent_clusters": u_cnt,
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
    ucb_cap: float | None = None,
) -> dict[str, Any]:
    """Proper scoring rules (ECE, MCE, Brier, NLL) + tie-unbiased AURC and exact-boundary fast_confidence tau*."""
    if len(confidences) != len(correct):
        raise ValueError(f"{len(confidences)} confidences for {len(correct)} correctness flags")
    if not 0 <= target_risk <= 1 or not 0 < confidence_level < 1:
        raise ValueError("target_risk must be in [0, 1] and confidence_level in (0, 1)")
    if ucb_cap is not None and (not math.isfinite(ucb_cap) or not 0.0 <= ucb_cap <= 1.0):
        raise ValueError(f"ucb_cap must be finite and in [0, 1], got {ucb_cap!r}")
    flags = _binary_flags(correct, "correct")
    pairs = [(float(c), ok) for c, ok in zip(confidences, flags, strict=True) if c is not None]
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

    order = np.argsort(-confs, kind="mergesort")
    sorted_confs = confs[order]
    sorted_errors = 1.0 - hits[order]
    cum_errors = np.cumsum(sorted_errors)

    # Expected AURC under uniform random tie-breaking within identical-confidence groups.
    expected_errors = np.empty(n_words, dtype=np.float64)
    g_start = 0
    while g_start < n_words:
        g_val = sorted_confs[g_start]
        g_end = g_start + 1
        while g_end < n_words and sorted_confs[g_end] == g_val:
            g_end += 1
        expected_errors[g_start:g_end] = float(np.mean(sorted_errors[g_start:g_end]))
        g_start = g_end
    ks = np.arange(1, n_words + 1, dtype=np.float64)
    aurc = float(np.mean(np.cumsum(expected_errors) / ks))

    n_correct = int(np.sum(hits))
    oracle_errors = np.concatenate(
        [np.zeros(n_correct, dtype=np.float64), np.ones(n_words - n_correct, dtype=np.float64)]
    )
    oracle_aurc = float(np.mean(np.cumsum(oracle_errors) / ks))
    e_aurc = float(max(0.0, aurc - oracle_aurc))

    eff_ucb_cap = min(1.0, 2.0 * target_risk) if ucb_cap is None else float(ucb_cap)
    alpha_cp = 1.0 - confidence_level
    best_tau: float | None = None
    best_cov = 0.0
    best_emp_risk: float | None = None
    best_ucb: float | None = None
    for k in range(n_words, 0, -1):
        if k < n_words and sorted_confs[k] == sorted_confs[k - 1]:
            continue
        err_k = int(cum_errors[k - 1])
        emp_r = err_k / float(k)
        if emp_r > target_risk:
            continue
        if err_k == 0:
            ucb = -math.expm1(math.log(alpha_cp) / k)
        elif err_k >= k:
            ucb = 1.0
        else:
            ucb = float(beta_dist.ppf(1.0 - alpha_cp, err_k + 1, k - err_k))
        if ucb <= eff_ucb_cap:
            best_tau = float(sorted_confs[k - 1])
            best_cov = 100.0 * k / float(n_words)
            best_emp_risk = emp_r
            best_ucb = ucb
            break

    return {
        "n_words": n_words,
        "accuracy_pct": round(100.0 * float(np.mean(hits)), 2),
        "mean_confidence_pct": round(100.0 * float(np.mean(confs)), 2),
        "ece": ece,
        "mce": round(float(mce), 4),
        "brier": round(brier, 5),
        "nll": round(nll, 5),
        "aurc": round(aurc, 5),
        "oracle_aurc": round(oracle_aurc, 5),
        "e_aurc": round(e_aurc, 5),
        "target_risk": target_risk,
        "ucb_cap": eff_ucb_cap,
        "recommended_fast_confidence": best_tau,
        "fast_commit_coverage_pct": round(best_cov, 2) if best_tau is not None else 0.0,
        "fast_commit_empirical_risk": round(best_emp_risk, 5) if best_emp_risk is not None else None,
        "fast_commit_ucb": round(best_ucb, 5) if best_ucb is not None else None,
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
        "ece": ece,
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
