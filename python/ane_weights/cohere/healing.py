"""Deterministic introspectable quantization-healing FSM, Sigma_X-GPTQ W4 solver, and teacher-student KL loss."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from ane_weights.gptq import (
    batched_greedy_d2_kmeans_1d_fp16,
    gptq_quantize_matrix,
    oas_uncentered_moment,
    quantize_groups_to_sorted_lut,
)


class HealingState(StrEnum):
    IDLE = "idle"
    BASELINE_LOCKED = "baseline_locked"
    BODY_GPTQ = "body_gptq"
    HEAD_DISTILL = "head_distill"
    GATED_PASS = "gated_pass"
    ROLLED_BACK = "rolled_back"


class HealingEvent(StrEnum):
    LOCK_STOCK_BASELINE = "lock_stock_baseline"
    GPTQ_COMPLETED = "gptq_completed"
    GPTQ_NUMERICAL_FAULT = "gptq_numerical_fault"
    HEAD_DISTILL_COMPLETED = "head_distill_completed"
    GATE_PASSED = "gate_passed"
    GATE_REGRESSED = "gate_regressed"
    RESET = "reset"


class HealingEffect(StrEnum):
    NONE = "none"
    RUN_SIGMA_X_GPTQ = "run_sigma_x_gptq"
    RUN_HEAD_KL_HEALING = "run_head_kl_healing"
    RUN_PAIRED_BOOTSTRAP_GATE = "run_paired_bootstrap_gate"
    COMMIT_HEALED_BUNDLE = "commit_healed_bundle"
    RESTORE_STOCK_BASELINE = "restore_stock_baseline"


@dataclass(frozen=True)
class HealingIntrospection:
    """Wait-free value snapshot of the quantization-healing FSM (Step 4.5)."""

    state: HealingState
    transitions: int
    last_event: HealingEvent | None


def healing_step(state: HealingState, event: HealingEvent) -> tuple[HealingState, HealingEffect]:
    """Pure exhaustive `(State, Event) -> (NextState, Effect)` transition table; reads zero clocks, RNG, or I/O."""
    match (state, event):
        case (
            HealingState.IDLE
            | HealingState.BASELINE_LOCKED
            | HealingState.BODY_GPTQ
            | HealingState.HEAD_DISTILL
            | HealingState.GATED_PASS
            | HealingState.ROLLED_BACK,
            HealingEvent.RESET,
        ):
            return HealingState.IDLE, HealingEffect.NONE
        case (HealingState.IDLE, HealingEvent.LOCK_STOCK_BASELINE):
            return HealingState.BODY_GPTQ, HealingEffect.RUN_SIGMA_X_GPTQ
        case (
            HealingState.IDLE,
            HealingEvent.GPTQ_COMPLETED
            | HealingEvent.GPTQ_NUMERICAL_FAULT
            | HealingEvent.HEAD_DISTILL_COMPLETED
            | HealingEvent.GATE_PASSED
            | HealingEvent.GATE_REGRESSED,
        ):
            return HealingState.IDLE, HealingEffect.NONE
        case (HealingState.BASELINE_LOCKED, HealingEvent.LOCK_STOCK_BASELINE):
            return HealingState.BODY_GPTQ, HealingEffect.RUN_SIGMA_X_GPTQ
        case (HealingState.BASELINE_LOCKED, HealingEvent.GATE_PASSED):
            return HealingState.GATED_PASS, HealingEffect.COMMIT_HEALED_BUNDLE
        case (HealingState.BASELINE_LOCKED, HealingEvent.GATE_REGRESSED):
            return HealingState.ROLLED_BACK, HealingEffect.RESTORE_STOCK_BASELINE
        case (
            HealingState.BASELINE_LOCKED,
            HealingEvent.GPTQ_COMPLETED
            | HealingEvent.GPTQ_NUMERICAL_FAULT
            | HealingEvent.HEAD_DISTILL_COMPLETED,
        ):
            return HealingState.BASELINE_LOCKED, HealingEffect.NONE
        case (HealingState.BODY_GPTQ, HealingEvent.GPTQ_COMPLETED):
            return HealingState.HEAD_DISTILL, HealingEffect.RUN_HEAD_KL_HEALING
        case (HealingState.BODY_GPTQ, HealingEvent.GPTQ_NUMERICAL_FAULT | HealingEvent.GATE_REGRESSED):
            return HealingState.ROLLED_BACK, HealingEffect.RESTORE_STOCK_BASELINE
        case (
            HealingState.BODY_GPTQ,
            HealingEvent.LOCK_STOCK_BASELINE | HealingEvent.HEAD_DISTILL_COMPLETED | HealingEvent.GATE_PASSED,
        ):
            return HealingState.BODY_GPTQ, HealingEffect.NONE
        case (HealingState.HEAD_DISTILL, HealingEvent.HEAD_DISTILL_COMPLETED):
            return HealingState.BASELINE_LOCKED, HealingEffect.RUN_PAIRED_BOOTSTRAP_GATE
        case (HealingState.HEAD_DISTILL, HealingEvent.GPTQ_NUMERICAL_FAULT | HealingEvent.GATE_REGRESSED):
            return HealingState.ROLLED_BACK, HealingEffect.RESTORE_STOCK_BASELINE
        case (
            HealingState.HEAD_DISTILL,
            HealingEvent.LOCK_STOCK_BASELINE | HealingEvent.GPTQ_COMPLETED | HealingEvent.GATE_PASSED,
        ):
            return HealingState.HEAD_DISTILL, HealingEffect.NONE
        case (
            HealingState.GATED_PASS,
            HealingEvent.LOCK_STOCK_BASELINE
            | HealingEvent.GPTQ_COMPLETED
            | HealingEvent.GPTQ_NUMERICAL_FAULT
            | HealingEvent.HEAD_DISTILL_COMPLETED
            | HealingEvent.GATE_PASSED
            | HealingEvent.GATE_REGRESSED,
        ):
            return HealingState.GATED_PASS, HealingEffect.NONE
        case (
            HealingState.ROLLED_BACK,
            HealingEvent.LOCK_STOCK_BASELINE
            | HealingEvent.GPTQ_COMPLETED
            | HealingEvent.GPTQ_NUMERICAL_FAULT
            | HealingEvent.HEAD_DISTILL_COMPLETED
            | HealingEvent.GATE_PASSED
            | HealingEvent.GATE_REGRESSED,
        ):
            return HealingState.ROLLED_BACK, HealingEffect.NONE
    raise AssertionError(f"Unhandled transition: {(state, event)!r}")


class HealingFSM:
    """Single-owner deterministic FSM wrapper publishing immutable `HealingIntrospection` snapshots."""

    def __init__(self, initial: HealingState = HealingState.IDLE) -> None:
        self._state = initial
        self._transitions = 0
        self._last_event: HealingEvent | None = None

    def dispatch(self, event: HealingEvent) -> HealingEffect:
        next_state, effect = healing_step(self._state, event)
        self._state = next_state
        self._transitions += 1
        self._last_event = event
        return effect

    def snapshot(self) -> HealingIntrospection:
        return HealingIntrospection(
            state=self._state,
            transitions=self._transitions,
            last_event=self._last_event,
        )


def lloyd_1d_centroids(values: np.ndarray, n_centroids: int = 16, iters: int = 8) -> np.ndarray:
    """Deterministic quantile-seeded 1D Lloyd k-means centroids for 4-bit LUT palettization."""
    flat = values.reshape(-1)
    qs = np.linspace(0.5 / n_centroids, 1.0 - 0.5 / n_centroids, n_centroids)
    cents = np.quantile(flat, qs).astype(np.float64)
    for _ in range(iters):
        idx = np.argmin(np.abs(flat[:, None] - cents[None, :]), axis=1)
        for k in range(n_centroids):
            mask = idx == k
            if np.any(mask):
                cents[k] = float(np.mean(flat[mask]))
    return np.sort(cents)


def _estimate_spectral_top_eig(sym_pd: np.ndarray, *, n_steps: int = 16) -> float:
    d = sym_pd.shape[0]
    v = np.full(d, 1.0 / math.sqrt(float(d)), dtype=np.float64)
    rayleigh = float(np.max(np.diag(sym_pd)))
    for _ in range(n_steps):
        mv = sym_pd @ v
        nrm = float(np.linalg.norm(mv))
        if nrm <= 1e-300:
            break
        v = mv / nrm
        rayleigh = max(rayleigh, float(v @ (sym_pd @ v)))
    return max(rayleigh, 1e-300)


def solve_moment_gptq_w4(
    weight: np.ndarray,
    moment: np.ndarray,
    *,
    group_rows: int = 32,
    n_centroids: int = 16,
    damp_rel: float = 1e-2,
    block_cols: int = 64,
    actorder: bool = True,
    compute_rtn_baseline: bool = True,
    mean: np.ndarray | None = None,
    covariance: np.ndarray | None = None,
    n_eff: float | None = None,
    oas_shrink: bool = False,
    oas_iso_mix: float = 1.0,
    oas_min_shrink: float = 0.04,
    oas_base_ridge: float = 0.01,
    covariance_is_psd: bool = False,
    row_weights: np.ndarray | None = None,
    balanced_lut: bool = False,
    fixed_lut: np.ndarray | None = None,
) -> tuple[np.ndarray, float, float]:
    """Moment-native Cholesky Sigma_X-GPTQ 4-bit LUT solver minimizing tr((W - W_hat) M (W - W_hat)^T) / out_c.

    Uses an O(d^3/3) Cholesky positive-definiteness fast path (falling back to eigendecomposition only on
    rank-deficient or indefinite inputs), optional rank-1 sink-preserving Centered-OAS regularization,
    and optional J-Lens output Fisher row weights.
    """
    w = np.asarray(weight, dtype=np.float64)
    m = np.asarray(moment, dtype=np.float64)
    if w.ndim != 2 or w.shape[0] == 0 or w.shape[1] == 0:
        raise ValueError(f"weight must be a non-empty 2D matrix, got shape {w.shape}")
    out_c, in_c = w.shape
    if group_rows < 1 or out_c % group_rows != 0:
        raise ValueError(f"out_c={out_c} must be divisible by group_rows={group_rows}")
    if m.ndim != 2 or m.shape != (in_c, in_c):
        raise ValueError(f"moment must be square [{in_c}, {in_c}], got shape {m.shape}")
    if not (np.all(np.isfinite(w)) and np.all(np.isfinite(m))):
        raise ValueError("weight and moment must be finite")
    m = 0.5 * (m + m.T)
    trace = float(np.trace(m))
    if not math.isfinite(trace) or trace <= 0.0:
        raise ValueError(f"moment matrix has zero or non-positive trace: {trace}")

    chol_l: np.ndarray | None = None
    max_eig = _estimate_spectral_top_eig(m)
    if not (covariance_is_psd and oas_shrink):
        try:
            chol_l = np.linalg.cholesky(m)
        except np.linalg.LinAlgError:
            psd_probe = 0.25 * 1e-10 * float(in_c) * max_eig
            try:
                if psd_probe > 0.0:
                    np.linalg.cholesky(m + psd_probe * np.eye(in_c, dtype=np.float64))
                    m = m + psd_probe * np.eye(in_c, dtype=np.float64)
                else:
                    raise np.linalg.LinAlgError("non-positive probe")
            except np.linalg.LinAlgError:
                eigvals = np.linalg.eigvalsh(m)
                max_eig = float(eigvals[-1])
                min_eig = float(eigvals[0])
                if not (math.isfinite(max_eig) and math.isfinite(min_eig)):
                    raise ValueError("moment matrix eigenvalues are non-finite") from None
                if max_eig <= 0.0:
                    raise ValueError(f"moment matrix has zero or non-positive max eigenvalue: {max_eig}") from None
                psd_tol = 1e-10 * float(in_c) * max_eig
                if min_eig < -psd_tol:
                    raise ValueError(
                        f"moment matrix is indefinite (min_eig={min_eig:.3e} < -{psd_tol:.3e}, max_eig={max_eig:.3e})"
                    ) from None
                if min_eig < 0.0:
                    e_vals, e_vecs = np.linalg.eigh(m)
                    e_vals = np.maximum(e_vals, 0.0)
                    m = (e_vecs * e_vals) @ e_vecs.T
                    m = 0.5 * (m + m.T)

    if oas_shrink:
        eff_n = float(in_c) if n_eff is None else float(n_eff)
        mu_vec = np.zeros(in_c, dtype=np.float64) if mean is None else np.asarray(mean, dtype=np.float64)
        m_solve = oas_uncentered_moment(
            m,
            mu_vec,
            eff_n,
            covariance=covariance,
            assume_psd=covariance_is_psd,
            iso_mix=oas_iso_mix,
            min_shrink=oas_min_shrink,
            base_ridge=oas_base_ridge,
        )
        eff_damp = min(float(damp_rel), 1e-4)
        if chol_l is not None:
            del m
            m = None
    else:
        m_solve = m
        eff_damp = float(damp_rel)

    if actorder:
        perm = np.argsort(-np.diag(m_solve), kind="stable")
        inv_perm = np.argsort(perm)
        w_p = np.ascontiguousarray(w[:, perm], dtype=np.float32)
        h_p = np.ascontiguousarray(m_solve[np.ix_(perm, perm)], dtype=np.float64)
        h_p *= 2.0
        if oas_shrink or chol_l is not None:
            del m_solve
            if chol_l is not None and m is not None:
                del m
                m = None
        w_gptq_p = gptq_quantize_matrix(
            w_p,
            h_p,
            "q4",
            damp_frac=eff_damp,
            blocksize=block_cols,
            group_size=group_rows,
            n_centroids=n_centroids,
            row_weights=row_weights,
            balanced_lut=balanced_lut,
            fixed_lut=fixed_lut,
        )
        del h_p, w_p
        w_gptq = np.ascontiguousarray(w_gptq_p[:, inv_perm], dtype=np.float32)
        del w_gptq_p
    else:
        if oas_shrink:
            hess = m_solve
            hess *= 2.0
        else:
            hess = 2.0 * m_solve
        del m_solve
        if chol_l is not None and m is not None:
            del m
            m = None
        w_gptq = gptq_quantize_matrix(
            w.astype(np.float32),
            hess,
            "q4",
            damp_frac=eff_damp,
            blocksize=block_cols,
            group_size=group_rows,
            n_centroids=n_centroids,
            row_weights=row_weights,
            balanced_lut=balanced_lut,
            fixed_lut=fixed_lut,
        )
        del hess

    def _checked_quadratic_mse(diff: np.ndarray, label: str) -> float:
        if chol_l is not None:
            ql = diff @ chol_l
            raw_mse = float(np.sum(ql * ql) / float(out_c))
        else:
            if m is None:
                raise ValueError(f"solve_moment_gptq_w4 missing Hessian/Cholesky factor for {label}")
            raw_mse = float(np.sum((diff @ m) * diff) / float(out_c))
        if not math.isfinite(raw_mse):
            raise ValueError(f"solve_moment_gptq_w4 produced non-finite {label} distortion: {raw_mse}")
        frob2 = float(np.sum(diff * diff) / float(out_c))
        neg_tol = max(1e-12, 1e-10 * float(in_c) * max_eig * max(frob2, 1.0))
        if raw_mse < -neg_tol:
            raise ValueError(
                f"solve_moment_gptq_w4 produced materially negative {label} distortion ({raw_mse:.3e} < -{neg_tol:.3e})"
            )
        return max(0.0, raw_mse)

    diff_g = w - w_gptq.astype(np.float64)
    mse_gptq = _checked_quadratic_mse(diff_g, "GPTQ")

    if compute_rtn_baseline:
        ones = np.ones(in_c, dtype=np.float64)
        n_groups = out_c // group_rows
        c_rtn = batched_greedy_d2_kmeans_1d_fp16(w.reshape(n_groups, group_rows, in_c), ones, n_centroids=n_centroids)
        w_rtn = quantize_groups_to_sorted_lut(w, c_rtn, group_rows)
        diff_r = w - w_rtn
        mse_rtn = _checked_quadratic_mse(diff_r, "RTN")
    else:
        mse_rtn = float("nan")
    return w_gptq.astype(np.float32), mse_gptq, mse_rtn


def solve_block_gptq_w4(
    weight: np.ndarray,
    activations: np.ndarray,
    *,
    group_rows: int = 32,
    n_centroids: int = 16,
    damp_rel: float = 1e-2,
    block_cols: int = 64,
    actorder: bool = True,
) -> tuple[np.ndarray, float, float]:
    """Cholesky `Sigma_X`-GPTQ 4-bit LUT solver minimizing `||W X^T - W_hat X^T||_F^2`.

    Returns `(quantized_weight_f32, gptq_output_mse, naive_rtn_output_mse)`.
    """
    w = np.asarray(weight, dtype=np.float64)
    x = np.asarray(activations, dtype=np.float64)
    if w.ndim != 2 or w.shape[0] == 0 or w.shape[1] == 0:
        raise ValueError(f"weight must be a non-empty 2D matrix, got shape {w.shape}")
    out_c, in_c = w.shape
    if group_rows < 1 or out_c % group_rows != 0:
        raise ValueError(f"out_c={out_c} must be divisible by group_rows={group_rows}")
    if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] != in_c:
        raise ValueError(f"activations must be non-empty 2D [N, {in_c}], got shape {x.shape}")
    if not (np.all(np.isfinite(w)) and np.all(np.isfinite(x))):
        raise ValueError("weight and activations must be finite")

    moment = (x.T @ x) / float(max(1, x.shape[0]))
    return solve_moment_gptq_w4(
        w,
        moment,
        group_rows=group_rows,
        n_centroids=n_centroids,
        damp_rel=damp_rel,
        block_cols=block_cols,
        actorder=actorder,
        compute_rtn_baseline=True,
    )


def solve_moment_gptq_w4_linear(
    weight: np.ndarray,
    moment: np.ndarray,
    *,
    damp_rel: float = 1e-2,
    block_cols: int = 64,
    actorder: bool = True,
    compute_rtn_baseline: bool = True,
    mean: np.ndarray | None = None,
    covariance: np.ndarray | None = None,
    n_eff: float | None = None,
    oas_shrink: bool = False,
    oas_iso_mix: float = 1.0,
    oas_min_shrink: float = 0.04,
    oas_base_ridge: float = 0.01,
    covariance_is_psd: bool = False,
    clip_grid_steps: int = 19,
    min_clip_frac: float = 0.55,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Moment-native Cholesky GPTQ solver for symmetric per-channel signed INT4 (`[-7, +7]`).

    Shares the PSD check, Centered-OAS Wiener shrinkage, and `actorder` permutation with
    `solve_moment_gptq_w4`. Returns `(w_q_f32, q_int8, scale_f16, mse_gptq, mse_rtn)` where `mse_rtn`
    scores exact CoreML `absmax / 7` symmetric RTN.
    """
    from ane_weights.gptq import solve_w4_linear_gptq_matrix

    w = np.asarray(weight, dtype=np.float64)
    m = np.asarray(moment, dtype=np.float64)
    if w.ndim != 2 or w.shape[0] == 0 or w.shape[1] == 0:
        raise ValueError(f"weight must be a non-empty 2D matrix, got shape {w.shape}")
    out_c, in_c = w.shape
    if m.ndim != 2 or m.shape != (in_c, in_c):
        raise ValueError(f"moment must be square [{in_c}, {in_c}], got shape {m.shape}")
    if not (np.all(np.isfinite(w)) and np.all(np.isfinite(m))):
        raise ValueError("weight and moment must be finite")
    m = 0.5 * (m + m.T)
    trace = float(np.trace(m))
    if not math.isfinite(trace) or trace <= 0.0:
        raise ValueError(f"moment matrix has zero or non-positive trace: {trace}")

    chol_l: np.ndarray | None = None
    max_eig = _estimate_spectral_top_eig(m)
    if not (covariance_is_psd and oas_shrink):
        try:
            chol_l = np.linalg.cholesky(m)
        except np.linalg.LinAlgError:
            psd_probe = 0.25 * 1e-10 * float(in_c) * max_eig
            try:
                if psd_probe > 0.0:
                    np.linalg.cholesky(m + psd_probe * np.eye(in_c, dtype=np.float64))
                    m = m + psd_probe * np.eye(in_c, dtype=np.float64)
                else:
                    raise np.linalg.LinAlgError("non-positive probe")
            except np.linalg.LinAlgError:
                eigvals = np.linalg.eigvalsh(m)
                max_eig = float(eigvals[-1])
                min_eig = float(eigvals[0])
                if not (math.isfinite(max_eig) and math.isfinite(min_eig)):
                    raise ValueError("moment matrix eigenvalues are non-finite") from None
                if max_eig <= 0.0:
                    raise ValueError(f"moment matrix has zero or non-positive max eigenvalue: {max_eig}") from None
                psd_tol = 1e-10 * float(in_c) * max_eig
                if min_eig < -psd_tol:
                    raise ValueError(
                        f"moment matrix is indefinite (min_eig={min_eig:.3e} < -{psd_tol:.3e}, max_eig={max_eig:.3e})"
                    ) from None
                if min_eig < 0.0:
                    e_vals, e_vecs = np.linalg.eigh(m)
                    e_vals = np.maximum(e_vals, 0.0)
                    m = (e_vecs * e_vals) @ e_vecs.T
                    m = 0.5 * (m + m.T)

    if oas_shrink:
        eff_n = float(in_c) if n_eff is None else float(n_eff)
        mu_vec = np.zeros(in_c, dtype=np.float64) if mean is None else np.asarray(mean, dtype=np.float64)
        m_solve = oas_uncentered_moment(
            m,
            mu_vec,
            eff_n,
            covariance=covariance,
            assume_psd=covariance_is_psd,
            iso_mix=oas_iso_mix,
            min_shrink=oas_min_shrink,
            base_ridge=oas_base_ridge,
        )
        eff_damp = min(float(damp_rel), 1e-4)
    else:
        m_solve = m
        eff_damp = float(damp_rel)

    if actorder:
        perm = np.argsort(-np.diag(m_solve), kind="stable")
        inv_perm = np.argsort(perm)
        w_p = np.ascontiguousarray(w[:, perm], dtype=np.float32)
        h_p = np.ascontiguousarray(m_solve[np.ix_(perm, perm)], dtype=np.float64)
        h_p *= 2.0
        w_q_p, q_i8_p, sc_f16 = solve_w4_linear_gptq_matrix(
            w_p,
            h_p,
            damp_frac=eff_damp,
            blocksize=block_cols,
            clip_grid_steps=clip_grid_steps,
            min_clip_frac=min_clip_frac,
        )
        del h_p, w_p
        w_q = np.ascontiguousarray(w_q_p[:, inv_perm], dtype=np.float32)
        q_i8 = np.ascontiguousarray(q_i8_p[:, inv_perm], dtype=np.int8)
        del w_q_p, q_i8_p
    else:
        hess = m_solve * 2.0
        w_q, q_i8, sc_f16 = solve_w4_linear_gptq_matrix(
            w.astype(np.float32),
            hess,
            damp_frac=eff_damp,
            blocksize=block_cols,
            clip_grid_steps=clip_grid_steps,
            min_clip_frac=min_clip_frac,
        )
        del hess

    def _checked_quadratic_mse(diff: np.ndarray, label: str) -> float:
        if chol_l is not None:
            ql = diff @ chol_l
            raw_mse = float(np.sum(ql * ql) / float(out_c))
        else:
            raw_mse = float(np.sum((diff @ m) * diff) / float(out_c))
        if not math.isfinite(raw_mse):
            raise ValueError(f"solve_moment_gptq_w4_linear produced non-finite {label} distortion: {raw_mse}")
        frob2 = float(np.sum(diff * diff) / float(out_c))
        neg_tol = max(1e-12, 1e-10 * float(in_c) * max_eig * max(frob2, 1.0))
        if raw_mse < -neg_tol:
            raise ValueError(
                f"solve_moment_gptq_w4_linear produced materially negative {label} distortion "
                f"({raw_mse:.3e} < -{neg_tol:.3e})"
            )
        return max(0.0, raw_mse)

    mse_gptq = _checked_quadratic_mse(w - w_q.astype(np.float64), "GPTQ-W4L")
    if compute_rtn_baseline:
        absmax = np.max(np.abs(w), axis=1)
        active = absmax > 0.0
        s0_f16 = np.where(active, np.clip(absmax / 7.0, 6e-8, 65504.0), 0.0).astype(np.float16)
        s0 = s0_f16.astype(np.float64)
        inv_s0 = np.where(active & (s0 > 0.0), 1.0 / np.maximum(s0, 1e-30), 0.0)
        q0 = np.clip(np.rint(w * inv_s0[:, None]), -7.0, 7.0)
        q0[~active] = 0.0
        mse_rtn = _checked_quadratic_mse(w - q0 * s0[:, None], "RTN-W4L")
    else:
        mse_rtn = float("nan")
    return w_q, q_i8, sc_f16, mse_gptq, mse_rtn


def teacher_student_kl_loss(
    teacher_logits: np.ndarray,
    student_logits: np.ndarray,
    *,
    temperature: float = 1.5,
    top_k: int = 128,
) -> float:
    """Temperature-scaled top-K KL divergence `T^2 * KL(P_teacher^(K) || P_student)` for head healing."""
    if not (math.isfinite(temperature) and temperature > 0.0):
        raise ValueError(f"temperature must be finite and > 0, got {temperature}")
    t_raw = np.asarray(teacher_logits, dtype=np.float64)
    s_raw = np.asarray(student_logits, dtype=np.float64)
    if t_raw.shape != s_raw.shape:
        raise ValueError(f"teacher_logits shape {t_raw.shape} != student_logits shape {s_raw.shape}")
    if t_raw.ndim < 1 or t_raw.size == 0 or t_raw.shape[-1] == 0:
        raise ValueError(f"logits must be non-empty, got shape {t_raw.shape}")
    if not (np.all(np.isfinite(t_raw)) and np.all(np.isfinite(s_raw))):
        raise ValueError("teacher_logits and student_logits must be finite")
    with np.errstate(over="raise", invalid="raise"):
        try:
            t_arr = (t_raw - t_raw.max(axis=-1, keepdims=True)).reshape(-1, t_raw.shape[-1]) / temperature
            s_arr = (s_raw - s_raw.max(axis=-1, keepdims=True)).reshape(-1, s_raw.shape[-1]) / temperature
        except FloatingPointError as exc:
            raise ValueError("Temperature-scaled logits overflowed") from exc
    vocab = t_arr.shape[-1]
    k = min(max(1, top_k), vocab)
    top_idx = np.argpartition(t_arr, -k, axis=-1)[:, -k:]
    rows = np.arange(t_arr.shape[0])[:, None]
    t_top = t_arr[rows, top_idx]
    s_top = s_arr[rows, top_idx]

    # Full-vocabulary partition functions ensure probability escaping to V \ K is strictly penalized.
    t_logZ = np.log(np.sum(np.exp(t_arr), axis=-1, keepdims=True))
    s_logZ = np.log(np.sum(np.exp(s_arr), axis=-1, keepdims=True))

    log_p_top = t_top - t_logZ
    log_q_top = s_top - s_logZ
    p_top = np.exp(log_p_top)
    kl_top = np.sum(p_top * (log_p_top - log_q_top), axis=-1)

    if k < vocab:
        in_top = np.zeros_like(t_arr, dtype=bool)
        in_top[rows, top_idx] = True
        t_tail = np.where(~in_top, t_arr, -np.inf)
        s_tail = np.where(~in_top, s_arr, -np.inf)
        log_p_tail = np.logaddexp.reduce(t_tail, axis=-1) - t_logZ[:, 0]
        log_q_tail = np.logaddexp.reduce(s_tail, axis=-1) - s_logZ[:, 0]
        kl = kl_top + np.exp(log_p_tail) * (log_p_tail - log_q_tail)
    else:
        kl = kl_top
    loss = float(np.mean(kl)) * temperature * temperature
    if not math.isfinite(loss):
        raise ValueError("Non-finite temperature-scaled KL divergence")
    return loss
