"""Deterministic introspectable quantization-healing FSM, Sigma_X-GPTQ W4 solver, and teacher-student KL loss."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from ane_weights.gptq import gptq_quantize_matrix, weighted_kmeans_1d_fp16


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


def _lloyd_1d_centroids(values: np.ndarray, n_centroids: int = 16, iters: int = 8) -> np.ndarray:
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
) -> tuple[np.ndarray, float, float]:
    """Moment-native Cholesky `Sigma_X`-GPTQ 4-bit LUT solver minimizing `tr((W - W_hat) M (W - W_hat)^T) / out_c`.

    Accepts the `[in_c, in_c]` PSD second-moment / covariance matrix `moment` directly (avoiding `psd_gram_factor`
    and redundant `X^T X` reconstruction). When `actorder=True`, columns are stably permuted by descending
    `diag(moment)` before Cholesky GPTQ and unpermuted afterward: mathematically equivariant in objective,
    zero runtime cost, and preserves exact per-`group_rows` 16-entry FP16 LUT cardinality.

    Returns `(quantized_weight_f32, gptq_output_mse, naive_rtn_output_mse)`.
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

    hess = 2.0 * m
    if actorder:
        perm = np.argsort(-np.diag(hess), kind="stable")
        inv_perm = np.argsort(perm)
        w_p = np.ascontiguousarray(w[:, perm], dtype=np.float32)
        h_p = np.ascontiguousarray(hess[np.ix_(perm, perm)], dtype=np.float64)
        w_gptq_p = gptq_quantize_matrix(
            w_p,
            h_p,
            "q4",
            damp_frac=damp_rel,
            blocksize=block_cols,
            group_size=group_rows,
            n_centroids=n_centroids,
        )
        w_gptq = np.ascontiguousarray(w_gptq_p[:, inv_perm], dtype=np.float32)
    else:
        w_gptq = gptq_quantize_matrix(
            w.astype(np.float32),
            hess,
            "q4",
            damp_frac=damp_rel,
            blocksize=block_cols,
            group_size=group_rows,
            n_centroids=n_centroids,
        )

    diff_g = w - w_gptq.astype(np.float64)
    mse_gptq = max(0.0, float(np.sum((diff_g @ m) * diff_g) / float(out_c)))

    if compute_rtn_baseline:
        w_rtn = np.empty_like(w)
        ones = np.ones(in_c, dtype=np.float64)
        for r0 in range(0, out_c, group_rows):
            grp = w[r0 : r0 + group_rows]
            cents = weighted_kmeans_1d_fp16(grp, ones, n_centroids=n_centroids)
            nearest = np.argmin(np.abs(grp[..., None] - cents[None, None, :]), axis=-1)
            w_rtn[r0 : r0 + group_rows] = cents[nearest]
        diff_r = w - w_rtn
        mse_rtn = max(0.0, float(np.sum((diff_r @ m) * diff_r) / float(out_c)))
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
    t_arr = t_raw.reshape(-1, t_raw.shape[-1]) / temperature
    s_arr = s_raw.reshape(-1, s_raw.shape[-1]) / temperature
    k = min(max(1, top_k), t_arr.shape[-1])
    top_idx = np.argpartition(t_arr, -k, axis=-1)[:, -k:]
    rows = np.arange(t_arr.shape[0])[:, None]
    t_top = t_arr[rows, top_idx]
    s_top = s_arr[rows, top_idx]
    t_logZ = np.max(t_top, axis=-1, keepdims=True) + np.log(
        np.sum(np.exp(t_top - np.max(t_top, axis=-1, keepdims=True)), axis=-1, keepdims=True)
    )
    s_max = np.max(s_top, axis=-1, keepdims=True)
    s_logZ = s_max + np.log(np.sum(np.exp(s_top - s_max), axis=-1, keepdims=True))
    log_p = t_top - t_logZ
    log_q = s_top - s_logZ
    p = np.exp(log_p)
    kl = np.sum(p * (log_p - log_q), axis=-1)
    return float(np.mean(kl) * (temperature * temperature))
