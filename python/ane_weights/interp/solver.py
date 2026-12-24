"""Model-agnostic null-space weight-space solvers, quantization simulation, and sequential exact-VJP repair."""

from __future__ import annotations

import inspect
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import numpy as np
from scipy.linalg import LinAlgError, cho_factor, cho_solve
from scipy.linalg.lapack import dpocon

from ane_weights.interp.protocol import AsrDecoderAdapter, DecoderSpec, argmax_excluding_set


class WeightEditState(StrEnum):
    IDLE = "idle"
    CALIBRATED = "calibrated"
    EDITED = "edited"
    GATED_PASS = "gated_pass"
    ROLLED_BACK = "rolled_back"


class WeightEditEvent(StrEnum):
    LOAD_CALIBRATION = "load_calibration"
    SOLVE_EDIT = "solve_edit"
    NUMERICAL_FAULT = "numerical_fault"
    GATE_PASSED = "gate_passed"
    GATE_REGRESSED = "gate_regressed"
    RESET = "reset"


class WeightEditEffect(StrEnum):
    NONE = "none"
    COMPUTE_DELTA_W = "compute_delta_w"
    VERIFY_HELD_OUT = "verify_held_out"
    EXPORT_DERIVED_CHECKPOINT = "export_derived_checkpoint"
    DISCARD_EDIT = "discard_edit"


@dataclass(frozen=True)
class WeightEditIntrospection:
    """Wait-free value snapshot of the weight-space editing FSM."""

    state: WeightEditState
    transitions: int
    last_event: WeightEditEvent | None


def weight_edit_step(state: WeightEditState, event: WeightEditEvent) -> tuple[WeightEditState, WeightEditEffect]:
    """Pure exhaustive `(State, Event) -> (NextState, Effect)` transition table; reads zero clocks, RNG, or I/O."""
    match (state, event):
        case (
            WeightEditState.IDLE
            | WeightEditState.CALIBRATED
            | WeightEditState.EDITED
            | WeightEditState.GATED_PASS
            | WeightEditState.ROLLED_BACK,
            WeightEditEvent.RESET,
        ):
            return WeightEditState.IDLE, WeightEditEffect.NONE
        case (WeightEditState.IDLE, WeightEditEvent.LOAD_CALIBRATION):
            return WeightEditState.CALIBRATED, WeightEditEffect.COMPUTE_DELTA_W
        case (
            WeightEditState.IDLE,
            WeightEditEvent.SOLVE_EDIT
            | WeightEditEvent.NUMERICAL_FAULT
            | WeightEditEvent.GATE_PASSED
            | WeightEditEvent.GATE_REGRESSED,
        ):
            return WeightEditState.IDLE, WeightEditEffect.NONE
        case (WeightEditState.CALIBRATED, WeightEditEvent.SOLVE_EDIT):
            return WeightEditState.EDITED, WeightEditEffect.VERIFY_HELD_OUT
        case (WeightEditState.CALIBRATED, WeightEditEvent.NUMERICAL_FAULT | WeightEditEvent.GATE_REGRESSED):
            return WeightEditState.ROLLED_BACK, WeightEditEffect.DISCARD_EDIT
        case (WeightEditState.CALIBRATED, WeightEditEvent.LOAD_CALIBRATION | WeightEditEvent.GATE_PASSED):
            return WeightEditState.CALIBRATED, WeightEditEffect.NONE
        case (WeightEditState.EDITED, WeightEditEvent.GATE_PASSED):
            return WeightEditState.GATED_PASS, WeightEditEffect.EXPORT_DERIVED_CHECKPOINT
        case (WeightEditState.EDITED, WeightEditEvent.GATE_REGRESSED | WeightEditEvent.NUMERICAL_FAULT):
            return WeightEditState.ROLLED_BACK, WeightEditEffect.DISCARD_EDIT
        case (WeightEditState.EDITED, WeightEditEvent.LOAD_CALIBRATION | WeightEditEvent.SOLVE_EDIT):
            return WeightEditState.EDITED, WeightEditEffect.NONE
        case (
            WeightEditState.GATED_PASS,
            WeightEditEvent.LOAD_CALIBRATION
            | WeightEditEvent.SOLVE_EDIT
            | WeightEditEvent.NUMERICAL_FAULT
            | WeightEditEvent.GATE_PASSED
            | WeightEditEvent.GATE_REGRESSED,
        ):
            return WeightEditState.GATED_PASS, WeightEditEffect.NONE
        case (
            WeightEditState.ROLLED_BACK,
            WeightEditEvent.LOAD_CALIBRATION
            | WeightEditEvent.SOLVE_EDIT
            | WeightEditEvent.NUMERICAL_FAULT
            | WeightEditEvent.GATE_PASSED
            | WeightEditEvent.GATE_REGRESSED,
        ):
            return WeightEditState.ROLLED_BACK, WeightEditEffect.NONE
    raise AssertionError(f"Unhandled transition: {(state, event)!r}")


class WeightEditFSM:
    """Single-owner deterministic FSM wrapper publishing immutable `WeightEditIntrospection` snapshots."""

    def __init__(self, initial: WeightEditState = WeightEditState.IDLE) -> None:
        self._state = initial
        self._transitions = 0
        self._last_event: WeightEditEvent | None = None

    def dispatch(self, event: WeightEditEvent) -> WeightEditEffect:
        next_state, effect = weight_edit_step(self._state, event)
        self._state = next_state
        self._transitions += 1
        self._last_event = event
        return effect

    def snapshot(self) -> WeightEditIntrospection:
        return WeightEditIntrospection(
            state=self._state,
            transitions=self._transitions,
            last_event=self._last_event,
        )


@dataclass(frozen=True)
class WeightEditSolution:
    """Closed-form weight perturbation `DeltaW` with exact preservation and edit-fit diagnostics."""

    delta_w: np.ndarray
    rel_frob_norm: float
    edit_fit_mse: float
    preserve_drift_rms: float
    preserve_rel_drift: float
    nullspace_rank: int
    trust_region_scale: float
    cholesky_fallback_used: bool = False
    condition_number: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "shape": list(self.delta_w.shape),
            "rel_frob_norm": float(self.rel_frob_norm),
            "edit_fit_mse": float(self.edit_fit_mse),
            "preserve_drift_rms": float(self.preserve_drift_rms),
            "preserve_rel_drift": float(self.preserve_rel_drift),
            "nullspace_rank": int(self.nullspace_rank),
            "trust_region_scale": float(self.trust_region_scale),
            "cholesky_fallback_used": bool(self.cholesky_fallback_used),
            "condition_number": None if self.condition_number is None else float(self.condition_number),
        }


@dataclass(frozen=True)
class WeightEditPlan:
    """Immutable multi-tensor weight-space edit bundle with per-tensor solutions and audit metadata."""

    stage: str
    deltas: dict[str, np.ndarray]
    solutions: dict[str, WeightEditSolution]
    metadata: dict[str, Any]


@dataclass(frozen=True)
class CovarianceSpec:
    """Pre-validated symmetric PSD preservation covariance with optional cached eigendecomposition."""

    matrix: np.ndarray
    eigvals: np.ndarray | None = None
    eigvecs: np.ndarray | None = None
    n_samples: int = 0

    @property
    def dim(self) -> int:
        return int(self.matrix.shape[0])


def _eigh_validate_psd(
    c: np.ndarray,
    *,
    psd_tol: float,
    name: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    eigvals, eigvecs = np.linalg.eigh(c)
    if not np.all(np.isfinite(eigvals)):
        raise ValueError(f"{name} eigenvalues are non-finite")
    d = c.shape[0]
    max_eig = float(eigvals[-1])
    min_eig = float(eigvals[0])
    if max_eig < 0.0:
        raise ValueError(f"{name} is not positive semidefinite (max_eig={max_eig:.3e})")
    tol_scale = max(abs(float(psd_tol)), 1e-10 * float(d)) * max(1.0, max_eig)
    if min_eig < -tol_scale:
        raise ValueError(f"{name} is indefinite (min_eig={min_eig:.3e} < -{tol_scale:.3e}, max_eig={max_eig:.3e})")
    clamped = np.maximum(eigvals, 0.0)
    if min_eig < 0.0:
        c_clean = (eigvecs * clamped) @ eigvecs.T
        c_clean = 0.5 * (c_clean + c_clean.T)
    else:
        c_clean = c
    return c_clean, clamped, eigvecs


def prepare_covariance(
    c_preserve: np.ndarray | CovarianceSpec,
    *,
    need_eigh: bool = False,
    psd_tol: float = -1e-7,
    name: str = "c_preserve",
    n_samples: int = 0,
) -> CovarianceSpec:
    """Validates PSD `c_preserve` once and caches optional `eigh` factors for fast multi-trial sweeps.

    Uses a cheap `O(d^3/3)` shifted Cholesky check when `need_eigh=False`, falling back to `eigh` only when
    needed for boundary cases or exact null-space projection.
    """
    if isinstance(c_preserve, CovarianceSpec):
        if not need_eigh or (c_preserve.eigvals is not None and c_preserve.eigvecs is not None):
            return c_preserve
        c_clean, eigvals, eigvecs = _eigh_validate_psd(c_preserve.matrix, psd_tol=psd_tol, name=name)
        return CovarianceSpec(
            matrix=c_clean,
            eigvals=eigvals,
            eigvecs=eigvecs,
            n_samples=c_preserve.n_samples,
        )

    c = np.asarray(c_preserve, dtype=np.float64)
    if c.ndim != 2 or c.shape[0] == 0 or c.shape[0] != c.shape[1]:
        raise ValueError(f"{name} must be a non-empty square 2D matrix, got shape {c.shape}")
    if not np.all(np.isfinite(c)):
        raise ValueError(f"{name} must contain only finite values")
    c = 0.5 * (c + c.T)
    d = c.shape[0]

    if need_eigh:
        c_clean, eigvals, eigvecs = _eigh_validate_psd(c, psd_tol=psd_tol, name=name)
        return CovarianceSpec(matrix=c_clean, eigvals=eigvals, eigvecs=eigvecs, n_samples=int(n_samples))

    diag = np.diag(c)
    max_diag = float(np.max(diag))
    min_diag = float(np.min(diag))
    tol_abs = abs(float(psd_tol))
    if max_diag == 0.0 and min_diag == 0.0 and float(np.max(np.abs(c))) == 0.0:
        return CovarianceSpec(matrix=c, eigvals=None, eigvecs=None, n_samples=int(n_samples))
    if max_diag < 0.0 or min_diag < -max(tol_abs, 1e-10 * float(d)) * max(1.0, abs(max_diag)):
        # Run exact eigh to report the exact minimum eigenvalue in the error message.
        _eigh_validate_psd(c, psd_tol=psd_tol, name=name)

    shift = max(tol_abs, 1e-10 * float(d)) * max(1.0, max_diag)
    shifted = c.copy()
    shifted[np.diag_indices(d)] += shift
    try:
        cho_factor(shifted, lower=True, overwrite_a=True, check_finite=False)
        return CovarianceSpec(matrix=c, eigvals=None, eigvecs=None, n_samples=int(n_samples))
    except LinAlgError:
        c_clean, eigvals, eigvecs = _eigh_validate_psd(c, psd_tol=psd_tol, name=name)
        return CovarianceSpec(matrix=c_clean, eigvals=eigvals, eigvecs=eigvecs, n_samples=int(n_samples))


def validate_psd_covariance(cov: np.ndarray, *, name: str = "cov_preserve") -> np.ndarray:
    """Symmetrizes a square FP64 covariance matrix, verifies PSD bounds, and clamps tiny negative noise."""
    return prepare_covariance(cov, need_eigh=True, name=name).matrix


def _decompose_nullspace_basis(
    cov_preserve: np.ndarray | CovarianceSpec,
    *,
    rel_tol: float = 1e-6,
    max_preserved_rank: int | None = None,
) -> tuple[np.ndarray, CovarianceSpec, int, float]:
    if not (math.isfinite(rel_tol) and rel_tol >= 0.0):
        raise ValueError(f"rel_tol must be finite and >= 0, got {rel_tol}")
    if max_preserved_rank is not None:
        if isinstance(max_preserved_rank, bool) or not isinstance(max_preserved_rank, int) or max_preserved_rank < 0:
            raise ValueError(f"max_preserved_rank must be None or a non-negative int, got {max_preserved_rank!r}")

    spec = prepare_covariance(cov_preserve, need_eigh=True, name="c_preserve")
    if spec.eigvals is None or spec.eigvecs is None:
        raise RuntimeError("prepare_covariance(need_eigh=True) returned missing eigendecomposition")
    eigvals = spec.eigvals
    eigvecs = spec.eigvecs
    d = spec.dim
    max_eig = float(eigvals[-1])
    total_energy = float(np.sum(eigvals))

    if max_eig <= 0.0:
        return np.eye(d, dtype=np.float64), spec, d, 1.0

    thresh = rel_tol * max_eig
    above_idx = np.flatnonzero(eigvals > thresh)
    if max_preserved_rank is not None:
        preserved_idx = np.empty(0, dtype=np.intp) if max_preserved_rank == 0 else above_idx[-max_preserved_rank:]
    else:
        preserved_idx = above_idx

    is_preserved = np.zeros(d, dtype=bool)
    is_preserved[preserved_idx] = True
    null_idx = np.flatnonzero(~is_preserved)
    u_null = np.ascontiguousarray(eigvecs[:, null_idx], dtype=np.float64)
    preserved_energy_ratio = float(np.sum(eigvals[preserved_idx]) / total_energy) if total_energy > 0.0 else 1.0
    return u_null, spec, int(u_null.shape[1]), preserved_energy_ratio


def compute_nullspace_projector(
    cov_preserve: np.ndarray | CovarianceSpec,
    *,
    rel_tol: float = 1e-3,
    max_preserved_rank: int | None = None,
) -> tuple[np.ndarray, int, float]:
    """Builds orthogonal projector `P_0 = U_null @ U_null.T` onto the complement of `cov_preserve`'s preserved span."""
    u_null, _, nullspace_rank, preserved_energy_ratio = _decompose_nullspace_basis(
        cov_preserve,
        rel_tol=rel_tol,
        max_preserved_rank=max_preserved_rank,
    )
    p0 = u_null @ u_null.T
    p0 = 0.5 * (p0 + p0.T)
    return p0, nullspace_rank, preserved_energy_ratio


def solve_spd_or_lstsq(mat: np.ndarray, rhs: np.ndarray, *, strict_spd: bool) -> tuple[np.ndarray, bool, float]:
    """Solves `mat @ X = rhs` via Cholesky when SPD, else minimum-norm `lstsq`.

    Returns `(solution, cholesky_fallback_used, condition_number)` using LAPACK `dpocon`
    (O(n^2) 1-norm condition estimate) on the Cholesky fast path and SVD singular values on `lstsq`.
    """
    cholesky_fallback_used = False
    if strict_spd:
        try:
            factor = cho_factor(mat, lower=True, overwrite_a=False, check_finite=False)
            sol = np.asarray(cho_solve(factor, rhs, overwrite_b=False, check_finite=False), dtype=np.float64)
            anorm = float(np.linalg.norm(mat, ord=1))
            if anorm > 0.0 and math.isfinite(anorm):
                rcond, info = dpocon(factor[0], anorm, uplo="L")
                cond = (1.0 / float(rcond)) if (info == 0 and rcond > 0.0 and math.isfinite(rcond)) else math.inf
            else:
                cond = math.inf
            return sol, False, cond
        except LinAlgError:
            cholesky_fallback_used = True
    sol, _, rank, sv = np.linalg.lstsq(mat, rhs, rcond=1e-12)
    n_dim = min(mat.shape)
    if rank < n_dim or sv.size < n_dim or sv[-1] <= 0.0:
        cond = math.inf
    else:
        cond = float(sv[0] / sv[-1])
    return np.asarray(sol, dtype=np.float64), cholesky_fallback_used, cond


def _psd_quadratic_trace(mat: np.ndarray, cov_spec: CovarianceSpec, *, label: str) -> float:
    """Computes `tr(mat @ C @ mat^T)` cleanly using cached eigendecomposition if present, else direct contraction."""
    if cov_spec.eigvals is not None and cov_spec.eigvecs is not None:
        pos = cov_spec.eigvals > 0.0
        if not np.any(pos):
            return 0.0
        proj = mat @ (cov_spec.eigvecs[:, pos] * np.sqrt(cov_spec.eigvals[pos]))
        val = float(np.sum(proj * proj))
    else:
        val = float(np.sum((mat @ cov_spec.matrix) * mat))
    if not math.isfinite(val):
        raise ValueError(f"Non-finite quadratic trace for {label}: {val}")
    return max(0.0, val)


def _apply_trust_region(
    weight: np.ndarray,
    delta_w: np.ndarray,
    *,
    max_rel_frob_norm: float,
) -> tuple[np.ndarray, float, float]:
    w_frob = float(np.linalg.norm(weight, ord="fro"))
    dw_frob = float(np.linalg.norm(delta_w, ord="fro"))
    if not (math.isfinite(w_frob) and math.isfinite(dw_frob)):
        raise ValueError("Non-finite Frobenius norm encountered during weight edit")
    raw_rel_frob = 0.0 if dw_frob == 0.0 else dw_frob / max(w_frob, 1e-30)
    if max_rel_frob_norm > 0.0 and raw_rel_frob > max_rel_frob_norm:
        scale = max_rel_frob_norm / raw_rel_frob
        scaled = delta_w * scale
        scaled_frob = float(np.linalg.norm(scaled, ord="fro"))
        rel_frob = 0.0 if scaled_frob == 0.0 else scaled_frob / max(w_frob, 1e-30)
        return scaled, rel_frob, scale
    return delta_w, raw_rel_frob, 1.0


def solve_nullspace_weight_edit(
    w_orig: np.ndarray,
    x_edit: np.ndarray,
    delta_y: np.ndarray,
    c_preserve: np.ndarray | CovarianceSpec,
    *,
    lambda_preserve: float = 100.0,
    lambda_reg: float = 1e-2,
    nullspace_tol: float = 1e-6,
    use_exact_nullspace: bool = False,
    max_preserved_rank: int | None = None,
    max_rel_frob_norm: float = 0.05,
    sample_weights: np.ndarray | None = None,
) -> WeightEditSolution:
    """Closed-form weighted null-space / covariance-penalized weight-space solver in FP64.

    In exact null-space mode (`use_exact_nullspace=True`), uses the Woodbury/dual push-through identity
    `O(N_edit^2 * r + N_edit^3)` whenever `N_edit < r`, mathematically identical to the primal `O(r^3)` solve.
    """
    w = np.asarray(w_orig, dtype=np.float64)
    x1 = np.asarray(x_edit, dtype=np.float64)
    dy1 = np.asarray(delta_y, dtype=np.float64)
    if w.ndim != 2 or w.shape[0] == 0 or w.shape[1] == 0:
        raise ValueError(f"w_orig must be a non-empty 2D matrix, got shape {w.shape}")
    out_c, in_c = w.shape
    if x1.ndim != 2 or x1.shape[0] == 0 or x1.shape[1] != in_c:
        raise ValueError(f"x_edit must be non-empty 2D [N_edit, {in_c}], got shape {x1.shape}")
    n_edit = x1.shape[0]
    if dy1.ndim != 2 or dy1.shape != (n_edit, out_c):
        raise ValueError(f"delta_y must have shape {(n_edit, out_c)}, got {dy1.shape}")
    if not (np.all(np.isfinite(w)) and np.all(np.isfinite(x1)) and np.all(np.isfinite(dy1))):
        raise ValueError("w_orig, x_edit, and delta_y must be finite")
    if not (math.isfinite(lambda_preserve) and lambda_preserve >= 0.0):
        raise ValueError(f"lambda_preserve must be finite and >= 0, got {lambda_preserve}")
    if not (math.isfinite(lambda_reg) and lambda_reg >= 0.0):
        raise ValueError(f"lambda_reg must be finite and >= 0, got {lambda_reg}")
    if not (math.isfinite(max_rel_frob_norm) and max_rel_frob_norm >= 0.0):
        raise ValueError(f"max_rel_frob_norm must be finite and >= 0, got {max_rel_frob_norm}")

    if sample_weights is not None:
        sw = np.asarray(sample_weights, dtype=np.float64)
        if sw.ndim != 1 or sw.shape != (n_edit,):
            raise ValueError(f"sample_weights must have shape {(n_edit,)}, got {sw.shape}")
        if not np.all(np.isfinite(sw)) or np.any(sw <= 0.0):
            raise ValueError("sample_weights must be finite and strictly positive")
        sqrt_sw = np.sqrt(sw)[:, None]
        xw = x1 * sqrt_sw
        yw = dy1 * sqrt_sw
    else:
        xw = x1
        yw = dy1

    cholesky_fallback_used = False
    condition_number: float | None = 1.0
    if use_exact_nullspace:
        u_null, cov_spec, nullspace_rank, _ = _decompose_nullspace_basis(
            c_preserve,
            rel_tol=nullspace_tol,
            max_preserved_rank=max_preserved_rank,
        )
        if cov_spec.dim != in_c:
            raise ValueError(f"c_preserve must have shape {(in_c, in_c)}, got {cov_spec.matrix.shape}")
        if nullspace_rank == 0:
            delta_w = np.zeros_like(w, dtype=np.float64)
        else:
            zw = xw @ u_null  # [N_edit, r]
            if lambda_reg > 0.0 and n_edit < nullspace_rank:
                # Dual / Woodbury push-through: (Z^T Z + reg I_r)^-1 Z^T Y == Z^T (Z Z^T + reg I_N)^-1 Y
                dual_gram = zw @ zw.T
                dual_gram = 0.5 * (dual_gram + dual_gram.T)
                dual_gram[np.diag_indices(n_edit)] += lambda_reg
                alpha, cholesky_fallback_used, condition_number = solve_spd_or_lstsq(
                    dual_gram, yw, strict_spd=True
                )  # [N_edit, out_c]
                delta_w = (alpha.T @ zw) @ u_null.T
            elif lambda_reg > 0.0:
                primal_gram = zw.T @ zw
                primal_gram = 0.5 * (primal_gram + primal_gram.T)
                primal_gram[np.diag_indices(nullspace_rank)] += lambda_reg
                rhs = zw.T @ yw
                delta_z_t, cholesky_fallback_used, condition_number = solve_spd_or_lstsq(
                    primal_gram, rhs, strict_spd=True
                )
                delta_w = delta_z_t.T @ u_null.T
            else:
                # Minimum-norm exact least squares when lambda_reg == 0.0.
                delta_z_t, _, rank_z, sv_z = np.linalg.lstsq(zw, yw, rcond=1e-12)
                n_min = min(zw.shape)
                full_rank = rank_z == n_min and sv_z.size == n_min and sv_z[-1] > 0.0
                condition_number = float(sv_z[0] / sv_z[-1]) if full_rank else math.inf
                delta_w = delta_z_t.T @ u_null.T
    else:
        cov_spec = prepare_covariance(c_preserve, need_eigh=False, name="c_preserve")
        if cov_spec.dim != in_c:
            raise ValueError(f"c_preserve must have shape {(in_c, in_c)}, got {cov_spec.matrix.shape}")
        nullspace_rank = -1
        gram = (xw.T @ xw) + (lambda_preserve * cov_spec.matrix)
        gram = 0.5 * (gram + gram.T)
        if lambda_reg > 0.0:
            gram[np.diag_indices(in_c)] += lambda_reg
        rhs = xw.T @ yw
        delta_w_t, cholesky_fallback_used, condition_number = solve_spd_or_lstsq(
            gram, rhs, strict_spd=lambda_reg > 0.0
        )
        delta_w = delta_w_t.T

    if not np.all(np.isfinite(delta_w)):
        raise ValueError("solve_nullspace_weight_edit produced non-finite delta_w")

    delta_w, rel_frob_norm, trust_region_scale = _apply_trust_region(
        w,
        delta_w,
        max_rel_frob_norm=max_rel_frob_norm,
    )

    # Honest unweighted edit-fit MSE on the original (x_edit, delta_y) pairs.
    resid = delta_w @ x1.T - dy1.T
    edit_fit_mse = float(np.sum(resid * resid) / float(n_edit * out_c))
    drift_tr = _psd_quadratic_trace(delta_w, cov_spec, label="preserve_drift")
    base_tr = _psd_quadratic_trace(w, cov_spec, label="preserve_baseline")
    preserve_drift_rms = math.sqrt(drift_tr / float(out_c))
    preserve_rel_drift = math.sqrt(drift_tr / max(base_tr, 1e-30))

    return WeightEditSolution(
        delta_w=np.ascontiguousarray(delta_w, dtype=np.float64),
        rel_frob_norm=rel_frob_norm,
        edit_fit_mse=edit_fit_mse,
        preserve_drift_rms=preserve_drift_rms,
        preserve_rel_drift=preserve_rel_drift,
        nullspace_rank=nullspace_rank,
        trust_region_scale=trust_region_scale,
        cholesky_fallback_used=cholesky_fallback_used,
        condition_number=condition_number,
    )


def solve_rank1_concept_erasure(
    weight: np.ndarray,
    direction: np.ndarray,
    cov_preserve: np.ndarray | CovarianceSpec | None = None,
    *,
    x_edit: np.ndarray | None = None,
    strength: float = 1.0,
    use_exact_nullspace: bool = True,
    nullspace_rel_tol: float = 1e-2,
    max_preserved_rank: int | None = None,
    max_rel_frob_norm: float = 0.25,
) -> WeightEditSolution:
    """Closed-form rank-1 output-direction erasure with honest residual concept-energy MSE reporting."""
    w = np.asarray(weight, dtype=np.float64)
    if w.ndim != 2 or w.shape[0] == 0 or w.shape[1] == 0:
        raise ValueError(f"weight must be a non-empty 2D matrix, got shape {w.shape}")
    out_c, in_c = w.shape
    if not np.all(np.isfinite(w)):
        raise ValueError("weight must be finite")

    d_vec = np.asarray(direction, dtype=np.float64)
    if d_vec.ndim != 1 or d_vec.shape != (out_c,):
        raise ValueError(f"direction must be 1D with length {out_c}, got shape {d_vec.shape}")
    if not np.all(np.isfinite(d_vec)):
        raise ValueError("direction must be finite")
    d_norm = float(np.linalg.norm(d_vec))
    if not (math.isfinite(d_norm) and d_norm > 0.0):
        raise ValueError("direction must have strictly positive L2 norm")
    if not (math.isfinite(strength) and strength >= 0.0):
        raise ValueError(f"strength must be finite and >= 0, got {strength}")
    if not (math.isfinite(max_rel_frob_norm) and max_rel_frob_norm >= 0.0):
        raise ValueError(f"max_rel_frob_norm must be finite and >= 0, got {max_rel_frob_norm}")
    if x_edit is not None:
        xe = np.asarray(x_edit, dtype=np.float64)
        if xe.ndim != 2 or xe.shape[0] == 0 or xe.shape[1] != in_c or not np.all(np.isfinite(xe)):
            raise ValueError(f"x_edit must be finite non-empty 2D [N, {in_c}], got shape {xe.shape}")
    else:
        xe = None

    u = d_vec / d_norm
    v_row = u @ w

    cov_spec: CovarianceSpec | None = None
    cholesky_fallback_used = False
    condition_number: float | None = 1.0
    if cov_preserve is None:
        nullspace_rank = -1
        delta_w = -strength * np.outer(u, v_row)
    elif use_exact_nullspace:
        u_null, cov_spec, nullspace_rank, _ = _decompose_nullspace_basis(
            cov_preserve,
            rel_tol=nullspace_rel_tol,
            max_preserved_rank=max_preserved_rank,
        )
        if cov_spec.dim != in_c:
            raise ValueError(f"cov_preserve must have shape {(in_c, in_c)}, got {cov_spec.matrix.shape}")
        v_proj = np.zeros_like(v_row) if nullspace_rank == 0 else (v_row @ u_null) @ u_null.T
        delta_w = -strength * np.outer(u, v_proj)
    else:
        cov_spec = prepare_covariance(cov_preserve, need_eigh=True, name="cov_preserve")
        if cov_spec.dim != in_c:
            raise ValueError(f"cov_preserve must have shape {(in_c, in_c)}, got {cov_spec.matrix.shape}")
        nullspace_rank = -1
        if cov_spec.eigvals is None:
            raise RuntimeError("prepare_covariance(need_eigh=True) returned missing eigenvalues")
        # Spectral-norm scaling (strength / lambda_max) keeps peak penalty eigenvalue == strength independently of d.
        max_eig = float(cov_spec.eigvals[-1])
        if max_eig > 0.0 and strength > 0.0:
            damp = np.eye(in_c, dtype=np.float64) + (strength / max_eig) * cov_spec.matrix
            damp = 0.5 * (damp + damp.T)
            v_damped, cholesky_fallback_used, condition_number = solve_spd_or_lstsq(damp, v_row, strict_spd=True)
        else:
            v_damped = v_row
        delta_w = -strength * np.outer(u, v_damped)

    if not np.all(np.isfinite(delta_w)):
        raise ValueError("solve_rank1_concept_erasure produced non-finite delta_w")

    delta_w, rel_frob_norm, trust_region_scale = _apply_trust_region(
        w,
        delta_w,
        max_rel_frob_norm=max_rel_frob_norm,
    )

    # Honest residual concept energy MSE (zero iff full erasure along `u` succeeded unclipped).
    if xe is not None:
        residual_proj = u @ ((w + delta_w) @ xe.T) - (1.0 - strength) * (v_row @ xe.T)
        edit_fit_mse = float(np.mean(residual_proj * residual_proj))
    else:
        residual_row = (u @ delta_w) + strength * v_row
        edit_fit_mse = float(np.mean(residual_row * residual_row))

    if cov_spec is not None:
        drift_tr = _psd_quadratic_trace(delta_w, cov_spec, label="erasure_preserve_drift")
        base_tr = _psd_quadratic_trace(w, cov_spec, label="erasure_preserve_baseline")
        preserve_drift_rms = math.sqrt(drift_tr / float(out_c))
        preserve_rel_drift = math.sqrt(drift_tr / max(base_tr, 1e-30))
    else:
        preserve_drift_rms = 0.0
        preserve_rel_drift = 0.0

    return WeightEditSolution(
        delta_w=np.ascontiguousarray(delta_w, dtype=np.float64),
        rel_frob_norm=rel_frob_norm,
        edit_fit_mse=edit_fit_mse,
        preserve_drift_rms=preserve_drift_rms,
        preserve_rel_drift=preserve_rel_drift,
        nullspace_rank=nullspace_rank,
        trust_region_scale=trust_region_scale,
        cholesky_fallback_used=cholesky_fallback_used,
        condition_number=condition_number,
    )


def build_head_calming_deltas(
    weights_by_key: Mapping[str, np.ndarray],
    head_gammas: Mapping[tuple[str, int, int], float],
    *,
    spec: DecoderSpec,
    o_proj_key: Callable[[str, int], str],
) -> dict[str, np.ndarray]:
    """Maps decoder `(kind, layer_idx, head_idx) -> gamma` to exact `o_proj` column-block `DeltaW` matrices."""
    expected_shape = (spec.dec_hidden, spec.dec_q_heads * spec.dec_head_dim)
    deltas: dict[str, np.ndarray] = {}
    cached_weights: dict[str, np.ndarray] = {}

    for h_spec, raw_gamma in head_gammas.items():
        if not isinstance(h_spec, tuple) or len(h_spec) != 3:
            raise ValueError(f"head_gammas key must be (kind, layer_idx, head_idx), got {h_spec!r}")
        kind, layer_idx, head_idx = h_spec
        if kind not in ("self", "cross"):
            raise ValueError(f"Unsupported attention kind {kind!r}; expected 'self' or 'cross'")
        if isinstance(layer_idx, bool) or not isinstance(layer_idx, int) or not (0 <= layer_idx < spec.dec_layers):
            raise ValueError(f"Decoder layer_idx {layer_idx!r} out of bounds [0, {spec.dec_layers})")
        if isinstance(head_idx, bool) or not isinstance(head_idx, int) or not (0 <= head_idx < spec.dec_q_heads):
            raise ValueError(f"Decoder head_idx {head_idx!r} out of bounds [0, {spec.dec_q_heads})")
        if isinstance(raw_gamma, bool):
            raise ValueError(f"head scale gamma must be a real float >= 0, got {raw_gamma!r}")
        gamma = float(raw_gamma)
        if not (math.isfinite(gamma) and gamma >= 0.0):
            raise ValueError(f"head scale gamma for {h_spec!r} must be finite and >= 0, got {raw_gamma!r}")

        key = o_proj_key(kind, layer_idx)
        if key not in cached_weights:
            if key not in weights_by_key:
                raise KeyError(f"Missing decoder attention output projection weight: {key!r}")
            w = np.asarray(weights_by_key[key], dtype=np.float64)
            if w.ndim != 2 or w.shape != expected_shape:
                raise ValueError(f"{key}: expected shape {expected_shape}, got {w.shape}")
            if not np.all(np.isfinite(w)):
                raise ValueError(f"{key}: weight contains non-finite values")
            cached_weights[key] = w
            deltas[key] = np.zeros_like(w, dtype=np.float64)

        c0 = head_idx * spec.dec_head_dim
        c1 = (head_idx + 1) * spec.dec_head_dim
        deltas[key][:, c0:c1] = (gamma - 1.0) * cached_weights[key][:, c0:c1]

    return deltas


class SimQuantMode(StrEnum):
    """Deployed weight quantization simulation modes for apples-to-apples before/after gating."""

    NONE = "none"
    BF16 = "bf16"
    BF16_MATRIX8 = "bf16_matrix8"
    BF16_MATRIX4 = "bf16_matrix4"
    BF16_W1A5 = "bf16_w1a5"


def bf16_round_f64(w: np.ndarray) -> np.ndarray:
    """Exact IEEE-754 round-to-nearest-even BF16 quantization round-trip returned as FP64."""
    arr = np.asarray(w, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("bf16_round_f64 received non-finite values")
    f32 = np.ascontiguousarray(arr, dtype="<f4")
    if not np.all(np.isfinite(f32)):
        raise ValueError("bf16_round_f64 overflowed F32")
    u32 = f32.view("<u4")
    rounding_bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    u16 = ((u32 + rounding_bias) >> np.uint32(16)).astype("<u2")
    if np.any((u16 & np.uint16(0x7F80)) == np.uint16(0x7F80)):
        raise ValueError("bf16_round_f64 overflowed to Inf")
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32).astype(np.float64)


def matrix8_round_f64(w: np.ndarray) -> np.ndarray:
    """Per-row symmetric INT8 (`Matrix8`: I8 + F32 per-row scales) quantization round-trip returned as FP64."""
    arr = np.asarray(w, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("matrix8_round_f64 received non-finite values")
    if arr.ndim == 0 or arr.size == 0:
        return arr.copy()
    max_abs = np.max(np.abs(arr), axis=-1, keepdims=True)
    scales_f32 = (max_abs / 127.0).astype(np.float32)
    scales_f64 = scales_f32.astype(np.float64)
    safe_scales = np.where(scales_f64 > 0.0, scales_f64, 1.0)
    q = np.clip(np.rint(arr / safe_scales), -127.0, 127.0)
    q = np.where(scales_f64 > 0.0, q, 0.0)
    return q * scales_f64


def matrix4_round_f64(w: np.ndarray) -> np.ndarray:
    """Block-64 symmetric INT4 (q in [-7, +7], FP16 per-block scale) quantization round-trip returned as FP64."""
    arr = np.asarray(w, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("matrix4_round_f64 received non-finite values")
    if arr.ndim < 2 or arr.size == 0 or (arr.shape[-1] % 64) != 0:
        return matrix8_round_f64(arr)
    orig_shape = arr.shape
    blks = arr.reshape(-1, arr.shape[-1] // 64, 64)
    max_abs = np.max(np.abs(blks), axis=-1, keepdims=True)
    scales_f16 = (max_abs / 7.0).astype(np.float16)
    scales_f64 = scales_f16.astype(np.float64)
    safe_s = np.where(scales_f64 > 0.0, scales_f64, 1.0)
    q = np.clip(np.rint(blks / safe_s), -7.0, 7.0)
    q = np.where(scales_f64 > 0.0, q, 0.0)
    return (q * scales_f64).reshape(orig_shape)


def matrix1_w1a5_round_f64(w: np.ndarray) -> np.ndarray:
    """Block-64 SVID+FBI 1-bit quantization round-trip matching `quantize_matrix1_b64` / C++ `w1_b64_gemv.cpp`."""
    arr_in = np.asarray(w, dtype=np.float64)
    if not np.all(np.isfinite(arr_in)):
        raise ValueError("matrix1_w1a5_round_f64 received non-finite values")
    if arr_in.ndim != 2 or arr_in.size == 0 or (arr_in.shape[1] % 64) != 0:
        return matrix4_round_f64(arr_in)
    arr = np.ascontiguousarray(arr_in, dtype=np.float32)
    rows, cols = arr.shape
    n_blk = cols // 64
    wg = arr.reshape(rows, n_blk, 64)
    b1_f16 = np.mean(wg, axis=2).astype(np.float16)
    b1 = b1_f16.astype(np.float32)[:, :, None]
    wc = wg - b1
    if not bool(np.any(arr != 0.0)):
        return np.zeros((rows, cols), dtype=np.float64)
    absw_pos = np.abs(wc).reshape(rows, cols) + np.float32(1e-8)
    g1 = np.ones((cols,), dtype=np.float32)
    for _ in range(12):
        u = (absw_pos @ g1) / np.float32(max(float(np.dot(g1, g1)), 1e-12))
        u = np.maximum(u, np.float32(1e-8))
        g1 = (absw_pos.T @ u) / np.float32(max(float(np.dot(u, u)), 1e-12))
        g1 = np.maximum(g1, np.float32(1e-6))
    g_rms = float(np.sqrt(np.mean(g1.astype(np.float64) ** 2) + 1e-24))
    g1_f16 = np.clip(g1 / max(g_rms, 1e-6), 1e-4, 65504.0).astype(np.float16)
    gg = g1_f16.astype(np.float32).reshape(1, n_blk, 64)
    den = np.sum(gg * gg, axis=2, keepdims=True) + np.float32(1e-12)
    sgn = np.where(wc >= np.float32(0.0), np.float32(1.0), np.float32(-1.0))
    s1_f16 = np.zeros((rows, n_blk), dtype=np.float16)
    for _ in range(3):
        raw_s = np.maximum(np.sum((wg - b1) * sgn * gg, axis=2, keepdims=True) / den, np.float32(0.0))
        s1_f16 = raw_s[:, :, 0].astype(np.float16)
        s1 = s1_f16.astype(np.float32)[:, :, None]
        b1_f16 = np.mean(wg - s1 * sgn * gg, axis=2).astype(np.float16)
        b1 = b1_f16.astype(np.float32)[:, :, None]
        sgn = np.where(wg - b1 >= np.float32(0.0), np.float32(1.0), np.float32(-1.0))
    raw_s = np.maximum(np.sum((wg - b1) * sgn * gg, axis=2, keepdims=True) / den, np.float32(0.0))
    s1_f16 = raw_s[:, :, 0].astype(np.float16)
    s1 = s1_f16.astype(np.float32)[:, :, None]
    return (b1 + s1 * sgn * gg).reshape(rows, cols).astype(np.float64)


def quantize_weight_f64(w: np.ndarray, mode: SimQuantMode) -> np.ndarray:
    """Applies SimQuantMode quantization simulation cleanly to a weight array."""
    if mode is SimQuantMode.NONE:
        return np.asarray(w, dtype=np.float64).copy()
    if mode is SimQuantMode.BF16:
        return bf16_round_f64(w)
    if mode is SimQuantMode.BF16_MATRIX8:
        return matrix8_round_f64(bf16_round_f64(w))
    if mode is SimQuantMode.BF16_MATRIX4:
        return matrix4_round_f64(bf16_round_f64(w))
    if mode is SimQuantMode.BF16_W1A5:
        return matrix1_w1a5_round_f64(bf16_round_f64(w))
    raise ValueError(f"Unsupported SimQuantMode: {mode!r}")


def make_quant_simulated_overlay(
    adapter: AsrDecoderAdapter,
    delta_weights: Mapping[str, np.ndarray],
    *,
    mode: SimQuantMode,
    head_scales: Mapping[tuple[str, int, int], float] | None = None,
    target_keys: Sequence[str] | None = None,
) -> Any:
    """Builds a weight overlay simulating deployed BF16 / Matrix8 quantization symmetrically on baseline and edited."""
    if mode is SimQuantMode.NONE:
        return adapter.make_overlay(
            head_scales=None if head_scales is None else dict(head_scales),
            delta_weights=dict(delta_weights),
        )

    eff_deltas: dict[str, np.ndarray] = {k: np.array(v, dtype=np.float64, copy=True) for k, v in delta_weights.items()}
    if head_scales:
        touched_o_keys = {adapter.o_proj_key(kind, layer_idx) for kind, layer_idx, _ in head_scales}
        base_o = {k: np.asarray(adapter.get_weight(k, overlay=None), dtype=np.float64) for k in touched_o_keys}
        calm_deltas = build_head_calming_deltas(
            base_o,
            head_scales,
            spec=adapter.spec,
            o_proj_key=adapter.o_proj_key,
        )
        hd = adapter.spec.dec_head_dim
        for key, c_delta in calm_deltas.items():
            if key not in eff_deltas:
                eff_deltas[key] = c_delta
            else:
                # Apply head scales on top of existing delta_w columns identically to WeightOverlay.to_delta_weights.
                merged = eff_deltas[key].copy()
                for (kind, layer_idx, head_idx), gamma in head_scales.items():
                    if adapter.o_proj_key(kind, layer_idx) == key:
                        c0, c1 = head_idx * hd, (head_idx + 1) * hd
                        merged[:, c0:c1] = (float(gamma) - 1.0) * base_o[key][:, c0:c1] + float(gamma) * merged[
                            :, c0:c1
                        ]
                eff_deltas[key] = merged

    keys_to_quantize: set[str] = set(eff_deltas.keys())
    if target_keys is not None:
        keys_to_quantize.update(str(k) for k in target_keys)
    elif not keys_to_quantize:
        # Symmetric baseline: quantize all decoder FFN down and attention o_proj matrices.
        for layer in range(adapter.spec.dec_layers):
            keys_to_quantize.add(adapter.ffn_down_key(layer))
            keys_to_quantize.add(adapter.o_proj_key("self", layer))
            keys_to_quantize.add(adapter.o_proj_key("cross", layer))

    sim_deltas: dict[str, np.ndarray] = {}
    for key in sorted(keys_to_quantize):
        w_base = np.asarray(adapter.get_weight(key, overlay=None), dtype=np.float64)
        w_target = w_base + eff_deltas[key] if key in eff_deltas else w_base
        w_quant = quantize_weight_f64(w_target, mode)
        sim_deltas[key] = w_quant - w_base

    return adapter.make_overlay(head_scales=None, delta_weights=sim_deltas)


@dataclass(frozen=True)
class SequentialEditConfig:
    """Configuration for sequential multi-layer exact-VJP weight-space repair."""

    layers: tuple[int, ...]
    lambda_preserve: float = 100.0
    lambda_reg: float = 1e-2
    max_rel_frob: float = 0.05
    margin_buffer: float = 1.5
    active_margin_threshold: float = -1.0
    calm_heads: Mapping[tuple[str, int, int], float] | None = None
    include_trailing_silence: bool = False
    trailing_pad_samples: int = 16000
    accumulate_fp64: bool = True
    use_exact_nullspace: bool = False
    nullspace_tol: float = 1e-6
    target: str = "ffn_down"
    lm_damping: float = 1e-6

    def __post_init__(self) -> None:
        object.__setattr__(self, "layers", tuple(int(layer) for layer in self.layers))
        if not self.layers:
            raise ValueError("SequentialEditConfig.layers must be non-empty")
        if self.lambda_preserve < 0.0 or not math.isfinite(self.lambda_preserve):
            raise ValueError(f"lambda_preserve must be finite and >= 0, got {self.lambda_preserve}")
        if self.lambda_reg < 0.0 or not math.isfinite(self.lambda_reg):
            raise ValueError(f"lambda_reg must be finite and >= 0, got {self.lambda_reg}")
        if self.max_rel_frob < 0.0 or not math.isfinite(self.max_rel_frob):
            raise ValueError(f"max_rel_frob must be finite and >= 0, got {self.max_rel_frob}")
        if not math.isfinite(self.margin_buffer):
            raise ValueError(f"margin_buffer must be finite, got {self.margin_buffer}")
        if self.trailing_pad_samples < 0:
            raise ValueError(f"trailing_pad_samples must be >= 0, got {self.trailing_pad_samples}")
        if not (math.isfinite(self.lm_damping) and self.lm_damping >= 0.0):
            raise ValueError(f"lm_damping must be finite and >= 0, got {self.lm_damping}")


def _to_enc_bridged(adapter: AsrDecoderAdapter, audio_or_enc: np.ndarray) -> np.ndarray:
    """Resolves either 1D PCM (via `adapter.encode`) or pre-encoded 2D `[T_enc, D_dec]` `enc_bridged` directly."""
    arr = np.asarray(audio_or_enc)
    if arr.ndim == 1:
        enc_res = adapter.encode(arr, compute_aux=False)
        out = np.asarray(enc_res if isinstance(enc_res, np.ndarray) else enc_res.enc_bridged, dtype=np.float64)
    elif arr.ndim == 2:
        out = np.asarray(arr, dtype=np.float64)
    else:
        raise ValueError(f"Expected 1D audio PCM or 2D enc_bridged, got shape {arr.shape}")
    if out.ndim != 2 or out.shape[0] == 0 or out.shape[1] != adapter.spec.dec_hidden:
        raise ValueError(f"Expected 2D enc_bridged [T_enc >= 1, {adapter.spec.dec_hidden}], got shape {out.shape}")
    if not np.all(np.isfinite(out)):
        raise ValueError("enc_bridged contains non-finite values")
    return out


def collect_speech_covariances(
    adapter: AsrDecoderAdapter,
    speech_items: Sequence[tuple[Any, ...]],
    layers: Sequence[int],
    *,
    max_new_tokens: int = 96,
    overlay: Any = None,
    target: str = "ffn_down",
    need_eigh: bool = False,
) -> tuple[dict[int, CovarianceSpec], int]:
    """Collects exact per-layer speech input covariance `C_0 = E[x x^T]` over full speech decode traces.

    Each entry in `speech_items` is `(audio_or_enc, prompt[, ref_ids])`. Pre-encoded 2D `enc_bridged` arrays
    are consumed directly without calling `adapter.encode()`, avoiding redundant encoder passes across prompts.
    """
    if not speech_items:
        raise ValueError("speech_items must be non-empty")
    layer_list = tuple(int(layer) for layer in layers)
    if not layer_list:
        raise ValueError("layers must be non-empty")
    for layer in layer_list:
        if not (0 <= layer < adapter.spec.dec_layers):
            raise ValueError(f"layer {layer} out of bounds [0, {adapter.spec.dec_layers})")

    cov_sums: dict[int, np.ndarray] = {}
    total_tokens = 0

    for item in speech_items:
        if len(item) == 2:
            audio_or_enc, prompt = item
            ref_ids = None
        elif len(item) == 3:
            audio_or_enc, prompt, ref_ids = item
        else:
            raise ValueError(f"speech_items entries must be (audio_or_enc, prompt[, ref_ids]), got len={len(item)}")

        enc = _to_enc_bridged(adapter, audio_or_enc)
        if ref_ids is None:
            _, _, trace = adapter.decode_greedy(enc, prompt, max_new_tokens=max_new_tokens, overlay=overlay)
        else:
            prompt_ids = adapter.build_prompt_ids(prompt)
            trace = adapter.forward_decoder(
                list(prompt_ids) + [int(t) for t in ref_ids],
                enc,
                prompt_len=len(prompt_ids),
                overlay=overlay,
            )

        n_tok = int(trace.hidden_states.shape[1])
        total_tokens += n_tok
        for layer in layer_list:
            x_in = np.asarray(adapter.extract_linear_inputs(trace, layer, target=target), dtype=np.float64)
            if x_in.ndim != 2 or x_in.shape[0] != n_tok:
                raise ValueError(
                    f"extract_linear_inputs(layer={layer}, target={target!r}) returned shape {x_in.shape}, "
                    f"expected ({n_tok}, D_in)"
                )
            if layer not in cov_sums:
                cov_sums[layer] = np.zeros((x_in.shape[1], x_in.shape[1]), dtype=np.float64)
            cov_sums[layer] += x_in.T @ x_in

    if total_tokens <= 0:
        raise ValueError("No speech tokens were accumulated in collect_speech_covariances")

    cov_specs = {
        layer: prepare_covariance(
            cov_sums[layer] / float(total_tokens),
            need_eigh=need_eigh,
            name=f"speech_cov_L{layer}",
            n_samples=total_tokens,
        )
        for layer in layer_list
    }
    return cov_specs, total_tokens


def solve_sequential_exact_vjp(
    adapter: AsrDecoderAdapter,
    trigger_encs: Sequence[np.ndarray],
    prompt_specs_weighted: Sequence[tuple[Any, float]],
    speech_covs: Mapping[int, CovarianceSpec | np.ndarray],
    config: SequentialEditConfig,
    *,
    trailing_speech_items: Sequence[tuple[Any, ...]] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, Any]]]:
    """Sequential exact-VJP multi-layer multi-prompt weight-space repair with speech-nullspace protection."""
    if not trigger_encs:
        raise ValueError("trigger_encs must be non-empty")
    if not prompt_specs_weighted:
        raise ValueError("prompt_specs_weighted must be non-empty")
    for layer in config.layers:
        if not (0 <= layer < adapter.spec.dec_layers):
            raise ValueError(f"config layer {layer} out of bounds [0, {adapter.spec.dec_layers})")
        if layer not in speech_covs:
            raise KeyError(f"Missing speech covariance for layer {layer}")

    weighted_prompts: list[tuple[Any, list[int], float]] = []
    for prompt, weight in prompt_specs_weighted:
        w_val = float(weight)
        if not (math.isfinite(w_val) and w_val > 0.0):
            raise ValueError(f"Prompt weight must be finite and > 0, got {weight!r}")
        weighted_prompts.append((prompt, adapter.build_prompt_ids(prompt), w_val))

    encs = [_to_enc_bridged(adapter, item) for item in trigger_encs]
    cov_specs = {
        layer: prepare_covariance(
            speech_covs[layer],
            need_eigh=config.use_exact_nullspace,
            name=f"speech_cov_L{layer}",
        )
        for layer in config.layers
    }

    delta_weights: dict[str, np.ndarray] = {}
    diagnostics: dict[str, dict[str, Any]] = {}

    if config.calm_heads:
        touched_o = {adapter.o_proj_key(kind, layer_idx) for kind, layer_idx, _ in config.calm_heads}
        base_o = {k: np.asarray(adapter.get_weight(k, overlay=None), dtype=np.float64) for k in touched_o}
        calm_deltas = build_head_calming_deltas(
            base_o,
            config.calm_heads,
            spec=adapter.spec,
            o_proj_key=adapter.o_proj_key,
        )
        for key, dw in calm_deltas.items():
            delta_weights[key] = dw
            diagnostics[key] = {
                "kind": "head_calming",
                "rel_frob_norm": float(np.linalg.norm(dw) / max(float(np.linalg.norm(base_o[key])), 1e-30)),
            }

    # Pre-resolve trailing-silence calibration sequences (speech followed by trailing silence).
    prepared_trailing: list[tuple[np.ndarray, list[int], int, int, float]] = []
    if trailing_speech_items:
        for item in trailing_speech_items:
            if len(item) == 2:
                audio_or_enc, prompt = item
                ref_ids_opt: Sequence[int] | None = None
                row_weight = 1.0
            elif len(item) == 3:
                audio_or_enc, prompt, ref_ids_opt = item
                row_weight = 1.0
            elif len(item) == 4:
                audio_or_enc, prompt, ref_ids_opt, row_weight = item
            else:
                raise ValueError(
                    "trailing_speech_items entries must be (audio_or_enc, prompt[, ref_ids[, weight]])"
                )
            p_ids = adapter.build_prompt_ids(prompt)
            p_len = len(p_ids)
            raw_arr = np.asarray(audio_or_enc)
            if raw_arr.ndim == 1:
                if ref_ids_opt is None:
                    base_enc = _to_enc_bridged(adapter, raw_arr)
                    ref_gen, _, _ = adapter.decode_greedy(base_enc, prompt, max_new_tokens=96, overlay=None)
                    ref_list = list(ref_gen)
                else:
                    ref_list = [int(t) for t in ref_ids_opt]
                if config.include_trailing_silence and config.trailing_pad_samples > 0:
                    padded = np.concatenate(
                        [raw_arr, np.zeros((config.trailing_pad_samples,), dtype=raw_arr.dtype)]
                    )
                    padded_enc = _to_enc_bridged(adapter, padded)
                else:
                    padded_enc = _to_enc_bridged(adapter, raw_arr)
            else:
                padded_enc = _to_enc_bridged(adapter, raw_arr)
                if ref_ids_opt is None:
                    ref_gen, _, _ = adapter.decode_greedy(padded_enc, prompt, max_new_tokens=96, overlay=None)
                    ref_list = list(ref_gen)
                else:
                    ref_list = [int(t) for t in ref_ids_opt]
            if ref_list:
                seq_ids = list(p_ids) + ref_list
                target_pos = p_len + len(ref_list) - 1
                prepared_trailing.append((padded_enc, seq_ids, p_len, target_pos, float(row_weight)))

    vjp_params = inspect.signature(adapter.decoder_vjp).parameters
    silence_ids = adapter.silence_token_ids()
    d_dec = adapter.spec.dec_hidden

    def _collect_row(
        enc_mat: np.ndarray,
        token_ids: Sequence[int],
        prompt_len: int,
        pos: int,
        row_weight: float,
        layer: int,
        rem_layers: int,
        cur_ov: Any,
    ) -> tuple[np.ndarray, np.ndarray, float, float] | None:
        trace = adapter.forward_decoder(token_ids, enc_mat, prompt_len=prompt_len, overlay=cur_ov)
        logits_pos = np.asarray(trace.logits[pos], dtype=np.float64)
        stop_id = int(adapter.contrast_stop_id(logits_pos))
        top_non_sil = argmax_excluding_set(logits_pos, silence_ids)
        margin = float(logits_pos[top_non_sil] - logits_pos[stop_id])
        if margin <= config.active_margin_threshold:
            return None

        total_shift = margin + config.margin_buffer
        if total_shift <= 0.0:
            return None
        layer_shift = total_shift / float(rem_layers)

        g_h_final = np.asarray(
            adapter.logit_diff_vjp(trace.hidden_states[-1, pos], stop_id, top_non_sil, overlay=cur_ov),
            dtype=np.float64,
        )
        t_dec = int(trace.hidden_states.shape[1])
        cot = np.zeros((1, t_dec, d_dec), dtype=np.float64)
        cot[0, pos] = g_h_final
        vjp_kw: dict[str, Any] = {"overlay": cur_ov}
        if "compute_enc_grad" in vjp_params:
            vjp_kw["compute_enc_grad"] = False
        if "accumulate_fp64" in vjp_params:
            vjp_kw["accumulate_fp64"] = config.accumulate_fp64
        vjp_out = adapter.decoder_vjp(trace, enc_mat, cot, **vjp_kw)
        grad_h = np.asarray(vjp_out[0], dtype=np.float64)
        g_layer = grad_h[0, layer + 1, pos]
        g_norm_sq = float(np.dot(g_layer, g_layer))
        if g_norm_sq <= 1e-24:
            return None
        dy = (layer_shift / (g_norm_sq + config.lm_damping)) * g_layer
        x_in = np.asarray(adapter.extract_linear_inputs(trace, layer, target=config.target), dtype=np.float64)
        return x_in[pos].copy(), dy, row_weight, margin

    for idx, layer in enumerate(config.layers):
        rem_layers = len(config.layers) - idx
        cur_ov = adapter.make_overlay(delta_weights=delta_weights) if delta_weights else None

        x_rows: list[np.ndarray] = []
        dy_rows: list[np.ndarray] = []
        w_rows: list[float] = []
        active_margins: list[float] = []

        for enc_mat in encs:
            for _prompt, prompt_ids, p_weight in weighted_prompts:
                row = _collect_row(
                    enc_mat,
                    prompt_ids,
                    len(prompt_ids),
                    len(prompt_ids) - 1,
                    p_weight,
                    layer,
                    rem_layers,
                    cur_ov,
                )
                if row is not None:
                    x_rows.append(row[0])
                    dy_rows.append(row[1])
                    w_rows.append(row[2])
                    active_margins.append(row[3])

        for enc_mat, seq_ids, p_len, target_pos, t_weight in prepared_trailing:
            row = _collect_row(enc_mat, seq_ids, p_len, target_pos, t_weight, layer, rem_layers, cur_ov)
            if row is not None:
                x_rows.append(row[0])
                dy_rows.append(row[1])
                w_rows.append(row[2])
                active_margins.append(row[3])

        key = adapter.ffn_down_key(layer)
        if not x_rows:
            diagnostics[key] = {
                "layer": int(layer),
                "skipped": True,
                "n_active_rows": 0,
            }
            continue

        x_edit = np.stack(x_rows, axis=0)
        delta_y = np.stack(dy_rows, axis=0)
        sw = np.asarray(w_rows, dtype=np.float64)
        w_cur = np.asarray(adapter.get_weight(key, overlay=cur_ov), dtype=np.float64)

        sol = solve_nullspace_weight_edit(
            w_cur,
            x_edit,
            delta_y,
            cov_specs[layer],
            lambda_preserve=config.lambda_preserve,
            lambda_reg=config.lambda_reg,
            nullspace_tol=config.nullspace_tol,
            use_exact_nullspace=config.use_exact_nullspace,
            max_rel_frob_norm=config.max_rel_frob,
            sample_weights=sw,
        )
        if key in delta_weights:
            delta_weights[key] = delta_weights[key] + sol.delta_w
        else:
            delta_weights[key] = sol.delta_w.copy()

        layer_diag = sol.to_dict()
        layer_diag["layer"] = int(layer)
        layer_diag["skipped"] = False
        layer_diag["n_active_rows"] = len(x_rows)
        layer_diag["mean_active_margin_before"] = float(np.mean(active_margins))
        layer_diag["max_active_margin_before"] = float(np.max(active_margins))
        diagnostics[key] = layer_diag

    return delta_weights, diagnostics


__all__ = [
    "CovarianceSpec",
    "SequentialEditConfig",
    "SimQuantMode",
    "WeightEditEffect",
    "WeightEditEvent",
    "WeightEditFSM",
    "WeightEditIntrospection",
    "WeightEditPlan",
    "WeightEditSolution",
    "WeightEditState",
    "bf16_round_f64",
    "build_head_calming_deltas",
    "collect_speech_covariances",
    "compute_nullspace_projector",
    "make_quant_simulated_overlay",
    "matrix1_w1a5_round_f64",
    "matrix4_round_f64",
    "matrix8_round_f64",
    "prepare_covariance",
    "quantize_weight_f64",
    "solve_nullspace_weight_edit",
    "solve_rank1_concept_erasure",
    "solve_sequential_exact_vjp",
    "validate_psd_covariance",
    "weight_edit_step",
]
