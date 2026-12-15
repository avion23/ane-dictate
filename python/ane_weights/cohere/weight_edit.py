"""First-principles weight-space programming and null-space-protected editing for Cohere Transcribe 2.0 / 2.0-nano."""

from __future__ import annotations

import json
import math
import os
import shutil
import struct
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from ane_weights.cohere.spec import CohereConfig
from ane_weights.safetensors_io import (
    STOCK_SAFETENSORS_NAME,
    decode_safetensors_f32_bytes,
    derived_safetensors_metadata,
    read_safetensors_header,
    resolve_stock_safetensors_path,
    sha256_file,
)

_COHERE_COMPANION_FILES: tuple[str, ...] = (
    "config.json",
    "tokenizer.json",
    "processor_config.json",
    "generation_config.json",
    "special_tokens_map.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "fp8_scales.safetensors",
)
_COHERE_COMPANION_DIRS: tuple[str, ...] = ("alignment_tokenizer",)
_STREAM_COPY_CHUNK_BYTES: int = 4 << 20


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

    def to_dict(self) -> dict[str, Any]:
        return {
            "shape": list(self.delta_w.shape),
            "rel_frob_norm": float(self.rel_frob_norm),
            "edit_fit_mse": float(self.edit_fit_mse),
            "preserve_drift_rms": float(self.preserve_drift_rms),
            "preserve_rel_drift": float(self.preserve_rel_drift),
            "nullspace_rank": int(self.nullspace_rank),
            "trust_region_scale": float(self.trust_region_scale),
        }


@dataclass(frozen=True)
class WeightEditPlan:
    """Immutable multi-tensor weight-space edit bundle with per-tensor solutions and audit metadata."""

    stage: str
    deltas: dict[str, np.ndarray]
    solutions: dict[str, WeightEditSolution]
    metadata: dict[str, Any]


def _validate_psd_covariance_eigh(
    cov: np.ndarray,
    *,
    name: str = "cov_preserve",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Symmetrizes and validates PSD `cov`, returning `(c_valid, eigvals_clamped, eigvecs)` via one `eigh` call."""
    c = np.asarray(cov, dtype=np.float64)
    if c.ndim != 2 or c.shape[0] == 0 or c.shape[0] != c.shape[1]:
        raise ValueError(f"{name} must be a non-empty square 2D matrix, got shape {c.shape}")
    if not np.all(np.isfinite(c)):
        raise ValueError(f"{name} must contain only finite values")
    c = 0.5 * (c + c.T)
    eigvals, eigvecs = np.linalg.eigh(c)
    if not np.all(np.isfinite(eigvals)):
        raise ValueError(f"{name} eigenvalues are non-finite")
    d = c.shape[0]
    max_eig = float(eigvals[-1])
    min_eig = float(eigvals[0])
    if max_eig < 0.0:
        raise ValueError(f"{name} is not positive semidefinite (max_eig={max_eig:.3e})")
    psd_tol = 1e-10 * float(d) * max_eig
    if min_eig < -psd_tol:
        raise ValueError(f"{name} is indefinite (min_eig={min_eig:.3e} < -{psd_tol:.3e}, max_eig={max_eig:.3e})")
    clamped_eigs = np.maximum(eigvals, 0.0)
    if min_eig < 0.0:
        c = (eigvecs * clamped_eigs) @ eigvecs.T
        c = 0.5 * (c + c.T)
    return c, clamped_eigs, eigvecs


def validate_psd_covariance(cov: np.ndarray, *, name: str = "cov_preserve") -> np.ndarray:
    """Symmetrizes a square FP64 covariance matrix, verifies finiteness and PSD bounds, and clamps tiny negatives."""
    c, _, _ = _validate_psd_covariance_eigh(cov, name=name)
    return c


def _decompose_nullspace_basis(
    cov_preserve: np.ndarray,
    *,
    rel_tol: float = 1e-3,
    max_preserved_rank: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, float]:
    """Returns `(u_null, c_valid, eigvals, eigvecs, nullspace_rank, preserved_energy_ratio)` for PSD `cov_preserve`."""
    if not (math.isfinite(rel_tol) and rel_tol >= 0.0):
        raise ValueError(f"rel_tol must be finite and >= 0, got {rel_tol}")
    if max_preserved_rank is not None:
        if isinstance(max_preserved_rank, bool) or not isinstance(max_preserved_rank, int) or max_preserved_rank < 0:
            raise ValueError(f"max_preserved_rank must be None or a non-negative int, got {max_preserved_rank!r}")

    c, eigvals, eigvecs = _validate_psd_covariance_eigh(cov_preserve, name="cov_preserve")
    d = c.shape[0]
    max_eig = float(eigvals[-1])
    total_energy = float(np.sum(eigvals))

    if max_eig <= 0.0:
        u_null = np.eye(d, dtype=np.float64)
        return u_null, c, eigvals, eigvecs, d, 1.0

    thresh = rel_tol * max_eig
    above_idx = np.flatnonzero(eigvals > thresh)
    if max_preserved_rank is not None:
        if max_preserved_rank == 0:
            preserved_idx = np.empty(0, dtype=np.intp)
        else:
            preserved_idx = above_idx[-max_preserved_rank:]
    else:
        preserved_idx = above_idx

    is_preserved = np.zeros(d, dtype=bool)
    is_preserved[preserved_idx] = True
    null_idx = np.flatnonzero(~is_preserved)
    u_null = np.ascontiguousarray(eigvecs[:, null_idx], dtype=np.float64)
    preserved_energy_ratio = float(np.sum(eigvals[preserved_idx]) / total_energy) if total_energy > 0.0 else 1.0
    return u_null, c, eigvals, eigvecs, int(u_null.shape[1]), preserved_energy_ratio


def compute_nullspace_projector(
    cov_preserve: np.ndarray,
    *,
    rel_tol: float = 1e-3,
    max_preserved_rank: int | None = None,
) -> tuple[np.ndarray, int, float]:
    """Builds the orthogonal projector `P_0 = U_null @ U_null.T` onto the complement of `cov_preserve`'s preserved span.

    Returns `(P_0, nullspace_rank, preserved_energy_ratio)`.
    """
    u_null, _, _, _, nullspace_rank, preserved_energy_ratio = _decompose_nullspace_basis(
        cov_preserve,
        rel_tol=rel_tol,
        max_preserved_rank=max_preserved_rank,
    )
    p0 = u_null @ u_null.T
    p0 = 0.5 * (p0 + p0.T)
    return p0, nullspace_rank, preserved_energy_ratio


def _solve_symmetric_linear(mat: np.ndarray, rhs: np.ndarray, *, strict_spd: bool) -> np.ndarray:
    """Solves `mat @ X = rhs` via Cholesky when strictly SPD (never forming an explicit matrix inverse)."""
    if strict_spd:
        factor = cho_factor(mat, lower=True, overwrite_a=False, check_finite=False)
        return np.asarray(cho_solve(factor, rhs, overwrite_b=False, check_finite=False), dtype=np.float64)
    return np.asarray(np.linalg.solve(mat, rhs), dtype=np.float64)


def _psd_quadratic_trace(mat: np.ndarray, eigvals: np.ndarray, eigvecs: np.ndarray, *, label: str) -> float:
    """Computes `tr(mat @ C @ mat^T) = ||mat @ V @ diag(sqrt(eigs))||_F^2` without half-precision cancellation."""
    pos = eigvals > 0.0
    if not np.any(pos):
        return 0.0
    proj = mat @ (eigvecs[:, pos] * np.sqrt(eigvals[pos]))
    val = float(np.sum(proj * proj))
    if not math.isfinite(val):
        raise ValueError(f"Non-finite quadratic trace for {label}: {val}")
    return val


def _apply_trust_region(
    weight: np.ndarray,
    delta_w: np.ndarray,
    *,
    max_rel_frob_norm: float,
) -> tuple[np.ndarray, float, float]:
    """Scales `delta_w` uniformly if `||delta_w||_F / ||weight||_F > max_rel_frob_norm`."""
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


def build_head_calming_deltas(
    weights_by_key: Mapping[str, np.ndarray],
    head_scales: Mapping[tuple[str, int, int], float],
    cfg: CohereConfig,
) -> dict[str, np.ndarray]:
    """Maps decoder `(kind, layer_idx, head_idx) -> gamma` to exact `o_proj.weight` column-block `DeltaW` matrices."""
    expected_shape = (cfg.dec_hidden, cfg.dec_q_heads * cfg.dec_head_dim)
    deltas: dict[str, np.ndarray] = {}
    cached_weights: dict[str, np.ndarray] = {}

    for spec, raw_gamma in head_scales.items():
        if not isinstance(spec, tuple) or len(spec) != 3:
            raise ValueError(f"head_scales key must be a 3-tuple (kind, layer_idx, head_idx), got {spec!r}")
        kind, layer_idx, head_idx = spec
        if kind not in ("self", "cross"):
            raise ValueError(f"Unsupported attention kind {kind!r}; expected 'self' or 'cross'")
        if isinstance(layer_idx, bool) or not isinstance(layer_idx, int) or not (0 <= layer_idx < cfg.dec_layers):
            raise ValueError(f"Decoder layer_idx {layer_idx!r} out of bounds [0, {cfg.dec_layers})")
        if isinstance(head_idx, bool) or not isinstance(head_idx, int) or not (0 <= head_idx < cfg.dec_q_heads):
            raise ValueError(f"Decoder head_idx {head_idx!r} out of bounds [0, {cfg.dec_q_heads})")
        if isinstance(raw_gamma, bool):
            raise ValueError(f"head scale gamma must be a real float >= 0, got {raw_gamma!r}")
        gamma = float(raw_gamma)
        if not (math.isfinite(gamma) and gamma >= 0.0):
            raise ValueError(f"head scale gamma for {spec!r} must be finite and >= 0, got {raw_gamma!r}")

        attn_name = "self_attention" if kind == "self" else "cross_attention"
        key = f"transf_decoder._decoder.layers.{layer_idx}.{attn_name}.o_proj.weight"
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

        c0 = head_idx * cfg.dec_head_dim
        c1 = (head_idx + 1) * cfg.dec_head_dim
        deltas[key][:, c0:c1] = (gamma - 1.0) * cached_weights[key][:, c0:c1]

    return deltas


def solve_nullspace_weight_edit(
    weight: np.ndarray,
    x_edit: np.ndarray,
    delta_y_edit: np.ndarray,
    cov_preserve: np.ndarray,
    *,
    lambda_preserve: float = 10.0,
    lambda_reg: float = 1e-2,
    use_exact_nullspace: bool = False,
    nullspace_rel_tol: float = 1e-3,
    max_preserved_rank: int | None = None,
    max_rel_frob_norm: float = 0.25,
) -> WeightEditSolution:
    """Closed-form constrained quadratic / exact AlphaEdit null-space weight solver in FP64."""
    w = np.asarray(weight, dtype=np.float64)
    x1 = np.asarray(x_edit, dtype=np.float64)
    dy1 = np.asarray(delta_y_edit, dtype=np.float64)
    if w.ndim != 2 or w.shape[0] == 0 or w.shape[1] == 0:
        raise ValueError(f"weight must be a non-empty 2D matrix, got shape {w.shape}")
    out_c, in_c = w.shape
    if x1.ndim != 2 or x1.shape[0] == 0 or x1.shape[1] != in_c:
        raise ValueError(f"x_edit must be non-empty 2D [N_edit, {in_c}], got shape {x1.shape}")
    if dy1.ndim != 2 or dy1.shape != (x1.shape[0], out_c):
        raise ValueError(f"delta_y_edit must have shape {(x1.shape[0], out_c)}, got {dy1.shape}")
    if not (np.all(np.isfinite(w)) and np.all(np.isfinite(x1)) and np.all(np.isfinite(dy1))):
        raise ValueError("weight, x_edit, and delta_y_edit must be finite")
    if not (math.isfinite(lambda_preserve) and lambda_preserve >= 0.0):
        raise ValueError(f"lambda_preserve must be finite and >= 0, got {lambda_preserve}")
    if not (math.isfinite(lambda_reg) and lambda_reg >= 0.0):
        raise ValueError(f"lambda_reg must be finite and >= 0, got {lambda_reg}")
    if not (math.isfinite(max_rel_frob_norm) and max_rel_frob_norm >= 0.0):
        raise ValueError(f"max_rel_frob_norm must be finite and >= 0, got {max_rel_frob_norm}")

    if use_exact_nullspace:
        u_null, c0, c0_eigs, c0_vecs, nullspace_rank, _ = _decompose_nullspace_basis(
            cov_preserve,
            rel_tol=nullspace_rel_tol,
            max_preserved_rank=max_preserved_rank,
        )
        if c0.shape != (in_c, in_c):
            raise ValueError(f"cov_preserve must have shape {(in_c, in_c)}, got {c0.shape}")
        if nullspace_rank == 0:
            delta_w = np.zeros_like(w, dtype=np.float64)
        else:
            z1 = x1 @ u_null
            gram = z1.T @ z1
            gram = 0.5 * (gram + gram.T)
            if lambda_reg > 0.0:
                gram[np.diag_indices(nullspace_rank)] += lambda_reg
            rhs = z1.T @ dy1
            delta_z_t = _solve_symmetric_linear(gram, rhs, strict_spd=lambda_reg > 0.0)
            delta_w = delta_z_t.T @ u_null.T
    else:
        c0, c0_eigs, c0_vecs = _validate_psd_covariance_eigh(cov_preserve, name="cov_preserve")
        if c0.shape != (in_c, in_c):
            raise ValueError(f"cov_preserve must have shape {(in_c, in_c)}, got {c0.shape}")
        nullspace_rank = -1
        gram = (x1.T @ x1) + (lambda_preserve * c0)
        gram = 0.5 * (gram + gram.T)
        if lambda_reg > 0.0:
            gram[np.diag_indices(in_c)] += lambda_reg
        rhs = x1.T @ dy1
        delta_w_t = _solve_symmetric_linear(gram, rhs, strict_spd=lambda_reg > 0.0)
        delta_w = delta_w_t.T

    if not np.all(np.isfinite(delta_w)):
        raise ValueError("solve_nullspace_weight_edit produced non-finite delta_w")

    delta_w, rel_frob_norm, trust_region_scale = _apply_trust_region(
        w,
        delta_w,
        max_rel_frob_norm=max_rel_frob_norm,
    )

    resid = delta_w @ x1.T - dy1.T
    edit_fit_mse = float(np.sum(resid * resid) / float(x1.shape[0] * out_c))
    drift_tr = _psd_quadratic_trace(delta_w, c0_eigs, c0_vecs, label="preserve_drift")
    base_tr = _psd_quadratic_trace(w, c0_eigs, c0_vecs, label="preserve_baseline")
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
    )


def solve_rank1_concept_erasure(
    weight: np.ndarray,
    direction: np.ndarray,
    cov_preserve: np.ndarray | None = None,
    *,
    strength: float = 1.0,
    use_exact_nullspace: bool = True,
    nullspace_rel_tol: float = 1e-2,
    max_preserved_rank: int | None = None,
    max_rel_frob_norm: float = 0.25,
) -> WeightEditSolution:
    """Closed-form rank-1 output-direction erasure with optional null-space projection or covariance damping."""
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

    u = d_vec / d_norm
    v_row = u @ w

    c0_eigs: np.ndarray | None = None
    c0_vecs: np.ndarray | None = None
    if cov_preserve is None:
        nullspace_rank = -1
        delta_w = -strength * np.outer(u, v_row)
    elif use_exact_nullspace:
        u_null, c0, c0_eigs, c0_vecs, nullspace_rank, _ = _decompose_nullspace_basis(
            cov_preserve,
            rel_tol=nullspace_rel_tol,
            max_preserved_rank=max_preserved_rank,
        )
        if c0.shape != (in_c, in_c):
            raise ValueError(f"cov_preserve must have shape {(in_c, in_c)}, got {c0.shape}")
        if nullspace_rank == 0:
            v_proj = np.zeros_like(v_row)
        else:
            v_proj = (v_row @ u_null) @ u_null.T
        delta_w = -strength * np.outer(u, v_proj)
    else:
        c0, c0_eigs, c0_vecs = _validate_psd_covariance_eigh(cov_preserve, name="cov_preserve")
        if c0.shape != (in_c, in_c):
            raise ValueError(f"cov_preserve must have shape {(in_c, in_c)}, got {c0.shape}")
        nullspace_rank = -1
        tr_c0 = float(np.trace(c0))
        if tr_c0 > 0.0 and strength > 0.0:
            damp = np.eye(in_c, dtype=np.float64) + (strength / tr_c0) * c0
            damp = 0.5 * (damp + damp.T)
            v_damped = _solve_symmetric_linear(damp, v_row, strict_spd=True)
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

    if c0_eigs is not None and c0_vecs is not None:
        drift_tr = _psd_quadratic_trace(delta_w, c0_eigs, c0_vecs, label="erasure_preserve_drift")
        base_tr = _psd_quadratic_trace(w, c0_eigs, c0_vecs, label="erasure_preserve_baseline")
        preserve_drift_rms = math.sqrt(drift_tr / float(out_c))
        preserve_rel_drift = math.sqrt(drift_tr / max(base_tr, 1e-30))
    else:
        preserve_drift_rms = 0.0
        preserve_rel_drift = 0.0

    return WeightEditSolution(
        delta_w=np.ascontiguousarray(delta_w, dtype=np.float64),
        rel_frob_norm=rel_frob_norm,
        edit_fit_mse=0.0,
        preserve_drift_rms=preserve_drift_rms,
        preserve_rel_drift=preserve_rel_drift,
        nullspace_rank=nullspace_rank,
        trust_region_scale=trust_region_scale,
    )


def _encode_bf16_rne(arr: np.ndarray) -> np.ndarray:
    """Encodes a finite array to little-endian uint16 BF16 with IEEE-754 round-to-nearest-even."""
    f32 = np.ascontiguousarray(arr, dtype="<f4")
    if not np.all(np.isfinite(f32)):
        raise ValueError("Cannot encode non-finite values to BF16")
    u32 = f32.view("<u4")
    rounding_bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    u16 = ((u32 + rounding_bias) >> np.uint32(16)).astype("<u2")
    if np.any((u16 & np.uint16(0x7F80)) == np.uint16(0x7F80)):
        raise ValueError("BF16 round-to-nearest-even overflowed to Inf")
    return u16


def _encode_tensor_bytes(arr: np.ndarray, dtype: str, *, key: str) -> tuple[bytes, np.ndarray]:
    """Encodes a finite FP64 array back to its exact safetensors dtype (`BF16`, `F16`, or `F32`)."""
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Edited tensor {key!r} contains non-finite values")
    if dtype == "F32":
        enc = np.ascontiguousarray(arr, dtype="<f4")
        if not np.all(np.isfinite(enc)):
            raise ValueError(f"Edited tensor {key!r} overflowed F32")
        return enc.tobytes(), enc.astype(np.float64)
    if dtype == "F16":
        enc = np.ascontiguousarray(arr, dtype="<f2")
        if not np.all(np.isfinite(enc)):
            raise ValueError(f"Edited tensor {key!r} overflowed F16")
        return enc.tobytes(), enc.astype(np.float64)
    if dtype == "BF16":
        u16 = _encode_bf16_rne(arr)
        decoded = (u16.astype(np.uint32) << np.uint32(16)).view(np.float32).astype(np.float64)
        return u16.tobytes(), decoded
    raise ValueError(f"Unsupported editable safetensors dtype {dtype!r} for tensor {key!r}")


def export_edited_checkpoint(
    stock_dir: str | Path,
    out_dir: str | Path,
    delta_weights: Mapping[str, np.ndarray],
    *,
    stage: str = "cohere_weight_edit",
    manifest_extra: Mapping[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Streams stock tensors into a new derived `out_dir/model.safetensors`, preserving exact dtypes and provenance.

    Never modifies or overwrites the immutable stock checkpoint (`model.stock.safetensors`).
    Returns `(out_safetensors_path, manifest_path)`.
    """
    stock_path = resolve_stock_safetensors_path(stock_dir)
    src_base = Path(stock_dir)
    if src_base.is_file():
        src_base = src_base.parent

    out_base = Path(out_dir)
    if out_base.name == STOCK_SAFETENSORS_NAME or out_base.resolve() == stock_path.resolve():
        raise ValueError(f"Refusing to write edited checkpoint onto immutable stock path: {out_base}")
    if out_base.exists() and not out_base.is_dir():
        raise ValueError(f"out_dir must be a directory path, got existing file: {out_base}")

    out_path = out_base / "model.safetensors"
    if out_path.name == STOCK_SAFETENSORS_NAME or out_path.resolve() == stock_path.resolve():
        raise ValueError(f"Refusing to overwrite stock checkpoint: {out_path}")

    stock_header, stock_data_offset = read_safetensors_header(stock_path)
    source_sha256 = sha256_file(stock_path)

    validated_deltas: dict[str, np.ndarray] = {}
    for key, raw_delta in delta_weights.items():
        if key == "__metadata__" or key not in stock_header:
            raise KeyError(f"Delta weight key {key!r} not found in stock checkpoint {stock_path}")
        info = stock_header[key]
        dtype = str(info["dtype"])
        if dtype not in ("BF16", "F16", "F32"):
            raise ValueError(f"Cannot apply floating-point delta to tensor {key!r} of dtype {dtype!r}")
        expected_shape = tuple(int(d) for d in info["shape"])
        dw = np.asarray(raw_delta, dtype=np.float64)
        if dw.shape != expected_shape:
            raise ValueError(f"Delta shape mismatch for {key!r}: expected {expected_shape}, got {dw.shape}")
        if not np.all(np.isfinite(dw)):
            raise ValueError(f"Delta weight for {key!r} contains non-finite values")
        validated_deltas[key] = dw

    raw_stock_meta = stock_header.get("__metadata__")
    merged_meta: dict[str, str] = (
        {str(k): str(v) for k, v in raw_stock_meta.items()} if isinstance(raw_stock_meta, dict) else {}
    )
    merged_meta.update(derived_safetensors_metadata(stage, source_sha256))
    ordered_meta = {k: merged_meta[k] for k in sorted(merged_meta)}

    tensor_keys = sorted(k for k in stock_header if k != "__metadata__")
    new_header: dict[str, Any] = {"__metadata__": ordered_meta}
    cur_offset = 0
    for key in tensor_keys:
        info = stock_header[key]
        src_s, src_e = int(info["data_offsets"][0]), int(info["data_offsets"][1])
        nbytes = src_e - src_s
        if nbytes < 0:
            raise ValueError(f"Corrupt safetensors offsets for {key!r}: [{src_s}, {src_e}]")
        new_header[key] = {
            "dtype": str(info["dtype"]),
            "shape": [int(d) for d in info["shape"]],
            "data_offsets": [cur_offset, cur_offset + nbytes],
        }
        cur_offset += nbytes

    header_bytes = json.dumps(new_header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")

    out_base.mkdir(parents=True, exist_ok=True)
    tmp_path = out_base / ".model.safetensors.tmp"
    per_tensor_stats: dict[str, dict[str, Any]] = {}
    committed = False
    try:
        with open(stock_path, "rb") as src_f, open(tmp_path, "wb") as dst_f:
            dst_f.write(struct.pack("<Q", len(header_bytes)))
            dst_f.write(header_bytes)
            for key in tensor_keys:
                info = stock_header[key]
                src_s, src_e = int(info["data_offsets"][0]), int(info["data_offsets"][1])
                nbytes = src_e - src_s
                src_f.seek(stock_data_offset + src_s)

                if key not in validated_deltas:
                    remaining = nbytes
                    while remaining > 0:
                        chunk = src_f.read(min(_STREAM_COPY_CHUNK_BYTES, remaining))
                        if not chunk:
                            raise ValueError(f"Unexpected EOF streaming untouched tensor {key!r} from {stock_path}")
                        dst_f.write(chunk)
                        remaining -= len(chunk)
                    continue

                raw_buf = src_f.read(nbytes)
                if len(raw_buf) != nbytes:
                    raise ValueError(f"Unexpected EOF reading tensor {key!r} from {stock_path}")
                dtype = str(info["dtype"])
                shape = tuple(int(d) for d in info["shape"])
                w_stock = decode_safetensors_f32_bytes(raw_buf, dtype, shape, key=key).astype(np.float64)
                dw = validated_deltas[key]
                w_target = w_stock + dw
                out_bytes, w_encoded = _encode_tensor_bytes(w_target, dtype, key=key)
                if len(out_bytes) != nbytes:
                    raise ValueError(
                        f"Encoded byte length mismatch for {key!r}: expected {nbytes}, got {len(out_bytes)}"
                    )
                dst_f.write(out_bytes)

                stock_frob = float(np.linalg.norm(w_stock))
                req_delta_frob = float(np.linalg.norm(dw))
                applied_diff = w_encoded - w_stock
                applied_delta_frob = float(np.linalg.norm(applied_diff))
                per_tensor_stats[key] = {
                    "dtype": dtype,
                    "shape": list(shape),
                    "stock_frob_norm": stock_frob,
                    "requested_delta_frob_norm": req_delta_frob,
                    "applied_delta_frob_norm": applied_delta_frob,
                    "rel_frob_norm": 0.0 if applied_delta_frob == 0.0 else applied_delta_frob / max(stock_frob, 1e-30),
                    "max_abs_applied_delta": float(np.max(np.abs(applied_diff))) if applied_diff.size else 0.0,
                }
        os.replace(tmp_path, out_path)
        os.chmod(out_path, 0o644)
        committed = True
    finally:
        if not committed and tmp_path.exists():
            tmp_path.unlink()

    copied_companions: list[str] = []
    if src_base.resolve() != out_base.resolve():
        for fname in _COHERE_COMPANION_FILES:
            src_item = src_base / fname
            if src_item.is_file():
                shutil.copy2(src_item, out_base / fname)
                copied_companions.append(fname)
        for dname in _COHERE_COMPANION_DIRS:
            src_sub = src_base / dname
            if src_sub.is_dir():
                shutil.copytree(src_sub, out_base / dname, dirs_exist_ok=True)
                copied_companions.append(f"{dname}/")

    output_sha256 = sha256_file(out_path)
    manifest: dict[str, Any] = {
        "schema": "cohere_weight_edit_v1",
        "stage": stage,
        "source_checkpoint": str(stock_path),
        "source_sha256": source_sha256,
        "output_checkpoint": str(out_path),
        "output_sha256": output_sha256,
        "edited_tensor_count": len(per_tensor_stats),
        "total_tensor_count": len(tensor_keys),
        "copied_companions": copied_companions,
        "tensors": per_tensor_stats,
    }
    if manifest_extra is not None:
        manifest["extra"] = dict(manifest_extra)

    manifest_path = out_base / "weight_edit_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out_path, manifest_path


__all__ = [
    "WeightEditEffect",
    "WeightEditEvent",
    "WeightEditFSM",
    "WeightEditIntrospection",
    "WeightEditPlan",
    "WeightEditSolution",
    "WeightEditState",
    "build_head_calming_deltas",
    "compute_nullspace_projector",
    "export_edited_checkpoint",
    "solve_nullspace_weight_edit",
    "solve_rank1_concept_erasure",
    "validate_psd_covariance",
    "weight_edit_step",
]
