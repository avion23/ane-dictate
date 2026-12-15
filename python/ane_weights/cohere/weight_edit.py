"""First-principles weight-space programming and null-space-protected editing for Cohere Transcribe 2.0.

Re-exports all model-agnostic solvers, quantization simulators, sequential exact-VJP repair, and safetensors
checkpoint diffing from `ane_weights.interp`, providing thin Cohere-default wrappers for head calming and export.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from ane_weights.cohere.spec import CohereConfig
from ane_weights.interp.checkpoint import (
    encode_bf16_rne,
    verify_edited_checkpoint_diff,
)
from ane_weights.interp.checkpoint import (
    export_edited_checkpoint as _interp_export_edited_checkpoint,
)
from ane_weights.interp.protocol import DecoderSpec
from ane_weights.interp.solver import (
    CovarianceSpec,
    SequentialEditConfig,
    SimQuantMode,
    WeightEditEffect,
    WeightEditEvent,
    WeightEditFSM,
    WeightEditIntrospection,
    WeightEditPlan,
    WeightEditSolution,
    WeightEditState,
    bf16_round_f64,
    collect_speech_covariances,
    compute_nullspace_projector,
    make_quant_simulated_overlay,
    matrix8_round_f64,
    prepare_covariance,
    quantize_weight_f64,
    solve_sequential_exact_vjp,
    validate_psd_covariance,
    weight_edit_step,
)
from ane_weights.interp.solver import (
    build_head_calming_deltas as _interp_build_head_calming_deltas,
)
from ane_weights.interp.solver import (
    solve_nullspace_weight_edit as _interp_solve_nullspace_weight_edit,
)
from ane_weights.interp.solver import (
    solve_rank1_concept_erasure as _interp_solve_rank1_concept_erasure,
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

# Backward-compatible alias for tests importing `_encode_bf16_rne` from `ane_weights.cohere.weight_edit`.
_encode_bf16_rne = encode_bf16_rne


def _cohere_o_proj_key(kind: str, layer_idx: int) -> str:
    attn_name = "self_attention" if kind == "self" else "cross_attention"
    return f"transf_decoder._decoder.layers.{int(layer_idx)}.{attn_name}.o_proj.weight"


def _to_decoder_spec(cfg: CohereConfig | DecoderSpec) -> DecoderSpec:
    if isinstance(cfg, DecoderSpec):
        return cfg
    return DecoderSpec(
        dec_layers=cfg.dec_layers,
        dec_hidden=cfg.dec_hidden,
        dec_q_heads=cfg.dec_q_heads,
        dec_head_dim=cfg.dec_head_dim,
        dec_ffn=cfg.dec_ffn,
        dec_vocab=cfg.dec_vocab,
        model_family="cohere_asr_v2",
    )


def build_head_calming_deltas(
    weights_by_key: Mapping[str, np.ndarray],
    head_scales: Mapping[tuple[str, int, int], float],
    cfg: CohereConfig | DecoderSpec,
) -> dict[str, np.ndarray]:
    """Maps decoder `(kind, layer_idx, head_idx) -> gamma` to exact Cohere `o_proj.weight` column-block deltas."""
    return _interp_build_head_calming_deltas(
        weights_by_key,
        head_scales,
        spec=_to_decoder_spec(cfg),
        o_proj_key=_cohere_o_proj_key,
    )


def solve_nullspace_weight_edit(
    weight: np.ndarray,
    x_edit: np.ndarray,
    delta_y_edit: np.ndarray,
    cov_preserve: np.ndarray | CovarianceSpec,
    *,
    lambda_preserve: float = 10.0,
    lambda_reg: float = 1e-2,
    use_exact_nullspace: bool = False,
    nullspace_tol: float | None = None,
    nullspace_rel_tol: float = 1e-3,
    max_preserved_rank: int | None = None,
    max_rel_frob_norm: float = 0.25,
    sample_weights: np.ndarray | None = None,
) -> WeightEditSolution:
    """Closed-form weighted null-space / covariance-penalized solver delegating to `ane_weights.interp.solver`."""
    eff_tol = nullspace_rel_tol if nullspace_tol is None else nullspace_tol
    return _interp_solve_nullspace_weight_edit(
        weight,
        x_edit,
        delta_y_edit,
        cov_preserve,
        lambda_preserve=lambda_preserve,
        lambda_reg=lambda_reg,
        nullspace_tol=eff_tol,
        use_exact_nullspace=use_exact_nullspace,
        max_preserved_rank=max_preserved_rank,
        max_rel_frob_norm=max_rel_frob_norm,
        sample_weights=sample_weights,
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
    """Closed-form rank-1 concept erasure delegating to `ane_weights.interp.solver`."""
    sol = _interp_solve_rank1_concept_erasure(
        weight,
        direction,
        cov_preserve,
        x_edit=x_edit,
        strength=strength,
        use_exact_nullspace=use_exact_nullspace,
        nullspace_rel_tol=nullspace_rel_tol,
        max_preserved_rank=max_preserved_rank,
        max_rel_frob_norm=max_rel_frob_norm,
    )
    if x_edit is None and sol.trust_region_scale == 1.0:
        return WeightEditSolution(
            delta_w=sol.delta_w,
            rel_frob_norm=sol.rel_frob_norm,
            edit_fit_mse=0.0,
            preserve_drift_rms=sol.preserve_drift_rms,
            preserve_rel_drift=sol.preserve_rel_drift,
            nullspace_rank=sol.nullspace_rank,
            trust_region_scale=sol.trust_region_scale,
        )
    return sol


def export_edited_checkpoint(
    stock_dir: str | Path,
    out_dir: str | Path,
    delta_weights: Mapping[str, np.ndarray],
    *,
    stage: str = "cohere_weight_edit",
    manifest_extra: Mapping[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Exports a derived Cohere checkpoint via `ane_weights.interp.checkpoint` with Cohere companion files & schema."""
    return _interp_export_edited_checkpoint(
        stock_dir,
        out_dir,
        delta_weights,
        stage=stage,
        schema="cohere_weight_edit_v1",
        companion_files=_COHERE_COMPANION_FILES,
        companion_dirs=_COHERE_COMPANION_DIRS,
        manifest_extra=manifest_extra,
    )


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
    "encode_bf16_rne",
    "export_edited_checkpoint",
    "make_quant_simulated_overlay",
    "matrix8_round_f64",
    "prepare_covariance",
    "quantize_weight_f64",
    "solve_nullspace_weight_edit",
    "solve_rank1_concept_erasure",
    "solve_sequential_exact_vjp",
    "validate_psd_covariance",
    "verify_edited_checkpoint_diff",
    "weight_edit_step",
]
