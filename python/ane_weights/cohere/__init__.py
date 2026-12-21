"""Cohere Transcribe 2.0 (`cohere_asr_v2`) mixed-precision specification, reference forward, and healing FSM.

Exports are resolved lazily via PEP 562 `__getattr__` so importing lightweight submodules (such as
`ane_weights.cohere.quant_pack` or `ane_weights.cohere.spec`) never pulls in pipeline, eval, torch, or coremltools.
"""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, str] = {
    "CohereAsrAdapter": "adapter",
    "COHERE_2B_REPO": "baseline",
    "CohereCheckpointAudit": "baseline",
    "inspect_cohere_checkpoint": "baseline",
    "HealingEffect": "healing",
    "HealingEvent": "healing",
    "HealingFSM": "healing",
    "HealingIntrospection": "healing",
    "HealingState": "healing",
    "healing_step": "healing",
    "solve_block_gptq_w4": "healing",
    "teacher_student_kl_loss": "healing",
    "BUNDLE_MANIFEST_SCHEMA_VERSION": "hf_bundle",
    "COHERE_ANE_HF_REPO": "hf_bundle",
    "build_cohere_bundle_manifest": "hf_bundle",
    "is_safe_manifest_rel_path": "hf_bundle",
    "is_valid_sha256_hex": "hf_bundle",
    "prepare_cohere_hf_artifacts": "hf_bundle",
    "render_cohere_hf_model_card": "hf_bundle",
    "verify_cohere_bundle_manifest": "hf_bundle",
    "write_cohere_bundle_manifest": "hf_bundle",
    "apply_rope_1d": "model",
    "dilated_word_boundary_logits": "model",
    "fold_depthwise_bn": "model",
    "rmsnorm": "model",
    "swiglu": "model",
    "CoherePipelineEffect": "pipeline",
    "CoherePipelineEvent": "pipeline",
    "CoherePipelineFSM": "pipeline",
    "CoherePipelineSnapshot": "pipeline",
    "CoherePipelineState": "pipeline",
    "cohere_pipeline_step": "pipeline",
    "run_cohere_pipeline": "pipeline",
    "CohereReferenceModel": "reference",
    "CohereTokenizer": "reference",
    "DecoderForwardTrace": "reference",
    "DecoderLayerCache": "reference",
    "EncoderTrace": "reference",
    "WeightOverlay": "reference",
    "apply_rope_1d_vjp": "reference",
    "rmsnorm_vjp": "reference",
    "COHERE_SPECIAL_EMBED_OVERRIDE_TOKENS": "spec",
    "COHERE_SUPPORTED_LANGUAGES": "spec",
    "COHERE_TRAINED_CONTROL_TOKENS": "spec",
    "PW2_DOWN_GAUGE": "spec",
    "SWIGLU_DOWN_GAUGE": "spec",
    "CohereConfig": "spec",
    "DecoderQ4Policy": "spec",
    "PrecisionTier": "spec",
    "PromptSpec": "spec",
    "TensorRole": "spec",
    "TranscriptMode": "spec",
    "ane_rmsnorm_exponent_gauge": "spec",
    "build_encoder_q4_protection_plan": "spec",
    "classify_tensor_role": "spec",
    "cohere_ane_residual_scale": "spec",
    "cpu_head_schema_for_policy": "spec",
    "decoder_q4_policy_for_schema": "spec",
    "estimate_bundle_footprint_bytes": "spec",
    "expected_cpu_head_keys_for_policy": "spec",
    "expected_cpu_head_v2_keys": "spec",
    "expected_cpu_head_v3_hybrid_keys": "spec",
    "expected_cpu_head_v3_keys": "spec",
    "plan_runtime_ane_stages": "spec",
    "qk_subnormal_lift_scale": "spec",
    "resolve_decoder_q4_policy": "spec",
    "validate_bundle_jetsam_budget": "spec",
    "validate_control_token_vitality": "spec",
    "CohereJacobianLens": "trace",
    "ComponentAttribution": "trace",
    "HallucinationAuditReport": "trace",
    "HeadHallucinationScore": "trace",
    "LayerReadout": "trace",
    "TokenTraceStep": "trace",
    "TranscriptionTraceReport": "trace",
    "audit_hallucinations": "trace",
    "compute_component_attributions": "trace",
    "trace_transcription": "trace",
    "WeightEditEffect": "weight_edit",
    "WeightEditEvent": "weight_edit",
    "WeightEditFSM": "weight_edit",
    "WeightEditIntrospection": "weight_edit",
    "WeightEditPlan": "weight_edit",
    "WeightEditSolution": "weight_edit",
    "WeightEditState": "weight_edit",
    "build_head_calming_deltas": "weight_edit",
    "compute_nullspace_projector": "weight_edit",
    "export_edited_checkpoint": "weight_edit",
    "solve_nullspace_weight_edit": "weight_edit",
    "solve_rank1_concept_erasure": "weight_edit",
    "validate_psd_covariance": "weight_edit",
    "weight_edit_step": "weight_edit",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    mod_name = _EXPORTS.get(name)
    if mod_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(f".{mod_name}", __name__)
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
