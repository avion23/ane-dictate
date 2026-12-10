"""Cohere Transcribe 2.0 (`cohere_asr_v2`) mixed-precision specification, reference forward, and healing FSM."""

from ane_weights.cohere.baseline import (
    COHERE_2B_REPO,
    COHERE_NANO_REPO,
    CohereCheckpointAudit,
    inspect_cohere_checkpoint,
)
from ane_weights.cohere.healing import (
    HealingEffect,
    HealingEvent,
    HealingFSM,
    HealingIntrospection,
    HealingState,
    healing_step,
    solve_block_gptq_w4,
    teacher_student_kl_loss,
)
from ane_weights.cohere.model import (
    apply_rope_1d,
    dilated_word_boundary_logits,
    fold_depthwise_bn,
    rmsnorm,
    swiglu,
)
from ane_weights.cohere.spec import (
    COHERE_SUPPORTED_LANGUAGES,
    CohereConfig,
    PrecisionTier,
    PromptSpec,
    TensorRole,
    TranscriptMode,
    ane_rmsnorm_exponent_gauge,
    classify_tensor_role,
    estimate_bundle_footprint_bytes,
)

__all__ = [
    "COHERE_2B_REPO",
    "COHERE_NANO_REPO",
    "COHERE_SUPPORTED_LANGUAGES",
    "CohereCheckpointAudit",
    "CohereConfig",
    "HealingEffect",
    "HealingEvent",
    "HealingFSM",
    "HealingIntrospection",
    "HealingState",
    "PrecisionTier",
    "PromptSpec",
    "TensorRole",
    "TranscriptMode",
    "ane_rmsnorm_exponent_gauge",
    "apply_rope_1d",
    "classify_tensor_role",
    "dilated_word_boundary_logits",
    "estimate_bundle_footprint_bytes",
    "fold_depthwise_bn",
    "healing_step",
    "inspect_cohere_checkpoint",
    "rmsnorm",
    "solve_block_gptq_w4",
    "swiglu",
    "teacher_student_kl_loss",
]
