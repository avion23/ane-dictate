"""Unified Parakeet fine-tuning pipeline: ordered stages, one fitness score per stage, accept or roll back.

What it computes. A source checkpoint W0 is taken through a fixed sequence of transforms. After each one the
candidate is scored by `evaluate_stage_fitness` and either replaces the accepted checkpoint or is discarded, so the
accepted checkpoint is always one that was measured, and its fitness never drops by more than the stated
tolerances (1e-6 for the algebraic gauges; for the two lossy steps, distillation and Q8 row clipping, 0.05
fitness points and at most one unit of the loss below).

Fitness. All terms are non-negative, so the loss is bounded below by 0 and the fitness lies in (0, 100]:

    composite_loss = 1.0  * live_norm_wer_pct
                   + 0.5  * batch_norm_wer_pct
                   + 1.5  * quiet_norm_wer_pct
                   + 0.20 * max(0, 100 - punct_f1)
                   + 5.0  * nonspeech_tokens
                   + 2.0  * filler_words
                   + 1000 * sticky_inf_count
                   + 0.35 * deletion_rate_pct
                   + 0.75 * max(0, mean_lag_s - 0.24)        (only when eval-stream measured a commit lag)
                   + 2.0  * max(0, mean_lag_s - 0.65)        (the same condition)
                   + 1.5  * max(0, p90_lag_s - 0.85)         (only when a 90th-percentile lag was measured)
                   + 0.75 * multilingual_norm_wer_pct        (only when non-English clips were scored)
                   + 0.50 * severe_noise_norm_wer_pct        (only when severe-noise clips were scored)
                   + 2.0  * max(0, ece - 0.05)               (only when word confidences were scored)
    fitness        = 100 / (1 + composite_loss)

x -> 100 / (1 + x) is strictly decreasing on x >= 0, so ranking by fitness is ranking by loss and every term
that gets worse lowers the fitness. The optional terms close the blind spots a scalar invites a search to exploit
(Goodhart): the lag term is continuous from 240 ms (three 80 ms encoder frames, below which a later commit is not
perceived) with a second slope above the 650 ms budget, so a drift of 384 -> 649 ms costs 0.2 instead of nothing;
the deletion rate makes "say less" (a blank bias that trades insertions for dropped words) cost more than the WER
alone charges; multilingual and severe-noise WER keep a gain on clean English from being paid for elsewhere; and
the calibration error protects the word confidences that tap-to-repair and the hesitation filter read. One
sticky-Inf accumulator event costs 1000, more than every other term can add up to on a working model: a checkpoint
that overflows the ANE accumulator has fitness < 0.1.

Stage order, and why it is this one:

    0 stock_baseline                   measure W0 as shipped (LayerNorm peak guard on all layers)
    1 algebraic_pre_canonicalize       exact gauges with the residual-stream scale gauge among them, from
                                       statistics measured on the centered weights; deployed with the guard on
                                       layer 0 only. If that graph overflows an accumulator: the exact gauges
                                       alone, guard on all layers
    2 ane_ste_distill                  STE training from the lossless canonical form; measured as trained
    3 post_distill_recanonicalize      the same gauges and a fresh residual measurement on what training produced;
                                       this is where distillation is accepted or rolled back (layer-0-only
                                       guard first, all-layer guard if only the accumulator objects)
    4 disfluency_and_head_calibration  breath-subspace projection of joint.enc, then bounded CMA-ES on the head:
                                       both read activations, so they come after the last change of the encoder
    5 quantize_and_export_coreml       Q8 row clipping (lossy, decided on the rows the loader will see, hence
                                       after every other weight change), then the q8 and q4 CoreML exports with
                                       the LayerNorm guard policy of the accepted checkpoint

The LayerNorm guard policy is part of the accepted state, not a constant: a checkpoint is exported with the
layer-0-only guard only if that graph was measured without a single accumulator overflow on the stress clips
(exact M2 audit) and on every clip of the evaluation bundle (sum(x^2) of each unguarded LayerNorm input).

Two evaluation backends produce a `StageFitness`: the MLX reference with the exported graph's LayerNorm
arithmetic (stages 0-5a; it has one decoding mode, so the live term repeats the batch WER) and the C++
`eval-stream` binary on an exported bundle (stage 5 exports; batch and live are separate runs and the commit
lag is measured). Fitness values are compared only within one backend.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import mmap
import re
import shutil
import struct
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

import numpy as np
from safetensors import safe_open

from ane_weights import asr_metrics
from ane_weights.audio import (
    build_acoustic_trigger_bank,
    build_stress_audio_clips,
    embed_in_cold_window,
    quiet_speech_copy,
    read_wav_f32,
    write_wav_f32,
)
from ane_weights.audit_ane import audit_ane_weights
from ane_weights.calibration import (
    TdtHead,
    build_calibration_set,
    decode_rows,
    default_nonspeech_clips,
    encode_clips,
    load_manifest_clips,
    resolve_manifest_wav,
    tokens_to_text,
)
from ane_weights.cma_es import DEFAULT_MAX_ABS_BLANK, MAX_HEAD_DIM, HeadParamSpace, refine_head
from ane_weights.geometry import checkpoint_health_stats
from ane_weights.parakeet_ref import relative_positions_mlx
from ane_weights.policy import (
    ANE_M2_ACC_LIMIT,
    DW_CONV_L1_PRESCALE_THRESHOLD,
    LINEAR2_PRE_SCALE,
    LN_EPS_FP16,
    LN_UNGUARDED_TARGET_SUM_X2,
    NORM_EPS,
    LnGuard,
    default_cache_dir,
    default_model_dir,
    discover_encoder_layer_indices,
    encoder_layer_prefix,
    fold_conformer_bn,
    ln_is_guarded,
)
from ane_weights.safetensors_io import (
    DERIVED_META_KEY,
    STAGE_META_KEY,
    STOCK_SAFETENSORS_NAME,
    derived_safetensors_metadata,
    link_companion_files,
    load_safetensors_numpy,
    load_vocab,
    read_safetensors_metadata,
    resolve_safetensors_path,
    save_safetensors_numpy,
    sha256_file,
)
from ane_weights.transforms import (
    _collect_h23_activations,
    apply_algebraic_gauges,
    cached_speech_wavs,
    measure_residual_ln_stats,
    optimize_q8_row_clipping,
    recanonicalize_and_regauge,
    residual_gauge_report,
    residual_ln_stats_per_clip,
    suppress_breath_subspace,
)
from ane_weights.types import BLANK_ID, D_MODEL, FILLER_WORDS, HEAD_DIM, HEADS, KERNEL, LAYERS, TransformStepReport

Weights = dict[str, np.ndarray]

# Weights of the composite loss (see the module docstring).
LOSS_W_LIVE_WER = 1.0
LOSS_W_BATCH_WER = 0.5
LOSS_W_QUIET_WER = 1.5
LOSS_W_PUNCT = 0.20
LOSS_W_NONSPEECH_TOKEN = 5.0
LOSS_W_FILLER_WORD = 2.0
LOSS_W_STICKY_INF = 1000.0
LOSS_W_DELETION_RATE = 0.35
# Commit lag: no penalty up to the perceptual floor, a gentle slope from there, a steep one above the budget.
LAG_PERCEPTUAL_FLOOR_S = 0.24  # 240 ms: three 80 ms FastConformer frames
LOSS_W_LAG_SLOPE = 0.75
LAG_BUDGET_S = 0.65
LOSS_W_LAG = 2.0  # added to LOSS_W_LAG_SLOPE above the budget
LAG_P90_BUDGET_S = 0.85
LOSS_W_P90_LAG = 1.5
LOSS_W_MULTILINGUAL_WER = 0.75
LOSS_W_SEVERE_NOISE_WER = 0.50  # the 0 dB and -5 dB end of arXiv:2509.14128v2 Table 6
LOSS_W_ECE = 2.0
ECE_BUDGET = 0.05

FITNESS_FORMULA = (
    f"composite_loss = {LOSS_W_LIVE_WER} * live_norm_wer_pct + {LOSS_W_BATCH_WER} * batch_norm_wer_pct + "
    f"{LOSS_W_QUIET_WER} * quiet_norm_wer_pct + {LOSS_W_PUNCT} * max(0, 100 - punct_f1) + "
    f"{LOSS_W_NONSPEECH_TOKEN} * nonspeech_tokens + {LOSS_W_FILLER_WORD} * filler_words + "
    f"{LOSS_W_STICKY_INF} * sticky_inf_count + {LOSS_W_DELETION_RATE} * deletion_rate_pct "
    f"[+ {LOSS_W_LAG_SLOPE} * max(0, mean_lag_s - {LAG_PERCEPTUAL_FLOOR_S}) + "
    f"{LOSS_W_LAG} * max(0, mean_lag_s - {LAG_BUDGET_S}) when a lag is measured] "
    f"[+ {LOSS_W_P90_LAG} * max(0, p90_lag_s - {LAG_P90_BUDGET_S}) when a p90 lag is measured] "
    f"[+ {LOSS_W_MULTILINGUAL_WER} * multilingual_norm_wer_pct when measured] "
    f"[+ {LOSS_W_SEVERE_NOISE_WER} * severe_noise_norm_wer_pct when measured] "
    f"[+ {LOSS_W_ECE} * max(0, ece - {ECE_BUDGET}) when measured]; fitness = 100 / (1 + composite_loss)"
)

# joint.joint_net.2.bias[<blank>] of the published parakeet-tdt-0.6b-v3 checkpoint.
STOCK_BLANK_BIAS = 1.7406954765319824
_BLANK_BIAS_TOL = 1e-4
EXPORT_PRECISIONS: tuple[str, ...] = ("q8", "q4")
STOCK_BASELINE_PRECISION = "q8"  # the precision the source is exported at for stage 0's on-device row
PIPELINE_REPORT = "pipeline_report.json"


class Stage(StrEnum):
    """The six stages, in execution order."""

    STOCK_BASELINE = "stock_baseline"
    ALGEBRAIC_PRE_CANONICALIZE = "algebraic_pre_canonicalize"
    ANE_STE_DISTILL = "ane_ste_distill"
    POST_DISTILL_RECANONICALIZE = "post_distill_recanonicalize"
    DISFLUENCY_AND_HEAD_CALIBRATION = "disfluency_and_head_calibration"
    QUANTIZE_AND_EXPORT_COREML = "quantize_and_export_coreml"


STAGE_ORDER: tuple[Stage, ...] = tuple(Stage)


class Decision(StrEnum):
    """Outcome of one step. Only KEPT changes the accepted checkpoint."""

    BASELINE = "BASELINE"  # the reference measurement of the source
    KEPT = "KEPT"  # candidate passed its gate and is the accepted checkpoint now
    ROLLED_BACK = "ROLLED_BACK"  # candidate failed its gate; the accepted checkpoint is unchanged
    MEASURED = "MEASURED"  # scored but not gated here (raw distillation; exported bundles)
    SKIPPED = "SKIPPED"  # step not run, or it had nothing to change
    FAILED = "FAILED"  # step raised or broke a hard requirement; the run reports failure


class EvalBackend(StrEnum):
    MLX = "mlx"
    EVAL_STREAM = "eval-stream"


class EvalSubset(StrEnum):
    HUMAN = "human"
    TTS = "tts"
    QUIET = "quiet"
    NONSPEECH = "nonspeech"


@dataclass(frozen=True)
class StageFitness:
    """Everything one evaluation measured; `composite_loss` and `fitness` are functions of these fields alone."""

    backend: EvalBackend
    ln_guard: LnGuard
    # ASR quality on the held-out bundle.
    live_norm_wer_pct: float
    batch_norm_wer_pct: float
    quiet_norm_wer_pct: float
    punct_f1: float  # percent, 100 when no reference of the bundle is punctuated
    nonspeech_tokens: int  # tokens (MLX) or words (eval-stream) decoded on clips that must decode to nothing
    filler_words: int
    mean_lag_s: float | None  # live commit lag; None when the backend does not measure one
    # ANE accumulator audit at `ln_guard`.
    sticky_inf_count: int
    max_ln_sum_x2: float  # largest sum(x^2) entering a LayerNorm accumulator as emitted (after the guard, if any)
    max_folded_dw_l1: float  # largest L1 norm of a BatchNorm-folded depthwise kernel
    # Weight statistics (`analyze_checkpoint_stats(compute_svd=False)`).
    q8_outlier_matrices: int
    median_abs_mean: float
    median_kurtosis: float
    median_gini: float
    tok_weight_mean: float | None
    blank_bias: float | None
    speech_clips: int = 0
    quiet_clips: int = 0
    nonspeech_clips: int = 0
    # Optional axes: None (or the neutral default) when the evaluation did not measure them.
    p90_lag_s: float | None = None  # 90th-percentile live commit lag
    deletion_rate_pct: float = 0.0  # deleted reference words per 100, over the speech and quiet clips
    multilingual_norm_wer_pct: float | None = None  # WER of the non-English clips, in their own orthography
    severe_noise_norm_wer_pct: float | None = None  # WER at 0 dB SNR and below
    ece: float | None = None  # expected calibration error of the word confidences, in [0, 1]
    padding_waste_pct: float | None = None  # telemetry, not part of the loss: bucket frames that held padding
    speech_ref_words: int = 0  # denominator of the batch and live WER
    quiet_ref_words: int = 0  # denominator of the quiet WER

    def __post_init__(self) -> None:
        for name in ("live_norm_wer_pct", "batch_norm_wer_pct", "quiet_norm_wer_pct"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value >= 0.0):
                raise ValueError(f"{name} must be finite and >= 0, got {value}")
        if not (math.isfinite(self.punct_f1) and 0.0 <= self.punct_f1 <= 100.0):
            raise ValueError(f"punct_f1 must be in [0, 100], got {self.punct_f1}")
        for name in ("nonspeech_tokens", "filler_words", "sticky_inf_count"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0, got {getattr(self, name)}")
        for name in ("mean_lag_s", "p90_lag_s", "multilingual_norm_wer_pct", "severe_noise_norm_wer_pct"):
            value = getattr(self, name)
            if value is not None and not (math.isfinite(value) and value >= 0.0):
                raise ValueError(f"{name} must be finite and >= 0 or None, got {value}")
        if not (math.isfinite(self.deletion_rate_pct) and self.deletion_rate_pct >= 0.0):
            raise ValueError(f"deletion_rate_pct must be finite and >= 0, got {self.deletion_rate_pct}")
        if self.ece is not None and not (math.isfinite(self.ece) and 0.0 <= self.ece <= 1.0):
            raise ValueError(f"ece must be in [0, 1] or None, got {self.ece}")
        if self.padding_waste_pct is not None and not (
            math.isfinite(self.padding_waste_pct) and 0.0 <= self.padding_waste_pct <= 100.0
        ):
            raise ValueError(f"padding_waste_pct must be in [0, 100] or None, got {self.padding_waste_pct}")
        for name in ("speech_ref_words", "quiet_ref_words"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0, got {getattr(self, name)}")

    @property
    def lag_loss(self) -> float:
        """Commit-lag terms: continuous and non-decreasing in both lags, zero when neither was measured."""
        loss = 0.0
        if self.mean_lag_s is not None:
            loss += LOSS_W_LAG_SLOPE * max(0.0, self.mean_lag_s - LAG_PERCEPTUAL_FLOOR_S)
            loss += LOSS_W_LAG * max(0.0, self.mean_lag_s - LAG_BUDGET_S)
        if self.p90_lag_s is not None:
            loss += LOSS_W_P90_LAG * max(0.0, self.p90_lag_s - LAG_P90_BUDGET_S)
        return loss

    @property
    def composite_loss(self) -> float:
        loss = (
            LOSS_W_LIVE_WER * self.live_norm_wer_pct
            + LOSS_W_BATCH_WER * self.batch_norm_wer_pct
            + LOSS_W_QUIET_WER * self.quiet_norm_wer_pct
            + LOSS_W_PUNCT * max(0.0, 100.0 - self.punct_f1)
            + LOSS_W_NONSPEECH_TOKEN * self.nonspeech_tokens
            + LOSS_W_FILLER_WORD * self.filler_words
            + LOSS_W_STICKY_INF * self.sticky_inf_count
            + LOSS_W_DELETION_RATE * self.deletion_rate_pct
            + self.lag_loss
        )
        if self.multilingual_norm_wer_pct is not None:
            loss += LOSS_W_MULTILINGUAL_WER * self.multilingual_norm_wer_pct
        if self.severe_noise_norm_wer_pct is not None:
            loss += LOSS_W_SEVERE_NOISE_WER * self.severe_noise_norm_wer_pct
        if self.ece is not None:
            loss += LOSS_W_ECE * max(0.0, self.ece - ECE_BUDGET)
        return loss

    @property
    def fitness(self) -> float:
        return 100.0 / (1.0 + self.composite_loss)

    def to_dict(self) -> dict[str, Any]:
        out = dataclasses.asdict(self)
        out["backend"] = self.backend.value
        out["ln_guard"] = self.ln_guard.value
        out["composite_loss"] = self.composite_loss
        out["fitness"] = self.fitness
        # The smallest WER step each denominator can show: a difference below it is not a measurement.
        out["one_word_quantum_pct"] = 100.0 / self.speech_ref_words if self.speech_ref_words else None
        out["quiet_one_word_quantum_pct"] = 100.0 / self.quiet_ref_words if self.quiet_ref_words else None
        return out


@dataclass(frozen=True)
class Gate:
    """Acceptance rule of a step: no sticky Inf, and fitness against the accepted checkpoint's.

    `tolerance` is how far below the reference the fitness may fall; `strict` demands a fitness above the
    reference instead. The two flags add the conditions of the calibration steps: no more non-speech tokens
    than the accepted checkpoint decodes (so none at all once it is silent; a checkpoint that is not silent yet
    may be repaired step by step, as with `calibration.strictly_better`) and no higher WER on quiet speech.
    The multilingual and severe-noise flags roll a candidate back when the candidate's WER on that axis is
    higher than the reference's. Both sides must measure the exact same set of optional loss axes; otherwise
    `decide()` raises `ValueError` rather than comparing mismatched objectives.
    """

    tolerance: float = 0.0
    strict: bool = False
    forbid_nonspeech_regression: bool = False
    forbid_quiet_regression: bool = False
    forbid_multilingual_regression: bool = False
    forbid_severe_noise_regression: bool = False
    # Largest increase of the composite loss a tolerance may admit. A fitness tolerance alone is not a quality
    # bound: d fitness = -100 d loss / (1 + loss)^2, so 0.05 fitness points are 0.02 loss units at loss 5 but 56
    # (eleven hallucinated tokens) at the loss of 334 the stock checkpoint has on the evaluation bundle.
    max_loss_increase: float = math.inf

    def __post_init__(self) -> None:
        if not math.isfinite(self.tolerance) or self.tolerance < 0.0:
            raise ValueError(f"Gate.tolerance must be finite and >= 0, got {self.tolerance}")
        if math.isnan(self.max_loss_increase) or self.max_loss_increase < 0.0:
            raise ValueError(f"Gate.max_loss_increase must be non-NaN and >= 0, got {self.max_loss_increase}")


# 0.05 fitness points or one loss unit (one point of live WER), whichever is less: the fitness bound is the
# tighter one below a loss of 43.7, the loss bound above.
LOSSY_STEP_MAX_LOSS_INCREASE = 1.0
GATE_PRE_CANONICALIZE = Gate(tolerance=1e-6)
MULTILINGUAL_EVAL_LANGS: tuple[str, ...] = ("de", "fr", "es", "it", "nl")
GATE_POST_DISTILL = Gate(
    tolerance=0.05,
    forbid_multilingual_regression=True,
    max_loss_increase=LOSSY_STEP_MAX_LOSS_INCREASE,
)
GATE_CALIBRATION = Gate(
    strict=True,
    forbid_nonspeech_regression=True,
    forbid_quiet_regression=True,
    forbid_multilingual_regression=True,
    forbid_severe_noise_regression=True,
)
GATE_Q8_CLIP = Gate(tolerance=0.05, max_loss_increase=LOSSY_STEP_MAX_LOSS_INCREASE)


_OPTIONAL_LOSS_AXES: tuple[str, ...] = (
    "mean_lag_s",
    "p90_lag_s",
    "multilingual_norm_wer_pct",
    "severe_noise_norm_wer_pct",
    "ece",
)


def decide(gate: Gate, candidate: StageFitness, reference: StageFitness) -> tuple[Decision, str]:
    """KEPT or ROLLED_BACK for `candidate` against the accepted `reference`, with the reason."""
    if candidate.backend is not reference.backend:
        raise ValueError(f"cannot gate a {candidate.backend.value} fitness against a {reference.backend.value} one")
    mismatched_axes = [
        axis
        for axis in _OPTIONAL_LOSS_AXES
        if (getattr(candidate, axis) is None) != (getattr(reference, axis) is None)
    ]
    if mismatched_axes:
        detail = ", ".join(
            f"{axis} (candidate={getattr(candidate, axis)!r}, reference={getattr(reference, axis)!r})"
            for axis in mismatched_axes
        )
        raise ValueError(f"cannot gate candidate against reference with different measured optional axes: {detail}")
    if candidate.sticky_inf_count != 0:
        return Decision.ROLLED_BACK, f"sticky_inf_count={candidate.sticky_inf_count}"
    if gate.forbid_nonspeech_regression and candidate.nonspeech_tokens > reference.nonspeech_tokens:
        return Decision.ROLLED_BACK, (f"nonspeech_tokens {reference.nonspeech_tokens} -> {candidate.nonspeech_tokens}")
    if gate.forbid_quiet_regression and candidate.quiet_norm_wer_pct > reference.quiet_norm_wer_pct:
        return Decision.ROLLED_BACK, (
            f"quiet WER {reference.quiet_norm_wer_pct:.3f}% -> {candidate.quiet_norm_wer_pct:.3f}%"
        )
    guarded = (
        (gate.forbid_multilingual_regression, "multilingual", "multilingual_norm_wer_pct"),
        (gate.forbid_severe_noise_regression, "severe-noise", "severe_noise_norm_wer_pct"),
    )
    for forbidden, label, field in guarded:
        before, after = getattr(reference, field), getattr(candidate, field)
        if forbidden and before is not None and after is not None and after > before:
            return Decision.ROLLED_BACK, f"{label} WER {before:.3f}% -> {after:.3f}%"
    delta = f"fitness {reference.fitness:.4f} -> {candidate.fitness:.4f}"
    if gate.strict:
        if candidate.fitness > reference.fitness:
            return Decision.KEPT, delta
        return Decision.ROLLED_BACK, f"{delta}: no strict improvement"
    if candidate.fitness < reference.fitness - gate.tolerance:
        return Decision.ROLLED_BACK, f"{delta}: below the tolerance of {gate.tolerance:g}"
    if candidate.composite_loss > reference.composite_loss + gate.max_loss_increase:
        return Decision.ROLLED_BACK, (
            f"loss {reference.composite_loss:.3f} -> {candidate.composite_loss:.3f}: "
            f"more than {gate.max_loss_increase:g} worse"
        )
    return Decision.KEPT, delta


@dataclass(frozen=True)
class StageResult:
    """One row of the report. `accepted_fitness` is the accepted checkpoint's MLX fitness after this step."""

    stage: Stage
    step: str
    decision: Decision
    fitness: StageFitness | None
    accepted_fitness: float | None
    reason: str
    elapsed_s: float
    details: dict[str, Any] = dataclasses.field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage_index": STAGE_ORDER.index(self.stage),
            "stage": self.stage.value,
            "step": self.step,
            "decision": self.decision.value,
            "fitness": self.fitness.to_dict() if self.fitness is not None else None,
            "accepted_fitness": self.accepted_fitness,
            "reason": self.reason,
            "elapsed_s": self.elapsed_s,
            "details": self.details,
        }


@dataclass(frozen=True)
class PipelineReport:
    source: str
    source_sha256: str
    out_dir: str
    final_checkpoint: str
    final_ln_guard: LnGuard
    final_alpha_l0: float
    results: tuple[StageResult, ...]
    config: dict[str, Any]

    @property
    def ok(self) -> bool:
        return all(r.decision is not Decision.FAILED for r in self.results)

    def to_dict(self) -> dict[str, Any]:
        """Strict-JSON payload: non-finite numbers (an epsilon ratio over a zero variance) become null."""
        return json_safe(self._payload())

    def _payload(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "source": self.source,
            "source_sha256": self.source_sha256,
            "out_dir": self.out_dir,
            "final_checkpoint": self.final_checkpoint,
            "final_ln_guard": self.final_ln_guard.value,
            "final_alpha_l0": self.final_alpha_l0,
            "fitness_formula": FITNESS_FORMULA,
            "config": self.config,
            "results": [r.to_dict() for r in self.results],
        }


# --- evaluation bundle ----------------------------------------------------------------------------------------


@dataclass(frozen=True)
class EvalClip:
    clip_id: str
    subset: EvalSubset
    audio: np.ndarray
    ref: str  # "" for NONSPEECH
    language: str = "en"  # normalization and hesitation rules the clip is scored with


@dataclass(frozen=True)
class EvalBundle:
    """The fixed clips every stage is scored on, and the clips of the accumulator audit."""

    clips: tuple[EvalClip, ...]
    stress: tuple[np.ndarray, ...]  # 0 dBFS speech, clipped and impulsive audio: residual statistics and audit
    audit_speech: tuple[np.ndarray, ...]  # ordinary speech audited next to the stress clips

    def __post_init__(self) -> None:
        subsets = {clip.subset for clip in self.clips}
        if not subsets & {EvalSubset.HUMAN, EvalSubset.TTS}:
            raise ValueError("EvalBundle needs at least one HUMAN or TTS clip")
        if EvalSubset.QUIET not in subsets:
            raise ValueError("EvalBundle needs at least one QUIET clip")
        if any((clip.ref == "") != (clip.subset is EvalSubset.NONSPEECH) for clip in self.clips):
            raise ValueError("exactly the NONSPEECH clips have an empty reference")
        if not self.stress:
            raise ValueError("EvalBundle needs at least one stress clip")

    def audit_clips(self) -> list[dict[str, Any]]:
        stress = [{"id": f"stress_{i}", "category": "stress", "audio": a} for i, a in enumerate(self.stress)]
        speech = [{"id": f"speech_{i}", "category": "speech", "audio": a} for i, a in enumerate(self.audit_speech)]
        return stress + speech


def _evenly_spaced(items: Sequence[Any], count: int) -> list[Any]:
    if count <= 0:
        return []
    if len(items) <= count:
        return list(items)
    return [items[i] for i in np.linspace(0, len(items) - 1, count).round().astype(int)]


def build_eval_bundle(
    cache_dir: str | Path | None = None,
    *,
    max_human: int = 12,
    max_tts: int = 24,
    max_quiet: int = 8,
    max_nonspeech: int = 16,
    audit_speech_clips: int = 2,
    max_multilingual_per_lang: int = 0,
    trigger_seed: int = 4242,
) -> EvalBundle:
    """The deterministic held-out bundle from the cache: a function of the cache contents and the arguments.

    HUMAN is `librispeech_human`, TTS the spoken clips of `neural_tts_test` (evenly spaced over its categories),
    QUIET -52 dBFS copies of half of each, NONSPEECH the empty-reference clips of `neural_tts_test`, the
    odd-numbered clips of `calib_nonspeech_wide` (the even-numbered ones are left to head calibration) and the
    acoustic trigger bank in cold windows, drawn with a seed no calibration step uses. A missing
    `librispeech_human` or `neural_tts_test` is an error: a fitness measured on a different bundle would not
    be comparable, so nothing is substituted.
    """
    root = Path(cache_dir) if cache_dir is not None else default_cache_dir()
    human_dir = root / "librispeech_human"
    tts_dir = root / "neural_tts_test"
    missing = [str(d / "manifest.json") for d in (human_dir, tts_dir) if not (d / "manifest.json").is_file()]
    if missing:
        raise FileNotFoundError(f"evaluation bundle needs {', '.join(missing)}")

    human_entries = json.loads((human_dir / "manifest.json").read_text(encoding="utf-8"))[: max(max_human, 0)]
    human = [
        EvalClip(str(e["id"]), EvalSubset.HUMAN, read_wav_f32(resolve_manifest_wav(human_dir, e["wav"])), e["ref"])
        for e in human_entries
    ]
    tts_entries = json.loads((tts_dir / "manifest.json").read_text(encoding="utf-8"))["clips"]
    spoken = _evenly_spaced([e for e in tts_entries if e["text"].strip()], max_tts)
    tts = [
        EvalClip(str(e["id"]), EvalSubset.TTS, read_wav_f32(resolve_manifest_wav(tts_dir, e["wav"])), e["text"])
        for e in spoken
    ]
    n_quiet_human = min(len(human), max_quiet // 2)
    quiet_src = human[:n_quiet_human] + _evenly_spaced(tts, max_quiet - n_quiet_human)
    quiet = [EvalClip(f"quiet:{c.clip_id}", EvalSubset.QUIET, quiet_speech_copy(c.audio), c.ref) for c in quiet_src]

    silent_entries = [(tts_dir, e) for e in tts_entries if not e["text"].strip()]
    wide_dir = root / "calib_nonspeech_wide"
    if (wide_dir / "manifest.json").is_file():
        wide = json.loads((wide_dir / "manifest.json").read_text(encoding="utf-8"))["clips"]
        silent_entries += [(wide_dir, e) for e in wide[1::2]]
    nonspeech = [
        EvalClip(str(e["id"]), EvalSubset.NONSPEECH, read_wav_f32(resolve_manifest_wav(base, e["wav"])), "")
        for base, e in _evenly_spaced(silent_entries, max_nonspeech)
    ]
    rng = np.random.default_rng(trigger_seed)
    for i, item in enumerate(build_acoustic_trigger_bank(seed=trigger_seed)):
        window = embed_in_cold_window(np.asarray(item["audio"], dtype=np.float32), rng, window_s=0.80)[0]
        nonspeech.append(EvalClip(f"trigger_{i}:{item['category']}", EvalSubset.NONSPEECH, window, ""))

    multilingual: list[EvalClip] = []
    if max_multilingual_per_lang > 0:
        corpora_root = root / "corpora"
        missing_ml = [
            str(corpora_root / f"mls-{lang}" / "manifest.json")
            for lang in MULTILINGUAL_EVAL_LANGS
            if not (corpora_root / f"mls-{lang}" / "manifest.json").is_file()
        ]
        if missing_ml:
            raise FileNotFoundError(
                f"multilingual evaluation bundle needs {', '.join(missing_ml)} "
                "(pass max_multilingual_per_lang=0 / --eval-multilingual-per-lang 0 to disable)"
            )
        for lang in MULTILINGUAL_EVAL_LANGS:
            cdir = corpora_root / f"mls-{lang}"
            cman = cdir / "manifest.json"
            raw_clips = json.loads(cman.read_text(encoding="utf-8")).get("clips", [])
            picked = [
                e for e in raw_clips
                if str(e.get("ref", "")).strip() and resolve_manifest_wav(cdir, e["wav"]).is_file()
            ][:max_multilingual_per_lang]
            if not picked:
                raise ValueError(f"{cman}: holds no valid multilingual evaluation clips for {lang!r}")
            for e in picked:
                multilingual.append(
                    EvalClip(
                        f"mls_{lang}:{e['id']}",
                        EvalSubset.HUMAN,
                        read_wav_f32(resolve_manifest_wav(cdir, e["wav"])),
                        str(e["ref"]),
                        language=lang,
                    )
                )

    stress = tuple(np.asarray(c["audio"], dtype=np.float32) for c in build_stress_audio_clips(None))
    return EvalBundle(
        clips=tuple(human + multilingual + tts + quiet + nonspeech),
        stress=stress,
        audit_speech=tuple(c.audio for c in human[: max(audit_speech_clips, 0)]),
    )


# --- scoring --------------------------------------------------------------------------------------------------


# Words whose reading depends on the language ("um f\u00fcnf Uhr", "er is") or on a preceding number ("5 mm").
_CONTEXT_FILLERS = frozenset({"um", "er", "mm"})


def _filler_counts(text: str, language: str) -> Counter[str]:
    cased = any(ch.islower() for ch in text)
    counts: Counter[str] = Counter()
    kept = ""
    for raw in text.split():
        after_digit = kept[-1:].isascii() and kept[-1:].isdigit()
        stem = raw.translate(asr_metrics._CHAR_FOLD).strip(asr_metrics._HESITATION_OUTER)
        low = stem.lower()
        is_all_caps_abbrev = cased and len(stem) >= 2 and all("A" <= ch <= "Z" for ch in stem)
        if asr_metrics.is_hesitation_token(raw, language=language, after_digit=after_digit, cased_text=cased) or (
            not is_all_caps_abbrev and low in FILLER_WORDS and low not in _CONTEXT_FILLERS
        ):
            counts[low] += 1
        else:
            kept = raw
    return counts


def count_filler_words(ref: str, hyp: str, *, language: str = "en") -> int:
    """Hesitation words the hypothesis has beyond the reference's own count of each.

    A hesitation is one of `FILLER_WORDS` or a word `asr_metrics.is_hesitation_token` names for `language`:
    ``um`` and ``er`` are words in German, Dutch, Portuguese, Danish, and Swedish and fillers elsewhere, and
    ``mm`` after a number is a unit.
    """
    ref_counts = _filler_counts(ref, language)
    return sum(max(0, n - ref_counts[word]) for word, n in _filler_counts(hyp, language).items())


@dataclass(frozen=True)
class _WordErrors:
    """Normalized word error counts of a set of (reference, hypothesis, language) triples."""

    errors: int
    deletions: int
    ref_words: int

    @property
    def wer_pct(self) -> float:
        return 100.0 * self.errors / self.ref_words


def _norm_word_errors(triples: Sequence[tuple[str, str, str]], what: str) -> _WordErrors:
    errors = deletions = ref_words = 0
    for ref, hyp, language in triples:
        ref_w = asr_metrics.normalize_asr_words(ref, language=language)
        subs, dels, ins = asr_metrics.edit_ops(ref_w, asr_metrics.normalize_asr_words(hyp, language=language))
        errors += subs + dels + ins
        deletions += dels
        ref_words += len(ref_w)
    if ref_words == 0:
        raise ValueError(f"no reference words in the {what} clips: the WER is undefined")
    return _WordErrors(errors, deletions, ref_words)


def score_bundle_transcripts(
    clips: Sequence[EvalClip], hyps: Sequence[str], nonspeech_units: Sequence[int]
) -> dict[str, Any]:
    """ASR terms of the fitness from one hypothesis per clip.

    `nonspeech_units` holds, per NONSPEECH clip in order, what the backend decoded there (tokens or words).
    Punctuation F1 is pooled over the clips whose reference is punctuated: an unpunctuated reference
    (LibriSpeech) says nothing about where marks belong. Every clip is normalized and searched for hesitations
    by the rules of its own `language`. ``deletion_rate_pct`` is the deleted share of the reference words of the
    speech and quiet clips; ``multilingual_norm_wer_pct`` is the WER of the non-English ones among them, None
    when the bundle has none.
    """
    if len(clips) != len(hyps):
        raise ValueError(f"{len(clips)} clips but {len(hyps)} hypotheses")
    pairs: dict[EvalSubset, list[tuple[str, str, str]]] = {subset: [] for subset in EvalSubset}
    for clip, hyp in zip(clips, hyps, strict=True):
        pairs[clip.subset].append((clip.ref, hyp, clip.language))
    if len(nonspeech_units) != len(pairs[EvalSubset.NONSPEECH]):
        raise ValueError(f"{len(pairs[EvalSubset.NONSPEECH])} NONSPEECH clips but {len(nonspeech_units)} counts")
    loud = pairs[EvalSubset.HUMAN] + pairs[EvalSubset.TTS]
    quiet = pairs[EvalSubset.QUIET]
    tp = n_ref = n_hyp = 0
    for ref, hyp, _ in loud + quiet:
        matched, ref_marks, hyp_marks = asr_metrics.punct_f1_counts(ref, hyp)
        if ref_marks:
            tp, n_ref, n_hyp = tp + matched, n_ref + ref_marks, n_hyp + hyp_marks
    loud_errors = _norm_word_errors(loud, "HUMAN and TTS")
    quiet_errors = _norm_word_errors(quiet, "QUIET")
    foreign = [t for t in loud + quiet if not asr_metrics.is_english_language(t[2])]
    every = [t for pairs_ in pairs.values() for t in pairs_]
    return {
        "norm_wer_pct": loud_errors.wer_pct,
        "quiet_norm_wer_pct": quiet_errors.wer_pct,
        "punct_f1": 100.0 * 2 * tp / (n_ref + n_hyp) if n_ref else 100.0,
        "nonspeech_tokens": int(sum(nonspeech_units)),
        "filler_words": sum(count_filler_words(ref, hyp, language=language) for ref, hyp, language in every),
        "deletion_rate_pct": 100.0
        * (loud_errors.deletions + quiet_errors.deletions)
        / (loud_errors.ref_words + quiet_errors.ref_words),
        "multilingual_norm_wer_pct": _norm_word_errors(foreign, "non-English").wer_pct if foreign else None,
        "speech_ref_words": loud_errors.ref_words,
        "quiet_ref_words": quiet_errors.ref_words,
        "speech_clips": len(loud),
        "quiet_clips": len(quiet),
        "nonspeech_clips": len(pairs[EvalSubset.NONSPEECH]),
    }


def build_gauge_clips(
    cache_dir: str | Path | None,
    stress: Sequence[np.ndarray],
    *,
    max_speech: int = 24,
    max_nonspeech: int = 16,
) -> list[np.ndarray]:
    """Clips the residual-stream statistics of the gauge are measured on; disjoint from the evaluation bundle.

    The 0 dBFS stress clips, Kokoro training speech, and non-speech: silence, faint noise, the even-numbered
    clips of `calib_nonspeech_wide` and the acoustic trigger bank in cold windows (the bank's default seed; the
    bundle draws its own). Speech alone does not span the stream: on the stock checkpoint layer 2 carries
    twelve times the sum(x^2) of 0 dBFS speech on a click in a quiet room, and the smallest variances come
    from the quiet frames, which is what the epsilon floor of the gauge needs to see. Without a cache this is
    the stress clips, the synthetic non-speech and the trigger bank.
    """
    root = Path(cache_dir) if cache_dir is not None else default_cache_dir()
    clips = [np.asarray(a, dtype=np.float32) for a in stress]
    clips += [read_wav_f32(p) for p in cached_speech_wavs(root, max_human=0, max_kokoro=max_speech)]
    clips += default_nonspeech_clips()
    wide = root / "calib_nonspeech_wide" / "manifest.json"
    if wide.is_file():
        entries = json.loads(wide.read_text(encoding="utf-8"))["clips"][0::2]
        clips += [
            read_wav_f32(resolve_manifest_wav(wide.parent, e["wav"])) for e in _evenly_spaced(entries, max_nonspeech)
        ]
    rng = np.random.default_rng(123)
    for item in build_acoustic_trigger_bank(seed=42):
        clips.append(embed_in_cold_window(np.asarray(item["audio"], dtype=np.float32), rng, window_s=0.80)[0])
    return clips


def max_folded_dw_l1(weights: Weights) -> float:
    """Largest L1 norm over channels and layers of the depthwise kernels with their BatchNorm folded in."""
    worst = 0.0
    for idx in discover_encoder_layer_indices(weights):
        p = encoder_layer_prefix(idx)
        dw_w, _ = fold_conformer_bn(
            weights[p + "conv.batch_norm.weight"],
            weights[p + "conv.batch_norm.bias"],
            weights[p + "conv.batch_norm.running_mean"],
            weights[p + "conv.batch_norm.running_var"],
            weights[p + "conv.depthwise_conv.weight"],
        )
        l1 = np.sum(np.abs(dw_w.reshape(dw_w.shape[0], -1).astype(np.float64)), axis=1)
        worst = max(worst, float(np.max(l1, initial=0.0)))
    return worst


def _audit_sticky_inf_count(audit: dict[str, Any]) -> int:
    """Total sticky-Inf events from an `audit_ane_weights` report: layers 0..23 plus `joint_enc`."""
    layers = audit["per_layer_max"]
    layer_sticky = audit["emitted_ln_sticky_inf_instances"] + sum(
        p["conv1x1_q8_after_fix_sticky_inf"] + p["dw_conv_after_fix_sticky_inf"] + p["matmul_sticky_inf"]
        for p in layers
    )
    joint_enc_sticky = sum(
        int(c["joint_enc"]["q8_prescale"]["sticky_inf_count"])
        for c in audit.get("clips", ())
        if isinstance(c, dict) and "joint_enc" in c
    )
    return int(layer_sticky) + joint_enc_sticky


def ane_accumulator_health(weights: Weights, bundle: EvalBundle, ln_guard: LnGuard) -> dict[str, Any]:
    """Accumulator health of the graph `parakeet_coreml.py` would emit for `ln_guard`, in two parts.

    The exact M2 fixed-point audit runs on the stress clips and the audit speech: latched accumulators of the
    emitted LayerNorms, of the 1x1 convolutions after the loader's FP16 promotion, of the depthwise convolutions
    after their prescale, of the attention matmuls, and of `joint.enc`.

    Those few clips do not bound an unguarded LayerNorm: the sum(x^2) entering it depends on the input, and on
    the stock checkpoint clicks, a DC floor or HVAC noise drive layer 2 to twelve times what 0 dBFS speech
    does. So every clip of the bundle is also passed through the MLX model with the deployed LayerNorm, and
    each clip on which an unguarded layer reaches the accumulator limit of 32,768 counts as one more sticky
    Inf. A guarded LayerNorm receives x / max(0.25 * peak, 1), whose sum is at most 16 * D_MODEL = 16,384, so
    under `LnGuard.ALL` that pass has nothing to find and is skipped.

    `max_ln_sum_x2` is the largest LayerNorm sum as emitted, over both parts.
    """
    guard = LnGuard(ln_guard)
    audit = audit_ane_weights(weights, bundle.audit_clips(), ln_guard=guard)
    layers = audit["per_layer_max"]
    audit_sticky = _audit_sticky_inf_count(audit)
    emitted = [p["peak_norm_025_ln_max_sum_x2"] if p["ln_guarded"] else p["raw_ln_max_sum_x2"] for p in layers]
    worst = float(max(emitted))
    unguarded = [i for i in range(len(layers)) if not ln_is_guarded(guard, i)]
    overflow_clips = 0
    if unguarded:
        per_clip = residual_ln_stats_per_clip(weights, [clip.audio for clip in bundle.clips], ane_ln=guard)
        clip_peaks = [max(sums[i] for i in unguarded) for sums, _ in per_clip]
        overflow_clips = sum(1 for peak in clip_peaks if peak >= ANE_M2_ACC_LIMIT)
        worst = max(worst, *clip_peaks)
    return {"sticky_inf_count": audit_sticky + overflow_clips, "max_ln_sum_x2": worst}


def evaluate_stage_fitness(
    weights: Weights,
    pieces: list[str],
    bundle: EvalBundle,
    *,
    ln_guard: LnGuard,
) -> StageFitness:
    """Scores an in-memory checkpoint with the MLX reference under the exported graph's LayerNorm policy.

    One encoder pass over the bundle (O(total frames) through 24 layers), one batched greedy decode, the
    weight statistics (O(parameters log parameters) for the Gini sort) and `ane_accumulator_health` (the exact
    audit on the stress clips and, with unguarded layers, a second encoder pass over the bundle). Raises
    FloatingPointError when the encoder output is not finite.
    """
    guard = LnGuard(ln_guard)
    enc = encode_clips(weights, [clip.audio for clip in bundle.clips], ane_ln=guard)
    rows = decode_rows(TdtHead.from_weights(weights), enc, np.arange(len(enc)))
    hyps = [tokens_to_text(pieces, row) for row in rows]
    units = [len(row.token_ids) for clip, row in zip(bundle.clips, rows, strict=True) if not clip.ref]
    asr = score_bundle_transcripts(bundle.clips, hyps, units)
    health = ane_accumulator_health(weights, bundle, guard)
    stats = checkpoint_health_stats(weights)
    return StageFitness(
        backend=EvalBackend.MLX,
        ln_guard=guard,
        live_norm_wer_pct=asr["norm_wer_pct"],
        batch_norm_wer_pct=asr["norm_wer_pct"],
        quiet_norm_wer_pct=asr["quiet_norm_wer_pct"],
        punct_f1=asr["punct_f1"],
        nonspeech_tokens=asr["nonspeech_tokens"],
        filler_words=asr["filler_words"],
        mean_lag_s=None,
        sticky_inf_count=health["sticky_inf_count"],
        max_ln_sum_x2=health["max_ln_sum_x2"],
        max_folded_dw_l1=max_folded_dw_l1(weights),
        speech_clips=asr["speech_clips"],
        quiet_clips=asr["quiet_clips"],
        nonspeech_clips=asr["nonspeech_clips"],
        deletion_rate_pct=asr["deletion_rate_pct"],
        multilingual_norm_wer_pct=asr["multilingual_norm_wer_pct"],
        speech_ref_words=asr["speech_ref_words"],
        quiet_ref_words=asr["quiet_ref_words"],
        **stats,
    )


def evaluate_checkpoint_fitness(model_dir: str | Path, bundle: EvalBundle, *, ln_guard: LnGuard) -> StageFitness:
    """`evaluate_stage_fitness` of a checkpoint directory (model.safetensors + tokenizer.vocab) or .safetensors file."""
    st_path = resolve_safetensors_path(Path(model_dir))
    weights = load_safetensors_numpy(st_path)
    return evaluate_stage_fitness(weights, load_vocab(st_path.parent), bundle, ln_guard=ln_guard)


def write_bundle_wavs(bundle: EvalBundle, wav_dir: Path) -> list[Path]:
    """The bundle's clips as 16 kHz WAVs in bundle order, for a backend that reads files."""
    wav_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for i, clip in enumerate(bundle.clips):
        path = wav_dir / f"{i:03d}_{clip.subset.value}.wav"
        write_wav_f32(path, clip.audio)
        paths.append(path)
    return paths


_MIL_STMT_RE = re.compile(
    r"^\s*(?:tensor<[^>]+>|\w+)\s+(?P<var>\w+)\s*=\s*(?P<op>\w+)\((?P<args>.*)\)\[(?P<attrs>.*)\];\s*$"
)
_MIL_NAME_RE = re.compile(r'name\s*=\s*(?:tensor<string,\s*\[\]>|string)\("([^"]+)"\)')
_MIL_BLOB_RE = re.compile(
    r"(?P<key>\w+)\s*=\s*tensor<(?P<dtype>\w+),\s*\[(?P<shape>[^\]]*)\]>"
    r"\(BLOBFILE\(.*?\boffset\s*=\s*(?:tensor<uint64,\s*\[\]>|uint64)\((?P<offset>\d+)\)\)\)"
)
_MIL_SCALAR_RE = re.compile(r"\bval\s*=\s*(?:tensor<(?P<tdtype>\w+),\s*\[\]>|(?P<sdtype>\w+))\((?P<val>[^)]+)\)")
_MIL_KV_RE = re.compile(r"\b(\w+)\s*=\s*(\w+)\b")

_COREML_LINEAR_OP_MODULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("ff1_up", ("feed_forward1.linear1",)),
    ("ff1_down", ("feed_forward1.linear2",)),
    ("qkv", ("self_attn.linear_q", "self_attn.linear_k", "self_attn.linear_v")),
    ("att_out", ("self_attn.linear_out",)),
    ("pw1", ("conv.pointwise_conv1",)),
    ("pw2", ("conv.pointwise_conv2",)),
    ("ff2_up", ("feed_forward2.linear1",)),
    ("ff2_down", ("feed_forward2.linear2",)),
)
_COREML_LN_SITES: tuple[tuple[str, str], ...] = (
    ("ff1_ln", "norm_feed_forward1"),
    ("att_ln", "norm_self_att"),
    ("conv_ln", "norm_conv"),
    ("ff2_ln", "norm_feed_forward2"),
    ("out_ln", "norm_out"),
)
_COREML_ALLOWED_LINEAR_PRODUCERS = frozenset(
    {"const", "constexpr_affine_dequantize", "constexpr_blockwise_shift_scale", "constexpr_lut_to_dense"}
)


def _parse_mil_float(token: str) -> float:
    s = token.strip()
    return float.fromhex(s) if s.startswith(("0x", "+0x", "-0x")) else float(s)


def _index_milblob_v2(mm: mmap.mmap, blob_path: Path) -> dict[int, tuple[int, int, int, int]]:
    """Parses MILBlob v2 descriptors (matching mil_blob.cpp) and checks all FP16/FP32 records are finite."""
    size = len(mm)
    if size < 64:
        raise ValueError(f"{blob_path}: file smaller than 64-byte MILBlob header ({size} bytes)")
    count, version = struct.unpack_from("<II", mm, 0)
    if version != 2:
        raise ValueError(f"{blob_path}: expected MILBlob v2, got version {version}")
    if count < 1:
        raise ValueError(f"{blob_path}: empty MILBlob (count={count})")
    records: dict[int, tuple[int, int, int, int]] = {}
    off = 64
    last_end = 64
    for idx in range(count):
        if off + 64 > size:
            raise ValueError(f"{blob_path}: truncated record {idx} metadata at offset {off}")
        sentinel, dtype, payload_bytes, data_start, padding_bits = struct.unpack_from("<IIQQQ", mm, off)
        if sentinel != 0xDEADBEEF:
            raise ValueError(f"{blob_path}: bad MILBlob sentinel {sentinel:#x} at offset {off}")
        if data_start != off + 64 or payload_bytes == 0 or data_start + payload_bytes > size:
            raise ValueError(
                f"{blob_path}: invalid MILBlob extent at offset {off} "
                f"(data_start={data_start}, payload_bytes={payload_bytes}, file_size={size})"
            )
        if dtype == 1:
            if payload_bytes % 2 != 0:
                raise ValueError(f"{blob_path}: misaligned FP16 record at offset {off}")
            arr = np.frombuffer(mm, dtype="<f2", count=payload_bytes // 2, offset=data_start)
            all_finite = bool(np.all(np.isfinite(arr)))
            del arr
            if not all_finite:
                raise ValueError(f"{blob_path}: non-finite FP16 weight record at offset {off}")
        elif dtype == 2:
            if payload_bytes % 4 != 0:
                raise ValueError(f"{blob_path}: misaligned FP32 record at offset {off}")
            arr = np.frombuffer(mm, dtype="<f4", count=payload_bytes // 4, offset=data_start)
            all_finite = bool(np.all(np.isfinite(arr)))
            del arr
            if not all_finite:
                raise ValueError(f"{blob_path}: non-finite FP32 weight record at offset {off}")
        elif dtype in (8, 11):
            if padding_bits >= 8 or padding_bits % 4 != 0 or payload_bytes * 8 <= padding_bits:
                raise ValueError(f"{blob_path}: invalid 4-bit padding_bits={padding_bits} at offset {off}")
        elif dtype not in (3, 4):
            raise ValueError(f"{blob_path}: unsupported MILBlob dtype {dtype} at offset {off}")
        records[off] = (dtype, payload_bytes, data_start, padding_bits)
        last_end = data_start + payload_bytes
        off = (last_end + 63) & ~63
    aligned_end = off
    if size == last_end:
        return records
    if size == aligned_end:
        if mm[last_end:aligned_end] != b"\x00" * (aligned_end - last_end):
            raise ValueError(f"{blob_path}: non-zero trailing padding after MILBlob records")
        return records
    raise ValueError(f"{blob_path}: trailing bytes after MILBlob records ({last_end}/{aligned_end} != {size})")


def _decode_milblob_tensor(
    mm: mmap.mmap,
    records: dict[int, tuple[int, int, int, int]],
    offset: int,
    shape: tuple[int, ...],
) -> np.ndarray:
    if offset not in records:
        raise ValueError(f"MILBlob offset {offset} not found in weight.bin")
    dtype, payload_bytes, data_start, padding_bits = records[offset]
    numel = math.prod(shape) if shape else 1
    if dtype == 1:
        arr = np.frombuffer(mm, dtype="<f2", count=payload_bytes // 2, offset=data_start).astype(np.float32)
    elif dtype == 2:
        arr = np.frombuffer(mm, dtype="<f4", count=payload_bytes // 4, offset=data_start).astype(np.float32)
    elif dtype == 4:
        arr = np.array(np.frombuffer(mm, dtype=np.int8, count=payload_bytes, offset=data_start), copy=True)
    elif dtype == 3:
        arr = np.array(np.frombuffer(mm, dtype=np.uint8, count=payload_bytes, offset=data_start), copy=True)
    elif dtype in (8, 11):
        raw = np.frombuffer(mm, dtype=np.uint8, count=payload_bytes, offset=data_start)
        unpacked = np.empty(raw.size * 2, dtype=np.uint8)
        unpacked[0::2] = raw & 0x0F
        unpacked[1::2] = (raw >> 4) & 0x0F
        del raw
        n_elems = (payload_bytes * 8 - padding_bits) // 4
        arr = unpacked[:n_elems]
        if dtype == 8:
            arr = ((arr.astype(np.int8) ^ np.int8(8)) - np.int8(8)).astype(np.int8)
    else:
        raise ValueError(f"Unsupported MILBlob dtype {dtype} at offset {offset}")
    if arr.size != numel:
        raise ValueError(f"MILBlob offset {offset}: decoded {arr.size} elements, expected {numel} for shape {shape}")
    return arr.reshape(shape)


def _parse_mil_program(
    mil_path: Path,
) -> tuple[dict[str, tuple[str, str, str, str]], dict[str, tuple[str, str, str, str]]]:
    ops_by_name: dict[str, tuple[str, str, str, str]] = {}
    vars_by_name: dict[str, tuple[str, str, str, str]] = {}
    for line in mil_path.read_text(encoding="utf-8").splitlines():
        m = _MIL_STMT_RE.match(line)
        if m is None:
            continue
        var, op, args, attrs = m.group("var", "op", "args", "attrs")
        nm = _MIL_NAME_RE.search(attrs)
        op_name = nm.group(1) if nm is not None else var
        ops_by_name[op_name] = (op, var, args, attrs)
        vars_by_name[var] = (op, op_name, args, attrs)
    return ops_by_name, vars_by_name


def _mil_blob_args(text: str) -> dict[str, tuple[str, tuple[int, ...], int]]:
    out: dict[str, tuple[str, tuple[int, ...], int]] = {}
    for m in _MIL_BLOB_RE.finditer(text):
        shape_txt = m.group("shape").strip()
        shape = tuple(int(s.strip()) for s in shape_txt.split(",") if s.strip()) if shape_txt else ()
        out[m.group("key")] = (m.group("dtype"), shape, int(m.group("offset")))
    return out


def _mil_arg_vars(args: str) -> dict[str, str]:
    return dict(_MIL_KV_RE.findall(args))


def _dequantize_mil_linear(
    producer_var: str,
    vars_by_name: dict[str, tuple[str, str, str, str]],
    mm: mmap.mmap,
    records: dict[int, tuple[int, int, int, int]],
    op_name: str,
) -> tuple[str, np.ndarray]:
    if producer_var not in vars_by_name:
        raise ValueError(f"{op_name}: unknown weight producer variable {producer_var!r}")
    op_type, _, args, attrs = vars_by_name[producer_var]
    if op_type not in _COREML_ALLOWED_LINEAR_PRODUCERS:
        raise ValueError(f"{op_name}: unexpected weight producer op {op_type!r}")
    if op_type == "const":
        blobs = _mil_blob_args(attrs)
        if "val" not in blobs:
            raise ValueError(f"{op_name}: const weight producer missing BLOBFILE val")
        _, shape, off = blobs["val"]
        w = _decode_milblob_tensor(mm, records, off, shape).reshape(shape[0], -1).astype(np.float32)
    else:
        blobs = _mil_blob_args(args + ", " + attrs)
        if op_type == "constexpr_affine_dequantize":
            _, q_shape, q_off = blobs["quantized_data"]
            _, s_shape, s_off = blobs["scale"]
            _, zp_shape, zp_off = blobs["zero_point"]
            q = _decode_milblob_tensor(mm, records, q_off, q_shape).reshape(q_shape[0], -1).astype(np.float32)
            s = _decode_milblob_tensor(mm, records, s_off, s_shape).reshape(-1, 1).astype(np.float32)
            zp = _decode_milblob_tensor(mm, records, zp_off, zp_shape).reshape(-1, 1).astype(np.float32)
            w = (q - zp) * s
        elif op_type == "constexpr_blockwise_shift_scale":
            _, d_shape, d_off = blobs["data"]
            _, s_shape, s_off = blobs["scale"]
            q = _decode_milblob_tensor(mm, records, d_off, d_shape).astype(np.float32)
            s = _decode_milblob_tensor(mm, records, s_off, s_shape).astype(np.float32)
            if "offset" in blobs:
                _, o_shape, o_off = blobs["offset"]
                zp = _decode_milblob_tensor(mm, records, o_off, o_shape).astype(np.float32)
                w = (q - zp) * s
            else:
                w = q * s
            w = w.reshape(d_shape[0], -1).astype(np.float32)
        else:  # constexpr_lut_to_dense
            _, i_shape, i_off = blobs["indices"]
            _, l_shape, l_off = blobs["lut"]
            idx = _decode_milblob_tensor(mm, records, i_off, i_shape)
            lut = _decode_milblob_tensor(mm, records, l_off, l_shape).astype(np.float32)
            n_groups = l_shape[0]
            lut_2d = lut.reshape(n_groups, 16)
            idx_2d = idx.reshape(n_groups, -1)
            w = np.take_along_axis(lut_2d, idx_2d, axis=1).reshape(i_shape[0], -1).astype(np.float32)
    if not np.all(np.isfinite(w)):
        raise ValueError(f"{op_name}: dequantized weight matrix contains non-finite values")
    return op_type, w


def _audit_single_mlmodelc(
    enc_dir: Path,
    cpu_head_weights: Weights,
    *,
    reconstruct_weights: bool = True,
) -> tuple[dict[str, Any], Weights]:
    """Audits one compiled `.mlmodelc` directory and returns `(audit_meta, reconstructed_fp32_weights)`."""
    mil_path = enc_dir / "model.mil"
    blob_path = enc_dir / "weights" / "weight.bin"
    if not mil_path.is_file():
        raise FileNotFoundError(f"Missing {mil_path}")
    if not blob_path.is_file():
        raise FileNotFoundError(f"Missing {blob_path}")

    ops_by_name, vars_by_name = _parse_mil_program(mil_path)
    weights: Weights = {k: np.array(v, copy=True) for k, v in cpu_head_weights.items()} if reconstruct_weights else {}
    compression_counts: dict[str, int] = {}
    dw_prescale_layers: list[int] = []
    max_folded_dw = 0.0
    guarded_layers: list[bool] = []
    pos_planar_pinv: np.ndarray | None = None

    with blob_path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        records = _index_milblob_v2(mm, blob_path)

        def read_const_blob(var_name: str, what: str) -> np.ndarray:
            if var_name not in vars_by_name:
                raise ValueError(f"{enc_dir.name}: {what} references unknown var {var_name!r}")
            op_t, _, _, attrs = vars_by_name[var_name]
            if op_t != "const":
                raise ValueError(f"{enc_dir.name}: {what} expected const producer, got {op_t!r}")
            blobs = _mil_blob_args(attrs)
            if "val" not in blobs:
                raise ValueError(f"{enc_dir.name}: {what} const missing BLOBFILE val")
            _, shape, off = blobs["val"]
            return _decode_milblob_tensor(mm, records, off, shape)

        for i in range(LAYERS):
            p = encoder_layer_prefix(i)
            layer_guards: list[bool] = []
            for site, ln_key in _COREML_LN_SITES:
                ln_name = f"l{i}_{site}"
                if ln_name not in ops_by_name or ops_by_name[ln_name][0] != "layer_norm":
                    raise ValueError(f"{enc_dir.name}: missing layer_norm op {ln_name}")
                ln_args = _mil_arg_vars(ops_by_name[ln_name][2])
                eps_var = ln_args.get("epsilon")
                if eps_var not in vars_by_name:
                    raise ValueError(f"{enc_dir.name}: {ln_name} missing epsilon const")
                eps_m = _MIL_SCALAR_RE.search(vars_by_name[eps_var][3])
                if eps_m is None:
                    raise ValueError(f"{enc_dir.name}: {ln_name} epsilon has unparseable const")
                eps_val = _parse_mil_float(eps_m.group("val"))
                if abs(eps_val - LN_EPS_FP16) > 1e-7:
                    raise ValueError(f"{enc_dir.name}: {ln_name} epsilon={eps_val:g}, expected {LN_EPS_FP16:g}")
                pdiv_name = f"{ln_name}_pdiv"
                has_pdiv = pdiv_name in ops_by_name and ops_by_name[pdiv_name][0] == "real_div"
                if has_pdiv and ln_args.get("x") != ops_by_name[pdiv_name][1]:
                    raise ValueError(f"{enc_dir.name}: {ln_name} does not consume {pdiv_name}")
                layer_guards.append(has_pdiv)
                gamma = read_const_blob(ln_args["gamma"], f"{ln_name}.gamma").reshape(D_MODEL)
                beta = read_const_blob(ln_args["beta"], f"{ln_name}.beta").reshape(D_MODEL)
                if reconstruct_weights:
                    weights[f"{p}{ln_key}.weight"] = gamma
                    weights[f"{p}{ln_key}.bias"] = beta

            if len(set(layer_guards)) != 1:
                raise ValueError(f"{enc_dir.name}: layer {i} has inconsistent LayerNorm peak guards {layer_guards}")
            guarded_layers.append(layer_guards[0])

            for suffix, modules in _COREML_LINEAR_OP_MODULES:
                op_name = f"l{i}_{suffix}"
                if op_name not in ops_by_name or ops_by_name[op_name][0] != "conv":
                    raise ValueError(f"{enc_dir.name}: missing linear conv op {op_name}")
                w_var = _mil_arg_vars(ops_by_name[op_name][2])["weight"]
                prod_op, w_mat = _dequantize_mil_linear(w_var, vars_by_name, mm, records, op_name)
                compression_counts[prod_op] = compression_counts.get(prod_op, 0) + 1
                if not reconstruct_weights:
                    continue
                if suffix in ("ff1_down", "ff2_down"):
                    w_mat = w_mat * np.float32(1.0 / LINEAR2_PRE_SCALE)
                if len(modules) == 1:
                    mod = modules[0]
                    if mod.startswith("conv.pointwise_conv"):
                        weights[f"{p}{mod}.weight"] = w_mat.reshape(w_mat.shape[0], 1, D_MODEL).astype(np.float32)
                    else:
                        weights[f"{p}{mod}.weight"] = w_mat
                else:
                    row_sz = w_mat.shape[0] // len(modules)
                    for idx_m, mod in enumerate(modules):
                        weights[f"{p}{mod}.weight"] = w_mat[idx_m * row_sz : (idx_m + 1) * row_sz]

            dw_name = f"l{i}_dw"
            if dw_name not in ops_by_name or ops_by_name[dw_name][0] != "conv":
                raise ValueError(f"{enc_dir.name}: missing depthwise conv op {dw_name}")
            dw_args = _mil_arg_vars(ops_by_name[dw_name][2])
            dw_w = read_const_blob(dw_args["weight"], f"{dw_name}.weight").reshape(D_MODEL, KERNEL)
            dw_b = (
                read_const_blob(dw_args["bias"], f"{dw_name}.bias").reshape(D_MODEL)
                if "bias" in dw_args
                else np.zeros((D_MODEL,), dtype=np.float32)
            )
            emitted_l1 = float(np.max(np.sum(np.abs(dw_w.astype(np.float64)), axis=1), initial=0.0))
            if emitted_l1 > DW_CONV_L1_PRESCALE_THRESHOLD:
                raise ValueError(
                    f"{enc_dir.name}: {dw_name} emitted L1 {emitted_l1:.2f} exceeds {DW_CONV_L1_PRESCALE_THRESHOLD}"
                )
            sc_name = f"{dw_name}_sc"
            if sc_name in ops_by_name:
                if ops_by_name[sc_name][0] != "mul":
                    raise ValueError(f"{enc_dir.name}: {sc_name} expected mul op, got {ops_by_name[sc_name][0]!r}")
                sc_args = _mil_arg_vars(ops_by_name[sc_name][2])
                dw_var = ops_by_name[dw_name][1]
                sc_var = sc_args["y"] if sc_args.get("x") == dw_var else sc_args["x"]
                sc_vec = read_const_blob(sc_var, f"{sc_name}.scale").reshape(D_MODEL)
                if not np.all(np.isfinite(sc_vec)) or np.any(sc_vec == 0.0):
                    raise ValueError(f"{enc_dir.name}: {sc_name} has invalid scale entries")
                dw_prescale_layers.append(i)
                dw_w_folded = (dw_w * sc_vec[:, None]).astype(np.float32)
                dw_b_folded = (dw_b * sc_vec).astype(np.float32)
            else:
                dw_w_folded = dw_w.astype(np.float32)
                dw_b_folded = dw_b.astype(np.float32)

            folded_l1 = float(np.max(np.sum(np.abs(dw_w_folded.astype(np.float64)), axis=1), initial=0.0))
            max_folded_dw = max(max_folded_dw, folded_l1)
            if reconstruct_weights:
                weights[f"{p}conv.depthwise_conv.weight"] = dw_w_folded.reshape(D_MODEL, KERNEL, 1)
                weights[f"{p}conv.batch_norm.weight"] = np.ones((D_MODEL,), dtype=np.float32)
                weights[f"{p}conv.batch_norm.bias"] = dw_b_folded
                weights[f"{p}conv.batch_norm.running_mean"] = np.zeros((D_MODEL,), dtype=np.float32)
                weights[f"{p}conv.batch_norm.running_var"] = np.full((D_MODEL,), 1.0 - NORM_EPS, dtype=np.float32)

            qu_args = _mil_arg_vars(ops_by_name[f"l{i}_qu"][2])
            qv_args = _mil_arg_vars(ops_by_name[f"l{i}_qv"][2])
            q_var = ops_by_name[f"l{i}_q"][1]
            bu_var = qu_args["y"] if qu_args.get("x") == q_var else qu_args["x"]
            bv_var = qv_args["y"] if qv_args.get("x") == q_var else qv_args["x"]
            pos_u = read_const_blob(bu_var, f"l{i}_qu").reshape(HEADS, HEAD_DIM)
            pos_v = read_const_blob(bv_var, f"l{i}_qv").reshape(HEADS, HEAD_DIM)

            pos_n_name = f"l{i}_pos_n"
            if pos_n_name in ops_by_name:
                pos_var = _mil_arg_vars(ops_by_name[pos_n_name][2])["x"]
            else:
                bd_mm_args = _mil_arg_vars(ops_by_name[f"l{i}_bd_mm"][2])
                pos_var = bd_mm_args["y"]
            pos_proj = read_const_blob(pos_var, f"l{i}_pos_proj").reshape(D_MODEL, -1)
            if reconstruct_weights:
                weights[f"{p}self_attn.pos_bias_u"] = pos_u
                weights[f"{p}self_attn.pos_bias_v"] = pos_v
                if pos_planar_pinv is None:
                    t_pos = (pos_proj.shape[1] + 1) // 2
                    pos_planar = np.array(relative_positions_mlx(t_pos)[0], dtype=np.float64).T
                    pos_planar_pinv = np.linalg.pinv(pos_planar, rcond=1e-3)
                weights[f"{p}self_attn.linear_pos.weight"] = (
                    pos_proj.astype(np.float64) @ pos_planar_pinv
                ).astype(np.float32)

        if "enc" not in ops_by_name or ops_by_name["enc"][0] != "conv":
            raise ValueError(f"{enc_dir.name}: missing enc conv op")
        enc_args = _mil_arg_vars(ops_by_name["enc"][2])
        enc_prod, enc_w = _dequantize_mil_linear(enc_args["weight"], vars_by_name, mm, records, "enc")
        compression_counts[enc_prod] = compression_counts.get(enc_prod, 0) + 1
        if reconstruct_weights:
            weights["joint.enc.weight"] = enc_w
            if "bias" in enc_args:
                weights["joint.enc.bias"] = read_const_blob(enc_args["bias"], "enc.bias").reshape(-1)
            elif "joint.enc.bias" not in weights:
                raise ValueError(f"{enc_dir.name}: missing enc.bias")
        elif "bias" in enc_args:
            _ = read_const_blob(enc_args["bias"], "enc.bias").reshape(-1)
        elif "joint.enc.bias" not in cpu_head_weights:
            raise ValueError(f"{enc_dir.name}: missing enc.bias")

    if all(guarded_layers):
        ln_guard = LnGuard.ALL
    elif guarded_layers[0] and not any(guarded_layers[1:]):
        ln_guard = LnGuard.L0_ONLY
    elif not any(guarded_layers):
        ln_guard = LnGuard.NONE
    else:
        raise ValueError(f"{enc_dir.name}: unsupported LayerNorm guard pattern {guarded_layers}")

    meta = {
        "encoder_path": str(enc_dir),
        "ln_guard": ln_guard,
        "compression_op_counts": compression_counts,
        "dw_prescale_layers": dw_prescale_layers,
        "blob_records": len(records),
        "max_folded_dw_l1": max_folded_dw,
    }
    return meta, weights


def audit_exported_coreml_bundle(
    bundle_dir: Path,
    *,
    eval_bundle: EvalBundle | None = None,
) -> dict[str, Any]:
    """Audits a compiled CoreML bundle (`encoder.mlmodelc` or `encoder_t{32,112}.mlmodelc` + `cpu_head.safetensors`).

    Parses `model.mil` and MILBlob v2 records in `weights/weight.bin` (matching `mil_blob.cpp`), verifies all
    weights are finite, inspects compression ops, LayerNorm peak guards + `epsilon=0x1p-14`, and depthwise
    prescales, then runs weight-health and M2 accumulator checks on the dequantized bundle weights.
    """
    bundle_path = Path(bundle_dir)
    cpu_head_path = bundle_path / "cpu_head.safetensors"
    if not cpu_head_path.is_file():
        raise FileNotFoundError(f"Missing {cpu_head_path}")
    cpu_head_weights: Weights = {}
    with safe_open(str(cpu_head_path), framework="numpy") as f:
        for k in f.keys():
            arr = np.asarray(f.get_tensor(k))
            if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
                raise ValueError(f"{cpu_head_path}: non-finite tensor {k}")
            cpu_head_weights[k] = arr.astype(np.float32, copy=False)

    shared_enc = bundle_path / "encoder.mlmodelc"
    t112_enc = bundle_path / "encoder_t112.mlmodelc"
    t32_enc = bundle_path / "encoder_t32.mlmodelc"
    if shared_enc.is_dir():
        encoders = [shared_enc]
    elif t112_enc.is_dir():
        encoders = [t112_enc]
        if t32_enc.is_dir():
            encoders.append(t32_enc)
    else:
        raise FileNotFoundError(f"{bundle_path}: missing encoder.mlmodelc or encoder_t112.mlmodelc")

    primary_meta, dequant_weights = _audit_single_mlmodelc(encoders[0], cpu_head_weights)
    for extra_enc in encoders[1:]:
        extra_meta, _ = _audit_single_mlmodelc(extra_enc, cpu_head_weights, reconstruct_weights=False)
        if extra_meta["ln_guard"] is not primary_meta["ln_guard"]:
            raise ValueError(
                f"{extra_enc.name}: ln_guard {extra_meta['ln_guard'].value} != "
                f"{encoders[0].name} {primary_meta['ln_guard'].value}"
            )
        if extra_meta["compression_op_counts"] != primary_meta["compression_op_counts"]:
            raise ValueError(
                f"{extra_enc.name}: compression op mismatch against {encoders[0].name}"
            )

    ln_guard = primary_meta["ln_guard"]
    stats = checkpoint_health_stats(dequant_weights)
    if eval_bundle is not None:
        health = ane_accumulator_health(dequant_weights, eval_bundle, ln_guard)
    else:
        stress = [{"id": f"stress_{i}", "category": "stress", "audio": np.asarray(c["audio"], dtype=np.float32)}
                  for i, c in enumerate(build_stress_audio_clips(None))]
        audit = audit_ane_weights(dequant_weights, stress, ln_guard=ln_guard)
        layers = audit["per_layer_max"]
        sticky = _audit_sticky_inf_count(audit)
        emitted = [p["peak_norm_025_ln_max_sum_x2"] if p["ln_guarded"] else p["raw_ln_max_sum_x2"] for p in layers]
        health = {"sticky_inf_count": sticky, "max_ln_sum_x2": float(max(emitted))}

    return {
        "bundle_dir": str(bundle_path),
        **primary_meta,
        **health,
        **stats,
    }


def _live_ece(clips: Sequence[EvalClip], rows: Sequence[dict[str, Any]]) -> float | None:
    """Expected calibration error of the word confidences of the live rows; None when eval-stream reports none.

    Pooled over every word with a confidence, on speech and non-speech clips alike (a hallucinated word is a
    wrong word). Rows must all carry ``word_confs`` or none: a partial report is a broken run, not a measurement.
    """
    reported = [row.get("word_confs") is not None for row in rows]
    if not any(reported):
        return None
    if not all(reported):
        raise RuntimeError(f"{sum(reported)} of {len(rows)} live rows carry word_confs: expected all or none")
    pooled = [[0, 0.0, 0] for _ in range(asr_metrics.CALIBRATION_BINS)]
    for clip, row in zip(clips, rows, strict=True):
        correct = asr_metrics.word_correctness(clip.ref, row["text"])
        if len(row["word_confs"]) != len(correct):
            raise RuntimeError(f"{clip.clip_id}: {len(row['word_confs'])} word_confs for {len(correct)} words")
        scored = [(conf, ok) for conf, ok in zip(row["word_confs"], correct, strict=True) if ok is not None]
        bins = asr_metrics.calibration_bins([conf for conf, _ in scored], [bool(ok) for _, ok in scored])
        for cell, add in zip(pooled, bins, strict=True):
            for k in range(3):
                cell[k] += add[k]
    return asr_metrics.expected_calibration_error(pooled)


def evaluate_exported_fitness(
    eval_stream_bin: str | Path,
    model_dir: str | Path,
    precision: str,
    bundle: EvalBundle,
    wav_dir: Path,
) -> StageFitness:
    """On-device fitness of an exported bundle: one `eval-stream --mode both` run plus bundle audit.

    Batch and live WER come from their own passes; quiet WER, non-speech words, filler words, the deletion rate,
    the mean and 90th-percentile commit lag, the confidence calibration error and the bucket padding from the
    live pass (what the user dictates with), punctuation F1 from the batch pass. Accumulator and
    weight statistics come from `audit_exported_coreml_bundle` on the exported bundle on disk.
    """
    wavs = write_bundle_wavs(bundle, wav_dir)
    cmd = [str(eval_stream_bin), "--backend", "parakeet-coreml", "--precision", precision, "--model", str(model_dir)]
    cmd += ["--mode", asr_metrics.mode_argument(asr_metrics.MODES), *(str(w) for w in wavs)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed ({proc.returncode}): {proc.stderr.strip()[-2000:]}")
    parsed = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    by_mode = asr_metrics.split_rows_by_mode(parsed, asr_metrics.MODES)
    items = [{"wav": str(w), "ref": c.ref, "category": c.subset.value} for w, c in zip(wavs, bundle.clips, strict=True)]
    scored: dict[str, dict[str, Any]] = {}
    for mode in asr_metrics.MODES:
        asr_metrics.pair_rows(items, by_mode[mode])
        hyps = [row["text"] for row in by_mode[mode]]
        units = [len(asr_metrics.normalize_words(h)) for c, h in zip(bundle.clips, hyps, strict=True) if not c.ref]
        scored[mode] = score_bundle_transcripts(bundle.clips, hyps, units)
    batch, live = scored["batch"], scored["live"]
    lags = [float(lag) for row in by_mode["live"] for lag in (row.get("word_lags_ms") or []) if lag is not None]
    root = Path(model_dir)
    sub = root / f"coreml_{precision}"
    bundle_dir = sub if sub.is_dir() else root
    audit = audit_exported_coreml_bundle(bundle_dir, eval_bundle=bundle)
    return StageFitness(
        backend=EvalBackend.EVAL_STREAM,
        ln_guard=audit["ln_guard"],
        live_norm_wer_pct=live["norm_wer_pct"],
        batch_norm_wer_pct=batch["norm_wer_pct"],
        quiet_norm_wer_pct=live["quiet_norm_wer_pct"],
        punct_f1=batch["punct_f1"],
        nonspeech_tokens=live["nonspeech_tokens"],
        filler_words=live["filler_words"],
        mean_lag_s=sum(lags) / len(lags) / 1000.0 if lags else None,
        p90_lag_s=asr_metrics.nearest_rank(lags, 90) / 1000.0 if lags else None,
        deletion_rate_pct=live["deletion_rate_pct"],
        multilingual_norm_wer_pct=live["multilingual_norm_wer_pct"],
        ece=_live_ece(bundle.clips, by_mode["live"]),
        padding_waste_pct=asr_metrics.padding_waste(by_mode["live"]).get("padding_waste_pct"),
        speech_ref_words=live["speech_ref_words"],
        quiet_ref_words=live["quiet_ref_words"],
        sticky_inf_count=audit["sticky_inf_count"],
        max_ln_sum_x2=audit["max_ln_sum_x2"],
        max_folded_dw_l1=audit["max_folded_dw_l1"],
        q8_outlier_matrices=audit["q8_outlier_matrices"],
        median_abs_mean=audit["median_abs_mean"],
        median_kurtosis=audit["median_kurtosis"],
        median_gini=audit["median_gini"],
        tok_weight_mean=audit["tok_weight_mean"],
        blank_bias=audit["blank_bias"],
        speech_clips=live["speech_clips"],
        quiet_clips=live["quiet_clips"],
        nonspeech_clips=live["nonspeech_clips"],
    )


# --- source inspection ----------------------------------------------------------------------------------------


class DirtySourceError(ValueError):
    """The source checkpoint was already modified or derived by an earlier transform/pipeline pass."""


@dataclass(frozen=True)
class SourceInspection:
    checkpoint: Path
    sha256: str
    dirty_reasons: tuple[str, ...]
    recommended: Path | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "checkpoint": str(self.checkpoint),
            "sha256": self.sha256,
            "dirty_reasons": list(self.dirty_reasons),
            "recommended": str(self.recommended) if self.recommended is not None else None,
        }


def inspect_source(
    src: str | Path, weights: Weights, *, expected_blank_bias: float | None = STOCK_BLANK_BIAS
) -> SourceInspection:
    """Looks for evidence that `src` was already modified: a baseline must be the model as published.

    Three independent signs: a `patch_manifest.json` next to the checkpoint that names its SHA-256 as an output
    of `ane-weights fix`; a <blank> bias other than `expected_blank_bias` (None skips the check; a head
    refinement or a softmax centering moves it); and a pre_encode.out whose column means are zero to rounding,
    the trace of `center_residual_nullspace`. Gauging or calibrating such a checkpoint again compounds the
    earlier edits, and its "baseline" fitness would hide what they cost.
    """
    checkpoint = resolve_safetensors_path(Path(src))
    digest = sha256_file(checkpoint)
    reasons: list[str] = []
    meta = read_safetensors_metadata(checkpoint)
    if meta.get(DERIVED_META_KEY) == "1":
        stage_label = meta.get(STAGE_META_KEY, "unknown")
        reasons.append(f"safetensors metadata marks it as an ane_weights derived checkpoint (stage={stage_label})")
    manifest_path = checkpoint.parent / "patch_manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("output_sha256") == digest:
            steps = ", ".join(step["name"] for step in manifest.get("steps", []))
            reasons.append(f"{manifest_path.name} records it as the output of: {steps or 'no steps'}")
    for report_rel in (checkpoint.parent / PIPELINE_REPORT, checkpoint.parent.parent / PIPELINE_REPORT):
        if report_rel.is_file():
            rep = json.loads(report_rel.read_text(encoding="utf-8"))
            final_cp = rep.get("final_checkpoint")
            if final_cp and Path(final_cp).resolve() == checkpoint.parent.resolve():
                reasons.append(f"{report_rel.name} records it as a pipeline output")
                break
    bias = weights.get("joint.joint_net.2.bias")
    if expected_blank_bias is not None and bias is not None and bias.ndim == 1 and bias.shape[0] > BLANK_ID:
        blank = float(bias[BLANK_ID])
        if abs(blank - expected_blank_bias) > _BLANK_BIAS_TOL:
            reasons.append(
                f"<blank> bias is {blank:+.4f}, stock is {expected_blank_bias:+.4f} "
                f"(moved by {blank - expected_blank_bias:+.4f} logits)"
            )
    pre_out = weights.get("encoder.pre_encode.out.weight")
    if pre_out is not None and pre_out.ndim == 2:
        w64 = pre_out.astype(np.float64)
        spread = float(np.std(w64))
        if spread > 0.0 and float(np.max(np.abs(np.mean(w64, axis=0)))) <= 1e-4 * spread:
            reasons.append("the residual-stream nullspace is already centered (a canonicalized checkpoint)")
    stock = checkpoint.parent / STOCK_SAFETENSORS_NAME
    recommended = stock if stock.is_file() and stock.resolve() != checkpoint.resolve() else None
    return SourceInspection(checkpoint, digest, tuple(reasons), recommended)


def require_stock_source(
    src: str | Path,
    weights: Weights,
    *,
    expected_blank_bias: float | None = STOCK_BLANK_BIAS,
) -> SourceInspection:
    """Verifies `src` is an unmodified stock checkpoint; raises DirtySourceError unconditionally if not."""
    inspection = inspect_source(src, weights, expected_blank_bias=expected_blank_bias)
    if inspection.dirty_reasons:
        hint = f"; pass {inspection.recommended} instead" if inspection.recommended is not None else ""
        raise DirtySourceError(
            f"{inspection.checkpoint} is not a stock checkpoint ({'; '.join(inspection.dirty_reasons)}){hint} — "
            "always run the full `ane-weights pipeline` from the immutable stock checkpoint"
        )
    return inspection


# --- configuration and operations -----------------------------------------------------------------------------


@dataclass(frozen=True)
class PipelineConfig:
    src: Path
    out: Path
    corpus_dir: Path | None = None
    cache_dir: Path | None = None
    distill_precision: str = "q4"
    epochs: int = 4
    lr: float = 2e-5
    batch_size: int = 4
    num_clips: int | None = None
    optimizer: str = "muon"
    teacher_cache: Path | None = None
    lut_dir: Path | None = None
    seed: int = 20261205
    min_alpha_l0: float = 0.05
    skip_distill: bool = False
    export_coreml: bool = False
    eval_stream_bin: Path | None = None
    expected_blank_bias: float | None = STOCK_BLANK_BIAS
    max_abs_blank: float = DEFAULT_MAX_ABS_BLANK
    max_human: int = 12
    max_tts: int = 24
    max_quiet: int = 8
    max_nonspeech: int = 16
    audit_speech_clips: int = 2
    max_multilingual_per_lang: int = 4
    cma_clips: int = 24
    cma_max_evals: int = 600

    def __post_init__(self) -> None:
        if self.distill_precision not in EXPORT_PRECISIONS:
            raise ValueError(f"distill_precision must be one of {EXPORT_PRECISIONS}, got {self.distill_precision!r}")
        if self.optimizer not in ("adamw", "muon"):
            raise ValueError(f"optimizer must be 'adamw' or 'muon', got {self.optimizer!r}")
        if not (math.isfinite(self.min_alpha_l0) and 0.0 < self.min_alpha_l0 <= 1.0):
            raise ValueError(f"min_alpha_l0 must be in (0, 1], got {self.min_alpha_l0}")
        if not (math.isfinite(self.max_abs_blank) and 0.0 < self.max_abs_blank <= DEFAULT_MAX_ABS_BLANK):
            raise ValueError(f"max_abs_blank must be in (0, {DEFAULT_MAX_ABS_BLANK}], got {self.max_abs_blank}")
        if not self.skip_distill and self.corpus_dir is None:
            raise ValueError("corpus_dir is required unless skip_distill is set")
        if self.eval_stream_bin is not None and not self.export_coreml:
            raise ValueError("eval_stream_bin evaluates exported bundles: it needs export_coreml")
        for cap_name in (
            "max_human",
            "max_tts",
            "max_quiet",
            "max_nonspeech",
            "audit_speech_clips",
            "max_multilingual_per_lang",
            "cma_clips",
            "cma_max_evals",
        ):
            if getattr(self, cap_name) < 0:
                raise ValueError(f"{cap_name} must be >= 0, got {getattr(self, cap_name)}")
        out = Path(self.out).resolve()
        src = Path(self.src).resolve()
        if out == src or out == src.parent or out in src.parents:
            raise ValueError("out must not be, or contain, the source checkpoint")
        live = default_model_dir().parent.resolve()
        if out == live or live in out.parents:
            raise ValueError(f"Refusing to write pipeline output inside {live}")

    def to_dict(self) -> dict[str, Any]:
        return {k: str(v) if isinstance(v, Path) else v for k, v in dataclasses.asdict(self).items()}


@dataclass(frozen=True)
class PipelineOps:
    """The operations of the pipeline that need a model runtime, a subprocess or the corpus caches.

    `run_finetune_pipeline` owns the order, the gates and the accepted state; these functions do the measuring
    and the heavy transforms. `real_pipeline_ops` builds the production set.
    """

    # (weights, LayerNorm policy) -> fitness. Raises FloatingPointError when the checkpoint's output is not finite.
    evaluate: Callable[[Weights, LnGuard], StageFitness]
    # (weights, LayerNorm policy or None for the FP32 reference) -> per-layer (max sum(x^2), min variance).
    measure_ln: Callable[[Weights, LnGuard | None], tuple[Sequence[float], Sequence[float]]]
    # (source dir, output dir, layer-0 alpha floor, LayerNorm policy) -> report with "alphas".
    distill: Callable[[Path, Path, float, LnGuard], dict[str, Any]]
    # (weights, LayerNorm policy) -> (weights, report of suppress_breath_subspace).
    suppress_breath: Callable[[Weights, LnGuard], tuple[Weights, TransformStepReport]]
    # (weights, LayerNorm policy) -> (weights, report with "committed").
    refine_head: Callable[[Weights, LnGuard], tuple[Weights, dict[str, Any]]]
    # (checkpoint dir, precision, LayerNorm policy) -> plan_report.json of the compiled bundle.
    export: Callable[[Path, str, LnGuard], dict[str, Any]]
    # (checkpoint dir, precision) -> on-device fitness, None without eval-stream.
    evaluate_exported: Callable[[Path, str], StageFitness | None]


def export_guard_flags(ln_guard: LnGuard) -> list[str]:
    """The `parakeet_coreml.py` LayerNorm flags of a guard policy."""
    match LnGuard(ln_guard):
        case LnGuard.ALL:
            return []
        case LnGuard.L0_ONLY:
            return ["--guard-l0-only"]
        case LnGuard.NONE:
            return ["--unguarded-ln"]


def check_plan_report(plan: dict[str, Any]) -> list[str]:
    """Problems of an exported bundle's plan_report.json: every op of every encoder must be planned on the ANE."""
    encoders = {name: stats for name, stats in plan.items() if isinstance(stats, dict) and "total_ops" in stats}
    if not encoders:
        return ["plan_report.json lists no compiled encoder"]
    return [
        f"{name}: {stats['cpu_ops']} CPU and {stats['gpu_ops']} GPU ops of {stats['total_ops']}"
        for name, stats in sorted(encoders.items())
        if stats["cpu_ops"] != 0 or stats["gpu_ops"] != 0
    ]


def _repo_export_script() -> Path:
    return Path(__file__).resolve().parents[2] / "export" / "parakeet_coreml.py"


def export_interpreter(script: Path) -> list[str]:
    """How to start `parakeet_coreml.py`: it is a uv script that declares its own Python and coremltools.

    With uv on PATH that declaration is honoured (the documented invocation); without it the script runs in the
    current interpreter, which then has to provide coremltools itself.
    """
    uv = shutil.which("uv")
    if uv is None:
        return [sys.executable, str(script)]
    return [uv, "run", "--python", "3.12", "--script", str(script)]


def real_pipeline_ops(config: PipelineConfig) -> PipelineOps:
    """Production operations: MLX evaluation on the cached bundle, the real distillation, calibration and export."""
    from ane_weights.distill_ane import distill_parakeet_ane_q4
    from ane_weights.raw_weights import DEFAULT_CONTROL_PIECES, resolve_piece_ids

    src_dir = resolve_safetensors_path(Path(config.src)).parent
    pieces = load_vocab(src_dir)
    cache_root = Path(config.cache_dir) if config.cache_dir is not None else default_cache_dir()
    bundle = build_eval_bundle(
        cache_root,
        max_human=config.max_human,
        max_tts=config.max_tts,
        max_quiet=config.max_quiet,
        max_nonspeech=config.max_nonspeech,
        audit_speech_clips=config.audit_speech_clips,
        max_multilingual_per_lang=config.max_multilingual_per_lang,
    )
    gauge_clips = build_gauge_clips(cache_root, bundle.stress)

    def evaluate(weights: Weights, guard: LnGuard) -> StageFitness:
        return evaluate_stage_fitness(weights, pieces, bundle, ln_guard=guard)

    def measure_ln(weights: Weights, ane_ln: LnGuard | None) -> tuple[Sequence[float], Sequence[float]]:
        return measure_residual_ln_stats(weights, gauge_clips, ane_ln=ane_ln)

    def distill(src: Path, out: Path, min_alpha_l0: float, guard: LnGuard) -> dict[str, Any]:
        assert config.corpus_dir is not None  # PipelineConfig: required unless skip_distill
        return distill_parakeet_ane_q4(
            src,
            out,
            corpus_dir=Path(config.corpus_dir),
            num_clips=config.num_clips,
            epochs=config.epochs,
            batch_size=config.batch_size,
            lr=config.lr,
            lut_dir=config.lut_dir,
            teacher_cache_dir=config.teacher_cache,
            seed=config.seed,
            precision=config.distill_precision,
            min_alpha_l0=min_alpha_l0,
            ln_guard=guard,
            optimizer_name=config.optimizer,
            post_canonicalize=False,
            _internal_pipeline_stage=True,
        )

    def suppress_breath(weights: Weights, guard: LnGuard) -> tuple[Weights, TransformStepReport]:
        speech_wavs = cached_speech_wavs(cache_root)
        noise, speech = _collect_h23_activations(weights, pieces, speech_wavs or None, ane_ln=guard)
        return suppress_breath_subspace(weights, noise, speech)

    def refine(weights: Weights, guard: LnGuard) -> tuple[Weights, dict[str, Any]]:
        manifest = cache_root / "neural_tts_train" / "manifest.json"
        if not manifest.is_file():
            raise FileNotFoundError(f"head calibration needs the labelled clips of {manifest}")
        nonspeech = default_nonspeech_clips()
        wide = cache_root / "calib_nonspeech_wide" / "manifest.json"
        if wide.is_file():  # even-numbered clips: the evaluation bundle holds out the odd-numbered ones
            nonspeech += [c["audio"] for c in load_manifest_clips(wide, count=8, step=12)]
        fit = build_calibration_set(
            weights, load_manifest_clips(manifest, start=0, count=config.cma_clips, step=2), nonspeech, ane_ln=guard
        )
        val = build_calibration_set(
            weights, load_manifest_clips(manifest, start=1, count=config.cma_clips, step=2), nonspeech, ane_ln=guard
        )
        token_ids = tuple(resolve_piece_ids(pieces, DEFAULT_CONTROL_PIECES).values())[: MAX_HEAD_DIM - 8]
        space = HeadParamSpace(token_ids=token_ids, max_abs_blank=config.max_abs_blank)
        outcome = refine_head(
            space, TdtHead.from_weights(weights), pieces, fit, val, max_evals=config.cma_max_evals, seed=config.seed
        )
        return space.apply(weights, outcome.x), outcome.to_dict(space, pieces)

    def export(model_dir: Path, precision: str, guard: LnGuard) -> dict[str, Any]:
        script = _repo_export_script()
        if not script.is_file():
            raise FileNotFoundError(f"CoreML export needs {script} (a source checkout)")
        out_dir = model_dir / f"coreml_{precision}"
        cmd = [
            *export_interpreter(script),
            "--model",
            str(model_dir),
            "--out",
            str(out_dir),
            "--allow-pipeline-stage",
        ]
        cmd += ["--precision", precision, "--fast-ane", "--gptq", *export_guard_flags(guard)]
        if precision == "q4":
            cmd += ["--q4-policy", "hybrid"]
        if config.corpus_dir is not None:
            cmd += ["--calib-dir", str(config.corpus_dir)]
        if (cache_root / "neural_tts_train" / "manifest.json").is_file():
            cmd += ["--calibrate-head", "--cache-dir", str(cache_root)]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"parakeet_coreml.py --precision {precision} failed: {proc.stderr.strip()[-2000:]}")
        return json.loads((out_dir / "plan_report.json").read_text(encoding="utf-8"))

    def evaluate_exported(model_dir: Path, precision: str) -> StageFitness | None:
        if config.eval_stream_bin is None:
            return None
        return evaluate_exported_fitness(
            config.eval_stream_bin, model_dir, precision, bundle, Path(config.out) / "eval_wavs"
        )

    return PipelineOps(
        evaluate=evaluate,
        measure_ln=measure_ln,
        distill=distill,
        suppress_breath=suppress_breath,
        refine_head=refine,
        export=export,
        evaluate_exported=evaluate_exported,
    )


# --- the stage machine ----------------------------------------------------------------------------------------


# What a step may raise and the run survives: the step is recorded as FAILED and the accepted checkpoint stays.
# FloatingPointError is an ArithmeticError, FileNotFoundError an OSError; programming errors propagate.
_STEP_ERRORS = (RuntimeError, OSError, ValueError, ArithmeticError)


@dataclass(frozen=True)
class _Accepted:
    """The accepted checkpoint: the only state the stage machine carries from step to step."""

    weights: Weights
    fitness: StageFitness
    ln_guard: LnGuard
    alpha_l0: float  # product of every layer-0 residual scale applied since the source


def relative_l0_floor(absolute_floor: float, alpha_l0_so_far: float) -> float:
    """Layer-0 clamp for the next residual gauge so that the product of all layer-0 scales stays >= the floor.

    `residual_stream_alphas` clamps one call's alpha_0 from below. Layer 0 is the layer the clamp exists for
    (its worst frame stays over the target), so every further gauge would clamp again and multiply: three gauges
    at 0.05 leave 1.25e-4 of the stream and FP16-subnormal weights. The floor relative to what is already
    applied is floor / alpha_so_far, capped at 1 because a gauge never scales up.
    """
    if not (0.0 < absolute_floor <= 1.0 and 0.0 < alpha_l0_so_far <= 1.0):
        raise ValueError(f"floor {absolute_floor} and applied alpha {alpha_l0_so_far} must be in (0, 1]")
    return min(1.0, absolute_floor / alpha_l0_so_far)


def json_safe(value: Any) -> Any:
    """Validates that every float in `value` is finite and returns strict JSON-serializable Python types."""
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite float in JSON payload: {value!r}")
        return value
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [json_safe(v) for v in value]
    if isinstance(value, np.generic):
        return json_safe(value.item())
    return value


def _steps_summary(steps: Sequence[TransformStepReport]) -> list[dict[str, Any]]:
    return [
        {"name": s.name, "rel_l2_weight_delta": s.rel_l2_weight_delta, "changed_tensors": len(s.changed_tensors)}
        for s in steps
    ]


def _gauge_summary(gauge: TransformStepReport) -> dict[str, Any]:
    m = gauge.metrics
    return {
        "alphas": [float(a) for a in m["alphas"]],
        "max_sum_x2_before": m["max_sum_x2_before"],
        "max_sum_x2_after_unguarded_layers": m["max_sum_x2_after_unguarded_layers"],
        "layers_needing_ln_guard": m["layers_needing_ln_guard"],
        "recommended_ln_guard": m["recommended_ln_guard"],
        "variance_limited_layers": m["variance_limited_layers"],
        "max_eps_over_min_var_after": (
            None
            if m["max_eps_over_min_var_after"] == math.inf
            else m["max_eps_over_min_var_after"]
        ),
        "fp16_subnormal_entries_after": m["fp16_subnormal_entries_after"],
    }


def _save_checkpoint(
    weights: Weights,
    companions_from: Path,
    out_dir: Path,
    *,
    stage: str = "pipeline_final",
    source_sha256: str | None = None,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = derived_safetensors_metadata(stage, source_sha256) if source_sha256 else None
    save_safetensors_numpy(out_dir / "model.safetensors", weights, metadata=meta)
    link_companion_files(companions_from, out_dir)
    return out_dir


def run_finetune_pipeline(config: PipelineConfig, ops: PipelineOps | None = None) -> PipelineReport:
    """Runs stages 0-5 on `config.src`, writes `<out>/final` and `<out>/pipeline_report.json`, returns the report.

    State machine: the state is the accepted (weights, fitness, LayerNorm policy, layer-0 scale). A step builds
    a candidate from the accepted weights, measures it and, through `decide`, either becomes the new state
    (KEPT) or leaves it untouched (ROLLED_BACK); nothing else writes the state. Raises DirtySourceError
    unconditionally for any modified or derived source checkpoint.
    """
    out_dir = Path(config.out).resolve()
    checkpoint = resolve_safetensors_path(Path(config.src))
    companions = checkpoint.parent
    source_weights = load_safetensors_numpy(checkpoint)
    inspection = require_stock_source(checkpoint, source_weights, expected_blank_bias=config.expected_blank_bias)
    if ops is None:
        ops = real_pipeline_ops(config)
    out_dir.mkdir(parents=True, exist_ok=True)
    results: list[StageResult] = []

    def record(
        stage: Stage,
        step: str,
        decision: Decision,
        fitness: StageFitness | None,
        reason: str,
        t0: float,
        details: dict[str, Any] | None = None,
        accepted: _Accepted | None = None,
    ) -> None:
        """Appends a row; `accepted` is the state after the step when the step changed it."""
        after = accepted if accepted is not None else state
        elapsed = round(time.perf_counter() - t0, 2)
        row = StageResult(stage, step, decision, fitness, after.fitness.fitness, reason, elapsed, details or {})
        results.append(row)
        shown = "n/a"
        if fitness is not None:
            shown = (
                f"{fitness.fitness:.4f} loss={fitness.composite_loss:.3f} wer={fitness.batch_norm_wer_pct:.2f}% "
                f"quiet={fitness.quiet_norm_wer_pct:.2f}% nonspeech={fitness.nonspeech_tokens} "
                f"filler={fitness.filler_words} sticky={fitness.sticky_inf_count}"
            )
        print(
            f"[pipeline] {STAGE_ORDER.index(stage)} {stage.value}/{step}: {decision.value} fitness={shown} ({reason})",
            flush=True,
        )

    def gated(
        stage: Stage,
        step: str,
        gate: Gate,
        candidate: Weights,
        guard: LnGuard,
        alpha_l0: float,
        t0: float,
        details: dict[str, Any],
    ) -> tuple[_Accepted, StageFitness | None]:
        """Measures `candidate`, decides and records; returns the state after the step and what was measured."""
        try:
            fitness = ops.evaluate(candidate, guard)
        except FloatingPointError as error:
            record(stage, step, Decision.ROLLED_BACK, None, f"not evaluable: {error}", t0, details)
            return state, None
        decision, reason = decide(gate, fitness, state.fitness)
        match decision:
            case Decision.KEPT:
                after = _Accepted(candidate, fitness, guard, alpha_l0)
            case Decision.ROLLED_BACK:
                after = state
            case _:
                raise AssertionError(f"decide returned {decision}")
        record(stage, step, decision, fitness, reason, t0, details, accepted=after)
        return after, fitness

    # Stage 0: the source as published, with the peak guard on every layer.
    t0 = time.perf_counter()
    state = _Accepted(source_weights, ops.evaluate(source_weights, LnGuard.ALL), LnGuard.ALL, 1.0)
    record(Stage.STOCK_BASELINE, "measure", Decision.BASELINE, state.fitness, "reference", t0, inspection.to_dict())
    if config.eval_stream_bin is not None:
        _stock_on_device_baseline(ops, state, companions, out_dir, record)

    # Stage 1: the gauges with the residual scale measured on the centered weights (FP32 LayerNorm: the stream
    # is still unscaled), deployed with the guard on layer 0 only. If that graph overflows an accumulator, the
    # residual scale is not usable for this checkpoint: the algebraic gauges alone, which need no measurement and
    # keep the guard on every layer, are tried instead.
    pre = Stage.ALGEBRAIC_PRE_CANONICALIZE
    t0 = time.perf_counter()
    candidate, steps = recanonicalize_and_regauge(
        state.weights,
        lambda w: ops.measure_ln(w, None),
        target_sum_x2=LN_UNGUARDED_TARGET_SUM_X2,
        min_alpha_l0=relative_l0_floor(config.min_alpha_l0, state.alpha_l0),
    )
    gauge = _gauge_summary(residual_gauge_report(steps))
    rec_guard = LnGuard(gauge["recommended_ln_guard"])
    if rec_guard is LnGuard.ALL:
        v_layers = gauge["variance_limited_layers"]
        record(
            pre,
            "gauges_and_residual_scale",
            Decision.SKIPPED,
            None,
            f"blocked by variance_limited_layers={v_layers} (recommended_ln_guard={rec_guard.value})",
            t0,
            {"steps": _steps_summary(steps), "residual": gauge},
        )
        t0 = time.perf_counter()
        candidate, steps = apply_algebraic_gauges(state.weights)
        state, _ = gated(pre, "algebraic_gauges_only", GATE_PRE_CANONICALIZE, candidate, LnGuard.ALL,
                         state.alpha_l0, t0, {"steps": _steps_summary(steps)})  # fmt: skip
    else:
        state, measured = gated(
            pre, "gauges_and_residual_scale", GATE_PRE_CANONICALIZE, candidate, rec_guard,
            state.alpha_l0 * gauge["alphas"][0], t0, {"steps": _steps_summary(steps), "residual": gauge},
        )  # fmt: skip
        if state.ln_guard is LnGuard.ALL and (measured is None or measured.sticky_inf_count > 0):
            t0 = time.perf_counter()
            candidate, steps = apply_algebraic_gauges(state.weights)
            state, _ = gated(pre, "algebraic_gauges_only", GATE_PRE_CANONICALIZE, candidate, LnGuard.ALL,
                             state.alpha_l0, t0, {"steps": _steps_summary(steps)})  # fmt: skip
    del candidate

    # Stages 2 and 3: distill from the accepted checkpoint, measure it as trained, re-normalize, then decide.
    if config.skip_distill:
        for stage in (Stage.ANE_STE_DISTILL, Stage.POST_DISTILL_RECANONICALIZE):
            record(stage, "skipped", Decision.SKIPPED, None, "skip_distill", time.perf_counter())
    else:
        state = _distill_stages(config, ops, state, companions, out_dir, record, gated)

    # Stage 4: both calibrations read encoder activations, so they run on the final encoder. A step that cannot
    # run (no calibration corpus, a numerical failure) is a failure of the run, never a silent skip.
    calibration = Stage.DISFLUENCY_AND_HEAD_CALIBRATION
    t0 = time.perf_counter()
    try:
        candidate, breath = ops.suppress_breath(state.weights, state.ln_guard)
    except _STEP_ERRORS as error:
        record(calibration, "suppress_breath_subspace", Decision.FAILED, None, str(error), t0)
    else:
        breath_details = {"rel_l2_weight_delta": breath.rel_l2_weight_delta, **breath.metrics}
        if not breath.changed_tensors:
            record(calibration, "suppress_breath_subspace", Decision.SKIPPED, None,
                   "no noise direction outside the speech subspace", t0, breath_details)  # fmt: skip
        else:
            state, _ = gated(calibration, "suppress_breath_subspace", GATE_CALIBRATION, candidate, state.ln_guard,
                          state.alpha_l0, t0, breath_details)  # fmt: skip
        del candidate
    t0 = time.perf_counter()
    try:
        candidate, head = ops.refine_head(state.weights, state.ln_guard)
    except _STEP_ERRORS as error:
        record(calibration, "cma_es_head_refinement", Decision.FAILED, None, str(error), t0)
    else:
        if not head["committed"]:
            record(calibration, "cma_es_head_refinement", Decision.ROLLED_BACK, None,
                   "the validation clips did not confirm the refinement", t0, head)  # fmt: skip
        else:
            state, _ = gated(calibration, "cma_es_head_refinement", GATE_CALIBRATION, candidate, state.ln_guard,
                          state.alpha_l0, t0, head)  # fmt: skip
        del candidate

    # Stage 5: the lossy row clipping last, on the rows the loader will quantize; then the exports.
    final_dir = out_dir / "final"
    if not config.export_coreml:
        record(Stage.QUANTIZE_AND_EXPORT_COREML, "skipped", Decision.SKIPPED, None, "export_coreml not set",
               time.perf_counter())  # fmt: skip
        _save_checkpoint(state.weights, companions, final_dir, stage="pipeline_final", source_sha256=inspection.sha256)
    else:
        t0 = time.perf_counter()
        candidate, clip = optimize_q8_row_clipping(state.weights, whole_matrix_only=True)
        clip_details = {"rel_l2_weight_delta": clip.rel_l2_weight_delta, **clip.metrics}
        if not clip.changed_tensors:
            record(Stage.QUANTIZE_AND_EXPORT_COREML, "optimize_q8_row_clipping", Decision.SKIPPED, None,
                   "no blob matrix becomes INT8-eligible by clipping", t0, clip_details)  # fmt: skip
        else:
            state, _ = gated(Stage.QUANTIZE_AND_EXPORT_COREML, "optimize_q8_row_clipping", GATE_Q8_CLIP, candidate,
                          state.ln_guard, state.alpha_l0, t0, clip_details)  # fmt: skip
        del candidate
        _save_checkpoint(state.weights, companions, final_dir, stage="pipeline_final", source_sha256=inspection.sha256)
        for precision in EXPORT_PRECISIONS:
            t0 = time.perf_counter()
            step = f"export_{precision}"
            try:
                plan = ops.export(final_dir, precision, state.ln_guard)
                problems = check_plan_report(plan)
                if problems:
                    raise RuntimeError("not fully on the ANE: " + "; ".join(problems))
            except _STEP_ERRORS as error:
                record(Stage.QUANTIZE_AND_EXPORT_COREML, step, Decision.FAILED, None, str(error), t0)
                continue
            exported = {"plan_report": plan, "flags": ["--fast-ane", "--gptq", *export_guard_flags(state.ln_guard)]}
            try:
                on_device = ops.evaluate_exported(final_dir, precision)
            except _STEP_ERRORS as error:
                # The bundle exists and passed the plan check; what is missing is its on-device score.
                reason = f"all ops on the ANE, but the on-device evaluation failed: {error}"
                record(Stage.QUANTIZE_AND_EXPORT_COREML, step, Decision.FAILED, None, reason, t0, exported)
                continue
            reason = "all ops on the ANE" + ("" if on_device is not None else "; no eval-stream binary given")
            record(Stage.QUANTIZE_AND_EXPORT_COREML, step, Decision.MEASURED, on_device, reason, t0, exported)

    report = PipelineReport(
        source=str(checkpoint),
        source_sha256=inspection.sha256,
        out_dir=str(out_dir),
        final_checkpoint=str(final_dir),
        final_ln_guard=state.ln_guard,
        final_alpha_l0=state.alpha_l0,
        results=tuple(results),
        config=config.to_dict(),
    )
    payload = json.dumps(report.to_dict(), indent=2, allow_nan=False)
    (out_dir / PIPELINE_REPORT).write_text(payload + "\n", encoding="utf-8")
    return report


def _stock_on_device_baseline(
    ops: PipelineOps, state: _Accepted, companions: Path, out_dir: Path, record: Callable[..., None]
) -> None:
    """Stage 0's on-device row: the source through the export and the eval-stream run of the stage 5 exports.

    The MLX fitness decodes every clip without LiveStream's voice activity gate and without the hesitation
    filter, so the non-speech tokens and filler words that dominate it have no counterpart in an eval-stream
    score, and the two scales differ several-fold on the same checkpoint. The stage 5 scores are therefore
    compared with this row (the same backend, flags and clips) and never with the MLX baseline. The exported
    copy of the source is removed again.
    """
    precision = STOCK_BASELINE_PRECISION
    step = f"export_{precision}"
    t0 = time.perf_counter()
    stock_dir = _save_checkpoint(state.weights, companions, out_dir / "_stock_baseline")
    try:
        plan = ops.export(stock_dir, precision, state.ln_guard)
        problems = check_plan_report(plan)
        if problems:
            raise RuntimeError("not fully on the ANE: " + "; ".join(problems))
        on_device = ops.evaluate_exported(stock_dir, precision)
    except _STEP_ERRORS as error:
        record(Stage.STOCK_BASELINE, step, Decision.FAILED, None, str(error), t0)
        return
    finally:
        shutil.rmtree(stock_dir, ignore_errors=True)
    if on_device is None:
        record(Stage.STOCK_BASELINE, step, Decision.FAILED, None, "the on-device evaluation returned no score", t0)
        return
    details = {"plan_report": plan, "flags": ["--fast-ane", "--gptq", *export_guard_flags(state.ln_guard)]}
    record(Stage.STOCK_BASELINE, step, Decision.BASELINE, on_device, "on-device reference for stage 5", t0, details)


def _distill_stages(
    config: PipelineConfig,
    ops: PipelineOps,
    state: _Accepted,
    companions: Path,
    out_dir: Path,
    record: Callable[..., None],
    gated: Callable[..., tuple[_Accepted, StageFitness | None]],
) -> _Accepted:
    """Stages 2 and 3. The student starts from the accepted checkpoint; nothing is accepted before stage 3."""
    t0 = time.perf_counter()
    init_dir = _save_checkpoint(state.weights, companions, out_dir / "_distill_init")
    raw_dir = out_dir / "_distill_raw"
    try:
        distill_report = ops.distill(
            init_dir, raw_dir, relative_l0_floor(config.min_alpha_l0, state.alpha_l0), state.ln_guard
        )
        raw = load_safetensors_numpy(raw_dir / "model.safetensors")
    except _STEP_ERRORS as error:
        record(Stage.ANE_STE_DISTILL, "distill_as_trained", Decision.FAILED, None, str(error), t0)
        record(Stage.POST_DISTILL_RECANONICALIZE, "skipped", Decision.SKIPPED, None, "distillation failed",
               time.perf_counter())  # fmt: skip
        return state
    finally:
        shutil.rmtree(init_dir, ignore_errors=True)
        shutil.rmtree(raw_dir, ignore_errors=True)
    raw_alpha_l0 = state.alpha_l0 * float(distill_report["alphas"][0])
    details = dict(distill_report)
    try:
        raw_fitness = ops.evaluate(raw, state.ln_guard)
    except FloatingPointError as error:
        reason = f"not evaluable: {error}"
        record(Stage.ANE_STE_DISTILL, "distill_as_trained", Decision.FAILED, None, reason, t0, details)
        record(Stage.POST_DISTILL_RECANONICALIZE, "skipped", Decision.SKIPPED, None, "distillation failed",
               time.perf_counter())  # fmt: skip
        return state
    record(Stage.ANE_STE_DISTILL, "distill_as_trained", Decision.MEASURED, raw_fitness,
           "decided after re-normalization", t0, details)  # fmt: skip

    # Stage 3: the stream is scaled now, so its statistics are measured with the deployed LayerNorm. A result
    # that only fails because the layer-0-only graph overflows is measured once more with the guard on every
    # layer: the peak guard is the identity on frames whose peak is under 4 and otherwise only changes the
    # effective LayerNorm epsilon, so the trained function survives it.
    post = Stage.POST_DISTILL_RECANONICALIZE
    t0 = time.perf_counter()
    candidate, steps = recanonicalize_and_regauge(
        raw,
        lambda w: ops.measure_ln(w, LnGuard.L0_ONLY),
        target_sum_x2=LN_UNGUARDED_TARGET_SUM_X2,
        min_alpha_l0=relative_l0_floor(config.min_alpha_l0, raw_alpha_l0),
    )
    gauge = _gauge_summary(residual_gauge_report(steps))
    rec_guard = LnGuard(gauge["recommended_ln_guard"])
    alpha_l0 = raw_alpha_l0 * gauge["alphas"][0]
    details = {"steps": _steps_summary(steps), "residual": gauge, "raw_distill_fitness": raw_fitness.fitness}
    if rec_guard is LnGuard.ALL:
        v_layers = gauge["variance_limited_layers"]
        record(
            post,
            "gauges_and_residual_scale",
            Decision.SKIPPED,
            None,
            f"blocked by variance_limited_layers={v_layers} (recommended_ln_guard={rec_guard.value})",
            t0,
            details,
        )
        after, _ = gated(
            post, "all_layer_guard", GATE_POST_DISTILL, candidate, LnGuard.ALL, alpha_l0, time.perf_counter(), {}
        )
    else:
        after, measured = gated(
            post, "gauges_and_residual_scale", GATE_POST_DISTILL, candidate, rec_guard, alpha_l0, t0, details
        )
        if after is state and (measured is None or measured.sticky_inf_count > 0):
            after, _ = gated(
                post, "all_layer_guard", GATE_POST_DISTILL, candidate, LnGuard.ALL, alpha_l0, time.perf_counter(), {}
            )
    return after


# --- report formatting and CLI --------------------------------------------------------------------------------


def format_summary_table(report: PipelineReport) -> str:
    """Markdown table of every step of stages 0-5."""
    header = (
        "| # | stage | step | decision | fitness | loss | live WER% | batch WER% | quiet WER% | punct F1 | "
        "nonspeech | filler | sticky Inf | max LN sum x^2 | LN guard | backend |"
    )
    lines = [header, "|" + "---|" * 16]
    for r in report.results:
        idx = STAGE_ORDER.index(r.stage)
        if r.fitness is None:
            lines.append(f"| {idx} | {r.stage.value} | {r.step} | {r.decision.value} |" + " – |" * 12)
            continue
        f = r.fitness
        lines.append(
            f"| {idx} | {r.stage.value} | {r.step} | {r.decision.value} | {f.fitness:.3f} | {f.composite_loss:.3f} | "
            f"{f.live_norm_wer_pct:.2f} | {f.batch_norm_wer_pct:.2f} | {f.quiet_norm_wer_pct:.2f} | {f.punct_f1:.1f} | "
            f"{f.nonspeech_tokens} | {f.filler_words} | {f.sticky_inf_count} | {f.max_ln_sum_x2:.0f} | "
            f"{f.ln_guard.value} | {f.backend.value} |"
        )
    accepted = [r.accepted_fitness for r in report.results if r.accepted_fitness is not None]
    lines.append("")
    lines.append(
        f"accepted fitness {accepted[0]:.3f} -> {accepted[-1]:.3f} (MLX); final checkpoint {report.final_checkpoint} "
        f"(LN guard {report.final_ln_guard.value}, layer-0 scale {report.final_alpha_l0:.4g}); ok={report.ok}"
    )
    on_device = on_device_fitness(report)
    if on_device:
        lines.append("on-device fitness (eval-stream): " + ", ".join(f"{k} {v:.3f}" for k, v in on_device.items()))
    return "\n".join(lines)


def on_device_fitness(report: PipelineReport) -> dict[str, float]:
    """The eval-stream fitness of every exported bundle of the run, "stock export_q8" first when it was measured.

    These are the only scores of a report that may be compared with each other across stage 0 and stage 5: one
    backend, one set of clips. The MLX fitness of the other rows is on another scale.
    """
    labels = {Stage.STOCK_BASELINE: "stock", Stage.QUANTIZE_AND_EXPORT_COREML: "final"}
    return {
        f"{labels[r.stage]} {r.step}": r.fitness.fitness
        for r in report.results
        if r.stage in labels and r.fitness is not None and r.fitness.backend is EvalBackend.EVAL_STREAM
    }


CLI_DESCRIPTION = "Stage-gated Parakeet fine-tuning pipeline with a per-stage fitness score"


def add_pipeline_arguments(ap: argparse.ArgumentParser) -> None:
    """Arguments of `ane-weights pipeline`."""
    ap.add_argument("--src", required=True, help="Stock checkpoint directory or .safetensors file (read-only)")
    ap.add_argument("--out", required=True, help="Output directory: final/, pipeline_report.json, CoreML bundles")
    ap.add_argument("--corpus-dir", default=None, help="Distillation corpus (required unless --skip-distill)")
    ap.add_argument("--cache-dir", default=None, help="Root of the cached corpora (default: the ane-dictate cache)")
    ap.add_argument("--distill-precision", choices=EXPORT_PRECISIONS, default="q4", help="Student weight quantizer")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--num-clips", type=int, default=None, help="Optional cap on distillation corpus clips")
    ap.add_argument("--optimizer", choices=("adamw", "muon"), default="muon")
    ap.add_argument("--teacher-cache", default=None, help="Directory for the compact teacher target cache")
    ap.add_argument("--lut-dir", default=None, help="Directory with the hardware activation LUT .npz files")
    ap.add_argument("--seed", type=int, default=20261205)
    ap.add_argument(
        "--min-alpha-l0", type=float, default=0.05,
        help="Absolute floor of the layer-0 residual scale over all gauges of the run (default: 0.05)",
    )  # fmt: skip
    ap.add_argument("--skip-distill", action="store_true", help="Skip stages 2 and 3")
    ap.add_argument("--export-coreml", action="store_true", help="Run stage 5: Q8 row clipping, q8 and q4 exports")
    ap.add_argument(
        "--eval-stream-bin", default=None,
        help="eval-stream binary: scores the exported bundles and, for comparison, a q8 export of the source",
    )  # fmt: skip
    ap.add_argument(
        "--max-abs-blank", type=float, default=DEFAULT_MAX_ABS_BLANK,
        help=f"Bound of the head refinement's <blank> offset, at most {DEFAULT_MAX_ABS_BLANK}",
    )  # fmt: skip
    ap.add_argument(
        "--eval-multilingual-per-lang",
        type=int,
        default=4,
        help="Cached MLS clips per language (de, fr, es, it, nl) included in the evaluation bundle (default: 4)",
    )
    ap.add_argument("--cma-clips", type=int, default=24, help="Clips in each of the fit and validation sets")
    ap.add_argument("--cma-evals", type=int, default=600, help="CMA-ES objective evaluations")
    ap.add_argument("--eval-human-clips", type=int, default=12, help="LibriSpeech human clips in the evaluation bundle")
    ap.add_argument("--eval-tts-clips", type=int, default=24, help="Kokoro test clips in the evaluation bundle")
    ap.add_argument("--eval-quiet-clips", type=int, default=8, help="Quiet -52 dBFS clips in the evaluation bundle")
    ap.add_argument("--eval-nonspeech-clips", type=int, default=16, help="Non-speech clips in the evaluation bundle")
    ap.add_argument("--audit-speech-clips", type=int, default=2, help="Audit speech clips in the evaluation bundle")
    ap.add_argument("--json", default=None, help="Also write the report to this path")


def _optional_path(text: str | None) -> Path | None:
    return Path(text).expanduser().resolve() if text else None


def config_from_args(args: argparse.Namespace) -> PipelineConfig:
    return PipelineConfig(
        src=Path(args.src).expanduser().resolve(),
        out=Path(args.out).expanduser().resolve(),
        corpus_dir=_optional_path(args.corpus_dir),
        cache_dir=_optional_path(args.cache_dir),
        distill_precision=args.distill_precision,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        num_clips=args.num_clips,
        optimizer=args.optimizer,
        teacher_cache=_optional_path(args.teacher_cache),
        lut_dir=_optional_path(args.lut_dir),
        seed=args.seed,
        min_alpha_l0=args.min_alpha_l0,
        skip_distill=args.skip_distill,
        export_coreml=args.export_coreml,
        eval_stream_bin=_optional_path(args.eval_stream_bin),
        max_abs_blank=args.max_abs_blank,
        max_human=args.eval_human_clips,
        max_tts=args.eval_tts_clips,
        max_quiet=args.eval_quiet_clips,
        max_nonspeech=args.eval_nonspeech_clips,
        audit_speech_clips=args.audit_speech_clips,
        max_multilingual_per_lang=args.eval_multilingual_per_lang,
        cma_clips=args.cma_clips,
        cma_max_evals=args.cma_evals,
    )


def run_pipeline_args(args: argparse.Namespace) -> int:
    """Runs the pipeline described by parsed `add_pipeline_arguments` arguments; 0 iff no step failed."""
    try:
        report = run_finetune_pipeline(config_from_args(args))
    except (DirtySourceError, FileNotFoundError) as error:
        print(f"[pipeline] {error}", file=sys.stderr)
        return 2
    print(format_summary_table(report))
    print(f"[pipeline] Wrote {Path(report.out_dir) / PIPELINE_REPORT}")
    if args.json:
        path = Path(args.json).expanduser().resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report.to_dict(), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return 0 if report.ok else 1


__all__ = [
    "CLI_DESCRIPTION",
    "EXPORT_PRECISIONS",
    "GATE_CALIBRATION",
    "GATE_POST_DISTILL",
    "GATE_PRE_CANONICALIZE",
    "GATE_Q8_CLIP",
    "LOSSY_STEP_MAX_LOSS_INCREASE",
    "LAG_BUDGET_S",
    "MULTILINGUAL_EVAL_LANGS",
    "PIPELINE_REPORT",
    "require_stock_source",
    "STAGE_ORDER",
    "STOCK_BLANK_BIAS",
    "Decision",
    "DirtySourceError",
    "EvalBackend",
    "EvalBundle",
    "EvalClip",
    "EvalSubset",
    "Gate",
    "PipelineConfig",
    "PipelineOps",
    "PipelineReport",
    "SourceInspection",
    "Stage",
    "StageFitness",
    "StageResult",
    "add_pipeline_arguments",
    "ane_accumulator_health",
    "audit_exported_coreml_bundle",
    "build_eval_bundle",
    "build_gauge_clips",
    "check_plan_report",
    "config_from_args",
    "count_filler_words",
    "decide",
    "evaluate_checkpoint_fitness",
    "evaluate_exported_fitness",
    "evaluate_stage_fitness",
    "export_guard_flags",
    "export_interpreter",
    "format_summary_table",
    "inspect_source",
    "json_safe",
    "max_folded_dw_l1",
    "on_device_fitness",
    "real_pipeline_ops",
    "relative_l0_floor",
    "run_finetune_pipeline",
    "run_pipeline_args",
    "score_bundle_transcripts",
    "write_bundle_wavs",
]
