"""Architectural constants, enums, and structured report types for ane-weights."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from ane_weights.policy import (
    ANE_M2_ACC_LIMIT,
    ANE_M2_LIMIT_TICKS,
    ANE_M2_TICK_SCALE,
    DW_CONV_L1_PRESCALE_THRESHOLD,
    DW_CONV_PRESCALE,
    FP16_MAX,
    FP16_MIN_NORMAL,
    FP16_MIN_SUBNORMAL,
    LINEAR2_PRE_SCALE,
    LN_EPS_FP16,
    LN_PEAK_GUARD_FLOOR,
    LN_PEAK_GUARD_SCALE,
    NORM_EPS,
    Q4_OUTLIER_UNI_REL,
    Q8_FP16_SCALE_FLOOR,
    Q8_OUTLIER_REL_L2,
)

# Legacy Parakeet-TDT-0.6B-v3 (24L) audio constants still reused by audio.py / encoder_gptq.py / safetensors_io.py.
RATE = 16000
MELS = 128
N_FFT = 512
WINDOW = 400
HOP = 160
BINS = N_FFT // 2 + 1
PREEMPHASIS = 0.97
LOG_GUARD = 1e-5
VOCAB = 8192
BLANK_ID = VOCAB
DURATIONS = (0, 1, 2, 3, 4)
OUTPUTS = VOCAB + 1 + len(DURATIONS)

# Standalone hesitation pieces of parakeet-tdt-0.6b-v3, audited against its 8,192-piece SentencePiece model.
# A candidate must (a) exist in tokenizer.vocab and (b) not be a piece ordinary English words start with or are
# built from: a bias moved on such a piece moves every word that contains it. Encoding /usr/share/dict/words
# (lower case and capitalized) with the real tokenizer.model gives the number of words that use each piece:
#   kept      ▁uh 5 (uhlan, uhm), ▁hm 2 (hmm, hmmm), ▁ah 32 and ▁Ah 25 (ahem, Ahmed), ▁oh 8 and ▁Oh 8 (Ohio,
#             ohm: the known collisions of this list)
#   rejected  ▁er 454 and ▁Er 248 (error = ▁er + ror, erase, Eric), ▁um 107 and ▁Um 106 (umbrella = ▁um + br +
#             ella), ▁ye 50 and ▁Ye 49 (year = ▁ye + ar), ▁Th 1172 (Thank = ▁Th + ank), ▁M 6556, ▁m 2137,
#             ▁you (the word itself), ▁Okay and ▁ok (words, not hesitations), and the word-internal pieces
#             ah 287, m 9187, mm 45, hm 303, kay 8, ank 341
#   absent    ▁Yeah, ▁yeah, ▁Uh, ▁Mm, ▁hmm, ▁okay, ▁Thank and ▁thank are not pieces of this vocabulary
FILLER_CANDIDATES: tuple[str, ...] = (
    "<unk>",
    "<|nospeech|>",
    "\u2581uh",
    "\u2581hm",
    "\u2581ah",
    "\u2581Ah",
    "\u2581oh",
    "\u2581Oh",
)

# Hesitation words as they appear in a transcript (lower case, punctuation stripped): what the pipeline's
# filler counter looks for. Counted per clip only beyond the number of times the reference contains the word.
FILLER_WORDS: frozenset[str] = frozenset(
    {"uh", "uhm", "um", "hm", "hmm", "mm", "mhm", "ah", "er", "erm", "eh", "oh"}
)


class Arch(StrEnum):
    """Supported model architectures."""

    AUTO = "auto"
    PARAKEET = "parakeet"
    WHISPER = "whisper"


class BalanceMode(StrEnum):
    """Joint ReLU gauge balancing norms."""

    INF = "inf"
    L2 = "l2"


class MagMode(StrEnum):
    """Power-spectrum magnitude accumulation modes."""

    L2 = "l2"
    L1 = "l1"


class StopReason(StrEnum):
    """Why a CMA-ES run ended."""

    MAX_EVALS = "max_evals"
    F_TARGET = "f_target"
    TOL_FUN = "tol_fun"
    TOL_X = "tol_x"
    CONDITION = "condition"


class PatchOpKind(StrEnum):
    """Edit operations a raw-weights patch may contain."""

    ADD_BIAS = "add_bias"
    SCALE_ROW = "scale_row"
    SCALE_POS_BIAS_U = "scale_pos_bias_u"
    SCALE_POS_BIAS_V = "scale_pos_bias_v"


class Command(StrEnum):
    """CLI subcommands."""

    COHERE_PIPELINE = "cohere-pipeline"
    COHERE_TRACE = "cohere-trace"
    VOCAB = "vocab"
    CORPUS_AUDIT = "corpus-audit"
    EVAL = "eval"
    BENCH = "bench"
    TTS_CORPUS = "tts-corpus"
    WEIGHT_GUARD = "weight-guard"


class EvalCommand(StrEnum):
    """Suites of the `eval` subcommand."""

    QUALITY = "quality"
    CLOSED_LOOP = "closed-loop"
    MULTILINGUAL = "multilingual"
    CORPUS = "corpus"
    HEALTH_GATES = "health-gates"
    COMPARE = "compare"


@dataclass(frozen=True)
class TransformStepReport:
    """Audit summary for a single weight-space transform step."""

    name: str
    changed_tensors: tuple[str, ...]
    rel_l2_weight_delta: float
    metrics: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass(frozen=True)
class PatchManifest:
    """Provenance and verification manifest emitted for a patched model directory."""

    source_dir: str
    source_sha256: str
    output_dir: str
    output_sha256: str
    created_utc: str
    steps: tuple[TransformStepReport, ...]
    verification: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass(frozen=True)
class TensorDiff:
    """Per-tensor comparison metrics between two safetensors checkpoints."""

    name: str
    shape: tuple[int, ...]
    max_abs_diff: float
    rel_l2_diff: float
    q8_rel_l2_before: float | None = None
    q8_rel_l2_after: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass(frozen=True)
class VerificationReport:
    """End-to-end speech preservation and hallucination suppression verification summary."""

    passed: bool
    speech_exact_match_rate: float
    encoder_mean_cos_sim: float
    max_abs_logit_diff: float
    nonspeech_hallucinations_before: int
    nonspeech_hallucinations_after: int
    blank_margin_delta: float
    clips: tuple[dict[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


DICTATION_CLAUSES: list[tuple[str, str]] = [
    (
        "Samantha",
        "I have been using local dictation for a while, and the quality should be much cleaner across pauses.",
    ),
    (
        "Daniel",
        "When we inspect the audio pipeline from first principles, every buffer boundary matters for accuracy.",
    ),
    (
        "Samantha",
        "Maybe this floating indicator can stay completely steady while words appear smoothly at the cursor.",
    ),
    (
        "Daniel",
        "Let us check whether streaming inference works cleanly with background fan noise and quiet trailing words.",
    ),
]

PAUSE_SENTENCES: list[tuple[str, list[str], str]] = [
    (
        "Samantha",
        [
            "I have been using this dictation tool for a while",
            "and I think the streaming buffer resets too early",
            "whenever someone pauses to breathe mid sentence.",
        ],
        "I have been using this dictation tool for a while and I think the streaming buffer resets too early "
        "whenever someone pauses to breathe mid sentence.",
    ),
    (
        "Daniel",
        [
            "We need to inspect the whole audio pipeline carefully",
            "check the normalization math on short buffers",
            "and evaluate real speech with realistic room disturbances.",
        ],
        "We need to inspect the whole audio pipeline carefully check the normalization math on short buffers "
        "and evaluate real speech with realistic room disturbances.",
    ),
    (
        "Samantha",
        [
            "The floating status pill on the screen",
            "should never jump horizontally from left to right",
            "while waiting for the next spoken phrase.",
        ],
        "The floating status pill on the screen should never jump horizontally from left to right "
        "while waiting for the next spoken phrase.",
    ),
]


__all__ = [
    "DICTATION_CLAUSES",
    "PAUSE_SENTENCES",
    "ANE_M2_ACC_LIMIT",
    "ANE_M2_LIMIT_TICKS",
    "ANE_M2_TICK_SCALE",
    "BINS",
    "BLANK_ID",
    "DURATIONS",
    "DW_CONV_L1_PRESCALE_THRESHOLD",
    "DW_CONV_PRESCALE",
    "FILLER_CANDIDATES",
    "FILLER_WORDS",
    "FP16_MAX",
    "FP16_MIN_NORMAL",
    "FP16_MIN_SUBNORMAL",
    "HOP",
    "LINEAR2_PRE_SCALE",
    "LN_EPS_FP16",
    "LN_PEAK_GUARD_FLOOR",
    "LN_PEAK_GUARD_SCALE",
    "LOG_GUARD",
    "MELS",
    "NORM_EPS",
    "N_FFT",
    "OUTPUTS",
    "PREEMPHASIS",
    "Q4_OUTLIER_UNI_REL",
    "Q8_FP16_SCALE_FLOOR",
    "Q8_OUTLIER_REL_L2",
    "RATE",
    "VOCAB",
    "WINDOW",
    "Arch",
    "BalanceMode",
    "Command",
    "EvalCommand",
    "MagMode",
    "PatchManifest",
    "PatchOpKind",
    "TensorDiff",
    "StopReason",
    "TransformStepReport",
    "VerificationReport",
]
