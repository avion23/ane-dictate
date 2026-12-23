"""Architectural constants, enums, and structured report types for ane-weights."""

from __future__ import annotations

from enum import StrEnum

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

# Shared audio frontend constants reused by audio.py / encoder_gptq.py.
RATE = 16000
MELS = 128
N_FFT = 512
WINDOW = 400
HOP = 160
BINS = N_FFT // 2 + 1
PREEMPHASIS = 0.97
LOG_GUARD = 1e-5

# Hesitation words as they appear in a transcript (lower case, punctuation stripped): what the pipeline's
# filler counter looks for. Counted per clip only beyond the number of times the reference contains the word.
FILLER_WORDS: frozenset[str] = frozenset(
    {"uh", "uhm", "um", "hm", "hmm", "mm", "mhm", "ah", "er", "erm", "eh", "oh"}
)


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
    "DW_CONV_L1_PRESCALE_THRESHOLD",
    "DW_CONV_PRESCALE",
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
    "PREEMPHASIS",
    "Q4_OUTLIER_UNI_REL",
    "Q8_FP16_SCALE_FLOOR",
    "Q8_OUTLIER_REL_L2",
    "RATE",
    "WINDOW",
    "Command",
    "EvalCommand",
]
