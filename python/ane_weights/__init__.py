"""Cohere Transcribe 2.0 CoreML ANE weight pipeline, GPTQ math, and ASR evaluation tooling."""

from __future__ import annotations

from ane_weights.types import (
    ANE_M2_ACC_LIMIT,
    ANE_M2_LIMIT_TICKS,
    ANE_M2_TICK_SCALE,
    BINS,
    FILLER_WORDS,
    FP16_MAX,
    FP16_MIN_NORMAL,
    FP16_MIN_SUBNORMAL,
    HOP,
    LN_EPS_FP16,
    LOG_GUARD,
    MELS,
    N_FFT,
    NORM_EPS,
    PREEMPHASIS,
    Q8_FP16_SCALE_FLOOR,
    Q8_OUTLIER_REL_L2,
    RATE,
    WINDOW,
    Command,
    EvalCommand,
    MagMode,
)

__version__ = "0.10.0"

__all__ = [
    "__version__",
    "ANE_M2_ACC_LIMIT",
    "ANE_M2_LIMIT_TICKS",
    "ANE_M2_TICK_SCALE",
    "BINS",
    "FILLER_WORDS",
    "FP16_MAX",
    "FP16_MIN_NORMAL",
    "FP16_MIN_SUBNORMAL",
    "HOP",
    "LN_EPS_FP16",
    "LOG_GUARD",
    "MELS",
    "NORM_EPS",
    "N_FFT",
    "PREEMPHASIS",
    "Q8_FP16_SCALE_FLOOR",
    "Q8_OUTLIER_REL_L2",
    "RATE",
    "WINDOW",
    "Command",
    "EvalCommand",
    "MagMode",
]
