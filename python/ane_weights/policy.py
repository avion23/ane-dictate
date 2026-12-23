"""Canonical ANE hardware, precision, and Cohere Transcribe 2.0 quantization policy invariants."""

from __future__ import annotations

import os
from pathlib import Path

# IEEE FP16 bounds and M2+ ANE fixed-point MAC accumulator invariants.
FP16_MAX: float = 65504.0
FP16_MIN_NORMAL: float = 2.0**-14
FP16_MIN_SUBNORMAL: float = 2.0**-24
FP16_OVERFLOW_THRESHOLD: float = 65520.0
ANE_M2_TICK_SCALE: float = 65536.0
ANE_M2_LIMIT_TICKS: int = 1 << 31
ANE_M2_ACC_LIMIT: float = 32768.0
ANE_M2_DROP_EXP_SUM: int = -16
ANE_M2_DENORM_EXP: int = -14

# Q8 / Q4 quantization policy thresholds and pre-scales.
Q8_OUTLIER_REL_L2: float = 0.04
Q8_FP16_SCALE_FLOOR: float = FP16_MIN_NORMAL
Q8_ROW_ENERGY_FLOOR: float = 1e-12
Q8_INT8_MAX: float = 127.0
Q4_OUTLIER_UNI_REL: float = 2.0
LINEAR2_PRE_SCALE: float = 0.5

# LayerNorm & BatchNorm-folded depthwise conv guards.
LN_PEAK_GUARD_SCALE: float = 0.25
LN_PEAK_GUARD_FLOOR: float = 1.0
LN_EPS_FP16: float = FP16_MIN_NORMAL
NORM_EPS: float = 1e-5
DW_CONV_L1_PRESCALE_THRESHOLD: float = 128.0
DW_CONV_PRESCALE: float = 0.125
DW_CONV_TARGET_L1: float = DW_CONV_L1_PRESCALE_THRESHOLD * DW_CONV_PRESCALE


def default_cache_dir() -> Path:
    """Root of generated corpora, TTS caches and silicon vectors: $ANE_DICTATE_CACHE_DIR or ~/.cache/ane-dictate."""
    return Path(os.environ.get("ANE_DICTATE_CACHE_DIR", Path.home() / ".cache/ane-dictate"))


def default_model_dir(name: str = "cohere") -> Path:
    """Default model asset directory under ~/Library/Application Support/ane-dictate/<name>."""
    if not name or "/" in name or "\\" in name or name in (".", ".."):
        raise ValueError(f"Model directory name must be a single path segment, got {name!r}")
    return Path.home() / "Library/Application Support/ane-dictate" / name


__all__ = [
    "ANE_M2_ACC_LIMIT",
    "ANE_M2_DENORM_EXP",
    "ANE_M2_DROP_EXP_SUM",
    "ANE_M2_LIMIT_TICKS",
    "ANE_M2_TICK_SCALE",
    "DW_CONV_L1_PRESCALE_THRESHOLD",
    "DW_CONV_PRESCALE",
    "DW_CONV_TARGET_L1",
    "FP16_MAX",
    "FP16_MIN_NORMAL",
    "FP16_MIN_SUBNORMAL",
    "FP16_OVERFLOW_THRESHOLD",
    "LINEAR2_PRE_SCALE",
    "LN_EPS_FP16",
    "LN_PEAK_GUARD_FLOOR",
    "LN_PEAK_GUARD_SCALE",
    "NORM_EPS",
    "Q4_OUTLIER_UNI_REL",
    "Q8_FP16_SCALE_FLOOR",
    "Q8_INT8_MAX",
    "Q8_OUTLIER_REL_L2",
    "Q8_ROW_ENERGY_FLOOR",
    "default_cache_dir",
    "default_model_dir",
]
