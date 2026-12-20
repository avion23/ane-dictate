"""Canonical ANE hardware, precision, and Cohere Transcribe 2.0 quantization policy invariants."""

from __future__ import annotations

import os
import re
from collections.abc import Iterable
from enum import StrEnum
from pathlib import Path

import numpy as np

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

# Hybrid Q4 policy: keep early/late layers {0, 1, 2, 22, 23}, joint.enc, and all attention/conv projections
# in Q8/FP16; quantize only middle-layer (L3..L21) Macaron FFN blocks (ff1/ff2) to 4-bit LUTs.
Q4_HYBRID_PROTECTED_LAYERS: frozenset[int] = frozenset({0, 1, 2, 22, 23})
Q4_HYBRID_MACARON_SUFFIXES: frozenset[str] = frozenset({"ff1_up", "ff1_down", "ff2_up", "ff2_down"})


class Q4Policy(StrEnum):
    """Which Cohere Transcribe 2.0 linear ops stay Q8/FP16 vs. 4-bit LUT when exporting `--precision q4`."""

    LEGACY = "legacy"
    HYBRID = "hybrid"

# LayerNorm & BatchNorm-folded depthwise conv guards.
LN_PEAK_GUARD_SCALE: float = 0.25
LN_PEAK_GUARD_FLOOR: float = 1.0
LN_EPS_FP16: float = FP16_MIN_NORMAL
# FP32 reference epsilon of LayerNorm and of the BatchNorm folded into the depthwise conv (common.hpp).
NORM_EPS: float = 1e-5
# Largest LN_EPS_FP16 / min centered variance the residual gauge may leave at a LayerNorm input of L1..L23,
# i.e. min_var >= 500 * LN_EPS_FP16 after scaling. LayerNorm(alpha x; eps) == LayerNorm(x; eps / alpha^2), so
# this bounds the relative change of the normalizer 1 / sqrt(var + eps) by ~ratio / 2 = 0.1 %.
LN_MAX_EPS_OVER_MIN_VAR: float = 2e-3
# Residual-stream gauge target for sum(x^2) entering an unguarded LayerNorm: 3/8 of the accumulator limit,
# i.e. a 2.67x margin over the worst frame the gauge was measured on.
LN_UNGUARDED_TARGET_SUM_X2: float = 12288.0
DW_CONV_L1_PRESCALE_THRESHOLD: float = 128.0
DW_CONV_PRESCALE: float = 0.125
DW_CONV_TARGET_L1: float = DW_CONV_L1_PRESCALE_THRESHOLD * DW_CONV_PRESCALE

# FastConformer structural suffixes & regex matchers.
RESIDUAL_BRANCH_WEIGHT_SUFFIXES: tuple[str, ...] = (
    "feed_forward1.linear2.weight",
    "self_attn.linear_out.weight",
    "conv.pointwise_conv2.weight",
    "feed_forward2.linear2.weight",
)

_FORCED_FP16_MAX_LAYER_BY_MODULE: dict[str, int] = {
    "self_attn.linear_out": 0,
    "conv.pointwise_conv2": 2,
}

_LAYER_KEY_RE = re.compile(r"^encoder\.layers\.(\d+)\.")
_FASTCONFORMER_LINEAR_RE = re.compile(
    r"^(?:encoder\.layers\.\d+\.(?:feed_forward[12]\.linear[12]"
    r"|self_attn\.linear_(?:q|k|v|out)|conv\.pointwise_conv[12])|joint\.enc)\.weight$"
)
_MACARON_DOWN_RE = re.compile(r"^encoder\.layers\.\d+\.feed_forward[12]\.linear2\.weight$")
_QKV_RE = re.compile(r"^(encoder\.layers\.\d+\.self_attn\.)linear_[qkv]\.weight$")


class LnGuard(StrEnum):
    """Which encoder layers wrap their LayerNorms in the x / max(0.25 * peak(x), 1) accumulator guard."""

    ALL = "all"
    L0_ONLY = "l0"
    NONE = "none"


def ln_is_guarded(guard: LnGuard, layer_idx: int) -> bool:
    """Returns True when the five LayerNorms of encoder layer `layer_idx` keep the peak guard under `guard`."""
    match LnGuard(guard):
        case LnGuard.ALL:
            return True
        case LnGuard.L0_ONLY:
            return layer_idx == 0
        case LnGuard.NONE:
            return False


def default_cache_dir() -> Path:
    """Root of generated corpora, TTS caches and silicon vectors: $ANE_DICTATE_CACHE_DIR or ~/.cache/ane-dictate."""
    return Path(os.environ.get("ANE_DICTATE_CACHE_DIR", Path.home() / ".cache/ane-dictate"))


def default_model_dir(name: str = "cohere") -> Path:
    """Default model asset directory under ~/Library/Application Support/ane-dictate/<name>."""
    if not name or "/" in name or "\\" in name or name in (".", ".."):
        raise ValueError(f"Model directory name must be a single path segment, got {name!r}")
    return Path.home() / "Library/Application Support/ane-dictate" / name


def conformer_bn_scale(gamma: np.ndarray, var: np.ndarray, eps: float = NORM_EPS) -> np.ndarray:
    """Per-channel FP32 BatchNorm scale gamma / sqrt(var + eps), the arithmetic of load_ane (cohere_ane.cpp).

    Singular at var + eps <= 0 (the square root leaves the reals) and unbounded as it approaches 0 from above,
    so non-finite inputs, var + eps <= 0 and a non-finite result all raise instead of propagating NaN/Inf.
    """
    g = np.asarray(gamma, dtype=np.float32)
    v = np.asarray(var, dtype=np.float32)
    if g.ndim != 1 or g.shape != v.shape:
        raise ValueError(f"BatchNorm gamma {g.shape} and running_var {v.shape} must be equal-length vectors")
    if not (np.all(np.isfinite(g)) and np.all(np.isfinite(v))):
        raise ValueError("BatchNorm gamma / running_var must be finite")
    denom = v + np.float32(eps)
    if not np.all(denom > 0.0):
        raise ValueError(f"BatchNorm running_var + eps must be > 0, min is {float(np.min(denom))}")
    with np.errstate(over="ignore"):  # reported as the ValueError below, not as a warning
        scale = g / np.sqrt(denom)
    if not np.all(np.isfinite(scale)):
        raise ValueError("BatchNorm scale gamma / sqrt(var + eps) overflows FP32")
    return scale


def fold_conformer_bn(
    gamma: np.ndarray,
    beta: np.ndarray,
    mean: np.ndarray,
    var: np.ndarray,
    dw_weight: np.ndarray,
    eps: float = NORM_EPS,
) -> tuple[np.ndarray, np.ndarray]:
    """Folds the Conformer conv-module BatchNorm into its depthwise conv: (folded_dw_weight, folded_dw_bias), FP32.

    BN(conv(x)) = s * conv(x) + (beta - mean * s) with s = `conformer_bn_scale(gamma, var, eps)`, so the folded
    kernel is dw_weight * s (per output channel, the leading axis; the shape is kept) and the folded bias is
    beta - mean * s. The depthwise conv itself has no bias.
    """
    scale = conformer_bn_scale(gamma, var, eps)
    b = np.asarray(beta, dtype=np.float32)
    m = np.asarray(mean, dtype=np.float32)
    w = np.asarray(dw_weight, dtype=np.float32)
    if b.shape != scale.shape or m.shape != scale.shape or w.ndim < 1 or w.shape[0] != scale.size:
        raise ValueError(
            f"BatchNorm fold shapes disagree: {scale.size} channels, beta {b.shape}, mean {m.shape}, kernel {w.shape}"
        )
    with np.errstate(over="ignore", invalid="ignore"):  # reported as the ValueError below, not as a warning
        folded_w = w * scale.reshape(-1, *([1] * (w.ndim - 1)))
        folded_b = b - m * scale
    if not (np.all(np.isfinite(folded_w)) and np.all(np.isfinite(folded_b))):
        raise ValueError("BatchNorm fold produced non-finite depthwise weights or bias")
    return folded_w, folded_b


def parse_encoder_layer_index(key: str) -> int | None:
    """Extracts the integer encoder layer index from an `encoder.layers.<idx>.*` key, else None."""
    match = _LAYER_KEY_RE.match(key)
    return int(match.group(1)) if match is not None else None


def encoder_layer_prefix(layer_idx: int) -> str:
    """Returns the canonical `encoder.layers.<layer_idx>.` tensor key prefix."""
    if layer_idx < 0:
        raise ValueError(f"layer_idx must be >= 0, got {layer_idx}")
    return f"encoder.layers.{layer_idx}."


def discover_encoder_layer_indices(keys: Iterable[str]) -> list[int]:
    """Returns sorted unique encoder layer indices present across checkpoint tensor keys."""
    indices: set[int] = set()
    for key in keys:
        idx = parse_encoder_layer_index(key)
        if idx is not None:
            indices.add(idx)
    return sorted(indices)


def is_ane_forced_fp16_linear(key: str) -> bool:
    """Returns True for linears kept unconditionally in FP16 on ANE/CoreML.

    Covers `L0.self_attn.linear_out` and `L0..L2.conv.pointwise_conv2`, accepting either the
    module path (`encoder.layers.<idx>.<module>`) or its `.weight` tensor key.
    """
    match = _LAYER_KEY_RE.match(key)
    if match is None:
        return False
    idx = int(match.group(1))
    rest = key[match.end() :]
    module_name = rest.removesuffix(".weight") if rest.endswith(".weight") else rest
    max_layer = _FORCED_FP16_MAX_LAYER_BY_MODULE.get(module_name)
    return max_layer is not None and 0 <= idx <= max_layer


def is_ane_forced_fp16_weight(name: str) -> bool:
    """Returns True for linear `.weight` tensors stored in FP16 unconditionally (never INT8)."""
    return name.endswith(".weight") and is_ane_forced_fp16_linear(name)


def is_fastconformer_linear_weight(name: str) -> bool:
    """Returns True for FastConformer/joint.enc linear weight tensors scanned for Q8 outliers."""
    return bool(_FASTCONFORMER_LINEAR_RE.match(name))


def ane_linear_mul_scale(name: str) -> float:
    """Scale load_ane folds into a linear before quantizing it: 0.5 for Macaron down-projections, else 1."""
    return LINEAR2_PRE_SCALE if _MACARON_DOWN_RE.match(name) else 1.0


def ane_q8_blob_matrix(name: str) -> str:
    """Name of the blob matrix a linear weight is quantized in: q, k and v of a layer are one 3D x D matrix.

    MilBlob::add_linear (and the CoreML exporter) decide INT8 vs FP16 per blob matrix, so a single outlier
    row in linear_k promotes linear_q and linear_v with it.
    """
    match = _QKV_RE.match(name)
    return f"{match.group(1)}qkv" if match else name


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
    "LN_MAX_EPS_OVER_MIN_VAR",
    "LN_PEAK_GUARD_FLOOR",
    "LN_PEAK_GUARD_SCALE",
    "LN_UNGUARDED_TARGET_SUM_X2",
    "NORM_EPS",
    "Q4_HYBRID_MACARON_SUFFIXES",
    "Q4_HYBRID_PROTECTED_LAYERS",
    "Q4_OUTLIER_UNI_REL",
    "Q8_FP16_SCALE_FLOOR",
    "Q8_INT8_MAX",
    "Q8_OUTLIER_REL_L2",
    "Q8_ROW_ENERGY_FLOOR",
    "RESIDUAL_BRANCH_WEIGHT_SUFFIXES",
    "LnGuard",
    "Q4Policy",
    "ane_linear_mul_scale",
    "ane_q8_blob_matrix",
    "conformer_bn_scale",
    "default_cache_dir",
    "default_model_dir",
    "discover_encoder_layer_indices",
    "encoder_layer_prefix",
    "fold_conformer_bn",
    "is_ane_forced_fp16_linear",
    "is_ane_forced_fp16_weight",
    "is_fastconformer_linear_weight",
    "ln_is_guarded",
    "parse_encoder_layer_index",
]
