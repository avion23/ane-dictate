#!/usr/bin/env -S uv run --python 3.12 --script
# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["coremltools>=9.0", "mlx>=0.30", "numpy>=2.0", "safetensors>=0.4", "scikit-learn>=1.3", "scipy>=1.13"]
# ///
"""Export the NVIDIA Parakeet TDT 0.6B v3 encoder to CoreML for the Apple Neural Engine.

One `encoder.mlmodelc` serves all three buckets (T=32, T=64, and T=112 as ct.EnumeratedShapes of its one input), so the
weights are on disk once. `--buckets separate` writes the two fixed-shape models `encoder_t32` and
`encoder_t112` of earlier releases instead, each with its own copy of the weights.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import coremltools as ct
import numpy as np
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.converter import mil_convert
from coremltools.converters.mil.mil import get_new_symbol, types
from coremltools.converters.mil.mil.passes.graph_pass import PassOption
from coremltools.converters.mil.mil.passes.pass_registry import PASS_REGISTRY
from coremltools.models.utils import _apply_graph_pass
from safetensors import safe_open
from safetensors.numpy import save_file

# `uv run --script` builds an isolated environment without the repo package, so put python/ on sys.path.
_REPO_PYTHON = Path(__file__).resolve().parents[1] / "python"
if not (_REPO_PYTHON / "ane_weights" / "policy.py").is_file():
    sys.exit(f"parakeet_coreml.py needs the canonical ANE policy at {_REPO_PYTHON / 'ane_weights' / 'policy.py'}")
if str(_REPO_PYTHON) not in sys.path:
    sys.path.insert(0, str(_REPO_PYTHON))

from ane_weights.policy import (  # noqa: E402
    DW_CONV_L1_PRESCALE_THRESHOLD,
    DW_CONV_PRESCALE,
    FP16_MAX,
    FP16_OVERFLOW_THRESHOLD,
    LINEAR2_PRE_SCALE,
    LN_EPS_FP16,
    LN_PEAK_GUARD_FLOOR,
    LN_PEAK_GUARD_SCALE,
    Q4_HYBRID_MACARON_SUFFIXES,
    Q4_HYBRID_PROTECTED_LAYERS,
    Q4_OUTLIER_UNI_REL,
    Q8_FP16_SCALE_FLOOR,
    Q8_INT8_MAX,
    Q8_OUTLIER_REL_L2,
    Q8_ROW_ENERGY_FLOOR,
    LnGuard,
    Q4Policy,
    ane_linear_mul_scale,
    default_model_dir,
    encoder_layer_prefix,
    fold_conformer_bn,
    is_ane_forced_fp16_linear,
    ln_is_guarded,
)

D_MODEL = 1024
HEADS = 8
HEAD_DIM = D_MODEL // HEADS  # 128
LAYERS = 24
FF_DIM = 4 * D_MODEL  # 4096
KERNEL = 9
JOINT_DIM = 640
BUCKETS = (32, 64, 112)
SHARED_STEM = "encoder"  # the one model of --buckets shared

INV_SQRT_D_F16 = np.float16(1.0 / math.sqrt(HEAD_DIM))
LN_EPS_F16 = np.float16(LN_EPS_FP16)
MACARON_PRE_SCALE = np.float32(LINEAR2_PRE_SCALE)

# CoreML linear op suffix -> FastConformer module(s) stacked row-wise into that op's weight matrix.
LINEAR_OP_MODULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("ff1_up", ("feed_forward1.linear1",)),
    ("ff1_down", ("feed_forward1.linear2",)),
    ("qkv", ("self_attn.linear_q", "self_attn.linear_k", "self_attn.linear_v")),
    ("att_out", ("self_attn.linear_out",)),
    ("pw1", ("conv.pointwise_conv1",)),
    ("pw2", ("conv.pointwise_conv2",)),
    ("ff2_up", ("feed_forward2.linear1",)),
    ("ff2_down", ("feed_forward2.linear2",)),
)
# Layers whose linears never go below Q8 in q4 mode: the first block and the last two before joint.enc.
Q4_PROTECTED_LAYERS = frozenset({0, LAYERS - 2, LAYERS - 1})

CPU_HEAD_PREFIXES = (
    "encoder.pre_encode.",
    "decoder.",
    "joint.pred.",
    "joint.joint_net.2.",
)

# Verified Parakeet-TDT-0.6B-v3 SentencePiece punctuation token IDs (never 7955, which is Greek 'ό' U+03CC).
TOK_COMMA = 7877
TOK_DOT = 7883
TOK_QUESTION = 7956
TOK_EXCLAM = 8020
PARAKEET_PUNCT_TOKEN_IDS: dict[str, int] = {
    ",": TOK_COMMA,
    ".": TOK_DOT,
    "?": TOK_QUESTION,
    "!": TOK_EXCLAM,
}


def planar_positions(t: int) -> np.ndarray:
    """Relative sinusoidal positional table [d_model, 2*t - 1] pre-scaled by 1/sqrt(head_dim)."""
    length = 2 * t - 1
    inv_sqrt_d = np.float32(1.0 / math.sqrt(HEAD_DIM))
    step = -math.log(10000.0) / D_MODEL
    inv_freq = np.exp(2.0 * np.arange(D_MODEL // 2, dtype=np.float64) * step).astype(np.float32)
    pos = np.float32(t - 1) - np.arange(length, dtype=np.float32)
    angles = pos[:, None] * inv_freq[None, :]
    out = np.empty((length, D_MODEL), dtype=np.float32)
    out[:, 0::2] = np.sin(angles) * inv_sqrt_d
    out[:, 1::2] = np.cos(angles) * inv_sqrt_d
    return out.T


def planar_positions_nested(short: int, long: int) -> bool:
    """True when the table of `short` is, bit for bit, the middle 2 * short - 1 columns of the table of `long`.

    Position p of a table of length t sits in column t - 1 - p, so the columns of `short` are those of `long`
    from long - short on. The shared model relies on it to cut every bucket's table out of the longest one.
    """
    lo = long - short
    return bool(np.array_equal(planar_positions(long)[:, lo : lo + 2 * short - 1], planar_positions(short)))


def q8_worst_row_rel_l2(w_f32: np.ndarray) -> float:
    """Worst-row relative L2 error of MilBlob::add_linear's per-channel symmetric INT8 (parakeet_ane.cpp).

    Bit-exact with the C++ loader for the already-scaled weights passed in: FP16-rounded scale floored at
    Q8_FP16_SCALE_FLOOR, quantization by the FP32 reciprocal, error accumulated in double.
    """
    w = np.asarray(w_f32, dtype=np.float32).reshape(w_f32.shape[0], -1)
    peaks = np.max(np.abs(w), axis=1)
    floor = np.float32(Q8_FP16_SCALE_FLOOR)
    scales = np.maximum(peaks / np.float32(Q8_INT8_MAX), floor).astype(np.float16).astype(np.float32)
    inv = np.float32(1.0) / scales
    q = np.clip(np.rint(w * inv[:, None]), -Q8_INT8_MAX, Q8_INT8_MAX).astype(np.float64)
    w64 = w.astype(np.float64)
    diff = w64 - q * scales.astype(np.float64)[:, None]
    row_sq = np.sum(w64 * w64, axis=1)
    err_sq = np.sum(diff * diff, axis=1)
    mask = row_sq > Q8_ROW_ENERGY_FLOOR
    if not np.any(mask):
        return 0.0
    return float(np.max(np.sqrt(err_sq[mask] / row_sq[mask])))


def to_fp16_checked(arr: np.ndarray, what: str) -> np.ndarray:
    """Casts weights to FP16, refusing NaN/Inf inputs and finite values that overflow FP16 to +-Inf.

    A single non-finite constant poisons every ANE output it reaches (and latches the fixed-point MAC
    accumulator), so it must stop the export instead of being baked into the model.
    """
    a = np.asarray(arr)
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{what}: {int(np.sum(~np.isfinite(a)))} non-finite weight(s)")
    peak = float(np.max(np.abs(a), initial=0.0))
    if peak >= FP16_OVERFLOW_THRESHOLD:
        raise ValueError(f"{what}: max |w| = {peak:.6g} overflows FP16 (max {FP16_MAX:g})")
    return a.astype(np.float16)


def q4_group_uni_rel(w_f32: np.ndarray, group_size: int = 32) -> float:
    """Fast proxy for grouped-channel 4-bit quantization degradation: worst row uniform-step relative error."""
    w = np.asarray(w_f32, dtype=np.float32).reshape(w_f32.shape[0], -1)
    out_c, in_c = w.shape
    ng = out_c // group_size
    if ng == 0:
        return 0.0
    g = w[: ng * group_size].reshape(ng, group_size, in_c)
    row_rms = np.sqrt(np.mean(g * g, axis=2))
    lo = np.min(g, axis=(1, 2), keepdims=True)
    hi = np.max(g, axis=(1, 2), keepdims=True)
    step = np.maximum((hi - lo) / 15.0, 1e-8)
    valid = row_rms > 1e-6
    if not np.any(valid):
        return 0.0
    return float(np.max(np.where(valid, (step[:, 0, 0:1] / 3.464) / np.maximum(row_rms, 1e-6), 0.0)))


def load_encoder_weights(safetensors_path: Path) -> dict[str, np.ndarray]:
    weights: dict[str, np.ndarray] = {}
    with safe_open(str(safetensors_path), framework="numpy") as f:
        for k in f.keys():
            if k.startswith("encoder.layers.") or k.startswith("joint.enc."):
                arr = np.asarray(f.get_tensor(k))
                if not np.all(np.isfinite(arr)):
                    raise ValueError(f"{k}: non-finite values in checkpoint")
                weights[k] = arr
    if "joint.enc.weight" not in weights or "joint.enc.bias" not in weights:
        raise KeyError(f"{safetensors_path}: missing joint.enc encoder weights")
    return weights


def write_cpu_head_tensors(weights: dict[str, np.ndarray], out_path: Path) -> int:
    """Writes CPU subsampling + TDT decoder/joint tensors in validated FP16 (43.61 MB, -50% vs legacy F32)."""
    cpu_tensors: dict[str, np.ndarray] = {}
    for k in sorted(weights):
        if k.startswith(CPU_HEAD_PREFIXES):
            arr = np.asarray(weights[k], dtype=np.float32)
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"{k}: non-finite CPU head tensor")
            max_abs = float(np.max(np.abs(arr))) if arr.size else 0.0
            if max_abs > float(FP16_MAX):
                raise ValueError(f"{k}: CPU head tensor max_abs={max_abs:.1f} exceeds FP16_MAX={FP16_MAX}")
            arr_f16 = arr.astype(np.float16)
            if not np.all(np.isfinite(arr_f16)):
                raise ValueError(f"{k}: CPU head tensor became non-finite in FP16")
            cpu_tensors[k] = arr_f16
    save_file(cpu_tensors, str(out_path))
    os.chmod(out_path, 0o644)
    return len(cpu_tensors)


def resolve_parakeet_punct_tokens(pieces: Sequence[str] | None = None) -> dict[str, int]:
    """Returns verified Parakeet punctuation token IDs, asserting against `pieces` when provided."""
    resolved = dict(PARAKEET_PUNCT_TOKEN_IDS)
    if pieces is None:
        return resolved
    n_pieces = len(pieces)
    for piece, tok_id in resolved.items():
        if tok_id < 0 or tok_id >= n_pieces:
            raise ValueError(
                f"Parakeet vocab too short for {piece!r}: expected token ID {tok_id} < len(pieces)={n_pieces}"
            )
        actual = pieces[tok_id]
        if actual != piece:
            actual_cp = f"U+{ord(actual[0]):04X}" if len(actual) == 1 else "multi-char"
            raise ValueError(
                f"Parakeet vocab mismatch for {piece!r}: expected pieces[{tok_id}] == {piece!r}, "
                f"got {actual!r} ({actual_cp})"
            )
    return resolved


def pipeline_report_has_cma_es_head_calibration(report: dict[str, object]) -> bool:
    """True iff a verified pipeline_report.json kept Stage-4 CMA-ES head refinement (`cma_es_head_refinement`)."""
    results = report.get("results")
    if not isinstance(results, list):
        return False
    for entry in results:
        if not isinstance(entry, dict):
            continue
        if entry.get("stage") != "disfluency_and_head_calibration":
            continue
        if entry.get("decision") != "KEPT":
            continue
        step = entry.get("step")
        if step is None or step == "cma_es_head_refinement":
            return True
    return False


def should_apply_hybrid_q4_head_gauge(
    *,
    precision: str,
    q4_policy: str | Q4Policy,
    calibrate_head: bool,
    pipeline_head_calibrated: bool,
) -> bool:
    """True iff the Stage-4 CMA-ES counter-patch head gauge should run on a GPTQ hybrid-Q4 export.

    `apply_hybrid_q4_gptq_head_gauge` (`pred_log_scale=-0.06`, punctuation re-balance) counter-patches Stage-4
    CMA-ES's `||joint.pred||/||joint.enc||` inflation (`0.6538` vs stock `0.5271`). It MUST NOT run on stock
    `model.stock.safetensors` (where it would push the ratio below stock to `0.4964`), nor when `--calibrate-head`
    explicitly recalibrates the head against quantized encoder activations.
    """
    policy = Q4Policy(q4_policy)
    return not calibrate_head and precision == "q4" and policy is Q4Policy.HYBRID and pipeline_head_calibrated


def resolve_export_source(
    *,
    model: str,
    from_pipeline: str | None,
    allow_pipeline_stage: bool,
) -> tuple[Path, Path, bool]:
    """Resolves `(model_dir, safetensors_path, pipeline_head_calibrated)` with strict stock/pipeline provenance."""
    from ane_weights.pipeline import PIPELINE_REPORT, require_stock_source
    from ane_weights.safetensors_io import (
        DERIVED_META_KEY,
        load_safetensors_numpy,
        read_safetensors_metadata,
        resolve_stock_safetensors_path,
    )

    if from_pipeline:
        pipe_root = Path(os.path.expanduser(from_pipeline)).resolve()
        rep_path = pipe_root / PIPELINE_REPORT
        if not rep_path.is_file():
            raise FileNotFoundError(f"--from-pipeline missing {rep_path}")
        rep = json.loads(rep_path.read_text(encoding="utf-8"))
        if not rep.get("ok"):
            raise ValueError(f"--from-pipeline report {rep_path} has ok={rep.get('ok')!r}; refusing unverified export")
        model_dir = Path(rep["final_checkpoint"]).resolve()
        safetensors_path = model_dir / "model.safetensors"
        return model_dir, safetensors_path, pipeline_report_has_cma_es_head_calibration(rep)

    raw_model = Path(os.path.expanduser(model)).resolve()
    safetensors_path = resolve_stock_safetensors_path(raw_model)
    model_dir = raw_model if raw_model.is_dir() else safetensors_path.parent
    if not allow_pipeline_stage:
        meta = read_safetensors_metadata(safetensors_path)
        if meta.get(DERIVED_META_KEY) == "1":
            raise ValueError(
                f"Refusing to export derived checkpoint {safetensors_path} directly; "
                "pass --from-pipeline <pipeline_out_dir> or point --model at clean model.stock.safetensors"
            )
        require_stock_source(safetensors_path, load_safetensors_numpy(safetensors_path))
    return model_dir, safetensors_path, False


def apply_hybrid_q4_gptq_head_gauge(
    weights: dict[str, np.ndarray],
    *,
    pieces: Sequence[str] | None = None,
    pred_log_scale: float = -0.06,
    d_blank: float = 0.03,
    d_dot: float = -0.15,
    d_comma: float = -0.24,
    d_question: float = 0.20,
    question_row_scale: float = 1.08,
    d_exclam: float = 0.10,
) -> dict[str, np.ndarray]:
    """Applies Weight-Space Programmed head balance & punctuation calibration for Stage-4 calibrated Hybrid Q4 GPTQ."""
    from ane_weights.types import VOCAB

    tok_ids = resolve_parakeet_punct_tokens(pieces)
    out = {k: np.asarray(v, dtype=np.float32).copy() for k, v in weights.items() if k.startswith(CPU_HEAD_PREFIXES)}
    bias = out["joint.joint_net.2.bias"]
    weight = out["joint.joint_net.2.weight"]
    required_rows = max(VOCAB, *tok_ids.values()) + 1
    if bias.shape[0] < required_rows or weight.shape[0] < required_rows:
        raise ValueError(
            f"joint.joint_net.2 shape too small for Parakeet head gauge: "
            f"bias={bias.shape}, weight={weight.shape}, need >= {required_rows} rows"
        )
    s_pred = np.float32(math.exp(pred_log_scale))
    out["joint.pred.weight"] *= s_pred
    out["joint.pred.bias"] *= s_pred
    bias[VOCAB] += np.float32(d_blank)
    bias[tok_ids["."]] += np.float32(d_dot)
    bias[tok_ids[","]] += np.float32(d_comma)
    bias[tok_ids["?"]] += np.float32(d_question)
    weight[tok_ids["?"], :] *= np.float32(question_row_scale)
    bias[tok_ids["!"]] += np.float32(d_exclam)
    return out


def write_cpu_head(safetensors_path: Path, out_path: Path) -> int:
    with safe_open(str(safetensors_path), framework="numpy") as f:
        weights = {k: f.get_tensor(k) for k in f.keys() if k.startswith(CPU_HEAD_PREFIXES)}
    return write_cpu_head_tensors(weights, out_path)


# Op types whose constants stay FP16 at every precision: the projected position tables. A fixed-shape encoder feeds
# its table to a matmul; the shared one cuts the table to the input length first, so there a slice holds it.
FP16_CONST_OP_TYPES: dict[str, None] = {"matmul": None, "slice_by_size": None}


def compute_outlier_sets(
    weights: dict[str, np.ndarray],
    precision: str,
    *,
    q4_policy: str | Q4Policy = Q4Policy.LEGACY,
) -> tuple[set[str], set[str]]:
    """Computes q8 and q4 outlier-promoted CoreML op names from FP32 encoder weights.

    Standalone twin of `ane_weights.gptq.compute_parakeet_outlier_sets` (which needs MLX); both read
    their thresholds and forced-FP16 predicate from `ane_weights.policy`.
    """
    if precision not in ("q8", "q4"):
        raise ValueError(f"unsupported precision: {precision}")
    linear_ops_f32: dict[str, np.ndarray] = {}
    q8_outliers: set[str] = set()
    for i in range(LAYERS):
        p = encoder_layer_prefix(i)
        for suffix, modules in LINEAR_OP_MODULES:
            keys = [f"{p}{module}.weight" for module in modules]
            rows = [np.asarray(weights[key], dtype=np.float32) for key in keys]
            rows = [r.reshape(r.shape[0], -1) for r in rows]
            mat = rows[0] if len(rows) == 1 else np.concatenate(rows, axis=0)
            scale = ane_linear_mul_scale(keys[0])
            linear_ops_f32[f"l{i}_{suffix}"] = mat if scale == 1.0 else mat * np.float32(scale)
            # Forced FP16 (L0.att_out, L0..L2.pw2): 0 dBFS impulses cannot hit the M2 Q8 pre-scale 32,768 cliff.
            if any(is_ane_forced_fp16_linear(f"{p}{module}") for module in modules):
                q8_outliers.add(f"l{i}_{suffix}")
    linear_ops_f32["enc"] = np.asarray(weights["joint.enc.weight"], dtype=np.float32)

    q8_outliers.update(name for name, w in linear_ops_f32.items() if q8_worst_row_rel_l2(w) > Q8_OUTLIER_REL_L2)
    if precision == "q8":
        return q8_outliers, set()
    policy = Q4Policy(q4_policy)
    if policy == Q4Policy.LEGACY:
        protected = {f"l{i}_{suffix}" for i in Q4_PROTECTED_LAYERS for suffix, _ in LINEAR_OP_MODULES} | {"enc"}
    else:
        protected = {
            f"l{i}_{suffix}"
            for i in range(LAYERS)
            for suffix, _ in LINEAR_OP_MODULES
            if i in Q4_HYBRID_PROTECTED_LAYERS or suffix not in Q4_HYBRID_MACARON_SUFFIXES
        } | {"enc"}
    q4_outliers = protected | {name for name, w in linear_ops_f32.items() if q4_group_uni_rel(w) > Q4_OUTLIER_UNI_REL}
    return q8_outliers, q4_outliers


def _unfused_pass_pipeline() -> ct.PassPipeline:
    """Default coremltools graph passes minus `common::fuse_conv_scale`.

    That pass folds a constant post-conv multiply back into the conv weights and renames the conv after the
    multiply. For the prescaled depthwise convs it silently restores the L1 > DW_CONV_L1_PRESCALE_THRESHOLD
    taps the prescale exists to keep out of the ANE fixed-point accumulator, and the renamed conv escapes the
    by-name FP16 exclusions in `compress_model`.
    """
    pipeline = ct.PassPipeline.DEFAULT
    pipeline.remove_passes({"common::fuse_conv_scale"})
    return pipeline


def convert_fp16_program(prog, target: ct.target, *, enumerated: tuple[int, ...] | None = None) -> ct.models.MLModel:
    """Converts a MIL program to an FP16 MLModel while keeping every `conv -> mul(const)` pair unfused.

    `enumerated` declares the lengths a program with a symbolic last input dimension takes, the longest by default.
    """
    mlmodel = ct.convert(
        prog,
        source="milinternal",
        minimum_deployment_target=target,
        compute_precision=ct.precision.FLOAT16,
        skip_model_load=True,
        pass_pipeline=_unfused_pass_pipeline(),
    )
    if enumerated is None:
        return mlmodel
    spec = mlmodel.get_spec()
    for feature in spec.description.input:
        array = feature.type.multiArrayType
        head = list(array.shape)[:-1]
        del array.shape[:]
        array.shape.extend([*head, max(enumerated)])
        array.ClearField("ShapeFlexibility")
        for length in sorted(enumerated, reverse=True):
            array.enumeratedShapes.shapes.add().shape.extend([*head, length])
    return ct.models.MLModel(
        spec, weights_dir=mlmodel.weights_dir, mil_program=mlmodel._mil_program, skip_model_load=True
    )


def depthwise_prescale_ops(mlmodel: ct.models.MLModel, dw_op_names: list[str]) -> dict[str, str]:
    """Op types of each depthwise conv and its `<name>_sc` restore multiply (absent when no channel is hot)."""
    op_types = {op.name: op.op_type for op in mlmodel._mil_program.functions["main"].operations}
    return {name: op_types[name] for dw in dw_op_names for name in (dw, f"{dw}_sc") if name in op_types}


def apply_weight_compression(mlmodel: ct.models.MLModel, pass_name: str, config) -> ct.models.MLModel:
    """Runs one `compression::*` weight pass, re-converting with `_unfused_pass_pipeline`.

    `ct.optimize.coreml.linear_quantize_weights` / `palettize_weights` are this same pass followed by a
    re-conversion through the default pipeline, which re-fuses the depthwise restore multiply.
    """
    graph_pass = PASS_REGISTRY[pass_name]
    graph_pass.set_options([PassOption("config", config), PassOption("joint_compression", False)])
    prog = _apply_graph_pass(mlmodel, graph_pass, return_pymil_prog=True)
    spec = mlmodel.get_spec()
    return mil_convert(
        prog,
        convert_to="mlprogram",
        convert_from="milinternal",
        specification_version=spec.specificationVersion,
        compute_units=mlmodel.compute_unit,
        model_description=spec.description,
        skip_model_load=True,
        pass_pipeline=_unfused_pass_pipeline(),
    )


def build_encoder_model(
    weights: dict[str, np.ndarray],
    t: int,
    target: ct.target,
    *,
    fast_ane: bool = False,
    ln_guard: LnGuard = LnGuard.ALL,
    override_linear_ops: dict[str, np.ndarray] | None = None,
    override_biases: dict[str, np.ndarray] | None = None,
    enumerated: tuple[int, ...] | None = None,
) -> tuple[ct.models.MLModel, dict[str, np.ndarray], list[str]]:
    """Builds the 24-layer FastConformer + joint.enc CoreML MLModel and tracks linear & depthwise ops.

    Given `enumerated`, the model takes any of those lengths (ct.EnumeratedShapes) instead of `t` alone, which
    is then the longest of them: one program and one copy of the weights for every bucket. The relative
    position table of a shorter bucket is the middle of the longest one's, cut out by the input length.

    `ln_guard` picks the layers whose five LayerNorms keep the x / max(0.25 * peak, 1) wrapper; the others
    emit the bare 1-op layer_norm and rely on the checkpoint's residual-stream gauge to stay under the
    accumulator limit.
    """
    ln_guard = LnGuard(ln_guard)
    if t < 1:
        raise ValueError(f"Bucket length t must be >= 1, got {t}")
    if enumerated is not None and (not enumerated or max(enumerated) != t or min(enumerated) < 1):
        raise ValueError(f"enumerated lengths {enumerated} must be >= 1 and have t = {t} as their longest")
    flexible = enumerated is not None
    in_t = get_new_symbol() if flexible else t
    pos_planar = planar_positions(t)
    zero_col = np.zeros((1, HEADS, t, 1), dtype=np.float16)
    last_axis_open = [False, False, False, True]
    i32 = lambda *values: np.array(values, dtype=np.int32)  # noqa: E731

    def channels(x, lo: int, hi: int, name: str):
        """Channels [lo, hi) of x at every time step."""
        if flexible:
            return mb.slice_by_index(x=x, begin=[0, lo, 0, 0], end=[1, hi, 1, 1], end_mask=last_axis_open, name=name)
        return mb.slice_by_index(x=x, begin=[0, lo, 0, 0], end=[1, hi, 1, t], name=name)

    def heads(x, name: str):
        return mb.reshape(x=x, shape=[1, HEADS, HEAD_DIM, -1 if flexible else t], name=name)
    axes_1 = np.array([1], dtype=np.int32)
    half = np.float16(0.5)

    linear_ops_f32: dict[str, np.ndarray] = {}
    dw_op_names: list[str] = []
    dw_restore_op_names: list[str] = []

    def layer_norm(x, prefix: str, name: str, guarded: bool):
        gamma = to_fp16_checked(
            np.asarray(weights[prefix + ".weight"], dtype=np.float32).reshape(-1),
            prefix + ".weight",
        )
        beta = to_fp16_checked(
            np.asarray(weights[prefix + ".bias"], dtype=np.float32).reshape(-1),
            prefix + ".bias",
        )
        if gamma.shape != (D_MODEL,) or beta.shape != (D_MODEL,):
            raise ValueError(f"{prefix}: expected LN weight/bias shape ({D_MODEL},), got {gamma.shape}/{beta.shape}")
        x_in = x
        if guarded:
            ax = mb.abs(x=x, name=f"{name}_abs")
            rmax = mb.reduce_max(x=ax, axes=[1], keep_dims=True, name=f"{name}_rmax")
            qpeak = mb.mul(x=rmax, y=np.float16(LN_PEAK_GUARD_SCALE), name=f"{name}_qpeak")
            scale = mb.maximum(x=qpeak, y=np.float16(LN_PEAK_GUARD_FLOOR), name=f"{name}_pmax")
            x_in = mb.real_div(x=x, y=scale, name=f"{name}_pdiv")
        return mb.layer_norm(x=x_in, axes=axes_1, gamma=gamma, beta=beta, epsilon=LN_EPS_F16, name=name)

    def conv1x1(x, w_f32: np.ndarray, b_f32: np.ndarray | None, name: str):
        base_2d = np.asarray(w_f32, dtype=np.float32).reshape(w_f32.shape[0], -1)
        if override_linear_ops is not None and name in override_linear_ops:
            cand = np.asarray(override_linear_ops[name], dtype=np.float32)
            if cand.ndim < 2 or cand.shape[0] != base_2d.shape[0] or cand.size != base_2d.size:
                raise ValueError(
                    f"{name}: override weight shape {cand.shape} incompatible with expected {base_2d.shape}"
                )
            eff_w = cand.reshape(base_2d.shape)
        else:
            eff_w = base_2d
        linear_ops_f32[name] = eff_w
        w = to_fp16_checked(eff_w.reshape(eff_w.shape[0], eff_w.shape[1], 1, 1), f"{name} weight")
        kwargs = dict(
            x=x,
            weight=w,
            pad_type="valid",
            strides=[1, 1],
            dilations=[1, 1],
            groups=1,
            name=name,
        )
        if b_f32 is not None:
            b_vec = np.asarray(b_f32, dtype=np.float32).reshape(-1)
            if b_vec.shape != (eff_w.shape[0],):
                raise ValueError(f"{name}: bias shape {b_vec.shape} != expected ({eff_w.shape[0]},)")
            kwargs["bias"] = to_fp16_checked(b_vec, f"{name} bias")
        return mb.conv(**kwargs)

    def sigmoid_op(x, name: str):
        if fast_ane:
            return mb.sigmoid(x=x, name=name)
        hx = mb.mul(x=x, y=half, name=f"{name}_hx")
        th = mb.tanh(x=hx, name=f"{name}_th")
        hth = mb.mul(x=th, y=half, name=f"{name}_hth")
        return mb.add(x=hth, y=half, name=name)

    def silu_op(x, name: str):
        if fast_ane:
            return mb.silu(x=x, name=name)
        return mb.mul(x=x, y=sigmoid_op(x, f"{name}_sig"), name=name)

    def encoder(x, attn_mask, valid_mask):
        if flexible:
            # The shapes of the relative shift, from the input length n: the n-long middle of the position table
            # ([t - n, t + n - 1)) and the reshapes [2n, n] and [n, 2n - 1].
            n = mb.slice_by_index(x=mb.shape(x=attn_mask, name="in_shape"), begin=[3], end=[4], name="n")
            n2 = mb.mul(x=n, y=np.int32(2), name="n2")
            n2m1 = mb.sub(x=n2, y=np.int32(1), name="n2m1")
            pos_begin = mb.concat(values=[i32(0, 0, 0), mb.sub(x=i32(t), y=n, name="pos_lo")], axis=0, name="pos_begin")
            pos_size = mb.concat(values=[i32(1, HEADS, HEAD_DIM), n2m1], axis=0, name="pos_size")
            shape_r1 = mb.concat(values=[i32(1, HEADS), n2, n], axis=0, name="bd_shape_r1")
            shape_r2 = mb.concat(values=[i32(1, HEADS), n, n2m1], axis=0, name="bd_shape_r2")
            bd_size = mb.concat(values=[i32(1, HEADS), n, n], axis=0, name="bd_size")
        for i in range(LAYERS):
            p = encoder_layer_prefix(i)
            guarded = ln_is_guarded(ln_guard, i)

            # 1. FF1 (Macaron 0.5 folded into ff1_down)
            h = layer_norm(x, p + "norm_feed_forward1", f"l{i}_ff1_ln", guarded)
            h = conv1x1(
                h,
                np.asarray(weights[p + "feed_forward1.linear1.weight"], dtype=np.float32),
                None,
                f"l{i}_ff1_up",
            )
            h = silu_op(h, f"l{i}_ff1_silu")
            h = conv1x1(
                h,
                np.asarray(weights[p + "feed_forward1.linear2.weight"], dtype=np.float32) * MACARON_PRE_SCALE,
                None,
                f"l{i}_ff1_down",
            )
            x = mb.add(x=x, y=h, name=f"l{i}_ff1_res")

            # 2. Transpose-free RelPos Multi-Head Attention [1, 8, 128, T]
            h = layer_norm(x, p + "norm_self_att", f"l{i}_att_ln", guarded)
            qkv_w = np.concatenate(
                [
                    np.asarray(weights[p + "self_attn.linear_q.weight"], dtype=np.float32),
                    np.asarray(weights[p + "self_attn.linear_k.weight"], dtype=np.float32),
                    np.asarray(weights[p + "self_attn.linear_v.weight"], dtype=np.float32),
                ],
                axis=0,
            )
            qkv = conv1x1(h, qkv_w, None, f"l{i}_qkv")
            q = heads(channels(qkv, 0, D_MODEL, f"l{i}_q_sl"), f"l{i}_q")
            k = heads(channels(qkv, D_MODEL, 2 * D_MODEL, f"l{i}_k_sl"), f"l{i}_k")
            v = heads(channels(qkv, 2 * D_MODEL, 3 * D_MODEL, f"l{i}_v_sl"), f"l{i}_v")

            bu = to_fp16_checked(
                np.asarray(weights[p + "self_attn.pos_bias_u"], dtype=np.float32).reshape(1, HEADS, HEAD_DIM, 1),
                f"l{i}_bu",
            )
            bv = to_fp16_checked(
                np.asarray(weights[p + "self_attn.pos_bias_v"], dtype=np.float32).reshape(1, HEADS, HEAD_DIM, 1),
                f"l{i}_bv",
            )
            q_u = mb.add(x=q, y=bu, name=f"l{i}_qu")
            q_v = mb.add(x=q, y=bv, name=f"l{i}_qv")

            ac_raw = mb.matmul(x=q_u, y=k, transpose_x=True, transpose_y=False, name=f"l{i}_ac_mm")
            ac = mb.mul(x=ac_raw, y=INV_SQRT_D_F16, name=f"l{i}_ac")

            pos_w_f32 = np.asarray(weights[p + "self_attn.linear_pos.weight"], dtype=np.float32)
            pos_proj = to_fp16_checked(
                (pos_w_f32 @ pos_planar).reshape(1, HEADS, HEAD_DIM, 2 * t - 1),
                f"l{i}_pos_proj",
            )
            if flexible:
                pos_n = mb.slice_by_size(x=pos_proj, begin=pos_begin, size=pos_size, name=f"l{i}_pos_n")
                bd_full = mb.matmul(x=q_v, y=pos_n, transpose_x=True, transpose_y=False, name=f"l{i}_bd_mm")
                bd_pad = mb.pad(x=bd_full, pad=[1, 0], mode="constant", constant_val=np.float16(0), name=f"l{i}_bd_pad")
                bd_r1 = mb.reshape(x=bd_pad, shape=shape_r1, name=f"l{i}_bd_r1")
                bd_s1 = mb.slice_by_index(
                    x=bd_r1, begin=[0, 0, 1, 0], end=[1, HEADS, 1, 1], end_mask=[False, False, True, True],
                    name=f"l{i}_bd_s1",
                )  # fmt: skip
                bd_r2 = mb.reshape(x=bd_s1, shape=shape_r2, name=f"l{i}_bd_r2")
                bd = mb.slice_by_size(x=bd_r2, begin=[0, 0, 0, 0], size=bd_size, name=f"l{i}_bd")
            else:
                bd_full = mb.matmul(x=q_v, y=pos_proj, transpose_x=True, transpose_y=False, name=f"l{i}_bd_mm")
                bd_pad = mb.concat(values=[zero_col, bd_full], axis=3, name=f"l{i}_bd_pad")
                bd_r1 = mb.reshape(x=bd_pad, shape=[1, HEADS, 2 * t, t], name=f"l{i}_bd_r1")
                bd_s1 = mb.slice_by_index(x=bd_r1, begin=[0, 0, 1, 0], end=[1, HEADS, 2 * t, t], name=f"l{i}_bd_s1")
                bd_r2 = mb.reshape(x=bd_s1, shape=[1, HEADS, t, 2 * t - 1], name=f"l{i}_bd_r2")
                bd = mb.slice_by_index(x=bd_r2, begin=[0, 0, 0, 0], end=[1, HEADS, t, t], name=f"l{i}_bd")

            scores = mb.add(x=mb.add(x=ac, y=bd, name=f"l{i}_acbd"), y=attn_mask, name=f"l{i}_scores")
            probs = mb.softmax(x=scores, axis=3, name=f"l{i}_sm")
            o = mb.matmul(x=v, y=probs, transpose_x=False, transpose_y=True, name=f"l{i}_o")
            o_flat = mb.reshape(x=o, shape=[1, D_MODEL, 1, -1 if flexible else t], name=f"l{i}_o_flat")
            att_out = conv1x1(
                o_flat,
                np.asarray(weights[p + "self_attn.linear_out.weight"], dtype=np.float32),
                None,
                f"l{i}_att_out",
            )
            x = mb.add(x=x, y=att_out, name=f"l{i}_att_res")

            # 3. Conformer Convolution Module (BatchNorm folded into depthwise conv)
            h = layer_norm(x, p + "norm_conv", f"l{i}_conv_ln", guarded)
            pw1 = conv1x1(
                h,
                np.asarray(weights[p + "conv.pointwise_conv1.weight"], dtype=np.float32),
                None,
                f"l{i}_pw1",
            )
            a = channels(pw1, 0, D_MODEL, f"l{i}_glu_a")
            b = channels(pw1, D_MODEL, 2 * D_MODEL, f"l{i}_glu_b")
            g = mb.mul(x=a, y=sigmoid_op(b, f"l{i}_glu_sig"), name=f"l{i}_glu")
            g_masked = mb.mul(x=g, y=valid_mask, name=f"l{i}_vmask")

            try:
                dw_w_f32, dw_b_f32 = fold_conformer_bn(
                    weights[p + "conv.batch_norm.weight"],
                    weights[p + "conv.batch_norm.bias"],
                    weights[p + "conv.batch_norm.running_mean"],
                    weights[p + "conv.batch_norm.running_var"],
                    np.asarray(weights[p + "conv.depthwise_conv.weight"]).reshape(D_MODEL, KERNEL),
                )
            except ValueError as err:
                raise ValueError(f"l{i}_dw: {err}") from err
            # Pre-scale high-L1 BN-folded channels by DW_CONV_PRESCALE inside fixed-point accum, undo it post-conv.
            # Sequential FP32 sum, as load_ane accumulates it, so both exporters scale the same channels.
            l1 = np.cumsum(np.abs(dw_w_f32), axis=1, dtype=np.float32)[:, -1]
            hot_ch = l1 > DW_CONV_L1_PRESCALE_THRESHOLD
            dw_post = np.ones((1, D_MODEL, 1, 1), dtype=np.float32)
            if np.any(hot_ch):
                dw_w_f32 = dw_w_f32.copy()
                dw_b_f32 = dw_b_f32.copy()
                dw_w_f32[hot_ch] *= np.float32(DW_CONV_PRESCALE)
                dw_b_f32[hot_ch] *= np.float32(DW_CONV_PRESCALE)
                dw_post[0, hot_ch, 0, 0] = 1.0 / DW_CONV_PRESCALE
            dw_w = to_fp16_checked(dw_w_f32.reshape(D_MODEL, 1, 1, KERNEL), f"l{i}_dw weight")
            dw_b = to_fp16_checked(dw_b_f32, f"l{i}_dw bias")
            dw_name = f"l{i}_dw"
            dw_op_names.append(dw_name)
            z = mb.conv(
                x=g_masked,
                weight=dw_w,
                bias=dw_b,
                pad_type="custom",
                pad=[0, 0, (KERNEL - 1) // 2, (KERNEL - 1) // 2],
                strides=[1, 1],
                dilations=[1, 1],
                groups=D_MODEL,
                name=dw_name,
            )
            if np.any(hot_ch):
                dw_restore_op_names.append(f"l{i}_dw_sc")
                z = mb.mul(x=z, y=dw_post.astype(np.float16), name=f"l{i}_dw_sc")
            z_act = silu_op(z, f"l{i}_dw_silu")
            conv_out = conv1x1(
                z_act,
                np.asarray(weights[p + "conv.pointwise_conv2.weight"], dtype=np.float32),
                None,
                f"l{i}_pw2",
            )
            x = mb.add(x=x, y=conv_out, name=f"l{i}_conv_res")

            # 4. FF2 (Macaron 0.5 folded into ff2_down)
            h = layer_norm(x, p + "norm_feed_forward2", f"l{i}_ff2_ln", guarded)
            h = conv1x1(
                h,
                np.asarray(weights[p + "feed_forward2.linear1.weight"], dtype=np.float32),
                None,
                f"l{i}_ff2_up",
            )
            h = silu_op(h, f"l{i}_ff2_silu")
            h = conv1x1(
                h,
                np.asarray(weights[p + "feed_forward2.linear2.weight"], dtype=np.float32) * MACARON_PRE_SCALE,
                None,
                f"l{i}_ff2_down",
            )
            x = mb.add(x=x, y=h, name=f"l{i}_ff2_res")

            # 5. Out norm
            x = layer_norm(x, p + "norm_out", f"l{i}_out_ln", guarded)

        enc_bias = (
            override_biases["joint.enc.bias"]
            if override_biases is not None and "joint.enc.bias" in override_biases
            else weights["joint.enc.bias"]
        )
        enc = conv1x1(
            x,
            np.asarray(weights["joint.enc.weight"], dtype=np.float32),
            np.asarray(enc_bias, dtype=np.float32),
            "enc",
        )
        return enc

    if flexible:
        # Core ML lets one input of a model enumerate its shapes, so the two masks ride along with the features
        # as channels d_model (attn_mask) and d_model + 1 (valid_mask) of the one input.
        @mb.program(
            input_specs=[mb.TensorSpec(shape=(1, D_MODEL + 2, 1, in_t), dtype=types.fp16)], opset_version=target
        )
        def prog(packed):
            return encoder(
                channels(packed, 0, D_MODEL, "x"),
                channels(packed, D_MODEL, D_MODEL + 1, "attn_mask"),
                channels(packed, D_MODEL + 1, D_MODEL + 2, "valid_mask"),
            )
    else:

        @mb.program(
            input_specs=[
                mb.TensorSpec(shape=(1, D_MODEL, 1, t), dtype=types.fp16),
                mb.TensorSpec(shape=(1, 1, 1, t), dtype=types.fp16),
                mb.TensorSpec(shape=(1, 1, 1, t), dtype=types.fp16),
            ],
            opset_version=target,
        )
        def prog(x, attn_mask, valid_mask):
            return encoder(x, attn_mask, valid_mask)

    if override_linear_ops is not None:
        unknown = sorted(set(override_linear_ops) - set(linear_ops_f32))
        if unknown:
            raise ValueError(f"override_linear_ops contains unknown op(s): {unknown}")
    if override_biases is not None:
        unknown_biases = sorted(set(override_biases) - {"joint.enc.bias"})
        if unknown_biases:
            raise ValueError(f"override_biases contains unsupported bias key(s): {unknown_biases}")

    mlmodel = convert_fp16_program(prog, target, enumerated=enumerated)
    expected = dict.fromkeys(dw_op_names, "conv") | dict.fromkeys(dw_restore_op_names, "mul")
    converted = depthwise_prescale_ops(mlmodel, dw_op_names)
    if converted != expected:
        raise RuntimeError(f"coremltools rewrote prescaled depthwise ops: expected {expected}, got {converted}")
    return mlmodel, linear_ops_f32, dw_op_names


def _is_pre_palettized_q4(w_f32: np.ndarray, *, group_size: int = 32, n_centroids: int = 16) -> bool:
    """Returns True when every `group_size`-row block already has <= `n_centroids` unique FP16 values."""
    w = np.asarray(w_f32, dtype=np.float32).reshape(w_f32.shape[0], -1)
    out_c = w.shape[0]
    if out_c == 0 or (out_c % group_size) != 0:
        return False
    w_f16 = w.astype(np.float16)
    for r0 in range(0, out_c, group_size):
        if np.unique(w_f16[r0 : r0 + group_size]).size > n_centroids:
            return False
    return True


def _exact_q4_lut_fn(group_weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extracts a zero-loss 16-entry FP16 LUT and uint8 indices from a pre-palettized weight group."""
    flat = group_weight.reshape(-1)
    uniq, inv = np.unique(flat, return_inverse=True)
    if uniq.size > 16:
        raise ValueError(f"Expected <= 16 unique values per group, got {uniq.size}")
    lut = np.empty(16, dtype=group_weight.dtype)
    lut[: uniq.size] = uniq
    if uniq.size < 16:
        lut[uniq.size :] = uniq[-1] if uniq.size > 0 else group_weight.dtype.type(0)
    return lut, inv.astype(np.uint8)


def compress_model(
    mlmodel: ct.models.MLModel,
    precision: str,
    linear_ops_f32: dict[str, np.ndarray],
    dw_op_names: list[str],
    q8_outliers: set[str],
    q4_outliers: set[str],
    *,
    weight_threshold: int = 2048,
) -> ct.models.MLModel:
    compressed = _compress_weights(
        mlmodel, precision, linear_ops_f32, dw_op_names, q8_outliers, q4_outliers, weight_threshold
    )
    before = depthwise_prescale_ops(mlmodel, dw_op_names)
    after = depthwise_prescale_ops(compressed, dw_op_names)
    if after != before:
        raise RuntimeError(f"compression rewrote prescaled depthwise ops: expected {before}, got {after}")
    return compressed


def _reset_palettize_pool() -> None:
    """Clears coremltools 9.0's closed _compress_pool between multi-bucket palettization runs."""
    try:
        from coremltools.optimize.coreml._quantization_passes import palettize_weights as _pw_pass
    except ImportError as err:
        print(
            f"warning: could not import coremltools palettize_weights to reset _compress_pool: {err}",
            file=sys.stderr,
        )
        return
    if not hasattr(_pw_pass, "_compress_pool"):
        print("warning: coremltools palettize_weights has no _compress_pool attribute", file=sys.stderr)
        return
    pool = _pw_pass._compress_pool
    if pool is not None:
        pool.close()
    _pw_pass._compress_pool = None


def _compress_weights(
    mlmodel: ct.models.MLModel,
    precision: str,
    linear_ops_f32: dict[str, np.ndarray],
    dw_op_names: list[str],
    q8_outliers: set[str],
    q4_outliers: set[str],
    weight_threshold: int,
) -> ct.models.MLModel:
    if precision == "q8":
        op_name_configs: dict[str, ct.optimize.coreml.OpLinearQuantizerConfig | None] = {
            dw: None for dw in dw_op_names
        }
        for op_name in q8_outliers:
            op_name_configs[op_name] = None
        cfg = ct.optimize.coreml.OptimizationConfig(
            global_config=ct.optimize.coreml.OpLinearQuantizerConfig(
                mode="linear_symmetric",
                dtype="int8",
                granularity="per_channel",
                weight_threshold=weight_threshold,
            ),
            op_type_configs=FP16_CONST_OP_TYPES,
            op_name_configs=op_name_configs,
        )
        return apply_weight_compression(mlmodel, "compression::linear_quantize_weights", cfg)

    if precision == "q4":
        workers = min(os.cpu_count() or 4, 8)
        op_pal_configs: dict[str, ct.optimize.coreml.OpPalettizerConfig | None] = {dw: None for dw in dw_op_names}
        # FP16-kept ops (q8 outliers) are too sensitive for INT8, let alone a 16-entry LUT: exclude them as well.
        for op_name in q4_outliers | q8_outliers:
            op_pal_configs[op_name] = None
        # Pre-palettized ops (e.g. from GPTQ q4) already have <= 16 exact FP16 centroids per 32-row group;
        # extract their exact LUTs directly instead of re-running k-means to guarantee zero unintended LUT loss.
        for op_name, w_mat in linear_ops_f32.items():
            if op_name in op_pal_configs:
                continue
            if _is_pre_palettized_q4(w_mat, group_size=32, n_centroids=16):
                op_pal_configs[op_name] = ct.optimize.coreml.OpPalettizerConfig(
                    mode="custom",
                    lut_function=_exact_q4_lut_fn,
                    granularity="per_grouped_channel",
                    group_size=32,
                    weight_threshold=weight_threshold,
                )
        pal_cfg = ct.optimize.coreml.OptimizationConfig(
            global_config=ct.optimize.coreml.OpPalettizerConfig(
                nbits=4,
                mode="kmeans",
                granularity="per_grouped_channel",
                group_size=32,
                num_kmeans_workers=workers,
                weight_threshold=weight_threshold,
            ),
            op_type_configs=FP16_CONST_OP_TYPES,
            op_name_configs=op_pal_configs,
        )
        # coremltools 9.0 closes _compress_pool at end of pass without resetting to None, breaking multi-bucket export.
        _reset_palettize_pool()
        try:
            palettized = apply_weight_compression(mlmodel, "compression::palettize_weights", pal_cfg)
        finally:
            _reset_palettize_pool()
        # Promote q4-outlier layers to q8 (or fp16 if also a q8 outlier) rather than leaving large fp16 blobs.
        q8_promote = {
            op_name: ct.optimize.coreml.OpLinearQuantizerConfig(
                mode="linear_symmetric",
                dtype="int8",
                granularity="per_channel",
                weight_threshold=weight_threshold,
            )
            for op_name in q4_outliers
            if op_name not in q8_outliers
        }
        if q8_promote:
            q8_cfg = ct.optimize.coreml.OptimizationConfig(global_config=None, op_name_configs=q8_promote)
            palettized = apply_weight_compression(palettized, "compression::linear_quantize_weights", q8_cfg)
        return palettized

    raise ValueError(f"unsupported precision: {precision}")


def inspect_compute_plan(mlmodelc_dir: Path) -> dict:
    plan = ct.models.compute_plan.MLComputePlan.load_from_path(
        str(mlmodelc_dir),
        compute_units=ct.ComputeUnit.CPU_AND_NE,
    )
    program = plan.model_structure.program
    if program is None or "main" not in program.functions:
        raise RuntimeError(f"{mlmodelc_dir}: missing main MLProgram function")

    stats = {"total_ops": 0, "ane_ops": 0, "cpu_ops": 0, "gpu_ops": 0, "non_ane_ops": []}

    def walk_block(block) -> None:
        for op in block.operations:
            usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
            if usage is not None:
                stats["total_ops"] += 1
                dev = type(usage.preferred_compute_device).__name__
                if dev == "MLNeuralEngineComputeDevice":
                    stats["ane_ops"] += 1
                elif dev == "MLCPUComputeDevice":
                    stats["cpu_ops"] += 1
                    stats["non_ane_ops"].append({"op": op.operator_name, "device": "CPU"})
                elif dev == "MLGPUComputeDevice":
                    stats["gpu_ops"] += 1
                    stats["non_ane_ops"].append({"op": op.operator_name, "device": "GPU"})
                else:
                    stats["non_ane_ops"].append({"op": op.operator_name, "device": dev})
            for sub in getattr(op, "blocks", ()):
                walk_block(sub)

    walk_block(program.functions["main"].block)
    return stats


def dir_size_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def main() -> None:
    ap = argparse.ArgumentParser(description="Export Parakeet TDT 0.6B v3 CoreML ANE encoder bundles")
    ap.add_argument(
        "--model",
        default=str(default_model_dir()),
        help="Input Parakeet directory containing model.safetensors and tokenizer.vocab",
    )
    ap.add_argument(
        "--out",
        default=None,
        help="Output directory (default: <model>/coreml_<precision>)",
    )
    ap.add_argument("--precision", choices=["q8", "q4"], default="q8")
    ap.add_argument(
        "--q4-policy",
        choices=[p.value for p in Q4Policy],
        default=Q4Policy.LEGACY.value,
        help=(
            "q4 promotion policy (--precision q4 only): legacy keeps L{0,22,23}+enc in Q8/FP16; "
            "hybrid also protects L{1,2} and all attention/conv projections, keeping 4-bit LUTs on L3..L21 ff1/ff2"
        ),
    )
    ap.add_argument(
        "--fast-ane",
        action="store_true",
        help="Use native 1-op ANE hardware LUTs (mb.sigmoid / mb.silu) instead of tanh-based accurate subgraphs",
    )
    guard_group = ap.add_mutually_exclusive_group()
    guard_group.add_argument(
        "--unguarded-ln",
        action="store_true",
        help=(
            "Emit native 1-op mb.layer_norm without the peak-guard reduce_max/real_div wrapper in all 24 layers "
            "(needs a checkpoint whose residual gauge bounds every layer, min_alpha_l0=None)"
        ),
    )
    guard_group.add_argument(
        "--guard-l0-only",
        action="store_true",
        help=(
            "Keep the peak guard on layer 0's five LayerNorms only and emit 1-op mb.layer_norm in L1..L23 "
            "(for checkpoints from `ane-weights fix --balance-residual` with the default layer-0 clamp)"
        ),
    )
    ap.add_argument(
        "--gptq",
        action="store_true",
        help="Run activation-covariance (Sigma_X) sequential GPTQ before CoreML compression (q4/q8)",
    )
    ap.add_argument(
        "--calibrate-head",
        action="store_true",
        help="After --gptq, run bounded CMA-ES + breath-subspace head recalibration against quantized encoder outputs",
    )
    ap.add_argument(
        "--cache-dir",
        default=None,
        help="Cache directory holding neural_tts_train/ for --calibrate-head (default: platform ane-dictate cache)",
    )
    ap.add_argument(
        "--calib-seed",
        type=int,
        default=20261205,
        help="Random seed for --calibrate-head",
    )
    ap.add_argument(
        "--head-calib-mode",
        choices=["global", "full"],
        default="global",
        help=(
            "global: 8 global head DOFs (enc/pred scale + blank + 5 durations); "
            "full: + control pieces (default: global)"
        ),
    )
    ap.add_argument(
        "--calib-dir",
        default=None,
        help="Directory with manifest.json / .wav tree, path to manifest.json, or target dir to synthesize clips",
    )
    ap.add_argument(
        "--calib-clips",
        nargs="*",
        default=None,
        help="Explicit list of WAV calibration clip paths for GPTQ",
    )
    ap.add_argument(
        "--from-pipeline",
        default=None,
        help="Export the verified final/ checkpoint of an `ane-weights pipeline` output directory (checks ok=true)",
    )
    ap.add_argument(
        "--allow-pipeline-stage",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    ap.add_argument(
        "--no-compile",
        action="store_true",
        help="Write .mlpackage only; skip coremlcompiler & MLComputePlan",
    )
    ap.add_argument(
        "--gptq-quiet-stride",
        type=int,
        default=0,
        help="Append -52 dBFS quiet copies of every Nth GPTQ calibration clip (0 disables)",
    )
    ap.add_argument(
        "--buckets",
        choices=["shared", "separate"],
        default="shared",
        help=(
            "shared: one encoder.mlmodelc taking T=32 or T=112 (EnumeratedShapes), the weights on disk once; "
            "separate: encoder_t32 and encoder_t112 with a copy of the weights each, as earlier releases load"
        ),
    )
    args = ap.parse_args()

    if args.gptq and args.precision not in ("q4", "q8"):
        sys.exit("--gptq requires --precision q4 or q8")
    if args.q4_policy != Q4Policy.LEGACY.value and args.precision != "q4":
        sys.exit("--q4-policy requires --precision q4")
    if args.gptq_quiet_stride < 0:
        sys.exit("--gptq-quiet-stride must be >= 0")
    if args.calibrate_head and not args.gptq:
        sys.exit("--calibrate-head requires --gptq")
    if args.unguarded_ln:
        ln_guard = LnGuard.NONE
    elif args.guard_l0_only:
        ln_guard = LnGuard.L0_ONLY
    else:
        ln_guard = LnGuard.ALL

    from ane_weights.pipeline import DirtySourceError

    try:
        model_dir, safetensors_path, pipeline_head_calibrated = resolve_export_source(
            model=args.model,
            from_pipeline=args.from_pipeline,
            allow_pipeline_stage=args.allow_pipeline_stage,
        )
    except (FileNotFoundError, ValueError, DirtySourceError) as err:
        sys.exit(str(err))
    out_dir = Path(os.path.expanduser(args.out)).resolve() if args.out else model_dir / f"coreml_{args.precision}"

    vocab_path = model_dir / "tokenizer.vocab"
    if not safetensors_path.is_file():
        sys.exit(f"missing {safetensors_path}")
    if not vocab_path.is_file():
        sys.exit(f"missing {vocab_path}")

    calib_dir = Path(os.path.expanduser(args.calib_dir)).resolve() if args.calib_dir else None
    calib_clips = [Path(os.path.expanduser(p)).resolve() for p in args.calib_clips] if args.calib_clips else None
    if calib_clips:
        missing = [str(p) for p in calib_clips if not p.is_file()]
        if missing:
            sys.exit(f"missing --calib-clips path(s): {', '.join(missing)}")

    out_dir.mkdir(parents=True, exist_ok=True)
    target = ct.target.iOS18 if args.precision == "q4" else ct.target.iOS17

    t_start = time.time()
    print(f"Loading encoder weights from {safetensors_path} ...")
    weights = load_encoder_weights(safetensors_path)

    cpu_head_path = out_dir / "cpu_head.safetensors"
    dst_vocab = out_dir / "tokenizer.vocab"
    if dst_vocab.resolve() != vocab_path.resolve():
        shutil.copy2(vocab_path, dst_vocab)

    # Precompute outlier sets once from the original FP32 weights.
    q8_outliers, q4_outliers = compute_outlier_sets(weights, args.precision, q4_policy=args.q4_policy)
    if args.precision == "q4":
        print(
            f"q4 outlier protection ({args.q4_policy}): {len(q4_outliers)} ops promoted "
            f"({len(q4_outliers - q8_outliers)} q8, {len(q4_outliers & q8_outliers)} fp16)"
        )
    elif args.precision == "q8":
        print(f"q8 outlier protection: {len(q8_outliers)} / 193 ops kept in fp16")

    override_linear_ops: dict[str, np.ndarray] | None = None
    override_biases: dict[str, np.ndarray] | None = None
    head_calib_report: dict[str, object] | None = None
    if args.gptq:
        from ane_weights.gptq import (
            calibrate_head_for_quantized_encoder,
            load_calibration_clips,
            run_sequential_parakeet_gptq,
        )
        from ane_weights.safetensors_io import load_safetensors_numpy, load_vocab

        clips = load_calibration_clips(
            calib_dir=calib_dir,
            calib_clips=calib_clips,
            allow_tts_synthesis=(calib_dir is None and calib_clips is None),
        )
        print(f"Loaded {len(clips)} calibration clips for sequential GPTQ ({args.precision}) ...")
        full_weights = load_safetensors_numpy(safetensors_path)
        override_linear_ops, override_biases = run_sequential_parakeet_gptq(
            full_weights,
            clips,
            args.precision,
            q8_outliers=q8_outliers,
            q4_outliers=q4_outliers,
            ane_ln=ln_guard,
            return_biases=True,
            quiet_calib_stride=args.gptq_quiet_stride,
        )
        if args.calibrate_head:
            pieces = load_vocab(model_dir)
            cache_dir = Path(os.path.expanduser(args.cache_dir)).resolve() if args.cache_dir else None
            print(f"Recalibrating TDT head against {args.precision}-GPTQ encoder activations ...")
            cal_weights, override_linear_ops, override_biases, head_calib_report = (
                calibrate_head_for_quantized_encoder(
                    full_weights,
                    override_linear_ops,
                    override_biases,
                    clips,
                    pieces,
                    args.precision,
                    q8_outliers=q8_outliers,
                    q4_outliers=q4_outliers,
                    cache_dir=cache_dir,
                    ane_ln=ln_guard,
                    head_mode=args.head_calib_mode,
                    seed=args.calib_seed,
                )
            )
            n_cpu = write_cpu_head_tensors(cal_weights, cpu_head_path)
            print(
                f"Wrote calibrated {cpu_head_path} ({n_cpu} F16 tensors, "
                f"{cpu_head_path.stat().st_size / 1e6:.1f} MB, "
                f"breath_committed={head_calib_report['breath_committed']}, "
                f"head_cma_committed={head_calib_report['head_cma_committed']})"
            )
        elif should_apply_hybrid_q4_head_gauge(
            precision=args.precision,
            q4_policy=args.q4_policy,
            calibrate_head=args.calibrate_head,
            pipeline_head_calibrated=pipeline_head_calibrated,
        ):
            pieces = load_vocab(model_dir)
            gauged = apply_hybrid_q4_gptq_head_gauge(full_weights, pieces=pieces)
            n_cpu = write_cpu_head_tensors(gauged, cpu_head_path)
            print(
                f"Wrote hybrid-q4 calibrated {cpu_head_path} ({n_cpu} F16 tensors, "
                f"{cpu_head_path.stat().st_size / 1e6:.1f} MB)"
            )
        else:
            n_cpu = write_cpu_head(safetensors_path, cpu_head_path)
            print(f"Wrote {cpu_head_path} ({n_cpu} F16 tensors, {cpu_head_path.stat().st_size / 1e6:.1f} MB)")
    else:
        n_cpu = write_cpu_head(safetensors_path, cpu_head_path)
        print(f"Wrote {cpu_head_path} ({n_cpu} F16 tensors, {cpu_head_path.stat().st_size / 1e6:.1f} MB)")

    plan_report: dict[str, object] = {}
    if head_calib_report is not None:
        plan_report["head_calibration"] = head_calib_report

    # (file stem, longest length, the lengths one model takes or None for that length alone)
    separate: list[tuple[str, int, tuple[int, ...] | None]] = [(f"encoder_t{t}", t, None) for t in BUCKETS]
    shared: list[tuple[str, int, tuple[int, ...] | None]] = [(SHARED_STEM, max(BUCKETS), BUCKETS)]
    models, unused = (shared, separate) if args.buckets == "shared" else (separate, shared)
    if args.buckets == "shared" and not all(planar_positions_nested(t, max(BUCKETS)) for t in BUCKETS):
        raise AssertionError(f"the position tables of {BUCKETS} are not nested in the longest one")

    for stem, t, enumerated in models:
        print(
            f"Building MIL program {stem} (target={target.name}, precision={args.precision}, "
            f"fast_ane={args.fast_ane}, ln_guard={ln_guard.value}, gptq={args.gptq}) ..."
        )
        mlmodel, linear_ops_f32, dw_op_names = build_encoder_model(
            weights,
            t,
            target,
            fast_ane=args.fast_ane,
            ln_guard=ln_guard,
            override_linear_ops=override_linear_ops,
            override_biases=override_biases,
            enumerated=enumerated,
        )

        mlmodel = compress_model(mlmodel, args.precision, linear_ops_f32, dw_op_names, q8_outliers, q4_outliers)

        pkg_path = out_dir / f"{stem}.mlpackage"
        if pkg_path.exists():
            shutil.rmtree(pkg_path)
        mlmodel.save(str(pkg_path))
        print(f"Saved {pkg_path} ({dir_size_bytes(pkg_path) / 1e6:.1f} MB)")

        if not args.no_compile:
            mlc_path = out_dir / f"{stem}.mlmodelc"
            if mlc_path.exists():
                shutil.rmtree(mlc_path)
            t_c = time.time()
            subprocess.run(["xcrun", "coremlcompiler", "compile", str(pkg_path), str(out_dir)], check=True)
            compile_s = time.time() - t_c
            stats = inspect_compute_plan(mlc_path)
            stats["compile_s"] = round(compile_s, 3)
            stats["size_bytes"] = dir_size_bytes(mlc_path)
            stats["fast_ane"] = bool(args.fast_ane)
            stats["ln_guard"] = ln_guard.value
            stats["gptq"] = bool(args.gptq)
            plan_report[stem] = stats
            print(
                f"Compiled {mlc_path} in {compile_s:.2f}s ({stats['size_bytes'] / 1e6:.1f} MB) | "
                f"MLComputePlan: {stats['ane_ops']}/{stats['total_ops']} ANE, "
                f"{stats['cpu_ops']} CPU, {stats['gpu_ops']} GPU"
            )

    stale = [f"{stem}{ext}" for stem, _, _ in unused for ext in (".mlpackage", ".mlmodelc")]
    stale = [name for name in stale if (out_dir / name).exists()]
    if stale:
        print(f"note: {out_dir} also holds {', '.join(stale)} of an earlier export; delete what you do not load")

    if plan_report:
        plan_report["fast_ane"] = bool(args.fast_ane)
        plan_report["ln_guard"] = ln_guard.value
        plan_report["gptq"] = bool(args.gptq)
        if args.precision == "q4":
            plan_report["q4_policy"] = args.q4_policy
        report_path = out_dir / "plan_report.json"
        report_path.write_text(json.dumps(plan_report, indent=2) + "\n")
        print(f"Wrote {report_path}")
    manifest_files: dict[str, dict[str, object]] = {}
    for fpath in sorted(
        p
        for p in out_dir.rglob("*")
        if p.is_file() and p.name != "bundle_manifest.json" and ".mlpackage" not in p.parts
    ):
        rel = fpath.relative_to(out_dir).as_posix()
        h = hashlib.sha256()
        with fpath.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        manifest_files[rel] = {"bytes": fpath.stat().st_size, "sha256": h.hexdigest()}
    bundle_manifest = {
        "schema_version": 1,
        "model_family": "parakeet",
        "model_type": "parakeet_tdt",
        "precision": args.precision,
        "encoder_layout": "shared_enumerated" if args.buckets == "shared" else "dual_bucket",
        "stages": 1,
        "buckets": list(BUCKETS),
        "head_file": "cpu_head.safetensors",
        "vocab_file": "tokenizer.vocab",
        "files": manifest_files,
    }
    (out_dir / "bundle_manifest.json").write_text(json.dumps(bundle_manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Done in {time.time() - t_start:.1f}s -> {out_dir}")


if __name__ == "__main__":
    main()
