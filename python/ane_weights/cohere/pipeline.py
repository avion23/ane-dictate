"""Repeatable, mechanically gated Cohere Transcribe 2.0 weight-fixing & export pipeline (`ane-weights cohere-pipeline`).

Drives an explicit, introspectable FSM from an immutable `model.stock.safetensors` checkpoint through:
  1. Clean stock verification (`inspect_cohere_checkpoint`)
  2. Control-token vitality (norm floor + unused `<|spltoken*|>` centroid cosine) and data-driven 3-tier
     `FP16`/`Q8`/`W4_LUT` outlier/kurtosis/rank-1 protection planning (`build_encoder_q4_protection_plan`)
  3. Staged CoreML ANE export enforcing exact `cpu_head_v2` allowlist, 100% ANE placement (`cpu_ops == 0`),
     and hard iOS Jetsam byte ceilings (`<= 1,280 MiB` for `q4`, `<= 2,400 MiB` for `q8`)
  4. Optional paired quality (`eval quality` + `eval compare --gate`) and daemon latency (`bench/latency.py --baseline`)
     non-inferiority gates
  5. Atomic promotion to `--out` ONLY when every requested gate passes (existing bundle stays untouched on failure).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import mmap
import os
import re
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from types import ModuleType
from typing import Any, BinaryIO

import numpy as np

from ane_weights.cohere.baseline import inspect_cohere_checkpoint
from ane_weights.cohere.hf_bundle import (
    BUNDLE_MANIFEST_SCHEMA_VERSION,
    find_untracked_bundle_files,
    is_safe_manifest_rel_path,
    is_valid_sha256_hex,
    load_strict_json_object,
)
from ane_weights.cohere.spec import (
    COHERE_ENCODER_MIL_LINEAR_SUFFIXES,
    COHERE_SPECIAL_EMBED_OVERRIDE_TOKENS,
    COHERE_SUPPORTED_LANGUAGES,
    PW2_DOWN_GAUGE,
    SWIGLU_DOWN_GAUGE,
    CohereConfig,
    DecoderQ4Policy,
    PrecisionTier,
    ane_rmsnorm_exponent_gauge,
    build_encoder_q4_protection_plan,
    cohere_ane_residual_scale,
    cpu_head_schema_for_policy,
    decoder_q4_policy_for_schema,
    estimate_bundle_footprint_bytes,
    expected_cpu_head_keys_for_policy,
    plan_runtime_ane_stages,
    resolve_decoder_q4_policy,
    resolve_encoder_op_fp8_scales,
    validate_bundle_jetsam_budget,
    validate_control_token_vitality,
    validate_encoder_op_precision_tiers,
    validate_matrix8_control_token_vitality,
)
from ane_weights.eval import compare as eval_compare
from ane_weights.mil_audit import (
    MIL_FUNC_HEADER_RE,
    MIL_FUNC_RETURN_RE,
    MIL_NAME_RE,
    MIL_SCALAR_RE,
    decode_milblob_tensor,
    index_milblob_v2,
    mil_arg_vars,
    mil_blob_args,
    parse_mil_float,
    parse_mil_functions,
    verify_milblob_binding,
)
from ane_weights.safetensors_io import (
    DERIVED_META_KEY,
    SOURCE_SHA_META_KEY,
    STAGE_META_KEY,
    STOCK_SAFETENSORS_NAME,
    decode_safetensors_f32_bytes,
    load_fp8_scales_safetensors,
    read_safetensors_header,
    resolve_stock_safetensors_path,
    sha256_file,
)

CLI_DESCRIPTION = (
    "Repeatable gated Cohere 2.0 audit, 3-tier ANE CoreML export, Jetsam & quality/latency promotion"
)
EXPORT_SCRIPT_PATH = Path(__file__).resolve().parents[3] / "export" / "cohere_coreml.py"
BENCH_SCRIPT_PATH = Path(__file__).resolve().parents[3] / "bench" / "latency.py"


class CoherePipelineState(StrEnum):
    """Explicit lifecycle states of `ane-weights cohere-pipeline`."""

    IDLE = "idle"
    STOCK_VERIFIED = "stock_verified"
    AUDITED = "audited"
    EXPORTED = "exported"
    GATED_PASS = "gated_pass"
    ROLLED_BACK = "rolled_back"
    FAILED = "failed"


class CoherePipelineEvent(StrEnum):
    """Input events driving `cohere_pipeline_step`."""

    START = "start"
    STOCK_OK = "stock_ok"
    AUDIT_OK = "audit_ok"
    DRY_RUN_DONE = "dry_run_done"
    EXPORT_OK = "export_ok"
    EVAL_SKIPPED = "eval_skipped"
    GATES_PASSED = "gates_passed"
    GATES_FAILED = "gates_failed"
    ERROR = "error"


class CoherePipelineEffect(StrEnum):
    """Side-effect tokens emitted by the pure FSM transition function."""

    INSPECT_STOCK = "inspect_stock"
    RUN_VITALITY_AND_OUTLIER_AUDIT = "run_vitality_and_outlier_audit"
    RUN_COREML_EXPORT = "run_coreml_export"
    RUN_EVAL_AND_BENCH_GATES = "run_eval_and_bench_gates"
    PROMOTE_STAGED_BUNDLE = "promote_staged_bundle"
    DISCARD_STAGED_BUNDLE = "discard_staged_bundle"
    NONE = "none"


def cohere_pipeline_step(
    state: CoherePipelineState,
    event: CoherePipelineEvent,
) -> tuple[CoherePipelineState, CoherePipelineEffect]:
    """Pure exhaustive state transition function for the Cohere export/promotion pipeline."""
    match (state, event):
        case (CoherePipelineState.IDLE, CoherePipelineEvent.START):
            return CoherePipelineState.IDLE, CoherePipelineEffect.INSPECT_STOCK
        case (CoherePipelineState.IDLE, CoherePipelineEvent.STOCK_OK):
            return CoherePipelineState.STOCK_VERIFIED, CoherePipelineEffect.RUN_VITALITY_AND_OUTLIER_AUDIT
        case (CoherePipelineState.STOCK_VERIFIED, CoherePipelineEvent.AUDIT_OK):
            return CoherePipelineState.AUDITED, CoherePipelineEffect.RUN_COREML_EXPORT
        case (CoherePipelineState.STOCK_VERIFIED, CoherePipelineEvent.DRY_RUN_DONE):
            return CoherePipelineState.GATED_PASS, CoherePipelineEffect.NONE
        case (CoherePipelineState.AUDITED, CoherePipelineEvent.EXPORT_OK):
            return CoherePipelineState.EXPORTED, CoherePipelineEffect.RUN_EVAL_AND_BENCH_GATES
        case (CoherePipelineState.AUDITED, CoherePipelineEvent.DRY_RUN_DONE):
            return CoherePipelineState.GATED_PASS, CoherePipelineEffect.NONE
        case (CoherePipelineState.EXPORTED, CoherePipelineEvent.EVAL_SKIPPED):
            return CoherePipelineState.GATED_PASS, CoherePipelineEffect.PROMOTE_STAGED_BUNDLE
        case (CoherePipelineState.EXPORTED, CoherePipelineEvent.GATES_PASSED):
            return CoherePipelineState.GATED_PASS, CoherePipelineEffect.PROMOTE_STAGED_BUNDLE
        case (CoherePipelineState.EXPORTED, CoherePipelineEvent.GATES_FAILED):
            return CoherePipelineState.ROLLED_BACK, CoherePipelineEffect.DISCARD_STAGED_BUNDLE
        case (_, CoherePipelineEvent.ERROR):
            return CoherePipelineState.FAILED, CoherePipelineEffect.DISCARD_STAGED_BUNDLE
        case (
            CoherePipelineState.IDLE
            | CoherePipelineState.STOCK_VERIFIED
            | CoherePipelineState.AUDITED
            | CoherePipelineState.EXPORTED
            | CoherePipelineState.GATED_PASS
            | CoherePipelineState.ROLLED_BACK
            | CoherePipelineState.FAILED,
            CoherePipelineEvent.START
            | CoherePipelineEvent.STOCK_OK
            | CoherePipelineEvent.AUDIT_OK
            | CoherePipelineEvent.DRY_RUN_DONE
            | CoherePipelineEvent.EXPORT_OK
            | CoherePipelineEvent.EVAL_SKIPPED
            | CoherePipelineEvent.GATES_PASSED
            | CoherePipelineEvent.GATES_FAILED,
        ):
            return state, CoherePipelineEffect.NONE


@dataclass(frozen=True)
class CoherePipelineSnapshot:
    """Immutable introspection snapshot of `CoherePipelineFSM`."""

    state: CoherePipelineState
    last_event: CoherePipelineEvent | None
    last_effect: CoherePipelineEffect
    transitions: int
    trace: tuple[str, ...]


class CoherePipelineFSM:
    """Introspectable single-owner FSM tracking every pipeline transition deterministically."""

    def __init__(self) -> None:
        self._state = CoherePipelineState.IDLE
        self._last_event: CoherePipelineEvent | None = None
        self._last_effect = CoherePipelineEffect.NONE
        self._transitions = 0
        self._trace: list[str] = []

    def dispatch(self, event: CoherePipelineEvent) -> CoherePipelineEffect:
        prev = self._state
        nxt, eff = cohere_pipeline_step(prev, event)
        self._state = nxt
        self._last_event = event
        self._last_effect = eff
        self._transitions += 1
        self._trace.append(f"{prev.value} --[{event.value}]--> {nxt.value} ({eff.value})")
        return eff

    def snapshot(self) -> CoherePipelineSnapshot:
        return CoherePipelineSnapshot(
            state=self._state,
            last_event=self._last_event,
            last_effect=self._last_effect,
            transitions=self._transitions,
            trace=tuple(self._trace),
        )


class CoherePipelineSubcommand(StrEnum):
    """Optional subcommands under `ane-weights cohere-pipeline`."""

    VERIFY = "verify"


_MIL_PARAM_RE = re.compile(r"tensor<(?P<dtype>\w+),\s*\[(?P<shape>[^\]]*)\]>\s+(?P<name>\w+)")
_MIL_MULTI_OUT_STMT_RE = re.compile(
    r"^\s*\(?(?P<lhs>(?:(?:tensor<[^>]+>|\w+)\s+\w+\s*,\s*)+(?:tensor<[^>]+>|\w+)\s+\w+)\)?\s*=\s*"
    r"(?P<op>\w+)\((?P<args>.*)\)\[(?P<attrs>.*)\];\s*$"
)
_MIL_LHS_VAR_RE = re.compile(r"(?:tensor<[^>]+>|\w+)\s+(?P<var>\w+)")


def _augment_multi_output_mil_statements(
    mil_path: Path,
    functions: dict[
        str, tuple[str, dict[str, tuple[str, str, str, str]], dict[str, tuple[str, str, str, str]], str | None]
    ],
) -> None:
    """Registers multi-output MIL tuple ops (e.g. `mb.split`) skipped by single-LHS `parse_mil_functions`."""
    cur_name: str | None = None
    with mil_path.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.rstrip("\r\n")
            if "func" in line and (hm := MIL_FUNC_HEADER_RE.match(line)) is not None:
                cur_name = hm.group("name")
                continue
            if "->" in line and MIL_FUNC_RETURN_RE.match(line) is not None:
                cur_name = None
                continue
            if cur_name is None or "=" not in line or "," not in line:
                continue
            mm = _MIL_MULTI_OUT_STMT_RE.match(line)
            if mm is None:
                continue
            out_vars = [vm.group("var") for vm in _MIL_LHS_VAR_RE.finditer(mm.group("lhs"))]
            if len(out_vars) < 2:
                continue
            op, args, attrs = mm.group("op", "args", "attrs")
            nm = MIL_NAME_RE.search(attrs) if "name" in attrs else None
            op_name = nm.group(1) if nm is not None else out_vars[0]
            _, ops_by_name, vars_by_name, _ = functions[cur_name]
            if op_name in ops_by_name or any(v in vars_by_name for v in out_vars):
                raise ValueError(f"{mil_path}: duplicate multi-output MIL definition {op_name!r} in func {cur_name!r}")
            ops_by_name[op_name] = (op, out_vars[0], args, attrs)
            for v in out_vars:
                vars_by_name[v] = (op, op_name, args, attrs)
_SINGLE_STAGE_ENC_RE = re.compile(r"^encoder_t(?P<cap>\d+)\.mlmodelc$")
_MULTI_STAGE_ENC_RE = re.compile(r"^encoder_s(?P<stage>\d+)_t(?P<cap>\d+)\.mlmodelc$")
_MULTIFUNC_SINGLE_ENC_RE = re.compile(r"^encoder\.mlmodelc$")
_MULTIFUNC_MULTI_ENC_RE = re.compile(r"^encoder_s(?P<stage>\d+)\.mlmodelc$")
_MIL_FUNC_BUCKET_RE = re.compile(r"^t(?P<cap>\d+)$")
_COHERE_MIL_RMSNORM_SITES: tuple[str, ...] = ("n1", "na", "nc", "n2")
_BYTE_PIECE_RE = re.compile(r"^<0x([0-9A-Fa-f]{2})>$")
_STANDALONE_MAX_WER_PCT: float = 25.0


def current_rss_high_water_bytes(*, who: int = resource.RUSAGE_SELF) -> int:
    """Process RSS high-water mark (`ru_maxrss`) in bytes (macOS reports bytes; Linux reports KiB)."""
    raw = int(resource.getrusage(who).ru_maxrss)
    return raw if sys.platform == "darwin" else raw * 1024


class _RssStageTracker:
    """Tracks and logs `ru_maxrss` high-water marks across pipeline stages so RAM spikes surface immediately."""

    def __init__(self, *, tag: str, t_start: float | None = None, log: bool = True) -> None:
        self._tag = tag
        self._t_start = time.time() if t_start is None else t_start
        self._log = log
        self._stages: list[dict[str, Any]] = []

    def mark(self, stage: str) -> dict[str, Any]:
        self_bytes = current_rss_high_water_bytes(who=resource.RUSAGE_SELF)
        child_bytes = current_rss_high_water_bytes(who=resource.RUSAGE_CHILDREN)
        entry = {
            "stage": stage,
            "elapsed_s": round(time.time() - self._t_start, 3),
            "ru_maxrss_bytes": self_bytes,
            "ru_maxrss_mib": round(self_bytes / (1024 * 1024), 1),
            "children_maxrss_bytes": child_bytes,
            "children_maxrss_mib": round(child_bytes / (1024 * 1024), 1),
        }
        self._stages.append(entry)
        if self._log:
            print(
                f"[{self._tag}][rss] stage={stage} ru_maxrss={entry['ru_maxrss_mib']:.1f} MiB "
                f"(children={entry['children_maxrss_mib']:.1f} MiB) elapsed={entry['elapsed_s']:.2f}s",
                flush=True,
            )
        return entry

    def summary(self) -> dict[str, Any]:
        peak_self = max((int(s["ru_maxrss_bytes"]) for s in self._stages), default=current_rss_high_water_bytes())
        peak_child = max(
            (int(s["children_maxrss_bytes"]) for s in self._stages),
            default=current_rss_high_water_bytes(who=resource.RUSAGE_CHILDREN),
        )
        return {
            "peak_rss_bytes": peak_self,
            "peak_rss_mib": round(peak_self / (1024 * 1024), 1),
            "peak_children_rss_bytes": peak_child,
            "peak_children_rss_mib": round(peak_child / (1024 * 1024), 1),
            "stages": list(self._stages),
        }


class _StreamingSafetensorsF32(Mapping[str, np.ndarray]):
    """Zero-mmap, reusable-buffer single-tensor `Mapping[str, np.ndarray]` over a safetensors checkpoint.

    Reads only header metadata on open; each ``weights[key]`` fills one reusable scratch ``bytearray`` via
    ``readinto`` (avoiding both 4+ GiB ``mmap`` page-table ``ru_maxrss`` growth on macOS and 3.9 GiB of per-tensor
    ``bytes`` allocations), bounding Step 2 peak RSS to O(largest single op) (~40-64 MiB).
    """

    def __init__(self, path: Path) -> None:
        self._path = Path(path)
        header, data_offset = read_safetensors_header(self._path)
        file_size = self._path.stat().st_size
        self._data_offset = data_offset
        self._entries: dict[str, tuple[str, tuple[int, ...], int, int]] = {}
        for key, info in header.items():
            if key == "__metadata__":
                continue
            dtype = str(info["dtype"])
            if dtype == "I64":
                continue
            shape = tuple(int(d) for d in info["shape"])
            s, e = int(info["data_offsets"][0]), int(info["data_offsets"][1])
            if s < 0 or e < s or data_offset + e > file_size:
                raise ValueError(f"{self._path}: invalid data_offsets [{s}, {e}] for tensor {key}")
            self._entries[key] = (dtype, shape, s, e)
        self._raw_file: BinaryIO | None = None
        self._buf = bytearray()

    def __enter__(self) -> _StreamingSafetensorsF32:
        self._raw_file = self._path.open("rb")
        return self

    def __exit__(self, *_exc: object) -> None:
        self._buf = bytearray()
        if self._raw_file is not None:
            self._raw_file.close()
            self._raw_file = None

    def __len__(self) -> int:
        return len(self._entries)

    def __iter__(self) -> Iterator[str]:
        return iter(self._entries)

    def __contains__(self, key: object) -> bool:
        return key in self._entries

    def __getitem__(self, key: str) -> np.ndarray:
        if self._raw_file is None:
            raise RuntimeError("_StreamingSafetensorsF32 must be entered as a context manager before reading tensors")
        dtype, shape, s, e = self._entries[key]
        n_bytes = e - s
        if len(self._buf) < n_bytes:
            self._buf = bytearray(n_bytes)
        self._raw_file.seek(self._data_offset + s)
        with memoryview(self._buf)[:n_bytes] as slice_mv:
            got = self._raw_file.readinto(slice_mv)
            if got != n_bytes:
                raise ValueError(f"{self._path}: short read ({got}/{n_bytes} B) for tensor {key}")
            return decode_safetensors_f32_bytes(slice_mv, dtype, shape, key=key)


def _config_from_cohere_vocab(vocab: Mapping[str, Any]) -> CohereConfig:
    if vocab.get("model_type") != "cohere_asr_v2":
        raise ValueError(f"Expected cohere_vocab.json model_type 'cohere_asr_v2', got {vocab.get('model_type')!r}")
    enc_layers = int(vocab["enc_layers"])
    enc_hidden = int(vocab["enc_hidden"])
    base = CohereConfig.cohere_2b()
    default_enc_ffn = base.enc_ffn if enc_hidden == base.enc_hidden else 3 * enc_hidden
    return CohereConfig(
        enc_hidden=enc_hidden,
        enc_layers=enc_layers,
        enc_heads=int(vocab["enc_heads"]),
        enc_ffn=int(vocab.get("enc_ffn", default_enc_ffn)),
        conv_kernel=int(vocab.get("conv_kernel", base.conv_kernel)),
        subsampling_factor=int(vocab.get("subsampling_factor", base.subsampling_factor)),
        subsampling_channels=int(vocab.get("subsampling_channels", base.subsampling_channels)),
        mel_bins=int(vocab.get("mel_bins", base.mel_bins)),
        ffn_residual_scale=float(vocab.get("ffn_residual_scale", base.ffn_residual_scale)),
        rms_norm_eps=float(vocab.get("rms_norm_eps", base.rms_norm_eps)),
        rope_theta=float(vocab.get("rope_theta", base.rope_theta)),
        dec_vocab=int(vocab["dec_vocab"]),
        dec_hidden=int(vocab["dec_hidden"]),
        dec_layers=int(vocab["dec_layers"]),
        dec_q_heads=int(vocab["dec_q_heads"]),
        dec_kv_heads=int(vocab["dec_kv_heads"]),
        dec_head_dim=int(vocab["dec_head_dim"]),
        dec_ffn=int(vocab["dec_ffn"]),
        ctc_layer=base.ctc_layer,
        ctc_vocab=base.ctc_vocab,
        wb_layer=base.wb_layer,
        wb_hidden=base.wb_hidden,
        wb_kernel=base.wb_kernel,
        wb_dilations=base.wb_dilations,
        residual_stream_scale=float(vocab.get("residual_stream_scale", base.residual_stream_scale)),
    )


def _audit_cohere_cpu_head_v2(
    head_path: Path,
    cfg: CohereConfig,
    control_ids: Mapping[str, int],
    pieces: Sequence[str],
) -> dict[str, Any]:
    """Audits `cpu_head.safetensors` v2 allowlist, schema, dtypes, shapes, finiteness, and control-token vitality."""
    if not head_path.is_file():
        raise FileNotFoundError(f"Missing {head_path}")
    header, data_offset = read_safetensors_header(head_path)
    meta = header.get("__metadata__")
    if not isinstance(meta, dict):
        raise ValueError(f"{head_path}: missing CPU head metadata")

    schema_version = meta.get("schema_version")
    try:
        dec_policy = decoder_q4_policy_for_schema(str(schema_version))
    except ValueError as exc:
        raise ValueError(f"{head_path}: {exc}") from exc
    if meta.get("model_family") != "cohere_asr_v2":
        raise ValueError(f"{head_path}: expected model_family='cohere_asr_v2', got {meta.get('model_family')!r}")
    _, expected_qfmt = cpu_head_schema_for_policy(dec_policy)
    if meta.get("quant_format") != expected_qfmt:
        raise ValueError(
            f"{head_path}: expected quant_format={expected_qfmt!r}, got {meta.get('quant_format')!r}"
        )
    expected_res_scale = cohere_ane_residual_scale(cfg)
    raw_res_scale = meta.get("ane_residual_scale")
    if raw_res_scale is None or not math.isclose(float(raw_res_scale), expected_res_scale, rel_tol=0.0, abs_tol=1e-6):
        raise ValueError(
            f"{head_path}: ane_residual_scale={raw_res_scale!r}, expected {expected_res_scale}"
        )

    actual_keys = frozenset(k for k in header if k != "__metadata__")
    expected_keys = expected_cpu_head_keys_for_policy(cfg, dec_policy)
    if actual_keys != expected_keys:
        extra = sorted(actual_keys - expected_keys)
        missing = sorted(expected_keys - actual_keys)
        raise ValueError(
            f"{head_path}: {schema_version} allowlist FAILED (extra={extra[:5]}, missing={missing[:5]})"
        )

    # Dtype & shape checks on every tensor in the allowlist.
    hidden = cfg.dec_hidden
    q = cfg.dec_q_heads * cfg.dec_head_dim
    kv = cfg.dec_kv_heads * cfg.dec_head_dim
    layer_dims = {
        "self.qkv": (q + 2 * kv, hidden),
        "self.o": (hidden, q),
        "cross.q": (q, hidden),
        "cross.kv": (2 * q, cfg.enc_hidden),
        "cross.o": (hidden, q),
        "ffn.gu": (2 * cfg.dec_ffn, hidden),
        "ffn.down": (hidden, cfg.dec_ffn),
    }
    decoder_shapes: dict[str, tuple[int, ...]] = {
        "self_norm": (hidden,),
        "cross_norm": (hidden,),
        "ffn_norm": (hidden,),
        **{f"{site}.{key}": (cfg.dec_head_dim,) for site in ("self", "cross") for key in ("qn", "kn")},
    }
    for site, (rows, cols) in layer_dims.items():
        use_q4_site = dec_policy is DecoderQ4Policy.ALL or (
            dec_policy is DecoderQ4Policy.KEEP_FFN_DOWN_I8 and site != "ffn.down"
        )
        if use_q4_site:
            decoder_shapes[f"{site}.q4"] = (rows, cols // 2)
            decoder_shapes[f"{site}.s4"] = (rows, cols // 64)
        else:
            decoder_shapes[f"{site}.q"] = (rows, cols)
    matrix8_bases: set[str] = set()
    matrix4_bases: set[str] = set()
    for key in sorted(actual_keys):
        info = header[key]
        dtype = str(info["dtype"])
        shape = tuple(int(d) for d in info["shape"])
        expected_shape = decoder_shapes.get(key.split(".", 2)[-1]) if key.startswith("dec.") else None
        if expected_shape is not None and shape != expected_shape:
            raise ValueError(f"{head_path}: {key} shape {shape} != expected {expected_shape}")
        if key.endswith(".q4"):
            if dtype != "U8" or len(shape) != 2 or shape[1] % 32 != 0:
                raise ValueError(
                    f"{head_path}: Matrix4 {key} must be 2D U8 with packed C/2 % 32 == 0, got {dtype} {shape}"
                )
            matrix4_bases.add(key[:-3])
        elif key.endswith(".s4"):
            if dtype != "F16" or len(shape) != 2:
                raise ValueError(f"{head_path}: Matrix4 scale {key} must be 2D F16, got {dtype} {shape}")
        elif key.endswith(".q"):
            if dtype != "I8" or len(shape) != 2 or shape[1] % 16 != 0:
                raise ValueError(f"{head_path}: Matrix8 {key} must be 2D I8 with C%16==0, got {dtype} {shape}")
            matrix8_bases.add(key[:-2])
        elif key.endswith(".scale"):
            if dtype != "F32" or len(shape) != 1:
                raise ValueError(f"{head_path}: Matrix8 scale {key} must be 1D F32, got {dtype} {shape}")
        elif key == "dec.embed_special.ids":
            if dtype != "U16" or len(shape) != 1:
                raise ValueError(f"{head_path}: {key} must be 1D U16, got {dtype} {shape}")
        elif key == "dec.embed_special.vecs":
            if dtype != "F32" or len(shape) != 2 or shape[1] != cfg.dec_hidden:
                raise ValueError(
                    f"{head_path}: {key} must be F32 [K, {cfg.dec_hidden}], got {dtype} {shape}"
                )
        elif key in ("sub.pw1.w", "sub.pw2.w", "sub.out.w"):
            if dtype != "F16":
                raise ValueError(f"{head_path}: {key} must be F16, got {dtype}")
        else:
            if dtype != "F32":
                raise ValueError(f"{head_path}: {key} must be F32, got {dtype}")

    for base in sorted(matrix8_bases):
        q_shape = tuple(int(d) for d in header[base + ".q"]["shape"])
        s_shape = tuple(int(d) for d in header[base + ".scale"]["shape"])
        if s_shape != (q_shape[0],):
            raise ValueError(f"{head_path}: Matrix8 shape mismatch {base}.q={q_shape} vs .scale={s_shape}")
    for base in sorted(matrix4_bases):
        q4_shape = tuple(int(d) for d in header[base + ".q4"]["shape"])
        s4_shape = tuple(int(d) for d in header[base + ".s4"]["shape"])
        if s4_shape != (q4_shape[0], q4_shape[1] // 32):
            raise ValueError(f"{head_path}: Matrix4 shape mismatch {base}.q4={q4_shape} vs .s4={s4_shape}")

    lm_q_shape = tuple(int(d) for d in header["dec.lm_head.q"]["shape"])
    if lm_q_shape != (cfg.dec_vocab, cfg.dec_hidden):
        raise ValueError(
            f"{head_path}: dec.lm_head.q shape {lm_q_shape} != expected {(cfg.dec_vocab, cfg.dec_hidden)}"
        )
    sp_ids_shape = tuple(int(d) for d in header["dec.embed_special.ids"]["shape"])
    sp_vecs_shape = tuple(int(d) for d in header["dec.embed_special.vecs"]["shape"])
    if sp_vecs_shape[0] != sp_ids_shape[0]:
        raise ValueError(
            f"{head_path}: dec.embed_special ids/vecs row mismatch {sp_ids_shape} vs {sp_vecs_shape}"
        )

    # Stream-verify finiteness of every F16/F32 tensor and verify control-token vitality via mmap.
    with head_path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        file_size = len(mm)
        for key in sorted(actual_keys):
            info = header[key]
            dtype = str(info["dtype"])
            s, e = int(info["data_offsets"][0]), int(info["data_offsets"][1])
            if s < 0 or e < s or data_offset + e > file_size:
                raise ValueError(f"{head_path}: invalid data_offsets [{s}, {e}] for {key}")
            if dtype == "F32":
                arr = np.frombuffer(mm, dtype="<f4", count=(e - s) // 4, offset=data_offset + s)
                ok = bool(np.all(np.isfinite(arr)))
                del arr
                if not ok:
                    raise ValueError(f"{head_path}: non-finite F32 values in {key}")
            elif dtype == "F16":
                arr = np.frombuffer(mm, dtype="<f2", count=(e - s) // 2, offset=data_offset + s)
                ok = bool(np.all(np.isfinite(arr)))
                del arr
                if not ok:
                    raise ValueError(f"{head_path}: non-finite F16 values in {key}")

        def read_tensor_view(name: str, np_dtype: str) -> np.ndarray:
            info = header[name]
            s, e = int(info["data_offsets"][0]), int(info["data_offsets"][1])
            shape = tuple(int(d) for d in info["shape"])
            return np.frombuffer(
                mm, dtype=np_dtype, count=(e - s) // np.dtype(np_dtype).itemsize, offset=data_offset + s
            ).reshape(shape)

        special_ids: np.ndarray | None = None
        special_vecs: np.ndarray | None = None
        lm_q: np.ndarray | None = None
        lm_scale: np.ndarray | None = None
        try:
            special_ids = read_tensor_view("dec.embed_special.ids", "<u2")
            special_vecs = read_tensor_view("dec.embed_special.vecs", "<f4")
            lm_q = read_tensor_view("dec.lm_head.q", "<i1")
            lm_scale = read_tensor_view("dec.lm_head.scale", "<f4")

            for base in sorted(matrix8_bases):
                if base == "dec.lm_head":
                    mq, ms = lm_q, lm_scale
                else:
                    q_info = header[base + ".q"]
                    s_info = header[base + ".scale"]
                    qs, qe = int(q_info["data_offsets"][0]), int(q_info["data_offsets"][1])
                    ss, se = int(s_info["data_offsets"][0]), int(s_info["data_offsets"][1])
                    mq = np.frombuffer(mm, dtype="<i1", count=(qe - qs), offset=data_offset + qs).reshape(
                        tuple(int(d) for d in q_info["shape"])
                    )
                    ms = np.frombuffer(mm, dtype="<f4", count=(se - ss) // 4, offset=data_offset + ss).reshape(
                        tuple(int(d) for d in s_info["shape"])
                    )
                err_msg: str | None = None
                if np.any(ms < 0.0):
                    err_msg = f"{head_path}: Matrix8 {base}.scale contains negative scale ({float(np.min(ms)):.6g})"
                elif np.any(mq == -128):
                    err_msg = f"{head_path}: Matrix8 {base}.q contains forbidden int8 code -128"
                else:
                    zero_rows = ms == 0.0
                    if np.any(zero_rows) and np.any(mq[zero_rows] != 0):
                        err_msg = f"{head_path}: Matrix8 {base}.q has non-zero codes in zero-scale row(s)"
                del mq, ms
                if err_msg is not None:
                    raise ValueError(err_msg)

            for base in sorted(matrix4_bases):
                q4_info = header[base + ".q4"]
                s4_info = header[base + ".s4"]
                qs, qe = int(q4_info["data_offsets"][0]), int(q4_info["data_offsets"][1])
                ss, se = int(s4_info["data_offsets"][0]), int(s4_info["data_offsets"][1])
                q4_shape = tuple(int(d) for d in q4_info["shape"])
                s4_shape = tuple(int(d) for d in s4_info["shape"])
                mq4 = np.frombuffer(mm, dtype=np.uint8, count=(qe - qs), offset=data_offset + qs).reshape(
                    q4_shape[0], s4_shape[1], 32
                )
                ms4 = np.frombuffer(mm, dtype="<f2", count=(se - ss) // 2, offset=data_offset + ss).reshape(s4_shape)
                err_msg4: str | None = None
                if np.any(ms4 < 0.0):
                    err_msg4 = f"{head_path}: Matrix4 {base}.s4 contains negative scale ({float(np.min(ms4)):.6g})"
                elif np.any((mq4 & np.uint8(0x0F)) == 0) or np.any((mq4 >> np.uint8(4)) == 0):
                    err_msg4 = f"{head_path}: Matrix4 {base}.q4 contains forbidden nibble 0 (signed -8)"
                else:
                    zero_blks = ms4 == 0.0
                    if np.any(zero_blks) and np.any(mq4[zero_blks] != np.uint8(0x88)):
                        err_msg4 = f"{head_path}: Matrix4 {base}.q4 has non-zero codes in zero-scale block(s)"
                del mq4, ms4
                if err_msg4 is not None:
                    raise ValueError(err_msg4)

            if np.any(special_ids >= cfg.dec_vocab):
                raise ValueError(f"{head_path}: dec.embed_special.ids contains out-of-range id >= {cfg.dec_vocab}")
            if np.any(special_ids[1:] <= special_ids[:-1]):
                raise ValueError(f"{head_path}: dec.embed_special.ids must be strictly increasing")
            special_id_set = {int(i) for i in special_ids.tolist()}
            required_override_ids = {
                tok: int(control_ids[tok]) for tok in COHERE_SPECIAL_EMBED_OVERRIDE_TOKENS if tok in control_ids
            }
            missing_overrides = sorted(tok for tok, tid in required_override_ids.items() if tid not in special_id_set)
            if missing_overrides:
                raise ValueError(
                    f"{head_path}: dec.embed_special.ids missing required control tokens: {missing_overrides}"
                )

            # Verify special override rows and full-vocab vitality directly from mmap views (0 full-vocab FP32 copy).
            emb_sp = lm_q[special_ids].astype(np.float32) * lm_scale[special_ids, None]
            max_override_err = 0.0
            for row_idx, tid in enumerate(special_ids.tolist()):
                diff = float(np.max(np.abs(special_vecs[row_idx] - emb_sp[row_idx])))
                max_override_err = max(max_override_err, diff)
                bound = 0.52 * float(lm_scale[tid]) + 1e-5
                if diff > bound:
                    raise ValueError(
                        f"{head_path}: dec.embed_special.vecs row for token id {tid} diverges from Matrix8 dec.lm_head "
                        f"(max_abs={diff:.6f} > quant_bound={bound:.6f})"
                    )
            del emb_sp
            special_override_count = int(special_ids.size)
            vitality = validate_matrix8_control_token_vitality(
                lm_q, lm_scale, special_ids, special_vecs, control_ids, pieces=pieces
            )
        finally:
            special_ids = None
            special_vecs = None
            lm_q = None
            lm_scale = None

    cpu_head_audit: dict[str, Any] = {
        "bytes": head_path.stat().st_size,
        "schema_version": meta["schema_version"],
        "quant_format": meta["quant_format"],
        "ane_residual_scale": expected_res_scale,
        "tensor_count": len(actual_keys),
        "matrix8_count": len(matrix8_bases),
        "matrix4_count": len(matrix4_bases),
        "special_override_count": special_override_count,
        "max_special_override_q_err": round(max_override_err, 6),
        "vitality": vitality,
    }
    for prov_key in (DERIVED_META_KEY, SOURCE_SHA_META_KEY, STAGE_META_KEY):
        if prov_key in meta:
            cpu_head_audit[prov_key] = str(meta[prov_key])
    return cpu_head_audit


def _audit_cohere_mlmodelc_stage(
    mlmodelc_dir: Path,
    cfg: CohereConfig,
    *,
    layer_start: int,
    layer_end: int,
    t_cap: int,
    is_last_stage: bool,
    function_name: str = "main",
    allow_legacy_ungauged: bool = False,
    _stage_cache: dict[Path, tuple[dict[str, Any], dict[int, tuple[int, int, int, int]], int]] | None = None,
) -> dict[str, Any]:
    """Audits one compiled Cohere `.mlmodelc` stage directly from `model.mil` + `weights/weight.bin`."""
    mil_path = mlmodelc_dir / "model.mil"
    blob_path = mlmodelc_dir / "weights" / "weight.bin"
    if not mil_path.is_file():
        raise FileNotFoundError(f"Missing {mil_path}")
    if not blob_path.is_file():
        raise FileNotFoundError(f"Missing {blob_path}")

    stage_label = mlmodelc_dir.name if function_name == "main" else f"{mlmodelc_dir.name}[{function_name}]"
    cached_stage = _stage_cache.get(mlmodelc_dir) if _stage_cache is not None else None
    if cached_stage is not None:
        functions, cached_records, cached_size_bytes = cached_stage
    else:
        functions = parse_mil_functions(mil_path)
        _augment_multi_output_mil_statements(mil_path, functions)
        cached_records = None
        cached_size_bytes = None
    if function_name not in functions:
        raise ValueError(f"{stage_label}: missing `func {function_name}(...)` signature in model.mil")
    params_str, ops_by_name, vars_by_name, ret_var = functions[function_name]
    params: dict[str, tuple[str, tuple[int, ...]]] = {}
    for pm in _MIL_PARAM_RE.finditer(params_str):
        shape = tuple(int(s.strip()) for s in pm.group("shape").split(",") if s.strip())
        params[pm.group("name")] = (pm.group("dtype"), shape)
    expected_params = {
        "x": ("fp16", (1, cfg.enc_hidden, 1, t_cap)),
        "attn_mask": ("fp16", (1, 1, 1, t_cap)),
        "valid_mask": ("fp16", (1, 1, 1, t_cap)),
    }
    for pname, (pdtype, pshape) in expected_params.items():
        if params.get(pname) != (pdtype, pshape):
            raise ValueError(
                f"{stage_label}: input {pname!r} is {params.get(pname)}, expected {(pdtype, pshape)}"
            )
    _, lifted_eps = ane_rmsnorm_exponent_gauge(cfg.rms_norm_eps, cohere_ane_residual_scale(cfg))
    expected_eps = float(np.float16(max(lifted_eps, 9.536743e-7)))
    expected_inv_gauge = float(np.float16(1.0 / SWIGLU_DOWN_GAUGE))
    expected_inv_pw2_gauge = float(np.float16(1.0 / PW2_DOWN_GAUGE))
    expect_peak_guard = cfg.enc_layers >= 48

    op_tiers: dict[str, PrecisionTier] = {}
    verified_linear_weight_vars: set[str] = set()
    verified_blob_bindings: set[tuple[str, tuple[int, ...], int]] = set()
    tier_counts = {tier.value: 0 for tier in PrecisionTier}
    peak_guarded_rms_norms = 0
    total_rms_norms = 0
    swiglu_gauged_ops = 0
    pw2_gauged_ops = 0

    with blob_path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        records = cached_records if cached_records is not None else index_milblob_v2(mm, blob_path)

        def check_blob(
            blobs: Mapping[str, tuple[str, tuple[int, ...], int]],
            key: str,
            what: str,
            expected_dtypes: tuple[str, ...],
        ) -> tuple[str, tuple[int, ...], int]:
            if key not in blobs:
                raise ValueError(f"{mlmodelc_dir.name}: {what} missing direct BLOBFILE arg {key!r}")
            dtype, shape, off = blobs[key]
            if dtype not in expected_dtypes:
                raise ValueError(f"{mlmodelc_dir.name}: {what}.{key} dtype {dtype!r} not in {expected_dtypes}")
            b_sig = (dtype, shape, off)
            if b_sig not in verified_blob_bindings:
                verify_milblob_binding(records, dtype, shape, off, f"{mlmodelc_dir.name}: {what}.{key}")
                verified_blob_bindings.add(b_sig)
            return dtype, shape, off

        def check_scalar_const(var_name: str | None, what: str) -> float:
            if var_name not in vars_by_name or vars_by_name[var_name][0] != "const":
                raise ValueError(f"{mlmodelc_dir.name}: {what} missing scalar const")
            c_attrs = vars_by_name[var_name][3]
            sm = MIL_SCALAR_RE.search(c_attrs)
            if sm is not None:
                val = parse_mil_float(sm.group("val"))
                if not math.isfinite(val):
                    raise ValueError(f"{mlmodelc_dir.name}: {what} has non-finite scalar {sm.group('val')!r}")
                return val
            c_blobs = mil_blob_args(c_attrs)
            if "val" in c_blobs:
                _, c_shape, c_off = check_blob(c_blobs, "val", what, ("fp16", "fp32"))
                arr = decode_milblob_tensor(mm, records, c_off, c_shape).reshape(-1)
                if arr.size != 1 or not math.isfinite(float(arr[0])):
                    raise ValueError(f"{mlmodelc_dir.name}: {what} scalar BLOBFILE is not single finite value")
                return float(arr[0])
            raise ValueError(f"{mlmodelc_dir.name}: {what} has unparseable scalar const")

        def check_rmsnorm(prefix: str) -> None:
            nonlocal peak_guarded_rms_norms, total_rms_norms
            total_rms_norms += 1
            x2_name = f"{prefix}_x2"
            eps_name = f"{prefix}_eps"
            out_name = f"{prefix}_out"
            for req in (x2_name, eps_name, out_name):
                if req not in ops_by_name:
                    raise ValueError(f"{mlmodelc_dir.name}: missing RMSNorm op {req}")
            scaled_name = f"{prefix}_scaled"
            guard_name = f"{prefix}_guard"
            has_guard = (
                guard_name in ops_by_name
                and ops_by_name[guard_name][0] == "maximum"
                and scaled_name in ops_by_name
                and ops_by_name[scaled_name][0] == "real_div"
            )
            if has_guard:
                x2_args = mil_arg_vars(ops_by_name[x2_name][2])
                if x2_args.get("x") != ops_by_name[scaled_name][1]:
                    raise ValueError(f"{mlmodelc_dir.name}: {x2_name} does not consume {scaled_name}")
                peak_guarded_rms_norms += 1
            elif expect_peak_guard:
                raise ValueError(
                    f"{mlmodelc_dir.name}: 48L RMSNorm {prefix} missing peak-guard ({guard_name}/{scaled_name})"
                )

            eps_args = mil_arg_vars(ops_by_name[eps_name][2])
            eps_val = check_scalar_const(eps_args.get("y"), f"{eps_name} epsilon")
            if not math.isfinite(eps_val) or abs(eps_val - expected_eps) > 1e-7:
                raise ValueError(
                    f"{mlmodelc_dir.name}: {eps_name} epsilon={eps_val:g}, expected {expected_eps:g}"
                )

            out_args = mil_arg_vars(ops_by_name[out_name][2])
            gamma_var = out_args.get("y")
            if gamma_var not in vars_by_name or vars_by_name[gamma_var][0] != "const":
                raise ValueError(f"{mlmodelc_dir.name}: {out_name} missing const gamma weight")
            _, g_shape, _ = check_blob(mil_blob_args(vars_by_name[gamma_var][3]), "val", f"{prefix}.gamma", ("fp16",))
            if g_shape != (1, cfg.enc_hidden, 1, 1):
                raise ValueError(f"{mlmodelc_dir.name}: {prefix}.gamma shape {g_shape} != (1, {cfg.enc_hidden}, 1, 1)")

        for l_idx in range(layer_start, layer_end):
            for site in _COHERE_MIL_RMSNORM_SITES:
                check_rmsnorm(f"l{l_idx}_{site}")

            for suffix in COHERE_ENCODER_MIL_LINEAR_SUFFIXES:
                op_name = f"l{l_idx}_{suffix}"
                if op_name not in ops_by_name or ops_by_name[op_name][0] != "conv":
                    raise ValueError(f"{mlmodelc_dir.name}: missing linear conv op {op_name}")
                conv_args = mil_arg_vars(ops_by_name[op_name][2])
                w_var = conv_args.get("weight")
                if w_var not in vars_by_name:
                    raise ValueError(f"{mlmodelc_dir.name}: {op_name} references unknown weight var {w_var!r}")
                prod_op, _, prod_args, prod_attrs = vars_by_name[w_var]
                if prod_op == "const":
                    check_blob(mil_blob_args(prod_attrs), "val", f"{op_name}.weight", ("fp16",))
                    tier = PrecisionTier.FP16
                elif prod_op == "constexpr_blockwise_shift_scale":
                    blobs = mil_blob_args(prod_args + ", " + prod_attrs)
                    _, d_shape, d_off = check_blob(blobs, "data", f"{op_name}.weight", ("int8",))
                    _, s_shape, s_off = check_blob(blobs, "scale", f"{op_name}.weight", ("fp16",))
                    if "offset" in blobs:
                        raise ValueError(
                            f"{mlmodelc_dir.name}: {op_name} uses asymmetric offset Q8 (must be symmetric)"
                        )
                    if not d_shape or s_shape[0] != d_shape[0] or math.prod(s_shape[1:]) != 1:
                        raise ValueError(
                            f"{mlmodelc_dir.name}: {op_name} Q8 scale shape {s_shape} incompatible with data {d_shape}"
                        )
                    q8_scales = decode_milblob_tensor(mm, records, s_off, s_shape).reshape(-1)
                    if not np.all(np.isfinite(q8_scales)) or np.any(q8_scales < 0.0):
                        raise ValueError(f"{mlmodelc_dir.name}: {op_name} has negative or non-finite Q8 scale")
                    if np.any(q8_scales == 0.0):
                        q8_data = decode_milblob_tensor(mm, records, d_off, d_shape).reshape(d_shape[0], -1)
                        if np.any(q8_data[q8_scales == 0.0] != 0):
                            raise ValueError(f"{mlmodelc_dir.name}: {op_name} has non-zero Q8 codes under zero scale")
                    tier = PrecisionTier.Q8_CHANNEL
                elif prod_op == "constexpr_lut_to_dense":
                    blobs = mil_blob_args(prod_args + ", " + prod_attrs)
                    check_blob(blobs, "indices", f"{op_name}.weight", ("uint4", "int4"))
                    check_blob(blobs, "lut", f"{op_name}.weight", ("fp16",))
                    tier = PrecisionTier.W4_LUT
                else:
                    raise ValueError(
                        f"{mlmodelc_dir.name}: {op_name} uses disallowed weight producer {prod_op!r} "
                        "(causes ANE CPU fallback)"
                    )
                if "bias" in conv_args:
                    b_var = conv_args["bias"]
                    if b_var not in vars_by_name or vars_by_name[b_var][0] != "const":
                        raise ValueError(f"{mlmodelc_dir.name}: {op_name} bias must be const")
                    check_blob(mil_blob_args(vars_by_name[b_var][3]), "val", f"{op_name}.bias", ("fp16",))
                op_tiers[op_name] = tier
                verified_linear_weight_vars.add(w_var)
                tier_counts[tier.value] += 1

            def is_dynamic_var(v_name: str | None) -> bool:
                return bool(v_name) and (
                    v_name in params or (v_name in vars_by_name and vars_by_name[v_name][0] != "const")
                )

            # Verify SwiGLU down-projection intermediate gauge (`u * 1/16` -> `mid` -> `down`).
            for ff_tag in ("ff1", "ff2"):
                ug_name = f"l{l_idx}_{ff_tag}_u_gauge"
                mid_name = f"l{l_idx}_{ff_tag}_mid"
                down_name = f"l{l_idx}_{ff_tag}_down"
                has_ug_op = ug_name in ops_by_name
                has_mid_op = mid_name in ops_by_name
                if has_ug_op != has_mid_op:
                    raise ValueError(
                        f"{mlmodelc_dir.name}: SwiGLU {down_name} has partial gauge chain "
                        f"({ug_name}={has_ug_op}, {mid_name}={has_mid_op})"
                    )
                if not has_ug_op:
                    if not allow_legacy_ungauged:
                        raise ValueError(
                            f"{mlmodelc_dir.name}: SwiGLU {down_name} missing input gauge {ug_name}/{mid_name} "
                            "(pass --allow-legacy-ungauged to permit legacy ungauged bundles)"
                        )
                    continue
                if ops_by_name[ug_name][0] != "mul":
                    raise ValueError(f"{mlmodelc_dir.name}: {ug_name} must be mul, got {ops_by_name[ug_name][0]!r}")
                if ops_by_name[mid_name][0] != "mul":
                    raise ValueError(f"{mlmodelc_dir.name}: {mid_name} must be mul, got {ops_by_name[mid_name][0]!r}")
                ug_args = mil_arg_vars(ops_by_name[ug_name][2])
                ug_scale: float | None = None
                ug_scale_key: str | None = None
                for arg_k in ("y", "x"):
                    cand_v = ug_args.get(arg_k)
                    if cand_v in vars_by_name and vars_by_name[cand_v][0] == "const":
                        ug_scale = check_scalar_const(cand_v, f"{ug_name}.{arg_k}")
                        ug_scale_key = arg_k
                        break
                if ug_scale is None or ug_scale_key is None or abs(ug_scale - expected_inv_gauge) > 1e-7:
                    raise ValueError(
                        f"{mlmodelc_dir.name}: {ug_name} input gauge={ug_scale}, expected {expected_inv_gauge:g}"
                    )
                ug_act_var = ug_args.get("x" if ug_scale_key == "y" else "y")
                if not is_dynamic_var(ug_act_var):
                    raise ValueError(f"{mlmodelc_dir.name}: {ug_name} missing dynamic activation input")
                mid_args = mil_arg_vars(ops_by_name[mid_name][2])
                ug_out_var = ops_by_name[ug_name][1]
                mid_x, mid_y = mid_args.get("x"), mid_args.get("y")
                if ug_out_var not in (mid_x, mid_y):
                    raise ValueError(f"{mlmodelc_dir.name}: {mid_name} does not consume {ug_name}")
                mid_gate_var = mid_y if mid_x == ug_out_var else mid_x
                if mid_gate_var == ug_out_var or not is_dynamic_var(mid_gate_var):
                    raise ValueError(f"{mlmodelc_dir.name}: {mid_name} missing dynamic gate input")
                down_args = mil_arg_vars(ops_by_name[down_name][2])
                if down_args.get("x") != ops_by_name[mid_name][1]:
                    raise ValueError(f"{mlmodelc_dir.name}: {down_name} does not consume {mid_name}")
                swiglu_gauged_ops += 1

            # Depthwise conv MUST remain FP16 const (never quantized).
            dw_name = f"l{l_idx}_dw"
            if dw_name not in ops_by_name or ops_by_name[dw_name][0] != "conv":
                raise ValueError(f"{mlmodelc_dir.name}: missing depthwise conv op {dw_name}")
            dw_args = mil_arg_vars(ops_by_name[dw_name][2])
            if not is_dynamic_var(dw_args.get("x")):
                raise ValueError(f"{mlmodelc_dir.name}: {dw_name} missing dynamic activation input")
            dw_w_var = dw_args.get("weight", "")
            if dw_w_var not in vars_by_name or vars_by_name[dw_w_var][0] != "const":
                raise ValueError(
                    f"{mlmodelc_dir.name}: {dw_name} weight must be FP16 const, got "
                    f"{vars_by_name.get(dw_w_var, ('missing',))[0]!r}"
                )
            check_blob(mil_blob_args(vars_by_name[dw_w_var][3]), "val", f"{dw_name}.weight", ("fp16",))

            # Verify Conformer pw2 intermediate gauge (`dw` -> `pw2_silu` -> `pw2_gauge (* 1/4)` -> `pw2`).
            ps_name = f"l{l_idx}_pw2_silu"
            pg_name = f"l{l_idx}_pw2_gauge"
            pw2_name = f"l{l_idx}_pw2"
            has_ps = ps_name in ops_by_name
            has_pg = pg_name in ops_by_name
            if has_ps != has_pg:
                raise ValueError(
                    f"{mlmodelc_dir.name}: Conformer {pw2_name} has partial gauge chain "
                    f"({ps_name}={has_ps}, {pg_name}={has_pg})"
                )
            if not has_pg:
                if not allow_legacy_ungauged:
                    raise ValueError(
                        f"{mlmodelc_dir.name}: Conformer {pw2_name} missing input gauge {ps_name}/{pg_name} "
                        "(pass --allow-legacy-ungauged to permit legacy ungauged bundles)"
                    )
            else:
                if ops_by_name[ps_name][0] != "silu":
                    raise ValueError(f"{mlmodelc_dir.name}: {ps_name} must be silu, got {ops_by_name[ps_name][0]!r}")
                if ops_by_name[pg_name][0] != "mul":
                    raise ValueError(f"{mlmodelc_dir.name}: {pg_name} must be mul, got {ops_by_name[pg_name][0]!r}")
                ps_args = mil_arg_vars(ops_by_name[ps_name][2])
                if ps_args.get("x") != ops_by_name[dw_name][1]:
                    raise ValueError(f"{mlmodelc_dir.name}: {ps_name} does not consume {dw_name}")
                pg_args = mil_arg_vars(ops_by_name[pg_name][2])
                pg_scale: float | None = None
                for arg_k in ("y", "x"):
                    cand_v = pg_args.get(arg_k)
                    if cand_v in vars_by_name and vars_by_name[cand_v][0] == "const":
                        pg_scale = check_scalar_const(cand_v, f"{pg_name}.{arg_k}")
                        break
                if pg_scale is None or abs(pg_scale - expected_inv_pw2_gauge) > 1e-7:
                    raise ValueError(
                        f"{mlmodelc_dir.name}: {pg_name} input gauge={pg_scale}, expected {expected_inv_pw2_gauge:g}"
                    )
                if ops_by_name[ps_name][1] not in (pg_args.get("x"), pg_args.get("y")):
                    raise ValueError(f"{mlmodelc_dir.name}: {pg_name} does not consume {ps_name}")
                pw2_args = mil_arg_vars(ops_by_name[pw2_name][2])
                if pw2_args.get("x") != ops_by_name[pg_name][1]:
                    raise ValueError(f"{mlmodelc_dir.name}: {pw2_name} does not consume {pg_name}")
                pw2_gauged_ops += 1

            # Masked attention law: attn_mask add precedes softmax.
            scores_name = f"l{l_idx}_scores"
            probs_name = f"l{l_idx}_probs"
            if scores_name not in ops_by_name or ops_by_name[scores_name][0] != "add":
                raise ValueError(f"{mlmodelc_dir.name}: missing masked attention add op {scores_name}")
            s_args = mil_arg_vars(ops_by_name[scores_name][2])
            if "attn_mask" not in (s_args.get("x"), s_args.get("y")):
                raise ValueError(f"{mlmodelc_dir.name}: {scores_name} does not add attn_mask")
            if probs_name not in ops_by_name or ops_by_name[probs_name][0] != "softmax":
                raise ValueError(f"{mlmodelc_dir.name}: missing softmax op {probs_name}")
            if mil_arg_vars(ops_by_name[probs_name][2]).get("x") != ops_by_name[scores_name][1]:
                raise ValueError(f"{mlmodelc_dir.name}: {probs_name} does not consume {scores_name}")

        n_stage_layers = layer_end - layer_start
        if swiglu_gauged_ops not in (0, 2 * n_stage_layers):
            raise ValueError(
                f"{mlmodelc_dir.name}: mixed SwiGLU gauge basis across stage layers "
                f"(gauged={swiglu_gauged_ops}, expected 0 or {2 * n_stage_layers})"
            )
        if pw2_gauged_ops not in (0, n_stage_layers):
            raise ValueError(
                f"{mlmodelc_dir.name}: mixed Conformer pw2 gauge basis across stage layers "
                f"(gauged={pw2_gauged_ops}, expected 0 or {n_stage_layers})"
            )

        if is_last_stage:
            check_rmsnorm("enc_final_norm")
            if "enc_final_masked" not in ops_by_name or ops_by_name["enc_final_masked"][0] != "mul":
                raise ValueError(f"{mlmodelc_dir.name}: final stage missing enc_final_masked mul op")
            m_args = mil_arg_vars(ops_by_name["enc_final_masked"][2])
            if {m_args.get("x"), m_args.get("y")} != {"valid_mask", ops_by_name["enc_final_norm_out"][1]}:
                raise ValueError(f"{mlmodelc_dir.name}: enc_final_masked does not apply valid_mask")

            output_var = ret_var
            if output_var in vars_by_name and vars_by_name[output_var][0] == "identity":
                output_var = mil_arg_vars(vars_by_name[output_var][2]).get("x")
            if output_var != ops_by_name["enc_final_masked"][1]:
                raise ValueError(f"{stage_label}: final output bypasses enc_final_masked")

        # Eternal Law: zero non-layer constants (RoPE cos_tbl/sin_tbl mul_*_y, norms, biases) may be quantized.
        for var_name, (prod_op, _op_name, prod_args, prod_attrs) in sorted(vars_by_name.items()):
            if prod_op.startswith("constexpr_") and var_name not in verified_linear_weight_vars:
                raise ValueError(
                    f"{mlmodelc_dir.name}: non-layer constant {var_name!r} was quantized via {prod_op!r} "
                    "(RoPE tables and non-layer constants must remain FP16 const)"
                )
            if var_name in verified_linear_weight_vars:
                continue
            for key, (b_dtype, b_shape, b_off) in mil_blob_args(prod_args + ", " + prod_attrs).items():
                b_sig = (b_dtype, b_shape, b_off)
                if b_sig not in verified_blob_bindings:
                    verify_milblob_binding(records, b_dtype, b_shape, b_off, f"{mlmodelc_dir.name}: {var_name}.{key}")
                    verified_blob_bindings.add(b_sig)

    size_bytes = (
        cached_size_bytes
        if cached_size_bytes is not None
        else sum(p.stat().st_size for p in mlmodelc_dir.rglob("*") if p.is_file())
    )
    if _stage_cache is not None and cached_stage is None:
        _stage_cache[mlmodelc_dir] = (functions, records, size_bytes)
    return {
        "name": stage_label,
        "function_name": function_name,
        "layer_start": layer_start,
        "layer_end": layer_end,
        "bucket": t_cap,
        "size_bytes": size_bytes,
        "blob_records": len(records),
        "rms_norms_checked": total_rms_norms,
        "peak_guarded_rms_norms": peak_guarded_rms_norms,
        "swiglu_gauged_ops": swiglu_gauged_ops,
        "pw2_gauged_ops": pw2_gauged_ops,
        "tier_counts": tier_counts,
        "op_tiers": op_tiers,
    }


def _discover_cohere_bundle_stages(
    bundle_dir: Path,
    stage_ranges: Sequence[tuple[int, int]],
) -> dict[int, list[tuple[int, tuple[int, int], Path, str]]]:
    """Discovers `.mlmodelc` stage directories per frame bucket (single-function or MultiFunction)."""
    n_stages = len(stage_ranges)
    found: dict[int, dict[int, tuple[Path, str]]] = {}
    has_single_fn = False
    has_multi_fn = False
    for entry in sorted(bundle_dir.iterdir()):
        if not entry.is_dir() or not entry.name.endswith(".mlmodelc"):
            continue
        m_single = _SINGLE_STAGE_ENC_RE.match(entry.name)
        m_multi = _MULTI_STAGE_ENC_RE.match(entry.name)
        m_mf_single = _MULTIFUNC_SINGLE_ENC_RE.match(entry.name)
        m_mf_multi = _MULTIFUNC_MULTI_ENC_RE.match(entry.name)
        if m_single is not None:
            if n_stages != 1:
                raise ValueError(
                    f"{bundle_dir}: found single-stage {entry.name} but config requires {n_stages} stages"
                )
            has_single_fn = True
            cap = int(m_single.group("cap"))
            found.setdefault(cap, {})[0] = (entry, "main")
        elif m_multi is not None:
            if n_stages == 1:
                raise ValueError(
                    f"{bundle_dir}: found multi-stage {entry.name} but config requires 1 stage"
                )
            has_single_fn = True
            s_idx = int(m_multi.group("stage"))
            cap = int(m_multi.group("cap"))
            found.setdefault(cap, {})[s_idx] = (entry, "main")
        elif m_mf_single is not None or m_mf_multi is not None:
            if m_mf_single is not None and n_stages != 1:
                raise ValueError(
                    f"{bundle_dir}: found single-stage {entry.name} but config requires {n_stages} stages"
                )
            if m_mf_multi is not None and n_stages == 1:
                raise ValueError(
                    f"{bundle_dir}: found multi-stage {entry.name} but config requires 1 stage"
                )
            has_multi_fn = True
            s_idx = 0 if m_mf_single is not None else int(m_mf_multi.group("stage"))
            mil_path = entry / "model.mil"
            if not mil_path.is_file():
                raise FileNotFoundError(f"Missing {mil_path}")
            fn_names = sorted(parse_mil_functions(mil_path))
            bucket_fns = [(int(m.group("cap")), fn) for fn in fn_names if (m := _MIL_FUNC_BUCKET_RE.match(fn))]
            if not bucket_fns:
                raise ValueError(f"{entry}: MultiFunction model.mil defines no t<N> functions (found {fn_names})")
            for cap, fn in bucket_fns:
                found.setdefault(cap, {})[s_idx] = (entry, fn)
    if has_single_fn and has_multi_fn:
        raise ValueError(f"{bundle_dir}: mixed per-bucket and MultiFunction encoder*.mlmodelc directories")
    if not found:
        raise FileNotFoundError(f"{bundle_dir}: no Cohere encoder*.mlmodelc directories found")
    by_bucket: dict[int, list[tuple[int, tuple[int, int], Path, str]]] = {}
    for cap in sorted(found):
        stages_map = found[cap]
        expected_indices = list(range(n_stages))
        if sorted(stages_map) != expected_indices:
            raise ValueError(
                f"{bundle_dir}: bucket T={cap} has stages {sorted(stages_map)}, expected {expected_indices}"
            )
        by_bucket[cap] = [
            (idx, stage_ranges[idx], stages_map[idx][0], stages_map[idx][1]) for idx in expected_indices
        ]
    return by_bucket


def _audit_bundle_manifest(
    bundle_dir: Path,
    *,
    precision: str,
    expected_stages: int,
    buckets: Sequence[int],
    stage_dirs: Sequence[Path],
    verify_sha256: bool,
    require_manifest: bool = True,
) -> dict[str, Any]:
    manifest_path = bundle_dir / "bundle_manifest.json"
    if manifest_path.is_symlink():
        raise ValueError(f"{manifest_path}: symlink not permitted for bundle_manifest.json")
    if not manifest_path.is_file():
        if verify_sha256 or require_manifest:
            raise FileNotFoundError(
                f"{manifest_path}: missing bundle_manifest.json "
                "(pass require_manifest=False / --allow-missing-manifest to explicitly opt out)"
            )
        return {"present": False}
    man = load_strict_json_object(manifest_path)
    schema_version = man.get("schema_version")
    if (
        isinstance(schema_version, bool)
        or not isinstance(schema_version, int)
        or schema_version != BUNDLE_MANIFEST_SCHEMA_VERSION
    ):
        raise ValueError(
            f"{manifest_path}: expected schema_version={BUNDLE_MANIFEST_SCHEMA_VERSION}, got {schema_version!r}"
        )
    if man.get("model_family") not in ("cohere", "cohere_asr_v2"):
        raise ValueError(f"{manifest_path}: unexpected model_family {man.get('model_family')!r}")
    if man.get("model_type") != "cohere_asr_v2":
        raise ValueError(f"{manifest_path}: unexpected model_type {man.get('model_type')!r}")
    if man.get("precision") != precision:
        raise ValueError(f"{manifest_path}: manifest precision {man.get('precision')!r} != audited {precision!r}")
    stages_v = man.get("stages")
    if isinstance(stages_v, bool) or not isinstance(stages_v, int) or stages_v != expected_stages:
        raise ValueError(f"{manifest_path}: manifest stages {stages_v!r} != expected {expected_stages}")
    raw_buckets = man.get("buckets")
    if (
        not isinstance(raw_buckets, list)
        or any(isinstance(b, bool) or not isinstance(b, int) for b in raw_buckets)
        or sorted(raw_buckets) != sorted(buckets)
    ):
        raise ValueError(f"{manifest_path}: manifest buckets {raw_buckets!r} != discovered {list(buckets)}")
    files = man.get("files")
    if not isinstance(files, Mapping) or not files:
        raise ValueError(f"{manifest_path}: missing or empty 'files' map")

    required_runtime = {"cpu_head.safetensors", "cohere_vocab.json"}
    for sd in stage_dirs:
        for rel_sub in ("model.mil", "weights/weight.bin", "coremldata.bin", "metadata.json"):
            required_runtime.add(f"{sd.name}/{rel_sub}")
    missing_req = sorted(r for r in required_runtime if r not in files)
    if missing_req:
        raise ValueError(f"{manifest_path}: missing required runtime files in manifest: {missing_req[:5]}")

    sha_checked = 0
    for rel, entry in files.items():
        if not isinstance(rel, str) or not is_safe_manifest_rel_path(rel):
            raise ValueError(f"{manifest_path}: unsafe relative path in manifest: {rel!r}")
        if not isinstance(entry, Mapping):
            raise ValueError(f"{manifest_path}: malformed entry metadata for {rel!r}")
        expected_sz = entry.get("bytes")
        if isinstance(expected_sz, bool) or not isinstance(expected_sz, int) or expected_sz <= 0:
            raise ValueError(f"{manifest_path}: invalid byte length for {rel!r}: {expected_sz!r}")
        expected_sha = entry.get("sha256")
        if not isinstance(expected_sha, str) or not is_valid_sha256_hex(expected_sha):
            raise ValueError(f"{manifest_path}: invalid sha256 for {rel!r}: {expected_sha!r}")

        fpath = bundle_dir
        for seg in rel.split("/"):
            fpath = fpath / seg
            if fpath.is_symlink():
                raise ValueError(f"{manifest_path}: symlink not permitted in bundle: {rel}")
        if not fpath.is_file():
            raise ValueError(f"{manifest_path}: listed file missing on disk: {rel}")
        actual_sz = fpath.stat().st_size
        if actual_sz != expected_sz:
            raise ValueError(f"{manifest_path}: size mismatch on {rel} ({actual_sz} != {expected_sz})")
        if verify_sha256:
            actual_sha = sha256_file(fpath)
            if actual_sha != expected_sha:
                raise ValueError(f"{manifest_path}: sha256 mismatch on {rel} ({actual_sha} != {expected_sha})")
            sha_checked += 1

    untracked = find_untracked_bundle_files(bundle_dir, files)
    if untracked:
        raise ValueError(f"{manifest_path}: untracked files present in bundle: {untracked[:5]}")
    return {
        "present": True,
        "file_count": len(files),
        "sha256_verified": sha_checked if verify_sha256 else 0,
        "untracked_files": untracked,
    }


def _validate_cohere_vocab(
    vocab: Mapping[str, Any],
    cfg: CohereConfig,
    vocab_path: Path,
) -> tuple[list[str], dict[str, int]]:
    """Validates pieces, control_ids round-trip, special_ids invariants, and `<0xHH>` byte-piece round-trip."""
    pieces = vocab.get("pieces")
    control_ids = vocab.get("control_ids")
    if not isinstance(pieces, list) or len(pieces) != cfg.dec_vocab or any(not isinstance(p, str) for p in pieces):
        got_len = len(pieces) if isinstance(pieces, list) else None
        raise ValueError(f"{vocab_path}: expected {cfg.dec_vocab} string vocab pieces, got {got_len}")
    if not isinstance(control_ids, dict):
        raise ValueError(f"{vocab_path}: missing control_ids mapping")

    required_controls = (*COHERE_SPECIAL_EMBED_OVERRIDE_TOKENS, "<|nospeech|>", "<|nopnc|>")
    for token in required_controls:
        tid = control_ids.get(token)
        if type(tid) is not int or not 0 <= tid < len(pieces) or pieces[tid] != token:
            raise ValueError(f"{vocab_path}: control token {token!r} fails vocabulary round trip")
    for key, token in (("eos_id", "<|endoftext|>"), ("nospeech_id", "<|nospeech|>")):
        if type(vocab.get(key)) is not int or vocab[key] != control_ids[token]:
            raise ValueError(f"{vocab_path}: {key} does not match {token}")

    raw_special_ids = vocab.get("special_ids")
    if not isinstance(raw_special_ids, list) or not raw_special_ids:
        raise ValueError(f"{vocab_path}: missing or empty special_ids list")
    prev_sid = -1
    special_id_set: set[int] = set()
    for sid in raw_special_ids:
        if type(sid) is not int or not 0 <= sid < len(pieces):
            raise ValueError(f"{vocab_path}: special_ids entry {sid!r} out of range [0, {len(pieces)})")
        if sid <= prev_sid:
            raise ValueError(
                f"{vocab_path}: special_ids must be strictly sorted and unique (found {sid} after {prev_sid})"
            )
        prev_sid = sid
        special_id_set.add(sid)

    missing_special_controls = sorted(
        tok for tok in required_controls if tok != "\u2581" and control_ids[tok] not in special_id_set
    )
    if missing_special_controls:
        raise ValueError(f"{vocab_path}: special_ids missing required control token IDs: {missing_special_controls}")

    byte_pieces: dict[int, int] = {}
    for tid, piece in enumerate(pieces):
        if piece.startswith("<0x") and piece.endswith(">"):
            m_hex = _BYTE_PIECE_RE.match(piece)
            if m_hex is None:
                raise ValueError(f"{vocab_path}: malformed <0xHH> byte piece {piece!r} at id {tid}")
            if tid in special_id_set:
                raise ValueError(f"{vocab_path}: byte piece {piece!r} (id {tid}) must not be in special_ids")
            bval = int(m_hex.group(1), 16)
            if bval in byte_pieces:
                raise ValueError(
                    f"{vocab_path}: duplicate <0xHH> byte piece for 0x{bval:02X} at ids {byte_pieces[bval]} and {tid}"
                )
            if bytes([bval])[0] != bval or int(pieces[tid][3:5], 16) != bval:
                raise ValueError(f"{vocab_path}: byte piece {piece!r} failed round-trip decode")
            byte_pieces[bval] = tid

    if byte_pieces:
        if 0x41 in byte_pieces and bytes([int(pieces[byte_pieces[0x41]][3:5], 16)]).decode("ascii") != "A":
            raise ValueError(f"{vocab_path}: <0x41> byte piece failed ASCII round-trip")
        if 0xC3 in byte_pieces and 0xA9 in byte_pieces:
            decoded_e_acute = bytes(
                [int(pieces[byte_pieces[0xC3]][3:5], 16), int(pieces[byte_pieces[0xA9]][3:5], 16)]
            ).decode("utf-8")
            if decoded_e_acute != "\u00e9":
                raise ValueError(f"{vocab_path}: <0xC3><0xA9> byte pieces failed UTF-8 round-trip")
        if len(pieces) >= 512 and len(byte_pieces) != 256:
            raise ValueError(f"{vocab_path}: incomplete <0xHH> byte-fallback table ({len(byte_pieces)}/256)")

    return pieces, control_ids


def verify_cohere_bundle(
    bundle_dir: Path,
    *,
    fp8_scales_path: Path | None = None,
    precision: str | None = None,
    allow_missing_fp8_scales: bool = False,
    allow_legacy_ungauged: bool = False,
    verify_sha256: bool = False,
    require_manifest: bool = True,
    report_json: Path | None = None,
) -> dict[str, Any]:
    """Audits an exported Cohere `.mlmodelc` + `cpu_head_v2` bundle directly from disk (fast, low-RAM, no re-export).

    Enforces every mechanical Eternal Law directly from `model.mil`, MILBlob v2 `weights/weight.bin`,
    `cpu_head.safetensors` header/slices, and `cohere_vocab.json`:
      1. `cpu_head_v2` metadata, exact dead-tensor allowlist, Matrix8 dtypes/shapes, finiteness, and control-token
         vitality (norm floor + unused `<|spltoken*|>` centroid cosine <= 0.50).
      2. MIL + MILBlob v2 integrity: finite FP16/FP32 weight blobs, 48L peak-guarded RMSNorms & lifted eps,
         FP16 depthwise convs, masked attention, zero chained CPU-fallback weight ops, cross-bucket tier parity.
      3. ANE `Q8` `fp8 < 150` MAC law and massive-activation `fp8 >= 1000` FP16 law against `fp8_scales.safetensors`.
      4. Hard iOS Jetsam & ANECompilerService XPC byte budgets (`validate_bundle_jetsam_budget`).
      5. `bundle_manifest.json` schema and file completeness (required by default; optional full SHA-256 verification).
    """
    t_start = time.time()
    rss = _RssStageTracker(tag="cohere-pipeline:verify", t_start=t_start)
    bundle_path = Path(bundle_dir)
    if report_json is not None and report_json.resolve().is_relative_to(bundle_path.resolve()):
        raise ValueError("Verification report must not overlap the audited bundle")
    if not bundle_path.is_dir():
        raise FileNotFoundError(f"Cohere bundle directory not found: {bundle_path}")
    rss.mark("start")

    vocab_path = bundle_path / "cohere_vocab.json"
    if not vocab_path.is_file():
        raise FileNotFoundError(f"Missing {vocab_path}")
    vocab = load_strict_json_object(vocab_path)
    cfg = _config_from_cohere_vocab(vocab)
    pieces, control_ids = _validate_cohere_vocab(vocab, cfg, vocab_path)

    # 1. cpu_head_v2 allowlist, dtypes, shapes, finiteness, and control-token vitality.
    cpu_head_report = _audit_cohere_cpu_head_v2(bundle_path / "cpu_head.safetensors", cfg, control_ids, pieces)
    rss.mark("cpu_head_v2_verified")

    # 2. Discover encoder stages per bucket and audit every model.mil + weights/weight.bin.
    stage_ranges = plan_runtime_ane_stages(cfg)
    stages_by_bucket = _discover_cohere_bundle_stages(bundle_path, stage_ranges)
    stage_reports: dict[str, dict[str, Any]] = {}
    stage_bytes_by_bucket: dict[int, list[int]] = {}
    bucket_op_tiers: dict[int, dict[str, PrecisionTier]] = {}
    gauge_basis_by_stage: dict[str, tuple[bool, bool]] = {}
    all_stage_dirs_seen: set[Path] = set()
    all_stage_dirs: list[Path] = []
    stage_parse_cache: dict[Path, tuple[dict[str, Any], dict[int, tuple[int, int, int, int]], int]] = {}

    for cap, stage_list in stages_by_bucket.items():
        stage_bytes_by_bucket[cap] = []
        merged_tiers: dict[str, PrecisionTier] = {}
        for s_idx, (l_lo, l_hi), s_dir, fn_name in stage_list:
            if s_dir not in all_stage_dirs_seen:
                all_stage_dirs_seen.add(s_dir)
                all_stage_dirs.append(s_dir)
            s_rep = _audit_cohere_mlmodelc_stage(
                s_dir,
                cfg,
                layer_start=l_lo,
                layer_end=l_hi,
                t_cap=cap,
                is_last_stage=(s_idx + 1 == len(stage_list)),
                function_name=fn_name,
                allow_legacy_ungauged=allow_legacy_ungauged,
                _stage_cache=stage_parse_cache,
            )
            stage_key = str(s_rep["name"])
            merged_tiers.update(s_rep["op_tiers"])
            stage_bytes_by_bucket[cap].append(int(s_rep["size_bytes"]))
            gauge_basis_by_stage[stage_key] = (
                int(s_rep["swiglu_gauged_ops"]) > 0,
                int(s_rep["pw2_gauged_ops"]) > 0,
            )
            stage_reports[stage_key] = {k: v for k, v in s_rep.items() if k != "op_tiers"}
        bucket_op_tiers[cap] = merged_tiers
    if len(set(gauge_basis_by_stage.values())) > 1:
        raise ValueError(f"{bundle_path}: mixed gauge basis across bundle stages: {gauge_basis_by_stage}")
    rss.mark("mlmodelc_verified")

    # Cross-bucket quantization parity check.
    primary_cap = max(bucket_op_tiers)
    primary_op_tiers = bucket_op_tiers[primary_cap]
    for cap, tiers in bucket_op_tiers.items():
        if tiers != primary_op_tiers:
            diff_ops = sorted(
                op for op in set(tiers) | set(primary_op_tiers) if tiers.get(op) != primary_op_tiers.get(op)
            )
            raise ValueError(
                f"{bundle_path}: bucket T={cap} quantization tiers differ from T={primary_cap} on {diff_ops[:5]}"
            )

    # Resolve precision (explicit flag > bundle_manifest.json > inferred from MIL).
    manifest_precision: str | None = None
    manifest_path = bundle_path / "bundle_manifest.json"
    if manifest_path.is_symlink():
        raise ValueError(f"{manifest_path}: symlink not permitted for bundle_manifest.json")
    if manifest_path.is_file():
        manifest_precision = load_strict_json_object(manifest_path).get("precision")
    inferred_precision = (
        "q4" if any(t is PrecisionTier.W4_LUT for t in primary_op_tiers.values()) else "q8"
    )
    resolved_precision = precision or manifest_precision or inferred_precision
    if precision is not None and manifest_precision is not None and precision != manifest_precision:
        raise ValueError(
            f"{bundle_path}: --precision {precision!r} disagrees with bundle_manifest.json {manifest_precision!r}"
        )

    # 3. ANE Q8 fp8 < 150 MAC law & fp8 >= 1000 FP16 law.
    resolved_fp8_path: Path | None = None
    if fp8_scales_path is not None:
        resolved_fp8_path = Path(fp8_scales_path)
        if not resolved_fp8_path.is_file():
            raise FileNotFoundError(f"fp8_scales file not found: {resolved_fp8_path}")
    else:
        for cand in (bundle_path / "fp8_scales.safetensors", bundle_path.parent / "fp8_scales.safetensors"):
            if cand.is_file():
                resolved_fp8_path = cand
                break
    if resolved_fp8_path is None:
        if not allow_missing_fp8_scales:
            raise FileNotFoundError(
                f"fp8_scales.safetensors not found in {bundle_path} or {bundle_path.parent} "
                "(pass --fp8-scales <path> or --allow-missing-fp8-scales to explicitly opt out)"
            )
        op_fp8_scales: dict[str, float | None] = {}
    else:
        raw_fp8 = load_fp8_scales_safetensors(resolved_fp8_path)
        op_fp8_scales = resolve_encoder_op_fp8_scales(
            cfg,
            raw_fp8,
            layer_start=0,
            layer_end=cfg.enc_layers,
            require_complete=True,
            include_unprofiled=True,
        )

    mac_law_report = validate_encoder_op_precision_tiers(
        primary_op_tiers,
        op_fp8_scales,
        precision=resolved_precision,
    )
    mac_law_report["fp8_scales_path"] = str(resolved_fp8_path) if resolved_fp8_path is not None else None

    # 4. Hard iOS Jetsam & ANECompilerService XPC byte budget gate.
    jetsam_report = validate_bundle_jetsam_budget(
        cfg,
        precision=resolved_precision,
        cpu_head_bytes=int(cpu_head_report["bytes"]),
        stage_bytes_by_bucket=stage_bytes_by_bucket,
    )

    # 5. Bundle manifest integrity gate (required by default unless require_manifest=False).
    manifest_report = _audit_bundle_manifest(
        bundle_path,
        precision=resolved_precision,
        expected_stages=len(stage_ranges),
        buckets=sorted(stages_by_bucket),
        stage_dirs=all_stage_dirs,
        verify_sha256=verify_sha256,
        require_manifest=require_manifest,
    )
    rss.mark("done")

    report: dict[str, Any] = {
        "schema": "cohere_bundle_verify_v1",
        "created_utc": datetime.now(UTC).isoformat(),
        "passed": True,
        "bundle_dir": str(bundle_path),
        "model_variant": "2.0B" if cfg.enc_layers >= 48 else "custom",
        "enc_layers": cfg.enc_layers,
        "enc_hidden": cfg.enc_hidden,
        "dec_layers": cfg.dec_layers,
        "precision": resolved_precision,
        "buckets": sorted(stages_by_bucket),
        "stages_per_bucket": len(stage_ranges),
        "cpu_head": cpu_head_report,
        "stages": stage_reports,
        "mac_law": mac_law_report,
        "jetsam_budget": jetsam_report,
        "manifest": manifest_report,
        "rss_hwm": rss.summary(),
        "elapsed_s": round(time.time() - t_start, 3),
    }
    if report_json is not None:
        report_json.parent.mkdir(parents=True, exist_ok=True)
        report_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def _load_exporter_module() -> ModuleType:
    if not EXPORT_SCRIPT_PATH.is_file():
        raise FileNotFoundError(f"Cohere exporter script not found: {EXPORT_SCRIPT_PATH}")
    spec = importlib.util.spec_from_file_location("ane_dictate_cohere_coreml_exporter", EXPORT_SCRIPT_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load Cohere exporter module from {EXPORT_SCRIPT_PATH}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _parse_tokenizer_control_ids(model_dir: Path, cfg: CohereConfig) -> tuple[list[str], dict[str, int]]:
    tok_raw = json.loads((model_dir / "tokenizer.json").read_text(encoding="utf-8"))
    id_to_piece: dict[int, str] = {int(tid): tok for tok, tid in tok_raw["model"]["vocab"].items()}
    for added in tok_raw.get("added_tokens", []):
        id_to_piece[int(added["id"])] = str(added["content"])
    pieces = [id_to_piece[i] for i in range(cfg.dec_vocab)]
    piece_to_id = {p: i for i, p in enumerate(pieces)}
    required = [
        "\u2581",
        "<|startofcontext|>",
        "<|startoftranscript|>",
        "<|endoftext|>",
        "<|nospeech|>",
        "<|pnc|>",
        "<|nopnc|>",
        "<|clean|>",
        "<|verbatim|>",
        "<|unklang|>",
        *[f"<|{lang}|>" for lang in sorted(COHERE_SUPPORTED_LANGUAGES)],
    ]
    control_ids: dict[str, int] = {}
    for tok in required:
        if tok not in piece_to_id:
            raise KeyError(f"Missing required Cohere control token {tok!r} in {model_dir / 'tokenizer.json'}")
        control_ids[tok] = piece_to_id[tok]
    return pieces, control_ids


def _record_file_in_bundle_manifest(bundle_dir: Path, file_path: Path) -> None:
    """Atomically updates `bundle_manifest.json` after writing post-export reports inside `bundle_dir`."""
    manifest_path = bundle_dir / "bundle_manifest.json"
    if not manifest_path.is_file():
        return
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = manifest.get("files")
    if not isinstance(files, dict):
        return
    rel = file_path.relative_to(bundle_dir).as_posix()
    digest = sha256_file(file_path)
    files[rel] = {"bytes": file_path.stat().st_size, "sha256": digest}
    manifest["files"] = dict(sorted(files.items()))
    payload = json.dumps(manifest, indent=2) + "\n"
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=manifest_path.parent,
            prefix=f".{manifest_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, manifest_path)
    except BaseException:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _atomic_promote_dir(staging_bundle: Path, target_bundle: Path) -> None:
    """Replaces `target_bundle` with `staging_bundle` cleanly; restores backup if swap fails."""
    target_bundle.parent.mkdir(parents=True, exist_ok=True)
    backup: Path | None = None
    if target_bundle.exists():
        backup = target_bundle.with_name(f".{target_bundle.name}.prev.{os.getpid()}")
        if backup.exists():
            raise FileExistsError(f"Refusing to overwrite previous promotion backup: {backup}")
        target_bundle.rename(backup)
    try:
        staging_bundle.rename(target_bundle)
    except BaseException:
        if backup is not None and backup.exists() and not target_bundle.exists():
            backup.rename(target_bundle)
        raise
    else:
        if backup is not None and backup.exists():
            shutil.rmtree(backup)


def _is_finite_number(val: object) -> bool:
    return not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val))


def _evaluate_standalone_quality_gate(
    cfg_entry: Mapping[str, Any],
    *,
    eval_mode: str,
    max_norm_wer_pct: float = _STANDALONE_MAX_WER_PCT,
    max_open_asr_wer_pct: float = _STANDALONE_MAX_WER_PCT,
) -> dict[str, Any]:
    """Fail-closed standalone quality invariants when `--eval-stream` runs without `--baseline-quality-json`."""
    failures: list[str] = []
    items = cfg_entry.get("items")
    if not isinstance(items, list) or not items:
        failures.append("scored items list is empty")
        items = []

    raw_ns = cfg_entry.get("nonspeech_hallucinated_words")
    if raw_ns is None:
        ns_words = sum(
            int(r.get("hyp_words", 0))
            for r in items
            if isinstance(r, Mapping) and int(r.get("ref_words", 0)) == 0 and int(r.get("norm_ref_words", 0)) == 0
        )
    elif isinstance(raw_ns, bool) or not isinstance(raw_ns, int):
        failures.append(f"invalid nonspeech_hallucinated_words={raw_ns!r}")
        ns_words = -1
    else:
        ns_words = raw_ns
    if ns_words != 0:
        failures.append(f"nonspeech_hallucinated_words={ns_words} != 0")

    raw_adj = cfg_entry.get("adjacent_duplicates")
    adj_dups: int | None
    if raw_adj is not None:
        if isinstance(raw_adj, bool) or not isinstance(raw_adj, int):
            failures.append(f"invalid adjacent_duplicates={raw_adj!r}")
            adj_dups = -1
        else:
            adj_dups = raw_adj
    elif items and any(isinstance(r, Mapping) and "adjacent_duplicates" in r for r in items):
        adj_dups = sum(int(r.get("adjacent_duplicates", 0)) for r in items if isinstance(r, Mapping))
    else:
        adj_dups = None
    if eval_mode == "live" and adj_dups is not None and adj_dups != 0:
        failures.append(f"live adjacent_duplicates={adj_dups} != 0")

    norm_wer = cfg_entry.get("normalized_speech_wer_pct")
    if not _is_finite_number(norm_wer) or not (0.0 <= float(norm_wer) <= max_norm_wer_pct):
        failures.append(f"normalized_speech_wer_pct={norm_wer!r} outside [0.0, {max_norm_wer_pct}]")

    open_wer = cfg_entry.get("open_asr_speech_wer_pct")
    if open_wer is None:
        open_wer = cfg_entry.get("open_asr_wer_pct")
    if not _is_finite_number(open_wer) or not (0.0 <= float(open_wer) <= max_open_asr_wer_pct):
        failures.append(f"open_asr_wer_pct={open_wer!r} outside [0.0, {max_open_asr_wer_pct}]")

    severe_wer = cfg_entry.get("severe_noise_norm_wer_pct")
    if severe_wer is not None and (not _is_finite_number(severe_wer) or float(severe_wer) < 0.0):
        failures.append(f"severe_noise_norm_wer_pct={severe_wer!r} is non-finite or negative")

    return {
        "passed": len(failures) == 0,
        "eval_mode": eval_mode,
        "nonspeech_hallucinated_words": ns_words,
        "adjacent_duplicates": adj_dups,
        "normalized_speech_wer_pct": float(norm_wer) if _is_finite_number(norm_wer) else None,
        "open_asr_wer_pct": float(open_wer) if _is_finite_number(open_wer) else None,
        "severe_noise_norm_wer_pct": float(severe_wer) if _is_finite_number(severe_wer) else None,
        "max_norm_wer_pct": max_norm_wer_pct,
        "max_open_asr_wer_pct": max_open_asr_wer_pct,
        "failure_reasons": failures,
    }


def _run_quality_and_bench_gates(
    *,
    staging_model_root: Path,
    precision: str,
    eval_stream_bin: Path | None,
    bench_bin: Path | None,
    baseline_quality_json: Path | None,
    baseline_bench_json: Path | None,
    lang: str,
    snr_sweep: bool,
    eval_mode: str,
    artifacts_dir: Path,
    baseline_quality_config: str | None = None,
) -> tuple[bool, dict[str, Any]]:
    if baseline_quality_json is not None and eval_stream_bin is None:
        raise ValueError("--baseline-quality-json requires --eval-stream")
    if baseline_bench_json is not None and bench_bin is None:
        raise ValueError("--baseline-bench-json requires --bench-bin")

    gate_report: dict[str, Any] = {"quality": None, "compare": None, "bench": None}
    all_passed = True

    if eval_stream_bin is not None:
        cand_q_json = artifacts_dir / "candidate_quality.json"
        cfg_spec = f"cohere-coreml:{precision}:{eval_mode}"
        cmd = [
            sys.executable,
            "-m",
            "ane_weights.cli",
            "eval",
            "quality",
            "--binary",
            str(eval_stream_bin),
            "--model",
            str(staging_model_root),
            "--configs",
            cfg_spec,
            "--lang",
            lang,
            "--json",
            str(cand_q_json),
        ]
        if snr_sweep:
            cmd.append("--snr-sweep")
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not cand_q_json.is_file():
            all_passed = False
            gate_report["quality"] = {
                "passed": False,
                "returncode": proc.returncode,
                "stderr_tail": proc.stderr.splitlines()[-15:],
            }
            return False, gate_report
        q_payload = json.loads(cand_q_json.read_text(encoding="utf-8"))
        cfg_entry = q_payload.get(cfg_spec) if isinstance(q_payload, dict) else None
        if not isinstance(cfg_entry, dict) or not isinstance(cfg_entry.get("items"), list):
            raise ValueError(f"{cand_q_json}: missing scored config {cfg_spec!r}")
        q_summary = {k: v for k, v in cfg_entry.items() if k != "items"}
        standalone_gate: dict[str, Any] | None = None
        q_passed = True
        if baseline_quality_json is None:
            standalone_gate = _evaluate_standalone_quality_gate(cfg_entry, eval_mode=eval_mode)
            q_passed = bool(standalone_gate["passed"])
            if not q_passed:
                all_passed = False
        gate_report["quality"] = {
            "passed": q_passed,
            "config": cfg_spec,
            "report_path": str(cand_q_json),
            "summary": q_summary,
            "standalone_gate": standalone_gate,
        }

        if baseline_quality_json is not None:
            base_payload = json.loads(baseline_quality_json.read_text(encoding="utf-8"))
            resolved_base_cfg = baseline_quality_config or cfg_spec
            if baseline_quality_config is not None and ":" in baseline_quality_config:
                base_cfg_mode = baseline_quality_config.rsplit(":", 1)[-1]
                if base_cfg_mode in ("batch", "live") and base_cfg_mode != eval_mode:
                    raise ValueError(
                        f"--baseline-config {baseline_quality_config!r} mode {base_cfg_mode!r} "
                        f"!= candidate eval_mode {eval_mode!r}"
                    )
            if isinstance(base_payload, dict) and isinstance(base_payload.get("items"), list):
                base_mode = base_payload.get("mode")
                if base_mode is not None and str(base_mode) != eval_mode:
                    raise ValueError(
                        f"{baseline_quality_json}: baseline mode {base_mode!r} != candidate eval_mode {eval_mode!r}"
                    )
            _, items_a = eval_compare._extract_scored_items(base_payload, resolved_base_cfg)
            _, items_b = eval_compare._extract_scored_items(q_payload, cfg_spec)
            cmp_res = eval_compare.compare_scored_items(
                items_a,
                items_b,
                label_a=baseline_quality_json.name,
                label_b=f"candidate:{cfg_spec}",
                n_resamples=2000,
            )
            cmp_passed = bool(cmp_res["gate"]["passed"])
            gate_report["compare"] = {
                "passed": cmp_passed,
                "gate": cmp_res["gate"],
                "norm_wer_pct": cmp_res["metrics"]["norm_wer_pct"],
                "open_asr_wer_pct": cmp_res["metrics"]["open_asr_wer_pct"],
            }
            if not cmp_passed:
                all_passed = False

    if bench_bin is not None:
        cand_b_json = artifacts_dir / "candidate_bench.json"
        b_cmd = [
            sys.executable,
            str(BENCH_SCRIPT_PATH),
            "--binary",
            str(bench_bin),
            "--backend",
            "cohere-coreml",
            "--precision",
            precision,
            "--model",
            str(staging_model_root),
            "--json",
            str(cand_b_json),
        ]
        if baseline_bench_json is not None:
            b_cmd.extend(["--baseline", str(baseline_bench_json)])
        b_proc = subprocess.run(b_cmd, capture_output=True, text=True, check=False)
        b_ok = b_proc.returncode == 0 and cand_b_json.is_file()
        b_payload = json.loads(cand_b_json.read_text(encoding="utf-8")) if cand_b_json.is_file() else None
        gate_report["bench"] = {
            "passed": b_ok,
            "returncode": b_proc.returncode,
            "report_path": str(cand_b_json) if cand_b_json.is_file() else None,
            "stderr_tail": b_proc.stderr.splitlines()[-10:] if not b_ok else [],
            "clips": b_payload.get("clips") if isinstance(b_payload, dict) else None,
        }
        if not b_ok:
            all_passed = False

    return all_passed, gate_report


def run_cohere_pipeline(
    model_dir: Path,
    out_dir: Path | None = None,
    *,
    precision: str = "q4",
    buckets: tuple[int, ...] = (112,),
    multifunction: bool = False,
    decoder_q4: bool = False,
    decoder_q4_policy: DecoderQ4Policy | str | None = None,
    dry_run: bool = False,
    allow_derived_source: bool = False,
    allow_missing_fp8_scales: bool = False,
    gptq_w4: bool = False,
    calib_dir: Path | None = None,
    calib_clips: Sequence[Path] | None = None,
    gptq_damp_rel: float = 1e-2,
    gptq_block_cols: int = 64,
    gptq_max_frames_per_clip: int = 112,
    gptq_actorder: bool = True,
    gptq_moment: str = "uncentered",
    gptq_bias_correction: bool = False,
    gptq_compute_rtn_baseline: bool = True,
    gptq_multi_condition: bool = True,
    gptq_oas_shrink: bool = True,
    gptq_jlens: bool = True,
    gptq_split_qkv_fisher: bool = True,
    gptq_wk_obc: bool = False,
    gptq_wk_use_col_weights: bool = False,
    gptq_gptaq_alpha: float = 0.15,
    eval_stream_bin: Path | None = None,
    bench_bin: Path | None = None,
    baseline_quality_json: Path | None = None,
    baseline_bench_json: Path | None = None,
    baseline_quality_config: str | None = None,
    skip_eval_gates: bool = False,
    lang: str = "en",
    snr_sweep: bool = True,
    eval_mode: str = "batch",
    report_json: Path | None = None,
) -> dict[str, Any]:
    """Runs the repeatable, mechanically gated Cohere Transcribe 2.0 audit -> export -> eval -> promote pipeline."""
    if baseline_quality_json is not None and eval_stream_bin is None:
        raise ValueError("--baseline-quality-json requires --eval-stream")
    if baseline_bench_json is not None and bench_bin is None:
        raise ValueError("--baseline-bench-json requires --bench-bin")
    if gptq_w4:
        if precision != "q4":
            raise ValueError(f"--gptq-w4 requires precision='q4', got {precision!r}")
        if calib_dir is None and not calib_clips:
            raise FileNotFoundError("Calibration corpus required for --gptq-w4 (pass --calib-dir or --calib-clips)")
        if gptq_moment not in ("uncentered", "centered"):
            raise ValueError(f"--gptq-moment must be 'uncentered' or 'centered', got {gptq_moment!r}")
        if gptq_moment == "centered" and not gptq_bias_correction:
            raise ValueError("--gptq-moment centered requires --gptq-bias-correction")
        if isinstance(gptq_damp_rel, bool) or not math.isfinite(gptq_damp_rel) or gptq_damp_rel <= 0.0:
            raise ValueError(f"--gptq-damp-rel must be finite and > 0, got {gptq_damp_rel!r}")
        if isinstance(gptq_block_cols, bool) or gptq_block_cols <= 0:
            raise ValueError(f"--gptq-block-cols must be > 0, got {gptq_block_cols!r}")
        if isinstance(gptq_max_frames_per_clip, bool) or gptq_max_frames_per_clip <= 0:
            raise ValueError(f"--gptq-max-frames-per-clip must be > 0, got {gptq_max_frames_per_clip!r}")
        if (
            isinstance(gptq_gptaq_alpha, bool)
            or not math.isfinite(gptq_gptaq_alpha)
            or not 0.0 <= gptq_gptaq_alpha <= 1.0
        ):
            raise ValueError(f"--gptq-gptaq-alpha must be finite in [0, 1], got {gptq_gptaq_alpha!r}")

    t_start = time.time()
    rss = _RssStageTracker(tag="cohere-pipeline", t_start=t_start)
    rss.mark("start")
    fsm = CoherePipelineFSM()
    fsm.dispatch(CoherePipelineEvent.START)
    resolved_out = out_dir or (model_dir / f"coreml_{precision}")
    target = resolved_out.resolve()
    source = model_dir.resolve()
    if source.is_relative_to(target) or resolved_out.is_symlink():
        raise ValueError("Output must not overlap the model root or point through a symlink")
    if report_json is not None:
        dest = report_json.resolve()
        if dest.is_relative_to(target) or dest in (source / STOCK_SAFETENSORS_NAME, source) or (
            dest.is_relative_to(source) and dest.exists()
        ):
            raise ValueError("Report must not overlap the bundle or overwrite model inputs")
    if 112 not in buckets:
        raise ValueError("Runtime promotion requires the T112 bucket")
    if multifunction and len(set(buckets)) < 2:
        raise ValueError("--multifunction requires at least 2 distinct --buckets (e.g. --buckets 32,112)")
    if not dry_run and eval_stream_bin is None and not skip_eval_gates:
        raise ValueError(
            "Promotion without --eval-stream is blocked by default "
            "(pass --eval-stream <bin> or explicitly opt out with --skip-eval-gates)"
        )
    staging_parent: Path | None = None

    eff_dec_policy = resolve_decoder_q4_policy(decoder_q4=decoder_q4, decoder_q4_policy=decoder_q4_policy)
    report: dict[str, Any] = {
        "schema": "cohere_pipeline_report_v1",
        "created_utc": datetime.now(UTC).isoformat(),
        "model_dir": str(model_dir),
        "target_out_dir": str(resolved_out),
        "precision": precision,
        "buckets": list(buckets),
        "multifunction": bool(multifunction),
        "decoder_q4": eff_dec_policy is not DecoderQ4Policy.NONE,
        "decoder_q4_policy": eff_dec_policy.value,
        "gptq_w4": bool(gptq_w4),
        "dry_run": dry_run,
        "promoted": False,
    }

    try:
        # Step 1: Immutable stock checkpoint gate.
        audit = inspect_cohere_checkpoint(model_dir)
        if not allow_derived_source and (not audit.is_clean_stock or audit.checkpoint.name != STOCK_SAFETENSORS_NAME):
            raise ValueError(
                f"Refusing non-stock source checkpoint {audit.checkpoint} (pass --allow-derived-source to override)"
            )
        stock_audit: dict[str, Any] = {
            "checkpoint": str(audit.checkpoint),
            "sha256": audit.sha256,
            "is_clean_stock": audit.is_clean_stock,
            "tensor_count": audit.tensor_count,
            "enc_layers": audit.config.enc_layers,
            "enc_hidden": audit.config.enc_hidden,
            "dec_layers": audit.config.dec_layers,
            "ane_residual_scale": cohere_ane_residual_scale(audit.config),
            "stage_ranges": [list(r) for r in plan_runtime_ane_stages(audit.config)],
            "estimated_footprint_bytes": estimate_bundle_footprint_bytes(audit.config),
        }
        if not audit.is_clean_stock:
            stock_audit["source_sha256"] = audit.source_sha256
            stock_audit["derived_stage"] = audit.derived_stage
        report["stock_audit"] = stock_audit
        rss.mark("stock_verified")
        fsm.dispatch(CoherePipelineEvent.STOCK_OK)

        # Step 2: Control-token vitality (norm + unused spltoken centroid cosine) + 3-tier outlier/rank-1 audit.
        # Stream per-tensor via `_StreamingSafetensorsF32` (never materialize the full multi-GB checkpoint).
        fp8_file = model_dir / "fp8_scales.safetensors"
        if not fp8_file.is_file() and not allow_missing_fp8_scales:
            raise FileNotFoundError(
                f"fp8_scales.safetensors not found in {model_dir} "
                "(required to enforce the ANE Q8 fp8 < 150 MAC law; pass --allow-missing-fp8-scales to opt out)"
            )
        fp8_scales = load_fp8_scales_safetensors(fp8_file) if fp8_file.is_file() else {}
        pieces, control_ids = _parse_tokenizer_control_ids(model_dir, audit.config)
        with _StreamingSafetensorsF32(audit.checkpoint) as weights:
            emb_w = weights["transf_decoder._decoder.embedding.token_embedding.weight"]
            vitality = validate_control_token_vitality(emb_w, control_ids, pieces=pieces)
            del emb_w
            q4_plan = build_encoder_q4_protection_plan(
                audit.config,
                weights,
                fp8_scales,
                precision=precision,
                layer_start=0,
                layer_end=audit.config.enc_layers,
                require_complete_fp8=bool(fp8_scales),
            )
        n_fp16 = sum(1 for tier, _ in q4_plan.values() if tier is PrecisionTier.FP16)
        n_q8 = sum(1 for tier, _ in q4_plan.values() if tier is PrecisionTier.Q8_CHANNEL)
        report["weight_audit"] = {
            "fp8_scales_loaded": len(fp8_scales),
            "vitality": vitality,
            "protected_fp16_count": n_fp16,
            "protected_q8_count": n_q8,
            "protected_ops": {op: f"{tier.value}:{reason}" for op, (tier, reason) in q4_plan.items()},
        }
        rss.mark("weight_audit")
        if dry_run:
            fsm.dispatch(CoherePipelineEvent.DRY_RUN_DONE)
            report["passed"] = True
            report["elapsed_s"] = round(time.time() - t_start, 3)
            report["rss_hwm"] = rss.summary()
            report["fsm"] = {
                "state": fsm.snapshot().state.value,
                "transitions": fsm.snapshot().transitions,
                "trace": list(fsm.snapshot().trace),
            }
            if report_json is not None:
                report_json.parent.mkdir(parents=True, exist_ok=True)
                report_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            return report

        fsm.dispatch(CoherePipelineEvent.AUDIT_OK)
        rss.mark("weights_released")

        # Step 3: Export into isolated staging directory (never mutates target_out_dir before gates pass).
        exporter = _load_exporter_module()
        resolved_out.parent.mkdir(parents=True, exist_ok=True)
        staging_parent = Path(tempfile.mkdtemp(prefix=f"cohere_pipe_{os.getpid()}_", dir=str(resolved_out.parent)))
        staging_bundle = staging_parent / f"coreml_{precision}"
        export_kwargs: dict[str, Any] = {
            "precision": precision,
            "buckets": buckets,
            "q4_plan": None if gptq_w4 else q4_plan,
            "stock_sha256": audit.sha256,
            "verify_manifest_sha256": False,
        }
        if multifunction:
            export_kwargs["multifunction"] = True
        if eff_dec_policy is not DecoderQ4Policy.NONE:
            export_kwargs["decoder_q4_policy"] = eff_dec_policy.value
        if allow_missing_fp8_scales:
            export_kwargs["allow_missing_fp8_scales"] = True
        if gptq_w4:
            export_kwargs.update(
                gptq_w4=True,
                calib_dir=calib_dir,
                calib_clips=tuple(calib_clips) if calib_clips is not None else None,
                gptq_damp_rel=gptq_damp_rel,
                gptq_block_cols=gptq_block_cols,
                gptq_max_frames_per_clip=gptq_max_frames_per_clip,
                gptq_actorder=gptq_actorder,
                gptq_moment_mode=exporter.GptqMomentMode(gptq_moment),
                gptq_bias_correction=gptq_bias_correction,
                gptq_compute_rtn_baseline=gptq_compute_rtn_baseline,
                gptq_multi_condition=gptq_multi_condition,
                gptq_oas_shrink=gptq_oas_shrink,
                gptq_jlens=gptq_jlens,
                gptq_split_qkv_fisher=gptq_split_qkv_fisher,
                gptq_wk_obc=gptq_wk_obc,
                gptq_wk_use_col_weights=gptq_wk_use_col_weights,
                gptq_gptaq_alpha=gptq_gptaq_alpha,
            )
        export_report = exporter.export_cohere_bundle(
            model_dir,
            staging_bundle,
            **export_kwargs,
        )
        if (
            resolve_stock_safetensors_path(model_dir) != audit.checkpoint
            or sha256_file(audit.checkpoint) != audit.sha256
        ):
            raise ValueError("Source checkpoint changed during export")
        report["export"] = export_report
        rss.mark("exported")

        # Step 3b: Direct disk audit of staged `.mlmodelc` + `cpu_head_v2` bundle before eval/promotion.
        report["bundle_verify"] = verify_cohere_bundle(
            staging_bundle,
            fp8_scales_path=fp8_file if fp8_file.is_file() else None,
            precision=precision,
            allow_missing_fp8_scales=allow_missing_fp8_scales,
            verify_sha256=True,
        )
        rss.mark("bundle_verified")
        fsm.dispatch(CoherePipelineEvent.EXPORT_OK)

        # Step 4: Quality & latency gates (promotion without --eval-stream requires explicit --skip-eval-gates).
        if eval_stream_bin is None and bench_bin is None:
            if not skip_eval_gates:
                raise ValueError("Cannot skip evaluation gates without skip_eval_gates=True")
            fsm.dispatch(CoherePipelineEvent.EVAL_SKIPPED)
            gates_passed = True
            report["gates"] = {"skipped": True, "skip_eval_gates": True}
        else:
            artifacts_dir = staging_parent / "gate_artifacts"
            artifacts_dir.mkdir(parents=True, exist_ok=True)
            gates_passed, gate_report = _run_quality_and_bench_gates(
                staging_model_root=staging_parent,
                precision=precision,
                eval_stream_bin=eval_stream_bin,
                bench_bin=bench_bin,
                baseline_quality_json=baseline_quality_json,
                baseline_bench_json=baseline_bench_json,
                lang=lang,
                snr_sweep=snr_sweep,
                eval_mode=eval_mode,
                artifacts_dir=artifacts_dir,
                baseline_quality_config=baseline_quality_config,
            )
            report["gates"] = gate_report
            rss.mark("gates_done")
            fsm.dispatch(CoherePipelineEvent.GATES_PASSED if gates_passed else CoherePipelineEvent.GATES_FAILED)

        # Step 5: Atomic promotion ONLY on pass; discard staging on fail/rollback.
        report["passed"] = bool(gates_passed)
        report["elapsed_s"] = round(time.time() - t_start, 3)
        report["fsm"] = {
            "state": fsm.snapshot().state.value,
            "transitions": fsm.snapshot().transitions,
            "trace": list(fsm.snapshot().trace),
        }
        if gates_passed:
            rss.mark("ready_to_promote")
            report["rss_hwm"] = rss.summary()
            pipe_report_path = staging_bundle / "cohere_pipeline_report.json"
            pipe_report_path.write_text(json.dumps({**report, "promoted": True}, indent=2) + "\n", encoding="utf-8")
            _record_file_in_bundle_manifest(staging_bundle, pipe_report_path)
            _atomic_promote_dir(staging_bundle, resolved_out)
            report["promoted"] = True
        else:
            rss.mark("rolled_back")
            report["rss_hwm"] = rss.summary()
        if report_json is not None:
            report_json.parent.mkdir(parents=True, exist_ok=True)
            report_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return report
    except Exception as exc:
        fsm.dispatch(CoherePipelineEvent.ERROR)
        rss.mark("failed")
        report["passed"] = False
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["elapsed_s"] = round(time.time() - t_start, 3)
        report["rss_hwm"] = rss.summary()
        report["fsm"] = {
            "state": fsm.snapshot().state.value,
            "transitions": fsm.snapshot().transitions,
            "trace": list(fsm.snapshot().trace),
        }
        if report_json is not None:
            report_json.parent.mkdir(parents=True, exist_ok=True)
            report_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        raise
    finally:
        if staging_parent is not None and staging_parent.exists():
            shutil.rmtree(staging_parent, ignore_errors=True)


def add_cohere_pipeline_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help="Source Cohere model directory containing config.json, tokenizer.json, and model.stock.safetensors.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Destination coreml_<precision> bundle directory (default: <model>/coreml_<precision>).",
    )
    parser.add_argument("--precision", choices=("q4", "q8"), default="q4", help="Encoder quantization precision.")
    parser.add_argument(
        "--buckets",
        default="112",
        help="Comma-separated encoder frame capacities (e.g. '112' or '32,112').",
    )
    parser.add_argument(
        "--multifunction",
        action="store_true",
        help=(
            "Merge multiple --buckets (e.g. '32,112') into shared-weight MultiFunction "
            ".mlmodelc stages (macOS 15+/iOS 18+, 1x disk size)."
        ),
    )
    parser.add_argument(
        "--decoder-q4",
        action="store_true",
        help="Quantize decoder layer projections to block-64 Q4 (Matrix4 v3, -39%% cpu_head), keeping lm_head Q8.",
    )
    parser.add_argument(
        "--decoder-q4-policy",
        choices=("none", "all", "keep_ffn_down_i8"),
        default=None,
        help=(
            "Decoder quantization policy: 'none' (v2 Matrix8), 'all' (v3 Q4_b64 layers + Matrix8 lm_head), or "
            "'keep_ffn_down_i8' (v3_hybrid Q4_b64 layers keeping SwiGLU ffn.down + lm_head in Matrix8 INT8)."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run immutable stock + token vitality + 3-tier outlier/rank-1 audit without CoreML compilation.",
    )
    parser.add_argument(
        "--allow-derived-source",
        action="store_true",
        help="Permit running on a non-stock derived checkpoint (default: fail loudly).",
    )
    parser.add_argument(
        "--allow-missing-fp8-scales",
        action="store_true",
        help="Explicitly allow running without fp8_scales.safetensors (skips fp8 MAC law checks).",
    )
    parser.add_argument(
        "--gptq-w4",
        action="store_true",
        help="Opt-in Sigma_X-GPTQ W4 quantization for W4_LUT body ops using activation Hessian calibration.",
    )
    parser.add_argument(
        "--calib-dir",
        type=Path,
        default=None,
        help="Directory or manifest.json of WAV calibration clips (required with --gptq-w4 unless --calib-clips).",
    )
    parser.add_argument(
        "--calib-clips",
        type=Path,
        nargs="+",
        default=None,
        help="Explicit WAV calibration clip path(s) for --gptq-w4.",
    )
    parser.add_argument(
        "--gptq-damp-rel",
        type=float,
        default=1e-2,
        help="Relative diagonal damping for Cholesky Hessian inversion in --gptq-w4.",
    )
    parser.add_argument(
        "--gptq-block-cols",
        type=int,
        default=64,
        help="Column block size for --gptq-w4 Cholesky error compensation.",
    )
    parser.add_argument(
        "--gptq-max-frames-per-clip",
        type=int,
        default=112,
        help="Max encoder frames per calibration chunk in --gptq-w4.",
    )
    parser.add_argument(
        "--no-gptq-actorder",
        action="store_true",
        help="Disable descending-Hessian-diagonal column ordering (actorder) in --gptq-w4.",
    )
    parser.add_argument(
        "--gptq-moment",
        choices=("uncentered", "centered"),
        default="uncentered",
        help="Activation second-moment matrix for --gptq-w4 (default: uncentered).",
    )
    parser.add_argument(
        "--gptq-bias-correction",
        action="store_true",
        help="Apply LS bias correction b_hat = b + (W - W_q) @ mu (required for --gptq-moment centered).",
    )
    parser.add_argument(
        "--gptq-skip-rtn-diag",
        action="store_true",
        help="Skip diagnostic RTN k-means baseline pass during --gptq-w4.",
    )
    parser.add_argument(
        "--no-gptq-multi-condition",
        action="store_true",
        help="Disable multi-condition room/cafe/reverb/low-SNR acoustic augmentation on --gptq-w4 calibration clips.",
    )
    parser.add_argument(
        "--no-gptq-oas-shrink",
        action="store_true",
        help="Disable Centered-OAS covariance shrinkage in --gptq-w4.",
    )
    parser.add_argument(
        "--no-gptq-jlens",
        action="store_true",
        help="Disable J-Lens Fisher row/frame weighting in --gptq-w4.",
    )
    parser.add_argument(
        "--no-gptq-split-qkv",
        action="store_true",
        help="Use unified QKV input moment instead of split Softmax-Fisher (H_Q, H_K, H_V) in --gptq-w4.",
    )
    parser.add_argument(
        "--gptq-wk-obc",
        action="store_true",
        help="Run full OBC Cholesky compensation on K projection in split QKV --gptq-w4.",
    )
    parser.add_argument(
        "--gptq-wk-use-col-weights",
        action="store_true",
        help="Weight K-projection LUT clustering by Hessian diagonal in split QKV --gptq-w4.",
    )
    parser.add_argument(
        "--gptq-gptaq-alpha",
        type=float,
        default=0.15,
        help="Teacher-student GPTAQ residual error cancellation gain in [0, 1] for --gptq-w4.",
    )
    parser.add_argument("--eval-stream", type=Path, default=None, help="eval-stream binary for quality gate.")
    parser.add_argument(
        "--skip-eval-gates",
        action="store_true",
        help="Explicitly allow promotion without --eval-stream quality gates (default: fail closed).",
    )
    parser.add_argument("--bench-bin", type=Path, default=None, help="Optional ane-dictate binary for latency gate.")
    parser.add_argument(
        "--baseline-quality-json",
        type=Path,
        default=None,
        help="Baseline eval-quality JSON for paired bootstrap + TOST non-inferiority gate.",
    )
    parser.add_argument(
        "--baseline-config",
        default=None,
        help="Optional baseline config key in --baseline-quality-json (e.g. cohere-coreml:q8:batch).",
    )
    parser.add_argument(
        "--baseline-bench-json",
        type=Path,
        default=None,
        help="Baseline bench/latency.py JSON for latency/RSS regression gate.",
    )
    parser.add_argument("--lang", default="en", help="Language passed to eval quality (default: en).")
    parser.add_argument("--no-snr-sweep", action="store_true", help="Disable --snr-sweep during quality gate.")
    parser.add_argument("--eval-mode", choices=("batch", "live"), default="batch", help="Eval mode for quality gate.")
    parser.add_argument("--json", type=Path, default=None, help="Optional output JSON report path.")

    sub = parser.add_subparsers(dest="cohere_subcommand", required=False)
    p_ver = sub.add_parser(
        CoherePipelineSubcommand.VERIFY.value,
        help=(
            "Audit an already-exported Cohere .mlmodelc + cpu_head_v2 bundle directly from disk "
            "(ANE Q8 fp8<150 MAC law, vitality, allowlist, Jetsam budget; no re-export)."
        ),
    )
    p_ver.add_argument("--bundle", type=Path, required=True, help="Exported coreml_<precision> bundle directory.")
    p_ver.add_argument(
        "--fp8-scales",
        type=Path,
        default=None,
        help="Optional explicit fp8_scales.safetensors path (default: <bundle> or <bundle>/..).",
    )
    p_ver.add_argument(
        "--precision",
        choices=("q4", "q8"),
        default=None,
        help="Expected bundle precision (default: manifest or inferred from MIL).",
    )
    p_ver.add_argument(
        "--allow-missing-fp8-scales",
        action="store_true",
        help="Explicitly allow auditing without fp8_scales.safetensors (skips fp8 MAC law checks).",
    )
    p_ver.add_argument(
        "--allow-legacy-ungauged",
        action="store_true",
        help="Explicitly permit auditing legacy bundles built without SwiGLU down / Conformer pw2 input gauges.",
    )
    sha_group = p_ver.add_mutually_exclusive_group()
    sha_group.add_argument(
        "--verify-sha256",
        dest="verify_sha256",
        action="store_true",
        default=True,
        help="Verify full SHA-256 digests for every file listed in bundle_manifest.json (default).",
    )
    sha_group.add_argument(
        "--no-verify-sha256",
        dest="verify_sha256",
        action="store_false",
        help="Skip full SHA-256 digest verification (schema & size checks still run).",
    )
    p_ver.add_argument(
        "--allow-missing-manifest",
        action="store_true",
        help="Explicitly permit auditing a bundle without bundle_manifest.json (requires --no-verify-sha256).",
    )
    p_ver.add_argument("--json", type=Path, default=None, help="Optional output JSON report path.")


def run_cohere_pipeline_args(args: argparse.Namespace) -> int:
    subcmd = getattr(args, "cohere_subcommand", None)
    if subcmd is not None:
        match CoherePipelineSubcommand(subcmd):
            case CoherePipelineSubcommand.VERIFY:
                res = verify_cohere_bundle(
                    args.bundle,
                    fp8_scales_path=args.fp8_scales,
                    precision=args.precision,
                    allow_missing_fp8_scales=bool(args.allow_missing_fp8_scales),
                    allow_legacy_ungauged=bool(getattr(args, "allow_legacy_ungauged", False)),
                    verify_sha256=bool(args.verify_sha256),
                    require_manifest=not bool(getattr(args, "allow_missing_manifest", False)),
                    report_json=args.json,
                )
                ml = res["mac_law"]
                tc = ml["tier_counts"]
                jb = res["jetsam_budget"]
                vit = res["cpu_head"]["vitality"]
                rss_mib = res["rss_hwm"]["peak_rss_mib"]
                print(
                    f"[cohere-pipeline verify] PASS variant={res['model_variant']} precision={res['precision']} "
                    f"buckets={res['buckets']} stages={res['stages_per_bucket']} "
                    f"FP16={tc['fp16']} Q8={tc['q8_channel']} W4={tc['w4_lut']} "
                    f"max_q8_fp8={ml['max_q8_fp8_scale']} vitality_cos={vit.get('max_unused_centroid_cos')} "
                    f"peak_rss={rss_mib:.1f} MiB elapsed={res['elapsed_s']}s"
                )
                print(
                    f"  jetsam: total={jb['max_single_bucket_bytes'] / (1024 * 1024):.1f} MiB "
                    f"(limit {jb['single_bucket_limit_bytes'] / (1024 * 1024):.0f} MiB), "
                    f"cpu_head={jb['cpu_head_bytes'] / (1024 * 1024):.1f} MiB, "
                    f"max_stage={jb['max_stage_bytes'] / (1024 * 1024):.1f} MiB"
                )
                return 0

    if args.model is None:
        raise ValueError("--model is required (or use `cohere-pipeline verify --bundle <dir>`)")
    buckets = tuple(int(x.strip()) for x in str(args.buckets).split(",") if x.strip())
    if not buckets:
        raise ValueError("--buckets must contain at least one positive integer")
    res = run_cohere_pipeline(
        args.model,
        args.out,
        precision=args.precision,
        buckets=buckets,
        multifunction=bool(getattr(args, "multifunction", False)),
        decoder_q4=bool(getattr(args, "decoder_q4", False)),
        decoder_q4_policy=getattr(args, "decoder_q4_policy", None),
        dry_run=bool(args.dry_run),
        allow_derived_source=bool(args.allow_derived_source),
        allow_missing_fp8_scales=bool(args.allow_missing_fp8_scales),
        gptq_w4=bool(getattr(args, "gptq_w4", False)),
        calib_dir=getattr(args, "calib_dir", None),
        calib_clips=tuple(args.calib_clips) if getattr(args, "calib_clips", None) else None,
        gptq_damp_rel=float(getattr(args, "gptq_damp_rel", 1e-2)),
        gptq_block_cols=int(getattr(args, "gptq_block_cols", 64)),
        gptq_max_frames_per_clip=int(getattr(args, "gptq_max_frames_per_clip", 112)),
        gptq_actorder=not bool(getattr(args, "no_gptq_actorder", False)),
        gptq_moment=str(getattr(args, "gptq_moment", "uncentered")),
        gptq_bias_correction=bool(getattr(args, "gptq_bias_correction", False)),
        gptq_compute_rtn_baseline=not bool(getattr(args, "gptq_skip_rtn_diag", False)),
        gptq_multi_condition=not bool(getattr(args, "no_gptq_multi_condition", False)),
        gptq_oas_shrink=not bool(getattr(args, "no_gptq_oas_shrink", False)),
        gptq_jlens=not bool(getattr(args, "no_gptq_jlens", False)),
        gptq_split_qkv_fisher=not bool(getattr(args, "no_gptq_split_qkv", False)),
        gptq_wk_obc=bool(getattr(args, "gptq_wk_obc", False)),
        gptq_wk_use_col_weights=bool(getattr(args, "gptq_wk_use_col_weights", False)),
        gptq_gptaq_alpha=float(getattr(args, "gptq_gptaq_alpha", 0.15)),
        eval_stream_bin=args.eval_stream,
        bench_bin=args.bench_bin,
        baseline_quality_json=args.baseline_quality_json,
        baseline_bench_json=args.baseline_bench_json,
        baseline_quality_config=args.baseline_config,
        skip_eval_gates=bool(getattr(args, "skip_eval_gates", False)),
        lang=str(args.lang),
        snr_sweep=not bool(args.no_snr_sweep),
        eval_mode=str(args.eval_mode),
        report_json=args.json,
    )
    wa = res["weight_audit"]
    vit = wa["vitality"]
    rss_mib = res["rss_hwm"]["peak_rss_mib"]
    status = "PASS" if res["passed"] else "FAIL"
    print(
        f"[cohere-pipeline] {status} state={res['fsm']['state']} promoted={res['promoted']} "
        f"FP16={wa['protected_fp16_count']} Q8={wa['protected_q8_count']} "
        f"vitality_cos={vit.get('max_unused_centroid_cos')} peak_rss={rss_mib:.1f} MiB elapsed={res['elapsed_s']}s"
    )
    if "export" in res and "jetsam_budget" in res["export"]:
        jb = res["export"]["jetsam_budget"]
        print(
            f"  jetsam: total={jb['max_single_bucket_bytes'] / (1024 * 1024):.1f} MiB "
            f"(limit {jb['single_bucket_limit_bytes'] / (1024 * 1024):.0f} MiB), "
            f"cpu_head={jb['cpu_head_bytes'] / (1024 * 1024):.1f} MiB, "
            f"max_stage={jb['max_stage_bytes'] / (1024 * 1024):.1f} MiB"
        )
    return 0 if res["passed"] else 1
