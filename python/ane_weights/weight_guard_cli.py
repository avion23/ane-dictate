"""Self-contained in-repo CoreML MILBlob & safetensors weight guard, WeightHealFSM healer, and receipt seal."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import mmap
import os
import struct
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

import numpy as np

from ane_weights.mil_audit import (
    MIL_BLOB_RE,
    MIL_FORBIDDEN_ANE_BINARY_POINT_RE,
    decode_milblob_tensor,
    index_milblob_v2,
    parse_mil_functions,
    verify_milblob_binding,
)
from ane_weights.safetensors_io import (
    STOCK_SAFETENSORS_NAME,
    read_safetensors_header,
    read_safetensors_metadata,
    sha256_file,
)

CLI_DESCRIPTION = "Run self-contained weight-guard audit, WeightHealFSM algebraic heal, or receipt verification."
ANE_FP16_SAFE_MAX = 32768.0
FP16_FINITE_MAX = 65504.0
RECEIPT_SCHEMA = "ane-dictate.weight-guard.receipt.v1"

_UNREPAIRABLE_CODES: frozenset[str] = frozenset(
    {
        "missing_artifact",
        "no_weight_artifacts_found",
        "corrupt_safetensors",
        "corrupt_coreml_stage",
        "non_finite_tensor",
        "dead_zero_tensor",
        "dead_zero_quant_scale",
        "negative_quant_scale",
        "orphan_quant_payload",
        "forbidden_int8_neg128",
        "forbidden_int4_neg8",
        "forbidden_ane_binary_point",
        "zero_scale_nonzero_quant",
        "quant_underflow_collapse",
        "rank1_spectral_collapse",
        "ane_fp16_mac_overflow",
        "untrained_uniform_weights",
        "collinear_rows_unrepairable",
    }
)


class WeightHealState(StrEnum):
    IDLE = "idle"
    DIAGNOSED = "diagnosed"
    PLANNED = "planned"
    APPLIED = "applied"
    DRY_RUN_DONE = "dry_run_done"
    VERIFIED_PASS = "verified_pass"
    BLOCKED_UNREPAIRABLE = "blocked_unrepairable"
    ROLLED_BACK = "rolled_back"


class WeightHealEvent(StrEnum):
    DIAGNOSE_CLEAN = "diagnose_clean"
    DIAGNOSE_REPAIRABLE = "diagnose_repairable"
    DIAGNOSE_UNREPAIRABLE = "diagnose_unrepairable"
    PLAN_READY = "plan_ready"
    DRY_RUN_COMPLETE = "dry_run_complete"
    OPS_APPLIED = "ops_applied"
    VERIFY_PASSED = "verify_passed"
    VERIFY_FAILED = "verify_failed"
    RESET = "reset"


class WeightHealEffect(StrEnum):
    NONE = "none"
    SYNTHESIZE_PLAN = "synthesize_plan"
    EXECUTE_OPS = "execute_ops"
    VERIFY_POST_REPAIR = "verify_post_repair"
    COMMIT_RECEIPT = "commit_receipt"
    ABORT_UNREPAIRABLE = "abort_unrepairable"
    ROLLBACK_CANDIDATE = "rollback_candidate"


@dataclass(frozen=True, slots=True)
class WeightHealSnapshot:
    state: WeightHealState
    transitions: int
    last_event: WeightHealEvent | None


def weight_heal_step(
    state: WeightHealState,
    event: WeightHealEvent,
) -> tuple[WeightHealState, WeightHealEffect]:
    """Pure exhaustive (State, Event) -> (NextState, Effect) transition table for weight healing."""
    match (state, event):
        case (_, WeightHealEvent.RESET):
            return WeightHealState.IDLE, WeightHealEffect.NONE
        case (WeightHealState.IDLE, WeightHealEvent.DIAGNOSE_CLEAN):
            return WeightHealState.VERIFIED_PASS, WeightHealEffect.COMMIT_RECEIPT
        case (WeightHealState.IDLE, WeightHealEvent.DIAGNOSE_REPAIRABLE):
            return WeightHealState.DIAGNOSED, WeightHealEffect.SYNTHESIZE_PLAN
        case (WeightHealState.IDLE, WeightHealEvent.DIAGNOSE_UNREPAIRABLE):
            return WeightHealState.BLOCKED_UNREPAIRABLE, WeightHealEffect.ABORT_UNREPAIRABLE
        case (WeightHealState.DIAGNOSED, WeightHealEvent.PLAN_READY):
            return WeightHealState.PLANNED, WeightHealEffect.EXECUTE_OPS
        case (WeightHealState.DIAGNOSED, WeightHealEvent.VERIFY_FAILED):
            return WeightHealState.ROLLED_BACK, WeightHealEffect.ROLLBACK_CANDIDATE
        case (WeightHealState.PLANNED, WeightHealEvent.DRY_RUN_COMPLETE):
            return WeightHealState.DRY_RUN_DONE, WeightHealEffect.NONE
        case (WeightHealState.PLANNED, WeightHealEvent.OPS_APPLIED):
            return WeightHealState.APPLIED, WeightHealEffect.VERIFY_POST_REPAIR
        case (WeightHealState.PLANNED, WeightHealEvent.VERIFY_FAILED):
            return WeightHealState.ROLLED_BACK, WeightHealEffect.ROLLBACK_CANDIDATE
        case (WeightHealState.APPLIED, WeightHealEvent.VERIFY_PASSED):
            return WeightHealState.VERIFIED_PASS, WeightHealEffect.COMMIT_RECEIPT
        case (WeightHealState.APPLIED, WeightHealEvent.VERIFY_FAILED):
            return WeightHealState.ROLLED_BACK, WeightHealEffect.ROLLBACK_CANDIDATE
        case (
            WeightHealState.IDLE
            | WeightHealState.DIAGNOSED
            | WeightHealState.PLANNED
            | WeightHealState.APPLIED
            | WeightHealState.DRY_RUN_DONE
            | WeightHealState.VERIFIED_PASS
            | WeightHealState.BLOCKED_UNREPAIRABLE
            | WeightHealState.ROLLED_BACK,
            WeightHealEvent.DIAGNOSE_CLEAN
            | WeightHealEvent.DIAGNOSE_REPAIRABLE
            | WeightHealEvent.DIAGNOSE_UNREPAIRABLE
            | WeightHealEvent.PLAN_READY
            | WeightHealEvent.DRY_RUN_COMPLETE
            | WeightHealEvent.OPS_APPLIED
            | WeightHealEvent.VERIFY_PASSED
            | WeightHealEvent.VERIFY_FAILED,
        ):
            return state, WeightHealEffect.NONE


class WeightHealFSM:
    """Single-owner introspectable FSM driving weight diagnosis, algebraic repair, and receipt emission."""

    def __init__(self) -> None:
        self._state = WeightHealState.IDLE
        self._transitions = 0
        self._last_event: WeightHealEvent | None = None

    def dispatch(self, event: WeightHealEvent) -> WeightHealEffect:
        nxt, eff = weight_heal_step(self._state, event)
        if nxt is not self._state:
            self._transitions += 1
            self._state = nxt
        self._last_event = event
        return eff

    def snapshot(self) -> WeightHealSnapshot:
        return WeightHealSnapshot(state=self._state, transitions=self._transitions, last_event=self._last_event)


def _atomic_write_bytes(dest: Path, payload: bytes) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=dest.parent,
            prefix=f".{dest.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, dest)
    except BaseException:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _resolve_coreml_stage_files(stage_dir: Path) -> tuple[Path, Path] | None:
    direct_mil = stage_dir / "model.mil"
    direct_blob = stage_dir / "weights" / "weight.bin"
    if direct_mil.is_file() and direct_blob.is_file():
        return direct_mil, direct_blob
    pkg_root = stage_dir / "Data" / "com.apple.CoreML"
    pkg_blob = pkg_root / "weights" / "weight.bin"
    if pkg_blob.is_file():
        pkg_mil = pkg_root / "model.mil"
        if pkg_mil.is_file():
            return pkg_mil, pkg_blob
        pkg_spec = pkg_root / "model.mlmodel"
        if pkg_spec.is_file():
            return pkg_spec, pkg_blob
    return None


def compute_artifact_weight_sha256(target: Path) -> str:
    """Computes file SHA-256 or deterministic Merkle SHA-256 over all weight & MIL files in a bundle."""
    resolved = target.expanduser().resolve()
    if resolved.is_file():
        return sha256_file(resolved)
    if not resolved.is_dir():
        raise FileNotFoundError(f"Weight artifact does not exist: {resolved}")
    weight_files: list[Path] = []
    stage_files = _resolve_coreml_stage_files(resolved)
    if stage_files is not None:
        weight_files.extend(stage_files)
    else:
        for child in sorted(resolved.iterdir()):
            if child.is_file() and child.suffix == ".safetensors":
                weight_files.append(child)
            elif child.is_dir() and child.suffix in (".mlmodelc", ".mlpackage"):
                sub_pair = _resolve_coreml_stage_files(child)
                if sub_pair is not None:
                    weight_files.extend(sub_pair)
    if not weight_files:
        raise ValueError(f"No .safetensors or CoreML MIL/weight.bin files found under {resolved}")
    merkle = hashlib.sha256()
    for wf in sorted(weight_files, key=lambda p: p.relative_to(resolved).as_posix()):
        rel = wf.relative_to(resolved).as_posix()
        size = wf.stat().st_size
        merkle.update(f"{rel}\0{size}\0{sha256_file(wf)}\n".encode())
    return merkle.hexdigest()


def _decode_st_tensor_f32(raw_bytes: bytes, dtype: str, shape: tuple[int, ...]) -> np.ndarray | None:
    if dtype == "F32":
        return np.frombuffer(raw_bytes, dtype="<f4").reshape(shape).astype(np.float32, copy=True)
    if dtype == "F16":
        return np.frombuffer(raw_bytes, dtype="<f2").reshape(shape).astype(np.float32)
    if dtype == "BF16":
        u16 = np.frombuffer(raw_bytes, dtype="<u2")
        u32 = u16.astype(np.uint32) << np.uint32(16)
        return u32.view("<f4").reshape(shape).copy()
    if dtype == "F64":
        return np.frombuffer(raw_bytes, dtype="<f8").reshape(shape).astype(np.float32)
    return None


def _encode_st_tensor_bytes(arr_f32: np.ndarray, dtype: str) -> bytes:
    if dtype == "F32":
        return np.ascontiguousarray(arr_f32, dtype="<f4").tobytes()
    if dtype == "F16":
        return np.ascontiguousarray(arr_f32, dtype="<f2").tobytes()
    if dtype == "F64":
        return np.ascontiguousarray(arr_f32, dtype="<f8").tobytes()
    if dtype == "BF16":
        u32 = np.ascontiguousarray(arr_f32, dtype="<f4").view(np.uint32)
        lsb = (u32 >> np.uint32(16)) & np.uint32(1)
        rounded = u32 + np.uint32(0x7FFF) + lsb
        bf16 = (rounded >> np.uint32(16)).astype("<u2")
        return bf16.tobytes()
    raise ValueError(f"Unsupported floating dtype for algebraic healing: {dtype!r}")


def _excess_kurtosis_f64(flat: np.ndarray) -> float:
    if flat.size < 16:
        return 0.0
    var = float(np.var(flat))
    if var <= 1e-18:
        return 0.0
    centered = flat - float(np.mean(flat))
    return float(np.mean(centered**4) / (var * var) - 3.0)


def _fast_stable_rank_f64(mat: np.ndarray, *, n_iters: int = 12) -> float:
    """Deterministic O(m*n) power-iteration stable rank ||W||_F^2 / ||W||_2^2 in float64."""
    w = np.asarray(mat, dtype=np.float64)
    frob2 = float(np.sum(w * w))
    if frob2 <= 1e-30:
        return 0.0
    cols = int(w.shape[1])
    v = np.ones(cols, dtype=np.float64) + np.arange(cols, dtype=np.float64) * 1e-3
    v /= float(np.linalg.norm(v))
    for _ in range(n_iters):
        u = w @ v
        nu = float(np.linalg.norm(u))
        if nu <= 1e-30:
            return 0.0
        u /= nu
        v = w.T @ u
        nv = float(np.linalg.norm(v))
        if nv <= 1e-30:
            return 0.0
        v /= nv
    smax = float(np.linalg.norm(w @ v))
    return frob2 / max(smax * smax, 1e-30)


def _quant_zero_frac_and_entropy_bits(codes_flat: np.ndarray, *, zero_code: int, n_bins: int) -> tuple[float, float]:
    """Computes (zero_fraction, shannon_entropy_bits) for discrete integer codes in [0, n_bins)."""
    total = int(codes_flat.size)
    if total == 0:
        return 0.0, 0.0
    counts = np.bincount(codes_flat, minlength=n_bins)
    zero_frac = float(counts[zero_code]) / float(total)
    nz_counts = counts[counts > 0].astype(np.float64)
    probs = nz_counts / float(total)
    entropy = float(-np.sum(probs * np.log2(probs)))
    return zero_frac, entropy


def _max_offdiag_abs_cos(mat: np.ndarray) -> float:
    if mat.ndim != 2 or mat.shape[0] < 2 or mat.shape[0] > 512:
        return 0.0
    f64 = np.asarray(mat, dtype=np.float64)
    norms = np.linalg.norm(f64, axis=1)
    active = f64[norms > 1e-8]
    if active.shape[0] < 2:
        return 0.0
    unit = active / np.linalg.norm(active, axis=1, keepdims=True)
    gram = np.abs(unit @ unit.T)
    np.fill_diagonal(gram, 0.0)
    return float(np.max(gram))


def _is_slot_query_table_name(name: str) -> bool:
    low = name.lower()
    if any(tok in low for tok in ("proj", "linear", "conv", "norm", "head", "gate", "down", "bias")):
        return False
    return "query" in low or "queries" in low or "slot" in low


def _decollapse_slot_rows_leader_preserving(
    mat_f32: np.ndarray,
    *,
    cos_threshold: float = 0.995,
    rng: np.random.Generator,
) -> np.ndarray:
    """Repairs only collapsed duplicate rows in span(leaders)^perp, keeping all healthy leader rows bit-exact."""
    rows, dim = mat_f32.shape
    if rows > dim:
        raise ValueError(f"Cannot orthogonally decollapse {rows} slot rows in dimension {dim} (rows > dim)")
    out = mat_f32.copy()
    f64 = mat_f32.astype(np.float64)
    norms = np.linalg.norm(f64, axis=1)

    leader_units: list[np.ndarray] = []
    collapsed_indices: list[int] = []
    for idx in range(rows):
        n_i = float(norms[idx])
        if n_i <= 1e-8:
            collapsed_indices.append(idx)
            continue
        u_i = f64[idx] / n_i
        if any(abs(float(np.dot(u_i, u_prev))) > cos_threshold for u_prev in leader_units):
            collapsed_indices.append(idx)
        else:
            leader_units.append(u_i)

    if not collapsed_indices:
        return out

    # Build an orthonormal basis Q of span(leaders) via two-pass modified Gram-Schmidt.
    basis: list[np.ndarray] = []
    for u in leader_units:
        v = u.copy()
        for _ in range(2):
            for b in basis:
                v -= float(np.dot(v, b)) * b
        nv = float(np.linalg.norm(v))
        if nv > 1e-10:
            basis.append(v / nv)

    mean_norm = float(np.mean(norms[norms > 1e-8])) if np.any(norms > 1e-8) else math.sqrt(float(dim)) * 0.02
    for idx in collapsed_indices:
        target_norm = float(norms[idx]) if float(norms[idx]) > 1e-8 else mean_norm
        chosen: np.ndarray | None = None
        for _attempt in range(16):
            cand = rng.standard_normal(dim)
            for _ in range(2):
                for b in basis:
                    cand -= float(np.dot(cand, b)) * b
            nc = float(np.linalg.norm(cand))
            if nc > 1e-7:
                chosen = cand / nc
                break
        if chosen is None:
            raise ValueError(f"Orthogonal complement exhausted while repairing slot row {idx} in shape {mat_f32.shape}")
        basis.append(chosen)
        out[idx] = (chosen * target_norm).astype(np.float32)

    return out


def _bernoulli_entropy_bits(p1: float) -> float:
    if p1 <= 0.0 or p1 >= 1.0:
        return 0.0
    p0 = 1.0 - p1
    return -(p1 * math.log2(p1) + p0 * math.log2(p0))


def _unpack_and_dequantize_matrix1(
    w1_u8: np.ndarray, s1_arr: np.ndarray, b1_arr: np.ndarray, g1_arr: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Unpacks active [rows, cols] 0/1 sign bits and reconstructs [rows, cols] FP32 Matrix1 operator."""
    rows, n_blocks = s1_arr.shape
    cols = n_blocks * 64
    n_tiles = (rows + 31) // 32
    tiles = np.asarray(w1_u8, dtype=np.uint8).reshape(n_tiles, n_blocks, 16, 16)
    lo = tiles & np.uint8(0x0F)
    hi = tiles >> np.uint8(4)
    shifts = np.array([0, 1, 2, 3], dtype=np.uint8).reshape(1, 1, 1, 1, 4)
    lo_bits = ((lo[:, :, :, :, None] >> shifts) & np.uint8(1)).transpose(0, 3, 1, 2, 4)
    hi_bits = ((hi[:, :, :, :, None] >> shifts) & np.uint8(1)).transpose(0, 3, 1, 2, 4)
    neg_bits = np.concatenate([lo_bits, hi_bits], axis=1).reshape(n_tiles * 32, cols)[:rows]
    sgn = np.where(neg_bits == 0, np.float32(1.0), np.float32(-1.0)).reshape(rows, n_blocks, 64)
    gg = np.asarray(g1_arr, dtype=np.float32).reshape(1, n_blocks, 64)
    s1 = np.asarray(s1_arr, dtype=np.float32)[:, :, None]
    b1 = np.asarray(b1_arr, dtype=np.float32)[:, :, None]
    w_rec = (b1 + s1 * sgn * gg).reshape(rows, cols).astype(np.float32)
    return neg_bits, w_rec


def _is_untrained_uniform_2d(arr: np.ndarray) -> bool:
    """Distinguishes untrained uniform U[-a, +a] init from trained 1-bit/2-bit bimodal QAT float weights."""
    flat = arr.astype(np.float64).ravel()
    if flat.size < 256:
        return False
    mu = float(np.mean(flat))
    centered = flat - mu
    std = math.sqrt(float(np.mean(centered * centered)))
    if std <= 1e-12:
        return False
    kurt = float(np.mean((centered / std) ** 4) - 3.0)
    if not (-1.45 <= kurt < -1.10):
        return False
    origin_frac = float(np.mean(np.abs(centered) < (0.25 * std)))
    return origin_frac >= 0.095


def _bounded_swiglu_k_opt(
    up_arr: np.ndarray,
    dn_arr: np.ndarray,
    bias_up: np.ndarray | None,
    *,
    ane_fp16: bool,
) -> int:
    """Computes capacity-safe dyadic exponent k in [-6, 6] balancing ||W_up||_F and ||W_down||_F."""
    u_norm = float(np.linalg.norm(up_arr.astype(np.float64)))
    d_norm = float(np.linalg.norm(dn_arr.astype(np.float64)))
    if u_norm <= 1e-9 or d_norm <= 1e-9:
        return 0
    k_raw = max(-6, min(6, int(np.rint(math.log2(math.sqrt(u_norm / d_norm))))))
    if k_raw == 0:
        return 0
    ceil_val = 0.5 * ANE_FP16_SAFE_MAX if ane_fp16 else 1e30
    u_max = float(np.max(np.abs(up_arr)))
    if bias_up is not None and bias_up.size > 0:
        u_max = max(u_max, float(np.max(np.abs(bias_up))))
    d_max = float(np.max(np.abs(dn_arr)))
    step = 1 if k_raw > 0 else -1
    for k_cand in range(k_raw, 0, -step):
        scale = float(2.0**k_cand)
        if (u_max / scale) <= ceil_val and (d_max * scale) <= ceil_val and (u_max / scale) >= 2.0**-20:
            return k_cand
    return 0


def _is_exempt_zero_tensor(name: str, zero_names: set[str]) -> bool:
    low = name.lower()
    if low.endswith((".bias", "_b", ".b")) or "bias" in low or "offset" in low or "pos" in low:
        return True
    if "lora_a" in low:
        b_partner = name.replace("lora_a", "lora_b").replace("lora_A", "lora_B")
        if b_partner in zero_names:
            return True
    if "layer_downs" in low:
        up_partner = name.replace("layer_downs", "layer_ups")
        gate_partner = name.replace("layer_downs", "layer_gates")
        if up_partner in zero_names or gate_partner in zero_names:
            return True
    return False


def _audit_safetensors_file(
    st_path: Path,
    *,
    ane_fp16: bool,
    strict_trained: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    blocking: list[dict[str, Any]] = []
    advisory: list[dict[str, Any]] = []
    try:
        header, data_offset = read_safetensors_header(st_path)
    except (OSError, ValueError, struct.error) as exc:
        blocking.append({"code": "corrupt_safetensors", "target": st_path.name, "detail": str(exc)})
        return blocking, advisory, 0

    raw_file = st_path.read_bytes()
    entries = {k: v for k, v in header.items() if k != "__metadata__"}
    if not entries:
        blocking.append({"code": "no_weight_artifacts_found", "target": st_path.name, "detail": "0 tensors"})
        return blocking, advisory, 0

    float_tensors: dict[str, np.ndarray] = {}
    int_tensors: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
    zero_float_names: set[str] = set()
    for name, spec in sorted(entries.items()):
        if not isinstance(spec, Mapping):
            blocking.append({"code": "corrupt_safetensors", "target": name, "detail": "invalid tensor descriptor"})
            continue
        dtype = str(spec.get("dtype", ""))
        shape = tuple(int(d) for d in spec.get("shape", ()))
        lo, hi = (int(x) for x in spec.get("data_offsets", (0, 0)))
        if lo < 0 or hi < lo or data_offset + hi > len(raw_file):
            blocking.append({"code": "corrupt_safetensors", "target": name, "detail": "out-of-bounds data_offsets"})
            continue
        blob = raw_file[data_offset + lo : data_offset + hi]
        arr_f = _decode_st_tensor_f32(blob, dtype, shape)
        if arr_f is not None:
            if not bool(np.isfinite(arr_f).all()):
                blocking.append({"code": "non_finite_tensor", "target": name, "dtype": dtype})
                continue
            float_tensors[name] = arr_f
            if arr_f.size > 0 and float(np.max(np.abs(arr_f))) <= 1e-12:
                zero_float_names.add(name)
        else:
            int_tensors[name] = (dtype, shape, blob)

    # Detect orphan quantized payloads missing their scale tensor
    for int_name in sorted(int_tensors):
        if int_name.endswith(".q") and (int_name[: -len(".q")] + ".scale") not in float_tensors:
            blocking.append({"code": "orphan_quant_payload", "target": int_name, "missing_scale": ".scale"})
        elif int_name.endswith(".q4") and (int_name[: -len(".q4")] + ".s4") not in float_tensors:
            blocking.append({"code": "orphan_quant_payload", "target": int_name, "missing_scale": ".s4"})
        elif int_name.endswith(".w1"):
            base_w1 = int_name[: -len(".w1")]
            for req_s in (".s1", ".b1", ".g1"):
                if (base_w1 + req_s) not in float_tensors:
                    blocking.append({"code": "orphan_quant_payload", "target": int_name, "missing_scale": req_s})

    # Check Matrix8 (.scale + .q) and Matrix4 (.s4 + .q4) quantized pairs + continuous tensors
    for name, arr in sorted(float_tensors.items()):
        if name.endswith(".scale"):
            if arr.size > 0 and float(np.min(arr)) < 0.0:
                blocking.append({"code": "negative_quant_scale", "target": name})
            if arr.size > 0 and float(np.max(arr)) <= 1e-12:
                blocking.append({"code": "dead_zero_quant_scale", "target": name})
            q_key = name[: -len(".scale")] + ".q"
            if q_key not in int_tensors:
                blocking.append({"code": "orphan_quant_payload", "target": name, "missing_payload": q_key})
            else:
                q_dt, q_shape, q_blob = int_tensors[q_key]
                if q_dt == "I8":
                    q_i8 = np.frombuffer(q_blob, dtype=np.int8).reshape(q_shape)
                    if bool(np.any(q_i8 == -128)):
                        blocking.append({"code": "forbidden_int8_neg128", "target": q_key})
                    if not bool(np.any(q_i8 != 0)):
                        blocking.append({"code": "dead_zero_tensor", "target": q_key})
                    elif q_i8.size >= 256:
                        zf8, ent8 = _quant_zero_frac_and_entropy_bits(
                            (q_i8.ravel().astype(np.int16) + 128), zero_code=128, n_bins=256
                        )
                        if zf8 > 0.985 and ent8 < 0.15:
                            blocking.append(
                                {
                                    "code": "quant_underflow_collapse",
                                    "target": q_key,
                                    "zero_frac": round(zf8, 5),
                                    "entropy_bits": round(ent8, 4),
                                }
                            )
                    if arr.ndim == 1 and q_i8.ndim == 2 and arr.shape[0] == q_i8.shape[0]:
                        zero_rows = arr == 0.0
                        if bool(np.any(zero_rows)) and bool(np.any(q_i8[zero_rows] != 0)):
                            blocking.append({"code": "zero_scale_nonzero_quant", "target": q_key})
            continue

        if name.endswith(".s4"):
            if arr.size > 0 and float(np.min(arr)) < 0.0:
                blocking.append({"code": "negative_quant_scale", "target": name})
            if arr.size > 0 and float(np.max(arr)) <= 1e-12:
                blocking.append({"code": "dead_zero_quant_scale", "target": name})
            q4_key = name[: -len(".s4")] + ".q4"
            if q4_key not in int_tensors:
                blocking.append({"code": "orphan_quant_payload", "target": name, "missing_payload": q4_key})
            else:
                q4_dt, q4_shape, q4_blob = int_tensors[q4_key]
                if (
                    q4_dt != "U8"
                    or len(q4_shape) != 2
                    or q4_shape[1] % 32 != 0
                    or arr.shape != (q4_shape[0], q4_shape[1] // 32)
                ):
                    blocking.append(
                        {"code": "corrupt_safetensors", "target": q4_key, "detail": f"bad Matrix4 shape {q4_shape}"}
                    )
                else:
                    q4_u8 = np.frombuffer(q4_blob, dtype=np.uint8).reshape(q4_shape[0], arr.shape[1], 32)
                    lo_nib = q4_u8 & np.uint8(0x0F)
                    hi_nib = q4_u8 >> np.uint8(4)
                    # Symmetric Matrix4 maps q in [-7, +7] -> u4 = q + 8 in [1, 15]; nibble 0 (q = -8) is forbidden.
                    if bool(np.any(lo_nib == 0)) or bool(np.any(hi_nib == 0)):
                        blocking.append({"code": "forbidden_int4_neg8", "target": q4_key})
                    if bool(np.all(q4_u8 == np.uint8(0x88))):
                        blocking.append({"code": "dead_zero_tensor", "target": q4_key})
                    elif q4_u8.size * 2 >= 256:
                        nibs = np.concatenate([lo_nib.ravel(), hi_nib.ravel()])
                        zf4, ent4 = _quant_zero_frac_and_entropy_bits(nibs, zero_code=8, n_bins=16)
                        if zf4 > 0.985 and ent4 < 0.15:
                            blocking.append(
                                {
                                    "code": "quant_underflow_collapse",
                                    "target": q4_key,
                                    "zero_frac": round(zf4, 5),
                                    "entropy_bits": round(ent4, 4),
                                }
                            )
                    zero_blocks = arr == 0.0
                    if bool(np.any(zero_blocks)) and bool(np.any(q4_u8[zero_blocks] != np.uint8(0x88))):
                        blocking.append({"code": "zero_scale_nonzero_quant", "target": q4_key})
            continue

        if name.endswith(".b1"):
            w1_key = name[: -len(".b1")] + ".w1"
            if w1_key not in int_tensors:
                blocking.append({"code": "orphan_quant_payload", "target": name, "missing_payload": w1_key})
            continue

        if name.endswith(".g1"):
            if arr.size > 0 and float(np.min(arr)) < 0.0:
                blocking.append({"code": "negative_quant_scale", "target": name})
            if arr.size > 0 and float(np.max(arr)) <= 1e-12:
                blocking.append({"code": "dead_zero_quant_scale", "target": name})
            w1_key = name[: -len(".g1")] + ".w1"
            if w1_key not in int_tensors:
                blocking.append({"code": "orphan_quant_payload", "target": name, "missing_payload": w1_key})
            continue

        if name.endswith(".s1"):
            if arr.size > 0 and float(np.min(arr)) < 0.0:
                blocking.append({"code": "negative_quant_scale", "target": name})
            if arr.size > 0 and float(np.max(arr)) <= 1e-12:
                blocking.append({"code": "dead_zero_quant_scale", "target": name})
            base_w1 = name[: -len(".s1")]
            w1_key = base_w1 + ".w1"
            b1_arr = float_tensors.get(base_w1 + ".b1")
            g1_arr = float_tensors.get(base_w1 + ".g1")
            if w1_key not in int_tensors or b1_arr is None or g1_arr is None:
                blocking.append({"code": "orphan_quant_payload", "target": name, "missing_payload": w1_key})
            else:
                w1_dt, w1_shape, w1_blob = int_tensors[w1_key]
                rows_1 = arr.shape[0] if arr.ndim == 2 else -1
                n_blk_1 = arr.shape[1] if arr.ndim == 2 else -1
                exp_tiles = (rows_1 + 31) // 32 if rows_1 > 0 else -1
                if (
                    w1_dt != "U8"
                    or arr.ndim != 2
                    or b1_arr.shape != arr.shape
                    or g1_arr.shape != (n_blk_1 * 64,)
                    or w1_shape != (exp_tiles, n_blk_1 * 256)
                ):
                    blocking.append(
                        {"code": "corrupt_safetensors", "target": w1_key, "detail": f"bad Matrix1 shape {w1_shape}"}
                    )
                else:
                    w1_u8 = np.frombuffer(w1_blob, dtype=np.uint8)
                    neg_bits, w1_rec = _unpack_and_dequantize_matrix1(w1_u8, arr, b1_arr, g1_arr)
                    if neg_bits.size >= 256:
                        p1 = float(np.mean(neg_bits))
                        ent1 = _bernoulli_entropy_bits(p1)
                        dom_frac = max(p1, 1.0 - p1)
                        s1_zf = float(np.mean(arr == 0.0))
                        if (dom_frac > 0.990 and ent1 < 0.08) or s1_zf > 0.985:
                            blocking.append(
                                {
                                    "code": "quant_underflow_collapse",
                                    "target": w1_key,
                                    "zero_frac": round(max(dom_frac, s1_zf), 5),
                                    "entropy_bits": round(ent1, 4),
                                }
                            )
                    if min(w1_rec.shape) >= 16 and float(np.linalg.norm(w1_rec)) > 1e-9:
                        sr1 = _fast_stable_rank_f64(w1_rec)
                        if sr1 < 1.05:
                            r1_issue = {
                                "code": "rank1_spectral_collapse",
                                "target": w1_key,
                                "stable_rank": round(sr1, 4),
                            }
                            if strict_trained:
                                blocking.append(r1_issue)
                            else:
                                advisory.append(r1_issue)
            continue

        if arr.size == 0:
            continue
        max_abs = float(np.max(np.abs(arr)))
        if max_abs <= 1e-12:
            if _is_exempt_zero_tensor(name, zero_float_names):
                advisory.append({"code": "inactive_or_bias_zero_tensor", "target": name})
            else:
                blocking.append({"code": "dead_zero_tensor", "target": name})
            continue

        is_cpu_only = name.startswith(("dec.", "lm_head", "special_embed"))
        if ane_fp16 and not is_cpu_only and max_abs > ANE_FP16_SAFE_MAX:
            blocking.append({"code": "ane_fp16_mac_overflow", "target": name, "max_abs": round(max_abs, 3)})

        low = name.lower()
        if arr.ndim == 2 and ("cov" in low or "precision" in low) and arr.shape[0] == arr.shape[1]:
            f64 = arr.astype(np.float64)
            asym = float(np.max(np.abs(f64 - f64.T)))
            eigs = np.linalg.eigvalsh(0.5 * (f64 + f64.T))
            min_eig = float(eigs[0])
            max_eig = float(eigs[-1])
            if asym > 1e-4 or min_eig <= 1e-7 or (max_eig / max(min_eig, 1e-15)) > 1e5:
                blocking.append(
                    {
                        "code": "ill_conditioned_spd",
                        "target": name,
                        "min_eig": min_eig,
                        "asym": asym,
                    }
                )
        elif arr.ndim == 2 and 2 <= arr.shape[0] <= 256 and arr.shape[1] >= 8 and _is_slot_query_table_name(name):
            cos_max = _max_offdiag_abs_cos(arr)
            if cos_max > 0.995:
                code_name = "collinear_rows" if arr.shape[0] <= arr.shape[1] else "collinear_rows_unrepairable"
                blocking.append({"code": code_name, "target": name, "max_cos": round(cos_max, 5)})
        elif arr.ndim == 2 and min(arr.shape) >= 16:
            s_rank = _fast_stable_rank_f64(arr)
            if s_rank < 1.05:
                issue = {"code": "rank1_spectral_collapse", "target": name, "stable_rank": round(s_rank, 4)}
                if strict_trained:
                    blocking.append(issue)
                else:
                    advisory.append(issue)
            if arr.size >= 256:
                flat64 = arr.astype(np.float64).ravel()
                kurt = _excess_kurtosis_f64(flat64)
                if kurt > 1000.0:
                    rms = math.sqrt(max(float(np.mean(flat64 * flat64)), 1e-30))
                    advisory.append(
                        {
                            "code": "heavy_tailed_kurtosis",
                            "target": name,
                            "excess_kurtosis": round(kurt, 2),
                            "crest_factor": round(max_abs / rms, 2),
                        }
                    )

    # SwiGLU 2^k gauge check across fused (.gate_up + .down) and split (.up[_proj] + .down[_proj]) pairs
    for name, gu in sorted(float_tensors.items()):
        if name.endswith(".gate_up.weight") and gu.ndim == 2 and gu.shape[0] % 2 == 0:
            pfx = name[: -len(".gate_up.weight")]
            dn_name = pfx + ".down.weight"
            dn = float_tensors.get(dn_name)
            if dn is not None and dn.ndim == 2 and dn.shape[1] == gu.shape[0] // 2:
                half = gu.shape[0] // 2
                gu_bias_name = pfx + ".gate_up.bias"
                gu_bias = float_tensors.get(gu_bias_name)
                b_up = gu_bias[half:] if (gu_bias is not None and gu_bias.shape == (gu.shape[0],)) else None
                is_cpu_only = name.startswith(("dec.", "lm_head", "special_embed"))
                k_opt = _bounded_swiglu_k_opt(gu[half:], dn, b_up, ane_fp16=(ane_fp16 and not is_cpu_only))
                if abs(k_opt) >= 2:
                    blocking.append(
                        {
                            "code": "swiglu_gauge_imbalance",
                            "layout": "fused",
                            "target": pfx,
                            "gate_up": name,
                            "gate_up_bias": gu_bias_name if b_up is not None else None,
                            "down": dn_name,
                            "k_opt": k_opt,
                        }
                    )
        else:
            for up_suf, dn_suf, up_b_suf in (
                (".up_proj.weight", ".down_proj.weight", ".up_proj.bias"),
                (".up.weight", ".down.weight", ".up.bias"),
            ):
                if name.endswith(up_suf) and gu.ndim == 2:
                    pfx = name[: -len(up_suf)]
                    if (pfx + ".gate_up.weight") in float_tensors:
                        break
                    dn_name = pfx + dn_suf
                    dn = float_tensors.get(dn_name)
                    if dn is not None and dn.ndim == 2 and dn.shape[1] == gu.shape[0]:
                        up_b_name = pfx + up_b_suf
                        b_up = float_tensors.get(up_b_name)
                        if b_up is not None and b_up.shape != (gu.shape[0],):
                            b_up = None
                        is_cpu_only = name.startswith(("dec.", "lm_head", "special_embed"))
                        k_opt = _bounded_swiglu_k_opt(gu, dn, b_up, ane_fp16=(ane_fp16 and not is_cpu_only))
                        if abs(k_opt) >= 2:
                            blocking.append(
                                {
                                    "code": "swiglu_gauge_imbalance",
                                    "layout": "split",
                                    "target": pfx,
                                    "up": name,
                                    "up_bias": up_b_name if b_up is not None else None,
                                    "down": dn_name,
                                    "k_opt": k_opt,
                                }
                            )
                    break

    if strict_trained:
        uniform_2d = [
            name
            for name, arr in sorted(float_tensors.items())
            if not name.endswith((".scale", ".s4", ".s1", ".b1", ".g1"))
            and arr.ndim == 2
            and arr.size >= 256
            and float(np.linalg.norm(arr)) > 1e-6
            and _is_untrained_uniform_2d(arr)
        ]
        if len(uniform_2d) >= 2:
            blocking.append({"code": "untrained_uniform_weights", "targets": uniform_2d[:8]})

    return blocking, advisory, len(entries)


def _audit_coreml_stage(
    stage_dir: Path, *, ane_fp16: bool
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    blocking: list[dict[str, Any]] = []
    advisory: list[dict[str, Any]] = []
    pair = _resolve_coreml_stage_files(stage_dir)
    if pair is None:
        return (
            [{"code": "corrupt_coreml_stage", "target": stage_dir.name, "detail": "missing model.mil/weight.bin"}],
            [],
            0,
        )
    mil_path, blob_path = pair
    if mil_path.name == "model.mlmodel":
        try:
            if mil_path.stat().st_size < 16:
                return (
                    [{"code": "corrupt_coreml_stage", "target": stage_dir.name, "detail": "truncated model.mlmodel"}],
                    [],
                    0,
                )
            with blob_path.open("rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                records = index_milblob_v2(mm, blob_path)
                checked_blobs = 0
                non_zero_records = 0
                for off, (rec_dt, pbytes, dstart, _pad) in sorted(records.items()):
                    checked_blobs += 1
                    if rec_dt == 1:
                        arr = np.frombuffer(mm, dtype="<f2", count=pbytes // 2, offset=dstart).astype(np.float32)
                        amax = float(np.max(np.abs(arr))) if arr.size > 0 else 0.0
                        if amax > 0.0:
                            non_zero_records += 1
                        if ane_fp16 and amax > ANE_FP16_SAFE_MAX:
                            blocking.append(
                                {
                                    "code": "ane_fp16_mac_overflow",
                                    "target": f"{stage_dir.name}:off={off}",
                                    "max_abs": round(amax, 3),
                                }
                            )
                    elif rec_dt == 2:
                        arr32 = np.frombuffer(mm, dtype="<f4", count=pbytes // 4, offset=dstart)
                        if arr32.size > 0 and float(np.max(np.abs(arr32))) > 0.0:
                            non_zero_records += 1
                    elif rec_dt == 4:
                        q_i8 = np.frombuffer(mm, dtype=np.int8, count=pbytes, offset=dstart)
                        if bool(np.any(q_i8 == -128)):
                            blocking.append(
                                {"code": "forbidden_int8_neg128", "target": f"{stage_dir.name}:off={off}"}
                            )
                        if bool(np.any(q_i8 != 0)):
                            non_zero_records += 1
                    else:
                        non_zero_records += 1
                if checked_blobs > 0 and non_zero_records == 0:
                    blocking.append({"code": "dead_zero_tensor", "target": f"{stage_dir.name}:weight.bin"})
        except (OSError, ValueError, struct.error) as exc:
            blocking.append({"code": "corrupt_coreml_stage", "target": stage_dir.name, "detail": str(exc)})
            return blocking, [], 0
        return blocking, advisory, checked_blobs
    try:
        mil_head_text = mil_path.read_text(encoding="utf-8")
        if "ANEBinaryPoint" in mil_head_text and MIL_FORBIDDEN_ANE_BINARY_POINT_RE.search(mil_head_text) is not None:
            blocking.append(
                {
                    "code": "forbidden_ane_binary_point",
                    "target": f"{stage_dir.name}:model.mil",
                    "detail": "private ANEBinaryPoint attribute crashes CoreML.framework (SIGSEGV)",
                }
            )
            return blocking, [], 0
        del mil_head_text
        funcs = parse_mil_functions(mil_path)
        seen_lut_offsets: set[int] = set()
        with blob_path.open("rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            records = index_milblob_v2(mm, blob_path)
            checked_blobs = 0
            for fn_name, (_params, ops_by_name, _vars, _ret) in sorted(funcs.items()):
                for op_name, (op_type, _var, args, attrs) in sorted(ops_by_name.items()):
                    combined = f"{args}, {attrs}"
                    if "BLOBFILE" not in combined:
                        continue
                    matches = list(MIL_BLOB_RE.finditer(combined))
                    if not matches:
                        blocking.append(
                            {
                                "code": "corrupt_coreml_stage",
                                "target": f"{stage_dir.name}:{fn_name}:{op_name}",
                                "detail": "malformed BLOBFILE binding",
                            }
                        )
                        continue
                    decoded_by_key: dict[str, tuple[np.ndarray, int]] = {}
                    for bm in matches:
                        b_key = bm.group("key")
                        mil_dt = bm.group("dtype")
                        raw_shape = bm.group("shape").strip()
                        shape = tuple(int(x.strip()) for x in raw_shape.split(",") if x.strip())
                        off = int(bm.group("offset"))
                        rec_dt, _pbytes, _dstart, _pad = verify_milblob_binding(
                            records, mil_dt, shape, off, f"{stage_dir.name}:{op_name}.{b_key}"
                        )
                        arr = decode_milblob_tensor(mm, records, off, shape)
                        decoded_by_key[b_key] = (arr, off)
                        checked_blobs += 1
                        # LUT_IDX (rec_dt in 8, 11, 12) stores ordinal palette indices where 0 -> lut[0] != 0.
                        if rec_dt in (1, 2, 4) and arr.size > 0:
                            low_op = op_name.lower()
                            is_exempt_zero = (
                                low_op.endswith(("_b", ".bias", "_bias"))
                                or "bias" in low_op
                                or b_key in ("zero_point", "zp")
                            )
                            max_abs = float(np.max(np.abs(arr.astype(np.float32))))
                            if not is_exempt_zero and max_abs == 0.0:
                                blocking.append(
                                    {
                                        "code": "dead_zero_tensor",
                                        "target": f"{stage_dir.name}:{op_name}.{b_key}",
                                        "offset": off,
                                    }
                                )
                            elif ane_fp16 and rec_dt == 1 and max_abs > ANE_FP16_SAFE_MAX:
                                blocking.append(
                                    {
                                        "code": "ane_fp16_mac_overflow",
                                        "target": f"{stage_dir.name}:{op_name}.{b_key}",
                                        "max_abs": round(max_abs, 3),
                                    }
                                )
                    if op_type == "constexpr_blockwise_shift_scale":
                        if "scale" in decoded_by_key:
                            sc_arr, _ = decoded_by_key["scale"]
                            if sc_arr.size > 0 and bool(np.any(sc_arr < 0.0)):
                                blocking.append(
                                    {"code": "negative_quant_scale", "target": f"{stage_dir.name}:{op_name}.scale"}
                                )
                        if "data" in decoded_by_key:
                            dt_arr, _ = decoded_by_key["data"]
                            if dt_arr.dtype == np.int8 and bool(np.any(dt_arr == -128)):
                                blocking.append(
                                    {"code": "forbidden_int8_neg128", "target": f"{stage_dir.name}:{op_name}.data"}
                                )
                            if dt_arr.dtype == np.int8 and dt_arr.size >= 256 and bool(np.any(dt_arr != 0)):
                                zf_cm, ent_cm = _quant_zero_frac_and_entropy_bits(
                                    (dt_arr.ravel().astype(np.int16) + 128), zero_code=128, n_bins=256
                                )
                                if zf_cm > 0.985 and ent_cm < 0.15:
                                    blocking.append(
                                        {
                                            "code": "quant_underflow_collapse",
                                            "target": f"{stage_dir.name}:{op_name}.data",
                                            "zero_frac": round(zf_cm, 5),
                                            "entropy_bits": round(ent_cm, 4),
                                        }
                                    )
                            if "scale" in decoded_by_key:
                                sc_arr, _ = decoded_by_key["scale"]
                                sc_1d = sc_arr.reshape(-1)
                                if dt_arr.ndim >= 1 and sc_1d.shape == (dt_arr.shape[0],):
                                    z_rows = sc_1d == 0.0
                                    if bool(np.any(z_rows)) and bool(
                                        np.any(dt_arr.reshape(dt_arr.shape[0], -1)[z_rows] != 0)
                                    ):
                                        blocking.append(
                                            {
                                                "code": "zero_scale_nonzero_quant",
                                                "target": f"{stage_dir.name}:{op_name}.data",
                                            }
                                        )
                    elif op_type == "constexpr_lut_to_dense" and "lut" in decoded_by_key:
                        lut_arr, lut_off = decoded_by_key["lut"]
                        if lut_off not in seen_lut_offsets and lut_arr.ndim >= 1 and lut_arr.shape[0] > 0:
                            seen_lut_offsets.add(lut_off)
                            n_g = int(lut_arr.shape[0])
                            k_lut = int(lut_arr.size // n_g)
                            if k_lut in (2, 4, 8, 16, 64) and float(np.max(np.abs(lut_arr))) > 0.0:
                                lut_2d = lut_arr.reshape(n_g, k_lut)
                                dup_g = sum(1 for g_i in range(n_g) if np.unique(lut_2d[g_i]).size < k_lut)
                                if k_lut == 2 and dup_g == n_g:
                                    blocking.append(
                                        {
                                            "code": "quant_underflow_collapse",
                                            "target": f"{stage_dir.name}:{op_name}.lut",
                                            "zero_frac": 1.0,
                                            "entropy_bits": 0.0,
                                        }
                                    )
                                elif dup_g > 0:
                                    advisory.append(
                                        {
                                            "code": "duplicate_lut_centroids",
                                            "target": f"{stage_dir.name}:{op_name}.lut",
                                            "duplicate_groups": dup_g,
                                            "total_groups": n_g,
                                        }
                                    )
                                if (
                                    "indices" in decoded_by_key
                                    and decoded_by_key["indices"][0].size >= 256
                                    and decoded_by_key["indices"][0].size % n_g == 0
                                ):
                                    idx_2d = decoded_by_key["indices"][0].reshape(n_g, -1)
                                    deq_z = np.abs(lut_2d[np.arange(n_g)[:, None], idx_2d]) <= 1e-7
                                    zf_lut = float(np.mean(deq_z))
                                    counts = np.bincount(idx_2d.ravel(), minlength=k_lut).astype(np.float64)
                                    probs = counts / float(idx_2d.size)
                                    nz_p = probs[probs > 0.0]
                                    ent_idx = float(-np.sum(nz_p * np.log2(nz_p)))
                                    if zf_lut > 0.985 and ent_idx < (0.08 * math.log2(float(k_lut))):
                                        blocking.append(
                                            {
                                                "code": "quant_underflow_collapse",
                                                "target": f"{stage_dir.name}:{op_name}.indices",
                                                "zero_frac": round(zf_lut, 5),
                                                "entropy_bits": round(ent_idx, 4),
                                            }
                                        )
            if checked_blobs == 0:
                blocking.append(
                    {
                        "code": "corrupt_coreml_stage",
                        "target": stage_dir.name,
                        "detail": "zero BLOBFILE bindings parsed from model.mil",
                    }
                )
    except (OSError, ValueError, struct.error) as exc:
        blocking.append({"code": "corrupt_coreml_stage", "target": stage_dir.name, "detail": str(exc)})
        return blocking, [], 0
    return blocking, advisory, checked_blobs


def audit_weight_artifact(
    artifact_path: str | Path,
    *,
    ane_fp16: bool = True,
    strict_trained: bool = False,
) -> dict[str, Any]:
    """Audits a .safetensors checkpoint, CoreML .mlmodelc/.mlpackage stage, or multi-stage ASR bundle."""
    target = Path(artifact_path).expanduser().resolve()
    if not target.exists():
        return {
            "passed": False,
            "verdict": "UNREPAIRABLE",
            "exit_code": 2,
            "artifact_path": str(target),
            "blocking_issues": [{"code": "missing_artifact", "target": str(target)}],
            "advisory_issues": [],
            "tensors_checked": 0,
        }

    blocking: list[dict[str, Any]] = []
    advisory: list[dict[str, Any]] = []
    tensors_checked = 0

    if target.is_file() and target.suffix == ".safetensors":
        b_st, a_st, n_st = _audit_safetensors_file(target, ane_fp16=ane_fp16, strict_trained=strict_trained)
        blocking.extend(b_st)
        advisory.extend(a_st)
        tensors_checked += n_st
    elif target.is_dir() and _resolve_coreml_stage_files(target) is not None:
        b_cm, a_cm, n_cm = _audit_coreml_stage(target, ane_fp16=ane_fp16)
        blocking.extend(b_cm)
        advisory.extend(a_cm)
        tensors_checked += n_cm
    elif target.is_dir():
        found_any = False
        for child in sorted(target.iterdir()):
            if child.is_file() and child.suffix == ".safetensors":
                found_any = True
                b_st, a_st, n_st = _audit_safetensors_file(child, ane_fp16=ane_fp16, strict_trained=strict_trained)
                blocking.extend(b_st)
                advisory.extend(a_st)
                tensors_checked += n_st
            elif child.is_dir() and child.suffix in (".mlmodelc", ".mlpackage"):
                found_any = True
                b_cm, a_cm, n_cm = _audit_coreml_stage(child, ane_fp16=ane_fp16)
                blocking.extend(b_cm)
                advisory.extend(a_cm)
                tensors_checked += n_cm
        if not found_any:
            blocking.append({"code": "no_weight_artifacts_found", "target": str(target)})
    else:
        blocking.append({"code": "no_weight_artifacts_found", "target": str(target)})

    art_sha = ""
    if not any(i["code"] in ("missing_artifact", "no_weight_artifacts_found") for i in blocking):
        try:
            art_sha = compute_artifact_weight_sha256(target)
        except (OSError, ValueError):
            art_sha = ""

    if not blocking:
        verdict = "OK"
        exit_code = 0
    elif any(str(i.get("code", "")) in _UNREPAIRABLE_CODES for i in blocking) or not (
        target.is_file() and target.suffix == ".safetensors"
    ):
        verdict = "UNREPAIRABLE"
        exit_code = 2
    else:
        verdict = "REPAIRABLE"
        exit_code = 3

    return {
        "passed": exit_code == 0,
        "verdict": verdict,
        "exit_code": exit_code,
        "artifact_path": str(target),
        "artifact_sha256": art_sha,
        "tensors_checked": tensors_checked,
        "blocking_issues": blocking,
        "advisory_issues": advisory,
    }


def _save_safetensors_preserving_untouched(
    src_path: Path,
    dst_path: Path,
    updated_f32: Mapping[str, np.ndarray],
) -> None:
    header, data_offset = read_safetensors_header(src_path)
    meta = read_safetensors_metadata(src_path)
    raw = src_path.read_bytes()
    entries = {k: v for k, v in header.items() if k != "__metadata__"}

    new_header: dict[str, Any] = {}
    if meta:
        new_header["__metadata__"] = {k: meta[k] for k in sorted(meta)}
    chunks: list[bytes] = []
    cursor = 0
    for name in entries:
        spec = entries[name]
        dtype = str(spec["dtype"])
        shape = [int(d) for d in spec["shape"]]
        if name in updated_f32:
            payload = _encode_st_tensor_bytes(updated_f32[name], dtype)
        else:
            lo, hi = (int(x) for x in spec["data_offsets"])
            payload = raw[data_offset + lo : data_offset + hi]
        end = cursor + len(payload)
        new_header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [cursor, end]}
        chunks.append(payload)
        cursor = end

    hdr_bytes = json.dumps(new_header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    if pad:
        hdr_bytes += b" " * pad
    full = struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + b"".join(chunks)
    _atomic_write_bytes(dst_path, full)


def heal_weight_artifact(
    artifact_path: str | Path,
    *,
    output_path: str | Path | None = None,
    dry_run: bool = False,
    ane_fp16: bool = True,
    strict_trained: bool = False,
) -> dict[str, Any]:
    """Algebraically heals repairable .safetensors defects through WeightHealFSM without fabricating weights."""
    src = Path(artifact_path).expanduser().resolve()
    dest = Path(output_path).expanduser().resolve() if output_path is not None else src
    if dest.name == STOCK_SAFETENSORS_NAME and not dry_run:
        raise ValueError(f"Refusing to mutate immutable stock checkpoint {dest}; pass --out <derived.safetensors>")

    fsm = WeightHealFSM()
    before = audit_weight_artifact(src, ane_fp16=ane_fp16, strict_trained=strict_trained)
    if before["exit_code"] == 0:
        fsm.dispatch(WeightHealEvent.DIAGNOSE_CLEAN)
        if not dry_run and dest != src:
            _atomic_write_bytes(dest, src.read_bytes())
        snap = fsm.snapshot()
        return {
            "promoted": False,
            "reason": "already_healthy",
            "exit_code": 0,
            "fsm_state": snap.state.value,
            "planned_ops": [],
            "audit_before": before,
            "audit_after": before,
        }

    if before["exit_code"] != 3 or not (src.is_file() and src.suffix == ".safetensors"):
        fsm.dispatch(WeightHealEvent.DIAGNOSE_UNREPAIRABLE)
        snap = fsm.snapshot()
        return {
            "promoted": False,
            "reason": "requires_retraining",
            "exit_code": 2,
            "fsm_state": snap.state.value,
            "planned_ops": [],
            "audit_before": before,
            "audit_after": before,
        }

    fsm.dispatch(WeightHealEvent.DIAGNOSE_REPAIRABLE)
    planned_ops = sorted(
        before["blocking_issues"],
        key=lambda item: {"swiglu_gauge_imbalance": 0, "collinear_rows": 1, "ill_conditioned_spd": 2}.get(
            str(item.get("code", "")), 9
        ),
    )
    fsm.dispatch(WeightHealEvent.PLAN_READY)
    if dry_run:
        fsm.dispatch(WeightHealEvent.DRY_RUN_COMPLETE)
        snap = fsm.snapshot()
        return {
            "promoted": False,
            "dry_run": True,
            "reason": "dry_run_plan_ready",
            "exit_code": 0,
            "fsm_state": snap.state.value,
            "planned_ops": planned_ops,
            "audit_before": before,
            "audit_after": None,
        }

    header, data_offset = read_safetensors_header(src)
    raw = src.read_bytes()
    updates: dict[str, np.ndarray] = {}

    def _get_f32(t_name: str) -> np.ndarray:
        if t_name in updates:
            return updates[t_name]
        spec = header[t_name]
        lo, hi = (int(x) for x in spec["data_offsets"])
        arr = _decode_st_tensor_f32(raw[data_offset + lo : data_offset + hi], str(spec["dtype"]), tuple(spec["shape"]))
        if arr is None:
            raise ValueError(f"Expected floating tensor for {t_name}")
        return arr

    rng = np.random.default_rng(20261223)
    for op in planned_ops:
        code = str(op["code"])
        if code == "swiglu_gauge_imbalance":
            k_opt = max(-6, min(6, int(op["k_opt"])))
            scale = float(2.0**k_opt)
            dn_name = str(op["down"])
            dn = _get_f32(dn_name).copy()
            dn = (dn.astype(np.float64) * scale).astype(np.float32)
            updates[dn_name] = dn
            if op.get("layout") == "split":
                up_name = str(op["up"])
                up = _get_f32(up_name).copy()
                updates[up_name] = (up.astype(np.float64) / scale).astype(np.float32)
                up_b_name = op.get("up_bias")
                if isinstance(up_b_name, str) and up_b_name in header:
                    b_up = _get_f32(up_b_name).copy()
                    updates[up_b_name] = (b_up.astype(np.float64) / scale).astype(np.float32)
            else:
                gu_name = str(op["gate_up"])
                gu = _get_f32(gu_name).copy()
                half = gu.shape[0] // 2
                gu[half:] = (gu[half:].astype(np.float64) / scale).astype(np.float32)
                updates[gu_name] = gu
                gu_b_name = op.get("gate_up_bias")
                if isinstance(gu_b_name, str) and gu_b_name in header:
                    gu_b = _get_f32(gu_b_name).copy()
                    gu_b[half:] = (gu_b[half:].astype(np.float64) / scale).astype(np.float32)
                    updates[gu_b_name] = gu_b
        elif code == "collinear_rows":
            t_name = str(op["target"])
            updates[t_name] = _decollapse_slot_rows_leader_preserving(_get_f32(t_name), rng=rng)
        elif code == "ill_conditioned_spd":
            t_name = str(op["target"])
            mat = _get_f32(t_name).astype(np.float64)
            sym = 0.5 * (mat + mat.T)
            vals, vecs = np.linalg.eigh(sym)
            top = max(float(vals[-1]), 1e-3)
            floored = np.clip(vals, top / 5000.0, None)
            repaired = (vecs * floored[None, :]) @ vecs.T
            repaired = 0.5 * (repaired + repaired.T)
            updates[t_name] = repaired.astype(np.float32)

    with tempfile.TemporaryDirectory(prefix="ane_wg_stage_", dir=str(dest.parent)) as stg_dir:
        stage_file = Path(stg_dir) / dest.name
        _save_safetensors_preserving_untouched(src, stage_file, updates)
        fsm.dispatch(WeightHealEvent.OPS_APPLIED)
        after = audit_weight_artifact(stage_file, ane_fp16=ane_fp16, strict_trained=strict_trained)
        if not bool(after["passed"]):
            fsm.dispatch(WeightHealEvent.VERIFY_FAILED)
            snap = fsm.snapshot()
            return {
                "promoted": False,
                "reason": "post_heal_verification_failed",
                "exit_code": int(after["exit_code"]),
                "fsm_state": snap.state.value,
                "planned_ops": planned_ops,
                "audit_before": before,
                "audit_after": after,
            }
        os.replace(stage_file, dest)

    fsm.dispatch(WeightHealEvent.VERIFY_PASSED)
    final_audit = audit_weight_artifact(dest, ane_fp16=ane_fp16, strict_trained=strict_trained)
    snap = fsm.snapshot()
    return {
        "promoted": True,
        "reason": "healed",
        "exit_code": 0,
        "fsm_state": snap.state.value,
        "output_path": str(dest),
        "planned_ops": planned_ops,
        "audit_before": before,
        "audit_after": final_audit,
    }


def _compute_receipt_seal(body: Mapping[str, Any]) -> str:
    canonical = json.dumps(dict(body), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _default_receipt_path(target: Path, artifact_sha256: str) -> Path:
    fname = f"{target.name}.{artifact_sha256[:12]}.receipt.json"
    env_override = os.environ.get("ANE_WEIGHT_RECEIPTS_DIR", "").strip()
    if env_override:
        return Path(env_override).expanduser().resolve() / fname
    tmp_roots = (Path(tempfile.gettempdir()).resolve(), Path("/tmp").resolve())
    resolved = target.expanduser().resolve()
    if any(resolved.is_relative_to(r) for r in tmp_roots):
        return resolved.parent / ".weight-receipts" / fname
    cache_dir = Path.home() / "Library" / "Caches" / "ane-dictate" / "weight-receipts"
    return cache_dir / fname


def emit_weight_guard_receipt(
    artifact_path: str | Path,
    *,
    audit_report: Mapping[str, Any] | None = None,
    ane_fp16: bool = True,
    strict_trained: bool = False,
    receipt_path: str | Path | None = None,
) -> dict[str, Any]:
    """Emits an atomic SHA-256 tamper-sealed weight-guard receipt for a verified artifact or bundle."""
    target = Path(artifact_path).expanduser().resolve()
    rep = (
        dict(audit_report)
        if audit_report is not None
        else audit_weight_artifact(target, ane_fp16=ane_fp16, strict_trained=strict_trained)
    )
    if not bool(rep.get("passed", False)):
        raise ValueError(f"Refusing to emit receipt for failing artifact {target}: {rep.get('blocking_issues')}")
    art_sha = str(rep.get("artifact_sha256") or compute_artifact_weight_sha256(target))
    body: dict[str, Any] = {
        "schema": RECEIPT_SCHEMA,
        "artifact_path": str(target),
        "artifact_sha256": art_sha,
        "verdict": "OK",
        "exit_code": 0,
        "ane_fp16": bool(ane_fp16),
        "strict_trained": bool(strict_trained),
        "tensors_checked": int(rep.get("tensors_checked", 0)),
        "issued_unix_s": round(time.time(), 3),
    }
    seal = _compute_receipt_seal(body)
    sealed = {**body, "receipt_seal_sha256": seal}
    dest = (
        Path(receipt_path).expanduser().resolve()
        if receipt_path is not None
        else _default_receipt_path(target, art_sha)
    )
    _atomic_write_bytes(dest, (json.dumps(sealed, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    return {"receipt_path": str(dest), "receipt_sha256": seal, "receipt": sealed}


def verify_weight_guard_receipt(
    receipt_path: str | Path,
    *,
    artifact_path: str | Path | None = None,
) -> dict[str, Any]:
    """Verifies a tamper-sealed receipt against live .safetensors or CoreML bundle bytes on disk."""
    rcpt_file = Path(receipt_path).expanduser().resolve()
    if not rcpt_file.is_file():
        return {"valid": False, "reason": "receipt_not_found", "receipt_path": str(rcpt_file)}
    try:
        data = json.loads(rcpt_file.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return {"valid": False, "reason": f"invalid_receipt_json: {exc}", "receipt_path": str(rcpt_file)}
    if not isinstance(data, dict) or data.get("schema") != RECEIPT_SCHEMA:
        return {"valid": False, "reason": "unknown_receipt_schema", "receipt_path": str(rcpt_file)}
    stored_seal = data.get("receipt_seal_sha256")
    body = {k: v for k, v in data.items() if k != "receipt_seal_sha256"}
    if not isinstance(stored_seal, str) or _compute_receipt_seal(body) != stored_seal:
        return {"valid": False, "reason": "receipt_seal_mismatch", "receipt_path": str(rcpt_file)}
    if data.get("verdict") != "OK" or int(data.get("exit_code", -1)) != 0:
        return {"valid": False, "reason": "receipt_verdict_not_ok", "receipt_path": str(rcpt_file)}
    target = (
        Path(artifact_path).expanduser().resolve()
        if artifact_path is not None
        else Path(str(data.get("artifact_path", ""))).expanduser().resolve()
    )
    if not target.exists():
        return {"valid": False, "reason": "artifact_missing", "artifact_path": str(target)}
    try:
        live_sha = compute_artifact_weight_sha256(target)
    except (OSError, ValueError) as exc:
        return {"valid": False, "reason": f"artifact_unreadable: {exc}", "artifact_path": str(target)}
    if live_sha != data.get("artifact_sha256"):
        return {
            "valid": False,
            "reason": "artifact_sha256_tampered",
            "expected_sha256": data.get("artifact_sha256"),
            "actual_sha256": live_sha,
            "artifact_path": str(target),
        }
    return {"valid": True, "reason": "verified", "artifact_path": str(target), "artifact_sha256": live_sha}


def run_canonical_weight_guard_gate(
    artifact_path: str | Path,
    *,
    ane_fp16: bool = True,
    emit_receipt: bool = True,
    receipt_path: str | Path | None = None,
) -> dict[str, Any]:
    """Runs fail-closed self-contained weight-guard audit over a CoreML/safetensors bundle or checkpoint."""
    target = Path(artifact_path).expanduser().resolve()
    rep = audit_weight_artifact(target, ane_fp16=ane_fp16)
    if not bool(rep.get("passed", False)):
        raise ValueError(
            f"Weight-guard rejected {target} (exit={rep['exit_code']}): {rep['blocking_issues']}"
        )
    if emit_receipt or receipt_path is not None:
        rec = emit_weight_guard_receipt(
            target,
            audit_report=rep,
            ane_fp16=ane_fp16,
            receipt_path=receipt_path,
        )
        rep["receipt_path"] = rec["receipt_path"]
        rep["receipt_sha256"] = rec["receipt_sha256"]
    return rep


def _eval_swiglu_f64(
    x: np.ndarray,
    w_gate: np.ndarray,
    b_gate: np.ndarray,
    w_up: np.ndarray,
    b_up: np.ndarray,
    w_down: np.ndarray,
) -> np.ndarray:
    g = x @ w_gate.T + b_gate
    silu = g / (1.0 + np.exp(-g))
    u = x @ w_up.T + b_up
    return (silu * u) @ w_down.T


def run_weight_guard_self_check() -> dict[str, Any]:
    """Deterministic self-test covering bias-coupled SwiGLU, leader-exact slot repair, Q4, MIL, and receipts."""
    from safetensors.numpy import load_file, save_file

    with tempfile.TemporaryDirectory(prefix="ane_wg_selfcheck_") as td:
        tmp = Path(td)
        rng = np.random.default_rng(20261223)

        # 1. Bias-coupled SwiGLU 2^k gauge + leader-preserving slot decollapse + idempotence
        gu = (rng.standard_normal((16, 8)) * 0.05).astype(np.float32)
        gu_b = (rng.standard_normal(16) * 0.15).astype(np.float32)
        gu[8:] *= 16.0
        gu_b[8:] *= 16.0
        dn = (rng.standard_normal((8, 8)) * 0.05 / 16.0).astype(np.float32)

        slots = (rng.standard_normal((4, 16)) * 0.25).astype(np.float32)
        slots[2] = slots[0] * 1.5  # slot 2 collapsed onto slot 0; slots 0, 1, 3 are healthy leaders

        probe = tmp / "probe.safetensors"
        healed = tmp / "healed.safetensors"
        rcpt = tmp / "healed.receipt.json"
        save_file(
            {
                "enc.0.gate_up.weight": gu,
                "enc.0.gate_up.bias": gu_b,
                "enc.0.down.weight": dn,
                "enc.0.slot_queries": slots,
            },
            str(probe),
        )
        aud = audit_weight_artifact(probe, ane_fp16=True)
        if aud["exit_code"] != 3:
            raise ValueError(f"self-check expected exit_code=3 on repairable SwiGLU+slots, got {aud}")
        hl = heal_weight_artifact(probe, output_path=healed, ane_fp16=True)
        if not hl["promoted"] or hl["exit_code"] != 0:
            raise ValueError(f"self-check heal failed: {hl}")

        healed_t = load_file(str(healed))
        x_probe = rng.standard_normal((5, 8))
        y_before = _eval_swiglu_f64(
            x_probe,
            gu[:8].astype(np.float64),
            gu_b[:8].astype(np.float64),
            gu[8:].astype(np.float64),
            gu_b[8:].astype(np.float64),
            dn.astype(np.float64),
        )
        h_gu = healed_t["enc.0.gate_up.weight"].astype(np.float64)
        h_gub = healed_t["enc.0.gate_up.bias"].astype(np.float64)
        h_dn = healed_t["enc.0.down.weight"].astype(np.float64)
        y_after = _eval_swiglu_f64(x_probe, h_gu[:8], h_gub[:8], h_gu[8:], h_gub[8:], h_dn)
        if float(np.max(np.abs(y_after - y_before))) > 1e-6:
            raise ValueError("SwiGLU bias-coupled 2^k gauge broke functional equivalence")

        # Healthy leader slot rows (0, 1, 3) must remain bit-exact untouched!
        h_slots = healed_t["enc.0.slot_queries"]
        for leader_idx in (0, 1, 3):
            if not np.array_equal(h_slots[leader_idx], slots[leader_idx]):
                raise ValueError(f"Slot decollapse mutated healthy leader row {leader_idx}")
        if abs(float(np.linalg.norm(h_slots[2])) - float(np.linalg.norm(slots[2]))) > 1e-5:
            raise ValueError("Slot decollapse failed to preserve collapsed row L2 norm")

        # Exact idempotence: second heal is a no-op
        hl_idem = heal_weight_artifact(healed, ane_fp16=True)
        if hl_idem["promoted"] or hl_idem["reason"] != "already_healthy":
            raise ValueError(f"Expected idempotent second heal, got {hl_idem}")

        # 2. Tamper-sealed SHA-256 receipt
        emit_weight_guard_receipt(healed, receipt_path=rcpt)
        if not verify_weight_guard_receipt(rcpt)["valid"]:
            raise ValueError("self-check expected valid receipt before tamper")
        mut = bytearray(healed.read_bytes())
        mut[-1] ^= 0x01
        healed.write_bytes(bytes(mut))
        ver_bad = verify_weight_guard_receipt(rcpt)
        if ver_bad["valid"] or ver_bad["reason"] != "artifact_sha256_tampered":
            raise ValueError(f"self-check expected tamper detection, got {ver_bad}")

        # 3. ANE FP16 overflow & Matrix4 symmetric nibble (-8 -> 0x00) fail closed (exit_code=2)
        over = tmp / "overflow.safetensors"
        save_file({"enc.0.proj.weight": np.array([[40000.0, 1.0]], dtype=np.float32)}, str(over))
        if audit_weight_artifact(over, ane_fp16=True)["exit_code"] != 2:
            raise ValueError("self-check expected exit_code=2 on ANE >32768 overflow")

        bad_q4 = tmp / "bad_q4.safetensors"
        q4_bytes = np.full((2, 32), 0x99, dtype=np.uint8)
        q4_bytes[0, 0] = 0x09  # low nibble 0 -> q = -8 (forbidden in symmetric Matrix4)
        s4 = np.full((2, 1), 0.125, dtype=np.float16)
        save_file({"dec.0.self.o.q4": q4_bytes, "dec.0.self.o.s4": s4}, str(bad_q4))
        aud_q4 = audit_weight_artifact(bad_q4, ane_fp16=True)
        if aud_q4["exit_code"] != 2 or not any(i["code"] == "forbidden_int4_neg8" for i in aud_q4["blocking_issues"]):
            raise ValueError(f"self-check expected forbidden_int4_neg8 on Matrix4 nibble 0, got {aud_q4}")

        # 4. Rank-1 spectral collapse (strict_trained) & outlier scale-crush quant_underflow_collapse
        r1_file = tmp / "rank1.safetensors"
        u_vec = np.linspace(0.1, 1.0, 16, dtype=np.float32)[:, None]
        v_vec = np.linspace(0.2, 0.8, 16, dtype=np.float32)[None, :]
        save_file({"enc.0.proj.weight": u_vec @ v_vec}, str(r1_file))
        aud_r1 = audit_weight_artifact(r1_file, ane_fp16=True, strict_trained=True)
        if aud_r1["exit_code"] != 2 or not any(
            i["code"] == "rank1_spectral_collapse" for i in aud_r1["blocking_issues"]
        ):
            raise ValueError(f"self-check expected rank1_spectral_collapse under strict_trained, got {aud_r1}")

        crush_q4 = tmp / "crush_q4.safetensors"
        q4_crush_bytes = np.full((8, 32), 0x88, dtype=np.uint8)  # 512 nibbles of zero (q=0 -> 8)
        q4_crush_bytes[0, 0] = 0x8F  # single +7 spike (low nibble 15), 511/512 = 99.8% zero underflow
        s4_crush = np.full((8, 1), 2.0, dtype=np.float16)
        save_file({"dec.0.ffn.down.q4": q4_crush_bytes, "dec.0.ffn.down.s4": s4_crush}, str(crush_q4))
        aud_crush = audit_weight_artifact(crush_q4, ane_fp16=True)
        if aud_crush["exit_code"] != 2 or not any(
            i["code"] == "quant_underflow_collapse" for i in aud_crush["blocking_issues"]
        ):
            raise ValueError(f"self-check expected quant_underflow_collapse on scale-crushed Matrix4, got {aud_crush}")
    return {"status": "ok"}


def add_weight_guard_arguments(parser: argparse.ArgumentParser) -> None:
    """Registers subcommands for ane-weights weight-guard."""
    parser.add_argument(
        "mode",
        choices=("audit", "heal", "verify-receipt", "self-check"),
        help="Self-contained weight-guard operation.",
    )
    parser.add_argument(
        "target",
        type=Path,
        nargs="?",
        default=None,
        help="Weight artifact, CoreML bundle directory, or receipt JSON.",
    )
    parser.add_argument("--out", type=Path, default=None, help="Healed output artifact path (for heal mode).")
    parser.add_argument("--dry-run", action="store_true", help="Synthesize heal plan without writing weights.")
    parser.add_argument("--strict-trained", action="store_true", help="Reject untrained uniform sibling matrices.")
    parser.add_argument("--no-ane-fp16", action="store_true", help="Disable ANE FP16 <= 32,768 MAC range check.")
    parser.add_argument("--emit-receipt", action="store_true", help="Emit cryptographic SHA-256 receipt.")
    parser.add_argument("--receipt", type=Path, default=None, help="Explicit receipt JSON path.")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")


def run_weight_guard_args(args: argparse.Namespace) -> int:
    """Dispatches ane-weights weight-guard entirely in-process."""
    mode = str(args.mode)
    if mode == "self-check":
        res = run_weight_guard_self_check()
        print(json.dumps(res, sort_keys=True))
        return 0
    if args.target is None:
        raise ValueError(f"target path is required for weight-guard {mode}")
    ane_fp16 = not bool(args.no_ane_fp16)
    strict = bool(args.strict_trained)
    target = Path(args.target).expanduser().resolve()
    if mode == "verify-receipt":
        ver = verify_weight_guard_receipt(target, artifact_path=args.out)
        print(json.dumps(ver, indent=2, sort_keys=True))
        return 0 if bool(ver["valid"]) else 1
    if mode == "audit":
        rep = audit_weight_artifact(target, ane_fp16=ane_fp16, strict_trained=strict)
        if rep["passed"] and (bool(args.emit_receipt) or args.receipt is not None):
            rec = emit_weight_guard_receipt(
                target, audit_report=rep, ane_fp16=ane_fp16, strict_trained=strict, receipt_path=args.receipt
            )
            rep["receipt_path"] = rec["receipt_path"]
            rep["receipt_sha256"] = rec["receipt_sha256"]
        print(json.dumps(rep, indent=2, sort_keys=True))
        return int(rep["exit_code"])
    if mode == "heal":
        res = heal_weight_artifact(
            target,
            output_path=args.out,
            dry_run=bool(args.dry_run),
            ane_fp16=ane_fp16,
            strict_trained=strict,
        )
        healed_target = Path(args.out).expanduser().resolve() if args.out is not None else target
        if (
            not bool(args.dry_run)
            and res["exit_code"] == 0
            and (bool(args.emit_receipt) or args.receipt is not None)
        ):
            rec = emit_weight_guard_receipt(
                healed_target, ane_fp16=ane_fp16, strict_trained=strict, receipt_path=args.receipt
            )
            res["receipt_path"] = rec["receipt_path"]
            res["receipt_sha256"] = rec["receipt_sha256"]
        print(json.dumps(res, indent=2, sort_keys=True))
        return int(res["exit_code"])
    raise ValueError(f"Unsupported weight-guard mode: {mode!r}")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=CLI_DESCRIPTION)
    add_weight_guard_arguments(ap)
    return run_weight_guard_args(ap.parse_args(list(argv) if argv is not None else None))


if __name__ == "__main__":
    raise SystemExit(main())
