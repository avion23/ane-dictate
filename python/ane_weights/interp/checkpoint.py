"""Model-agnostic atomic safetensors checkpoint export and byte-exact diff auditing."""

from __future__ import annotations

import json
import os
import shutil
import struct
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ane_weights.safetensors_io import (
    DERIVED_META_KEY,
    SOURCE_SHA_META_KEY,
    STAGE_META_KEY,
    STOCK_SAFETENSORS_NAME,
    decode_safetensors_f32_bytes,
    derived_safetensors_metadata,
    read_safetensors_header,
    resolve_stock_safetensors_path,
    sha256_file,
)

_STREAM_COPY_CHUNK_BYTES: int = 4 << 20
_USER_HOME_PREFIX = "/" + "Users" + "/"
_LINUX_HOME_PREFIX = "/" + "home" + "/"
_AGENT_SCRATCH_MARKER = "/" + ".gemini" + "/"


def is_non_portable_path(value: str) -> bool:
    """True when a string is an absolute path embedding a user home or agent scratch directory."""
    if not value.startswith("/"):
        return False
    return (
        value.startswith(_USER_HOME_PREFIX)
        or value.startswith(_LINUX_HOME_PREFIX)
        or _AGENT_SCRATCH_MARKER in value
    )


def _portable_path_str(path: Path, base: Path) -> str:
    try:
        rel = path.resolve().relative_to(base.resolve())
        return rel.as_posix()
    except ValueError:
        return path.name


def sanitize_portable_paths(obj: Any) -> Any:
    """Recursively replace machine-specific home/scratch absolute paths with basenames."""
    if isinstance(obj, Mapping):
        return {
            (Path(k).name if isinstance(k, str) and is_non_portable_path(k) else k): sanitize_portable_paths(v)
            for k, v in obj.items()
        }
    if isinstance(obj, list):
        return [sanitize_portable_paths(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(sanitize_portable_paths(v) for v in obj)
    if isinstance(obj, str) and is_non_portable_path(obj):
        return Path(obj).name
    return obj


def validate_weight_edit_manifest(
    manifest: Mapping[str, Any],
    *,
    min_heldout_ns: int = 16,
    allow_saturated_trust_region: bool = False,
) -> list[str]:
    """Return blocking governance violations for a Cohere weight-edit manifest.

    Note: ``nullspace_rank == -1`` is the intentional ridge-mode sentinel and is never flagged.
    """
    violations: list[str] = []

    def _scan_paths(node: Any, prefix: str) -> None:
        if isinstance(node, Mapping):
            for k, v in node.items():
                _scan_paths(v, f"{prefix}.{k}" if prefix else str(k))
        elif isinstance(node, (list, tuple)):
            for i, v in enumerate(node):
                _scan_paths(v, f"{prefix}[{i}]")
        elif isinstance(node, str) and is_non_portable_path(node):
            violations.append(f"non_portable_path:{prefix}={node}")

    _scan_paths(manifest, "")

    extra = manifest.get("extra")
    eval_info = extra.get("eval") if isinstance(extra, Mapping) else None
    if isinstance(eval_info, Mapping):
        ns_total = eval_info.get("heldout_ns_total")
        if isinstance(ns_total, (int, float)) and not isinstance(ns_total, bool) and int(ns_total) < min_heldout_ns:
            violations.append(f"heldout_ns_too_small:{int(ns_total)}<{min_heldout_ns}")
        by_mode = eval_info.get("heldout_ns_by_mode")
        if isinstance(by_mode, Mapping):
            for mode_name, cnt in sorted(by_mode.items()):
                if isinstance(cnt, (int, float)) and not isinstance(cnt, bool) and int(cnt) <= 0:
                    violations.append(f"heldout_ns_mode_empty:{mode_name}")

    tensors = manifest.get("tensors")
    if not allow_saturated_trust_region and isinstance(tensors, Mapping):
        for tname, tinfo in sorted(tensors.items()):
            if not isinstance(tinfo, Mapping):
                continue
            scale = tinfo.get("trust_region_scale")
            if isinstance(scale, (int, float)) and not isinstance(scale, bool) and float(scale) < 1.0:
                violations.append(f"trust_region_saturated:{tname}={float(scale):.4f}")
    return violations


def encode_bf16_rne(arr: np.ndarray) -> np.ndarray:
    """Encodes a finite array to little-endian uint16 BF16 with IEEE-754 round-to-nearest-even."""
    f32 = np.ascontiguousarray(arr, dtype="<f4")
    if not np.all(np.isfinite(f32)):
        raise ValueError("Cannot encode non-finite values to BF16")
    u32 = f32.view("<u4")
    rounding_bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    u16 = ((u32 + rounding_bias) >> np.uint32(16)).astype("<u2")
    if np.any((u16 & np.uint16(0x7F80)) == np.uint16(0x7F80)):
        raise ValueError("BF16 round-to-nearest-even overflowed to Inf")
    return u16


def _encode_tensor_bytes(arr: np.ndarray, dtype: str, *, key: str) -> tuple[bytes, np.ndarray]:
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Edited tensor {key!r} contains non-finite values")
    if dtype == "F32":
        enc = np.ascontiguousarray(arr, dtype="<f4")
        if not np.all(np.isfinite(enc)):
            raise ValueError(f"Edited tensor {key!r} overflowed F32")
        return enc.tobytes(), enc.astype(np.float64)
    if dtype == "F16":
        enc = np.ascontiguousarray(arr, dtype="<f2")
        if not np.all(np.isfinite(enc)):
            raise ValueError(f"Edited tensor {key!r} overflowed F16")
        return enc.tobytes(), enc.astype(np.float64)
    if dtype == "BF16":
        u16 = encode_bf16_rne(arr)
        decoded = (u16.astype(np.uint32) << np.uint32(16)).view(np.float32).astype(np.float64)
        return u16.tobytes(), decoded
    raise ValueError(f"Unsupported editable safetensors dtype {dtype!r} for tensor {key!r}")


def _resolve_stock_path(stock_dir: str | Path, stock_filename: str) -> Path:
    base = Path(stock_dir)
    if base.is_file():
        return base
    custom = base / stock_filename
    if custom.is_file():
        return custom
    return resolve_stock_safetensors_path(base)


def export_edited_checkpoint(
    stock_dir: str | Path,
    out_dir: str | Path,
    delta_weights: Mapping[str, np.ndarray],
    *,
    stage: str = "interp_weight_edit",
    schema: str = "interp_weight_edit_v1",
    companion_files: Sequence[str] = (),
    companion_dirs: Sequence[str] = (),
    stock_filename: str = STOCK_SAFETENSORS_NAME,
    manifest_extra: Mapping[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Streams stock tensors into a new derived `out_dir/model.safetensors`, preserving exact dtypes and provenance.

    Never modifies or overwrites the immutable stock checkpoint (`model.stock.safetensors` / `stock_filename`).
    Returns `(out_safetensors_path, manifest_path)`.
    """
    stock_path = _resolve_stock_path(stock_dir, stock_filename)
    src_base = Path(stock_dir)
    if src_base.is_file():
        src_base = src_base.parent

    protected_names = {STOCK_SAFETENSORS_NAME, str(stock_filename)}
    out_base = Path(out_dir)
    if out_base.name in protected_names or out_base.resolve() == stock_path.resolve():
        raise ValueError(f"Refusing to write edited checkpoint onto immutable stock path: {out_base}")
    if out_base.exists() and not out_base.is_dir():
        raise ValueError(f"out_dir must be a directory path, got existing file: {out_base}")

    out_path = out_base / "model.safetensors"
    if out_path.name in protected_names or out_path.resolve() == stock_path.resolve():
        raise ValueError(f"Refusing to overwrite stock checkpoint: {out_path}")

    stock_header, stock_data_offset = read_safetensors_header(stock_path)
    source_sha256 = sha256_file(stock_path)

    validated_deltas: dict[str, np.ndarray] = {}
    for key, raw_delta in delta_weights.items():
        if key == "__metadata__" or key not in stock_header:
            raise KeyError(f"Delta weight key {key!r} not found in stock checkpoint {stock_path}")
        info = stock_header[key]
        dtype = str(info["dtype"])
        if dtype not in ("BF16", "F16", "F32"):
            raise ValueError(f"Cannot apply floating-point delta to tensor {key!r} of dtype {dtype!r}")
        expected_shape = tuple(int(d) for d in info["shape"])
        dw = np.asarray(raw_delta, dtype=np.float64)
        if dw.shape != expected_shape:
            raise ValueError(f"Delta shape mismatch for {key!r}: expected {expected_shape}, got {dw.shape}")
        if not np.all(np.isfinite(dw)):
            raise ValueError(f"Delta weight for {key!r} contains non-finite values")
        validated_deltas[key] = dw

    raw_stock_meta = stock_header.get("__metadata__")
    merged_meta: dict[str, str] = (
        {str(k): str(v) for k, v in raw_stock_meta.items()} if isinstance(raw_stock_meta, dict) else {}
    )
    merged_meta.update(derived_safetensors_metadata(stage, source_sha256))
    ordered_meta = {k: merged_meta[k] for k in sorted(merged_meta)}

    tensor_keys = sorted(k for k in stock_header if k != "__metadata__")
    new_header: dict[str, Any] = {"__metadata__": ordered_meta}
    cur_offset = 0
    for key in tensor_keys:
        info = stock_header[key]
        src_s, src_e = int(info["data_offsets"][0]), int(info["data_offsets"][1])
        nbytes = src_e - src_s
        if nbytes < 0:
            raise ValueError(f"Corrupt safetensors offsets for {key!r}: [{src_s}, {src_e}]")
        new_header[key] = {
            "dtype": str(info["dtype"]),
            "shape": [int(d) for d in info["shape"]],
            "data_offsets": [cur_offset, cur_offset + nbytes],
        }
        cur_offset += nbytes

    header_bytes = json.dumps(new_header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")

    out_base.mkdir(parents=True, exist_ok=True)
    tmp_path = out_base / ".model.safetensors.tmp"
    per_tensor_stats: dict[str, dict[str, Any]] = {}
    committed = False
    try:
        with open(stock_path, "rb") as src_f, open(tmp_path, "wb") as dst_f:
            dst_f.write(struct.pack("<Q", len(header_bytes)))
            dst_f.write(header_bytes)
            for key in tensor_keys:
                info = stock_header[key]
                src_s, src_e = int(info["data_offsets"][0]), int(info["data_offsets"][1])
                nbytes = src_e - src_s
                src_f.seek(stock_data_offset + src_s)

                if key not in validated_deltas:
                    remaining = nbytes
                    while remaining > 0:
                        chunk = src_f.read(min(_STREAM_COPY_CHUNK_BYTES, remaining))
                        if not chunk:
                            raise ValueError(f"Unexpected EOF streaming untouched tensor {key!r} from {stock_path}")
                        dst_f.write(chunk)
                        remaining -= len(chunk)
                    continue

                raw_buf = src_f.read(nbytes)
                if len(raw_buf) != nbytes:
                    raise ValueError(f"Unexpected EOF reading tensor {key!r} from {stock_path}")
                dtype = str(info["dtype"])
                shape = tuple(int(d) for d in info["shape"])
                w_stock = decode_safetensors_f32_bytes(raw_buf, dtype, shape, key=key).astype(np.float64)
                dw = validated_deltas[key]
                w_target = w_stock + dw
                out_bytes, w_encoded = _encode_tensor_bytes(w_target, dtype, key=key)
                if len(out_bytes) != nbytes:
                    raise ValueError(
                        f"Encoded byte length mismatch for {key!r}: expected {nbytes}, got {len(out_bytes)}"
                    )
                dst_f.write(out_bytes)

                stock_frob = float(np.linalg.norm(w_stock))
                req_delta_frob = float(np.linalg.norm(dw))
                applied_diff = w_encoded - w_stock
                applied_delta_frob = float(np.linalg.norm(applied_diff))
                per_tensor_stats[key] = {
                    "dtype": dtype,
                    "shape": list(shape),
                    "stock_frob_norm": stock_frob,
                    "requested_delta_frob_norm": req_delta_frob,
                    "applied_delta_frob_norm": applied_delta_frob,
                    "rel_frob_norm": 0.0 if applied_delta_frob == 0.0 else applied_delta_frob / max(stock_frob, 1e-30),
                    "max_abs_applied_delta": float(np.max(np.abs(applied_diff))) if applied_diff.size else 0.0,
                }
            dst_f.flush()
            os.fsync(dst_f.fileno())
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, out_path)
        committed = True
    finally:
        if not committed and tmp_path.exists():
            tmp_path.unlink()

    copied_companions: list[str] = []
    if src_base.resolve() != out_base.resolve():
        for fname in companion_files:
            src_item = src_base / fname
            if src_item.is_file():
                shutil.copy2(src_item, out_base / fname)
                copied_companions.append(str(fname))
        for dname in companion_dirs:
            src_sub = src_base / dname
            if src_sub.is_dir():
                shutil.copytree(src_sub, out_base / dname, dirs_exist_ok=True)
                copied_companions.append(f"{dname}/")

    output_sha256 = sha256_file(out_path)
    manifest: dict[str, Any] = {
        "schema": str(schema),
        "stage": str(stage),
        "source_checkpoint": _portable_path_str(stock_path, out_base),
        "source_sha256": source_sha256,
        "output_checkpoint": _portable_path_str(out_path, out_base),
        "output_sha256": output_sha256,
        "edited_tensor_count": len(per_tensor_stats),
        "total_tensor_count": len(tensor_keys),
        "copied_companions": copied_companions,
        "tensors": per_tensor_stats,
    }
    if manifest_extra is not None:
        manifest["extra"] = sanitize_portable_paths(dict(manifest_extra))

    manifest_path = out_base / "weight_edit_manifest.json"
    manifest_payload = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    tmp_man: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=out_base,
            prefix=".weight_edit_manifest.json.",
            suffix=".tmp",
            delete=False,
        ) as m_fh:
            tmp_man = Path(m_fh.name)
            m_fh.write(manifest_payload)
            m_fh.flush()
            os.fsync(m_fh.fileno())
        os.chmod(tmp_man, 0o644)
        os.replace(tmp_man, manifest_path)
    except BaseException:
        if tmp_man is not None and tmp_man.exists():
            tmp_man.unlink(missing_ok=True)
        raise
    return out_path, manifest_path


def verify_edited_checkpoint_diff(
    stock_path: str | Path,
    edited_path: str | Path,
    *,
    expected_edited_keys: Sequence[str] | set[str] | frozenset[str] | None = None,
    require_provenance: bool = True,
) -> dict[str, Any]:
    """Audits an edited safetensors checkpoint against stock for provenance, dtype/shape parity, and byte-exactness."""
    src_p = Path(stock_path)
    dst_p = Path(edited_path)
    src_header, src_off = read_safetensors_header(src_p)
    dst_header, dst_off = read_safetensors_header(dst_p)

    src_keys = sorted(k for k in src_header if k != "__metadata__")
    dst_keys = sorted(k for k in dst_header if k != "__metadata__")
    if src_keys != dst_keys:
        missing = sorted(set(src_keys) - set(dst_keys))
        extra = sorted(set(dst_keys) - set(src_keys))
        raise ValueError(f"Tensor key mismatch between stock and edited: missing={missing[:5]}, extra={extra[:5]}")

    src_sha = sha256_file(src_p)
    dst_sha = sha256_file(dst_p)
    raw_meta = dst_header.get("__metadata__")
    meta = {str(k): str(v) for k, v in raw_meta.items()} if isinstance(raw_meta, dict) else {}
    if require_provenance:
        if meta.get(DERIVED_META_KEY) != "1":
            raise ValueError(f"{dst_p}: missing or invalid {DERIVED_META_KEY!r} provenance metadata")
        if meta.get(SOURCE_SHA_META_KEY) != src_sha:
            raise ValueError(
                f"{dst_p}: provenance {SOURCE_SHA_META_KEY!r}={meta.get(SOURCE_SHA_META_KEY)!r} "
                f"!= stock sha {src_sha!r}"
            )
        if not meta.get(STAGE_META_KEY):
            raise ValueError(f"{dst_p}: missing {STAGE_META_KEY!r} provenance metadata")

    expected_set = None if expected_edited_keys is None else frozenset(str(k) for k in expected_edited_keys)
    changed_keys: list[str] = []
    per_tensor_diff: dict[str, dict[str, Any]] = {}

    with open(src_p, "rb") as src_f, open(dst_p, "rb") as dst_f:
        for key in src_keys:
            s_info = src_header[key]
            d_info = dst_header[key]
            if str(s_info["dtype"]) != str(d_info["dtype"]):
                raise ValueError(f"Dtype changed for {key!r}: {s_info['dtype']} -> {d_info['dtype']}")
            if list(s_info["shape"]) != list(d_info["shape"]):
                raise ValueError(f"Shape changed for {key!r}: {s_info['shape']} -> {d_info['shape']}")

            s_start, s_end = int(s_info["data_offsets"][0]), int(s_info["data_offsets"][1])
            d_start, d_end = int(d_info["data_offsets"][0]), int(d_info["data_offsets"][1])
            nbytes = s_end - s_start
            if (d_end - d_start) != nbytes:
                raise ValueError(f"Byte length changed for {key!r}: {nbytes} -> {d_end - d_start}")

            src_f.seek(src_off + s_start)
            dst_f.seek(dst_off + d_start)
            identical = True
            if expected_set is None or key not in expected_set:
                remaining = nbytes
                while remaining > 0:
                    take = min(_STREAM_COPY_CHUNK_BYTES, remaining)
                    if src_f.read(take) != dst_f.read(take):
                        identical = False
                        break
                    remaining -= take
                if not identical:
                    if expected_set is not None:
                        raise ValueError(f"Unexpected tensor mutation outside expected_edited_keys: {key!r}")
                    src_f.seek(src_off + s_start)
                    dst_f.seek(dst_off + d_start)
                else:
                    continue

            s_buf = src_f.read(nbytes)
            d_buf = dst_f.read(nbytes)
            if s_buf == d_buf:
                continue

            changed_keys.append(key)
            dtype = str(s_info["dtype"])
            shape = tuple(int(d) for d in s_info["shape"])
            if dtype in ("BF16", "F16", "F32"):
                w_src = decode_safetensors_f32_bytes(s_buf, dtype, shape, key=key).astype(np.float64)
                w_dst = decode_safetensors_f32_bytes(d_buf, dtype, shape, key=key).astype(np.float64)
                diff = w_dst - w_src
                src_frob = float(np.linalg.norm(w_src))
                diff_frob = float(np.linalg.norm(diff))
                per_tensor_diff[key] = {
                    "dtype": dtype,
                    "shape": list(shape),
                    "delta_frob_norm": diff_frob,
                    "rel_frob_norm": 0.0 if diff_frob == 0.0 else diff_frob / max(src_frob, 1e-30),
                    "max_abs_diff": float(np.max(np.abs(diff))) if diff.size else 0.0,
                }
            else:
                per_tensor_diff[key] = {"dtype": dtype, "shape": list(shape), "byte_changed": True}

    return {
        "source_sha256": src_sha,
        "edited_sha256": dst_sha,
        "metadata": meta,
        "n_total_tensors": len(src_keys),
        "n_changed_tensors": len(changed_keys),
        "changed_keys": changed_keys,
        "untouched_bit_exact": True,
        "per_tensor_diff": per_tensor_diff,
    }


__all__ = [
    "encode_bf16_rne",
    "export_edited_checkpoint",
    "verify_edited_checkpoint_diff",
]
