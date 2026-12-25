"""Pure-NumPy safetensors I/O and FP8 scale helpers."""

from __future__ import annotations

import hashlib
import json
import math
import os
import struct
import tempfile
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

STOCK_SAFETENSORS_NAME = "model.stock.safetensors"
DERIVED_META_KEY = "ane_weights_derived"
STAGE_META_KEY = "ane_weights_stage"
SOURCE_SHA_META_KEY = "source_sha256"


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Computes the lowercase SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with open(Path(path), "rb") as f:
        while chunk := f.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_safetensors_path(model_path: str | Path) -> Path:
    """Resolves a model directory or direct .safetensors file path."""
    p = Path(model_path)
    if p.is_file():
        return p
    st = p / "model.safetensors"
    if st.is_file():
        return st
    stock = p / STOCK_SAFETENSORS_NAME
    if stock.is_file():
        return stock
    candidates = sorted(p.glob("*.safetensors"))
    if len(candidates) == 1:
        return candidates[0]
    raise FileNotFoundError(f"No model.safetensors found in {p}")


def resolve_stock_safetensors_path(model_path: str | Path) -> Path:
    """Resolves the immutable stock checkpoint (`model.stock.safetensors` when present in a directory)."""
    p = Path(model_path)
    if p.is_file():
        return p
    stock = p / STOCK_SAFETENSORS_NAME
    if stock.is_file():
        return stock
    return resolve_safetensors_path(p)


def derived_safetensors_metadata(stage: str, source_sha256: str) -> dict[str, str]:
    """Canonical safetensors `__metadata__` stamping a checkpoint as derived from `source_sha256`."""
    if not stage or not source_sha256:
        raise ValueError("stage and source_sha256 must be non-empty")
    return {
        DERIVED_META_KEY: "1",
        STAGE_META_KEY: stage,
        SOURCE_SHA_META_KEY: source_sha256,
    }


def read_safetensors_metadata(path: str | Path) -> dict[str, str]:
    """Reads string `__metadata__` entries from a safetensors header without touching tensor bytes."""
    header, _ = read_safetensors_header(path)
    raw = header.get("__metadata__")
    if not isinstance(raw, dict):
        return {}
    return {str(k): str(v) for k, v in raw.items()}


def read_safetensors_header(path: str | Path) -> tuple[dict[str, Any], int]:
    """Reads and parses a safetensors header without loading tensor payloads."""
    p = Path(path)
    file_size = p.stat().st_size
    with open(p, "rb") as f:
        prefix = f.read(8)
        if len(prefix) != 8:
            raise ValueError(f"{p}: truncated safetensors file ({file_size} bytes)")
        header_len = struct.unpack("<Q", prefix)[0]
        if header_len > file_size - 8:
            raise ValueError(f"{p}: safetensors header length {header_len} exceeds file size {file_size}")
        header = json.loads(f.read(header_len).decode("utf-8"))
    return header, 8 + header_len


def decode_safetensors_f32_bytes(
    buf: bytes | memoryview | np.ndarray,
    dtype: str,
    shape: tuple[int, ...],
    *,
    key: str,
) -> np.ndarray:
    """Decodes raw little-endian BF16/F16/F32 safetensors bytes into a finite FP32 NumPy tensor."""
    if dtype == "BF16":
        u16 = np.frombuffer(buf, dtype="<u2")
        out_u32 = u16.astype(np.uint32)
        out_u32 <<= 16
        arr = out_u32.view(np.float32).reshape(shape)
    elif dtype == "F16":
        arr = np.frombuffer(buf, dtype="<f2").astype(np.float32).reshape(shape)
    elif dtype == "F32":
        arr = np.frombuffer(buf, dtype="<f4").astype(np.float32, copy=True).reshape(shape)
    else:
        raise ValueError(f"Unsupported dtype {dtype} for tensor {key}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Non-finite values in checkpoint tensor {key}")
    return arr


class LazySafetensorsF32(Mapping[str, np.ndarray]):
    """Read-only mmap-backed safetensors view decoding BF16/F16/F32 tensors on demand to bound RSS."""

    def __init__(self, st_path: str | Path) -> None:
        p = Path(st_path)
        header, data_offset = read_safetensors_header(p)
        raw_meta = header.get("__metadata__") if isinstance(header.get("__metadata__"), dict) else {}
        self.metadata: dict[str, str] = {str(k): str(v) for k, v in raw_meta.items()}
        self._data_offset = data_offset
        self._mm: np.memmap | None = np.memmap(p, dtype=np.uint8, mode="r")
        self._entries: dict[str, dict[str, Any]] = {
            str(k): v
            for k, v in header.items()
            if k != "__metadata__" and isinstance(v, dict) and str(v.get("dtype")) != "I64"
        }

    def close(self) -> None:
        """Closes the underlying read-only memory map immediately instead of waiting for GC."""
        mm = getattr(self, "_mm", None)
        if mm is not None:
            base = getattr(mm, "_mmap", None)
            if base is not None:
                base.close()
            self._mm = None

    def __enter__(self) -> LazySafetensorsF32:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __getitem__(self, key: str) -> np.ndarray:
        if self._mm is None:
            raise ValueError("LazySafetensorsF32 is closed")
        info = self._entries[key]
        dtype = str(info["dtype"])
        shape = tuple(int(d) for d in info["shape"])
        s, e = int(info["data_offsets"][0]), int(info["data_offsets"][1])
        buf = self._mm[self._data_offset + s : self._data_offset + e]
        return decode_safetensors_f32_bytes(buf, dtype, shape, key=key)

    def __iter__(self) -> Iterator[str]:
        return iter(self._entries)

    def __len__(self) -> int:
        return len(self._entries)


def open_lazy_safetensors_f32(st_path: str | Path) -> tuple[LazySafetensorsF32, dict[str, str]]:
    """Opens a safetensors checkpoint for layer-local FP32 materialization without 8+ GiB eager RAM copies."""
    view = LazySafetensorsF32(st_path)
    return view, view.metadata


def load_raw_safetensors_f32(st_path: str | Path) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Loads F16/BF16/F32 tensors from a safetensors file directly into FP32 numpy arrays without PyTorch."""
    view, meta = open_lazy_safetensors_f32(st_path)
    try:
        return {key: view[key] for key in view}, meta
    finally:
        view.close()


def load_fp8_scales_safetensors(path: Path) -> dict[str, float]:
    """Reads scalar activation peaks from `fp8_scales.safetensors` from validated safetensors without heavy deps."""
    if not path.is_file():
        raise FileNotFoundError(f"fp8_scales file not found: {path}")
    header, data_offset = read_safetensors_header(path)
    scales: dict[str, float] = {}
    with safe_open(path, framework="numpy"), path.open("rb") as f:
        for key, info in header.items():
            if key == "__metadata__":
                continue
            dtype = str(info["dtype"])
            s, e = int(info["data_offsets"][0]), int(info["data_offsets"][1])
            if info["shape"] not in ([], [1]):
                raise ValueError(f"{path}: expected a scalar fp8_scale for {key!r}")
            f.seek(data_offset + s)
            buf = f.read(e - s)
            if dtype not in ("F32", "F16", "BF16"):
                raise ValueError(f"{path}: unsupported fp8_scale dtype {dtype!r} for key {key!r}")
            val = float(decode_safetensors_f32_bytes(buf, dtype, (1,), key=key)[0])
            if not math.isfinite(val) or val < 0:
                raise ValueError(f"{path}: negative or non-finite fp8_scale {val} for key {key!r}")
            scales[key] = val
    if not scales:
        raise ValueError(f"{path}: empty fp8_scales profile")
    return scales


def _canonicalize_safetensors_header_in_place(path: Path) -> None:
    """Sorts `__metadata__` keys in place so Rust HashMap RandomState never varies file SHA-256."""
    with open(path, "r+b") as f:
        prefix = f.read(8)
        if len(prefix) != 8:
            return
        header_len = struct.unpack("<Q", prefix)[0]
        raw_header = f.read(header_len)
        header = json.loads(raw_header.decode("utf-8"))
        meta = header.get("__metadata__")
        if not isinstance(meta, dict) or len(meta) <= 1:
            return
        ordered: dict[str, Any] = {"__metadata__": {k: meta[k] for k in sorted(meta)}}
        for k, v in header.items():
            if k != "__metadata__":
                ordered[k] = v
        encoded = json.dumps(ordered, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        if len(encoded) <= header_len:
            f.seek(8)
            f.write(encoded + (b" " * (header_len - len(encoded))))


def save_safetensors_numpy(
    path: str | Path,
    tensors: dict[str, np.ndarray],
    metadata: dict[str, str] | None = None,
    *,
    validate: Callable[[Path], None] | None = None,
) -> str:
    """Saves NumPy tensors to a safetensors file and returns its deterministic SHA-256 hex digest."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    contiguous: dict[str, np.ndarray] = {}
    for k, v in tensors.items():
        if np.issubdtype(v.dtype, np.floating) and not bool(np.isfinite(v).all()):
            raise ValueError(f"Refusing to save non-finite tensor {k!r} to {out_path}")
        contiguous[k] = v if v.flags["C_CONTIGUOUS"] else np.ascontiguousarray(v)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=out_path.parent,
            prefix=f".{out_path.name}.",
            suffix=f".tmp{out_path.suffix}",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
        save_file(contiguous, str(tmp_path), metadata=metadata)
        if metadata and len(metadata) > 1:
            _canonicalize_safetensors_header_in_place(tmp_path)
        with open(tmp_path, "r+b") as fh:
            os.fsync(fh.fileno())
        if validate is not None:
            validate(tmp_path)
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, out_path)
    except BaseException:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return sha256_file(out_path)


def rewrite_safetensors_preserving_bytes(
    src_path: str | Path,
    dst_path: str | Path,
    *,
    metadata: Mapping[str, str] | None = None,
    updated_tensors: Mapping[str, bytes] | None = None,
    transform_tensor: Callable[[str, Mapping[str, Any], bytes], bytes] | None = None,
    sort_keys: bool = False,
    pad_header_to_8: bool = True,
    chunk_size: int = 8 << 20,
) -> str:
    """Streams a safetensors file to `dst_path`, preserving untouched tensor bytes atomically and durably.

    Modified tensors come from `updated_tensors` (pre-encoded raw bytes) or `transform_tensor(key, info, raw_bytes)`.
    Untouched tensors are copied in bounded `chunk_size` chunks without loading the whole checkpoint into RAM.
    Returns the lowercase SHA-256 hex digest of `dst_path`.
    """
    src = Path(src_path)
    dst = Path(dst_path)
    header, data_offset = read_safetensors_header(src)
    tensor_keys = [k for k in header if k != "__metadata__"]
    if sort_keys:
        tensor_keys.sort()

    new_header: dict[str, Any] = {}
    if metadata:
        new_header["__metadata__"] = {str(k): str(v) for k, v in sorted(metadata.items())}

    replaced = updated_tensors or {}
    planned_sizes: dict[str, int] = {}
    cursor = 0
    for key in tensor_keys:
        info = header[key]
        src_s, src_e = int(info["data_offsets"][0]), int(info["data_offsets"][1])
        src_nbytes = src_e - src_s
        if src_nbytes < 0:
            raise ValueError(f"Corrupt safetensors offsets for {key!r}: [{src_s}, {src_e}]")
        nbytes = len(replaced[key]) if key in replaced else src_nbytes
        planned_sizes[key] = nbytes
        new_header[key] = {
            "dtype": str(info["dtype"]),
            "shape": [int(d) for d in info["shape"]],
            "data_offsets": [cursor, cursor + nbytes],
        }
        cursor += nbytes

    header_bytes = json.dumps(new_header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    if pad_header_to_8:
        pad = (8 - (len(header_bytes) % 8)) % 8
        if pad:
            header_bytes += b" " * pad

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=dst.parent,
            prefix=f".{dst.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
        with open(src, "rb") as src_f, open(tmp_path, "wb") as dst_f:
            dst_f.write(struct.pack("<Q", len(header_bytes)))
            dst_f.write(header_bytes)
            for key in tensor_keys:
                info = header[key]
                if key in replaced:
                    dst_f.write(replaced[key])
                    continue
                src_s, src_e = int(info["data_offsets"][0]), int(info["data_offsets"][1])
                src_nbytes = src_e - src_s
                src_f.seek(data_offset + src_s)
                if transform_tensor is not None:
                    raw_buf = src_f.read(src_nbytes)
                    if len(raw_buf) != src_nbytes:
                        raise ValueError(f"Unexpected EOF reading tensor {key!r} from {src}")
                    out_bytes = transform_tensor(key, info, raw_buf)
                    if len(out_bytes) != planned_sizes[key]:
                        raise ValueError(
                            f"Encoded byte length mismatch for {key!r}: "
                            f"expected {planned_sizes[key]}, got {len(out_bytes)}"
                        )
                    dst_f.write(out_bytes)
                    continue
                remaining = src_nbytes
                while remaining > 0:
                    chunk = src_f.read(min(chunk_size, remaining))
                    if not chunk:
                        raise ValueError(f"Unexpected EOF streaming untouched tensor {key!r} from {src}")
                    dst_f.write(chunk)
                    remaining -= len(chunk)
            dst_f.flush()
            os.fsync(dst_f.fileno())
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, dst)
    except BaseException:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return sha256_file(dst)


__all__ = [
    "DERIVED_META_KEY",
    "LazySafetensorsF32",
    "SOURCE_SHA_META_KEY",
    "STAGE_META_KEY",
    "STOCK_SAFETENSORS_NAME",
    "decode_safetensors_f32_bytes",
    "derived_safetensors_metadata",
    "load_fp8_scales_safetensors",
    "load_raw_safetensors_f32",
    "open_lazy_safetensors_f32",
    "read_safetensors_header",
    "read_safetensors_metadata",
    "resolve_safetensors_path",
    "resolve_stock_safetensors_path",
    "rewrite_safetensors_preserving_bytes",
    "save_safetensors_numpy",
    "sha256_file",
]
