"""Self-contained CoreML MIL text & MILBlob v2 (`weights/weight.bin`) parsing helpers for bundle auditing."""

from __future__ import annotations

import math
import mmap
import re
import struct
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from safetensors import safe_open

MIL_STMT_RE = re.compile(
    r"^\s*(?:tensor<[^>]+>|\w+)\s+(?P<var>\w+)\s*=\s*(?P<op>\w+)\((?P<args>.*)\)\[(?P<attrs>.*)\];\s*$"
)
MIL_NAME_RE = re.compile(r'name\s*=\s*(?:tensor<string,\s*\[\]>|string)\("([^"]+)"\)')
MIL_BLOB_RE = re.compile(
    r"(?P<key>\w+)\s*=\s*tensor<(?P<dtype>\w+),\s*\[(?P<shape>[^\]]*)\]>"
    r'\(BLOBFILE\(\s*path\s*=\s*(?:tensor<string,\s*\[\]>|string)\("@model_path/weights/weight\.bin"\),\s*'
    r"offset\s*=\s*(?:tensor<uint64,\s*\[\]>|uint64)\((?P<offset>\d+)\)\)\)"
)
MIL_SCALAR_RE = re.compile(r"\bval\s*=\s*(?:tensor<(?P<tdtype>\w+),\s*\[\]>|(?P<sdtype>\w+))\((?P<val>[^)]+)\)")
MIL_TENSOR_LITERAL_RE = re.compile(
    r"\btensor<(?P<dtype>fp16|fp32|fp64),\s*\[(?P<shape>[^\]]*)\]>\((?!\s*BLOBFILE\b)(?P<vals>[^)]+)\)"
)
MIL_FLOAT_CALL_RE = re.compile(r"\b(?P<dtype>fp16|fp32|fp64)\((?P<val>[^)]+)\)")
MIL_NONFINITE_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_])[+-]?(?:nan|inf|infinity)(?![A-Za-z0-9_])",
    re.IGNORECASE,
)
MIL_FORBIDDEN_ANE_BINARY_POINT_RE = re.compile(r"\bANEBinaryPoint\b")
MIL_KV_RE = re.compile(r"\b(\w+)\s*=\s*(\w+)\b")

_MIL_DTYPE_TO_BLOB: dict[str, tuple[int, int]] = {
    "fp16": (1, 16),
    "fp32": (2, 32),
    "uint8": (3, 8),
    "int8": (4, 8),
    "int4": (8, 4),
    "uint1": (9, 1),
    "uint2": (10, 2),
    "uint4": (11, 4),
    "uint3": (12, 3),
    "uint6": (13, 6),
}

_SUBBYTE_BLOB_BITS: dict[int, int] = {
    8: 4,
    9: 1,
    10: 2,
    11: 4,
    12: 3,
    13: 6,
}


def verify_milblob_binding(
    records: Mapping[int, tuple[int, int, int, int]],
    mil_dtype: str,
    mil_shape: tuple[int, ...],
    offset: int,
    context: str,
) -> tuple[int, int, int, int]:
    """Verifies that a MIL `BLOBFILE` descriptor matches `weights/weight.bin` record dtype and packed bit width."""
    if offset not in records:
        raise ValueError(f"{context}: unknown MILBlob offset {offset}")
    rec = records[offset]
    rec_dtype, payload_bytes, _, padding_bits = rec
    spec = _MIL_DTYPE_TO_BLOB.get(mil_dtype)
    if spec is None:
        raise ValueError(f"{context}: unsupported MIL BLOBFILE dtype {mil_dtype!r}")
    expected_rec_dtype, bits_per_elem = spec
    if rec_dtype != expected_rec_dtype:
        raise ValueError(
            f"{context}: MIL dtype {mil_dtype!r} (record dtype {expected_rec_dtype}) "
            f"does not match weight.bin record dtype {rec_dtype} at offset {offset}"
        )
    if bits_per_elem >= 8 and padding_bits != 0:
        raise ValueError(f"{context}: unexpected non-zero padding_bits={padding_bits} for {mil_dtype!r}")
    if any(dim <= 0 for dim in mil_shape):
        raise ValueError(f"{context}: non-positive dimension in {mil_shape}")
    numel = math.prod(mil_shape) if mil_shape else 1
    expected_bits = int(numel) * bits_per_elem
    actual_bits = payload_bytes * 8 - padding_bits
    if actual_bits != expected_bits:
        raise ValueError(
            f"{context}: shape {mil_shape} ({mil_dtype}) expects {expected_bits} bits, "
            f"but weight.bin record at offset {offset} holds {actual_bits} bits "
            f"(payload_bytes={payload_bytes}, padding_bits={padding_bits})"
        )
    return rec


def parse_mil_float(token: str) -> float:
    """Parses a decimal or C99 hex floating-point scalar literal from CoreML MIL text."""
    s = token.strip()
    return float.fromhex(s) if s.startswith(("0x", "+0x", "-0x")) else float(s)


_FINITE_CHUNK_ELEMS = 262_144


def _is_fp16_buffer_all_finite(
    mm: mmap.mmap,
    data_start: int,
    count: int,
    scratch: np.ndarray,
) -> bool:
    """Exact IEEE-754 binary16 finiteness check across every element via single-pass abs-bits max."""
    pos = 0
    mask = np.uint16(0x7FFF)
    while pos < count:
        take = min(_FINITE_CHUNK_ELEMS, count - pos)
        u16 = np.frombuffer(mm, dtype="<u2", count=take, offset=data_start + pos * 2)
        buf = scratch[:take]
        np.bitwise_and(u16, mask, out=buf)
        if int(buf.max()) >= 0x7C00:
            return False
        pos += take
    return True


def _is_fp32_buffer_all_finite(
    mm: mmap.mmap,
    data_start: int,
    count: int,
    scratch: np.ndarray,
) -> bool:
    """Exact IEEE-754 binary32 finiteness check across every element via single-pass abs-bits max."""
    pos = 0
    mask = np.uint32(0x7FFFFFFF)
    while pos < count:
        take = min(_FINITE_CHUNK_ELEMS, count - pos)
        u32 = np.frombuffer(mm, dtype="<u4", count=take, offset=data_start + pos * 4)
        buf = scratch[:take]
        np.bitwise_and(u32, mask, out=buf)
        if int(buf.max()) >= 0x7F800000:
            return False
        pos += take
    return True


def index_milblob_v2(mm: mmap.mmap, blob_path: Path) -> dict[int, tuple[int, int, int, int]]:
    """Parses MILBlob v2 descriptors and verifies every FP16/FP32 record is finite."""
    size = len(mm)
    if size < 64:
        raise ValueError(f"{blob_path}: file smaller than 64-byte MILBlob header ({size} bytes)")
    count, version = struct.unpack_from("<II", mm, 0)
    if version != 2:
        raise ValueError(f"{blob_path}: expected MILBlob v2, got version {version}")
    if count < 1:
        raise ValueError(f"{blob_path}: empty MILBlob (count={count})")
    records: dict[int, tuple[int, int, int, int]] = {}
    off = 64
    last_end = 64
    scratch_u16: np.ndarray | None = None
    scratch_u32: np.ndarray | None = None
    for idx in range(count):
        if off + 64 > size:
            raise ValueError(f"{blob_path}: truncated record {idx} metadata at offset {off}")
        sentinel, dtype, payload_bytes, data_start, padding_bits = struct.unpack_from("<IIQQQ", mm, off)
        if sentinel != 0xDEADBEEF:
            raise ValueError(f"{blob_path}: bad MILBlob sentinel {sentinel:#x} at offset {off}")
        if data_start != off + 64 or payload_bytes == 0 or data_start + payload_bytes > size:
            raise ValueError(
                f"{blob_path}: invalid MILBlob extent at offset {off} "
                f"(data_start={data_start}, payload_bytes={payload_bytes}, file_size={size})"
            )
        if dtype not in _SUBBYTE_BLOB_BITS and padding_bits:
            raise ValueError(f"{blob_path}: invalid padding_bits={padding_bits} at offset {off}")
        if dtype == 1:
            if payload_bytes % 2 != 0:
                raise ValueError(f"{blob_path}: misaligned FP16 record at offset {off}")
            if scratch_u16 is None:
                scratch_u16 = np.empty(_FINITE_CHUNK_ELEMS, dtype=np.uint16)
            if not _is_fp16_buffer_all_finite(mm, data_start, payload_bytes // 2, scratch_u16):
                raise ValueError(f"{blob_path}: non-finite FP16 weight record at offset {off}")
        elif dtype == 2:
            if payload_bytes % 4 != 0:
                raise ValueError(f"{blob_path}: misaligned FP32 record at offset {off}")
            if scratch_u32 is None:
                scratch_u32 = np.empty(_FINITE_CHUNK_ELEMS, dtype=np.uint32)
            if not _is_fp32_buffer_all_finite(mm, data_start, payload_bytes // 4, scratch_u32):
                raise ValueError(f"{blob_path}: non-finite FP32 weight record at offset {off}")
        elif dtype in _SUBBYTE_BLOB_BITS:
            elem_bits = _SUBBYTE_BLOB_BITS[dtype]
            if (
                padding_bits >= 8
                or payload_bytes * 8 <= padding_bits
                or (payload_bytes * 8 - padding_bits) % elem_bits != 0
            ):
                raise ValueError(f"{blob_path}: invalid {elem_bits}-bit padding_bits={padding_bits} at offset {off}")
        elif dtype not in (3, 4):
            raise ValueError(f"{blob_path}: unsupported MILBlob dtype {dtype} at offset {off}")
        records[off] = (dtype, payload_bytes, data_start, padding_bits)
        last_end = data_start + payload_bytes
        off = (last_end + 63) & ~63
    aligned_end = off
    if size == last_end:
        return records
    if size == aligned_end:
        if mm[last_end:aligned_end] != b"\x00" * (aligned_end - last_end):
            raise ValueError(f"{blob_path}: non-zero trailing padding after MILBlob records")
        return records
    raise ValueError(f"{blob_path}: trailing bytes after MILBlob records ({last_end}/{aligned_end} != {size})")


def decode_milblob_tensor(
    mm: mmap.mmap,
    records: dict[int, tuple[int, int, int, int]],
    offset: int,
    shape: tuple[int, ...],
) -> np.ndarray:
    """Decodes one indexed MILBlob v2 record into a reshaped NumPy array."""
    if offset not in records:
        raise ValueError(f"MILBlob offset {offset} not found in weight.bin")
    dtype, payload_bytes, data_start, padding_bits = records[offset]
    numel = math.prod(shape) if shape else 1
    if dtype == 1:
        arr = np.frombuffer(mm, dtype="<f2", count=payload_bytes // 2, offset=data_start).astype(np.float32)
    elif dtype == 2:
        arr = np.frombuffer(mm, dtype="<f4", count=payload_bytes // 4, offset=data_start).astype(np.float32)
    elif dtype == 4:
        arr = np.array(np.frombuffer(mm, dtype=np.int8, count=payload_bytes, offset=data_start), copy=True)
    elif dtype == 3:
        arr = np.array(np.frombuffer(mm, dtype=np.uint8, count=payload_bytes, offset=data_start), copy=True)
    elif dtype in (8, 11):
        raw = np.frombuffer(mm, dtype=np.uint8, count=payload_bytes, offset=data_start)
        unpacked = np.empty(raw.size * 2, dtype=np.uint8)
        unpacked[0::2] = raw & 0x0F
        unpacked[1::2] = (raw >> 4) & 0x0F
        del raw
        n_elems = (payload_bytes * 8 - padding_bits) // 4
        arr = unpacked[:n_elems]
        if dtype == 8:
            arr = ((arr.astype(np.int8) ^ np.int8(8)) - np.int8(8)).astype(np.int8)
    elif dtype == 9:
        raw = np.frombuffer(mm, dtype=np.uint8, count=payload_bytes, offset=data_start)
        n_bits = payload_bytes * 8 - padding_bits
        arr = np.unpackbits(raw, bitorder="little")[:n_bits]
    elif dtype == 10:
        raw = np.frombuffer(mm, dtype=np.uint8, count=payload_bytes, offset=data_start)
        n_bits = payload_bytes * 8 - padding_bits
        if n_bits % 2 != 0:
            raise ValueError(f"MILBlob offset {offset}: 2-bit payload has {n_bits} bits (not divisible by 2)")
        unp2 = np.empty(raw.size * 4, dtype=np.uint8)
        unp2[0::4] = raw & np.uint8(0x03)
        unp2[1::4] = (raw >> np.uint8(2)) & np.uint8(0x03)
        unp2[2::4] = (raw >> np.uint8(4)) & np.uint8(0x03)
        unp2[3::4] = (raw >> np.uint8(6)) & np.uint8(0x03)
        arr = unp2[: n_bits // 2]
    elif dtype in (12, 13):
        elem_bits = _SUBBYTE_BLOB_BITS[dtype]
        raw = np.frombuffer(mm, dtype=np.uint8, count=payload_bytes, offset=data_start)
        bits = np.unpackbits(raw, bitorder="little")
        n_bits = payload_bytes * 8 - padding_bits
        if n_bits % elem_bits != 0:
            raise ValueError(
                f"MILBlob offset {offset}: {elem_bits}-bit payload has {n_bits} bits (not divisible by {elem_bits})"
            )
        bg = bits[:n_bits].reshape(-1, elem_bits)
        acc = np.zeros(bg.shape[0], dtype=np.uint8)
        for bit_i in range(elem_bits):
            acc |= bg[:, bit_i] << np.uint8(bit_i)
        arr = acc
    else:
        raise ValueError(f"Unsupported MILBlob dtype {dtype} at offset {offset}")
    if arr.size != numel:
        raise ValueError(f"MILBlob offset {offset}: decoded {arr.size} elements, expected {numel} for shape {shape}")
    return arr.reshape(shape)


MIL_FUNC_HEADER_RE = re.compile(r"^\s*func\s+(?P<name>\w+)\b[^\{]*\((?P<params>[^)]*)\)\s*\{\s*$")
MIL_FUNC_RETURN_RE = re.compile(r"^\s*\}\s*->\s*\((?P<outputs>[^)]*)\)\s*;\s*$")


_MIL_FLOAT_MAX: dict[str, float] = {
    "fp16": float(np.finfo(np.float16).max),
    "fp32": float(np.finfo(np.float32).max),
    "fp64": float(np.finfo(np.float64).max),
}


def _check_mil_float_value(mil_path: Path, op_name: str, dtype: str, token: str, kind: str) -> None:
    """Verifies a MIL floating-point literal token is finite and within `dtype` range."""
    value = parse_mil_float(token)
    if not math.isfinite(value) or abs(value) > _MIL_FLOAT_MAX[dtype]:
        raise ValueError(f"{mil_path}: {op_name} has non-finite or overflowing {dtype} {kind}")


def parse_mil_functions(
    mil_path: Path,
) -> dict[str, tuple[str, dict[str, tuple[str, str, str, str]], dict[str, tuple[str, str, str, str]], str | None]]:
    """Parses every `func <name>(...) { ... } -> (...);` block in a CoreML `model.mil` program.

    Returns `{func_name: (params_str, ops_by_name, vars_by_name, return_var)}`, supporting both single-function
    (`main`) and MultiFunction (`t32`, `t112`, ...) MIL programs without cross-function symbol collisions.
    """
    functions: dict[
        str, tuple[str, dict[str, tuple[str, str, str, str]], dict[str, tuple[str, str, str, str]], str | None]
    ] = {}
    cur_name: str | None = None
    cur_params = ""
    ops_by_name: dict[str, tuple[str, str, str, str]] = {}
    vars_by_name: dict[str, tuple[str, str, str, str]] = {}

    with mil_path.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.rstrip("\r\n")
            if "ANEBinaryPoint" in line and MIL_FORBIDDEN_ANE_BINARY_POINT_RE.search(line) is not None:
                raise ValueError(
                    f"{mil_path}: forbidden private ANEBinaryPoint attribute (causes SIGSEGV in CoreML.framework)"
                )
            if "func" in line:
                hm = MIL_FUNC_HEADER_RE.match(line)
                if hm is not None:
                    if cur_name is not None:
                        raise ValueError(f"{mil_path}: nested or unclosed MIL function {cur_name!r}")
                    cur_name = hm.group("name")
                    if cur_name in functions:
                        raise ValueError(f"{mil_path}: duplicate MIL function {cur_name!r}")
                    cur_params = hm.group("params")
                    ops_by_name = {}
                    vars_by_name = {}
                    continue
            if "->" in line:
                rm = MIL_FUNC_RETURN_RE.match(line)
                if rm is not None:
                    if cur_name is None:
                        raise ValueError(f"{mil_path}: unexpected MIL function return outside function")
                    outs = [tok.strip() for tok in rm.group("outputs").split(",") if tok.strip()]
                    ret_var = outs[0] if len(outs) == 1 else None
                    if not ops_by_name:
                        raise ValueError(f"{mil_path}: MIL function {cur_name!r} has no parsed operations")
                    functions[cur_name] = (cur_params, ops_by_name, vars_by_name, ret_var)
                    cur_name = None
                    cur_params = ""
                    ops_by_name = {}
                    vars_by_name = {}
                    continue
            m = MIL_STMT_RE.match(line) if "=" in line else None
            if m is None:
                if "BLOBFILE" in line:
                    raise ValueError(f"{mil_path}: unparsed BLOBFILE statement")
                if MIL_NONFINITE_TOKEN_RE.search(line):
                    raise ValueError(f"{mil_path}: unparsed MIL line contains non-finite literal: {line.strip()}")
                continue
            if cur_name is None:
                raise ValueError(f"{mil_path}: MIL statement outside function: {line.strip()}")
            var, op, args, attrs = m.group("var", "op", "args", "attrs")
            if "name" in attrs:
                nm = MIL_NAME_RE.search(attrs)
                op_name = nm.group(1) if nm is not None else var
            else:
                op_name = var
            if op_name in ops_by_name or var in vars_by_name:
                raise ValueError(f"{mil_path}: duplicate MIL definition {op_name!r} or {var!r} in func {cur_name!r}")
            has_fp_attrs = "fp" in attrs
            if has_fp_attrs and "val" in attrs:
                for sm in MIL_SCALAR_RE.finditer(attrs):
                    dtype = sm.group("tdtype") or sm.group("sdtype")
                    if dtype in ("fp16", "fp32", "fp64"):
                        _check_mil_float_value(mil_path, op_name, dtype, sm.group("val"), "scalar")
            if has_fp_attrs or "fp" in args:
                args_and_attrs = f"{args}, {attrs}"
                for fm in MIL_FLOAT_CALL_RE.finditer(args_and_attrs):
                    _check_mil_float_value(mil_path, op_name, fm.group("dtype"), fm.group("val"), "scalar")
                if "tensor<" in args_and_attrs:
                    for tm in MIL_TENSOR_LITERAL_RE.finditer(args_and_attrs):
                        dtype = tm.group("dtype")
                        raw_vals = tm.group("vals").replace("[", " ").replace("]", " ")
                        if not raw_vals.strip():
                            shape_dims = [s.strip() for s in tm.group("shape").split(",") if s.strip()]
                            if not shape_dims or all(d != "0" for d in shape_dims):
                                shape_txt = tm.group("shape")
                                raise ValueError(
                                    f"{mil_path}: {op_name} has empty {dtype} tensor literal for shape [{shape_txt}]"
                                )
                            continue
                        for tok in raw_vals.split(","):
                            _check_mil_float_value(mil_path, op_name, dtype, tok, "tensor literal")
            ops_by_name[op_name] = (op, var, args, attrs)
            vars_by_name[var] = (op, op_name, args, attrs)

    if cur_name is not None:
        raise ValueError(f"{mil_path}: unclosed or truncated MIL function {cur_name!r}")
    if not functions:
        raise ValueError(f"{mil_path}: no parsed MIL operations")
    return functions


def parse_mil_program(
    mil_path: Path,
    *,
    function_name: str | None = None,
) -> tuple[dict[str, tuple[str, str, str, str]], dict[str, tuple[str, str, str, str]]]:
    """Parses statements in a CoreML `model.mil` function into `(ops_by_name, vars_by_name)` maps."""
    functions = parse_mil_functions(mil_path)
    if function_name is not None:
        if function_name not in functions:
            raise ValueError(
                f"{mil_path}: function {function_name!r} not found (available: {sorted(functions)})"
            )
        _, ops_by_name, vars_by_name, _ = functions[function_name]
        return ops_by_name, vars_by_name
    if "main" in functions:
        _, ops_by_name, vars_by_name, _ = functions["main"]
        return ops_by_name, vars_by_name
    if len(functions) == 1:
        _, ops_by_name, vars_by_name, _ = next(iter(functions.values()))
        return ops_by_name, vars_by_name
    raise ValueError(
        f"{mil_path}: MultiFunction MIL program ({sorted(functions)}) requires explicit function_name"
    )


def mil_blob_args(text: str) -> dict[str, tuple[str, tuple[int, ...], int]]:
    """Extracts `key -> (dtype, shape, offset)` descriptors for BLOBFILE references in MIL args/attrs."""
    out: dict[str, tuple[str, tuple[int, ...], int]] = {}
    for m in MIL_BLOB_RE.finditer(text):
        shape_txt = m.group("shape").strip()
        shape = tuple(int(s) for s in shape_txt.split(",")) if shape_txt else ()
        out[m.group("key")] = (m.group("dtype"), shape, int(m.group("offset")))
    if len(out) != text.count("BLOBFILE"):
        raise ValueError("Malformed or duplicate BLOBFILE (expected @model_path/weights/weight.bin)")
    return out


def mil_arg_vars(args: str) -> dict[str, str]:
    """Extracts `param -> var_name` bindings from a MIL op argument string."""
    return dict(MIL_KV_RE.findall(args))


def audit_mil_file_streaming(
    mil_path: Path,
    records: Mapping[int, tuple[int, int, int, int]],
    model_label: str,
) -> tuple[list[str], int, int]:
    """Single-pass streaming CoreML `model.mil` validator verifying syntax, duplicates, literals & BLOBFILE bindings.

    Validates every line on the fly while retaining only per-function `seen_ops`/`seen_vars` name sets instead of
    materializing full `(op, var, args, attrs)` tuples in `ops_by_name` and `vars_by_name` dictionaries.
    """
    fn_names: list[str] = []
    seen_fns: set[str] = set()
    cur_name: str | None = None
    seen_ops: set[str] = set()
    seen_vars: set[str] = set()
    cur_op_count = 0
    total_ops = 0
    total_blobs = 0

    with mil_path.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.rstrip("\r\n")
            if "ANEBinaryPoint" in line and MIL_FORBIDDEN_ANE_BINARY_POINT_RE.search(line) is not None:
                raise ValueError(
                    f"{mil_path}: forbidden private ANEBinaryPoint attribute (causes SIGSEGV in CoreML.framework)"
                )
            if "func" in line:
                hm = MIL_FUNC_HEADER_RE.match(line)
                if hm is not None:
                    if cur_name is not None:
                        raise ValueError(f"{mil_path}: nested or unclosed MIL function {cur_name!r}")
                    cur_name = hm.group("name")
                    if cur_name in seen_fns:
                        raise ValueError(f"{mil_path}: duplicate MIL function {cur_name!r}")
                    seen_fns.add(cur_name)
                    seen_ops.clear()
                    seen_vars.clear()
                    cur_op_count = 0
                    continue
            if "->" in line:
                rm = MIL_FUNC_RETURN_RE.match(line)
                if rm is not None:
                    if cur_name is None:
                        raise ValueError(f"{mil_path}: unexpected MIL function return outside function")
                    if cur_op_count == 0:
                        raise ValueError(f"{mil_path}: MIL function {cur_name!r} has no parsed operations")
                    fn_names.append(cur_name)
                    cur_name = None
                    seen_ops.clear()
                    seen_vars.clear()
                    cur_op_count = 0
                    continue
            m = MIL_STMT_RE.match(line) if "=" in line else None
            if m is None:
                if "BLOBFILE" in line:
                    raise ValueError(f"{mil_path}: unparsed BLOBFILE statement")
                if MIL_NONFINITE_TOKEN_RE.search(line):
                    raise ValueError(f"{mil_path}: unparsed MIL line contains non-finite literal: {line.strip()}")
                continue
            if cur_name is None:
                raise ValueError(f"{mil_path}: MIL statement outside function: {line.strip()}")
            var, args, attrs = m.group("var", "args", "attrs")
            if "name" in attrs:
                nm = MIL_NAME_RE.search(attrs)
                op_name = nm.group(1) if nm is not None else var
            else:
                op_name = var
            if op_name in seen_ops or var in seen_vars:
                raise ValueError(f"{mil_path}: duplicate MIL definition {op_name!r} or {var!r} in func {cur_name!r}")
            seen_ops.add(op_name)
            seen_vars.add(var)
            has_fp_attrs = "fp" in attrs
            if has_fp_attrs and "val" in attrs:
                for sm in MIL_SCALAR_RE.finditer(attrs):
                    dtype = sm.group("tdtype") or sm.group("sdtype")
                    if dtype in ("fp16", "fp32", "fp64"):
                        _check_mil_float_value(mil_path, op_name, dtype, sm.group("val"), "scalar")
            if has_fp_attrs or "fp" in args:
                for text_part in (args, attrs):
                    if "fp" not in text_part:
                        continue
                    for fm in MIL_FLOAT_CALL_RE.finditer(text_part):
                        _check_mil_float_value(mil_path, op_name, fm.group("dtype"), fm.group("val"), "scalar")
                    if "tensor<" in text_part:
                        for tm in MIL_TENSOR_LITERAL_RE.finditer(text_part):
                            dtype = tm.group("dtype")
                            raw_vals = tm.group("vals").replace("[", " ").replace("]", " ")
                            if not raw_vals.strip():
                                shape_dims = [s.strip() for s in tm.group("shape").split(",") if s.strip()]
                                if not shape_dims or all(d != "0" for d in shape_dims):
                                    shape_txt = tm.group("shape")
                                    raise ValueError(
                                        f"{mil_path}: {op_name} has empty {dtype} tensor literal "
                                        f"for shape [{shape_txt}]"
                                    )
                                continue
                            for tok in raw_vals.split(","):
                                _check_mil_float_value(mil_path, op_name, dtype, tok, "tensor literal")
            if "BLOBFILE" in args or "BLOBFILE" in attrs:
                seen_blob_keys: set[str] | None = set() if ("BLOBFILE" in args and "BLOBFILE" in attrs) else None
                for text_part in (args, attrs):
                    if "BLOBFILE" not in text_part:
                        continue
                    for key, (m_dtype, m_shape, off) in mil_blob_args(text_part).items():
                        if seen_blob_keys is not None:
                            if key in seen_blob_keys:
                                raise ValueError(
                                    f"{mil_path}: duplicate BLOBFILE key {key!r} in {op_name} ({cur_name})"
                                )
                            seen_blob_keys.add(key)
                        verify_milblob_binding(
                            records,
                            m_dtype,
                            m_shape,
                            off,
                            f"{model_label}[{cur_name}]: {op_name}.{key}",
                        )
                        total_blobs += 1
            cur_op_count += 1
            total_ops += 1

    if cur_name is not None:
        raise ValueError(f"{mil_path}: unclosed or truncated MIL function {cur_name!r}")
    if not fn_names:
        raise ValueError(f"{mil_path}: no parsed MIL operations")
    return fn_names, total_ops, total_blobs


def audit_coreml_bundle_mil(bundle_dir: Path) -> dict[str, Any]:
    """Audits every compiled `.mlmodelc` in `bundle_dir` directly from `model.mil` and `weights/weight.bin`.

    Verifies that every MILBlob v2 FP16/FP32 weight record is finite, every BLOBFILE offset referenced in
    `model.mil` resolves in `weights/weight.bin`, and any companion `cpu_head.safetensors` is finite.
    Raises `FileNotFoundError` or `ValueError` loudly on missing or corrupted artifacts.
    """
    bundle_path = Path(bundle_dir)
    if not bundle_path.is_dir():
        raise FileNotFoundError(f"Missing CoreML bundle directory: {bundle_path}")

    mlmodelc_dirs = sorted(p for p in bundle_path.glob("*.mlmodelc") if p.is_dir())
    if not mlmodelc_dirs:
        raise FileNotFoundError(f"{bundle_path}: no compiled *.mlmodelc directories found")

    models_audited: list[str] = []
    total_records = 0
    for model_dir in mlmodelc_dirs:
        mil_path = model_dir / "model.mil"
        blob_path = model_dir / "weights" / "weight.bin"
        if not mil_path.is_file():
            raise FileNotFoundError(f"{model_dir}: missing model.mil")
        if not blob_path.is_file():
            raise FileNotFoundError(f"{model_dir}: missing weights/weight.bin")
        with blob_path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            records = index_milblob_v2(mm, blob_path)
        audit_mil_file_streaming(mil_path, records, model_dir.name)
        models_audited.append(model_dir.name)
        total_records += len(records)

    cpu_head_path = bundle_path / "cpu_head.safetensors"
    if cpu_head_path.is_file():
        import json as _json

        with cpu_head_path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            file_size = len(mm)
            if file_size < 8:
                raise ValueError(f"{cpu_head_path}: truncated safetensors file ({file_size} bytes)")
            header_len = struct.unpack_from("<Q", mm, 0)[0]
            if header_len > file_size - 8:
                raise ValueError(f"{cpu_head_path}: safetensors header exceeds file size")
            header = _json.loads(mm[8 : 8 + header_len].decode("utf-8"))
            data_offset = 8 + header_len
            scratch_u16: np.ndarray | None = None
            scratch_u32: np.ndarray | None = None
            other_fp_keys: list[str] = []
            for k, info in header.items():
                if k == "__metadata__" or not isinstance(info, dict):
                    continue
                dtype = str(info["dtype"])
                s, e = int(info["data_offsets"][0]), int(info["data_offsets"][1])
                if s < 0 or e < s or data_offset + e > file_size:
                    raise ValueError(f"{cpu_head_path}: invalid data_offsets [{s}, {e}] for {k}")
                if dtype == "F16":
                    if (e - s) % 2 != 0:
                        raise ValueError(f"{cpu_head_path}: misaligned F16 tensor {k}")
                    if scratch_u16 is None:
                        scratch_u16 = np.empty(_FINITE_CHUNK_ELEMS, dtype=np.uint16)
                    if not _is_fp16_buffer_all_finite(mm, data_offset + s, (e - s) // 2, scratch_u16):
                        raise ValueError(f"{cpu_head_path}: non-finite tensor {k}")
                elif dtype == "F32":
                    if (e - s) % 4 != 0:
                        raise ValueError(f"{cpu_head_path}: misaligned F32 tensor {k}")
                    if scratch_u32 is None:
                        scratch_u32 = np.empty(_FINITE_CHUNK_ELEMS, dtype=np.uint32)
                    if not _is_fp32_buffer_all_finite(mm, data_offset + s, (e - s) // 4, scratch_u32):
                        raise ValueError(f"{cpu_head_path}: non-finite tensor {k}")
                elif dtype in ("BF16", "F64"):
                    other_fp_keys.append(k)
        if other_fp_keys:
            with safe_open(str(cpu_head_path), framework="numpy") as f:
                for k in other_fp_keys:
                    arr = np.asarray(f.get_tensor(k))
                    if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
                        raise ValueError(f"{cpu_head_path}: non-finite tensor {k}")

    return {
        "bundle_dir": str(bundle_path),
        "models_audited": models_audited,
        "blob_records": total_records,
        "sticky_inf_count": None,
        "sticky_inf_measured": False,
    }


__all__ = [
    "MIL_BLOB_RE",
    "MIL_FLOAT_CALL_RE",
    "MIL_FUNC_HEADER_RE",
    "MIL_FUNC_RETURN_RE",
    "MIL_KV_RE",
    "MIL_NAME_RE",
    "MIL_NONFINITE_TOKEN_RE",
    "MIL_SCALAR_RE",
    "MIL_STMT_RE",
    "MIL_TENSOR_LITERAL_RE",
    "audit_coreml_bundle_mil",
    "audit_mil_file_streaming",
    "decode_milblob_tensor",
    "index_milblob_v2",
    "mil_arg_vars",
    "mil_blob_args",
    "parse_mil_float",
    "parse_mil_functions",
    "parse_mil_program",
    "verify_milblob_binding",
]
