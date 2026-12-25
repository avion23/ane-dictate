"""Self-contained CoreML MIL text & MILBlob v2 (`weights/weight.bin`) parsing helpers for bundle auditing."""

from __future__ import annotations

import math
import mmap
import struct
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from safetensors import safe_open


def _is_ident_char(ch: str) -> bool:
    return (ch.isascii() and ch.isalnum()) or ch == "_"


def _is_ident(s: str) -> bool:
    return bool(s) and all(_is_ident_char(ch) for ch in s)


def _has_word_token(text: str, token: str) -> bool:
    start = 0
    tlen = len(token)
    n = len(text)
    while True:
        idx = text.find(token, start)
        if idx < 0:
            return False
        left_ok = idx == 0 or not _is_ident_char(text[idx - 1])
        right_ok = idx + tlen == n or not _is_ident_char(text[idx + tlen])
        if left_ok and right_ok:
            return True
        start = idx + 1


def has_forbidden_ane_binary_point(text: str) -> bool:
    """True when MIL text references the private `ANEBinaryPoint` identifier."""
    return "ANEBinaryPoint" in text and _has_word_token(text, "ANEBinaryPoint")


def _has_nonfinite_token(line: str) -> bool:
    low = line.lower()
    if "nan" not in low and "inf" not in low:
        return False
    n = len(low)
    i = 0
    while i < n:
        if _is_ident_char(low[i]):
            j = i + 1
            while j < n and _is_ident_char(low[j]):
                j += 1
            tok = low[i:j]
            if tok in ("nan", "inf", "infinity"):
                return True
            i = j
        else:
            i += 1
    return False


def _strip_leading_type(s: str) -> str | None:
    """Strips a leading MIL type (`tensor<...>` or identifier word) and returns the remaining stripped text."""
    s = s.lstrip()
    if s.startswith("tensor<"):
        close = s.find(">")
        if close < 0:
            return None
        return s[close + 1 :].lstrip()
    j = 0
    while j < len(s) and _is_ident_char(s[j]):
        j += 1
    if j == 0:
        return None
    return s[j:].lstrip()


def _parse_mil_stmt_parts(line: str) -> tuple[str, str, str, str] | None:
    """Parses a single-LHS MIL statement `<type> <var> = <op>(<args>)[<attrs>];`."""
    stripped = line.strip()
    if not stripped.endswith("];"):
        return None
    eq_idx = stripped.find("=")
    if eq_idx < 0:
        return None
    lhs = stripped[:eq_idx].strip()
    rhs = stripped[eq_idx + 1 :].lstrip()
    var = _strip_leading_type(lhs)
    if var is None or not _is_ident(var):
        return None
    paren_idx = rhs.find("(")
    if paren_idx <= 0:
        return None
    op = rhs[:paren_idx].strip()
    if not _is_ident(op):
        return None
    # Locate matching `)[` separating op args from attrs (`name = ...`).
    depth = 0
    close_paren = -1
    in_str = False
    escape = False
    for idx in range(paren_idx, len(rhs)):
        ch = rhs[idx]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                close_paren = idx
                break
    if close_paren < 0 or close_paren + 1 >= len(rhs) or rhs[close_paren + 1] != "[":
        return None
    args = rhs[paren_idx + 1 : close_paren]
    attrs = rhs[close_paren + 2 : -2]
    return (var, op, args, attrs)


def _extract_mil_name(attrs: str) -> str | None:
    idx = 0
    while True:
        pos = attrs.find("name", idx)
        if pos < 0:
            return None
        if pos > 0 and _is_ident_char(attrs[pos - 1]):
            idx = pos + 4
            continue
        rest = attrs[pos + 4 :].lstrip()
        if not rest.startswith("="):
            idx = pos + 4
            continue
        val = rest[1:].lstrip()
        if val.startswith('string("'):
            s = val[len('string("') :]
            end = s.find('")')
            return s[:end] if end > 0 else None
        if val.startswith("tensor<string"):
            comma_end = val.find('>("')
            if comma_end >= 0 and val[comma_end:].startswith('>("'):
                s = val[comma_end + 3 :]
                end = s.find('")')
                return s[:end] if end > 0 else None
        idx = pos + 4


def _iter_mil_scalar_vals(attrs: str) -> list[tuple[str, str]]:
    """Extracts `(dtype, raw_val)` from `val = [tensor<dtype, []>|dtype](raw_val)` entries."""
    out: list[tuple[str, str]] = []
    idx = 0
    while True:
        pos = attrs.find("val", idx)
        if pos < 0:
            return out
        if (pos > 0 and _is_ident_char(attrs[pos - 1])) or (
            pos + 3 < len(attrs) and _is_ident_char(attrs[pos + 3])
        ):
            idx = pos + 3
            continue
        rest = attrs[pos + 3 :].lstrip()
        if not rest.startswith("="):
            idx = pos + 3
            continue
        val = rest[1:].lstrip()
        dtype = ""
        after = ""
        if val.startswith("tensor<"):
            close_gt = val.find(">(")
            if close_gt > 0:
                inner = val[7:close_gt]
                t_dt, sep, t_shape = inner.partition(",")
                if sep and t_shape.strip() == "[]":
                    dtype = t_dt.strip()
                    after = val[close_gt + 2 :]
        else:
            p = val.find("(")
            if p > 0 and _is_ident(val[:p]):
                dtype = val[:p]
                after = val[p + 1 :]
        if dtype and after:
            close_p = after.find(")")
            if close_p > 0:
                out.append((dtype, after[:close_p]))
        idx = pos + 3


def _iter_mil_float_calls(text: str) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for dtype in ("fp16", "fp32", "fp64"):
        start = 0
        marker = f"{dtype}("
        mlen = len(marker)
        while True:
            pos = text.find(marker, start)
            if pos < 0:
                break
            if pos == 0 or not _is_ident_char(text[pos - 1]):
                end = text.find(")", pos + mlen)
                if end > pos + mlen:
                    out.append((dtype, text[pos + mlen : end]))
            start = pos + mlen
    return out


def _iter_mil_tensor_literals(text: str) -> list[tuple[str, str, str]]:
    """Extracts `(dtype, shape_str, vals_str)` for inline `tensor<fp16|fp32|fp64, [shape]>(vals)` literals."""
    out: list[tuple[str, str, str]] = []
    start = 0
    while True:
        pos = text.find("tensor<", start)
        if pos < 0:
            return out
        if pos > 0 and _is_ident_char(text[pos - 1]):
            start = pos + 7
            continue
        close_gt = text.find(">(", pos + 7)
        if close_gt < 0:
            return out
        header = text[pos + 7 : close_gt]
        dt_part, sep, sh_part = header.partition(",")
        dtype = dt_part.strip()
        sh_s = sh_part.strip()
        if sep and dtype in ("fp16", "fp32", "fp64") and sh_s.startswith("[") and sh_s.endswith("]"):
            vals_start = close_gt + 2
            after = text[vals_start:]
            if not after.lstrip().startswith("BLOBFILE"):
                vals_end = text.find(")", vals_start)
                if vals_end > vals_start:
                    out.append((dtype, sh_s[1:-1], text[vals_start:vals_end]))
        start = close_gt + 2


def parse_mil_func_header(line: str) -> tuple[str, str] | None:
    """Parses `func <name>[(<params>)] {` (allowing `<ios18>` generics and tabs) -> `(name, params)`."""
    s = line.strip()
    if not (s.startswith("func") and len(s) > 4 and s[4].isspace() and s.endswith("{")):
        return None
    rest = s[5:].lstrip()
    j = 0
    while j < len(rest) and _is_ident_char(rest[j]):
        j += 1
    if j == 0:
        return None
    name = rest[:j]
    open_p = rest.find("(", j)
    close_p = rest.rfind(")", j, len(rest) - 1)
    if open_p < 0 or close_p < open_p:
        return None
    return (name, rest[open_p + 1 : close_p])


def parse_mil_func_return(line: str) -> str | None:
    """Parses `} -> (<outputs>);` -> `<outputs>`."""
    s = line.strip()
    if not (s.startswith("}") and s.endswith(");")):
        return None
    rest = s[1:].lstrip()
    if not rest.startswith("->"):
        return None
    rest = rest[2:].lstrip()
    if not rest.startswith("("):
        return None
    return rest[1:-2]


def _extract_mil_blob_entries(text: str) -> list[tuple[str, str, tuple[int, ...], int]]:
    """Extracts `(key, dtype, shape, offset)` for every `BLOBFILE` binding to `@model_path/weights/weight.bin`."""
    out: list[tuple[str, str, tuple[int, ...], int]] = []
    marker = "BLOBFILE("
    path_tag = '"@model_path/weights/weight.bin"'
    start = 0
    while True:
        bf_pos = text.find(marker, start)
        if bf_pos < 0:
            return out
        # Walk backwards to find `key = tensor<dtype, [shape]>(BLOBFILE(`
        if bf_pos < 2 or text[bf_pos - 1] != "(":
            start = bf_pos + len(marker)
            continue
        t_pos = text.rfind("tensor<", 0, bf_pos)
        if t_pos < 0:
            start = bf_pos + len(marker)
            continue
        header_end = bf_pos - 2
        if header_end <= t_pos or text[header_end] != ">":
            start = bf_pos + len(marker)
            continue
        header = text[t_pos + 7 : header_end]
        dt_part, sep, sh_part = header.partition(",")
        dtype = dt_part.strip()
        sh_s = sh_part.strip()
        if not (sep and _is_ident(dtype) and sh_s.startswith("[") and sh_s.endswith("]")):
            start = bf_pos + len(marker)
            continue
        shape_txt = sh_s[1:-1].strip()
        try:
            shape = tuple(int(s.strip()) for s in shape_txt.split(",") if s.strip()) if shape_txt else ()
        except ValueError:
            start = bf_pos + len(marker)
            continue
        eq_pos = text.rfind("=", 0, t_pos)
        if eq_pos < 0:
            start = bf_pos + len(marker)
            continue
        k_end = eq_pos
        while k_end > 0 and text[k_end - 1].isspace():
            k_end -= 1
        k_start = k_end
        while k_start > 0 and _is_ident_char(text[k_start - 1]):
            k_start -= 1
        key = text[k_start:k_end]
        if not key:
            start = bf_pos + len(marker)
            continue
        # Match balanced closing `)` of BLOBFILE(...) followed by `)` closing tensor<...>(...).
        depth = 1
        bf_close = -1
        in_str = False
        esc = False
        for idx in range(bf_pos + len(marker), len(text)):
            ch = text[idx]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    bf_close = idx
                    break
        if bf_close < 0 or bf_close + 1 >= len(text) or text[bf_close + 1] != ")":
            start = bf_pos + len(marker)
            continue
        body = text[bf_pos + len(marker) : bf_close]
        if path_tag not in body:
            start = bf_pos + len(marker)
            continue
        off_idx = body.find("offset")
        if off_idx < 0:
            start = bf_pos + len(marker)
            continue
        off_rest = body[off_idx + 6 :].lstrip()
        if not off_rest.startswith("="):
            start = bf_pos + len(marker)
            continue
        off_val = off_rest[1:].lstrip()
        digits = ""
        if off_val.startswith("uint64(") and off_val.endswith(")"):
            digits = off_val[len("uint64(") : -1].strip()
        elif off_val.startswith("tensor<uint64"):
            op_p = off_val.find(">(")
            if op_p > 0 and off_val.endswith(")"):
                digits = off_val[op_p + 2 : -1].strip()
        if not (digits and digits.isascii() and digits.isdigit()):
            start = bf_pos + len(marker)
            continue
        out.append((key, dtype, shape, int(digits)))
        start = bf_close + 2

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
            if has_forbidden_ane_binary_point(line):
                raise ValueError(
                    f"{mil_path}: forbidden private ANEBinaryPoint attribute (causes SIGSEGV in CoreML.framework)"
                )
            if "func" in line:
                hm = parse_mil_func_header(line)
                if hm is not None:
                    if cur_name is not None:
                        raise ValueError(f"{mil_path}: nested or unclosed MIL function {cur_name!r}")
                    cur_name, cur_params = hm
                    if cur_name in functions:
                        raise ValueError(f"{mil_path}: duplicate MIL function {cur_name!r}")
                    ops_by_name = {}
                    vars_by_name = {}
                    continue
            if "->" in line:
                rm = parse_mil_func_return(line)
                if rm is not None:
                    if cur_name is None:
                        raise ValueError(f"{mil_path}: unexpected MIL function return outside function")
                    outs = [tok.strip() for tok in rm.split(",") if tok.strip()]
                    ret_var = outs[0] if len(outs) == 1 else None
                    if not ops_by_name:
                        raise ValueError(f"{mil_path}: MIL function {cur_name!r} has no parsed operations")
                    functions[cur_name] = (cur_params, ops_by_name, vars_by_name, ret_var)
                    cur_name = None
                    cur_params = ""
                    ops_by_name = {}
                    vars_by_name = {}
                    continue
            m = _parse_mil_stmt_parts(line) if "=" in line else None
            if m is None:
                if "BLOBFILE" in line:
                    raise ValueError(f"{mil_path}: unparsed BLOBFILE statement")
                if _has_nonfinite_token(line):
                    raise ValueError(f"{mil_path}: unparsed MIL line contains non-finite literal: {line.strip()}")
                continue
            if cur_name is None:
                raise ValueError(f"{mil_path}: MIL statement outside function: {line.strip()}")
            var, op, args, attrs = m
            if "name" in attrs:
                nm = _extract_mil_name(attrs)
                op_name = nm if nm is not None else var
            else:
                op_name = var
            if op_name in ops_by_name or var in vars_by_name:
                raise ValueError(f"{mil_path}: duplicate MIL definition {op_name!r} or {var!r} in func {cur_name!r}")
            has_fp_attrs = "fp" in attrs
            if has_fp_attrs and "val" in attrs:
                for dtype, raw_val in _iter_mil_scalar_vals(attrs):
                    if dtype in ("fp16", "fp32", "fp64"):
                        _check_mil_float_value(mil_path, op_name, dtype, raw_val, "scalar")
            if has_fp_attrs or "fp" in args:
                args_and_attrs = f"{args}, {attrs}"
                for dtype, raw_val in _iter_mil_float_calls(args_and_attrs):
                    _check_mil_float_value(mil_path, op_name, dtype, raw_val, "scalar")
                if "tensor<" in args_and_attrs:
                    for dtype, shape_txt, raw_vals in _iter_mil_tensor_literals(args_and_attrs):
                        raw_vals = raw_vals.replace("[", " ").replace("]", " ")
                        if not raw_vals.strip():
                            shape_dims = [s.strip() for s in shape_txt.split(",") if s.strip()]
                            if not shape_dims or all(d != "0" for d in shape_dims):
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
    for key, dtype, shape, offset in _extract_mil_blob_entries(text):
        out[key] = (dtype, shape, offset)
    if len(out) != text.count("BLOBFILE"):
        raise ValueError("Malformed or duplicate BLOBFILE (expected @model_path/weights/weight.bin)")
    return out


def mil_arg_vars(args: str) -> dict[str, str]:
    """Extracts `param -> var_name` bindings from a MIL op argument string."""
    out: dict[str, str] = {}
    for part in args.split(","):
        k, sep, v = part.partition("=")
        if not sep:
            continue
        key, val = k.strip(), v.strip()
        if _is_ident(key) and _is_ident(val):
            out[key] = val
    return out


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
            if has_forbidden_ane_binary_point(line):
                raise ValueError(
                    f"{mil_path}: forbidden private ANEBinaryPoint attribute (causes SIGSEGV in CoreML.framework)"
                )
            if "func" in line:
                hm = parse_mil_func_header(line)
                if hm is not None:
                    if cur_name is not None:
                        raise ValueError(f"{mil_path}: nested or unclosed MIL function {cur_name!r}")
                    cur_name = hm[0]
                    if cur_name in seen_fns:
                        raise ValueError(f"{mil_path}: duplicate MIL function {cur_name!r}")
                    seen_fns.add(cur_name)
                    seen_ops.clear()
                    seen_vars.clear()
                    cur_op_count = 0
                    continue
            if "->" in line:
                rm = parse_mil_func_return(line)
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
            m = _parse_mil_stmt_parts(line) if "=" in line else None
            if m is None:
                if "BLOBFILE" in line:
                    raise ValueError(f"{mil_path}: unparsed BLOBFILE statement")
                if _has_nonfinite_token(line):
                    raise ValueError(f"{mil_path}: unparsed MIL line contains non-finite literal: {line.strip()}")
                continue
            if cur_name is None:
                raise ValueError(f"{mil_path}: MIL statement outside function: {line.strip()}")
            var, _op, args, attrs = m
            if "name" in attrs:
                nm = _extract_mil_name(attrs)
                op_name = nm if nm is not None else var
            else:
                op_name = var
            if op_name in seen_ops or var in seen_vars:
                raise ValueError(f"{mil_path}: duplicate MIL definition {op_name!r} or {var!r} in func {cur_name!r}")
            seen_ops.add(op_name)
            seen_vars.add(var)
            has_fp_attrs = "fp" in attrs
            if has_fp_attrs and "val" in attrs:
                for dtype, raw_val in _iter_mil_scalar_vals(attrs):
                    if dtype in ("fp16", "fp32", "fp64"):
                        _check_mil_float_value(mil_path, op_name, dtype, raw_val, "scalar")
            if has_fp_attrs or "fp" in args:
                for text_part in (args, attrs):
                    if "fp" not in text_part:
                        continue
                    for dtype, raw_val in _iter_mil_float_calls(text_part):
                        _check_mil_float_value(mil_path, op_name, dtype, raw_val, "scalar")
                    if "tensor<" in text_part:
                        for dtype, shape_txt, raw_vals in _iter_mil_tensor_literals(text_part):
                            raw_vals = raw_vals.replace("[", " ").replace("]", " ")
                            if not raw_vals.strip():
                                shape_dims = [s.strip() for s in shape_txt.split(",") if s.strip()]
                                if not shape_dims or all(d != "0" for d in shape_dims):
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
    "_extract_mil_blob_entries",
    "_extract_mil_name",
    "_iter_mil_scalar_vals",
    "_strip_leading_type",
    "audit_coreml_bundle_mil",
    "audit_mil_file_streaming",
    "decode_milblob_tensor",
    "has_forbidden_ane_binary_point",
    "index_milblob_v2",
    "mil_arg_vars",
    "mil_blob_args",
    "parse_mil_float",
    "parse_mil_func_header",
    "parse_mil_func_return",
    "parse_mil_functions",
    "parse_mil_program",
    "verify_milblob_binding",
]
