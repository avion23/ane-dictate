"""Pure-NumPy safetensors I/O, architecture detection, and SentencePiece vocabulary helpers."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import struct
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
from safetensors import safe_open
from safetensors.numpy import load_file, save_file

from ane_weights.types import (
    BLANK_ID,
    DURATIONS,
    FILLER_CANDIDATES,
    HOP,
    OUTPUTS,
    VOCAB,
    Arch,
)

COMPANION_FILES: tuple[str, ...] = ("config.json", "tokenizer.vocab", "tokenizer.model")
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
            if dtype == "F32":
                val = float(np.frombuffer(buf, dtype="<f4", count=1)[0])
            elif dtype == "F16":
                val = float(np.frombuffer(buf, dtype="<f2", count=1)[0])
            elif dtype == "BF16":
                u16 = np.frombuffer(buf, dtype="<u2", count=1)
                val = float((u16.astype(np.uint32) << 16).view(np.float32)[0])
            else:
                raise ValueError(f"{path}: unsupported fp8_scale dtype {dtype!r} for key {key!r}")
            if not math.isfinite(val) or val < 0:
                raise ValueError(f"{path}: negative or non-finite fp8_scale {val} for key {key!r}")
            scales[key] = val
    if not scales:
        raise ValueError(f"{path}: empty fp8_scales profile")
    return scales


def detect_arch(tensor_names: Iterable[str], requested: Arch | str = Arch.AUTO) -> Arch:
    """Detects 'parakeet' or 'whisper' from safetensors keys unless explicitly forced."""
    req = requested if isinstance(requested, Arch) else Arch(requested)
    if req != Arch.AUTO:
        return req
    names = tensor_names if isinstance(tensor_names, set) else set(tensor_names)
    if "joint.joint_net.2.weight" in names or any(
        k.startswith("encoder.layers.0.feed_forward1.") for k in names
    ):
        return Arch.PARAKEET
    if any(
        k.startswith(("model.encoder.layers.", "encoder.blocks.", "model.decoder.layers.", "decoder.blocks."))
        for k in names
    ):
        return Arch.WHISPER
    return Arch.PARAKEET


def load_safetensors_numpy(path: str | Path) -> dict[str, np.ndarray]:
    """Loads all tensors from a safetensors file as NumPy arrays without touching MLX/GPU."""
    return load_file(str(Path(path)))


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
) -> str:
    """Saves NumPy tensors to a safetensors file and returns its deterministic SHA-256 hex digest."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    contiguous = {
        k: v if v.flags["C_CONTIGUOUS"] else np.ascontiguousarray(v)
        for k, v in tensors.items()
    }
    save_file(contiguous, str(out_path), metadata=metadata)
    if metadata and len(metadata) > 1:
        _canonicalize_safetensors_header_in_place(out_path)
    os.chmod(out_path, 0o644)
    return sha256_file(out_path)


def load_vocab(model_dir: str | Path) -> list[str]:
    """Reads the 8192 SentencePiece pieces from tokenizer.vocab."""
    base = Path(model_dir)
    if base.is_file():
        base = base.parent
    vocab_path = base / "tokenizer.vocab"
    if not vocab_path.is_file():
        raise FileNotFoundError(f"Missing tokenizer.vocab in {base}")
    # Split on "\n" only, like std::getline in read_pieces (common.cpp): str.splitlines() also breaks on
    # \r, \v, \f, \x1c-\x1e, \x85, U+2028 and U+2029, any of which can be (part of) a SentencePiece piece.
    lines = vocab_path.read_bytes().decode("utf-8").split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    pieces = [line.split("\t", 1)[0] for line in lines]
    if len(pieces) != VOCAB:
        raise ValueError(f"{vocab_path}: expected {VOCAB} pieces, got {len(pieces)}")
    return pieces


def token_label(pieces: list[str], idx: int) -> str:
    """Human-readable label for output index 0..8197."""
    if 0 <= idx < len(pieces):
        return pieces[idx]
    if idx == BLANK_ID:
        return "<blank>"
    if BLANK_ID < idx < OUTPUTS:
        return f"<dur:{DURATIONS[idx - BLANK_ID - 1]}>"
    return f"<id:{idx}>"


def find_filler_tokens(pieces: list[str]) -> dict[str, int]:
    """Maps present filler / control piece strings to their token IDs."""
    index = {p: i for i, p in enumerate(pieces)}
    found: dict[str, int] = {}
    for cand in FILLER_CANDIDATES:
        if cand in index:
            found[cand] = index[cand]
    found["<blank>"] = BLANK_ID
    for idx, dur in enumerate(DURATIONS):
        found[f"<dur:{dur}>"] = BLANK_ID + 1 + idx
    return found


_SPACE_BYTES = frozenset(b" \t\n\r\f\v")
_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")


def _is_control_piece(raw: str) -> bool:
    """<unk>, <pad> and <|...|> control pieces never reach the transcript (detokenize_words in common.cpp)."""
    return raw in ("<unk>", "<pad>") or (len(raw) >= 4 and raw.startswith("<|") and raw.endswith("|>"))


def detokenize_words(pieces: list[str], tokens: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Groups SentencePiece tokens into words with end timestamps, matching src/asr/parakeet/common.cpp.

    Like the C++ decoder this works on UTF-8 bytes: control pieces are skipped, and <0xNN> byte-fallback
    pieces contribute the raw byte NN, so a character split over several byte pieces decodes correctly.
    """
    frame_samples = HOP * 8
    words: list[dict[str, Any]] = []
    cur = bytearray()
    cur_end = 0
    cur_logp = 0.0
    cur_n = 0

    def flush() -> None:
        nonlocal cur_end, cur_logp, cur_n
        if not cur:
            return
        conf = math.exp(cur_logp / cur_n) if cur_n else 1.0
        words.append(
            {
                "text": cur.decode("utf-8", errors="replace"),
                "end_sample": cur_end,
                "confidence": max(0.0, min(1.0, conf)),
            }
        )
        cur.clear()
        cur_end = 0
        cur_logp = 0.0
        cur_n = 0

    for tok in tokens:
        raw = pieces[tok["id"]]
        if _is_control_piece(raw):
            continue
        if len(raw) == 6 and raw.startswith("<0x") and raw[5] == ">" and _HEX_DIGITS.issuperset(raw[3:5]):
            cleaned = bytes([int(raw[3:5], 16)])
        else:
            piece = raw.encode("utf-8").replace(b"\xe2\x96\x81", b" ")
            kept = bytearray()
            for i, ch in enumerate(piece):
                if ch in _SPACE_BYTES and i + 1 < len(piece) and piece[i + 1] in b".!?":
                    continue
                kept.append(ch)
            cleaned = bytes(kept)
        end_sample = tok["end_frame"] * frame_samples
        logp = math.log(max(float(tok["prob"]), 1e-6))
        counted = False
        for ch in cleaned:
            if ch in _SPACE_BYTES:
                flush()
                counted = False
            else:
                cur.append(ch)
                cur_end = end_sample
                if not counted:
                    cur_logp += logp
                    cur_n += 1
                    counted = True
    flush()
    return words


def join_words(words: list[dict[str, Any]]) -> str:
    """Joins detokenized word records into a single transcript string."""
    return " ".join(w["text"] for w in words)


def link_companion_files(
    src_dir: str | Path,
    out_dir: str | Path,
    filenames: tuple[str, ...] = COMPANION_FILES,
) -> list[str]:
    """Copies tokenizer.vocab cleanly and symlinks other companion files (falling back to copy on OSError)."""
    src_base = Path(src_dir)
    if src_base.is_file():
        src_base = src_base.parent
    out_base = Path(out_dir)
    out_base.mkdir(parents=True, exist_ok=True)
    same_dir = src_base.resolve() == out_base.resolve()

    linked: list[str] = []
    for fname in filenames:
        src = src_base / fname
        if not src.exists():
            continue
        dst = out_base / fname
        if same_dir:
            linked.append(fname)
            continue
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        src_real = src.resolve()
        if fname == "tokenizer.vocab":
            shutil.copy2(src_real, dst)
        else:
            try:
                os.symlink(src_real, dst)
            except OSError:
                shutil.copy2(src_real, dst)
        linked.append(fname)
    return linked


__all__ = [
    "COMPANION_FILES",
    "DERIVED_META_KEY",
    "SOURCE_SHA_META_KEY",
    "STAGE_META_KEY",
    "STOCK_SAFETENSORS_NAME",
    "derived_safetensors_metadata",
    "detect_arch",
    "detokenize_words",
    "find_filler_tokens",
    "join_words",
    "link_companion_files",
    "load_fp8_scales_safetensors",
    "load_safetensors_numpy",
    "load_vocab",
    "read_safetensors_header",
    "read_safetensors_metadata",
    "resolve_safetensors_path",
    "resolve_stock_safetensors_path",
    "save_safetensors_numpy",
    "sha256_file",
    "token_label",
]
