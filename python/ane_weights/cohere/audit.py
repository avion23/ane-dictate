"""Bundle, MIL, `cpu_head_v2`/`v3`, manifest, and vocab auditing for Cohere Transcribe 2.0.

Extracted from `ane_weights.cohere.pipeline` so `ane_weights.cohere.cpu_head_export` can audit derived heads
without creating a runtime import cycle back into the pipeline orchestrator.
"""

from __future__ import annotations

import json
import math
import mmap
import resource
import sys
import time
from collections.abc import Iterator, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

from ane_weights.cohere.hf_bundle import (
    BUNDLE_MANIFEST_SCHEMA_VERSION,
    find_untracked_bundle_files,
    is_safe_manifest_rel_path,
    is_valid_sha256_hex,
    load_strict_json_object,
)
from ane_weights.cohere.spec import (
    COHERE_DECODER_W1A5_SITES,
    COHERE_ENCODER_MIL_LINEAR_SUFFIXES,
    COHERE_SPECIAL_EMBED_OVERRIDE_TOKENS,
    PW2_DOWN_GAUGE,
    SWIGLU_DOWN_GAUGE,
    CohereConfig,
    DecoderQ4Policy,
    PrecisionTier,
    ane_rmsnorm_exponent_gauge,
    cohere_ane_residual_scale,
    cohere_ane_rmsnorm_static_scale,
    cohere_uses_rmsnorm_peak_guard,
    cpu_head_schema_for_policy,
    decoder_q4_policy_for_schema,
    expected_cpu_head_keys_for_policy,
    plan_runtime_ane_stages,
    remap_fp8_scales,
    resolve_encoder_op_fp8_scales,
    validate_bundle_jetsam_budget,
    validate_encoder_op_precision_tiers,
    validate_matrix8_control_token_vitality,
)
from ane_weights.mil_audit import (
    _extract_mil_name,
    _iter_mil_scalar_vals,
    _strip_leading_type,
    decode_milblob_tensor,
    index_milblob_v2,
    mil_arg_vars,
    mil_blob_args,
    parse_mil_float,
    parse_mil_func_header,
    parse_mil_func_return,
    parse_mil_functions,
    verify_milblob_binding,
)
from ane_weights.safetensors_io import (
    DERIVED_META_KEY,
    SOURCE_SHA_META_KEY,
    STAGE_META_KEY,
    decode_safetensors_f32_bytes,
    load_fp8_scales_safetensors,
    read_safetensors_header,
    sha256_file,
)


def _parse_mil_params(params_str: str) -> dict[str, tuple[str, tuple[int, ...]]]:
    params: dict[str, tuple[str, tuple[int, ...]]] = {}
    start = 0
    while True:
        pos = params_str.find("tensor<", start)
        if pos < 0:
            return params
        close_gt = params_str.find(">", pos + 7)
        if close_gt < 0:
            return params
        inner = params_str[pos + 7 : close_gt]
        dt_part, sep, sh_part = inner.partition(",")
        dtype = dt_part.strip()
        sh_s = sh_part.strip()
        if sep and sh_s.startswith("[") and sh_s.endswith("]"):
            shape_txt = sh_s[1:-1].strip()
            shape = tuple(int(s.strip()) for s in shape_txt.split(",") if s.strip()) if shape_txt else ()
            rest = params_str[close_gt + 1 :].lstrip()
            j = 0
            while j < len(rest) and ((rest[j].isascii() and rest[j].isalnum()) or rest[j] == "_"):
                j += 1
            if j > 0:
                params[rest[:j]] = (dtype, shape)
        start = close_gt + 1


def _parse_multi_out_stmt(line: str) -> tuple[list[str], str, str, str] | None:
    stripped = line.strip()
    if not stripped.endswith("];"):
        return None
    eq_idx = stripped.find("=")
    if eq_idx < 0:
        return None
    lhs = stripped[:eq_idx].strip()
    if lhs.startswith("(") and lhs.endswith(")"):
        lhs = lhs[1:-1].strip()
    if "," not in lhs:
        return None
    # Split LHS by top-level commas (outside `tensor<...>`).
    items: list[str] = []
    depth = 0
    seg_start = 0
    for idx, ch in enumerate(lhs):
        if ch == "<":
            depth += 1
        elif ch == ">":
            depth -= 1
        elif ch == "," and depth == 0:
            items.append(lhs[seg_start:idx].strip())
            seg_start = idx + 1
    items.append(lhs[seg_start:].strip())
    if len(items) < 2:
        return None
    out_vars: list[str] = []
    for item in items:
        var = _strip_leading_type(item)
        if not var or not all((c.isascii() and c.isalnum()) or c == "_" for c in var):
            return None
        out_vars.append(var)
    rhs = stripped[eq_idx + 1 :].lstrip()
    paren_idx = rhs.find("(")
    if paren_idx <= 0:
        return None
    op = rhs[:paren_idx].strip()
    if not op or not all((c.isascii() and c.isalnum()) or c == "_" for c in op):
        return None
    close_paren = rhs.rfind(")[")
    if close_paren < paren_idx:
        return None
    return (out_vars, op, rhs[paren_idx + 1 : close_paren], rhs[close_paren + 2 : -2])


def augment_multi_output_mil_statements(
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
            if "func" in line and (hm := parse_mil_func_header(line)) is not None:
                cur_name = hm[0]
                continue
            if "->" in line and parse_mil_func_return(line) is not None:
                cur_name = None
                continue
            if cur_name is None or "=" not in line or "," not in line:
                continue
            mm = _parse_multi_out_stmt(line)
            if mm is None:
                continue
            out_vars, op, args, attrs = mm
            nm = _extract_mil_name(attrs) if "name" in attrs else None
            op_name = nm if nm is not None else out_vars[0]
            _, ops_by_name, vars_by_name, _ = functions[cur_name]
            if op_name in ops_by_name or any(v in vars_by_name for v in out_vars):
                raise ValueError(f"{mil_path}: duplicate multi-output MIL definition {op_name!r} in func {cur_name!r}")
            ops_by_name[op_name] = (op, out_vars[0], args, attrs)
            for v in out_vars:
                vars_by_name[v] = (op, op_name, args, attrs)


def _parse_uint_token(s: str) -> int | None:
    return int(s) if (s and s.isascii() and s.isdigit()) else None


def _parse_stage_dir_name(name: str) -> tuple[str, int | None, int | None] | None:
    if name == "encoder.mlmodelc":
        return ("mf_single", None, None)
    if not name.endswith(".mlmodelc"):
        return None
    stem = name[: -len(".mlmodelc")]
    if stem.startswith("encoder_t"):
        cap = _parse_uint_token(stem[len("encoder_t") :])
        return ("single", None, cap) if cap is not None else None
    if stem.startswith("encoder_s"):
        body = stem[len("encoder_s") :]
        if "_t" in body:
            s_str, _, t_str = body.partition("_t")
            s_idx, cap = _parse_uint_token(s_str), _parse_uint_token(t_str)
            return ("multi", s_idx, cap) if (s_idx is not None and cap is not None) else None
        s_idx = _parse_uint_token(body)
        return ("mf_multi", s_idx, None) if s_idx is not None else None
    return None


def _parse_byte_piece(piece: str) -> int | None:
    if len(piece) == 6 and piece.startswith("<0x") and piece.endswith(">"):
        hx = piece[3:5]
        if all(ch in "0123456789ABCDEFabcdef" for ch in hx):
            return int(hx, 16)
    return None


_COHERE_MIL_RMSNORM_SITES: tuple[str, ...] = ("n1", "na", "nc", "n2")
_STANDALONE_MAX_WER_PCT: float = 25.0


def current_rss_high_water_bytes(*, who: int = resource.RUSAGE_SELF) -> int:
    """Process RSS high-water mark (`ru_maxrss`) in bytes (macOS reports bytes; Linux reports KiB)."""
    raw = int(resource.getrusage(who).ru_maxrss)
    return raw if sys.platform == "darwin" else raw * 1024


class RssStageTracker:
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


class StreamingSafetensorsF32(Mapping[str, np.ndarray]):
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

    def __enter__(self) -> StreamingSafetensorsF32:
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
            raise RuntimeError("StreamingSafetensorsF32 must be entered as a context manager before reading tensors")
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


def config_from_cohere_vocab(vocab: Mapping[str, Any]) -> CohereConfig:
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


def audit_cohere_cpu_head_v2(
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
        if dec_policy is DecoderQ4Policy.HYBRID_W1A5 and site in COHERE_DECODER_W1A5_SITES:
            decoder_shapes[f"{site}.w1"] = ((rows + 31) // 32, (cols // 64) * 256)
            decoder_shapes[f"{site}.s1"] = (rows, cols // 64)
            decoder_shapes[f"{site}.b1"] = (rows, cols // 64)
            decoder_shapes[f"{site}.g1"] = (cols,)
            # Boundary layers (dec.0, dec.N-1 when N>=3) remain Q4_b64 under HYBRID_W1A5.
            decoder_shapes[f"{site}.q4"] = (rows, cols // 2)
            decoder_shapes[f"{site}.s4"] = (rows, cols // 64)
            continue
        use_q4_site = (
            dec_policy is DecoderQ4Policy.ALL
            or dec_policy is DecoderQ4Policy.HYBRID_W1A5
            or (dec_policy is DecoderQ4Policy.KEEP_FFN_DOWN_I8 and site != "ffn.down")
        )
        if use_q4_site:
            decoder_shapes[f"{site}.q4"] = (rows, cols // 2)
            decoder_shapes[f"{site}.s4"] = (rows, cols // 64)
        else:
            decoder_shapes[f"{site}.q"] = (rows, cols)
    matrix8_bases: set[str] = set()
    matrix4_bases: set[str] = set()
    matrix1_bases: set[str] = set()
    for key in sorted(actual_keys):
        info = header[key]
        dtype = str(info["dtype"])
        shape = tuple(int(d) for d in info["shape"])
        expected_shape = decoder_shapes.get(key.split(".", 2)[-1]) if key.startswith("dec.") else None
        if expected_shape is not None and shape != expected_shape:
            raise ValueError(f"{head_path}: {key} shape {shape} != expected {expected_shape}")
        if key.endswith(".w1"):
            if dtype != "U8" or len(shape) != 2 or shape[1] % 256 != 0:
                raise ValueError(
                    f"{head_path}: Matrix1 {key} must be 2D U8 with packed (C/64)*256, got {dtype} {shape}"
                )
            matrix1_bases.add(key[:-3])
        elif key.endswith((".s1", ".b1")):
            if dtype != "F16" or len(shape) != 2:
                raise ValueError(f"{head_path}: Matrix1 {key} must be 2D F16, got {dtype} {shape}")
        elif key.endswith(".g1"):
            if dtype != "F16" or len(shape) != 1 or shape[0] % 64 != 0:
                raise ValueError(f"{head_path}: Matrix1 {key} must be 1D F16 C%64==0, got {dtype} {shape}")
        elif key.endswith(".q4"):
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
    for base in sorted(matrix1_bases):
        w1_shape = tuple(int(d) for d in header[base + ".w1"]["shape"])
        s1_shape = tuple(int(d) for d in header[base + ".s1"]["shape"])
        b1_shape = tuple(int(d) for d in header[base + ".b1"]["shape"])
        g1_shape = tuple(int(d) for d in header[base + ".g1"]["shape"])
        if (
            b1_shape != s1_shape
            or g1_shape != (s1_shape[1] * 64,)
            or w1_shape != ((s1_shape[0] + 31) // 32, s1_shape[1] * 256)
        ):
            raise ValueError(f"{head_path}: Matrix1 shape mismatch on {base}")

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
                nonzero = True if (key.endswith(".b") or key.endswith(".scale")) else bool(np.any(arr != 0.0))
                del arr
                if not ok:
                    raise ValueError(f"{head_path}: non-finite F32 values in {key}")
                if not nonzero:
                    raise ValueError(f"{head_path}: dead all-zero F32 weight/norm tensor {key}")
            elif dtype == "F16":
                arr = np.frombuffer(mm, dtype="<f2", count=(e - s) // 2, offset=data_offset + s)
                ok = bool(np.all(np.isfinite(arr)))
                nonzero = (
                    True
                    if key.endswith((".b", ".s4", ".s1", ".b1"))
                    else bool(np.any(arr != 0.0))
                )
                del arr
                if not ok:
                    raise ValueError(f"{head_path}: non-finite F16 values in {key}")
                if not nonzero:
                    raise ValueError(f"{head_path}: dead all-zero F16 weight tensor {key}")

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
                elif not bool(np.any(ms > 0.0)) or not bool(np.any(mq != 0)):
                    err_msg = f"{head_path}: dead all-zero Matrix8 projection {base}"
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
                elif not bool(np.any(ms4 > 0.0)) or bool(np.all(mq4 == np.uint8(0x88))):
                    err_msg4 = f"{head_path}: dead all-zero Matrix4 projection {base}"
                else:
                    zero_blks = ms4 == 0.0
                    if np.any(zero_blks) and np.any(mq4[zero_blks] != np.uint8(0x88)):
                        err_msg4 = f"{head_path}: Matrix4 {base}.q4 has non-zero codes in zero-scale block(s)"
                del mq4, ms4
                if err_msg4 is not None:
                    raise ValueError(err_msg4)

            for base in sorted(matrix1_bases):
                w1_info = header[base + ".w1"]
                s1_info = header[base + ".s1"]
                g1_info = header[base + ".g1"]
                ws, we = int(w1_info["data_offsets"][0]), int(w1_info["data_offsets"][1])
                ss, se = int(s1_info["data_offsets"][0]), int(s1_info["data_offsets"][1])
                gs, ge = int(g1_info["data_offsets"][0]), int(g1_info["data_offsets"][1])
                mw1 = np.frombuffer(mm, dtype=np.uint8, count=(we - ws), offset=data_offset + ws)
                ms1 = np.frombuffer(mm, dtype="<f2", count=(se - ss) // 2, offset=data_offset + ss)
                mg1 = np.frombuffer(mm, dtype="<f2", count=(ge - gs) // 2, offset=data_offset + gs)
                err_msg1: str | None = None
                if np.any(ms1 < 0.0) or np.any(mg1 < 0.0):
                    err_msg1 = f"{head_path}: Matrix1 {base} contains negative .s1/.g1 scale"
                elif not bool(np.any(ms1 > 0.0)) or not bool(np.any(mg1 > 0.0)):
                    err_msg1 = f"{head_path}: dead all-zero Matrix1 projection {base}"
                elif mw1.size >= 32 and (bool(np.all(mw1 == 0)) or bool(np.all(mw1 == 0xFF))):
                    err_msg1 = f"{head_path}: collapsed constant-sign Matrix1 projection {base}"
                del mw1, ms1, mg1
                if err_msg1 is not None:
                    raise ValueError(err_msg1)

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
        "matrix1_count": len(matrix1_bases),
        "special_override_count": special_override_count,
        "max_special_override_q_err": round(max_override_err, 6),
        "vitality": vitality,
    }
    for prov_key in (DERIVED_META_KEY, SOURCE_SHA_META_KEY, STAGE_META_KEY):
        if prov_key in meta:
            cpu_head_audit[prov_key] = str(meta[prov_key])
    return cpu_head_audit


def audit_cohere_mlmodelc_stage(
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
        augment_multi_output_mil_statements(mil_path, functions)
        cached_records = None
        cached_size_bytes = None
    if function_name not in functions:
        raise ValueError(f"{stage_label}: missing `func {function_name}(...)` signature in model.mil")
    params_str, ops_by_name, vars_by_name, ret_var = functions[function_name]
    params = _parse_mil_params(params_str)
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
    expect_peak_guard = cohere_uses_rmsnorm_peak_guard(cfg)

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
            scalars = _iter_mil_scalar_vals(c_attrs)
            if scalars:
                val = parse_mil_float(scalars[0][1])
                if not math.isfinite(val):
                    raise ValueError(f"{mlmodelc_dir.name}: {what} has non-finite scalar {scalars[0][1]!r}")
                return val
            c_blobs = mil_blob_args(c_attrs)
            if "val" in c_blobs:
                _, c_shape, c_off = check_blob(c_blobs, "val", what, ("fp16", "fp32"))
                arr = decode_milblob_tensor(mm, records, c_off, c_shape).reshape(-1)
                if arr.size != 1 or not math.isfinite(float(arr[0])):
                    raise ValueError(f"{mlmodelc_dir.name}: {what} scalar BLOBFILE is not single finite value")
                return float(arr[0])
            raise ValueError(f"{mlmodelc_dir.name}: {what} has unparseable scalar const")

        uses_static_rmsnorm = any(
            nm.endswith("_scaled") and op_info[0] == "mul"
            for nm, op_info in ops_by_name.items()
            if (nm.startswith("l") and "_" in nm) or nm == "enc_final_norm_scaled"
        )

        def check_rmsnorm(prefix: str) -> None:
            nonlocal peak_guarded_rms_norms, total_rms_norms
            total_rms_norms += 1
            x2_name = f"{prefix}_x2"
            eps_name = f"{prefix}_eps"
            rsqrt_name = f"{prefix}_rsqrt"
            out_name = f"{prefix}_out"
            for req in (x2_name, out_name):
                if req not in ops_by_name:
                    raise ValueError(f"{mlmodelc_dir.name}: missing RMSNorm op {req}")
            if eps_name not in ops_by_name and rsqrt_name not in ops_by_name:
                raise ValueError(f"{mlmodelc_dir.name}: missing RMSNorm op {eps_name} or {rsqrt_name}")
            scaled_name = f"{prefix}_scaled"
            guard_name = f"{prefix}_guard"
            has_dyn_guard = (
                guard_name in ops_by_name
                and ops_by_name[guard_name][0] == "maximum"
                and scaled_name in ops_by_name
                and ops_by_name[scaled_name][0] == "real_div"
            )
            has_static_scale = False
            if scaled_name in ops_by_name and ops_by_name[scaled_name][0] == "mul":
                sc_args = mil_arg_vars(ops_by_name[scaled_name][2])
                sc_val = check_scalar_const(sc_args.get("y"), f"{scaled_name} static scale")
                if math.isfinite(sc_val) and 0.0 < sc_val <= (1.0 / 128.0):
                    has_static_scale = True
            layer_idx_for_norm = cfg.enc_layers
            if prefix.startswith("l") and "_" in prefix:
                try:
                    layer_idx_for_norm = int(prefix[1 : prefix.index("_")])
                except ValueError:
                    layer_idx_for_norm = cfg.enc_layers
            needs_guard = expect_peak_guard and (
                not uses_static_rmsnorm or cohere_ane_rmsnorm_static_scale(cfg, layer_idx_for_norm) is not None
            )
            if has_dyn_guard or has_static_scale:
                x2_args = mil_arg_vars(ops_by_name[x2_name][2])
                if x2_args.get("x") != ops_by_name[scaled_name][1]:
                    raise ValueError(f"{mlmodelc_dir.name}: {x2_name} does not consume {scaled_name}")
                peak_guarded_rms_norms += 1
            elif needs_guard:
                raise ValueError(
                    f"{mlmodelc_dir.name}: {cfg.enc_layers}L RMSNorm {prefix} "
                    f"missing peak-guard ({guard_name}/{scaled_name})"
                )

            if eps_name in ops_by_name:
                eps_args = mil_arg_vars(ops_by_name[eps_name][2])
                eps_val = check_scalar_const(eps_args.get("y"), f"{eps_name} epsilon")
            else:
                if ops_by_name[rsqrt_name][0] != "rsqrt":
                    got_op = ops_by_name[rsqrt_name][0]
                    raise ValueError(f"{mlmodelc_dir.name}: {rsqrt_name} op={got_op}, expected rsqrt")
                rsqrt_args = mil_arg_vars(ops_by_name[rsqrt_name][2])
                eps_val = check_scalar_const(rsqrt_args.get("epsilon"), f"{rsqrt_name} epsilon")
            if not math.isfinite(eps_val) or abs(eps_val - expected_eps) > 1e-7:
                eps_label = eps_name if eps_name in ops_by_name else rsqrt_name
                raise ValueError(
                    f"{mlmodelc_dir.name}: {eps_label} epsilon={eps_val:g}, expected {expected_eps:g}"
                )

            out_args = mil_arg_vars(ops_by_name[out_name][2])
            gamma_var = out_args.get("y")
            if gamma_var not in vars_by_name or vars_by_name[gamma_var][0] != "const":
                raise ValueError(f"{mlmodelc_dir.name}: {out_name} missing const gamma weight")
            _, g_shape, g_off = check_blob(
                mil_blob_args(vars_by_name[gamma_var][3]), "val", f"{prefix}.gamma", ("fp16",)
            )
            if g_shape != (1, cfg.enc_hidden, 1, 1):
                raise ValueError(f"{mlmodelc_dir.name}: {prefix}.gamma shape {g_shape} != (1, {cfg.enc_hidden}, 1, 1)")
            g_arr = decode_milblob_tensor(mm, records, g_off, g_shape)
            if not bool(np.any(g_arr != 0.0)):
                raise ValueError(f"{mlmodelc_dir.name}: dead all-zero RMSNorm gamma {prefix}.gamma")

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
                    _, fp16_shape, fp16_off = check_blob(
                        mil_blob_args(prod_attrs), "val", f"{op_name}.weight", ("fp16",)
                    )
                    fp16_w = decode_milblob_tensor(mm, records, fp16_off, fp16_shape)
                    if not bool(np.any(fp16_w != 0.0)):
                        raise ValueError(f"{mlmodelc_dir.name}: dead all-zero FP16 linear weight {op_name}")
                    tier = PrecisionTier.FP16
                elif prod_op == "constexpr_blockwise_shift_scale":
                    blobs = mil_blob_args(prod_args + ", " + prod_attrs)
                    d_dtype, d_shape, d_off = check_blob(blobs, "data", f"{op_name}.weight", ("int8", "int4"))
                    _, s_shape, s_off = check_blob(blobs, "scale", f"{op_name}.weight", ("fp16",))
                    if "offset" in blobs:
                        raise ValueError(
                            f"{mlmodelc_dir.name}: {op_name} uses asymmetric offset {d_dtype} (must be symmetric)"
                        )
                    if not d_shape or s_shape[0] != d_shape[0] or math.prod(s_shape[1:]) != 1:
                        raise ValueError(
                            f"{mlmodelc_dir.name}: {op_name} {d_dtype} scale shape {s_shape} "
                            f"incompatible with data {d_shape}"
                        )
                    q_scales = decode_milblob_tensor(mm, records, s_off, s_shape).reshape(-1)
                    if not np.all(np.isfinite(q_scales)) or np.any(q_scales < 0.0):
                        raise ValueError(f"{mlmodelc_dir.name}: {op_name} has negative or non-finite {d_dtype} scale")
                    if not bool(np.any(q_scales > 0.0)):
                        raise ValueError(f"{mlmodelc_dir.name}: dead all-zero {d_dtype} scale vector on {op_name}")
                    q_data = decode_milblob_tensor(mm, records, d_off, d_shape).reshape(d_shape[0], -1)
                    if not bool(np.any(q_data != 0)):
                        raise ValueError(f"{mlmodelc_dir.name}: dead all-zero {d_dtype} weights on {op_name}")
                    if np.any(q_scales == 0.0) and np.any(q_data[q_scales == 0.0] != 0):
                        raise ValueError(
                            f"{mlmodelc_dir.name}: {op_name} has non-zero {d_dtype} codes under zero scale"
                        )
                    tier = PrecisionTier.W4_LINEAR if d_dtype == "int4" else PrecisionTier.Q8_CHANNEL
                elif prod_op == "constexpr_lut_to_dense":
                    blobs = mil_blob_args(prod_args + ", " + prod_attrs)
                    _, lut_shape, lut_off = check_blob(blobs, "lut", f"{op_name}.weight", ("fp16",))
                    lut_arr = decode_milblob_tensor(mm, records, lut_off, lut_shape)
                    if not bool(np.any(lut_arr != 0.0)):
                        raise ValueError(f"{mlmodelc_dir.name}: dead all-zero LUT centroids on {op_name}")
                    lut_k = int(lut_shape[-2]) if len(lut_shape) >= 2 and lut_shape[-1] == 1 else int(lut_shape[-1])
                    if lut_k == 2:
                        check_blob(blobs, "indices", f"{op_name}.weight", ("uint1", "int1"))
                        tier = PrecisionTier.W1_LUT
                    elif lut_k == 4:
                        check_blob(blobs, "indices", f"{op_name}.weight", ("uint2", "int2"))
                        tier = PrecisionTier.W2_LUT
                    elif lut_k == 8:
                        check_blob(blobs, "indices", f"{op_name}.weight", ("uint3", "int3"))
                        tier = PrecisionTier.W3_LUT
                    else:
                        check_blob(blobs, "indices", f"{op_name}.weight", ("uint4", "int4"))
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


def discover_cohere_bundle_stages(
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
        parsed_dir = _parse_stage_dir_name(entry.name)
        if parsed_dir is None:
            continue
        kind, s_parsed, cap_parsed = parsed_dir
        if kind == "single":
            if n_stages != 1:
                raise ValueError(
                    f"{bundle_dir}: found single-stage {entry.name} but config requires {n_stages} stages"
                )
            has_single_fn = True
            if cap_parsed is None:
                raise ValueError(f"{bundle_dir}: invalid single-stage name {entry.name}")
            found.setdefault(cap_parsed, {})[0] = (entry, "main")
        elif kind == "multi":
            if n_stages == 1:
                raise ValueError(
                    f"{bundle_dir}: found multi-stage {entry.name} but config requires 1 stage"
                )
            has_single_fn = True
            if s_parsed is None or cap_parsed is None:
                raise ValueError(f"{bundle_dir}: invalid multi-stage name {entry.name}")
            found.setdefault(cap_parsed, {})[s_parsed] = (entry, "main")
        elif kind in ("mf_single", "mf_multi"):
            if kind == "mf_single" and n_stages != 1:
                raise ValueError(
                    f"{bundle_dir}: found single-stage {entry.name} but config requires {n_stages} stages"
                )
            if kind == "mf_multi" and n_stages == 1:
                raise ValueError(
                    f"{bundle_dir}: found multi-stage {entry.name} but config requires 1 stage"
                )
            has_multi_fn = True
            s_idx = 0 if kind == "mf_single" else int(s_parsed or 0)
            mil_path = entry / "model.mil"
            if not mil_path.is_file():
                raise FileNotFoundError(f"Missing {mil_path}")
            fn_names = sorted(parse_mil_functions(mil_path))
            bucket_fns = [
                (int(fn[1:]), fn)
                for fn in fn_names
                if fn.startswith("t") and fn[1:].isascii() and fn[1:].isdigit()
            ]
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


def audit_bundle_manifest(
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


def validate_cohere_vocab(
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
            bval = _parse_byte_piece(piece)
            if bval is None:
                raise ValueError(f"{vocab_path}: malformed <0xHH> byte piece {piece!r} at id {tid}")
            if tid in special_id_set:
                raise ValueError(f"{vocab_path}: byte piece {piece!r} (id {tid}) must not be in special_ids")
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
    rss = RssStageTracker(tag="cohere-pipeline:verify", t_start=t_start)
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
    cfg = config_from_cohere_vocab(vocab)
    pieces, control_ids = validate_cohere_vocab(vocab, cfg, vocab_path)

    # 1. cpu_head_v2 allowlist, dtypes, shapes, finiteness, and control-token vitality.
    cpu_head_report = audit_cohere_cpu_head_v2(bundle_path / "cpu_head.safetensors", cfg, control_ids, pieces)
    rss.mark("cpu_head_v2_verified")

    # 2. Discover encoder stages per bucket and audit every model.mil + weights/weight.bin.
    stage_ranges = plan_runtime_ane_stages(cfg)
    stages_by_bucket = discover_cohere_bundle_stages(bundle_path, stage_ranges)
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
            s_rep = audit_cohere_mlmodelc_stage(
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
        "q4"
        if any(
            t in (PrecisionTier.W4_LUT, PrecisionTier.W4_LINEAR, PrecisionTier.W3_LUT)
            for t in primary_op_tiers.values()
        )
        else "q8"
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
        skipped_raw = vocab.get("skipped_encoder_layers")
        if isinstance(skipped_raw, list) and skipped_raw:
            skip_set = {int(i) for i in skipped_raw}
            orig_n = cfg.enc_layers + len(skip_set)
            kept_layers = [li for li in range(orig_n) if li not in skip_set]
            if len(kept_layers) != cfg.enc_layers:
                raise ValueError(
                    f"{bundle_path}: skipped_encoder_layers={sorted(skip_set)} incompatible with "
                    f"enc_layers={cfg.enc_layers}"
                )
            raw_fp8 = remap_fp8_scales(raw_fp8, kept_layers)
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
    manifest_report = audit_bundle_manifest(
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
