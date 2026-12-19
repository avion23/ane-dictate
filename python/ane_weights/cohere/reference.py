"""Pure-NumPy full-precision reference forward and exact analytical VJP for Cohere Transcribe 2.0.

Implements:
  - `CohereTokenizer`: dynamic vocab/prompt/detokenizer + optional alignment CTC tokenizer (zero magic token IDs).
  - `WeightOverlay`: immutable per-head output-projection scaling + additive tensor deltas.
  - `CohereReferenceModel`: lazy-safetensors or synthetic reference encoder (unscaled stock gauge + optional aux CTC
    and dilated word-boundary heads), full-trace causal GQA/MHA SwiGLU decoder, greedy decode, and exact batched
    analytical VJP through every decoder layer (SwiGLU FFN, QK-RMSNorm Cross-Attention, Causal GQA + QK-RMSNorm +
    1D RoPE Self-Attention, and Pre-Norm RMSNorm).
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ane_weights.cohere.model import apply_rope_1d, fold_depthwise_bn, rmsnorm, swiglu
from ane_weights.cohere.spec import CohereConfig, PromptSpec, TranscriptMode
from ane_weights.interp.protocol import ActivationPatch, DecoderSpec, SubblockCotangents
from ane_weights.safetensors_io import (
    LazySafetensorsF32,
    open_lazy_safetensors_f32,
    resolve_stock_safetensors_path,
    sha256_file,
)

_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")
_MEL_N_FFT = 512
_MEL_HOP = 160
_MEL_PAD = 256
_MEL_PREEMPH = 0.97
_MEL_LOG_GUARD = 2.0**-24
_MEL_NORM_EPS = 1e-5
_DECODER_PREFIX = "transf_decoder._decoder."
_ENC_LAYER_PREFIX = "encoder.layers."
_DEC_LAYER_PREFIX = f"{_DECODER_PREFIX}layers."


def _is_control_token_str(piece: str) -> bool:
    return piece in ("<unk>", "<pad>", "<bos>", "<eos>") or (
        len(piece) >= 4 and piece.startswith("<|") and piece.endswith("|>")
    )


def _silu_f64(x: np.ndarray) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    return x64 / (1.0 + np.exp(-np.clip(x64, -60.0, 60.0)))


def _sigmoid_f64(x: np.ndarray) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-np.clip(x64, -60.0, 60.0)))


def _softmax_last_f64(scores: np.ndarray) -> np.ndarray:
    s64 = np.asarray(scores, dtype=np.float64)
    row_max = np.max(s64, axis=-1, keepdims=True)
    shifted = s64 - np.where(np.isfinite(row_max), row_max, 0.0)
    exp_s = np.exp(shifted)
    denom = np.sum(exp_s, axis=-1, keepdims=True)
    return exp_s / denom


def _rmsnorm_with_inv(
    x: np.ndarray,
    weight: np.ndarray,
    eps: float,
    *,
    out_dtype: np.dtype,
) -> tuple[np.ndarray, np.ndarray]:
    x64 = np.asarray(x, dtype=np.float64)
    w64 = np.asarray(weight, dtype=np.float64)
    ms = np.mean(x64 * x64, axis=-1, keepdims=True)
    inv_rms = 1.0 / np.sqrt(ms + float(eps))
    if out_dtype == np.float32:
        normed = rmsnorm(x, weight, eps)
    else:
        normed = (x64 * inv_rms * w64).astype(out_dtype)
    return normed, inv_rms.astype(out_dtype)


def _apply_rope_1d_typed(
    x: np.ndarray,
    *,
    theta: float = 10000.0,
    offset: int = 0,
    out_dtype: np.dtype,
) -> np.ndarray:
    if out_dtype == np.float32:
        return apply_rope_1d(x, theta=theta, offset=offset)
    arr = np.asarray(x, dtype=np.float64)
    t_len, head_dim = arr.shape[-2], arr.shape[-1]
    if head_dim % 2 != 0:
        raise ValueError(f"RoPE head_dim must be even, got {head_dim}")
    half = head_dim // 2
    inv_freq = theta ** (-np.arange(0, head_dim, 2, dtype=np.float64) / float(head_dim))
    positions = np.arange(offset, offset + t_len, dtype=np.float64)
    angles = positions[:, None] * inv_freq[None, :]
    cos = np.cos(angles)
    sin = np.sin(angles)
    x1 = arr[..., :half]
    x2 = arr[..., half:]
    return np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1).astype(out_dtype)


def rmsnorm_vjp(x: np.ndarray, weight: np.ndarray, grad_out: np.ndarray, eps: float) -> np.ndarray:
    """Exact FP64 analytical vector-Jacobian product of RMSNorm over the last axis.

    Supports arbitrary leading batch dimensions on `grad_out` (broadcasting `x` and `weight` from trailing dims).
    """
    x64 = np.asarray(x, dtype=np.float64)
    w64 = np.asarray(weight, dtype=np.float64)
    g64 = np.asarray(grad_out, dtype=np.float64)
    if x64.ndim < 1 or g64.ndim < 1:
        raise ValueError(f"rmsnorm_vjp requires >=1D inputs, got x={x64.shape}, grad_out={g64.shape}")
    if x64.shape[-1] != w64.shape[-1] or g64.shape[-1] != x64.shape[-1]:
        raise ValueError(
            f"rmsnorm_vjp trailing dim mismatch: x={x64.shape}, weight={w64.shape}, grad_out={g64.shape}"
        )
    ms = np.mean(x64 * x64, axis=-1, keepdims=True)
    inv_rms = 1.0 / np.sqrt(ms + float(eps))
    u = g64 * w64
    mean_ux = np.mean(u * x64, axis=-1, keepdims=True)
    return inv_rms * (u - x64 * (inv_rms * inv_rms) * mean_ux)


def apply_rope_1d_vjp(grad_out: np.ndarray, *, theta: float = 10000.0, offset: int = 0) -> np.ndarray:
    """Exact FP64 analytical VJP of planar half-split 1D RoPE (inverse rotation by `-angle`)."""
    g64 = np.asarray(grad_out, dtype=np.float64)
    if g64.ndim < 2:
        raise ValueError(f"apply_rope_1d_vjp requires >=2D [..., T, D], got {g64.shape}")
    t_len, head_dim = g64.shape[-2], g64.shape[-1]
    if head_dim % 2 != 0:
        raise ValueError(f"RoPE head_dim must be even, got {head_dim}")
    half = head_dim // 2
    inv_freq = theta ** (-np.arange(0, head_dim, 2, dtype=np.float64) / float(head_dim))
    positions = np.arange(offset, offset + t_len, dtype=np.float64)
    angles = positions[:, None] * inv_freq[None, :]
    cos = np.cos(angles)
    sin = np.sin(angles)
    g1 = g64[..., :half]
    g2 = g64[..., half:]
    return np.concatenate([g1 * cos + g2 * sin, g2 * cos - g1 * sin], axis=-1)


def _cohere_mel_spectrogram(samples: np.ndarray, filterbank: np.ndarray, window: np.ndarray) -> np.ndarray:
    """Computes Cohere Bessel-standardized log-mel `[T_mel, mel_bins]` matching `cohere_cpu.cpp`."""
    s = np.asarray(samples, dtype=np.float32)
    if s.ndim != 1 or s.size < 2 * _MEL_HOP or not np.all(np.isfinite(s)):
        raise ValueError(f"Expected finite 1D audio with >= {2 * _MEL_HOP} samples, got shape {s.shape}")
    fb = np.asarray(filterbank, dtype=np.float32)
    win = np.asarray(window, dtype=np.float32).reshape(-1)
    if win.size > _MEL_N_FFT:
        raise ValueError(f"Window length {win.size} exceeds n_fft={_MEL_N_FFT}")
    hann512 = np.zeros((_MEL_N_FFT,), dtype=np.float32)
    pad_left = (_MEL_N_FFT - win.size) // 2
    hann512[pad_left : pad_left + win.size] = win

    frames = s.size // _MEL_HOP
    total_padded = max(s.size + 2 * _MEL_PAD, (frames - 1) * _MEL_HOP + _MEL_N_FFT)
    padded = np.zeros((total_padded,), dtype=np.float32)
    padded[_MEL_PAD] = s[0]
    padded[_MEL_PAD + 1 : _MEL_PAD + s.size] = s[1:] - np.float32(_MEL_PREEMPH) * s[:-1]

    idx = np.arange(frames, dtype=np.int64)[:, None] * _MEL_HOP + np.arange(_MEL_N_FFT, dtype=np.int64)[None, :]
    framed = padded[idx] * hann512[None, :]
    spec = np.fft.rfft(framed, n=_MEL_N_FFT, axis=-1)
    power = (spec.real**2 + spec.imag**2).astype(np.float32)
    logmel = np.log(power @ fb.T + np.float32(_MEL_LOG_GUARD))

    lm64 = logmel.astype(np.float64)
    mean = np.mean(lm64, axis=0, keepdims=True)
    sq = np.sum((lm64 - mean) ** 2, axis=0, keepdims=True)
    inv_std = 1.0 / (np.sqrt(sq / float(max(1, frames - 1))) + _MEL_NORM_EPS)
    norm_mel = ((lm64 - mean) * inv_std).astype(np.float32)
    if not np.all(np.isfinite(norm_mel)):
        raise ValueError("cohere mel spectrogram produced non-finite values")
    return norm_mel


def _conv2d_3x3_s2_pad1(
    x: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray,
    *,
    depthwise: bool,
    out_dtype: np.dtype,
) -> np.ndarray:
    """2D 3x3 stride-2 pad-1 convolution on `[C_in, H, W]` matching `CohereSubsampling::run`."""
    c_in, h, w_in = x.shape
    h_out = (h + 1) // 2
    w_out = (w_in + 1) // 2
    need_h = 2 * (h_out - 1) + 3
    need_w = 2 * (w_out - 1) + 3
    pad_b = max(1, need_h - h - 1)
    pad_r = max(1, need_w - w_in - 1)
    xp = np.pad(np.asarray(x, dtype=np.float64), ((0, 0), (1, pad_b), (1, pad_r)), mode="constant")
    w64 = np.asarray(weight, dtype=np.float64)
    b64 = np.asarray(bias, dtype=np.float64)

    if depthwise:
        out = np.broadcast_to(b64[:, None, None], (c_in, h_out, w_out)).copy()
        for kh in range(3):
            hs = slice(kh, kh + 2 * h_out, 2)
            for kw in range(3):
                ws = slice(kw, kw + 2 * w_out, 2)
                out += xp[:, hs, ws] * w64[:, 0, kh, kw][:, None, None]
        return out.astype(out_dtype)

    c_out = w64.shape[0]
    patches = np.empty((c_in * 9, h_out * w_out), dtype=np.float64)
    row = 0
    for kh in range(3):
        hs = slice(kh, kh + 2 * h_out, 2)
        for kw in range(3):
            ws = slice(kw, kw + 2 * w_out, 2)
            patches[row : row + c_in] = xp[:, hs, ws].reshape(c_in, h_out * w_out)
            row += c_in
    w_mat = w64.transpose(0, 2, 3, 1).reshape(c_out, 9 * c_in)
    return (w_mat @ patches + b64[:, None]).reshape(c_out, h_out, w_out).astype(out_dtype)


class CohereTokenizer:
    """Vocab-verified tokenizer for Cohere Transcribe 2.0 decoder and optional CTC alignment head."""

    def __init__(
        self,
        id_to_piece: Sequence[str],
        *,
        special_ids: frozenset[int],
        ctc_id_to_piece: Mapping[int, str] | None = None,
        ctc_vocab_size: int = 0,
        ctc_blank_id: int = -1,
    ) -> None:
        if not id_to_piece:
            raise ValueError("CohereTokenizer requires a non-empty vocabulary")
        self._id_to_piece: tuple[str, ...] = tuple(str(p) for p in id_to_piece)
        self._piece_to_id: dict[str, int] = {piece: idx for idx, piece in enumerate(self._id_to_piece)}
        self._special_ids: frozenset[int] = special_ids

        self.vocab_size: int = len(self._id_to_piece)
        self.eos_id: int = self._require_token("<|endoftext|>")
        self.bos_id: int = self._require_token("<|startoftranscript|>")
        self.nospeech_id: int = self._require_token("<|nospeech|>")
        self.startofcontext_id: int = self._require_token("<|startofcontext|>")
        self.pnc_id: int = self._require_token("<|pnc|>")
        self.clean_id: int = self._require_token("<|clean|>")
        self.verbatim_id: int = self._require_token("<|verbatim|>")
        self.unklang_id: int = self._require_token("<|unklang|>")
        self.space_prefix_id: int = self._require_token("\u2581")
        self.pad_id: int = self._resolve_optional_token(("<pad>", "<|pad|>"))
        self.nopnc_id: int = self._resolve_optional_token(("<|nopnc|>",))

        self._ctc_id_to_piece: dict[int, str] = {} if ctc_id_to_piece is None else {
            int(k): str(v) for k, v in ctc_id_to_piece.items()
        }
        self.ctc_vocab_size: int = int(ctc_vocab_size)
        self.ctc_blank_id: int = int(ctc_blank_id)

    def _require_token(self, token: str) -> int:
        if token not in self._piece_to_id:
            raise KeyError(f"Missing required Cohere control token {token!r} in vocabulary")
        return self._piece_to_id[token]

    def _resolve_optional_token(self, candidates: Sequence[str]) -> int:
        for tok in candidates:
            if tok in self._piece_to_id:
                return self._piece_to_id[tok]
        return -1

    @classmethod
    def from_dir(cls, model_dir: str | Path) -> CohereTokenizer:
        """Loads `tokenizer.json` and optional `alignment_tokenizer/tokenizer.json` from `model_dir`."""
        base = Path(model_dir)
        tok_path = base / "tokenizer.json"
        if not tok_path.is_file():
            raise FileNotFoundError(f"Missing Cohere tokenizer.json in {base}")
        raw = json.loads(tok_path.read_text(encoding="utf-8"))
        id_map: dict[int, str] = {int(tid): str(piece) for piece, tid in raw["model"]["vocab"].items()}
        special_ids: set[int] = set()
        for added in raw.get("added_tokens", []):
            tid = int(added["id"])
            piece = str(added["content"])
            id_map[tid] = piece
            if added.get("special", False):
                special_ids.add(tid)
        if not id_map:
            raise ValueError(f"{tok_path}: empty vocabulary")
        vocab_size = max(id_map) + 1
        pieces: list[str] = []
        for idx in range(vocab_size):
            if idx not in id_map:
                raise ValueError(f"{tok_path}: missing token id {idx} in [0, {vocab_size})")
            piece = id_map[idx]
            pieces.append(piece)
            if _is_control_token_str(piece):
                special_ids.add(idx)

        ctc_map: dict[int, str] | None = None
        ctc_vocab_size = 0
        ctc_blank_id = -1
        ctc_path = base / "alignment_tokenizer" / "tokenizer.json"
        if ctc_path.is_file():
            ctc_raw = json.loads(ctc_path.read_text(encoding="utf-8"))
            ctc_map = {int(tid): str(piece) for piece, tid in ctc_raw["model"]["vocab"].items()}
            for added in ctc_raw.get("added_tokens", []):
                ctc_map[int(added["id"])] = str(added["content"])
            if ctc_map:
                ctc_vocab_size = max(ctc_map) + 1
                cfg_path = base / "config.json"
                if cfg_path.is_file():
                    cfg_raw = json.loads(cfg_path.read_text(encoding="utf-8"))
                    aln_vocab = int(cfg_raw.get("alignment_head_config", {}).get("vocab_size", 0))
                    if aln_vocab > ctc_vocab_size:
                        ctc_vocab_size = aln_vocab
                ctc_piece_to_id = {piece: tid for tid, piece in ctc_map.items()}
                ctc_blank_id = ctc_piece_to_id.get("<blank>", ctc_vocab_size - 1)

        return cls(
            pieces,
            special_ids=frozenset(special_ids),
            ctc_id_to_piece=ctc_map,
            ctc_vocab_size=ctc_vocab_size,
            ctc_blank_id=ctc_blank_id,
        )

    @classmethod
    def from_vocab(
        cls,
        id_to_piece: Sequence[str],
        *,
        ctc_id_to_piece: Sequence[str] | None = None,
    ) -> CohereTokenizer:
        """Constructs a `CohereTokenizer` directly from piece sequences (for synthetic tests)."""
        special_ids = frozenset(idx for idx, piece in enumerate(id_to_piece) if _is_control_token_str(str(piece)))
        ctc_map: dict[int, str] | None = None
        ctc_vocab_size = 0
        ctc_blank_id = -1
        if ctc_id_to_piece is not None:
            ctc_map = {idx: str(piece) for idx, piece in enumerate(ctc_id_to_piece)}
            ctc_vocab_size = len(ctc_id_to_piece)
            if ctc_vocab_size > 0:
                ctc_piece_to_id = {piece: idx for idx, piece in ctc_map.items()}
                ctc_blank_id = ctc_piece_to_id.get("<blank>", ctc_vocab_size - 1)
        return cls(
            id_to_piece,
            special_ids=special_ids,
            ctc_id_to_piece=ctc_map,
            ctc_vocab_size=ctc_vocab_size,
            ctc_blank_id=ctc_blank_id,
        )

    def token_to_id(self, token: str) -> int:
        if token not in self._piece_to_id:
            raise KeyError(f"Unknown Cohere token {token!r}")
        return self._piece_to_id[token]

    def id_to_token(self, tid: int) -> str:
        idx = int(tid)
        if not (0 <= idx < self.vocab_size):
            raise IndexError(f"Token id {idx} out of range [0, {self.vocab_size})")
        return self._id_to_piece[idx]

    def ctc_id_to_token(self, tid: int) -> str:
        if self.ctc_vocab_size <= 0:
            raise ValueError("CTC alignment vocabulary is not loaded on this tokenizer")
        idx = int(tid)
        if not (0 <= idx < self.ctc_vocab_size):
            raise IndexError(f"CTC token id {idx} out of range [0, {self.ctc_vocab_size})")
        if idx in self._ctc_id_to_piece:
            return self._ctc_id_to_piece[idx]
        if idx == self.ctc_blank_id:
            return "<blank>"
        return f"<id:{idx}>"

    def build_prompt_ids(self, prompt: PromptSpec) -> list[int]:
        """Builds the deterministic 6-token decoder prompt from `PromptSpec` using dynamic vocab lookup."""
        return [self.token_to_id(tok) for tok in prompt.tokens()]

    def decode(self, ids: Sequence[int], *, skip_special: bool = True) -> str:
        """Decodes SentencePiece/BPE token IDs with `<0xNN>` byte fallback matching `cohere_cpu.cpp`."""
        buf = bytearray()
        for raw_tid in ids:
            tid = int(raw_tid)
            if not (0 <= tid < self.vocab_size):
                raise IndexError(f"Token id {tid} out of range [0, {self.vocab_size})")
            if skip_special and tid in self._special_ids:
                continue
            piece = self._id_to_piece[tid]
            if len(piece) == 6 and piece.startswith("<0x") and piece[5] == ">" and _HEX_DIGITS.issuperset(piece[3:5]):
                buf.append(int(piece[3:5], 16))
            else:
                buf.extend(piece.replace("\u2581", " ").encode("utf-8"))
        text = buf.decode("utf-8", errors="replace")
        if skip_special:
            return text.strip()
        return text[1:] if text.startswith(" ") else text


@dataclass(frozen=True)
class WeightOverlay:
    """Immutable overlay of per-head `o_proj` multipliers and additive tensor weight deltas."""

    head_scales: dict[tuple[str, int, int], float] = field(default_factory=dict)
    delta_weights: dict[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for (kind, layer_idx, head_idx), scale in self.head_scales.items():
            if kind not in ("self", "cross"):
                raise ValueError(f"WeightOverlay head_scales kind must be 'self' or 'cross', got {kind!r}")
            if int(layer_idx) < 0 or int(head_idx) < 0:
                raise ValueError(f"WeightOverlay head_scales indices must be >= 0, got {(kind, layer_idx, head_idx)}")
            if not math.isfinite(float(scale)):
                raise ValueError(f"WeightOverlay head scale for {(kind, layer_idx, head_idx)} is non-finite: {scale}")
        for key, arr in self.delta_weights.items():
            a = np.asarray(arr)
            if not np.all(np.isfinite(a)):
                raise ValueError(f"WeightOverlay delta_weights[{key!r}] contains non-finite values")

    @classmethod
    def empty(cls) -> WeightOverlay:
        return cls(head_scales={}, delta_weights={})

    def merge(self, other: WeightOverlay) -> WeightOverlay:
        """Composes two overlays (multiplying head scales on the same head, adding tensor deltas)."""
        merged_scales: dict[tuple[str, int, int], float] = {k: float(v) for k, v in self.head_scales.items()}
        for k, v in other.head_scales.items():
            merged_scales[k] = merged_scales.get(k, 1.0) * float(v)

        merged_deltas: dict[str, np.ndarray] = {k: np.array(v, copy=True) for k, v in self.delta_weights.items()}
        for k, v in other.delta_weights.items():
            arr = np.asarray(v)
            if k in merged_deltas:
                if merged_deltas[k].shape != arr.shape:
                    raise ValueError(
                        f"WeightOverlay.merge shape mismatch for {k!r}: {merged_deltas[k].shape} vs {arr.shape}"
                    )
                merged_deltas[k] = merged_deltas[k] + arr
            else:
                merged_deltas[k] = np.array(arr, copy=True)
        return WeightOverlay(head_scales=merged_scales, delta_weights=merged_deltas)

    def to_delta_weights(self, model: CohereReferenceModel) -> dict[str, np.ndarray]:
        """Materializes both `head_scales` and `delta_weights` into exact additive tensor deltas."""
        model._validate_overlay(self)
        deltas: dict[str, np.ndarray] = {}
        for key, arr in self.delta_weights.items():
            base = model.get_weight(key, overlay=None)
            d = np.asarray(arr, dtype=model.compute_dtype)
            if d.shape != base.shape:
                raise ValueError(f"WeightOverlay delta shape mismatch for {key!r}: {d.shape} vs {base.shape}")
            deltas[key] = d.copy()

        grouped: dict[tuple[str, int], list[tuple[int, float]]] = {}
        for (kind, layer_idx, head_idx), scale in self.head_scales.items():
            grouped.setdefault((kind, int(layer_idx)), []).append((int(head_idx), float(scale)))

        hd = model.cfg.dec_head_dim
        for (kind, layer_idx), head_entries in grouped.items():
            attn_name = "self_attention" if kind == "self" else "cross_attention"
            key = f"{_DEC_LAYER_PREFIX}{layer_idx}.{attn_name}.o_proj.weight"
            base = model.get_weight(key, overlay=None)
            cur_delta = deltas.get(key)
            out_delta = np.zeros_like(base, dtype=model.compute_dtype) if cur_delta is None else cur_delta.copy()
            for head_idx, scale in head_entries:
                c0, c1 = head_idx * hd, (head_idx + 1) * hd
                if cur_delta is None:
                    out_delta[:, c0:c1] = (scale - 1.0) * base[:, c0:c1]
                else:
                    out_delta[:, c0:c1] = (scale - 1.0) * base[:, c0:c1] + scale * cur_delta[:, c0:c1]
            deltas[key] = out_delta
        return deltas


@dataclass(frozen=True)
class EncoderTrace:
    """Full unscaled-gauge encoder forward trace including optional aux CTC and word-boundary heads."""

    mel: np.ndarray
    enc_out: np.ndarray
    enc_bridged: np.ndarray
    ctc_logits: np.ndarray | None
    ctc_tokens: tuple[tuple[int, int, str, float], ...]
    boundary_probs: np.ndarray | None
    layer_rms: np.ndarray
    enc_pre_norm: np.ndarray | None = None


@dataclass(frozen=True)
class DecoderLayerCache:
    """Forward intermediates cached for exact analytical VJP through one Cohere decoder layer."""

    x_self_in: np.ndarray
    x_self_norm: np.ndarray
    inv_rms_self: np.ndarray
    self_q_raw: np.ndarray
    self_k_raw: np.ndarray
    self_v: np.ndarray
    self_q_normed: np.ndarray
    self_k_normed: np.ndarray
    self_q_rope: np.ndarray
    self_k_rope: np.ndarray
    self_attn_probs: np.ndarray
    self_ctx: np.ndarray
    x_cross_in: np.ndarray
    x_cross_norm: np.ndarray
    inv_rms_cross: np.ndarray
    cross_q_raw: np.ndarray
    cross_k_raw: np.ndarray
    cross_v: np.ndarray
    cross_q_normed: np.ndarray
    cross_k_normed: np.ndarray
    cross_attn_probs: np.ndarray
    cross_ctx: np.ndarray
    x_ffn_in: np.ndarray
    x_ffn_norm: np.ndarray
    inv_rms_ffn: np.ndarray
    ffn_gate: np.ndarray
    ffn_up: np.ndarray
    ffn_silu_gate: np.ndarray


@dataclass(frozen=True)
class DecoderForwardTrace:
    """Full causal decoder trace with exact per-head/FFN telescoping residual updates and VJP caches."""

    token_ids: tuple[int, ...]
    prompt_len: int
    hidden_states: np.ndarray
    final_normed: np.ndarray
    logits: np.ndarray
    self_deltas: np.ndarray
    cross_deltas: np.ndarray
    ffn_deltas: np.ndarray
    self_attn_probs: np.ndarray
    cross_attn_probs: np.ndarray
    layer_caches: tuple[DecoderLayerCache, ...]


def _parse_decoder_o_proj_key(key: str) -> tuple[str, int] | None:
    if not key.startswith(_DEC_LAYER_PREFIX) or not key.endswith(".o_proj.weight"):
        return None
    rest = key[len(_DEC_LAYER_PREFIX) :]
    parts = rest.split(".")
    if len(parts) != 4 or parts[2] != "o_proj" or parts[3] != "weight":
        return None
    if not parts[0].isdigit():
        return None
    if parts[1] == "self_attention":
        return ("self", int(parts[0]))
    if parts[1] == "cross_attention":
        return ("cross", int(parts[0]))
    return None


class CohereReferenceModel:
    """Pure-NumPy Cohere Transcribe 2.0 reference forward and exact analytical decoder VJP engine."""

    def __init__(
        self,
        cfg: CohereConfig,
        weights: Mapping[str, np.ndarray],
        tokenizer: CohereTokenizer,
        *,
        checkpoint_path: Path | None = None,
        compute_dtype: np.dtype = np.float32,
    ) -> None:
        self.cfg: CohereConfig = cfg
        self._weights: Mapping[str, np.ndarray] = weights
        self.tokenizer: CohereTokenizer = tokenizer
        self.checkpoint_path: Path | None = checkpoint_path
        self.compute_dtype: np.dtype = np.dtype(compute_dtype)
        self._cached_sha256: str | None = "" if checkpoint_path is None else None
        self._weight_cache: dict[str, np.ndarray] = {}

    @property
    def checkpoint_sha256(self) -> str:
        if self._cached_sha256 is None:
            assert self.checkpoint_path is not None
            self._cached_sha256 = sha256_file(self.checkpoint_path)
        return self._cached_sha256

    @classmethod
    def from_dir(
        cls,
        model_dir: str | Path,
        *,
        checkpoint_path: str | Path | None = None,
        compute_dtype: np.dtype = np.float32,
    ) -> CohereReferenceModel:
        """Opens a Cohere Transcribe 2.0 checkpoint directory lazily (zero eager multi-GB encoder load)."""
        base = Path(model_dir)
        cfg_path = base / "config.json"
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Missing config.json in {base}")
        st_path = Path(checkpoint_path) if checkpoint_path is not None else resolve_stock_safetensors_path(base)
        weights: LazySafetensorsF32
        weights, meta = open_lazy_safetensors_f32(st_path)
        raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg = CohereConfig.from_hf_dict(raw_cfg, metadata=meta)
        tokenizer = CohereTokenizer.from_dir(base)
        return cls(cfg, weights, tokenizer, checkpoint_path=st_path, compute_dtype=compute_dtype)

    @classmethod
    def from_synthetic(
        cls,
        cfg: CohereConfig,
        weights: Mapping[str, np.ndarray],
        tokenizer: CohereTokenizer,
        *,
        compute_dtype: np.dtype = np.float64,
    ) -> CohereReferenceModel:
        """Constructs an in-memory reference model from synthetic weights (defaults to FP64)."""
        return cls(cfg, dict(weights), tokenizer, checkpoint_path=None, compute_dtype=compute_dtype)

    def _has_weight(self, key: str) -> bool:
        return key in self._weights

    def _load_base_weight(self, key: str) -> np.ndarray:
        if key in self._weight_cache:
            return self._weight_cache[key]
        if key not in self._weights:
            raise KeyError(f"Missing weight tensor {key!r}")
        arr = np.asarray(self._weights[key], dtype=self.compute_dtype)
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite values in weight tensor {key!r}")
        # Cache compact/reused tensors (decoder, frontend, final_norm) while streaming encoder layers lazily.
        if not key.startswith(_ENC_LAYER_PREFIX):
            self._weight_cache[key] = arr
        return arr

    def _validate_overlay(self, overlay: WeightOverlay | None) -> None:
        if overlay is None:
            return
        for kind, layer_idx, head_idx in overlay.head_scales:
            if not (0 <= layer_idx < self.cfg.dec_layers):
                raise ValueError(
                    f"WeightOverlay head_scales layer_idx={layer_idx} out of range [0, {self.cfg.dec_layers})"
                )
            if not (0 <= head_idx < self.cfg.dec_q_heads):
                raise ValueError(
                    f"WeightOverlay head_scales head_idx={head_idx} out of range [0, {self.cfg.dec_q_heads})"
                )
            if kind not in ("self", "cross"):
                raise ValueError(f"Invalid head_scales kind {kind!r}")

    def get_weight(self, key: str, *, overlay: WeightOverlay | None = None) -> np.ndarray:
        """Returns tensor `key` in `compute_dtype`, with optional `WeightOverlay` applied."""
        base = self._load_base_weight(key)
        if overlay is None:
            return base
        self._validate_overlay(overlay)
        w = base
        modified = False
        if key in overlay.delta_weights:
            delta = np.asarray(overlay.delta_weights[key], dtype=self.compute_dtype)
            if delta.shape != base.shape:
                raise ValueError(f"WeightOverlay delta shape mismatch for {key!r}: {delta.shape} vs {base.shape}")
            w = base + delta
            modified = True
        o_proj_info = _parse_decoder_o_proj_key(key)
        if o_proj_info is not None and overlay.head_scales:
            kind, layer_idx = o_proj_info
            matching = [
                (h_idx, scale)
                for (k_kind, l_idx, h_idx), scale in overlay.head_scales.items()
                if k_kind == kind and l_idx == layer_idx
            ]
            if matching:
                if not modified:
                    w = w.copy()
                hd = self.cfg.dec_head_dim
                for h_idx, scale in matching:
                    w[:, h_idx * hd : (h_idx + 1) * hd] *= scale
        return w

    def unembed_matrix(self, *, overlay: WeightOverlay | None = None) -> np.ndarray:
        """Returns the tied token embedding / unembedding matrix `[vocab_size, dec_hidden]`."""
        return self.get_weight(f"{_DECODER_PREFIX}embedding.token_embedding.weight", overlay=overlay)

    def final_norm_weight(self, *, overlay: WeightOverlay | None = None) -> np.ndarray:
        """Returns the decoder final RMSNorm weight `[dec_hidden]`."""
        return self.get_weight(f"{_DECODER_PREFIX}final_norm.weight", overlay=overlay)

    def _run_encoder_swiglu(
        self,
        x_norm: np.ndarray,
        prefix: str,
        *,
        overlay: WeightOverlay | None,
    ) -> np.ndarray:
        gate_w = self.get_weight(prefix + "gate_proj.weight", overlay=overlay)
        up_w = self.get_weight(prefix + "up_proj.weight", overlay=overlay)
        down_w = self.get_weight(prefix + "down_proj.weight", overlay=overlay)
        gate_b_key = prefix + "gate_proj.bias"
        up_b_key = prefix + "up_proj.bias"
        down_b_key = prefix + "down_proj.bias"
        gate_b = self.get_weight(gate_b_key, overlay=overlay) if self._has_weight(gate_b_key) else None
        up_b = self.get_weight(up_b_key, overlay=overlay) if self._has_weight(up_b_key) else None
        down_b = self.get_weight(down_b_key, overlay=overlay) if self._has_weight(down_b_key) else None
        if self.compute_dtype == np.float32:
            return swiglu(x_norm, gate_w, up_w, down_w, gate_b=gate_b, up_b=up_b, down_b=down_b)
        x64 = np.asarray(x_norm, dtype=np.float64)
        gate = x64 @ np.asarray(gate_w, dtype=np.float64).T
        if gate_b is not None:
            gate = gate + np.asarray(gate_b, dtype=np.float64)
        up = x64 @ np.asarray(up_w, dtype=np.float64).T
        if up_b is not None:
            up = up + np.asarray(up_b, dtype=np.float64)
        out = (_silu_f64(gate) * up) @ np.asarray(down_w, dtype=np.float64).T
        if down_b is not None:
            out = out + np.asarray(down_b, dtype=np.float64)
        return out.astype(self.compute_dtype)

    def _run_subsampling(self, mel: np.ndarray, *, overlay: WeightOverlay | None) -> np.ndarray:
        """Runs Cohere's 8x Conv2D subsampler in unscaled stock gauge -> `[T_enc, enc_hidden]`."""
        p = "encoder.pre_encode."
        dt = self.compute_dtype
        x = np.asarray(mel, dtype=dt)[None, :, :]  # [1, T_mel, mel_bins]
        x = _silu_f64(
            _conv2d_3x3_s2_pad1(
                x,
                self.get_weight(p + "conv.0.weight", overlay=overlay),
                self.get_weight(p + "conv.0.bias", overlay=overlay),
                depthwise=False,
                out_dtype=np.float64,
            )
        ).astype(dt)
        x = _conv2d_3x3_s2_pad1(
            x,
            self.get_weight(p + "conv.2.weight", overlay=overlay),
            self.get_weight(p + "conv.2.bias", overlay=overlay),
            depthwise=True,
            out_dtype=dt,
        )
        c_sub, h2, w2 = x.shape
        pw1_w = np.asarray(self.get_weight(p + "conv.3.weight", overlay=overlay), dtype=np.float64).reshape(
            c_sub, c_sub
        )
        pw1_b = np.asarray(self.get_weight(p + "conv.3.bias", overlay=overlay), dtype=np.float64)
        x = _silu_f64(
            (pw1_w @ np.asarray(x, dtype=np.float64).reshape(c_sub, h2 * w2) + pw1_b[:, None]).reshape(c_sub, h2, w2)
        ).astype(dt)
        x = _conv2d_3x3_s2_pad1(
            x,
            self.get_weight(p + "conv.5.weight", overlay=overlay),
            self.get_weight(p + "conv.5.bias", overlay=overlay),
            depthwise=True,
            out_dtype=dt,
        )
        _, h3, w3 = x.shape
        if h3 < 1:
            raise ValueError("Subsampling produced 0 encoder frames")
        pw2_w = np.asarray(self.get_weight(p + "conv.6.weight", overlay=overlay), dtype=np.float64).reshape(
            c_sub, c_sub
        )
        pw2_b = np.asarray(self.get_weight(p + "conv.6.bias", overlay=overlay), dtype=np.float64)
        x = _silu_f64(
            (pw2_w @ np.asarray(x, dtype=np.float64).reshape(c_sub, h3 * w3) + pw2_b[:, None]).reshape(c_sub, h3, w3)
        ).astype(dt)
        feat = x.transpose(1, 0, 2).reshape(h3, c_sub * w3).astype(np.float64)
        out_w = np.asarray(self.get_weight(p + "out.weight", overlay=overlay), dtype=np.float64)
        out_b = np.asarray(self.get_weight(p + "out.bias", overlay=overlay), dtype=np.float64)
        out = (feat @ out_w.T + out_b[None, :]).astype(dt)
        if not np.all(np.isfinite(out)):
            raise ValueError("Subsampling produced non-finite hidden states")
        return out

    def _compute_boundary_probs(
        self,
        h_wb: np.ndarray,
        mel: np.ndarray,
        *,
        overlay: WeightOverlay | None,
    ) -> np.ndarray | None:
        bp = "aux_ctc.boundary_head."
        if not (self._has_weight(bp + "enc_proj.weight") and self._has_weight(bp + "out.weight")):
            return None
        enc_proj_w = np.asarray(self.get_weight(bp + "enc_proj.weight", overlay=overlay), dtype=np.float64)
        enc_proj_b = np.asarray(self.get_weight(bp + "enc_proj.bias", overlay=overlay), dtype=np.float64)
        mel_proj_w = np.asarray(self.get_weight(bp + "mel_proj.weight", overlay=overlay), dtype=np.float64)
        mel_proj_b = np.asarray(self.get_weight(bp + "mel_proj.bias", overlay=overlay), dtype=np.float64)
        sub_up = np.asarray(self.get_weight(bp + "sub", overlay=overlay), dtype=np.float64)
        out_w = np.asarray(self.get_weight(bp + "out.weight", overlay=overlay), dtype=np.float64)
        out_b = np.asarray(self.get_weight(bp + "out.bias", overlay=overlay), dtype=np.float64)

        t_enc = h_wb.shape[0]
        h_proj = np.asarray(h_wb, dtype=np.float64) @ enc_proj_w.T + enc_proj_b[None, :]
        upsampled = (h_proj[:, None, :] + sub_up[None, :, :]).reshape(t_enc * sub_up.shape[0], -1)
        t_mel = min(upsampled.shape[0], mel.shape[0])
        k_m = mel_proj_w.shape[-1]
        pad_m = k_m // 2
        padded_mel = np.pad(np.asarray(mel[:t_mel], dtype=np.float64), ((pad_m, pad_m), (0, 0)))
        mel_conv = np.broadcast_to(mel_proj_b[None, :], (t_mel, mel_proj_w.shape[0])).copy()
        for tap in range(k_m):
            mel_conv += padded_mel[tap : tap + t_mel] @ mel_proj_w[:, :, tap].T
        x_b = np.maximum(0.0, upsampled[:t_mel] + mel_conv)

        for bi, dil in enumerate(self.cfg.wb_dilations):
            b_pref = f"{bp}blocks.{bi}."
            if not self._has_weight(b_pref + "conv.weight"):
                break
            bw = np.asarray(self.get_weight(b_pref + "conv.weight", overlay=overlay), dtype=np.float64)
            bb = np.asarray(self.get_weight(b_pref + "conv.bias", overlay=overlay), dtype=np.float64)
            nw = np.asarray(self.get_weight(b_pref + "norm.weight", overlay=overlay), dtype=np.float64)
            nb = np.asarray(self.get_weight(b_pref + "norm.bias", overlay=overlay), dtype=np.float64)
            pw = np.asarray(self.get_weight(b_pref + "pw.weight", overlay=overlay), dtype=np.float64)[:, :, 0]
            pb = np.asarray(self.get_weight(b_pref + "pw.bias", overlay=overlay), dtype=np.float64)
            mu = np.mean(x_b, axis=-1, keepdims=True)
            var = np.var(x_b, axis=-1, keepdims=True)
            xn = (x_b - mu) / np.sqrt(var + 1e-5) * nw + nb
            k_b = bw.shape[-1]
            pad_b = (k_b // 2) * dil
            xp = np.pad(xn, ((pad_b, pad_b), (0, 0)))
            conv_out = np.broadcast_to(bb[None, :], (t_mel, bw.shape[0])).copy()
            for tap in range(k_b):
                off = tap * dil
                conv_out += xp[off : off + t_mel] @ bw[:, :, tap].T
            conv_out = np.maximum(0.0, conv_out)
            x_b = x_b + (conv_out @ pw.T + pb[None, :])

        logits = x_b @ out_w[:, :, 0].T + out_b[None, :]
        probs = _softmax_last_f64(logits)
        return probs[:, 1].astype(self.compute_dtype)

    def encode(
        self,
        pcm: np.ndarray,
        *,
        overlay: WeightOverlay | None = None,
        compute_aux: bool = True,
    ) -> EncoderTrace:
        """Runs full unscaled-gauge encoder forward from 16 kHz mono PCM to `enc_out` and `enc_bridged`."""
        self._validate_overlay(overlay)
        cfg = self.cfg
        dt = self.compute_dtype
        fb = self.get_weight("preprocessor.featurizer.fb", overlay=overlay).reshape(cfg.mel_bins, -1)
        win = self.get_weight("preprocessor.featurizer.window", overlay=overlay).reshape(-1)
        mel = _cohere_mel_spectrogram(pcm, fb, win)
        h = self._run_subsampling(mel, overlay=overlay)

        t_enc = h.shape[0]
        layer_rms = np.empty((cfg.enc_layers + 1, t_enc), dtype=np.float64)
        layer_rms[0] = np.sqrt(np.mean(np.asarray(h, dtype=np.float64) ** 2, axis=-1))

        inv_sqrt_d = 1.0 / math.sqrt(cfg.enc_head_dim)
        h_ctc: np.ndarray | None = None
        h_wb: np.ndarray | None = None

        for l_idx in range(cfg.enc_layers):
            lp = f"{_ENC_LAYER_PREFIX}{l_idx}."

            # 1. Macaron SwiGLU FFN 1 (0.5 residual scale)
            n1, _ = _rmsnorm_with_inv(
                h,
                self.get_weight(lp + "norm_feed_forward1.weight", overlay=overlay),
                cfg.rms_norm_eps,
                out_dtype=dt,
            )
            ff1 = self._run_encoder_swiglu(n1, lp + "feed_forward1.", overlay=overlay)
            h = (
                np.asarray(h, dtype=np.float64) + cfg.ffn_residual_scale * np.asarray(ff1, dtype=np.float64)
            ).astype(dt)

            # 2. Multi-Head Self-Attention (QK-RMSNorm + 1D RoPE + linear_out.bias)
            na, _ = _rmsnorm_with_inv(
                h, self.get_weight(lp + "norm_self_att.weight", overlay=overlay), cfg.rms_norm_eps, out_dtype=dt
            )
            na64 = np.asarray(na, dtype=np.float64)
            w_q = np.asarray(self.get_weight(lp + "self_attn.linear_q.weight", overlay=overlay), dtype=np.float64)
            w_k = np.asarray(self.get_weight(lp + "self_attn.linear_k.weight", overlay=overlay), dtype=np.float64)
            w_v = np.asarray(self.get_weight(lp + "self_attn.linear_v.weight", overlay=overlay), dtype=np.float64)
            q = (na64 @ w_q.T).reshape(t_enc, cfg.enc_heads, cfg.enc_head_dim).transpose(1, 0, 2)
            k = (na64 @ w_k.T).reshape(t_enc, cfg.enc_heads, cfg.enc_head_dim).transpose(1, 0, 2)
            v = (na64 @ w_v.T).reshape(t_enc, cfg.enc_heads, cfg.enc_head_dim).transpose(1, 0, 2)
            q_n, _ = _rmsnorm_with_inv(
                q, self.get_weight(lp + "self_attn.q_norm.weight", overlay=overlay), cfg.rms_norm_eps, out_dtype=dt
            )
            k_n, _ = _rmsnorm_with_inv(
                k, self.get_weight(lp + "self_attn.k_norm.weight", overlay=overlay), cfg.rms_norm_eps, out_dtype=dt
            )
            q_r = np.asarray(_apply_rope_1d_typed(q_n, theta=cfg.rope_theta, offset=0, out_dtype=dt), dtype=np.float64)
            k_r = np.asarray(_apply_rope_1d_typed(k_n, theta=cfg.rope_theta, offset=0, out_dtype=dt), dtype=np.float64)
            scores = (q_r * inv_sqrt_d) @ k_r.transpose(0, 2, 1)
            probs = _softmax_last_f64(scores)
            ctx = (probs @ v).transpose(1, 0, 2).reshape(t_enc, cfg.enc_hidden)
            w_o = np.asarray(self.get_weight(lp + "self_attn.linear_out.weight", overlay=overlay), dtype=np.float64)
            ao = ctx @ w_o.T
            if self._has_weight(lp + "self_attn.linear_out.bias"):
                ao_b = np.asarray(self.get_weight(lp + "self_attn.linear_out.bias", overlay=overlay), dtype=np.float64)
                ao = ao + ao_b[None, :]
            h = (np.asarray(h, dtype=np.float64) + ao).astype(dt)

            # 3. Conformer Conv (GLU + BN-folded depthwise conv + SiLU + PW2)
            nc, _ = _rmsnorm_with_inv(
                h, self.get_weight(lp + "norm_conv.weight", overlay=overlay), cfg.rms_norm_eps, out_dtype=dt
            )
            pw1_raw = self.get_weight(lp + "conv.pointwise_conv1.weight", overlay=overlay)
            pw1_w = np.asarray(pw1_raw, dtype=np.float64).reshape(2 * cfg.enc_hidden, cfg.enc_hidden)
            pw1_b = np.asarray(self.get_weight(lp + "conv.pointwise_conv1.bias", overlay=overlay), dtype=np.float64)
            pw1 = np.asarray(nc, dtype=np.float64) @ pw1_w.T + pw1_b[None, :]
            glu = pw1[:, : cfg.enc_hidden] * _sigmoid_f64(pw1[:, cfg.enc_hidden :])
            dw_b_raw = (
                self.get_weight(lp + "conv.depthwise_conv.bias", overlay=overlay)
                if self._has_weight(lp + "conv.depthwise_conv.bias")
                else None
            )
            dw_w, dw_b = fold_depthwise_bn(
                self.get_weight(lp + "conv.depthwise_conv.weight", overlay=overlay),
                dw_b_raw,
                self.get_weight(lp + "conv.batch_norm.weight", overlay=overlay),
                self.get_weight(lp + "conv.batch_norm.bias", overlay=overlay),
                self.get_weight(lp + "conv.batch_norm.running_mean", overlay=overlay),
                self.get_weight(lp + "conv.batch_norm.running_var", overlay=overlay),
            )
            dw_w64 = np.asarray(dw_w, dtype=np.float64)
            dw_b64 = np.asarray(dw_b, dtype=np.float64)
            pad_c = cfg.conv_kernel // 2
            glu_pad = np.pad(glu, ((pad_c, pad_c), (0, 0)), mode="constant")
            dw_out = np.broadcast_to(dw_b64[None, :], (t_enc, cfg.enc_hidden)).copy()
            for tap in range(cfg.conv_kernel):
                dw_out += glu_pad[tap : tap + t_enc] * dw_w64[:, 0, tap][None, :]
            z_act = _silu_f64(dw_out)
            pw2_raw = self.get_weight(lp + "conv.pointwise_conv2.weight", overlay=overlay)
            pw2_w = np.asarray(pw2_raw, dtype=np.float64).reshape(cfg.enc_hidden, cfg.enc_hidden)
            pw2_b = np.asarray(self.get_weight(lp + "conv.pointwise_conv2.bias", overlay=overlay), dtype=np.float64)
            pw2 = z_act @ pw2_w.T + pw2_b[None, :]
            h = (np.asarray(h, dtype=np.float64) + pw2).astype(dt)

            # 4. Macaron SwiGLU FFN 2 (0.5 residual scale)
            n2, _ = _rmsnorm_with_inv(
                h,
                self.get_weight(lp + "norm_feed_forward2.weight", overlay=overlay),
                cfg.rms_norm_eps,
                out_dtype=dt,
            )
            ff2 = self._run_encoder_swiglu(n2, lp + "feed_forward2.", overlay=overlay)
            h = (
                np.asarray(h, dtype=np.float64) + cfg.ffn_residual_scale * np.asarray(ff2, dtype=np.float64)
            ).astype(dt)

            layer_rms[l_idx + 1] = np.sqrt(np.mean(np.asarray(h, dtype=np.float64) ** 2, axis=-1))
            if l_idx + 1 == cfg.ctc_layer:
                h_ctc = h.copy()
            if l_idx + 1 == cfg.wb_layer:
                h_wb = h.copy()

        enc_out, _ = _rmsnorm_with_inv(
            h, self.get_weight("encoder.final_norm.weight", overlay=overlay), cfg.rms_norm_eps, out_dtype=dt
        )
        bridge_w = np.asarray(
            self.get_weight(f"{_DECODER_PREFIX}encoder_bridge.weight", overlay=overlay), dtype=np.float64
        )
        enc_bridged64 = np.asarray(enc_out, dtype=np.float64) @ bridge_w.T
        if self._has_weight(f"{_DECODER_PREFIX}encoder_bridge.bias"):
            enc_bridged64 = enc_bridged64 + np.asarray(
                self.get_weight(f"{_DECODER_PREFIX}encoder_bridge.bias", overlay=overlay), dtype=np.float64
            )[None, :]
        enc_bridged = enc_bridged64.astype(dt)

        ctc_logits: np.ndarray | None = None
        ctc_tokens: tuple[tuple[int, int, str, float], ...] = ()
        boundary_probs: np.ndarray | None = None

        if compute_aux:
            ctc_w_key = f"aux_ctc.heads.{cfg.ctc_layer}.net.1.weight"
            ctc_b_key = f"aux_ctc.heads.{cfg.ctc_layer}.net.1.bias"
            if h_ctc is not None and self._has_weight(ctc_w_key):
                cw = np.asarray(self.get_weight(ctc_w_key, overlay=overlay), dtype=np.float64)
                cw2 = cw.reshape(cw.shape[0], -1)
                lg = np.asarray(h_ctc, dtype=np.float64) @ cw2.T
                if self._has_weight(ctc_b_key):
                    lg = lg + np.asarray(self.get_weight(ctc_b_key, overlay=overlay), dtype=np.float64)[None, :]
                ctc_logits = lg.astype(dt)
                ctc_probs = _softmax_last_f64(lg)
                arg_ids = np.argmax(lg, axis=-1)
                blank_id = (
                    self.tokenizer.ctc_blank_id
                    if self.tokenizer.ctc_blank_id >= 0
                    else lg.shape[-1] - 1
                )
                collapsed: list[tuple[int, int, str, float]] = []
                prev_id = -1
                for f_idx in range(t_enc):
                    tid = int(arg_ids[f_idx])
                    if tid != prev_id and tid != blank_id:
                        piece = (
                            self.tokenizer.ctc_id_to_token(tid)
                            if self.tokenizer.ctc_vocab_size > tid
                            else f"<id:{tid}>"
                        )
                        collapsed.append((f_idx, tid, piece, float(ctc_probs[f_idx, tid])))
                    prev_id = tid
                ctc_tokens = tuple(collapsed)

            if h_wb is not None:
                boundary_probs = self._compute_boundary_probs(h_wb, mel, overlay=overlay)

        return EncoderTrace(
            mel=mel,
            enc_out=enc_out,
            enc_bridged=enc_bridged,
            ctc_logits=ctc_logits,
            ctc_tokens=ctc_tokens,
            boundary_probs=boundary_probs,
            layer_rms=layer_rms.astype(dt),
            enc_pre_norm=h,
        )

    def _decoder_spec(self) -> DecoderSpec:
        cfg = self.cfg
        return DecoderSpec(
            dec_layers=cfg.dec_layers,
            dec_hidden=cfg.dec_hidden,
            dec_q_heads=cfg.dec_q_heads,
            dec_head_dim=cfg.dec_head_dim,
            dec_ffn=cfg.dec_ffn,
            dec_vocab=cfg.dec_vocab,
            model_family="cohere_asr_v2",
        )

    def forward_decoder(
        self,
        token_ids: Sequence[int],
        enc_bridged: np.ndarray,
        *,
        prompt_len: int = 6,
        overlay: WeightOverlay | None = None,
        patch: ActivationPatch | None = None,
    ) -> DecoderForwardTrace:
        """Runs full causal decoder forward, recording exact per-head/FFN deltas and VJP caches."""
        self._validate_overlay(overlay)
        cfg = self.cfg
        dt = self.compute_dtype
        tok_tuple = tuple(int(t) for t in token_ids)
        t_dec = len(tok_tuple)
        if t_dec < 1:
            raise ValueError("forward_decoder requires at least one token id")
        enc = np.asarray(enc_bridged, dtype=dt)
        if enc.ndim != 2 or enc.shape[0] < 1 or enc.shape[1] != cfg.dec_hidden:
            raise ValueError(f"Expected enc_bridged [T_enc, {cfg.dec_hidden}], got {enc.shape}")
        if not np.all(np.isfinite(enc)):
            raise ValueError("enc_bridged contains non-finite values")
        t_enc = enc.shape[0]

        has_patch = patch is not None and not patch.is_empty()
        if has_patch:
            assert patch is not None
            patch.validate_against(self._decoder_spec(), t_dec=t_dec, t_enc=t_enc)

        emb_w = self.unembed_matrix(overlay=overlay)
        for tid in tok_tuple:
            if not (0 <= tid < emb_w.shape[0]):
                raise IndexError(f"Token id {tid} out of embedding range [0, {emb_w.shape[0]})")

        h_q = cfg.dec_q_heads
        h_kv = cfg.dec_kv_heads
        hd = cfg.dec_head_dim
        if h_q % h_kv != 0:
            raise ValueError(f"dec_q_heads={h_q} must be divisible by dec_kv_heads={h_kv}")
        gqa_group = h_q // h_kv
        inv_sqrt_hd = 1.0 / math.sqrt(hd)
        causal_mask = np.triu(np.full((t_dec, t_dec), -np.inf, dtype=np.float64), k=1)

        hidden_states = np.empty((cfg.dec_layers + 1, t_dec, cfg.dec_hidden), dtype=dt)
        self_deltas = np.empty((cfg.dec_layers, h_q, t_dec, cfg.dec_hidden), dtype=dt)
        cross_deltas = np.empty((cfg.dec_layers, h_q, t_dec, cfg.dec_hidden), dtype=dt)
        ffn_deltas = np.empty((cfg.dec_layers, t_dec, cfg.dec_hidden), dtype=dt)
        self_attn_probs = np.empty((cfg.dec_layers, h_q, t_dec, t_dec), dtype=dt)
        cross_attn_probs = np.empty((cfg.dec_layers, h_q, t_dec, t_enc), dtype=dt)
        caches: list[DecoderLayerCache] = []

        h = emb_w[list(tok_tuple)].astype(dt, copy=True)
        enc64 = np.asarray(enc, dtype=np.float64)
        if has_patch:
            assert patch is not None
            if patch.enc_bridged:
                enc64 = enc64.copy()
                for frame_idx, vec in patch.enc_bridged.items():
                    enc64[frame_idx] = np.asarray(vec, dtype=np.float64)

        for l_idx in range(cfg.dec_layers):
            lp = f"{_DEC_LAYER_PREFIX}{l_idx}."
            if has_patch:
                assert patch is not None
                for (p_layer, pos), vec in patch.hidden_states.items():
                    if p_layer == l_idx:
                        h[pos] = np.asarray(vec, dtype=dt)
            hidden_states[l_idx] = h

            # a) Causal GQA Self-Attention with QK-RMSNorm + 1D RoPE
            x_self_in = h
            x_self_norm, inv_rms_self = _rmsnorm_with_inv(
                x_self_in, self.get_weight(lp + "self_norm.weight", overlay=overlay), cfg.rms_norm_eps, out_dtype=dt
            )
            xs64 = np.asarray(x_self_norm, dtype=np.float64)
            w_sq = np.asarray(self.get_weight(lp + "self_attention.q_proj.weight", overlay=overlay), dtype=np.float64)
            w_sk = np.asarray(self.get_weight(lp + "self_attention.k_proj.weight", overlay=overlay), dtype=np.float64)
            w_sv = np.asarray(self.get_weight(lp + "self_attention.v_proj.weight", overlay=overlay), dtype=np.float64)
            self_q_raw = (xs64 @ w_sq.T).reshape(t_dec, h_q, hd).transpose(1, 0, 2).astype(dt)
            self_k_raw = (xs64 @ w_sk.T).reshape(t_dec, h_kv, hd).transpose(1, 0, 2).astype(dt)
            self_v = (xs64 @ w_sv.T).reshape(t_dec, h_kv, hd).transpose(1, 0, 2).astype(dt)

            self_q_normed, _ = _rmsnorm_with_inv(
                self_q_raw,
                self.get_weight(lp + "self_attention.q_norm.weight", overlay=overlay),
                cfg.rms_norm_eps,
                out_dtype=dt,
            )
            self_k_normed, _ = _rmsnorm_with_inv(
                self_k_raw,
                self.get_weight(lp + "self_attention.k_norm.weight", overlay=overlay),
                cfg.rms_norm_eps,
                out_dtype=dt,
            )
            self_q_rope = _apply_rope_1d_typed(self_q_normed, theta=cfg.rope_theta, offset=0, out_dtype=dt)
            self_k_rope = _apply_rope_1d_typed(self_k_normed, theta=cfg.rope_theta, offset=0, out_dtype=dt)

            k_exp = np.repeat(np.asarray(self_k_rope, dtype=np.float64), gqa_group, axis=0)
            v_exp = np.repeat(np.asarray(self_v, dtype=np.float64), gqa_group, axis=0)
            s_scores = (np.asarray(self_q_rope, dtype=np.float64) * inv_sqrt_hd) @ k_exp.transpose(0, 2, 1)
            s_scores = s_scores + causal_mask[None, :, :]
            p_self64 = _softmax_last_f64(s_scores)
            ctx_self64 = p_self64 @ v_exp  # [H_q, T_dec, hd]

            w_so = np.asarray(self.get_weight(lp + "self_attention.o_proj.weight", overlay=overlay), dtype=np.float64)
            s_delta_layer = ctx_self64 @ w_so.reshape(cfg.dec_hidden, h_q, hd).transpose(1, 2, 0)
            if has_patch:
                assert patch is not None
                for (p_layer, p_head, pos), vec in patch.self_head_deltas.items():
                    if p_layer == l_idx:
                        s_delta_layer[p_head, pos] = np.asarray(vec, dtype=np.float64)
            self_deltas[l_idx] = s_delta_layer.astype(dt)
            self_attn_probs[l_idx] = p_self64.astype(dt)
            h_after_self = (np.asarray(x_self_in, dtype=np.float64) + np.sum(s_delta_layer, axis=0)).astype(dt)

            # b) Cross-Attention (Full MHA + QK-RMSNorm, no RoPE)
            x_cross_in = h_after_self
            x_cross_norm, inv_rms_cross = _rmsnorm_with_inv(
                x_cross_in, self.get_weight(lp + "cross_norm.weight", overlay=overlay), cfg.rms_norm_eps, out_dtype=dt
            )
            xc64 = np.asarray(x_cross_norm, dtype=np.float64)
            w_cq = np.asarray(self.get_weight(lp + "cross_attention.q_proj.weight", overlay=overlay), dtype=np.float64)
            w_ck = np.asarray(self.get_weight(lp + "cross_attention.k_proj.weight", overlay=overlay), dtype=np.float64)
            w_cv = np.asarray(self.get_weight(lp + "cross_attention.v_proj.weight", overlay=overlay), dtype=np.float64)
            h_ckv = w_ck.shape[0] // hd
            if h_q % h_ckv != 0:
                raise ValueError(f"cross_attention k_proj heads={h_ckv} does not divide dec_q_heads={h_q}")
            cross_group = h_q // h_ckv

            cross_q_raw = (xc64 @ w_cq.T).reshape(t_dec, h_q, hd).transpose(1, 0, 2).astype(dt)
            cross_k_raw = (enc64 @ w_ck.T).reshape(t_enc, h_ckv, hd).transpose(1, 0, 2).astype(dt)
            cross_v = (enc64 @ w_cv.T).reshape(t_enc, h_ckv, hd).transpose(1, 0, 2).astype(dt)

            cross_q_normed, _ = _rmsnorm_with_inv(
                cross_q_raw,
                self.get_weight(lp + "cross_attention.q_norm.weight", overlay=overlay),
                cfg.rms_norm_eps,
                out_dtype=dt,
            )
            cross_k_normed, _ = _rmsnorm_with_inv(
                cross_k_raw,
                self.get_weight(lp + "cross_attention.k_norm.weight", overlay=overlay),
                cfg.rms_norm_eps,
                out_dtype=dt,
            )
            ck_exp = (
                np.repeat(np.asarray(cross_k_normed, dtype=np.float64), cross_group, axis=0)
                if cross_group > 1
                else np.asarray(cross_k_normed, dtype=np.float64)
            )
            cv_exp = (
                np.repeat(np.asarray(cross_v, dtype=np.float64), cross_group, axis=0)
                if cross_group > 1
                else np.asarray(cross_v, dtype=np.float64)
            )
            c_scores = (np.asarray(cross_q_normed, dtype=np.float64) * inv_sqrt_hd) @ ck_exp.transpose(0, 2, 1)
            p_cross64 = _softmax_last_f64(c_scores)
            ctx_cross64 = p_cross64 @ cv_exp  # [H_q, T_dec, hd]

            w_co = np.asarray(self.get_weight(lp + "cross_attention.o_proj.weight", overlay=overlay), dtype=np.float64)
            c_delta_layer = ctx_cross64 @ w_co.reshape(cfg.dec_hidden, h_q, hd).transpose(1, 2, 0)
            if has_patch:
                assert patch is not None
                for (p_layer, p_head, pos), vec in patch.cross_head_deltas.items():
                    if p_layer == l_idx:
                        c_delta_layer[p_head, pos] = np.asarray(vec, dtype=np.float64)
            cross_deltas[l_idx] = c_delta_layer.astype(dt)
            cross_attn_probs[l_idx] = p_cross64.astype(dt)
            h_after_cross = (np.asarray(x_cross_in, dtype=np.float64) + np.sum(c_delta_layer, axis=0)).astype(dt)

            # c) SwiGLU FFN
            x_ffn_in = h_after_cross
            x_ffn_norm, inv_rms_ffn = _rmsnorm_with_inv(
                x_ffn_in, self.get_weight(lp + "ffn_norm.weight", overlay=overlay), cfg.rms_norm_eps, out_dtype=dt
            )
            xf64 = np.asarray(x_ffn_norm, dtype=np.float64)
            w_gate = np.asarray(self.get_weight(lp + "ffn.gate_proj.weight", overlay=overlay), dtype=np.float64)
            w_up = np.asarray(self.get_weight(lp + "ffn.up_proj.weight", overlay=overlay), dtype=np.float64)
            w_down = np.asarray(self.get_weight(lp + "ffn.down_proj.weight", overlay=overlay), dtype=np.float64)
            ffn_gate64 = xf64 @ w_gate.T
            ffn_up64 = xf64 @ w_up.T
            ffn_silu64 = _silu_f64(ffn_gate64)
            ffn_delta64 = (ffn_silu64 * ffn_up64) @ w_down.T
            if has_patch:
                assert patch is not None
                for (p_layer, pos), vec in patch.ffn_deltas.items():
                    if p_layer == l_idx:
                        ffn_delta64[pos] = np.asarray(vec, dtype=np.float64)
            ffn_deltas[l_idx] = ffn_delta64.astype(dt)
            h = (np.asarray(x_ffn_in, dtype=np.float64) + ffn_delta64).astype(dt)
            hidden_states[l_idx + 1] = h

            caches.append(
                DecoderLayerCache(
                    x_self_in=x_self_in,
                    x_self_norm=x_self_norm,
                    inv_rms_self=inv_rms_self,
                    self_q_raw=self_q_raw,
                    self_k_raw=self_k_raw,
                    self_v=self_v,
                    self_q_normed=self_q_normed,
                    self_k_normed=self_k_normed,
                    self_q_rope=self_q_rope,
                    self_k_rope=self_k_rope,
                    self_attn_probs=p_self64.astype(dt),
                    self_ctx=ctx_self64.astype(dt),
                    x_cross_in=x_cross_in,
                    x_cross_norm=x_cross_norm,
                    inv_rms_cross=inv_rms_cross,
                    cross_q_raw=cross_q_raw,
                    cross_k_raw=cross_k_raw,
                    cross_v=cross_v,
                    cross_q_normed=cross_q_normed,
                    cross_k_normed=cross_k_normed,
                    cross_attn_probs=p_cross64.astype(dt),
                    cross_ctx=ctx_cross64.astype(dt),
                    x_ffn_in=x_ffn_in,
                    x_ffn_norm=x_ffn_norm,
                    inv_rms_ffn=inv_rms_ffn,
                    ffn_gate=ffn_gate64.astype(dt),
                    ffn_up=ffn_up64.astype(dt),
                    ffn_silu_gate=ffn_silu64.astype(dt),
                )
            )

        if has_patch:
            assert patch is not None
            for (p_layer, pos), vec in patch.hidden_states.items():
                if p_layer == cfg.dec_layers:
                    h[pos] = np.asarray(vec, dtype=dt)
            hidden_states[cfg.dec_layers] = h

        final_normed, _ = _rmsnorm_with_inv(h, self.final_norm_weight(overlay=overlay), cfg.rms_norm_eps, out_dtype=dt)
        logits = (np.asarray(final_normed, dtype=np.float64) @ np.asarray(emb_w, dtype=np.float64).T).astype(dt)
        return DecoderForwardTrace(
            token_ids=tok_tuple,
            prompt_len=int(prompt_len),
            hidden_states=hidden_states,
            final_normed=final_normed,
            logits=logits,
            self_deltas=self_deltas,
            cross_deltas=cross_deltas,
            ffn_deltas=ffn_deltas,
            self_attn_probs=self_attn_probs,
            cross_attn_probs=cross_attn_probs,
            layer_caches=tuple(caches),
        )

    def decode_greedy(
        self,
        enc_bridged: np.ndarray,
        prompt: PromptSpec | Sequence[int],
        *,
        max_new_tokens: int = 128,
        overlay: WeightOverlay | None = None,
        patch: ActivationPatch | None = None,
    ) -> tuple[list[int], str, DecoderForwardTrace]:
        """Greedy autoregressive decoding using KV cache (or full forward when `patch` is active).

        On immediate step-0 EOS/nospeech, `generated_ids` is `[]` and `full_trace.token_ids` is the prompt
        `[p0..p5]` so step-0 logits and margins are always captured.
        """
        self._validate_overlay(overlay)
        if max_new_tokens < 0:
            raise ValueError(f"max_new_tokens must be >= 0, got {max_new_tokens}")

        cfg = self.cfg
        dt = self.compute_dtype
        enc = np.asarray(enc_bridged, dtype=dt)
        if enc.ndim != 2 or enc.shape[0] < 1 or enc.shape[1] != cfg.dec_hidden:
            raise ValueError(f"Expected enc_bridged [T_enc, {cfg.dec_hidden}], got {enc.shape}")
        if not np.all(np.isfinite(enc)):
            raise ValueError("enc_bridged contains non-finite values")
        t_enc = enc.shape[0]

        prompt_ids = (
            self.tokenizer.build_prompt_ids(prompt)
            if isinstance(prompt, PromptSpec)
            else [int(t) for t in prompt]
        )
        prompt_len = len(prompt_ids)
        if max_new_tokens == 0:
            trace = self.forward_decoder(prompt_ids, enc, prompt_len=prompt_len, overlay=overlay, patch=patch)
            return [], "", trace

        stop_ids = {self.tokenizer.eos_id, self.tokenizer.nospeech_id}
        has_patch = patch is not None and not patch.is_empty()
        if has_patch:
            assert patch is not None
            patch.validate_against(self._decoder_spec(), t_dec=None, t_enc=t_enc)

            def _slice_patch(cur_len: int) -> ActivationPatch:
                return ActivationPatch(
                    hidden_states={k: v for k, v in patch.hidden_states.items() if k[1] < cur_len},
                    self_head_deltas={k: v for k, v in patch.self_head_deltas.items() if k[2] < cur_len},
                    cross_head_deltas={k: v for k, v in patch.cross_head_deltas.items() if k[2] < cur_len},
                    ffn_deltas={k: v for k, v in patch.ffn_deltas.items() if k[1] < cur_len},
                    enc_bridged=dict(patch.enc_bridged),
                )

            cur_ids = list(prompt_ids)
            generated_p: list[int] = []
            trace_p = self.forward_decoder(
                cur_ids, enc, prompt_len=prompt_len, overlay=overlay, patch=_slice_patch(len(cur_ids))
            )
            if not np.all(np.isfinite(trace_p.logits[-1])):
                raise ValueError("decode_greedy produced non-finite logits")
            nxt_p = int(np.argmax(trace_p.logits[-1]))
            while nxt_p not in stop_ids and len(generated_p) < max_new_tokens:
                generated_p.append(nxt_p)
                cur_ids.append(nxt_p)
                if len(generated_p) >= max_new_tokens:
                    break
                trace_p = self.forward_decoder(
                    cur_ids, enc, prompt_len=prompt_len, overlay=overlay, patch=_slice_patch(len(cur_ids))
                )
                if not np.all(np.isfinite(trace_p.logits[-1])):
                    raise ValueError("decode_greedy produced non-finite logits")
                nxt_p = int(np.argmax(trace_p.logits[-1]))

            final_trace = self.forward_decoder(
                prompt_ids + generated_p,
                enc,
                prompt_len=prompt_len,
                overlay=overlay,
                patch=_slice_patch(prompt_len + len(generated_p)),
            )
            return generated_p, self.tokenizer.decode(generated_p, skip_special=True), final_trace

        h_q = cfg.dec_q_heads
        h_kv = cfg.dec_kv_heads
        hd = cfg.dec_head_dim
        gqa_group = h_q // h_kv
        inv_sqrt_hd = 1.0 / math.sqrt(hd)

        emb_w64 = np.asarray(self.unembed_matrix(overlay=overlay), dtype=np.float64)
        final_norm_w = self.final_norm_weight(overlay=overlay)
        enc64 = np.asarray(enc, dtype=np.float64)

        # Precompute layer weights and cross-attention K/V once across all autoregressive steps.
        layer_w: list[dict[str, np.ndarray]] = []
        cross_kv_cache: list[tuple[np.ndarray, np.ndarray]] = []
        for l_idx in range(cfg.dec_layers):
            lp = f"{_DEC_LAYER_PREFIX}{l_idx}."
            def _w64(suffix: str, _lp: str = lp) -> np.ndarray:
                return np.asarray(self.get_weight(_lp + suffix, overlay=overlay), dtype=np.float64)

            lw = {
                "self_norm": self.get_weight(lp + "self_norm.weight", overlay=overlay),
                "sq": _w64("self_attention.q_proj.weight"),
                "sk": _w64("self_attention.k_proj.weight"),
                "sv": _w64("self_attention.v_proj.weight"),
                "sqn": self.get_weight(lp + "self_attention.q_norm.weight", overlay=overlay),
                "skn": self.get_weight(lp + "self_attention.k_norm.weight", overlay=overlay),
                "so": _w64("self_attention.o_proj.weight"),
                "cross_norm": self.get_weight(lp + "cross_norm.weight", overlay=overlay),
                "cq": _w64("cross_attention.q_proj.weight"),
                "cqn": self.get_weight(lp + "cross_attention.q_norm.weight", overlay=overlay),
                "co": _w64("cross_attention.o_proj.weight"),
                "ffn_norm": self.get_weight(lp + "ffn_norm.weight", overlay=overlay),
                "gate": _w64("ffn.gate_proj.weight"),
                "up": _w64("ffn.up_proj.weight"),
                "down": _w64("ffn.down_proj.weight"),
            }
            w_ck = np.asarray(self.get_weight(lp + "cross_attention.k_proj.weight", overlay=overlay), dtype=np.float64)
            w_cv = np.asarray(self.get_weight(lp + "cross_attention.v_proj.weight", overlay=overlay), dtype=np.float64)
            w_ckn = self.get_weight(lp + "cross_attention.k_norm.weight", overlay=overlay)
            h_ckv = w_ck.shape[0] // hd
            cross_group = h_q // h_ckv
            ck_raw = (enc64 @ w_ck.T).reshape(t_enc, h_ckv, hd).transpose(1, 0, 2).astype(dt)
            cv_raw = (enc64 @ w_cv.T).reshape(t_enc, h_ckv, hd).transpose(1, 0, 2)
            ck_normed, _ = _rmsnorm_with_inv(ck_raw, w_ckn, cfg.rms_norm_eps, out_dtype=dt)
            ck_exp = (
                np.repeat(np.asarray(ck_normed, dtype=np.float64), cross_group, axis=0)
                if cross_group > 1
                else np.asarray(ck_normed, dtype=np.float64)
            )
            cv_exp = np.repeat(cv_raw, cross_group, axis=0) if cross_group > 1 else cv_raw
            layer_w.append(lw)
            cross_kv_cache.append((ck_exp, cv_exp))

        max_total = prompt_len + max_new_tokens
        self_k_cache = np.empty((cfg.dec_layers, h_kv, max_total, hd), dtype=np.float64)
        self_v_cache = np.empty((cfg.dec_layers, h_kv, max_total, hd), dtype=np.float64)

        def run_span(span_ids: Sequence[int], pos_offset: int) -> int:
            s_len = len(span_ids)
            h = emb_w64[list(span_ids)].astype(dt, copy=True)
            total_len = pos_offset + s_len
            for l_idx in range(cfg.dec_layers):
                lw = layer_w[l_idx]
                ck_exp, cv_exp = cross_kv_cache[l_idx]

                # Self-attention
                xs, _ = _rmsnorm_with_inv(h, lw["self_norm"], cfg.rms_norm_eps, out_dtype=dt)
                xs64 = np.asarray(xs, dtype=np.float64)
                q_raw = (xs64 @ lw["sq"].T).reshape(s_len, h_q, hd).transpose(1, 0, 2).astype(dt)
                k_raw = (xs64 @ lw["sk"].T).reshape(s_len, h_kv, hd).transpose(1, 0, 2).astype(dt)
                v_new = (xs64 @ lw["sv"].T).reshape(s_len, h_kv, hd).transpose(1, 0, 2)
                qn, _ = _rmsnorm_with_inv(q_raw, lw["sqn"], cfg.rms_norm_eps, out_dtype=dt)
                kn, _ = _rmsnorm_with_inv(k_raw, lw["skn"], cfg.rms_norm_eps, out_dtype=dt)
                qr = np.asarray(
                    _apply_rope_1d_typed(qn, theta=cfg.rope_theta, offset=pos_offset, out_dtype=dt), dtype=np.float64
                )
                kr = np.asarray(
                    _apply_rope_1d_typed(kn, theta=cfg.rope_theta, offset=pos_offset, out_dtype=dt), dtype=np.float64
                )
                self_k_cache[l_idx, :, pos_offset:total_len, :] = kr
                self_v_cache[l_idx, :, pos_offset:total_len, :] = v_new
                k_all = np.repeat(self_k_cache[l_idx, :, :total_len, :], gqa_group, axis=0)
                v_all = np.repeat(self_v_cache[l_idx, :, :total_len, :], gqa_group, axis=0)
                scores = (qr * inv_sqrt_hd) @ k_all.transpose(0, 2, 1)
                if s_len > 1:
                    q_pos = np.arange(pos_offset, total_len)[:, None]
                    k_pos = np.arange(total_len)[None, :]
                    scores = np.where(k_pos > q_pos, -np.inf, scores)
                p_self = _softmax_last_f64(scores)
                ctx_s = (p_self @ v_all).transpose(1, 0, 2).reshape(s_len, cfg.dec_hidden)
                h = (np.asarray(h, dtype=np.float64) + ctx_s @ lw["so"].T).astype(dt)

                # Cross-attention
                xc, _ = _rmsnorm_with_inv(h, lw["cross_norm"], cfg.rms_norm_eps, out_dtype=dt)
                cq_raw = (
                    (np.asarray(xc, dtype=np.float64) @ lw["cq"].T)
                    .reshape(s_len, h_q, hd)
                    .transpose(1, 0, 2)
                    .astype(dt)
                )
                cqn, _ = _rmsnorm_with_inv(cq_raw, lw["cqn"], cfg.rms_norm_eps, out_dtype=dt)
                c_scores = (np.asarray(cqn, dtype=np.float64) * inv_sqrt_hd) @ ck_exp.transpose(0, 2, 1)
                p_cross = _softmax_last_f64(c_scores)
                ctx_c = (p_cross @ cv_exp).transpose(1, 0, 2).reshape(s_len, cfg.dec_hidden)
                h = (np.asarray(h, dtype=np.float64) + ctx_c @ lw["co"].T).astype(dt)

                # SwiGLU FFN
                xf, _ = _rmsnorm_with_inv(h, lw["ffn_norm"], cfg.rms_norm_eps, out_dtype=dt)
                xf64 = np.asarray(xf, dtype=np.float64)
                ffn_out = (_silu_f64(xf64 @ lw["gate"].T) * (xf64 @ lw["up"].T)) @ lw["down"].T
                h = (np.asarray(h, dtype=np.float64) + ffn_out).astype(dt)

            fn_last, _ = _rmsnorm_with_inv(h[-1:], final_norm_w, cfg.rms_norm_eps, out_dtype=dt)
            logits_last = np.asarray(fn_last, dtype=np.float64) @ emb_w64.T
            if not np.all(np.isfinite(logits_last)):
                raise ValueError("decode_greedy produced non-finite logits")
            return int(np.argmax(logits_last[0]))

        generated: list[int] = []
        nxt = run_span(prompt_ids, 0)
        pos = prompt_len
        while nxt not in stop_ids and len(generated) < max_new_tokens:
            generated.append(nxt)
            if len(generated) >= max_new_tokens:
                break
            nxt = run_span([nxt], pos)
            pos += 1

        trace = self.forward_decoder(prompt_ids + generated, enc, prompt_len=prompt_len, overlay=overlay)
        text = self.tokenizer.decode(generated, skip_special=True)
        return generated, text, trace

    def decoder_vjp(
        self,
        trace: DecoderForwardTrace,
        enc_bridged: np.ndarray,
        cotangent_h_final: np.ndarray,
        *,
        overlay: WeightOverlay | None = None,
        compute_enc_grad: bool = True,
        return_subblock_grads: bool = False,
        accumulate_fp64: bool = False,
    ) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, SubblockCotangents]:
        """Exact analytical VJP backpropagating `cotangent_h_final` through all decoder layers.

        Supports 2D `[T_dec, D_dec]` (B=1, squeezed outputs) or 3D `[B, T_dec, D_dec]` batched cotangents.
        Returns `(grad_h_layers, grad_enc_bridged)` or, when `return_subblock_grads=True`,
        `(grad_h_layers, grad_enc_bridged, SubblockCotangents)` containing exact intra-layer cotangents
        immediately after self-attention, cross-attention, and FFN. When `accumulate_fp64=True`, runs all
        backprop GEMMs and accumulations in FP64 even when `self.compute_dtype == np.float32`.
        """
        self._validate_overlay(overlay)
        cfg = self.cfg
        t_dec = len(trace.token_ids)
        d_dec = cfg.dec_hidden
        h_q = cfg.dec_q_heads
        h_kv = cfg.dec_kv_heads
        hd = cfg.dec_head_dim
        gqa_group = h_q // h_kv
        inv_sqrt_hd = 1.0 / math.sqrt(hd)

        if len(trace.layer_caches) != cfg.dec_layers:
            raise ValueError(f"Trace layer_caches length {len(trace.layer_caches)} != dec_layers={cfg.dec_layers}")
        enc = np.asarray(enc_bridged, dtype=self.compute_dtype)
        if enc.ndim != 2 or enc.shape[0] < 1 or enc.shape[1] != d_dec:
            raise ValueError(f"Expected enc_bridged [T_enc, {d_dec}], got {enc.shape}")
        t_enc = enc.shape[0]

        work_dt = np.float64 if (accumulate_fp64 or self.compute_dtype == np.float64) else np.float32
        cot = np.asarray(cotangent_h_final, dtype=work_dt)
        if not np.all(np.isfinite(cot)):
            raise ValueError("cotangent_h_final contains non-finite values")
        squeezed = False
        if cot.ndim == 2:
            if cot.shape != (t_dec, d_dec):
                raise ValueError(f"Expected 2D cotangent_h_final {(t_dec, d_dec)}, got {cot.shape}")
            cot = cot[None, :, :]
            squeezed = True
        elif cot.ndim == 3:
            if cot.shape[1:] != (t_dec, d_dec):
                raise ValueError(f"Expected 3D cotangent_h_final [B, {t_dec}, {d_dec}], got {cot.shape}")
        else:
            raise ValueError(f"cotangent_h_final must be 2D or 3D, got shape {cot.shape}")

        batch = cot.shape[0]
        out_dtype = (
            np.float64
            if accumulate_fp64
            else np.result_type(self.compute_dtype, np.asarray(cotangent_h_final).dtype)
        )
        grad_h_layers = np.empty((batch, cfg.dec_layers + 1, t_dec, d_dec), dtype=work_dt)
        grad_enc_bridged = np.zeros((batch, t_enc, d_dec), dtype=work_dt)
        if return_subblock_grads:
            g_after_self = np.empty((batch, cfg.dec_layers, t_dec, d_dec), dtype=work_dt)
            g_after_cross = np.empty((batch, cfg.dec_layers, t_dec, d_dec), dtype=work_dt)
            g_after_ffn = np.empty((batch, cfg.dec_layers, t_dec, d_dec), dtype=work_dt)
        else:
            g_after_self = g_after_cross = g_after_ffn = None

        g_h = cot.copy()
        grad_h_layers[:, cfg.dec_layers] = g_h

        for l_idx in range(cfg.dec_layers - 1, -1, -1):
            lp = f"{_DEC_LAYER_PREFIX}{l_idx}."
            cache = trace.layer_caches[l_idx]

            if g_after_ffn is not None:
                g_after_ffn[:, l_idx] = g_h

            # 1. SwiGLU FFN VJP
            w_down = np.asarray(self.get_weight(lp + "ffn.down_proj.weight", overlay=overlay), dtype=work_dt)
            w_gate = np.asarray(self.get_weight(lp + "ffn.gate_proj.weight", overlay=overlay), dtype=work_dt)
            w_up = np.asarray(self.get_weight(lp + "ffn.up_proj.weight", overlay=overlay), dtype=work_dt)
            w_ffn_norm = np.asarray(self.get_weight(lp + "ffn_norm.weight", overlay=overlay), dtype=np.float64)

            g_mid = g_h @ w_down  # [B, T_dec, D_ffn]
            gate64 = np.asarray(cache.ffn_gate, dtype=np.float64)
            sig64 = _sigmoid_f64(gate64)
            dsilu = (sig64 * (1.0 + gate64 * (1.0 - sig64))).astype(work_dt)
            up_w = np.asarray(cache.ffn_up, dtype=work_dt)
            silu_w = np.asarray(cache.ffn_silu_gate, dtype=work_dt)

            g_up = g_mid * silu_w[None, :, :]
            g_gate = g_mid * (up_w * dsilu)[None, :, :]
            g_x_ffn_norm = g_gate @ w_gate + g_up @ w_up
            g_x_ffn_in = rmsnorm_vjp(cache.x_ffn_in, w_ffn_norm, g_x_ffn_norm, cfg.rms_norm_eps).astype(work_dt)
            g_h = g_h + g_x_ffn_in

            if g_after_cross is not None:
                g_after_cross[:, l_idx] = g_h

            # 2. Cross-Attention VJP (wrt h_after_self, and optionally enc_bridged)
            w_co = np.asarray(self.get_weight(lp + "cross_attention.o_proj.weight", overlay=overlay), dtype=work_dt)
            w_cq = np.asarray(self.get_weight(lp + "cross_attention.q_proj.weight", overlay=overlay), dtype=work_dt)
            w_cqn = np.asarray(self.get_weight(lp + "cross_attention.q_norm.weight", overlay=overlay), dtype=np.float64)
            w_cross_norm = np.asarray(self.get_weight(lp + "cross_norm.weight", overlay=overlay), dtype=np.float64)

            p_cross = np.asarray(cache.cross_attn_probs, dtype=work_dt)  # [H_q, T_dec, T_enc]
            ck_n = np.asarray(cache.cross_k_normed, dtype=work_dt)  # [H_ckv, T_enc, hd]
            cv = np.asarray(cache.cross_v, dtype=work_dt)  # [H_ckv, T_enc, hd]
            h_ckv = ck_n.shape[0]
            cross_group = h_q // h_ckv
            ck_exp = np.repeat(ck_n, cross_group, axis=0) if cross_group > 1 else ck_n
            cv_exp = np.repeat(cv, cross_group, axis=0) if cross_group > 1 else cv

            g_ctx_c = (g_h @ w_co).reshape(batch, t_dec, h_q, hd).transpose(0, 2, 1, 3)  # [B, H_q, T_dec, hd]
            g_p_cross = g_ctx_c @ cv_exp.transpose(0, 2, 1)  # [B, H_q, T_dec, T_enc]
            dot_gp_p_c = np.sum(g_p_cross * p_cross[None, :, :, :], axis=-1, keepdims=True)
            g_s_cross = p_cross[None, :, :, :] * (g_p_cross - dot_gp_p_c)

            g_cq_n = (g_s_cross @ ck_exp) * work_dt(inv_sqrt_hd)  # [B, H_q, T_dec, hd]
            g_cq_raw = rmsnorm_vjp(cache.cross_q_raw, w_cqn, g_cq_n, cfg.rms_norm_eps).astype(work_dt)
            g_cq_flat = g_cq_raw.transpose(0, 2, 1, 3).reshape(batch, t_dec, h_q * hd)
            g_x_cross_norm = g_cq_flat @ w_cq
            g_x_cross_in = rmsnorm_vjp(cache.x_cross_in, w_cross_norm, g_x_cross_norm, cfg.rms_norm_eps).astype(work_dt)

            if compute_enc_grad:
                w_ck = np.asarray(self.get_weight(lp + "cross_attention.k_proj.weight", overlay=overlay), dtype=work_dt)
                w_cv = np.asarray(self.get_weight(lp + "cross_attention.v_proj.weight", overlay=overlay), dtype=work_dt)
                w_ckn = np.asarray(
                    self.get_weight(lp + "cross_attention.k_norm.weight", overlay=overlay), dtype=np.float64
                )
                cq_n = np.asarray(cache.cross_q_normed, dtype=work_dt)  # [H_q, T_dec, hd]
                g_cv_exp = p_cross.transpose(0, 2, 1) @ g_ctx_c  # [B, H_q, T_enc, hd]
                g_ck_exp = (g_s_cross.transpose(0, 1, 3, 2) @ cq_n) * work_dt(inv_sqrt_hd)  # [B, H_q, T_enc, hd]
                if cross_group > 1:
                    g_ck_n = g_ck_exp.reshape(batch, h_ckv, cross_group, t_enc, hd).sum(axis=2)
                    g_cv = g_cv_exp.reshape(batch, h_ckv, cross_group, t_enc, hd).sum(axis=2)
                else:
                    g_ck_n = g_ck_exp
                    g_cv = g_cv_exp
                g_ck_raw = rmsnorm_vjp(cache.cross_k_raw, w_ckn, g_ck_n, cfg.rms_norm_eps).astype(work_dt)
                g_ck_flat = g_ck_raw.transpose(0, 2, 1, 3).reshape(batch, t_enc, h_ckv * hd)
                g_cv_flat = g_cv.transpose(0, 2, 1, 3).reshape(batch, t_enc, h_ckv * hd)
                grad_enc_bridged += g_ck_flat @ w_ck + g_cv_flat @ w_cv

            g_h = g_h + g_x_cross_in

            if g_after_self is not None:
                g_after_self[:, l_idx] = g_h

            # 3. Causal GQA Self-Attention VJP (QK-RMSNorm + 1D RoPE)
            w_so = np.asarray(self.get_weight(lp + "self_attention.o_proj.weight", overlay=overlay), dtype=work_dt)
            w_sq = np.asarray(self.get_weight(lp + "self_attention.q_proj.weight", overlay=overlay), dtype=work_dt)
            w_sk = np.asarray(self.get_weight(lp + "self_attention.k_proj.weight", overlay=overlay), dtype=work_dt)
            w_sv = np.asarray(self.get_weight(lp + "self_attention.v_proj.weight", overlay=overlay), dtype=work_dt)
            w_sqn = np.asarray(self.get_weight(lp + "self_attention.q_norm.weight", overlay=overlay), dtype=np.float64)
            w_skn = np.asarray(self.get_weight(lp + "self_attention.k_norm.weight", overlay=overlay), dtype=np.float64)
            w_self_norm = np.asarray(self.get_weight(lp + "self_norm.weight", overlay=overlay), dtype=np.float64)

            p_self = np.asarray(cache.self_attn_probs, dtype=work_dt)  # [H_q, T_dec, T_dec]
            sq_r = np.asarray(cache.self_q_rope, dtype=work_dt)  # [H_q, T_dec, hd]
            sk_r = np.asarray(cache.self_k_rope, dtype=work_dt)  # [H_kv, T_dec, hd]
            sv = np.asarray(cache.self_v, dtype=work_dt)  # [H_kv, T_dec, hd]
            sk_exp = np.repeat(sk_r, gqa_group, axis=0)
            sv_exp = np.repeat(sv, gqa_group, axis=0)

            g_ctx_s = (g_h @ w_so).reshape(batch, t_dec, h_q, hd).transpose(0, 2, 1, 3)  # [B, H_q, T_dec, hd]
            g_p_self = g_ctx_s @ sv_exp.transpose(0, 2, 1)  # [B, H_q, T_dec, T_dec]
            g_sv_exp = p_self.transpose(0, 2, 1) @ g_ctx_s  # [B, H_q, T_dec, hd]
            dot_gp_p_s = np.sum(g_p_self * p_self[None, :, :, :], axis=-1, keepdims=True)
            g_s_self = p_self[None, :, :, :] * (g_p_self - dot_gp_p_s)

            g_sq_r = (g_s_self @ sk_exp) * work_dt(inv_sqrt_hd)
            g_sk_exp = (g_s_self.transpose(0, 1, 3, 2) @ sq_r) * work_dt(inv_sqrt_hd)
            g_sk_r = g_sk_exp.reshape(batch, h_kv, gqa_group, t_dec, hd).sum(axis=2)
            g_sv = g_sv_exp.reshape(batch, h_kv, gqa_group, t_dec, hd).sum(axis=2)

            g_sq_n = apply_rope_1d_vjp(g_sq_r, theta=cfg.rope_theta, offset=0)
            g_sk_n = apply_rope_1d_vjp(g_sk_r, theta=cfg.rope_theta, offset=0)

            g_sq_raw = rmsnorm_vjp(cache.self_q_raw, w_sqn, g_sq_n, cfg.rms_norm_eps).astype(work_dt)
            g_sk_raw = rmsnorm_vjp(cache.self_k_raw, w_skn, g_sk_n, cfg.rms_norm_eps).astype(work_dt)

            g_sq_flat = g_sq_raw.transpose(0, 2, 1, 3).reshape(batch, t_dec, h_q * hd)
            g_sk_flat = g_sk_raw.transpose(0, 2, 1, 3).reshape(batch, t_dec, h_kv * hd)
            g_sv_flat = g_sv.transpose(0, 2, 1, 3).reshape(batch, t_dec, h_kv * hd)

            g_x_self_norm = g_sq_flat @ w_sq + g_sk_flat @ w_sk + g_sv_flat @ w_sv
            g_x_self_in = rmsnorm_vjp(cache.x_self_in, w_self_norm, g_x_self_norm, cfg.rms_norm_eps).astype(work_dt)
            g_h = g_h + g_x_self_in
            grad_h_layers[:, l_idx] = g_h

        grad_h_out = grad_h_layers.astype(out_dtype)
        grad_enc_out = grad_enc_bridged.astype(out_dtype)
        if return_subblock_grads:
            assert g_after_self is not None and g_after_cross is not None and g_after_ffn is not None
            as_out = g_after_self.astype(out_dtype)
            ac_out = g_after_cross.astype(out_dtype)
            af_out = g_after_ffn.astype(out_dtype)
            if squeezed:
                sub = SubblockCotangents(after_self=as_out[0], after_cross=ac_out[0], after_ffn=af_out[0])
                return grad_h_out[0], grad_enc_out[0], sub
            sub = SubblockCotangents(after_self=as_out, after_cross=ac_out, after_ffn=af_out)
            return grad_h_out, grad_enc_out, sub
        if squeezed:
            return grad_h_out[0], grad_enc_out[0]
        return grad_h_out, grad_enc_out


__all__ = [
    "CohereReferenceModel",
    "CohereTokenizer",
    "DecoderForwardTrace",
    "DecoderLayerCache",
    "EncoderTrace",
    "TranscriptMode",
    "WeightOverlay",
    "apply_rope_1d_vjp",
    "rmsnorm_vjp",
]
