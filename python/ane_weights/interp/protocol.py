"""Model-agnostic ASR decoder interpretability protocol, patch specs, and FP64 math primitives."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np


def _validate_non_neg_int(val: Any, *, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise ValueError(f"{name} must be an integer >= 0, got {val!r}")
    out = int(val)
    if out < 0:
        raise ValueError(f"{name} must be >= 0, got {out}")
    return out


def _validate_pos_int(val: Any, *, name: str, minimum: int = 1) -> int:
    out = _validate_non_neg_int(val, name=name)
    if out < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {out}")
    return out


@dataclass(frozen=True)
class DecoderSpec:
    """Architecture-neutral shape specification for an autoregressive ASR decoder."""

    dec_layers: int
    dec_hidden: int
    dec_q_heads: int
    dec_head_dim: int
    dec_ffn: int
    dec_vocab: int
    model_family: str = "generic"

    def __post_init__(self) -> None:
        _validate_pos_int(self.dec_layers, name="dec_layers", minimum=1)
        _validate_pos_int(self.dec_hidden, name="dec_hidden", minimum=1)
        _validate_pos_int(self.dec_q_heads, name="dec_q_heads", minimum=1)
        _validate_pos_int(self.dec_head_dim, name="dec_head_dim", minimum=1)
        _validate_pos_int(self.dec_ffn, name="dec_ffn", minimum=1)
        _validate_pos_int(self.dec_vocab, name="dec_vocab", minimum=2)
        if not isinstance(self.model_family, str) or not self.model_family.strip():
            raise ValueError(f"model_family must be a non-empty string, got {self.model_family!r}")


@dataclass(frozen=True)
class SubblockCotangents:
    """Exact intra-layer residual-stream cotangents immediately after self-attn, cross-attn, and FFN.

    Expected shapes are `[L, T_dec, D_dec]` (unbatched) or `[B, L, T_dec, D_dec]` (batched).
    """

    after_self: np.ndarray
    after_cross: np.ndarray
    after_ffn: np.ndarray

    def __post_init__(self) -> None:
        arrays = (
            ("after_self", np.asarray(self.after_self)),
            ("after_cross", np.asarray(self.after_cross)),
            ("after_ffn", np.asarray(self.after_ffn)),
        )
        ref_shape = arrays[0][1].shape
        if arrays[0][1].ndim not in (3, 4):
            raise ValueError(
                f"SubblockCotangents arrays must be 3D [L, T, D] or 4D [B, L, T, D], got shape {ref_shape}"
            )
        for name, arr in arrays:
            if arr.shape != ref_shape:
                raise ValueError(f"SubblockCotangents.{name} shape {arr.shape} does not match {ref_shape}")
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"SubblockCotangents.{name} contains non-finite values")


@dataclass(frozen=True)
class ActivationPatch:
    """Clean/corrupted causal activation intervention specification across residual, subblock, and encoder sites."""

    hidden_states: dict[tuple[int, int], np.ndarray] = field(default_factory=dict)
    self_head_deltas: dict[tuple[int, int, int], np.ndarray] = field(default_factory=dict)
    cross_head_deltas: dict[tuple[int, int, int], np.ndarray] = field(default_factory=dict)
    ffn_deltas: dict[tuple[int, int], np.ndarray] = field(default_factory=dict)
    enc_bridged: dict[int, np.ndarray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for key, vec in self.hidden_states.items():
            if not isinstance(key, tuple) or len(key) != 2:
                raise ValueError(f"hidden_states key must be (layer_idx, pos), got {key!r}")
            _validate_non_neg_int(key[0], name="hidden_states layer_idx")
            _validate_non_neg_int(key[1], name="hidden_states pos")
            self._validate_vec(vec, label=f"hidden_states[{key!r}]")

        for field_name, mapping in (
            ("self_head_deltas", self.self_head_deltas),
            ("cross_head_deltas", self.cross_head_deltas),
        ):
            for key, vec in mapping.items():
                if not isinstance(key, tuple) or len(key) != 3:
                    raise ValueError(f"{field_name} key must be (layer_idx, head_idx, pos), got {key!r}")
                _validate_non_neg_int(key[0], name=f"{field_name} layer_idx")
                _validate_non_neg_int(key[1], name=f"{field_name} head_idx")
                _validate_non_neg_int(key[2], name=f"{field_name} pos")
                self._validate_vec(vec, label=f"{field_name}[{key!r}]")

        for key, vec in self.ffn_deltas.items():
            if not isinstance(key, tuple) or len(key) != 2:
                raise ValueError(f"ffn_deltas key must be (layer_idx, pos), got {key!r}")
            _validate_non_neg_int(key[0], name="ffn_deltas layer_idx")
            _validate_non_neg_int(key[1], name="ffn_deltas pos")
            self._validate_vec(vec, label=f"ffn_deltas[{key!r}]")

        for frame_idx, vec in self.enc_bridged.items():
            _validate_non_neg_int(frame_idx, name="enc_bridged frame_idx")
            self._validate_vec(vec, label=f"enc_bridged[{frame_idx!r}]")

    @staticmethod
    def _validate_vec(vec: np.ndarray, *, label: str) -> None:
        arr = np.asarray(vec, dtype=np.float64)
        if arr.ndim != 1 or arr.size == 0:
            raise ValueError(f"ActivationPatch.{label} must be a non-empty 1D vector, got shape {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"ActivationPatch.{label} contains non-finite values")

    def is_empty(self) -> bool:
        """Returns True iff no activation replacement entries are present."""
        return not (
            self.hidden_states
            or self.self_head_deltas
            or self.cross_head_deltas
            or self.ffn_deltas
            or self.enc_bridged
        )

    def validate_against(
        self,
        spec: DecoderSpec,
        *,
        t_dec: int | None = None,
        t_enc: int | None = None,
    ) -> None:
        """Strictly validates all patch keys and vector widths against `spec` and optional sequence lengths."""
        d_dec = spec.dec_hidden
        for (layer_idx, pos), vec in self.hidden_states.items():
            if not (0 <= layer_idx <= spec.dec_layers):
                raise ValueError(f"hidden_states layer_idx={layer_idx} out of bounds [0, {spec.dec_layers}]")
            if t_dec is not None and not (0 <= pos < t_dec):
                raise ValueError(f"hidden_states pos={pos} out of bounds [0, {t_dec})")
            if np.asarray(vec).shape != (d_dec,):
                raise ValueError(f"hidden_states[{(layer_idx, pos)}] shape {np.asarray(vec).shape} != {(d_dec,)}")

        for field_name, mapping in (
            ("self_head_deltas", self.self_head_deltas),
            ("cross_head_deltas", self.cross_head_deltas),
        ):
            for (layer_idx, head_idx, pos), vec in mapping.items():
                if not (0 <= layer_idx < spec.dec_layers):
                    raise ValueError(f"{field_name} layer_idx={layer_idx} out of bounds [0, {spec.dec_layers})")
                if not (0 <= head_idx < spec.dec_q_heads):
                    raise ValueError(f"{field_name} head_idx={head_idx} out of bounds [0, {spec.dec_q_heads})")
                if t_dec is not None and not (0 <= pos < t_dec):
                    raise ValueError(f"{field_name} pos={pos} out of bounds [0, {t_dec})")
                if np.asarray(vec).shape != (d_dec,):
                    raise ValueError(
                        f"{field_name}[{(layer_idx, head_idx, pos)}] shape {np.asarray(vec).shape} != {(d_dec,)}"
                    )

        for (layer_idx, pos), vec in self.ffn_deltas.items():
            if not (0 <= layer_idx < spec.dec_layers):
                raise ValueError(f"ffn_deltas layer_idx={layer_idx} out of bounds [0, {spec.dec_layers})")
            if t_dec is not None and not (0 <= pos < t_dec):
                raise ValueError(f"ffn_deltas pos={pos} out of bounds [0, {t_dec})")
            if np.asarray(vec).shape != (d_dec,):
                raise ValueError(f"ffn_deltas[{(layer_idx, pos)}] shape {np.asarray(vec).shape} != {(d_dec,)}")

        for frame_idx, vec in self.enc_bridged.items():
            if t_enc is not None and not (0 <= frame_idx < t_enc):
                raise ValueError(f"enc_bridged frame_idx={frame_idx} out of bounds [0, {t_enc})")
            if np.asarray(vec).shape != (d_dec,):
                raise ValueError(f"enc_bridged[{frame_idx}] shape {np.asarray(vec).shape} != {(d_dec,)}")


@runtime_checkable
class AsrDecoderAdapter(Protocol):
    """Model-agnostic contract bridging any encoder-decoder ASR model to `ane_weights.interp`."""

    @property
    def spec(self) -> DecoderSpec: ...

    @property
    def eos_id(self) -> int: ...

    def build_prompt_ids(self, prompt: Any) -> list[int]: ...

    def decode_tokens(self, token_ids: Sequence[int], *, skip_special: bool = True) -> str: ...

    def token_str(self, token_id: int) -> str: ...

    def silence_token_ids(self) -> frozenset[int]: ...

    def contrast_stop_id(self, logits: np.ndarray) -> int: ...

    def is_empty_output(self, gen_ids: Sequence[int], text: str, logits0: np.ndarray | None = None) -> bool: ...

    def encode(self, audio: np.ndarray, *, compute_aux: bool = False) -> Any: ...

    def forward_decoder(
        self,
        token_ids: Sequence[int],
        enc_bridged: np.ndarray,
        *,
        prompt_len: int,
        overlay: Any = None,
        patch: ActivationPatch | None = None,
    ) -> Any: ...

    def decode_greedy(
        self,
        enc_bridged: np.ndarray,
        prompt: Any,
        *,
        max_new_tokens: int = 128,
        overlay: Any = None,
        patch: ActivationPatch | None = None,
    ) -> tuple[list[int], str, Any]: ...

    def decoder_vjp(
        self,
        trace: Any,
        enc_bridged: np.ndarray,
        cotangent_h_final: np.ndarray,
        *,
        overlay: Any = None,
        compute_enc_grad: bool = True,
        return_subblock_grads: bool = False,
        accumulate_fp64: bool = False,
    ) -> Any: ...

    def project_to_logits(self, h_final: np.ndarray, *, overlay: Any = None) -> np.ndarray: ...

    def logit_diff_vjp(
        self,
        h_final: np.ndarray,
        target_id: int,
        contrast_id: int,
        *,
        overlay: Any = None,
    ) -> np.ndarray: ...

    def extract_linear_inputs(self, trace: Any, layer_idx: int, *, target: str = "ffn_down") -> np.ndarray: ...

    def get_weight(self, key: str, *, overlay: Any = None) -> np.ndarray: ...

    def ffn_down_key(self, layer_idx: int) -> str: ...

    def o_proj_key(self, kind: str, layer_idx: int) -> str: ...

    def make_overlay(
        self,
        *,
        head_scales: dict[tuple[str, int, int], float] | None = None,
        delta_weights: dict[str, np.ndarray] | None = None,
    ) -> Any: ...


def log_softmax_f64(logits: np.ndarray) -> np.ndarray:
    """Numerically stable FP64 log-softmax over the last axis (permits `-inf` causal masks; rejects NaN/+inf)."""
    x = np.asarray(logits, dtype=np.float64)
    if x.ndim < 1 or x.shape[-1] == 0:
        raise ValueError(f"log_softmax_f64 expects >=1D non-empty logits, got shape {x.shape}")
    if np.any(np.isnan(x)) or np.any(np.isposinf(x)):
        raise ValueError("log_softmax_f64 received NaN or +inf logits")
    m = np.max(x, axis=-1, keepdims=True)
    if not np.all(np.isfinite(m)):
        raise ValueError("log_softmax_f64 received a row with no finite logits")
    shifted = x - m
    lse = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    return shifted - lse


def softmax_f64(logits: np.ndarray) -> np.ndarray:
    """Numerically stable FP64 softmax over the last axis."""
    return np.exp(log_softmax_f64(logits))


def argmax_excluding_set(
    logits: np.ndarray,
    excluded: frozenset[int] | set[int] | Sequence[int],
) -> int:
    """Returns `argmax(logits)` excluding all token IDs in `excluded`, failing loudly if none remain."""
    arr = np.asarray(logits, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 2:
        raise ValueError(f"Expected 1D logits with vocab >= 2, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("argmax_excluding_set received non-finite logits")
    masked = arr.copy()
    for raw_tid in excluded:
        tid = int(raw_tid)
        if 0 <= tid < masked.size:
            masked[tid] = -np.inf
    if not np.any(np.isfinite(masked)):
        raise ValueError("All vocabulary indices were excluded in argmax_excluding_set")
    return int(np.argmax(masked))


def kl_divergence_from_logits_f64(logits_p: np.ndarray, logits_q: np.ndarray) -> float:
    """Computes exact FP64 `D_KL(softmax(logits_p) || softmax(logits_q))` (averaged over leading dims)."""
    p_arr = np.asarray(logits_p, dtype=np.float64)
    q_arr = np.asarray(logits_q, dtype=np.float64)
    if p_arr.shape != q_arr.shape:
        raise ValueError(f"kl_divergence_from_logits_f64 shape mismatch: {p_arr.shape} vs {q_arr.shape}")
    log_p = log_softmax_f64(p_arr)
    log_q = log_softmax_f64(q_arr)
    probs_p = np.exp(log_p)
    # Masked logits (-inf) give probs_p == 0 and log_p == -inf; mask log terms before subtraction
    # so 0 * (-inf - -inf) produces exact 0.0 without NaN or RuntimeWarning, while P > 0 & Q == 0 raises.
    support = probs_p > 0.0
    safe_log_p = np.where(support, log_p, 0.0)
    safe_log_q = np.where(support, log_q, 0.0)
    kl_per_pos = np.sum(np.where(support, probs_p * (safe_log_p - safe_log_q), 0.0), axis=-1)
    mean_kl = float(np.mean(kl_per_pos))
    if not math.isfinite(mean_kl):
        raise ValueError(f"Non-finite KL divergence: {mean_kl}")
    return max(0.0, mean_kl)


__all__ = [
    "ActivationPatch",
    "AsrDecoderAdapter",
    "DecoderSpec",
    "SubblockCotangents",
    "argmax_excluding_set",
    "kl_divergence_from_logits_f64",
    "log_softmax_f64",
    "softmax_f64",
]
