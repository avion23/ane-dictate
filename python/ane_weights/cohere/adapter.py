"""Cohere Transcribe 2.0 adapter implementing the model-agnostic `ane_weights.interp.AsrDecoderAdapter` contract."""

from __future__ import annotations

import inspect
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from ane_weights.cohere.reference import CohereReferenceModel, WeightOverlay, rmsnorm_vjp
from ane_weights.cohere.spec import PromptSpec, TranscriptMode
from ane_weights.interp.protocol import ActivationPatch, DecoderSpec

_DEC_LAYER_PREFIX = "transf_decoder._decoder.layers."
_DIRECT_FFN_MID_KEYS: tuple[str, ...] = (
    "ffn_swiglu",
    "ffn_mid",
    "ffn_act",
    "swiglu_mid",
    "swiglu_out",
    "down_in",
    "ffn_hidden",
)


def _silu_f64(x: np.ndarray) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    return x64 / (1.0 + np.exp(-np.clip(x64, -60.0, 60.0)))


def _rmsnorm_f64(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    w64 = np.asarray(weight, dtype=np.float64)
    ms = np.mean(x64 * x64, axis=-1, keepdims=True)
    return x64 / np.sqrt(ms + float(eps)) * w64


def _spec_from_cfg(cfg: Any) -> DecoderSpec:
    q_heads_raw = getattr(cfg, "dec_q_heads", None)
    if q_heads_raw is None:
        q_heads_raw = getattr(cfg, "dec_heads", None)
    if q_heads_raw is None:
        raise AttributeError("Model config exposes neither 'dec_q_heads' nor 'dec_heads'")
    dec_q_heads = int(q_heads_raw)
    dec_hidden = int(cfg.dec_hidden)
    head_dim_raw = getattr(cfg, "dec_head_dim", None)
    dec_head_dim = int(head_dim_raw) if head_dim_raw is not None else dec_hidden // dec_q_heads
    return DecoderSpec(
        dec_layers=int(cfg.dec_layers),
        dec_hidden=dec_hidden,
        dec_q_heads=dec_q_heads,
        dec_head_dim=dec_head_dim,
        dec_ffn=int(cfg.dec_ffn),
        dec_vocab=int(cfg.dec_vocab),
        model_family="cohere_asr_v2",
    )


def tokenizer_silence_ids(tokenizer: Any) -> frozenset[int]:
    """Dynamic vocab set of Cohere silence/termination tokens (`<|endoftext|>`, `<|nospeech|>`, `▁`)."""
    ids: set[int] = {int(tokenizer.eos_id)}
    for attr in ("nospeech_id", "space_prefix_id"):
        val = getattr(tokenizer, attr, -1)
        if isinstance(val, (int, np.integer)) and int(val) >= 0:
            ids.add(int(val))
    return frozenset(ids)


def tokenizer_contrast_stop_id(logits: np.ndarray, tokenizer: Any) -> int:
    """Selects the stronger silence-basin attractor (`<|endoftext|>` vs `▁`) for step-0 margin contrast.

    Cohere Transcribe 2.0 often terminates true silence via the 2-token basin `▁ -> <|endoftext|>`, so step-0
    margins contrast against `argmax({EOS, ▁})`. Callers pair this with `is_empty_output(gen_ids, text, ...)`
    so non-empty step-1 hallucinations (e.g. `['▁', '嗯.']`) and repeated `'▁'` loops are never masked.
    """
    arr = np.asarray(logits, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 2:
        raise ValueError(f"contrast_stop_id expects 1D logits with vocab >= 2, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("contrast_stop_id received non-finite logits")
    stop_eos = int(tokenizer.eos_id)
    spc_raw = getattr(tokenizer, "space_prefix_id", -1)
    if isinstance(spc_raw, (int, np.integer)):
        spc_idx = int(spc_raw)
        if 0 <= spc_idx < arr.size and float(arr[spc_idx]) > float(arr[stop_eos]):
            return spc_idx
    return stop_eos


def tokenizer_is_empty_output(
    gen_ids: Sequence[int],
    text: str,
    silence_ids: frozenset[int],
    logits0: np.ndarray | None = None,
    *,
    space_prefix_id: int | None = None,
) -> bool:
    """Returns True iff decoded output lies purely in Cohere's silence basin (`[]`, `['▁']`, `['▁', EOS]`).

    Always returns False when `text.strip()` is non-empty (so step-1 hallucinations like `['▁', '嗯.']` are
    always flagged) or when `'▁'` repeats without terminating.
    """
    if text.strip():
        return False
    int_ids = [int(tid) for tid in gen_ids]
    if any(tid not in silence_ids for tid in int_ids):
        return False
    if space_prefix_id is not None and space_prefix_id >= 0:
        if sum(1 for tid in int_ids if tid == int(space_prefix_id)) > 1:
            return False
    if not int_ids and logits0 is not None:
        arr = np.asarray(logits0, dtype=np.float64)
        if arr.ndim != 1 or arr.size == 0 or not np.all(np.isfinite(arr)):
            raise ValueError(f"is_empty_output received invalid logits0 with shape {arr.shape}")
        if int(np.argmax(arr)) not in silence_ids:
            return False
    return True


class CohereAsrAdapter:
    """Adapter bridging `CohereReferenceModel` (or structural equivalents) to `ane_weights.interp`."""

    def __init__(self, model: CohereReferenceModel | Any) -> None:
        self.model: Any = model
        self._spec: DecoderSpec = _spec_from_cfg(model.cfg)
        self._fwd_params = inspect.signature(model.forward_decoder).parameters
        self._greedy_params = inspect.signature(model.decode_greedy).parameters
        self._vjp_params = inspect.signature(model.decoder_vjp).parameters
        self._decode_params = inspect.signature(model.tokenizer.decode).parameters

    @property
    def spec(self) -> DecoderSpec:
        return self._spec

    @property
    def eos_id(self) -> int:
        return int(self.model.tokenizer.eos_id)

    @property
    def tokenizer(self) -> Any:
        return self.model.tokenizer

    @property
    def checkpoint_sha256(self) -> str:
        return str(getattr(self.model, "checkpoint_sha256", ""))

    def build_prompt_ids(self, prompt: Any) -> list[int]:
        """Builds Cohere prompt token IDs from `PromptSpec`, explicit token ID sequence, or `None` (clean auto)."""
        if prompt is None:
            resolved = PromptSpec(language=None, transcript_mode=TranscriptMode.CLEAN, punctuate=True)
            return list(self.model.tokenizer.build_prompt_ids(resolved))
        if isinstance(prompt, PromptSpec):
            return list(self.model.tokenizer.build_prompt_ids(prompt))
        if isinstance(prompt, Sequence) and not isinstance(prompt, (str, bytes)):
            ids = [int(t) for t in prompt]
            if not ids:
                raise ValueError("Prompt token ID sequence must be non-empty")
            return ids
        raise TypeError(
            f"Unsupported Cohere prompt type {type(prompt).__name__}; expected PromptSpec, Sequence[int], or None"
        )

    def decode_tokens(self, token_ids: Sequence[int], *, skip_special: bool = True) -> str:
        if "skip_special" in self._decode_params:
            return str(self.model.tokenizer.decode(token_ids, skip_special=skip_special))
        return str(self.model.tokenizer.decode(token_ids))

    def token_str(self, token_id: int) -> str:
        return str(self.model.tokenizer.id_to_token(int(token_id)))

    def silence_token_ids(self) -> frozenset[int]:
        """Dynamic vocab set of Cohere silence/termination tokens (`<|endoftext|>`, `<|nospeech|>`, `▁`)."""
        return tokenizer_silence_ids(self.model.tokenizer)

    def contrast_stop_id(self, logits: np.ndarray) -> int:
        """Selects the stronger silence-basin attractor (`<|endoftext|>` vs `▁`) for step-0 margin contrast."""
        return tokenizer_contrast_stop_id(logits, self.model.tokenizer)

    def is_empty_output(
        self,
        gen_ids: Sequence[int],
        text: str,
        logits0: np.ndarray | None = None,
    ) -> bool:
        """Returns True iff decoded output lies purely in Cohere's silence basin (`[]`, `['▁']`, `['▁', EOS]`)."""
        spc_raw = getattr(self.model.tokenizer, "space_prefix_id", -1)
        spc_id = int(spc_raw) if isinstance(spc_raw, (int, np.integer)) and int(spc_raw) >= 0 else None
        return tokenizer_is_empty_output(
            gen_ids,
            text,
            self.silence_token_ids(),
            logits0=logits0,
            space_prefix_id=spc_id,
        )

    def encode(self, audio: np.ndarray, *, compute_aux: bool = False) -> Any:
        return self.model.encode(audio, compute_aux=compute_aux)

    def forward_decoder(
        self,
        token_ids: Sequence[int],
        enc_bridged: np.ndarray,
        *,
        prompt_len: int,
        overlay: Any = None,
        patch: ActivationPatch | None = None,
    ) -> Any:
        kwargs: dict[str, Any] = {"prompt_len": int(prompt_len), "overlay": overlay}
        if patch is not None:
            if "patch" not in self._fwd_params:
                raise TypeError(f"{type(self.model).__name__}.forward_decoder does not support activation patching")
            kwargs["patch"] = patch
        elif "patch" in self._fwd_params:
            kwargs["patch"] = None
        return self.model.forward_decoder(token_ids, enc_bridged, **kwargs)

    def decode_greedy(
        self,
        enc_bridged: np.ndarray,
        prompt: Any,
        *,
        max_new_tokens: int = 128,
        overlay: Any = None,
        patch: ActivationPatch | None = None,
    ) -> tuple[list[int], str, Any]:
        resolved_prompt = (
            PromptSpec(language=None, transcript_mode=TranscriptMode.CLEAN, punctuate=True)
            if prompt is None
            else prompt
        )
        kwargs: dict[str, Any] = {"max_new_tokens": int(max_new_tokens), "overlay": overlay}
        if patch is not None:
            if "patch" not in self._greedy_params:
                raise TypeError(f"{type(self.model).__name__}.decode_greedy does not support activation patching")
            kwargs["patch"] = patch
        elif "patch" in self._greedy_params:
            kwargs["patch"] = None
        return self.model.decode_greedy(enc_bridged, resolved_prompt, **kwargs)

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
    ) -> Any:
        kwargs: dict[str, Any] = {"overlay": overlay}
        if "compute_enc_grad" in self._vjp_params:
            kwargs["compute_enc_grad"] = compute_enc_grad
        if "return_subblock_grads" in self._vjp_params:
            kwargs["return_subblock_grads"] = return_subblock_grads
        if "accumulate_fp64" in self._vjp_params:
            kwargs["accumulate_fp64"] = accumulate_fp64
        return self.model.decoder_vjp(trace, enc_bridged, cotangent_h_final, **kwargs)

    def project_to_logits(self, h_final: np.ndarray, *, overlay: Any = None) -> np.ndarray:
        """Projects final-layer residual state(s) `[..., D_dec]` through final RMSNorm + tied unembedding in FP64."""
        h64 = np.asarray(h_final, dtype=np.float64)
        if h64.ndim < 1 or h64.shape[-1] != self._spec.dec_hidden:
            raise ValueError(f"Expected h_final with trailing dim {self._spec.dec_hidden}, got shape {h64.shape}")
        if not np.all(np.isfinite(h64)):
            raise ValueError("project_to_logits received non-finite hidden states")
        w_u = np.asarray(self.model.unembed_matrix(overlay=overlay), dtype=np.float64)
        w_norm = np.asarray(self.model.final_norm_weight(overlay=overlay), dtype=np.float64)
        eps = float(self.model.cfg.rms_norm_eps)
        normed = _rmsnorm_f64(h64, w_norm, eps)
        return normed @ w_u.T

    def logit_diff_vjp(
        self,
        h_final: np.ndarray,
        target_id: int,
        contrast_id: int,
        *,
        overlay: Any = None,
    ) -> np.ndarray:
        """Exact FP64 cotangent `d(logit[target_id] - logit[contrast_id]) / dh_final` via `rmsnorm_vjp`."""
        h64 = np.asarray(h_final, dtype=np.float64)
        w_u = np.asarray(self.model.unembed_matrix(overlay=overlay), dtype=np.float64)
        w_norm = np.asarray(self.model.final_norm_weight(overlay=overlay), dtype=np.float64)
        eps = float(self.model.cfg.rms_norm_eps)
        t_id = int(target_id)
        c_id = int(contrast_id)
        if not (0 <= t_id < w_u.shape[0]) or not (0 <= c_id < w_u.shape[0]):
            raise IndexError(f"target_id={t_id}, contrast_id={c_id} out of vocab range [0, {w_u.shape[0]})")
        g_norm_out = w_u[t_id] - w_u[c_id]
        return rmsnorm_vjp(h64, w_norm, g_norm_out, eps)

    def extract_linear_inputs(self, trace: Any, layer_idx: int, *, target: str = "ffn_down") -> np.ndarray:
        """Strictly extracts exact linear-layer input activations from `trace.layer_caches[layer_idx]`.

        Fails loudly with `KeyError`/`ValueError` if caches are absent or incomplete — never silently falls back
        to residual-stream space.
        """
        idx = int(layer_idx)
        if not (0 <= idx < self._spec.dec_layers):
            raise ValueError(f"layer_idx={idx} out of bounds [0, {self._spec.dec_layers})")
        caches = getattr(trace, "layer_caches", None)
        if caches is None or idx >= len(caches) or caches[idx] is None:
            raise KeyError(f"Missing layer_caches[{idx}] on decoder trace for target={target!r}")
        cache = caches[idx]

        if target == "ffn_down":
            if isinstance(cache, Mapping):
                for key in _DIRECT_FFN_MID_KEYS:
                    if key in cache and cache[key] is not None:
                        return np.asarray(cache[key], dtype=np.float64)
                if cache.get("ffn_silu_gate") is not None and cache.get("ffn_up") is not None:
                    return np.asarray(cache["ffn_silu_gate"], dtype=np.float64) * np.asarray(
                        cache["ffn_up"], dtype=np.float64
                    )
                for g_key, u_key in (("ffn_gate", "ffn_up"), ("gate", "up")):
                    if cache.get(g_key) is not None and cache.get(u_key) is not None:
                        return _silu_f64(cache[g_key]) * np.asarray(cache[u_key], dtype=np.float64)
            else:
                silu_val = getattr(cache, "ffn_silu_gate", None)
                up_val = getattr(cache, "ffn_up", None)
                if silu_val is not None and up_val is not None:
                    return np.asarray(silu_val, dtype=np.float64) * np.asarray(up_val, dtype=np.float64)
                for key in _DIRECT_FFN_MID_KEYS:
                    val = getattr(cache, key, None)
                    if val is not None:
                        return np.asarray(val, dtype=np.float64)
                for g_key, u_key in (("ffn_gate", "ffn_up"), ("gate", "up")):
                    g_val = getattr(cache, g_key, None)
                    u_val = getattr(cache, u_key, None)
                    if g_val is not None and u_val is not None:
                        return _silu_f64(g_val) * np.asarray(u_val, dtype=np.float64)
            raise KeyError(f"layer_caches[{idx}] lacks SwiGLU down_proj inputs for target='ffn_down'")

        if target in ("self_o_proj", "cross_o_proj"):
            attr = "self_ctx" if target == "self_o_proj" else "cross_ctx"
            ctx = cache.get(attr) if isinstance(cache, Mapping) else getattr(cache, attr, None)
            if ctx is None:
                raise KeyError(f"layer_caches[{idx}] lacks {attr!r} for target={target!r}")
            arr = np.asarray(ctx, dtype=np.float64)
            if arr.ndim != 3:
                raise ValueError(f"Expected 3D {attr} [H_q, T_dec, hd], got shape {arr.shape}")
            t_dec = arr.shape[1]
            return arr.transpose(1, 0, 2).reshape(t_dec, -1)

        raise ValueError(
            f"Unsupported linear input target {target!r}; expected 'ffn_down', 'self_o_proj', or 'cross_o_proj'"
        )

    def ffn_down_key(self, layer_idx: int) -> str:
        idx = int(layer_idx)
        if not (0 <= idx < self._spec.dec_layers):
            raise ValueError(f"layer_idx={idx} out of bounds [0, {self._spec.dec_layers})")
        return f"{_DEC_LAYER_PREFIX}{idx}.ffn.down_proj.weight"

    def o_proj_key(self, kind: str, layer_idx: int) -> str:
        if kind not in ("self", "cross"):
            raise ValueError(f"Unsupported attention kind {kind!r}; expected 'self' or 'cross'")
        idx = int(layer_idx)
        if not (0 <= idx < self._spec.dec_layers):
            raise ValueError(f"layer_idx={idx} out of bounds [0, {self._spec.dec_layers})")
        attn_name = "self_attention" if kind == "self" else "cross_attention"
        return f"{_DEC_LAYER_PREFIX}{idx}.{attn_name}.o_proj.weight"

    def get_weight(self, key: str, *, overlay: Any = None) -> np.ndarray:
        return np.asarray(self.model.get_weight(key, overlay=overlay), dtype=np.float64)

    def make_overlay(
        self,
        *,
        head_scales: dict[tuple[str, int, int], float] | None = None,
        delta_weights: dict[str, np.ndarray] | None = None,
    ) -> WeightOverlay:
        return WeightOverlay(
            head_scales={} if head_scales is None else dict(head_scales),
            delta_weights={} if delta_weights is None else dict(delta_weights),
        )


__all__ = [
    "CohereAsrAdapter",
    "tokenizer_contrast_stop_id",
    "tokenizer_is_empty_output",
    "tokenizer_silence_ids",
]
