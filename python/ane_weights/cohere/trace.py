"""ASR Jacobian Lens, causal logit attribution, hallucination tracing, and Calm-Whisper head auditing."""

from __future__ import annotations

import inspect
import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from ane_weights.cohere.spec import PromptSpec

_LENS_SCHEMA_VERSION = 1
_VALID_LENS_MODES = frozenset({"full", "diag", "logit_lens"})


class TokenizerProtocol(Protocol):
    """Minimal tokenizer contract required from `CohereReferenceModel.tokenizer`."""

    @property
    def eos_id(self) -> int: ...

    @property
    def nospeech_id(self) -> int | None: ...

    @property
    def vocab_size(self) -> int: ...

    def id_to_token(self, tid: int) -> str: ...

    def decode(self, ids: Sequence[int]) -> str: ...

    def build_prompt_ids(self, prompt: PromptSpec) -> list[int]: ...


class EncoderTraceProtocol(Protocol):
    """Structural contract for `CohereReferenceModel.encode()` output."""

    mel: np.ndarray
    enc_out: np.ndarray
    enc_bridged: np.ndarray
    ctc_logits: np.ndarray | None
    ctc_tokens: tuple[tuple[int, int, str, float], ...]
    boundary_probs: np.ndarray | None
    layer_rms: np.ndarray


class DecoderForwardTraceProtocol(Protocol):
    """Structural contract for `CohereReferenceModel.forward_decoder()` output."""

    token_ids: Sequence[int]
    prompt_len: int
    hidden_states: np.ndarray
    final_normed: np.ndarray
    logits: np.ndarray
    self_deltas: np.ndarray
    cross_deltas: np.ndarray
    ffn_deltas: np.ndarray
    self_attn_probs: np.ndarray
    cross_attn_probs: np.ndarray
    layer_caches: Any


class CohereReferenceProtocol(Protocol):
    """Structural contract satisfied by `CohereReferenceModel` (`reference.py`) and synthetic test doubles."""

    cfg: Any
    tokenizer: TokenizerProtocol
    checkpoint_sha256: str

    def unembed_matrix(self, *, overlay: Any = None) -> np.ndarray: ...

    def final_norm_weight(self, *, overlay: Any = None) -> np.ndarray: ...

    def encode(
        self, pcm: np.ndarray, *, overlay: Any = None, compute_aux: bool = True
    ) -> EncoderTraceProtocol: ...

    def forward_decoder(
        self,
        token_ids: Sequence[int],
        enc_bridged: np.ndarray,
        *,
        prompt_len: int = 6,
        overlay: Any = None,
    ) -> DecoderForwardTraceProtocol: ...

    def decode_greedy(
        self,
        enc_bridged: np.ndarray,
        prompt: PromptSpec,
        *,
        max_new_tokens: int = 128,
        overlay: Any = None,
    ) -> tuple[list[int], str, DecoderForwardTraceProtocol]: ...

    def decoder_vjp(
        self,
        trace: DecoderForwardTraceProtocol,
        enc_bridged: np.ndarray,
        cotangent_h_final: np.ndarray,
        *,
        overlay: Any = None,
    ) -> tuple[np.ndarray, np.ndarray]: ...


@dataclass(frozen=True)
class _HeadScaleOverlay:
    """Fallback weight overlay matching `WeightOverlay(head_scales=..., delta_weights={})`."""

    head_scales: dict[tuple[str, int, int], float]
    delta_weights: dict[str, np.ndarray] = field(default_factory=dict)


def _rmsnorm_f64(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    """Exact FP64 zero-mean-free RMSNorm over the last axis."""
    x64 = np.asarray(x, dtype=np.float64)
    w64 = np.asarray(weight, dtype=np.float64)
    ms = np.mean(x64 * x64, axis=-1, keepdims=True)
    inv_rms = 1.0 / np.sqrt(ms + float(eps))
    return x64 * inv_rms * w64


def rmsnorm_vjp_local(x: np.ndarray, weight: np.ndarray, grad_out: np.ndarray, eps: float) -> np.ndarray:
    """Exact analytical FP64 VJP of `y = RMSNorm(x; weight, eps)` with respect to `x`."""
    x64 = np.asarray(x, dtype=np.float64)
    w64 = np.asarray(weight, dtype=np.float64)
    g64 = np.asarray(grad_out, dtype=np.float64)
    if x64.shape != g64.shape:
        raise ValueError(f"rmsnorm_vjp_local shape mismatch: x={x64.shape}, grad_out={g64.shape}")
    if x64.shape[-1] != w64.shape[-1]:
        raise ValueError(f"rmsnorm_vjp_local hidden dim mismatch: x={x64.shape[-1]}, weight={w64.shape[-1]}")
    ms = np.mean(x64 * x64, axis=-1, keepdims=True)
    inv_rms = 1.0 / np.sqrt(ms + float(eps))
    x_hat = x64 * inv_rms
    u = g64 * w64
    proj = np.mean(u * x_hat, axis=-1, keepdims=True)
    return inv_rms * (u - x_hat * proj)


def _log_softmax(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    m = np.max(x, axis=-1, keepdims=True)
    shifted = x - m
    lse = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    return shifted - lse


def _softmax(logits: np.ndarray) -> np.ndarray:
    return np.exp(_log_softmax(logits))


def _argmax_excluding(logits: np.ndarray, excluded_id: int) -> int:
    arr = np.asarray(logits, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 2:
        raise ValueError(f"Expected 1D logits with vocab >= 2, got shape {arr.shape}")
    if not (0 <= excluded_id < arr.size):
        raise ValueError(f"excluded_id {excluded_id} out of range for vocab size {arr.size}")
    masked = arr.copy()
    masked[excluded_id] = -np.inf
    return int(np.argmax(masked))


def _dec_q_heads(cfg: Any, trace: DecoderForwardTraceProtocol | None = None) -> int:
    if trace is not None and hasattr(trace, "self_deltas"):
        return int(trace.self_deltas.shape[1])
    val = getattr(cfg, "dec_q_heads", None)
    if val is None:
        val = getattr(cfg, "dec_heads", None)
    if val is None:
        raise AttributeError("Model config exposes neither 'dec_q_heads' nor 'dec_heads'")
    return int(val)


def _valid_position_indices(
    t_dec: int,
    prompt_len: int,
    *,
    skip_prompt: bool,
    skip_last: bool,
) -> np.ndarray:
    if t_dec < 1:
        raise ValueError(f"Decoder sequence length must be >= 1, got {t_dec}")
    if prompt_len < 0 or prompt_len > t_dec:
        raise ValueError(f"Invalid prompt_len={prompt_len} for sequence length {t_dec}")

    lo = prompt_len if skip_prompt else 0
    if skip_last:
        if skip_prompt:
            hi = t_dec - 1 if t_dec > prompt_len + 1 else t_dec
        else:
            hi = t_dec - 1 if t_dec > 1 else t_dec
    else:
        hi = t_dec

    if lo >= hi:
        fallback = max(0, prompt_len - 1) if skip_prompt else 0
        return np.array([fallback], dtype=np.int64)
    return np.arange(lo, hi, dtype=np.int64)


def _make_head_ablation_overlay(
    kind: str,
    layer: int,
    head: int,
    overlay_builder: Callable[[dict[tuple[str, int, int], float]], Any] | None,
) -> Any:
    head_scales = {(kind, int(layer), int(head)): 0.0}
    if overlay_builder is not None:
        return overlay_builder(head_scales)
    try:
        from ane_weights.cohere.reference import WeightOverlay
    except ImportError:
        return _HeadScaleOverlay(head_scales=head_scales)
    return WeightOverlay(head_scales=head_scales, delta_weights={})


def _extract_ffn_inputs(trace: DecoderForwardTraceProtocol, layer: int) -> tuple[np.ndarray, str]:
    """Extracts per-token FFN inputs at `layer`: prefers SwiGLU `down_proj` inputs if cached, else pre-FFN residual."""
    caches = getattr(trace, "layer_caches", None)
    if caches is not None and layer < len(caches):
        cache = caches[layer]
        if cache is not None:
            direct_names = (
                "ffn_swiglu",
                "ffn_mid",
                "ffn_act",
                "swiglu_mid",
                "swiglu_out",
                "down_in",
                "ffn_hidden",
            )
            if isinstance(cache, Mapping):
                for key in direct_names:
                    if key in cache and cache[key] is not None:
                        return np.asarray(cache[key], dtype=np.float64), "down_proj"
                for g_key, u_key in (("ffn_gate", "ffn_up"), ("gate", "up")):
                    if g_key in cache and u_key in cache and cache[g_key] is not None and cache[u_key] is not None:
                        gate = np.asarray(cache[g_key], dtype=np.float64)
                        up = np.asarray(cache[u_key], dtype=np.float64)
                        silu_gate = gate / (1.0 + np.exp(-np.clip(gate, -60.0, 60.0)))
                        return silu_gate * up, "down_proj"
            else:
                for key in direct_names:
                    val = getattr(cache, key, None)
                    if val is not None:
                        return np.asarray(val, dtype=np.float64), "down_proj"
                for g_key, u_key in (("ffn_gate", "ffn_up"), ("gate", "up")):
                    g_val = getattr(cache, g_key, None)
                    u_val = getattr(cache, u_key, None)
                    if g_val is not None and u_val is not None:
                        gate = np.asarray(g_val, dtype=np.float64)
                        up = np.asarray(u_val, dtype=np.float64)
                        silu_gate = gate / (1.0 + np.exp(-np.clip(gate, -60.0, 60.0)))
                        return silu_gate * up, "down_proj"

    h_l = np.asarray(trace.hidden_states[layer], dtype=np.float64)
    self_sum = np.sum(np.asarray(trace.self_deltas[layer], dtype=np.float64), axis=0)
    cross_sum = np.sum(np.asarray(trace.cross_deltas[layer], dtype=np.float64), axis=0)
    return h_l + self_sum + cross_sum, "residual"


def _project_hidden_to_logits(
    hidden_states: np.ndarray,
    w_u: np.ndarray,
    final_norm_w: np.ndarray,
    eps: float,
    jacobians: np.ndarray | None = None,
) -> np.ndarray:
    h64 = np.asarray(hidden_states, dtype=np.float64)
    n_layers_plus_1 = h64.shape[0]
    w_u64 = np.asarray(w_u, dtype=np.float64)
    w_norm64 = np.asarray(final_norm_w, dtype=np.float64)
    out = np.empty((*h64.shape[:-1], w_u64.shape[0]), dtype=np.float64)
    for layer in range(n_layers_plus_1):
        proj = h64[layer] if jacobians is None else h64[layer] @ np.asarray(jacobians[layer], dtype=np.float64).T
        normed = _rmsnorm_f64(proj, w_norm64, eps)
        out[layer] = normed @ w_u64.T
    return out


def _build_layer_readouts(
    layer_logits: np.ndarray,
    tokenizer: TokenizerProtocol,
    *,
    target_id: int,
    eos_id: int,
    top_k: int,
) -> tuple[LayerReadout, ...]:
    n_layers_plus_1, vocab_size = layer_logits.shape
    k = max(1, min(int(top_k), vocab_size))
    readouts: list[LayerReadout] = []
    for layer in range(n_layers_plus_1):
        logits_l = layer_logits[layer]
        probs_l = _softmax(logits_l)
        if k < vocab_size:
            top_part = np.argpartition(probs_l, -k)[-k:]
            top_ids = top_part[np.argsort(probs_l[top_part])[::-1]]
        else:
            top_ids = np.argsort(probs_l)[::-1]
        top_tokens = tuple((int(tid), tokenizer.id_to_token(int(tid)), float(probs_l[int(tid)])) for tid in top_ids)
        readouts.append(
            LayerReadout(
                layer=layer,
                top_tokens=top_tokens,
                target_prob=float(probs_l[target_id]),
                eos_prob=float(probs_l[eos_id]),
                margin_vs_eos=float(logits_l[target_id] - logits_l[eos_id]),
            )
        )
    return tuple(readouts)


@dataclass(frozen=True)
class CohereJacobianLens:
    """Cumulative and same-position decoder Jacobian Lens (Gurnee et al., 2026) for Cohere Transcribe 2.0."""

    jacobians: np.ndarray
    diag_jacobians: np.ndarray
    n_positions: int
    n_utterances: int
    model_sha256: str
    config_summary: dict[str, Any]

    @classmethod
    def fit(
        cls,
        model: CohereReferenceProtocol,
        utterances: Sequence[tuple[np.ndarray, Sequence[int], int]],
        *,
        dim_batch: int = 32,
        skip_prompt: bool = True,
        skip_last: bool = True,
        compute_diag: bool = False,
        overlay: Any = None,
    ) -> CohereJacobianLens:
        """Fits exact expected cumulative decoder Jacobians `J_l = E[sum_{p' >= p} dh_L[p'] / dh_l[p]]`."""
        if not utterances:
            raise ValueError("utterances must be non-empty")
        if dim_batch < 1:
            raise ValueError(f"dim_batch must be >= 1, got {dim_batch}")

        n_layers = int(model.cfg.dec_layers)
        d_dec = int(model.cfg.dec_hidden)
        jac_sum = np.zeros((n_layers + 1, d_dec, d_dec), dtype=np.float64)
        diag_sum = np.zeros((n_layers + 1, d_dec, d_dec), dtype=np.float64) if compute_diag else None
        total_positions = 0

        for enc_bridged, token_ids, prompt_len in utterances:
            trace = model.forward_decoder(token_ids, enc_bridged, prompt_len=int(prompt_len), overlay=overlay)
            t_dec = int(trace.hidden_states.shape[1])
            if trace.hidden_states.shape != (n_layers + 1, t_dec, d_dec):
                raise ValueError(
                    f"Unexpected hidden_states shape {trace.hidden_states.shape}, "
                    f"expected {(n_layers + 1, t_dec, d_dec)}"
                )
            valid_idx = _valid_position_indices(
                t_dec,
                int(prompt_len),
                skip_prompt=skip_prompt,
                skip_last=skip_last,
            )
            valid_mask = np.zeros((t_dec,), dtype=bool)
            valid_mask[valid_idx] = True
            total_positions += int(valid_idx.size)

            vjp_kwargs: dict[str, Any] = {"overlay": overlay}
            if "compute_enc_grad" in inspect.signature(model.decoder_vjp).parameters:
                vjp_kwargs["compute_enc_grad"] = False

            # Cumulative causal Jacobian in O(D / dim_batch) backward passes per utterance.
            for d0 in range(0, d_dec, dim_batch):
                d1 = min(d_dec, d0 + dim_batch)
                b = d1 - d0
                cot = np.zeros((b, t_dec, d_dec), dtype=np.float64)
                for k in range(b):
                    cot[k, valid_mask, d0 + k] = 1.0
                grad_h, _ = model.decoder_vjp(trace, enc_bridged, cot, **vjp_kwargs)
                grad_h64 = np.asarray(grad_h, dtype=np.float64)
                if grad_h64.shape != (b, n_layers + 1, t_dec, d_dec):
                    raise ValueError(
                        f"Unexpected decoder_vjp grad_h shape {grad_h64.shape}, "
                        f"expected {(b, n_layers + 1, t_dec, d_dec)}"
                    )
                if not np.all(np.isfinite(grad_h64)):
                    raise ValueError("Non-finite gradient returned by decoder_vjp while fitting CohereJacobianLens")
                # Sum over valid source positions p -> [b, L_dec + 1, D_dec] -> [L_dec + 1, b, D_dec]
                pos_sum = np.sum(grad_h64[:, :, valid_mask, :], axis=2)
                jac_sum[:, d0:d1, :] += np.transpose(pos_sum, (1, 0, 2))

            if diag_sum is not None:
                tasks = [(int(p), d) for p in valid_idx for d in range(d_dec)]
                for start in range(0, len(tasks), dim_batch):
                    chunk = tasks[start : start + dim_batch]
                    b = len(chunk)
                    cot = np.zeros((b, t_dec, d_dec), dtype=np.float64)
                    for k, (p, d) in enumerate(chunk):
                        cot[k, p, d] = 1.0
                    grad_h_diag, _ = model.decoder_vjp(trace, enc_bridged, cot, **vjp_kwargs)
                    grad_h_diag64 = np.asarray(grad_h_diag, dtype=np.float64)
                    if not np.all(np.isfinite(grad_h_diag64)):
                        raise ValueError("Non-finite gradient returned by decoder_vjp while fitting diag_jacobians")
                    for k, (p, d) in enumerate(chunk):
                        diag_sum[:, d, :] += grad_h_diag64[k, :, p, :]

        if total_positions <= 0:
            raise ValueError("No valid positions were accumulated during CohereJacobianLens.fit")

        jacobians = jac_sum / float(total_positions)
        eye = np.eye(d_dec, dtype=np.float64)
        final_err = float(np.max(np.abs(jacobians[n_layers] - eye)))
        if final_err > 1e-6:
            raise ValueError(
                f"Final-layer VJP sanity check failed: max|J_L - I| = {final_err:.3e} (> 1e-6)"
            )
        jacobians[n_layers] = eye

        if diag_sum is not None:
            diag_jacobians = diag_sum / float(total_positions)
            diag_err = float(np.max(np.abs(diag_jacobians[n_layers] - eye)))
            if diag_err > 1e-6:
                raise ValueError(
                    f"Final-layer diag VJP sanity check failed: max|J_diag_L - I| = {diag_err:.3e} (> 1e-6)"
                )
            diag_jacobians[n_layers] = eye
        else:
            diag_jacobians = np.empty((0, 0, 0), dtype=np.float64)

        config_summary: dict[str, Any] = {
            "dec_layers": n_layers,
            "dec_hidden": d_dec,
            "dec_q_heads": _dec_q_heads(model.cfg),
            "dec_vocab": int(model.cfg.dec_vocab),
            "skip_prompt": bool(skip_prompt),
            "skip_last": bool(skip_last),
            "has_diag": bool(compute_diag),
        }
        return cls(
            jacobians=jacobians,
            diag_jacobians=diag_jacobians,
            n_positions=total_positions,
            n_utterances=len(utterances),
            model_sha256=str(model.checkpoint_sha256),
            config_summary=config_summary,
        )

    @classmethod
    def merge(cls, lenses: Sequence[CohereJacobianLens]) -> CohereJacobianLens:
        """Exact `n_positions`-weighted merge of multiple `CohereJacobianLens` shards."""
        if not lenses:
            raise ValueError("lenses must be non-empty")
        first = lenses[0]
        ref_shape = first.jacobians.shape
        ref_sha = first.model_sha256
        has_diag = first.diag_jacobians.size > 0
        if first.n_positions <= 0:
            raise ValueError(f"Lens n_positions must be > 0, got {first.n_positions}")

        jac_acc = np.zeros(ref_shape, dtype=np.float64)
        diag_acc = np.zeros(ref_shape, dtype=np.float64) if has_diag else None
        total_positions = 0
        total_utterances = 0

        for idx, lens in enumerate(lenses):
            if lens.jacobians.shape != ref_shape:
                raise ValueError(
                    f"Lens {idx} jacobians shape {lens.jacobians.shape} does not match expected {ref_shape}"
                )
            if lens.model_sha256 != ref_sha:
                raise ValueError(
                    f"Lens {idx} model_sha256 {lens.model_sha256!r} does not match expected {ref_sha!r}"
                )
            if lens.n_positions <= 0:
                raise ValueError(f"Lens {idx} n_positions must be > 0, got {lens.n_positions}")
            lens_has_diag = lens.diag_jacobians.size > 0
            if lens_has_diag != has_diag:
                raise ValueError(f"Lens {idx} diag_jacobians presence ({lens_has_diag}) mismatches lens 0 ({has_diag})")
            if has_diag and lens.diag_jacobians.shape != ref_shape:
                raise ValueError(
                    f"Lens {idx} diag_jacobians shape {lens.diag_jacobians.shape} does not match {ref_shape}"
                )

            w = float(lens.n_positions)
            jac_acc += np.asarray(lens.jacobians, dtype=np.float64) * w
            if diag_acc is not None:
                diag_acc += np.asarray(lens.diag_jacobians, dtype=np.float64) * w
            total_positions += int(lens.n_positions)
            total_utterances += int(lens.n_utterances)

        d_dec = ref_shape[-1]
        eye = np.eye(d_dec, dtype=np.float64)
        merged_jac = jac_acc / float(total_positions)
        merged_jac[-1] = eye
        if diag_acc is not None:
            merged_diag = diag_acc / float(total_positions)
            merged_diag[-1] = eye
        else:
            merged_diag = np.empty((0, 0, 0), dtype=np.float64)

        summary = dict(first.config_summary)
        summary["has_diag"] = has_diag
        return cls(
            jacobians=merged_jac,
            diag_jacobians=merged_diag,
            n_positions=total_positions,
            n_utterances=total_utterances,
            model_sha256=ref_sha,
            config_summary=summary,
        )

    def save(self, path: str | Path) -> Path:
        """Saves this lens bit-exactly as an `.npz` archive with UTF-8 JSON metadata."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "schema_version": _LENS_SCHEMA_VERSION,
            "n_positions": int(self.n_positions),
            "n_utterances": int(self.n_utterances),
            "model_sha256": str(self.model_sha256),
            "config_summary": self.config_summary,
        }
        meta_bytes = np.frombuffer(json.dumps(meta, sort_keys=True).encode("utf-8"), dtype=np.uint8)
        with out_path.open("wb") as fh:
            np.savez(
                fh,
                jacobians=np.asarray(self.jacobians),
                diag_jacobians=np.asarray(self.diag_jacobians),
                metadata=meta_bytes,
            )
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> CohereJacobianLens:
        """Loads a `CohereJacobianLens` from an `.npz` archive written by `save()`."""
        in_path = Path(path)
        with np.load(in_path, allow_pickle=False) as archive:
            for required in ("jacobians", "diag_jacobians", "metadata"):
                if required not in archive:
                    raise KeyError(f"{in_path}: missing required array {required!r}")
            jacobians = np.array(archive["jacobians"], copy=True)
            diag_jacobians = np.array(archive["diag_jacobians"], copy=True)
            raw_meta = archive["metadata"]
            if raw_meta.dtype == np.uint8:
                meta_str = bytes(raw_meta.tolist()).decode("utf-8")
            else:
                meta_str = str(raw_meta.item())
        meta = json.loads(meta_str)
        if not isinstance(meta, dict):
            raise ValueError(f"{in_path}: metadata must decode to a JSON object")
        return cls(
            jacobians=jacobians,
            diag_jacobians=diag_jacobians,
            n_positions=int(meta["n_positions"]),
            n_utterances=int(meta["n_utterances"]),
            model_sha256=str(meta["model_sha256"]),
            config_summary=dict(meta.get("config_summary", {})),
        )

    def apply(
        self,
        model: CohereReferenceProtocol,
        hidden_states: np.ndarray,
        *,
        mode: str = "full",
        overlay: Any = None,
    ) -> np.ndarray:
        """Projects residual stream `hidden_states` `[L_dec + 1, ..., D_dec]` to logits `[L_dec + 1, ..., V]`."""
        if mode not in _VALID_LENS_MODES:
            raise ValueError(f"Unknown lens mode {mode!r}; expected one of {sorted(_VALID_LENS_MODES)}")
        h64 = np.asarray(hidden_states, dtype=np.float64)
        n_layers_plus_1, d_dec, d_in = self.jacobians.shape
        if d_dec != d_in:
            raise ValueError(f"Expected square Jacobians, got shape {self.jacobians.shape}")
        if h64.ndim < 2 or h64.shape[0] != n_layers_plus_1 or h64.shape[-1] != d_dec:
            raise ValueError(
                f"hidden_states shape {h64.shape} incompatible with jacobians shape {self.jacobians.shape}"
            )

        jac_arr: np.ndarray | None
        if mode == "logit_lens":
            jac_arr = None
        elif mode == "full":
            jac_arr = self.jacobians
        else:
            if self.diag_jacobians.shape != self.jacobians.shape:
                raise ValueError(
                    "diag_jacobians were not computed for this lens; re-fit with compute_diag=True"
                )
            jac_arr = self.diag_jacobians

        w_u = model.unembed_matrix(overlay=overlay)
        final_norm_w = model.final_norm_weight(overlay=overlay)
        eps = float(model.cfg.rms_norm_eps)
        return _project_hidden_to_logits(h64, w_u, final_norm_w, eps, jacobians=jac_arr)

    def layer_spectral_stats(self) -> list[dict[str, float]]:
        """Per-layer Frobenius norm, top singular value, spectral effective rank, and cosine alignment with `I`."""
        n_layers_plus_1, d_dec, _ = self.jacobians.shape
        sqrt_d = math.sqrt(float(d_dec))
        stats: list[dict[str, float]] = []
        for layer in range(n_layers_plus_1):
            j_mat = np.asarray(self.jacobians[layer], dtype=np.float64)
            sv = np.linalg.svd(j_mat, compute_uv=False)
            frob = float(np.linalg.norm(j_mat, ord="fro"))
            top_sv = float(sv[0]) if sv.size > 0 else 0.0
            sv_sum = float(np.sum(sv))
            if sv_sum > 0.0:
                p = sv[sv > 0.0] / sv_sum
                eff_rank = float(math.exp(float(-np.sum(p * np.log(p)))))
            else:
                eff_rank = 0.0
            trace_val = float(np.trace(j_mat))
            id_cos = trace_val / (frob * sqrt_d) if frob > 0.0 and sqrt_d > 0.0 else 0.0
            stats.append(
                {
                    "layer": float(layer),
                    "frob_norm": frob,
                    "top_singular_value": top_sv,
                    "effective_rank": eff_rank,
                    "identity_cosine": float(id_cos),
                }
            )
        return stats


@dataclass(frozen=True)
class LayerReadout:
    """Vocabulary projection readout at one decoder layer for a single decoding step."""

    layer: int
    top_tokens: tuple[tuple[int, str, float], ...]
    target_prob: float
    eos_prob: float
    margin_vs_eos: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer": int(self.layer),
            "top_tokens": [[int(tid), str(tok), float(prob)] for tid, tok, prob in self.top_tokens],
            "target_prob": float(self.target_prob),
            "eos_prob": float(self.eos_prob),
            "margin_vs_eos": float(self.margin_vs_eos),
        }


@dataclass(frozen=True)
class ComponentAttribution:
    """Exact DLA and Jacobian-weighted J-DLA attribution for one decoder head or FFN block."""

    kind: str
    layer: int
    head: int
    dla: float
    jdla: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": str(self.kind),
            "layer": int(self.layer),
            "head": int(self.head),
            "dla": float(self.dla),
            "jdla": float(self.jdla),
        }


@dataclass(frozen=True)
class TokenTraceStep:
    """Full mechanistic trace for one decoding step (including step-0 EOS / non-speech clips)."""

    step_idx: int
    pos: int
    predicted_id: int
    predicted_token: str
    predicted_prob: float
    eos_prob: float
    margin_vs_eos: float
    logit_lens: tuple[LayerReadout, ...]
    jacobian_lens: tuple[LayerReadout, ...] | None
    attributions: tuple[ComponentAttribution, ...]
    cross_attn_entropy: float
    cross_attn_centroid_frame: float
    encoder_frame_vjp_norm: tuple[float, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_idx": int(self.step_idx),
            "pos": int(self.pos),
            "predicted_id": int(self.predicted_id),
            "predicted_token": str(self.predicted_token),
            "predicted_prob": float(self.predicted_prob),
            "eos_prob": float(self.eos_prob),
            "margin_vs_eos": float(self.margin_vs_eos),
            "logit_lens": [r.to_dict() for r in self.logit_lens],
            "jacobian_lens": None if self.jacobian_lens is None else [r.to_dict() for r in self.jacobian_lens],
            "attributions": [a.to_dict() for a in self.attributions],
            "cross_attn_entropy": float(self.cross_attn_entropy),
            "cross_attn_centroid_frame": float(self.cross_attn_centroid_frame),
            "encoder_frame_vjp_norm": [float(v) for v in self.encoder_frame_vjp_norm],
        }


@dataclass(frozen=True)
class TranscriptionTraceReport:
    """Single-clip end-to-end causal trace report covering encoder aux heads, decoder lens, and frame VJPs."""

    text: str
    generated_ids: tuple[int, ...]
    prompt_len: int
    telescoping_max_abs_err: float
    ctc_tokens: tuple[tuple[int, int, str, float], ...]
    mean_boundary_prob: float | None
    steps: tuple[TokenTraceStep, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": str(self.text),
            "generated_ids": [int(t) for t in self.generated_ids],
            "prompt_len": int(self.prompt_len),
            "telescoping_max_abs_err": float(self.telescoping_max_abs_err),
            "ctc_tokens": [
                [int(frame), int(tid), str(tok), float(prob)] for frame, tid, tok, prob in self.ctc_tokens
            ],
            "mean_boundary_prob": None if self.mean_boundary_prob is None else float(self.mean_boundary_prob),
            "steps": [s.to_dict() for s in self.steps],
        }

    def format_summary(self) -> str:
        lines = [
            f"Transcription: {self.text!r} ({len(self.generated_ids)} tokens, prompt_len={self.prompt_len})",
            f"Telescoping max |err|: {self.telescoping_max_abs_err:.3e} | CTC tokens: {len(self.ctc_tokens)}"
            + ("" if self.mean_boundary_prob is None else f" | Mean boundary prob: {self.mean_boundary_prob:.4f}"),
        ]
        for step in self.steps:
            top_pos = sorted(step.attributions, key=lambda a: a.jdla, reverse=True)[:3]
            top_str = ", ".join(
                f"{a.kind}:L{a.layer}" + (f"H{a.head}" if a.head >= 0 else "") + f"={a.jdla:+.3f}"
                for a in top_pos
            )
            vjp_note = ""
            if step.encoder_frame_vjp_norm:
                peak_f = int(np.argmax(step.encoder_frame_vjp_norm))
                peak_v = step.encoder_frame_vjp_norm[peak_f]
                vjp_note = f" | peak_vjp=f{peak_f}({peak_v:.3f})"
            lines.append(
                f"  step {step.step_idx} (pos {step.pos}): {step.predicted_token!r} "
                f"p={step.predicted_prob:.3f} eos={step.eos_prob:.3f} margin={step.margin_vs_eos:+.3f} "
                f"xattn_H={step.cross_attn_entropy:.2f} centroid={step.cross_attn_centroid_frame:.1f}"
                f"{vjp_note} | top J-DLA: [{top_str}]"
            )
        return "\n".join(lines)


def compute_component_attributions(
    model: CohereReferenceProtocol,
    trace: DecoderForwardTraceProtocol,
    step_pos: int,
    target_id: int,
    contrast_id: int,
    *,
    lens: CohereJacobianLens | None = None,
    overlay: Any = None,
) -> tuple[ComponentAttribution, ...]:
    """Computes exact DLA (`J = I`) and J-DLA (`J_{l+1}`) for every self head, cross head, and FFN block.

    Each component delta in layer `l` writes into the post-layer residual state `h_{l+1}`, so its first-order
    downstream map to `h_L` is `J_{l+1} = lens.jacobians[l + 1]` (with `J_{L_dec} = I` exact).
    """
    h_l_final = np.asarray(trace.hidden_states[-1, step_pos], dtype=np.float64)
    w_u = np.asarray(model.unembed_matrix(overlay=overlay), dtype=np.float64)
    final_norm_w = np.asarray(model.final_norm_weight(overlay=overlay), dtype=np.float64)
    eps = float(model.cfg.rms_norm_eps)

    g_norm_out = w_u[int(target_id)] - w_u[int(contrast_id)]
    g_h_l = rmsnorm_vjp_local(h_l_final, final_norm_w, g_norm_out, eps)

    n_layers = int(trace.self_deltas.shape[0])
    n_heads = int(trace.self_deltas.shape[1])
    if lens is not None and lens.jacobians.shape[0] != n_layers + 1:
        raise ValueError(
            f"Lens jacobians layer count {lens.jacobians.shape[0]} does not match trace layers + 1 ({n_layers + 1})"
        )

    attributions: list[ComponentAttribution] = []
    for layer in range(n_layers):
        # Pull cotangent back once per layer: <g_hL, J_{l+1} @ delta> == <J_{l+1}^T @ g_hL, delta>.
        g_j = g_h_l if lens is None else np.asarray(lens.jacobians[layer + 1], dtype=np.float64).T @ g_h_l

        self_d = np.asarray(trace.self_deltas[layer, :, step_pos, :], dtype=np.float64)
        for head in range(n_heads):
            delta = self_d[head]
            attributions.append(
                ComponentAttribution(
                    kind="self",
                    layer=layer,
                    head=head,
                    dla=float(np.dot(g_h_l, delta)),
                    jdla=float(np.dot(g_j, delta)),
                )
            )

        cross_d = np.asarray(trace.cross_deltas[layer, :, step_pos, :], dtype=np.float64)
        for head in range(n_heads):
            delta = cross_d[head]
            attributions.append(
                ComponentAttribution(
                    kind="cross",
                    layer=layer,
                    head=head,
                    dla=float(np.dot(g_h_l, delta)),
                    jdla=float(np.dot(g_j, delta)),
                )
            )

        ffn_d = np.asarray(trace.ffn_deltas[layer, step_pos, :], dtype=np.float64)
        attributions.append(
            ComponentAttribution(
                kind="ffn",
                layer=layer,
                head=-1,
                dla=float(np.dot(g_h_l, ffn_d)),
                jdla=float(np.dot(g_j, ffn_d)),
            )
        )

    return tuple(attributions)


def trace_transcription(
    model: CohereReferenceProtocol,
    pcm: np.ndarray,
    prompt: PromptSpec,
    *,
    lens: CohereJacobianLens | None = None,
    overlay: Any = None,
    top_k: int = 5,
    max_new_tokens: int = 64,
    max_vjp_steps: int = 8,
) -> TranscriptionTraceReport:
    """Runs encoder + greedy decoder and returns full per-step lens readouts, J-DLA, and encoder frame VJPs."""
    enc_trace = model.encode(pcm, overlay=overlay, compute_aux=True)
    enc_bridged = np.asarray(enc_trace.enc_bridged, dtype=np.float64)
    mean_boundary_prob = (
        None
        if enc_trace.boundary_probs is None
        else float(np.mean(np.asarray(enc_trace.boundary_probs, dtype=np.float64)))
    )

    gen_ids, text, trace = model.decode_greedy(
        enc_bridged,
        prompt,
        max_new_tokens=max_new_tokens,
        overlay=overlay,
    )
    prompt_len = int(trace.prompt_len)
    t_dec = int(trace.logits.shape[0])
    if prompt_len < 1 or prompt_len > t_dec:
        raise ValueError(f"Invalid trace prompt_len={prompt_len} for decoder length {t_dec}")

    # Verify exact residual stream telescoping: h_L == h_0 + sum(self + cross + ffn).
    reconstructed = (
        np.asarray(trace.hidden_states[0], dtype=np.float64)
        + np.sum(np.asarray(trace.self_deltas, dtype=np.float64), axis=(0, 1))
        + np.sum(np.asarray(trace.cross_deltas, dtype=np.float64), axis=(0, 1))
        + np.sum(np.asarray(trace.ffn_deltas, dtype=np.float64), axis=0)
    )
    telescoping_max_abs_err = float(
        np.max(np.abs(np.asarray(trace.hidden_states[-1], dtype=np.float64) - reconstructed))
    )

    n_avail = t_dec - (prompt_len - 1)
    n_steps = max(1, min(len(gen_ids), n_avail))
    pos_start = prompt_len - 1
    pos_end = pos_start + n_steps

    w_u = np.asarray(model.unembed_matrix(overlay=overlay), dtype=np.float64)
    final_norm_w = np.asarray(model.final_norm_weight(overlay=overlay), dtype=np.float64)
    eps = float(model.cfg.rms_norm_eps)
    eos_id = int(model.tokenizer.eos_id)

    h_slice = np.asarray(trace.hidden_states[:, pos_start:pos_end, :], dtype=np.float64)
    logit_lens_logits = _project_hidden_to_logits(h_slice, w_u, final_norm_w, eps, jacobians=None)
    jac_lens_logits = None if lens is None else lens.apply(model, h_slice, mode="full", overlay=overlay)

    # Pre-resolve per-step predicted token & contrastive non-EOS target so step 0 works even on immediate EOS.
    predicted_ids: list[int] = []
    target_ids: list[int] = []
    for step_idx in range(n_steps):
        pos = pos_start + step_idx
        logits_pos = np.asarray(trace.logits[pos], dtype=np.float64)
        pred_id = int(np.argmax(logits_pos))
        target_id = _argmax_excluding(logits_pos, eos_id) if pred_id == eos_id else pred_id
        predicted_ids.append(pred_id)
        target_ids.append(target_id)

    # Compute exact scalar-margin encoder frame VJPs for the first `max_vjp_steps` steps in one batched backward pass.
    n_vjp = min(n_steps, max(0, int(max_vjp_steps)))
    vjp_norms_per_step: list[tuple[float, ...]] = [() for _ in range(n_steps)]
    if n_vjp > 0:
        d_dec = int(trace.hidden_states.shape[-1])
        cot = np.zeros((n_vjp, t_dec, d_dec), dtype=np.float64)
        for step_idx in range(n_vjp):
            pos = pos_start + step_idx
            h_l_pos = np.asarray(trace.hidden_states[-1, pos], dtype=np.float64)
            g_norm_out = w_u[target_ids[step_idx]] - w_u[eos_id]
            cot[step_idx, pos, :] = rmsnorm_vjp_local(h_l_pos, final_norm_w, g_norm_out, eps)
        _, grad_enc = model.decoder_vjp(trace, enc_bridged, cot, overlay=overlay)
        grad_enc64 = np.asarray(grad_enc, dtype=np.float64)
        for step_idx in range(n_vjp):
            frame_norms = np.linalg.norm(grad_enc64[step_idx], axis=-1)
            vjp_norms_per_step[step_idx] = tuple(float(v) for v in frame_norms)

    t_enc = int(trace.cross_attn_probs.shape[-1])
    frame_indices = np.arange(t_enc, dtype=np.float64)

    steps: list[TokenTraceStep] = []
    for step_idx in range(n_steps):
        pos = pos_start + step_idx
        logits_pos = np.asarray(trace.logits[pos], dtype=np.float64)
        probs_pos = _softmax(logits_pos)
        pred_id = predicted_ids[step_idx]
        target_id = target_ids[step_idx]

        ll_readouts = _build_layer_readouts(
            logit_lens_logits[:, step_idx, :],
            model.tokenizer,
            target_id=target_id,
            eos_id=eos_id,
            top_k=top_k,
        )
        jl_readouts = (
            None
            if jac_lens_logits is None
            else _build_layer_readouts(
                jac_lens_logits[:, step_idx, :],
                model.tokenizer,
                target_id=target_id,
                eos_id=eos_id,
                top_k=top_k,
            )
        )
        attrs = compute_component_attributions(
            model,
            trace,
            pos,
            target_id,
            eos_id,
            lens=lens,
            overlay=overlay,
        )

        xattn = np.asarray(trace.cross_attn_probs[:, :, pos, :], dtype=np.float64)
        if t_enc > 0:
            xattn_clipped = np.clip(xattn, 1e-12, 1.0)
            cross_entropy = float(np.mean(-np.sum(xattn * np.log(xattn_clipped), axis=-1)))
            cross_centroid = float(np.mean(np.sum(xattn * frame_indices[None, None, :], axis=-1)))
        else:
            cross_entropy = 0.0
            cross_centroid = 0.0

        steps.append(
            TokenTraceStep(
                step_idx=step_idx,
                pos=pos,
                predicted_id=pred_id,
                predicted_token=model.tokenizer.id_to_token(pred_id),
                predicted_prob=float(probs_pos[pred_id]),
                eos_prob=float(probs_pos[eos_id]),
                margin_vs_eos=float(logits_pos[target_id] - logits_pos[eos_id]),
                logit_lens=ll_readouts,
                jacobian_lens=jl_readouts,
                attributions=attrs,
                cross_attn_entropy=cross_entropy,
                cross_attn_centroid_frame=cross_centroid,
                encoder_frame_vjp_norm=vjp_norms_per_step[step_idx],
            )
        )

    return TranscriptionTraceReport(
        text=str(text),
        generated_ids=tuple(int(t) for t in gen_ids),
        prompt_len=prompt_len,
        telescoping_max_abs_err=telescoping_max_abs_err,
        ctc_tokens=tuple(enc_trace.ctc_tokens),
        mean_boundary_prob=mean_boundary_prob,
        steps=tuple(steps),
    )


@dataclass(frozen=True)
class HeadHallucinationScore:
    """Per-head J-DLA hallucination attribution and optional Calm-Whisper zero-ablation impact."""

    kind: str
    layer: int
    head: int
    mean_hal_jdla: float
    mean_quiet_jdla: float
    mean_speech_jdla: float
    contrast_score: float
    ablation_hr_delta: float | None
    ablation_speech_kl: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": str(self.kind),
            "layer": int(self.layer),
            "head": int(self.head),
            "mean_hal_jdla": float(self.mean_hal_jdla),
            "mean_quiet_jdla": float(self.mean_quiet_jdla),
            "mean_speech_jdla": float(self.mean_speech_jdla),
            "contrast_score": float(self.contrast_score),
            "ablation_hr_delta": None if self.ablation_hr_delta is None else float(self.ablation_hr_delta),
            "ablation_speech_kl": None if self.ablation_speech_kl is None else float(self.ablation_speech_kl),
        }


@dataclass(frozen=True)
class HallucinationAuditReport:
    """Aggregate Calm-Whisper head/FFN hallucination audit report over non-speech and speech clips."""

    n_nonspeech: int
    n_hallucinated: int
    hallucination_rate: float
    mean_step0_margin_hal: float
    mean_step0_margin_quiet: float
    hallucinated_examples: tuple[dict[str, Any], ...]
    head_scores: tuple[HeadHallucinationScore, ...]
    ffn_layer_scores: tuple[dict[str, float], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_nonspeech": int(self.n_nonspeech),
            "n_hallucinated": int(self.n_hallucinated),
            "hallucination_rate": float(self.hallucination_rate),
            "mean_step0_margin_hal": float(self.mean_step0_margin_hal),
            "mean_step0_margin_quiet": float(self.mean_step0_margin_quiet),
            "hallucinated_examples": [dict(ex) for ex in self.hallucinated_examples],
            "head_scores": [hs.to_dict() for hs in self.head_scores],
            "ffn_layer_scores": [dict(fs) for fs in self.ffn_layer_scores],
        }


def _silence_token_ids(tokenizer: TokenizerProtocol) -> frozenset[int]:
    """Returns the dynamic set of tokenizer IDs that represent empty/silence termination (`eos`, `nospeech`, `▁`)."""
    ids: set[int] = {int(tokenizer.eos_id)}
    for attr in ("nospeech_id", "space_prefix_id"):
        val = getattr(tokenizer, attr, -1)
        if isinstance(val, (int, np.integer)) and int(val) >= 0:
            ids.add(int(val))
    return frozenset(ids)


def _best_silence_contrast_id(logits0: np.ndarray, tokenizer: TokenizerProtocol) -> int:
    """Selects the highest-logit silence attractor (`eos_id` or `space_prefix_id`) for step-0 margin contrast."""
    eos_id = int(tokenizer.eos_id)
    spc_id = getattr(tokenizer, "space_prefix_id", -1)
    if isinstance(spc_id, (int, np.integer)) and 0 <= int(spc_id) < logits0.size:
        if float(logits0[int(spc_id)]) > float(logits0[eos_id]):
            return int(spc_id)
    return eos_id


def _argmax_excluding_set(logits: np.ndarray, excluded: frozenset[int]) -> int:
    arr = np.asarray(logits, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 2:
        raise ValueError(f"Expected 1D logits with vocab >= 2, got shape {arr.shape}")
    masked = arr.copy()
    for tid in excluded:
        if 0 <= tid < masked.size:
            masked[tid] = -np.inf
    if not np.any(np.isfinite(masked)):
        return _argmax_excluding(arr, next(iter(excluded)))
    return int(np.argmax(masked))


def _is_hallucination_step0(
    gen_ids: Sequence[int],
    logits0: np.ndarray,
    eos_id: int,
    *,
    text: str | None = None,
    silence_ids: frozenset[int] | None = None,
) -> bool:
    """Detects true non-speech hallucinations (handling Cohere's natural `['▁', '<|endoftext|>']` empty basin)."""
    if text is not None and text.strip():
        return True
    s_ids = frozenset({int(eos_id)}) if silence_ids is None else silence_ids
    if any(int(tid) not in s_ids for tid in gen_ids):
        return True
    if not gen_ids and int(np.argmax(logits0)) not in s_ids:
        return True
    return False


def audit_hallucinations(
    model: CohereReferenceProtocol,
    nonspeech_clips: Sequence[tuple[str, np.ndarray]],
    speech_clips: Sequence[tuple[str, np.ndarray]],
    prompt: PromptSpec,
    *,
    lens: CohereJacobianLens | None = None,
    ablate_top_k: int = 8,
    overlay_builder: Callable[[dict[tuple[str, int, int], float]], Any] | None = None,
    max_new_tokens: int = 24,
) -> tuple[HallucinationAuditReport, dict[str, Any]]:
    """Audits decoder heads/FFNs for non-speech hallucinations and extracts a `weight_edit` calibration pack."""
    n_layers = int(model.cfg.dec_layers)
    d_dec = int(model.cfg.dec_hidden)
    n_heads = _dec_q_heads(model.cfg)
    eos_id = int(model.tokenizer.eos_id)
    silence_ids = _silence_token_ids(model.tokenizer)
    w_u = np.asarray(model.unembed_matrix(), dtype=np.float64)
    final_norm_w = np.asarray(model.final_norm_weight(), dtype=np.float64)
    eps = float(model.cfg.rms_norm_eps)
    prompt_ids = model.tokenizer.build_prompt_ids(prompt)

    head_keys = [
        (kind, layer, head)
        for layer in range(n_layers)
        for kind in ("self", "cross")
        for head in range(n_heads)
    ]
    head_hal: dict[tuple[str, int, int], list[float]] = {k: [] for k in head_keys}
    head_quiet: dict[tuple[str, int, int], list[float]] = {k: [] for k in head_keys}
    head_speech: dict[tuple[str, int, int], list[float]] = {k: [] for k in head_keys}

    ffn_hal_jdla: list[list[float]] = [[] for _ in range(n_layers)]
    ffn_hal_dla: list[list[float]] = [[] for _ in range(n_layers)]
    ffn_quiet_jdla: list[list[float]] = [[] for _ in range(n_layers)]
    ffn_speech_jdla: list[list[float]] = [[] for _ in range(n_layers)]

    hal_margins: list[float] = []
    quiet_margins: list[float] = []
    hallucinated_examples: list[dict[str, Any]] = []

    # Cached encoder outputs avoid re-running the encoder during Calm-Whisper ablations.
    cached_nonspeech_enc: list[np.ndarray] = []
    cached_speech_eval: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []  # (enc_bridged, probs0, log_probs0)

    # Calibration accumulators for weight_edit.py
    ffn_input_space: str | None = None
    ffn_input_dim: int | None = None
    ffn_cov_sum: dict[int, np.ndarray] = {}
    n_speech_tokens = 0
    ffn_x_hal_rows: list[list[np.ndarray]] = [[] for _ in range(n_layers)]
    delta_y_eos_rows: list[list[np.ndarray]] = [[] for _ in range(n_layers)]
    rep_hal: list[list[np.ndarray]] = [[] for _ in range(n_layers)]
    rep_quiet: list[list[np.ndarray]] = [[] for _ in range(n_layers)]
    rep_speech: list[list[np.ndarray]] = [[] for _ in range(n_layers)]

    def _layer_rep(trace: DecoderForwardTraceProtocol, layer: int, pos: int) -> np.ndarray:
        h_post = np.asarray(trace.hidden_states[layer + 1, pos], dtype=np.float64)
        if lens is None:
            return h_post
        return np.asarray(lens.jacobians[layer + 1], dtype=np.float64) @ h_post

    # 1. Evaluate non-speech clips.
    for clip_name, pcm in nonspeech_clips:
        enc_trace = model.encode(pcm, compute_aux=False)
        enc_bridged = np.asarray(enc_trace.enc_bridged, dtype=np.float64)
        cached_nonspeech_enc.append(enc_bridged)

        gen_ids, text, trace = model.decode_greedy(enc_bridged, prompt, max_new_tokens=max_new_tokens)
        pos = int(trace.prompt_len) - 1
        logits0 = np.asarray(trace.logits[pos], dtype=np.float64)
        stop_id = _best_silence_contrast_id(logits0, model.tokenizer)
        top_non_eos = _argmax_excluding_set(logits0, silence_ids)
        margin = float(logits0[top_non_eos] - logits0[stop_id])
        is_hal = _is_hallucination_step0(gen_ids, logits0, eos_id, text=text, silence_ids=silence_ids)

        attrs = compute_component_attributions(model, trace, pos, top_non_eos, stop_id, lens=lens)
        for a in attrs:
            if a.kind == "ffn":
                if is_hal:
                    ffn_hal_jdla[a.layer].append(a.jdla)
                    ffn_hal_dla[a.layer].append(a.dla)
                else:
                    ffn_quiet_jdla[a.layer].append(a.jdla)
            else:
                key = (a.kind, a.layer, a.head)
                if is_hal:
                    head_hal[key].append(a.jdla)
                else:
                    head_quiet[key].append(a.jdla)

        if is_hal:
            hal_margins.append(margin)
            hallucinated_examples.append(
                {
                    "name": str(clip_name),
                    "text": str(text),
                    "generated_ids": [int(t) for t in gen_ids],
                    "step0_margin": margin,
                    "top_non_eos_id": int(top_non_eos),
                    "top_non_eos_token": model.tokenizer.id_to_token(top_non_eos),
                }
            )
            h_l_pos = np.asarray(trace.hidden_states[-1, pos], dtype=np.float64)
            g_eos_h_l = rmsnorm_vjp_local(h_l_pos, final_norm_w, w_u[stop_id] - w_u[top_non_eos], eps)
            target_shift = max(0.0, margin) + 1.5
            for layer in range(n_layers):
                ffn_in, space = _extract_ffn_inputs(trace, layer)
                if ffn_input_space is None:
                    ffn_input_space = space
                    ffn_input_dim = int(ffn_in.shape[-1])
                ffn_x_hal_rows[layer].append(ffn_in[pos].copy())

                g_layer = (
                    g_eos_h_l
                    if lens is None
                    else np.asarray(lens.jacobians[layer + 1], dtype=np.float64).T @ g_eos_h_l
                )
                denom = float(np.dot(g_layer, g_layer)) + 1e-12
                delta_y_eos_rows[layer].append((target_shift / denom) * g_layer)
                rep_hal[layer].append(_layer_rep(trace, layer, pos))
        else:
            quiet_margins.append(margin)
            for layer in range(n_layers):
                rep_quiet[layer].append(_layer_rep(trace, layer, pos))

    # 2. Evaluate speech clips.
    for _clip_name, pcm in speech_clips:
        enc_trace = model.encode(pcm, compute_aux=False)
        enc_bridged = np.asarray(enc_trace.enc_bridged, dtype=np.float64)
        _gen_ids, _text, trace = model.decode_greedy(enc_bridged, prompt, max_new_tokens=max_new_tokens)
        pos = int(trace.prompt_len) - 1
        logits0 = np.asarray(trace.logits[pos], dtype=np.float64)
        stop_id_sp = _best_silence_contrast_id(logits0, model.tokenizer)
        top_non_eos = _argmax_excluding_set(logits0, silence_ids)
        log_probs0 = _log_softmax(logits0)
        probs0 = np.exp(log_probs0)
        cached_speech_eval.append((enc_bridged, probs0, log_probs0))

        attrs = compute_component_attributions(model, trace, pos, top_non_eos, stop_id_sp, lens=lens)
        for a in attrs:
            if a.kind == "ffn":
                ffn_speech_jdla[a.layer].append(a.jdla)
            else:
                head_speech[(a.kind, a.layer, a.head)].append(a.jdla)

        n_speech_tokens += int(trace.hidden_states.shape[1])
        for layer in range(n_layers):
            ffn_in, space = _extract_ffn_inputs(trace, layer)
            if ffn_input_space is None:
                ffn_input_space = space
                ffn_input_dim = int(ffn_in.shape[-1])
            if layer not in ffn_cov_sum:
                ffn_cov_sum[layer] = np.zeros((ffn_in.shape[-1], ffn_in.shape[-1]), dtype=np.float64)
            ffn_cov_sum[layer] += ffn_in.T @ ffn_in
            rep_speech[layer].append(_layer_rep(trace, layer, pos))

    n_nonspeech = len(nonspeech_clips)
    n_hallucinated = len(hal_margins)
    base_hr = float(n_hallucinated / n_nonspeech) if n_nonspeech > 0 else 0.0
    mean_margin_hal = float(np.mean(hal_margins)) if hal_margins else 0.0
    mean_margin_quiet = float(np.mean(quiet_margins)) if quiet_margins else 0.0

    # 3. Rank heads by contrast_score = mean_hal_jdla - 0.5 * |mean_speech_jdla|.
    ranked_raw: list[tuple[str, int, int, float, float, float, float]] = []
    for kind, layer, head in head_keys:
        m_hal = float(np.mean(head_hal[(kind, layer, head)])) if head_hal[(kind, layer, head)] else 0.0
        m_quiet = float(np.mean(head_quiet[(kind, layer, head)])) if head_quiet[(kind, layer, head)] else 0.0
        m_speech = float(np.mean(head_speech[(kind, layer, head)])) if head_speech[(kind, layer, head)] else 0.0
        contrast = m_hal - 0.5 * abs(m_speech)
        ranked_raw.append((kind, layer, head, m_hal, m_quiet, m_speech, contrast))

    ranked_raw.sort(key=lambda r: (-r[6], r[1], r[0], r[2]))

    # 4. Run Calm-Whisper single-head zero ablation on the top `ablate_top_k` heads.
    n_ablate = min(max(0, int(ablate_top_k)), len(ranked_raw)) if n_nonspeech > 0 else 0
    head_scores: list[HeadHallucinationScore] = []
    for idx, (kind, layer, head, m_hal, m_quiet, m_speech, contrast) in enumerate(ranked_raw):
        hr_delta: float | None = None
        speech_kl: float | None = None
        if idx < n_ablate:
            ov = _make_head_ablation_overlay(kind, layer, head, overlay_builder)
            abl_hal = 0
            for enc_bridged in cached_nonspeech_enc:
                abl_ids, abl_text, abl_trace = model.decode_greedy(
                    enc_bridged,
                    prompt,
                    max_new_tokens=max_new_tokens,
                    overlay=ov,
                )
                abl_pos = int(abl_trace.prompt_len) - 1
                abl_logits0 = np.asarray(abl_trace.logits[abl_pos], dtype=np.float64)
                if _is_hallucination_step0(abl_ids, abl_logits0, eos_id, text=abl_text, silence_ids=silence_ids):
                    abl_hal += 1
            hr_delta = float(abl_hal / n_nonspeech) - base_hr

            if cached_speech_eval:
                kls: list[float] = []
                for enc_bridged, base_probs0, base_log_probs0 in cached_speech_eval:
                    abl_sp_trace = model.forward_decoder(
                        prompt_ids,
                        enc_bridged,
                        prompt_len=len(prompt_ids),
                        overlay=ov,
                    )
                    abl_sp_logits0 = np.asarray(abl_sp_trace.logits[len(prompt_ids) - 1], dtype=np.float64)
                    abl_log_probs0 = _log_softmax(abl_sp_logits0)
                    kl = float(np.sum(base_probs0 * (base_log_probs0 - abl_log_probs0)))
                    kls.append(max(0.0, kl))
                speech_kl = float(np.mean(kls))
            else:
                speech_kl = 0.0

        head_scores.append(
            HeadHallucinationScore(
                kind=kind,
                layer=layer,
                head=head,
                mean_hal_jdla=m_hal,
                mean_quiet_jdla=m_quiet,
                mean_speech_jdla=m_speech,
                contrast_score=contrast,
                ablation_hr_delta=hr_delta,
                ablation_speech_kl=speech_kl,
            )
        )

    ffn_layer_scores: list[dict[str, float]] = []
    for layer in range(n_layers):
        m_hal = float(np.mean(ffn_hal_jdla[layer])) if ffn_hal_jdla[layer] else 0.0
        m_hal_dla = float(np.mean(ffn_hal_dla[layer])) if ffn_hal_dla[layer] else 0.0
        m_quiet = float(np.mean(ffn_quiet_jdla[layer])) if ffn_quiet_jdla[layer] else 0.0
        m_speech = float(np.mean(ffn_speech_jdla[layer])) if ffn_speech_jdla[layer] else 0.0
        ffn_layer_scores.append(
            {
                "layer": float(layer),
                "mean_hal_jdla": m_hal,
                "mean_hal_dla": m_hal_dla,
                "mean_quiet_jdla": m_quiet,
                "mean_speech_jdla": m_speech,
                "contrast_score": m_hal - 0.5 * abs(m_speech),
            }
        )

    # 5. Finalize weight_edit calibration pack.
    d_in = d_dec if ffn_input_dim is None else ffn_input_dim
    ffn_cov_speech: dict[int, np.ndarray] = {}
    ffn_x_hal: dict[int, np.ndarray] = {}
    delta_y_eos: dict[int, np.ndarray] = {}
    hal_direction: dict[int, np.ndarray] = {}
    for layer in range(n_layers):
        if layer in ffn_cov_sum and n_speech_tokens > 0:
            ffn_cov_speech[layer] = ffn_cov_sum[layer] / float(n_speech_tokens)
        else:
            ffn_cov_speech[layer] = np.zeros((d_in, d_in), dtype=np.float64)

        if ffn_x_hal_rows[layer]:
            ffn_x_hal[layer] = np.stack(ffn_x_hal_rows[layer], axis=0)
            delta_y_eos[layer] = np.stack(delta_y_eos_rows[layer], axis=0)
        else:
            ffn_x_hal[layer] = np.zeros((0, d_in), dtype=np.float64)
            delta_y_eos[layer] = np.zeros((0, d_dec), dtype=np.float64)

        ref_vecs = rep_quiet[layer] if rep_quiet[layer] else rep_speech[layer]
        if rep_hal[layer] and ref_vecs:
            diff = np.mean(np.stack(rep_hal[layer], axis=0), axis=0) - np.mean(np.stack(ref_vecs, axis=0), axis=0)
            norm = float(np.linalg.norm(diff))
            hal_direction[layer] = diff / norm if norm > 1e-12 else np.zeros((d_dec,), dtype=np.float64)
        else:
            hal_direction[layer] = np.zeros((d_dec,), dtype=np.float64)

    report = HallucinationAuditReport(
        n_nonspeech=n_nonspeech,
        n_hallucinated=n_hallucinated,
        hallucination_rate=base_hr,
        mean_step0_margin_hal=mean_margin_hal,
        mean_step0_margin_quiet=mean_margin_quiet,
        hallucinated_examples=tuple(hallucinated_examples),
        head_scores=tuple(head_scores),
        ffn_layer_scores=tuple(ffn_layer_scores),
    )
    calibration_pack: dict[str, Any] = {
        "ffn_cov_speech": ffn_cov_speech,
        "ffn_x_hal": ffn_x_hal,
        "delta_y_eos": delta_y_eos,
        "hal_direction": hal_direction,
        "n_speech_tokens": n_speech_tokens,
        "n_hal_clips": n_hallucinated,
        "dec_layers": n_layers,
        "dec_hidden": d_dec,
        "ffn_input_dim": d_in,
        "ffn_input_space": "residual" if ffn_input_space is None else ffn_input_space,
    }
    return report, calibration_pack


__all__ = [
    "CohereJacobianLens",
    "CohereReferenceProtocol",
    "ComponentAttribution",
    "DecoderForwardTraceProtocol",
    "EncoderTraceProtocol",
    "HallucinationAuditReport",
    "HeadHallucinationScore",
    "LayerReadout",
    "TokenTraceStep",
    "TokenizerProtocol",
    "TranscriptionTraceReport",
    "audit_hallucinations",
    "compute_component_attributions",
    "rmsnorm_vjp_local",
    "trace_transcription",
]
