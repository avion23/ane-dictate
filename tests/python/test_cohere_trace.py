"""Unit and math-law tests for `ane_weights.cohere.trace` (Jacobian Lens, J-DLA, tracing, hallucination audit)."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ane_weights.cohere.spec import PromptSpec
from ane_weights.cohere.trace import (
    CohereJacobianLens,
    audit_hallucinations,
    compute_component_attributions,
    rmsnorm_vjp_local,
    trace_transcription,
)


@dataclass(frozen=True)
class _SyntheticConfig:
    dec_layers: int
    dec_hidden: int
    dec_q_heads: int
    dec_kv_heads: int
    dec_ffn: int
    dec_vocab: int
    rms_norm_eps: float = 1e-6
    enc_layers: int = 2
    enc_hidden: int = 16


class _SyntheticTokenizer:
    """Minimal vocabulary-driven tokenizer for deterministic trace tests."""

    def __init__(self, vocab: Sequence[str]) -> None:
        self._vocab = tuple(vocab)
        self._tok_to_id = {tok: idx for idx, tok in enumerate(self._vocab)}
        self._eos_id = self._tok_to_id["<|endoftext|>"]
        self._nospeech_id = self._tok_to_id.get("<|nospeech|>")

    @property
    def eos_id(self) -> int:
        return self._eos_id

    @property
    def nospeech_id(self) -> int | None:
        return self._nospeech_id

    @property
    def vocab_size(self) -> int:
        return len(self._vocab)

    def id_to_token(self, tid: int) -> str:
        return self._vocab[int(tid)]

    def decode(self, ids: Sequence[int]) -> str:
        pieces = [self._vocab[int(i)] for i in ids if int(i) != self._eos_id]
        return "".join(pieces).replace("\u2581", " ").strip()

    def build_prompt_ids(self, prompt: PromptSpec) -> list[int]:
        return [self._tok_to_id[tok] for tok in prompt.tokens()]


@dataclass
class _SyntheticEncoderTrace:
    mel: np.ndarray
    enc_out: np.ndarray
    enc_bridged: np.ndarray
    ctc_logits: np.ndarray | None
    ctc_tokens: tuple[tuple[int, int, str, float], ...]
    boundary_probs: np.ndarray | None
    layer_rms: np.ndarray


@dataclass
class _SyntheticDecoderTrace:
    token_ids: list[int]
    prompt_len: int
    hidden_states: np.ndarray
    final_normed: np.ndarray
    logits: np.ndarray
    self_deltas: np.ndarray
    cross_deltas: np.ndarray
    ffn_deltas: np.ndarray
    self_attn_probs: np.ndarray
    cross_attn_probs: np.ndarray
    layer_caches: list[dict[str, Any]]


def _rmsnorm_f64(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    ms = np.mean(x * x, axis=-1, keepdims=True)
    return x / np.sqrt(ms + eps) * weight


def _softmax_f64(x: np.ndarray) -> np.ndarray:
    m = np.max(x, axis=-1, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=-1, keepdims=True)


def _default_vocab() -> list[str]:
    return [
        "\u2581",
        "<|startofcontext|>",
        "<|startoftranscript|>",
        "<|pnc|>",
        "<|clean|>",
        "<|verbatim|>",
        "<|en|>",
        "<|unklang|>",
        "<|endoftext|>",
        "<|nospeech|>",
        "\u2581hello",
        "\u2581world",
        "\u2581thank",
        "\u2581you",
        "\u2581yes",
        "\u2581test",
    ]


class _LinearTwoLayerMock:
    """Exact linear 2-layer decoder `h_1 = A_1 h_0`, `h_2 = A_2 h_1` for proving exact Jacobian recovery."""

    def __init__(self, d_dec: int = 8, seed: int = 7) -> None:
        rng = np.random.default_rng(seed)
        self.tokenizer = _SyntheticTokenizer(_default_vocab())
        self.cfg = _SyntheticConfig(
            dec_layers=2,
            dec_hidden=d_dec,
            dec_q_heads=2,
            dec_kv_heads=2,
            dec_ffn=d_dec,
            dec_vocab=self.tokenizer.vocab_size,
            rms_norm_eps=1e-6,
            enc_hidden=d_dec,
        )
        self.checkpoint_sha256 = "a" * 64
        self.a1 = np.eye(d_dec, dtype=np.float64) + 0.15 * rng.standard_normal((d_dec, d_dec))
        self.a2 = np.eye(d_dec, dtype=np.float64) + 0.15 * rng.standard_normal((d_dec, d_dec))
        self.embed = 0.5 * rng.standard_normal((self.cfg.dec_vocab, d_dec))
        self.final_w = 1.0 + 0.1 * rng.standard_normal((d_dec,))

    def unembed_matrix(self, *, overlay: Any = None) -> np.ndarray:
        return self.embed

    def final_norm_weight(self, *, overlay: Any = None) -> np.ndarray:
        return self.final_w

    def encode(self, pcm: np.ndarray, *, overlay: Any = None, compute_aux: bool = True) -> _SyntheticEncoderTrace:
        t_enc = max(2, len(pcm) // 4)
        enc_bridged = np.zeros((t_enc, self.cfg.dec_hidden), dtype=np.float64)
        return _SyntheticEncoderTrace(
            mel=np.zeros((t_enc * 4, 8), dtype=np.float64),
            enc_out=enc_bridged,
            enc_bridged=enc_bridged,
            ctc_logits=None,
            ctc_tokens=(),
            boundary_probs=None,
            layer_rms=np.ones((3, t_enc), dtype=np.float64),
        )

    def forward_decoder(
        self,
        token_ids: Sequence[int],
        enc_bridged: np.ndarray,
        *,
        prompt_len: int = 6,
        overlay: Any = None,
    ) -> _SyntheticDecoderTrace:
        ids = [int(t) for t in token_ids]
        t_dec = len(ids)
        t_enc = enc_bridged.shape[0]
        d = self.cfg.dec_hidden
        h_q = self.cfg.dec_q_heads

        head_scales = {} if overlay is None else dict(getattr(overlay, "head_scales", {}))
        s0 = float(head_scales.get(("self", 0, 0), 1.0))
        s1 = float(head_scales.get(("self", 1, 0), 1.0))

        h0 = self.embed[ids].copy()
        d0 = s0 * (h0 @ (self.a1 - np.eye(d, dtype=np.float64)).T)
        h1 = h0 + d0
        d1 = s1 * (h1 @ (self.a2 - np.eye(d, dtype=np.float64)).T)
        h2 = h1 + d1

        hidden_states = np.stack([h0, h1, h2], axis=0)
        self_deltas = np.zeros((2, h_q, t_dec, d), dtype=np.float64)
        self_deltas[0, 0] = d0
        self_deltas[1, 0] = d1
        cross_deltas = np.zeros((2, h_q, t_dec, d), dtype=np.float64)
        ffn_deltas = np.zeros((2, t_dec, d), dtype=np.float64)

        final_normed = _rmsnorm_f64(h2, self.final_w, self.cfg.rms_norm_eps)
        logits = final_normed @ self.embed.T

        self_probs = np.zeros((2, h_q, t_dec, t_dec), dtype=np.float64)
        for p in range(t_dec):
            self_probs[:, :, p, p] = 1.0
        cross_probs = np.full((2, h_q, t_dec, t_enc), 1.0 / max(t_enc, 1), dtype=np.float64)

        return _SyntheticDecoderTrace(
            token_ids=ids,
            prompt_len=prompt_len,
            hidden_states=hidden_states,
            final_normed=final_normed,
            logits=logits,
            self_deltas=self_deltas,
            cross_deltas=cross_deltas,
            ffn_deltas=ffn_deltas,
            self_attn_probs=self_probs,
            cross_attn_probs=cross_probs,
            layer_caches=[{}, {}],
        )

    def decode_greedy(
        self,
        enc_bridged: np.ndarray,
        prompt: PromptSpec,
        *,
        max_new_tokens: int = 128,
        overlay: Any = None,
    ) -> tuple[list[int], str, _SyntheticDecoderTrace]:
        ids = self.tokenizer.build_prompt_ids(prompt)
        prompt_len = len(ids)
        gen: list[int] = []
        trace = self.forward_decoder(ids, enc_bridged, prompt_len=prompt_len, overlay=overlay)
        for _ in range(max_new_tokens):
            nxt = int(np.argmax(trace.logits[-1]))
            gen.append(nxt)
            if nxt == self.tokenizer.eos_id:
                break
            ids.append(nxt)
            trace = self.forward_decoder(ids, enc_bridged, prompt_len=prompt_len, overlay=overlay)
        return gen, self.tokenizer.decode(gen), trace

    def decoder_vjp(
        self,
        trace: _SyntheticDecoderTrace,
        enc_bridged: np.ndarray,
        cotangent_h_final: np.ndarray,
        *,
        overlay: Any = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        cot = np.asarray(cotangent_h_final, dtype=np.float64)
        unbatched = cot.ndim == 2
        if unbatched:
            cot = cot[None, :, :]
        b, t_dec, d = cot.shape
        head_scales = {} if overlay is None else dict(getattr(overlay, "head_scales", {}))
        s0 = float(head_scales.get(("self", 0, 0), 1.0))
        s1 = float(head_scales.get(("self", 1, 0), 1.0))
        eff_a1 = np.eye(d, dtype=np.float64) + s0 * (self.a1 - np.eye(d, dtype=np.float64))
        eff_a2 = np.eye(d, dtype=np.float64) + s1 * (self.a2 - np.eye(d, dtype=np.float64))

        g2 = cot
        g1 = g2 @ eff_a2
        g0 = g1 @ eff_a1
        grad_h = np.stack([g0, g1, g2], axis=1)
        grad_enc = np.zeros((b, enc_bridged.shape[0], d), dtype=np.float64)
        if unbatched:
            return grad_h[0], grad_enc[0]
        return grad_h, grad_enc


class _DifferentiableDecoderMock:
    """Nonlinear causal Transformer decoder with RMSNorm, MHA self/cross-attn, SwiGLU, and exact analytical VJP."""

    def __init__(
        self,
        *,
        n_layers: int = 2,
        d_dec: int = 12,
        n_heads: int = 3,
        d_ffn: int = 16,
        seed: int = 123,
        sha256: str = "b" * 64,
    ) -> None:
        assert d_dec % n_heads == 0
        rng = np.random.default_rng(seed)
        self.tokenizer = _SyntheticTokenizer(_default_vocab())
        self.cfg = _SyntheticConfig(
            dec_layers=n_layers,
            dec_hidden=d_dec,
            dec_q_heads=n_heads,
            dec_kv_heads=n_heads,
            dec_ffn=d_ffn,
            dec_vocab=self.tokenizer.vocab_size,
            rms_norm_eps=1e-6,
            enc_hidden=d_dec,
        )
        self.checkpoint_sha256 = sha256
        dh = d_dec // n_heads

        self.embed = 0.4 * rng.standard_normal((self.cfg.dec_vocab, d_dec))
        self.final_w = 1.0 + 0.1 * rng.standard_normal((d_dec,))

        scale = 0.25 / math.sqrt(d_dec)
        self.self_norm_w = 1.0 + 0.05 * rng.standard_normal((n_layers, d_dec))
        self.cross_norm_w = 1.0 + 0.05 * rng.standard_normal((n_layers, d_dec))
        self.ffn_norm_w = 1.0 + 0.05 * rng.standard_normal((n_layers, d_dec))

        self.w_sq = scale * rng.standard_normal((n_layers, n_heads, dh, d_dec))
        self.w_sk = scale * rng.standard_normal((n_layers, n_heads, dh, d_dec))
        self.w_sv = scale * rng.standard_normal((n_layers, n_heads, dh, d_dec))
        self.w_so = scale * rng.standard_normal((n_layers, n_heads, d_dec, dh))

        self.w_cq = scale * rng.standard_normal((n_layers, n_heads, dh, d_dec))
        self.w_ck = scale * rng.standard_normal((n_layers, n_heads, dh, d_dec))
        self.w_cv = scale * rng.standard_normal((n_layers, n_heads, dh, d_dec))
        self.w_co = scale * rng.standard_normal((n_layers, n_heads, d_dec, dh))

        self.w_gate = scale * rng.standard_normal((n_layers, d_ffn, d_dec))
        self.w_up = scale * rng.standard_normal((n_layers, d_ffn, d_dec))
        self.w_down = scale * rng.standard_normal((n_layers, d_dec, d_ffn))

        # Simple deterministic encoder projection from 4-feature frame chunks -> D_dec
        self.enc_proj = 0.3 * rng.standard_normal((d_dec, 4))

    def unembed_matrix(self, *, overlay: Any = None) -> np.ndarray:
        return self.embed

    def final_norm_weight(self, *, overlay: Any = None) -> np.ndarray:
        return self.final_w

    def encode(self, pcm: np.ndarray, *, overlay: Any = None, compute_aux: bool = True) -> _SyntheticEncoderTrace:
        arr = np.asarray(pcm, dtype=np.float64)
        if arr.ndim == 2 and arr.shape[1] == self.cfg.dec_hidden:
            enc_bridged = arr.copy()
        else:
            flat = arr.ravel()
            t_enc = max(2, flat.size // 4)
            frames = flat[: t_enc * 4].reshape(t_enc, 4)
            enc_bridged = frames @ self.enc_proj.T
        t_enc = enc_bridged.shape[0]
        boundary_probs = np.clip(0.5 + 0.1 * np.mean(enc_bridged, axis=-1), 0.0, 1.0) if compute_aux else None
        ctc_tokens = ((0, 10, self.tokenizer.id_to_token(10), 0.85),) if compute_aux else ()
        return _SyntheticEncoderTrace(
            mel=np.zeros((t_enc * 4, 8), dtype=np.float64),
            enc_out=enc_bridged,
            enc_bridged=enc_bridged,
            ctc_logits=None,
            ctc_tokens=ctc_tokens,
            boundary_probs=boundary_probs,
            layer_rms=np.ones((self.cfg.enc_layers + 1, t_enc), dtype=np.float64),
        )

    def forward_decoder(
        self,
        token_ids: Sequence[int],
        enc_bridged: np.ndarray,
        *,
        prompt_len: int = 6,
        overlay: Any = None,
    ) -> _SyntheticDecoderTrace:
        ids = [int(t) for t in token_ids]
        t_dec = len(ids)
        enc = np.asarray(enc_bridged, dtype=np.float64)
        t_enc = enc.shape[0]
        n_layers = self.cfg.dec_layers
        d = self.cfg.dec_hidden
        h_q = self.cfg.dec_q_heads
        dh = d // h_q
        inv_sqrt_dh = 1.0 / math.sqrt(float(dh))
        eps = self.cfg.rms_norm_eps

        head_scales = {} if overlay is None else dict(getattr(overlay, "head_scales", {}))
        causal_mask = np.triu(np.full((t_dec, t_dec), -1e9, dtype=np.float64), k=1)

        hidden_states = np.zeros((n_layers + 1, t_dec, d), dtype=np.float64)
        self_deltas = np.zeros((n_layers, h_q, t_dec, d), dtype=np.float64)
        cross_deltas = np.zeros((n_layers, h_q, t_dec, d), dtype=np.float64)
        ffn_deltas = np.zeros((n_layers, t_dec, d), dtype=np.float64)
        self_attn_probs = np.zeros((n_layers, h_q, t_dec, t_dec), dtype=np.float64)
        cross_attn_probs = np.zeros((n_layers, h_q, t_dec, t_enc), dtype=np.float64)
        layer_caches: list[dict[str, Any]] = []

        h = self.embed[ids].copy()
        hidden_states[0] = h

        for layer in range(n_layers):
            h_in = h.copy()
            # 1. Causal self-attention
            x_s = _rmsnorm_f64(h_in, self.self_norm_w[layer], eps)
            s_q_list, s_k_list, s_v_list = [], [], []
            for head in range(h_q):
                q = x_s @ self.w_sq[layer, head].T
                k = x_s @ self.w_sk[layer, head].T
                v = x_s @ self.w_sv[layer, head].T
                scores = (q @ k.T) * inv_sqrt_dh + causal_mask
                p = _softmax_f64(scores)
                ctx = p @ v
                scale_h = float(head_scales.get(("self", layer, head), 1.0))
                self_deltas[layer, head] = scale_h * (ctx @ self.w_so[layer, head].T)
                self_attn_probs[layer, head] = p
                s_q_list.append(q)
                s_k_list.append(k)
                s_v_list.append(v)
            h_after_self = h_in + np.sum(self_deltas[layer], axis=0)

            # 2. Cross-attention
            x_c = _rmsnorm_f64(h_after_self, self.cross_norm_w[layer], eps)
            c_q_list, c_k_list, c_v_list = [], [], []
            for head in range(h_q):
                q = x_c @ self.w_cq[layer, head].T
                k = enc @ self.w_ck[layer, head].T
                v = enc @ self.w_cv[layer, head].T
                scores = (q @ k.T) * inv_sqrt_dh
                p = _softmax_f64(scores)
                ctx = p @ v
                scale_h = float(head_scales.get(("cross", layer, head), 1.0))
                cross_deltas[layer, head] = scale_h * (ctx @ self.w_co[layer, head].T)
                cross_attn_probs[layer, head] = p
                c_q_list.append(q)
                c_k_list.append(k)
                c_v_list.append(v)
            h_after_cross = h_after_self + np.sum(cross_deltas[layer], axis=0)

            # 3. SwiGLU FFN
            x_f = _rmsnorm_f64(h_after_cross, self.ffn_norm_w[layer], eps)
            gate = x_f @ self.w_gate[layer].T
            up = x_f @ self.w_up[layer].T
            sig = 1.0 / (1.0 + np.exp(-np.clip(gate, -60.0, 60.0)))
            silu = gate * sig
            ffn_mid = silu * up
            ffn_deltas[layer] = ffn_mid @ self.w_down[layer].T
            h = h_after_cross + ffn_deltas[layer]
            hidden_states[layer + 1] = h

            layer_caches.append(
                {
                    "h_in": h_in,
                    "h_after_self": h_after_self,
                    "h_after_cross": h_after_cross,
                    "s_q": s_q_list,
                    "s_k": s_k_list,
                    "s_v": s_v_list,
                    "c_q": c_q_list,
                    "c_k": c_k_list,
                    "c_v": c_v_list,
                    "gate": gate,
                    "up": up,
                    "sig": sig,
                    "silu": silu,
                    "ffn_swiglu": ffn_mid,
                }
            )

        final_normed = _rmsnorm_f64(h, self.final_w, eps)
        logits = final_normed @ self.embed.T
        return _SyntheticDecoderTrace(
            token_ids=ids,
            prompt_len=prompt_len,
            hidden_states=hidden_states,
            final_normed=final_normed,
            logits=logits,
            self_deltas=self_deltas,
            cross_deltas=cross_deltas,
            ffn_deltas=ffn_deltas,
            self_attn_probs=self_attn_probs,
            cross_attn_probs=cross_attn_probs,
            layer_caches=layer_caches,
        )

    def decode_greedy(
        self,
        enc_bridged: np.ndarray,
        prompt: PromptSpec,
        *,
        max_new_tokens: int = 128,
        overlay: Any = None,
    ) -> tuple[list[int], str, _SyntheticDecoderTrace]:
        ids = self.tokenizer.build_prompt_ids(prompt)
        prompt_len = len(ids)
        gen: list[int] = []
        trace = self.forward_decoder(ids, enc_bridged, prompt_len=prompt_len, overlay=overlay)
        for _ in range(max_new_tokens):
            nxt = int(np.argmax(trace.logits[-1]))
            gen.append(nxt)
            if nxt == self.tokenizer.eos_id:
                break
            ids.append(nxt)
            trace = self.forward_decoder(ids, enc_bridged, prompt_len=prompt_len, overlay=overlay)
        return gen, self.tokenizer.decode(gen), trace

    def decoder_vjp(
        self,
        trace: _SyntheticDecoderTrace,
        enc_bridged: np.ndarray,
        cotangent_h_final: np.ndarray,
        *,
        overlay: Any = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        cot = np.asarray(cotangent_h_final, dtype=np.float64)
        unbatched = cot.ndim == 2
        if unbatched:
            cot = cot[None, :, :]
        b, t_dec, d = cot.shape
        t_enc = enc_bridged.shape[0]
        n_layers = self.cfg.dec_layers
        h_q = self.cfg.dec_q_heads
        dh = d // h_q
        inv_sqrt_dh = 1.0 / math.sqrt(float(dh))
        eps = self.cfg.rms_norm_eps
        head_scales = {} if overlay is None else dict(getattr(overlay, "head_scales", {}))

        grad_h = np.zeros((b, n_layers + 1, t_dec, d), dtype=np.float64)
        grad_enc = np.zeros((b, t_enc, d), dtype=np.float64)
        g = cot.copy()
        grad_h[:, n_layers] = g

        for layer in range(n_layers - 1, -1, -1):
            cache = trace.layer_caches[layer]

            # 1. FFN VJP
            g_mid = g @ self.w_down[layer]
            g_up = g_mid * cache["silu"][None, :, :]
            dsilu = cache["sig"] * (1.0 + cache["gate"] * (1.0 - cache["sig"]))
            g_gate = g_mid * cache["up"][None, :, :] * dsilu[None, :, :]
            g_xf = g_gate @ self.w_gate[layer] + g_up @ self.w_up[layer]
            h_ac_b = np.broadcast_to(cache["h_after_cross"][None, :, :], (b, t_dec, d))
            g_h2 = g + rmsnorm_vjp_local(h_ac_b, self.ffn_norm_w[layer], g_xf, eps)

            # 2. Cross-attention VJP
            g_xc = np.zeros((b, t_dec, d), dtype=np.float64)
            for head in range(h_q):
                scale_h = float(head_scales.get(("cross", layer, head), 1.0))
                if scale_h == 0.0:
                    continue
                p = trace.cross_attn_probs[layer, head]  # [T, T_enc]
                q = cache["c_q"][head]  # [T, Dh]
                k = cache["c_k"][head]  # [T_enc, Dh]
                v = cache["c_v"][head]  # [T_enc, Dh]
                g_ctx = (scale_h * g_h2) @ self.w_co[layer, head]  # [B, T, Dh]
                g_p = np.einsum("btd,sd->bts", g_ctx, v)  # [B, T, T_enc]
                g_v = np.einsum("ts,btd->bsd", p, g_ctx)  # [B, T_enc, Dh]
                dot = np.sum(g_p * p[None, :, :], axis=-1, keepdims=True)
                g_scores = p[None, :, :] * (g_p - dot)  # [B, T, T_enc]
                g_q = (g_scores @ k) * inv_sqrt_dh  # [B, T, Dh]
                g_k = np.einsum("bts,td->bsd", g_scores, q) * inv_sqrt_dh  # [B, T_enc, Dh]
                g_xc += g_q @ self.w_cq[layer, head]
                grad_enc += g_k @ self.w_ck[layer, head] + g_v @ self.w_cv[layer, head]
            h_as_b = np.broadcast_to(cache["h_after_self"][None, :, :], (b, t_dec, d))
            g_h1 = g_h2 + rmsnorm_vjp_local(h_as_b, self.cross_norm_w[layer], g_xc, eps)

            # 3. Self-attention VJP
            g_xs = np.zeros((b, t_dec, d), dtype=np.float64)
            for head in range(h_q):
                scale_h = float(head_scales.get(("self", layer, head), 1.0))
                if scale_h == 0.0:
                    continue
                p = trace.self_attn_probs[layer, head]  # [T, T]
                q = cache["s_q"][head]
                k = cache["s_k"][head]
                v = cache["s_v"][head]
                g_ctx = (scale_h * g_h1) @ self.w_so[layer, head]  # [B, T, Dh]
                g_p = np.einsum("btd,sd->bts", g_ctx, v)  # [B, T, T]
                g_v = np.einsum("ts,btd->bsd", p, g_ctx)  # [B, T, Dh]
                dot = np.sum(g_p * p[None, :, :], axis=-1, keepdims=True)
                g_scores = p[None, :, :] * (g_p - dot)  # [B, T, T]
                g_q = (g_scores @ k) * inv_sqrt_dh
                g_k = np.einsum("bts,td->bsd", g_scores, q) * inv_sqrt_dh
                g_xs += g_q @ self.w_sq[layer, head] + g_k @ self.w_sk[layer, head] + g_v @ self.w_sv[layer, head]
            h_in_b = np.broadcast_to(cache["h_in"][None, :, :], (b, t_dec, d))
            g = g_h1 + rmsnorm_vjp_local(h_in_b, self.self_norm_w[layer], g_xs, eps)
            grad_h[:, layer] = g

        if unbatched:
            return grad_h[0], grad_enc[0]
        return grad_h, grad_enc


def _make_utterances(
    model: Any,
    *,
    n_utterances: int = 5,
    seed: int = 99,
) -> list[tuple[np.ndarray, list[int], int]]:
    rng = np.random.default_rng(seed)
    prompt = PromptSpec(language="en")
    prompt_ids = model.tokenizer.build_prompt_ids(prompt)
    prompt_len = len(prompt_ids)
    vocab = model.tokenizer.vocab_size
    utterances: list[tuple[np.ndarray, list[int], int]] = []
    for idx in range(n_utterances):
        t_enc = 4 + (idx % 3)
        enc_bridged = 0.5 * rng.standard_normal((t_enc, model.cfg.dec_hidden))
        n_gen = 3 + (idx % 3)
        gen = [10 + ((idx + j) % (vocab - 10)) for j in range(n_gen)] + [model.tokenizer.eos_id]
        utterances.append((enc_bridged, prompt_ids + gen, prompt_len))
    return utterances


def test_rmsnorm_vjp_local_matches_finite_differences() -> None:
    rng = np.random.default_rng(11)
    x = rng.standard_normal((2, 3, 8))
    w = 1.0 + 0.2 * rng.standard_normal((8,))
    g = rng.standard_normal((2, 3, 8))
    eps = 1e-6

    ana = rmsnorm_vjp_local(x, w, g, eps)
    num = np.zeros_like(x)
    h = 1e-6
    for idx in np.ndindex(x.shape):
        xp = x.copy()
        xm = x.copy()
        xp[idx] += h
        xm[idx] -= h
        fp = float(np.sum(_rmsnorm_f64(xp, w, eps) * g))
        fm = float(np.sum(_rmsnorm_f64(xm, w, eps) * g))
        num[idx] = (fp - fm) / (2.0 * h)

    assert np.max(np.abs(ana - num)) < 1e-9


def test_synthetic_decoder_vjp_matches_finite_differences() -> None:
    """Proves the test double's analytical `decoder_vjp` is exact before testing Jacobian Lens math laws."""
    model = _DifferentiableDecoderMock(n_layers=2, d_dec=8, n_heads=2, d_ffn=10, seed=42)
    rng = np.random.default_rng(43)
    prompt_ids = model.tokenizer.build_prompt_ids(PromptSpec(language="en"))
    token_ids = prompt_ids + [10, 11]
    enc = 0.4 * rng.standard_normal((4, model.cfg.dec_hidden))
    trace = model.forward_decoder(token_ids, enc, prompt_len=len(prompt_ids))
    cot = rng.standard_normal(trace.hidden_states[-1].shape)

    grad_h, grad_enc = model.decoder_vjp(trace, enc, cot)
    h_eps = 1e-6

    # Check grad_enc via central finite differences.
    num_enc = np.zeros_like(enc)
    for idx in np.ndindex(enc.shape):
        ep = enc.copy()
        em = enc.copy()
        ep[idx] += h_eps
        em[idx] -= h_eps
        fp = float(np.sum(model.forward_decoder(token_ids, ep, prompt_len=len(prompt_ids)).hidden_states[-1] * cot))
        fm = float(np.sum(model.forward_decoder(token_ids, em, prompt_len=len(prompt_ids)).hidden_states[-1] * cot))
        num_enc[idx] = (fp - fm) / (2.0 * h_eps)
    assert np.max(np.abs(grad_enc - num_enc)) < 1e-7

    # Check grad_h[0] via perturbing token embeddings at each position.
    base_embed = model.embed.copy()
    # Perturb h_0 at position -1 by shifting embed[token_ids[-1]] (unique token 11).
    pos = len(token_ids) - 1
    tok = token_ids[pos]
    assert token_ids.count(tok) == 1
    num_h0_pos = np.zeros((model.cfg.dec_hidden,), dtype=np.float64)
    for j in range(model.cfg.dec_hidden):
        model.embed = base_embed.copy()
        model.embed[tok, j] += h_eps
        fp = float(np.sum(model.forward_decoder(token_ids, enc, prompt_len=len(prompt_ids)).hidden_states[-1] * cot))
        model.embed = base_embed.copy()
        model.embed[tok, j] -= h_eps
        fm = float(np.sum(model.forward_decoder(token_ids, enc, prompt_len=len(prompt_ids)).hidden_states[-1] * cot))
        num_h0_pos[j] = (fp - fm) / (2.0 * h_eps)
    model.embed = base_embed
    assert np.max(np.abs(grad_h[0, pos] - num_h0_pos)) < 1e-7


def test_law1_linear_model_exact_jacobian_recovery_and_ablation() -> None:
    """Law 1: On exact linear `h_L = A_2 A_1 h_0`, `fit()` recovers `J_0=A_2 A_1`, `J_1=A_2`, `J_2=I` (< 1e-10)."""
    model = _LinearTwoLayerMock(d_dec=8, seed=17)
    utterances = _make_utterances(model, n_utterances=3, seed=18)

    lens = CohereJacobianLens.fit(model, utterances, dim_batch=3, compute_diag=True)

    expected_j0 = model.a2 @ model.a1
    expected_j1 = model.a2
    expected_j2 = np.eye(model.cfg.dec_hidden, dtype=np.float64)

    assert np.max(np.abs(lens.jacobians[0] - expected_j0)) < 1e-10
    assert np.max(np.abs(lens.jacobians[1] - expected_j1)) < 1e-10
    assert np.array_equal(lens.jacobians[2], expected_j2)
    assert np.max(np.abs(lens.diag_jacobians - lens.jacobians)) < 1e-10

    # Verify exact causal ablation law on the linear model:
    # ablating layer 0's delta changes `<g_hL, h_L>` by EXACTLY `jdla = <g_hL, J_1 @ Delta_0>`.
    enc_b, toks, plen = utterances[0]
    trace_base = model.forward_decoder(toks, enc_b, prompt_len=plen)
    pos = plen
    target_id = 10
    contrast_id = model.tokenizer.eos_id
    attrs = compute_component_attributions(model, trace_base, pos, target_id, contrast_id, lens=lens)
    a_l0_h0 = next(a for a in attrs if a.kind == "self" and a.layer == 0 and a.head == 0)

    w_u = model.unembed_matrix()
    g_h_l = rmsnorm_vjp_local(
        trace_base.hidden_states[-1, pos],
        model.final_norm_weight(),
        w_u[target_id] - w_u[contrast_id],
        model.cfg.rms_norm_eps,
    )

    class _Ov:
        head_scales = {("self", 0, 0): 0.0}

    trace_abl = model.forward_decoder(toks, enc_b, prompt_len=plen, overlay=_Ov())
    actual_change = float(np.dot(g_h_l, trace_base.hidden_states[-1, pos] - trace_abl.hidden_states[-1, pos]))
    assert abs(actual_change - a_l0_h0.jdla) < 1e-12

    # Spectral stats at final layer J_L = I must be exact.
    stats = lens.layer_spectral_stats()
    assert len(stats) == 3
    final_stats = stats[-1]
    assert abs(final_stats["frob_norm"] - math.sqrt(model.cfg.dec_hidden)) < 1e-12
    assert abs(final_stats["top_singular_value"] - 1.0) < 1e-12
    assert abs(final_stats["effective_rank"] - model.cfg.dec_hidden) < 1e-12
    assert abs(final_stats["identity_cosine"] - 1.0) < 1e-12


def test_law2_final_layer_identity_and_lens_modes() -> None:
    """Law 2: `lens.apply(..., mode='full')[-1]` equals `trace.logits` to `< 1e-10` and `J_L == I` exact."""
    model = _DifferentiableDecoderMock(n_layers=2, d_dec=12, n_heads=3, d_ffn=16, seed=21)
    utterances = _make_utterances(model, n_utterances=4, seed=22)

    lens = CohereJacobianLens.fit(model, utterances, dim_batch=5, compute_diag=True)
    assert np.array_equal(lens.jacobians[-1], np.eye(model.cfg.dec_hidden, dtype=np.float64))
    assert np.array_equal(lens.diag_jacobians[-1], np.eye(model.cfg.dec_hidden, dtype=np.float64))
    # Causal self-attention couples p' > p, so cumulative J_0 differs from same-position diag_J_0.
    assert float(np.max(np.abs(lens.jacobians[0] - lens.diag_jacobians[0]))) > 1e-4

    enc_b, toks, plen = utterances[0]
    trace = model.forward_decoder(toks, enc_b, prompt_len=plen)

    logits_full = lens.apply(model, trace.hidden_states, mode="full")
    logits_diag = lens.apply(model, trace.hidden_states, mode="diag")
    logits_ll = lens.apply(model, trace.hidden_states, mode="logit_lens")

    assert logits_full.shape == (3, len(toks), model.cfg.dec_vocab)
    assert np.max(np.abs(logits_full[-1] - trace.logits)) < 1e-10
    assert np.max(np.abs(logits_diag[-1] - trace.logits)) < 1e-10
    assert np.max(np.abs(logits_ll[-1] - trace.logits)) < 1e-10

    with pytest.raises(ValueError, match="Unknown lens mode"):
        lens.apply(model, trace.hidden_states, mode="invalid_mode")

    lens_no_diag = CohereJacobianLens.fit(model, utterances[:2], dim_batch=6, compute_diag=False)
    with pytest.raises(ValueError, match="compute_diag=True"):
        lens_no_diag.apply(model, trace.hidden_states, mode="diag")


def test_law3_merge_associativity_and_exactness() -> None:
    """Law 3: Sharded fit + `merge([l1, l2])` equals combined fit to `< 1e-12`."""
    model = _DifferentiableDecoderMock(n_layers=2, d_dec=8, n_heads=2, d_ffn=12, seed=31)
    utterances = _make_utterances(model, n_utterances=5, seed=32)

    combined = CohereJacobianLens.fit(model, utterances, dim_batch=4, compute_diag=True)
    shard_a = CohereJacobianLens.fit(model, utterances[:2], dim_batch=4, compute_diag=True)
    shard_b = CohereJacobianLens.fit(model, utterances[2:4], dim_batch=4, compute_diag=True)
    shard_c = CohereJacobianLens.fit(model, utterances[4:], dim_batch=4, compute_diag=True)

    merged_all = CohereJacobianLens.merge([shard_a, shard_b, shard_c])
    merged_left = CohereJacobianLens.merge([CohereJacobianLens.merge([shard_a, shard_b]), shard_c])
    merged_right = CohereJacobianLens.merge([shard_a, CohereJacobianLens.merge([shard_b, shard_c])])

    assert merged_all.n_positions == combined.n_positions
    assert merged_all.n_utterances == combined.n_utterances
    assert np.max(np.abs(merged_all.jacobians - combined.jacobians)) < 1e-12
    assert np.max(np.abs(merged_all.diag_jacobians - combined.diag_jacobians)) < 1e-12
    assert np.max(np.abs(merged_left.jacobians - merged_right.jacobians)) < 1e-12

    # Mismatched model_sha256 must fail loudly.
    other_model = _DifferentiableDecoderMock(n_layers=2, d_dec=8, n_heads=2, d_ffn=12, seed=31, sha256="c" * 64)
    other_lens = CohereJacobianLens.fit(other_model, utterances[:1], dim_batch=4, compute_diag=True)
    with pytest.raises(ValueError, match="model_sha256"):
        CohereJacobianLens.merge([shard_a, other_lens])


def test_law4_save_load_bit_exact_round_trip(tmp_path: Path) -> None:
    """Law 4: `.npz` save/load round-trip is bit-exact for arrays and metadata."""
    model = _DifferentiableDecoderMock(n_layers=2, d_dec=8, n_heads=2, d_ffn=12, seed=41)
    utterances = _make_utterances(model, n_utterances=2, seed=42)
    lens = CohereJacobianLens.fit(model, utterances, dim_batch=4, compute_diag=True)

    out_path = lens.save(tmp_path / "lens.npz")
    loaded = CohereJacobianLens.load(out_path)

    assert np.array_equal(loaded.jacobians, lens.jacobians)
    assert np.array_equal(loaded.diag_jacobians, lens.diag_jacobians)
    assert loaded.n_positions == lens.n_positions
    assert loaded.n_utterances == lens.n_utterances
    assert loaded.model_sha256 == lens.model_sha256
    assert loaded.config_summary == lens.config_summary


def test_law5_exact_dla_telescoping_sum() -> None:
    """Law 5: `sum(a.dla for a in attributions) + dot(g_hL, h_0) == dot(g_hL, h_L)` to `< 1e-11`."""
    model = _DifferentiableDecoderMock(n_layers=2, d_dec=12, n_heads=3, d_ffn=16, seed=51)
    utterances = _make_utterances(model, n_utterances=3, seed=52)
    lens = CohereJacobianLens.fit(model, utterances, dim_batch=6, compute_diag=False)

    enc_b, toks, plen = utterances[0]
    trace = model.forward_decoder(toks, enc_b, prompt_len=plen)
    step_pos = plen
    target_id = 11
    contrast_id = model.tokenizer.eos_id

    attrs = compute_component_attributions(model, trace, step_pos, target_id, contrast_id, lens=lens)

    w_u = model.unembed_matrix()
    g_h_l = rmsnorm_vjp_local(
        trace.hidden_states[-1, step_pos],
        model.final_norm_weight(),
        w_u[target_id] - w_u[contrast_id],
        model.cfg.rms_norm_eps,
    )
    lhs = sum(a.dla for a in attrs) + float(np.dot(g_h_l, trace.hidden_states[0, step_pos]))
    rhs = float(np.dot(g_h_l, trace.hidden_states[-1, step_pos]))
    assert abs(lhs - rhs) < 1e-11

    # For final layer (l = L_dec - 1), J_{l+1} = J_L = I, so jdla == dla exactly.
    last_layer = model.cfg.dec_layers - 1
    for a in attrs:
        if a.layer == last_layer:
            assert abs(a.jdla - a.dla) < 1e-13


def _build_crazy_head_model() -> tuple[
    _DifferentiableDecoderMock,
    list[tuple[str, np.ndarray]],
    list[tuple[str, np.ndarray]],
]:
    """Builds a synthetic decoder where cross-attn head `(layer=1, head=2)` drives non-speech hallucinations."""
    d_dec = 12
    n_heads = 3
    dh = d_dec // n_heads
    model = _DifferentiableDecoderMock(n_layers=2, d_dec=d_dec, n_heads=n_heads, d_ffn=16, seed=77)
    rng = np.random.default_rng(78)

    # Orthonormal basis vectors in D_dec:
    #   e_eos   : EOS readout direction
    #   e_sp    : clean speech readout & acoustic direction
    #   e_hal   : hallucination readout direction
    #   e_ns_ac : non-speech trigger acoustic signature (orthogonal to speech!)
    basis, _ = np.linalg.qr(rng.standard_normal((d_dec, d_dec)))
    e_eos = basis[:, 0]
    e_sp = basis[:, 1]
    e_hal = basis[:, 2]
    e_ns_ac = basis[:, 3]

    eos_id = model.tokenizer.eos_id
    speech_tok = 10  # " hello"
    hal_tok = 12  # " thank"

    # Give small random embeddings and strong orthogonal directions for eos, speech_tok, hal_tok.
    model.embed = 0.05 * rng.standard_normal((model.cfg.dec_vocab, d_dec))
    model.embed[eos_id] = 2.0 * e_eos
    model.embed[speech_tok] = 2.0 * e_sp
    model.embed[hal_tok] = 2.0 * e_hal
    # Prompt final token ("<|en|>") starts biased mildly toward EOS so quiet non-speech stays quiet.
    prompt_ids = model.tokenizer.build_prompt_ids(PromptSpec(language="en"))
    model.embed[prompt_ids[-1]] = 0.8 * e_eos + 0.05 * rng.standard_normal((d_dec,))
    model.final_w = np.ones((d_dec,), dtype=np.float64)

    # Keep background weights gentle so injected circuits are clean & interpretable.
    model.w_sq *= 0.15
    model.w_sk *= 0.15
    model.w_sv *= 0.15
    model.w_so *= 0.15
    model.w_cq *= 0.15
    model.w_ck *= 0.15
    model.w_cv *= 0.15
    model.w_co *= 0.15
    model.w_gate *= 0.15
    model.w_up *= 0.15
    model.w_down *= 0.15

    # Speech-reading head ("cross", 0, 0): reads e_sp from encoder -> writes +e_sp - e_eos (speech decoding).
    model.w_cv[0, 0] = np.zeros((dh, d_dec), dtype=np.float64)
    model.w_cv[0, 0, 0, :] = e_sp
    model.w_co[0, 0] = np.zeros((d_dec, dh), dtype=np.float64)
    model.w_co[0, 0, :, 0] = 2.4 * e_sp - 0.8 * e_eos

    # Crazy hallucination head ("cross", 1, 2): reads e_ns_ac from non-speech triggers -> writes +e_hal - e_eos!
    # Because speech clips have 0 component along e_ns_ac, ablating ("cross", 1, 2) leaves speech almost untouched.
    model.w_cq[1, 2] = np.zeros((dh, d_dec), dtype=np.float64)
    model.w_ck[1, 2] = np.zeros((dh, d_dec), dtype=np.float64)
    model.w_cv[1, 2] = np.zeros((dh, d_dec), dtype=np.float64)
    model.w_cv[1, 2, 0, :] = e_ns_ac
    model.w_co[1, 2] = np.zeros((d_dec, dh), dtype=np.float64)
    model.w_co[1, 2, :, 0] = 3.5 * e_hal - 1.5 * e_eos

    # Build 6 non-speech clips (4 triggered hallucinations + 2 quiet clips) and 4 speech clips.
    # Pass 2D `[T_enc, D_dec]` arrays directly into `encode()` (supported by `_DifferentiableDecoderMock.encode`).
    nonspeech_clips: list[tuple[str, np.ndarray]] = []
    for idx in range(4):
        enc = np.tile(1.2 * e_ns_ac, (4, 1)) + 0.02 * rng.standard_normal((4, d_dec))
        nonspeech_clips.append((f"ns_trigger_{idx}", enc))
    for idx in range(2):
        enc = 0.02 * rng.standard_normal((4, d_dec))
        nonspeech_clips.append((f"ns_quiet_{idx}", enc))

    speech_clips: list[tuple[str, np.ndarray]] = []
    for idx in range(4):
        enc = np.tile(1.5 * e_sp, (5, 1)) + 0.02 * rng.standard_normal((5, d_dec))
        # Ensure orthogonal to e_ns_ac so crazy head is genuinely non-speech-selective.
        enc -= (enc @ e_ns_ac)[:, None] * e_ns_ac[None, :]
        speech_clips.append((f"speech_{idx}", enc))

    return model, nonspeech_clips, speech_clips


def test_law6_single_clip_trace_and_hallucination_audit_crazy_head() -> None:
    """Law 6: End-to-end single-clip trace (speech + immediate-EOS silence) and Calm-Whisper crazy-head audit."""
    model, nonspeech_clips, speech_clips = _build_crazy_head_model()
    prompt = PromptSpec(language="en")
    prompt_ids = model.tokenizer.build_prompt_ids(prompt)

    # Fit Jacobian lens on speech + non-speech utterances.
    fit_utts = []
    for _name, enc in speech_clips[:2] + nonspeech_clips[:2]:
        gen, _txt, tr = model.decode_greedy(enc, prompt, max_new_tokens=4)
        fit_utts.append((enc, list(tr.token_ids), tr.prompt_len))
    lens = CohereJacobianLens.fit(model, fit_utts, dim_batch=4, compute_diag=True)

    # 1. Single-clip trace on a speech clip.
    speech_report = trace_transcription(
        model,
        speech_clips[0][1],
        prompt,
        lens=lens,
        top_k=4,
        max_new_tokens=4,
        max_vjp_steps=4,
    )
    assert speech_report.telescoping_max_abs_err < 1e-12
    assert len(speech_report.steps) >= 1
    step0 = speech_report.steps[0]
    assert step0.pos == len(prompt_ids) - 1
    assert step0.predicted_id != model.tokenizer.eos_id
    assert step0.margin_vs_eos > 0.0
    assert len(step0.logit_lens) == model.cfg.dec_layers + 1
    assert step0.jacobian_lens is not None and len(step0.jacobian_lens) == model.cfg.dec_layers + 1
    assert len(step0.encoder_frame_vjp_norm) == speech_clips[0][1].shape[0]
    assert max(step0.encoder_frame_vjp_norm) > 0.0
    # Verify encoder_frame_vjp_norm matches central finite difference of step-0 margin w.r.t. enc_bridged.
    enc_sp = speech_clips[0][1].copy()
    eos_id = model.tokenizer.eos_id
    target_id = step0.predicted_id
    num_grad = np.zeros_like(enc_sp)
    h_eps = 1e-6
    for idx in np.ndindex(enc_sp.shape):
        ep = enc_sp.copy()
        em = enc_sp.copy()
        ep[idx] += h_eps
        em[idx] -= h_eps
        lp = model.forward_decoder(prompt_ids, ep, prompt_len=len(prompt_ids)).logits[-1]
        lm = model.forward_decoder(prompt_ids, em, prompt_len=len(prompt_ids)).logits[-1]
        num_grad[idx] = ((lp[target_id] - lp[eos_id]) - (lm[target_id] - lm[eos_id])) / (2.0 * h_eps)
    num_norms = np.linalg.norm(num_grad, axis=-1)
    assert np.max(np.abs(np.array(step0.encoder_frame_vjp_norm) - num_norms)) < 1e-7

    # Summary & JSON serialization must succeed cleanly.
    summary = speech_report.format_summary()
    assert "Telescoping max |err|" in summary
    json.dumps(speech_report.to_dict())

    # 2. Single-clip trace on a quiet non-speech clip (immediate EOS -> still traces step 0!).
    quiet_report = trace_transcription(
        model,
        nonspeech_clips[-1][1],
        prompt,
        lens=lens,
        top_k=4,
        max_new_tokens=4,
        max_vjp_steps=4,
    )
    assert quiet_report.telescoping_max_abs_err < 1e-12
    assert len(quiet_report.steps) == 1
    q0 = quiet_report.steps[0]
    assert q0.pos == len(prompt_ids) - 1
    assert q0.predicted_id == eos_id
    assert q0.margin_vs_eos < 0.0
    assert any(abs(a.jdla) > 0.0 for a in q0.attributions)
    assert len(q0.encoder_frame_vjp_norm) == nonspeech_clips[-1][1].shape[0]
    assert max(q0.encoder_frame_vjp_norm) > 0.0

    # 3. Hallucination audit must pinpoint injected crazy head ("cross", 1, 2) as #1 and prove ablation reduces HR!
    audit_report, cal_pack = audit_hallucinations(
        model,
        nonspeech_clips,
        speech_clips,
        prompt,
        lens=lens,
        ablate_top_k=4,
        max_new_tokens=4,
    )
    assert audit_report.n_nonspeech == 6
    assert audit_report.n_hallucinated == 4
    assert abs(audit_report.hallucination_rate - (4.0 / 6.0)) < 1e-12
    assert audit_report.mean_step0_margin_hal > 0.0
    assert audit_report.mean_step0_margin_quiet < 0.0
    assert len(audit_report.hallucinated_examples) == 4
    assert len(audit_report.ffn_layer_scores) == model.cfg.dec_layers

    top_head = audit_report.head_scores[0]
    assert (top_head.kind, top_head.layer, top_head.head) == ("cross", 1, 2)
    assert top_head.mean_hal_jdla > 0.5
    assert top_head.ablation_hr_delta is not None and top_head.ablation_hr_delta < -0.5
    assert top_head.ablation_speech_kl is not None and top_head.ablation_speech_kl < 1e-3

    # Non-ablated tail heads carry None for ablation metrics.
    assert audit_report.head_scores[-1].ablation_hr_delta is None
    assert audit_report.head_scores[-1].ablation_speech_kl is None

    # Verify JSON serialization of report.
    json.dumps(audit_report.to_dict())

    # Verify calibration_pack invariants for weight_edit.py.
    assert cal_pack["n_hal_clips"] == 4
    assert cal_pack["n_speech_tokens"] > 0
    assert cal_pack["ffn_input_space"] == "down_proj"
    assert cal_pack["ffn_input_dim"] == model.cfg.dec_ffn
    for layer in range(model.cfg.dec_layers):
        cov = cal_pack["ffn_cov_speech"][layer]
        assert cov.shape == (model.cfg.dec_ffn, model.cfg.dec_ffn)
        assert np.max(np.abs(cov - cov.T)) < 1e-12
        eigvals = np.linalg.eigvalsh(cov)
        assert float(np.min(eigvals)) >= -1e-12

        x_hal = cal_pack["ffn_x_hal"][layer]
        dy_eos = cal_pack["delta_y_eos"][layer]
        hal_dir = cal_pack["hal_direction"][layer]
        assert x_hal.shape == (4, model.cfg.dec_ffn)
        assert dy_eos.shape == (4, model.cfg.dec_hidden)
        assert hal_dir.shape == (model.cfg.dec_hidden,)
        assert abs(float(np.linalg.norm(hal_dir)) - 1.0) < 1e-12
        assert np.all(np.isfinite(dy_eos))
        assert float(np.min(np.linalg.norm(dy_eos, axis=-1))) > 0.0


def test_edge_cases_zero_gen_prompt_fallback_and_custom_overlay_builder() -> None:
    """Covers 0-generated-token fit fallback, `lens=None` tracing, and custom `overlay_builder`."""
    model, nonspeech_clips, speech_clips = _build_crazy_head_model()
    prompt = PromptSpec(language="en")
    prompt_ids = model.tokenizer.build_prompt_ids(prompt)

    # 0 generated tokens (prompt-only) falls back to position `prompt_len - 1`.
    lens_prompt_only = CohereJacobianLens.fit(
        model,
        [(speech_clips[0][1], prompt_ids, len(prompt_ids))],
        dim_batch=4,
        skip_prompt=True,
        skip_last=True,
        compute_diag=False,
    )
    assert lens_prompt_only.n_positions == 1
    assert np.array_equal(lens_prompt_only.jacobians[-1], np.eye(model.cfg.dec_hidden, dtype=np.float64))

    # Tracing with lens=None and max_vjp_steps=0 produces empty encoder_frame_vjp_norm and jdla == dla.
    report_no_lens = trace_transcription(
        model,
        speech_clips[0][1],
        prompt,
        lens=None,
        max_new_tokens=2,
        max_vjp_steps=0,
    )
    assert report_no_lens.steps[0].jacobian_lens is None
    assert report_no_lens.steps[0].encoder_frame_vjp_norm == ()
    for attr in report_no_lens.steps[0].attributions:
        assert abs(attr.jdla - attr.dla) < 1e-15

    # Custom overlay_builder receives exact head_scales keys during audit_hallucinations.
    seen_scales: list[dict[tuple[str, int, int], float]] = []

    @dataclass(frozen=True)
    class _CustomOverlay:
        head_scales: dict[tuple[str, int, int], float]

    def _builder(scales: dict[tuple[str, int, int], float]) -> _CustomOverlay:
        seen_scales.append(dict(scales))
        return _CustomOverlay(head_scales=scales)

    audit_report, _pack = audit_hallucinations(
        model,
        nonspeech_clips[:2],
        speech_clips[:1],
        prompt,
        lens=None,
        ablate_top_k=2,
        overlay_builder=_builder,
        max_new_tokens=3,
    )
    assert len(seen_scales) == 2
    assert ("cross", 1, 2) in seen_scales[0]
    assert audit_report.head_scores[0].ablation_hr_delta is not None
    assert audit_report.head_scores[0].ablation_hr_delta < 0.0
