"""Eternal mathematical-law and end-to-end tests for model-agnostic `ane_weights.interp`."""

from __future__ import annotations

import json
import math
import struct
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ane_weights.interp import (
    ActivationPatch,
    AsrDecoderAdapter,
    DecoderSpec,
    JacobianLens,
    SequentialEditConfig,
    SimQuantMode,
    SubblockCotangents,
    WeightEditEffect,
    WeightEditEvent,
    WeightEditFSM,
    WeightEditState,
    bf16_round_f64,
    build_head_calming_deltas,
    collect_speech_covariances,
    compare_checkpoints,
    compare_jacobian_lenses,
    compute_component_attributions,
    compute_mel_band_occlusion,
    compute_teacher_forced_kl,
    encode_bf16_rne,
    estimate_jacobian_sketch,
    export_edited_checkpoint,
    kl_divergence_from_logits_f64,
    linear_cka,
    make_quant_simulated_overlay,
    matrix8_round_f64,
    prepare_covariance,
    render_diff_html,
    render_diff_markdown,
    render_trace_html,
    render_trace_markdown,
    run_causal_patch_experiment,
    softmax_f64,
    solve_nullspace_weight_edit,
    solve_rank1_concept_erasure,
    solve_sequential_exact_vjp,
    trace_transcription,
    verify_edited_checkpoint_diff,
    weight_edit_step,
)
from ane_weights.safetensors_io import STOCK_SAFETENSORS_NAME, sha256_file


def _layernorm_f64(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    mean = np.mean(x64, axis=-1, keepdims=True)
    xc = x64 - mean
    var = np.mean(xc * xc, axis=-1, keepdims=True)
    inv_std = 1.0 / np.sqrt(var + eps)
    return xc * inv_std * gamma + beta


def _layernorm_vjp_f64(
    x: np.ndarray,
    gamma: np.ndarray,
    grad_out: np.ndarray,
    eps: float = 1e-5,
) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    g64 = np.asarray(grad_out, dtype=np.float64)
    mean = np.mean(x64, axis=-1, keepdims=True)
    xc = x64 - mean
    var = np.mean(xc * xc, axis=-1, keepdims=True)
    inv_std = 1.0 / np.sqrt(var + eps)
    x_hat = xc * inv_std
    u = g64 * gamma
    return inv_std * (u - np.mean(u, axis=-1, keepdims=True) - x_hat * np.mean(u * x_hat, axis=-1, keepdims=True))


@dataclass(frozen=True)
class ToyOverlay:
    head_scales: dict[tuple[str, int, int], float] = field(default_factory=dict)
    delta_weights: dict[str, np.ndarray] = field(default_factory=dict)


@dataclass(frozen=True)
class ToyLayerCache:
    x_self_in: np.ndarray
    x_self_norm: np.ndarray
    sq: np.ndarray
    sk: np.ndarray
    sv: np.ndarray
    p_self: np.ndarray
    x_cross_in: np.ndarray
    x_cross_norm: np.ndarray
    cq: np.ndarray
    ck: np.ndarray
    cv: np.ndarray
    p_cross: np.ndarray
    x_ffn_in: np.ndarray
    x_ffn_norm: np.ndarray
    ffn_pre_act: np.ndarray
    ffn_mid: np.ndarray


@dataclass(frozen=True)
class ToyTrace:
    token_ids: tuple[int, ...]
    prompt_len: int
    hidden_states: np.ndarray
    logits: np.ndarray
    self_deltas: np.ndarray
    cross_deltas: np.ndarray
    ffn_deltas: np.ndarray
    self_attn_probs: np.ndarray
    cross_attn_probs: np.ndarray
    layer_caches: tuple[ToyLayerCache, ...]


class ToyLayerNormAsrAdapter:
    """Non-Cohere toy LayerNorm + tanh-MLP ASR decoder proving strict model-agnosticism of `ane_weights.interp`."""

    def __init__(self, *, seed: int = 42, dec_layers: int = 2, dec_hidden: int = 12, dec_q_heads: int = 2) -> None:
        rng = np.random.default_rng(seed)
        d = dec_hidden
        hd = d // dec_q_heads
        ffn = d * 2
        vocab = 16
        self._spec = DecoderSpec(
            dec_layers=dec_layers,
            dec_hidden=d,
            dec_q_heads=dec_q_heads,
            dec_head_dim=hd,
            dec_ffn=ffn,
            dec_vocab=vocab,
            model_family="toy_layernorm_asr",
        )
        self._vocab = ["<eos>", "<bos>", "<lang:en>", "<lang:fr>"] + [f"w{i}" for i in range(vocab - 4)]
        self._eos_id = 0
        self.checkpoint_sha256 = f"toy_sha_{seed}"
        self._eps = 1e-5

        w: dict[str, np.ndarray] = {}
        w["embed.weight"] = rng.normal(scale=0.35, size=(vocab, d))
        w["final_norm.gamma"] = 1.0 + rng.normal(scale=0.05, size=(d,))
        w["final_norm.beta"] = rng.normal(scale=0.05, size=(d,))
        w["enc_proj.weight"] = rng.normal(scale=0.3, size=(d, 16))
        for layer in range(dec_layers):
            p = f"dec.layers.{layer}."
            for sub in ("self_norm", "cross_norm", "ffn_norm"):
                w[p + f"{sub}.gamma"] = 1.0 + rng.normal(scale=0.05, size=(d,))
                w[p + f"{sub}.beta"] = rng.normal(scale=0.03, size=(d,))
            for attn in ("self_attn", "cross_attn"):
                for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    w[p + f"{attn}.{proj}.weight"] = rng.normal(scale=0.25, size=(d, d))
            w[p + "ffn.up_proj.weight"] = rng.normal(scale=0.3, size=(ffn, d))
            w[p + "ffn.up_proj.bias"] = rng.normal(scale=0.05, size=(ffn,))
            w[p + "ffn.down_proj.weight"] = rng.normal(scale=0.25, size=(d, ffn))
            w[p + "ffn.down_proj.bias"] = rng.normal(scale=0.03, size=(d,))
        self._weights = w

    @property
    def spec(self) -> DecoderSpec:
        return self._spec

    @property
    def eos_id(self) -> int:
        return self._eos_id

    def build_prompt_ids(self, prompt: Any) -> list[int]:
        if isinstance(prompt, str):
            lang_id = 2 if prompt == "en" else 3
            return [1, lang_id]
        return [int(t) for t in prompt]

    def decode_tokens(self, token_ids: Sequence[int], *, skip_special: bool = True) -> str:
        pieces = []
        for tid in token_ids:
            t = int(tid)
            if skip_special and t < 4:
                continue
            pieces.append(self._vocab[t])
        return " ".join(pieces)

    def token_str(self, token_id: int) -> str:
        return self._vocab[int(token_id)]

    def silence_token_ids(self) -> frozenset[int]:
        return frozenset({self._eos_id})

    def contrast_stop_id(self, logits: np.ndarray) -> int:
        return self._eos_id

    def is_empty_output(self, gen_ids: Sequence[int], text: str, logits0: np.ndarray | None = None) -> bool:
        if text.strip():
            return False
        return all(int(t) in self.silence_token_ids() for t in gen_ids)

    def ffn_down_key(self, layer_idx: int) -> str:
        return f"dec.layers.{layer_idx}.ffn.down_proj.weight"

    def o_proj_key(self, kind: str, layer_idx: int) -> str:
        name = "self_attn" if kind == "self" else "cross_attn"
        return f"dec.layers.{layer_idx}.{name}.o_proj.weight"

    def make_overlay(
        self,
        *,
        head_scales: dict[tuple[str, int, int], float] | None = None,
        delta_weights: dict[str, np.ndarray] | None = None,
    ) -> ToyOverlay:
        return ToyOverlay(
            head_scales={} if head_scales is None else dict(head_scales),
            delta_weights=(
                {} if delta_weights is None else {k: np.array(v, copy=True) for k, v in delta_weights.items()}
            ),
        )

    def get_weight(self, key: str, *, overlay: ToyOverlay | None = None) -> np.ndarray:
        w = self._weights[key]
        if overlay is None:
            return w
        out = w + overlay.delta_weights[key] if key in overlay.delta_weights else w.copy()
        hd = self._spec.dec_head_dim
        for (kind, layer_idx, head_idx), scale in overlay.head_scales.items():
            if self.o_proj_key(kind, layer_idx) == key:
                out[:, head_idx * hd : (head_idx + 1) * hd] *= float(scale)
        return out

    def encode(self, audio: np.ndarray, *, compute_aux: bool = False) -> np.ndarray:
        pcm = np.asarray(audio, dtype=np.float64)
        frame_len = max(16, pcm.size // 6)
        n_frames = max(2, pcm.size // frame_len)
        feats = np.zeros((n_frames, 16), dtype=np.float64)
        for i in range(n_frames):
            seg = pcm[i * frame_len : (i + 1) * frame_len]
            mag = np.abs(np.fft.rfft(seg, n=30))
            feats[i] = np.log1p(mag[:16])
        return feats @ self._weights["enc_proj.weight"].T

    def project_to_logits(self, h_final: np.ndarray, *, overlay: ToyOverlay | None = None) -> np.ndarray:
        g = self.get_weight("final_norm.gamma", overlay=overlay)
        b = self.get_weight("final_norm.beta", overlay=overlay)
        wu = self.get_weight("embed.weight", overlay=overlay)
        return _layernorm_f64(h_final, g, b, self._eps) @ wu.T

    def logit_diff_vjp(
        self,
        h_final: np.ndarray,
        target_id: int,
        contrast_id: int,
        *,
        overlay: ToyOverlay | None = None,
    ) -> np.ndarray:
        g = self.get_weight("final_norm.gamma", overlay=overlay)
        wu = self.get_weight("embed.weight", overlay=overlay)
        grad_out = wu[int(target_id)] - wu[int(contrast_id)]
        return _layernorm_vjp_f64(h_final, g, grad_out, self._eps)

    def extract_linear_inputs(self, trace: ToyTrace, layer_idx: int, *, target: str = "ffn_down") -> np.ndarray:
        if target != "ffn_down":
            raise ValueError(f"Unsupported linear input target {target!r}")
        return np.asarray(trace.layer_caches[layer_idx].ffn_mid, dtype=np.float64)

    def forward_decoder(
        self,
        token_ids: Sequence[int],
        enc_bridged: np.ndarray,
        *,
        prompt_len: int,
        overlay: ToyOverlay | None = None,
        patch: ActivationPatch | None = None,
    ) -> ToyTrace:
        toks = tuple(int(t) for t in token_ids)
        t_dec = len(toks)
        enc = np.array(enc_bridged, dtype=np.float64, copy=True)
        t_enc = enc.shape[0]
        if patch is not None:
            patch.validate_against(self._spec, t_dec=t_dec, t_enc=t_enc)
            for frame_idx, vec in patch.enc_bridged.items():
                enc[frame_idx] = vec

        l_cnt = self._spec.dec_layers
        d = self._spec.dec_hidden
        h_cnt = self._spec.dec_q_heads
        hd = self._spec.dec_head_dim
        inv_sqrt_hd = 1.0 / math.sqrt(hd)
        causal_mask = np.triu(np.full((t_dec, t_dec), -np.inf, dtype=np.float64), k=1)

        hidden_states = np.empty((l_cnt + 1, t_dec, d), dtype=np.float64)
        self_deltas = np.empty((l_cnt, h_cnt, t_dec, d), dtype=np.float64)
        cross_deltas = np.empty((l_cnt, h_cnt, t_dec, d), dtype=np.float64)
        ffn_deltas = np.empty((l_cnt, t_dec, d), dtype=np.float64)
        self_attn_probs = np.empty((l_cnt, h_cnt, t_dec, t_dec), dtype=np.float64)
        cross_attn_probs = np.empty((l_cnt, h_cnt, t_dec, t_enc), dtype=np.float64)
        caches: list[ToyLayerCache] = []

        emb = self.get_weight("embed.weight", overlay=overlay)
        h = emb[list(toks)].copy()
        if patch is not None:
            for (l_idx, pos), vec in patch.hidden_states.items():
                if l_idx == 0:
                    h[pos] = vec
        hidden_states[0] = h

        for layer in range(l_cnt):
            p = f"dec.layers.{layer}."
            x_self_in = h.copy()
            x_self_norm = _layernorm_f64(
                x_self_in,
                self.get_weight(p + "self_norm.gamma", overlay=overlay),
                self.get_weight(p + "self_norm.beta", overlay=overlay),
                self._eps,
            )
            sq = (x_self_norm @ self.get_weight(p + "self_attn.q_proj.weight", overlay=overlay).T).reshape(
                t_dec, h_cnt, hd
            ).transpose(1, 0, 2)
            sk = (x_self_norm @ self.get_weight(p + "self_attn.k_proj.weight", overlay=overlay).T).reshape(
                t_dec, h_cnt, hd
            ).transpose(1, 0, 2)
            sv = (x_self_norm @ self.get_weight(p + "self_attn.v_proj.weight", overlay=overlay).T).reshape(
                t_dec, h_cnt, hd
            ).transpose(1, 0, 2)
            s_scores = (sq * inv_sqrt_hd) @ sk.transpose(0, 2, 1) + causal_mask[None, :, :]
            p_self = softmax_f64(s_scores)
            ctx_s = p_self @ sv
            w_so = self.get_weight(p + "self_attn.o_proj.weight", overlay=overlay)
            for qh in range(h_cnt):
                self_deltas[layer, qh] = ctx_s[qh] @ w_so[:, qh * hd : (qh + 1) * hd].T
                if patch is not None:
                    for pos in range(t_dec):
                        if (layer, qh, pos) in patch.self_head_deltas:
                            self_deltas[layer, qh, pos] = patch.self_head_deltas[(layer, qh, pos)]
            self_attn_probs[layer] = p_self
            x_cross_in = x_self_in + np.sum(self_deltas[layer], axis=0)

            x_cross_norm = _layernorm_f64(
                x_cross_in,
                self.get_weight(p + "cross_norm.gamma", overlay=overlay),
                self.get_weight(p + "cross_norm.beta", overlay=overlay),
                self._eps,
            )
            cq = (x_cross_norm @ self.get_weight(p + "cross_attn.q_proj.weight", overlay=overlay).T).reshape(
                t_dec, h_cnt, hd
            ).transpose(1, 0, 2)
            ck = (enc @ self.get_weight(p + "cross_attn.k_proj.weight", overlay=overlay).T).reshape(
                t_enc, h_cnt, hd
            ).transpose(1, 0, 2)
            cv = (enc @ self.get_weight(p + "cross_attn.v_proj.weight", overlay=overlay).T).reshape(
                t_enc, h_cnt, hd
            ).transpose(1, 0, 2)
            c_scores = (cq * inv_sqrt_hd) @ ck.transpose(0, 2, 1)
            p_cross = softmax_f64(c_scores)
            ctx_c = p_cross @ cv
            w_co = self.get_weight(p + "cross_attn.o_proj.weight", overlay=overlay)
            for qh in range(h_cnt):
                cross_deltas[layer, qh] = ctx_c[qh] @ w_co[:, qh * hd : (qh + 1) * hd].T
                if patch is not None:
                    for pos in range(t_dec):
                        if (layer, qh, pos) in patch.cross_head_deltas:
                            cross_deltas[layer, qh, pos] = patch.cross_head_deltas[(layer, qh, pos)]
            cross_attn_probs[layer] = p_cross
            x_ffn_in = x_cross_in + np.sum(cross_deltas[layer], axis=0)

            x_ffn_norm = _layernorm_f64(
                x_ffn_in,
                self.get_weight(p + "ffn_norm.gamma", overlay=overlay),
                self.get_weight(p + "ffn_norm.beta", overlay=overlay),
                self._eps,
            )
            pre = x_ffn_norm @ self.get_weight(p + "ffn.up_proj.weight", overlay=overlay).T + self.get_weight(
                p + "ffn.up_proj.bias", overlay=overlay
            )
            mid = np.tanh(pre)
            ffn_out = mid @ self.get_weight(p + "ffn.down_proj.weight", overlay=overlay).T + self.get_weight(
                p + "ffn.down_proj.bias", overlay=overlay
            )
            if patch is not None:
                for pos in range(t_dec):
                    if (layer, pos) in patch.ffn_deltas:
                        ffn_out[pos] = patch.ffn_deltas[(layer, pos)]
            ffn_deltas[layer] = ffn_out
            h = x_ffn_in + ffn_out
            if patch is not None:
                for (l_idx, pos), vec in patch.hidden_states.items():
                    if l_idx == layer + 1:
                        h[pos] = vec
            hidden_states[layer + 1] = h

            caches.append(
                ToyLayerCache(
                    x_self_in=x_self_in,
                    x_self_norm=x_self_norm,
                    sq=sq,
                    sk=sk,
                    sv=sv,
                    p_self=p_self,
                    x_cross_in=x_cross_in,
                    x_cross_norm=x_cross_norm,
                    cq=cq,
                    ck=ck,
                    cv=cv,
                    p_cross=p_cross,
                    x_ffn_in=x_ffn_in,
                    x_ffn_norm=x_ffn_norm,
                    ffn_pre_act=pre,
                    ffn_mid=mid,
                )
            )

        logits = self.project_to_logits(h, overlay=overlay)
        return ToyTrace(
            token_ids=toks,
            prompt_len=int(prompt_len),
            hidden_states=hidden_states,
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
        prompt: Any,
        *,
        max_new_tokens: int = 128,
        overlay: ToyOverlay | None = None,
        patch: ActivationPatch | None = None,
    ) -> tuple[list[int], str, ToyTrace]:
        prompt_ids = self.build_prompt_ids(prompt)
        gen: list[int] = []
        for _ in range(max_new_tokens):
            tr = self.forward_decoder(
                prompt_ids + gen, enc_bridged, prompt_len=len(prompt_ids), overlay=overlay, patch=patch
            )
            nxt = int(np.argmax(tr.logits[-1]))
            if nxt == self._eos_id:
                break
            gen.append(nxt)
        final_trace = self.forward_decoder(
            prompt_ids + gen, enc_bridged, prompt_len=len(prompt_ids), overlay=overlay, patch=patch
        )
        return gen, self.decode_tokens(gen, skip_special=True), final_trace

    def decoder_vjp(
        self,
        trace: ToyTrace,
        enc_bridged: np.ndarray,
        cotangent_h_final: np.ndarray,
        *,
        overlay: ToyOverlay | None = None,
        compute_enc_grad: bool = True,
        return_subblock_grads: bool = False,
        accumulate_fp64: bool = False,
    ) -> Any:
        cot = np.asarray(cotangent_h_final, dtype=np.float64)
        squeezed = cot.ndim == 2
        if squeezed:
            cot = cot[None, :, :]
        batch, t_dec, d = cot.shape
        t_enc = enc_bridged.shape[0]
        l_cnt = self._spec.dec_layers
        h_cnt = self._spec.dec_q_heads
        hd = self._spec.dec_head_dim
        inv_sqrt_hd = 1.0 / math.sqrt(hd)

        grad_h_layers = np.empty((batch, l_cnt + 1, t_dec, d), dtype=np.float64)
        grad_enc = np.zeros((batch, t_enc, d), dtype=np.float64)
        after_self = np.empty((batch, l_cnt, t_dec, d), dtype=np.float64)
        after_cross = np.empty((batch, l_cnt, t_dec, d), dtype=np.float64)
        after_ffn = np.empty((batch, l_cnt, t_dec, d), dtype=np.float64)

        g_h = cot.copy()
        grad_h_layers[:, l_cnt] = g_h

        for layer in range(l_cnt - 1, -1, -1):
            p = f"dec.layers.{layer}."
            cache = trace.layer_caches[layer]
            after_ffn[:, layer] = g_h

            # 1. FFN VJP
            w_down = self.get_weight(p + "ffn.down_proj.weight", overlay=overlay)
            w_up = self.get_weight(p + "ffn.up_proj.weight", overlay=overlay)
            g_ffn_norm = self.get_weight(p + "ffn_norm.gamma", overlay=overlay)
            g_mid = g_h @ w_down
            dtanh = 1.0 - cache.ffn_mid * cache.ffn_mid
            g_pre = g_mid * dtanh[None, :, :]
            g_x_ffn_norm = g_pre @ w_up
            g_h = g_h + _layernorm_vjp_f64(cache.x_ffn_in, g_ffn_norm, g_x_ffn_norm, self._eps)
            after_cross[:, layer] = g_h

            # 2. Cross-attention VJP
            w_co = self.get_weight(p + "cross_attn.o_proj.weight", overlay=overlay)
            w_cq = self.get_weight(p + "cross_attn.q_proj.weight", overlay=overlay)
            g_cross_norm = self.get_weight(p + "cross_norm.gamma", overlay=overlay)
            g_ctx_c = (g_h @ w_co).reshape(batch, t_dec, h_cnt, hd).transpose(0, 2, 1, 3)
            g_p_c = g_ctx_c @ cache.cv.transpose(0, 2, 1)
            dot_c = np.sum(g_p_c * cache.p_cross[None, :, :, :], axis=-1, keepdims=True)
            g_s_c = cache.p_cross[None, :, :, :] * (g_p_c - dot_c)
            g_cq = (g_s_c @ cache.ck) * inv_sqrt_hd
            g_cq_flat = g_cq.transpose(0, 2, 1, 3).reshape(batch, t_dec, d)
            g_x_cross_norm = g_cq_flat @ w_cq
            if compute_enc_grad:
                w_ck = self.get_weight(p + "cross_attn.k_proj.weight", overlay=overlay)
                w_cv = self.get_weight(p + "cross_attn.v_proj.weight", overlay=overlay)
                g_cv = cache.p_cross.transpose(0, 2, 1) @ g_ctx_c
                g_ck = (g_s_c.transpose(0, 1, 3, 2) @ cache.cq) * inv_sqrt_hd
                g_ck_flat = g_ck.transpose(0, 2, 1, 3).reshape(batch, t_enc, d)
                g_cv_flat = g_cv.transpose(0, 2, 1, 3).reshape(batch, t_enc, d)
                grad_enc += g_ck_flat @ w_ck + g_cv_flat @ w_cv
            g_h = g_h + _layernorm_vjp_f64(cache.x_cross_in, g_cross_norm, g_x_cross_norm, self._eps)
            after_self[:, layer] = g_h

            # 3. Causal self-attention VJP
            w_so = self.get_weight(p + "self_attn.o_proj.weight", overlay=overlay)
            w_sq = self.get_weight(p + "self_attn.q_proj.weight", overlay=overlay)
            w_sk = self.get_weight(p + "self_attn.k_proj.weight", overlay=overlay)
            w_sv = self.get_weight(p + "self_attn.v_proj.weight", overlay=overlay)
            g_self_norm = self.get_weight(p + "self_norm.gamma", overlay=overlay)
            g_ctx_s = (g_h @ w_so).reshape(batch, t_dec, h_cnt, hd).transpose(0, 2, 1, 3)
            g_p_s = g_ctx_s @ cache.sv.transpose(0, 2, 1)
            g_sv = cache.p_self.transpose(0, 2, 1) @ g_ctx_s
            dot_s = np.sum(g_p_s * cache.p_self[None, :, :, :], axis=-1, keepdims=True)
            g_s_s = cache.p_self[None, :, :, :] * (g_p_s - dot_s)
            g_sq = (g_s_s @ cache.sk) * inv_sqrt_hd
            g_sk = (g_s_s.transpose(0, 1, 3, 2) @ cache.sq) * inv_sqrt_hd
            g_sq_flat = g_sq.transpose(0, 2, 1, 3).reshape(batch, t_dec, d)
            g_sk_flat = g_sk.transpose(0, 2, 1, 3).reshape(batch, t_dec, d)
            g_sv_flat = g_sv.transpose(0, 2, 1, 3).reshape(batch, t_dec, d)
            g_x_self_norm = g_sq_flat @ w_sq + g_sk_flat @ w_sk + g_sv_flat @ w_sv
            g_h = g_h + _layernorm_vjp_f64(cache.x_self_in, g_self_norm, g_x_self_norm, self._eps)
            grad_h_layers[:, layer] = g_h

        if squeezed:
            grad_h_out = grad_h_layers[0]
            grad_enc_out = grad_enc[0]
            sub = SubblockCotangents(after_self=after_self[0], after_cross=after_cross[0], after_ffn=after_ffn[0])
        else:
            grad_h_out = grad_h_layers
            grad_enc_out = grad_enc
            sub = SubblockCotangents(after_self=after_self, after_cross=after_cross, after_ffn=after_ffn)
        if return_subblock_grads:
            return grad_h_out, grad_enc_out, sub
        return grad_h_out, grad_enc_out


def test_protocol_conformance_and_activation_patch_validation() -> None:
    adapter = ToyLayerNormAsrAdapter(seed=7)
    assert isinstance(adapter, AsrDecoderAdapter)
    empty = ActivationPatch()
    assert empty.is_empty()
    p = ActivationPatch(ffn_deltas={(0, 1): np.ones(adapter.spec.dec_hidden)})
    assert not p.is_empty()
    p.validate_against(adapter.spec, t_dec=3, t_enc=4)
    with pytest.raises(ValueError, match="out of bounds"):
        p.validate_against(adapter.spec, t_dec=1, t_enc=4)
    with pytest.raises(ValueError, match="non-finite"):
        ActivationPatch(ffn_deltas={(0, 0): np.array([np.nan] * adapter.spec.dec_hidden)})


def test_law1_exact_h0_plus_dla_telescoping() -> None:
    """Law 1: `h_0 + sum(self + cross + ffn)` DLA telescopes to `dot(g_hL, h_L)` to `< 1e-11`."""
    adapter = ToyLayerNormAsrAdapter(seed=11)
    rng = np.random.default_rng(11)
    enc = rng.normal(size=(5, adapter.spec.dec_hidden))
    trace = adapter.forward_decoder([1, 2, 5, 7], enc, prompt_len=2)
    pos = 3
    g_h_final = adapter.logit_diff_vjp(trace.hidden_states[-1, pos], target_id=6, contrast_id=0)
    attrs, tele_err, _ = compute_component_attributions(trace, g_h_final, step_pos=pos)
    assert any(a.kind == "embed" for a in attrs)
    assert tele_err < 1e-11


def test_law2_exact_subblock_jdla_matches_finite_difference_and_beats_post_layer() -> None:
    """Law 2: Exact sub-block J-DLA matches finite-difference directional derivative `< 1e-6`, beating post-layer J."""
    adapter = ToyLayerNormAsrAdapter(seed=23, dec_layers=2)
    rng = np.random.default_rng(23)
    enc = rng.normal(size=(4, adapter.spec.dec_hidden))
    toks = [1, 2, 6]
    pos = 2
    target_id, contrast_id = 7, 0
    trace = adapter.forward_decoder(toks, enc, prompt_len=2)
    g_h_final = adapter.logit_diff_vjp(trace.hidden_states[-1, pos], target_id, contrast_id)
    cot = np.zeros((len(toks), adapter.spec.dec_hidden), dtype=np.float64)
    cot[pos] = g_h_final
    grad_h, _, sub_grads = adapter.decoder_vjp(trace, enc, cot, return_subblock_grads=True)

    attrs_sub, _, _ = compute_component_attributions(
        trace, g_h_final, step_pos=pos, subblock_grads=sub_grads, exact_vjp_grad_h=grad_h
    )
    attrs_post, _, _ = compute_component_attributions(
        trace, g_h_final, step_pos=pos, subblock_grads=None, exact_vjp_grad_h=grad_h
    )
    map_sub = {(a.kind, a.layer, a.head): a.jdla for a in attrs_sub}
    map_post = {(a.kind, a.layer, a.head): a.jdla for a in attrs_post}

    eps = 1e-6
    sub_errs: list[float] = []
    post_errs: list[float] = []
    for layer in range(adapter.spec.dec_layers):
        for head in range(adapter.spec.dec_q_heads):
            base_s = trace.self_deltas[layer, head, pos]
            p_plus = ActivationPatch(self_head_deltas={(layer, head, pos): (1.0 + eps) * base_s})
            p_minus = ActivationPatch(self_head_deltas={(layer, head, pos): (1.0 - eps) * base_s})
            tr_p = adapter.forward_decoder(toks, enc, prompt_len=2, patch=p_plus)
            tr_m = adapter.forward_decoder(toks, enc, prompt_len=2, patch=p_minus)
            fd = float(
                (tr_p.logits[pos, target_id] - tr_p.logits[pos, contrast_id])
                - (tr_m.logits[pos, target_id] - tr_m.logits[pos, contrast_id])
            ) / (2.0 * eps)
            sub_errs.append(abs(map_sub[("self_head", layer, head)] - fd))
            post_errs.append(abs(map_post[("self_head", layer, head)] - fd))

            base_c = trace.cross_deltas[layer, head, pos]
            c_plus = ActivationPatch(cross_head_deltas={(layer, head, pos): (1.0 + eps) * base_c})
            c_minus = ActivationPatch(cross_head_deltas={(layer, head, pos): (1.0 - eps) * base_c})
            tr_p = adapter.forward_decoder(toks, enc, prompt_len=2, patch=c_plus)
            tr_m = adapter.forward_decoder(toks, enc, prompt_len=2, patch=c_minus)
            fd_c = float(
                (tr_p.logits[pos, target_id] - tr_p.logits[pos, contrast_id])
                - (tr_m.logits[pos, target_id] - tr_m.logits[pos, contrast_id])
            ) / (2.0 * eps)
            sub_errs.append(abs(map_sub[("cross_head", layer, head)] - fd_c))
            post_errs.append(abs(map_post[("cross_head", layer, head)] - fd_c))

    assert max(sub_errs) < 1e-6, f"Exact subblock J-DLA finite-diff error too large: {max(sub_errs)}"
    assert max(sub_errs) < 1e-3 * max(post_errs), (
        f"Expected subblock to beat post-layer: {max(sub_errs)} vs {max(post_errs)}"
    )


def test_law3_woodbury_dual_matches_primal_and_exact_nullspace_invariance() -> None:
    """Law 3: Dual/Woodbury solve matches primal to `< 1e-10` and preserves speech span to `< 1e-12`."""
    rng = np.random.default_rng(103)
    d_out, d_in, k_speech, n_edit = 16, 48, 10, 6
    w_orig = rng.normal(scale=0.5, size=(d_out, d_in))
    x_speech = rng.normal(size=(k_speech, d_in))
    c0 = (x_speech.T @ x_speech) / float(k_speech)
    x_edit = rng.normal(size=(n_edit, d_in))
    delta_y = rng.normal(size=(n_edit, d_out))
    lam_reg = 1e-2

    cov_spec = prepare_covariance(c0, need_eigh=True)
    sol_dual = solve_nullspace_weight_edit(
        w_orig,
        x_edit,
        delta_y,
        cov_spec,
        lambda_reg=lam_reg,
        nullspace_tol=1e-6,
        use_exact_nullspace=True,
        max_rel_frob_norm=0.0,  # unclipped exact comparison
    )
    assert sol_dual.nullspace_rank == d_in - k_speech

    # Reference primal solve directly in nullspace coordinates (O(r^3)).
    assert cov_spec.eigvals is not None and cov_spec.eigvecs is not None
    u_null = cov_spec.eigvecs[:, cov_spec.eigvals <= 1e-6 * float(cov_spec.eigvals[-1])]
    z1 = x_edit @ u_null
    primal_gram = z1.T @ z1 + lam_reg * np.eye(u_null.shape[1])
    delta_z_t = np.linalg.solve(primal_gram, z1.T @ delta_y)
    dw_primal = delta_z_t.T @ u_null.T

    assert float(np.max(np.abs(sol_dual.delta_w - dw_primal))) < 1e-10
    speech_drift = float(np.linalg.norm(sol_dual.delta_w @ x_speech.T, ord="fro"))
    assert speech_drift < 1e-12
    assert sol_dual.preserve_drift_rms < 1e-7

    # Also check lambda_reg == 0.0 singularity guard succeeds cleanly without crashing.
    sol_zero_reg = solve_nullspace_weight_edit(
        w_orig, x_edit, delta_y, cov_spec, lambda_reg=0.0, use_exact_nullspace=True, max_rel_frob_norm=0.0
    )
    assert np.all(np.isfinite(sol_zero_reg.delta_w))
    assert float(np.linalg.norm(sol_zero_reg.delta_w @ x_speech.T, ord="fro")) < 1e-11


def test_law4_sample_weights_shift_solution_with_honest_unweighted_mse() -> None:
    """Law 4: Upweighting row 0 reduces row 0's error while reporting honest unweighted `edit_fit_mse`."""
    rng = np.random.default_rng(404)
    d_out, d_in = 8, 12
    w_orig = rng.normal(size=(d_out, d_in))
    # Two conflicting rows on the same input direction x so weighting must trade off between row 0 and row 1.
    x_dir = rng.normal(size=(d_in,))
    x_edit = np.stack([x_dir, x_dir], axis=0)
    y0 = rng.normal(size=(d_out,))
    y1 = -y0
    delta_y = np.stack([y0, y1], axis=0)
    c0 = np.zeros((d_in, d_in), dtype=np.float64)

    sol_eq = solve_nullspace_weight_edit(
        w_orig, x_edit, delta_y, c0, lambda_preserve=0.0, lambda_reg=1e-4, max_rel_frob_norm=0.0
    )
    sol_w0 = solve_nullspace_weight_edit(
        w_orig,
        x_edit,
        delta_y,
        c0,
        lambda_preserve=0.0,
        lambda_reg=1e-4,
        max_rel_frob_norm=0.0,
        sample_weights=np.array([100.0, 1.0]),
    )
    err0_eq = float(np.linalg.norm(sol_eq.delta_w @ x_dir - y0))
    err0_w0 = float(np.linalg.norm(sol_w0.delta_w @ x_dir - y0))
    assert err0_w0 < 0.2 * err0_eq

    # Honest unweighted MSE equals exact mean squared residual over both rows.
    resid = sol_w0.delta_w @ x_edit.T - delta_y.T
    expected_mse = float(np.mean(resid * resid))
    assert sol_w0.edit_fit_mse == pytest.approx(expected_mse, rel=1e-12, abs=1e-12)


def test_law5_rank1_concept_erasure_honest_mse_under_clipping() -> None:
    """Law 5: `solve_rank1_concept_erasure` reports 0.0 unclipped and positive residual MSE under clipping."""
    rng = np.random.default_rng(505)
    w = rng.normal(size=(10, 16))
    direction = rng.normal(size=(10,))
    x_edit = rng.normal(size=(6, 16))

    sol_unclipped = solve_rank1_concept_erasure(w, direction, x_edit=x_edit, max_rel_frob_norm=0.0)
    assert sol_unclipped.trust_region_scale == pytest.approx(1.0)
    assert sol_unclipped.edit_fit_mse < 1e-24

    sol_clipped = solve_rank1_concept_erasure(w, direction, x_edit=x_edit, max_rel_frob_norm=0.02)
    assert sol_clipped.trust_region_scale < 1.0
    assert sol_clipped.edit_fit_mse > 1e-6

    sol_clipped_no_x = solve_rank1_concept_erasure(w, direction, max_rel_frob_norm=0.02)
    assert sol_clipped_no_x.trust_region_scale < 1.0
    assert sol_clipped_no_x.edit_fit_mse > 1e-6


def test_law6_jacobian_lens_fit_save_load_and_hutchinson_sketch() -> None:
    """Law 6: `JacobianLens` + `estimate_jacobian_sketch` accurately approximate `||J_l||_F` & `identity_cosine`."""
    adapter = ToyLayerNormAsrAdapter(seed=606, dec_layers=2, dec_hidden=12)
    rng = np.random.default_rng(606)
    utts = [
        (rng.normal(size=(4, 12)), [1, 2, 5, 7, 8], 2),
        (rng.normal(size=(5, 12)), [1, 3, 6, 9, 4], 2),
    ]
    lens = JacobianLens.fit(adapter, utts, dim_batch=6, compute_diag=True, compute_step=True)
    stats = lens.layer_spectral_stats()
    assert len(stats) == 3
    for key in (
        "frob_norm",
        "top_singular_value",
        "min_singular_value",
        "condition_number",
        "effective_rank",
        "rank_90",
        "rank_99",
        "identity_cosine",
        "non_normality",
        "cross_pos_coupling",
        "diag_top_singular_value",
        "diag_effective_rank",
        "diag_identity_cosine",
    ):
        assert key in stats[0]
    assert stats[-1]["identity_cosine"] == pytest.approx(1.0, abs=1e-12)
    assert lens.step_jacobians.shape == (2, 12, 12)
    # Check J_l ~= J_{l+1} @ step_l
    for layer in range(2):
        recon = lens.jacobians[layer + 1] @ lens.step_jacobians[layer]
        assert float(np.linalg.norm(recon - lens.jacobians[layer])) < 1e-8

    sketch = estimate_jacobian_sketch(adapter, utts, n_probes=64, seed=7)
    for layer in range(3):
        true_frob = stats[layer]["frob_norm"]
        est_frob = sketch["layers"][layer]["frob_norm"]
        assert abs(est_frob - true_frob) / max(true_frob, 1e-6) < 0.25
        assert sketch["layers"][layer]["top_singular_value_lb"] <= stats[layer]["top_singular_value"] + 1e-9
    # Final layer J_L = I must have exact Rademacher Frobenius norm and identity cosine = 1.0!
    assert sketch["layers"][-1]["frob_norm"] == pytest.approx(math.sqrt(12.0), abs=1e-10)
    assert sketch["layers"][-1]["identity_cosine"] == pytest.approx(1.0, abs=1e-10)


def test_jacobian_lens_npz_roundtrip_and_compare(tmp_path: Path) -> None:
    adapter = ToyLayerNormAsrAdapter(seed=612, dec_layers=2, dec_hidden=8)
    rng = np.random.default_rng(612)
    utts = [(rng.normal(size=(3, 8)), [1, 2, 5, 6], 2)]
    lens = JacobianLens.fit(adapter, utts, dim_batch=4, compute_diag=True, compute_step=True)
    out = lens.save(tmp_path / "lens.npz")
    with np.load(out, allow_pickle=False) as z:
        for k in ("jacobians", "diag_jacobians", "step_jacobians", "meta_json"):
            assert k in z
    loaded = JacobianLens.load(out)
    assert np.array_equal(loaded.jacobians, lens.jacobians)
    assert np.array_equal(loaded.diag_jacobians, lens.diag_jacobians)
    assert np.array_equal(loaded.step_jacobians, lens.step_jacobians)

    cmp_self = compare_jacobian_lenses(lens, loaded)
    assert cmp_self["max_rel_frob_diff"] == pytest.approx(0.0, abs=1e-15)
    assert cmp_self["min_linear_cka"] == pytest.approx(1.0, abs=1e-12)


def test_law7_linear_cka_rotation_and_scaling_invariance() -> None:
    """Law 7: `CKA(A, A) == 1.0` and `CKA(A, s * A @ Q) == 1.0` for any orthogonal `Q` and `s > 0`."""
    rng = np.random.default_rng(707)
    a = rng.normal(size=(24, 10))
    q, _ = np.linalg.qr(rng.normal(size=(10, 10)))
    assert linear_cka(a, a) == pytest.approx(1.0, abs=1e-12)
    assert linear_cka(a, 7.5 * (a @ q)) == pytest.approx(1.0, abs=1e-12)
    assert linear_cka(a, (a @ q) + rng.normal(size=(1, 10))) == pytest.approx(1.0, abs=1e-12)
    b = rng.normal(size=(24, 10))
    assert 0.0 <= linear_cka(a, b) < 0.99


def test_law8_causal_patch_experiment_recovers_restoration() -> None:
    """Law 8: Clean -> corrupt patching restores clean margin and correlates strongly with exact J-DLA."""
    adapter = ToyLayerNormAsrAdapter(seed=808, dec_layers=2, dec_hidden=12)
    rng = np.random.default_rng(808)
    clean_enc = rng.normal(scale=0.6, size=(4, 12))
    # Small perturbation keeps first-order J-DLA highly accurate across all sub-blocks.
    corrupt_enc = clean_enc + rng.normal(scale=0.05, size=(4, 12))

    res = run_causal_patch_experiment(
        adapter,
        clean_enc,
        corrupt_enc,
        "en",
        step_idx=0,
        components=("ffn", "cross_head", "self_head", "hidden"),
        top_k=20,
    )
    assert len(res.entries) > 0
    assert res.pearson_r is not None and res.pearson_r > 0.98
    assert res.spearman_r is not None and res.spearman_r > 0.95
    # Patching final hidden state h_L restores 100% of the clean margin gap.
    final_hidden = [e for e in res.entries if e["kind"] == "hidden" and e["layer"] == adapter.spec.dec_layers]
    if final_hidden:
        assert final_hidden[0]["restoration_fraction"] == pytest.approx(1.0, abs=1e-10)


def test_law9_sim_quant_mode_idempotence_and_symmetric_baseline() -> None:
    """Law 9: `bf16_round_f64` and `matrix8_round_f64` are idempotent and baseline overlay applies symmetrically."""
    rng = np.random.default_rng(909)
    w = rng.normal(scale=1.5, size=(12, 24))
    b1 = bf16_round_f64(w)
    assert np.array_equal(bf16_round_f64(b1), b1)
    m1 = matrix8_round_f64(w)
    assert np.array_equal(matrix8_round_f64(m1), m1)

    adapter = ToyLayerNormAsrAdapter(seed=909)
    base_ov = make_quant_simulated_overlay(adapter, {}, mode=SimQuantMode.BF16_MATRIX8)
    k0 = adapter.ffn_down_key(0)
    assert k0 in base_ov.delta_weights
    w_q_base = adapter.get_weight(k0, overlay=base_ov)
    expected = matrix8_round_f64(bf16_round_f64(adapter.get_weight(k0, overlay=None)))
    assert np.allclose(w_q_base, expected, atol=1e-12)


def test_law10_sequential_exact_vjp_suppresses_nonspeech_and_preserves_speech_kl() -> None:
    """Law 10: `solve_sequential_exact_vjp` drives non-speech margin negative while keeping speech KL `< 1e-4`."""
    adapter = ToyLayerNormAsrAdapter(seed=1010, dec_layers=2, dec_hidden=12)
    rng = np.random.default_rng(1010)

    # Craft speech clips and a non-speech trigger clip whose initial step-0 margin is clearly positive.
    speech_encs = [rng.normal(scale=0.6, size=(4, 12)) for _ in range(3)]
    trigger_enc = rng.normal(scale=0.9, size=(4, 12))
    prompt_ids = adapter.build_prompt_ids("en")
    # Nudge embed[5] so trigger_enc starts with positive non-EOS margin at step 0.
    tr0 = adapter.forward_decoder(prompt_ids, trigger_enc, prompt_len=2)
    logits0 = tr0.logits[1]
    margin_before = float(np.max(logits0[1:]) - logits0[0])
    if margin_before <= 0.5:
        adapter._weights["embed.weight"][5] += (
            2.0
            * (tr0.hidden_states[-1, 1] / max(float(np.linalg.norm(tr0.hidden_states[-1, 1])), 1e-6))
        )
        tr0 = adapter.forward_decoder(prompt_ids, trigger_enc, prompt_len=2)
        logits0 = tr0.logits[1]
        margin_before = float(np.max(logits0[1:]) - logits0[0])
    assert margin_before > 0.5

    speech_items = [(enc, "en") for enc in speech_encs]
    covs, n_toks = collect_speech_covariances(adapter, speech_items, layers=[0, 1], max_new_tokens=4, need_eigh=True)
    assert n_toks >= 6

    cfg = SequentialEditConfig(
        layers=(0, 1),
        lambda_preserve=500.0,
        lambda_reg=1e-4,
        max_rel_frob=0.5,
        margin_buffer=2.0,
        active_margin_threshold=-1.0,
        use_exact_nullspace=True,
        nullspace_tol=1e-6,
    )
    deltas, diags = solve_sequential_exact_vjp(
        adapter,
        [trigger_enc],
        [("en", 1.0)],
        covs,
        cfg,
    )
    assert len(deltas) >= 1
    assert any(not d.get("skipped", False) for d in diags.values())

    ov_after = adapter.make_overlay(delta_weights=deltas)
    tr_after = adapter.forward_decoder(prompt_ids, trigger_enc, prompt_len=2, overlay=ov_after)
    logits_after = tr_after.logits[1]
    margin_after = float(np.max(logits_after[1:]) - logits_after[0])
    assert margin_after < 0.0, f"Expected negative trigger margin after repair, got {margin_after:+.4f}"

    # Verify exact speech preservation across full teacher-forced transcript!
    for enc in speech_encs:
        ref_ids, _, _ = adapter.decode_greedy(enc, "en", max_new_tokens=4)
        kl_stats = compute_teacher_forced_kl(adapter, enc, "en", ref_ids, overlay_before=None, overlay_after=ov_after)
        assert kl_stats["max_kl"] < 1e-4, f"Speech KL regressed: {kl_stats}"

    # Verify trailing_speech_items calibration path runs cleanly on padded post-speech positions.
    pcm_speech = 0.2 * np.sin(2.0 * math.pi * 300.0 * np.arange(3200, dtype=np.float64) / 16000.0)
    cfg_trail = SequentialEditConfig(
        layers=(0, 1),
        lambda_preserve=500.0,
        lambda_reg=1e-4,
        max_rel_frob=0.5,
        margin_buffer=1.5,
        include_trailing_silence=True,
        trailing_pad_samples=1600,
        use_exact_nullspace=True,
    )
    deltas_t, diags_t = solve_sequential_exact_vjp(
        adapter,
        [trigger_enc],
        [("en", 1.0)],
        covs,
        cfg_trail,
        trailing_speech_items=[(pcm_speech, "en", [5, 6])],
    )
    assert len(deltas_t) >= 1 and len(diags_t) == 2


def test_law11_trace_mel_occlusion_diff_and_reports() -> None:
    """Law 11: Full trace, mel occlusion, checkpoint diff, and Markdown/HTML SVG reports render cleanly."""
    adapter = ToyLayerNormAsrAdapter(seed=1111, dec_layers=2, dec_hidden=12)
    rng = np.random.default_rng(1111)
    sr = 16000
    t = np.arange(sr // 2, dtype=np.float64) / float(sr)
    pcm = 0.25 * np.sin(2.0 * math.pi * 440.0 * t) + 0.1 * rng.normal(size=t.size)

    enc = adapter.encode(pcm)
    lens = JacobianLens.fit(adapter, [(enc, [1, 2, 5, 6], 2)], dim_batch=6, compute_diag=False, compute_step=True)
    trace = trace_transcription(
        adapter,
        pcm,
        "en",
        lens=lens,
        max_new_tokens=4,
        compute_encoder_vjp=True,
        use_exact_subblock_jdla=True,
        mel_occlusion_bands=4,
        sample_rate=sr,
    )
    assert trace.telescoping_max_abs_err < 1e-11
    assert len(trace.steps) >= 1
    assert trace.steps[0].jdla_mode == "exact_subblock"
    assert len(trace.steps[0].encoder_frame_vjp_norm) == enc.shape[0]
    assert len(trace.steps[0].encoder_frame_vjp_signed) == enc.shape[0]
    assert trace.mel_occlusion is not None
    assert len(trace.mel_occlusion.freq_margin_deltas) == 4
    assert len(trace.mel_occlusion.time_margin_deltas) == 4

    mel_direct = compute_mel_band_occlusion(adapter, pcm, "en", n_freq_bands=4, n_time_bins=4, sample_rate=sr)
    assert len(mel_direct.freq_band_edges_hz) == 4

    patch_res = run_causal_patch_experiment(
        adapter, enc, enc + 0.05 * rng.normal(size=enc.shape), "en", top_k=6
    )

    md_trace = render_trace_markdown(trace, lens=lens, patch_result=patch_res)
    html_trace = render_trace_html(trace, lens=lens, patch_result=patch_res)
    assert "# ASR Mechanistic Trace" in md_trace
    assert "## Jacobian Lens Spectral Profile" in md_trace
    assert "## Causal Activation Patching Verification" in md_trace
    assert "## Mel-Band & Time-Bin Causal Occlusion" in md_trace
    assert html_trace.startswith("<!DOCTYPE html>")
    assert "<svg" in html_trace
    assert "<script" not in html_trace.lower()

    # Checkpoint diff & reports (with head calming overlay on adapter_b).
    k_o = adapter.o_proj_key("self", 0)
    calm_deltas = build_head_calming_deltas(
        {k_o: adapter.get_weight(k_o)},
        {("self", 0, 0): 0.5},
        spec=adapter.spec,
        o_proj_key=adapter.o_proj_key,
    )
    ov_b = adapter.make_overlay(delta_weights=calm_deltas)
    diff = compare_checkpoints(
        adapter,
        adapter,
        [("clip0", enc)],
        "en",
        lens_a=lens,
        lens_b=lens,
        max_new_tokens=4,
        overlay_a=None,
        overlay_b=ov_b,
    )
    md_diff = render_diff_markdown(diff)
    html_diff = render_diff_html(diff)
    assert "# ASR Checkpoint Comparison Report" in md_diff
    assert "## Jacobian Lens Comparison" in md_diff
    assert html_diff.startswith("<!DOCTYPE html>")
    assert "<svg" in html_diff
    assert "<script" not in html_diff.lower()


def test_checkpoint_export_verify_diff_and_fsm(tmp_path: Path) -> None:
    """Verifies atomic safetensors export, immutable stock guard, byte-exact untouched tensors, and FSM totality."""
    # FSM totality
    for s in WeightEditState:
        for e in WeightEditEvent:
            ns, eff = weight_edit_step(s, e)
            assert isinstance(ns, WeightEditState) and isinstance(eff, WeightEditEffect)
    fsm = WeightEditFSM()
    assert fsm.dispatch(WeightEditEvent.LOAD_CALIBRATION) is WeightEditEffect.COMPUTE_DELTA_W
    assert fsm.dispatch(WeightEditEvent.SOLVE_EDIT) is WeightEditEffect.VERIFY_HELD_OUT
    assert fsm.dispatch(WeightEditEvent.GATE_PASSED) is WeightEditEffect.EXPORT_DERIVED_CHECKPOINT
    assert fsm.snapshot().state is WeightEditState.GATED_PASS

    # Build a small stock checkpoint with BF16 + F32 tensors + companion file.
    stock_dir = tmp_path / "stock"
    stock_dir.mkdir()
    (stock_dir / "config.json").write_text('{"family": "toy"}\n', encoding="utf-8")
    rng = np.random.default_rng(1212)
    w_bf16 = rng.normal(size=(8, 12)).astype(np.float32)
    w_f32 = rng.normal(size=(4, 4)).astype(np.float32)
    entries = [
        ("layer0.down", "BF16", (8, 12), encode_bf16_rne(w_bf16).tobytes()),
        ("layer0.untouched", "F32", (4, 4), np.ascontiguousarray(w_f32, dtype="<f4").tobytes()),
    ]
    header: dict[str, Any] = {}
    off = 0
    for k, dt, sh, payload in entries:
        header[k] = {"dtype": dt, "shape": list(sh), "data_offsets": [off, off + len(payload)]}
        off += len(payload)
    h_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    stock_file = stock_dir / STOCK_SAFETENSORS_NAME
    with stock_file.open("wb") as fh:
        fh.write(struct.pack("<Q", len(h_bytes)))
        fh.write(h_bytes)
        for _, _, _, payload in entries:
            fh.write(payload)
    stock_sha_before = sha256_file(stock_file)

    out_dir = tmp_path / "edited"
    dw = np.full((8, 12), 0.125, dtype=np.float64)
    out_st, manifest_path = export_edited_checkpoint(
        stock_dir,
        out_dir,
        {"layer0.down": dw},
        stage="toy_edit",
        companion_files=("config.json",),
    )
    assert sha256_file(stock_file) == stock_sha_before
    assert (out_dir / "config.json").is_file()
    assert manifest_path.is_file()

    audit = verify_edited_checkpoint_diff(stock_file, out_st, expected_edited_keys={"layer0.down"})
    assert audit["untouched_bit_exact"] is True
    assert audit["changed_keys"] == ["layer0.down"]
    assert audit["per_tensor_diff"]["layer0.down"]["delta_frob_norm"] > 0.0

    # Refuses overwriting stock path.
    with pytest.raises(ValueError, match="Refusing"):
        export_edited_checkpoint(stock_file, stock_file, {"layer0.down": dw})

    # Verify kl_divergence_from_logits_f64 is 0 on identical logits and > 0 on shifted logits.
    lg = np.array([1.0, 2.0, -0.5])
    assert kl_divergence_from_logits_f64(lg, lg) == pytest.approx(0.0, abs=1e-15)
    assert kl_divergence_from_logits_f64(lg, lg + np.array([0.0, -1.0, 1.0])) > 0.0

    # Masked (-inf) logits produce exact finite KL with zero NaN and zero RuntimeWarning.
    import warnings

    lp_mask = np.array([1.0, 2.0, -np.inf])
    lq_mask = np.array([1.5, 1.0, -np.inf])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert kl_divergence_from_logits_f64(lp_mask, lp_mask) == pytest.approx(0.0, abs=1e-15)
        kl_m = kl_divergence_from_logits_f64(lp_mask, lq_mask)
        assert kl_m > 0.0 and np.isfinite(kl_m)
    assert not caught
    # Support mismatch (P > 0 where Q == 0) must still fail loudly.
    with pytest.raises(ValueError, match="Non-finite KL"):
        kl_divergence_from_logits_f64(np.array([1.0, 2.0, 0.0]), lq_mask)


def test_round3_solver_jacobian_attribution_conditioning_and_parity() -> None:
    import math
    from dataclasses import replace

    from ane_weights.interp.jacobian import estimate_step_jacobians
    from ane_weights.interp.solver import _solve_spd_or_lstsq, solve_sequential_exact_vjp

    # 1. _solve_spd_or_lstsq reports cholesky_fallback_used and condition_number accurately.
    mat_spd = np.diag([4.0, 1.0, 2.0])
    rhs = np.array([8.0, 1.0, 4.0])
    sol_spd, fb_spd, cond_spd = _solve_spd_or_lstsq(mat_spd, rhs, strict_spd=True)
    assert fb_spd is False
    assert np.allclose(sol_spd, [2.0, 1.0, 2.0])
    assert cond_spd == pytest.approx(4.0, rel=1e-6)

    mat_indef = np.diag([1.0, -1.0, 0.0])
    _, fb_indef, cond_indef = _solve_spd_or_lstsq(mat_indef, np.array([1.0, 1.0, 0.0]), strict_spd=True)
    assert fb_indef is True
    assert math.isinf(cond_indef)

    # 2. solve_rank1_concept_erasure spectral-norm scaling is invariant to zero-padding / dimension growth.
    rng = np.random.default_rng(31)
    w_small = rng.normal(size=(4, 6))
    d_vec = rng.normal(size=(4,))
    c_small = np.diag([10.0, 1.0, 0.5, 0.2, 0.1, 0.05])
    w_big = np.concatenate([w_small, np.zeros((4, 10))], axis=1)
    c_big = np.diag([10.0, 1.0, 0.5, 0.2, 0.1, 0.05] + [1e-4] * 10)
    sol_s = solve_rank1_concept_erasure(
        w_small, d_vec, c_small, strength=1.0, use_exact_nullspace=False, max_rel_frob_norm=10.0
    )
    sol_b = solve_rank1_concept_erasure(
        w_big, d_vec, c_big, strength=1.0, use_exact_nullspace=False, max_rel_frob_norm=10.0
    )
    assert np.allclose(sol_s.delta_w, sol_b.delta_w[:, :6], atol=1e-12)
    assert sol_s.cholesky_fallback_used is False
    assert sol_s.condition_number is not None and sol_s.condition_number > 1.0

    # 3. SequentialEditConfig validates lm_damping and caps tiny-gradient dy.
    cfg_lm = SequentialEditConfig(layers=(0,), lm_damping=1.0)
    assert cfg_lm.lm_damping == 1.0
    with pytest.raises(ValueError, match="lm_damping"):
        SequentialEditConfig(layers=(0,), lm_damping=-0.1)

    adapter = ToyLayerNormAsrAdapter(seed=9)
    enc = rng.normal(size=(4, adapter.spec.dec_hidden))
    covs = {0: np.eye(adapter.spec.dec_ffn)}
    dw_uncap, _ = solve_sequential_exact_vjp(
        adapter, [enc], [("en", 1.0)], covs, SequentialEditConfig(layers=(0,), lm_damping=0.0, max_rel_frob=10.0)
    )
    dw_cap, _ = solve_sequential_exact_vjp(
        adapter, [enc], [("en", 1.0)], covs, SequentialEditConfig(layers=(0,), lm_damping=100.0, max_rel_frob=10.0)
    )
    if dw_uncap and dw_cap:
        k0 = next(iter(dw_cap))
        assert float(np.linalg.norm(dw_cap[k0])) <= float(np.linalg.norm(dw_uncap[k0]))

    # 4. estimate_step_jacobians diagnostics + inf for rank-deficient + merge config_summary check.
    jacs = np.stack([np.diag([2.0, 0.5, 1.0]), np.diag([1.0, 0.0, 1.0]), np.eye(3)], axis=0)
    steps, conds, resids = estimate_step_jacobians(jacs, return_diagnostics=True)
    assert steps.shape == (2, 3, 3)
    assert math.isinf(conds[0])
    assert conds[1] == pytest.approx(1.0)
    assert resids[1] == pytest.approx(0.0)

    lens_ok = JacobianLens(
        jacobians=jacs,
        diag_jacobians=np.empty((0, 0, 0)),
        step_jacobians=steps,
        n_positions=5,
        n_utterances=1,
        model_sha256="abc",
        config_summary={"model_family": "toy", "skip_prompt": True},
        step_condition_numbers=conds,
        step_relative_residuals=resids,
    )
    stats_rank_def = lens_ok.layer_spectral_stats()
    assert math.isinf(stats_rank_def[1]["condition_number"])
    lens_bad = replace(lens_ok, config_summary={"model_family": "toy", "skip_prompt": False})
    with pytest.raises(ValueError, match="config_summary"):
        JacobianLens.merge([lens_ok, lens_bad])

    # 5. compare_checkpoints catches vocab/tokenizer mismatch loudly.
    bad_spec = replace(adapter.spec, dec_vocab=adapter.spec.dec_vocab + 1)

    class _BadVocabAdapter:
        def __init__(self, inner, spec):
            self._inner = inner
            self.spec = spec

        def __getattr__(self, name):
            return getattr(self._inner, name)

    with pytest.raises(ValueError, match="vocab size mismatch"):
        compare_checkpoints(adapter, _BadVocabAdapter(adapter, bad_spec), [("c0", enc)], "en")

    class _RenamedTokAdapter:
        def __init__(self, inner):
            self._inner = inner
            self.spec = inner.spec

        def __getattr__(self, name):
            return getattr(self._inner, name)

        def token_str(self, tid: int) -> str:
            return f"alt_{self._inner.token_str(tid)}"

    with pytest.raises(ValueError, match="Tokenizer string mismatch"):
        compare_checkpoints(adapter, _RenamedTokAdapter(adapter), [("c0", enc)], "en")

    # 6. compute_mel_band_occlusion uses smooth raised-cosine tapers (no brick-wall zero edge at interior bins).
    seen_pcms: list[np.ndarray] = []

    class _CaptureAdapter:
        def __init__(self, inner):
            self._inner = inner
            self.spec = inner.spec

        def __getattr__(self, name):
            return getattr(self._inner, name)

        def encode(self, pcm, compute_aux=False):
            arr = np.asarray(pcm, dtype=np.float64)
            seen_pcms.append(arr.copy())
            return np.ones((4, self._inner.spec.dec_hidden), dtype=np.float64) * float(np.mean(np.abs(arr)))

    cap = _CaptureAdapter(adapter)
    ones_pcm = np.ones(1600, dtype=np.float64)
    compute_mel_band_occlusion(cap, ones_pcm, "en", n_freq_bands=4, n_time_bins=4, sample_rate=16000)
    # seen_pcms: [0] baseline, [1..4] freq bands, [5..8] time bins -> inspect interior time bin 1 ([400:800]).
    mid_bin = seen_pcms[6]
    assert mid_bin[600] == 0.0  # center fully occluded
    assert 0.0 < mid_bin[400] < 1.0  # smooth cosine taper at interior left edge
    assert 0.0 < mid_bin[799] < 1.0  # smooth cosine taper at interior right edge
    assert mid_bin[400] > 0.9  # starts just below 1.0, zero brick-wall jump
