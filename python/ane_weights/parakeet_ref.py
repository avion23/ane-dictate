"""Differentiable MLX reference implementation of Parakeet-TDT-0.6B-v3."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

from ane_weights.audio import compute_mel
from ane_weights.policy import (
    LN_EPS_FP16,
    LN_PEAK_GUARD_FLOOR,
    LN_PEAK_GUARD_SCALE,
    LnGuard,
    fold_conformer_bn,
    ln_is_guarded,
)
from ane_weights.safetensors_io import (
    detokenize_words,
    join_words,
    load_vocab,
    resolve_safetensors_path,
)
from ane_weights.types import (
    BLANK_ID,
    D_MODEL,
    DURATIONS,
    HEAD_DIM,
    HEADS,
    KERNEL,
    LAYERS,
    MAX_SYMBOLS,
    NORM_EPS,
    PRED_DIM,
    SUB_CHANNELS,
    SUB_FREQ,
    VOCAB,
    MagMode,
)

DEFAULT_MLX_CACHE_LIMIT_BYTES = 512 * 1024 * 1024


def cap_mlx_cache(limit_bytes: int = DEFAULT_MLX_CACHE_LIMIT_BYTES, *, clear: bool = False) -> None:
    """Caps MLX's Metal buffer cache so variable-shape training/tests don't hoard unified RAM."""
    setter = getattr(mx, "set_cache_limit", None) or getattr(getattr(mx, "metal", None), "set_cache_limit", None)
    if setter is not None:
        setter(int(limit_bytes))
    if clear:
        clearer = getattr(mx, "clear_cache", None) or getattr(getattr(mx, "metal", None), "clear_cache", None)
        if clearer is not None:
            clearer()


cap_mlx_cache()


def _layer_norm(x: mx.array, weight: mx.array, bias: mx.array, eps: float = NORM_EPS) -> mx.array:
    """Explicit differentiable LayerNorm over the last axis."""
    mean = mx.mean(x, axis=-1, keepdims=True)
    diff = x - mean
    var = mx.mean(diff * diff, axis=-1, keepdims=True)
    return diff * mx.rsqrt(var + eps) * weight + bias


def _guarded_layer_norm(x: mx.array, weight: mx.array, bias: mx.array, eps: float = NORM_EPS) -> mx.array:
    """LayerNorm of x / max(0.25 * peak(x), 1): the accumulator-guarded form of MilFunc::layer_norm."""
    peak = mx.max(mx.abs(x), axis=-1, keepdims=True)
    return _layer_norm(x / mx.maximum(peak * LN_PEAK_GUARD_SCALE, LN_PEAK_GUARD_FLOOR), weight, bias, eps)


def _silu(x: mx.array) -> mx.array:
    """Differentiable SiLU activation."""
    return x * mx.sigmoid(x)


def _dw_conv1d(
    g: mx.array,
    dw_w: mx.array,
    dw_b: mx.array,
    *,
    right_context_frames: int | None = None,
) -> mx.array:
    """JVP/VJP-differentiable 1D depthwise conv (kernel=9, stride=1, padding=4, groups=D_MODEL).

    When `right_context_frames` is set (causal/bounded-lookahead training), future taps `k > pad + R` are
    omitted so conv blocks cannot rely on lookahead beyond `right_context_frames` (80 ms/frame).
    """
    pad = (KERNEL - 1) // 2
    t = g.shape[1]
    gp = mx.pad(g, [(0, 0), (pad, pad), (0, 0)])
    wf = dw_w[:, :, 0]
    max_k = KERNEL if right_context_frames is None else min(KERNEL, pad + 1 + max(0, int(right_context_frames)))
    acc = dw_b
    for k in range(max_k):
        acc = acc + gp[:, k : k + t, :] * wf[:, k]
    return acc


def build_right_context_attn_mask(
    t_len: int,
    right_context_frames: int,
    dtype: mx.Dtype = mx.float32,
) -> mx.array:
    """Additive `(1, 1, T, T)` self-attention mask blocking future keys `j > i + right_context_frames`."""
    if t_len < 1:
        raise ValueError(f"t_len must be >= 1, got {t_len}")
    if right_context_frames < 0:
        raise ValueError(f"right_context_frames must be >= 0, got {right_context_frames}")
    idx = np.arange(t_len, dtype=np.int32)
    blocked = (idx[None, :] - idx[:, None]) > int(right_context_frames)
    mask = np.where(blocked, np.float32(-1e4), np.float32(0.0))[None, None, :, :]
    return mx.array(mask, dtype=dtype)


def relative_positions_mlx(t: int, dtype: mx.Dtype = mx.float32) -> mx.array:
    """Interleaved sinusoidal relative positions [1, 2T-1, 1024] pre-scaled by 1/sqrt(head_dim).

    Evaluated in FP32 like relative_positions() in common.cpp (FP32 inverse frequencies, FP32 angles), not
    in double and rounded afterwards, so the table is the one the C++ backends fold into their weights.
    """
    inv_sqrt_d = np.float32(1.0 / math.sqrt(HEAD_DIM))
    step = -math.log(10000.0) / float(D_MODEL)
    inv_freq = np.exp(2.0 * np.arange(D_MODEL // 2, dtype=np.float64) * step).astype(np.float32)
    pos = (np.float32(t - 1) - np.arange(2 * t - 1, dtype=np.float32))[:, None]
    ang = pos * inv_freq[None, :]
    out = np.empty((1, 2 * t - 1, D_MODEL), dtype=np.float32)
    out[0, :, 0::2] = np.sin(ang) * inv_sqrt_d
    out[0, :, 1::2] = np.cos(ang) * inv_sqrt_d
    return mx.array(out, dtype=dtype)


def _rel_shift(bd_full: mx.array, t: int) -> mx.array:
    """Differentiable Transformer-XL rel_shift picking bd_full[..., i, j + (T - 1) - i]."""
    zero_col = mx.zeros((bd_full.shape[0], HEADS, t, 1), dtype=bd_full.dtype)
    bd_pad = mx.concatenate([zero_col, bd_full], axis=-1)
    bd_r1 = bd_pad.reshape(bd_full.shape[0], HEADS, 2 * t, t)
    bd_s1 = bd_r1[:, :, 1:, :]
    bd_r2 = bd_s1.reshape(bd_full.shape[0], HEADS, t, 2 * t - 1)
    return bd_r2[:, :, :, :t]


def _lstm_pred_step(
    inp: np.ndarray,
    h_state: np.ndarray,
    c_state: np.ndarray,
    wx_list: list[np.ndarray],
    wh_list: list[np.ndarray],
    b_list: list[np.ndarray],
    pred_w: np.ndarray,
    pred_b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Runs one step of the 2-layer LSTM prediction network plus joint.pred projection."""
    x = inp
    h_new = np.empty_like(h_state)
    c_new = np.empty_like(c_state)
    for layer in range(2):
        gates = wx_list[layer] @ x + wh_list[layer] @ h_state[layer] + b_list[layer]
        i_g = 1.0 / (1.0 + np.exp(-np.clip(gates[0:PRED_DIM], -50.0, 50.0)))
        f_g = 1.0 / (1.0 + np.exp(-np.clip(gates[PRED_DIM : 2 * PRED_DIM], -50.0, 50.0)))
        g_g = np.tanh(gates[2 * PRED_DIM : 3 * PRED_DIM])
        o_g = 1.0 / (1.0 + np.exp(-np.clip(gates[3 * PRED_DIM : 4 * PRED_DIM], -50.0, 50.0)))
        c_l = f_g * c_state[layer] + i_g * g_g
        h_l = o_g * np.tanh(c_l)
        c_new[layer] = c_l
        h_new[layer] = h_l
        x = h_l
    return pred_w @ x + pred_b, h_new, c_new


class ParakeetMLX:
    """Differentiable MLX Parakeet-TDT-0.6B-v3 reference runner."""

    dtype: mx.Dtype
    sub_conv_w: list[mx.array]
    sub_conv_b: list[mx.array]
    sub_out_w: mx.array
    sub_out_b: mx.array
    layers: list[dict[str, mx.array]]
    joint_enc_w: mx.array
    joint_enc_b: mx.array
    joint_pred_w: mx.array
    joint_pred_b: mx.array
    joint_out_w: mx.array
    joint_out_b: mx.array
    embed_w: mx.array
    lstm_wx: list[mx.array]
    lstm_wh: list[mx.array]
    lstm_b: list[mx.array]
    pieces: list[str]
    # LayerNorm arithmetic of the encoder: the FP32 reference (eps 1e-5, no guard) unless `use_ane_layer_norm`.
    ln_eps: float = NORM_EPS
    ln_guard: LnGuard = LnGuard.NONE

    def __init__(self, model_dir: str | Path, dtype: mx.Dtype = mx.float32) -> None:
        path = Path(model_dir)
        st_path = resolve_safetensors_path(path)
        vocab_dir = path if path.is_dir() else st_path.parent
        raw = mx.load(str(st_path))
        pieces = load_vocab(vocab_dir)
        self._init_from_mx(raw, pieces, dtype)

    @classmethod
    def from_dir(cls, model_dir: str | Path, dtype: mx.Dtype = mx.float32) -> ParakeetMLX:
        """Instantiates ParakeetMLX from a model directory or safetensors path."""
        return cls(model_dir, dtype=dtype)

    @classmethod
    def from_weights(
        cls,
        weights: dict[str, np.ndarray] | dict[str, mx.array],
        pieces: list[str],
        dtype: mx.Dtype = mx.float32,
    ) -> ParakeetMLX:
        """Instantiates ParakeetMLX directly from an in-memory weight map without disk I/O."""
        instance = cls.__new__(cls)
        raw = {k: v if isinstance(v, mx.array) else mx.array(v) for k, v in weights.items()}
        instance._init_from_mx(raw, list(pieces), dtype)
        return instance

    def _init_from_mx(self, raw: dict[str, mx.array], pieces: list[str], dtype: mx.Dtype) -> None:
        def cast(arr: mx.array) -> mx.array:
            return mx.astype(arr, dtype)

        self.dtype = dtype
        self.sub_conv_w = [raw[f"encoder.pre_encode.conv.{i}.weight"] for i in (0, 2, 3, 5, 6)]
        self.sub_conv_b = [raw[f"encoder.pre_encode.conv.{i}.bias"] for i in (0, 2, 3, 5, 6)]
        self.sub_out_w = cast(raw["encoder.pre_encode.out.weight"])
        self.sub_out_b = cast(raw["encoder.pre_encode.out.bias"])

        layers_list: list[dict[str, mx.array]] = []
        for i in range(LAYERS):
            p = f"encoder.layers.{i}."
            dw_w_np, dw_b_np = fold_conformer_bn(
                np.array(raw[p + "conv.batch_norm.weight"]),
                np.array(raw[p + "conv.batch_norm.bias"]),
                np.array(raw[p + "conv.batch_norm.running_mean"]),
                np.array(raw[p + "conv.batch_norm.running_var"]),
                np.array(raw[p + "conv.depthwise_conv.weight"]),
            )
            dw_w = mx.array(dw_w_np)
            dw_b = mx.array(dw_b_np)
            qkv_w = mx.concatenate(
                [
                    raw[p + "self_attn.linear_q.weight"],
                    raw[p + "self_attn.linear_k.weight"],
                    raw[p + "self_attn.linear_v.weight"],
                ],
                axis=0,
            )
            layers_list.append(
                {
                    "ff1_nw": cast(raw[p + "norm_feed_forward1.weight"]),
                    "ff1_nb": cast(raw[p + "norm_feed_forward1.bias"]),
                    "ff1_w1": cast(raw[p + "feed_forward1.linear1.weight"]),
                    "ff1_w2": cast(raw[p + "feed_forward1.linear2.weight"] * 0.5),
                    "att_nw": cast(raw[p + "norm_self_att.weight"]),
                    "att_nb": cast(raw[p + "norm_self_att.bias"]),
                    "qkv_w": cast(qkv_w),
                    "att_out_w": cast(raw[p + "self_attn.linear_out.weight"]),
                    "pos_w": cast(raw[p + "self_attn.linear_pos.weight"]),
                    "pos_u": cast(raw[p + "self_attn.pos_bias_u"]),
                    "pos_v": cast(raw[p + "self_attn.pos_bias_v"]),
                    "conv_nw": cast(raw[p + "norm_conv.weight"]),
                    "conv_nb": cast(raw[p + "norm_conv.bias"]),
                    "pw1_w": cast(mx.reshape(raw[p + "conv.pointwise_conv1.weight"], (2 * D_MODEL, D_MODEL))),
                    "dw_w": cast(dw_w),
                    "dw_b": cast(dw_b),
                    "pw2_w": cast(mx.reshape(raw[p + "conv.pointwise_conv2.weight"], (D_MODEL, D_MODEL))),
                    "ff2_nw": cast(raw[p + "norm_feed_forward2.weight"]),
                    "ff2_nb": cast(raw[p + "norm_feed_forward2.bias"]),
                    "ff2_w1": cast(raw[p + "feed_forward2.linear1.weight"]),
                    "ff2_w2": cast(raw[p + "feed_forward2.linear2.weight"] * 0.5),
                    "out_nw": cast(raw[p + "norm_out.weight"]),
                    "out_nb": cast(raw[p + "norm_out.bias"]),
                }
            )

        self.layers = layers_list
        self.joint_enc_w = cast(raw["joint.enc.weight"])
        self.joint_enc_b = cast(raw["joint.enc.bias"])
        self.joint_pred_w = cast(raw["joint.pred.weight"])
        self.joint_pred_b = cast(raw["joint.pred.bias"])
        self.joint_out_w = cast(raw["joint.joint_net.2.weight"])
        self.joint_out_b = cast(raw["joint.joint_net.2.bias"])
        self.embed_w = raw["decoder.prediction.embed.weight"]
        self.lstm_wx = [raw[f"decoder.prediction.dec_rnn.lstm.{i}.Wx"] for i in range(2)]
        self.lstm_wh = [raw[f"decoder.prediction.dec_rnn.lstm.{i}.Wh"] for i in range(2)]
        self.lstm_b = [raw[f"decoder.prediction.dec_rnn.lstm.{i}.bias"] for i in range(2)]
        self.pieces = pieces

        mx.eval(
            self.sub_conv_w
            + self.sub_conv_b
            + [self.sub_out_w, self.sub_out_b, self.joint_enc_w, self.joint_enc_b]
            + [self.joint_pred_w, self.joint_pred_b, self.joint_out_w, self.joint_out_b, self.embed_w]
            + self.lstm_wx
            + self.lstm_wh
            + self.lstm_b
            + [v for layer in layers_list for v in layer.values()]
        )

    def use_ane_layer_norm(self, guard: LnGuard) -> ParakeetMLX:
        """Switches the encoder to the exported graph's LayerNorm: eps = 2^-14 and the peak guard per `guard`.

        After the residual-stream gauge the stream is small enough for the epsilon to matter on quiet frames,
        so a checkpoint meant for `--guard-l0-only` / `--unguarded-ln` should be judged with that arithmetic.
        """
        self.ln_eps = LN_EPS_FP16
        self.ln_guard = LnGuard(guard)
        return self

    def subsampling(self, mel: mx.array) -> mx.array:
        """8x Conv2d depthwise-striding subsampling: [B, T_mel, 128] -> [B, T, 1024]."""
        x = mx.expand_dims(mel, -1)
        x = mx.maximum(mx.conv2d(x, self.sub_conv_w[0], (2, 2), (1, 1)) + self.sub_conv_b[0], 0.0)
        x = mx.conv2d(x, self.sub_conv_w[1], (2, 2), (1, 1), (1, 1), SUB_CHANNELS) + self.sub_conv_b[1]
        x = mx.maximum(mx.conv2d(x, self.sub_conv_w[2]) + self.sub_conv_b[2], 0.0)
        x = mx.conv2d(x, self.sub_conv_w[3], (2, 2), (1, 1), (1, 1), SUB_CHANNELS) + self.sub_conv_b[3]
        x = mx.maximum(mx.conv2d(x, self.sub_conv_w[4]) + self.sub_conv_b[4], 0.0)
        b, t, _, _ = x.shape
        x = mx.astype(mx.reshape(mx.transpose(x, (0, 1, 3, 2)), (b, t, SUB_CHANNELS * SUB_FREQ)), self.dtype)
        return mx.matmul(x, self.sub_out_w.T) + self.sub_out_b

    def _forward_layer_core(
        self,
        l_idx: int,
        x: mx.array,
        pos: mx.array,
        sub_eps: tuple[mx.array, mx.array, mx.array, mx.array] | None = None,
    ) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array]:
        """Runs FastConformer layer l_idx with optional submodule delta probes."""
        layer = self.layers[l_idx]
        b, t, _ = x.shape
        norm_fn = _guarded_layer_norm if ln_is_guarded(self.ln_guard, l_idx) else _layer_norm

        def norm(z: mx.array, tag: str) -> mx.array:
            return norm_fn(z, layer[f"{tag}_nw"], layer[f"{tag}_nb"], self.ln_eps)

        # 1. FF1
        h1 = norm(x, "ff1")
        d_ff1 = mx.matmul(_silu(mx.matmul(h1, layer["ff1_w1"].T)), layer["ff1_w2"].T)
        x1 = x + d_ff1 + (sub_eps[0] if sub_eps is not None else 0.0)

        # 2. RelPos MHA
        ha = norm(x1, "att")
        qkv = mx.matmul(ha, layer["qkv_w"].T)
        q_raw, k_raw, v_raw = mx.split(qkv, 3, axis=-1)
        q_r = q_raw.reshape(b, t, HEADS, HEAD_DIM)
        k = k_raw.reshape(b, t, HEADS, HEAD_DIM).transpose(0, 2, 1, 3)
        v = v_raw.reshape(b, t, HEADS, HEAD_DIM).transpose(0, 2, 1, 3)
        p = mx.matmul(pos, layer["pos_w"].T).reshape(1, 2 * t - 1, HEADS, HEAD_DIM).transpose(0, 2, 1, 3)
        q_u = (q_r + layer["pos_u"]).transpose(0, 2, 1, 3)
        q_v = (q_r + layer["pos_v"]).transpose(0, 2, 1, 3)
        ac = mx.matmul(q_u, k.swapaxes(-2, -1)) * (1.0 / math.sqrt(HEAD_DIM))
        bd = _rel_shift(mx.matmul(q_v, p.swapaxes(-2, -1)), t)
        probs = mx.softmax(ac + bd, axis=-1)
        o = mx.matmul(probs, v).transpose(0, 2, 1, 3).reshape(b, t, D_MODEL)
        d_mha = mx.matmul(o, layer["att_out_w"].T)
        x2 = x1 + d_mha + (sub_eps[1] if sub_eps is not None else 0.0)

        # 3. Conv module
        hc = norm(x2, "conv")
        pw1_a, pw1_b = mx.split(mx.matmul(hc, layer["pw1_w"].T), 2, axis=-1)
        g = pw1_a * mx.sigmoid(pw1_b)
        z = _dw_conv1d(g, layer["dw_w"], layer["dw_b"])
        d_conv = mx.matmul(_silu(z), layer["pw2_w"].T)
        x3 = x2 + d_conv + (sub_eps[2] if sub_eps is not None else 0.0)

        # 4. FF2
        h2 = norm(x3, "ff2")
        d_ff2 = mx.matmul(_silu(mx.matmul(h2, layer["ff2_w1"].T)), layer["ff2_w2"].T)
        x4 = x3 + d_ff2 + (sub_eps[3] if sub_eps is not None else 0.0)

        h_out = norm(x4, "out")
        return h_out, d_ff1, d_mha, d_conv, d_ff2

    def forward_layer_deltas(
        self, l_idx: int, x: mx.array, pos: mx.array
    ) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array]:
        """Runs layer l_idx returning (h_out, d_ff1, d_mha, d_conv, d_ff2)."""
        return self._forward_layer_core(l_idx, x, pos)

    def forward_layer_with_sub_eps(
        self, l_idx: int, x: mx.array, pos: mx.array, sub_eps: tuple[mx.array, mx.array, mx.array, mx.array]
    ) -> mx.array:
        """Runs layer l_idx injecting zero-valued probes on each submodule delta for single-pass VJP."""
        h_out, _, _, _, _ = self._forward_layer_core(l_idx, x, pos, sub_eps=sub_eps)
        return h_out

    def encode_all(self, mel: mx.array, return_hidden: bool = False) -> tuple[mx.array, list[mx.array] | None]:
        """Runs subsampling + 24 FastConformer blocks + joint.enc.

        Returns (enc_proj [B, T, 640], hidden_states [-1..23] if requested).
        """
        x = self.subsampling(mel)
        t = x.shape[1]
        pos = relative_positions_mlx(t, self.dtype)
        states: list[mx.array] | None = [x] if return_hidden else None
        for l_idx in range(LAYERS):
            x, _, _, _, _ = self.forward_layer_deltas(l_idx, x, pos)
            if states is not None:
                states.append(x)
        enc_proj = mx.matmul(x, self.joint_enc_w.T) + self.joint_enc_b
        return enc_proj, states

    def forward_from_layer(self, start_layer: int, h_in: mx.array, pos: mx.array) -> mx.array:
        """Runs layers [start_layer .. 23], returning final h_23 [B, T, 1024]."""
        x = h_in
        for l_idx in range(start_layer, LAYERS):
            x, _, _, _, _ = self.forward_layer_deltas(l_idx, x, pos)
        return x

    def project_joint_enc(self, h: mx.array) -> mx.array:
        """Projects encoder hidden state [..., 1024] -> [..., 640] via joint.enc."""
        return mx.matmul(h, self.joint_enc_w.T) + self.joint_enc_b

    def predict_step_np(
        self, inp: np.ndarray, h_state: np.ndarray, c_state: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Runs 1 step of the 2-layer LSTM prediction net + joint.pred in NumPy FP32."""
        wx_list = [np.array(m, dtype=np.float32) for m in self.lstm_wx]
        wh_list = [np.array(m, dtype=np.float32) for m in self.lstm_wh]
        b_list = [np.array(m, dtype=np.float32) for m in self.lstm_b]
        pred_w = np.array(self.joint_pred_w, dtype=np.float32)
        pred_b = np.array(self.joint_pred_b, dtype=np.float32)
        return _lstm_pred_step(inp, h_state, c_state, wx_list, wh_list, b_list, pred_w, pred_b)

    def initial_pred_vec(self) -> mx.array:
        """Joint prediction vector for the initial zero start embedding."""
        h0 = np.zeros((2, PRED_DIM), dtype=np.float32)
        c0 = np.zeros((2, PRED_DIM), dtype=np.float32)
        pred, _, _ = self.predict_step_np(np.zeros(PRED_DIM, dtype=np.float32), h0, c0)
        return mx.array(pred, dtype=self.dtype)

    def joint_logits(self, enc_proj: mx.array, pred_vec: mx.array) -> mx.array:
        """Computes joint logits [..., 8198] from enc_proj [..., 640] and pred_vec [640]."""
        hidden = mx.maximum(enc_proj + pred_vec, 0.0)
        return mx.matmul(hidden, self.joint_out_w.T) + self.joint_out_b

    def decode_greedy(self, enc_proj: mx.array) -> tuple[list[dict[str, Any]], np.ndarray]:
        """Greedy TDT decoding over enc_proj [T, 640] matching src/asr/parakeet/common.cpp.

        Also returns frame-level initial-state logits [T, 8198] for acoustic margin diagnostics.
        """
        enc_np = np.array(enc_proj, dtype=np.float32)
        if enc_np.ndim == 3:
            enc_np = enc_np[0]
        t = enc_np.shape[0]
        embed_np = np.array(self.embed_w, dtype=np.float32)
        out_w = np.array(self.joint_out_w, dtype=np.float32)
        out_b = np.array(self.joint_out_b, dtype=np.float32)
        wx_list = [np.array(m, dtype=np.float32) for m in self.lstm_wx]
        wh_list = [np.array(m, dtype=np.float32) for m in self.lstm_wh]
        b_list = [np.array(m, dtype=np.float32) for m in self.lstm_b]
        pred_w = np.array(self.joint_pred_w, dtype=np.float32)
        pred_b = np.array(self.joint_pred_b, dtype=np.float32)

        h_s = np.zeros((2, PRED_DIM), dtype=np.float32)
        c_s = np.zeros((2, PRED_DIM), dtype=np.float32)
        embed_row = np.zeros(PRED_DIM, dtype=np.float32)
        pred_vec, h_s, c_s = _lstm_pred_step(embed_row, h_s, c_s, wx_list, wh_list, b_list, pred_w, pred_b)
        init_logits = np.maximum(enc_np + pred_vec[None, :], 0.0) @ out_w.T + out_b[None, :]
        stale = False

        tokens: list[dict[str, Any]] = []
        step = 0
        symbols = 0
        while step < t:
            if stale:
                pred_vec, h_s, c_s = _lstm_pred_step(embed_row, h_s, c_s, wx_list, wh_list, b_list, pred_w, pred_b)
                stale = False
            hidden = np.maximum(enc_np[step] + pred_vec, 0.0)
            logits = out_w @ hidden + out_b
            tok_id = int(np.argmax(logits[: VOCAB + 1]))
            dur_idx = int(np.argmax(logits[VOCAB + 1 :]))
            skip = DURATIONS[dur_idx]
            if tok_id != BLANK_ID:
                best = float(logits[tok_id])
                sub = logits[: VOCAB + 1]
                valid = sub[sub > best - 12.0]
                prob = float(1.0 / max(float(np.sum(np.exp(valid - best))), 1.0))
                tokens.append({"id": tok_id, "end_frame": min(step + max(skip, 1), t), "prob": prob})
                embed_row = embed_np[tok_id]
                stale = True
            advance = 1 if (tok_id == BLANK_ID and skip == 0) else skip
            step += advance
            if advance != 0:
                symbols = 0
            else:
                symbols += 1
                if symbols >= MAX_SYMBOLS:
                    step += 1
                    symbols = 0
        return tokens, init_logits

    def transcribe(self, samples: np.ndarray, mag_mode: MagMode | str = MagMode.L2) -> dict[str, Any]:
        """Full end-to-end transcription returning text, tokens, mel, enc_proj, and frame margins."""
        mel_np, diag = compute_mel(samples, mag_mode=MagMode(mag_mode))
        mel_mx = mx.array(mel_np, dtype=mx.float32)
        enc_proj, _ = self.encode_all(mel_mx)
        mx.eval(enc_proj)
        tokens, init_logits = self.decode_greedy(enc_proj)
        words = detokenize_words(self.pieces, tokens)
        vocab_logits = init_logits[:, :VOCAB]
        blank_logits = init_logits[:, BLANK_ID]
        best_nonblank_id = np.argmax(vocab_logits, axis=-1)
        best_nonblank_logit = vocab_logits[np.arange(len(init_logits)), best_nonblank_id]
        margins = best_nonblank_logit - blank_logits
        peak_t = int(np.argmax(margins))
        return {
            "text": join_words(words),
            "tokens": [
                {"id": tk["id"], "piece": self.pieces[tk["id"]], "end_frame": tk["end_frame"], "prob": tk["prob"]}
                for tk in tokens
            ],
            "mel_frames": int(mel_np.shape[1]),
            "enc_frames": int(enc_proj.shape[1]),
            "peak_frame": peak_t,
            "peak_margin": float(margins[peak_t]),
            "peak_nonblank_id": int(best_nonblank_id[peak_t]),
            "peak_nonblank_piece": self.pieces[int(best_nonblank_id[peak_t])],
            "mel": mel_np,
            "mel_diag": diag,
            "enc_proj": np.array(enc_proj[0], dtype=np.float32),
            "init_logits": init_logits,
        }
