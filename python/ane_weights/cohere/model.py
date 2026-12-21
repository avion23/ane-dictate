"""Pure numerical reference primitives for `CohereAsrV2` (RMSNorm, 1D RoPE, SwiGLU, BN folding, dilated WB head)."""

from __future__ import annotations

import numpy as np


def rmsnorm(x: np.ndarray, weight: np.ndarray, eps: float = 2.44140625e-10) -> np.ndarray:
    """Zero-mean-free RMSNorm over the last axis in FP64 accumulator precision."""
    x64 = np.asarray(x, dtype=np.float64)
    w64 = np.asarray(weight, dtype=np.float64)
    ms = np.mean(x64 * x64, axis=-1, keepdims=True)
    inv_rms = 1.0 / np.sqrt(ms + float(eps))
    return (x64 * inv_rms * w64).astype(np.float32)


def rope_cos_sin_1d(
    t_len: int,
    head_dim: int,
    *,
    theta: float = 10000.0,
    offset: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Computes FP64 `(cos, sin)` tables of shape `[t_len, head_dim // 2]` for 1D RoPE."""
    if head_dim % 2 != 0:
        raise ValueError(f"RoPE head_dim must be even, got {head_dim}")
    inv_freq = theta ** (-np.arange(0, head_dim, 2, dtype=np.float64) / float(head_dim))
    positions = np.arange(offset, offset + t_len, dtype=np.float64)
    angles = positions[:, None] * inv_freq[None, :]
    return np.cos(angles), np.sin(angles)


def apply_rope_1d(x: np.ndarray, *, theta: float = 10000.0, offset: int = 0) -> np.ndarray:
    """Applies 1D Rotary Position Embedding to `[..., T, head_dim]` with planar half-split pairs `(x_i, x_{i+D/2})`."""
    arr = np.asarray(x, dtype=np.float64)
    t_len, head_dim = arr.shape[-2], arr.shape[-1]
    cos, sin = rope_cos_sin_1d(t_len, head_dim, theta=theta, offset=offset)
    half = head_dim // 2
    x1 = arr[..., :half]
    x2 = arr[..., half:]
    out = np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)
    return out.astype(np.float32)


def swiglu(x: np.ndarray, gate_w: np.ndarray, up_w: np.ndarray, down_w: np.ndarray,
           *, gate_b: np.ndarray | None = None, up_b: np.ndarray | None = None,
           down_b: np.ndarray | None = None) -> np.ndarray:
    """SwiGLU feed-forward block `down_proj(silu(gate_proj(x)) * up_proj(x))`."""
    x64 = np.asarray(x, dtype=np.float64)
    gate = x64 @ np.asarray(gate_w, dtype=np.float64).T
    if gate_b is not None:
        gate = gate + np.asarray(gate_b, dtype=np.float64)
    up = x64 @ np.asarray(up_w, dtype=np.float64).T
    if up_b is not None:
        up = up + np.asarray(up_b, dtype=np.float64)
    silu_gate = gate / (1.0 + np.exp(-np.clip(gate, -60.0, 60.0)))
    out = (silu_gate * up) @ np.asarray(down_w, dtype=np.float64).T
    if down_b is not None:
        out = out + np.asarray(down_b, dtype=np.float64)
    return out.astype(np.float32)


def fold_depthwise_bn(
    dw_weight: np.ndarray,
    dw_bias: np.ndarray | None,
    bn_weight: np.ndarray,
    bn_bias: np.ndarray,
    bn_mean: np.ndarray,
    bn_var: np.ndarray,
    *,
    eps: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray]:
    """Folds Conformer BatchNorm `(gamma, beta, mu, var)` exactly into depthwise conv `(weight, bias)`."""
    w64 = np.asarray(dw_weight, dtype=np.float64)
    b64 = np.zeros((w64.shape[0],), dtype=np.float64) if dw_bias is None else np.asarray(dw_bias, dtype=np.float64)
    scale = np.asarray(bn_weight, dtype=np.float64) / np.sqrt(np.asarray(bn_var, dtype=np.float64) + eps)
    folded_w = w64 * scale.reshape((-1,) + (1,) * (w64.ndim - 1))
    folded_b = (b64 - np.asarray(bn_mean, dtype=np.float64)) * scale + np.asarray(bn_bias, dtype=np.float64)
    return folded_w.astype(np.float32), folded_b.astype(np.float32)


def dilated_word_boundary_logits(
    enc_h: np.ndarray,
    mel_frames: np.ndarray,
    *,
    enc_proj_w: np.ndarray,
    enc_proj_b: np.ndarray,
    mel_proj_w: np.ndarray,
    mel_proj_b: np.ndarray,
    sub_upsample: np.ndarray,
    out_w: np.ndarray,
    out_b: np.ndarray,
) -> np.ndarray:
    """Upsamples 80 ms encoder states `8x` via `sub` `[8, D_wb]` and fuses with 10 ms Mel features -> `[T_mel, 2]`."""
    t_enc = enc_h.shape[0]
    h_wb = np.asarray(enc_h, dtype=np.float64) @ np.asarray(enc_proj_w, dtype=np.float64).T + np.asarray(
        enc_proj_b, dtype=np.float64
    )
    # Broadcast `[T_enc, 1, D_wb] + [1, 8, D_wb]` -> `[T_enc * 8, D_wb]` (10 ms resolution)
    upsampled = (h_wb[:, None, :] + np.asarray(sub_upsample, dtype=np.float64)[None, :, :]).reshape(
        t_enc * sub_upsample.shape[0], -1
    )
    t_mel = min(upsampled.shape[0], mel_frames.shape[0])
    k = mel_proj_w.shape[-1]
    pad = k // 2
    padded_mel = np.pad(np.asarray(mel_frames[:t_mel], dtype=np.float64), ((pad, pad), (0, 0)))
    mel_conv = np.zeros((t_mel, mel_proj_w.shape[0]), dtype=np.float64) + np.asarray(mel_proj_b, dtype=np.float64)
    w_mel = np.asarray(mel_proj_w, dtype=np.float64)
    for tap in range(k):
        mel_conv += padded_mel[tap : tap + t_mel] @ w_mel[:, :, tap].T
    fused = np.maximum(0.0, upsampled[:t_mel] + mel_conv)
    logits = fused @ np.asarray(out_w[:, :, 0], dtype=np.float64).T + np.asarray(out_b, dtype=np.float64)
    return logits.astype(np.float32)


def _silu_f64(x: np.ndarray) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    return x64 / (1.0 + np.exp(-np.clip(x64, -60.0, 60.0)))


def _conv2d_3x3_s2_pad1(
    x: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray,
    *,
    depthwise: bool = False,
    out_dtype: np.dtype | type[np.floating] = np.float32,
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
