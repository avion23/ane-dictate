"""Exact differentiable Token-and-Duration Transducer (TDT) forward-backward lattice loss.

Implements the exact log-semiring forward-backward dynamic program matching C++ `tdt_decoder.cpp`:
  - Blank transitions `(t, u) -> (min(T, t + d), u)` for `d in {1, 2, 3, 4}` using conditional
    duration `P_dur(d | d >= 1, t, u)` so `(blank, d=0)` self-loops cannot cycle and total outgoing
    transition probability from every `(t, u)` sums strictly to `1.0`.
  - Label transitions `(t, u) -> (min(T, t + d), u + 1)` for `y_u` and `d in {0, 1, 2, 3, 4}`.
  - Closed-form posterior-marginal gradients w.r.t. `(tok_logits, dur_logits)` wrapped in an MLX
    `@mx.custom_function` VJP so encoder + joint parameters train without unrolling `T * U` autodiff ops.
"""

from __future__ import annotations

from collections.abc import Sequence

import mlx.core as mx
import numpy as np

from ane_weights.types import BLANK_ID, DURATIONS

_NEG_INF = -1e30


def _logsumexp_last(x: np.ndarray) -> np.ndarray:
    m = np.max(x, axis=-1, keepdims=True)
    return m + np.log(np.sum(np.exp(x - m), axis=-1, keepdims=True))


def tdt_forward_backward_numpy(
    tok_logits: np.ndarray,
    dur_logits: np.ndarray,
    targets: np.ndarray,
    *,
    blank_id: int = BLANK_ID,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact TDT negative log-likelihood and analytical gradients on `[T, U+1, V+1]` & `[T, U+1, 5]`.

    Returns `(nll_loss, grad_tok_logits, grad_dur_logits, alpha, beta)`.
    """
    tok = np.asarray(tok_logits, dtype=np.float64)
    dur = np.asarray(dur_logits, dtype=np.float64)
    y = np.asarray(targets, dtype=np.int64).reshape(-1)
    if tok.ndim != 3 or dur.ndim != 3:
        raise ValueError(f"Expected 3D tok/dur logits, got {tok.shape} and {dur.shape}")
    t_len, u_plus_1, vocab_plus_1 = tok.shape
    u_len = int(y.size)
    if t_len < 1:
        raise ValueError("t_len must be >= 1")
    if u_plus_1 != u_len + 1:
        raise ValueError(f"tok_logits axis 1 ({u_plus_1}) != len(targets)+1 ({u_len + 1})")
    if dur.shape != (t_len, u_plus_1, len(DURATIONS)):
        raise ValueError(f"dur_logits shape {dur.shape} != {(t_len, u_plus_1, len(DURATIONS))}")
    if not (0 <= blank_id < vocab_plus_1):
        raise ValueError(f"blank_id={blank_id} out of range [0, {vocab_plus_1})")
    if u_len > 0 and (int(np.min(y)) < 0 or int(np.max(y)) >= vocab_plus_1 or np.any(y == blank_id)):
        raise ValueError("targets must be valid non-blank token IDs")

    log_p_tok = tok - _logsumexp_last(tok)
    p_tok = np.exp(log_p_tok)
    log_p_blank = log_p_tok[:, :, blank_id]
    u_idx = np.arange(u_len, dtype=np.int64)
    log_p_y = log_p_tok[:, :u_len, :][:, u_idx, y] if u_len > 0 else np.zeros((t_len, 0), dtype=np.float64)

    log_p_dur = dur - _logsumexp_last(dur)
    p_dur = np.exp(log_p_dur)
    dur_pos = dur[:, :, 1:]
    log_p_dur_pos = dur_pos - _logsumexp_last(dur_pos)
    p_dur_pos = np.exp(log_p_dur_pos)

    alpha = np.full((t_len + 1, u_plus_1), _NEG_INF, dtype=np.float64)
    alpha[0, 0] = 0.0
    for t in range(t_len):
        # d = 0 label transitions advance u -> u + 1 within frame t.
        for u in range(u_len):
            cand = alpha[t, u] + log_p_y[t, u] + log_p_dur[t, u, 0]
            alpha[t, u + 1] = float(np.logaddexp(alpha[t, u + 1], cand))
        # d in {1, 2, 3, 4} blank and label skips advance t -> min(T, t + d).
        for d_pos in range(1, len(DURATIONS)):
            d = DURATIONS[d_pos]
            t_next = min(t_len, t + d)
            b_cand = alpha[t, :] + log_p_blank[t, :] + log_p_dur_pos[t, :, d_pos - 1]
            alpha[t_next, :] = np.logaddexp(alpha[t_next, :], b_cand)
            if u_len > 0:
                l_cand = alpha[t, :u_len] + log_p_y[t, :] + log_p_dur[t, :u_len, d_pos]
                alpha[t_next, 1:] = np.logaddexp(alpha[t_next, 1:], l_cand)

    beta = np.full((t_len + 1, u_plus_1), _NEG_INF, dtype=np.float64)
    beta[t_len, u_len] = 0.0
    for t in range(t_len - 1, -1, -1):
        for d_pos in range(1, len(DURATIONS)):
            d = DURATIONS[d_pos]
            t_next = min(t_len, t + d)
            b_cand = log_p_blank[t, :] + log_p_dur_pos[t, :, d_pos - 1] + beta[t_next, :]
            beta[t, :] = np.logaddexp(beta[t, :], b_cand)
            if u_len > 0:
                l_cand = log_p_y[t, :] + log_p_dur[t, :u_len, d_pos] + beta[t_next, 1:]
                beta[t, :u_len] = np.logaddexp(beta[t, :u_len], l_cand)
        for u in range(u_len - 1, -1, -1):
            cand = log_p_y[t, u] + log_p_dur[t, u, 0] + beta[t, u + 1]
            beta[t, u] = float(np.logaddexp(beta[t, u], cand))

    log_z = float(alpha[t_len, u_len])
    nll = -log_z

    gamma_blank = np.zeros((t_len, u_plus_1, len(DURATIONS) - 1), dtype=np.float64)
    gamma_lbl = np.zeros((t_len, u_plus_1, len(DURATIONS)), dtype=np.float64)
    for t in range(t_len):
        if u_len > 0:
            log_g0 = alpha[t, :u_len] + log_p_y[t, :] + log_p_dur[t, :u_len, 0] + beta[t, 1:] - log_z
            gamma_lbl[t, :u_len, 0] = np.exp(np.minimum(log_g0, 0.0))
        for d_pos in range(1, len(DURATIONS)):
            d = DURATIONS[d_pos]
            t_next = min(t_len, t + d)
            log_gb = alpha[t, :] + log_p_blank[t, :] + log_p_dur_pos[t, :, d_pos - 1] + beta[t_next, :] - log_z
            gamma_blank[t, :, d_pos - 1] = np.exp(np.minimum(log_gb, 0.0))
            if u_len > 0:
                log_gl = alpha[t, :u_len] + log_p_y[t, :] + log_p_dur[t, :u_len, d_pos] + beta[t_next, 1:] - log_z
                gamma_lbl[t, :u_len, d_pos] = np.exp(np.minimum(log_gl, 0.0))

    occ_blank = np.sum(gamma_blank, axis=-1)
    occ_lbl = np.sum(gamma_lbl, axis=-1)
    occ_total = occ_blank + occ_lbl

    grad_tok = occ_total[:, :, None] * p_tok
    grad_tok[:, :, blank_id] -= occ_blank
    if u_len > 0:
        grad_tok[:, u_idx, y] -= occ_lbl[:, :u_len]

    grad_dur = occ_lbl[:, :, None] * p_dur - gamma_lbl
    grad_dur[:, :, 1:] += occ_blank[:, :, None] * p_dur_pos - gamma_blank

    return nll, grad_tok.astype(np.float32), grad_dur.astype(np.float32), alpha, beta


def make_tdt_lattice_loss_fn(targets: Sequence[int] | np.ndarray, *, blank_id: int = BLANK_ID):
    """Returns an MLX `@mx.custom_function` loss `(tok_logits, dur_logits) -> scalar_nll` for `targets`."""
    y_np = np.asarray(targets, dtype=np.int64).reshape(-1)

    @mx.custom_function
    def _loss_fn(tok_logits: mx.array, dur_logits: mx.array) -> mx.array:
        nll, _, _, _, _ = tdt_forward_backward_numpy(
            np.array(tok_logits, dtype=np.float32),
            np.array(dur_logits, dtype=np.float32),
            y_np,
            blank_id=blank_id,
        )
        return mx.array(float(nll), dtype=mx.float32)

    @_loss_fn.vjp
    def _loss_vjp(primals, cotangent, _output):
        tok_logits, dur_logits = primals
        _, g_tok, g_dur, _, _ = tdt_forward_backward_numpy(
            np.array(tok_logits, dtype=np.float32),
            np.array(dur_logits, dtype=np.float32),
            y_np,
            blank_id=blank_id,
        )
        scale = cotangent.astype(mx.float32)
        return (mx.array(g_tok, dtype=mx.float32) * scale, mx.array(g_dur, dtype=mx.float32) * scale)

    return _loss_fn


def tdt_joint_utterance_loss(
    enc_frames: mx.array,
    pred_states: mx.array,
    joint_out_w: mx.array,
    joint_out_b: mx.array,
    targets: Sequence[int] | np.ndarray,
    *,
    blank_id: int = BLANK_ID,
    normalize_by_frames: bool = True,
) -> mx.array:
    """Evaluates full `[T, U+1]` TDT joint lattice loss from `enc_frames [T, D]` and `pred_states [U+1, D]`."""
    t_len = int(enc_frames.shape[0])
    joint_h = mx.maximum(enc_frames[:, None, :] + pred_states[None, :, :], 0.0)
    logits = mx.matmul(joint_h, joint_out_w.T) + joint_out_b
    vocab_plus_1 = int(joint_out_w.shape[0]) - len(DURATIONS)
    loss_fn = make_tdt_lattice_loss_fn(targets, blank_id=blank_id)
    raw_nll = loss_fn(logits[:, :, :vocab_plus_1], logits[:, :, vocab_plus_1:])
    return raw_nll / float(max(t_len, 1)) if normalize_by_frames else raw_nll


__all__ = [
    "make_tdt_lattice_loss_fn",
    "tdt_forward_backward_numpy",
    "tdt_joint_utterance_loss",
]
