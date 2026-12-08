"""Verification tests for the 4 clean-slate retraining structural upgrades:
  1. Exact differentiable TDT forward-backward lattice loss (partition conservation + finite-diff VJP).
  2. Stochastic bounded right-context masking in FastConformer self-attention and 9-tap depthwise conv.
  3. MEMS microphone acoustic transfer profile + rising-pitch declarative interrogatives + MDE benchmark planner.
  4. LnGuard.ALL-from-step-0 ANE-QAT default + TrainScope gradient masking.
"""

from __future__ import annotations

import argparse

import mlx.core as mx
import numpy as np
import pytest

from ane_weights import corpus_audit, distill_ane
from ane_weights.acoustics import apply_mems_mic_profile
from ane_weights.parakeet_ref import _dw_conv1d, build_right_context_attn_mask
from ane_weights.tdt_loss import (
    make_tdt_lattice_loss_fn,
    tdt_forward_backward_numpy,
    tdt_joint_utterance_loss,
)
from ane_weights.types import LAYERS


def test_tdt_forward_backward_partition_and_probability_conservation() -> None:
    rng = np.random.default_rng(20261208)
    t_len, vocab = 6, 4  # tokens 0..3, blank = 4
    blank_id = vocab
    # Input-independent (u-invariant) logits let us enumerate every possible token sequence y of length 0..T*3
    # or verify exact alpha[T, U] == beta[0, 0] and total probability sum over all transcripts == 1.0.
    base_tok = rng.normal(0.0, 0.7, size=(t_len, 1, vocab + 1)).astype(np.float64)
    base_dur = rng.normal(0.0, 0.7, size=(t_len, 1, 5)).astype(np.float64)
    # Forbid d=0 on label emissions (-40 logit) so sequence length U is strictly bounded by T!
    base_dur[:, :, 0] = -80.0

    total_prob = 0.0
    for u_len in range(0, t_len + 1):
        tok_u = np.repeat(base_tok, u_len + 1, axis=1)
        dur_u = np.repeat(base_dur, u_len + 1, axis=1)
        num_seqs = vocab**u_len
        for code in range(num_seqs):
            seq = []
            rem = code
            for _ in range(u_len):
                seq.append(rem % vocab)
                rem //= vocab
            y = np.asarray(seq, dtype=np.int64)
            nll, _, _, alpha, beta = tdt_forward_backward_numpy(tok_u, dur_u, y, blank_id=blank_id)
            assert nll >= -1e-9
            assert abs(float(alpha[t_len, u_len]) - float(beta[0, 0])) < 1e-9
            total_prob += float(np.exp(-nll))

    assert abs(total_prob - 1.0) < 1e-6


def test_tdt_forward_backward_analytical_gradients_match_finite_differences() -> None:
    rng = np.random.default_rng(42)
    t_len, u_len, vocab = 5, 3, 6
    blank_id = vocab
    tok = rng.normal(0.0, 0.8, size=(t_len, u_len + 1, vocab + 1)).astype(np.float64)
    dur = rng.normal(0.0, 0.8, size=(t_len, u_len + 1, 5)).astype(np.float64)
    targets = np.array([2, 0, 5], dtype=np.int64)

    nll, g_tok, g_dur, alpha, beta = tdt_forward_backward_numpy(tok, dur, targets, blank_id=blank_id)
    assert nll > 0.0
    assert abs(float(alpha[t_len, u_len]) - float(beta[0, 0])) < 1e-9

    eps = 1e-5
    for _ in range(18):
        ti = int(rng.integers(0, t_len))
        ui = int(rng.integers(0, u_len + 1))
        ki = int(rng.integers(0, vocab + 1))
        tok_p = tok.copy()
        tok_m = tok.copy()
        tok_p[ti, ui, ki] += eps
        tok_m[ti, ui, ki] -= eps
        lp, *_ = tdt_forward_backward_numpy(tok_p, dur, targets, blank_id=blank_id)
        lm, *_ = tdt_forward_backward_numpy(tok_m, dur, targets, blank_id=blank_id)
        fd = (lp - lm) / (2.0 * eps)
        assert abs(float(g_tok[ti, ui, ki]) - fd) < 2e-4

    for _ in range(18):
        ti = int(rng.integers(0, t_len))
        ui = int(rng.integers(0, u_len + 1))
        di = int(rng.integers(0, 5))
        dur_p = dur.copy()
        dur_m = dur.copy()
        dur_p[ti, ui, di] += eps
        dur_m[ti, ui, di] -= eps
        lp, *_ = tdt_forward_backward_numpy(tok, dur_p, targets, blank_id=blank_id)
        lm, *_ = tdt_forward_backward_numpy(tok, dur_m, targets, blank_id=blank_id)
        fd = (lp - lm) / (2.0 * eps)
        assert abs(float(g_dur[ti, ui, di]) - fd) < 2e-4


def test_mlx_custom_vjp_propagates_through_joint_projection() -> None:
    rng = np.random.default_rng(7)
    t_len, u_len, d_joint, vocab = 6, 2, 8, 5
    blank_id = vocab
    enc = mx.array(rng.normal(0.0, 0.5, size=(t_len, d_joint)).astype(np.float32))
    pred = mx.array(rng.normal(0.0, 0.5, size=(u_len + 1, d_joint)).astype(np.float32))
    out_w = mx.array(rng.normal(0.0, 0.4, size=(vocab + 1 + 5, d_joint)).astype(np.float32))
    out_b = mx.array(rng.normal(0.0, 0.1, size=(vocab + 1 + 5,)).astype(np.float32))
    targets = [1, 3]

    def f(e_in: mx.array) -> mx.array:
        return tdt_joint_utterance_loss(
            e_in, pred, out_w, out_b, targets, blank_id=blank_id, normalize_by_frames=True
        )

    val, grad_e = mx.value_and_grad(f)(enc)
    mx.eval(val, grad_e)
    assert float(val) > 0.0
    grad_np = np.array(grad_e, dtype=np.float64)
    assert np.all(np.isfinite(grad_np)) and float(np.linalg.norm(grad_np)) > 1e-4

    loss_fn = make_tdt_lattice_loss_fn(targets, blank_id=blank_id)
    assert callable(loss_fn)


def test_bounded_right_context_mask_blocks_future_leakage() -> None:
    mask = np.array(build_right_context_attn_mask(6, right_context_frames=2))
    assert mask.shape == (1, 1, 6, 6)
    # Query frame 1 can see keys 0, 1, 2, 3 (<= 1 + 2), blocked on 4, 5.
    assert np.all(mask[0, 0, 1, :4] == 0.0)
    assert np.all(mask[0, 0, 1, 4:] <= -1e3)

    # 9-tap depthwise conv with right_context_frames=1 must be strictly invariant to changes at t + 2..T.
    rng = np.random.default_rng(19)
    d_c = 8
    g_a = rng.normal(0.0, 1.0, size=(1, 10, d_c)).astype(np.float32)
    g_b = g_a.copy()
    g_b[:, 5:, :] += 50.0  # perturb future frames t >= 5
    dw_w = mx.array(rng.normal(0.0, 0.5, size=(d_c, 9, 1)).astype(np.float32))
    dw_b = mx.array(np.zeros(d_c, dtype=np.float32))
    y_a = np.array(_dw_conv1d(mx.array(g_a), dw_w, dw_b, right_context_frames=1))
    y_b = np.array(_dw_conv1d(mx.array(g_b), dw_w, dw_b, right_context_frames=1))
    # Frame t=3 can see at most t=4 (right_context_frames=1), so frames t=0..3 must match identically!
    np.testing.assert_allclose(y_a[:, :4, :], y_b[:, :4, :], atol=1e-6)


def test_mems_mic_profile_and_retraining_quota_planner() -> None:
    rng = np.random.default_rng(99)
    t = np.arange(16000, dtype=np.float32) / 16000.0
    speech_like = (0.12 * np.sin(2.0 * np.pi * 220.0 * t) + 0.05 * np.sin(2.0 * np.pi * 4200.0 * t)).astype(np.float32)
    filtered = apply_mems_mic_profile(rng, speech_like)
    assert filtered.shape == speech_like.shape and filtered.dtype == np.float32
    assert np.all(np.isfinite(filtered)) and float(np.max(np.abs(filtered))) <= 0.981

    assert set(corpus_audit.RISING_DECLARATIVE_INTERROGATIVES.keys()) == {"en", "de", "fr", "es", "it", "nl"}
    plan_05 = corpus_audit.plan_retraining_benchmark_quotas(target_mde_pp=0.50)
    plan_10 = corpus_audit.plan_retraining_benchmark_quotas(target_mde_pp=1.00)
    assert plan_05["total_eval_clips"] >= 1000
    assert plan_05["total_eval_clips"] > 3 * plan_10["total_eval_clips"]
    assert plan_05["total_interrogative_clips"] >= int(0.18 * plan_05["total_eval_clips"])


def test_train_scope_masking_and_distill_cli_defaults() -> None:
    fake_grads = {
        "sub_out_w": mx.ones((4, 4)),
        "sub_out_b": mx.ones((4,)),
        "joint_enc_w": mx.ones((4, 4)),
        "joint_enc_b": mx.ones((4,)),
        "layers": [
            {"ff1_w1": mx.ones((4, 4)), "ff2_w2": mx.ones((4, 4)), "qkv_w": mx.ones((4, 4)), "dw_w": mx.ones((4, 9, 1))}
            for _ in range(LAYERS)
        ],
    }
    top4 = distill_ane.mask_grads_for_train_scope(fake_grads, distill_ane.TrainScope.HEAD_AND_TOP4)
    assert float(mx.sum(mx.abs(top4["sub_out_w"]))) == 0.0
    assert float(mx.sum(mx.abs(top4["layers"][0]["qkv_w"]))) == 0.0
    assert float(mx.sum(mx.abs(top4["layers"][LAYERS - 1]["qkv_w"]))) == 16.0
    assert float(mx.sum(mx.abs(top4["joint_enc_w"]))) == 16.0

    ach = distill_ane.mask_grads_for_train_scope(fake_grads, distill_ane.TrainScope.ATTENTION_CONV_HEAD)
    assert float(mx.sum(mx.abs(ach["layers"][0]["ff1_w1"]))) == 0.0
    assert float(mx.sum(mx.abs(ach["layers"][0]["qkv_w"]))) == 16.0

    parser = argparse.ArgumentParser()
    distill_ane.add_distill_arguments(parser)
    parsed = parser.parse_args(
        [
            "--src",
            "s",
            "--out",
            "o",
            "--corpus-dir",
            "c",
            "--right-context-frames",
            "2",
            "--tdt-lattice-weight",
            "0.5",
            "--train-scope",
            "attention_conv_head",
        ]
    )
    assert parsed.right_context_frames == 2
    assert parsed.tdt_lattice_weight == pytest.approx(0.5)
    assert parsed.train_scope == "attention_conv_head"
