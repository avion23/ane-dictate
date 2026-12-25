"""Unit tests for Hessian-optimal W4_LINEAR GPTQ, PackedW4LinearWeights, and CoreML INT4 MIL replay."""

from __future__ import annotations

import numpy as np
import pytest

from ane_weights.cohere.healing import solve_moment_gptq_w4_linear
from ane_weights.cohere.mil_encoder import inject_cached_w4_linear_weights
from ane_weights.cohere.quant_pack import PackedW4LinearWeights


def test_solve_moment_gptq_w4_linear_improves_over_rtn_and_monotonic() -> None:
    rng = np.random.default_rng(42)
    out_c, in_c = 64, 128
    # Heavy-tailed weights with correlated activation covariance (realistic Conformer/FFN outlier regime).
    w = rng.normal(0.0, 0.15, size=(out_c, in_c)).astype(np.float32)
    w[:, 0] *= 8.0
    w[3, 17] = 3.5
    w[10, :] = 0.0  # exact zero row must remain zero with zero scale

    factors = rng.normal(0.0, 1.0, size=(256, in_c))
    factors[:, :8] *= 5.0
    factors = factors + 0.3 * rng.normal(0.0, 1.0, size=(256, 1))
    moment = (factors.T @ factors) / float(factors.shape[0])

    w_q, q_i8, sc_f16, mse_gptq, mse_rtn = solve_moment_gptq_w4_linear(
        w, moment, damp_rel=1e-2, block_cols=32, actorder=True, compute_rtn_baseline=True
    )

    assert w_q.shape == w.shape
    assert q_i8.dtype == np.int8 and q_i8.shape == w.shape
    assert sc_f16.dtype == np.float16 and sc_f16.shape == (out_c,)
    assert int(np.min(q_i8)) >= -7 and int(np.max(q_i8)) <= 7
    assert np.all(np.isfinite(sc_f16)) and np.all(sc_f16 >= 0.0)
    assert sc_f16[10] == np.float16(0.0) and np.all(q_i8[10] == 0)

    recon = q_i8.astype(np.float32) * sc_f16.astype(np.float32)[:, None]
    np.testing.assert_array_equal(w_q, recon)
    assert mse_gptq < mse_rtn * 0.85

    # Per-row monotonicity vs exact CoreML absmax/7 RTN.
    absmax = np.max(np.abs(w.astype(np.float64)), axis=1)
    active = absmax > 0.0
    s0 = np.where(active, np.clip(absmax / 7.0, 6e-8, 65504.0), 0.0).astype(np.float16).astype(np.float64)
    inv_s0 = np.where(active & (s0 > 0.0), 1.0 / np.maximum(s0, 1e-30), 0.0)
    q0 = np.clip(np.rint(w.astype(np.float64) * inv_s0[:, None]), -7.0, 7.0)
    q0[~active] = 0.0
    w0 = q0 * s0[:, None]
    dg = w.astype(np.float64) - w_q.astype(np.float64)
    dr = w.astype(np.float64) - w0
    row_g = np.einsum("ij,ij->i", dg @ moment, dg)
    row_r = np.einsum("ij,ij->i", dr @ moment, dr)
    assert np.all(row_g <= row_r + 1e-9)


def test_packed_w4_linear_weights_bit_exact_odd_and_signed() -> None:
    packed = PackedW4LinearWeights()
    q = np.array(
        [
            [-7, -6, -5, -4, -3, -2, -1],
            [0, 1, 2, 3, 4, 5, 7],
            [0, 0, 0, 0, 0, 0, 0],
        ],
        dtype=np.int8,
    )
    sc = np.array([0.125, 0.5, 0.0], dtype=np.float16)
    packed.set_packed("l0_ff1_gu", q, sc)

    q_out, sc_out = packed.unpack_int4_and_scales("l0_ff1_gu")
    np.testing.assert_array_equal(q_out, q)
    np.testing.assert_array_equal(sc_out, sc)
    expected = (q.astype(np.float32) * sc.astype(np.float32)[:, None]).astype(np.float16)
    np.testing.assert_array_equal(packed["l0_ff1_gu"], expected)

    with pytest.raises(ValueError, match="int4 codes"):
        packed.set_packed("bad_range", np.array([[-8, 0]], dtype=np.int8), np.array([0.1], dtype=np.float16))
    with pytest.raises(ValueError, match="zero scale"):
        packed.set_packed("bad_zero", np.array([[1, 0]], dtype=np.int8), np.array([0.0], dtype=np.float16))


def test_inject_cached_w4_linear_weights_exact_mil_roundtrip() -> None:
    ct = pytest.importorskip("coremltools")
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types

    rng = np.random.default_rng(7)
    out_c, in_c = 8, 16
    w_init = rng.normal(0.0, 0.2, size=(out_c, in_c, 1, 1)).astype(np.float16)
    q_i8 = rng.integers(-7, 8, size=(out_c, in_c), dtype=np.int8)
    q_i8[2, :] = 0
    sc_f16 = np.array([0.04, 0.09, 0.0, 0.13, 0.07, 0.22, 0.11, 0.05], dtype=np.float16)

    @mb.program(input_specs=[mb.TensorSpec(shape=(1, in_c, 1, 4), dtype=types.fp16)], opset_version=ct.target.iOS18)
    def prog(x):
        return mb.conv(x=x, weight=w_init, name="l0_test_conv")

    ml = ct.convert(
        prog,
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.iOS18,
        skip_model_load=True,
    )
    rebuilt = inject_cached_w4_linear_weights(ml, {"l0_test_conv": (q_i8, sc_f16)})

    q_ops = [
        op
        for op in rebuilt._mil_program.functions["main"].operations
        if op.op_type == "constexpr_blockwise_shift_scale"
    ]
    assert len(q_ops) == 1
    q_op = q_ops[0]
    assert q_op.offset is None
    np.testing.assert_array_equal(q_op.data.val.astype(np.int8).reshape(out_c, in_c), q_i8)
    np.testing.assert_array_equal(q_op.scale.val.astype(np.float16).reshape(out_c), sc_f16)


def test_quantize_w4_linear_clipped_rtn_beats_absmax_on_outliers() -> None:
    from ane_weights.gptq import quantize_w4_linear_clipped_rtn

    rng = np.random.default_rng(123)
    w = rng.normal(0.0, 0.1, size=(32, 256)).astype(np.float32)
    w[:, 0] *= 7.0  # outlier column hurts absmax/7 RTN
    w[5, :] = 0.0

    w_q, q_i8, sc_f16 = quantize_w4_linear_clipped_rtn(w, clip_grid_steps=19, min_clip_frac=0.60)
    assert q_i8.dtype == np.int8 and int(np.min(q_i8)) >= -7 and int(np.max(q_i8)) <= 7
    assert sc_f16[5] == np.float16(0.0) and np.all(q_i8[5] == 0)
    np.testing.assert_array_equal(w_q, q_i8.astype(np.float32) * sc_f16.astype(np.float32)[:, None])

    absmax = np.max(np.abs(w), axis=1)
    active = absmax > 0.0
    s0 = np.where(active, np.clip(absmax / 7.0, 6e-8, 65504.0), 0.0).astype(np.float16).astype(np.float32)
    inv_s0 = np.where(active & (s0 > 0.0), 1.0 / np.maximum(s0, 1e-30), 0.0)
    w0 = np.clip(np.rint(w * inv_s0[:, None]), -7.0, 7.0) * s0[:, None]
    w0[~active] = 0.0
    err_clip = np.sum((w - w_q) ** 2, axis=1)
    err_rtn = np.sum((w - w0) ** 2, axis=1)
    assert np.all(err_clip <= err_rtn + 1e-12)
    assert float(np.sum(err_clip)) < float(np.sum(err_rtn)) * 0.85
