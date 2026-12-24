"""Focused unit tests for the surviving pure-NumPy/SciPy GPTQ math and clip-loading helpers in `ane_weights.gptq`."""

from __future__ import annotations

import json
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.io import wavfile

from ane_weights.audio import write_wav_f32
from ane_weights.gptq import (
    GptqSweepCache,
    centered_covariance,
    cholesky_hessian_inv_upper,
    gptq_bias_correction,
    gptq_quantize_matrix,
    load_calibration_clips,
    read_audio_16k_f32,
    weighted_kmeans_1d_fp16,
)
from ane_weights.types import FP16_MIN_NORMAL


def test_cholesky_hessian_inv_upper_handles_ill_conditioned_and_dead_columns() -> None:
    rng = np.random.default_rng(7)
    x = rng.normal(0.0, 1.0, size=(128, 32))
    x[:, 1] = x[:, 0] * 0.999 + 1e-4 * rng.normal(size=128)
    x[:, 5] = 0.0
    h = (2.0 / 128.0) * (x.T @ x)

    u_inv = cholesky_hessian_inv_upper(h, damp_frac=0.01)
    assert u_inv.shape == (32, 32)
    assert np.all(np.isfinite(u_inv))
    assert np.allclose(np.tril(u_inv, -1), 0.0)
    h_inv = u_inv.T @ u_inv
    assert np.all(np.linalg.eigvalsh(h_inv) > 0.0)
    mean_diag = float(np.mean(np.diag(h)[np.diag(h) > 0.0]))
    h_reg = h.copy()
    h_reg[5, 5] = mean_diag
    h_reg[np.diag_indices(32)] += 0.01 * mean_diag
    assert np.allclose(h_reg @ h_inv, np.eye(32), atol=1e-9)


def test_cholesky_hessian_singular_and_indefinite_fallback() -> None:
    u_zero = cholesky_hessian_inv_upper(np.zeros((8, 8), dtype=np.float64), damp_frac=0.01)
    assert np.all(np.isfinite(u_zero))
    assert np.all(np.diag(u_zero) > 0.0)

    h_rank1 = np.ones((8, 8), dtype=np.float64)
    diag_r1: dict[str, Any] = {}
    with pytest.warns(RuntimeWarning, match="escalated damping"):
        u_r1 = cholesky_hessian_inv_upper(h_rank1, damp_frac=0.0, diagnostics=diag_r1)
    assert (
        diag_r1["fallback_used"] is True
        and diag_r1["method"] == "cholesky_escalated"
        and diag_r1["damp_attempts"] > 1
    )
    assert np.all(np.isfinite(u_r1))
    assert np.allclose(np.tril(u_r1, -1), 0.0)
    assert np.all(np.linalg.eigvalsh(u_r1.T @ u_r1) > 0.0)
    assert float(np.max(np.abs(np.triu(u_r1, 1)))) > 1e-3

    h_indef = np.diag([10.0, 4.0, 1.0, 0.5, 0.2, 0.1, 1.0, 1.0])
    h_indef[6, 7] = h_indef[7, 6] = 5000.0
    diag_indef: dict[str, Any] = {}
    with pytest.warns(RuntimeWarning, match="eigh\\+QR"):
        u_indef = cholesky_hessian_inv_upper(h_indef, damp_frac=0.01, diagnostics=diag_indef)
    assert diag_indef["fallback_used"] is True and diag_indef["method"] == "eigh_qr"
    assert np.all(np.isfinite(u_indef))
    assert np.allclose(np.tril(u_indef, -1), 0.0)
    assert np.all(np.diag(u_indef) > 0.0)
    assert np.all(np.linalg.eigvalsh(u_indef.T @ u_indef) > 0.0)

    h_nan = np.eye(4, dtype=np.float64)
    h_nan[0, 2] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        cholesky_hessian_inv_upper(h_nan)


def test_weighted_kmeans_1d_fp16_stability_and_weighting() -> None:
    vals = np.concatenate([np.zeros(80), np.linspace(-2.0, -0.2, 10), np.linspace(0.2, 2.0, 10)])[None, :]
    cw = np.ones(100, dtype=np.float64)
    cw[:80] = 1e6
    cents = weighted_kmeans_1d_fp16(vals, cw, n_centroids=16, n_iter=20)
    assert len(cents) == 16
    assert np.all(np.isfinite(cents))
    assert float(np.min(cents)) <= -1.9 and float(np.max(cents)) >= 1.9

    vals_small = np.array([[-2.0, -1.9, 0.0, 0.1, 2.0, 2.1]], dtype=np.float64)
    wts_small = np.array([1.0, 1.0, 100.0, 100.0, 1.0, 1.0], dtype=np.float64)
    cents_small = weighted_kmeans_1d_fp16(vals_small, wts_small, n_centroids=2, n_iter=15)
    assert len(cents_small) <= 2 and np.all(np.isfinite(cents_small))

    with pytest.raises(ValueError, match="non-finite"):
        weighted_kmeans_1d_fp16(np.array([[1.0, np.nan]]), np.ones(2))
    with pytest.raises(ValueError, match="non-finite"):
        weighted_kmeans_1d_fp16(vals, np.where(np.arange(100) == 0, np.nan, 1.0))


def test_gptq_quantize_matrix_q4_lut_budget_and_beats_rtn() -> None:
    rng = np.random.default_rng(42)
    out_c, in_c = 64, 128
    scales = np.geomspace(10.0, 0.2, in_c)
    x = rng.normal(0.0, 1.0, size=(512, in_c)) * scales[None, :]
    x[:, :16] = x[:, :16] + 0.8 * x[:, 16:32]
    h = (2.0 / len(x)) * (x.T @ x)
    w = rng.normal(0.0, 0.15, size=(out_c, in_c)).astype(np.float32)

    w_rtn = gptq_quantize_matrix(w, np.eye(in_c, dtype=np.float64), "q4", blocksize=in_c, group_size=32)
    w_gptq = gptq_quantize_matrix(w, h, "q4", damp_frac=0.01, blocksize=32, group_size=32)

    w_gptq_f16 = w_gptq.astype(np.float16)
    for g in range(out_c // 32):
        uniq = np.unique(w_gptq_f16[g * 32 : (g + 1) * 32])
        assert len(uniq) <= 16, f"group {g} had {len(uniq)} unique FP16 values"

    y_ref = x @ w.T
    assert float(np.mean((x @ w_gptq.T - y_ref) ** 2)) < float(np.mean((x @ w_rtn.T - y_ref) ** 2))


def test_gptq_quantize_matrix_q8_blocked_matches_unblocked_and_beats_rtn() -> None:
    rng = np.random.default_rng(99)
    out_c, in_c = 48, 96
    scales = np.geomspace(8.0, 0.3, in_c)
    x = rng.normal(0.0, 1.0, size=(384, in_c)) * scales[None, :]
    x[:, 0::2] += 0.6 * x[:, 1::2]
    h = (2.0 / len(x)) * (x.T @ x)
    w = rng.normal(0.0, 0.2, size=(out_c, in_c)).astype(np.float32)

    w_b1 = gptq_quantize_matrix(w, h, "q8", damp_frac=0.01, blocksize=1)
    w_b32 = gptq_quantize_matrix(w, h, "q8", damp_frac=0.01, blocksize=32)
    assert np.allclose(w_b1, w_b32, atol=1e-6)

    peaks = np.max(np.abs(w.astype(np.float64)), axis=1)
    row_scales = np.maximum(peaks / 127.0, FP16_MIN_NORMAL).astype(np.float16).astype(np.float64)
    q_rec = np.rint(w_b32.astype(np.float64) / row_scales[:, None])
    assert np.all(np.abs(q_rec) <= 127.0)

    w_rtn = gptq_quantize_matrix(w, np.eye(in_c, dtype=np.float64), "q8", blocksize=32)
    y_ref = x @ w.T
    assert float(np.mean((x @ w_b32.T - y_ref) ** 2)) <= float(np.mean((x @ w_rtn.T - y_ref) ** 2))


def test_centered_covariance_and_gptq_bias_correction_reduce_mean_shift_error() -> None:
    rng = np.random.default_rng(1234)
    out_c, in_c = 32, 64
    mu_true = rng.normal(3.0, 1.5, size=(in_c,))
    x = rng.normal(0.0, 0.4, size=(256, in_c)) + mu_true[None, :]
    second_moment = (x.T @ x) / float(x.shape[0])
    mu = np.mean(x, axis=0)
    cov = centered_covariance(second_moment, mu)
    assert cov.shape == (in_c, in_c)
    assert np.allclose(cov, cov.T, atol=1e-12)
    assert float(np.min(np.linalg.eigvalsh(cov))) >= -1e-12

    w = rng.normal(0.0, 0.2, size=(out_c, in_c)).astype(np.float32)
    b = rng.normal(0.0, 0.1, size=(out_c,)).astype(np.float32)
    w_q = gptq_quantize_matrix(w, 2.0 * cov, "q4", damp_frac=0.01, group_size=32)
    b_hat = gptq_bias_correction(w, w_q, b, mu)

    y_ref = x @ w.T + b[None, :]
    y_no_corr = x @ w_q.T + b[None, :]
    y_corr = x @ w_q.T + b_hat[None, :]
    assert float(np.mean((y_corr - y_ref) ** 2)) < float(np.mean((y_no_corr - y_ref) ** 2))
    assert np.allclose(np.mean(y_corr - y_ref, axis=0), 0.0, atol=1e-5)

    with pytest.raises(ValueError, match="weight_scale"):
        gptq_bias_correction(w, w_q, b, mu, weight_scale=0.0)


def test_gptq_hessian_positive_scale_invariance_and_small_scale_psd_projection() -> None:
    rng = np.random.default_rng(20261211)
    w = rng.normal(0.0, 0.25, size=(32, 32)).astype(np.float32)
    latent = rng.normal(size=(96, 8))
    mix = rng.normal(size=(8, 32)) * np.geomspace(1.0, 50.0, 32)[None, :]
    x = latent @ mix + 0.05 * rng.normal(size=(96, 32))
    h = (x.T @ x) / x.shape[0]

    q4_ref = gptq_quantize_matrix(w, h, "q4")
    for scale in (1e-14, 1e14):
        np.testing.assert_array_equal(gptq_quantize_matrix(w, h * scale, "q4"), q4_ref)

    q8_ref = gptq_quantize_matrix(w, h, "q8")
    for scale in (1e-14, 1e26):
        np.testing.assert_array_equal(gptq_quantize_matrix(w, h * scale, "q8"), q8_ref)

    cw = np.geomspace(1.0, 100.0, 32)
    c_ref = weighted_kmeans_1d_fp16(w, cw, n_centroids=16)
    np.testing.assert_array_equal(weighted_kmeans_1d_fp16(w, cw * 1e-18, n_centroids=16), c_ref)

    q_orth, _ = np.linalg.qr(rng.normal(size=(8, 8)))
    eigs = np.array([2e-8, 1.5e-8, 1.2e-8, 1e-8, 8e-9, 5e-9, 2e-9, -5e-10], dtype=np.float64)
    s_bad = (q_orth * eigs) @ q_orth.T
    cov_fixed = centered_covariance(s_bad, np.zeros(8, dtype=np.float64))
    assert float(np.min(np.linalg.eigvalsh(cov_fixed))) >= -1e-20


def test_load_calibration_clips_and_read_audio_16k_f32(tmp_path: Path) -> None:
    tree_dir = tmp_path / "wav_tree" / "spk_a"
    tree_dir.mkdir(parents=True)
    wav_16k = tree_dir / "a.wav"
    wav_24k = tmp_path / "wav_tree" / "spk_b" / "b_24k.wav"
    wav_24k.parent.mkdir(parents=True)
    t16 = (np.sin(2.0 * np.pi * 440.0 * np.arange(8000) / 16000.0) * 0.3).astype(np.float32)
    write_wav_f32(wav_16k, t16)
    pcm24 = (np.sin(2.0 * np.pi * 440.0 * np.arange(12000) / 24000.0) * 10000.0).astype("<i2")
    with wave.open(str(wav_24k), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(pcm24.tobytes())

    loaded_tree = load_calibration_clips(calib_dir=tmp_path / "wav_tree")
    assert len(loaded_tree) == 2
    assert len(loaded_tree[0]) == 8000 and len(loaded_tree[1]) == 8000

    manifest_dir = tmp_path / "manifest_corpus"
    manifest_dir.mkdir()
    write_wav_f32(manifest_dir / "c0.wav", t16)
    manifest_file = manifest_dir / "manifest.json"
    manifest_file.write_text(json.dumps([{"id": "c0", "wav": "c0.wav"}, {"id": "c1", "audio": str(wav_24k)}]))
    assert len(load_calibration_clips(calib_dir=manifest_dir)) == 2
    assert len(load_calibration_clips(calib_dir=manifest_file)) == 2

    src = (0.25 * np.sin(2.0 * np.pi * 440.0 * np.arange(3200, dtype=np.float32) / 16000.0)).astype(np.float32)
    f32_wav = tmp_path / "float32_clip.wav"
    wavfile.write(str(f32_wav), 16000, src)
    loaded_f32 = read_audio_16k_f32(f32_wav)
    assert loaded_f32.dtype == np.float32 and np.allclose(loaded_f32, src, atol=1e-6)

    with pytest.raises(FileNotFoundError):
        load_calibration_clips(calib_dir=tmp_path / "missing_dir", allow_tts_synthesis=False)


def test_gptq_rejects_unexportable_groups_and_unrepresentable_bias() -> None:
    with pytest.raises(ValueError, match='divisible'):
        gptq_quantize_matrix(np.ones((33, 2)), np.eye(2), 'q4')
    with pytest.raises(ValueError, match='16'):
        gptq_quantize_matrix(np.ones((32, 2)), np.eye(2), 'q4', n_centroids=17)
    with pytest.raises(ValueError, match='col_weights'):
        weighted_kmeans_1d_fp16(np.ones((2, 3)), np.ones(1))
    with pytest.raises(ValueError, match='bias'):
        gptq_bias_correction(np.array([[1e20]]), np.zeros((1, 1)), np.zeros(1), np.array([1e20]))


def test_moment_psd_rejection_is_unit_independent() -> None:
    from ane_weights.cohere.healing import solve_moment_gptq_w4

    for scale in (1, 1e-14):
        with pytest.raises(ValueError, match='indefinite'):
            solve_moment_gptq_w4(np.ones((32, 2)), scale * np.diag([1., -.5]))


def test_calibration_replay_cwd_and_truncation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from ane_weights.gptq import generate_calibration_clips

    src = np.linspace(-.1, .1, 16000, dtype=np.float32)
    root = tmp_path / 'clips'
    first = generate_calibration_clips(root, num_clips=2, synthesizer=lambda *_: src)
    for generated, reloaded in zip(first, load_calibration_clips(root), strict=True):
        np.testing.assert_array_equal(generated, reloaded)
    monkeypatch.chdir(tmp_path)
    wav = tmp_path / 'elsewhere.wav'
    write_wav_f32(wav, src)
    manifest = root / 'manifest.json'
    manifest.write_text(json.dumps([wav.name]))
    with pytest.raises(FileNotFoundError):
        load_calibration_clips(manifest)
    wav.write_bytes(wav.read_bytes()[:-2])
    with pytest.raises((ValueError, OSError), match='truncated'):
        read_audio_16k_f32(wav)


def test_kl_invariant_to_logit_origin_and_q8_narrowing() -> None:
    from ane_weights.cohere.healing import teacher_student_kl_loss

    t = np.array([1., 0.])
    s = t[::-1]
    kl = teacher_student_kl_loss(t, s, temperature=1)
    assert teacher_student_kl_loss(t + 1e15, s + 1e15, temperature=1) == pytest.approx(kl)
    with pytest.raises(ValueError):
        gptq_quantize_matrix(np.array([[1e10, 1e9]]), np.eye(2), 'q8')


def test_oas_uncentered_moment_buckingham_pi_scale_equivariance_and_sink_preservation() -> None:
    """Centered-OAS preserves rank-1 sink mean mu*mu^T and obeys degree-2 scale equivariance."""
    from ane_weights.gptq import oas_uncentered_moment

    rng = np.random.default_rng(20261215)
    d = 64
    n_samples = 16
    sink_mu = np.zeros(d, dtype=np.float64)
    sink_mu[0] = 50.0
    sink_mu[1:5] = np.array([4.0, -3.5, 2.5, -2.0])
    z = rng.normal(size=(n_samples, 8)) @ rng.normal(0.0, 0.4, size=(8, d))
    x = z + sink_mu[None, :]
    s_raw = (x.T @ x) / float(n_samples)
    mu_raw = np.mean(x, axis=0)

    s_oas = oas_uncentered_moment(s_raw, mu_raw, n_eff=12.0)
    assert s_oas.shape == (d, d)
    assert np.allclose(s_oas, s_oas.T, atol=1e-12)
    eigs = np.linalg.eigvalsh(s_oas)
    assert float(eigs[0]) > 0.0

    for j in range(1, 5):
        assert abs(s_oas[0, j] - mu_raw[0] * mu_raw[j]) < 0.25 * abs(mu_raw[0] * mu_raw[j])

    for c in (1e-6, 37.5, 1e5):
        scaled = oas_uncentered_moment((c * c) * s_raw, c * mu_raw, n_eff=12.0)
        assert np.allclose(scaled, (c * c) * s_oas, rtol=1e-11, atol=1e-11 * c * c)


def test_greedy_d2_beats_uniform_quantile_on_heavy_tails_and_monotonic_group_gate() -> None:
    """Greedy-D2 + 1D Lloyd-Max slashes heavy-tail max|err| vs quantile seeding and enforces group non-inferiority."""
    from ane_weights.cohere.healing import lloyd_1d_centroids
    from ane_weights.gptq import batched_greedy_d2_kmeans_1d_fp16, quantize_groups_to_sorted_lut

    rng = np.random.default_rng(20261216)
    core = rng.normal(0.0, 0.05, size=(4, 32, 256))
    spikes = rng.choice([0.0, 1.0], size=(4, 32, 256), p=[0.992, 0.008]) * rng.normal(0.0, 0.65, size=(4, 32, 256))
    w_heavy = (core + spikes).astype(np.float32)

    ones = np.ones(256, dtype=np.float64)
    c_d2 = batched_greedy_d2_kmeans_1d_fp16(w_heavy, ones, n_centroids=16)
    q_d2 = quantize_groups_to_sorted_lut(w_heavy.reshape(128, 256).astype(np.float64), c_d2, 32)

    q_quant = np.empty_like(q_d2)
    w2d = w_heavy.reshape(128, 256).astype(np.float64)
    for g in range(4):
        grp = w2d[g * 32 : (g + 1) * 32]
        c_q = lloyd_1d_centroids(grp, n_centroids=16, iters=20)
        idx = np.argmin(np.abs(grp[..., None] - c_q[None, None, :]), axis=-1)
        q_quant[g * 32 : (g + 1) * 32] = c_q[idx]

    max_err_d2 = float(np.max(np.abs(w2d - q_d2)))
    max_err_quant = float(np.max(np.abs(w2d - q_quant)))
    mse_d2 = float(np.mean((w2d - q_d2) ** 2))
    mse_quant = float(np.mean((w2d - q_quant) ** 2))
    assert max_err_d2 < 0.55 * max_err_quant
    assert mse_d2 < mse_quant

    z = rng.normal(size=(96, 16)) @ rng.normal(size=(16, 256))
    h = (2.0 / 96.0) * (z.T @ z) + 0.02 * np.eye(256)
    rw = rng.uniform(0.4, 2.5, size=(128,))
    w_gptq = gptq_quantize_matrix(w_heavy.reshape(128, 256), h, "q4", group_size=32, row_weights=rw)

    h_diag = np.diag(h)
    col_imp = np.maximum(h_diag / np.max(h_diag), 1e-12)
    rw_norm = rw / np.max(rw)
    c_init = batched_greedy_d2_kmeans_1d_fp16(
        w2d.reshape(4, 32, 256), col_imp, row_weights=rw_norm.reshape(4, 32), n_centroids=16
    )
    q_rtn0 = quantize_groups_to_sorted_lut(w2d, c_init, 32).astype(np.float16).astype(np.float64)
    for g in range(4):
        sl = slice(g * 32, (g + 1) * 32)
        dg = w2d[sl] - w_gptq[sl].astype(np.float64)
        dr = w2d[sl] - q_rtn0[sl]
        lg = float(np.sum(rw_norm[sl] * np.sum((dg @ h) * dg, axis=1)))
        lr = float(np.sum(rw_norm[sl] * np.sum((dr @ h) * dr, axis=1)))
        assert lg <= lr + 1e-10 * max(lr, 1.0)


def test_greedy_d2_constant_plateau_preserves_monotonic_bins() -> None:
    """Repeated non-power-of-two plateaus (e.g., 0.3f32) must not trigger -1 ULP bin inversions in searchsorted."""
    from ane_weights.gptq import batched_greedy_d2_kmeans_1d_fp16

    rng = np.random.default_rng(777)
    w = np.full((4, 32, 32), np.float32(0.3), dtype=np.float32)
    mask = rng.random(w.shape) < 0.05
    w[mask] = rng.normal(0.0, 2.0, size=int(mask.sum())).astype(np.float32)
    col_w = rng.uniform(0.01, 10.0, size=(32,)).astype(np.float64)

    c_f32 = batched_greedy_d2_kmeans_1d_fp16(w, col_w, n_centroids=16)
    c_f64 = batched_greedy_d2_kmeans_1d_fp16(w.astype(np.float64), col_w, n_centroids=16)
    assert np.all(np.isfinite(c_f32))
    assert np.all(np.diff(c_f32, axis=1) >= 0.0)
    assert np.allclose(c_f32, c_f64, atol=1e-2)
    # Plateau value 0.3 must be accurately represented in every group's LUT.
    for g in range(4):
        assert float(np.min(np.abs(c_f32[g] - 0.3))) < 1e-2


def test_oas_direct_covariance_avoids_sink_cancellation_and_unified_block_default() -> None:
    import inspect

    from ane_weights.cohere import exporter as exp_mod
    from ane_weights.cohere.healing import solve_block_gptq_w4, solve_moment_gptq_w4
    from ane_weights.gptq import oas_uncentered_moment

    assert callable(exp_mod.main) and callable(exp_mod.export_cohere_bundle)
    assert inspect.signature(gptq_quantize_matrix).parameters["blocksize"].default == 64
    assert inspect.signature(solve_moment_gptq_w4).parameters["block_cols"].default == 64
    assert inspect.signature(solve_block_gptq_w4).parameters["block_cols"].default == 64
    assert inspect.signature(exp_mod.run_sequential_cohere_gptq_w4).parameters["block_cols"].default == 64

    # mu_0 = 1e6 -> mu_0^2 = 1e12, while true variance is 1.0 (subtractive S - mu*mu^T loses ~40 bits of precision).
    d = 16
    rng = np.random.default_rng(101)
    cov_true = np.eye(d, dtype=np.float64)
    z = rng.standard_normal((d, d))
    cov_true = cov_true + 0.05 * (z @ z.T)
    mu = np.zeros(d, dtype=np.float64)
    mu[0] = 1e6
    mu[1] = 1e4
    s_lossy = cov_true + np.outer(mu, mu)

    s_direct = oas_uncentered_moment(s_lossy, mu, n_eff=32.0, covariance=cov_true, base_ridge=0.0, min_shrink=0.04)
    # Compare exact shift invariance: s_direct - np.outer(mu, mu) == s_zero_mu on off-sink channels.
    s_zero_mu = oas_uncentered_moment(cov_true, np.zeros(d), n_eff=32.0, base_ridge=0.0, min_shrink=0.04)
    np.testing.assert_allclose(s_direct[2:, 2:], s_zero_mu[2:, 2:], rtol=1e-12, atol=1e-12)
    # Confirm mu^2 diagonal on sink channel is preserved to float64 rounding, never negative variance.
    assert s_direct[0, 0] > mu[0] ** 2
    with pytest.raises(ValueError, match="covariance"):
        oas_uncentered_moment(s_lossy, mu, n_eff=32.0, covariance=np.eye(d - 1))


def test_q4_full_hessian_lut_refit_monotonic_and_improves_correlated_mse() -> None:
    from ane_weights.gptq import batched_greedy_d2_kmeans_1d_fp16, quantize_groups_to_sorted_lut

    rng = np.random.default_rng(20261219)
    out_c, in_c = 64, 128
    w = rng.normal(0.0, 0.12, size=(out_c, in_c)).astype(np.float32)
    z = rng.normal(size=(160, 8))
    basis = rng.normal(0.0, 0.6, size=(8, in_c))
    x = z @ basis + 2.0 + 0.05 * rng.normal(size=(160, in_c))
    h = (2.0 * (x.T @ x)) / float(x.shape[0])

    q_out = gptq_quantize_matrix(w, h, "q4", damp_frac=0.01, blocksize=64, group_size=32, n_centroids=16)
    q_f16 = q_out.astype(np.float16)
    for g in range(out_c // 32):
        assert np.unique(q_f16[g * 32 : (g + 1) * 32]).size <= 16

    h_diag = np.diag(h)
    col_imp = np.maximum(h_diag / np.max(h_diag), 1e-12)
    c_init = batched_greedy_d2_kmeans_1d_fp16(
        w.astype(np.float64).reshape(out_c // 32, 32, in_c), col_imp, n_centroids=16
    )
    q_rtn = quantize_groups_to_sorted_lut(w.astype(np.float64), c_init, 32).astype(np.float16).astype(np.float64)
    d_q = w.astype(np.float64) - q_out.astype(np.float64)
    d_r = w.astype(np.float64) - q_rtn
    for g in range(out_c // 32):
        sl = slice(g * 32, (g + 1) * 32)
        lg = float(np.sum((d_q[sl] @ h) * d_q[sl]))
        lr = float(np.sum((d_r[sl] @ h) * d_r[sl]))
        assert lg <= lr + 1e-12 * max(lr, 1.0)
    assert float(np.sum((d_q @ h) * d_q)) < float(np.sum((d_r @ h) * d_r))


def test_searchsorted_2d_left_branchless_matches_numpy_exact() -> None:
    from ane_weights.gptq import batched_greedy_d2_kmeans_1d_fp16, searchsorted_2d_left

    rng = np.random.default_rng(20261220)
    for b_len in (0, 1, 2, 3, 4, 5, 6, 15, 16, 17, 319, 320, 321):
        b_v = np.sort(rng.normal(size=(7, b_len)), axis=1)
        if b_len >= 4:
            # Inject constant plateaus and duplicate boundary values.
            b_v[:, 1:3] = b_v[:, 1:2]
            b_v[:, -2:] = b_v[:, -2:-1]
        q = rng.normal(size=(7, max(4, b_len // 2 + 3)))
        if b_len > 0:
            q[:, 0] = b_v[:, 0] - 1.0
            q[:, 1] = b_v[:, 0]
            q[:, 2] = b_v[:, -1]
            q[:, 3] = b_v[:, -1] + 1.0
        got = searchsorted_2d_left(b_v, q)
        ref = np.stack([np.searchsorted(b_v[g], q[g], side="left") for g in range(b_v.shape[0])], axis=0)
        assert np.array_equal(got, ref), f"mismatch at b_len={b_len}"

    # Verify incremental j update handles duplicate centroids identically to broadcast sum.
    vals = np.zeros((3, 32, 64), dtype=np.float32)
    vals[0, :, :32] = -0.5
    vals[0, :, 32:] = 0.5
    vals[1] = rng.normal(0.0, 0.05, size=(32, 64)).astype(np.float32)
    vals[2] = rng.normal(0.0, 1.0, size=(32, 64)).astype(np.float32)
    cw = rng.uniform(0.1, 2.0, size=64)
    cents = batched_greedy_d2_kmeans_1d_fp16(vals, cw, n_centroids=16)
    assert cents.shape == (3, 16)
    assert np.all(np.isfinite(cents))
    assert np.all(cents[:, 1:] >= cents[:, :-1])
    # Groups 1 and 2 have >> 16 unique FP16 values, so all 16 LUT slots must be strictly distinct FP16 values.
    assert np.unique(cents[1].astype(np.float16)).size == 16
    assert np.unique(cents[2].astype(np.float16)).size == 16


def test_batched_greedy_d2_kmeans_1d_fp16_eliminates_sub_ulp_fp16_centroid_collisions() -> None:
    """When two float64 Lloyd centroids round to the same FP16 bit pattern, all 16 LUT slots remain distinct."""
    from ane_weights.gptq import batched_greedy_d2_kmeans_1d_fp16

    rng = np.random.default_rng(20261223)
    # Tight dense spike around 0.125 (FP16 ULP ~ 6.1e-5) plus 40 distinct FP16 outliers so >= 16 unique FP16 exist.
    vals = np.empty((2, 32, 64), dtype=np.float32)
    vals[0] = (0.125 + rng.normal(0.0, 1.5e-5, size=(32, 64))).astype(np.float32)
    vals[0, 0, :40] = np.linspace(-0.5, 0.5, 40, dtype=np.float16).astype(np.float32)
    vals[1] = (0.25 + rng.normal(0.0, 2.0e-5, size=(32, 64))).astype(np.float32)
    vals[1, 0, :40] = np.linspace(-0.8, 0.8, 40, dtype=np.float16).astype(np.float32)

    for cw, rw in (
        (np.ones(64, dtype=np.float64), None),
        (rng.uniform(0.2, 3.0, size=64), rng.uniform(0.5, 2.0, size=(2, 32))),
    ):
        cents = batched_greedy_d2_kmeans_1d_fp16(vals, cw, row_weights=rw, n_centroids=16)
        assert cents.shape == (2, 16)
        for g in range(2):
            c16 = cents[g].astype(np.float16)
            assert np.unique(c16).size == 16
            assert np.all(np.diff(cents[g]) > 0.0)


def test_gptq_sweep_cache_reuses_c_mat_and_r_scaled_bit_identically_across_grid() -> None:
    """GptqSweepCache reuses `c_mat` across (blocksize, damp_frac) and `r_scaled` across blocksize sweeps."""
    rng = np.random.default_rng(20261219)
    out_c, in_c = 128, 192
    w = rng.normal(0.0, 0.18, size=(out_c, in_c)).astype(np.float32)
    latent = rng.normal(size=(256, 16))
    basis = rng.normal(size=(16, in_c)) * np.geomspace(0.4, 25.0, in_c)[None, :]
    x = latent @ basis + 0.04 * rng.normal(size=(256, in_c))
    h = (2.0 / float(x.shape[0])) * (x.T @ x)
    rw = rng.uniform(0.5, 2.5, size=(out_c,))

    cache = GptqSweepCache(max_entries=8)
    blocksizes = (32, 64, 128)
    damps = (1e-4, 1e-3, 1e-2)
    for damp in damps:
        for bs in blocksizes:
            q_cached = gptq_quantize_matrix(
                w,
                h,
                "q4",
                damp_frac=damp,
                blocksize=bs,
                group_size=32,
                row_weights=rw,
                balanced_lut=True,
                sweep_cache=cache,
            )
            q_uncached = gptq_quantize_matrix(
                w,
                h,
                "q4",
                damp_frac=damp,
                blocksize=bs,
                group_size=32,
                row_weights=rw,
                balanced_lut=True,
            )
            np.testing.assert_array_equal(q_cached, q_uncached)

    # 9 sweep calls: c_mat computed once (1 miss, 8 hits); r_scaled & w_h once per damp (3 misses, 6 hits).
    assert cache.stats() == {
        "lut_hits": 8,
        "lut_misses": 1,
        "chol_hits": 6,
        "chol_misses": 3,
        "eval_hits": 6,
        "eval_misses": 3,
    }

    # In-place mutation of W or H never suffers stale-pointer false hits.
    w_mut = w.copy()
    _ = gptq_quantize_matrix(w_mut, h, "q4", damp_frac=1e-3, blocksize=64, sweep_cache=cache)
    prev_lut_misses = cache.lut_misses
    w_mut[0, 0] += np.float32(0.5)
    q_mut_cached = gptq_quantize_matrix(w_mut, h, "q4", damp_frac=1e-3, blocksize=64, sweep_cache=cache)
    q_mut_uncached = gptq_quantize_matrix(w_mut, h, "q4", damp_frac=1e-3, blocksize=64)
    assert cache.lut_misses == prev_lut_misses + 1
    np.testing.assert_array_equal(q_mut_cached, q_mut_uncached)

    # Bounded FIFO eviction and clear() behave deterministically.
    tiny_cache = GptqSweepCache(max_entries=1)
    for damp in (1e-4, 1e-2):
        _ = gptq_quantize_matrix(w, h, "q4", damp_frac=damp, blocksize=64, sweep_cache=tiny_cache)
    assert len(tiny_cache._chol_cache) == 1
    tiny_cache.clear()
    assert tiny_cache.stats()["lut_hits"] == 0 and len(tiny_cache._lut_cache) == 0
    with pytest.raises(ValueError, match="max_entries"):
        GptqSweepCache(max_entries=0)


def test_greedy_d2_l2_tiled_uniform_and_u64_key_sort_edge_cases() -> None:
    from ane_weights.gptq import batched_greedy_d2_kmeans_1d_fp16

    rng = np.random.default_rng(20261221)
    for n_groups, n_rows, n_cols in ((19, 8, 24), (140, 32, 96)):
        vals = rng.normal(0.0, 1.25, size=(n_groups, n_rows, n_cols)).astype(np.float32)
        # Inject IEEE-754 signed zeros, exact duplicates, and +-FP16_MAX saturation values.
        vals[:, 0, 0] = np.float32(-0.0)
        vals[:, 0, 1] = np.float32(+0.0)
        vals[:, 0, 2] = np.float32(-70000.0)
        vals[:, 0, 3] = np.float32(70000.0)
        vals[:, 1, :6] = np.float32(-0.375)

        # 1. Uniform-weight in-place float32.sort fast-path must match perturbed non-uniform u64 sort to FP16 precision.
        cw_unif = np.full(n_cols, 2.5, dtype=np.float64)
        cw_near = cw_unif.copy()
        cw_near[-1] = np.nextafter(2.5, 3.0)
        c_unif = batched_greedy_d2_kmeans_1d_fp16(vals, cw_unif, n_centroids=16)
        c_near = batched_greedy_d2_kmeans_1d_fp16(vals, cw_near, n_centroids=16)
        assert c_unif.shape == (n_groups, 16)
        assert np.all(np.isfinite(c_unif))
        assert np.all(np.diff(c_unif, axis=1) >= 0.0)
        np.testing.assert_allclose(c_unif, c_near, rtol=1e-4, atol=1e-3)

        # 2. Non-uniform col_weights + row_weights u64 packed (key32 << 32) | idx32 path.
        cw = rng.uniform(0.05, 8.0, size=(n_cols,)).astype(np.float64)
        rw = rng.uniform(0.2, 4.0, size=(n_groups, n_rows)).astype(np.float64)
        c_rw = batched_greedy_d2_kmeans_1d_fp16(vals, cw, row_weights=rw, n_centroids=16)
        assert np.all(np.isfinite(c_rw))
        assert np.all(np.diff(c_rw, axis=1) >= 0.0)
        assert np.all(np.abs(c_rw) <= 65504.0)


def test_q4_zero_transpose_lut_refit_covers_duplicate_centroids_and_semidefinite_fallback() -> None:
    import warnings

    from ane_weights.gptq import batched_greedy_d2_kmeans_1d_fp16, quantize_groups_to_sorted_lut

    rng = np.random.default_rng(20261222)
    # 20 groups (> default batch_g) with a bimodal sparse group that collapses k_eff < 16.
    out_c, in_c = 20 * 16, 64
    w = rng.normal(0.0, 0.14, size=(out_c, in_c)).astype(np.float32)
    w[:16] = rng.choice(np.array([-0.25, 0.0, 0.25], dtype=np.float32), size=(16, in_c))
    rw = rng.uniform(0.5, 2.0, size=(out_c,)).astype(np.float64)

    # Rank-deficient zero-damped Hessian exercises eigh_qr (use_r_eval=False) refit branch.
    z = rng.normal(size=(96, 12)) @ rng.normal(0.0, 0.5, size=(12, in_c))
    h_semidef = (2.0 / 96.0) * (z.T @ z)
    for damp in (0.0, 0.015):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            q = gptq_quantize_matrix(
                w, h_semidef, "q4", damp_frac=damp, blocksize=32, group_size=16, n_centroids=16, row_weights=rw
            )
        assert q.shape == (out_c, in_c)
        assert np.all(np.isfinite(q))
        for g in range(out_c // 16):
            assert np.unique(q[g * 16 : (g + 1) * 16].astype(np.float16)).size <= 16
        h_eval = h_semidef
        h_diag = np.maximum(np.diag(h_eval), 0.0)
        col_imp = np.maximum(h_diag / max(float(np.max(h_diag)), 1e-30), 1e-12)
        rw_n = rw / np.max(rw)
        c_init = batched_greedy_d2_kmeans_1d_fp16(
            w.astype(np.float64).reshape(out_c // 16, 16, in_c),
            col_imp,
            row_weights=rw_n.reshape(out_c // 16, 16),
            n_centroids=16,
        )
        q_rtn = quantize_groups_to_sorted_lut(w.astype(np.float64), c_init, 16).astype(np.float16).astype(np.float64)
        dq = w.astype(np.float64) - q.astype(np.float64)
        dr = w.astype(np.float64) - q_rtn
        for g in range(out_c // 16):
            sl = slice(g * 16, (g + 1) * 16)
            lg = float(np.sum(rw_n[sl] * np.sum((dq[sl] @ h_eval) * dq[sl], axis=1)))
            lr = float(np.sum(rw_n[sl] * np.sum((dr[sl] @ h_eval) * dr[sl], axis=1)))
            assert lg <= lr + 1e-10 * max(lr, 1.0)


def test_dtrtri_cholesky_inv_and_l2_tiled_lut16_projection_exact_parity() -> None:
    from scipy.linalg import solve_triangular

    from ane_weights.gptq import cholesky_hessian_inv_upper, quantize_groups_to_sorted_lut

    rng = np.random.default_rng(20261223)
    dim = 96
    z = rng.normal(size=(192, dim))
    h = (z.T @ z) / 192.0
    u_got = cholesky_hessian_inv_upper(h, damp_frac=0.01)
    h_sym = 0.5 * (h + h.T)
    h_reg = h_sym + 0.01 * float(np.mean(np.diag(h_sym))) * np.eye(dim)
    l_rev = np.linalg.cholesky(h_reg[::-1, ::-1])
    u_ref = np.triu(solve_triangular(l_rev, np.eye(dim), lower=True, check_finite=False)[::-1, ::-1])
    np.testing.assert_allclose(u_got, u_ref, rtol=1e-12, atol=1e-13)

    # Multi-tile stride-16 1D LUT binary search must match 3D argmin across >2 MiB tiles and duplicate centroids.
    n_groups, group_size, in_c = 35, 32, 1024
    vals = rng.normal(0.0, 0.5, size=(n_groups * group_size, in_c)).astype(np.float64)
    c_mat = np.sort(rng.normal(0.0, 0.5, size=(n_groups, 16)), axis=1)
    c_mat[0, 3:7] = c_mat[0, 3]
    mids = 0.5 * (c_mat[:, :-1] + c_mat[:, 1:])
    grp = vals.reshape(n_groups, group_size, in_c)
    g_idx = np.arange(n_groups)[:, None, None]
    idx_ref = (grp > mids[:, None, 7:8]).astype(np.intp) << 3
    idx_ref += (grp > mids[g_idx, idx_ref + 3]).astype(np.intp) << 2
    idx_ref += (grp > mids[g_idx, idx_ref + 1]).astype(np.intp) << 1
    idx_ref += (grp > mids[g_idx, idx_ref]).astype(np.intp)
    q_ref = c_mat[g_idx, idx_ref].reshape(n_groups * group_size, in_c)
    q_got = quantize_groups_to_sorted_lut(vals, c_mat, group_size)
    np.testing.assert_array_equal(q_got, q_ref)


def test_gptq_native_kernels_match_numpy_reference() -> None:
    """Differential parity between optional C99/GCD kernels and pure-NumPy references across odd shapes."""
    from ane_weights._gptq_native import (
        load_gptq_native_lib,
        native_als_row_scale_step_f32,
        native_q4_even_pass_block_f32,
        native_q4_refit_gram_f32,
    )
    from ane_weights.cohere.quant_pack import _searchsorted_left_branchless_1d

    if load_gptq_native_lib() is None:
        pytest.skip("clang/Darwin native GPTQ kernels unavailable")

    rng = np.random.default_rng(20261224)
    # 1. als_row_scale_step_f32 across n_centroids in (2, 4, 8, 16) with non-power-of-two shape.
    out_c, in_c = 137, 193
    w_f32 = rng.normal(0.0, 0.25, size=(out_c, in_c)).astype(np.float32)
    inv_r = rng.uniform(0.5, 2.0, size=out_c).astype(np.float32)
    cw = rng.uniform(0.1, 3.0, size=in_c).astype(np.float32)
    for k in (2, 4, 8, 16):
        lut = np.sort(rng.normal(0.0, 0.4, size=k).astype(np.float32))
        mids = np.ascontiguousarray(0.5 * (lut[:-1] + lut[1:]), dtype=np.float32)
        num_c = np.empty(out_c, dtype=np.float64)
        den_c = np.empty(out_c, dtype=np.float64)
        assert native_als_row_scale_step_f32(w_f32, inv_r, lut, mids, cw, num_c, den_c)
        wn = w_f32 * inv_r[:, None]
        q_ref = lut[_searchsorted_left_branchless_1d(mids, wn)]
        q_cw = q_ref * cw[None, :]
        num_ref = np.sum(w_f32 * q_cw, axis=1, dtype=np.float64)
        den_ref = np.sum(q_ref * q_cw, axis=1, dtype=np.float64)
        np.testing.assert_allclose(num_c, num_ref, rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(den_c, den_ref, rtol=1e-6, atol=1e-7)

    # 2. q4_even_pass_block_f32 for n_groups=1 and n_groups>1 across n_centroids in (2, 4, 8, 16).
    for n_groups, group_size in ((1, 139), (3, 47)):
        rows = n_groups * group_size
        cnt = 37
        for k in (2, 4, 8, 16):
            wb_ref = rng.normal(0.0, 0.3, size=(cnt, rows)).astype(np.float32)
            wb_c = wb_ref.copy()
            ub = np.triu(rng.uniform(0.05, 0.4, size=(cnt, cnt)).astype(np.float32))
            np.fill_diagonal(ub, rng.uniform(0.5, 2.0, size=cnt).astype(np.float32))
            c_mat = np.sort(rng.normal(0.0, 0.3, size=(n_groups, k)).astype(np.float32), axis=1)
            mids = np.ascontiguousarray(0.5 * (c_mat[:, :-1] + c_mat[:, 1:]), dtype=np.float32)
            half_k = k >> 1
            m_root = np.ascontiguousarray(0.5 * (c_mat[:, half_k - 1 : half_k] + c_mat[:, half_k : half_k + 1]))
            qb_c = np.empty((cnt, rows), dtype=np.float32)
            eb_c = np.empty((cnt, rows), dtype=np.float32)
            ib_c = np.empty((cnt, rows), dtype=np.uint8)
            assert native_q4_even_pass_block_f32(
                wb_c, ub, n_groups, group_size, c_mat.ravel(), mids.ravel(), m_root.ravel(), k, 1e-6, qb_c, eb_c, ib_c
            )
            qb_ref = np.empty_like(qb_c)
            eb_ref = np.empty_like(eb_c)
            ib_ref = np.empty_like(ib_c)
            for kk in range(cnt):
                dk = max(float(ub[kk, kk]), 1e-6)
                for g in range(n_groups):
                    sl = slice(g * group_size, (g + 1) * group_size)
                    idx = _searchsorted_left_branchless_1d(mids[g], wb_ref[kk, sl])
                    ib_ref[kk, sl] = idx.astype(np.uint8)
                    qb_ref[kk, sl] = c_mat[g, idx]
                eb_ref[kk] = (wb_ref[kk] - qb_ref[kk]) * np.float32(1.0 / dk)
                if kk + 1 < cnt:
                    wb_ref[kk + 1 :] -= ub[kk, kk + 1 :][:, None] * eb_ref[kk][None, :]
            np.testing.assert_array_equal(ib_c, ib_ref)
            np.testing.assert_array_equal(qb_c, qb_ref)
            np.testing.assert_allclose(eb_c, eb_ref, rtol=1e-5, atol=1e-6)
            np.testing.assert_allclose(wb_c, wb_ref, rtol=1e-5, atol=1e-6)

    # 3. q4_refit_gram_f32 vs dense upper-triangular reference on non-power-of-two shape with rw != 1.
    r_rows, r_cols, k_eff = 73, 149, 13
    inv_2d = rng.integers(0, k_eff, size=(r_rows, r_cols), dtype=np.int32)
    rw = rng.uniform(0.2, 3.5, size=r_rows).astype(np.float32)
    r_triu = np.ascontiguousarray(np.triu(rng.normal(0.0, 0.2, size=(r_cols, r_cols)).astype(np.float32)))
    g_c = native_q4_refit_gram_f32(inv_2d, rw, r_triu, k_eff)
    assert g_c is not None
    m_dense = np.zeros((k_eff, r_rows * r_cols), dtype=np.float32)
    flat_idx = inv_2d.ravel().astype(np.int64) * (r_rows * r_cols) + np.arange(r_rows * r_cols, dtype=np.int64)
    m_dense.ravel()[flat_idx] = np.repeat(np.sqrt(rw), r_cols)
    s_ref = (m_dense.reshape(k_eff * r_rows, r_cols) @ r_triu).reshape(k_eff, r_rows * r_cols)
    g_ref = (s_ref @ s_ref.T).astype(np.float64)
    np.testing.assert_allclose(g_c, g_ref, rtol=1e-4, atol=1e-4)
