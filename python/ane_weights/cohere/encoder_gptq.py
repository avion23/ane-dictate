"""Cohere 2.0 encoder calibration, J-lens sensitivity, and sequential GPTQ-W4 solver."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from ane_weights.acoustics import (
    AcousticCondition,
    apply_condition,
    conditioned_live_window,
    multi_condition_copies,
    random_boundary_crop,
)
from ane_weights.cohere.model import _conv2d_3x3_s2_pad1, fold_depthwise_bn
from ane_weights.cohere.quant_pack import (
    GptqMomentMode,
    StreamingHessian,
    _checked_f16,
    _cohere_conv_dw_silu_gauged,
    _cohere_q8_sym_codes,
    _PackedQ4Weights,
    _sigmoid_np,
    _silu_np,
    _simulate_q8_per_channel,
    cohere_ane_rmsnorm,
    rope_cos_sin_tables,
)
from ane_weights.cohere.spec import (
    COHERE_ENCODER_MIL_LINEAR_SUFFIXES,
    COHERE_Q8_MAX_SAFE_FP8_SCALE,
    PW2_DOWN_GAUGE,
    SWIGLU_DOWN_GAUGE,
    CohereConfig,
    PrecisionTier,
    ane_rmsnorm_exponent_gauge,
    cohere_ane_residual_scale,
    qk_subnormal_lift_scale,
    resolve_encoder_op_fp8_scales,
    validate_encoder_op_precision_tiers,
)
from ane_weights.types import HOP


def cohere_mel_spectrogram(
    samples: np.ndarray,
    filterbank: np.ndarray,
    window: np.ndarray,
) -> np.ndarray:
    """Computes Cohere Bessel-standardized log-mel `[frames, mel_bins]` matching `cohere_cpu.cpp`."""
    s = np.asarray(samples, dtype=np.float32)
    if s.ndim != 1 or s.size < 320 or not np.all(np.isfinite(s)):
        raise ValueError(f"Expected finite 1D audio with >= 320 samples, got shape {s.shape}")
    fb = np.asarray(filterbank, dtype=np.float32)
    win = np.asarray(window, dtype=np.float32).reshape(-1)
    n_fft, hop, pad = 512, HOP, 256
    if win.size > n_fft:
        raise ValueError(f"Window length {win.size} exceeds n_fft={n_fft}")
    hann512 = np.zeros((n_fft,), dtype=np.float32)
    pad_left = (n_fft - win.size) // 2
    hann512[pad_left : pad_left + win.size] = win

    frames = s.size // hop
    total_padded = max(s.size + 2 * pad, (frames - 1) * hop + n_fft)
    padded = np.zeros((total_padded,), dtype=np.float32)
    padded[pad] = s[0]
    padded[pad + 1 : pad + s.size] = s[1:] - np.float32(0.97) * s[:-1]

    idx = np.arange(frames, dtype=np.int64)[:, None] * hop + np.arange(n_fft, dtype=np.int64)[None, :]
    framed = padded[idx] * hann512[None, :]
    spec = np.fft.rfft(framed, n=n_fft, axis=-1)
    power = (spec.real**2 + spec.imag**2).astype(np.float32)
    logmel = np.log(power @ fb.T + np.float32(2.0**-24))

    lm64 = logmel.astype(np.float64)
    mean = np.mean(lm64, axis=0, keepdims=True)
    sq = np.sum((lm64 - mean) ** 2, axis=0, keepdims=True)
    inv_std = 1.0 / (np.sqrt(sq / float(max(1, frames - 1))) + 1e-5)
    norm_mel = ((lm64 - mean) * inv_std).astype(np.float32)
    if not np.all(np.isfinite(norm_mel)):
        raise ValueError("cohere_mel_spectrogram produced non-finite values")
    return norm_mel


def cohere_subsampling_forward(
    mel: np.ndarray,
    weights: Mapping[str, np.ndarray],
    cfg: CohereConfig,
) -> np.ndarray:
    """Runs Cohere's 8x Conv2D subsampler into `[T_out, enc_hidden]` in deployed `res_scale` gauge."""
    p = "encoder.pre_encode."
    x = np.asarray(mel, dtype=np.float32)[None, :, :]  # [1, T_mel, mel_bins]
    x = _silu_np(_conv2d_3x3_s2_pad1(x, weights[p + "conv.0.weight"], weights[p + "conv.0.bias"], depthwise=False))
    x = _conv2d_3x3_s2_pad1(x, weights[p + "conv.2.weight"], weights[p + "conv.2.bias"], depthwise=True)
    c_sub, h2, w2 = x.shape
    pw1_w = _checked_f16(weights[p + "conv.3.weight"], "sub.pw1").reshape(c_sub, c_sub)
    pw1_b = np.asarray(weights[p + "conv.3.bias"], dtype=np.float64)
    x = _silu_np((pw1_w @ x.astype(np.float64).reshape(c_sub, h2 * w2) + pw1_b[:, None]).reshape(c_sub, h2, w2))
    x = _conv2d_3x3_s2_pad1(x, weights[p + "conv.5.weight"], weights[p + "conv.5.bias"], depthwise=True)
    _, h3, w3 = x.shape
    if h3 < 1:
        raise ValueError("Subsampling produced 0 encoder frames")
    pw2_w = _checked_f16(weights[p + "conv.6.weight"], "sub.pw2").reshape(c_sub, c_sub)
    pw2_b = np.asarray(weights[p + "conv.6.bias"], dtype=np.float64)
    x = _silu_np((pw2_w @ x.astype(np.float64).reshape(c_sub, h3 * w3) + pw2_b[:, None]).reshape(c_sub, h3, w3))
    feat = x.transpose(1, 0, 2).reshape(h3, c_sub * w3).astype(np.float64)
    res_scale = cohere_ane_residual_scale(cfg)
    out_w = _checked_f16(weights[p + "out.weight"] * res_scale, "sub.out")
    out_b = np.asarray(weights[p + "out.bias"], dtype=np.float64) * res_scale
    out = (feat @ out_w.T + out_b[None, :]).astype(np.float32)
    if not np.all(np.isfinite(out)):
        raise ValueError("cohere_subsampling_forward produced non-finite output")
    return out


def augment_gptq_calibration_clips(
    clips: Sequence[np.ndarray],
    *,
    seed: int = 20261215,
    broadband_snrs_db: tuple[float, ...] = (0.0, -5.0, 5.0),
) -> list[np.ndarray]:
    """Expands clean calibration WAVs with deterministic room, cafe, boundary-crop, and broadband low-SNR copies.

    Preserves 100% of clean input clips first so clean multilingual formant subspaces retain full weight, then appends:
      1. Room/cafe/reverb/quiet-bandlimited/boundary-crop copies via `acoustics.multi_condition_copies` (or non-babble
         room conditions when `len(clips) == 1`).
      2. Broadband Gaussian white-noise copies across `broadband_snrs_db` (with every third copy cropped and wrapped
         in `conditioned_live_window`) so `StreamingHessian` stays well-conditioned across severe `0 / -5 dB` high-freq
         noise and live cosine-tapered frontiers rather than amplifying unexcited directions via `H^{-1}`.
    """
    if not clips:
        raise ValueError("augment_gptq_calibration_clips requires at least one audio clip")
    if not broadband_snrs_db or any(not math.isfinite(s) for s in broadband_snrs_db):
        raise ValueError(f"broadband_snrs_db must be non-empty finite SNR values, got {broadband_snrs_db}")

    peak_ceiling = 0.98
    base: list[np.ndarray] = []
    for idx, raw in enumerate(clips):
        arr = np.ascontiguousarray(raw, dtype=np.float32)
        if arr.ndim != 1 or arr.size < 2 * HOP:
            raise ValueError(f"Calibration clip {idx} needs 1D audio with >= {2 * HOP} samples, got {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Calibration clip {idx} contains non-finite samples")
        base.append(arr)

    rng = np.random.default_rng(seed)
    out: list[np.ndarray] = list(base)
    if len(base) >= 2:
        out.extend(multi_condition_copies(rng, base, stride=2))
    else:
        for cond in (
            AcousticCondition.SHOEBOX_REVERB,
            AcousticCondition.QUIET_BANDLIMITED,
            AcousticCondition.BOUNDARY_CROP,
        ):
            out.append(apply_condition(rng, base[0], cond))

    for k, idx in enumerate(range(0, len(base), 3)):
        clip = base[idx]
        sig_rms = float(np.sqrt(np.mean(np.square(clip, dtype=np.float64))))
        if sig_rms <= 1e-6:
            continue
        snr_db = float(broadband_snrs_db[k % len(broadband_snrs_db)])
        noise = rng.standard_normal(clip.size)
        noise_unit_rms = float(np.sqrt(np.mean(np.square(noise)) + 1e-30))
        noise_scale = (sig_rms * (10.0 ** (-snr_db / 20.0))) / noise_unit_rms
        mix64 = clip.astype(np.float64) + noise * noise_scale
        peak = float(np.max(np.abs(mix64)))
        if peak > peak_ceiling:
            mix64 *= peak_ceiling / peak
        noisy = mix64.astype(np.float32)
        if (k % 3) == 2:
            cropped = random_boundary_crop(rng, noisy)
            if cropped.size >= 2 * HOP:
                noisy = conditioned_live_window(cropped, offset_nonzero=bool(k % 2))
        out.append(np.ascontiguousarray(noisy, dtype=np.float32))

    return out


def augment_gptq_calibration_clips_weighted(
    clips: Sequence[np.ndarray],
    *,
    seed: int = 20261215,
    broadband_snrs_db: tuple[float, ...] = (0.0, -5.0, 5.0),
    clean_weight: float = 1.0,
    augmented_weight: float = 0.20,
) -> tuple[list[np.ndarray], list[float]]:
    """Returns multi-condition augmented calibration clips paired with prior weights (1.0 clean, 0.20 noisy)."""
    if not (math.isfinite(clean_weight) and clean_weight > 0.0):
        raise ValueError(f"clean_weight must be finite and > 0, got {clean_weight}")
    if not (math.isfinite(augmented_weight) and augmented_weight > 0.0):
        raise ValueError(f"augmented_weight must be finite and > 0, got {augmented_weight}")
    aug = augment_gptq_calibration_clips(clips, seed=seed, broadband_snrs_db=broadband_snrs_db)
    n_clean = len(clips)
    n_aug = len(aug) - n_clean
    weights = [float(clean_weight)] * n_clean + [float(augmented_weight)] * n_aug
    return aug, weights


def extract_cohere_calibration_chunks(
    weights: Mapping[str, np.ndarray],
    cfg: CohereConfig,
    clips: Sequence[np.ndarray],
    *,
    max_frames_per_clip: int = 112,
    clip_weights: Sequence[float] | None = None,
) -> tuple[list[np.ndarray], list[float]]:
    """Converts 16 kHz mono WAV calibration clips into chunked subsampler states and aligned chunk prior weights."""
    if not clips:
        raise ValueError("Calibration requires at least one audio clip")
    if max_frames_per_clip < 1:
        raise ValueError(f"max_frames_per_clip must be >= 1, got {max_frames_per_clip}")
    if clip_weights is not None and len(clip_weights) != len(clips):
        raise ValueError(f"clip_weights length {len(clip_weights)} != clips length {len(clips)}")
    fb = np.asarray(weights["preprocessor.featurizer.fb"], dtype=np.float32).reshape(cfg.mel_bins, -1)
    win = np.asarray(weights["preprocessor.featurizer.window"], dtype=np.float32).reshape(-1)
    hidden_states: list[np.ndarray] = []
    chunk_weights: list[float] = []
    limit = max_frames_per_clip * HOP * cfg.subsampling_factor
    for c_idx, clip in enumerate(clips):
        if clip.size < 2 * HOP:
            raise ValueError("Calibration clip needs at least two mel frames")
        cw = 1.0 if clip_weights is None else float(clip_weights[c_idx])
        if not (math.isfinite(cw) and cw > 0.0):
            raise ValueError(f"clip_weights[{c_idx}] must be finite and > 0, got {cw}")
        for start in range(0, clip.size, limit):
            piece = clip[start : start + limit]
            if piece.size < 2 * HOP:
                piece = clip[-2 * HOP :]
            mel = cohere_mel_spectrogram(piece, fb, win)
            h0 = cohere_subsampling_forward(mel, weights, cfg)
            hidden_states.append(_checked_f16(h0, "encoder input").astype(np.float32))
            chunk_weights.append(cw)
    return hidden_states, chunk_weights


def extract_cohere_calibration_hidden_states(
    weights: Mapping[str, np.ndarray],
    cfg: CohereConfig,
    clips: Sequence[np.ndarray],
    *,
    max_frames_per_clip: int = 112,
) -> list[np.ndarray]:
    """Converts 16 kHz mono WAV calibration clips into chunked [T <= max_frames, enc_hidden] subsampler states."""
    states, _ = extract_cohere_calibration_chunks(weights, cfg, clips, max_frames_per_clip=max_frames_per_clip)
    return states


def fit_cohere_encoder_jlens_sensitivity(
    model_dir: Path,
    clean_clips: Sequence[np.ndarray],
    *,
    delta_weights: Mapping[str, np.ndarray] | None = None,
    max_clips: int = 4,
    max_seconds: float = 4.0,
    n_probes: int = 16,
    seed: int = 20261215,
) -> tuple[np.ndarray, dict[str, object]]:
    """Fits O(n_probes) Rademacher JacobianLens sketch and pulls logit probes to encoder channels."""
    from ane_weights.cohere.adapter import CohereAsrAdapter
    from ane_weights.cohere.reference import CohereReferenceModel, WeightOverlay, rmsnorm_vjp
    from ane_weights.interp.jacobian import estimate_jacobian_sketch

    if not clean_clips:
        raise ValueError("fit_cohere_encoder_jlens_sensitivity requires at least one clean clip")
    ref_model = CohereReferenceModel.from_dir(model_dir, compute_dtype=np.float32)
    adapter = CohereAsrAdapter(ref_model)
    overlay = (
        WeightOverlay(delta_weights={k: np.asarray(v, dtype=np.float32) for k, v in delta_weights.items()})
        if delta_weights
        else None
    )

    n_pick = min(max(1, int(max_clips)), len(clean_clips))
    pick_indices = np.linspace(0, len(clean_clips) - 1, n_pick, dtype=np.int64).tolist()
    max_samples = max(4 * HOP * ref_model.cfg.subsampling_factor, int(round(max_seconds * 16000.0)))

    utterances: list[tuple[np.ndarray, list[int], int]] = []
    traces_and_enc: list[tuple[object, np.ndarray, np.ndarray]] = []
    prompt_ids = adapter.build_prompt_ids(None)
    prompt_len = len(prompt_ids)

    for idx in pick_indices:
        pcm = np.asarray(clean_clips[idx][:max_samples], dtype=np.float32)
        if pcm.size < 2 * HOP:
            continue
        enc_tr = ref_model.encode(pcm, overlay=overlay, compute_aux=False)
        gen_ids, _, dec_tr = adapter.decode_greedy(
            enc_tr.enc_bridged,
            None,
            max_new_tokens=16,
            overlay=overlay,
        )
        full_ids = prompt_ids + list(gen_ids)
        utterances.append((enc_tr.enc_bridged, full_ids, prompt_len))
        if enc_tr.enc_pre_norm is None:
            raise RuntimeError("CohereReferenceModel.encode did not populate enc_pre_norm")
        traces_and_enc.append((dec_tr, enc_tr.enc_bridged, enc_tr.enc_out, enc_tr.enc_pre_norm))

    if not utterances:
        raise ValueError("No valid calibration clips available for JacobianLens sketch")

    sketch = estimate_jacobian_sketch(
        adapter,
        utterances,
        n_probes=n_probes,
        seed=seed,
        overlay=overlay,
        accumulate_fp64=True,
    )
    layers_rep = sketch["layers"]

    rng = np.random.default_rng(seed + 1)
    d_dec = ref_model.cfg.dec_hidden
    d_enc = ref_model.cfg.enc_hidden
    omega = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=(n_probes, d_dec))
    w_final_norm = np.asarray(ref_model.final_norm_weight(overlay=overlay), dtype=np.float64)
    w_bridge = np.asarray(
        ref_model.get_weight("transf_decoder._decoder.encoder_bridge.weight", overlay=overlay),
        dtype=np.float64,
    )
    w_enc_norm = np.asarray(ref_model.get_weight("encoder.final_norm.weight", overlay=overlay), dtype=np.float64)
    eps = float(ref_model.cfg.rms_norm_eps)

    chan_sq_acc = np.zeros(d_enc, dtype=np.float64)
    total_enc_frames = 0
    for dec_tr, enc_bridged, enc_out, enc_pre_norm in traces_and_enc:
        h_final = np.asarray(dec_tr.hidden_states[-1], dtype=np.float64)
        t_dec = h_final.shape[0]
        lo = prompt_len if t_dec > prompt_len else max(0, t_dec - 1)
        hi = max(lo + 1, t_dec - 1 if t_dec > lo + 1 else t_dec)
        cot_norm = np.zeros((n_probes, t_dec, d_dec), dtype=np.float64)
        cot_norm[:, lo:hi, :] = omega[:, None, :]
        cot_h = rmsnorm_vjp(h_final, w_final_norm, cot_norm, eps)
        _, grad_enc_bridged = adapter.decoder_vjp(
            dec_tr,
            enc_bridged,
            cot_h,
            overlay=overlay,
            compute_enc_grad=True,
            accumulate_fp64=True,
        )
        grad_enc_out = np.asarray(grad_enc_bridged, dtype=np.float64) @ w_bridge
        grad_h_enc = rmsnorm_vjp(np.asarray(enc_pre_norm, dtype=np.float64), w_enc_norm, grad_enc_out, eps)
        chan_sq_acc += np.sum(grad_h_enc * grad_h_enc, axis=(0, 1)) / float(n_probes)
        total_enc_frames += int(enc_out.shape[0])

    root_fisher = np.sqrt(np.maximum(chan_sq_acc / float(max(1, total_enc_frames)), 1e-30))
    mean_rf = float(np.mean(root_fisher))
    s_jlens = (
        np.clip(root_fisher / mean_rf, 0.5, 2.5)
        if (math.isfinite(mean_rf) and mean_rf > 0.0)
        else np.ones(d_enc, dtype=np.float64)
    )
    s_jlens = s_jlens / max(float(np.mean(s_jlens)), 1e-12)

    l0 = layers_rep[0]
    l_mid = layers_rep[len(layers_rep) // 2]
    summary = {
        "n_utterances": int(sketch["n_utterances"]),
        "n_positions": int(sketch["n_positions"]),
        "n_probes": int(n_probes),
        "enc_frames_probed": int(total_enc_frames),
        "dec_l0_effective_rank": round(float(l0["effective_rank_proxy"]), 2),
        "dec_l0_top_sv": round(float(l0["top_singular_value_lb"]), 4),
        "dec_l0_identity_cosine": round(float(l0["identity_cosine"]), 4),
        "dec_mid_effective_rank": round(float(l_mid["effective_rank_proxy"]), 2),
        "enc_channel_weight_min": round(float(np.min(s_jlens)), 4),
        "enc_channel_weight_max": round(float(np.max(s_jlens)), 4),
    }
    return s_jlens.astype(np.float64), summary


def _normalize_bounded_row_weights(
    raw_w: np.ndarray,
    *,
    lo: float = 0.35,
    hi: float = 3.0,
) -> np.ndarray:
    arr = np.asarray(raw_w, dtype=np.float64).reshape(-1)
    arr = np.where(np.isfinite(arr) & (arr > 0.0), arr, 0.0)
    med = float(np.median(arr[arr > 0.0])) if np.any(arr > 0.0) else 1.0
    if not math.isfinite(med) or med <= 0.0:
        return np.ones_like(arr, dtype=np.float64)
    clipped = np.clip(arr / med, lo, hi)
    return clipped / max(float(np.mean(clipped)), 1e-12)


def _inv_residual_frame_weights(hc: np.ndarray, clip_weight: float) -> np.ndarray:
    ms = np.mean(np.asarray(hc, dtype=np.float64) ** 2, axis=-1)
    med = max(float(np.median(ms)), 1e-12)
    inv_rms = np.clip(np.sqrt(med / np.maximum(ms, 0.0625 * med)), 0.25, 4.0)
    return float(clip_weight) * inv_rms


def _apply_gptaq_teacher_shift(
    w_base: np.ndarray,
    cross_rx_mean: np.ndarray,
    hess_acc: StreamingHessian,
    *,
    alpha: float,
    max_rel_row_norm: float = 0.08,
    cov_raw: np.ndarray | None = None,
    mu: np.ndarray | None = None,
    n_eff: float | None = None,
    cov_is_psd: bool = False,
) -> np.ndarray:
    """Closed-form Wiener-regularized GPTAQ weight target W* = W + alpha * E[r x^T] (S_oas + ridge I)^{-1}."""
    from scipy.linalg import cho_factor, cho_solve

    from ane_weights.gptq import oas_uncentered_moment
    from ane_weights.policy import FP16_MAX

    if alpha <= 0.0:
        return w_base
    cov_use = hess_acc.covariance() if cov_raw is None else cov_raw
    mu_use = hess_acc.mean() if mu is None else mu
    neff_use = hess_acc.kish_n_eff() if n_eff is None else n_eff
    s_reg = oas_uncentered_moment(
        cov_use,
        mu_use,
        neff_use,
        covariance=cov_use,
        assume_psd=cov_is_psd,
        iso_mix=1.0,
        min_shrink=0.08,
        max_shrink=0.25,
        base_ridge=0.05,
    )
    tr_mean = max(float(np.trace(s_reg)) / float(s_reg.shape[0]), 1e-12)
    s_reg[np.diag_indices(s_reg.shape[0])] += 0.10 * tr_mean
    c_fac = cho_factor(s_reg, lower=True, check_finite=False)
    delta_t = cho_solve(c_fac, cross_rx_mean.T, check_finite=False)
    del c_fac, s_reg
    delta_w = float(alpha) * delta_t.T

    w64 = np.asarray(w_base, dtype=np.float64)
    row_nrm = np.maximum(np.linalg.norm(w64, axis=1, keepdims=True), 1e-12)
    d_nrm = np.maximum(np.linalg.norm(delta_w, axis=1, keepdims=True), 1e-30)
    cap = float(max_rel_row_norm) * row_nrm
    scale = np.minimum(1.0, cap / d_nrm)
    w_star = np.clip(w64 + delta_w * scale, -0.98 * FP16_MAX, 0.98 * FP16_MAX)
    return w_star.astype(np.float32)


def select_moment(
    cov: np.ndarray,
    mean: np.ndarray,
    *,
    mode: GptqMomentMode,
    has_bias: bool,
    oas_shrink: bool,
    covariance_is_psd: bool = False,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, bool, bool]:
    """Selects GPTQ activation second moment without mutating a borrowed covariance matrix.

    Returns `(moment, mean_for_oas, cov_for_oas, cov_is_psd, use_oas)`.
    """
    from ane_weights.gptq import _project_psd_symmetric, centered_covariance

    use_oas = bool(oas_shrink) and not (mode is GptqMomentMode.CENTERED and has_bias)
    cov_out = cov
    cov_is_psd = bool(covariance_is_psd)
    if use_oas and not cov_is_psd:
        cov_out = _project_psd_symmetric(cov, copy=True)
        cov_is_psd = True
    if mode is GptqMomentMode.CENTERED and has_bias:
        moment = centered_covariance(cov_out, np.zeros_like(mean))
        return moment, None, None, cov_is_psd, use_oas
    sm = cov_out + np.outer(mean, mean)
    moment = 0.5 * (sm + sm.T)
    return moment, mean, cov_out, cov_is_psd, use_oas


def run_sequential_cohere_gptq_w4(
    weights: Mapping[str, np.ndarray],
    cfg: CohereConfig,
    *,
    initial_hidden_states: Sequence[np.ndarray],
    q4_plan: Mapping[str, tuple[PrecisionTier, str]],
    fp8_scales: Mapping[str, float] | None = None,
    damp_rel: float = 1e-2,
    block_cols: int = 64,
    group_rows: int = 32,
    n_centroids: int = 16,
    actorder: bool = True,
    moment_mode: GptqMomentMode = GptqMomentMode.UNCENTERED,
    bias_correction: bool = False,
    compute_rtn_baseline: bool = True,
    use_peak_guard: bool | None = None,
    clip_weights: Sequence[float] | None = None,
    oas_shrink: bool = True,
    jlens_weighting: bool = True,
    residual_channel_weights: np.ndarray | None = None,
    balanced_lut: bool = False,
    split_qkv_fisher: bool = True,
    wk_obc: bool = False,
    wk_use_col_weights: bool = False,
    gptaq_alpha: float = 0.15,
    layer_start: int = 0,
    layer_end: int | None = None,
    initial_teacher_states: Sequence[np.ndarray] | None = None,
    progress: bool = False,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, object]]:
    """Streaming per-layer J-Lens + Split Softmax-Fisher (H_Q,H_K,H_V) + Full-Hessian 16x16 LUT + GPTAQ W4 solver."""
    from ane_weights.cohere.healing import solve_moment_gptq_w4
    from ane_weights.gptq import _project_psd_symmetric, gptq_bias_correction

    mode = GptqMomentMode(moment_mode)
    if mode is GptqMomentMode.CENTERED and not bias_correction:
        raise ValueError("moment_mode='centered' requires bias_correction=True to restore the removed mean direction")

    if not initial_hidden_states:
        raise ValueError("run_sequential_cohere_gptq_w4 requires non-empty initial_hidden_states")
    if clip_weights is not None and len(clip_weights) != len(initial_hidden_states):
        raise ValueError(
            f"clip_weights length {len(clip_weights)} != initial_hidden_states length {len(initial_hidden_states)}"
        )
    if not (math.isfinite(damp_rel) and damp_rel >= 0.0):
        raise ValueError(f"damp_rel must be finite and >= 0, got {damp_rel}")
    if not (math.isfinite(gptaq_alpha) and 0.0 <= gptaq_alpha <= 1.0):
        raise ValueError(f"gptaq_alpha must be in [0, 1], got {gptaq_alpha}")
    if block_cols < 1 or group_rows < 1 or n_centroids < 1:
        raise ValueError(f"Invalid GPTQ block/group/centroid config: {block_cols}, {group_rows}, {n_centroids}")

    l_hi = cfg.enc_layers if layer_end is None else int(layer_end)
    l_lo = int(layer_start)
    if not (0 <= l_lo <= l_hi <= cfg.enc_layers):
        raise ValueError(f"Invalid layer range [{l_lo}, {l_hi}) for enc_layers={cfg.enc_layers}")

    if residual_channel_weights is not None:
        res_chan_w = np.asarray(residual_channel_weights, dtype=np.float64).reshape(-1)
        if res_chan_w.shape != (cfg.enc_hidden,) or not np.all(np.isfinite(res_chan_w)) or np.any(res_chan_w <= 0.0):
            raise ValueError(
                f"residual_channel_weights must be finite > 0 shape {(cfg.enc_hidden,)}, got {res_chan_w.shape}"
            )
        res_chan_w = _normalize_bounded_row_weights(res_chan_w, lo=0.5, hi=2.5)
    else:
        res_chan_w = np.ones(cfg.enc_hidden, dtype=np.float64)

    h_clips: list[np.ndarray] = []
    c_priors: list[float] = []
    total_frames = 0
    for idx, h in enumerate(initial_hidden_states):
        arr = np.asarray(h, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] != cfg.enc_hidden:
            raise ValueError(
                f"initial_hidden_states[{idx}] shape {arr.shape} incompatible with enc_hidden={cfg.enc_hidden}"
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"initial_hidden_states[{idx}] contains non-finite activations")
        pw = 1.0 if clip_weights is None else float(clip_weights[idx])
        if not (math.isfinite(pw) and pw > 0.0):
            raise ValueError(f"clip_weights[{idx}] must be finite and > 0, got {pw}")
        h_clips.append(_checked_f16(arr, "encoder input").astype(np.float32))
        c_priors.append(pw)
        total_frames += int(arr.shape[0])

    use_gptaq = gptaq_alpha > 0.0 and mode is GptqMomentMode.UNCENTERED and not bias_correction
    if use_gptaq:
        if initial_teacher_states is not None:
            if len(initial_teacher_states) != len(h_clips):
                raise ValueError("initial_teacher_states length mismatch")
            h_teacher = [
                _checked_f16(np.asarray(ht, dtype=np.float32), "teacher input").astype(np.float32)
                for ht in initial_teacher_states
            ]
        else:
            h_teacher = [hc.copy() for hc in h_clips]
    else:
        h_teacher = []

    op_tiers: dict[str, PrecisionTier] = {}
    for l_idx in range(l_lo, l_hi):
        for suffix in COHERE_ENCODER_MIL_LINEAR_SUFFIXES:
            op = f"l{l_idx}_{suffix}"
            op_tiers[op] = q4_plan[op][0] if op in q4_plan else PrecisionTier.W4_LUT
    if fp8_scales:
        resolved_fp8 = resolve_encoder_op_fp8_scales(
            cfg,
            fp8_scales,
            layer_start=l_lo,
            layer_end=l_hi,
            include_unprofiled=True,
        )
        validate_encoder_op_precision_tiers(op_tiers, resolved_fp8, precision="q4")

    res_scale, lifted_eps = ane_rmsnorm_exponent_gauge(cfg.rms_norm_eps, cohere_ane_residual_scale(cfg))
    eps_f16 = float(np.float16(max(lifted_eps, 9.536743e-7)))
    guarded = (cfg.enc_layers >= 48) if use_peak_guard is None else bool(use_peak_guard)
    inv_swiglu_gauge = np.float32(1.0 / SWIGLU_DOWN_GAUGE)
    inv_pw2_gauge = np.float32(1.0 / PW2_DOWN_GAUGE)
    ff_res_scale = float(cfg.ffn_residual_scale) * float(res_scale)
    ff_down_weight_scale = ff_res_scale * float(SWIGLU_DOWN_GAUGE)
    att_res_scale = float(res_scale)
    conv_res_scale = float(res_scale)
    pw2_weight_scale = conv_res_scale * float(PW2_DOWN_GAUGE)
    inv_sqrt_d = float(np.float16(1.0 / math.sqrt(cfg.enc_head_dim)))
    max_t = max(int(hc.shape[0]) for hc in h_clips)
    cos_full_f16, sin_full_f16 = rope_cos_sin_tables(max_t, cfg.enc_head_dim, cfg.rope_theta)
    cos_tab_f32 = cos_full_f16[0, 0].T[None, :, :].astype(np.float32)
    sin_tab_f32 = sin_full_f16[0, 0].T[None, :, :].astype(np.float32)
    half_d = cfg.enc_head_dim // 2

    def _ane_rope_f16(xh: np.ndarray, t_len: int) -> np.ndarray:
        xh_f16 = _checked_f16(xh, "qk_rmsnorm").astype(np.float32)
        c = cos_tab_f32[:, :t_len, :]
        s = sin_tab_f32[:, :t_len, :]
        x1 = xh_f16[:, :, :half_d]
        x2 = xh_f16[:, :, half_d:]
        r1 = _checked_f16(x1 * c - x2 * s, "rope_r1").astype(np.float32)
        r2 = _checked_f16(x2 * c + x1 * s, "rope_r2").astype(np.float32)
        return np.concatenate([r1, r2], axis=-1)

    override_linear_ops = _PackedQ4Weights()
    override_biases: dict[str, np.ndarray] = {}
    op_reports: dict[str, dict[str, float | int]] = {}
    pw2_fp8_scales: dict[str, float] = {}
    pw2_w4_rel_act_errors: dict[str, float] = {}
    pw2_profile_ops: dict[str, dict[str, float | str]] = {}

    def _solve_w4_matrix(
        op_label: str,
        w_f32: np.ndarray,
        hess_acc: StreamingHessian,
        *,
        has_bias: bool,
        row_weights: np.ndarray | None = None,
        precomputed_moments: tuple[np.ndarray, np.ndarray, float, bool] | None = None,
    ) -> tuple[np.ndarray, float, float, np.ndarray]:
        if precomputed_moments is not None:
            cov_raw, mu, n_eff, cov_is_psd = precomputed_moments
        else:
            n_eff = hess_acc.kish_n_eff()
            cov_raw = hess_acc.covariance()
            mu = hess_acc.mean()
            cov_is_psd = False
        moment, mu_for_oas, cov_for_oas, cov_is_psd, use_oas = select_moment(
            cov_raw,
            mu,
            mode=mode,
            has_bias=has_bias,
            oas_shrink=oas_shrink,
            covariance_is_psd=cov_is_psd,
        )

        eff_rw = row_weights if jlens_weighting else None
        w_q, mse_gptq, mse_rtn = solve_moment_gptq_w4(
            w_f32,
            moment,
            group_rows=group_rows,
            n_centroids=n_centroids,
            damp_rel=damp_rel,
            block_cols=block_cols,
            actorder=actorder,
            compute_rtn_baseline=compute_rtn_baseline,
            mean=mu_for_oas,
            covariance=cov_for_oas,
            covariance_is_psd=cov_is_psd,
            n_eff=n_eff,
            oas_shrink=use_oas,
            row_weights=eff_rw,
            balanced_lut=balanced_lut,
        )
        if not (np.all(np.isfinite(w_q)) and math.isfinite(mse_gptq)):
            raise ValueError(f"{op_label}: solve_moment_gptq_w4 produced non-finite output or MSE")
        if compute_rtn_baseline and not math.isfinite(mse_rtn):
            raise ValueError(f"{op_label}: solve_moment_gptq_w4 produced non-finite RTN MSE")
        return w_q, mse_gptq, mse_rtn, mu

    def _solve_op(
        op_name: str,
        w_mat: np.ndarray,
        b_mat: np.ndarray | None,
        hess_acc: StreamingHessian | None,
        *,
        row_weights: np.ndarray | None = None,
        target_w_override: np.ndarray | None = None,
        precomputed_moments: tuple[np.ndarray, np.ndarray, float, bool] | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        tier = op_tiers[op_name]
        w_f32 = np.asarray(w_mat, dtype=np.float32).reshape(w_mat.shape[0], -1)
        if not np.all(np.isfinite(w_f32)):
            raise ValueError(f"{op_name}: weight matrix contains non-finite values")
        b_f32 = None if b_mat is None else np.asarray(b_mat, dtype=np.float32).reshape(-1)
        if b_f32 is not None and not np.all(np.isfinite(b_f32)):
            raise ValueError(f"{op_name}: bias vector contains non-finite values")

        if tier is PrecisionTier.FP16:
            b_prop = None if b_f32 is None else b_f32.astype(np.float16).astype(np.float32)
            return w_f32.astype(np.float16).astype(np.float32), b_prop
        if tier is PrecisionTier.Q8_CHANNEL:
            b_prop = None if b_f32 is None else b_f32.astype(np.float16).astype(np.float32)
            return _simulate_q8_per_channel(w_f32), b_prop

        if hess_acc is None:
            raise RuntimeError(f"{op_name}: missing StreamingHessian for W4_LUT op")
        w_solve = w_f32 if target_w_override is None else np.asarray(target_w_override, dtype=np.float32)
        w_q, mse_gptq, mse_rtn, mu = _solve_w4_matrix(
            op_name,
            w_solve,
            hess_acc,
            has_bias=(b_f32 is not None),
            row_weights=row_weights,
            precomputed_moments=precomputed_moments,
        )
        w_q_f16 = np.ascontiguousarray(_checked_f16(w_q, f"{op_name}.weight"))
        override_linear_ops.set_packed(op_name, w_q_f16, group_size=group_rows, n_centroids=n_centroids)
        w_q_f32 = w_q_f16.astype(np.float32)
        b_prop = (
            None if b_f32 is None else _checked_f16(b_f32, f"{op_name}.bias").astype(np.float32)
        )
        if b_f32 is not None and bias_correction:
            b_out = gptq_bias_correction(w_f32, w_q_f32, b_f32, mu, weight_scale=1.0)
            if not np.all(np.isfinite(b_out)):
                raise ValueError(f"{op_name}: bias correction produced non-finite values")
            b_out_f16 = _checked_f16(b_out, f"{op_name}: FP16-rounded bias overflowed to non-finite")
            override_biases[op_name] = np.ascontiguousarray(b_out, dtype=np.float32)
            b_prop = b_out_f16.astype(np.float32)
        op_rep: dict[str, float | int] = {
            "mse_gptq": float(mse_gptq),
            "tokens": int(hess_acc.n_tokens),
            "kish_n_eff": round(float(hess_acc.kish_n_eff()), 2),
        }
        if compute_rtn_baseline:
            op_rep["mse_rtn"] = float(mse_rtn)
            op_rep["mse_ratio"] = float(mse_gptq / max(mse_rtn, 1e-30))
        op_reports[op_name] = op_rep
        return w_q_f32, b_prop

    def _linear(x: np.ndarray, w: np.ndarray, b: np.ndarray | None) -> np.ndarray:
        y = x.astype(np.float32) @ w.astype(np.float32).T
        if b is not None:
            y = y + b.astype(np.float32)[None, :]
        return y

    def _attn_forward_ctx(
        na: np.ndarray,
        wqkv_mat: np.ndarray,
        q_norm_w: np.ndarray,
        k_norm_w: np.ndarray,
        tag: str,
    ) -> np.ndarray:
        t_len = na.shape[0]
        qkv = _checked_f16(_linear(na, wqkv_mat, None), f"{tag}_qkv").astype(np.float32)
        q = qkv[:, : cfg.enc_hidden].reshape(t_len, cfg.enc_heads, cfg.enc_head_dim).transpose(1, 0, 2)
        k = (
            qkv[:, cfg.enc_hidden : 2 * cfg.enc_hidden]
            .reshape(t_len, cfg.enc_heads, cfg.enc_head_dim)
            .transpose(1, 0, 2)
        )
        v = qkv[:, 2 * cfg.enc_hidden :].reshape(t_len, cfg.enc_heads, cfg.enc_head_dim).transpose(1, 0, 2)
        qh = _ane_rope_f16(cohere_ane_rmsnorm(q, q_norm_w, eps_f16=eps_f16, guarded=False), t_len)
        kh = _ane_rope_f16(cohere_ane_rmsnorm(k, k_norm_w, eps_f16=eps_f16, guarded=False), t_len)
        scores = (qh.astype(np.float64) * inv_sqrt_d) @ kh.astype(np.float64).transpose(0, 2, 1)
        scores -= np.max(scores, axis=-1, keepdims=True)
        exp_s = np.exp(scores)
        probs = exp_s / np.sum(exp_s, axis=-1, keepdims=True)
        return _checked_f16(
            (probs @ v.astype(np.float64)).transpose(1, 0, 2).reshape(t_len, cfg.enc_hidden), f"{tag}_ctx"
        ).astype(np.float32)

    clip_bounds: list[tuple[int, int]] = []
    _cur = 0
    for _hc in h_clips:
        _nxt = _cur + int(_hc.shape[0])
        clip_bounds.append((_cur, _nxt))
        _cur = _nxt

    def _slice_clips(mat_all: np.ndarray) -> list[np.ndarray]:
        return [mat_all[s:e] for s, e in clip_bounds]

    def _run_swiglu_subblock(l_idx: int, ff_tag: str, norm_key: str, ff_key: str) -> None:
        p = f"encoder.layers.{l_idx}."
        op_gu = f"l{l_idx}_{ff_tag}_gu"
        op_down = f"l{l_idx}_{ff_tag}_down"
        norm_w = weights[p + norm_key]

        gu_w = np.concatenate(
            [weights[p + f"{ff_key}.gate_proj.weight"], weights[p + f"{ff_key}.up_proj.weight"]], axis=0
        )
        gu_b = np.concatenate(
            [weights[p + f"{ff_key}.gate_proj.bias"], weights[p + f"{ff_key}.up_proj.bias"]], axis=0
        )
        down_w = weights[p + f"{ff_key}.down_proj.weight"] * ff_down_weight_scale
        down_b = weights[p + f"{ff_key}.down_proj.bias"] * ff_res_scale
        gu_w_f16 = _checked_f16(gu_w, f"{op_gu}.weight").astype(np.float32)
        gu_b_f16 = _checked_f16(gu_b, f"{op_gu}.bias").astype(np.float32)
        down_w_f16 = _checked_f16(down_w, f"{op_down}.weight").astype(np.float32)
        down_b_f16 = _checked_f16(down_b, f"{op_down}.bias").astype(np.float32)

        h_all = np.concatenate(h_clips, axis=0)
        n_in_all = cohere_ane_rmsnorm(h_all, norm_w, eps_f16=eps_f16, guarded=guarded)
        n_in_clips = _slice_clips(n_in_all)
        fw_clips = [
            _inv_residual_frame_weights(hc, cw) if jlens_weighting else np.full(hc.shape[0], cw, dtype=np.float64)
            for hc, cw in zip(h_clips, c_priors, strict=True)
        ]
        fw_all = np.concatenate(fw_clips, axis=0)

        hess_gu = StreamingHessian(cfg.enc_hidden) if op_tiers[op_gu] is PrecisionTier.W4_LUT else None
        rw_gu: np.ndarray | None = None
        if hess_gu is not None:
            down_col_e = np.sum((res_chan_w[:, None] ** 2) * (down_w.astype(np.float64) ** 2), axis=0)
            hess_gu.update_batch(n_in_clips, fw_clips)
            if jlens_weighting:
                w_tot = float(np.sum(fw_all))
                if w_tot > 0.0:
                    gu_pre = _linear(n_in_all, gu_w_f16, gu_b_f16).astype(np.float64)
                    g_pre = np.clip(gu_pre[:, : cfg.enc_ffn], -60.0, 60.0)
                    u_pre = gu_pre[:, cfg.enc_ffn :] * float(inv_swiglu_gauge)
                    sig_g = 1.0 / (1.0 + np.exp(-g_pre))
                    silu_g = g_pre * sig_g
                    dsilu_g = sig_g * (1.0 + g_pre * (1.0 - sig_g))
                    gate_j_acc = fw_all @ ((dsilu_g * u_pre) ** 2)
                    up_j_acc = fw_all @ ((silu_g * float(inv_swiglu_gauge)) ** 2)
                    del gu_pre, g_pre, u_pre, sig_g, silu_g, dsilu_g
                    rw_gate = _normalize_bounded_row_weights(np.sqrt((gate_j_acc / w_tot) * down_col_e))
                    rw_up = _normalize_bounded_row_weights(np.sqrt((up_j_acc / w_tot) * down_col_e))
                    rw_gu = np.concatenate([rw_gate, rw_up], axis=0)
        w_gu_q, b_gu_q = _solve_op(op_gu, gu_w, gu_b, hess_gu, row_weights=rw_gu)
        del hess_gu

        gu_all = _checked_f16(_linear(n_in_all, w_gu_q, b_gu_q), f"{op_gu}_out").astype(np.float32)
        ug_all = _checked_f16(gu_all[:, cfg.enc_ffn :] * inv_swiglu_gauge, f"{op_down}_ug").astype(np.float32)
        mid_all = _checked_f16(_silu_np(gu_all[:, : cfg.enc_ffn]) * ug_all, f"{op_down}_mid").astype(np.float32)
        del gu_all, ug_all
        mid_clips = _slice_clips(mid_all)

        hess_down = StreamingHessian(cfg.enc_ffn) if op_tiers[op_down] is PrecisionTier.W4_LUT else None
        cross_rx: np.ndarray | None = None
        cross_w_tot = 0.0
        if use_gptaq:
            ht_all = np.concatenate(h_teacher, axis=0)
            nt_in_all = cohere_ane_rmsnorm(ht_all, norm_w, eps_f16=eps_f16, guarded=guarded)
            gu_t_all = _checked_f16(_linear(nt_in_all, gu_w_f16, gu_b_f16), f"{op_gu}_t").astype(np.float32)
            ug_t_all = _checked_f16(gu_t_all[:, cfg.enc_ffn :] * inv_swiglu_gauge, f"{op_down}_ugt").astype(np.float32)
            mid_t_all = _checked_f16(_silu_np(gu_t_all[:, : cfg.enc_ffn]) * ug_t_all, f"{op_down}_midt").astype(
                np.float32
            )
            del nt_in_all, gu_t_all, ug_t_all
            dy_t_all = _linear(mid_t_all, down_w_f16, down_b_f16).astype(np.float64)
            del mid_t_all
            if hess_down is not None:
                dy_s0_all = _linear(mid_all, down_w, down_b_f16).astype(np.float64)
                res_err_all = (dy_t_all - dy_s0_all) + 0.20 * (ht_all.astype(np.float64) - h_all.astype(np.float64))
                cross_rx = (res_err_all * fw_all[:, None]).T @ mid_all.astype(np.float64)
                cross_w_tot = float(np.sum(fw_all))
                del dy_s0_all, res_err_all
            ht_next_all = _checked_f16(ht_all.astype(np.float64) + dy_t_all, f"{op_down}_tres").astype(np.float32)
            del ht_all, dy_t_all
            for idx, (s, e) in enumerate(clip_bounds):
                h_teacher[idx] = ht_next_all[s:e]

        down_moments: tuple[np.ndarray, np.ndarray, float, bool] | None = None
        if hess_down is not None:
            hess_down.update_batch(mid_clips, fw_clips)
        if hess_down is not None and cross_rx is not None and cross_w_tot > 0.0:
            cov_d = _project_psd_symmetric(hess_down.covariance(), copy=False)
            mu_d = hess_down.mean()
            neff_d = hess_down.kish_n_eff()
            down_moments = (cov_d, mu_d, neff_d, True)
            down_target = _apply_gptaq_teacher_shift(
                down_w,
                cross_rx / max(cross_w_tot, 1e-30),
                hess_down,
                alpha=gptaq_alpha,
                cov_raw=cov_d,
                mu=mu_d,
                n_eff=neff_d,
                cov_is_psd=True,
            )
        else:
            down_target = None
        w_down_q, b_down_q = _solve_op(
            op_down,
            down_w,
            down_b,
            hess_down,
            row_weights=res_chan_w,
            target_w_override=down_target,
            precomputed_moments=down_moments,
        )
        del hess_down, n_in_clips, down_moments

        h_next_all = _checked_f16(
            h_all.astype(np.float64) + _linear(mid_all, w_down_q, b_down_q).astype(np.float64),
            f"l{l_idx}_{ff_tag}_res",
        ).astype(np.float32)
        del h_all, mid_all, mid_clips
        for idx, (s, e) in enumerate(clip_bounds):
            h_clips[idx] = h_next_all[s:e]

    for l_idx in range(l_lo, l_hi):
        if progress:
            print(f"[cohere_coreml] GPTQ-W4 layer {l_idx:02d}/{l_hi - 1} ...", flush=True)
        p = f"encoder.layers.{l_idx}."

        # 1. Macaron SwiGLU FFN 1
        _run_swiglu_subblock(l_idx, "ff1", "norm_feed_forward1.weight", "feed_forward1")

        # 2. QK-RMSNorm + 1D RoPE Multi-Head Self-Attention (Split Softmax-Fisher H_Q, H_K, H_V)
        op_qkv = f"l{l_idx}_qkv"
        op_ao = f"l{l_idx}_att_out"
        norm_att_w = weights[p + "norm_self_att.weight"]
        w_q = weights[p + "self_attn.linear_q.weight"]
        w_k = weights[p + "self_attn.linear_k.weight"]
        w_v = weights[p + "self_attn.linear_v.weight"]
        qk_lift = qk_subnormal_lift_scale(w_q, w_k)
        wq_lifted = (w_q * qk_lift).astype(np.float32)
        wk_lifted = (w_k * qk_lift).astype(np.float32)
        wv_f32 = w_v.astype(np.float32)
        qkv_w = np.concatenate([wq_lifted, wk_lifted, wv_f32], axis=0)
        qkv_w_f16 = _checked_f16(qkv_w, f"{op_qkv}.weight").astype(np.float32)
        q_norm_w = weights[p + "self_attn.q_norm.weight"]
        k_norm_w = weights[p + "self_attn.k_norm.weight"]
        ao_w = weights[p + "self_attn.linear_out.weight"] * att_res_scale
        ao_b = weights[p + "self_attn.linear_out.bias"] * att_res_scale
        ao_w_f16 = _checked_f16(ao_w, f"{op_ao}.weight").astype(np.float32)
        ao_b_f16 = _checked_f16(ao_b, f"{op_ao}.bias").astype(np.float32)

        h_att_all = np.concatenate(h_clips, axis=0)
        na_all = cohere_ane_rmsnorm(h_att_all, norm_att_w, eps_f16=eps_f16, guarded=guarded)
        na_clips = _slice_clips(na_all)
        fw_att_clips = [
            _inv_residual_frame_weights(hc, cw) if jlens_weighting else np.full(hc.shape[0], cw, dtype=np.float64)
            for hc, cw in zip(h_clips, c_priors, strict=True)
        ]

        if (
            op_tiers[op_qkv] is PrecisionTier.W4_LUT
            and jlens_weighting
            and split_qkv_fisher
            and (cfg.enc_hidden % group_rows == 0)
        ):
            need_hess_k = bool(wk_obc or wk_use_col_weights or compute_rtn_baseline)
            wq_list: list[np.ndarray] = []
            wk_list: list[np.ndarray] = []
            wv_list: list[np.ndarray] = []
            hess_q = StreamingHessian(cfg.enc_hidden)
            hess_k = StreamingHessian(cfg.enc_hidden) if need_hess_k else None
            hess_v = StreamingHessian(cfg.enc_hidden)
            q_head_curv = np.zeros(cfg.enc_heads, dtype=np.float64)
            k_head_curv = np.zeros(cfg.enc_heads, dtype=np.float64)
            w_q_tot = 0.0
            w_k_tot = 0.0
            wq64 = wq_lifted.astype(np.float64)
            wk64 = wk_lifted.astype(np.float64)
            for na, hc, cw in zip(na_clips, h_clips, c_priors, strict=True):
                t_len = na.shape[0]
                na64 = na.astype(np.float64)
                psi = _inv_residual_frame_weights(hc, 1.0)
                q_pre = (na64 @ wq64.T).reshape(t_len, cfg.enc_heads, cfg.enc_head_dim)
                k_pre = (na64 @ wk64.T).reshape(t_len, cfg.enc_heads, cfg.enc_head_dim)
                ms_q = np.mean(q_pre * q_pre, axis=-1) + eps_f16  # [T, H]

                qh = _ane_rope_f16(
                    cohere_ane_rmsnorm(q_pre.transpose(1, 0, 2), q_norm_w, eps_f16=eps_f16, guarded=False), t_len
                ).astype(np.float64)
                kh = _ane_rope_f16(
                    cohere_ane_rmsnorm(k_pre.transpose(1, 0, 2), k_norm_w, eps_f16=eps_f16, guarded=False), t_len
                ).astype(np.float64)
                scores = (qh * inv_sqrt_d) @ kh.transpose(0, 2, 1)
                scores -= np.max(scores, axis=-1, keepdims=True)
                exp_s = np.exp(scores)
                probs = exp_s / np.sum(exp_s, axis=-1, keepdims=True)  # [H, T, T]

                kn2 = np.mean(kh * kh, axis=-1)  # [H, T]
                k_bar = probs @ kh  # [H, T, hd]
                tau_q = np.maximum(1e-4, np.sum(probs * kn2[:, None, :], axis=-1) - np.mean(k_bar * k_bar, axis=-1))
                fq_th = psi[:, None] * (tau_q.T / ms_q)  # [T, H]
                fq_raw = np.mean(fq_th, axis=-1)
                fq_med = max(float(np.median(fq_raw)), 1e-12)
                wq_frames = float(cw) * np.clip(fq_raw / fq_med, 0.15, 6.0)
                wq_list.append(wq_frames)
                q_head_curv += np.sum(fq_th, axis=0) * float(cw)
                w_q_tot += float(t_len) * float(cw)

                if hess_k is not None:
                    ms_k = np.mean(k_pre * k_pre, axis=-1) + eps_f16  # [T, H]
                    qn2 = np.mean(qh * qh, axis=-1)  # [H, T]
                    p_var = probs * (1.0 - probs)  # [H, T, T]
                    q_sens = qn2 * psi[None, :]  # [H, T]
                    sk_hu = (q_sens[:, None, :] @ p_var)[:, 0, :]  # [H, T] BLAS GEMV instead of einsum
                    fk_uh = np.maximum(sk_hu.T, 1e-6) / ms_k  # [T, H]
                    fk_raw = np.mean(fk_uh, axis=-1)
                    fk_med = max(float(np.median(fk_raw)), 1e-12)
                    wk_frames = float(cw) * np.clip(fk_raw / fk_med, 1e-4, 8.0)
                    wk_list.append(wk_frames)
                    k_head_curv += np.sum(fk_uh, axis=0) * float(cw)
                    w_k_tot += float(t_len) * float(cw)

                p_sq = probs * probs
                fv_hu = np.sum(psi[None, :, None] * p_sq, axis=1)  # [H, T]
                fv_raw = np.maximum(np.mean(fv_hu, axis=0), 1e-5)
                fv_med = max(float(np.median(fv_raw)), 1e-12)
                wv_frames = float(cw) * np.clip(fv_raw / fv_med, 0.20, 8.0)
                wv_list.append(wv_frames)

            hess_q.update_batch(na_clips, wq_list)
            if hess_k is not None:
                hess_k.update_batch(na_clips, wk_list)
            hess_v.update_batch(na_clips, wv_list)

            qn_abs = np.abs(q_norm_w.astype(np.float64))
            kn_abs = np.abs(k_norm_w.astype(np.float64))
            rw_q = _normalize_bounded_row_weights(
                (np.sqrt(q_head_curv / max(w_q_tot, 1e-12))[:, None] * qn_abs[None, :]).reshape(cfg.enc_hidden)
            )
            rw_k = (
                _normalize_bounded_row_weights(
                    (np.sqrt(k_head_curv / max(w_k_tot, 1e-12))[:, None] * kn_abs[None, :]).reshape(cfg.enc_hidden)
                )
                if hess_k is not None
                else None
            )
            rw_v = _normalize_bounded_row_weights(
                np.sqrt(np.sum((res_chan_w[:, None] ** 2) * (ao_w.astype(np.float64) ** 2), axis=0))
            )

            wq_q, mse_gq, mse_rq, _ = _solve_w4_matrix(
                f"{op_qkv}.q", wq_lifted, hess_q, has_bias=False, row_weights=rw_q
            )
            if wk_obc:
                assert hess_k is not None
                wk_q, mse_gk, mse_rk, _ = _solve_w4_matrix(
                    f"{op_qkv}.k", wk_lifted, hess_k, has_bias=False, row_weights=rw_k
                )
            else:
                from ane_weights.gptq import _quantize_groups_to_sorted_lut, batched_greedy_d2_kmeans_1d_fp16

                sm_k: np.ndarray | None = None
                if hess_k is not None:
                    sm_k, _ = hess_k.moments()
                    sm_k = 0.5 * (sm_k + sm_k.T)
                wk64_mat = wk_lifted.astype(np.float64)
                n_grp_k = cfg.enc_hidden // group_rows
                if wk_use_col_weights:
                    assert sm_k is not None and rw_k is not None
                    dk_diag = np.maximum(np.diag(sm_k), 0.0)
                    dk_max = float(np.max(dk_diag)) if dk_diag.size else 0.0
                    cw_k = np.maximum(dk_diag / dk_max, 1e-12) if dk_max > 0.0 else np.ones(cfg.enc_hidden)
                    rw_k_2d = rw_k.reshape(n_grp_k, group_rows) if jlens_weighting else None
                else:
                    cw_k = np.ones(cfg.enc_hidden, dtype=np.float64)
                    rw_k_2d = None
                c_wk = batched_greedy_d2_kmeans_1d_fp16(
                    wk64_mat.reshape(n_grp_k, group_rows, cfg.enc_hidden),
                    cw_k,
                    row_weights=rw_k_2d,
                    n_centroids=n_centroids,
                )
                wk_q64 = _quantize_groups_to_sorted_lut(wk64_mat, c_wk, group_rows)
                wk_q = wk_q64.astype(np.float16).astype(np.float32)
                if sm_k is not None:
                    diff_gk = wk64_mat - wk_q.astype(np.float64)
                    mse_gk = float(max(0.0, np.sum((diff_gk @ sm_k) * diff_gk) / float(cfg.enc_hidden)))
                else:
                    mse_gk = float("nan")
                if compute_rtn_baseline:
                    assert sm_k is not None
                    c_rk = batched_greedy_d2_kmeans_1d_fp16(
                        wk64_mat.reshape(n_grp_k, group_rows, cfg.enc_hidden),
                        np.ones(cfg.enc_hidden, dtype=np.float64),
                        n_centroids=n_centroids,
                    )
                    diff_rk = wk64_mat - _quantize_groups_to_sorted_lut(wk64_mat, c_rk, group_rows)
                    mse_rk = float(max(0.0, np.sum((diff_rk @ sm_k) * diff_rk) / float(cfg.enc_hidden)))
                else:
                    mse_rk = float("nan")
            wv_q, mse_gv, mse_rv, _ = _solve_w4_matrix(
                f"{op_qkv}.v", wv_f32, hess_v, has_bias=False, row_weights=rw_v
            )
            w_qkv_raw = np.concatenate([wq_q, wk_q, wv_q], axis=0)
            w_qkv_f16 = np.ascontiguousarray(_checked_f16(w_qkv_raw, f"{op_qkv}.weight"))
            override_linear_ops.set_packed(op_qkv, w_qkv_f16, group_size=group_rows, n_centroids=n_centroids)
            w_qkv_q = w_qkv_f16.astype(np.float32)
            if hess_k is not None:
                mse_gptq_avg = float((mse_gq + mse_gk + mse_gv) / 3.0)
                min_kish = float(min(hess_q.kish_n_eff(), hess_k.kish_n_eff(), hess_v.kish_n_eff()))
            else:
                mse_gptq_avg = float((mse_gq + mse_gv) / 2.0)
                min_kish = float(min(hess_q.kish_n_eff(), hess_v.kish_n_eff()))
            op_rep_qkv: dict[str, float | int] = {
                "mse_gptq": mse_gptq_avg,
                "tokens": int(hess_q.n_tokens),
                "kish_n_eff": round(min_kish, 2),
            }
            if hess_k is None:
                op_rep_qkv["wk_hessian_skipped"] = True
            if compute_rtn_baseline:
                mse_rtn_avg = float((mse_rq + mse_rk + mse_rv) / 3.0)
                op_rep_qkv["mse_rtn"] = mse_rtn_avg
                op_rep_qkv["mse_ratio"] = float(mse_gptq_avg / max(mse_rtn_avg, 1e-30))
            op_reports[op_qkv] = op_rep_qkv
            del hess_q, hess_k, hess_v
        else:
            hess_qkv = StreamingHessian(cfg.enc_hidden) if op_tiers[op_qkv] is PrecisionTier.W4_LUT else None
            rw_qkv: np.ndarray | None = None
            if hess_qkv is not None:
                hess_qkv.update_batch(na_clips, fw_att_clips)
                if jlens_weighting:
                    fw_att_all_qkv = np.concatenate(fw_att_clips, axis=0)
                    w_tot_qkv = float(np.sum(fw_att_all_qkv))
                    if w_tot_qkv > 0.0:
                        na64_all = na_all.astype(np.float64)
                        qp = (na64_all @ wq_lifted.astype(np.float64).T).reshape(-1, cfg.enc_heads, cfg.enc_head_dim)
                        kp = (na64_all @ wk_lifted.astype(np.float64).T).reshape(-1, cfg.enc_heads, cfg.enc_head_dim)
                        inv_ms_q_acc = fw_att_all_qkv @ (1.0 / (np.mean(qp * qp, axis=-1) + eps_f16))
                        inv_ms_k_acc = fw_att_all_qkv @ (1.0 / (np.mean(kp * kp, axis=-1) + eps_f16))
                        del na64_all, qp, kp
                        qn_abs = np.abs(q_norm_w.astype(np.float64))
                        kn_abs = np.abs(k_norm_w.astype(np.float64))
                        rw_q = _normalize_bounded_row_weights(
                            (np.sqrt(inv_ms_q_acc / w_tot_qkv)[:, None] * qn_abs[None, :]).reshape(cfg.enc_hidden)
                        )
                        rw_k = _normalize_bounded_row_weights(
                            (np.sqrt(inv_ms_k_acc / w_tot_qkv)[:, None] * kn_abs[None, :]).reshape(cfg.enc_hidden)
                        )
                        rw_v = _normalize_bounded_row_weights(
                            np.sqrt(np.sum((res_chan_w[:, None] ** 2) * (ao_w.astype(np.float64) ** 2), axis=0))
                        )
                        rw_qkv = np.concatenate([rw_q, rw_k, rw_v], axis=0)
            w_qkv_q, _ = _solve_op(op_qkv, qkv_w, None, hess_qkv, row_weights=rw_qkv)
            del hess_qkv

        ctx_clips = [_attn_forward_ctx(na, w_qkv_q, q_norm_w, k_norm_w, f"l{l_idx}") for na in na_clips]
        ctx_all = np.concatenate(ctx_clips, axis=0)
        hess_ao = StreamingHessian(cfg.enc_hidden) if op_tiers[op_ao] is PrecisionTier.W4_LUT else None
        cross_ao: np.ndarray | None = None
        cross_ao_wtot = 0.0
        if use_gptaq:
            ht_att_all = np.concatenate(h_teacher, axis=0)
            na_t_all = cohere_ane_rmsnorm(ht_att_all, norm_att_w, eps_f16=eps_f16, guarded=guarded)
            ctx_t_all = np.concatenate(
                [
                    _attn_forward_ctx(na_t_all[s:e], qkv_w_f16, q_norm_w, k_norm_w, f"l{l_idx}_t")
                    for s, e in clip_bounds
                ],
                axis=0,
            )
            del na_t_all
            dy_t_att = _linear(ctx_t_all, ao_w_f16, ao_b_f16).astype(np.float64)
            del ctx_t_all
            if hess_ao is not None:
                fw_att_all = np.concatenate(fw_att_clips, axis=0)
                dy_s0_att = _linear(ctx_all, ao_w, ao_b_f16).astype(np.float64)
                res_err_att = (dy_t_att - dy_s0_att) + 0.20 * (
                    ht_att_all.astype(np.float64) - h_att_all.astype(np.float64)
                )
                cross_ao = (res_err_att * fw_att_all[:, None]).T @ ctx_all.astype(np.float64)
                cross_ao_wtot = float(np.sum(fw_att_all))
                del fw_att_all, dy_s0_att, res_err_att
            ht_att_next = _checked_f16(ht_att_all.astype(np.float64) + dy_t_att, f"l{l_idx}_att_tres").astype(
                np.float32
            )
            del ht_att_all, dy_t_att
            for idx, (s, e) in enumerate(clip_bounds):
                h_teacher[idx] = ht_att_next[s:e]

        ao_moments: tuple[np.ndarray, np.ndarray, float, bool] | None = None
        if hess_ao is not None:
            hess_ao.update_batch(ctx_clips, fw_att_clips)
        if hess_ao is not None and cross_ao is not None and cross_ao_wtot > 0.0:
            cov_ao = _project_psd_symmetric(hess_ao.covariance(), copy=False)
            mu_ao = hess_ao.mean()
            neff_ao = hess_ao.kish_n_eff()
            ao_moments = (cov_ao, mu_ao, neff_ao, True)
            ao_target = _apply_gptaq_teacher_shift(
                ao_w,
                cross_ao / max(cross_ao_wtot, 1e-30),
                hess_ao,
                alpha=gptaq_alpha,
                cov_raw=cov_ao,
                mu=mu_ao,
                n_eff=neff_ao,
                cov_is_psd=True,
            )
        else:
            ao_target = None
        w_ao_q, b_ao_q = _solve_op(
            op_ao,
            ao_w,
            ao_b,
            hess_ao,
            row_weights=res_chan_w,
            target_w_override=ao_target,
            precomputed_moments=ao_moments,
        )
        del hess_ao, na_clips, na_all, ao_moments
        h_after_att_all = _checked_f16(
            h_att_all.astype(np.float64) + _linear(ctx_all, w_ao_q, b_ao_q).astype(np.float64),
            f"l{l_idx}_att_res",
        ).astype(np.float32)
        del h_att_all, ctx_all, ctx_clips
        for idx, (s, e) in enumerate(clip_bounds):
            h_clips[idx] = h_after_att_all[s:e]

        # 3. Conformer GLU + BN-Folded Depthwise Conv
        op_pw1 = f"l{l_idx}_pw1"
        op_pw2 = f"l{l_idx}_pw2"
        norm_conv_w = weights[p + "norm_conv.weight"]
        pw1_w = weights[p + "conv.pointwise_conv1.weight"].reshape(2 * cfg.enc_hidden, cfg.enc_hidden)
        pw1_b = weights[p + "conv.pointwise_conv1.bias"]
        pw1_w_f16 = _checked_f16(pw1_w, f"{op_pw1}.weight").astype(np.float32)
        pw1_b_f16 = _checked_f16(pw1_b, f"{op_pw1}.bias").astype(np.float32)
        dw_w, dw_b = fold_depthwise_bn(
            weights[p + "conv.depthwise_conv.weight"],
            weights.get(p + "conv.depthwise_conv.bias"),
            weights[p + "conv.batch_norm.weight"],
            weights[p + "conv.batch_norm.bias"],
            weights[p + "conv.batch_norm.running_mean"],
            weights[p + "conv.batch_norm.running_var"],
        )
        dw_w_f16 = dw_w.astype(np.float16)
        dw_b_f16 = dw_b.astype(np.float16)
        if not (np.all(np.isfinite(dw_w_f16)) and np.all(np.isfinite(dw_b_f16))):
            raise ValueError(f"l{l_idx}_dw weight/bias overflowed FP16")
        dw_w64 = dw_w_f16.astype(np.float64)
        dw_b64 = dw_b_f16.astype(np.float64)
        pw2_w = weights[p + "conv.pointwise_conv2.weight"].reshape(cfg.enc_hidden, cfg.enc_hidden) * pw2_weight_scale
        pw2_b = weights[p + "conv.pointwise_conv2.bias"] * conv_res_scale
        pw2_w_f16 = _checked_f16(pw2_w, f"{op_pw2}.weight").astype(np.float32)
        pw2_b_f16 = _checked_f16(pw2_b, f"{op_pw2}.bias").astype(np.float32)

        h_conv_all = np.concatenate(h_clips, axis=0)
        nc_all = cohere_ane_rmsnorm(h_conv_all, norm_conv_w, eps_f16=eps_f16, guarded=guarded)
        nc_clips = _slice_clips(nc_all)
        fw_conv_clips = [
            _inv_residual_frame_weights(hc, cw) if jlens_weighting else np.full(hc.shape[0], cw, dtype=np.float64)
            for hc, cw in zip(h_clips, c_priors, strict=True)
        ]
        fw_conv_all = np.concatenate(fw_conv_clips, axis=0)

        hess_pw1 = StreamingHessian(cfg.enc_hidden) if op_tiers[op_pw1] is PrecisionTier.W4_LUT else None
        rw_pw1: np.ndarray | None = None
        if hess_pw1 is not None:
            dw_energy = np.sum(dw_w64[:, 0, :] ** 2, axis=-1)
            pw2_col_e = np.sum((res_chan_w[:, None] ** 2) * (pw2_w.astype(np.float64) ** 2), axis=0)
            chan_e = dw_energy * pw2_col_e
            hess_pw1.update_batch(nc_clips, fw_conv_clips)
            if jlens_weighting:
                w_tot_pw1 = float(np.sum(fw_conv_all))
                if w_tot_pw1 > 0.0:
                    pw1_pre = _linear(nc_all, pw1_w_f16, pw1_b_f16).astype(np.float64)
                    a_pre = pw1_pre[:, : cfg.enc_hidden]
                    sig_b = 1.0 / (1.0 + np.exp(-np.clip(pw1_pre[:, cfg.enc_hidden :], -60.0, 60.0)))
                    glu_a_acc = fw_conv_all @ (sig_b * sig_b)
                    glu_b_acc = fw_conv_all @ ((a_pre * sig_b * (1.0 - sig_b)) ** 2)
                    del pw1_pre, a_pre, sig_b
                    rw_a = _normalize_bounded_row_weights(np.sqrt((glu_a_acc / w_tot_pw1) * chan_e))
                    rw_b = _normalize_bounded_row_weights(np.sqrt((glu_b_acc / w_tot_pw1) * chan_e))
                    rw_pw1 = np.concatenate([rw_a, rw_b], axis=0)
        w_pw1_q, b_pw1_q = _solve_op(op_pw1, pw1_w, pw1_b, hess_pw1, row_weights=rw_pw1)
        del hess_pw1

        k_sz = cfg.conv_kernel
        pw1_out_all = _checked_f16(_linear(nc_all, w_pw1_q, b_pw1_q), f"l{l_idx}_pw1").astype(np.float32)
        glu_all = _checked_f16(
            pw1_out_all[:, : cfg.enc_hidden].astype(np.float64) * _sigmoid_np(pw1_out_all[:, cfg.enc_hidden :]),
            f"l{l_idx}_glu",
        ).astype(np.float64)
        del pw1_out_all, nc_all
        z_all = _cohere_conv_dw_silu_gauged(
            glu_all, clip_bounds, dw_w64, dw_b64, k_sz, inv_pw2_gauge, f"l{l_idx}"
        )
        del glu_all
        z_clips = _slice_clips(z_all)

        hess_pw2 = StreamingHessian(cfg.enc_hidden) if op_tiers[op_pw2] is PrecisionTier.W4_LUT else None
        cross_pw2: np.ndarray | None = None
        cross_pw2_wtot = 0.0
        if use_gptaq:
            ht_conv_all = np.concatenate(h_teacher, axis=0)
            nc_t_all = cohere_ane_rmsnorm(ht_conv_all, norm_conv_w, eps_f16=eps_f16, guarded=guarded)
            pw1_t_all = _checked_f16(_linear(nc_t_all, pw1_w_f16, pw1_b_f16), f"l{l_idx}_t_pw1").astype(np.float32)
            del nc_t_all
            glu_t_all = _checked_f16(
                pw1_t_all[:, : cfg.enc_hidden].astype(np.float64) * _sigmoid_np(pw1_t_all[:, cfg.enc_hidden :]),
                f"l{l_idx}_t_glu",
            ).astype(np.float64)
            del pw1_t_all
            z_t_all = _cohere_conv_dw_silu_gauged(
                glu_t_all, clip_bounds, dw_w64, dw_b64, k_sz, inv_pw2_gauge, f"l{l_idx}_t"
            )
            del glu_t_all
            dy_t_conv = _linear(z_t_all, pw2_w_f16, pw2_b_f16).astype(np.float64)
            del z_t_all
            if hess_pw2 is not None:
                dy_s0_conv = _linear(z_all, pw2_w, pw2_b_f16).astype(np.float64)
                res_err_conv = (dy_t_conv - dy_s0_conv) + 0.20 * (
                    ht_conv_all.astype(np.float64) - h_conv_all.astype(np.float64)
                )
                cross_pw2 = (res_err_conv * fw_conv_all[:, None]).T @ z_all.astype(np.float64)
                cross_pw2_wtot = float(np.sum(fw_conv_all))
                del dy_s0_conv, res_err_conv
            ht_conv_next = _checked_f16(ht_conv_all.astype(np.float64) + dy_t_conv, f"l{l_idx}_conv_tres").astype(
                np.float32
            )
            del ht_conv_all, dy_t_conv
            for idx, (s, e) in enumerate(clip_bounds):
                h_teacher[idx] = ht_conv_next[s:e]

        pw2_moments: tuple[np.ndarray, np.ndarray, float, bool] | None = None
        if hess_pw2 is not None:
            hess_pw2.update_batch(z_clips, fw_conv_clips)
        if hess_pw2 is not None and cross_pw2 is not None and cross_pw2_wtot > 0.0:
            cov_pw2 = _project_psd_symmetric(hess_pw2.covariance(), copy=False)
            mu_pw2 = hess_pw2.mean()
            neff_pw2 = hess_pw2.kish_n_eff()
            pw2_moments = (cov_pw2, mu_pw2, neff_pw2, True)
            pw2_target = _apply_gptaq_teacher_shift(
                pw2_w,
                cross_pw2 / max(cross_pw2_wtot, 1e-30),
                hess_pw2,
                alpha=gptaq_alpha,
                cov_raw=cov_pw2,
                mu=mu_pw2,
                n_eff=neff_pw2,
                cov_is_psd=True,
            )
        else:
            pw2_target = None
        gauged_pw2_fp8 = float(np.max(np.abs(z_all)))
        raw_pw2_fp8 = float(gauged_pw2_fp8 * float(PW2_DOWN_GAUGE))
        if op_tiers[op_pw2] is PrecisionTier.Q8_CHANNEL and gauged_pw2_fp8 >= COHERE_Q8_MAX_SAFE_FP8_SCALE:
            raise ValueError(
                f"ANE Q8 MAC law VIOLATED on calibrated {op_pw2}: gauged_fp8_scale={gauged_pw2_fp8:.2f} "
                f">= {COHERE_Q8_MAX_SAFE_FP8_SCALE:g}"
            )
        pw2_q_codes = _cohere_q8_sym_codes(pw2_w)
        max_pw2_q8_mac = float(np.max(np.abs(z_all @ pw2_q_codes.T)))
        del pw2_q_codes
        pw2_fp8_scales[f"{l_idx}.conv.pointwise_conv2"] = gauged_pw2_fp8

        w_pw2_q, b_pw2_q = _solve_op(
            op_pw2,
            pw2_w,
            pw2_b,
            hess_pw2,
            row_weights=res_chan_w,
            target_w_override=pw2_target,
            precomputed_moments=pw2_moments,
        )
        del hess_pw2, nc_clips, fw_conv_clips, fw_conv_all, pw2_moments
        dy_fp16_all = _linear(z_all, pw2_w_f16, pw2_b_f16).astype(np.float64)
        dy_q_all = _linear(z_all, w_pw2_q, b_pw2_q).astype(np.float64)
        diff_dy_all = dy_fp16_all - dy_q_all
        h_ref_all = h_conv_all.astype(np.float64) + dy_fp16_all
        pw2_rel_err = math.sqrt(
            float(np.sum(diff_dy_all * diff_dy_all)) / max(float(np.sum(h_ref_all * h_ref_all)), 1e-30)
        )
        del dy_fp16_all, diff_dy_all, h_ref_all
        h_conv_next = _checked_f16(h_conv_all.astype(np.float64) + dy_q_all, f"l{l_idx}_conv_res").astype(np.float32)
        del h_conv_all, dy_q_all, z_all, z_clips
        for idx, (s, e) in enumerate(clip_bounds):
            h_clips[idx] = h_conv_next[s:e]
        if op_tiers[op_pw2] is PrecisionTier.W4_LUT:
            pw2_w4_rel_act_errors[op_pw2] = pw2_rel_err
        pw2_profile_ops[op_pw2] = {
            "tier": op_tiers[op_pw2].value,
            "gauged_fp8_scale": round(gauged_pw2_fp8, 4),
            "raw_fp8_scale": round(raw_pw2_fp8, 4),
            "max_q8_int8_mac": round(max_pw2_q8_mac, 2),
            "rel_residual_err": round(pw2_rel_err, 6),
        }

        # 4. Macaron SwiGLU FFN 2
        _run_swiglu_subblock(l_idx, "ff2", "norm_feed_forward2.weight", "feed_forward2")

    mses_gptq = [float(v["mse_gptq"]) for v in op_reports.values()]
    mses_rtn = [float(v["mse_rtn"]) for v in op_reports.values() if "mse_rtn" in v]
    mean_mse_gptq = float(np.mean(mses_gptq)) if mses_gptq else 0.0
    mean_mse_rtn = float(np.mean(mses_rtn)) if mses_rtn else None
    summary: dict[str, object] = {
        "quantized_ops": len(override_linear_ops),
        "bias_corrected_ops": len(override_biases),
        "calib_chunks": len(h_clips),
        "calib_frames": total_frames,
        "damp_rel": float(damp_rel),
        "block_cols": int(block_cols),
        "group_rows": int(group_rows),
        "n_centroids": int(n_centroids),
        "actorder": bool(actorder),
        "moment_mode": mode.value,
        "bias_correction": bool(bias_correction),
        "oas_shrink": bool(oas_shrink),
        "jlens_weighting": bool(jlens_weighting),
        "gptaq_alpha": float(gptaq_alpha) if use_gptaq else 0.0,
        "balanced_lut": bool(balanced_lut),
        "used_peak_guard": guarded,
        "res_scale": float(res_scale),
        "swiglu_down_gauge": float(SWIGLU_DOWN_GAUGE),
        "pw2_down_gauge": float(PW2_DOWN_GAUGE),
        "eps_f16": float(eps_f16),
        "mean_mse_gptq": mean_mse_gptq,
        "mean_mse_rtn": mean_mse_rtn,
        "mse_ratio": float(mean_mse_gptq / max(mean_mse_rtn, 1e-30)) if mean_mse_rtn is not None else None,
        "pw2_fp8_scales": pw2_fp8_scales,
        "pw2_w4_rel_act_errors": pw2_w4_rel_act_errors,
        "pw2_profile": {
            "profiled_ops": len(pw2_profile_ops),
            "max_gauged_fp8_scale": round(max(pw2_fp8_scales.values(), default=0.0), 4),
            "max_raw_fp8_scale": round(max(pw2_fp8_scales.values(), default=0.0) * float(PW2_DOWN_GAUGE), 4),
            "max_w4_rel_residual_err": round(max(pw2_w4_rel_act_errors.values(), default=0.0), 6),
            "ops": pw2_profile_ops,
        },
        "ops": op_reports,
    }
    return override_linear_ops, override_biases, summary

