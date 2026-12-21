"""Cohere 2.0 mel frontend, subsampler forward, acoustic calibration augmentation, and JacobianLens sensitivity."""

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
from ane_weights.cohere.model import _conv2d_3x3_s2_pad1
from ane_weights.cohere.quant_pack import _checked_f16, _silu_np
from ane_weights.cohere.spec import CohereConfig, cohere_ane_residual_scale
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
