"""Pure weight-space transforms and fix pipeline for Parakeet checkpoints."""

from __future__ import annotations

import json
import math
import tempfile
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from ane_weights.audio import (
    build_acoustic_trigger_bank,
    build_stress_audio_clips,
    compute_mel,
    embed_in_cold_window,
    synthesize_say,
)
from ane_weights.fourier import analyze_and_regularize_fourier_symmetry
from ane_weights.gauges import (
    augmented_rows,
    balance_conv_bn_gauge,
    balance_mha_gauges,
    balance_pre_ln_columns,
    balance_residual_stream_gauge,
    balancing_scale,
    center_joint_softmax_nullspace,
    center_residual_nullspace,
    copy_weights,
    norm_imbalance_ratio,
    rel_l2_weight_delta,
    vector_norm_along,
)
from ane_weights.geometry import ane_q8_quantize_rows, ane_q8_row_rel_l2, quantize_row_sym_int8
from ane_weights.parakeet_ref import ParakeetMLX, relative_positions_mlx
from ane_weights.policy import (
    LN_MAX_EPS_OVER_MIN_VAR,
    LN_UNGUARDED_TARGET_SUM_X2,
    Q8_OUTLIER_REL_L2,
    Q8_ROW_ENERGY_FLOOR,
    LnGuard,
    ane_linear_mul_scale,
    ane_q8_blob_matrix,
    is_ane_forced_fp16_weight,
    is_fastconformer_linear_weight,
)
from ane_weights.safetensors_io import (
    find_filler_tokens,
    link_companion_files,
    load_safetensors_numpy,
    load_vocab,
    resolve_safetensors_path,
    save_safetensors_numpy,
    sha256_file,
)
from ane_weights.types import (
    BLANK_ID,
    FILLER_CANDIDATES,
    VOCAB,
    BalanceMode,
    MagMode,
    PatchManifest,
    TransformStepReport,
)

_CLIP_ALPHAS = np.linspace(0.70, 0.99, 59, dtype=np.float64)


def _joint_gauge_norms(
    enc_w: np.ndarray,
    enc_b: np.ndarray,
    pred_w: np.ndarray,
    pred_b: np.ndarray,
    out_w: np.ndarray,
    mode: BalanceMode,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-hidden-unit norms of the two sides of the ReLU gauge.

    The gauge divides the whole pre-activation of unit i, i.e. the augmented row
    [W_enc[i] | b_enc[i] | W_pred[i] | b_pred[i]], by alpha_i, so the input norm must include the biases:
    a norm over the weights alone lets a unit with tiny weights and an ordinary bias pick a tiny alpha and
    blow its bias (and its activation) up past FP16 range.
    """
    in_rows = augmented_rows(enc_w, enc_b, pred_w, pred_b)
    return vector_norm_along(in_rows, axis=1, mode=mode), vector_norm_along(out_w, axis=0, mode=mode)


def balance_joint_relu_gauge(
    weights: dict[str, np.ndarray],
    mode: BalanceMode = BalanceMode.INF,
) -> tuple[dict[str, np.ndarray], TransformStepReport]:
    """Functional-invariant positive diagonal gauge scaling across the ReLU joint (exact up to FP32 rounding)."""
    resolved_mode = BalanceMode(mode)
    out = copy_weights(weights)

    enc_w = out["joint.enc.weight"].astype(np.float64)
    enc_b = out["joint.enc.bias"].astype(np.float64)
    pred_w = out["joint.pred.weight"].astype(np.float64)
    pred_b = out["joint.pred.bias"].astype(np.float64)
    out_w = out["joint.joint_net.2.weight"].astype(np.float64)

    in_norm, out_norm = _joint_gauge_norms(enc_w, enc_b, pred_w, pred_b, out_w, resolved_mode)
    ratio_before = norm_imbalance_ratio(in_norm, out_norm)
    # alpha = sqrt(in / out) scales in_norm down and out_norm up to sqrt(in * out), which lies between
    # them: no scaled entry can leave the FP32 range the inputs were in, so no clamp on tiny norms is needed.
    alpha = balancing_scale(out_norm, in_norm)
    unbalanceable = int(np.sum(~(np.isfinite(in_norm) & np.isfinite(out_norm) & (in_norm > 0.0) & (out_norm > 0.0))))

    enc_w_new = (enc_w / alpha[:, None]).astype(np.float32)
    enc_b_new = (enc_b / alpha).astype(np.float32)
    pred_w_new = (pred_w / alpha[:, None]).astype(np.float32)
    pred_b_new = (pred_b / alpha).astype(np.float32)
    out_w_new = (out_w * alpha[None, :]).astype(np.float32)

    out["joint.enc.weight"] = enc_w_new
    out["joint.enc.bias"] = enc_b_new
    out["joint.pred.weight"] = pred_w_new
    out["joint.pred.bias"] = pred_b_new
    out["joint.joint_net.2.weight"] = out_w_new

    ratio_after = norm_imbalance_ratio(
        *_joint_gauge_norms(
            enc_w_new.astype(np.float64),
            enc_b_new.astype(np.float64),
            pred_w_new.astype(np.float64),
            pred_b_new.astype(np.float64),
            out_w_new.astype(np.float64),
            resolved_mode,
        )
    )
    changed = (
        "joint.enc.weight",
        "joint.enc.bias",
        "joint.pred.weight",
        "joint.pred.bias",
        "joint.joint_net.2.weight",
    )
    delta = rel_l2_weight_delta(weights, out, changed)
    report = TransformStepReport(
        name="balance_joint_relu_gauge",
        changed_tensors=changed,
        rel_l2_weight_delta=delta,
        metrics={
            "mode": resolved_mode.value,
            "alpha_min": float(np.min(alpha)),
            "alpha_median": float(np.median(alpha)),
            "alpha_max": float(np.max(alpha)),
            "unbalanceable_units": unbalanceable,
            "in_out_norm_ratio_before": ratio_before,
            "in_out_norm_ratio_after": ratio_after,
            "joint_pred_q8_rel_l2_before": float(quantize_row_sym_int8(weights["joint.pred.weight"])[3]),
            "joint_pred_q8_rel_l2_after": float(quantize_row_sym_int8(pred_w_new)[3]),
            "joint_out_q8_rel_l2_before": float(quantize_row_sym_int8(weights["joint.joint_net.2.weight"])[3]),
            "joint_out_q8_rel_l2_after": float(quantize_row_sym_int8(out_w_new)[3]),
        },
    )
    return out, report


def _optimize_single_row(
    row_f32: np.ndarray,
    naive_rel: float,
    max_clip_frac: float,
    target_rel_l2: float,
    mul_scale: float = 1.0,
) -> np.ndarray | None:
    """Searches clip thresholds alpha * peak, alpha in [0.70, 0.99], with the exact add_linear quantizer.

    A candidate must beat the unclipped row on both the dequantized error against the original weights and
    the row rel-L2 the loader will measure. Among candidates that reach `target_rel_l2` the one closest to the
    original weights wins (clipping harder than the target needs only adds distortion); if none reaches it,
    the lowest rel-L2 wins.
    """
    if max_clip_frac <= 0.0:
        return None
    row64 = row_f32.astype(np.float64)
    peak = float(np.max(np.abs(row64)))
    if not math.isfinite(peak) or peak <= 0.0:
        return None

    target64 = (row_f32 * np.float32(mul_scale)).astype(np.float64)
    naive_err_sq = float(ane_q8_quantize_rows(row_f32[None, :], mul_scale)[3][0])

    thresholds = _CLIP_ALPHAS[:, None] * peak
    abs_row = np.abs(row64)[None, :]
    clip_fracs = np.mean(abs_row > thresholds, axis=1)
    valid = (clip_fracs > 0.0) & (clip_fracs <= max_clip_frac)
    if not np.any(valid):
        return None

    c_valid = thresholds[valid]
    clipped_f32 = np.clip(row64[None, :], -c_valid, c_valid).astype(np.float32)
    q_cand, s_cand, clip_sq, err_vs_clip = ane_q8_quantize_rows(clipped_f32, mul_scale)
    deq_cand = q_cand.astype(np.float64) * s_cand.astype(np.float64)[:, None]

    err_vs_orig = np.sum((target64[None, :] - deq_cand) ** 2, axis=1)
    rel_clip = np.where(clip_sq > Q8_ROW_ENERGY_FLOOR, np.sqrt(err_vs_clip / np.maximum(clip_sq, 1e-24)), 0.0)

    improved = (err_vs_orig < naive_err_sq) & (rel_clip < naive_rel)
    if not np.any(improved):
        return None
    rescued = improved & (rel_clip <= target_rel_l2)
    if np.any(rescued):
        best_idx = int(np.argmin(np.where(rescued, err_vs_orig, np.inf)))
    else:
        best_idx = int(np.argmin(np.where(improved, rel_clip, np.inf)))
    return clipped_f32[best_idx]


def optimize_q8_row_clipping(
    weights: dict[str, np.ndarray],
    target_rel_l2: float = Q8_OUTLIER_REL_L2,
    max_clip_frac: float = 0.005,
    whole_matrix_only: bool = True,
) -> tuple[dict[str, np.ndarray], TransformStepReport]:
    """Clamps extreme outlier weights on high-error rows to reduce INT8 quantization error.

    Clipping distorts the weights; its only payoff is a blob matrix that stays INT8. The loaders promote a
    blob matrix (see `ane_q8_blob_matrix`) to FP16 as a whole as soon as one row exceeds the threshold, so
    with `whole_matrix_only` (default) clipped rows are persisted only if afterwards every row of that blob
    matrix is within `target_rel_l2`; matrices that cannot be rescued completely, and the ones the loaders
    keep in FP16 regardless, are left bit-identical. `whole_matrix_only=False` keeps every improving row.

    Run this after every other transform of the scanned matrices: the decision is only as good as the rows
    the loader finally sees.
    """
    if target_rel_l2 <= 0.0 or not math.isfinite(target_rel_l2):
        raise ValueError(f"target_rel_l2 must be finite and > 0, got {target_rel_l2}")
    if not (0.0 <= max_clip_frac <= 1.0) or not math.isfinite(max_clip_frac):
        raise ValueError(f"max_clip_frac must be in [0.0, 1.0], got {max_clip_frac}")
    out = copy_weights(weights)
    scan_keys = sorted(k for k in out if is_fastconformer_linear_weight(k))
    blob_groups: dict[str, list[str]] = {}
    for key in scan_keys:
        blob_groups.setdefault(ane_q8_blob_matrix(key), []).append(key)

    outlier_rows_before = 0
    outlier_rows_after = 0
    outlier_matrices_before = 0
    outlier_matrices_after = 0
    modified_rows = 0
    worst_before = 0.0
    worst_after = 0.0
    changed_keys: list[str] = []
    skipped_unrescuable: list[str] = []
    skipped_forced_fp16: list[str] = []

    for group_keys in blob_groups.values():
        # (key, clipped matrix, rows clipped, rel-L2 before, rel-L2 after clipping) for each tensor of the blob.
        trials: list[tuple[str, np.ndarray, int, np.ndarray, np.ndarray]] = []
        for key in group_keys:
            mat = out[key].reshape(out[key].shape[0], -1).astype(np.float32, copy=True)
            mul_scale = ane_linear_mul_scale(key)
            rels_before = ane_q8_row_rel_l2(mat, mul_scale)
            outlier_idx = np.flatnonzero(rels_before > target_rel_l2)
            forced = whole_matrix_only and is_ane_forced_fp16_weight(key)
            if forced and outlier_idx.size > 0:
                skipped_forced_fp16.append(key)
            clipped_rows = 0
            for row_idx in outlier_idx if not forced else ():
                cand = _optimize_single_row(
                    mat[row_idx], float(rels_before[row_idx]), max_clip_frac, target_rel_l2, mul_scale
                )
                if cand is not None:
                    mat[row_idx] = cand
                    clipped_rows += 1
            rels_clipped = ane_q8_row_rel_l2(mat, mul_scale) if clipped_rows else rels_before
            trials.append((key, mat, clipped_rows, rels_before, rels_clipped))

        rescued = all(not np.any(rels > target_rel_l2) for *_, rels in trials)
        persist = rescued or not whole_matrix_only
        for key, mat, clipped_rows, rels_before, rels_clipped in trials:
            if clipped_rows and persist:
                out[key] = mat.reshape(out[key].shape).astype(out[key].dtype, copy=False)
                changed_keys.append(key)
                modified_rows += clipped_rows
            elif clipped_rows:
                skipped_unrescuable.append(key)
            rels_after = rels_clipped if persist else rels_before
            before_count = int(np.sum(rels_before > target_rel_l2))
            after_count = int(np.sum(rels_after > target_rel_l2))
            outlier_rows_before += before_count
            outlier_rows_after += after_count
            outlier_matrices_before += int(before_count > 0)
            outlier_matrices_after += int(after_count > 0)
            worst_before = max(worst_before, float(np.max(rels_before, initial=0.0)))
            worst_after = max(worst_after, float(np.max(rels_after, initial=0.0)))

    changed_tuple = tuple(changed_keys)
    delta = rel_l2_weight_delta(weights, out, changed_tuple)
    report = TransformStepReport(
        name="optimize_q8_row_clipping",
        changed_tensors=changed_tuple,
        rel_l2_weight_delta=delta,
        metrics={
            "target_rel_l2": float(target_rel_l2),
            "max_clip_frac": float(max_clip_frac),
            "whole_matrix_only": bool(whole_matrix_only),
            "scanned_matrices": len(scan_keys),
            "outlier_rows_before": outlier_rows_before,
            "outlier_rows_after": outlier_rows_after,
            "outlier_matrices_before": outlier_matrices_before,
            "outlier_matrices_after": outlier_matrices_after,
            "modified_rows": modified_rows,
            "skipped_unrescuable_matrices": skipped_unrescuable,
            "skipped_forced_fp16_matrices": skipped_forced_fp16,
            "worst_row_rel_l2_before": worst_before,
            "worst_row_rel_l2_after": worst_after,
            "rel_l2_weight_delta": delta,
        },
    )
    return out, report


def _orthonormal_speech_basis(h_speech: np.ndarray, rank: int, ambient_dim: int) -> tuple[np.ndarray, float]:
    """Builds orthonormal basis V_s capturing >=98% speech energy, capped below ambient_dim."""
    _, s_sp, vt_sp = np.linalg.svd(h_speech, full_matrices=False)
    energy = s_sp**2
    total = float(np.sum(energy))
    if total <= 1e-24 or len(s_sp) == 0:
        return np.zeros((ambient_dim, 0), dtype=np.float64), 0.0

    cum_energy = np.cumsum(energy) / total
    k_var = int(np.searchsorted(cum_energy, 0.98, side="left")) + 1
    cap = max(0, ambient_dim - max(rank, 1)) if ambient_dim > max(rank, 1) else max(0, ambient_dim - 1)
    k_s = min(k_var, cap, vt_sp.shape[0])
    if k_s <= 0:
        return np.zeros((ambient_dim, 0), dtype=np.float64), 0.0
    return vt_sp[:k_s].T, float(cum_energy[k_s - 1])


def _extract_orthogonal_noise_dirs(
    h_noise: np.ndarray,
    v_s: np.ndarray,
    rank: int,
    data_eps: float,
) -> np.ndarray:
    """Projects h_noise onto (I - V_s V_s^T) and extracts top-rank orthonormal SVD directions.

    The numerical rank of the residual is judged against the noise it was projected out of
    (max(N, d) * data_eps * ||h_noise||_F, the usual SVD rank tolerance at the data's precision). Judging it
    against its own largest singular value would promote the rounding residue of noise that lies inside the
    speech subspace to full-strength "breath" directions.
    """
    if rank <= 0 or h_noise.shape[0] == 0:
        return np.zeros((h_noise.shape[1], 0), dtype=np.float64)

    h_perp = h_noise - (h_noise @ v_s) @ v_s.T if v_s.shape[1] > 0 else h_noise.copy()
    _, s_perp, vt_perp = np.linalg.svd(h_perp, full_matrices=False)
    tol = max(h_noise.shape) * data_eps * float(np.linalg.norm(h_noise))
    if len(s_perp) == 0 or s_perp[0] <= tol:
        return np.zeros((h_noise.shape[1], 0), dtype=np.float64)

    k_keep = min(rank, int(np.sum(s_perp > tol)))
    if k_keep <= 0:
        return np.zeros((h_noise.shape[1], 0), dtype=np.float64)

    u_perp = vt_perp[:k_keep].T
    if v_s.shape[1] > 0:
        for _ in range(2):
            u_perp = u_perp - v_s @ (v_s.T @ u_perp)
            q, r = np.linalg.qr(u_perp, mode="reduced")
            keep = np.abs(np.diag(r)) > 1e-8
            u_perp = q[:, keep]
            if u_perp.shape[1] == 0:
                return u_perp
    return u_perp


def suppress_breath_subspace(
    weights: dict[str, np.ndarray],
    h23_noise: np.ndarray,
    h23_speech: np.ndarray,
    rank: int = 2,
    attenuate: float = 0.0,
) -> tuple[dict[str, np.ndarray], TransformStepReport]:
    """Projects joint.enc.weight orthogonal to speech subspace to attenuate non-speech noise."""
    if rank < 0:
        raise ValueError(f"rank must be >= 0, got {rank}")
    if not 0.0 <= attenuate <= 1.0:
        raise ValueError(f"attenuate must be in [0, 1], got {attenuate}")

    out = copy_weights(weights)
    w_enc = out["joint.enc.weight"].astype(np.float64)
    d_enc = w_enc.shape[1]
    raw_sp = np.asarray(h23_speech)
    raw_ns = np.asarray(h23_noise)
    h_sp = raw_sp.astype(np.float64).reshape(-1, d_enc)
    h_ns = raw_ns.astype(np.float64).reshape(-1, d_enc)
    if not (np.all(np.isfinite(h_sp)) and np.all(np.isfinite(h_ns))):
        raise ValueError("h23 activations must be finite")
    # Activations are only as precise as the dtype they were computed in.
    data_eps = max(
        float(np.finfo(a.dtype).eps) if np.issubdtype(a.dtype, np.floating) else float(np.finfo(np.float64).eps)
        for a in (raw_sp, raw_ns)
    )

    v_s, speech_var = _orthonormal_speech_basis(h_sp, rank=rank, ambient_dim=d_enc)
    u_perp = _extract_orthogonal_noise_dirs(h_ns, v_s, rank=rank, data_eps=data_eps)

    orth_err = float(np.max(np.abs(u_perp.T @ v_s))) if (u_perp.shape[1] > 0 and v_s.shape[1] > 0) else 0.0
    if u_perp.shape[1] > 0:
        scale_out = 1.0 - float(attenuate)
        w_enc_new = (w_enc - scale_out * ((w_enc @ u_perp) @ u_perp.T)).astype(np.float32)
        out["joint.enc.weight"] = w_enc_new
        changed: tuple[str, ...] = ("joint.enc.weight",)
        noise_denom = max(float(np.mean(np.sum(h_ns**2, axis=1))), 1e-24)
        speech_denom = max(float(np.mean(np.sum(h_sp**2, axis=1))), 1e-24)
        noise_e = float(np.mean(np.sum((h_ns @ u_perp) ** 2, axis=1)) / noise_denom)
        speech_e = float(np.mean(np.sum((h_sp @ u_perp) ** 2, axis=1)) / speech_denom)
    else:
        changed = ()
        noise_e = 0.0
        speech_e = 0.0

    delta = rel_l2_weight_delta(weights, out, changed)
    report = TransformStepReport(
        name="suppress_breath_subspace",
        changed_tensors=changed,
        rel_l2_weight_delta=delta,
        metrics={
            "speech_rank": int(v_s.shape[1]),
            "speech_variance_captured": speech_var,
            "directions_suppressed": int(u_perp.shape[1]),
            "orthogonality_max_abs": orth_err,
            "attenuate": float(attenuate),
            "noise_energy_fraction_in_u_perp": noise_e,
            "speech_energy_fraction_in_u_perp": speech_e,
        },
    )
    return out, report


def calibrate_filler_margins(
    weights: dict[str, np.ndarray],
    pieces: list[str],
    blank_delta: float = 0.0,
    filler_delta: float = 0.0,
) -> tuple[dict[str, np.ndarray], TransformStepReport]:
    """Adjusts joint_net.2.bias at <blank> and/or present filler vocabulary token IDs."""
    if not (math.isfinite(blank_delta) and math.isfinite(filler_delta)):
        raise ValueError(f"Margin deltas must be finite, got blank_delta={blank_delta}, filler_delta={filler_delta}")
    out = copy_weights(weights)
    bias = out["joint.joint_net.2.bias"].astype(np.float64)
    if blank_delta != 0.0 and len(bias) <= BLANK_ID:
        raise ValueError(f"joint.joint_net.2.bias length {len(bias)} does not contain BLANK_ID={BLANK_ID}")
    filler_map = find_filler_tokens(pieces)
    filler_ids = {
        tok: idx
        for tok, idx in filler_map.items()
        if tok in FILLER_CANDIDATES and 0 <= idx < min(VOCAB, len(bias))
    }

    modified = False
    if blank_delta != 0.0:
        bias[BLANK_ID] += float(blank_delta)
        modified = True
    if filler_delta != 0.0 and filler_ids:
        for idx in filler_ids.values():
            bias[idx] += float(filler_delta)
        modified = True

    changed: tuple[str, ...] = ("joint.joint_net.2.bias",) if modified else ()
    if modified:
        out["joint.joint_net.2.bias"] = bias.astype(np.float32)

    delta = rel_l2_weight_delta(weights, out, changed)
    report = TransformStepReport(
        name="calibrate_filler_margins",
        changed_tensors=changed,
        rel_l2_weight_delta=delta,
        metrics={
            "blank_delta": float(blank_delta),
            "filler_delta": float(filler_delta),
            "filler_tokens_adjusted": filler_ids if (filler_delta != 0.0) else {},
        },
    )
    return out, report


def _collect_h23_activations(weights: dict[str, np.ndarray], pieces: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Collects h_23 encoder hidden states on synthetic speech and non-speech trigger windows."""
    import mlx.core as mx

    model = ParakeetMLX.from_weights(weights, pieces, dtype=mx.float32)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        speech_clips = [
            synthesize_say("The quick brown fox jumps over the lazy dog.", tmp / "s1.wav"),
            synthesize_say(
                "Weight space programming reveals Jacobian structure across conformer layers.",
                tmp / "s2.wav",
            ),
            synthesize_say("Please verify that speech recognition remains accurate after editing.", tmp / "s3.wav"),
        ]
    bank = build_acoustic_trigger_bank(seed=42)
    rng = np.random.default_rng(123)
    noise_clips = [
        embed_in_cold_window(item["audio"], rng, window_s=0.80)[0]
        for item in bank
        if item["category"] in ("breath_inhalation", "nasal_hum", "sigh", "vocal_fry")
    ]

    def run_clips(clips: list[np.ndarray]) -> np.ndarray:
        mats: list[np.ndarray] = []
        for audio in clips:
            mel_np, _ = compute_mel(audio, mag_mode=MagMode.L2)
            _, states = model.encode_all(mx.array(mel_np, dtype=mx.float32), return_hidden=True)
            assert states is not None
            mx.eval(states[-1])
            mats.append(np.array(states[-1][0], dtype=np.float32))
        return np.concatenate(mats, axis=0)

    return run_clips(noise_clips), run_clips(speech_clips)


def measure_residual_ln_stats(
    weights: dict[str, np.ndarray],
    clips: Sequence[np.ndarray],
    *,
    ane_ln: LnGuard | None = None,
) -> tuple[list[float], list[float]]:
    """Per encoder layer: (max sum(x^2), min centered variance) over all frames and the five LayerNorm inputs.

    MLX forward over 16 kHz mono `clips` with the FP32 reference LayerNorm, or with the exported graph's
    (FP16 eps, guard policy `ane_ln`). The first list is the `layer_sum_x2` input of
    `balance_residual_stream_gauge`, the second its `layer_min_var`.
    """
    import mlx.core as mx

    if not clips:
        raise ValueError("measure_residual_ln_stats needs at least one clip")
    model = ParakeetMLX.from_weights(weights, [], dtype=mx.float32)
    if ane_ln is not None:
        model.use_ane_layer_norm(ane_ln)
    n_layers = len(model.layers)
    max_sx2 = [0.0] * n_layers
    min_var = [math.inf] * n_layers
    for clip in clips:
        mel_np, _ = compute_mel(clip, mag_mode=MagMode.L2)
        x = model.subsampling(mx.array(mel_np, dtype=mx.float32))
        pos = relative_positions_mlx(int(x.shape[1]), mx.float32)
        for l_idx in range(n_layers):
            h_out, d_ff1, d_mha, d_conv, d_ff2 = model.forward_layer_deltas(l_idx, x, pos)
            x1 = x + d_ff1
            x2 = x1 + d_mha
            x3 = x2 + d_conv
            ln_inputs = (x, x1, x2, x3, x3 + d_ff2)
            peaks = [mx.max(mx.sum(z * z, axis=-1)) for z in ln_inputs]
            floors = [mx.min(mx.var(z, axis=-1)) for z in ln_inputs]
            mx.eval(h_out, peaks, floors)
            max_sx2[l_idx] = max(max_sx2[l_idx], *(float(v) for v in peaks))
            min_var[l_idx] = min(min_var[l_idx], *(float(v) for v in floors))
            x = h_out
    if not all(math.isfinite(v) for v in max_sx2):
        raise FloatingPointError("non-finite residual stream while measuring LayerNorm inputs")
    return max_sx2, min_var


def apply_fix_pipeline(
    model_dir: str | Path,
    out_dir: str | Path,
    *,
    balance_joint: bool = False,
    balance_mode: BalanceMode = BalanceMode.INF,
    optimize_q8_clip: bool = False,
    q8_target_rel_l2: float = Q8_OUTLIER_REL_L2,
    suppress_breath: bool = False,
    blank_margin: float | None = None,
    filler_margin: float | None = None,
    center_residual: bool = False,
    balance_conv_bn: bool = False,
    balance_mha: BalanceMode | None = None,
    balance_pre_ln: bool = False,
    center_softmax: bool = False,
    fourier_symmetrize: bool = False,
    canonicalize_ane: bool = False,
    balance_residual: bool = False,
    residual_layer_sum_x2: Sequence[float] | None = None,
    residual_layer_min_var: Sequence[float] | None = None,
    residual_max_ln_eps_ratio: float = LN_MAX_EPS_OVER_MIN_VAR,
    residual_target_sum_x2: float = LN_UNGUARDED_TARGET_SUM_X2,
    residual_min_alpha_l0: float | None = 0.05,
    verify: bool = False,
    max_logit_tol: float | None = None,
) -> dict[str, Any]:
    """Runs requested weight transforms in sequence, writes patched checkpoint + manifest, and optionally verifies.

    `canonicalize_ane` is the preset center_residual + balance_conv_bn + balance_mha=L2 + balance_joint with
    balance_mode=L2 + optimize_q8_clip (whole blob matrices only); it overrides `balance_mode` and `balance_mha`.

    `balance_residual` applies the residual-stream scale gauge. It is the one gauge that needs activations:
    `residual_layer_sum_x2` (24 worst-frame sums, e.g. from an `audit-ane` report of the source checkpoint) or,
    when None, a measurement on the 0 dBFS stress clips taken on the weights as they are at that step. Sums
    measured before `center_residual` are upper bounds for the centered stream (sum x^2 = sum (x - mean)^2 +
    n * mean^2), so combining an audit of the source with centering stays on the safe side.
    `residual_layer_min_var` (the audit's `raw_ln_min_var`; measured together with the sums when those are
    None) floors the scales of L1..L23 so that LN_EPS_FP16 / min variance stays <= `residual_max_ln_eps_ratio`;
    centering does not change a centered variance, so audit values stay exact there.

    Order: breath suppression (it measures activations of the source weights), then the function-preserving
    gauges (residual nullspace, Conv-BN, MHA, joint ReLU, residual scale), then the lossy steps: Fourier
    symmetrization and,
    after everything else that touches a quantized matrix, Q8 row clipping, whose keep-or-discard decision
    must be taken on the rows the loader will see. Bias margins come last.
    """
    if canonicalize_ane:
        center_residual = True
        balance_conv_bn = True
        balance_mha = BalanceMode.L2
        balance_joint = True
        balance_mode = BalanceMode.L2
        optimize_q8_clip = True
    src_path = Path(model_dir)
    out_path = Path(out_dir)
    forbidden = (Path.home() / "Library/Application Support/ane-dictate").resolve()
    resolved_out = out_path.resolve()
    if resolved_out == forbidden or forbidden in resolved_out.parents:
        raise ValueError(f"Refusing to write patched weights inside {forbidden}")

    st_path = resolve_safetensors_path(src_path)
    src_asset_dir = src_path if src_path.is_dir() else st_path.parent
    source_sha256 = sha256_file(st_path)
    weights = load_safetensors_numpy(st_path)

    vocab_exists = (src_asset_dir / "tokenizer.vocab").is_file()
    pieces = load_vocab(src_asset_dir) if (suppress_breath or filler_margin not in (None, 0.0) or vocab_exists) else []

    steps: list[TransformStepReport] = []

    if suppress_breath:
        h23_noise, h23_speech = _collect_h23_activations(weights, pieces)
        weights, rep = suppress_breath_subspace(weights, h23_noise, h23_speech)
        steps.append(rep)

    if center_residual:
        weights, rep = center_residual_nullspace(weights)
        steps.append(rep)

    if balance_conv_bn:
        weights, rep = balance_conv_bn_gauge(weights)
        steps.append(rep)

    if balance_mha is not None:
        weights, rep = balance_mha_gauges(weights, mode=BalanceMode(balance_mha))
        steps.append(rep)

    if balance_joint:
        weights, rep = balance_joint_relu_gauge(weights, mode=BalanceMode(balance_mode))
        steps.append(rep)

    if balance_pre_ln:
        weights, rep = balance_pre_ln_columns(weights)
        steps.append(rep)

    if center_softmax:
        weights, rep = center_joint_softmax_nullspace(weights)
        steps.append(rep)

    if balance_residual:
        layer_min_var = residual_layer_min_var
        layer_sum_x2 = residual_layer_sum_x2
        if layer_sum_x2 is None:
            stress = [clip["audio"] for clip in build_stress_audio_clips(None)]
            layer_sum_x2, layer_min_var = measure_residual_ln_stats(weights, stress)
        weights, rep = balance_residual_stream_gauge(
            weights,
            layer_sum_x2=layer_sum_x2,
            target_sum_x2=residual_target_sum_x2,
            min_alpha_l0=residual_min_alpha_l0,
            layer_min_var=layer_min_var,
            max_ln_eps_ratio=residual_max_ln_eps_ratio,
        )
        steps.append(rep)

    if fourier_symmetrize:
        weights, rep = analyze_and_regularize_fourier_symmetry(weights, apply_symmetrize=True)
        steps.append(rep)

    if optimize_q8_clip:
        weights, rep = optimize_q8_row_clipping(weights, target_rel_l2=q8_target_rel_l2, whole_matrix_only=True)
        steps.append(rep)

    b_delta = float(blank_margin) if blank_margin is not None else 0.0
    f_delta = float(filler_margin) if filler_margin is not None else 0.0
    if b_delta != 0.0 or f_delta != 0.0:
        weights, rep = calibrate_filler_margins(weights, pieces, blank_delta=b_delta, filler_delta=f_delta)
        steps.append(rep)

    out_path.mkdir(parents=True, exist_ok=True)
    out_st = out_path / "model.safetensors"
    output_sha256 = save_safetensors_numpy(out_st, weights)
    link_companion_files(src_asset_dir, out_path)

    verification_dict: dict[str, Any] | None = None
    if verify:
        from ane_weights.verify import verify_checkpoints

        ver_report = verify_checkpoints(src_path, out_path, max_logit_tol=max_logit_tol)
        verification_dict = ver_report.to_dict()

    manifest = PatchManifest(
        source_dir=str(src_asset_dir),
        source_sha256=source_sha256,
        output_dir=str(out_path),
        output_sha256=output_sha256,
        created_utc=datetime.now(UTC).isoformat(),
        steps=tuple(steps),
        verification=verification_dict,
    )
    manifest_dict = manifest.to_dict()
    (out_path / "patch_manifest.json").write_text(json.dumps(manifest_dict, indent=2) + "\n", encoding="utf-8")
    return manifest_dict


__all__ = [
    "ane_linear_mul_scale",
    "ane_q8_blob_matrix",
    "apply_fix_pipeline",
    "balance_joint_relu_gauge",
    "calibrate_filler_margins",
    "is_ane_forced_fp16_weight",
    "is_fastconformer_linear_weight",
    "measure_residual_ln_stats",
    "optimize_q8_row_clipping",
    "suppress_breath_subspace",
]
