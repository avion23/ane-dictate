"""Kernel DFT/Parseval spectral analysis and even/odd reflection symmetry projection."""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np

from ane_weights.gauges import collect_changed_keys, copy_weights, rel_l2_weight_delta
from ane_weights.policy import discover_encoder_layer_indices, encoder_layer_prefix
from ane_weights.types import TransformStepReport

DEFAULT_FOURIER_SYM_THRESHOLD: float = 0.995
_PRE_ENCODE_CONV_RE = re.compile(r"^encoder\.pre_encode\.conv\.(\d+)\.weight$")


def _rfft_bin_multiplicities(n: int, n_bins: int) -> np.ndarray:
    """Hermitian conjugate multiplicity weights (1 at DC/Nyquist, 2 elsewhere) for Parseval rfft."""
    mult = np.full(n_bins, 2.0, dtype=np.float64)
    mult[0] = 1.0
    if n % 2 == 0:
        mult[-1] = 1.0
    return mult


def reflection_symmetry_decomposition(
    kernels: np.ndarray,
    axis: int | tuple[int, ...] = -1,
    norm_axis: int | tuple[int, ...] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decomposes kernels orthogonally into even/odd reflection parts and symmetry index rho in [-1, 1].

    For reflection R along `axis` and energy reduction along `norm_axis` (defaults to `axis`):
      w_even = 0.5 * (w + Rw),  w_odd = 0.5 * (w - Rw),  <w_even, w_odd> = 0,
      ||w||_2^2 = ||w_even||_2^2 + ||w_odd||_2^2,
      rho_sym = (||w_even||_2^2 - ||w_odd||_2^2) / ||w||_2^2.
    """
    k64 = np.asarray(kernels, dtype=np.float64)
    flip_axes = (axis,) if isinstance(axis, int) else tuple(axis)
    sum_axes = flip_axes if norm_axis is None else ((norm_axis,) if isinstance(norm_axis, int) else tuple(norm_axis))
    rev = np.flip(k64, axis=flip_axes)
    even = 0.5 * (k64 + rev)
    odd = 0.5 * (k64 - rev)
    e2 = np.sum(even * even, axis=sum_axes)
    o2 = np.sum(odd * odd, axis=sum_axes)
    n2 = np.sum(k64 * k64, axis=sum_axes)
    rho = np.where(n2 > 1e-24, (e2 - o2) / np.maximum(n2, 1e-24), 0.0)
    return even, odd, rho


def rfft_power_spectrum(kernels: np.ndarray, axis: int = -1) -> tuple[np.ndarray, np.ndarray]:
    """Computes frequencies and Parseval-exact rfft power bins summing to ||w||_2^2 along `axis`."""
    k64 = np.asarray(kernels, dtype=np.float64)
    if k64.ndim == 0:
        raise ValueError("Expected array with at least 1 dimension")
    n = k64.shape[axis]
    if n <= 0:
        raise ValueError(f"Expected non-empty axis {axis}, got shape {k64.shape}")
    spec = np.fft.rfft(k64, axis=axis)
    freqs = np.fft.rfftfreq(n, d=1.0)
    mult = _rfft_bin_multiplicities(n, spec.shape[axis])
    shape = [1] * k64.ndim
    shape[axis] = spec.shape[axis]
    power = (np.abs(spec) ** 2) * (mult.reshape(shape) / float(n))
    return freqs, power


def rfft2_power_spectrum(
    kernels: np.ndarray,
    axes: tuple[int, int] = (-2, -1),
) -> np.ndarray:
    """Computes Parseval-exact 2D rfft2 power spectrum summing to ||w||_2^2 over `axes`."""
    k64 = np.asarray(kernels, dtype=np.float64)
    if k64.ndim < 2:
        raise ValueError(f"Expected at least 2D array for 2D rfft, got shape {k64.shape}")
    ax0, ax1 = axes
    if (ax0 % k64.ndim) == (ax1 % k64.ndim):
        raise ValueError(f"Expected distinct spatial axes, got {axes} for ndim={k64.ndim}")
    n0 = k64.shape[ax0]
    n1 = k64.shape[ax1]
    if n0 <= 0 or n1 <= 0:
        raise ValueError(f"Expected non-empty spatial axes, got shape {k64.shape}")
    spec = np.fft.rfft2(k64, axes=axes)
    mult1 = _rfft_bin_multiplicities(n1, spec.shape[ax1])
    shape = [1] * k64.ndim
    shape[ax1] = spec.shape[ax1]
    return (np.abs(spec) ** 2) * (mult1.reshape(shape) / float(n0 * n1))


def _summarize_1d_fourier(kernels: np.ndarray, sym_threshold: float) -> dict[str, Any]:
    """Computes rfft frequency profile, Parseval error, and reflection symmetry stats for [C, K] kernels."""
    k64 = kernels.astype(np.float64)
    _, _, rho = reflection_symmetry_decomposition(k64, axis=-1)
    freqs, power = rfft_power_spectrum(k64, axis=-1)
    l2_sq = np.sum(k64 * k64, axis=-1)
    spec_sum = np.sum(power, axis=-1)
    parseval_rel = np.abs(spec_sum - l2_sq) / np.maximum(l2_sq, 1e-24)

    total_power = float(np.sum(power))
    band_frac = (np.sum(power, axis=0) / total_power).tolist() if total_power > 0.0 else [0.0] * len(freqs)
    low_mask = freqs <= 0.25
    low_frac = float(np.sum(power[:, low_mask]) / total_power) if total_power > 0.0 else 0.0

    row_energy = np.maximum(spec_sum, 1e-24)
    centroid = float(np.mean(np.sum(power * freqs[None, :], axis=-1) / row_energy)) if k64.shape[0] > 0 else 0.0

    return {
        "kernel_count": int(k64.shape[0]),
        "kernel_size": int(k64.shape[1]),
        "rfft_freqs": [float(f) for f in freqs],
        "mean_band_energy_fraction": [float(v) for v in band_frac],
        "low_freq_energy_fraction": low_frac,
        "high_freq_energy_fraction": 1.0 - low_frac if total_power > 0.0 else 0.0,
        "mean_spectral_centroid_cycles_per_tap": centroid,
        "parseval_max_rel_error": float(np.max(parseval_rel)) if parseval_rel.size else 0.0,
        "rho_sym_mean": float(np.mean(rho)) if rho.size else 0.0,
        "rho_sym_median": float(np.median(rho)) if rho.size else 0.0,
        "rho_sym_min": float(np.min(rho)) if rho.size else 0.0,
        "rho_sym_max": float(np.max(rho)) if rho.size else 0.0,
        "abs_rho_ge_threshold": int(np.sum(np.abs(rho) >= sym_threshold)),
        "even_ge_threshold": int(np.sum(rho >= sym_threshold)),
        "odd_le_neg_threshold": int(np.sum(rho <= -sym_threshold)),
        "abs_rho_ge_0_99": int(np.sum(np.abs(rho) >= 0.99)),
        "abs_rho_ge_0_95": int(np.sum(np.abs(rho) >= 0.95)),
    }


def _analyze_pre_encode_convs(weights: dict[str, np.ndarray], sym_threshold: float) -> list[dict[str, Any]]:
    """Analyzes 2D spatial Fourier spectra and reflection symmetries on pre_encode conv filters."""
    conv_items: list[tuple[int, str]] = []
    for key in weights:
        match = _PRE_ENCODE_CONV_RE.match(key)
        if match is not None:
            conv_items.append((int(match.group(1)), key))
    conv_items.sort()

    summaries: list[dict[str, Any]] = []
    for conv_idx, key in conv_items:
        arr = weights[key]
        if arr.ndim != 4:
            continue
        out_c, k_h, k_w, in_c = arr.shape
        entry: dict[str, Any] = {
            "key": key,
            "conv_index": conv_idx,
            "shape": [int(out_c), int(k_h), int(k_w), int(in_c)],
            "frobenius": float(np.linalg.norm(arr.astype(np.float64))),
        }
        if k_h > 1 or k_w > 1:
            # Flatten output and input channels into one batch of [out_c * in_c, k_h, k_w] 2D spatial filters.
            filters_2d = np.transpose(arr.astype(np.float64), (0, 3, 1, 2)).reshape(-1, k_h, k_w)
            n2 = np.sum(filters_2d * filters_2d, axis=(1, 2))
            power_2d = rfft2_power_spectrum(filters_2d, axes=(1, 2))
            parseval_rel = np.abs(np.sum(power_2d, axis=(1, 2)) - n2) / np.maximum(n2, 1e-24)
            total_p = float(np.sum(power_2d))
            dc_frac = float(np.sum(power_2d[:, 0, 0]) / total_p) if total_p > 0.0 else 0.0

            _, _, rho_h = reflection_symmetry_decomposition(filters_2d, axis=1, norm_axis=(1, 2))
            _, _, rho_w = reflection_symmetry_decomposition(filters_2d, axis=2, norm_axis=(1, 2))
            _, _, rho_cent = reflection_symmetry_decomposition(filters_2d, axis=(1, 2))
            entry.update(
                {
                    "spatial_filter_count": int(filters_2d.shape[0]),
                    "rfft2_parseval_max_rel_error": float(np.max(parseval_rel)) if parseval_rel.size else 0.0,
                    "dc_energy_fraction": dc_frac,
                    "time_axis_rho_median": float(np.median(rho_h)),
                    "time_axis_abs_rho_ge_threshold": int(np.sum(np.abs(rho_h) >= sym_threshold)),
                    "freq_axis_rho_median": float(np.median(rho_w)),
                    "freq_axis_abs_rho_ge_threshold": int(np.sum(np.abs(rho_w) >= sym_threshold)),
                    "central_rho_median": float(np.median(rho_cent)),
                    "central_abs_rho_ge_threshold": int(np.sum(np.abs(rho_cent) >= sym_threshold)),
                }
            )
        summaries.append(entry)
    return summaries


def analyze_and_regularize_fourier_symmetry(
    weights: dict[str, np.ndarray],
    sym_threshold: float = DEFAULT_FOURIER_SYM_THRESHOLD,
    apply_symmetrize: bool = False,
) -> tuple[dict[str, np.ndarray], TransformStepReport]:
    """Measures rfft spectral energy + even/odd reflection symmetry across depthwise & pre_encode convs.

    When `apply_symmetrize=True`, orthogonally projects depthwise kernels with |rho_sym| >= sym_threshold
    onto the corresponding even (w_even) or odd (w_odd) subspace, preserving kernel parity and signs.

    Unlike the gauges in `gauges.py` the projection is NOT function preserving: it removes the minority
    parity part, a relative kernel change of ||w - Pw|| / ||w|| = sqrt((1 - |rho_sym|) / 2), at most
    sqrt((1 - sym_threshold) / 2) (5% at the default 0.995); the largest one applied is reported as
    `symmetrized_max_kernel_rel_l2`. A kernel with rho_sym = 0 (reachable only at sym_threshold = 0) counts
    as even.
    """
    if not (0.0 <= sym_threshold <= 1.0) or not math.isfinite(sym_threshold):
        raise ValueError(f"sym_threshold must be in [0.0, 1.0], got {sym_threshold}")

    out = copy_weights(weights)
    layer_indices = discover_encoder_layer_indices(out)
    candidates: list[str] = []

    dw_layers: list[dict[str, Any]] = []
    dw_all_list: list[np.ndarray] = []
    sym_total = 0
    sym_even = 0
    sym_odd = 0
    sym_max_rel = 0.0

    for idx in layer_indices:
        dw_key = encoder_layer_prefix(idx) + "conv.depthwise_conv.weight"
        if dw_key not in out:
            continue
        arr = out[dw_key]
        if arr.ndim < 2:
            raise ValueError(f"{dw_key} {arr.shape} must have ndim >= 2")
        c_dim, k_dim = arr.shape[0], arr.shape[1]
        dw_2d = arr.reshape(c_dim, k_dim).astype(np.float64)
        dw_all_list.append(dw_2d)

        layer_summary = _summarize_1d_fourier(dw_2d, sym_threshold)
        layer_summary["layer"] = idx
        dw_layers.append(layer_summary)

        if apply_symmetrize:
            even, odd, rho = reflection_symmetry_decomposition(dw_2d, axis=-1)
            mask_even = rho >= sym_threshold
            mask_odd = (rho <= -sym_threshold) & ~mask_even
            n_even = int(np.sum(mask_even))
            n_odd = int(np.sum(mask_odd))
            if n_even > 0 or n_odd > 0:
                picked = np.abs(rho[mask_even | mask_odd])
                # Clamp against 1 + O(eps) rounding overshoot in float64 so sqrt stays real and finite.
                sym_max_rel = max(sym_max_rel, float(np.sqrt(np.maximum(0.0, 0.5 * (1.0 - float(np.min(picked)))))))
                projected = np.where(mask_even[:, None], even, np.where(mask_odd[:, None], odd, dw_2d))
                out[dw_key] = projected.reshape(arr.shape).astype(arr.dtype)
                candidates.append(dw_key)
                sym_even += n_even
                sym_odd += n_odd
                sym_total += n_even + n_odd

    dw_global = (
        _summarize_1d_fourier(np.concatenate(dw_all_list, axis=0), sym_threshold)
        if dw_all_list
        else {"kernel_count": 0}
    )
    pre_encode_summary = _analyze_pre_encode_convs(out, sym_threshold)

    changed = collect_changed_keys(weights, out, candidates)
    delta = rel_l2_weight_delta(weights, out, changed)
    report = TransformStepReport(
        name="analyze_and_regularize_fourier_symmetry",
        changed_tensors=changed,
        rel_l2_weight_delta=delta,
        metrics={
            "sym_threshold": float(sym_threshold),
            "apply_symmetrize": bool(apply_symmetrize),
            "symmetrized_kernels": sym_total,
            "symmetrized_even_kernels": sym_even,
            "symmetrized_odd_kernels": sym_odd,
            "symmetrized_max_kernel_rel_l2": sym_max_rel,
            "dw_conv_global": dw_global,
            "dw_conv_per_layer": dw_layers,
            "pre_encode_convs": pre_encode_summary,
        },
    )
    return out, report


__all__ = [
    "DEFAULT_FOURIER_SYM_THRESHOLD",
    "analyze_and_regularize_fourier_symmetry",
    "reflection_symmetry_decomposition",
    "rfft2_power_spectrum",
    "rfft_power_spectrum",
]
