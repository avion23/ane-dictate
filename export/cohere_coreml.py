#!/usr/bin/env -S uv run --python 3.12 --script
# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["coremltools>=9.0", "mlx>=0.30", "numpy>=2.0", "safetensors>=0.4", "scipy>=1.13"]
# ///
"""Export `CohereLabs/cohere-transcribe-2.0` (`2.0B`) bundles to CoreML ANE + CPU safetensors.

For `2.0B` (48 layers, d=1280), `plan_runtime_ane_stages` splits the encoder into `3 × 16L` zero-copy stages
(`encoder_s0`, `encoder_s1`, `encoder_s2`) for `T=32` and `T=112` buckets.

General body matrices (`L1..L_{N-3}`) are W4 group-32 LUT palettized, while boundary layers (`L0, L_{N-2}, L_{N-1}`)
are Q8 per-channel quantized and `RMSNorm` scales, BN-folded depthwise convs, and heads remain in FP16/FP32.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import mmap
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from enum import StrEnum
from pathlib import Path

import numpy as np

_REPO_PYTHON = Path(__file__).resolve().parents[1] / "python"
if str(_REPO_PYTHON) not in sys.path:
    sys.path.insert(0, str(_REPO_PYTHON))

from ane_weights.acoustics import (  # noqa: E402
    AcousticCondition,
    apply_condition,
    conditioned_live_window,
    multi_condition_copies,
    random_boundary_crop,
)
from ane_weights.cohere.hf_bundle import (  # noqa: E402
    is_valid_sha256_hex,
    verify_cohere_bundle_manifest,
    write_cohere_bundle_manifest,
)
from ane_weights.cohere.model import fold_depthwise_bn  # noqa: E402
from ane_weights.cohere.spec import (  # noqa: E402
    COHERE_ENCODER_MIL_LINEAR_SUFFIXES,
    COHERE_Q8_MAX_SAFE_FP8_SCALE,
    COHERE_SPECIAL_EMBED_OVERRIDE_TOKENS,
    COHERE_SUPPORTED_LANGUAGES,
    PW2_DOWN_GAUGE,
    SWIGLU_DOWN_GAUGE,
    CohereConfig,
    DecoderQ4Policy,
    PrecisionTier,
    ane_rmsnorm_exponent_gauge,
    build_encoder_q4_protection_plan,
    classify_tensor_role,
    cohere_ane_residual_scale,
    cpu_head_schema_for_policy,
    decoder_q4_policy_for_schema,
    estimate_bundle_footprint_bytes,
    expected_cpu_head_keys_for_policy,
    plan_runtime_ane_stages,
    qk_subnormal_lift_scale,
    resolve_decoder_q4_policy,
    resolve_encoder_op_fp8_scales,
    validate_bundle_jetsam_budget,
    validate_control_token_vitality,
    validate_encoder_op_precision_tiers,
)
from ane_weights.safetensors_io import (  # noqa: E402
    DERIVED_META_KEY,
    SOURCE_SHA_META_KEY,
    STAGE_META_KEY,
    LazySafetensorsF32,  # noqa: F401
    load_fp8_scales_safetensors,
    load_raw_safetensors_f32,  # noqa: F401
    open_lazy_safetensors_f32,
    read_safetensors_header,
    resolve_stock_safetensors_path,
    sha256_file,
)
from ane_weights.types import HOP  # noqa: E402

BUCKETS: tuple[int, ...] = (32, 64, 112)


class GptqMomentMode(StrEnum):
    """Activation second-moment mode for Cohere GPTQ-W4.

    - `UNCENTERED`: `S = E[x x^T] = Sigma_X + mu mu^T`, preserving both variance and massive-activation sink
      mean directions directly inside `W_q` without brittle static bias compensation.
    - `CENTERED`: `Sigma_X = S - mu mu^T` (paired with LS bias correction `b_hat = b + (W - W_q) @ mu`).
    """

    UNCENTERED = "uncentered"
    CENTERED = "centered"


def rope_cos_sin_tables(t_max: int, head_dim: int, theta: float = 10000.0) -> tuple[np.ndarray, np.ndarray]:
    """Precomputed `[1, 1, half_dim, t_max]` FP16 RoPE `(cos, sin)` tables matching torch fp32 inv_freq."""
    if head_dim % 2 != 0:
        raise ValueError(f"head_dim must be even, got {head_dim}")
    half = head_dim // 2
    inv_freq = (1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / float(head_dim)))).astype(np.float32)
    positions = np.arange(t_max, dtype=np.float32)
    angles = (inv_freq[:, None] * positions[None, :]).astype(np.float32)  # [half, t_max]
    cos = np.cos(angles).astype(np.float16).reshape(1, 1, half, t_max)
    sin = np.sin(angles).astype(np.float16).reshape(1, 1, half, t_max)
    return cos, sin


def plan_cohere_ane_stages(cfg: CohereConfig) -> list[dict[str, object]]:
    """Plans the CoreML `.mlmodelc` stage boundaries and tap outputs for `cfg`."""
    split = cfg.ane_stage_split_layer
    stages: list[dict[str, object]] = [
        {
            "name": "encoder_s0",
            "layer_start": 0,
            "layer_end": split,
            "outputs": ("h_ctc", "h_wb") if split < cfg.enc_layers else ("h_ctc", "h_wb", "enc_final"),
            "ctc_tap_layer": cfg.ctc_layer,
            "wb_tap_layer": cfg.wb_layer,
        }
    ]
    if split < cfg.enc_layers:
        stages.append(
            {
                "name": "encoder_s1",
                "layer_start": split,
                "layer_end": cfg.enc_layers,
                "outputs": ("enc_final",),
            }
        )
    return stages


def _expected_encoder_linear_ops(cfg: CohereConfig) -> frozenset[str]:
    return frozenset(
        f"l{l_idx}_{suffix}"
        for l_idx in range(cfg.enc_layers)
        for suffix in COHERE_ENCODER_MIL_LINEAR_SUFFIXES
    )


def _is_pre_palettized_q4(w: np.ndarray, *, group_size: int = 32, n_centroids: int = 16) -> bool:
    """Returns True when every `group_size`-row block already has <= `n_centroids` unique FP16 values."""
    arr = np.asarray(w, dtype=np.float32).reshape(w.shape[0], -1)
    out_c = arr.shape[0]
    if out_c == 0 or (out_c % group_size) != 0:
        return False
    n_groups = out_c // group_size
    grp = arr.astype(np.float16).reshape(n_groups, -1)
    if grp.shape[1] <= n_centroids:
        return True
    u = grp.view(np.uint16)
    for g in range(n_groups):
        sg = np.sort(u[g])
        cnt = 1 + int(np.count_nonzero(sg[1:] != sg[:-1]))
        if cnt > n_centroids:
            # uint16 distinguishes -0.0 from +0.0 and NaN payloads; confirm with np.unique on boundary.
            if cnt == n_centroids + 1 or np.isnan(grp[g]).any():
                if np.unique(grp[g]).size > n_centroids:
                    return False
            else:
                return False
    return True


def _exact_q4_lut_fn(group_weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extracts a zero-loss sorted 16-entry FP16 LUT and uint8 indices from a pre-palettized weight group."""
    flat = group_weight.reshape(-1)
    if flat.size == 0:
        return np.zeros(16, dtype=group_weight.dtype), np.empty(0, dtype=np.uint8)
    if flat.dtype != np.float16 or np.isnan(flat).any():
        uniq, inv = np.unique(flat, return_inverse=True)
        if uniq.size > 16:
            raise ValueError(f"Expected <= 16 unique FP16 values per group, got {uniq.size}")
        lut = np.empty(16, dtype=group_weight.dtype)
        lut[: uniq.size] = uniq
        if uniq.size < 16:
            lut[uniq.size :] = uniq[-1] if uniq.size > 0 else group_weight.dtype.type(0)
        return lut, inv.astype(np.uint8)
    # O(N) 64 KB L1-resident direct bitset/table over the finite uint16 FP16 domain (0 sort / 0 argsort).
    u = flat.view(np.uint16)
    seen = np.zeros(65536, dtype=np.bool_)
    seen[u] = True
    if seen[0x8000]:
        seen[0] = True
        seen[0x8000] = False
    raw = np.flatnonzero(seen).astype(np.uint16)
    k = int(raw.size)
    if k > 16:
        raise ValueError(f"Expected <= 16 unique FP16 values per group, got {k}")
    f_vals = np.sort(raw.view(np.float16))
    table = np.zeros(65536, dtype=np.uint8)
    table[f_vals.view(np.uint16)] = np.arange(k, dtype=np.uint8)
    table[0x8000] = table[0]
    inv = table[u]
    lut = np.empty(16, dtype=np.float16)
    lut[:k] = f_vals
    if k < 16:
        lut[k:] = f_vals[-1]
    return lut, inv


def _pack_q4_lut_tensor(
    w_f16: np.ndarray, *, group_size: int = 32, n_centroids: int = 16
) -> tuple[np.ndarray, np.ndarray, tuple[int, int], int]:
    """Packs a pre-palettized 2D FP16 matrix into `(lut_f16 [G, 16], packed_u4 [(numel+1)//2], shape, group_size)`."""
    if w_f16.dtype != np.float16 or w_f16.ndim != 2:
        raise ValueError(f"Expected 2D float16 pre-palettized weight, got {w_f16.dtype} {w_f16.shape}")
    out_c, in_c = w_f16.shape
    if out_c == 0 or (out_c % group_size) != 0:
        raise ValueError(f"out_c={out_c} must be non-zero and divisible by group_size={group_size}")
    if n_centroids > 16:
        raise ValueError(f"Q4 LUTs support at most 16 centroids, got {n_centroids}")
    n_groups = out_c // group_size
    lut_f16 = np.empty((n_groups, 16), dtype=np.float16)
    idx_u8 = np.empty((n_groups, group_size * in_c), dtype=np.uint8)
    for g in range(n_groups):
        grp = w_f16[g * group_size : (g + 1) * group_size].ravel()
        uniq, inv = np.unique(grp, return_inverse=True)
        if uniq.size > n_centroids:
            raise RuntimeError(f"GPTQ-W4 output exceeded {n_centroids} FP16 centroids per {group_size} rows")
        lut_f16[g, : uniq.size] = uniq
        if uniq.size < 16:
            lut_f16[g, uniq.size :] = uniq[-1] if uniq.size > 0 else np.float16(0.0)
        idx_u8[g] = inv.astype(np.uint8)
    flat_idx = idx_u8.ravel()
    if flat_idx.size & 1:
        flat_idx = np.concatenate([flat_idx, np.zeros(1, dtype=np.uint8)])
    packed_u4 = np.ascontiguousarray((flat_idx[0::2] | (flat_idx[1::2] << np.uint8(4))).astype(np.uint8))
    return np.ascontiguousarray(lut_f16), packed_u4, (out_c, in_c), group_size


class _PackedQ4Weights(Mapping[str, np.ndarray]):
    """Compact uint4+FP16-LUT Mapping[str, np.ndarray] (~4x smaller than retaining dense FP16 across 48L)."""

    def __init__(self) -> None:
        self._entries: dict[str, tuple[np.ndarray, np.ndarray, tuple[int, int], int]] = {}

    def set_packed(self, op_name: str, w_f16: np.ndarray, *, group_size: int = 32, n_centroids: int = 16) -> None:
        self._entries[op_name] = _pack_q4_lut_tensor(w_f16, group_size=group_size, n_centroids=n_centroids)

    def __getitem__(self, op_name: str) -> np.ndarray:
        lut_f16, packed_u4, shape, group_size = self._entries[op_name]
        out_c, in_c = shape
        n_groups = out_c // group_size
        n_elems = out_c * in_c
        unpacked = np.empty(packed_u4.size * 2, dtype=np.uint8)
        unpacked[0::2] = packed_u4 & np.uint8(0x0F)
        unpacked[1::2] = packed_u4 >> np.uint8(4)
        idx = unpacked[:n_elems].reshape(n_groups, group_size * in_c)
        g_idx = np.arange(n_groups)[:, None]
        return np.ascontiguousarray(lut_f16[g_idx, idx].reshape(shape))

    def __contains__(self, op_name: object) -> bool:
        return op_name in self._entries

    def __iter__(self) -> Iterator[str]:
        return iter(self._entries)

    def __len__(self) -> int:
        return len(self._entries)


class StreamingHessian:
    """Streaming FP64 weighted West/Chan-Golub-LeVeque covariance + Bartlett-Kish effective sample size."""

    def __init__(self, in_c: int) -> None:
        if in_c < 1:
            raise ValueError(f"in_c must be >= 1, got {in_c}")
        self.in_c = int(in_c)
        self._centered_ss = np.zeros((self.in_c, self.in_c), dtype=np.float64)
        self._mean = np.zeros((self.in_c,), dtype=np.float64)
        self.n_tokens = 0
        self._w_sum = 0.0
        self._cluster_w2_sum = 0.0

    def update(self, acts: np.ndarray, *, sample_weights: np.ndarray | float | None = None) -> None:
        arr = np.asarray(acts, dtype=np.float64)
        if arr.ndim < 1 or arr.shape[-1] != self.in_c:
            raise ValueError(f"Expected trailing dim {self.in_c}, got shape {arr.shape}")
        a2d = arr.reshape(-1, self.in_c)
        n_b = int(a2d.shape[0])
        if n_b == 0:
            raise ValueError("StreamingHessian.update received zero tokens")
        if not np.all(np.isfinite(a2d)):
            raise ValueError("StreamingHessian.update received non-finite activations")

        if sample_weights is None:
            w_b = float(n_b)
            n_b_kish = float(n_b)
            mu_b = np.mean(a2d, axis=0, dtype=np.float64)
            centered_b = a2d - mu_b[None, :]
            css_b = centered_b.T @ centered_b
        elif isinstance(sample_weights, (int, float, np.floating)):
            sw_f = float(sample_weights)
            if not (math.isfinite(sw_f) and sw_f > 0.0):
                raise ValueError(f"sample_weights scalar must be finite and > 0, got {sample_weights}")
            w_b = sw_f * float(n_b)
            n_b_kish = float(n_b)
            mu_b = np.mean(a2d, axis=0, dtype=np.float64)
            centered_b = a2d - mu_b[None, :]
            css_b = sw_f * (centered_b.T @ centered_b)
        else:
            sw = np.asarray(sample_weights, dtype=np.float64).reshape(-1)
            if sw.shape != (n_b,) or not np.all(np.isfinite(sw)) or np.any(sw <= 0.0):
                raise ValueError(f"sample_weights must be finite > 0 of shape {(n_b,)}, got {sw.shape}")
            w_b = float(np.sum(sw))
            n_b_kish = (w_b * w_b) / max(float(np.sum(sw * sw)), 1e-300)
            mu_b = (sw @ a2d) / w_b
            centered_b = a2d - mu_b[None, :]
            css_b = (centered_b * sw[:, None]).T @ centered_b

        if n_b < 3:
            t_eff = max(1.0, n_b_kish)
        else:
            var_tot = float(np.sum(centered_b * centered_b))
            if var_tot <= 1e-30:
                t_eff = 1.0
            else:
                lag1 = float(np.sum(centered_b[:-1] * centered_b[1:]))
                denom = var_tot * (float(n_b - 1) / float(n_b))
                rho1 = float(np.clip(lag1 / max(denom, 1e-30), 0.0, 0.98))
                t_eff = max(1.0, n_b_kish * ((1.0 - rho1) / (1.0 + rho1)))

        cluster_w2 = (w_b * w_b) / t_eff
        if self.n_tokens == 0:
            self._mean = mu_b
            self._centered_ss = css_b
            self.n_tokens = n_b
            self._w_sum = w_b
            self._cluster_w2_sum = cluster_w2
            return
        w_a = self._w_sum
        w_total = w_a + w_b
        delta = mu_b - self._mean
        weight = (w_a * w_b) / w_total
        self._centered_ss += css_b + weight * np.outer(delta, delta)
        self._mean += (w_b / w_total) * delta
        self.n_tokens += n_b
        self._w_sum = w_total
        self._cluster_w2_sum += cluster_w2

    def update_batch(
        self,
        clips: Sequence[np.ndarray],
        sample_weights_list: Sequence[np.ndarray | float] | None = None,
    ) -> None:
        """Exact streaming two-pass batched Chan-Golub-LeVeque update without concatenating `x_all` in RAM."""
        if not clips:
            raise ValueError("StreamingHessian.update_batch received empty clips sequence")
        if sample_weights_list is not None and len(sample_weights_list) != len(clips):
            raise ValueError("sample_weights_list length mismatch in update_batch")

        row_step = 4096
        w_batch = 0.0
        n_batch = 0
        cw2_batch = 0.0
        weighted_sum = np.zeros(self.in_c, dtype=np.float64)
        norm_sws: list[np.ndarray | float | None] = []

        for idx, acts in enumerate(clips):
            arr = np.asarray(acts)
            if arr.ndim < 1 or arr.shape[-1] != self.in_c:
                raise ValueError(f"Expected trailing dim {self.in_c}, got shape {arr.shape}")
            a2d_raw = arr.reshape(-1, self.in_c)
            n_b = int(a2d_raw.shape[0])
            if n_b == 0:
                raise ValueError("StreamingHessian.update_batch received zero-token clip")
            a2d = a2d_raw if a2d_raw.dtype == np.float64 else a2d_raw.astype(np.float64)
            if not np.all(np.isfinite(a2d)):
                raise ValueError("StreamingHessian.update_batch received non-finite activations")
            raw_sw = None if sample_weights_list is None else sample_weights_list[idx]
            if raw_sw is None:
                w_b = float(n_b)
                n_b_kish = float(n_b)
                mu_b = np.mean(a2d, axis=0, dtype=np.float64)
                weighted_sum += mu_b * w_b
                norm_sws.append(None)
            elif isinstance(raw_sw, (int, float, np.floating)):
                sw_f = float(raw_sw)
                if not (math.isfinite(sw_f) and sw_f > 0.0):
                    raise ValueError(f"sample_weights scalar must be finite and > 0, got {raw_sw}")
                w_b = sw_f * float(n_b)
                n_b_kish = float(n_b)
                mu_b = np.mean(a2d, axis=0, dtype=np.float64)
                weighted_sum += mu_b * w_b
                norm_sws.append(sw_f)
            else:
                sw = np.asarray(raw_sw, dtype=np.float64).reshape(-1)
                if sw.shape != (n_b,) or not np.all(np.isfinite(sw)) or np.any(sw <= 0.0):
                    raise ValueError(f"sample_weights must be finite > 0 of shape {(n_b,)}, got {sw.shape}")
                w_b = float(np.sum(sw))
                n_b_kish = (w_b * w_b) / max(float(np.sum(sw * sw)), 1e-300)
                ws_clip = sw @ a2d
                mu_b = ws_clip / w_b
                weighted_sum += ws_clip
                norm_sws.append(sw)

            centered_b = a2d - mu_b[None, :]
            if n_b < 3:
                t_eff = max(1.0, n_b_kish)
            else:
                var_tot = float(np.sum(centered_b * centered_b))
                if var_tot <= 1e-30:
                    t_eff = 1.0
                else:
                    lag1 = float(np.sum(centered_b[:-1] * centered_b[1:]))
                    denom = var_tot * (float(n_b - 1) / float(n_b))
                    rho1 = float(np.clip(lag1 / max(denom, 1e-30), 0.0, 0.98))
                    t_eff = max(1.0, n_b_kish * ((1.0 - rho1) / (1.0 + rho1)))

            w_batch += w_b
            n_batch += n_b
            cw2_batch += (w_b * w_b) / t_eff

        mu_batch = weighted_sum / w_batch
        css_batch = np.zeros((self.in_c, self.in_c), dtype=np.float64)
        slab_rows = min(row_step, max(1, n_batch))
        slab = np.empty((slab_rows, self.in_c), dtype=np.float64)
        filled = 0
        for acts, norm_sw in zip(clips, norm_sws, strict=True):
            a2d_raw = np.asarray(acts).reshape(-1, self.in_c)
            n_b = int(a2d_raw.shape[0])
            pos = 0
            while pos < n_b:
                take = min(n_b - pos, slab_rows - filled)
                chunk = a2d_raw[pos : pos + take]
                dst = slab[filled : filled + take]
                np.subtract(chunk, mu_batch[None, :], out=dst, casting="unsafe")
                if isinstance(norm_sw, float):
                    dst *= math.sqrt(norm_sw)
                elif norm_sw is not None:
                    dst *= np.sqrt(norm_sw[pos : pos + take])[:, None]
                filled += take
                pos += take
                if filled == slab_rows:
                    css_batch += slab.T @ slab
                    filled = 0
        if filled > 0:
            active_slab = slab[:filled]
            css_batch += active_slab.T @ active_slab
        del slab

        if self.n_tokens == 0:
            self._mean = mu_batch
            self._centered_ss = css_batch
            self.n_tokens = n_batch
            self._w_sum = w_batch
            self._cluster_w2_sum = cw2_batch
            return
        w_a = self._w_sum
        w_total = w_a + w_batch
        delta = mu_batch - self._mean
        weight = (w_a * w_batch) / w_total
        self._centered_ss += css_batch + weight * np.outer(delta, delta)
        self._mean += (w_batch / w_total) * delta
        self.n_tokens += n_batch
        self._w_sum = w_total
        self._cluster_w2_sum += cw2_batch

    def merge(self, other: StreamingHessian) -> None:
        if other.in_c != self.in_c:
            raise ValueError(f"Dimension mismatch: {self.in_c} vs {other.in_c}")
        if other.n_tokens == 0:
            return
        if self.n_tokens == 0:
            self._centered_ss = other._centered_ss.copy()
            self._mean = other._mean.copy()
            self.n_tokens = other.n_tokens
            self._w_sum = other._w_sum
            self._cluster_w2_sum = other._cluster_w2_sum
            return
        w_a, w_b = self._w_sum, other._w_sum
        w_total = w_a + w_b
        delta = other._mean - self._mean
        weight = (w_a * w_b) / w_total
        self._centered_ss += other._centered_ss + weight * np.outer(delta, delta)
        self._mean += (w_b / w_total) * delta
        self.n_tokens += other.n_tokens
        self._w_sum = w_total
        self._cluster_w2_sum += other._cluster_w2_sum

    def kish_n_eff(self) -> float:
        if self.n_tokens == 0 or self._w_sum <= 0.0:
            raise ValueError("StreamingHessian accumulated zero tokens")
        return float((self._w_sum * self._w_sum) / max(self._cluster_w2_sum, 1e-300))

    def mean(self) -> np.ndarray:
        if self.n_tokens == 0 or self._w_sum <= 0.0:
            raise ValueError("StreamingHessian accumulated zero tokens")
        mu = self._mean.copy()
        if not np.all(np.isfinite(mu)):
            raise ValueError("StreamingHessian mean contains non-finite entries")
        return mu

    def covariance(self) -> np.ndarray:
        if self.n_tokens == 0 or self._w_sum <= 0.0:
            raise ValueError("StreamingHessian accumulated zero tokens")
        cov = self._centered_ss / self._w_sum
        cov = 0.5 * (cov + cov.T)
        if not np.all(np.isfinite(cov)):
            raise ValueError("StreamingHessian covariance contains non-finite entries")
        return cov

    def moments(self) -> tuple[np.ndarray, np.ndarray]:
        cov = self.covariance()
        mean = self._mean.copy()
        second_moment = cov + np.outer(mean, mean)
        second_moment = 0.5 * (second_moment + second_moment.T)
        if not (np.all(np.isfinite(second_moment)) and np.all(np.isfinite(mean))):
            raise ValueError("StreamingHessian moments contain non-finite entries")
        return second_moment, mean


def psd_gram_factor(moment: np.ndarray, *, rel_neg_tol: float = 1e-6) -> np.ndarray:
    """Factors a symmetric PSD moment matrix `M` into `X_eff` (`[r, d]`, `r <= d`) with `(1/r) X_eff^T X_eff == M`.

    Enables exact, bounded-RAM (`O(d^2)`) streaming calls into `solve_block_gptq_w4` without retaining
    full `[N_tokens, d]` activation matrices across calibration clips. Fails loudly on non-finite,
    zero-trace, or indefinite matrices.
    """
    m = np.asarray(moment, dtype=np.float64)
    if m.ndim != 2 or m.shape[0] != m.shape[1] or m.shape[0] == 0:
        raise ValueError(f"Expected non-empty square moment matrix, got {m.shape}")
    if not np.all(np.isfinite(m)):
        raise ValueError("Calibration moment matrix contains non-finite entries")
    m = 0.5 * (m + m.T)
    dim = m.shape[0]
    trace = float(np.trace(m))
    if not math.isfinite(trace) or trace <= 0.0:
        raise ValueError(f"Calibration Hessian has zero or non-positive trace: {trace}")
    try:
        chol = np.linalg.cholesky(m)
    except np.linalg.LinAlgError:
        eigvals, eigvecs = np.linalg.eigh(m)
        max_eig = float(eigvals[-1])
        min_eig = float(eigvals[0])
        if not (math.isfinite(max_eig) and max_eig > 0.0):
            raise ValueError(f"Calibration Hessian has zero or non-positive max eigenvalue: {max_eig}") from None
        if min_eig < -rel_neg_tol * max_eig:
            raise ValueError(
                f"Calibration Hessian is indefinite (min_eig={min_eig:.3e}, max_eig={max_eig:.3e})"
            ) from None
        pos = eigvals > (1e-12 * max_eig)
        rank = int(np.sum(pos))
        if rank == 0:
            raise ValueError("Calibration Hessian has zero positive eigenvalues") from None
        return np.sqrt(float(rank)) * (np.sqrt(eigvals[pos])[:, None] * eigvecs[:, pos].T)
    return np.sqrt(float(dim)) * chol.T


def _checked_f16(values: np.ndarray, name: str) -> np.ndarray:
    with np.errstate(over="ignore"):
        narrowed = values.astype(np.float16)
    if not np.isfinite(narrowed).all():
        raise ValueError(f"{name}: non-finite after FP16 conversion")
    return narrowed


def cohere_ane_rmsnorm(x: np.ndarray, gamma: np.ndarray, *, eps_f16: float, guarded: bool) -> np.ndarray:
    """Matches `mil_rmsnorm` in `build_stage_mil_program` (exact peak-guard + lifted FP16 eps parity)."""
    x64 = np.asarray(x, dtype=np.float64)
    if not np.all(np.isfinite(x64)):
        raise ValueError("cohere_ane_rmsnorm received non-finite activations")
    if guarded:
        peak = np.max(np.abs(x64), axis=-1, keepdims=True)
        guard = np.maximum(peak * 0.25, 1.0)
        xs = x64 / guard
    else:
        xs = x64
    ms = np.mean(xs * xs, axis=-1, keepdims=True)
    inv = 1.0 / np.sqrt(ms + float(eps_f16))
    out = (xs * inv * _checked_f16(gamma, "RMSNorm gamma")).astype(np.float32)
    if not np.all(np.isfinite(out)):
        raise ValueError("cohere_ane_rmsnorm produced non-finite output")
    return out


def _silu_np(x: np.ndarray) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    return (x64 / (1.0 + np.exp(-np.clip(x64, -60.0, 60.0)))).astype(np.float32)


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    return (1.0 / (1.0 + np.exp(-np.clip(x64, -60.0, 60.0)))).astype(np.float32)


def _simulate_q8_per_channel(w: np.ndarray) -> np.ndarray:
    """Symmetric per-output-channel INT8 round-trip matching CoreML `linear_quantize_weights` FP16 arithmetic."""
    arr_f32 = np.asarray(w, dtype=np.float32).reshape(w.shape[0], -1)
    if not np.all(np.isfinite(arr_f32)):
        raise ValueError("_simulate_q8_per_channel received non-finite weights")
    w_f16 = arr_f32.astype(np.float16)
    if not np.all(np.isfinite(w_f16)):
        raise ValueError("_simulate_q8_per_channel weights overflowed FP16")
    peaks = np.max(np.abs(w_f16), axis=1, keepdims=True)
    span_f16 = (peaks - (-peaks)).astype(np.float16)
    if not np.all(np.isfinite(span_f16)):
        raise ValueError("_simulate_q8_per_channel symmetric range (max - min) overflowed FP16")
    scales_f16 = (span_f16 / np.float16(254.0)).astype(np.float16)
    nonzero_rows = peaks > np.float16(0.0)
    if np.any(nonzero_rows & (scales_f16 == np.float16(0.0))):
        raise ValueError("_simulate_q8_per_channel collapsed non-zero row scale to FP16 zero")
    with np.errstate(divide="ignore", invalid="ignore"):
        scaled_f16 = np.where(scales_f16 > np.float16(0.0), w_f16 / scales_f16, np.float16(0.0)).astype(np.float16)
    if not np.all(np.isfinite(scaled_f16)):
        raise ValueError("_simulate_q8_per_channel w_f16 / s_f16 overflowed FP16")
    q_codes = np.clip(np.rint(scaled_f16), np.float16(-127.0), np.float16(127.0))
    return (q_codes * scales_f16).astype(np.float32)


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


def _conv2d_3x3_s2_pad1(
    x: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray,
    *,
    depthwise: bool,
) -> np.ndarray:
    """2D 3x3 stride-2 pad-1 convolution on `[C_in, H, W]` matching `CohereSubsampling::run`."""
    c_in, h, w_in = x.shape
    h_out = (h + 1) // 2
    w_out = (w_in + 1) // 2
    need_h = 2 * (h_out - 1) + 3
    need_w = 2 * (w_out - 1) + 3
    pad_b = max(1, need_h - h - 1)
    pad_r = max(1, need_w - w_in - 1)
    xp = np.pad(x.astype(np.float64), ((0, 0), (1, pad_b), (1, pad_r)), mode="constant")
    w64 = np.asarray(weight, dtype=np.float64)
    b64 = np.asarray(bias, dtype=np.float64)

    if depthwise:
        out = np.broadcast_to(b64[:, None, None], (c_in, h_out, w_out)).copy()
        for kh in range(3):
            hs = slice(kh, kh + 2 * h_out, 2)
            for kw in range(3):
                ws = slice(kw, kw + 2 * w_out, 2)
                out += xp[:, hs, ws] * w64[:, 0, kh, kw][:, None, None]
        return out.astype(np.float32)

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
    # Match patches order: (kh, kw, c_in) -> transpose w64 to (c_out, kh, kw, c_in).
    out = (w_mat @ patches + b64[:, None]).reshape(c_out, h_out, w_out)
    return out.astype(np.float32)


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
    from ane_weights.gptq import _project_psd_symmetric, centered_covariance, gptq_bias_correction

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
        use_oas = bool(oas_shrink) and not (mode is GptqMomentMode.CENTERED and has_bias)
        if use_oas and not cov_is_psd:
            cov_raw = _project_psd_symmetric(cov_raw, copy=False)
            cov_is_psd = True
        if mode is GptqMomentMode.CENTERED and has_bias:
            moment = centered_covariance(cov_raw, np.zeros_like(mu))
            mu_for_oas: np.ndarray | None = None
            cov_for_oas: np.ndarray | None = None
        else:
            sm = cov_raw + np.outer(mu, mu)
            moment = 0.5 * (sm + sm.T)
            mu_for_oas = mu
            cov_for_oas = cov_raw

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
                    inv_ms_q_acc = np.zeros(cfg.enc_heads, dtype=np.float64)
                    inv_ms_k_acc = np.zeros(cfg.enc_heads, dtype=np.float64)
                    w_tot_qkv = 0.0
                    wq64 = wq_lifted.astype(np.float64)
                    wk64 = wk_lifted.astype(np.float64)
                    for na, fw_arr in zip(na_clips, fw_att_clips, strict=True):
                        t_len = na.shape[0]
                        na64 = na.astype(np.float64)
                        qp = (na64 @ wq64.T).reshape(t_len, cfg.enc_heads, cfg.enc_head_dim)
                        kp = (na64 @ wk64.T).reshape(t_len, cfg.enc_heads, cfg.enc_head_dim)
                        inv_ms_q_acc += fw_arr @ (1.0 / (np.mean(qp * qp, axis=-1) + eps_f16))
                        inv_ms_k_acc += fw_arr @ (1.0 / (np.mean(kp * kp, axis=-1) + eps_f16))
                        w_tot_qkv += float(np.sum(fw_arr))
                    if w_tot_qkv > 0.0:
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

        ctx_clips: list[np.ndarray] = []
        hess_ao = StreamingHessian(cfg.enc_hidden) if op_tiers[op_ao] is PrecisionTier.W4_LUT else None
        cross_ao = (
            np.zeros((cfg.enc_hidden, cfg.enc_hidden), dtype=np.float64)
            if (hess_ao is not None and use_gptaq)
            else None
        )
        cross_ao_wtot = 0.0
        for idx, (na, fw_arr) in enumerate(zip(na_clips, fw_att_clips, strict=True)):
            ctx = _attn_forward_ctx(na, w_qkv_q, q_norm_w, k_norm_w, f"l{l_idx}")
            ctx_clips.append(ctx)
            if use_gptaq:
                na_t = cohere_ane_rmsnorm(h_teacher[idx], norm_att_w, eps_f16=eps_f16, guarded=guarded)
                ctx_t = _attn_forward_ctx(na_t, qkv_w_f16, q_norm_w, k_norm_w, f"l{l_idx}_t")
                dy_t = _linear(ctx_t, ao_w_f16, ao_b_f16).astype(np.float64)
                if cross_ao is not None:
                    dy_s0 = _linear(ctx, ao_w, ao_b_f16).astype(np.float64)
                    h_diff = h_teacher[idx].astype(np.float64) - h_clips[idx].astype(np.float64)
                    res_err = (dy_t - dy_s0) + 0.20 * h_diff
                    cross_ao += (res_err * fw_arr[:, None]).T @ ctx.astype(np.float64)
                    cross_ao_wtot += float(np.sum(fw_arr))
                h_teacher[idx] = _checked_f16(
                    h_teacher[idx].astype(np.float64) + dy_t, f"l{l_idx}_att_tres"
                ).astype(np.float32)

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
        ctx_all = np.concatenate(ctx_clips, axis=0)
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
        pad = k_sz // 2

        def _conv_mid_forward(
            nc_in: np.ndarray,
            w1: np.ndarray,
            b1: np.ndarray | None,
            tag: str,
            *,
            _pad: int = pad,
            _k_sz: int = k_sz,
            _dw_w64: np.ndarray = dw_w64,
            _dw_b64: np.ndarray = dw_b64,
        ) -> np.ndarray:
            pw1_out = _checked_f16(_linear(nc_in, w1, b1), f"{tag}_pw1").astype(np.float32)
            glu = _checked_f16(
                pw1_out[:, : cfg.enc_hidden].astype(np.float64) * _sigmoid_np(pw1_out[:, cfg.enc_hidden :]),
                f"{tag}_glu",
            ).astype(np.float64)
            padded = np.pad(glu, ((_pad, _pad), (0, 0)), mode="constant")
            t_len = nc_in.shape[0]
            dw_out = np.broadcast_to(_dw_b64[None, :], (t_len, cfg.enc_hidden)).copy()
            for tap in range(_k_sz):
                dw_out += padded[tap : tap + t_len] * _dw_w64[:, 0, tap][None, :]
            dw_f16 = _checked_f16(dw_out, f"{tag}_dw").astype(np.float32)
            return _checked_f16(_silu_np(dw_f16) * inv_pw2_gauge, f"{tag}_z").astype(np.float32)

        z_clips: list[np.ndarray] = []
        hess_pw2 = StreamingHessian(cfg.enc_hidden) if op_tiers[op_pw2] is PrecisionTier.W4_LUT else None
        cross_pw2 = (
            np.zeros((cfg.enc_hidden, cfg.enc_hidden), dtype=np.float64)
            if (hess_pw2 is not None and use_gptaq)
            else None
        )
        cross_pw2_wtot = 0.0
        for idx, (nc, fw_arr) in enumerate(zip(nc_clips, fw_conv_clips, strict=True)):
            z_act = _conv_mid_forward(nc, w_pw1_q, b_pw1_q, f"l{l_idx}")
            z_clips.append(z_act)
            if use_gptaq:
                nc_t = cohere_ane_rmsnorm(h_teacher[idx], norm_conv_w, eps_f16=eps_f16, guarded=guarded)
                z_t = _conv_mid_forward(nc_t, pw1_w_f16, pw1_b_f16, f"l{l_idx}_t")
                dy_t = _linear(z_t, pw2_w_f16, pw2_b_f16).astype(np.float64)
                if cross_pw2 is not None:
                    dy_s0 = _linear(z_act, pw2_w, pw2_b_f16).astype(np.float64)
                    h_diff = h_teacher[idx].astype(np.float64) - h_clips[idx].astype(np.float64)
                    res_err = (dy_t - dy_s0) + 0.20 * h_diff
                    cross_pw2 += (res_err * fw_arr[:, None]).T @ z_act.astype(np.float64)
                    cross_pw2_wtot += float(np.sum(fw_arr))
                h_teacher[idx] = _checked_f16(
                    h_teacher[idx].astype(np.float64) + dy_t, f"l{l_idx}_conv_tres"
                ).astype(np.float32)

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
        gauged_pw2_fp8 = max(float(np.max(np.abs(z_act))) for z_act in z_clips)
        raw_pw2_fp8 = float(gauged_pw2_fp8 * float(PW2_DOWN_GAUGE))
        if op_tiers[op_pw2] is PrecisionTier.Q8_CHANNEL and gauged_pw2_fp8 >= COHERE_Q8_MAX_SAFE_FP8_SCALE:
            raise ValueError(
                f"ANE Q8 MAC law VIOLATED on calibrated {op_pw2}: gauged_fp8_scale={gauged_pw2_fp8:.2f} "
                f">= {COHERE_Q8_MAX_SAFE_FP8_SCALE:g}"
            )
        pw2_f16_mat = pw2_w.astype(np.float16)
        pw2_peaks = np.max(np.abs(pw2_f16_mat), axis=1, keepdims=True)
        pw2_scales = ((pw2_peaks - (-pw2_peaks)).astype(np.float16) / np.float16(254.0)).astype(np.float16)
        with np.errstate(divide="ignore", invalid="ignore"):
            pw2_q_codes = np.where(
                pw2_scales > np.float16(0.0),
                np.clip(np.rint(pw2_f16_mat / pw2_scales), np.float16(-127.0), np.float16(127.0)),
                np.float16(0.0),
            ).astype(np.float32)
        max_pw2_q8_mac = max(float(np.max(np.abs(z_act @ pw2_q_codes.T))) for z_act in z_clips)
        del pw2_f16_mat, pw2_peaks, pw2_scales, pw2_q_codes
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
        del hess_pw2, nc_clips, pw2_moments
        pw2_err_sq = 0.0
        pw2_ref_sq = 0.0
        for idx, (hc, z_act) in enumerate(zip(h_clips, z_clips, strict=True)):
            dy_fp16 = _linear(z_act, pw2_w_f16, pw2_b_f16).astype(np.float64)
            dy_q = _linear(z_act, w_pw2_q, b_pw2_q).astype(np.float64)
            diff_dy = dy_fp16 - dy_q
            h_ref_c = hc.astype(np.float64) + dy_fp16
            pw2_err_sq += float(np.sum(diff_dy * diff_dy))
            pw2_ref_sq += float(np.sum(h_ref_c * h_ref_c))
            h_next = hc.astype(np.float64) + dy_q
            h_clips[idx] = _checked_f16(h_next, f"l{l_idx}_conv_res").astype(np.float32)
        pw2_rel_err = math.sqrt(pw2_err_sq / max(pw2_ref_sq, 1e-30))
        if op_tiers[op_pw2] is PrecisionTier.W4_LUT:
            pw2_w4_rel_act_errors[op_pw2] = pw2_rel_err
        pw2_profile_ops[op_pw2] = {
            "tier": op_tiers[op_pw2].value,
            "gauged_fp8_scale": round(gauged_pw2_fp8, 4),
            "raw_fp8_scale": round(raw_pw2_fp8, 4),
            "max_q8_int8_mac": round(max_pw2_q8_mac, 2),
            "rel_residual_err": round(pw2_rel_err, 6),
        }
        del z_clips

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


def profile_cohere_pw2_fp8_scales(
    weights: Mapping[str, np.ndarray],
    cfg: CohereConfig,
    initial_hidden_states: Sequence[np.ndarray],
    *,
    layer_start: int = 0,
    layer_end: int | None = None,
    use_peak_guard: bool | None = None,
) -> dict[str, object]:
    """Profiles real deployed FP16-reference `pw2` (`silu(dw) / PW2_DOWN_GAUGE`) `fp8_scales` and INT8 MAC peaks."""
    if not initial_hidden_states:
        raise ValueError("profile_cohere_pw2_fp8_scales requires non-empty initial_hidden_states")
    l_hi = cfg.enc_layers if layer_end is None else int(layer_end)
    l_lo = int(layer_start)
    if not (0 <= l_lo <= l_hi <= cfg.enc_layers):
        raise ValueError(f"Invalid layer range [{l_lo}, {l_hi}) for enc_layers={cfg.enc_layers}")

    h_clips: list[np.ndarray] = []
    for idx, h in enumerate(initial_hidden_states):
        arr = np.asarray(h, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] != cfg.enc_hidden:
            raise ValueError(
                f"initial_hidden_states[{idx}] shape {arr.shape} incompatible with enc_hidden={cfg.enc_hidden}"
            )
        h_clips.append(_checked_f16(arr, "encoder input").astype(np.float32))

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

    def _lin(x: np.ndarray, w: np.ndarray, b: np.ndarray | None) -> np.ndarray:
        y = x.astype(np.float32) @ w.astype(np.float32).T
        return y if b is None else (y + b.astype(np.float32)[None, :])

    def _rope(xh: np.ndarray, t_len: int) -> np.ndarray:
        xh_f16 = _checked_f16(xh, "qk_rmsnorm").astype(np.float32)
        c = cos_tab_f32[:, :t_len, :]
        s = sin_tab_f32[:, :t_len, :]
        x1, x2 = xh_f16[:, :, :half_d], xh_f16[:, :, half_d:]
        r1 = _checked_f16(x1 * c - x2 * s, "rope_r1").astype(np.float32)
        r2 = _checked_f16(x2 * c + x1 * s, "rope_r2").astype(np.float32)
        return np.concatenate([r1, r2], axis=-1)

    gauged_scales: dict[str, float] = {}
    raw_scales: dict[str, float] = {}
    max_macs: dict[str, float] = {}
    k_sz = cfg.conv_kernel
    pad = k_sz // 2

    for l_idx in range(l_lo, l_hi):
        p = f"encoder.layers.{l_idx}."
        # 1. FFN1
        n1_w = weights[p + "norm_feed_forward1.weight"]
        gu1_w = _checked_f16(
            np.concatenate(
                [weights[p + "feed_forward1.gate_proj.weight"], weights[p + "feed_forward1.up_proj.weight"]], axis=0
            ),
            f"l{l_idx}_ff1_gu.w",
        ).astype(np.float32)
        gu1_b = _checked_f16(
            np.concatenate(
                [weights[p + "feed_forward1.gate_proj.bias"], weights[p + "feed_forward1.up_proj.bias"]], axis=0
            ),
            f"l{l_idx}_ff1_gu.b",
        ).astype(np.float32)
        d1_w = _checked_f16(
            weights[p + "feed_forward1.down_proj.weight"] * ff_down_weight_scale, f"l{l_idx}_ff1_down.w"
        ).astype(np.float32)
        d1_b = _checked_f16(weights[p + "feed_forward1.down_proj.bias"] * ff_res_scale, f"l{l_idx}_ff1_down.b").astype(
            np.float32
        )
        for idx, hc in enumerate(h_clips):
            n1 = cohere_ane_rmsnorm(hc, n1_w, eps_f16=eps_f16, guarded=guarded)
            gu = _checked_f16(_lin(n1, gu1_w, gu1_b), "ff1_gu").astype(np.float32)
            ug = _checked_f16(gu[:, cfg.enc_ffn :] * inv_swiglu_gauge, "ff1_ug").astype(np.float32)
            mid = _checked_f16(_silu_np(gu[:, : cfg.enc_ffn]) * ug, "ff1_mid").astype(np.float32)
            h_clips[idx] = _checked_f16(hc.astype(np.float64) + _lin(mid, d1_w, d1_b), "ff1_res").astype(np.float32)

        # 2. Self-Attention
        na_w = weights[p + "norm_self_att.weight"]
        w_q = weights[p + "self_attn.linear_q.weight"]
        w_k = weights[p + "self_attn.linear_k.weight"]
        lift = qk_subnormal_lift_scale(w_q, w_k)
        qkv_w = _checked_f16(
            np.concatenate([w_q * lift, w_k * lift, weights[p + "self_attn.linear_v.weight"]], axis=0),
            f"l{l_idx}_qkv.w",
        ).astype(np.float32)
        qn_w = weights[p + "self_attn.q_norm.weight"]
        kn_w = weights[p + "self_attn.k_norm.weight"]
        ao_w = _checked_f16(weights[p + "self_attn.linear_out.weight"] * att_res_scale, f"l{l_idx}_ao.w").astype(
            np.float32
        )
        ao_b = _checked_f16(weights[p + "self_attn.linear_out.bias"] * att_res_scale, f"l{l_idx}_ao.b").astype(
            np.float32
        )
        for idx, hc in enumerate(h_clips):
            na = cohere_ane_rmsnorm(hc, na_w, eps_f16=eps_f16, guarded=guarded)
            t_len = na.shape[0]
            qkv = _checked_f16(_lin(na, qkv_w, None), "qkv").astype(np.float32)
            q = qkv[:, : cfg.enc_hidden].reshape(t_len, cfg.enc_heads, cfg.enc_head_dim).transpose(1, 0, 2)
            k = (
                qkv[:, cfg.enc_hidden : 2 * cfg.enc_hidden]
                .reshape(t_len, cfg.enc_heads, cfg.enc_head_dim)
                .transpose(1, 0, 2)
            )
            v = qkv[:, 2 * cfg.enc_hidden :].reshape(t_len, cfg.enc_heads, cfg.enc_head_dim).transpose(1, 0, 2)
            qh = _rope(cohere_ane_rmsnorm(q, qn_w, eps_f16=eps_f16, guarded=False), t_len)
            kh = _rope(cohere_ane_rmsnorm(k, kn_w, eps_f16=eps_f16, guarded=False), t_len)
            scores = (qh.astype(np.float64) * inv_sqrt_d) @ kh.astype(np.float64).transpose(0, 2, 1)
            scores -= np.max(scores, axis=-1, keepdims=True)
            exp_s = np.exp(scores)
            probs = exp_s / np.sum(exp_s, axis=-1, keepdims=True)
            ctx = _checked_f16(
                (probs @ v.astype(np.float64)).transpose(1, 0, 2).reshape(t_len, cfg.enc_hidden), "ctx"
            ).astype(np.float32)
            h_clips[idx] = _checked_f16(hc.astype(np.float64) + _lin(ctx, ao_w, ao_b), "att_res").astype(np.float32)

        # 3. Conformer Conv + pw2 fp8_scale measurement
        nc_w = weights[p + "norm_conv.weight"]
        pw1_w = _checked_f16(
            weights[p + "conv.pointwise_conv1.weight"].reshape(2 * cfg.enc_hidden, cfg.enc_hidden), f"l{l_idx}_pw1.w"
        ).astype(np.float32)
        pw1_b = _checked_f16(weights[p + "conv.pointwise_conv1.bias"], f"l{l_idx}_pw1.b").astype(np.float32)
        dw_w, dw_b = fold_depthwise_bn(
            weights[p + "conv.depthwise_conv.weight"],
            weights.get(p + "conv.depthwise_conv.bias"),
            weights[p + "conv.batch_norm.weight"],
            weights[p + "conv.batch_norm.bias"],
            weights[p + "conv.batch_norm.running_mean"],
            weights[p + "conv.batch_norm.running_var"],
        )
        dw_w64 = _checked_f16(dw_w, f"l{l_idx}_dw.w").astype(np.float64)
        dw_b64 = _checked_f16(dw_b, f"l{l_idx}_dw.b").astype(np.float64)
        pw2_f16 = _checked_f16(
            weights[p + "conv.pointwise_conv2.weight"].reshape(cfg.enc_hidden, cfg.enc_hidden) * pw2_weight_scale,
            f"l{l_idx}_pw2.w",
        )
        pw2_w = pw2_f16.astype(np.float32)
        pw2_b = _checked_f16(weights[p + "conv.pointwise_conv2.bias"] * conv_res_scale, f"l{l_idx}_pw2.b").astype(
            np.float32
        )
        pw2_peaks = np.max(np.abs(pw2_f16), axis=1, keepdims=True)
        pw2_sc = ((pw2_peaks - (-pw2_peaks)).astype(np.float16) / np.float16(254.0)).astype(np.float16)
        with np.errstate(divide="ignore", invalid="ignore"):
            q_codes = np.where(
                pw2_sc > np.float16(0.0),
                np.clip(np.rint(pw2_f16 / pw2_sc), np.float16(-127.0), np.float16(127.0)),
                np.float16(0.0),
            ).astype(np.float32)

        peak_z = 0.0
        peak_mac = 0.0
        for idx, hc in enumerate(h_clips):
            nc = cohere_ane_rmsnorm(hc, nc_w, eps_f16=eps_f16, guarded=guarded)
            pw1_out = _checked_f16(_lin(nc, pw1_w, pw1_b), "pw1").astype(np.float32)
            glu = _checked_f16(
                pw1_out[:, : cfg.enc_hidden].astype(np.float64) * _sigmoid_np(pw1_out[:, cfg.enc_hidden :]), "glu"
            ).astype(np.float64)
            padded = np.pad(glu, ((pad, pad), (0, 0)), mode="constant")
            t_len = nc.shape[0]
            dw_out = np.broadcast_to(dw_b64[None, :], (t_len, cfg.enc_hidden)).copy()
            for tap in range(k_sz):
                dw_out += padded[tap : tap + t_len] * dw_w64[:, 0, tap][None, :]
            dw_f16 = _checked_f16(dw_out, "dw").astype(np.float32)
            z_act = _checked_f16(_silu_np(dw_f16) * inv_pw2_gauge, "z_pw2").astype(np.float32)
            peak_z = max(peak_z, float(np.max(np.abs(z_act))))
            peak_mac = max(peak_mac, float(np.max(np.abs(z_act @ q_codes.T))))
            h_clips[idx] = _checked_f16(hc.astype(np.float64) + _lin(z_act, pw2_w, pw2_b), "conv_res").astype(
                np.float32
            )
        key = f"{l_idx}.conv.pointwise_conv2"
        gauged_scales[key] = peak_z
        raw_scales[key] = float(peak_z * float(PW2_DOWN_GAUGE))
        max_macs[f"l{l_idx}_pw2"] = peak_mac

        # 4. FFN2
        n2_w = weights[p + "norm_feed_forward2.weight"]
        gu2_w = _checked_f16(
            np.concatenate(
                [weights[p + "feed_forward2.gate_proj.weight"], weights[p + "feed_forward2.up_proj.weight"]], axis=0
            ),
            f"l{l_idx}_ff2_gu.w",
        ).astype(np.float32)
        gu2_b = _checked_f16(
            np.concatenate(
                [weights[p + "feed_forward2.gate_proj.bias"], weights[p + "feed_forward2.up_proj.bias"]], axis=0
            ),
            f"l{l_idx}_ff2_gu.b",
        ).astype(np.float32)
        d2_w = _checked_f16(
            weights[p + "feed_forward2.down_proj.weight"] * ff_down_weight_scale, f"l{l_idx}_ff2_down.w"
        ).astype(np.float32)
        d2_b = _checked_f16(weights[p + "feed_forward2.down_proj.bias"] * ff_res_scale, f"l{l_idx}_ff2_down.b").astype(
            np.float32
        )
        for idx, hc in enumerate(h_clips):
            n2 = cohere_ane_rmsnorm(hc, n2_w, eps_f16=eps_f16, guarded=guarded)
            gu = _checked_f16(_lin(n2, gu2_w, gu2_b), "ff2_gu").astype(np.float32)
            ug = _checked_f16(gu[:, cfg.enc_ffn :] * inv_swiglu_gauge, "ff2_ug").astype(np.float32)
            mid = _checked_f16(_silu_np(gu[:, : cfg.enc_ffn]) * ug, "ff2_mid").astype(np.float32)
            h_clips[idx] = _checked_f16(hc.astype(np.float64) + _lin(mid, d2_w, d2_b), "ff2_res").astype(np.float32)

    return {
        "pw2_down_gauge": float(PW2_DOWN_GAUGE),
        "gauged_fp8_scales": gauged_scales,
        "raw_fp8_scales": raw_scales,
        "max_gauged_fp8_scale": max(gauged_scales.values(), default=0.0),
        "max_raw_fp8_scale": max(raw_scales.values(), default=0.0),
        "max_q8_int8_mac": max(max_macs.values(), default=0.0),
        "op_max_q8_int8_mac": max_macs,
    }


def build_stage_mil_program(
    weights: Mapping[str, np.ndarray],
    cfg: CohereConfig,
    *,
    layer_start: int,
    layer_end: int,
    t_frames: int,
    include_final_norm: bool,
    include_attn_mask: bool = False,
    single_output: bool = False,
    override_linear_ops: Mapping[str, np.ndarray] | None = None,
    override_biases: Mapping[str, np.ndarray] | None = None,
    fold_qnorm_scale: bool = False,
    use_rcp_guard: bool = False,
    use_split: bool = True,
    use_sdpa: bool = False,
) -> object:
    """Builds a CoreML MIL FP16 program for `layers[layer_start:layer_end]` in 4D `[1, C, 1, T]` ANE layout.

    Applies `ane_rmsnorm_exponent_gauge` consistently across the residual stream: when `x` enters scaled by
    `res_scale = cohere_ane_residual_scale(cfg)` (`2.0` on 48L 2.0B, `cfg.residual_stream_scale` on shallower
    configs), every residual-entering
    projection (`ff1_down`, `att_out`, `pw2`, `ff2_down`) is scaled by `res_scale`, lifting `RMSNorm` epsilon from
    `2^-32` into FP16 normal range while `enc_final_norm` automatically normalizes `enc_final` back to the exact
    `O(1)` unscaled gauge.

    Also applies the exact power-of-two `SWIGLU_DOWN_GAUGE` (`16.0`, `inv = 0.0625 = 2^-4`) to both SwiGLU
    subblocks (`ff1` and `ff2`): `u` is pre-scaled by `1 / 16` before `silu(g) * u` and `down_proj.weight` is
    multiplied by `ff_res_scale * 16` (leaving `down_proj.bias * ff_res_scale` unchanged). Because ANE's INT8
    `constexpr_blockwise_shift_scale` conv datapath applies a `2^4 = 16x` input pre-scale before the MAC
    (`4096 * 16 = 65,536 -> FP16 Inf`), any individual activation `|x_j| >= 4096.0` (`2^12`) poisons every
    output channel with `q[i, j] != 0` to `+-Inf` even when `fp8_scales` underestimates peak spikes; this gauge
    keeps `|mid| <= 4094` up to `|silu(g) * u| <= 65,504` (`FP16_MAX`) with zero FP16 mantissa rounding.
    Likewise applies `PW2_DOWN_GAUGE` (`4.0`, `inv = 0.25 = 2^-2`) to Conformer `conv.pointwise_conv2` (`pw2`):
    `silu(dw)` is scaled by `1 / 4` and `pointwise_conv2.weight` by `conv_res_scale * 4` (bias at
    `conv_res_scale`), lifting both ANE Q8 input pre-scale and running INT8 MAC headroom on unprofiled `pw2` by `4x`.
    """
    import coremltools as ct
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types

    if use_sdpa and fold_qnorm_scale:
        raise ValueError(
            "use_sdpa=True already applies 1/sqrt(head_dim) scaling and cannot be combined with fold_qnorm_scale=True"
        )

    res_scale, lifted_eps = ane_rmsnorm_exponent_gauge(cfg.rms_norm_eps, cohere_ane_residual_scale(cfg))
    eps_f16 = np.float16(max(lifted_eps, 9.536743e-7))
    inv_sqrt_d = np.float16(1.0 / math.sqrt(cfg.enc_head_dim))
    inv_swiglu_gauge = np.float16(1.0 / SWIGLU_DOWN_GAUGE)
    inv_pw2_gauge = np.float16(1.0 / PW2_DOWN_GAUGE)
    ff_res_scale = float(cfg.ffn_residual_scale) * float(res_scale)
    ff_down_weight_scale = ff_res_scale * float(SWIGLU_DOWN_GAUGE)
    att_res_scale = float(res_scale)
    conv_res_scale = float(res_scale)
    pw2_weight_scale = conv_res_scale * float(PW2_DOWN_GAUGE)
    cos_tbl, sin_tbl = rope_cos_sin_tables(t_frames, cfg.enc_head_dim, cfg.rope_theta)
    half_d = cfg.enc_head_dim // 2

    use_peak_guard = cfg.enc_layers >= 48
    valid_ops = _expected_encoder_linear_ops(cfg)
    if override_linear_ops is not None:
        unknown_ops = sorted(set(override_linear_ops) - valid_ops)
        if unknown_ops:
            raise ValueError(f"override_linear_ops contains unknown Cohere op(s): {unknown_ops[:5]}")
    if override_biases is not None:
        unknown_biases = sorted(set(override_biases) - valid_ops)
        if unknown_biases:
            raise ValueError(f"override_biases contains unknown Cohere op(s): {unknown_biases[:5]}")

    def resolve_weight_4d(op_name: str, default_w: np.ndarray) -> np.ndarray:
        expected_2d = np.asarray(default_w, dtype=np.float32).reshape(default_w.shape[0], -1)
        if override_linear_ops is not None and op_name in override_linear_ops:
            raw_cand = override_linear_ops[op_name]
            cand = raw_cand if raw_cand.dtype == np.float16 else np.asarray(raw_cand, dtype=np.float32)
            if cand.ndim < 2 or cand.shape[0] != expected_2d.shape[0] or cand.size != expected_2d.size:
                raise ValueError(
                    f"{op_name}: override weight shape {cand.shape} incompatible with expected {expected_2d.shape}"
                )
            if not np.all(np.isfinite(cand)):
                raise ValueError(f"{op_name}: override weight contains non-finite entries")
            w_f16 = (
                cand.reshape(expected_2d.shape)
                if cand.dtype == np.float16
                else cand.reshape(expected_2d.shape).astype(np.float16)
            )
        else:
            w_f16 = expected_2d.astype(np.float16)
        if not np.all(np.isfinite(w_f16)):
            raise ValueError(f"{op_name}: FP16 weight overflowed to non-finite")
        return w_f16[:, :, None, None]

    def resolve_bias_1d(op_name: str, default_b: np.ndarray) -> np.ndarray:
        expected_1d = np.asarray(default_b, dtype=np.float32).reshape(-1)
        if override_biases is not None and op_name in override_biases:
            cand = np.asarray(override_biases[op_name], dtype=np.float32).reshape(-1)
            if cand.shape != expected_1d.shape:
                raise ValueError(
                    f"{op_name}: override bias shape {cand.shape} incompatible with expected {expected_1d.shape}"
                )
            if not np.all(np.isfinite(cand)):
                raise ValueError(f"{op_name}: override bias contains non-finite entries")
            b_f16 = cand.astype(np.float16)
        else:
            b_f16 = expected_1d.astype(np.float16)
        if not np.all(np.isfinite(b_f16)):
            raise ValueError(f"{op_name}: FP16 bias overflowed to non-finite")
        return b_f16

    def mil_rmsnorm(x, gamma_1d: np.ndarray, prefix: str, *, guarded: bool = use_peak_guard):
        if guarded:
            # Peak-guarded scale-invariant RMSNorm: identity when peak <= 4.0, prevents x^2 > FP16_MAX (65,504)
            # on massive activation-sink frames (2.0B L5..L47 sink channels).
            peak = mb.reduce_max(x=mb.abs(x=x, name=f"{prefix}_abs"), axes=[1], keep_dims=True, name=f"{prefix}_peak")
            guard = mb.maximum(
                x=mb.mul(x=peak, y=np.float16(0.25), name=f"{prefix}_p4"), y=np.float16(1.0), name=f"{prefix}_guard"
            )
            if use_rcp_guard:
                inv_guard = mb.real_div(x=np.float16(1.0), y=guard, name=f"{prefix}_rcp_guard")
                xs = mb.mul(x=x, y=inv_guard, name=f"{prefix}_scaled")
            else:
                xs = mb.real_div(x=x, y=guard, name=f"{prefix}_scaled")
        else:
            xs = x
        x2 = mb.mul(x=xs, y=xs, name=f"{prefix}_x2")
        ms = mb.reduce_mean(x=x2, axes=[1], keep_dims=True, name=f"{prefix}_ms")
        ms_eps = mb.add(x=ms, y=eps_f16, name=f"{prefix}_eps")
        inv = mb.rsqrt(x=ms_eps, name=f"{prefix}_rsqrt")
        g = _checked_f16(gamma_1d, prefix).reshape(1, -1, 1, 1)
        normed = mb.mul(x=xs, y=inv, name=f"{prefix}_norm")
        return mb.mul(x=normed, y=g, name=f"{prefix}_out")

    def mil_head_rmsnorm(qh, gamma_hd: np.ndarray, prefix: str):
        q2 = mb.mul(x=qh, y=qh, name=f"{prefix}_q2")
        ms = mb.reduce_mean(x=q2, axes=[2], keep_dims=True, name=f"{prefix}_ms")
        inv = mb.rsqrt(x=mb.add(x=ms, y=eps_f16), name=f"{prefix}_rsqrt")
        g = _checked_f16(gamma_hd, prefix).reshape(1, 1, cfg.enc_head_dim, 1)
        return mb.mul(x=mb.mul(x=qh, y=inv), y=g, name=f"{prefix}_out")

    def mil_rope(qh, prefix: str):
        if use_split:
            q1, q2 = mb.split(x=qh, num_splits=2, axis=2, name=f"{prefix}_split")
        else:
            q1 = mb.slice_by_index(
                x=qh, begin=[0, 0, 0, 0], end=[1, cfg.enc_heads, half_d, t_frames], name=f"{prefix}_1"
            )
            q2 = mb.slice_by_index(
                x=qh, begin=[0, 0, half_d, 0], end=[1, cfg.enc_heads, cfg.enc_head_dim, t_frames], name=f"{prefix}_2"
            )
        r1 = mb.sub(x=mb.mul(x=q1, y=cos_tbl), y=mb.mul(x=q2, y=sin_tbl), name=f"{prefix}_r1")
        r2 = mb.add(x=mb.mul(x=q2, y=cos_tbl), y=mb.mul(x=q1, y=sin_tbl), name=f"{prefix}_r2")
        return mb.concat(values=[r1, r2], axis=2, name=f"{prefix}_rot")

    def build_body(x, attn_mask, valid_mask):
        h = x
        taps: dict[int, object] = {}
        for l_idx in range(layer_start, layer_end):
            p = f"encoder.layers.{l_idx}."
            # 1. Macaron SwiGLU FFN 1 (fused gate+up conv1x1)
            n1 = mil_rmsnorm(h, weights[p + "norm_feed_forward1.weight"], f"l{l_idx}_n1")
            gu1_w = resolve_weight_4d(
                f"l{l_idx}_ff1_gu",
                np.concatenate(
                    [weights[p + "feed_forward1.gate_proj.weight"], weights[p + "feed_forward1.up_proj.weight"]],
                    axis=0,
                ),
            )
            gu1_b = resolve_bias_1d(
                f"l{l_idx}_ff1_gu",
                np.concatenate(
                    [weights[p + "feed_forward1.gate_proj.bias"], weights[p + "feed_forward1.up_proj.bias"]], axis=0
                ),
            )
            gu1 = mb.conv(x=n1, weight=gu1_w, bias=gu1_b, name=f"l{l_idx}_ff1_gu")
            if use_split:
                g1, u1 = mb.split(x=gu1, num_splits=2, axis=1, name=f"l{l_idx}_ff1_split")
            else:
                g1 = mb.slice_by_index(x=gu1, begin=[0, 0, 0, 0], end=[1, cfg.enc_ffn, 1, t_frames])
                u1 = mb.slice_by_index(x=gu1, begin=[0, cfg.enc_ffn, 0, 0], end=[1, 2 * cfg.enc_ffn, 1, t_frames])
            mid1 = mb.mul(
                x=mb.silu(x=g1),
                y=mb.mul(x=u1, y=inv_swiglu_gauge, name=f"l{l_idx}_ff1_u_gauge"),
                name=f"l{l_idx}_ff1_mid",
            )
            d1 = mb.conv(
                x=mid1,
                weight=resolve_weight_4d(
                    f"l{l_idx}_ff1_down", weights[p + "feed_forward1.down_proj.weight"] * ff_down_weight_scale
                ),
                bias=resolve_bias_1d(f"l{l_idx}_ff1_down", weights[p + "feed_forward1.down_proj.bias"] * ff_res_scale),
                name=f"l{l_idx}_ff1_down",
            )
            h = mb.add(x=h, y=d1, name=f"l{l_idx}_res1")

            # 2. QK-RMSNorm + 1D RoPE Multi-Head Self-Attention (fused QKV conv1x1 + exact <=16x Q/K subnormal lift)
            na = mil_rmsnorm(h, weights[p + "norm_self_att.weight"], f"l{l_idx}_na")
            w_q = weights[p + "self_attn.linear_q.weight"]
            w_k = weights[p + "self_attn.linear_k.weight"]
            qk_lift = qk_subnormal_lift_scale(w_q, w_k)
            qkv_w = resolve_weight_4d(
                f"l{l_idx}_qkv",
                np.concatenate(
                    [
                        w_q * qk_lift,
                        w_k * qk_lift,
                        weights[p + "self_attn.linear_v.weight"],
                    ],
                    axis=0,
                ),
            )
            qkv = mb.conv(x=na, weight=qkv_w, name=f"l{l_idx}_qkv")
            if use_split:
                q, k, v = mb.split(x=qkv, num_splits=3, axis=1, name=f"l{l_idx}_qkv_split")
            else:
                q = mb.slice_by_index(x=qkv, begin=[0, 0, 0, 0], end=[1, cfg.enc_hidden, 1, t_frames])
                k = mb.slice_by_index(x=qkv, begin=[0, cfg.enc_hidden, 0, 0], end=[1, 2 * cfg.enc_hidden, 1, t_frames])
                v = mb.slice_by_index(
                    x=qkv, begin=[0, 2 * cfg.enc_hidden, 0, 0], end=[1, 3 * cfg.enc_hidden, 1, t_frames]
                )
            q_norm_w = weights[p + "self_attn.q_norm.weight"]
            if fold_qnorm_scale:
                q_norm_w = (np.asarray(q_norm_w, dtype=np.float64) * float(inv_sqrt_d)).astype(np.float32)
            qh = mil_rope(
                mil_head_rmsnorm(
                    mb.reshape(x=q, shape=[1, cfg.enc_heads, cfg.enc_head_dim, t_frames]),
                    q_norm_w,
                    f"l{l_idx}_qn",
                ),
                f"l{l_idx}_qr",
            )
            kh = mil_rope(
                mil_head_rmsnorm(
                    mb.reshape(x=k, shape=[1, cfg.enc_heads, cfg.enc_head_dim, t_frames]),
                    weights[p + "self_attn.k_norm.weight"],
                    f"l{l_idx}_kn",
                ),
                f"l{l_idx}_kr",
            )
            vh = mb.reshape(x=v, shape=[1, cfg.enc_heads, cfg.enc_head_dim, t_frames])
            if use_sdpa:
                # Experimental opt-in only: on real 16L Cohere 2.0B masked inputs (t32_masked_24, sink ch=1276 ~11,312),
                # iOS 18 scaled_dot_product_attention diverges on ANE vs CPU (max=232.0, p99=0.2798 vs 0.0067 on CPU)
                # and adds zero net op reduction after the 4 layout transposes. Keep default False.
                q_sdpa = mb.transpose(x=qh, perm=[0, 1, 3, 2], name=f"l{l_idx}_q_sdpa")
                k_sdpa = mb.transpose(x=kh, perm=[0, 1, 3, 2], name=f"l{l_idx}_k_sdpa")
                v_sdpa = mb.transpose(x=vh, perm=[0, 1, 3, 2], name=f"l{l_idx}_v_sdpa")
                if attn_mask is not None:
                    ctx_sdpa = mb.scaled_dot_product_attention(
                        query=q_sdpa, key=k_sdpa, value=v_sdpa, attn_mask=attn_mask, name=f"l{l_idx}_sdpa"
                    )
                else:
                    ctx_sdpa = mb.scaled_dot_product_attention(
                        query=q_sdpa, key=k_sdpa, value=v_sdpa, name=f"l{l_idx}_sdpa"
                    )
                ctx = mb.transpose(x=ctx_sdpa, perm=[0, 1, 3, 2], name=f"l{l_idx}_ctx")
            else:
                qh_attn = qh if fold_qnorm_scale else mb.mul(x=qh, y=inv_sqrt_d)
                scores = mb.matmul(x=qh_attn, y=kh, transpose_x=True, name=f"l{l_idx}_scores_raw")
                if attn_mask is not None:
                    scores = mb.add(x=scores, y=attn_mask, name=f"l{l_idx}_scores")
                probs = mb.softmax(x=scores, axis=-1, name=f"l{l_idx}_probs")
                ctx = mb.matmul(x=vh, y=probs, transpose_y=True, name=f"l{l_idx}_ctx")
            ctx_flat = mb.reshape(x=ctx, shape=[1, cfg.enc_hidden, 1, t_frames])
            ao = mb.conv(
                x=ctx_flat,
                weight=resolve_weight_4d(
                    f"l{l_idx}_att_out", weights[p + "self_attn.linear_out.weight"] * att_res_scale
                ),
                bias=resolve_bias_1d(f"l{l_idx}_att_out", weights[p + "self_attn.linear_out.bias"] * att_res_scale),
                name=f"l{l_idx}_att_out",
            )
            h = mb.add(x=h, y=ao, name=f"l{l_idx}_res2")

            # 3. Conformer GLU + BN-Folded Depthwise Conv
            nc = mil_rmsnorm(h, weights[p + "norm_conv.weight"], f"l{l_idx}_nc")
            pw1 = mb.conv(
                x=nc,
                weight=resolve_weight_4d(f"l{l_idx}_pw1", weights[p + "conv.pointwise_conv1.weight"]),
                bias=resolve_bias_1d(f"l{l_idx}_pw1", weights[p + "conv.pointwise_conv1.bias"]),
                name=f"l{l_idx}_pw1",
            )
            if use_split:
                pw1_a, pw1_b = mb.split(x=pw1, num_splits=2, axis=1, name=f"l{l_idx}_pw1_split")
            else:
                pw1_a = mb.slice_by_index(x=pw1, begin=[0, 0, 0, 0], end=[1, cfg.enc_hidden, 1, t_frames])
                pw1_b = mb.slice_by_index(
                    x=pw1, begin=[0, cfg.enc_hidden, 0, 0], end=[1, 2 * cfg.enc_hidden, 1, t_frames]
                )
            glu = mb.mul(x=mb.mul(x=pw1_a, y=mb.sigmoid(x=pw1_b)), y=valid_mask)
            dw_w, dw_b = fold_depthwise_bn(
                weights[p + "conv.depthwise_conv.weight"],
                weights.get(p + "conv.depthwise_conv.bias"),
                weights[p + "conv.batch_norm.weight"],
                weights[p + "conv.batch_norm.bias"],
                weights[p + "conv.batch_norm.running_mean"],
                weights[p + "conv.batch_norm.running_var"],
            )
            pad = cfg.conv_kernel // 2
            dw = mb.conv(
                x=glu,
                weight=_checked_f16(dw_w, "depthwise weight")[:, :, None, :],
                bias=_checked_f16(dw_b, "depthwise bias"),
                pad_type="custom",
                pad=[0, 0, pad, pad],
                groups=cfg.enc_hidden,
                name=f"l{l_idx}_dw",
            )
            pw2_silu = mb.silu(x=dw, name=f"l{l_idx}_pw2_silu")
            pw2_in = mb.mul(x=pw2_silu, y=inv_pw2_gauge, name=f"l{l_idx}_pw2_gauge")
            pw2 = mb.conv(
                x=pw2_in,
                weight=resolve_weight_4d(
                    f"l{l_idx}_pw2", weights[p + "conv.pointwise_conv2.weight"] * pw2_weight_scale
                ),
                bias=resolve_bias_1d(f"l{l_idx}_pw2", weights[p + "conv.pointwise_conv2.bias"] * conv_res_scale),
                name=f"l{l_idx}_pw2",
            )
            h = mb.add(x=h, y=pw2, name=f"l{l_idx}_res3")

            # 4. Macaron SwiGLU FFN 2 (fused gate+up conv1x1)
            n2 = mil_rmsnorm(h, weights[p + "norm_feed_forward2.weight"], f"l{l_idx}_n2")
            gu2_w = resolve_weight_4d(
                f"l{l_idx}_ff2_gu",
                np.concatenate(
                    [weights[p + "feed_forward2.gate_proj.weight"], weights[p + "feed_forward2.up_proj.weight"]],
                    axis=0,
                ),
            )
            gu2_b = resolve_bias_1d(
                f"l{l_idx}_ff2_gu",
                np.concatenate(
                    [weights[p + "feed_forward2.gate_proj.bias"], weights[p + "feed_forward2.up_proj.bias"]], axis=0
                ),
            )
            gu2 = mb.conv(x=n2, weight=gu2_w, bias=gu2_b, name=f"l{l_idx}_ff2_gu")
            if use_split:
                g2, u2 = mb.split(x=gu2, num_splits=2, axis=1, name=f"l{l_idx}_ff2_split")
            else:
                g2 = mb.slice_by_index(x=gu2, begin=[0, 0, 0, 0], end=[1, cfg.enc_ffn, 1, t_frames])
                u2 = mb.slice_by_index(x=gu2, begin=[0, cfg.enc_ffn, 0, 0], end=[1, 2 * cfg.enc_ffn, 1, t_frames])
            mid2 = mb.mul(
                x=mb.silu(x=g2),
                y=mb.mul(x=u2, y=inv_swiglu_gauge, name=f"l{l_idx}_ff2_u_gauge"),
                name=f"l{l_idx}_ff2_mid",
            )
            d2 = mb.conv(
                x=mid2,
                weight=resolve_weight_4d(
                    f"l{l_idx}_ff2_down", weights[p + "feed_forward2.down_proj.weight"] * ff_down_weight_scale
                ),
                bias=resolve_bias_1d(f"l{l_idx}_ff2_down", weights[p + "feed_forward2.down_proj.bias"] * ff_res_scale),
                name=f"l{l_idx}_ff2_down",
            )
            h = mb.add(x=h, y=d2, name=f"l{l_idx}_out")
            taps[l_idx + 1] = h

        if include_final_norm:
            h = mil_rmsnorm(h, weights["encoder.final_norm.weight"], "enc_final_norm")
            h = mb.mul(x=h, y=valid_mask, name="enc_final_masked")
        if cfg.ctc_layer in taps and not include_final_norm and not single_output:
            return mb.identity(x=taps[cfg.ctc_layer], name="h_ctc"), mb.identity(x=h, name="h_wb")
        return mb.identity(x=h, name="enc_final")

    if include_attn_mask:
        @mb.program(
            input_specs=[
                mb.TensorSpec(shape=(1, cfg.enc_hidden, 1, t_frames), dtype=types.fp16),
                mb.TensorSpec(shape=(1, 1, 1, t_frames), dtype=types.fp16),
                mb.TensorSpec(shape=(1, 1, 1, t_frames), dtype=types.fp16),
            ],
            opset_version=ct.target.iOS18,
        )
        def prog_masked(x, attn_mask, valid_mask):
            return build_body(x, attn_mask, valid_mask)

        prog_obj = prog_masked
    else:
        @mb.program(
            input_specs=[
                mb.TensorSpec(shape=(1, cfg.enc_hidden, 1, t_frames), dtype=types.fp16),
                mb.TensorSpec(shape=(1, 1, 1, t_frames), dtype=types.fp16),
            ],
            opset_version=ct.target.iOS18,
        )
        def prog_unmasked(x, valid_mask):
            return build_body(x, None, valid_mask)

        prog_obj = prog_unmasked

    return ct.convert(
        prog_obj,
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.iOS18,
        skip_model_load=True,
    )


def audit_compressed_encoder_mil(
    mlmodel,
    cfg: CohereConfig,
    *,
    layer_start: int = 0,
    layer_end: int | None = None,
) -> dict[str, object]:
    """Fail-closed audit asserting zero non-layer constants (`mul_*_y`, `cos_tbl`, `sin_tbl`, `l*_dw`) are quantized.

    Every `constexpr_*` weight producer in the compressed MIL program must exclusively feed the `weight` input
    of an allowlisted encoder linear conv op `l{i}_{suffix}` in `[layer_start, layer_end)`.
    """
    hi = cfg.enc_layers if layer_end is None else layer_end
    allowed_linear_ops = frozenset(
        f"l{i}_{suffix}"
        for i in range(layer_start, hi)
        for suffix in COHERE_ENCODER_MIL_LINEAR_SUFFIXES
    )
    ops = list(mlmodel._mil_program.functions["main"].operations)
    violations: list[str] = []
    quantized_linear_producers: dict[str, str] = {}

    for op in ops:
        if not op.op_type.startswith("constexpr_"):
            continue
        out_vars = list(op.outputs)
        names_to_check = [n for n in (op.name, *(v.name for v in out_vars)) if n]
        for nm in names_to_check:
            lower = nm.lower()
            if "cos_tbl" in lower or "sin_tbl" in lower or (lower.startswith("mul_") and "_y" in lower):
                violations.append(
                    f"non-layer constant {nm!r} quantized via {op.op_type}"
                )
        children_seen = 0
        for out_var in out_vars:
            for child in out_var.child_ops:
                children_seen += 1
                is_allowed_weight = (
                    child.op_type == "conv"
                    and child.name in allowed_linear_ops
                    and child.inputs.get("weight") is out_var
                )
                if not is_allowed_weight:
                    violations.append(
                        f"{op.op_type}({op.name or out_var.name}) feeds non-allowlisted consumer "
                        f"{child.op_type}({child.name!r})"
                    )
                else:
                    quantized_linear_producers[str(child.name)] = str(op.op_type)
        if children_seen == 0:
            violations.append(f"dangling {op.op_type}({op.name!r}) with zero consumers")

    for op in ops:
        if op.op_type == "conv" and op.name and op.name.endswith("_dw"):
            w_op = op.inputs["weight"].op
            if w_op is None or w_op.op_type != "const":
                violations.append(
                    f"depthwise conv {op.name} weight must remain FP16 const, got "
                    f"{w_op.op_type if w_op is not None else None!r}"
                )

    if violations:
        raise ValueError(
            "Compressed MIL non-layer quantization audit FAILED: " + "; ".join(violations[:8])
        )

    return {
        "layer_start": layer_start,
        "layer_end": hi,
        "quantized_linear_ops": len(quantized_linear_producers),
        "quantized_non_layer_ops": 0,
        "op_producers": quantized_linear_producers,
    }


def extract_compressed_q4_luts(mlmodel) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Extracts exact `(lut_mat [G, 16], idx_mat [G, R*C])` pairs from compressed Q4 ops for reuse across buckets."""
    luts: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for op in mlmodel._mil_program.functions["main"].operations:
        if op.op_type == "conv" and op.name:
            wp = op.inputs["weight"].op
            if wp is not None and wp.op_type == "constexpr_lut_to_dense":
                lut = wp.inputs["lut"].val
                idx = wp.inputs["indices"].val
                n_g = int(lut.shape[0])
                luts[str(op.name)] = (
                    np.ascontiguousarray(lut.reshape(n_g, 16)),
                    np.ascontiguousarray(idx.reshape(n_g, -1).astype(np.uint8)),
                )
    return luts


def _make_replay_q4_lut_fn(op_name: str, lut_mat: np.ndarray, idx_mat: np.ndarray):
    cursor = [0]
    n_groups = int(lut_mat.shape[0])

    def _replay(group_weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        g = cursor[0]
        if g >= n_groups:
            raise ValueError(f"Cached Q4 LUT replay exhausted for {op_name}: group {g} >= {n_groups}")
        if group_weight.size != idx_mat.shape[1]:
            raise ValueError(
                f"Cached Q4 LUT size mismatch for {op_name} group {g}: "
                f"got {group_weight.size}, expected {idx_mat.shape[1]}"
            )
        cursor[0] = g + 1
        return lut_mat[g], idx_mat[g]

    return _replay


def compress_cohere_encoder(
    mlmodel,
    cfg: CohereConfig,
    precision: str,
    *,
    layer_start: int = 0,
    layer_end: int | None = None,
    q8_protected_ops: set[str] | None = None,
    fp16_protected_ops: set[str] | None = None,
    pre_palettized_ops: set[str] | None = None,
    cached_q4_luts: Mapping[str, tuple[np.ndarray, np.ndarray]] | None = None,
):
    """Applies W4 group-32 palettization to general body ops, Q8 to low-activation protected ops, and FP16 to
    high-activation ops (`fp8_scale >= 150`) so ANE INT8 convs obey both the `|x_j| < 4096.0` (`2^12`, 16x
    pre-scale) per-element input ceiling and the `+-32,768` (`x127` pre-scale) MAC accumulator limit.

    Uses `global_config=None` with an explicit allowlist of stage linear conv ops (`l{i}_{suffix}`) so non-layer
    constants — including RoPE `cos_tbl`/`sin_tbl` (`mul_*_y_0`), depthwise convs (`l{i}_dw`), and RMSNorm gammas —
    always remain untouched FP16 `const` tensors, verified fail-closed by `audit_compressed_encoder_mil`.

    When `pre_palettized_ops` is provided (from `--gptq-w4`), those ops extract their exact zero-loss 16-entry
    FP16 LUTs directly via `_exact_q4_lut_fn` rather than re-running activation-blind k-means.

    NOTE: `enable_per_channel_scale=False` is mandatory on CoreML iOS18/macOS15 because enabling it emits
    chained `constexpr_blockwise_shift_scale` ops that fall back 100% to CPU (7.9x slower, 3x larger).
    """
    import coremltools as ct

    hi = cfg.enc_layers if layer_end is None else layer_end
    stage_linear_ops: tuple[str, ...] = tuple(
        f"l{i}_{suffix}"
        for i in range(layer_start, hi)
        for suffix in COHERE_ENCODER_MIL_LINEAR_SUFFIXES
    )
    dw_op_names = frozenset(f"l{i}_dw" for i in range(layer_start, hi))
    valid_all_linear_ops = _expected_encoder_linear_ops(cfg)
    fp16_ops = set(fp16_protected_ops) if fp16_protected_ops is not None else set()
    q8_ops_raw = set(q8_protected_ops) if q8_protected_ops is not None else set()
    pre_pal_ops = set(pre_palettized_ops) if pre_palettized_ops is not None else set()

    if precision == "q8":
        if pre_pal_ops:
            raise ValueError("pre_palettized_ops is only valid when precision='q4'")
        unknown_ops = sorted(fp16_ops - valid_all_linear_ops)
        if unknown_ops:
            raise ValueError(f"fp16_protected_ops contains unknown Cohere linear op(s): {unknown_ops[:5]}")
        q8_op_cfg = ct.optimize.coreml.OpLinearQuantizerConfig(
            mode="linear_symmetric",
            dtype="int8",
            granularity="per_channel",
            weight_threshold=2048,
        )
        q8_configs: dict[str, object] = {
            op_name: q8_op_cfg for op_name in stage_linear_ops if op_name not in fp16_ops
        }
        if q8_configs:
            q_cfg = ct.optimize.coreml.OptimizationConfig(
                global_config=None,
                op_name_configs=q8_configs,
            )
            compressed = ct.optimize.coreml.linear_quantize_weights(mlmodel, config=q_cfg)
        else:
            compressed = mlmodel
        audit_compressed_encoder_mil(compressed, cfg, layer_start=layer_start, layer_end=hi)
        return compressed

    if precision == "q4":
        q8_ops = q8_ops_raw - fp16_ops
        if pre_pal_ops:
            collision = sorted(pre_pal_ops & (fp16_ops | q8_ops | dw_op_names))
            if collision:
                raise ValueError(
                    f"pre_palettized_ops collides with protected/dw ops: {collision[:5]}"
                )
        unknown_ops = sorted((fp16_ops | q8_ops_raw | pre_pal_ops) - valid_all_linear_ops)
        if unknown_ops:
            raise ValueError(f"Protected/pre-palettized ops contain unknown Cohere linear op(s): {unknown_ops[:5]}")
        kmeans_cfg = ct.optimize.coreml.OpPalettizerConfig(
            nbits=4,
            mode="kmeans",
            granularity="per_grouped_channel",
            group_size=32,
            enable_per_channel_scale=False,
            num_kmeans_workers=min(os.cpu_count() or 4, 8),
            weight_threshold=2048,
        )
        custom_cfg = ct.optimize.coreml.OpPalettizerConfig(
            mode="custom",
            lut_function=_exact_q4_lut_fn,
            granularity="per_grouped_channel",
            group_size=32,
            enable_per_channel_scale=False,
            weight_threshold=2048,
        )
        pal_configs: dict[str, object] = {}
        for op_name in stage_linear_ops:
            if op_name in fp16_ops or op_name in q8_ops:
                continue
            if cached_q4_luts is not None and op_name in cached_q4_luts:
                lm, im = cached_q4_luts[op_name]
                pal_configs[op_name] = ct.optimize.coreml.OpPalettizerConfig(
                    mode="custom",
                    lut_function=_make_replay_q4_lut_fn(op_name, lm, im),
                    granularity="per_grouped_channel",
                    group_size=32,
                    enable_per_channel_scale=False,
                    weight_threshold=2048,
                )
            else:
                pal_configs[op_name] = custom_cfg if op_name in pre_pal_ops else kmeans_cfg
        if pal_configs:
            pal_cfg = ct.optimize.coreml.OptimizationConfig(
                global_config=None,
                op_name_configs=pal_configs,
            )
            # CoreMLTools' palettize_weights.__del__ closes its class-level `_compress_pool` without
            # clearing it, causing subsequent passes in the same process to fail with "Pool not running".
            # Reset only a non-running pool before invoking palettize_weights (never clear a live pool
            # afterwards, because CoreMLTools registers an atexit callback calling `_compress_pool.terminate()`).
            from multiprocessing import pool as _mp_pool

            from coremltools.optimize.coreml._quantization_passes import palettize_weights as _pw

            stale_pool = getattr(_pw, "_compress_pool", None)
            if stale_pool is not None and getattr(stale_pool, "_state", None) != _mp_pool.RUN:
                stale_pool.terminate()
                stale_pool.join()
                _pw._compress_pool = None
            palettized = ct.optimize.coreml.palettize_weights(mlmodel, config=pal_cfg)
        else:
            palettized = mlmodel
        q8_promote = {
            op_name: ct.optimize.coreml.OpLinearQuantizerConfig(
                mode="linear_symmetric",
                dtype="int8",
                granularity="per_channel",
                weight_threshold=2048,
            )
            for op_name in stage_linear_ops
            if op_name in q8_ops
        }
        if q8_promote:
            q8_cfg = ct.optimize.coreml.OptimizationConfig(global_config=None, op_name_configs=q8_promote)
            compressed = ct.optimize.coreml.linear_quantize_weights(palettized, config=q8_cfg)
        else:
            compressed = palettized
        audit_compressed_encoder_mil(compressed, cfg, layer_start=layer_start, layer_end=hi)
        return compressed

    raise ValueError(f"Unsupported precision {precision!r}")


def inspect_compute_plan(mlmodelc_dir: Path, *, function_name: str | None = None) -> dict[str, object]:
    # CoreML Python MLComputePlan exposes functions by name on multi-function models when loaded with default config,
    # and we verify exact function placement via Swift/CoreML MLModelConfiguration.functionName when specified.
    if function_name is not None:
        swift_src = (
            "import CoreML\nimport Foundation\n"
            f"let url = URL(fileURLWithPath: {json.dumps(str(mlmodelc_dir))})\n"
            "let cfg = MLModelConfiguration()\n"
            "cfg.computeUnits = .cpuAndNeuralEngine\n"
            f"cfg.functionName = {json.dumps(function_name)}\n"
            "let plan = try await MLComputePlan.load(contentsOf: url, configuration: cfg)\n"
            f"guard case let .program(prog) = plan.modelStructure,\n"
            f"      let fn = prog.functions[{json.dumps(function_name)}] else {{\n"
            '  fputs("Missing function in compiled model\\n", stderr)\n'
            "  exit(1)\n"
            "}\n"
            "var total = 0, ane = 0, cpu = 0, gpu = 0\n"
            "var nonAne: [(String, String)] = []\n"
            "func walk(_ block: MLModelStructure.Program.Block) {\n"
            "  for op in block.operations {\n"
            "    let name = op.operatorName\n"
            '    let kind = name.split(separator: ".").last.map(String.init) ?? name\n'
            "    let u = plan.deviceUsage(for: op)\n"
            '    if u == nil && kind != "const" && !kind.hasPrefix("constexpr_") {\n'
            '      fputs("Missing compute placement for \\(name)\\n", stderr)\n'
            "      exit(1)\n"
            "    }\n"
            "    if let u = u {\n"
            "      total += 1\n"
            "      switch u.preferred {\n"
            "      case .neuralEngine: ane += 1\n"
            "      case .cpu:\n"
            "        cpu += 1\n"
            '        nonAne.append(("CPU", name))\n'
            "      case .gpu:\n"
            "        gpu += 1\n"
            '        nonAne.append(("GPU", name))\n'
            "      @unknown default:\n"
            '        fputs("Unknown compute placement for \\(name)\\n", stderr)\n'
            "        exit(1)\n"
            "      }\n"
            "    }\n"
            "    for sub in op.blocks {\n"
            "      walk(sub)\n"
            "    }\n"
            "  }\n"
            "}\n"
            "walk(fn.block)\n"
            "for (dev, opName) in nonAne {\n"
            '  print("NON_ANE\\t\\(dev)\\t\\(opName)")\n'
            "}\n"
            'print("TOTAL\\t\\(total)\\t\\(ane)\\t\\(cpu)\\t\\(gpu)")\n'
        )
        with tempfile.TemporaryDirectory(prefix="cohere_mf_plan_") as td:
            sf = Path(td) / "plan.swift"
            sf.write_text(swift_src, encoding="utf-8")
            proc = subprocess.run(["swift", str(sf)], capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            detail = proc.stderr.strip() or proc.stdout.strip() or f"exit code {proc.returncode}"
            raise RuntimeError(f"MultiFunction compute placement failed for {function_name}: {detail}")
        total = ane = cpu = gpu = 0
        non_ane_ops: list[dict[str, str]] = []
        found_total = False
        for line in proc.stdout.strip().splitlines():
            cols = line.split("\t")
            if cols[0] == "NON_ANE" and len(cols) >= 3:
                non_ane_ops.append({"op": cols[2], "device": cols[1]})
            elif cols[0] == "TOTAL" and len(cols) == 5:
                total, ane, cpu, gpu = (int(x) for x in cols[1:5])
                found_total = True
        if not found_total or not total:
            raise RuntimeError(f"No compute placement evidence for compiled model function {function_name}")
        return {"total_ops": total, "ane_ops": ane, "cpu_ops": cpu, "gpu_ops": gpu, "non_ane_ops": non_ane_ops}

    import coremltools as ct

    plan = ct.models.compute_plan.MLComputePlan.load_from_path(
        str(mlmodelc_dir),
        compute_units=ct.ComputeUnit.CPU_AND_NE,
    )
    program = plan.model_structure.program
    stats: dict[str, object] = {"total_ops": 0, "ane_ops": 0, "cpu_ops": 0, "gpu_ops": 0, "non_ane_ops": []}

    def walk(block) -> None:
        for op in block.operations:
            usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
            kind = op.operator_name.rsplit(".", 1)[-1]
            if usage is None and kind != "const" and not kind.startswith("constexpr_"):
                raise RuntimeError(f"Missing compute placement for {op.operator_name}")
            if usage is not None:
                stats["total_ops"] = int(stats["total_ops"]) + 1
                dev = type(usage.preferred_compute_device).__name__
                if dev == "MLNeuralEngineComputeDevice":
                    stats["ane_ops"] = int(stats["ane_ops"]) + 1
                elif dev == "MLCPUComputeDevice":
                    stats["cpu_ops"] = int(stats["cpu_ops"]) + 1
                    stats["non_ane_ops"].append({"op": op.operator_name, "device": "CPU"})
                elif dev == "MLGPUComputeDevice":
                    stats["gpu_ops"] = int(stats["gpu_ops"]) + 1
                    stats["non_ane_ops"].append({"op": op.operator_name, "device": "GPU"})
                else:
                    raise RuntimeError(f"Unknown compute placement for {op.operator_name}: {dev}")
            for sub in getattr(op, "blocks", ()):
                walk(sub)

    walk(program.functions["main"].block)
    if not stats["total_ops"]:
        raise RuntimeError("No compute placement evidence for compiled model")
    return stats


def inspect_compute_plans_batch(targets: Sequence[tuple[Path, str | None]]) -> list[dict[str, object]]:
    """Checks MLComputePlan placement for multiple targets, batching multifunction checks into one `swift` run."""
    if not targets:
        return []
    if len(targets) == 1 or all(fn_name is None for _, fn_name in targets):
        return [inspect_compute_plan(path, function_name=fn_name) for path, fn_name in targets]

    entries_swift = ",\n".join(
        f"  ({json.dumps(str(path))}, {json.dumps(fn_name) if fn_name is not None else 'nil'})"
        for path, fn_name in targets
    )
    swift_src = (
        "import CoreML\nimport Foundation\n"
        f"let targets: [(String, String?)] = [\n{entries_swift}\n]\n"
        "for (idx, item) in targets.enumerated() {\n"
        "  let url = URL(fileURLWithPath: item.0)\n"
        "  let cfg = MLModelConfiguration()\n"
        "  cfg.computeUnits = .cpuAndNeuralEngine\n"
        "  if let fnName = item.1 { cfg.functionName = fnName }\n"
        "  let plan = try await MLComputePlan.load(contentsOf: url, configuration: cfg)\n"
        '  let fnKey = item.1 ?? "main"\n'
        "  guard case let .program(prog) = plan.modelStructure,\n"
        "        let fn = prog.functions[fnKey] else {\n"
        '    fputs("Missing function \\(fnKey) in \\(item.0)\\n", stderr)\n'
        "    exit(1)\n"
        "  }\n"
        "  var total = 0, ane = 0, cpu = 0, gpu = 0\n"
        "  var nonAne: [(String, String)] = []\n"
        "  func walk(_ block: MLModelStructure.Program.Block) {\n"
        "    for op in block.operations {\n"
        "      let name = op.operatorName\n"
        '      let kind = name.split(separator: ".").last.map(String.init) ?? name\n'
        "      let u = plan.deviceUsage(for: op)\n"
        '      if u == nil && kind != "const" && !kind.hasPrefix("constexpr_") {\n'
        '        fputs("Missing compute placement for \\(name)\\n", stderr)\n'
        "        exit(1)\n"
        "      }\n"
        "      if let u = u {\n"
        "        total += 1\n"
        "        switch u.preferred {\n"
        "        case .neuralEngine: ane += 1\n"
        "        case .cpu:\n"
        "          cpu += 1\n"
        '          nonAne.append(("CPU", name))\n'
        "        case .gpu:\n"
        "          gpu += 1\n"
        '          nonAne.append(("GPU", name))\n'
        "        @unknown default:\n"
        '          fputs("Unknown compute placement for \\(name)\\n", stderr)\n'
        "          exit(1)\n"
        "        }\n"
        "      }\n"
        "      for sub in op.blocks { walk(sub) }\n"
        "    }\n"
        "  }\n"
        "  walk(fn.block)\n"
        "  for (dev, opName) in nonAne {\n"
        '    print("NON_ANE\\t\\(idx)\\t\\(dev)\\t\\(opName)")\n'
        "  }\n"
        '  print("TOTAL\\t\\(idx)\\t\\(total)\\t\\(ane)\\t\\(cpu)\\t\\(gpu)")\n'
        "}\n"
    )
    with tempfile.TemporaryDirectory(prefix="cohere_mf_plan_batch_") as td:
        sf = Path(td) / "plan_batch.swift"
        sf.write_text(swift_src, encoding="utf-8")
        proc = subprocess.run(["swift", str(sf)], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip() or f"exit code {proc.returncode}"
        raise RuntimeError(f"Batched MultiFunction compute placement failed: {detail}")

    results: list[dict[str, object] | None] = [None] * len(targets)
    non_ane_by_idx: list[list[dict[str, str]]] = [[] for _ in targets]
    for line in proc.stdout.strip().splitlines():
        cols = line.split("\t")
        if cols[0] == "NON_ANE" and len(cols) >= 4:
            non_ane_by_idx[int(cols[1])].append({"op": cols[3], "device": cols[2]})
        elif cols[0] == "TOTAL" and len(cols) == 6:
            idx = int(cols[1])
            total, ane, cpu, gpu = (int(x) for x in cols[2:6])
            if not total:
                raise RuntimeError(f"No compute placement evidence for {targets[idx]}")
            results[idx] = {
                "total_ops": total,
                "ane_ops": ane,
                "cpu_ops": cpu,
                "gpu_ops": gpu,
                "non_ane_ops": non_ane_by_idx[idx],
            }
    if any(r is None for r in results):
        missing = [i for i, r in enumerate(results) if r is None]
        raise RuntimeError(f"Missing batched MLComputePlan output for target indices {missing}")
    return [r for r in results if r is not None]


def quantize_matrix4_b64(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-block-64 symmetric Q4 quantization matching `src/asr/int8_gemv.cpp::quantize_matrix4_b64`.

    Returns `(q4_u8 [R, C/2], scale_f16 [R, C/64])` where each 64-weight block packs 32 bytes:
    low nibble of byte[j] = u4[j] (w[0..31] + 8), high nibble = u4[j+32] (w[32..63] + 8), q in [-7, +7].
    """
    raw_arr = np.asarray(w)
    if np.issubdtype(raw_arr.dtype, np.integer) or np.issubdtype(raw_arr.dtype, np.bool_):
        raise ValueError(
            f"Refusing to quantize integer/pre-quantized tensor (dtype={raw_arr.dtype}) to Matrix4; "
            "export directly from floating-point source weights"
        )
    arr = np.ascontiguousarray(raw_arr, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] % 64 != 0:
        raise ValueError(f"Matrix4 requires 2D [R, C] with C % 64 == 0, got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Matrix4 input contains non-finite values")
    rows, cols = arr.shape
    n_blocks = cols // 64
    g = arr.reshape(rows, n_blocks, 64)
    min_peak = np.float32(2.0**-100)
    peaks = np.max(np.abs(g), axis=2)
    raw_s = np.where(peaks >= min_peak, peaks / np.float32(7.0), np.float32(0.0)).astype(np.float32)
    if np.any(raw_s >= np.float32(65520.0)):
        raise ValueError("Matrix4 block scale overflows FP16")
    scales_f16 = raw_s.astype(np.float16)
    scales_eff = scales_f16.astype(np.float32)
    active = scales_eff > np.float32(0.0)
    inv = np.where(active, np.float32(1.0) / np.where(active, scales_eff, np.float32(1.0)), np.float32(0.0))
    q = np.clip(np.rint(g * inv[:, :, None]), -7.0, 7.0).astype(np.int16)
    q = np.where(active[:, :, None], q, np.int16(0))
    u4 = (q + np.int16(8)).astype(np.uint8)
    packed = (u4[:, :, :32] | (u4[:, :, 32:] << np.uint8(4))).reshape(rows, cols // 2)
    return np.ascontiguousarray(packed), np.ascontiguousarray(scales_f16)


def quantize_matrix8_i8(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-row symmetric INT8 quantization matching `src/asr/int8_gemv.cpp::quantize_vec` (vcvtnq_s32_f32)."""
    raw_arr = np.asarray(w)
    if np.issubdtype(raw_arr.dtype, np.integer) or np.issubdtype(raw_arr.dtype, np.bool_):
        raise ValueError(
            f"Refusing to quantize integer/pre-quantized tensor (dtype={raw_arr.dtype}) to Matrix8; "
            "export directly from floating-point source weights"
        )
    arr = np.ascontiguousarray(raw_arr, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] % 16 != 0:
        raise ValueError(f"Matrix8 requires 2D [R, C] with C % 16 == 0, got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Matrix8 input contains non-finite values")
    min_peak = np.float32(2.0**-100)
    peaks = np.max(np.abs(arr), axis=1)
    active = peaks >= min_peak
    scales = np.where(active, peaks / np.float32(127.0), np.float32(0.0)).astype(np.float32)
    inv = np.where(active, np.float32(127.0) / np.maximum(peaks, min_peak), np.float32(0.0)).astype(np.float32)
    q = np.clip(np.rint(arr * inv[:, None]), -127.0, 127.0).astype(np.int8)
    return np.ascontiguousarray(q), np.ascontiguousarray(scales)


def export_cpu_head_and_vocab(
    model_dir: Path,
    weights: Mapping[str, np.ndarray],
    cfg: CohereConfig,
    out_dir: Path,
    source_meta: Mapping[str, str] | None = None,
    *,
    decoder_q4: bool = False,
    decoder_q4_policy: DecoderQ4Policy | str | None = None,
) -> tuple[dict[str, object], dict[str, object]]:
    """Writes `cpu_head.safetensors` (v2, v3, or v3_hybrid + Matrix8 lm_head + FP32 special embeds)
    and `cohere_vocab.json`."""
    from safetensors.numpy import save_file

    policy = resolve_decoder_q4_policy(decoder_q4=decoder_q4, decoder_q4_policy=decoder_q4_policy)
    if "dec.lm_head.q" in weights:
        raise ValueError("Refusing to export cpu_head from an already-quantized cpu_head mapping")

    # 1. Parse tokenizer.json -> cohere_vocab.json and verify control-token vitality BEFORE exporting.
    tok_raw = json.loads((model_dir / "tokenizer.json").read_text(encoding="utf-8"))
    id_to_piece: dict[int, str] = {}
    for tok_str, tok_id in tok_raw["model"]["vocab"].items():
        id_to_piece[int(tok_id)] = tok_str
    special_ids: set[int] = set()
    for added in tok_raw.get("added_tokens", []):
        tid = int(added["id"])
        id_to_piece[tid] = str(added["content"])
        if added.get("special", False):
            special_ids.add(tid)
    pieces = [id_to_piece[i] for i in range(cfg.dec_vocab)]
    piece_to_id = {p: i for i, p in enumerate(pieces)}

    required_tokens = [
        "\u2581",
        "<|startofcontext|>",
        "<|startoftranscript|>",
        "<|endoftext|>",
        "<|nospeech|>",
        "<|pnc|>",
        "<|nopnc|>",
        "<|clean|>",
        "<|verbatim|>",
        "<|unklang|>",
        *[f"<|{lang}|>" for lang in sorted(COHERE_SUPPORTED_LANGUAGES)],
    ]
    control_ids: dict[str, int] = {}
    for tok in required_tokens:
        if tok not in piece_to_id:
            raise KeyError(f"Missing required Cohere control token {tok!r} in tokenizer.json")
        control_ids[tok] = piece_to_id[tok]

    p_dec = "transf_decoder._decoder."
    emb_w = weights[p_dec + "embedding.token_embedding.weight"]
    vitality = validate_control_token_vitality(emb_w, control_ids, pieces=pieces)

    res_scale, _ = ane_rmsnorm_exponent_gauge(cfg.rms_norm_eps, cohere_ane_residual_scale(cfg))
    cpu_tensors: dict[str, np.ndarray] = {}

    def put_matrix8(base: str, mat: np.ndarray) -> None:
        q, sc = quantize_matrix8_i8(mat)
        cpu_tensors[base + ".q"] = q
        cpu_tensors[base + ".scale"] = sc

    def put_layer_linear(base: str, mat: np.ndarray) -> None:
        use_q4 = policy is DecoderQ4Policy.ALL or (
            policy is DecoderQ4Policy.KEEP_FFN_DOWN_I8 and not base.endswith(".ffn.down")
        )
        if use_q4:
            q4, s4 = quantize_matrix4_b64(mat)
            cpu_tensors[base + ".q4"] = q4
            cpu_tensors[base + ".s4"] = s4
        else:
            put_matrix8(base, mat)

    # 2. Mel filterbank [128, 257] and Hann window [400] in FP32
    fb = weights["preprocessor.featurizer.fb"].reshape(cfg.mel_bins, -1).astype(np.float32)
    win = weights["preprocessor.featurizer.window"].reshape(-1).astype(np.float32)
    cpu_tensors["mel.filters"] = np.ascontiguousarray(fb)
    cpu_tensors["mel.window"] = np.ascontiguousarray(win)

    # 3. 8x Conv2D subsampler (sub.out pre-scaled by cohere_ane_residual_scale(cfg))
    p_sub = "encoder.pre_encode."
    cpu_tensors["sub.conv0.w"] = np.ascontiguousarray(weights[p_sub + "conv.0.weight"].astype(np.float32))
    cpu_tensors["sub.conv0.b"] = np.ascontiguousarray(weights[p_sub + "conv.0.bias"].astype(np.float32))
    cpu_tensors["sub.dw1.w"] = np.ascontiguousarray(weights[p_sub + "conv.2.weight"].astype(np.float32))
    cpu_tensors["sub.dw1.b"] = np.ascontiguousarray(weights[p_sub + "conv.2.bias"].astype(np.float32))
    cpu_tensors["sub.pw1.w"] = np.ascontiguousarray(
        weights[p_sub + "conv.3.weight"].reshape(weights[p_sub + "conv.3.weight"].shape[0], -1).astype(np.float16)
    )
    cpu_tensors["sub.pw1.b"] = np.ascontiguousarray(weights[p_sub + "conv.3.bias"].astype(np.float32))
    cpu_tensors["sub.dw2.w"] = np.ascontiguousarray(weights[p_sub + "conv.5.weight"].astype(np.float32))
    cpu_tensors["sub.dw2.b"] = np.ascontiguousarray(weights[p_sub + "conv.5.bias"].astype(np.float32))
    cpu_tensors["sub.pw2.w"] = np.ascontiguousarray(
        weights[p_sub + "conv.6.weight"].reshape(weights[p_sub + "conv.6.weight"].shape[0], -1).astype(np.float16)
    )
    cpu_tensors["sub.pw2.b"] = np.ascontiguousarray(weights[p_sub + "conv.6.bias"].astype(np.float32))
    cpu_tensors["sub.out.w"] = np.ascontiguousarray((weights[p_sub + "out.weight"] * res_scale).astype(np.float16))
    cpu_tensors["sub.out.b"] = np.ascontiguousarray((weights[p_sub + "out.bias"] * res_scale).astype(np.float32))

    # 4. Pre-quantized Matrix8 GQA + SwiGLU Decoder + exact FP32 special override table (~88 KiB)
    bridge = weights[p_dec + "encoder_bridge.weight"].astype(np.float64)
    put_matrix8("dec.lm_head", emb_w)
    override_ids = sorted({control_ids[tok] for tok in COHERE_SPECIAL_EMBED_OVERRIDE_TOKENS if tok in control_ids})
    cpu_tensors["dec.embed_special.ids"] = np.ascontiguousarray(np.array(override_ids, dtype=np.uint16))
    cpu_tensors["dec.embed_special.vecs"] = np.ascontiguousarray(emb_w[override_ids].astype(np.float32))
    cpu_tensors["dec.final_norm"] = np.ascontiguousarray(weights[p_dec + "final_norm.weight"].astype(np.float32))

    for i in range(cfg.dec_layers):
        lp = f"{p_dec}layers.{i}."
        op = f"dec.{i}."
        cpu_tensors[op + "self_norm"] = np.ascontiguousarray(weights[lp + "self_norm.weight"].astype(np.float32))
        qkv = np.concatenate(
            [
                weights[lp + "self_attention.q_proj.weight"],
                weights[lp + "self_attention.k_proj.weight"],
                weights[lp + "self_attention.v_proj.weight"],
            ],
            axis=0,
        )
        put_layer_linear(op + "self.qkv", qkv)
        put_layer_linear(op + "self.o", weights[lp + "self_attention.o_proj.weight"])
        cpu_tensors[op + "self.qn"] = np.ascontiguousarray(
            weights[lp + "self_attention.q_norm.weight"].astype(np.float32)
        )
        cpu_tensors[op + "self.kn"] = np.ascontiguousarray(
            weights[lp + "self_attention.k_norm.weight"].astype(np.float32)
        )

        cpu_tensors[op + "cross_norm"] = np.ascontiguousarray(weights[lp + "cross_norm.weight"].astype(np.float32))
        put_layer_linear(op + "cross.q", weights[lp + "cross_attention.q_proj.weight"])
        ck = (weights[lp + "cross_attention.k_proj.weight"].astype(np.float64) @ bridge).astype(np.float32)
        cv = (weights[lp + "cross_attention.v_proj.weight"].astype(np.float64) @ bridge).astype(np.float32)
        put_layer_linear(op + "cross.kv", np.concatenate([ck, cv], axis=0))
        put_layer_linear(op + "cross.o", weights[lp + "cross_attention.o_proj.weight"])
        cpu_tensors[op + "cross.qn"] = np.ascontiguousarray(
            weights[lp + "cross_attention.q_norm.weight"].astype(np.float32)
        )
        cpu_tensors[op + "cross.kn"] = np.ascontiguousarray(
            weights[lp + "cross_attention.k_norm.weight"].astype(np.float32)
        )

        cpu_tensors[op + "ffn_norm"] = np.ascontiguousarray(weights[lp + "ffn_norm.weight"].astype(np.float32))
        gu = np.concatenate([weights[lp + "ffn.gate_proj.weight"], weights[lp + "ffn.up_proj.weight"]], axis=0)
        put_layer_linear(op + "ffn.gu", gu)
        put_layer_linear(op + "ffn.down", weights[lp + "ffn.down_proj.weight"])

    schema_version, quant_format = cpu_head_schema_for_policy(policy)
    expected_keys = expected_cpu_head_keys_for_policy(cfg, policy)
    actual_keys = frozenset(cpu_tensors.keys())
    if actual_keys != expected_keys:
        extra = sorted(actual_keys - expected_keys)
        missing = sorted(expected_keys - actual_keys)
        raise ValueError(
            f"{schema_version} dead-tensor allowlist gate FAILED: extra={extra[:5]}, missing={missing[:5]}"
        )

    for key, tensor in cpu_tensors.items():
        if np.issubdtype(tensor.dtype, np.floating) and not np.isfinite(tensor).all():
            raise ValueError(f"Non-finite exported CPU tensor {key}")
    head_path = out_dir / "cpu_head.safetensors"
    head_meta: dict[str, str] = {
        "model_family": "cohere_asr_v2",
        "schema_version": schema_version,
        "quant_format": quant_format,
        "ane_residual_scale": str(res_scale),
    }
    effective_meta = source_meta if source_meta is not None else getattr(weights, "metadata", None)
    if isinstance(effective_meta, Mapping) and DERIVED_META_KEY in effective_meta:
        head_meta[DERIVED_META_KEY] = str(effective_meta[DERIVED_META_KEY])
        if SOURCE_SHA_META_KEY in effective_meta:
            head_meta[SOURCE_SHA_META_KEY] = str(effective_meta[SOURCE_SHA_META_KEY])
        if STAGE_META_KEY in effective_meta:
            head_meta[STAGE_META_KEY] = str(effective_meta[STAGE_META_KEY])
    save_file(
        cpu_tensors,
        str(head_path),
        metadata=head_meta,
    )
    os.chmod(head_path, 0o644)

    vocab_payload = {
        "model_type": "cohere_asr_v2",
        "enc_hidden": cfg.enc_hidden,
        "enc_layers": cfg.enc_layers,
        "enc_heads": cfg.enc_heads,
        "enc_ffn": cfg.enc_ffn,
        "conv_kernel": cfg.conv_kernel,
        "subsampling_factor": cfg.subsampling_factor,
        "subsampling_channels": cfg.subsampling_channels,
        "mel_bins": cfg.mel_bins,
        "ffn_residual_scale": cfg.ffn_residual_scale,
        "residual_stream_scale": cfg.residual_stream_scale,
        "dec_hidden": cfg.dec_hidden,
        "dec_layers": cfg.dec_layers,
        "dec_q_heads": cfg.dec_q_heads,
        "dec_kv_heads": cfg.dec_kv_heads,
        "dec_head_dim": cfg.dec_head_dim,
        "dec_ffn": cfg.dec_ffn,
        "dec_vocab": cfg.dec_vocab,
        "rms_norm_eps": cfg.rms_norm_eps,
        "rope_theta": cfg.rope_theta,
        "eos_id": control_ids["<|endoftext|>"],
        "nospeech_id": control_ids["<|nospeech|>"],
        "control_ids": control_ids,
        "special_ids": sorted(special_ids),
        "pieces": pieces,
    }
    vocab_path = out_dir / "cohere_vocab.json"
    vocab_path.write_text(json.dumps(vocab_payload, ensure_ascii=False), encoding="utf-8")
    return vocab_payload, vitality


def _dequantize_matrix4_b64(q4_u8: np.ndarray, s4_f16: np.ndarray) -> np.ndarray:
    """Inverse of `quantize_matrix4_b64`: unpacks `[R, C/2] U8` + `[R, C/64] F16` into `[R, C] F32`."""
    rows, half_cols = q4_u8.shape
    n_blocks = s4_f16.shape[1]
    packed = q4_u8.reshape(rows, n_blocks, 32)
    lo = (packed & np.uint8(0x0F)).astype(np.int16) - np.int16(8)
    hi = (packed >> np.uint8(4)).astype(np.int16) - np.int16(8)
    q = np.concatenate([lo, hi], axis=2).astype(np.float32)
    return (q * s4_f16.astype(np.float32)[:, :, None]).reshape(rows, half_cols * 2)


class _OverlayWeights(Mapping[str, np.ndarray]):
    """Lightweight read-only weight mapping applying in-memory FP32 deltas onto stock weights."""

    def __init__(self, base: Mapping[str, np.ndarray], overrides: Mapping[str, np.ndarray]) -> None:
        self._base = base
        self._overrides = overrides

    def __getitem__(self, key: str) -> np.ndarray:
        if key in self._overrides:
            return self._overrides[key]
        return self._base[key]

    def __iter__(self):
        return iter(self._base)

    def __len__(self) -> int:
        return len(self._base)

    def __contains__(self, key: object) -> bool:
        return key in self._overrides or key in self._base


def _map_hf_decoder_key_to_cpu_head_keys(
    hf_key: str,
    cfg: CohereConfig,
    *,
    is_v3: bool = False,
    policy: DecoderQ4Policy | None = None,
) -> tuple[str, ...]:
    prefix = "transf_decoder._decoder."
    if not hf_key.startswith(prefix):
        raise ValueError(
            f"weight_edit_manifest.json modifies non-decoder tensor {hf_key!r}; "
            "cannot reconcile against unedited stock encoder export"
        )
    eff_policy = policy if policy is not None else (DecoderQ4Policy.ALL if is_v3 else DecoderQ4Policy.NONE)
    use_q4 = eff_policy is not DecoderQ4Policy.NONE
    q_suf, s_suf = (".q4", ".s4") if use_q4 else (".q", ".scale")
    down_q_suf, down_s_suf = (".q4", ".s4") if eff_policy is DecoderQ4Policy.ALL else (".q", ".scale")
    sub = hf_key[len(prefix) :]
    if sub == "embedding.token_embedding.weight":
        return ("dec.lm_head.q", "dec.lm_head.scale", "dec.embed_special.vecs")
    if sub == "final_norm.weight":
        return ("dec.final_norm",)
    if sub == "encoder_bridge.weight":
        return tuple(
            k for i in range(cfg.dec_layers) for k in (f"dec.{i}.cross.kv{q_suf}", f"dec.{i}.cross.kv{s_suf}")
        )
    parts = sub.split(".")
    if len(parts) >= 4 and parts[0] == "layers" and parts[1].isdigit():
        li = int(parts[1])
        if not (0 <= li < cfg.dec_layers):
            raise ValueError(f"Decoder layer index {li} out of range [0, {cfg.dec_layers}) in {hf_key!r}")
        tail = ".".join(parts[2:])
        table: dict[str, tuple[str, ...]] = {
            "self_norm.weight": (f"dec.{li}.self_norm",),
            "self_attention.q_proj.weight": (f"dec.{li}.self.qkv{q_suf}", f"dec.{li}.self.qkv{s_suf}"),
            "self_attention.k_proj.weight": (f"dec.{li}.self.qkv{q_suf}", f"dec.{li}.self.qkv{s_suf}"),
            "self_attention.v_proj.weight": (f"dec.{li}.self.qkv{q_suf}", f"dec.{li}.self.qkv{s_suf}"),
            "self_attention.o_proj.weight": (f"dec.{li}.self.o{q_suf}", f"dec.{li}.self.o{s_suf}"),
            "self_attention.q_norm.weight": (f"dec.{li}.self.qn",),
            "self_attention.k_norm.weight": (f"dec.{li}.self.kn",),
            "cross_norm.weight": (f"dec.{li}.cross_norm",),
            "cross_attention.q_proj.weight": (f"dec.{li}.cross.q{q_suf}", f"dec.{li}.cross.q{s_suf}"),
            "cross_attention.k_proj.weight": (f"dec.{li}.cross.kv{q_suf}", f"dec.{li}.cross.kv{s_suf}"),
            "cross_attention.v_proj.weight": (f"dec.{li}.cross.kv{q_suf}", f"dec.{li}.cross.kv{s_suf}"),
            "cross_attention.o_proj.weight": (f"dec.{li}.cross.o{q_suf}", f"dec.{li}.cross.o{s_suf}"),
            "cross_attention.q_norm.weight": (f"dec.{li}.cross.qn",),
            "cross_attention.k_norm.weight": (f"dec.{li}.cross.kn",),
            "ffn_norm.weight": (f"dec.{li}.ffn_norm",),
            "ffn.gate_proj.weight": (f"dec.{li}.ffn.gu{q_suf}", f"dec.{li}.ffn.gu{s_suf}"),
            "ffn.up_proj.weight": (f"dec.{li}.ffn.gu{q_suf}", f"dec.{li}.ffn.gu{s_suf}"),
            "ffn.down_proj.weight": (f"dec.{li}.ffn.down{down_q_suf}", f"dec.{li}.ffn.down{down_s_suf}"),
        }
        if tail in table:
            return table[tail]
    raise ValueError(f"Unsupported decoder tensor {hf_key!r} in weight_edit_manifest.json")


def _verify_and_extract_derived_head_deltas(
    stock_head_path: Path,
    cand_head: bytes | Path,
    *,
    model_dir: Path,
    cfg: CohereConfig,
    vocab_payload: Mapping[str, object],
    stock_weights: Mapping[str, np.ndarray],
    stock_sha256: str,
    stage: str,
    edited_tensors: Mapping[str, object],
) -> tuple[dict[str, np.ndarray], str, dict[str, str]]:
    """Verifies candidate derived cpu_head.safetensors byte-for-byte against stock on all unedited keys."""
    from safetensors import safe_open

    from ane_weights.cohere.pipeline import _audit_cohere_cpu_head_v2

    owns_tmp_cand = not isinstance(cand_head, Path)
    if owns_tmp_cand:
        with tempfile.NamedTemporaryFile(suffix=".safetensors", delete=False) as tf:
            tf.write(cand_head)
            tmp_cand = Path(tf.name)
    else:
        tmp_cand = cand_head
    tmp_ref_dir: Path | None = None
    try:
        cand_hdr, cand_off = read_safetensors_header(tmp_cand)
        raw_meta = cand_hdr.get("__metadata__")
        c_meta = {str(k): str(v) for k, v in raw_meta.items()} if isinstance(raw_meta, dict) else {}
        if (
            c_meta.get(DERIVED_META_KEY) != "1"
            or c_meta.get(SOURCE_SHA_META_KEY) != stock_sha256
            or c_meta.get(STAGE_META_KEY) != stage
        ):
            raise ValueError(f"Candidate cpu_head provenance mismatch: {c_meta}")

        cand_schema = c_meta.get("schema_version", "cohere_cpu_head_v2")
        cand_policy = decoder_q4_policy_for_schema(cand_schema)
        control_ids = vocab_payload["control_ids"]
        pieces = vocab_payload["pieces"]
        assert isinstance(control_ids, Mapping) and isinstance(pieces, Sequence)
        _audit_cohere_cpu_head_v2(tmp_cand, cfg, control_ids, pieces)

        ref_head_path = stock_head_path
        stock_hdr, stock_off = read_safetensors_header(ref_head_path)
        stock_meta = stock_hdr.get("__metadata__") or {}
        if stock_meta.get("schema_version") != cand_schema:
            tmp_ref_dir = Path(tempfile.mkdtemp(prefix="cohere_stock_ref_"))
            export_cpu_head_and_vocab(
                model_dir, stock_weights, cfg, tmp_ref_dir, decoder_q4_policy=cand_policy
            )
            ref_head_path = tmp_ref_dir / "cpu_head.safetensors"
            stock_hdr, stock_off = read_safetensors_header(ref_head_path)

        allowed_diff_keys = frozenset(
            k
            for hf_key in edited_tensors
            for k in _map_hf_decoder_key_to_cpu_head_keys(str(hf_key), cfg, policy=cand_policy)
        )
        expected_keys = expected_cpu_head_keys_for_policy(cfg, cand_policy)
        with ref_head_path.open("rb") as sf, mmap.mmap(sf.fileno(), 0, access=mmap.ACCESS_READ) as stock_mm:
            stock_mv = memoryview(stock_mm)
            try:
                if owns_tmp_cand:
                    assert isinstance(cand_head, bytes)
                    cand_mv = memoryview(cand_head)
                    try:
                        for key in sorted(expected_keys):
                            s_info = stock_hdr[key]
                            c_info = cand_hdr[key]
                            if s_info["dtype"] != c_info["dtype"] or s_info["shape"] != c_info["shape"]:
                                raise ValueError(f"Derived cpu_head tensor {key!r} dtype/shape mismatch vs stock")
                            s_s, s_e = int(s_info["data_offsets"][0]), int(s_info["data_offsets"][1])
                            c_s, c_e = int(c_info["data_offsets"][0]), int(c_info["data_offsets"][1])
                            if (
                                key not in allowed_diff_keys
                                and stock_mv[stock_off + s_s : stock_off + s_e]
                                != cand_mv[cand_off + c_s : cand_off + c_e]
                            ):
                                raise ValueError(
                                    f"Derived cpu_head modified undeclared tensor {key!r} outside manifest {stage!r}"
                                )
                    finally:
                        cand_mv.release()
                else:
                    with tmp_cand.open("rb") as cf, mmap.mmap(cf.fileno(), 0, access=mmap.ACCESS_READ) as cand_mm:
                        cand_mv = memoryview(cand_mm)
                        try:
                            for key in sorted(expected_keys):
                                s_info = stock_hdr[key]
                                c_info = cand_hdr[key]
                                if s_info["dtype"] != c_info["dtype"] or s_info["shape"] != c_info["shape"]:
                                    raise ValueError(f"Derived cpu_head tensor {key!r} dtype/shape mismatch vs stock")
                                s_s, s_e = int(s_info["data_offsets"][0]), int(s_info["data_offsets"][1])
                                c_s, c_e = int(c_info["data_offsets"][0]), int(c_info["data_offsets"][1])
                                if (
                                    key not in allowed_diff_keys
                                    and stock_mv[stock_off + s_s : stock_off + s_e]
                                    != cand_mv[cand_off + c_s : cand_off + c_e]
                                ):
                                    raise ValueError(
                                        f"Derived cpu_head modified undeclared tensor {key!r} "
                                        f"outside manifest {stage!r}"
                                    )
                        finally:
                            cand_mv.release()
            finally:
                stock_mv.release()

        deltas: dict[str, np.ndarray] = {}
        with (
            safe_open(str(tmp_cand), framework="numpy") as c_sf,
            safe_open(str(ref_head_path), framework="numpy") as s_sf,
        ):
            for hf_key, t_stat in edited_tensors.items():
                mapped = _map_hf_decoder_key_to_cpu_head_keys(hf_key, cfg, policy=cand_policy)
                req_norm = (
                    float(t_stat.get("applied_delta_frob_norm", 0.0))
                    if isinstance(t_stat, Mapping)
                    else 0.0
                )
                if req_norm > 0.0:
                    if all(np.array_equal(c_sf.get_tensor(mk), s_sf.get_tensor(mk)) for mk in mapped):
                        raise ValueError(
                            f"Derived cpu_head carries stage {stage!r} metadata but tensor {hf_key!r} is unedited stock"
                        )
                if len(mapped) == 2 and mapped[0].endswith(".q") and mapped[1].endswith(".scale"):
                    base_name = mapped[0][:-2]
                    if base_name.endswith((".ffn.down", ".self.o", ".cross.o", ".cross.q")):
                        mq = c_sf.get_tensor(mapped[0]).astype(np.float32)
                        ms = c_sf.get_tensor(mapped[1]).astype(np.float32)
                        w_deq = mq * ms[:, None]
                        w_stk = np.asarray(stock_weights[hf_key], dtype=np.float32)
                        if w_deq.shape == w_stk.shape:
                            deltas[hf_key] = w_deq - w_stk
                elif len(mapped) == 2 and mapped[0].endswith(".q4") and mapped[1].endswith(".s4"):
                    base_name = mapped[0][:-3]
                    if base_name.endswith((".ffn.down", ".self.o", ".cross.o", ".cross.q")):
                        w_deq = _dequantize_matrix4_b64(c_sf.get_tensor(mapped[0]), c_sf.get_tensor(mapped[1]))
                        w_stk = np.asarray(stock_weights[hf_key], dtype=np.float32)
                        if w_deq.shape == w_stk.shape:
                            deltas[hf_key] = w_deq - w_stk
        return deltas, cand_schema, c_meta
    finally:
        if owns_tmp_cand and tmp_cand.exists():
            tmp_cand.unlink()
        if tmp_ref_dir is not None and tmp_ref_dir.exists():
            shutil.rmtree(tmp_ref_dir, ignore_errors=True)


def reconcile_derived_cpu_head(
    model_dir: Path,
    out_dir: Path,
    *,
    stock_path: Path,
    stock_weights: Mapping[str, np.ndarray],
    cfg: CohereConfig,
    vocab_payload: Mapping[str, object],
    pre_existing_heads: Sequence[tuple[str, bytes | Path]],
    decoder_q4: bool = False,
    decoder_q4_policy: DecoderQ4Policy | str | None = None,
    ignore_manifest: bool = False,
    stock_sha256: str | None = None,
) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    """Fail-closed authoritative reconciliation of cpu_head.safetensors against weight_edit_manifest.json."""
    policy = resolve_decoder_q4_policy(decoder_q4=decoder_q4, decoder_q4_policy=decoder_q4_policy)
    manifest_path = model_dir / "weight_edit_manifest.json"
    if ignore_manifest or not manifest_path.is_file():
        return {"reconciled": False, "source": "stock"}, {}

    raw_man = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(raw_man, dict):
        raise ValueError(f"{manifest_path}: expected JSON object")
    if stock_sha256 is not None:
        if not is_valid_sha256_hex(stock_sha256):
            raise ValueError(f"Invalid precomputed stock_sha256: {stock_sha256!r}")
        stock_sha = stock_sha256
    else:
        stock_sha = sha256_file(stock_path)
    man_src_sha = str(raw_man.get("source_sha256", "")).strip()
    if man_src_sha != stock_sha:
        raise ValueError(
            f"{manifest_path}: source_sha256 {man_src_sha!r} != stock checkpoint sha256 {stock_sha!r}"
        )
    stage = str(raw_man.get("stage", "")).strip()
    if not stage:
        raise ValueError(f"{manifest_path}: missing non-empty stage name")
    tensors = raw_man.get("tensors")
    if not isinstance(tensors, Mapping):
        raise ValueError(f"{manifest_path}: missing 'tensors' mapping")
    if not tensors:
        return {"reconciled": False, "source": "manifest_empty", "stage": stage}, {}

    for hf_key in tensors:
        _map_hf_decoder_key_to_cpu_head_keys(str(hf_key), cfg, policy=policy)

    ckpt_candidates: list[Path] = [model_dir / "model.safetensors"]
    out_ckpt_raw = raw_man.get("output_checkpoint")
    if isinstance(out_ckpt_raw, str) and out_ckpt_raw.strip():
        ckpt_candidates.append(Path(out_ckpt_raw))
    expected_out_sha = str(raw_man.get("output_sha256", "")).strip()
    for cand_ckpt in ckpt_candidates:
        if not cand_ckpt.is_file():
            continue
        c_hdr, _ = read_safetensors_header(cand_ckpt)
        raw_m = c_hdr.get("__metadata__")
        c_meta = {str(k): str(v) for k, v in raw_m.items()} if isinstance(raw_m, dict) else {}
        if (
            c_meta.get(DERIVED_META_KEY) == "1"
            and c_meta.get(SOURCE_SHA_META_KEY) == stock_sha
            and c_meta.get(STAGE_META_KEY) == stage
        ):
            if expected_out_sha and sha256_file(cand_ckpt) != expected_out_sha:
                raise ValueError(f"{cand_ckpt}: sha256 disagrees with {manifest_path} output_sha256")
            derived_w, derived_m = open_lazy_safetensors_f32(cand_ckpt)
            try:
                export_cpu_head_and_vocab(
                    model_dir, derived_w, cfg, out_dir, source_meta=derived_m, decoder_q4_policy=policy
                )
                deltas = {
                    str(k): np.asarray(derived_w[str(k)], dtype=np.float32)
                    - np.asarray(stock_weights[str(k)], dtype=np.float32)
                    for k in tensors
                }
            finally:
                derived_w.close()
            return {
                "reconciled": True,
                "source": str(cand_ckpt),
                "stage": stage,
                "edited_keys": sorted(str(k) for k in tensors),
            }, deltas

    target_schema, _ = cpu_head_schema_for_policy(policy)
    stock_head_path = out_dir / "cpu_head.safetensors"
    verified_payload: bytes | Path | None = None
    verified_label: str | None = None
    verified_schema: str | None = None
    verified_meta: dict[str, str] = {}
    verified_deltas: dict[str, np.ndarray] = {}
    errors: list[str] = []
    for label, head_src in pre_existing_heads:
        try:
            deltas, cand_schema, cand_meta = _verify_and_extract_derived_head_deltas(
                stock_head_path,
                head_src,
                model_dir=model_dir,
                cfg=cfg,
                vocab_payload=vocab_payload,
                stock_weights=stock_weights,
                stock_sha256=stock_sha,
                stage=stage,
                edited_tensors=tensors,
            )
        except ValueError as exc:
            errors.append(f"{label}: {exc}")
            continue
        if verified_payload is None:
            verified_payload = head_src
            verified_label = label
            verified_schema = cand_schema
            verified_meta = cand_meta
            verified_deltas = deltas

    if verified_payload is not None and verified_label is not None:
        if verified_schema == target_schema:
            tmp_out = out_dir / ".cpu_head.reconciled.tmp"
            if isinstance(verified_payload, Path):
                shutil.copyfile(verified_payload, tmp_out)
            else:
                tmp_out.write_bytes(verified_payload)
            os.chmod(tmp_out, 0o644)
            os.replace(tmp_out, stock_head_path)
        else:
            missing_deltas = sorted(str(k) for k in tensors if str(k) not in verified_deltas)
            if missing_deltas:
                raise ValueError(
                    f"Cannot re-quantize derived {verified_schema} -> {target_schema}: "
                    f"missing extracted deltas for {missing_deltas}"
                )
            overrides = {
                k: np.asarray(stock_weights[k], dtype=np.float32) + delta for k, delta in verified_deltas.items()
            }
            prov_meta = {
                k: verified_meta[k]
                for k in (DERIVED_META_KEY, SOURCE_SHA_META_KEY, STAGE_META_KEY)
                if k in verified_meta
            }
            export_cpu_head_and_vocab(
                model_dir,
                _OverlayWeights(stock_weights, overrides),
                cfg,
                out_dir,
                source_meta=prov_meta,
                decoder_q4_policy=policy,
            )
        return {
            "reconciled": True,
            "source": verified_label,
            "source_schema": verified_schema,
            "target_schema": target_schema,
            "stage": stage,
            "edited_keys": sorted(str(k) for k in tensors),
        }, verified_deltas

    detail = f" ({'; '.join(errors)})" if errors else ""
    raise ValueError(
        f"{manifest_path} declares active decoder edit stage {stage!r}, but no matching derived "
        f"model.safetensors or verified cpu_head.safetensors was found in {model_dir}{detail}"
    )


def export_cohere_bundle(
    model_dir: Path,
    out_dir: Path,
    *,
    precision: str = "q4",
    buckets: tuple[int, ...] = (32, 112),
    max_layers_per_stage: int = 24,
    gptq_w4: bool = False,
    calib_dir: Path | None = None,
    calib_clips: Sequence[Path] | None = None,
    gptq_damp_rel: float = 1e-2,
    gptq_block_cols: int = 64,
    gptq_max_frames_per_clip: int = 112,
    gptq_actorder: bool = True,
    gptq_moment_mode: GptqMomentMode = GptqMomentMode.UNCENTERED,
    gptq_bias_correction: bool = False,
    gptq_compute_rtn_baseline: bool = True,
    gptq_multi_condition: bool = True,
    gptq_calib_seed: int = 20261215,
    gptq_oas_shrink: bool = True,
    gptq_jlens: bool = True,
    gptq_split_qkv_fisher: bool = True,
    gptq_wk_obc: bool = False,
    gptq_wk_use_col_weights: bool = False,
    gptq_gptaq_alpha: float = 0.15,
    decoder_q4: bool = False,
    decoder_q4_policy: DecoderQ4Policy | str | None = None,
    multifunction: bool = False,
    ignore_weight_edit_manifest: bool = False,
    allow_missing_fp8_scales: bool = False,
    q4_plan: Mapping[str, tuple[PrecisionTier, str]] | None = None,
    stock_sha256: str | None = None,
    verify_manifest_sha256: bool = True,
) -> dict[str, object]:
    """Exports a complete Cohere Transcribe 2.0 (2.0B 48L) CoreML ANE bundle + CPU Matrix8 head."""
    buckets = tuple(int(b) for b in buckets)
    if not buckets or any(b <= 0 for b in buckets):
        raise ValueError(f"buckets must contain positive integers, got {buckets!r}")
    if len(buckets) != len(set(buckets)):
        raise ValueError(f"Duplicate bucket capacities are not allowed: {buckets!r}")
    if multifunction and len(buckets) < 2:
        raise ValueError(f"multifunction=True requires at least 2 distinct buckets, got {buckets!r}")

    clean_calib_audio: list[np.ndarray] | None = None
    loaded_calib_audio: list[np.ndarray] | None = None
    calib_clip_weights: list[float] | None = None
    raw_calib_count = 0
    if gptq_w4:
        if precision != "q4":
            raise ValueError(f"--gptq-w4 requires precision='q4', got {precision!r}")
        if calib_dir is None and not calib_clips:
            raise FileNotFoundError("Calibration corpus required for --gptq-w4 (pass --calib-dir or --calib-clips)")
        from ane_weights.gptq import load_calibration_clips

        clean_calib_audio = load_calibration_clips(
            calib_dir=calib_dir,
            calib_clips=calib_clips,
            allow_tts_synthesis=False,
        )
        raw_calib_count = len(clean_calib_audio)
        if gptq_multi_condition:
            loaded_calib_audio, calib_clip_weights = augment_gptq_calibration_clips_weighted(
                clean_calib_audio,
                seed=gptq_calib_seed,
                clean_weight=1.0,
                augmented_weight=0.20,
            )
        else:
            loaded_calib_audio = list(clean_calib_audio)
            calib_clip_weights = [1.0] * len(clean_calib_audio)

    st_path = resolve_stock_safetensors_path(model_dir)
    cfg_raw = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    weights, meta = open_lazy_safetensors_f32(st_path)
    try:
        fp8_file = model_dir / "fp8_scales.safetensors"
        if not fp8_file.is_file() and not allow_missing_fp8_scales:
            raise FileNotFoundError(
                f"fp8_scales.safetensors not found in {model_dir} "
                "(required to enforce the ANE Q8 fp8 < 150 MAC law; pass allow_missing_fp8_scales=True / "
                "--allow-missing-fp8-scales to opt out)"
            )
        fp8_scales = load_fp8_scales_safetensors(fp8_file) if fp8_file.is_file() else {}
        cfg = CohereConfig.from_hf_dict(cfg_raw, metadata=meta)
        stage_ranges = plan_runtime_ane_stages(cfg, max_layers_per_stage=max_layers_per_stage)

        pre_existing_heads: list[tuple[str, bytes | Path]] = []
        if (
            DERIVED_META_KEY not in meta
            and not ignore_weight_edit_manifest
            and (model_dir / "weight_edit_manifest.json").is_file()
        ):
            target_head_resolved = (out_dir / "cpu_head.safetensors").resolve()
            for sub_b in ("coreml_q8", "coreml_q4"):
                cand_h = model_dir / sub_b / "cpu_head.safetensors"
                if cand_h.is_file():
                    head_src: bytes | Path = (
                        cand_h.read_bytes() if cand_h.resolve() == target_head_resolved else cand_h
                    )
                    pre_existing_heads.append((f"{sub_b}/cpu_head.safetensors", head_src))

        policy = resolve_decoder_q4_policy(decoder_q4=decoder_q4, decoder_q4_policy=decoder_q4_policy)
        out_dir.mkdir(parents=True, exist_ok=True)
        vocab_payload, vitality = export_cpu_head_and_vocab(
            model_dir, weights, cfg, out_dir, source_meta=meta, decoder_q4_policy=policy
        )
        reconcile_report: dict[str, object] = {
            "reconciled": False,
            "source": "derived_checkpoint" if DERIVED_META_KEY in meta else "stock",
        }
        reconciled_deltas: dict[str, np.ndarray] = {}
        if DERIVED_META_KEY not in meta:
            reconcile_report, reconciled_deltas = reconcile_derived_cpu_head(
                model_dir,
                out_dir,
                stock_path=st_path,
                stock_weights=weights,
                cfg=cfg,
                vocab_payload=vocab_payload,
                pre_existing_heads=pre_existing_heads,
                decoder_q4_policy=policy,
                ignore_manifest=ignore_weight_edit_manifest,
                stock_sha256=stock_sha256,
            )
            if reconcile_report.get("reconciled"):
                print(
                    f"[cohere_coreml] Reconciled derived cpu_head.safetensors from {reconcile_report['source']} "
                    f"(stage={reconcile_report['stage']})",
                    flush=True,
                )
        del pre_existing_heads
        cpu_head_bytes = (out_dir / "cpu_head.safetensors").stat().st_size

        if q4_plan is None:
            q4_plan_use = build_encoder_q4_protection_plan(
                cfg,
                weights,
                fp8_scales,
                precision=precision,
                layer_start=0,
                layer_end=cfg.enc_layers,
                require_complete_fp8=bool(fp8_scales),
            )
        else:
            valid_ops = _expected_encoder_linear_ops(cfg)
            unknown_plan_ops = sorted(set(q4_plan) - valid_ops)
            if unknown_plan_ops:
                raise ValueError(f"Precomputed q4_plan contains unknown op(s): {unknown_plan_ops[:5]}")
            q4_plan_use = dict(q4_plan)
        unprofiled_fp8_ops: list[str] = []
        if fp8_scales:
            default_tier = PrecisionTier.W4_LUT if precision == "q4" else PrecisionTier.Q8_CHANNEL
            op_tiers = {
                f"l{l_idx}_{suffix}": (
                    q4_plan_use[f"l{l_idx}_{suffix}"][0] if f"l{l_idx}_{suffix}" in q4_plan_use else default_tier
                )
                for l_idx in range(cfg.enc_layers)
                for suffix in COHERE_ENCODER_MIL_LINEAR_SUFFIXES
            }
            resolved_fp8 = resolve_encoder_op_fp8_scales(
                cfg,
                fp8_scales,
                layer_start=0,
                layer_end=cfg.enc_layers,
                require_complete=True,
                include_unprofiled=True,
            )
            mac_audit = validate_encoder_op_precision_tiers(op_tiers, resolved_fp8, precision=precision)
            unprofiled_fp8_ops = list(mac_audit["unprofiled_fp8_ops"])

        override_linear_ops: Mapping[str, np.ndarray] | None = None
        override_biases: dict[str, np.ndarray] | None = None
        gptq_report: dict[str, object] | None = None
        if gptq_w4:
            assert loaded_calib_audio is not None and clean_calib_audio is not None
            jlens_chan_w: np.ndarray | None = None
            jlens_report: dict[str, object] | None = None
            if gptq_jlens:
                t_jl = time.time()
                jlens_chan_w, jlens_report = fit_cohere_encoder_jlens_sensitivity(
                    model_dir,
                    clean_calib_audio,
                    delta_weights=reconciled_deltas if reconciled_deltas else None,
                    seed=gptq_calib_seed,
                )
                print(
                    f"[cohere_coreml] Fitted decoder JacobianLens ({jlens_report['n_utterances']} utts, "
                    f"{jlens_report['n_positions']} pos, L0_eff_rank={jlens_report['dec_l0_effective_rank']}, "
                    f"enc_w=[{jlens_report['enc_channel_weight_min']}, {jlens_report['enc_channel_weight_max']}]) "
                    f"in {time.time() - t_jl:.2f}s",
                    flush=True,
                )
            del clean_calib_audio

            print(
                f"[cohere_coreml] Extracting Cohere calibration hidden states from {len(loaded_calib_audio)} clip(s) "
                f"(base={raw_calib_count}, multi_condition={gptq_multi_condition}, "
                f"max_frames={gptq_max_frames_per_clip}, damp_rel={gptq_damp_rel:g}, oas={gptq_oas_shrink})...",
                flush=True,
            )
            calib_h0, chunk_weights = extract_cohere_calibration_chunks(
                weights,
                cfg,
                loaded_calib_audio,
                max_frames_per_clip=gptq_max_frames_per_clip,
                clip_weights=calib_clip_weights,
            )
            del loaded_calib_audio
            override_linear_ops, override_biases, gptq_report = run_sequential_cohere_gptq_w4(
                weights,
                cfg,
                initial_hidden_states=calib_h0,
                q4_plan=q4_plan_use,
                fp8_scales=fp8_scales,
                damp_rel=gptq_damp_rel,
                block_cols=gptq_block_cols,
                actorder=gptq_actorder,
                moment_mode=gptq_moment_mode,
                bias_correction=gptq_bias_correction,
                compute_rtn_baseline=gptq_compute_rtn_baseline,
                clip_weights=chunk_weights,
                oas_shrink=gptq_oas_shrink,
                jlens_weighting=gptq_jlens,
                residual_channel_weights=jlens_chan_w,
                split_qkv_fisher=gptq_split_qkv_fisher,
                wk_obc=gptq_wk_obc,
                wk_use_col_weights=gptq_wk_use_col_weights,
                gptaq_alpha=gptq_gptaq_alpha,
                progress=True,
            )
            gptq_report["raw_calib_clips"] = raw_calib_count
            gptq_report["multi_condition"] = bool(gptq_multi_condition)
            if jlens_report is not None:
                gptq_report["jacobian_lens"] = jlens_report
            calib_pw2_fp8 = gptq_report.get("pw2_fp8_scales")
            calib_pw2_w4_err = gptq_report.get("pw2_w4_rel_act_errors")
            if isinstance(calib_pw2_fp8, Mapping) and calib_pw2_fp8:
                eff_fp8 = {**fp8_scales, **{str(k): float(v) for k, v in calib_pw2_fp8.items()}}
                if q4_plan is None and isinstance(calib_pw2_w4_err, Mapping):
                    rechecked_plan = build_encoder_q4_protection_plan(
                        cfg,
                        weights,
                        eff_fp8,
                        precision=precision,
                        layer_start=0,
                        layer_end=cfg.enc_layers,
                        w4_rel_act_errors={str(k): float(v) for k, v in calib_pw2_w4_err.items()},
                        require_complete_fp8=bool(fp8_scales),
                    )
                    prev_tiers = {op: t for op, (t, _) in q4_plan_use.items()}
                    next_tiers = {op: t for op, (t, _) in rechecked_plan.items()}
                    q4_plan_use = rechecked_plan
                    if next_tiers != prev_tiers:
                        override_linear_ops, override_biases, gptq_report = run_sequential_cohere_gptq_w4(
                            weights,
                            cfg,
                            initial_hidden_states=calib_h0,
                            q4_plan=q4_plan_use,
                            fp8_scales=eff_fp8,
                            damp_rel=gptq_damp_rel,
                            block_cols=gptq_block_cols,
                            actorder=gptq_actorder,
                            moment_mode=gptq_moment_mode,
                            bias_correction=gptq_bias_correction,
                            compute_rtn_baseline=gptq_compute_rtn_baseline,
                            clip_weights=chunk_weights,
                            oas_shrink=gptq_oas_shrink,
                            jlens_weighting=gptq_jlens,
                            residual_channel_weights=jlens_chan_w,
                            split_qkv_fisher=gptq_split_qkv_fisher,
                            wk_obc=gptq_wk_obc,
                            wk_use_col_weights=gptq_wk_use_col_weights,
                            gptaq_alpha=gptq_gptaq_alpha,
                            progress=True,
                        )
                        gptq_report["raw_calib_clips"] = raw_calib_count
                        gptq_report["multi_condition"] = bool(gptq_multi_condition)
                        if jlens_report is not None:
                            gptq_report["jacobian_lens"] = jlens_report
                op_tiers_cal = {
                    f"l{l_idx}_{suffix}": (
                        q4_plan_use[f"l{l_idx}_{suffix}"][0]
                        if f"l{l_idx}_{suffix}" in q4_plan_use
                        else PrecisionTier.W4_LUT
                    )
                    for l_idx in range(cfg.enc_layers)
                    for suffix in COHERE_ENCODER_MIL_LINEAR_SUFFIXES
                }
                resolved_cal_fp8 = resolve_encoder_op_fp8_scales(
                    cfg,
                    eff_fp8,
                    layer_start=0,
                    layer_end=cfg.enc_layers,
                    require_complete=bool(fp8_scales),
                    allow_unprofiled_suffixes=frozenset(),
                    include_unprofiled=True,
                )
                cal_mac_audit = validate_encoder_op_precision_tiers(
                    op_tiers_cal, resolved_cal_fp8, precision=precision
                )
                unprofiled_fp8_ops = list(cal_mac_audit["unprofiled_fp8_ops"])
            del calib_h0
            gc.collect()
            rtn_str = (
                f" vs rtn={float(gptq_report['mean_mse_rtn']):.4e}, ratio={float(gptq_report['mse_ratio']):.3f}"
                if gptq_report["mean_mse_rtn"] is not None
                else ""
            )
            print(
                f"[cohere_coreml] GPTQ-W4 quantized {gptq_report['quantized_ops']} ops "
                f"(moment={gptq_report['moment_mode']}, oas={gptq_oas_shrink}, jlens={gptq_jlens}, "
                f"bias_corrected={gptq_report['bias_corrected_ops']}, actorder={gptq_report['actorder']}, "
                f"mean_mse={float(gptq_report['mean_mse_gptq']):.4e}{rtn_str})",
                flush=True,
            )

        n_fp16_ops = sum(1 for tier, _ in q4_plan_use.values() if tier is PrecisionTier.FP16)
        n_q8_ops = sum(1 for tier, _ in q4_plan_use.values() if tier is PrecisionTier.Q8_CHANNEL)
        cpu_head_schema, _ = cpu_head_schema_for_policy(policy)
        cpu_head_label = (
            "v3_hybrid Matrix4+ffn.down/lm_head Matrix8"
            if policy is DecoderQ4Policy.KEEP_FFN_DOWN_I8
            else ("v3 Matrix4+Matrix8" if policy is DecoderQ4Policy.ALL else "v2 Matrix8")
        )
        print(
            f"[cohere_coreml] cpu_head.safetensors ({cpu_head_label}): {cpu_head_bytes / (1024 * 1024):.1f} MiB | "
            f"fp8_scales={len(fp8_scales)} | res_scale={cohere_ane_residual_scale(cfg)} | "
            f"protected ops: FP16={n_fp16_ops}, Q8={n_q8_ops}",
            flush=True,
        )

        report: dict[str, object] = {
            "model_type": "cohere_asr_v2",
            "cpu_head_schema": cpu_head_schema,
            "decoder_q4": policy is not DecoderQ4Policy.NONE,
            "decoder_q4_policy": policy.value,
            "multifunction": bool(multifunction),
            "cpu_head_bytes": cpu_head_bytes,
            "cpu_head_reconciliation": reconcile_report,
            "ane_residual_scale": cohere_ane_residual_scale(cfg),
            "swiglu_down_gauge": float(SWIGLU_DOWN_GAUGE),
            "pw2_down_gauge": float(PW2_DOWN_GAUGE),
            "fp8_scales_loaded": len(fp8_scales),
            "unprofiled_fp8_ops": unprofiled_fp8_ops,
            "q4_protected_ops": {op: f"{tier.value}:{reason}" for op, (tier, reason) in q4_plan_use.items()},
            "control_token_vitality": vitality,
            "enc_layers": cfg.enc_layers,
            "stages": len(stage_ranges),
            "precision": precision,
            "buckets": {},
        }
        if gptq_report is not None:
            report["gptq_w4"] = gptq_report
        stage_bytes_by_bucket: dict[int, list[int]] = {t_cap: [] for t_cap in buckets}
        if multifunction:
            import coremltools as ct

            sorted_buckets = tuple(sorted(buckets))
            stage_meta: list[tuple[str, int, int, float, Path]] = []
            with ExitStack() as tmp_stack:
                for s_idx, (l_lo, l_hi) in enumerate(stage_ranges):
                    t0 = time.time()
                    is_last = s_idx + 1 == len(stage_ranges)
                    stage_stem = "encoder" if len(stage_ranges) == 1 else f"encoder_s{s_idx}"
                    stage_fp16_ops = {
                        op
                        for op, (tier, _) in q4_plan_use.items()
                        if tier is PrecisionTier.FP16 and l_lo <= int(op.split("_", 1)[0][1:]) < l_hi
                    }
                    stage_q8_ops = {
                        op
                        for op, (tier, _) in q4_plan_use.items()
                        if tier is PrecisionTier.Q8_CHANNEL and l_lo <= int(op.split("_", 1)[0][1:]) < l_hi
                    }
                    stage_pre_pal_ops = (
                        {op for op in override_linear_ops if l_lo <= int(op.split("_", 1)[0][1:]) < l_hi}
                        if override_linear_ops is not None
                        else None
                    )
                    tmp_s = tmp_stack.enter_context(tempfile.TemporaryDirectory(prefix=f"cohere_{stage_stem}_mf_"))
                    desc = ct.utils.MultiFunctionDescriptor()
                    cached_luts: dict[str, tuple[np.ndarray, np.ndarray]] | None = None
                    for b_idx, t_cap in enumerate(sorted_buckets):
                        print(
                            f"[cohere_coreml] Building shared-weight {stage_stem}:t{t_cap} L{l_lo}..L{l_hi - 1}...",
                            flush=True,
                        )
                        fp16_model = build_stage_mil_program(
                            weights,
                            cfg,
                            layer_start=l_lo,
                            layer_end=l_hi,
                            t_frames=t_cap,
                            include_final_norm=is_last,
                            include_attn_mask=True,
                            single_output=True,
                            override_linear_ops=override_linear_ops,
                            override_biases=override_biases,
                        )
                        compressed = compress_cohere_encoder(
                            fp16_model,
                            cfg,
                            precision,
                            layer_start=l_lo,
                            layer_end=l_hi,
                            q8_protected_ops=stage_q8_ops,
                            fp16_protected_ops=stage_fp16_ops,
                            pre_palettized_ops=stage_pre_pal_ops,
                            cached_q4_luts=cached_luts,
                        )
                        if b_idx == 0 and precision == "q4":
                            cached_luts = extract_compressed_q4_luts(compressed)
                        sub_pkg = Path(tmp_s) / f"{stage_stem}_t{t_cap}.mlpackage"
                        compressed.save(str(sub_pkg))
                        desc.add_function(str(sub_pkg), src_function_name="main", target_function_name=f"t{t_cap}")
                        del fp16_model, compressed
                        gc.collect()
                    del cached_luts
                    desc.default_function_name = f"t{sorted_buckets[-1]}"
                    merged_pkg = Path(tmp_s) / f"{stage_stem}.mlpackage"
                    ct.utils.save_multifunction(desc, str(merged_pkg))
                    dst_mlmodelc = out_dir / f"{stage_stem}.mlmodelc"
                    if dst_mlmodelc.exists():
                        shutil.rmtree(dst_mlmodelc)
                    stage_meta.append((stage_stem, l_lo, l_hi, t0, merged_pkg))

                def _compile_pkg(pkg_p: Path) -> float:
                    tc = time.time()
                    subprocess.run(
                        ["xcrun", "coremlcompiler", "compile", str(pkg_p), str(out_dir)],
                        check=True,
                        capture_output=True,
                        text=True,
                    )
                    return time.time() - tc

                max_workers = max(1, min(len(stage_meta), min((os.cpu_count() or 2) // 2, 3)))
                with ThreadPoolExecutor(max_workers=max_workers) as pool:
                    compile_times = list(pool.map(_compile_pkg, [m[4] for m in stage_meta]))

            plan_targets: list[tuple[Path, str | None]] = []
            plan_meta: list[tuple[str, int, int, int, float, float, int]] = []
            for (stage_stem, l_lo, l_hi, t0, _), compile_s in zip(stage_meta, compile_times, strict=True):
                dst_mlmodelc = out_dir / f"{stage_stem}.mlmodelc"
                size_b = sum(p.stat().st_size for p in dst_mlmodelc.rglob("*") if p.is_file())
                for t_cap in sorted_buckets:
                    plan_targets.append((dst_mlmodelc, f"t{t_cap}"))
                    plan_meta.append((stage_stem, l_lo, l_hi, t_cap, t0, compile_s, size_b))

            all_plans = inspect_compute_plans_batch(plan_targets)
            for (stage_stem, l_lo, l_hi, t_cap, t0, compile_s, size_b), plan_stats in zip(
                plan_meta, all_plans, strict=True
            ):
                fn_name = f"t{t_cap}"
                if not plan_stats["ane_ops"] or plan_stats["ane_ops"] != plan_stats["total_ops"]:
                    raise RuntimeError(
                        f"ANE offload gate FAILED on {stage_stem}:{fn_name}: "
                        f"cpu_ops={plan_stats['cpu_ops']}, gpu_ops={plan_stats['gpu_ops']}"
                    )
                stage_bytes_by_bucket[t_cap].append(size_b)
                plan_stats["layer_start"] = l_lo
                plan_stats["layer_end"] = l_hi
                plan_stats["compile_s"] = round(compile_s, 3)
                plan_stats["export_s"] = round(time.time() - t0, 3)
                plan_stats["size_bytes"] = size_b
                plan_stats["multifunction"] = True
                report["buckets"][f"{stage_stem}_{fn_name}"] = plan_stats
                print(
                    f"[cohere_coreml] {stage_stem}.mlmodelc[{fn_name}]: "
                    f"{plan_stats['ane_ops']}/{plan_stats['total_ops']} ANE ops, "
                    f"{size_b / (1024 * 1024):.1f} MiB shared, compiled in {compile_s:.2f}s",
                    flush=True,
                )
        else:
            job_meta: list[tuple[str, int, int, int, float, Path]] = []
            with ExitStack() as tmp_stack:
                for t_cap in buckets:
                    for s_idx, (l_lo, l_hi) in enumerate(stage_ranges):
                        t0 = time.time()
                        is_last = s_idx + 1 == len(stage_ranges)
                        stem = f"encoder_t{t_cap}" if len(stage_ranges) == 1 else f"encoder_s{s_idx}_t{t_cap}"
                        stage_fp16_ops = {
                            op
                            for op, (tier, _) in q4_plan_use.items()
                            if tier is PrecisionTier.FP16 and l_lo <= int(op.split("_", 1)[0][1:]) < l_hi
                        }
                        stage_q8_ops = {
                            op
                            for op, (tier, _) in q4_plan_use.items()
                            if tier is PrecisionTier.Q8_CHANNEL and l_lo <= int(op.split("_", 1)[0][1:]) < l_hi
                        }
                        stage_pre_pal_ops = (
                            {
                                op
                                for op in override_linear_ops
                                if l_lo <= int(op.split("_", 1)[0][1:]) < l_hi
                            }
                            if override_linear_ops is not None
                            else None
                        )
                        print(
                            f"[cohere_coreml] Building {stem} L{l_lo}..L{l_hi - 1} "
                            f"(T={t_cap}, FP16_ops={len(stage_fp16_ops)}, Q8_ops={len(stage_q8_ops)}, "
                            f"GPTQ_W4_ops={len(stage_pre_pal_ops) if stage_pre_pal_ops else 0})...",
                            flush=True,
                        )
                        fp16_model = build_stage_mil_program(
                            weights,
                            cfg,
                            layer_start=l_lo,
                            layer_end=l_hi,
                            t_frames=t_cap,
                            include_final_norm=is_last,
                            include_attn_mask=True,
                            single_output=True,
                            override_linear_ops=override_linear_ops,
                            override_biases=override_biases,
                        )
                        print(
                            f"[cohere_coreml] Compressing {stem} (precision={precision}, T={t_cap})...",
                            flush=True,
                        )
                        compressed = compress_cohere_encoder(
                            fp16_model,
                            cfg,
                            precision,
                            layer_start=l_lo,
                            layer_end=l_hi,
                            q8_protected_ops=stage_q8_ops,
                            fp16_protected_ops=stage_fp16_ops,
                            pre_palettized_ops=stage_pre_pal_ops,
                        )
                        tmp_s = tmp_stack.enter_context(tempfile.TemporaryDirectory(prefix=f"cohere_{stem}_"))
                        pkg_path = Path(tmp_s) / f"{stem}.mlpackage"
                        compressed.save(str(pkg_path))
                        dst_mlmodelc = out_dir / f"{stem}.mlmodelc"
                        if dst_mlmodelc.exists():
                            shutil.rmtree(dst_mlmodelc)
                        del fp16_model, compressed
                        gc.collect()
                        job_meta.append((stem, l_lo, l_hi, t_cap, t0, pkg_path))

                def _compile_stage(pkg_p: Path) -> float:
                    tc = time.time()
                    subprocess.run(
                        ["xcrun", "coremlcompiler", "compile", str(pkg_p), str(out_dir)],
                        check=True,
                        capture_output=True,
                        text=True,
                    )
                    return time.time() - tc

                max_workers = max(1, min(len(job_meta), min((os.cpu_count() or 2) // 2, 3)))
                with ThreadPoolExecutor(max_workers=max_workers) as pool:
                    compile_times = list(pool.map(_compile_stage, [m[5] for m in job_meta]))

            for (stem, l_lo, l_hi, t_cap, t0, _), compile_s in zip(job_meta, compile_times, strict=True):
                dst_mlmodelc = out_dir / f"{stem}.mlmodelc"
                plan_stats = inspect_compute_plan(dst_mlmodelc)
                if not plan_stats["ane_ops"] or plan_stats["ane_ops"] != plan_stats["total_ops"]:
                    raise RuntimeError(
                        f"ANE offload gate FAILED on {stem}: cpu_ops={plan_stats['cpu_ops']}, "
                        f"gpu_ops={plan_stats['gpu_ops']}, non_ane={plan_stats['non_ane_ops'][:5]}"
                    )
                size_b = sum(p.stat().st_size for p in dst_mlmodelc.rglob("*") if p.is_file())
                stage_bytes_by_bucket[t_cap].append(size_b)
                plan_stats["layer_start"] = l_lo
                plan_stats["layer_end"] = l_hi
                plan_stats["compile_s"] = round(compile_s, 3)
                plan_stats["export_s"] = round(time.time() - t0, 3)
                plan_stats["size_bytes"] = size_b
                report["buckets"][stem] = plan_stats
                print(
                    f"[cohere_coreml] {stem}.mlmodelc: {plan_stats['ane_ops']}/{plan_stats['total_ops']} "
                    f"ANE ops, {size_b / (1024 * 1024):.1f} MiB, compiled in {compile_s:.2f}s",
                    flush=True,
                )
    finally:
        weights.close()

    report["jetsam_budget"] = validate_bundle_jetsam_budget(
        cfg, precision=precision, cpu_head_bytes=cpu_head_bytes, stage_bytes_by_bucket=stage_bytes_by_bucket
    )
    (out_dir / "plan_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_cohere_bundle_manifest(out_dir, precision=precision)
    if verify_manifest_sha256:
        verify_cohere_bundle_manifest(out_dir, expected_precision=precision)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Plan or export Cohere Transcribe 2.0 CoreML ANE bundles")
    ap.add_argument("--variant", choices=("2b",), default="2b")
    ap.add_argument("--print-plan", action="store_true", help="Print exact stage topology & memory budget JSON")
    ap.add_argument(
        "--model",
        type=Path,
        default=None,
        help="Input directory with config.json & model.stock.safetensors",
    )
    ap.add_argument("--out", type=Path, default=None, help="Output coreml_<precision> bundle directory")
    ap.add_argument("--precision", choices=("q4", "q8"), default="q4")
    ap.add_argument("--buckets", default="112", help="Comma-separated frame capacities (e.g. '112' or '32,112')")
    ap.add_argument(
        "--multifunction",
        action="store_true",
        help=(
            "Merge multiple --buckets (e.g. '32,112') into shared-weight MultiFunction "
            ".mlmodelc files (macOS 15+/iOS 18+, 1x disk size)"
        ),
    )
    ap.add_argument(
        "--decoder-q4",
        action="store_true",
        help="Quantize decoder layer projections to block-64 Q4 (Matrix4, -39%% cpu_head size), keeping lm_head Q8",
    )
    ap.add_argument(
        "--decoder-q4-policy",
        choices=("none", "all", "keep_ffn_down_i8"),
        default=None,
        help="Decoder quantization policy: none (v2 I8), all (v3 Q4), or keep_ffn_down_i8 (v3_hybrid Q4 + ffn.down I8)",
    )
    ap.add_argument(
        "--gptq-w4",
        action="store_true",
        help="Opt-in Sigma_X-GPTQ W4 quantization for W4_LUT body ops using activation Hessian calibration",
    )
    ap.add_argument(
        "--calib-dir",
        type=Path,
        default=None,
        help="Directory or manifest.json of WAV calibration clips (required with --gptq-w4 unless --calib-clips)",
    )
    ap.add_argument(
        "--calib-clips",
        type=Path,
        nargs="+",
        default=None,
        help="Explicit WAV calibration clip path(s) for --gptq-w4",
    )
    ap.add_argument(
        "--gptq-damp-rel",
        type=float,
        default=1e-2,
        help="Relative diagonal damping for Cholesky Hessian inversion in --gptq-w4",
    )
    ap.add_argument(
        "--gptq-block-cols",
        type=int,
        default=64,
        help="Column block size for --gptq-w4 Cholesky error compensation",
    )
    ap.add_argument(
        "--no-gptq-oas-shrink",
        action="store_true",
        help="Disable Centered-OAS covariance shrinkage in --gptq-w4",
    )
    ap.add_argument(
        "--no-gptq-jlens",
        action="store_true",
        help="Disable J-Lens Fisher row/frame weighting in --gptq-w4",
    )
    ap.add_argument(
        "--gptq-wk-obc",
        action="store_true",
        help="Run full OBC Cholesky compensation on K projection in split QKV --gptq-w4",
    )
    ap.add_argument(
        "--gptq-wk-use-col-weights",
        action="store_true",
        help="Weight K-projection LUT clustering by Hessian diagonal in split QKV --gptq-w4",
    )
    ap.add_argument(
        "--no-gptq-split-qkv",
        action="store_true",
        help="Use unified QKV input moment instead of split Softmax-Fisher (H_Q, H_K, H_V) in --gptq-w4",
    )
    ap.add_argument(
        "--gptq-gptaq-alpha",
        type=float,
        default=0.15,
        help="Teacher-student GPTAQ residual error cancellation gain in [0, 1] for --gptq-w4",
    )
    ap.add_argument(
        "--gptq-max-frames-per-clip",
        type=int,
        default=112,
        help="Max encoder frames per calibration chunk (matches ANE bucket cap, bounds RAM)",
    )
    ap.add_argument(
        "--no-gptq-actorder",
        action="store_true",
        help="Disable descending-Hessian-diagonal column ordering (actorder) in --gptq-w4",
    )
    ap.add_argument(
        "--gptq-moment",
        choices=("uncentered", "centered"),
        default="uncentered",
        help="Activation second-moment matrix for --gptq-w4 (default: uncentered S=E[x x^T])",
    )
    ap.add_argument(
        "--gptq-bias-correction",
        action="store_true",
        help="Apply LS bias correction b_hat = b + (W - W_q) @ mu (required for --gptq-moment centered)",
    )
    ap.add_argument(
        "--gptq-skip-rtn-diag",
        action="store_true",
        help="Skip diagnostic RTN k-means baseline pass during --gptq-w4 to speed up export",
    )
    ap.add_argument(
        "--no-gptq-multi-condition",
        action="store_true",
        help="Disable multi-condition room/cafe/reverb/low-SNR acoustic augmentation on --gptq-w4 calibration clips",
    )
    ap.add_argument(
        "--allow-missing-fp8-scales",
        action="store_true",
        help="Explicitly allow exporting without fp8_scales.safetensors (skips fp8 MAC law checks).",
    )
    args = ap.parse_args()
    cfg = CohereConfig.cohere_2b()
    if args.print_plan:
        payload = {
            "variant": args.variant,
            "stages": [
                {"name": f"encoder_s{i}", "layer_start": lo, "layer_end": hi, "outputs": ["enc_final"]}
                for i, (lo, hi) in enumerate(plan_runtime_ane_stages(cfg))
            ],
            "footprint_bytes": estimate_bundle_footprint_bytes(cfg, decoder_tier=PrecisionTier.Q8_CHANNEL),
            "classify_sample": {
                k: [r.value, t.value]
                for k, (r, t) in (
                    ("encoder.pre_encode.out.weight", classify_tensor_role("encoder.pre_encode.out.weight", cfg)),
                    (
                        "encoder.layers.0.feed_forward1.gate_proj.weight",
                        classify_tensor_role("encoder.layers.0.feed_forward1.gate_proj.weight", cfg),
                    ),
                    (
                        "encoder.layers.5.feed_forward1.gate_proj.weight",
                        classify_tensor_role("encoder.layers.5.feed_forward1.gate_proj.weight", cfg),
                    ),
                    ("aux_ctc.boundary_head.out.weight", classify_tensor_role("aux_ctc.boundary_head.out.weight", cfg)),
                    (
                        "transf_decoder._decoder.embedding.token_embedding.weight",
                        classify_tensor_role("transf_decoder._decoder.embedding.token_embedding.weight", cfg),
                    ),
                )
            },
        }
        print(json.dumps(payload, indent=2))
        return

    if args.model is None:
        ap.error("--model is required unless --print-plan is set")
    if args.gptq_w4:
        if args.precision != "q4":
            ap.error("--gptq-w4 requires --precision q4")
        if args.calib_dir is None and not args.calib_clips:
            ap.error("--gptq-w4 requires --calib-dir or --calib-clips")
    out_dir = args.out or (args.model / f"coreml_{args.precision}")
    bucket_tuple = tuple(int(x.strip()) for x in args.buckets.split(",") if x.strip())
    export_cohere_bundle(
        args.model,
        out_dir,
        precision=args.precision,
        buckets=bucket_tuple,
        gptq_w4=args.gptq_w4,
        calib_dir=args.calib_dir,
        calib_clips=args.calib_clips,
        gptq_damp_rel=args.gptq_damp_rel,
        gptq_block_cols=args.gptq_block_cols,
        gptq_max_frames_per_clip=args.gptq_max_frames_per_clip,
        gptq_actorder=not args.no_gptq_actorder,
        gptq_moment_mode=GptqMomentMode(args.gptq_moment),
        gptq_bias_correction=args.gptq_bias_correction,
        gptq_compute_rtn_baseline=not args.gptq_skip_rtn_diag,
        gptq_multi_condition=not args.no_gptq_multi_condition,
        gptq_oas_shrink=not args.no_gptq_oas_shrink,
        gptq_jlens=not args.no_gptq_jlens,
        gptq_split_qkv_fisher=not args.no_gptq_split_qkv,
        gptq_wk_obc=args.gptq_wk_obc,
        gptq_wk_use_col_weights=args.gptq_wk_use_col_weights,
        gptq_gptaq_alpha=args.gptq_gptaq_alpha,
        decoder_q4=args.decoder_q4,
        decoder_q4_policy=args.decoder_q4_policy,
        multifunction=args.multifunction,
        allow_missing_fp8_scales=args.allow_missing_fp8_scales,
    )


if __name__ == "__main__":
    main()
