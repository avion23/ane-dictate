"""Model-agnostic decoder Jacobian Lens, randomized Hutchinson sketches, and linear CKA lens comparison."""

from __future__ import annotations

import inspect
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ane_weights.interp.protocol import AsrDecoderAdapter

_LENS_SCHEMA_VERSION = 2
_VALID_LENS_MODES = frozenset({"full", "diag", "logit_lens"})
_MERGE_CONFIG_KEYS = (
    "model_family",
    "dec_layers",
    "dec_hidden",
    "dec_q_heads",
    "dec_head_dim",
    "dec_ffn",
    "dec_vocab",
    "skip_prompt",
    "skip_last",
    "has_diag",
    "has_step",
)


def _valid_position_indices(
    t_dec: int,
    prompt_len: int,
    *,
    skip_prompt: bool,
    skip_last: bool,
) -> np.ndarray:
    if t_dec < 1:
        raise ValueError(f"Decoder sequence length must be >= 1, got {t_dec}")
    if prompt_len < 0 or prompt_len > t_dec:
        raise ValueError(f"Invalid prompt_len={prompt_len} for sequence length {t_dec}")

    lo = prompt_len if skip_prompt else 0
    if skip_last:
        if skip_prompt:
            hi = t_dec - 1 if t_dec > prompt_len + 1 else t_dec
        else:
            hi = t_dec - 1 if t_dec > 1 else t_dec
    else:
        hi = t_dec

    if lo >= hi:
        fallback = max(0, prompt_len - 1) if skip_prompt else 0
        return np.array([fallback], dtype=np.int64)
    return np.arange(lo, hi, dtype=np.int64)


def _vjp_kwargs(
    adapter: AsrDecoderAdapter,
    *,
    overlay: Any,
    compute_enc_grad: bool,
    accumulate_fp64: bool,
) -> dict[str, Any]:
    params = inspect.signature(adapter.decoder_vjp).parameters
    kwargs: dict[str, Any] = {"overlay": overlay}
    if "compute_enc_grad" in params:
        kwargs["compute_enc_grad"] = compute_enc_grad
    if "accumulate_fp64" in params:
        kwargs["accumulate_fp64"] = accumulate_fp64
    return kwargs


def estimate_step_jacobians(
    jacobians: np.ndarray,
    *,
    rcond: float = 1e-8,
    return_diagnostics: bool = False,
) -> np.ndarray | tuple[np.ndarray, tuple[float, ...], tuple[float, ...]]:
    """Estimates per-layer step Jacobians `J_{l -> l+1}` solving `J_{l+1} @ S_l ~= J_l` in FP64.

    When `return_diagnostics=True`, also returns `(step_condition_numbers, step_relative_residuals)`,
    reporting `math.inf` for any rank-deficient `J_{l+1}`.
    """
    jac64 = np.asarray(jacobians, dtype=np.float64)
    if jac64.ndim != 3 or jac64.shape[0] < 2 or jac64.shape[1] != jac64.shape[2]:
        raise ValueError(f"Expected cumulative jacobians [L+1, D, D] with L >= 1, got {jac64.shape}")
    if not np.all(np.isfinite(jac64)):
        raise ValueError("Cumulative jacobians contain non-finite values")
    n_layers = jac64.shape[0] - 1
    d = jac64.shape[1]
    steps = np.empty((n_layers, d, d), dtype=np.float64)
    conds: list[float] = []
    rel_resids: list[float] = []
    eye = np.eye(d, dtype=np.float64)
    for layer in range(n_layers):
        j_cur = jac64[layer]
        j_next = jac64[layer + 1]
        if layer == n_layers - 1 and float(np.max(np.abs(j_next - eye))) <= 1e-12:
            steps[layer] = j_cur
            conds.append(1.0)
            rel_resids.append(0.0)
        else:
            sol, _, rank, sv = np.linalg.lstsq(j_next, j_cur, rcond=rcond)
            steps[layer] = sol
            if rank < d or sv.size < d or sv[-1] <= 0.0 or sv[-1] <= rcond * max(float(sv[0]), 0.0):
                conds.append(math.inf)
            else:
                conds.append(float(sv[0] / sv[-1]))
            denom = float(np.linalg.norm(j_cur, ord="fro"))
            resid = float(np.linalg.norm(j_next @ sol - j_cur, ord="fro"))
            rel_resids.append((resid / denom) if denom > 0.0 else (0.0 if resid == 0.0 else math.inf))
    if return_diagnostics:
        return steps, tuple(conds), tuple(rel_resids)
    return steps


def _effective_rank_from_sv(sv: np.ndarray) -> float:
    sv_pos = sv[sv > 0.0]
    sv_sum = float(np.sum(sv_pos))
    if sv_sum <= 0.0:
        return 0.0
    p = sv_pos / sv_sum
    return float(math.exp(float(-np.sum(p * np.log(p)))))


def _energy_rank_threshold(sv: np.ndarray, frac: float) -> float:
    if sv.size == 0:
        return 0.0
    sq = sv * sv
    total = float(np.sum(sq))
    if total <= 0.0:
        return 0.0
    cum = np.cumsum(sq) / total
    idx = int(np.searchsorted(cum, frac, side="left"))
    return float(min(idx + 1, sv.size))


@dataclass(frozen=True)
class JacobianLens:
    """Cumulative, same-position, and per-layer step decoder Jacobian Lens for any ASR decoder."""

    jacobians: np.ndarray
    diag_jacobians: np.ndarray
    step_jacobians: np.ndarray
    n_positions: int
    n_utterances: int
    model_sha256: str
    config_summary: dict[str, Any]
    step_condition_numbers: tuple[float, ...] = ()
    step_relative_residuals: tuple[float, ...] = ()

    @classmethod
    def fit(
        cls,
        adapter: AsrDecoderAdapter,
        utterances: Sequence[tuple[np.ndarray, Sequence[int], int]],
        *,
        dim_batch: int = 32,
        skip_prompt: bool = True,
        skip_last: bool = True,
        compute_diag: bool = False,
        compute_step: bool = True,
        overlay: Any = None,
        accumulate_fp64: bool = True,
    ) -> JacobianLens:
        """Fits exact expected cumulative decoder Jacobians `J_l = E[sum_{p' >= p} dh_L[p'] / dh_l[p]]`."""
        if not utterances:
            raise ValueError("utterances must be non-empty")
        if dim_batch < 1:
            raise ValueError(f"dim_batch must be >= 1, got {dim_batch}")

        spec = adapter.spec
        n_layers = spec.dec_layers
        d_dec = spec.dec_hidden
        jac_sum = np.zeros((n_layers + 1, d_dec, d_dec), dtype=np.float64)
        diag_sum = np.zeros((n_layers + 1, d_dec, d_dec), dtype=np.float64) if compute_diag else None
        total_positions = 0
        vjp_kw = _vjp_kwargs(adapter, overlay=overlay, compute_enc_grad=False, accumulate_fp64=accumulate_fp64)

        for enc_bridged, token_ids, prompt_len in utterances:
            trace = adapter.forward_decoder(token_ids, enc_bridged, prompt_len=int(prompt_len), overlay=overlay)
            t_dec = int(trace.hidden_states.shape[1])
            if trace.hidden_states.shape != (n_layers + 1, t_dec, d_dec):
                raise ValueError(
                    f"Unexpected hidden_states shape {trace.hidden_states.shape}, "
                    f"expected {(n_layers + 1, t_dec, d_dec)}"
                )
            valid_idx = _valid_position_indices(
                t_dec,
                int(prompt_len),
                skip_prompt=skip_prompt,
                skip_last=skip_last,
            )
            valid_mask = np.zeros((t_dec,), dtype=bool)
            valid_mask[valid_idx] = True
            total_positions += int(valid_idx.size)

            cot_buf = np.zeros((dim_batch, t_dec, d_dec), dtype=np.float64)
            for d0 in range(0, d_dec, dim_batch):
                d1 = min(d_dec, d0 + dim_batch)
                b = d1 - d0
                cot = cot_buf[:b]
                cot.fill(0.0)
                for k in range(b):
                    cot[k, valid_mask, d0 + k] = 1.0
                vjp_out = adapter.decoder_vjp(trace, enc_bridged, cot, **vjp_kw)
                grad_h64 = np.asarray(vjp_out[0], dtype=np.float64)
                if grad_h64.shape != (b, n_layers + 1, t_dec, d_dec):
                    raise ValueError(
                        f"Unexpected decoder_vjp grad_h shape {grad_h64.shape}, "
                        f"expected {(b, n_layers + 1, t_dec, d_dec)}"
                    )
                if not np.all(np.isfinite(grad_h64)):
                    raise ValueError("Non-finite gradient returned by decoder_vjp while fitting JacobianLens")
                pos_sum = np.sum(grad_h64[:, :, valid_mask, :], axis=2)
                jac_sum[:, d0:d1, :] += np.transpose(pos_sum, (1, 0, 2))

            if diag_sum is not None:
                tasks = [(int(p), d) for p in valid_idx for d in range(d_dec)]
                for start in range(0, len(tasks), dim_batch):
                    chunk = tasks[start : start + dim_batch]
                    b = len(chunk)
                    cot = cot_buf[:b]
                    cot.fill(0.0)
                    for k, (p, d) in enumerate(chunk):
                        cot[k, p, d] = 1.0
                    vjp_out_diag = adapter.decoder_vjp(trace, enc_bridged, cot, **vjp_kw)
                    grad_h_diag64 = np.asarray(vjp_out_diag[0], dtype=np.float64)
                    if not np.all(np.isfinite(grad_h_diag64)):
                        raise ValueError("Non-finite gradient returned by decoder_vjp while fitting diag_jacobians")
                    for k, (p, d) in enumerate(chunk):
                        diag_sum[:, d, :] += grad_h_diag64[k, :, p, :]

        if total_positions <= 0:
            raise ValueError("No valid positions were accumulated during JacobianLens.fit")

        jacobians = jac_sum / float(total_positions)
        eye = np.eye(d_dec, dtype=np.float64)
        final_err = float(np.max(np.abs(jacobians[n_layers] - eye)))
        if final_err > 1e-6:
            raise ValueError(f"Final-layer VJP sanity check failed: max|J_L - I| = {final_err:.3e} (> 1e-6)")
        jacobians[n_layers] = eye

        if diag_sum is not None:
            diag_jacobians = diag_sum / float(total_positions)
            diag_err = float(np.max(np.abs(diag_jacobians[n_layers] - eye)))
            if diag_err > 1e-6:
                raise ValueError(
                    f"Final-layer diag VJP sanity check failed: max|J_diag_L - I| = {diag_err:.3e} (> 1e-6)"
                )
            diag_jacobians[n_layers] = eye
        else:
            diag_jacobians = np.empty((0, 0, 0), dtype=np.float64)

        if compute_step:
            step_jacobians, step_conds, step_resids = estimate_step_jacobians(jacobians, return_diagnostics=True)
        else:
            step_jacobians = np.empty((0, 0, 0), dtype=np.float64)
            step_conds = ()
            step_resids = ()

        config_summary: dict[str, Any] = {
            "model_family": spec.model_family,
            "dec_layers": n_layers,
            "dec_hidden": d_dec,
            "dec_q_heads": spec.dec_q_heads,
            "dec_head_dim": spec.dec_head_dim,
            "dec_ffn": spec.dec_ffn,
            "dec_vocab": spec.dec_vocab,
            "skip_prompt": bool(skip_prompt),
            "skip_last": bool(skip_last),
            "has_diag": bool(compute_diag),
            "has_step": bool(compute_step),
        }
        return cls(
            jacobians=jacobians,
            diag_jacobians=diag_jacobians,
            step_jacobians=step_jacobians,
            n_positions=total_positions,
            n_utterances=len(utterances),
            model_sha256=str(getattr(adapter, "checkpoint_sha256", "")),
            config_summary=config_summary,
            step_condition_numbers=step_conds,
            step_relative_residuals=step_resids,
        )

    @classmethod
    def merge(cls, lenses: Sequence[JacobianLens]) -> JacobianLens:
        """Exact `n_positions`-weighted merge of multiple `JacobianLens` shards."""
        if not lenses:
            raise ValueError("lenses must be non-empty")
        first = lenses[0]
        ref_shape = first.jacobians.shape
        ref_sha = first.model_sha256
        has_diag = first.diag_jacobians.size > 0
        has_step = first.step_jacobians.size > 0
        if first.n_positions <= 0:
            raise ValueError(f"Lens n_positions must be > 0, got {first.n_positions}")

        jac_acc = np.zeros(ref_shape, dtype=np.float64)
        diag_acc = np.zeros(ref_shape, dtype=np.float64) if has_diag else None
        total_positions = 0
        total_utterances = 0

        for idx, lens in enumerate(lenses):
            if lens.jacobians.shape != ref_shape:
                raise ValueError(
                    f"Lens {idx} jacobians shape {lens.jacobians.shape} does not match expected {ref_shape}"
                )
            if lens.model_sha256 != ref_sha:
                raise ValueError(
                    f"Lens {idx} model_sha256 {lens.model_sha256!r} does not match expected {ref_sha!r}"
                )
            if lens.n_positions <= 0:
                raise ValueError(f"Lens {idx} n_positions must be > 0, got {lens.n_positions}")
            lens_has_diag = lens.diag_jacobians.size > 0
            if lens_has_diag != has_diag:
                raise ValueError(f"Lens {idx} diag_jacobians presence ({lens_has_diag}) mismatches lens 0 ({has_diag})")
            if has_diag and lens.diag_jacobians.shape != ref_shape:
                raise ValueError(
                    f"Lens {idx} diag_jacobians shape {lens.diag_jacobians.shape} does not match {ref_shape}"
                )
            lens_has_step = lens.step_jacobians.size > 0
            if lens_has_step != has_step:
                raise ValueError(f"Lens {idx} step_jacobians presence ({lens_has_step}) mismatches lens 0 ({has_step})")
            for key in _MERGE_CONFIG_KEYS:
                if key in first.config_summary or key in lens.config_summary:
                    if first.config_summary.get(key) != lens.config_summary.get(key):
                        raise ValueError(
                            f"Lens {idx} config_summary[{key!r}]={lens.config_summary.get(key)!r} "
                            f"does not match lens 0 value {first.config_summary.get(key)!r}"
                        )

            w = float(lens.n_positions)
            jac_acc += np.asarray(lens.jacobians, dtype=np.float64) * w
            if diag_acc is not None:
                diag_acc += np.asarray(lens.diag_jacobians, dtype=np.float64) * w
            total_positions += int(lens.n_positions)
            total_utterances += int(lens.n_utterances)

        d_dec = ref_shape[-1]
        eye = np.eye(d_dec, dtype=np.float64)
        merged_jac = jac_acc / float(total_positions)
        merged_jac[-1] = eye
        if diag_acc is not None:
            merged_diag = diag_acc / float(total_positions)
            merged_diag[-1] = eye
        else:
            merged_diag = np.empty((0, 0, 0), dtype=np.float64)

        if has_step:
            merged_step, merged_conds, merged_resids = estimate_step_jacobians(merged_jac, return_diagnostics=True)
        else:
            merged_step = np.empty((0, 0, 0), dtype=np.float64)
            merged_conds = ()
            merged_resids = ()
        summary = dict(first.config_summary)
        summary["has_diag"] = has_diag
        summary["has_step"] = has_step
        return cls(
            jacobians=merged_jac,
            diag_jacobians=merged_diag,
            step_jacobians=merged_step,
            n_positions=total_positions,
            n_utterances=total_utterances,
            model_sha256=ref_sha,
            config_summary=summary,
            step_condition_numbers=merged_conds,
            step_relative_residuals=merged_resids,
        )

    def _select_matrix(self, layer_idx: int, *, mode: str) -> np.ndarray | None:
        if mode not in _VALID_LENS_MODES:
            raise ValueError(f"Unknown lens mode {mode!r}; expected one of {sorted(_VALID_LENS_MODES)}")
        n_layers_plus_1 = self.jacobians.shape[0]
        if not (0 <= layer_idx < n_layers_plus_1):
            raise ValueError(f"layer_idx={layer_idx} out of bounds [0, {n_layers_plus_1})")
        if mode == "logit_lens":
            return None
        if mode == "full":
            return np.asarray(self.jacobians[layer_idx], dtype=np.float64)
        if self.diag_jacobians.shape != self.jacobians.shape:
            raise ValueError("diag_jacobians were not computed for this lens; re-fit with compute_diag=True")
        return np.asarray(self.diag_jacobians[layer_idx], dtype=np.float64)

    def project_layer(self, h: np.ndarray, layer_idx: int, *, mode: str = "full") -> np.ndarray:
        """Maps residual-stream vector(s) `h` `[..., D]` at `layer_idx` into final-layer space `h @ J_l^T`."""
        h64 = np.asarray(h, dtype=np.float64)
        d_dec = self.jacobians.shape[-1]
        if h64.ndim < 1 or h64.shape[-1] != d_dec:
            raise ValueError(f"Expected h with trailing dim {d_dec}, got shape {h64.shape}")
        j_mat = self._select_matrix(layer_idx, mode=mode)
        if j_mat is None:
            return h64.copy()
        return h64 @ j_mat.T

    def pullback_gradient(self, grad_h_final: np.ndarray, layer_idx: int, *, mode: str = "full") -> np.ndarray:
        """Pulls final-layer cotangent `grad_h_final` `[..., D]` back to `layer_idx`: `grad @ J_l` (`J_l^T g`)."""
        g64 = np.asarray(grad_h_final, dtype=np.float64)
        d_dec = self.jacobians.shape[-1]
        if g64.ndim < 1 or g64.shape[-1] != d_dec:
            raise ValueError(f"Expected grad_h_final with trailing dim {d_dec}, got shape {g64.shape}")
        j_mat = self._select_matrix(layer_idx, mode=mode)
        if j_mat is None:
            return g64.copy()
        return g64 @ j_mat

    def apply(
        self,
        adapter: AsrDecoderAdapter,
        hidden_states: np.ndarray,
        *,
        mode: str = "full",
        overlay: Any = None,
    ) -> np.ndarray:
        """Projects `hidden_states` `[L+1, ..., D]` through this lens to vocabulary logits `[L+1, ..., V]`."""
        if mode not in _VALID_LENS_MODES:
            raise ValueError(f"Unknown lens mode {mode!r}; expected one of {sorted(_VALID_LENS_MODES)}")
        h64 = np.asarray(hidden_states, dtype=np.float64)
        n_layers_plus_1, d_dec, d_in = self.jacobians.shape
        if d_dec != d_in:
            raise ValueError(f"Expected square Jacobians, got shape {self.jacobians.shape}")
        if h64.ndim < 2 or h64.shape[0] != n_layers_plus_1 or h64.shape[-1] != d_dec:
            raise ValueError(
                f"hidden_states shape {h64.shape} incompatible with jacobians shape {self.jacobians.shape}"
            )
        projected = np.stack(
            [self.project_layer(h64[layer], layer, mode=mode) for layer in range(n_layers_plus_1)],
            axis=0,
        )
        return np.asarray(adapter.project_to_logits(projected, overlay=overlay), dtype=np.float64)

    def save(self, path: str | Path) -> Path:
        """Saves this lens bit-exactly as `.npz` (`jacobians`, `diag_jacobians`, `step_jacobians`, `meta_json`)."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        def _encode_floats(vals: tuple[float, ...]) -> list[float | str]:
            return [float(v) if math.isfinite(v) else ("inf" if v > 0 else "-inf") for v in vals]

        meta = {
            "schema_version": _LENS_SCHEMA_VERSION,
            "n_positions": int(self.n_positions),
            "n_utterances": int(self.n_utterances),
            "model_sha256": str(self.model_sha256),
            "config_summary": self.config_summary,
            "step_condition_numbers": _encode_floats(self.step_condition_numbers),
            "step_relative_residuals": _encode_floats(self.step_relative_residuals),
        }
        meta_bytes = np.frombuffer(json.dumps(meta, sort_keys=True).encode("utf-8"), dtype=np.uint8)
        with out_path.open("wb") as fh:
            np.savez(
                fh,
                jacobians=np.asarray(self.jacobians, dtype=np.float64),
                diag_jacobians=np.asarray(self.diag_jacobians, dtype=np.float64),
                step_jacobians=np.asarray(self.step_jacobians, dtype=np.float64),
                meta_json=meta_bytes,
            )
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> JacobianLens:
        """Loads a `JacobianLens` from an `.npz` archive (supports both `meta_json` and legacy `metadata` keys)."""
        in_path = Path(path)
        with np.load(in_path, allow_pickle=False) as archive:
            if "jacobians" not in archive:
                raise KeyError(f"{in_path}: missing required array 'jacobians'")
            jacobians = np.array(archive["jacobians"], copy=True)
            diag_jacobians = (
                np.array(archive["diag_jacobians"], copy=True)
                if "diag_jacobians" in archive
                else np.empty((0, 0, 0), dtype=np.float64)
            )
            step_jacobians = (
                np.array(archive["step_jacobians"], copy=True)
                if "step_jacobians" in archive
                else np.empty((0, 0, 0), dtype=np.float64)
            )
            meta_key = "meta_json" if "meta_json" in archive else ("metadata" if "metadata" in archive else None)
            if meta_key is None:
                raise KeyError(f"{in_path}: missing required metadata array ('meta_json' or 'metadata')")
            raw_meta = archive[meta_key]
            if raw_meta.dtype == np.uint8:
                meta_str = bytes(raw_meta.tolist()).decode("utf-8")
            else:
                meta_str = str(raw_meta.item())
        meta = json.loads(meta_str)
        if not isinstance(meta, dict):
            raise ValueError(f"{in_path}: metadata must decode to a JSON object")
        def _decode_floats(raw: Any) -> tuple[float, ...]:
            if not raw:
                return ()
            return tuple(float(v) for v in raw)

        return cls(
            jacobians=jacobians,
            diag_jacobians=diag_jacobians,
            step_jacobians=step_jacobians,
            n_positions=int(meta["n_positions"]),
            n_utterances=int(meta["n_utterances"]),
            model_sha256=str(meta["model_sha256"]),
            config_summary=dict(meta.get("config_summary", {})),
            step_condition_numbers=_decode_floats(meta.get("step_condition_numbers")),
            step_relative_residuals=_decode_floats(meta.get("step_relative_residuals")),
        )

    def layer_spectral_stats(self) -> list[dict[str, float]]:
        """Per-layer spectral, conditioning, rank, symmetry, and cross-position coupling diagnostics."""
        n_layers_plus_1, d_dec, _ = self.jacobians.shape
        sqrt_d = math.sqrt(float(d_dec))
        has_diag = self.diag_jacobians.shape == self.jacobians.shape
        stats: list[dict[str, float]] = []

        for layer in range(n_layers_plus_1):
            j_mat = np.asarray(self.jacobians[layer], dtype=np.float64)
            sv = np.linalg.svd(j_mat, compute_uv=False)
            frob = float(np.linalg.norm(j_mat, ord="fro"))
            top_sv = float(sv[0]) if sv.size > 0 else 0.0
            min_sv = float(sv[-1]) if sv.size > 0 else 0.0
            cond = math.inf if (top_sv <= 0.0 or min_sv <= 1e-12 * top_sv) else (top_sv / min_sv)
            eff_rank = _effective_rank_from_sv(sv)
            rank_90 = _energy_rank_threshold(sv, 0.90)
            rank_99 = _energy_rank_threshold(sv, 0.99)
            trace_val = float(np.trace(j_mat))
            id_cos = trace_val / (frob * sqrt_d) if frob > 0.0 and sqrt_d > 0.0 else 0.0
            skew_frob = float(np.linalg.norm(j_mat - j_mat.T, ord="fro"))
            non_normality = skew_frob / max(frob, 1e-12)

            row: dict[str, float] = {
                "layer": float(layer),
                "frob_norm": frob,
                "top_singular_value": top_sv,
                "min_singular_value": min_sv,
                "condition_number": float(cond),
                "effective_rank": eff_rank,
                "rank_90": rank_90,
                "rank_99": rank_99,
                "identity_cosine": float(id_cos),
                "non_normality": float(non_normality),
            }
            if has_diag:
                d_mat = np.asarray(self.diag_jacobians[layer], dtype=np.float64)
                d_sv = np.linalg.svd(d_mat, compute_uv=False)
                d_frob = float(np.linalg.norm(d_mat, ord="fro"))
                d_top_sv = float(d_sv[0]) if d_sv.size > 0 else 0.0
                d_eff_rank = _effective_rank_from_sv(d_sv)
                d_id_cos = float(np.trace(d_mat)) / (d_frob * sqrt_d) if d_frob > 0.0 and sqrt_d > 0.0 else 0.0
                diff_frob = float(np.linalg.norm(j_mat - d_mat, ord="fro"))
                row["cross_pos_coupling"] = float(diff_frob / max(frob, 1e-12))
                row["diag_top_singular_value"] = d_top_sv
                row["diag_effective_rank"] = d_eff_rank
                row["diag_identity_cosine"] = float(d_id_cos)
            stats.append(row)
        return stats


def estimate_jacobian_sketch(
    adapter: AsrDecoderAdapter,
    utterances: Sequence[tuple[np.ndarray, Sequence[int], int]],
    *,
    n_probes: int = 16,
    seed: int = 0,
    skip_prompt: bool = True,
    skip_last: bool = True,
    overlay: Any = None,
    accumulate_fp64: bool = True,
) -> dict[str, Any]:
    """Fast `O(n_probes)` Hutchinson / Rademacher sketch estimator for per-layer Jacobian spectral statistics."""
    if not utterances:
        raise ValueError("utterances must be non-empty")
    if n_probes < 1:
        raise ValueError(f"n_probes must be >= 1, got {n_probes}")

    spec = adapter.spec
    n_layers = spec.dec_layers
    d_dec = spec.dec_hidden
    rng = np.random.default_rng(seed)
    # Rademacher +/-1 probes yield zero-variance trace/Frobenius on I_D and minimal variance on general J.
    omega = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=(n_probes, d_dec))

    sketch_sum = np.zeros((n_layers + 1, n_probes, d_dec), dtype=np.float64)
    total_positions = 0
    vjp_kw = _vjp_kwargs(adapter, overlay=overlay, compute_enc_grad=False, accumulate_fp64=accumulate_fp64)

    for enc_bridged, token_ids, prompt_len in utterances:
        trace = adapter.forward_decoder(token_ids, enc_bridged, prompt_len=int(prompt_len), overlay=overlay)
        t_dec = int(trace.hidden_states.shape[1])
        valid_idx = _valid_position_indices(
            t_dec,
            int(prompt_len),
            skip_prompt=skip_prompt,
            skip_last=skip_last,
        )
        valid_mask = np.zeros((t_dec,), dtype=bool)
        valid_mask[valid_idx] = True
        total_positions += int(valid_idx.size)

        cot = np.zeros((n_probes, t_dec, d_dec), dtype=np.float64)
        cot[:, valid_mask, :] = omega[:, None, :]
        vjp_out = adapter.decoder_vjp(trace, enc_bridged, cot, **vjp_kw)
        grad_h64 = np.asarray(vjp_out[0], dtype=np.float64)
        if not np.all(np.isfinite(grad_h64)):
            raise ValueError("Non-finite gradient returned by decoder_vjp during estimate_jacobian_sketch")
        # Sum over valid positions -> [n_probes, L+1, D] -> [L+1, n_probes, D]
        pos_sum = np.sum(grad_h64[:, :, valid_mask, :], axis=2)
        sketch_sum += np.transpose(pos_sum, (1, 0, 2))

    if total_positions <= 0:
        raise ValueError("No valid positions were accumulated during estimate_jacobian_sketch")

    y_layers = sketch_sum / float(total_positions)  # Y_l = Omega @ J_l
    u_om, s_om, _ = np.linalg.svd(omega, full_matrices=False)
    keep = s_om > (1e-10 * float(s_om[0]) if s_om.size > 0 else 0.0)
    inv_s_u_t = (u_om[:, keep] / s_om[keep]).T  # Maps Y_l -> V_r^T @ J_l (orthonormal row projection of J_l)
    sqrt_d = math.sqrt(float(d_dec))

    layer_reports: list[dict[str, float]] = []
    for layer in range(n_layers + 1):
        y_l = y_layers[layer]
        frob_sq = float(np.sum(y_l * y_l) / float(n_probes))
        frob_est = math.sqrt(max(0.0, frob_sq))
        trace_est = float(np.sum(omega * y_l) / float(n_probes))
        id_cos = trace_est / (frob_est * sqrt_d) if frob_est > 0.0 and sqrt_d > 0.0 else 0.0

        # Deterministic lower bound on top singular value via orthonormalized probe subspace.
        sub_proj = inv_s_u_t @ y_l
        sv_sub = np.linalg.svd(sub_proj, compute_uv=False)
        top_sv_lb = float(sv_sub[0]) if sv_sub.size > 0 else 0.0
        eff_rank_proxy = _effective_rank_from_sv(sv_sub)
        stable_rank_proxy = float(frob_sq / max(top_sv_lb * top_sv_lb, 1e-12)) if frob_sq > 0.0 else 0.0

        layer_reports.append(
            {
                "layer": float(layer),
                "frob_norm": frob_est,
                "top_singular_value_lb": top_sv_lb,
                "effective_rank_proxy": eff_rank_proxy,
                "stable_rank_proxy": stable_rank_proxy,
                "identity_cosine": float(id_cos),
                "trace_est": trace_est,
            }
        )

    return {
        "n_probes": int(n_probes),
        "n_positions": int(total_positions),
        "n_utterances": len(utterances),
        "seed": int(seed),
        "layers": layer_reports,
    }


def linear_cka(a: np.ndarray, b: np.ndarray) -> float:
    """Centered linear CKA (Kornblith et al., 2019), invariant to orthogonal rotations and positive scaling."""
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 2:
        raise ValueError(f"linear_cka expects 2D matrices, got shapes {x.shape} and {y.shape}")
    if x.shape[0] != y.shape[0] or x.shape[0] < 2:
        raise ValueError(f"linear_cka requires matching row counts >= 2, got {x.shape[0]} and {y.shape[0]}")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        raise ValueError("linear_cka received non-finite inputs")

    xc = x - np.mean(x, axis=0, keepdims=True)
    yc = y - np.mean(y, axis=0, keepdims=True)
    cross = yc.T @ xc
    num = float(np.sum(cross * cross))
    xx = xc.T @ xc
    yy = yc.T @ yc
    norm_x = math.sqrt(max(0.0, float(np.sum(xx * xx))))
    norm_y = math.sqrt(max(0.0, float(np.sum(yy * yy))))
    denom = norm_x * norm_y
    if denom <= 1e-30:
        return 1.0 if (norm_x <= 1e-30 and norm_y <= 1e-30) else 0.0
    val = num / denom
    return float(min(1.0, max(0.0, val)))


def compare_jacobian_lenses(lens_a: JacobianLens, lens_b: JacobianLens) -> dict[str, Any]:
    """Compares two `JacobianLens` objects layer-by-layer (Frobenius diff, cosine, linear CKA, spectral shift)."""
    if lens_a.jacobians.shape != lens_b.jacobians.shape:
        raise ValueError(
            f"Cannot compare JacobianLens shapes {lens_a.jacobians.shape} vs {lens_b.jacobians.shape}"
        )
    stats_a = lens_a.layer_spectral_stats()
    stats_b = lens_b.layer_spectral_stats()
    n_layers_plus_1 = lens_a.jacobians.shape[0]

    per_layer: list[dict[str, float]] = []
    rel_diffs: list[float] = []
    cosines: list[float] = []
    ckas: list[float] = []

    for layer in range(n_layers_plus_1):
        ja = np.asarray(lens_a.jacobians[layer], dtype=np.float64)
        jb = np.asarray(lens_b.jacobians[layer], dtype=np.float64)
        fa = float(np.linalg.norm(ja, ord="fro"))
        fb = float(np.linalg.norm(jb, ord="fro"))
        diff_frob = float(np.linalg.norm(ja - jb, ord="fro"))
        rel_diff = diff_frob / max(fa, 1e-12)
        cos_align = float(np.sum(ja * jb)) / max(fa * fb, 1e-12)
        cka_val = linear_cka(ja, jb)

        rel_diffs.append(rel_diff)
        cosines.append(cos_align)
        ckas.append(cka_val)
        per_layer.append(
            {
                "layer": float(layer),
                "rel_frob_diff": float(rel_diff),
                "cosine_alignment": float(cos_align),
                "linear_cka": float(cka_val),
                "frob_norm_delta": float(stats_b[layer]["frob_norm"] - stats_a[layer]["frob_norm"]),
                "top_sv_delta": float(stats_b[layer]["top_singular_value"] - stats_a[layer]["top_singular_value"]),
                "effective_rank_delta": float(stats_b[layer]["effective_rank"] - stats_a[layer]["effective_rank"]),
                "identity_cosine_delta": float(
                    stats_b[layer]["identity_cosine"] - stats_a[layer]["identity_cosine"]
                ),
            }
        )

    return {
        "n_layers": n_layers_plus_1 - 1,
        "mean_rel_frob_diff": float(np.mean(rel_diffs)),
        "max_rel_frob_diff": float(np.max(rel_diffs)),
        "mean_cosine_alignment": float(np.mean(cosines)),
        "mean_linear_cka": float(np.mean(ckas)),
        "min_linear_cka": float(np.min(ckas)),
        "layers": per_layer,
    }


__all__ = [
    "JacobianLens",
    "compare_jacobian_lenses",
    "estimate_jacobian_sketch",
    "estimate_step_jacobians",
    "linear_cka",
]
