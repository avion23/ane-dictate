"""Model-agnostic attribution (DLA, exact sub-block J-DLA), causal patching, mel occlusion, and checkpoint diffing."""

from __future__ import annotations

import inspect
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.stats import spearmanr

from ane_weights.interp.jacobian import JacobianLens, compare_jacobian_lenses
from ane_weights.interp.protocol import (
    ActivationPatch,
    AsrDecoderAdapter,
    SubblockCotangents,
    argmax_excluding_set,
    kl_divergence_from_logits_f64,
    softmax_f64,
)

_VALID_PATCH_COMPONENTS = frozenset({"ffn", "cross_head", "self_head", "hidden"})


@dataclass(frozen=True)
class LayerTrajectory:
    """Vocabulary projection readout at one decoder layer for a single decoding step."""

    layer: int
    top_tokens: tuple[tuple[int, str, float], ...]
    target_prob: float
    contrast_prob: float
    margin: float
    hidden_norm: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer": int(self.layer),
            "top_tokens": [[int(tid), str(tok), float(prob)] for tid, tok, prob in self.top_tokens],
            "target_prob": float(self.target_prob),
            "contrast_prob": float(self.contrast_prob),
            "margin": float(self.margin),
            "hidden_norm": float(self.hidden_norm),
        }


@dataclass(frozen=True)
class ComponentAttribution:
    """Exact DLA (`J = I`) and Jacobian-weighted J-DLA attribution for one embedding, head, or FFN block."""

    kind: str
    layer: int
    head: int
    dla: float
    jdla: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": str(self.kind),
            "layer": int(self.layer),
            "head": int(self.head),
            "dla": float(self.dla),
            "jdla": float(self.jdla),
        }


@dataclass(frozen=True)
class MelOcclusionResult:
    """Pure-NumPy FFT mel-band and time-segment causal occlusion sensitivity on target-vs-contrast margin."""

    step_idx: int
    target_id: int
    contrast_id: int
    baseline_margin: float
    sample_rate: int
    n_freq_bands: int
    n_time_bins: int
    freq_band_edges_hz: tuple[tuple[float, float], ...]
    freq_margin_deltas: tuple[float, ...]
    time_bin_edges_sec: tuple[tuple[float, float], ...]
    time_margin_deltas: tuple[float, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_idx": int(self.step_idx),
            "target_id": int(self.target_id),
            "contrast_id": int(self.contrast_id),
            "baseline_margin": float(self.baseline_margin),
            "sample_rate": int(self.sample_rate),
            "n_freq_bands": int(self.n_freq_bands),
            "n_time_bins": int(self.n_time_bins),
            "freq_band_edges_hz": [[float(lo), float(hi)] for lo, hi in self.freq_band_edges_hz],
            "freq_margin_deltas": [float(v) for v in self.freq_margin_deltas],
            "time_bin_edges_sec": [[float(lo), float(hi)] for lo, hi in self.time_bin_edges_sec],
            "time_margin_deltas": [float(v) for v in self.time_margin_deltas],
        }


@dataclass(frozen=True)
class StepTrace:
    """Full mechanistic trace for one decoding step (including step-0 silence / trailing steps)."""

    step_idx: int
    pos: int
    predicted_id: int
    predicted_token: str
    predicted_prob: float
    target_id: int
    contrast_id: int
    contrast_prob: float
    margin: float
    logit_lens: tuple[LayerTrajectory, ...]
    jacobian_lens: tuple[LayerTrajectory, ...] | None
    attributions: tuple[ComponentAttribution, ...]
    telescoping_error: float
    jdla_sum: float
    jdla_mode: str
    cross_attn_entropy: float
    cross_attn_centroid_frame: float
    encoder_frame_vjp_norm: tuple[float, ...]
    encoder_frame_vjp_signed: tuple[float, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_idx": int(self.step_idx),
            "pos": int(self.pos),
            "predicted_id": int(self.predicted_id),
            "predicted_token": str(self.predicted_token),
            "predicted_prob": float(self.predicted_prob),
            "target_id": int(self.target_id),
            "contrast_id": int(self.contrast_id),
            "contrast_prob": float(self.contrast_prob),
            "margin": float(self.margin),
            "logit_lens": [r.to_dict() for r in self.logit_lens],
            "jacobian_lens": None if self.jacobian_lens is None else [r.to_dict() for r in self.jacobian_lens],
            "attributions": [a.to_dict() for a in self.attributions],
            "telescoping_error": float(self.telescoping_error),
            "jdla_sum": float(self.jdla_sum),
            "jdla_mode": str(self.jdla_mode),
            "cross_attn_entropy": float(self.cross_attn_entropy),
            "cross_attn_centroid_frame": float(self.cross_attn_centroid_frame),
            "encoder_frame_vjp_norm": [float(v) for v in self.encoder_frame_vjp_norm],
            "encoder_frame_vjp_signed": [float(v) for v in self.encoder_frame_vjp_signed],
        }


@dataclass(frozen=True)
class TranscriptionTrace:
    """Single-clip end-to-end causal trace across all decode steps, frame VJPs, and optional mel occlusion."""

    text: str
    generated_ids: tuple[int, ...]
    prompt_len: int
    telescoping_max_abs_err: float
    model_family: str
    steps: tuple[StepTrace, ...]
    ctc_tokens: tuple[tuple[int, int, str, float], ...] = ()
    mean_boundary_prob: float | None = None
    mel_occlusion: MelOcclusionResult | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": str(self.text),
            "generated_ids": [int(t) for t in self.generated_ids],
            "prompt_len": int(self.prompt_len),
            "telescoping_max_abs_err": float(self.telescoping_max_abs_err),
            "model_family": str(self.model_family),
            "steps": [s.to_dict() for s in self.steps],
            "ctc_tokens": [
                [int(frame), int(tid), str(tok), float(prob)] for frame, tid, tok, prob in self.ctc_tokens
            ],
            "mean_boundary_prob": None if self.mean_boundary_prob is None else float(self.mean_boundary_prob),
            "mel_occlusion": None if self.mel_occlusion is None else self.mel_occlusion.to_dict(),
        }

    def format_summary(self) -> str:
        return format_trace_summary(
            self,
            header_prefix=f"[{self.model_family}] ",
            contrast_label="contrast_p",
            include_jdla_mode=True,
        )


def format_trace_summary(
    report: Any,
    *,
    header_prefix: str = "",
    contrast_label: str = "contrast_p",
    include_jdla_mode: bool = False,
) -> str:
    """Formats a `TranscriptionTraceReport` summary block shared by `interp` and `cohere.trace`."""
    lines = [
        f"{header_prefix}Transcription: {report.text!r} "
        f"({len(report.generated_ids)} tokens, prompt_len={report.prompt_len})",
        f"Telescoping max |err|: {report.telescoping_max_abs_err:.3e} | CTC tokens: {len(report.ctc_tokens)}"
        + ("" if report.mean_boundary_prob is None else f" | Mean boundary prob: {report.mean_boundary_prob:.4f}"),
    ]
    for step in report.steps:
        top_pos = sorted(step.attributions, key=lambda a: a.jdla, reverse=True)[:3]
        top_str = ", ".join(
            f"{a.kind}:L{a.layer}" + (f"H{a.head}" if a.head >= 0 else "") + f"={a.jdla:+.3f}"
            for a in top_pos
        )
        vjp_note = ""
        if step.encoder_frame_vjp_norm:
            peak_f = int(np.argmax(step.encoder_frame_vjp_norm))
            peak_v = step.encoder_frame_vjp_norm[peak_f]
            vjp_note = f" | peak_vjp=f{peak_f}({peak_v:.3f})"
        contrast_val = step.eos_prob if contrast_label == "eos" else step.contrast_prob
        margin_val = step.margin_vs_eos if contrast_label == "eos" else step.margin
        jdla_tag = f" ({step.jdla_mode})" if include_jdla_mode else ""
        lines.append(
            f"  step {step.step_idx} (pos {step.pos}): {step.predicted_token!r} "
            f"p={step.predicted_prob:.3f} {contrast_label}={contrast_val:.3f} margin={margin_val:+.3f} "
            f"xattn_H={step.cross_attn_entropy:.2f} centroid={step.cross_attn_centroid_frame:.1f}"
            f"{vjp_note} | top J-DLA{jdla_tag}: [{top_str}]"
        )
    return "\n".join(lines)


@dataclass(frozen=True)
class CausalPatchResult:
    """Clean -> corrupted activation patching verification against exact J-DLA predictions."""

    step_idx: int
    pos: int
    target_id: int
    contrast_id: int
    clean_margin: float
    corrupt_margin: float
    margin_gap: float
    entries: tuple[dict[str, Any], ...]
    pearson_r: float | None
    spearman_r: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_idx": int(self.step_idx),
            "pos": int(self.pos),
            "target_id": int(self.target_id),
            "contrast_id": int(self.contrast_id),
            "clean_margin": float(self.clean_margin),
            "corrupt_margin": float(self.corrupt_margin),
            "margin_gap": float(self.margin_gap),
            "entries": [dict(e) for e in self.entries],
            "pearson_r": None if self.pearson_r is None else float(self.pearson_r),
            "spearman_r": None if self.spearman_r is None else float(self.spearman_r),
        }


@dataclass(frozen=True)
class CheckpointDiffResult:
    """Head-to-head comparison between two checkpoints or adapters across clips and optional Jacobian lenses."""

    n_clips: int
    n_text_diffs: int
    mean_step0_margin_delta: float
    mean_kl: float
    max_kl: float
    clips: tuple[dict[str, Any], ...]
    lens_comparison: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_clips": int(self.n_clips),
            "n_text_diffs": int(self.n_text_diffs),
            "mean_step0_margin_delta": float(self.mean_step0_margin_delta),
            "mean_kl": float(self.mean_kl),
            "max_kl": float(self.max_kl),
            "clips": [dict(c) for c in self.clips],
            "lens_comparison": None if self.lens_comparison is None else dict(self.lens_comparison),
        }


def _select_pos_vec(arr: np.ndarray, layer: int, pos: int, *, label: str) -> np.ndarray:
    a64 = np.asarray(arr, dtype=np.float64)
    if a64.ndim == 3:
        return a64[layer, pos]
    if a64.ndim == 4:
        if a64.shape[0] != 1:
            raise ValueError(f"{label} batch dimension must be 1 for single-step attribution, got shape {a64.shape}")
        return a64[0, layer, pos]
    raise ValueError(f"{label} must be 3D or 4D, got shape {a64.shape}")


def _extract_enc_bridged(adapter: AsrDecoderAdapter, audio_or_enc: np.ndarray, *, compute_aux: bool) -> tuple[
    np.ndarray,
    tuple[tuple[int, int, str, float], ...],
    float | None,
]:
    arr = np.asarray(audio_or_enc)
    if arr.ndim == 1:
        enc_res = adapter.encode(arr, compute_aux=compute_aux)
        if isinstance(enc_res, np.ndarray):
            return np.asarray(enc_res, dtype=np.float64), (), None
        enc_bridged = np.asarray(enc_res.enc_bridged, dtype=np.float64)
        ctc_tokens = tuple(getattr(enc_res, "ctc_tokens", ()))
        bprobs = getattr(enc_res, "boundary_probs", None)
        mean_bp = None if bprobs is None else float(np.mean(np.asarray(bprobs, dtype=np.float64)))
        return enc_bridged, ctc_tokens, mean_bp
    if arr.ndim == 2:
        return np.asarray(arr, dtype=np.float64), (), None
    raise ValueError(f"Expected 1D audio PCM or 2D enc_bridged [T_enc, D], got shape {arr.shape}")


def _call_decoder_vjp(
    adapter: AsrDecoderAdapter,
    trace: Any,
    enc_bridged: np.ndarray,
    cot: np.ndarray,
    *,
    overlay: Any,
    compute_enc_grad: bool,
    return_subblock_grads: bool,
    accumulate_fp64: bool,
) -> tuple[np.ndarray, np.ndarray, SubblockCotangents | None]:
    params = inspect.signature(adapter.decoder_vjp).parameters
    kwargs: dict[str, Any] = {"overlay": overlay}
    if "compute_enc_grad" in params:
        kwargs["compute_enc_grad"] = compute_enc_grad
    if "return_subblock_grads" in params:
        kwargs["return_subblock_grads"] = return_subblock_grads
    if "accumulate_fp64" in params:
        kwargs["accumulate_fp64"] = accumulate_fp64
    out = adapter.decoder_vjp(trace, enc_bridged, cot, **kwargs)
    if isinstance(out, tuple) and len(out) == 3:
        grad_h, grad_enc, sub = out
        if sub is not None and not isinstance(sub, SubblockCotangents):
            raise TypeError(f"Expected SubblockCotangents as 3rd VJP return value, got {type(sub).__name__}")
        return np.asarray(grad_h, dtype=np.float64), np.asarray(grad_enc, dtype=np.float64), sub
    if isinstance(out, tuple) and len(out) == 2:
        grad_h, grad_enc = out
        return np.asarray(grad_h, dtype=np.float64), np.asarray(grad_enc, dtype=np.float64), None
    raise ValueError(f"decoder_vjp must return a 2-tuple or 3-tuple, got {type(out).__name__}")


def _build_layer_trajectories(
    layer_logits: np.ndarray,
    layer_hiddens: np.ndarray,
    adapter: AsrDecoderAdapter,
    *,
    target_id: int,
    contrast_id: int,
    top_k: int,
) -> tuple[LayerTrajectory, ...]:
    n_layers_plus_1, vocab_size = layer_logits.shape
    k = max(1, min(int(top_k), vocab_size))
    out: list[LayerTrajectory] = []
    for layer in range(n_layers_plus_1):
        logits_l = np.asarray(layer_logits[layer], dtype=np.float64)
        probs_l = softmax_f64(logits_l)
        if k < vocab_size:
            top_part = np.argpartition(probs_l, -k)[-k:]
            top_ids = top_part[np.argsort(probs_l[top_part])[::-1]]
        else:
            top_ids = np.argsort(probs_l)[::-1]
        top_tokens = tuple((int(tid), adapter.token_str(int(tid)), float(probs_l[int(tid)])) for tid in top_ids)
        h_norm = float(np.linalg.norm(np.asarray(layer_hiddens[layer], dtype=np.float64)))
        out.append(
            LayerTrajectory(
                layer=layer,
                top_tokens=top_tokens,
                target_prob=float(probs_l[target_id]),
                contrast_prob=float(probs_l[contrast_id]),
                margin=float(logits_l[target_id] - logits_l[contrast_id]),
                hidden_norm=h_norm,
            )
        )
    return tuple(out)


def compute_component_attributions(
    trace: Any,
    g_h_final: np.ndarray,
    *,
    step_pos: int = -1,
    lens: JacobianLens | None = None,
    subblock_grads: SubblockCotangents | None = None,
    head_scales: Mapping[tuple[str, int, int], float] | None = None,
    exact_vjp_grad_h: np.ndarray | None = None,
) -> tuple[list[ComponentAttribution], float, float]:
    """Computes exact DLA and J-DLA for `embed`, `self_head`, `cross_head`, and `ffn`.

    When `subblock_grads` is supplied, uses exact intra-layer sub-block cotangents (`after_self`, `after_cross`,
    `after_ffn`) rather than post-layer `J_{l+1}`. Returns `(attributions, telescoping_error, jdla_sum)`.
    """
    h_states = np.asarray(trace.hidden_states, dtype=np.float64)
    if h_states.ndim != 3:
        raise ValueError(f"trace.hidden_states must be 3D [L+1, T_dec, D_dec], got shape {h_states.shape}")
    n_layers_plus_1, t_dec, d_dec = h_states.shape
    n_layers = n_layers_plus_1 - 1
    pos = int(step_pos) if step_pos >= 0 else t_dec + int(step_pos)
    if not (0 <= pos < t_dec):
        raise ValueError(f"step_pos={step_pos} resolves to {pos}, out of bounds [0, {t_dec})")

    g_arr = np.asarray(g_h_final, dtype=np.float64)
    if g_arr.ndim == 2:
        if g_arr.shape != (t_dec, d_dec):
            raise ValueError(f"2D g_h_final shape {g_arr.shape} != {(t_dec, d_dec)}")
        g_vec = g_arr[pos]
    elif g_arr.ndim == 1:
        if g_arr.shape != (d_dec,):
            raise ValueError(f"1D g_h_final shape {g_arr.shape} != {(d_dec,)}")
        g_vec = g_arr
    else:
        raise ValueError(f"g_h_final must be 1D [D] or 2D [T, D], got shape {g_arr.shape}")
    if not np.all(np.isfinite(g_vec)):
        raise ValueError("g_h_final contains non-finite values")

    if lens is not None and lens.jacobians.shape[0] != n_layers_plus_1:
        raise ValueError(
            f"Lens layer count {lens.jacobians.shape[0]} does not match trace layers + 1 ({n_layers_plus_1})"
        )

    self_deltas = np.asarray(trace.self_deltas, dtype=np.float64)
    cross_deltas = np.asarray(trace.cross_deltas, dtype=np.float64)
    ffn_deltas = np.asarray(trace.ffn_deltas, dtype=np.float64)
    n_heads = int(self_deltas.shape[1])

    attributions: list[ComponentAttribution] = []

    # 1. Token embedding h_0 (ensures exact sum(dla) == dot(g_hL, h_L)).
    h0 = h_states[0, pos]
    if exact_vjp_grad_h is not None:
        g_embed = _select_pos_vec(exact_vjp_grad_h, 0, pos, label="exact_vjp_grad_h")
    elif lens is not None:
        g_embed = lens.pullback_gradient(g_vec, 0)
    else:
        g_embed = g_vec
    attributions.append(
        ComponentAttribution(
            kind="embed",
            layer=0,
            head=-1,
            dla=float(np.dot(g_vec, h0)),
            jdla=float(np.dot(g_embed, h0)),
        )
    )

    # 2. Per-layer self heads, cross heads, and FFN blocks.
    for layer in range(n_layers):
        if subblock_grads is not None:
            g_self = _select_pos_vec(subblock_grads.after_self, layer, pos, label="subblock_grads.after_self")
            g_cross = _select_pos_vec(subblock_grads.after_cross, layer, pos, label="subblock_grads.after_cross")
            g_ffn = _select_pos_vec(subblock_grads.after_ffn, layer, pos, label="subblock_grads.after_ffn")
        elif exact_vjp_grad_h is not None:
            g_layer = _select_pos_vec(exact_vjp_grad_h, layer + 1, pos, label="exact_vjp_grad_h")
            g_self = g_cross = g_ffn = g_layer
        elif lens is not None:
            g_layer = lens.pullback_gradient(g_vec, layer + 1)
            g_self = g_cross = g_ffn = g_layer
        else:
            g_self = g_cross = g_ffn = g_vec

        for head in range(n_heads):
            scale_s = 1.0 if head_scales is None else float(head_scales.get(("self", layer, head), 1.0))
            delta_s = self_deltas[layer, head, pos] * scale_s
            attributions.append(
                ComponentAttribution(
                    kind="self_head",
                    layer=layer,
                    head=head,
                    dla=float(np.dot(g_vec, delta_s)),
                    jdla=float(np.dot(g_self, delta_s)),
                )
            )

        for head in range(n_heads):
            scale_c = 1.0 if head_scales is None else float(head_scales.get(("cross", layer, head), 1.0))
            delta_c = cross_deltas[layer, head, pos] * scale_c
            attributions.append(
                ComponentAttribution(
                    kind="cross_head",
                    layer=layer,
                    head=head,
                    dla=float(np.dot(g_vec, delta_c)),
                    jdla=float(np.dot(g_cross, delta_c)),
                )
            )

        delta_f = ffn_deltas[layer, pos]
        attributions.append(
            ComponentAttribution(
                kind="ffn",
                layer=layer,
                head=-1,
                dla=float(np.dot(g_vec, delta_f)),
                jdla=float(np.dot(g_ffn, delta_f)),
            )
        )

    dla_sum = float(sum(a.dla for a in attributions))
    jdla_sum = float(sum(a.jdla for a in attributions))
    target_dot = float(np.dot(g_vec, h_states[-1, pos]))
    telescoping_error = abs(dla_sum - target_dot)
    return attributions, telescoping_error, jdla_sum


def _mel_spaced_edges_hz(f_min: float, f_max: float, n_bands: int) -> list[tuple[float, float]]:
    def _hz_to_mel(hz: float) -> float:
        return 2595.0 * math.log10(1.0 + hz / 700.0)

    def _mel_to_hz(mel: float) -> float:
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    m_lo = _hz_to_mel(f_min)
    m_hi = _hz_to_mel(f_max)
    pts = np.linspace(m_lo, m_hi, n_bands + 1, dtype=np.float64)
    hz = [_mel_to_hz(float(m)) for m in pts]
    return [(hz[i], hz[i + 1]) for i in range(n_bands)]


def compute_mel_band_occlusion(
    adapter: AsrDecoderAdapter,
    audio_pcm: np.ndarray,
    prompt: Any,
    *,
    step_idx: int = 0,
    n_freq_bands: int = 8,
    n_time_bins: int = 8,
    overlay: Any = None,
    sample_rate: int = 16000,
) -> MelOcclusionResult:
    """Measures exact target-vs-contrast margin sensitivity to pure-NumPy FFT mel bands and time bins."""
    pcm = np.asarray(audio_pcm, dtype=np.float64)
    if pcm.ndim != 1 or pcm.size < 32 or not np.all(np.isfinite(pcm)):
        raise ValueError(f"Expected finite 1D audio PCM with >= 32 samples, got shape {pcm.shape}")
    if n_freq_bands < 1 or n_time_bins < 1:
        raise ValueError(f"n_freq_bands and n_time_bins must be >= 1, got {n_freq_bands}, {n_time_bins}")
    if step_idx < 0:
        raise ValueError(f"step_idx must be >= 0, got {step_idx}")

    enc_base, _, _ = _extract_enc_bridged(adapter, pcm, compute_aux=False)
    prompt_ids = adapter.build_prompt_ids(prompt)
    prompt_len = len(prompt_ids)
    if step_idx == 0:
        token_ids = list(prompt_ids)
        pos = prompt_len - 1
    else:
        gen_ids, _, _ = adapter.decode_greedy(enc_base, prompt, max_new_tokens=step_idx, overlay=overlay)
        token_ids = list(prompt_ids) + list(gen_ids[:step_idx])
        pos = len(token_ids) - 1

    base_trace = adapter.forward_decoder(token_ids, enc_base, prompt_len=prompt_len, overlay=overlay)
    logits_base = np.asarray(base_trace.logits[pos], dtype=np.float64)
    silence_ids = adapter.silence_token_ids()
    contrast_id = int(adapter.contrast_stop_id(logits_base))
    pred_id = int(np.argmax(logits_base))
    target_id = argmax_excluding_set(logits_base, silence_ids) if pred_id in silence_ids else pred_id
    baseline_margin = float(logits_base[target_id] - logits_base[contrast_id])

    # Frequency-band occlusion via raised-cosine (Tukey) tapered FFT band-stop (partition-of-unity edges).
    spec = np.fft.rfft(pcm)
    freqs = np.fft.rfftfreq(pcm.size, d=1.0 / float(sample_rate))
    freq_edges = _mel_spaced_edges_hz(0.0, 0.5 * float(sample_rate), n_freq_bands)
    freq_deltas: list[float] = []
    for idx, (f_lo, f_hi) in enumerate(freq_edges):
        bw = max(f_hi - f_lo, 0.0)
        tw_l = 0.0 if idx == 0 else min(0.25 * bw, 0.25 * max(freq_edges[idx - 1][1] - freq_edges[idx - 1][0], 0.0))
        tw_r = (
            0.0
            if idx == n_freq_bands - 1
            else min(0.25 * bw, 0.25 * max(freq_edges[idx + 1][1] - freq_edges[idx + 1][0], 0.0))
        )
        weight = np.zeros_like(freqs, dtype=np.float64)
        core_lo = f_lo + tw_l
        core_hi = f_hi - tw_r
        if idx == n_freq_bands - 1:
            weight[(freqs >= core_lo) & (freqs <= core_hi)] = 1.0
        else:
            weight[(freqs >= core_lo) & (freqs < core_hi)] = 1.0
        if tw_l > 0.0:
            left_mask = (freqs >= f_lo - tw_l) & (freqs < core_lo)
            if np.any(left_mask):
                u_l = (freqs[left_mask] - (f_lo - tw_l)) / (2.0 * tw_l)
                weight[left_mask] = 0.5 * (1.0 - np.cos(np.pi * u_l))
        if tw_r > 0.0:
            right_mask = (freqs >= core_hi) & (freqs <= f_hi + tw_r)
            if np.any(right_mask):
                u_r = (freqs[right_mask] - core_hi) / (2.0 * tw_r)
                weight[right_mask] = 0.5 * (1.0 + np.cos(np.pi * u_r))
        masked_spec = spec * (1.0 - weight)
        occl_pcm = np.fft.irfft(masked_spec, n=pcm.size).astype(audio_pcm.dtype, copy=False)
        enc_occ, _, _ = _extract_enc_bridged(adapter, occl_pcm, compute_aux=False)
        tr_occ = adapter.forward_decoder(token_ids, enc_occ, prompt_len=prompt_len, overlay=overlay)
        lg = np.asarray(tr_occ.logits[pos], dtype=np.float64)
        freq_deltas.append(float(lg[target_id] - lg[contrast_id]) - baseline_margin)

    # Time-segment occlusion with raised-cosine (Hann) edge tapers to suppress boundary click artifacts.
    bin_bounds = np.linspace(0, pcm.size, n_time_bins + 1, dtype=np.int64)
    time_edges: list[tuple[float, float]] = []
    time_deltas: list[float] = []
    max_taper = int(round(0.010 * sample_rate))
    for b_idx in range(n_time_bins):
        s0, s1 = int(bin_bounds[b_idx]), int(bin_bounds[b_idx + 1])
        time_edges.append((s0 / float(sample_rate), s1 / float(sample_rate)))
        occl_pcm = pcm.copy()
        seg_len = s1 - s0
        if seg_len > 0:
            gain = np.zeros(seg_len, dtype=np.float64)
            taper = min(seg_len // 4, max_taper)
            if taper > 0:
                ramp = (np.arange(taper, dtype=np.float64) + 0.5) / float(taper)
                if b_idx > 0:
                    gain[:taper] = 0.5 * (1.0 + np.cos(np.pi * ramp))
                if b_idx < n_time_bins - 1:
                    gain[seg_len - taper :] = 0.5 * (1.0 - np.cos(np.pi * ramp))
            occl_pcm[s0:s1] *= gain
        enc_occ, _, _ = _extract_enc_bridged(
            adapter,
            occl_pcm.astype(audio_pcm.dtype, copy=False),
            compute_aux=False,
        )
        tr_occ = adapter.forward_decoder(token_ids, enc_occ, prompt_len=prompt_len, overlay=overlay)
        lg = np.asarray(tr_occ.logits[pos], dtype=np.float64)
        time_deltas.append(float(lg[target_id] - lg[contrast_id]) - baseline_margin)

    return MelOcclusionResult(
        step_idx=int(step_idx),
        target_id=int(target_id),
        contrast_id=int(contrast_id),
        baseline_margin=baseline_margin,
        sample_rate=int(sample_rate),
        n_freq_bands=int(n_freq_bands),
        n_time_bins=int(n_time_bins),
        freq_band_edges_hz=tuple(freq_edges),
        freq_margin_deltas=tuple(freq_deltas),
        time_bin_edges_sec=tuple(time_edges),
        time_margin_deltas=tuple(time_deltas),
    )


def trace_transcription(
    adapter: AsrDecoderAdapter,
    audio_or_enc: np.ndarray,
    prompt: Any,
    *,
    lens: JacobianLens | None = None,
    max_new_tokens: int = 128,
    top_k: int = 5,
    overlay: Any = None,
    compute_encoder_vjp: bool = True,
    use_exact_subblock_jdla: bool = True,
    mel_occlusion_bands: int = 0,
    mel_occlusion_step: int = 0,
    max_vjp_steps: int | None = None,
    sample_rate: int = 16000,
) -> TranscriptionTrace:
    """Full multi-step causal trace across every generated token with exact sub-block J-DLA and encoder VJPs."""
    raw_input = np.asarray(audio_or_enc)
    enc_bridged, ctc_tokens, mean_boundary_prob = _extract_enc_bridged(adapter, raw_input, compute_aux=True)
    gen_ids, text, trace = adapter.decode_greedy(
        enc_bridged,
        prompt,
        max_new_tokens=max_new_tokens,
        overlay=overlay,
    )

    prompt_len = int(trace.prompt_len)
    t_dec = int(trace.logits.shape[0])
    if prompt_len < 1 or prompt_len > t_dec:
        raise ValueError(f"Invalid trace prompt_len={prompt_len} for decoder length {t_dec}")

    h_states = np.asarray(trace.hidden_states, dtype=np.float64)
    reconstructed = (
        h_states[0]
        + np.sum(np.asarray(trace.self_deltas, dtype=np.float64), axis=(0, 1))
        + np.sum(np.asarray(trace.cross_deltas, dtype=np.float64), axis=(0, 1))
        + np.sum(np.asarray(trace.ffn_deltas, dtype=np.float64), axis=0)
    )
    telescoping_max_abs_err = float(np.max(np.abs(h_states[-1] - reconstructed)))

    pos_start = prompt_len - 1
    n_avail = t_dec - pos_start
    # Cover every generated token plus step 0 (even on immediate empty/EOS output) and trailing stop step if present.
    n_steps = max(1, min(n_avail, len(gen_ids) + 1))
    pos_end = pos_start + n_steps

    h_slice = h_states[:, pos_start:pos_end, :]  # [L+1, n_steps, D]
    logit_lens_logits = np.asarray(adapter.project_to_logits(h_slice, overlay=overlay), dtype=np.float64)
    jac_lens_logits = None if lens is None else lens.apply(adapter, h_slice, mode="full", overlay=overlay)

    silence_ids = adapter.silence_token_ids()
    predicted_ids: list[int] = []
    target_ids: list[int] = []
    contrast_ids: list[int] = []
    g_h_finals: list[np.ndarray] = []

    for step_idx in range(n_steps):
        pos = pos_start + step_idx
        logits_pos = np.asarray(trace.logits[pos], dtype=np.float64)
        pred_id = int(np.argmax(logits_pos))
        contrast_id = int(adapter.contrast_stop_id(logits_pos))
        target_id = argmax_excluding_set(logits_pos, silence_ids) if pred_id in silence_ids else pred_id
        predicted_ids.append(pred_id)
        target_ids.append(target_id)
        contrast_ids.append(contrast_id)
        g_h_finals.append(
            np.asarray(
                adapter.logit_diff_vjp(h_states[-1, pos], target_id, contrast_id, overlay=overlay),
                dtype=np.float64,
            )
        )

    need_vjp = compute_encoder_vjp or use_exact_subblock_jdla
    n_vjp = 0 if not need_vjp else (n_steps if max_vjp_steps is None else min(n_steps, max(0, int(max_vjp_steps))))
    grad_h_batch: np.ndarray | None = None
    grad_enc_batch: np.ndarray | None = None
    sub_batch: SubblockCotangents | None = None
    if n_vjp > 0:
        d_dec = adapter.spec.dec_hidden
        cot = np.zeros((n_vjp, t_dec, d_dec), dtype=np.float64)
        for step_idx in range(n_vjp):
            cot[step_idx, pos_start + step_idx, :] = g_h_finals[step_idx]
        grad_h_batch, grad_enc_batch, sub_batch = _call_decoder_vjp(
            adapter,
            trace,
            enc_bridged,
            cot,
            overlay=overlay,
            compute_enc_grad=compute_encoder_vjp,
            return_subblock_grads=use_exact_subblock_jdla,
            accumulate_fp64=True,
        )

    t_enc = int(trace.cross_attn_probs.shape[-1])
    frame_indices = np.arange(t_enc, dtype=np.float64)

    steps: list[StepTrace] = []
    for step_idx in range(n_steps):
        pos = pos_start + step_idx
        logits_pos = np.asarray(trace.logits[pos], dtype=np.float64)
        probs_pos = softmax_f64(logits_pos)
        pred_id = predicted_ids[step_idx]
        target_id = target_ids[step_idx]
        contrast_id = contrast_ids[step_idx]

        ll_traj = _build_layer_trajectories(
            logit_lens_logits[:, step_idx, :],
            h_slice[:, step_idx, :],
            adapter,
            target_id=target_id,
            contrast_id=contrast_id,
            top_k=top_k,
        )
        jl_traj = (
            None
            if jac_lens_logits is None
            else _build_layer_trajectories(
                jac_lens_logits[:, step_idx, :],
                h_slice[:, step_idx, :],
                adapter,
                target_id=target_id,
                contrast_id=contrast_id,
                top_k=top_k,
            )
        )

        step_sub: SubblockCotangents | None = None
        step_exact_h: np.ndarray | None = None
        if step_idx < n_vjp and use_exact_subblock_jdla:
            if sub_batch is not None:
                step_sub = SubblockCotangents(
                    after_self=sub_batch.after_self[step_idx],
                    after_cross=sub_batch.after_cross[step_idx],
                    after_ffn=sub_batch.after_ffn[step_idx],
                )
            if grad_h_batch is not None:
                step_exact_h = grad_h_batch[step_idx]

        if step_sub is not None:
            jdla_mode = "exact_subblock"
        elif step_exact_h is not None:
            jdla_mode = "exact_layer_vjp"
        elif lens is not None:
            jdla_mode = "lens"
        else:
            jdla_mode = "dla_only"

        attrs, tele_err, jdla_sum = compute_component_attributions(
            trace,
            g_h_finals[step_idx],
            step_pos=pos,
            lens=lens,
            subblock_grads=step_sub,
            exact_vjp_grad_h=step_exact_h,
        )

        xattn = np.asarray(trace.cross_attn_probs[:, :, pos, :], dtype=np.float64)
        if t_enc > 0:
            xattn_clipped = np.clip(xattn, 1e-12, 1.0)
            cross_entropy = float(np.mean(-np.sum(xattn * np.log(xattn_clipped), axis=-1)))
            cross_centroid = float(np.mean(np.sum(xattn * frame_indices[None, None, :], axis=-1)))
        else:
            cross_entropy = 0.0
            cross_centroid = 0.0

        if compute_encoder_vjp and grad_enc_batch is not None and step_idx < n_vjp:
            g_enc_step = grad_enc_batch[step_idx]  # [T_enc, D]
            vjp_norm = tuple(float(v) for v in np.linalg.norm(g_enc_step, axis=-1))
            vjp_signed = tuple(float(v) for v in np.sum(g_enc_step * enc_bridged, axis=-1))
        else:
            vjp_norm = ()
            vjp_signed = ()

        steps.append(
            StepTrace(
                step_idx=step_idx,
                pos=pos,
                predicted_id=pred_id,
                predicted_token=adapter.token_str(pred_id),
                predicted_prob=float(probs_pos[pred_id]),
                target_id=target_id,
                contrast_id=contrast_id,
                contrast_prob=float(probs_pos[contrast_id]),
                margin=float(logits_pos[target_id] - logits_pos[contrast_id]),
                logit_lens=ll_traj,
                jacobian_lens=jl_traj,
                attributions=tuple(attrs),
                telescoping_error=tele_err,
                jdla_sum=jdla_sum,
                jdla_mode=jdla_mode,
                cross_attn_entropy=cross_entropy,
                cross_attn_centroid_frame=cross_centroid,
                encoder_frame_vjp_norm=vjp_norm,
                encoder_frame_vjp_signed=vjp_signed,
            )
        )

    mel_occ: MelOcclusionResult | None = None
    if raw_input.ndim == 1 and mel_occlusion_bands > 0:
        mel_occ = compute_mel_band_occlusion(
            adapter,
            raw_input,
            prompt,
            step_idx=mel_occlusion_step,
            n_freq_bands=mel_occlusion_bands,
            n_time_bins=mel_occlusion_bands,
            overlay=overlay,
            sample_rate=sample_rate,
        )

    return TranscriptionTrace(
        text=str(text),
        generated_ids=tuple(int(t) for t in gen_ids),
        prompt_len=prompt_len,
        telescoping_max_abs_err=telescoping_max_abs_err,
        model_family=adapter.spec.model_family,
        steps=tuple(steps),
        ctc_tokens=ctc_tokens,
        mean_boundary_prob=mean_boundary_prob,
        mel_occlusion=mel_occ,
    )


def _safe_correlations(xs: Sequence[float], ys: Sequence[float]) -> tuple[float | None, float | None]:
    if len(xs) < 2:
        return None, None
    x_arr = np.asarray(xs, dtype=np.float64)
    y_arr = np.asarray(ys, dtype=np.float64)
    x_std = float(np.std(x_arr))
    y_std = float(np.std(y_arr))
    if x_std <= 1e-15 or y_std <= 1e-15:
        return None, None
    pearson = float(np.corrcoef(x_arr, y_arr)[0, 1])
    sp_res = spearmanr(x_arr, y_arr)
    spearman = float(sp_res.statistic)
    return (
        pearson if math.isfinite(pearson) else None,
        spearman if math.isfinite(spearman) else None,
    )


def run_causal_patch_experiment(
    adapter: AsrDecoderAdapter,
    clean_enc: np.ndarray,
    corrupt_enc: np.ndarray,
    prompt: Any,
    *,
    step_idx: int = 0,
    target_id: int | None = None,
    contrast_id: int | None = None,
    components: Sequence[str] = ("ffn", "cross_head", "self_head", "hidden"),
    top_k: int = 10,
    overlay: Any = None,
) -> CausalPatchResult:
    """Patches clean activations into corrupted forward passes and correlates actual restoration with exact J-DLA."""
    if step_idx < 0:
        raise ValueError(f"step_idx must be >= 0, got {step_idx}")
    comp_set = tuple(components)
    if not comp_set:
        raise ValueError("components must be non-empty")
    invalid = set(comp_set) - _VALID_PATCH_COMPONENTS
    if invalid:
        raise ValueError(f"Unknown patch components {sorted(invalid)}; valid: {sorted(_VALID_PATCH_COMPONENTS)}")

    clean_e = np.asarray(clean_enc, dtype=np.float64)
    corrupt_e = np.asarray(corrupt_enc, dtype=np.float64)
    prompt_ids = adapter.build_prompt_ids(prompt)
    prompt_len = len(prompt_ids)
    if step_idx == 0:
        token_ids = list(prompt_ids)
        pos = prompt_len - 1
    else:
        gen_clean, _, _ = adapter.decode_greedy(clean_e, prompt, max_new_tokens=step_idx, overlay=overlay)
        token_ids = list(prompt_ids) + list(gen_clean[:step_idx])
        pos = len(token_ids) - 1

    clean_trace = adapter.forward_decoder(token_ids, clean_e, prompt_len=prompt_len, overlay=overlay)
    corrupt_trace = adapter.forward_decoder(token_ids, corrupt_e, prompt_len=prompt_len, overlay=overlay)

    logits_clean = np.asarray(clean_trace.logits[pos], dtype=np.float64)
    logits_corrupt = np.asarray(corrupt_trace.logits[pos], dtype=np.float64)
    resolved_contrast = (
        int(adapter.contrast_stop_id(logits_clean)) if contrast_id is None else int(contrast_id)
    )
    if target_id is None:
        silence_ids = adapter.silence_token_ids()
        pred = int(np.argmax(logits_clean))
        resolved_target = argmax_excluding_set(logits_clean, silence_ids) if pred in silence_ids else pred
    else:
        resolved_target = int(target_id)

    clean_margin = float(logits_clean[resolved_target] - logits_clean[resolved_contrast])
    corrupt_margin = float(logits_corrupt[resolved_target] - logits_corrupt[resolved_contrast])
    margin_gap = clean_margin - corrupt_margin

    # Exact VJP at the corrupted baseline predicts first-order causal restoration for every component.
    t_dec = int(corrupt_trace.hidden_states.shape[1])
    d_dec = adapter.spec.dec_hidden
    g_h_final = np.asarray(
        adapter.logit_diff_vjp(
            corrupt_trace.hidden_states[-1, pos],
            resolved_target,
            resolved_contrast,
            overlay=overlay,
        ),
        dtype=np.float64,
    )
    cot = np.zeros((1, t_dec, d_dec), dtype=np.float64)
    cot[0, pos] = g_h_final
    grad_h, _, sub_grads = _call_decoder_vjp(
        adapter,
        corrupt_trace,
        corrupt_e,
        cot,
        overlay=overlay,
        compute_enc_grad=False,
        return_subblock_grads=True,
        accumulate_fp64=True,
    )

    n_layers = adapter.spec.dec_layers
    n_heads = adapter.spec.dec_q_heads
    candidates: list[tuple[str, int, int, float, ActivationPatch]] = []

    if "ffn" in comp_set:
        for layer in range(n_layers):
            g_f = (
                sub_grads.after_ffn[0, layer, pos]
                if sub_grads is not None
                else grad_h[0, layer + 1, pos]
            )
            clean_vec = np.asarray(clean_trace.ffn_deltas[layer, pos], dtype=np.float64)
            corrupt_vec = np.asarray(corrupt_trace.ffn_deltas[layer, pos], dtype=np.float64)
            pred = float(np.dot(g_f, clean_vec - corrupt_vec))
            candidates.append(("ffn", layer, -1, pred, ActivationPatch(ffn_deltas={(layer, pos): clean_vec})))

    if "cross_head" in comp_set:
        for layer in range(n_layers):
            g_c = (
                sub_grads.after_cross[0, layer, pos]
                if sub_grads is not None
                else grad_h[0, layer + 1, pos]
            )
            for head in range(n_heads):
                clean_vec = np.asarray(clean_trace.cross_deltas[layer, head, pos], dtype=np.float64)
                corrupt_vec = np.asarray(corrupt_trace.cross_deltas[layer, head, pos], dtype=np.float64)
                pred = float(np.dot(g_c, clean_vec - corrupt_vec))
                candidates.append(
                    (
                        "cross_head",
                        layer,
                        head,
                        pred,
                        ActivationPatch(cross_head_deltas={(layer, head, pos): clean_vec}),
                    )
                )

    if "self_head" in comp_set:
        for layer in range(n_layers):
            g_s = (
                sub_grads.after_self[0, layer, pos]
                if sub_grads is not None
                else grad_h[0, layer + 1, pos]
            )
            for head in range(n_heads):
                clean_vec = np.asarray(clean_trace.self_deltas[layer, head, pos], dtype=np.float64)
                corrupt_vec = np.asarray(corrupt_trace.self_deltas[layer, head, pos], dtype=np.float64)
                pred = float(np.dot(g_s, clean_vec - corrupt_vec))
                candidates.append(
                    (
                        "self_head",
                        layer,
                        head,
                        pred,
                        ActivationPatch(self_head_deltas={(layer, head, pos): clean_vec}),
                    )
                )

    if "hidden" in comp_set:
        for layer in range(n_layers + 1):
            g_l = grad_h[0, layer, pos]
            clean_vec = np.asarray(clean_trace.hidden_states[layer, pos], dtype=np.float64)
            corrupt_vec = np.asarray(corrupt_trace.hidden_states[layer, pos], dtype=np.float64)
            pred = float(np.dot(g_l, clean_vec - corrupt_vec))
            candidates.append(
                ("hidden", layer, -1, pred, ActivationPatch(hidden_states={(layer, pos): clean_vec}))
            )

    candidates.sort(key=lambda item: (-abs(item[3]), item[0], item[1], item[2]))
    selected = candidates[:top_k] if top_k > 0 else candidates

    entries: list[dict[str, Any]] = []
    preds: list[float] = []
    actuals: list[float] = []
    for kind, layer, head, pred_jdla, patch in selected:
        patched_trace = adapter.forward_decoder(
            token_ids,
            corrupt_e,
            prompt_len=prompt_len,
            overlay=overlay,
            patch=patch,
        )
        p_logits = np.asarray(patched_trace.logits[pos], dtype=np.float64)
        patched_margin = float(p_logits[resolved_target] - p_logits[resolved_contrast])
        actual_restoration = patched_margin - corrupt_margin
        restoration_frac = actual_restoration / margin_gap if abs(margin_gap) > 1e-12 else 0.0
        preds.append(pred_jdla)
        actuals.append(actual_restoration)
        entries.append(
            {
                "kind": kind,
                "layer": int(layer),
                "head": int(head),
                "predicted_jdla": float(pred_jdla),
                "actual_restoration": float(actual_restoration),
                "patched_margin": float(patched_margin),
                "restoration_fraction": float(restoration_frac),
            }
        )

    pearson_r, spearman_r = _safe_correlations(preds, actuals)
    return CausalPatchResult(
        step_idx=int(step_idx),
        pos=int(pos),
        target_id=resolved_target,
        contrast_id=resolved_contrast,
        clean_margin=clean_margin,
        corrupt_margin=corrupt_margin,
        margin_gap=margin_gap,
        entries=tuple(entries),
        pearson_r=pearson_r,
        spearman_r=spearman_r,
    )


def compute_teacher_forced_kl(
    adapter: AsrDecoderAdapter,
    enc_bridged: np.ndarray,
    prompt: Any,
    ref_token_ids: Sequence[int],
    *,
    overlay_before: Any = None,
    overlay_after: Any = None,
) -> dict[str, float]:
    """Evaluates exact teacher-forced per-position KL across all decode steps of `ref_token_ids`."""
    prompt_ids = adapter.build_prompt_ids(prompt)
    prompt_len = len(prompt_ids)
    if prompt_len < 1:
        raise ValueError("build_prompt_ids returned an empty prompt")
    ref_list = [int(t) for t in ref_token_ids]
    token_ids = list(prompt_ids) + (ref_list[:-1] if len(ref_list) > 1 else [])

    trace_before = adapter.forward_decoder(token_ids, enc_bridged, prompt_len=prompt_len, overlay=overlay_before)
    trace_after = adapter.forward_decoder(token_ids, enc_bridged, prompt_len=prompt_len, overlay=overlay_after)

    pos_start = prompt_len - 1
    pos_end = prompt_len + len(ref_list) - 1 if ref_list else prompt_len
    kls: list[float] = []
    for pos in range(pos_start, pos_end):
        kls.append(kl_divergence_from_logits_f64(trace_before.logits[pos], trace_after.logits[pos]))

    return {
        "step0_kl": float(kls[0]),
        "mean_kl": float(np.mean(kls)),
        "max_kl": float(np.max(kls)),
        "n_positions": len(kls),
    }


def compare_checkpoints(
    adapter_a: AsrDecoderAdapter,
    adapter_b: AsrDecoderAdapter,
    clips: Sequence[tuple[str, np.ndarray]],
    prompts: Any,
    *,
    lens_a: JacobianLens | None = None,
    lens_b: JacobianLens | None = None,
    max_new_tokens: int = 64,
    overlay_a: Any = None,
    overlay_b: Any = None,
) -> CheckpointDiffResult:
    """Compares two checkpoints/adapters on identical clips (text diff, margin shift, full-transcript KL, lens CKA)."""
    if not clips:
        raise ValueError("clips must be non-empty")
    if adapter_a.spec.dec_vocab != adapter_b.spec.dec_vocab:
        raise ValueError(
            f"Tokenizer/vocab size mismatch: adapter_a has {adapter_a.spec.dec_vocab}, "
            f"adapter_b has {adapter_b.spec.dec_vocab}"
        )
    silence_a = adapter_a.silence_token_ids()
    silence_b = adapter_b.silence_token_ids()
    if silence_a != silence_b:
        raise ValueError(f"Silence token ID mismatch: adapter_a={sorted(silence_a)} vs adapter_b={sorted(silence_b)}")
    if isinstance(prompts, Sequence) and not isinstance(prompts, (str, bytes)) and len(prompts) == len(clips):
        prompt_list = list(prompts)
    else:
        prompt_list = [prompts] * len(clips)

    clip_rows: list[dict[str, Any]] = []
    margin_deltas: list[float] = []
    mean_kls: list[float] = []
    max_kls: list[float] = []
    n_text_diffs = 0

    for (clip_name, audio_or_enc), prompt in zip(clips, prompt_list, strict=True):
        enc_a, _, _ = _extract_enc_bridged(adapter_a, audio_or_enc, compute_aux=False)
        enc_b, _, _ = _extract_enc_bridged(adapter_b, audio_or_enc, compute_aux=False)

        gen_a, text_a, trace_a = adapter_a.decode_greedy(
            enc_a, prompt, max_new_tokens=max_new_tokens, overlay=overlay_a
        )
        gen_b, text_b, trace_b = adapter_b.decode_greedy(
            enc_b, prompt, max_new_tokens=max_new_tokens, overlay=overlay_b
        )
        text_changed = str(text_a) != str(text_b)
        if text_changed:
            n_text_diffs += 1

        prompt_ids_a = adapter_a.build_prompt_ids(prompt)
        prompt_ids_b = adapter_b.build_prompt_ids(prompt)
        if list(prompt_ids_a) != list(prompt_ids_b):
            raise ValueError(
                f"Prompt token ID mismatch for clip {clip_name!r}: {list(prompt_ids_a)} vs {list(prompt_ids_b)}"
            )
        pos_a = len(prompt_ids_a) - 1
        pos_b = len(prompt_ids_b) - 1
        logits0_a = np.asarray(trace_a.logits[pos_a], dtype=np.float64)
        logits0_b = np.asarray(trace_b.logits[pos_b], dtype=np.float64)

        contrast_id = int(adapter_a.contrast_stop_id(logits0_a))
        pred_a = int(np.argmax(logits0_a))
        target_id = argmax_excluding_set(logits0_a, silence_a) if pred_a in silence_a else pred_a
        for tid in sorted({int(t) for t in prompt_ids_a} | {int(t) for t in gen_a} | {target_id, contrast_id}):
            tok_a = adapter_a.token_str(tid)
            tok_b = adapter_b.token_str(tid)
            if tok_a != tok_b:
                raise ValueError(
                    f"Tokenizer string mismatch for token ID {tid} on clip {clip_name!r}: {tok_a!r} vs {tok_b!r}"
                )

        margin_a = float(logits0_a[target_id] - logits0_a[contrast_id])
        margin_b = float(logits0_b[target_id] - logits0_b[contrast_id])
        margin_delta = margin_b - margin_a
        margin_deltas.append(margin_delta)

        # Full-transcript teacher-forced KL evaluated on adapter_a's reference token sequence.
        tf_tokens_a = list(prompt_ids_a) + (list(gen_a[:-1]) if len(gen_a) > 1 else [])
        tf_tokens_b = list(prompt_ids_b) + (list(gen_a[:-1]) if len(gen_a) > 1 else [])
        tf_trace_a = adapter_a.forward_decoder(tf_tokens_a, enc_a, prompt_len=len(prompt_ids_a), overlay=overlay_a)
        tf_trace_b = adapter_b.forward_decoder(tf_tokens_b, enc_b, prompt_len=len(prompt_ids_b), overlay=overlay_b)
        n_pos = max(1, len(gen_a))
        kls = [
            kl_divergence_from_logits_f64(
                tf_trace_a.logits[pos_a + k],
                tf_trace_b.logits[pos_b + k],
            )
            for k in range(n_pos)
        ]
        clip_step0_kl = float(kls[0])
        clip_mean_kl = float(np.mean(kls))
        clip_max_kl = float(np.max(kls))
        mean_kls.append(clip_mean_kl)
        max_kls.append(clip_max_kl)

        # Top step-0 J-DLA attribution shift.
        g_a = np.asarray(
            adapter_a.logit_diff_vjp(trace_a.hidden_states[-1, pos_a], target_id, contrast_id, overlay=overlay_a),
            dtype=np.float64,
        )
        g_b = np.asarray(
            adapter_b.logit_diff_vjp(trace_b.hidden_states[-1, pos_b], target_id, contrast_id, overlay=overlay_b),
            dtype=np.float64,
        )
        attrs_a, _, _ = compute_component_attributions(trace_a, g_a, step_pos=pos_a, lens=lens_a)
        attrs_b, _, _ = compute_component_attributions(trace_b, g_b, step_pos=pos_b, lens=lens_b)
        map_b = {(a.kind, a.layer, a.head): a.jdla for a in attrs_b}
        top_shift: dict[str, Any] = {"kind": "none", "layer": 0, "head": -1, "jdla_a": 0.0, "jdla_b": 0.0, "delta": 0.0}
        best_abs = -1.0
        for a in attrs_a:
            key = (a.kind, a.layer, a.head)
            if key not in map_b:
                continue
            delta_val = float(map_b[key] - a.jdla)
            if abs(delta_val) > best_abs:
                best_abs = abs(delta_val)
                top_shift = {
                    "kind": a.kind,
                    "layer": int(a.layer),
                    "head": int(a.head),
                    "jdla_a": float(a.jdla),
                    "jdla_b": float(map_b[key]),
                    "delta": delta_val,
                }

        clip_rows.append(
            {
                "name": str(clip_name),
                "text_a": str(text_a),
                "text_b": str(text_b),
                "text_changed": text_changed,
                "step0_margin_a": margin_a,
                "step0_margin_b": margin_b,
                "step0_margin_delta": margin_delta,
                "step0_kl": clip_step0_kl,
                "mean_kl": clip_mean_kl,
                "max_kl": clip_max_kl,
                "n_positions": n_pos,
                "top_attribution_shift": top_shift,
            }
        )

    lens_cmp = compare_jacobian_lenses(lens_a, lens_b) if (lens_a is not None and lens_b is not None) else None
    return CheckpointDiffResult(
        n_clips=len(clips),
        n_text_diffs=n_text_diffs,
        mean_step0_margin_delta=float(np.mean(margin_deltas)),
        mean_kl=float(np.mean(mean_kls)),
        max_kl=float(np.max(max_kls)),
        clips=tuple(clip_rows),
        lens_comparison=lens_cmp,
    )


__all__ = [
    "CausalPatchResult",
    "CheckpointDiffResult",
    "ComponentAttribution",
    "LayerTrajectory",
    "MelOcclusionResult",
    "StepTrace",
    "TranscriptionTrace",
    "compare_checkpoints",
    "compute_component_attributions",
    "compute_mel_band_occlusion",
    "compute_teacher_forced_kl",
    "run_causal_patch_experiment",
    "trace_transcription",
]
