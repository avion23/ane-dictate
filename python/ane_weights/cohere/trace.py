"""Cohere Transcribe 2.0 Jacobian Lens, causal logit attribution, tracing, and Calm-Whisper head auditing.

Delegates all model-agnostic Jacobian Lens, attribution, and FP64 probability math to `ane_weights.interp`
via `CohereAsrAdapter` while preserving 100% backward compatibility for Cohere callers.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from ane_weights.cohere.adapter import (
    CohereAsrAdapter,
    tokenizer_contrast_stop_id,
    tokenizer_is_empty_output,
    tokenizer_silence_ids,
)
from ane_weights.cohere.reference import WeightOverlay, rmsnorm_vjp
from ane_weights.cohere.spec import PromptSpec
from ane_weights.interp.attribution import (
    ComponentAttribution,
    LayerTrajectory,
    StepTrace,
    _call_decoder_vjp,
)
from ane_weights.interp.attribution import (
    compute_component_attributions as _interp_compute_component_attributions,
)
from ane_weights.interp.attribution import (
    trace_transcription as _interp_trace_transcription,
)
from ane_weights.interp.jacobian import JacobianLens
from ane_weights.interp.protocol import (
    AsrDecoderAdapter,
    SubblockCotangents,
    argmax_excluding_set,
    kl_divergence_from_logits_f64,
    log_softmax_f64,
)


class TokenizerProtocol(Protocol):
    """Minimal tokenizer contract required from `CohereReferenceModel.tokenizer`."""

    @property
    def eos_id(self) -> int: ...

    @property
    def nospeech_id(self) -> int | None: ...

    @property
    def vocab_size(self) -> int: ...

    def id_to_token(self, tid: int) -> str: ...

    def decode(self, ids: Sequence[int]) -> str: ...

    def build_prompt_ids(self, prompt: PromptSpec) -> list[int]: ...


class EncoderTraceProtocol(Protocol):
    """Structural contract for `CohereReferenceModel.encode()` output."""

    mel: np.ndarray
    enc_out: np.ndarray
    enc_bridged: np.ndarray
    ctc_logits: np.ndarray | None
    ctc_tokens: tuple[tuple[int, int, str, float], ...]
    boundary_probs: np.ndarray | None
    layer_rms: np.ndarray


class DecoderForwardTraceProtocol(Protocol):
    """Structural contract for `CohereReferenceModel.forward_decoder()` output."""

    token_ids: Sequence[int]
    prompt_len: int
    hidden_states: np.ndarray
    final_normed: np.ndarray
    logits: np.ndarray
    self_deltas: np.ndarray
    cross_deltas: np.ndarray
    ffn_deltas: np.ndarray
    self_attn_probs: np.ndarray
    cross_attn_probs: np.ndarray
    layer_caches: Any


class CohereReferenceProtocol(Protocol):
    """Structural contract satisfied by `CohereReferenceModel` (`reference.py`) and synthetic test doubles."""

    cfg: Any
    tokenizer: TokenizerProtocol
    checkpoint_sha256: str

    def unembed_matrix(self, *, overlay: Any = None) -> np.ndarray: ...

    def final_norm_weight(self, *, overlay: Any = None) -> np.ndarray: ...

    def encode(
        self, pcm: np.ndarray, *, overlay: Any = None, compute_aux: bool = True
    ) -> EncoderTraceProtocol: ...

    def forward_decoder(
        self,
        token_ids: Sequence[int],
        enc_bridged: np.ndarray,
        *,
        prompt_len: int = 6,
        overlay: Any = None,
    ) -> DecoderForwardTraceProtocol: ...

    def decode_greedy(
        self,
        enc_bridged: np.ndarray,
        prompt: PromptSpec,
        *,
        max_new_tokens: int = 128,
        overlay: Any = None,
    ) -> tuple[list[int], str, DecoderForwardTraceProtocol]: ...

    def decoder_vjp(
        self,
        trace: DecoderForwardTraceProtocol,
        enc_bridged: np.ndarray,
        cotangent_h_final: np.ndarray,
        *,
        overlay: Any = None,
    ) -> tuple[np.ndarray, np.ndarray]: ...


@dataclass(frozen=True)
class _HeadScaleOverlay:
    """Fallback weight overlay matching `WeightOverlay(head_scales=..., delta_weights={})`."""

    head_scales: dict[tuple[str, int, int], float]
    delta_weights: dict[str, np.ndarray] = field(default_factory=dict)


def _as_adapter(model: CohereReferenceProtocol | AsrDecoderAdapter | Any) -> AsrDecoderAdapter:
    if isinstance(model, AsrDecoderAdapter):
        return model
    return CohereAsrAdapter(model)


def rmsnorm_vjp_local(x: np.ndarray, weight: np.ndarray, grad_out: np.ndarray, eps: float) -> np.ndarray:
    """Exact analytical FP64 VJP of `y = RMSNorm(x; weight, eps)` delegating to `reference.rmsnorm_vjp`."""
    return rmsnorm_vjp(x, weight, grad_out, eps)


def _log_softmax(logits: np.ndarray) -> np.ndarray:
    return log_softmax_f64(logits)


def _argmax_excluding_set(logits: np.ndarray, excluded: frozenset[int]) -> int:
    return argmax_excluding_set(logits, excluded)


def _silence_token_ids(tokenizer: TokenizerProtocol) -> frozenset[int]:
    return tokenizer_silence_ids(tokenizer)


def _best_silence_contrast_id(logits0: np.ndarray, tokenizer: TokenizerProtocol) -> int:
    return tokenizer_contrast_stop_id(logits0, tokenizer)


def _is_hallucination_step0(
    gen_ids: Sequence[int],
    logits0: np.ndarray,
    eos_id: int,
    *,
    text: str | None = None,
    silence_ids: frozenset[int] | None = None,
) -> bool:
    """Detects true non-speech hallucinations (complement of Cohere's silence basin)."""
    s_ids = frozenset({int(eos_id)}) if silence_ids is None else silence_ids
    return not tokenizer_is_empty_output(gen_ids, "" if text is None else text, s_ids, logits0=logits0)


def _extract_ffn_inputs(trace: DecoderForwardTraceProtocol, layer: int) -> tuple[np.ndarray, str]:
    """Extracts per-token SwiGLU `down_proj` inputs via `CohereAsrAdapter` rules; fails loudly if cache is missing."""
    from ane_weights.cohere.adapter import _DIRECT_FFN_MID_KEYS, _silu_f64

    caches = getattr(trace, "layer_caches", None)
    if caches is not None and 0 <= layer < len(caches) and caches[layer] is not None:
        cache = caches[layer]
        if isinstance(cache, dict):
            for key in _DIRECT_FFN_MID_KEYS:
                if key in cache and cache[key] is not None:
                    return np.asarray(cache[key], dtype=np.float64), "down_proj"
            if cache.get("ffn_silu_gate") is not None and cache.get("ffn_up") is not None:
                mid = np.asarray(cache["ffn_silu_gate"], dtype=np.float64) * np.asarray(
                    cache["ffn_up"], dtype=np.float64
                )
                return mid, "down_proj"
            for g_key, u_key in (("ffn_gate", "ffn_up"), ("gate", "up")):
                if cache.get(g_key) is not None and cache.get(u_key) is not None:
                    return _silu_f64(cache[g_key]) * np.asarray(cache[u_key], dtype=np.float64), "down_proj"
        else:
            silu_val = getattr(cache, "ffn_silu_gate", None)
            up_val = getattr(cache, "ffn_up", None)
            if silu_val is not None and up_val is not None:
                return np.asarray(silu_val, dtype=np.float64) * np.asarray(up_val, dtype=np.float64), "down_proj"
            for key in _DIRECT_FFN_MID_KEYS:
                val = getattr(cache, key, None)
                if val is not None:
                    return np.asarray(val, dtype=np.float64), "down_proj"
            for g_key, u_key in (("ffn_gate", "ffn_up"), ("gate", "up")):
                g_val = getattr(cache, g_key, None)
                u_val = getattr(cache, u_key, None)
                if g_val is not None and u_val is not None:
                    return _silu_f64(g_val) * np.asarray(u_val, dtype=np.float64), "down_proj"
    raise KeyError(f"trace.layer_caches[{layer}] lacks SwiGLU down_proj inputs")


def _make_head_ablation_overlay(
    kind: str,
    layer: int,
    head: int,
    overlay_builder: Callable[[dict[tuple[str, int, int], float]], Any] | None,
) -> Any:
    head_scales = {(kind, int(layer), int(head)): 0.0}
    if overlay_builder is not None:
        return overlay_builder(head_scales)
    return WeightOverlay(head_scales=head_scales, delta_weights={})


def _map_interp_kind(kind: str) -> str:
    if kind == "self_head":
        return "self"
    if kind == "cross_head":
        return "cross"
    return kind


@dataclass(frozen=True)
class CohereJacobianLens(JacobianLens):
    """Cumulative, same-position, and step decoder Jacobian Lens for Cohere Transcribe 2.0.

    Subclasses `ane_weights.interp.JacobianLens` and accepts either `CohereReferenceModel` or `AsrDecoderAdapter`.
    """

    @classmethod
    def fit(  # type: ignore[override]
        cls,
        model: CohereReferenceProtocol | AsrDecoderAdapter,
        utterances: Sequence[tuple[np.ndarray, Sequence[int], int]],
        *,
        dim_batch: int = 32,
        skip_prompt: bool = True,
        skip_last: bool = True,
        compute_diag: bool = False,
        compute_step: bool = True,
        overlay: Any = None,
        accumulate_fp64: bool = True,
    ) -> CohereJacobianLens:
        """Fits exact expected cumulative decoder Jacobians via `JacobianLens.fit`."""
        adapter = _as_adapter(model)
        return super().fit(
            adapter,
            utterances,
            dim_batch=dim_batch,
            skip_prompt=skip_prompt,
            skip_last=skip_last,
            compute_diag=compute_diag,
            compute_step=compute_step,
            overlay=overlay,
            accumulate_fp64=accumulate_fp64,
        )

    def apply(  # type: ignore[override]
        self,
        model: CohereReferenceProtocol | AsrDecoderAdapter,
        hidden_states: np.ndarray,
        *,
        mode: str = "full",
        overlay: Any = None,
    ) -> np.ndarray:
        """Projects residual stream `hidden_states` `[L_dec + 1, ..., D_dec]` to logits `[L_dec + 1, ..., V]`."""
        adapter = _as_adapter(model)
        return super().apply(adapter, hidden_states, mode=mode, overlay=overlay)


@dataclass(frozen=True)
class LayerReadout:
    """Vocabulary projection readout at one decoder layer for a single decoding step."""

    layer: int
    top_tokens: tuple[tuple[int, str, float], ...]
    target_prob: float
    eos_prob: float
    margin_vs_eos: float

    @classmethod
    def from_trajectory(cls, traj: LayerTrajectory) -> LayerReadout:
        return cls(
            layer=traj.layer,
            top_tokens=traj.top_tokens,
            target_prob=traj.target_prob,
            eos_prob=traj.contrast_prob,
            margin_vs_eos=traj.margin,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer": int(self.layer),
            "top_tokens": [[int(tid), str(tok), float(prob)] for tid, tok, prob in self.top_tokens],
            "target_prob": float(self.target_prob),
            "eos_prob": float(self.eos_prob),
            "margin_vs_eos": float(self.margin_vs_eos),
        }


@dataclass(frozen=True)
class TokenTraceStep:
    """Full mechanistic trace for one decoding step (including step-0 EOS / non-speech clips)."""

    step_idx: int
    pos: int
    predicted_id: int
    predicted_token: str
    predicted_prob: float
    eos_prob: float
    margin_vs_eos: float
    logit_lens: tuple[LayerReadout, ...]
    jacobian_lens: tuple[LayerReadout, ...] | None
    attributions: tuple[ComponentAttribution, ...]
    cross_attn_entropy: float
    cross_attn_centroid_frame: float
    encoder_frame_vjp_norm: tuple[float, ...]

    @classmethod
    def from_step_trace(cls, step: StepTrace) -> TokenTraceStep:
        mapped_attrs = tuple(
            ComponentAttribution(
                kind=_map_interp_kind(a.kind),
                layer=a.layer,
                head=a.head,
                dla=a.dla,
                jdla=a.jdla,
            )
            for a in step.attributions
            if a.kind != "embed"
        )
        return cls(
            step_idx=step.step_idx,
            pos=step.pos,
            predicted_id=step.predicted_id,
            predicted_token=step.predicted_token,
            predicted_prob=step.predicted_prob,
            eos_prob=step.contrast_prob,
            margin_vs_eos=step.margin,
            logit_lens=tuple(LayerReadout.from_trajectory(r) for r in step.logit_lens),
            jacobian_lens=(
                None
                if step.jacobian_lens is None
                else tuple(LayerReadout.from_trajectory(r) for r in step.jacobian_lens)
            ),
            attributions=mapped_attrs,
            cross_attn_entropy=step.cross_attn_entropy,
            cross_attn_centroid_frame=step.cross_attn_centroid_frame,
            encoder_frame_vjp_norm=step.encoder_frame_vjp_norm,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_idx": int(self.step_idx),
            "pos": int(self.pos),
            "predicted_id": int(self.predicted_id),
            "predicted_token": str(self.predicted_token),
            "predicted_prob": float(self.predicted_prob),
            "eos_prob": float(self.eos_prob),
            "margin_vs_eos": float(self.margin_vs_eos),
            "logit_lens": [r.to_dict() for r in self.logit_lens],
            "jacobian_lens": None if self.jacobian_lens is None else [r.to_dict() for r in self.jacobian_lens],
            "attributions": [a.to_dict() for a in self.attributions],
            "cross_attn_entropy": float(self.cross_attn_entropy),
            "cross_attn_centroid_frame": float(self.cross_attn_centroid_frame),
            "encoder_frame_vjp_norm": [float(v) for v in self.encoder_frame_vjp_norm],
        }


@dataclass(frozen=True)
class TranscriptionTraceReport:
    """Single-clip end-to-end causal trace report covering encoder aux heads, decoder lens, and frame VJPs."""

    text: str
    generated_ids: tuple[int, ...]
    prompt_len: int
    telescoping_max_abs_err: float
    ctc_tokens: tuple[tuple[int, int, str, float], ...]
    mean_boundary_prob: float | None
    steps: tuple[TokenTraceStep, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": str(self.text),
            "generated_ids": [int(t) for t in self.generated_ids],
            "prompt_len": int(self.prompt_len),
            "telescoping_max_abs_err": float(self.telescoping_max_abs_err),
            "ctc_tokens": [
                [int(frame), int(tid), str(tok), float(prob)] for frame, tid, tok, prob in self.ctc_tokens
            ],
            "mean_boundary_prob": None if self.mean_boundary_prob is None else float(self.mean_boundary_prob),
            "steps": [s.to_dict() for s in self.steps],
        }

    def format_summary(self) -> str:
        lines = [
            f"Transcription: {self.text!r} ({len(self.generated_ids)} tokens, prompt_len={self.prompt_len})",
            f"Telescoping max |err|: {self.telescoping_max_abs_err:.3e} | CTC tokens: {len(self.ctc_tokens)}"
            + ("" if self.mean_boundary_prob is None else f" | Mean boundary prob: {self.mean_boundary_prob:.4f}"),
        ]
        for step in self.steps:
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
            lines.append(
                f"  step {step.step_idx} (pos {step.pos}): {step.predicted_token!r} "
                f"p={step.predicted_prob:.3f} eos={step.eos_prob:.3f} margin={step.margin_vs_eos:+.3f} "
                f"xattn_H={step.cross_attn_entropy:.2f} centroid={step.cross_attn_centroid_frame:.1f}"
                f"{vjp_note} | top J-DLA: [{top_str}]"
            )
        return "\n".join(lines)


def compute_component_attributions(
    model: CohereReferenceProtocol | AsrDecoderAdapter,
    trace: DecoderForwardTraceProtocol,
    step_pos: int,
    target_id: int,
    contrast_id: int,
    *,
    lens: JacobianLens | None = None,
    overlay: Any = None,
    subblock_grads: SubblockCotangents | None = None,
    exact_vjp_grad_h: np.ndarray | None = None,
) -> tuple[ComponentAttribution, ...]:
    """Computes exact DLA (`J = I`) and J-DLA for every self head, cross head, and FFN block via `interp`."""
    adapter = _as_adapter(model)
    h_l_final = np.asarray(trace.hidden_states[-1, step_pos], dtype=np.float64)
    g_h_l = adapter.logit_diff_vjp(h_l_final, target_id, contrast_id, overlay=overlay)
    raw_attrs, _, _ = _interp_compute_component_attributions(
        trace,
        g_h_l,
        step_pos=step_pos,
        lens=lens,
        subblock_grads=subblock_grads,
        exact_vjp_grad_h=exact_vjp_grad_h,
    )
    return tuple(
        ComponentAttribution(
            kind=_map_interp_kind(a.kind),
            layer=a.layer,
            head=a.head,
            dla=a.dla,
            jdla=a.jdla,
        )
        for a in raw_attrs
        if a.kind != "embed"
    )


def trace_transcription(
    model: CohereReferenceProtocol | AsrDecoderAdapter,
    pcm: np.ndarray,
    prompt: PromptSpec,
    *,
    lens: JacobianLens | None = None,
    overlay: Any = None,
    top_k: int = 5,
    max_new_tokens: int = 64,
    max_vjp_steps: int = 8,
    use_exact_subblock_jdla: bool = True,
    mel_occlusion_bands: int = 0,
) -> TranscriptionTraceReport:
    """Runs encoder + greedy decoder via `interp.trace_transcription` and returns `TranscriptionTraceReport`."""
    adapter = _as_adapter(model)
    interp_trace = _interp_trace_transcription(
        adapter,
        pcm,
        prompt,
        lens=lens,
        max_new_tokens=max_new_tokens,
        top_k=top_k,
        overlay=overlay,
        compute_encoder_vjp=max_vjp_steps > 0,
        use_exact_subblock_jdla=use_exact_subblock_jdla and max_vjp_steps > 0,
        mel_occlusion_bands=mel_occlusion_bands,
        max_vjp_steps=max_vjp_steps,
    )
    return TranscriptionTraceReport(
        text=interp_trace.text,
        generated_ids=interp_trace.generated_ids,
        prompt_len=interp_trace.prompt_len,
        telescoping_max_abs_err=interp_trace.telescoping_max_abs_err,
        ctc_tokens=interp_trace.ctc_tokens,
        mean_boundary_prob=interp_trace.mean_boundary_prob,
        steps=tuple(TokenTraceStep.from_step_trace(s) for s in interp_trace.steps),
    )


@dataclass(frozen=True)
class HeadHallucinationScore:
    """Per-head J-DLA hallucination attribution and optional Calm-Whisper zero-ablation impact."""

    kind: str
    layer: int
    head: int
    mean_hal_jdla: float
    mean_quiet_jdla: float
    mean_speech_jdla: float
    contrast_score: float
    ablation_hr_delta: float | None
    ablation_speech_kl: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": str(self.kind),
            "layer": int(self.layer),
            "head": int(self.head),
            "mean_hal_jdla": float(self.mean_hal_jdla),
            "mean_quiet_jdla": float(self.mean_quiet_jdla),
            "mean_speech_jdla": float(self.mean_speech_jdla),
            "contrast_score": float(self.contrast_score),
            "ablation_hr_delta": None if self.ablation_hr_delta is None else float(self.ablation_hr_delta),
            "ablation_speech_kl": None if self.ablation_speech_kl is None else float(self.ablation_speech_kl),
        }


@dataclass(frozen=True)
class HallucinationAuditReport:
    """Aggregate Calm-Whisper head/FFN hallucination audit report over non-speech and speech clips."""

    n_nonspeech: int
    n_hallucinated: int
    hallucination_rate: float
    mean_step0_margin_hal: float
    mean_step0_margin_quiet: float
    hallucinated_examples: tuple[dict[str, Any], ...]
    head_scores: tuple[HeadHallucinationScore, ...]
    ffn_layer_scores: tuple[dict[str, float], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_nonspeech": int(self.n_nonspeech),
            "n_hallucinated": int(self.n_hallucinated),
            "hallucination_rate": float(self.hallucination_rate),
            "mean_step0_margin_hal": float(self.mean_step0_margin_hal),
            "mean_step0_margin_quiet": float(self.mean_step0_margin_quiet),
            "hallucinated_examples": [dict(ex) for ex in self.hallucinated_examples],
            "head_scores": [hs.to_dict() for hs in self.head_scores],
            "ffn_layer_scores": [dict(fs) for fs in self.ffn_layer_scores],
        }


def audit_hallucinations(
    model: CohereReferenceProtocol | AsrDecoderAdapter,
    nonspeech_clips: Sequence[tuple[str, np.ndarray]],
    speech_clips: Sequence[tuple[str, np.ndarray]],
    prompt: PromptSpec | Sequence[PromptSpec],
    *,
    lens: JacobianLens | None = None,
    ablate_top_k: int = 8,
    overlay_builder: Callable[[dict[tuple[str, int, int], float]], Any] | None = None,
    max_new_tokens: int = 24,
    use_exact_vjp: bool = True,
) -> tuple[HallucinationAuditReport, dict[str, Any]]:
    """Audits decoder heads/FFNs for non-speech hallucinations and extracts a `weight_edit` calibration pack."""
    adapter = _as_adapter(model)
    spec = adapter.spec
    n_layers = spec.dec_layers
    d_dec = spec.dec_hidden
    n_heads = spec.dec_q_heads
    silence_ids = adapter.silence_token_ids()

    prompt_list: list[PromptSpec] = (
        list(prompt)
        if isinstance(prompt, Sequence) and not isinstance(prompt, (str, bytes))
        else [prompt]
    )
    if not prompt_list:
        raise ValueError("audit_hallucinations requires at least one PromptSpec")

    head_keys = [
        (kind, layer, head)
        for layer in range(n_layers)
        for kind in ("self", "cross")
        for head in range(n_heads)
    ]
    head_hal: dict[tuple[str, int, int], list[float]] = {k: [] for k in head_keys}
    head_quiet: dict[tuple[str, int, int], list[float]] = {k: [] for k in head_keys}
    head_speech: dict[tuple[str, int, int], list[float]] = {k: [] for k in head_keys}

    ffn_hal_jdla: list[list[float]] = [[] for _ in range(n_layers)]
    ffn_hal_dla: list[list[float]] = [[] for _ in range(n_layers)]
    ffn_quiet_jdla: list[list[float]] = [[] for _ in range(n_layers)]
    ffn_speech_jdla: list[list[float]] = [[] for _ in range(n_layers)]

    hal_margins: list[float] = []
    quiet_margins: list[float] = []
    hallucinated_examples: list[dict[str, Any]] = []

    cached_nonspeech_enc: list[tuple[np.ndarray, PromptSpec]] = []
    cached_speech_eval: list[tuple[np.ndarray, list[int], np.ndarray]] = []

    ffn_input_dim: int | None = None
    ffn_cov_sum: dict[int, np.ndarray] = {}
    n_speech_tokens = 0
    ffn_x_hal_rows: list[list[np.ndarray]] = [[] for _ in range(n_layers)]
    delta_y_eos_rows: list[list[np.ndarray]] = [[] for _ in range(n_layers)]
    rep_hal: list[list[np.ndarray]] = [[] for _ in range(n_layers)]
    rep_quiet: list[list[np.ndarray]] = [[] for _ in range(n_layers)]
    rep_speech: list[list[np.ndarray]] = [[] for _ in range(n_layers)]

    def _encode_clip(pcm_or_enc: np.ndarray) -> np.ndarray:
        arr = np.asarray(pcm_or_enc)
        if arr.ndim == 2 and arr.shape[1] == d_dec:
            return np.asarray(arr, dtype=np.float64)
        enc_res = adapter.encode(arr, compute_aux=False)
        return np.asarray(enc_res if isinstance(enc_res, np.ndarray) else enc_res.enc_bridged, dtype=np.float64)

    def _layer_rep(trace: Any, layer: int, pos: int) -> np.ndarray:
        h_post = np.asarray(trace.hidden_states[layer + 1, pos], dtype=np.float64)
        if lens is None:
            return h_post
        return lens.project_layer(h_post, layer + 1)

    def _step_vjp(
        trace: Any,
        enc_bridged: np.ndarray,
        pos: int,
        g_h_final: np.ndarray,
    ) -> tuple[np.ndarray | None, SubblockCotangents | None]:
        if not use_exact_vjp:
            return None, None
        t_dec = int(trace.hidden_states.shape[1])
        cot = np.zeros((1, t_dec, d_dec), dtype=np.float64)
        cot[0, pos] = g_h_final
        grad_h, _, sub = _call_decoder_vjp(
            adapter,
            trace,
            enc_bridged,
            cot,
            overlay=None,
            compute_enc_grad=False,
            return_subblock_grads=True,
            accumulate_fp64=True,
        )
        step_sub = (
            None
            if sub is None
            else SubblockCotangents(
                after_self=sub.after_self[0],
                after_cross=sub.after_cross[0],
                after_ffn=sub.after_ffn[0],
            )
        )
        return grad_h[0], step_sub

    # 1. Evaluate non-speech clips across all requested prompts.
    for clip_name, pcm in nonspeech_clips:
        enc_bridged = _encode_clip(pcm)
        for p_spec in prompt_list:
            cached_nonspeech_enc.append((enc_bridged, p_spec))
            gen_ids, text, trace = adapter.decode_greedy(enc_bridged, p_spec, max_new_tokens=max_new_tokens)
            pos = int(trace.prompt_len) - 1
            logits0 = np.asarray(trace.logits[pos], dtype=np.float64)
            stop_id = adapter.contrast_stop_id(logits0)
            top_non_eos = argmax_excluding_set(logits0, silence_ids)
            margin = float(logits0[top_non_eos] - logits0[stop_id])
            is_hal = not adapter.is_empty_output(gen_ids, text, logits0=logits0)

            g_hal = adapter.logit_diff_vjp(trace.hidden_states[-1, pos], top_non_eos, stop_id)
            exact_h, sub_g = _step_vjp(trace, enc_bridged, pos, g_hal)
            attrs = compute_component_attributions(
                adapter,
                trace,
                pos,
                top_non_eos,
                stop_id,
                lens=lens,
                subblock_grads=sub_g,
                exact_vjp_grad_h=exact_h,
            )
            for a in attrs:
                if a.kind == "ffn":
                    if is_hal:
                        ffn_hal_jdla[a.layer].append(a.jdla)
                        ffn_hal_dla[a.layer].append(a.dla)
                    else:
                        ffn_quiet_jdla[a.layer].append(a.jdla)
                else:
                    key = (a.kind, a.layer, a.head)
                    if is_hal:
                        head_hal[key].append(a.jdla)
                    else:
                        head_quiet[key].append(a.jdla)

            if is_hal:
                hal_margins.append(margin)
                hallucinated_examples.append(
                    {
                        "name": str(clip_name),
                        "text": str(text),
                        "generated_ids": [int(t) for t in gen_ids],
                        "step0_margin": margin,
                        "top_non_eos_id": int(top_non_eos),
                        "top_non_eos_token": adapter.token_str(top_non_eos),
                    }
                )
                g_eos_h_l = -g_hal
                target_shift = max(0.0, margin) + 1.5
                for layer in range(n_layers):
                    ffn_in = adapter.extract_linear_inputs(trace, layer, target="ffn_down")
                    if ffn_input_dim is None:
                        ffn_input_dim = int(ffn_in.shape[-1])
                    ffn_x_hal_rows[layer].append(ffn_in[pos].copy())

                    if sub_g is not None:
                        g_layer = -np.asarray(sub_g.after_ffn[layer, pos], dtype=np.float64)
                    elif exact_h is not None:
                        g_layer = -np.asarray(exact_h[layer + 1, pos], dtype=np.float64)
                    elif lens is not None:
                        g_layer = lens.pullback_gradient(g_eos_h_l, layer + 1)
                    else:
                        g_layer = g_eos_h_l
                    denom = float(np.dot(g_layer, g_layer)) + 1e-12
                    delta_y_eos_rows[layer].append((target_shift / denom) * g_layer)
                    rep_hal[layer].append(_layer_rep(trace, layer, pos))
            else:
                quiet_margins.append(margin)
                for layer in range(n_layers):
                    rep_quiet[layer].append(_layer_rep(trace, layer, pos))

    # 2. Evaluate speech clips across all requested prompts.
    for _clip_name, pcm in speech_clips:
        enc_bridged = _encode_clip(pcm)
        for p_spec in prompt_list:
            p_ids = adapter.build_prompt_ids(p_spec)
            _gen_ids, _text, trace = adapter.decode_greedy(enc_bridged, p_spec, max_new_tokens=max_new_tokens)
            pos = int(trace.prompt_len) - 1
            logits0 = np.asarray(trace.logits[pos], dtype=np.float64)
            stop_id_sp = adapter.contrast_stop_id(logits0)
            top_non_eos = argmax_excluding_set(logits0, silence_ids)
            cached_speech_eval.append((enc_bridged, p_ids, logits0))

            g_sp = adapter.logit_diff_vjp(trace.hidden_states[-1, pos], top_non_eos, stop_id_sp)
            exact_h_sp, sub_g_sp = _step_vjp(trace, enc_bridged, pos, g_sp)
            attrs = compute_component_attributions(
                adapter,
                trace,
                pos,
                top_non_eos,
                stop_id_sp,
                lens=lens,
                subblock_grads=sub_g_sp,
                exact_vjp_grad_h=exact_h_sp,
            )
            for a in attrs:
                if a.kind == "ffn":
                    ffn_speech_jdla[a.layer].append(a.jdla)
                else:
                    head_speech[(a.kind, a.layer, a.head)].append(a.jdla)

            n_speech_tokens += int(trace.hidden_states.shape[1])
            for layer in range(n_layers):
                ffn_in = adapter.extract_linear_inputs(trace, layer, target="ffn_down")
                if ffn_input_dim is None:
                    ffn_input_dim = int(ffn_in.shape[-1])
                if layer not in ffn_cov_sum:
                    ffn_cov_sum[layer] = np.zeros((ffn_in.shape[-1], ffn_in.shape[-1]), dtype=np.float64)
                ffn_cov_sum[layer] += ffn_in.T @ ffn_in
                rep_speech[layer].append(_layer_rep(trace, layer, pos))

    n_nonspeech = len(cached_nonspeech_enc)
    n_hallucinated = len(hal_margins)
    base_hr = float(n_hallucinated / n_nonspeech) if n_nonspeech > 0 else 0.0
    mean_margin_hal = float(np.mean(hal_margins)) if hal_margins else 0.0
    mean_margin_quiet = float(np.mean(quiet_margins)) if quiet_margins else 0.0

    # 3. Rank heads by contrast_score = mean_hal_jdla - 0.5 * |mean_speech_jdla|.
    ranked_raw: list[tuple[str, int, int, float, float, float, float]] = []
    for kind, layer, head in head_keys:
        m_hal = float(np.mean(head_hal[(kind, layer, head)])) if head_hal[(kind, layer, head)] else 0.0
        m_quiet = float(np.mean(head_quiet[(kind, layer, head)])) if head_quiet[(kind, layer, head)] else 0.0
        m_speech = float(np.mean(head_speech[(kind, layer, head)])) if head_speech[(kind, layer, head)] else 0.0
        contrast = m_hal - 0.5 * abs(m_speech)
        ranked_raw.append((kind, layer, head, m_hal, m_quiet, m_speech, contrast))

    ranked_raw.sort(key=lambda r: (-r[6], r[1], r[0], r[2]))

    # 4. Run Calm-Whisper single-head zero ablation on the top `ablate_top_k` heads.
    n_ablate = min(max(0, int(ablate_top_k)), len(ranked_raw)) if n_nonspeech > 0 else 0
    head_scores: list[HeadHallucinationScore] = []
    for idx, (kind, layer, head, m_hal, m_quiet, m_speech, contrast) in enumerate(ranked_raw):
        hr_delta: float | None = None
        speech_kl: float | None = None
        if idx < n_ablate:
            ov = _make_head_ablation_overlay(kind, layer, head, overlay_builder)
            abl_hal = 0
            for enc_bridged, p_spec in cached_nonspeech_enc:
                abl_ids, abl_text, abl_trace = adapter.decode_greedy(
                    enc_bridged,
                    p_spec,
                    max_new_tokens=max_new_tokens,
                    overlay=ov,
                )
                abl_pos = int(abl_trace.prompt_len) - 1
                abl_logits0 = np.asarray(abl_trace.logits[abl_pos], dtype=np.float64)
                if not adapter.is_empty_output(abl_ids, abl_text, logits0=abl_logits0):
                    abl_hal += 1
            hr_delta = float(abl_hal / n_nonspeech) - base_hr

            if cached_speech_eval:
                kls = [
                    kl_divergence_from_logits_f64(
                        base_logits0,
                        adapter.forward_decoder(p_ids, enc_bridged, prompt_len=len(p_ids), overlay=ov).logits[
                            len(p_ids) - 1
                        ],
                    )
                    for enc_bridged, p_ids, base_logits0 in cached_speech_eval
                ]
                speech_kl = float(np.mean(kls))
            else:
                speech_kl = 0.0

        head_scores.append(
            HeadHallucinationScore(
                kind=kind,
                layer=layer,
                head=head,
                mean_hal_jdla=m_hal,
                mean_quiet_jdla=m_quiet,
                mean_speech_jdla=m_speech,
                contrast_score=contrast,
                ablation_hr_delta=hr_delta,
                ablation_speech_kl=speech_kl,
            )
        )

    ffn_layer_scores: list[dict[str, float]] = []
    for layer in range(n_layers):
        m_hal = float(np.mean(ffn_hal_jdla[layer])) if ffn_hal_jdla[layer] else 0.0
        m_hal_dla = float(np.mean(ffn_hal_dla[layer])) if ffn_hal_dla[layer] else 0.0
        m_quiet = float(np.mean(ffn_quiet_jdla[layer])) if ffn_quiet_jdla[layer] else 0.0
        m_speech = float(np.mean(ffn_speech_jdla[layer])) if ffn_speech_jdla[layer] else 0.0
        ffn_layer_scores.append(
            {
                "layer": float(layer),
                "mean_hal_jdla": m_hal,
                "mean_hal_dla": m_hal_dla,
                "mean_quiet_jdla": m_quiet,
                "mean_speech_jdla": m_speech,
                "contrast_score": m_hal - 0.5 * abs(m_speech),
            }
        )

    # 5. Finalize weight_edit calibration pack.
    d_in = spec.dec_ffn if ffn_input_dim is None else ffn_input_dim
    ffn_cov_speech: dict[int, np.ndarray] = {}
    ffn_x_hal: dict[int, np.ndarray] = {}
    delta_y_eos: dict[int, np.ndarray] = {}
    hal_direction: dict[int, np.ndarray] = {}
    for layer in range(n_layers):
        if layer in ffn_cov_sum and n_speech_tokens > 0:
            ffn_cov_speech[layer] = ffn_cov_sum[layer] / float(n_speech_tokens)
        else:
            ffn_cov_speech[layer] = np.zeros((d_in, d_in), dtype=np.float64)

        if ffn_x_hal_rows[layer]:
            ffn_x_hal[layer] = np.stack(ffn_x_hal_rows[layer], axis=0)
            delta_y_eos[layer] = np.stack(delta_y_eos_rows[layer], axis=0)
        else:
            ffn_x_hal[layer] = np.zeros((0, d_in), dtype=np.float64)
            delta_y_eos[layer] = np.zeros((0, d_dec), dtype=np.float64)

        ref_vecs = rep_quiet[layer] if rep_quiet[layer] else rep_speech[layer]
        if rep_hal[layer] and ref_vecs:
            diff = np.mean(np.stack(rep_hal[layer], axis=0), axis=0) - np.mean(np.stack(ref_vecs, axis=0), axis=0)
            norm = float(np.linalg.norm(diff))
            hal_direction[layer] = diff / norm if norm > 1e-12 else np.zeros((d_dec,), dtype=np.float64)
        else:
            hal_direction[layer] = np.zeros((d_dec,), dtype=np.float64)

    report = HallucinationAuditReport(
        n_nonspeech=n_nonspeech,
        n_hallucinated=n_hallucinated,
        hallucination_rate=base_hr,
        mean_step0_margin_hal=mean_margin_hal,
        mean_step0_margin_quiet=mean_margin_quiet,
        hallucinated_examples=tuple(hallucinated_examples),
        head_scores=tuple(head_scores),
        ffn_layer_scores=tuple(ffn_layer_scores),
    )
    calibration_pack: dict[str, Any] = {
        "ffn_cov_speech": ffn_cov_speech,
        "ffn_x_hal": ffn_x_hal,
        "delta_y_eos": delta_y_eos,
        "hal_direction": hal_direction,
        "n_speech_tokens": n_speech_tokens,
        "n_hal_clips": n_hallucinated,
        "dec_layers": n_layers,
        "dec_hidden": d_dec,
        "ffn_input_dim": d_in,
        "ffn_input_space": "down_proj",
    }
    return report, calibration_pack


__all__ = [
    "CohereJacobianLens",
    "CohereReferenceProtocol",
    "ComponentAttribution",
    "DecoderForwardTraceProtocol",
    "EncoderTraceProtocol",
    "HallucinationAuditReport",
    "HeadHallucinationScore",
    "LayerReadout",
    "TokenTraceStep",
    "TokenizerProtocol",
    "TranscriptionTraceReport",
    "audit_hallucinations",
    "compute_component_attributions",
    "rmsnorm_vjp_local",
    "trace_transcription",
]
