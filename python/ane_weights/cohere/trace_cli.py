"""CLI driver for Cohere Transcribe 2.0 Jacobian Lens tracing, causal patching, comparison, and v2 weight editing."""

from __future__ import annotations

import argparse
import html
import json
import sys
from collections.abc import Mapping, Sequence
from enum import StrEnum
from pathlib import Path
from typing import Any

import numpy as np

from ane_weights.audio import build_acoustic_trigger_bank, read_wav_f32
from ane_weights.cohere.adapter import CohereAsrAdapter
from ane_weights.cohere.baseline import inspect_cohere_checkpoint
from ane_weights.cohere.reference import CohereReferenceModel, WeightOverlay
from ane_weights.cohere.spec import COHERE_SUPPORTED_LANGUAGES, PromptSpec, TranscriptMode
from ane_weights.cohere.trace import (
    CohereJacobianLens,
    audit_hallucinations,
)
from ane_weights.cohere.weight_edit import (
    SequentialEditConfig,
    SimQuantMode,
    WeightEditEvent,
    WeightEditFSM,
    WeightEditSolution,
    build_head_calming_deltas,
    collect_speech_covariances,
    export_edited_checkpoint,
    make_quant_simulated_overlay,
    solve_nullspace_weight_edit,
    solve_rank1_concept_erasure,
    solve_sequential_exact_vjp,
)
from ane_weights.interp.attribution import (
    compare_checkpoints,
    compute_teacher_forced_kl,
    run_causal_patch_experiment,
)
from ane_weights.interp.attribution import (
    trace_transcription as interp_trace_transcription,
)
from ane_weights.interp.jacobian import estimate_jacobian_sketch
from ane_weights.interp.protocol import argmax_excluding_set
from ane_weights.interp.report import (
    render_diff_html,
    render_diff_markdown,
    render_trace_html,
    render_trace_markdown,
)

CLI_DESCRIPTION = (
    "Jacobian Lens fitting/sketching, causal tracing, activation patching, checkpoint diffing, "
    "hallucination auditing, and exact-VJP null-space weight-space editing."
)


class TraceAction(StrEnum):
    """Sub-actions under `ane-weights cohere-trace`."""

    FIT_LENS = "fit-lens"
    TRACE = "trace"
    PATCH = "patch"
    COMPARE = "compare"
    AUDIT = "audit"
    EDIT = "edit"
    EDIT_WEIGHTS = "edit-weights"


class EditStrategy(StrEnum):
    """Weight-space correction strategies."""

    NULLSPACE = "nullspace"
    HEAD_CALM = "head-calm"
    ERASURE = "erasure"
    COMBINED = "combined"


class EditSolver(StrEnum):
    """Weight-space solver backend."""

    SEQUENTIAL_VJP = "sequential-vjp"
    AVERAGED_LENS = "averaged-lens"


def _resolve_prompt(lang: str, mode: str) -> PromptSpec:
    tmode = TranscriptMode.VERBATIM if mode == "verbatim" else TranscriptMode.CLEAN
    norm_lang = None if lang in ("", "auto", "none") else lang
    return PromptSpec(language=norm_lang, transcript_mode=tmode, punctuate=True)


def _prompt_label(prompt: PromptSpec) -> str:
    lang_str = "auto" if prompt.language is None else prompt.language
    return f"{lang_str}:{prompt.transcript_mode.value}"


_KNOWN_CLIP_LANG_PREFIXES: frozenset[str] = frozenset(
    {"en", "de", "fr", "es", "it", "pt", "nl", "pl", "ru", "ja", "ko", "zh", "ar", "vi", "el"}
)


def _normalize_iso_lang(raw: Any) -> str | None:
    if not isinstance(raw, str):
        return None
    token = raw.strip().lower()
    if not token:
        return None
    head = token.replace("-", "_").split("_", 1)[0]
    return head if head in _KNOWN_CLIP_LANG_PREFIXES else None


def _load_clip_language_map(audio_dir: Path) -> dict[str, str]:
    """Loads optional clip->ISO-language mappings from a sibling `samples.json` (in `audio_dir` or its parent)."""
    manifest_path = audio_dir / "samples.json"
    if not manifest_path.is_file():
        parent_candidate = audio_dir.parent / "samples.json"
        if not parent_candidate.is_file():
            return {}
        manifest_path = parent_candidate

    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    lang_map: dict[str, str] = {}

    def _record(fname: Any, lang_val: Any) -> None:
        if not isinstance(fname, str) or not fname.strip():
            return
        iso = _normalize_iso_lang(lang_val)
        if iso is None:
            return
        p = Path(fname)
        lang_map[p.name] = iso
        lang_map[p.stem] = iso

    entries: list[Any] | None = None
    if isinstance(raw, list):
        entries = raw
    elif isinstance(raw, dict):
        for list_key in ("samples", "clips", "items"):
            maybe_list = raw.get(list_key)
            if isinstance(maybe_list, list):
                entries = maybe_list
                break
        if entries is None:
            for k, v in raw.items():
                if isinstance(v, str):
                    _record(k, v)
                elif isinstance(v, dict):
                    for lk in ("language", "lang", "iso", "locale"):
                        if lk in v:
                            _record(k, v[lk])
                            break

    if entries is not None:
        for item in entries:
            if not isinstance(item, dict):
                continue
            fname = None
            for fk in ("wav", "audio", "path", "file", "filename", "name", "id"):
                if fk in item and isinstance(item[fk], str):
                    fname = item[fk]
                    break
            lang_val = None
            for lk in ("language", "lang", "iso", "locale"):
                if lk in item and isinstance(item[lk], str):
                    lang_val = item[lk]
                    break
            _record(fname, lang_val)
    return lang_map


def _infer_clip_language(name: str, *, lang_map: Mapping[str, str] | None = None) -> str | None:
    """Infers a 2-letter ISO language code from `lang_map` (`samples.json`) or a prefix like `zh_cn-foo.wav`."""
    base = Path(name).name
    if lang_map:
        mapped = lang_map.get(base) or lang_map.get(Path(base).stem)
        norm = _normalize_iso_lang(mapped)
        if norm is not None:
            return norm
    lower = base.lower()
    if len(lower) >= 3 and lower[2] in ("_", "-"):
        prefix = lower[:2]
        if prefix in _KNOWN_CLIP_LANG_PREFIXES:
            return prefix
    return None


def _try_prompt_supported(adapter: CohereAsrAdapter, spec: PromptSpec) -> bool:
    try:
        adapter.build_prompt_ids(spec)
    except KeyError:
        return False
    return True


def _build_multi_prompt_calib(
    primary: PromptSpec,
    *,
    verbatim_boost: float,
    adapter: CohereAsrAdapter | None = None,
) -> list[tuple[PromptSpec, float]]:
    """Builds proven v2 multi-prompt calibration set (`de/fr/es/en` clean + `de/en/auto` verbatim + `primary`)."""
    vb = float(verbatim_boost)
    candidates: list[tuple[PromptSpec, float]] = [
        (PromptSpec(language="de", transcript_mode=TranscriptMode.CLEAN, punctuate=True), 1.0),
        (PromptSpec(language="fr", transcript_mode=TranscriptMode.CLEAN, punctuate=True), 1.2),
        (PromptSpec(language="es", transcript_mode=TranscriptMode.CLEAN, punctuate=True), 1.0),
        (PromptSpec(language="en", transcript_mode=TranscriptMode.CLEAN, punctuate=True), 1.0),
        (PromptSpec(language="de", transcript_mode=TranscriptMode.VERBATIM, punctuate=True), 1.8 * vb),
        (PromptSpec(language="en", transcript_mode=TranscriptMode.VERBATIM, punctuate=True), 2.5 * vb),
        (PromptSpec(language=None, transcript_mode=TranscriptMode.VERBATIM, punctuate=True), 1.5 * vb),
    ]
    if primary.language is not None and primary.language not in {"de", "fr", "es", "en"}:
        candidates.append(
            (PromptSpec(language=primary.language, transcript_mode=TranscriptMode.CLEAN, punctuate=True), 1.0)
        )
        candidates.append(
            (PromptSpec(language=primary.language, transcript_mode=TranscriptMode.VERBATIM, punctuate=True), 1.8 * vb)
        )
    elif primary.language is not None and primary.transcript_mode is TranscriptMode.VERBATIM:
        candidates.append((primary, 1.8 * vb))

    seen: set[tuple[str | None, TranscriptMode]] = set()
    out: list[tuple[PromptSpec, float]] = []
    for spec, weight in candidates:
        key = (spec.language, spec.transcript_mode)
        if key in seen:
            continue
        if adapter is not None and not _try_prompt_supported(adapter, spec):
            continue
        seen.add(key)
        out.append((spec, weight))
    return out if out else [(primary, 1.0)]


def _build_multi_prompt_eval(adapter: CohereAsrAdapter, primary: PromptSpec) -> list[PromptSpec]:
    """Builds the 8 evaluation prompts (`auto/en/de/fr/es` clean + `auto/en/de` verbatim, plus `primary` if outside)."""
    candidates: list[PromptSpec] = [
        PromptSpec(language=None, transcript_mode=TranscriptMode.CLEAN, punctuate=True),
        PromptSpec(language="en", transcript_mode=TranscriptMode.CLEAN, punctuate=True),
        PromptSpec(language="de", transcript_mode=TranscriptMode.CLEAN, punctuate=True),
        PromptSpec(language="fr", transcript_mode=TranscriptMode.CLEAN, punctuate=True),
        PromptSpec(language="es", transcript_mode=TranscriptMode.CLEAN, punctuate=True),
        PromptSpec(language=None, transcript_mode=TranscriptMode.VERBATIM, punctuate=True),
        PromptSpec(language="en", transcript_mode=TranscriptMode.VERBATIM, punctuate=True),
        PromptSpec(language="de", transcript_mode=TranscriptMode.VERBATIM, punctuate=True),
    ]
    if primary.language is not None and primary.language not in {"en", "de", "fr", "es"}:
        candidates.append(PromptSpec(language=primary.language, transcript_mode=TranscriptMode.CLEAN, punctuate=True))
        candidates.append(
            PromptSpec(language=primary.language, transcript_mode=TranscriptMode.VERBATIM, punctuate=True)
        )
    elif primary.language is not None and primary.transcript_mode is TranscriptMode.VERBATIM:
        candidates.append(primary)

    seen: set[tuple[str | None, TranscriptMode]] = set()
    prompts: list[PromptSpec] = []
    for spec in candidates:
        key = (spec.language, spec.transcript_mode)
        if key in seen:
            continue
        if not _try_prompt_supported(adapter, spec):
            continue
        seen.add(key)
        prompts.append(spec)
    return prompts if prompts else [primary]


def _select_speech_prompts_for_clip(
    adapter: CohereAsrAdapter,
    clip_name: str,
    primary: PromptSpec,
    *,
    calib_prompts: Sequence[PromptSpec],
    lang_map: Mapping[str, str] | None = None,
    include_auto_verbatim: bool = False,
) -> list[PromptSpec]:
    """Selects native + auto prompts for a speech clip without forcing foreign audio through mismatched languages."""
    clip_lang = _infer_clip_language(clip_name, lang_map=lang_map)
    calib_verbatim_langs = {
        p.language
        for p in calib_prompts
        if p.transcript_mode is TranscriptMode.VERBATIM and p.language is not None
    }
    calib_has_auto_verbatim = any(
        p.language is None and p.transcript_mode is TranscriptMode.VERBATIM for p in calib_prompts
    )

    candidates: list[PromptSpec] = []
    if clip_lang is not None:
        if clip_lang in COHERE_SUPPORTED_LANGUAGES:
            candidates.append(PromptSpec(language=clip_lang, transcript_mode=TranscriptMode.CLEAN, punctuate=True))
        candidates.append(PromptSpec(language=None, transcript_mode=TranscriptMode.CLEAN, punctuate=True))
        if clip_lang in calib_verbatim_langs and clip_lang in COHERE_SUPPORTED_LANGUAGES:
            candidates.append(PromptSpec(language=clip_lang, transcript_mode=TranscriptMode.VERBATIM, punctuate=True))
        if include_auto_verbatim and calib_has_auto_verbatim:
            candidates.append(PromptSpec(language=None, transcript_mode=TranscriptMode.VERBATIM, punctuate=True))
    else:
        candidates.append(primary)
        candidates.append(PromptSpec(language=None, transcript_mode=TranscriptMode.CLEAN, punctuate=True))
        if primary.language is not None and primary.language in calib_verbatim_langs:
            candidates.append(
                PromptSpec(language=primary.language, transcript_mode=TranscriptMode.VERBATIM, punctuate=True)
            )
        if (include_auto_verbatim or primary.language is None) and calib_has_auto_verbatim:
            candidates.append(PromptSpec(language=None, transcript_mode=TranscriptMode.VERBATIM, punctuate=True))

    seen: set[tuple[str | None, TranscriptMode]] = set()
    out: list[PromptSpec] = []
    for spec in candidates:
        key = (spec.language, spec.transcript_mode)
        if key in seen:
            continue
        if not _try_prompt_supported(adapter, spec):
            continue
        seen.add(key)
        out.append(spec)
    return out if out else [primary]


def _build_speech_baselines_by_prompt(
    adapter: CohereAsrAdapter,
    speech_encoded: Sequence[tuple[str, np.ndarray]],
    primary: PromptSpec,
    *,
    eval_prompts: Sequence[PromptSpec],
    calib_prompts: Sequence[PromptSpec],
    multi_prompt: bool,
    overlay: WeightOverlay | None,
    max_new_tokens: int,
    lang_map: Mapping[str, str] | None = None,
) -> tuple[dict[str, list[tuple[str, np.ndarray, str, list[int]]]], dict[str, PromptSpec]]:
    """Builds baseline speech decodes routed by each clip's inferred native language (avoiding cross-lang forcing)."""
    baselines: dict[str, list[tuple[str, np.ndarray, str, list[int]]]] = {_prompt_label(p): [] for p in eval_prompts}
    extra_prompts: dict[str, PromptSpec] = {}
    for name, enc_b in speech_encoded:
        clip_prompts = (
            _select_speech_prompts_for_clip(
                adapter,
                name,
                primary,
                calib_prompts=calib_prompts,
                lang_map=lang_map,
                include_auto_verbatim=False,
            )
            if multi_prompt
            else [primary]
        )
        for p_spec in clip_prompts:
            label = _prompt_label(p_spec)
            if label not in baselines:
                baselines[label] = []
                extra_prompts[label] = p_spec
            gen_ids, txt, _tr = adapter.decode_greedy(
                enc_b,
                p_spec,
                max_new_tokens=max_new_tokens,
                overlay=overlay,
            )
            baselines[label].append((name, enc_b, txt, list(gen_ids)))
    return baselines, extra_prompts


def _augment_speech_pcm(pcm: np.ndarray, *, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Synthesizes deterministic -18 dB quiet speech and +5 dB pink-noise speech copies for robust C_0."""
    arr = np.asarray(pcm, dtype=np.float32)
    quiet = (arr * np.float32(10.0 ** (-18.0 / 20.0))).astype(np.float32)
    rng = np.random.default_rng(seed)
    white = rng.standard_normal(arr.size)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(arr.size)
    scale = np.ones_like(freqs)
    if scale.size > 1:
        scale[1:] = 1.0 / np.sqrt(freqs[1:])
    scale[0] = 0.0
    pink = np.fft.irfft(spec * scale, n=arr.size)
    pink_rms = float(np.sqrt(np.mean(pink * pink)))
    sp_rms = float(np.sqrt(np.mean(arr.astype(np.float64) ** 2)))
    if pink_rms > 1e-12 and sp_rms > 1e-12:
        target_noise_rms = sp_rms * (10.0 ** (-5.0 / 20.0))
        noisy = (arr.astype(np.float64) + pink * (target_noise_rms / pink_rms)).astype(np.float32)
    else:
        noisy = arr.copy()
    return quiet, noisy


def _load_wav_pairs(
    audio_dir: Path,
    *,
    pattern: str = "*.wav",
    max_clips: int | None = None,
) -> list[tuple[str, np.ndarray]]:
    if not audio_dir.is_dir():
        raise FileNotFoundError(f"Audio directory not found: {audio_dir}")
    paths = sorted(p for p in audio_dir.rglob(pattern) if p.is_file())
    if max_clips is not None and max_clips > 0:
        paths = paths[:max_clips]
    if not paths:
        raise ValueError(f"No audio files matching {pattern!r} found under {audio_dir}")
    out: list[tuple[str, np.ndarray]] = []
    for path in paths:
        pcm = read_wav_f32(path)
        out.append((path.name, pcm))
    return out


def _load_nonspeech_clips(
    nonspeech_dir: Path | None,
    *,
    use_trigger_bank: bool,
    max_dir_clips: int | None = None,
) -> list[tuple[str, np.ndarray]]:
    clips: list[tuple[str, np.ndarray]] = []
    if use_trigger_bank:
        for i, item in enumerate(build_acoustic_trigger_bank()):
            label = str(item.get("name", f"trigger_{i:02d}"))
            pcm = np.asarray(item["audio"], dtype=np.float32)
            clips.append((f"trig_{i:02d}_{label}", pcm))
    if nonspeech_dir is not None:
        clips.extend(_load_wav_pairs(nonspeech_dir, max_clips=max_dir_clips))
    if not clips:
        raise ValueError("Provide --nonspeech-dir and/or --use-trigger-bank for non-speech evaluation")
    return clips


def _parse_layer_list(spec: str | None, n_layers: int, *, default_last_k: int = 1) -> list[int]:
    if not spec:
        start = max(0, n_layers - max(1, default_last_k))
        return list(range(start, n_layers))
    layers: list[int] = []
    for part in spec.split(","):
        tok = part.strip()
        if not tok:
            continue
        idx = int(tok)
        if idx < 0:
            idx = n_layers + idx
        if not (0 <= idx < n_layers):
            raise ValueError(f"Layer index {tok!r} out of range for {n_layers} decoder layers")
        if idx not in layers:
            layers.append(idx)
    if not layers:
        raise ValueError("Layer list resolved to empty")
    return layers


def _write_text_file(path: str | Path, content: str) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(content, encoding="utf-8")
    return out_path


def _eval_overlay_on_sets(
    model_or_adapter: CohereReferenceModel | CohereAsrAdapter,
    nonspeech_encoded: Sequence[tuple[str, np.ndarray]],
    speech_encoded: Sequence[tuple[Any, ...]],
    prompt: PromptSpec,
    *,
    overlay: WeightOverlay | None,
    base_overlay: WeightOverlay | None = None,
    max_new_tokens: int = 32,
) -> dict[str, Any]:
    """Evaluates an overlay on pre-encoded non-speech and speech clips via `CohereAsrAdapter`."""
    adapter = (
        model_or_adapter
        if isinstance(model_or_adapter, CohereAsrAdapter)
        else CohereAsrAdapter(model_or_adapter)
    )
    silence_ids = adapter.silence_token_ids()
    prompt_ids = adapter.build_prompt_ids(prompt)
    pos0 = len(prompt_ids) - 1

    ns_hals: list[dict[str, Any]] = []
    ns_margins: list[float] = []
    for name, enc_bridged in nonspeech_encoded:
        gen_ids, text, trace = adapter.decode_greedy(
            enc_bridged,
            prompt,
            max_new_tokens=max_new_tokens,
            overlay=overlay,
        )
        logits0 = np.asarray(trace.logits[pos0], dtype=np.float64)
        stop_id = adapter.contrast_stop_id(logits0)
        top_speech = argmax_excluding_set(logits0, silence_ids)
        margin = float(logits0[top_speech] - logits0[stop_id])
        ns_margins.append(margin)
        if not adapter.is_empty_output(gen_ids, text, logits0=logits0):
            ns_hals.append({"name": name, "text": text, "step0_margin": margin})

    speech_exact = 0
    step0_kls: list[float] = []
    mean_kls: list[float] = []
    max_kls: list[float] = []
    speech_diffs: list[dict[str, Any]] = []
    for entry in speech_encoded:
        if len(entry) == 4:
            name, enc_bridged, base_text, base_gen_ids = entry
        else:
            raise ValueError(f"Expected 4-tuple speech_encoded entry, got len={len(entry)}")
        _gen_ids, text, _trace = adapter.decode_greedy(
            enc_bridged,
            prompt,
            max_new_tokens=max_new_tokens,
            overlay=overlay,
        )
        if text.strip() == str(base_text).strip():
            speech_exact += 1
        else:
            speech_diffs.append({"clip": name, "before": base_text, "after": text})

        kl_stats = compute_teacher_forced_kl(
            adapter,
            enc_bridged,
            prompt,
            base_gen_ids,
            overlay_before=base_overlay,
            overlay_after=overlay,
        )
        step0_kls.append(kl_stats["step0_kl"])
        mean_kls.append(kl_stats["mean_kl"])
        max_kls.append(kl_stats["max_kl"])

    n_ns = len(nonspeech_encoded)
    n_sp = len(speech_encoded)
    return {
        "n_nonspeech": n_ns,
        "n_hallucinated": len(ns_hals),
        "hallucination_rate": float(len(ns_hals) / n_ns) if n_ns > 0 else 0.0,
        "mean_nonspeech_margin": float(np.mean(ns_margins)) if ns_margins else 0.0,
        "hallucinated_examples": ns_hals,
        "n_speech": n_sp,
        "speech_exact_match_count": speech_exact,
        "speech_exact_match_rate": float(speech_exact / n_sp) if n_sp > 0 else 1.0,
        "mean_speech_step0_kl": float(np.mean(step0_kls)) if step0_kls else 0.0,
        "mean_speech_kl": float(np.mean(mean_kls)) if mean_kls else 0.0,
        "max_speech_kl": float(np.max(max_kls)) if max_kls else 0.0,
        "speech_diffs": speech_diffs,
    }


def _eval_overlay_multi_prompt(
    adapter: CohereAsrAdapter,
    nonspeech_encoded: Sequence[tuple[str, np.ndarray]],
    speech_baselines_by_prompt: dict[str, list[tuple[str, np.ndarray, str, list[int]]]],
    prompts: Sequence[PromptSpec],
    *,
    overlay: WeightOverlay | None,
    base_overlay: WeightOverlay | None,
    max_new_tokens: int,
    extra_speech_prompts: Mapping[str, PromptSpec] | None = None,
) -> dict[str, Any]:
    if len(prompts) == 1 and not extra_speech_prompts:
        label = _prompt_label(prompts[0])
        return _eval_overlay_on_sets(
            adapter,
            nonspeech_encoded,
            speech_baselines_by_prompt.get(label, ()),
            prompts[0],
            overlay=overlay,
            base_overlay=base_overlay,
            max_new_tokens=max_new_tokens,
        )

    per_prompt: dict[str, dict[str, Any]] = {}
    total_ns = 0
    total_hal = 0
    ns_margin_weighted = 0.0
    all_hals: list[dict[str, Any]] = []
    total_sp = 0
    total_sp_exact = 0
    step0_kl_weighted = 0.0
    mean_kl_weighted = 0.0
    max_kls: list[float] = []
    all_sp_diffs: list[dict[str, Any]] = []

    def _accumulate(label: str, res: dict[str, Any]) -> None:
        nonlocal total_ns, total_hal, ns_margin_weighted, total_sp, total_sp_exact
        nonlocal step0_kl_weighted, mean_kl_weighted
        per_prompt[label] = res
        n_ns_cur = int(res["n_nonspeech"])
        total_ns += n_ns_cur
        total_hal += int(res["n_hallucinated"])
        if n_ns_cur > 0:
            ns_margin_weighted += float(res["mean_nonspeech_margin"]) * float(n_ns_cur)
        for ex in res["hallucinated_examples"]:
            all_hals.append({"prompt": label, **ex})
        n_sp_cur = int(res["n_speech"])
        total_sp += n_sp_cur
        total_sp_exact += int(res["speech_exact_match_count"])
        if n_sp_cur > 0:
            step0_kl_weighted += float(res["mean_speech_step0_kl"]) * float(n_sp_cur)
            mean_kl_weighted += float(res["mean_speech_kl"]) * float(n_sp_cur)
            max_kls.append(float(res["max_speech_kl"]))
        for df in res["speech_diffs"]:
            all_sp_diffs.append({"prompt": label, **df})

    for p_spec in prompts:
        label = _prompt_label(p_spec)
        res = _eval_overlay_on_sets(
            adapter,
            nonspeech_encoded,
            speech_baselines_by_prompt.get(label, ()),
            p_spec,
            overlay=overlay,
            base_overlay=base_overlay,
            max_new_tokens=max_new_tokens,
        )
        _accumulate(label, res)

    if extra_speech_prompts:
        for label, p_spec in extra_speech_prompts.items():
            if label in per_prompt:
                continue
            sp_rows = speech_baselines_by_prompt.get(label, ())
            if not sp_rows:
                continue
            res = _eval_overlay_on_sets(
                adapter,
                (),
                sp_rows,
                p_spec,
                overlay=overlay,
                base_overlay=base_overlay,
                max_new_tokens=max_new_tokens,
            )
            _accumulate(label, res)

    return {
        "n_nonspeech": total_ns,
        "n_hallucinated": total_hal,
        "hallucination_rate": float(total_hal / total_ns) if total_ns > 0 else 0.0,
        "mean_nonspeech_margin": float(ns_margin_weighted / total_ns) if total_ns > 0 else 0.0,
        "hallucinated_examples": all_hals,
        "n_speech": total_sp,
        "speech_exact_match_count": total_sp_exact,
        "speech_exact_match_rate": float(total_sp_exact / total_sp) if total_sp > 0 else 1.0,
        "mean_speech_step0_kl": float(step0_kl_weighted / total_sp) if total_sp > 0 else 0.0,
        "mean_speech_kl": float(mean_kl_weighted / total_sp) if total_sp > 0 else 0.0,
        "max_speech_kl": float(np.max(max_kls)) if max_kls else 0.0,
        "speech_diffs": all_sp_diffs,
        "per_prompt": per_prompt,
    }


def _render_multi_prompt_gate_markdown(
    before_eval: Mapping[str, Any],
    after_eval: Mapping[str, Any],
    *,
    gate_passed: bool,
    primary_label: str,
    sim_quant: str,
) -> str:
    """Renders the multi-prompt aggregate & per-mode gate table appended to Markdown edit reports."""
    n_ns = int(after_eval["n_nonspeech"])
    n_sp = int(after_eval["n_speech"])
    ns_res = (100.0 / n_ns) if n_ns > 0 else float("inf")
    sp_res = (100.0 / n_sp) if n_sp > 0 else float("inf")
    per_after: Mapping[str, Any] = after_eval.get("per_prompt", {})
    per_before: Mapping[str, Any] = before_eval.get("per_prompt", {})
    mean_kl = float(after_eval.get("mean_speech_kl", after_eval["mean_speech_step0_kl"]))
    max_kl = float(after_eval.get("max_speech_kl", after_eval["mean_speech_step0_kl"]))

    lines: list[str] = [
        "",
        "## Multi-Prompt Held-Out Gate Summary",
        "",
        f"> Per-clip table above reflects `{primary_label}` non-speech and native/primary speech diffs; "
        f"the held-out gate below aggregates all {len(per_after)} evaluated prompt modes (`sim_quant={sim_quant}`).",
        "",
        f"- **Gate status:** `{'PASS' if gate_passed else 'FAIL'}`",
        f"- **Aggregate Non-Speech HR:** `{before_eval['n_hallucinated']}/{n_ns}` "
        f"({100.0 * before_eval['hallucination_rate']:.1f}%) -> "
        f"`{after_eval['n_hallucinated']}/{n_ns}` ({100.0 * after_eval['hallucination_rate']:.1f}%, "
        f"`N={n_ns}`, `100/N={ns_res:.1f}%`)",
        f"- **Aggregate Non-Speech Margin:** `{before_eval['mean_nonspeech_margin']:+.3f}` -> "
        f"`{after_eval['mean_nonspeech_margin']:+.3f}`",
        f"- **Aggregate Speech Exact Match:** `{after_eval['speech_exact_match_count']}/{n_sp}` "
        f"({100.0 * after_eval['speech_exact_match_rate']:.1f}%, `N={n_sp}`, `100/N={sp_res:.1f}%`)",
        f"- **Aggregate Speech KL:** `mean={mean_kl:.5f}` | `max={max_kl:.5f}`",
        "",
        "| Prompt Mode | NS HR Before | NS HR After | NS Margin Before | NS Margin After "
        "| Speech Exact | Mean Speech KL | Max Speech KL |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for mode_label, a_res in per_after.items():
        b_res = per_before.get(mode_label, a_res)
        m_ns = int(a_res["n_nonspeech"])
        m_sp = int(a_res["n_speech"])
        if m_ns > 0:
            b_hr = f"{b_res['n_hallucinated']}/{m_ns} ({100.0 * b_res['hallucination_rate']:.1f}%)"
            a_hr = f"{a_res['n_hallucinated']}/{m_ns} ({100.0 * a_res['hallucination_rate']:.1f}%)"
            b_mar = f"{b_res['mean_nonspeech_margin']:+.3f}"
            a_mar = f"{a_res['mean_nonspeech_margin']:+.3f}"
        else:
            b_hr = a_hr = b_mar = a_mar = "n/a"
        if m_sp > 0:
            sp_ex = f"{a_res['speech_exact_match_count']}/{m_sp}"
            sp_mkl = f"{float(a_res.get('mean_speech_kl', a_res['mean_speech_step0_kl'])):.5f}"
            sp_xkl = f"{float(a_res.get('max_speech_kl', a_res['mean_speech_step0_kl'])):.5f}"
        else:
            sp_ex = "0/0"
            sp_mkl = sp_xkl = "n/a"
        lines.append(
            f"| `{mode_label}` | {b_hr} | {a_hr} | {b_mar} | {a_mar} | {sp_ex} | {sp_mkl} | {sp_xkl} |"
        )
    return "\n".join(lines) + "\n"


def _render_multi_prompt_gate_html(
    before_eval: Mapping[str, Any],
    after_eval: Mapping[str, Any],
    *,
    gate_passed: bool,
    primary_label: str,
    sim_quant: str,
) -> str:
    """Renders an inline HTML panel matching `_render_multi_prompt_gate_markdown` for zero-JS diff reports."""
    n_ns = int(after_eval["n_nonspeech"])
    n_sp = int(after_eval["n_speech"])
    per_after: Mapping[str, Any] = after_eval.get("per_prompt", {})
    per_before: Mapping[str, Any] = before_eval.get("per_prompt", {})
    mean_kl = float(after_eval.get("mean_speech_kl", after_eval["mean_speech_step0_kl"]))
    max_kl = float(after_eval.get("max_speech_kl", after_eval["mean_speech_step0_kl"]))

    rows: list[str] = []
    for mode_label, a_res in per_after.items():
        b_res = per_before.get(mode_label, a_res)
        m_ns = int(a_res["n_nonspeech"])
        m_sp = int(a_res["n_speech"])
        if m_ns > 0:
            b_hr = f"{b_res['n_hallucinated']}/{m_ns} ({100.0 * b_res['hallucination_rate']:.1f}%)"
            a_hr = f"{a_res['n_hallucinated']}/{m_ns} ({100.0 * a_res['hallucination_rate']:.1f}%)"
            b_mar = f"{b_res['mean_nonspeech_margin']:+.3f}"
            a_mar = f"{a_res['mean_nonspeech_margin']:+.3f}"
        else:
            b_hr = a_hr = b_mar = a_mar = "n/a"
        if m_sp > 0:
            sp_ex = f"{a_res['speech_exact_match_count']}/{m_sp}"
            sp_mkl = f"{float(a_res.get('mean_speech_kl', a_res['mean_speech_step0_kl'])):.5f}"
            sp_xkl = f"{float(a_res.get('max_speech_kl', a_res['mean_speech_step0_kl'])):.5f}"
        else:
            sp_ex = "0/0"
            sp_mkl = sp_xkl = "n/a"
        rows.append(
            "<tr>"
            f"<td><code>{html.escape(str(mode_label))}</code></td>"
            f"<td>{html.escape(b_hr)}</td><td>{html.escape(a_hr)}</td>"
            f"<td>{html.escape(b_mar)}</td><td>{html.escape(a_mar)}</td>"
            f"<td>{html.escape(sp_ex)}</td><td>{html.escape(sp_mkl)}</td><td>{html.escape(sp_xkl)}</td>"
            "</tr>"
        )
    status_txt = "PASS" if gate_passed else "FAIL"
    return (
        "<h2>Multi-Prompt Held-Out Gate Summary</h2>"
        f'<div class="meta">Primary diff prompt: <code>{html.escape(primary_label)}</code> | '
        f"Evaluated modes: {len(per_after)} | sim_quant: <code>{html.escape(sim_quant)}</code> | "
        f"Gate: <strong>{status_txt}</strong></div>"
        '<div class="cards">'
        f'<div class="card"><div class="label">Aggregate NS HR</div>'
        f'<div class="value">{before_eval["n_hallucinated"]}/{n_ns} &rarr; '
        f'{after_eval["n_hallucinated"]}/{n_ns}</div></div>'
        f'<div class="card"><div class="label">Aggregate NS Margin</div>'
        f'<div class="value">{before_eval["mean_nonspeech_margin"]:+.2f} &rarr; '
        f'{after_eval["mean_nonspeech_margin"]:+.2f}</div></div>'
        f'<div class="card"><div class="label">Speech Exact</div>'
        f'<div class="value">{after_eval["speech_exact_match_count"]}/{n_sp}</div></div>'
        f'<div class="card"><div class="label">Speech Mean / Max KL</div>'
        f'<div class="value">{mean_kl:.4f} / {max_kl:.4f}</div></div>'
        "</div>"
        '<div class="panel"><table><thead><tr>'
        "<th>Prompt Mode</th><th>NS HR Before</th><th>NS HR After</th>"
        "<th>NS Margin Before</th><th>NS Margin After</th>"
        "<th>Speech Exact</th><th>Mean Speech KL</th><th>Max Speech KL</th>"
        f"</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
    )


def run_fit_lens(args: argparse.Namespace) -> int:
    model = CohereReferenceModel.from_dir(args.model_dir)
    adapter = CohereAsrAdapter(model)
    prompt = _resolve_prompt(args.lang, args.mode)
    clips = _load_wav_pairs(Path(args.audio_dir), pattern=args.glob, max_clips=args.max_clips)
    utterances: list[tuple[np.ndarray, list[int], int]] = []
    for name, pcm in clips:
        enc = model.encode(pcm, compute_aux=False)
        _gen_ids, text, trace = model.decode_greedy(enc.enc_bridged, prompt, max_new_tokens=args.max_new_tokens)
        utterances.append((enc.enc_bridged, list(trace.token_ids), trace.prompt_len))
        print(f"[fit-lens] encoded {name}: frames={enc.enc_bridged.shape[0]} tokens={len(trace.token_ids)} {text!r}")

    if args.sketch_probes > 0:
        sketch = estimate_jacobian_sketch(
            adapter,
            utterances,
            n_probes=args.sketch_probes,
            skip_prompt=not args.include_prompt,
            skip_last=not args.include_last,
            accumulate_fp64=args.fp64_vjp,
        )
        out_path = Path(args.out)
        if out_path.suffix == ".npz":
            out_path = out_path.with_suffix(".sketch.json")
        _write_text_file(out_path, json.dumps(sketch, indent=2, sort_keys=True) + "\n")
        print(
            f"[fit-lens] saved Hutchinson sketch to {out_path} "
            f"(probes={sketch['n_probes']}, utterances={sketch['n_utterances']}, positions={sketch['n_positions']})"
        )
        for row in sketch["layers"]:
            print(
                f"  L{int(row['layer'])}: frob={row['frob_norm']:.3f} "
                f"sigma1_lb={row['top_singular_value_lb']:.3f} eff_rank~={row['effective_rank_proxy']:.1f} "
                f"cos_I={row['identity_cosine']:.4f}"
            )
        return 0

    lens = CohereJacobianLens.fit(
        adapter,
        utterances,
        dim_batch=args.dim_batch,
        skip_prompt=not args.include_prompt,
        skip_last=not args.include_last,
        compute_diag=args.compute_diag,
        compute_step=args.compute_step_jacobians,
        accumulate_fp64=args.fp64_vjp,
    )
    saved = lens.save(args.out)
    stats = lens.layer_spectral_stats()
    print(f"[fit-lens] saved {saved} (utterances={lens.n_utterances}, positions={lens.n_positions})")
    for row in stats:
        print(
            f"  L{int(row['layer'])}: frob={row['frob_norm']:.3f} "
            f"sigma1={row['top_singular_value']:.3f} cond={row['condition_number']:.2f} "
            f"eff_rank={row['effective_rank']:.1f} r90={int(row['rank_90'])} "
            f"cos_I={row['identity_cosine']:.4f} non_norm={row['non_normality']:.3f}"
        )
    return 0


def run_trace_clip(args: argparse.Namespace) -> int:
    model = CohereReferenceModel.from_dir(args.model_dir)
    adapter = CohereAsrAdapter(model)
    prompt = _resolve_prompt(args.lang, args.mode)
    lens = CohereJacobianLens.load(args.lens) if args.lens else None
    pcm = read_wav_f32(Path(args.wav))
    trace_res = interp_trace_transcription(
        adapter,
        pcm,
        prompt,
        lens=lens,
        top_k=args.top_k,
        max_new_tokens=args.max_new_tokens,
        max_vjp_steps=args.max_vjp_steps,
        compute_encoder_vjp=args.max_vjp_steps > 0,
        use_exact_subblock_jdla=args.exact_subblock_jdla and args.max_vjp_steps > 0,
        mel_occlusion_bands=args.mel_occlusion_bands,
    )
    print(trace_res.format_summary())
    if args.json_out:
        out_path = _write_text_file(args.json_out, json.dumps(trace_res.to_dict(), indent=2, ensure_ascii=False) + "\n")
        print(f"[trace] wrote {out_path}")
    if args.report_md:
        md_path = _write_text_file(args.report_md, render_trace_markdown(trace_res, lens=lens))
        print(f"[trace] wrote {md_path}")
    if args.report_html:
        html_path = _write_text_file(args.report_html, render_trace_html(trace_res, lens=lens))
        print(f"[trace] wrote {html_path}")
    return 0


def run_patch(args: argparse.Namespace) -> int:
    model = CohereReferenceModel.from_dir(args.model_dir)
    adapter = CohereAsrAdapter(model)
    prompt = _resolve_prompt(args.lang, args.mode)
    clean_pcm = read_wav_f32(Path(args.clean_audio))
    corrupt_pcm = read_wav_f32(Path(args.corrupt_audio))
    clean_enc = model.encode(clean_pcm, compute_aux=False).enc_bridged
    corrupt_enc = model.encode(corrupt_pcm, compute_aux=False).enc_bridged
    components = tuple(c.strip() for c in str(args.components).split(",") if c.strip())

    patch_res = run_causal_patch_experiment(
        adapter,
        clean_enc,
        corrupt_enc,
        prompt,
        step_idx=args.step_idx,
        components=components,
        top_k=args.top_k,
    )
    pr_str = "n/a" if patch_res.pearson_r is None else f"{patch_res.pearson_r:.4f}"
    sr_str = "n/a" if patch_res.spearman_r is None else f"{patch_res.spearman_r:.4f}"
    print(
        f"[patch] step={patch_res.step_idx} clean_margin={patch_res.clean_margin:+.3f} "
        f"corrupt_margin={patch_res.corrupt_margin:+.3f} gap={patch_res.margin_gap:+.3f} "
        f"pearson_r={pr_str} spearman_r={sr_str}"
    )
    for entry in patch_res.entries[:10]:
        head_tag = f" H{entry['head']}" if entry["head"] >= 0 else ""
        print(
            f"  {entry['kind']:10s} L{entry['layer']}{head_tag}: "
            f"pred_jdla={entry['predicted_jdla']:+.4f} actual_restore={entry['actual_restoration']:+.4f} "
            f"frac={entry['restoration_fraction']:+.3f}"
        )

    if args.json_out:
        out_path = _write_text_file(args.json_out, json.dumps(patch_res.to_dict(), indent=2, ensure_ascii=False) + "\n")
        print(f"[patch] wrote {out_path}")
    if args.report_md or args.report_html:
        base_trace = interp_trace_transcription(
            adapter,
            corrupt_pcm,
            prompt,
            max_new_tokens=max(1, args.step_idx + 1),
            max_vjp_steps=1,
            use_exact_subblock_jdla=True,
        )
        if args.report_md:
            md_path = _write_text_file(args.report_md, render_trace_markdown(base_trace, patch_result=patch_res))
            print(f"[patch] wrote {md_path}")
        if args.report_html:
            html_path = _write_text_file(args.report_html, render_trace_html(base_trace, patch_result=patch_res))
            print(f"[patch] wrote {html_path}")
    return 0


def run_compare(args: argparse.Namespace) -> int:
    model_a = CohereReferenceModel.from_dir(args.model_a)
    model_b = CohereReferenceModel.from_dir(args.model_b)
    adapter_a = CohereAsrAdapter(model_a)
    adapter_b = CohereAsrAdapter(model_b)
    prompt = _resolve_prompt(args.lang, args.mode)

    clips: list[tuple[str, np.ndarray]] = []
    if args.audio_dir:
        clips.extend(_load_wav_pairs(Path(args.audio_dir), max_clips=args.max_clips))
    if args.speech_dir:
        clips.extend((f"sp:{n}", p) for n, p in _load_wav_pairs(Path(args.speech_dir), max_clips=args.max_clips))
    if args.nonspeech_dir or args.use_trigger_bank:
        ns_clips = _load_nonspeech_clips(
            Path(args.nonspeech_dir) if args.nonspeech_dir else None,
            use_trigger_bank=args.use_trigger_bank,
            max_dir_clips=args.max_clips,
        )
        clips.extend((f"ns:{n}", p) for n, p in ns_clips)
    if not clips:
        raise ValueError("Provide --audio-dir, --speech-dir, --nonspeech-dir, and/or --use-trigger-bank for compare")

    lens_a = CohereJacobianLens.load(args.lens_a) if args.lens_a else None
    lens_b = CohereJacobianLens.load(args.lens_b) if args.lens_b else None
    diff_res = compare_checkpoints(
        adapter_a,
        adapter_b,
        clips,
        prompt,
        lens_a=lens_a,
        lens_b=lens_b,
        max_new_tokens=args.max_new_tokens,
    )
    print(
        f"[compare] clips={diff_res.n_clips} text_diffs={diff_res.n_text_diffs}/{diff_res.n_clips} "
        f"mean_margin_delta={diff_res.mean_step0_margin_delta:+.4f} "
        f"mean_kl={diff_res.mean_kl:.6f} max_kl={diff_res.max_kl:.6f}"
    )
    if diff_res.lens_comparison is not None:
        lc = diff_res.lens_comparison
        print(
            f"[compare] Jacobian Lens: mean_cka={lc['mean_linear_cka']:.5f} "
            f"min_cka={lc['min_linear_cka']:.5f} mean_rel_frob={lc['mean_rel_frob_diff']:.5f}"
        )

    if args.json_out:
        out_path = _write_text_file(args.json_out, json.dumps(diff_res.to_dict(), indent=2, ensure_ascii=False) + "\n")
        print(f"[compare] wrote {out_path}")
    if args.report_md:
        md_path = _write_text_file(args.report_md, render_diff_markdown(diff_res))
        print(f"[compare] wrote {md_path}")
    if args.report_html:
        html_path = _write_text_file(args.report_html, render_diff_html(diff_res))
        print(f"[compare] wrote {html_path}")
    return 0


def run_audit(args: argparse.Namespace) -> int:
    model = CohereReferenceModel.from_dir(args.model_dir)
    adapter = CohereAsrAdapter(model)
    prompt = _resolve_prompt(args.lang, args.mode)
    lens = CohereJacobianLens.load(args.lens) if args.lens else None
    nonspeech_clips = _load_nonspeech_clips(
        Path(args.nonspeech_dir) if args.nonspeech_dir else None,
        use_trigger_bank=args.use_trigger_bank,
        max_dir_clips=args.max_nonspeech,
    )
    speech_clips = _load_wav_pairs(Path(args.speech_dir), max_clips=args.max_speech)
    report, _pack = audit_hallucinations(
        adapter,
        nonspeech_clips,
        speech_clips,
        prompt,
        lens=lens,
        ablate_top_k=args.ablate_top_k,
        max_new_tokens=args.max_new_tokens,
        use_exact_vjp=args.fp64_vjp,
    )
    print(
        f"[audit] non-speech HR={report.n_hallucinated}/{report.n_nonspeech} "
        f"({100.0 * report.hallucination_rate:.1f}%), "
        f"margin_hal={report.mean_step0_margin_hal:+.3f}, margin_quiet={report.mean_step0_margin_quiet:+.3f}"
    )
    for ex in report.hallucinated_examples[:10]:
        print(f"  HAL {ex['name']}: {ex['text']!r} (margin={ex['step0_margin']:+.2f})")
    print("Top candidate heads (J-DLA contrast + Calm-Whisper single-head ablation):")
    for hs in report.head_scores[:10]:
        abl_str = (
            ""
            if hs.ablation_hr_delta is None
            else f" dHR={hs.ablation_hr_delta:+.3f} speech_KL={hs.ablation_speech_kl:.4f}"
        )
        print(
            f"  {hs.kind:5s} L{hs.layer} H{hs.head}: hal={hs.mean_hal_jdla:+.3f} "
            f"quiet={hs.mean_quiet_jdla:+.3f} speech={hs.mean_speech_jdla:+.3f} "
            f"contrast={hs.contrast_score:+.3f}{abl_str}"
        )
    print("FFN layer J-DLA scores:")
    for fs in report.ffn_layer_scores:
        print(
            f"  FFN L{int(fs['layer'])}: hal={fs['mean_hal_jdla']:+.3f} "
            f"quiet={fs['mean_quiet_jdla']:+.3f} speech={fs['mean_speech_jdla']:+.3f}"
        )
    if args.json_out:
        out_path = _write_text_file(args.json_out, json.dumps(report.to_dict(), indent=2, ensure_ascii=False) + "\n")
        print(f"[audit] wrote {out_path}")
    return 0


def run_edit_weights(args: argparse.Namespace) -> int:
    audit = inspect_cohere_checkpoint(args.model_dir)
    if not audit.is_clean_stock:
        raise ValueError(
            f"Refusing non-stock --model-dir {audit.checkpoint} "
            "(chained edits on derived checkpoints are disallowed; edit from immutable stock)"
        )
    fsm = WeightEditFSM()
    prompt = _resolve_prompt(args.lang, args.mode)
    strategy = EditStrategy(args.strategy)
    solver = EditSolver(args.solver)
    sim_quant_mode = SimQuantMode(args.sim_quant)

    all_nonspeech = _load_nonspeech_clips(
        Path(args.nonspeech_dir) if args.nonspeech_dir else None,
        use_trigger_bank=args.use_trigger_bank,
        max_dir_clips=args.max_nonspeech,
    )
    all_speech = _load_wav_pairs(Path(args.speech_dir), max_clips=args.max_speech)
    calib_sp_lang_map = _load_clip_language_map(Path(args.speech_dir))

    if args.heldout_nonspeech_dir:
        calib_ns = all_nonspeech
        heldout_ns = _load_wav_pairs(Path(args.heldout_nonspeech_dir))
    elif len(all_nonspeech) >= 4:
        calib_ns = [c for i, c in enumerate(all_nonspeech) if i % 2 == 0]
        heldout_ns = [c for i, c in enumerate(all_nonspeech) if i % 2 == 1]
    else:
        raise ValueError(
            f"Need at least 4 non-speech clips for automatic calib/held-out split (got {len(all_nonspeech)}); "
            "provide --heldout-nonspeech-dir or >= 4 non-speech clips"
        )

    if args.heldout_speech_dir:
        calib_sp = all_speech
        heldout_sp = _load_wav_pairs(Path(args.heldout_speech_dir))
        heldout_sp_lang_map = _load_clip_language_map(Path(args.heldout_speech_dir))
    elif len(all_speech) >= 4:
        calib_sp = [c for i, c in enumerate(all_speech) if i % 2 == 0]
        heldout_sp = [c for i, c in enumerate(all_speech) if i % 2 == 1]
        heldout_sp_lang_map = calib_sp_lang_map
    else:
        raise ValueError(
            f"Need at least 4 speech clips for automatic calib/held-out split (got {len(all_speech)}); "
            "provide --heldout-speech-dir or >= 4 speech clips"
        )

    model = CohereReferenceModel.from_dir(args.model_dir)
    adapter = CohereAsrAdapter(model)
    lens = CohereJacobianLens.load(args.lens) if args.lens else None

    fsm.dispatch(WeightEditEvent.LOAD_CALIBRATION)
    calib_prompts_weighted = (
        _build_multi_prompt_calib(prompt, verbatim_boost=args.verbatim_boost, adapter=adapter)
        if args.multi_prompt
        else [(prompt, 1.0)]
    )
    calib_prompt_specs = [p for p, _w in calib_prompts_weighted]
    eval_prompts = _build_multi_prompt_eval(adapter, prompt) if args.multi_prompt else [prompt]

    default_k = min(2, model.cfg.dec_layers) if solver is EditSolver.SEQUENTIAL_VJP else 1
    layers = _parse_layer_list(args.layers, model.cfg.dec_layers, default_last_k=default_k)
    deltas: dict[str, np.ndarray] = {}
    solution_summaries: dict[str, Any] = {}
    calib_audit_summary: dict[str, Any] = {}

    if solver is EditSolver.SEQUENTIAL_VJP and strategy in (EditStrategy.NULLSPACE, EditStrategy.COMBINED):
        calm_heads: dict[tuple[str, int, int], float] | None = None
        if strategy is EditStrategy.COMBINED:
            report_c, _pack_c = audit_hallucinations(
                adapter,
                calib_ns,
                calib_sp,
                prompt,
                lens=lens,
                ablate_top_k=args.ablate_top_k,
                max_new_tokens=args.max_new_tokens,
                use_exact_vjp=True,
            )
            beneficial = [
                hs
                for hs in report_c.head_scores
                if hs.ablation_hr_delta is not None
                and hs.ablation_hr_delta < 0.0
                and (hs.ablation_speech_kl is None or hs.ablation_speech_kl <= args.max_head_kl)
            ]
            beneficial.sort(key=lambda h: (h.ablation_hr_delta or 0.0, h.ablation_speech_kl or 0.0))
            if beneficial:
                calm_heads = {
                    (hs.kind, hs.layer, hs.head): float(args.head_calm_gamma)
                    for hs in beneficial[: args.max_calm_heads]
                }

        seq_cfg = SequentialEditConfig(
            layers=tuple(layers),
            lambda_preserve=args.lambda_preserve,
            lambda_reg=args.lambda_reg,
            max_rel_frob=args.max_rel_frob,
            margin_buffer=args.margin_buffer,
            calm_heads=calm_heads,
            include_trailing_silence=bool(args.trailing_silence),
            accumulate_fp64=True,
            use_exact_nullspace=bool(args.use_exact_nullspace),
            nullspace_tol=args.nullspace_rel_tol,
        )

        # Pre-encode every speech WAV (plus optional quiet/noisy & trailing-silence copies) ONCE before prompt pairing.
        speech_items: list[tuple[Any, ...]] = []
        trailing_items: list[tuple[Any, ...]] | None = [] if args.trailing_silence else None
        for idx_sp, (name, pcm) in enumerate(calib_sp):
            enc_base = model.encode(pcm, compute_aux=False).enc_bridged
            enc_quiet: np.ndarray | None = None
            enc_noisy: np.ndarray | None = None
            if args.augment_speech_cov:
                quiet_pcm, noisy_pcm = _augment_speech_pcm(pcm, seed=20261215 + idx_sp)
                enc_quiet = model.encode(quiet_pcm, compute_aux=False).enc_bridged
                enc_noisy = model.encode(noisy_pcm, compute_aux=False).enc_bridged
            enc_padded: np.ndarray | None = None
            if args.trailing_silence:
                if seq_cfg.trailing_pad_samples > 0:
                    padded_pcm = np.concatenate(
                        [pcm, np.zeros((seq_cfg.trailing_pad_samples,), dtype=pcm.dtype)]
                    )
                    enc_padded = model.encode(padded_pcm, compute_aux=False).enc_bridged
                else:
                    enc_padded = enc_base

            clip_prompts = (
                _select_speech_prompts_for_clip(
                    adapter,
                    name,
                    prompt,
                    calib_prompts=calib_prompt_specs,
                    lang_map=calib_sp_lang_map,
                    include_auto_verbatim=True,
                )
                if args.multi_prompt
                else [prompt]
            )
            for p_spec in clip_prompts:
                speech_items.append((enc_base, p_spec))
                if enc_quiet is not None and enc_noisy is not None:
                    speech_items.append((enc_quiet, p_spec))
                    speech_items.append((enc_noisy, p_spec))
                if trailing_items is not None and enc_padded is not None:
                    ref_gen, _txt, _tr = adapter.decode_greedy(
                        enc_base,
                        p_spec,
                        max_new_tokens=args.max_new_tokens,
                        overlay=None,
                    )
                    trailing_items.append((enc_padded, p_spec, list(ref_gen)))

        speech_covs, total_speech_tokens = collect_speech_covariances(
            adapter,
            speech_items,
            layers,
            max_new_tokens=args.max_new_tokens,
            need_eigh=args.use_exact_nullspace,
        )
        trigger_encs = [model.encode(pcm, compute_aux=False).enc_bridged for _name, pcm in calib_ns]

        deltas, seq_diags = solve_sequential_exact_vjp(
            adapter,
            trigger_encs,
            calib_prompts_weighted,
            speech_covs,
            seq_cfg,
            trailing_speech_items=trailing_items,
        )
        solution_summaries.update(seq_diags)
        calib_audit_summary = {
            "solver": solver.value,
            "n_calib_nonspeech": len(calib_ns),
            "n_calib_speech": len(calib_sp),
            "n_calib_speech_tokens": int(total_speech_tokens),
            "n_calib_prompts": len(calib_prompts_weighted),
            "augment_speech_cov": bool(args.augment_speech_cov),
            "trailing_silence": bool(args.trailing_silence),
        }
    else:
        report, pack = audit_hallucinations(
            model,
            calib_ns,
            calib_sp,
            prompt,
            lens=lens,
            ablate_top_k=args.ablate_top_k if strategy in (EditStrategy.HEAD_CALM, EditStrategy.COMBINED) else 0,
            max_new_tokens=args.max_new_tokens,
        )
        calib_audit_summary = {
            "solver": solver.value,
            "n_nonspeech": report.n_nonspeech,
            "n_hallucinated": report.n_hallucinated,
            "hallucination_rate": report.hallucination_rate,
        }

        if strategy in (EditStrategy.HEAD_CALM, EditStrategy.COMBINED):
            head_scales: dict[tuple[str, int, int], float] = {}
            beneficial = [
                hs
                for hs in report.head_scores
                if hs.ablation_hr_delta is not None
                and hs.ablation_hr_delta < 0.0
                and (hs.ablation_speech_kl is None or hs.ablation_speech_kl <= args.max_head_kl)
            ]
            beneficial.sort(key=lambda h: (h.ablation_hr_delta or 0.0, h.ablation_speech_kl or 0.0))
            for hs in beneficial[: args.max_calm_heads]:
                head_scales[(hs.kind, hs.layer, hs.head)] = float(args.head_calm_gamma)
            if head_scales:
                needed_keys = {adapter.o_proj_key(kind, ly) for (kind, ly, _h) in head_scales}
                w_map = {k: model.get_weight(k) for k in sorted(needed_keys)}
                calm_deltas = build_head_calming_deltas(w_map, head_scales, model.cfg)
                deltas.update(calm_deltas)
                solution_summaries["head_calming"] = {
                    f"{k}:{ly}:{h}": g for (k, ly, h), g in sorted(head_scales.items())
                }

        if strategy in (EditStrategy.NULLSPACE, EditStrategy.COMBINED) and report.n_hallucinated > 0:
            for layer in layers:
                x_hal = np.asarray(pack["ffn_x_hal"][layer], dtype=np.float64)
                dy_eos = np.asarray(pack["delta_y_eos"][layer], dtype=np.float64) * float(args.steer_strength)
                cov_sp = np.asarray(pack["ffn_cov_speech"][layer], dtype=np.float64)
                if x_hal.shape[0] == 0:
                    continue
                key = adapter.ffn_down_key(layer)
                w = model.get_weight(key)
                sol: WeightEditSolution = solve_nullspace_weight_edit(
                    w,
                    x_hal,
                    dy_eos,
                    cov_sp,
                    lambda_preserve=args.lambda_preserve,
                    lambda_reg=args.lambda_reg,
                    use_exact_nullspace=args.use_exact_nullspace,
                    nullspace_rel_tol=args.nullspace_rel_tol,
                    max_rel_frob_norm=args.max_rel_frob,
                )
                deltas[key] = deltas[key] + sol.delta_w if key in deltas else sol.delta_w
                solution_summaries[key] = sol.to_dict()

        if strategy == EditStrategy.ERASURE and report.n_hallucinated > 0:
            for layer in layers:
                direction = np.asarray(pack["hal_direction"][layer], dtype=np.float64)
                if float(np.linalg.norm(direction)) <= 1e-12:
                    continue
                cov_sp = np.asarray(pack["ffn_cov_speech"][layer], dtype=np.float64)
                key = adapter.ffn_down_key(layer)
                w = model.get_weight(key)
                sol = solve_rank1_concept_erasure(
                    w,
                    direction,
                    cov_sp,
                    strength=args.erasure_strength,
                    use_exact_nullspace=args.use_exact_nullspace,
                    nullspace_rel_tol=args.nullspace_rel_tol,
                    max_rel_frob_norm=args.max_rel_frob,
                )
                deltas[key] = deltas[key] + sol.delta_w if key in deltas else sol.delta_w
                solution_summaries[key] = sol.to_dict()

    if not deltas:
        fsm.dispatch(WeightEditEvent.NUMERICAL_FAULT)
        print("[edit] no weight deltas produced (zero active trigger margins or no beneficial heads).")
        return 1

    for key, info in sorted(solution_summaries.items()):
        if isinstance(info, dict) and "rel_frob_norm" in info:
            tr_scale = info.get("trust_region_scale", 1.0)
            p_drift = info.get("preserve_rel_drift", 0.0)
            print(
                f"  [solve] {key}: rel_frob={info['rel_frob_norm']:.5f} "
                f"trust_region_scale={tr_scale:.4f} preserve_rel_drift={p_drift:.5f}"
            )

    fsm.dispatch(WeightEditEvent.SOLVE_EDIT)

    # Symmetric quantization simulation applied identically to before and after during gating.
    if sim_quant_mode is SimQuantMode.NONE:
        before_ov: WeightOverlay | None = None
        after_ov = adapter.make_overlay(delta_weights=deltas)
    else:
        quant_keys = sorted(
            set(deltas.keys())
            | {adapter.ffn_down_key(ly) for ly in range(adapter.spec.dec_layers)}
            | {adapter.o_proj_key(k, ly) for ly in range(adapter.spec.dec_layers) for k in ("self", "cross")}
        )
        before_ov = make_quant_simulated_overlay(adapter, {}, mode=sim_quant_mode, target_keys=quant_keys)
        after_ov = make_quant_simulated_overlay(adapter, deltas, mode=sim_quant_mode, target_keys=quant_keys)

    ho_ns_enc = [(name, model.encode(pcm, compute_aux=False).enc_bridged) for name, pcm in heldout_ns]
    ho_sp_encs = [(name, model.encode(pcm, compute_aux=False).enc_bridged) for name, pcm in heldout_sp]

    speech_baselines_by_prompt, extra_speech_prompts = _build_speech_baselines_by_prompt(
        adapter,
        ho_sp_encs,
        prompt,
        eval_prompts=eval_prompts,
        calib_prompts=calib_prompt_specs,
        multi_prompt=bool(args.multi_prompt),
        overlay=before_ov,
        max_new_tokens=args.max_new_tokens,
        lang_map=heldout_sp_lang_map,
    )

    before_eval = _eval_overlay_multi_prompt(
        adapter,
        ho_ns_enc,
        speech_baselines_by_prompt,
        eval_prompts,
        overlay=before_ov,
        base_overlay=before_ov,
        max_new_tokens=args.max_new_tokens,
        extra_speech_prompts=extra_speech_prompts,
    )
    after_eval = _eval_overlay_multi_prompt(
        adapter,
        ho_ns_enc,
        speech_baselines_by_prompt,
        eval_prompts,
        overlay=after_ov,
        base_overlay=before_ov,
        max_new_tokens=args.max_new_tokens,
        extra_speech_prompts=extra_speech_prompts,
    )

    after_mean_kl = float(after_eval.get("mean_speech_kl", after_eval["mean_speech_step0_kl"]))
    after_max_kl = float(after_eval.get("max_speech_kl", after_eval["mean_speech_step0_kl"]))
    nonspeech_improved = (
        after_eval["hallucination_rate"] < before_eval["hallucination_rate"]
        or (
            after_eval["hallucination_rate"] == before_eval["hallucination_rate"]
            and after_eval["mean_nonspeech_margin"] < before_eval["mean_nonspeech_margin"] - 1e-3
        )
    )
    gate_ok = (
        nonspeech_improved
        and after_eval["speech_exact_match_rate"] >= args.min_speech_exact_match
        and after_mean_kl <= args.max_speech_kl
        and after_max_kl <= args.max_speech_max_kl
    )
    fsm.dispatch(WeightEditEvent.GATE_PASSED if gate_ok else WeightEditEvent.GATE_REGRESSED)

    summary: dict[str, Any] = {
        "fsm": {
            "state": fsm.snapshot().state.value,
            "transitions": fsm.snapshot().transitions,
            "last_event": None if fsm.snapshot().last_event is None else fsm.snapshot().last_event.value,
        },
        "solver": solver.value,
        "strategy": strategy.value,
        "sim_quant": sim_quant_mode.value,
        "multi_prompt": bool(args.multi_prompt),
        "calib_prompts": [{"prompt": _prompt_label(p), "weight": float(w)} for p, w in calib_prompts_weighted],
        "eval_prompts": [_prompt_label(p) for p in eval_prompts],
        "prompt": {"lang": args.lang, "mode": args.mode},
        "calib_audit": calib_audit_summary,
        "solutions": solution_summaries,
        "heldout_before": before_eval,
        "heldout_after": after_eval,
        "gate_passed": gate_ok,
    }

    n_ho_ns = int(after_eval["n_nonspeech"])
    n_ho_sp = int(after_eval["n_speech"])
    ns_res_pct = (100.0 / n_ho_ns) if n_ho_ns > 0 else float("inf")
    sp_res_pct = (100.0 / n_ho_sp) if n_ho_sp > 0 else float("inf")
    print(
        f"[edit] solver={solver.value} strategy={strategy.value} sim_quant={sim_quant_mode.value} "
        f"fsm={fsm.snapshot().state.value} "
        f"heldout HR: {before_eval['n_hallucinated']}/{n_ho_ns} "
        f"({100.0 * before_eval['hallucination_rate']:.1f}%) -> "
        f"{after_eval['n_hallucinated']}/{n_ho_ns} "
        f"({100.0 * after_eval['hallucination_rate']:.1f}%, N={n_ho_ns}, 100/N={ns_res_pct:.1f}%), "
        f"margin: {before_eval['mean_nonspeech_margin']:+.2f} -> {after_eval['mean_nonspeech_margin']:+.2f}, "
        f"speech exact: {after_eval['speech_exact_match_count']}/{n_ho_sp} "
        f"(N={n_ho_sp}, 100/N={sp_res_pct:.1f}%, mean_kl={after_mean_kl:.5f}, max_kl={after_max_kl:.5f})"
    )

    if gate_ok and args.out_dir:
        ckpt_path, manifest_path = export_edited_checkpoint(
            args.model_dir,
            args.out_dir,
            deltas,
            stage=f"cohere_weight_edit_{solver.value}_{strategy.value}",
            manifest_extra=summary,
        )
        summary["exported_checkpoint"] = str(ckpt_path)
        summary["exported_manifest"] = str(manifest_path)
        print(f"[edit] exported derived checkpoint to {ckpt_path} (manifest: {manifest_path})")
    elif not gate_ok:
        print("[edit] gate FAILED — rolled back; no checkpoint exported.", file=sys.stderr)

    if args.report_md or args.report_html:
        ho_diff_clips = [(f"ns:{n}", e) for n, e in ho_ns_enc] + [(f"sp:{n}", e) for n, e in ho_sp_encs]
        if args.multi_prompt:
            sp_diff_prompts = [
                _select_speech_prompts_for_clip(
                    adapter,
                    n,
                    prompt,
                    calib_prompts=calib_prompt_specs,
                    lang_map=heldout_sp_lang_map,
                    include_auto_verbatim=False,
                )[0]
                for n, _e in ho_sp_encs
            ]
            diff_prompts: Any = [prompt] * len(ho_ns_enc) + sp_diff_prompts
        else:
            diff_prompts = prompt
        diff_res = compare_checkpoints(
            adapter,
            adapter,
            ho_diff_clips,
            diff_prompts,
            max_new_tokens=args.max_new_tokens,
            overlay_a=before_ov,
            overlay_b=after_ov,
        )
        primary_label = _prompt_label(prompt)
        if args.report_md:
            md_content = render_diff_markdown(diff_res)
            if args.multi_prompt:
                md_content = md_content + _render_multi_prompt_gate_markdown(
                    before_eval,
                    after_eval,
                    gate_passed=gate_ok,
                    primary_label=primary_label,
                    sim_quant=sim_quant_mode.value,
                )
            md_path = _write_text_file(args.report_md, md_content)
            print(f"[edit] wrote {md_path}")
        if args.report_html:
            html_content = render_diff_html(diff_res)
            if args.multi_prompt:
                gate_html = _render_multi_prompt_gate_html(
                    before_eval,
                    after_eval,
                    gate_passed=gate_ok,
                    primary_label=primary_label,
                    sim_quant=sim_quant_mode.value,
                )
                closing = "</div></body></html>"
                if closing in html_content:
                    html_content = html_content.replace(closing, gate_html + "\n" + closing, 1)
                else:
                    html_content = html_content + gate_html
            html_path = _write_text_file(args.report_html, html_content)
            print(f"[edit] wrote {html_path}")

    if args.json_out:
        out_path = _write_text_file(args.json_out, json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
        print(f"[edit] wrote {out_path}")

    return 0 if gate_ok else 1


def add_cohere_trace_arguments(parser: argparse.ArgumentParser) -> None:
    """Registers subcommands for `ane-weights cohere-trace`."""
    sub = parser.add_subparsers(dest="trace_action", required=True)

    p_fit = sub.add_parser(TraceAction.FIT_LENS.value, help="Fit and save a Cohere decoder Jacobian Lens (.npz).")
    p_fit.add_argument("--model-dir", required=True, help="Cohere Transcribe 2.0 checkpoint directory.")
    p_fit.add_argument("--audio-dir", required=True, help="Directory of 16 kHz speech WAVs for lens calibration.")
    p_fit.add_argument("--glob", default="*.wav", help="Glob pattern under --audio-dir (default: *.wav).")
    p_fit.add_argument("--max-clips", type=int, default=12, help="Maximum calibration clips (default: 12).")
    p_fit.add_argument("--lang", default="en", help="Prompt language or 'auto' (default: en).")
    p_fit.add_argument("--mode", choices=("clean", "verbatim"), default="clean")
    p_fit.add_argument("--dim-batch", type=int, default=64, help="Cotangent batch size for VJP (default: 64).")
    p_fit.add_argument("--max-new-tokens", type=int, default=64)
    p_fit.add_argument("--include-prompt", action="store_true")
    p_fit.add_argument("--include-last", action="store_true")
    p_fit.add_argument("--compute-diag", action="store_true")
    p_fit.add_argument(
        "--compute-step-jacobians",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Estimate per-layer step Jacobians J_{l->l+1} (default: enabled).",
    )
    p_fit.add_argument(
        "--fp64-vjp",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Accumulate decoder VJP GEMMs in FP64 (default: enabled).",
    )
    p_fit.add_argument(
        "--sketch-probes",
        type=int,
        default=0,
        help="When > 0, run fast O(N) Hutchinson spectral sketch and save JSON instead of full lens.",
    )
    p_fit.add_argument("--out", required=True, help="Output .npz (or sketch .json) path.")

    p_tr = sub.add_parser(TraceAction.TRACE.value, help="Trace one WAV with Aux-CTC, Logit/J-Lens, J-DLA, and VJP.")
    p_tr.add_argument("--model-dir", required=True)
    p_tr.add_argument("--wav", required=True, help="Path to 16 kHz mono WAV.")
    p_tr.add_argument("--lens", default=None, help="Optional fitted CohereJacobianLens .npz path.")
    p_tr.add_argument("--lang", default="en")
    p_tr.add_argument("--mode", choices=("clean", "verbatim"), default="clean")
    p_tr.add_argument("--top-k", type=int, default=5)
    p_tr.add_argument("--max-new-tokens", type=int, default=64)
    p_tr.add_argument("--max-vjp-steps", type=int, default=8)
    p_tr.add_argument(
        "--exact-subblock-jdla",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use exact intra-layer sub-block cotangents for J-DLA (default: enabled).",
    )
    p_tr.add_argument(
        "--mel-occlusion-bands",
        type=int,
        default=0,
        help="When > 0, run pure-NumPy FFT mel-band and time-bin causal occlusion (default: 0).",
    )
    p_tr.add_argument("--json-out", default=None)
    p_tr.add_argument("--report-md", default=None)
    p_tr.add_argument("--report-html", default=None)

    p_patch = sub.add_parser(
        TraceAction.PATCH.value,
        help="Run counterfactual clean->corrupt activation patching and correlate restoration with exact J-DLA.",
    )
    p_patch.add_argument("--model-dir", required=True)
    p_patch.add_argument("--clean-audio", required=True, help="Path to clean 16 kHz mono WAV.")
    p_patch.add_argument("--corrupt-audio", required=True, help="Path to corrupted/trigger 16 kHz mono WAV.")
    p_patch.add_argument("--lang", default="en")
    p_patch.add_argument("--mode", choices=("clean", "verbatim"), default="clean")
    p_patch.add_argument("--step-idx", type=int, default=0)
    p_patch.add_argument("--components", default="ffn,cross_head,self_head,hidden")
    p_patch.add_argument("--top-k", type=int, default=10)
    p_patch.add_argument("--json-out", default=None)
    p_patch.add_argument("--report-md", default=None)
    p_patch.add_argument("--report-html", default=None)

    p_cmp = sub.add_parser(
        TraceAction.COMPARE.value,
        help="Compare two checkpoints (text diffs, step-0 margins, full-transcript KL, and Jacobian CKA).",
    )
    p_cmp.add_argument("--model-a", required=True, help="Baseline checkpoint directory.")
    p_cmp.add_argument("--model-b", required=True, help="Candidate/edited checkpoint directory.")
    p_cmp.add_argument("--audio-dir", default=None)
    p_cmp.add_argument("--speech-dir", default=None)
    p_cmp.add_argument("--nonspeech-dir", default=None)
    p_cmp.add_argument("--use-trigger-bank", action="store_true")
    p_cmp.add_argument("--lens-a", default=None)
    p_cmp.add_argument("--lens-b", default=None)
    p_cmp.add_argument("--lang", default="en")
    p_cmp.add_argument("--mode", choices=("clean", "verbatim"), default="clean")
    p_cmp.add_argument("--max-clips", type=int, default=16)
    p_cmp.add_argument("--max-new-tokens", type=int, default=64)
    p_cmp.add_argument("--json-out", default=None)
    p_cmp.add_argument("--report-md", default=None)
    p_cmp.add_argument("--report-html", default=None)

    p_aud = sub.add_parser(TraceAction.AUDIT.value, help="Audit non-speech hallucinations and rank crazy heads.")
    p_aud.add_argument("--model-dir", required=True)
    p_aud.add_argument("--speech-dir", required=True)
    p_aud.add_argument("--nonspeech-dir", default=None)
    p_aud.add_argument("--use-trigger-bank", action="store_true")
    p_aud.add_argument("--lens", default=None)
    p_aud.add_argument("--lang", default="de")
    p_aud.add_argument("--mode", choices=("clean", "verbatim"), default="clean")
    p_aud.add_argument("--max-speech", type=int, default=12)
    p_aud.add_argument("--max-nonspeech", type=int, default=24)
    p_aud.add_argument("--ablate-top-k", type=int, default=8)
    p_aud.add_argument("--max-new-tokens", type=int, default=24)
    p_aud.add_argument(
        "--fp64-vjp",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use exact FP64 per-clip decoder VJP for attribution and calibration targets (default: enabled).",
    )
    p_aud.add_argument("--json-out", default=None)

    p_ed = sub.add_parser(
        TraceAction.EDIT.value,
        aliases=(TraceAction.EDIT_WEIGHTS.value,),
        help="Solve sequential exact-VJP or null-space weight edits, verify held-out gates, and export checkpoint.",
    )
    p_ed.add_argument("--model-dir", required=True)
    p_ed.add_argument("--speech-dir", required=True)
    p_ed.add_argument("--nonspeech-dir", default=None)
    p_ed.add_argument("--heldout-speech-dir", default=None)
    p_ed.add_argument("--heldout-nonspeech-dir", default=None)
    p_ed.add_argument("--use-trigger-bank", action="store_true")
    p_ed.add_argument("--lens", default=None)
    p_ed.add_argument("--lang", default="de")
    p_ed.add_argument("--mode", choices=("clean", "verbatim"), default="clean")
    p_ed.add_argument(
        "--solver",
        choices=tuple(s.value for s in EditSolver),
        default=EditSolver.SEQUENTIAL_VJP.value,
        help="Weight-edit solver: sequential-vjp (default, no lens needed) or averaged-lens.",
    )
    p_ed.add_argument(
        "--strategy",
        choices=tuple(s.value for s in EditStrategy),
        default=EditStrategy.NULLSPACE.value,
    )
    p_ed.add_argument("--layers", default=None, help="Comma-separated decoder layer indices.")
    p_ed.add_argument("--lambda-preserve", type=float, default=10.0)
    p_ed.add_argument("--lambda-reg", type=float, default=1e-2)
    p_ed.add_argument("--steer-strength", type=float, default=1.0)
    p_ed.add_argument("--erasure-strength", type=float, default=1.0)
    p_ed.add_argument("--use-exact-nullspace", action="store_true")
    p_ed.add_argument("--nullspace-rel-tol", type=float, default=1e-3)
    p_ed.add_argument("--max-rel-frob", type=float, default=0.15)
    p_ed.add_argument("--margin-buffer", type=float, default=2.5)
    p_ed.add_argument("--multi-prompt", action="store_true", help="Calibrate clean+verbatim+auto & eval 8 modes.")
    p_ed.add_argument("--verbatim-boost", type=float, default=1.5)
    p_ed.add_argument(
        "--sim-quant",
        choices=tuple(m.value for m in SimQuantMode),
        default=SimQuantMode.BF16_MATRIX8.value,
        help="Symmetric deployed quantization simulation during before/after gating (default: bf16_matrix8).",
    )
    p_ed.add_argument("--trailing-silence", action="store_true", help="Include post-speech trailing-silence padding.")
    p_ed.add_argument("--augment-speech-cov", action="store_true", help="Augment C_0 with -18 dB & +5 dB pink noise.")
    p_ed.add_argument("--ablate-top-k", type=int, default=8)
    p_ed.add_argument("--max-calm-heads", type=int, default=3)
    p_ed.add_argument("--head-calm-gamma", type=float, default=0.0)
    p_ed.add_argument("--max-head-kl", type=float, default=0.05)
    p_ed.add_argument("--min-speech-exact-match", type=float, default=0.95)
    p_ed.add_argument("--max-speech-kl", type=float, default=0.10)
    p_ed.add_argument("--max-speech-max-kl", type=float, default=0.015)
    p_ed.add_argument("--max-speech", type=int, default=16)
    p_ed.add_argument("--max-nonspeech", type=int, default=24)
    p_ed.add_argument("--max-new-tokens", type=int, default=32)
    p_ed.add_argument("--out-dir", default=None, help="Optional directory to export derived checkpoint if gate passes.")
    p_ed.add_argument("--json-out", default=None)
    p_ed.add_argument("--report-md", default=None)
    p_ed.add_argument("--report-html", default=None)


def run_cohere_trace_args(args: argparse.Namespace) -> int:
    """Dispatches `ane-weights cohere-trace` sub-actions."""
    action = TraceAction(args.trace_action)
    match action:
        case TraceAction.FIT_LENS:
            return run_fit_lens(args)
        case TraceAction.TRACE:
            return run_trace_clip(args)
        case TraceAction.PATCH:
            return run_patch(args)
        case TraceAction.COMPARE:
            return run_compare(args)
        case TraceAction.AUDIT:
            return run_audit(args)
        case TraceAction.EDIT | TraceAction.EDIT_WEIGHTS:
            return run_edit_weights(args)
    raise AssertionError(f"Unhandled TraceAction: {action!r}")


__all__ = [
    "CLI_DESCRIPTION",
    "EditSolver",
    "EditStrategy",
    "TraceAction",
    "add_cohere_trace_arguments",
    "run_cohere_trace_args",
]
