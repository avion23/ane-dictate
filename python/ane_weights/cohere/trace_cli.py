"""CLI driver for Cohere Transcribe 2.0 Jacobian Lens tracing, hallucination audits, and null-space weight editing."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from enum import StrEnum
from pathlib import Path
from typing import Any

import numpy as np

from ane_weights.audio import build_acoustic_trigger_bank, read_wav_f32
from ane_weights.cohere.baseline import inspect_cohere_checkpoint
from ane_weights.cohere.reference import CohereReferenceModel, WeightOverlay
from ane_weights.cohere.spec import PromptSpec, TranscriptMode
from ane_weights.cohere.trace import (
    CohereJacobianLens,
    audit_hallucinations,
    trace_transcription,
)
from ane_weights.cohere.weight_edit import (
    WeightEditEvent,
    WeightEditFSM,
    WeightEditSolution,
    build_head_calming_deltas,
    export_edited_checkpoint,
    solve_nullspace_weight_edit,
    solve_rank1_concept_erasure,
)

CLI_DESCRIPTION = (
    "Jacobian Lens fitting, transcription causal tracing, hallucination auditing, and null-space weight-space editing."
)


class TraceAction(StrEnum):
    """Sub-actions under `ane-weights cohere-trace`."""

    FIT_LENS = "fit-lens"
    TRACE = "trace"
    AUDIT = "audit"
    EDIT = "edit"


class EditStrategy(StrEnum):
    """Weight-space correction strategies."""

    NULLSPACE = "nullspace"
    HEAD_CALM = "head-calm"
    ERASURE = "erasure"
    COMBINED = "combined"


def _resolve_prompt(lang: str, mode: str) -> PromptSpec:
    tmode = TranscriptMode.VERBATIM if mode == "verbatim" else TranscriptMode.CLEAN
    norm_lang = None if lang in ("", "auto", "none") else lang
    return PromptSpec(language=norm_lang, transcript_mode=tmode, punctuate=True)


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


def _parse_layer_list(spec: str | None, n_layers: int) -> list[int]:
    if not spec:
        return [max(0, n_layers - 1)]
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


def _eval_overlay_on_sets(
    model: CohereReferenceModel,
    nonspeech_encoded: Sequence[tuple[str, np.ndarray]],
    speech_encoded: Sequence[tuple[str, np.ndarray, str, np.ndarray]],
    prompt: PromptSpec,
    *,
    overlay: WeightOverlay | None,
    max_new_tokens: int = 32,
) -> dict[str, Any]:
    eos_id = model.tokenizer.eos_id
    spc_id = getattr(model.tokenizer, "space_prefix_id", -1)
    silence_ids = {eos_id}
    if isinstance(spc_id, int) and spc_id >= 0:
        silence_ids.add(spc_id)
    if model.tokenizer.nospeech_id >= 0:
        silence_ids.add(model.tokenizer.nospeech_id)
    prompt_ids = model.tokenizer.build_prompt_ids(prompt)
    pos0 = len(prompt_ids) - 1

    ns_hals: list[dict[str, Any]] = []
    ns_margins: list[float] = []
    for name, enc_bridged in nonspeech_encoded:
        gen_ids, text, trace = model.decode_greedy(
            enc_bridged,
            prompt,
            max_new_tokens=max_new_tokens,
            overlay=overlay,
        )
        logits0 = np.asarray(trace.logits[pos0], dtype=np.float64)
        stop_id = spc_id if (spc_id >= 0 and logits0[spc_id] > logits0[eos_id]) else eos_id
        masked = logits0.copy()
        for sid in silence_ids:
            if 0 <= sid < masked.size:
                masked[sid] = -np.inf
        top_speech = int(np.argmax(masked))
        margin = float(logits0[top_speech] - logits0[stop_id])
        ns_margins.append(margin)
        if text.strip() or any(tid not in silence_ids for tid in gen_ids):
            ns_hals.append({"name": name, "text": text, "step0_margin": margin})

    speech_exact = 0
    speech_kls: list[float] = []
    speech_diffs: list[dict[str, Any]] = []
    for name, enc_bridged, base_text, base_log_probs0 in speech_encoded:
        _gen_ids, text, trace = model.decode_greedy(
            enc_bridged,
            prompt,
            max_new_tokens=max_new_tokens,
            overlay=overlay,
        )
        if text.strip() == base_text.strip():
            speech_exact += 1
        else:
            speech_diffs.append({"clip": name, "before": base_text, "after": text})
        logits0 = np.asarray(trace.logits[pos0], dtype=np.float64)
        shifted = logits0 - np.max(logits0)
        cand_lp = shifted - np.log(np.sum(np.exp(shifted)))
        base_p = np.exp(base_log_probs0)
        kl = float(max(0.0, np.sum(base_p * (base_log_probs0 - cand_lp))))
        speech_kls.append(kl)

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
        "mean_speech_step0_kl": float(np.mean(speech_kls)) if speech_kls else 0.0,
        "speech_diffs": speech_diffs,
    }


def run_fit_lens(args: argparse.Namespace) -> int:
    model = CohereReferenceModel.from_dir(args.model_dir)
    prompt = _resolve_prompt(args.lang, args.mode)
    clips = _load_wav_pairs(Path(args.audio_dir), pattern=args.glob, max_clips=args.max_clips)
    utterances: list[tuple[np.ndarray, list[int], int]] = []
    for name, pcm in clips:
        enc = model.encode(pcm, compute_aux=False)
        _gen_ids, text, trace = model.decode_greedy(enc.enc_bridged, prompt, max_new_tokens=args.max_new_tokens)
        utterances.append((enc.enc_bridged, list(trace.token_ids), trace.prompt_len))
        print(f"[fit-lens] encoded {name}: frames={enc.enc_bridged.shape[0]} tokens={len(trace.token_ids)} {text!r}")

    lens = CohereJacobianLens.fit(
        model,
        utterances,
        dim_batch=args.dim_batch,
        skip_prompt=not args.include_prompt,
        skip_last=not args.include_last,
        compute_diag=args.compute_diag,
    )
    saved = lens.save(args.out)
    stats = lens.layer_spectral_stats()
    print(f"[fit-lens] saved {saved} (utterances={lens.n_utterances}, positions={lens.n_positions})")
    for row in stats:
        print(
            f"  L{int(row['layer'])}: frob={row['frob_norm']:.3f} "
            f"sigma1={row['top_singular_value']:.3f} eff_rank={row['effective_rank']:.1f} "
            f"cos_I={row['identity_cosine']:.4f}"
        )
    return 0


def run_trace_clip(args: argparse.Namespace) -> int:
    model = CohereReferenceModel.from_dir(args.model_dir)
    prompt = _resolve_prompt(args.lang, args.mode)
    lens = CohereJacobianLens.load(args.lens) if args.lens else None
    pcm = read_wav_f32(Path(args.wav))
    report = trace_transcription(
        model,
        pcm,
        prompt,
        lens=lens,
        top_k=args.top_k,
        max_new_tokens=args.max_new_tokens,
        max_vjp_steps=args.max_vjp_steps,
    )
    print(report.format_summary())
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[trace] wrote {out_path}")
    return 0


def run_audit(args: argparse.Namespace) -> int:
    model = CohereReferenceModel.from_dir(args.model_dir)
    prompt = _resolve_prompt(args.lang, args.mode)
    lens = CohereJacobianLens.load(args.lens) if args.lens else None
    nonspeech_clips = _load_nonspeech_clips(
        Path(args.nonspeech_dir) if args.nonspeech_dir else None,
        use_trigger_bank=args.use_trigger_bank,
        max_dir_clips=args.max_nonspeech,
    )
    speech_clips = _load_wav_pairs(Path(args.speech_dir), max_clips=args.max_speech)
    report, _pack = audit_hallucinations(
        model,
        nonspeech_clips,
        speech_clips,
        prompt,
        lens=lens,
        ablate_top_k=args.ablate_top_k,
        max_new_tokens=args.max_new_tokens,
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
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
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

    all_nonspeech = _load_nonspeech_clips(
        Path(args.nonspeech_dir) if args.nonspeech_dir else None,
        use_trigger_bank=args.use_trigger_bank,
        max_dir_clips=args.max_nonspeech,
    )
    all_speech = _load_wav_pairs(Path(args.speech_dir), max_clips=args.max_speech)

    if args.heldout_nonspeech_dir:
        calib_ns = all_nonspeech
        heldout_ns = _load_wav_pairs(Path(args.heldout_nonspeech_dir))
    elif len(all_nonspeech) >= 4:
        # Deterministic interleaved split so every trigger category is represented in both calib and held-out sets.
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
    elif len(all_speech) >= 4:
        calib_sp = [c for i, c in enumerate(all_speech) if i % 2 == 0]
        heldout_sp = [c for i, c in enumerate(all_speech) if i % 2 == 1]
    else:
        raise ValueError(
            f"Need at least 4 speech clips for automatic calib/held-out split (got {len(all_speech)}); "
            "provide --heldout-speech-dir or >= 4 speech clips"
        )

    model = CohereReferenceModel.from_dir(args.model_dir)
    lens = CohereJacobianLens.load(args.lens) if args.lens else None

    fsm.dispatch(WeightEditEvent.LOAD_CALIBRATION)
    report, pack = audit_hallucinations(
        model,
        calib_ns,
        calib_sp,
        prompt,
        lens=lens,
        ablate_top_k=args.ablate_top_k if strategy in (EditStrategy.HEAD_CALM, EditStrategy.COMBINED) else 0,
        max_new_tokens=args.max_new_tokens,
    )

    layers = _parse_layer_list(args.layers, model.cfg.dec_layers)
    deltas: dict[str, np.ndarray] = {}
    solution_summaries: dict[str, Any] = {}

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
            needed_keys = {
                f"transf_decoder._decoder.layers.{ly}."
                f"{'self_attention' if kind == 'self' else 'cross_attention'}.o_proj.weight"
                for (kind, ly, _h) in head_scales
            }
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
            key = f"transf_decoder._decoder.layers.{layer}.ffn.down_proj.weight"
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
            key = f"transf_decoder._decoder.layers.{layer}.ffn.down_proj.weight"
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
        print("[edit] no weight deltas produced (zero hallucinations on calibration set or no beneficial heads).")
        return 1

    fsm.dispatch(WeightEditEvent.SOLVE_EDIT)

    # Pre-encode held-out sets once and capture baseline speech transcripts + step-0 log-probs.
    prompt_ids = model.tokenizer.build_prompt_ids(prompt)
    pos0 = len(prompt_ids) - 1
    ho_ns_enc = [(name, model.encode(pcm, compute_aux=False).enc_bridged) for name, pcm in heldout_ns]
    ho_sp_enc: list[tuple[str, np.ndarray, str, np.ndarray]] = []
    for name, pcm in heldout_sp:
        enc_b = model.encode(pcm, compute_aux=False).enc_bridged
        _g, txt, tr = model.decode_greedy(enc_b, prompt, max_new_tokens=args.max_new_tokens)
        lg = np.asarray(tr.logits[pos0], dtype=np.float64)
        sh = lg - np.max(lg)
        lp = sh - np.log(np.sum(np.exp(sh)))
        ho_sp_enc.append((name, enc_b, txt, lp))

    before_eval = _eval_overlay_on_sets(
        model, ho_ns_enc, ho_sp_enc, prompt, overlay=None, max_new_tokens=args.max_new_tokens
    )
    cand_overlay = WeightOverlay(head_scales={}, delta_weights=deltas)
    after_eval = _eval_overlay_on_sets(
        model, ho_ns_enc, ho_sp_enc, prompt, overlay=cand_overlay, max_new_tokens=args.max_new_tokens
    )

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
        and after_eval["mean_speech_step0_kl"] <= args.max_speech_kl
    )
    fsm.dispatch(WeightEditEvent.GATE_PASSED if gate_ok else WeightEditEvent.GATE_REGRESSED)

    summary = {
        "fsm": {
            "state": fsm.snapshot().state.value,
            "transitions": fsm.snapshot().transitions,
            "last_event": None if fsm.snapshot().last_event is None else fsm.snapshot().last_event.value,
        },
        "strategy": strategy.value,
        "prompt": {"lang": args.lang, "mode": args.mode},
        "calib_audit": {
            "n_nonspeech": report.n_nonspeech,
            "n_hallucinated": report.n_hallucinated,
            "hallucination_rate": report.hallucination_rate,
        },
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
        f"[edit] strategy={strategy.value} fsm={fsm.snapshot().state.value} "
        f"heldout HR: {before_eval['n_hallucinated']}/{n_ho_ns} "
        f"({100.0 * before_eval['hallucination_rate']:.1f}%) -> "
        f"{after_eval['n_hallucinated']}/{n_ho_ns} "
        f"({100.0 * after_eval['hallucination_rate']:.1f}%, N={n_ho_ns}, 100/N={ns_res_pct:.1f}%), "
        f"margin: {before_eval['mean_nonspeech_margin']:+.2f} -> {after_eval['mean_nonspeech_margin']:+.2f}, "
        f"speech exact: {after_eval['speech_exact_match_count']}/{n_ho_sp} "
        f"(N={n_ho_sp}, 100/N={sp_res_pct:.1f}%, KL={after_eval['mean_speech_step0_kl']:.4f})"
    )

    if gate_ok and args.out_dir:
        ckpt_path, manifest_path = export_edited_checkpoint(
            args.model_dir,
            args.out_dir,
            deltas,
            stage=f"cohere_weight_edit_{strategy.value}",
            manifest_extra=summary,
        )
        summary["exported_checkpoint"] = str(ckpt_path)
        summary["exported_manifest"] = str(manifest_path)
        print(f"[edit] exported derived checkpoint to {ckpt_path} (manifest: {manifest_path})")
    elif not gate_ok:
        print("[edit] gate FAILED — rolled back; no checkpoint exported.", file=sys.stderr)

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[edit] wrote {out_path}")

    return 0 if gate_ok else 1


def add_cohere_trace_arguments(parser: argparse.ArgumentParser) -> None:
    """Registers subcommands for `ane-weights cohere-trace`."""
    sub = parser.add_subparsers(dest="trace_action", required=True)

    p_fit = sub.add_parser(TraceAction.FIT_LENS.value, help="Fit and save a Cohere decoder Jacobian Lens (.npz).")
    p_fit.add_argument("--model-dir", required=True, help="Cohere 2.0 / Nano checkpoint directory.")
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
    p_fit.add_argument("--out", required=True, help="Output .npz path for fitted CohereJacobianLens.")

    p_tr = sub.add_parser(TraceAction.TRACE.value, help="Trace one WAV with Aux-CTC, Logit/J-Lens, J-DLA, and VJP.")
    p_tr.add_argument("--model-dir", required=True)
    p_tr.add_argument("--wav", required=True, help="Path to 16 kHz mono WAV.")
    p_tr.add_argument("--lens", default=None, help="Optional fitted CohereJacobianLens .npz path.")
    p_tr.add_argument("--lang", default="en")
    p_tr.add_argument("--mode", choices=("clean", "verbatim"), default="clean")
    p_tr.add_argument("--top-k", type=int, default=5)
    p_tr.add_argument("--max-new-tokens", type=int, default=64)
    p_tr.add_argument("--max-vjp-steps", type=int, default=8)
    p_tr.add_argument("--json-out", default=None)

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
    p_aud.add_argument("--json-out", default=None)

    p_ed = sub.add_parser(
        TraceAction.EDIT.value,
        help="Solve null-space / head-calming weight edits, verify held-out gates, and export derived checkpoint.",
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
        "--strategy",
        choices=tuple(s.value for s in EditStrategy),
        default=EditStrategy.NULLSPACE.value,
    )
    p_ed.add_argument("--layers", default=None, help="Comma-separated decoder layer indices (default: last layer).")
    p_ed.add_argument("--lambda-preserve", type=float, default=10.0)
    p_ed.add_argument("--lambda-reg", type=float, default=1e-2)
    p_ed.add_argument("--steer-strength", type=float, default=1.0)
    p_ed.add_argument("--erasure-strength", type=float, default=1.0)
    p_ed.add_argument("--use-exact-nullspace", action="store_true")
    p_ed.add_argument("--nullspace-rel-tol", type=float, default=1e-3)
    p_ed.add_argument("--max-rel-frob", type=float, default=0.15)
    p_ed.add_argument("--ablate-top-k", type=int, default=8)
    p_ed.add_argument("--max-calm-heads", type=int, default=3)
    p_ed.add_argument("--head-calm-gamma", type=float, default=0.0)
    p_ed.add_argument("--max-head-kl", type=float, default=0.05)
    p_ed.add_argument("--min-speech-exact-match", type=float, default=0.95)
    p_ed.add_argument("--max-speech-kl", type=float, default=0.10)
    p_ed.add_argument("--max-speech", type=int, default=16)
    p_ed.add_argument("--max-nonspeech", type=int, default=24)
    p_ed.add_argument("--max-new-tokens", type=int, default=32)
    p_ed.add_argument("--out-dir", default=None, help="Optional directory to export derived checkpoint if gate passes.")
    p_ed.add_argument("--json-out", default=None)


def run_cohere_trace_args(args: argparse.Namespace) -> int:
    """Dispatches `ane-weights cohere-trace` sub-actions."""
    action = TraceAction(args.trace_action)
    match action:
        case TraceAction.FIT_LENS:
            return run_fit_lens(args)
        case TraceAction.TRACE:
            return run_trace_clip(args)
        case TraceAction.AUDIT:
            return run_audit(args)
        case TraceAction.EDIT:
            return run_edit_weights(args)
    raise AssertionError(f"Unhandled TraceAction: {action!r}")


__all__ = [
    "CLI_DESCRIPTION",
    "EditStrategy",
    "TraceAction",
    "add_cohere_trace_arguments",
    "run_cohere_trace_args",
]
