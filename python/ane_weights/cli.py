"""Command-line interface for weight-space inspection, probing, transforms, diff, verification, and evaluation."""

from __future__ import annotations

import argparse
import functools
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

from ane_weights import cma_es, corpus_audit, distill_ane, pipeline, prior_audit, raw_weights, tts_corpus, vocab_learn
from ane_weights.audit_ane import run_audit_ane
from ane_weights.cohere import pipeline as cohere_pipeline
from ane_weights.eval import closed_loop, compare, corpus, health_gates, multilingual, quality
from ane_weights.fourier import DEFAULT_FOURIER_SYM_THRESHOLD
from ane_weights.geometry import analyze_checkpoint_stats
from ane_weights.jlens import run_jlens
from ane_weights.policy import (
    DW_CONV_TARGET_L1,
    LN_MAX_EPS_OVER_MIN_VAR,
    LN_UNGUARDED_TARGET_SUM_X2,
    Q8_OUTLIER_REL_L2,
    LnGuard,
    default_cache_dir,
    default_model_dir,
)
from ane_weights.probing import run_probe_sounds
from ane_weights.safetensors_io import load_safetensors_numpy, resolve_safetensors_path
from ane_weights.transforms import apply_fix_pipeline
from ane_weights.types import FP16_MAX, Arch, BalanceMode, Command, EvalCommand, MagMode
from ane_weights.verify import diff_checkpoints, verify_checkpoints
from ane_weights.whisper_inspect import run_inspect

# The daemon latency benchmark is a standard-library script that also runs without this package
# (`python3 bench/latency.py`); `ane-weights bench` loads it from the source or installed share tree.
BENCH_LATENCY_SCRIPT = Path(__file__).resolve().parents[2] / "bench" / "latency.py"


@functools.cache
def _bench_latency() -> ModuleType:
    spec = importlib.util.spec_from_file_location("ane_dictate_bench_latency", BENCH_LATENCY_SCRIPT)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {BENCH_LATENCY_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _optional_float(text: str) -> float | None:
    return None if text.lower() == "none" else float(text)


def _residual_stats_from_audit(path: str | None) -> tuple[list[float] | None, list[float] | None]:
    """Per-layer (worst-frame sum(x^2), min centered variance) from an audit-ane JSON report, by layer index.

    The variances are None for a report written before audit-ane recorded `raw_ln_min_var`: the gauge then
    runs without its variance floor, exactly as it did for such reports.
    """
    if path is None:
        return None, None
    rows = sorted(json.loads(Path(path).read_text(encoding="utf-8"))["per_layer_max"], key=lambda r: int(r["layer"]))
    sums = [float(row["raw_ln_max_sum_x2"]) for row in rows]
    if not all("raw_ln_min_var" in row for row in rows):
        return sums, None
    return sums, [float(row["raw_ln_min_var"]) for row in rows]


def _add_fix_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", required=True, help="Source Parakeet model directory (read-only).")
    parser.add_argument("--out", required=True, help="Output directory for patched model.")
    parser.add_argument(
        "--balance-joint",
        action="store_true",
        help="Apply ReLU gauge balancing across joint.(enc,pred) and joint_net.2.",
    )
    parser.add_argument(
        "--balance-mode",
        default="inf",
        choices=("inf", "l2"),
        help="Gauge balancing norm: inf (Cauchy-inf) or l2.",
    )
    parser.add_argument(
        "--optimize-q8-clip",
        action="store_true",
        help="Clamp outlier weights on high-error rows, only in matrices that become INT8-eligible as a whole.",
    )
    parser.add_argument(
        "--q8-target-rel-l2",
        type=float,
        default=Q8_OUTLIER_REL_L2,
        help=f"Row INT8 rel-L2 threshold for outlier clipping (default: {Q8_OUTLIER_REL_L2}).",
    )
    parser.add_argument(
        "--center-residual",
        action="store_true",
        help="Project the LayerNorm constant-vector nullspace out of the residual stream (function preserving).",
    )
    parser.add_argument(
        "--balance-conv-bn",
        action="store_true",
        help=(
            f"Rescale pw1 value rows against depthwise kernels to folded BN kernel L1 <= {DW_CONV_TARGET_L1:g} "
            "(function preserving)."
        ),
    )
    parser.add_argument(
        "--balance-mha",
        default=None,
        choices=("inf", "l2"),
        help="Balance attention V<->out and Q,pos_bias<->K,pos gauges in this norm (function preserving).",
    )
    parser.add_argument(
        "--balance-pre-ln",
        action="store_true",
        help="Equilibrate Pre-LN affine scales with downstream column norms across 97 blocks (function preserving).",
    )
    parser.add_argument(
        "--center-softmax",
        action="store_true",
        help="Remove column & bias means across joint.joint_net.2 token and duration slices (softmax invariant).",
    )
    parser.add_argument(
        "--fourier-symmetrize",
        action="store_true",
        help=(
            "Project near-symmetric depthwise kernels onto their even/odd part "
            f"(lossy, |rho| >= {DEFAULT_FOURIER_SYM_THRESHOLD})."
        ),
    )
    parser.add_argument(
        "--canonicalize-ane",
        action="store_true",
        help=(
            "Preset: --center-residual --balance-conv-bn --balance-mha l2 --balance-joint --balance-mode l2 "
            "--optimize-q8-clip (overrides --balance-mode and --balance-mha)."
        ),
    )
    parser.add_argument(
        "--canonicalize-pre-distill",
        action="store_true",
        help=(
            "Lossless preset for a checkpoint about to be trained: --center-residual --balance-conv-bn "
            "--balance-mha l2 --balance-pre-ln --center-softmax --balance-joint --balance-mode l2, no Q8 clipping."
        ),
    )
    parser.add_argument(
        "--balance-residual",
        action="store_true",
        help=(
            "Scale each layer's residual stream so sum(x^2) at its LayerNorm inputs stays under the target "
            "(function preserving up to the LayerNorm epsilon; lets L1..L23 run unguarded 1-op LayerNorms)."
        ),
    )
    parser.add_argument(
        "--residual-audit-json",
        default=None,
        help=(
            "audit-ane report of the source checkpoint supplying per-layer raw_ln_max_sum_x2 and "
            "raw_ln_min_var for --balance-residual (default: measure both on the 0 dBFS stress clips)."
        ),
    )
    parser.add_argument(
        "--residual-target-sum-x2",
        type=float,
        default=LN_UNGUARDED_TARGET_SUM_X2,
        help=f"Target worst-frame sum(x^2) for --balance-residual (default: {LN_UNGUARDED_TARGET_SUM_X2:g}).",
    )
    parser.add_argument(
        "--residual-min-alpha-l0",
        type=_optional_float,
        default=0.05,
        help="Lower clamp of the layer-0 scale; 'none' bounds all 24 layers instead (default: 0.05).",
    )
    parser.add_argument(
        "--residual-max-ln-eps-ratio",
        type=float,
        default=LN_MAX_EPS_OVER_MIN_VAR,
        help=(
            "Largest LayerNorm eps / min variance --balance-residual may leave in L1..L23; a layer that would "
            f"exceed it is scaled less and keeps its peak guard (default: {LN_MAX_EPS_OVER_MIN_VAR:g})."
        ),
    )
    parser.add_argument(
        "--suppress-breath-subspace",
        action="store_true",
        help="Attenuate orthogonal breath subspace in joint.enc.",
    )
    parser.add_argument(
        "--blank-margin",
        type=float,
        default=None,
        help="Optional delta added to joint_net.2.bias[8192] (<blank>).",
    )
    parser.add_argument(
        "--filler-margin",
        type=float,
        default=None,
        help="Optional delta added to filler piece biases in joint_net.2.bias.",
    )
    parser.add_argument("--verify", action="store_true", help="Run post-patch verification against source.")
    parser.add_argument(
        "--max-logit-tol",
        type=float,
        default=None,
        help="Optional maximum allowed speech logit delta during verification.",
    )
    parser.add_argument("--json", help="Optional JSON output path.")


def build_parser() -> argparse.ArgumentParser:
    """Builds the CLI argument parser for all ane-weights subcommands."""
    parser = argparse.ArgumentParser(
        description="Weight-Space Programming & Jacobian-Lens CLI for Parakeet TDT & Whisper."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ins = sub.add_parser(
        "inspect",
        help="Inspect safetensors map, SVD spectrum, Cauchy-Schwarz bounds, INT8 dead-zone, and filler geometry.",
    )
    p_ins.add_argument("--model", required=True, help="Model directory or .safetensors path.")
    p_ins.add_argument("--arch", default="auto", choices=("auto", "parakeet", "whisper"), help="Model architecture.")
    p_ins.add_argument("--json", help="Optional JSON output path.")

    p_st = sub.add_parser(
        "stats",
        help="Report all-layer statistical & spectral metrics (bias, kurtosis, Gini, rank, sparsity, softmax).",
    )
    p_st.add_argument("--model", default=str(default_model_dir()), help="Model directory or .safetensors path.")
    p_st.add_argument("--no-svd", action="store_true", help="Skip SVD effective-rank calculation for fast scan.")
    p_st.add_argument("--json", help="Optional JSON output path.")

    p_prb = sub.add_parser("probe-sounds", help="Probe acoustic trigger bank & differentiable mel perturbations.")
    p_prb.add_argument("--model", required=True, help="Parakeet model directory.")
    p_prb.add_argument("--wav", help="Optional external 16 kHz mono PCM16 WAV for verification.")
    p_prb.add_argument(
        "--mag-mode",
        default="l2",
        choices=("l2", "l1"),
        help="Power spectrum mode: l2=re^2+im^2, l1=(|re|+|im|)^2.",
    )
    p_prb.add_argument("--json", help="Optional JSON output path.")

    p_jl = sub.add_parser("jlens", help="Run Logit Lens, Jacobian Lens (J-Lens), and submodule causal attribution.")
    p_jl.add_argument("--model", required=True, help="Parakeet model directory.")
    p_jl.add_argument("--wav", help="Optional external 16 kHz mono PCM16 WAV speech clip.")
    p_jl.add_argument("--n-probes", type=int, default=32, help="Hutchinson / randomized SVD probe count.")
    p_jl.add_argument("--json", help="Optional JSON output path.")

    p_fix = sub.add_parser("fix", help="Apply surgical weight-space transforms to a copy in --out.")
    _add_fix_arguments(p_fix)

    p_edit = sub.add_parser("edit", help="Backwards-compatible alias for `fix`.")
    _add_fix_arguments(p_edit)

    p_diff = sub.add_parser("diff", help="Diff two safetensors checkpoints tensor-by-tensor.")
    p_diff.add_argument("--a", required=True, help="Baseline model directory or .safetensors path.")
    p_diff.add_argument("--b", required=True, help="Candidate model directory or .safetensors path.")
    p_diff.add_argument("--json", help="Optional JSON output path.")

    p_ver = sub.add_parser("verify", help="Verify speech preservation & trigger suppression between checkpoints.")
    p_ver.add_argument("--src", required=True, help="Source model directory.")
    p_ver.add_argument("--cand", required=True, help="Candidate model directory.")
    p_ver.add_argument("--wav", nargs="*", default=None, help="Optional 16 kHz mono PCM16 WAV paths.")
    p_ver.add_argument("--max-logit-tol", type=float, default=None, help="Maximum allowed speech max|Δlogit|.")
    p_ver.add_argument("--strict", action="store_true", help="Exit non-zero if verification fails.")
    p_ver.add_argument("--json", help="Optional JSON output path.")

    p_aud = sub.add_parser(
        "audit-ane",
        help="Simulate exact M2 ANE fixed-point running sums & sticky-Inf cliff across all 24 layers.",
    )
    p_aud.add_argument("--model", default=str(default_model_dir()), help="Parakeet model directory.")
    p_aud.add_argument(
        "--human-dir",
        default=str(default_cache_dir() / "librispeech_human"),
        help="Directory containing LibriSpeech manifest.json and WAVs.",
    )
    p_aud.add_argument("--max-clips", type=int, default=None, help="Optional cap on total clips to evaluate.")
    p_aud.add_argument(
        "--ln-guard",
        default=LnGuard.ALL.value,
        choices=tuple(g.value for g in LnGuard),
        help="LayerNorm peak-guard policy of the audited graph: all layers, layer 0 only, or none.",
    )
    p_aud.add_argument("--per-layer-detail", action="store_true", help="Include per-clip per-layer breakdown in JSON.")
    p_aud.add_argument("--json", help="Optional JSON output path.")

    distill_ane.add_distill_arguments(sub.add_parser(Command.DISTILL_ANE.value, help=distill_ane.CLI_DESCRIPTION))
    raw_weights.add_raw_weights_arguments(sub.add_parser(Command.RAW_WEIGHTS.value, help=raw_weights.CLI_DESCRIPTION))
    cma_es.add_cma_es_arguments(sub.add_parser(Command.CMA_ES.value, help=cma_es.CLI_DESCRIPTION))
    pipeline.add_pipeline_arguments(sub.add_parser(Command.PIPELINE.value, help=pipeline.CLI_DESCRIPTION))
    cohere_pipeline.add_cohere_pipeline_arguments(
        sub.add_parser(Command.COHERE_PIPELINE.value, help=cohere_pipeline.CLI_DESCRIPTION)
    )
    prior_audit.add_prior_audit_arguments(sub.add_parser(Command.PRIOR_AUDIT.value, help=prior_audit.CLI_DESCRIPTION))
    vocab_learn.add_vocab_arguments(
        sub.add_parser(Command.VOCAB.value, help="Learn custom hotwords and replacements from correction logs.")
    )
    tts_corpus.add_tts_corpus_arguments(sub.add_parser(Command.TTS_CORPUS.value, help=tts_corpus.CLI_DESCRIPTION))
    corpus_audit.add_corpus_audit_arguments(
        sub.add_parser(Command.CORPUS_AUDIT.value, help=corpus_audit.CLI_DESCRIPTION)
    )

    p_eval = sub.add_parser(
        Command.EVAL.value, help="Score eval-stream transcripts on a synthesized suite or a public corpus."
    )
    eval_sub = p_eval.add_subparsers(dest="eval_command", required=True)
    quality.add_quality_arguments(eval_sub.add_parser(EvalCommand.QUALITY.value, help=quality.CLI_DESCRIPTION))
    closed_loop.add_closed_loop_arguments(
        eval_sub.add_parser(EvalCommand.CLOSED_LOOP.value, help=closed_loop.CLI_DESCRIPTION)
    )
    multilingual.add_multilingual_arguments(
        eval_sub.add_parser(
            EvalCommand.MULTILINGUAL.value,
            help="Multilingual, DE/EN code-switching and custom-vocabulary jargon suite via eval-stream.",
        )
    )
    corpus.add_corpus_arguments(eval_sub.add_parser(EvalCommand.CORPUS.value, help=corpus.CLI_DESCRIPTION))
    health_gates.add_health_gates_arguments(
        eval_sub.add_parser(EvalCommand.HEALTH_GATES.value, help=health_gates.CLI_DESCRIPTION)
    )
    compare.add_compare_arguments(eval_sub.add_parser(EvalCommand.COMPARE.value, help=compare.CLI_DESCRIPTION))

    p_bench = sub.add_parser(
        Command.BENCH.value, help="End-to-end daemon latency benchmark with an optional regression gate."
    )
    if BENCH_LATENCY_SCRIPT.is_file():
        _bench_latency().add_bench_arguments(p_bench)
    else:
        p_bench.description = f"Unavailable: {BENCH_LATENCY_SCRIPT} not found (run from a source checkout)."
    return parser


def _print_inspect(res: dict[str, Any]) -> None:
    if res.get("arch") == "parakeet-tdt-0.6b-v3":
        ident = res["identity"]
        pq = res["precision_and_quantization"]
        print(f"[inspect] Parakeet TDT 0.6B v3: {ident['tensor_count']} tensors, {ident['total_params']:,} params")
        print(
            f"  NaN={ident['nan_count']}, Inf={ident['inf_count']}, "
            f"BN var min={ident['batch_norm_running_var_min']:.3e}, "
            f"<blank> norm={ident['blank_norm']:.4f}, bias={ident['blank_bias']:.4f}"
        )
        print(
            f"  Pre-LN bound max={res['pre_ln_max_bound_overall']:.2f} "
            f"(< FP16 {FP16_MAX:.0f}: {not res['pre_ln_exceeds_fp16']}); "
            f"Encoder INT8 row relL2={pq['encoder_mean_int8_row_rel_l2']:.4f}"
        )
    else:
        print(
            f"[inspect] Whisper: {res['tensor_count']} tensors, "
            f"{res['total_params']:,} params, NaN={res['nan_count']}"
        )


def _print_stats(res: dict[str, Any]) -> None:
    def ratio(value: float | None) -> str:
        return "n/a" if value is None else f"{value:.3f}"

    print(
        f"[stats] {res['matrix_count']} matrices, q8_outliers={res['q8_outlier_matrices']}, "
        f"med(|mean|)={res['median_abs_mean']:.6f}, med_kurt={res['median_kurtosis']:.2f}, "
        f"med_gini={res['median_gini']:.3f}, med_eff_rank_ratio={ratio(res['median_eff_rank_ratio'])}, "
        f"med_near_zero={res['median_near_zero_pct']:.4f}%"
    )
    sh = res.get("softmax_health") or {}
    if sh:
        blank_bias = f"{sh['blank_bias']:+.4f}" if "blank_bias" in sh else "n/a"
        print(
            f"  [softmax_health] tok_w_mean={sh['tok_weight_mean']:+.4f}, "
            f"blank_bias={blank_bias}, "
            f"head_eff_rank_ratio={ratio(sh['head_eff_rank_ratio'])}, "
            f"head_q8_max_rel_l2={sh['head_q8_max_rel_l2']:.4f}"
        )


def _print_probe_sounds(res: dict[str, Any]) -> None:
    sv = res["say_verification"]
    sm = res["summary"]
    print(f"[probe-sounds] verify({res['mag_mode']}): {sv['transcribed_l2']!r}")
    print(
        f"  triggers={sm['num_triggers']}, cold_halluc={sm['cold_hallucinations']}, "
        f"after_speech_halluc={sm['after_speech_word_hallucinations']}, "
        f"cold_median_margin={sm['cold_median_margin']:+.2f}"
    )


def _print_jlens(res: dict[str, Any]) -> None:
    for tag in ("speech", "trigger"):
        out = res[tag]
        tot = out["submodule_attribution"]["totals_by_submodule"]
        print(
            f"[jlens:{tag}] {out['clip_label']} -> {out['transcribed_text']!r} "
            f"(frame={out['target_frame']}, target={out['target_token']['piece']!r}, "
            f"margin={out['target_token']['margin']:.2f})"
        )
        print("  Submodule totals: " + ", ".join(f"{k}={v:+.2f}" for k, v in tot.items()))


def _print_fix(res: dict[str, Any]) -> None:
    print(
        f"[fix] {res['source_dir']} ({res['source_sha256'][:12]}) -> "
        f"{res['output_dir']} ({res['output_sha256'][:12]})"
    )
    for step in res["steps"]:
        print(
            f"  step={step['name']} changed={len(step['changed_tensors'])} "
            f"rel_l2_delta={step['rel_l2_weight_delta']:.3e}"
        )
    if res.get("verification") is not None:
        v = res["verification"]
        print(
            f"  [verify] passed={v['passed']} speech_match={v['speech_exact_match_rate']:.3f} "
            f"cos={v['encoder_mean_cos_sim']:.6f} max|Δlogit|={v['max_abs_logit_diff']:.3e} "
            f"halluc={v['nonspeech_hallucinations_before']}->{v['nonspeech_hallucinations_after']}"
        )


def _print_diff(res: dict[str, Any]) -> None:
    print(
        f"[diff] {res['sha256_a'][:12]} vs {res['sha256_b'][:12]}: "
        f"changed={res['changed_count']}/{res['total_tensors']} "
        f"max_abs={res['max_abs_diff']:.3e} rel_l2={res['rel_l2_diff']:.3e} "
        f"q8_outliers={res['q8_outlier_matrices_before']}->{res['q8_outlier_matrices_after']}"
    )


def _print_verify(res: dict[str, Any]) -> None:
    print(
        f"[verify] passed={res['passed']} speech_exact_match={res['speech_exact_match_rate']:.3f} "
        f"cos={res['encoder_mean_cos_sim']:.6f} max|Δlogit|={res['max_abs_logit_diff']:.3e} "
        f"halluc={res['nonspeech_hallucinations_before']}->{res['nonspeech_hallucinations_after']} "
        f"blank_margin_delta={res['blank_margin_delta']:+.3f}"
    )


def _print_audit_ane(res: dict[str, Any]) -> None:
    print(
        f"[audit-ane] ln_guard={res['ln_guard']} "
        f"emitted_ln_sticky_inf={res['emitted_ln_sticky_inf_instances']} "
        f"promoted_to_fp16={len(res['q8_promoted_to_fp16_matrices'])} "
        f"L22_bn_max={res['layer_22_bn_max_abs_scale']:.2f} "
        f"clips={len(res['clips'])}"
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint dispatching across inspect, probe-sounds, jlens, fix/edit, diff, verify, audit-ane, and
    the distill-ane / raw-weights / cma-es / pipeline / prior-audit / vocab / tts-corpus / eval / bench entrypoints
    of their modules (which write their own reports)."""
    args = build_parser().parse_args(argv)
    cmd = Command(args.command)
    exit_code = 0

    match cmd:
        case Command.DISTILL_ANE:
            return distill_ane.run_distill_args(args)
        case Command.RAW_WEIGHTS:
            return raw_weights.run_raw_weights_args(args)
        case Command.CMA_ES:
            return cma_es.run_cma_es_args(args)
        case Command.PIPELINE:
            return pipeline.run_pipeline_args(args)
        case Command.COHERE_PIPELINE:
            return cohere_pipeline.run_cohere_pipeline_args(args)
        case Command.PRIOR_AUDIT:
            return prior_audit.run_prior_audit_args(args)
        case Command.VOCAB:
            return vocab_learn.run_vocab_command(args)
        case Command.TTS_CORPUS:
            return tts_corpus.run_tts_corpus_args(args)
        case Command.CORPUS_AUDIT:
            return corpus_audit.run_corpus_audit_args(args)
        case Command.EVAL:
            match EvalCommand(args.eval_command):
                case EvalCommand.QUALITY:
                    return quality.run_quality_args(args)
                case EvalCommand.CLOSED_LOOP:
                    return closed_loop.run_closed_loop_args(args)
                case EvalCommand.MULTILINGUAL:
                    return multilingual.run_multilingual(args)
                case EvalCommand.CORPUS:
                    return corpus.run_corpus_args(args)
                case EvalCommand.HEALTH_GATES:
                    return health_gates.run_health_gates_args(args)
                case EvalCommand.COMPARE:
                    return compare.run_compare_args(args)
        case Command.BENCH:
            if not BENCH_LATENCY_SCRIPT.is_file():
                print(f"[bench] {BENCH_LATENCY_SCRIPT} not found: run from a source checkout", file=sys.stderr)
                return 2
            return _bench_latency().run_bench_args(args)
        case Command.INSPECT:
            payload = run_inspect(args.model, arch=Arch(args.arch))
            _print_inspect(payload)
        case Command.STATS:
            weights = load_safetensors_numpy(resolve_safetensors_path(Path(args.model)))
            payload = analyze_checkpoint_stats(weights, compute_svd=not args.no_svd)
            _print_stats(payload)
        case Command.PROBE_SOUNDS:
            payload = run_probe_sounds(args.model, wav_path=args.wav, mag_mode=MagMode(args.mag_mode))
            _print_probe_sounds(payload)
        case Command.JLENS:
            payload = run_jlens(args.model, wav_path=args.wav, n_probes=args.n_probes)
            _print_jlens(payload)
        case Command.FIX | Command.EDIT:
            residual_sum_x2, residual_min_var = _residual_stats_from_audit(args.residual_audit_json)
            payload = apply_fix_pipeline(
                args.model,
                args.out,
                balance_joint=args.balance_joint,
                balance_mode=BalanceMode(args.balance_mode),
                optimize_q8_clip=args.optimize_q8_clip,
                q8_target_rel_l2=args.q8_target_rel_l2,
                suppress_breath=args.suppress_breath_subspace,
                blank_margin=args.blank_margin,
                filler_margin=args.filler_margin,
                center_residual=args.center_residual,
                balance_conv_bn=args.balance_conv_bn,
                balance_mha=BalanceMode(args.balance_mha) if args.balance_mha is not None else None,
                balance_pre_ln=args.balance_pre_ln,
                center_softmax=args.center_softmax,
                fourier_symmetrize=args.fourier_symmetrize,
                canonicalize_ane=args.canonicalize_ane,
                canonicalize_pre_distill=args.canonicalize_pre_distill,
                balance_residual=args.balance_residual,
                residual_layer_sum_x2=residual_sum_x2,
                residual_layer_min_var=residual_min_var,
                residual_max_ln_eps_ratio=args.residual_max_ln_eps_ratio,
                residual_target_sum_x2=args.residual_target_sum_x2,
                residual_min_alpha_l0=args.residual_min_alpha_l0,
                verify=args.verify,
                max_logit_tol=args.max_logit_tol,
            )
            _print_fix(payload)
            if args.verify and args.max_logit_tol is not None and not payload["verification"]["passed"]:
                exit_code = 1
        case Command.DIFF:
            payload = diff_checkpoints(args.a, args.b)
            _print_diff(payload)
        case Command.VERIFY:
            report = verify_checkpoints(
                args.src,
                args.cand,
                wav_paths=args.wav,
                max_logit_tol=args.max_logit_tol,
            )
            payload = report.to_dict()
            _print_verify(payload)
            if args.strict and not report.passed:
                exit_code = 1
        case Command.AUDIT_ANE:
            payload = run_audit_ane(
                args.model,
                human_dir=args.human_dir,
                max_clips=args.max_clips,
                per_layer_detail=args.per_layer_detail,
                ln_guard=LnGuard(args.ln_guard),
            )
            _print_audit_ane(payload)

    if getattr(args, "json", None):
        out_path = Path(args.json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"[{cmd.value}] Wrote JSON -> {out_path}")

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
