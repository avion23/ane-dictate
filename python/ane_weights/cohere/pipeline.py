"""Repeatable, mechanically gated Cohere Transcribe 2.0 weight-fixing & export pipeline (`ane-weights cohere-pipeline`).

Drives an explicit, introspectable FSM from an immutable `model.stock.safetensors` checkpoint through:
  1. Clean stock verification (`inspect_cohere_checkpoint`)
  2. Control-token vitality (norm floor + unused `<|spltoken*|>` centroid cosine) and data-driven 3-tier
     `FP16`/`Q8`/`W4_LUT` outlier/kurtosis/rank-1 protection planning (`build_encoder_q4_protection_plan`)
  3. Staged CoreML ANE export enforcing exact `cpu_head_v2` allowlist, 100% ANE placement (`cpu_ops == 0`),
     and hard iOS Jetsam byte ceilings (`<= 1,280 MiB` for 2.0B, `<= 330 MiB` for Nano)
  4. Optional paired quality (`eval quality` + `eval compare --gate`) and daemon latency (`bench/latency.py --baseline`)
     non-inferiority gates
  5. Atomic promotion to `--out` ONLY when every requested gate passes (existing bundle stays untouched on failure).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from types import ModuleType
from typing import Any

from ane_weights.cohere.baseline import inspect_cohere_checkpoint
from ane_weights.cohere.spec import (
    COHERE_SUPPORTED_LANGUAGES,
    CohereConfig,
    PrecisionTier,
    build_encoder_q4_protection_plan,
    cohere_ane_residual_scale,
    estimate_bundle_footprint_bytes,
    plan_runtime_ane_stages,
    validate_control_token_vitality,
)
from ane_weights.eval import compare as eval_compare

CLI_DESCRIPTION = (
    "Repeatable gated Cohere 2.0 (Nano / 2.0B) audit, 3-tier ANE CoreML export, Jetsam & quality/latency promotion"
)
EXPORT_SCRIPT_PATH = Path(__file__).resolve().parents[3] / "export" / "cohere_coreml.py"
BENCH_SCRIPT_PATH = Path(__file__).resolve().parents[3] / "bench" / "latency.py"


class CoherePipelineState(StrEnum):
    """Explicit lifecycle states of `ane-weights cohere-pipeline`."""

    IDLE = "idle"
    STOCK_VERIFIED = "stock_verified"
    AUDITED = "audited"
    EXPORTED = "exported"
    GATED_PASS = "gated_pass"
    ROLLED_BACK = "rolled_back"
    FAILED = "failed"


class CoherePipelineEvent(StrEnum):
    """Input events driving `cohere_pipeline_step`."""

    START = "start"
    STOCK_OK = "stock_ok"
    AUDIT_OK = "audit_ok"
    DRY_RUN_DONE = "dry_run_done"
    EXPORT_OK = "export_ok"
    EVAL_SKIPPED = "eval_skipped"
    GATES_PASSED = "gates_passed"
    GATES_FAILED = "gates_failed"
    ERROR = "error"


class CoherePipelineEffect(StrEnum):
    """Side-effect tokens emitted by the pure FSM transition function."""

    INSPECT_STOCK = "inspect_stock"
    RUN_VITALITY_AND_OUTLIER_AUDIT = "run_vitality_and_outlier_audit"
    RUN_COREML_EXPORT = "run_coreml_export"
    RUN_EVAL_AND_BENCH_GATES = "run_eval_and_bench_gates"
    PROMOTE_STAGED_BUNDLE = "promote_staged_bundle"
    DISCARD_STAGED_BUNDLE = "discard_staged_bundle"
    NONE = "none"


def cohere_pipeline_step(
    state: CoherePipelineState,
    event: CoherePipelineEvent,
) -> tuple[CoherePipelineState, CoherePipelineEffect]:
    """Pure exhaustive state transition function for the Cohere export/promotion pipeline."""
    match (state, event):
        case (CoherePipelineState.IDLE, CoherePipelineEvent.START):
            return CoherePipelineState.IDLE, CoherePipelineEffect.INSPECT_STOCK
        case (CoherePipelineState.IDLE, CoherePipelineEvent.STOCK_OK):
            return CoherePipelineState.STOCK_VERIFIED, CoherePipelineEffect.RUN_VITALITY_AND_OUTLIER_AUDIT
        case (CoherePipelineState.STOCK_VERIFIED, CoherePipelineEvent.AUDIT_OK):
            return CoherePipelineState.AUDITED, CoherePipelineEffect.RUN_COREML_EXPORT
        case (CoherePipelineState.STOCK_VERIFIED, CoherePipelineEvent.DRY_RUN_DONE):
            return CoherePipelineState.GATED_PASS, CoherePipelineEffect.NONE
        case (CoherePipelineState.AUDITED, CoherePipelineEvent.EXPORT_OK):
            return CoherePipelineState.EXPORTED, CoherePipelineEffect.RUN_EVAL_AND_BENCH_GATES
        case (CoherePipelineState.AUDITED, CoherePipelineEvent.DRY_RUN_DONE):
            return CoherePipelineState.GATED_PASS, CoherePipelineEffect.NONE
        case (CoherePipelineState.EXPORTED, CoherePipelineEvent.EVAL_SKIPPED):
            return CoherePipelineState.GATED_PASS, CoherePipelineEffect.PROMOTE_STAGED_BUNDLE
        case (CoherePipelineState.EXPORTED, CoherePipelineEvent.GATES_PASSED):
            return CoherePipelineState.GATED_PASS, CoherePipelineEffect.PROMOTE_STAGED_BUNDLE
        case (CoherePipelineState.EXPORTED, CoherePipelineEvent.GATES_FAILED):
            return CoherePipelineState.ROLLED_BACK, CoherePipelineEffect.DISCARD_STAGED_BUNDLE
        case (_, CoherePipelineEvent.ERROR):
            return CoherePipelineState.FAILED, CoherePipelineEffect.DISCARD_STAGED_BUNDLE
        case (
            CoherePipelineState.IDLE
            | CoherePipelineState.STOCK_VERIFIED
            | CoherePipelineState.AUDITED
            | CoherePipelineState.EXPORTED
            | CoherePipelineState.GATED_PASS
            | CoherePipelineState.ROLLED_BACK
            | CoherePipelineState.FAILED,
            CoherePipelineEvent.START
            | CoherePipelineEvent.STOCK_OK
            | CoherePipelineEvent.AUDIT_OK
            | CoherePipelineEvent.DRY_RUN_DONE
            | CoherePipelineEvent.EXPORT_OK
            | CoherePipelineEvent.EVAL_SKIPPED
            | CoherePipelineEvent.GATES_PASSED
            | CoherePipelineEvent.GATES_FAILED,
        ):
            return state, CoherePipelineEffect.NONE


@dataclass(frozen=True)
class CoherePipelineSnapshot:
    """Immutable introspection snapshot of `CoherePipelineFSM`."""

    state: CoherePipelineState
    last_event: CoherePipelineEvent | None
    last_effect: CoherePipelineEffect
    transitions: int
    trace: tuple[str, ...]


class CoherePipelineFSM:
    """Introspectable single-owner FSM tracking every pipeline transition deterministically."""

    def __init__(self) -> None:
        self._state = CoherePipelineState.IDLE
        self._last_event: CoherePipelineEvent | None = None
        self._last_effect = CoherePipelineEffect.NONE
        self._transitions = 0
        self._trace: list[str] = []

    def dispatch(self, event: CoherePipelineEvent) -> CoherePipelineEffect:
        prev = self._state
        nxt, eff = cohere_pipeline_step(prev, event)
        self._state = nxt
        self._last_event = event
        self._last_effect = eff
        self._transitions += 1
        self._trace.append(f"{prev.value} --[{event.value}]--> {nxt.value} ({eff.value})")
        return eff

    def snapshot(self) -> CoherePipelineSnapshot:
        return CoherePipelineSnapshot(
            state=self._state,
            last_event=self._last_event,
            last_effect=self._last_effect,
            transitions=self._transitions,
            trace=tuple(self._trace),
        )


def _load_exporter_module() -> ModuleType:
    if not EXPORT_SCRIPT_PATH.is_file():
        raise FileNotFoundError(f"Cohere exporter script not found: {EXPORT_SCRIPT_PATH}")
    spec = importlib.util.spec_from_file_location("ane_dictate_cohere_coreml_exporter", EXPORT_SCRIPT_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load Cohere exporter module from {EXPORT_SCRIPT_PATH}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _parse_tokenizer_control_ids(model_dir: Path, cfg: CohereConfig) -> tuple[list[str], dict[str, int]]:
    tok_raw = json.loads((model_dir / "tokenizer.json").read_text(encoding="utf-8"))
    id_to_piece: dict[int, str] = {int(tid): tok for tok, tid in tok_raw["model"]["vocab"].items()}
    for added in tok_raw.get("added_tokens", []):
        id_to_piece[int(added["id"])] = str(added["content"])
    pieces = [id_to_piece[i] for i in range(cfg.dec_vocab)]
    piece_to_id = {p: i for i, p in enumerate(pieces)}
    required = [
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
    for tok in required:
        if tok not in piece_to_id:
            raise KeyError(f"Missing required Cohere control token {tok!r} in {model_dir / 'tokenizer.json'}")
        control_ids[tok] = piece_to_id[tok]
    return pieces, control_ids


def _record_file_in_bundle_manifest(bundle_dir: Path, file_path: Path) -> None:
    """Keeps `bundle_manifest.json` 100% complete after writing post-export reports inside `bundle_dir`."""
    manifest_path = bundle_dir / "bundle_manifest.json"
    if not manifest_path.is_file():
        return
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = manifest.get("files")
    if not isinstance(files, dict):
        return
    rel = file_path.relative_to(bundle_dir).as_posix()
    digest = hashlib.sha256(file_path.read_bytes()).hexdigest()
    files[rel] = {"bytes": file_path.stat().st_size, "sha256": digest}
    manifest["files"] = dict(sorted(files.items()))
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def _atomic_promote_dir(staging_bundle: Path, target_bundle: Path) -> None:
    """Replaces `target_bundle` with `staging_bundle` cleanly; restores backup if swap fails."""
    target_bundle.parent.mkdir(parents=True, exist_ok=True)
    backup: Path | None = None
    if target_bundle.exists():
        backup = target_bundle.with_name(f".{target_bundle.name}.prev.{os.getpid()}")
        if backup.exists():
            shutil.rmtree(backup)
        target_bundle.rename(backup)
    try:
        staging_bundle.rename(target_bundle)
    except Exception:
        if backup is not None and backup.exists() and not target_bundle.exists():
            backup.rename(target_bundle)
        raise
    else:
        if backup is not None and backup.exists():
            shutil.rmtree(backup)


def _run_quality_and_bench_gates(
    *,
    staging_model_root: Path,
    precision: str,
    eval_stream_bin: Path | None,
    bench_bin: Path | None,
    baseline_quality_json: Path | None,
    baseline_bench_json: Path | None,
    lang: str,
    snr_sweep: bool,
    eval_mode: str,
    artifacts_dir: Path,
) -> tuple[bool, dict[str, Any]]:
    gate_report: dict[str, Any] = {"quality": None, "compare": None, "bench": None}
    all_passed = True

    if eval_stream_bin is not None:
        cand_q_json = artifacts_dir / "candidate_quality.json"
        cfg_spec = f"cohere-coreml:{precision}:{eval_mode}"
        cmd = [
            sys.executable,
            "-m",
            "ane_weights.cli",
            "eval",
            "quality",
            "--binary",
            str(eval_stream_bin),
            "--model",
            str(staging_model_root),
            "--configs",
            cfg_spec,
            "--lang",
            lang,
            "--json",
            str(cand_q_json),
        ]
        if snr_sweep:
            cmd.append("--snr-sweep")
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not cand_q_json.is_file():
            all_passed = False
            gate_report["quality"] = {
                "passed": False,
                "returncode": proc.returncode,
                "stderr_tail": proc.stderr.splitlines()[-15:],
            }
            return False, gate_report
        q_payload = json.loads(cand_q_json.read_text(encoding="utf-8"))
        gate_report["quality"] = {
            "passed": True,
            "config": cfg_spec,
            "report_path": str(cand_q_json),
            "summary": q_payload.get(cfg_spec, {}).get("summary"),
        }

        if baseline_quality_json is not None:
            base_payload = json.loads(baseline_quality_json.read_text(encoding="utf-8"))
            cfg_a = cfg_spec if cfg_spec in base_payload else None
            cfg_b = cfg_spec if cfg_spec in q_payload else None
            _, items_a = eval_compare._extract_scored_items(base_payload, cfg_a)
            _, items_b = eval_compare._extract_scored_items(q_payload, cfg_b)
            cmp_res = eval_compare.compare_scored_items(
                items_a,
                items_b,
                label_a=baseline_quality_json.name,
                label_b=f"candidate:{cfg_spec}",
                n_resamples=2000,
            )
            cmp_passed = bool(cmp_res["gate"]["passed"])
            gate_report["compare"] = {
                "passed": cmp_passed,
                "gate": cmp_res["gate"],
                "norm_wer_pct": cmp_res["metrics"]["norm_wer_pct"],
                "open_asr_wer_pct": cmp_res["metrics"]["open_asr_wer_pct"],
            }
            if not cmp_passed:
                all_passed = False

    if bench_bin is not None:
        cand_b_json = artifacts_dir / "candidate_bench.json"
        b_cmd = [
            sys.executable,
            str(BENCH_SCRIPT_PATH),
            "--binary",
            str(bench_bin),
            "--backend",
            "cohere-coreml",
            "--precision",
            precision,
            "--model",
            str(staging_model_root),
            "--json",
            str(cand_b_json),
        ]
        if baseline_bench_json is not None:
            b_cmd.extend(["--baseline", str(baseline_bench_json)])
        b_proc = subprocess.run(b_cmd, capture_output=True, text=True, check=False)
        b_ok = b_proc.returncode == 0 and cand_b_json.is_file()
        b_payload = json.loads(cand_b_json.read_text(encoding="utf-8")) if cand_b_json.is_file() else None
        gate_report["bench"] = {
            "passed": b_ok,
            "returncode": b_proc.returncode,
            "report_path": str(cand_b_json) if cand_b_json.is_file() else None,
            "stderr_tail": b_proc.stderr.splitlines()[-10:] if not b_ok else [],
            "clips": b_payload.get("clips") if isinstance(b_payload, dict) else None,
        }
        if not b_ok:
            all_passed = False

    return all_passed, gate_report


def run_cohere_pipeline(
    model_dir: Path,
    out_dir: Path | None = None,
    *,
    precision: str = "q4",
    buckets: tuple[int, ...] = (112,),
    dry_run: bool = False,
    allow_derived_source: bool = False,
    eval_stream_bin: Path | None = None,
    bench_bin: Path | None = None,
    baseline_quality_json: Path | None = None,
    baseline_bench_json: Path | None = None,
    lang: str = "en",
    snr_sweep: bool = True,
    eval_mode: str = "batch",
    report_json: Path | None = None,
) -> dict[str, Any]:
    """Runs the repeatable, mechanically gated Cohere Transcribe 2.0 audit -> export -> eval -> promote pipeline."""
    t_start = time.time()
    fsm = CoherePipelineFSM()
    fsm.dispatch(CoherePipelineEvent.START)
    resolved_out = out_dir or (model_dir / f"coreml_{precision}")
    staging_parent: Path | None = None

    report: dict[str, Any] = {
        "schema": "cohere_pipeline_report_v1",
        "created_utc": datetime.now(UTC).isoformat(),
        "model_dir": str(model_dir),
        "target_out_dir": str(resolved_out),
        "precision": precision,
        "buckets": list(buckets),
        "dry_run": dry_run,
        "promoted": False,
    }

    try:
        # Step 1: Immutable stock checkpoint gate.
        audit = inspect_cohere_checkpoint(model_dir)
        if not audit.is_clean_stock and not allow_derived_source:
            raise ValueError(
                f"Refusing non-stock source checkpoint {audit.checkpoint} (pass --allow-derived-source to override)"
            )
        report["stock_audit"] = {
            "checkpoint": str(audit.checkpoint),
            "sha256": audit.sha256,
            "is_clean_stock": audit.is_clean_stock,
            "tensor_count": audit.tensor_count,
            "enc_layers": audit.config.enc_layers,
            "enc_hidden": audit.config.enc_hidden,
            "dec_layers": audit.config.dec_layers,
            "ane_residual_scale": cohere_ane_residual_scale(audit.config),
            "stage_ranges": [list(r) for r in plan_runtime_ane_stages(audit.config)],
            "estimated_footprint_bytes": estimate_bundle_footprint_bytes(audit.config),
        }
        fsm.dispatch(CoherePipelineEvent.STOCK_OK)

        # Step 2: Control-token vitality (norm + unused spltoken centroid cosine) + 3-tier outlier/rank-1 audit.
        exporter = _load_exporter_module()
        weights, _ = exporter.load_raw_safetensors_f32(audit.checkpoint)
        fp8_scales = exporter.load_optional_fp8_scales(model_dir)
        pieces, control_ids = _parse_tokenizer_control_ids(model_dir, audit.config)
        emb_w = weights["transf_decoder._decoder.embedding.token_embedding.weight"]
        vitality = validate_control_token_vitality(emb_w, control_ids, pieces=pieces)
        q4_plan = build_encoder_q4_protection_plan(
            audit.config,
            weights,
            fp8_scales,
            precision=precision,
            layer_start=0,
            layer_end=audit.config.enc_layers,
        )
        n_fp16 = sum(1 for tier, _ in q4_plan.values() if tier is PrecisionTier.FP16)
        n_q8 = sum(1 for tier, _ in q4_plan.values() if tier is PrecisionTier.Q8_CHANNEL)
        report["weight_audit"] = {
            "fp8_scales_loaded": len(fp8_scales),
            "vitality": vitality,
            "protected_fp16_count": n_fp16,
            "protected_q8_count": n_q8,
            "protected_ops": {op: f"{tier.value}:{reason}" for op, (tier, reason) in q4_plan.items()},
        }
        if dry_run:
            fsm.dispatch(CoherePipelineEvent.DRY_RUN_DONE)
            report["passed"] = True
            report["elapsed_s"] = round(time.time() - t_start, 3)
            report["fsm"] = {
                "state": fsm.snapshot().state.value,
                "transitions": fsm.snapshot().transitions,
                "trace": list(fsm.snapshot().trace),
            }
            if report_json is not None:
                report_json.parent.mkdir(parents=True, exist_ok=True)
                report_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            return report

        fsm.dispatch(CoherePipelineEvent.AUDIT_OK)
        # Release the 8 GB FP32 weight map before export_cohere_bundle loads its own copy.
        del weights, emb_w

        # Step 3: Export into isolated staging directory (never mutates target_out_dir before gates pass).
        resolved_out.parent.mkdir(parents=True, exist_ok=True)
        staging_parent = Path(tempfile.mkdtemp(prefix=f"cohere_pipe_{os.getpid()}_", dir=str(resolved_out.parent)))
        staging_bundle = staging_parent / f"coreml_{precision}"
        export_report = exporter.export_cohere_bundle(
            model_dir,
            staging_bundle,
            precision=precision,
            buckets=buckets,
        )
        report["export"] = export_report
        fsm.dispatch(CoherePipelineEvent.EXPORT_OK)

        # Step 4: Optional paired quality & latency non-inferiority gates.
        if eval_stream_bin is None and bench_bin is None:
            fsm.dispatch(CoherePipelineEvent.EVAL_SKIPPED)
            gates_passed = True
            report["gates"] = {"skipped": True}
        else:
            artifacts_dir = staging_parent / "gate_artifacts"
            artifacts_dir.mkdir(parents=True, exist_ok=True)
            gates_passed, gate_report = _run_quality_and_bench_gates(
                staging_model_root=staging_parent,
                precision=precision,
                eval_stream_bin=eval_stream_bin,
                bench_bin=bench_bin,
                baseline_quality_json=baseline_quality_json,
                baseline_bench_json=baseline_bench_json,
                lang=lang,
                snr_sweep=snr_sweep,
                eval_mode=eval_mode,
                artifacts_dir=artifacts_dir,
            )
            report["gates"] = gate_report
            fsm.dispatch(CoherePipelineEvent.GATES_PASSED if gates_passed else CoherePipelineEvent.GATES_FAILED)

        # Step 5: Atomic promotion ONLY on pass; discard staging on fail/rollback.
        report["passed"] = bool(gates_passed)
        report["elapsed_s"] = round(time.time() - t_start, 3)
        report["fsm"] = {
            "state": fsm.snapshot().state.value,
            "transitions": fsm.snapshot().transitions,
            "trace": list(fsm.snapshot().trace),
        }
        if gates_passed:
            report["promoted"] = True
            pipe_report_path = staging_bundle / "cohere_pipeline_report.json"
            pipe_report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            _record_file_in_bundle_manifest(staging_bundle, pipe_report_path)
            _atomic_promote_dir(staging_bundle, resolved_out)
        if report_json is not None:
            report_json.parent.mkdir(parents=True, exist_ok=True)
            report_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return report
    except Exception as exc:
        fsm.dispatch(CoherePipelineEvent.ERROR)
        report["passed"] = False
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["elapsed_s"] = round(time.time() - t_start, 3)
        report["fsm"] = {
            "state": fsm.snapshot().state.value,
            "transitions": fsm.snapshot().transitions,
            "trace": list(fsm.snapshot().trace),
        }
        if report_json is not None:
            report_json.parent.mkdir(parents=True, exist_ok=True)
            report_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        raise
    finally:
        if staging_parent is not None and staging_parent.exists():
            shutil.rmtree(staging_parent, ignore_errors=True)


def add_cohere_pipeline_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--model",
        type=Path,
        required=True,
        help="Source Cohere model directory containing config.json, tokenizer.json, and model.stock.safetensors.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Destination coreml_<precision> bundle directory (default: <model>/coreml_<precision>).",
    )
    parser.add_argument("--precision", choices=("q4", "q8"), default="q4", help="Encoder quantization precision.")
    parser.add_argument(
        "--buckets",
        default="112",
        help="Comma-separated encoder frame capacities (e.g. '112' or '32,112').",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run immutable stock + token vitality + 3-tier outlier/rank-1 audit without CoreML compilation.",
    )
    parser.add_argument(
        "--allow-derived-source",
        action="store_true",
        help="Permit running on a non-stock derived checkpoint (default: fail loudly).",
    )
    parser.add_argument("--eval-stream", type=Path, default=None, help="Optional eval-stream binary for quality gate.")
    parser.add_argument("--bench-bin", type=Path, default=None, help="Optional ane-dictate binary for latency gate.")
    parser.add_argument(
        "--baseline-quality-json",
        type=Path,
        default=None,
        help="Baseline eval-quality JSON for paired bootstrap + TOST non-inferiority gate.",
    )
    parser.add_argument(
        "--baseline-bench-json",
        type=Path,
        default=None,
        help="Baseline bench/latency.py JSON for latency/RSS regression gate.",
    )
    parser.add_argument("--lang", default="en", help="Language passed to eval quality (default: en).")
    parser.add_argument("--no-snr-sweep", action="store_true", help="Disable --snr-sweep during quality gate.")
    parser.add_argument("--eval-mode", choices=("batch", "live"), default="batch", help="Eval mode for quality gate.")
    parser.add_argument("--json", type=Path, default=None, help="Optional output JSON report path.")


def run_cohere_pipeline_args(args: argparse.Namespace) -> int:
    buckets = tuple(int(x.strip()) for x in str(args.buckets).split(",") if x.strip())
    if not buckets:
        raise ValueError("--buckets must contain at least one positive integer")
    res = run_cohere_pipeline(
        args.model,
        args.out,
        precision=args.precision,
        buckets=buckets,
        dry_run=bool(args.dry_run),
        allow_derived_source=bool(args.allow_derived_source),
        eval_stream_bin=args.eval_stream,
        bench_bin=args.bench_bin,
        baseline_quality_json=args.baseline_quality_json,
        baseline_bench_json=args.baseline_bench_json,
        lang=str(args.lang),
        snr_sweep=not bool(args.no_snr_sweep),
        eval_mode=str(args.eval_mode),
        report_json=args.json,
    )
    wa = res["weight_audit"]
    vit = wa["vitality"]
    status = "PASS" if res["passed"] else "FAIL"
    print(
        f"[cohere-pipeline] {status} state={res['fsm']['state']} promoted={res['promoted']} "
        f"FP16={wa['protected_fp16_count']} Q8={wa['protected_q8_count']} "
        f"vitality_cos={vit.get('max_unused_centroid_cos')} elapsed={res['elapsed_s']}s"
    )
    if "export" in res and "jetsam_budget" in res["export"]:
        jb = res["export"]["jetsam_budget"]
        print(
            f"  jetsam: total={jb['max_single_bucket_bytes'] / (1024 * 1024):.1f} MiB "
            f"(limit {jb['single_bucket_limit_bytes'] / (1024 * 1024):.0f} MiB), "
            f"cpu_head={jb['cpu_head_bytes'] / (1024 * 1024):.1f} MiB, "
            f"max_stage={jb['max_stage_bytes'] / (1024 * 1024):.1f} MiB"
        )
    return 0 if res["passed"] else 1
